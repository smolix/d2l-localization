<!--en:5e7faec5-->
# Probabilidad y estadística

<!--en:45ce2983-->
El aprendizaje automático se basa en razonar en condiciones de incertidumbre. Por ejemplo, predecimos la probabilidad de que un paciente sufra un infarto o evaluamos si la lectura de un sensor es anómala. Si la exactitud pasa de $0.90$ ($230/256$ imágenes de prueba clasificadas correctamente) a $0.87$ en el siguiente minilote (en inglés, minibatch), debemos determinar si la diferencia refleja un cambio real o una fluctuación aleatoria del muestreo.

<!--en:67be9aaf-->
El experimento mental más sencillo de la teoría de la probabilidad sigue siendo el lanzamiento de una moneda. Si sale cara $56$ veces en $100$ lanzamientos, ¿deberíamos sospechar que la moneda está sesgada? Incluso con una moneda equilibrada rara vez salen exactamente $50$ caras. Por eso debemos preguntarnos si una desviación de $6$ caras supera lo que suele producir el azar. La *probabilidad* parte de un modelo conocido (una moneda equilibrada) para calcular la probabilidad de los distintos resultados. La *estadística* recorre el camino inverso y parte de los datos observados ($56$ caras en $100$ lanzamientos) para inferir propiedades del proceso que los generó.

<!--en:64f8ff51-->
En esta sección simulamos lanzamientos de una moneda para observar cómo fluctúan los resultados del muestreo. Presentamos los espacios muestrales, los eventos, las variables aleatorias, las distribuciones conjuntas y la independencia. A partir de la esperanza y la varianza deducimos el *error estándar* $\sigma/\sqrt{n}$ para responder a la pregunta sobre la moneda. Después estudiamos la probabilidad condicional y el teorema de Bayes con el ejemplo de una prueba diagnóstica en dos etapas.

<!--en:21d45b56-->
## Muestreo

<!--en:116bea33-->
### Simulación de lanzamientos de una moneda

<!--en:2b66d2b6-->
En una moneda *equilibrada*, la simetría entre cara y cruz implica que $P(\textrm{heads}) = 0.5$. Llamamos *muestreo* (en inglés, sampling) a la obtención de realizaciones de un proceso estocástico. A continuación simulamos $100$ lanzamientos de dos maneras. Primero comprobamos si los valores extraídos de una distribución uniforme en $[0, 1)$ superan $0.5$. Después usamos el generador de muestras de la distribución *multinomial* del framework con $n = 100$ y probabilidades $(0.5, 0.5)$:

<!--en:633c48bd-->
En JAX, inicializamos una clave explícita del generador de números seudoaleatorios (PRNG) con una semilla obtenida de `random` y dividimos la clave para obtener nuevos recuentos en cada ejecución.

<!--en:8885d18f-->
### Frecuencias y probabilidades

<!--en:ecd75a0b-->
Al dividir el recuento observado de caras por $n$, obtenemos la *frecuencia* empírica $\hat{p}$, un *estimador* de la probabilidad verdadera $p = P(\textrm{heads}) = 0.5$. Al repetir cinco veces en paralelo el experimento de 100 lanzamientos, obtenemos una matriz de $5 \times 2$ cuyas frecuencias empíricas fluctúan de forma apreciable alrededor de $0.5$:

<!--en:433a88e9-->
Si multiplicamos por cien el tamaño de la muestra hasta llegar a $n = 10{,}000$ lanzamientos, el error de muestreo típico se divide por $\sqrt{100} = 10$. Las frecuencias empíricas de caras y cruces se acercan así mucho más a $(0.5, 0.5)$:

<!--en:6d42a65e-->
Tras cada lanzamiento, desde el $1$ hasta el $10{,}000$, calculamos con `cumsum` la frecuencia relativa de caras. Su evolución ilustra la *ley de los grandes números* (:numref:`sec_mdl-statistics`). Esta ley garantiza que $\hat{p} \to p$ cuando $n \to \infty$:

<!--en:bcf814a9-->
Para saber *con qué rapidez* se estabiliza $\hat{p}$ y si la frecuencia $56/100$ da motivos para sospechar que la moneda está sesgada, definamos ahora las variables aleatorias y su dispersión.

<!--en:60a76152-->
## Eventos y variables aleatorias

<!--en:22e6763c-->
### Espacios muestrales y eventos

<!--en:9ebdac3a-->
El conjunto de todos los resultados posibles de un experimento aleatorio es su *espacio muestral* $\mathcal{S}$ (para un lanzamiento de un dado, $\mathcal{S} = \{1, 2, 3, 4, 5, 6\}$). Un *evento* es cualquier subconjunto $\mathcal{A} \subseteq \mathcal{S}$. Son ejemplos «obtener un número par» ($\mathcal{A} = \{2, 4, 6\}$) y «obtener al menos $5$» ($\mathcal{B} = \{5, 6\}$). Una función de *probabilidad* $P$ asigna un número real a cada evento $\mathcal{A} \subseteq \mathcal{S}$ y cumple los tres axiomas de Kolmogorov :cite:`Kolmogorov.1933`:

<!--en:e0616503-->
* **No negatividad:** $P(\mathcal{A}) \geq 0$;

<!--en:f7cdeb8b-->
* **Normalización:** $P(\mathcal{S}) = 1$;

<!--en:44515ed4-->
* **Aditividad numerable:** Para eventos mutuamente excluyentes $\mathcal{A}_1, \mathcal{A}_2, \ldots$ ($\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$ si $i \neq j$), se cumple $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

<!--en:49a04015-->
De estos axiomas se deducen la regla del complemento $P(\mathcal{A}') = 1 - P(\mathcal{A})$, la igualdad $P(\emptyset) = 0$ y la fórmula de inclusión-exclusión (:numref:`fig_prob_venn`):

<!--en:11562f8e-->
![Dos eventos $\mathcal{A}$ y $\mathcal{B}$ en un espacio muestral $\mathcal{S}$. La suma $P(\mathcal{A}) + P(\mathcal{B})$ cuenta dos veces la intersección $\mathcal{A} \cap \mathcal{B}$.](../img/probability-venn.svg)

<!--en:4198d9ae-->
### Variables aleatorias y distribuciones

<!--en:2aa73bd4-->
Una *variable aleatoria* $X$ asigna a cada resultado de $\mathcal{S}$ un valor numérico. Por ejemplo, el número de caras en $100$ lanzamientos de una moneda asigna a cada una de las $2^{100}$ secuencias posibles un valor de $\{0, \ldots, 100\}$. Una variable aleatoria *discreta* asigna una masa de probabilidad $P(X = v)$ a cada valor $v$. Estas probabilidades forman su *distribución* $P(X)$. En cambio, una variable aleatoria *continua*, como la estatura exacta de una persona, se describe mediante una *densidad de probabilidad* $p(x)$ (:numref:`fig_prob_density`). La probabilidad de que su valor esté en $[a, b]$ es el área bajo la curva de densidad en ese intervalo, $P(a \leq X \leq b) = \int_a^b p(x)\,dx$ (:numref:`sec_mdl-random_variables`).

<!--en:8b29ebbd-->
![Una variable aleatoria discreta asigna probabilidades a valores individuales (izquierda). Una variable aleatoria continua tiene una densidad, y la probabilidad de un intervalo es el área bajo la curva de densidad en ese intervalo (derecha).](../img/probability-density.svg)

<!--en:44ed8621-->
### Distribuciones conjuntas, marginales e independientes

<!--en:e30c626d-->
La *distribución conjunta* (en inglés, joint distribution) $P(X = x, Y = y)$ de dos variables aleatorias da la probabilidad de que $X = x$ e $Y = y$ ocurran a la vez. Por ejemplo, para un día elegido al azar, la tabla indica las probabilidades según si llueve ($X$) y si se lleva paraguas ($Y$):

<!--en:460ae05a-->
| $P(X, Y)$ | con paraguas | sin paraguas |

<!--en:17ff837f-->
| con lluvia | 0.25 | 0.05 |

<!--en:a07cf1d6-->
| sin lluvia | 0.10 | 0.60 |

<!--en:60710b96-->
Al sumar las probabilidades conjuntas sobre todos los valores de una variable, obtenemos la *distribución marginal* de la otra. Esta operación se llama *marginalización* (:numref:`fig_prob_joint`):

<!--en:7dc9e814-->
por lo que $P(\textrm{rain}) = 0.25 + 0.05 = 0.30$ y $P(\textrm{umbrella}) = 0.25 + 0.10 = 0.35$.

<!--en:fcbddb37-->
![Una distribución conjunta $P(X, Y)$ en forma de tabla. Las sumas por filas o por columnas dan una distribución marginal. Al dividir cada elemento de una fila por la suma de la fila, se obtiene una distribución condicional, en este caso $P(Y \mid X = x_2)$.](../img/probability-joint-grid.svg)

<!--en:66134e2b-->
Dos variables aleatorias $X$ e $Y$ son *independientes* ($X \perp Y$) si su distribución conjunta se factoriza como el producto de sus distribuciones marginales:

<!--en:cd9362d1-->
Los lanzamientos sucesivos de una moneda son independientes. En cambio, que llueva y que se lleve paraguas son eventos dependientes ($0.25 \neq 0.30 \cdot 0.35 = 0.105$).

<!--en:20d1800c-->
## Esperanza y varianza

<!--en:42b5db2a-->
### Esperanza

<!--en:9be8230c-->
La *esperanza* (o *media*) de una variable aleatoria discreta $X$ es la media ponderada de sus valores. El peso de cada valor es su probabilidad:

<!--en:8087d91f-->
y, para cualquier función $f$, se cumple $\mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$. Supongamos que el rendimiento de una inversión se expresa como múltiplo del capital inicial. Los rendimientos posibles son $0\times$ con probabilidad $0.5$, $2\times$ con probabilidad $0.4$ y $10\times$ con probabilidad $0.1$. Entonces $\mathbb{E}[X] = 0.5(0) + 0.4(2) + 0.1(10) = 1.8$. Para la variable indicadora de que salga cara en un lanzamiento, $X = \mathbf{1}(\textrm{heads}) \in \{0, 1\}$, se tiene $\mathbb{E}[X] = 1\cdot p + 0\cdot(1-p) = p$.

<!--en:e4c01879-->
La esperanza siempre es *lineal*. La igualdad $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$ se cumple sean o no independientes $X$ e $Y$. Por tanto, la frecuencia muestral $\hat{p} = \frac{1}{n}\sum_{i=1}^n X_i$ satisface $\mathbb{E}[\hat{p}] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$. Así, $\hat{p}$ es un estimador *insesgado* (en inglés, unbiased) de $p$.

<!--en:95c6df73-->
### Varianza y sumas de variables independientes

<!--en:3045b6ff-->
Para medir la dispersión en torno a $\mu = \mathbb{E}[X]$, la *varianza* promedia los cuadrados de las desviaciones. La *desviación estándar* $\sigma = \sqrt{\textrm{Var}(X)}$ expresa esa dispersión en las unidades originales:

<!--en:4e3a9569-->
En el ejemplo de la inversión, $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$, por lo que $\textrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$). Para la variable indicadora de un solo lanzamiento, $X \in \{0, 1\}$, se cumple $X^2 = X$. Por tanto, $\textrm{Var}(X) = p - p^2 = p(1 - p)$, que alcanza su máximo de $1/4$ cuando $p = 0.5$. Al estimar la varianza a partir de las desviaciones de $n$ observaciones respecto a su media muestral, como en la :numref:`sec_pandas`, dividir por $n - 1$ (*corrección de Bessel*) compensa el pequeño sesgo a la baja que se produce al dividir por $n$.

<!--en:d769985f-->
Para la suma de dos variables aleatorias, al desarrollar $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ obtenemos

<!--en:dcb17034-->
donde la *covarianza* $\textrm{Cov}(X, Y)$ y la *correlación* adimensional $\rho = \textrm{Cov}(X, Y)/(\sigma_X\sigma_Y) \in [-1, 1]$ miden la asociación lineal entre las dos variables (:numref:`fig_prob_covariance`). En general, consideremos un vector aleatorio $\mathbf{x} \in \mathbb{R}^d$ con media $\boldsymbol{\mu} = \mathbb{E}[\mathbf{x}]$. Al reunir las covarianzas de todos los pares de componentes, $\Sigma_{ij} = \textrm{Cov}(x_i, x_j)$, obtenemos la *matriz de covarianza* $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x}-\boldsymbol{\mu})(\mathbf{x}-\boldsymbol{\mu})^\top]$, que es simétrica y de tamaño $d \times d$. Cualquier combinación lineal $\mathbf{v}^\top\mathbf{x}$ tiene varianza $\textrm{Var}(\mathbf{v}^\top\mathbf{x}) = \mathbf{v}^\top\boldsymbol{\Sigma}\mathbf{v}$.

<!--en:e9f8d942-->
![Muestras de tres pares de variables aleatorias con covarianza positiva, cercana a cero y negativa, respectivamente.](../img/probability-covariance.svg)

<!--en:2d95b396-->
Cuando $X$ e $Y$ son *independientes*, la esperanza del producto de las variables centradas es el producto de sus esperanzas. Por tanto, $\textrm{Cov}(X, Y) = \mathbb{E}[X - \mu_X]\mathbb{E}[Y - \mu_Y] = 0$ y **las varianzas de las variables independientes se suman**:

<!--en:0ef2ea53-->
Sin embargo, una covarianza nula no implica independencia. Si $X$ toma los valores $-1, 0, +1$ con igual probabilidad y $Y = X^2$, el valor de $Y$ depende por completo del de $X$. Aun así, por simetría se cumple $\mathbb{E}[X] = 0$ y $\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$, de modo que $\textrm{Cov}(X, Y) = 0$.

<!--en:7ea660aa-->
## Error de estimación

<!--en:c38a5ba5-->
### Error estándar de una frecuencia

<!--en:b9f8257e-->
En $n$ lanzamientos independientes de una moneda, cada variable indicadora de cara tiene varianza $p(1 - p)$. Por independencia, la suma de los indicadores tiene varianza $np(1 - p)$. Al dividir la suma por $n$, la varianza se multiplica por $1/n^2$:

<!--en:1c8b4ca0-->
Al tomar la raíz cuadrada, obtenemos el *error estándar* de $\hat{p}$, que es $\sqrt{p(1-p)/n}$. Para una moneda equilibrada ($p = 0.5$), vale $0.5/\sqrt{n}$ ($0.05$ con $n = 100$ y $0.005$ con $n = 10{,}000$). Como el error estándar disminuye en proporción a $1/\sqrt{n}$, reducirlo a la mitad exige $4\times$ la cantidad inicial de datos. En general, la media de $n$ observaciones independientes, cada una con varianza $\sigma^2$, tiene un error estándar de $\sigma/\sqrt{n}$. Al simular $1000$ repeticiones para cada $n \in \{10, 100, 1000, 10000\}$, confirmamos que $0.5/\sqrt{n}$ describe una recta de pendiente $-1/2$ en escala logarítmica en ambos ejes:

<!--en:566725a3-->
### Detección de sesgo y evaluación de la incertidumbre

<!--en:59563b5e-->
Ya podemos responder a la pregunta sobre la moneda. En $100$ lanzamientos, la frecuencia $\hat{p} = 0.56$ dista $0.06 / 0.05 = 1.2$ errores estándar de $0.5$. En $10{,}000$ lanzamientos, la misma frecuencia $\hat{p} = 0.56$ ($5{,}600$ caras) dista $0.06 / 0.005 = 12$ errores estándar del mismo valor. Al simular $1000$ experimentos con una moneda equilibrada, vemos con qué frecuencia la desviación es al menos tan grande como la observada. Así estimamos el *valor p*:

<!--en:b72daa07-->
En aproximadamente una cuarta parte de las series de 100 lanzamientos de una moneda equilibrada, el número de caras se aparta del esperado en $6$ o más, de modo que $56/100$ no es indicio de sesgo. En cambio, de $1000$ series de 10 000 lanzamientos con una moneda equilibrada, ninguna se acerca siquiera a $5{,}600$ caras. Dos teoremas generales cuantifican estas probabilidades de cola. La *desigualdad de Chebyshev* (:numref:`sec_mdl-random_variables`) garantiza que $P(|X - \mu| \geq k\sigma) \leq 1/k^2$ para cualquier distribución con varianza finita y positiva y cualquier valor positivo de k. Por su parte, el *teorema del límite central* (:numref:`sec_mdl-distributions`) muestra que, al aumentar el tamaño de la muestra, la distribución de la media de observaciones independientes de una misma población con varianza finita y positiva se aproxima a una campana gaussiana. En aproximadamente el $95\%$ de los casos, la media muestral dista de la media poblacional a lo sumo $2$ errores estándar. El mismo cálculo se aplica al evaluar modelos. Para un clasificador con exactitud verdadera de $0.9$, el error estándar de la exactitud estimada es $\sqrt{0.9 \cdot 0.1 / 256} \approx 0.019$ en un solo minilote de $256$ imágenes. Por tanto, las fluctuaciones de $\pm 2\%$ son habituales por azar. El error estándar es de solo $0.003$ en un conjunto de prueba de $10{,}000$ imágenes.

<!--en:c1f39df0-->
Por último, reunir más datos reduce la *incertidumbre epistémica* sobre el parámetro del modelo $p$ en proporción a $1/\sqrt{n}$. La *incertidumbre aleatoria* persiste por muchos datos que reunamos. Dos ejemplos son el azar del siguiente lanzamiento de una moneda equilibrada, con probabilidades de 50/50, y la ambigüedad intrínseca de una imagen :cite:`Der-Kiureghian.Ditlevsen.2009`.

<!--en:86264e99-->
## Probabilidad condicional

<!--en:ae4c0a7d-->
### Condicionamiento, teorema de Bayes e independencia condicional

<!--en:c52bf91f-->
Si consideramos solo los resultados en los que $X = x$ (con $P(X = x) > 0$) y renormalizamos sus probabilidades, obtenemos la *probabilidad condicional* de que $Y = y$ dado que $X = x$:

<!--en:cc8bde37-->
En la tabla del ejemplo del tiempo, para condicionar a que llueva dividimos los elementos de la fila «con lluvia», $(0.25, 0.05)$, por $0.30$. Así obtenemos $P(\textrm{umbrella} \mid \textrm{rain}) = 0.25/0.30 \approx 0.83$, frente a $0.35$ sin condicionar. Al escribir la probabilidad conjunta en ambos órdenes, $P(X, Y) = P(Y \mid X)P(X) = P(X \mid Y)P(Y)$, y dividir por $P(Y) = \sum_x P(Y \mid X = x)P(X = x)$, obtenemos el *teorema de Bayes* :cite:`Bayes.1763`:

<!--en:4234dfe3-->
Para una hipótesis $H$ y unos datos observados $D$, el teorema de Bayes actualiza la *distribución a priori* (en inglés, prior) $P(H)$ mediante la *verosimilitud* (en inglés, likelihood) $P(D \mid H)$ y la evidencia $P(D)$. Así obtenemos la *distribución a posteriori* (en inglés, posterior) $P(H \mid D) \propto P(D \mid H)P(H)$.

<!--en:1382fa82-->
Dos variables $X$ e $Y$ son *condicionalmente independientes* dado $Z$ ($X \perp Y \mid Z$) si $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$. El condicionamiento puede eliminar o introducir dependencia (:numref:`fig_prob_explaining_away`). Por ejemplo, observar una *causa común* $Z$, como la edad de un niño, elimina la correlación entre la talla de calzado y el nivel de lectura. Si observamos el estado presente $Y$ en una *cadena de Markov* $X \to Y \to Z$, el pasado $X$ y el futuro $Z$ son condicionalmente independientes. A la inversa, condicionar a un *efecto común* $Z$ introduce dependencia entre dos causas independientes. Este fenómeno se conoce como *competencia entre causas* (en inglés, explaining away). Por ejemplo, saber que un paciente hospitalizado tiene una fractura reduce la probabilidad de que haya ingresado por cáncer de pulmón.

<!--en:f6a16d94-->
![El condicionamiento modifica la dependencia. Una causa común $Z$ hace que $X$ e $Y$ sean dependientes. Al observar $Z$, desaparece esa dependencia. En una cadena, $X$ y $Z$ son independientes dado $Y$. Un efecto común $Z$ tiene causas independientes que pasan a ser dependientes al observar $Z$.](../img/probability-explaining-away.svg)

<!--en:02da8c89-->
### Ejemplo de pruebas diagnósticas

<!--en:b1037728-->
Supongamos que un paciente se somete a una prueba de detección del VIH cuyo resultado es $D_1 \in \{0, 1\}$. La variable $H \in \{0, 1\}$ indica si el paciente tiene el VIH. La prueba tiene una sensibilidad del $100\%$ y una tasa de falsos positivos del $1\%$:

<!--en:f9874071-->
| $P(D_1 \mid H)$ | $H=1$ (con VIH) | $H=0$ (sin VIH) |

<!--en:97ba14ac-->
| resultado positivo, $D_1 = 1$ | 1.00 | 0.01 |

<!--en:a2f58449-->
| resultado negativo, $D_1 = 0$ | 0.00 | 0.99 |

<!--en:44608e23-->
Supongamos que la prevalencia en la población es $P(H = 1) = 0.0015$ ($P(H = 0) = 0.9985$) y que el paciente da positivo ($D_1 = 1$). Por marginalización obtenemos $P(D_1 = 1) = 0.01(0.9985) + 1(0.0015) = 0.011485$. Al aplicar el teorema de Bayes, obtenemos

<!--en:d4bea9ed-->
En un grupo de $10{,}000$ personas (:numref:`fig_prob_natural_freq`), las $15$ personas con VIH dan positivo, pero también da positivo el $1\%$ de las $9{,}985$ personas sin VIH ($\approx 100$ falsos positivos). Por tanto, solo el $15 / 115 \approx 13\%$ de los resultados positivos corresponde a personas con VIH.

<!--en:bb6b676b-->
![Resultados de la prueba del VIH en 10 000 personas. Las 15 personas con VIH dan positivo, al igual que unas 100 de las 9985 personas sin VIH. Por tanto, de unos 115 resultados positivos, solo 15 son correctos.](../img/probability-natural-frequencies.svg)

<!--en:d4a11661-->
Supongamos ahora que una prueba de seguimiento $D_2$, con sensibilidad $P(D_2 = 1 \mid H = 1) = 0.98$ y tasa de falsos positivos $P(D_2 = 1 \mid H = 0) = 0.03$, también da positivo. Si $D_1$ y $D_2$ son condicionalmente independientes dado $H$, la tasa conjunta de falsos positivos baja a $0.01 \cdot 0.03 = 0.0003$ y la sensibilidad conjunta es $1 \cdot 0.98 = 0.98$. Por marginalización obtenemos $P(D_1 = 1, D_2 = 1) = 0.0003(0.9985) + 0.98(0.0015) = 0.00176955$. Según el teorema de Bayes, con el segundo resultado positivo la probabilidad a posteriori de infección (:numref:`fig_prob_update`) aumenta a

<!--en:c1784fa1-->
Al simular dos millones de pacientes virtuales, obtenemos una proporción empírica de infección en torno a $0.82\text{--}0.83$ entre quienes dan positivo en ambas pruebas. Un error estándar corresponde a un margen aproximado de $\pm 0.006$ ($\sqrt{0.83 \cdot 0.17 / 3500}$). La proporción observada dista a lo sumo dos errores estándar del valor teórico $0.8307$ en el grupo de $\approx 3{,}500$ pacientes con dos resultados positivos:

<!--en:d7015574-->
![Probabilidad de infección por VIH en tres momentos: a priori, tras un resultado positivo y tras dos resultados positivos de pruebas condicionalmente independientes dado el estado de infección.](../img/probability-bayes-update.svg)

<!--en:30ac03ff-->
## Resumen

<!--en:50d0cf2b-->
La probabilidad parte de un modelo para calcular la probabilidad de los distintos resultados. La estadística recorre el camino inverso y parte de los datos observados para inferir propiedades del proceso que los genera. A partir de los tres axiomas de Kolmogorov, podemos obtener una distribución marginal sumando las probabilidades conjuntas $P(X, Y)$ sobre todos los valores de una variable. Si las variables son independientes, la distribución conjunta se factoriza como $P(X)P(Y)$. La esperanza $\mathbb{E}[X]$ siempre es lineal. La varianza $\textrm{Var}(X) = \mathbb{E}[(X-\mu)^2]$ es aditiva para variables independientes. Por tanto, la media de $n$ observaciones independientes con la misma desviación estándar tiene un error estándar de $\sigma/\sqrt{n}$. Al expresar las desviaciones en errores estándar, vemos por qué una frecuencia de caras de $56/100$ ($1.2$ errores estándar) es una fluctuación habitual por azar, mientras que una de $5{,}600/10{,}000$ ($12$ errores estándar) es un indicio concluyente de sesgo. Al reunir más datos, la incertidumbre *epistémica* disminuye en proporción a $1/\sqrt{n}$ y la incertidumbre *aleatoria* permanece constante. Por último, el teorema de Bayes $P(H \mid D) = P(D \mid H)P(H)/P(D)$ permite actualizar las probabilidades a priori a partir de los datos observados. En el ejemplo de la prueba de detección, la enfermedad es poco frecuente (prevalencia del $0.15\%$ y tasa de falsos positivos del $1\%$). Tras un resultado positivo, la probabilidad a posteriori de infección es de apenas el $13.1\%$. Un segundo resultado positivo la eleva al $83.1\%$ si los resultados de ambas pruebas son condicionalmente independientes dado el estado de infección.

<!--en:2294243a-->
## Ejercicios

<!--en:1d2fb6a6-->
1. **Rendimiento y riesgo de una cartera.** Suponga que gestiona una cartera de $n$ acciones. El vector de rendimientos $\mathbf{s} \in \mathbb{R}^n$ es aleatorio y tiene media $\boldsymbol{\mu} = \mathbb{E}[\mathbf{s}]$ y matriz de covarianza $\boldsymbol{\Sigma}$. Invierte una fracción $\alpha_i \geq 0$ de su capital en la acción $i$, con $\sum_i \alpha_i = 1$.
    1. Calcule la esperanza y la varianza del rendimiento de la cartera $\boldsymbol{\alpha}$.
    1. Suponga que el rendimiento de cada acción tiene varianza $\sigma^2$ y que los rendimientos de cada par de acciones distintas tienen correlación $\rho \geq 0$. Calcule la varianza del rendimiento de una cartera con pesos iguales ($\alpha_i = 1/n$) y su límite cuando $n \to \infty$. Compare el resultado para $\rho = 0$ con la :eqref:`eq_prob_var_phat`.
    1. (Opcional.) Formule un problema de optimización que maximice el rendimiento esperado con la restricción de que la varianza no supere una cota dada. Este es el problema de la [cartera de Markowitz](https://en.wikipedia.org/wiki/Markowitz_model) :cite:`Markowitz.1952`. En la :numref:`sec_mdl-constrained-optimization-duality` se desarrollan métodos para resolver problemas con restricciones de este tipo.

<!--en:e424b986-->
1. [code] **Desigualdad de Chebyshev para el estimador de la probabilidad de cara.** La :eqref:`eq_prob_var_phat` da la varianza de la frecuencia de caras $\hat{p}$ tras $n$ lanzamientos.
    1. Para una moneda equilibrada y $n = 100$, use la desigualdad de Chebyshev para acotar $P(|\hat{p} - p| \geq 0.1)$.
    1. Simule 10 000 series de 100 lanzamientos para estimar la misma probabilidad. Compare la estimación con la cota y explique la diferencia.
    1. Determine cuántos lanzamientos exige la desigualdad de Chebyshev para garantizar que $P(|\hat{p} - p| \geq 0.01) \leq 0.05$ si la moneda está equilibrada. Compare esa cantidad con el valor de $n$ para el que el propio error estándar $\sqrt{p(1-p)/n}$ es igual a $0.01$.

<!--en:822f8189-->
1. **Comparación de dos clasificadores.** ● Se evalúan dos clasificadores con el mismo conjunto de prueba de $n = 10{,}000$ imágenes. El clasificador A acierta en 9050 imágenes y el clasificador B en 9000. Considere las imágenes de prueba como observaciones independientes.
    1. Calcule el error estándar de la exactitud de cada clasificador.
    1. Suponga que las dos estimaciones de la exactitud son independientes y calcule el error estándar de su diferencia. ¿Es grande la diferencia de $0.005$ en comparación con el ruido?
    1. Como ambos clasificadores se evalúan con las mismas imágenes, la comparación es pareada y no podemos dar por supuesta la independencia de las dos estimaciones. Suponga que los clasificadores discrepan en 300 imágenes. A acierta en 175 de ellas y B en 125. Para la imagen $i$, defina $Z_i = 1$ si solo acierta A, $Z_i = -1$ si solo acierta B y $Z_i = 0$ en los demás casos. Así, la diferencia entre las dos exactitudes es la media de los valores $Z_i$. Calcule el error estándar de esta media y compárelo con el del apartado anterior.
    1. Use $\textrm{Var}(X - Y) = \textrm{Var}(X) + \textrm{Var}(Y) - 2\,\textrm{Cov}(X, Y)$ para explicar la diferencia. ¿Qué signo tiene la covarianza entre los indicadores de acierto de ambos clasificadores en una misma imagen? ¿Por qué?

<!--en:8c8c6158-->
1. **Factorización de una cadena.** Sean $X$, $Y$ y $Z$ variables aleatorias tales que $Z$ es condicionalmente independiente de $X$ dado $Y$, como en la cadena de la :numref:`fig_prob_explaining_away`.
    1. Escriba la probabilidad conjunta $P(X, Y, Z)$ como un producto de factores, cada uno de los cuales depende a lo sumo de dos de las variables.
    1. Generalice el resultado a una secuencia $X_1, \ldots, X_T$ en la que cada $X_t$ dependa de las variables anteriores solo a través de $X_{t-1}$. ¿Cuántos números se necesitan para especificar la distribución conjunta si cada $X_t$ toma $k$ valores? ¿Cuántos se necesitan para una distribución conjunta arbitraria de $T$ variables de ese tipo?

<!--en:3d5abd85-->
1. **Condicionamiento a un efecto común.** Lance dos monedas equilibradas de forma independiente. Use $X, Y \in \{0, 1\}$ para indicar si salió cara en la primera y en la segunda moneda, respectivamente. Sea $Z = \max(X, Y)$ la variable indicadora de que salió al menos una cara. Calcule $P(X = 1)$, $P(X = 1 \mid Z = 1)$ y $P(X = 1 \mid Z = 1, Y = 1)$. Use estos valores para decidir si $X$ e $Y$ son condicionalmente independientes dado $Z = 1$. Relacione el cambio del segundo valor al tercero con la :numref:`fig_prob_explaining_away`.

<!--en:1f0dc65d-->
1. **Una segunda prueba correlacionada con la primera.** ● Retome el ejemplo de la :numref:`subsec_probability_hiv_app` con dos pruebas nuevas. Sus resultados son condicionalmente independientes en pacientes con VIH, pero son dependientes en pacientes sin VIH. Cada prueba por separado tiene una tasa de falsos positivos del 10 % y una tasa de falsos negativos del 1 %:

   $$P(D_i = 1 \mid H = 0) = 0.1, \quad P(D_i = 0 \mid H = 1) = 0.01 \quad \textrm{for } i = 1, 2.$$

   Para $H = 1$, la distribución conjunta se factoriza como $P(D_1, D_2 \mid H = 1) = P(D_1 \mid H = 1)\, P(D_2 \mid H = 1)$. Para $H = 0$, la dependencia entre los resultados viene dada por $P(D_1 = D_2 = 1 \mid H = 0) = 0.02$. Como antes, la probabilidad inicial es $P(H = 1) = 0.0015$.
    1. Calcule la tabla de probabilidad conjunta de $D_1$ y $D_2$ dado $H = 0$.
    1. Deduzca la probabilidad de que el paciente tenga VIH tras dar positivo en la primera prueba y antes de que se le haga la segunda.
    1. Deduzca la probabilidad de que el paciente tenga VIH tras dar positivo en ambas pruebas.
    1. Repita el cálculo anterior para dos pruebas cuyos resultados también sean condicionalmente independientes dado $H = 0$. Explique por qué difieren las dos probabilidades a posteriori de infección.

<!--en:153ec9f7-->
1. **Las estadísticas de un abogado defensor.** Un sospechoso tenía antecedentes documentados de maltrato a su esposa, a quien posteriormente asesinaron. Su abogado sostiene que, según las estadísticas, solo uno de cada mil hombres que maltratan a su esposa acaba por asesinarla. Por eso, argumenta que los antecedentes de maltrato son un indicio débil de culpabilidad y que el jurado debería absolver al sospechoso. Use $M$ para representar «el sospechoso asesinó a su esposa», $K$ para «alguien asesinó a su esposa» y $B$ para «el sospechoso tenía antecedentes de maltrato a su esposa».
    1. Exprese con esta notación la cifra de uno de cada mil que cita el abogado y la probabilidad a posteriori de culpabilidad. Indique qué probabilidad usa el abogado y cuál debería usar.
    1. Considere el período al que se refiere la estadística del abogado. Suponga que, si una mujer sufre maltrato por parte de su marido, la probabilidad de que alguien distinto del marido la asesine durante ese período es de $10^{-5}$. Calcule la probabilidad a posteriori de culpabilidad y compárela con la cifra del abogado.

    *Adaptado del curso 18.05 del MIT, [problem set 7](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset07_sol.pdf), problema 4.*

<!--en:28f298cb-->
[Discusiones](https://d2l.discourse.group/t/36)

<!--en:f725f385-->
[Discusiones](https://d2l.discourse.group/t/37)

<!--en:52633beb-->
[Discusiones](https://d2l.discourse.group/t/198)

<!--en:11272efa-->
[Discusiones](https://d2l.discourse.group/t/17971)

<!--en:f5de5028-->
Probabilidad y estadística. Razonamiento bajo incertidumbre en el aprendizaje automático<br>**incertidumbre aleatoria frente a epistémica · distribuciones y condicionamiento · teorema de Bayes · esperanza y covarianza · barras de error de $\sigma/\sqrt{n}$**

<!--en:27d2cbe9-->
::: {.slide title="Por qué la probabilidad y la estadística son el lenguaje del aprendizaje automático"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:92c3aaaf-->
- **Predicciones calibradas y pérdidas:** Las salidas $P(Y \mid \mathbf{x})$ de la función softmax cuantifican el riesgo predictivo. La entropía cruzada y el error cuadrático medio (MSE) se derivan directamente de maximizar la verosimilitud $P(\mathcal{D} \mid \mathbf{w})$.

<!--en:25686f2a-->
- **Entrenamiento y evaluación con Monte Carlo:** El SGD con minilotes estima $\nabla \mathbb{E}[\ell]$ a partir de $B = 256$ ejemplos. Los errores estándar $\sigma/\sqrt{n}$ permiten distinguir las mejoras reales del ruido del conjunto de prueba.

<!--en:6eefb9d8-->
- **Dualidad entre el problema directo y el inverso:** La probabilidad predice los datos a partir de un parámetro conocido $\boldsymbol{\theta}$. La estadística infiere $\hat{\boldsymbol{\theta}}$ y sus barras de error a partir de los datos $\mathcal{D}$.

<!--en:9e26fdc0-->
::: {.slide title="Dos fuentes de incertidumbre: aleatoria y epistémica"}

<!--en:c5327de9-->
[Tipos de incertidumbre]{.kicker}

<!--en:724ae8fe-->
- **Incertidumbre de los datos (aleatoria e *irreducible*):** Azar o ambigüedad inherentes a la observación.
  - Aunque se sepa que la moneda está equilibrada ($p = 0.5$), en el siguiente lanzamiento las probabilidades siguen siendo 50/50.
  - Si al clasificar una imagen borrosa de Fashion-MNIST de $28 \times 28$ las personas se dividen en una proporción de 60/40 entre *suéter* y *abrigo*, la imagen sigue siendo ambigua por muchas imágenes de entrenamiento que se reúnan.

<!--en:f43613bf-->
- **Incertidumbre del modelo (epistémica y *reducible*):** Se desconocen los valores verdaderos de los parámetros ($p$ o los pesos $\mathbf{w}$) porque el tamaño de la muestra $n$ es finito.
  - La incertidumbre disminuye a un ritmo de **$1/\sqrt{n}$** a medida que se reúnen más datos.

<!--en:262cf78b-->
::: {.slide title="Muestreo y frecuencias empíricas"}

<!--en:80dfa118-->
[De los modelos a los datos]{.kicker}

<!--en:c1c41b79-->
El **muestreo** consiste en extraer realizaciones de una distribución $P$. En $n$ lanzamientos independientes de una moneda equilibrada con $P = (0.5, 0.5)$, el vector de recuentos sigue una **distribución multinomial**:

<!--en:5c4c0934-->
- Al dividir los recuentos observados por $n$, se obtiene el vector de **frecuencias** empíricas $\hat{P}_n = \textrm{counts}/n$, un estimador del vector de probabilidades verdaderas $P = (0.5, 0.5)$.

<!--en:ebc6bbfe-->
- En un solo experimento de $100$ lanzamientos, los recuentos suelen apartarse de $(50, 50)$ en varias caras de más o de menos:

<!--en:b95b7f4e-->
- En cinco experimentos independientes de $100$ lanzamientos, $\hat{p}_n$ fluctúa de forma perceptible alrededor de $0.50$. Con $n = 10{,}000$, las fluctuaciones se reducen a la décima parte ($\approx \pm 0.005$):

<!--en:2419d8f6-->
::: {.slide title="Ley de los grandes números: convergencia de la frecuencia relativa tras cada lanzamiento"}

<!--en:6acdd8cf-->
[Consistencia asintótica]{.kicker}

<!--en:4853ed3d-->
- La frecuencia relativa $\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i$, calculada tras cada lanzamiento $n = 1, 2, \ldots, 10{,}000$ con `cumsum`, ilustra la **ley de los grandes números (LLN)**:
  $$\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{n \to \infty} p = 0.5$$

<!--en:879ae180-->
- Al principio, con $n < 100$, las fluctuaciones son grandes, pero a medida que $n \to 10{,}000$, la curva empírica se estabiliza cerca de $P(\textrm{heads}) = 0.5$.

<!--en:b6b320fb-->
**La cuestión pendiente:** La LLN garantiza la convergencia *a largo plazo* cuando $n \to \infty$, pero no indica **con qué rapidez** disminuye el error de estimación para valores finitos de $n$.

<!--en:7cbca09a-->
::: {.slide title="¿Con qué rapidez convergen las estimaciones empíricas? La envolvente 1/√n"}

<!--en:f733ea99-->
[Tasa de convergencia]{.kicker}

<!--en:d3f26f29-->
- Al simular $1{,}000$ experimentos para cada tamaño de muestra $n \in \{10, 100, 1{,}000, 10{,}000\}$, se observa una recta de **pendiente $-1/2$** en un gráfico con escala logarítmica en ambos ejes:
  $$\textrm{std}(\hat{p}_n) = \frac{0.5}{\sqrt{n}}$$

<!--en:b8a497c7-->
- **El costo cuadrático de la precisión:**
  - Para reducir el error estándar a la mitad (**$2\times$**), se necesita **$4\times$** la cantidad inicial de ejemplos de evaluación.
  - Para reducirlo a la décima parte (**$10\times$**), se necesita **$100\times$** la cantidad inicial de ejemplos ($n = 100 \to \pm 5\%$, $n = 10{,}000 \to \pm 0.5\%$).

<!--en:50db443f-->
- Para deducir esta ley de $1/\sqrt{n}$ a partir de principios básicos, se definen formalmente los eventos, las variables aleatorias, la esperanza y la varianza.

<!--en:d5ba0483-->
::: {.slide title="Espacios muestrales, eventos y axiomas de Kolmogorov"}

<!--en:9fb9ca65-->
[Fundamentos de la probabilidad]{.kicker}

<!--en:3751a251-->
- El **espacio muestral** $\mathcal{S}$ de un experimento aleatorio contiene todos sus resultados posibles. Un **evento** es cualquier subconjunto $\mathcal{A} \subseteq \mathcal{S}$.

<!--en:4b83eaae-->
- **Los tres axiomas de Kolmogorov** (1933):
  1. **No negatividad:** $P(\mathcal{A}) \ge 0$ para todo evento $\mathcal{A} \subseteq \mathcal{S}$.
  2. **Normalización:** $P(\mathcal{S}) = 1$ (y $P(\emptyset) = 0$).
  3. **Aditividad:** Para eventos mutuamente excluyentes ($\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$), se cumple $P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$.

<!--en:fc2c3744-->
- **Regla del complemento ($P(\mathcal{A}^\complement) = 1 - P(\mathcal{A})$) y fórmula de inclusión-exclusión:**
  $$P(\mathcal{A} \cup \mathcal{B}) = P(\mathcal{A}) + P(\mathcal{B}) - P(\mathcal{A} \cap \mathcal{B})$$

<!--en:a7d6022d-->
*Lanzamiento de un dado ($\mathcal{S} = \{1,\ldots,6\}$):* Para $\mathcal{A} = \{2, 4, 6\}$ (resultado par) y $\mathcal{B} = \{5, 6\}$ (resultado $\ge 5$), la intersección es $\mathcal{A} \cap \mathcal{B} = \{6\}$. Por tanto, $P(\mathcal{A} \cup \mathcal{B}) = \frac{3}{6} + \frac{2}{6} - \frac{1}{6} = \frac{2}{3}$.

<!--en:06c4d216-->
::: {.slide title="Variables aleatorias discretas y continuas"}

<!--en:300af185-->
[Variables aleatorias y distribuciones]{.kicker}

<!--en:f4780548-->
- Una **variable aleatoria** $X: \mathcal{S} \to \mathbb{R}$ asigna un número a cada resultado. Por ejemplo, a cada una de las $2^{100}$ secuencias de lanzamientos de una moneda le asigna su número de caras, un valor de $\{0, \ldots, 100\}$.

<!--en:9d9819b7-->
- **Discreta (función de masa de probabilidad):** A cada valor le corresponde una masa $P(X = v) \ge 0$, con $\sum_v P(X = v) = 1$ (p. ej., al aplicar la función softmax a las clases o a los tokens del vocabulario).

<!--en:8f3cbe73-->
- **Continua (función de densidad de probabilidad):** Se describe mediante una densidad $p(x) \ge 0$. La probabilidad de un intervalo es el **área bajo la curva** en ese intervalo:
  $$P(a \le X \le b) = \int_a^b p(x)\,dx, \quad \int_{-\infty}^{\infty} p(x)\,dx = 1$$
  Nota: $p(x)$ puede superar $1$, mientras que $P(X = x) = 0$ en cualquier punto.

<!--en:8ffd3b4f-->
::: {.slide title="Probabilidad conjunta, marginal y condicional"}

<!--en:ab69b515-->
[Regla de la suma y regla del producto]{.kicker}

<!--en:8b275ef2-->
- **Distribución conjunta $P(X = x, Y = y)$:** Probabilidad de que $X = x$ e $Y = y$ ocurran a la vez (tabla bidimensional cuyos elementos suman $1$).

<!--en:50f56265-->
- **Regla de la suma (marginalización):** Eliminar una variable de molestia o latente al sumar las probabilidades a lo largo del eje correspondiente (`sum(axis=1)`):
  $$P(X = x) = \sum_y P(X = x, Y = y)$$

<!--en:f8e831c3-->
- **Condicionamiento y regla del producto (o de la cadena):** Seleccionar la fila $X = x$ y dividir sus elementos por $P(X = x)$ para renormalizarlos:
  $$P(Y \mid X) = \frac{P(X, Y)}{P(X)} \iff P(X, Y) = P(Y \mid X)\,P(X)$$
  La aplicación sucesiva de la regla del producto da la factorización que usan los modelos de lenguaje autorregresivos para la probabilidad de una secuencia: $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$.

<!--en:1c01486f-->
::: {.slide title="Teorema de Bayes: inversión del condicionamiento"}

<!--en:8877c5c6-->
[Probabilidad inversa]{.kicker}

<!--en:0434ccb2-->
- Al escribir la distribución conjunta en ambos órdenes, $P(H, D) = P(D \mid H)P(H) = P(H \mid D)P(D)$, y dividir por $P(D)$, se obtiene el **teorema de Bayes**:
  $$P(H \mid D) = \frac{P(D \mid H)\,P(H)}{P(D)} = \frac{\textrm{likelihood} \times \textrm{prior}}{\textrm{evidence}}$$
  donde $P(D) = \sum_h P(D \mid H = h)\,P(H = h)$ normaliza la distribución a posteriori sobre el conjunto de hipótesis.

<!--en:08f5a2e4-->
- **Modelo directo $\to$ inferencia inversa:** Los modelos generativos especifican cómo las causas ocultas o las etiquetas $H$ producen las características observadas o los resultados de las pruebas $D$ ($P(D \mid H)$). El teorema de Bayes invierte el condicionamiento para inferir $P(H \mid D)$.

<!--en:8ec28ab9-->
::: {.slide title="Dependencia, independencia y «competencia entre causas»"}

<!--en:0f393ff5-->
[Estructura del grafo y condicionamiento]{.kicker}

<!--en:ad9bbd54-->
- **Independencia marginal ($X \perp Y$):** $P(X, Y) = P(X)P(Y)$.

<!--en:1df2d13d-->
- **Independencia condicional ($X \perp Y \mid Z$):** $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$. El condicionamiento puede *eliminar* o *crear* dependencia:
  1. **Causa común ($X \leftarrow Z \to Y$):** Las dos variables son marginalmente dependientes, pero son independientes una vez que se observa la causa común $Z$.
  2. **Cadena de Markov ($X \to Y \to Z$):** Pasado $X \perp$ futuro $Z$ dado el presente $Y$.
  3. **Efecto común ($X \to Z \leftarrow Y$, *competencia entre causas*):** Las causas independientes (lluvia $\perp$ riego por aspersión) pasan a tener una **dependencia negativa** cuando se observa el efecto común $Z = 1$ (césped mojado).

<!--en:9f73dcd8-->
::: {.slide title="Esperanza: centro de masa y estimadores insesgados"}

<!--en:45e66ad7-->
[Primer momento]{.kicker}

<!--en:02e2ca85-->
- La **esperanza** (la media $\mu = \mathbb{E}[X]$) es el centro de masa que se obtiene al ponderar cada valor por su probabilidad:
  $$\mathbb{E}[X] = \sum_x x\,P(X = x), \qquad \mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$$

<!--en:c42211d9-->
- *Ejemplos:* El rendimiento esperado de la inversión es $0.5(0) + 0.4(2) + 0.1(10) = 1.8$. Para una variable indicadora de Bernoulli $X \in \{0, 1\}$, se cumple $\mathbb{E}[X] = p$.

<!--en:b5510b37-->
- **Linealidad de la esperanza (se cumple siempre, incluso si $X, Y$ son dependientes):**
  $$\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$$
  Por tanto, $\mathbb{E}[\hat{p}_n] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$. Las frecuencias muestrales y los gradientes del SGD calculados con minilotes son estimadores **insesgados**.

<!--en:c3c77644-->
::: {.slide title="Varianza y desviación estándar como medidas de dispersión"}

<!--en:8269df49-->
[Segundo momento central]{.kicker}

<!--en:65d4ecb1-->
- La **varianza** mide la esperanza del cuadrado de la desviación respecto a $\mu = \mathbb{E}[X]$. La **desviación estándar** $\sigma = \sqrt{\mathrm{Var}(X)}$ expresa esa dispersión en las unidades originales de $X$:
  $$\mathrm{Var}(X) = \mathbb{E}\!\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$

<!--en:f5e046ac-->
- **Invariancia a traslaciones y escalamiento cuadrático:** $\mathrm{Var}(aX + b) = a^2\,\mathrm{Var}(X)$

<!--en:cda4da9c-->
- *Rendimiento de la inversión:* $\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$, por lo que $\mathrm{Var}(X) = 11.6 - 1.8^2 = 8.36$ ($\sigma \approx 2.9$).

<!--en:aec83d02-->
- *Variable indicadora de Bernoulli $X \in \{0, 1\}$:* Como $X^2 = X$, se cumple $\mathrm{Var}(X) = p - p^2 = p(1 - p) \le \frac{1}{4}$. El máximo se alcanza cuando $p = 0.5$.

<!--en:7e8bdda9-->
::: {.slide title="Covarianza, correlación y varianza de una media"}

<!--en:15c0aab1-->
[Variación conjunta y dependencia de 1/√n]{.kicker}

<!--en:0341ff07-->
- La **covarianza y la correlación** ($\rho = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$) cuantifican la asociación lineal entre dos variables:
  $$\mathrm{Cov}(X, Y) = \mathbb{E}\!\left[(X - \mu_X)(Y - \mu_Y)\right]$$

<!--en:ecb28b4e-->
- **Varianza de una suma:** Al desarrollar $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ se obtiene
  $$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X, Y)$$

<!--en:533580da-->
- **Por qué al promediar se divide la varianza por $n$:** Para $n$ observaciones independientes ($\mathrm{Cov} = 0$) con la misma varianza, las varianzas se suman ($\mathrm{Var}(\sum_{i=1}^n X_i) = n\sigma^2$). Al dividir la suma por $n$, su varianza se multiplica por $1/n^2$:
  $$\mathrm{Var}(\bar{X}_n) = \frac{\sigma^2}{n} \implies \mathrm{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$$

<!--en:1865614f-->
::: {.slide title="Desigualdad de Chebyshev, teorema del límite central y pruebas de sesgo"}

<!--en:0812d2b4-->
[Significación estadística]{.kicker}

<!--en:08c4e4c4-->
- Para una moneda equilibrada ($p = 0.5$), $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n} = 0.5/\sqrt{n}$. Comparación de la misma frecuencia $\hat{p} = 0.56$ con dos tamaños de muestra:
  - **$56/100$ lanzamientos con cara ($\mathrm{SE} = 0.05$):** La desviación de $0.06$ equivale a **$1.2\,\mathrm{SE}$** ($p\text{-value} \approx 0.27$, una fluctuación habitual por azar).
  - **$5{,}600/10{,}000$ lanzamientos con cara ($\mathrm{SE} = 0.005$):** La desviación de $0.06$ equivale a **$12\,\mathrm{SE}$** ($p\text{-value} \approx 0$, un indicio concluyente de que la moneda está sesgada).

<!--en:7b048ff4-->
- **Desigualdad de Chebyshev (cualquier distribución con varianza finita y positiva):** Para k positivo, $P(|X - \mu| \ge k\sigma) \le 1/k^2$ (para $k=2$, probabilidad total en las dos colas $\le 25\%$)

<!--en:a8c62a3f-->
- **Teorema del límite central (colas gaussianas para las medias):** Para muestras grandes, la media muestral $\bar{X}_n$ cae dentro de los márgenes $\pm 1\sigma / \pm 2\sigma / \pm 3\sigma$ en torno a la media poblacional con probabilidades aproximadas del **$68\% / 95\% / 99.7\%$**, respectivamente. Aquí los márgenes se expresan en unidades del error estándar de la media (intervalo de confianza aproximado del $95\%$: $\hat{p} \pm 1.96\,\mathrm{SE}$).

<!--en:cb8f37b3-->
::: {.slide title="Evaluación de clasificadores: ruido de los minilotes frente a comparaciones pareadas"}

<!--en:31e88643-->
[Evaluación en aprendizaje automático y barras de error]{.kicker}

<!--en:958e0905-->
El indicador de acierto de cada predicción de prueba sigue una distribución de Bernoulli. El error estándar de la proporción de aciertos es $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n}$:

<!--en:bd98f10b-->
- **Minilote ($n = 256$) frente a conjunto de prueba ($n = 10{,}000$) con $p = 0.90$:** En el minilote, $\mathrm{SE} \approx \mathbf{1.9\%}$ (una caída del $3\%$ es una fluctuación habitual). En el conjunto de prueba, $\mathrm{SE} = \mathbf{0.30\%}$.

<!--en:365f0b25-->
- **Ventaja de la evaluación pareada en el *mismo* conjunto de prueba:** Al comparar los aciertos de ambos clasificadores en $10{,}000$ imágenes, las $9{,}700$ coincidencias se cancelan en la diferencia ($\mathrm{Cov} > 0$). Así, $\mathrm{SE}(\hat{p}_A - \hat{p}_B)$ baja del $0.42\%$ al **$\mathbf{0.17\%}$** (mejora de $+0.5\%$ $= 2.9\,\mathrm{SE}$).

<!--en:247dd6d0-->
::: {.slide title="Ejemplo resuelto: omisión de la tasa base en la detección de enfermedades y anomalías"}

<!--en:c1a9134c-->
[El teorema de Bayes en la práctica]{.kicker}

<!--en:c56e8af6-->
- El resultado de la prueba diagnóstica es $D_1 \in \{0, 1\}$. La variable $H \in \{0, 1\}$ indica si la persona tiene el VIH. La prueba tiene una **sensibilidad del $100\%$** ($P(D_1{=}1 \mid H{=}1) = 1.00$) y una **especificidad del $99\%$** (la tasa de falsos positivos es $P(D_1{=}1 \mid H{=}0) = 0.01$). La prevalencia es $P(H{=}1) = 0.0015$.

<!--en:63dd198d-->
- Por la regla de la suma, $P(D_1{=}1) = 1.00(0.0015) + 0.01(0.9985)$ $= 0.011485$. Al aplicar el teorema de Bayes se obtiene
  $$P(H{=}1 \mid D_1{=}1) = \frac{0.0015}{0.011485} = \mathbf{0.1306} \;(13.1\%)$$

<!--en:d89a9fc6-->
- **¿Por qué es tan baja esta probabilidad?** De $10{,}000$ personas, las $15$ con VIH dan positivo, pero también da positivo el $1\%$ de las $9{,}985$ sin VIH. Esto supone **$\approx 100$ falsos positivos** ($15 / 115 \approx 13.1\%$).

<!--en:9abbc32a-->
::: {.slide title="Actualización bayesiana secuencial con resultados de pruebas correlacionados"}

<!--en:0da9f409-->
[Detección en dos etapas y simulación de Monte Carlo]{.kicker}

<!--en:8f39ef7a-->
- **Prueba de seguimiento $D_2$** (sensibilidad de $0.98$, tasa de falsos positivos de $0.03$). Bajo el supuesto de independencia condicional $D_1 \perp D_2 \mid H$, la tasa conjunta de falsos positivos baja a $0.01 \times 0.03 = 0.0003$:
  $$P(H{=}1 \mid D_1{=}1, D_2{=}1) = \frac{0.00147}{0.00147 + 0.00030} = \mathbf{0.8307}$$

<!--en:1d50146a-->
- **Errores correlacionados:** Si ambas pruebas comparten un mecanismo bioquímico que hace dependientes sus falsos positivos ($P(D_1{=}1, D_2{=}1 \mid H{=}0) > 0.0003$), las falsas alarmas se multiplican y la probabilidad a posteriori de infección disminuye (p. ej., al $32.9\%$ si la tasa conjunta de falsos positivos se multiplica por diez y llega a $0.003$).

<!--en:84c48cec-->
::: {.slide title="Repaso de conceptos: errores estándar y actualización bayesiana"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:9268f8b6-->
Poner a prueba la intuición con tres problemas prácticos de diseño en aprendizaje automático:

<!--en:0c168fc2-->
1. **Tamaño del conjunto de prueba:** Un clasificador tiene una exactitud de $p \approx 0.90$. ¿Cuántos ejemplos de prueba $n$ se necesitan para obtener un error estándar de $\mathrm{SE}(\hat{p}_n) = 0.005$ ($0.5\%$)? ¿Cuántos se necesitan para $\mathrm{SE} = 0.0025$?

<!--en:015aa304-->
2. **Competencia entre causas:** Se lanzan de forma independiente dos monedas equilibradas. Las variables $X, Y \in \{0, 1\}$ indican si sale cara en cada una. Se observa $Z = \max(X, Y) = 1$ (sale al menos una cara). ¿Cuánto vale $P(X = 1 \mid Z = 1)$ y cómo cambia si después se observa $Y = 1$?

<!--en:b2c31618-->
3. **Cambio de la distribución a priori:** Si la primera prueba del VIH (sensibilidad del $100\%$, tasa de falsos positivos del $1\%$) se usa en una clínica que atiende a pacientes de alto riesgo, donde la prevalencia es $P(H = 1) = 0.01$ ($1\%$) en vez del $0.15\%$, ¿cuánto vale $P(H = 1 \mid D_1 = 1)$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:dc4b901c-->
1. $\sqrt{0.9 \times 0.1 / n} = 0.005 \implies n = 0.09 / 0.000025 = \mathbf{3{,}600}$ imágenes. Para reducir $\mathrm{SE}$ a la mitad, hasta $0.0025$, se necesita $4\times$ la cantidad inicial de datos, es decir, **$\mathbf{14{,}400}$** imágenes.

<!--en:555b5988-->
2. $P(X = 1 \mid Z = 1) = \mathbf{2/3}$ (dos de los tres resultados de $\{(1,0), (0,1), (1,1)\}$). Observar $Y = 1$ *basta para explicar* $Z = 1$, por lo que $P(X = 1 \mid Z = 1, Y = 1)$ vuelve a bajar a **$\mathbf{1/2}$**.

<!--en:0b39d077-->
3. $P(H = 1 \mid D_1 = 1) = \frac{1.00 \times 0.01}{1.00(0.01) + 0.01(0.99)} = \frac{0.01}{0.0199} \approx \mathbf{50.3\%}$ (la proporción entre verdaderos positivos y falsos positivos es ahora de aproximadamente $1{:}1$).

<!--en:97369ca1-->
::: {.slide title="Resumen de las herramientas probabilísticas y sus usos en el aprendizaje profundo"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:0df08f04-->
| Concepto o regla | Expresión matemática | Escala o comportamiento | Uso principal en el aprendizaje profundo |

<!--en:cbf6a3dc-->
| **Marginalización (regla de la suma)** | $P(X) = \sum_y P(X, Y)$ | Elimina un eje al sumar (`sum(axis=...)`) | Promedios sobre variables latentes y entre los modelos de un conjunto |

<!--en:2df3342e-->
| **Regla de la cadena (regla del producto)** | $P(X, Y) = P(Y \mid X)\,P(X)$ | Factorización exacta de cualquier distribución conjunta $P(\mathbf{x})$ | LLM autorregresivos $\prod_t P(x_t \mid x_{<t})$ |

<!--en:e5e74da6-->
| **Teorema de Bayes** | $P(H \mid D) = \frac{P(D \mid H)P(H)}{P(D)}$ | Distribución a posteriori $\propto$ verosimilitud $\times$ distribución a priori | Estimación MAP y detección de anomalías y enfermedades |

<!--en:d42c3d5d-->
| **Linealidad de la esperanza** | $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ | Se cumple incluso si $X, Y$ son dependientes | Estimaciones insesgadas del gradiente en el SGD con minilotes |

<!--en:ccdf4e8f-->
| **Error estándar de una media** | $\mathrm{SE}(\bar{X}_n) = \sigma / \sqrt{n}$ | $4\times$ la cantidad de datos $\to \frac{1}{2}$ del error inicial. $100\times$ la cantidad de datos $\to \frac{1}{10}$ del error inicial | Elección del tamaño del conjunto de prueba y comparaciones pareadas de modelos |

<!--en:47b5876e-->
| **Incertidumbre aleatoria frente a epistémica** | Ruido de los datos frente a desconocimiento de los parámetros | Aleatoria (irreducible) y epistémica ($\propto 1/\sqrt{n}$) | Calibración de la función softmax frente a recopilación activa de datos |
