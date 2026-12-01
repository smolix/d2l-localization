<!--en:3644fdb1-->
# Máxima verosimilitud

<!--en:e92cc6a3-->
Supongamos que lanzamos una moneda trece veces y obtenemos nueve caras y cuatro cruces. Cualquiera estimaría la probabilidad de cara como $9/13\approx 0.69$. Sin embargo, surgen de inmediato dos preguntas naturales: ¿por qué ese número en concreto y cuánto deberíamos confiar en él? ¿Podría seguir siendo equilibrada la moneda?

<!--en:c68c9c18-->
Un solo principio responde a ambas preguntas: elegir los parámetros bajo los cuales los datos observados son más probables. Este es el principio de *máxima verosimilitud* (en inglés, maximum likelihood), y subyace a casi todas las pérdidas de entrenamiento de este libro. En el caso de la moneda, devuelve $9/13$. En una red neuronal, convierte un supuesto sobre el ruido en los valores objetivo en la pérdida que minimizamos: tanto el error cuadrático como la entropía cruzada, que los capítulos anteriores adoptaron porque funcionan bien, surgen de este modo. Resulta notable que la misma pérdida también indique con qué precisión fijan los datos los parámetros. Cuanto más acusada sea la curvatura de la pérdida en torno a su mínimo, más pequeña será la barra de error; en nuestra moneda, esa curvatura determinará si trece lanzamientos bastan para descartar que sea equilibrada.

<!--en:cc540d0a-->
Antes, en la :numref:`sec_mdl-statistics` medimos el error de estimadores dados en forma cerrada, como una media muestral o una proporción muestral. Aquí el estimador queda definido por un problema de optimización, y su barra de error se obtiene directamente de la propia pérdida. Primero mostramos cómo las pérdidas habituales de capítulos anteriores se deducen de la máxima verosimilitud. Después pasamos al núcleo de la sección: ¿qué exactitud tiene la estimación de máxima verosimilitud? Su resultado principal —que el error de estimación se vuelve gaussiano a medida que crece la muestra, con una varianza determinada por la curvatura de la pérdida— es el que conviene recordar. Por último, observar tres caras seguidas muestra qué falla cuando los datos son escasos y cómo una creencia previa antes de ver los datos se convierte en un regularizador. Los modelos en los que parte de cada observación está oculta se tratan en la :numref:`sec_mdl-latent-em-elbo`.

<!--en:41bbec26-->
## El principio de máxima verosimilitud

<!--en:00296956-->
Un modelo probabilístico asigna una probabilidad a cada conjunto de datos que podría haber generado. Una vez que tenemos los datos en la mano, invertimos este punto de vista: mantenemos fijos los datos observados y preguntamos cuán probables son bajo cada configuración candidata de los parámetros.

<!--en:08a25fd0-->
Sea $\boldsymbol{\theta}$ el conjunto de parámetros de un modelo y $X$ el conjunto de datos observado. La **verosimilitud** (en inglés, likelihood) es la probabilidad de los datos observados (o, para datos continuos, su densidad) vista como una función de los parámetros, $P(X\mid\boldsymbol{\theta})$. La **estimación de máxima verosimilitud** (en inglés, maximum likelihood estimate, MLE) es la configuración de parámetros que maximiza esta función,

<!--en:87107ceb-->
Entre todos los parámetros candidatos, la estimación MLE es aquella bajo la cual lo que observamos en realidad resultaba más probable. Observemos que esta regla trata $\boldsymbol{\theta}$ como una constante desconocida y no como una variable aleatoria: asigna probabilidades a conjuntos de datos, nunca a valores de los parámetros. Esa distinción cobrará importancia cuando introduzcamos distribuciones a priori en la :numref:`subsec_mdl-map`.

<!--en:9de53f69-->
### La moneda

<!--en:72271f94-->
Una moneda sesgada es el modelo más sencillo en el que podemos desarrollar este principio por completo. Su único parámetro es la probabilidad $\theta$ de obtener cara. En la :numref:`sec_mdl-distributions` llamamos $p$ a este número; ahora que es una incógnita por estimar, escribimos $\theta$. Como los lanzamientos son independientes, sus probabilidades se multiplican, de modo que una secuencia concreta con $n_H$ caras y $n_T$ cruces tiene probabilidad

<!--en:b9162c58-->
Vista como función de $\theta$, esta expresión es la verosimilitud. Para nuestra secuencia de trece lanzamientos HHHTHTTHHHHHT, con $n_H=9$ caras y $n_T=4$ cruces, resulta $\theta^9(1-\theta)^4$. Una moneda equilibrada asigna a esta secuencia una probabilidad de $2^{-13}\approx 1.2\times10^{-4}$, mientras que una moneda con $\theta=9/13$ le asigna $3.3\times10^{-4}$, aproximadamente $2.7$ veces más.

<!--en:e8a8035e-->
Para localizar el máximo, tomamos primero el logaritmo. Como el logaritmo es estrictamente creciente, no altera la posición del máximo y convierte el producto en una suma muy fácil de derivar. Al igualar la derivada a cero obtenemos

<!--en:f845be7a-->
Los extremos $\theta=0$ y $\theta=1$ asignan probabilidad cero a cualquier secuencia que contenga tanto caras como cruces, de modo que el máximo debe situarse en el interior $(0,1)$, y este punto estacionario es efectivamente el maximizador global. Al repetir el mismo cálculo para la verosimilitud general de la :eqref:`eq_mdl-coin-like` obtenemos

<!--en:99261961-->
La estimación MLE del sesgo de una moneda es la frecuencia observada de caras, tal como dicta la intuición. Sin embargo, conviene fijarse en la derivada: si codificamos cada lanzamiento como $x\in\{0,1\}$ (con $x=1$ para cara y $x=0$ para cruz), la derivada es una suma de un término por lanzamiento, $x/\theta-(1-x)/(1-\theta)$. Cada término es el gradiente de la log-probabilidad de una sola observación, y cobrará protagonismo cuando midamos la exactitud de $\hat\theta$.

<!--en:cc6aa2b7-->
Supongamos ahora que la misma frecuencia proviniera de diez veces más lanzamientos: $90$ caras de $130$. La estimación puntual no puede cambiar, ya que solo depende del cociente. Lo que cambia es la nitidez con la que los datos la identifican. A continuación representamos ambas verosimilitudes, dividiendo cada una por su máximo para que las dos curvas compartan un único eje vertical.

<!--en:725f24b2-->
Ambas curvas alcanzan su máximo en $9/13\approx 0.69$, pero la segunda es aproximadamente tres veces más estrecha. Más adelante en esta sección convertiremos la anchura de este pico en una barra de error precisa.

<!--en:621112da-->
### La log-verosimilitud negativa

<!--en:90c51331-->
La moneda nos dio una respuesta en forma cerrada. Un modelo con millones de parámetros no la tiene, por lo que debemos optimizar numéricamente, y en aritmética de punto flotante la verosimilitud directa resulta inutilizable. Con $n$ puntos de datos independientes, es un producto de $n$ probabilidades,

<!--en:c899d086-->
cada una en $[0,1]$. El producto de mil millones de factores cercanos a $1/2$ es aproximadamente $(1/2)^{10^9}$, valor que sufre un subdesbordamiento a cero en cualquier formato de punto flotante mucho antes de que podamos calcular un gradiente.

<!--en:2f3b9197-->
Al tomar el logaritmo, ese producto se convierte en una suma que se mantiene holgadamente dentro del intervalo representable:

<!--en:422baa99-->
Maximizar la verosimilitud equivale, por tanto, a maximizar la *log-verosimilitud* $\log P(X\mid\boldsymbol{\theta})$. Como las rutinas de optimización están pensadas para minimizar pérdidas en lugar de maximizar objetivos, invertimos el signo y definimos la **log-verosimilitud negativa** (en inglés, negative log-likelihood, NLL):

<!--en:bd443aad-->
La NLL es una suma de un término por observación que mide la sorpresa del modelo ante cada punto de datos. Para la moneda adopta la forma $\ell(\theta) = -\big(n_H\log\theta + n_T\log(1-\theta)\big)$, y nada nos impide minimizarla mediante descenso de gradiente como si no existiera forma cerrada. A continuación ejecutamos descenso de gradiente sobre casi nueve millones de lanzamientos y comparamos el resultado con $n_H/(n_H+n_T)$.

<!--en:f3aa628c-->
El descenso de gradiente alcanza $0.9713$ y coincide con la frecuencia observada en todos los dígitos impresos. La tasa de aprendizaje $10^{-9}$ parece diminuta, y sumar la pérdida nos obliga a usarla: el gradiente de una pérdida sumada sobre casi nueve millones de lanzamientos arrastra un factor $n$, de modo que el mayor tamaño de paso estable se reduce en la misma proporción (véase la :numref:`subsec_mdl-quadratic-model`). Por eso las pérdidas por minilote a lo largo de este libro promedian sobre los ejemplos en lugar de sumarlos.

<!--en:12d31a22-->
Tomar el logaritmo también da al gradiente una forma aditiva limpia,

<!--en:1514f5ea-->
con un término independiente por ejemplo, mientras que aplicar la regla del producto directamente a la verosimilitud produciría $n$ productos de $n-1$ factores. En consecuencia, un minilote aleatorio de ejemplos proporciona una estimación insesgada de $\nabla\ell$, que es lo que hace posible el descenso de gradiente estocástico.

<!--en:9dab9615-->
## Pérdidas como log-verosimilitudes negativas

<!--en:c6d5823b-->
En el caso de la moneda, dedujimos la NLL directamente a partir de un modelo probabilístico. En capítulos anteriores, en cambio, formulamos directamente pérdidas de entrenamiento como el error cuadrático y la entropía cruzada y las usamos porque funcionaban. La mayoría de esas pérdidas estándar resultan ser log-verosimilitudes negativas encubiertas, lo que significa que elegir una función de pérdida equivale a elegir un modelo probabilístico de los datos.

<!--en:c902b856-->
### Entropía cruzada y cota inferior de entropía

<!--en:0b93d8d9-->
La pérdida de entrenamiento de un clasificador es una NLL promedio, y su curva de entrenamiento suele estabilizarse en un valor positivo en lugar de llegar a cero. Para entender qué representa ese valor y cuánto puede descender, reescribamos la NLL promedio como una suma sobre los resultados distintos en lugar de sobre los ejemplos individuales. Sea $\hat p_{\textrm{data}}$ la *distribución empírica* de la muestra: un resultado $x$ que aparece $n_x$ veces entre las $n$ observaciones recibe la probabilidad $\hat p_{\textrm{data}}(x) = n_x/n$, es decir, su frecuencia observada. Para la secuencia de la moneda, $\hat p_{\textrm{data}}(\textrm{H}) = 9/13$ y $\hat p_{\textrm{data}}(\textrm{T}) = 4/13$.

<!--en:aae716fc-->
Ahora reagrupamos la suma sobre los puntos de datos en una suma sobre *resultados distintos* y reunimos todas las observaciones con $x_i = x$. En el caso de la moneda, las nueve caras se agrupan en nueve copias de $\log p_{\boldsymbol{\theta}}(\textrm{H})$, de modo que cara entra en el promedio con peso $9/13$ y cruz con peso $4/13$. En general,

<!--en:5b13c9f0-->
El lado derecho es la *entropía cruzada* de la distribución empírica respecto al modelo, $\textrm{CE}(p,q)=-\sum_x p(x)\log q(x)$. Como multiplicar por la constante positiva $1/n$ no desplaza el minimizador, la máxima verosimilitud para resultados discretos equivale a minimizar la entropía cruzada. Una sola línea de reagrupación explica por qué una pérdida de clasificación lleva ese nombre.

<!--en:c1ecf05e-->
¿Cuánto puede descender esta entropía cruzada? Se descompone de forma limpia en una parte fijada por los datos y otra controlada por el modelo. Recordemos de la :numref:`subsec_mdl-max-entropy-derivation` que la entropía de una distribución $p$ sobre un conjunto finito es $H(p) = -\sum_x p(x)\log p(x)$, es decir, su sorpresa promedio. La divergencia de Kullback-Leibler (KL), $D_{\textrm{KL}}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$, mide la sorpresa adicional promedio al usar $q$ cuando la distribución real es $p$ (la :numref:`sec_mdl-information_theory` desarrolla ambas en detalle). En todo el texto usamos logaritmos naturales, por lo que las tres cantidades se miden en *nats*. Al sumar y restar $\sum_x p(x)\log p(x)$ obtenemos

<!--en:cb90934e-->
Observemos que la entropía solo depende de $p$; únicamente la divergencia KL depende del modelo $q$. Por la desigualdad de Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), la divergencia KL nunca es negativa y se anula solo cuando $q=p$.

<!--en:1f720c5e-->
Al tomar $p=\hat p_{\textrm{data}}$ y $q=p_{\boldsymbol{\theta}}$, vemos que la pérdida de entrenamiento nunca puede caer por debajo de la entropía de las frecuencias observadas, y solo alcanza esa cota inferior si la familia de modelos puede reproducir dichas frecuencias exactamente. Lo único que el entrenamiento puede reducir es la divergencia KL entre las frecuencias empíricas y el modelo. Para la moneda, la cota inferior es $H(9/13) = -\tfrac{9}{13}\log\tfrac{9}{13}-\tfrac{4}{13}\log\tfrac{4}{13} = 0.617$ nats. Un modelo de moneda equilibrada tiene una entropía cruzada de $\log 2 = 0.693$ nats, lo que deja una brecha KL de $0.076$ nats; un modelo con $\theta=0.9$ deja una brecha de $0.164$ nats. La :numref:`fig_mdl-mle-kl` representa la curva completa.

<!--en:6969a66f-->
![Entropía cruzada por lanzamiento para los datos de la moneda ($9$ caras y $4$ cruces) en función del sesgo del modelo $\theta$. La pérdida nunca cae por debajo de la entropía de las frecuencias observadas, $0.617$ nats (línea discontinua), alcanza esa cota inferior en el MLE $9/13$ y la supera para cualquier otro $\theta$ en la divergencia KL de las frecuencias de los datos respecto al modelo (naranja): $0.076$ nats en $\theta=1/2$ y $0.164$ nats en $\theta=0.9$.](../img/mdl-prob-mle-kl.svg)

<!--en:1fcb2650-->
La misma identidad se aplica a un clasificador. Un clasificador modela $p_{\boldsymbol{\theta}}(y\mid\mathbf x)$, y su NLL promedio es la media de $-\log p_{\boldsymbol{\theta}}(y_i\mid\mathbf x_i)$ sobre el conjunto de entrenamiento. Al agrupar los ejemplos según su entrada se recupera la descomposición de la entropía cruzada para cada entrada distinta, donde las frecuencias empíricas de las etiquetas en esa entrada desempeñan el papel de $\hat p_{\textrm{data}}$ (ejercicio :exref:`ex_mdl-maximum-likelihood-cross-entropy-floor`). Para etiquetas one-hot y una salida softmax, esta NLL promedio es precisamente la pérdida de entropía cruzada softmax de la :numref:`sec_softmax`. En un conjunto de datos habitual, cada entrada de entrenamiento aparece una sola vez, por lo que la distribución empírica de etiquetas en cada entrada es one-hot y la cota inferior de la pérdida de entrenamiento es cero, sin importar cuán ruidosas sean las etiquetas. La cota inferior irreducible que se encuentra en la práctica aparece en los datos reservados, donde la pérdida esperada no puede caer por debajo de la entropía condicional de las etiquetas dadas las entradas (:numref:`subsec_mdl-irreducible-loss`).

<!--en:60cc2b99-->
Un modelo de lenguaje es el mismo clasificador con un conjunto muy grande de etiquetas: la entrada es el texto acumulado hasta el momento, la etiqueta es el siguiente token y el entrenamiento minimiza la NLL promedio por token. Por lo general se expresa mediante su exponencial, la *perplejidad* (:numref:`subsec_perplexity`), que corresponde al número de tokens equiprobables que producirían la misma sorpresa promedio. Aquí la cota inferior en datos reservados está lejos de cero. La mayoría de las oraciones pueden continuar de muchas maneras razonables, de modo que la entropía condicional del siguiente token es elevada, y ningún modelo, por grande que sea, puede reducir su pérdida en datos reservados por debajo de ese valor.

<!--en:b83d2ebc-->
### Densidades

<!--en:238fc373-->
Para datos continuos, definir la verosimilitud requiere un paso adicional. La probabilidad de observar cualquier número real exacto es cero, de modo que, tomada al pie de la letra, la verosimilitud sería $0$ para todo $\boldsymbol{\theta}$ y no podría distinguir una configuración de parámetros de otra. En su lugar, exigimos que cada observación coincida únicamente dentro de una pequeña tolerancia $\epsilon$, y comprobamos después que $\epsilon$ desaparece de la optimización.

<!--en:d5142451-->
Para observaciones i.i.d. $x_1,\ldots,x_n$ con densidad $p(x\mid\boldsymbol{\theta})$, la probabilidad de que cada $X_i$ caiga en un intervalo de anchura $\epsilon$ alrededor de $x_i$ es, a primer orden en $\epsilon$,

<!--en:674e2ec1-->
Al tomar el logaritmo negativo obtenemos

<!--en:7ccc9105-->
La tolerancia $\epsilon$ solo interviene mediante la constante aditiva $-n\log\epsilon$, que no depende de $\boldsymbol{\theta}$. Exigir cuatro dígitos de precisión o cuatrocientos desplaza esa constante sin mover el minimizador, por lo que la descartamos y minimizamos $-\sum_i \log p(x_i\mid\boldsymbol{\theta})$, igual que en el caso discreto. Conviene recordar que el valor de una densidad no es en sí mismo una probabilidad: solo el producto $\epsilon\, p(x_i\mid\boldsymbol{\theta})$ aproxima una probabilidad, de modo que $p$ tiene las unidades inversas a las de $x$ y puede superar $1$.

<!--en:f9e9c160-->
La forma poblacional de la identidad de la entropía cruzada se traslada directamente a los datos continuos. La log-densidad negativa promedio sobre la muestra sigue siendo nuestro objetivo, y su esperanza bajo la densidad verdadera que genera los datos, $p_\star$, es

<!--en:dd145cb3-->
mediante el mismo argumento de sumar y restar, con integrales en lugar de sumas. Como la *entropía diferencial* $h(p_\star)$ no depende de $\boldsymbol{\theta}$, la máxima verosimilitud en la población sigue minimizando una divergencia KL. La identidad de muestra finita del caso discreto no tiene equivalente continuo, ya que la distribución empírica de $n$ números reales distintos no es una densidad.

<!--en:665fce96-->
### Ruido gaussiano y error cuadrático

<!--en:8e29cb4f-->
La pérdida estándar de regresión surge del mismo principio en cuanto especificamos un modelo para el ruido en los valores objetivo. En la :numref:`subsec_normal_distribution_and_squared_loss` dedujimos esta conexión para la regresión lineal, y nada en esa deducción depende de que el modelo sea lineal. Supongamos que cada valor objetivo es igual a la predicción del modelo más ruido gaussiano de varianza *fija*, $y_i \sim \mathcal{N}(\hat y_i, \sigma^2)$ con $\hat y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i)$. Al sumar el logaritmo negativo de la densidad gaussiana $(2\pi\sigma^2)^{-1/2}\exp\!\big(-(y-\hat y)^2/(2\sigma^2)\big)$ sobre $n$ ejemplos independientes obtenemos

<!--en:e23d34d0-->
Como la varianza $\sigma^2$ es fija, el segundo término es constante en $\boldsymbol{\theta}$ y el factor inicial $1/(2\sigma^2)$ es una constante positiva. Minimizar esta NLL equivale, por tanto, a minimizar $\sum_i (y_i-\hat y_i)^2$: la regresión por error cuadrático es máxima verosimilitud bajo el supuesto de residuos gaussianos. La misma receta conecta muchas pérdidas habituales, incluidas las cuatro que se muestran a continuación, con la NLL de una distribución condicional $p(y\mid\mathbf x)$. Cada fila se obtiene al tomar el logaritmo negativo de la distribución y descartar las constantes que no dependen de $\boldsymbol{\theta}$.

<!--en:6c9dfe37-->
| Modelo de ruido $p(y\mid\mathbf x)$ | Log-verosimilitud negativa $-\log p(y\mid\mathbf x)$ | Pérdida de aprendizaje profundo |

<!--en:e8053d92-->
| Gaussiana, varianza fija $\sigma^2$ | $\tfrac{1}{2\sigma^2}(y-\hat y)^2 + \textrm{const}$ | error cuadrático medio (MSE) |

<!--en:7165db82-->
| Bernoulli | $-\,y\log\hat p - (1-y)\log(1-\hat p)$ | entropía cruzada binaria (BCE) |

<!--en:3b1b3acf-->
| Categórica ($y$ one-hot) | $-\sum_k y_k \log \hat p_k$ | entropía cruzada softmax |

<!--en:a5eb476b-->
| Laplace, escala fija $s$ | $\tfrac{1}{s}\lvert y-\hat y\rvert + \textrm{const}$ | error absoluto medio (MAE) |

<!--en:1f419ee2-->
Para todas estas pérdidas, elegir una función de pérdida equivale a elegir un modelo de ruido. Sin embargo, no toda pérdida útil surge de esta manera: la pérdida de bisagra de las máquinas de vectores de soporte no tiene una constante de normalización independiente de la salida del modelo, por lo que no es la NLL de ninguna distribución condicional, ni siquiera salvo una constante aditiva (ejercicio :exref:`ex_mdl-maximum-likelihood-losses-not-likelihoods`).

<!--en:94c9ee22-->
La elección del modelo de ruido importa en cuanto aparece un valor atípico en los datos. Supongamos que ajustamos una única constante $c$ a cinco lecturas de un sensor, $\{1,2,3,4,100\}$, donde la última procede de un sensor defectuoso. Bajo ruido gaussiano minimizamos $\tfrac12\sum_i(y_i-c)^2$, cuya derivada $-\sum_i(y_i-c)$ se anula en la media muestral, $c=22$. Bajo ruido de Laplace minimizamos $\sum_i\lvert y_i-c\rvert$, una suma de curvas en forma de V cuya pendiente en $c$ es igual al número de lecturas menores que $c$ menos el número de lecturas mayores. Esa pendiente es negativa a la izquierda de la mediana y positiva a la derecha, de modo que el mínimo se sitúa en la mediana, $c=3$. Si la quinta lectura hubiera sido $5$, ambos modelos de ruido habrían dado $3$. Como ilustra la :numref:`fig_mdl-mle-gauss-laplace`, la lectura defectuosa arrastra el ajuste gaussiano hasta $22$, mientras que deja intacto el ajuste de Laplace.

<!--en:e811a738-->
![Ajuste de una única constante $c$ a las lecturas $1, 2, 3, 4, 100$. (a) Log-verosimilitud negativa por ejemplo en función del residuo: cuadrática para el ruido gaussiano y en forma de V para el ruido de Laplace. (b) La pérdida cuadrática sumada forma una parábola cuyo mínimo, la media $22$, se desplaza mucho hacia el valor atípico. (c) La pérdida absoluta sumada presenta un punto anguloso en cada lectura (marcas negras) y alcanza su mínimo en la mediana $3$; cada punto tira de $c$ con una unidad de pendiente, sin importar lo lejos que se encuentre.](../img/mdl-prob-mle-gauss-laplace.svg)

<!--en:1d135791-->
## Exactitud del estimador de máxima verosimilitud

<!--en:85d0ff97-->
Podemos volver ahora a la pregunta inicial: ¿cuánta confianza debemos tener en el valor $9/13$? Para una proporción muestral, la :numref:`sec_mdl-statistics` proporcionó el error estándar $\sqrt{\hat\theta(1-\hat\theta)/n}$, que estima la desviación estándar de $\hat\theta$ a lo largo de muestras repetidas. Sin embargo, en un modelo general, el MLE no es una simple media muestral, por lo que necesitamos una forma general de obtener una barra de error directamente a partir de la pérdida. Dos ingredientes cumplen esa función: el gradiente por ejemplo que vimos en el caso de la moneda y la curvatura de la NLL.

<!--en:c3704833-->
### El score y la información de Fisher

<!--en:17c5aa23-->
El **score** de una sola observación es el gradiente de su log-probabilidad respecto a los parámetros,

<!--en:8a3dd1d6-->
Esta expresión generaliza el gradiente por lanzamiento de la moneda a cualquier modelo probabilístico, y la ecuación $\sum_i s(x_i;\hat{\boldsymbol{\theta}}) = \mathbf 0$ es la condición de optimalidad de primer orden que localiza el MLE.

<!--en:007dc6c1-->
Una propiedad notable del score es que, en el parámetro verdadero, su esperanza es cero. Para verlo, derivamos la condición de normalización $\int p(x\mid\boldsymbol{\theta})\,dx = 1$ bajo el signo de la integral:

<!--en:2943a4e2-->
donde la tercera igualdad utiliza la identidad de la derivada logarítmica $\nabla_{\boldsymbol{\theta}}\, p = p\,\nabla_{\boldsymbol{\theta}} \log p = p\,s$. En palabras, promediado sobre datos extraídos del modelo, el gradiente de la log-verosimilitud se anula en el parámetro que generó los datos. Como el score tiene media cero, su matriz de covarianza coincide con su segundo momento. Esa covarianza es la **información de Fisher** :cite:`Fisher.1925`,

<!--en:9e397d6f-->
La igualdad intermedia refleja la propiedad de media cero. La última igualdad es la *identidad de la información*: la varianza del score equivale a la curvatura esperada de la NLL. Se obtiene al derivar $\mathbb{E}_{\boldsymbol{\theta}}[s]=\mathbf 0$ una vez más y volver a introducir la derivada dentro de la integral. La regla del producto divide la derivada en dos términos,

<!--en:f4f453b5-->
Al sustituir $\nabla_{\boldsymbol{\theta}}\, p = p\,s$ en la segunda integral, esta se convierte en $\mathbb{E}_{\boldsymbol{\theta}}[\,s\,s^\top]$, lo que deja

<!--en:fe6e04fd-->
que al reordenarse da directamente la última igualdad de la :eqref:`eq_mdl-fisher`. Intuitivamente, una NLL con mucha curvatura fija el parámetro con gran precisión, mientras que una plana lo deja poco determinado. La información de Fisher mide la curvatura de la NLL de una sola observación, promediada sobre datos extraídos del modelo.

<!--en:f0f4b148-->
En ambas deducciones introdujimos una derivada dentro de una integral sin más comentarios. Los resultados que siguen descansan sobre una breve lista de *condiciones de regularidad*, que reunimos aquí de una vez:

<!--en:8a183e75-->
- la densidad es dos veces continuamente diferenciable en $\boldsymbol{\theta}$;

<!--en:83e9392f-->
- su soporte, el conjunto de valores $x$ con $p(x\mid\boldsymbol{\theta})>0$, no depende de $\boldsymbol{\theta}$;

<!--en:969da502-->
- se pueden intercambiar la derivación y la integración (la herramienta de la :numref:`sec_mdl-expectation-gradients`), lo que justifica la segunda igualdad en cada deducción anterior y es el paso que se rompería con un soporte móvil;

<!--en:92987ba2-->
- el parámetro verdadero se encuentra en el interior del espacio de parámetros;

<!--en:2aede1c9-->
- la información de Fisher es finita y no singular.

<!--en:a26379ff-->
Los ejercicios :exref:`ex_mdl-maximum-likelihood-relu-symmetries` y :exref:`ex_mdl-maximum-likelihood-moving-support` muestran de forma concreta qué falla cuando la información de Fisher es singular o cuando el soporte se desplaza con el parámetro.

<!--en:c9a42c40-->
Calculemos $I(\theta)$ en tres modelos de riqueza creciente. Primero, para la moneda, un solo lanzamiento $x\in\{0,1\}$ tiene log-verosimilitud $\log p(x\mid\theta) = x\log\theta + (1-x)\log(1-\theta)$, por lo que su score y su segunda derivada son

<!--en:f2ddbe7f-->
Al tomar $-\mathbb{E}[\,\cdot\,]$ con $\mathbb{E}[x]=\theta$, obtenemos la información de Fisher por lanzamiento y su inversa dividida por $n$,

<!--en:09263b4b-->
Observemos que la información por lanzamiento alcanza su mínimo en $\theta = 1/2$: una moneda equilibrada es la más difícil de determinar con precisión, ya que cada lanzamiento aporta la mínima información sobre el sesgo.

<!--en:672e7d8f-->
A continuación, un modelo de dos parámetros ilustra la forma matricial. Para una distribución gaussiana con media $\mu$ y desviación estándar $\sigma$, la NLL de una observación es $\log\sigma + (x-\mu)^2/(2\sigma^2)$ salvo una constante. Su segunda derivada respecto a $\mu$ es $1/\sigma^2$, mientras que su segunda derivada respecto a $\sigma$ es $-1/\sigma^2+3(x-\mu)^2/\sigma^4$, cuya esperanza es $2/\sigma^2$. La derivada mixta $2(x-\mu)/\sigma^3$ tiene esperanza cero, de modo que los elementos fuera de la diagonal se anulan y $I(\mu,\sigma)=\operatorname{diag}(1/\sigma^2,\,2/\sigma^2)$. La NLL se curva el doble de rápido en $\sigma$ que en $\mu$, lo que significa que los datos fijan la escala con más precisión que la media. La :numref:`fig_mdl-prob-mle-fisher` muestra este cuenco para $30$ realizaciones aleatorias.

<!--en:e968da41-->
![Log-verosimilitud negativa de los parámetros $(\mu,\sigma)$ de una distribución gaussiana para $n=30$ realizaciones aleatorias de $\mathcal{N}(1, 1.5^2)$, con el MLE marcado por el punto. La elipse discontinua muestra $I(\hat\mu,\hat\sigma)^{-1}/n$: sigue de cerca la curva de nivel más interna, donde la NLL se sitúa media unidad por encima de su mínimo, y es más ancha a lo largo de $\mu$ que de $\sigma$.](../img/mdl-prob-mle-fisher.svg)

<!--en:0d3907fc-->
Tanto en la moneda como en la distribución gaussiana, el MLE es una media muestral, de modo que habríamos podido calcular su dispersión sin recurrir a la información de Fisher. Un modelo cuyo MLE no es un promedio muestra qué aporta la teoría. El *modelo de localización de Cauchy* tiene densidad

<!--en:941293b1-->
una campana simétrica centrada en $\theta$ cuyas colas son tan pesadas que, como mostró la :numref:`sec_mdl-random_variables`, su media no existe. Si escribimos $u = x-\theta$, el score es $s = 2u/(1+u^2)$ y su derivada es $\partial_\theta s = -2(1-u^2)/(1+u^2)^2$. Podemos hallar la información de Fisher a simple vista mediante una sustitución trigonométrica: sea $u=\tan\varphi$. Como $d\varphi = du/(1+u^2)$, el ángulo $\varphi$ de una variable de Cauchy estándar es uniforme en $(-\pi/2,\pi/2)$, y

<!--en:740bd074-->
Cada observación de Cauchy aporta, por tanto, media unidad de información sobre su centro, lo mismo que una observación gaussiana con $\sigma^2=2$. Además, la magnitud del score nunca supera $1$ y decae hacia cero para puntos lejanos, razón por la cual los valores atípicos extremos apenas desplazan el MLE.

<!--en:a4df8732-->
Incluso cuando no existe ningún truco en forma cerrada, la diferenciación automática calcula ambas formas de $I$ directamente. La celda siguiente extrae $10{,}000$ observaciones de Cauchy en $\theta^\star=0$ e imprime la media del score, la varianza del score y menos la curvatura media. Con la representación del ángulo uniforme, los errores estándar de Monte Carlo de estas tres estimaciones son aproximadamente $0.007$, $0.004$ y $0.008$.

<!--en:7aad83b8-->
La diferenciación automática de MXNet no puede derivar este score una segunda vez, por lo que la celda calcula la curvatura como una diferencia central de dos scores diferenciados automáticamente, en $\theta\pm10^{-3}$.

<!--en:e8ddb529-->
`torch.func.grad` deriva la log-densidad de una observación y `vmap` la aplica sobre las $10{,}000$ observaciones; aplicar `grad` dos veces da la curvatura.

<!--en:da2443cf-->
Cada observación recibe su propia copia de $\theta$, de modo que el gradiente de la log-densidad sumada respecto a ese vector es el vector de scores de cada observación; una segunda cinta deriva los scores una vez más.

<!--en:732cb94b-->
`jax.grad` deriva la log-densidad de una observación y `vmap` la aplica sobre las $10{,}000$ observaciones; aplicar `grad` dos veces da la curvatura.

<!--en:c431135e-->
Las tres estimaciones muestrales caen a dos o tres errores estándar de sus valores teóricos $0$, $0.5$ y $0.5$.

<!--en:e527287c-->
### La barra de error de la moneda

<!--en:05279c70-->
La información de Fisher nos proporciona la barra de error para $9/13$ que buscábamos al principio de la sección. En la subsección siguiente demostraremos que, para $n$ grande, el MLE tiene varianza aproximada $1/\big(nI(\theta)\big)$. Si aceptamos ese resultado por un momento, podemos aplicarlo de inmediato. Para la moneda, $1/(nI)=\theta(1-\theta)/n$ según la :eqref:`eq_mdl-coin-fisher`, y al usar $\hat\theta$ en lugar del parámetro desconocido $\theta$ obtenemos el error estándar estimado

<!--en:549ebac3-->
Así pues, $\hat\theta = 0.69 \pm 0.13$. El intervalo de confianza aproximado del $95\%$, $\hat\theta\pm1.96\,\widehat{\textrm{se}}=[0.44,\,0.94]$, contiene holgadamente a $1/2$, por lo que trece lanzamientos no permiten distinguir esta moneda de una equilibrada. Fijar $\theta$ con un margen de $\pm0.05$ al $95\%$ de confianza requeriría alrededor de $1.96^2\,\hat\theta(1-\hat\theta)/0.05^2 = 1.96^2\cdot 0.213/0.05^2\approx 330$ lanzamientos.

<!--en:d1204c35-->
Un aspecto decisivo es que exactamente el mismo número surge de la propia pérdida. La segunda derivada de la NLL de la moneda evaluada en $\hat\theta$ es

<!--en:b1166d15-->
y $1/\sqrt{61.0} = 0.128$. En el caso de la moneda esta coincidencia es exacta: como $n_H=n\hat\theta$ y $n_T=n(1-\hat\theta)$, la curvatura observada equivale a $n/\big(\hat\theta(1-\hat\theta)\big) = nI(\hat\theta)$. Para cualquier modelo que satisfaga las condiciones de regularidad, la misma relación se cumple aproximadamente cuando $n$ es grande. Tras ajustar un modelo, podemos calcular la curvatura de la NLL en su mínimo (su hessiana) y tomar la inversa de su raíz cuadrada como barra de error. Para un vector de parámetros, las barras de error individuales son las raíces cuadradas de los elementos diagonales de la inversa de la hessiana. Una red neuronal profunda infringe estas condiciones de regularidad, y la :numref:`subsec_mdl-mle-limits` explica qué parte de esta receta sobrevive en ese caso. La curvatura también explica la gráfica de verosimilitud del inicio de la sección: multiplicar los datos por diez multiplica la curvatura por diez y estrecha el pico en un factor de $\sqrt{10}\approx 3.2$.

<!--en:2e0c278a-->
### Consistencia y normalidad asintótica

<!--en:4c58fd2b-->
¿Por qué es aproximadamente $1/(nI)$ la varianza del MLE? Para responder, primero debemos asegurarnos de que el MLE se aproxima realmente al valor correcto y luego describir cómo fluctúa en torno a ese valor objetivo. Tres herramientas de secciones anteriores bastan para ello. De la :numref:`sec_mdl-statistics` tomamos la consistencia ($\hat{\boldsymbol{\theta}}\xrightarrow{P}\boldsymbol{\theta}^\star$) y la ley débil de los grandes números. De la :numref:`sec_mdl-distributions` tomamos el teorema del límite central, que establece que una suma de $n$ términos i.i.d. de media cero y varianza $v$, dividida por $\sqrt n$, converge en distribución ($\xrightarrow{d}$) a $\mathcal N(0,v)$.

<!--en:98d30528-->
La identidad de la entropía cruzada de la :numref:`subsec_mdl-nll-crossentropy` explica por qué el MLE se acerca al parámetro verdadero. Supongamos que los datos se extraen del modelo con parámetro verdadero $\boldsymbol{\theta}^\star$. Como la NLL promedio es un promedio de términos i.i.d., la ley de los grandes números implica que converge a la NLL poblacional,

<!--en:cdb956b6-->
con la entropía diferencial $h$ en lugar de $H$ para densidades continuas (:numref:`subsec_mdl-mle-densities`). Por la desigualdad de Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), esta función objetivo alcanza su mínimo donde se anula la divergencia KL, es decir, en $\boldsymbol{\theta}=\boldsymbol{\theta}^\star$. Ese minimizador es único si el modelo es **identificable**, lo que significa que vectores de parámetros distintos definen siempre distribuciones distintas. Las redes neuronales no son identificables: permutar las unidades ocultas de una capa junto con sus pesos de entrada y de salida modifica el vector de parámetros sin alterar la función calculada. En estos modelos, la consistencia es una afirmación sobre la distribución ajustada, o sobre la clase de equivalencia de los parámetros que la producen, más que sobre un único vector de parámetros.

<!--en:e038f6fc-->
Enunciamos la garantía de consistencia sin demostración :cite:`Wasserman.2013`. El MLE es consistente cuando se cumplen cuatro condiciones: los datos son i.i.d. procedentes de $p_{\boldsymbol{\theta}^\star}$; el modelo es identificable; el óptimo poblacional está bien separado, de modo que ningún $\boldsymbol{\theta}$ alejado de $\boldsymbol{\theta}^\star$ se acerca arbitrariamente al valor óptimo (en un conjunto compacto de parámetros con una función objetivo continua, basta la unicidad); y la NLL promedio converge a la NLL poblacional de forma uniforme en $\boldsymbol{\theta}$. La uniformidad es el requisito sutil que resulta fácil pasar por alto: la ley de los grandes números garantiza la convergencia para cada $\boldsymbol{\theta}$ fijo, y la convergencia puntual por sí sola no obliga a que los minimizadores converjan. Para la moneda, por supuesto, no hace falta ningún teorema: $\hat\theta = n_H/n\to\theta^\star$ directamente por la ley de los grandes números.

<!--en:1c4a0656-->
La consistencia indica adónde llega $\hat{\boldsymbol{\theta}}$. Para obtener una barra de error, necesitamos el tamaño y la forma de sus fluctuaciones en torno a $\boldsymbol{\theta}^\star$. Para un parámetro escalar $\theta$, la deducción consta de tres pasos breves, y su idea ingeniosa consiste en desarrollar en serie de Taylor la condición de optimalidad de primer orden en lugar de la propia NLL. Escribamos $S_n(\theta)=\sum_i s(x_i;\theta)$ para el score total.

<!--en:e173c53d-->
**I.** Por definición, el MLE resuelve $S_n(\hat\theta)=0$. Desarrollar $S_n(\hat\theta)$ a primer orden alrededor de $\theta^\star$ da

<!--en:02743cae-->
**II.** Al despejar el error de estimación y multiplicar por $\sqrt n$, se expresa como el cociente de dos promedios,

<!--en:74f6a75c-->
**III.** El numerador es una suma de $n$ scores i.i.d., cada uno con media cero y varianza $I(\theta^\star)$, dividida por $\sqrt n$; por el teorema del límite central converge en distribución a $\mathcal N\big(0, I(\theta^\star)\big)$. El denominador es el promedio de $n$ términos i.i.d. $-\partial_\theta s(x_i;\theta^\star)$ cuya esperanza es $I(\theta^\star)$ por la identidad de la información; por la ley de los grandes números converge a $I(\theta^\star)$. Dividir una variable gaussiana de varianza $I$ por la constante $I$ produce una gaussiana de varianza $I/I^2=1/I$.

<!--en:194d1a4d-->
Conviene advertir con qué limpieza confluyen aquí las dos formas de la información de Fisher: el numerador utiliza la varianza del score, mientras que el denominador utiliza la curvatura esperada. La identidad de la información hace que ambas coincidan con el mismo número $I$, razón por la cual la fórmula final resulta tan sencilla. El caso vectorial sigue exactamente la misma álgebra con matrices y produce la covarianza $I^{-1}II^{-1}=I^{-1}$. Una demostración rigurosa acota además el resto de Taylor, que es la función de la cota integrable sobre la curvatura en la proposición siguiente.

<!--en:89a847ed-->
**Proposición (normalidad asintótica).** *Bajo las condiciones de regularidad, las condiciones de consistencia anteriores y una cota $\lVert\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})\rVert\le M(x)$ con $\mathbb{E}_{\boldsymbol{\theta}^\star}[M(x)]<\infty$ para todo $\boldsymbol{\theta}$ cercano a $\boldsymbol{\theta}^\star$,*

<!--en:29e86e25-->
:cite:`Wasserman.2013`. No demostraremos este resultado más allá de los tres pasos anteriores, pero es el resultado central de la sección: la barra de error, la eficiencia del MLE y los límites de la teoría descansan en él. En términos llanos, el error de estimación del MLE es aproximadamente gaussiano, se reduce a ritmo $1/\sqrt n$ y tiene covarianza dada por la inversa de la información de Fisher. Para $n$ finito empleamos la aproximación $\textrm{Cov}(\hat{\boldsymbol{\theta}})\approx I(\boldsymbol{\theta}^\star)^{-1}/n$, que es la barra de error que aplicamos a la moneda. En particular, reducir la barra de error a la mitad requiere cuatro veces más datos. Cuando el modelo está mal especificado, las formas de varianza y curvatura de $I$ dejan de coincidir y la covarianza se convierte en la fórmula «sándwich» de la :numref:`subsec_mdl-mle-limits`.

<!--en:dea29a37-->
Para poner a prueba la normalidad asintótica en un caso no trivial necesitamos un modelo cuyo MLE no sea una media muestral, y el modelo de localización de Cauchy encaja a la perfección. Su ecuación de verosimilitud $\sum_i 2u_i/(1+u_i^2)=0$ no tiene solución en forma cerrada, así que la resolvemos numéricamente con el **scoring de Fisher**, que es el método de Newton en el que se sustituye la curvatura observada por la curvatura esperada $nI=n/2$:

<!--en:114265e4-->
Sustituir la curvatura observada por $nI$ es más que una comodidad: la curvatura esperada es siempre positiva, mientras que la curvatura observada de una NLL de Cauchy puede volverse negativa lejos del mínimo y hacer que un paso de Newton estándar avance cuesta arriba. Inicializamos cada ejecución en la mediana muestral, que ya está cerca de la solución, y ajustamos $4{,}000$ conjuntos de datos de $n=100$ observaciones en $\theta^\star=0$ con diez pasos de scoring en cada uno. Si la aproximación asintótica ya es precisa para $n=100$, el histograma de $\sqrt n\,\hat\theta$ debería coincidir con $\mathcal N(0, 1/I)=\mathcal N(0,2)$.

<!--en:d9e232f8-->
El histograma sigue la curva predicha en centro, anchura y altura. De una ejecución a otra, la desviación estándar de $\sqrt n\,\hat\theta$ se sitúa aproximadamente entre $1.40$ y $1.47$, cerca del límite asintótico $\sqrt2\approx 1.41$; con $n=100$, la varianza todavía queda un pequeño porcentaje por encima de su valor límite.

<!--en:b312e6ed-->
### La cota de Cramér-Rao

<!--en:97cd0695-->
¿Es buena una varianza de $1/(nI)$ o podría superarla un estimador más ingenioso? Resulta que la información de Fisher también impone un límite estricto que ningún estimador acertado en promedio puede rebasar. Recordemos de la :numref:`sec_mdl-statistics` que un estimador $\tilde\theta$ es *insesgado* si $\mathbb{E}_\theta[\tilde\theta]=\theta$ para todo $\theta$.

<!--en:c89ef2c6-->
**Proposición (cota de Cramér-Rao).** *Bajo las condiciones de regularidad, todo estimador insesgado $\tilde\theta$ de un parámetro escalar a partir de $n$ observaciones i.i.d. satisface*

<!--en:ba5ad86f-->
:cite:`Cramer.1946,Radhakrishna-Rao.1945`. Dicho de otro modo, ningún estimador insesgado puede ser más preciso de lo que permite la curvatura de la verosimilitud. La demostración ocupa apenas tres líneas y su única idea es correlacionar el estimador con el score.

<!--en:80c84bc8-->
**Demostración.** Sea $S_n=\partial_\theta\log P(X\mid\theta)$ el score de todo el conjunto de datos, una suma de $n$ scores individuales independientes; tiene media cero y varianza $nI(\theta)$. La ausencia de sesgo establece que $\int\tilde\theta(X)\,P(X\mid\theta)\,dX=\theta$. Al derivar ambos miembros bajo el signo de la integral y sustituir $\partial_\theta P = P\,S_n$, se obtiene

<!--en:ae413624-->
donde la última igualdad usa $\mathbb{E}[S_n]=0$. Aplicar la desigualdad de Cauchy-Schwarz para covarianzas da $1\le\textrm{Var}(\tilde\theta)\textrm{Var}(S_n)=\textrm{Var}(\tilde\theta)\,nI(\theta)$. $\blacksquare$

<!--en:ea09bd10-->
La ausencia de sesgo entra a través del «$1$» del miembro izquierdo, mientras que el soporte fijo interviene al derivar bajo el signo de la integral; el ejercicio :exref:`ex_mdl-maximum-likelihood-moving-support` presenta un estimador insesgado que supera la cota cuando el soporte se desplaza con $\theta$. Para un parámetro vectorial, la cota se generaliza a $\textrm{Cov}(\tilde{\boldsymbol{\theta}}) \succeq I(\boldsymbol{\theta})^{-1}/n$ en el orden semidefinido positivo.

<!--en:f529d604-->
La varianza límite del MLE dada por la :eqref:`eq_mdl-asymptotic-normality` alcanza este mínimo con exactitud, lo que hace que el MLE sea *asintóticamente eficiente*: en el límite de muestras grandes, ningún estimador insesgado logra una varianza menor. En el caso de la moneda, el mínimo se alcanza para todo $n$ finito, no solo en el límite, porque $n_H/n$ es una media muestral insesgada con varianza $\theta(1-\theta)/n = 1/(nI)$. En general, sin embargo, el MLE solo alcanza esa cota cuando $n\to\infty$. Para $n$ finito puede tener sesgo, en cuyo caso la cota no se le aplica, como veremos a continuación con la varianza gaussiana.

<!--en:aaf76e30-->
¿Cuánto importa en la práctica la eficiencia asintótica? En el modelo de localización de Cauchy, la mediana muestral es un competidor natural y la media muestral es la opción ingenua; por simetría, tanto el MLE como la mediana son insesgados. La cota de Cramér-Rao para $n$ veces la varianza es $1/I=2$, mientras que la teoría asintótica de la mediana predice $\pi^2/4\approx 2.47$. Antes de leer la salida siguiente, detengámonos a anticipar qué hará la media muestral. La celda reutiliza los $4{,}000$ conjuntos de datos anteriores.

<!--en:ae7d8aa4-->
El MLE se sitúa aproximadamente entre $1.9$ y $2.2$, muy cerca de la cota de $2$, mientras que la mediana ronda $2.5$; el MLE logra la misma barra de error con alrededor de un $20\%$ menos de observaciones. La media muestral, en cambio, exhibe una varianza enorme que fluctúa de forma descontrolada de una ejecución a otra: el promedio de $n$ variables de Cauchy independientes sigue teniendo distribución de Cauchy, por lo que promediar no sirve de nada.

<!--en:865e4dff-->
### Límites de la teoría

<!--en:5fa48a4b-->
Las garantías anteriores son válidas bajo las condiciones de regularidad indicadas y en el límite $n\to\infty$. Cada uno de los cuatro primeros casos siguientes infringe una de esas condiciones y se desarrolla en los ejercicios. El quinto caso, un modelo mal especificado, es el régimen en el que trabaja a diario quien se dedica al aprendizaje profundo, por lo que lo examinamos aquí.

<!--en:bf3ab6c1-->
- *Sesgo en muestras finitas.* El MLE de la varianza de una distribución gaussiana divide la suma de los residuos al cuadrado por $n$, lo que subestima $\sigma^2$ en promedio en un factor $(n-1)/n$ (:numref:`sec_mdl-statistics`). El MLE es óptimo en el límite, no insesgado para todo $n$.

<!--en:484090d7-->
- *La frontera.* Cuando un parámetro verdadero se sitúa cerca del extremo de su intervalo, como una moneda con sesgo $0.95$, la aproximación gaussiana necesita muchos más datos para resultar precisa: lo que la gobierna es el recuento esperado del resultado poco frecuente, no $n$ por sí solo. En la frontera misma, el MLE puede ni siquiera existir (ejercicio :exref:`ex_mdl-maximum-likelihood-small-samples-boundary`).

<!--en:5f8cb019-->
- *Un soporte que se desplaza con el parámetro.* Para la distribución uniforme en $[0,\theta]$, el MLE es $\max_i x_i$. Su error decrece a ritmo $1/n$ en lugar de $1/\sqrt n$, y un cambio de escala insesgado supera la cota de Cramér-Rao (ejercicio :exref:`ex_mdl-maximum-likelihood-moving-support`).

<!--en:40f2c419-->
- *Información singular.* La simetría de cambio de escala de una red ReLU dota a la matriz de Fisher $I$ de un vector nulo, de modo que $I^{-1}$ no existe (ejercicio :exref:`ex_mdl-maximum-likelihood-relu-symmetries`).

<!--en:f8a74e93-->
*Especificación incorrecta.* Cuando ningún miembro $p_{\boldsymbol{\theta}}$ de la familia de modelos coincide con la distribución verdadera que genera los datos, el MLE converge al parámetro que minimiza la divergencia KL respecto a la distribución verdadera :cite:`White.1982`. El score esperado sigue anulándose en ese límite, pero la varianza del score, $B$, y la curvatura esperada de la NLL, $A$, dejan de coincidir. El paso III de nuestra deducción produce entonces la varianza $B/A^2$ en lugar de $1/I$, o en forma matricial la covarianza *sándwich* $\mathbf A^{-1}\mathbf B\mathbf A^{-1}$ (ejercicio :exref:`ex_mdl-maximum-likelihood-sandwich`). Consideremos, por ejemplo, el ajuste de un modelo de Poisson de tasa $\lambda$ a recuentos sobredispersos que tienen media $m$ y varianza $m+m^2/\alpha$. Como el MLE de Poisson es la media muestral, sigue recuperando $m$, con varianza verdadera $(m+m^2/\alpha)/n$. Sin embargo, la información de Fisher del modelo de Poisson, $I=1/\lambda$, predice una varianza $m/n$, que resulta demasiado pequeña en un factor $1+m/\alpha$, igual a $3$ cuando $m=4$ y $\alpha=2$.

<!--en:c9fa697c-->
Una red neuronal profunda está mal especificada y no es identificable, por lo que no podemos asignar barras de error clásicas a pesos individuales. Lo que la teoría sigue respaldando son afirmaciones sobre la distribución predictiva ajustada, que permanece inalterada ante las simetrías de los parámetros. La matriz de Fisher volverá a aparecer dos veces más adelante en este libro: como la curvatura local (hessiana) de la divergencia KL entre distribuciones vecinas de una familia paramétrica (:numref:`sec_mdl-divergences-distances`), y como el precondicionador empleado en la optimización mediante gradiente natural (:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:faa31af0-->
## Estimación MAP y regularización

<!--en:5097e874-->
Trece lanzamientos nos dieron una estimación razonable; tres pueden hacer fallar
por completo la máxima verosimilitud. Supongamos que tres lanzamientos dan HHH.
El MLE es $\hat\theta=3/3=1$, que asigna probabilidad cero a cruz, de modo que
la primera cruz que observemos después conlleva una NLL infinita. Cualquier
clasificador basado en recuentos que encuentre una combinación de característica
y clase que nunca vio durante el entrenamiento sufre exactamente la misma
patología. Nadie que haya manejado una moneda cree que tres caras demuestren que
obtener cruz sea imposible. Necesitamos una forma rigurosa de expresar, antes de
ver ningún dato, que las monedas rara vez caen siempre del mismo lado.

<!--en:6115d930-->
Una distribución de probabilidad sobre los parámetros captura ese conocimiento
previo. La máxima verosimilitud no dejaba espacio para ello, porque solo
asignaba probabilidades a los conjuntos de datos. Si introducimos una
**distribución a priori** $p(\boldsymbol{\theta})$, la regla de Bayes la combina
con la verosimilitud para obtener una distribución sobre los parámetros dados
los datos observados:

<!--en:3699ef1e-->
El lado izquierdo es la **distribución a posteriori**, que representa nuestra
creencia actualizada tras ver los datos. El denominador es la **evidencia**, la
probabilidad marginal de los datos promediada sobre todos los valores de los
parámetros y, lo que es crucial, no depende de $\boldsymbol{\theta}$. La
estimación de **máximo a posteriori** (MAP) es la moda (el máximo) de la
distribución a posteriori. Como la evidencia es constante respecto a
$\boldsymbol{\theta}$, maximizar la distribución a posteriori y tomar el
logaritmo negativo nos da

<!--en:9ad20b90-->
Por tanto, la estimación MAP minimiza la NLL habitual más una penalización
aditiva: el logaritmo negativo de la distribución a priori. Una distribución a
priori que asigna baja probabilidad a los valores extremos de los parámetros los
penaliza y cumple exactamente la función de un regularizador. Para HHH, una
distribución a priori equivalente a añadir una cara imaginaria y una cruz
imaginaria (la distribución a priori $\mathrm{Beta}(2,2)$ que veremos más
adelante) da $\hat\theta_{\textrm{MAP}}=(3+1)/(3+2)=4/5$. Una cruz posterior
cuesta entonces $-\log(1/5)=1.6$ nats, una sorpresa finita en lugar de infinita.

<!--en:2f0247a8-->
### Distribución a priori gaussiana y decaimiento de pesos

<!--en:6cc7c691-->
El decaimiento de pesos (en inglés, weight decay), el regularizador estándar en
el aprendizaje profundo, es la penalización MAP de una distribución a priori
gaussiana. Esto se cumple para el decaimiento de pesos en su forma de
penalización $L_2$; la variante desacoplada que se usa con Adam
(:numref:`sec_adamw`) ya no es exactamente una penalización MAP. En la
:numref:`sec_weight_decay` dedujimos esta correspondencia para la regresión
lineal; aquí la formulamos con la notación de esta sección para cualquier modelo
con ruido gaussiano en los valores objetivo. Supongamos que cada parámetro es a
priori pequeño e independiente, $\theta_j \sim \mathcal{N}(0,\tau^2)$, donde
$\tau$ refleja la magnitud típica esperada. La densidad a priori es proporcional
a $\exp\!\big(-\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)\big)$, por lo que
su logaritmo negativo es igual a $\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)$
salvo una constante. Al combinar esto con la NLL gaussiana de la
:eqref:`eq_mdl-gaussian-nll`, el objetivo MAP de la :eqref:`eq_mdl-map` se
convierte en

<!--en:b9013ff1-->
Multiplicar toda la expresión por la constante positiva $\sigma^2/n$ no altera
el minimizador y recupera el objetivo de decaimiento de pesos de la
:numref:`sec_weight_decay`,

<!--en:7828932e-->
Dejar el sesgo $b$ sin penalizar, como suele hacerse en este libro, corresponde
a una distribución a priori plana sobre $b$. Observemos que el peso de la
penalización $\lambda$ en la pérdida promediada disminuye como $1/n$: la
distribución a priori influye más cuando los datos son escasos y se desvanece a
medida que crece la muestra. La :numref:`subsec_mdl-weight-decay-duality`
interpreta la misma penalización de manera equivalente como una restricción
sobre la norma de los pesos.

<!--en:08ed1622-->
Sustituir la distribución a priori gaussiana por una distribución a priori de
*Laplace* $p(\boldsymbol{\theta})\propto e^{-\lVert\boldsymbol{\theta}\rVert_1/s}$
de escala $s$ produce la penalización $L_1$ dada por
$\lVert\boldsymbol{\theta}\rVert_1/s$, cuyo punto anguloso pronunciado en cero
favorece los ceros exactos y, con ello, vectores de parámetros dispersos. La
:numref:`fig_mdl-prob-map-prior` ilustra este tira y afloja en una dimensión: la
NLL tira hacia el MLE, el logaritmo negativo de la distribución a priori tira
hacia la media a priori y la estimación MAP se sitúa en un punto intermedio.

<!--en:0a294a35-->
![El máximo a posteriori equilibra los datos frente a la distribución a priori. La log-verosimilitud negativa (azul) alcanza su mínimo en el MLE; al sumar el logaritmo negativo de una distribución a priori gaussiana centrada en la media a priori (naranja, discontinua) se obtiene el objetivo MAP (verde), que desplaza el mínimo desde el MLE hacia la media a priori. Una distribución a priori más estrecha (menor $\tau$) atrae el mínimo con más fuerza, mientras que cuando $\tau\to\infty$ se aplana y MAP se reduce al MLE.](../img/mdl-prob-map-prior.svg)

<!--en:11276f71-->
El mismo diagrama hace evidentes ambos casos límite. Cuando la distribución a
priori se aplana ($\tau\to\infty$ o $s\to\infty$), la penalización desaparece; y
a medida que crece el tamaño de muestra $n$, la NLL se vuelve más profunda en
proporción a $n$ mientras la distribución a priori permanece fija. En cualquiera
de los dos límites, MAP converge de nuevo al MLE.

<!--en:4deca5c6-->
### Distribución a priori Beta y pseudorrecuentos

<!--en:9dfaa1a8-->
Para la moneda, el parámetro $\theta$ toma valores en $[0,1]$, por lo que la
familia Beta es la distribución a priori natural. Una distribución a priori
$\mathrm{Beta}(a,b)$ con $a,b>0$ tiene una densidad proporcional a
$\theta^{a-1}(1-\theta)^{b-1}$. Al multiplicar por la verosimilitud de la moneda
de la :eqref:`eq_mdl-coin-like`, los recuentos observados se suman directamente
a los exponentes, de modo que la distribución a posteriori permanece en la
familia Beta, según la actualización conjugada de la
:numref:`sec_mdl-exponential-family`:

<!--en:c4ec064a-->
Esta distribución a posteriori tiene exactamente la forma funcional de una
verosimilitud de moneda con $n_H+a-1$ caras y $n_T+b-1$ cruces. Siempre que
ambos exponentes sean positivos, maximizarla equivale a hallar el MLE de la
moneda, «exponente de caras dividido por exponente total»:

<!--en:652cccfe-->
Para la moda a posteriori, pues, la distribución a priori actúa como $a-1$ caras
imaginarias y $b-1$ cruces imaginarias añadidas a la muestra antes de calcular
la frecuencia empírica. Esto coincide con la convención de la
:numref:`sec_mdl-exponential-family`: $a$ y $b$ son los *pseudorrecuentos* de la
media a posteriori, mientras que $a-1$ y $b-1$ son los de la moda a posteriori.
Una distribución a priori $\mathrm{Beta}(2,2)$ añade a la moda un lanzamiento
imaginario de cada resultado, lo que desplaza $9/13\approx 0.692$ a
$(9+1)/(13+2) = 2/3$ y HHH a $4/5$. Una distribución a priori fuerte
$\mathrm{Beta}(30,30)$ ancla la estimación MAP cerca de $1/2$ hasta que los
lanzamientos observados superan sus $58$ lanzamientos imaginarios.

<!--en:371e2b3f-->
Estos dos resúmenes confluyen en una fórmula clásica. Bajo la distribución a
priori plana $\mathrm{Beta}(1,1)$, la media a posteriori es la regla de sucesión
de Laplace, $(n_H+1)/(n+2)$ :cite:`Laplace.1814`, ampliamente conocida en
clasificadores basados en recuentos como suavizado de suma uno (en inglés,
add-one smoothing). Ese mismo cociente es la estimación MAP bajo
$\mathrm{Beta}(2,2)$, mientras que la estimación MAP bajo la distribución a
priori plana $\mathrm{Beta}(1,1)$ devuelve sin más el MLE. El suavizado de suma
uno es, por tanto, una media a posteriori bajo una distribución a priori plana,
no una estimación MAP con distribución a priori plana.

<!--en:02094966-->
### Moda a posteriori y distribución a posteriori

<!--en:78e21cf6-->
La moda a posteriori tiene una debilidad sutil: depende de cómo parametricemos
el modelo. Bajo un cambio de variables no lineal, una densidad de probabilidad
se multiplica por un factor jacobiano, lo que desplaza su máximo aunque las
probabilidades de todas las regiones permanezcan idénticas. Una distribución a
priori $\mathrm{Beta}(1,1)$ es plana en $\theta$, pero exactamente la misma
creencia expresada en función del logaritmo del cociente de probabilidades (en
inglés, log-odds) $\eta=\log\frac{\theta}{1-\theta}$ no es plana, y calcular la
estimación MAP en $\eta$ produce $10/15$ en lugar de $9/13$ (ejercicio
:exref:`ex_mdl-maximum-likelihood-map-log-odds`). La verosimilitud no lleva
factor jacobiano porque sus valores son probabilidades de los datos asociadas
directamente a puntos del espacio de parámetros. En consecuencia, el MLE es
**equivariante**: si $\hat\theta$ es el MLE de $\theta$, entonces
$g(\hat\theta)$ es el MLE de $g(\theta)$ para cualquier transformación biyectiva
$g$ :cite:`Wasserman.2013`. Por ejemplo, el MLE del logaritmo del cociente de
probabilidades de la moneda es $\log\frac{9/13}{4/13}=\log\frac94$. Por esta
razón, la máxima verosimilitud se define sin distribución a priori, y no como
«MAP con una distribución a priori plana», cuya respuesta cambiaría cada vez que
reescribiéramos el parámetro. La equivariancia tiene su propia contrapartida:
como muestra el mismo ejercicio, ningún estimador puede ser a la vez
equivariante e insesgado bajo toda reparametrización.

<!--en:271a8c86-->
Una limitación aún más profunda es que MAP, al igual que el MLE, reduce nuestro
conocimiento a un único vector de parámetros. La distribución a posteriori
completa $p(\boldsymbol{\theta}\mid X)$ recoge cuánta incertidumbre sigue
habiendo sobre los parámetros tras ver los datos. Hacer predicciones promediando
sobre esa incertidumbre,
$\int p(x\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid X)\,d\boldsymbol{\theta}$,
tiene en cuenta la incertidumbre de los parámetros, mientras que sustituir la
moda la descarta. Como estas integrales rara vez tienen forma cerrada, su
aproximación es el tema de la :numref:`sec_mdl-bayesian-computation`.

<!--en:039d9c59-->
Antes surge un obstáculo más inmediato. Todo lo visto en esta sección suponía
que podemos escribir la probabilidad de cada observación directamente en función
de los parámetros. Cuando cada punto de datos procede de una de varias fuentes
ocultas y no observamos de cuál, esa probabilidad se convierte en una suma sobre
las posibilidades ocultas, y el logaritmo de una suma ya no se descompone
limpiamente en términos sencillos. La :numref:`sec_mdl-latent-em-elbo` muestra
qué optimizar en su lugar.

<!--en:30ac03ff-->
## Resumen

<!--en:72ca6440-->
La máxima verosimilitud selecciona los parámetros bajo los cuales los datos
observados son más probables; en la práctica, esto equivale a minimizar la
log-verosimilitud negativa, una suma de sorpresas por ejemplo. La mayoría de
las pérdidas de entrenamiento habituales surgen de este modo al elegir un
modelo de ruido: el error cuadrático procede del ruido gaussiano, el error
absoluto del ruido de Laplace y la entropía cruzada de resultados discretos,
donde la pérdida media nunca puede caer por debajo de la entropía de las
frecuencias empíricas. La curvatura de esa misma pérdida cuantifica la
precisión: bajo condiciones de regularidad, el error del MLE es
aproximadamente gaussiano con varianza $1/(nI)$, donde la información de
Fisher $I$ coincide tanto con la varianza del score como con la curvatura
esperada de la NLL, y alcanza la cota inferior de Cramér-Rao para estimadores
insesgados. Estas garantías clásicas fallan cuando el modelo está mal
especificado o no es identificable, y las redes neuronales profundas presentan
ambos problemas. Por último, introducir una distribución a priori convierte la
estimación MAP en la NLL más un regularizador: una distribución a priori
gaussiana produce decaimiento de pesos y una distribución a priori Beta añade
pseudorrecuentos, aunque la estimación MAP sigue reduciendo la distribución a
posteriori a un único punto.

<!--en:2294243a-->
## Ejercicios

<!--en:7607c3bb-->
1. **La cota inferior de la entropía cruzada.** Para resultados discretos, la
   NLL promedio es igual a
   $H(\hat p_{\textrm{data}})+D_{\textrm{KL}}(\hat p_{\textrm{data}}\,\|\,p_{\boldsymbol{\theta}})$
   según la :numref:`subsec_mdl-nll-crossentropy`, por lo que no puede caer
   por debajo de la entropía empírica.
    1. Evalúe esta cota inferior en nats para la secuencia de lanzamientos con
       $9$ caras y $4$ cruces, así como la brecha KL del modelo de moneda
       equilibrada $\theta=1/2$.
    1. Un clasificador modela $p(y\mid\mathbf x)$ y puede representar cualquier
       distribución sobre las etiquetas por separado para cada entrada
       distinta. Demuestre que la menor NLL promedio alcanzable en un conjunto de
       entrenamiento es la entropía condicional empírica
       $\sum_{\mathbf x}\hat p_{\textrm{data}}(\mathbf x)\,H\big(\hat p_{\textrm{data}}(\cdot\mid\mathbf x)\big)$.
       Evalúela para una tarea binaria en la que cada una de $100$ entradas
       distintas aparece $10$ veces y lleva la etiqueta incorrecta en
       exactamente una de sus apariciones.
    1. Ahora cada entrada de entrenamiento aparece una sola vez, como en un
       conjunto de datos de imágenes habitual. ¿Cuál es la cota inferior del
       apartado (b)? ¿Por qué entonces una pérdida de entrenamiento cercana a
       cero no dice nada sobre cuánto ruido contienen las etiquetas? ¿Qué
       magnitud medible tiene como cota inferior la entropía condicional
       poblacional $H(Y\mid X)$?
   :exlabel:`ex_mdl-maximum-likelihood-cross-entropy-floor`

<!--en:d1599121-->
1. **Varianza del ruido aprendida.** La NLL gaussiana de la
   :eqref:`eq_mdl-gaussian-nll` mantiene fija la varianza $\sigma^2$. Aquí
   también se aprende la varianza.
    1. Considere una varianza compartida $\sigma^2$ como parámetro junto con
       $\boldsymbol{\theta}$. Minimice la NLL respecto a $\sigma^2$ para un
       $\boldsymbol{\theta}$ fijo y demuestre que la función objetivo restante
       es $\tfrac n2\log\big(\tfrac1n\sum_i(y_i-\hat y_i)^2\big)$ más una
       constante. ¿Sigue siendo el minimizador respecto a
       $\boldsymbol{\theta}$ el ajuste por mínimos cuadrados?
    1. Una red produce una media $\hat y(\mathbf x)$ y una varianza
       $\hat\sigma^2(\mathbf x)>0$ para cada entrada. Salvo una constante
       aditiva, su NLL en el conjunto de entrenamiento es

       $$\sum_{i=1}^n\Big[\frac{(y_i-\hat y(\mathbf x_i))^2}{2\hat\sigma^2(\mathbf x_i)}+\frac12\log\hat\sigma^2(\mathbf x_i)\Big].$$

       Demuestre que esta función objetivo no está acotada inferiormente si la
       red puede ajustar con exactitud un punto de entrenamiento mientras
       reduce su varianza. ¿Qué propiedad de la verosimilitud de una mezcla
       gaussiana en la :numref:`sec_mdl-latent-em-elbo` tiene la misma causa?
    1. Calcule el gradiente del término correspondiente al ejemplo $i$ respecto
       a $\hat y(\mathbf x_i)$. Suponga que la varianza predicha sigue el
       cuadrado del residuo, $\hat\sigma^2(\mathbf x_i)\approx r_i^2$ con
       $r_i=y_i-\hat y(\mathbf x_i)$. ¿Cómo depende entonces la magnitud del
       gradiente de $|r_i|$ y cómo se compara esto con el error cuadrático?
       ¿Qué efecto tiene esta ponderación sobre el ajuste de la media en las
       regiones donde el ajuste actual es deficiente
       :cite:`Seitzer.Tavakoli.Antic.ea.2022`?
   :exlabel:`ex_mdl-maximum-likelihood-learned-noise-variance`

<!--en:d5526387-->
1. **Pérdidas que no son verosimilitudes.** Sea $\phi(y,o)$ una pérdida para
   una etiqueta $y$ y una salida del modelo $o$, y sea
   $Z(o)=\sum_y e^{-\phi(y,o)}$. Si $Z(o)$ no depende de $o$, entonces
   $e^{-\phi(y,o)}/Z$ es una distribución condicional de $y$ dado $o$ cuya NLL
   es $\phi$ más una constante, de modo que minimizar $\phi$ equivale a aplicar
   máxima verosimilitud.
    1. Para etiquetas $y\in\{-1,+1\}$, demuestre que la pérdida logística
       $\phi(y,o)=\log(1+e^{-yo})$ satisface $Z(o)=1$, e identifique la
       probabilidad que el modelo asigna a $y=+1$.
    1. Calcule $Z(o)$ para la pérdida de bisagra $\phi(y,o)=\max(0,1-yo)$ de
       las máquinas de vectores de soporte, por separado para $|o|\le1$ y para
       $|o|>1$. Concluya que la pérdida de bisagra no es la NLL, salvo una
       constante, de ninguna distribución condicional de $y$ dado $o$. ¿Qué
       término debe añadirse a la pérdida de bisagra para obtener la NLL de
       $e^{-\phi(y,o)}/Z(o)$ y cómo se comporta ese término cuando $|o|$ crece?
    1. Para un valor objetivo real $y$ y una predicción $\hat y$, tome
       cualquier pérdida que dependa solo del residuo,
       $\phi(y,\hat y)=\rho(y-\hat y)$ con $\int e^{-\rho(r)}\,dr<\infty$,
       como la pérdida de Huber. Demuestre que
       $Z(\hat y)=\int e^{-\rho(y-\hat y)}\,dy$ no depende de $\hat y$. ¿Por
       qué la condición de este problema se cumple automáticamente para tales
       pérdidas de regresión, pero resulta restrictiva para las pérdidas de
       clasificación?
   :exlabel:`ex_mdl-maximum-likelihood-losses-not-likelihoods`

<!--en:d6d0aec3-->
1. [code] **Fronteras: datos separables y resultados poco frecuentes.** La
   máxima verosimilitud se comporta mal cuando el mejor parámetro se sitúa en
   el extremo de su intervalo.
    1. Se ajustan dos puntos etiquetados, $x=-1$ con $y=0$ y $x=+1$ con $y=1$,
       mediante regresión logística
       $P(y=1\mid x)=\operatorname{sigmoid}(wx)$ sin sesgo. Demuestre que la
       NLL es $2\log(1+e^{-w})$, que es decreciente para todo $w$ y tiende a
       $0$, y que ningún valor finito de $w$ alcanza ese mínimo. ¿Qué secuencia
       de lanzamientos de moneda del texto presenta el mismo problema y qué
       predice $w\to\infty$ para un nuevo punto en $x=0.1$?
    1. Añada la distribución a priori $w\sim\mathcal N(0,\tau^2)$. Demuestre que
       la estimación MAP resuelve $2\operatorname{sigmoid}(-w)=w/\tau^2$, y
       resuelva esta ecuación numéricamente para $\tau=1$. Generalice el resultado: para
       cualquier conjunto de datos linealmente separable, la NLL logística
       tiene ínfimo $0$ y carece de minimizador, mientras que una distribución
       a priori gaussiana devuelve una estimación MAP finita.
    1. Para la moneda, la asimetría de $\hat\theta=n_H/n$ es
       $(1-2\theta)/\sqrt{n\theta(1-\theta)}$. Evalúela para $\theta=0.7$ y
       para $\theta=0.95$ con $n=400$, y halle el valor de $n$ para el cual
       $\theta=0.95$ alcanza la misma asimetría que tiene $\theta=0.7$ con
       $n=400$. Para $\theta$ cercano a $1$, exprese la asimetría en función
       del número esperado de cruces $n(1-\theta)$. ¿Por qué es ese recuento,
       y no $n$, el que determina si el límite gaussiano es preciso?
    1. Simule $20{,}000$ conjuntos de datos de $n=400$ lanzamientos
       (`rng.binomial(n, theta, 20000) / n`), y represente el histograma de
       $\sqrt n(\hat\theta-\theta)$ para $\theta=0.7$ y $\theta=0.95$ frente a
       $\mathcal N\big(0,\theta(1-\theta)\big)$. Describa en qué se aparta el
       histograma de $\theta=0.95$ de la curva.
   :exlabel:`ex_mdl-maximum-likelihood-small-samples-boundary`

<!--en:01364979-->
1. **MAP en el logaritmo del cociente de probabilidades.** Parametrice la
   moneda mediante su logaritmo del cociente de probabilidades
   $\eta=\log\frac{\theta}{1-\theta}$, de modo que
   $\theta=\operatorname{sigmoid}(\eta)$ y
   $\frac{d\theta}{d\eta}=\theta(1-\theta)$. Conserve la distribución a priori
   uniforme $\mathrm{Beta}(1,1)$ sobre $\theta$ y la secuencia con $9$ caras y
   $4$ cruces.
    1. Use la fórmula de cambio de variables para densidades,
       $p_\eta(\eta)=p_\theta(\theta)\,\lvert d\theta/d\eta\rvert$, de la
       :numref:`sec_mdl-joint-distributions` para hallar la densidad a priori
       de $\eta$ que implica esta creencia. Demuestre que se trata de la
       densidad logística $e^{-\eta}/(1+e^{-\eta})^2$, es decir, la
       distribución de $\log\frac{U}{1-U}$ para una variable uniforme $U$, y
       explique el resultado mediante muestreo por transformada inversa, sin
       hacer cálculos.
    1. Halle la estimación MAP de $\eta$ y conviértala de vuelta a $\theta$.
       Compárela con la estimación MAP en la parametrización de $\theta$, con
       el MLE $\log\frac94$ de la :numref:`subsec_mdl-map-vs-posterior` y con
       la regla de sucesión de Laplace.
    1. Repita el apartado (b) para una distribución a priori general
       $\mathrm{Beta}(a,b)$ y recuentos $n_H,n_T$. ¿Qué resumen de la
       distribución a posteriori sobre $\theta$ reproduce la estimación MAP en
       el logaritmo del cociente de probabilidades?
    1. El MLE es equivariante, por lo que el MLE de $\theta^2$ es
       $\hat\theta^2$. Demuestre que su sesgo es
       $\mathbb{E}[\hat\theta^2]-\theta^2=\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$,
       y evalúelo en $\theta=9/13$, $n=13$. Concluya que ningún estimador puede
       ser a la vez equivariante bajo todas las reparametrizaciones suaves
       biyectivas e insesgado para todas ellas.
   :exlabel:`ex_mdl-maximum-likelihood-map-log-odds`

<!--en:444bc986-->
1. **Simetrías de una red ReLU.** ● Considere la red
   $f_{\boldsymbol{\theta}}(x)=\sum_{j=1}^h a_j\,\mathrm{ReLU}(w_jx)$ con una
   entrada escalar $x$ y parámetros
   $\boldsymbol{\theta}=(a_1,w_1,\ldots,a_h,w_h)$, junto con el modelo de
   regresión $y\sim\mathcal N(f_{\boldsymbol{\theta}}(x),\sigma^2)$ con
   $\sigma^2$ fija. La identificabilidad se define en la
   :numref:`subsec_mdl-mle-estimator-theory`.
    1. Demuestre que sustituir $(a_j,w_j)$ por $(c\,a_j,\,w_j/c)$ para
       cualquier $c>0$ deja inalterada a $f_{\boldsymbol{\theta}}$. ¿Cuántos
       vectores de parámetros distintos con la misma función produce la
       permutación de las unidades ocultas cuando no coinciden dos unidades?
    1. Demuestre a partir de la :eqref:`eq_mdl-fisher` que la información de
       Fisher de este modelo es
       $I(\boldsymbol{\theta})=\mathbb{E}_x\big[\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)\,\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)^\top\big]/\sigma^2$.
       Derive el cambio de escala del apartado (a) respecto a $c$ en $c=1$ para
       hallar un vector no nulo $\mathbf v$ tal que
       $I(\boldsymbol{\theta})\mathbf v=\mathbf 0$. ¿Qué hipótesis detrás de la
       :eqref:`eq_mdl-asymptotic-normality` falla?
    1. El elemento de la hessiana del error cuadrático medio
       $\tfrac1n\sum_i(y_i-f_{\boldsymbol{\theta}}(x_i))^2$ respecto a $a_j$ es
       $\tfrac2n\sum_i\mathrm{ReLU}(w_jx_i)^2$. ¿Cómo cambia este elemento bajo
       el cambio de escala del apartado (a)? Calcule el elemento
       correspondiente a $w_j$ y explique por qué, para una unidad ReLU, no
       contiene ningún término de residuo (fuera de los puntos angulosos
       $w_jx_i=0$). ¿Cómo cambia bajo el cambio de escala? ¿Qué implica esto
       para las medidas de planitud de un mínimo basadas en los valores propios
       de la hessiana :cite:`Dinh.Pascanu.Bengio.ea.2017`?
   :exlabel:`ex_mdl-maximum-likelihood-relu-symmetries`

<!--en:4923ca9c-->
1. **Un soporte que se desplaza.** ● Sean $x_1,\ldots,x_n$ independientes y
   uniformes en $[0,\theta]$ con $\theta>0$ desconocido. Este modelo infringe
   una de las condiciones de regularidad de la
   :numref:`subsec_mdl-mle-estimator-theory`.
    1. Escriba la verosimilitud como función de $\theta$ y demuestre que el MLE
       es $\hat\theta=\max_i x_i$. ¿Por qué igualar una derivada a cero no lo
       encuentra?
    1. Demuestre que
       $P\big(n(\theta-\hat\theta)>t\big)=\big(1-\tfrac{t}{n\theta}\big)^n$
       para $0\le t\le n\theta$, y halle el límite cuando $n\to\infty$. ¿A qué
       tasa en $n$ decrece el error? ¿Es gaussiano el límite?
    1. En el soporte, el score es $s(x;\theta)=-1/\theta$. Calcule
       $\mathbb{E}_\theta[s]$. ¿Qué paso en la deducción del score de media
       cero falla (compárese con el ejercicio
       :exref:`ex_mdl-integral-calculus-moving-support` de la
       :numref:`sec_mdl-expectation-gradients`)?
    1. El estimador insesgado $\tfrac{n+1}{n}\hat\theta$ tiene varianza
       $\theta^2/(n(n+2))$. Compárela con el valor
       $1/(n\,\mathbb{E}_\theta[s^2])$ que la :eqref:`eq_mdl-cramer-rao` daría
       como cota inferior. ¿Qué paso de la demostración de la cota falla aquí?
   :exlabel:`ex_mdl-maximum-likelihood-moving-support`

<!--en:f136f1ae-->
1. [extended] **Especificación incorrecta y el estimador sándwich.** ●● Este
   problema desarrolla la deducción heurística de la normalidad asintótica
   cuando las dos formas de la información de Fisher difieren. Cuando ningún
   miembro de la familia de modelos coincide con la ley generadora de los
   datos, el MLE converge al parámetro pseudoverdadero
   $\boldsymbol{\theta}^\dagger$ que minimiza la divergencia KL poblacional
   (:numref:`subsec_mdl-mle-limits`), y su dispersión deja de ser $I^{-1}/n$
   :cite:`White.1982`. Escriba
   $\mathbf A=-\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta}^\dagger)\big]$
   y
   $\mathbf B=\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\,s(x;\boldsymbol{\theta}^\dagger)^\top\big]$,
   con esperanzas tomadas bajo la ley generadora de los datos.
    1. Desarrolle la condición de primer orden
       $\sum_i s(x_i;\hat{\boldsymbol{\theta}})=\mathbf 0$ hasta primer orden
       en torno a $\boldsymbol{\theta}^\dagger$, y aplique el teorema del
       límite central a
       $\tfrac{1}{\sqrt n}\sum_i s(x_i;\boldsymbol{\theta}^\dagger)$ para
       argumentar que

       $$\sqrt n\,\big(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\dagger\big)\xrightarrow{d}\mathcal N\big(\mathbf 0,\ \mathbf A^{-1}\mathbf B\mathbf A^{-1}\big).$$

       ¿Por qué se cumple
       $\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\big]=\mathbf 0$ aunque
       el modelo sea incorrecto? Demuestre que la covarianza se reduce a la de
       la :eqref:`eq_mdl-asymptotic-normality` cuando el modelo es correcto.
    1. Ajuste un modelo de Poisson con tasa $\lambda$ a recuentos procedentes
       de una distribución binomial negativa con media $m$ y parámetro de forma
       $\alpha$, cuya varianza es $m+m^2/\alpha$. Halle $\hat\lambda$,
       $\lambda^\dagger$, $\mathbf A$ y $\mathbf B$. ¿En qué factor subestima
       la inversa de la información de Fisher la varianza de $\hat\lambda$?
    1. Ajuste la regresión de Poisson $\log\lambda(x)=w_0+w_1x$ con una
       característica mediante el método de Newton, que para este modelo toma
       la forma
       $\mathbf w\leftarrow\mathbf w+(\mathbf Z^\top\operatorname{diag}(\lambda_i)\mathbf Z)^{-1}\mathbf Z^\top(\mathbf y-\boldsymbol\lambda)$,
       con filas $(1, x_i)$ en $\mathbf Z$ y $\lambda_i=\lambda(x_i)$. Una
       observación es ahora un par $(x_i,y_i)$, y
       $\log p(y_i\mid x_i,\mathbf w)$ ocupa el lugar de
       $\log p(x\mid\boldsymbol{\theta})$ en $\mathbf A$ y $\mathbf B$; estime
       ambas matrices mediante promedios muestrales en el valor ajustado
       $\hat{\mathbf w}$. Genere $2{,}000$ conjuntos de datos de $n=500$ pares
       con $x\sim\mathcal N(0,1)$, $\mathbf w=(1,0.5)$ y recuentos binomiales
       negativos con $\alpha=2$: extraiga una tasa de la distribución gamma con
       parámetro de forma $\alpha$ y media $\lambda(x)$, y luego un recuento de
       Poisson con esa tasa. Compare tres errores estándar de $\hat w_1$: el
       obtenido a partir de la inversa de la información de Fisher, el del
       estimador sándwich y el de la dispersión de $\hat w_1$ entre conjuntos
       de datos. ¿Qué fracción de los intervalos nominales del $95\%$ de los
       dos primeros métodos cubre $w_1=0.5$? Repita el experimento con
       $\alpha=10^6$.
    1. El ejercicio :exref:`ex_mdl-distributions-poisson-regression`c de la
       :numref:`sec_mdl-exponential-family` muestra que el ajuste de Poisson
       sigue recuperando $\mathbf w$ cuando los recuentos presentan
       sobredispersión. ¿Qué parte del modelo tendría que ser incorrecta para
       que $\mathbf w^\dagger$ difiriera de $\mathbf w$? ¿Qué parámetro cubre
       en ese caso el intervalo sándwich del apartado (c)?
   :exlabel:`ex_mdl-maximum-likelihood-sandwich`

<!--en:229f8652-->
[Discusiones](https://d2l.discourse.group/t/416)

<!--en:2b46c1c0-->
[Discusiones](https://d2l.discourse.group/t/1096)

<!--en:8f59a3a0-->
[Discusiones](https://d2l.discourse.group/t/1097)

<!--en:8f59a3a0-2-->
[Discusiones](https://d2l.discourse.group/t/1097)

<!--en:3d2f153d-->
Máxima verosimilitud, información de Fisher y estimación MAP<br>**verosimilitud y NLL · cota inferior KL · modelos de ruido · score e información de Fisher · cota de Cramér-Rao · MAP y distribuciones a priori**

<!--en:819eec5a-->
::: {.slide title="Nueve caras en trece lanzamientos: ¿por qué 9/13?"}

<!--en:25d9aa8a-->
[Motivación y problema central]{.kicker}

<!--en:dd32f200-->
- **¿Qué principio selecciona $\hat{\theta} = 9/13 \approx 0.692$?** ¿Por qué es la frecuencia empírica el estimador adecuado y cómo define ese mismo principio las pérdidas para redes de $10^9$ parámetros?

<!--en:d46913ac-->
- **¿Con qué precisión determinan $13$ lanzamientos el parámetro $\theta$?** La curvatura $1/\sqrt{nI(\hat{\theta})} \approx 0.128$ da un intervalo del $95\%$ de $[0.44, 0.94]$ que aún abarca una moneda equilibrada ($\theta = 0.5$).

<!--en:a4f1dd57-->
- **¿Qué ocurre si $3$ lanzamientos dan $\mathrm{HHH}$?** Las distribuciones a priori (MAP) regularizan muestras pequeñas para que nunca se declare imposible obtener cruz ($\hat{\theta} = 1$).

<!--en:76db6728-->
::: {.slide title="El principio de máxima verosimilitud"}

<!--en:08cb5ebf-->
[La función de verosimilitud]{.kicker}

<!--en:6a2951d3-->
- **Probabilidad frente a verosimilitud:** Fijar $\boldsymbol{\theta}$ y variar $X$ produce una distribución normalizada sobre conjuntos de datos; fijar el conjunto observado $X$ y variar $\boldsymbol{\theta}$ da la **verosimilitud** (que no integra a $1$ sobre $\boldsymbol{\theta}$).

<!--en:514f665e-->
- **Enfoque frecuentista:** $\boldsymbol{\theta}$ es una constante desconocida fija; el MLE elige el vector de parámetros bajo el cual el conjunto de datos observado $X$ resultaba más probable.

<!--en:62572eb6-->
::: {.slide title="Ejemplo resuelto: la verosimilitud de la moneda"}

<!--en:b7088e6c-->
[Máxima verosimilitud de Bernoulli]{.kicker}

<!--en:8ba05e61-->
- **Los lanzamientos independientes se multiplican:** Para $n_H$ caras y $n_T$ cruces, la verosimilitud es $P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}$.

<!--en:26625088-->
- **El logaritmo conserva el máximo:** Al derivar $\log P(X \mid \theta) = n_H \log \theta + n_T \log(1-\theta)$ se obtiene:
  $$\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0 \implies \hat{\theta} = \frac{n_H}{n_H + n_T}$$

<!--en:2ea82a51-->
- **El tamaño muestral agudiza la curvatura:** Pasar de $9/13$ a $90/130$ mantiene el máximo en $\hat{\theta} = 9/13 \approx 0.69$, pero estrecha la curva de verosimilitud en un factor de $\sqrt{10} \approx 3.2\times$.

<!--en:c0ee66eb-->
::: {.slide title="Subdesbordamiento en punto flotante y la NLL"}

<!--en:78345ec6-->
[Estabilidad numérica]{.kicker}

<!--en:73d58e61-->
- **Subdesbordamiento de productos:** Multiplicar $10^9$ factores cercanos a $1/2$ produce $(1/2)^{10^9} = \texttt{0.0}$ en `float32` y `float64`, lo que destruye toda señal del gradiente.

<!--en:e3b71d02-->
- **NLL aditiva y SGD:** Aplicar $-\log$ convierte los productos en una suma bien condicionada cuyo gradiente se desacopla en promedios insesgados por minilote.

<!--en:1593669b-->
::: {.slide title="Minimización de la NLL mediante descenso de gradiente"}

<!--en:7233da4b-->
[Optimización numérica]{.kicker}

<!--en:adf19569-->
Incluso cuando existe una solución en forma cerrada, se puede minimizar numéricamente la NLL de la moneda $\ell(\theta) = -\bigl(n_H \log \theta + n_T \log(1-\theta)\bigr)$ con $n_H = 8{,}675{,}309$ caras y $n_T = 256{,}245$ cruces:

<!--en:d9b90987-->
**Trampa de sistemas (pérdida sumada frente a promediada):** Como $\ell(\theta)$ se *suma* sobre $n \approx 8.9 \times 10^6$ lanzamientos, su gradiente arrastra un factor $n$, lo que obliga a usar una tasa de aprendizaje diminuta `lr = 1e-9`. Dividir entre $n$ para minimizar la NLL *promedio* $\frac{1}{n}\ell(\boldsymbol{\theta})$ mantiene el tamaño de paso estable independiente del tamaño del lote o del conjunto de datos.

<!--en:27157b8f-->
::: {.slide title="Entropía cruzada y cota inferior de entropía empírica"}

<!--en:aeb9f79b-->
[Enfoque de la teoría de la información]{.kicker}

<!--en:062b578f-->
- **Por qué las curvas de entrenamiento alcanzan una meseta por encima de cero:** La entropía empírica $H(\hat{p}_{\mathrm{data}})$ viene fijada por los datos ($0.617$ nats para $9/13$ caras).

<!--en:410a2cc3-->
- **MLE como proyección de KL directa:** Minimizar la NLL promedio equivale a llevar $D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}}) \ge 0$ tan cerca de cero como lo permita la familia de modelos.

<!--en:07c976a5-->
::: {.slide title="MLE como minimización de la divergencia KL directa"}

<!--en:3f7996e5-->
[Geometría de la entropía cruzada]{.kicker}

<!--en:a63971ae-->
- **Cota inferior irreducible de los datos:** Para $9$ caras y $4$ cruces, la cota inferior de entropía empírica es $H(9/13) = 0.617$ nats, que solo se alcanza en $\hat{\theta} = 9/13$.

<!--en:6b2fa11d-->
- **Penalización KL de parámetros mal especificados:** Una moneda equilibrada ($\theta = 0.5$) incurre en $\log 2 = 0.693$ nats ($0.076$ nats de divergencia KL); $\theta = 0.9$ incurre en una brecha KL de $0.164$ nats.

<!--en:61b705b3-->
- **Cota inferior de entrenamiento frente a prueba en clasificación:** Cuando cada entrada de entrenamiento $\mathbf{x}_i$ es única, su distribución empírica de etiquetas es one-hot ($H = 0$), por lo que las redes sobreparametrizadas pueden llevar la NLL de entrenamiento a $0$ mientras la NLL en prueba reservada permanece acotada inferiormente por $H(Y \mid X)$.

<!--en:3992e64f-->
::: {.slide title="Datos continuos y entropía diferencial"}

<!--en:c401684a-->
[Verosimilitudes continuas]{.kicker}

<!--en:6d4e4879-->
Para observaciones continuas $x_1, \dots, x_n$ extraídas de una densidad $p(x \mid \boldsymbol{\theta})$, la probabilidad de acertar un número real exacto es cero. En su lugar, se exige que cada observación coincida dentro de una pequeña tolerancia $\epsilon > 0$:

<!--en:7808da11-->
- **La tolerancia de precisión se cancela:** La constante aditiva $-n\log\epsilon$ no depende de $\boldsymbol{\theta}$, por lo que minimizar la log-densidad negativa $-\sum_i \log p(x_i \mid \boldsymbol{\theta})$ es independiente de $\epsilon$.

<!--en:7096be43-->
- **Las densidades pueden superar $1$ (y la NLL puede ser negativa):** Como solo $\epsilon\,p(x \mid \boldsymbol{\theta})$ es una probabilidad adimensional, una densidad estrecha con varianza pequeña $\sigma^2 \ll 1$ cumple $p(x \mid \boldsymbol{\theta}) > 1$ y $\log p > 0$.

<!--en:f6a9b791-->
- **Objetivo KL poblacional:** En la población, bajo la densidad verdadera $p_\star$, $\mathbb{E}_{x \sim p_\star}[-\log p(x \mid \boldsymbol{\theta})] = h(p_\star) + D_{\mathrm{KL}}(p_\star \,\|\, p_{\boldsymbol{\theta}})$, donde $h(p_\star) = -\int p_\star(x)\log p_\star(x)\,dx$ es la entropía diferencial.

<!--en:4f0f1566-->
::: {.slide title="Los modelos de ruido dictan las pérdidas de entrenamiento"}

<!--en:584eb32f-->
[Funciones de pérdida probabilísticas]{.kicker}

<!--en:7b9f58ee-->
Suponer que los valores objetivo siguen $y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i) + \varepsilon_i$ con ruido gaussiano $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ produce $-\log \prod_i \mathcal{N}(y_i; \hat{y}_i, \sigma^2) = \frac{1}{2\sigma^2}\sum_i (y_i - \hat{y}_i)^2 + \frac{n}{2}\log(2\pi\sigma^2)$. Cada pérdida de entrenamiento habitual corresponde a una distribución condicional del ruido $p(y \mid \mathbf{x})$:

<!--en:c3c72eab-->
| Modelo de ruido $p(y \mid \mathbf{x})$ | NLL por ejemplo $-\log p(y \mid \mathbf{x})$ | Pérdida de aprendizaje profundo |

<!--en:2ba27c3f-->
| **Gaussiano** ($\sigma^2$ fija) | $\tfrac{1}{2\sigma^2}(y - \hat{y})^2 + \tfrac{1}{2}\log(2\pi\sigma^2)$ | Error cuadrático medio (MSE) |

<!--en:c77be15a-->
| **Bernoulli** ($y \in \{0, 1\}$) | $-y\log \hat{p} - (1-y)\log(1-\hat{p})$ | Entropía cruzada binaria (BCE) |

<!--en:530135ec-->
| **Categórico** ($\mathbf{y}$ one-hot) | $-\sum_{k=1}^K y_k \log \hat{p}_k$ | Entropía cruzada softmax |

<!--en:3c9cda8a-->
| **Laplace** (escala $s$ fija) | $\tfrac{1}{s}\lvert y - \hat{y}\rvert + \log(2s)$ | Error absoluto medio (MAE / $L_1$) |

<!--en:fdd22e54-->
No toda pérdida es una log-verosimilitud negativa: la pérdida de bisagra de las SVM $\max(0, 1 - y\hat{y})$ carece de una constante de normalización finita $Z(\hat{y}) = \sum_{y \in \{\pm 1\}} e^{-\phi(y,\hat{y})}$ independiente de la salida del modelo $\hat{y}$.

<!--en:01416f6e-->
::: {.slide title="Ruido gaussiano frente a Laplace ante valores atípicos"}

<!--en:8e715395-->
[Robustez y comportamiento de las colas]{.kicker}

<!--en:a63edbfa-->
- **Lecturas de un sensor $\{1, 2, 3, 4, 100\}$:** Ajuste de una única constante $c$ cuando la quinta lectura es un valor atípico corrupto.

<!--en:fa00789e-->
- **NLL gaussiana (cuadrática):** Minimizar $\frac{1}{2}\sum_i (y_i - c)^2$ impone $\sum_i (c - y_i) = 0$ y arrastra la estimación hacia la **media muestral** $c = 22$, porque el gradiente crece linealmente con el residuo.

<!--en:dbc12220-->
- **NLL de Laplace (lineal por tramos):** Minimizar $\sum_i \lvert y_i - c\rvert$ asigna a cada punto una pendiente unitaria $\pm 1$ sin importar la distancia y ancla la estimación en la **mediana muestral** $c = 3$.

<!--en:95f926bf-->
::: {.slide title="La función score tiene esperanza nula"}

<!--en:1bcd4dc3-->
[Optimalidad de primer orden]{.kicker}

<!--en:95b15fd5-->
- **Optimalidad de primer orden:** El MLE $\hat{\boldsymbol{\theta}}$ resuelve $\sum_{i=1}^n s(x_i; \hat{\boldsymbol{\theta}}) = \mathbf{0}$.

<!--en:764abaa9-->
- **Por qué el score medio se anula en $\boldsymbol{\theta}^\star$:** Con $\nabla_{\boldsymbol{\theta}} p = p\,\nabla_{\boldsymbol{\theta}} \log p$, al derivar $\int p(x \mid \boldsymbol{\theta})\,dx = 1$ bajo el signo integral se obtiene $\mathbb{E}_{\boldsymbol{\theta}}[s(x; \boldsymbol{\theta})] = \nabla_{\boldsymbol{\theta}} 1 = \mathbf{0}$.

<!--en:7cbc2e5d-->
::: {.slide title="Información de Fisher e identidad de curvatura"}

<!--en:5dac73e9-->
[Geometría de segundo orden]{.kicker}

<!--en:e49f0bf3-->
- **La identidad de la información:** Al derivar una vez más $\int s(x;\boldsymbol{\theta})p(x\mid\boldsymbol{\theta})\,dx = \mathbf{0}$ mediante la regla del producto se demuestra que $\mathbb{E}[\nabla^2 \log p] + \mathbb{E}[s\,s^\top] = \mathbf{0}$.

<!--en:35dbd72d-->
- **Dualidad:** La información de Fisher equivale simultáneamente a la **varianza del gradiente por ejemplo** y a la **curvatura esperada (hessiana) de la NLL**.

<!--en:ec050c55-->
::: {.slide title="Información de Fisher en tres modelos"}

<!--en:2988cf19-->
[Matrices de Fisher concretas]{.kicker}

<!--en:493ea609-->
- **Moneda de Bernoulli:** $s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta}$ y $-s'(x;\theta) = \frac{x}{\theta^2} + \frac{1-x}{(1-\theta)^2}$, por lo que al tomar esperanzas con $\mathbb{E}[x] = \theta$ se obtiene:
  $$I(\theta) = \frac{1}{\theta(1-\theta)}$$

<!--en:22f3b576-->
- **Gaussiana $\mathcal{N}(\mu, \sigma^2)$:** $I(\mu, \sigma) = \operatorname{diag}\bigl(\frac{1}{\sigma^2},\, \frac{2}{\sigma^2}\bigr)$, de modo que la curvatura de la NLL es el doble a lo largo de $\sigma$ que a lo largo de $\mu$.

<!--en:5bef0488-->
- **Localización de Cauchy:** Para $p(x\mid\theta) = \frac{1}{\pi(1+(x-\theta)^2)}$, al sustituir $x-\theta = \tan\varphi$ se obtiene $s = \sin 2\varphi$ e $I(\theta) = \mathbb{E}[\sin^2 2\varphi] = \frac{1}{2}$.

<!--en:e7a80930-->
::: {.slide title="Verificación de la identidad de la información mediante diferenciación automática"}

<!--en:641f1d8b-->
[Diferenciación automática]{.kicker}

<!--en:fa75d2ec-->
Cuando la integración en forma cerrada resulta tediosa, la diferenciación automática por observación del score y su derivada evalúa directamente ambas formas de la información de Fisher sobre $10{,}000$ realizaciones aleatorias de Cauchy en $\theta^\star = 0$:

<!--en:baef6490-->
Aunque la distribución de Cauchy tiene colas tan pesadas que su media y su varianza no existen, su score $s(x;\theta) = \frac{2(x-\theta)}{1+(x-\theta)^2}$ está acotado en $[-1, 1]$, lo que da una información de Fisher finita $I = 0.5$ y atenúa automáticamente los valores atípicos extremos.

<!--en:f1768641-->
::: {.slide title="Lectura de barras de error a partir de la curvatura de la NLL"}

<!--en:1b605a05-->
[Incertidumbre práctica]{.kicker}

<!--en:7d5641f9-->
- **Regla de la curvatura observada:** En $\hat{\theta} = 9/13$, $\ell''(\hat{\theta}) = 61.0 \implies \widehat{\mathrm{se}} = 1/\sqrt{61.0} = 0.128$.

<!--en:c9bd95c6-->
- **No se descarta una moneda equilibrada:** El intervalo de confianza del $95\%$ $[0.44, 0.94]$ incluye $\theta = 0.5$; reducir la semianchura a $\pm 0.05$ requiere $n \approx 330$ lanzamientos.

<!--en:0de79a1e-->
::: {.slide title="Consistencia del estimador de máxima verosimilitud"}

<!--en:82b1d939-->
[Convergencia en muestras grandes]{.kicker}

<!--en:50bedfea-->
Antes de analizar las fluctuaciones en torno a $\boldsymbol{\theta}^\star$, es necesario asegurar que $\hat{\boldsymbol{\theta}}_n \xrightarrow{P} \boldsymbol{\theta}^\star$ cuando $n \to \infty$. Por la ley de los grandes números, la NLL promedio empírica converge a la entropía cruzada poblacional:

<!--en:5c798d68-->
- **Cuatro condiciones de consistencia:** (1) datos i.i.d. procedentes de $p_{\boldsymbol{\theta}^\star}$, (2) **identificabilidad** ($p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}^\star} \implies \boldsymbol{\theta} = \boldsymbol{\theta}^\star$), (3) un mínimo poblacional bien separado y (4) **convergencia uniforme** de $\frac{1}{n}\ell(\boldsymbol{\theta})$ en $\boldsymbol{\theta}$.

<!--en:c2688de7-->
- **Por qué la convergencia puntual no basta:** La ley de los grandes números se cumple para cada $\boldsymbol{\theta}$ fijo, pero garantizar que el *minimizador* de la curva aleatoria converja al minimizador de la curva límite exige convergencia uniforme.

<!--en:5d79dd2f-->
- **Falta de identificabilidad en redes profundas:** Permutar unidades ocultas o cambiar la escala de capas ReLU modifica $\boldsymbol{\theta}$ sin cambiar la distribución predictiva $p_{\boldsymbol{\theta}}(y \mid \mathbf{x})$.

<!--en:05a3ec98-->
::: {.slide title="Normalidad asintótica del MLE"}

<!--en:817b730c-->
[Deducción en tres pasos]{.kicker}

<!--en:70781d40-->
- **1. Linealizar el score en $\boldsymbol{\theta}^\star$:** $0 = S_n(\hat{\theta}) \approx S_n(\theta^\star) + S_n'(\theta^\star)(\hat{\theta} - \theta^\star)$.

<!--en:b26529b7-->
- **2. Teorema del límite central sobre ley de los grandes números:** Por el teorema del límite central, $S_n(\theta^\star)/\sqrt{n} \xrightarrow{d} \mathcal{N}(0, I(\theta^\star))$; por la ley de los grandes números, $-S_n'(\theta^\star)/n \xrightarrow{P} I(\theta^\star)$, lo que da varianza $I / I^2 = 1/I$.

<!--en:e22043fe-->
::: {.slide title="Scoring de Fisher en el modelo de localización de Cauchy"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:031c5195-->
- **Por qué falla el método de Newton estándar en Cauchy:** Lejos del mínimo, la segunda derivada observada de Cauchy $\frac{2(1-u^2)}{(1+u^2)^2}$ se vuelve negativa para $\lvert u\rvert > 1$ y empuja los pasos de Newton cuesta arriba.

<!--en:ad5f0517-->
- **Scoring de Fisher:** Sustituir la curvatura observada por la curvatura esperada $nI = n/2 > 0$ da la actualización estable $\theta \leftarrow \theta + \frac{2}{n}S_n(\theta)$.

<!--en:42dc726c-->
- **Ajuste estrecho con $n = 100$:** En $4{,}000$ conjuntos de datos, el histograma de $\sqrt{n}(\hat{\theta} - \theta^\star)$ sigue a $\mathcal{N}(0, 1/I) = \mathcal{N}(0, 2)$ ($\mathrm{sd} \approx 1.40$-$1.47$ entre ejecuciones frente al límite $\sqrt{2} \approx 1.41$).

<!--en:a07ce1bd-->
::: {.slide title="La cota inferior de Cramér-Rao y la eficiencia"}

<!--en:f9549d60-->
[Optimalidad del MLE]{.kicker}

<!--en:f1aa0b99-->
¿Puede algún estimador insesgado ($\mathbb{E}_\theta[\tilde{\theta}] = \theta$ para todo $\theta$) alcanzar una varianza menor que $\frac{1}{nI(\theta)}$? Derivar $\int \tilde{\theta}(X)\,P(X \mid \theta)\,dX = \theta$ bajo el signo de la integral con $\partial_\theta P = P\,S_n$ produce:

<!--en:62f80413-->
Elevar al cuadrado ambos miembros establece la **cota de Cramér-Rao** $\operatorname{Var}(\tilde{\theta}) \ge \frac{1}{nI(\theta)}$, lo que demuestra que el MLE es **asintóticamente eficiente**. La comparación de tres estimadores de localización de Cauchy en los $4{,}000$ conjuntos de datos confirma la brecha:

<!--en:6cd224c6-->
::: {.slide title="Cuándo falla la teoría clásica del MLE"}

<!--en:9424be2e-->
[Escollos estadísticos y especificación incorrecta]{.kicker}

<!--en:f9943472-->
Cada condición de regularidad que sustenta la normalidad asintótica y la cota de Cramér-Rao puede fallar en la práctica:

<!--en:4efaa4d9-->
- **Sesgo en muestras finitas y fronteras:** El MLE de la varianza gaussiana divide por $n$ ($\mathbb{E}[\hat{\sigma}^2] = \frac{n-1}{n}\sigma^2$); en datos linealmente separables de regresión logística o lanzamientos $\mathrm{HHH}$, el ínfimo de la NLL se sitúa en $\pm\infty$ o en la frontera.

<!--en:adc36530-->
- **Soporte dependiente del parámetro:** Para $\mathrm{Uniform}(0, \theta)$, $\hat{\theta} = \max_i x_i$ converge a ritmo $1/n$ en lugar de $1/\sqrt{n}$, y $\frac{n+1}{n}\hat{\theta}$ logra varianza $O(1/n^2)$ y supera la fórmula formal de Cramér-Rao porque falla la derivación bajo el signo de la integral en la frontera móvil $x = \theta$.

<!--en:8a4aa2f4-->
- **Matriz de Fisher singular en redes ReLU:** El cambio de escala $(a_j, w_j) \mapsto (c a_j, w_j/c)$ deja invariante a $a_j \mathrm{ReLU}(w_j x)$, lo que crea valores propios nulos en $I(\boldsymbol{\theta})$ e impide que exista $I(\boldsymbol{\theta})^{-1}$.

<!--en:eb28f169-->
- **Especificación incorrecta y covarianza sándwich:** Cuando la ley verdadera de los datos $p_\star \notin \{p_{\boldsymbol{\theta}}\}$, el MLE converge a la proyección KL $\boldsymbol{\theta}^\dagger$, pero la varianza del score $\mathbf{B} = \mathbb{E}[s\,s^\top]$ ya no coincide con la curvatura esperada $\mathbf{A} = -\mathbb{E}[\nabla^2 \log p]$, lo que produce la **covarianza sándwich de Huber-White** $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\dagger) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1})$.

<!--en:411ad2b6-->
::: {.slide title="Patología de muestras pequeñas y estimación MAP"}

<!--en:ce677c5b-->
[Distribuciones a priori como regularizadores]{.kicker}

<!--en:25920106-->
- **Colapso del MLE por recuento nulo:** Con $3$ caras ($\mathrm{HHH}$), $\hat{\theta}_{\mathrm{MLE}} = 3/3 = 1$, lo que asigna una NLL infinita ($-\log 0 = \infty$) a la primera cruz futura.

<!--en:772c6878-->
- **Regularización MAP:** Una distribución a priori $\mathrm{Beta}(2,2)$ añade $1$ cara virtual y $1$ cruz virtual y desplaza $\hat{\theta}_{\mathrm{MAP}}$ a $4/5 = 0.80$ ($1.61$ nats ante una cruz futura).

<!--en:d94b19cb-->
::: {.slide title="Distribuciones a priori gaussiana y de Laplace: penalizaciones L2 y L1"}

<!--en:0be53040-->
[Decaimiento de pesos y dispersidad]{.kicker}

<!--en:083e7f88-->
- **Distribución a priori gaussiana $\to$ decaimiento de pesos $L_2$:** Una distribución a priori isótropa $\theta_j \sim \mathcal{N}(0, \tau^2)$ añade $-\log p(\boldsymbol{\theta}) = \frac{1}{2\tau^2}\|\boldsymbol{\theta}\|_2^2 + \mathrm{const}$. Combinada con ruido gaussiano en el valor objetivo $\mathcal{N}(\hat{y}_i, \sigma^2)$ y escalada por $\sigma^2 / n$:
  $$\frac{1}{n}\sum_{i=1}^n \frac{1}{2}(y_i - \hat{y}_i)^2 + \frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2, \quad \lambda = \frac{\sigma^2}{n\tau^2}$$

<!--en:3fd7ff2f-->
- **Distribución a priori de Laplace $\to$ dispersidad $L_1$:** $p(\boldsymbol{\theta}) \propto e^{-\|\boldsymbol{\theta}\|_1 / s}$ añade $\frac{1}{s}\|\boldsymbol{\theta}\|_1$, cuyo punto anguloso en $0$ lleva los pesos pequeños a ceros exactos.

<!--en:ed0b06e8-->
- **Desvanecimiento asintótico:** Cuando $n \to \infty$ o $\tau \to \infty$, $\lambda \to 0$ y MAP vuelve a converger al MLE.

<!--en:d960c3de-->
::: {.slide title="Distribuciones a priori Beta, pseudorrecuentos y reparametrización"}

<!--en:3f4ee11a-->
[Distribuciones a priori conjugadas y equivarianza]{.kicker}

<!--en:d4ff8d2c-->
Multiplicar la verosimilitud de la moneda $\theta^{n_H}(1-\theta)^{n_T}$ por una distribución a priori conjugada $\mathrm{Beta}(a,b)$ $\propto \theta^{a-1}(1-\theta)^{b-1}$ produce la distribución a posteriori $\mathrm{Beta}(n_H + a,\, n_T + b)$ $\propto \theta^{n_H+a-1}(1-\theta)^{n_T+b-1}$:

<!--en:4ea2cc29-->
- **El suavizado de suma uno es una media a posteriori:** Bajo la distribución a priori plana $\mathrm{Beta}(1,1)$, la media a posteriori es la regla de sucesión de Laplace $\frac{n_H+1}{n+2}$, mientras que la estimación MAP con distribución a priori plana es el MLE sin modificar $\frac{n_H}{n}$ (que requiere $\mathrm{Beta}(2,2)$ para llegar a $\frac{n_H+1}{n+2}$).

<!--en:51a8ff31-->
- **MAP no es invariante ante reparametrizaciones:** Bajo un cambio de variables $\eta = g(\theta)$, la densidad a posteriori incorpora el factor jacobiano $\lvert d\theta / d\eta\rvert$. Una distribución a priori plana $\mathrm{Beta}(1,1)$ en $\theta$ se convierte en la densidad logística $e^{-\eta}/(1+e^{-\eta})^2$ en el logaritmo del cociente de probabilidades $\eta = \log\frac{\theta}{1-\theta}$, lo que desplaza la estimación MAP para $9/13$ a $10/15 = 2/3$.

<!--en:422904c8-->
- **El MLE es equivariante:** Como la verosimilitud no tiene factor jacobiano, el MLE de $g(\theta)$ es siempre $g(\hat{\theta}_{\mathrm{MLE}})$.

<!--en:219d94cd-->
::: {.slide title="Repaso de conceptos: máxima verosimilitud, información de Fisher y MAP"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:a02997fc-->
1. **Tamaño muestral a partir de la curvatura de Fisher:** Una moneda muestra $9$ caras en $13$ lanzamientos ($\hat{\theta} \approx 0.69$). ¿Cuántos lanzamientos hacen falta para reducir el intervalo de confianza del $95\%$ $\hat{\theta} \pm 1.96/\sqrt{nI(\hat{\theta})}$ a una semianchura de $\pm 0.05$?

<!--en:4bfd5378-->
2. **Tres estimadores tras $\mathrm{HHH}$:** Para $3$ caras en $3$ lanzamientos, ¿cuáles son el MLE, la estimación MAP bajo $\mathrm{Beta}(2,2)$ y la media a posteriori bajo $\mathrm{Beta}(1,1)$?

<!--en:8cc4f300-->
3. **Información de Fisher mal especificada:** Se ajusta un modelo de Poisson ($\operatorname{Var}(X) = \lambda$) a recuentos sobredispersos con media verdadera $m = 4$ y varianza $m + m^2/\alpha = 12$ ($\alpha = 2$). ¿En qué factor subestima $(nI)^{-1}$ a $\operatorname{Var}(\hat{\lambda}_{\mathrm{MLE}})$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:a0a2d9b2-->
1. Al igualar $1.96\sqrt{0.69(0.31)/n} = 0.05$ se obtiene $n = \frac{1.96^2 \cdot 0.2139}{0.05^2} \approx 329$ lanzamientos, aproximadamente $25\times$ más datos para reducir la barra de error $5\times$.

<!--en:e6e2f15a-->
2. $\hat{\theta}_{\mathrm{MLE}} = 1$; $\hat{\theta}_{\mathrm{MAP}} = \frac{3+2-1}{3+2+2-2} = \frac{4}{5}$; y $\mathbb{E}[\theta \mid X] = \frac{3+1}{3+1+1} = \frac{4}{5}$ (regla de sucesión de Laplace).

<!--en:d96ad901-->
3. El MLE de Poisson es $\bar{X}$, con varianza verdadera $12/n$, mientras que la información de Fisher de Poisson $I = 1/\lambda$ predice $4/n$, lo que subestima la varianza verdadera en un factor de $1 + m/\alpha = 3$ (corregido por la varianza sándwich $B/A^2$).

<!--en:1d771dd2-->
::: {.slide title="Resumen: máxima verosimilitud, información de Fisher y MAP"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f932efc8-->
| Concepto | Forma matemática | Papel en estadística y aprendizaje profundo |

<!--en:a9205731-->
| **Log-verosimilitud negativa** | $\ell(\boldsymbol{\theta}) = -\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$ | Evita el subdesbordamiento; convierte productos en pérdidas aditivas por minilote |

<!--en:9993fdb3-->
| **Descomposición entropía-KL** | $\frac{1}{n}\ell(\boldsymbol{\theta}) = H(\hat{p}_{\mathrm{data}}) + D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}})$ | El MLE minimiza la divergencia KL directa por encima de la cota inferior de entropía de los datos |

<!--en:94f674c7-->
| **Ruido $\to$ pérdida de entrenamiento** | $\mathcal{N}(\hat{y}, \sigma^2) \to \mathrm{MSE}$; $\mathrm{Laplace}(\hat{y}, s) \to \mathrm{MAE}$ | La elección de la función de pérdida codifica un supuesto sobre las colas de los residuos |

<!--en:700ebf4b-->
| **Score e información de Fisher** | $I(\boldsymbol{\theta}) = \operatorname{Var}[s] = -\mathbb{E}[\nabla^2 \log p(x \mid \boldsymbol{\theta})]$ | Vincula las fluctuaciones del gradiente con la curvatura esperada del cuenco de la pérdida |

<!--en:dc4aaa96-->
| **Normalidad asintótica y cota de Cramér-Rao** | $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star) \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0}, I(\boldsymbol{\theta}^\star)^{-1}\bigr)$ | El MLE alcanza la cota inferior de varianza de Cramér-Rao cuando $n \to \infty$ |

<!--en:21953d12-->
| **Estimación MAP** | $\operatorname{argmin}_{\boldsymbol{\theta}} [\ell(\boldsymbol{\theta}) - \log p(\boldsymbol{\theta})]$ | La distribución a priori gaussiana da decaimiento de pesos $L_2$ ($\lambda = \frac{\sigma^2}{n\tau^2}$); la Beta añade pseudorrecuentos |
