<!--en:fed8961a-->
# Generalización en clasificación

<!--en:903e50a8-->
El clasificador de Fashion-MNIST alcanzó una exactitud (en inglés, accuracy) de aproximadamente el $83\%$ en $10{,}000$ imágenes de validación. ¿Hasta qué punto podemos confiar en esa cifra como garantía del rendimiento al clasificar nuevas prendas? Hay dos obstáculos fundamentales:

<!--en:1f7578d1-->
1. **Incertidumbre por el tamaño finito de la muestra y reutilización del conjunto de prueba:** Incluso un conjunto de prueba nuevo de $n = 10{,}000$ imágenes es solo una muestra aleatoria finita. En la práctica, la incertidumbre se complica porque consultamos la misma partición de evaluación una y otra vez para comparar modelos y ajustar hiperparámetros.

<!--en:7875c791-->
2. **Memorización frente a aprendizaje:** En espacios de dimensión alta donde todas las imágenes de entrenamiento son distintas, un modelo que memoriza sus etiquetas en una tabla de consulta alcanza una exactitud de entrenamiento del $100\%$, aunque predice al azar en cada imagen nueva. ¿Por qué un error de entrenamiento bajo garantiza un error poblacional bajo para un clasificador *lineal*, si un error de entrenamiento nulo no ofrece esa garantía para un modelo que memoriza?

<!--en:81b11a8a-->
En la :numref:`sec_generalization_basics` presentamos de forma cualitativa el sobreajuste (en inglés, overfitting) y las particiones de validación en regresión. En esta sección estudiamos de forma cuantitativa la generalización en clasificación. Deducimos intervalos de confianza con garantías para muestras finitas e intervalos asintóticos para un conjunto de prueba de tamaño $n$. Cuantificamos cuánto aumentan las puntuaciones por efecto del sesgo de selección y del sobreajuste adaptativo cuando reutilizamos ese conjunto. También presentamos la *dimensión de Vapnik-Chervonenkis (VC)* y la *convergencia uniforme*, dos conceptos de la teoría del aprendizaje estadístico.

<!--en:a222c2a2-->
## El conjunto de prueba

<!--en:d30250f2-->
### Error empírico y error poblacional

<!--en:9610918a-->
Fijemos un único clasificador $f$ *antes* de extraer un conjunto de prueba independiente $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n$ con observaciones independientes e idénticamente distribuidas según la distribución poblacional $P(X, Y)$. El *error empírico* del clasificador en $\mathcal{D}$ y su verdadero *error poblacional* son, respectivamente,

<!--en:b4bbb134-->
Como fijamos $f$ de antemano, los indicadores de error son independientes. Cada indicador $\mathbf{1}(f(\mathbf{x}^{(i)}) \neq y^{(i)})$ tiene distribución $\mathrm{Bernoulli}(\epsilon(f))$, media $\epsilon(f)$ y varianza $\epsilon(f)(1 - \epsilon(f)) \leq 1/4$. Por tanto, el error de prueba $\epsilon_{\mathcal{D}}(f)$ es un estimador insesgado (en inglés, unbiased estimator) del error poblacional, pues $\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$. Su error estándar es

<!--en:7c00662d-->
Para el clasificador de Fashion-MNIST ($\epsilon(f) \approx 0.17$), con $n = 10{,}000$ imágenes de prueba, el error estándar es $\sqrt{0.17 \times 0.83 / 10{,}000} \approx 0.0038$ ($0.38$ puntos porcentuales). Según la ley de escalado $1/\sqrt{n}$, para reducir a la mitad la incertidumbre de la medición necesitamos *cuadruplicar* el número de ejemplos de prueba.

<!--en:160e6ce3-->
### Intervalos de confianza y desigualdad de Hoeffding

<!--en:1e53d7f2-->
Para convertir el error estándar en un intervalo de confianza del $95\%$ de la forma $\epsilon_{\mathcal{D}}(f) \pm r$, disponemos de dos herramientas:

<!--en:a91d8c3b-->
1. **Intervalo normal asintótico (teorema del límite central):** Cuando $n$ es grande, la distribución de $\epsilon_{\mathcal{D}}(f)$ es aproximadamente normal. El error de prueba dista como máximo $1.96$ errores estándar de $\epsilon(f)$ con probabilidad $\approx 0.95$:
   $$P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \leq 1.96\sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}}\right) \approx 0.95.$$
   Con $\epsilon \approx 0.17$ y $n = 10{,}000$, el intervalo normal del $95\%$ tiene un radio de $1.96 \times 0.0038 \approx 0.007$ ($\pm 0.7$ puntos porcentuales). En el peor caso ($\epsilon = 1/2$), para obtener al $95\%$ de confianza un radio $\leq 0.01$ hacen falta $n \geq (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ ejemplos. Así podemos interpretar el tamaño de los conjuntos de prueba de MNIST, Fashion-MNIST y CIFAR-10: sus $10{,}000$ ejemplos permiten estimar la exactitud con un margen de aproximadamente un punto porcentual.

<!--en:2a25c91b-->
2. **Intervalo de Hoeffding para muestras finitas:** La cobertura de la aproximación normal puede quedar muy por debajo del nivel nominal cuando $\epsilon(f)$ está muy cerca de $0$. En un conjunto de prueba pequeño puede que no observemos ningún error. Si usamos ese error observado para calcular el radio del intervalo normal, obtenemos $0$. La *desigualdad de Hoeffding* :cite:`Hoeffding.1963` solo requiere que cada indicador de error tome valores en $[0, 1]$ y proporciona una cota válida para todo $n$ y cualquier distribución sin recurrir a una aproximación asintótica (:numref:`sec_mdl-concentration-generalization`):
   $$
   P\left(|\epsilon_\mathcal{D}(f) - \epsilon(f)| \geq t\right) \leq 2\exp\left(-2nt^2\right).
   $$
   :eqlabel:`eq_generalization-classification-hoeffding`
   Al igualar el lado derecho a $\delta = 0.05$, obtenemos para el intervalo de Hoeffding del $95\%$ el radio $r = \sqrt{\log(2/\delta)/(2n)}$. Necesitamos $n \geq \log(40)/(2 \times 0.01^2) \approx 18{,}445$ ejemplos para que $r \leq 0.01$, aproximadamente el doble de los que indica la aproximación normal. Para esta comparación usamos en la aproximación normal la varianza máxima, $1/4$. La cota exponencial de Hoeffding para la probabilidad de cola vale para todo $n$ y da un radio mayor que el calculado con el cuantil exacto de la distribución normal.

<!--en:24b3b403-->
Simulemos $10{,}000$ conjuntos de prueba independientes para cada tamaño considerado en el intervalo $n \in [100, 10{,}000]$ y para cada uno de dos clasificadores (uno con $\epsilon = 0.17$ y otro con $\epsilon = 0.01$). Representemos la cobertura empírica de ambos intervalos del $95\%$:

<!--en:67475f41-->
Con $\epsilon = 0.17$, el intervalo normal con varianza estimada mantiene una cobertura cercana al $95\%$ para cada valor de $n$. Con $\epsilon = 0.01$ y valores pequeños de $n$, son frecuentes los conjuntos de prueba sin errores y la cobertura del intervalo normal llega a caer hasta el $\sim 63\%$. En cambio, la cobertura del intervalo conservador de Hoeffding supera el $95\%$ en todos los casos.

<!--en:1494224d-->
## Reutilización del conjunto de prueba

<!--en:dfe8084b-->
### Selección entre muchos clasificadores

<!--en:ac3fb4b5-->
¿Qué ocurre si evaluamos $k$ clasificadores candidatos fijos $f_1, \ldots, f_k$ en el *mismo* conjunto de prueba $\mathcal{D}$ y comunicamos el resultado del ganador? Aunque fijemos los $k$ candidatos antes de extraer $\mathcal{D}$, al elegir la mejor puntuación seleccionamos al candidato que más suerte tuvo en $\mathcal{D}$. Por la *cota de la unión* (en inglés, union bound), la probabilidad de que ocurra al menos uno de $k$ sucesos adversos es, como máximo, la suma de sus probabilidades individuales. Al aplicar esta cota a la :eqref:`eq_generalization-classification-hoeffding`, obtenemos

<!--en:16125953-->
Si igualamos el miembro derecho a $\delta$, vemos que, para garantizar una cobertura simultánea de al menos $1 - \delta$ en los $k$ modelos, el radio de confianza aumenta a $\sqrt{\log(2k/\delta)/(2n)}$. El radio crece despacio, como $\sqrt{\log k}$. Comparar $k = 1{,}000$ modelos fijos solo aumenta el radio en un factor logarítmico. Aun así, consideremos $n = 1{,}000$ etiquetas de prueba asignadas al lanzar una moneda y $k = 10{,}000$ clasificadores que también predicen cada etiqueta al lanzar una moneda. Cada clasificador tiene una exactitud real de $0.50$. A medida que comparamos más clasificadores, la exactitud de prueba del más afortunado aumenta siguiendo la curva $0.5 + \sqrt{\log(k)/(2n)}$ hasta llegar a $\sim 0.56$:

<!--en:80071a3e-->
### Sobreajuste adaptativo

<!--en:cd305990-->
El sesgo de selección se vuelve mucho más peligroso cuando elegimos nuevos candidatos *de forma adaptativa* según las puntuaciones de prueba anteriores :cite:`Dwork.Feldman.Hardt.ea.2015`. En cuanto los resultados de prueba guían el diseño del modelo, los clasificadores dejan de ser independientes de $\mathcal{D}$. Por tanto, ya no se aplica la garantía que dedujimos con la cota de la unión en la :eqref:`eq_generalization-classification-union`. Como en el experimento de :citet:`Blum.Hardt.2015`, tomemos solo los primeros $1{,}000$ clasificadores del experimento anterior. Conservemos únicamente los que por azar obtuvieron una puntuación superior a $0.50$ en el conjunto de prueba y veamos qué ocurre si elegimos por mayoría la etiqueta de cada ejemplo de prueba:

<!--en:b29a84a8-->
Sin ver una sola etiqueta de prueba, basta con hacer $1{,}000$ consultas que devuelven un único escalar, la exactitud. El voto mayoritario de estos clasificadores que predicen al azar alcanza una exactitud de prueba del $\sim 70\%$, aunque su exactitud poblacional sigue siendo del $50\%$ en datos nuevos. De hecho, con $O(n)$ consultas podemos reconstruir todas las etiquetas de prueba (véase el ejercicio :exref:`ex_generalization-classification-leaking-test-set`). Por eso, para optimizar los hiperparámetros y explorar arquitecturas debemos usar una partición de validación (ejercicio :exref:`ex_generalization-classification-validation-split`) y reservar el conjunto de prueba para una única evaluación final.

<!--en:a894358c-->
¿Hasta qué punto ha perjudicado una década de reutilización a los benchmarks habituales? Cuando :citet:`Recht.Roelofs.Schmidt.ea.2019` recopilaron nuevos conjuntos de prueba para CIFAR-10 e ImageNet, la exactitud de los modelos cayó entre $3$ y $15$ puntos porcentuales, pero su ordenación apenas cambió. El caso extremo que acabamos de ver es posible, aunque en la práctica los modelos se habían sobreajustado a estos conjuntos de prueba mucho menos de lo que permite la teoría. La caída de la exactitud se explica mejor por un pequeño cambio en la distribución de datos, tema de la :numref:`sec_environment-and-distribution-shift`.

<!--en:ac5d0d9e-->
## Teoría del aprendizaje estadístico

<!--en:f8c39c74-->
### Convergencia uniforme

<!--en:10f0f195-->
Elegimos un clasificador $f_{\mathcal{S}}$ de una clase de hipótesis $\mathcal{F}$ al minimizar el error de entrenamiento $\epsilon_{\mathcal{S}}(f)$ en un conjunto de entrenamiento $\mathcal{S}$ de tamaño $n$. ¿Cómo podemos garantizar *a priori* que ese clasificador generalizará a la población? Como el algoritmo de aprendizaje elige $f_{\mathcal{S}} \in \mathcal{F}$ después de examinar $\mathcal{S}$, necesitamos que el error de entrenamiento se mantenga cerca del error poblacional *simultáneamente para toda función $f \in \mathcal{F}$* (*convergencia uniforme*). Si $\mathcal{F}$ es finita ($|\mathcal{F}| < \infty$), aplicamos la cota de la unión de la :eqref:`eq_generalization-classification-union` a las $k = |\mathcal{F}|$ hipótesis evaluadas en $\mathcal{S}$. Así, con probabilidad de al menos $1 - \delta$, se cumple

<!--en:6fc7ac3c-->
### La dimensión VC y la cota VC

<!--en:c98e15eb-->
En familias con parámetros continuos, como la de los semiespacios lineales $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ en $\mathbb{R}^d$, se cumple $|\mathcal{F}| = \infty$, por lo que la :eqref:`eq_generalization-classification-finite` no aporta información. Sin embargo, :citet:`Vapnik.Chervonenkis.1971` observaron que, en cualquier conjunto finito de $n$ puntos, basta con comparar las etiquetas binarias $\pm 1$ que asignan dos clasificadores. Si coinciden punto por punto, los clasificadores son indistinguibles en ese conjunto $\mathcal{S}$. Decimos que $\mathcal{F}$ *fragmenta* (en inglés, shatter) un conjunto de $m$ puntos si las funciones de $\mathcal{F}$ pueden producir los $2^m$ etiquetados binarios posibles de esos $m$ puntos. La *dimensión de Vapnik-Chervonenkis (VC)* $v = \mathrm{VC}(\mathcal{F})$ es el tamaño del mayor conjunto de puntos que $\mathcal{F}$ puede fragmentar:

<!--en:05281bbc-->
- **Las rectas en el plano ($\mathbb{R}^2$) tienen dimensión VC $3$ (:numref:`fig_mdl-clf-shattering`):** Para cualesquiera tres puntos no colineales, se puede obtener cada uno de los $2^3 = 8$ etiquetados con una recta. En cambio, las rectas no pueden fragmentar ningún conjunto de cuatro puntos en $\mathbb{R}^2$. En un cuadrilátero convexo, las diagonales se cruzan, por lo que ninguna recta separa los dos vértices de una diagonal de los dos de la otra. Además, todo semiplano que contiene los tres vértices de un triángulo contiene también cualquier punto de su interior.

<!--en:1e20371c-->
- **Los semiespacios lineales en $\mathbb{R}^d$ tienen dimensión VC $d + 1$ (ejercicio :exref:`ex_generalization-classification-linear-vc`):** Fragmentan el conjunto formado por el origen y los $d$ vectores de la base canónica. Por el teorema de Radon, no pueden fragmentar ningún conjunto de $d + 2$ puntos en $\mathbb{R}^d$.

<!--en:92f4365d-->
- **Los modelos que memorizan mediante una tabla de consulta sin restricciones tienen $v = \infty$:** Fragmentan cualquier conjunto finito de puntos distintos.

<!--en:0afc182b-->
![Las rectas en $\mathbb{R}^2$ fragmentan cualquier conjunto de tres puntos no colineales (izquierda, los $2^3 = 8$ etiquetados), pero no pueden fragmentar ningún conjunto de cuatro puntos (centro y derecha).](../img/mdl-clf-shattering.svg)

<!--en:28f11a0e-->
Por el *lema de Sauer*, cuando $n \geq v$, el número de etiquetados distintos que una clase de dimensión VC $v$ puede inducir en $n$ puntos crece a lo sumo de forma polinómica. Hay como máximo $(en/v)^v$ etiquetados, frente a los $2^n$ que habría sin restricciones. Una versión simetrizada de la cota de la unión aplicada a esos etiquetados (véase la :numref:`sec_mdl-generalization-bounds`) permite acotar el error de generalización. Un análisis más fino da la siguiente *cota VC*. Existe una constante absoluta $c$ tal que, con probabilidad de al menos $1 - \delta$ respecto a la elección aleatoria del conjunto de entrenamiento $\mathcal{S}$, se cumple

<!--en:f34cb051-->
Este teorema responde a la pregunta inicial. Como los clasificadores lineales en $\mathbb{R}^d$ tienen dimensión VC finita $v = d + 1$, lograr un error de entrenamiento bajo cuando $n \gg d$ garantiza un error poblacional bajo para *cualquier* distribución $P$. Un modelo que memoriza y tiene dimensión VC infinita carece de esa garantía. A su vez, las cotas de convergencia uniforme para el peor caso deben cumplirse incluso para distribuciones adversarias. Por eso, la :eqref:`eq_generalization-classification-vc` da una cota numérica poco ajustada para imágenes naturales. Para un solo semiespacio que separa una clase del resto, el término $\sqrt{785 / 60{,}000} \approx 0.11$ aún debe multiplicarse por la constante $c$, y la capacidad de las diez clases en conjunto es todavía mayor. En Fashion-MNIST, la diferencia que observamos entre el error de entrenamiento y el de prueba fue de $0.01$. La cota deja de aportar información ($v \geq n$) para las redes neuronales profundas sobreparametrizadas capaces de memorizar etiquetas aleatorias :cite:`zhang2021understanding`. Retomaremos esta cuestión en la :numref:`sec_generalization_deep`. Mientras tanto, usamos conjuntos de prueba reservados para obtener mediciones empíricas precisas.

<!--en:30ac03ff-->
## Resumen

<!--en:21da077a-->
En un conjunto de prueba de $n$ ejemplos que se ha mantenido al margen del entrenamiento y de la selección del modelo, el error empírico $\epsilon_{\mathcal{D}}(f)$ de un clasificador fijo tiene un error estándar de $\sqrt{\epsilon(1-\epsilon)/n} \leq 0.5/\sqrt{n}$. Por tanto, para estimar la exactitud con un margen de un punto porcentual y un nivel de confianza del $95\%$, se necesitan unos $10{,}000$ ejemplos de prueba según la aproximación normal o unos $18{,}500$ según la cota de Hoeffding para muestras finitas. Si reutilizamos el mismo conjunto de prueba para elegir entre $k$ modelos fijos, la incertidumbre aumenta lentamente, según $\sqrt{\log(2k/\delta)/(2n)}$. En cambio, si usamos las puntuaciones de prueba anteriores para diseñar cada modelo, pueden bastar muchas menos consultas para que el modelo se sobreajuste al conjunto de prueba. Para acotar el error poblacional a partir del error de entrenamiento por sí solo, la teoría del aprendizaje estadístico mide la capacidad de una clase de hipótesis mediante la dimensión VC $v$. Esta es el tamaño del mayor conjunto de puntos que la clase puede fragmentar ($v = d + 1$ para los semiespacios lineales en $\mathbb{R}^d$). Así se obtiene una cota uniforme de orden $O(\sqrt{v/n})$. La dimensión VC explica por qué, si un conjunto de datos tiene más puntos que esa dimensión, los modelos lineales no pueden reproducir todos sus etiquetados posibles. Para las redes profundas sobreparametrizadas, la cota no aporta información.

<!--en:2294243a-->
## Ejercicios

<!--en:81b67333-->
1. **Dos modelos, un solo conjunto de prueba.** Según un artículo, en un conjunto de prueba de 10 000 imágenes el modelo A alcanza una exactitud del 91.2 % y el modelo B, del 91.6 %.
    1. Calcule el error estándar de cada estimación de la exactitud y el radio del intervalo de confianza del 95 % según la aproximación normal. ¿Sería estadísticamente significativa la diferencia de 0.4 puntos porcentuales si se evaluara cada modelo en un conjunto de prueba independiente de ese tamaño?
    1. En realidad, los dos modelos se evaluaron en las mismas 10 000 imágenes. Explique por qué ahora importan las imágenes en las que un modelo acierta y el otro falla. Si el artículo indicara qué modelos acertaron en cada imagen de prueba, ¿cómo determinaría si la diferencia es significativa?
    1. ¿Qué tamaño debería tener cada conjunto de prueba para que una diferencia de 0.4 puntos porcentuales entre dos modelos evaluados de forma independiente superara el radio del intervalo de confianza de la diferencia?

<!--en:92a83d64-->
1. **Ningún error en el conjunto de prueba.** Un clasificador no comete ningún error en un conjunto de prueba de $n$ ejemplos.
    1. Indique el intervalo que se obtiene con la aproximación normal al usar $\epsilon_\mathcal{D}(f)$ en lugar de $\epsilon(f)$, y el intervalo de Hoeffding.
    1. Demuestre que un clasificador con error poblacional $\epsilon$ no comete ningún error en $n$ ejemplos de prueba independientes con probabilidad $(1 - \epsilon)^n \leq e^{-n\epsilon}$. Deduzca que, si $\epsilon \geq 3/n$, la probabilidad de no observar errores en un conjunto de prueba es inferior a 0.05 (la «regla de tres»).
    1. Compare $3/n$ con el radio del intervalo de Hoeffding para $n = 100$ y $n = 10{,}000$. Explique la diferencia.

<!--en:004bc261-->
1. **Filtración de las etiquetas de un conjunto de prueba.** Otra persona tiene un conjunto de prueba $\mathcal{D}$ de $n$ ejemplos con etiquetas binarias y solo publica las entradas. Puede enviar cualquier modelo $f$, sin restricciones sobre la clase de modelos. Como respuesta, solo recibe el error de prueba $\epsilon_\mathcal{D}(f)$.
    1. Proponga una estrategia para recuperar todas las etiquetas de prueba y obtener así un modelo con error de prueba $0$, sea cual sea su error poblacional. Indique cuántos envíos requiere la estrategia.
    1. Cada respuesta $\epsilon_\mathcal{D}(f)$ toma uno de $n+1$ valores. Use este hecho para deducir una cota inferior del número de envíos que necesita cualquier estrategia para distinguir los $2^n$ etiquetados posibles.
   :exlabel:`ex_generalization-classification-leaking-test-set`

<!--en:a64688b0-->
1. [code] **Una partición de validación para Fashion-MNIST.** En este capítulo seleccionamos los modelos con las 10 000 imágenes de prueba. En su lugar, reserve 10 000 de las 60 000 imágenes de entrenamiento como partición de validación y entrene un modelo de regresión softmax con las 50 000 restantes.
    1. Elija la tasa de aprendizaje entre los valores de $\{0.01, 0.03, 0.1, 0.3, 1\}$ según la exactitud que obtenga con cada uno en la partición de validación.
    1. Evalúe el modelo seleccionado una sola vez con las imágenes de prueba y compare su exactitud de prueba con su exactitud de validación. ¿Es la diferencia, en valor absoluto, menor o igual que el radio del intervalo de confianza del 95 % para 10 000 ejemplos?
    1. Explique por qué la exactitud de prueba, medida una sola vez después de la selección, es una estimación insesgada de la exactitud poblacional del modelo seleccionado, mientras que la mejor exactitud de validación no lo es.
   :exlabel:`ex_generalization-classification-validation-split`

<!--en:e5b9e697-->
1. **Dimensión VC de los clasificadores lineales.** ● Considere los clasificadores lineales $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top \mathbf{x} + b)$ en $\mathbb{R}^d$.
    1. Demuestre que fragmentan el conjunto de los $d+1$ puntos $\mathbf{0}, \mathbf{e}_1, \ldots, \mathbf{e}_d$. Dadas etiquetas arbitrarias $y_0, y_1, \ldots, y_d \in \{\pm 1\}$, construya $b$ y $\mathbf{w}$ que produzcan ese etiquetado. Como pista, observe que $f(\mathbf{0})$ depende solo de $b$, así que elija primero $b$.
    1. Sean $\mathbf{x}_1, \ldots, \mathbf{x}_{d+2} \in \mathbb{R}^d$. Demuestre que los $d + 2$ vectores $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$, que se obtienen al añadir un 1 al final de cada $\mathbf{x}_i$, son linealmente dependientes. Por tanto, $\sum_i a_i [\mathbf{x}_i, 1] = \mathbf{0}$ para ciertos coeficientes $a_i$, al menos uno de ellos distinto de cero. Sea $I$ el conjunto de índices con $a_i > 0$ y $J$ el de índices con $a_i < 0$. Demuestre que ambos conjuntos son no vacíos y que ningún clasificador lineal puede etiquetar los puntos con índices en $I$ con $+1$ y los puntos con índices en $J$ con $-1$ a la vez. Como pista, evalúe $\sum_i a_i (\mathbf{w}^\top \mathbf{x}_i + b)$ de dos maneras.
    1. Concluya que la dimensión VC es $d + 1$ y demuestre que las envolventes convexas de $\{\mathbf{x}_i : i \in I\}$ y $\{\mathbf{x}_j : j \in J\}$ se intersecan.
   :exlabel:`ex_generalization-classification-linear-vc`

<!--en:c95a590c-->
1. **Dimensión VC de los polinomios.** ¿Cuál es la dimensión VC de la clase de clasificadores $f(x) = \operatorname{sign}(p(x))$ si $p$ es un polinomio de grado a lo sumo cinco en la variable $x \in \mathbb{R}$? ¿Cuál es esa dimensión para $\mathbf{x} \in \mathbb{R}^d$? Como pista, observe que un clasificador de este tipo es lineal en los monomios de $\mathbf{x}$. A continuación, indique qué predice la cota VC sobre el error de entrenamiento de un clasificador polinómico de grado cinco en Fashion-MNIST y explique por qué nadie entrena un clasificador así.

<!--en:a5698e8c-->
[Discusiones](https://d2l.discourse.group/t/6829)

<!--en:f9b96ebe-->
Generalización en clasificación: barras de error, reutilización del conjunto de prueba y teoría VC<br>**error empírico frente a error poblacional · intervalo normal asintótico e intervalo de Hoeffding · cota de la unión · sobreajuste adaptativo · fragmentación y dimensión VC**

<!--en:f58e5766-->
::: {.slide title="Dos obstáculos entre la exactitud medida y la real"}

<!--en:cf19954c-->
[Por qué la generalización necesita una teoría cuantitativa]{.kicker}

<!--en:855e2278-->
El clasificador de Fashion-MNIST alcanzó una exactitud del $\sim 83\%$ en $10{,}000$ imágenes de validación y del $\sim 84\%$ en $60{,}000$ imágenes de entrenamiento. ¿Hasta qué punto son fiables estas cifras para prendas nuevas?

<!--en:526f9544-->
- **Incertidumbre por el tamaño finito de la muestra y reutilización del conjunto de prueba:** Incluso con un conjunto de prueba de $n = 10{,}000$ imágenes que se usa por primera vez, las barras de error reflejan la incertidumbre de la exactitud estimada del clasificador. Consultar esa partición repetidamente para seleccionar modelos debilita la garantía estadística.

<!--en:c9bc5577-->
- **Memorización frente a aprendizaje:** Un modelo que memoriza mediante una tabla de consulta alcanza una exactitud de entrenamiento del $100\%$ (error del $0\%$), aunque predice al azar en imágenes nuevas. ¿Por qué un error de entrenamiento bajo garantiza que un modelo *lineal* generaliza, mientras que un error nulo en un modelo que memoriza no ofrece garantía alguna?

<!--en:139e5e2a-->
::: {.slide title="Error empírico frente a error poblacional de un clasificador fijo"}

<!--en:41523816-->
[El error de prueba como media de ensayos de Bernoulli]{.kicker}

<!--en:4b317773-->
Fijar un único clasificador $f$ **antes** de extraer un conjunto de prueba $\mathcal{D} = \{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim P(X, Y)$ con observaciones i.i.d.:

<!--en:b8b8637e-->
- **Media insesgada de variables de Bernoulli:** Cada indicador de error es el resultado de un ensayo $\mathrm{Bernoulli}(\epsilon(f))$ independiente. La media de los indicadores cumple $\mathbb{E}[\epsilon_{\mathcal{D}}(f)] = \epsilon(f)$ y tiene el siguiente error estándar:
  $$\mathrm{SE}\big(\epsilon_{\mathcal{D}}(f)\big) = \sqrt{\frac{\epsilon(f)(1 - \epsilon(f))}{n}} \le \frac{0.5}{\sqrt{n}}$$

<!--en:f2557567-->
- **Valor de referencia ($\epsilon \approx 0.17, n = 10\text{k}$):** $\mathrm{SE} \approx 0.38\%$. Para reducir el error estándar a la mitad, hay que multiplicar la cantidad de datos de prueba por cuatro ($4\times$).

<!--en:86d1d0d4-->
::: {.slide title="Intervalos de confianza asintóticos del 95 % según el teorema del límite central"}

<!--en:63957883-->
[Qué se puede medir con n = 10 000 ejemplos de prueba]{.kicker}

<!--en:d2ce999e-->
Por el teorema del límite central, $\epsilon_{\mathcal{D}}(f)$ dista como máximo $1.96$ errores estándar de $\epsilon(f)$ con probabilidad $\approx 0.95$:

<!--en:a729746a-->
- **Radio para Fashion-MNIST ($\epsilon = 0.17, n = 10\text{k}$):** $r_{\text{normal}} = 1.96 \times 0.0038 \approx \pm 0.7\%$

<!--en:952fbd7f-->
- **Interpretación de $n = 10{,}000$:** En el peor caso ($\epsilon = 1/2$), un radio $\le \pm 1\%$ requiere $n \ge (1.96 \times 0.5 / 0.01)^2 = 9{,}604$ imágenes de prueba. Por tanto, los conjuntos de prueba de $10{,}000$ imágenes de MNIST, Fashion-MNIST y CIFAR-10 permiten estimar la exactitud con un margen de alrededor de un punto porcentual.

<!--en:6a035b84-->
::: {.slide title="Garantías para muestras finitas mediante la desigualdad de Hoeffding"}

<!--en:65acd850-->
[Concentración independiente de la distribución]{.kicker}

<!--en:b0400748-->
Cuando $\epsilon_{\mathcal{D}}(f) = 0$ en un conjunto de prueba pequeño, el radio del intervalo normal con varianza estimada se reduce a $0$. La **desigualdad de Hoeffding** da una cota no asintótica válida para cualquier tamaño $n$ y cualquier error poblacional $\epsilon(f) \in [0, 1]$:

<!--en:18299ba2-->
- **Radio que garantiza un nivel de confianza de al menos $(1 - \delta)$:**
  $$r_{\text{Hoeffding}} = \sqrt{\frac{\log(2/\delta)}{2n}}$$

<!--en:fe60825b-->
- **Costo de una garantía para muestras finitas:** Con un nivel de confianza del $95\%$ ($\delta = 0.05$) y $r \le 0.01$, la cota de Hoeffding requiere $n \ge 18{,}445$ ejemplos ($\approx 2\times$ el tamaño muestral de la aproximación normal, $9{,}604$). Incluso con la varianza máxima de $1/4$ en la aproximación normal, el cuantil normal da un radio menor que la cota exponencial de Hoeffding.

<!--en:0ba3bbef-->
::: {.slide title="Cobertura empírica del intervalo normal y del intervalo de Hoeffding"}

<!--en:85cf3902-->
[Simulación de Monte Carlo con conjuntos de prueba de distintos tamaños]{.kicker}

<!--en:9aa86c3a-->
Se simulan $10{,}000$ conjuntos de prueba independientes para cada tamaño considerado en el intervalo $n \in [100, 10{,}000]$, tanto para $\epsilon = 0.17$ como para $\epsilon = 0.01$. Así se compara la cobertura empírica de los dos intervalos de confianza del $95\%$:

<!--en:40aea809-->
- **Error moderado ($\epsilon = 0.17$, azul):** El intervalo normal con varianza estimada (línea continua) mantiene una cobertura cercana al $95\%$ para todo $n$. El de Hoeffding (línea discontinua) es conservador, con una cobertura superior al $99.9\%$.

<!--en:9af34a50-->
- **Error cercano a cero ($\epsilon = 0.01$, naranja):** Para $n \le 200$, en el $\sim 13\%\text{--}37\%$ de los conjuntos de prueba no se observa ningún error ($\epsilon_{\mathcal{D}} = 0$). Por eso, la cobertura del intervalo normal con varianza estimada llega a caer hasta el $\sim 63\%$.

<!--en:52ec2579-->
- **La garantía de Hoeffding se cumple en todos los casos:** La cobertura se mantiene siempre por encima de la línea de puntos que marca $0.95$.

<!--en:8c575b0b-->
::: {.slide title="La cota de la unión al comparar k clasificadores fijos"}

<!--en:0f8b499a-->
[Sesgo de selección al compartir un conjunto de prueba]{.kicker}

<!--en:1db6ed10-->
Al evaluar $k$ modelos fijos $f_1, \ldots, f_k$ en el *mismo* conjunto de prueba $\mathcal{D}$, la probabilidad de fallo se multiplica como máximo por $k$, según la **cota de la unión** de Boole:

<!--en:f3ceab64-->
Al igualar el lado derecho a $\delta$, se obtiene el radio de confianza simultáneo:

<!--en:5c827fce-->
- **Crecimiento lento según $\sqrt{\log k}$:** Con $n = 10{,}000, \delta = 0.05$, el radio pasa del $1.36\%$ ($k = 1$) al $2.30\%$ ($k = 10^3$) y al $2.96\%$ ($k = 10^6$).

<!--en:22651b46-->
::: {.slide title="Cómo el sesgo de selección infla la mejor puntuación de k clasificadores que predicen al azar"}

<!--en:ad84eaa1-->
[Selección del modelo con más suerte]{.kicker}

<!--en:14cadb7c-->
Aunque los $k$ modelos se fijen antes de examinar $\mathcal{D}$, al comunicar solo $\max_{1 \le j \le k} \text{acc}_{\mathcal{D}}(f_j)$ se selecciona el resultado que más favoreció el azar:

<!--en:00596e8b-->
- **Experimento ($n = 1{,}000$ etiquetas, $k = 10{,}000$ clasificadores que predicen al azar):** Cada clasificador predice mediante lanzamientos independientes de una moneda equilibrada (exactitud poblacional real $= 0.50$).

<!--en:097e731a-->
- **Aumento logarítmico:** La mejor puntuación de prueba entre los primeros $k$ clasificadores que predicen al azar crece siguiendo la curva $0.5 + \sqrt{\frac{\log k}{2n}}$ y alcanza **$\approx 0.56$** con $k = 10{,}000$, sin que ninguno haya aprendido patrón alguno.

<!--en:2cfadfe8-->
::: {.slide title="Por qué la garantía para modelos fijos deja de aplicarse ante el sobreajuste adaptativo"}

<!--en:d3c98ad0-->
[Cuando las puntuaciones de prueba anteriores guían el diseño de nuevos modelos]{.kicker}

<!--en:288dfc5c-->
Cuando se usan los resultados del conjunto de prueba para diseñar el siguiente modelo (*reutilización adaptativa*), el sobreajuste invalida la garantía de orden $\sqrt{\log k}$ obtenida para candidatos fijos:

<!--en:5c87aca6-->
- **Del $50\%$ al $\sim 70\%$ en $1{,}000$ consultas:** El voto mayoritario de los clasificadores que lanzan una moneda y obtuvieron una puntuación $> 0.50$ en el conjunto de prueba alcanza **una exactitud de prueba del $\sim 70\%$**. En datos nuevos, su exactitud sigue en el $50\%$.

<!--en:e683c45c-->
- **Uso de las tres particiones:** Entrenar con `train`, seleccionar el modelo con `val` y evaluar en `test` **una sola vez**.

<!--en:31371f15-->
::: {.slide title="Convergencia uniforme en una clase de hipótesis"}

<!--en:4f546895-->
[Teoría del aprendizaje estadístico]{.kicker}

<!--en:d1b8d511-->
El modelo entrenado $f_{\mathcal{S}} \in \mathcal{F}$ depende del conjunto de entrenamiento $\mathcal{S}$. Por tanto, para dar garantías sobre $\epsilon(f_{\mathcal{S}})$ se debe acotar la mayor diferencia entre el error de entrenamiento y el poblacional para *todas* las funciones $f \in \mathcal{F}$ a la vez (**convergencia uniforme**):

<!--en:2534a8c8-->
- **Clases de hipótesis finitas ($|\mathcal{F}| < \infty$):** Al aplicar la cota de la unión a las $k = |\mathcal{F}|$ hipótesis, se obtiene una desigualdad que, con probabilidad $\ge 1 - \delta$, se cumple para toda $f \in \mathcal{F}$:
  $$\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + \sqrt{\frac{\log(2|\mathcal{F}|/\delta)}{2n}}$$

<!--en:411af2f0-->
::: {.slide title="De clases infinitas de funciones a un número finito de etiquetados"}

<!--en:c0868215-->
[Por qué fallan los modelos que memorizan y por qué generalizan los modelos lineales]{.kicker}

<!--en:f0fc2a88-->
¿Qué ocurre si $|\mathcal{F}| = \infty$, como en la familia de semiespacios lineales con parámetros continuos definida por $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ en $\mathbb{R}^d$?

<!--en:e164f8eb-->
- **Número finito de dicotomías en $n$ puntos:** Para cualesquiera $n$ puntos $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(n)}$, hay como máximo $2^n$ etiquetados binarios con valores $\pm 1$ (Vapnik y Chervonenkis, 1971).

<!--en:769d64d2-->
- **Fragmentación y dimensión VC:** $\mathcal{F}$ **fragmenta** un conjunto de $m$ puntos si puede producir los $2^m$ etiquetados binarios posibles. La **dimensión VC** $v = \mathrm{VC}(\mathcal{F})$ es el mayor $m$ para el que existe un conjunto de ese tamaño que $\mathcal{F}$ puede fragmentar ($v = \infty$ para los modelos que memorizan sin restricciones).

<!--en:9d0a6625-->
::: {.slide title="Fragmentación en el plano: las rectas tienen dimensión VC 3"}

<!--en:0899425e-->
[Intuición geométrica de la dimensión VC]{.kicker}

<!--en:efcd8496-->
Considerar los semiplanos orientados definidos por $f(\mathbf{x}) = \operatorname{sign}(w_1 x_1 + w_2 x_2 + b)$ en $\mathbb{R}^2$:

<!--en:96638d54-->
- **$\mathrm{VC} \ge 3$ (izquierda):** Para cualesquiera $3$ puntos no colineales en $\mathbb{R}^2$, se puede obtener cada uno de los $2^3 = 8$ etiquetados con una recta.

<!--en:96f2fe70-->
- **$\mathrm{VC} < 4$ (centro y derecha):** Las rectas no pueden fragmentar *ningún* conjunto de $4$ puntos en $\mathbb{R}^2$. Si los $4$ puntos forman un cuadrilátero convexo (centro), ninguna recta separa los dos vértices de una diagonal (`+`) de los dos de la otra (`-`). Si un punto está dentro del triángulo que forman los otros tres (derecha), todo semiplano que contiene los tres vértices contiene también el punto interior. Por tanto, $\mathrm{VC} = 3$.

<!--en:3e944268-->
::: {.slide title="Dimensión VC de los clasificadores lineales en d dimensiones"}

<!--en:0e00b297-->
[Capacidad más allá del número de parámetros]{.kicker}

<!--en:8dab4b63-->
En $\mathbb{R}^d$, la dimensión VC de los semiespacios lineales $f(\mathbf{x}) = \operatorname{sign}(\mathbf{w}^\top\mathbf{x} + b)$ es exactamente

<!--en:27298152-->
- **Cota inferior ($v \ge d + 1$):** Al origen $\mathbf{0}$ y a los $d$ vectores de la base canónica $\mathbf{e}_1, \ldots, \mathbf{e}_d$ se les puede asignar cualquier combinación de etiquetas binarias mediante un clasificador lineal.

<!--en:f6458173-->
- **Cota superior ($v \le d + 1$, teorema de Radon):** Cualesquiera $d + 2$ vectores de la forma $[\mathbf{x}_i, 1] \in \mathbb{R}^{d+1}$ son linealmente dependientes. Los puntos correspondientes se pueden dividir en dos subconjuntos cuyas envolventes convexas se intersecan, por lo que ningún hiperplano los separa estrictamente.

<!--en:60dfb2eb-->
- **Dimensión VC $\neq$ número de parámetros:** $f_\omega(x) = \operatorname{sign}(\sin(\omega x))$ tiene $1$ parámetro, pero $v = \infty$.

<!--en:40cd4c21-->
::: {.slide title="Lema de Sauer y cota VC de generalización"}

<!--en:5b4a6d22-->
[Crecimiento polinómico del número de dicotomías]{.kicker}

<!--en:88c0594a-->
¿Por qué una dimensión VC finita $v < \infty$ garantiza la convergencia uniforme?

<!--en:a0bc6be6-->
- **Lema de Sauer-Shelah:** Para $n \ge v$, el número de etiquetados binarios distintos que $\mathcal{F}$ puede inducir en *cualquier* conjunto de $n$ puntos tiene como cota superior $\sum_{i=0}^v \binom{n}{i} \le (en/v)^v = O(n^v)$ en lugar de $2^n$.

<!--en:e05cb2f2-->
- **Cota VC de generalización:** Con probabilidad $\ge 1 - \delta$, se cumple simultáneamente para **toda** función $f \in \mathcal{F}$:
  $$\epsilon(f) \;\le\; \epsilon_{\mathcal{S}}(f) + c\sqrt{\frac{v + \log(1/\delta)}{n}}$$

<!--en:0123cd33-->
::: {.slide title="Alcance y límites de la teoría VC en el aprendizaje profundo"}

<!--en:0d5e7de8-->
[Cotas poco ajustadas independientes de la distribución frente a evaluación con datos reservados]{.kicker}

<!--en:4466992c-->
¿Qué indica la cota VC sobre Fashion-MNIST? ¿Y sobre las redes profundas?

<!--en:0b9cc0d1-->
- **Por qué los modelos lineales no pueden memorizar ($n \gg d$):** Para un semiespacio con $d = 784, v = 785, n = 60{,}000$, el valor $\sqrt{v/n} \approx 0.114$ acota la diferencia entre el error de entrenamiento y el poblacional para *cualquier* distribución, salvo el factor constante $c$. La diferencia observada es aún menor ($\sim 0.01$).

<!--en:f1d76ac9-->
- **Cota sin valor informativo para redes profundas:** Las redes sobreparametrizadas pueden ajustar etiquetas aleatorias en $n$ puntos ($v \ge n, \sqrt{v/n} \ge 1$). Por eso, en aprendizaje profundo las garantías precisas se obtienen **después del entrenamiento** con un conjunto de prueba reservado que se usa por primera vez ($\pm 0.7\%$ para $n = 10{,}000$).

<!--en:9b37182e-->
::: {.slide title="Repaso de conceptos: tamaño de la muestra, cero errores y teoría VC"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:b86a3cbe-->
Tres problemas para repasar la estadística del conjunto de prueba y la teoría VC:

<!--en:f5a9eb3d-->
1. **Reducción del radio de confianza a la mitad:** ¿Cuántos ejemplos de prueba $n$ se necesitan para estimar el error poblacional con un nivel de confianza del $95\%$ y un margen de como máximo $\pm 0.5$ puntos porcentuales ($t = 0.005$) en el peor caso ($\epsilon = 1/2$)? Comparar el tamaño de muestra que indica la aproximación normal con el que exige la desigualdad de Hoeffding.

<!--en:2c94a961-->
2. **La «regla de tres» para cero errores de prueba (ejercicio 2):** Si un clasificador comete **$0$ errores** en un conjunto de prueba de $n = 100$ ejemplos, ¿por qué resulta engañoso el intervalo normal con varianza estimada $0 \pm 0$? ¿Para qué valores del error poblacional $\epsilon$ se cumple $(1 - \epsilon)^n \le e^{-n\epsilon} \le 0.05$?

<!--en:26cba7c6-->
3. **Fronteras de decisión cuadráticas:** ¿Cuál es la dimensión VC de los clasificadores cuadráticos $f(\mathbf{x}) = \operatorname{sign}(w_0 + w_1 x_1 + w_2 x_2 + w_3 x_1^2 + w_4 x_1 x_2 + w_5 x_2^2)$ en el plano $\mathbb{R}^2$?

<!--en:dedf2694-->
**Respuestas:** **(1)** Al reducir el radio a la mitad, de $0.01$ a $0.005$, se multiplica $n$ por $4$. La aproximación normal requiere $(1.96 \times 0.5 / 0.005)^2 = 38{,}416$ ejemplos y la desigualdad de Hoeffding requiere $\log(40)/(2 \times 0.005^2) \approx 73{,}778$. **(2)** Con $0$ errores observados, la varianza estimada es nula. De $e^{-n\epsilon} \le 0.05$ $\iff$ $\epsilon \ge \frac{\log 20}{n} \approx \frac{3}{n}$ se obtiene la **regla de tres para el intervalo $[0,\; 3/n]$**. El intervalo es $[0, 3\%]$ para $n = 100$. Su extremo superior es menor que la cota de Hoeffding de orden $O(1/\sqrt{n})$, que vale $\approx 13.6\%$. **(3)** La transformación a un espacio de características de dimensión $5$ viene dada por $\phi(x_1, x_2) = (x_1, x_2, x_1^2, x_1 x_2, x_2^2)$. En ese espacio, el clasificador define un semiespacio lineal con término de sesgo $w_0$, por lo que $\mathrm{VC} = 5 + 1 = 6$.

<!--en:f546fe7a-->
::: {.slide title="Resumen: garantías de generalización en clasificación"}

<!--en:27de615d-->
[Resumen de la sección]{.kicker}

<!--en:5db3ac71-->
| Régimen / situación | Cota del error / radio (confianza del $95\%$, $\delta = 0.05$) | Ley de escalado y consecuencia práctica |

<!--en:6139ddee-->
| **Un solo modelo fijo (aproximación normal por el teorema del límite central)** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le 1.96\sqrt{\epsilon(1-\epsilon)/n} \le 0.98/\sqrt{n}$ | $\pm 0.7\%$ en Fashion-MNIST ($n = 10\text{k}$). Se requiere $n \ge 9{,}604$ para un margen de $\pm 1\%$ en el peor caso |

<!--en:fdcdeefb-->
| **Un solo modelo fijo (Hoeffding)** | $\big|\epsilon_{\mathcal{D}}(f) - \epsilon(f)\big| \le \sqrt{\log(2/\delta)/(2n)}$ | Garantía no asintótica para cualquier tamaño muestral y cualquier probabilidad de error ($n, \epsilon \in [0, 1]$, respectivamente). Se requiere $n \ge 18{,}445$ para un margen de $\pm 1\%$ ($\approx 2\times$ el tamaño de muestra $n$ que requiere la aproximación normal) |

<!--en:0df281e3-->
| **El mejor de $k$ modelos fijos (cota de la unión)** | $\max_{1\le j\le k}\big|\epsilon_{\mathcal{D}}(f_j) - \epsilon(f_j)\big| \le \sqrt{\log(2k/\delta)/(2n)}$ | El radio crece lentamente como $\sqrt{\log k}$. De $10\text{k}$ clasificadores que predicen al azar con una moneda equilibrada, el mejor alcanza una exactitud de prueba de $\approx 0.56$ |

<!--en:a82b325a-->
| **Reutilización adaptativa del conjunto de prueba** | La cota para candidatos fijos deja de ser aplicable (puede haber sobreajuste en $O(n)$ consultas) | Tras filtrar $1\text{k}$ clasificadores que predicen al azar, el voto mayoritario de los seleccionados alcanza una exactitud de prueba de $\sim 0.70$. Ajustar los hiperparámetros solo en la partición de validación |

<!--en:45886bd1-->
| **Clase de hipótesis finita $\mathcal{F}$** | $\sup_{f\in\mathcal{F}}\big|\epsilon_{\mathcal{S}}(f) - \epsilon(f)\big| \le \sqrt{\log(2|\mathcal{F}|/\delta)/(2n)}$ | Convergencia uniforme para todo $f \in \mathcal{F}$, incluido el modelo entrenado $f_{\mathcal{S}}$ |

<!--en:9308bae3-->
| **Dimensión VC $v = \mathrm{VC}(\mathcal{F})$** | $\epsilon(f) \le \epsilon_{\mathcal{S}}(f) + c\sqrt{(v + \log(1/\delta))/n}$ | $v = d + 1$ para los clasificadores lineales en $\mathbb{R}^d$ y $v = \infty$ para los modelos que memorizan. La cota no aporta información para las redes profundas sobreparametrizadas |
