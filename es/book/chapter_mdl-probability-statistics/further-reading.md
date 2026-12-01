<!--en:7902ddfd-->
# Lecturas adicionales

<!--en:0f8c5028-->
La lista al final de esta sección reúne libros y cursos que acompañan lo que
enseña este capítulo. Primero nos centramos en lo que el capítulo deja fuera.
En el mismo orden que el capítulo, cada breve apartado parte de una limitación
de un método que estudiamos y explica cómo la literatura la supera. Dos de
estas ideas, la predicción conforme y las secuencias de confianza, resultan de
utilidad inmediata en la práctica, pues corrigen los intervalos y las pruebas
de la :numref:`sec_mdl-statistics` en las condiciones imperfectas de los
experimentos reales. Otras, como la dimensión VC, tienen sobre todo interés
teórico, y algunas, como la cuestión de si el ruido del gradiente presenta
realmente colas pesadas, siguen siendo objeto de debate activo. Ninguna parte posterior del
libro depende de esta sección, así que tómela como un mapa para seguir
explorando.

<!--en:4e312377-->
## Modelos de probabilidad

<!--en:f70877d7-->
Comenzamos con tres extensiones del estudio de las distribuciones: una clase
sutil de distribuciones que queda entre las discretas y las continuas, las
leyes límite para promedios con varianza infinita y una peculiaridad clásica de
la función softmax cuando hay opciones parecidas entre sí.

<!--en:3f2eee7e-->
### Distribuciones sin átomos ni densidades

<!--en:e9632933-->
En la :numref:`sec_mdl-random_variables` señalamos que una variable aleatoria
con densidad carece de masas puntuales (átomos), y tratamos toda distribución
como discreta, continua con densidad o una mezcla de ambas. Sorprendentemente,
el recíproco no se cumple: no tener átomos no basta para garantizar una
densidad. Para ver por qué, construyamos un número aleatorio en $[0, 1]$ en
base $3$ usando solo los dígitos $0$ y $2$, de modo que cada dígito se elija de
forma independiente con una moneda equilibrada. Su función de distribución
acumulada es continua en todo punto, por lo que ningún punto individual tiene
probabilidad positiva; sin embargo, toda su masa recae sobre el conjunto de
Cantor, cuya longitud total es cero. Ninguna función de densidad puede tener
integral igual a $1$ sobre un conjunto de longitud cero.

<!--en:b67974c8-->
La *descomposición de Lebesgue* completa esta clasificación: toda distribución
de probabilidad en la recta real es una mezcla de una parte discreta, una parte
con densidad y una parte *continua singular*, como la distribución de Cantor.
Tener densidad equivale precisamente a ser *absolutamente continua* respecto a
la longitud, caso en el cual el teorema de Radon-Nikodym proporciona la
densidad. :citet:`Billingsley.1995` desarrolla la probabilidad sobre esta base
de teoría de la medida, donde la esperanza se convierte en una única integral
respecto a la distribución y las sumas e integrales de este capítulo aparecen
como dos casos particulares.

<!--en:b9156b2b-->
### Colas pesadas y leyes estables

<!--en:995d4630-->
Como señala la :numref:`sec_mdl-random_variables`, el promedio de realizaciones
independientes de una distribución de Cauchy sigue exactamente la misma
distribución de Cauchy, y el ejercicio
:exref:`ex_mdl-random-variables-heavy-tail-averages` muestra que los promedios
de variables con colas de ley de potencias se estabilizan mucho más despacio
que la tasa habitual de $1/\sqrt{n}$. Si no se aproximan a una gaussiana, ¿a
qué convergen? Cuando la cola $P(|X| > x)$ decae como $x^{-\alpha}$ con
$0 < \alpha < 2$, la varianza es infinita, y las sumas debidamente centradas y
escaladas por $n^{1/\alpha}$ en lugar de $\sqrt{n}$ convergen a una ley
*$\alpha$-estable*. La distribución de Cauchy es la ley estable simétrica con
$\alpha = 1$, mientras que la gaussiana se sitúa en la frontera $\alpha = 2$.
:citet:`Gnedenko.Kolmogorov.1954` desarrollan la teoría clásica de estas leyes
límite.

<!--en:4875a291-->
En el aprendizaje profundo, las colas pesadas han atraído atención tanto en el
ruido del gradiente de minilote, que :citet:`Simsekli.Sagun.Gurbuzbalaban.2019`
modelan como $\alpha$-estable, como en los espectros de valores propios de las
matrices de pesos entrenadas :cite:`Martin.Mahoney.2021`. Conviene, sin
embargo, mantener cierta cautela: toda afirmación empírica de este tipo depende
de estimar el índice de cola $\alpha$, y esas estimaciones pueden variar de
forma drástica según cuán lejos se mire en la cola.

<!--en:e9f6ae4a-->
### Modelos de elección y alternativas irrelevantes

<!--en:2709f438-->
En la :numref:`subsec_mdl-softmax-origins` dedujimos la función softmax al
sumar ruido de Gumbel independiente a la puntuación de cada opción. Una
consecuencia de esa independencia es que el cociente de probabilidades entre dos
opciones cualesquiera, $p_i / p_j = e^{z_i - z_j}$, ignora todas las demás
opciones disponibles. Esa propiedad falla en cuanto dos opciones son casi
idénticas. Imaginemos a una persona que se desplaza a diario y elige a partes
iguales entre conducir un automóvil y tomar un autobús rojo. Si la ciudad añade
un autobús azul idéntico, debería seguir conduciendo la mitad de las veces y
repartir la otra mitad entre ambos autobuses. Sin embargo, con la función
softmax las tres opciones reciben probabilidad $\tfrac{1}{3}$.

<!--en:c3d6b8c6-->
Permitir que el ruido de opciones similares esté correlacionado (como en un
modelo logit anidado o en un modelo probit con ruido gaussiano correlacionado)
mantiene la probabilidad del automóvil cerca de $\tfrac{1}{2}$, a costa de
perder probabilidades de elección en forma cerrada. :citet:`McFadden.1974`
dedujo el modelo logit a partir de ruido de Gumbel y señaló esta restricción,
conocida como *independencia de alternativas irrelevantes* de Luce, como su
principal limitación de modelado.

<!--en:89afc9a1-->
## Estimación y pruebas

<!--en:e1cc6019-->
Los intervalos de confianza y las pruebas de hipótesis de la
:numref:`sec_mdl-statistics` se apoyaban en tres comodidades: una aproximación
gaussiana, un modelo conocido para los errores o un tamaño de muestra fijado
antes de observar los datos. Cada uno de los tres temas siguientes muestra qué
ocurre cuando prescindimos de uno de esos apoyos.

<!--en:5d8f1379-->
### Mejores intervalos bootstrap

<!--en:0649f53c-->
El bootstrap simple de percentiles de la :numref:`sec_mdl-statistics` hereda
cualquier sesgo o asimetría en las estimaciones remuestreadas, por lo que en
muestras pequeñas o con estadísticos asimétricos su cobertura real puede quedar
notablemente por debajo del nivel nominal. Dos refinamientos corrigen la mayor
parte de esa brecha. El bootstrap *estudentizado* remuestrea el pivote
autonormalizado $(\hat\theta^* - \hat\theta)/\widehat{\textrm{se}}^*$ en lugar
de $\hat\theta^*$ directamente, mientras que el intervalo *BCa* (corregido por
sesgo y acelerado) desplaza los puntos de corte de los percentiles para tener
en cuenta tanto el sesgo como la forma en que el error estándar varía con
$\theta$. En intervalos unilaterales, ambos refinamientos reducen el error de
cobertura de orden $1/\sqrt{n}$ a orden $1/n$ :cite:`Hall.1992`. Rara vez se
necesitan al informar sobre una exactitud en miles de ejemplos de prueba, pero
resultan útiles de inmediato en conjuntos de evaluación pequeños o en cocientes
de tasas de error. :citet:`DiCiccio.Efron.1996` ofrecen una revisión clara de
estos métodos.

<!--en:21c854e6-->
### Predicción conforme

<!--en:3d46456b-->
Una red neuronal entrenada produce una predicción puntual, pero no ofrece un
intervalo de predicción con cobertura garantizada salvo que estemos dispuestos
a suponer un modelo paramétrico para los errores. La *predicción conforme
dividida* (en inglés, split conformal prediction) evita por completo los
supuestos de modelado. Con $n$ puntos de calibración reservados, puntuamos
cuánto falla el modelo en cada uno, por ejemplo mediante el residuo
$|y - f(\mathbf{x})|$. Para una nueva entrada, devolvemos todas las etiquetas
cuya puntuación sea como máximo la $\lceil(n+1)(1-\alpha)\rceil$-ésima menor
puntuación de calibración.

<!--en:ad73e69b-->
Siempre que los puntos de calibración y de prueba sean intercambiables, el
conjunto de predicción resultante contiene la etiqueta verdadera con
probabilidad al menos $1 - \alpha$, para *cualquier* modelo y *cualquier*
distribución de datos. La demostración utiliza la misma simetría que la prueba
de permutación: bajo intercambiabilidad, la posición ordinal de la puntuación de
prueba entre las $n + 1$ puntuaciones es uniforme. Hay una salvedad importante
en la práctica: la garantía se cumple en promedio sobre las entradas, no de
forma condicional para cada entrada individual. :citet:`Vovk.Gammerman.Shafer.2022`
desarrollan la teoría completa, y :citet:`Angelopoulos.Bates.2023` ofrecen un
tutorial accesible con código tanto para clasificación como para regresión.

<!--en:69bbbe7a-->
### Secuencias de confianza

<!--en:4a8e3d01-->
La prueba $z$ de la :numref:`sec_mdl-statistics` supone que el tamaño de
muestra $n$ se eligió antes de observar ningún resultado. Si, en cambio, se
inspecciona un experimento en curso tras cada lote y se detiene en cuanto
$p < 0.05$, basta con observar durante suficiente tiempo para que una falsa
alarma sea prácticamente segura. El ejercicio
:exref:`ex_mdl-statistics-peeking` construye una prueba de martingala de mezcla
gaussiana que sigue siendo válida sin importar cuántas veces se compruebe. Las
*secuencias de confianza* llevan esa idea a intervalos completos que se cumplen
de forma simultánea para todo tamaño de muestra $n$, con cualquier conjunto de
datos acotados o subgaussianos en lugar de un único modelo paramétrico. El
precio de esta libertad son intervalos más anchos, aunque en las cotas más
ajustadas la anchura adicional crece con notable lentitud, solo como
$\sqrt{\log\log n}$. :citet:`Howard.Ramdas.McAuliffe.ea.2021` construyen estas
secuencias a partir de supermartingalas no negativas, y
:citet:`Johari.Koomen.Pekelis.ea.2017` describen cómo se desplegaron valores $p$
siempre válidos en una plataforma comercial de pruebas A/B.

<!--en:1ba803d4-->
## Cálculo con distribuciones a posteriori

<!--en:c000dade-->
En la :numref:`sec_mdl-bayesian-computation` trabajamos con una sola cadena de
Markov, el algoritmo de Metropolis de paseo aleatorio, sobre una distribución a
posteriori de dos parámetros. Los modelos bayesianos reales tienen miles o
millones de parámetros, lo que exige muestreadores más eficaces y
aproximaciones escalables.

<!--en:33fc1c76-->
### Muestreo de Gibbs y Monte Carlo hamiltoniano

<!--en:4fe7ca5e-->
El algoritmo de Metropolis de paseo aleatorio (:numref:`sec_mdl-bayes-mcmc`)
exige ajustar una escala de propuesta en cada dirección y avanza con lentitud
mediante pequeños pasos difusivos. Cuando una distribución a posteriori tiene
alta dimensión o está fuertemente correlacionada, la cadena desperdicia casi
todo el tiempo oscilando de un lado a otro. El *muestreo de Gibbs* evita
ajustar la propuesta al actualizar una coordenada a la vez a partir de su
distribución condicional exacta, de modo que todo movimiento se acepta; el
inconveniente es que esas distribuciones condicionales deben ser fáciles de
muestrear, y las correlaciones fuertes entre coordenadas siguen
ralentizándolo :cite:`Geman.Geman.1984`.

<!--en:ee0fee8d-->
El *Monte Carlo hamiltoniano* adopta un enfoque más físico: trata
$-\log\tilde{p}$ como una energía potencial, inyecta un momento aleatorio y
usa gradientes para simular la trayectoria resultante durante muchos pasos.
Como la dinámica casi conserva la energía, una sola propuesta puede desplazarse
lejos a través de la distribución a posteriori y aun así aceptarse con alta
probabilidad. :citet:`Neal.2011` ofrece una introducción lúcida al método y a
su ajuste, y :citet:`Hoffman.Gelman.2014` automatizan la longitud de la
trayectoria con el No-U-Turn Sampler, que se convirtió en el motor
predeterminado de Stan.

<!--en:87c7a178-->
### Distribuciones a posteriori de redes neuronales

<!--en:9d5b75e9-->
Cada algoritmo de la :numref:`sec_mdl-bayesian-computation` evalúa en cada paso
el logaritmo completo de la distribución conjunta sobre todo el conjunto de
datos, y la aproximación de Laplace exige almacenar e invertir una hessiana de
$d \times d$. Ninguna de las dos opciones es viable para una red neuronal con
millones de parámetros y millones de ejemplos de entrenamiento. La *dinámica de
Langevin con gradiente estocástico* adapta la actualización de Langevin sin
ajustar del ejercicio :exref:`ex_mdl-bayesian-computation-mala` al emplear
gradientes de minilote y un tamaño de paso decreciente; así prescinde de la
comprobación de aceptación de Metropolis a cambio de un costo por paso idéntico
al del SGD ordinario :cite:`Welling.Teh.2011`. Las aproximaciones de Laplace
escalan de otra manera, al conservar solo la parte más informativa de la
curvatura: un bloque factorizado de Kronecker por capa, o únicamente la
hessiana de la última capa. :citet:`Daxberger.Kristiadi.Immer.ea.2021` muestran
que estas aproximaciones ligeras suelen igualar a métodos bayesianos mucho más
costosos con una fracción mínima del cómputo.

<!--en:2323a87b-->
## Concentración y teoría del aprendizaje

<!--en:ea66818a-->
Los dos primeros temas que siguen generalizan las herramientas de la
:numref:`sec_mdl-concentration-generalization` y de la
:numref:`sec_mdl-generalization-bounds` más allá de los promedios simples y la
complejidad de Rademacher. Los dos últimos retoman el enigma con el que
cerraron las secciones teóricas: cómo demostrar garantías para la solución
concreta que un algoritmo encuentra en realidad, en lugar de hacerlo para la
peor función oculta en su clase de hipótesis.

<!--en:e0b68a2d-->
### Diferencias acotadas y funciones de Lipschitz

<!--en:f1d9fa26-->
El método de Chernoff de la :numref:`sec_mdl-concentration-generalization` se
basa en tener una suma de términos independientes. Muchas cantidades de interés,
como la mayor brecha entre el riesgo verdadero y el riesgo empírico en toda una
clase de modelos, dependen de entradas independientes sin ser sumas simples. La
*desigualdad de McDiarmid* generaliza la cota de Hoeffding a tales funciones:
si se sustituye «cada término cae en un intervalo de longitud $c_i$» por
«cambiar únicamente la entrada $i$ modifica la función como máximo en $c_i$»,
sigue cumpliéndose exactamente la misma cota de cola $e^{-2t^2/\sum_i c_i^2}$,
que se demuestra al reemplazar el producto de funciones generadoras de momentos
por una martingala.

<!--en:616e9323-->
Los vectores gaussianos gozan de una propiedad aún más limpia: para un vector
gaussiano estándar en cualquier dimensión $d$, toda función $L$-Lipschitz $f$
cumple $P(|f - \mathbb{E}f| \ge t) \le 2e^{-t^2/(2L^2)}$. Como la norma
euclidiana es $1$-Lipschitz, sus fluctuaciones en torno al cascarón delgado se
mantienen de orden $1$ por grande que sea $d$.
:citet:`Boucheron.Lugosi.Massart.2013` ofrecen un tratamiento exhaustivo de
ambos resultados y de la maquinaria que los sustenta.

<!--en:9780de59-->
### Dimensión VC y números de recubrimiento

<!--en:30ae3ef8-->
En la :numref:`sec_mdl-generalization-bounds` controlamos clases de hipótesis
infinitas mediante su complejidad de Rademacher. La alternativa clásica cuenta
cuántos etiquetados distintos puede producir una clase sobre un conjunto finito
de puntos. Supongamos que una familia de clasificadores binarios no puede
realizar todos los $2^{d+1}$ etiquetados de ningún conjunto de $d+1$ puntos
(por ejemplo, los semiespacios lineales en $\mathbb{R}^m$ tienen $d = m + 1$).
El lema de Sauer garantiza entonces que la clase produce como máximo $(en/d)^d$
etiquetados sobre cualesquiera $n \ge d$ puntos, y una cota de la unión sobre
esos etiquetados da una brecha de generalización de orden
$\sqrt{d \log n / n}$, el célebre argumento de
:citet:`Vapnik.Chervonenkis.1971`. Para clases de funciones con valores reales,
en cambio, se recubre la clase a cada resolución $\epsilon$ mediante un número
finito de representantes; una técnica llamada *encadenamiento* (en inglés,
chaining) suma a través de las escalas y elimina el factor adicional $\log n$
:cite:`Vershynin.2018`.

<!--en:5a925ffc-->
### Cotas PAC-Bayes

<!--en:f21e276c-->
Todas las cotas de la :numref:`sec_mdl-generalization-bounds` protegen contra
la peor función de una clase de hipótesis fijada antes de ver los datos. Una
cota *PAC-Bayes* cambia de perspectiva: evalúa una distribución a posteriori
$Q$ sobre funciones elegida *después* de observar los datos, medida respecto a
una distribución a priori $P$ fijada de antemano. El término de complejidad de
la clase se sustituye entonces por $D_{\textrm{KL}}(Q\|P)/n$ bajo una raíz
cuadrada :cite:`McAllester.1999`. Incluso si la clase de hipótesis completa es
enorme, una distribución a posteriori que se mantiene cerca de la distribución
a priori solo paga una pequeña penalización por complejidad. A partir de esta
idea, :citet:`Dziugaite.Roy.2017` optimizaron una distribución a posteriori
gaussiana en torno a los pesos hallados por SGD y obtuvieron cotas de
generalización no vacuas en una tarea binaria de MNIST para redes estocásticas
con muchos más parámetros que ejemplos de entrenamiento.

<!--en:ac75992d-->
### Estabilidad algorítmica

<!--en:418d2157-->
El experimento de etiquetas aleatorias (:numref:`subsec_random_labels`) deja
claro que la clase de funciones que una red neuronal *puede* representar es
mucho mayor que el subconjunto que SGD recorre efectivamente con datos reales. La
*estabilidad algorítmica* acota el algoritmo de aprendizaje en lugar de la
clase de hipótesis. Si sustituir un único ejemplo de entrenamiento modifica la
pérdida del modelo aprendido en cualquier punto de prueba como máximo en
$\beta$, entonces la brecha de generalización esperada también es de orden
$\beta$, y la desigualdad de McDiarmid eleva esa esperanza a una cota con alta
probabilidad :cite:`Bousquet.Elisseeff.2002`. Para pérdidas convexas suaves y
de Lipschitz, SGD es estable con un valor de $\beta$ proporcional a la suma de
sus tamaños de paso dividida por $n$, lo que ofrece garantías más ajustadas
cuando el entrenamiento da menos pasos o pasos más pequeños
:cite:`Hardt.Recht.Singer.2016`.

<!--en:c6669a52-->
## Clasificadores a partir de recuentos

<!--en:73a72916-->
Cerramos con dos continuaciones de la :numref:`sec_mdl-naive_bayes`: corregir
probabilidades mal calibradas cuando una sola temperatura no basta, y emplear
un clasificador generativo para aprender a partir de datos sin etiquetar, algo
que un ajuste puramente discriminativo no puede hacer de forma directa.

<!--en:2a6d198f-->
### Calibración más allá de una sola temperatura

<!--en:32a74feb-->
El escalado por temperatura (ejercicio
:exref:`ex_mdl-naive-bayes-temperature-scaling`) funciona cuando las
puntuaciones de un clasificador son exactas salvo una única escala
multiplicativa. Cuando la distorsión es más compleja, convienen aplicaciones
más ricas. El *escalado de Platt* ajusta tanto una pendiente como un término
constante dentro de una curva logística que transforma puntuaciones binarias en
probabilidades :cite:`Platt.1999`, mientras que la regresión isotónica ajusta
cualquier función no decreciente; :citet:`Zadrozny.Elkan.2002` aplicaron la
regresión isotónica para calibrar Bayes ingenuo y otros clasificadores. El
compromiso es conocido: un calibrador más flexible necesita más datos
reservados para evitar el sobreajuste, y en las redes profundas modernas una
sola temperatura suele funcionar igual de bien
:cite:`Guo.Pleiss.Sun.Weinberger.2017`.

<!--en:894a7b15-->
### Bayes ingenuo semisupervisado

<!--en:a0547d40-->
En muchos problemas reales, los ejemplos etiquetados son costosos, mientras que
las entradas sin etiquetar abundan. Como Bayes ingenuo modela cómo cada clase
genera sus características, un ejemplo sin etiquetar encaja de forma natural en
la verosimilitud al tratar su clase faltante como una variable latente. El
algoritmo EM de la :numref:`sec_mdl-latent-em-elbo` alterna entonces entre
calcular las distribuciones a posteriori de clase para los ejemplos sin
etiquetar y actualizar los recuentos de palabras o píxeles con esas
distribuciones a posteriori como etiquetas fraccionarias.
:citet:`Nigam.McCallum.Thrun.ea.2000` demostraron mejoras considerables de
exactitud en la clasificación de textos cuando solo un puñado de documentos
estaba etiquetado, pero también advirtieron que los datos sin etiquetar pueden
perjudicar cuando el modelo generativo se ajusta mal a los datos.

<!--en:35e6f3e0-->
## Recursos generales de probabilidad y estadística

<!--en:f3e47eb0-->
**Libros**

<!--en:ea6b0504-->
- [Introduction to Probability — Blitzstein & Hwang](https://probabilitybook.net/): una introducción amena a las variables aleatorias, la esperanza, el condicionamiento y las distribuciones clásicas de la :numref:`sec_mdl-random_variables` y la :numref:`sec_mdl-distributions`; un PDF gratuito acompaña al curso Stat 110 de Harvard.

<!--en:9d567148-->
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/): el capítulo 6 ofrece un repaso autocontenido de probabilidad y distribuciones, incluida la familia exponencial de la :numref:`sec_mdl-exponential-family`.

<!--en:17001375-->
- [All of Statistics — Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/): un tratamiento conciso y pensado para informáticos de la estimación, las pruebas de hipótesis, los intervalos de confianza y el bootstrap, que abarca la :numref:`sec_mdl-statistics` y la :numref:`sec_mdl-maximum_likelihood`; la página complementaria incluye fe de erratas, código y conjuntos de datos.

<!--en:44e50319-->
- [Computer Age Statistical Inference — Efron & Hastie](https://hastie.su.domains/CASI/): explora el bootstrap, las pruebas a gran escala y la relación entre la inferencia frecuentista y la inferencia bayesiana, como complemento de la :numref:`sec_mdl-statistics`.

<!--en:88cd4628-->
- [Pattern Recognition and Machine Learning — Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/): cubre la familia exponencial, los modelos de mezclas y EM (:numref:`sec_mdl-latent-em-elbo`), así como las aproximaciones de Laplace y variacionales de la :numref:`sec_mdl-bayesian-computation`; Microsoft Research ofrece un PDF gratuito.

<!--en:6e73de1a-->
- [Probabilistic Machine Learning: An Introduction — Murphy](https://probml.github.io/pml-book/book1.html): desarrolla el aprendizaje automático a partir de la probabilidad y la teoría de la decisión, e incluye la estimación MAP (:numref:`sec_mdl-maximum_likelihood`) y los clasificadores generativos (:numref:`sec_mdl-naive_bayes`), con un borrador gratuito y cuadernos ejecutables.

<!--en:e2cdd7ce-->
- [Information Theory, Inference, and Learning Algorithms — MacKay](https://www.inference.org.uk/itila/book.html): entrelaza la inferencia con la teoría de la información; sus capítulos sobre el método de Laplace, los métodos de Monte Carlo y la inferencia variacional acompañan a la :numref:`sec_mdl-bayesian-computation`.

<!--en:f053e7e6-->
- [Bayesian Data Analysis — Gelman et al.](https://sites.stat.columbia.edu/gelman/book/): cubre las distribuciones a priori, las distribuciones a posteriori, el método de Monte Carlo por cadenas de Markov con sus diagnósticos y el flujo de trabajo bayesiano práctico para la :numref:`sec_mdl-bayesian-computation`; la tercera edición está disponible en PDF gratuito.

<!--en:69719ecd-->
- [High-Dimensional Probability — Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html): desarrolla desigualdades de concentración, variables subgaussianas y geometría en alta dimensión, y amplía la :numref:`sec_mdl-concentration-generalization`.

<!--en:62bd0c45-->
- [Understanding Machine Learning: From Theory to Algorithms — Shalev-Shwartz & Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/): deduce la convergencia uniforme, la complejidad de Rademacher y las cotas de margen como en la :numref:`sec_mdl-generalization-bounds`; los autores ofrecen un PDF gratuito.

<!--en:51311a3d-->
**Cursos y clases en video**

<!--en:92bc4104-->
- [Statistics 110: Probability — Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/): ofrece clases en video, listas de problemas y más de 250 ejercicios de práctica con soluciones para la :numref:`sec_mdl-random_variables` y la :numref:`sec_mdl-distributions`.

<!--en:7a737a10-->
- [Stat 110 lecture videos — YouTube](https://stat110.hsites.harvard.edu/youtube): contiene la serie completa de clases sobre probabilidad, distribuciones y condicionamiento.

<!--en:613e8301-->
**Tutoriales y apuntes**

<!--en:ea2da4c6-->
- [Probability Theory Review — Stanford CS229 (Maleki & Do)](https://cs229.stanford.edu/section/cs229-prob.pdf): repasa las variables aleatorias, la esperanza, la varianza, las distribuciones gaussianas y la probabilidad multivariante para el aprendizaje automático, como complemento conciso de la :numref:`sec_mdl-random_variables`.

<!--en:30918443-->
[Discusiones](https://d2l.discourse.group/t/36864)
