<!--en:adf410d9-->
# Entropía, entropía cruzada y divergencia KL

<!--en:f457903e-->
Una curva de pérdida es lo primero que inspeccionamos cuando se entrena un
clasificador, y pronto aprendemos a leer su forma: una curva descendente es una
buena señal, mientras que una plana resulta sospechosa. Los números del eje
vertical son más difíciles de interpretar. Hasta ahora solo podemos explicar uno
de ellos. Un clasificador recién inicializado con diez clases muestra una
pérdida cercana a $2.30$, un valor que usamos en la
:numref:`sec_mlp-implementation` como comprobación básica en una red sin
entrenar. Ese número es $\ln 10$, el costo de nombrar una de diez etiquetas
cuando el modelo todavía considera las diez igual de probables. El otro extremo
de la curva plantea preguntas más profundas. ¿Es buena una pérdida final de
$0.6$? Cuando una curva se estabiliza, ¿la meseta indica un error en el
entrenamiento o una propiedad inevitable de los datos? Y si algunas etiquetas
son incorrectas, ¿hasta dónde puede aspirar a bajar un modelo?

<!--en:28fe09f3-->
La pérdida de entropía cruzada es el promedio de $-\log q(y)$, que mide cuánto
sorprende al modelo la etiqueta $y$ realmente observada. Este promedio se divide
de forma natural en dos partes. La primera es la *entropía*: la sorpresa media
que experimenta quien ya conoce la distribución verdadera de las etiquetas. Como
la entropía queda fijada por los propios datos, ningún modelo puede reducirla.
La segunda parte es la *divergencia de Kullback-Leibler (KL)*: la sorpresa
adicional en la que se incurre al usar un modelo imperfecto en lugar de la
distribución verdadera. Nunca es negativa, y solo se anula cuando el modelo
coincide con la distribución verdadera. Por tanto, el valor de la pérdida solo
puede juzgarse en relación con este mínimo irreducible.

<!--en:0e108da0-->
Ya encontramos dos de estas ideas en el capítulo anterior: la máxima
verosimilitud minimiza una entropía cruzada (:numref:`subsec_mdl-nll-crossentropy`)
y la divergencia KL nunca es negativa
(:numref:`subsec_mdl-max-entropy-derivation`), un resultado conocido como la
desigualdad de Gibbs. Mientras que allí esos hechos sirvieron como herramientas,
aquí constituyen nuestro tema principal. Empezamos con una baraja de cartas y
una fuente de cuatro símbolos, donde la entropía cuenta preguntas de sí o no. A
partir de ahí comparamos pares de distribuciones, volvemos al clasificador para
hallar su pérdida mínima irreducible y, por último, examinamos qué cambia
cuando se suavizan los valores objetivo o cuando los resultados son números
reales continuos.

<!--en:7d145ddb-->
La base del logaritmo es solo una elección de unidad: la base $2$ mide la
información en *bits*, mientras que la base $e$ la mide en *nats*. **Trabajamos
en nats en todo el capítulo**, en correspondencia con el logaritmo natural `log`
empleado en las bibliotecas numéricas y en las pérdidas de entrenamiento que se
registran. Los bits resultan más cómodos al contar preguntas de sí o no, de modo
que señalamos las magnitudes en bits con un subíndice $2$, como en $H_2$ para la
entropía. Un bit equivale a $\ln 2 \approx 0.693$ nats. La
:numref:`tab_mdl-it-notation` recoge los símbolos utilizados a lo largo de este
capítulo.

<!--en:0c3e62aa-->
:Símbolos del capítulo de teoría de la información. La entropía binaria $H_b(p)$ es función de un número, no de una variable aleatoria. La información mutua $I(X;Y)$ y las últimas cinco filas se definen en secciones posteriores.

<!--en:1f8afa60-->
| Símbolo | Significado | Unidad |

<!--en:a4ac8c20-->
| $I(x) = -\log p(x)$ | autoinformación (sorpresa) del resultado $x$ (por convención se comparte la letra con la información mutua $I(X;Y)$) | nats |

<!--en:ee222ec3-->
| $H(X)$, $H(P)$ | entropía de una variable aleatoria discreta o de una distribución; un subíndice $2$, como en $H_2$ y $\textrm{CE}_2$, indica bits | nats |

<!--en:7bbb2df2-->
| $H_b(p)$ | entropía binaria de una moneda con probabilidad de cara $p$ | nats |

<!--en:afd824fa-->
| $h(X)$ | entropía diferencial de una variable aleatoria continua | nats, depende de las unidades de $X$ |

<!--en:288cf38b-->
| $D_{\textrm{KL}}(P \Vert Q)$ | divergencia KL de $P$ a $Q$ | nats |

<!--en:75c1fada-->
| $\textrm{CE}(P, Q)$ | entropía cruzada de $P$ a $Q$ | nats |

<!--en:c0862614-->
| $k$ | número de clases (tamaño del conjunto de resultados) | |

<!--en:b51256c3-->
| $n$ | número de ejemplos o de símbolos en un mensaje; la dimensión en $\mathbb{R}^n$ | |

<!--en:1561cbed-->
| $\mathbf{p}$, $\mathbf{q}$ | vectores de probabilidad sobre $k$ clases (distribución verdadera, modelo) | |

<!--en:51aa484c-->
| $\mathbf{z}$ | logits, con $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ | |

<!--en:841b4dfe-->
| $\epsilon$ | masa de suavizado de etiquetas (en secciones posteriores, una variable de ruido) | |

<!--en:3cc400e1-->
| $\tau$ | temperatura | |

<!--en:6f2a81a8-->
| $\rho$ | tasa de ruido en las etiquetas: la probabilidad de que una etiqueta registrada no sea la clase limpia | |

<!--en:ad75907d-->
| $H(X \mid Y)$, $I(X;Y)$ | entropía condicional, información mutua | nats |

<!--en:f4713f11-->
| $D_f(P \Vert Q)$ | f-divergencia con función de divergencia $f$ | |

<!--en:0b3c9cbe-->
| $T$ | crítico: una función cuyos promedios bajo dos distribuciones acotan una divergencia | |

<!--en:ef4a119e-->
| $g$ | función de prueba de una métrica integral de probabilidad | |

<!--en:80a4a113-->
| $\gamma$ | acoplamiento (plan de transporte) de dos distribuciones | |

<!--en:da40b878-->
| $N$ | número de puntos en cada una de las dos muestras comparadas; número de candidatos en un lote contrastivo | |

<!--en:6d941be0-->
## Información y entropía

<!--en:af667dcc-->
### Autoinformación

<!--en:d09c1777-->
Consideremos cuatro afirmaciones sobre una baraja recién mezclada. «Veo una
carta» no transmite nada, porque el suceso es seguro. «Veo un corazón» reduce el
resultado a uno de cuatro palos equiprobables, «Es el tres de picas» identifica
una de $52$ cartas equiprobables e indicar el orden de toda la baraja determina
una de las $52!$ ordenaciones posibles. Cuanto menos probable es un suceso, más
aprendemos al observarlo. Shannon :cite:`Shannon.1948` cuantificó esta idea
mediante la *autoinformación* de un resultado $x$ que ocurre con probabilidad
$p(x)$,

<!--en:3873a44b-->
Esta magnitud también se denomina *sorpresa* (surprisal) del
resultado, el término usado en la :numref:`subsec_info_theory_basics`: cuanto
menos esperábamos un resultado, más nos sorprende. Cabe destacar que la sorpresa
corresponde a quien asignó la probabilidad, por lo que un modelo que se equivoca
con mucha confianza encuentra profundamente sorprendentes los sucesos ordinarios. Un
suceso seguro no aporta información, y reducir a la mitad la probabilidad de un
resultado añade $\ln 2$ nats (un bit) a su sorpresa. Las tres primeras
afirmaciones sobre las cartas aportan $0$, $\ln 4 \approx 1.39$ y
$\ln 52 \approx 3.95$ nats. En bits, donde un bit es la información obtenida al
lanzar una moneda justa, aportan $0$, $2$ y $5.70$.

<!--en:25909466-->
¿Por qué elegir un logaritmo? Buscamos tres propiedades: que un suceso seguro no
aporte información, que los sucesos menos frecuentes aporten más información y
que la información de dos sucesos independientes se sume. Como las
probabilidades de sucesos independientes se multiplican, el tercer requisito se
escribe $I(p_1 p_2) = I(p_1) + I(p_2)$. Las únicas funciones decrecientes que
satisfacen esta identidad son los múltiplos positivos de $-\log p$
(:citet:`Csiszar.2008`; el ejercicio
:exref:`ex_mdl-information-theory-show-that-self-information` desarrolla la
demostración). Elegir la constante multiplicativa equivale a elegir la unidad.

<!--en:6835bc6a-->
![Autoinformación $I(x) = -\log p(x)$ en nats en función de la probabilidad $p$. Los sucesos seguros ($p = 1$) no aportan información, una moneda justa ($p = \tfrac{1}{2}$) aporta $\ln 2 \approx 0.693$ nats y la curva diverge cuando $p \to 0$.](../img/mdl-it-self-info-curve.svg)

<!--en:68cafe39-->
La :numref:`fig_mdl-self-info-curve` representa esta curva: es decreciente y
convexa, alcanza cero en $p = 1$ y diverge cuando $p \to 0$. La cuarta
afirmación sobre las cartas, el orden de toda la baraja, se sitúa muy lejos en
esta curva, en $\ln 52!$. Podemos calcular su valor mediante la función
log-gamma, $\ln 52! = \ln \Gamma(53)$, sin necesidad de construir el entero de 68
dígitos $52!$.

<!--en:e47ec18e-->
Indicar el orden de una baraja mezclada aporta $156$ nats, aproximadamente tanta
información como $226$ lanzamientos de una moneda justa.

<!--en:87229dba-->
### Entropía

<!--en:64fccc31-->
Solo podemos calcular una sorpresa una vez que llega el resultado. Antes de eso,
podemos preguntarnos cuánto esperamos sorprendernos en promedio. Sea $X$ una
variable aleatoria discreta que toma el valor $x_i$ con probabilidad $p_i$. Su
*entropía* es la autoinformación esperada de su resultado,

<!--en:92d985a1-->
con la convención $0 \log 0 = 0$, justificada por continuidad ($t \log t \to 0$
cuando $t \to 0$): un resultado imposible no aporta nada. Como la entropía
depende solo de la distribución $P$ de $X$, escribimos $H(P)$ y $H(X)$
indistintamente.

<!--en:7890b09e-->
En un conjunto finito, la entropía en bits tiene un significado operativo
concreto: cuenta el número medio de preguntas de sí o no que necesita una buena
estrategia para identificar el resultado. Tomemos la distribución
$P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ sobre cuatro símbolos
$a, b, c, d$. Mantendremos este ejemplo a lo largo de la sección y lo llamaremos
la *fuente diádica*, ya que todas sus probabilidades son potencias de
$\tfrac12$. Una buena estrategia pregunta primero «¿Es $a$?», lo que resuelve el
juego la mitad de las veces. Si no lo es, pregunta «¿Es $b$?» y luego
«¿Es $c$?», donde un «no» deja únicamente a $d$. El número esperado de preguntas
es

<!--en:25406378-->
que coincide con la entropía en bits:
$H_2(P) = \tfrac12 \log_2 2 + \tfrac14 \log_2 4 + 2 \cdot \tfrac18 \log_2 8
= 1.75$ bits, o $1.213$ nats. Cada resultado se identifica en $\log_2(1/p_i)$
preguntas, que es su autoinformación en bits.

<!--en:5f7a2ea5-->
En cambio, quien ignora las probabilidades pregunta «¿Es $a$ o $b$?» y luego
«¿Cuál de los dos?», por lo que siempre necesita $2$ preguntas. Observemos que
una estrategia de preguntas es en realidad un código binario: si escribimos $1$
para el sí y $0$ para el no, la secuencia de respuestas que identifica un
resultado se convierte en su palabra código, aquí $1$, $01$, $001$ y $000$
para $a$, $b$, $c$ y $d$. El recuento medio de preguntas coincidió aquí con la
entropía porque todas las probabilidades eran potencias de $\tfrac12$. En el
lenguaje de los códigos, en la :numref:`sec_mdl-coding-compression` se demuestra
que el recuento nunca queda lejos: para cualquier distribución sobre un conjunto
finito, la mejor estrategia necesita en promedio entre $H_2$ y $H_2 + 1$
preguntas.

<!--en:90789fe9-->
En el código, la función `entropy` enmascara las probabilidades nulas para
implementar $0 \log 0 = 0$. La reutilizaremos a lo largo de la sección,
empezando por la fuente diádica.

<!--en:d2e90601-->
Devuelve los $1.75$ bits que contamos en preguntas.

<!--en:cdf9c16c-->
Como $0 \le p_i \le 1$, cada término $-p_i \log p_i$ es no negativo, por lo que
$H(X) \ge 0$, con igualdad solo para una masa puntual (una variable cuyo
resultado es seguro). Además, la entropía depende únicamente de la lista de
probabilidades, no de los valores numéricos ni de los nombres de los resultados.
Una variable que toma los valores $1$, $100$, $10^6$ y $10^9$ con las
probabilidades diádicas sigue teniendo una entropía de $1.75$ bits.

<!--en:5c4e12c1-->
### Entropía conjunta y condicional

<!--en:6f122b6c-->
En aprendizaje automático, una etiqueta siempre aparece emparejada con una
entrada, y un carácter sigue al texto que lo precede. Por consiguiente,
necesitamos tanto la entropía de dos variables consideradas conjuntamente como
la entropía que queda en una variable una vez conocida la otra. La primera no
requiere nada nuevo: un par $(X, Y)$ con función de masa de probabilidad
conjunta $p(x, y)$ es una sola variable aleatoria cuyos resultados son pares, de
modo que su *entropía conjunta* es $H(X, Y) = -\mathbb{E}[\log p(X, Y)]$. La
*entropía condicional* es la sorpresa media que queda en $Y$ tras observar $X$,

<!--en:3f380818-->
donde $H(Y \mid X = x)$ es la entropía de la distribución condicional
$p(\cdot \mid x)$. Como $\log p(x, y) = \log p(x) + \log p(y \mid x)$, al tomar
esperanzas en ambos lados obtenemos la *regla de la cadena* para la entropía:

<!--en:a0115464-->
En palabras, la entropía de un par es la entropía de la primera variable más la
incertidumbre que queda en la segunda una vez conocida la primera. Aplicada de
forma repetida, la regla de la cadena da
$H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_1, \ldots, X_{i-1})$: la
entropía de una secuencia es la suma de las entropías de sus símbolos, cada uno
condicionado a todos los símbolos precedentes. Un modelo de lenguaje predice
texto en este mismo orden de izquierda a derecha, un símbolo cada vez.

<!--en:68d4519e-->
El juego de las preguntas ilustra directamente esta identidad. Sea $X$ la
respuesta a la primera pregunta, «¿Es $a$?», y sea $Y$ el resultado de la fuente
diádica. Como la respuesta equivale a una moneda justa, $H_2(X) = 1$ bit. Tras
un «sí», no queda nada por preguntar ($0$ bits). Tras un «no», el resultado es
$b$, $c$ o $d$ con probabilidades $(\tfrac12, \tfrac14, \tfrac14)$, cuya
entropía es de $1.5$ bits. Al promediar sobre ambas respuestas se obtiene
$H_2(Y \mid X) = \tfrac12 \cdot 0 + \tfrac12 \cdot 1.5 = 0.75$ bits. Por la
regla de la cadena, $H_2(X, Y) = 1 + 0.75 = 1.75$ bits: la primera respuesta
aporta un bit y las preguntas restantes aportan el resto. Esta suma coincide con
$H_2(Y)$, como debe ser: conocer el resultado $Y$ determina por completo la
respuesta $X$, de modo que $H(X \mid Y) = 0$, y la regla de la cadena en orden
inverso queda como $H(X, Y) = H(Y) + 0$.

<!--en:d4d2990c-->
### Entropía máxima en un conjunto finito

<!--en:f2d1aae7-->
¿Qué valor máximo puede alcanzar la entropía de una variable con $k$ resultados? Empecemos
por el caso más pequeño, un único lanzamiento de moneda. Una variable de
Bernoulli con probabilidad de cara $p$ tiene la *entropía binaria*

<!--en:58797f63-->
que es función del escalar $p$ y no de una variable aleatoria. La
:numref:`fig_mdl-bernoulli-entropy` muestra esta curva. La entropía se anula en
$p \in \{0, 1\}$, donde el resultado es seguro, y alcanza su máximo con una
moneda justa, $H_b(\tfrac12) = \ln 2 \approx 0.693$ nats (un bit). Una moneda
sesgada con $p = 0.1$ tiene $H_b(0.1) \approx 0.325$ nats, porque su resultado es
mucho más fácil de adivinar.

<!--en:fa354ae4-->
![La entropía binaria $H_b(p)$ en nats, simétrica respecto a $p = \tfrac{1}{2}$, donde alcanza su máximo en $\ln 2 \approx 0.693$ nats. En los extremos deterministas $p = 0$ y $p = 1$, el resultado no produce sorpresa y la entropía se anula. La curva es cóncava: cualquier cuerda queda por debajo de ella.](../img/mdl-it-bernoulli-entropy.svg)

<!--en:afd29438-->
La curva es cóncava: la cuerda que une dos cualesquiera de sus puntos queda por
debajo de ella. Alcanza su máximo en la moneda uniforme, y el mismo principio se
cumple para cualquier número finito de resultados. Si $X$ toma como máximo $k$
valores, entonces

<!--en:14279248-->
con igualdad si y solo si $X$ es uniforme sobre los $k$ valores. La distribución
uniforme reparte su masa de probabilidad de la manera más equitativa posible y
hace que el resultado sea lo más difícil posible de adivinar. Para cuatro
resultados, la cota superior es $\log_2 4 = 2$ bits, es decir, $0.25$ bits por
encima de los $1.75$ bits de la fuente diádica. Posponemos brevemente la demostración hasta contar con la
desigualdad de Gibbs; entonces ocupará una sola línea. Como esa desigualdad
compara dos distribuciones, pasamos a continuación a comparar distribuciones.

<!--en:9d469bf5-->
## Divergencia KL y entropía cruzada

<!--en:3e606c39-->
### La divergencia de Kullback-Leibler

<!--en:d5e71d28-->
Supongamos que queremos medir hasta qué punto un modelo $Q$ representa mal una
distribución verdadera $P$. La teoría de la información responde a esto con la
*divergencia de Kullback-Leibler (KL)*, también llamada *entropía relativa*
:cite:`Kullback.Leibler.1951`: la sorpresa adicional promedio que sufre quien
cree en $Q$ cuando los resultados proceden en realidad de $P$. En el juego de
preguntas, la divergencia KL en bits es el número promedio de preguntas
adicionales que necesita una estrategia diseñada para $Q$ sobre resultados
extraídos de $P$, salvo el redondeo a preguntas enteras. Sean $P$ y $Q$ dos
distribuciones con funciones de masa de probabilidad (o densidades) $p$ y $q$.
La divergencia KL de $P$ a $Q$ es

<!--en:7257bc6e-->
La cantidad dentro de la esperanza es
$\log p(x) - \log q(x) = (-\log q(x)) - (-\log p(x))$, es decir, la sorpresa de
quien cree en $Q$ menos la sorpresa de quien cree en $P$. Es positiva cuando $Q$
subestima un resultado ($q(x) < p(x)$) y negativa cuando $Q$ lo sobreestima. La
divergencia KL promedia esta diferencia bajo la distribución verdadera $P$.

<!--en:491eea98-->
Como $P$ aporta tanto las muestras como el numerador, la definición es
asimétrica: en general, $D_{\textrm{KL}}(P\|Q) \neq D_{\textrm{KL}}(Q\|P)$.
Los resultados con $p(x) = 0$ no aportan nada, según la convención
$0 \log(0/q) = 0$. Sin embargo, si algún resultado tiene $p(x) > 0$ mientras que
$q(x) = 0$, entonces $D_{\textrm{KL}}(P\|Q) = +\infty$.

<!--en:0d345e6f-->
Un pequeño ejemplo numérico concreta la definición, y lo mantendremos a lo largo
del resto de la sección. Sea $P = (0.6, 0.3, 0.1)$ la distribución verdadera y
$Q = (0.2, 0.5, 0.3)$ un modelo sobre tres resultados. Entonces

<!--en:d08211c5-->
mientras que en sentido inverso se obtiene $D_{\textrm{KL}}(Q\|P) = 0.365$ nats.
En bits, ambos sentidos valen $0.571$ y $0.527$. No solo difieren, sino que el
primer valor indica que quien formula las preguntas creyendo en $Q$ hace $0.57$
preguntas más por resultado de las necesarias, en promedio sobre largas series
de resultados extraídos de $P$.

<!--en:82b781df-->
A continuación presentamos la divergencia KL discreta en código, que implementa
$0 \log 0 = 0$ mediante el enmascaramiento de las probabilidades nulas de $P$,
tal como hicimos en `entropy`. La evaluamos en nuestro par de ejemplo en ambos
sentidos, así como en un modelo $Q' = (0.5, 0.5, 0)$ que declara imposible el
tercer resultado.

<!--en:443ec452-->
La segunda línea es la que conviene recordar. El modelo $Q'$ asigna probabilidad
cero a un resultado que ocurre una vez de cada diez, y su divergencia KL es
infinita: un modelo que declara imposible un suceso experimenta una sorpresa
infinita cuando ese suceso ocurre.

<!--en:0f9d1ad9-->
### Desigualdad de Gibbs

<!--en:767a295a-->
¿Podría la sorpresa adicional promedio ser alguna vez negativa? Si pudiera, un
modelo equivocado se sorprendería menos en promedio que la propia distribución
verdadera. La desigualdad de Gibbs :cite:`Gibbs.1902` descarta esa posibilidad:
ningún modelo supera a la distribución verdadera en promedio. Como todo lo que
sigue se apoya en este resultado, lo demostramos por completo a partir del
promedio de una función cóncava. Para toda función cóncava $f$ y toda variable
aleatoria $X$ con media finita, la *desigualdad de Jensen* establece que

<!--en:332c8906-->
En palabras, promediar primero y aplicar $f$ después produce el valor mayor.
Cuando $X$ toma dos valores, esto equivale a afirmar que la cuerda queda por
debajo de la curva en la :numref:`fig_mdl-bernoulli-entropy`. Si $f$ es
estrictamente cóncava, la igualdad se cumple solo cuando $X$ es constante con
probabilidad uno (la :numref:`subsec_mdl-jensen` demuestra el caso general).
Necesitamos la desigualdad de Jensen para una sola función, el logaritmo, que es
estrictamente cóncavo: el logaritmo de un promedio es al menos igual al promedio
de los logaritmos.

<!--en:17cce663-->
**Proposición (desigualdad de Gibbs).** *Para cualesquiera distribuciones $P$ y
$Q$ sobre el mismo espacio,*

<!--en:43ed68a2-->
*con igualdad si y solo si $P = Q$.*

<!--en:7c669841-->
**Demostración.** Si $q(x) = 0$ para algún $x$ con $p(x) > 0$, la divergencia es
$+\infty$ y no hay nada que demostrar; supongamos, por tanto, lo contrario.
Reescribimos la divergencia como menos la esperanza de $\log(q(x)/p(x))$ bajo
$x \sim P$ y aplicamos la desigualdad de Jensen al logaritmo:

<!--en:bbce3aab-->
El signo menos inicial invierte el «como máximo» de Jensen en un «al menos». El
resto de la demostración ocurre en la segunda línea. La esperanza recorre el
soporte de $P$, es decir, el conjunto de resultados con $p(x) > 0$. Los factores
$p(x)$ se cancelan y dejan la probabilidad total bajo $Q$ de ese soporte, un
número como máximo igual a $1$, cuyo logaritmo negativo es, por tanto, no
negativo. Para densidades continuas, los mismos pasos son válidos con integrales
en lugar de sumas. Para que se cumpla la igualdad, ambas desigualdades deben ser
exactas. Como el logaritmo es estrictamente cóncavo, la primera es una igualdad
solo cuando $q(x)/p(x)$ es igual a una constante $c$ para $P$-casi todo $x$ (es
decir, fuera de un conjunto de probabilidad cero bajo $P$), y la segunda exige
$Q(\textrm{supp}\,P) = 1$. Al sumar (o integrar) $q = c\,p$ sobre el soporte de
$P$ se obtiene necesariamente $c = 1$, de modo que $q = p$ (de nuevo, fuera de
un conjunto de probabilidad cero en el caso de densidades). $\blacksquare$

<!--en:cd80021e-->
La demostración se apoya en una sola idea. En promedio bajo la distribución
verdadera, el cociente $q/p$ es como máximo $1$, por lo que su logaritmo
promedia a lo sumo $0$, con igualdad solo cuando $q/p$ no varía en absoluto (es
decir, $q = p$). Un modelo no incurre en ninguna sorpresa adicional solo cuando
es correcto.

<!--en:47eed681-->
La desigualdad de Gibbs demuestra de inmediato la cota superior uniforme que
dejamos pendiente. Para cualquier distribución $P$ sobre $k$ resultados y la
distribución uniforme $U$ sobre el mismo conjunto,
$D_{\textrm{KL}}(P\|U) = \sum_i p_i \log(k\,p_i) = \log k - H(P)$, que es no
negativa y se anula solo cuando $P = U$.

<!--en:f0fcdff1-->
También demuestra que condicionar no puede aumentar la entropía en promedio.
Comparemos la distribución conjunta de un par $(X, Y)$ con el producto de sus
marginales. El logaritmo del cociente es
$\log \frac{p(x, y)}{p(x)\,p(y)} = \log p(y \mid x) - \log p(y)$, cuya esperanza
bajo la distribución conjunta es $H(Y) - H(Y \mid X)$. Como esa esperanza es una
divergencia KL,

<!--en:edffd633-->
con igualdad si y solo si $X$ e $Y$ son independientes. En promedio, conocer $X$
nunca aumenta la incertidumbre sobre $Y$. Sin embargo, una observación
*concreta* sí puede hacerlo. Supongamos que $Y$ da cruz con seguridad cuando
$X = 0$, y corresponde a una moneda justa cuando $X = 1$, donde $X = 1$
ocurre una vez de cada cinco. En conjunto, $Y$ da cara con probabilidad $0.1$,
de modo que $H(Y) = H_b(0.1) \approx 0.325$ nats. Observar $X = 1$ eleva la
incertidumbre sobre $Y$ hasta $\ln 2 \approx 0.693$ nats, pero la entropía
condicional promedia ambos resultados de $X$ y da
$H(Y \mid X) = 0.2 \cdot 0.693 \approx 0.139$ nats, menos de la mitad de $H(Y)$.

<!--en:a20658a9-->
### Entropía cruzada

<!--en:f5ee3160-->
Los clasificadores se entrenan con una medida estrechamente relacionada con la
divergencia KL. La *entropía cruzada* de $P$ a $Q$ es la sorpresa promedio de
quien cree en $Q$ sobre resultados extraídos de $P$,

<!--en:cd24a0c6-->
Al sumar y restar $\log p(x)$ dentro de la esperanza, operación válida siempre
que $H(P)$ sea finita, la sorpresa del modelo se descompone en la entropía
propia de la distribución verdadera más el exceso de divergencia:

<!--en:06c9ac1b-->
La entropía cruzada es, por tanto, un mínimo irreducible dado por la entropía
más un exceso no negativo: por la desigualdad de Gibbs,
$\textrm{CE}(P, Q) \ge H(P)$, con igualdad si y solo si $Q = P$. Para nuestro
par de ejemplo,
$\textrm{CE}(P, Q) = -(0.6 \ln 0.2 + 0.3 \ln 0.5 + 0.1 \ln 0.3) = 1.294$ nats
y $H(P) = 0.898$ nats; su diferencia, $0.396$ nats, es la divergencia KL que
calculamos antes. Como $H(P)$ no depende de $Q$, minimizar la entropía cruzada
respecto a $Q$ equivale a minimizar la divergencia KL. La máxima verosimilitud
sobre datos discretos hace precisamente esto: su log-verosimilitud negativa
promedio es la entropía cruzada de la distribución empírica de los datos al
modelo (:numref:`subsec_mdl-nll-crossentropy`).

<!--en:34d1a24b-->
La :numref:`fig_mdl-code-length-bars` ilustra esta descomposición en el juego de
preguntas para la fuente diádica $P$ y el modelo uniforme
$U = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$. Hacer preguntas adaptadas a $P$
requiere $H_2(P) = 1.75$ preguntas en promedio. Hacer dos preguntas fijas bajo
la estrategia uniforme requiere $\textrm{CE}_2(P, U) = 2$ preguntas, por lo que
el desperdicio es $D_{\textrm{KL}}(P\|U) = 0.25$ bits. Como una estrategia de
preguntas es un código binario, estos mismos números son longitudes promedio de
palabra código en bits por símbolo. (Para este par en particular, la divergencia
inversa $D_{\textrm{KL}}(U\|P)$ también resulta ser igual a $0.25$ bits, razón
por la cual usamos antes un par distinto para mostrar que la divergencia KL es
asimétrica).

<!--en:a0762d01-->
![La descomposición de la :eqref:`eq_mdl-ce_decomp` para la fuente diádica $P = (\tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{8}, \tfrac{1}{8})$ y el modelo uniforme $U$, en bits. Hacer preguntas adaptadas a $P$ requiere $H_2(P) = 1.75$ preguntas en promedio, hacer dos preguntas fijas requiere $\textrm{CE}_2(P, U) = 2.0$, y el desperdicio es $D_{\textrm{KL}}(P\|U) = 0.25$ bits.](../img/mdl-it-code-length-bars.svg)

<!--en:d7a5f8ef-->
### Regla de la cadena para la divergencia KL

<!--en:0e352f05-->
La entropía se descompone en un par de variables: la sorpresa de $(X, Y)$ es la
sorpresa de $X$ más la sorpresa restante de $Y$
(:numref:`subsec_mdl-joint-conditional-entropy`). La divergencia KL se
descompone de la misma manera y por la misma razón. Sean $P_{X,Y}$ y $Q_{X,Y}$
dos distribuciones conjuntas, factorizadas como $p(x, y) = p(x)\,p(y \mid x)$ y
$q(x, y) = q(x)\,q(y \mid x)$. El logaritmo del cociente $p(x, y)/q(x, y)$ es
entonces una suma de dos términos, y al tomar esperanzas bajo $P_{X,Y}$ se
obtiene la *regla de la cadena* para la divergencia KL:

<!--en:e75ed93a-->
Un modelo incorrecto del par paga por su error sobre $X$ y luego, en promedio,
por su error sobre $Y$ una vez conocido $X$. Observemos que el promedio se toma
bajo la distribución verdadera $P_X$, no bajo el modelo. La identidad ocupa una
sola línea de álgebra, pero el resto del libro se apoya en tres de sus
consecuencias.

<!--en:d426c390-->
En primer lugar, la divergencia KL es aditiva sobre coordenadas independientes.
Si $X$ e $Y$ son independientes tanto bajo $P$ como bajo $Q$, el término
condicional deja de depender de $x$ y la divergencia del par es la suma de las
dos divergencias. Así, diez realizaciones aleatorias independientes de nuestro
par de ejemplo separan $P$ de $Q$ en $10 \cdot 0.396 = 3.96$ nats, razón por la
cual las muestras largas distinguen dos distribuciones mucho mejor que las
cortas. En segundo lugar, la divergencia entre dos distribuciones conjuntas es
al menos igual a la divergencia entre sus marginales, porque el término
condicional es no negativo por la desigualdad de Gibbs. Descartar una variable
solo puede hacer que dos distribuciones sean más difíciles de distinguir. Los
modelos de variables latentes se basan en esto: la divergencia conjunta sobre
datos y variables latentes es, salvo una constante, el objetivo que pueden
calcular, y supera a la divergencia sobre los datos solos por el término
condicional, que es la brecha de la cota inferior de la evidencia
(:numref:`sec_mdl-latent-em-elbo`). En tercer lugar, al aplicar la regla
repetidamente a una secuencia se obtiene

<!--en:7bf29762-->
de modo que el exceso de pérdida de un modelo autorregresivo sobre una secuencia
completa es la suma de sus excesos de pérdida en cada paso individual. Predecir
bien cada token siguiente equivale, por tanto, a modelar bien la secuencia
completa, y la :numref:`subsec_mdl-perplexity` utiliza esta descomposición para
acotar inferiormente la pérdida de todo modelo de lenguaje.

<!--en:996ce8b6-->
## La pérdida de clasificación

<!--en:fce7da77-->
En un problema de clasificación de $k$ clases, el valor objetivo para un solo
ejemplo es la distribución one-hot que concentra toda su masa en la etiqueta
registrada $y$, mientras que el modelo produce una distribución predicha
$\mathbf{q} = (q_1, \ldots, q_k)$. La entropía cruzada de la :eqref:`eq_mdl-ce_def`
entre ambas se reduce a un único término, $-\log q_y$, que es la sorpresa del
modelo ante la etiqueta observada. Al promediar sobre $n$ ejemplos con etiquetas
$y_i$ y predicciones $\mathbf{q}_i$, obtenemos la *pérdida de entropía cruzada*

<!--en:4f10b806-->
medida en nats. Los frameworks de aprendizaje profundo calculan esta pérdida
directamente a partir de los *logits* $\mathbf{z}$, las puntuaciones sin
normalizar cuya función softmax produce $\mathbf{q}$. Internamente aplican una
función log-softmax numéricamente estable, ya que calcular primero las
probabilidades puede provocar desbordamiento para logits grandes y
subdesbordamiento hasta $\log 0$ para valores muy negativos
(:numref:`subsec_softmax-implementation-revisited`; la
:numref:`subsec_mdl-stable-softmax` deduce la forma estable). En las
subsecciones siguientes analizamos qué revela esta pérdida sobre el ruido en los
datos, la calibración de probabilidades y los valores objetivo suavizados.

<!--en:0b39acbd-->
### La pérdida irreducible

<!--en:ccb51b6b-->
Al comienzo de la sección nos preguntamos hasta dónde puede bajar la pérdida
cuando algunas etiquetas son erróneas. En un conjunto de entrenamiento fijo, la
respuesta no aporta información: una red lo bastante grande como para memorizar
el conjunto de datos puede ajustarse a todas las etiquetas registradas,
incluidas las erróneas, y llevar la pérdida de entrenamiento hacia cero. La
pregunta solo tiene verdadero sentido en ejemplos nuevos que el modelo no ha
visto, donde el valor objetivo one-hot no refleja toda la verdad. En los datos
reales, la etiqueta rara vez es una función determinista de la entrada: una
misma imagen puede recibir etiquetas distintas por ambigüedad genuina o por
errores de anotación. La verdad para una entrada $\mathbf{x}$ es la distribución
condicional de la que se extrae su etiqueta, y la etiqueta registrada es una
sola muestra de ella.

<!--en:b8998ea3-->
Supongamos que la entrada $\mathbf{x}$ y la etiqueta $y \in \{1, \ldots, k\}$
siguen una distribución conjunta, donde $p(\cdot \mid \mathbf{x})$ es la
distribución condicional verdadera de la etiqueta y $q(\cdot \mid \mathbf{x})$
es la predicción de cualquier modelo. A medida que aumenta el número de ejemplos
nuevos, su pérdida media converge a su esperanza sobre $(\mathbf{x}, y)$, a la
que llamamos *pérdida poblacional*. Ningún modelo puede situar esta pérdida
poblacional por debajo de la entropía media de la etiqueta dada la entrada.

<!--en:ab014162-->
**Proposición (la pérdida de clasificación irreducible).** *La pérdida de
entropía cruzada poblacional de cualquier modelo satisface*

<!--en:5c9a8584-->
*con igualdad si y solo si $q(\cdot \mid \mathbf{x}) = p(\cdot \mid
\mathbf{x})$ para casi todo $\mathbf{x}$ (es decir, para todas las entradas
fuera de un conjunto de probabilidad cero).*

<!--en:18283561-->
**Demostración.** Condicionamos en $\mathbf{x}$. La esperanza interior sobre $y$
es la entropía cruzada $\textrm{CE}(p(\cdot \mid \mathbf{x}), q(\cdot \mid
\mathbf{x}))$, por lo que la descomposición de la :eqref:`eq_mdl-ce_decomp` se
aplica punto a punto para cada $\mathbf{x}$ (todas las entropías son finitas y
como máximo $\log k$). Al tomar la esperanza exterior sobre $\mathbf{x}$
obtenemos la identidad. Por la desigualdad de Gibbs, cada término KL es no
negativo, y un promedio de términos no negativos se anula si y solo si casi
todos ellos son cero. $\blacksquare$

<!--en:ea089feb-->
Este mínimo es la entropía condicional de la etiqueta dada la entrada
(:numref:`subsec_mdl-joint-conditional-entropy`). Es una propiedad intrínseca de
los datos: ninguna arquitectura, ningún aumento en los datos de entrenamiento ni
un entrenamiento más prolongado pueden reducirlo. De todos los resultados de
esta sección, este es el que conviene tener presente siempre que se interpreta
una curva de pérdida. Tres casos ilustran sus consecuencias:

<!--en:e39c5dfb-->
* Un modelo que predice la distribución uniforme sufre una entropía cruzada de
  $\ln k$ en cada entrada con independencia de las etiquetas, lo que produce los
  conocidos $2.30$ nats para $k = 10$.

<!--en:1941d01f-->
* Cuando la etiqueta es una función determinista de la entrada, cada
  $H(p(\cdot \mid \mathbf{x}))$ es cero y un modelo perfecto alcanza una pérdida
  de $0$.

<!--en:c3aabe82-->
* Bajo ruido simétrico en las etiquetas, la clase limpia queda determinada por
  la entrada, mientras que la etiqueta registrada coincide con la clase limpia
  con probabilidad $1 - \rho$ y con cada una de las $k - 1$ clases restantes con
  probabilidad $\rho/(k-1)$. En cada entrada, la entropía condicional es
  $H = -(1-\rho)\log(1-\rho) - \rho\log\tfrac{\rho}{k-1} = H_b(\rho) + \rho\log(k-1)$.
  Para $\rho = 0.1$ y $k = 10$, esta pérdida mínima debida al ruido es
  $0.325 + 0.220 = 0.545$ nats. Mientras $1 - \rho > \rho/(k-1)$, predecir la
  clase limpia sigue siendo óptimo, por lo que la máxima exactitud alcanzable es
  $1 - \rho$ (aquí el $90\%$).

<!--en:5e6488a0-->
Antes de ejecutar la celda siguiente, deténgase un momento a estimar la pérdida
de un predictor seguro que asigna probabilidad $0.99$ a la clase limpia en este
escenario con ruido. Acierta nueve de cada diez veces y está casi seguro en cada
ocasión. El código lo compara con el predictor uniforme y con el *predictor de
Bayes*, que declara la distribución condicional verdadera $q = p$.

<!--en:c69a5e60-->
El predictor con exceso de confianza sufre una pérdida de $0.689$, muy por
encima de ese mínimo: cada etiqueta alterada lo toma por sorpresa, y su alta
confianza le cuesta mucho más en la décima parte de etiquetas alteradas de lo
que gana en el resto. Solo el predictor de Bayes alcanza ese mínimo.

<!--en:afb0a593-->
Ahora podemos responder a la pregunta del inicio: ¿es buena una pérdida final de
$0.6$? Con etiquetas limpias, donde el mínimo es cero, $0.6$ aún deja amplio
margen para un modelo mejor. Con estas etiquetas con ruido, en cambio, se sitúa
a menos de $0.06$ nats de ese mínimo y apenas deja margen. Una meseta en ese
mínimo es una propiedad de los datos; solo una meseta por encima de él indica
una limitación del modelo o de su entrenamiento. Conviene recordar que todo esto
se aplica a datos nuevos. En una partición reservada, una pérdida *por debajo*
de ese mínimo no puede provenir de un modelo mejor; el ejercicio
:exref:`ex_mdl-information-theory-label-noise-floor` pregunta qué indica en su
lugar.

<!--en:2439503e-->
Hasta aquí dedujimos la pérdida mínima para una sola penalización ($-\log q_y$),
para etiquetas one-hot sin modificar y para resultados numerables. En el resto
de la sección relajamos cada uno de estos tres supuestos por turno y analizamos
otras penalizaciones, valores objetivo suavizados y resultados continuos en los
números reales.

<!--en:b6613594-->
### Reglas de puntuación propias

<!--en:0113616e-->
La pérdida mínima solo se alcanza con las probabilidades condicionales
verdaderas, que es justo la propiedad deseada si queremos interpretar las
salidas de un clasificador como probabilidades. La teoría de la decisión da un
nombre a esta propiedad. Una *regla de puntuación* (scoring rule)
asigna una penalización $S(\mathbf{q}, y)$ por declarar el vector de
probabilidades $\mathbf{q}$ cuando ocurre la clase $y$. La regla es *propia* si
declarar la verdad resulta óptimo: cuando las etiquetas siguen $\mathbf{p}$, la
penalización esperada $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ se
minimiza al declarar $\mathbf{q} = \mathbf{p}$. Es *estrictamente propia* si
esta declaración veraz es el único minimizador. La pérdida de entropía cruzada
es la *puntuación logarítmica* $S(\mathbf{q}, y) = -\log q_y$, y la desigualdad
de Gibbs demuestra que es estrictamente propia: su penalización esperada es
$\textrm{CE}(\mathbf{p}, \mathbf{q})$, cuyo único minimizador es
$\mathbf{q} = \mathbf{p}$.

<!--en:5459c1ec-->
Por consiguiente, en el óptimo poblacional sobre una clase de modelos lo
bastante rica como para contener la verdad, un clasificador entrenado con
entropía cruzada produce las probabilidades condicionales verdaderas. En
particular, sus predicciones están *calibradas*: entre todas las entradas para
las que el modelo predice probabilidad $0.8$ para una clase dada, esa clase
ocurre en realidad el $80\%$ de las veces. (En la práctica, un conjunto de
entrenamiento finito o una clase de modelos restringida pueden dejar una red
entrenada mal calibrada).

<!--en:6cf3c037-->
La puntuación logarítmica no es la única regla de puntuación estrictamente
propia. La *puntuación de Brier*,
$S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$, también es
estrictamente propia y, a diferencia de la puntuación logarítmica, impone una
penalización acotada a los errores cometidos con alta confianza donde
$-\log q_y$ diverge :cite:`Gneiting.Raftery.2007`. El ejercicio
:exref:`ex_mdl-information-theory-scoring-rule-is-strictly` calcula su exceso de
penalización y analiza una regla en apariencia razonable que resulta impropia.

<!--en:b3b9e624-->
### Suavizado de etiquetas

<!--en:d5d86cc2-->
Hasta ahora, el valor objetivo de entrenamiento ha sido la etiqueta one-hot.
Sustituirla por un valor objetivo más suave cambia tanto lo que la pérdida exige
a los logits como el lugar donde se sitúa su mínimo, y existe una razón práctica
para hacerlo. Los valores objetivo one-hot exigen algo que una capa softmax no
puede producir en realidad: asignar probabilidad $1$ a la clase verdadera
requiere que su logit sea infinitamente mayor que todos los demás. En
consecuencia, la pérdida no tiene un minimizador finito y el descenso de
gradiente sigue separando los logits mientras dure el entrenamiento. El
*suavizado de etiquetas* (label smoothing)
:cite:`Szegedy.Vanhoucke.Ioffe.ea.2016` corrige esto al mezclar el valor
objetivo one-hot $\mathbf{e}_y$ con una fracción $\epsilon$ de la distribución
uniforme sobre las $k$ clases:

<!--en:307f1981-->
Con este valor objetivo, la clase verdadera recibe probabilidad
$1 - \epsilon + \epsilon/k$ y cada una de las demás clases recibe $\epsilon/k$.
El objetivo de entrenamiento es la entropía cruzada habitual
$\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ frente a este valor objetivo
suavizado (la misma pérdida usada en la :numref:`sec_training_recipes`). Se
minimiza en $\mathbf{q} = \mathbf{p}^\epsilon$, lo que una función softmax
alcanza con una brecha finita entre el logit de la clase verdadera y cada logit
competidor:

<!--en:0285be0d-->
Para $k = 10$ clases y $\epsilon = 0.1$, esta brecha óptima entre logits es
$\ln 91 \approx 4.51$, y la pérdida en el óptimo coincide con la entropía del
valor objetivo suavizado, $H(\mathbf{p}^\epsilon) = 0.500$ nats.

<!--en:ccc7fd3d-->
Resulta instructivo observar con qué rapidez derivan los logits sin suavizado.
Consideremos un solo ejemplo cuyos logits parten de cero y se actualizan
mediante descenso de gradiente con tamaño de paso $1$. El gradiente de la
entropía cruzada respecto a los logits es $\mathbf{q} - \mathbf{p}^\epsilon$.
Con un valor objetivo one-hot, todas las clases incorrectas permanecen empatadas
y cada paso amplía la brecha $g$ entre la clase verdadera y el resto en
$(1 - q_y) + q_j = k/(e^g + k - 1)$, que es aproximadamente $k e^{-g}$ cuando
$g$ es grande. Al incrementar $g$ en $k e^{-g}$, se multiplica $e^g$ por
$e^{k e^{-g}} \approx 1 + k e^{-g}$, lo que suma aproximadamente $k$ a $e^g$ en
cada paso. Tras $t$ pasos esperamos, por tanto, $e^g \approx kt$, es decir,
$g \approx \ln(kt)$. La brecha nunca deja de crecer, aunque su crecimiento es
logarítmico: multiplicar por diez el número de pasos solo añade
$\ln 10 \approx 2.30$. Tras $10{,}000$ pasos, esperamos
$g \approx \ln 10^5 \approx 11.51$. La celda siguiente ejecuta este descenso de
gradiente sin suavizado y con él.

<!--en:5b2a77f6-->
Con valores objetivo one-hot, la brecha entre logits alcanza $4.29$, $6.87$,
$9.21$ y $11.51$. La aproximación $\ln(kt)$ predice $4.61$, $6.91$, $9.21$ y
$11.51$: la brecha real comienza algo por debajo de la estimación (donde
$k e^{-g}$ es todavía aproximado) y coincide hasta dos cifras decimales a partir
de $1{,}000$ pasos. Mientras tanto, la pérdida sigue descendiendo poco a poco
sin llegar nunca a cero. En una red neuronal lo bastante grande como para
ajustarse a su conjunto de entrenamiento, esta deriva no acotada se manifiesta
en pesos que no dejan de crecer y probabilidades predichas cercanas a $1$ en
todos los ejemplos de entrenamiento, incluidos los mal etiquetados. Con
$\epsilon = 0.1$, en cambio, la brecha se estabiliza en $4.51$ hacia el paso
$100$ y permanece allí, mientras que la pérdida se detiene en $0.500$.

<!--en:977615e9-->
Ahora el entrenamiento tiene un óptimo finito, aunque un modelo entrenado con
suavizado debe interpretarse con cautela. Incluso cuando predice el valor
objetivo suavizado sin error, su pérdida de entrenamiento alcanza una meseta en
$H(\mathbf{p}^\epsilon)$ en lugar de cero. Además, sus salidas ya no son las
probabilidades condicionales verdaderas: ninguna clase puede recibir una
probabilidad mayor que $1 - \epsilon + \epsilon/k$ (aquí $0.91$). En la
práctica, $\epsilon = 0.1$ es la elección estándar, y la receta de entrenamiento
de la :numref:`sec_training_recipes` la adopta. El ejercicio
:exref:`ex_mdl-information-theory-label-smoothing` explora el efecto del
suavizado de etiquetas sobre los logits de las clases incorrectas.

<!--en:19e6ffa3-->
### Destilación de conocimiento

<!--en:9ca9621d-->
Los valores objetivo suaves también pueden proceder de otro modelo ya entrenado.
La *destilación de conocimiento* (knowledge distillation)
:cite:`Hinton.Vinyals.Dean.2015` entrena una red *estudiante* compacta para
imitar a una red *maestro* más grande[, un enfoque que se aplica a los modelos de
lenguaje en la :numref:`sec_lm_distillation`]{.content-visible when-profile="staging"}. En lugar de entrenarse con una
etiqueta one-hot, el estudiante se entrena con la distribución de probabilidad
completa del maestro sobre las clases. El hecho de que un «2» manuscrito se
parezca mucho más a un «7» que a un «0» es información que una etiqueta one-hot
descarta; esa información reside en los logits del maestro para las clases
incorrectas (el ejercicio :exref:`ex_mdl-information-theory-label-smoothing`
pregunta por qué un maestro entrenado con suavizado de etiquetas transmite menos
información de este tipo).

<!--en:052d96e4-->
Como ocurre con cualquier distribución objetivo fija, la pérdida se minimiza
cuando el estudiante reproduce el propio valor objetivo, por lo que la
descomposición de la :eqref:`eq_mdl-ce_decomp` no añade nada nuevo aquí. Lo que
sí requiere explicación es la escala de la pérdida, que incluye un factor en
apariencia arbitrario.

<!--en:c08a9951-->
Como las salidas softmax de un maestro bien entrenado son casi one-hot, las
probabilidades que asigna a las clases incorrectas suelen ser demasiado pequeñas
para ejercer mucha influencia sobre el estudiante. Por tanto, *suavizamos*
primero ambas distribuciones al dividir los logits por una *temperatura*
$\tau > 0$ antes de aplicar la función softmax:

<!--en:a6a1e311-->
Fijar $\tau > 1$ comprime las brechas entre logits y desplaza masa de
probabilidad hacia las clases incorrectas. La pérdida de destilación es la
divergencia KL entre estas distribuciones suavizadas, multiplicada por $\tau^2$:

<!--en:7577611f-->
Esta pérdida se anula si y solo si el estudiante coincide con el maestro
suavizado. Para ver por qué es necesario el factor $\tau^2$, derivemos el
término KL sin escalar respecto a un logit del estudiante. Solo la parte de
entropía cruzada $-\sum_j p_j^{(\tau)} \log q_j^{(\tau)}$ depende del
estudiante, y la derivada de la función log-softmax a temperatura $\tau$ es la
conocida expresión «softmax menos objetivo» escalada por $1/\tau$:

<!--en:28fdebbc-->
Así, cada logit del estudiante recibe un empuje proporcional a la diferencia
entre las probabilidades suavizadas del estudiante y del maestro para esa clase,
dividida por $\tau$.

<!--en:35d18054-->
A temperaturas altas, esa diferencia de probabilidades también se reduce. Restar
el logit medio $\bar z$ no altera la función softmax, y para $\tau$ grande
podemos desarrollar $e^{(z_j - \bar z)/\tau} \approx 1 + (z_j - \bar z)/\tau$ a
primer orden. Como las desviaciones centradas $z_j - \bar z$ suman cero, el
denominador de la función softmax es aproximadamente $k$, lo que da
$\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \tfrac{1}{k}\big(1 + (z_j - \bar z)/\tau\big)$.
En consecuencia, $q_j^{(\tau)} - p_j^{(\tau)}$ decrece como $1/\tau$, y el
gradiente sin escalar decrece como $1/\tau^2$:

<!--en:b5e7b760-->
Multiplicar la pérdida por $\tau^2$ cancela este decaimiento y mantiene la
magnitud del gradiente aproximadamente constante al variar $\tau$. Esa
estabilidad es esencial en la práctica, porque la pérdida de destilación rara
vez se usa de forma aislada: por lo general se suma, con un peso fijo, a la
pérdida de entropía cruzada estándar sobre las etiquetas categóricas. Sin el
factor $\tau^2$, ajustar $\tau$ cambiaría sin querer el peso relativo de ambas
pérdidas. Con él, la temperatura solo controla qué proporción de las pequeñas
probabilidades del maestro en las clases incorrectas ve el estudiante.

<!--en:de80765b-->
Verifiquemos este escalado numéricamente con logits del maestro $(5, 2, -1)$ y
logits del estudiante $(3, 3, 0)$. Ambos vectores tienen media $2$, por lo que
$\tau^2$ veces el gradiente debe converger a
$\tfrac13\big((1, 1, -2) - (3, 0, -3)\big) = (-0.667, 0.333, 0.333)$, cuya norma
es $0.816$. En la celda siguiente usamos diferenciación automática para calcular
el gradiente del término KL sin escalar en cinco temperaturas y comparamos su
norma antes y después de multiplicar por $\tau^2$.

<!--en:b9baa118-->
Sin el factor $\tau^2$, el gradiente colapsa: su norma cae de $0.64$ en
$\tau = 1$ a $0.0021$ en $\tau = 20$, unas trescientas veces menor, y la última
duplicación de $\tau$ la divide aproximadamente por cuatro, tal como predice
$1/\tau^2$. Con el factor incluido, la norma se mantiene entre $0.64$ y $0.92$.
Supera ligeramente el límite asintótico de $0.816$, alcanza su máximo cerca de
$\tau = 5$ y después desciende despacio a un ritmo de orden $1/\tau$ (en
$\tau = 20$ todavía marca $0.854$). Observemos también que para $\tau = 1$ la
pérdida se reduce a la divergencia KL habitual, y para un maestro one-hot (cuya
entropía es cero) se convierte en la pérdida de entropía cruzada habitual, de
modo que el entrenamiento supervisado estándar es un caso particular.

<!--en:113ca48a-->
## Entropía y divergencia KL para densidades

<!--en:ca753667-->
Hasta ahora todos los resultados han sido discretos y numerables. Un objetivo de
regresión, en cambio, es un número real descrito por una densidad de
probabilidad, de modo que las sumas se convierten en integrales. La divergencia
KL sobrevive intacta a esta transición, pero la entropía no: la entropía
continua puede volverse negativa y depende de las unidades en que se mida la
variable. En consecuencia, la pérdida de log-verosimilitud negativa de un modelo
continuo puede caer por debajo de cero y su mínimo se desplaza cada vez que
cambiamos la escala de los datos. Lo que conserva su significado absoluto es el
exceso por encima de ese mínimo y, con él, la diferencia de pérdida entre dos
modelos cualesquiera evaluados en los mismos datos. (En una primera lectura,
puede omitir estas tres subsecciones y reanudar en el último párrafo de la
sección).

<!--en:b3cc656e-->
### Entropía diferencial

<!--en:e38956d6-->
Para una variable aleatoria continua $X$ con densidad $p$, al sustituir la suma
de la entropía discreta por una integral obtenemos la *entropía diferencial*:

<!--en:88a68453-->
Esta magnitud es la esperanza de la log-densidad negativa, y los valores de una
densidad no son probabilidades: tienen unidades de $1/x$ y pueden superar $1$
con facilidad. Usamos una $h$ minúscula para distinguir la entropía diferencial
de la $H$ discreta, porque ambas se comportan de formas muy distintas.

<!--en:e85bb139-->
El ejemplo más sencillo ya muestra por qué. La densidad uniforme en $[0, a]$
vale $1/a$ en todo el intervalo, de modo que
$h = -\int_0^a \tfrac1a \log \tfrac1a \,dx = \log a$. Cuando $a = \tfrac12$,
obtenemos $-\ln 2 \approx -0.693$ nats, una entropía negativa que ninguna
distribución discreta puede tener jamás. Peor aún, medir exactamente la misma
longitud en centímetros en lugar de metros multiplica $a$ por $100$ y suma
$\ln 100 \approx 4.61$ nats a $h$, aunque la incertidumbre subyacente no haya
cambiado en absoluto.

<!--en:463498b7-->
El mismo tipo de desplazamiento ocurre bajo cualquier cambio de variables suave.
Si $y = g(x)$ es invertible con derivada $g'$, entonces la densidad de $Y$ en
$g(x)$ es $p_X(x)/\lvert g'(x)\rvert$ y, por tanto,

<!--en:16e0f1db-->
Para un vector aleatorio $\mathbf{x} \in \mathbb{R}^n$, tanto la definición como
esta regla de transformación conservan exactamente la misma forma, con una
integral sobre $\mathbb{R}^n$ y el determinante jacobiano
$\lvert\det \partial g/\partial \mathbf{x}\rvert$ en lugar de $\lvert g'\rvert$.
Estirar una variable aumenta su entropía diferencial, mientras que comprimirla
hace descender la entropía sin cota. Como deduciremos en la
:numref:`subsec_mdl-gaussian-max-entropy`, una distribución gaussiana con
desviación estándar $\sigma$ tiene entropía diferencial
$h = \tfrac12 \log(2\pi e \sigma^2)$, que se vuelve negativa en cuanto
$\sigma < (2\pi e)^{-1/2} \approx 0.24$.

<!--en:e477902f-->
Por fortuna, la divergencia KL no comparte esta sensibilidad a las unidades. Si
aplicamos el mismo cambio de variables tanto a la densidad de los datos $p$ como
a la densidad de un modelo $q$, ambas quedan divididas por el mismo factor
jacobiano, que se cancela en el cociente $p/q$. Por tanto, la divergencia KL es
invariante ante reparametrizaciones invertibles. Por ejemplo, para dos
densidades uniformes $p_1$ en $[0, a_1]$ y $p_2$ en $[0, a_2]$ con
$a_1 \le a_2$, tenemos $\int p_1 \log(p_1/p_2)\,dx = \log(a_2/a_1)$: para
$a_1 = \tfrac12$ y $a_2 = 1$, el resultado es $\ln 2 \approx 0.693$ nats tanto
si se mide en metros como en centímetros. La entropía cruzada
$-\mathbb{E}_P[\log q]$ usada para entrenar un modelo continuo se desplaza en la
misma constante que $h$ y, como esa constante no depende del modelo, tanto los
gradientes como el minimizador permanecen inalterados. Siempre que $h(p)$ sea
finita, la descomposición de la :eqref:`eq_mdl-ce_decomp` sigue cumpliéndose con
$h$ en lugar de $H$, de modo que la máxima verosimilitud para densidades
minimiza $D_{\textrm{KL}}(p\|q_{\boldsymbol\theta})$ en la población.

<!--en:0de1c3a5-->
Observemos también que la entropía diferencial no es el mero límite de la
entropía discreta al usar intervalos cada vez más finos. Dividamos la recta real
en celdas de anchura $\Delta$, y sea $X_\Delta$ la variable que registra qué
celda contiene a $X$. Para un punto $x_i$ dentro de la celda $i$, se cumple
$P(X_\Delta = i) \approx p(x_i)\Delta$, y

<!--en:995c2b26-->
siempre que $p$ sea lo bastante regular como para que las sumas de Riemann
converjan a las integrales (por ejemplo, cuando $p$ es continua y tanto $p$ como
$p \log p$ son integrables en el sentido de Riemann). La propia entropía
discreta $H(X_\Delta)$ diverge como $\log(1/\Delta)$, porque una cuadrícula más
fina siempre exige más preguntas de sí o no, y $h(X)$ es el desplazamiento
finito que queda tras restar ese crecimiento. Para la densidad uniforme en
$[0, 1]$ con $\Delta = \tfrac18$, las ocho celdas son equiprobables, de modo que
$H_2(X_\Delta) = 3$ bits y $\log_2 \Delta = -3$, que suman $0 = h$. El ejercicio
:exref:`ex_mdl-information-theory-quantized-entropy` demuestra este límite y lo
comprueba numéricamente en una distribución gaussiana.

<!--en:772dd800-->
### Divergencia KL entre gaussianas

<!--en:29339f9e-->
Cuando un modelo de regresión predice un número real junto con su incertidumbre,
lo más habitual es que devuelva una distribución gaussiana: una media y una
varianza. Comparar un modelo así con los datos, o comparar dos modelos
gaussianos entre sí, requiere la divergencia KL entre dos gaussianas, que tiene
una forma cerrada sencilla. Para $P = \mathcal{N}(\mu_1, \sigma_1^2)$ y
$Q = \mathcal{N}(\mu_2, \sigma_2^2)$,

<!--en:44fe2e47-->
La fórmula combina el logaritmo de la razón de desviaciones estándar con la
varianza y el error cuadrático de la media de $P$, ambos medidos en relación con
la varianza del modelo $\sigma_2^2$. Como garantiza la desigualdad de Gibbs, es
no negativa y solo se anula cuando $\mu_1 = \mu_2$ y $\sigma_1 = \sigma_2$.
También es visiblemente asimétrica, porque $\sigma_1$ y $\sigma_2$ intervienen
de distinta manera. El ejercicio :exref:`ex_mdl-information-theory-gaussian-kl`
deduce esta expresión directamente a partir de la definición.

<!--en:1472a758-->
Empecemos por el caso más sencillo: un desplazamiento unitario de la media con
varianzas iguales, $P = \mathcal{N}(0, 1)$ y $Q = \mathcal{N}(1, 1)$. Aquí la
fórmula se reduce a $(\mu_1 - \mu_2)^2/(2\sigma^2) = \tfrac12$ nat en cualquier
sentido. Hagamos ahora que difieran las varianzas: tomemos
$P = \mathcal{N}(0, 1)$ y $Q = \mathcal{N}(0, 4)$, de modo que $\sigma_2 = 2$.
Al sustituir obtenemos
$D_{\textrm{KL}}(P\|Q) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nats,
mientras que en sentido inverso resulta
$D_{\textrm{KL}}(Q\|P) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nats, más de $2.5$
veces mayor.

<!--en:91cb02d2-->
La :numref:`fig_mdl-kl-integrand` revela de dónde procede cada divergencia. En
ambos sentidos, el integrando cambia de signo en
$|x| = (8 \ln 2/3)^{1/2} \approx 1.36$, donde las dos densidades se cruzan. En
el panel (a), el modelo ancho explica datos estrechos: se sorprende demasiado en
la región central ($|x| < 1.36$, con una contribución de $+0.424$) y algo menos
que la distribución verdadera en las colas (con una contribución de $-0.106$).
En el panel (b), el modelo estrecho debe explicar datos anchos: la región
central aporta $-0.240$, mientras que las colas, donde el modelo estrecho asigna
una probabilidad diminuta a resultados que sí ocurren, aportan nada menos que
$+1.046$.

<!--en:746d7dbb-->
![De dónde procede la divergencia KL entre $\mathcal{N}(0,1)$ y $\mathcal{N}(0,4)$. (a) La distribución estrecha explicada por el modelo ancho: una región central positiva y unas colas ligeramente negativas suman $0.318$ nats. (b) La distribución ancha explicada por el modelo estrecho: las colas, donde el modelo estrecho asigna poca probabilidad, aportan $1.05$ nats frente a una región central de $-0.24$, para un total de $0.807$. El signo cambia en $|x| = 1.36$ en ambos sentidos.](../img/mdl-it-kl-integrand.svg)

<!--en:ae0a3365-->
Un modelo estrecho se sorprende mucho más ante datos anchos que un modelo ancho
ante datos estrechos. En general, la divergencia KL penaliza con dureza a un
modelo siempre que ocurren resultados que casi había descartado, pero resulta
benigna cuando el modelo solo reparte probabilidad extra sobre regiones
donde no aparecen datos. El efecto de esta asimetría al ajustar modelos
generativos en un sentido u otro es el tema de la
:numref:`sec_mdl-fwd-vs-rev-kl`.

<!--en:843e8264-->
La definición también sugiere una forma general de estimar una divergencia KL
cuando no existe una forma cerrada: extraer muestras de $P$ y promediar
$\log p(x) - \log q(x)$. Como más adelante recurriremos a estimaciones basadas
en muestras, conviene comprobar su exactitud en este par de gaussianas. La celda
siguiente implementa tanto la forma cerrada como el estimador de Monte Carlo
junto con su error estándar.

<!--en:757f5f39-->
Para el desplazamiento de la media, podemos predecir de antemano la exactitud
del estimador. El logaritmo del cociente es
$\log p(x) - \log q(x) = \tfrac12 - x$, que tiene varianza $1$ bajo $P$, de modo
que el promedio de $n = 2 \cdot 10^5$ muestras tiene un error estándar de
$1/\sqrt{n} = 0.0022$.

<!--en:30101f12-->
Para el par con varianzas distintas, sin embargo, los dos sentidos no son igual
de fáciles de estimar. Salvo el signo, ambos promedian la misma función,
$\ln 2 - \tfrac38 x^2$, pero uno muestrea de la gaussiana estrecha mientras que
el otro lo hace de la ancha, donde $x^2$ fluctúa cuatro veces más. Estimemos las
tres divergencias y comprobémoslo.

<!--en:b2eb0f54-->
Los errores estándar resultan ser $0.0022$, $0.0012$ y $0.0047$, y cada
estimación cae a unos pocos errores estándar de la forma cerrada. Observemos que
el sentido que muestrea de la gaussiana ancha es cuatro veces más ruidoso que su
inverso, lo que implica que requiere dieciséis veces más muestras para alcanzar
la misma exactitud. El panel (b) de la :numref:`fig_mdl-kl-integrand` explica
por qué: la mayor parte de esta divergencia procede de las colas, donde el
logaritmo del cociente es grande y las muestras son escasas. Encontraremos esta
misma dificultad de muestreo a una escala mucho mayor en la
:numref:`sec_mdl-mi-estimation`.

<!--en:4b8f970a-->
### Entropía máxima y la distribución gaussiana

<!--en:e4c863ce-->
En un conjunto finito, la distribución uniforme maximiza la incertidumbre. ¿Qué
densidad en la recta real desempeña el mismo papel? Sin ninguna restricción,
ninguna: ninguna densidad puede ser uniforme en todo $\mathbb{R}$, y estirar una
densidad eleva su entropía diferencial sin límite. Supongamos, en cambio, que
fijamos los dos momentos que describe un modelo gaussiano: la media $\mu$ y la
varianza $\sigma^2$. Entre todas las densidades con esos dos momentos, la
gaussiana tiene la mayor entropía diferencial. En este sentido preciso, un
modelo de ruido gaussiano es el que hace menos suposiciones: se compromete con
una media y una varianza, y con nada más.

<!--en:bc1a80ec-->
La demostración reproduce nuestro argumento de una línea para la cota uniforme,
con un único giro. En el caso discreto, $-\log u(x) = \log k$ era constante para
todos los resultados, de modo que toda distribución $P$ tenía la misma entropía
cruzada $\log k$ respecto al modelo uniforme. Aquí, sea $\varphi$ la densidad
gaussiana de media $\mu$ y varianza $\sigma^2$. Su sorpresa
$-\log \varphi(x) = \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{(x-\mu)^2}{2\sigma^2}$
ya no es constante, pero es una función cuadrática de $x$, y la esperanza de una
función cuadrática depende de $P$ únicamente a través de los dos momentos que
fijamos. Para toda densidad $P$ con media $\mu$ y varianza $\sigma^2$,

<!--en:5046add7-->
Sorprendentemente, la entropía cruzada respecto a $\varphi$ no depende de qué
densidad $P$ de este tipo haya generado los datos. Tomar $P = \varphi$ reduce la
entropía cruzada a la entropía, de modo que esta constante es la propia entropía
diferencial de la gaussiana, la forma cerrada que citamos antes. Para cualquier
otra densidad $P$ con los mismos momentos, la descomposición de la
:eqref:`eq_mdl-ce_decomp` (con $h$ en lugar de $H$) y la desigualdad de Gibbs
dan

<!--en:13244b51-->
con igualdad si y solo si $P = \mathcal{N}(\mu, \sigma^2)$. (Si
$h(P) = -\infty$, la desigualdad se cumple trivialmente). La brecha de esta
cota, $D_{\textrm{KL}}(P\|\varphi)$, tiene además una interpretación directa: es
el exceso de pérdida en que incurre el mejor modelo gaussiano posible cuando los
datos no son gaussianos (ejercicio
:exref:`ex_mdl-information-theory-gaussian-excess`).

<!--en:fdf340d7-->
La distribución uniforme y la distribución gaussiana son dos casos de un mismo
principio.
Siempre que la sorpresa de una densidad candidata promedie a la misma constante
bajo toda distribución que satisfaga las restricciones, esa candidata maximiza
la entropía entre todas ellas. La :numref:`subsec_mdl-max-entropy-derivation`
establece este resultado con total generalidad para restricciones sobre las
esperanzas de estadísticos arbitrarios, donde las distribuciones maximizadoras
forman una familia exponencial. La distribución geométrica sobre los enteros no
negativos $\{0, 1, 2, \ldots\}$ es un tercer ejemplo: su sorpresa es afín en el
resultado, por lo que maximiza la entropía entre todas las distribuciones sobre
los enteros no negativos con una media dada.

<!--en:e665849e-->
Tomemos distancia y veamos qué queda abierto. Antes, el modelo discreto $Q'$
asignaba probabilidad cero a un resultado que sí ocurría, con lo que su
divergencia KL se volvía infinita; la gaussiana estrecha de la
:numref:`fig_mdl-kl-integrand` estuvo cerca y acumuló la mayor parte de su
divergencia en unas colas que casi había descartado. Un modelo generativo que
transforma unos pocos números aleatorios en una imagen concentra toda su masa de
probabilidad en una superficie delgada dentro del espacio de píxeles. Si los
datos reales no yacen exactamente sobre esa superficie, la divergencia KL es
infinita tanto si la superficie pasa justo al lado de los datos como si queda muy
lejos. La :numref:`sec_mdl-divergences-distances` muestra que toda divergencia
construida a partir de la razón de densidades $p/q$ comparte esta ceguera, y la
:numref:`sec_mdl-test-functions-transport` desarrolla medidas de comparación que
siguen distinguiendo lo cercano de lo lejano. Una segunda cuestión está aún más
a mano. Antes contamos preguntas de sí o no y las leímos como palabras código
binarias, pero solo para una fuente diádica cuyas sorpresas eran números enteros
de bits. La :numref:`sec_mdl-coding-compression` construye códigos para fuentes
arbitrarias y pregunta cuánto puede acercarse un compresor real a la entropía.

<!--en:30ac03ff-->
## Resumen

<!--en:5e2d16a0-->
La pérdida de entropía cruzada mide la sorpresa media de un modelo sobre los
datos. Se descompone en la entropía de los datos, que ningún modelo puede
reducir, más la divergencia KL de los datos al modelo, que por la desigualdad
de Gibbs nunca es negativa y se anula únicamente para la distribución verdadera.
Por tanto, cualquier valor de la pérdida debe juzgarse respecto a su mínimo
irreducible, la entropía condicional de la etiqueta dada la entrada, que en
datos nuevos solo alcanzan las probabilidades condicionales verdaderas. Ese
mínimo es cero cuando la entrada determina de forma única la etiqueta, y vale
$H_b(\rho) + \rho \log(k-1)$ bajo ruido simétrico en las etiquetas con tasa
$\rho$.

<!--en:638f85df-->
En bits, la entropía de una fuente finita equivale al número medio de preguntas
de sí o no necesarias para identificar un resultado (con un margen de a lo sumo
una pregunta) y es como máximo $\log_2 k$ para $k$ resultados. Suavizar los
valores objetivo desplaza el óptimo: el suavizado de etiquetas genera una brecha
óptima finita entre los logits y una pérdida mínima positiva, mientras que la
destilación de conocimiento ajusta el modelo a un maestro suavizado, donde el
factor $\tau^2$ mantiene estable la escala del gradiente al variar la
temperatura. En las densidades continuas, la entropía diferencial puede ser
negativa y cambia con las unidades de medida, mientras que tanto la divergencia
KL como el minimizador de la entropía cruzada permanecen invariantes.

<!--en:2294243a-->
## Ejercicios

<!--en:fe1ed2af-->
1. **Unicidad de la autoinformación.** ● Demuestre que la autoinformación es
   única salvo un factor de escala: si una función estrictamente decreciente
   $I(p)$ en $(0, 1]$ cumple $I(1) = 0$ e $I(p_1 p_2) = I(p_1) + I(p_2)$ para
   cualesquiera $p_1, p_2 \in (0, 1]$, entonces $I(p) = -c \log p$ para alguna
   constante $c > 0$. Trabaje con la función $g(t) = I(e^{-t})$ para
   $t \geq 0$.
   :exlabel:`ex_mdl-information-theory-show-that-self-information`

<!--en:d24c9049-->
1. [code] **La pérdida mínima por ruido en las etiquetas.** Las etiquetas de
   $k$ clases son correctas con probabilidad $1-\rho$ y, en caso contrario,
   uniformes sobre las otras $k-1$ clases, con independencia de la entrada.
    1. Suponga que la etiqueta limpia es una función de la entrada. Demuestre
       que la entropía cruzada poblacional de cualquier clasificador es al menos
       $H_b(\rho) + \rho\log(k-1)$, que la predicción óptima es la propia
       distribución condicional ruidosa y que la exactitud óptima es $1-\rho$
       siempre que $1 - \rho > \rho/(k-1)$.
    1. Evalúe esa pérdida mínima para $k = 10$ y $\rho = 0.05, 0.1, 0.2$.
    1. Un colega comunica una pérdida de validación de $0.40$ nats en un
       conjunto de datos de 10 clases del que se sabe que tiene un $10\%$ de
       este ruido en cada partición. Enumere posibles explicaciones e indique
       cuáles descarta la pérdida mínima debida al ruido y cuáles no.
    1. Entrene la regresión softmax de la :numref:`sec_softmax_scratch` en
       Fashion-MNIST con un $10\%$ de las etiquetas de entrenamiento y de prueba
       cambiadas de esta manera. Compare la pérdida de prueba con $0.545$ y la
       exactitud de prueba con el $90\%$. La brecha es grande. ¿Qué supuesto de
       (a) incumple Fashion-MNIST, qué añade el error propio del modelo lineal
       y cómo podría estimar la pérdida mínima aplicable?
   :exlabel:`ex_mdl-information-theory-label-noise-floor`

<!--en:89192a16-->
1. **Otras reglas de puntuación.** Una regla de puntuación $S(\mathbf{q}, y)$
   es estrictamente propia si la penalización esperada
   $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ alcanza su único mínimo
   en $\mathbf{q} = \mathbf{p}$. Para la puntuación logarítmica, esta propiedad
   es la desigualdad de Gibbs.
    1. Demuestre que la puntuación de Brier esperada, con
       $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$, supera la
       puntuación de Brier esperada de la predicción veraz en
       $\|\mathbf{q} - \mathbf{p}\|^2$, de modo que la puntuación de Brier es
       estrictamente propia :cite:`Gneiting.Raftery.2007`.
    1. La puntuación lineal $S(\mathbf{q}, y) = -q_y$ recompensa la
       probabilidad asignada a la clase observada. ¿Qué predicción minimiza su
       penalización esperada? ¿Es propia la puntuación lineal? ¿Qué devuelve un
       clasificador entrenado con ella para una entrada cuya etiqueta es la
       clase $1$ con probabilidad $0.6$ y la clase $2$ con probabilidad $0.4$?
   :exlabel:`ex_mdl-information-theory-scoring-rule-is-strictly`

<!--en:67265319-->
1. **Suavizado de etiquetas en entradas ambiguas.** ● El suavizado de etiquetas
   entrena con el valor objetivo de la :eqref:`eq_mdl-label-smoothing-target`.
    1. En la distribución de entrenamiento, una entrada $\mathbf{x}$ lleva la
       etiqueta $y$ con probabilidad $p(y \mid \mathbf{x})$. Demuestre que la
       pérdida suavizada esperada para esta entrada se minimiza con
       $\mathbf{q}^*(\cdot \mid \mathbf{x}) = (1 - \epsilon)\,
       p(\cdot \mid \mathbf{x}) + \tfrac{\epsilon}{k}\mathbf{1}$. ¿Cómo se
       puede recuperar $p(\cdot \mid \mathbf{x})$ a partir de $\mathbf{q}^*$?
       ¿Cuál es la mayor probabilidad que el minimizador puede asignar a una
       clase?
    1. Para un ejemplo con logits $\mathbf{z}$ y
       $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$, el gradiente de
       $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ respecto a $z_j$ es
       $q_j - p^\epsilon_j$. Para $\epsilon > 0$, demuestre que todos los
       logits de las clases incorrectas son iguales en todo punto estacionario.
    1. Con valores objetivo one-hot ($\epsilon = 0$), el gradiente respecto al
       logit de una clase incorrecta es $q_j$ y la pérdida no tiene ningún
       punto estacionario. Demuestre que el descenso de gradiente sobre los
       logits de un ejemplo sigue reduciendo la brecha entre dos logits de
       clases incorrectas y explique por qué esta contracción se estanca cuando
       $q_y \to 1$. En una red, los logits de todos los ejemplos se calculan a
       partir de características compartidas. ¿Qué diferencias entre logits de
       clases incorrectas pueden sobrevivir, por tanto, al entrenamiento con
       $\epsilon = 0$? ¿Por qué las elimina el entrenamiento con
       $\epsilon > 0$?
    1. :citet:`Muller.Kornblith.Hinton.2019` observan que los maestros
       entrenados con suavizado de etiquetas producen peores estudiantes con la
       pérdida de destilación de la :eqref:`eq_mdl-distill-loss`. Explique esta
       observación mediante los resultados de (b) y (c).
   :exlabel:`ex_mdl-information-theory-label-smoothing`

<!--en:720a9793-->
1. [code] **Destilación a alta temperatura.** ●
   :citet:`Hinton.Vinyals.Dean.2015` señalan en su sección 2.1 que, a alta
   temperatura, la destilación se reduce a igualar los logits de media cero
   mediante error cuadrático.
    1. Escriba $q_j = p_j(1 + u_j)$, de modo que $\sum_j p_j u_j = 0$, y
       desarrolle
       $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) = -\sum_j p_j \log(1 + u_j)$
       hasta segundo orden para obtener

       $$
       D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) =
       \frac{1}{2}\sum_j \frac{(q_j - p_j)^2}{p_j}
       + O\big(\|\mathbf{q} - \mathbf{p}\|^3\big).
       $$

       Combine este desarrollo con la aproximación para $\tau$ grande de
       $\mathrm{softmax}(\mathbf{z}/\tau)$ de la
       :numref:`subsec_mdl-distillation` para demostrar que, cuando
       $\tau \to \infty$,

       $$
       \tau^2 D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big)
       \to \frac{1}{2k} \sum_{j=1}^k
       \Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
       - \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big)^2.
       $$

    1. Evalúe $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$
       para $\tau = 1, 2, 5, 10, 100$ con los logits `z_tea` $= (5, 2, -1)$ y
       `z_stu` $= (3, 3, 0)$ de la :numref:`subsec_mdl-distillation`, y
       compárelo con el límite.
    1. A temperatura baja, ¿qué logits del maestro casi no influyen en la
       pérdida? :citet:`Hinton.Vinyals.Dean.2015` sostienen que esto puede ser
       una ventaja y también un inconveniente. Dé un argumento a favor de cada
       postura, a partir de lo que el propio entrenamiento con entropía cruzada
       del maestro hace con esos logits.
   :exlabel:`ex_mdl-information-theory-distillation-high-temperature`

<!--en:bd46fede-->
1. [code] **Entropía cuantizada frente a entropía diferencial.** Sea $X$ una
   variable aleatoria con densidad $p$, y sea $X_\Delta$ la variable que indica
   qué celda $[i\Delta, (i+1)\Delta)$ contiene a $X$.
    1. Demuestre que $H(X_\Delta) + \log \Delta \to h(X)$ cuando
       $\Delta \to 0$ si $p$ es continua y tanto $p$ como $p \log p$ son
       integrables según Riemann. Escriba $P(X_\Delta = i) = p(x_i)\Delta$ para
       algún $x_i$ de la celda, por el teorema del valor medio para integrales.
    1. Compruebe el límite a mano para la densidad uniforme en $[0, 1]$ con
       $\Delta = \tfrac18$. ¿Qué ocurre con una anchura de celda que no divide
       a $1$, como $\Delta = 0.3$?
    1. Calcule $H(X_\Delta) + \log \Delta$ numéricamente para
       $X \sim \mathcal{N}(0, 1)$ con $\Delta = 0.5, 0.1, 0.01$, mediante la
       función de distribución gaussiana para las probabilidades de las celdas,
       y compárelo con $h = \tfrac12\log(2\pi e) \approx 1.4189$ nats. (Con
       $\Delta = 0.5$ debería obtener $1.4292$).
    1. ¿Por qué diverge el propio término $H(X_\Delta)$ cuando $\Delta \to 0$?
       Un objetivo de regresión se discretiza en celdas de anchura $\Delta$ y
       se predice con un clasificador softmax. ¿A qué magnitud se aproxima su
       pérdida en el mejor de los casos, y qué debe sumársele antes de poder
       compararla con la log-densidad negativa de un modelo continuo?
   :exlabel:`ex_mdl-information-theory-quantized-entropy`

<!--en:9851aa0d-->
1. **Divergencia KL gaussiana.** Sea $P = \mathcal{N}(\mu_1, \sigma_1^2)$.
    1. Deduzca la forma cerrada de la :eqref:`eq_mdl-gaussian_kl` al
       desarrollar $\mathbb{E}_{x\sim P}[\log p(x) - \log q(x)]$ y usar
       $\mathbb{E}_{x \sim P}[x] = \mu_1$ y
       $\mathbb{E}_{x\sim P}[(x-\mu_1)^2] = \sigma_1^2$.
    1. Sea $Q$ una distribución con media $\mu_1 + \delta$ y desviación
       estándar $\sigma_1 e^{\eta}$. Desarrolle tanto $D_{\textrm{KL}}(P\|Q)$
       como $D_{\textrm{KL}}(Q\|P)$ hasta segundo orden en $\delta$ y $\eta$.
       ¿En qué orden difieren por primera vez ambas direcciones?
    1. Evalúe la aproximación de segundo orden para $P = \mathcal{N}(0, 1)$ y
       $Q = \mathcal{N}(0, 4)$, y compárela con los valores exactos $0.318$ y
       $0.807$ nats de las dos direcciones.
   :exlabel:`ex_mdl-information-theory-gaussian-kl`

<!--en:ad8edede-->
1. **El exceso de pérdida de un modelo gaussiano.** Un modelo de regresión
   devuelve una distribución gaussiana $\mathcal{N}(m, s^2)$ para un valor
   objetivo cuya densidad $P$ tiene media $\mu$, varianza $\sigma^2$ y entropía
   diferencial finita.
    1. Demuestre que $\textrm{CE}(P, \mathcal{N}(m, s^2))$ alcanza su mínimo en
       $m = \mu$ y $s^2 = \sigma^2$, y que este mejor modelo gaussiano supera
       el mínimo $h(P)$ en $D_{\textrm{KL}}(P\|\varphi) = h(\varphi) - h(P)$,
       donde $\varphi$ es la densidad de $\mathcal{N}(\mu, \sigma^2)$.
    1. Evalúe este exceso para la densidad uniforme en $[0, a]$, que tiene
       varianza $a^2/12$, y para la densidad de Laplace
       $\tfrac{1}{2b} e^{-|x|/b}$, que tiene varianza $2b^2$ y entropía
       diferencial $1 + \log(2b)$. (Debería obtener aproximadamente $0.176$ y
       $0.072$ nats).
    1. Ninguna de las dos respuestas depende de la escala $a$ o $b$. Explique
       por qué sin hacer cálculos, a partir de lo que señala la
       :numref:`subsec_mdl-differential-entropy` sobre el cambio de unidades.
    1. La distribución gaussiana tiene la mayor entropía para una varianza
       dada, así que ninguna densidad tiene un mínimo más alto. ¿Existe también
       un exceso máximo? Considere densidades que se concentran cerca de los
       dos puntos $\mu \pm \sigma$. ¿Qué indica su respuesta sobre un modelo
       gaussiano aplicado a un valor objetivo con dos modas bien separadas?
   :exlabel:`ex_mdl-information-theory-gaussian-excess`

<!--en:0846e3a3-->
[Discusiones](https://d2l.discourse.group/t/1104)

<!--en:231af68f-->
Entropía, entropía cruzada y divergencia KL<br>**autoinformación · entropía de Shannon · desigualdad de Gibbs · pérdida irreducible · suavizado de etiquetas · destilación**

<!--en:2747c0b4-->
::: {.slide title="¿Qué significan en realidad los números de una curva de pérdida?"}

<!--en:d0ab186a-->
[Motivación y pregunta central]{.kicker}

<!--en:bf6b1c51-->
- **Nivel de referencia sin entrenar para 10 clases ($\ln 10 \approx 2.30$ nats):** Adivinar de forma uniforme ($q_j = 1/10$) produce $2.30$ nats de sorpresa por ejemplo.

<!--en:31b00edb-->
- **Mínimos con etiquetas limpias frente a ruidosas ($0$ frente a $0.545$ nats):** Las etiquetas deterministas limpias tienen mínimo $0$, mientras que un $10\%$ de ruido simétrico en las etiquetas crea una pérdida mínima irreducible $H(Y \mid X) = 0.545$ nats.

<!--en:b1547b3b-->
- **Diagnóstico de mesetas:** Una meseta en $0.60$ nats es mala con etiquetas limpias, pero queda a $0.055$ nats del óptimo de Bayes con un $10\%$ de ruido en las etiquetas.

<!--en:214ee31a-->
::: {.slide title="La autoinformación cuantifica la sorpresa de un suceso"}

<!--en:ea40a500-->
[Autoinformación]{.kicker}

<!--en:153b9b66-->
¿Cuánta información se obtiene al observar un resultado $x$ de probabilidad $p(x)$?

<!--en:352711ee-->
- **Tres requisitos de Shannon:**
  1. Un suceso seguro ($p = 1$) produce sorpresa nula: $I(1) = 0$.
  2. Los sucesos menos frecuentes producen estrictamente más sorpresa: $I(p)$ decrece con $p$.
  3. Los sucesos independientes tienen sorpresa aditiva: $I(p_1 p_2) = I(p_1) + I(p_2)$.

<!--en:7b8c6f2f-->
- **Solución matemática única:** Salvo una elección de escala (la base del logaritmo), la única función que cumple estos axiomas es la **autoinformación** (o *sorpresa*):
  $$I(x) = -\log p(x)$$

<!--en:c4e40c65-->
- **Unidades:** La base $e$ mide la información en **nats**; la base $2$ la mide en **bits** ($1\text{ bit} = \ln 2 \approx 0.693\text{ nats}$).

<!--en:4982250d-->
::: {.slide title="Cálculo de la sorpresa en distintas escalas: 52! cartas"}

<!--en:76cb8e63-->
[Autoinformación en la práctica]{.kicker}

<!--en:8af76847-->
La sorpresa escala logarítmicamente desde lanzamientos de moneda hasta enormes espacios combinatorios sin desbordamiento numérico:

<!--en:78135b6e-->
| Observación de una baraja mezclada | Probabilidad $p(x)$ | Sorpresa en nats ($-\ln p$) | Sorpresa en bits ($-\log_2 p$) |

<!--en:ea9e5a05-->
| «Veo una carta» (suceso seguro) | $1$ | $0.00$ | $0.00$ |

<!--en:1bf22cbf-->
| «Veo un corazón» (1 de 4 palos) | $1/4$ | $\ln 4 \approx 1.39$ | $2.00$ |

<!--en:6a4cd7d0-->
| «Es el tres de picas» (1 de 52) | $1/52$ | $\ln 52 \approx 3.95$ | $5.70$ |

<!--en:26a23c69-->
| Orden completo de toda la baraja de 52 cartas | $1/52!$ | $\ln \Gamma(53) \approx 156.36$ | $225.58$ |

<!--en:b46e4dba-->
::: {.slide title="La entropía de Shannon es la autoinformación esperada"}

<!--en:423e0ace-->
[Entropía discreta]{.kicker}

<!--en:6b02d1b8-->
Para una variable aleatoria discreta $X \sim P$ con probabilidades $p_i$, la **entropía de Shannon** es la sorpresa esperada:

<!--en:269bc5a8-->
- **Regla de probabilidad nula ($0\log 0 = 0$):** Los sucesos imposibles aportan sorpresa esperada nula.

<!--en:15ad163d-->
- **Intervalo e invariancia:** $0 \le H(P) \le \log k$ ($0$ si y solo si es determinista, $\log k$ si y solo si es uniforme); depende solo de $\mathbf{p}$ y nunca de los valores de los resultados.

<!--en:c92fdd5a-->
::: {.slide title="Significado operativo: preguntas óptimas de sí o no"}

<!--en:b6e6576d-->
[Entropía y códigos binarios]{.kicker}

<!--en:3ba89a05-->
En un conjunto finito, $H_2(P)$ en bits cuenta el número medio de preguntas de sí o no que necesita una estrategia óptima para identificar un resultado:

<!--en:1c681f23-->
- **La fuente diádica:** Tomar $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$ sobre cuatro símbolos $\{a, b, c, d\}$, cuyas sorpresas son $(1, 2, 3, 3)$ bits.

<!--en:7f743b89-->
- **Estrategia de preguntas adaptativa:** Preguntar primero *«¿Es $a$?»* (lo que resuelve el juego el $50\%$ de las veces en $1$ pregunta), luego *«¿Es $b$?»* y después *«¿Es $c$?»* (con las palabras código `1`, `01`, `001`, `000`):
  $$\mathbb{E}[\text{questions}] = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3 = 1.75\text{ bits} = H_2(P)$$

<!--en:fbbbc818-->
::: {.slide title="Entropía conjunta, entropía condicional y regla de la cadena"}

<!--en:a3dae932-->
[Pares y secuencias]{.kicker}

<!--en:e267c4e6-->
Como $\log p(x, y) = \log p(x) + \log p(y \mid x)$, al tomar esperanzas la incertidumbre conjunta se descompone de forma aditiva:

<!--en:17e36b1d-->
- **Regla de la cadena para secuencias autorregresivas:** $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$.

<!--en:89cf9a72-->
- **Comprobación diádica:** Preguntar *«¿Es $a$?»* consume $H_2(X) = 1.00$ bit y deja $H_2(Y \mid X) = \tfrac12(0) + \tfrac12(1.5) = 0.75$ bits, para un total de $1.75$ bits.

<!--en:3184a07a-->
::: {.slide title="Entropía binaria y cota superior uniforme"}

<!--en:f9b6fa37-->
[Entropía discreta máxima]{.kicker}

<!--en:d9f7276e-->
¿Cuál es la máxima incertidumbre posible de una variable aleatoria discreta con $k$ resultados?

<!--en:b446d1c2-->
- **Función de entropía binaria:** Para una moneda de Bernoulli con probabilidad de cara $p \in [0, 1]$:
  $$H_b(p) = -p \log p - (1-p)\log(1-p)$$

<!--en:a7152e61-->
- **Concavidad estricta y máximo:** $H_b(p)$ se anula en los extremos deterministas $p \in \{0, 1\}$ y alcanza un único máximo en la moneda justa $p = \tfrac12$, donde $H_b(\tfrac12) = \ln 2 \approx 0.693$ nats ($1$ bit).

<!--en:08faf7e5-->
- **Cota general para $k$ resultados:** Cualquier distribución $P$ sobre $k$ resultados satisface $H(P) \le \log k$, con igualdad si y solo si $P$ es uniforme ($p_i = 1/k$).

<!--en:36d8d4ed-->
::: {.slide title="La divergencia KL mide la sorpresa adicional media"}

<!--en:09699190-->
[Divergencia de Kullback-Leibler]{.kicker}

<!--en:1f496139-->
Si los datos provienen de la distribución verdadera $P$, pero las probabilidades se evalúan con un modelo $Q$, la **divergencia KL** (o *entropía relativa*) promedia la sorpresa adicional bajo $P$:

<!--en:26c4dd28-->
- **Significado operativo en bits:** $D_{\textrm{KL}}^{(2)}(P \| Q)$ es el número esperado de preguntas de sí o no *adicionales* por símbolo al diseñar una estrategia de preguntas para $Q$ cuando los resultados siguen en realidad $P$.

<!--en:ec1ea8fa-->
- **Cálculo explícito con el par de ejemplo:** Para $P = (0.6, 0.3, 0.1)$ y $Q = (0.2, 0.5, 0.3)$:
  $$D_{\textrm{KL}}(P \| Q) = 0.6 \ln\frac{0.6}{0.2} + 0.3 \ln\frac{0.3}{0.5} + 0.1 \ln\frac{0.1}{0.3} = 0.659 - 0.153 - 0.110 = 0.396\text{ nats}$$

<!--en:132a9c8a-->
- **Asimetría inherente:** Invertir los papeles de la distribución verdadera y el modelo da $D_{\textrm{KL}}(Q \| P) = 0.365\text{ nats} \neq D_{\textrm{KL}}(P \| Q)$.

<!--en:309abea8-->
::: {.slide title="Asimetría de la KL y penalización por probabilidad cero"}

<!--en:2889fd05-->
[Divergencia KL en código]{.kicker}

<!--en:d3ce88e9-->
Si $q'(x) = 0$ donde $p(x) > 0$, la sorpresa $-\log q'(x)$ es infinita y $D_{\textrm{KL}}(P \| Q') = +\infty$:

<!--en:b27a8d8d-->
**Por qué softmax nunca devuelve cero:** Como $e^{z_j} > 0$ para todo logit finito $z_j$, un clasificador softmax garantiza $q_j > 0$ en todo punto y evita una pérdida KL infinita.

<!--en:6ccb87ee-->
::: {.slide title="Desigualdad de Gibbs: ningún modelo supera a la verdad"}

<!--en:2a08e6cc-->
[Teorema fundamental]{.kicker}

<!--en:47c40450-->
Para cualesquiera distribuciones $P$ y $Q$, la **desigualdad de Gibbs** establece $D_{\textrm{KL}}(P \| Q) \ge 0$, con igualdad si y solo si $P = Q$:

<!--en:7c4015cb-->
- **Paso de Jensen:** La concavidad estricta de $\log$ acota $-\mathbb{E}_P[\log(q/p)] \ge -\log\mathbb{E}_P[q/p] = -\log Q(\textrm{supp}\,P) \ge 0$.

<!--en:96b1bc61-->
- **Condición de igualdad:** La concavidad estricta obliga a que $q(x)/p(x) = 1$ en todo $\textrm{supp}\,P$, de modo que $P = Q$.

<!--en:e950ac5b-->
::: {.slide title="Dos corolarios inmediatos de la desigualdad de Gibbs"}

<!--en:db351716-->
[Cota uniforme y condicionamiento]{.kicker}

<!--en:cf547a8c-->
La desigualdad de Gibbs demuestra dos propiedades fundamentales de la entropía en una sola línea cada una:

<!--en:3c783b04-->
- **1. La distribución uniforme maximiza la entropía discreta ($H(P) \le \log k$):**
  Comparar cualquier distribución $P$ sobre $k$ resultados con la distribución uniforme $U = (1/k, \ldots, 1/k)$:
  $$0 \le D_{\textrm{KL}}(P \| U) = \sum_{i=1}^k p_i \log\frac{p_i}{1/k} = \log k - H(P) \implies H(P) \le \log k$$

<!--en:8bb3fb03-->
- **2. Condicionar nunca aumenta la entropía en promedio ($H(Y \mid X) \le H(Y)$):**
  Comparar la distribución conjunta $p_{X,Y}$ con el producto independiente de las marginales $p_X p_Y$:
  $$H(Y) - H(Y \mid X) = \mathbb{E}_{p_{X,Y}}\!\left[\log\frac{p(x, y)}{p(x)p(y)}\right] = D_{\textrm{KL}}(p_{X,Y} \,\|\, p_X p_Y) \ge 0$$
  *(Nota: Una sola realización $X = x$ puede tener $H(Y \mid X = x) > H(Y)$, como cuando un indicador poco frecuente $X=1$ revela que una moneda por lo demás determinista es justa).*

<!--en:4387eed4-->
::: {.slide title="La entropía cruzada se descompone en entropía más KL"}

<!--en:0b7af27d-->
[Descomposición de la pérdida]{.kicker}

<!--en:76c7f62f-->
La **entropía cruzada** de $P$ a $Q$ es la sorpresa promedio que experimenta $Q$ sobre datos extraídos de $P$:

<!--en:f0122dde-->
- **Descomposición aditiva exacta:** Sumar y restar $\log p(x)$ dentro de $\textrm{CE}(P, Q) = -\mathbb{E}_P[\log q(x)]$ produce:
  $$\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$$

<!--en:23de2e96-->
- **Por qué MLE minimiza la KL:** Como la entropía de los datos $H(P)$ no depende de los parámetros del modelo $\boldsymbol{\theta}$, minimizar $\textrm{CE}(P, Q_{\boldsymbol{\theta}})$ equivale a minimizar $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$.

<!--en:13897af5-->
- **Ejemplos de la sección:** En $(P, Q)$, $1.294 = 0.898 + 0.396$ nats; en la fuente diádica frente a la uniforme $U$, $2.00 = 1.75 + 0.25$ bits.

<!--en:36ed8790-->
::: {.slide title="Clasificación one-hot y log-softmax estable"}

<!--en:2ea46926-->
[Pérdida de clasificación supervisada]{.kicker}

<!--en:1014f8e1-->
En clasificación de $k$ clases, ¿cómo se convierte la fórmula general de entropía cruzada en la pérdida de entrenamiento?

<!--en:ebf33364-->
- **Pérdida de un solo ejemplo:** Para una etiqueta registrada $y \in \{1, \ldots, k\}$, el valor objetivo empírico es el vector one-hot $\mathbf{e}_y$, por lo que $\textrm{CE}(\mathbf{e}_y, \mathbf{q}) = -\sum_{j=1}^k \mathbf{1}(j = y)\log q_j = -\log q_y$.

<!--en:412b6af3-->
- **NLL empírica del conjunto de datos:** Promediar sobre $n$ ejemplos de entrenamiento $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ da:
  $$\mathcal{L}_{\textrm{CE}} = -\frac{1}{n}\sum_{i=1}^n \log q_{i, y_i}$$

<!--en:13badb2c-->
- **Estabilidad numérica mediante LogSumExp:** Calcular primero $q_j = e^{z_j}/\sum_\ell e^{z_\ell}$ produce desbordamiento para logits grandes y subdesbordamiento hasta $\log 0 = -\infty$ para logits negativos. Los frameworks desplazan por $m = \max_\ell z_\ell$ directamente en el espacio logarítmico:
  $$\log q_y = (z_y - m) - \log \sum_{\ell=1}^k e^{z_\ell - m}$$

<!--en:94d3803f-->
::: {.slide title="Pérdida mínima irreducible en clasificación"}

<!--en:e64ac5df-->
[Descomposición de la pérdida poblacional]{.kicker}

<!--en:6090a944-->
Sobre ejemplos de prueba nuevos $(\mathbf{x}, y) \sim P$, la entropía cruzada poblacional se descompone en la entropía condicional de la etiqueta más la KL esperada:

<!--en:452e0aa6-->
- **Óptimo global único:** Alcanza $H(Y \mid X)$ si y solo si $q(\cdot \mid \mathbf{x}) = p(\cdot \mid \mathbf{x})$ en casi todo punto.

<!--en:6db37113-->
- **Pérdida mínima debida al ruido simétrico (tasa $\rho$, $k$ clases):** $H(Y \mid X) = H_b(\rho) + \rho\log(k - 1)$.

<!--en:adfa136f-->
::: {.slide title="Ruido simétrico en las etiquetas y costo del exceso de confianza"}

<!--en:a1ecbdd8-->
[Ejemplo resuelto: 10 % de ruido en las etiquetas]{.kicker}

<!--en:55195f9c-->
Con $k = 10$ clases y ruido en las etiquetas $\rho = 0.1$, la pérdida mínima debida al ruido es $H_b(0.1) + 0.1 \ln 9 = 0.325 + 0.220 = 0.545$ nats. Comparar tres predictores en esta distribución de prueba con ruido:

<!--en:d99dbb04-->
**Por qué perjudica el exceso de confianza:** Un clasificador que predice $0.99$ en la clase limpia alcanza la exactitud máxima posible del $90\%$, pero sufre una pérdida de $0.689$ nats porque cada etiqueta alterada (el $10\%$ restante) inflige $-\ln(0.01/9) = 6.80$ nats de sorpresa.

<!--en:da17232c-->
::: {.slide title="Reglas de puntuación estrictamente propias y calibración"}

<!--en:20e5bbeb-->
[Teoría de la decisión y calibración]{.kicker}

<!--en:24b153a2-->
- **Regla de puntuación estrictamente propia:** Penalización $S(\mathbf{q}, y)$ cuya puntuación esperada $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ se minimiza de forma única al declarar $\mathbf{q} = \mathbf{p}$, lo que garantiza probabilidades calibradas.

<!--en:450a208e-->
- **Puntuación logarítmica ($-\log q_y$):** El exceso sobre la verdad es $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) \ge 0$; diverge cuando $q_y \to 0$ y castiga con dureza los errores cometidos con alta confianza.

<!--en:f643e758-->
- **Puntuación de Brier ($\sum_j(q_j - \mathbf{1}_{j=y})^2$):** El exceso sobre la verdad es $\|\mathbf{q} - \mathbf{p}\|_2^2 \ge 0$; queda acotada por $2$ incluso cuando $q_y = 0$.

<!--en:be2d474a-->
::: {.slide title="El suavizado de etiquetas crea una brecha óptima finita"}

<!--en:a1a64269-->
[Valores objetivo suavizados]{.kicker}

<!--en:4887a82b-->
Con valores objetivo one-hot ($\mathbf{e}_y$), alcanzar $q_y = 1$ requiere una brecha infinita entre logits ($z_y - z_j \to \infty$), lo que provoca un crecimiento no acotado de los pesos y exceso de confianza. El **suavizado de etiquetas** mezcla $\mathbf{e}_y$ con una masa uniforme $\epsilon \in (0, 1)$:

<!--en:d89249ab-->
- **Brecha óptima finita entre logits:** Minimizar $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ fija $q_y = 1 - \epsilon + \epsilon/k$ y $q_j = \epsilon/k$ ($j \neq y$), valor que la función softmax alcanza con una brecha finita:
  $$z_y - z_j = \log\frac{1 - \epsilon + \epsilon/k}{\epsilon/k} = \log\!\left(1 + \frac{k(1 - \epsilon)}{\epsilon}\right)$$

<!--en:a768790a-->
- **Cifras concretas ($k = 10, \epsilon = 0.1$):** La brecha óptima entre logits es $\ln 91 \approx 4.51$, la probabilidad predicha máxima queda limitada a $0.91$ y la pérdida de entrenamiento alcanza una meseta en $H(\mathbf{p}^\epsilon) = 0.500$ nats en lugar de $0$.

<!--en:b35c6005-->
::: {.slide title="Deriva de los logits con valores objetivo one-hot frente a suavizados"}

<!--en:1edfba85-->
[Dinámica del gradiente]{.kicker}

<!--en:2d529053-->
Bajo descenso de gradiente en un ejemplo ($\nabla_{\mathbf{z}} \textrm{CE} = \mathbf{q} - \mathbf{p}^\epsilon$), un valor objetivo one-hot ($\epsilon = 0$) amplía la brecha entre logits $g_t$ en $\approx k e^{-g_t}$ por paso y provoca una deriva logarítmica $g_t \approx \ln(kt)$, mientras que $\epsilon = 0.1$ detiene la brecha en $\ln 91 = 4.51$:

<!--en:4d8f3e7d-->
::: {.slide title="Destilación de conocimiento y escalado por temperatura"}

<!--en:20e325c8-->
[Destilación maestro-estudiante]{.kicker}

<!--en:aeb207dd-->
En la **destilación de conocimiento**, una red estudiante compacta $\mathbf{z}^{\textrm{stu}}$ se entrena para reproducir el conocimiento oculto en las probabilidades de las clases incorrectas del maestro al suavizar ambas con temperatura $\tau > 0$:

<!--en:a6111841-->
- **¿Por qué multiplicar por $\tau^2$?** El gradiente de $D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ sin escalar respecto al logit del estudiante $z_j^{\textrm{stu}}$ es $\frac{1}{\tau}(q_j^{(\tau)} - p_j^{(\tau)})$.

<!--en:719c4e82-->
- **Desarrollo de Taylor a temperatura alta ($\tau \gg 1$):** Al desarrollar $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \frac{1}{k}(1 + \frac{z_j - \bar{z}}{\tau})$ se ve que la diferencia de probabilidades decrece como $1/\tau$, por lo que el gradiente sin escalar decae como $1/\tau^2$:
  $$\frac{\partial}{\partial z_j^{\textrm{stu}}} D_{\textrm{KL}}\!\left(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\right) \approx \frac{1}{k\tau^2}\Big(\big(z_j^{\textrm{stu}} - \bar{z}^{\textrm{stu}}\big) - \big(z_j^{\textrm{tea}} - \bar{z}^{\textrm{tea}}\big)\Big)$$

<!--en:e2f2149f-->
::: {.slide title="Verificación del escalado del gradiente por τ² en código"}

<!--en:8d8183a3-->
[Cálculo numérico de la destilación]{.kicker}

<!--en:ec627a5b-->
Sin el factor $\tau^2$, aumentar $\tau$ de $1$ a $20$ reduce la norma del gradiente de destilación en un factor de $300\times$ (de $0.64$ a $0.0021$); multiplicar por $\tau^2$ mantiene estable la magnitud del gradiente cerca del límite de emparejamiento de logits de media cero:

<!--en:40154215-->
::: {.slide title="La entropía diferencial cambia con las unidades de coordenadas"}

<!--en:005cc84b-->
[Variables aleatorias continuas]{.kicker}

<!--en:87af9b7f-->
Para una variable aleatoria continua $X$ con densidad $p(x)$, la **entropía diferencial** es $h(X) = -\int p(x)\log p(x)\,dx$. A diferencia de la entropía discreta $H(X)$, la entropía diferencial no es necesariamente no negativa ni invariante a la escala:

<!--en:61995073-->
- **Valores negativos y sensibilidad a las unidades:** Para $X \sim \mathrm{Unif}[0, a]$, $p(x) = 1/a$ da $h(X) = \log a$. Con $a = \tfrac12\text{ m}$, $h(X) = -\ln 2 \approx -0.693$ nats; registrar la misma longitud en centímetros ($a = 50\text{ cm}$) suma $\ln 100 \approx 4.61$ nats.

<!--en:b41ed89e-->
- **Ley de cambio de variables:** Bajo cualquier biyección suave $\mathbf{y} = g(\mathbf{x})$, la matriz jacobiana desplaza $h$:
  $$h(g(\mathbf{X})) = h(\mathbf{X}) + \mathbb{E}\big[\log |\det Dg(\mathbf{X})|\big]$$

<!--en:5d73723f-->
- **Límite de cuantización e invariancia de la divergencia KL:** Agrupar $X$ en celdas de anchura $\Delta$ da $H(X_\Delta) + \log \Delta \to h(X)$ cuando $\Delta \to 0$. En $D_{\textrm{KL}}(P \| Q) = \int p(x)\log\frac{p(x)}{q(x)}\,dx$, los factores de la matriz jacobiana se cancelan en el cociente $p/q$, por lo que **la divergencia KL es completamente invariante al cambio de escala de las coordenadas**.

<!--en:0bf88c1c-->
::: {.slide title="Divergencia KL entre distribuciones gaussianas univariantes"}

<!--en:abb8289b-->
[Forma cerrada y asimetría en las colas]{.kicker}

<!--en:3442f48a-->
Comparar dos distribuciones gaussianas $P = \mathcal{N}(\mu_1, \sigma_1^2)$ y $Q = \mathcal{N}(\mu_2, \sigma_2^2)$ produce una forma cerrada exacta:

<!--en:b4b97bcb-->
- **Fórmula exacta de la divergencia KL gaussiana:**
  $$D_{\textrm{KL}}(P \| Q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}$$

<!--en:8b5e1fef-->
- **Modelo ancho frente a datos estrechos:** $D_{\textrm{KL}}(\mathcal{N}(0, 1) \| \mathcal{N}(0, 4)) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$ nats.

<!--en:9c3ee9ef-->
- **Modelo estrecho frente a datos anchos:** $D_{\textrm{KL}}(\mathcal{N}(0, 4) \| \mathcal{N}(0, 1)) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ nats ($2.5\times$ mayor debido a la fuerte sorpresa en las colas para $|x| > 1.36$).

<!--en:af8b22e8-->
::: {.slide title="Estimación de KL por Monte Carlo y entropía máxima"}

<!--en:0c49d67f-->
[Varianza de muestreo y optimalidad gaussiana]{.kicker}

<!--en:1ecd928f-->
Estimar $D_{\textrm{KL}}(P \| Q)$ con $n = 2 \times 10^5$ muestras resulta $4\times$ más ruidoso al muestrear la gaussiana ancha (hacen falta $16\times$ más muestras para igualar la precisión) porque la divergencia reside en las colas escasas:

<!--en:e599512c-->
**Teorema de entropía máxima gaussiana:** Como la sorpresa gaussiana $-\log \varphi(x) = \tfrac12\log(2\pi\sigma^2) + \frac{(x-\mu)^2}{2\sigma^2}$ es cuadrática, $\textrm{CE}(P, \varphi) = \tfrac12\log(2\pi e\sigma^2) = h(\varphi)$ para *toda* densidad $P$ con media $\mu$ y varianza $\sigma^2$. Así, $h(P) = h(\varphi) - D_{\textrm{KL}}(P \| \varphi) \le \tfrac12\log(2\pi e\sigma^2)$, con igualdad si y solo si $P = \mathcal{N}(\mu, \sigma^2)$.

<!--en:6d441018-->
::: {.slide title="Repaso de conceptos: entropía, mínimos por ruido y unidades"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8a68ba3a-->
Resolver estos tres cálculos de diagnóstico:

<!--en:75723d69-->
1. **Nivel de referencia sin entrenar:** ¿Qué pérdida de entropía cruzada arroja un clasificador uniforme recién inicializado con $3$ clases en nats, y con $10$ clases en bits?

<!--en:5bbf3a9e-->
2. **Pérdida de validación sospechosa:** En un conjunto de datos de 10 clases donde cada partición tiene un $20\%$ de ruido simétrico en las etiquetas, ¿cuál es la pérdida mínima irreducible en la población? ¿Qué cabe concluir si un colega informa de una pérdida de validación de $0.40$ nats?

<!--en:47905f59-->
3. **Cambio de escala de valores objetivo continuos:** La estatura adulta es aproximadamente gaussiana con desviación estándar $\sigma = 0.07\text{ m}$. ¿Qué ocurre con su entropía diferencial $h(X)$ y con $D_{\textrm{KL}}(P \| Q)$ al convertir las estaturas a centímetros?

<!--en:557b98b6-->
**Respuestas:**

<!--en:570cf6c8-->
1. **Nivel de referencia sin entrenar:** $\ln 3 \approx 1.10\text{ nats}$ para $3$ clases; $\log_2 10 = \frac{\ln 10}{\ln 2} \approx 3.32\text{ bits}$ ($2.30\text{ nats}$) para $10$ clases.

<!--en:2b8467bc-->
2. **Pérdida mínima debida al ruido:** $H_b(0.2) + 0.2\ln 9 = 0.500 + 0.439 = 0.940\text{ nats}$ (exactitud máxima del $80\%$). Una pérdida de validación de $0.40 < 0.940$ no puede deberse a un modelo mejor: indica una fuga de datos o etiquetas de validación limpiadas.

<!--en:727f5886-->
3. **Unidades:** En metros, $h = \tfrac12\ln(2\pi e) + \ln 0.07 = 1.42 - 2.66 = -1.24\text{ nats}$. Convertir a centímetros multiplica $\sigma$ por $100$ y suma $\ln 100 = 4.61\text{ nats}$, lo que da $+3.36\text{ nats}$, mientras que $D_{\textrm{KL}}(P \| Q)$ permanece completamente inalterada.

<!--en:ce4150a6-->
::: {.slide title="Resumen: magnitudes de la teoría de la información"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:4f747513-->
| Magnitud | Definición matemática | Intervalo e invariancia | Papel en el aprendizaje profundo |

<!--en:96643d3c-->
| **Autoinformación** | $I(x) = -\log p(x)$ | $[0, \infty]$; aditiva en sucesos independientes | Pérdida de log-verosimilitud negativa por ejemplo |

<!--en:f2ee06ff-->
| **Entropía discreta** | $H(P) = -\sum_{i=1}^k p_i \log p_i$ | $[0, \log k]$; máxima en la uniforme $U$ | Pérdida mínima irreducible $H(Y \mid X)$; preguntas esperadas |

<!--en:74edb845-->
| **Entropía diferencial** | $h(P) = -\int p(x)\log p(x)\,dx$ | $(-\infty, \infty)$; se desplaza en $\mathbb{E}[\log|\det Dg|]$ | Entropía máxima gaussiana $\tfrac12\log(2\pi e\sigma^2)$ a varianza fija |

<!--en:41a5a6e6-->
| **Divergencia KL** | $D_{\textrm{KL}}(P \| Q) = \mathbb{E}_P[\log(p/q)]$ | $[0, \infty]$; $0 \iff P = Q$; invariante a la escala | Sorpresa adicional; penalización por desajuste del modelo |

<!--en:ac8a245c-->
| **Entropía cruzada** | $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$ | $[H(P), \infty]$; puntuación logarítmica estrictamente propia | Objetivo de entrenamiento estándar para clasificadores y LLM |

<!--en:dda6b1e2-->
| **Suavizado de etiquetas** | $\mathbf{p}^\epsilon = (1-\epsilon)\mathbf{e}_y + (\epsilon/k)\mathbf{1}$ | Brecha óptima de logits $\log(1 + k(1-\epsilon)/\epsilon)$ | Evita la deriva ilimitada de logits y el exceso de confianza |

<!--en:ab9390b1-->
| **Pérdida de destilación** | $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ | Escala de gradiente $\mathcal{O}(1)$ para todo $\tau > 0$ | Transfiere del maestro el conocimiento oculto de las clases incorrectas |
