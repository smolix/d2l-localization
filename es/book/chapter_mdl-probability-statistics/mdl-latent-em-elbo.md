<!--en:99d95690-->
# Variables latentes, EM y la ELBO

<!--en:de44f430-->
Todas las verosimilitudes que vimos en la :numref:`sec_mdl-maximum_likelihood`
eran un producto limpio de factores, uno por observación, de modo que al tomar
logaritmos se convertían en una suma que podíamos derivar término a término.
Esa comodidad se apoyaba en un supuesto tácito: que observamos todo lo que
genera el modelo.

<!--en:86822ac4-->
En la práctica, a menudo falta una parte fundamental de los datos. Imaginemos
que recopilamos $500$ mediciones extraídas de dos poblaciones distintas, $300$
de una y $200$ de la otra, y descubrimos que nadie registró qué población
produjo cada medición. Si esas etiquetas se hubieran conservado, ajustar el
modelo requeriría una sola línea por población: una fracción de mezcla, una
media y una varianza. Sin ellas, la probabilidad de cada medición pasa a ser
una suma sobre las dos poblaciones de las que podría proceder. Por desgracia,
el logaritmo de una suma no se separa; todos los parámetros quedan entrelazados
en cada término y, al igualar el gradiente a cero, obtenemos ecuaciones sin
solución en forma cerrada. El mismo obstáculo aparece siempre que un modelo
explica las observaciones mediante una estructura oculta: el clúster de un
cliente, el tema de un documento o el código aleatorio que un generador
transforma en una imagen. Estas cantidades no observadas se denominan
*variables latentes*.

<!--en:55750c2b-->
La idea central de esta sección es sencilla y sorprendentemente eficaz: estimar
lo que no vemos mediante probabilidades en lugar de etiquetas categóricas, y
luego ajustar el modelo como si esas conjeturas blandas fueran datos reales. Lo
que hace que esta idea funcione es que nuestra conjetura ni siquiera tiene que
ser acertada. Para *cualquier* conjetura probabilística, el objetivo sencillo
resultante queda por debajo de la log-verosimilitud verdadera y la toca
exactamente cuando la conjetura coincide con la distribución a posteriori sobre
las etiquetas ocultas. Esta cota inferior es el resultado clave que conviene
recordar. El algoritmo de esperanza-maximización (en inglés,
expectation-maximization, EM) asciende por ella de forma directa, mientras que
la inferencia variacional y los autocodificadores variacionales lo hacen de
manera aproximada cuando la distribución a posteriori exacta queda fuera de
nuestro alcance.

<!--en:ba5cfc29-->
Desarrollaremos esta única idea de principio a fin: primero plantearemos los
modelos de mezclas, luego deduciremos la cota inferior y mediremos su brecha, y
por último ejecutaremos el algoritmo resultante sobre nuestros $500$ puntos,
una vez desde un punto inicial en el que recupera ambas poblaciones y otra
desde un inicio simétrico en el que se queda atascado.

<!--en:7861a543-->
## Modelos de mezclas

<!--en:430bb585-->
Traduzcamos a símbolos este problema de etiquetas faltantes. Un modelo
probabilístico con una variable latente $z$ especifica una distribución
conjunta sobre las cantidades ocultas y observadas,

<!--en:0ea4afaa-->
de las cuales solo observamos $x$. Para calcular la verosimilitud de lo que
realmente observamos, debemos sumar sobre todos los valores posibles de la
variable oculta (o integrar sobre ellos cuando $z$ es continua), lo que nos da
la verosimilitud *marginal*:

<!--en:5bae3ffe-->
En palabras, la probabilidad que el modelo asigna a $x$ suma todas las formas
en que podría haber generado $x$, con un término por cada valor de la variable
oculta.

<!--en:394f126e-->
El ejemplo canónico es el **modelo de mezclas gaussianas** (en inglés, Gaussian
mixture model, GMM). Aquí la variable latente $z \in \{1,\ldots,K\}$ selecciona
el componente $k$ con probabilidad de mezcla $\pi_k$, y la observación se
extrae después de la distribución gaussiana de ese componente,
$x \mid z{=}k \sim \mathcal{N}(\mu_k, \sigma_k^2)$. Al reunir las $n$
observaciones, la log-verosimilitud negativa (NLL) es

<!--en:53ef384b-->
Todo el problema proviene de que la suma está *dentro* del logaritmo. El
logaritmo se detiene en la mezcla y nunca llega a las densidades gaussianas
individuales, donde de otro modo cancelaría la exponencial y dejaría una
sencilla expresión cuadrática. Comparemos esto con el problema de *datos
completos*: si un oráculo nos entregara cada etiqueta $z_i$, la verosimilitud
se separaría limpiamente por componente y la máxima verosimilitud se reduciría
a estimadores que ya conocemos. Cada peso de mezcla $\pi_k$ sería solo la
fracción de puntos pertenecientes al componente $k$, igual que el estimador del
sesgo de la moneda $\hat\theta = n_H/n$ en la
:numref:`sec_mdl-maximum_likelihood`, mientras que $\mu_k$ y $\sigma_k^2$
serían la media muestral y la varianza habituales de esos puntos. Dado que el
problema solo es difícil cuando faltan las etiquetas, surge una estrategia
natural: estimar las etiquetas faltantes como probabilidades y resolver luego
el sencillo problema de datos completos.

<!--en:b828adc4-->
¿Qué aspecto tiene una conjetura probabilística de este tipo para un solo
punto? Consideremos una observación en $x = 0.5$ bajo dos componentes con el
mismo peso, $\mathcal{N}(-1, 1)$ y $\mathcal{N}(1, 1)$. Sus densidades en
$x = 0.5$ son proporcionales a $e^{-(1.5)^2/2} = e^{-1.125}$ y
$e^{-(0.5)^2/2} = e^{-0.125}$, de modo que la regla de Bayes asigna al
componente izquierdo la probabilidad a posteriori

<!--en:8a5b272b-->
En lugar de imponer una elección tajante, la regla de Bayes reparte el punto en
un $27\%$ frente a un $73\%$ entre los dos componentes. Si desplazamos la
observación muy a la derecha, por ejemplo a $x = 3$, la distribución a
posteriori alcanza una certeza del $99.8\%$ de que pertenece al componente
derecho; si la situamos en el punto medio $x = 0$, el reparto es equitativo, de
$50\%$ y $50\%$. La conjetura blanda se muestra segura donde los datos son
claros y adecuadamente indecisa donde los componentes se solapan
(:numref:`fig_mdl-prob-soft-resp`).

<!--en:2570b233-->
![Asignación blanda como cociente de alturas de densidad para dos componentes con igual peso, $\mathcal{N}(-1,1)$ y $\mathcal{N}(1,1)$. (a) En $x=0.5$ las densidades tienen alturas $h_1$ y $h_2$, y el componente izquierdo recibe la proporción $r_1=h_1/(h_1+h_2)=0.27$. (b) Las dos probabilidades a posteriori $r_1(x)$ y $r_2(x)$: un reparto equitativo en $x=0$, de $0.27$ frente a $0.73$ en $x=0.5$, y de $0.998$ para el componente derecho en $x=3$.](../img/mdl-prob-soft-resp.svg)

<!--en:fad3c258-->
## La cota inferior de la evidencia

<!--en:8d71fdf4-->
Para convertir esta estrategia intuitiva en un algoritmo con garantía
matemática, construimos una cota inferior de la log-verosimilitud en la que el
logaritmo vuelve a situarse dentro de la suma. Sea $q(z)$ *cualquier*
distribución de probabilidad sobre la variable latente, que representa nuestra
conjetura blanda. Multiplicamos y dividimos por $q(z)$ dentro de la
verosimilitud marginal y aplicamos la desigualdad de Jensen: como el logaritmo
es cóncavo, $\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$
(:numref:`subsec_mdl-jensen`). Esto da

<!--en:15a82d7d-->
Aquí las sumas recorren todos los valores de $z$ con $q(z) > 0$. Si $q$ asigna
probabilidad cero a algún $z$ donde la distribución conjunta es positiva, la
primera igualdad pasa a ser $\ge$, de modo que la cota sigue cumpliéndose.
Observemos que la marginal $p(x\mid\boldsymbol{\theta})$ desempeña el mismo
papel para la variable latente $z$ que la evidencia $P(X)$ (el denominador de
la regla de Bayes en la :numref:`subsec_mdl-map`) para los parámetros del
modelo: es la probabilidad de los datos observados tras sumar sobre todo lo no
observado. Por esa razón también se denomina *evidencia*, y el miembro derecho
$\mathcal{L}(q, \boldsymbol{\theta})$ se llama **cota inferior de la
evidencia** (**ELBO**; en inglés, evidence lower bound). Al separar el
logaritmo del cociente, la ELBO se divide en dos partes transparentes:

<!--en:b7a8d92b-->
El primer término es la log-verosimilitud esperada de *datos completos*, es
decir, nuestro objetivo sencillo promediado respecto a la conjetura blanda $q$.
El segundo término es la entropía de la conjetura, que no depende en absoluto
de $\boldsymbol{\theta}$. Aún mejor, podemos medir la brecha exacta entre la
ELBO y la log-verosimilitud verdadera: es una divergencia KL, y tanto EM como
la inferencia variacional se apoyan en esta única identidad.

<!--en:6d599390-->
**Proposición (la brecha de la ELBO es una divergencia KL).** *Para todo
$\boldsymbol{\theta}$ y toda distribución $q$ que no asigne masa fuera del
soporte de la distribución a posteriori $p(z\mid x,\boldsymbol{\theta})$,*

<!--en:1b8e7035-->
*Por tanto, $\mathcal{L}(q,\boldsymbol{\theta}) \le \log p(x\mid\boldsymbol{\theta})$,
con igualdad si y solo si $q$ coincide con la distribución a posteriori
$p(z\mid x,\boldsymbol{\theta})$.*

<!--en:d52523c1-->
**Demostración.** Sustituimos la regla de Bayes,
$p(z\mid x,\boldsymbol{\theta}) = p(x,z\mid\boldsymbol{\theta})/p(x\mid\boldsymbol{\theta})$,
directamente en la definición de la divergencia KL:

<!--en:42c05bfb-->
donde $\log p(x\mid\boldsymbol{\theta})$ sale directamente de la esperanza
porque no depende de $z$. Al reordenar obtenemos la :eqref:`eq_mdl-elbo-gap`.
Por la desigualdad de Gibbs (:numref:`subsec_mdl-max-entropy-derivation`), la
divergencia KL es siempre no negativa y se anula si y solo si sus dos
argumentos coinciden. $\blacksquare$

<!--en:f9d09604-->
Comprobemos esta identidad en nuestro ejemplo concreto $x = 0.5$ de la
subsección anterior. Allí la log-evidencia verdadera es $\log p(x) = -1.42$. Si
usamos la conjetura indecisa $q = (\tfrac{1}{2}, \tfrac{1}{2})$, la ELBO vale
$-1.54$, y los $0.12$ nats que faltan son exactamente la divergencia KL de
$(\tfrac{1}{2}, \tfrac{1}{2})$ a la distribución a posteriori $(0.27, 0.73)$.
En otras palabras, la cota queda por debajo de la log-evidencia exactamente en
la discrepancia entre nuestra conjetura y la distribución a posteriori
verdadera, y en nada más. La :numref:`fig_mdl-prob-elbo` ilustra cómo se
comporta esta cota inferior al variar $\boldsymbol{\theta}$.

<!--en:2d31f30c-->
![La evidencia y su cota inferior. Para una conjetura fija $q$, la ELBO $\mathcal{L}(q,\theta)$ queda por debajo de la evidencia $\log p(x\mid\theta)$ en todo $\theta$, y la brecha vertical entre las curvas es la divergencia KL de $q$ a la distribución a posteriori $p(z\mid x,\theta)$. En EM, el paso E fija $q$ igual a la distribución a posteriori en el iterado actual $\theta^{(t)}$, lo que cierra la brecha para que la cota toque allí la evidencia; después, el paso M asciende por la cota hasta su máximo $\theta^{(t+1)}$. Como la cota toca la evidencia en $\theta^{(t)}$ y nunca la supera, se garantiza que la evidencia en $\theta^{(t+1)}$ sea al menos tan alta como en $\theta^{(t)}$.](../img/mdl-prob-elbo.svg)

<!--en:c259d428-->
## Esperanza-maximización

<!--en:896b4d10-->
La identidad de la ELBO convierte el difícil problema de optimización en un **ascenso por coordenadas** sobre $\mathcal{L}(q, \boldsymbol{\theta})$: se maximiza respecto a un argumento mientras se mantiene fijo el otro, se intercambian los papeles y se repite el proceso. Dado un conjunto de datos $X = \{x_1,\ldots,x_n\}$ de observaciones independientes, la cota se aplica a cada observación por separado y se suma sobre todo el conjunto de datos, con una conjetura $q_i$ por punto de datos. El algoritmo de **esperanza-maximización** (EM) alterna entre estas dos coordenadas :cite:`Dempster.Laird.Rubin.1977`:

<!--en:787bd987-->
* **Paso E.** Mantenemos fijo $\boldsymbol{\theta}^{(t)}$ y maximizamos respecto a las conjeturas $q_i$. Por la condición de igualdad de la :eqref:`eq_mdl-elbo-gap`, la elección óptima para cada punto es su distribución a posteriori exacta, $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$. Esto reduce a cero todas las brechas KL y hace que la cota quede *ajustada* en los parámetros actuales: $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X\mid\boldsymbol{\theta}^{(t)})$.

<!--en:00938340-->
* **Paso M.** Mantenemos fijas las conjeturas $q_i^{(t)}$ y maximizamos respecto a los parámetros $\boldsymbol{\theta}$:

  $$
  \boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_i \mathbb{E}_{q_i^{(t)}}\big[\log p(x_i, z\mid\boldsymbol{\theta})\big],
  $$

  donde los términos de entropía $H(q_i^{(t)})$ desaparecen porque no dependen de $\boldsymbol{\theta}$. Volvemos así al objetivo sencillo de datos completos, con probabilidades blandas en lugar de las etiquetas faltantes del oráculo.

<!--en:090700c3-->
¿Por qué podemos confiar en este procedimiento alternado? Porque la geometría de la :numref:`fig_mdl-prob-elbo` garantiza que cada paso mejora (o, en el peor de los casos, conserva) la log-verosimilitud verdadera.

<!--en:8be9f0e1-->
**Proposición (EM nunca disminuye la verosimilitud).** *Toda iteración de EM satisface $\log P(X\mid\boldsymbol{\theta}^{(t+1)}) \ge \log P(X\mid\boldsymbol{\theta}^{(t)})$.*

<!--en:84ab2315-->
**Demostración.** Encadenamos tres relaciones inmediatas:

<!--en:2c65b5d8-->
La primera desigualdad es la cota ELBO de la :eqref:`eq_mdl-elbo` evaluada en los nuevos parámetros; la segunda se cumple porque el paso M maximiza la cota respecto a $\boldsymbol{\theta}$, y la igualdad final corresponde al ajuste exacto que garantiza el paso E. $\blacksquare$

<!--en:96bcb481-->
En el modelo de mezclas gaussianas, ambos pasos admiten forma cerrada. El paso E calcula las **responsabilidades**, es decir, las probabilidades a posteriori de que el punto $i$ haya sido generado por el componente $k$, tal como hicimos a mano para $x = 0.5$:

<!--en:b89ce092-->
A continuación, el paso M reajusta cada componente mediante recuentos y promedios ponderados por las responsabilidades. Si escribimos $n_k = \sum_i r_{ik}$ para el número efectivo de puntos asignados al componente $k$, obtenemos

<!--en:5823e2ee-->
Observemos lo familiares que resultan estas fórmulas: son los estimadores habituales de datos completos (proporción de mezcla, media muestral y varianza muestral), en versión suavizada. En lugar de emitir un voto duro por un único componente, cada punto de datos reparte su voto entre los componentes según sus responsabilidades. De hecho, si obligamos a todos los componentes a compartir una única varianza fija $\sigma^2$ y hacemos tender $\sigma^2 \to 0$, las responsabilidades se endurecen hasta convertirse en asignaciones $0/1$ a la media más cercana, y EM se reduce directamente al algoritmo K-means.

<!--en:49ccbd05-->
El algoritmo completo ocupa apenas una docena de líneas de código. Generemos $300$ puntos de $\mathcal{N}(-2, 0.8^2)$ y $200$ de $\mathcal{N}(1.5, 0.6^2)$, y escribamos una breve función `em` para una mezcla unidimensional de $K$ gaussianas que registre la log-verosimilitud en cada paso junto con los parámetros finales ajustados.

<!--en:5829deca-->
La proposición garantiza que la log-verosimilitud nunca disminuye, pero no indica con qué rapidez asciende EM. Probémoslo desde una inicialización bastante mala —dos componentes de varianza unitaria con fuerte solapamiento centrados en $\pm 0.5$—, ejecutemos $30$ iteraciones e inspeccionemos los seis primeros valores de la log-verosimilitud junto con el paso final.

<!--en:65eaf735-->
La log-verosimilitud aumenta en aproximadamente $400$ nats, desde cerca de $-1{,}280$ hasta cerca de $-860$ (ambas cifras varían en unas pocas decenas de nats según la muestra aleatoria). Sorprendentemente, casi toda la ganancia se produce de inmediato: tras solo seis pasos, la log-verosimilitud ya se encuentra a cerca de un nat de su valor final, y los pesos, medias y escalas recuperados quedan a una distancia aproximada de $0.2$ de los parámetros generadores verdaderos $(0.6, 0.4)$, $(-2, 1.5)$ y $(0.8, 0.6)$.

<!--en:1e99e125-->
A pesar de esta convergencia limpia, EM presenta cuatro limitaciones que conviene conocer. La primera es inofensiva: permutar las etiquetas de los $K$ componentes produce $K!$ copias idénticas de cada máximo. Este *intercambio de etiquetas* (en inglés, label switching) es la misma falta de identificabilidad que aparece al permutar las unidades ocultas de una red neuronal, y no hace que ninguna solución sea peor que otra.

<!--en:6b398a63-->
La segunda limitación tiene mayores consecuencias: EM se detiene en el primer punto estacionario que encuentra, sea o no un máximo global. Una inicialización simétrica lo ilustra con claridad. Antes de ejecutar la siguiente celda, deténgase y prediga qué hará EM si ambos componentes parten exactamente de la misma media y la misma escala.

<!--en:9f455298-->
Los dos componentes nunca se separan. Como parten de valores idénticos, reciben responsabilidades idénticas en cada punto de datos, de modo que el paso M los mantiene unidos. EM se estabiliza en el ajuste de una sola gaussiana —la media y la desviación estándar globales de todo el conjunto de datos—, más de $100$ nats por debajo de la solución de dos clústeres. Todo punto fijo de EM es un punto estacionario de la verosimilitud, no necesariamente un máximo; por eso en la práctica se reinicia EM desde varias inicializaciones aleatorias. La inicialización aleatoria rompe exactamente esta misma simetría entre las unidades ocultas de una capa de red neuronal (:numref:`sec_numerical_stability`): las unidades que empiezan iguales reciben gradientes iguales y permanecen iguales para siempre.

<!--en:9f7906c0-->
La tercera limitación es una peculiaridad de las mezclas continuas: la propia verosimilitud no está acotada. Si situamos el segundo componente directamente sobre el primer punto de datos, $\mu_2 = x_1$, con peso $\pi_2 = 1/n$ y desviación estándar $\epsilon$, su densidad en $x_1$ es $\tfrac{1}{n}(2\pi)^{-1/2}\epsilon^{-1}$, mientras el primer componente sigue cubriendo los $n - 1$ puntos restantes, lo que produce

<!--en:a851b98a-->
donde la constante recoge la contribución de los otros $n - 1$ puntos. Cuando $\epsilon \to 0$, la log-verosimilitud negativa cae hacia $-\infty$: la «solución» global de máxima verosimilitud es un pico infinitamente estrecho situado sobre un único punto de datos (:numref:`fig_mdl-prob-gmm-spikes`). Imponer una cota inferior a las varianzas, o colocar una distribución a priori sobre ellas, elimina estos picos degenerados. Una vez que el conjunto de parámetros al menos tan buenos como el punto de partida es compacto, se garantiza que todo punto límite de EM es un punto estacionario del problema regularizado :cite:`Wu.1983`.

<!--en:3f1be359-->
![El máximo degenerado de la verosimilitud de una mezcla de gaussianas. El primer componente (azul) cubre $n-1$ de los datos (puntos). El segundo (naranja) se sitúa sobre el punto restante, $\mu_2=x_1$, con desviación estándar $\sigma_2=\epsilon$. A medida que $\epsilon$ disminuye de $0.3$ a $0.1$ y a $0.03$, su densidad en $x_1$ crece como $1/\epsilon$, y la verosimilitud crece con ella sin límite.](../img/mdl-prob-gmm-spikes.svg)

<!--en:ec44357c-->
La cuarta limitación es la que nos lleva más allá de EM. La demostración de monotonía dependía de introducir la distribución a posteriori *exacta* en el paso E; siempre que debemos conformarnos con un paso E aproximado, esa garantía desaparece. Un *autocodificador variacional* :cite:`Kingma.Welling.2014`, por ejemplo, conserva exactamente el mismo objetivo ELBO, pero sustituye la distribución a posteriori exacta de cada punto por una red neuronal codificadora $q_{\boldsymbol{\phi}}(z\mid x)$ entrenada conjuntamente con el decodificador, ya que un generador profundo no lineal carece de distribución a posteriori en forma cerrada. En lugar de pasos exactos de EM, maximiza la ELBO mediante gradientes estocásticos.

<!--en:8e333f01-->
Aquí la cota trasciende el algoritmo que la introdujo. Nada en la ELBO exige que la variable oculta $z$ sea una etiqueta de clúster: si colocamos los propios parámetros del modelo en lugar de $z$, la distribución a posteriori que requiere el paso E es la distribución a posteriori sobre los parámetros, precisamente el objeto que quedó pendiente al final de la :numref:`sec_mdl-maximum_likelihood`. Esa distribución a posteriori rara vez está disponible en forma cerrada, de modo que la :numref:`sec_mdl-bayesian-computation` aborda los métodos prácticos que usamos para aproximarla y muestrear de ella.

<!--en:30ac03ff-->
## Resumen

<!--en:eeae3131-->
Cuando un modelo incluye variables ocultas, su verosimilitud marginal atrapa
una suma dentro de un logaritmo y convierte lo que habría sido un simple
recuento y promediado en un problema de optimización sin forma cerrada.
Introducir una conjetura probabilística $q$ sobre las variables ocultas
recupera el objetivo sencillo de datos completos como una cota inferior: la
ELBO queda por debajo de la log-evidencia exactamente en la divergencia KL de
$q$ a la verdadera distribución a posteriori latente. EM alterna entre cerrar
esa brecha (el paso E) y maximizar la cota resultante respecto a los parámetros
(el paso M). Aunque cada iteración garantiza que la verosimilitud nunca
disminuye, EM puede detenerse en puntos estacionarios no óptimos, requiere una
cota inferior para la varianza o una distribución a priori para evitar picos
degenerados en mezclas continuas y necesita una distribución a posteriori
exacta para mantener su garantía de monotonía.

<!--en:2294243a-->
## Ejercicios

<!--en:567c5f51-->
1. [code] **Velocidad de EM e información faltante.** ● Considere la mezcla
   $p(x\mid\pi)=\pi f_0(x)+(1-\pi)f_1(x)$ con componentes conocidos
   $f_0=\mathcal N(\cdot\,;0,1)$ y $f_1=\mathcal N(\cdot\,;\Delta,1)$, en la
   que solo se desconoce el peso de mezcla $\pi$.
    1. Demuestre que EM actualiza el peso mediante $\pi^{(t+1)}=M(\pi^{(t)})$
       con $M(\pi)=\tfrac1n\sum_i r_i(\pi)$ y responsabilidades
       $r_i(\pi)=\pi f_0(x_i)/p(x_i\mid\pi)$.
    1. Cerca de un punto fijo $\hat\pi=M(\hat\pi)$, cada iteración multiplica
       el error aproximadamente por $M'(\hat\pi)$. Defina la información
       observada $I_{\textrm{obs}}=-\frac{d^2}{d\pi^2}\sum_i\log p(x_i\mid\pi)$
       en $\hat\pi$ y la información de datos completos
       $I_{\textrm{com}}=n/(\hat\pi(1-\hat\pi))$ que aportarían las etiquetas
       si se observaran (compare con la :numref:`sec_mdl-maximum_likelihood`).
       Demuestre que

       $$M'(\hat\pi)=1-\frac{I_{\textrm{obs}}}{I_{\textrm{com}}}.$$

       Exprese ambos lados en función de las responsabilidades y utilice
       $\sum_i r_i(\hat\pi)=n\hat\pi$. :citet:`Dempster.Laird.Rubin.1977`
       demuestran la forma general de este resultado: la tasa de convergencia
       de EM está determinada por la fracción de información que ocultan las
       variables latentes.
    1. Extraiga $n=10{,}000$ puntos con $\pi=0.3$ para cada
       $\Delta\in\{0.5,1,2,4\}$, ejecute EM desde $\pi^{(0)}=0.5$ y compare el
       cociente medido de errores sucesivos con la predicción de (b). Si toma
       $\hat\pi$ de una ejecución larga, ¿cuántas iteraciones necesita cada
       $\Delta$ para situar el error por debajo de $10^{-6}$?
    1. ¿Qué implica el cociente $I_{\textrm{obs}}/I_{\textrm{com}}$ sobre el
       error estándar de $\hat\pi$, en comparación con un conjunto de datos del
       mismo tamaño cuyas etiquetas se hubieran observado?
   :exlabel:`ex_mdl-maximum-likelihood-em-missing-information`

<!--en:6e7f89ec-->
1. **La cota a mano.** Tome la única observación $x=0.5$ y los dos componentes
   con igual peso $\mathcal N(-1,1)$ y $\mathcal N(1,1)$ del texto.
    1. Calcule $\log p(x)$, junto con la ELBO de la :eqref:`eq_mdl-elbo` para
       la conjetura uniforme $q=(\tfrac12,\tfrac12)$ y para la distribución a
       posteriori $q=(0.27,0.73)$, y compruebe los valores citados en el texto.
    1. Verifique la :eqref:`eq_mdl-elbo-gap` para la conjetura uniforme
       calculando directamente la divergencia KL.
    1. Una conjetura dura concentra toda la masa de $q$ en el componente
       derecho. Calcule su ELBO y su brecha. Un algoritmo que alterna
       conjeturas duras con pasos M sigue sin disminuir nunca la ELBO;
       ¿por qué ya no se garantiza que aumente su log-verosimilitud?
   :exlabel:`ex_mdl-latent-elbo-by-hand`

<!--en:141dc39e-->
1. **K-means como límite.** Suponga que los $K$ componentes de una mezcla
   gaussiana comparten pesos iguales y una única varianza fija $\sigma^2$, de
   modo que solo se ajustan las medias.
    1. Escriba las responsabilidades $r_{ik}$ como una función softmax de
       $-(x_i-\mu_k)^2/(2\sigma^2)$ sobre $k$. ¿Qué magnitud desempeña el papel
       de la temperatura? Demuestre que, cuando $\sigma^2\to0$, la
       responsabilidad de la media más cercana tiende a $1$ siempre que esa
       media más cercana sea única.
    1. Demuestre que el paso M de la :eqref:`eq_mdl-gmm-mstep` fija entonces
       cada media en el promedio de los puntos asignados a ella, y que ambos
       pasos juntos nunca aumentan $\sum_i (x_i-\mu_{z_i})^2$, donde $z_i$ es
       el componente asignado al punto $i$.
    1. En el inicio simétrico del texto, ambas medias parten del mismo punto.
       ¿Qué hace K-means a partir de ese inicio y qué implica esto sobre cómo
       debe resolver los empates una implementación?
   :exlabel:`ex_mdl-latent-kmeans-limit`

<!--en:3bdcae96-->
[Discusiones](https://d2l.discourse.group/t/36881)

<!--en:188cac3e-->
Modelos de variables latentes, EM y la ELBO<br>**modelos de mezclas · log-verosimilitud marginal · responsabilidades blandas · cota inferior de la evidencia · ascenso por coordenadas · escollos**

<!--en:e2108015-->
::: {.slide title="500 puntos de dos poblaciones sin etiquetas"}

<!--en:25d9aa8a-->
[Motivación y problema central]{.kicker}

<!--en:947d039a-->
- **Con etiquetas observadas (datos completos):** Ajustar $K$ poblaciones gaussianas solo requiere fracciones muestrales, medias y varianzas por clúster en forma cerrada.

<!--en:c2a79c8f-->
- **Sin etiquetas (variables latentes):** La probabilidad de cada observación suma sobre las poblaciones ocultas, lo que deja una suma atrapada dentro del logaritmo de la verosimilitud.

<!--en:3063ee5a-->
- **Estrategia unificadora:** Sustituir las etiquetas faltantes por probabilidades a posteriori blandas $q(z)$ y maximizar la **cota inferior de la evidencia (ELBO)**.

<!--en:1a8aa33b-->
::: {.slide title="Verosimilitud conjunta y marginal con variables latentes"}

<!--en:2eaee2f0-->
[Estructura generativa]{.kicker}

<!--en:0aea5f6e-->
- **Proceso generativo ($z \to x$):** Primero muestrear la causa oculta $z \sim p(z \mid \boldsymbol{\theta})$ y luego generar la observación $x \sim p(x \mid z, \boldsymbol{\theta})$.

<!--en:b1c517f4-->
- **Verosimilitud marginal (evidencia):** Como solo se observa $x$, $p(x \mid \boldsymbol{\theta})$ suma o integra sobre todos los estados latentes posibles $z$.

<!--en:9a9fb89b-->
::: {.slide title="Oráculo de datos completos frente a NLL de mezcla observada"}

<!--en:34af3598-->
[Modelos de mezclas gaussianas]{.kicker}

<!--en:e7920b93-->
- **Oráculo de datos completos ($z_i$ conocido):** El logaritmo actúa directamente sobre $\mathcal{N}(x_i; \mu_{z_i}, \sigma_{z_i}^2)$ y se desacopla en $K$ expresiones cuadráticas en forma cerrada.

<!--en:631cc901-->
- **Mezcla observada ($z_i$ oculto):** La suma $\sum_{k=1}^K$ queda *dentro* de $\log(\cdot)$, lo que acopla los $3K$ parámetros en todos los puntos de datos.

<!--en:3165b219-->
::: {.slide title="Conjeturas probabilísticas blandas mediante la regla de Bayes"}

<!--en:900d509d-->
[Responsabilidades a posteriori]{.kicker}

<!--en:c9e33f82-->
- **Responsabilidad fraccionaria:** Bajo $0.5\,\mathcal{N}(-1, 1) + 0.5\,\mathcal{N}(1, 1)$, la regla de Bayes asigna $x = 0.5$ de forma blanda ($27\%$ al componente $1$, $73\%$ al componente $2$).

<!--en:1cb2d43c-->
- **Incertidumbre suave:** Las responsabilidades se reparten $50/50$ en $x = 0$ y se concentran en $0.2\% / 99.8\%$ al llegar a $x = 3$.

<!--en:99d26885-->
::: {.slide title="Deducción de la cota inferior de la evidencia (ELBO)"}

<!--en:19a1ff5f-->
[Desigualdad de Jensen]{.kicker}

<!--en:2183e6e3-->
- **Introducción de $\log$ dentro de la suma:** Para *cualquier* distribución $q(z)$ sobre los estados latentes, la concavidad de $\log$ ($\log \mathbb{E}_q[Y] \ge \mathbb{E}_q[\log Y]$) produce una cota inferior global.

<!--en:2c20e460-->
- **Log-densidad conjunta tratable:** Dentro de $\mathcal{L}(q, \boldsymbol{\theta})$, el logaritmo actúa directamente sobre el producto de datos completos $p(x, z \mid \boldsymbol{\theta})$.

<!--en:e76ab7cd-->
::: {.slide title="Anatomía de la ELBO: energía más entropía"}

<!--en:dd6762a2-->
[Descomposición de la cota inferior]{.kicker}

<!--en:e2820c9c-->
- **Log-verosimilitud esperada de datos completos ($\mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})]$):** Objetivo tratable del oráculo ponderado por probabilidades blandas $q(z)$.

<!--en:0c723a23-->
- **Bonificación de entropía de Shannon ($H(q) = -\sum_z q(z)\log q(z)$):** Premia las conjeturas repartidas $q(z)$ y desaparece al optimizar respecto a $\boldsymbol{\theta}$.

<!--en:53a4db3c-->
::: {.slide title="Descomposición fundamental ELBO-KL"}

<!--en:521417a9-->
[Identidad exacta de la brecha]{.kicker}

<!--en:ffc068f0-->
- **Identidad exacta para la brecha:** Al sustituir $p(x, z \mid \boldsymbol{\theta}) = p(z \mid x, \boldsymbol{\theta})\,p(x \mid \boldsymbol{\theta})$ en $\mathcal{L}(q, \boldsymbol{\theta})$ se demuestra:
  $$\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$$

<!--en:341d5d53-->
- **No negatividad y ajuste exacto:** Como $D_{\mathrm{KL}} \ge 0$, se cumple $\mathcal{L}(q, \boldsymbol{\theta}) \le \log p(x \mid \boldsymbol{\theta})$ en todo punto, con igualdad ($\mathcal{L} = \log p$) si y solo si $q(z) = p(z \mid x, \boldsymbol{\theta})$.

<!--en:2981fb5f-->
- **Tangencia geométrica:** Fijar $q$ igual a la distribución a posteriori en $\boldsymbol{\theta}^{(t)}$ hace que la curva de la cota inferior sea tangente a la curva de la log-verosimilitud verdadera en $\boldsymbol{\theta}^{(t)}$.

<!--en:6076c2e7-->
::: {.slide title="Ejemplo resuelto: medición manual de la brecha de la ELBO"}

<!--en:32af94d5-->
[Verificación numérica en x = 0.5]{.kicker}

<!--en:056db6a5-->
- **Identidad exacta en $x = 0.5$ ($\log p(x) = -1.42$):** Para toda conjetura $q(z)$, $\mathcal{L}(q) + D_{\mathrm{KL}}(q \,\|\, p(z \mid x)) = -1.42$ nats.

<!--en:fb7e4fa2-->
- **Distribución a posteriori exacta $q = (0.27, 0.73)$:** Alcanza $\mathcal{L} = -1.42$ con una brecha KL nula.

<!--en:9dc1a733-->
- **Por qué la asignación dura $(0, 1)$ pierde el doble que la uniforme $(0.5, 0.5)$:** Fijar $q = (0, 1)$ renuncia a la bonificación de entropía ($H(q) = 0$) y produce una brecha KL de $0.31$ nats frente a $0.12$ nats para $(0.5, 0.5)$.

<!--en:47d3322a-->
::: {.slide title="Esperanza-maximización como ascenso por coordenadas"}

<!--en:2c8c2152-->
[El algoritmo EM]{.kicker}

<!--en:d3c9beb3-->
- **Paso E (esperanza):** Fijar $\boldsymbol{\theta}^{(t)}$ y asignar cada $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$ para anular la brecha KL, de modo que la ELBO toque $\log P(X \mid \boldsymbol{\theta}^{(t)})$.

<!--en:568ce410-->
- **Paso M (maximización):** Fijar las responsabilidades $q_i^{(t)}$ y maximizar la log-verosimilitud esperada de datos completos respecto a $\boldsymbol{\theta}$:
  $$\boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_{i=1}^n \mathbb{E}_{q_i^{(t)}(z)}\bigl[\log p(x_i, z \mid \boldsymbol{\theta})\bigr]$$

<!--en:e866e8ac-->
::: {.slide title="Teorema: EM mejora la verosimilitud de forma monótona"}

<!--en:bdad95e5-->
[Garantía de convergencia]{.kicker}

<!--en:0e2652b2-->
¿Por qué un paso de EM nunca puede disminuir la log-verosimilitud verdadera de los datos observados $\log P(X \mid \boldsymbol{\theta})$? Encadenar tres relaciones demuestra la monotonía en una sola línea:

<!--en:18313e36-->
1. **Cota inferior global ($\ge$):** La ELBO es una cota inferior válida de $\log P(X \mid \boldsymbol{\theta})$ en los nuevos parámetros $\boldsymbol{\theta}^{(t+1)}$ para cualquier $q_i^{(t)}$.

<!--en:ffae6963-->
2. **Optimización del paso M ($\ge$):** Elegir $\boldsymbol{\theta}^{(t+1)}$ para maximizar la cota garantiza $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}) \ge \sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)})$.

<!--en:8c05bab0-->
3. **Ajuste exacto del paso E ($=$):** Como $q_i^{(t)}$ se fijó igual a la distribución a posteriori exacta en $\boldsymbol{\theta}^{(t)}$, la brecha KL en $\boldsymbol{\theta}^{(t)}$ es nula.

<!--en:d015de11-->
**Por qué importan las distribuciones a posteriori exactas:** Si un algoritmo sustituye el paso E por asignaciones duras $0/1$, sigue ascendiendo de forma monótona por la ELBO, pero como el tercer paso deja de ser una igualdad, ya no se garantiza que la log-verosimilitud verdadera $\log P(X \mid \boldsymbol{\theta})$ aumente.

<!--en:b74b414b-->
::: {.slide title="Actualizaciones de EM en forma cerrada para mezclas gaussianas"}

<!--en:2def85f6-->
[Conteo y promediado blandos]{.kicker}

<!--en:5df931b0-->
Al aplicar el paso E y el paso M a un modelo de mezclas gaussianas de $K$ componentes se obtienen estadísticos muestrales sencillos ponderados por las responsabilidades:

<!--en:1bc5666c-->
- **Paso E (responsabilidades a posteriori $r_{ik} = q_i(z=k)$):**
  $$r_{ik} = \frac{\pi_k\,\mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}$$

<!--en:5e80c9b4-->
- **Paso M (recuentos, medias y varianzas ponderados con $n_k = \sum_{i=1}^n r_{ik}$):**
  $$\pi_k \leftarrow \frac{n_k}{n}, \qquad \mu_k \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}\,x_i, \qquad \sigma_k^2 \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}(x_i - \mu_k)^2$$

<!--en:6cbd0af5-->
- **K-means como límite de varianza cero:** Cuando $\pi_k = 1/K$ y todos los componentes comparten una varianza fija $\sigma^2 \to 0$, las responsabilidades softmax $r_{ik} \propto \exp\bigl(-(x_i-\mu_k)^2/(2\sigma^2)\bigr)$ se endurecen en indicadores $0/1$ del centroide más cercano.

<!--en:c412c457-->
::: {.slide title="Implementación de EM para una mezcla de gaussianas 1D en NumPy"}

<!--en:a4fbb6b9-->
[Implementación en código]{.kicker}

<!--en:d39d141d-->
En NumPy vectorizado, todo el bucle de EM para $n = 500$ observaciones de $0.6\,\mathcal{N}(-2.0, 0.8^2) + 0.4\,\mathcal{N}(1.5, 0.6^2)$ ocupa una docena de líneas:

<!--en:8ec3411d-->
::: {.slide title="Implementación de EM para una mezcla de gaussianas 1D en NumPy (cont.)"}

<!--en:a4fbb6b9-2-->
[Implementación en código]{.kicker}

<!--en:045782e9-->
El broadcasting de `x[:, None]` de forma `(n, 1)` con arrays de parámetros de forma `(K,)` evalúa la matriz de densidad conjunta `joint` de forma `(n, K)` en un solo paso; normalizar por filas produce `r` (paso E) y sumar por columnas produce `n_k` (paso M).

<!--en:50ac8a6a-->
::: {.slide title="Convergencia rápida desde una inicialización asimétrica"}

<!--en:cebd2814-->
[Trayectoria empírica]{.kicker}

<!--en:da7d1025-->
Partiendo de dos componentes de varianza unitaria con fuerte solapamiento centrados en $\mu = (-0.5, 0.5)$ y con pesos iguales $\pi = (0.5, 0.5)$, se ejecutan $30$ iteraciones de EM:

<!--en:7db0e148-->
- **Ascenso monótono:** La log-verosimilitud aumenta en aproximadamente $400$ nats (de $\approx -1{,}280$ a $\approx -860$), con casi toda la ganancia lograda en los primeros $6$ pasos.

<!--en:2d60c465-->
- **La información faltante gobierna la velocidad:** Cerca de un punto fijo, la tasa de convergencia lineal de EM es igual a $1 - I_{\mathrm{obs}}/I_{\mathrm{com}}$, la fracción de información de Fisher oculta por las etiquetas faltantes. Los clústeres bien separados ($I_{\mathrm{obs}} \approx I_{\mathrm{com}}$) convergen en unos pocos pasos.

<!--en:6eea4939-->
::: {.slide title="Problema 1: intercambio de etiquetas y trampas de simetría"}

<!--en:be1900bb-->
[Falta de identificabilidad y puntos de silla]{.kicker}

<!--en:0e9c1716-->
Permutar los $K$ índices de los componentes produce $K!$ máximos globales idénticos (*intercambio de etiquetas*). Mucho más peligroso es inicializar dos componentes de forma idéntica en $\mu = (0, 0)$ y $\sigma = (1, 1)$:

<!--en:1037ad2c-->
- **Responsabilidades bloqueadas:** Como ambos componentes empiezan siendo idénticos, reciben responsabilidades idénticas $r_{i1} = r_{i2} = 0.5$ en cada observación $x_i$, de modo que el paso M los actualiza siempre a exactamente la misma media y desviación estándar globales.

<!--en:f5a5af4d-->
- **Punto estacionario, no máximo:** EM queda atrapado en un punto de silla de una sola gaussiana, más de $100$ nats por debajo del ajuste de dos clústeres: exactamente la misma trampa de simetría que ocurre si las unidades ocultas de una capa de red neuronal se inicializan con pesos idénticos.

<!--en:7f65d636-->
::: {.slide title="Problema 2: verosimilitud no acotada y picos de varianza"}

<!--en:31bbd596-->
[Máximos globales degenerados]{.kicker}

<!--en:4726169b-->
- **Mecanismo de un pico de varianza:** Centrar el componente $2$ en un único punto ($\mu_2 = x_1$) y reducir $\sigma_2 = \epsilon \to 0$ hace que su densidad $\frac{1}{\sqrt{2\pi}\epsilon} \to \infty$ (igual que la NLL de la regresión heterocedástica cuando $\hat{y}_i = y_i$ y $\hat{\sigma}_i \to 0$).

<!--en:759883df-->
- **Solución práctica:** Imponer una cota inferior de varianza $\sigma_k^2 \ge \sigma_{\min}^2 > 0$ o colocar una distribución a priori gamma inversa sobre $\sigma_k^2$.

<!--en:73785b50-->
::: {.slide title="De EM exacto a los autocodificadores variacionales (VAE)"}

<!--en:b96fafd7-->
[Inferencia variacional amortizada]{.kicker}

<!--en:5fbc5ccd-->
- **Distribución a posteriori profunda intratable:** Cuando los códigos latentes continuos $z \in \mathbb{R}^d$ pasan por un decodificador profundo no lineal $p_{\boldsymbol{\theta}}(x \mid z)$, la distribución a posteriori exacta $p(z \mid x, \boldsymbol{\theta})$ no tiene forma cerrada.

<!--en:194cc345-->
- **Codificador amortizado $q_{\boldsymbol{\phi}}(z \mid x)$:** Una red neuronal predice $(\boldsymbol{\mu}_{\boldsymbol{\phi}}(x), \log\boldsymbol{\sigma}_{\boldsymbol{\phi}}(x))$ directamente a partir de $x$.

<!--en:e75730f9-->
- **SGD conjunto sobre la ELBO:** Reparametrizar $z = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ entrena $(\boldsymbol{\theta}, \boldsymbol{\phi})$ de forma conjunta mediante retropropagación a través de $\sum_i \mathcal{L}(q_{\boldsymbol{\phi}}(\cdot \mid x_i), \boldsymbol{\theta})$.

<!--en:5357bf55-->
::: {.slide title="Unificación de EM, VAE e inferencia variacional bayesiana"}

<!--en:c7a2ac3a-->
[Tres instancias de una misma cota]{.kicker}

<!--en:39d253d9-->
La descomposición $\log \text{Evidence} = \mathrm{ELBO}(q) + D_{\mathrm{KL}}(q \,\|\, \text{Posterior})$ unifica tres algoritmos fundamentales del aprendizaje estadístico y el modelado generativo profundo:

<!--en:045f7bb5-->
| Método | Variable no observada | Distribución variacional $q$ | Cómo se maximiza $\mathrm{ELBO}$ | ¿La brecha KL llega a $0$? |

<!--en:6d6f8fe1-->
| **Algoritmo EM** | Clúster discreto por ejemplo $z_i \in \{1,\dots,K\}$ | Distribución tabular exacta $q_i(z_i)$ por punto | Ascenso por coordenadas (pasos E y M en forma cerrada) | **Sí** ($q_i = p(z_i \mid x_i, \boldsymbol{\theta}^{(t)})$ tras cada paso E) |

<!--en:edbf40ca-->
| **Autocodificador variacional** | Código continuo por ejemplo $\mathbf{z}_i \in \mathbb{R}^d$ | Red codificadora amortizada $q_{\boldsymbol{\phi}}(\mathbf{z}_i \mid \mathbf{x}_i)$ | SGD conjunto sobre $(\boldsymbol{\theta}, \boldsymbol{\phi})$ mediante reparametrización | **No** (limitado por la capacidad de la familia del codificador) |

<!--en:b2661f87-->
| **VI bayesiana (§{sec_mdl-bayesian-computation})** | Parámetros globales del modelo $\boldsymbol{\theta} \in \mathbb{R}^p$ | Familia paramétrica $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$ (p. ej., gaussiana) | Ascenso por gradiente en $\mathcal{L}(\boldsymbol{\psi})$ sobre los parámetros variacionales $\boldsymbol{\psi}$ | **No** (minimiza la KL inversa $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\boldsymbol{\theta}\mid\mathcal{D}))$) |

<!--en:8830c36d-->
::: {.slide title="Repaso de conceptos: variables latentes, EM y la ELBO"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:7b469893-->
1. **Bonificación de entropía en la ELBO:** En $x = 0.5$, donde la distribución a posteriori verdadera es $(0.27, 0.73)$, ¿por qué una asignación dura $q = (0, 1)$ produce una brecha de la ELBO mayor ($0.31$ nats) que una conjetura indecisa de $50/50$ ($0.12$ nats)?

<!--en:e71a0fb5-->
2. **Límite de temperatura de EM en un GMM:** Si los $K$ componentes gaussianos tienen pesos de mezcla iguales $\pi_k = 1/K$ y una varianza fija compartida $\sigma^2$, ¿qué ocurre con las responsabilidades $r_{ik}$ del paso E y las medias $\mu_k$ del paso M cuando $\sigma^2 \to 0$?

<!--en:f99b0e5b-->
3. **Por qué EM duro puede reducir la verosimilitud:** Si un algoritmo sustituye el paso E por asignaciones duras $q_i(z) = \mathbf{1}\{z = k^*(x_i)\}$, sigue aumentando la ELBO de forma monótona. ¿Por qué puede disminuir la log-verosimilitud verdadera $\log P(X \mid \boldsymbol{\theta})$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:ea5990ad-->
1. La asignación dura coloca masa cero en el componente $1$ ($H(q) = 0$) e incurre en $D_{\mathrm{KL}} = 1 \cdot \log\frac{1}{0.73} = 0.31$ nats, mientras que la conjetura de $50/50$ conserva $H(q) = \log 2 = 0.69$ nats de entropía y queda más cerca de $(0.27, 0.73)$ en divergencia KL.

<!--en:68a459a1-->
2. Las responsabilidades $r_{ik} = \frac{\exp(-(x_i-\mu_k)^2/(2\sigma^2))}{\sum_j \exp(-(x_i-\mu_j)^2/(2\sigma^2))}$ forman una función softmax con temperatura $2\sigma^2$; cuando $\sigma^2 \to 0$, $r_{ik} \to 1$ para el centroide más cercano $\mu_k$, lo que reduce EM directamente a **K-means**.

<!--en:3b9017a6-->
3. Como una distribución dura $q_i$ nunca coincide con la distribución a posteriori blanda $p(z \mid x_i, \boldsymbol{\theta}^{(t)})$, la brecha KL $D_{\mathrm{KL}}(q_i \,\|\, p) > 0$ no se anula en $\boldsymbol{\theta}^{(t)}$, y se rompe la igualdad de tangencia $\mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X \mid \boldsymbol{\theta}^{(t)})$.

<!--en:082acb9f-->
::: {.slide title="Resumen: variables latentes, EM y la ELBO"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f932efc8-->
| Concepto | Forma matemática | Papel en el aprendizaje estadístico y profundo |

<!--en:be05e650-->
| **Log-verosimilitud marginal** | $\log p(x \mid \boldsymbol{\theta}) = \log \sum_z p(z \mid \boldsymbol{\theta})\,p(x \mid z, \boldsymbol{\theta})$ | La suma dentro de $\log$ acopla todos los parámetros e impide la MLE en forma cerrada |

<!--en:fbed4be2-->
| **Cota inferior de la evidencia** | $\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})] + H(q)$ | Devuelve $\log$ sobre la densidad conjunta mediante la desigualdad de Jensen |

<!--en:db6f7504-->
| **Identidad exacta de la brecha KL** | $\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$ | Muestra que $\mathcal{L} \le \log p$ en todo punto, con igualdad si y solo si $q$ es la distribución a posteriori verdadera |

<!--en:9be3cd47-->
| **Ascenso por coordenadas de EM** | Paso E: $q_i^{(t)} = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$; paso M: $\operatorname{argmax}_{\boldsymbol{\theta}} \sum_i \mathcal{L}$ | Aumenta $\log P(X \mid \boldsymbol{\theta})$ de forma monótona en cada iteración |

<!--en:863db697-->
| **Conteo blando en GMM** | $r_{ik} \propto \pi_k \mathcal{N}(x_i; \mu_k, \sigma_k^2)$; $\mu_k = \frac{1}{n_k}\sum_i r_{ik}x_i$ | Suaviza los estimadores del oráculo; se reduce a K-means cuando la varianza compartida $\sigma^2 \to 0$ |

<!--en:c0ba73e2-->
| **Problemas de EM** | Trampa de simetría ($\mu_1 = \mu_2$) y picos de varianza ($\sigma_k \to 0$) | Requiere reinicios aleatorios y cotas inferiores o distribuciones a priori sobre $\sigma_k^2$ |
