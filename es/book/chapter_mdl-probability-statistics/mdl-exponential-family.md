<!--en:8bc79012-->
# La familia exponencial

<!--en:2b826c43-->
La regresión lineal, la regresión logística y la regresión softmax minimizan cada una su propia función de pérdida. Sin embargo, al derivar esas pérdidas respecto a los pesos del modelo, las tres producen exactamente la misma regla de entrenamiento: la entrada multiplicada por la diferencia entre la predicción y la observación. Cuando tres deducciones en apariencia independientes convergen en una misma fórmula, suele haber una única estructura subyacente. El catálogo de la :numref:`sec_mdl-distributions`, donde la media y la varianza de cada distribución parecían exigir su propio truco algebraico ingenioso, apunta a la misma sospecha.

<!--en:87ff74cf-->
Consideremos la moneda que recorre este capítulo, que cayó en cara 9 veces en 13 lanzamientos. La estimación natural de su sesgo es $9/13\approx0.69$. Si ajustamos un modelo de regresión logística con solo un término de sesgo a esos mismos 13 lanzamientos, este llega a $9/13$ por una vía indirecta: su capa final calcula el logaritmo del cociente de probabilidades (en inglés, log-odds), $\log(9/4)\approx0.81$, y una sigmoide transforma ese número de nuevo en $9/13$. ¿Por qué dar este rodeo por el logaritmo del cociente de probabilidades en lugar de trabajar directamente con la probabilidad?

<!--en:eabb1d2a-->
Una sola idea explica ambos enigmas. Casi todas las distribuciones de nuestro catálogo pueden escribirse en una única forma canónica, en la que los parámetros intervienen únicamente a través de la exponencial de una combinación lineal de unos pocos estadísticos de los datos. Las distribuciones con esta estructura conforman la *familia exponencial* y, para una moneda, el parámetro que aparece en el exponente es precisamente el logaritmo del cociente de probabilidades. De forma notable, cuatro propiedades centrales se siguen únicamente de esta forma: la media y la varianza son las dos primeras derivadas de una sola función; la máxima verosimilitud se convierte en un problema de optimización convexa cuyo gradiente es siempre la predicción menos la observación; la función softmax surge automáticamente al modelar etiquetas de clase; y una distribución a priori de la misma forma se actualiza sumando recuentos.

<!--en:07fb0f7f-->
Para el aprendizaje profundo, la segunda propiedad es el resultado central y la primera es la que la demuestra (:numref:`subsec_mdl-moment-matching` y :numref:`subsec_mdl-glm`). Juntas indican qué función de pérdida emparejar con un nuevo tipo de etiqueta, como un recuento, y cuándo un ajuste por máxima verosimilitud carece por completo de solución finita, como ocurre cuando una moneda cae en cara en todos los lanzamientos. En una primera lectura pueden omitirse dos partes de esta sección: la deducción mediante entropía máxima (:numref:`subsec_mdl-max-entropy-derivation`), que explica de dónde proviene la forma exponencial, y las deducciones alternativas de la función softmax a partir de elecciones con ruido y de la física estadística.

<!--en:c1b046d8-->
## Una forma para muchas distribuciones

<!--en:2db131ca-->
Empecemos por la distribución más sencilla de nuestro catálogo, un único lanzamiento de moneda, y reescribámosla hasta que el logaritmo del cociente de probabilidades aparezca por sí solo. Ese pequeño desarrollo algebraico nos mostrará qué aspecto debe tener la forma general.

<!--en:3b52c6d0-->
### La distribución de Bernoulli en forma exponencial

<!--en:b576acb9-->
Una moneda con sesgo $p$ cae en cara ($x=1$) con probabilidad $p$ y en cruz ($x=0$) con probabilidad $1-p$. En la sección anterior escribimos ambos casos en una sola expresión, $p^x(1-p)^{1-x}$. Para ver cómo interactúan el resultado $x$ y el parámetro $p$, tomamos el logaritmo y agrupamos los términos que contienen $x$:

<!--en:b91082d3-->
Observemos con qué claridad se separan ambos papeles: el resultado interviene solo mediante $x$ multiplicado por el logaritmo del cociente de probabilidades $\log\frac{p}{1-p}$, mientras que el segundo término depende únicamente de $p$. Demos un nombre al logaritmo del cociente de probabilidades, $\eta=\log\frac{p}{1-p}$, y reescribamos el segundo término en función de $\eta$. Al despejar $p$ obtenemos $p=e^\eta/(1+e^\eta)$, de modo que $1-p=1/(1+e^\eta)$ y $\log(1-p)=-\log(1+e^\eta)$. Al aplicar la exponencial a ambos lados resulta

<!--en:1ef41930-->
La probabilidad de la moneda es ahora la exponencial de una función lineal de $x$, menos un término que no depende en absoluto de $x$. Ese segundo término es la constante de normalización: los dos pesos sin normalizar son $e^{0}=1$ y $e^\eta$, y suman $1+e^\eta$.

<!--en:f9561e8e-->
Tres ingredientes de esta expresión reaparecerán a lo largo de la sección. El *estadístico* $T(x)=x$ es la parte relevante del resultado. El *parámetro natural* $\eta$ lo multiplica; en la distribución de Bernoulli corresponde al logaritmo del cociente de probabilidades, también conocido como *logit*. Por último, la *función log-partición* $A(\eta)=\log(1+e^\eta)$ es el logaritmo de la constante de normalización, una función que quizá reconozca como *softplus*. Si leemos nuestra sustitución anterior en sentido inverso,

<!--en:0cc4b161-->
La sigmoide de la regresión logística no es, por tanto, más que la aplicación que lleva el parámetro natural de la moneda de vuelta a su media. Nadie tuvo que inventarla.

<!--en:4e89b38b-->
En nuestro ejemplo recurrente de la moneda, el sesgo empírico $9/13$ corresponde al parámetro natural

<!--en:42a0731c-->
y la sigmoide lo devuelve exactamente al valor original: $\operatorname{sigmoid}(\log\frac94)=\frac{9/4}{1+9/4}=\frac{9}{13}$. En breve veremos por qué $\hat\eta$ es el valor de máxima verosimilitud del logaritmo del cociente de probabilidades y qué indica la curvatura de la pérdida en torno a $\hat\eta$ sobre la incertidumbre de esa estimación.

<!--en:536cf90c-->
### Definición y miembros

<!--en:86e7a195-->
Nuestra reescritura de la distribución de Bernoulli tenía tres piezas: un estadístico de los datos, un parámetro que lo multiplica y una constante de normalización. Al generalizar a varios estadísticos a la vez y admitir un peso fijo, independiente de los parámetros, para cada resultado, obtenemos una única plantilla que abarca la mayor parte de nuestro catálogo.

<!--en:18de9a23-->
Una familia de distribuciones es una *familia exponencial* si su función de masa de probabilidad o de densidad puede escribirse como

<!--en:df4eb014-->
En esta forma, los datos y los parámetros interactúan solo a través del producto interno $\boldsymbol\eta^\top T(\mathbf x)$. La *medida base* $h(\mathbf x)\ge0$ asigna un peso fijo a cada resultado con independencia de los parámetros, y la región donde $h>0$ define el soporte de la distribución. Los *parámetros naturales* $\boldsymbol\eta\in\mathbb R^d$ son los parámetros ajustables, y los *estadísticos suficientes* $T(\mathbf x)\in\mathbb R^d$ son las características de los datos a las que multiplican. La *función log-partición* es el logaritmo de la constante de normalización,

<!--en:f677e5c1-->
con una integral para densidades continuas y una suma para $\mathbf x$ discreto. En términos sencillos, $A$ es la constante que hace que la :eqref:`eq_mdl-exp_family` integre o sume uno, y los parámetros naturales válidos son aquellos para los que $A(\boldsymbol\eta)$ es finita. La distribución de Bernoulli es el caso particular $h(x)=1$, $T(x)=x$ y $A(\eta)=\log(1+e^\eta)$.

<!--en:47709c82-->
¿Por qué se llaman *suficientes* las características $T(\mathbf x)$? Porque contienen todo lo que los datos pueden decirnos sobre $\boldsymbol\eta$. Para $n$ observaciones independientes, la verosimilitud conjunta se factoriza como

<!--en:9bd2ca60-->
Los parámetros solo interactúan con los datos a través de la suma $\sum_i T(\mathbf x_i)$. Dos conjuntos de datos cualesquiera con la misma suma producen verosimilitudes que solo difieren en un factor constante independiente de $\boldsymbol\eta$, por lo que arrojan las mismas estimaciones de los parámetros. En el caso de una moneda, esta suma es el número total de caras. Cualquier permutación de los 13 lanzamientos tiene la misma probabilidad bajo cualquier sesgo; por tanto, una vez que sabemos que salieron 9 caras, el orden en que aparecieron no aporta nada más sobre la moneda.

<!--en:146d02a0-->
Al comparar cada término con la :eqref:`eq_mdl-exp_family` identificamos enseguida los demás miembros de la familia. En una distribución de Poisson con tasa $\lambda$, la probabilidad de $k$ sucesos es $\frac{\lambda^k e^{-\lambda}}{k!}=\frac{1}{k!}\exp(k\log\lambda-\lambda)$, de donde leemos directamente $h(k)=1/k!$, $T(k)=k$, $\eta=\log\lambda$ y $A(\eta)=e^\eta=\lambda$. Una gaussiana con media y varianza desconocidas necesita dos estadísticos. Al desarrollar el cuadrado del exponente y agrupar los términos en $x$ y $x^2$ obtenemos

<!--en:ff94da24-->
así que $T(x)=(x,x^2)^\top$ y $h(x)=1/\sqrt{2\pi}$. El segundo parámetro natural debe ser estrictamente negativo: cuando $\eta_2<0$, el factor $e^{\eta_2 x^2}$ produce el rápido decaimiento de las colas de la gaussiana, mientras que para $\eta_2\ge0$ la integral de normalización de $A$ diverge. La :numref:`tab_mdl-exp-family-members` reúne estos y varios otros miembros habituales.

<!--en:cfaffde1-->
:Miembros de la familia exponencial. En cada fila, la probabilidad o densidad es $h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$; la binomial requiere un número fijo de ensayos $n$ y la de Laplace una ubicación fija $\mu$.

<!--en:a55d4b51-->
| distribución | $h(\mathbf x)$ | $T(\mathbf x)$ | $\boldsymbol\eta$ | $A(\boldsymbol\eta)$ |

<!--en:8db143d3-->
| Bernoulli($p$) | $1$ | $x$ | $\log\frac{p}{1-p}$ | $\log(1+e^\eta)$ |

<!--en:dc56212e-->
| Binomial($n,p$) | $\binom nx$ | $x$ | $\log\frac{p}{1-p}$ | $n\log(1+e^\eta)$ |

<!--en:21b7fc9d-->
| Poisson($\lambda$) | $1/k!$ | $k$ | $\log\lambda$ | $e^\eta$ |

<!--en:8c9ad817-->
| Categórica, $\mathbf y$ one-hot | $1$ | $\mathbf y$ | logits $\mathbf z$ | $\log\sum_k e^{z_k}$ |

<!--en:bbbfc8e0-->
| Exponencial($\lambda$) | $1$ para $x\ge0$ | $x$ | $-\lambda$ | $-\log(-\eta)$ |

<!--en:0ee9af8a-->
| Laplace($\mu,b$) | $1$ | $\lvert x-\mu\rvert$ | $-1/b$ | $\log(-2/\eta)$ |

<!--en:9ec2eb22-->
La fila categórica expresa las probabilidades de clase mediante los logits, lo que da lugar a la función softmax, cuyos orígenes exploramos en la :numref:`subsec_mdl-softmax-origins`. Hay otros dos miembros en dimensiones superiores: la gaussiana multivariante, con estadísticos suficientes $\mathbf x$ y $\mathbf x\mathbf x^\top$ y parámetros naturales $\boldsymbol\Sigma^{-1}\boldsymbol\mu$ y $-\frac12\boldsymbol\Sigma^{-1}$, y la multinomial con un número fijo de realizaciones. Conviene tener presente que la separación entre $h$, $\boldsymbol\eta$ y $T$ no es única. La única redundancia que importará más adelante está en la fila categórica: como los $K$ elementos de un vector one-hot siempre suman uno, uno de los $K$ logits es redundante (:numref:`subsec_mdl-moment-matching`).

<!--en:28675ccd-->
### Distribuciones fuera de la familia

<!--en:a3f2c92c-->
No todas las distribuciones encajan en la :eqref:`eq_mdl-exp_family`, y las dos excepciones clásicas fallan por motivos reveladoramente distintos.

<!--en:3051d62e-->
En primer lugar, consideremos la distribución uniforme $U(0,\theta)$, cuya densidad es $1/\theta$ en $[0,\theta]$ y cero fuera. Aquí el propio soporte se desplaza con el parámetro $\theta$. En cambio, toda familia exponencial tiene un soporte fijo, el conjunto donde $h>0$, porque el factor exponencial nunca se anula. Un soporte móvil cambia la estimación de raíz. Supongamos que observamos tres realizaciones aleatorias: $0.1$, $0.2$ y $0.9$. La verosimilitud es $\theta^{-3}$ siempre que $\theta\ge0.9$ y $0$ cuando $\theta<0.9$ (un $\theta$ menor jamás habría podido generar $0.9$), por lo que el estimador de máxima verosimilitud es el máximo muestral, $\hat\theta=\max_i x_i=0.9$.

<!--en:01d0b203-->
Dentro de una familia exponencial, como demostraremos en breve, la máxima verosimilitud iguala siempre la media del estadístico suficiente según el modelo con su promedio muestral. Aplicar esa receta aquí iguala la media $\theta/2$ a $\bar x=0.4$, lo que da $\theta=0.8$, un valor bajo el cual la realización observada $0.9$ resulta imposible. Dado que la verosimilitud uniforme depende de los datos a través de su máximo y no de una suma, la maquinaria de esta sección no se aplica. El ejercicio :exref:`ex_mdl-maximum-likelihood-moving-support` de la :numref:`sec_mdl-maximum_likelihood` compara cómo se comportan estos dos estimadores al crecer el tamaño de la muestra.

<!--en:5d7dce8a-->
Las distribuciones de colas pesadas quedan fuera de la familia por una segunda razón. La distribución *$t$ de Student* surge al tomar una gaussiana cuya precisión $1/\sigma^2$ es a su vez aleatoria; promediar sobre esa precisión sustituye las colas $e^{-x^2}$ de decaimiento rápido por colas polinómicas (el ejercicio :exref:`ex_mdl-distributions-student-t` deduce su densidad). Con escala unitaria y $\nu$ grados de libertad, la verosimilitud de $n$ observaciones es un producto de factores $\bigl(1+(x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ que no puede comprimirse en ningún número fijo de sumas de los datos. De hecho, un teorema clásico de Pitman, Koopman y Darmois establece que, entre las familias regulares con soporte fijo, solo las familias exponenciales poseen un estadístico suficiente de dimensión fija :cite:`Darmois.1935,Koopman.1936,Pitman.1936`.

<!--en:4faaf7be-->
Como consecuencia práctica, la convexidad de la log-verosimilitud negativa, que demostraremos para toda familia exponencial, puede perderse fuera de ella. En una distribución $t$ de Student, cuando los datos se agrupan en dos clústeres bien separados, la log-verosimilitud negativa respecto a la ubicación $\mu$ desarrolla un mínimo local distinto cerca de cada clúster.

<!--en:d5404ca4-->
## Entropía máxima

<!--en:af6bb889-->
Hasta ahora, la forma exponencial ha aparecido al reescribir distribuciones
conocidas. Una pregunta más profunda es de dónde surge esta forma en primer
lugar. Supongamos que lo único que sabemos sobre una cantidad aleatoria es el
valor medio de unos pocos estadísticos suyos. ¿Qué distribución deberíamos
elegir? Sorprendentemente, la distribución que no presupone nada más allá de
esas medias siempre pertenece a la familia exponencial.

<!--en:7663b62d-->
### La entropía y un dado cargado

<!--en:a73fb297-->
Para precisar qué significa «no presuponer nada más allá de las medias»,
necesitamos una forma de medir cuán dispersa, o poco comprometida, es una
distribución. Para una distribución $p=(p_1,\dots,p_K)$ sobre un conjunto
finito, la *entropía* es

<!--en:1e129d82-->
medida en nats, con la convención $0\log0=0$. Cada término pondera la sorpresa
$-\log p_k$ del resultado $k$ por su probabilidad, de modo que la entropía es
la sorpresa media. Un dado equilibrado de seis caras asigna a cada cara una
sorpresa de $\log6$, lo que da una entropía de $\log6\approx1.79$ nats. Un
dado que siempre cae en seis no depara sorpresa alguna y tiene entropía $0$.
Entre todas las distribuciones sobre $K$ resultados, la distribución uniforme
alcanza la mayor entropía posible, $\log K$, un hecho que demostraremos en un
momento.

<!--en:e3ee0141-->
E. T. Jaynes planteó el problema mediante un acertijo concreto
:cite:`Jaynes.1957`. Supongamos que alguien nos dice que un dado de seis caras
tiene una media de $4.5$ en lugar de $3.5$, y nada más. Muchas distribuciones
sobre $\{1,\dots,6\}$ tienen media $4.5$. Asignar probabilidad $1/2$ al $3$ y
$1/2$ al $6$ es una de ellas, pero afirma tajantemente que $1$, $2$, $4$ y $5$
nunca pueden salir, una afirmación sin respaldo alguno en lo que se nos dijo.
Su entropía es de apenas $\log2\approx0.69$.

<!--en:5f173b7d-->
El *principio de entropía máxima* de Jaynes selecciona, entre todas las
distribuciones que reproducen las medias conocidas, la que tiene mayor
entropía, es decir, la elección menos comprometida acorde con nuestro
conocimiento. Enunciemos la respuesta antes de demostrarla. El único
maximizador es una *inclinación exponencial* (en inglés, exponential tilt) de
la distribución uniforme,

<!--en:115b6a04-->
con $\eta$ ajustado para que la media sea igual a $4.5$. La distribución
concentrada en treses y seises cedió $\log6-\log2\approx1.10$ de los $1.79$
nats del dado equilibrado para alcanzar esa media. Antes de ejecutar el código
siguiente, deténgase e intente adivinar cuánta entropía debe ceder la
inclinación exponencial. Como la media de la inclinación crece de forma
monótona con $\eta$, una simple bisección encuentra el valor exacto de $\eta$.

<!--en:9396c2f1-->
La distribución resultante es geométrica a lo largo de las caras: cada cara es
$e^{0.371}\approx1.45$ veces más probable que la cara inmediatamente inferior.
Su entropía es de $1.61$ nats, con lo que cede solo $0.18$ nats respecto al
dado equilibrado, y al fijar $\eta=0$ se recupera el dado equilibrado. La
:numref:`fig_mdl-prob-maxent-die` compara las inclinaciones exponenciales para
tres medias requeridas distintas.

<!--en:729f115b-->
![Distribuciones de entropía máxima de un dado cuya tirada media se fija en $3.5$, $4.5$ y $5.5$ (triángulos negros). Cada una es una inclinación exponencial $p_k\propto e^{\eta k}$ de la distribución uniforme; al aumentar la media requerida, la inclinación $\eta$ crece y la entropía $H$ disminuye.](../img/mdl-prob-maxent-die.svg)

<!--en:6460058c-->
Observemos que esta inclinación ya tiene la forma de la familia exponencial de
la :eqref:`eq_mdl-exp_family`, con $h\equiv1$ sobre las seis caras,
estadístico $T(k)=k$ y parámetro natural $\eta$. Fijar la media de un
estadístico y maximizar la entropía nos llevó directamente a la exponencial de
un múltiplo de ese estadístico. Esto no es una casualidad del dado.

<!--en:b412bcee-->
### La proposición de entropía máxima

<!--en:3b915aec-->
Para enunciar el teorema general, necesitamos una pequeña extensión de la
entropía, ya que algunos espacios de resultados llevan pesos de referencia
naturales. Para una distribución $q$ y una medida base $h$, la *entropía
relativa a* $h$ es

<!--en:8b1b8fd5-->
para resultados discretos, con una integral en lugar de la suma para
densidades continuas. Al fijar $h\equiv1$ se recupera la entropía ordinaria
definida antes.

<!--en:cd9c22a7-->
La demostración compara cualquier distribución candidata $q$ directamente con
un miembro $p$ de la familia exponencial. Dadas dos distribuciones $p$ y $q$
en el mismo espacio, con $p(\mathbf x)>0$ dondequiera que $q(\mathbf x)>0$, la
*divergencia de Kullback-Leibler* de $q$ respecto a $p$ es
$D_{\textrm{KL}}(q\|p)=\sum q\log(q/p)$ sumada sobre los resultados con $q>0$,
o la integral correspondiente para densidades :cite:`Cover.Thomas.1999`. La
:numref:`sec_mdl-information_theory` estudia la entropía y esta divergencia en
profundidad. Lo único que necesitamos aquí es un hecho elemental, demostrado
con una sola recta tangente: como el logaritmo es cóncavo, $\log u\le u-1$
para todo $u>0$, con igualdad solo en $u=1$
(:numref:`fig_mdl-prob-gibbs-tangent`).

<!--en:5256800a-->
![La cota de la recta tangente $\log u\le u-1$. El logaritmo cóncavo (azul) queda por debajo de su tangente en $u=1$ (naranja) para todo $u>0$ y la toca solo en ese punto.](../img/mdl-prob-gibbs-tangent.svg)

<!--en:d3831096-->
**Lema (desigualdad de Gibbs).** *La divergencia de Kullback-Leibler nunca es
negativa,*

<!--en:3ad9ecc7-->
*con igualdad si y solo si $q=p$.*

<!--en:006d5240-->
**Demostración.** Aplicamos la cota de la recta tangente $\log u \le u-1$ con
$u=p(\mathbf x)/q(\mathbf x)$ y sumamos sobre todos los resultados con
$q(\mathbf x)>0$:

<!--en:1831a734-->
La igualdad en la primera desigualdad exige $p=q$ dondequiera que $q>0$. Eso
obliga a que $\sum_{q>0}p=1$, por lo que a $p$ no le queda masa de probabilidad
fuera del soporte de $q$, y por tanto $p=q$ en todas partes. $\blacksquare$

<!--en:3094e2ff-->
**Proposición (entropía máxima).** *Sea
$p(\mathbf x)=h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$
un miembro de una familia exponencial, y sea $q$ cualquier distribución (con
densidad, en el caso continuo) que se anule dondequiera que $h$ se anule,
tenga un estadístico medio finito $\mathbb{E}_q[T(\mathbf x)]$ y coincida con
$p$ en esa media: $\mathbb{E}_q[T(\mathbf x)]=\mathbb{E}_p[T(\mathbf x)]$.
Entonces $H_h[q]\le H_h[p]$, con igualdad si y solo si $q=p$.*

<!--en:34e90e8d-->
**Demostración.** Separamos el logaritmo en $H_h[q]$ insertando $p$:
$\log\frac qh=\log\frac qp+\log\frac ph$. El primer término produce
$-D_{\textrm{KL}}(q\|p)\le0$ por la desigualdad de Gibbs, que se aplica porque
$p>0$ dondequiera que $h>0$. El segundo término es lineal en el estadístico
suficiente, $\log\frac ph=\boldsymbol\eta^\top T-A(\boldsymbol\eta)$, por lo
que $q$ interviene solo a través de su media de $T$:

<!--en:f1011b40-->
La igualdad intermedia usa la restricción sobre la media, y la última repite
el mismo cálculo con $p$ en lugar de $q$. Al combinar ambos términos se
obtiene $H_h[q]=H_h[p]-D_{\textrm{KL}}(q\|p)\le H_h[p]$, con igualdad solo
cuando $q=p$. $\blacksquare$

<!--en:998eab3a-->
El paso clave es el segundo: como $\log(p/h)$ es lineal en $T$, el término
cruzado depende de $q$ únicamente a través de $\mathbb{E}_q[T]$, que la
restricción mantiene fija. En palabras sencillas, *siempre que un miembro de
la familia exponencial satisfaga las restricciones de media, es la única
distribución de mayor entropía entre todas las que las satisfacen*.
Sorprendentemente, no hacen falta multiplicadores de Lagrange, y la
demostración certifica un máximo global en lugar de un mero punto
estacionario.

<!--en:f0f1a02a-->
Para el dado cargado, la inclinación con $\eta\approx0.371$ pertenece a la
familia con $h\equiv1$ y $T(k)=k$ y tiene media $4.5$, por lo que es el único
maximizador. Tres distribuciones conocidas se siguen de inmediato como
corolarios:

<!--en:3798277c-->
* *Sin restricción* ($T\equiv0$): toda $q$ es admisible y el maximizador es
  $p\propto h$, siempre que $h$ tenga suma finita. Sobre un conjunto finito
  con $h\equiv1$, esta es la distribución uniforme con entropía $\log K$; el
  dado equilibrado es el caso $K=6$.

<!--en:374039aa-->
* *Media y varianza en $\mathbb R$*: con $T(x)=(x,x^2)$ y $h$ constante, el
  maximizador es la distribución gaussiana. Como una $h$ constante desplaza
  $H_h$ en una constante fija, la gaussiana tiene la mayor entropía entre
  todas las densidades con una media y una varianza prescritas.

<!--en:cedb4cf7-->
* *Media sobre los recuentos* $\{0,1,2,\dots\}$ con $T(k)=k$: al tomar
  $h(k)=1/k!$, el maximizador de $H_h$ con media $m$ es la distribución de
  Poisson con tasa $\lambda=m$, mientras que tomar $h\equiv1$ produce la
  distribución geométrica $p_k=(1-r)r^k$ con $r=m/(1+m)$. La medida base
  decide qué distribución surge, como se explora en el ejercicio
  :exref:`ex_mdl-distributions-max-entropy-integers`.

<!--en:4477359b-->
Tengamos cuidado de no omitir la hipótesis de que algún miembro de la familia
cumple las restricciones. Supongamos que fijamos solo la media $m$ en todo
$\mathbb R$, con $h\equiv1$. La densidad candidata $e^{\eta x}$ no es
integrable en $\mathbb R$ para ningún $\eta$, de modo que no existe ningún
miembro. Tampoco existe maximizador alguno: la gaussiana $\mathcal N(m,s^2)$
tiene media $m$ y entropía $\frac12\log(2\pi e s^2)$, que crece sin cota
cuando $s\to\infty$.

<!--en:a2e4d3cd-->
## La función log-partición

<!--en:6a878855-->
En el catálogo de la :numref:`sec_mdl-distributions`, cada media y cada
varianza parecían exigir su propio truco: $X^2=X$ para la distribución de
Bernoulli, una suma de lanzamientos independientes para la binomial, un
desplazamiento de índices en la serie para la de Poisson e integración por
partes para la gaussiana. Dentro de la familia exponencial, todos esos cálculos
se reducen a una sola operación: derivar la función log-partición $A$. La
primera derivada da la media, la segunda da la varianza y esa misma función
gobierna la máxima verosimilitud.

<!--en:b49a1e74-->
### La propiedad de los momentos

<!--en:2e519c27-->
Recordemos que $A(\boldsymbol\eta)$ es el logaritmo de una integral o de una
suma de exponenciales $\exp(\boldsymbol\eta^\top T(\mathbf x))$. Al derivar
ese logaritmo baja un factor $T(\mathbf x)$ ponderado por la probabilidad de
$\mathbf x$, lo cual es precisamente la esperanza de $T$.

<!--en:7bd98881-->
**Proposición (media de los estadísticos suficientes).** *Para una distribución
de la familia exponencial dada por la :eqref:`eq_mdl-exp_family`,*

<!--en:d509ff8f-->
**Demostración.** Derivamos la :eqref:`eq_mdl-log_partition` bajo el signo
integral. Este intercambio está justificado en el interior del conjunto de
parámetros naturales donde $A(\boldsymbol\eta)<\infty$ :cite:`Folland.1999`;
dicho conjunto es convexo (por la desigualdad de Hölder) y en adelante tomamos
$\boldsymbol\eta$ en su interior. Si escribimos
$Z(\boldsymbol\eta)=e^{A(\boldsymbol\eta)}=\int h(\mathbf x)e^{\boldsymbol\eta^\top T(\mathbf x)}d\mathbf x$,
la regla de la cadena da $\nabla A = (\nabla Z)/Z$, donde

<!--en:88381bad-->
Al dividir entre $Z=e^{A}$, el factor $e^{-A}$ entra en la integral y completa
la densidad de la :eqref:`eq_mdl-exp_family`:

<!--en:86caf876-->
Al derivar $\nabla A=(\nabla Z)/Z$ por segunda vez, bajo el mismo intercambio,
se obtiene la matriz de covarianza de los estadísticos suficientes:

<!--en:7d832733-->
En resumen, la pendiente de $A$ es la media de $T$, y su curvatura es la
covarianza de $T$. Como toda matriz de covarianza es semidefinida positiva
($\mathbf v^\top\textrm{Cov}(T)\mathbf v=\textrm{Var}(\mathbf v^\top T)\ge0$
para todo $\mathbf v$; :numref:`subsec_mdl-psd`), la función log-partición $A$
es siempre convexa.

<!--en:81ac625a-->
Comprobémoslo con dos ejemplos conocidos. Para la moneda,
$A(\eta)=\log(1+e^\eta)$ da $A'(\eta)=\operatorname{sigmoid}(\eta)=p$, la media
de Bernoulli, y
$A''(\eta)=\operatorname{sigmoid}(\eta)\bigl(1-\operatorname{sigmoid}(\eta)\bigr)=p(1-p)$,
su varianza. En $\hat\eta=\log\frac94$, estos valores son $9/13\approx0.692$ y
$\frac{9}{13}\cdot\frac{4}{13}=\frac{36}{169}\approx0.213$. Para la
distribución de Poisson, $A(\eta)=e^\eta$ es su propia derivada, de modo que en
$\lambda=4$ ($\eta=\log4$) tanto $A'$ como $A''$ valen $4$. Como los momentos
no son más que derivadas, la diferenciación automática los calcula directamente
para cualquier $A$ que podamos escribir en código. Verifiquemos ambos casos.

<!--en:1682f1da-->
Ambas derivadas coinciden con la media y la varianza analíticas en los cuatro
dígitos impresos. Observemos cómo la conocida igualdad entre la media y la
varianza de la distribución de Poisson, que exigía un cálculo con series de
potencias en el catálogo, se reduce ahora a una sola línea: $A=A'=A''$ para
$A(\eta)=e^\eta$.

<!--en:3d6bc368-->
### La máxima verosimilitud como igualación de momentos

<!--en:ef636d4f-->
La propiedad de los momentos convierte la máxima verosimilitud en una condición
muy limpia sobre las esperanzas: el modelo ajustado debe reproducir el promedio
muestral de los estadísticos suficientes. Dadas unas observaciones
independientes $\mathbf x_1,\dots,\mathbf x_n$, al tomar el logaritmo negativo
del producto de las verosimilitudes de la :eqref:`eq_mdl-exp_family` obtenemos

<!--en:bc1d398e-->
Aquí los datos intervienen únicamente a través de la suma
$\sum_{i=1}^n T(\mathbf x_i)$. Como $A$ es convexa y el segundo término es
lineal en $\boldsymbol\eta$, la log-verosimilitud negativa es convexa en
$\boldsymbol\eta$. Al igualar su gradiente a cero y aplicar la propiedad de los
momentos de la :eqref:`eq_mdl-exp_family_moment` se obtiene

<!--en:a9492f94-->
Por tanto, la máxima verosimilitud iguala el estadístico suficiente esperado
del modelo a su promedio muestral observado, un principio llamado *igualación
de momentos* (en inglés, moment matching). Además, como la función objetivo es
convexa, cualquier solución de esta ecuación es automáticamente un minimizador
global.

<!--en:e8072e76-->
Veamos qué resultado da esto para la moneda con 9 caras en 13 lanzamientos. Su
log-verosimilitud negativa es $13A(\eta)-9\eta=13\log(1+e^\eta)-9\eta$. La
derivada $13\operatorname{sigmoid}(\eta)-9$ se anula exactamente donde
$\operatorname{sigmoid}(\hat\eta)=9/13$, lo que da
$\hat\eta=\log\frac94\approx0.811$. En este mínimo, la pérdida es igual a

<!--en:80f9bd29-->
que equivale a 13 veces la entropía de una moneda con sesgo $9/13$, es decir,
$-\frac9{13}\log\frac9{13}-\frac4{13}\log\frac4{13}\approx0.617$. En el óptimo,
la pérdida media por lanzamiento coincide con la entropía de la moneda
ajustada.

<!--en:87945294-->
Esta identidad se cumple para toda familia exponencial con $h\equiv1$: la
log-verosimilitud negativa media en $\hat{\boldsymbol\eta}$ es
$A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\bar T$, mientras que la
entropía de la distribución ajustada es
$A(\hat{\boldsymbol\eta})-\hat{\boldsymbol\eta}^\top\nabla A(\hat{\boldsymbol\eta})$.
Como $\nabla A(\hat{\boldsymbol\eta})=\bar T$, ambos valores coinciden.

<!--en:f459688d-->
La segunda derivada de la pérdida en el mínimo es
$13A''(\hat\eta)=13\cdot\frac{36}{169}=\frac{36}{13}\approx2.77$. Una curvatura
grande indica que la pérdida crece con rapidez al alejarse de $\hat\eta$, lo
que acota con precisión el logaritmo del cociente de probabilidades. Trece
lanzamientos dejan bastante margen: desplazarse $1/\sqrt{2.77}\approx0.60$
respecto a $\hat\eta\approx0.81$ solo aumenta la pérdida en alrededor de medio
nat. La :numref:`sec_mdl-maximum_likelihood` identifica esta curvatura como la
información de Fisher y la convierte en una barra de error. La
:numref:`fig_mdl-prob-log-partition` ilustra tanto la tangente de $A$ en
$\hat\eta$ como la forma de la log-verosimilitud negativa.

<!--en:1b322e5c-->
![Izquierda: la función log-partición de Bernoulli $A(\eta)=\log(1+e^\eta)$ con sus asíntotas y su tangente en $\hat\eta=\log(9/4)$, cuya pendiente es la media $9/13$. Derecha: la log-verosimilitud negativa $13A(\eta)-x\eta$ para $x=9$ caras en 13 lanzamientos, con su mínimo en $\hat\eta$, y para $x=13$ caras, que decrece para todo $\eta$ y no tiene minimizador finito.](../img/mdl-prob-log-partition.svg)

<!--en:d41a3653-->
Conviene hacer una salvedad importante: la ecuación de igualación de momentos
$\nabla A(\hat{\boldsymbol\eta})=\bar T$ tiene solución solo si $\bar T$ es una
media que algún miembro de la familia puede alcanzar realmente. Para una moneda
de Bernoulli, las medias alcanzables son $\operatorname{sigmoid}(\eta)$ con
$\eta$ real, es decir, el intervalo abierto $(0,1)$. Si los 13 lanzamientos
salen cara, entonces $\bar T=1$ queda en la frontera y no es alcanzable. La
log-verosimilitud negativa pasa a ser
$13A(\eta)-13\eta=13\log(1+e^{-\eta})$, que decrece de forma monótona para todo
$\eta$: vale $9.01$ en $\eta=0$, $0.087$ en $\eta=5$ y $0.0006$ en $\eta=10$.
Se acerca a $0$ sin alcanzarlo nunca, de modo que no existe un minimizador
finito; la probabilidad ajustada tiende a $1$ cuando $\hat\eta\to\infty$.

<!--en:109e606c-->
La regresión logística se topa con el mismo obstáculo siempre que un hiperplano
separa las dos clases en el conjunto de entrenamiento: la pérdida sigue
disminuyendo a medida que crecen los pesos, lo que los empuja hacia el
infinito. Añadir una distribución a priori sobre los parámetros (que
introduciremos al final de esta sección) o emplear decaimiento de pesos
restablece un óptimo finito; el ejercicio
:exref:`ex_mdl-maximum-likelihood-small-samples-boundary` de la
:numref:`sec_mdl-maximum_likelihood` desarrolla los detalles.

<!--en:73696a36-->
Cuando existe un minimizador, es único siempre que la log-verosimilitud
negativa sea estrictamente convexa. Esto ocurre si $\textrm{Cov}(T)$ es
definida positiva, lo que significa que ninguna combinación lineal no trivial
de los estadísticos suficientes es constante en todo el soporte. Una
parametrización así se denomina *minimal*. La distribución categórica
parametrizada con los $K$ logits no es minimal: las $K$ coordenadas one-hot
siempre suman uno, por lo que sumar la misma constante a todos los logits deja
intactas todas las probabilidades. En consecuencia, su log-verosimilitud
negativa es plana en la dirección $\mathbf 1$ y sus minimizadores forman una
recta en lugar de un punto. Las bibliotecas de aprendizaje profundo conservan
igualmente los $K$ logits y aprovechan esta invariancia ante desplazamientos
para restar el mayor logit antes de exponenciar y ganar estabilidad numérica
(:numref:`sec_softmax_concise`).

<!--en:88369871-->
### Modelos lineales generalizados

<!--en:ea490941-->
Los modelos de aprendizaje supervisado predicen una distribución condicional
sobre una etiqueta $y$ dada una entrada $\mathbf x$. Un *modelo lineal
generalizado* elige esa distribución dentro de una familia exponencial dada por
la :eqref:`eq_mdl-exp_family` e introduce la entrada mediante una
transformación lineal $\mathbf W^\top\mathbf x$ (donde cualquier término de
sesgo se absorbe en una característica constante). La elección más limpia
iguala directamente esta transformación lineal al parámetro natural,
$\boldsymbol\eta = \mathbf W^\top\mathbf x$, un emparejamiento conocido como
*enlace canónico* (en inglés, canonical link). Si escribimos
$\boldsymbol\mu(\mathbf x) = \nabla A(\boldsymbol\eta) = \mathbb{E}[T(y)\mid\mathbf x]$
para la media del estadístico suficiente predicha por el modelo, la
log-verosimilitud negativa de un solo ejemplo es
$A(\boldsymbol\eta) - \boldsymbol\eta^\top T(y) - \log h(y)$. Por la propiedad
de los momentos de la :eqref:`eq_mdl-exp_family_moment`, su gradiente respecto
a $\boldsymbol\eta$ es $\boldsymbol\mu(\mathbf x) - T(y)$. Al aplicar la regla
de la cadena a través de $\boldsymbol\eta = \mathbf W^\top\mathbf x$ se obtiene
de inmediato

<!--en:e085ef9d-->
Sea cual sea la familia exponencial, el gradiente es siempre la entrada
multiplicada por el error de predicción: la media predicha menos el estadístico
observado. Con la propiedad de los momentos en la mano, el misterio del
comienzo de esta sección se resuelve en dos líneas. Además, la pérdida es
convexa en $\mathbf W$, ya que compone la función convexa $A$ con una función
lineal de $\mathbf W$ y suma un término lineal. Este gradiente tan limpio
corresponde específicamente al enlace canónico: el modelo probit de la
:numref:`subsec_mdl-softmax-origins` introduce la misma puntuación lineal en
una función de distribución acumulada gaussiana y su gradiente adquiere un
factor adicional que varía con la predicción. Basta con cambiar la familia
exponencial para obtener cuatro modelos conocidos:

<!--en:8675ed42-->
| etiqueta $y$ | familia | $T(y)$ | media $\boldsymbol\mu(\mathbf x)$ | modelo |

<!--en:7c7f0de8-->
| número real | gaussiana, varianza 1 | $y$ | $\eta$ | regresión lineal |

<!--en:01e50342-->
| sí o no | Bernoulli | $y \in \{0, 1\}$ | $\operatorname{sigmoid}(\eta)$ | regresión logística |

<!--en:a24cb1ac-->
| una de $K$ clases | categórica | $\mathbf y$ one-hot | $\mathrm{softmax}(\boldsymbol\eta)$ | regresión softmax |

<!--en:a99e5965-->
| recuento | Poisson | $y$ | $e^{\eta}$ | regresión de Poisson |

<!--en:6e359d6e-->
Para ver la regla en una etiqueta menos habitual, consideremos un modelo de
Poisson para datos de recuento. Si el modelo predice una media $e^\eta=3$ para
una entrada y el recuento observado es $y=5$, entonces el gradiente de la
pérdida respecto a $\eta$ es $3-5=-2$. Por tanto, un paso de descenso de
gradiente aumenta $\eta$ y empuja la media predicha hacia arriba, en dirección
a $5$.

<!--en:03db5103-->
En la primera fila, fijar la varianza gaussiana en $1$ traslada el término
cuadrático $e^{-y^2/2}$ a la medida base $h(y)$, de modo que la
log-verosimilitud negativa se reduce a la pérdida cuadrática de la
:numref:`sec_linear_regression` salvo una constante aditiva. Una red neuronal
profunda mantiene intacta esta capa final (una transformación lineal hacia los
parámetros naturales seguida de la log-verosimilitud negativa de la familia),
pero sustituye la entrada original $\mathbf x$ por representaciones aprendidas.
Aunque la pérdida global deja de ser convexa respecto a los pesos de la red, su
gradiente respecto a los parámetros naturales en la capa de salida sigue siendo
la predicción menos la observación :cite:`Bishop.2006`.

<!--en:33ee911f-->
## Orígenes de la función softmax

<!--en:5b50a897-->
A lo largo del texto principal, los clasificadores convierten un vector de $K$
logits $\mathbf z$ en probabilidades de clase mediante la función *softmax*,

<!--en:5393518e-->
Acabamos de ver surgir esta aplicación en la fila de la distribución categórica
de las tablas de la familia exponencial. Posee propiedades deseables evidentes:
cada probabilidad aumenta con su propio logit, y todas las probabilidades son
positivas y suman uno. Sin embargo, muchas otras aplicaciones comparten esas
propiedades; normalizar $\log(1+e^{z_k})$ en lugar de $e^{z_k}$, por ejemplo,
también produce probabilidades positivas que preservan la ordenación de los
logits. Lo que distingue a la función softmax es que las diferencias entre
logits son el logaritmo del cociente de probabilidades:
$z_i-z_j=\log(p_i/p_j)$. Resulta notable que tres argumentos independientes
provenientes de tres campos distintos converjan en esta misma fórmula: un
modelo de elecciones humanas con ruido, la distribución de Boltzmann de la
física estadística y la familia exponencial. El tercero es el más breve y es el
único en el que se apoya el resto de esta sección.

<!--en:a1f7832c-->
### Elecciones con ruido y ruido de Gumbel

<!--en:a7bad269-->
El primer argumento modela cómo se generan las etiquetas discretas en primer
lugar. Imaginemos a alguien que toma una decisión, como una persona que elige
un producto en una tienda o quien etiqueta una imagen, que asigna a cada opción
$k$ una puntuación subyacente $z_k$ pero comete errores ocasionales. Una forma
natural de modelar la selección con ruido consiste en añadir ruido aleatorio
independiente $\epsilon_k$ a cada puntuación y elegir la opción con la mayor
puntuación perturbada:

<!--en:2e74d1c1-->
Según este modelo, la probabilidad de la clase $k$ es la probabilidad de que la
opción $k$ gane la competencia con ruido, por lo que su fórmula queda
determinada por la distribución del ruido. El ruido gaussiano es lo primero que
suele probarse. Con dos opciones y $\epsilon_k\sim\mathcal N(0,s^2)$, la opción
1 gana siempre que $\epsilon_2-\epsilon_1<z_1-z_2$. Como la diferencia
$\epsilon_2-\epsilon_1$ también es gaussiana con varianza $2s^2$, la
probabilidad de victoria es

<!--en:adcf4f10-->
donde $\Phi$ denota la función de distribución acumulada (CDF) gaussiana
estándar (y $\phi$ su densidad). Este es el modelo *probit*: la probabilidad de
elección depende únicamente de la diferencia de puntuaciones, medida en
unidades de la escala del ruido.

<!--en:27834be4-->
Lamentablemente, el modelo probit pierde su forma cerrada en cuanto hay más de
dos opciones. La probabilidad de que la opción $k$ supere a sus $K-1$ rivales
se convierte en la integral de un producto de $K-1$ CDF gaussianas, que carece
de fórmula elemental y tendría que integrarse numéricamente, junto con su
gradiente, para cada ejemplo de entrenamiento en cada paso.

<!--en:55934ac7-->
Cambiar del ruido gaussiano al ruido de Gumbel elimina esa integral por
completo. La distribución de *Gumbel* estándar tiene la CDF
$G(x)=\exp(-e^{-x})$. Surge de forma natural en la teoría de valores extremos
como la distribución límite del máximo, convenientemente desplazado y escalado,
de muchas realizaciones aleatorias independientes procedentes de una cola de
decaimiento exponencial, como una distribución gaussiana o exponencial
:cite:`Gumbel.1954`, y :citet:`McFadden.1974` la introdujo para modelar la
elección económica.

<!--en:cabb008d-->
**Proposición (el ruido de Gumbel da lugar a la función softmax).** *Si
$\epsilon_1,\dots,\epsilon_K$ son variables aleatorias de Gumbel estándar
independientes, entonces el argmax con ruido sigue la distribución softmax,*

<!--en:a2153339-->
**Demostración.** Sea $S=\sum_j e^{z_j}$. Cada puntuación perturbada
$z_j+\epsilon_j$ tiene la CDF $G(t-z_j)=\exp(-e^{z_j}e^{-t})$. Bajo la
condición de que la opción $k$ alcance una puntuación $t=z_k+\epsilon_k$, la
independencia implica que las otras $K-1$ opciones quedan por debajo de $t$ con
probabilidad
$\prod_{j\ne k}\exp(-e^{z_j}e^{-t})=\exp\bigl(-(S-e^{z_k})e^{-t}\bigr)$. Al
multiplicar por la densidad $e^{z_k}e^{-t}\exp(-e^{z_k}e^{-t})$ de
$t=z_k+\epsilon_k$, integrar respecto a $t$ y sustituir $v=e^{-t}$, obtenemos

<!--en:b1ca4a39-->
El cálculo funciona porque el producto de varias CDF de Gumbel sigue siendo una
CDF de Gumbel. Entre las $K$ opciones, la puntuación máxima satisface
$P\bigl(\max_j(z_j+\epsilon_j)\le t\bigr)=\exp(-Se^{-t})=G(t-\log S)$, lo que
significa que la puntuación ganadora es una variable de Gumbel estándar
desplazada por el log-sum-exp $\log\sum_j e^{z_j}$. Visto así, el log-sum-exp
actúa como un máximo suave de los logits, y su gradiente, la función softmax,
da la probabilidad de que cada opción alcance ese máximo. El ejercicio
:exref:`ex_mdl-distributions-exponential-races` ofrece una segunda demostración
de la misma identidad mediante tiempos de espera exponenciales en competencia.

<!--en:892b68b7-->
Leída en sentido inverso, la proposición sirve además como algoritmo de
muestreo: para extraer una categoría de $\mathrm{softmax}(\mathbf z)$, basta
con añadir ruido de Gumbel estándar independiente a cada logit y tomar el
argmax. Este método es el conocido *truco Gumbel-max*.

<!--en:9a99b6f2-->
En lo que resta de la :numref:`subsec_mdl-softmax-origins`, seguimos el texto
principal y usamos $T$ para denotar una temperatura en lugar de un estadístico
suficiente. Como
$\operatorname{argmax}_k(z_k+T\epsilon_k)=\operatorname{argmax}_k(z_k/T+\epsilon_k)$
para todo $T>0$, escalar el ruido de Gumbel por $T$ muestrea de
$\mathrm{softmax}(\mathbf z/T)$: las decisiones con más ruido corresponden a
temperaturas más altas. Probemos directamente el truco Gumbel-max: extraemos
$10^5$ elecciones sobre cuatro logits con $T=1$ y $T=2$, y comparamos las tasas
empíricas de victoria con las probabilidades exactas de la función softmax.

<!--en:25c0fed9-->
Las frecuencias empíricas coinciden con $\mathrm{softmax}(\mathbf z/T)$ con un
margen de unas pocas milésimas, justo en el error mínimo debido al ruido de
Monte Carlo para $10^5$ realizaciones aleatorias. Duplicar la escala del ruido
aplana las tasas de victoria exactamente igual que reducir los logits a la
mitad.

<!--en:2962e934-->
Con dos opciones, la diferencia de dos variables aleatorias de Gumbel estándar
independientes sigue la distribución logística, cuya CDF es
$\operatorname{sigmoid}(x)=1/(1+e^{-x})$, de modo que este modelo *logit*
produce $P(y=1)=\operatorname{sigmoid}(z_1-z_2)$. Como la función sigmoide
sigue muy de cerca a una CDF gaussiana reescalada
($|\operatorname{sigmoid}(1.7x)-\Phi(x)|<0.01$ para todo $x$), los modelos
probit y logit ajustados producen probabilidades casi idénticas en ejemplos
ordinarios. Donde divergen es en las colas: ante un valor atípico mal
etiquetado con alta confianza, la pérdida logit crece solo de forma lineal con
la diferencia de puntuaciones, mientras que la pérdida probit crece de forma
cuadrática, por lo que los valores atípicos desvían con mucha más fuerza un
ajuste probit (ejercicio :exref:`ex_mdl-distributions-probit-logit`).

<!--en:73c2844b-->
### La temperatura y la distribución de Boltzmann

<!--en:59ec1010-->
El segundo argumento procede de la física estadística, donde exactamente la
misma ley exponencial rige los estados de energía. Un sistema físico en
equilibrio térmico a temperatura $T$, como una molécula en un gas, ocupa un
estado $k$ de energía $E_k$ con probabilidad

<!--en:5852bb1f-->
donde $k_{\mathrm B}$ es la constante de Boltzmann. Los estados de menor
energía son más probables, y la temperatura $T$ controla con qué intensidad se
concentra la probabilidad en ellos. Boltzmann descubrió esta distribución para
las moléculas de un gas, y :citet:`Gibbs.1902` construyó la mecánica
estadística sobre ella. Si medimos la temperatura en unidades de energía
(fijando $k_{\mathrm B}=1$) e identificamos las energías con los logits
negativos ($E_k=-z_k$), la ley de Boltzmann se convierte en
$\mathrm{softmax}(\mathbf z/T)$. En este lenguaje, un logit es una energía
negativa y la clase más probable es el estado de menor energía.

<!--en:e52f6dd0-->
La proposición de entropía máxima deduce la misma fórmula sin recurrir en
absoluto a la física. En física se fija la energía media y no se supone nada
más; en clasificación, la restricción análoga fija el logit medio
$\sum_k p_k z_k$. Tomemos las $K$ clases como resultados con $h\equiv1$ y
tratemos el logit $z_k$ como el estadístico. Entre todas las distribuciones
sobre las $K$ clases que alcanzan un logit medio prefijado (estrictamente entre
el menor y el mayor elemento de $\mathbf z$), la distribución de entropía
máxima es $p_k\propto e^{\eta z_k}$. Siempre que la media objetivo supere la
media no ponderada de los logits, se tiene $\eta>0$, y al fijar $T=1/\eta$ se
recupera $\mathrm{softmax}(\mathbf z/T)$. A medida que $T$ se enfría desde
$\infty$ hasta $0$, el logit medio crece de forma suave desde la media de los
logits hasta su máximo. Para los logits $\mathbf z=(2,1,0.1,-1)$ de la
simulación, la función softmax estándar ($T=1$) alcanza un logit medio de
$1.49$, situado entre la media no ponderada $0.525$ y el máximo $2$.

<!--en:2eb0108f-->
### La distribución categórica como familia exponencial

<!--en:8b88ca6f-->
El tercer argumento es el que ya descubrimos antes en esta sección. Al
codificar una etiqueta de clase como un vector one-hot $\mathbf y$, la
distribución categórica es
$P(\mathbf y)=\exp\bigl(\mathbf z^\top\mathbf y-A(\mathbf z)\bigr)$ con función
log-partición $A(\mathbf z)=\log\sum_k e^{z_k}$, una familia exponencial cuyos
parámetros naturales son los logits. Por la propiedad de los momentos, su media
es $\nabla A(\mathbf z)=\mathrm{softmax}(\mathbf z)=\mathbb{E}[\mathbf y]$. Su
log-verosimilitud negativa es automáticamente convexa en $\mathbf z$, y por la
:eqref:`eq_mdl-glm-gradient`, su gradiente es
$\mathrm{softmax}(\mathbf z)-\mathbf y$.

<!--en:85ae35e7-->
Los tres argumentos llegan a la misma función, pero cada uno ilumina una faceta
distinta: las elecciones con ruido proporcionan un muestreador exacto, la
distribución de Boltzmann explica el escalado por temperatura y la familia
exponencial ofrece una pérdida convexa junto con su gradiente inmediato.

<!--en:878705db-->
## Distribuciones a priori conjugadas

<!--en:7099f5dc-->
La máxima verosimilitud comprime 9 caras en 13 lanzamientos en un único número,
$9/13$. Una estimación puntual por sí sola no indica cuánta confianza merece:
9 caras en 13 lanzamientos y 900 caras en 1300 lanzamientos producen exactamente
la misma proporción. Representar nuestro conocimiento como una distribución de
probabilidad sobre el sesgo de la moneda refleja esa incertidumbre de forma
directa y, en el caso ideal, debería incorporar cada nuevo lanzamiento mediante
una actualización sencilla en lugar de empezar desde cero.

<!--en:2451d40c-->
En adelante, trataremos el propio sesgo como una cantidad aleatoria desconocida
y lo denotaremos por $\theta$, en consonancia con la notación de las próximas
secciones. Una distribución sobre $\theta$ antes de ver los datos es una
*distribución a priori*. La regla de Bayes multiplica la distribución a priori
por la verosimilitud y normaliza el resultado,
$p(\theta\mid x)\propto p(\theta)\,P(x\mid\theta)$, para obtener la
*distribución a posteriori*. Una distribución a priori es *conjugada* respecto a
una verosimilitud cuando la distribución a posteriori pertenece exactamente a la
misma familia de distribuciones que la distribución a priori, de modo que
observar datos solo actualiza sus parámetros.

<!--en:f8b6497e-->
### La distribución a priori beta para una moneda

<!--en:9fe2b8c2-->
Una distribución a priori sobre el sesgo de una moneda debe ser una densidad con
soporte en $[0,1]$. Vista como función de $\theta$, la verosimilitud de $x$
caras en $n$ lanzamientos es $\theta^x(1-\theta)^{n-x}$, por lo que una
distribución a priori con la misma forma algebraica se combina con ella con solo
sumar los exponentes. Su constante de normalización emplea la función gamma
$\Gamma(z)=\int_0^\infty t^{z-1}e^{-t}\,dt$ de la
:numref:`sec_mdl-distributions`, que generaliza el factorial mediante
$\Gamma(z+1)=z\,\Gamma(z)$ y $\Gamma(n+1)=n!$. La distribución *beta* con
parámetros $a,b>0$ tiene la densidad

<!--en:633edf0f-->
donde la constante de normalización
$B(a,b)=\int_0^1\theta^{a-1}(1-\theta)^{b-1}d\theta$ es igual a
$\Gamma(a)\Gamma(b)/\Gamma(a+b)$. La media se obtiene sin esfuerzo a partir de
este factor de normalización, ya que multiplicar la densidad por $\theta$ solo
incrementa $a$ en uno:

<!--en:0c227b31-->
donde usamos $\Gamma(a+1)=a\,\Gamma(a)$ y $\Gamma(a+b+1)=(a+b)\Gamma(a+b)$ para
cancelar los factores gamma. Aplicar el mismo recurso dos veces da la varianza;
si escribimos $m=a/(a+b)$ para la media,

<!--en:73a35dad-->
Valores mayores de $a+b$ concentran más la densidad en torno a su media,
mientras que $a=b=1$ da la densidad uniforme plana sobre $[0,1]$.

<!--en:828727da-->
Supongamos ahora que observamos $x$ caras en $n$ lanzamientos. Al multiplicar la
distribución a priori por la verosimilitud, los exponentes se suman
directamente,

<!--en:9d60fd08-->
resultado que, una vez normalizado, vuelve a ser una densidad beta con los
parámetros desplazados por los recuentos observados:

<!--en:800066a4-->
Esta actualización tiene una interpretación clara como *pseudorrecuento* (en
inglés, pseudo-count): $a$ y $b$ actúan como recuentos previos de caras y
cruces, y observar $x$ caras y $n-x$ cruces solo los suma al total. La media a
posteriori,

<!--en:c43bdeb0-->
es la fracción de caras una vez incorporados esos pseudorrecuentos. Se sitúa
entre la media a priori $a/(a+b)$ y la estimación de máxima verosimilitud $x/n$,
y converge a $x/n$ a medida que $n$ crece.

<!--en:6718f61f-->
Conviene prestar atención a una distinción sutil: a cuántos lanzamientos
equivale la distribución a priori depende del resumen que se calcule. Cuando
ambos parámetros a posteriori son mayores que $1$, la moda a posteriori es
$(a+x-1)/(a+b+n-2)$, de modo que la distribución a priori aporta $a-1$ caras y
$b-1$ cruces a la moda. Para dejar clara la convención de una vez por todas:
*$a$ y $b$ son los pseudorrecuentos de la media a posteriori, mientras que $a-1$
y $b-1$ son los de la moda a posteriori*. Bajo la distribución a priori uniforme
$\mathrm{Beta}(1,1)$, la media incluye una cara imaginaria y una cruz
imaginaria, mientras que la moda no incluye ninguna.

<!--en:0e08e91e-->
Si volvemos a la moneda del capítulo con la distribución a priori uniforme, 9
caras en 13 lanzamientos actualizan $\mathrm{Beta}(1,1)$ a $\mathrm{Beta}(10,5)$.
Su media a posteriori es $10/15=2/3$, una fórmula clásica conocida como la
*regla de sucesión de Laplace*, $(x+1)/(n+2)$ :cite:`Laplace.1814`. Su moda
$9/13$ coincide con la estimación de máxima verosimilitud, y su desviación
estándar es $\sqrt{(2/3)(1/3)/16}\approx0.118$.

<!--en:4eab466e-->
Si en cambio observamos 90 caras en 130 lanzamientos, la distribución a
posteriori se estrecha hasta $\mathrm{Beta}(91,41)$, con media $0.689$ y
desviación estándar $0.040$. Reunir diez veces más lanzamientos reduce la
desviación estándar en un factor de $2.9\approx\sqrt{133/16}$: la incertidumbre
a posteriori se estrecha a razón de $1/\sqrt n$, la misma escala que veremos
para los errores estándar en la :numref:`sec_mdl-statistics`.

<!--en:d17a6c8c-->
¿Qué probabilidad deberíamos asignar a que el próximo lanzamiento salga cara?
Dado $\theta$, esa probabilidad es $\theta$; al promediar sobre nuestras
creencias a posteriori obtenemos
$P(\text{heads}\mid x)=\int_0^1\theta\,p(\theta\mid x)\,d\theta=\mathbb{E}[\theta\mid x]$.
Para nuestra moneda, esa probabilidad predictiva es $2/3$: la regla de Laplace
proporciona directamente la probabilidad de la siguiente cara.

<!--en:9b62746d-->
La conjugación nos evitó calcular la integral de normalización en la regla de
Bayes. ¿Qué ocurre si la distribución a priori no es conjugada? En una
dimensión, basta con evaluar el producto de la distribución a priori y la
verosimilitud sobre una cuadrícula fina de valores de $\theta$ y normalizar la
suma. Consideremos una distribución a priori gaussiana sobre el parámetro
natural, $\eta\sim\mathcal N(0,1)$, del mismo tipo que la empleada en la
:numref:`sec_mdl-bayesian-computation` para los pesos de la regresión logística.
Expresa la creencia de que la moneda es probablemente casi equilibrada y no es
conjugada respecto a la verosimilitud de Bernoulli: por un cambio de variables,
su densidad en $\theta$ es $\phi(\eta)/\bigl(\theta(1-\theta)\bigr)$, donde
$\phi$ es la densidad gaussiana estándar, que no es una densidad beta.
Calculemos la distribución a posteriori bajo ambas distribuciones a priori en la
misma cuadrícula y comparemos sus resúmenes.

<!--en:4c3d0be0-->
Bajo la distribución a priori uniforme, la cuadrícula recupera los momentos
exactos de $\mathrm{Beta}(10,5)$: media $0.667$, desviación estándar $0.118$ y
moda $9/13\approx0.692$. Colocar una distribución a priori gaussiana sobre el
logaritmo del cociente de probabilidades acerca la distribución a posteriori a
una moneda equilibrada, y reduce la media a $0.644$, la moda a $0.665$ y,
ligeramente, la desviación estándar a $0.111$. Una cuadrícula trata la
distribución a priori no conjugada con la misma facilidad que la conjugada, pero
solo porque $\theta$ es escalar; la :numref:`sec_mdl-bayesian-computation`
desarrolla métodos que escalan a vectores de parámetros de alta dimensión. La
:numref:`fig_mdl-prob-beta-posterior` muestra cómo se estrecha la distribución a
posteriori beta a medida que se acumulan los lanzamientos.

<!--en:cddbce70-->
![Actualización bayesiana del sesgo $\theta$ de una moneda. Izquierda: la distribución a priori plana $\mathrm{Beta}(1,1)$. Centro: la distribución a posteriori $\mathrm{Beta}(10,5)$ tras 9 caras en 13 lanzamientos de una moneda con sesgo verdadero $\theta^\ast=0.7$ (línea discontinua), con media $2/3$ y desviación estándar $0.12$. Derecha: la distribución a posteriori $\mathrm{Beta}(91,41)$ tras 130 lanzamientos, con desviación estándar $0.04$. Cada actualización suma las caras y cruces observadas a los pseudorrecuentos, y la anchura de la distribución a posteriori se reduce como $1/\sqrt{n}$.](../img/mdl-prob-beta-posterior.svg)

<!--en:3809838a-->
### Conjugación para toda familia exponencial

<!--en:82c4ff89-->
A primera vista, la actualización beta parece una feliz coincidencia algebraica.
En realidad, es una propiedad universal de las familias exponenciales: toda
familia exponencial admite una distribución a priori conjugada, y actualizarla
siempre equivale a sumar los estadísticos suficientes.

<!--en:5e3c2112-->
**Proposición (distribución a priori conjugada).** *Consideremos una
verosimilitud dada por la :eqref:`eq_mdl-exp_family` y la distribución a priori
sobre sus parámetros naturales*

<!--en:1dd6cab9-->
*donde $\boldsymbol\nu\in\mathbb R^d$ y $\kappa\in\mathbb R$ se eligen de modo
que la densidad sea normalizable. Tras $n$ observaciones independientes
$\mathbf x_1,\dots,\mathbf x_n$, la distribución a posteriori conserva
exactamente la misma forma, con $\boldsymbol\nu$ actualizado a
$\boldsymbol\nu+\sum_i T(\mathbf x_i)$ y $\kappa$ actualizado a $\kappa+n$.*

<!--en:8873285a-->
**Demostración.** Si omitimos los factores que no dependen de $\boldsymbol\eta$,
la verosimilitud aporta
$\exp\bigl(\boldsymbol\eta^\top\sum_i T(\mathbf x_i)-nA(\boldsymbol\eta)\bigr)$.
Al multiplicarla por la distribución a priori, los exponentes se combinan en una
sola línea:

<!--en:0c68e38d-->
Al normalizar este producto obtenemos la distribución a posteriori, que por
tanto pertenece a la misma familia con los parámetros actualizados
$\boldsymbol\nu+\sum_i T(\mathbf x_i)$ y $\kappa+n$. $\blacksquare$

<!--en:7092ed76-->
Los parámetros de la distribución a priori $\boldsymbol\nu$ y $\kappa$, llamados
*hiperparámetros*, se comportan como *pseudodatos*: $\boldsymbol\nu$ actúa como
una suma previa de estadísticos suficientes y $\kappa$ como un tamaño muestral
previo :cite:`Bishop.2006`. Para la moneda de Bernoulli, esta distribución a
priori se escribe en función del logit $\eta=\log\frac{\theta}{1-\theta}$; el
cambio de variables de $\eta$ a $\theta$ la transforma en
$\mathrm{Beta}(\nu,\kappa-\nu)$, y la actualización general $\nu\to\nu+x$,
$\kappa\to\kappa+n$ reproduce la actualización beta $a\to a+x$, $b\to b+n-x$. El
ejercicio :exref:`ex_mdl-distributions-conjugate-recipe` desarrolla este cambio
de variables, incluido su jacobiano.

<!--en:043d51e3-->
### Gamma-Poisson y Dirichlet-multinomial

<!--en:7b679fb7-->
Otros dos pares conjugados muy utilizados siguen el mismo patrón: uno para tasas
de sucesos y otro para probabilidades categóricas sobre palabras o clases. Vista
como función de la tasa $\lambda$, la verosimilitud de $n$ recuentos de Poisson
$x_1,\dots,x_n$ es proporcional a $\lambda^{\sum_i x_i}e^{-n\lambda}$. La
distribución a priori conjugada correspondiente es la distribución *gamma* con
parámetro de forma $a>0$ y tasa $b>0$, cuya densidad es
$\mathrm{Gamma}(\lambda\mid a,b)=\frac{b^a}{\Gamma(a)}\lambda^{a-1}e^{-b\lambda}$
para $\lambda>0$ (con media $a/b$). Al multiplicar la distribución a priori por
la verosimilitud se obtiene la distribución a posteriori
$\mathrm{Gamma}\bigl(a+\sum_i x_i,\ b+n\bigr)$, de modo que la distribución a
priori codifica $a$ sucesos imaginarios repartidos en $b$ periodos imaginarios.
El ejercicio :exref:`ex_mdl-distributions-conjugate-recipe` deduce este par
directamente a partir de la proposición general.

<!--en:ef9a8d64-->
Para generalizar la distribución a priori beta de dos resultados a $K$
categorías, usamos la distribución de *Dirichlet*, una densidad sobre vectores
de probabilidad $\mathbf p$ con $p_k\ge0$ y $\sum_k p_k=1$. Con parámetros de
concentración $a_k>0$, su densidad es

<!--en:fa121c8f-->
que tiene media $\mathbb{E}[p_k]=a_k/\sum_j a_j$ y se reduce a la distribución
beta cuando $K=2$. Observar los recuentos por categoría $x_1,\dots,x_K$ produce
una verosimilitud proporcional a $\prod_k p_k^{x_k}$, por lo que la distribución
a posteriori es $\mathrm{Dir}(\mathbf a+\mathbf x)$: el recuento observado de
cada categoría se suma a su pseudorrecuento.

<!--en:6281e28b-->
Para ver por qué esto importa en la práctica, supongamos que un vocabulario de
tres palabras produce los recuentos $(3,0,1)$. La estimación de máxima
verosimilitud $(0.75,0,0.25)$ asigna probabilidad cero a la segunda palabra no
observada, lo que haría parecer imposible cualquier documento futuro que la
contenga. Colocar una distribución a priori uniforme $\mathrm{Dir}(1,1,1)$ sobre
$\mathbf p$ produce la distribución a posteriori $\mathrm{Dir}(4,1,2)$, cuya
media es $(4/7,1/7,2/7)\approx(0.571,0.143,0.286)$. Sumar uno a cada recuento
antes de normalizar, lo que se conoce como *suavizado de suma uno* (en inglés,
add-one smoothing), no es más que la media a posteriori bajo esta distribución a
priori de Dirichlet; el clasificador de Bayes ingenuo de la
:numref:`sec_mdl-naive_bayes` utiliza el caso de dos clases.

<!--en:a3d30cc9-->
Las distribuciones a posteriori en forma cerrada son la excepción y no la regla:
fuera de los pares conjugados, la inferencia bayesiana requiere aproximación
numérica (:numref:`sec_mdl-bayesian-computation`). Sin embargo, antes de abordar
ese problema, debemos responder a una pregunta más básica sobre las estimaciones
puntuales. A partir de 13 lanzamientos obtuvimos $9/13$, un único número sin
barra de error: ¿cuánto puede alejarse $9/13$ del sesgo verdadero? ¿Y difiere
realmente una moneda con 11 caras en 13 lanzamientos de una con 9? La
:numref:`sec_mdl-statistics` aborda estas cuestiones.

<!--en:30ac03ff-->
## Resumen

<!--en:9552448f-->
Casi todas las distribuciones del catálogo comparten la forma de familia
exponencial
$h(\mathbf x)\exp(\boldsymbol\eta^\top T(\mathbf x)-A(\boldsymbol\eta))$,
donde los datos y los parámetros interactúan únicamente a través del producto
interno $\boldsymbol\eta^\top T(\mathbf x)$; además, maximizar la entropía con
estadísticos promedio fijos produce exactamente esta forma. Al derivar la
función log-partición $A$ se generan los momentos: $\nabla A$ es la media de
$T$ y $\nabla^2 A$ es su covarianza, lo que demuestra de inmediato que $A$ es
convexa. En consecuencia, la estimación por máxima verosimilitud es un problema
de optimización convexa que iguala los estadísticos suficientes esperados del
modelo con sus promedios muestrales y admite una solución finita siempre que
dicho promedio muestral sea alcanzable. Al combinar una familia exponencial con
su enlace canónico se obtiene un modelo lineal generalizado cuyo gradiente es
siempre la entrada multiplicada por la predicción menos la observación; esto
unifica las regresiones lineal, logística, softmax y de Poisson, y explica por
qué los enlaces no canónicos, como el probit, se comportan de otro modo. La
función softmax surge como la aplicación de la media de la familia categórica
(así como a partir del ruido de Gumbel y la distribución de Boltzmann). Por
último, toda familia exponencial admite una distribución a priori conjugada que
se actualiza sumando los estadísticos suficientes; para una moneda,
$\mathrm{Beta}(a,b)$ aporta $a$ y $b$ pseudorrecuentos a la media a posteriori,
y $a-1$ y $b-1$ a la moda.

<!--en:2294243a-->
## Ejercicios

<!--en:a1640575-->
1. **Carreras exponenciales.** Sean $X_1,\dots,X_m$ variables independientes con
   $X_i\sim\mathrm{Exp}(\lambda_i)$, por ejemplo los tiempos de espera hasta el
   siguiente suceso en $m$ flujos independientes de sucesos.
    1. Demuestre que $\min_i X_i\sim\mathrm{Exp}\bigl(\sum_i\lambda_i\bigr)$.
    1. Demuestre que el $j$-ésimo flujo se dispara primero con probabilidad
       $P\bigl(X_j=\min_i X_i\bigr)=\lambda_j/\sum_i\lambda_i$.
    1. Sean $V_1,\dots,V_K$ variables independientes con distribución
       $\mathrm{Exp}(1)$ y sea $\mathbf z\in\mathbb R^K$ un vector de logits.
       Use (b) para demostrar que $\operatorname{argmax}_k\,(z_k-\log V_k)$ se
       distribuye según las probabilidades de la función softmax de la
       :eqref:`eq_mdl-exp_family_softmax`. Como $-\log V_k$ sigue la
       distribución de Gumbel estándar, esta es una segunda demostración de que
       el ruido de Gumbel produce la función softmax.
   :exlabel:`ex_mdl-distributions-exponential-races`

<!--en:7dcf7bc5-->
1. **Entropía máxima en los enteros.** Considere distribuciones
   $(p_0,p_1,p_2,\dots)$ sobre $\{0,1,2,\dots\}$ con una media fija $m>0$.
    1. Maximice la entropía de Shannon $H[p]=-\sum_k p_k\log p_k$ sujeta a
       $\sum_k p_k=1$ y $\sum_k k\,p_k=m$ mediante multiplicadores de Lagrange
       (:numref:`subsec_mdl-lagrange-multipliers`). Demuestre que el punto
       estacionario es una distribución geométrica $p_k=(1-r)\,r^k$ y exprese
       $r$ en función de $m$.
    1. Repita la deducción para la entropía relativa a $h(k)=1/k!$,
       $H_h[p]=-\sum_k p_k\log\bigl(p_k/h(k)\bigr)$, y demuestre que el punto
       estacionario es $\mathrm{Poisson}(m)$.
    1. Para $m=4$, calcule numéricamente la entropía de Shannon de ambas
       distribuciones. ¿Cuál es mayor y por qué debe serlo? Compare
       $P(X\ge15)$ bajo las dos distribuciones. ¿Qué supuesto sobre los
       recuentos grandes codifica la elección de la medida base?
    1. Un punto estacionario de un lagrangiano no tiene por qué ser un máximo.
       Use la proposición de entropía máxima para demostrar que las dos
       distribuciones de (a) y (b) son los maximizadores globales, presentando
       cada una como miembro de una familia exponencial cuya media es igual a
       $m$.
   :exlabel:`ex_mdl-distributions-max-entropy-integers`

<!--en:e793a596-->
1. **Momentos a partir de la función log-partición.** La propiedad de los
   momentos de la :eqref:`eq_mdl-exp_family_moment` y su forma de segundo orden
   $\nabla^2A=\textrm{Cov}(T)$ convierten el cálculo de momentos en derivación.
    1. Para la distribución de Poisson, $A(\eta)=e^\eta$. Deduzca la media y la
       varianza a partir de $A$. ¿Qué propiedad de la función $A$ hace que sean
       iguales?
    1. Para la distribución gaussiana, los parámetros naturales son
       $\eta_1=\mu/\sigma^2$ y $\eta_2=-1/(2\sigma^2)$. Demuestre que
       $A=-\eta_1^2/(4\eta_2)-\frac12\log(-2\eta_2)$ y derívela para recuperar
       $\mathbb{E}[x]$, $\mathbb{E}[x^2]$, $\textrm{Var}(x)$ y
       $\textrm{Cov}(x,x^2)$.
    1. La distribución de Laplace con ubicación fija $\mu$ y escala $b$
       tiene el estadístico suficiente $T(x)=|x-\mu|$. Escríbala en la forma de
       la :eqref:`eq_mdl-exp_family` y use $A$ para calcular
       $\mathbb{E}\,|x-\mu|$ y $\textrm{Var}|x-\mu|$. Compruebe el resultado
       frente a la varianza $2b^2$ de la distribución de Laplace.
    1. Para $n$ observaciones gaussianas, escriba las dos ecuaciones de
       igualación de momentos $\nabla A(\hat{\boldsymbol\eta})=\bar T$ y
       resuélvalas para $\hat\mu$ y $\hat\sigma^2$. ¿Qué ocurre cuando $n=1$?
       Relacione su respuesta con la condición de que $\bar T$ sea una media
       alcanzable.
   :exlabel:`ex_mdl-distributions-log-partition-moments`

<!--en:b67b2ede-->
1. [code] **Probit y logit.** Para dos clases con diferencia de puntuaciones
   $m=z_1-z_2$, el modelo logit da $P(y=1)=\operatorname{sigmoid}(m)$ y el
   modelo probit con escala de ruido $s$ da
   $P(y=1)=\Phi\bigl(m/(\sqrt2\,s)\bigr)$.
    1. Demuestre que la diferencia de dos variables independientes con
       distribución de Gumbel estándar tiene función de distribución acumulada
       $\operatorname{sigmoid}(x)$. La distribución de Gumbel estándar tiene
       varianza $\pi^2/6$. Halle la escala $c$ para la cual la distribución con
       función de distribución acumulada $\operatorname{sigmoid}(cx)$ tiene
       varianza 1, como la gaussiana estándar.
    1. Halle numéricamente la escala $c$ que minimiza
       $\max_x|\operatorname{sigmoid}(cx)-\Phi(x)|$ y el valor de este máximo.
       ¿Por qué esta escala es menor que la de (a)?
    1. Un ejemplo de la clase 2 se encuentra en el lado equivocado de la
       frontera de decisión, con $m>0$. Demuestre que su log-verosimilitud
       negativa $-\log\operatorname{sigmoid}(-m)$ bajo el modelo logit está
       entre $m$ y $m+e^{-m}$, y que su derivada respecto a $m$ es menor que 1.
       Use las cotas
       $\frac{x}{1+x^2}\,\phi(x)\le1-\Phi(x)\le\frac{\phi(x)}{x}$ para $x>0$
       para demostrar que su log-verosimilitud negativa
       $-\log\Phi\bigl(-m/(\sqrt2\,s)\bigr)$ bajo el modelo probit crece como
       $m^2/(4s^2)$, y que su derivada crece linealmente con $m$.
    1. Extraiga 100 entradas $x\sim\mathcal N(1,1)$ de la clase 1 y 100
       entradas $x\sim\mathcal N(-1,1)$ de la clase 2, y sea $m=wx+b$. Ajuste
       $(w,b)$ por máxima verosimilitud bajo ambos modelos. Después añada tres
       ejemplos en $x=6$ etiquetados como clase 2 y vuelva a ajustar. Para cada
       modelo, calcule el cociente entre la pendiente $w$ con estos ejemplos
       mal etiquetados y la pendiente sin ellos, y explique la diferencia entre
       los modelos a partir de (c). Calcule $\log\Phi$ con una rutina
       numéricamente estable como `scipy.special.log_ndtr`.
   :exlabel:`ex_mdl-distributions-probit-logit`

<!--en:51ae1622-->
1. **Familia categórica minimal.** ● Codifique un resultado categórico como un
   vector one-hot $\mathbf x\in\{0,1\}^K$ con probabilidades de clase
   $\mathbf p=\mathrm{softmax}(\mathbf z)$, escrito como familia exponencial
   con $T(\mathbf x)=\mathbf x$, parámetros naturales $\mathbf z$ y
   $A(\mathbf z)=\log\sum_ke^{z_k}$.
    1. Calcule $\nabla^2 A(\mathbf z)$ y demuestre que es igual a la covarianza
       $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ del vector
       one-hot $\mathbf x$. Todo vector one-hot satisface
       $\mathbf x\mathbf x^\top=\operatorname{diag}(\mathbf x)$. Demuestre que
       $\nabla^2A(\mathbf z)\,\mathbf 1=\mathbf 0$ y que el gradiente de la
       log-verosimilitud negativa de un conjunto de datos es ortogonal a
       $\mathbf 1$ en todo $\mathbf z$. Se ejecuta el descenso de gradiente con
       un tamaño de paso pequeño sobre los logits desde un punto inicial
       $\mathbf z_0$, y todas las clases aparecen en los datos. ¿Qué función de
       $\mathbf z$ no modifica nunca el descenso de gradiente? ¿A cuál de los
       minimizadores se aproxima, por tanto?
    1. Fije $z_K=0$. Esto da una representación minimal con
       $\boldsymbol\eta=(z_1,\dots,z_{K-1})$ y
       $T(\mathbf x)=(x_1,\dots,x_{K-1})$. Demuestre que
       $\nabla^2A(\boldsymbol\eta)$ es definida positiva siempre que todos los
       $p_k>0$. Dados los recuentos de clase $n_1,\dots,n_K$, resuelva la
       condición de igualación de momentos
       $\nabla A(\hat{\boldsymbol\eta})=\bar T$ para el estimador de máxima
       verosimilitud $\hat{\boldsymbol\eta}$. ¿Qué ocurre cuando alguna clase
       tiene $n_k=0$?
   :exlabel:`ex_mdl-distributions-minimal-categorical`

<!--en:194c095c-->
1. [code] **Regresión de Poisson.** ● Un modelo lineal generalizado para
   recuentos hace que el parámetro natural de una distribución de Poisson sea
   una función afín de las características:
   $y_i\mid\mathbf x_i\sim\mathrm{Poisson}(e^{\eta_i})$ con
   $\eta_i=\mathbf w^\top\mathbf x_i+b$.
    1. Use la log-verosimilitud negativa de la :eqref:`eq_mdl-exp_family_nll`
       para escribir la pérdida en función de $(\mathbf w,b)$, y calcule su
       gradiente y su hessiana. Demuestre que la pérdida es convexa. ¿Qué
       ecuaciones impone un gradiente nulo sobre las medias ajustadas
       $\hat m_i=e^{\hat\eta_i}$?
    1. Genere $n=1000$ ejemplos con $\mathbf x_i\sim\mathcal N(\mathbf 0,\mathbf I_2)$,
       $\mathbf w=(-0.3,1.0)$ y $b=0.5$. Partiendo de cero, ajuste
       $\mathbf u=(\mathbf w,b)$ con el método de Newton, que repite el paso
       $\mathbf u\leftarrow\mathbf u-\bigl(\nabla^2L(\mathbf u)\bigr)^{-1}\nabla L(\mathbf u)$
       para la pérdida $L$, y compruebe las ecuaciones de (a) en la solución.
    1. Multiplique cada tasa por una variable independiente
       $g_i\sim\mathrm{Gamma}(1,1)$, cuya media es $1$, de modo que los
       recuentos queden sobredispersos mientras sus medias condicionales siguen
       siendo $e^{\eta_i}$. Ajuste el modelo de Poisson a $200$ conjuntos de
       datos de este tipo y a $200$ conjuntos de datos sin el factor
       multiplicativo. Compare la media y la desviación estándar de las
       estimaciones entre conjuntos de datos. Explique el comportamiento de la
       media con las ecuaciones de (a).
   :exlabel:`ex_mdl-distributions-poisson-regression`

<!--en:a682c82f-->
1. **Distribuciones a priori conjugadas a partir de parámetros naturales.** ●
   Para un parámetro natural escalar $\eta$, la distribución a priori conjugada
   de la :eqref:`eq_mdl-exp_family_conjugate` adopta la forma
   $p(\eta)\propto\exp\bigl(\nu\,\eta-\kappa\,A(\eta)\bigr)$, y $n$
   observaciones la actualizan mediante $\nu\to\nu+\sum_i T(x_i)$ y
   $\kappa\to\kappa+n$.
    1. Para la distribución de Poisson, $\eta=\log\lambda$ y $A(\eta)=e^\eta$.
       Cambie de variable de $\eta$ a $\lambda$, incluido el jacobiano, y
       demuestre que la distribución a priori sobre $\lambda$ es una
       distribución gamma. Identifique su forma y su tasa, y compruebe que la
       actualización reproduce la distribución a posteriori gamma de la
       :numref:`subsec_mdl-other-conjugate-pairs`.
    1. Para la distribución de Bernoulli, $\eta=\log\frac{\theta}{1-\theta}$ y
       $A(\eta)=\log(1+e^\eta)$. Demuestre que la distribución a priori sobre
       $\theta$ es $\mathrm{Beta}(\nu,\kappa-\nu)$, y halle los valores de
       $(\nu,\kappa)$ para los cuales es normalizable.
    1. Tome la distribución a priori plana sobre el logit, $\nu=\kappa=0$. ¿Qué
       densidad induce sobre $\theta$, y es normalizable esa densidad? Tras $x$
       caras en $n$ lanzamientos, ¿cuándo es normalizable la distribución a
       posteriori y cuál es su media? Compárela con la media de la distribución
       a posteriori de la :eqref:`eq_mdl-beta_posterior` bajo la distribución a
       priori uniforme $\mathrm{Beta}(1,1)$ sobre $\theta$. ¿Qué indica esta
       comparación sobre la expresión «una distribución a priori plana»?
   :exlabel:`ex_mdl-distributions-conjugate-recipe`

<!--en:2a77e68d-->
[Discusiones](https://d2l.discourse.group/t/36862)

<!--en:c3ce7f3d-->
La familia exponencial: estadísticos suficientes, cumulantes, entropía máxima y conjugación<br>**forma canónica $h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ · entropía máxima · $\nabla A = \mathbb{E}[T]$ y $\nabla^2 A = \mathrm{Cov}(T)$ · GLM · orígenes de la función softmax · distribuciones a priori conjugadas**

<!--en:75ed21f2-->
::: {.slide title="Cuatro regresiones, cuatro pérdidas, un gradiente"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:07628c5b-->
- **Una regla de entrenamiento universal:** Las regresiones lineal, logística, softmax y de Poisson comparten exactamente la misma fórmula de gradiente porque las distribuciones de sus valores objetivo pertenecen a la **familia exponencial**.

<!--en:0a86fbf5-->
- **Cuatro ventajas de la forma canónica:** Derivadas de cumulantes ($\nabla A = \mathbb{E}[T]$, $\nabla^2 A = \mathrm{Cov}(T)$), estimación de máxima verosimilitud convexa por igualación de momentos, entropía máxima y distribuciones a priori conjugadas aditivas.

<!--en:e5f2fc89-->
::: {.slide title="Reescritura de Bernoulli en forma exponencial"}

<!--en:734253f8-->
[Cómo surgen el logaritmo del cociente de probabilidades y softplus]{.kicker}

<!--en:803e3459-->
- **Parámetro natural (logit):** $\eta = \log\frac{p}{1-p} \in \mathbb{R}$, invertido por la sigmoide logística $p = \mathrm{sigmoid}(\eta) = (1 + e^{-\eta})^{-1}$.

<!--en:4d7d6788-->
- **Función log-partición (softplus):** $A(\eta) = -\log(1-p) = \log(1 + e^\eta)$ normaliza $P(X = x) = \exp(\eta x - A(\eta))$.

<!--en:c7a6e133-->
::: {.slide title="La familia exponencial canónica"}

<!--en:a89b98d4-->
[Definición general y estadísticos suficientes]{.kicker}

<!--en:63a52229-->
- **Cuatro componentes básicos:** Medida base independiente de los parámetros $h(\mathbf{x}) \ge 0$, estadístico suficiente $T(\mathbf{x}) \in \mathbb{R}^d$, parámetro natural $\boldsymbol{\eta} \in \mathbb{R}^d$ y normalizador log-partición $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$.

<!--en:36fd2bb8-->
- **Por qué $T(\mathbf{x})$ es suficiente:** En $n$ realizaciones i.i.d., $\boldsymbol{\eta}$ interactúa con el conjunto de datos únicamente a través de la suma de tamaño fijo $\sum_{i=1}^n T(\mathbf{x}_i)$.

<!--en:b9c0432b-->
::: {.slide title="Catálogo de miembros de la familia exponencial"}

<!--en:fed34223-->
[Unificación de distribuciones discretas y continuas]{.kicker}

<!--en:cf9c1f3a-->
Cada fila expresa $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$:

<!--en:44cc99cc-->
| Distribución | Medida base $h(\mathbf{x})$ | Estadístico suficiente $T(\mathbf{x})$ | Parámetro natural $\boldsymbol{\eta}$ | Log-partición $A(\boldsymbol{\eta})$ |

<!--en:6e12c38f-->
| **$\mathrm{Binomial}(n, p)$** ($n$ fijo) | $\binom{n}{x}$ | $x \in \{0, \dots, n\}$ | $\log\frac{p}{1-p}$ | $n\log(1 + e^\eta)$ |

<!--en:d6b14db7-->
| **$\mathrm{Categorical}(\mathbf{p})$** | $1$ | Vector one-hot $\mathbf{y} \in \{0, 1\}^K$ | Logits $\mathbf{z} \in \mathbb{R}^K$ | $\log \sum_{k=1}^K e^{z_k}$ |

<!--en:2ae19f18-->
| **$\mathrm{Laplace}(\mu, b)$** ($\mu$ fijo) | $1$ | $\|x - \mu\|$ | $-1/b < 0$ | $\log(-2/\eta)$ |

<!--en:5bf456a9-->
::: {.slide title="¿Qué queda fuera de la familia exponencial?"}

<!--en:dbc1f862-->
[Soporte móvil y no convexidad por colas pesadas]{.kicker}

<!--en:de238aa4-->
- **Soporte móvil ($\mathrm{Unif}(0, \theta)$):** Como el soporte $[0, \theta]$ depende de $\theta$, el estimador de máxima verosimilitud es el máximo muestral $\hat{\theta}_{\mathrm{MLE}} = \max_i x_i$ en lugar de un promedio por igualación de momentos.

<!--en:bdb460e7-->
- **Colas pesadas algebraicas ($t_\nu(\mu)$ de Student):** El producto $\prod_{i=1}^n \bigl(1 + (x_i-\mu)^2/\nu\bigr)^{-(\nu+1)/2}$ carece de un estadístico suficiente de tamaño fijo (teorema de Pitman-Koopman-Darmois), por lo que su log-verosimilitud negativa es **no convexa** y presenta múltiples mínimos locales.

<!--en:aaa0ffca-->
::: {.slide title="El dado cargado de Jaynes y la entropía máxima"}

<!--en:656a1723-->
[De dónde surge la forma exponencial]{.kicker}

<!--en:8c2e5588-->
- La **entropía de Shannon** mide la sorpresa media (en nats):
  $$H[p] = -\sum_{k=1}^K p_k \log p_k \quad (\text{fair die: } H = \log 6 \approx 1.792)$$

<!--en:aab796fa-->
- **El acertijo de Jaynes:** Un dado de 6 caras tiene una tirada media $\mathbb{E}[k] = 4.5$ en lugar de $3.5$. Asignar masa $1/2$ a $\{3, 6\}$ alcanza la media $4.5$, pero supone que las caras $\{1, 2, 4, 5\}$ son imposibles ($H = \log 2 \approx 0.693$).

<!--en:eb855354-->
- **Principio de entropía máxima:** La distribución menos restrictiva que cumple $\mathbb{E}[k] = 4.5$ es la **inclinación exponencial**:
  $$p_k = \frac{e^{\eta k}}{\sum_{j=1}^6 e^{\eta j}}, \quad \eta \approx 0.371 \quad (H \approx 1.614)$$

<!--en:97aff252-->
::: {.slide title="Cálculo de la inclinación de entropía máxima por bisección"}

<!--en:5edd62b5-->
[Monotonía del estadístico medio]{.kicker}

<!--en:bbd439f7-->
La tirada media $\sum_k k\,p_k(\eta)$ crece estrictamente con $\eta$ (derivada $\mathrm{Var}_\eta(k) > 0$), por lo que 50 pasos de bisección encuentran $\eta \approx 0.371$:

<!--en:a21bdc60-->
**Sacrificio mínimo de entropía:** La inclinación exponencial cede solo $\log 6 - 1.614 \approx 0.18\text{ nats}$ de entropía para desplazar la media de $3.5$ a $4.5$, frente a los $1.10\text{ nats}$ que pierde la distribución de dos puntos en $\{3, 6\}$.

<!--en:ff20300f-->
::: {.slide title="Desigualdad de Gibbs: la divergencia KL no es negativa"}

<!--en:95148b1d-->
[Una recta tangente demuestra la optimalidad global]{.kicker}

<!--en:ad550695-->
- **Demostración por la recta tangente ($\log u \le u - 1$):** Al sustituir $u = p(\mathbf{x})/q(\mathbf{x})$ se obtiene $-D_{\mathrm{KL}}(q \| p) \le \sum_{q>0} q(\mathbf{x})\bigl(\frac{p(\mathbf{x})}{q(\mathbf{x})} - 1\bigr) = \sum_{q>0} p(\mathbf{x}) - 1 \le 0$.

<!--en:fe5c60d1-->
- **Unicidad:** La igualdad $\log u = u - 1$ se cumple solo en $u = 1$, lo que obliga a que $p(\mathbf{x}) = q(\mathbf{x})$ en todas partes.

<!--en:1d938266-->
::: {.slide title="El teorema de entropía máxima y sus corolarios"}

<!--en:0a73a7e9-->
[Por qué toda distribución de entropía máxima con momentos fijos es de la familia exponencial]{.kicker}

<!--en:b1997ea0-->
Se define la entropía relativa a la medida base $h(\mathbf{x})$ como $H_h[q] = -\sum_{\mathbf{x}} q(\mathbf{x})\log\frac{q(\mathbf{x})}{h(\mathbf{x})}$.

<!--en:12a9ed25-->
**Proposición (entropía máxima):** Sea $p(\mathbf{x}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$, y sea $q$ *cualquier* distribución que coincida en sus estadísticos medios, $\mathbb{E}_q[T(\mathbf{x})] = \mathbb{E}_p[T(\mathbf{x})]$. Entonces:

<!--en:fda14fd8-->
- **Demostración en dos líneas:** Se separa $\log\frac{q}{h} = \log\frac{q}{p} + \log\frac{p}{h}$. La primera suma es $-D_{\mathrm{KL}}(q \| p) \le 0$. Como $\log\frac{p}{h} = \boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta})$ es lineal en $T$, la segunda suma depende de $q$ solo a través de su media restringida: $-\boldsymbol{\eta}^\top\mathbb{E}_q[T] + A(\boldsymbol{\eta}) = -\boldsymbol{\eta}^\top\mathbb{E}_p[T] + A(\boldsymbol{\eta}) = H_h[p]$. $\blacksquare$

<!--en:c635a798-->
- **Corolarios célebres:**
  - **Sin restricción ($T \equiv 0$, $h \equiv 1$ sobre $K$ resultados):** Distribución uniforme ($H = \log K$).
  - **Media $\mu$ y varianza $\sigma^2$ fijas en $\mathbb{R}$ ($T(x) = (x, x^2)$, $h \equiv 1$):** Gaussiana $\mathcal{N}(\mu, \sigma^2)$.
  - **Media $m$ fija en $\{0, 1, 2, \dots\}$ ($T(k) = k$):** $\mathrm{Poisson}(m)$ cuando $h(k) = 1/k!$, o $\mathrm{Geometric}$ cuando $h(k) = 1$.

<!--en:4e96a6de-->
::: {.slide title="La propiedad de los momentos: derivadas de A(η)"}

<!--en:41fb24d5-->
[Generación de cumulantes y convexidad]{.kicker}

<!--en:c1912d00-->
- **Generación de momentos por derivación:** Derivar $A(\boldsymbol{\eta}) = \log \int h(\mathbf{x})e^{\boldsymbol{\eta}^\top T(\mathbf{x})}\,d\mathbf{x}$ una vez produce la media de $T(\mathbf{x})$; derivar dos veces produce su matriz de covarianza.

<!--en:c930c4ce-->
- **Convexidad universal:** Como toda matriz de covarianza es semidefinida positiva, la función $A(\boldsymbol{\eta})$ y la log-verosimilitud negativa son **siempre convexas** en $\boldsymbol{\eta}$.

<!--en:3b5cd594-->
::: {.slide title="Cálculo de momentos mediante diferenciación automática"}

<!--en:53c763aa-->
[Verificación analítica y con diferenciación automática]{.kicker}

<!--en:cd4e1500-->
- **Bernoulli ($A(\eta) = \log(1 + e^\eta)$):** $A'(\eta) = \mathrm{sigmoid}(\eta) = p$ y $A''(\eta) = \mathrm{sigmoid}(\eta)(1 - \mathrm{sigmoid}(\eta)) = p(1 - p)$.

<!--en:77a2b94a-->
- **Poisson ($A(\eta) = e^\eta$ con $\eta = \log\lambda$):** Como $e^\eta$ es su propia derivada, $A'(\eta) = A''(\eta) = e^\eta = \lambda$, lo que explica en una línea por qué la media de Poisson es igual a su varianza.

<!--en:1e4d1412-->
::: {.slide title="Cálculo de momentos mediante diferenciación automática (cont.)"}

<!--en:53c763aa-2-->
[Verificación analítica y con diferenciación automática]{.kicker}

<!--en:61ce9ed5-->
::: {.slide title="Máxima verosimilitud como igualación de momentos convexa"}

<!--en:27e361ad-->
[Optimización global de la log-verosimilitud]{.kicker}

<!--en:db81be44-->
- Para $n$ observaciones i.i.d. $\mathbf{x}_1, \dots, \mathbf{x}_n$, la log-verosimilitud negativa (NLL) es convexa en $\boldsymbol{\eta}$:
  $$\mathcal{L}(\boldsymbol{\eta}) = n\,A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top \sum_{i=1}^n T(\mathbf{x}_i) - \sum_{i=1}^n \log h(\mathbf{x}_i)$$

<!--en:c7596c75-->
- **Condición de optimalidad por igualación de momentos ($\nabla_{\boldsymbol{\eta}} \mathcal{L} = \mathbf{0}$):**
  $$\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T} = \frac{1}{n}\sum_{i=1}^n T(\mathbf{x}_i)$$

<!--en:05776037-->
- **Moneda ($9/13$ caras):** $\mathrm{sigmoid}(\hat{\eta}) = \frac{9}{13} \implies \hat{\eta} = \log\frac{9}{4} \approx 0.811$. En $\hat{\eta}$, la NLL media coincide con la entropía de la moneda ajustada ($0.617\text{ nats/flip}$).

<!--en:01bf27d6-->
::: {.slide title="Divergencia en la frontera y logits redundantes"}

<!--en:51edc476-->
[Cuando la igualación de momentos no tiene solución finita ni única]{.kicker}

<!--en:9b86decc-->
- **Medias inalcanzables en la frontera ($13/13$ caras):** Como $\mathrm{sigmoid}(\eta) \in (0, 1)$ es abierto, $\bar{T} = 1$ no tiene solución finita ($\hat{\eta} \to +\infty$, igual que en la regresión logística linealmente separable sin decaimiento de pesos).

<!--en:cd60726f-->
- **Logits no minimales de softmax:** Como las coordenadas one-hot suman $\mathbf{1}^\top \mathbf{y} = 1$, desplazar $\mathbf{z} \to \mathbf{z} + c\mathbf{1}$ deja intactas las probabilidades, propiedad que aprovecha `logsumexp` ($c = \max_k z_k$) para evitar el desbordamiento.

<!--en:a9728f43-->
::: {.slide title="Modelos lineales generalizados y enlaces canónicos"}

<!--en:62f2d42e-->
[Por qué toda pérdida estándar tiene gradiente entrada × (predicción − valor objetivo)]{.kicker}

<!--en:f87ef7f3-->
- **Enlace canónico ($\boldsymbol{\eta} = \mathbf{W}^\top\mathbf{x}$):** La regla de la cadena a través de $\nabla_{\boldsymbol{\eta}} A(\boldsymbol{\eta}) = \boldsymbol{\mu}(\mathbf{x})$ produce la entrada por el error de predicción para toda pérdida de la familia exponencial.

<!--en:7c5982ff-->
- **Cuatro cabezales de GLM:** Identidad $\eta$ (regresión lineal), $\mathrm{sigmoid}(\eta)$ (logística), $\mathrm{softmax}(\boldsymbol{\eta})$ (multiclase) y $e^\eta$ (regresión de Poisson para recuentos).

<!--en:a589a4e3-->
::: {.slide title="Orígenes de la función softmax: utilidad con ruido y Gumbel-max"}

<!--en:5ecb751d-->
[Teoría de la elección discreta y muestreo categórico exacto]{.kicker}

<!--en:c0eb245f-->
Se elige la clase con la mayor puntuación perturbada por ruido $y = \operatorname{argmax}_{k \in \{1,\dots,K\}}(z_k + \epsilon_k)$:

<!--en:6ea75f09-->
- **Por qué el ruido gaussiano ($\epsilon_k \sim \mathcal{N}(0, s^2)$) se atasca para $K > 2$:** El modelo **probit** $P(y=1) = \Phi\!\left(\frac{z_1 - z_2}{\sqrt{2}s}\right)$ requiere una integral numérica de dimensión $(K-1)$ sin forma cerrada en cuanto $K \ge 3$.

<!--en:76138d81-->
- **Proposición (el ruido de Gumbel produce softmax):** Si $\epsilon_1, \dots, \epsilon_K$ son variables de **Gumbel** estándar i.i.d. con función de distribución acumulada (CDF) $G(t) = \exp(-e^{-t})$, entonces $z_j + \epsilon_j$ tiene CDF $\exp(-e^{z_j}e^{-t})$. Al integrar sobre la puntuación ganadora $t = z_k + \epsilon_k$ con $S = \sum_{j=1}^K e^{z_j}$ y $v = e^{-t}$, la expresión se resuelve de forma analítica:
  $$P\Bigl(\operatorname*{argmax}_j (z_j + \epsilon_j) = k\Bigr) = \int_{-\infty}^{\infty} e^{z_k}e^{-t}\exp(-Se^{-t})\,dt = e^{z_k}\int_0^{\infty} e^{-Sv}\,dv = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}$$

<!--en:1c51e145-->
- **Log-sum-exp como máximo suave:** La propia puntuación ganadora cumple $\max_j(z_j + \epsilon_j) \sim \mathrm{Gumbel}(\log \sum_j e^{z_j})$ y su gradiente respecto a $\mathbf{z}$ es el vector softmax.

<!--en:8e1ea261-->
::: {.slide title="El truco Gumbel-max y el escalado por temperatura"}

<!--en:57e1ad1c-->
[Tres perspectivas convergentes de la función softmax]{.kicker}

<!--en:269a405a-->
- **1. Muestreador Gumbel-max:** Como $\operatorname{argmax}_k(z_k + T\epsilon_k) = \operatorname{argmax}_k(z_k/T + \epsilon_k)$, sumar ruido de Gumbel de escala $T > 0$ y tomar el argmax extrae muestras exactas de $\mathrm{softmax}(\mathbf{z}/T)$.

<!--en:7e204b39-->
- **2. Física estadística (ley de Boltzmann):** A temperatura $T$ con energía de estado $E_k = -z_k$, el equilibrio térmico asigna $p_k \propto e^{-E_k/T} = e^{z_k/T}$ (que también es la distribución de entropía máxima con logit esperado fijo $\sum_k p_k z_k$).

<!--en:9a5c56e1-->
- **3. Colas probit frente a logit:** Aunque $|\mathrm{sigmoid}(1.7x) - \Phi(x)| < 0.01$, en un valor atípico mal etiquetado ($m \gg 0$) la pérdida logit crece de forma lineal ($\sim m$), mientras que la pérdida probit crece de forma cuadrática ($\sim m^2/4s^2$).

<!--en:12909654-->
::: {.slide title="El truco Gumbel-max y el escalado por temperatura (cont.)"}

<!--en:57e1ad1c-2-->
[Tres perspectivas convergentes de la función softmax]{.kicker}

<!--en:8d5ec2cc-->
Verificación del muestreador Gumbel-max con $\mathbf{z} = (2, 1, 0.1, -1)$ en $10^5$ ensayos para $T = 1$ y $T = 2$:

<!--en:2e0f165e-->
::: {.slide title="Actualización bayesiana y distribución a priori conjugada beta"}

<!--en:b1539098-->
[De estimaciones puntuales a distribuciones a posteriori]{.kicker}

<!--en:17bd9033-->
- **Pseudorrecuentos aditivos:** Los parámetros a priori $(a, b)$ actúan como caras y cruces virtuales que se suman directamente a los recuentos observados $(x, n-x)$.

<!--en:8399a6e0-->
- **Media frente a moda:** La media a posteriori $\frac{a+x}{a+b+n}$ emplea los pseudorrecuentos $(a, b)$ (lo que da la regla de Laplace $\frac{x+1}{n+2} = \frac{2}{3}$ bajo $\mathrm{Beta}(1,1)$), mientras que la moda $\frac{a+x-1}{a+b+n-2}$ emplea $(a-1, b-1)$.

<!--en:c0f2cdd9-->
::: {.slide title="Contracción a posteriori y distribuciones a priori no conjugadas en cuadrícula"}

<!--en:fdd53a3b-->
[Actualización beta analítica frente a integración numérica 1D]{.kicker}

<!--en:d506b15b-->
- **Contracción a razón de $1/\sqrt{n}$:** Desde $\mathrm{Beta}(1, 1)$, $9/13$ caras dan $\mathrm{Beta}(10, 5)$ ($\mathrm{sd} \approx 0.118$); $90/130$ caras dan $\mathrm{Beta}(91, 41)$ ($\mathrm{sd} \approx 0.040$, menor en un factor de $\sqrt{133/16} \approx 2.9\times$).

<!--en:4d084765-->
- **Distribución a priori no conjugada ($\eta \sim \mathcal{N}(0, 1)$ sobre el logaritmo del cociente de probabilidades):** Por cambio de variables, $p(\theta) = \frac{\phi(\eta)}{\theta(1-\theta)}$ no es una densidad beta, pero en 1D una cuadrícula fina normaliza $p(\theta)P(x\mid\theta)$ directamente:

<!--en:7801c83b-->
::: {.slide title="Conjugación universal y suavizado de Dirichlet"}

<!--en:2fbb70db-->
[Distribuciones a priori generales de la familia exponencial]{.kicker}

<!--en:988f871a-->
**Proposición (distribución a priori conjugada universal):** Toda verosimilitud de la familia exponencial $p(\mathbf{x} \mid \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ admite una distribución a priori conjugada parametrizada por una suma de pseudoestadísticos $\boldsymbol{\nu} \in \mathbb{R}^d$ y un pseudotamaño muestral $\kappa > 0$:

<!--en:8906cc36-->
| Par conjugado | Densidad a priori | Datos observados ($n$ realizaciones aleatorias) | Actualización a posteriori | Aplicación práctica en aprendizaje automático |

<!--en:7f97e97a-->
| **Beta-binomial** | $\mathrm{Beta}(\theta \mid a, b)$ | $x$ caras, $n - x$ cruces | $\mathrm{Beta}(a + x,\ b + n - x)$ | Exactitud binaria y tasas de clics en pruebas A/B |

<!--en:fcf0ad5f-->
| **Gamma-Poisson** | $\mathrm{Gamma}(\lambda \mid a, b)$ | Recuento total $\sum_{i=1}^n x_i$ | $\mathrm{Gamma}(a + \sum_i x_i,\ b + n)$ | Estimación de tasas de llegada ($a$ sucesos en $b$ ventanas) |

<!--en:3aae0783-->
| **Dirichlet-multinomial** | $\mathrm{Dir}(\mathbf{p} \mid \mathbf{a}) \propto \prod_{k=1}^K p_k^{a_k - 1}$ | Vector de recuentos por clase $\mathbf{x}$ | $\mathrm{Dir}(\mathbf{a} + \mathbf{x})$ | **Suavizado de suma uno:** Recuentos $(3,0,1)$ con $\mathrm{Dir}(\mathbf{1}) \to$ media $(4/7, 1/7, 2/7) \ne 0$ |

<!--en:19d0e625-->
::: {.slide title="Repaso de conceptos: cumulantes, GLM y conjugación"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:cad67d0d-->
Tres problemas para comprobar el dominio de la familia exponencial:

<!--en:f7aba96d-->
1. **Momentos a partir de la función log-partición:** La distribución exponencial $\mathrm{Exp}(\lambda)$ tiene $T(x) = x$, parámetro natural $\eta = -\lambda < 0$ y $A(\eta) = -\log(-\eta)$. Calcular $A'(\eta)$ y $A''(\eta)$ para recuperar $\mathbb{E}[X]$ y $\mathrm{Var}(X)$.

<!--en:dc5fd1c0-->
2. **Paso de gradiente de un GLM de Poisson:** Un modelo de regresión de Poisson con enlace canónico ($\hat{\lambda} = e^\eta$ con $\eta = \mathbf{w}^\top\mathbf{x}$) predice $\hat{\lambda} = 3$ para la entrada $\mathbf{x}$ y observa el recuento $y = 5$. ¿Cuál es el gradiente de la log-verosimilitud negativa respecto a $\eta$ y respecto a $\mathbf{w}$?

<!--en:834924b9-->
3. **Suavizado de suma uno con Dirichlet:** Un vocabulario de 4 palabras tiene recuentos observados $\mathbf{x} = (5, 0, 1, 0)$ ($n = 6$). ¿Cuál es el vector de probabilidades de máxima verosimilitud frente a la media a posteriori bajo una distribución a priori uniforme $\mathrm{Dir}(1, 1, 1, 1)$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:a54dffd4-->
1. $A'(\eta) = -\frac{1}{\eta} = \mathbf{\frac{1}{\lambda} = \mathbb{E}[X]}$, y $A''(\eta) = \frac{1}{\eta^2} = \mathbf{\frac{1}{\lambda^2} = \mathrm{Var}(X)}$.

<!--en:3dcfc7a4-->
2. Por $\nabla_\eta \mathcal{L} = \mu - T(y)$, el gradiente respecto a $\eta$ es **$3 - 5 = -2$**, y respecto a $\mathbf{w}$ es **$-2\mathbf{x}$** (por lo que el descenso de gradiente aumenta $\eta$ y acerca $\hat{\lambda}$ a $5$).

<!--en:a3bdbeb2-->
3. $\hat{\mathbf{p}}_{\mathrm{MLE}} = (5/6, 0, 1/6, 0)$ asigna probabilidad cero a las palabras no observadas. La distribución a posteriori para $\mathrm{Dir}(1,1,1,1)$ es $\mathrm{Dir}(6, 1, 2, 1)$, con media a posteriori **$(0.6, 0.1, 0.2, 0.1)$**.

<!--en:4f655948-->
::: {.slide title="Resumen: la familia exponencial"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:0b8311d5-->
| Propiedad central | Enunciado matemático | Resultado en la moneda / referencia | Relevancia en aprendizaje profundo |

<!--en:8b294cd7-->
| **Forma canónica** | $p(\mathbf{x}\mid\boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top T(\mathbf{x}) - A(\boldsymbol{\eta}))$ | Bernoulli: $\eta = \log\frac{p}{1-p}$, $A(\eta) = \log(1+e^\eta)$ | Unifica Bernoulli, categórica, gaussiana y Poisson |

<!--en:316cb7d6-->
| **Estadísticos suficientes** | $\prod_{i=1}^n p(\mathbf{x}_i\mid\boldsymbol{\eta}) \propto \exp(\boldsymbol{\eta}^\top \sum_i T(\mathbf{x}_i) - nA(\boldsymbol{\eta}))$ | El total de caras $\sum_i x_i = 9$ concentra toda la información | Comprime conjuntos de datos arbitrarios en sumas de tamaño fijo |

<!--en:695d4855-->
| **Entropía máxima** | $H_h[q] = H_h[p] - D_{\mathrm{KL}}(q \| p) \le H_h[p]$ cuando $\mathbb{E}_q[T]=\mathbb{E}_p[T]$ | Dado cargado ($\mathbb{E}=4.5$): inclinación exponencial $p_k \propto e^{0.371k}$ | Explica por qué surgen gaussiana, Poisson y Boltzmann |

<!--en:388932f6-->
| **Derivadas de cumulantes** | $\nabla A(\boldsymbol{\eta}) = \mathbb{E}[T(\mathbf{x})]$; $\nabla^2 A(\boldsymbol{\eta}) = \mathrm{Cov}(T(\mathbf{x})) \succeq \mathbf{0}$ | Poisson $A(\eta) = e^\eta \implies \text{mean} = \text{var} = \lambda$ | Demuestra que $A(\boldsymbol{\eta})$ y la log-verosimilitud negativa son globalmente convexas |

<!--en:ad1b747e-->
| **Igualación de momentos y GLM** | $\nabla A(\hat{\boldsymbol{\eta}}) = \bar{T}$; $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{x}(\boldsymbol{\mu}(\mathbf{x}) - T(y))^\top$ | $\mathrm{sigmoid}(\hat{\eta}) = 9/13$; diverge si $\bar{T} \in \{0, 1\}$ | Gradiente universal de la capa de salida para distintas pérdidas |

<!--en:6e7283ad-->
| **Softmax y conjugación** | $\operatorname{argmax}_k(z_k + T\epsilon_k) \sim \mathrm{softmax}(\mathbf{z}/T)$; $\boldsymbol{\nu} \to \boldsymbol{\nu}+\sum_i T_i$ | $\mathrm{Beta}(1,1) \to \mathrm{Beta}(10,5)$, media $2/3$ | Muestreo Gumbel-max, temperatura y suavizado de Laplace |
