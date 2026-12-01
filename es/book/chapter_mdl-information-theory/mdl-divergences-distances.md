<!--en:949c2ad4-->
# f-divergencias

<!--en:5590f6c1-->
A lo largo de este libro, cada vez que ajustamos un modelo por máxima
verosimilitud, medimos qué tan bien concuerda con los datos con un solo número:
la divergencia KL. Sin embargo, como vimos al final de la
:numref:`sec_mdl-information_theory`, la divergencia KL tiene un punto ciego
evidente: salta a infinito en cuanto un modelo asigna probabilidad cero a un
evento que realmente ocurre. Un clasificador rara vez tropieza con este problema,
porque una capa softmax nunca produce un cero exacto. En cambio, una red
generativa que lleva un vector de ruido de baja dimensión al espacio de imágenes
lo sufre de inmediato, ya que sus muestras viven en una superficie delgada dentro
de ese espacio que puede no tocar en absoluto los datos reales. ¿De qué otras
formas podemos comparar dos distribuciones y qué comparaciones logran distinguir
un modelo casi correcto de uno muy alejado?

<!--en:680cfe59-->
El ejemplo más sencillo posible ya muestra qué puede fallar. Supongamos que los
datos se concentran en un único punto, $P = \delta_0$, mientras que el modelo
coloca toda su masa en un único punto a una distancia $d$, $Q = \delta_d$.
Intuitivamente, un modelo en $d = 0.01$ está casi en el blanco y uno en
$d = 100$ está muy lejos, de modo que una pérdida útil debería distinguirlos. La
:numref:`tab_mdl-point-mass-table` muestra los valores que devuelven cinco
comparaciones estándar.

<!--en:bc775f45-->
:Cinco comparaciones entre las masas puntuales $\delta_0$ y $\delta_d$. La fila de MMD utiliza la función núcleo RBF con escala de longitud $1$.

<!--en:6e8a594e-->
| comparación | $d = 0.01$ | $d = 1$ | $d = 100$ |

<!--en:aa88dc72-->
| divergencia KL $D_{\textrm{KL}}(P\|Q)$ | $\infty$ | $\infty$ | $\infty$ |

<!--en:ba9a6195-->
| divergencia de Jensen-Shannon | $\log 2$ | $\log 2$ | $\log 2$ |

<!--en:f1c9f3e1-->
| distancia de variación total | $1$ | $1$ | $1$ |

<!--en:0e7c00fd-->
| discrepancia máxima de medias $\textrm{MMD}^2$ | $0.0001$ | $0.79$ | $2.00$ |

<!--en:0c7949ed-->
| distancia de Wasserstein $W_1$ | $0.01$ | $1$ | $100$ |

<!--en:b20f00b9-->
Observemos la tabla con atención: tres de las cinco filas no cambian al variar
$d$. Un modelo entrenado con cualquiera de esas tres recibe la misma pérdida en
$d = 0.01$ que en $d = 100$ y, por tanto, un gradiente nulo respecto a $d$. La
red generativa antagónica (GAN) original del :numref:`chap_gans` se encontraba
en esta misma situación, ya que su función objetivo se reduce a la fila de
Jensen-Shannon salvo constantes.

<!--en:8668418c-->
Esas tres filas inmóviles pertenecen a una misma familia. La divergencia KL
compara $P$ y $Q$ mediante la razón $p/q$ de sus densidades. Si mantenemos esa
razón de densidades y variamos la función convexa aplicada a ella, obtenemos una
amplia familia denominada *f-divergencias*. Todos sus miembros comparten una
misma demostración de no negatividad, un mismo método de estimación a partir de
muestras y una misma razón estructural por la cual son ciegos a la distancia $d$.
Las otras dos filas, que sí varían con $d$, evitan por completo la razón de
densidades; las estudiaremos en la :numref:`sec_mdl-test-functions-transport`.

<!--en:7462d368-->
Una vez presentada la familia, abordaremos tres preguntas recurrentes en el
aprendizaje profundo. Primero, ¿importa qué distribución ocupa el primer lugar
en la divergencia KL, si los datos como en máxima verosimilitud o el modelo como
en inferencia variacional (:numref:`sec_mdl-fwd-vs-rev-kl`)? Segundo, ¿qué
garantiza en realidad una divergencia pequeña a quien intenta distinguir $P$ de
$Q$ (:numref:`sec_mdl-tv-pinsker`)? Tercero, ¿qué podemos seguir calculando cuando
ambas distribuciones se conocen solo mediante muestras
(:numref:`sec_mdl-f-gan-dual`)? La :numref:`sec_mdl-coding-compression` concluyó
con esta última pregunta, y el entrenamiento adversarial descansa sobre su
respuesta.

<!--en:eb807b32-->
En toda esta sección los logaritmos son naturales, de modo que las divergencias
KL y de Jensen-Shannon se miden en nats. Escribimos $P$ para la distribución de
los datos o distribución objetivo y $Q$ para el modelo, $p$ y $q$ para sus
funciones de masa de probabilidad o densidades, y $u = p/q$ para su *razón de
densidades* (en inglés, density ratio).

<!--en:d91be9ae-->
Podemos comprobar directamente en código cada elemento de la
:numref:`tab_mdl-point-mass-table`. La celda siguiente representa $\delta_0$ y
$\delta_d$ como los vectores de probabilidad $(1, 0)$ y $(0, 1)$ sobre el
soporte de dos puntos $\{0, d\}$, y evalúa cada comparación a partir de su
definición. Tres de estas definiciones aparecen en esta sección y las otras dos
en la siguiente.

<!--en:ff87e4b2-->
## La familia de las f-divergencias

<!--en:26ce30b4-->
Antes de generalizar la divergencia KL, fijemos las propiedades mínimas que
debería cumplir cualquier comparación entre dos distribuciones. La familia de
las f-divergencias surge entonces de manera natural al preguntarnos qué
ingredientes utiliza realmente la demostración de no negatividad de la
divergencia KL.

<!--en:82996d4e-->
### Divergencias y métricas

<!--en:99ce8e45-->
Como mínimo, una «distancia entre distribuciones» debería anularse cuando ambas
distribuciones coinciden y mantenerse estrictamente positiva cuando difieren.
Una **divergencia** es cualquier función de dos distribuciones con esta
propiedad:

<!--en:9ecde5d7-->
No se exige nada más. Una **métrica**, como la distancia euclidiana
$\|\mathbf{x} - \mathbf{y}\|$ entre dos vectores (:numref:`sec_linear-algebra`),
debe ser además simétrica, $D(P, Q) = D(Q, P)$, y cumplir la desigualdad
triangular, $D(P, R) \leq D(P, Q) + D(Q, R)$. La divergencia KL es una
divergencia: la desigualdad de Gibbs (:numref:`sec_mdl-information_theory`)
garantiza que $D_{\textrm{KL}}(P\|Q) \geq 0$, con igualdad solo cuando $P = Q$.
Sin embargo, incumple ambos axiomas de métrica, y un par de gaussianas
univariantes muestra ambos fallos de inmediato. Como calculamos en aquella
sección, la divergencia KL entre dos gaussianas es

<!--en:f9bd0b20-->
Para $P = \mathcal{N}(0, 1)$ y $Q = \mathcal{N}(0, 4)$, esta fórmula da
$D_{\textrm{KL}}(P\|Q) \approx 0.318$ nats en un sentido y
$D_{\textrm{KL}}(Q\|P) \approx 0.807$ nats en el otro, por lo que KL no es
simétrica. La desigualdad triangular falla por un motivo distinto. Tomemos tres
gaussianas de varianza unitaria centradas en $0$, $1$ y $2$: la fórmula arroja
$D_{\textrm{KL}} = \tfrac{1}{2}$ para cada par adyacente, pero $2$ para el par
exterior, y $2 > \tfrac{1}{2} + \tfrac{1}{2}$. Como KL crece como el *cuadrado*
de la distancia entre las medias, se comporta como una distancia euclidiana al
cuadrado y no como una longitud verdadera.

<!--en:bc19e042-->
Ninguno de los dos fallos necesita arreglo. Minimizar una divergencia no
requiere simetría ni desigualdad triangular, y la asimetría de KL resulta ser
una decisión de modelado genuina (:numref:`sec_mdl-fwd-vs-rev-kl`). Con todo,
cada vez que una demostración necesita encadenar comparaciones de $P$ a $Q$ y de
$Q$ a $R$, la desigualdad triangular se vuelve indispensable. Por suerte, la
familia que vamos a construir también incluye verdaderas métricas.

<!--en:77fa242b-->
### La plantilla de las f-divergencias

<!--en:649f569c-->
La desigualdad de Gibbs es lo que convierte a KL en una divergencia válida.
Examinemos su demostración con detenimiento, porque cualquier otra función que
comparta esas dos mismas propiedades también producirá una divergencia.

<!--en:f0c1afb4-->
Primero, reescribamos KL como una esperanza bajo $Q$ de una función de la razón
de densidades $u(x) = p(x)/q(x)$:

<!--en:721b18fb-->
Vista así, KL pondera cada resultado según $Q$ y penaliza su razón de densidades
mediante la función $u \log u$. Comprobemos esta fórmula en nuestro ejemplo
recurrente de la :numref:`sec_mdl-information_theory`, el par discreto
$P = (0.6, 0.3, 0.1)$ y $Q = (0.2, 0.5, 0.3)$. Aquí las razones son $u = 3$,
$0.6$ y $\tfrac13$, ponderadas por $0.2$, $0.5$ y $0.3$:

<!--en:3220e14c-->
lo que coincide con la divergencia KL que obtuvimos antes.

<!--en:e72e2b7f-->
Segundo, examinemos la demostración de no negatividad. En la
:numref:`sec_mdl-information_theory`, aplicamos la desigualdad de Jensen una vez
a $-\log(q/p)$ bajo $P$. Si aplicamos ese mismo argumento de un solo paso bajo
$Q$ sobre la función $u \log u$, solo necesitamos dos hechos: la función es
convexa y vale cero en $u = 1$. Nada nos impide sustituir $u \log u$ por
cualquier función con esas dos propiedades. Sea
$f : (0, \infty) \to \mathbb{R}$ una función convexa con $f(1) = 0$, y definamos
$f(0) = \lim_{u \downarrow 0} f(u)$, que puede ser $+\infty$. Supongamos por
ahora que $p(x) = 0$ siempre que $q(x) = 0$, lo que se escribe $P \ll Q$, de
modo que una esperanza bajo $Q$ ve toda la masa de $P$. La **f-divergencia** de
$P$ respecto a $Q$ es :cite:`Csiszar.1967`

<!--en:fb3f5742-->
Punto a punto, la razón $u = p/q$ mide en qué medida $P$ sobrerrepresenta o
subrepresenta $x$ respecto a $Q$, y $f$ asigna una penalización que se anula
cuando $u = 1$. Llamamos a $f$ la *función de divergencia*. Gran parte de la
bibliografía la denomina generador de la divergencia, y nuestro código más
adelante guarda estas funciones en un diccionario llamado `generators`. En la
prosa, sin embargo, reservamos la palabra *generador* para una red que produce
muestras, como en la :numref:`sec_gan_objectives`.

<!--en:4541be03-->
Para precisar cuándo se anula la divergencia, necesitamos un ligero
refinamiento de la convexidad: decimos que $f$ es *estrictamente convexa en
$1$* si existe una recta que pasa por $(1, 0)$ y queda estrictamente por debajo
de $f$ en todo otro punto, es decir, $f(u) > c\,(u - 1)$ para todo $u \neq 1$ y
alguna pendiente $c$.

<!--en:8e09e209-->
**Proposición (no negatividad).** *Para cualquier función convexa $f$ con
$f(1) = 0$ y $P \ll Q$,*

<!--en:1020c70b-->
*y si $f$ es estrictamente convexa en $1$, entonces $D_f(P\|Q) = 0$ si y solo si
$P = Q$.*

<!--en:cf32a969-->
**Demostración.** La desigualdad de Jensen (:numref:`subsec_mdl-jensen`)
establece que $\mathbb{E}[f(U)] \geq f(\mathbb{E}[U])$ para toda función convexa
$f$ y toda variable aleatoria $U$. Apliquémosla a $U = u(x)$ con $x \sim Q$.
Todo descansa en una única identidad: la razón de densidades tiene media uno
bajo $Q$, ya que $\mathbb{E}_Q[u] = \sum_x q(x)\, p(x)/q(x) = \sum_x p(x) = 1$.
Por tanto,

<!--en:b1486db0-->
Para el caso de igualdad, tomemos la recta de apoyo $c\,(u - 1)$ que queda
estrictamente por debajo de $f$ fuera de $1$. Entonces
$D_f(P\|Q) \geq \mathbb{E}_Q[c\,(u - 1)] = 0$, y la diferencia es la esperanza
de $f(u) - c\,(u - 1)$, que es estrictamente positiva siempre que $u \neq 1$. De
aquí que $D_f(P\|Q) = 0$ obligue a que $u(x) = 1$ en todo $x$ con $q(x) > 0$, es
decir, $P = Q$. $\blacksquare$

<!--en:1950d86f-->
La identidad $\mathbb{E}_Q[u] = 1$ que impulsó esta demostración tiene una
segunda consecuencia práctica que usaremos repetidamente: sumar cualquier
múltiplo $c\,(u - 1)$ a $f$ deja inalterada cualquier divergencia, porque
$\mathbb{E}_Q[c\,(u - 1)] = 0$. Por ejemplo, las funciones $u \log u$ y
$u \log u - u + 1$ definen la misma divergencia KL.

<!--en:1c818a77-->
Hasta aquí supusimos $P \ll Q$, pero nuestro ejemplo inicial de masas puntuales
incumple esa condición. Un modelo generativo comienza su entrenamiento en ese
mismo régimen, con sus muestras y los datos en regiones disjuntas, así que
debemos extender $D_f$ para manejar ceros en $q$. Los resultados con
$p(x) = q(x) = 0$ no aportan nada. Donde $p(x) = 0 < q(x)$, la contribución es
$q(x)\, f(0)$, tal como ya indica la definición. Donde $q(x) = 0 < p(x)$, la
razón diverge, por lo que definimos la contribución como el límite de
$q\, f(p/q)$ cuando $q \downarrow 0$. Al sustituir $t = p/q$ esto se reescribe
como $p\, f(t)/t$, cuyo límite es $p(x)\, f'(\infty)$, con
$f'(\infty) := \lim_{t \to \infty} f(t)/t$. Para una función convexa $f$, la
secante $f(t)/t$ y la derivada $f'(t)$ tienen el mismo límite en el infinito, lo
que explica la notación. Tanto $f(0)$ como $f'(\infty)$ pueden ser $+\infty$.

<!--en:9704bf33-->
Apliquemos ahora esta regla a las masas puntuales $\delta_0$ y $\delta_d$ para
cualquier $d \neq 0$. En $x = 0$ tenemos $q = 0 < p = 1$, y en $x = d$ tenemos
$p = 0 < q = 1$, de modo que

<!--en:f2fb3d0b-->
Observemos que $d$ ya no aparece en el miembro derecho. Esto demuestra algo
mucho más fuerte de lo que mostraba la :numref:`tab_mdl-point-mass-table` por
sí sola: *toda* f-divergencia es constante sobre soportes disjuntos. No puede
distinguir un fallo cercano de uno lejano, de modo que un modelo entrenado con
ella recibe gradiente cero respecto a la distancia que separa los soportes. Para
KL, $f(u) = u \log u$ da $f(0) = 0$ y
$f'(\infty) = \lim_{t \to \infty} \log t = \infty$, lo que reproduce la primera
fila de la :numref:`tab_mdl-point-mass-table`. Las otras dos filas inmóviles se
obtienen en cuanto escribimos sus funciones de divergencia.

<!--en:8092dc62-->
### Funciones de divergencia habituales

<!--en:f622d520-->
Cada fila de la :numref:`tab_mdl-f-div-generators` corresponde a una elección de
$f$, y la :numref:`fig_mdl-f-div-generators` representa seis de estas curvas
juntas. La columna $f''(1)$, que registra la curvatura en $u = 1$, tendrá un
papel central en la subsección siguiente.

<!--en:707a8742-->
:Funciones de divergencia habituales. Cada fila indica la función $f$ de una divergencia, su curvatura en $u = 1$, si la divergencia es simétrica y si ella (o su raíz cuadrada) es una métrica.

<!--en:8c37f10f-->
| Divergencia | $f(u)$ | $f''(1)$ | ¿Simétrica? | ¿Métrica? |

<!--en:efbacb76-->
| Kullback-Leibler (directa) | $u \log u$ | $1$ | no | no |

<!--en:e6d7146a-->
| KL inversa | $-\log u$ | $1$ | no | no |

<!--en:e24bc821-->
| $\chi^2$ de Pearson | $(u - 1)^2$ | $2$ | no | no |

<!--en:7ec89116-->
| Hellinger al cuadrado $d_{\mathrm{H}}^2$ | $(\sqrt{u} - 1)^2$ | $\tfrac12$ | sí | $d_{\mathrm{H}}$ es una métrica |

<!--en:359cffef-->
| variación total | $\tfrac{1}{2}\lvert u - 1 \rvert$ | ninguna (vértice) | sí | sí |

<!--en:10b5f4f5-->
| Jensen-Shannon | $\tfrac{u}{2} \log u - \tfrac{u+1}{2} \log \tfrac{u+1}{2}$ | $\tfrac14$ | sí | $\sqrt{\textrm{JS}}$ es una métrica |

<!--en:d71b73d7-->
| $\alpha$-divergencia ($\alpha \neq 0, 1$) | $\dfrac{u^\alpha-\alpha u+\alpha-1}{\alpha(\alpha-1)}$ | $1$ | solo en $\alpha = \tfrac{1}{2}$ | raíz cuadrada en $\alpha = \tfrac{1}{2}$ |

<!--en:a5fe3676-->
![Seis funciones de divergencia, con las curvas suaves desplazadas por $f'(1)(u-1)$ para que cada una toque el cero tangencialmente en $u=1$ sin alterar su divergencia. Cerca de $u=1$ las curvas suaves son parábolas con las curvaturas $1, 1, 2, \tfrac12, \tfrac14$ indicadas en la tabla, mientras que la variación total presenta un vértice agudo. Lejos de $u=1$ penalizan el desacuerdo de maneras muy distintas: la KL inversa diverge cuando $u \to 0$, KL y $\chi^2$ crecen superlinealmente, y la variación total crece linealmente.](../img/mdl-it-f-div-generators.svg)

<!--en:46af4513-->
La **KL inversa** usa $f(u) = -\log u$, porque
$\mathbb{E}_Q[-\log(p/q)] = \mathbb{E}_Q[\log(q/p)] = D_{\textrm{KL}}(Q\|P)$.
Intercambiar los argumentos de KL equivale, por tanto, a otra elección de $f$,
de modo que ambos sentidos aparecen juntos en la misma tabla. El ejercicio
:exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`a proporciona la
receta general para intercambiar los argumentos de cualquier f-divergencia.

<!--en:9dedb414-->
La **variación total** usa $f(u) = \tfrac{1}{2}|u - 1|$, que se simplifica a
$\sum_x q(x)\, \tfrac12 |p(x)/q(x) - 1| = \tfrac{1}{2}\sum_x |p(x) - q(x)|$. La
denotamos por $\textrm{TV}(P, Q)$. Equivale a la mitad de la distancia $\ell_1$
entre los vectores de probabilidad; en nuestro par de ejemplo,
$\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.4$. En la
:numref:`sec_mdl-tv-pinsker` analizaremos qué significa este número para
distinguir $P$ de $Q$. En las masas puntuales, su función de divergencia da
$f(0) + f'(\infty) = \tfrac12 + \tfrac12 = 1$, lo que explica la tercera fila de
la :numref:`tab_mdl-point-mass-table`.

<!--en:223f7b9d-->
La **divergencia $\chi^2$ de Pearson** usa la parábola $f(u) = (u - 1)^2$, lo que
da $\chi^2(P\|Q) = \sum_x q(x)\,\big(p(x)/q(x) - 1\big)^2
= \sum_x (p(x) - q(x))^2 / q(x)$. En el par de ejemplo, su valor es
$0.16/0.2 + 0.04/0.5 + 0.04/0.3 = 1.0133$. Observemos con cuánto peso se
penaliza una discrepancia donde $Q$ es pequeña: el primer resultado por sí solo,
donde $q = 0.2$, aporta $0.8$ del total.

<!--en:1f5b448a-->
La **divergencia de Jensen-Shannon** :cite:`Lin.1991` simetriza KL comparando
ambas distribuciones con su mezcla equilibrada $M = \tfrac{1}{2}(P + Q)$ (con
función de masa $m$):

<!--en:29f6f94c-->
Como $M$ coloca masa en todo punto donde $P$ o $Q$ lo hacen, las razones $p/m$ y
$q/m$ nunca divergen: $p/m = 2p/(p + q) \leq 2$, así que cada término KL es a lo
sumo $\log 2$. Por tanto, JS es simétrica y acotada,
$0 \leq \textrm{JS}(P, Q) \leq \log 2$, y alcanza su techo $\log 2$ solo cuando
$P$ y $Q$ tienen soportes disjuntos (donde $p/m = 2$ siempre que $p > 0$). Resulta
notable que su raíz cuadrada sea una métrica verdadera
:cite:`Endres.Schindelin.2003`. Al expresar la :eqref:`eq_mdl-js-def` en función
de la razón $u$ se obtiene la función de divergencia de la tabla (ejercicio
:exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`c), que cumple
$f(0) = f'(\infty) = \tfrac12 \log 2$. Su suma es $\log 2$, la segunda fila de
la :numref:`tab_mdl-point-mass-table`. Nuestra única identidad
$D_f(\delta_0\|\delta_d) = f(0) + f'(\infty)$ ha explicado así las tres filas
inmóviles.

<!--en:c956e313-->
La **divergencia de Hellinger al cuadrado** es
$d_{\mathrm{H}}^2(P, Q) = \sum_x \big(\sqrt{p(x)} - \sqrt{q(x)}\big)^2$. Su raíz
cuadrada $d_{\mathrm{H}}$ es la distancia euclidiana entre los vectores
$\sqrt{p}$ y $\sqrt{q}$, lo que convierte de inmediato a $d_{\mathrm{H}}$ en una
métrica (ejercicio
:exref:`ex_mdl-divergences-distances-prove-that-total-variation`b).

<!--en:b34e944d-->
La última fila de la tabla es una familia continua dentro de la familia, las
**$\alpha$-divergencias** :cite:`Amari.2016`, generadas por

<!--en:f2e99370-->
Para todo $\alpha \neq 0, 1$, esta función es convexa con $f_\alpha(1) = 0$ y
curvatura $f_\alpha''(1) = 1$. Cuando $\alpha \to 1$ tiende a
$u\log u - u + 1$, y cuando $\alpha \to 0$ tiende a $-\log u + u - 1$. Como
sumar un múltiplo de $u - 1$ no altera ninguna divergencia, ambos límites
recuperan la KL directa y la KL inversa. A mitad de camino, en
$\alpha = \tfrac12$, obtenemos $2(\sqrt{u} - 1)^2$ (el doble de Hellinger al
cuadrado), mientras que $\alpha = 2$ da la mitad de $\chi^2$. Así, un solo
parámetro $\alpha$ interpola suavemente desde la KL inversa, pasando por
Hellinger, hasta la KL directa y luego hasta $\chi^2$ (el ejercicio
:exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d conecta esta
familia con la divergencia de Rényi).

<!--en:1a4a0959-->
Evaluemos las seis primeras filas en nuestro par de ejemplo en ambos órdenes de
los argumentos. KL debería imprimir $0.396$ y $0.365$ nats, como en la
:numref:`sec_mdl-information_theory`, mientras que TV y $\chi^2(P\|Q)$ deberían
coincidir con los cálculos manuales anteriores.

<!--en:c4634e5f-->
Como era de esperar, la fila de KL es asimétrica y la de KL inversa es la misma
fila de KL con las columnas intercambiadas. La fila de $\chi^2$ también es
asimétrica ($1.0133$ frente a $0.8000$). En cambio, Hellinger al cuadrado
($0.1862$), TV ($0.4$) y JS son simétricas, con JS en $0.0911$ nats, muy por
debajo de su techo $\log 2 \approx 0.693$. Seis divergencias han examinado el
mismo par de distribuciones y han devuelto valores que abarcan un orden de
magnitud, de $0.09$ a $1.01$. Sin embargo, si multiplicamos KL por $2$,
Hellinger al cuadrado por $4$ y JS por $8$, los tres valores tras el cambio de
escala son $0.79$, $0.74$ y $0.73$. ¿Por qué casi coinciden tres funciones tan
distintas de la razón de densidades y de dónde salieron los factores $2$, $4$ y
$8$?

<!--en:148febe2-->
### La forma cuadrática local

<!--en:8e6b00c9-->
Las curvas de la :numref:`fig_mdl-f-div-generators` se comportan de formas muy
distintas lejos de $u = 1$. Sin embargo, cerca de $u = 1$ colapsan en una sola
función salvo un factor constante, lo que constituye quizá la propiedad más
sorprendente de toda la familia. Nada de lo que sigue en esta sección depende de
esta subsección, por lo que puede omitirse en una primera lectura.

<!--en:fe3da86a-->
Como sumar un término lineal $c\,(u - 1)$ deja intacta cualquier divergencia, ni
el valor $f(1) = 0$ ni la pendiente $f'(1)$ afectan a $D_f$. La primera
propiedad que distingue una función de divergencia suave de otra es su curvatura
$f''(1)$. Cerca de $u = 1$, toda función suave $f$ se parece a la parábola
$\tfrac12 f''(1)(u - 1)^2$, y la esperanza de $(u - 1)^2$ bajo $Q$ no es otra
cosa que la divergencia $\chi^2$,
$\mathbb{E}_Q[(u - 1)^2] = \sum_x (p(x) - q(x))^2/q(x)$. Sea
$r = \max_x |u(x) - 1|$ la medida de cuánto se aleja de $1$ la razón de
densidades.

<!--en:ac01e00d-->
**Proposición (forma cuadrática local).** *Sean $P \ll Q$ y $0 < r < 1$.
Supongamos que $f$ es tres veces diferenciable en $[1 - r, 1 + r]$ con
$|f'''| \leq B$ en ese intervalo, y que $|u(x) - 1| \leq r$ para todo $x$ con
$q(x) > 0$. Entonces*

<!--en:232b9793-->
**Demostración.** Como $f(1) = 0$, el teorema de Taylor con resto da
$f(u) = f'(1)(u - 1) + \tfrac12 f''(1)(u - 1)^2 + R(u)$, con
$|R(u)| \leq B |u - 1|^3 / 6$. Tomemos $\mathbb{E}_Q$ término a término. El
término lineal se anula porque $\mathbb{E}_Q[u - 1] = 0$, lo que elimina la
única diferencia de primer orden entre distintas funciones $f$. El término
cuadrático pasa a ser $\tfrac12 f''(1)\, \chi^2(P\|Q)$, y el resto cumple
$\mathbb{E}_Q|R| \leq \tfrac{B}{6}\,\mathbb{E}_Q|u - 1|^3 \leq \tfrac{B r}{6}\, \mathbb{E}_Q(u - 1)^2 = \tfrac{B r}{6}\,\chi^2$.
$\blacksquare$

<!--en:a96be2ff-->
En resumen, $D_f \approx \tfrac12 f''(1)\, \chi^2$ con un error relativo
proporcional a $r$: siempre que $P$ está cerca de $Q$, todas las f-divergencias
suaves son múltiplos escalares entre sí. Los factores $2$, $4$ y $8$ que
aplicamos a KL, Hellinger al cuadrado y JS son exactamente $2/f''(1)$, y el
valor que aproximan los tres productos es $\chi^2(P\|Q) = 1.013$. En nuestro par
de ejemplo aún quedan cerca de una cuarta parte por debajo, lo que no sorprende:
la razón mayor es $3$, así que $r = 2$, fuera de la hipótesis $r < 1$ de la
proposición. Para ver cómo se ajusta la aproximación cuadrática, deslicemos $P$
hacia $Q$ a lo largo del segmento $P_t = Q + t\,(P - Q)$. Esto escala cada
$u - 1$ por $t$, de modo que $r = 2t$. Para cuatro divergencias suaves,
imprimimos el cociente
$D_f(P_t\|Q) / \big(\tfrac12 f''(1)\, \chi^2(P_t\|Q)\big)$, que debería
converger a $1$ a una velocidad proporcional a $t$.

<!--en:01412936-->
En $t = 0.5$, las cuatro divergencias se sitúan aproximadamente entre el $75\%$
y el $85\%$ de sus aproximaciones cuadráticas; en $t = 0.1$ superan el $91\%$, y
en $t = 0.01$ superan el $99\%$. Entre las dos últimas filas, $t$ se reduce en
un factor de diez y cada déficit disminuye también casi en un factor de diez, en
consonancia con el factor lineal $r$ de la proposición. La cota en sí es
conservadora: para KL en $t = 0.1$ tenemos $r = 0.2$ y
$|f'''(u)| = 1/u^2 \leq 1/0.8^2$, lo que permite un error relativo de
aproximadamente el $10\%$, mientras que la brecha real es solo del $4\%$. La
conclusión para la optimización es práctica: las f-divergencias suaves discrepan
de forma apreciable únicamente entre distribuciones lejanas, que es el régimen
inicial del entrenamiento cuando el modelo aún está lejos de los datos.

<!--en:76c088bc-->
Dentro de una familia paramétrica, esta forma cuadrática local común está regida
por la matriz de información de Fisher
$\mathbf{I}(\boldsymbol{\theta}) = \mathbb{E}\big[\nabla_{\boldsymbol{\theta}}
\log q_{\boldsymbol{\theta}}\, \nabla_{\boldsymbol{\theta}} \log
q_{\boldsymbol{\theta}}^\top\big]$ de la :numref:`sec_mdl-maximum_likelihood`.
Para un paso pequeño de parámetros $\mathbf{h}$, la razón de densidades de
$q_{\boldsymbol{\theta} + \mathbf{h}}$ respecto a $q_{\boldsymbol{\theta}}$ se
desarrolla como
$u \approx 1 + \mathbf{h}^\top \nabla_{\boldsymbol{\theta}} \log q_{\boldsymbol{\theta}}$.
Por tanto,
$\chi^2(q_{\boldsymbol{\theta} + \mathbf{h}}\| q_{\boldsymbol{\theta}}) =
\mathbb{E}[(u - 1)^2] \approx \mathbf{h}^\top \mathbf{I}(\boldsymbol{\theta})\,
\mathbf{h}$, de modo que toda $D_f$ suave tiene hessiana
$f''(1)\, \mathbf{I}(\boldsymbol{\theta})$ en $\mathbf{h} = \mathbf{0}$. El
gradiente natural de la :numref:`sec_mdl-adaptive-stochastic-methods`, aunque
suele motivarse a partir de la divergencia KL, produciría la misma actualización
bajo cualquier f-divergencia suave. La variación total es la única excepción de
nuestra tabla: su función de divergencia tiene un vértice en $u = 1$ y carece de
segunda derivada allí, y el ejercicio
:exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`b explora
cómo cambia eso su comportamiento cuando $P$ se aproxima a $Q$.

<!--en:6e2603a2-->
## KL directa y KL inversa

<!--en:51e4536b-->
La máxima verosimilitud, el criterio de entrenamiento detrás de la mayoría de
los modelos de este libro, minimiza la divergencia KL con los datos en el
primer argumento. La inferencia variacional minimiza la divergencia KL con el
modelo en el primer argumento. Ambos órdenes aparecen en filas separadas de la
:numref:`tab_mdl-f-div-generators`, y cuando ajustamos un modelo
$Q_{\boldsymbol{\theta}}$ (con densidad $q_{\boldsymbol{\theta}}$) a una
distribución objetivo $P$ que queda fuera de la familia de modelos, empujan al
modelo en direcciones opuestas:

<!--en:08c69487-->
* **KL directa**, $D_{\textrm{KL}}(P \,\|\, Q_{\boldsymbol{\theta}}) = \mathbb{E}_P[\log(p/q_{\boldsymbol{\theta}})]$,
  toma su esperanza respecto a la *distribución real*. Siempre que
  $q_{\boldsymbol{\theta}}(x) \to 0$ en un punto donde $p(x) > 0$, la
  divergencia se dispara hacia infinito. Por tanto, la KL directa *evita los
  ceros* (en inglés, zero-avoiding) o *cubre los modos* (en inglés,
  mode-covering): el modelo debe estirarse para abarcar todos los modos de los
  datos, es decir, todas las regiones donde se concentra $p$, aunque eso lo
  obligue a repartir masa sobre regiones vacías que $P$ nunca visita.

<!--en:00b76e57-->
* **KL inversa**, $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \,\|\, P) = \mathbb{E}_{Q_{\boldsymbol{\theta}}}[\log(q_{\boldsymbol{\theta}}/p)]$,
  toma su esperanza respecto al *modelo*. Aquí se penaliza fuertemente al modelo
  por colocar masa donde la distribución real no tiene ninguna, mientras que
  cualquier modo ignorado por el modelo no aporta nada a la función objetivo.
  Por tanto, la KL inversa *fuerza los ceros* (en inglés, zero-forcing) o *busca
  los modos* (en inglés, mode-seeking): el modelo se fija en la parte de la
  distribución objetivo que puede explicar bien.

<!--en:32b740e5-->
En la práctica, la elección del sentido suele quedar determinada por lo que
realmente podemos calcular. La KL directa requiere muestras de $P$ y la
densidad del modelo, y minimizarla equivale a aplicar máxima verosimilitud: la
:numref:`subsec_mdl-nll-crossentropy` muestra que la log-verosimilitud negativa
media es igual a la entropía cruzada de la distribución empírica respecto al
modelo, la cual solo difiere de la KL directa en una constante independiente de
$\boldsymbol{\theta}$. La KL inversa requiere muestras del modelo y la densidad
objetivo, y funciona incluso cuando esta última solo se conoce salvo una
constante de normalización. La inferencia variacional
(:numref:`sec_mdl-latent-em-elbo`) se encuentra en este caso: su objetivo $P$
es una distribución a posteriori con un factor de normalización intratable, por
lo que minimiza $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}}\|P)$ sobre
aproximaciones tratables $Q_{\boldsymbol{\theta}}$.

<!--en:ef060cc4-->
Sin embargo, cuando disponemos de muestras y densidades en ambos lados, el
sentido se convierte en una verdadera decisión de diseño. Una red estudiante
destilada a partir de un maestro (:numref:`sec_lm_distillation`) se extiende
para abarcar todo lo que el maestro podría decir cuando este va primero, y se
concentra en las salidas más probables del maestro cuando el estudiante va
primero. De manera similar, la penalización KL de la :numref:`sec_regularized`
coloca primero la política aprendida para mantenerla alejada de las acciones que
la política de referencia nunca toma.

<!--en:96ffbb83-->
Si la familia de modelos contiene a $P$, ambos sentidos recuperan $P$. Sus
caminos se separan cuando el modelo está *mal especificado* (en inglés,
misspecified), y el ejemplo más claro consiste en ajustar una sola gaussiana a
una mezcla bimodal. Con la KL directa ni siquiera hace falta optimizar. Como la
KL directa es igual a una constante menos $\mathbb{E}_P[\log q(X)]$, su
minimizador es la gaussiana de máxima verosimilitud con $P$ en lugar de la
distribución empírica, y la máxima verosimilitud en una familia exponencial
iguala los estadísticos suficientes esperados
(:numref:`subsec_mdl-moment-matching`): $\mu^* = \mathbb{E}_P[X]$ y
$(\sigma^*)^2 = \textrm{Var}_P(X)$, siempre que la varianza sea finita. La KL
inversa no admite una solución en forma cerrada de este tipo y puede presentar
un mínimo local distinto cerca de cada modo.

<!--en:1fdc9c50-->
Para la mezcla bimodal
$P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$, podemos
predecir de antemano el ajuste directo. Su media es $0.7(-2) + 0.3(2) = -0.8$.
Su varianza es la varianza intracomponente más la varianza entre componentes,
que para pesos $w_1$, $w_2$ y medias separadas por $\Delta$ vale
$w_1 w_2 \Delta^2$, lo que da $0.36 + 0.7 \cdot 0.3 \cdot 4^2 = 3.72$. Para el
ajuste inverso, ejecutamos un optimizador sin derivadas sobre
$\boldsymbol{\theta} = (\mu, \log\sigma)$ desde dos puntos de partida, una vez
en el origen y otra cerca del modo menor, evaluando cada KL mediante
cuadratura numérica en una cuadrícula. Para cada ajuste, la siguiente celda
muestra la media, la desviación estándar y ambas divergencias.

<!--en:29f0588e-->
El ajuste directo coincide con nuestro cálculo: $\mu = -0.800$ y
$\sigma = 1.929 \approx \sqrt{3.72}$. Es una campana ancha tendida sobre ambos
modos, que coloca una masa considerable en el valle intermedio donde $P$ casi
no tiene masa. El primer ajuste inverso se sitúa en $\mu = -1.998$,
$\sigma = 0.603$: se ciñe a la componente dominante y apenas deja masa sobre la
menor. Su KL inversa, de $0.356$ nats, está próxima a
$\log(1/0.7) \approx 0.357$, el costo de tratar la componente del $70\%$ como
si fuera toda la distribución. Cuando parte cerca del modo menor, el
optimizador se detiene en $\mu = +1.995$, con una KL inversa de $1.202$ nats,
próxima a $\log(1/0.3) \approx 1.204$. Por consiguiente, el modo que captura
una aproximación variacional depende de su inicialización.

<!--en:25fee1af-->
Como la KL inversa promedia bajo el modelo, ningún modo que el modelo deje de
visitar llega a inspeccionarse. La función objetivo solo percibe que el modo
elegido tiene peso $0.7$ (o $0.3$) en lugar de $1$. Por eso las distribuciones
a posteriori variacionales son conocidas por subestimar la incertidumbre: aquí
el ajuste inverso tiene una desviación estándar de $0.60$, mientras que la de
la distribución objetivo es de $1.93$.

<!--en:9a119b4c-->
Las dos últimas columnas ponen de relieve lo mucho que discrepan ambos
criterios sobre un mismo modelo. La KL directa, el criterio de máxima
verosimilitud, penaliza el ajuste del modo dominante con $5.98$ nats (más de
diez veces los $0.558$ nats del ajuste ancho) y el del modo menor con $14.5$
nats. En ambos casos, el modo omitido queda a más de seis desviaciones estándar
de la media del modelo, donde $\log q$ es muy negativo (ejercicio
:exref:`ex_mdl-divergences-distances-mode-dropping`c). La KL inversa ordena los
dos primeros ajustes al revés, $0.356$ nats frente a $1.27$: lo que no perdona
es la masa que el ajuste ancho deposita en el valle vacío entre los modos.

<!--en:c75a036a-->
Las reglas de frontera para densidades que se anulan recogen este contraste en
el límite. Para la KL directa, $f(u) = u \log u$ cumple $f'(\infty) = \infty$,
de modo que asignar masa nula del modelo donde $P$ tiene masa positiva tiene
costo infinito, mientras que $f(0) = 0$ implica que colocar masa del modelo
donde $P$ no tiene ninguna no añade ningún término de frontera. Para la KL
inversa, $f(u) = -\log u$, esos dos valores intercambian sus papeles.

<!--en:e09bb560-->
## Variación total, desigualdad de Pinsker y procesamiento de datos

<!--en:0dfac395-->
Saber que una divergencia vale $0.4$ dice muy poco por sí solo mientras no
sepamos qué garantiza realmente ese número. En el caso de la variación total,
el significado operativo es completamente transparente, y la desigualdad de
Pinsker traslada gran parte de ese significado a la divergencia KL.

<!--en:30ace03e-->
### Variación total

<!--en:5a0b84ce-->
La función de divergencia $\tfrac12|u - 1|$ es el elemento más sencillo de la
:numref:`tab_mdl-f-div-generators`: solo penaliza la distancia absoluta de la
razón respecto a $1$. Su divergencia, la mitad de la distancia $\ell_1$ entre
$p$ y $q$, admite una segunda forma equivalente que hace el número
inmediatamente interpretable. La variación total es la mayor diferencia entre
las probabilidades que $P$ y $Q$ asignan a cualquier evento $A$:

<!--en:b10f82d3-->
Si $\textrm{TV}(P, Q) = 0.03$, ningún evento puede separar ambas distribuciones
en más de tres puntos porcentuales. El supremo se alcanza en el evento
$A^\star = \{x : p(x) > q(x)\}$, formado por los resultados a los que $P$
asigna mayor probabilidad que $Q$. Para comprobarlo, tomemos cualquier evento
$A$. Entonces
$P(A) - Q(A) = \sum_{x \in A} (p(x) - q(x)) \leq \sum_{x \in A^\star} (p(x) - q(x))$,
porque pasar de $A$ a $A^\star$ solo añade términos no negativos y elimina
términos no positivos. Como $\sum_x (p(x) - q(x)) = 0$, las partes positiva y
negativa de $p - q$ tienen la misma magnitud total, de modo que el lado derecho
es igual a $\tfrac12 \sum_x |p(x) - q(x)|$; la misma cota se aplica a
$Q(A) - P(A)$.

<!--en:acf01501-->
En nuestro par de ejemplo, $A^\star$ consta únicamente del primer resultado, lo
que da $\textrm{TV} = 0.6 - 0.2 = 0.4$, tal como obtuvimos antes. La
:numref:`fig_mdl-tv-area` ilustra la misma geometría para dos densidades
continuas. La variación total es además una verdadera métrica: ambas formas son
manifiestamente simétricas, y la desigualdad triangular se sigue directamente
de la fórmula $\ell_1$ (ejercicio
:exref:`ex_mdl-divergences-distances-prove-that-total-variation`a).

<!--en:69f00d14-->
![Dos densidades de igual varianza y las regiones donde discrepan. El lóbulo donde $p > q$ y el lóbulo donde $q > p$ tienen la misma área, y esa área común es la distancia de variación total. El evento que alcanza el supremo es $A^\star = \{p > q\}$, aquí la semirrecta a la izquierda del cruce: elegir $P$ allí y $Q$ en el resto es la prueba óptima con una sola muestra.](../img/mdl-it-tv-area.svg)

<!--en:1bf64935-->
La forma del supremo otorga a la TV un significado estadístico concreto.
Imaginemos que entregamos a un evaluador una sola muestra, extraída con igual
probabilidad $\tfrac12$ de $P$ o de $Q$, y le preguntamos qué distribución la
generó. Cualquier prueba determinista responde «$P$» cuando la muestra cae en
alguna región $A$ y «$Q$» en caso contrario, por lo que acierta con
probabilidad

<!--en:64ad1ff1-->
con igualdad en $A = A^\star$. Toda prueba adopta esta forma para algún $A$
(una prueba aleatorizada se limita a promediar pruebas deterministas y no puede
hacerlo mejor), de modo que ni siquiera el evaluador óptimo supera el
lanzamiento de una moneda justa en más de $\textrm{TV}/2$. En nuestro par de
ejemplo, la prueba óptima responde «$P$» en el primer resultado y acierta el
$70\%$ de las veces. Tanto el discriminador de una GAN (que intenta distinguir
datos reales de muestras generadas) como un detector de texto generado por
máquina son evaluadores de este tipo, y la variación total impone un techo
estricto a la exactitud que cualquiera de ellos puede alcanzar a partir de una
sola muestra.

<!--en:59b67f66-->
### Desigualdad de Pinsker

<!--en:ea79c1e6-->
La variación total acota cualquier prueba estadística, mientras que la
divergencia KL es lo que solemos poder calcular o controlar en la práctica, ya
que las pérdidas de las redes neuronales se construyen a partir de
log-probabilidades. La desigualdad de Pinsker tiende un puente entre ambas: una
divergencia KL pequeña certifica que ninguna prueba puede distinguir con
fiabilidad $P$ de $Q$. Las regiones de confianza de la política en la
:numref:`sec_ppo` constituyen un ejemplo clásico: la garantía de mejora
monótona se demuestra mediante la variación total, pero se impone mediante una
cota sobre la KL.

<!--en:dd4919eb-->
**Proposición (desigualdad de Pinsker).** :cite:`Pinsker.1964,Csiszar.1967`
*Para distribuciones $P$ y $Q$ sobre un conjunto finito o numerable,*

<!--en:660dbf0f-->
**Demostración.** *Paso 1: dos resultados.* Denotemos por $\textrm{Ber}(a)$ una
moneda con probabilidad $a$ de cara. Para $a \in [0, 1]$ y $b \in (0, 1)$,
tenemos
$D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = a \log\frac{a}{b} + (1-a) \log\frac{1-a}{1-b}$
y $\textrm{TV}(\textrm{Ber}(a), \textrm{Ber}(b)) = |a - b|$. Por tanto,
debemos demostrar que
$\rho(a) = D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) - 2(a - b)^2$ es
no negativa. Fijemos $b$. Es claro que $\rho(b) = 0$, la primera derivada
$\rho'(a) = \log\frac{a}{b} - \log\frac{1-a}{1-b} - 4(a - b)$ también se anula
en $a = b$, y para $0 < a < 1$ la segunda derivada es

<!--en:b1a61d77-->
porque $a(1-a) \leq \tfrac{1}{4}$. Una función convexa cuyo valor y pendiente
son ambos cero en $a = b$ es no negativa en todo $(0, 1)$ y, por continuidad
(con $0 \log 0 = 0$), también en los extremos $a = 0$ y $a = 1$. Si $b$ es $0$
o $1$, la divergencia KL es infinita salvo que $a = b$, por lo que la
desigualdad se cumple trivialmente.

<!--en:c929925d-->
*Paso 2: reducción a dos resultados.* Sea $A^\star = \{p > q\}$, y definamos
$a = P(A^\star)$ y $b = Q(A^\star)$, de modo que $\textrm{TV}(P, Q) = a - b$.
Agrupar el espacio fusionando todos los resultados de $A^\star$ en una sola
categoría y todos los resultados fuera de $A^\star$ en otra solo puede
*disminuir* la KL. Esto se sigue de la desigualdad log-sum: para números no
negativos $v_i$ y $w_i$,

<!--en:08b6b7ed-->
que es a su vez una aplicación de la desigualdad de Jensen a $t \mapsto t\log t$.
Al aplicarla por separado a $A^\star$ y a su complemento se obtiene

<!--en:a186e1e1-->
que, al reordenarse, da la :eqref:`eq_mdl-pinsker`. $\blacksquare$

<!--en:2e33030b-->
En nuestro par de ejemplo, la desigualdad de Pinsker establece
$0.4 \leq \sqrt{0.396/2} = 0.445$, y podemos seguir el paso 2 a mano. Al
fusionar el segundo y el tercer resultado, el par se reduce a dos monedas,
$(0.6, 0.4)$ y $(0.2, 0.8)$. Su distancia TV sigue siendo $0.4$, su divergencia
KL baja de $0.396$ a $0.6 \log 3 + 0.4 \log \tfrac12 = 0.382$ nats, y el paso 1
acota ese valor inferiormente por $2\,(0.4)^2 = 0.32$.

<!--en:9306d0fc-->
Para una moneda de sesgo $0.6$ comparada con una moneda justa, la KL es
$0.6 \log 1.2 + 0.4 \log 0.8 = 0.0201$ nats, mientras que $2\,(0.1)^2 = 0.02$:
para monedas casi iguales, la desigualdad de Pinsker es casi ajustada. Sin
embargo, un punto crucial es que no existe un recíproco útil. Un modelo que
asigna $q = 0$ a un único resultado poco frecuente tiene KL infinita incluso
cuando su distancia TV es diminuta. La cota también se vuelve trivial para
distribuciones bien separadas, ya que la TV nunca puede superar $1$: dos
gaussianas de varianza unitaria separadas por $50$ tienen $\textrm{TV} \approx 1$,
mientras que la :eqref:`eq_mdl-dd-gaussian-kl` da una KL $= 50^2/2 = 1250$ nats.

<!--en:01d859ab-->
¿Cuán ajustada es la cota de Pinsker en distribuciones habituales? ¿Y puede
mejorarse la constante $\tfrac12$? Para comprobar la primera cuestión,
muestreamos $10{,}000$ pares aleatorios de distribuciones sobre cinco resultados
de manera uniforme en el símplex. Para comprobar la segunda, acercamos dos
monedas entre sí en $a = b = \tfrac12$: el paso 1 no perdió nada a segundo
orden allí, así que el cociente $\textrm{TV}/\sqrt{\textrm{KL}/2}$ debería
subir hasta $1$.

<!--en:22062bea-->
Todos los puntos del diagrama de dispersión caen por debajo de la curva
$\sqrt{\textrm{KL}/2}$. La mediana se sitúa cerca de $0.8$ de la cota, y el
par más ajustado de los $10{,}000$ pares aleatorios queda a unas pocas
centésimas de $1$. Una vez que $\textrm{KL} > 2$, la curva supera $1$ y la cota
se vuelve trivial. Para monedas casi justas, el cociente pasa por $0.9899$,
$0.9999$ y $0.999999$, lo que confirma que la constante $\tfrac{1}{2}$ no puede
ajustarse más (ejercicio
:exref:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`c). La
demostración original de Pinsker tenía una constante más débil; el factor
exacto $\tfrac{1}{2}$ se debe a :citet:`Csiszar.1967` y, de forma independiente,
a Kullback y Kemperman.

<!--en:092dab87-->
### Procesamiento de datos

<!--en:b40cdb54-->
¿Puede un extractor de características, un cuantizador o cualquier otro paso de
posprocesamiento hacer que dos distribuciones sean más fáciles de distinguir?
En la demostración de Pinsker, fusionar resultados solo podía disminuir la KL,
y la regla de la cadena de la :numref:`subsec_mdl-kl-chain-rule` mostró lo
mismo al descartar una variable de un par. El mismo principio vale para toda
f-divergencia y toda forma de procesamiento. Un *canal* $\kappa(y \mid x)$ es
cualquier regla, determinista o aleatorizada, que transforma una entrada $x$ en
una salida $y$. Pasar $P$ por el canal produce la distribución de salida
$(P\kappa)(y) = \sum_x \kappa(y \mid x)\, p(x)$, y pasar $Q$ produce $Q\kappa$
de manera análoga.

<!--en:34c174eb-->
**Proposición (procesamiento de datos para f-divergencias).** *Para cualquier
canal $\kappa$, función convexa $f$ con $f(1) = 0$ y $P \ll Q$ sobre un
conjunto finito o numerable,*

<!--en:d748665a-->
**Demostración.** Como $\sum_y \kappa(y \mid x) = 1$, podemos expandir
$D_f(P\|Q) = \sum_y \sum_x \kappa(y \mid x)\, q(x)\, f\big(p(x)/q(x)\big)$.
Fijemos una salida $y$ con $(Q\kappa)(y) > 0$. Los pesos normalizados
$\kappa(y \mid x)\, q(x) / (Q\kappa)(y)$ suman uno sobre $x$, y promediar las
razones de densidades $p(x)/q(x)$ con estos pesos produce
$(P\kappa)(y)/(Q\kappa)(y)$. Por tanto, aplicar la desigualdad de Jensen a
la suma interior la acota inferiormente por
$(Q\kappa)(y)\, f\big((P\kappa)(y)/(Q\kappa)(y)\big)$, que es el término
correspondiente a $y$ de $D_f(P\kappa\|Q\kappa)$. Cualquier salida $y$ con
$(Q\kappa)(y) = 0$ debe cumplir $\kappa(y \mid x) = 0$ siempre que $q(x) > 0$,
por lo que también $(P\kappa)(y) = 0$, sin aportar nada a ninguno de los dos
lados. Sumar sobre $y$ completa la demostración. $\blacksquare$

<!--en:05a11642-->
Sin importar qué función de divergencia elijamos, procesar los datos nunca
puede hacer que dos distribuciones sean más distinguibles. En aprendizaje
profundo, esta desigualdad suele leerse al revés: una divergencia medida sobre
características aprendidas, salidas cuantizadas o cualquier otro resumen de los
datos es siempre una cota inferior de la divergencia entre las entradas sin
procesar. Fusionar resultados en la demostración de Pinsker no es más que el
canal determinista $x \mapsto \mathbf{1}(x \in A^\star)$. En nuestro par de
ejemplo, redujo la KL de $0.396$ a $0.382$, y reduce $\chi^2$ de $1.013$ a
$0.16/0.2 + 0.16/0.8 = 1$. El caso particular de la KL es también el motor de
la desigualdad de procesamiento de datos para la información mutua de la
:numref:`subsec_mdl-dpi`.

<!--en:32d6d2da-->
Una transformación invertible actúa como un canal en ambos sentidos, lo que
obliga a la igualdad en la :eqref:`eq_mdl-f-div-dpi`: toda f-divergencia es
invariante ante el reetiquetado de resultados o el cambio de escala de los
ejes. En cambio, las dos últimas filas de la
:numref:`tab_mdl-point-mass-table` sí cambian al modificar la escala del eje.
Lo que esas distancias ganan en sensibilidad geométrica respecto a $d$, lo
pierden en invariancia de escala.

<!--en:a8ffb947-->
## La conjugada de Fenchel y la cota del crítico

<!--en:5fc56f42-->
Supongamos que tenemos una red generativa que produce muestras de una
distribución $Q$, junto con un conjunto de datos de muestras de la distribución
real $P$. Ninguna de las dos colecciones de muestras nos da acceso a la razón de
densidades $p(x)/q(x)$ que requiere la :eqref:`eq_mdl-f-div-def`. ¿Podemos aun
así estimar $D_f$ únicamente a partir de muestras? Resulta que podemos acotar
inferiormente cualquier f-divergencia usando solo esperanzas bajo $P$ y $Q$, y
esa cota inferior convierte cualquier divergencia en un objetivo de
entrenamiento adversarial.

<!--en:2be8bfb9-->
### Deducción de la cota

<!--en:a3980efa-->
La herramienta clave es la conjugada convexa de la
:numref:`subsec_mdl-convex-conjugate`. Para una función convexa $f$, su
conjugada se define mediante

<!--en:fbcd0ec7-->
de modo que $-f^*(t)$ es el intercepto vertical de la recta tangente a $f$ con
pendiente $t$ (:numref:`fig_mdl-f-gan-tangent-bound`). Para $f(u) = u \log u$,
el supremo se alcanza donde $\log u + 1 = t$, lo que da $f^*(t) = e^{t-1}$. Como
una función convexa queda siempre por encima de todas sus rectas tangentes,
obtenemos la desigualdad de Fenchel-Young:

<!--en:feb71d18-->
con igualdad siempre que $t$ coincida con la pendiente de $f$ en $u$, es decir,
$t = f'(u)$.

<!--en:44641f2d-->
![Una función de divergencia convexa, aquí $f(u)=u\log u$, es la envolvente superior de sus rectas tangentes. La tangente de pendiente $t$ tiene intercepto vertical $-f^*(t)$, aquí $-e^{t-1}$. Conservar una sola tangente produce la cota inferior de Fenchel-Young, y tomar el supremo sobre las pendientes recupera $f(u)$. Al aplicar esta desigualdad punto a punto a la razón de densidades se obtiene la cota del crítico.](../img/mdl-it-f-gan-tangent-bound.svg)

<!--en:12dea593-->
Ahora aplicamos la :eqref:`eq_mdl-fenchel-young` *punto a punto dentro de la
divergencia*, dejando que la pendiente varíe con $x$. En concreto, elegimos una
función cualquiera $T(x)$, llamada **crítico**, y sustituimos $u = p(x)/q(x)$ y
$t = T(x)$.

<!--en:432775c7-->
**Proposición (cota del crítico).** *Sea $f$ una función convexa y derivable con
$f(1) = 0$, sea $P \ll Q$, y sea $T$ cualquier crítico tal que
$\mathbb{E}_P|T| < \infty$ y $\mathbb{E}_Q|f^*(T)| < \infty$. Entonces*

<!--en:f2057d1b-->
*Además, el supremo del lado derecho sobre todos los críticos es igual a
$D_f(P\|Q)$, y se alcanza con $T^\star(x) = f'\big(p(x)/q(x)\big)$ dondequiera
que $T^\star$ sea finito*
:cite:`Nguyen.Wainwright.Jordan.2010,Nowozin.Cseke.Tomioka.2016`.

<!--en:95e83cc5-->
**Demostración.** Multiplicamos la :eqref:`eq_mdl-fenchel-young` evaluada en
$u = p(x)/q(x)$ y $t = T(x)$ por $q(x) \geq 0$:

<!--en:275c6a9f-->
Al sumar (o integrar) sobre $x$ obtenemos la :eqref:`eq_mdl-f-gan-bound`. Como
la desigualdad de Fenchel-Young se cumple con igualdad en $t = f'(u)$, elegir
$T^\star(x) = f'(p(x)/q(x))$ convierte la desigualdad en una igualdad para todo
$x$ y, por tanto, también en esperanza. $\blacksquare$

<!--en:7684a090-->
Ambos términos del lado derecho de la :eqref:`eq_mdl-f-gan-bound` son esperanzas
sencillas, de $T$ sobre los datos reales y de $f^*(T)$ sobre las muestras
generadas, y no requieren ninguna densidad explícita. Por tanto, podemos
parametrizar $T$ como una red neuronal y entrenarlo con minilotes para maximizar
la cota. Para la divergencia KL, la cota adopta la forma
$D_{\textrm{KL}}(P\|Q) \geq \mathbb{E}_P[T] - \mathbb{E}_Q[e^{T - 1}]$ para
todo crítico $T$. La **f-GAN** de :citet:`Nowozin.Cseke.Tomioka.2016` (por la
que la :eqref:`eq_mdl-f-gan-bound` también se denomina cota de la f-GAN)
convierte esta forma variacional en un juego de dos jugadores: el crítico
maximiza la cota para que siga de cerca a la divergencia, mientras que el
generador que produce $Q$ la minimiza. En la :numref:`sec_gan_objectives`
implementamos y entrenamos pares de este tipo.

<!--en:0bcb2e8f-->
### La GAN original

<!--en:b0362136-->
La GAN original de :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` se obtiene
directamente de este marco al elegir $f(u) = u\log u - (u+1)\log(u+1)$. Su
conjugada convexa es $f^*(t) = -\log(1 - e^t)$ para $t < 0$. Si escribimos el
crítico como el logaritmo de un discriminador $D(x) \in (0, 1)$, es decir,
$T = \log D$, la cota del crítico se convierte en el conocido juego de entropía
cruzada binaria:

<!--en:1812c35f-->
El crítico óptimo $T^\star = f'(p/q) = \log\big(p/(p+q)\big)$ corresponde al
discriminador óptimo de Bayes $D^\star = p/(p + q)$. Al comparar con la función
de divergencia de Jensen-Shannon $f_{\textrm{JS}}$ de la
:numref:`tab_mdl-f-div-generators`, encontramos que
$f(u) = 2 f_{\textrm{JS}}(u) - (u - 1)\log 2 - \log 4$: el doble de la función
de Jensen-Shannon, más un término lineal en $u - 1$ (que no modifica ninguna
divergencia) y la constante $f(1) = -\log 4$ (que solo desplaza el valor). En
$D^\star$, el juego minimax alcanza, por tanto, $2\,\textrm{JS}(P, Q) - \log 4$,
que en nuestro par de ejemplo vale $2(0.0911) - 1.386 = -1.204$.

<!--en:a7be20cc-->
### Límites de la cota

<!--en:70bec6aa-->
En la práctica, la cota del crítico tropieza con dos limitaciones, y podemos
medir la primera directamente. Como la cota solo es ajustada en $T^\star$, un
crítico poco entrenado devuelve un valor menor que la divergencia real. Veamos
cómo un crítico cierra esa brecha a medida que se entrena.

<!--en:5211c233-->
En nuestro par discreto de ejemplo, las esperanzas son simples sumas y un
crítico es solo un vector de tres números, uno por resultado. Tomemos la
divergencia $\chi^2$, con $f(u) = (u-1)^2$, conjugada $f^*(t) = t + t^2/4$ y
crítico óptimo $T^\star = 2(p/q - 1)$. (Aquí la conjugada toma el supremo sobre
todos los valores reales de $u$; en el ejercicio
:exref:`ex_mdl-divergences-distances-derive-convex-conjugate`a se deduce y se
comprueba que esto no pierde nada en $T^\star$). Partiendo de $T = 0$, donde la
cota es $0$, ejecutamos ascenso de gradiente con tamaño de paso $1$ sobre la
cota, cuya derivada respecto a $T(x)$ es $p(x) - q(x)\,\big(1 + T(x)/2\big)$.
Según la proposición, el ascenso debe subir desde abajo hacia
$\chi^2(P\|Q) = 1.0133$. Como comprobación básica, la última línea también
evalúa un crítico demasiado confiado $2T^\star$ que apunta en la dirección
correcta, pero se excede por un factor de dos.

<!--en:c1300424-->
Tras cinco pasos, el crítico certifica $0.70$ de $1.01$ (aproximadamente el
$70\%$ de la divergencia real); tras diez pasos alcanza el $90\%$, y tras veinte
pasos, el $99\%$. En ningún momento la cota supera el valor real. Incluso el
crítico demasiado confiado $2T^\star$ devuelve cero, lo mismo que un crítico sin
entrenar. Con esperanzas exactas, cualquier estimación adversarial de una
divergencia es una subestimación, y el número por sí solo nunca revela cuánto
falta. Cuando las esperanzas se sustituyen por promedios con muestras finitas,
sigue siendo una cota inferior válida (en esperanza) solo sobre muestras nuevas
que no se hayan usado para entrenar el crítico.

<!--en:1edf7ce9-->
La actualización del gradiente también revela dónde se oculta la divergencia que
falta. Como $T(x)$ avanza a un ritmo proporcional a $q(x)$, el crítico aprende
más despacio allí donde las muestras del modelo son más escasas. En nuestro par
de ejemplo, ese es el primer resultado, donde la razón de densidades es mayor y
se concentra la mayor parte de la divergencia (ejercicio
:exref:`ex_mdl-divergences-distances-derive-convex-conjugate`b).

<!--en:bf99148e-->
La segunda limitación nos devuelve a los soportes disjuntos, vistos ahora desde
la perspectiva del crítico. Si extendemos formalmente $T^\star = f'(p/q)$ más
allá de la hipótesis $P \ll Q$, la razón es igual a $\infty$ en el soporte de
los datos y a $0$ en el soporte del modelo, de modo que $T^\star$ toma el valor
constante $f'(\infty)$ en uno y $f'(0)$ en el otro. Como el generador actualiza
sus parámetros con el gradiente del crítico evaluado en sus propias muestras, un
crítico localmente constante allí produce un gradiente nulo. El generador no
recibe ninguna señal que le indique hacia dónde moverse.

<!--en:9880b201-->
Ambas limitaciones proceden de la misma raíz: la razón de densidades $p/q$. Las
muestras finitas nunca nos entregan $p/q$ directamente y, siempre que los
soportes se separen, la razón colapsa a $0$ o a $\infty$ y borra todo rastro de
la distancia que separa ambas distribuciones. En la
:numref:`sec_mdl-test-functions-transport` pasamos a comparaciones que no
dependen en absoluto de razones de densidades.

<!--en:30ac03ff-->
## Resumen

<!--en:84115fb8-->
La divergencia KL forma parte de una familia amplia: una f-divergencia promedia,
bajo $Q$, una función convexa de la razón de densidades $p/q$. La desigualdad de
Jensen garantiza la no negatividad de todos sus miembros; cuando $P$ y $Q$ están
próximas, todas las f-divergencias suaves coinciden salvo su curvatura $f''(1)$,
y ningún posprocesamiento de los datos puede aumentar ninguna f-divergencia.
Elegir el sentido de la divergencia KL es una decisión de modelado: la KL
directa (máxima verosimilitud) se extiende para cubrir todos los modos, mientras
que la KL inversa (inferencia variacional) puede concentrarse en uno solo. Desde
el punto de vista operativo, la mejor prueba con una sola muestra para
distinguir $P$ de $Q$ acierta con probabilidad $\tfrac12(1 + \textrm{TV})$, y la
desigualdad de Pinsker acota TV por $\sqrt{D_{\textrm{KL}}/2}$. Mediante la
conjugada convexa, cualquier crítico ofrece una cota inferior de $D_f$ que solo
depende de esperanzas bajo $P$ y $Q$, y así es como el entrenamiento adversarial
estima divergencias a partir de muestras. Sin embargo, todos los miembros
comparten el mismo punto ciego de la razón de densidades: sobre soportes
disjuntos, $D_f$ queda fija en la constante $f(0) + f'(\infty)$, sin importar
cuán cerca o lejos se encuentren dichos soportes.

<!--en:2294243a-->
## Ejercicios

<!--en:27ef4aef-->
1. **Funciones de divergencia y orden de los argumentos.** Cada fila de la
   :numref:`tab_mdl-f-div-generators` corresponde a una elección de $f$ en la
   plantilla de la :eqref:`eq_mdl-f-div-def`.
    1. Para una función de divergencia $f$, defina $f^\diamond(u) = u\, f(1/u)$.
       Demuestre que $f^\diamond$ es convexa con $f^\diamond(1) = 0$ y que
       $D_f(Q\|P) = D_{f^\diamond}(P\|Q)$. Calcule $f^\diamond$ para la función
       de KL $u \log u$ y para la función de $\chi^2$ $(u - 1)^2$, y escriba la
       divergencia que define esta última como una suma sobre $x$.
    1. Sumar $c\,(u - 1)$ a $f$ no altera la divergencia. Demuestre que $D_f$ es
       simétrica siempre que $f^\diamond(u) = f(u) + c\,(u - 1)$ para alguna
       constante $c$. Compruebe esta condición en las filas de la
       :numref:`tab_mdl-f-div-generators` marcadas como simétricas y demuestre
       que $D_{f_\alpha}(Q\|P) = D_{f_{1-\alpha}}(P\|Q)$ para la función de la
       :eqref:`eq_mdl-alpha-generator`. Utilice esta identidad para confirmar el
       elemento de la fila de la $\alpha$-divergencia en la columna
       «¿Simétrica?».
    1. Desarrolle la :eqref:`eq_mdl-js-def` en función de la razón $u = p/q$ y
       recupere la función de Jensen-Shannon de la
       :numref:`tab_mdl-f-div-generators`.
    1. *Divergencia de Rényi.* Para $\alpha > 0$, $\alpha \neq 1$, defina
       $D_\alpha(P\|Q) = \frac{1}{\alpha - 1} \log \sum_x p(x)^\alpha\,
       q(x)^{1-\alpha}$ :cite:`Renyi.1961`. Demuestre que
       $\sum_x p^\alpha q^{1-\alpha} = 1 + \alpha(\alpha - 1)\,
       D_{f_\alpha}(P\|Q)$ y que $D_\alpha$ es una función creciente de
       $D_{f_\alpha}$. Deduzca que $D_\alpha \geq 0$ y que $D_\alpha$ satisface
       la desigualdad de procesamiento de datos de la :eqref:`eq_mdl-f-div-dpi`.
       Calcule $\lim_{\alpha \to 0} D_\alpha(P\|Q)$ y explique por qué es $0$
       siempre que $p$ y $q$ sean positivas en los mismos resultados. ¿Por qué,
       entonces, la familia de Rényi *no* alcanza la KL inversa cuando
       $\alpha \to 0$, mientras que $D_{f_\alpha}$ sí lo hace?
   :exlabel:`ex_mdl-divergences-distances-recover-kl-reverse-kl`

<!--en:92bd821f-->
1. **Métricas entre las divergencias.** La última columna de la
   :numref:`tab_mdl-f-div-generators` indica qué divergencias son métricas.
    1. Demuestre la desigualdad triangular para TV a partir de su expresión como
       la mitad de la distancia $\ell_1$.
    1. Demuestre que la distancia de Hellinger
       $d_{\mathrm{H}} = \sqrt{d_{\mathrm{H}}^2}$ es la distancia euclidiana
       entre los vectores $\big(\sqrt{p(x)}\big)_x$ y $\big(\sqrt{q(x)}\big)_x$,
       de modo que $d_{\mathrm{H}}$ es una métrica. Encuentre tres
       distribuciones sobre dos resultados para las que tanto $d_{\mathrm{H}}^2$
       como JS incumplan la desigualdad triangular.
   :exlabel:`ex_mdl-divergences-distances-prove-that-total-variation`

<!--en:495d33d7-->
1. **Costo de omitir un modo.** Un modelo $Q$ pasa por alto parte de una
   distribución de datos $P$.
    1. Sea $P = (1 - w)\, Q + w R$ con $0 < w < 1$, donde $R$ es una
       distribución sobre un conjunto al que $Q$ asigna probabilidad cero.
       Calcule $D_{\textrm{KL}}(P\|Q)$, $D_{\textrm{KL}}(Q\|P)$,
       $\textrm{TV}(P, Q)$ y $d_{\mathrm{H}}^2(P, Q)$ en función de $w$. ¿Qué
       sentido de la divergencia KL penaliza la masa omitida? ¿Cómo se comportan
       las divergencias finitas cuando $w \to 0$?
    1. Sea ahora $P = w_1 \mathcal{N}(m_1, s^2) + w_2 \mathcal{N}(m_2, s^2)$ con
       separación $\Delta = |m_2 - m_1|$, y suponga que el modelo
       $Q = \mathcal{N}(m_1, s^2)$ conserva únicamente la primera componente.
       Demuestre que $D_{\textrm{KL}}(Q\|P) \leq \log(1/w_1)$ para todo
       $\Delta$, con igualdad en el límite $\Delta \to \infty$, y relacione este
       límite con el apartado (a). Utilice la cota para explicar los dos valores
       de KL inversa, $0.356$ y $1.202$ nats, que imprime el ajuste de una
       gaussiana a la mezcla.
    1. Suponga que las componentes están bien separadas, de modo que casi todo
       $x$ tiene una densidad no despreciable bajo a lo sumo una de ellas.
       Demuestre que $D_{\textrm{KL}}(P\|Q) \approx w_2 \Delta^2 / (2 s^2)
       + w_1 \log w_1 + w_2 \log w_2$. Evalúe la aproximación para la mezcla de
       ese experimento y compruébela con
       `kl(log_p(x), log_q(x, [-2.0, np.log(0.6)]), x)`. El experimento imprime
       dos valores en su columna de KL directa con los que comparar: $5.981$
       nats en el ajuste por KL inversa, cuyos parámetros $(-1.998, 0.603)$ no
       son exactamente $(-2, 0.6)$, y $0.558$ nats en el ajuste directo.
   :exlabel:`ex_mdl-divergences-distances-mode-dropping`

<!--en:32ff2231-->
1. **Régimen cuadrático local.** La proposición de la
   :eqref:`eq_mdl-f-div-local` acota la diferencia entre $D_f$ y
   $\tfrac12 f''(1)\, \chi^2$.
    1. El ejercicio :exref:`ex_mdl-information-theory-gaussian-kl`b de la
       :numref:`sec_mdl-information_theory` halla el orden al que empiezan a
       diferir los dos sentidos de la divergencia KL gaussiana. ¿Qué propiedad de
       las funciones de KL y KL inversa explica ese orden? Lleve el desarrollo
       de Taylor de la demostración un término más allá y demuestre que el
       cociente que imprime el experimento cuadrático local es
       $1 + c\, t\, f'''(1)/f''(1) + O(t^2)$, con
       $c = \mathbb{E}_Q[(u - 1)^3] / \big(3 \chi^2(P\|Q)\big)$, aproximadamente
       $0.49$ para el par de ejemplo. Calcule $f'''(1)/f''(1)$ para las cuatro
       funciones. ¿Por qué el déficit de la KL inversa en $t = 0.01$ es el doble
       que el de la KL directa, y por qué Hellinger al cuadrado y JS imprimen
       allí el mismo valor?
    1. La función de variación total $\tfrac{1}{2}|u - 1|$ no tiene segunda
       derivada en $1$. Sea $P_t = Q + t\,(P - Q)$ para $t \in (0, 1]$. ¿Cómo
       escalan $\textrm{TV}(P_t, Q)$ y $\chi^2(P_t\|Q)$ con $t$? Explique a
       partir de ello por qué la desigualdad de Pinsker de la
       :eqref:`eq_mdl-pinsker` acota TV mediante la raíz cuadrada de KL y no
       mediante un múltiplo de KL.
    1. Sean $P$ y $Q$ dos monedas con probabilidades de cara $b$ y $b + \delta$.
       Utilice la proposición para demostrar que
       $D_{\textrm{KL}}(P\|Q) = \delta^2 / \big(2 b (1 - b)\big) + O(\delta^3)$.
       El ejercicio :exref:`ex_mdl-information-theory-two-part-coin`a de la
       :numref:`sec_mdl-coding-compression` obtiene el mismo desarrollo
       directamente a partir de la divergencia KL de Bernoulli. El factor
       $1/\big(b(1-b)\big)$ es la información de Fisher de la moneda (véase la
       :numref:`sec_mdl-maximum_likelihood`). Calcule el límite de
       $\textrm{TV}/\sqrt{D_{\textrm{KL}}/2}$ cuando $\delta \to 0$ y los
       valores de $b$ para los que la desigualdad de Pinsker es ajustada en este
       límite. El experimento con monedas que sigue a la desigualdad de Pinsker
       toma $b = \tfrac{1}{2}$ e imprime un cociente de $0.999999$ en
       $\delta = 10^{-3}$. ¿Por qué el cociente tiende a $1$ a una tasa de
       $\delta^2$ y no de $\delta$?
   :exlabel:`ex_mdl-divergences-distances-sharpness-pinsker-coins-biases`

<!--en:16f7f244-->
1. **Cotas de Hellinger y pruebas de hipótesis.** ● La desigualdad de Pinsker
   deja de ser informativa en cuanto $D_{\textrm{KL}} > 2$. Sea
   $\textrm{BC}(P, Q) = \sum_x \sqrt{p(x) q(x)} = 1 - \tfrac{1}{2} d_{\mathrm{H}}^2(P, Q)$
   el coeficiente de Bhattacharyya.
    1. Demuestre que $\tfrac{1}{2} d_{\mathrm{H}}^2(P, Q) \leq \textrm{TV}(P, Q)$
       a partir de la identidad
       $|p - q| = |\sqrt{p} - \sqrt{q}|\,(\sqrt{p} + \sqrt{q})$.
    1. Demuestre que
       $\textrm{TV}(P, Q) \leq d_{\mathrm{H}}(P, Q) \sqrt{1 - \tfrac{1}{4} d_{\mathrm{H}}^2(P, Q)}$
       mediante la desigualdad de Cauchy-Schwarz de la
       :numref:`sec_mdl-geometry-linear-algebraic-ops`, y reescriba la cota como
       $\textrm{TV}^2 \leq 1 - \textrm{BC}^2$.
    1. Utilice la desigualdad de Jensen para demostrar que
       $\textrm{BC}(P, Q) \geq e^{-D_{\textrm{KL}}(P\|Q)/2}$ y deduzca la
       desigualdad de Bretagnolle-Huber
       $\textrm{TV}(P, Q) \leq \sqrt{1 - e^{-D_{\textrm{KL}}(P\|Q)}}$
       :cite:`Bretagnolle.Huber.1978,Canonne.2022`. ¿Para qué valores de
       $D_{\textrm{KL}}$ resulta más ajustada que la :eqref:`eq_mdl-pinsker`?
    1. Una prueba observa $n$ muestras independientes, todas extraídas de $P$ o
       todas de $Q$, cada caso con probabilidad $\tfrac{1}{2}$. Utilice el
       apartado (c) y la aditividad de la divergencia KL sobre muestras
       independientes de la :numref:`subsec_mdl-kl-chain-rule` para demostrar
       que toda prueba comete un error con probabilidad de al menos
       $\tfrac{1}{4} e^{-n D_{\textrm{KL}}(P\|Q)}$. ¿Cuántas muestras se
       requieren para lograr una probabilidad de error de a lo sumo $\eta$?
       ¿Por qué la desigualdad de Pinsker no puede proporcionar una cota de este
       tipo?
   :exlabel:`ex_mdl-divergences-distances-hellinger-bretagnolle-huber`

<!--en:984b47c7-->
1. **Conjugadas y críticos.** La cota del crítico de la
   :eqref:`eq_mdl-f-gan-bound` requiere la conjugada $f^*$ de la función de
   divergencia.
    1. Deduzca la conjugada $f^*(t) = t + t^2/4$ de la función de $\chi^2$
       $f(u) = (u - 1)^2$, al tomar el supremo sobre $u \in \mathbb{R}$, así
       como su crítico óptimo $T^\star = 2(p/q - 1)$. Repita el cálculo sobre el
       dominio de la función, $u \in (0, \infty)$, y demuestre que el supremo es
       $t + t^2/4$ para $t \geq -2$ y $-1$ para $t \leq -2$.
    1. Utilice la conjugada sobre $\mathbb{R}$. Demuestre que, para todo crítico
       $T$, la brecha entre $\chi^2(P\|Q)$ y la cota es igual a
       $\tfrac{1}{4} \mathbb{E}_Q\big[(T - T^\star)^2\big]$. Deduzca que un
       crítico escalado $T = c\,T^\star$ certifica $\chi^2(P\|Q)\,(2c - c^2)$,
       lo que explica el valor que imprime el experimento para $2T^\star$.
       Demuestre que un paso de ascenso del experimento multiplica
       $T(x) - T^\star(x)$ por $1 - q(x)/2$. ¿Qué resultado del par de ejemplo
       explica la mayor parte de la brecha tras diez pasos y por qué? ¿Para qué
       tamaños de paso converge el ascenso?
    1. Calcule la conjugada de la función de variación total
       $f(u) = \tfrac{1}{2}|u - 1|$ sobre $u \in (0, \infty)$. Demuestre que
       bastan críticos con valores en $[-\tfrac{1}{2}, \tfrac{1}{2}]$ para
       maximizar la cota y concluya que
       $\textrm{TV}(P, Q) = \sup_g \big(\mathbb{E}_P[g] - \mathbb{E}_Q[g]\big)$
       sobre todas las funciones $g$ con $|g| \leq \tfrac{1}{2}$, un supremo
       del tipo que estudia la :numref:`sec_mdl-ipm-mmd`. ¿Qué función $g$ lo
       alcanza?
   :exlabel:`ex_mdl-divergences-distances-derive-convex-conjugate`

<!--en:4d617747-->
[Discusiones](https://d2l.discourse.group/t/36835)

<!--en:6ca3bb72-->
f-divergencias y duales variacionales<br>**razones de densidades · KL directa frente a inversa · variación total · desigualdad de Pinsker · dualidad de Fenchel · f-GAN**

<!--en:de78093a-->
::: {.slide title="Por qué los soportes disjuntos rompen las pérdidas por razón de densidades"}

<!--en:874e7af4-->
[Motivación: diagnóstico con masas puntuales]{.kicker}

<!--en:66714233-->
Comparar dos masas puntuales $P = \delta_0$ y $Q = \delta_d$ separadas por una distancia $d > 0$:

<!--en:1ff9c940-->
- **$f$-divergencias inmóviles ($u = p/q$):** Para todo $d > 0$, $D_{\textrm{KL}} = \infty$, $\textrm{JS} = \log 2 \approx 0.693$ y $\textrm{TV} = 1.000$, lo que da **gradiente nulo** para acercar $Q$ a $P$.

<!--en:156175fd-->
- **Métricas sensibles a la geometría:** Con núcleo RBF, $\textrm{MMD}^2 = 2(1 - e^{-d^2/(2\ell^2)})$ ofrece gradientes locales, y Wasserstein $W_1(\delta_0, \delta_d) = |d|$ aporta un gradiente unitario $\pm 1$ a cualquier distancia.

<!--en:1afc5b3a-->
::: {.slide title="Comprobación del diagnóstico con masas puntuales en código"}

<!--en:def310aa-->
[Cinco comparaciones sobre átomos disjuntos]{.kicker}

<!--en:674cc3ca-->
Representar $\delta_0$ y $\delta_d$ como los vectores de probabilidad $(1, 0)$ y $(0, 1)$ sobre los átomos $\{0, d\}$ reproduce la tabla directamente:

<!--en:11386146-->
- Esta sección estudia la familia basada en razones de densidades (**$f$-divergencias**) para responder tres preguntas: (1) en qué difieren la KL directa y la KL inversa en modelos mal especificados, (2) qué garantizan la variación total y la desigualdad de Pinsker para detectores estadísticos, y (3) cómo la dualidad convexa estima cualquier $D_f$ a partir de muestras mediante una red crítica.

<!--en:c537fa59-->
::: {.slide title="Divergencias frente a métricas verdaderas de probabilidad"}

<!--en:ae07c4b9-->
[Fundamentos matemáticos]{.kicker}

<!--en:5a717e83-->
- **Axiomas de divergencia:** $D(P, Q) \ge 0$ y $D(P, Q) = 0 \iff P = Q$.

<!--en:63dc5846-->
- **Axiomas de métrica verdadera:** Exige además simetría $D(P, Q) = D(Q, P)$ y desigualdad triangular $D(P, R) \le D(P, Q) + D(Q, R)$ (cumplidos por TV, $d_{\mathrm{H}}$, $\sqrt{\textrm{JS}}$, MMD, $W_1, W_2$).

<!--en:6b2741b1-->
- **Por qué KL no es una métrica:** Es asimétrica ($0.318 \neq 0.807$ en $\mathcal{N}(0,1)$ frente a $\mathcal{N}(0,4)$) y se comporta como una distancia *al cuadrado* $\tfrac12(\mu_1 - \mu_2)^2$, lo que incumple la desigualdad triangular ($2 > \tfrac12 + \tfrac12$).

<!--en:52cdf097-->
::: {.slide title="Plantilla de las f-divergencias y no negatividad"}

<!--en:ff368488-->
[Unificación de divergencias por razón de densidades]{.kicker}

<!--en:de2eafc9-->
Reescribir la divergencia KL como $\mathbb{E}_{x \sim Q}[u(x)\log u(x)]$, donde $u(x) = p(x)/q(x)$ es la razón de densidades, revela una plantilla general: sustituir $u \log u$ por cualquier función convexa $f : (0, \infty) \to \mathbb{R}$ con $f(1) = 0$ (suponiendo $P \ll Q$):

<!--en:64cc3cae-->
- **Demostración en una línea de la no negatividad (desigualdad de Jensen):** Como la razón de densidades tiene media $1$ bajo $Q$ ($\mathbb{E}_Q[u] = \sum_x q(x)\frac{p(x)}{q(x)} = \sum_x p(x) = 1$), la convexidad de $f$ implica de inmediato:
  $$D_f(P \| Q) = \mathbb{E}_Q[f(u)] \ge f(\mathbb{E}_Q[u]) = f(1) = 0$$

<!--en:85d021bd-->
- **Positividad estricta e invariancia afín:** Si $f$ es estrictamente convexa en $u = 1$ ($f(u) > c(u-1)$ para todo $u \neq 1$), entonces $D_f(P \| Q) = 0 \iff u(x) = 1$ en todo punto ($P = Q$). Además, sumar $c(u - 1)$ a $f(u)$ no altera ninguna divergencia porque $\mathbb{E}_Q[c(u - 1)] = 0$.

<!--en:21402485-->
::: {.slide title="Funciones de divergencia habituales y sus propiedades"}

<!--en:27cec8d8-->
[Catálogo de f-divergencias]{.kicker}

<!--en:83882999-->
- **Funciones generadoras asimétricas:** KL directa ($u\log u$, $f''(1)=1$), KL inversa ($-\log u$, $f''(1)=1$) y $\chi^2$ de Pearson ($(u-1)^2$, $f''(1)=2$).

<!--en:359a5925-->
- **Funciones generadoras simétricas y métricas:** Hellinger al cuadrado ($(\sqrt{u}-1)^2$, $f''(1)=1/2$), Jensen-Shannon ($f''(1)=1/4$, $\sqrt{\textrm{JS}} \le \sqrt{\log 2}$) y variación total ($\tfrac12|u-1|$, vértice en V en $u=1$).

<!--en:3f9b0b7f-->
::: {.slide title="Geometría de las funciones generadoras cerca de u = 1"}

<!--en:5bbf20c8-->
[Comparación de formas de penalización]{.kicker}

<!--en:a6633afd-->
Desplazar cada función generadora suave en $f'(1)(u - 1)$ para que todas las curvas toquen el cero tangencialmente en $u = 1$ muestra cómo coinciden localmente pero divergen en las colas:

<!--en:e991c21f-->
- **Cerca de $u = 1$ (acuerdo local):** Cada curva suave es una parábola $\tfrac12 f''(1)(u - 1)^2$, mientras que la variación total tiene un vértice en forma de V.

<!--en:b0be3128-->
- **Cuando $u \to 0$ ($p \ll q$, el modelo pone masa en regiones vacías):** La KL inversa ($-\log u$) diverge a $+\infty$ y penaliza con dureza los modos espurios del modelo.

<!--en:e81cf494-->
- **Cuando $u \to \infty$ ($p \gg q$, el modelo omite datos):** La KL directa ($u \log u$) y $\chi^2$ ($(u-1)^2$) crecen superlinealmente, mientras que TV y JS crecen solo linealmente.

<!--en:6c3c1492-->
::: {.slide title="Reglas en la frontera: por qué los soportes disjuntos congelan D_f"}

<!--en:4b3708f9-->
[Medidas singulares y soportes disjuntos]{.kicker}

<!--en:42e35a08-->
¿Qué ocurre con $D_f(P \| Q)$ cuando $P$ y $Q$ colocan masa en regiones donde la otra se anula?

<!--en:a121db39-->
- **Límites en la frontera en $p = 0$ y $q = 0$:**
  - Donde $p(x) = 0 < q(x)$ ($u = 0$), la contribución es $q(x)\,f(0)$ con $f(0) = \lim_{u \downarrow 0} f(u)$.
  - Donde $q(x) = 0 < p(x)$ ($u \to \infty$), tomar $\lim_{q \downarrow 0} q\,f(p/q) = p \lim_{t \to \infty} f(t)/t$ da $p(x)\,f'(\infty)$, con $f'(\infty) = \lim_{t \to \infty} f(t)/t$.

<!--en:c13c8c08-->
- **Constante universal en masas puntuales disjuntas ($d \neq 0$):** En $x = 0$ ($p=1, q=0$) y $x = d$ ($p=0, q=1$):
  $$D_f(\delta_0 \| \delta_d) = f(0) + f'(\infty) \quad \text{for every } d \neq 0$$
  - **KL directa ($u\log u$):** $f(0) = 0$, $f'(\infty) = \infty$ $\implies$ $D_{\textrm{KL}}(\delta_0 \| \delta_d) = \infty$.
  - **Jensen-Shannon:** $f(0) = \tfrac12\log 2$, $f'(\infty) = \tfrac12\log 2$ $\implies$ $\textrm{JS}(\delta_0, \delta_d) = \log 2$.
  - **Variación total ($\tfrac12|u-1|$):** $f(0) = \tfrac12$, $f'(\infty) = \tfrac12$ $\implies$ $\textrm{TV}(\delta_0, \delta_d) = 1$.

<!--en:8bc73778-->
::: {.slide title="Evaluación de seis f-divergencias en el par de ejemplo"}

<!--en:5dba7865-->
[Comparación numérica]{.kicker}

<!--en:6d2b2ecb-->
En $P = (0.6, 0.3, 0.1)$ y $Q = (0.2, 0.5, 0.3)$, las seis divergencias abarcan un orden de magnitud (de $0.091$ a $1.013$), pero el cambio de escala por $2/f''(1)$ hace que $2\,\textrm{KL} = 0.79$, $4\,d_{\mathrm{H}}^2 = 0.74$ y $8\,\textrm{JS} = 0.73$ casi coincidan:

<!--en:de0b39ff-->
::: {.slide title="Teorema cuadrático local: todas las D_f suaves coinciden"}

<!--en:4e7b57e6-->
[Desarrollo de Taylor de segundo orden]{.kicker}

<!--en:75673fae-->
Desarrollar $f(u)$ alrededor de $u = 1$ y tomar $\mathbb{E}_Q$ anula el término de primer orden $f'(1)\mathbb{E}_Q[u - 1] = 0$:

<!--en:6eab6dd2-->
- **Geometría local universal:** Cerca de $P = Q$, $2\,\textrm{KL} \approx 4\,d_{\mathrm{H}}^2 \approx 8\,\textrm{JS} \approx \chi^2$.

<!--en:ced83017-->
- **Métrica de información de Fisher:** Para $q_{\boldsymbol{\theta}+\mathbf{h}}$ frente a $q_{\boldsymbol{\theta}}$, $D_f(q_{\boldsymbol{\theta}+\mathbf{h}} \| q_{\boldsymbol{\theta}}) \approx \tfrac12 f''(1)\mathbf{h}^\top\mathbf{I}(\boldsymbol{\theta})\mathbf{h}$.

<!--en:e1a13ee1-->
::: {.slide title="Verificación de la convergencia cuadrática local en código"}

<!--en:85e7b08c-->
[Acuerdo asintótico]{.kicker}

<!--en:ed728bed-->
Deslizar $P_t = Q + t(P - Q)$ hacia $Q$ escala $r = 2t$; cuando $t$ cae en un factor de diez, de $0.1$ a $0.01$, la brecha relativa entre $D_f(P_t \| Q)$ y $\tfrac12 f''(1)\chi^2(P_t \| Q)$ cae también en un factor de diez hasta $< 1\%$:

<!--en:bfded807-->
::: {.slide title="KL directa frente a KL inversa: cobertura frente a búsqueda de modos"}

<!--en:82c756dd-->
[La asimetría como decisión de modelado]{.kicker}

<!--en:b2b9ebe5-->
- **KL directa $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ (evita ceros / cobertura de modos):** Diverge cuando $q_{\boldsymbol{\theta}}(x) \to 0$ en los datos ($f'(\infty) = \infty$) y se extiende sobre todos los modos de $P$ (máxima verosimilitud).

<!--en:3e98d833-->
- **KL inversa $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ (fuerza ceros / búsqueda de modos):** Diverge cuando $p(x) \to 0$ en las muestras del modelo ($f(0) = \infty$) y se fija en un solo modo de $P$ con un costo $-\log w_k$ (inferencia variacional, RLHF).

<!--en:09a0577a-->
::: {.slide title="Ajuste de una sola gaussiana a una mezcla bimodal"}

<!--en:c42c4b1c-->
[Comportamiento de un modelo mal especificado]{.kicker}

<!--en:30d8b99c-->
Ajuste de $Q_{\boldsymbol{\theta}} = \mathcal{N}(\mu, \sigma^2)$ a la mezcla bimodal asimétrica $P = 0.7\,\mathcal{N}(-2, 0.6^2) + 0.3\,\mathcal{N}(2, 0.6^2)$:

<!--en:3132f1ec-->
- **Ajuste exacto por KL directa (ajuste de momentos):** Minimizar $D_{\textrm{KL}}(P \| \mathcal{N}(\mu, \sigma^2))$ iguala la media y la varianza de $P$:
  $$\mu^* = 0.7(-2) + 0.3(2) = -0.800, \qquad (\sigma^*)^2 = 0.6^2 + 0.7(0.3)(-2 - 2)^2 = 3.72 \implies \sigma^* = 1.929$$

<!--en:dd8619d7-->
- **Mínimos locales de la KL inversa (omisión de modos):** Si $Q_{\boldsymbol{\theta}}$ coincide con una sola componente $\mathcal{N}(\mu_k, 0.6^2)$ con peso de mezcla $w_k$, entonces $p(x) \approx w_k q_{\boldsymbol{\theta}}(x)$ en ese modo, por lo que:
  $$D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P) \approx \mathbb{E}_{Q_{\boldsymbol{\theta}}}\!\left[\log\frac{q_{\boldsymbol{\theta}}(x)}{w_k q_{\boldsymbol{\theta}}(x)}\right] = \log\frac{1}{w_k}$$
  - Fijarse en el modo del $70\%$ ($\mu \approx -2, \sigma \approx 0.6$) cuesta $\ln(1/0.7) \approx 0.357\text{ nats}$; fijarse en el modo del $30\%$ ($\mu \approx +2$) cuesta $\ln(1/0.3) \approx 1.204\text{ nats}$.

<!--en:72e32557-->
::: {.slide title="Visualización de ajustes que cubren o buscan modos"}

<!--en:d03a91fc-->
[Demostración de optimización numérica]{.kicker}

<!--en:cddb9623-->
La KL inversa subestima la desviación estándar objetivo en un factor $>3\times$ ($\sigma = 0.603$ frente a $1.929$) y converge al modo más cercano a la inicialización:

<!--en:f562d955-->
::: {.slide title="Variación total y pruebas óptimas con una muestra"}

<!--en:5ea1228d-->
[Significado operativo de la TV]{.kicker}

<!--en:4a226d0e-->
¿Qué garantiza en la práctica una distancia de variación total de $\textrm{TV}(P, Q) = 0.4$?

<!--en:35fe36e8-->
- **Discrepancia máxima entre eventos:**
  $$\textrm{TV}(P, Q) = \frac{1}{2}\sum_x |p(x) - q(x)| = \sup_{A} |P(A) - Q(A)|$$

<!--en:affdb15d-->
- **Evento separador óptimo:** El supremo se alcanza en $A^\star = \{x : p(x) > q(x)\}$ porque los lóbulos positivo y negativo de $p - q$ tienen la misma área.

<!--en:83297bbe-->
- **Techo en contraste de hipótesis:** Dada una realización aleatoria igualmente probable de $P$ o de $Q$, *cualquier* detector (discriminador de una GAN o detector de texto de IA) acierta con probabilidad como máximo $\tfrac12(1 + \textrm{TV}(P, Q))$.

<!--en:b5378fe9-->
::: {.slide title="Desigualdad de Pinsker: acotación de la TV mediante la KL"}

<!--en:996426ba-->
[Demostración en dos pasos mediante log-sum]{.kicker}

<!--en:7c094f5d-->
La **desigualdad de Pinsker** acota la máxima diferencia entre eventos mediante la divergencia de log-probabilidades:

<!--en:c70cf2da-->
- **Paso 1 (agrupar en $A^\star = \{p > q\}$):** Con $a = P(A^\star), b = Q(A^\star)$ ($a - b = \textrm{TV}$), el procesamiento de datos da $D_{\textrm{KL}}(P \| Q) \ge D_{\textrm{KL}}(\textrm{Ber}(a) \| \textrm{Ber}(b))$.

<!--en:a5d8f31b-->
- **Paso 2 (curvatura de Bernoulli $\ge 4$):** $\frac{d^2}{da^2}D_{\textrm{KL}}(\textrm{Ber}(a)\|\textrm{Ber}(b)) = \frac{1}{a(1-a)} \ge 4 \implies D_{\textrm{KL}} \ge 2(a - b)^2$.

<!--en:398ee9f9-->
::: {.slide title="Ajuste y límites de la desigualdad de Pinsker"}

<!--en:7213e337-->
[Verificación de Monte Carlo]{.kicker}

<!--en:45cf88e7-->
En $10{,}000$ pares aleatorios de 5 resultados, $\textrm{TV}/\sqrt{\textrm{KL}/2}$ tiene una mediana cercana a $0.78$ y nunca supera $1$, mientras que las monedas casi justas ($\delta \to 0$) demuestran que la constante $\tfrac12$ no puede mejorarse:

<!--en:9f3e4b59-->
::: {.slide title="Desigualdad de procesamiento de datos para f-divergencias"}

<!--en:92e120a0-->
[Monotonía bajo canales]{.kicker}

<!--en:87468d20-->
¿Puede un extractor de características, un cuantizador o una transformación aleatorizada hacer que dos distribuciones $P$ y $Q$ sean más fáciles de distinguir?

<!--en:f6bf90dc-->
- **Transformación por canal de Markov:** Sea $\kappa(y \mid x)$ cualquier núcleo de transición que lleva $x \mapsto y$, lo que produce las distribuciones de salida $(P\kappa)(y) = \sum_x \kappa(y \mid x)p(x)$ y $(Q\kappa)(y) = \sum_x \kappa(y \mid x)q(x)$.

<!--en:78178fc3-->
- **Teorema de contracción universal:** Aplicar la desigualdad de Jensen bajo los pesos a posteriori $\frac{\kappa(y \mid x)q(x)}{(Q\kappa)(y)}$ para cada salida $y$ demuestra que, para *toda* $f$-divergencia:
  $$D_f(P\kappa \,\|\, Q\kappa) \le D_f(P \| Q)$$

<!--en:17a147dd-->
- **Dos consecuencias clave para el aprendizaje profundo:**
  1. Cualquier divergencia medida sobre características extraídas $\phi(x)$ es una *cota inferior* de la divergencia en el espacio original $D_f(P \| Q)$.
  2. Cualquier transformación invertible $\phi$ actúa como un canal en ambos sentidos, lo que obliga a que $D_f(\phi_\# P \| \phi_\# Q) = D_f(P \| Q)$ (**invariancia de escala en las coordenadas**).

<!--en:0f3c0d69-->
::: {.slide title="Conjugada de Legendre-Fenchel y cotas tangentes"}

<!--en:dd532c1c-->
[Fundamentos de la dualidad convexa]{.kicker}

<!--en:9bb70ea3-->
¿Cómo se puede estimar $D_f(P \| Q)$ cuando solo se dispone de muestras de $P$ y $Q$ y no se puede evaluar $p(x)/q(x)$?

<!--en:6e12250f-->
- **Conjugada convexa:** Toda función convexa $f(u)$ es la envolvente superior de sus rectas tangentes de pendiente $t$ e intercepto $-f^*(t)$:
  $$f^*(t) = \sup_{u}\big(ut - f(u)\big)$$

<!--en:0c78ae36-->
- **Desigualdad de Fenchel-Young:** Para todo $u$ y toda pendiente $t$:
  $$f(u) \ge ut - f^*(t)$$
  con igualdad en $t = f'(u)$.

<!--en:fc7e0846-->
- **Ejemplos:** $f(u) = u\log u$ $\implies$ $f^*(t) = e^{t-1}$; $f(u) = (u-1)^2$ $\implies$ $f^*(t) = t + t^2/4$.

<!--en:c82e92cb-->
::: {.slide title="Cota variacional del crítico y entrenamiento de f-GAN"}

<!--en:5f4a78ae-->
[Estimación de divergencias a partir de muestras]{.kicker}

<!--en:550d7b1b-->
Al aplicar $f(p/q) \ge (p/q)T(x) - f^*(T(x))$ y promediar bajo $Q$ se elimina la razón de densidades desconocida:

<!--en:0bec12ef-->
- **Crítico óptimo:** Alcanza la igualdad en $T^\star(x) = f'(p(x)/q(x))$ ($1 + \log(p/q)$ para KL; $2(p/q - 1)$ para $\chi^2$).

<!--en:3a60eb48-->
- **GAN original:** $T(x) = \log D(x)$ y $-f^*(T) = \log(1 - D(x))$ recuperan $2\,\textrm{JS}(P, Q) - \log 4$.

<!--en:4ed23151-->
::: {.slide title="Recuperación de la GAN original como dual de JS"}

<!--en:ff411223-->
[Discriminador de entropía cruzada binaria]{.kicker}

<!--en:b4518337-->
La función objetivo de la GAN original de Goodfellow et al. (2014) es un caso particular de la cota del crítico de $f$-GAN:

<!--en:5022494d-->
- **1. Elegir la función generadora y la conjugada:** Tomar $f(u) = u\log u - (u+1)\log(u+1)$, cuya conjugada para $t < 0$ es $f^*(t) = -\log(1 - e^t)$.

<!--en:5bcd9439-->
- **2. Parametrizar el crítico mediante un discriminador sigmoide $D(x) \in (0, 1)$:** Al fijar $T(x) = \log D(x)$, $-f^*(T(x))$ se convierte en $\log(1 - D(x))$, lo que produce el juego de entropía cruzada binaria:
  $$\mathbb{E}_{x \sim P}[T(x)] - \mathbb{E}_{x \sim Q}[f^*(T(x))] = \mathbb{E}_{x \sim P}[\log D(x)] + \mathbb{E}_{x \sim Q}[\log(1 - D(x))]$$

<!--en:f5f91702-->
- **3. Discriminador óptimo y valor de JS:** Al fijar $T^\star(x) = f'(p/q) = \log\frac{p(x)}{p(x)+q(x)}$ se obtiene el discriminador óptimo de Bayes $D^\star(x) = \frac{p(x)}{p(x)+q(x)}$. Como $f(u) = 2f_{\textrm{JS}}(u) - (u-1)\log 2 - \log 4$, el valor en $D^\star$ es exactamente $2\,\textrm{JS}(P, Q) - \log 4$.

<!--en:7a208edc-->
::: {.slide title="Limitaciones prácticas de las cotas adversariales del crítico"}

<!--en:db4d022c-->
[Subestimación y desvanecimiento del gradiente]{.kicker}

<!--en:451e39b2-->
Entrenar un crítico $\chi^2$ por ascenso de gradiente sobre $P = (0.6, 0.3, 0.1)$ frente a $Q = (0.2, 0.5, 0.3)$ ($\chi^2 = 1.0133$) revela dos límites estructurales de la cota variacional:

<!--en:56b2d661-->
::: {.slide title="Limitaciones prácticas de las cotas adversariales del crítico (cont.)"}

<!--en:db4d022c-2-->
[Subestimación y desvanecimiento del gradiente]{.kicker}

<!--en:a8ecc767-->
- **Sesgo a la baja y saturación en soportes disjuntos:** Todo crítico subóptimo ($T \neq T^\star$, incluido $2T^\star$) subestima $D_f$ en $\tfrac14\mathbb{E}_Q[(T - T^\star)^2]$; en soportes disjuntos, $T^\star$ es constante ($f'(\infty)$ en los datos y $f'(0)$ en las muestras del modelo), por lo que el generador recibe gradiente nulo.

<!--en:8a0fca79-->
::: {.slide title="Repaso de conceptos: f-divergencias, Pinsker y críticos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:46195ee5-->
Resolver estos tres cálculos:

<!--en:8607d451-->
1. **Cálculo a mano:** Para $P = (0.6, 0.3, 0.1)$ y $Q = (0.2, 0.5, 0.3)$, calcular $\textrm{TV}(P, Q)$ y $\chi^2(P \| Q)$ de Pearson. ¿Qué resultado domina $\chi^2(P \| Q)$ y por qué?

<!--en:36c84f7d-->
2. **Techo de un detector de texto de IA:** Si el texto humano $P$ y el texto de un LLM $Q$ cumplen $D_{\textrm{KL}}(P \| Q) = 0.02\text{ nats}$, ¿cuál es la mayor exactitud que puede alcanzar cualquier detector de una sola muestra en una mezcla $50/50$? ¿Ayuda pasar el texto por un extractor de características?

<!--en:1e76f097-->
3. **Interpretación de la puntuación de un crítico:** Un crítico entrenado con la conjugada de $\chi^2$, $f^*(t) = t + t^2/4$, devuelve $\mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)] = 0.70$ en un conjunto de prueba nuevo reservado. ¿Qué se puede concluir sobre el valor real de $\chi^2(P \| Q)$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:74040711-->
1. **TV y $\chi^2$:** $\textrm{TV} = \tfrac12(0.4 + 0.2 + 0.2) = 0.40$ (se alcanza en $A^\star = \{1\}$). $\chi^2 = \frac{0.4^2}{0.2} + \frac{0.2^2}{0.5} + \frac{0.2^2}{0.3} = 0.80 + 0.08 + 0.133 = 1.0133$; el resultado $1$ aporta $0.80$ porque $\chi^2$ divide por $q_1 = 0.2$.

<!--en:28134c63-->
2. **Techo del detector:** Por Pinsker, $\textrm{TV}(P, Q) \le \sqrt{0.02/2} = 0.10$, de modo que la exactitud máxima es $\tfrac12(1 + \textrm{TV}) \le 55\%$. Por procesamiento de datos, ningún extractor de características puede aumentar $D_{\textrm{KL}}$ ni $\textrm{TV}$.

<!--en:6b89d838-->
3. **Cota del crítico:** En muestras nuevas, $\chi^2(P \| Q) \ge 0.70$ en esperanza: es una cota inferior certificada, pero el valor real podría ser mucho mayor si $T \neq T^\star$ (como en el paso 5 del ascenso, donde el valor real era $1.0133$).

<!--en:9bc079c4-->
::: {.slide title="Resumen: la familia de f-divergencias y sus duales"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:ed3ddf33-->
| Concepto / herramienta | Forma matemática | Propiedad clave / teorema | Papel y salvedad en aprendizaje profundo |

<!--en:55389cd3-->
| **$f$-divergencia** | $D_f(P \| Q) = \mathbb{E}_Q[f(p/q)]$ | $D_f \ge 0$ por Jensen; $D_f \approx \tfrac12 f''(1)\chi^2$ localmente | Unifica KL, KL inversa, $\chi^2$, Hellinger, TV y JS; se congela en $f(0)+f'(\infty)$ en soportes disjuntos |

<!--en:270c333f-->
| **KL directa frente a KL inversa** | $\mathbb{E}_P[\log(p/q)]$ frente a $\mathbb{E}_Q[\log(q/p)]$ | $f'(\infty) = \infty$ (directa) frente a $f(0) = \infty$ (inversa) | La KL directa (MLE) cubre todos los modos; la KL inversa (VI) se fija en un modo y subestima la varianza |

<!--en:ebb109ef-->
| **Variación total (TV)** | $\tfrac12\|p-q\|_1 = \sup_A |P(A)-Q(A)|$ | Exactitud óptima de una prueba con 1 muestra: $\tfrac12(1 + \textrm{TV})$ | Métrica verdadera en $[0, 1]$; se satura en $1$ en soportes disjuntos |

<!--en:0cdbbbb2-->
| **Desigualdad de Pinsker** | $\textrm{TV}(P, Q) \le \sqrt{\tfrac12 D_{\textrm{KL}}(P \| Q)}$ | Constante exacta $1/2$ cuando $P \to Q$; sin recíproco | Convierte regiones de confianza en KL (PPO) en cotas de eventos en el peor caso |

<!--en:ab02c584-->
| **Procesamiento de datos** | $D_f(P\kappa \| Q\kappa) \le D_f(P \| Q)$ | Contracción bajo cualquier canal $\kappa(y \mid x)$ | Las divergencias en características acotan inferiormente las de la entrada; invariancia de escala |

<!--en:f32d6c05-->
| **Cota del crítico de Fenchel** | $D_f(P \| Q) \ge \mathbb{E}_P[T] - \mathbb{E}_Q[f^*(T)]$ | Ajustada en $T^\star = f'(p/q)$; $2\,\textrm{JS} - \log 4$ para GAN | Permite el entrenamiento adversarial solo con muestras ($f$-GAN), pero sesgado a la baja si $T$ es imperfecto |
