<!--en:b0bebc98-->
# Objetivos adversariales y divergencias

<!--en:f7a226f3-->
La mayoría de las implementaciones de GAN ofrecen varios objetivos de entrenamiento intercambiables: la pérdida logística no saturante, la de mínimos cuadrados (LSGAN), la pérdida de bisagra (en inglés, hinge loss) y la pérdida de Wasserstein. En la :numref:`sec_basic_gan` analizamos el objetivo logístico y mostramos que su discriminador óptimo recupera el logaritmo de la razón de densidades $\lambda(x) = \log(p(x)/q(x))$ y que su valor minimax es la divergencia de Jensen-Shannon, una magnitud que se satura en cuanto los soportes de $p$ y $q$ dejan de solaparse. ¿Qué divergencias miden los demás objetivos? Y cuando las muestras generadas están lejos de los datos, ¿el desvanecimiento del gradiente proviene de la función de pérdida, de la arquitectura del crítico o de la divergencia subyacente?

<!--en:1f477316-->
Cada objetivo de esta familia modifica bien las funciones de puntuación aplicadas a las salidas del crítico, bien la clase de funciones $\mathcal{T}$ sobre la que optimiza el crítico. Los críticos sin restricciones combinados con pérdidas de clasificación evalúan $f$-divergencias, que dependen solo de la razón de densidades puntual $p(x)/q(x)$. En cambio, restringir el crítico a una clase de funciones suaves con pagos lineales produce *métricas integrales de probabilidad* (en inglés, integral probability metrics, IPM), como la discrepancia máxima de medias (en inglés, maximum mean discrepancy, MMD) y la distancia de Wasserstein-1 ($W_1$), que siguen siendo sensibles a las distancias espaciales incluso cuando los soportes son disjuntos. A continuación, deducimos ambas familias y comparamos su comportamiento en distribuciones gaussianas 1D separadas y en una mezcla de gaussianas 2D.

<!--en:7e9338cb-->
## Una plantilla general

<!--en:e7777891-->
En la :numref:`sec_basic_gan`, el crítico recibía $\log \sigma(D(x))$ en las muestras reales $x \sim p$ y $\log \sigma(-D(x'))$ en las muestras generadas $x' \sim q$. Si sustituimos estos términos de log-verosimilitud por funciones de pago generales $\ell_p$ y $\ell_q$ sobre una clase de críticos $\mathcal{T}$, obtenemos la discrepancia adversarial general:

<!--en:3f48aaea-->
Al fijar $\ell_p(t) = \log \sigma(t)$ y $\ell_q(t) = \log \sigma(-t)$ con $\mathcal{T}$ sin restricciones se recupera $2\,\mathrm{JS}(p, q) - 2\log 2$. A lo largo de esta sección, el crítico maximiza la suma de los pagos esperados (o, de manera equivalente, minimiza los pagos negativos, a lo que llamamos la pérdida del crítico).

<!--en:25de18c5-->
La :numref:`tab_gan_objective_families` organiza los objetivos del capítulo según dos ejes: si el crítico puntúa muestras individuales o pares de muestra real y generada, y si la clase de críticos $\mathcal{T}$ no tiene restricciones o está regularizada.

<!--en:8659ed60-->
:Taxonomía de los objetivos adversariales según la entrada del crítico y la restricción sobre la clase de funciones.

<!--en:75ec0b3e-->
| | crítico sin restricciones | crítico con restricciones o penalizado |

<!--en:e56c1697-->
| **crítico de muestra individual** | pérdidas de clasificación (logística, mínimos cuadrados, bisagra) $\to$ $f$-divergencias de $p/q$ | pagos lineales en una bola RKHS (MMD) o una bola de Lipschitz ($W_1$); pérdida de bisagra con normalización espectral |

<!--en:5c5dbbe8-->
| **crítico por pares** | pérdida de emparejamiento relativista (RpGAN, :numref:`sec_gan_relativistic`) | pérdida de emparejamiento con penalizaciones de gradiente centradas en cero $R_1 + R_2$ (R3GAN, :numref:`sec_gan_convergence`, :numref:`sec_dcgan`) |

<!--en:eced794a-->
Para cualquier crítico fijo $T$, la esperanza dentro de la :eqref:`eq_gan_template` es lineal en la distribución $q$. Como el supremo de una familia de funcionales lineales es convexo, $d(p, q)$ siempre es convexo en la medida de probabilidad $q$ con $p$ fijo. Sin embargo, dado que el conjunto de distribuciones $\{q_\theta\}$ parametrizado por una red neuronal $G_\theta$ no es convexo, la convexidad en el espacio de distribuciones no implica convexidad en los parámetros del generador $\theta$ (ejercicio :exref:`ex_objectives-convexity-parameterization`).

<!--en:88d4aba8-->
## Pérdidas de clasificación y $f$-divergencias

<!--en:9947de54-->
### Un ejemplo con dos resultados

<!--en:5eed8745-->
Consideremos un espacio binario de resultados (cara y cruz) con distribución de datos $p = (\tfrac34, \tfrac14)$ y distribución del generador $q = (\tfrac14, \tfrac34)$, muestreadas con igual probabilidad a priori $\tfrac12$. Dado un resultado, la probabilidad a posteriori de Bayes de que provenga de $p$ es $\eta = p/(p + q)$, que vale $\tfrac34$ para cara y $\tfrac14$ para cruz. Una predicción a ciegas ($D = 0$) asigna $\tfrac12$ con independencia del resultado. La reducción de la pérdida esperada al observar el resultado depende de la pérdida de clasificación:

<!--en:0ff1989c-->
- *Pérdida logarítmica*: la predicción óptima $\eta$ alcanza una entropía binaria $H_b(\tfrac34) = 0.562$ nats frente a $\log 2 = 0.693$ nats para una conjetura a ciegas, lo que ahorra $0.131\text{ nats} = \mathrm{JS}(p, q)$.

<!--en:edfdd385-->
- *Error cuadrático* sobre probabilidades: predecir $\eta$ alcanza una pérdida esperada de $\tfrac34 \cdot \tfrac14 = \tfrac{3}{16}$ frente a $\tfrac14$ al predecir $\tfrac12$, lo que ahorra $\tfrac{1}{16}$.

<!--en:998eb833-->
- *Pérdida de bisagra* sobre una puntuación $t$: las puntuaciones óptimas $t = +1$ (cara) y $t = -1$ (cruz) alcanzan una pérdida esperada de $2 \cdot \tfrac14 = \tfrac12$ frente a $1$ en $t = 0$, lo que ahorra $\tfrac12 = \mathrm{TV}(p, q) = \tfrac12 \sum |p - q|$.

<!--en:c3cf71c3-->
Cada pérdida asigna una divergencia no negativa distinta al mismo par $(p, q)$ a partir de la misma probabilidad a posteriori $\eta$. Mostramos ahora que toda pérdida de clasificación basada en margen define una $f$-divergencia.

<!--en:470f8b73-->
### La brecha del riesgo de Bayes

<!--en:20c50e8f-->
Las pérdidas de clasificación simétricas aplican una única función de pago de margen $\ell$ a $D(x)$ en las muestras reales y a $-D(x')$ en las muestras generadas ($\ell_p(t) = \ell(t)$, $\ell_q(t) = \ell(-t)$):

<!--en:28a91d63-->
Aquí la puntuación con signo $t$ ($+D(x)$ en los datos reales y $-D(x')$ en los datos generados) es el *margen* de clasificación. En cada punto $x$, $p(x)\ell(t) + q(x)\ell(-t) = 2m(x)\big[\eta(x)\ell(t) + (1 - \eta(x))\ell(-t)\big]$, donde $m = (p+q)/2$ y $\eta(x) = p(x)/(p(x)+q(x))$. La pérdida esperada puntual mínima para una probabilidad a posteriori $\eta$ es el *riesgo de Bayes condicional*:

<!--en:d1b97b41-->
Como ínfimo de funciones afines de $\eta$, la función $L(\eta)$ es cóncava en $[0, 1]$. Un crítico constante ($t = 0$) alcanza un riesgo $L(\tfrac12)$. La reducción del riesgo al observar $x$ es la *brecha del riesgo de Bayes* (en inglés, Bayes-risk gap):

<!--en:ebfced29-->
que determina el valor óptimo $\sup_D V_\ell(D) = 2\Delta_\ell(p, q) - 2L(\tfrac12)$. Por la desigualdad de Jensen y $\mathbb{E}_m[\eta] = \tfrac12$, se cumple $\Delta_\ell(p, q) \geq 0$.

<!--en:0e2a300a-->
### Las brechas del riesgo de Bayes como $f$-divergencias

<!--en:6fef01ab-->
Recordemos de la :numref:`sec_mdl-f-divergences` que una $f$-divergencia promedia una función convexa $f$ (con $f(1) = 0$) de la razón de densidades $\rho(x) = p(x)/q(x)$ bajo $q$: $D_f(p \,\|\, q) = \mathbb{E}_{x \sim q}[f(\rho(x))]$.

<!--en:8f70fb36-->
**Proposición.** *Si el riesgo de Bayes condicional $L$ es finito en $[0, 1]$, entonces*

<!--en:23e6a157-->
*donde $f$ es convexa en $[0, \infty)$ con $f(1) = 0$.*

<!--en:d3aa66ae-->
**Demostración.** Al sustituir $u = \rho = p/q$ obtenemos $m = q\,(u+1)/2$ y $\eta = u/(u+1)$, de modo que

<!--en:c8ed785d-->
y al introducir $L(\tfrac12) = \int q\, L(\tfrac12)$ en la integral obtenemos $\Delta_\ell(p, q) = \mathbb{E}_q[f(\rho)]$. Si escribimos la función cóncava $L(v) = \inf_j \{\alpha_j v + \beta_j\}$ como la envolvente inferior de sus rectas tangentes, vemos que $(u+1)L(u/(u+1)) = \inf_j \{\alpha_j u + \beta_j(u+1)\}$ es cóncava en $u$; por tanto, $f(u)$ es convexa y $f(1) = L(\tfrac12) - L(\tfrac12) = 0$. $\blacksquare$

<!--en:891a5aec-->
Así, toda pérdida de clasificación simétrica con un crítico sin restricciones evalúa una $f$-divergencia, y su crítico óptimo $D^\star(x)$ es una *función de enlace* (en inglés, link function) monótona del logaritmo de la razón de densidades $\lambda(x) = \log(p(x)/q(x))$.

<!--en:1c965359-->
### Divergencias de pérdidas de clasificación habituales

<!--en:0fa5b553-->
La :numref:`tab_gan_loss_divergences` resume cuatro pérdidas de clasificación estándar, sus riesgos de Bayes condicionales $L(\eta)$, sus brechas del riesgo de Bayes $\Delta_\ell(p, q)$, los enlaces óptimos del crítico $D^\star(\lambda)$ y las pérdidas prácticas del generador que se usan con ellas.

<!--en:aa607e3f-->
:Pérdidas de clasificación con un crítico sin restricciones: pérdida de margen $-\ell(t)$, riesgo de Bayes $L(\eta)$, brecha del riesgo de Bayes $\Delta_\ell(p, q)$, enlace óptimo del crítico $D^\star(\lambda)$ y pérdida práctica del generador sobre $D = D(x')$.

<!--en:e7af48ed-->
| pérdida | pérdida de margen $-\ell(t)$ | riesgo de Bayes $L(\eta)$ | brecha $\Delta_\ell(p,q)$ | enlace óptimo del crítico | pérdida del generador |

<!--en:62955b4c-->
| logística | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p,q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:6ddefe3f-->
| mínimos cuadrados (LSGAN) | $\tfrac14 (1 - t)^2$, $t = 2D - 1$ | $\eta(1-\eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac12 (D - 1)^2$ |

<!--en:b68a0e1d-->
| bisagra cuadrática | $\max(0, 1 - t)^2$ | $4\eta(1-\eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda/2)$ | $-D$ |

<!--en:18a93d8b-->
| bisagra | $\max(0, 1 - t)$ | $2\min(\eta, 1-\eta)$ | $\mathrm{TV}(p,q)$ | $\operatorname{sign} \lambda$ | $-D$ |

<!--en:6388f2dc-->
En LSGAN :cite:`Mao.Li.Xie.ea.2017`, el crítico predice mediante regresión los valores objetivo $1$ (real) y $0$ (falsa), lo que bajo $t = 2D - 1$ corresponde a la pérdida de margen cuadrática $\tfrac14(1 - t)^2$ y evalúa una cuarta parte de la divergencia de Vincze-Le Cam $\chi^2(p \,\|\, m) = \tfrac12 \int (p-q)^2/(p+q)$. La pérdida de bisagra :cite:`Lim.Ye.2017` evalúa la variación total $\mathrm{TV}(p, q) = \tfrac12 \int |p - q|$, y su crítico óptimo devuelve $\operatorname{sign} \lambda$ (donde cualquier valor en $[-1, 1]$ es óptimo cuando $\eta = \tfrac12$). La pérdida de bisagra cuadrática comparte el margen de bisagra y el objetivo del generador $-D(x')$, pero su enlace suave $\tanh(\lambda/2)$ conserva la magnitud de $\lambda$. En la práctica, cada pérdida usa un objetivo no saturante para el generador (última columna) que comparte el equilibrio $q = p$.

<!--en:cc8ec623-->
### La cota variacional de Fenchel-Young ($f$-GAN)

<!--en:e84895f9-->
Como la :eqref:`eq_gan_margin` aplica el mismo pago a $D$ y a $-D$, su riesgo de Bayes cumple $L(\eta) = L(1 - \eta)$, por lo que toda brecha de clasificación $\Delta_\ell(p, q)$ es simétrica en $p$ y $q$ y está acotada superiormente por $L(\tfrac12)$ (ejercicio :exref:`ex_objectives-divergences-a-loss-can-reach`). Para alcanzar $f$-divergencias asimétricas o no acotadas, como la divergencia KL directa $D_{\textrm{KL}}(p \,\|\, q)$, se necesitan pagos asimétricos $\ell_p \neq \ell_q$.

<!--en:4a6bb0e7-->
Sea $f^*(t) = \sup_u \{ut - f(u)\}$ la *conjugada convexa* de una función de divergencia convexa $f$. Por la desigualdad de Fenchel-Young, $f(u) \geq ut - f^*(t)$ para todo $u, t$, con igualdad cuando $t = f'(u)$. Si fijamos $u = \rho(x) = p(x)/q(x)$ y $t = T(x)$ y tomamos la esperanza bajo $q$ (con $\mathbb{E}_q[\rho\, T] = \mathbb{E}_p[T]$), obtenemos la cota inferior variacional de $f$-GAN :cite:`Nowozin.Cseke.Tomioka.2016` (:numref:`sec_mdl-f-gan-dual`):

<!--en:9e3d719f-->
Esto coincide con la plantilla de la :eqref:`eq_gan_template` con $\ell_p(t) = t$ y $\ell_q(t) = -f^*(t)$, y alcanza la igualdad en el crítico óptimo $T^\star(x) = f'(\rho(x))$ (ejercicio :exref:`ex_objectives-variational-bound-eqref-eq`). Para la divergencia KL directa, $f(u) = u \log u$ tiene conjugada $f^*(t) = e^{t-1}$ y crítico óptimo $T^\star(x) = 1 + \log \rho(x) = 1 + \lambda(x)$.

<!--en:868e7e2f-->
### Verificación empírica de las funciones de enlace del crítico

<!--en:55a85e78-->
Verificamos ahora que los críticos entrenados con los objetivos logístico, de mínimos cuadrados, de bisagra y de KL directa aprenden sus respectivas funciones de enlace teóricas de $\lambda(x)$: $\lambda$, $\sigma(\lambda)$, $\operatorname{sign} \lambda$ y $1 + \lambda$. Definimos $p$ como una mezcla uniforme de tres gaussianas 2D y construimos una mezcla perturbada $q$ de 3 componentes para conocer $\lambda(x)$ de forma analítica en todo el espacio.

<!--en:78b24c83-->
Sobre una cuadrícula fija, la cuadratura numérica proporciona $\mathrm{JS}(p, q)$ para cualquier mezcla $q$ de esta forma. Más adelante en la sección, la misma función evalúa un generador entrenado tras cada paso.

<!--en:81188469-->
La distribución $q$ fijada a mano está a unas centésimas de nat de los datos, un desajuste del tamaño que un generador encuentra al final del entrenamiento. El crítico es una pequeña red con activación ReLU con fuga y dos capas ocultas de 64 unidades.

<!--en:48ec9dd4-->
Cada pérdida se almacena como un par formado por la pérdida del crítico y la pérdida del generador de la :numref:`tab_gan_loss_divergences`, ambas escritas sobre las puntuaciones del crítico `r` de un lote real y `f` de uno generado.

<!--en:b921cfd1-->
Un enlace describe la mejor respuesta ante una $q$ fija, por lo que entrenamos un nuevo crítico frente a la $q$ fijada a mano con tres de las pérdidas y un cuarto crítico para maximizar la cota de KL directa $\mathbb{E}_p[T] - \mathbb{E}_q[e^{T-1}]$.

<!--en:08179a25-->
Evaluamos cada crítico entrenado en 300 puntos de $p$ y 300 de $q$, y representamos su salida frente al logaritmo verdadero de la razón de densidades $\lambda(x)$ junto con la función de enlace teórica (curva discontinua).

<!--en:3b107ff7-->
Las cuatro redes siguen sus enlaces teóricos predichos de $\lambda(x)$: la identidad $\lambda$, la sigmoide $\sigma(\lambda)$, la función escalón $\operatorname{sign} \lambda$ y la identidad desplazada $1 + \lambda$. Observemos la mayor dispersión del crítico de bisagra cerca de $\lambda = 0$, donde cualquier salida en $[-1, 1]$ alcanza el riesgo condicional mínimo.

<!--en:6cad5a0b-->
## Métricas integrales de probabilidad

<!--en:ebe34999-->
Mientras que las $f$-divergencias combinan un crítico sin restricciones con pagos no lineales, las *métricas integrales de probabilidad* (IPM) emplean pagos lineales $\ell_p(t) = t$ y $\ell_q(t) = -t$, y restringen el crítico a una clase simétrica de funciones $\mathcal{F}$ (:numref:`sec_mdl-ipm-mmd`):

<!--en:985bbdcf-->
Sin una restricción sobre $\mathcal{F}$, escalar $T$ por una constante positiva arbitraria llevaría la diferencia de esperanzas a $+\infty$ siempre que $p \neq q$. Cuando $\mathcal{F}$ consta de funciones suaves, $d_{\mathcal{F}}(p, q)$ depende de la geometría espacial de $\mathcal{X}$ y no solo del cociente puntual $p(x)/q(x)$.

<!--en:237826fe-->
### Discrepancia máxima de medias (MMD)

<!--en:9ee89f9c-->
Dado un núcleo definido positivo $k(x, x')$, como el núcleo gaussiano RBF $k(x, x') = \exp(-\|x - x'\|^2/(2s^2))$ con ancho de banda $s$, elegir $\mathcal{F}$ como la bola unitaria del espacio de Hilbert con núcleo reproductor (RKHS) asociado a $k$ da lugar a la *discrepancia máxima de medias* :cite:`Gretton.Borgwardt.Rasch.ea.2012` (:numref:`sec_mdl-ipm-mmd`), cuyo cuadrado admite una forma cerrada en función de esperanzas del núcleo por pares:

<!--en:77f3fd92-->
La función de prueba óptima (salvo un factor de escala) es la *función testigo* (en inglés, witness function) $w(x) = \mathbb{E}_{\tilde x \sim p}[k(x, \tilde x)] - \mathbb{E}_{\tilde x' \sim q}[k(x, \tilde x')]$, que mide la diferencia entre la similitud media de un punto con $p$ y su similitud media con $q$. Como la :eqref:`eq_gan_mmd2` no requiere una red crítica, el generador puede minimizar directamente el estimador insesgado de muestra finita `mmd2_unbiased` (que también se usa en la :numref:`sec_dcgan` para calcular KID).

<!--en:3822fbdf-->
### Distancia de Wasserstein-1 ($W_1$)

<!--en:730a3889-->
Elegir $\mathcal{F}$ como la clase de funciones *1-Lipschitz* ($|T(x) - T(y)| \leq \|x - y\|$ para todo $x, y$) da lugar a la distancia de *Wasserstein-1* (o *distancia de transporte de tierra*; en inglés, Earth Mover's distance) mediante la dualidad de Kantorovich-Rubinstein (:numref:`sec_mdl-optimal-transport`):

<!--en:58e2ba42-->
donde $\Pi(p, q)$ es el conjunto de planes de transporte conjunto con marginales $p$ y $q$. Un crítico 1-Lipschitz óptimo (un *potencial de Kantorovich*) tiene norma del gradiente unitaria a lo largo de los rayos de transporte óptimo de $q$ a $p$. En 1D, $W_1(p, q) = \int_{-\infty}^\infty |F_p(t) - F_q(t)|\,dt$, de modo que desplazar una distribución en $\mu$ da $W_1(p, q) = |\mu|$ con pendiente unitaria constante para cualquier separación.

<!--en:db599f66-->
En dimensiones más altas, las GAN de Wasserstein (WGAN) aproximan la restricción 1-Lipschitz en un crítico de red neuronal $T$ mediante tres mecanismos principales:

<!--en:1a69e02c-->
1. El *recorte de pesos* (en inglés, weight clipping) :cite:`Arjovsky.Chintala.Bottou.2017` recorta los pesos al intervalo $[-c, c]$, lo que impone la condición $\kappa$-Lipschitz para una constante $\kappa$ que depende de la arquitectura, a costa de restringir la capacidad.

<!--en:2fc08a11-->
2. La *penalización del gradiente* (WGAN-GP) :cite:`Gulrajani.Ahmed.Arjovsky.ea.2017` añade $\gamma\,\mathbb{E}[(\|\nabla_x T(\tilde x)\| - 1)^2]$ en interpolaciones aleatorias $\tilde x = u x + (1-u)x'$ entre muestras reales y generadas.

<!--en:7f48a98e-->
3. La *normalización espectral* :cite:`Miyato.Kataoka.Koyama.ea.2018` normaliza cada matriz de pesos por su mayor valor singular $\sigma_{\max}(W)$, lo que acota por $1$ la constante de Lipschitz de cada capa lineal.

<!--en:0191e76e-->
Observemos que la pérdida de bisagra tiende un puente entre ambas familias: cuando $|D(x)| \leq 1$, sus pagos son lineales, por lo que un crítico de bisagra sin restricciones corresponde a la IPM sobre funciones acotadas por $|D(x)| \leq 1$ (que evalúa $2\,\mathrm{TV}(p, q) - 2$). Al combinar la pérdida de bisagra con la normalización espectral (lo que hace que $D$ sea acotada y $\kappa$-Lipschitz, como en SAGAN y BigGAN), se obtiene un crítico cuyo valor crece linealmente como $\kappa\,W_1$ hasta una separación de $2/\kappa$ antes de saturarse.

<!--en:2ffc5766-->
### Complejidad muestral en altas dimensiones

<!--en:63570ae4-->
La MMD con núcleo fijo y la distancia empírica $W_1$ difieren notablemente en complejidad muestral: el estimador insesgado de $\mathrm{MMD}^2$ converge a una tasa $O(n^{-1/2})$ independiente de la dimensión :cite:`Gretton.Borgwardt.Rasch.ea.2012` (aunque la magnitud estimada, la $\mathrm{MMD}^2$ de un desplazamiento dado bajo un núcleo fijo, puede reducirse a medida que crece la dimensión :cite:`Ramdas.Reddi.Poczos.ea.2015`), mientras que la distancia empírica $W_1$ por sustitución en dimensión $d_x > 2$ sufre la maldición de la dimensionalidad a una tasa $O(n^{-1/d_x})$ :cite:`Weed.Bach.2019`. Por su parte, los estimadores variacionales de $f$-divergencias pueden presentar una varianza elevada cuando $\rho = p/q$ es grande: por ejemplo, en la cota dual de la KL directa, la varianza de $e^{T^\star(x') - 1} = \rho(x')$ bajo $q$ es igual a $\chi^2(p \,\|\, q)$, que puede divergir incluso cuando $D_{\textrm{KL}}(p \,\|\, q) < \infty$ (ejercicio :exref:`ex_objectives-estimation-and-dimension`).

<!--en:fee94940-->
## Gradientes lejos y cerca de los datos

<!--en:f83e453c-->
### Pendiente de la divergencia frente a la separación

<!--en:8cdbd260-->
Para ver cómo se comportan las divergencias poblacionales a medida que se separan dos distribuciones, consideremos $p = \mathcal{N}(0, 1)$ y $q = \mathcal{N}(\mu, 1)$ en función de la separación $\mu > 0$. Aquí $W_1(p, q) = \mu$ tiene derivada constante $1$, $\mathrm{JS}(p, q)$ se puede integrar numéricamente y $\mathrm{MMD}^2(p, q)$ bajo el núcleo gaussiano RBF de ancho de banda $s$ tiene la integral gaussiana exacta:

<!--en:26b9c8c2-->
cuya derivada respecto a $\mu$ alcanza su máximo en $\mu = \sqrt{s^2 + 2}$ ($\approx 4.2$ para $s = 4$) antes de decaer como $e^{-\mu^2/(2(s^2+2))}$.

<!--en:3a678a95-->
Como muestran la gráfica y la :numref:`fig_gan_critics_separated`, la derivada de $\mathrm{JS}(p, q)$ cae más de dos órdenes de magnitud en $\mu = 7$ ($0.0013$ frente a $0.20$ en $\mu = 1$) y llega a $1.5 \times 10^{-22}$ en $\mu = 20$. En cambio, $W_1$ mantiene una pendiente unitaria a cualquier distancia y $\mathrm{MMD}^2$ conserva un gradiente fuerte hasta separaciones del orden del ancho de banda del núcleo $s$.

<!--en:edb4e05b-->
![Críticos óptimos cuando $p$ (azul) y $q$ (naranja) tienen soportes disjuntos. Izquierda: el crítico óptimo de JS $\log(p/q)$ toma los valores $+\infty$ en $\operatorname{supp}(p)$ y $-\infty$ en $\operatorname{supp}(q)$, con pendiente nula en ambos. Centro: el potencial de Kantorovich de $W_1$ es una rampa lineal de pendiente unitaria. Derecha: la función testigo de MMD $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ es una diferencia suave de protuberancias de núcleo cuya cola se inclina hacia $p$.](../img/mdl-gan-critics-separated.svg)

<!--en:98df1a64-->
### Críticos entrenados desde un inicio separado

<!--en:77f76371-->
Las curvas teóricas de divergencia suponen un crítico óptimo sobre todas las funciones medibles. En la práctica, el crítico es una red neuronal finita entrenada durante unos pocos pasos por cada actualización del generador. Para comprobar cómo se comportan los críticos entrenados desde una inicialización lejana, ajustamos un generador de posición 1D $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) que parte de $\theta_0 = 6$ a $p = \mathcal{N}(0, 1)$; actualizamos $\theta$ mediante SGD estándar (para que los tamaños de paso reflejen directamente la magnitud del gradiente) frente a un crítico ReLU de 2 capas ocultas actualizado 5 veces por cada paso del generador.

<!--en:fcc72060-->
`train_shift` ejecuta cinco pasos de Adam para el crítico por cada paso del generador, lo que lo mantiene cerca de su mejor respuesta. El generador da pasos de gradiente simples con una tasa de aprendizaje de $0.01$: Adam reescalaría cada paso aproximadamente al valor de su tasa de aprendizaje y ocultaría el tamaño del gradiente, que es precisamente lo que queremos observar. La función registra $\theta$ y el gradiente del generador en cada paso. Un valor positivo de `gp` añade la penalización del gradiente a la pérdida del crítico, y `one_sided=True` penaliza solo las pendientes mayores que uno, $\max(0, |T'| - 1)^2$; cuando `critic_loss` es `None`, el generador minimiza `gen_loss` sobre los dos lotes.

<!--en:7dc1085e-->
Comparamos seis configuraciones con tres semillas cada una: logística saturante, logística no saturante, bisagra, WGAN-GP ($\gamma = 10$, penalización bilateral $(|T'| - 1)^2$), WGAN-GP con penalización unilateral $\max(0, |T'| - 1)^2$ y MMD con ancho de banda mediano. Para cada ejecución presentamos la mediana de la magnitud del gradiente del generador en los primeros 100 pasos, la trayectoria de $\theta$, el paso de *llegada* (el primer paso con $|\theta| < 0.5$) y la desviación *máxima* $\max |\theta|$ tras la llegada.

<!--en:17eacacf-->
Los resultados aclaran en qué se diferencian los críticos neuronales prácticos de los óptimos teóricos sin restricciones:

<!--en:6ddf4f87-->
- **Logística saturante frente a no saturante:** Como en la :numref:`sec_basic_gan`, el gradiente del generador saturante es diminuto ($\sim 0.01$) y $\theta$ apenas se mueve de $6.0$ a $5.76$, mientras que el generador no saturante recibe un gradiente fuerte ($\sim 3$) y alcanza el objetivo antes del paso 400.

<!--en:a555fb01-->
- **Crítico de bisagra:** Aunque el crítico de bisagra teóricamente óptimo $\operatorname{sign} \lambda$ tiene pendiente nula dentro de ambas nubes, un MLP ReLU finito interpola suavemente a través de la brecha con pendiente $1.1\text{--}1.7$ y conduce el generador hasta el objetivo en los pasos $700\text{--}950$.

<!--en:78404f8c-->
- **MMD con ancho de banda mediano:** Aparte de la variante saturante, es la única que no ha llegado en el paso 1500, donde $\theta \approx 1.3$. Aquí el generador avanza despacio, pero no se ha estancado. Como la heurística de la mediana mantiene el ancho de banda comparable a la separación, el gradiente nunca se desvanece. Con un valor de $\sim 0.2$, resulta unas seis veces menor que la pendiente de los críticos de $W_1$ del punto siguiente, por lo que los pasos de gradiente simples de tamaño $0.01$ necesitan proporcionalmente más iteraciones.

<!--en:75587f3d-->
- **WGAN-GP bilateral frente a unilateral:** Ambas variantes de $W_1$ atraen al generador hacia el origen con pendiente $\approx 1.26$ (minimizar $-ad + 10(a-1)^2$ da $a = 1 + d/20$) y llegan cerca del paso 500. Tras la llegada, sin embargo, todas las ejecuciones bilaterales `W1 + GP` sobrepasan ampliamente el objetivo (`farthest` $> 1$, hasta $> 7$), mientras que ninguna ejecución unilateral se aleja más allá de su punto de llegada (`farthest` $\le 0.5$), y en el paso 1000 todas quedan a menos de $0.06$ del origen. ¿Por qué? Una vez que $\theta$ cruza $0$, el crítico debe invertir su pendiente de negativa a positiva. Como la penalización bilateral $(|T'| - 1)^2$ penaliza con $\gamma$ a un crítico plano ($T' = 0$), crea una barrera de potencial en la pendiente nula que atrapa al crítico en el signo anterior ($1 - d/20$) o hace que mueran todas las unidades ReLU, como se comprueba a continuación al inspeccionar las pendientes del crítico y los recuentos de unidades ReLU activas en el paso 1500:

<!--en:3b6d49b8-->
La penalización unilateral $\max(0, |T'| - 1)^2$ no impone penalización alguna cuando $|T'| \leq 1$, de modo que el crítico puede atravesar libremente la pendiente nula cuando $\theta$ alcanza los datos. En la :numref:`sec_gan_convergence` se analizan penalizaciones centradas en cero ($R_1$ y $R_2$) que llevan activamente la pendiente del crítico a cero en el equilibrio.

<!--en:c51cc6f3-->
### Comparación de cinco objetivos en una mezcla gaussiana 2D

<!--en:07949ab4-->
A continuación, comparamos cinco objetivos cuando los soportes del generador y de los datos se solapan: logística no saturante, mínimos cuadrados, bisagra, bisagra cuadrática y MMD con múltiples anchos de banda ($s \in \{0.5, 1.0, 2.0\}$). El generador `MixtureGenerator` parametriza una mezcla gaussiana de 3 componentes inicializada con medias desplazadas `mu_0` y escalas más estrechas `A_0 = 0.4 * I` ($\mathrm{JS}(p, q_0) \approx 0.53$ nats).

<!--en:02efdecb-->
El punto de partida se encuentra a aproximadamente medio nat de los datos. La variante de MMD minimiza la $\mathrm{MMD}^2$ insesgada por minilote bajo la suma de tres núcleos RBF con anchos de banda $0.5$, $1$ y $2$, un núcleo sensible a varias escalas.

<!--en:2c7d4ef8-->
`train_toy` recibe ambas pérdidas como argumentos y alterna un paso del crítico con un paso del generador. La variante de MMD, almacenada con `None` como pérdida del crítico, ejecuta solo el paso del generador, sobre `mmd2_loss(X, fake)` en lugar de las puntuaciones del crítico. Cada 200 pasos registra el valor exacto de $\mathrm{JS}(p, q_t)$.

<!--en:1ac9d9d8-->
Para cada una de las tres semillas por objetivo, presentamos la mediana de $\mathrm{JS}(p, q_t)$ en los últimos 2000 pasos y el primer paso en que se alcanza $\mathrm{JS}(p, q_t) < 0.1$ y $< 0.01$ nats.

<!--en:e0236c73-->
Los cinco objetivos reducen $\mathrm{JS}(p, q_t)$ desde $0.53$ nats hasta unas pocas milésimas de nat o menos. La minimización directa de MMD (que no sigue a un crítico cambiante) logra el ajuste final más estrecho ($0.0001$ nats), mientras que la pérdida de bisagra se estabiliza ligeramente por encima ($0.003\text{--}0.007$ nats) de los objetivos de enlace suave (logística, mínimos cuadrados y bisagra cuadrática, todos $\leq 0.0024$ nats; ejercicio :exref:`ex_objectives-plateaus-lag`). A continuación, la :numref:`sec_gan_relativistic` examina críticos que comparan muestras reales y generadas por pares en lugar de puntuar cada muestra de forma aislada.

<!--en:30ac03ff-->
## Resumen

<!--en:c3d48236-->
Todo objetivo adversarial sobre muestras individuales toma el supremo de los pagos esperados sobre una clase de críticos $\mathcal{T}$ (:eqref:`eq_gan_template`), por lo que resulta convexo en la distribución $q$, aunque sigue siendo no convexo en los parámetros $\theta$ del generador. Con un crítico sin restricciones, las pérdidas de clasificación simétricas basadas en margen evalúan la $f$-divergencia determinada por su brecha del riesgo de Bayes $\Delta_\ell(p, q)$ (:numref:`tab_gan_loss_divergences`), y los críticos óptimos producen funciones de enlace monótonas de $\lambda = \log(p/q)$. Por su parte, la cota variacional de Fenchel-Young (:eqref:`eq_gan_fgan_bound`) extiende esta dualidad a $f$-divergencias asimétricas. En cambio, sustituir los pagos no lineales por esperanzas lineales sobre una clase restringida de funciones $\mathcal{F}$ define las métricas integrales de probabilidad, en particular la discrepancia máxima de medias sobre la bola unitaria de un RKHS y la distancia de Wasserstein-1 sobre funciones 1-Lipschitz. Cuando los soportes se separan, las $f$-divergencias se saturan, mientras que $W_1$ mantiene una pendiente unitaria y $\mathrm{MMD}^2$ aporta gradientes informativos hasta el ancho de banda del núcleo; en la práctica, los críticos neuronales finitos interpolan suavemente a través de las separaciones siempre que se combinen con una pérdida no saturante para el generador.

<!--en:2294243a-->
## Ejercicios

<!--en:f64d284f-->
1. [code] **Convexidad en el espacio de distribuciones frente al espacio de parámetros.** Todo objetivo de la forma dada por la :eqref:`eq_gan_template` es convexo en $q$, pero un generador paramétrico varía $\theta$ en lugar de $q$ directamente. Use `normal_pdf`, `js_1d` y `xs`.
    1. Sean $p = \mathcal{N}(0, 1)$ y $q_0 = \mathcal{N}(8, 1)$. Verifique mediante segundas diferencias que $\mathrm{JS}(p, q_t)$ es convexa en $t \in [0, 1]$ a lo largo del camino de mezcla lineal $q_t = (1 - t)\, q_0 + t\, p$.
    1. Ahora sean $p = 0.7\, \mathcal{N}(-4, 1) + 0.3\, \mathcal{N}(4, 1)$ y $q_\theta = \mathcal{N}(\theta, 1)$. Represente $\mathrm{JS}(p, q_\theta)$ para $\theta \in [-6, 6]$ e identifique sus mínimos y máximos locales.
    1. ¿Por qué estas características no convexas en $\theta$ no contradicen la convexidad en $q$?
   :exlabel:`ex_objectives-convexity-parameterization`

<!--en:fe1858c5-->
1. **Conjugada convexa de Jensen-Shannon.** El doble de la divergencia de Jensen-Shannon corresponde a la función de divergencia $f(u) = u \log u - (u + 1) \log \frac{u + 1}{2}$.
    1. Deduzca su conjugada convexa $f^*(t) = -\log(2 - e^t)$ con dominio $t < \log 2$.
    1. Demuestre que, bajo la reparametrización $T(x) = \log(2 \sigma(D(x)))$, el crítico óptimo $T^\star = f'(\rho)$ corresponde a $D^\star = \lambda$, y la cota variacional de la :eqref:`eq_gan_fgan_bound` se convierte en $2 \log 2 + V(D)$, donde $V(D)$ es el objetivo clásico de GAN con pérdida logarítmica de la :numref:`sec_basic_gan`.
   :exlabel:`ex_objectives-variational-bound-eqref-eq`

<!--en:d0822db7-->
1. [code] **Pesos del generador y desfase del crítico en la mezcla gaussiana.** ● Use `train_toy` y los cinco objetivos de la :numref:`subsec_gan_objectives_testbed`.
    1. Combine la pérdida logística del crítico con la pérdida lineal del generador $-D(x')$ (peso $w = 1$) y compárela con la pérdida no saturante $-\log \sigma(D(x'))$ en tres semillas según el primer paso en que $\mathrm{JS}(p, q_t) < 0.1$ nats. Explique la diferencia a partir de sus pesos por muestra.
    1. Compruebe si el valor final ligeramente más alto de $\mathrm{JS}$ con la pérdida de bisagra se debe al desfase del crítico o al ruido de minilote; para ello, ejecute dos controles con tres semillas: (i) 5 actualizaciones del crítico por cada actualización del generador y (ii) un tamaño de lote del crítico $4\times$ mayor.
   :exlabel:`ex_objectives-plateaus-lag`

<!--en:84b3b57e-->
1. [code] **Complejidad muestral y dimensión.** ● Sean $p = \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_x})$ y $q = \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}_{d_x})$ con $\|\boldsymbol{\mu}\| = 1$, de modo que $W_1(p, q) = 1$ en cualquier dimensión $d_x$.
    1. Estime $W_1$ a partir de dos muestras de tamaño $n$ mediante asignación lineal óptima (`scipy.optimize.linear_sum_assignment`) para $d_x \in \{1, 2, 10, 50\}$ y $n \in \{100, 400, 1600\}$, y represente el error relativo frente a $n$ en ejes log-log. Compare el resultado con el estimador insesgado de $\mathrm{MMD}^2$ con un núcleo RBF de ancho de banda $s = \sqrt{d_x}$.
    1. Mida la distancia $W_1$ empírica entre dos muestras independientes de tamaño $n = 256$ extraídas de la *misma* distribución $p$ en dimensión $d_x = 50$.
    1. Evalúe la cota variacional de la KL directa (:eqref:`eq_gan_fgan_bound`) para `critics['forward KL']` mediante cuadratura en `grid_2d` y compárela con el valor real $D_{\textrm{KL}}(p \,\|\, q) \approx 0.16$ nats y con estimaciones por minilote de tamaño 512. ¿Por qué un minilote finito de $q$ puede sobreestimar la cota cuando $T(x')$ sobrepasa $1 + \lambda(x')$ en regiones donde $q(x')$ es pequeño?
   :exlabel:`ex_objectives-estimation-and-dimension`

<!--en:c1e425da-->
1. **$f$-divergencias simétricas a partir de pérdidas de clasificación.** ●● Toda pérdida de clasificación basada en margen (:eqref:`eq_gan_margin`) tiene un riesgo de Bayes simétrico $L(\eta) = L(1 - \eta)$ y, por tanto, evalúa una $f$-divergencia simétrica. Recíprocamente (:citet:`Nguyen.Wainwright.Jordan.2009`, corolario 3), sea $f$ convexa en $(0, \infty)$ con $f(1) = 0$, $f(u) = u f(1/u)$ y $f(0) = \lim_{u \to 0} f(u) < \infty$, y defina

   $$
   L(\eta) = 2 f(0) - 2 (1 - \eta)\, f\!\left( \frac{\eta}{1 - \eta} \right), \qquad 0 < \eta < 1.
   $$

    1. Demuestre que $L(\eta)$ es cóncava, simétrica respecto a $\tfrac12$, se anula cuando $\eta \to 0$ o $1$ y tiene brecha del riesgo de Bayes $\Delta_\ell(p, q) = D_f(p \,\|\, q)$.
    1. Para $L$ diferenciable y $\hat\eta = \sigma(t)$, defina la pérdida sobre muestras reales $-\ell(t) = L(\hat\eta) + (1 - \hat\eta) L'(\hat\eta)$. Demuestre que $-\ell(-t) = L(\hat\eta) - \hat\eta L'(\hat\eta)$, que el riesgo condicional se minimiza en $\hat\eta = \eta$ con valor $L(\eta)$ y que $-\ell(t) \geq 0$.
    1. Verifique que al aplicar esta construcción a la divergencia de Jensen-Shannon se recupera la pérdida logística.
   :exlabel:`ex_objectives-divergences-a-loss-can-reach`

<!--en:48fc4d1f-->
[Discusiones](https://d2l.discourse.group/t/36809)

<!--en:c21b2e3b-->
Objetivos adversariales y divergencias<br>**pagos de clasificación y $f$-divergencias · enlaces óptimos del crítico · dual de Fenchel-Young ($f$-GAN) · IPM de MMD y Wasserstein-1 · gradientes en soportes separados**

<!--en:f42e47c8-->
::: {.slide title="Por qué las implementaciones de GAN ofrecen varios objetivos"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:6023ceba-->
- **1. Saturación de la divergencia poblacional:** Cuando los soportes se separan (p. ej., $\mathcal{N}(0, 1)$ frente a $\mathcal{N}(7, 1)$), $\mathrm{JS}(p, q)$ queda a menos de un $0.1\%$ de $\log 2$ con derivada $0.0013$.

<!--en:550fbd6c-->
- **2. Geometría de la clase de funciones del crítico ($\mathcal{T}$):** ¿El crítico $D \in \mathcal{T}$ salta de forma discontinua entre los soportes o mantiene un gradiente espacial no nulo $\nabla_x D(x')$ a través de la brecha vacía?

<!--en:6e0d21c7-->
- **3. Ponderación de la pérdida del generador:** ¿La pérdida del generador transmite $\nabla_x D(x')$ (`w_ns ≈ 1`) o lo multiplica por un peso que se desvanece exponencialmente (`w_sat ≈ e^D → 0`)?

<!--en:16b48a87-->
::: {.slide title="Plantilla general para discrepancias adversariales"}

<!--en:4b1803a3-->
[Formulación unificadora]{.kicker}

<!--en:2906fe06-->
- **Pagos de clasificación ($\mathcal{T}$ sin restricciones):** Las pérdidas de margen no lineales $(\ell_p, \ell_q)$ estiman enlaces monótonos de $\lambda(x) = \log(p/q)$ y evalúan **$f$-divergencias** (o JS en el espacio producto bajo emparejamiento).

<!--en:cf5a4753-->
- **Métricas integrales de probabilidad ($\mathcal{T}$ restringida):** Pagos lineales $\ell_p(t) = t, \ell_q(t) = -t$ en una bola RKHS (**MMD**) o una bola 1-Lipschitz (**$W_1$**).

<!--en:7fd92f85-->
- **Convexidad en el espacio de medidas:** Como supremo de esperanzas lineales en $q$, $d(p, q)$ es siempre convexo en $q$ (aunque no convexo en los pesos del generador $\theta$).

<!--en:e5372b4f-->
::: {.slide title="De la probabilidad a posteriori a las brechas del riesgo de Bayes"}

<!--en:ae898812-->
[Intuición con dos resultados]{.kicker}

<!--en:6b488470-->
- **Ejemplo de dos estados ($p = (\frac{3}{4}, \frac{1}{4}), q = (\frac{1}{4}, \frac{3}{4})$):** Toda pérdida de clasificación puntúa exactamente la misma probabilidad a posteriori de Bayes $\eta(x) = \frac{p(x)}{p(x) + q(x)}$ ($\frac{3}{4}$ en cara, $\frac{1}{4}$ en cruz) frente al nivel de referencia a ciegas $\eta = \frac{1}{2}$.

<!--en:3d73a8f6-->
- **Divergencias inducidas por la brecha del riesgo de Bayes $\Delta_\ell = L(\frac{1}{2}) - \mathbb{E}_m[L(\eta)]$:**
  - **Logística:** $\log 2 - H_b(\frac{3}{4}) \approx 0.131\text{ nats} = \mathrm{JS}(p, q)$.
  - **Cuadrática (LSGAN):** $\frac{1}{4} - \frac{3}{16} = \frac{1}{16} = \frac{1}{4}\chi^2(p \,\|\, m)$.
  - **Bisagra:** $1 - \frac{1}{2} = \frac{1}{2} = \mathrm{TV}(p, q)$.

<!--en:2ac2aa22-->
::: {.slide title="Teorema: toda pérdida de clasificación es una f-divergencia"}

<!--en:bd11cf1b-->
[La brecha del riesgo de Bayes]{.kicker}

<!--en:6329130e-->
- **Riesgo de Bayes condicional cóncavo:** $L(\eta) = \inf_t \{-\eta\,\ell(t) - (1 - \eta)\,\ell(-t)\}$ es cóncavo en $[0, 1]$ por ser un ínfimo de funciones afines de $\eta$.

<!--en:01a22bf8-->
- **Generador convexo de la $f$-divergencia:** El cambio a la razón de densidades $u = p(x)/q(x)$ (donde $\eta = u/(u+1)$) hace que $f(u)$ sea convexa en $[0, \infty)$ con $f(1) = 0$.

<!--en:79ffb371-->
- **Enlace monótono del crítico $D^\star(\lambda)$:** El crítico óptimo puntual es una función monótona del logaritmo de la razón de densidades $\lambda = \log(p/q)$.

<!--en:503e87d4-->
::: {.slide title="Pérdidas de clasificación estándar y enlaces del crítico"}

<!--en:077f2737-->
[Taxonomía de pérdidas de margen]{.kicker}

<!--en:5c767302-->
Cada pérdida de margen produce una brecha de divergencia $\Delta_\ell$ y un crítico óptimo $D^\star$, un **enlace** monótono de $\lambda = \log(p/q)$:

<!--en:bb2663a3-->
| Objetivo | Pérdida de margen $-\ell(t)$ | Riesgo de Bayes $L(\eta)$ | Brecha $\Delta_\ell(p, q)$ | Enlace óptimo $D^\star(\lambda)$ | Pérdida práctica de $G$ |

<!--en:e9743e23-->
| **Logística** | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p, q)$ | $\lambda$ | $-\log \sigma(D)$ |

<!--en:453b95cb-->
| **Mínimos cuadrados** | $\tfrac{1}{4}(1 - t)^2$ ($t = 2D - 1$) | $\eta(1 - \eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac{1}{2}(D - 1)^2$ |

<!--en:13da453b-->
| **Bisagra cuadrática** | $\max(0, 1 - t)^2$ | $4\eta(1 - \eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda / 2)$ | $-D$ |

<!--en:3feeb406-->
| **Bisagra** | $\max(0, 1 - t)$ | $2\min(\eta, 1 - \eta)$ | $\mathrm{TV}(p, q)$ | $\operatorname{sign}(\lambda)$ | $-D$ |

<!--en:ea3091a9-->
::: {.slide title="La cota variacional de Fenchel-Young (f-GAN)"}

<!--en:12f3df2b-->
[Divergencias asimétricas y no acotadas]{.kicker}

<!--en:0989a0db-->
- **Por qué se necesitan pagos asimétricos $\ell_p \neq \ell_q$:** Toda pérdida de margen simétrica tiene una brecha acotada $\Delta_\ell \le L(\frac{1}{2})$ y no puede representar divergencias asimétricas no acotadas como la KL directa $D_{\textrm{KL}}(p \,\|\, q)$.

<!--en:f0b922d8-->
- **Conjugada de Fenchel $f^*(t) = \sup_u \{ut - f(u)\}$:** Alcanza la igualdad en $T^\star(x) = f'(p(x)/q(x))$; para la KL directa ($f(u) = u\log u$), $f^*(t) = e^{t-1}$ y $T^\star(x) = 1 + \lambda(x)$.

<!--en:c6fe870e-->
::: {.slide title="Verificación empírica de las funciones de enlace del crítico"}

<!--en:dd69a946-->
[Benchmark con mezcla de gaussianas 2D]{.kicker}

<!--en:2367903b-->
Se entrenan nuevos críticos MLP de 3 capas con ReLU con fuga ($2 \to 64 \to 64 \to 1$) durante $3{,}000$ pasos frente a una mezcla fija $q$ de 3 gaussianas 2D ($\mathrm{JS}(p, q) = 0.033$ nats) en la que $\lambda(x) = \log(p(x)/q(x))$ se conoce en forma cerrada:

<!--en:74aa0cea-->
- **Recuperación exacta del enlace:** Evaluadas en $300$ realizaciones reales y $300$ generadas, las cuatro redes entrenadas siguen sus funciones de enlace teóricas de $\lambda$:
  - **Logística:** Identidad $D^\star(\lambda) = \lambda$
  - **Mínimos cuadrados:** Sigmoide $D^\star(\lambda) = \sigma(\lambda)$
  - **Bisagra:** Función escalón $D^\star(\lambda) = \operatorname{sign}(\lambda)$ (con mayor dispersión cerca de $\lambda = 0$, donde cualquier $D \in [-1, 1]$ alcanza el riesgo óptimo)
  - **KL directa:** Recta desplazada $T^\star(\lambda) = 1 + \lambda$

<!--en:29061718-->
::: {.slide title="Métricas integrales de probabilidad (IPM) y MMD"}

<!--en:a857ad5d-->
[Restricción de la clase del crítico]{.kicker}

<!--en:8ca876e0-->
Mientras que las $f$-divergencias combinan un crítico sin restricciones con pagos no lineales, las **métricas integrales de probabilidad (IPM)** emplean pagos lineales $\ell_p(t) = t$ y $\ell_q(t) = -t$ sobre una clase simétrica restringida de funciones $\mathcal{F}$:

<!--en:4b68dbdf-->
- **Definición de IPM:**
  $$d_{\mathcal{F}}(p, q) = \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}$$

<!--en:bb9ab86c-->
- **Discrepancia máxima de medias (MMD; Gretton et al., 2012):** Elegir $\mathcal{F}$ como la bola unitaria de un RKHS con núcleo definido positivo $k(x, x')$ (p. ej., gaussiano RBF $e^{-\|x - x'\|^2 / (2s^2)}$) produce una distancia al cuadrado en forma cerrada que no requiere red crítica:
  $$\mathrm{MMD}^2(p, q) = \mathbb{E}_{p,p}[k(x, \tilde{x})] + \mathbb{E}_{q,q}[k(x', \tilde{x}')] - 2\mathbb{E}_{p,q}[k(x, x')]$$

<!--en:02e91377-->
::: {.slide title="Distancia de Wasserstein-1 y críticos de Lipschitz"}

<!--en:d8b43afd-->
[Dualidad del transporte óptimo]{.kicker}

<!--en:539fbcd8-->
- **Dualidad de Kantorovich-Rubinstein:** Restringir la clase testigo $\mathcal{F}$ de la IPM a las **funciones 1-Lipschitz** ($|T(x) - T(y)| \le \|x - y\|$) recupera la distancia de transporte de tierra $W_1(p, q)$.

<!--en:ba61fc73-->
- **Tres mecanismos neuronales de imposición:** Recorte de pesos (restringe la capacidad), penalización del gradiente en rayos de WGAN-GP (el objetivo bilateral de pendiente unitaria crea una barrera en $q = p$) y normalización espectral ($W \leftarrow W/\sigma_{\max}(W)$).

<!--en:d27f6b58-->
::: {.slide title="Complejidad muestral en altas dimensiones: MMD frente a W₁"}

<!--en:e192f361-->
[Dificultades del escalado estadístico]{.kicker}

<!--en:fe432632-->
- **MMD con núcleo fijo ($O(n^{-1/2})$ en cualquier dimensión):** El estimador insesgado mediante estadístico U `mmd2_unbiased` converge a la tasa paramétrica $O(n^{-1/2})$, independiente de $d_x$.

<!--en:1005b8a9-->
- **$W_1$ empírica ($O(n^{-1/d_x})$ para $d_x > 2$):** El transporte óptimo empírico exacto sufre la maldición de la dimensionalidad (Weed y Bach, 2019); WGAN funciona en la práctica porque su arquitectura neuronal suave actúa como testigo paramétrico.

<!--en:2e0aa962-->
- **Explosión de la varianza en $f$-GAN variacional:** En el dual de la KL directa, $e^{T^\star(x')-1} = p(x')/q(x')$ tiene varianza $\chi^2(p \,\|\, q)$, que puede divergir incluso cuando $D_{\textrm{KL}}(p \,\|\, q) < \infty$.

<!--en:2bdc7d7b-->
::: {.slide title="Pendiente de la divergencia poblacional frente a la separación" layout="tight"}

<!--en:05498b2f-->
[Gradientes lejos de los datos]{.kicker}

<!--en:a9f4b9f0-->
Comparar gaussianas 1D de varianza unitaria $p = \mathcal{N}(0, 1)$ y $q = \mathcal{N}(\mu, 1)$ según la separación $\mu > 0$ muestra cómo responde cada divergencia poblacional cuando las distribuciones se separan:

<!--en:79ac491b-->
- **Wasserstein-1 ($W_1(p, q) = \mu$):** Mantiene una derivada unitaria constante $\frac{d}{d\mu}W_1 = 1$ para cualquier separación $\mu$.

<!--en:aba3f514-->
- **$\mathrm{MMD}^2$ con núcleo gaussiano (ancho de banda $s = 4$):**
  $$\mathrm{MMD}^2(\mu) = \frac{2s}{\sqrt{s^2 + 2}}\!\left(1 - \exp\!\left(-\frac{\mu^2}{2(s^2 + 2)}\right)\right)$$
  Su pendiente alcanza el máximo en $\mu = \sqrt{s^2 + 2} \approx 4.2$ antes de decaer en la cola gaussiana.

<!--en:d4bd543e-->
- **Jensen-Shannon $\mathrm{JS}(p, q)$:** Su pendiente cae de $0.20$ en $\mu = 1$ a $0.0013$ en $\mu = 7$ y a $1.5 \times 10^{-22}$ en $\mu = 20$.

<!--en:3833196c-->
::: {.slide title="Geometría de los críticos óptimos en soportes disjuntos"}

<!--en:d618fbea-->
[Por qué los críticos suaves aportan gradientes]{.kicker}

<!--en:5dc8586a-->
- **Izquierda (crítico JS sin restricciones $\log(p/q)$):** Toma $+\infty$ en $\operatorname{supp}(p)$ y $-\infty$ en $\operatorname{supp}(q)$, con pendiente espacial nula en ambas nubes.

<!--en:cc11939a-->
- **Centro (potencial de Kantorovich de $W_1$):** Rampa lineal de pendiente unitaria que conecta $q$ con $p$ y proporciona un gradiente restaurador constante a través de la brecha.

<!--en:46e988a7-->
- **Derecha (función testigo de MMD $w(x) = \mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$):** Diferencia suave de protuberancias de núcleo cuya cola se inclina hacia $p$ en distancias comparables al ancho de banda $s$.

<!--en:424bddb9-->
::: {.slide title="Implementación de MMD y penalizaciones del gradiente de WGAN-GP" layout="tight"}

<!--en:8f069e89-->
[Primitivas de código]{.kicker}

<!--en:a64ac00c-->
`mmd2_loss` suma núcleos RBF en varios anchos de banda; `mmd2_median` fija un único ancho de banda en la mediana de las distancias por pares del minilote combinado:

<!--en:2fc319ff-->
::: {.slide title="Implementación de MMD y penalizaciones del gradiente de WGAN-GP (cont.)" layout="tight"}

<!--en:8f069e89-2-->
[Primitivas de código]{.kicker}

<!--en:11f31c51-->
`gradient_penalty` evalúa la penalización bilateral de WGAN-GP $(|D'(x)| - 1)^2$ o la penalización unilateral de Lipschitz $\max(0, |D'(x)| - 1)^2$ en interpolaciones aleatorias $\tilde{x} = uX + (1 - u)X'$:

<!--en:7fa13243-->
::: {.slide title="Críticos neuronales entrenados desde un inicio separado" layout="code"}

<!--en:eac50973-->
[Teoría frente a la práctica con redes]{.kicker}

<!--en:2ba39704-->
Se ajusta un generador de posición 1D $q_\theta = \mathcal{N}(\theta, 1)$ ($x' = \theta + z$) desde $\theta_0 = 6.0$ a $p = \mathcal{N}(0, 1)$ con SGD estándar sobre $\theta$ (para que los tamaños de paso reflejen directamente la magnitud del gradiente) frente a un crítico MLP ReLU de 2 capas actualizado $5$ veces por cada paso del generador:

<!--en:c705792e-->
**Por qué los críticos neuronales finitos se mueven incluso con pérdida logística y de bisagra:** Aunque el crítico de bisagra óptimo *sin restricciones* $\operatorname{sign}(\lambda)$ es plano en ambas nubes, un MLP ReLU finito interpola linealmente a través de la brecha con pendiente $1.1\text{--}1.7$. Un generador lejano se desplaza siempre que el crítico entrenado tenga pendiente no nula en $x'$ **y** la pérdida del generador no se sature (`logistic, NS` llega antes del paso $400$; `logistic, sat.` se estanca en $5.76$).

<!--en:d37035a3-->
::: {.slide title="Por qué WGAN-GP bilateral sobrepasa el equilibrio"}

<!--en:326ec756-->
[La trampa de la barrera de pendiente unitaria]{.kicker}

<!--en:09522ae7-->
Ambas variantes de $W_1$ llevan al generador a $|\theta| < 0.5$ cerca del paso $500$; sin embargo, todas las ejecuciones bilaterales `W1 + GP` sobrepasan después el equilibrio ($|\theta| > 1.1$, hasta $> 7$), mientras que todas las unilaterales `W1 + 1-sided GP` se estabilizan a menos de $0.06$ del origen:

<!--en:0cef4424-->
- **La barrera de pendiente nula:** Cuando $\theta$ cruza $0$, el crítico debe invertir su pendiente $D'$ de negativa a positiva. Como la penalización bilateral $\gamma(|D'| - 1)^2$ penaliza con $\gamma$ en $D' = 0$, el crítico queda atrapado en el signo anterior (empujando $\theta$ hacia afuera) o anula todas las unidades ReLU ocultas (`active = 0`).

<!--en:663fe114-->
- **Solución unilateral:** Penalizar $\gamma\max(0, |D'| - 1)^2$ no aplica recargo cuando $|D'| \le 1$, lo que permite que la pendiente del crítico cruce libremente por cero al acercarse $q$ a $p$.

<!--en:2974f004-->
::: {.slide title="Comparación de cinco objetivos en una mezcla gaussiana 2D" layout="tight"}

<!--en:0dddbda8-->
[Prueba con soportes solapados]{.kicker}

<!--en:f2c956ec-->
Cuando el generador inicial ya se solapa con los datos ($\mathrm{JS}(p, q_0) = 0.529$ nats en la mezcla gaussiana 2D de 3 componentes), se comparan cinco objetivos durante $6{,}000$ pasos alternados con tres semillas cada uno:

<!--en:b58391a0-->
- **Los cinco objetivos no saturantes convergen:** Todas las variantes reducen $\mathrm{JS}(p, q_t)$ desde $0.529$ nats hasta unas pocas milésimas de nat o menos.

<!--en:77666b70-->
- **MMD directa con múltiples anchos de banda ($s \in \{0.5, 1, 2\}$):** No necesita red crítica y logra el ajuste final más estrecho ($0.0001$ nats).

<!--en:0ae626cc-->
- **Enlaces suaves frente al enlace escalonado de bisagra:** Logística, mínimos cuadrados y bisagra cuadrática alcanzan $\le 0.0024$ nats, mientras que el enlace discontinuo de bisagra ($\operatorname{sign}\lambda$) se estabiliza en una meseta ligeramente superior ($0.003\text{--}0.007$ nats).

<!--en:d14c936c-->
::: {.slide title="Comparación de cinco objetivos en una mezcla gaussiana 2D (cont.)"}

<!--en:0dddbda8-2-->
[Prueba con soportes solapados]{.kicker}

<!--en:a5830157-->
Para cada objetivo y semilla, mediana de JS en los últimos 2000 pasos y primeros pasos en que JS desciende por debajo de $0.1$ y $0.01$:

<!--en:4e166d4c-->
::: {.slide title="Repaso de conceptos: divergencias, enlaces y críticos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8c29a79f-->
Comprobación de los conocimientos sobre objetivos adversariales y métricas integrales de probabilidad:

<!--en:491bcea7-->
1. **Pérdida cero-uno frente a KL directa:** La pérdida de clasificación $0\text{--}1$ tiene riesgo de Bayes condicional $L(\eta) = \min(\eta, 1 - \eta)$. ¿Cuál es su brecha del riesgo de Bayes $\Delta_\ell(p, q)$ y por qué ninguna pérdida de clasificación simétrica no negativa puede evaluar la divergencia KL directa $D_{\textrm{KL}}(p \,\|\, q)$?

<!--en:92b810a9-->
2. **Distancia de gradiente máximo en MMD:** Para gaussianas 1D unitarias $p = \mathcal{N}(0, 1)$ y $q = \mathcal{N}(\mu, 1)$ bajo un núcleo gaussiano RBF de ancho de banda $s = 4$, ¿para qué separación $\mu$ es máximo el gradiente $\frac{d}{d\mu}\mathrm{MMD}^2(p, q)$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:88c853ef-->
1. $L(\frac{1}{2}) - \mathbb{E}_m[\min(\eta, 1 - \eta)]$ $= \frac{1}{2}\int |p - q|\,\frac{dx}{2}$ $= \mathbf{\frac{1}{2}\mathrm{TV}(p, q)}$ (la mitad de la brecha de bisagra). Toda pérdida no negativa cumple $L(\eta) \ge 0$, por lo que su brecha está acotada superiormente por $\Delta_\ell(p, q) \le L(\frac{1}{2}) < \infty$, mientras que $D_{\textrm{KL}}(p \,\|\, q)$ no está acotada y es asimétrica.

<!--en:4ea948b9-->
2. Al derivar $1 - \exp(-\mu^2 / (2(s^2 + 2)))$ respecto a $\mu$ se obtiene $\propto \mu\exp(-\mu^2 / (2(s^2 + 2)))$, que alcanza el máximo en $\mu = \sqrt{s^2 + 2} = \sqrt{18} \approx \mathbf{4.24}$.

<!--en:1dd86c36-->
::: {.slide title="Repaso de conceptos: divergencias, enlaces y críticos (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8c09a833-->
3. **Por qué los críticos de bisagra siguen moviendo un generador separado:** En el óptimo teórico $D^\star(x) = \operatorname{sign}(\lambda(x))$, el crítico de bisagra tiene derivada $0$ en todas partes salvo en la frontera de decisión. ¿Por qué el crítico de bisagra entrenado siguió llevando $\theta_0 = 6 \to 0$?

<!--en:23db34b8-->
**Respuesta:**

<!--en:0484d819-->
3. Una red ReLU lineal por tramos finita entrenada durante un número finito de pasos no salta de forma discontinua de $+1$ a $-1$; interpola linealmente a través de la brecha entre ambas nubes con pendiente $\approx 1.1\text{--}1.7$, y la pérdida lineal del generador $-D(x')$ transmite esa pendiente directamente a $\theta$.

<!--en:015ad4df-->
::: {.slide title="Resumen: objetivos adversariales y divergencias"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:4872bde4-->
| Familia de objetivos | Pérdida / restricción del crítico | Discrepancia poblacional | Crítico óptimo $D^\star$ | Comportamiento en soportes separados |

<!--en:67097a0a-->
| **Logística (no sat.)** | $\operatorname{softplus}(-D(x)) + \operatorname{softplus}(D(x'))$ | $\mathrm{JS}(p, q)$ ($G$ desciende $2\,D_{\textrm{KL}}(m \,\|\, p)$) | $\lambda(x) = \log \frac{p(x)}{q(x)}$ | La $\mathrm{JS}$ poblacional se satura; el crítico neuronal + $w_{\textrm{ns}}$ mueve a $G$ |

<!--en:b0b5722e-->
| **Mínimos cuadrados (LSGAN)** | $\frac{1}{2}(D(x) - 1)^2 + \frac{1}{2}D(x')^2$ | $\frac{1}{8}\int \frac{(p - q)^2}{p + q}$ ($\frac{1}{4}\chi^2(p \,\|\, m)$) | $\sigma(\lambda(x)) = \frac{p(x)}{p(x) + q(x)}$ | El enlace acotado $\sigma(\lambda) \in (0, 1)$ se aplana en las colas lejanas |

<!--en:879ac9d3-->
| **Bisagra / bisagra cuadrática** | $\max(0, 1 - D(x)) + \max(0, 1 + D(x'))$ | $\mathrm{TV}(p, q)$ (o $\chi^2(p \,\|\, m)$ para bisagra cuadr.) | $\operatorname{sign}(\lambda(x))$ (o $\tanh \frac{\lambda}{2}$) | Pendiente lineal hasta $2/\kappa$ con un crítico $\kappa$-Lipschitz |

<!--en:8a648569-->
::: {.slide title="Resumen: objetivos adversariales y divergencias (cont.)"}

<!--en:c5a222f8-2-->
[Ideas clave]{.kicker}

<!--en:4872bde4-2-->
| Familia de objetivos | Pérdida / restricción del crítico | Discrepancia poblacional | Crítico óptimo $D^\star$ | Comportamiento en soportes separados |

<!--en:5adb6d1a-->
| **Cota dual de $f$-GAN** | $-\mathbb{E}_p[T(x)] + \mathbb{E}_q[f^*(T(x'))]$ | Cualquier $f$-divergencia $D_f(p \,\|\, q)$ | $f'(p(x)/q(x))$ | Permite optimizar la KL directa ($1 + \lambda$), pero con alta varianza del estimador |

<!--en:f13db22c-->
| **MMD con núcleo** | Estadístico U en forma cerrada (sin red crítica) | $\mathrm{MMD}^2(p, q)$ en la bola del RKHS | Testigo $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ | $O(n^{-1/2})$ en cualquier dimensión; pendiente fuerte hasta el ancho de banda $s$ |

<!--en:a339ef3e-->
| **Wasserstein-1 ($W_1$)** | $\mathbb{E}_q[T(x')] - \mathbb{E}_p[T(x)]$ + reg. Lipschitz | $W_1(p, q)$ (distancia de transporte de tierra) | Potencial de Kantorovich ($\|\nabla T^\star\| = 1$) | Pendiente unitaria a cualquier distancia; GP bilateral sobrepasa $q = p$ |
