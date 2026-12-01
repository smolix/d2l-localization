<!--en:65379d98-->
# Objetivos relativistas

<!--en:5ea410fa-->
Un crítico clasificador estándar puntúa cada muestra frente a un umbral fijo en cero ($D(x') > 0$). Sin embargo, en muchos escenarios las comparaciones por pares resultan más naturales que las puntuaciones absolutas, de forma similar a los modelos de preferencia de Bradley-Terry (:numref:`sec_regularized`), que convierten la diferencia de puntuaciones entre dos candidatos en una probabilidad de victoria. :citet:`Jolicoeur-Martineau.2019` introdujo críticos de GAN *relativistas* que toman una muestra real $x \sim p$ y una muestra generada $x' \sim q$, y predicen cuál es real a partir de su diferencia de puntuaciones $D(x) - D(x')$.

<!--en:5045403a-->
Dado que la receta de R3GAN que construiremos en la :numref:`sec_gan_convergence` y usaremos en el resto del capítulo se basa en este objetivo por pares, analizamos aquí tres preguntas:

<!--en:78595a6f-->
1. ¿Sigue recuperando el crítico óptimo de ordenación por pares el logaritmo de la razón de densidades $\lambda(x) = \log(p(x)/q(x))$?

<!--en:01ace11a-->
2. ¿Qué divergencia mide el objetivo por pares en su óptimo y cómo se compara con $\mathrm{JS}(p, q)$?

<!--en:7537a329-->
3. ¿En qué condiciones elimina la ordenación por pares los mínimos locales con omisión de modos?

<!--en:f37648b9-->
## Puntuación de pares

<!--en:1d856b33-->
### El crítico de emparejamiento de Bradley-Terry

<!--en:40a9ff30-->
Dado un par independiente $(x, x')$ con $x \sim p$ y $x' \sim q$, el objetivo de *emparejamiento relativista* (en inglés, relativistic pairing; RpGAN, :citet:`Jolicoeur-Martineau.2019,Jolicoeur-Martineau.2020`) modela la probabilidad de que $x$ sea más realista que $x'$ mediante la verosimilitud de Bradley-Terry $\sigma(D(x) - D(x'))$ :cite:`Bradley.Terry.1952`:

<!--en:e2056be1-->
El crítico maximiza $\Phi(D)$ (minimiza $-\Phi(D)$). En un minilote, `rpgan_loss_D` promedia $-\log \sigma(D(x_i) - D(x'_i)) = \operatorname{softplus}(D(x'_i) - D(x_i))$ sobre pares alineados $(x_i, x'_i)$, mientras que `rpgan_loss_G` implementa la pérdida no saturante del generador intercambiando los argumentos:

<!--en:a71a9a67-->
### Invariancia ante desplazamientos y el crítico óptimo

<!--en:25861b39-->
A diferencia de un clasificador de muestra individual cuyo umbral en cero queda fijado por la pérdida logarítmica, un objetivo de ordenación por pares depende únicamente de las diferencias $D(x) - D(x')$ (:numref:`fig_gan_pairing`). Sumar cualquier constante $b$ a $D$ deja inalterado el objetivo: $\Phi(D + b) = \Phi(D)$. Por consiguiente, el signo de una puntuación individual $D(x')$ es arbitrario; en su lugar, la métrica natural de exactitud es la exactitud de ordenación por pares $P(D(x) > D(x'))$.

<!--en:e53f715e-->
![Umbralización de muestras individuales (izquierda) frente a puntuación por diferencias de pares (derecha). Desplazar todas las puntuaciones del crítico en una constante $b$ altera la clasificación de muestras individuales respecto a cero, pero deja invariantes las diferencias entre pares $D(x) - D(x')$.](../img/mdl-gan-pairing.svg)

<!--en:2231494b-->
En el objetivo de pérdida logarítmica sobre muestras individuales, la maximización de $V(D)$ se desacoplaba punto a punto para cada $x$. En la :eqref:`eq_gan_rp`, todos los puntos quedan acoplados mediante las diferencias $D(x) - D(x')$, pero la concavidad sigue proporcionando un óptimo en forma cerrada.

<!--en:2014a401-->
**Proposición.** *$\Phi(D)$ es cóncava en $D$ y, cuando $p$ y $q$ comparten el mismo soporte, alcanza su máximo en $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, de manera única salvo una constante aditiva.*

<!--en:e7405a75-->
**Demostración.** Como $D \mapsto D(x) - D(x')$ es lineal y $\log \sigma$ es estrictamente cóncava, $\Phi(D)$ es cóncava en $D$ y estrictamente cóncava en las diferencias de puntuaciones. Al calcular la derivada funcional de $\Phi(D)$ respecto a $D(t)$ (donde $t$ aparece como muestra real $x$ y como muestra generada $x'$) y aplicar $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$ se obtiene:

<!--en:4714b0f3-->
Al evaluar en $D = \lambda = \log \rho$ (donde $\rho = p/q$) resulta $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$. Como $q\rho = p$, ambos términos de la :eqref:`eq_gan_rp_stationarity` son iguales a $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\,dx$, de modo que $\frac{\delta \Phi}{\delta D(t)} = 0$ en todo punto. Por la concavidad estricta de $\log \sigma$ en las diferencias de puntuaciones, $D^\star = \lambda + c$ es el único maximizador salvo un desplazamiento constante $c$. $\blacksquare$

<!--en:2239329d-->
## La divergencia de emparejamiento

<!--en:4c5af20e-->
### Un ejemplo de dos estados

<!--en:0f51970b-->
Para ver cómo se relaciona el valor óptimo de $\Phi(D)$ con la divergencia de Jensen-Shannon, consideremos un espacio de dos estados $\{0, 1\}$ con $p = (0.8, 0.2)$ y $q = (0.2, 0.8)$. Un par ordenado $(a_1, a_2)$ extraído con la muestra real en primer lugar sigue la distribución producto $P(a_1, a_2) = p(a_1)q(a_2)$, mientras que un par con la muestra real en segundo lugar sigue $Q(a_1, a_2) = q(a_1)p(a_2)$:

<!--en:6a711827-->
| par $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |

<!--en:88b04e94-->
| $P = p \otimes q$ (real primero) | 0.16 | 0.16 | 0.64 | 0.04 |

<!--en:5a42dbbb-->
| $Q = q \otimes p$ (real segundo) | 0.16 | 0.16 | 0.04 | 0.64 |

<!--en:bbbc711f-->
Los pares empatados $(0, 0)$ y $(1, 1)$ no aportan información sobre qué elemento es real, mientras que los pares mixtos $(0, 1)$ y $(1, 0)$ identifican el elemento real con probabilidad a posteriori $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$ (frente a $0.80$ al observar una sola muestra). En la diferencia de puntuaciones óptima $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$, la ganancia respecto a elegir al azar ($\Phi(0) = -\log 2$) es $\sup_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H_b(\tfrac{1}{17})\big) \approx 0.319$ nats, valor $1.66\times$ mayor que $\mathrm{JS}(p, q) = \log 2 - H_b(0.8) \approx 0.193$ nats y exactamente igual a $\mathrm{JS}(P, Q)$ entre las dos distribuciones de pares $P$ y $Q$:

<!--en:88eff532-->
### Elevación a medidas producto

<!--en:aeadd9cd-->
Podemos demostrar esta equivalencia en general si consideramos el par ordenado $(a_1, a_2) \in \mathcal{X} \times \mathcal{X}$ como una sola observación extraída bien de $P = p \otimes q$ (real primero), bien de $Q = q \otimes p$ (real segundo), y analizamos el objetivo estándar de pérdida logarítmica de la :numref:`sec_basic_gan` sobre $\mathcal{X} \times \mathcal{X}$ con un crítico de pares $\mathcal{D}(a_1, a_2)$:

<!--en:76b6ed17-->
**Lema (Elevación al espacio producto).** *Sean $P = p \otimes q$ y $Q = q \otimes p$. Entonces:*

<!--en:a0795b87-->
1. *El logaritmo de la razón de densidades en el espacio producto se separa aditivamente: $\log \frac{dP}{dQ}(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$.*

<!--en:e04eeeb6-->
2. *Todo crítico de diferencias antisimétrico $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ satisface $V_{P,Q}(\mathcal{D}) = 2\,\Phi(D)$.*

<!--en:35739379-->
3. *Restringir $\mathcal{D}$ a críticos de diferencias $D(a_1) - D(a_2)$ no reduce el supremo: $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = \sup_{D} V_{P,Q}\big(D(a_1) - D(a_2)\big)$.*

<!--en:5f8c4f23-->
**Demostración.** (1) se deduce de inmediato de $\frac{dP}{dQ}(a_1, a_2) = \frac{p(a_1)q(a_2)}{q(a_1)p(a_2)} = \frac{\rho(a_1)}{\rho(a_2)}$. Para (2), bajo $Q$ tenemos $(a_1, a_2) \sim q \otimes p$ y $-\mathcal{D}(a_1, a_2) = D(a_2) - D(a_1)$, por lo que ambas esperanzas en $V_{P,Q}(\mathcal{D})$ son iguales a $\Phi(D)$. Para (3), el maximizador sin restricciones de $V_{P,Q}(\mathcal{D})$ es $\mathcal{D}^\star(a_1, a_2) = \log \frac{dP}{dQ}(a_1, a_2)$, que por (1) ya tiene la forma de diferencia $\lambda(a_1) - \lambda(a_2)$. $\blacksquare$

<!--en:97417d08-->
(Observemos que la propiedad 3 depende específicamente del enlace logarítmico del pago logístico; para otros pagos, como mínimos cuadrados, el crítico de pares óptimo es una función no lineal de $\lambda(a_1) - \lambda(a_2)$ que no es separable aditivamente; véase el ejercicio :exref:`ex_relativistic-separability-choice-loss-replace`.)

<!--en:37effc34-->
**Teorema.** *La divergencia de emparejamiento calibrada $d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2$ satisface*

<!--en:e32df4d0-->
**Demostración.** Al combinar las partes 2 y 3 del lema de elevación con la identidad minimax de Jensen-Shannon $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$ (:numref:`sec_basic_gan`) se obtiene $2\sup_D \Phi(D) = \sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$, con lo que queda demostrada la primera igualdad. A continuación, al aplicar la identidad de diferencia de entropías $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$ (:numref:`sec_basic_gan`) y usar $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$ resulta la segunda igualdad. $\blacksquare$

<!--en:c0e3aa8c-->
Al sustituir $D^\star = \lambda$ directamente en la :eqref:`eq_gan_rp` también se obtiene la forma explícita como esperanza:

<!--en:2d7c6be6-->
y la identidad de información mutua $\mathrm{JS}(P, Q) = I((a_1, a_2); y)$ (:numref:`sec_basic_gan`) en el espacio de pares muestra que, para un par ordenado al azar $(a_1, a_2)$ con etiqueta de orden $y \in \{0, 1\}$,

<!--en:efe739f7-->
### Cotas de información

<!--en:85a970cb-->
A partir de la :eqref:`eq_gan_rp_mi`, podemos relacionar $d_{\mathrm{Rp}}(p, q)$ directamente con $\mathrm{JS}(p, q)$. Cada elemento marginal $a_k$ del par ordenado al azar tiene distribución $m = (p+q)/2$ y aporta $I(a_k; y) = \mathrm{JS}(p, q)$ nats sobre la etiqueta de orden $y$, mientras que $a_1$ y $a_2$ son condicionalmente independientes dado $y$ ($H(a_2 \mid a_1, y) = H(a_2 \mid y)$). Por la regla de la cadena de la información mutua:

<!--en:df9aaac2-->
Como $I(a_2; y \mid a_1) \geq 0$, $I(a_1; a_2) \geq 0$ y $d_{\mathrm{Rp}}(p, q) \leq \log 2$, obtenemos las cotas bilaterales ajustadas:

<!--en:10136a66-->
Cerca del equilibrio ($q \to p$), $I(a_1; a_2)$ es de cuarto orden en $p - q$, mientras que $\mathrm{JS}(p, q)$ es de segundo orden, por lo que $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$ (ejercicio :exref:`ex_relativistic-gap-twice-js`). Cuando $p$ y $q$ tienen soportes disjuntos, tanto $\mathrm{JS}(p, q)$ como $d_{\mathrm{Rp}}(p, q)$ se saturan en $\log 2$.

<!--en:320e9bf1-->
## Ordenación y cobertura de modos

<!--en:2426c181-->
### El peso de ordenación relativista

<!--en:6917859b-->
Al derivar $\Phi(D)$ respecto a los parámetros $\theta$ del generador a través de $x' = G(z)$, obtenemos:

<!--en:bbf42228-->
En la formulación saturante de suma cero (donde se minimiza $\Phi$), cada muestra generada se desplaza en la dirección de $\nabla_\theta D(G(z))$ con peso $w_{\textrm{Rp}}(x')$, es decir, la probabilidad suavizada de que $x'$ supere en puntuación a una muestra real $x \sim p$ extraída al azar. En la formulación no saturante (`rpgan_loss_G`, que minimiza $-\mathbb{E}[\log \sigma(D(x') - D(x))]$), el peso pasa a ser $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x) - D(x'))]$. A diferencia de los pesos de una sola muestra $\sigma(\pm D(x'))$, que comparan $D(x')$ únicamente con cero, el peso relativista compara $D(x')$ con la distribución de las puntuaciones reales $D(x)$ y es invariante ante desplazamientos constantes de $D$.

<!--en:64e667b5-->
### Paisajes de emparejamiento fijo frente a todos los pares

<!--en:af38e704-->
¿Elimina la ordenación por pares los mínimos locales con omisión de modos? :citet:`Sun.Fang.Schwing.2020` analizaron el entorno discreto con $n$ puntos reales distintos $x_1, \ldots, x_n$ y $n$ puntos generados $x'_1, \ldots, x'_n$ que pueden moverse libremente, evaluados en el crítico exacto de mejor respuesta $D$:

<!--en:c88714c2-->
Aquí $\mathcal{E}_{\mathrm{GAN}}$ es el objetivo clásico de una sola muestra, $\mathcal{E}_{\mathrm{diag}}$ es el objetivo de *emparejamiento fijo* (donde el punto real $x_i$ está emparejado permanentemente con el punto generado $x'_i$) y $\mathcal{E}_{\mathrm{all}}$ promedia sobre los $n^2$ pares real-generado. Una configuración en la que todos los puntos $x'_i$ caen sobre puntos reales pero al menos dos coinciden (de modo que algún punto real queda sin cubrir) se denomina *colisión*. :citet:`Sun.Fang.Schwing.2020` demostraron que toda colisión (hay $n^n - n!$ en total) es un mínimo local estricto de $\mathcal{E}_{\mathrm{GAN}}$, mientras que $\mathcal{E}_{\mathrm{diag}}$ dispone de un camino de escape no creciente desde cualquier colisión hasta el mínimo global $-\log 2$.

<!--en:cf90bd07-->
Podemos comprobarlo directamente para $n = 2$ y $n = 3$. Con las distribuciones empíricas $\hat p$ y $\hat q$, tenemos $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$ y $\mathcal{E}_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$, mientras que $\mathcal{E}_{\mathrm{diag}}$ es igual a $-\log 2$ multiplicado por la fracción de aristas dirigidas $i \to \text{gen}[i]$ que forman parte de un ciclo (ejercicio :exref:`ex_relativistic-random-repairing`).

<!--en:a052f601-->
Desplazar $x'_2$ de $0$ a $0.1$ aumenta la pérdida clásica y la de todos los pares (lo que confirma que la colisión `[0, 0]` es un mínimo local estricto para ambas), mientras que deja inalterada la pérdida de emparejamiento fijo en $-\frac{1}{2}\log 2$. Para comprobar sistemáticamente las $n^n$ configuraciones, `count_bad_minima(n)` evalúa cada asignación frente a las perturbaciones locales generadas por `small_moves(gen)`:

<!--en:351b1bc5-->
Al ejecutar `count_bad_minima` para $n \in \{2, 3\}$, comparamos el número de mínimos locales estrictos subóptimos bajo cada objetivo con el recuento teórico de colisiones $n^n - n!$:

<!--en:108672dd-->
Lo fundamental es que esta enumeración muestra que, mientras la pérdida de acoplamiento fijo $\mathcal{E}_{\mathrm{diag}}$ no tiene ningún mínimo de colisión, la pérdida de todos los pares $\mathcal{E}_{\mathrm{all}}$ presenta los $n^n - n!$ mínimos de colisión, exactamente igual que $\mathcal{E}_{\mathrm{GAN}}$. Dado que el entrenamiento estándar por minilotes vuelve a muestrear minilotes reales y generados independientes en cada paso, su objetivo esperado sobre emparejamientos aleatorios es $\mathcal{E}_{\mathrm{all}}$, no $\mathcal{E}_{\mathrm{diag}}$ (ejercicio :exref:`ex_relativistic-random-repairing`). Por tanto, el teorema sobre el paisaje de :citet:`Sun.Fang.Schwing.2020` solo se aplica a un acoplamiento fijo uno a uno, y cualquier ventaja en cobertura de modos de RpGAN con minilotes debe comprobarse empíricamente (véase la :numref:`sec_gan_convergence`).

<!--en:b7bf1cc2-->
### Emparejamiento saturante frente a no saturante en el entrenamiento

<!--en:24b2d63c-->
Tanto la pérdida saturante del generador ($\Phi$) como la pérdida no saturante (`rpgan_loss_G`) comparten el mínimo global $q = p$. Cuando $p$ y $q$ ya se solapan, como en el benchmark de la mezcla gaussiana de 3 modos de la :numref:`subsec_gan_objectives_testbed`, ambas variantes convergen con un error de unas pocas milésimas de nat:

<!--en:2288bd7b-->
Ambas variantes se ajustan hasta unas pocas milésimas de nat o menos. Las ejecuciones no saturantes cruzan 0.01 nats entre los pasos 2200 y 2600, al igual que la pérdida logística de la :numref:`sec_gan_objectives`, por lo que el emparejamiento no pierde calidad de ajuste. Las saturantes, cuyo peso no es pequeño cerca de los datos, cruzan antes: en el paso 1800 en todas las ejecuciones.

<!--en:2b05de8b-->
Sin embargo, cuando el generador parte lejos de los datos ($\theta_0 = 6$ en `d2l.train_shift`, de la :numref:`subsec_gan_objectives_separated_start`), todas las muestras generadas quedan muy por debajo de todas las muestras reales en puntuación ($D(x') \ll D(x)$), lo que lleva a cero el peso de ordenación saturante $w_{\textrm{Rp}}(x')$:

<!--en:b9dc8c9e-->
Desde $\theta_0 = 6$, el generador con emparejamiento saturante tiene una mediana del gradiente inferior a $5 \times 10^{-4}$ y queda atascado en $\theta \approx 6.00$ tras 1500 pasos, mientras que el generador con emparejamiento no saturante (`rpgan_loss_G`) recibe gradientes de $\sim 3$ y alcanza $|\theta| < 0.5$ en torno al paso 330 con todas las semillas. Por ello, usaremos la pérdida de emparejamiento no saturante en el resto del capítulo.

<!--en:30ac03ff-->
## Resumen

<!--en:637dea50-->
El objetivo de emparejamiento relativista (RpGAN) maximiza la log-verosimilitud de Bradley-Terry $\Phi(D) = \mathbb{E}_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$ de ordenar una muestra real por encima de una generada, y recupera el logaritmo de la razón de densidades $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ salvo una constante aditiva. Elevar $(a_1, a_2)$ al espacio producto $\mathcal{X} \times \mathcal{X}$ muestra que el valor óptimo calibrado $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ es igual a $\mathrm{JS}(p \otimes q, q \otimes p) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$, que satisface $\mathrm{JS}(p, q) \leq d_{\mathrm{Rp}}(p, q) \leq \min(2\,\mathrm{JS}(p, q), \log 2)$. Aunque un acoplamiento permanente uno a uno $\mathcal{E}_{\mathrm{diag}}$ elimina los mínimos de colisión con omisión de modos en el caso discreto con el crítico de mejor respuesta, el remuestreo independiente por minilotes promedia de nuevo hacia el objetivo de todos los pares $\mathcal{E}_{\mathrm{all}}$ y conserva esos mínimos. Por último, cuando las muestras generadas están lejos de los datos, el peso de ordenación saturante $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ se anula, mientras que el peso no saturante $1 - w_{\textrm{Rp}}(x')$ permanece cerca de $1$ y preserva el gradiente del generador.

<!--en:2294243a-->
## Ejercicios

<!--en:d378be3e-->
1. [code] **Pesos de ordenación saturantes y no saturantes.** Considere un espacio discreto de 5 estados con distribución de datos $p = (0.35, 0.25, 0.20, 0.12, 0.08)$ y distribución del generador $q = (0.02, 0.05, 0.13, 0.30, 0.50)$.
    1. Con `js` de la celda de dos estados, calcule $\mathrm{JS}(p, q)$ y $d_{\mathrm{Rp}}(p, q)$, y compruebe que $\mathrm{JS}(P, Q)$ sobre los 25 estados de pares coincide con $\sup_D \Phi(D) + \log 2$ en $D = \lambda$ ($\approx 0.234$ y $0.377$).
    1. Evalúe el peso saturante $w_{\mathrm{Rp}}$ (de la :eqref:`eq_gan_rp_weights`) y el peso no saturante $1 - w_{\mathrm{Rp}}$ en cada estado con $D = \lambda$, y compare sus esperanzas bajo $q$.
    1. En $D = \lambda$, demuestre que $\mathbb{E}_{x' \sim q}[w_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\, da_1\, da_2 \leq \tfrac12$, con igualdad si y solo si $q = p$, y que esta cantidad tiende a cero cuando los soportes de $p$ y $q$ se separan.
    1. Ejecute `d2l.train_shift` con el crítico de emparejamiento y ambas pérdidas del generador desde los desplazamientos iniciales `theta0` $\in \{1, 2, 3, 4\}$ (tres semillas en cada caso) para encontrar la separación a partir de la cual se estanca el generador saturante.
   :exlabel:`ex_relativistic-zero-sum-weights`

<!--en:d3b008b1-->
1. **Brecha entre $d_{\mathrm{Rp}}$ y $2\,\mathrm{JS}(p, q)$.** ● Considere el par ordenado al azar $(a_1, a_2)$ y su etiqueta de orden $y$ de la :eqref:`eq_gan_rp_mi`.
    1. Demuestre que $a_1$ y $a_2$ son condicionalmente independientes dado $y$ y que $I(a_k; y) = \mathrm{JS}(p, q)$ para $k \in \{1, 2\}$.
    1. Cuando $p$ y $q$ tienen soportes disjuntos, calcule $I(a_1; a_2)$ directamente a partir de la mezcla de pares $\tfrac12(P + Q)$ y compruebe que $I(a_1; a_2) = \mathrm{JS}(p, q) = \log 2$.
    1. Para una perturbación local $q = p\,(1 + \epsilon v)$ con $\mathbb{E}_p[v] = 0$, demuestre que $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$ mientras que $I(a_1; a_2) = \Theta(\epsilon^4)$, de modo que $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$ cuando $\epsilon \to 0$.
    1. Compruebe numéricamente $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ en la distribución de 5 estados del ejercicio :exref:`ex_relativistic-zero-sum-weights`.
   :exlabel:`ex_relativistic-gap-twice-js`

<!--en:90c57ade-->
1. **Dos gaussianas.** Sean $p = \mathcal{N}(0, I_d)$ y $q = \mathcal{N}(\mu, I_d)$ en $\mathbb{R}^d$.
    1. Demuestre que $\lambda(x)$ es afín en $x$ y que $u = \lambda(x') - \lambda(x)$ en la :eqref:`eq_gan_rp_explicit` es gaussiana; halle su media y su varianza.
    1. Exprese $\mathrm{JS}(p, q)$ en la misma forma y encuentre la constante de escala $c$ tal que $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I_d)\big) = d_{\mathrm{Rp}}(p, q)$ para todo $\mu$.
    1. Evalúe $d_{\mathrm{Rp}}(p, q)$ y $\mathrm{JS}(p, q)$ mediante cuadratura 1D para $\|\mu\| \in \{0.1, 1, 2, 4\}$ y compare su cociente con los límites local y de gran separación.
   :exlabel:`ex_relativistic-two-gaussians`

<!--en:56c1a17f-->
1. **Separabilidad del crítico de pares.** ● Sustituya $\log \sigma$ en la :eqref:`eq_gan_rp` por una función de pago cóncava general $\ell$, lo que da $\Phi_\ell(D) = \mathbb{E}_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$.
    1. Para el pago de mínimos cuadrados $\ell(t) = -(1 - t)^2$, demuestre que el crítico de pares óptimo sin restricciones en $\mathcal{X} \times \mathcal{X}$ es $2\eta - 1 = \tanh\big(\tfrac{\lambda(a_1) - \lambda(a_2)}{2}\big)$ con $\eta = P/(P + Q)$, que no es separable aditivamente en la forma $D(a_1) - D(a_2)$.
    1. En el ejemplo de 5 estados del ejercicio :exref:`ex_relativistic-zero-sum-weights`, calcule la brecha entre el óptimo sin restricciones sobre pares y $\sup_{D \in \mathbb{R}^5} 2\,\Phi_\ell(D)$.
    1. Con el pago logístico y una distribución a priori de orden desequilibrada $\alpha \neq \tfrac12$, deduzca el crítico de pares óptimo de Bayes y demuestre cómo debe ampliarse la clase de diferencias $D(a_1) - D(a_2)$ para alcanzarlo.
   :exlabel:`ex_relativistic-separability-choice-loss-replace`

<!--en:bc16e062-->
1. [code] **Acoplamiento fijo frente a reemparejamiento aleatorio.** ●●
    1. Demuestre la regla de ciclos empleada en `losses` para $\mathcal{E}_{\mathrm{diag}}$: en cualquier arista dirigida acíclica, el crítico puede hacer que $D(x_i) - D(x'_i) \to +\infty$ para que su pérdida se anule, mientras que a lo largo de un ciclo de longitud $k$ las diferencias suman cero y la concavidad de $\log \sigma$ da un máximo de $-k\log 2$ cuando las puntuaciones son iguales.
    1. Extienda `count_bad_minima` a $n = 4$ (256 configuraciones) y compruebe los recuentos para $\mathcal{E}_{\mathrm{GAN}}$, $\mathcal{E}_{\mathrm{all}}$ y $\mathcal{E}_{\mathrm{diag}}$.
    1. Defina el objetivo de mejor respuesta promediado sobre permutaciones $\frac{1}{n!} \sum_\pi \sup_D \frac{1}{n} \sum_i \log \sigma(D(x_i) - D(x'_{\pi(i)}))$ y cuente sus mínimos locales estrictos subóptimos para $n = 3$. Compare este régimen con un crítico que se adapta lentamente a lo largo de muchos minilotes con emparejamiento aleatorio (que se enfrenta a $\mathcal{E}_{\mathrm{all}}$).
   :exlabel:`ex_relativistic-random-repairing`

<!--en:adb62eb1-->
[Discusiones](https://d2l.discourse.group/t/36810)

<!--en:6b6051e4-->
Objetivos relativistas y ordenación por pares<br>**Crítico de emparejamiento de Bradley-Terry · invariancia ante desplazamientos · divergencia JS de medidas producto · cotas de información · paisajes de emparejamiento fijo frente a aleatorio**

<!--en:fa64a2ec-->
::: {.slide title="De umbrales absolutos a ordenación por pares"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:1e28327e-->
Un discriminador de muestra individual puntúa cada observación $x$ frente a un umbral fijo en cero ($D(x) \gtrless 0$), mientras que los modelos de preferencia por pares, como los modelos de recompensa de Bradley-Terry en RLHF, predicen cuál de dos candidatos es mejor a partir de su diferencia de puntuaciones:

<!--en:5088f224-->
- **Fragilidad del umbral ante desplazamientos de puntuación:** Sumar una constante $b$ a todas las puntuaciones del crítico invierte las decisiones por umbral de muestra individual respecto a $0$, aunque el orden relativo entre muestras reales y generadas no haya cambiado.

<!--en:a1121de6-->
- **Emparejamiento relativista (RpGAN; Jolicoeur-Martineau, 2019):** Empareja una muestra real $x \sim p$ con una muestra generada $x' \sim q$ y predice qué elemento es real a partir de su diferencia $D(x) - D(x')$.

<!--en:0bfa90d6-->
- **Tres preguntas clave:** (1) ¿Sigue estimando el crítico de ordenación óptimo $\lambda(x) = \log(p(x)/q(x))$? (2) ¿Qué divergencia mide? (3) ¿Cuándo evita el colapso de modos la ordenación por pares?

<!--en:5720a4f4-->
::: {.slide title="El objetivo de emparejamiento de Bradley-Terry (RpGAN)"}

<!--en:4704b0ac-->
[Formulación e implementación]{.kicker}

<!--en:c1ec06c7-->
Dado un par independiente $(x, x')$ con $x \sim p$ y $x' \sim q$, el objetivo de emparejamiento relativista modela la probabilidad de que $x$ supere en puntuación a $x'$ mediante la **verosimilitud de Bradley-Terry** $\sigma(D(x) - D(x'))$:

<!--en:e37eeb14-->
- El crítico maximiza $\Phi(D)$ (minimiza $-\Phi(D) = \mathbb{E}[\operatorname{softplus}(D(x') - D(x))]$ sobre pares alineados del minilote $(x_i, x'_i)$), mientras que la pérdida práctica no saturante del generador `rpgan_loss_G` intercambia los argumentos:

<!--en:fd363a8e-->
::: {.slide title="Invariancia ante desplazamientos y el crítico de emparejamiento óptimo"}

<!--en:8fc0c5eb-->
[Teorema de optimalidad]{.kicker}

<!--en:e8eaf26e-->
- **Invariancia ante desplazamientos:** Para cualquier constante $b \in \mathbb{R}$, $\Phi(D + b) = \Phi(D)$. El signo de una puntuación individual $D(x')$ es arbitrario; supervisar la **exactitud de ordenación por pares** $P(D(x) > D(x'))$.

<!--en:c123e5dc-->
- **Crítico de ordenación óptimo único:** Como $\log \sigma$ es estrictamente cóncava, igualar a cero la derivada funcional $\delta \Phi / \delta D(t)$ identifica $D^\star(x) = \lambda(x) + c$ de manera única salvo un desplazamiento aditivo $c$.

<!--en:384990e3-->
::: {.slide title="Ejemplo desarrollado: ordenación por pares en dos estados"}

<!--en:b1fd6283-->
[Cálculo concreto]{.kicker}

<!--en:b6177ede-->
Considerar un espacio de dos estados $\{0, 1\}$ con $p = (0.8, 0.2)$ y $q = (0.2, 0.8)$. Comparar la distribución producto $P = p \otimes q$ (muestra real primero) frente a $Q = q \otimes p$ (muestra real segundo):

<!--en:5a7ad8de-->
| Par ordenado $(a_1, a_2)$ | $(0, 0)$ (empatado) | $(1, 1)$ (empatado) | $(0, 1)$ (mixto) | $(1, 0)$ (mixto) |

<!--en:8ddcabeb-->
| **$P = p \otimes q$ (real primero)** | $0.16$ | $0.16$ | **$0.64$** | $0.04$ |

<!--en:84b72ec3-->
| **$Q = q \otimes p$ (real segundo)** | $0.16$ | $0.16$ | $0.04$ | **$0.64$** |

<!--en:eb156980-->
- Los pares empatados $(0, 0)$ y $(1, 1)$ no aportan información sobre el orden, mientras que el par mixto $(0, 1)$ identifica el elemento real con probabilidad a posteriori $\frac{0.64}{0.64 + 0.04} = \frac{16}{17} \approx 94.1\%$ (frente a $80\%$ a partir de una sola muestra).

<!--en:2a3ddb1d-->
- En $D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$, la ganancia $\sup_D \Phi(D) + \log 2 \approx 0.319$ nats es igual a $\mathrm{JS}(P, Q)$ ($1.66\times$ mayor que $\mathrm{JS}(p, q) \approx 0.193$ nats):

<!--en:22143f9d-->
::: {.slide title="Elevación al espacio producto: por qué bastan las diferencias"}

<!--en:38fb7b94-->
[El lema de elevación]{.kicker}

<!--en:07bca067-->
- **Juego de pérdida logarítmica en el espacio producto:** Considerar un par ordenado $(a_1, a_2)$ como una sola realización aleatoria de $P = p \otimes q$ (real primero) frente a $Q = q \otimes p$ (real segundo).

<!--en:dfad0bd0-->
- **Brecha de restricción nula:** Como el maximizador de pares sin restricciones $\mathcal{D}^\star(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$ ya tiene forma de diferencia, restringir los críticos a $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ alcanza el supremo exacto $V_{P,Q} = 2\,\Phi(D)$.

<!--en:b6f033e4-->
::: {.slide title="Teorema: la divergencia de emparejamiento calibrada"}

<!--en:fab0cf90-->
[Jensen-Shannon en el espacio producto]{.kicker}

<!--en:1096a682-->
- **Formas de entropía y de esperanza explícita:** Equivale a $H(\frac{1}{2}(p \otimes q + q \otimes p)) - H(p) - H(q) = \log 2 - \mathbb{E}_{p,q}[\log(1 + \frac{q(x)p(x')}{p(x)q(x')})]$.

<!--en:d60f9f9b-->
- **Interpretación como información mutua:** Para un par ordenado al azar $(a_1, a_2)$ con etiqueta de orden $y \in \{0, 1\}$, $d_{\mathrm{Rp}}(p, q) = I((a_1, a_2); y)$ es la información que aporta el par sobre qué elemento es real.

<!--en:ac634560-->
::: {.slide title="Cotas de información: comparación entre d_Rp y JS"}

<!--en:63971820-->
[Regla de la cadena de la información mutua]{.kicker}

<!--en:b25b22fe-->
- **Cerca del equilibrio ($q \to p$):** La redundancia $I(a_1; a_2) = \Theta(\|p - q\|^4)$ se anula más rápido que $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$, por lo que $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$.

<!--en:80302fd1-->
- **Cota bilateral general:** $\mathrm{JS}(p, q) \le d_{\mathrm{Rp}}(p, q) \le \min(2\,\mathrm{JS}(p, q), \log 2)$, que sigue saturándose en $\log 2$ en soportes disjuntos.

<!--en:7f9bbdc9-->
::: {.slide title="El peso de ordenación relativista en las actualizaciones del generador"}

<!--en:53d1dafc-->
[Ponderación del gradiente por muestra]{.kicker}

<!--en:b00f11f1-->
- **Peso de ordenación saturante frente a no saturante:** $w_{\textrm{Rp}}(x')$ es la probabilidad esperada de victoria de $x'$ frente a datos reales $x \sim p$; `rpgan_loss_G` utiliza $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x) - D(x'))] \approx 1$ cuando $D(x') \ll D(x)$.

<!--en:39568240-->
- **Comparación invariante ante desplazamientos:** Compara $D(x')$ con la distribución actual de puntuaciones reales $D(x)$ en lugar de un umbral fijo en cero.

<!--en:facbc8de-->
::: {.slide title="Paisajes discretos de cobertura de modos: tres objetivos"}

<!--en:987570b1-->
[Análisis de Sun, Fang y Schwing]{.kicker}

<!--en:ef6f19f6-->
- **Tres regímenes de acoplamiento:** $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat{p}, \hat{q}) - \log 2$ (muestra individual), $\mathcal{E}_{\mathrm{diag}}$ (acoplamiento permanente 1 a 1 $x_i \leftrightarrow x'_i$) y $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ (todos los $n^2$ pares).

<!--en:17c54863-->
- **Colisiones ($n^n - n!$ configuraciones):** Cada $x'_i$ se sitúa sobre un punto real $\{x_1, \ldots, x_n\}$, pero al menos dos coinciden y dejan un modo real sin cubrir.

<!--en:a8a71a1b-->
::: {.slide title="Salida de una colisión: emparejamiento fijo frente a todos los pares"}

<!--en:19d5f5e9-->
[Regla de ciclos en grafos dirigidos]{.kicker}

<!--en:08e935b0-->
Con emparejamiento fijo $\mathcal{E}_{\mathrm{diag}}$, trazar una flecha dirigida desde cada índice real $i$ hasta la posición de su punto generado emparejado $x'_i$. En cualquier ciclo dirigido, las diferencias de puntuación $\sum (D(x_i) - D(x'_i)) = 0$ se cancelan, por lo que la concavidad de $\log\sigma$ fuerza puntuaciones iguales ($-\log 2$ por arista del ciclo); en flechas acíclicas, $D(x_i) - D(x'_i) \to +\infty$ alcanza $0$:

<!--en:7f3ea63d-->
- Cuando ambos puntos generados colisionan en $x_1$ (`[0, 0]`) y $x'_2$ se aleja hacia $x_2$ (`[0, 0.1]`), tanto $\mathcal{E}_{\mathrm{GAN}}$ como $\mathcal{E}_{\mathrm{all}}$ **aumentan** estrictamente (de $-0.477$ y $-0.347$ a $-0.347$ y $-0.173$), lo que atrapa a $x'_2$ en la colisión.

<!--en:d7661e01-->
- Con emparejamiento fijo $\mathcal{E}_{\mathrm{diag}}$, el autobucle $1 \to 1$ permanece empatado en $-\log 2$ mientras la arista acíclica $2 \to x'_2$ sigue en $0$, de modo que la pérdida permanece **completamente plana** en $-0.5\log 2 \approx -0.347$ en todo el trayecto hasta $x_2$.

<!--en:c7e13e66-->
::: {.slide title="Enumeración de mínimos subóptimos de colisión"}

<!--en:ea5dd031-->
[Acoplamiento fijo frente a reemparejamiento por minilotes]{.kicker}

<!--en:a97188e2-->
Recuento, sobre todas las asignaciones en $\{0, \ldots, n-1\}^n$ ($n = 2, 3$), de las colisiones que son mínimos locales estrictos:

<!--en:d13cacf2-->
::: {.slide title="Por qué el entrenamiento por minilotes sufre colisiones de todos los pares"}

<!--en:e623fc07-->
[Escollo práctico]{.kicker}

<!--en:8a452706-->
- **Lo que demostraron Sun et al. (2020):** El objetivo de acoplamiento fijo uno a uno $\mathcal{E}_{\mathrm{diag}}$ tiene **$0$** mínimos locales subóptimos de colisión ($0$ frente a $n^n - n!$), porque cualquier punto en colisión $x'_i$ que no esté en un ciclo dirigido puede desplazarse hacia $x_i$ a lo largo de una meseta plana.

<!--en:1dc1d638-->
- **Qué ocurre con el reemparejamiento por minilotes:** Extraer nuevos minilotes independientes de $p$ y $q$ en cada paso promedia sobre emparejamientos aleatorios y evalúa la **esperanza sobre todos los pares** $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$ (que conserva los $n^n - n!$ mínimos de colisión).

<!--en:3bb4f5ae-->
- **Conclusión:** En §{sec_gan_convergence}, el experimento de $2 \times 2$ con 25 gaussianas confirma que las penalizaciones de gradiente $R_1 + R_2$, y no el emparejamiento por sí solo, impulsan la cobertura de modos.

<!--en:bb42fd8a-->
::: {.slide title="Emparejamiento saturante frente a no saturante cerca de los datos"}

<!--en:b06a0c81-->
[Benchmark de mezcla solapada]{.kicker}

<!--en:6a6444c0-->
Cuando $p$ y $q$ ya se solapan, como en el benchmark de la mezcla gaussiana 2D de 3 componentes ($\mathrm{JS}(p, q_0) = 0.529$ nats), tanto la pérdida saturante de emparejamiento del generador ($\min_G \Phi(D)$, peso $w_{\textrm{Rp}}$) como la pérdida no saturante (`rpgan_loss_G`, peso $1 - w_{\textrm{Rp}}$) convergen con un error de unas pocas milésimas de nat:

<!--en:63532489-->
- Cerca de la distribución de datos, las muestras generadas superan con frecuencia en puntuación a las reales ($w_{\textrm{Rp}}(x') \approx \frac{1}{2}$), por lo que ningún peso se satura y la variante saturante cruza de hecho $\mathrm{JS} < 0.01$ nats algo antes (paso $1{,}800$ frente a $2{,}200\text{--}2{,}600$).

<!--en:8b6caa9a-->
::: {.slide title="A seis unidades: el emparejamiento saturante se estanca"}

<!--en:a50ee01c-->
[Benchmark con inicio separado]{.kicker}

<!--en:5e65481b-->
Al inicializar lejos de los datos en $\theta_0 = 6.0$ en el problema de desplazamiento gaussiano 1D ($p = \mathcal{N}(0, 1)$, $q_\theta = \mathcal{N}(\theta, 1)$), todas las muestras generadas quedan muy por debajo de todas las reales en puntuación ($D(x') \ll D(x)$), lo que lleva $w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x') - D(x))] \to 0$:

<!--en:3e06eb82-->
**Por qué se usa siempre `rpgan_loss_G`:** En $\theta_0 = 6.0$, el generador con emparejamiento saturante recibe una mediana del gradiente inferior a $5 \times 10^{-4}$ y queda atascado en $\theta = 6.00$ tras $1{,}500$ pasos, mientras que el generador con emparejamiento no saturante ($1 - w_{\textrm{Rp}} \approx 1$) recibe un gradiente $\approx 3.1$ y alcanza $|\theta| < 0.5$ en torno al paso $330$.

<!--en:c26da8a5-->
::: {.slide title="Repaso de conceptos: críticos relativistas y emparejamientos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:b4df2e32-->
Comprobar la comprensión de los objetivos relativistas por pares:

<!--en:fcb90de7-->
1. **Comportamiento del cociente de divergencias $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q)$:** En el ejemplo de dos estados, $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) = 0.319 / 0.193 \approx 1.66$. ¿A qué valor tiende este cociente cuando $q \to p$, y a qué valor tiende cuando $p$ y $q$ tienen soportes disjuntos?

<!--en:64c370cc-->
2. **Camino de escape con emparejamiento fijo:** Para $n = 2$ con emparejamiento fijo $x_1 \leftrightarrow x'_1$ y $x_2 \leftrightarrow x'_2$, si ambos puntos generados colisionan en $x_1$ ($x'_1 = x'_2 = x_1$), ¿cuál es la pérdida emparejada de mejor respuesta $\mathcal{E}_{\mathrm{diag}}$ y cómo se comporta mientras $x'_2$ se desplaza de forma continua de $x_1$ a $x_2$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:b401ae0b-->
1. Por $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$: cuando $q \to p$, $I(a_1; a_2) = \Theta(\|p - q\|^4)$ $\ll$ $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$, por lo que el cociente tiende a **$2$**. En soportes disjuntos, tanto $d_{\mathrm{Rp}}$ como $\mathrm{JS}$ se saturan en $\log 2$, de modo que el cociente tiende a **$1$**.

<!--en:7e2c3354-->
2. En $x'_1 = x'_2 = x_1$, la arista $1 \to 1$ forma un ciclo de longitud 1 (que aporta $-\frac{1}{2}\log 2$) mientras la arista $2 \to 1$ es acíclica (aporta $0$), lo que da $\mathcal{E}_{\mathrm{diag}} = -\frac{1}{2}\log 2 \approx -0.347$. Mientras $x'_2$ recorre el espacio vacío hacia $x_2$, $\mathcal{E}_{\mathrm{diag}}$ permanece **completamente plana** en $-\frac{1}{2}\log 2$ y luego cae a $-\log 2$ en cuanto $x'_2$ llega a $x_2$ (al cerrar el segundo ciclo de longitud 1, $2 \to 2$).

<!--en:461ab958-->
::: {.slide title="Repaso de conceptos: críticos relativistas y emparejamientos (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:aa55925c-->
3. **Interpretación de puntuaciones individuales del crítico:** Tras entrenar un crítico RpGAN, se evalúa $D(x') = +3.5$ en una imagen generada. ¿Significa $D(x') > 0$ que, según el crítico, es más probable que $x'$ sea real que generada?

<!--en:23db34b8-->
**Respuesta:**

<!--en:f14baebd-->
3. **No.** Como $\Phi(D + b) = \Phi(D)$ es invariante ante desplazamientos, el nivel cero de $D$ es arbitrario. Solo tienen significado las diferencias por pares $D(x) - D(x')$ (o la exactitud de ordenación $P(D(x) > D(x'))$).

<!--en:d3cb3134-->
::: {.slide title="Resumen: objetivos de emparejamiento relativista"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:68e3f327-->
| Concepto / Propiedad | Expresión matemática | Relación con la GAN clásica de pérdida logarítmica | Implicación práctica |

<!--en:17f9a47a-->
| **Crítico de Bradley-Terry ($\Phi$)** | $\Phi(D) = \mathbb{E}_{x \sim p,\, x' \sim q}[\log\sigma(D(x) - D(x'))]$ | Sustituye el umbral $D(x) \gtrless 0$ por la ordenación de pares | Invariante ante desplazamientos constantes $D \mapsto D + b$ |

<!--en:de2935c3-->
| **Crítico de ordenación óptimo** | $D^\star(x) = \lambda(x) + c = \log \frac{p(x)}{q(x)} + c$ | Mismo logaritmo de la razón de densidades salvo desplazamiento $c$ | Supervisar la exactitud por pares $P(D(x) > D(x'))$, no los signos |

<!--en:1c4fdadb-->
| **Divergencia de emparejamiento calibrada** | $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ $= \mathrm{JS}(p \otimes q, q \otimes p)$ | $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ | $\mathrm{JS} \le d_{\mathrm{Rp}} \le \min(2\,\mathrm{JS}, \log 2)$; se satura en $\log 2$ |

<!--en:1f62d369-->
| **Peso de ordenación relativista** | $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ | Compara $D(x')$ con la distribución real $D(x)$ | Usar el peso no saturante $1 - w_{\textrm{Rp}}(x')$ (`rpgan_loss_G`) |

<!--en:d5857cf3-->
| **Paisaje fijo frente a todos los pares** | $\mathcal{E}_{\mathrm{diag}}$ ($x_i \leftrightarrow x'_i$ fijo) frente a $\mathcal{E}_{\mathrm{all}}$ ($n^2$ pares) | $\mathcal{E}_{\mathrm{diag}}$ tiene $0$ mínimos de colisión; $\mathcal{E}_{\mathrm{all}}$ tiene $n^n - n!$ | El reemparejamiento aleatorio por minilotes promedia a $\mathcal{E}_{\mathrm{all}}$ |
