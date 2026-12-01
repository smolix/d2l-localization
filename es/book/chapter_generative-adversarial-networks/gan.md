<!--en:4c69064d-->
# Redes generativas antagónicas

<!--en:46798c9f-->
:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` introdujeron las *redes generativas antagónicas* (en inglés, generative adversarial networks, GAN) al emparejar una red generadora con un clasificador binario, llamado *discriminador* o *crítico*, que aprende a distinguir los datos reales de las muestras generadas, de forma muy similar al clasificador de dominio empleado para la corrección del cambio de covariables en la :numref:`subsec_covariate-shift-correction`.

<!--en:7c902b45-->
Surgen de inmediato dos preguntas fundamentales:

<!--en:fcc1f072-->
1. Si un generador engaña al discriminador, ¿ha aprendido realmente a igualar la distribución de datos $p$?

<!--en:7f3a4c87-->
2. Cuando el discriminador puede separar con facilidad las muestras generadas de los datos reales, ¿sigue guiando su gradiente al generador hacia $p$?

<!--en:e455afc8-->
Como el discriminador óptimo para un generador fijo se obtiene en forma cerrada, podemos responder ambas preguntas analíticamente. A continuación verificamos este análisis en un problema gaussiano 2D donde las densidades exactas y las divergencias KL tienen forma cerrada y, por último, entrenamos un generador basado en un perceptrón multicapa con imágenes de Fashion-MNIST.

<!--en:6d75088a-->
## De la verosimilitud a la comparación de dos muestras

<!--en:de1afe1e-->
### Generadores implícitos

<!--en:b2409eaa-->
La estimación por máxima verosimilitud exige evaluar la log-densidad $\log p_\theta(x)$ del modelo en cada observación. En cambio, los generadores de este capítulo son *implícitos*: muestrean un vector latente $z \sim \mathcal{N}(0, I_{d_z})$ y lo pasan por una red determinista $x' = G(z)$. Cuando la dimensión latente $d_z$ es menor que la dimensión de los datos $d_x$, las muestras generadas se concentran en una variedad de baja dimensión y no admiten una densidad respecto a la medida de Lebesgue en $\mathbb{R}^{d_x}$. Incluso cuando $d_z = d_x$, calcular la densidad inducida mediante la fórmula del cambio de variables requiere que $G$ sea invertible y tenga un determinante jacobiano tratable.

<!--en:0b2e14b3-->
Además, una log-verosimilitud alta en prueba no garantiza muestras realistas :cite:`Theis.Oord.Bethge.2016`. Consideremos una mezcla de la distribución verdadera de datos con ruido uniforme o gaussiano:

<!--en:f4b7aae5-->
Como $\tilde p(x) \geq 0.01\, p_{\textrm{data}}(x)$ en todo punto, su log-verosimilitud esperada queda como máximo a $\log 100 \approx 4.6$ nats por debajo de la correspondiente a la distribución verdadera de datos, una diferencia despreciable en imágenes, cuyas log-verosimilitudes abarcan miles de nats. Sin embargo, el 99 % de las muestras extraídas de $\tilde p$ son puro ruido. Por tanto, evaluar un generador de muestras exige inspeccionar directamente las muestras que produce.

<!--en:26916f90-->
### Discriminación entre muestras reales y generadas

<!--en:3fda64e0-->
Una *prueba de dos muestras* (en inglés, two-sample test) comprueba si dos conjuntos de muestras provienen de la misma distribución, y una manera natural de implementarla consiste en entrenar un clasificador binario para separarlos. Una GAN utiliza este clasificador para proporcionar gradientes al generador. Sea $y \sim \textrm{Bernoulli}(\tfrac12)$ una etiqueta de origen equilibrada: si $y = 1$, extraemos $x \sim p$ de la distribución de datos; si $y = 0$, extraemos $x \sim q$ de la distribución del generador. La distribución marginal de $x$ es la mezcla equilibrada $m = (p + q)/2$.

<!--en:42b4cb5e-->
El *crítico* (o *discriminador*) es una función $D: \mathcal{X} \to \mathbb{R}$ que devuelve un *logit de realismo* (en inglés, realness logit), de modo que $\sigma(D(x)) = 1/(1 + e^{-D(x)})$ estima la probabilidad a posteriori $P(y = 1 \mid x)$. Siguiendo a :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`, el código utiliza `net_D` y `update_D` para la red discriminadora, mientras que el texto emplea también el término *crítico* para abarcar redes de puntuación no probabilísticas más adelante en el capítulo. (Observemos que el crítico de una GAN es distinto del crítico de la función de valor en el aprendizaje por refuerzo actor-crítico, en la :numref:`sec_actorcritic`).

<!--en:ccf16978-->
Como muestra la :numref:`fig_gan`, el entrenamiento alterna entre ambas redes: el discriminador se actualiza para separar los minilotes reales de los generados, y el generador se actualiza mediante gradientes retropropagados a través del discriminador para que sus muestras resulten más difíciles de clasificar como falsas.

<!--en:42fe6a92-->
![Entrenamiento adversarial. El generador $G$ transforma realizaciones latentes $z$ en muestras generadas, y el crítico $D$ asigna una puntuación tanto a las muestras generadas como a las reales. El crítico maximiza su puntuación en los datos reales y la minimiza en las muestras generadas, mientras que el generador utiliza los gradientes a través de $D$ para hacer indistinguibles ambas distribuciones.](../img/mdl-gan-architecture.svg)

<!--en:625509f0-->
## El objetivo de pérdida logarítmica

<!--en:67148fec-->
Entrenar el discriminador mediante entropía cruzada binaria (pérdida logarítmica) con muestras reales y generadas equilibradas da lugar a la función de valor minimax de :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`:

<!--en:2afd792c-->
El discriminador maximiza $V(D)$, mientras que el generador solo afecta al segundo término y busca minimizar $V(D)$, lo que plantea el problema minimax $\min_G \max_D V(D)$.

<!--en:dbfd9dad-->
### El crítico óptimo

<!--en:313ef184-->
Para una distribución del generador $q$ fija, maximizar la :eqref:`eq_gan_V` se desacopla punto a punto en $x$. En cada punto $x$, el integrando es $p(x) \log \sigma(D(x)) + q(x) \log \sigma(-D(x))$. Si escribimos $u = \sigma(D(x)) \in (0, 1)$, maximizar la función estrictamente cóncava $p \log u + q \log(1-u)$ mediante la condición de primer orden $p/u = q/(1-u)$ proporciona el único óptimo:

<!--en:528a3953-->
Así, el discriminador óptimo devuelve la probabilidad a posteriori de Bayes $P(y = 1 \mid x)$, y su logit $D^\star(x)$ coincide con el *logaritmo de la razón de densidades* $\lambda(x) = \log \rho(x)$, donde $\rho(x) = p(x)/q(x)$. Aunque $q(x)$ no tenga densidad en forma cerrada, la clasificación binaria estima $\log(p/q)$ directamente a partir de las muestras. Además, el objetivo de pérdida logarítmica fija de manera única la constante aditiva de $D^\star$: desplazar $D^\star$ en cualquier constante no nula $b$ reduce estrictamente $V$ (ejercicio :exref:`ex_gan-log-loss-game-identifies`), de modo que $D^\star(x) > 0$ precisamente donde $p(x) > q(x)$.

<!--en:92e3c159-->
Por ejemplo, para dos gaussianas de varianza unitaria $p = \mathcal{N}(0, 1)$ y $q = \mathcal{N}(\mu, 1)$, el logit óptimo es afín en $x$:

<!--en:607579a0-->
que cambia de signo en el punto medio $\mu/2$. Cuando $p$ y $q$ tienen matrices de covarianza distintas, $\lambda(x)$ es cuadrático en $x$ y requiere un discriminador no lineal.

<!--en:96d3c188-->
### Conexión con la divergencia de Jensen-Shannon

<!--en:26a94c3f-->
Al sustituir el discriminador óptimo $\sigma(D^\star) = p/(2m)$ y $\sigma(-D^\star) = q/(2m)$ en la :eqref:`eq_gan_V`, obtenemos lo que minimiza el generador frente a un discriminador óptimo:

<!--en:0513edb9-->
Con la definición de la divergencia de Jensen-Shannon, $\mathrm{JS}(p, q) = \tfrac12 D_{\textrm{KL}}(p \,\|\, m) + \tfrac12 D_{\textrm{KL}}(q \,\|\, m)$, obtenemos:

<!--en:071e6583-->
Como $\mathrm{JS}(p, q) \geq 0$ con igualdad si y solo si $q = p$, minimizar $\max_D V(D)$ recupera de forma única la distribución de datos $q = p$ en el mínimo global $-2\log 2$ (donde $D^\star(x) = 0$ en todo punto y el discriminador queda reducido a responder al azar).

<!--en:48d04427-->
Desarrollar $D_{\textrm{KL}}(p \,\|\, m)$ y $D_{\textrm{KL}}(q \,\|\, m)$ en función de las entropías diferenciales ofrece una interpretación desde la teoría de la información:

<!--en:6ddd18a6-->
Es decir, $\mathrm{JS}(p, q)$ es igual a la información mutua $I(x; y)$ entre una muestra $x \sim m$ y su etiqueta binaria de origen $y$. Como una etiqueta binaria aporta como máximo $\log 2$ nats de información, se cumple $0 \leq \mathrm{JS}(p, q) \leq \log 2$, y alcanza $\log 2$ siempre que $p$ y $q$ tengan soportes disjuntos.

<!--en:fde6e151-->
### Soportes disjuntos y desvanecimiento del gradiente

<!--en:ba7ee6ef-->
Como $\mathrm{JS}(p, q)$ se satura en $\log 2$, el objetivo minimax se vuelve constante siempre que los soportes de $p$ y $q$ no se solapen. Por ejemplo, si $p = \delta_0$ y $q_\theta = \delta_\theta$ son masas puntuales en $\mathbb{R}$, entonces $\mathrm{JS}(p, q_\theta) = \log 2$ para todo $\theta \neq 0$, lo que produce un gradiente nulo respecto a $\theta$ sin importar cuán cerca esté $\theta$ de $0$. Incluso cuando los soportes se solapan en sus colas, como ocurre con $p = \mathcal{N}(0, 1)$ y $q = \mathcal{N}(\mu, 1)$, $\mathrm{JS}(p, q)$ vale $0.11$, $0.34$ y $0.63$ nats en $\mu = 1, 2, 4$, y en $\mu = 8$ se encuentra a menos de $10^{-4}$ de $\log 2 \approx 0.6931$. La :numref:`fig_gan_js_saturation` muestra la curva completa: es plana mucho antes de que las dos gaussianas dejen de solaparse en un sentido formal.

<!--en:c7f727a2-->
![Divergencia de Jensen-Shannon entre $p = \mathcal{N}(0, 1)$ y $q = \mathcal{N}(\mu, 1)$ en función del desplazamiento $\mu$. La divergencia alcanza su techo $\log 2$ en unas pocas desviaciones estándar. A partir de ahí la curva es plana, y una curva plana no proporciona ningún gradiente al generador.](../img/mdl-gan-js-saturation.svg)

<!--en:5a39a98c-->
En altas dimensiones, los soportes disjuntos son la norma más que la excepción: tanto las imágenes naturales como las salidas de un generador $G: \mathbb{R}^{d_z} \to \mathbb{R}^{d_x}$ con $d_z \ll d_x$ se concentran en variedades de baja dimensión cuya intersección tiene, por lo general, medida cero :cite:`Arjovsky.Bottou.2017`. Cuando el discriminador las separa a la perfección, el valor minimax se satura.

<!--en:b9cd5f81-->
El remedio más directo consiste en hacer que los soportes se solapen. Supongamos que añadimos ruido gaussiano independiente de escala $s$ a cada muestra real y a cada muestra generada antes de que el discriminador la vea. El discriminador compara entonces dos densidades suavizadas, que son positivas en todo punto. Para las masas puntuales anteriores resultan $\mathcal{N}(0, s^2)$ y $\mathcal{N}(\theta, s^2)$, y su divergencia es la curva de la :numref:`fig_gan_js_saturation` evaluada en $\mu = \theta/s$: el generador recibe gradiente siempre que $\theta$ se encuentre a unos pocos múltiplos de $s$. Esta técnica se conoce como *ruido de instancia* (en inglés, instance noise) :cite:`Sonderby.Caballero.Theis.ea.2017,Arjovsky.Bottou.2017`. Por desgracia, el generador iguala ahora los datos difuminados en lugar de los datos reales, por lo que $s$ debe reducirse gradualmente hacia cero durante el entrenamiento. Esta idea reaparece en la :numref:`sec_gan_beyond`, donde un modelo de difusión añade ruido a las muestras.

<!--en:5bc537ed-->
## El gradiente del generador

<!--en:67d51059-->
En la práctica, el generador da pasos de gradiente frente a un discriminador $D$ fijo en lugar de minimizar $\max_D V(D)$ directamente. Examinemos el gradiente de la función objetivo del generador.

<!--en:c9766b3d-->
### Pesos saturantes frente a no saturantes

<!--en:685cac51-->
En la formulación minimax literal, el generador minimiza $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ respecto a sus parámetros $\theta$. Con $\tfrac{d}{du} \log \sigma(-u) = -\sigma(u)$ y $x' = G(z)$, el gradiente es:

<!--en:ba9fe15b-->
Cada muestra generada $x'$ se desplaza en dirección ascendente a lo largo de $\nabla_\theta D(G(z))$, ponderada por $\sigma(D(x'))$, que es la probabilidad estimada por el discriminador de que $x'$ sea real. Cuando el discriminador rechaza una muestra con alta confianza ($D(x') \ll 0$), este peso $\sigma(D(x')) \approx e^{D(x')}$ se vuelve exponencialmente pequeño, lo que hace que el gradiente del generador se *sature* precisamente cuando el generador más necesita mejorar.

<!--en:49cba533-->
Para evitar esta saturación, :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` entrenaron el generador para maximizar la log-probabilidad de que sus muestras se clasifiquen como reales, es decir, para minimizar $-\mathbb{E}_z[\log \sigma(D(G(z)))]$. Como $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$, su gradiente es:

<!--en:de8bd813-->
Ambas funciones objetivo empujan cada muestra en la misma dirección $\nabla_\theta D(G(z))$ y solo difieren en el peso escalar por muestra:

<!--en:4baa81b8-->
Como muestra la :numref:`fig_gan_weights`, el peso *no saturante* $w_{\textrm{ns}}(x')$ se aproxima a $1$ para muestras rechazadas con alta confianza ($D(x') \ll 0$), mientras que $w_{\textrm{sat}}(x')$ decae como $e^{D(x')}$ (una razón de $w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$, es decir, $20\times$ en $D = -3$ y $148\times$ en $D = -5$).

<!--en:15f976fd-->
![Pesos del gradiente del generador por muestra en función del logit del discriminador $D(x')$ en escala logarítmica. Para muestras rechazadas con alta confianza ($D(x') \ll 0$), el peso saturante $\sigma(D)$ decae exponencialmente, mientras que el peso no saturante $\sigma(-D)$ permanece cerca de 1.](../img/mdl-gan-weights.svg)

<!--en:ef626eac-->
### Divergencia efectiva de la pérdida no saturante

<!--en:4ab44761-->
¿A lo largo de qué divergencia desciende la pérdida no saturante del generador cuando el discriminador se mantiene en su respuesta óptima $D = \lambda = \log(p/q)$? Con $\log \sigma(-D) - \log \sigma(D) = -D$, podemos descomponer la función objetivo no saturante como:

<!--en:559927d0-->
Con $D$ fijo en $\lambda$, el primer término de la derecha tiene el mismo gradiente respecto a $q$ que la divergencia KL inversa $D_{\textrm{KL}}(q \,\|\, p) = \mathbb{E}_q[\log(q/p)]$, mientras que el segundo término es la pérdida minimax cambiada de signo, cuyo gradiente coincide, por el teorema de la envolvente, con el de $2\,\mathrm{JS}(p, q) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m)$ :cite:`Arjovsky.Bottou.2017` (ejercicio :exref:`ex_gan-generator-weight-divergences`). Al combinar las integrales con $\log(q/p) - \log(q/m) = \log(m/p)$ y $p + q = 2m$ se obtiene:

<!--en:ea30af27-->
Así, frente a un crítico óptimo, el generador no saturante desciende por $2\,D_{\textrm{KL}}(m \,\|\, p)$, la *divergencia KL inversa suavizada* :cite:`Shannon.Poole.Mariooryad.ea.2020`, que comparte el único mínimo global $q = p$.

<!--en:a3b6bde0-->
Al examinar $2\,D_{\textrm{KL}}(m \,\|\, p)$ se observa una asimetría en la forma en que se penalizan los errores:

<!--en:97db6d1f-->
- Donde $q(x) > 0$ pero $p(x) = 0$ (muestras espurias fuera del soporte de los datos), $m(x) > 0 = p(x)$ y $D_{\textrm{KL}}(m \,\|\, p) = \infty$, lo que penaliza con dureza las muestras poco realistas.

<!--en:e6359f52-->
- Donde $p(x) > 0$ pero $q(x) = 0$ (modos omitidos de los datos), $m(x) = p(x)/2$ y el integrando solo aporta $p(x) \log \tfrac12$, una penalización finita y pequeña.

<!--en:949b2087-->
### Omisión de modos

<!--en:4f425e59-->
Cuando un generador cubre solo un subconjunto de los modos de una distribución multimodal $p$, presenta *omisión de modos* (en inglés, mode dropping) o *colapso de modos*. Supongamos que $p$ es una mezcla equiprobable de dos modos disjuntos y que $q$ ajusta a la perfección uno de ellos mientras omite el otro. En el modo cubierto, $p = q/2$, por lo que $D_{\textrm{KL}}(q \,\|\, p) = \log 2 \approx 0.69$ nats, $\mathrm{JS}(p, q) \approx 0.22$ nats y $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.26$ nats. Omitir la mitad de la distribución de datos cuesta solo un cuarto de nat. En cambio, la máxima verosimilitud minimiza la divergencia KL directa $D_{\textrm{KL}}(p \,\|\, q)$, que es infinita siempre que se asigne densidad cero a alguna parte de $p$.

<!--en:4e5f79e7-->
Peor aún, en la respuesta óptima del discriminador $D^\star(x) = \log(p(x)/q(x)) = -\log 2$ sobre el modo cubierto, $D^\star$ es constante en todo el soporte de $q$, de modo que $\nabla_\theta D^\star(G(z)) = 0$: el gradiente local en el modo cubierto se anula y no proporciona ninguna señal hacia el modo faltante. Incluso con un discriminador imperfecto que asigne, por ejemplo, $D = 3$ a las muestras generadas en el modo cubierto y $D = 5$ a las muestras reales en el modo no cubierto, cada muestra generada se pondera solo frente al umbral fijo en cero mediante $\sigma(-3) \approx 0.05$, y las puntuaciones más altas en el modo real no cubierto nunca intervienen en la actualización del generador. En la :numref:`sec_gan_relativistic` se examina si comparar directamente las puntuaciones generadas con las reales ayuda a resolver este problema.

<!--en:4fcf3ab3-->
## Verificación de la teoría en una gaussiana 2D

<!--en:708f0735-->
Para comprobar cuantitativamente las predicciones teóricas, entrenamos primero un generador lineal con datos gaussianos 2D, donde $p$, $q$, $\lambda(x) = \log(p(x)/q(x))$ y $D_{\textrm{KL}}(q \,\|\, p)$ se pueden calcular en forma cerrada.

<!--en:757ab12d-->
### Reglas de actualización alternadas

<!--en:0778f2d6-->
Definimos `update_D`, `update_G` y el bucle de entrenamiento alternado `train_gan` una sola vez y los guardamos en `d2l` para reutilizarlos a lo largo del capítulo. En primer lugar, `update_D` ejecuta un paso del discriminador que maximiza la :eqref:`eq_gan_V` (minimiza la entropía cruzada binaria con etiqueta $1$ para las muestras reales y $0$ para las muestras generadas desvinculadas del grafo de gradientes). Al dividir la pérdida acumulada por el tamaño del lote se estima $-V(D)$, que vale $2\log 2 \approx 1.386$ cuando $D = 0$.

<!--en:b347e687-->
A continuación, `update_G` ejecuta un paso del generador que minimiza la pérdida no saturante $-\mathbb{E}[\log \sigma(D(G(z)))]$, implementada como la entropía cruzada binaria sobre las puntuaciones recalculadas del discriminador `net_D(net_G(Z))` con etiqueta objetivo $1$, que vale $\log 2 \approx 0.693$ por muestra cuando $D = 0$:

<!--en:5ae9e468-->
`train_gan` alterna `update_D` y `step_G` en los minilotes con Adam y $\beta_1 = 0.5$ :cite:`Radford.Metz.Chintala.2015`, para que el momentum se adapte con rapidez al objetivo cambiante. También admite una función opcional por época `on_epoch` y una media móvil exponencial `ema`.

<!--en:78d37663-->
### Un generador lineal con densidades conocidas

<!--en:a6b25145-->
Generamos 1000 puntos de entrenamiento a partir de $x = z A + b$ con $z \sim \mathcal{N}(0, I_2)$, de modo que la distribución de datos real es la gaussiana elíptica inclinada $p = \mathcal{N}(b, A^\top A)$.

<!--en:14dd4b78-->
El generador es una sola capa lineal $G(z) = z A_q + \mu_q$, que induce la distribución gaussiana $q = \mathcal{N}(\mu_q, A_q^\top A_q)$. Como el logaritmo de la razón de densidades entre dos gaussianas con covarianzas distintas es cuadrático, el discriminador emplea un MLP de 3 capas con dos capas ocultas de 16 unidades ReLU con fuga (en inglés, leaky ReLU; pendiente negativa de $0.2$; en el ejercicio :exref:`ex_gan-dead-critic` se examina qué ocurre si se utilizan en su lugar activaciones $\tanh$ saturantes).

<!--en:fa01cc25-->
Entrenamos durante 20 épocas con tamaño del lote 8 y fijamos `lr_D=0.05` y `lr_G=0.005` para que el discriminador siga de cerca su respuesta óptima a medida que el generador avanza.

<!--en:de4dea45-->
Representamos ahora las pérdidas por época del crítico y del generador almacenadas en `history` frente a sus valores teóricos de equilibrio ($2\log 2$ y $\log 2$), junto con un diagrama de dispersión de las muestras reales (`data`) y generadas (`fake`):

<!--en:28609d7f-->
En menos de 10 épocas, la pérdida del discriminador asciende hasta el valor de equilibrio $2\log 2$, la pérdida del generador se estabiliza en $\log 2$ y la nube de puntos generada coincide con la elipse objetivo.

<!--en:928e95f5-->
### Cuantificación del ajuste en nats

<!--en:246ab2e4-->
Como $G(z) = z A_q + \mu_q$ define una gaussiana $q = \mathcal{N}(\mu_q, \Sigma_q)$ con $\Sigma_q = A_q^\top A_q$, podemos evaluar la divergencia KL exacta $D_{\textrm{KL}}(q \,\|\, p)$ en $d_x$ dimensiones :cite:`Kullback.1959`:

<!--en:8252d890-->
Sin evaluar nunca la densidad de $q$, el entrenamiento adversarial reduce $D_{\textrm{KL}}(q \,\|\, p)$ de $\sim 8$ nats en la inicialización (dominados por la baja entropía de los pesos iniciales $\mathcal{N}(0, 0.02^2)$) a unas pocas centésimas de nat.

<!--en:0cc2fdf4-->
### Verificación del logaritmo de la razón de densidades aprendido

<!--en:21d3aa49-->
Para comprobar si un discriminador entrenado recupera con precisión $\lambda(x) = \log(p(x)/q(x))$ (:eqref:`eq_gan_dstar`), fijamos un generador $q$ con $A_q = [[1, 2], [-0.5, 0.5]]$ y $\mu_q = (1.5, 1.5)$ ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nats) y entrenamos un discriminador nuevo frente a este $q$ congelado durante 2000 pasos.

<!--en:245493a6-->
Evaluamos tanto el logit del discriminador $D(x)$ como el logaritmo de la razón de densidades exacto $\lambda(x)$ en 200 puntos reales y 200 generados, y mostramos su correlación y su varianza explicada $R^2$.

<!--en:7e9cb07c-->
Al representar los logits del crítico `D_out` frente al logaritmo de la razón de densidades exacto `lam` en las 200 muestras reales y las 200 generadas, se visualiza con qué fidelidad sigue $D(x)$ a la recta identidad $D = \lambda$:

<!--en:d973174d-->
Los logits aprendidos siguen de cerca el logaritmo de la razón de densidades verdadero ($\text{correlation} \approx 0.98$, $R^2 > 0.90$). Solo aparecen desviaciones en valores negativos extremos de $\lambda$ (muestras generadas donde $p(x) \approx 0$): la red ReLU con fuga, lineal por tramos, extrapola de forma lineal en lugar de cuadrática en las colas y, como $\tfrac{d}{dD}[-\log \sigma(-D)] = \sigma(D) \ll 1$ cuando $D \ll 0$, la pérdida logarítmica apenas ejerce gradiente para acentuar más la pendiente del discriminador una vez que este ya muestra alta confianza.

<!--en:80930c98-->
### Pérdida saturante frente a no saturante del generador

<!--en:e0e9eefc-->
Para comparar los pesos saturantes y no saturantes (:eqref:`eq_gan_weights`) cuando el generador parte lejos de los datos, desplazamos el sesgo inicial del generador en $(-6, 6)$ (a $\sim 8$ unidades de la media de los datos, $D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nats) y comparamos `update_G` con `update_G_saturating`, que minimiza $\mathbb{E}_z[\log \sigma(-D(G(z)))]$ directamente.

<!--en:af2089e1-->
Ejecutamos tres semillas para cada función objetivo del generador a partir de inicializaciones y minilotes idénticos (`lr_G=0.01`, `lr_D=0.05`).

<!--en:1a31487c-->
Para ver por qué difieren tanto las divergencias KL finales, representamos las nubes de puntos generadas `snaps` en las épocas 5 y 20 para cada función objetivo, junto con las trayectorias de la pérdida del crítico:

<!--en:f7516e01-->
En las dos primeras épocas, ambos discriminadores separan con facilidad los puntos generados lejanos de los datos, lo que lleva la pérdida del discriminador cerca de cero y $D(x') \ll 0$. Como $w_{\textrm{sat}}(x') = \sigma(D(x')) \approx 0$, el generador saturante se estanca por completo (sigue a $335\text{--}340$ nats de los datos tras 20 épocas). En cambio, el peso no saturante $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ conserva el gradiente espacial del discriminador $\nabla_\theta D(G(z))$ y atrae el generador hacia la distribución de datos en menos de 20 épocas ($D_{\textrm{KL}}(q \,\|\, p)$ de unas pocas centésimas de nat). Observemos que $w_{\textrm{ns}}$ solo reescala $\nabla_\theta D$: depende de que el discriminador ReLU con fuga tenga una pendiente espacial distinta de cero en $x'$.

<!--en:712bdfff-->
## Entrenamiento de una GAN con MLP en Fashion-MNIST

<!--en:7979783e-->
En el caso de las imágenes, ni $p(x)$ ni $q(x)$ se conocen en forma cerrada, por lo que debemos vigilar la calidad de las muestras y las pérdidas de entrenamiento. Como primer experimento con imágenes, entrenamos dos MLP con activaciones ReLU con fuga sobre las 60 000 imágenes en escala de grises de $28 \times 28$ de Fashion-MNIST (:numref:`sec_fashion_mnist`), escaladas al intervalo $[-1, 1]$. El generador transforma un vector latente de dimensión 100, a través de capas ocultas de 256 y 512 unidades, en 784 píxeles con una activación de salida $\tanh$; el discriminador transforma 784 píxeles, a través de 512 y 256 unidades, en un único logit. Guardamos la función auxiliar `make_mlp` para construir MLP sencillos en secciones posteriores.

<!--en:e2039d20-->
Con `make_mlp`, reescalamos las 60 000 imágenes de entrenamiento de Fashion-MNIST a vectores de dimensión $784$ en $[-1, 1]$, construimos el cargador de minilotes `image_iter` e instanciamos el generador `net_G_img` (que termina en `tanh`) y el discriminador `net_D_img`:

<!--en:e8df3c9c-->
Entrenamos ambas redes con una tasa de aprendizaje de $2 \times 10^{-4}$ y un tamaño del lote de 64 durante 20 épocas ($\sim 18{,}750$ pasos).

<!--en:72ab68e3-->
Tras el entrenamiento, extraemos 30 vectores latentes de $\mathcal{N}(0, I_{100})$, los pasamos por `net_G_img` y cambiamos la forma de las salidas a imágenes de $28 \times 28$ para inspeccionar las prendas generadas:

<!--en:d45ca2da-->
También representamos las pérdidas por época del crítico y del generador almacenadas en `history_img` frente a los niveles de referencia $2\log 2$ y $\log 2$:

<!--en:0132f524-->
Las imágenes generadas capturan siluetas reconocibles de prendas (camisas, pantalones, zapatos, bolsos), aunque con ruido granular en los píxeles porque un MLP carece del sesgo inductivo espacial de las convoluciones. Observemos que, incluso después de 20 épocas, la pérdida del discriminador ($\sim 1.05$) permanece por debajo de su valor de equilibrio $2\log 2 \approx 1.39$ y la pérdida del generador ($\sim 1.4$) por encima de $\log 2 \approx 0.69$. A diferencia del caso gaussiano 2D, en imágenes las curvas de pérdida por sí solas no permiten distinguir una generación imperfecta del sobreajuste del discriminador (ejercicio :exref:`ex_gan-finite-sample-critic`) ni revelar si todas las categorías de prendas quedan cubiertas por igual (ejercicio :exref:`ex_gan-class-coverage`).

<!--en:30ac03ff-->
## Resumen

<!--en:89a0adac-->
Una red generativa antagónica entrena un generador implícito $x' = G(z)$ sin una verosimilitud explícita, emparejándolo con un discriminador (o crítico) $D$ que separa los datos reales $x \sim p$ de las muestras generadas $x' \sim q$. Bajo la pérdida logarítmica binaria, el logit óptimo del discriminador recupera el logaritmo de la razón de densidades $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$, y la función de valor óptima se reduce a $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$, donde $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ es la información mutua entre una muestra de $m = (p + q)/2$ y su etiqueta de origen. Cuando las muestras generadas se rechazan con alta confianza ($D(x') \ll 0$), el peso literal del generador minimax $w_{\textrm{sat}}(x') = \sigma(D(x'))$ se anula exponencialmente, mientras que la pérdida no saturante del generador $-\mathbb{E}[\log \sigma(D(G(z)))]$ mantiene un peso cercano a la unidad, $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$. Frente a un discriminador óptimo, la pérdida no saturante desciende por $2\,D_{\textrm{KL}}(m \,\|\, p)$, lo que penaliza severamente las muestras fuera del soporte mientras impone solo una penalización acotada a los modos omitidos.

<!--en:2294243a-->
## Ejercicios

<!--en:a8f99211-->
1. **Exceso de pérdida y constante aditiva.** Sea $\eta = p / (p + q)$ y sea $D_{\textrm{b}}(a \,\|\, u)$ la divergencia KL entre distribuciones de Bernoulli de parámetros $a$ y $u$.
    1. Demuestre que todo crítico satisface $V(D^\star) - V(D) = 2\, \mathbb{E}_{m}\big[D_{\textrm{b}}(\eta \,\|\, \sigma(D))\big]$, de modo que $D^\star$ es el único maximizador de la :eqref:`eq_gan_V` salvo conjuntos de medida nula bajo $m$.
    1. Concluya que $V(D^\star + b) < V(D^\star)$ para toda constante $b \neq 0$.
    1. Desarrolle hasta segundo orden en $b$ para demostrar que

       $$V(D^\star + b) - V(D^\star) = -\frac{b^2}{2} \int \frac{p q}{p + q}\, dx + O(b^3),$$

       con un coeficiente en $[0, \tfrac12]$. Cuando $p$ y $q$ son casi disjuntas, ¿con qué precisión fijan las muestras finitas la constante aditiva de $D$?
   :exlabel:`ex_gan-log-loss-game-identifies`

<!--en:df5e90a9-->
1. **Soportes de medida nula.**
    1. Un generador $G(z) = z v + \mu_q$ con una variable latente 1D $z \in \mathbb{R}$ sitúa sus muestras sobre una recta en $\mathbb{R}^2$. Demuestre que $\mathrm{JS}(p, q) = \log 2$ frente a la distribución de datos gaussiana 2D $p = \mathcal{N}(\mu_p, A^\top A)$ para todo $v$ y todo $\mu_q$.
    1. Demuestre que $\mathrm{JS}(\hat p, q) = \log 2$ para la distribución empírica $\hat p$ de los 1000 puntos de entrenamiento y para toda densidad continua $q$ (incluida $q = p$).
    1. Para un crítico $D$ que sea $\kappa$-Lipschitz, utilice la dualidad de Kantorovich-Rubinstein (:numref:`sec_mdl-optimal-transport`) para demostrar que sustituir $p$ por $\hat p$ en la :eqref:`eq_gan_V` modifica $V(D)$ como máximo en $\kappa\, W_1(\hat p, p)$. ¿Por qué restringir la constante de Lipschitz hace que el entrenamiento con muestras empíricas sea informativo?
   :exlabel:`ex_gan-measure-zero-supports`

<!--en:39a88df8-->
1. [code] **Activaciones saturantes en el crítico.** ● Sustituya las activaciones ReLU con fuga de `make_nets` por unidades $\tanh$ con anchuras de capa oculta de 5 y 3.
    1. Vuelva a ejecutar la variante no saturante de la :numref:`subsec_gan_saturation` con cinco semillas y registre el valor final de $D_{\textrm{KL}}(q \,\|\, p)$ y de la pérdida del crítico.
    1. En una ejecución estancada, inspeccione las activaciones ocultas y $\|\nabla_x D(x)\|$ en muestras reales y generadas. ¿Por qué impide la saturación de las unidades ocultas del crítico que la pérdida no saturante del generador se recupere?
    1. Tanto un generador que ha convergido ($q = p$) como un crítico constante ($D(x) = 0$) producen una pérdida del crítico de $2\log 2$. ¿Qué diagnóstico de esta sección permite distinguir ambos casos?
   :exlabel:`ex_gan-dead-critic`

<!--en:3a3e1670-->
1. [code] **Cobertura de clases del generador en Fashion-MNIST.** ●
    1. Entrene LeNet (:numref:`sec_lenet`) en Fashion-MNIST, clasifique 1000 muestras de `net_G_img` y compare el histograma de clases predichas con la distribución uniforme de los datos.
    1. Repita el experimento con generadores entrenados durante 5 y 40 épocas. ¿Se vuelve más uniforme la distribución de clases con un entrenamiento más prolongado?
    1. ¿Cómo sesga el histograma la clasificación forzada en 10 clases cuando algunas imágenes generadas son borrosas o ambiguas? Relacione sus resultados con la omisión de modos (:numref:`subsec_gan_mode_dropping`).
   :exlabel:`ex_gan-class-coverage`

<!--en:ebbd189e-->
1. **Pesos del generador y sus divergencias.** ●● Una pérdida del generador $\mathbb{E}_z[g(D(G(z)))]$ con crítico fijo $D$ tiene gradiente $-\mathbb{E}_z[w(D)\, \nabla_\theta D(G(z))]$, donde $w = -g'$. Suponga que $D$ se mantiene en el logaritmo de la razón de densidades óptimo $\lambda = \log(p / q_{\theta_0})$ para el generador actual $q_{\theta_0}$, y escriba $\rho = e^D = p / q_{\theta_0}$.
    1. Con $\int \nabla_\theta q_\theta = 0$, demuestre que la pérdida sin ponderar $\mathbb{E}_z[-D(G(z))]$ ($w = 1$) tiene gradiente $\nabla_\theta D_{\textrm{KL}}(q_\theta \,\|\, p)$ en $\theta = \theta_0$.
    1. Para la $f$-divergencia dada por $D_f(p \,\|\, q_\theta) = \mathbb{E}_{q_\theta}[f(p/q_\theta)]$ (:numref:`sec_mdl-f-divergences`), demuestre que $\nabla_\theta D_f\big|_{\theta_0} = -\mathbb{E}_z\big[\rho^2 f''(\rho)\, \nabla_\theta D(G(z))\big]$, de modo que una función de peso $w$ corresponde a la $f$-divergencia que satisface $\rho^2 f''(\rho) = w(\log \rho)$.
    1. Identifique las divergencias correspondientes a $w_{\textrm{sat}}$, $w = 1$, $w(t) = e^t$ :cite:`Goodfellow.2016` y $w_{\textrm{ns}}$ (teorema 2.5 de :citet:`Arjovsky.Bottou.2017`).
    1. Use la :eqref:`eq_gan_ns_divergence` para evaluar $2\,D_{\textrm{KL}}(m \,\|\, p)$ cuando $p$ tiene $K$ modos disjuntos de igual peso y $q$ cubre solo uno de ellos, y compare su crecimiento en función de $K$ con $D_{\textrm{KL}}(q \,\|\, p) = \log K$.

   *Adaptado de [CS236: Deep Generative Models](https://cs236.stanford.edu), de Stefano Ermon y Aditya Grover.*
   :exlabel:`ex_gan-generator-weight-divergences`

<!--en:cf73283c-->
1. [extended] **Muestras finitas y capacidad del crítico.** ●● Cuando el tamaño de la muestra supera el número de parámetros del crítico en un factor de $\tilde O(1/\epsilon^2)$, el valor empírico del crítico se concentra a una distancia máxima de $\epsilon$ de su valor poblacional :cite:`Arora.Ge.Liang.ea.2017`. Fije el generador a la distribución de datos verdadera ($G(z) = z A + \mu_p$, de modo que $q = p$).
    1. Entrene críticos con 2 capas ocultas de anchura 4, 16, 128 y 1024 sobre $n \in \{100, 1000, 10000\}$ puntos de entrenamiento fijos extraídos de $p$ (Adam con tasa de aprendizaje $10^{-3}$, 4000 pasos con tamaño del lote 256). Represente la brecha de generalización entre la pérdida de entrenamiento y la pérdida poblacional en muestras nuevas frente al número de parámetros.
    1. El crítico de Fashion-MNIST de la :numref:`subsec_gan_fashion_mnist` tiene $\sim 530{,}000$ parámetros y se entrena con 60 000 imágenes. Diseñe y ejecute una prueba con el conjunto de prueba de Fashion-MNIST para comprobar si su pérdida inferior a $2\log 2$ refleja memorización del conjunto de entrenamiento o una discrepancia real entre $p$ y $q$.
   :exlabel:`ex_gan-finite-sample-critic`

<!--en:e52af3d9-->
[Discusiones](https://d2l.discourse.group/t/36808)

<!--en:a05054a7-->
Redes generativas antagónicas: juego minimax de dos jugadores<br>**generadores implícitos · crítico con pérdida logarítmica binaria · logaritmo óptimo de la razón de densidades · saturación de Jensen-Shannon · pérdida no saturante y omisión de modos**

<!--en:56791630-->
::: {.slide title="Generadores implícitos y por qué la verosimilitud engaña"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:f664bbb6-->
La estimación por máxima verosimilitud exige evaluar $\log q_\theta(x)$ en cada observación de entrenamiento, mientras que un **generador implícito** define una distribución directamente mediante un programa de muestreo $x' = G_\theta(z)$ con $z \sim \mathcal{N}(0, I_{d_z})$:

<!--en:84b5fc0e-->
- **Soporte singular ($d_z \ll d_x$):** Transformar $d_z = 100$ valores gaussianos en $d_x = 784$ píxeles de Fashion-MNIST concentra $q_\theta$ sobre una variedad de dimensión $100$ sin densidad en $\mathbb{R}^{784}$ (y sin determinante jacobiano tratable).

<!--en:6a399338-->
- **Alta verosimilitud $\neq$ muestras realistas (Theis et al., 2016):** La mezcla $\tilde{p}(x) = 0.01\,p_{\textrm{data}}(x) + 0.99\,p_{\textrm{noise}}(x)$ satisface $\log \tilde{p}(x) \ge \log p_{\textrm{data}}(x) - \log 100$, por lo que queda como máximo a **$4.6$ nats** de la distribución verdadera mientras produce un **$99\%$ de ruido**.

<!--en:33c6ce76-->
::: {.slide title="Comparación de dos muestras mediante un clasificador binario"}

<!--en:e6b8ea39-->
[La arquitectura minimax]{.kicker}

<!--en:6b3b477e-->
Al igual que un clasificador de dominio detecta el cambio de covariables entre las entradas de entrenamiento y de prueba, una GAN entrena un **discriminador (crítico)** binario $D: \mathcal{X} \to \mathbb{R}$ para separar los datos reales de las muestras generadas:

<!--en:f8be1a3c-->
- **Protocolo de mezcla equilibrada:** Extraer la etiqueta de origen $y \sim \textrm{Bernoulli}(\frac{1}{2})$. Si $y = 1$, muestrear $x \sim p$ (datos reales); si $y = 0$, muestrear $x' = G(z) \sim q$ (generador). Las muestras combinadas siguen $m(x) = \frac{1}{2}(p(x) + q(x))$.

<!--en:ea56a1c0-->
- **Logit de realismo $D(x)$:** Al aplicar la sigmoide logística $\sigma(t) = 1/(1 + e^{-t})$, la puntuación sin restricciones del crítico $D(x)$ se transforma en una estimación de la distribución a posteriori $P(y = 1 \mid x)$.

<!--en:ab0ade6a-->
- **Actualizaciones alternadas:** $D$ actualiza sus pesos para clasificar minilotes reales frente a falsos; $G$ actualiza sus pesos mediante gradientes retropropagados a través de $D$.

<!--en:63b372d5-->
::: {.slide title="El objetivo minimax con pérdida logarítmica binaria"}

<!--en:9f50dd3b-->
[Formulación]{.kicker}

<!--en:38aec3d9-->
- **Discriminador ($\max_D V(D)$):** Empuja $D(x) > 0$ en los datos reales $x \sim p$ y $D(x') < 0$ en las muestras generadas $x' \sim q$.

<!--en:0a9d0b37-->
- **Generador ($\min_G \max_D V(D)$):** Desplaza $x' = G(z)$ en sentido ascendente según $D$ para que las muestras generadas resulten indistinguibles de los datos reales.

<!--en:d291b823-->
- **Nivel de referencia de predicción aleatoria ($D = 0$):** Predice $\sigma(0) = \frac{1}{2}$ en todo el dominio, con lo que $V(0) = -2\log 2 \approx -1.386$.

<!--en:1b547b6c-->
::: {.slide title="Deducción del crítico óptimo: logaritmo de la razón de densidades"}

<!--en:aa142bcf-->
[Optimalidad punto a punto]{.kicker}

<!--en:79a7bbe8-->
- **Desacoplamiento punto a punto:** Con $u = \sigma(D(x)) \in (0, 1)$, maximizar $p(x)\log u + q(x)\log(1 - u)$ produce $\frac{p(x)}{u} = \frac{q(x)}{1 - u}$.

<!--en:4108d7a4-->
- **Logaritmo de la razón de densidades exacto:** Al invertir la sigmoide logística se recupera $D^\star(x) = \log(p(x)/q(x)) = \lambda(x)$.

<!--en:3b68fbc6-->
- **Umbral cero fijado:** $D^\star(x) > 0 \iff p(x) > q(x)$, y $D^\star(x) = 0$ en todo punto si y solo si $q = p$.

<!--en:f4d569e0-->
::: {.slide title="Ejemplo resuelto: crítico óptimo para dos gaussianas"}

<!--en:310792c1-->
[Intuición analítica]{.kicker}

<!--en:5ed205f8-->
- **Desplazamiento con igual varianza ($p = \mathcal{N}(0, 1)$, $q = \mathcal{N}(\mu, 1)$):** Los términos cuadráticos $x^2/2$ se cancelan y queda un crítico **afín** que cambia de signo en el punto medio $x = \mu/2$.

<!--en:21d18887-->
- **Covarianzas distintas ($\Sigma_p \neq \Sigma_q$):** El logaritmo de la razón de densidades conserva el término cuadrático $-\frac{1}{2}x^\top(\Sigma_p^{-1} - \Sigma_q^{-1})x$, por lo que requiere una red neuronal **no lineal** (p. ej., un MLP con ReLU con fuga).

<!--en:002f7b06-->
::: {.slide title="Valor minimax y divergencia de Jensen-Shannon"}

<!--en:dc61838f-->
[Objetivo poblacional]{.kicker}

<!--en:42b3708c-->
- **Sustitución de $\sigma(D^\star) = \frac{p}{2m}$:** Con la mezcla $m = \frac{1}{2}(p + q)$, la función de valor óptima se reduce a la **divergencia de Jensen-Shannon** $\mathrm{JS}(p, q)$.

<!--en:d9e766ad-->
- **Equilibrio global único ($q = p$):** Como $\mathrm{JS}(p, q) \ge 0$ con igualdad si y solo si $q = p$, minimizar $\max_D V(D)$ recupera de forma única $q = p$ en el valor $-2\log 2$.

<!--en:4a441158-->
::: {.slide title="Perspectiva de la teoría de la información y saturación de JS"}

<!--en:203f9717-->
[El problema de los soportes disjuntos]{.kicker}

<!--en:6151a0e5-->
- **Identidad de información mutua:** $\mathrm{JS}(p, q)$ coincide con la información mutua $I(x; y)$ entre una muestra $x \sim m$ y su etiqueta binaria de origen $y \in \{0, 1\}$.

<!--en:dde14054-->
- **Por qué se satura $\mathrm{JS}$ en alta dimensión:** Cuando $p$ y $q$ yacen en variedades disjuntas de baja dimensión, cada muestra revela su etiqueta $y$ con certeza, lo que congela $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nats con pendiente nula.

<!--en:9d7abb0f-->
::: {.slide title="Gradientes saturantes frente a no saturantes del generador"}

<!--en:e20a71f9-->
[Cambio de escala del gradiente]{.kicker}

<!--en:2a48655e-->
En la práctica, el generador da un paso de gradiente frente a un crítico fijo $D$. Ambas pérdidas del generador empujan cada muestra $x' = G_\theta(z)$ en la misma dirección espacial $\nabla_\theta D(G_\theta(z))$ y solo difieren en su peso escalar:

<!--en:35cfc4ae-->
- **Pérdida minimax saturante** ($\min_\theta \mathbb{E}_z[\log \sigma(-D(x'))]$):
  $$\nabla_\theta \mathcal{L}_{\textrm{sat}} = -\mathbb{E}_z\Big[\underbrace{\sigma(D(x'))}_{w_{\textrm{sat}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  Cuando $D$ rechaza $x'$ ($D(x') \ll 0$), $w_{\textrm{sat}}(x') \approx e^{D(x')} \to 0$.

<!--en:b99296f0-->
- **Pérdida no saturante** ($\min_\theta -\mathbb{E}_z[\log \sigma(D(x'))]$):
  $$\nabla_\theta \mathcal{L}_{\textrm{ns}} = -\mathbb{E}_z\Big[\underbrace{\sigma(-D(x'))}_{w_{\textrm{ns}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  En las muestras rechazadas, $w_{\textrm{ns}}(x') \to 1$ ($w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$, lo que otorga un peso $20\times$ mayor en $D = -3$ y $148\times$ en $D = -5$).

<!--en:daae955c-->
::: {.slide title="Divergencia efectiva de la pérdida no saturante"}

<!--en:e6be057a-->
[KL inversa suavizada]{.kicker}

<!--en:76ab0b59-->
- **Identidad por el teorema de la envolvente:** Con $-\log\sigma(D) = -D - \log\sigma(-D)$ en $D = \lambda = \log(p/q)$, la pérdida no saturante del generador desciende por la **KL inversa suavizada** $2\,D_{\textrm{KL}}(m \,\|\, p)$.

<!--en:552f0a4f-->
- **Penalización asimétrica:** Las muestras espurias ($q > 0$ donde $p = 0$) conllevan un costo **infinito** ($m\log(m/0) = \infty$), mientras que los modos omitidos de los datos ($q = 0$ donde $p > 0$) solo aportan un integrando finito $\tfrac{p}{2}\log\tfrac{1}{2}$, de modo que omitir uno de dos modos cuesta apenas $\approx 0.26$ nats.

<!--en:8af4142d-->
::: {.slide title="Omisión de modos: por qué perder la mitad de los datos sale barato"}

<!--en:596f0a96-->
[Análisis de modos de fallo]{.kicker}

<!--en:9fb666c0-->
- **Omisión de 1 de 2 modos iguales ($q = 2p$ en el modo 1, $q = 0$ en el modo 2):**
  - La máxima verosimilitud $D_{\textrm{KL}}(p \,\|\, q) = \infty$ prohíbe estrictamente omitir un modo.
  - La GAN no saturante penaliza con solo $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.262$ nats (y $\mathrm{JS} \approx 0.216$ nats) la omisión de la mitad del conjunto de datos.

<!--en:597c5f0a-->
- **Gradiente restaurador local nulo:** En el modo cubierto, $D^\star(x) = \log(p/2p) = -\log 2$ es constante en $\operatorname{supp}(q)$, por lo que $\nabla_x D^\star(G(z)) = \mathbf{0}$ no ejerce atracción hacia el modo ausente.

<!--en:7144e1dc-->
::: {.slide title="Implementación de los pasos alternados del crítico y el generador" layout="tight"}

<!--en:873e9ee9-->
[Implementación en el framework]{.kicker}

<!--en:fc334844-->
`update_D` desvincula las muestras generadas para que no fluya gradiente hacia `net_G`, mientras que `update_G` vuelve a calcular las puntuaciones del crítico tras el semipaso de `net_D` y minimiza la entropía cruzada no saturante con etiqueta objetivo $1$:

<!--en:5b36c026-->
::: {.slide title="Implementación de los pasos alternados del crítico y el generador (cont.)" layout="tight"}

<!--en:873e9ee9-2-->
[Implementación en el framework]{.kicker}

<!--en:2b503990-->
::: {.slide title="El bucle de entrenamiento alternado de una GAN" only="pytorch"}

<!--en:d7e2024d-->
[Infraestructura de entrenamiento]{.kicker}

<!--en:f84e15b8-->
`train_gan` alterna `update_D` y `step_G` en los minilotes mediante Adam con momentum reducido $\beta_1 = 0.5$ (Radford et al., 2015) para que las estimaciones del primer momento se adapten con rapidez al oponente cambiante:

<!--en:3d9ecd5c-->
::: {.slide title="El bucle de entrenamiento alternado de una GAN (cont.)" only="pytorch"}

<!--en:d7e2024d-2-->
[Infraestructura de entrenamiento]{.kicker}

<!--en:c0087243-->
En cada minilote se extraen nuevas variables latentes, se ejecuta un paso del crítico y uno del generador, y se suman las pérdidas en el dispositivo:

<!--en:6908984b-->
::: {.slide title="El bucle de entrenamiento alternado de una GAN" only="jax"}

<!--en:d7e2024d-3-->
[Infraestructura de entrenamiento]{.kicker}

<!--en:f84e15b8-2-->
`train_gan` alterna `update_D` y `step_G` en los minilotes mediante Adam con momentum reducido $\beta_1 = 0.5$ (Radford et al., 2015) para que las estimaciones del primer momento se adapten con rapidez al oponente cambiante:

<!--en:9a58562a-->
::: {.slide title="El bucle de entrenamiento alternado de una GAN (cont.)" only="jax"}

<!--en:d7e2024d-4-->
[Infraestructura de entrenamiento]{.kicker}

<!--en:c0087243-2-->
En cada minilote se extraen nuevas variables latentes, se ejecuta un paso del crítico y uno del generador, y se suman las pérdidas en el dispositivo:

<!--en:39216bea-->
::: {.slide title="Prueba 1: generador lineal en una gaussiana 2D inclinada"}

<!--en:e3a422f9-->
[Verificación en forma cerrada]{.kicker}

<!--en:1baf7ead-->
Para comprobar cuantitativamente las predicciones teóricas, se generan $1{,}000$ puntos a partir de $x = zA + b$ ($z \sim \mathcal{N}(0, I_2)$), de modo que $p = \mathcal{N}(b, A^\top A)$, y se entrena una única capa lineal $G(z) = zA_q + \mu_q$:

<!--en:4ab4f9f3-->
- **Gaussiana $q$ exacta en forma cerrada:** Como $G$ es lineal, $q = \mathcal{N}(\mu_q, A_q^\top A_q)$ tiene media y covarianza exactas en cada paso de entrenamiento, aunque el entrenamiento nunca evalúa $q(x)$.

<!--en:7761c022-->
- **Necesidad de un crítico no lineal:** Como $\Sigma_p \neq \Sigma_q$, el logaritmo de la razón de densidades verdadero $\lambda(x) = \log(p(x)/q(x))$ es cuadrático en $x$ y exige un crítico MLP de 3 capas con ReLU con fuga ($2 \to 16 \to 16 \to 1$, pendiente $0.2$).

<!--en:0627d10f-->
::: {.slide title="Convergencia al equilibrio en la gaussiana 2D"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:0246a421-->
Entrenar durante $20$ épocas con tamaño del lote $8$ (`lr_D = 0.05`, `lr_G = 0.005` para que el crítico siga su mejor respuesta) lleva ambas pérdidas a sus valores teóricos de equilibrio en menos de $10$ épocas:

<!--en:515b310e-->
- **Niveles de pérdida en equilibrio:** La pérdida del crítico $-V(D)$ asciende a $2\log 2 \approx 1.386$ (predicción aleatoria) y la pérdida del generador se estabiliza en $\log 2 \approx 0.693$.

<!--en:555f43b4-->
- **Ajuste exacto en nats:** La evaluación en forma cerrada de la divergencia KL de gaussianas multivariantes confirma que $D_{\textrm{KL}}(q \,\|\, p)$ cae de $7.5\text{--}7.9$ nats en la inicialización a $0.02\text{--}0.06$ nats:

<!--en:e982d74e-->
::: {.slide title="¿Recupera el crítico entrenado log(p/q)?"}

<!--en:94749d80-->
[Comprobación de la razón de densidades]{.kicker}

<!--en:e9aef6fa-->
Congelar un generador perturbado $q$ ($D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ nats) y entrenar un crítico nuevo con ReLU con fuga durante $2{,}000$ pasos permite comprobar si $D(x)$ recupera el logaritmo de la razón de densidades analítico $\lambda(x) = \log(p(x)/q(x))$:

<!--en:cb51a299-->
- **Alta exactitud donde las muestras se solapan:** En $200$ puntos reales y $200$ generados, $D(x)$ sigue a $\lambda(x)$ con correlación $\approx 0.98$ y varianza explicada $R^2 > 0.90$:

<!--en:a05c970d-->
- **Por qué se aplanan las colas negativas extremas ($\lambda \ll 0$):** La red con ReLU con fuga, lineal por tramos, extrapola de forma lineal y no cuadrática hacia las colas; además, cuando $D(x') \ll 0$, el gradiente de la pérdida logarítmica del crítico $\sigma(D(x')) \approx e^{D(x')}$ se anula.

<!--en:4a7f9131-->
::: {.slide title="Pérdida saturante frente a no saturante desde un inicio lejano"}

<!--en:337d8cee-->
[Ablación controlada]{.kicker}

<!--en:4cf9c11d-->
Desplazar el término constante inicial del generador en $(-6, 6)$ sitúa $q$ a unas $8$ unidades de los datos ($D_{\textrm{KL}}(q \,\|\, p) \approx 345$ nats). Ejecutar tres semillas por variante con minilotes idénticos aísla el efecto del peso del generador:

<!--en:f3f1e1fe-->
- En la época $2$, ambos críticos separan con facilidad las nubes distantes ($D(x') \ll 0$, pérdida del crítico $\approx 0$).

<!--en:0bffb05a-->
- **Generador saturante ($w_{\textrm{sat}} = \sigma(D(x')) \approx 0$):** Se estanca por completo cerca del punto inicial (sigue en $335\text{--}340$ nats tras 20 épocas).

<!--en:4649e9b3-->
- **Generador no saturante ($w_{\textrm{ns}} = \sigma(-D(x')) \approx 1$):** Preserva la pendiente espacial $\nabla_x D(x')$ del crítico con ReLU con fuga y converge a unas pocas centésimas de nat.

<!--en:7891f162-->
::: {.slide title="A mayor escala: GAN con MLP en imágenes de Fashion-MNIST"}

<!--en:70f46527-->
[Síntesis en alta dimensión]{.kicker}

<!--en:1ba5b30c-->
Con $60{,}000$ imágenes de Fashion-MNIST ($28 \times 28 = 784$ píxeles escalados a $[-1, 1]$), se entrenan MLP con ReLU con fuga ($G$: $100 \to 256 \to 512 \to 784$ con $\tanh$; $D$: $784 \to 512 \to 256 \to 1$) durante $20$ épocas (Adam $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$, tamaño del lote $64$):

<!--en:8f3d8f35-->
- **Calidad visual:** El generador MLP captura siluetas reconocibles de prendas (pantalones, camisas, zapatos, bolsos), aunque con texturas granulares porque las capas densas ignoran la localidad espacial 2D.

<!--en:9c52226f-->
- **Brecha persistente respecto al equilibrio:** Tras $20$ épocas, la pérdida del crítico ($\sim 1.05$) sigue por debajo de $2\log 2 \approx 1.39$ y la del generador ($\sim 1.4$) por encima de $\log 2 \approx 0.69$.

<!--en:44c64906-->
- **Ambigüedad diagnóstica:** Sin densidades en forma cerrada, las curvas de pérdida por sí solas no distinguen una generación imperfecta de la memorización del crítico ni de la omisión de clases de prendas.

<!--en:443611b0-->
::: {.slide title="Repaso de conceptos: críticos óptimos y pesos del gradiente"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:c0662d79-->
Comprobación de la comprensión del análisis minimax clásico de las GAN:

<!--en:5b39da61-->
1. **Razón de pesos del gradiente:** Una muestra generada recibe un logit del discriminador $D(x') = -5$. ¿Por qué factor es mayor su peso de gradiente por muestra bajo la pérdida no saturante que bajo la pérdida minimax saturante?

<!--en:503d8f60-->
2. **Interpretación de la pérdida de equilibrio del crítico:** Al final de una ejecución de entrenamiento, la pérdida del discriminador vale $2\log 2 \approx 1.386$. ¿Certifica esto que la distribución del generador $q$ coincide con la distribución de datos $p$?

<!--en:bb3f1034-->
3. **Unidades ocultas saturantes en el crítico:** Si se sustituyen las activaciones ReLU con fuga del crítico por unidades $\tanh$ en el problema gaussiano con inicio lejano, ¿por qué se estanca incluso el generador no saturante?

<!--en:557b98b6-->
**Respuestas:**

<!--en:e9aab23e-->
1. La razón de pesos es $\frac{w_{\textrm{ns}}(x')}{w_{\textrm{sat}}(x')} = \frac{\sigma(-D(x'))}{\sigma(D(x'))}$ $= e^{-D(x')} = e^5 \approx \mathbf{148.4\times}$ (y $e^3 \approx 20.1\times$ en $D(x') = -3$).

<!--en:aa6408b7-->
2. **No.** Todo crítico nulo constante $D(x) = 0$ (p. ej., poco entrenado, inactivo o fuertemente penalizado) alcanza una pérdida de $2\log 2$ sin importar lo lejos que esté $q$ de $p$. Es necesario evaluar directamente las muestras o las distancias de características.

<!--en:8b4e2c35-->
3. El peso no saturante $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ solo cambia la escala del gradiente espacial $\nabla_\theta D(G_\theta(z))$. Si las unidades ocultas internas $\tanh$ del crítico se saturan en $\pm 1$, entonces $\nabla_x D(x') \approx \mathbf{0}$ y $1 \times \mathbf{0} = \mathbf{0}$.

<!--en:bd595cb9-->
::: {.slide title="Resumen: el marco minimax clásico de las GAN"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:b2deb230-->
| Concepto / Componente | Expresión matemática | Equilibrio / Intervalo | Papel práctico y riesgos |

<!--en:a5240a60-->
| **Función de valor minimax** | $V(D) = \mathbb{E}_p[\log\sigma(D(x))] + \mathbb{E}_q[\log\sigma(-D(x'))]$ | $V(D^\star) = -2\log 2 \approx -1.386$ | Entropía cruzada binaria sobre muestras reales y falsas equilibradas |

<!--en:c4d5fb5c-->
| **Logit óptimo del crítico** | $D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$ | $D^\star(x) = 0 \iff q(x) = p(x)$ | Estima el logaritmo de la razón de densidades solo a partir de muestras |

<!--en:254f73a9-->
| **Divergencia poblacional** | $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ | $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ | Se satura en $\log 2$ siempre que los soportes son disjuntos |

<!--en:90e38f4d-->
| **Peso saturante de $G$** | $w_{\textrm{sat}}(x') = \sigma(D(x'))$ | $w_{\textrm{sat}} = \frac{1}{2}$ en $D = 0$ | Decae como $e^{D(x')} \to 0$ cuando $D(x') \ll 0$; se estanca lejos de los datos |

<!--en:28de8998-->
| **Pérdida no saturante de $G$** | $-\mathbb{E}_z[\log\sigma(D(G(z)))]$, $\;w_{\textrm{ns}}(x') = \sigma(-D(x'))$ | Desciende por $2\,D_{\textrm{KL}}(m \,\|\, p)$ en $D^\star$ | Preserva un peso unitario cuando $D(x') \ll 0$; estándar en la práctica |

<!--en:96f1a3b9-->
| **Omisión de modos** | $q$ cubre un subconjunto de modos de $p$ | Cuesta solo $\approx 0.26$ nats por la mitad de $p$ | $\nabla_x D^\star = \mathbf{0}$ en los modos cubiertos no atrae hacia los modos ausentes |
