<!--en:ab23166c-->
# Penalizaciones de gradiente y convergencia

<!--en:a0dadcc0-->
En el experimento con Fashion-MNIST de la :numref:`sec_basic_gan`, ni la pérdida del discriminador ni la del generador se estabilizaron en su valor teórico de equilibrio. ¿El descenso de gradiente alterno converge despacio o puede orbitar indefinidamente alrededor de un equilibrio sin alcanzarlo? Los análisis de divergencia poblacional de la :numref:`sec_basic_gan` a la :numref:`sec_gan_relativistic` caracterizan el objetivo minimax cuando el crítico está en su óptimo exacto $D^\star$, pero en la práctica ambas redes dan pequeños pasos de gradiente simultáneos o alternos, y cada actualización desplaza el objetivo de la otra red.

<!--en:f7e90f73-->
Para analizar directamente la dinámica del entrenamiento por gradiente, :citet:`Mescheder.Geiger.Nowozin.2018` introdujeron la *Dirac-GAN*, un problema mínimo de dos parámetros formado por una distribución de datos de masa puntual, un generador de masa puntual y un crítico lineal. Incluso en este sistema de dos parámetros, el descenso de gradiente sin regularizar no converge, mientras que penalizar la norma al cuadrado del gradiente del crítico respecto a su entrada ($R_1$ y $R_2$) vuelve el equilibrio asintóticamente estable de forma local. Al combinar estas penalizaciones de gradiente centradas en cero con el objetivo de emparejamiento relativista de la :numref:`sec_gan_relativistic`, se obtiene la receta R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` que usaremos en el resto de este capítulo.

<!--en:e7fdb15b-->
## La Dirac-GAN

<!--en:2ab44fb6-->
### Un sistema minimax de dos parámetros

<!--en:81aac297-->
Sea la distribución de datos una masa puntual en el origen, $p = \delta_0$; supongamos que el generador sitúa una masa puntual en $\theta \in \mathbb{R}$, $q_\theta = \delta_\theta$ (de modo que $q_\theta = p$ si y solo si $\theta = 0$), y que el crítico es lineal sin sesgo, $D_\psi(x) = \psi x$. Bajo el objetivo de margen simétrico $V_\ell(D) = \mathbb{E}_{x \sim p}[\ell(D(x))] + \mathbb{E}_{x' \sim q}[\ell(-D(x'))]$ (:numref:`sec_gan_objectives`), ambas esperanzas se reducen a una sola evaluación:

<!--en:46617fa8-->
Tomamos el pago logístico $\ell(t) = \log \sigma(t)$, que satisface $\ell'(t) = \sigma(-t) > 0$ y $\ell''(t) = -\sigma(t)\sigma(-t) < 0$, con $\ell'(0) = \tfrac12$ y $\ell''(0) = -\tfrac14$.

<!--en:377554df-->
Para todo $\theta \neq 0$, los soportes de $p$ y $q_\theta$ son disjuntos: maximizar $V(\theta, \psi)$ respecto a $\psi$ lleva $\psi\theta \to -\infty$, lo que produce la constante $\sup_\psi V(\theta, \psi) = \ell(0)$ para todo $\theta \neq 0$ y proporciona un gradiente nulo respecto a $\theta$.

<!--en:c37801fd-->
### Oscilaciones sin amortiguamiento en tiempo continuo

<!--en:38583078-->
En lugar de resolver $\sup_\psi V(\theta, \psi)$, el entrenamiento por gradiente actualiza $\theta$ y $\psi$ de forma incremental a partir de sus valores actuales. El único punto estacionario de la :eqref:`eq_gan_dirac_value` es el equilibrio $(\theta, \psi) = (0, 0)$. Bajo el flujo de gradiente simultáneo en tiempo continuo ($\dot\theta = -\partial_\theta V$, $\dot\psi = +\partial_\psi V$),

<!--en:7e7cf81a-->
Como el vector de velocidad $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)\,(\psi, -\theta)$ es ortogonal en todo punto al vector de estado $(\theta, \psi)$, la distancia al cuadrado hasta el origen se conserva:

<!--en:c1c55a43-->
Cada trayectoria es una circunferencia cerrada de radio constante alrededor de $(0, 0)$ para cualquier pago $\ell$ estrictamente creciente: el parámetro del generador $\theta$ oscila de un lado a otro de $0$ sin converger nunca.

<!--en:81fa7ba7-->
Al linealizar la :eqref:`eq_gan_dirac_flow` alrededor de $(\theta, \psi) = (0, 0)$ (:numref:`subsec_mdl-ode-linearization`), obtenemos la matriz jacobiana y sus valores propios:

<!--en:92dc98f3-->
Los valores propios puramente imaginarios corresponden a un *centro* lineal (el problema de punto de silla bilineal $\min_\theta \max_\psi \theta\psi$, :citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018`). Observemos que el factor escalar $\ell'(-\psi\theta) = \sigma(D_\psi(\theta)) = w_{\textrm{sat}}$ multiplica ambas componentes a la vez y, por tanto, solo reescala la velocidad angular a lo largo de la circunferencia.

<!--en:35fff7fe-->
### Espirales hacia el exterior y ciclos límite en tiempo discreto

<!--en:7ca86f7c-->
En tiempo discreto, el descenso de gradiente simultáneo con tamaño de paso $h > 0$ actualiza $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$. Como $\mathbf{u}(\theta, \psi) \perp (\theta, \psi)$, el teorema de Pitágoras da:

<!--en:fa5b8075-->
Así, cada paso discreto simultáneo *aumenta* estrictamente la distancia al equilibrio para cualquier $h > 0$, lo que hace que las iteraciones describan una espiral hacia el exterior (ejercicio :exref:`ex_convergence-discrete-simultaneous-update-dirac`).

<!--en:a8f0af25-->
Las actualizaciones de gradiente alternas (actualizar primero $\psi$ y después $\theta$ con el nuevo valor de $\psi$) se comportan algo mejor: cerca de $(0, 0)$, cada semipaso es una cizalladura lineal que conserva el área, de modo que la matriz jacobiana compuesta tiene determinante $1$. Para $h\,\ell'(0) \leq 2$, ambos valores propios se sitúan sobre la circunferencia unitaria :cite:`Mescheder.Geiger.Nowozin.2018`, por lo que las iteraciones alternas orbitan dentro de una banda acotada alrededor del origen sin converger (ejercicio :exref:`ex_convergence-alternating-updates`). Ni la pérdida no saturante del generador (que comparte la misma linealización $J$ en el origen) ni la pérdida de emparejamiento relativista ($\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$, cuyo campo de gradientes es idéntico) alteran estos valores propios locales.

<!--en:b69554aa-->
## Penalizaciones de gradiente centradas en cero

<!--en:72d3a980-->
Para que el equilibrio $(\theta, \psi) = (0, 0)$ sea asintóticamente estable de forma local, debemos desplazar los valores propios de la matriz jacobiana desde el eje imaginario hacia el semiplano izquierdo abierto $\operatorname{Re}(\nu) < 0$. Como el crítico en equilibrio debe ser plano ($\nabla_x D^\star(x) = 0$ cuando $q = p$), penalizar la norma al cuadrado del gradiente del crítico respecto a su entrada añade amortiguamiento al crítico sin desplazar el equilibrio $q = p$.

<!--en:35f868a2-->
:citet:`Mescheder.Geiger.Nowozin.2018` definen las dos *penalizaciones de gradiente centradas en cero* $R_1$ (evaluada en datos reales $x \sim p$) y $R_2$ (evaluada en muestras generadas $x' \sim q$):

<!--en:2892305e-->
con peso de penalización $\gamma > 0$. El crítico maximiza $V_\ell(D) - R_1 - R_2$, mientras que el objetivo del generador permanece sin cambios. Si escribimos $m = (p + q)/2$, su suma es la esperanza de la norma del gradiente al cuadrado bajo la distribución mezcla:

<!--en:6ad8898e-->
### Amortiguamiento de la Dirac-GAN

<!--en:2d68e6af-->
Para el crítico lineal $D_\psi(x) = \psi x$, tenemos $\nabla_x D_\psi(x) = \psi$ en todo punto, de modo que $R_1 = R_2 = \tfrac{\gamma}{2}\psi^2$. Restar $\tfrac{\gamma}{2}\psi^2$ al objetivo del crítico añade un término de amortiguamiento lineal $-\gamma\psi$ a $\dot\psi$ (o $-2\gamma\psi$ si se incluyen tanto $R_1$ como $R_2$):

<!--en:c488a4cc-->
La matriz jacobiana en $(0, 0)$ y sus valores propios pasan a ser:

<!--en:0dffd9df-->
Para todo $\gamma > 0$, ambos valores propios tienen parte real estrictamente negativa ($\operatorname{Re}(\nu_{1,2}) < 0$), por lo que el equilibrio $(0, 0)$ es exponencialmente estable de forma local. El polinomio característico $\nu^2 + \gamma\nu + \ell'(0)^2 = 0$ es idéntico al de un oscilador armónico amortiguado (:numref:`subsec_mdl-ode-linearization`) con tres regímenes:

<!--en:af678754-->
1. *Subamortiguado* ($\gamma < 2\ell'(0)$): valores propios complejos conjugados con parte real $-\gamma/2$; las trayectorias describen una espiral hacia el interior (que convergen con pasos simultáneos de Euler cuando $h < \gamma / \ell'(0)^2$, ejercicio :exref:`ex_convergence-discrete-simultaneous-update-dirac`).

<!--en:68937d32-->
2. *Críticamente amortiguado* ($\gamma = 2\ell'(0)$, es decir, $\gamma = 1$ para la pérdida logística): valor propio real repetido $\nu = -\ell'(0)$, lo que produce el decaimiento no oscilatorio más rápido.

<!--en:2cc32bd2-->
3. *Sobreamortiguado* ($\gamma > 2\ell'(0)$): dos valores propios reales negativos, donde el modo lento $\nu \approx -\ell'(0)^2/\gamma$ decae más despacio a medida que aumenta $\gamma$.

<!--en:8169131c-->
### Retratos de fase

<!--en:91ef77a5-->
Comprobamos estos cuatro regímenes al integrar la :eqref:`eq_gan_dirac_flow` desde $(\theta_0, \psi_0) = (1, 1)$ (radio inicial $\sqrt{2} \approx 1.41$) mediante Runge-Kutta de cuarto orden (`rk4_step`), Euler explícito simultáneo (`euler_step`) y actualizaciones de gradiente alternas (`alt_step`).

<!--en:95e99743-->
Todas las trayectorias parten del punto rojo, $(\theta, \psi) = (1, 1)$, a una distancia $\sqrt 2 \approx 1.41$ del equilibrio señalado por la cruz negra. El panel izquierdo muestra el flujo. El panel central muestra 300 pasos simultáneos y 2000 pasos alternos de tamaño $h = 0.2$. El panel derecho muestra 300 pasos simultáneos del mismo tamaño con la penalización, para $\gamma = 0.3$ en el régimen subamortiguado y para el valor crítico $\gamma = 1$.

<!--en:f405f265-->
Los retratos de fase confirman las cuatro predicciones: el flujo continuo (`RK4`) orbita sobre la circunferencia de radio $1.41$, los pasos simultáneos de Euler trazan una espiral hacia el exterior hasta un radio de $2.87$ tras 300 pasos, los pasos alternos orbitan dentro de $[1.34, 1.42]$ y añadir la penalización centrada en cero lleva los pasos simultáneos de Euler directamente al origen ($6.5 \times 10^{-4}$ con $\gamma = 0.3$ subamortiguado y $7 \times 10^{-12}$ con $\gamma = 1$ críticamente amortiguado).

<!--en:76f9a98c-->
### Convergencia local para redes generales y comparación de penalizaciones

<!--en:ed725751-->
:citet:`Mescheder.Geiger.Nowozin.2018` extendieron este análisis de estabilidad local de la Dirac-GAN de dos parámetros a redes neuronales generales: cerca de un equilibrio donde el generador representa la distribución de datos $p$ y el crítico es plano sobre $\operatorname{supp}(p)$, las actualizaciones de gradiente simultáneas y alternas con $R_1$ o $R_2$ (y una pérdida estrictamente cóncava que satisfaga $\ell'(0) \neq 0, \ell''(0) < 0$) convergen exponencialmente a la variedad de equilibrio, siempre que el crítico tenga capacidad local suficiente para detectar perturbaciones de primer orden del generador (:citet:`Huang.Gokaslan.Kuleshov.ea.2024` establecen un teorema local análogo para el objetivo de emparejamiento relativista).

<!--en:822c60b1-->
Este análisis también explica dos decisiones prácticas de diseño:

<!--en:48cc943c-->
- **Penalizaciones centradas en cero ($R_1, R_2$) frente a centradas en uno (WGAN-GP):** WGAN-GP penaliza $(\|\nabla_x D\| - 1)^2$, lo que obliga al crítico a mantener una pendiente unitaria incluso cuando $q = p$. En la Dirac-GAN con pago lineal $\ell(t) = t$, la penalización centrada en uno impide la convergencia a $\theta = 0$. Para $\gamma \geq 2$, detiene el generador en $|\theta| = \gamma$, donde el gradiente de Wasserstein equilibra la penalización; para valores menores de $\gamma$, el generador sobrepasa este punto y sigue oscilando (ejercicio :exref:`ex_convergence-one-centered-dynamics`).

<!--en:83810c83-->
- **Uso de $R_1$ y $R_2$ frente a $R_1$ solo:** Cerca de $q = p$, $R_1$ y $R_2$ son equivalentes. Sin embargo, lejos del equilibrio, $R_1$ penaliza la pendiente del crítico solo en los puntos de datos reales $x \sim p$ y deja sin restricción su pendiente en los puntos generados $x' \sim q$ (por ejemplo, $D_c(x) = -cx^2$ tiene pendiente nula en $p = \delta_0$, de modo que $R_1 = 0$, lo que permite que $c \to \infty$ y que los gradientes del generador exploten en $x' = 1$; ejercicio :exref:`ex_convergence-one-sided-penalty`). Añadir $R_2$ acota también el gradiente del crítico en las muestras generadas.

<!--en:515a8d1f-->
## Efecto de las penalizaciones de gradiente en la función de valor

<!--en:c04e957e-->
¿Cómo modifican las penalizaciones centradas en cero $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D\|^2]$ la divergencia que minimiza el generador cerca del equilibrio?

<!--en:a0a8be0a-->
### Aproximación cuadrática local y desplazamiento gaussiano

<!--en:fcd9d021-->
Cerca de $q = p$, el crítico óptimo $D$ es pequeño. Al desarrollar $\ell(t) \approx \ell(0) + \ell'(0)t - \tfrac12|\ell''(0)|t^2$ hasta segundo orden en $D$ dentro de $V_\ell(D)$, obtenemos:

<!--en:9622b18f-->
donde $\langle p - q, D \rangle = \mathbb{E}_p[D] - \mathbb{E}_q[D]$. Consideremos dos distribuciones gaussianas de varianza unitaria, $p = \mathcal{N}(0, 1)$ y $q = \mathcal{N}(\mu, 1)$, separadas por un pequeño desplazamiento $\mu$, junto con un crítico lineal $D(x) = cx$. Al orden dominante en $\mu$, tenemos $\langle p - q, D \rangle = -c\mu$, $\int m\,D^2 \approx c^2$ y la penalización $\gamma\int m\,\|\nabla_x D\|^2 = \gamma c^2$. Al maximizar la función cuadrática cóncava $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ respecto a $c$, obtenemos la pendiente óptima $c^\star = -\frac{\ell'(0)\mu}{2(|\ell''(0)| + \gamma)}$ y el valor:

<!--en:5b4ac788-->
Por tanto, la penalización reduce tanto la pendiente del crítico como el valor local en un factor de $1 + 4\gamma$. En $\gamma = 0$, recuperamos $\mu^2/4 \approx 2\,\mathrm{JS}(p, q)$; para valores grandes de $\gamma$, el valor escala como $\mu^2/(16\gamma) = \tfrac{\ell'(0)^2}{4\gamma} W_2(p, q)^2$. A continuación comprobamos esta aproximación en forma cerrada frente al óptimo penalizado exacto calculado mediante el método de Newton sobre una cuadrícula 1D.

<!--en:704835f9-->
Para desplazamientos pequeños ($\mu = 0.2$), la fórmula cuadrática $\mu^2/(4 + 16\gamma)$ coincide con la solución numérica exacta con un margen de error inferior al 1 % para todo $\gamma$.

<!--en:f850962c-->
### Norma dual de Sobolev y filtrado de paso bajo

<!--en:5490029c-->
Para distribuciones generales $p$ y $q$ cerca del equilibrio, al integrar por partes podemos escribir la penalización de gradiente como $\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{L}_m D \rangle$, donde $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$ es el operador laplaciano ponderado por $m$. Al maximizar la aproximación cuadrática local sobre todas las funciones $D$, obtenemos (ejercicio :exref:`ex_convergence-prove-eqref-eq-gan`):

<!--en:ae769464-->
Cuando $\gamma \to 0$, esta expresión se reduce a $\tfrac{\ell'(0)^2}{4|\ell''(0)|} \int (p - q)^2/m \approx 2\,\mathrm{JS}(p, q)$. Cuando $\gamma \to \infty$, se aproxima a un múltiplo del cuadrado de la *norma dual de Sobolev* $\dot H^{-1}(m)$:

<!--en:43a22a09-->
En las regiones donde $m$ es aproximadamente uniforme, $\mathcal{L}_m$ multiplica un modo de Fourier de número de onda $\omega$ por $m\omega^2$, con lo que pondera ese modo por $(|\ell''(0)| + \gamma\omega^2)^{-1}$ en lugar de $|\ell''(0)|^{-1}$. Así, $R_1 + R_2$ actúa como un *filtro de paso bajo* espacial sobre $p - q$ con escala de longitud de corte $\sqrt{\gamma / |\ell''(0)|}$ ($2\sqrt{\gamma}$ para la pérdida logística). Como $\nabla_x D$ tiene unidades de longitud inversa, $\gamma$ tiene unidades de longitud al cuadrado y escala con la resolución y la norma de los datos. Además, $R_1 + R_2$ penaliza $\nabla_x D$ únicamente en el soporte de $m = (p+q)/2$; en el espacio vacío entre soportes disjuntos, el gradiente sigue dependiendo de la suavidad de la red neuronal del crítico (ejercicio :exref:`ex_convergence-penalized-best-response`).

<!--en:4eb8ea01-->
## La receta de R3GAN

<!--en:67f75286-->
R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` combina la pérdida de emparejamiento relativista (`d2l.rpgan_loss_D` y `d2l.rpgan_loss_G` de la :numref:`sec_gan_relativistic`) con ambas penalizaciones de gradiente centradas en cero, $R_1$ y $R_2$.

<!--en:1e671c9a-->
### Implementación de las pérdidas y penalizaciones

<!--en:ce74f528-->
A modo de comparación, también guardamos `gan_loss_D` y `gan_loss_G`, que implementan la pérdida logística clásica del discriminador y la pérdida no saturante del generador de la :numref:`sec_basic_gan` con la misma firma `(critic, real, fake)`.

<!--en:afaabf95-->
La función de penalización devuelve los gradientes al cuadrado respecto a la entrada para cada muestra en ambos lotes, antes del factor $\gamma/2$. Deriva la *suma* de las puntuaciones del crítico respecto al lote de entrada: como cada puntuación depende solo de su propia fila, una sola pasada hacia atrás proporciona el gradiente respecto a la entrada de todas las muestras (la normalización por lotes, que mezcla filas, rompería esta propiedad). El gradiente respecto a la entrada permanece en el grafo de diferenciación automática para que el optimizador pueda derivar la penalización respecto a los parámetros del crítico. Las muestras se mantienen constantes. Esta segunda derivación hace que un paso penalizado del crítico tenga un costo aproximado de dos pasadas hacia atrás.

<!--en:8699414f-->
`create_graph=True` conserva el grafo del gradiente respecto a la entrada para la segunda derivación, y `detach` mantiene constantes las muestras.

<!--en:a6741bf1-->
`jax.grad` aplicado a la suma de las puntuaciones proporciona los gradientes respecto a la entrada; al derivar la penalización respecto al crítico se anida un segundo gradiente alrededor, y `jax.lax.stop_gradient` mantiene constantes las muestras.

<!--en:d053ca34-->
### Los pasos de entrenamiento

<!--en:589072f4-->
Un bucle de entrenamiento alterna un paso de cada jugador. `critic_step` aplica un paso del optimizador sobre la pérdida del crítico más $\gamma/2$ por ambas penalizaciones, con el lote generado fijo, y devuelve la pérdida junto con las medias por lote de los gradientes al cuadrado respecto a la entrada en las muestras reales y generadas ($R_1$ y $R_2$ antes del factor $\gamma/2$), de modo que el bucle pueda registrar la pendiente del crítico. A continuación, `generator_step` da un paso sobre la pérdida del generador frente al crítico actualizado. Las etiquetas opcionales `y` sirven para el crítico condicional de la :numref:`sec_gan_conditional`.

<!--en:240cf81a-->
Las funciones de pérdida son argumentos estáticos de los pasos compilados, por lo que cada par de pérdidas se compila una sola vez, mientras que $\gamma$ se traza y puede cambiar sin recompilar.

<!--en:871700d8-->
### Cobertura de modos en una cuadrícula de 25 gaussianas

<!--en:bf6d0766-->
Para comprobar cómo influyen $R_1 + R_2$ y la ordenación por pares en la cobertura de modos en redes neuronales, entrenamos un generador MLP de 3 capas (espacio latente de 64 dimensiones y dos capas ocultas de 256 unidades ReLU) y un crítico MLP de 3 capas con ReLU con fuga (en inglés, leaky ReLU) sobre una cuadrícula de $5 \times 5$ gaussianas 2D (espaciado $2.0$ y desviación estándar $\sigma = 0.05$). Evaluamos 10 000 muestras generadas mediante cuatro métricas:

<!--en:71d36f1a-->
1. *Modos cubiertos*: número de modos que reciben al menos $1/5$ de una proporción equitativa ($1/25$) de las muestras sobre los modos.

<!--en:d8335a76-->
2. *Fracción sobre los modos*: fracción de muestras situadas a una distancia máxima de $3\sigma = 0.15$ del centro del modo más cercano ($98.9\%$ para la distribución real).

<!--en:a3a2a7d4-->
3. *Distancia media* al centro más cercano ($\approx 0.06$ para la distribución real).

<!--en:3fa0bf75-->
4. *Pendiente del crítico* $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$ en las muestras generadas.

<!--en:5a3e0c32-->
Para evaluar las nubes de puntos generadas frente a los centros de la cuadrícula (`centers`), `mode_stats` asigna cada muestra al centro del modo más cercano y devuelve el recuento de modos cubiertos, la fracción de muestras dentro de $3\sigma$ y la distancia media al centro más cercano:

<!--en:e66879ba-->
`train_grid` alterna `critic_step` y `generator_step` durante 10 000 pasos (tamaño del lote de 1024) con Adam y $\beta_1 = 0$ (siguiendo R3GAN, ya que un momentum de primer momento positivo en un campo vectorial rotacional puede reducir la región de estabilidad) y un decaimiento cosenoidal de la tasa de aprendizaje de $2 \times 10^{-3}$ a $2 \times 10^{-4}$.

<!--en:50f73ea8-->
Ejecutamos un experimento factorial de $2 \times 2$ que cruza los dos objetivos (el clásico no saturante `NS` frente a `pairing`) con $\gamma = 0$ (sin penalización) y $\gamma = 1$ ($R_1 + R_2$), con tres semillas en cada caso, además de una ejecución sobreamortiguada con $\gamma = 10$.

<!--en:a4879047-->
Ahora tabulamos `mode_stats` sobre las 10 000 muestras generadas en cada ejecución junto con la norma al cuadrado final del gradiente del crítico $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$:

<!--en:0056605a-->
Al representar 3000 muestras generadas de la primera ejecución de cada una de las cuatro ramas principales frente a los 25 centros de los modos (`grid`), se aprecia directamente la diferencia en la cobertura de modos:

<!--en:5ab7920e-->
Los resultados aíslan el papel de las penalizaciones de gradiente y el de la pérdida de emparejamiento:

<!--en:cd9d7eeb-->
- **Las penalizaciones de gradiente impulsan la cobertura de modos:** Sin penalizaciones ($\gamma = 0$), los gradientes del crítico siguen siendo pronunciados ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) y la cobertura de modos resulta poco fiable (y desciende a entre 12 y 25 modos según la semilla). Con $R_1 + R_2$ y $\gamma = 1$, los gradientes del crítico se amortiguan en tres órdenes de magnitud ($\sim 10^{-3}$) y todas las ejecuciones cubren los 25 modos tanto con `NS` como con `pairing`.

<!--en:93c0b679-->
- **Sobreamortiguamiento para $\gamma$ grande:** Aumentar $\gamma$ hasta $10$ aplana en exceso el crítico ($\sim 10^{-4}$) y ralentiza la convergencia, de modo que solo entre el 20 % y el 30 % de las muestras caen a menos de $3\sigma$ de un modo tras 10 000 pasos.

<!--en:7b9081cb-->
Por último, al inspeccionar las trazas de los checkpoints vemos por qué conviene interpretar con cautela una curva tranquila de la pérdida del crítico:

<!--en:d6fa9238-->
En las ejecuciones penalizadas, la pérdida del crítico se sitúa cerca de su valor de equilibrio ($2\log 2 \approx 1.39$ para `NS`, $\log 2 \approx 0.69$ para `pairing`) desde el primer checkpoint, incluso cuando solo entre el 1 % y el 3 % de las muestras generadas se encuentran sobre un modo, porque la penalización de gradiente mantiene $D(x)$ pequeño en todas partes. Una pérdida del crítico en equilibrio indica un crítico plano, no necesariamente que el generador haya convergido.

<!--en:30ac03ff-->
## Resumen

<!--en:f3db6f33-->
En la Dirac-GAN de dos parámetros ($p = \delta_0, q_\theta = \delta_\theta, D_\psi(x) = \psi x$), el flujo de gradiente en tiempo continuo orbita en circunferencias de radio constante, los pasos discretos simultáneos trazan una espiral hacia el exterior y los pasos discretos alternos permanecen atrapados en una banda acotada. Al restar las penalizaciones de gradiente centradas en cero $R_1 = \frac{\gamma}{2}\mathbb{E}_p[\|\nabla_x D(x)\|^2]$ y $R_2 = \frac{\gamma}{2}\mathbb{E}_q[\|\nabla_{x'} D(x')\|^2]$, los valores propios de la matriz jacobiana se desplazan al semiplano izquierdo abierto ($\operatorname{Re}(\nu_{1,2}) < 0$) para todo $\gamma > 0$, de modo que el equilibrio resulta exponencialmente estable de forma local. Cerca del equilibrio, $R_1 + R_2$ actúa como un filtro de paso bajo espacial sobre $p - q$ con escala de longitud de corte $2\sqrt{\gamma}$ bajo la pérdida logística, e interpola entre $2\,\mathrm{JS}(p, q)$ a grandes escalas y el cuadrado de la norma dual de Sobolev $\|p - q\|_{\dot H^{-1}(m)}^2$ a escalas finas. Empíricamente, en la cuadrícula de 25 gaussianas, $R_1 + R_2$ con $\gamma = 1$ amortigua la pendiente del crítico en tres órdenes de magnitud y logra una cobertura completa de modos tanto con el objetivo logístico clásico como con el de emparejamiento relativista.

<!--en:2294243a-->
## Ejercicios

<!--en:6e8d31fd-->
1. [code] **Estabilidad en tiempo discreto de la Dirac-GAN.** El descenso de gradiente simultáneo con tamaño de paso $h$ aplica la transformación $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$.
    1. Demuestre que, para $\gamma = 0$, la matriz jacobiana de la actualización discreta en $(0, 0)$ tiene valores propios $1 \pm i\,h\,\ell'(0)$, cuyo módulo es $\sqrt{1 + h^2\ell'(0)^2} > 1$ para todo $h > 0$.
    1. Para $\gamma > 0$, los valores propios son $1 + h\nu_{1,2}$, con $\nu_{1,2}$ dados por la :eqref:`eq_gan_dirac_pen`. Demuestre que, en el régimen subamortiguado $\gamma < 2\ell'(0)$, la actualización discreta es localmente estable ($|1 + h\nu_{1,2}| < 1$) si y solo si $h < \gamma / \ell'(0)^2$.
    1. Compruebe este umbral en $\gamma = 0.3$ ($\ell'(0) = \tfrac12$, umbral $h = 1.2$) ejecutando `trajectory(euler_step, (0.1, 0.1), h, 3000, gamma=0.3)` con $h = 1.1$ y $h = 1.3$.
   :exlabel:`ex_convergence-discrete-simultaneous-update-dirac`

<!--en:1e4201a7-->
1. **Mejor respuesta penalizada en la Dirac-GAN.** Considere $V_\gamma(\theta) = \sup_\psi \{V(\theta, \psi) - \gamma\psi^2\}$ en la Dirac-GAN con $\ell = \log \sigma$.
    1. Demuestre que, para $\theta$ pequeño, la pendiente maximizadora es $\psi^\star \approx -\ell'(0)\theta / (2\gamma)$ y $V_\gamma(\theta) = 2\ell(0) + \frac{\ell'(0)^2}{4\gamma}\theta^2 + O(\theta^4)$, lo que coincide con la :eqref:`eq_gan_sobolev` con $W_2(\delta_0, \delta_\theta) = |\theta|$.
    1. Suponga ahora que $D$ recorre todas las funciones diferenciables penalizadas por $\gamma\int m\,\|\nabla_x D\|^2$. Demuestre que, para masas puntuales $p = \delta_0$ y $q_\theta = \delta_\theta$ ($\theta \neq 0$), $\sup_D \{V_\ell(D) - R_1 - R_2\} = 2\sup_t \ell(t)$ es independiente de $\theta$. ¿Por qué un crítico de red neuronal finita sigue proporcionando un gradiente distinto de cero a través de la brecha?
   :exlabel:`ex_convergence-penalized-best-response`

<!--en:38d187f2-->
1. **Penalización con $R_1$ solo frente a $R_1 + R_2$.** Sean $p = \delta_0$, $q = \delta_1$ y $\ell = \log \sigma$, y considere los críticos cuadráticos $D_c(x) = -cx^2$ ($c \geq 0$).
    1. Evalúe $R_1$ y $R_2$ para $D_c$, y demuestre que $V_\ell(D_c) - R_1$ es estrictamente creciente en $c$, por lo que no tiene ningún maximizador finito.
    1. Demuestre que, con la pérdida no saturante del generador $-\log \sigma(D_c(x'))$, la magnitud del gradiente del generador en $x' = 1$ crece sin cota con $c$, mientras que restar $R_1 + R_2$ produce un maximizador finito $c^\star < 1/(8\gamma)$.
   :exlabel:`ex_convergence-one-sided-penalty`

<!--en:761818a1-->
1. [code] **Actualizaciones alternas en la Dirac-GAN.** ● Las actualizaciones alternas aplican $\psi_{k+1} = \psi_k + h\,u_\psi(\theta_k, \psi_k)$ seguido de $\theta_{k+1} = \theta_k + h\,u_\theta(\theta_k, \psi_{k+1})$.
    1. Linealice la actualización combinada en $(0, 0)$ para $\gamma = 0$ y demuestre que su matriz jacobiana tiene determinante $1$, con valores propios sobre la circunferencia unitaria si y solo si $h\,\ell'(0) \leq 2$.
    1. Ejecute `trajectory(alt_step, (0.1, 0.1), h, 10**5)` con $\gamma = 0$ para $h \in \{0.2, 1, 3, 5\}$, registre los radios mínimo y máximo en los últimos $10^4$ pasos y compárelos con el caso $\gamma = 0.3$ y $h = 0.2$.
   :exlabel:`ex_convergence-alternating-updates`

<!--en:75285a96-->
1. [code] **Valor cuadrático local y filtrado de paso bajo.** ● Escriba $\mathcal{A} = |\ell''(0)|\,m + \gamma\mathcal{L}_m$ con $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$.
    1. Mediante integración por partes, demuestre que

       $$|\ell''(0)|\int m\,D^2 + \gamma\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{A}D \rangle$$

       y deduzca la :eqref:`eq_gan_local_value` maximizando a lo largo de los rayos $t D_0$ y aplicando la desigualdad de Cauchy-Schwarz.
    1. Sean $p = \mathcal{N}(0, 1)$ y $q(x) = p(x)(1 + 0.1\sin(\omega x))$. Con `penalized_value`, calcule la razón entre el valor penalizado para $\gamma \in \{0.01, 0.1, 1\}$ y el valor sin penalizar para $\gamma = 0$ con $\omega \in \{0.5, 2, 8\}$, y compárela con el factor de atenuación de Fourier para $m$ uniforme, $(1 + 4\gamma\omega^2)^{-1}$.
   :exlabel:`ex_convergence-prove-eqref-eq-gan`

<!--en:92f68bc6-->
1. [code] **Dinámica de la penalización centrada en uno en la Dirac-GAN.** ● Considere el pago lineal de WGAN $\ell(t) = t$ ($\ell'(0) = 1$) con la penalización centrada en uno $\frac{\gamma}{2}(|\psi| - 1)^2$ restada del objetivo del crítico.
    1. Demuestre que el campo de gradiente simultáneo nunca se anula para $\psi \neq 0$, y halle las posiciones del generador $\theta$ en las que se anulan sus límites laterales cuando $\psi \to 0^\pm$.
    1. Modifique `dirac_field` para usar la penalización centrada en uno y ejecute `trajectory` desde $(1, 1)$ con $h = 0.01$ durante 40 000 pasos para $\gamma = 1$ y $\gamma = 3$. Compruebe que, con $\gamma = 3$, el generador se detiene en $\theta = 3$.
   :exlabel:`ex_convergence-one-centered-dynamics`

<!--en:7602ff77-->
[Discusiones](https://d2l.discourse.group/t/36811)

<!--en:dab7527a-->
Dinámica de juegos minimax y penalizaciones de gradiente<br>**la Dirac-GAN · campos vectoriales rotacionales · espirales hacia el exterior y ciclos límite · penalizaciones $R_1$ y $R_2$ centradas en cero · filtrado de Sobolev dual · R3GAN**

<!--en:8f508d5d-->
::: {.slide title="Existencia del equilibrio frente a convergencia por gradiente"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:4785a917-->
- **Óptimo estático frente a dinámica acoplada:** En las secciones §{num:sec_basic_gan}-§{num:sec_gan_relativistic} se supuso que $D$ permanece en $D^\star$, pero en la práctica ambos jugadores dan pasos incrementales de gradiente que desplazan el objetivo del otro.

<!--en:9ae46741-->
- **Contraejemplo mínimo (Mescheder et al., 2018):** Incluso en un juego minimax de dos parámetros con un único equilibrio en $(0, 0)$, dar $300$ pasos simultáneos de gradiente ($h = 0.2$) desde $(1, 1)$ **duplica** la distancia a $(0, 0)$ de $1.41$ a $2.87$.

<!--en:60893f85-->
- **Pregunta clave:** ¿Cómo logran las penalizaciones centradas en cero ($R_1, R_2$) que el equilibrio sea exponencialmente estable de forma local?

<!--en:995a545c-->
::: {.slide title="La Dirac-GAN: un sistema minimax de dos parámetros"}

<!--en:501c00ab-->
[Modelo analítico mínimo]{.kicker}

<!--en:f42a6077-->
- **Dos parámetros escalares (Mescheder et al., 2018):** Datos reales $p = \delta_0$, generador $q_\theta = \delta_\theta$ ($q_\theta = p \iff \theta = 0$) y crítico lineal $D_\psi(x) = \psi x$.

<!--en:f22b439f-->
- **Mejor respuesta discontinua:** Para todo $\theta \neq 0$, maximizar respecto a $\psi$ lleva $\psi\theta \to -\infty$ y produce un valor plano $\sup_\psi V(\theta, \psi) = \ell(0)$ con pendiente nula.

<!--en:e5cb70a9-->
::: {.slide title="El flujo de gradiente en tiempo continuo orbita en circunferencias"}

<!--en:0feff368-->
[Campo vectorial rotacional]{.kicker}

<!--en:8ca68fe9-->
- **Conservación exacta del radio:** Como la velocidad $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)(\psi, -\theta)$ es ortogonal a $(\theta, \psi)$, se cumple $\frac{d}{dt}(\theta^2 + \psi^2) = 0$.

<!--en:045b52f0-->
- **Valores propios imaginarios de la matriz jacobiana:** Linealizar en $(0, 0)$ da $J = \left(\begin{smallmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{smallmatrix}\right)$ con valores propios $\nu_{1,2} = \pm i\,\ell'(0)$, un **centro** lineal cuyas trayectorias orbitan indefinidamente en circunferencias.

<!--en:4484cc5c-->
::: {.slide title="Tiempo discreto: espirales hacia el exterior frente a bandas límite"}

<!--en:4b0f8e8a-->
[Riesgos de la discretización]{.kicker}

<!--en:943ae092-->
- **Los pasos simultáneos de Euler trazan una espiral hacia el exterior para todo $h > 0$:** Como $\mathbf{u} \perp (\theta, \psi)$, cada paso aumenta el radio (los valores propios $1 \pm i\,h\,\ell'(0)$ tienen módulo $> 1$).

<!--en:8bbb9d5f-->
- **Los pasos alternos conservan el área:** Componer los semipasos de $\psi$ y $\theta$ produce una matriz de $2 \times 2$ con $\det = 1$, lo que atrapa las iteraciones en una corona circular acotada sin converger.

<!--en:50792677-->
::: {.slide title="Retratos de fase del flujo sin penalizar y penalizado"}

<!--en:7c839ab5-->
[Integración numérica]{.kicker}

<!--en:99917632-->
Integrar la Dirac-GAN desde $(\theta_0, \psi_0) = (1, 1)$ (radio inicial $\sqrt{2} \approx 1.41$) confirma los cuatro regímenes dinámicos:

<!--en:86493375-->
- **Izquierda (`flow`):** La integración continua con RK4 orbita sobre la circunferencia de radio $1.41$.

<!--en:92f2c76a-->
- **Centro (`steps`, $h = 0.2$):** $300$ pasos simultáneos trazan una espiral hacia el exterior hasta un radio de $2.87$, mientras que $2{,}000$ pasos alternos orbitan en $[1.34, 1.42]$.

<!--en:c624dff0-->
- **Derecha (`penalized`, $h = 0.2$):** Añadir una penalización centrada en cero al crítico lleva los pasos simultáneos de Euler directamente a $(0, 0)$ (con radio $6.5 \times 10^{-4}$ en $\gamma = 0.3$ y $7 \times 10^{-12}$ en $\gamma = 1.0$).

<!--en:fee07822-->
::: {.slide title="Penalizaciones de gradiente centradas en cero (R₁ y R₂)"}

<!--en:409a615b-->
[Amortiguamiento del crítico]{.kicker}

<!--en:354c6a88-->
- **¿Por qué penalizar los gradientes respecto a la entrada?** En $q = p$, el crítico óptimo de razón logarítmica $D^\star(x) = \log(p/q) = 0$ es **completamente plano** ($\nabla_x D^\star = \mathbf{0}$), por lo que penalizar $\|\nabla_x D\|^2$ no desplaza el equilibrio $q = p$.

<!--en:954617e6-->
- **Penalización combinada sobre la mezcla:** Maximizar $V_\ell(D) - R_1 - R_2$ resta $R_1 + R_2 = \gamma\,\mathbb{E}_{x \sim m}[\|\nabla_x D(x)\|^2]$.

<!--en:70845e5f-->
::: {.slide title="Valores propios y tres regímenes de amortiguamiento del oscilador"}

<!--en:7f8dad08-->
[Oscilador armónico amortiguado]{.kicker}

<!--en:4d678fa7-->
- **Estabilidad local exponencial para todo $\gamma > 0$:** $\operatorname{Re}(\nu_{1,2}) < 0$ en los tres regímenes del oscilador (subamortiguado $0 < \gamma < 2\ell'(0)$, críticamente amortiguado $\gamma = 2\ell'(0)$ y sobreamortiguado $\gamma > 2\ell'(0)$).

<!--en:8ced3575-->
- **Riesgo de sobreamortiguamiento ($\gamma \gg 1$):** El valor propio lento $\nu_{\textrm{slow}} \approx -\ell'(0)^2/\gamma \to 0$ frena la convergencia del generador cuando $\gamma$ es demasiado grande.

<!--en:8d1e4504-->
::: {.slide title="Convergencia local en redes y diseño de penalizaciones"}

<!--en:8ef87564-->
[Generalización y reglas de diseño]{.kicker}

<!--en:1d878eae-->
- **Convergencia exponencial local (Mescheder et al., 2018):** Cerca de $q_{\theta^\star} = p$, donde $D_{\psi^\star}$ es plano sobre $\operatorname{supp}(p)$, las actualizaciones simultáneas y alternas con $R_1$/$R_2$ convergen exponencialmente.

<!--en:cccd6a7a-->
- **Centradas en cero ($R_1, R_2$) frente a centradas en uno (WGAN-GP):** WGAN-GP impone una pendiente unitaria $\|\nabla_x D\| = 1$ incluso en $q = p$. La Dirac-GAN nunca alcanza entonces el origen: se detiene en $|\theta| = \gamma$ para $\gamma \geq 2$ y oscila para valores menores de $\gamma$.

<!--en:8103b8de-->
- **Por qué $R_1 + R_2$ supera a $R_1$ solo:** Lejos del equilibrio ($p = \delta_0, q = \delta_1$), un crítico cuadrático $D_c(x) = -cx^2$ tiene $R_1 = 0$ en $x = 0$ y permite que $c \to \infty$; añadir $R_2$ acota $c^\star < 1/(8\gamma)$.

<!--en:d901e143-->
::: {.slide title="Efecto de las penalizaciones en la función de valor local"}

<!--en:fc6c1469-->
[Expansión cuadrática y desplazamiento gaussiano]{.kicker}

<!--en:11c219c6-->
¿Cómo modifica la resta de $R_1 + R_2 = \gamma\int m\,\|\nabla_x D\|^2$ la divergencia cerca del equilibrio? Al desarrollar $\ell(t) \approx \ell(0) + \ell'(0)t - \frac{1}{2}|\ell''(0)|t^2$ hasta segundo orden en $D$, se obtiene:

<!--en:29ea9840-->
- **Desplazamiento gaussiano 1D ($p = \mathcal{N}(0, 1)$, $q = \mathcal{N}(\mu, 1)$, crítico lineal $D(x) = cx$):** Para $\mu$ pequeño, maximizar $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$ con la pérdida logística ($\ell'(0) = \frac{1}{2}, |\ell''(0)| = \frac{1}{4}$) reduce tanto la pendiente óptima como el valor local en un factor $1 + 4\gamma$:
  $$c^\star = -\frac{\mu}{1 + 4\gamma}, \qquad V_\gamma(D^\star) - 2\ell(0) \approx \frac{\mu^2}{4 + 16\gamma}$$

<!--en:3ca8effe-->
::: {.slide title="Efecto de las penalizaciones en la función de valor local (comprobación)" layout="tall-output"}

<!--en:fc6c1469-2-->
[Expansión cuadrática y desplazamiento gaussiano]{.kicker}

<!--en:b26d963c-->
Resolución exacta del juego penalizado en una cuadrícula (ascenso de Newton sobre $D$) y comparación con el valor local $\mu^2/(4 + 16\gamma)$ y el valor para $\gamma$ grande $\mu^2/(16\gamma)$:

<!--en:51723cc2-->
::: {.slide title="Norma dual de Sobolev y filtrado espacial de paso bajo"}

<!--en:593d3556-->
[Interpretación multiescala]{.kicker}

<!--en:97b8be21-->
- **Interpolación entre JS y la norma dual de Sobolev:** Con $\mathcal{L}_m D = -\nabla \cdot (m\nabla D)$, el valor local pasa de $2\,\mathrm{JS}(p, q)$ cuando $\gamma \to 0$ a $\frac{\ell'(0)^2}{4\gamma}\|p - q\|_{\dot{H}^{-1}(m)}^2$ cuando $\gamma \to \infty$.

<!--en:882511bf-->
- **Filtro de paso bajo espacial:** Atenúa el número de onda de Fourier $\omega$ por $(|\ell''(0)| + \gamma\omega^2)^{-1}$ por debajo de la escala de longitud de corte $2\sqrt{\gamma}$ ($\gamma$ tiene unidades de **longitud al cuadrado**).

<!--en:d7a3e679-->
::: {.slide title="Implementación de penalizaciones R₁ + R₂ diferenciables"}

<!--en:ee7e92be-->
[Diferenciación automática de orden superior]{.kicker}

<!--en:068e79da-->
Como la puntuación del crítico $D(x_i)$ de cada muestra depende solo de la fila $x_i$ (si se omite la normalización por lotes), derivar la suma $\sum_i D(x_i)$ respecto al lote de entrada $x$ calcula el gradiente respecto a la entrada $\nabla_{x_i} D(x_i)$ de todas las muestras en una sola pasada hacia atrás:

<!--en:725e9360-->
**Costo computacional:** Mantener el gradiente respecto a la entrada en el grafo de diferenciación automática para que el optimizador derive $\|\nabla_x D(x)\|^2$ respecto a los parámetros del crítico hace que cada actualización penalizada del crítico cueste aproximadamente **dos pasadas hacia atrás**.

<!--en:d2f17ffe-->
::: {.slide title="Funciones de paso del crítico y del generador en R3GAN" layout="tight"}

<!--en:d05abed0-->
[Receta de entrenamiento en código]{.kicker}

<!--en:192f1bc6-->
R3GAN (Huang et al., 2024) combina la pérdida de emparejamiento relativista (`rpgan_loss_D`, `rpgan_loss_G`) con $R_1 + R_2$. `critic_step` actualiza `net_D` sobre `loss_D + gamma / 2 * (r1 + r2).mean()` y devuelve las medias por lote sin escalar de $R_1$ y $R_2$ para su registro:

<!--en:1faf0046-->
::: {.slide title="Funciones de paso del crítico y del generador en R3GAN (cont.)" layout="tight"}

<!--en:d05abed0-2-->
[Receta de entrenamiento en código]{.kicker}

<!--en:1db90cfe-->
`generator_step` da un paso sobre la pérdida del generador frente al crítico actual:

<!--en:043c6037-->
::: {.slide title="Benchmark de cobertura de modos: 25 gaussianas en una cuadrícula de 5×5"}

<!--en:5e7332f1-->
[Diseño experimental]{.kicker}

<!--en:72c9740d-->
- **Cuadrícula de $5 \times 5$ gaussianas (espaciado $2.0, \sigma = 0.05$):** Generador MLP ReLU de 3 capas ($64 \to 256 \to 256 \to 2$) y crítico con ReLU con fuga entrenados durante $10{,}000$ pasos con Adam **$\beta_1 = 0, \beta_2 = 0.99$**.

<!--en:e5d93ca4-->
- **Diseño factorial de $2 \times 2$ (3 semillas por rama):** Cruza el objetivo (`NS` frente a `pairing`) con la penalización ($\gamma = 0$ frente a $\gamma = 1$), más un control sobreamortiguado con $\gamma = 10$.

<!--en:5302c065-->
- **Cuatro métricas cuantitativas:** Modos cubiertos (de $25$), fracción sobre los modos (dentro de $3\sigma = 0.15$), distancia media al centro más cercano y pendiente del crítico $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$.

<!--en:14467407-->
::: {.slide title="Resultados en 25 gaussianas: las penalizaciones impulsan la cobertura" layout="code"}

<!--en:c0b0d553-->
[Comparación cuantitativa]{.kicker}

<!--en:b3c4d662-->
La evaluación de $10{,}000$ muestras en el paso $10{,}000$ aísla el papel de cada componente:

<!--en:e89e817b-->
- **Las penalizaciones de gradiente ($R_1 + R_2$ con $\gamma = 1$) impulsan la cobertura de modos:** Sin penalizaciones ($\gamma = 0$), los gradientes del crítico siguen siendo pronunciados ($\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$) y la cobertura de modos es poco fiable ($12\text{--}25$ modos). Con $\gamma = 1$, la pendiente del crítico cae en tres órdenes de magnitud ($\sim 10^{-3}$) y **todas las ejecuciones cubren los $25$ modos** tanto con `NS` como con `pairing`.

<!--en:9c10ac9f-->
::: {.slide title="Visualización de la cobertura de modos y del sobreamortiguamiento"}

<!--en:b71a2f41-->
[Distribuciones espaciales]{.kicker}

<!--en:68eac498-->
- **Con penalización frente a sin penalización:** Ambas ramas con $\gamma = 1$ (`NS + R1 + R2` y `pairing + R1 + R2`) pueblan los $25$ centros de la cuadrícula, mientras que las ejecuciones sin penalización pierden modos o dejan agrupaciones desiguales.

<!--en:1293cab6-->
- **Por qué hay filamentos entre modos vecinos:** Un generador ReLU continuo lleva el espacio latente gaussiano conexo $\mathcal{N}(0, I_{64})$ a una superficie conexa, lo que deja puentes delgados entre los modos.

<!--en:e165e485-->
- **Sobreamortiguamiento ($\gamma = 10$):** Aplanar en exceso el crítico ($\mathbb{E}_q\|\nabla_x D\|^2 \sim 10^{-4}$) ralentiza la convergencia, de modo que solo el $20\text{--}30\%$ de las muestras queda dentro de $3\sigma$ de un modo tras $10{,}000$ pasos.

<!--en:7797546c-->
::: {.slide title="Trampa diagnóstica: unas pérdidas tranquilas no garantizan nada" layout="tall-output"}

<!--en:531426db-->
[Riesgo en la monitorización]{.kicker}

<!--en:e6a19a5a-->
La comparación entre la fracción de muestras sobre los modos y la pérdida del crítico en los $8$ checkpoints (cada $1{,}250$ pasos) revela un riesgo crítico en la monitorización:

<!--en:e67e6383-->
**Por qué una pérdida del crítico en equilibrio no garantiza la convergencia:** En todas las ejecuciones penalizadas, la pérdida del crítico permanece en su valor exacto de equilibrio ($2\log 2 \approx 1.39$ para `NS`; $\log 2 \approx 0.69$ para `pairing`) desde el primer checkpoint en el paso $1{,}250$, cuando solo el **$1\text{--}3\%$** de las muestras generadas se encuentra sobre un modo. Como $R_1 + R_2$ obliga a $D(x)$ a permanecer casi plano en todas partes, una pérdida del crítico en equilibrio solo confirma que el crítico está amortiguado, nunca que $q$ coincida con $p$.

<!--en:2df0d67b-->
::: {.slide title="Repaso de conceptos: dinámica minimax y penalizaciones"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:5cfed2a1-->
Comprobar la comprensión de la dinámica rotacional minimax y las penalizaciones de gradiente centradas en cero:

<!--en:c1fb0c56-->
1. **Umbral de estabilidad de Euler discreto:** En la Dirac-GAN penalizada con pérdida logística ($\ell'(0) = \frac{1}{2}$), los valores propios de la matriz jacobiana continua son $\nu_{1,2} = -\frac{\gamma}{2} \pm i\sqrt{\ell'(0)^2 - \gamma^2/4}$ en el régimen subamortiguado $\gamma < 1$. ¿Cuál es el tamaño de paso máximo $h$ para el que convergen los pasos simultáneos discretos de Euler ($|1 + h\nu_{1,2}| < 1$), y cuál es su valor numérico en $\gamma = 0.3$?

<!--en:28d5853c-->
2. **Desplazamiento gaussiano penalizado:** Para $p = \mathcal{N}(0, 1)$ y $q = \mathcal{N}(\mu, 1)$ con un desplazamiento pequeño $\mu = 0.2$ bajo la pérdida logística, ¿en qué factor reduce $\gamma = 1$ la pendiente óptima $c^\star$ del crítico lineal respecto a $\gamma = 0$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:dc114740-->
1. Como $\nu_1 \nu_2 = |\nu|^2 = \ell'(0)^2$ y $2\operatorname{Re}(\nu) = -\gamma$, se cumple $|1 + h\nu|^2 = 1 - h\gamma + h^2\ell'(0)^2 < 1$ $\iff$ $h < \frac{\gamma}{\ell'(0)^2} = \mathbf{4\gamma}$. En $\gamma = 0.3$, los pasos simultáneos de Euler convergen para **$h < 1.2$**.

<!--en:17ba2658-->
2. Como $c^\star = -\frac{\mu}{1 + 4\gamma}$, fijar $\gamma = 1$ reduce tanto la pendiente del crítico como el valor cuadrático local $\frac{\mu^2}{4 + 16\gamma}$ en un factor de $1 + 4(1) = \mathbf{5\times}$.

<!--en:3923d6bc-->
::: {.slide title="Repaso de conceptos: dinámica minimax y penalizaciones (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:56978812-->
3. **Emparejamiento en la Dirac-GAN:** ¿Cambia el campo vectorial de la Dirac-GAN sin penalización al sustituir la pérdida logística por muestra individual por la pérdida de emparejamiento relativista $\ell(D_\psi(0) - D_\psi(\theta))$?

<!--en:23db34b8-->
**Respuesta:**

<!--en:4a9026d1-->
3. **No.** Como $D_\psi(0) = 0$, el objetivo de emparejamiento $\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$ solo difiere del objetivo por muestra individual $\ell(0) + \ell(-\psi\theta)$ en la constante $\ell(0)$, por lo que produce exactamente el mismo campo vectorial rotacional.

<!--en:4b595563-->
::: {.slide title="Resumen: dinámica, penalizaciones de gradiente y R3GAN"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:25042699-->
| Régimen dinámico / mecanismo | Forma matemática | Valores propios de la matriz jacobiana / valor | Comportamiento de entrenamiento y papel práctico |

<!--en:fb30d42d-->
| **Flujo de Dirac-GAN sin penalización** | $\dot{\theta} = \psi\ell'(-\psi\theta)$, $\dot{\psi} = -\theta\ell'(-\psi\theta)$ | $\nu_{1,2} = \pm i\,\ell'(0)$ (centro lineal) | $\frac{d}{dt}(\theta^2 + \psi^2) = 0$; orbita en circunferencias de radio constante |

<!--en:d94ca99e-->
| **Pasos simultáneos discretos** | $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ | $1 \pm i\,h\,\ell'(0)$ ($|\lambda| = \sqrt{1 + h^2\ell'(0)^2} > 1$) | Forma una espiral hacia el exterior para todo tamaño de paso $h > 0$ |

<!--en:96136fd7-->
| **Pasos alternos discretos** | Semipaso del crítico $\to$ semipaso del generador | $\det = 1$; en la circunferencia unitaria para $h\ell'(0) \le 2$ | Cizalladuras que conservan el área; orbita en una banda acotada |

<!--en:3a4d613b-->
| **Penalizaciones centradas en cero ($R_1, R_2$)** | $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D(x)\|^2]$ | $\nu_{1,2} = -\frac{\gamma}{2} \pm \sqrt{\frac{\gamma^2}{4} - \ell'(0)^2}$ ($\operatorname{Re} < 0$) | Convergencia local exponencial para todo $\gamma > 0$ |

<!--en:ca520296-->
| **Valor penalizado local** | $\frac{\ell'(0)^2}{4}\langle p - q, (|\ell''(0)|m + \gamma\mathcal{L}_m)^{-1}(p - q)\rangle$ | Reduce el desplazamiento gaussiano en un factor de $1 + 4\gamma$ | Filtrado de paso bajo de $p - q$ por debajo de la escala de corte $2\sqrt{\gamma}$ ($\dot{H}^{-1}(m)$) |

<!--en:d5b411bc-->
| **Receta de R3GAN** | $\operatorname{softplus}(D(x') - D(x)) + \frac{\gamma}{2}(R_1 + R_2)$ | Combinada con Adam $\beta_1 = 0$ y sin BatchNorm | Amortigua la pendiente del crítico $1000\times$; cubre los $25$ modos |
