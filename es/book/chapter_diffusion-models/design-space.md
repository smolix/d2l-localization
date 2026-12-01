<!--en:846cfc4f-->
# Verosimilitud, ponderación y espacio de diseño

<!--en:1251f191-->
En las secciones anteriores entrenamos modelos de difusión y de flow matching mediante el error cuadrático sin ponderar sobre valores objetivo de ruido o velocidad, y los evaluamos a partir de sus muestras. A diferencia de los modelos adversarios del :numref:`chap_gans`, los modelos de difusión también asignan densidades de probabilidad a los puntos de datos: :citet:`sohl2015deep` y :citet:`ho2020denoising` demostraron que la cadena de Markov inversa define un modelo de variables latentes cuya cota inferior de la evidencia (en inglés, evidence lower bound, ELBO) se descompone en una suma ponderada de regresiones de predicción del ruido a lo largo de los distintos niveles de ruido, mientras que la ecuación diferencial ordinaria (ODE) de flujo de probabilidad define una log-verosimilitud exacta mediante la fórmula instantánea de cambio de variables :cite:`song2021score`.

<!--en:f1341191-->
Además, :citet:`Kingma.Salimans.Poole.ea.2021` y :citet:`Kingma.Gao.2023` mostraron que, expresados en función del logaritmo de la relación señal-ruido (en inglés, signal-to-noise ratio, SNR) $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$, todos los objetivos estándar de difusión y de flow matching se reducen a la misma integral del error de predicción del ruido ponderada por una función $w(\lambda)$. Junto a esta ponderación de la pérdida, :citet:`Karras.Aittala.Aila.ea.2022` (EDM) identificaron el precondicionamiento de entrada y salida y la distribución de niveles de ruido durante el entrenamiento como ejes de diseño independientes. En esta sección deducimos la ELBO discreta y continua, comparamos verosimilitudes exactas de flujo y cotas en la mezcla de tres modos, unificamos los objetivos publicados mediante sus ponderaciones implícitas $w(\lambda)$ en log-SNR y ejecutamos un estudio de ablación controlado de un solo factor en Fashion-MNIST.

<!--en:f4fd67ad-->
## La cota de verosimilitud

<!--en:a0d2ecd0-->
Escribamos primero la cadena de la :numref:`sec_diffusion-gaussian-paths` como un modelo generativo y acotemos su verosimilitud; la regresión del ruido aparecerá entonces por sí sola.

<!--en:d5fa52ba-->
### La cadena como modelo de variables latentes

<!--en:ed2f0518-->
El paso $k$ de la cadena directa contrae el punto actual y añade ruido, $\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol\epsilon_k$, y los pasos se componen en una sola realización aleatoria gaussiana, $\mathbf{x}_k = \alpha_k \mathbf{x}_0 + \sigma_k \boldsymbol\epsilon$ con $\alpha_k^2 = \prod_{j \le k}(1 - \beta_j)$ y $\sigma_k^2 = 1 - \alpha_k^2$: la trayectoria VP en los instantes $t_k = k/T$. Denotamos por $q$ las distribuciones de esta cadena directa. El modelo generativo la recorre en sentido inverso mediante pasos gaussianos aprendidos,

<!--en:6ea44d1c-->
con $p(\mathbf{x}_T) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, una media $\boldsymbol\mu_{\boldsymbol\theta}$ calculada por una red y varianzas fijas $\nu_k$ ($\sigma_k$ sigue siendo la escala de ruido de la trayectoria).

<!--en:dfe8309f-->
La densidad de $\mathbf{x}_0$ es esta distribución conjunta integrada sobre las variables latentes $\mathbf{x}_{1:T}$, una integral sobre $T$ copias del espacio de datos que no podemos calcular. Cualquier distribución $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)$ sobre las variables latentes la convierte en una esperanza, $p_{\boldsymbol\theta}(\mathbf{x}_0) = \mathbb{E}_{q}\big[p_{\boldsymbol\theta}(\mathbf{x}_{0:T}) / q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big]$, y como el logaritmo es cóncavo, el logaritmo de un promedio es al menos el promedio de los logaritmos (desigualdad de Jensen). Para la log-verosimilitud negativa, esto proporciona una cota superior,

<!--en:c5e598b9-->
Esta es la *cota inferior de la evidencia* (ELBO) de la inferencia variacional (:numref:`sec_mdl-latent-em-elbo`) con el signo invertido. En la mayoría de los modelos de variables latentes hay que aprender $q$ para que se aproxime a la distribución a posteriori verdadera; aquí la cadena directa la proporciona sin necesidad de aprender nada en ella. La brecha de la desigualdad es $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$, de modo que la cota es ajustada cuando la cadena inversa aprendida, dado $\mathbf{x}_0$, recorre en sentido contrario la cadena directa. Promediada sobre los datos, la cota es al menos la entropía cruzada $\mathbb{E}_{p}[-\log p_{\boldsymbol\theta}(\mathbf{x}_0)] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$, por lo que un modelo que omita un modo paga una penalización en cada punto de dicho modo.

<!--en:db15ae47-->
Para comparar las dos cadenas sustituimos sus factorizaciones, el producto anterior para $p_{\boldsymbol\theta}$ y $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) = \prod_k q(\mathbf{x}_k \mid \mathbf{x}_{k-1})$, lo que descompone la cota en un término por paso:

<!--en:3e30ae1d-->
El $k$-ésimo término aún no se puede leer como una divergencia, ya que el paso aprendido va de $\mathbf{x}_k$ a $\mathbf{x}_{k-1}$ y el paso directo en sentido contrario. La regla de Bayes invierte el paso directo. Por la propiedad de Markov, no cambia al condicionar también respecto a $\mathbf{x}_0$, y entonces

<!--en:9e32b743-->
Al sustituir para $k \ge 2$, los cocientes de marginales forman un producto telescópico, $\prod_{k=2}^{T} q(\mathbf{x}_{k-1} \mid \mathbf{x}_0) / q(\mathbf{x}_k \mid \mathbf{x}_0) = q(\mathbf{x}_1 \mid \mathbf{x}_0) / q(\mathbf{x}_T \mid \mathbf{x}_0)$, y el numerador cancela el paso directo sobrante en $k = 1$. Cada logaritmo restante es, en esperanza, una divergencia:

<!--en:f21b9390-->
El *término de la distribución a priori* $L_T$ comprueba que la cadena termine en la gaussiana de la que parte el muestreador; los *términos de eliminación de ruido* $L_{k-1}$ comparan cada paso aprendido con la *distribución a posteriori del proceso directo*, es decir, la inversión del paso $k$ para un punto limpio conocido; y el *término de reconstrucción* $L_0$ evalúa el último paso. Condicionar respecto a $\mathbf{x}_0$ permite calcular la distribución a posteriori del proceso directo: al ser el producto de dos gaussianas en $\mathbf{x}_{k-1}$, el paso directo y $q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$, resulta gaussiana (en el ejercicio :exref:`ex_design-space-forward-posterior` se completa el cuadrado),

<!--en:8a58f511-->
La media es un promedio ponderado de dónde sitúan $\mathbf{x}_{k-1}$ el punto limpio y el punto con ruido, y la varianza es menor que la $\beta_k$ del paso directo: conocer ambos extremos acota el punto intermedio.

<!--en:c88c9d42-->
Tanto el término de la distribución a priori como los de eliminación de ruido comparan gaussianas, por lo que una sola fórmula los evalúa. Para gaussianas isotrópicas en $d$ dimensiones,

<!--en:22acdd36-->
un caso particular de la fórmula de la :numref:`subsec_gan_fit`. La primera parte penaliza una varianza incorrecta y la segunda, una media incorrecta, medida en unidades de la segunda varianza.

<!--en:583b8091-->
¿Qué tamaño tiene cada término? El caso más pequeño se puede resolver a mano. Tomemos una sola coordenada, datos extraídos de $\mathcal{N}(0, 1)$, una cadena de $T = 2$ pasos con $\beta_1 = \beta_2 = \tfrac12$, de modo que $\alpha_1^2 = \tfrac12$ y $\alpha_2^2 = \tfrac14$, y las mejores medias aprendidas posibles. El término de la distribución a priori compara el extremo de la cadena $\mathcal{N}(\alpha_2 x_0, \tfrac34)$ con $\mathcal{N}(0, 1)$ y vale $x_0^2/8 + 0.019$, o $0.144$ en promedio: dos pasos grandes dejan buena parte de $x_0$ sin borrar. La distribución a posteriori del proceso directo del segundo paso tiene media $\tfrac{\sqrt 2}{3}(x_0 + x_2)$ y varianza $\tilde\beta_2 = \tfrac13$, y el mejor paso aprendido sustituye $x_0$ en esa media por su mejor estimación a partir de $x_2$, que aún conserva una incertidumbre de varianza $\tfrac34$. Con $\nu_k = \beta_k$, la propia varianza del paso directo, la cota esperada es

<!--en:38306be6-->
la log-verosimilitud negativa exacta de $\mathcal{N}(0, 1)$: para datos gaussianos y estas varianzas, dos pasos bastan para que la cota sea exacta. El término de reconstrucción es el más fácil de comprobar. Dado $x_1$, el punto limpio aún conserva una incertidumbre de varianza $\tfrac12$, que coincide exactamente con $\nu_1$, por lo que $L_0 = \tfrac12 \log(2\pi \cdot \tfrac12) + \tfrac12 = 1.072$. Si usamos $\nu_2 = \tilde\beta_2$ en su lugar, $L_1$ aumenta a $0.25$ y la cota a $1.466$. Conviene recordar el motivo: la distribución a posteriori del proceso directo conoce $x_0$, por lo que su varianza es pequeña; el paso aprendido desde $x_2$ no lo conoce, y su varianza también debe incluir esa incertidumbre. Con $T = 1000$, el término de la distribución a priori es casi nulo, cada paso es pequeño y los términos de eliminación de ruido concentran la señal de entrenamiento.

<!--en:a64206d7-->
### De la cota a la regresión ponderada

<!--en:6fe9c849-->
Cada término de eliminación de ruido compara dos gaussianas cuyas varianzas no dependen de la red, de modo que, por la :eqref:`eq_diffusion-gauss-kl`, solo la distancia entre las medias depende de $\boldsymbol\theta$:

<!--en:f9421773-->
donde la constante se anula para $\nu_k = \tilde\beta_k$: cada paso pide a la red la media de la distribución a posteriori del proceso directo.

<!--en:87610964-->
La red no tiene por qué producir esa media directamente. Al sustituir $\mathbf{x}_0 = (\mathbf{x}_k - \sigma_k \boldsymbol\epsilon)/\alpha_k$ en la :eqref:`eq_diffusion-posterior` y usar $\sigma_k^2 = \beta_k + (1 - \beta_k)\sigma_{k-1}^2$, los coeficientes de $\mathbf{x}_k$ se combinan en $1/\sqrt{1 - \beta_k}$ y la media se convierte en

<!--en:09f5e99e-->
Una red que recibe $\mathbf{x}_k$ y $k$ conoce todo aquí salvo $\boldsymbol\epsilon$, por lo que hacemos que prediga el ruido y forme su media de la misma manera,

<!--en:f6c18877-->
y la diferencia entre ambas medias es un múltiplo del error en el ruido:

<!--en:773c3093-->
Cada término de la cota es la regresión del ruido de la :numref:`sec_diffusion-gaussian-paths` en un nivel dado, multiplicada por un peso que, para $\nu_k = \tilde\beta_k$, vale $\beta_k / (2(1 - \beta_k)\sigma_{k-1}^2)$. A lo largo del paso $k$, la relación señal-ruido $\alpha_k^2/\sigma_k^2$ disminuye en un factor $\sigma_k^2 / ((1 - \beta_k)\sigma_{k-1}^2) = 1 + \beta_k/((1 - \beta_k)\sigma_{k-1}^2)$, así que con $\lambda_k = \log(\alpha_k^2/\sigma_k^2)$ el peso es

<!--en:72a3a39d-->
La cota pondera cada paso según cuánto reduce el log-SNR. La celda imprime ambos pesos a lo largo de nuestra cadena VP ($T = 1000$), junto con la mitad del paso de log-SNR.

<!--en:70dfbb6d-->
Cuando los pasos son pequeños, el peso para $\nu_k = \tilde\beta_k$ coincide con la mitad del paso de log-SNR, y el peso para $\nu_k = \beta_k$ solo difiere de él al principio. Ambos alcanzan sus mayores valores en los primeros pasos, donde el log-SNR cae más rápido: el doble de los semipasos impresos da $0.78$ en $k = 2$ y $0.157$ en $k = 10$. Ninguna cuadrícula de pasos temporales iguales escapa a esto. Incluso un $\beta$ constante reduce el log-SNR en al menos $\log(k/(k-1))$ en el paso $k$, lo que supone $\log 2 \approx 0.69$ en $k = 2$ y $\log(10/9) \approx 0.105$ en $k = 10$; nuestro $\beta$ crece a lo largo de la cadena, por lo que los primeros pasos caen aún más. Pasadas las primeras decenas de pasos, ambos pesos se mantienen cerca de $0.01$ o por debajo. La pérdida simple de la :numref:`sec_diffusion-gaussian-paths`,

<!--en:886be93e-->
con $k$ uniforme en $\{1, \ldots, T\}$, fija todos los pesos en uno y resta importancia a los pasos con menos ruido en comparación con la cota. :citet:`ho2020denoising` observaron que, sin embargo, produce mejores muestras. Esos pasos contienen los detalles más finos de una imagen (:numref:`subsec_diffusion-design-space-scales`), que la verosimilitud contabiliza por completo pero que apenas se perciben a simple vista.

<!--en:e9ed5cb8-->
A medida que los pasos se reducen, la suma ponderada se convierte en una integral sobre el log-SNR,

<!--en:e2b46504-->
donde $\mathbf{x}_\lambda$ es el punto de la trayectoria con log-SNR $\lambda$ :cite:`Kingma.Salimans.Poole.ea.2021`, desde $\lambda_{\max}$ en el nivel de ruido más bajo hasta $\lambda_{\min}$ al final de la trayectoria. En otras palabras, la cota es el error del ruido integrado sobre el log-SNR con peso uno, más los dos términos extremos. El límite requiere pasos pequeños en $\lambda$, algo de lo que carece la cuadrícula de la cadena cerca de los datos: del primer paso al segundo, el log-SNR cae en más de $\log 2$, sea cual sea $T$. Allí la cota de la cadena resulta holgada (ejercicio :exref:`ex_design-space-weights-of-the-bound`).

<!--en:12482cc8-->
### Un valor numérico para la mezcla

<!--en:63ba440e-->
Dos magnitudes miden la verosimilitud de una red entrenada. La cota de la :eqref:`eq_diffusion-elbo-continuous` corresponde al proceso inverso estocástico. La ODE de flujo de probabilidad de la :numref:`sec_diffusion-integration` es una aplicación determinista del ruido a los datos, y su densidad se obtiene mediante un cambio de variables. Para el campo exacto ambas coinciden; para una red entrenada no tienen por qué hacerlo. Entrenamos un predictor de ruido en la trayectoria VP con la receta de la mezcla de la :numref:`sec_diffusion-gaussian-paths` durante $20{,}000$ pasos.

<!--en:225f161a-->
A lo largo de una trayectoria de $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$, la log-densidad cambia a una tasa de $-\nabla \cdot \mathbf{u}_t$: donde el flujo separa los puntos, la densidad se diluye. Este es el cambio de variables instantáneo de la :numref:`sec_mdl-continuous-normalizing-flows`. Al integrar desde un punto de datos en un instante pequeño $t_{\min}$ hasta $t = 1$, donde la densidad es una gaussiana estándar, obtenemos

<!--en:d39b2bd2-->
`pf_nll` integra conjuntamente el punto y su divergencia acumulada en 100 pasos que se concentran cerca de los datos, donde el campo cambia más rápido. Emplea el método clásico de Runge-Kutta de cuarto orden (:numref:`sec_mdl-euler-runge-kutta`), emparentado con el método de Heun de la :numref:`sec_diffusion-samplers`, que evalúa el campo cuatro veces por paso. La velocidad proviene de la predicción del ruido mediante las conversiones de la :numref:`sec_diffusion-gaussian-paths`. La divergencia es la traza de la matriz jacobiana de $2 \times 2$, es decir, una derivada en modo directo por coordenada; en $d$ dimensiones esto supone $d$ derivadas por evaluación, motivo por el cual una imagen requiere una estimación más barata (ejercicio :exref:`ex_design-space-hutchinson`). Partimos de $t_{\min} = 0.001$, donde el ruido es aproximadamente un $1\%$ de la señal, y tomamos como referencia la predicción del ruido exacta de la mezcla.

<!--en:3835c530-->
A continuación extraemos 20 000 puntos de prueba de `mix`, ejecutamos `pf_nll` sobre los primeros 4000 con el predictor de ruido exacto `eps_exact` y con la red entrenada `ema`, y comparamos sus log-verosimilitudes negativas de flujo de probabilidad con el valor verdadero `-mix.log_prob(test)`:

<!--en:735e69e5-->
El flujo del campo exacto reproduce los 2.5 nats verdaderos por punto con unos cuatro decimales de precisión, lo que valida el integrador. La log-verosimilitud negativa de la red entrenada se sitúa a unas pocas milésimas de nat de ese valor, una diferencia pareada con un error estándar de alrededor de una milésima. La red ha aprendido la densidad, no solo a muestrear de ella.

<!--en:57f2db83-->
La cota necesita sus dos términos extremos. El término de la distribución a priori es de unos $\tfrac12 \alpha_1^2 \|\mathbf{x}_0\|^2 \approx 2 \cdot 10^{-4}$ nats. El último paso produce una gaussiana centrada en $\hat{\mathbf{x}}_0$ con la varianza $e^{-\lambda_{\max}} = \sigma^2/\alpha^2$ del nivel de ruido más bajo y, dado que $\mathbf{x}_0 - \hat{\mathbf{x}}_0 = (\sigma/\alpha)(\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)$,

<!--en:6354cc87-->
Podemos predecir este reparto antes de que la celda lo imprima. En dos dimensiones y con un nivel de ruido de $0.01$, la primera parte vale alrededor de $-7.3$ nats, el log-normalizador de una gaussiana muy estrecha. La segunda vale cerca de $1$, la mitad del error cuadrático esperado de una red que no puede distinguir un ruido tan pequeño de la propia variación de los datos, de modo que $L_0 \approx -6.3$. Si la cota completa está cerca de 2.5 nats, la integral por sí sola debe rondar $2.5 + 6.3 \approx 8.8$ nats. Ninguna de las dos partes es una verosimilitud; solo su suma acota una.

<!--en:647d8fe1-->
`bound` estima la integral por Monte Carlo, con $\lambda$ uniforme y estratificado. Determinar la cota con una precisión de $0.01$ nats requiere unos cuantos millones de evaluaciones de la red. La diferencia entre dos predictores exige muchas menos cuando ambos ven los mismos puntos, niveles y ruido, ya que la mayor parte del ruido de Monte Carlo resulta común a ambos y se cancela (:numref:`subsec_mdl-paired-comparisons`); por ello, `bound` evalúa una lista de predictores sobre realizaciones aleatorias compartidas.

<!--en:872fd08e-->
La celda confirma la predicción: una integral de unos 8.75 nats y términos extremos de alrededor de $-6.3$. Para el campo exacto, la cota menos la log-verosimilitud negativa verdadera, pareada punto a punto sobre los 20 000 puntos de prueba, es cero dentro de su error estándar de $0.015$, de modo que con el mejor predictor posible la cota continua no muestra brecha alguna con esa precisión. La cota de la red se sitúa aproximadamente media centésima de nat por encima de la del campo exacto, una diferencia pareada resuelta con una precisión de media milésima. Ambas medidas coinciden: en la mezcla, esta red se encuentra a menos de media centésima de nat de la máxima verosimilitud.

<!--en:54f9595e-->
### La pérdida simple frente a la cota

<!--en:2d5f8698-->
Ese resultado aún no responde a la pregunta inicial. Cuando sobra capacidad, toda ponderación que cubra todos los niveles tiene el mismo minimizador, la predicción exacta del ruido, por lo que cualquiera de ellas llegaría igual de cerca. La ponderación solo puede importar cuando la red es demasiado pequeña para ser exacta en todas partes; entonces decide dónde se concentra el error. Entrenamos, por tanto, predictores de ruido con dos ponderaciones, la pérdida simple y la de la propia cota ($\lambda$ uniforme, que `bound_loss` extrae mediante `time_at`), a anchura completa y con 32 unidades ocultas, con dos semillas en cada caso. Cada uno de los ocho modelos recibe 10 000 pasos, la mitad del presupuesto del modelo anterior, para mantener el experimento asequible. Antes de ver el resultado podemos anticiparlo. A anchura completa ambas ponderaciones deberían casi coincidir. Con 32 unidades, el modelo ponderado por la cota debería obtener la cota más baja, ya que es aquello con lo que se entrena. La pérdida simple dedica muchas menos extracciones a los puntos casi limpios y más a los niveles ruidosos, por los que pasan todas las muestras y todas las trayectorias del flujo, por lo que puede rendir mejor en esos criterios.

<!--en:fcf88413-->
Cada modelo se evalúa de tres maneras: mediante la cota y la verosimilitud del flujo, ambas como diferencia pareada respecto al campo exacto en los puntos de prueba, y mediante sus muestras, generadas con la cadena ancestral a partir de ruido compartido y evaluadas bajo la densidad verdadera. Para las muestras informamos de su log-verosimilitud negativa media bajo la densidad verdadera y de la fracción de muestras atípicas, es decir, puntos a más de tres desviaciones estándar de todos los modos; los propios datos obtienen alrededor de 2.47 nats y un 1 %.

<!--en:928b5178-->
A anchura completa la ponderación importa poco. Los cuatro modelos se sitúan a menos de dos centésimas de nat del campo exacto en ambas medidas, y sus muestras resultan indistinguibles, con fracciones de muestras atípicas cercanas a la de los datos. Aun así, cada ponderación ya aventaja a la otra en su propia medida, entre una y cinco milésimas de nat en la cota y entre media centésima y una centésima en el flujo. Con 32 unidades, la brecha crece y alcanza a las muestras. El modelo ponderado por la cota obtiene la cota más baja, entre una y dos centésimas de nat menor. La pérdida simple, que no constituye ninguna cota de la verosimilitud, logra, sin embargo, una mejor verosimilitud del flujo, con una log-verosimilitud negativa entre una y dos centésimas menor, y mejores muestras: una log-verosimilitud negativa de las muestras entre dos y seis centésimas menor y menos muestras atípicas, aproximadamente entre el 1.5 % y el 1.8 %, frente a entre el 2.0 % y el 2.3 %. En esta mezcla, entrenar con la cota no dio a la red pequeña su mejor verosimilitud. La razón probable es la que anticipamos, dónde van a parar las extracciones: $\lambda$ uniforme en $[-10.05, 9.12]$ coloca unos $7/19$, más de un tercio, de las extracciones de la cota por encima de $\lambda = 2$, donde el punto está casi limpio, mientras que $t$ uniforme en nuestra trayectoria VP coloca allí alrededor de una décima parte.

<!--en:b7e9512b-->
Así pues, la respuesta a la pregunta inicial es no, con un matiz. La pérdida simple no es la cota de verosimilitud, sino el integrando de la cota bajo otro peso. Cuando sobra capacidad, el peso desplaza cualquiera de las dos verosimilitudes en una centésima de nat como máximo; cuando la capacidad es escasa, decide entre una mejor cota por un lado y una mejor verosimilitud del flujo y mejores muestras por el otro.

<!--en:b77ff78d-->
## Objetivos como ponderaciones

<!--en:9e8895f3-->
La cota pondera por igual cada unidad de log-SNR, la pérdida simple pondera cada paso de la cadena y el flow matching estima por regresión una velocidad sobre otra trayectoria. Expresados en una variable común, los tres son un mismo objetivo con tres ponderaciones distintas.

<!--en:16a96aed-->
### La forma en log-SNR

<!--en:bb35f8a3-->
Cada una de las pérdidas muestrea un instante $t$, construye $\mathbf{x}_t$ y calcula el error cuadrático de un valor objetivo. Con $\mathbf{x}_t$ fijo, cada valor objetivo es afín en la predicción del ruido, con una pendiente escalar que solo depende de $t$, de modo que cada error cuadrático es $c(t)\, \|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$ para un factor $c(t)$ determinado por el valor objetivo y la trayectoria. Al cambiar la variable de $t$ a $\lambda$ obtenemos la forma de :citet:`Kingma.Gao.2023`,

<!--en:73d84973-->
donde $p(t)$ es la densidad de los instantes de entrenamiento. Así, una pérdida queda descrita por completo mediante una única función: cuánto peso otorga al error del ruido en cada log-SNR. La cota de la :eqref:`eq_diffusion-elbo-continuous` corresponde a la ponderación $w \equiv 1$.

<!--en:448409c4-->
La esperanza dentro de la integral no depende de la trayectoria: para un mismo $\lambda$, dos trayectorias contienen el mismo punto ruidoso salvo un factor de escala (:numref:`sec_diffusion-gaussian-paths`), de modo que la red afronta el mismo problema de predicción. Por tanto, una programación del ruido (en inglés, schedule) solo interviene en $\mathcal{L}_w$ a través de la ponderación y los extremos $\lambda_{\min}$ y $\lambda_{\max}$; para la cota, las programaciones con los mismos extremos producen la misma pérdida :cite:`Kingma.Salimans.Poole.ea.2021`.

<!--en:ada8b379-->
Como caso práctico mínimo, tomemos la pérdida de ruido con $t$ uniforme sobre la trayectoria lineal, con $c = p = 1$. En ella $\sigma_t/\alpha_t = t/(1 - t) = e^{-\lambda/2}$, por lo que $t = 1/(1 + e^{\lambda/2})$ y $|dt/d\lambda| = \tfrac18 \operatorname{sech}^2(\lambda/4)$. La ponderación $w(\lambda) = \tfrac14 \operatorname{sech}^2(\lambda/4)$ forma una campana centrada en $\lambda = 0$, donde la señal y el ruido tienen la misma intensidad, y decae como $e^{-|\lambda|/2}$ a ambos lados.

<!--en:d1c27fb2-->
### Ponderaciones de los objetivos publicados

<!--en:fc11ddbc-->
Los demás objetivos requieren dos conversiones. En la trayectoria VP, el valor objetivo $\mathbf{v}$ de :citet:`Salimans.Ho.2022` satisface $\hat{\mathbf{v}} - \mathbf{v} = (\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon)/\alpha_t$, por lo que $c = 1/\alpha_t^2 = 1 + e^{-\lambda}$. La velocidad en la trayectoria lineal satisface la misma relación, y allí $1/\alpha_t = 1 + e^{-\lambda/2}$. Con $t$ uniforme se obtienen las siguientes ponderaciones, cada una salvo un factor constante (se deducen en el ejercicio :exref:`ex_design-space-implied-weighting`). La fila de EDM, que muestrea sus propios niveles, usa la escala de los datos $\sigma_{\mathrm{data}}$, definida más adelante junto con EDM.

<!--en:da256756-->
| objetivo | trayectoria y niveles de ruido | $w(\lambda)$ |

<!--en:c3891fb2-->
| cota (ELBO) | cualquier trayectoria | $1$ |

<!--en:b4980c9a-->
| ruido, DDPM | VP, $\beta$ lineal, $t$ uniforme | $\lvert dt/d\lambda\rvert$ |

<!--en:578f4130-->
| ruido | lineal, $t$ uniforme | $\operatorname{sech}^2(\lambda/4)$, una campana en $\lambda = 0$ |

<!--en:710fa150-->
| ruido | coseno, $t$ uniforme | $\operatorname{sech}(\lambda/2)$ |

<!--en:6028811a-->
| $\mathbf{v}$ | coseno, $t$ uniforme | $e^{-\lambda/2}$ |

<!--en:878d5ddc-->
| velocidad (flow matching) | lineal, $t$ uniforme | $e^{-\lambda/2}$ |

<!--en:8974faf6-->
| EDM | $\log(\sigma_t/\alpha_t) \sim \mathcal{N}(-1.2, 1.2^2)$ | $\mathcal{N}(\lambda; 2.4, 2.4^2)\,(e^{-\lambda} + \sigma_{\mathrm{data}}^2)$ |

<!--en:fec6f9e5-->
En este tipo de álgebra es fácil equivocarse por un factor, así que dejemos que la computadora compruebe dos filas y el pico de la ponderación de DDPM. La función `weighting` calcula $w(\lambda)$ para $t$ uniforme sin álgebra manual: el factor $c(t)$ es el cuadrado de la pendiente de un valor objetivo respecto al ruido predicho, que `x0_eps` y `target` obtienen con $\mathbf{x}_t$ fijo, y $d\lambda/dt$ se calcula mediante diferenciación en modo directo, igual que en `rates`.

<!--en:6469e729-->
La ponderación de la velocidad coincide con $e^{-\lambda/2}$ en todos los dígitos impresos, y la ponderación de $\mathbf{v}$ es la misma curva multiplicada por $0.64$ desde $\lambda = -8$ hasta $4$. La constante, $0.642$ en el extremo ruidoso, es $2 \cdot 1.008/\pi$. La trayectoria coseno que empleamos es la de :citet:`Nichol.Dhariwal.2021`, $\alpha_t \propto \cos\big(\tfrac{\pi}{2}(t + 0.008)/1.008\big)$, con un pequeño desplazamiento de $0.008$ y reescalada para empezar en uno, por lo que su ángulo avanza ligeramente más despacio que el de $\cos\frac{\pi t}{2}$. Ese desplazamiento solo importa cuando el punto está casi limpio, y allí la razón desciende a $0.62$ en $\lambda = 6$ y a $0.53$ en $\lambda = 8$. Salvo una constante y ese extremo limpio, la predicción de $\mathbf{v}$ en la trayectoria coseno y el flow matching en la trayectoria lineal son, por tanto, el mismo objetivo :cite:`Gao.Hoogeboom.Heek.ea.2024`. La pérdida de ruido en la trayectoria VP alcanza su máximo en $\lambda = -0.9$, ligeramente hacia el lado ruidoso del punto donde la señal y el ruido son iguales. Los modelos de velocidad y de ruido de la :numref:`sec_diffusion-gaussian-paths` difieren en su ponderación, no en lo que aprenden (:numref:`fig_diffusion-weightings`).

<!--en:dd2a113f-->
![Objetivos de difusión como ponderaciones del error del ruido en función del logaritmo de la relación señal-ruido $\lambda$. (a) $w(\lambda)$ en escala logarítmica: la cota es plana, la pérdida de ruido en la trayectoria VP de $\beta$ lineal alcanza su máximo cerca de $\lambda \approx -1$, la predicción de $\mathbf{v}$ y el flow matching comparten la curva $e^{-\lambda/2}$, y la ponderación de EDM (con el valor $\sigma_{\mathrm{data}} = 0.5$ del artículo) tiene forma de campana. (b) Densidad de $\lambda$ con $t$ uniforme en las tres trayectorias y con los instantes logit-normal de :citet:`Esser.Kulal.Blattmann.ea.2024` en la trayectoria lineal.](../img/mdl-diffusion-weightings.svg)

<!--en:846b6517-->
¿Cuáles de estas ponderaciones son cotas de verosimilitud? Sorprendentemente, más de una. Una ponderación que vale uno por debajo de cierto nivel $\mu$ y cero por encima es la cota de la :eqref:`eq_diffusion-elbo-continuous` para datos corrompidos con ruido hasta un log-SNR $\mu$: esos datos comienzan la trayectoria en $\mu$, por lo que solo quedan en su cota los niveles inferiores a $\mu$. Una ponderación que decrece de forma monótona en $\lambda$ es una mezcla positiva de esos escalones. Por tanto, esa pérdida $\mathcal{L}_w$ es la cota para datos aumentados con ruido gaussiano de nivel aleatorio :cite:`Kingma.Gao.2023`. Para $w = e^{-\lambda/2}$, la densidad de mezcla, $-w'(\mu) = \tfrac12 e^{-\mu/2}$, crece hacia valores bajos de log-SNR, de modo que la predicción de $\mathbf{v}$ y el flow matching equivalen a un entrenamiento por verosimilitud sobre datos con ruido de nivel aleatorio, en su mayoría intenso. Entrenan la estructura gruesa que sobrevive al ruido intenso y asignan poco peso al detalle más fino, que es el que domina la verosimilitud. Tanto la pérdida de ruido de DDPM como la ponderación de EDM presentan un pico y no son en absoluto cotas de este tipo.

<!--en:08a7608c-->
### La distribución temporal como muestreo por importancia

<!--en:30949ba4-->
Los instantes de entrenamiento solo intervienen en la :eqref:`eq_diffusion-weighted-loss` a través del producto $w(\lambda) = 2c\, p\, |dt/d\lambda|$. En principio, la densidad de los instantes de entrenamiento y la ponderación son decisiones independientes: para $\lambda$ muestreado de cualquier densidad $p(\lambda)$ que cubra el intervalo,

<!--en:d596c229-->
que es la identidad de muestreo por importancia de la :numref:`sec_mdl-bayes-importance`, de modo que $p(\lambda)$ solo modifica la varianza del estimador. Aun así, la elección importa. Con $t$ uniforme en la trayectoria VP de $\beta$ lineal, casi la mitad de las extracciones caen por debajo de $\lambda = -3$ (panel (b) de la :numref:`fig_diffusion-weightings`), donde el integrando de la cota es pequeño: allí $\mathbf{x}_t$ es casi puro ruido y predecir el ruido a partir de él resulta sencillo. :citet:`Nichol.Dhariwal.2021` pasaron a la trayectoria coseno por este motivo. Para estimar la propia cota, también muestrearon sus pasos por importancia (ejercicio :exref:`ex_design-space-weights-of-the-bound`).

<!--en:f4a1e89d-->
En la práctica nadie divide por $p(\lambda)$, así que una distribución temporal es una ponderación encubierta. Una elección habitual es la distribución *logit-normal* de :citet:`Esser.Kulal.Blattmann.ea.2024`, $t = 1/(1 + e^{-(m + s n)})$ con $n \sim \mathcal{N}(0, 1)$: el centro $m$ desplaza los instantes a lo largo de la trayectoria, la dispersión $s$ controla cuánto se agrupan y $m = 0$ los concentra en torno a $t = \tfrac12$. Si se usa sin dividir en $m = 0$, multiplica la ponderación de la pérdida por una campana centrada en la mitad de la trayectoria.

<!--en:d6330026-->
## El espacio de diseño

<!--en:a22fd4be-->
Un artículo sobre difusión fija una trayectoria, un objetivo, una ponderación, los niveles de entrenamiento, una red y un muestreador. :citet:`Karras.Aittala.Aila.ea.2022` separaron estas decisiones y demostraron que la mayoría se pueden tomar de forma independiente, lo que permite compararlas una a una.

<!--en:4347bbe1-->
Una de estas decisiones, el objetivo, parece haber desaparecido en la parte anterior, donde cada objetivo se transformó en una ponderación del mismo error de ruido. El enfoque de ponderaciones indica qué función minimiza una pérdida, pero no dice cuán difícil resulta para una red finita producir esa función ni cuánto crece un error al convertir una salida en otra. Dos pérdidas con la misma ponderación pueden, por tanto, entrenar redes distintas (la última parte del ejercicio :exref:`ex_design-space-implied-weighting` busca esa diferencia), así que lo que se pide que produzca la red sigue importando.

<!--en:9e162eeb-->
### La tabla de EDM

<!--en:0417e37d-->
En las columnas de Karras et al., que llaman EDM a su propio método, tres modelos de la :numref:`tab_diffusion_models` y el propio EDM quedan así:

<!--en:6f21075b-->
| método | entrenamiento: trayectoria, niveles, ponderación | salida de la red | muestreador |

<!--en:fae3b5a9-->
| DDPM | VP, $\beta$ lineal, $t$ uniforme, pérdida simple | ruido | cadena ancestral, 1000 pasos |

<!--en:94398cef-->
| NCSN | $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$, escala geométrica de $\sigma$, peso $\sigma^2$ | score | dinámica de Langevin con recocido |

<!--en:f2a6dd45-->
| flow matching | lineal, $t$ uniforme | velocidad | Euler o un solucionador adaptativo de ODE |

<!--en:f6561eeb-->
| EDM | $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, peso $1/c_{\mathrm{out}}^2$ | imagen limpia precondicionada | Heun en la cuadrícula $\rho = 7$ |

<!--en:b9134297-->
NCSN :cite:`song2019generative` (:numref:`sec_mdl-score-based-generative-modeling`) nunca escala los datos ($\alpha = 1$), lo que corresponde al enfoque de *explosión de varianza* (en inglés, variance-exploding). EDM trabaja en estas coordenadas en todas las trayectorias, $\bar{\mathbf{x}} = \mathbf{x}/\alpha$ con nivel de ruido $\bar\sigma = \sigma/\alpha$, igual que `ode_sample`.

<!--en:6837bc90-->
La nueva columna de EDM es esta parametrización: qué produce la red y cómo se escalan su entrada y su salida. Dos consideraciones la determinan. La primera es la escala. La red $F$ comparte sus pesos entre todos los niveles de ruido, por lo que debe recibir entradas y producir salidas de varianza unitaria en cada nivel. Para datos de media cero y desviación estándar $\sigma_{\mathrm{data}}$, el modelo de eliminación de ruido es

<!--en:18a3f227-->
y se entrena sobre $\|D - \mathbf{x}_0\|^2$ con peso $1/c_{\mathrm{out}}^2$, lo que también proporciona a $F$ un objetivo de varianza unitaria (en el ejercicio :exref:`ex_design-space-edm-preconditioning` se deducen los coeficientes). Con ruido bajo, el modelo de eliminación de ruido deja pasar su entrada ($c_{\mathrm{skip}} \to 1$, $c_{\mathrm{out}} \to 0$) y $F$ solo la corrige; con ruido alto, la salida es la estimación de $F$ escalada a los datos ($c_{\mathrm{skip}} \to 0$, $c_{\mathrm{out}} \to \sigma_{\mathrm{data}}$). Para datos no centrados, la deducción sigue siendo válida sustituyendo $\sigma_{\mathrm{data}}$ por la media cuadrática, ya que cada varianza pasa a ser un segundo momento respecto al cero. Karras et al. usan $\sigma_{\mathrm{data}} = 0.5$ para sus imágenes naturales; más adelante mediremos el valor en nuestros propios datos.

<!--en:57e688b3-->
El argumento de escala también muestra qué falla en un predictor directo del ruido. Este convierte su salida en una imagen limpia dividiendo por el coeficiente de señal, $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$, y en la trayectoria VP se tiene $\alpha_1 \approx 0.007$, de modo que cerca del ruido puro la división amplifica el error de ruido unas 150 veces. La pérdida de ruido, que allí casi se satisface copiando la entrada, no tiene ningún motivo para reducir su error por debajo de una parte en 150, como exige esa división. EDM nunca divide por un número pequeño.

<!--en:7e510ca4-->
La segunda consideración es qué puede representar una red finita. Una imagen se sitúa cerca de un conjunto de dimensión mucho menor que su recuento de píxeles, mientras que el ruido llena todas las dimensiones. Con ruido alto, cuando la red debe producir una imagen completa a partir de poca señal, la imagen limpia es la salida más fácil, y allí $c_{\mathrm{skip}} \to 0$ y $F$ predice una imagen limpia escalada; con ruido bajo, $F$ predice un múltiplo del ruido, una pequeña corrección a su entrada. :citet:`Li.He.2026` llevan este argumento al límite: los Transformers sobre parches grandes de píxeles fallan al predecir el ruido o la velocidad, pero funcionan al predecir la imagen limpia.

<!--en:95b3ab72-->
`EDM` envuelve una red $F(\mathbf{x}, t)$ con este precondicionamiento en las coordenadas de una trayectoria ($c_{\mathrm{in}} \bar{\mathbf{x}} = \mathbf{x}/n$ con $n^2 = \sigma^2 + \alpha^2 \sigma_{\mathrm{data}}^2$, finito incluso en $\alpha = 0$) y predice la imagen limpia; `edm_loss` extrae los niveles log-normales y aplica el peso. Karras et al. también pasan a la red el nivel de ruido como $\tfrac14 \log \bar\sigma$. Nuestra clase `EDM` pasa el tiempo $t$ de la trayectoria, como todos los demás modelos de este capítulo, para que las comparaciones siguientes cambien únicamente la salida.

<!--en:57930892-->
### Niveles de ruido y escalas de imagen

<!--en:ca5a8afc-->
¿Qué elimina un nivel de ruido de una imagen? Bajo una transformada de Fourier bidimensional ortonormal, el ruido blanco de desviación estándar $\sigma$ tiene potencia $\sigma^2$ en todas las frecuencias, mientras que las imágenes concentran su potencia en las frecuencias bajas; una frecuencia queda oculta en cuanto la potencia del ruido supera la de la imagen. La celda representa la potencia de las imágenes de prueba, promediada sobre anillos de radio $r$ ciclos por imagen, frente a tres niveles de ruido.

<!--en:c802195a-->
La potencia de la imagen cae tres órdenes de magnitud de uno a catorce ciclos por imagen. El ruido con $\sigma = 0.1$ permanece por debajo en todas las frecuencias, $\sigma = 0.3$ oculta los anillos a partir de unos 9 ciclos por imagen y $\sigma = 1$ a partir de unos 4. Añadir ruido actúa así como un filtro de paso bajo cuya frecuencia de corte disminuye al crecer $\sigma$, y el muestreo avanza de lo grueso a lo fino: los pasos de ruido alto deciden la silueta de una prenda y los últimos pasos su textura :cite:`Dieleman.2024`.

<!--en:6a735f81-->
Esta misma perspectiva explica por qué la programación del ruido depende de la resolución. En una resolución de $56 \times 56$ con el mismo ruido por píxel, promediar cada bloque de $2 \times 2$ recupera la imagen de $28 \times 28$, mientras que los cuatro valores de ruido se promedian hasta una varianza $\sigma^2/4$: para la estructura gruesa, la relación señal-ruido se ha cuadruplicado, por lo que una programación ajustada a una resolución resulta demasiado sencilla en una mayor. :citet:`Hoogeboom.Heek.Salimans.2023` desplazan $\lambda_t$ hacia abajo en el logaritmo del cociente entre los recuentos de píxeles (ejercicio :exref:`ex_design-space-resolution-schedule`, :numref:`fig_diffusion-schedules`).

<!--en:d362d8b2-->
![Programaciones del ruido en el reloj de log-SNR: $\lambda_t$ frente a $t$ para las trayectorias VP de $\beta$ lineal, coseno y lineal, así como la trayectoria coseno desplazada para un lado cuatro veces mayor ($\lambda_t - \log 16$). La trayectoria VP termina en $\lambda \approx -10$ y las demás en $-\infty$. La banda indica el log-SNR a partir del cual el ruido oculta la imagen por encima de 6 ciclos por imagen en Fashion-MNIST.](../img/mdl-diffusion-schedules.svg)

<!--en:34ace9e9-->
El promediado por bloques también amplifica cualquier señal que quede al final de una programación del ruido. Nuestra trayectoria VP termina en $\lambda \approx -10$, donde la media de los 784 píxeles tiene una relación señal-ruido de a lo sumo $784\, e^{-10} \approx 0.04$, demasiado pequeña para ser legible. La programación de Stable Diffusion se detenía en un log-SNR de alrededor de $-5$ sobre latentes de $64 \times 64$ valores por canal, donde la media de un canal alcanza $4096\, e^{-5} \approx 28$. El modelo aprendía a apoyarse en el brillo remanente y, como su muestreador parte de ruido de media cero, no podía generar imágenes muy claras ni muy oscuras :cite:`Lin.Liu.Li.ea.2024`.

<!--en:54be2b45-->
### Comparaciones de un solo factor

<!--en:7bc87fae-->
Ahora podemos probar las decisiones en imágenes, una a la vez. La base es la receta de la :numref:`sec_diffusion-images`, la velocidad en la trayectoria lineal con $t$ uniforme, y cada fila siguiente cambia un único aspecto:

<!--en:5021597c-->
| fila | qué cambia respecto a la base |

<!--en:3f5d6a23-->
| `t logit-normal` | tiempos logit-normales con $m = 0$, $s = 1$, la elección de :citet:`Esser.Kulal.Blattmann.ea.2024` |

<!--en:b7266e7d-->
| `t logit-normal, m = -0.5` | lo mismo, centrado en $t \approx 0.38$, más cerca de los datos |

<!--en:84eb6986-->
| `cosine path, v` | $\mathbf{v}$ en la trayectoria coseno; según la tabla de ponderaciones, el mismo objetivo que la base |

<!--en:4d3eb97f-->
| `t at EDM's levels` | niveles de ruido log-normales de EDM, como control para la fila siguiente |

<!--en:2f9bbdbc-->
| `EDM, clean image` | imagen limpia precondicionada de EDM, con sus niveles y su peso |

<!--en:e48d361a-->
Cada modelo es una `d2l.UNet` incondicional de 64 canales entrenada durante 5000 actualizaciones, un tercio del presupuesto de la :numref:`sec_diffusion-images`, a partir de dos semillas; la base, el control y EDM, cuya comparación resulta más delicada, se entrenan con cuatro. Todos se muestrean a partir de las mismas 5000 imágenes de ruido mediante el método de Heun y se evalúan con la distancia de Fréchet (FD) frente a 5000 imágenes de prueba. El muestreador plantea una cuestión de equidad. El artículo original de EDM muestrea en su cuadrícula $\rho = 7$, pero para un modelo entrenado con tiempos uniformes, en la :numref:`sec_diffusion-samplers` vimos que esa cuadrícula no superaba a la lineal con este presupuesto. Aun así, podría convenir a un modelo entrenado en los niveles de EDM, algo que la fila de control nos permite comprobar. Como comparar en una sola cuadrícula podría favorecer a una receta, muestreamos cada modelo en ambas: la cuadrícula de EDM (49 evaluaciones) y la cuadrícula lineal (48). La celda mide primero los píxeles, para obtener $\sigma_{\mathrm{data}}$ de EDM, y el valor mínimo de referencia de la :numref:`subsec_diffusion-fd-reference`, es decir, la FD entre dos conjuntos de imágenes reales.

<!--en:ad2a398a-->
Fashion-MNIST está compuesto sobre todo por fondo negro: los píxeles tienen una media de $-0.43$ y una media cuadrática de $0.83$, muy por encima del $0.5$ del artículo, y la celda pasa el valor medido a `EDM`. Dos conjuntos de 5000 imágenes reales obtienen una puntuación algo inferior a $0.2$ entre sí.

<!--en:558a9e89-->
`logit_normal_loss` es `regression_loss` con tiempos logit-normales en lugar de uniformes. En la trayectoria lineal se cumple $\bar\sigma = t/(1 - t)$, por lo que $\log \bar\sigma = m + s n$: con $m = -1.2$ y $s = 1.2$, el modelo de velocidad se entrena en los niveles log-normales de EDM, y la fila con ese nombre difiere de la de EDM solo en la parametrización y el peso. También es una distribución logit-normal centrada más hacia los datos que la fila de $m = -0.5$, en $t \approx 0.23$.

<!--en:000ebe4f-->
El bucle entrena cada receta, muestrea cada modelo en ambas cuadrículas a partir del mismo ruido e imprime, para cada fila y cuadrícula, la FD media entre semillas seguida entre paréntesis de la FD de cada semilla. Un resultado se puede prever antes de la ejecución: la pérdida en $\mathbf{v}$ sobre la trayectoria coseno es el mismo objetivo de la base en otras coordenadas, por lo que no debería rendir peor.

<!--en:ec06881c-->
Con 5000 actualizaciones (una cuarta parte del presupuesto de 20 000 pasos que usaremos para difusión latente en la :numref:`sec_diffusion-latent`), esta tabla mide la calidad de las muestras al principio del entrenamiento con varias semillas en dos cuadrículas de muestreo:

<!--en:f77f3b0c-->
1. **Sensibilidad a la cuadrícula de muestreo:** Todos los modelos de velocidad entrenados en la trayectoria lineal (incluido el control entrenado en los niveles de ruido de EDM) obtienen una FD entre $0.3$ y $1.3$ puntos menor en la cuadrícula lineal que en la cuadrícula de EDM, mientras que el modelo EDM precondicionado es insensible a la elección de cuadrícula. Entrenar en los niveles de EDM no hace por sí solo que su cuadrícula sea mejor.

<!--en:3b9a57ca-->
2. **Distribución de los niveles de ruido en entrenamiento:** Centrar los tiempos de entrenamiento logit-normales en $m = 0$ ($t = 0.5$) empeora la FD entre $1.1$ y $1.3$ en la cuadrícula de EDM (entre $0.5$ y $0.75$ en la cuadrícula lineal) respecto a $t$ uniforme. Desplazar el centro logit-normal hacia los datos ($m = -0.5$, $t \approx 0.38$) o usar los niveles de EDM ($m = -1.2$, $t \approx 0.23$) elimina este déficit.

<!--en:d393d409-->
3. **Objetivo y precondicionamiento:** En la cuadrícula lineal, la receta base de velocidad, la predicción de $\mathbf{v}$ en la trayectoria coseno y EDM alcanzan intervalos de FD solapados entre semillas.

<!--en:720c53b4-->
A continuación se muestran las muestras de la primera semilla en la cuadrícula de EDM, una fila por receta en el orden de la tabla, a partir de las mismas diez imágenes de ruido:

<!--en:3dfb4f58-->
En la mayoría de las columnas, las seis recetas generan la misma prenda a partir del mismo ruido, con diferencias solo en los detalles; únicamente en unas pocas columnas cambia el tipo de prenda. Las recetas aprenden prácticamente la misma aplicación del ruido a la imagen, como cabe esperar de una misma media a posteriori con distintas ponderaciones.

<!--en:380c91a7-->
La pérdida de prueba por nivel localiza el déficit del modelo logit-normal centrado. La celda evalúa este modelo y el modelo base en niveles de ruido individuales, sobre las mismas 2000 imágenes de prueba y el mismo ruido.

<!--en:a380813f-->
En $t = \tfrac12$, donde recae la mayoría de sus tiempos de entrenamiento, el modelo logit-normal es ligeramente mejor que la base (una pérdida de 127 frente a 131); en $t = 0.01$ es mucho peor (de unos 670 a 700 frente a 420 a 440). Extrae menos de un tiempo de entrenamiento de cada tres mil por debajo de $t = 0.03$, donde los tiempos uniformes extraen tres de cada cien, y los últimos pasos de todo muestreador emplean esos niveles para fijar el detalle fino. Esser et al. eligieron ese centro para los latentes de imágenes mucho mayores; según el argumento de escala anterior, una imagen de $28 \times 28$ define su estructura con menos ruido, y la fila desplazada traslada los niveles de entrenamiento hacia esa zona.

<!--en:87a4e31b-->
### Elección de una receta

<!--en:00eb6a2c-->
Para un modelo nuevo, de nuestro análisis se desprenden tres reglas de diseño:

<!--en:4754eb46-->
1. **Elegir un objetivo bien condicionado en una trayectoria que llegue al ruido puro ($\alpha_1 = 0$):** La predicción de velocidad en la trayectoria lineal, la predicción de $\mathbf{v}$ en la trayectoria coseno y el precondicionamiento EDM permanecen bien escalados en ambos extremos de $[0, 1]$, mientras que la predicción directa del ruido divide por $\alpha_t \to 0$ al reconstruir $\hat{\mathbf{x}}_0$ con ruido alto.

<!--en:60be8586-->
2. **Situar los niveles de entrenamiento donde se forma la estructura espacial:** Para imágenes de $28 \times 28$, un tiempo $t$ uniforme o una distribución logit-normal desplazada hacia el ruido bajo ($m < 0$) supera a una logit-normal centrada en $t = 0.5$; cuando la resolución de imagen aumenta en un factor $r$, conviene desplazar el log-SNR hacia abajo en $\log r^2$ (:numref:`subsec_diffusion-design-space-scales`).

<!--en:c79081ca-->
3. **Elegir la ponderación de la pérdida para las muestras, no para la cota:** La ponderación $w(\lambda) \equiv 1$ entrena la cota de verosimilitud y dedica gran parte de su esfuerzo al detalle fino con ruido bajo. Las ponderaciones que penalizan el log-SNR alto, como $w(\lambda) = e^{-\lambda/2}$ (flow matching y predicción de $\mathbf{v}$), son las que han producido buenas muestras de imágenes en la práctica :cite:`Kingma.Gao.2023`. En nuestra mezcla, la ponderación de la cota ni siquiera proporcionó a la red pequeña su mejor verosimilitud de flujo.

<!--en:4b2b8d49-->
La opción predeterminada del capítulo —regresión de velocidad en la trayectoria lineal con $t$ uniforme e integración en la cuadrícula lineal— cumple estos criterios sin hiperparámetros adicionales. En la :numref:`sec_diffusion-latent` examinaremos cómo evitar gastar evaluaciones de la red en detalles de píxeles de alta frecuencia trasladando la difusión a un espacio latente aprendido.

<!--en:30ac03ff-->
## Resumen

<!--en:711539b9-->
Invertir la cadena directa de adición de ruido define un modelo de variables latentes cuya log-verosimilitud negativa queda acotada por la ELBO: una suma de errores de predicción del ruido ponderados por la mitad de la caída del log-SNR en cada paso, $\tfrac12(\lambda_{k-1} - \lambda_k)$, con límite en tiempo continuo $\frac12 \int \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\, d\lambda$. De forma más general, todo objetivo estándar de difusión y de flow matching se puede escribir en coordenadas de log-SNR como $\mathcal{L}_w = \frac12 \int w(\lambda)\, \mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\, d\lambda$, donde las ponderaciones $w(\lambda)$ monótonamente decrecientes corresponden a cotas de verosimilitud sobre datos aumentados con ruido; en particular, el flow matching en la trayectoria lineal y la predicción de $\mathbf{v}$ en la trayectoria coseno comparten $w(\lambda) \propto e^{-\lambda/2}$. En la mezcla de tres modos, una red entrenada coincide con la log-verosimilitud negativa del oráculo exacto con una diferencia inferior a $0.005$ nats, tanto bajo la ELBO continua como mediante la fórmula de cambio de variables de la ecuación diferencial ordinaria de flujo de probabilidad. Cuando la capacidad es limitada, $w(\lambda) \equiv 1$ produce una ELBO más ajustada, mientras que la regresión del ruido sin ponderar ofrece mejores verosimilitudes de flujo y menos muestras atípicas. Por último, el precondicionamiento de EDM escala las entradas de la red, las conexiones de salto y los valores objetivo a varianza unitaria en todos los niveles de ruido; además, como el ruido blanco actúa como un filtro de paso bajo sobre imágenes naturales, aumentar la resolución de imagen en un factor $r$ requiere desplazar hacia abajo la programación del log-SNR en $2 \log r$.

<!--en:2294243a-->
## Ejercicios

<!--en:ea86337d-->
1. [code] **Los pesos de la cota.** ● Sea $\omega_k$ el peso de la :eqref:`eq_diffusion-lt-eps`.
    1. Calcule $\omega_k$ para $\nu_k = \beta_k$ y para $\nu_k = \tilde\beta_k$ en cada paso $k = 2, \ldots, 1000$ de la cadena VP y represente ambas curvas en un eje logarítmico. ¿Qué fracción de $\sum_k \omega_k$ recae en los pasos $k \le 20$ para cada elección? ¿Qué fracción concentra allí la pérdida simple?
    1. Evalúe la cota de la cadena de la :eqref:`eq_diffusion-elbo-terms` en la mezcla con el predictor exacto del ruido, $\nu_k = \tilde\beta_k$ y el término de reconstrucción del texto al nivel de ruido del paso 1. Compárela con la log-verosimilitud negativa real y con la cota continua del texto. Según el ejemplo de dos pasos del texto, ¿qué pasos esperaría que aportaran la mayor parte del exceso y por qué?
    1. Una estimación por minilote de la cota de la cadena extrae $k$ de forma uniforme. En cambio, :citet:`Nichol.Dhariwal.2021` extraen $k$ con probabilidad $p_k$ proporcional a la media cuadrática del valor por muestra de $L_{k-1}$ y dividen el término extraído por $p_k$. ¿Por qué reduce esto la varianza de la estimación? ¿Qué pasos extraería con más frecuencia un muestreador así en la mezcla?
   :exlabel:`ex_design-space-weights-of-the-bound`

<!--en:2c7944c6-->
1. **La ponderación implícita.** Utilice la :eqref:`eq_diffusion-weighted-loss`.
    1. Demuestre que la pérdida de velocidad en la trayectoria lineal con $t$ uniforme tiene $w(\lambda) \propto e^{-\lambda/2}$, y que la pérdida en $\mathbf{v}$ en la trayectoria coseno $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$ tiene la misma ponderación.
    1. Demuestre que la pérdida de ruido en la trayectoria coseno con $t$ uniforme tiene $w(\lambda) \propto \operatorname{sech}(\lambda/2)$, y calcule $w$ para la pérdida de ruido y la pérdida en $\mathbf{v}$ en la trayectoria VP de $\beta$ lineal `vp`.
    1. ¿Cuáles de estas ponderaciones son monótonas en $\lambda$? ¿A qué niveles de ruido asigna menor peso la pérdida de ruido en la trayectoria VP respecto a la pérdida en $\mathbf{v}$ en la misma trayectoria, y en qué factor en su último paso?
    1. (Código.) Según el primer apartado, la pérdida en $\mathbf{v}$ en la trayectoria coseno y la pérdida de velocidad en la trayectoria lineal son el mismo objetivo; sin embargo, en la comparación del texto se entrenan dos redes distintas con ellas. Evalúe los dos modelos de la primera semilla de la comparación en niveles de ruido individuales, como hace la última celda de la comparación, tras convertir ambas salidas en predicciones del ruido al mismo $\lambda$ con `make_pred`. ¿En qué niveles difieren? Las dos trayectorias pasan a la red el mismo punto a escalas distintas: ¿qué escala tiene la entrada de cada trayectoria en $t = 1/2$ y cómo podría esa diferencia explicar lo que observa?
   :exlabel:`ex_design-space-implied-weighting`

<!--en:4a91eff7-->
1. [code] **Verosimilitudes en muchas dimensiones.** ● En $d$ dimensiones, la divergencia exacta en `pf_nll` requiere $d$ derivadas en modo directo por evaluación. Sustitúyala por la estimación de la traza de Hutchinson $\mathbf{r}^\top (\partial \mathbf{u}/\partial \mathbf{x})\, \mathbf{r}$ de la :numref:`sec_mdl-neural-odes-cnf` con un vector de Rademacher $\mathbf{r}$ por paso, que solo requiere una derivada :cite:`Grathwohl.Chen.Bettencourt.ea.2018`.
    1. Demuestre que la estimación resultante de $\log p$ es insesgada. La varianza de una sonda se deduce en el primer apartado del ejercicio :exref:`ex_mdl-odes-solvers-hutchinson-variance` de la :numref:`sec_mdl-neural-odes-cnf`; mida la desviación estándar de la estimación por punto en la mezcla y compárela con la diferencia de unas pocas milésimas de nat entre la red entrenada y el campo exacto. ¿Cuántas sondas por paso, o cuántos puntos, hacen falta para resolver esa diferencia?
    1. Aplique la estimación al modelo base de la comparación (la velocidad en la trayectoria lineal) sobre 100 imágenes de prueba, tras sumar a cada píxel ruido uniforme de anchura igual a un nivel de gris, $2/255$. Exprese el resultado en bits por dimensión, $\big(-\log p(\mathbf{x})/d + \log 127.5\big)/\log 2$, que cuenta los bits por píxel de la imagen de 8 bits. Una densidad uniforme sobre los 256 niveles de gris obtiene exactamente 8 bits; un modelo que funciona obtiene mucho menos, unos pocos bits o menos, y un valor cercano o superior a 8 suele indicar que falta $\log 127.5$ o que hay un error de signo. ¿Qué cambiarían 15 000 actualizaciones?
   :exlabel:`ex_design-space-hutchinson`

<!--en:063a1299-->
1. **Resolución y programación del ruido.** Escriba $\mathrm{SNR}_t = \alpha_t^2/\sigma_t^2$ para datos con varianza unitaria por píxel.
    1. Demuestre que multiplicar los datos por una constante $\kappa$ multiplica la razón entre la varianza de la señal y la del ruido en $\mathbf{x}_t$ por $\kappa^2$ en todo $t$.
    1. Aumente la resolución de cada imagen a $28 r \times 28 r$ píxeles repitiendo cada píxel en un bloque de $r \times r$, y añada ruido a la imagen grande con la misma programación. Demuestre que promediar la imagen con ruido sobre los bloques devuelve la imagen original con una razón $r^2\, \mathrm{SNR}_t$.
    1. Para $r = 32$, es decir, una imagen de $896 \times 896$, calcule $r^2\, \mathrm{SNR}_1$ para `vp` y encuentre el instante de la trayectoria de $28 \times 28$ que tiene la misma razón. ¿Qué implica este resultado para un modelo de $896 \times 896$ entrenado con esta programación cuyo muestreador parte de ruido puro?
    1. ¿Qué desplazamiento de $\lambda_t$ permite que la imagen grande promediada recorra las mismas razones que el modelo de $28 \times 28$? Compárelo con el desplazamiento de :citet:`Hoogeboom.Heek.Salimans.2023`.
    1. (Código.) Aumente la resolución de Fashion-MNIST a $56 \times 56$ repitiendo píxeles y entrene la configuración base de la comparación dos veces: una en la trayectoria lineal y otra con $\lambda_t$ desplazado en $-\log 4$, con dos semillas en cada caso. ¿Mejora el desplazamiento los resultados por encima de la dispersión entre semillas, como cabría esperar según el cuarto apartado?
   :exlabel:`ex_design-space-resolution-schedule`

<!--en:23666b3c-->
1. **La distribución a posteriori del proceso directo.** Deduzca la :eqref:`eq_diffusion-posterior`.
    1. Escriba

       $$q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) \propto q(\mathbf{x}_k \mid \mathbf{x}_{k-1})\, q(\mathbf{x}_{k-1} \mid \mathbf{x}_0)$$

       como producto de dos gaussianas en $\mathbf{x}_{k-1}$, sume sus precisiones y combine sus medias en proporción a la precisión.
    1. Demuestre que $\tilde\beta_k \le \beta_k$, con igualdad solo si $\sigma_{k-1}^2 = 1$. ¿En qué parte de la cadena es $\tilde\beta_k$ mucho menor que $\beta_k$?
    1. En el ejemplo de dos pasos del texto, suponga que los datos siguen $\mathcal{N}(0, a^2)$. Demuestre que la varianza $\nu_2$ que minimiza la cota es $\mathrm{Var}(x_1 \mid x_2)$, y que equivale a $\tilde\beta_2$ cuando $a \to 0$ y a $\beta_2$ en $a = 1$, las dos elecciones de :citet:`ho2020denoising`.
   :exlabel:`ex_design-space-forward-posterior`

<!--en:fbc3f79d-->
1. **El precondicionamiento de EDM.** ● Sea $\mathbf{x}_0$ de media cero y varianza por coordenada $\sigma_{\mathrm{data}}^2$, independiente del ruido.
    1. Elija $c_{\mathrm{in}}$ de modo que la entrada $c_{\mathrm{in}}(\mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon)$ de $F$ tenga varianza unitaria. Al escribir el valor objetivo de entrenamiento de $F$ como $(\mathbf{x}_0 - c_{\mathrm{skip}}\, \bar{\mathbf{x}})/c_{\mathrm{out}}$, elija $c_{\mathrm{skip}}$ para minimizar su varianza y luego $c_{\mathrm{out}}$ para que esa varianza sea uno. Compruebe el resultado con la :eqref:`eq_diffusion-edm-precond`. Repita el cálculo con segundos momentos en lugar de varianzas para datos cuya media no sea cero, y demuestre que $\sigma_{\mathrm{data}}$ pasa a ser la media cuadrática.
    1. Demuestre que la pérdida $\|D - \mathbf{x}_0\|^2 / c_{\mathrm{out}}^2$ es $\|F - \textrm{target}\|^2$ y que, escrita como pérdida de ruido, es igual al error de ruido multiplicado por $(e^{-\lambda} + \sigma_{\mathrm{data}}^2)/\sigma_{\mathrm{data}}^2$.
    1. Con $\log \bar\sigma \sim \mathcal{N}(-1.2, 1.2^2)$, demuestre que la ponderación de EDM es $w(\lambda) \propto \mathcal{N}(\lambda; 2.4, 2.4^2)\, (e^{-\lambda} + \sigma_{\mathrm{data}}^2)$. ¿Dónde se encuentra su máximo? :citet:`Kingma.Gao.2023` la hacen monótona manteniéndola en su valor máximo para todo $\lambda$ por debajo del máximo. Según el teorema del texto, ¿en qué convierte ese cambio al objetivo de EDM?
   :exlabel:`ex_design-space-edm-preconditioning`

<!--en:c9739d21-->
[Discusiones](https://d2l.discourse.group/t/36891)

<!--en:0d841739-->
Verosimilitud, ponderación y espacio de diseño de la difusión<br>**cota variacional (ELBO) · ponderaciones w(λ) en log-SNR · verosimilitud de la ODE de flujo de probabilidad · precondicionamiento EDM · escalado con la resolución**

<!--en:4281c7c2-->
::: {.slide title="¿Cómo se relaciona la regresión del ruido con la máxima verosimilitud?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:a61dd408-->
- **1. Cota variacional (ELBO):** Sohl-Dickstein et al. (2015) y Ho et al. (2020) demostraron que la cadena inversa es un modelo de variables latentes cuya NLL queda acotada por errores ponderados de predicción del ruido.

<!--en:c4e1be51-->
- **2. Verosimilitud de la ODE de flujo de probabilidad:** Song et al. (2021) integraron $-\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$ a lo largo de la trayectoria determinista de la ODE para obtener la log-densidad exacta $\log p_{\boldsymbol\theta}(\mathbf{x}_0)$.

<!--en:092fc48b-->
- **3. Ponderación $w(\lambda)$ en log-SNR:** Kingma y Gao (2023) demostraron que todo objetivo de difusión y de flujo se reduce a $\frac{1}{2}\int w(\lambda)\,\mathbb{E}\|\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \boldsymbol\epsilon\|^2\,d\lambda$.

<!--en:c410087f-->
::: {.slide title="La cadena inversa como modelo de variables latentes (ELBO)"}

<!--en:37bbea7c-->
[Cota superior variacional de la log-verosimilitud negativa]{.kicker}

<!--en:309c4dd4-->
- **Brecha exacta de Jensen:** La brecha de la cota es $D_{\textrm{KL}}\big(q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) \,\|\, p_{\boldsymbol\theta}(\mathbf{x}_{1:T} \mid \mathbf{x}_0)\big)$ y se anula cuando la cadena inversa coincide con la distribución a posteriori invertida en el tiempo verdadera.

<!--en:a95eaeed-->
- **Penalización por omisión de modos:** Promediada sobre $p(\mathbf{x}_0)$, $\mathbb{E}_p[L(\mathbf{x}_0)] \ge H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$, lo que impone una fuerte penalización por cada modo omitido.

<!--en:7e0bcafe-->
::: {.slide title="Descomposición telescópica de la ELBO en divergencias KL por paso"}

<!--en:f7e11043-->
[Términos de distribución a priori, eliminación de ruido y reconstrucción]{.kicker}

<!--en:2fc0c7b3-->
- **Cancelación telescópica por Bayes:** Reescribir $q(\mathbf{x}_k \mid \mathbf{x}_{k-1}, \mathbf{x}_0)$ mediante la regla de Bayes cancela las marginales intermedias en $k = 2, \ldots, T$.

<!--en:2f71a1eb-->
- **Distribución a posteriori gaussiana tratable:** Condicionar respecto a ambos extremos $(\mathbf{x}_0, \mathbf{x}_k)$ convierte $q(\mathbf{x}_{k-1} \mid \mathbf{x}_k, \mathbf{x}_0) = \mathcal{N}(\tilde{\boldsymbol\mu}_k, \tilde\beta_k\mathbf{I})$ en una gaussiana exacta con $\tilde\beta_k = \beta_k\sigma_{k-1}^2/\sigma_k^2 < \beta_k$.

<!--en:1a7300f4-->
::: {.slide title="Ejemplo resuelto: ELBO exacta en dos pasos para datos N(0, 1)"}

<!--en:348c8689-->
[Comprobación a mano de cada término]{.kicker}

<!--en:83f3a18f-->
Considerar datos normales estándar $1\text{D}$ $x_0 \sim \mathcal{N}(0, 1)$, una cadena de $T = 2$ pasos con $\beta_1 = \beta_2 = \frac{1}{2}$ ($\alpha_1^2 = \frac{1}{2}, \alpha_2^2 = \frac{1}{4}$), predictores óptimos de la media a posteriori y varianza inversa $\nu_k = \beta_k$:

<!--en:003b251a-->
- **Exactitud en dos pasos:** Incluso con pasos muy grandes $\beta_k = 0.5$, la suma iguala la entropía diferencial exacta $\frac{1}{2}\log(2\pi e) \approx 1.419$ nats de $\mathcal{N}(0, 1)$.

<!--en:1442141e-->
- **Por qué $\nu_2 = \beta_2 = \frac{1}{2}$ supera aquí a $\nu_2 = \tilde\beta_2 = \frac{1}{3}$:** La distribución a posteriori del proceso directo $q(x_1 \mid x_2, x_0)$ conoce $x_0$ (por lo que su varianza condicional es $\tilde\beta_2 = \frac{1}{3}$), mientras que el paso inverso $p_{\boldsymbol\theta}(x_1 \mid x_2)$ *no* conoce $x_0$; fijar $\nu_2 = \tilde\beta_2$ subestima la varianza inversa real y eleva la cota a $1.466$ nats.

<!--en:58db2a50-->
::: {.slide title="De la KL gaussiana a la regresión ponderada por log-SNR"}

<!--en:30ed93cd-->
[Deducción de la integral de la ELBO en tiempo continuo]{.kicker}

<!--en:16fe3620-->
- **El peso de la ELBO es la mitad de la caída del log-SNR:** Para $\nu_k = \tilde\beta_k$, el peso de la KL gaussiana en cada paso se simplifica a $\frac{1}{2}(e^{\lambda_{k-1} - \lambda_k} - 1) \approx \frac{1}{2}(\lambda_{k-1} - \lambda_k)$.

<!--en:aceb3a82-->
- **Límite en tiempo continuo ($T \to \infty$, Kingma et al., 2021):** La suma de Riemann sobre $\Delta\lambda_k$ converge a una integral invariante a la programación de ruido con ponderación plana $w(\lambda) \equiv 1$.

<!--en:141494df-->
::: {.slide title="Inspección de los pesos discretos de la ELBO en la cadena VP"}

<!--en:40785f49-->
[Por qué DDPM prescindió de los pesos variacionales]{.kicker}

<!--en:f730876f-->
Al evaluar los pesos discretos de la ELBO $\omega_k$ para $\nu_k = \beta_k$ y $\nu_k = \tilde\beta_k$ junto con $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$ en la cadena VP de $T = 1{,}000$ pasos, aparece un sesgo extremo hacia $k \to 0$:

<!--en:03fe670d-->
- **Pico enorme de peso cerca de los datos limpios ($k \le 10$):** Como $\sigma_k^2$ parte cerca de cero, el log-SNR cae $\approx 0.78$ en $k = 2$ y $\approx 0.16$ en $k = 10$, frente a unos $0.01$-$0.02$ para $k \ge 100$.

<!--en:a030dcb4-->
- **Por qué $L_{\textrm{simple}}$ fija todos los pesos en $1$:** La ELBO exacta concentra aproximadamente una quinta parte de su peso en los primeros 20 de 1000 pasos ($k \le 20$), unas diez veces la proporción que les asigna la ponderación uniforme, y esos pasos corresponden a perturbaciones imperceptibles de píxeles con poco ruido; la ponderación uniforme por paso concentra la capacidad en niveles de ruido intermedios, donde se forma la estructura global de la imagen.

<!--en:6a08f491-->
::: {.slide title="Verosimilitud exacta del flujo frente a la ELBO continua"}

<!--en:4dcc0c27-->
[Medición de la densidad aprendida frente al valor real de 2.47 nats]{.kicker}

<!--en:11f9d680-->
A lo largo de cualquier trayectoria de la ODE de flujo de probabilidad $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$, la log-densidad evoluciona según la fórmula instantánea de cambio de variables $d\log p_t(\mathbf{x}_t)/dt = -\nabla \cdot \mathbf{u}_t(\mathbf{x}_t)$:

<!--en:c6e4ee17-->
**A menos de $0.005$ nats de la máxima verosimilitud:** La integración de `pf_nll` mediante RK4 de 100 pasos y la estimación estratificada de la ELBO continua con `bound` confirman que el MLP entrenado iguala al campo analítico exacto de la mezcla con una diferencia de **$0.002$-$0.005$ nats**.

<!--en:7bfce0e4-->
::: {.slide title="Cuello de botella de capacidad: ponderación de la ELBO frente a pérdida simple"}

<!--en:5809455f-->
[¿Cuándo importa la ponderación de la pérdida?]{.kicker}

<!--en:7c226828-->
Con capacidad abundante (`width = 256`), cualquier ponderación positiva alcanza el oráculo exacto. Cuando la capacidad está limitada (`width = 32`), la ponderación decide dónde se concentra el error de aproximación:

<!--en:eeed3623-->
- **Con `width = 32`, cada ponderación vence en su propio objetivo:** $\lambda$ uniforme (`bound`) logra una ELBO más baja en $0.01$-$0.02$ nats porque sitúa $>35\%$ de las extracciones de entrenamiento en $\lambda > 2$ (datos casi limpios).

<!--en:f59480e4-->
- **La pérdida simple vence en verosimilitud del flujo y muestras:** $t$ uniforme (`simple`) coloca el $90\%$ de las extracciones en el régimen ruidoso de transporte ($\lambda < 2$), lo que produce mejores verosimilitudes exactas de la ODE (`flow - exact`) y menos muestras atípicas ($1.6\%$ frente a $2.2\%$).

<!--en:5a8d2c84-->
::: {.slide title="Unificación de todos los objetivos mediante la ponderación w(λ) en log-SNR"}

<!--en:1ce34103-->
[La forma integral canónica (Kingma y Gao, 2023)]{.kicker}

<!--en:8b74b111-->
- **ELBO continua ($w(\lambda) = 1$):** Plana en todas las escalas; entrena la cota de verosimilitud sobre datos limpios.

<!--en:153bde80-->
- **Flow matching y predicción de $\mathbf{v}$ en trayectoria coseno ($w(\lambda) = e^{-\lambda/2}$):** Monótonamente decreciente; equivale a una ELBO sobre datos aumentados con ruido.

<!--en:e22abeaf-->
- **DDPM simple, ruido lineal y EDM:** Curvas acampanadas centradas en la estructura perceptual de SNR intermedia (no son cotas de verosimilitud).

<!--en:cbff5474-->
::: {.slide title="Verificación de la identidad entre flow matching y predicción de v"}

<!--en:ab304e64-->
[Comprobación de w(λ) por diferenciación automática]{.kicker}

<!--en:7aeff404-->
El cálculo numérico de $w(\lambda) = 2\,c(t)\,|dt/d\lambda|$ mediante diferenciación automática en modo directo confirma que la regresión de velocidad en la trayectoria lineal y la predicción de $\mathbf{v}$ en la trayectoria coseno comparten exactamente la misma ponderación $e^{-\lambda/2}$:

<!--en:53294845-->
::: {.slide title="Por qué las ponderaciones monótonas son cotas de verosimilitud"}

<!--en:207e7df2-->
[Datos aumentados con ruido y muestreo temporal]{.kicker}

<!--en:676be692-->
- **Base de funciones escalón:** Una ponderación escalón $w_\mu(\lambda) = \mathbf{1}\{\lambda \le \mu\}$ es la ELBO continua exacta para datos previamente corrompidos hasta el nivel de log-SNR $\mu$.

<!--en:848fb639-->
- **$w(\lambda)$ monótona decreciente = mezcla de cotas (Kingma y Gao, 2023):** Toda función con $w'(\lambda) \le 0$ se descompone como $\int w_\mu(\lambda)\,(-w'(\mu))\,d\mu$: un promedio de cotas ELBO sobre datos aumentados con ruido.

<!--en:5db3897b-->
- **El muestreo temporal $p(t)$ como factor multiplicativo:** Muestrear $\operatorname{logit}(t) \sim \mathcal{N}(m, s^2)$ multiplica $w(\lambda)$ por una curva en campana en $\lambda$ centrada en $\lambda = -2m$ (en la trayectoria lineal, $\lambda = -2\operatorname{logit} t$).

<!--en:363d7217-->
::: {.slide title="El espacio de diseño de EDM y el precondicionamiento de la red"}

<!--en:f0925f8f-->
[Entradas, conexiones de salto y valores objetivo de varianza unitaria]{.kicker}

<!--en:33213342-->
- **Normalización exacta a varianza unitaria (Karras et al., 2022):** Con $n = \sqrt{\bar\sigma^2 + \sigma_{\mathrm{data}}^2}$, elegir $c_{\mathrm{in}} = 1/n$, $c_{\mathrm{skip}} = \sigma_{\mathrm{data}}^2/n^2$ y $c_{\mathrm{out}} = \bar\sigma\sigma_{\mathrm{data}}/n$ normaliza tanto las entradas de la red como los valores objetivo de entrenamiento a varianza unitaria en todo $\bar\sigma \in [0.002, 80]$.

<!--en:b8dce2d1-->
- **Interpolación adaptativa del valor objetivo:** Desplaza de forma suave a $F_{\boldsymbol\theta}$ desde predecir datos limpios $\mathbf{x}_0/\sigma_{\mathrm{data}}$ con ruido alto hasta $-\boldsymbol\epsilon$ con ruido bajo.

<!--en:854aede5-->
::: {.slide title="Implementación del precondicionamiento EDM y la pérdida log-normal"}

<!--en:2b9c6183-->
[Envoltura de cualquier trayectoria en coordenadas de varianza unitaria]{.kicker}

<!--en:457d9dc1-->
En coordenadas de trayectoria $\mathbf{x} = \alpha\mathbf{x}_0 + \sigma\boldsymbol\epsilon$, el denominador de normalización $n = \sqrt{\sigma^2 + (\alpha\sigma_{\mathrm{data}})^2}$ permanece estrictamente positivo incluso cuando $\alpha_1 = 0$:

<!--en:4914589b-->
::: {.slide title="Implementación del precondicionamiento EDM y la pérdida log-normal (cont.)"}

<!--en:2b9c6183-2-->
[Envoltura de cualquier trayectoria en coordenadas de varianza unitaria]{.kicker}

<!--en:c0bc0f44-->
`edm_loss` extrae niveles de ruido log-normales $\bar\sigma$ y pondera cada error cuadrático por $1/c_{\mathrm{out}}^2$:

<!--en:10fe255f-->
::: {.slide title="Por qué el ruido blanco actúa como un filtro espacial de paso bajo" layout="tight"}

<!--en:3d6f8902-->
[Espectro de potencia de Fourier de imágenes naturales]{.kicker}

<!--en:b01a6590-->
Bajo una transformada de Fourier 2D ortonormal (`fft2`), el ruido gaussiano isotrópico $\sigma\boldsymbol\epsilon$ tiene potencia esperada plana $\sigma^2$ en todas las frecuencias espaciales $k$, mientras que las imágenes naturales y de prendas siguen un decaimiento pronunciado según una ley de potencias:

<!--en:c71aef0c-->
- **Decaimiento espectral de tres órdenes de magnitud:** De $k = 1$ a $14$ ciclos por imagen en Fashion-MNIST, la potencia de la señal cae $1{,}000\times$.

<!--en:fb35c2a7-->
- **Corte de SNR dependiente de la frecuencia:**
  - Con $\sigma = 1.0$, el ruido oculta todas las frecuencias $k \ge 4$ ciclos/imagen (solo queda la silueta global gruesa).
  - Con $\sigma = 0.3$, quedan ocultas las frecuencias $k \ge 9$ ciclos/imagen.
  - Con $\sigma = 0.1$, la señal domina en los $14$ anillos de frecuencia.

<!--en:3cfe02bc-->
::: {.slide title="Escalado de resolución y fuga en el extremo de la programación"}

<!--en:ed51feab-->
[Desplazamiento del log-SNR en 2 log r a mayores resoluciones]{.kicker}

<!--en:a53030b6-->
Dado que los píxeles vecinos están fuertemente correlacionados, aumentar la resolución de imagen de $H \times W$ a $(rH) \times (rW)$ modifica de manera fundamental la SNR efectiva de la estructura espacial gruesa:

<!--en:d9fba5dd-->
- **Aumento de SNR por promediado de bloques ($r^2\times$):** Promediar un bloque de píxeles de $r \times r$ conserva la señal gruesa y divide por $r^2$ la varianza del ruido independiente por píxel, lo que desplaza hacia arriba el log-SNR grueso en $+2\log r$.

<!--en:ef44c4c5-->
- **Desplazamiento de la programación por resolución (Hoogeboom et al., 2023):** Para que la estructura gruesa se forme en el mismo tiempo $t$, desplazar la programación hacia abajo en $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ (p. ej., $-\log 16 \approx -2.77$ para un lado $4\times$ mayor).

<!--en:8f952d7a-->
- **Fuga de brillo en el extremo (Lin et al., 2024):** Detener una programación en $\lambda_1 = -5$ sobre una cuadrícula de $64 \times 64$ deja una media por canal con $\mathrm{SNR} = 4096\,e^{-5} \approx 28$, lo que impide generar imágenes muy oscuras o muy claras al partir de ruido de media cero.

<!--en:9f4ddae2-->
::: {.slide title="Ablación controlada de un solo factor en Fashion-MNIST"}

<!--en:f0fca970-->
[Prueba de distribuciones temporales, objetivos y cuadrículas]{.kicker}

<!--en:cf2c37dc-->
Partiendo de la receta base (velocidad en trayectoria lineal, $t \sim U(0, 1)$, U-Net de 64 canales, $5{,}000$ actualizaciones), se varía un eje de diseño por fila con 2-4 semillas de entrenamiento y se evalúa la FD con Heun sobre 5000 muestras tanto en la cuadrícula de EDM ($\rho = 7$) como en la lineal:

<!--en:380353a1-->
::: {.slide title="Diagnóstico de la falta de muestras en bajo ruido con logit-normal"}

<!--en:eff9785e-->
[Por qué los tiempos logit-normales centrados perjudican a prendas de 28×28]{.kicker}

<!--en:63d18fa7-->
¿Por qué centrar los tiempos de entrenamiento logit-normales en $m = 0$ ($t = 0.5$) empeoró la FD entre $+0.5$ y $+1.3$, mientras que desplazar el centro a $m = -0.5$ ($t \approx 0.38$) o al valor de EDM $m = -1.2$ ($t \approx 0.23$) recuperó la máxima calidad?

<!--en:72f1b51a-->
- **Escasez en el régimen de detalle fino ($t \le 0.03$):** Una logit-normal estándar ($m = 0, s = 1$) sitúa $< 1/3000$ de sus realizaciones de entrenamiento por debajo de $t = 0.03$ (frente a $3\%$ con $t$ uniforme), lo que eleva la pérdida de velocidad en prueba en $t = 0.01$ de **$430$ a $690$**.

<!--en:9bc31ffb-->
- **Dependencia de la resolución:** Los modelos latentes grandes de $512^2$ necesitan $m = 0$ porque la alta resolución aumenta la SNR gruesa; las imágenes pequeñas de $28 \times 28$ forman su estructura con menos ruido ($m < 0$).

<!--en:2d7a029d-->
::: {.slide title="Elección de una receta de difusión: tres reglas de diseño"}

<!--en:3feb0d15-->
[Síntesis de los resultados empíricos y teóricos]{.kicker}

<!--en:f0b78cbc-->
Al configurar una receta de difusión o flow matching para un nuevo dominio o resolución, tres reglas rigen el espacio de diseño:

<!--en:4a5788e4-->
1. **Elegir un objetivo bien condicionado en una trayectoria que alcance el ruido puro ($\alpha_1 = 0$):** La predicción de velocidad en la trayectoria lineal, la predicción de $\mathbf{v}$ en la trayectoria coseno y el precondicionamiento EDM se mantienen bien escalados en ambos extremos de $[0, 1]$ y evitan tanto la explosión por división con $\alpha_1 \to 0$ como la fuga de brillo ($\lambda_1 > -\infty$).

<!--en:eec46856-->
2. **Situar los niveles de ruido de entrenamiento donde se forma la estructura espacial:** Las imágenes pequeñas de $28 \times 28$ requieren $t$ uniforme o una logit-normal desplazada hacia el ruido bajo ($m < 0$); al escalar el lado por $r$, desplazar la programación del log-SNR hacia abajo en $2\log r$.

<!--en:53295774-->
3. **Elegir la ponderación de la pérdida $w(\lambda)$ para las muestras, no para la cota:** La ponderación plana $w(\lambda) \equiv 1$ (`bound`) entrena la cota de verosimilitud; las ponderaciones que penalizan el log-SNR alto, como $w(\lambda) = e^{-\lambda/2}$ (flow matching o predicción de $\mathbf{v}$), son las que ofrecen buenas muestras en la práctica (Kingma y Gao, 2023). En la mezcla, la ponderación de la cota ni siquiera dio a la red pequeña su mejor verosimilitud de flujo.

<!--en:6cb6e02d-->
::: {.slide title="Repaso de conceptos: descomposición de la ELBO, ponderaciones y resolución"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:d4ef7bc2-->
Comprobar el dominio de la cota de verosimilitud y del espacio de diseño en difusión:

<!--en:235bd789-->
1. **Por qué $L_0$ puede ser negativo en espacio continuo:** Para datos 2D ($d = 2$) con una razón mínima de ruido $e^{-\lambda_{\max}} = \sigma_{\min}^2/\alpha_{\min}^2 = 10^{-4}$, donde el error por ruido irreducible es $\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 \approx 2$, ¿cuál es el término de reconstrucción $L_0 = \frac{d}{2}\log(2\pi e^{-\lambda_{\max}}) + \frac{1}{2}\mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2$?

<!--en:dae5616d-->
2. **Identificación de cotas de verosimilitud válidas:** En la trayectoria lineal con $t \sim U(0, 1)$, la pérdida de ruido tiene $w(\lambda) \propto \operatorname{sech}^2(\lambda/4)$, mientras que la pérdida de velocidad tiene $w(\lambda) \propto e^{-\lambda/2}$. ¿Cuál es una cota de verosimilitud válida sobre datos aumentados con ruido y por qué?

<!--en:557b98b6-->
**Respuestas:**

<!--en:f58a381b-->
1. $L_0 = \log(2\pi \times 10^{-4}) + \frac{1}{2}(2) \approx -7.37 + 1.00 = \mathbf{-6.37\text{ nats}}$ (un término de log-densidad diferencial). Sumado a la integral medida en log-SNR ($\approx +8.75$ nats; con el valor real de la celda $e^{-\lambda_{\max}} \approx 1.1 \times 10^{-4}$, los términos extremos son $\approx -6.3$ nats), la cota total es $\approx \mathbf{+2.47\text{ nats}}$.

<!--en:cf754d6a-->
2. **La pérdida de velocidad ($w(\lambda) \propto e^{-\lambda/2}$):** Como $e^{-\lambda/2}$ es **monótonamente decreciente** en $\lambda$, es una mezcla positiva de ELBO de función escalón sobre datos aumentados con ruido; $\operatorname{sech}^2(\lambda/4)$ alcanza un máximo en $\lambda = 0$.

<!--en:bddada72-->
::: {.slide title="Repaso de conceptos: descomposición de la ELBO, ponderaciones y resolución (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:052be68a-->
3. **Desplazamiento de programaciones entre resoluciones:** Si una programación de log-SNR $\lambda_t$ está ajustada para imágenes de $28 \times 28$, ¿cuántas unidades de log-SNR debe desplazarse $\lambda_t$ para imágenes de $56 \times 56$ y para imágenes de $112 \times 112$?

<!--en:23db34b8-->
**Respuesta:**

<!--en:d4c14d15-->
3. Desplazar hacia abajo en $\log(r^2) = 2\log r$: para $56 \times 56$ ($r = 2$), desplazar en **$-\log 4 \approx -1.39$**; para $112 \times 112$ ($r = 4$), desplazar en **$-\log 16 \approx -2.77$**.

<!--en:47e475e6-->
::: {.slide title="Resumen: verosimilitud, ponderación y espacio de diseño"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:62f50a9a-->
| Eje de diseño | Formulación matemática | Resultado teórico o empírico clave | Regla práctica de diseño |

<!--en:b8b5e132-->
| **ELBO discreta y continua** | $\frac{1}{2}\int_{\lambda_{\min}}^{\lambda_{\max}} \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}_{\boldsymbol\theta}\|^2\,d\lambda + L_T + L_0$ | El peso por paso es $\frac{1}{2}(\lambda_{k-1} - \lambda_k)$; $w(\lambda) \equiv 1$ | Ajustada a menos de $0.005$ nats de la NLL exacta en mezcla 2D |

<!--en:2d53b279-->
| **NLL de la ODE de flujo de probabilidad** | $\log p_1(\mathbf{x}_1) + \int_{t_{\min}}^1 \nabla \cdot \mathbf{u}_t(\mathbf{x}_t)\,dt$ | Log-densidad exacta mediante la traza de la matriz jacobiana ($\text{RK4}$) | Usar el estimador de traza de Hutchinson $\mathbf{r}^\top(\nabla\mathbf{u}_t)\mathbf{r}$ para $d$ grande |

<!--en:51878abe-->
| **Ponderación canónica $w(\lambda)$** | $w(\lambda) = 2\,c(t)\,p(t)\,|dt/d\lambda|$ | Flow matching y $\mathbf{v}$ en trayectoria coseno comparten $w(\lambda) \propto e^{-\lambda/2}$ | Una $w(\lambda)$ monótonamente decreciente favorece la FD perceptual de las muestras |

<!--en:77c44d3d-->
| **Precondicionamiento EDM** | $c_{\mathrm{skip}}\bar{\mathbf{x}} + c_{\mathrm{out}}F_{\boldsymbol\theta}(c_{\mathrm{in}}\bar{\mathbf{x}}; \bar\sigma)$ | Normaliza la varianza de entrada y objetivo a $1$ en todo $\bar\sigma$ | Medir la media cuadrática $\sigma_{\mathrm{data}}$ del conjunto de datos ($0.83$ en Fashion-MNIST) |

<!--en:4771741c-->
| **Desplazamiento de programación por resolución** | $\lambda_t^{(r)} = \lambda_t^{(1)} - 2\log r$ | El pooling de $r \times r$ multiplica la SNR gruesa por $r^2$ | Desplazar los niveles de ruido de entrenamiento hacia valores más altos al aumentar la resolución |
