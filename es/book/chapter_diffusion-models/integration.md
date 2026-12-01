<!--en:0962c676-->
# Muestreo por integración

<!--en:86042f8f-->
Una red entrenada a lo largo de una trayectoria gaussiana predice, en cada nivel de ruido $t \in [0, 1]$, la velocidad marginal $\mathbf{u}_t(\mathbf{x})$ (o, de manera equivalente, el score $\nabla \log p_t(\mathbf{x})$). ¿Por qué integrar este campo vectorial determinista hacia atrás desde $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ en $t = 1$ hasta $t = 0$ produce muestras distribuidas según $p_0$, con los pesos exactos de los modos $0.5, 0.3, 0.2$ que las cadenas de Langevin de nivel fijo no lograban recuperar?

<!--en:a7f344f8-->
La garantía proviene de la *ecuación de continuidad* del transporte de probabilidad. Dado que cada nube gaussiana condicional $p_t(\mathbf{x} \mid \mathbf{x}_0)$ satisface la conservación de la masa bajo su velocidad condicional, al promediar sobre $p(\mathbf{x}_0)$ se demuestra que la densidad marginal $p_t$ es transportada por la velocidad media a posteriori $\mathbf{u}_t(\mathbf{x})$. :citet:`song2021score` formularon el muestreo determinista mediante esta *ecuación diferencial ordinaria de flujo de probabilidad* (en inglés, probability-flow ODE), mientras que :citet:`ho2020denoising` muestrearon mediante una cadena de Markov inversa estocástica; como mostraremos, cada paso ancestral de DDPM se descompone, a primer orden, en un paso de Euler de la ODE de flujo de probabilidad más un paso de Langevin en el nivel de ruido actual. En esta sección deducimos ambos muestreadores, expresamos la ODE en coordenadas $(\bar{\mathbf{x}}, \bar\sigma)$ independientes de la trayectoria y comparamos las redes entrenadas con el oráculo exacto en la mezcla de tres modos.

<!--en:ee3537de-->
Cada sección se ejecuta como un cuaderno independiente, por lo que la celda siguiente reconstruye lo necesario de la :numref:`sec_diffusion-gaussian-paths`: la mezcla de tres modos y dos de sus trayectorias, la trayectoria de preservación de varianza (en inglés, variance-preserving, VP) y la trayectoria lineal. También define las medias a posteriori exactas $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ de la mezcla en cualquier punto y nivel de ruido, a las que el código llama `oracle`, como en la sección anterior. A continuación vuelve a entrenar dos redes, una para cada muestreador de esta sección: un modelo de velocidad en la trayectoria lineal para el flujo y un modelo de ruido en la trayectoria VP para la cadena de DDPM. El procedimiento es el mismo de la sección anterior con la mitad de pasos, y veinte mil pasos son suficientes. Para comprobarlo, la celda imprime la pérdida de entrenamiento media de los últimos mil pasos, que se puede comparar con las pérdidas mínimas debidas al ruido de la sección anterior, de aproximadamente $4.9$ para la velocidad y $0.54$ para el ruido. Ambos entrenamientos juntos tardan alrededor de un minuto en una GPU.

<!--en:3322648f-->
Ambas pérdidas se encuentran en su mínimo: a ninguna de las dos redes le queda mucho por aprender de la regresión. Hasta qué punto se acercan al oráculo donde realmente importa, en las muestras, es el tema de la última parte de esta sección.

<!--en:f4c9350a-->
## Transporte de masa de probabilidad

<!--en:c111e835-->
Empecemos por ver qué le hace un campo de velocidades a una densidad. Tomemos una nube de puntos distribuidos según $p_t$ y dejemos que cada punto se mueva durante un breve instante con la velocidad $\mathbf{u}_t(\mathbf{x})$ correspondiente a su posición. Ningún punto se crea ni se destruye, de modo que la densidad en $\mathbf{x}$ solo puede cambiar por la masa que entra menos la que sale. La masa que atraviesa una pequeña ventana por unidad de tiempo es la densidad multiplicada por la velocidad, $p_t \mathbf{u}_t$. Lo que este flujo extrae de una pequeña caja alrededor de $\mathbf{x}$, en términos netos y por unidad de volumen, es su divergencia $\nabla \cdot (p_t \mathbf{u}_t) = \sum_i \partial (p_t u_{t,i}) / \partial x_i$, y la densidad en ese punto disminuye exactamente a ese ritmo. Esta es la *ecuación de continuidad* de la mecánica de fluidos:

<!--en:43d1a915-->
Cuando una densidad y un campo la satisfacen, los puntos que siguen el campo mantienen la densidad de la trayectoria en todo instante, tanto hacia adelante como hacia atrás. ¿La satisface la velocidad marginal de la :numref:`sec_diffusion-gaussian-paths` junto con $p_t$?

<!--en:6d8a6d00-->
Tomemos primero un único punto limpio $\mathbf{x}_0$. Sus versiones ruidosas forman la nube gaussiana $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$, y cada punto de la nube se mueve con la velocidad condicional $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, donde $\boldsymbol\epsilon = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ es el ruido que lo situó en $\mathbf{x}$. Este campo, al que llamaremos $\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)$, mueve correctamente esta nube individual: un punto que conserva su ruido $\boldsymbol\epsilon$ se encuentra en $\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ en todo instante, lo que constituye una realización aleatoria de la nube, de modo que la nube y su campo satisfacen la ecuación de continuidad. La densidad marginal $p_t$ es el promedio de las nubes sobre los datos, y la ecuación es lineal en la densidad; por tanto, al promediar las ecuaciones de las nubes se obtiene una ecuación para $p_t$ con el flujo de masa promediado a la derecha. Por la regla de Bayes, $p(\mathbf{x}_0)\, p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})\, p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$, de modo que este flujo es

<!--en:bc73525b-->
El promedio a posteriori en el miembro intermedio corresponde precisamente a la definición de la velocidad marginal. Así pues, la masa que todas las nubes juntas transportan a través de $\mathbf{x}$ es la densidad en ese punto multiplicada por la velocidad marginal, y $p_t$ y $\mathbf{u}_t$ satisfacen la ecuación de continuidad. Los muestreadores de las secciones siguientes se apoyan en este resultado. La :numref:`sec_mdl-flow-matching-transport` lo demuestra junto con las condiciones que requiere.

<!--en:3115aed0-->
Cabe objetar que las velocidades promediadas no producen trayectorias promediadas, y la objeción es acertada. Los caminos condicionales (líneas rectas, en la trayectoria lineal) pasan por todos los puntos en todo instante y se cruzan entre sí por todas partes, mientras que dos trayectorias de un mismo campo nunca coinciden en el mismo instante, porque un punto solo tiene una velocidad en un momento dado. Una muestra que sigue $\mathbf{u}_t$ no sigue ningún camino condicional. La :numref:`fig_diffusion-crossing-paths` representa ambos tipos de curvas para una mezcla de dos gaussianas en una dimensión: el ruido dibujado en naranja pertenece a un punto limpio del modo derecho, pero su trayectoria termina en el izquierdo. El argumento anterior no afirma nada sobre las trayectorias individuales; afirma que el campo reproduce la *densidad* en todo instante, y la densidad es todo lo que necesita un muestreador.

<!--en:90fccf45-->
![Caminos condicionales y trayectorias en la trayectoria lineal, para una mezcla de dos gaussianas en una dimensión. El tiempo avanza desde los datos en $t = 0$ (abajo) hasta el ruido en $t = 1$ (arriba), y el sombreado representa la densidad $p_t$. (a) Los caminos condicionales de nueve pares formados por un punto limpio $\mathbf{x}_0$ (cruz) y un ruido $\boldsymbol\epsilon$ (punto) son líneas rectas y se cruzan. (b) Las trayectorias del campo marginal $\mathbf{u}_t$ a partir de esos mismos nueve ruidos nunca se encuentran. El ruido naranja termina en el modo derecho a lo largo de su camino condicional y en el modo izquierdo a lo largo de su trayectoria.](../img/mdl-diffusion-crossing-paths.svg)

<!--en:d2dd39ce-->
Esto responde a la pregunta inicial. Si se resuelve con exactitud, el flujo no puede equivocarse en los pesos de los modos, porque conserva la masa en cada instante: la mitad del ruido debe terminar en el modo de peso un medio. Las cadenas de Langevin habrían mantenido intacta la distribución de datos una vez alcanzada, pero nada las transportaba hasta allí a través de los valles. La escalera con recocido cruzaba los valles en sus niveles gruesos, donde el ruido los rellena, pero quedaba a nuestro criterio adivinar cuántos niveles y pasos necesitaba. El flujo parte de una densidad conocida, la gaussiana estándar, y la transforma en la distribución de datos con garantía matemática. Aun así, dos aspectos pueden fallar: los pasos solo aproximan la solución y la red solo aproxima el campo. El resto de la sección mide ambos errores.

<!--en:86fa4127-->
El muestreador, por tanto, extrae $\mathbf{x}$ de $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ y resuelve la ecuación diferencial ordinaria

<!--en:62728969-->
En cada instante, su solución es una realización aleatoria de $p_t$, y en $t = 0$, una realización aleatoria de los datos. :citet:`song2021score` la denominaron *ODE de flujo de probabilidad* (:numref:`sec_mdl-probability-flow-ode`). No ocurre nada aleatorio después del inicio: toda la aleatoriedad de una muestra reside en su punto de partida.

<!--en:8090c07d-->
## Método de Euler en la ODE de flujo de probabilidad

<!--en:5d08d962-->
Una ODE se resuelve numéricamente mediante muchos pasos rectos pequeños. El *método de Euler* (:numref:`sec_mdl-euler-runge-kutta`) divide el tiempo de $1$ a $0$ en $K$ pasos iguales y en cada uno desplaza el punto en sentido contrario a la velocidad, $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/K$, en $t = 1, 1 - 1/K, \ldots, 1/K$. ¿Cuántos pasos necesita el flujo? Resulta difícil razonar sobre datos arbitrarios, así que partimos de datos en los que la respuesta es evidente y avanzamos de forma progresiva, como hacen :citet:`Nakkiran.Bradley.Zhou.ea.2025`.

<!--en:95c35aa1-->
### De un punto a la media de los datos

<!--en:4e3536d0-->
Supongamos que los datos consisten en un único punto $\mathbf{x}_0$. En la trayectoria lineal ($\alpha_t = 1 - t$, $\sigma_t = t$), un punto $\mathbf{x}$ en el instante $t$ contiene el ruido $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}_0)/t$ y se mueve con velocidad $\boldsymbol\epsilon - \mathbf{x}_0 = (\mathbf{x} - \mathbf{x}_0)/t$. Toda trayectoria es una línea recta hacia $\mathbf{x}_0$ a velocidad constante, y un solo paso de Euler de longitud uno, $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbf{x}_0$, resulta exacto. Con dos puntos de datos, el campo es el promedio de dos campos rectilíneos de este tipo ponderado por la distribución a posteriori, y las trayectorias se curvan allí donde la distribución a posteriori pasa de un punto al otro (:numref:`subsec_mdl-fm-two-point`).

<!--en:9efebc2a-->
Cualquier distribución es una mezcla de masas puntuales, y sus trayectorias se curvan donde la distribución a posteriori está indecisa. En $t = 1$ está por completo indecisa. Un punto de ruido puro no revela nada sobre el punto limpio del que proviene, de modo que la distribución a posteriori coincide con la distribución a priori y

<!--en:bfa66923-->
Por tanto, un solo paso de Euler de longitud uno lleva cualquier punto inicial a la media de los datos. En nuestra mezcla podemos predecir el resultado antes de ejecutar nada: $0.5\,(-2.5, -1.5) + 0.3\,(2.5, -1.5) + 0.2\,(0, 2.5) = (-0.5, -0.7)$, un punto situado entre los modos, a más de cuatro desviaciones estándar del más cercano. Para observar el efecto de añadir más pasos, ejecutamos el método de Euler sobre el campo exacto de la mezcla en la trayectoria lineal, `mix.velocity`, desde cinco puntos iniciales fijos (el origen y cuatro puntos a distancia $1.5$ de él) con uno, diez y cien pasos.

<!--en:29bfa2e1-->
La columna de un paso confirma la predicción: los cinco puntos iniciales caen en $(-0.50, -0.70)$, donde no hay datos. Diez pasos ya sitúan cada punto inicial dentro de un modo, a una distancia aproximada de $0.2$ del destino de cien pasos, y siempre del lado cercano, más próximo a la media de los datos; los pasos gruesos conservan algo del error de un solo paso. Observemos ahora a *qué* modo llega cada punto inicial. El origen, el punto situado debajo y el de la izquierda terminan todos en el modo de mayor peso; el de la derecha, en el modo derecho; y el de arriba, en el modo superior. Aquí actúa la conservación de la masa: la mitad de la gaussiana estándar debe terminar en el modo de peso un medio, de modo que ese modo recoge la mayor región de puntos iniciales, incluido en este caso el centro de la gaussiana. Los puntos finales tampoco coinciden con los centros de los modos. El origen termina en $(-1.98, -1.30)$, aproximadamente a una desviación estándar de un modo respecto a su centro. El flujo es una aplicación del ruido a los datos, y cada punto inicial tiene su propia muestra.

<!--en:b4103b81-->
### Coordenadas para cualquier trayectoria

<!--en:8f2bb8b1-->
Los pasos de Euler en $t$ dependen de la trayectoria. En la trayectoria VP, el nivel de ruido sigue siendo $\sigma_t = 0.96$ en $t = 0.5$ y desciende hasta $0.32$ en $t = 0.1$ (:numref:`sec_diffusion-gaussian-paths`): la primera mitad del tiempo apenas elimina ruido, y dos tercios desaparecen en los dos quintos siguientes. Un paso en $t$ avanza a la tasa que encuentra en su inicio, y sobre una curva así un paso largo se desvía mucho (ejercicio :exref:`ex_integration-coordinates`). Por ello, el muestreador de la biblioteca da sus pasos en coordenadas en las que toda trayectoria gaussiana adopta la misma forma. Dividamos la trayectoria por $\alpha_t$:

<!--en:d911a327-->
En estas coordenadas los datos conservan su escala y solo crece el ruido, desde $\bar\sigma = 0$ en los datos hasta $\bar\sigma = \infty$ en el ruido puro. Toda trayectoria se convierte en la trayectoria de explosión de varianza (VE) de la :numref:`sec_diffusion-gaussian-paths`, la misma que recorrió la escalera con recocido, y $\bar\sigma$ es su nivel de ruido. :citet:`Karras.Aittala.Aila.ea.2022` muestrean todas las trayectorias de este modo. Aquí la barra indica división por $\alpha_t$, no el cuadrado que representa en $\bar\alpha_t = \alpha_t^2$ en DDPM (:numref:`tab_diffusion-notation`). A lo largo de una trayectoria condicional, $\bar{\mathbf{x}}$ se mueve en línea recta respecto a $\bar\sigma$ con pendiente $\boldsymbol\epsilon$. El campo marginal es el promedio a posteriori de estas pendientes, es decir, la predicción del ruido:

<!--en:c97c14fa-->
Al tomar la media a posteriori de la primera ecuación se obtiene $\bar{\mathbf{x}}_t = \hat{\mathbf{x}}_0 + \bar\sigma_t \hat{\boldsymbol\epsilon}$, de modo que un paso de Euler desde $\bar\sigma_t$ hasta $\bar\sigma_s$ da $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$; al multiplicar por $\alpha_s$,

<!--en:15fd5d90-->
Así, cada paso predice el punto limpio y el ruido, y los sitúa en el nivel siguiente. En la :numref:`sec_diffusion-samplers` volveremos a encontrar esta actualización con el nombre de DDIM. En la trayectoria lineal coincide con el propio paso de Euler en $t$, como se comprueba al sustituir $\mathbf{x}_t = (1 - t)\hat{\mathbf{x}}_0 + t\hat{\boldsymbol\epsilon}$ en $\mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$. En otras trayectorias constituye un método distinto y, para datos formados por un único punto, es exacto con cualquier longitud de paso, mientras que el paso de Euler en $t$ sobre la trayectoria VP anterior queda muy lejos (ejercicio :exref:`ex_integration-coordinates`).

<!--en:df5a835b-->
`ode_sample` recorre estos pasos a lo largo de una lista de niveles $\bar\sigma$, que `sigma_bars` calcula a partir de la cuadrícula en $t$ de la trayectoria. En el ruido puro, $\bar\sigma$ es infinito y $\bar{\mathbf{x}}$ no está definido, pero el paso solo necesita $\hat{\mathbf{x}}_0$ y $\hat{\boldsymbol\epsilon}$, que el predictor calcula a partir del propio ruido; por ello, el primer paso parte de $\mathbf{x}$.

<!--en:e100c2ed-->
Un muestreador necesita $\hat{\mathbf{x}}_0$ y $\hat{\boldsymbol\epsilon}$ en cualquier par $(\alpha, \sigma)$, y `make_pred` convierte una red entrenada de cualquier tipo en un predictor de esa forma. En esta sección cada red se ejecuta sobre su propia trayectoria, de modo que `make_pred` solo transforma su predicción en dicho par. En secciones posteriores ejecutaremos una red sobre la cuadrícula de otra trayectoria; en ese caso, `make_pred` busca primero el instante de la trayectoria propia de la red con el mismo log-SNR (mediante bisección en `time_at`) y reescala el punto a esa trayectoria. Un modelo de ruido tiene un punto ciego. En el ruido puro, con $\alpha = 0$, el punto limpio $\hat{\mathbf{x}}_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ no está definido, por lo que un modelo de ruido no puede iniciar un muestreador en la trayectoria lineal; en la trayectoria VP, en cambio, $\alpha$ sigue siendo positivo, alrededor de $0.007$ en $t = 1$, y es allí donde lo usamos.

<!--en:fcd347d3-->
### El campo aprendido

<!--en:7d579c3a-->
¿Se comporta la red de velocidad entrenada como el campo exacto, cayendo en la media de los datos tras un paso y en los modos tras diez? La ejecutamos desde $2{,}000$ puntos iniciales de la gaussiana estándar con uno, diez y cien pasos de `ode_sample`. Dos filas adicionales facilitan la lectura de las cifras: $2{,}000$ muestras de los propios datos (los puntos grises de la gráfica) y el oráculo con los mismos diez pasos desde los mismos puntos iniciales. Por último, la celda ejecuta `ode_sample` con el oráculo frente al bucle de Euler directo con `mix.velocity`. En la trayectoria lineal ambos dan pasos idénticos, por lo que deben coincidir salvo error de redondeo.

<!--en:19ba1928-->
Un solo paso colapsa todos los puntos iniciales sobre la media de los datos $\approx (-0.5, -0.7)$ (salvo un pequeño error de aproximación de la red de unas pocas centésimas en $t = 1$). Diez pasos de Euler separan los tres modos con pesos cercanos a $0.5, 0.3, 0.2$, pero dejan $\approx 3\%$ de puntos desviados (frente a entre $1.1\%$ y $1.5\%$ en los datos reales) y estrechan ligeramente la dispersión dentro de cada modo ($0.45$ frente a entre $0.48$ y $0.49$). Al ejecutar 10 pasos de Euler con el `oracle` exacto se obtienen los mismos pesos de los modos (con una diferencia menor de $0.003$) y una dispersión de $0.46$. El campo exacto estrecha los modos casi tanto como la red, por lo que ese estrechamiento proviene del solucionador. Los puntos desviados tienen dos fuentes: el oráculo deja entre un $2\%$ y un $3\%$, más que los datos pero menos que la red, de modo que contribuyen tanto el solucionador como la red. Con 100 pasos de Euler, la red aprendida iguala la proporción de puntos desviados ($\approx 1.3\%$), la dispersión y los pesos de los modos de los datos reales dentro del error de Monte Carlo, mientras que `ode_sample` sobre el oráculo exacto coincide con el bucle de Euler explícito hasta la exactitud de punto flotante de precisión simple ($10^{-4}$).

<!--en:0dd21ccd-->
## La cadena ancestral y la SDE inversa

<!--en:134342a1-->
DDPM muestrea de otra manera. Ejecuta la cadena inversa de la :numref:`fig_diffusion-forward-reverse`, un paso con ruido a la vez, desde $t = 1$ hasta $t = 0$. ¿Por qué debería funcionar una cadena de pasos con ruido y cómo se relaciona con el flujo?

<!--en:1292cc6b-->
### El paso ancestral

<!--en:6cde4c64-->
La inversión de un paso directo pequeño es casi gaussiana :cite:`sohl2015deep`, y dado el punto limpio es exactamente gaussiana. Para $s < t$, la regla de Bayes hace que $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ sea proporcional al producto de dos gaussianas en $\mathbf{x}_s$, el paso directo $q(\mathbf{x}_t \mid \mathbf{x}_s)$ y la adición de ruido $q(\mathbf{x}_s \mid \mathbf{x}_0)$, por lo que es gaussiana con una media lineal en $\mathbf{x}_t$ y $\mathbf{x}_0$. El paso de Ho et al. sustituye $\mathbf{x}_0$ por $\hat{\mathbf{x}}_0$ en esa media y añade ruido nuevo con la varianza $\beta = 1 - \alpha_t^2/\alpha_s^2$ que introduce el paso directo de $s$ a $t$. Se denomina *ancestral* porque cada $\mathbf{x}_s$ se extrae dado su padre $\mathbf{x}_t$, como en el muestreo ancestral de un modelo gráfico. En la trayectoria VP, al sustituir $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ y el score $\nabla \log p_t = -\hat{\boldsymbol\epsilon}/\sigma_t$ en la media y simplificar, el paso queda

<!--en:24bff9d3-->
¿Se trata de un muestreador nuevo o del anterior con ruido añadido? Resulta instructivo desarrollar $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ y conservar los términos de primer orden en $\beta$, junto con el ruido $\sqrt\beta\, \mathbf{z}$. El paso se divide entonces en dos partes:

<!--en:5444b49e-->
El término entre corchetes es el paso de Langevin $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\, \boldsymbol\xi$ de la :numref:`sec_diffusion-denoising` con tamaño de paso $h = \beta$ sobre la densidad $p_t$: deja $p_t$ invariante y atrae de vuelta hacia ella los puntos desviados. El segundo término es un paso de Euler de la ODE de flujo de probabilidad desde $t$ hacia atrás hasta $s$. En la trayectoria VP, la velocidad marginal es $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$: es la identidad entre score y velocidad de la :numref:`sec_diffusion-gaussian-paths` con $\dot\alpha_t/\alpha_t = -\beta(t)/2$ y $\alpha_t^2 + \sigma_t^2 = 1$. Aquí $\beta(t) = 0.1 + 19.9\, t$ es la tasa de la programación VP, y un paso corto cumple $\beta \approx \beta(t)\, (t - s)$. Por tanto, el paso de Euler desde $t$ hasta $s$ desplaza el punto en $-(t - s)\, \mathbf{u}_t = \tfrac12 \beta(t)\, (t - s)\, (\mathbf{x}_t + \nabla \log p_t) \approx \tfrac{\beta}{2} (\mathbf{x}_t + \nabla \log p_t)$, que es el segundo término. Un paso ancestral es un paso de flujo más una corrección de Langevin al nivel de ruido actual. La cadena hace lo mismo que la ODE, y su mitad de Langevin atrae los puntos de vuelta hacia $p_t$, lo que puede corregir parte de un error anterior; si esto ocurre en la práctica se mide en la :numref:`sec_diffusion-samplers`, donde la :numref:`fig_diffusion-two-samplers` traza trayectorias deterministas y con ruido desde los mismos puntos iniciales.

<!--en:12dbc865-->
### La SDE inversa

<!--en:46c430fc-->
En tiempo continuo la inversión se vuelve exacta. Ningún código de esta sección necesita ese límite, pero los artículos formulan sus muestreadores con esta notación, por lo que conviene presentarla brevemente. Una *ecuación diferencial estocástica* (en inglés, stochastic differential equation, SDE) $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ es una forma abreviada del límite, cuando $\Delta t \to 0$, de los pasos

<!--en:65baf2b6-->
una *deriva* (en inglés, drift) determinista $\mathbf{f}$ más ruido gaussiano cuya varianza crece en proporción al paso temporal. La cadena directa de DDPM es un paso de este tipo con $\Delta t = 1/T$, $\mathbf{f} = -\tfrac12 \beta(t)\, \mathbf{x}$ y $g^2 = \beta(t)$, porque $\sqrt{1 - \beta_k} \approx 1 - \beta_k/2$ y $\beta_k \approx \beta(t)\, \Delta t$. :citet:`Anderson.1982` demostró que un proceso así se invierte, desde $t = 1$ hasta $t = 0$, mediante los pasos $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p_t(\mathbf{x})]\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ en el límite $\Delta t \to 0$: en ese límite tienen las mismas distribuciones marginales $p_t$ que el proceso directo. Los artículos escriben esta inversión como una SDE en la que el tiempo avanza hacia atrás,

<!--en:82da04d9-->
donde $d\bar{\mathbf{W}}$ representa el ruido nuevo de cada paso hacia atrás. ¿Por qué comparten ambas sus distribuciones marginales? Sus pasos hacia atrás difieren en $\tfrac12 g^2 \nabla \log p_t\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$, que es un paso de Langevin de tamaño $h = g^2 \Delta t$ sobre $p_t$, y un paso de Langevin deja $p_t$ invariante: es la descomposición del paso ancestral, en tiempo continuo. Para la trayectoria VP, la ODE de la derecha es $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$, la ODE de flujo de probabilidad (:eqref:`eq_diffusion-flow-ode`) de esa trayectoria. Los pasos invertidos toman la forma $\mathbf{x} + \tfrac12 \beta(t) \Delta t\, \mathbf{x} + \beta(t) \Delta t\, \nabla \log p_t + \sqrt{\beta(t) \Delta t}\, \mathbf{z}$, que es el paso ancestral desarrollado con $\beta = \beta(t)\, \Delta t$: la cadena ancestral es, a primer orden, la discretización más sencilla de la SDE inversa, el método de Euler-Maruyama (:numref:`sec_mdl-euler-maruyama`). Entre la ODE, que no añade ruido, y la SDE existe toda una familia de muestreadores con las mismas marginales: cuanto más ruido inyecta un muestreador, más intenso es el término de score en su deriva que contrarresta la dispersión adicional (:numref:`sec_mdl-time-reversal`, :numref:`fig_mdl-dyn-lambda-family`).

<!--en:7cf3032f-->
`ancestral_sample` da el paso exacto, no su forma de primer orden, sobre cualquier trayectoria y con cualquier predictor `pred(x, alpha, sigma) -> (x0, eps)`. Se desplaza a la media de $\mathbf{x}_s$ dados $\mathbf{x}_t$ y $\hat{\mathbf{x}}_0$, y añade ruido con la varianza $\sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ del paso directo de $s$ a $t$, que en la trayectoria VP equivale a $\beta$.

<!--en:77c5d3dd-->
Ejecutamos doscientos pasos de la cadena con el modelo de ruido, desde los mismos $2{,}000$ puntos iniciales que en el flujo. Ho et al. utilizaron mil pasos para imágenes; en el plano, doscientos bastan de sobra.

<!--en:a12f50ed-->
La cadena recupera los tres modos con los pesos correctos, salvo el error de muestreo de $2{,}000$ puntos, y sus puntos desviados se mantienen en torno al uno por ciento o por debajo, como los del flujo con cien pasos.

<!--en:05668a05-->
## Muestras de ambos muestreadores

<!--en:33d87545-->
Hasta ahora cada muestreador se ejecutó una sola vez sobre $2{,}000$ puntos, demasiado pocos para distinguir un error de la red del azar de la realización aleatoria. Comparamos ahora la red con el oráculo en condiciones idénticas: $20{,}000$ puntos iniciales, doscientos pasos ancestrales del modelo de ruido y cien pasos de Euler del modelo de velocidad, cada uno repetido con `oracle` en lugar de la red desde los mismos puntos iniciales y, para la cadena, con el mismo ruido inyectado. Así, cualquier diferencia entre una fila de la red y su fila del oráculo se debe únicamente a la red. Con este tamaño muestral, el peso de cada modo tiene un error estándar de aproximadamente $0.0035$. La celda también cuenta los puntos iniciales que la red y el oráculo envían a modos distintos.

<!--en:294cc471-->
En ambos muestreadores, la red entrenada y el oráculo exacto solo envían entre un $0.2\%$ y un $0.5\%$ de los 20 000 puntos iniciales a modos distintos, y el peso de cada modo en una ejecución de la red difiere en menos de $0.004$ del de su ejecución emparejada con el oráculo (del orden del error estándar binomial $\approx 0.0035$). Ambos muestreadores igualan además la dispersión de los datos reales (con una diferencia menor de $0.01$) y la fracción de puntos desviados ($\approx 1.1\%$, la cola gaussiana más allá de $3s$).

<!--en:04b63e24-->
Con entre 100 y 200 pasos sobre la mezcla, la ODE determinista y la cadena ancestral estocástica logran una exactitud distribucional prácticamente idéntica. Se diferencian en sus propiedades estructurales: la ODE de flujo de probabilidad define una biyección determinista e invertible entre el ruido $\mathbf{x}_1$ y los datos $\mathbf{x}_0$, lo que permite la interpolación latente y la evaluación exacta de la verosimilitud, mientras que la cadena ancestral inyecta ruido de Langevin que puede amortiguar los errores de discretización o de score a lo largo de la trayectoria (:numref:`sec_diffusion-samplers`). La :numref:`tab_diffusion_models` resume cómo los principales modelos generativos de este capítulo combinan una trayectoria, un objetivo y un muestreador.

<!--en:7f7788bc-->
:Los modelos de este capítulo: el objetivo y la trayectoria con los que se entrena la red, y el muestreador que produce los datos.

<!--en:49e62904-->
| modelo | objetivo y trayectoria | muestreador | dónde |

<!--en:ba306d9b-->
| modelo de score de eliminación de ruido | el score $-\boldsymbol\epsilon/\sigma$, en un solo nivel | dinámica de Langevin | :numref:`sec_diffusion-denoising` |

<!--en:10c9ea6d-->
| red de score condicionada al ruido | el score en cada nivel de una escalera en la trayectoria VE, ponderado por $\tilde\sigma^2$ | dinámica de Langevin con recocido | :numref:`sec_diffusion-gaussian-paths` |

<!--en:722fa829-->
| DDPM | $\boldsymbol\epsilon$ en la trayectoria VP | la cadena ancestral o la ODE de flujo de probabilidad | :numref:`sec_diffusion-gaussian-paths`, aquí |

<!--en:b4f11a93-->
| flow matching, rectified flow | $\boldsymbol\epsilon - \mathbf{x}_0$ en la trayectoria lineal | pasos de Euler en la ODE de flujo de probabilidad | :numref:`sec_diffusion-gaussian-paths`, aquí |

<!--en:23f12ad9-->
| predicción de $\mathbf{v}$ | $\mathbf{v}$ en la trayectoria coseno | cualquiera de los dos | :numref:`sec_diffusion-gaussian-paths`, :numref:`sec_diffusion-design-space` |

<!--en:7a36f1cc-->
| EDM | el punto limpio en la trayectoria VE, reescalado por nivel de ruido | un solucionador de segundo orden de la ODE de flujo de probabilidad | :numref:`sec_diffusion-samplers`, :numref:`sec_diffusion-design-space` |

<!--en:c622172e-->
En la :numref:`sec_diffusion-images` pasamos de dos dimensiones a imágenes de $28 \times 28$, donde no se dispone de un oráculo exacto y cada evaluación de la función requiere una pasada hacia adelante por una U-Net convolucional.

<!--en:30ac03ff-->
## Resumen

<!--en:5d8ea303-->
La velocidad marginal $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \mid \mathbf{x}_t = \mathbf{x}]$ satisface la ecuación de continuidad $\partial_t p_t + \nabla \cdot (p_t \mathbf{u}_t) = 0$ junto con la densidad marginal $p_t$, de modo que integrar la ecuación diferencial ordinaria de flujo de probabilidad $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ desde $t = 1$ hasta $t = 0$ transporta $\mathcal{N}(\mathbf{0}, \mathbf{I})$ hacia $p_0$ y conserva los pesos de los modos. Aunque un solo paso de Euler de $t = 1$ a $t = 0$ colapsa todo punto inicial en la media de los datos $\mathbb{E}[\mathbf{x}_0]$, trabajar en las coordenadas reescaladas $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ y $\bar\sigma = \sigma_t/\alpha_t$ reduce toda trayectoria gaussiana a la ODE común $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$, cuyo paso de Euler adopta la forma $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$. A primer orden en la varianza del paso $\beta$, el paso ancestral estocástico de DDPM se descompone en este paso de Euler del flujo de probabilidad más un paso de Langevin sobre $p_t$, lo que corresponde a una discretización de Euler-Maruyama de la ecuación diferencial estocástica inversa en el tiempo de Anderson.

<!--en:2294243a-->
## Ejercicios

<!--en:0c014eac-->
1. **Un paso en dos sistemas de coordenadas.**
    1. En la trayectoria lineal, demuestre que el paso $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ es igual al paso de Euler $\mathbf{x}_t - (t - s)\, \mathbf{u}_t(\mathbf{x}_t)$ en $t$.
    1. Suponga que los datos consisten en un único punto $\mathbf{x}_0 = \mathbf{0}$, en cualquier trayectoria gaussiana. Demuestre que $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma_t$, que la trayectoria exacta que pasa por $\mathbf{x}_t$ es $\mathbf{x}_s = (\sigma_s/\sigma_t)\, \mathbf{x}_t$ y que el paso del primer apartado la sigue con exactitud para todo $s < t$.
    1. En la trayectoria VP, la velocidad marginal de estos datos es $\mathbf{u}_t(\mathbf{x}) = (\dot\sigma_t/\sigma_t)\, \mathbf{x}$, con $d\sigma_t^2/dt = \beta(t)\, \alpha_t^2$ y $\beta(t) = 0.1 + 19.9\, t$. Dé un paso desde $t = 0.5$, donde $\alpha_t \approx 0.28$ y $\sigma_t \approx 0.96$, hasta $s = 0.1$, donde $\sigma_s \approx 0.32$. ¿Por qué factor multiplica el paso de Euler en $t$ a $\mathbf{x}$ y por qué factor debería hacerlo? ¿Qué sugiere esto sobre las coordenadas en las que debería trabajar un muestreador con pocos pasos?
   :exlabel:`ex_integration-coordinates`

<!--en:ef6c7b02-->
1. **El paso ancestral a primer orden para datos gaussianos.** ● Suponga que los datos siguen $\mathcal{N}(\mathbf{0}, v_0 \mathbf{I})$, de modo que en la trayectoria VP se tiene $p_t = \mathcal{N}(\mathbf{0}, v_t \mathbf{I})$ con $v_t = \alpha_t^2 v_0 + \sigma_t^2$.
    1. Demuestre que un paso ancestral de la :eqref:`eq_diffusion-ancestral-score` desde $t$ hasta $s$ con el score exacto y $\beta = 1 - \alpha_t^2/\alpha_s^2$ lleva $p_t$ a $\mathcal{N}\big(\mathbf{0}, (v_s + \delta)\mathbf{I}\big)$ con $\delta = \beta^2 (1/v_t - 1)/(1 - \beta)$.
    1. ¿Para qué datos es exacto el paso? ¿Es la varianza demasiado grande o demasiado pequeña para datos más estrechos que la gaussiana estándar, como una componente de la mezcla con $v_0 = 0.25$?
    1. ¿Cómo cambia el error acumulado a lo largo de la cadena cuando la cuadrícula se refina al doble de pasos, cada uno con aproximadamente la mitad de $\beta$?
   :exlabel:`ex_gaussian-paths-ancestral-first-order`

<!--en:62048611-->
1. **Tamaño de paso e inversión gaussiana.** ● La cadena ancestral utiliza transiciones gaussianas, que se justifican para pasos pequeños. Este problema mide cuán pequeños deben ser. Denote por $\sigma_{t|s}^2 = \sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ la varianza del paso hacia adelante de $s$ a $t > s$.
    1. Demuestre que la inversión exacta es la mezcla $q(\mathbf{x}_s \mid \mathbf{x}_t) = \mathbb{E}_{\mathbf{x}_0 \mid \mathbf{x}_t}\big[q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)\big]$ y que su covarianza es $\tau^2 \mathbf{I} + c^2\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$, donde $\tau^2 = \sigma_{t|s}^2 \sigma_s^2/\sigma_t^2$ es la varianza de $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ y $c = \alpha_s \sigma_{t|s}^2/\sigma_t^2$ es el coeficiente de $\mathbf{x}_0$ en su media.
    1. Suponga que los datos toman los valores $\pm 1$ con igual probabilidad en una dimensión y sea $x_t = 0$. Demuestre que la inversión es la mezcla equiprobable de $\mathcal{N}(\pm c, \tau^2)$, que es bimodal exactamente cuando $\zeta^2 = c^2/\tau^2$ supera uno, y que $\zeta^2 = \alpha_s^2 \sigma_{t|s}^2 / (\sigma_t^2 \sigma_s^2)$. ¿Cómo disminuye $\zeta$ a medida que se refina el paso $t - s$?
    1. Evalúe $\zeta$ en la trayectoria VP desde $t = 0.5$ hasta $s = 0.495$, $0.45$ y $0.3$, y para un paso desde $t = 0.3$ hasta $s = 0$. ¿Qué inversiones son bimodales? ¿Qué produce una transición gaussiana con la media óptima en $x_t = 0$ en el último caso y qué debería producir?
   :exlabel:`ex_gaussian-paths-gaussian-reversal`

<!--en:b637d11e-->
1. [code] **Tiempo de decisión.** ● ¿En qué punto de la trayectoria decide una muestra su modo? :citet:`Biroli.Bonnaire.deBortoli.ea.2024` miden esto mediante clonación: se parte de un punto de $p_t$, se ejecutan dos copias de la cadena inversa con ruido independiente y se registra si terminan en el mismo modo.
    1. Extraiga $2{,}000$ puntos limpios, añádales ruido hasta obtener $\mathbf{x}_t$ en la trayectoria VP para $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$, y ejecute dos copias de `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)` desde cada uno con aproximadamente $200\, t$ pasos. Represente gráficamente la fracción $\varphi(t)$ de pares cuyos extremos tienen la misma media más cercana. ¿A qué valor se aproxima $\varphi$ cuando $t \to 1$ y por qué?
    1. Sea $\Lambda$ el mayor valor propio de la covarianza de los datos. Biroli et al. definen el tiempo de especiación mediante $\alpha_t^2 \Lambda = 1$, donde la señal a lo largo de la dirección principal dominante deja de dominar al ruido. Calcúlelo para la mezcla y compárelo con su curva y con la escalera de recocido de la :numref:`sec_diffusion-gaussian-paths`, cuyos niveles gruesos determinaban los pesos de los modos. El ejercicio :exref:`ex_mdl-flow-matching-transport-late-decisions` de la :numref:`sec_mdl-flow-matching-transport` y el ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` de la :numref:`sec_mdl-fokker-planck-probability-flow` abordan la misma cuestión para dos modos en una dimensión.
   :exlabel:`ex_gaussian-paths-commitment-time`

<!--en:f35e681c-->
1. **Misma razón, mismo flujo.** ● Considere dos trayectorias gaussianas cuyos coeficientes se relacionan mediante $\alpha^B_t = c_t\, \alpha^A_t$ y $\sigma^B_t = c_t\, \sigma^A_t$ para una función positiva suave $c_t$, de modo que tienen el mismo log-SNR en todo instante.
    1. Demuestre que $p^B_t(\mathbf{y}) = c_t^{-d}\, p^A_t(\mathbf{y}/c_t)$. Use la identidad score-velocidad de la :numref:`sec_diffusion-gaussian-paths`, $\mathbf{u}_t(\mathbf{x}) = (\dot\alpha_t/\alpha_t)\, \mathbf{x} - \big(\sigma_t \dot\sigma_t - \sigma_t^2 \dot\alpha_t/\alpha_t\big) \nabla \log p_t(\mathbf{x})$, para demostrar que $\mathbf{u}^B_t(\mathbf{y}) = (\dot c_t / c_t)\, \mathbf{y} + c_t\, \mathbf{u}^A_t(\mathbf{y}/c_t)$. Concluya que las trayectorias de la ecuación diferencial ordinaria de flujo de probabilidad se relacionan mediante $\mathbf{y}_t = c_t\, \mathbf{x}_t$.
    1. Sea $\tau(t)$ una función creciente. Demuestre que la trayectoria $p_{\tau(t)}$ está generada por el campo $\dot\tau(t)\, \mathbf{u}_{\tau(t)}$, con las mismas trayectorias que $\mathbf{u}$.
    1. Encuentre el cambio de tiempo $\tau(t)$ para el cual la trayectoria coseno $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ en el instante $\tau(t)$ tiene el log-SNR de la trayectoria lineal en el instante $t$, y demuestre que $c_t = 1/\sqrt{(1 - t)^2 + t^2}$. ¿En qué punto de la trayectoria es mayor el cambio de escala?
    1. ¿Qué hace la ecuación diferencial ordinaria de flujo de probabilidad de la trayectoria coseno con datos distribuidos según $\mathcal{N}(\mathbf{0}, \mathbf{I})$ y por qué? ¿Qué hace la de la trayectoria lineal con los mismos datos?
   :exlabel:`ex_gaussian-paths-same-ratio-same-flow`

<!--en:709ed053-->
[Discusiones](https://d2l.discourse.group/t/36889)

<!--en:b17891ec-->
Integración en tiempo inverso: ODE y cadenas ancestrales<br>**ecuación de continuidad · ODE de flujo de probabilidad · pasos de Euler y media de los datos · coordenadas independientes de la trayectoria · cadena ancestral y SDE inversa**

<!--en:acdd0d69-->
::: {.slide title="Por qué seguir un campo de velocidades recupera los pesos de los modos"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:28a851ed-->
- **Fallo de Langevin a nivel fijo:** Los scores locales $\nabla\log p(\mathbf{x})$ mantienen $p$ estacionaria una vez alcanzada, pero ofrecen un flujo global nulo a través de los valles de $10\text{--}12$ nats que separan los modos.

<!--en:e9eb191e-->
- **Transporte continuo desde una distribución a priori conocida:** La integración en tiempo inverso transporta una distribución a priori conocida $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ de forma continua a lo largo de $p_t$ hasta $p_0$.

<!--en:d51d7799-->
- **Conservación de la masa de probabilidad:** Como no se crean ni se destruyen trayectorias, la fracción de puntos iniciales gaussianos que terminan en el modo $k$ es igual a $\pi_k$.

<!--en:98b92a54-->
::: {.slide title="Dos predictores entrenados y el oráculo exacto"}

<!--en:5e7332f1-->
[Configuración experimental]{.kicker}

<!--en:29220287-->
Para separar el error de discretización del error de aproximación de la red neuronal, se comparan dos modelos `TimeMLP(256, 3)` entrenados frente al oráculo exacto de la mezcla (`oracle`):

<!--en:78aeab7a-->
- **Red de velocidad en trayectoria lineal (`ema_v`):** Entrenada sobre $\boldsymbol\epsilon - \mathbf{x}_0$ a lo largo de $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$; alcanza el mínimo teórico de la pérdida de velocidad ($\approx 4.91$).

<!--en:e7103092-->
- **Red de ruido en trayectoria VP (`ema_eps`):** Entrenada sobre $\boldsymbol\epsilon$ con el esquema de preservación de varianza; alcanza el mínimo teórico de la pérdida de ruido ($\approx 0.54$).

<!--en:578bde99-->
- **Oráculo a posteriori exacto (`oracle`):** Evalúa en forma cerrada las medias a posteriori $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ de la mezcla en cualquier $(\mathbf{x}, \alpha_t, \sigma_t)$.

<!--en:81bee7cd-->
::: {.slide title="Conservación de la masa y ecuación de continuidad"}

<!--en:5ebecffe-->
[Transporte de probabilidad]{.kicker}

<!--en:18c20a3a-->
- **Vector de flujo de masa $\mathbf{J}_t = p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})$:** Mide la masa de probabilidad que atraviesa una superficie unitaria por unidad de tiempo; su divergencia negativa es la tasa de incremento de la densidad.

<!--en:8cd80059-->
- **Teorema del transporte marginal exacto:** Si $(p_t, \mathbf{u}_t)$ satisfacen la ecuación de continuidad, las partículas que parten de $\mathbf{x}_1 \sim p_1$ y evolucionan según $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ tienen la densidad marginal exacta $\mathbf{x}_t \sim p_t$ para todo $t \in [0, 1]$.

<!--en:5a7e8b25-->
::: {.slide title="Demostración: la velocidad marginal satisface la continuidad"}

<!--en:bd547dcc-->
[De las nubes condicionales a la densidad marginal]{.kicker}

<!--en:5476d0df-->
- **Paso 1: Conservación condicional:** Para cada $\mathbf{x}_0$ fijo, la nube gaussiana $p_t(\mathbf{x} \mid \mathbf{x}_0)$ satisface $\partial_t p_t(\mathbf{x} \mid \mathbf{x}_0) = -\nabla \cdot \big(p_t(\mathbf{x} \mid \mathbf{x}_0)\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big)$.

<!--en:12a5ca55-->
- **Paso 2: Promedio mediante la regla de Bayes:** Al usar $p(\mathbf{x}_0)p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$, se extrae $p_t(\mathbf{x})$ fuera de la esperanza y se obtiene $\partial_t p_t = -\nabla \cdot (p_t\mathbf{u}_t)$ por linealidad.

<!--en:c0ff42dd-->
::: {.slide title="Por qué las trayectorias de la ODE nunca cruzan las líneas condicionales"}

<!--en:239731d1-->
[Geometría de la ODE de flujo de probabilidad]{.kicker}

<!--en:d7717dce-->
- **Las líneas condicionales se cruzan por todas partes:** Los segmentos rectilíneos $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ procedentes de distintos modos se intersecan en todo $\mathbb{R}^d \times (0, 1)$.

<!--en:9da3e09a-->
- **Las trayectorias marginales de la ODE nunca se intersecan:** Como $\mathbf{u}_t(\mathbf{x})$ asigna un único vector de velocidad a cada $(\mathbf{x}, t)$, la unicidad de Picard-Lindelöf curva las trayectorias alrededor de los cruces y forma una biyección suave $\mathcal{N}(\mathbf{0}, \mathbf{I}) \leftrightarrow p_0$.

<!--en:fc540905-->
::: {.slide title="El método de Euler y el colapso a la media en un solo paso"}

<!--en:f8432f18-->
[Discretización de la ODE de flujo de probabilidad]{.kicker}

<!--en:183fe896-->
- **Discretización de Euler:** $\mathbf{x}_{t_{k-1}} = \mathbf{x}_{t_k} - \frac{1}{K}\mathbf{u}_{t_k}(\mathbf{x}_{t_k})$ a lo largo de $K$ pasos.

<!--en:c60ce480-->
- **Por qué $K = 1$ colapsa con datos generales:** En $t = 1$, $\mathbf{x}_1 = \boldsymbol\epsilon$ es independiente de $\mathbf{x}_0$, por lo que la media a posteriori es la media global de los datos $\mathbb{E}[\mathbf{x}_0]$ y un único paso de Euler envía **todos los puntos iniciales** a $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$.

<!--en:ab9a783f-->
::: {.slide title="Seguimiento de cinco puntos iniciales con 1, 10 y 100 pasos de Euler"}

<!--en:c3906c83-->
[Trayectorias del campo de velocidad exacto]{.kicker}

<!--en:fc7bd0f5-->
Al integrar el campo exacto de la mezcla `mix.velocity` desde cinco puntos iniciales fijos, el origen $(0, 0)$ y $(\pm 1.5, 0), (0, \pm 1.5)$, se observa cómo la curvatura en varios pasos divide la distribución a priori:

<!--en:5ffa2c6d-->
- **1 paso:** Los cinco puntos iniciales colapsan de forma idéntica sobre $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$, en el valle vacío entre los modos.

<!--en:cc9c734c-->
- **10 frente a 100 pasos:** Con 10 pasos, cada trayectoria ya se ha decantado por un modo (a $\approx 0.2$ de su punto final con 100 pasos, ligeramente sesgada hacia la media global).

<!--en:8f664d33-->
- **Cuencas de atracción con conservación de masa:** Tres de los cinco puntos iniciales (incluido el origen) fluyen hacia el modo de mayor peso ($\pi_1 = 0.5$ en $(-2.5, -1.5)$), mientras que $(1.5, 0)$ fluye al modo 2 y $(0, 1.5)$ al modo 3.

<!--en:d7075b8c-->
::: {.slide title="Coordenadas independientes de la trayectoria: reescalado por α_t"}

<!--en:8278fb79-->
[Unificación de la integración de la ODE entre esquemas]{.kicker}

<!--en:ba7a3e65-->
- **Coordenadas VE universales (Karras et al., 2022):** Al dividir $\mathbf{x}_t$ por $\alpha_t$ con razón de ruido $\bar\sigma_t = \sigma_t/\alpha_t = e^{-\lambda_t/2}$ se absorbe la deriva lineal, de modo que toda trayectoria obedece $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$.

<!--en:23682afb-->
- **Actualización de Euler independiente de la trayectoria (= DDIM con $\eta = 0$):** Avanzar de $\bar\sigma_t$ a $\bar\sigma_s$ y multiplicar por $\alpha_s$ produce $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$.

<!--en:beb70719-->
::: {.slide title="Implementación del muestreo de ODE independiente de la trayectoria"}

<!--en:9e22d402-->
[Predictor universal y bucle de Euler]{.kicker}

<!--en:f9e034f5-->
Combinar `make_pred` (que transforma la salida de cualquier red en $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ con igual log-SNR) con `ode_sample` permite que cualquier solucionador integre cualquier modelo entrenado con cualquier esquema:

<!--en:e33a1273-->
- **Tratamiento del ruido puro ($\alpha_1 = 0, \bar\sigma_1 = \infty$):** En $t = 1$ sobre la trayectoria lineal, $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ es infinito, pero la actualización $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ solo necesita $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ evaluados en $(\mathbf{x}_1, \alpha_1 = 0, \sigma_1 = 1)$.

<!--en:9ba36eb3-->
- **Por qué los modelos de ruido necesitan $\alpha_1 > 0$:** Como `'eps'` recupera $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$, no puede partir de $\alpha_1 = 0$; en la trayectoria VP, $\alpha_1 \approx 0.007 > 0$.

<!--en:0f6ba40c-->
- **Equivalencia en la trayectoria lineal:** Al sustituir $\alpha_s = 1 - s$ y $\sigma_s = s$ se obtiene $\mathbf{x}_s = (1 - s)\hat{\mathbf{x}}_0 + s\hat{\boldsymbol\epsilon} = \mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$, que es idéntico al método de Euler explícito en $t$.

<!--en:434a9f80-->
- **Exactitud en datos de 1 punto:** A diferencia de Euler en $t$ sobre la trayectoria VP, $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ integra datos de un único punto con error de discretización nulo para cualquier tamaño de paso.

<!--en:0cf4e516-->
::: {.slide title="Muestreo del campo de velocidad aprendido con 1, 10 y 100 pasos"}

<!--en:4c78025d-->
[Convergencia empírica de la ODE]{.kicker}

<!--en:2ca2669f-->
Ejecutar `ode_sample` sobre la red de velocidad lineal entrenada `ema_v` desde $2{,}000$ puntos iniciales gaussianos muestra cómo desaparece el error de discretización al aumentar $K$:

<!--en:31673eb0-->
::: {.slide title="Separación entre error de discretización y error de la red"}

<!--en:a90dec1f-->
[Análisis de las ejecuciones de 10 frente a 100 pasos]{.kicker}

<!--en:07c50e5b-->
- **10 pasos de Euler (MLP entrenado frente a oráculo exacto):** Ambos estrechan la dispersión dentro de cada modo ($0.45$ y $0.46$ frente a $0.48\text{--}0.49$ en los datos), por lo que el estrechamiento se debe a la discretización del solucionador y no al error de la red. Los puntos desviados suben a $\approx 3\%$ (red) y $2\text{--}3\%$ (oráculo) desde el $1.1\text{--}1.5\%$ de los datos.

<!--en:47e7cf2d-->
- **100 pasos de Euler:** Iguala los pesos de los modos de los datos dentro del error de muestreo, su dispersión ($0.48$) y sus puntos desviados ($\approx 1.3\%$).

<!--en:9d392751-->
::: {.slide title="Muestreo ancestral de DDPM: descomposición de primer orden"}

<!--en:29f6544b-->
[Cadena de Markov inversa estocástica]{.kicker}

<!--en:bd265ff0-->
- **Expansión de primer orden ($1/\sqrt{1-\beta} \approx 1 + \beta/2$):** Al descomponer la deriva del paso inverso de DDPM aparecen dos actualizaciones simultáneas.

<!--en:32226540-->
- **Idea estructural:** Cada paso ancestral equivale a **1 paso de Euler de la ODE de flujo de probabilidad** (que transporta $p_t \to p_s$) más **1 paso de MCMC de Langevin** (que amortigua los errores de deriva).

<!--en:72ff9031-->
::: {.slide title="Tiempo continuo: SDE inversa frente a ODE de flujo de probabilidad"}

<!--en:858e602e-->
[Teorema de inversión temporal de Anderson (1982)]{.kicker}

<!--en:a36fd7ae-->
- **SDE inversa en el tiempo (estocástica):** Discretizada por la cadena ancestral de DDPM; el ruido browniano nuevo $g(t)\,d\bar{\mathbf{W}}$ mezcla de forma continua las trayectorias y amortigua los errores del score.

<!--en:70b7777f-->
- **ODE de flujo de probabilidad (determinista):** Suprime $g\,d\bar{\mathbf{W}}$ y divide a la mitad el término del score ($g^2 \to \frac{1}{2}g^2$) para definir una biyección invertible $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ que comparte exactamente las mismas marginales $p_t(\mathbf{x})$.

<!--en:98e69a0e-->
::: {.slide title="Comparación emparejada: 20 000 puntos iniciales frente al oráculo exacto"}

<!--en:f8a88645-->
[Cadena ancestral frente a ODE de flujo de probabilidad]{.kicker}

<!--en:d2bf15aa-->
Se ejecutan $200$ pasos ancestrales (`ema_eps` en VP) y $100$ pasos de Euler de la ODE (`ema_v` en la trayectoria lineal) desde $20{,}000$ puntos iniciales gaussianos compartidos $\mathbf{x}_1$, emparejados con ejecuciones exactas de `oracle` con idénticos puntos iniciales y ruido inyectado:

<!--en:bf6d6c11-->
::: {.slide title="Comparación de los muestreadores de ODE y ancestral en la mezcla"}

<!--en:5c0bad45-->
[Interpretación del experimento con 20 000 muestras]{.kicker}

<!--en:fbc777c4-->
Con $N = 20{,}000$ muestras, el error estándar binomial del peso de un modo es $\sqrt{w(1-w)/N} \approx 0.0035$, lo que permite una prueba precisa de la exactitud distribucional:

<!--en:61dff380-->
- **Discrepancia de modo inferior al 1 % frente al oráculo exacto:** Para entre el $99.5\%$ y el $99.8\%$ de los $20{,}000$ puntos iniciales, la red neuronal entrenada y la media a posteriori analítica exacta envían la trayectoria exactamente al **mismo modo**.

<!--en:bfbca854-->
- **Pesos de los modos dentro del ruido de muestreo:** Tanto la cadena ancestral de 200 pasos como la ODE de Euler de 100 pasos igualan los pesos de los modos del oráculo con una diferencia $\le 0.004$ ($\approx 1\,\mathrm{SE}$), la dispersión interna de cada modo con un margen de $0.01$ y la fracción de puntos desviados ($\approx 1.1\%$).

<!--en:37500ae2-->
- **Aplicación determinista frente a corrección estocástica:** La ODE lleva cada $\mathbf{x}_1$ inicial de forma determinista a un único $\mathbf{x}_0$ (lo que permite la inversión y la interpolación latente en §{sec_diffusion-samplers}), mientras que la cadena ancestral inyecta ruido de Langevin en cada paso.

<!--en:aef88098-->
::: {.slide title="Síntesis: los modelos generativos del capítulo §{num:chap_diffusion}"}

<!--en:52fa418b-->
[Unificación de trayectoria, objetivo y muestreador]{.kicker}

<!--en:0d4afdef-->
Todo modelo de difusión y de flow matching en la bibliografía queda definido por tres decisiones modulares (una trayectoria directa, un objetivo de regresión y un integrador inverso):

<!--en:ffcd8459-->
| Familia de modelos | Trayectoria directa | Objetivo de entrenamiento | Muestreador inverso | Sección del capítulo |

<!--en:aad6e6bc-->
| **DSM de un solo nivel** | Desenfoque fijo $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ | Score $-\boldsymbol\epsilon/\sigma$ | MCMC de Langevin con $\sigma$ fijo | §{sec_diffusion-denoising} |

<!--en:93922094-->
| **NCSN** (Song y Ermon, 2019) | Escalera geométrica VE $\tilde\sigma_i$ | Score $-\boldsymbol\epsilon/\tilde\sigma_i$ (peso $\tilde\sigma_i^2$) | Escalera de Langevin con recocido | §{sec_diffusion-gaussian-paths} |

<!--en:b77bb6a7-->
| **DDPM** (Ho et al., 2020) | VP con $\beta$ lineal ($\alpha_t^2 + \sigma_t^2 = 1$) | Ruido $\boldsymbol\epsilon$ | Cadena ancestral (SDE inversa) | §{sec_diffusion-gaussian-paths}-§{num:sec_diffusion-integration} |

<!--en:8c841b56-->
| **Flow matching / Rectified flow** | Lineal $(1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | Velocidad $\boldsymbol\epsilon - \mathbf{x}_0$ | Euler / Heun en ODE de flujo | §{sec_diffusion-gaussian-paths}-§{num:sec_diffusion-samplers} |

<!--en:e0f5b193-->
| **Predicción de $\mathbf{v}$** (Salimans y Ho) | VP coseno ($\cos\frac{\pi t}{2}, \sin\frac{\pi t}{2}$) | Velocidad angular $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | Muestreador de ODE o ancestral | §{sec_diffusion-gaussian-paths}, §{sec_diffusion-design-space} |

<!--en:9174e2c5-->
| **EDM** (Karras et al., 2022) | Coordenadas VE $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon$ | Punto limpio preacondicionado $\hat{\mathbf{x}}_0$ | Heun de segundo orden en cuadrícula $\bar\sigma^{1/\rho}$ | §{sec_diffusion-samplers}-§{num:sec_diffusion-design-space} |

<!--en:c2d81b72-->
::: {.slide title="Repaso de conceptos: transporte, pasos de Euler y descomposición de la SDE"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:99f18c36-->
Comprobar la comprensión de la integración en tiempo inverso y la mecánica de los muestreadores:

<!--en:763156f3-->
1. **Un solo paso de Euler desde ruido puro:** En la mezcla de tres modos con medias $(-2.5, -1.5)$, $(2.5, -1.5)$, $(0, 2.5)$ y pesos $(0.5, 0.3, 0.2)$, ¿a dónde envía un único paso de Euler $\mathbf{x}_0 = \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1)$ a cualquier punto inicial $\mathbf{x}_1$?

<!--en:277552ed-->
2. **Amplificación del error cerca del ruido puro:** En la trayectoria lineal, $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - t\hat{\boldsymbol\epsilon})/(1 - t)$. Si un predictor de ruido $\hat{\boldsymbol\epsilon}$ tiene un error $\boldsymbol\delta$ en $t = 0.95$, ¿de qué magnitud es el error resultante en la velocidad $\mathbf{u}_t = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$?

<!--en:e37075dc-->
3. **Por qué la SDE inversa y la ODE de flujo comparten marginales:** ¿En qué término difieren los pasos hacia atrás de la SDE inversa y de la ODE de flujo de probabilidad, y por qué ese término deja $p_t$ invariante?

<!--en:557b98b6-->
**Respuestas:**

<!--en:a0401291-->
1. Como $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$, todo punto inicial $\mathbf{x}_1$ colapsa sobre la media global de los datos $\mathbb{E}[\mathbf{x}_0] = 0.5(-2.5, -1.5) + 0.3(2.5, -1.5) + 0.2(0, 2.5) = \mathbf{(-0.50, -0.70)}$.

<!--en:1cd57152-->
2. Como $\mathbf{u}_t = (\hat{\boldsymbol\epsilon} - \mathbf{x}_t)/(1 - t)$, un error $\boldsymbol\delta$ en $\hat{\boldsymbol\epsilon}$ se amplifica por $1/(1 - t) = 1/0.05 = \mathbf{20\times}$ ($\mathbf{20\,\boldsymbol\delta}$) y diverge en $t = 1$ ($\alpha_1 = 0$).

<!--en:e3350239-->
3. Sus pasos hacia atrás difieren en $\frac{1}{2}g(t)^2\nabla \log p_t(\mathbf{x})\,\Delta t + g(t)\sqrt{\Delta t}\,\mathbf{z}$, que es un **paso de Langevin** infinitesimal de tamaño de paso $h = g(t)^2\Delta t$ cuya distribución estacionaria es $p_t$.

<!--en:4ef7ab1b-->
::: {.slide title="Resumen: mecánica de la integración en tiempo inverso"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:90706fd0-->
| Concepto / muestreador | Ecuación matemática | Garantía estructural | Comportamiento práctico |

<!--en:1768ccc8-->
| **Ecuación de continuidad** | $\partial_t p_t = -\nabla \cdot (p_t \mathbf{u}_t)$ | Conserva la masa total de probabilidad | Garantiza que $\mathbf{u}_t = \mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t]$ recupere los pesos exactos de los modos |

<!--en:b5b44c7a-->
| **ODE de flujo de probabilidad** | $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ ($t: 1 \to 0$) | Biyección determinista suave $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ | Muestras reproducibles, códigos latentes, verosimilitudes exactas |

<!--en:c9604a8b-->
| **Colapso de Euler en 1 paso** | $\mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$ | La tangente en $t = 1$ apunta a la media a priori | Colapsa todos los puntos iniciales en $\mathbb{E}[\mathbf{x}_0]$; las trayectorias curvas requieren $\ge 10$ pasos |

<!--en:2733e331-->
| **Coordenadas VE reescaladas** | $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t, \;\bar\sigma = \sigma_t/\alpha_t$ | $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ en cualquier trayectoria | Paso de Euler $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ (= DDIM con $\eta = 0$) |

<!--en:e223fbf7-->
| **Paso ancestral de DDPM** | $\frac{\mathbf{x}_t + \beta\nabla \log p_t}{\sqrt{1-\beta}} + \sqrt{\beta}\mathbf{z}$ | $= \text{Flow ODE Euler step} + \text{Langevin step}$ | Discretiza la SDE inversa de Anderson; amortigua los errores de deriva |
