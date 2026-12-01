<!--en:158dbceb-->
# Muestreadores, inversión y edición

<!--en:acaeef46-->
Cada paso de un muestreador de difusión evalúa una vez la red de score o de velocidad, por lo que el costo computacional de generar una imagen crece de forma lineal con el número de pasos. En la :numref:`sec_diffusion-images`, 50 pasos de Euler de la ecuación diferencial ordinaria (ODE) de flujo de probabilidad se acercaron a la distancia de Fréchet (FD) de la cadena ancestral de 1000 pasos con una vigésima parte del costo. Como la regresión de entrenamiento de la :numref:`sec_diffusion-gaussian-paths` depende únicamente de las distribuciones marginales de $\mathbf{x}_t$ en instantes individuales $t$, y no de distribuciones conjuntas de múltiples pasos, una sola red entrenada admite una familia continua de procesos inversos estocásticos y deterministas :cite:`Song.Meng.Ermon.2020`.

<!--en:78243f30-->
En esta sección deducimos la familia de *modelos implícitos de difusión con eliminación de ruido* (en inglés, denoising diffusion implicit model, DDIM), demostramos que su miembro determinista ($\eta = 0$) coincide con el método de Euler aplicado a la ODE de flujo de probabilidad en las coordenadas $(\bar{\mathbf{x}}, \bar\sigma)$ y comparamos solucionadores de primer orden (Euler/DDIM), de segundo orden (Heun) y multipaso (Adams-Bashforth y DPM-Solver++) con distintos presupuestos de pasos y mallas temporales. Por último, aprovechamos la invertibilidad de la ODE determinista para la inversión de imagen a ruido, la interpolación latente, la edición mediante adición parcial de ruido y el inpainting sin reentrenamiento.

<!--en:ca9307f2-->
## Muestreadores deterministas y estocásticos

<!--en:1b424c95-->
Los dos muestreadores de la :numref:`sec_diffusion-integration`, la cadena ancestral y el método de Euler, leen la red de la misma manera, aunque uno añade ruido nuevo en cada paso y el otro ninguno. En un punto $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ de una trayectoria gaussiana, la red proporciona una estimación $\hat{\mathbf{x}}_0$ del punto limpio y una estimación $\hat{\boldsymbol\epsilon}$ del ruido, y cada una determina a la otra:

<!--en:c68879b7-->
Sea cual sea la magnitud que la red aprendió a predecir, `d2l.make_pred` de la :numref:`sec_diffusion-integration` la convierte en una función `pred(x, alpha, sigma)` que devuelve este par para cualquier nivel de ruido, y los muestreadores de esta sección no leen nada más.

<!--en:215a7914-->
### La familia DDIM y el método de Euler

<!--en:e9438683-->
Tomemos un instante $t$ y otro anterior $s < t$. Un paso del muestreador de $t$ a $s$ debe transformar un punto con la distribución de $\mathbf{x}_t$ en otro con la distribución de $\mathbf{x}_s$; la regresión no impone ninguna otra restricción. Escribamos $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, elijamos una escala de ruido $\tilde\sigma$ entre $0$ y $\sigma_s$ y definamos

<!--en:7072320c-->
donde $\boldsymbol\xi$ es independiente de $\boldsymbol\epsilon$. Las dos varianzas del ruido suman $\sigma_s^2$, por lo que, dado $\mathbf{x}_0$, el punto $\mathbf{x}_s$ tiene la distribución correcta para todo $\tilde\sigma$. Además, como $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0) / \sigma_t$, cada $\tilde\sigma$ define un paso de $\mathbf{x}_t$ a $\mathbf{x}_s$. Un muestreador utiliza las estimaciones de la red en lugar de $\mathbf{x}_0$ y $\boldsymbol\epsilon$:

<!--en:2b3153c0-->
El paso traslada al nivel $s$ el punto limpio predicho junto con el ruido predicho y sustituye parte de ese ruido por ruido nuevo. :citet:`Song.Meng.Ermon.2020` miden la parte nueva mediante una intensidad $\eta \geq 0$,

<!--en:ffb608c3-->
Aquí $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s < 1$, con $\mathrm{SNR} = \alpha^2 / \sigma^2$. Con $\eta = 1$, $\tilde\sigma^2$ es la varianza de $\mathbf{x}_s$ dados $\mathbf{x}_t$ y $\mathbf{x}_0$ bajo la cadena de adición de ruido de la :numref:`sec_diffusion-gaussian-paths` (ejercicio :exref:`ex_samplers-forward-step`). En ese caso, el paso muestrea de la distribución a posteriori de esa cadena, con las estimaciones en lugar de los valores reales. Con $\eta = 0$ no se introduce ruido nuevo y el paso es determinista. Este es el *modelo implícito de difusión con eliminación de ruido* (DDIM), llamado implícito porque define sus muestras mediante una aplicación desde el ruido y no mediante una cadena de densidades.

<!--en:0b73c700-->
La función `ddim_sample` ejecuta la familia DDIM sobre la malla de `path.grid` con cualquier predictor `pred(x, alpha, sigma) -> (x0, eps)` y se detiene en `t_end` (los datos por defecto) para que un bucle pueda actuar sobre la muestra entre niveles.

<!--en:461df87b-->
¿Cuánto error introduce un paso determinista largo? Consideremos datos que ya siguen una distribución gaussiana estándar sobre la trayectoria con preservación de varianza. En ese caso, $\mathbf{x}_t$ sigue una distribución gaussiana estándar en todo instante, por lo que el muestreador exacto no debería mover ningún punto. Las estimaciones exactas son $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x}_t$ y $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x}_t$, y un único paso determinista de $t = 1$ a $t = 0$ devuelve $\hat{\mathbf{x}}_0 = \alpha_1 \mathbf{x}_1$: con $\alpha_1 \approx 0.0066$, toda la nube colapsa sobre su media. El paso mantiene fija la estimación del ruido durante todo el salto, mientras que a lo largo de la trayectoria exacta esta cambia.

<!--en:27c57093-->
Con $\eta = 0$, el paso es $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$, el mismo que aplica `ode_sample` en la :numref:`sec_diffusion-integration`. En las coordenadas $\bar{\mathbf{x}} = \mathbf{x} / \alpha_t$ y $\bar\sigma_t = \sigma_t / \alpha_t$ deducidas allí, se escribe como

<!--en:bc0b235f-->
un paso de Euler de la ODE de flujo de probabilidad $d\bar{\mathbf{x}} / d\bar\sigma = \hat{\boldsymbol\epsilon}$, y el cociente $\kappa$ anterior es solo $\bar\sigma_s / \bar\sigma_t$. En toda trayectoria gaussiana, por tanto, DDIM es el método de Euler y, con $\eta = 0$, `ddim_sample` y `ode_sample` sobre los mismos niveles calculan una misma función en dos sistemas de coordenadas. La :numref:`sec_mdl-ddim-guidance` demuestra esta equivalencia junto con los dos casos extremos: un único punto de datos se integra sin error con pasos de cualquier longitud, porque entonces $\hat{\boldsymbol\epsilon}$ es constante a lo largo de cada trayectoria, mientras que los datos gaussianos se contraen en cada paso (:numref:`fig_mdl-dyn-ddim-strides`).

<!--en:548b0480-->
### Ruido nuevo y pasos largos

<!--en:840ca763-->
Si una misma red sirve para cualquier $\eta$, ¿qué intensidad conviene usar? Con $f = \tilde\sigma^2 / \sigma_s^2$, el paso de la :eqref:`eq_diffusion-ddim-step` se escribe como

<!--en:7cb0f626-->
Todos los miembros sitúan la estimación limpia en el nivel $s$ de la misma forma; una fracción $f$ de la varianza del ruido acompañante es nueva. En una malla fina, $f$ es pequeña incluso con $\eta = 1$; en una malla de diez pasos, el muestreador con $\eta = 1$ sustituye la mayor parte del ruido en cada paso.

<!--en:b0ca4de4-->
Existe un buen argumento a favor del ruido nuevo. El paso ancestral de la :numref:`sec_diffusion-integration` se descompone, a primer orden, en un paso de Langevin —que deja invariante la distribución actual $p_t$ y atrae hacia ella los puntos desviados— y un paso de Euler de la ODE de flujo de probabilidad; todo proceso inverso que inyecta ruido y conserva las marginales se descompone del mismo modo (:numref:`sec_mdl-time-reversal`). Por consiguiente, un muestreador estocástico atrae continuamente su estado hacia la distribución del modelo, y un error cometido en un paso puede quedar parcialmente olvidado en el siguiente. Un muestreador determinista, en cambio, arrastra cada error hasta el final.

<!--en:fa20a712-->
Existe un argumento igual de sólido en contra. La atracción de Langevin es una propiedad de los pasos cortos. En un paso largo, la transición inversa exacta dista mucho de ser gaussiana (ejercicio :exref:`ex_gaussian-paths-gaussian-reversal` de la :numref:`sec_diffusion-integration`), por lo que un paso estocástico largo añade un error propio. El muestreador determinista debería imponerse con presupuestos reducidos; en la :numref:`subsec_diffusion-samplers-quality` medimos en imágenes si el estocástico llega a superarlo cuando los pasos son cortos. La :numref:`fig_diffusion-two-samplers` muestra ambos extremos de la familia sobre la mezcla.

<!--en:3536d68d-->
![Los dos extremos de la familia DDIM sobre la mezcla de tres modos con el predictor exacto, 200 pasos en la trayectoria con preservación de varianza desde tres puntos iniciales en $t = 1$ (círculos) hasta $t = 0$ (cruces); datos de entrenamiento en gris. (a) Con $\eta = 0$, cada punto inicial sigue una curva suave hacia un modo. (b) Con $\eta = 1$, las trayectorias son irregulares y aquí dos de las tres terminan en un modo distinto al de (a); la primera mitad de cada trayectoria, donde predomina el ruido, aparece atenuada. Ambos producen la misma distribución en $t = 0$.](../img/mdl-diffusion-two-samplers.svg)

<!--en:bff31552-->
Conviene distinguir entre dos muestreadores estocásticos. La cadena ancestral añade la varianza del paso directo, $\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2$, mientras que $\eta = 1$ añade la varianza a posteriori, menor en un factor $\sigma_s^2 / \sigma_t^2$. Ambos se desplazan hacia la misma media. La cadena ancestral no pertenece, por tanto, a la familia: el ruido que conserva y el ruido que añade tienen varianzas cuya suma supera $\sigma_s^2$. ¿Cuál de las dos varianzas es la correcta? En general, ninguna. La varianza a posteriori es exacta cuando los datos se reducen a un único punto, ya que entonces $\mathbf{x}_t$ no deja incertidumbre sobre $\mathbf{x}_0$, y la varianza del paso directo es exacta para datos gaussianos estándar en la trayectoria con preservación de varianza. Para datos más concentrados que el ruido, con una varianza por coordenada inferior a uno, la mejor varianza gaussiana se sitúa entre ambas; para datos más dispersos puede superar incluso la del paso directo (ejercicio :exref:`ex_samplers-optimal-variance`). En una malla de mil pasos el factor está próximo a uno salvo en los últimos pasos, donde ambas varianzas son diminutas, por lo que la elección apenas importa; con cincuenta pasos sí marca la diferencia.

<!--en:4539a4a9-->
## Menos pasos

<!--en:4970bfe2-->
Un método de primer orden comete un error proporcional a su tamaño de paso, por lo que omitir pasos reduce la exactitud de manera predecible. Primero medimos esa pérdida allí donde podemos calcularla con exactitud y luego nos preguntamos qué parte recuperan mejores métodos y pasos mejor ubicados. Una advertencia previa: las cifras que obtenemos en imágenes corresponden a un único modelo pequeño y no se trasladarán al siguiente. El procedimiento para hallarlas, en cambio, sí sirve para cualquier modelo.

<!--en:e0621817-->
### Omisión de pasos en el ejemplo a lo largo del capítulo

<!--en:724835e1-->
Volvemos a la mezcla de tres modos `mix` de la :numref:`sec_diffusion-denoising`, cuya media a posteriori —y, con ella, el par exacto $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$— podemos calcular en cada nivel; `pred_exact` envuelve ese par en la interfaz de los muestreadores. Extraemos 20 000 puntos iniciales y otros tantos puntos de datos, e imprimimos la *dispersión* (en inglés, spread) de los datos, es decir, la distancia cuadrática media de un punto al centro del modo más cercano (:numref:`sec_diffusion-denoising`). Cada modo tiene varianza $0.25$ por coordenada, así que la dispersión queda justo por debajo de $0.5$.

<!--en:5d8e08cc-->
Con el predictor exacto, cualquier diferencia entre una muestra de diez pasos y una de mil pasos desde el mismo punto inicial proviene del error de los pasos largos y, en un método de primer orden, debería reducirse a la mitad cada vez que se duplica el número de pasos. Ejecutamos DDIM en la malla con preservación de varianza con entre 5 y 1000 pasos e imprimimos la distancia media a las muestras de mil pasos junto con la dispersión; al lado de la dispersión de $\eta = 0$ aparecen las de $\eta = 1$ y la de la cadena ancestral desde los mismos puntos iniciales.

<!--en:11c8d4a0-->
La distancia se reduce a la mitad cada vez que se duplica el número de pasos, tal como se predijo: unos 0.4 con cinco pasos, 0.2 con diez y 0.04 con cincuenta, en una escala donde los modos distan unas cinco unidades entre sí. El error también tiene una dirección. Con diez pasos, la dispersión de las muestras deterministas es de unos 0.38 frente a los 0.47 a 0.48 de los datos, y las nubes del panel izquierdo se ven visiblemente más compactas que los datos que hay detrás. Un paso largo mantiene la estimación del ruido fija en su valor inicial, lo que para datos gaussianos elimina siempre demasiado ruido (ejercicio :exref:`ex_samplers-gaussian-data`); una vez que el ruido es lo bastante pequeño como para distinguir los modos, cada modo de la mezcla se comporta como datos gaussianos con varianza $0.25$ por coordenada.

<!--en:01a4c406-->
Los muestreadores estocásticos fallan en sentidos opuestos. Con diez pasos, $\eta = 1$ contrae aún más los modos, hasta una dispersión de unos 0.32, mientras que la cadena ancestral los ensancha hasta unos 0.52, por encima de los datos. Al principio sorprende que $\eta = 1$, que añade ruido, termine más concentrado que $\eta = 0$, que no añade ninguno. Todos los miembros de la familia reparten el mismo presupuesto $\sigma_s^2$ entre ruido conservado y ruido nuevo. Para datos gaussianos, tanto la estimación limpia como la estimación del ruido son múltiplos positivos de $\mathbf{x}_t$, de modo que el ruido conservado se alinea con la estimación limpia y aumenta su dispersión mediante un término cruzado. El ruido nuevo es independiente de ambos y solo aporta su varianza, nada más. Trasladar presupuesto del ruido conservado al ruido nuevo, como hace $\eta = 1$ en una malla gruesa, estrecha por tanto la muestra (el ejercicio :exref:`ex_samplers-gaussian-data` lo demuestra). La cadena ancestral conserva tanto ruido como $\eta = 1$, pero añade ruido nuevo por encima del presupuesto; ese exceso se ajusta a datos tan anchos como el ruido, no a un modo más estrecho que el ruido. En mallas finas, los tres muestreadores alcanzan la dispersión de los datos. Como un estadístico capaz de errar en ambos sentidos no sirve para ordenar muestreadores por su magnitud, en imágenes empleamos una puntuación que penaliza el error en cualquier dirección.

<!--en:0d6b50b6-->
### Segundo orden y la malla de pasos

<!--en:cf3519d3-->
El método de Euler mantiene la pendiente fija a lo largo de cada paso, por lo que su error total disminuye solo en proporción al tamaño de paso. El método de Heun (:numref:`sec_mdl-euler-runge-kutta`) toma el paso de Euler como ensayo, evalúa de nuevo la pendiente en ese punto de ensayo y avanza con el promedio de las dos pendientes:

<!--en:aba03f99-->
Su error disminuye con el cuadrado del tamaño de paso, a costa de dos evaluaciones por paso. Para datos gaussianos estándar, la estimación del ruido es $\hat{\boldsymbol\epsilon} = \bar\sigma \bar{\mathbf{x}} / (1 + \bar\sigma^2)$ y el flujo exacto multiplica $\bar{\mathbf{x}}$ por $\sqrt{(1 + \bar\sigma_s^2) / (1 + \bar\sigma_t^2)}$. De $\bar\sigma_t = 1$ a $\bar\sigma_s = 0.5$, el factor exacto vale $0.791$, el paso de Euler da $0.75$ y el de Heun $0.80$: errores de $0.041$ y $0.009$, es decir, alrededor de una cuarta parte del error con el doble de evaluaciones. Hay dos pasos que no admiten una segunda pendiente. En $\bar\sigma = 0$ ya no queda ruido que estimar, y un paso desde $\bar\sigma = \infty$ tiene longitud infinita y solo puede escribirse en la forma $\hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$. Por ello, el último paso hacia $\bar\sigma = 0$ y el primer paso desde $\bar\sigma = \infty$ son pasos de Euler, y `heun_sample` emplea $2n - 1$ evaluaciones en $n$ pasos, o $2n - 2$ si parte de ruido puro en la trayectoria lineal.

<!--en:c31e1113-->
Que la segunda evaluación ayude depende de dónde se coloquen los pasos. En una mezcla unidimensional con el campo exacto, el método de Heun sobre una malla uniforme pierde frente al de Euler por debajo de unas cuarenta evaluaciones; en cambio, en una malla concentrada hacia los datos gana en todos los presupuestos, mientras que esa misma concentración más que duplica el error del método de Euler (:numref:`sec_mdl-sampling-learned-dynamics`). :citet:`Karras.Aittala.Aila.ea.2022` separaron dos decisiones que los muestreadores anteriores tomaban juntas —el orden del método y la ubicación de sus pasos— y concentran los pasos espaciando $\bar\sigma^{1/\rho}$ de manera uniforme,

<!--en:7a98d71a-->
seguido de un último paso hasta $\bar\sigma = 0$, con $\bar\sigma_{\max} = 80$, $\bar\sigma_{\min} = 0.002$ y $\rho = 7$ para imágenes en $[-1, 1]$. La malla es una elección del muestreador independiente de la trayectoria de entrenamiento, ya que `make_pred` traduce cualquier nivel al tiempo propio de la red. `edm_grid` devuelve estos niveles y `heun_sample` da pasos de Heun a lo largo de cualquier lista de niveles. Imprimimos la malla de diez pasos de tres opciones: uniforme en el tiempo sobre la trayectoria con preservación de varianza, uniforme en el tiempo sobre la trayectoria lineal y la malla de Karras et al., a la que llamamos malla EDM por su artículo *Elucidating the Design Space of Diffusion-Based Generative Models*.

<!--en:7c7180ce-->
Las mallas uniformes en el tiempo no se parecen en nada cuando se expresan en $\bar\sigma$. La malla con preservación de varianza dedica cuatro de sus diez pasos al intervalo entre $152$ y $6.1$, y llega a los datos desde $0.34$. La malla lineal cubre todo lo que supera $9$ en un solo paso desde el infinito y dedica siete pasos al intervalo entre $4$ y $0.11$. La malla EDM parte de $80$, dedica también cuatro pasos por encima de $4$ y concentra sus tres últimos niveles por debajo de $0.12$. No es posible deducir a simple vista qué distribución conviene a un modelo a partir de los niveles; la medimos en imágenes a continuación.

<!--en:298b0b39-->
### Integradores exponenciales y solucionadores multipaso

<!--en:536b5947-->
El método de Heun necesita una segunda evaluación por paso para alcanzar el segundo orden. Existe una vía más económica que parte de las coordenadas que ya veníamos usando y que, en realidad, hemos estado siguiendo todo el tiempo. En $\mathbf{x}$, la ODE de flujo de probabilidad tiene una parte lineal en $\mathbf{x}$ que no depende de la red: en la trayectoria con preservación de varianza, por ejemplo, la deriva contrae $\mathbf{x}$ a la tasa $\tfrac12\beta(t)$ sea cual sea el score, donde $\beta(t)$ es la tasa de la programación del ruido. La solución exacta de esta parte lineal es un decaimiento exponencial —aquí el factor $\alpha_t$—, y dividir por $\alpha_t$ lo elimina. Lo que queda, $d\bar{\mathbf{x}} / d\bar\sigma = \hat{\boldsymbol\epsilon}$, contiene únicamente la red. Integrar la parte lineal de forma exacta y aproximar solo el término de la red es la idea de un *integrador exponencial* :cite:`Zhang.Chen.2023,Lu.Zhou.Bao.ea.2022`. DDIM, que mantiene $\hat{\boldsymbol\epsilon}$ constante durante el paso, es su miembro de primer orden; por tanto, el cambio de coordenadas que hacía que DDIM coincidiera con el método de Euler era ya la idea central de estos solucionadores. Los miembros de orden superior solo difieren en cómo dejan variar $\hat{\boldsymbol\epsilon}$ a lo largo del paso. DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022` lo evalúa una segunda vez en el punto medio del paso en $\log \bar\sigma$ (ejercicio :exref:`ex_samplers-dpm-solver`).

<!--en:779a3e66-->
La segunda evaluación se puede evitar. El paso anterior ya evaluó $\hat{\boldsymbol\epsilon}$ en el nivel que acabamos de dejar, y un método *multipaso* la reutiliza: extrapola $\hat{\boldsymbol\epsilon}$ linealmente a partir de las dos últimas estimaciones hasta el punto medio del paso actual. Con $\Delta = \bar\sigma_s - \bar\sigma_t$ para el paso actual, $\Delta'$ para el anterior y $\hat{\boldsymbol\epsilon}_t$, $\hat{\boldsymbol\epsilon}'$ como las estimaciones al inicio de cada uno, el paso de Adams-Bashforth de segundo orden es

<!--en:cbc435ea-->
Cuando la estimación del ruido no cambia de un paso al siguiente, esto coincide con DDIM; en caso contrario, la corrección sigue el cambio con una sola evaluación por paso. El primer paso no dispone de estimación previa y es un paso de Euler, al igual que el paso posterior a un inicio en $\bar\sigma = \infty$, donde $\Delta'$ es infinito. DPM-Solver++(2M) :cite:`Lu.Zhou.Bao.ea.2025` aplica la misma idea a la estimación de la imagen limpia y extrapola en $\log \bar\sigma$; este método y sus variantes son la opción habitual entre diez y veinticinco evaluaciones. `multistep_sample` ejecuta el paso anterior a lo largo de cualquier lista de niveles.

<!--en:e2465226-->
### Calidad frente a evaluaciones en imágenes

<!--en:f5619541-->
En imágenes el campo es aprendido. Entrenamos la U-Net condicionada por clase de la :numref:`sec_diffusion-images` (alrededor de 1.2 millones de parámetros) sobre la velocidad de la trayectoria lineal durante diez mil actualizaciones, unos minutos en una sola GPU. Una décima parte de las etiquetas se sustituye por una etiqueta nula y muestreamos a partir del promedio móvil de los pesos. Esta única red sirve para el resto de la sección. Los muestreadores sin guiado ($\gamma = 1$ más abajo) solicitan todas las clases con la misma frecuencia (la muestra $i$ para la clase $i$ mod 10), los guiados ($\gamma > 1$) evalúan además la etiqueta nula, y tanto la inversión como la edición asignan a cada imagen su propia etiqueta.

<!--en:604989db-->
Evaluamos 1000 muestras mediante su distancia de Fréchet (FD) respecto a 1000 imágenes de prueba en las características de `d2l.FeatureCNN` (:numref:`sec_diffusion-images`). Con este tamaño, dos conjuntos de imágenes reales ya obtienen una puntuación algo inferior a 1 entre sí, y la puntuación varía entre 0.15 y 0.2 de una realización aleatoria de imágenes a otra (:numref:`subsec_diffusion-fd-reference`). Por tanto, cada medición se repite sobre tres realizaciones aleatorias de 1000 imágenes de ruido, compartidas por todos los muestreadores para que toda comparación sea emparejada, y se presenta como la media más o menos la mitad de la amplitud; el límite inferior compara las imágenes de prueba con otros tres conjuntos reales. Una diferencia comprendida dentro de esas semiamplitudes no constituye una diferencia real. `fd_runs` también acepta una escala de guiado $\gamma$, que usaremos en la siguiente subsección; $\gamma = 1$ corresponde al campo condicional sin guiado.

<!--en:2e1878d0-->
El límite inferior es de aproximadamente 0.9. La primera tabla resuelve la cuestión que quedó abierta antes, sobre la trayectoria con preservación de varianza con pasos uniformes en el tiempo, de modo que DDIM con $\eta = 0$ coincide con el método de Euler en la primera malla impresa arriba. Si el ruido corrige los errores que un muestreador determinista arrastra hasta el final, $\eta = 1$ y la cadena ancestral deberían acercarse a $\eta = 0$ conforme se acortan los pasos y superarlo antes de los mil.

<!--en:fe584eee-->
Se acercan, pero nunca lo superan. Hasta doscientos pasos, $\eta = 0$ obtiene una puntuación entre un tercio y casi la mitad menor que $\eta = 1$ en todos los presupuestos, muy por fuera de las semiamplitudes; con mil pasos, los tres terminan a unos 0.2 de distancia entre sí, entre aproximadamente 1.3 y 1.5. En este modelo el ruido nuevo nunca ayudó: en ningún presupuesto un muestreador estocástico venció a $\eta = 0$ por más de las semiamplitudes, y con mil pasos la cadena ancestral solo lo iguala. Hasta cien pasos, la cadena ancestral es la que peor sale parada, con valores de entre 8 y 11 en cincuenta pasos, peor que DDIM en diez (algo más de 5). Su varianza del paso directo encaja con datos tan anchos como el ruido, pero una prenda ya está casi determinada cuando el ruido es pequeño y el exceso de varianza debería manifestarse como moteado; las filas de imágenes al final de la siguiente subsección lo muestran. El propio DDIM apenas cambia una décima a partir de cien pasos, y en cincuenta queda a alrededor de un tercio de la cadena de mil pasos con una vigésima parte de las evaluaciones, que es el resultado central de :citet:`Song.Meng.Ermon.2020`.

<!--en:2c9aa0fb-->
Este veredicto sobre el ruido nuevo corresponde a este modelo y no debe extrapolarse a modelos grandes. En ImageNet a $64 \times 64$ píxeles, :citet:`Karras.Aittala.Aila.ea.2022` comprobaron que añadir una cantidad pequeña y ajustada de ruido antes de cada paso de Heun mejoraba su muestreador determinista; los muestreadores predictor-corrector de :citet:`song2021score` intercalan pasos de Langevin entre los pasos del solucionador con el mismo fin, y el muestreo Restart :cite:`Xu.Deng.Cheng.ea.2023` logra sus mayores ganancias con presupuestos grandes. El mecanismo es la atracción de Langevin descrita anteriormente. Un modelo grande sobre datos complejos comete errores que el ruido posterior aún puede corregir y, con suficientes pasos, esa corrección compensa la varianza que introduce el ruido.

<!--en:687bfc98-->
La segunda tabla cuenta evaluaciones de la red en lugar de pasos, pues eso determina el costo de cada muestra. Ejecuta el método de Euler, el método de Heun y el muestreador multipaso entre unas 10 y 100 evaluaciones en tres mallas: la malla lineal, la malla EDM de Karras et al. con $\rho = 7$ y la misma con $\rho = 3$, que desplaza niveles desde el extremo de los datos hacia el ruido alto. El método de Heun da aproximadamente la mitad de pasos y, en las mallas EDM que parten de un nivel finito, consume una evaluación menos que el presupuesto.

<!--en:91c99e59-->
¿Dónde coinciden las dos tablas? La gráfica reúne los muestreadores de la primera tabla y los tres solucionadores sobre la malla lineal en un mismo eje de evaluaciones de la red.

<!--en:a1410a17-->
Los métodos de segundo orden alcanzan primero la meseta asintótica de FD del modelo (de $\approx 1.1$ a $1.3$, unos $0.3$ por encima del límite inferior de muestra finita): el método de Heun en la malla lineal llega a valores de $\approx 1.2$ a $1.3$ con 20 evaluaciones de función, el solucionador multipaso de segundo orden la alcanza en 50 y el método de Euler requiere entre 50 y 100.

<!--en:29e9efbe-->
La ubicación de los pasos importa tanto como el orden del solucionador. Con 10 evaluaciones, el método de Euler obtiene $\approx 3.2$ en la malla lineal, $\approx 5$ en la malla VP y $\approx 6.5$ en la malla EDM ($\rho = 7$), mientras que el método de Heun obtiene $\approx 1.6$ en la malla lineal frente a valores de $12$ a $15$ en la EDM. Reducir $\rho$ a $3$ (lo que desplaza pasos desde el extremo de los datos hacia el ruido alto) degrada aún más el rendimiento con 10 y 20 evaluaciones. Por encima de $\bar\sigma \approx 4$ (varias veces la desviación estándar de los píxeles, $\approx 0.7$), la imagen ruidosa es casi ruido gaussiano puro y las trayectorias son casi rectas; la malla lineal atraviesa $\bar\sigma > 4$ en dos pasos ($\infty \to 9 \to 4$), mientras que la malla EDM de 10 pasos invierte cuatro pasos allí y deja demasiado pocos para el régimen intermedio donde se forma la estructura de las prendas.

<!--en:c41b2359-->
### Error de integración, guiado y elección del muestreador

<!--en:55bf586a-->
Hasta ahora solo la FD ha evaluado los muestreadores, y la FD puntúa un conjunto de muestras. No indica a qué distancia queda cada muestra del punto al que llegaría una integración exacta del campo desde la misma imagen de ruido. Para ver qué pierde un solucionador más allá de lo que detecta la FD, integramos cada imagen de ruido con 200 evaluaciones del método de Heun como referencia y medimos la distancia media cuadrática por píxel de cada solucionador respecto a ella.

<!--en:b4bcbdb1-->
Hacemos esto para dos campos, ya que el guiado modifica el campo que se integra. El guiado sin clasificador (en inglés, classifier-free guidance; :numref:`subsec_diffusion-images-guided`) extrapola desde la predicción sin etiqueta hacia la predicción con etiqueta, $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$, de modo que $\gamma = 1$ corresponde al campo condicional y cada evaluación guiada cuesta dos pasadas de la red. Un campo que extrapola más allá de sus dos componentes también debería variar más rápido a lo largo de una trayectoria, por lo que esperamos que todos los solucionadores necesiten más evaluaciones para seguirlo con $\gamma = 2$.

<!--en:6d2cdeba-->
Las dos medidas discrepan, y esa discrepancia enseña algo sobre la FD. Con diez evaluaciones sin guiado, las muestras de Heun quedan más lejos de la referencia que las de Euler (una distancia de entre 0.12 y 0.13 frente a unos 0.1), pero su FD es la mitad que la de Euler (unos 1.6 frente a unos 3.2). La FD puntúa la distribución de las muestras, no el error de cada una: un solucionador puede generar la prenda equivocada para una imagen de ruido dada y, aun así, producir un conjunto realista.

<!--en:d80aa3e6-->
Como era de esperar, el guiado hace que el campo sea más difícil de seguir. Con $\gamma = 2$, la propia referencia obtiene una puntuación de entre 2.1 y 2.3, pues el guiado sacrifica realismo a cambio de coherencia con la clase. Con veinte evaluaciones, todos los solucionadores siguen entre 0.4 y 1 por encima; con cincuenta, el muestreador multipaso ya alcanza el intervalo de la referencia o su límite, mientras que el método de Heun queda entre 0.15 y 0.2 por encima y el de Euler alrededor de 0.3. Las distancias confirman la predicción solo en parte. Con veinte evaluaciones, la distancia de Heun a la referencia es entre un tercio y una mitad mayor que sin guiado, pero las de Euler y del muestreador multipaso han aumentado una sexta parte o menos, y con diez y veinte evaluaciones el muestreador multipaso es el más cercano de los tres. Con guiado, por tanto, solo el muestreador multipaso alcanza la meseta en cincuenta evaluaciones (cien pasadas de la red); los métodos de Heun y de Euler necesitan más, y la tabla no indica cuántas.

<!--en:4d59de78-->
El error de integración también se aprecia visualmente. A continuación se muestran ocho imágenes de cada uno de cuatro muestreadores, a partir de las mismas ocho imágenes de ruido y etiquetas: la cadena ancestral con 50 pasos, DDIM con 10 y con 50 pasos, y el método de Heun en la malla lineal con 20 evaluaciones.

<!--en:b293731e-->
Las tres filas deterministas coinciden columna por columna, ya que los muestreadores deterministas aproximan una misma aplicación del ruido a las imágenes; diez pasos suavizan y borran detalles, como estampados y bordes, en los que cincuenta pasos y el método de Heun coinciden. La fila ancestral se ve granulada, con fondos y texturas moteados: es el exceso de varianza de la primera tabla hecho visible.

<!--en:5bfc1105-->
¿Cómo elegir, entonces, un muestreador para un modelo que no hemos medido? Fijamos un conjunto de imágenes de ruido y una puntuación, partimos de un solucionador determinista sobre la malla de la propia trayectoria de entrenamiento del modelo y duplicamos el número de evaluaciones hasta que la puntuación deje de variar más allá de su amplitud entre ejecuciones. Lo que queda es el error del modelo; lo mejor que puede hacer un muestreador es dejar de añadir el suyo propio. En este modelo, el procedimiento se detiene donde las curvas de la gráfica se estabilizan, alrededor de veinte evaluaciones para el método de Heun, y el ruido nuevo nunca ayuda. Con guiado se detiene más tarde, en unas cincuenta evaluaciones del muestreador multipaso, que con una evaluación por paso y el menor error de integración resulta la mejor opción por defecto en ese caso. Toda malla tomada de un artículo debería superar la misma prueba antes de sustituir la malla de entrenamiento. Con diez evaluaciones ningún solucionador ha alcanzado la meseta, y llegar a ella en uno o dos pasos requiere otro tipo de modelo (:numref:`sec_diffusion-few-step`).

<!--en:93fd633d-->
## Inversión y edición

<!--en:c51fb937-->
Un muestreador determinista integra una ecuación diferencial, y una ecuación
diferencial puede recorrerse en ambos sentidos. Al recorrerla hacia atrás se
obtiene para cada imagen una imagen de ruido, su *código*, a partir del cual el
muestreador reproduce la imagen. Los códigos permiten interpolar entre
imágenes. Ese mismo muestreador, iniciado desde una imagen con ruido parcial o
restringido en cada paso, permite editar imágenes y aplicar inpainting, todo
sin reentrenar el modelo.

<!--en:5a1fee50-->
### El código latente

<!--en:676102e7-->
`ddim_invert` ejecuta el muestreador determinista en sentido ascendente, desde
una imagen en $t = 0$ hacia el ruido. Cada paso avanza de un nivel $t$ al
siguiente nivel $t' > t$ mediante el paso de Euler

<!--en:79434d1b-->
con la estimación del ruido evaluada en el extremo inferior, el único punto del
que dispone el codificador. En el primer paso, en $\bar\sigma = 0$ donde el
predictor no está definido, se evalúa la imagen usando el siguiente nivel de
ruido.

<!--en:0c6b723d-->
El decodificador desciende de vuelta con
$\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_{t'}, \bar\sigma_{t'})$, evaluada
en el extremo superior. Ambas estimaciones difieren en la variación de
$\hat{\boldsymbol\epsilon}$ a lo largo de un paso, de modo que el recorrido de
ida y vuelta es inexacto incluso con un campo exacto, y su error debería
disminuir con el tamaño de paso como cualquier error de primer orden. El
recorrido de ida y vuelta recorre un mismo campo en ambos sentidos, por lo que
su error es el error de los pasos sobre ese campo, sea o no correcto el campo.
Lo que sí puede ocurrir con el campo aprendido es que cambie más rápido a lo
largo de sus trayectorias que un campo exacto; en ese caso, su recorrido de ida
y vuelta convergería más lentamente que uno sobre un campo exacto. Codificamos
y decodificamos 100 imágenes de prueba, cada una con su propia etiqueta, usando
entre 10 y 200 pasos sobre la trayectoria lineal, y sometemos los 20 000 puntos
de la mezcla al mismo recorrido de ida y vuelta con el campo exacto.

<!--en:871a1a0f-->
Ambos recorridos de ida y vuelta son inexactos y ambos errores disminuyen de
forma constante: de diez a cien pasos la raíz del error cuadrático medio se
reduce unas seis veces en ambos casos, muy por debajo del factor diez propio de
un error de primer orden, y a partir de cincuenta pasos el error de las
imágenes cae al menos tan rápido como el de la mezcla. Por tanto, el campo
aprendido no es más irregular a lo largo de sus trayectorias que uno exacto, y
lo que queda es el error de los pasos. Con cincuenta pasos el error es de 0.05
a 0.06 por píxel en una escala de $-1$ a $1$, y la tercera fila se acerca mucho
a los originales; con diez pasos ronda 0.19, y la segunda fila pierde detalles
como el estampado de cuadros de la última camisa.

<!--en:38a37ed3-->
Los códigos resultan menos satisfactorios. Su desviación estándar ronda 0.7 con
diez pasos y sigue por debajo de 0.9 con doscientos, por lo que un código que
reproduce su imagen es más estrecho que el ruido del que parte el muestreador
por diseño. En consecuencia, un código no es una realización aleatoria típica
de ruido gaussiano estándar, y debemos tener cuidado siempre que interpolamos
entre códigos o extraemos otros nuevos cerca de ellos.

<!--en:65e47e36-->
Los métodos que editan fotografías reales a través de sus códigos se enfrentan
a una segunda dificultad independiente. La inversión sigue la trayectoria de un
campo, mientras que un muestreador guiado integra uno distinto, por lo que el
muestreo guiado a partir del código abandona esa trayectoria y deja de devolver
la imagen. Null-text inversion :cite:`Mokady.Hertz.Aberman.ea.2023` corrige
esto al optimizar el embedding de la etiqueta nula en cada paso hasta que el
muestreador guiado reproduce la imagen a partir de su código.

<!--en:7c9f7278-->
Como el muestreador es una función continua de su código, podemos desplazarnos
entre dos imágenes interpolando entre sus códigos. Una línea recta es una mala
trayectoria. A mitad de camino entre dos códigos de igual norma $r$ que forman
un ángulo $\omega$, la norma es $r \cos(\omega/2)$, menor en un factor cercano
a $\sqrt{2}$ cuando los códigos son casi ortogonales, como ocurre con imágenes
de ruido independientes, y el decodificador nunca ha partido de un código tan
corto. En su lugar, la interpolación esférica avanza a lo largo del círculo
máximo entre ambos códigos,

<!--en:52a5422e-->
lo que conserva la norma de los extremos. Decodificamos ocho puntos entre los
códigos de 50 pasos de dos botines de las imágenes de prueba; usar una sola
clase para toda la fila permite al decodificador emplear una única etiqueta.

<!--en:875825fc-->
La forma cambia gradualmente de un botín al otro, pero los cuadros intermedios
se parecen más a una superposición de los dos botines que a un tercer botín. La
interpolación esférica mantiene los códigos con la norma adecuada; nada obliga
al decodificador a transformar los códigos intermedios entre dos botines en un
tercer botín.

<!--en:e3c292ab-->
### Edición mediante adición parcial de ruido

<!--en:9490ddbf-->
La inversión encuentra el ruido que reproduce una imagen con exactitud. Para
editar buscamos lo contrario: un punto de partida que olvide los detalles de la
entrada y conserve su disposición general. Por ello,
:citet:`Meng.He.Song.ea.2022` añaden ruido nuevo directamente a una entrada
aproximada $\mathbf{y}$, como un boceto o un montaje tosco, hasta un instante
intermedio $t_0$ mediante $\mathbf{x}_{t_0} = \alpha_{t_0} \mathbf{y} +
\sigma_{t_0} \boldsymbol\epsilon$, y ejecutan el muestreador de vuelta desde
$t_0$ hasta los datos. El ruido oculta los detalles de la entrada que las
imágenes reales no tienen, el muestreador los sustituye por detalles propios de
las imágenes reales y la composición general se conserva. El instante $t_0$
fija el equilibrio entre fidelidad a la entrada y realismo. ¿Hasta qué punto
puede ser bueno ese equilibrio?

<!--en:86d978e1-->
Las entradas aproximadas son las diez imágenes de media de la clase, siluetas
borrosas que no se parecen a ninguna prenda real; a cada una se le añade ruido
cien veces hasta $t_0 \in \{0.3, 0.5, 0.7, 1\}$ y se integra de vuelta con 25
pasos de DDIM bajo su etiqueta de clase. Imprimimos la distancia cuadrática por
píxel respecto a la entrada (fidelidad) y la FD de las 1000 salidas (realismo);
la fila $t_0 = 0$ contiene las entradas.

<!--en:c3e8b8ef-->
Las entradas obtienen una FD de 85 a 87; a medida que $t_0$ crece, aumenta la
distancia a la entrada y baja la FD. En $t_0 = 0.3$, las salidas son más
nítidas que las imágenes medias pero presentan manchas, y su FD cercana a 30
equivale a la de la cadena ancestral de diez pasos, muy lejos de cualquier
muestreador determinista. En $0.5$ parecen prendas con texturas extrañas (de 11
a 12). Solo en $0.7$ la FD, de alrededor de 4, se acerca a la de los
muestreadores deterministas de diez pasos, y para entonces solo sobreviven el
contorno y la postura de la entrada. En $t_0 = 1$ la entrada desaparece: cada
salida es una muestra nueva de su clase, con una FD inferior a 2, y como ambas
filas parten de las mismas imágenes de ruido, las filas de $0.7$ y $1$ suelen
parecerse. Para una entrada tan tosca como la media de la clase, el realismo
solo llega con un $t_0$ que deja muy poco de la entrada.

<!--en:d8ef96b5-->
### Inpainting

<!--en:6eeabbd8-->
Supongamos que conocemos una parte de una imagen, por ejemplo la mitad
superior, y queremos que el modelo complete el resto. Sea $\mathbf{m}$ la
máscara que vale uno en los píxeles conocidos y sea $\mathbf{y}$ el vector con
sus valores. En cada nivel sabemos qué aspecto deben tener los píxeles
conocidos de $\mathbf{x}_s$: $\alpha_s \mathbf{y}$ más ruido de escala
$\sigma_s$. Por tanto, el inpainting por reemplazo
:cite:`song2021score,Lugmayr.Danelljan.Romero.ea.2022` da cada paso del
muestreador como de costumbre y después sobrescribe los píxeles conocidos con
una copia nueva con ruido de $\mathbf{y}$ en el nuevo nivel,

<!--en:cfa8c511-->
El reemplazo es una aproximación. Cada paso desplaza todos los píxeles como si
los conocidos fueran libres y luego sobrescribe los conocidos con ruido que no
tiene en cuenta adónde los llevó el paso. Los píxeles desconocidos solo reciben
información de los conocidos en la siguiente evaluación de la red sobre la
imagen con ruido, de modo que el muestreador no los extrae exactamente de su
distribución condicionada a los píxeles conocidos. `inpaint` ejecuta el
muestreador paso a paso para intercalar la sobrescritura.

<!--en:15bf8d07-->
Conservamos la mitad superior de ocho imágenes de prueba y pedimos tres
completados de cada una, a partir de distinto ruido y bajo la etiqueta de cada
imagen. Las filas muestran las mitades conocidas, los tres completados y los
originales.

<!--en:a08b45c5-->
La mayoría de los completados prolongan la mitad conocida en una prenda
verosímil de su clase, y los tres completados de una misma imagen difieren
entre sí. La aproximación se nota en la unión: en varios completados, sobre
todo en las camisas, la mitad inferior adopta una textura o tonalidad distinta
de la mitad superior (el ejercicio :exref:`ex_samplers-repaint` mide y corrige
este efecto).

<!--en:89226247-->
Todos los muestreadores de esta sección integraron el mismo campo entrenado y
solo difirieron en cómo hacerlo. El campo en sí lo hemos dado por bueno:
provino de un error cuadrático no ponderado sobre un valor objetivo que
elegimos. En la siguiente sección examinamos por qué esta pérdida es la
adecuada y qué cambia al elegir el valor objetivo, la trayectoria y la
ponderación.

<!--en:30ac03ff-->
## Resumen

<!--en:6469307d-->
Dado que el entrenamiento depende únicamente de la distribución marginal de $\mathbf{x}_t$ en cada instante $t$, una sola red entrenada admite toda la familia de muestreadores DDIM parametrizada por la intensidad de estocasticidad $\eta \ge 0$. Con $\eta = 0$, DDIM es determinista y coincide con el método de Euler aplicado a la ecuación diferencial ordinaria de flujo de probabilidad $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ en las coordenadas reescaladas $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha_t, \sigma_t/\alpha_t)$. En el modelo de Fashion-MNIST, los solucionadores deterministas de ODE superan de manera sistemática a los muestreadores estocásticos ($\eta = 1$ y la cadena ancestral) con presupuestos pequeños y moderados: el método de Heun de segundo orden en la malla lineal alcanza la meseta de FD del modelo en unas 20 evaluaciones, mientras que el solucionador multipaso de Adams-Bashforth de segundo orden alcanza la meseta con guiado en 50 evaluaciones, a razón de una evaluación por paso. Ejecutar la ODE determinista en sentido inverso (`ddim_invert`) lleva cualquier imagen a un código de ruido latente, lo que permite la interpolación esférica latente, la edición de imágenes mediante adición parcial de ruido y el inpainting por reemplazo sin reentrenar.

<!--en:2294243a-->
## Ejercicios

<!--en:9856a47d-->
1. **El paso directo y el miembro markoviano.** ● Dado $\mathbf{x}_0$, extraiga
   $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ y
   $\mathbf{x}_s$ a partir de la :eqref:`eq_diffusion-ddim-family` con el mismo
   $\boldsymbol\epsilon$.
    1. Calcule la media y la covarianza de $\mathbf{x}_t$ dados
       $\mathbf{x}_s$ y $\mathbf{x}_0$ al condicionar la distribución gaussiana conjunta.
    1. Demuestre que la media depende de $\mathbf{x}_0$ salvo cuando $\tilde\sigma$
       toma su valor en $\eta = 1$, que en ese caso la distribución condicional es el
       paso directo $\mathbf{x}_t = (\alpha_t / \alpha_s) \mathbf{x}_s +
       \sqrt{\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2}\,
       \boldsymbol\nu$ de la cadena de adición de ruido de
       la :numref:`sec_diffusion-gaussian-paths`, y concluya que esta cadena
       es el único miembro de la familia cuyo proceso directo es markoviano.
    1. Demuestre que, con $\tilde\sigma = 0$ en cada paso, el proceso directo
       es $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t
       \boldsymbol\epsilon$ con un único $\boldsymbol\epsilon$ compartido por todos
       los instantes. ¿Por qué la regresión no puede distinguir entre estos procesos directos?
   :exlabel:`ex_samplers-forward-step`

<!--en:3dd5c07c-->
1. **Datos gaussianos.** Suponga que los datos son unidimensionales con distribución
   $\mathcal{N}(0, v)$.
    1. En las coordenadas $(\bar x, \bar\sigma)$, demuestre que la estimación exacta
       del ruido es $\hat\epsilon = \bar\sigma \bar x / (v + \bar\sigma^2)$,
       que un salto determinista de $\bar\sigma$ a $\bar\sigma'$
       multiplica $\bar x$ por $(v + \bar\sigma \bar\sigma') / (v +
       \bar\sigma^2)$, y que el flujo exacto lo multiplica por $\sqrt{(v +
       \bar\sigma'^2) / (v + \bar\sigma^2)}$.
    1. Demuestre que el factor del salto nunca supera al exacto, con
       igualdad solo para $\bar\sigma' = \bar\sigma$. ¿Qué implica esto para
       la varianza de las muestras deterministas de datos gaussianos en cualquier malla?
    1. Tome ahora cualquier miembro de la familia de la :eqref:`eq_diffusion-ddim-step`
       con $0 \leq \eta \leq 1$ y estimaciones exactas. Escriba la varianza de
       $x_s$ tras un paso desde $x_t \sim \mathcal{N}(0, \alpha_t^2 v +
       \sigma_t^2)$ en función de $c = \sqrt{\sigma_s^2 -
       \tilde\sigma^2}$, y demuestre con la desigualdad de Cauchy-Schwarz que
       se mantiene por debajo del valor exacto $\alpha_s^2 v + \sigma_s^2$ y disminuye a medida que $\eta$
       crece. ¿Cuál de las dispersiones mostradas en esta sección explica este resultado?
    1. Tome $v = 0.25$, la varianza de una coordenada de un modo de `mix`.
       Calcule la desviación estándar $s$ de las muestras deterministas a partir de $x_1
       \sim \mathcal{N}(0, 1)$ en las mallas con preservación de varianza con 200,
       50, 20, 10 y 5 pasos. Compare $2s^2$, la dispersión de una
       nube bidimensional con esta desviación estándar por coordenada,
       con el valor $0.5$ de los datos y con las dispersiones mostradas en esta sección.
       ¿Un modo gaussiano predice la contracción de la mezcla, una contracción mayor
       o una menor?
   :exlabel:`ex_samplers-gaussian-data`

<!--en:934801a8-->
1. [extended] **Un muestreador de segundo orden en log-SNR.** ●● DPM-Solver-2
   :cite:`Lu.Zhou.Bao.ea.2022` da un paso de $\bar\sigma$ a
   $\bar\sigma'$ en dos evaluaciones, la segunda en el punto medio
   $\bar\sigma_m = \sqrt{\bar\sigma \bar\sigma'}$ en $\log \bar\sigma$:
   $\bar{\mathbf{x}}_m = \bar{\mathbf{x}} + (\bar\sigma_m - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ y
   $\bar{\mathbf{x}}' = \bar{\mathbf{x}} + (\bar\sigma' - \bar\sigma)\,
   \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_m, \bar\sigma_m)$.
    1. Sea $h = \log(\bar\sigma / \bar\sigma')$. Escriba el cambio exacto de
       $\bar{\mathbf{x}}$ durante el paso como una integral de
       $\hat{\boldsymbol\epsilon}$ a lo largo de la trayectoria, y demuestre que el
       error local de la actualización es $O(\bar\sigma h^3)$, mientras que el del
       paso de Euler es $O(\bar\sigma h^2)$. Suponga que
       $\hat{\boldsymbol\epsilon}$ es una función suave de $\log \bar\sigma$
       a lo largo de la trayectoria y lipschitziana en $\mathbf{x} =
       \bar{\mathbf{x}} / \sqrt{1 + \bar\sigma^2}$, por lo que tiene una constante de
       orden $1/\bar\sigma$ en $\bar{\mathbf{x}}$ para valores grandes de $\bar\sigma$.
    1. Implemente la actualización con la interfaz `pred(x, alpha, sigma)`,
       mediante $\alpha = 1 / \sqrt{1 + \bar\sigma^2}$ y $\sigma = \bar\sigma
       \alpha$, y dé el último paso hasta $\bar\sigma = 0$ con el método de Euler.
       Compárela con `ode_sample`, `heun_sample` y
       `multistep_sample` con unas 11, 21 y 51 evaluaciones, en la mezcla
       con `pred_exact` según la distancia a una referencia de 1000 pasos, y en
       imágenes según la FD.
    1. Repita el experimento con niveles espaciados uniformemente en $\log \bar\sigma$ entre 80 y
       0.002. ¿Qué combinación de método y malla es la mejor para cada presupuesto?
   :exlabel:`ex_samplers-dpm-solver`

<!--en:512c2a12-->
1. **La varianza inversa óptima.** ● Un paso estocástico de $t$ a $s$ se desplaza
   hasta la media a posteriori $\alpha_s \hat{\mathbf{x}}_0 + \sigma_s \kappa
   \hat{\boldsymbol\epsilon}$ y añade ruido gaussiano de varianza $v$ por
   coordenada. :citet:`ho2020denoising` probaron la varianza del paso directo y
   la varianza a posteriori; :citet:`Bao.Li.Zhu.ea.2022` encontraron el mejor valor de $v$
   para cualesquiera datos. Suponga estimaciones exactas y sea $\bar e_t =
   \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 / d$
   el error por coordenada de la estimación exacta del ruido en el instante $t$ en $d$
   dimensiones.
    1. El ejercicio :exref:`ex_gaussian-paths-gaussian-reversal`a de
       la :numref:`sec_diffusion-integration` muestra que la verdadera transición
       inversa $q(\mathbf{x}_s \mid \mathbf{x}_t)$ tiene covarianza $\tau^2
       \mathbf{I} + c^2 \textrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)$, donde
       $c$ es el coeficiente de $\mathbf{x}_0$ en la media de
       $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$. Escriba esa media como
       $\alpha_s \mathbf{x}_0 + \sigma_s \kappa \boldsymbol\epsilon$ con
       $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t
       \mathbf{x}_0)/\sigma_t$, y concluya que $\tau^2 = \tilde\sigma^2$,
       la varianza a posteriori, y que $c = k = \alpha_s - \sigma_s \kappa\,
       \alpha_t / \sigma_t$. ¿Cuál es la media de la verdadera transición
       inversa?
    1. Demuestre que el valor de $v$ que minimiza la divergencia KL esperada de
       $q(\mathbf{x}_s \mid \mathbf{x}_t)$ al paso gaussiano es
       $v^\star = \tilde\sigma^2 + k^2 \bar\sigma_t^2 \bar e_t$, y que
       $\bar e_t = 1 - \sigma_t^2\, \mathbb{E}\|\nabla \log
       p_t(\mathbf{x}_t)\|^2 / d$, de modo que $v^\star$ se obtiene únicamente a partir del score.
    1. Demuestre que $v^\star$ es la varianza a posteriori cuando los datos son un solo
       punto, y la varianza del paso directo cuando los datos siguen una distribución
       gaussiana estándar en la trayectoria con preservación de varianza.
    1. (Opcional, código.) Estime $\bar e_t$ en la mezcla con
       `pred_exact` en la malla con preservación de varianza de 50 pasos, y compare la
       dispersión de 20 000 muestras del paso estocástico con las tres
       varianzas.
   :exlabel:`ex_samplers-optimal-variance`

<!--en:cbf31aa2-->
1. [code] **Inpainting con armonización.** ● Los completados de `inpaint`
   pueden discrepar de la mitad conocida a lo largo de la frontera.
    1. Mida la costura: la diferencia absoluta media entre las filas 13 y 14
       de los completados, en comparación con la misma magnitud para imágenes reales de prueba.
    1. RePaint :cite:`Lugmayr.Danelljan.Romero.ea.2022` permite que ambas mitades
       intercambien información: tras cada paso de $t$ a $s$, vuelve a añadir ruido al
       resultado hasta $t$ con el paso directo y repite el paso $r$
       veces por nivel. Impleméntelo con $r \in \{1, 5, 10\}$ en 50 niveles
       y vuelva a medir la costura. ¿Cuál es el costo de cada repetición?
    1. Extraiga cinco completados de una imagen de prueba para cada $r$. ¿Hasta qué punto
       varían?
   :exlabel:`ex_samplers-repaint`

<!--en:ec7506f3-->
1. [code] **Edición hacia otra clase.** Utilice el modelo condicional por clase
   de esta sección y guíelo con
   `d2l.make_pred(d2l.cfg(ema, c, gamma), lin, 'velocity')`, donde `c` contiene
   una etiqueta por imagen.
    1. Añada ruido a 100 imágenes de prueba de pantalones hasta $t_0 \in \{0.3, 0.5, 0.7, 0.9\}$
       e integre de vuelta con 25 pasos de DDIM hacia la etiqueta de vestidos, con
       $\gamma = 1$ y $\gamma = 2$. Indique la fracción de salidas que
       `cnn` clasifica como vestidos y la distancia cuadrática por píxel respecto a la
       entrada, como en la celda de edición.
    1. A partir de ruido puro, muestree con la etiqueta de pantalones y $\gamma = 1$
       desde $t = 1$ hasta $t^*$, y luego con la etiqueta de vestidos y las
       dos escalas de (a) hasta $t = 0$ (`ddim_sample` acepta `t_start` y
       `t_end`), para $t^* \in \{0.3, 0.5, 0.7, 0.9\}$. Represente la fracción
       clasificada como vestidos en función de $t^*$, junto a la curva de (a) en función de
       $t_0$, y compare ambas con el tiempo de compromiso del ejercicio
       :exref:`ex_gaussian-paths-commitment-time` de
       la :numref:`sec_diffusion-integration` en la mezcla.
    1. Demuestre que, con una red exacta, ambos experimentos con el mismo
       $\gamma$ y $t_0 = t^*$ producen salidas con la misma distribución.
       ¿Qué diferencias permanecen entre las curvas y de dónde proceden?

    *El apartado (a) está adaptado de Berkeley CS180/280A,
    [Project 5A](https://cal-cs180.github.io/fa25/hw/proj5/parta.html)
    (otoño de 2025), sección 1.7.3.*
   :exlabel:`ex_samplers-class-edit`

<!--en:98daaf49-->
[Discusiones](https://d2l.discourse.group/t/36890)

<!--en:98ceeff4-->
Muestreadores rápidos de difusión, inversión y edición<br>**Familia DDIM (η) · solucionadores de ODE de Heun y multipaso · colocación de la malla de pasos · inversión de ODE y slerp · edición por ruido parcial · inpainting**

<!--en:83d68880-->
::: {.slide title="Por qué una sola red entrenada admite múltiples muestreadores"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:ee74887b-->
- **El entrenamiento solo depende de las marginales en cada instante $p_t(\mathbf{x}_t)$:** La pérdida de regresión nunca depende de la transición conjunta $q(\mathbf{x}_s, \mathbf{x}_t \mid \mathbf{x}_0)$ entre dos niveles de ruido $s < t$.

<!--en:4a488913-->
- **Familias inversas no markovianas (Song, Meng y Ermon, 2020):** Toda transición de $t \to s$ que conserve la marginal $\mathcal{N}(\alpha_s\mathbf{x}_0, \sigma_s^2\mathbf{I})$ es acorde con el predictor entrenado $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$.

<!--en:bd3829ad-->
- **Tres palancas para el muestreo rápido:** Estocasticidad $\eta$, solucionadores de ODE de orden superior (Heun / multipaso) y colocación de la malla de pasos ($\bar\sigma_i$).

<!--en:927163f2-->
::: {.slide title="La familia DDIM: reparto del presupuesto de ruido"}

<!--en:b72e0277-->
[Pasos inversos que conservan la marginal]{.kicker}

<!--en:b973674d-->
- **Conservación de la marginal para todo $\tilde\sigma \in [0, \sigma_s]$:** Condicionados a $\mathbf{x}_0$, los términos ortogonales de ruido conservado y ruido nuevo tienen varianzas $(\sigma_s^2 - \tilde\sigma^2) + \tilde\sigma^2 = \sigma_s^2$.

<!--en:d9e6501c-->
- **Parámetro de estocasticidad DDIM $\eta \ge 0$:** Escala $\tilde\sigma$ respecto a la desviación estándar de la distribución a posteriori del proceso directo mediante $\kappa = \bar\sigma_s/\bar\sigma_t < 1$.

<!--en:e231c8f4-->
::: {.slide title="Comparación entre DDIM (η = 0, 1) y la cadena ancestral"}

<!--en:7b41db4e-->
[ODE determinista frente a cadenas estocásticas]{.kicker}

<!--en:0891a3fa-->
Fijar $\eta = 0$, $\eta = 1$ o emplear la varianza ancestral de Ho et al. define tres procesos inversos distintos a partir de exactamente las mismas predicciones de la red $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$:

<!--en:23630098-->
- **$\eta = 0$ (DDIM determinista = ODE de Euler):** $\tilde\sigma = 0$, por lo que $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$, o bien $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}$, un paso exacto de Euler de $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$.

<!--en:90054787-->
- **$\eta = 1$ (DDIM con varianza a posteriori):** $\tilde\sigma^2 = \sigma_s^2(1 - \kappa^2)$ es la varianza condicional exacta de $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ (exacta cuando los datos son un único punto).

<!--en:e45ea57b-->
- **Cadena ancestral:** Usa la varianza mayor del paso directo $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$ (exacta para datos $\mathcal{N}(\mathbf{0}, \mathbf{I})$ en VP).

<!--en:06b4d705-->
::: {.slide title="Error de primer orden por pasos largos en la mezcla 2D" layout="tight"}

<!--en:b3f03045-->
[Predictor exacto según el presupuesto de pasos]{.kicker}

<!--en:3d5ba352-->
Al ejecutar DDIM ($\eta = 0, 1$) y la cadena ancestral con el predictor exacto de la mezcla `pred_exact` desde $20{,}000$ puntos iniciales con $N \in \{5, 10, 20, 50, 200, 1000\}$ pasos se aísla el error puro de discretización:

<!--en:a7467eb7-->
- **Convergencia de primer orden $O(1/N)$:** La distancia $L_2$ media de las muestras con $\eta = 0$ a la trayectoria de 1000 pasos se reduce a la mitad cada vez que $N$ se duplica ($0.40$ en $5$ pasos $\to$ $0.21$ en $10$ $\to$ $0.04$ en $50$).

<!--en:e13a16b0-->
- **Contracción sistemática de los modos con pasos gruesos:** Con $N = 10$ pasos, DDIM determinista ($\eta = 0$) contrae la dispersión dentro de cada modo a **$0.38$** (frente a $0.48$ en los datos reales), pues mantener $\hat{\boldsymbol\epsilon}$ constante a lo largo de un paso elimina demasiado ruido.

<!--en:a93e9303-->
::: {.slide title="Error de primer orden por pasos largos en la mezcla 2D (cont.)" layout="tight"}

<!--en:b3f03045-2-->
[Predictor exacto según el presupuesto de pasos]{.kicker}

<!--en:f0d504a6-->
- **Por qué $\eta = 1$ contrae aún más ($0.32$):** Sustituir el ruido conservado correlacionado $\hat{\boldsymbol\epsilon}$ por ruido nuevo ortogonal $\boldsymbol\xi$ elimina el término cruzado positivo con $\hat{\mathbf{x}}_0$, mientras que la cadena ancestral infla en exceso la dispersión hasta **$0.52$**.

<!--en:03f24b62-->
::: {.slide title="Integración de segundo orden: predictor-corrector de Heun"}

<!--en:b7783c2c-->
[Reducción del error de discretización de O(h) a O(h²)]{.kicker}

<!--en:540d9aaa-->
- **Promedio trapezoidal de pendientes:** Da un paso de ensayo de Euler hasta $\bar{\mathbf{x}}'$ y promedia las pendientes inicial y final ($2$ NFE/paso), lo que reduce el error local de $O(\Delta^2)$ a $O(\Delta^3)$.

<!--en:c81a22c5-->
- **Comprobación cuantitativa en $\mathcal{N}(\mathbf{0}, \mathbf{I})$ ($\bar\sigma: 1 \to 0.5$):** El factor exacto es $0.7906$; Euler da $0.7500$ (error $-0.0406$), mientras que Heun da $0.8000$ (error $4.3\times$ menor: $+0.0094$).

<!--en:df160eb3-->
::: {.slide title="Integradores exponenciales y solucionadores multipaso"}

<!--en:9d90d635-->
[Exactitud de segundo orden con una evaluación por paso]{.kicker}

<!--en:f3b32664-->
- **Coordenadas de integrador exponencial ($\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$):** Se integra analíticamente la deriva lineal y queda $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$, regida únicamente por la red neuronal.

<!--en:fa9977c7-->
- **Adams-Bashforth de segundo orden (`multistep_sample` / DPM-Solver++):** Reutiliza la pendiente almacenada en caché $\hat{\boldsymbol\epsilon}'$ del paso anterior $\Delta'$ para extrapolar linealmente al punto medio con **1 NFE por paso**.

<!--en:7d1a2af9-->
::: {.slide title="Ubicación de la malla de pasos: lineal, VP y EDM"}

<!--en:e636bdeb-->
[¿Dónde debe invertir sus evaluaciones un solucionador?]{.kicker}

<!--en:d014ea05-->
Karras et al. (2022) desacoplaron la **malla de pasos de muestreo** $\{\bar\sigma_0, \ldots, \bar\sigma_N\}$ de la programación de entrenamiento y propusieron la **malla EDM** polinómica, espaciada uniformemente en $\bar\sigma^{1/\rho}$ ($\bar\sigma_{\max} = 80, \bar\sigma_{\min} = 0.002, \rho = 7$):

<!--en:221b167d-->
- **Contraste en la distribución de $\bar\sigma = \sigma/\alpha$:** Con un presupuesto de 10 pasos, las mallas VP y EDM invierten $4$ pasos con ruido muy alto ($\bar\sigma > 4$, donde las imágenes son casi ruido gaussiano puro y las trayectorias son rectas), mientras que la malla lineal salta $\infty \to 9 \to 4$ y sitúa **$7$ de sus $10$ pasos en la banda crítica de formación de estructura $\bar\sigma \in [0.11, 4.0]$**.

<!--en:479480f9-->
::: {.slide title="Muestreadores deterministas frente a estocásticos en prendas"}

<!--en:f61326be-->
[Benchmark empírico según el número de pasos]{.kicker}

<!--en:3a9c6776-->
En la U-Net condicionada por clase entrenada en Fashion-MNIST, se evalúa la FD de 1000 muestras en tres realizaciones aleatorias emparejadas de ruido (media $\pm$ semiamplitud; el límite inferior entre imágenes reales es de unos $0.9$, con una semiamplitud de $0.15$-$0.2$):

<!--en:de1648c2-->
- **DDIM determinista ($\eta = 0$) domina en todo presupuesto $\le 200$ pasos:** Obtiene una FD entre un tercio y casi la mitad menor que $\eta = 1$ en el intervalo de $10$-$200$ pasos, y con $50$ pasos ($\approx 1.7$-$1.8$) ya se acerca a la meseta de $1{,}000$ pasos ($\approx 1.3$).

<!--en:9ec3b90f-->
- **Por qué falla la cadena ancestral con $\le 100$ pasos:** Su varianza del paso directo $\sigma_t^2(1 - \kappa^2)$ inyecta demasiado ruido para imágenes en mallas gruesas, con $\mathrm{FD} \approx 8$-$11$ en $50$ pasos (peor que DDIM de 10 pasos, con unos $5.4$), y solo empata con $\eta = 0$ en $1{,}000$ pasos.

<!--en:b62e53aa-->
::: {.slide title="Orden del solucionador frente a malla con igual número de evaluaciones"}

<!--en:46fccc65-->
[Comparación de solucionadores de Euler, Heun y multipaso]{.kicker}

<!--en:6c65ad2f-->
Al comparar Euler, Heun ($2$ NFE/paso) y Adams-Bashforth multipaso de segundo orden ($1$ NFE/paso) a igualdad de **evaluaciones de la función de la red (NFE)** en tres mallas, se observa una fuerte interacción entre la ubicación de la malla y el orden del solucionador:

<!--en:287de2eb-->
::: {.slide title="Convergencia de la FD frente a evaluaciones de la red"}

<!--en:fbaeacd5-->
[Alcance de la meseta asintótica del modelo]{.kicker}

<!--en:cd0329d5-->
Al representar la FD frente al total de evaluaciones de la red en ejes log-log se aprecia con qué rapidez satura cada solucionador el techo asintótico de calidad del modelo ($\mathrm{FD} \approx 1.15$-$1.30$):

<!--en:0e455f05-->
- **Bastan 20 evaluaciones con Heun de segundo orden:** En la malla lineal, Heun alcanza $\mathrm{FD} \approx 1.2$-$1.3$ con solo $20$ evaluaciones ($11$ pasos) y así iguala $1{,}000$ pasos ancestrales con **$1/50\text{th}$ del cómputo**.

<!--en:0f6bc60d-->
- **50 evaluaciones para multipaso, de 50 a 100 para Euler:** El solucionador multipaso alcanza $\approx 1.2$-$1.3$ en $50$ evaluaciones en la malla lineal; Euler sigue en $\approx 1.4$-$1.5$ en ese punto.

<!--en:c9a3263b-->
- **Por qué las mallas EDM se rezagan con $10$-$20$ NFE aquí:** Invertir el $40\%$ de los pasos en $\bar\sigma > 4$ deja pocos pasos para el régimen intermedio donde se forman las prendas de $28 \times 28$.

<!--en:b6849935-->
::: {.slide title="Error de trayectoria frente a FD con guiado (γ = 1, 2)"}

<!--en:a684a361-->
[Comparación de solucionadores frente a una referencia de 200 NFE]{.kicker}

<!--en:d5c4a253-->
¿Implica siempre una FD más baja un menor error de integración de la ODE por imagen? Se mide la distancia media cuadrática (RMS) por píxel respecto a una referencia de Heun de 200 NFE junto con la FD en $\gamma = 1$ (condicional sin guiado) y $\gamma = 2$ (CFG):

<!--en:f9e1a285-->
- **FD distribucional frente a exactitud puntual de la trayectoria:** Con $10$ NFE ($\gamma = 1$), Heun presenta *mayor* error RMS puntual que Euler ($0.12$-$0.13$ frente a unos $0.1$), pero **la mitad de FD** (unos $1.6$ frente a unos $3.2$): Euler difumina las imágenes hacia la media, mientras que Heun genera prendas nítidas que se desvían ligeramente de la trayectoria exacta.

<!--en:66920238-->
- **Con guiado ($\gamma = 2$), gana el método multipaso:** Extrapolar $(1-\gamma)\mathbf{u}_\varnothing + \gamma\mathbf{u}_c$ vuelve la ODE más rígida; el solucionador multipaso de segundo orden logra el menor error RMS de trayectoria y alcanza la meseta de FD para $\gamma = 2$ en $50$ evaluaciones.

<!--en:fead584f-->
::: {.slide title="Visualización de artefactos de muestreadores desde un mismo ruido"}

<!--en:36b77850-->
[Convergencia determinista frente al moteado ancestral]{.kicker}

<!--en:6b03ffdb-->
Generar ocho prendas a partir exactamente del mismo ruido inicial $\mathbf{z}$ y las mismas etiquetas de clase con cuatro muestreadores hace visible la tabla cuantitativa de un vistazo:

<!--en:4c0fab78-->
- **Fila 1 (ancestral, 50 pasos):** El exceso de varianza del paso directo deja un moteado visible de sal y pimienta en fondos y tejidos.

<!--en:07fdb450-->
- **Fila 2 (DDIM, 10 pasos):** Suaviza y borra los estampados finos y los bordes de los cuellos.

<!--en:83d39a60-->
- **Filas 3 y 4 (DDIM con 50 NFE frente a Heun con 20 NFE):** Coinciden columna por columna en postura, sombreado y detalles nítidos, lo que confirma que ambos convergen a la misma aplicación determinista de la ODE.

<!--en:56d0473d-->
::: {.slide title="Protocolo práctico para seleccionar un muestreador"}

<!--en:ddfced43-->
[Cómo ajustar el muestreo para un modelo nuevo]{.kicker}

<!--en:1e410eda-->
Dado que el número óptimo de pasos depende de la resolución de imagen, la programación de entrenamiento y la escala de guiado $\gamma$, conviene aplicar un protocolo emparejado de duplicación al desplegar un modelo nuevo:

<!--en:88b1ce0e-->
1. **Fijar semillas de ruido emparejadas y una métrica calibrada:** Extraer un tensor fijo de ruido de validación $\mathbf{Z}$ ($n \ge 1{,}000$) y medir la FD frente al límite inferior de referencia entre imágenes reales con el mismo $n$.

<!--en:c9793c4d-->
2. **Empezar con un método determinista en la malla nativa de entrenamiento:** Usar Heun de segundo orden (para $\gamma = 1$) o un solucionador multipaso de segundo orden / DPM-Solver++(2M) (para generación guiada con $\gamma > 1$) sobre la malla de la trayectoria de entrenamiento.

<!--en:d0b27102-->
3. **Duplicar las NFE hasta que la FD varíe menos que la dispersión entre ejecuciones:** Cuando duplicar las evaluaciones ($10 \to 20 \to 50 \to 100$) modifica la FD menos que la amplitud entre semillas, el error de discretización del solucionador es despreciable; cualquier brecha restante respecto al límite inferior real corresponde a la capacidad del modelo o al error de entrenamiento.

<!--en:3b9842a6-->
::: {.slide title="Inversión determinista de la ODE: de imagen a código latente"}

<!--en:95218bad-->
[Ejecución hacia adelante de la ODE de flujo de probabilidad]{.kicker}

<!--en:2b3bfc29-->
Como la ODE de flujo de probabilidad es determinista y reversible, ejecutar pasos de Euler en sentido ascendente de $t = 0$ a $1$ (`ddim_invert`) codifica cualquier imagen real $\mathbf{x}_0$ en un código latente de ruido $\mathbf{z} = \mathbf{x}_1$:

<!--en:35d96e43-->
::: {.slide title="Análisis del error de inversión de ida y vuelta y la norma del código"}

<!--en:27f9d156-->
[Por qué los códigos invertidos son más estrechos que N(0, I)]{.kicker}

<!--en:b6a4250b-->
- **Desajuste de pendiente local:** Euler hacia adelante ($t \to t'$) evalúa $\hat{\boldsymbol\epsilon}$ en el extremo inferior $t$, mientras que Euler inverso ($t' \to t$) evalúa $\hat{\boldsymbol\epsilon}$ en el extremo superior $t'$.

<!--en:b4cb1a1f-->
- **Error de discretización, no irregularidad del campo:** Al aumentar el número de pasos $10 \to 50 \to 200$, el MSE de ida y vuelta cae más de $100\times$ ($\approx 0.035 \to \approx 0.003 \to 0.0002$) tanto en la U-Net como en el oráculo 2D exacto.

<!--en:54f5ad84-->
- **Contracción de la norma del código (`std` $\approx 0.7$-$0.85 < 1$):** Euler hacia adelante subamplifica la varianza en trayectorias curvas.

<!--en:05f31c43-->
::: {.slide title="Interpolación esférica (Slerp) en el espacio latente"}

<!--en:919a23ac-->
[Recorrido entre dos imágenes reales]{.kicker}

<!--en:c3acfe97-->
¿Por qué no se puede interpolar linealmente ($(1 - u)\mathbf{z}_0 + u\mathbf{z}_1$) entre dos códigos de ruido invertidos $\mathbf{z}_0, \mathbf{z}_1 \in \mathbb{R}^{784}$?

<!--en:50f414de-->
- **Riesgo de colapso de norma en alta dimensión:** Dos vectores gaussianos independientes en $d = 784$ dimensiones son casi ortogonales ($\omega \approx \pi/2$) con norma $r \approx \sqrt{d}$. Su punto medio lineal $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ tiene norma $r / \sqrt{2} \approx 0.71\,r$, por lo que queda completamente fuera de la capa esférica de $\mathcal{N}(\mathbf{0}, \mathbf{I})$ donde se entrenó el modelo de eliminación de ruido.

<!--en:583f37ca-->
- **Interpolación lineal esférica (Slerp):** Rota a lo largo del círculo máximo de radio constante $r$ que conecta $\mathbf{z}_0$ y $\mathbf{z}_1$ con ángulo $\cos\omega = \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\|\|\mathbf{z}_1\|}$:
  $$\mathbf{z}_u = \frac{\sin\big((1 - u)\omega\big)\,\mathbf{z}_0 + \sin(u\omega)\,\mathbf{z}_1}{\sin\omega}, \qquad u \in [0, 1]$$

<!--en:a65a007d-->
::: {.slide title="Edición mediante adición parcial de ruido (SDEdit)" layout="tight"}

<!--en:817483fd-->
[Equilibrio entre fidelidad a la entrada y realismo de la muestra]{.kicker}

<!--en:b5bc8d8d-->
Dada una entrada tosca como un boceto o una composición borrosa $\mathbf{y}$ (aquí las 10 siluetas borrosas de media de la clase, $\mathrm{FD} \approx 87$), **SDEdit** (Meng et al., 2022) corrompe $\mathbf{y}$ hasta un instante intermedio $t_0 \in (0, 1]$ e integra hacia atrás desde $t_0$ hasta $0$:

<!--en:cc6d139e-->
- **$t_0 = 0.3$ pequeño (alta fidelidad, bajo realismo):** Mantiene pequeño el MSE por píxel respecto a la entrada ($\approx 0.02$), pero el ruido es demasiado débil para borrar el desenfoque artificial ($\mathrm{FD} \approx 30$).

<!--en:e0d7ade2-->
- **Punto óptimo $t_0 = 0.7$:** El ruido borra el desenfoque de alta frecuencia mientras $\alpha_{0.7} = 0.3$ conserva la postura y la silueta generales, y sintetiza texturas nítidas ($\mathrm{FD} \approx 4$).

<!--en:6a14dc9b-->
- **Ruido completo $t_0 = 1.0$:** Olvida $\mathbf{y}$ por completo ($\mathrm{FD}$ inferior a $2$).

<!--en:cf2dca5a-->
::: {.slide title="Edición mediante adición parcial de ruido (SDEdit) (cont.)"}

<!--en:817483fd-2-->
[Equilibrio entre fidelidad a la entrada y realismo de la muestra]{.kicker}

<!--en:7e58945b-->
A medida que $t_0$ crece, la distancia a la entrada $\mathbf{y}$ aumenta mientras la FD disminuye:

<!--en:53c32f85-->
::: {.slide title="Inpainting por reemplazo zero-shot"}

<!--en:96b81cd3-->
[Condicionamiento en observaciones parciales de píxeles]{.kicker}

<!--en:0a69ec22-->
Dados píxeles conocidos $\mathbf{y}$ en una máscara binaria $\mathbf{m} \in \{0, 1\}^{28 \times 28}$ (aquí la mitad superior de una imagen), el **inpainting por reemplazo** (Song et al., 2021) ejecuta pasos estándar de DDIM y sobrescribe la región enmascarada en cada nivel $s$ con una copia nueva con ruido de $\mathbf{y}$:

<!--en:45c76bff-->
- **Sin reentrenamiento:** Distintas realizaciones aleatorias iniciales de ruido producen completados diversos de la mitad inferior.

<!--en:42d2eda1-->
- **Limitación en la unión de la frontera:** Como el paso libre y la sobrescritura se aplican por separado, pueden aparecer desajustes de textura en la unión de la fila 14 (corregidos por los pasos de remuestreo de ida y vuelta de RePaint; Lugmayr et al., 2022).

<!--en:567c26bf-->
::: {.slide title="Repaso de conceptos: DDIM, Heun y geometría de Slerp"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:6b539ce5-->
Comprobar la comprensión de los solucionadores rápidos de difusión y de la inversión determinista:

<!--en:8ef7ae23-->
1. **Fracción de reemplazo de ruido con $\eta = 1$:** En una malla VP de 10 pasos, el primer paso desciende de $\bar\sigma_t = 152$ a $\bar\sigma_s = 59$. Dado que $\mathrm{SNR} = 1/\bar\sigma^2$, ¿qué fracción $f = 1 - \mathrm{SNR}_t/\mathrm{SNR}_s$ de la varianza del ruido en el nivel $s$ se reemplaza por ruido nuevo $\boldsymbol\xi$ cuando $\eta = 1$?

<!--en:5ccbe724-->
2. **Por qué el muestreo ancestral genera motas en 50 pasos:** ¿Por qué la cadena ancestral de 50 pasos produce imágenes granuladas ($\mathrm{FD} \approx 8$-$11$) mientras que DDIM de 50 pasos ($\eta = 0$) resulta nítido ($\mathrm{FD} \approx 1.7$-$1.8$), aunque ambos empatan en $1{,}000$ pasos?

<!--en:7b1b1db8-->
3. **¿Cuándo es exacta la inversión de ida y vuelta de DDIM?** Bajo un oráculo exacto de velocidad, ¿para qué distribución de datos es exacta `ddim_sample(ddim_invert(x0))` en solo $1$ paso, y por qué falla la interpolación lineal entre dos códigos $\mathbf{z}_0, \mathbf{z}_1$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:bf7b2738-->
1. $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s = (\bar\sigma_s / \bar\sigma_t)^2 = (59 / 152)^2 \approx 0.151$, de modo que $f = 1 - \kappa^2 \approx \mathbf{84.9\%}$ de la varianza del ruido se reemplaza por ruido nuevo.

<!--en:e459bb30-->
2. La cadena ancestral inyecta la varianza del paso directo $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$. En una malla de 50 pasos con ruido bajo, $\sigma_t^2/\sigma_s^2 \gg 1$, lo que inyecta ruido excesivo cuando la prenda ya está casi determinada; en $1{,}000$ pasos, $\sigma_t^2/\sigma_s^2 \approx 1$.

<!--en:b916dd2e-->
3. La inversión es exacta en 1 paso cuando $\hat{\boldsymbol\epsilon}$ es constante a lo largo de las trayectorias (un único punto de datos). Para dos códigos ortogonales de norma $r$, la norma del punto medio lineal $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ se reduce a $r/\sqrt{2} \approx 0.71r$ y queda fuera de la capa esférica gaussiana unitaria.

<!--en:077f6107-->
::: {.slide title="Resumen: muestreadores rápidos, inversión y edición"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:2749fff8-->
| Método / herramienta | Regla de actualización en $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha, \sigma/\alpha)$ | Orden y costo por paso | Resultado empírico clave y función |

<!--en:3b9db009-->
| **DDIM ($\eta = 0$)** | $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}_t$ | Orden 1 ($O(h)$), 1 NFE | Euler exacto en la ODE de flujo; necesita $50$-$100$ NFE para alcanzar la meseta |

<!--en:b2f79ceb-->
| **DDIM estocástico ($\eta > 0$)** | $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\hat{\boldsymbol\epsilon} + \tilde\sigma\boldsymbol\xi$ | SDE de orden 1, 1 NFE | $\eta = 1$ usa la varianza a posteriori; rinde por debajo de $\eta = 0$ con $\le 200$ pasos |

<!--en:dd654f99-->
| **Método de Heun** | Promedio de las pendientes inicial y de ensayo de Euler | Orden 2 ($O(h^2)$), 2 NFE | Alcanza la meseta asintótica de FD en **$20$ NFE** en malla lineal |

<!--en:ab614edd-->
| **Multipaso (AB2 / DPM++)** | $\bar{\mathbf{x}}_t + \Delta\big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}')\big)$ | Orden 2 ($O(h^2)$), 1 NFE | Reutiliza la pendiente anterior; mejor solucionador con CFG ($\gamma = 2$) |

<!--en:8689de0c-->
| **Inversión DDIM y Slerp** | Euler hacia adelante $t: 0 \to 1$; arco de círculo máximo | Error de ida y vuelta $O(h)$ | Codifica imágenes reales en códigos de ruido $\mathbf{z}$ conservando $\|\mathbf{z}\|$ |

<!--en:4258547b-->
| **SDEdit e inpainting** | Inicio en $t_0 \in (0, 1)$ o sobrescritura con máscara $\mathbf{m}$ | Zero-shot (sin reentrenamiento) | $t_0$ equilibra fidelidad frente a realismo; la sobrescritura con máscara completa regiones faltantes |
