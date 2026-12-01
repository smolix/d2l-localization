<!--en:17747603-->
# Difusión discreta

<!--en:9859e393-->
Todos los modelos de las secciones anteriores se basaban en añadir ruido gaussiano a vectores continuos: puntos en $\mathbb{R}^2$, intensidades de píxeles o representaciones latentes de un autocodificador. Las secuencias discretas, como los tokens de texto, el código fuente o los tokens de imagen cuantizados, no pueden perturbarse sumándoles pequeños números reales. Mientras que los modelos autorregresivos (:numref:`sec_gpt`) generan $L$ tokens en $L$ pasadas hacia adelante secuenciales de izquierda a derecha, los modelos de difusión discreta generan varios tokens en paralelo en cada evaluación de la red y con contexto bidireccional.

<!--en:26a59434-->
Para definir la difusión sobre un vocabulario finito, :citet:`Hoogeboom.Nielsen.Jaini.ea.2021` y :citet:`Austin.Johnson.Ho.ea.2021` sustituyeron la perturbación gaussiana por una cadena de Markov de estados discretos regida por matrices de transición $\mathbf{Q}_t$. En texto y códigos discretos, el proceso de corrupción más eficaz es el *núcleo absorbente (de enmascaramiento)* (en inglés, absorbing kernel), que sustituye de forma independiente los tokens por un símbolo de máscara $[\textrm{M}]$ hasta borrar la secuencia por completo. Bajo esta cadena absorbente, la cota inferior variacional de la :numref:`sec_diffusion-design-space` se simplifica a un objetivo de entropía cruzada enmascarada y ponderada :cite:`Sahoo.Arriola.Schiff.ea.2024,Shi.Han.Wang.ea.2024`. En esta sección deducimos la cadena de Markov absorbente y su cota variacional, analizamos el error de independencia que aparece al desenmascarar varios tokens en paralelo en una versión cuantizada de dos tokens de la mezcla de tres modos y en imágenes binarias de Fashion-MNIST, y conectamos la difusión enmascarada con los modelos de lenguaje autorregresivos y enmascarados (la :numref:`sec_transformer` y la :numref:`sec_gpt`).

<!--en:a18c4881-->
## Corrupción de tokens

<!--en:6038689a-->
Exigimos a un proceso directo para tokens lo mismo que ofrecía la cadena gaussiana de la :numref:`sec_diffusion-gaussian-paths`: distribuciones marginales y a posteriori en forma cerrada, y un estado final que no conserve información alguna sobre los datos.

<!--en:965725d3-->
### Matrices de transición

<!--en:71b55519-->
Primero, un cambio de notación. Para coincidir con los artículos sobre difusión discreta, $t = 1, \ldots, T$ pasa a ser un entero que cuenta pasos, el papel que desempeñaba $k$ en la cadena gaussiana. La red sigue recibiendo $t/T$, el tiempo en el reloj del capítulo.

<!--en:cd5d66ac-->
Supongamos que un token toma uno de $K$ valores, escrito como un vector fila one-hot $\mathbf{x} \in \{0, 1\}^K$. El ruido en un token consiste en un cambio aleatorio de su valor, dado por *matrices de transición* $\mathbf{Q}_t \in [0, 1]^{K \times K}$ cuyas filas suman uno: $[\mathbf{Q}_t]_{ij}$ es la probabilidad de pasar del valor $i$ al valor $j$ en el paso $t$. Se trata de las matrices estocásticas por filas de Monte Carlo por cadenas de Markov (:numref:`sec_mdl-bayes-mcmc`): una distribución es un vector fila que se multiplica por $\mathbf{Q}_t$ por la derecha. Por tanto,

<!--en:3c1676ba-->
donde $\mathrm{Cat}(\mathbf{x}; \mathbf{p})$ es la distribución categórica con vector de probabilidades $\mathbf{p}$, que en este caso es la fila de $\mathbf{Q}_t$ seleccionada por el valor actual. Para corromper una secuencia de $L$ tokens, aplicamos la cadena en cada posición de forma independiente. Componer dos transiciones equivale a multiplicar sus matrices, de modo que, por inducción sobre $t$, la distribución marginal tras $t$ pasos es

<!--en:94675da4-->
La distribución a posteriori de un paso, dados sus dos extremos, se obtiene a partir de la regla de Bayes y la propiedad de Markov:

<!--en:5ec85c22-->
donde $\odot$ denota el producto elemento a elemento: cada posible predecesor se pondera por su probabilidad dado el inicio y por su probabilidad de conducir al valor observado $\mathbf{x}_t$.

<!--en:a6ee19f1-->
Un token binario que cambia de valor con probabilidad $0.1$ en cada paso ilustra el funcionamiento de la distribución a posteriori. Aquí $\mathbf{Q}_1 = \mathbf{Q}_2 = \left(\begin{smallmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{smallmatrix}\right)$. Partamos del primer valor, $\mathbf{x}_0 = (1, 0)$, y supongamos que tras dos pasos el token muestra el segundo valor, $\mathbf{x}_2 = (0, 1)$. Esto ocurre con probabilidad $0.9 \cdot 0.1 + 0.1 \cdot 0.9 = 0.18$, que corresponde al denominador. Para el estado intermedio, $\mathbf{x}_2 \mathbf{Q}_2^\top = (0.1, 0.9)$ y $\mathbf{x}_0 \bar{\mathbf{Q}}_1 = (0.9, 0.1)$. Su producto elemento a elemento es $(0.09, 0.09)$, y al dividir entre $0.18$ obtenemos $(1/2, 1/2)$. El token cambió una sola vez y, dados ambos extremos, es igual de probable que el cambio haya ocurrido en el primer paso o en el segundo.

<!--en:2d2af037-->
### El núcleo absorbente

<!--en:51bd260e-->
La cota requiere una forma cerrada para $\bar{\mathbf{Q}}_t$ y el muestreador necesita un estado inicial conocido. El *núcleo absorbente* de :citet:`Austin.Johnson.Ho.ea.2021` ofrece ambas cosas. Amplía el vocabulario con un valor adicional, la *máscara* $[\textrm{M}]$, y traslada allí cada token con probabilidad $\beta_t$ en el paso $t$; una vez enmascarado, el token permanece enmascarado:

<!--en:4758fb21-->
donde $\mathbf{1}$ es el vector columna formado solo por unos y $\mathbf{e}_{\textrm{M}}$ es el vector columna one-hot de la máscara, de modo que cada fila de $\mathbf{1} \mathbf{e}_{\textrm{M}}^\top$ concentra toda su masa en la máscara.

<!--en:ce437910-->
Los productos de estas matrices se colapsan. Escribamos $\mathbf{P} = \mathbf{1} \mathbf{e}_{\textrm{M}}^\top$. Como $\mathbf{e}_{\textrm{M}}^\top \mathbf{1} = 1$, se cumple que $\mathbf{P}^2 = \mathbf{P}$ y, por tanto, $(a\mathbf{I} + b\mathbf{P})(c\mathbf{I} + d\mathbf{P}) = ac\, \mathbf{I} + (ad + bc + bd)\, \mathbf{P}$. Cuando $a + b = c + d = 1$, el segundo coeficiente es igual a $1 - ac$, de modo que el coeficiente de $\mathbf{I}$ se multiplica a lo largo de la cadena. Sea $\bar{\alpha}_t = \prod_{s \leq t} (1 - \beta_s)$, el mismo producto que en la cadena gaussiana de la :numref:`sec_diffusion-gaussian-paths`. Allí representaba el peso al cuadrado del punto limpio; aquí tiene un significado más directo: la probabilidad de que un token sobreviva $t$ pasos sin quedar enmascarado. Entonces,

<!--en:1cf6454b-->
La cadena nunca confunde un token con otro; solo borra. Una programación con $\bar{\alpha}_T = 0$ termina en la secuencia completamente enmascarada (:numref:`fig_diffusion-masking`), que no conserva información sobre los datos, del mismo modo que la cadena gaussiana termina en ruido puro. La otra opción habitual, el *núcleo uniforme*, vuelve a muestrear cada token de forma uniforme a partir del vocabulario :cite:`Hoogeboom.Nielsen.Jaini.ea.2021` (ejercicio :exref:`ex_discrete-diffusion-uniform-kernel`).

<!--en:b888af41-->
![Cadena absorbente sobre nueve tokens. En el proceso directo, cada token se sustituye de forma independiente por la máscara (representada como ?) con probabilidad $\beta_t$ por paso y permanece enmascarado; tras $T$ pasos, todos los tokens quedan enmascarados. En el proceso inverso, el modelo predice los tokens enmascarados a partir de la secuencia parcialmente enmascarada, y un token revelado nunca cambia.](../img/mdl-diffusion-masking.svg)

<!--en:69e1ef78-->
A partir de aquí utilizamos el núcleo absorbente. Obtuvo las mejores verosimilitudes en texto en las comparaciones de Austin et al., y su distribución a posteriori es la más sencilla posible. También implica una renuncia: en sentido inverso la cadena solo revela tokens, de modo que el muestreador queda comprometido con cada token que escribe, igual que un modelo de izquierda a derecha. Las cadenas que vuelven a muestrear tokens, como el núcleo uniforme, y los muestreadores que vuelven a enmascarar tokens ya revelados, como ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025`, sí pueden corregir un error temprano (:numref:`sec_diffusion-further-reading`).

<!--en:76511b7f-->
## La cota enmascarada

<!--en:288b968e-->
Para entrenar una cadena inversa necesitamos una función de pérdida, y la cota variacional de la :numref:`sec_diffusion-design-space` proporciona una.

<!--en:ff7849fa-->
### La misma cota, un valor objetivo distinto

<!--en:3118e594-->
El modelo inverso es una cadena de Markov $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ que parte de la secuencia completamente enmascarada. La :numref:`sec_diffusion-design-space` acotó la log-verosimilitud negativa de una cadena de este tipo mediante

<!--en:e85c4b9b-->
Esta expresión es el negativo de la cota inferior de la evidencia de la :numref:`sec_mdl-latent-em-elbo`, con la cadena directa como distribución variacional. Su deducción solo utilizó la propiedad de Markov y la regla de Bayes, por lo que sigue siendo válida para tokens tal cual.

<!--en:a633538f-->
Lo que cambia es el valor objetivo. Con ruido gaussiano, la red predecía el ruido, la velocidad o el punto limpio, cada uno de ellos una función afín de una única media a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ (:numref:`sec_diffusion-denoising`). Para un token one-hot, esa media a posteriori es el vector de probabilidades de los valores que podría tener el token limpio, de modo que predecir esa distribución es la forma discreta del modelo de eliminación de ruido con el que comenzó el capítulo. Siguiendo a :citet:`Austin.Johnson.Ho.ea.2021`, la red produce para cada posición $i$ una distribución $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ sobre los valores limpios dada toda la secuencia corrupta, y la transición inversa promedia la distribución a posteriori verdadera respecto a esta predicción:

<!--en:fd2a5c6e-->
posición por posición, tomando como predicción en cada posición no enmascarada el token observado. Para un solo token, una predicción perfecta convierte esta expresión en la transición inversa verdadera (ejercicio :exref:`ex_discrete-diffusion-two-forms`a). Para una secuencia, sin embargo, presenta una limitación: las posiciones que se revelan en el mismo paso se muestrean de forma independiente entre sí, mientras que la transición inversa verdadera las muestrea conjuntamente. Gran parte de esta sección analiza el costo de esta limitación.

<!--en:3042d67f-->
### La distribución a posteriori de la cadena absorbente

<!--en:44d7502f-->
**Proposición (distribución a posteriori de la cadena absorbente).** *Bajo el núcleo absorbente con $\beta_1 > 0$, de modo que $\bar{\alpha}_t < 1$ para todo $t \geq 1$, consideremos una posición con valor limpio $\mathbf{x}_0 \neq [\textrm{M}]$. Si $\mathbf{x}_t = \mathbf{x}_0$, entonces $\mathbf{x}_{t-1} = \mathbf{x}_0$ con probabilidad uno. Si $\mathbf{x}_t = [\textrm{M}]$, entonces*

<!--en:1acf3433-->
*y ningún otro valor tiene probabilidad positiva.*

<!--en:990f78fb-->
**Demostración.** Evaluamos la :eqref:`eq_diffusion-discrete-posterior` con la :eqref:`eq_diffusion-absorbing-kernel` y la :eqref:`eq_diffusion-discrete-qbar`. El vector $\mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}$ asigna masa $\bar{\alpha}_{t-1}$ a $\mathbf{x}_0$ y $1 - \bar{\alpha}_{t-1}$ a la máscara, de modo que solo son posibles estos dos predecesores. Si $\mathbf{x}_t = \mathbf{x}_0$, el vector $\mathbf{x}_t \mathbf{Q}_t^\top$ tiene el elemento $1 - \beta_t$ en $\mathbf{x}_0$ y el elemento $0$ en la máscara, porque una máscara nunca vuelve a convertirse en un token, y la distribución a posteriori es una masa puntual. Si $\mathbf{x}_t = [\textrm{M}]$, los elementos son $\beta_t$ en $\mathbf{x}_0$ y $1$ en la máscara, por lo que la distribución a posteriori sin normalizar asigna $\bar{\alpha}_{t-1}\beta_t$ a $\mathbf{x}_0$ y $1 - \bar{\alpha}_{t-1}$ a la máscara. Su suma, $1 - \bar{\alpha}_{t-1}(1 - \beta_t) = 1 - \bar{\alpha}_t$, es el denominador $q(\mathbf{x}_t = [\textrm{M}] \mid \mathbf{x}_0)$, y $\bar{\alpha}_{t-1}\beta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$. $\blacksquare$

<!--en:c12e5b76-->
Un paso atrás, un token enmascarado o bien permanece enmascarado o bien vuelve a su valor limpio. El modelo inverso de la :eqref:`eq_diffusion-x0-parameterization` copia, por tanto, las posiciones no enmascaradas de $\mathbf{x}_t$ y sustituye cada posición enmascarada, de forma independiente, por una muestra extraída de $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ con dicha probabilidad de recuperación.

<!--en:8d1277d7-->
### Una entropía cruzada ponderada

<!--en:48424cae-->
El modelo inverso copia lo que es visible y solo rellena las máscaras, por lo que únicamente las posiciones enmascaradas aportan costo en la cota. El siguiente resultado, obtenido en esta forma por :citet:`Sahoo.Arriola.Schiff.ea.2024` y :citet:`Shi.Han.Wang.ea.2024`, es el resultado central de la sección: ese costo es una entropía cruzada.

<!--en:bf6e837c-->
**Proposición (cota de la difusión enmascarada).** *Para el núcleo absorbente con $\bar{\alpha}_0 = 1$, $\bar{\alpha}_t < 1$ para $t \geq 1$ y $\bar{\alpha}_T = 0$, y el modelo inverso recién descrito,*

<!--en:5fb06c66-->
**Demostración.** El término de la distribución a priori se anula: $\bar{\alpha}_T = 0$ hace que $q(\mathbf{x}_T \mid \mathbf{x}_0)$ sea la masa puntual sobre la secuencia completamente enmascarada, que coincide con $p(\mathbf{x}_T)$. Tanto $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ como $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ factorizan sobre las posiciones, de modo que cada divergencia es una suma de divergencias por posición. En una posición no enmascarada, ambas distribuciones son la misma masa puntual y la divergencia es cero. En una posición enmascarada, escribamos $w_t = (\bar{\alpha}_{t-1} - \bar{\alpha}_t) / (1 - \bar{\alpha}_t)$. La distribución a posteriori verdadera asigna $1 - w_t$ a la máscara y $w_t$ a $\mathbf{x}_0^i$; el modelo asigna $1 - w_t$ a la máscara y $w_t\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ a los tokens; por tanto,

<!--en:f437fce7-->
Esto cubre los pasos $t = 2, \ldots, T$. El término de reconstrucción es $\mathbb{E}[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)]$. Como $w_1 = (1 - \bar{\alpha}_1)/(1 - \bar{\alpha}_1) = 1$, el modelo sustituye cada posición enmascarada en el paso $1$ por una muestra extraída de $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_1)$ y copia el resto; así, este término iguala la suma de $-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_1)$ sobre las posiciones enmascaradas, que corresponde al término $t = 1$ de la suma. $\blacksquare$

<!--en:e834479c-->
Esta es la pérdida de un modelo de lenguaje enmascarado con dos cambios: la tasa de enmascaramiento recorre todos los niveles, desde nada hasta todo, en lugar de permanecer fija en un único valor, y cada nivel lleva su propio peso. Dividida entre $\log 2$ y el número de tokens, la cota es una longitud del código en bits por token (:numref:`sec_mdl-coding-compression`), unidad en la que la leeremos al aplicarla a imágenes.

<!--en:94dcb8ab-->
Bajo la *programación lineal* $\bar{\alpha}_t = 1 - t/T$, en el paso $t$ queda enmascarada una fracción $t/T$ de los tokens y $w_t = (1/T)/(t/T) = 1/t$. Un error en una secuencia muy enmascarada pesa menos que el mismo error en una poco enmascarada. Como el número de posiciones enmascaradas crece de forma proporcional a $t$, cada paso tiene el mismo recuento ponderado esperado de posiciones enmascaradas, $L/T$ para $L$ tokens; los pasos solo difieren en lo difícil que resulta predecir sus tokens enmascarados.

<!--en:1c449fd9-->
La suma es también una suma de Riemann. Escribamos $\ell(\mathbf{x}_0, \mathbf{x})$ para la entropía cruzada en las posiciones enmascaradas de $\mathbf{x}$, que es la suma interior de la :eqref:`eq_diffusion-masked-loss`, y hagamos $T \to \infty$ con $\bar{\alpha}_t = \bar{\alpha}(t/T)$ para una función decreciente en el reloj del capítulo, con los datos en el instante $0$ y la secuencia completamente enmascarada en el instante $1$. Como $t$ ahora cuenta pasos, escribimos $\tau = t/T$ para el tiempo. Entonces $w_t \approx -\bar{\alpha}'(\tau)/(T(1 - \bar{\alpha}(\tau)))$. Su factor $1/T$ es la anchura $d\tau$ de un paso, de modo que la cota tiende a

<!--en:9dfab90c-->
Sustituimos ahora la probabilidad de enmascaramiento $u = 1 - \bar{\alpha}(\tau)$ (en esta sección $u$ es una probabilidad, no una velocidad). Como $du = -\bar{\alpha}'(\tau)\, d\tau$, la integral se convierte en

<!--en:13dd5814-->
donde $\mathbb{E}_u$ enmascara cada token de forma independiente con probabilidad $u$. Para una red que recibe la probabilidad de enmascaramiento en lugar del tiempo, el límite no depende de la programación; es el equivalente discreto de la invariancia respecto a la programación de la cota gaussiana (:numref:`sec_diffusion-design-space`) :cite:`Kingma.Salimans.Poole.ea.2021`.

<!--en:60bfca58-->
De hecho, la mejor red no necesita ninguno de los dos. Qué posiciones quedan enmascaradas se decide mediante lanzamientos de moneda que no dependen de los tokens. Una vez que la entrada muestra qué posiciones están enmascaradas y qué contienen las demás, el tiempo no añade información alguna sobre los tokens ocultos. La mejor predicción en una posición enmascarada, la distribución condicional de su token dados los visibles, no depende en absoluto del tiempo :cite:`Ou.Nie.Xue.ea.2025` (ejercicio :exref:`ex_discrete-diffusion-time-agnostic`).

<!--en:e87b8afb-->
Quienes lean artículos recientes encontrarán este límite en otra forma: una *cadena de Markov en tiempo continuo* que enmascara cada token superviviente a la tasa $-\bar{\alpha}'(\tau)/\bar{\alpha}(\tau)$ :cite:`Campbell.Benton.DeBortoli.ea.2022` y se invierte mediante cocientes de probabilidades entre secuencias que difieren en un solo token :cite:`Lou.Meng.Ermon.2024`. Para el núcleo absorbente, dicho cociente es una función conocida del tiempo multiplicada por la distribución condicional limpia que predice la red :cite:`Ou.Nie.Xue.ea.2025`, por lo que ambos enfoques entrenan el mismo objeto.

<!--en:8f35283e-->
La función `masked_loss` estima la cota con un solo paso $t$ por secuencia, dadas la programación `alpha_bar` (los valores $\bar{\alpha}_0, \ldots, \bar{\alpha}_T$) y el índice `mask_id` de la máscara; el factor $T$ hace que un paso extraído uniformemente sea un estimador insesgado de la suma sobre todos los pasos. La suma recorre todos los ejes a partir del segundo, de modo que tanto los pares de tokens como las imágenes comparten la misma función. Las redes siguen recibiendo $t/T$ para mantener las interfaces del capítulo; el ejercicio :exref:`ex_discrete-diffusion-time-agnostic` mide lo poco que lo aprovecha el modelo entrenado para pares.

<!--en:abad2af4-->
## Muestreo por desenmascaramiento

<!--en:4906586e-->
Una red entrenada proporciona una distribución en cada posición enmascarada.
La generación debe decidir qué posiciones rellenar y cuándo hacerlo.

<!--en:abd82a27-->
### Revelado en paralelo y error de independencia

<!--en:b91d9d37-->
La generación parte de la secuencia completamente enmascarada. En el paso $t$, una pasada hacia adelante produce $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ en cada posición enmascarada; en cada una de ellas se extrae un token candidato y se acepta con probabilidad $w_t$. Al igual que con los muestreadores gaussianos de la :numref:`sec_diffusion-samplers`, preferimos no gastar $T$ evaluaciones de la red, por lo que elegimos niveles $T = t_0 > t_1 > \cdots > t_S = 0$ y saltamos entre ellos. Saltar niveles compone núcleos y, por el colapso mostrado antes, un producto de núcleos absorbentes vuelve a ser absorbente. Por tanto, la cadena más gruesa tiene las marginales de la :eqref:`eq_diffusion-discrete-qbar` en sus niveles y la proposición se aplica sin cambios: la función `unmask` salta de $t_k$ a $t_{k+1}$ revelando cada token enmascarado con probabilidad $(\bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}) / (1 - \bar{\alpha}_{t_k})$.

<!--en:0a499ed3-->
Las decisiones de revelado no dependen de la red, por lo que podemos saber de antemano cuándo aparece cada token. Las probabilidades de permanecer enmascarado, $(1 - \bar{\alpha}_{t_{k+1}})/(1 - \bar{\alpha}_{t_k})$, se multiplican a lo largo de los saltos y forman un producto telescópico: un token sigue enmascarado en el nivel $t_k$ con probabilidad $1 - \bar{\alpha}_{t_k}$, igual que en la cadena directa. Por consiguiente, se revela en el salto $k$, para $k = 0, \ldots, S - 1$, con probabilidad $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$, de manera independiente del resto de las posiciones.

<!--en:3b3d2d0f-->
La predicción de la red es un producto sobre las posiciones. Por tanto, los tokens revelados en el mismo salto se extraen de forma independiente entre sí, cada uno de su propia distribución predicha, mientras que los tokens revelados en saltos distintos se extraen uno tras otro, cada uno condicionado a los ya revelados. ¿Cuál es el costo de esta independencia? Empecemos por el caso más pequeño en el que puede tener algún costo: dos tokens.

<!--en:4ce8897c-->
El ejemplo a lo largo del capítulo los proporciona. Se trata de la mezcla de tres gaussianas en el plano con medias $(-2.5, -1.5)$, $(2.5, -1.5)$ y $(0, 2.5)$, pesos $0.5$, $0.3$ y $0.2$, y desviación estándar $0.5$ (:numref:`sec_diffusion-denoising`). Al cuantizar el plano en una cuadrícula de $32 \times 32$ sobre $[-5, 5]^2$, cada muestra se convierte en un par de tokens: los índices de su celda en los dos ejes. La tabla $p$ de los pares tiene tres manchas, una por modo. Sus marginales $p^1$ y $p^2$ presentan tres picos a lo largo del primer eje, pero solo dos a lo largo del segundo, ya que dos modos comparten la misma altura. El producto de las marginales, $p^1 \otimes p^2$, extrae los dos tokens de forma independiente y coloca una mancha en cada cruce de un pico de una marginal con un pico de la otra: seis manchas, tres de ellas donde no hay datos.

<!--en:9229e90e-->
Consideremos ahora una red *exacta*, cuya predicción en cada posición enmascarada es la distribución condicional verdadera de ese token dados los tokens no enmascarados. Con $S$ saltos iguales bajo la programación lineal, $\Delta_k = 1/S$ en cada salto, de modo que ambos tokens se revelan en el mismo salto con probabilidad $S \cdot (1/S)^2 = 1/S$; en ese caso, el par proviene de $p^1 \otimes p^2$. En caso contrario, un token se extrae de su marginal y el otro más adelante de su condicional, por lo que el par proviene de $p$. El muestreador extrae muestras de la mezcla

<!--en:98d9a40f-->
En variación total (la mitad de la suma de las diferencias absolutas entre dos tablas de probabilidad), esta mezcla se encuentra a una distancia $\mathrm{TV}(p^1 \otimes p^2, p)/S$ de $p$. El error disminuye de forma inversamente proporcional al número de pasos y crece con la dependencia entre los tokens.

<!--en:aa78435a-->
Podemos predecir el error de un paso antes de calcular nada. Las tres manchas fantasma del producto reciben $0.5 \cdot 0.2 + 0.3 \cdot 0.2 + 0.2 \cdot 0.8 = 0.32$ de la masa y, si no se solapara ninguna mancha, esa sería la variación total. Las probabilidades de las celdas se factorizan en integrales gaussianas unidimensionales, de modo que la celda siguiente calcula $p$ de forma exacta, junto con su entropía, la información mutua de los dos tokens y el error del muestreador de una red exacta para cuatro números de pasos.

<!--en:62cb2dd9-->
El muestreador de un paso coloca erróneamente $0.314$ de la masa, algo menos que el $0.32$ predicho porque las manchas vecinas se solapan ligeramente, y treinta y dos pasos reducen el error a $0.010$.

<!--en:bee37495-->
### Revelado ordenado por confianza

<!--en:9db219f4-->
Muchos muestreadores prácticos no revelan al azar. MaskGIT :cite:`Chang.Zhang.Jiang.ea.2022` y el modelo de lenguaje por difusión LLaDA :cite:`Nie.Zhu.You.ea.2025` extraen un candidato en cada posición enmascarada, conservan los candidatos más probables según sus propias distribuciones predichas y vuelven a enmascarar los demás. Este *reenmascaramiento por confianza* (en inglés, confidence remasking) elige qué tokens revelar a partir de los valores extraídos. ¿Es eso mejor que un orden aleatorio? La tabla de dos tokens responde sin necesidad de entrenamiento. Para dos tokens, el reenmascaramiento por confianza extrae ambos de sus marginales, $A \sim p^1$ y $B \sim p^2$, conserva la realización más probable bajo su propia marginal y vuelve a extraer el otro de su condicional dado el token conservado. Su tabla de salida es

<!--en:2dd998ac-->
donde el primer término conserva la realización $a$ del primer token y el segundo conserva la realización $b$ del segundo. La celda compara esta tabla con las de un paso, dos saltos aleatorios y un orden fijo (el primer token de su marginal y el segundo de su condicional).

<!--en:1d3c8edf-->
Con condicionales exactas, un orden fijado antes de extraer los tokens (de izquierda a derecha o aleatorio) resulta exacto cuando revela un token por paso, como muestra el orden fijo. Dos saltos aleatorios revelan ambos tokens juntos la mitad de las veces y reducen a la mitad el error de un paso. Sorprendentemente, el reenmascaramiento por confianza, que también revela un token por paso pero elige su orden a partir de los valores extraídos, queda más lejos de $p$ que dos saltos aleatorios: $0.179$ frente a $0.157$. La fórmula explica por qué. Una realización procedente de un modo pequeño tiene una probabilidad marginal pequeña, por lo que tiende a perder la comparación y es la que se vuelve a extraer, a partir de una condicional dado el ganador que rara vez regresa al modo pequeño. El muestreador busca los modos: el modo más pequeño cae de $0.2$ a aproximadamente $0.07$, y la entropía baja de $4.84$ a $4.41$ nats. En texto, una menor entropía suele percibirse como mayor fluidez y, con una red imperfecta, puede ayudar revelar primero las posiciones fáciles. Sin embargo, la cota no describe este muestreador ni puede detectar su sesgo: puntúa las predicciones bajo máscaras aleatorias, es decir, describe el muestreador de orden aleatorio.

<!--en:87124d53-->
## Modelos de eliminación de ruido entrenados

<!--en:dca92cf6-->
Hasta ahora todos los números provenían de una tabla exacta. Ahora entrenamos redes,
primero con el par, donde se puede atribuir cada error, y después con imágenes.

<!--en:cefbc8a2-->
### La mezcla cuantizada

<!--en:68f906cf-->
La red para el par recibe la codificación one-hot de ambos tokens, con
la máscara como trigésimo tercer valor en el índice $K$, junto con el tiempo
$t/T$, y devuelve los logits sobre los $32$ valores limpios en cada posición. La
programación es lineal con $T = 32$ pasos.

<!--en:7c0e1ab8-->
La entrenamos con `d2l.train_regression`
(:numref:`sec_diffusion-denoising`) sobre muestras nuevas de la mezcla,
con 512 pares por lote, cada uno con un paso elegido de forma uniforme, y con una tasa de aprendizaje
que decae siguiendo un coseno durante 6000 actualizaciones.

<!--en:bd4e1baf-->
Con dos posiciones, la esperanza en la cota se puede calcular de forma exacta.
En cada paso existen tres patrones de máscara con al menos una máscara. Un
patrón con $m$ máscaras tiene probabilidad $u^m (1 - u)^{2 - m}$, donde
$u = 1 - \bar{\alpha}_t$, y los 1024 pares se ponderan según la tabla.
Este promedio no puede bajar de la entropía de la tabla, que es la menor
log-verosimilitud negativa promedio que cualquier modelo puede alcanzar
(:numref:`sec_mdl-information_theory`). ¿Cuánto puede acercarse una red?

<!--en:06450b94-->
Calculémoslo para una red exacta, escribiendo $X^1$ y $X^2$ para los
dos tokens de un par extraído de la tabla. La cota evalúa cada token en
el paso en el que la cadena inversa lo revela: el peso $w_t$ multiplicado por la
probabilidad $1 - \bar{\alpha}_t$ de que el token esté enmascarado en el paso $t$ es
$\bar{\alpha}_{t-1} - \bar{\alpha}_t$, es decir, la probabilidad de que la cadena
inversa lo revele en el paso $t$. Cuando los tokens se revelan en pasos
distintos, el primero se predice a partir de su marginal y
el segundo a partir de su condicional dado el primero; juntos cuestan
$H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$, nada más. Dos tokens
revelados en el mismo paso se predicen de forma independiente a partir de sus
marginales y cuestan
$H(X^1) + H(X^2)$ en lugar de $H(X^1, X^2)$, un exceso igual a la información
mutua $I(X^1; X^2)$ (:numref:`sec_mdl-mutual-information`). Con
la programación lineal, cada token se revela en un paso dado con
probabilidad $1/T$, de modo que ambos se revelan en el mismo paso con probabilidad
$T \cdot (1/T)^2 = 1/T$, y una red exacta alcanza

<!--en:7304284a-->
(el ejercicio :exref:`ex_discrete-diffusion-revealed-together` convierte este
argumento en una demostración para cualquier programación). Ninguna red que prediga las
posiciones de forma independiente puede bajar de este límite inferior,
$4.840 + 0.479/32 \approx 4.855$ nats. Cuando $T \to \infty$, ningún par de tokens
se revela en el mismo paso y el límite inferior desciende hasta la entropía.

<!--en:e0b5d0a8-->
La cota se sitúa menos de dos centésimas de nat por encima de la entropía: el
modelo ha aprendido la marginal de cada token y su condicional dado el
otro. Casi toda la brecha corresponde al límite inferior; el exceso propio de la red sobre
ese límite es del orden de una milésima de nat. Este límite inferior no se debe solo a la
holgura de la cota: el muestreador de treinta y dos pasos de una red exacta
modela $(1 - 1/32)\, p + (1/32)\, p^1 \otimes p^2$ en lugar de $p$. La
cota y el muestreador coinciden en lo que se pierde.

<!--en:9c2e5bc8-->
¿Pierde lo mismo el muestreador entrenado? Con dos tokens, su tabla de salida
se puede sumar en lugar de muestrear. Cada token se revela en el salto $k$ con
probabilidad $\Delta_k$ (`pi` en el código), de forma independiente del otro.
Los tokens revelados juntos se extraen de las dos marginales de la red en
ese nivel, y un token revelado más tarde se extrae de su
condicional dado el primero. La función `conditionals` lee estas predicciones de un
modelo de pares, y `sampler_table` suma sobre los saltos; al recibir las
marginales y condicionales verdaderas, debe reproducir los errores de la red exacta
impresos anteriormente.

<!--en:5e326cb0-->
Dada una función `cond` con la firma de `conditionals`, `sampler_table`
suma sobre todas las combinaciones de saltos para formar la distribución de salida exacta del
muestreador de desenmascaramiento de $S$ pasos, que comparamos con la distribución conjunta verdadera `table` tanto
para `pair_model` como para `exact` en $S \in \{32, 8, 2, 1\}$:

<!--en:387b6941-->
La columna exacta reproduce $0.314/S$, y el muestreador entrenado la sigue
para cada número de pasos. El error propio de la red, es decir, la distancia entre la
tabla entrenada y la exacta, es de aproximadamente $0.01$ para todo $S$. Este error
duplica la distancia con treinta y dos pasos ($0.020$ frente a $0.010$) y
apenas importa con uno o dos. Más pasos no pueden eliminarlo; solo una red mejor
puede hacerlo.

<!--en:96a67ca5-->
Los paneles siguientes muestran 2000 pares de datos y 2000 pares de cada muestreador,
generados con `unmask` y situados al azar dentro de su celda. El muestreador de un paso
llena las tres manchas fantasma donde la columna de un modo
se cruza con la fila de otro.

<!--en:5eee50d2-->
### Imágenes como tokens binarios

<!--en:a21e47ef-->
Dos tokens muestran el mecanismo; una imagen lo muestra a escala. La difusión
enmascarada para imágenes opera sobre los códigos discretos de un tokenizador aprendido
:cite:`Chang.Zhang.Jiang.ea.2022`. Aquí los píxeles binarios sustituyen a esos códigos
porque no requieren ningún tokenizador. Al aplicar un umbral a Fashion-MNIST en la mitad
de la intensidad, cada píxel se convierte en un token con dos valores, y un píxel enmascarado
tiene un tercer valor. Una imagen es entonces una secuencia de 784 tokens sobre una cuadrícula, por lo que la
red puede ser la U-Net del capítulo (:numref:`sec_diffusion-images`):
recibe la codificación one-hot como tres canales de entrada y devuelve los logits
del píxel limpio como dos canales de salida.
La pérdida y el muestreador son los mismos que para el par, con una programación lineal de
$T = 100$ pasos y la máscara en el índice 2.

<!--en:f8b0eec9-->
El entrenamiento consta de 6000 actualizaciones en lotes de 128 imágenes, con una tasa
de aprendizaje constante y una media móvil de los pesos con una vida media de
1000 actualizaciones.

<!--en:35b02d21-->
Estimamos la cota sobre 1000 imágenes reservadas, con una máscara aleatoria por
imagen y nivel, y la comparamos con la entropía cruzada de un modelo que
trata los píxeles como independientes mediante la frecuencia del blanco en cada
posición del conjunto de entrenamiento.

<!--en:72143753-->
La cota es de unos 0.17 bits por píxel, frente a unos 0.70 para los
píxeles independientes: interpretada como longitud del código, supone unos 135 bits por prenda
reservada en lugar de unos 550. Es cierto que los píxeles independientes son una referencia débil,
ya que casi cualquier modelo que tenga en cuenta los vecinos de un píxel los supera
por un amplio margen. Lo que sí establece el experimento es el tamaño de la
brecha: un modelo de la dependencia entre píxeles ahorra al menos tres
cuartas partes de la longitud del código de los píxeles independientes, y la red ha
aprendido lo suficiente de esa dependencia para lograrlo. El rival justo sería un
modelo del mismo tamaño que revele los píxeles de uno en uno en orden de
barrido. No entrenamos ninguno aquí;
la :numref:`subsec_diffusion-autoregression` presenta cómo se comparan la difusión enmascarada
y los modelos de izquierda a derecha en texto.

<!--en:26ba011e-->
El muestreador genera 1000 imágenes en cien pasos; la cuadrícula muestra las
primeras 48.

<!--en:adc0cdf4-->
La mayoría de las muestras son prendas binarias reconocibles, más toscas que las
muestras en escala de grises de las secciones anteriores; aproximadamente una de cada cinco es un
fragmento o está casi vacía. Seis mil actualizaciones dejan la U-Net
poco entrenada, lo cual es aceptable aquí: el experimento trata sobre la cota
y el número de pasos, no sobre obtener la mejor prenda. Cada uno de los cien
saltos revela unos ocho píxeles, extraídos de predicciones que ven todos los
píxeles revelados en saltos anteriores. La cuadrícula siguiente utiliza cuatro saltos de unos
200 píxeles cada uno.

<!--en:dd641660-->
Ninguna prenda sobrevive. El primer salto extrae sus píxeles de forma independiente a partir de
las predicciones para una imagen completamente enmascarada, que solo saben dónde suelen estar las
prendas, y cada salto posterior se condiciona a este ruido. Lo que queda es el
contorno de una prenda, más a menudo el de una prenda promedio que el de alguna en particular,
relleno de textura.

<!--en:423a8961-->
Para medir lo que pierden cuatro pasos, contamos las *motas* (en inglés, speckles), es decir, los píxeles que difieren
de sus cuatro vecinos, en 1000 imágenes de cada tipo, e imprimimos
cada fracción con su error estándar sobre las 1000 imágenes. Un tercer
lote realiza 784 saltos, un píxel por salto en promedio, para mostrar lo que
cien pasos todavía pierden. Los cien niveles de la cadena no admiten tantos
saltos: `unmask` redondea sus niveles a los de la cadena, y un salto entre
dos niveles iguales no revela nada. Por tanto, estos saltos utilizan su propia
programación lineal de 784 niveles. La mayoría de sus tiempos $k/784$ caen
entre los cien tiempos en los que se entrenó la red (los últimos siete quedan
por debajo del menor), y el número de píxeles enmascarados le indica el tiempo en
cualquier caso.

<!--en:630b8e2c-->
Los datos presentan unas cuatro motas por cada mil píxeles interiores, y las
muestras de cuatro pasos aproximadamente nueve veces más: la contrapartida en imágenes de las
manchas fantasma del par de un paso. Las muestras de cien pasos tienen alrededor del
doble del recuento de los datos, y allí se mezclan dos causas: todavía aparecen unos ocho píxeles
por salto y la red es imperfecta tras 6000 actualizaciones.
La fila de 784 pasos separa ambas causas. Aumentar los saltos reduce el error de independencia
y deja el error propio de la red donde estaba, igual que en el par, y
un píxel por salto elimina entre dos tercios y tres cuartos del
exceso de cien pasos. ¿Podría la extracción aleatoria de las imágenes producir por sí sola esa
caída? Ambas filas provienen de la misma red, de modo que las 1000 imágenes de cada una
son la única fuente de azar en la comparación. Cada recuento es una media sobre
imágenes independientes, con un error estándar de 0.00016 a 0.0002, y la
diferencia entre dos medias así tiene un error estándar de unos 0.00026; la caída es unas
diez veces mayor. Por consiguiente, la mayor parte de lo que pierden cien pasos es el
error de independencia, no la red. El resto, que deja las muestras de 784 pasos
con unas 1.3 veces las motas de los datos, aún unos cuatro
errores estándar de una diferencia por encima de los datos, es el error propio de la red
más el poco error de independencia que queda en las raras ocasiones en que un píxel comparte
su salto con un vecino; el ejercicio
:exref:`ex_discrete-diffusion-pairs-revealed`e separa ambos efectos.

<!--en:e449282d-->
## Vecinos y retrospectiva

<!--en:ebfe418b-->
En esta sección analizamos la difusión enmascarada por sí misma. Sus vecinos
en el libro son los modelos de lenguaje de la :numref:`sec_gpt` y de la
:numref:`sec_transformer`, y sus antecesores son las secciones anteriores de
este capítulo.

<!--en:3e62b17a-->
### Difusión y autorregresión

<!--en:c39c2aeb-->
Quien haya entrenado el modelo de lenguaje de la :numref:`sec_gpt` querrá
saber cómo se relaciona con este. Las tablas de dos tokens dan la respuesta en
cuanto ordenamos los muestreadores según el número de tokens que revelan por
paso.

<!--en:ab02578d-->
Si revelamos un token por paso en un orden fijo, de izquierda a derecha, el
muestreador adopta la forma del modelo de lenguaje de la :numref:`sec_gpt`.
Sus distribuciones condicionales son las predicciones de la red para entradas
con un prefijo sin enmascarar y el resto enmascarado. En el caso del par, esto
corresponde a la fila de orden fijo en la tabla de cuatro órdenes, a una
distancia de $0.000$ de $p$: con condicionales exactas, una cadena que revela
un token por paso es exacta y su pérdida coincide con la entropía.

<!--en:2e15e121-->
Si revelamos un token por paso en un orden aleatorio uniforme, el muestreador
es un *modelo autorregresivo independiente del orden* (en inglés,
order-agnostic autoregressive model) :cite:`Uria.Murray.Larochelle.2014`, cuya
pérdida promedia las log-verosimilitudes negativas de todos los órdenes.
:citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` demostraron que esta pérdida
coincide con la cota en tiempo continuo de la
:numref:`subsec_diffusion-masked-ce` para una red que ignora el tiempo (el
ejercicio :exref:`ex_discrete-diffusion-order-agnostic` la deduce mediante una
integral beta), y :citet:`Ou.Nie.Xue.ea.2025` mostraron que ignorar el tiempo
no supone ninguna pérdida, ya que la mejor predicción para un token
enmascarado depende solo de los tokens ya revelados. Así, un modelo de
difusión enmascarada se entrena como un modelo de lenguaje sobre todos los
órdenes a la vez. Para una red exacta, cada orden produce la misma
verosimilitud conjunta, la entropía de los datos, de modo que su cota en
tiempo continuo es ajustada. Este es el límite inferior del par visto desde
los órdenes: cuando $T \to \infty$, nunca se revelan dos tokens a la vez y el
exceso $I/T$ desaparece.

<!--en:302980fc-->
Si revelamos varios tokens por paso, el muestreador incurre en el error de
independencia: en el par, $S$ saltos extraen $1/S$ de la masa del producto de
las marginales, y una cota de $T$ pasos aumenta en $I/T$. A cambio, $S$
evaluaciones de la red generan $L$ tokens, frente a las $L$ evaluaciones que
necesita un modelo de izquierda a derecha.

<!--en:6510aee3-->
Sin embargo, ambos tipos de evaluación no tienen el mismo tamaño. Un modelo de
izquierda a derecha que almacena en caché sus claves y valores
(:numref:`sec_kv-cache`) procesa un token nuevo por paso. El modelo de
eliminación de ruido no tiene máscara causal, por lo que cada token revelado
modifica las activaciones en todas las posiciones; no se puede almacenar nada
en caché y cada evaluación supone una pasada completa por las $L$ posiciones.
Medidos en pasadas de token, los costos son de aproximadamente $L$ frente a
$S L$. La decodificación en paralelo ahorra así pasos secuenciales y, con
ellos, latencia, aunque el total de operaciones aritméticas suele ser mayor.
Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` recupera parte de ese costo al
reutilizar cachés aproximadas entre pasos, y la difusión por bloques
:cite:`Arriola.Gokaslan.Chiu.ea.2025` lo hace al decodificar bloque a bloque
con una caché exacta sobre los bloques ya terminados.

<!--en:5ca15a75-->
En el extremo opuesto se sitúa BERT :cite:`Devlin.Chang.Lee.ea.2018`, que
oculta un 15 % de los tokens de un texto y los predice desde ambos lados; el
modelo de lenguaje enmascarado de la :numref:`sec_transformer` hace lo mismo y
enmascara cada byte con una probabilidad del 15 %. Si se restringe a este
único nivel de enmascaramiento, la pérdida de la
:eqref:`eq_diffusion-masked-loss` se convierte en su función objetivo sobre
tokens enmascarados —la suma de las log-verosimilitudes negativas de los
tokens ocultos—, salvo por la sustitución que hace BERT de algunas máscaras
por tokens aleatorios o sin cambios. Un modelo de lenguaje enmascarado es, por
tanto, un modelo de difusión discreta de un solo paso
:cite:`Austin.Johnson.Ho.ea.2021`, aunque entrenado con un único nivel de
enmascaramiento: un muestreador que partiera de la secuencia completamente
enmascarada le presentaría entradas muy alejadas de todo aquello con lo que se
entrenó.

<!--en:969f7786-->
Entre estos extremos se sitúan los modelos de lenguaje por difusión actuales,
cuyo modelo de eliminación de ruido es un Transformer sin máscara causal, con
un elemento adicional en el vocabulario para $[\textrm{M}]$ y sin entrada de
tiempo :cite:`Nie.Zhu.You.ea.2025`. ¿Qué aportan? No una mayor verosimilitud
cuando abundan los datos: si los datos son siempre nuevos, la difusión
enmascarada necesita un factor constante más de cómputo que un modelo
autorregresivo para alcanzar la misma pérdida :cite:`Nie.Zhu.Du.ea.2025`.
Cuando los datos escasean y se repiten muchas veces, puede resultar superior
:cite:`Prabhudesai.Wu.Zadeh.ea.2025`, algo que los autores atribuyen a que las
máscaras aleatorias actúan como aumento de datos. El atractivo de estos
modelos reside en la decodificación en paralelo, que escribe muchos tokens por
evaluación de la red y requiere menos pasos secuenciales, y en el rellenado de
huecos (en inglés, infilling), que condiciona la generación al texto a
ambos lados de un espacio vacío.

<!--en:f855e60b-->
### Modelos de difusión en retrospectiva

<!--en:e235f60e-->
Salvo las lecturas adicionales, el capítulo termina aquí, y con él la parte de
Temas avanzados, así que echemos una última mirada atrás. Una sola idea ha
vertebrado todas las secciones: una red que predice el punto limpio a partir
de uno ruidoso, en cada nivel de ruido, es un generador, y un muestreador
convierte sus predicciones en datos al integrarlas. En el caso de los tokens,
el punto ruidoso pasó a ser una secuencia parcialmente borrada, la predicción
una distribución sobre los valores borrados y la integración una serie de
revelaciones; la cota se trasladó sin cambios.

<!--en:63601d02-->
Cada parte de esa respuesta tiene una contrapartida, y en la práctica hay que
enfrentarse a todas ellas. La densidad llega en forma de cota, y la
ponderación que logra la mejor cota no es la que produce las mejores muestras
(:numref:`sec_diffusion-design-space`). Una regresión sustituye al juego
adversarial del :numref:`chap_gans`, pero el muestreo invoca a la red muchas
veces: mil en la cadena DDPM original, unas decenas con un buen solucionador
(:numref:`sec_diffusion-samplers`) y apenas un puñado solo tras una segunda
ejecución de entrenamiento que destila un modelo estudiante
(:numref:`sec_diffusion-few-step`). Un espacio latente hace asequibles las
imágenes grandes, pero añade un segundo modelo, el autocodificador, que se
entrena primero y luego se congela (:numref:`sec_diffusion-latent`). Y en el
caso del texto, revelar muchos tokens por evaluación introduce el error de
independencia, y el muestreador no puede deshacer lo que ya escribió.

<!--en:9f6a4a6e-->
Varias cuestiones siguen abiertas. Los modelos estudiante de pocos pasos
entrenados a lo largo de las trayectorias de su maestro todavía quedan por
detrás de este. Los estudiantes que igualan o superan a sus maestros añaden un
crítico al emparejamiento de distribuciones y renuncian a la aplicación
directa del ruido a la muestra (:numref:`sec_diffusion-few-step`). No se
conoce una única ponderación que proporcione a la vez la mejor verosimilitud y
las mejores muestras. Si la brecha de cómputo entre la difusión enmascarada y
la autorregresión en texto persiste a las mayores escalas es algo que están
decidiendo experimentos mucho mayores que cualquiera de los de este libro; la
parte de Modelos de lenguaje retoma los modelos de lenguaje por difusión entre
las arquitecturas que examina (:numref:`sec_lm_architectures_fr`).

<!--en:30ac03ff-->
## Resumen

<!--en:149affee-->
La difusión discreta corrompe tokens categóricos mediante matrices de transición estocásticas por filas $\mathbf{Q}_t$; bajo el núcleo absorbente, cada token sobrevive $t$ pasos con probabilidad $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$ y, en caso contrario, se sustituye por $[\textrm{M}]$. Su cota variacional sobre la log-verosimilitud negativa se simplifica a una suma ponderada de las entropías cruzadas de los tokens enmascarados con peso $w_t = (\bar\alpha_{t-1} - \bar\alpha_t)/(1 - \bar\alpha_t)$ ($1/t$ bajo una programación lineal) y límite en tiempo continuo $\int_0^1 \frac{1}{u}\, \mathbb{E}_u[\ell]\, du$, donde el enmascaramiento independiente hace que la distribución óptima del token limpio en una posición enmascarada no dependa del tiempo. Como el modelo inverso factoriza entre posiciones en cada paso, desenmascarar varios tokens a la vez introduce un error de independencia: en una distribución de dos tokens $p$, $S$ saltos lineales iguales muestrean de $(1 - 1/S)p + (1/S)p^1 \otimes p^2$ con un error en variación total proporcional a $1/S$, y el mínimo de la cota de $T$ pasos supera a la entropía $H(X^1, X^2)$ en $I(X^1; X^2)/T$. Vista a través de distintas programaciones de desenmascaramiento, la difusión enmascarada conecta modelos clásicos de secuencias: revelar un token por paso de izquierda a derecha recupera el modelado autorregresivo (:numref:`sec_gpt`), revelar un token por paso en orden aleatorio recupera la autorregresión independiente del orden, y entrenar con una única tasa de enmascaramiento $u = 0.15$ recupera BERT (:numref:`sec_transformer`).

<!--en:2294243a-->
## Ejercicios

<!--en:26f0478c-->
1. **El núcleo uniforme.** Suponga que la cadena directa utiliza el núcleo uniforme
   $\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$
   con $\beta_t > 0$ en cada paso.
    1. Demuestre que
       $\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$
       y que $\mathbf{x}_t = \mathbf{x}_0$ con probabilidad
       $\bar{\alpha}_t + (1 - \bar{\alpha}_t)/K$. Por tanto, un token que
       muestra un valor en el paso $t$ puede haber sido remuestreado.
       ¿Qué pregunta sobre cada posición debe responder una red bajo este
       núcleo que no necesita responder bajo el núcleo absorbente?
    1. Deduzca la distribución a posteriori
       $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ a partir de la
       :eqref:`eq_diffusion-discrete-posterior`, y trate por separado los
       casos $\mathbf{x}_t = \mathbf{x}_0$ y $\mathbf{x}_t \neq \mathbf{x}_0$.
       Demuestre que para $t \geq 2$ cada uno de los $K$ valores tiene
       probabilidad positiva, a diferencia de lo que ocurre con la
       distribución a posteriori de dos puntos de la
       :eqref:`eq_diffusion-masked-posterior`.
    1. Los términos de divergencia de la cota comparan esta distribución a
       posteriori con el modelo inverso en cada posición. ¿Por qué resultan
       más costosos de evaluar que el sumando de la
       :eqref:`eq_diffusion-masked-loss`?
   :exlabel:`ex_discrete-diffusion-uniform-kernel`

<!--en:5c2cb4c8-->
1. [code] **Pares revelados a la vez.** Suponga que el muestreador utiliza
   los niveles $T = t_0 > t_1 > \cdots > t_S = 0$ bajo una programación con
   $\bar{\alpha}_0 = 1$ y $\bar{\alpha}_T = 0$, y denote por
   $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$ el incremento de
   $\bar{\alpha}$ en el salto $k$, donde $k = 0, \ldots, S - 1$.
    1. En la cadena más gruesa sobre los niveles $t_k$, cada token se revela
       en el salto $k$ con probabilidad $\Delta_k$, de manera independiente de
       las demás posiciones. Demuestre que dos tokens se revelan en el mismo
       salto con probabilidad $\rho = \sum_k \Delta_k^2$ y que, entre todos
       los conjuntos de $S$ incrementos que suman uno, los incrementos iguales
       $\Delta_k = 1/S$ minimizan $\rho$.
    1. Demuestre que, con una red exacta, el muestreador extrae los dos tokens
       de la mezcla cuantizada a partir de
       $(1 - \rho)\, p + \rho\, p^1 \otimes p^2$.
    1. Para una secuencia de $L$ tokens e incrementos iguales, calcule el
       número esperado de pares de tokens revelados en el mismo salto.
       ¿Cuántos pasos lo mantienen por debajo de uno para $L = 1024$? ¿Por qué
       este recuento sobreestima el error del muestreador en texto?
    1. Un salto que no revela ningún token deja intacta la entrada del salto
       siguiente. Por tanto, un muestreador cuya red ignore el tiempo, como
       hace la red exacta según el ejercicio
       :exref:`ex_discrete-diffusion-time-agnostic`a, puede sortear primero
       las decisiones de revelación y evaluar la red solo en los saltos que
       revelen al menos un token. Demuestre que, con $S$ saltos iguales bajo
       la programación lineal, el número esperado de evaluaciones es
       $S\, (1 - (1 - 1/S)^L)$ para $L$ tokens. Evalúelo para el par con
       $S = 32$, para las imágenes binarias con $S = 100$ y $S = 784$, y para
       $L = S = 1024$.
    1. Las muestras de 784 pasos de la :numref:`subsec_diffusion-binary-images`
       conservan entre un cuarto y un tercio del exceso de motas de cien
       pasos. Demuestre que, con $S$ saltos iguales, un píxel interior
       comparte salto con al menos uno de sus cuatro vecinos con probabilidad
       $1 - (1 - 1/S)^4$, y evalúelo para $S = 4$, $100$ y $784$. A
       continuación, entrene `unet` durante el doble de actualizaciones y
       vuelva a contar las motas con 100 y con 784 saltos. ¿Cuál de los dos
       recuentos disminuye y qué indica esto sobre la parte del exceso
       restante atribuible a la red?
   :exlabel:`ex_discrete-diffusion-pairs-revealed`

<!--en:33f94ad5-->
1. **Dos parametrizaciones inversas.** ● El modelo inverso de la
   :eqref:`eq_diffusion-x0-parameterization` promedia la distribución a
   posteriori sobre la predicción de la red. En cambio,
   :citet:`Austin.Johnson.Ho.ea.2021` definen

   $$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \propto \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1}, \mathbf{x}_t \mid \hat{\mathbf{x}}_0)\, \tilde{p}_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t)$$

   para una salida de la red $\tilde{p}_{\boldsymbol{\theta}}$, lo que
   repondera cada candidato por $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$.
   Para la mayoría de los núcleos ambas formas difieren. Sean
   $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ y
   $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ las distribuciones condicionales
   del proceso directo iniciado a partir de los datos.
    1. Considere un único token. Demuestre que, si la predicción en la
       :eqref:`eq_diffusion-x0-parameterization` coincide con
       $q(\mathbf{x}_0 \mid \mathbf{x}_t)$, el modelo inverso es la verdadera
       transición inversa $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ para
       cualquier núcleo.
    1. Demuestre que, bajo el núcleo absorbente, el peso
       $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ es el mismo para todos los
       candidatos en una posición enmascarada, de modo que ambas formas
       coinciden.
   :exlabel:`ex_discrete-diffusion-two-forms`

<!--en:cca70f0f-->
1. [code] **Predicciones independientes del tiempo.** ● En esta sección
   argumentamos que, bajo el núcleo absorbente, la mejor predicción en una
   posición enmascarada no depende de $t$ :cite:`Ou.Nie.Xue.ea.2025`.
    1. Redacte el argumento como una demostración breve. ¿Qué propiedad del
       proceso directo absorbente utiliza? ¿Ocurre lo mismo con el núcleo
       uniforme?
    1. El modelo de lenguaje enmascarado de la :numref:`sec_transformer`
       enmascara cada token de forma independiente con probabilidad del 15 %.
       Por (a), sus predicciones exactas coinciden con las que necesita el
       muestreador en patrones de máscara de esa densidad. Para secuencias de
       $L = 512$ tokens, halle el intervalo de fracciones enmascaradas que un
       modelo así ve durante el entrenamiento, por ejemplo a menos de tres
       desviaciones estándar del 15 %. ¿Qué fracción de los pasos de una
       ejecución que parte de la secuencia totalmente enmascarada, con
       $S = 512$ niveles igualmente espaciados bajo la programación lineal,
       muestra a la red una fracción enmascarada dentro de este intervalo?
    1. `MaskedMLP` recibe el tiempo como entrada. Fije el patrón en el que el
       primer token está enmascarado y el segundo es observado, y calcule las
       predicciones de `pair_model` para los 32 valores del segundo token en
       $t \in \{1, 16, 31\}$, es decir, con entradas de tiempo $t/32$. A
       continuación, calcule dos tipos de divergencia de Kullback-Leibler,
       cada una promediada respecto a la marginal del segundo token: la de las
       predicciones en $t = 16$ y en $t = 31$ respecto a las de $t = 1$, y la
       de las predicciones en cada $t$ respecto a las condicionales exactas de
       `table` (recorte las probabilidades en $10^{-12}$). ¿Qué indican las
       magnitudes de ambos tipos sobre el uso que hace la red entrenada de su
       entrada de tiempo?
   :exlabel:`ex_discrete-diffusion-time-agnostic`

<!--en:833e0253-->
1. [code] **Mínimo teórico de una red exacta.** ● Sea una programación con
   $\bar{\alpha}_0 = 1$ y $\bar{\alpha}_T = 0$ cuyos incrementos son
   $\Delta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$, y considere los dos
   tokens de la mezcla cuantizada.
    1. Demuestre que la cota de la :eqref:`eq_diffusion-masked-loss` para una
       red exacta, promediada sobre la tabla verdadera, es

       $$H(X^1, X^2) + I(X^1; X^2) \sum_{t=1}^{T} \Delta_t^2.$$

       Escriba el término del paso $t$ con los tres patrones de máscara y sus
       probabilidades; una suma telescópica de $(1 - \bar{\alpha}_t)^2$
       permite evaluar la suma sobre $t$. Compruebe que la programación
       lineal da $H(X^1, X^2) + I(X^1; X^2)/T$.
    1. Evalúe la suma para la programación $\bar{\alpha}_t = 1 - (t/T)^2$ en
       forma cerrada y en $T = 32$, y compare ese mínimo con el de la
       programación lineal. ¿Por qué deja de importar la elección de la
       programación cuando $T \to \infty$?
    1. Escriba una función con la misma firma de llamada que `MaskedMLP` que
       devuelva los logaritmos de las condicionales exactas calculadas a
       partir de `table`, y de las marginales cuando ambos tokens están
       enmascarados (recorte las probabilidades en $10^{-12}$). Pásela a
       `exact_bound` usando cada una de las dos programaciones como
       `alpha_bar`.
    1. Entrene `MaskedMLP` con `masked_loss` bajo la programación de (b), con
       la misma configuración usada para `pair_model`, y compare su cota
       exacta con su mínimo teórico y con la cota exacta de `pair_model`.
   :exlabel:`ex_discrete-diffusion-revealed-together`

<!--en:9baa5984-->
1. **La cota independiente del orden.** ● Suponga que una red ignora el
   tiempo, como hace la red exacta según el ejercicio
   :exref:`ex_discrete-diffusion-time-agnostic`a, y escriba
   $\ell(i, U) = -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_0^U)$
   para su pérdida en la posición $i$ cuando están desenmascaradas exactamente
   las posiciones del conjunto $U$. El límite en tiempo continuo de la cota de
   la :numref:`subsec_diffusion-masked-ce`, expresado como una integral sobre
   la probabilidad de enmascaramiento $u$, es entonces una suma ponderada de
   las pérdidas $\ell(i, U)$ sobre $i \notin U$.
   :citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` y
   :citet:`Ou.Nie.Xue.ea.2025` demuestran que coincide con la
   log-verosimilitud negativa esperada de un modelo autorregresivo
   independiente del orden :cite:`Uria.Murray.Larochelle.2014`,

   $$\mathbb{E}_{\sigma} \Big[ \sum_{k=1}^{L} -\log p_{\boldsymbol{\theta}}\big(\mathbf{x}_0^{\sigma(k)} \mid \mathbf{x}_0^{\sigma(1)}, \ldots, \mathbf{x}_0^{\sigma(k-1)}\big) \Big],$$

   donde $\sigma$ es una permutación aleatoria uniforme de las $L$ posiciones.
    1. Halle el peso de $\ell(i, U)$ en la integral cuando $|U| = L - m$. La
       integral beta
       $\int_0^1 u^{m-1} (1 - u)^{L-m}\, du = (m-1)!\, (L-m)! / L!$ permite
       evaluarlo.
    1. Halle la probabilidad de que un orden aleatorio revele primero las
       posiciones de $U$ y a continuación la posición $i$, y concluya que
       ambas expresiones coinciden.
    1. Con una red exacta, todos los órdenes dan el mismo valor. ¿Cuál es ese
       valor? Compárelo con el ejercicio
       :exref:`ex_discrete-diffusion-revealed-together`a cuando $T \to \infty$.
    1. Utilice la desigualdad de Jensen para demostrar que la expresión
       también acota la log-verosimilitud negativa del modelo que elige un
       orden de manera uniforme al azar y luego muestrea los tokens en ese
       orden.
   :exlabel:`ex_discrete-diffusion-order-agnostic`

<!--en:330b9b57-->
1. [extended] **Un modelo de lenguaje de difusión enmascarada.** ●●
   :citet:`Prabhudesai.Wu.Zadeh.ea.2025` informan de que los modelos de
   difusión enmascarada aprovechan mejor los datos repetidos que los modelos
   autorregresivos. Este problema repite los datos a propósito. Utilice las
   ventanas de caracteres `d2l.TimeMachine(batch_size=64, num_steps=128,
   tokenization='char', num_train=100000, num_val=3000)` de la
   :numref:`sec_text-sequence`, cuyas 100 000 ventanas de entrenamiento
   comienzan en las primeras 100 000 posiciones de *The Time Machine*; así,
   2000 actualizaciones con minilotes de 64 ventanas de 128 caracteres
   recorren estas posiciones unas 160 veces.
    1. Entrene el modelo `GPT` de la :numref:`sec_gpt` sobre estas ventanas
       durante 2000 actualizaciones con su configuración habitual,
       `LMOptimizer`, y registre sus pérdidas de entrenamiento y de validación
       cada 200 actualizaciones. ¿En qué actualización alcanza su mínimo la
       pérdida de validación y cómo evolucionan ambas pérdidas después?
    1. Construya el modelo de eliminación de ruido como una subclase de
       `d2l.GPT` con `vocab_size + 1` tokens (el último corresponde a la
       máscara) y una pasada hacia adelante que acepte el tiempo y lo ignore,
       tal como permite el argumento de esta sección. (Pista: para eliminar la
       máscara causal, redefina la clase anidada `CausalAttention` y llame a
       la atención fusionada del framework sin la máscara). Entrénelo con
       `masked_loss` y el vector lineal `alpha_bar` de $T = 128$ pasos durante
       2000 actualizaciones.
    1. Cada 200 actualizaciones, estime su cota en bits por carácter en las
       ventanas de validación, con varias máscaras por ventana. Represéntela
       junto a la pérdida de validación de `GPT` en bits por carácter. Compare
       el mejor valor de cada curva y la actualización en la que se alcanza.
       Cabe esperar que la cota del modelo de eliminación de ruido se mantenga
       muy por encima de la pérdida de `GPT` en cada actualización antes de
       que `GPT` comience a sobreajustarse: esa brecha es el costo que miden
       los estudios de escalado, no un error de implementación.
    1. Continúe entrenando el modelo de eliminación de ruido hasta las 8000
       actualizaciones si su cota sigue bajando en la actualización 2000. ¿Qué
       modelo comienza a sobreajustarse más tarde? ¿Cómo cambia el
       entrenamiento con ventanas enmascaradas al azar lo que el modelo de
       eliminación de ruido puede memorizar de una ventana que ha visto muchas
       veces?
    1. Muestree ventanas con $S \in \{128, 32, 8\}$ pasos y compárelas con
       muestras de `GPT`. ¿Dónde fallan las muestras de pocos pasos? Relacione
       esos fallos con el ejercicio
       :exref:`ex_discrete-diffusion-pairs-revealed`c.
   :exlabel:`ex_discrete-diffusion-language-model`

<!--en:f3582890-->
[Discusiones](https://d2l.discourse.group/t/36825)

<!--en:c85731cf-->
Modelos de difusión discreta y enmascarada<br>**matrices de transición Q_t · núcleo absorbente (de enmascaramiento) · ELBO de entropía cruzada ponderada · desenmascaramiento paralelo y error de independencia · BERT frente a GPT**

<!--en:53c2d012-->
::: {.slide title="Por qué los tokens discretos requieren una corrupción no gaussiana"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:ea924ed9-->
- **Sin suma continua de vectores:** Sumar $0.3\,\boldsymbol\epsilon$ al índice de token `412` (*«gato»*) carece de sentido: los identificadores categóricos no tienen estructura métrica euclidiana.

<!--en:43a97739-->
- **Cuello de botella secuencial de GPT:** La decodificación autorregresiva de $L = 1{,}024$ tokens exige $1{,}024$ llamadas secuenciales, cada una consistente en una pasada con caché sobre un nuevo token.

<!--en:eacbfd40-->
- **Difusión discreta (Austin et al., 2021; Sahoo et al., 2024):** Corromper tokens en máscaras $[\textrm{M}]$ mediante una cadena de Markov y entrenar un modelo de eliminación de ruido bidireccional para desenmascarar tokens en paralelo.

<!--en:22bea60c-->
::: {.slide title="Cadenas directas discretas mediante matrices de transición"}

<!--en:cb4c730e-->
[Cadenas de Markov sobre un vocabulario finito]{.kicker}

<!--en:f7f2f967-->
- **Transiciones estocásticas por filas:** Para un vector fila one-hot $\mathbf{x} \in \{0, 1\}^K$, $[\mathbf{Q}_t]_{ij} = P(i \to j)$ corrompe cada posición de forma independiente.

<!--en:434d3343-->
- **Distribución a posteriori exacta de Bayes:** Dado $(\mathbf{x}_0, \mathbf{x}_t)$, la distribución del predecesor es un producto elemento a elemento ($\odot$) de las probabilidades hacia atrás y hacia adelante:
  $$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathrm{Cat}\!\left(\frac{\mathbf{x}_t\mathbf{Q}_t^\top \odot \mathbf{x}_0\bar{\mathbf{Q}}_{t-1}}{\mathbf{x}_0\bar{\mathbf{Q}}_t\mathbf{x}_t^\top}\right)$$

<!--en:96d89b4e-->
::: {.slide title="Ejemplo resuelto: distribución a posteriori de un cambio binario en dos pasos"}

<!--en:174040a0-->
[Evaluación manual de la distribución a posteriori del proceso directo]{.kicker}

<!--en:cd136347-->
- **Cambio binario simétrico del $10\%$ ($\mathbf{Q}_1 = \mathbf{Q}_2$):** Partir de $\mathbf{x}_0 = (1, 0)$ y observar $\mathbf{x}_2 = (0, 1)$ tras dos pasos implica que ocurrió exactamente un cambio.

<!--en:9e8d65bd-->
- **Distribución a priori directa $\odot$ verosimilitud inversa:** $\mathbf{x}_0\bar{\mathbf{Q}}_1 = (0.9, 0.1)$ y $\mathbf{x}_2\mathbf{Q}_2^\top = (0.1, 0.9)$ se multiplican elemento a elemento para dar $(0.09, 0.09)$, con evidencia marginal $0.18$.

<!--en:206ab350-->
- **Distribución a posteriori normalizada $(0.50, 0.50)$:** Es igual de probable que el único cambio ocurriera en el paso 1 ($\mathbf{x}_1 = 1$) o en el paso 2 ($\mathbf{x}_1 = 0$).

<!--en:71994719-->
::: {.slide title="El núcleo absorbente (de enmascaramiento)"}

<!--en:f4ef5b82-->
[El ruido como borrado de tokens]{.kicker}

<!--en:aea72c22-->
En texto y códigos discretos de imagen, el **núcleo absorbente** (Austin et al., 2021) amplía el vocabulario con un token de máscara $[\textrm{M}]$ (índice $K$). En el paso $t$, cada token no enmascarado se sustituye de forma independiente por $[\textrm{M}]$ con probabilidad $\beta_t$, mientras que los tokens enmascarados permanecen así para siempre:

<!--en:7fe8f4fe-->
- **Colapso por proyección idempotente:** Como $\mathbf{P} = \mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ cumple $\mathbf{P}^2 = \mathbf{P}$, el producto de $t$ pasos $\bar{\mathbf{Q}}_t$ se colapsa analíticamente con probabilidad de supervivencia $\bar\alpha_t = \prod_{s=1}^t (1 - \beta_s)$:
  $$\bar{\mathbf{Q}}_t = \bar\alpha_t\,\mathbf{I} + (1 - \bar\alpha_t)\,\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$$

<!--en:d387f2db-->
- **Estado terminal de solo máscaras ($\bar\alpha_T = 0$):** En $t = T$, todos los tokens valen $[\textrm{M}]$ con probabilidad $1$.

<!--en:66e82968-->
::: {.slide title="Distribución a posteriori de dos puntos de la cadena absorbente"}

<!--en:f42bf360-->
[Por qué los tokens visibles nunca cambian en el proceso inverso]{.kicker}

<!--en:e89b2c21-->
- **Si $\mathbf{x}_t^i \neq [\textrm{M}]$ (visible):** Nunca se corrompió, por lo que $\mathbf{x}_{t-1}^i = \mathbf{x}_t^i$ con probabilidad $1$ (los tokens revelados nunca se revisan).

<!--en:e263eff7-->
- **Si $\mathbf{x}_t^i = [\textrm{M}]$ (enmascarado):** Solo existen dos predecesores: permanecer en $[\textrm{M}]$ con probabilidad $1 - w_t$, o desenmascarar $\mathbf{x}_{t-1}^i \sim p_{\boldsymbol\theta}(\cdot \mid \mathbf{x}_t)$ con probabilidad $w_t$.

<!--en:a89f84ff-->
::: {.slide title="La ELBO de difusión enmascarada es una entropía cruzada ponderada"}

<!--en:faec8a59-->
[Simplificación de la cota variacional (Sahoo et al., 2024; Shi et al., 2024)]{.kicker}

<!--en:d966aef1-->
- **Cancelación exacta dentro de $D_{\textrm{KL}}$:** Las divergencias en posiciones no enmascaradas se anulan ($0$), mientras que $(1-w_t)\log\frac{1-w_t}{1-w_t} = 0$ deja $-w_t\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ en las posiciones enmascaradas.

<!--en:8c567823-->
- **Programación lineal ($\bar\alpha_t = 1 - t/T$):** Una fracción $t/T$ de los tokens queda enmascarada con peso $w_t = 1/t$, lo que produce un recuento ponderado esperado constante de $L/T$ máscaras en cada paso.

<!--en:0d053d2c-->
::: {.slide title="Invariancia respecto a la programación y optimalidad independiente del tiempo"}

<!--en:b4f5a2ac-->
[Límite de CTMC en tiempo continuo (T → ∞)]{.kicker}

<!--en:2344b8b3-->
- **Invariancia respecto a la programación:** Cambiar de variable a la tasa de enmascaramiento $u(\tau) = 1 - \bar\alpha(\tau) \in [0, 1]$ elimina por completo la programación $\bar\alpha(\tau)$.

<!--en:917a2d17-->
- **Optimalidad independiente del tiempo (Ou et al., 2025):** Una vez que $\mathbf{x}_t$ revela qué posiciones están enmascaradas, el índice de paso $t$ no aporta información adicional sobre $\mathbf{x}_0$, por lo que $p^\star(\mathbf{x}_0^i \mid \mathbf{x}_t)$ no necesita $t$.

<!--en:3b26966a-->
::: {.slide title="Implementación de la pérdida y el muestreador de difusión enmascarada"}

<!--en:a894be85-->
[Entropía cruzada vectorizada y desenmascaramiento por saltos]{.kicker}

<!--en:701ab880-->
Como la composición de núcleos absorbentes produce otro núcleo absorbente, `unmask` puede saltar por cualquier cuadrícula gruesa $T = t_0 > t_1 > \cdots > t_S = 0$ en $S$ evaluaciones al revelar cada token enmascarado con probabilidad $(\bar\alpha_s - \bar\alpha_t)/(1 - \bar\alpha_t)$:

<!--en:f3044103-->
- **Probabilidades telescópicas de revelado:** A lo largo de $S$ saltos, cada posición $i$ se desenmascara en el salto $k$ con probabilidad $\Delta_k = \bar\alpha_{t_{k+1}} - \bar\alpha_{t_k}$ ($1/S$ en una cuadrícula lineal uniforme), de forma independiente de todas las demás posiciones.

<!--en:58d1967e-->
::: {.slide title="El error de independencia en paralelo con dos tokens"}

<!--en:2a91c572-->
[Deducción analítica en la mezcla cuantizada de 32×32]{.kicker}

<!--en:15cd2517-->
- **Revelado secuencial (prob. $1 - 1/S$):** $X^1$ y $X^2$ se desenmascaran en saltos distintos (primero la marginal y luego la condicional), lo que extrae una muestra exacta de $p$.

<!--en:16d3d4b0-->
- **Colisión simultánea (prob. $S \cdot (1/S)^2 = 1/S$):** Ambos se desenmascaran en el mismo salto a partir de $([\textrm{M}], [\textrm{M}])$, se muestrean de forma independiente de $p^1 \otimes p^2$ y aparecen modos fantasma.

<!--en:373870c1-->
::: {.slide title="Modos fantasma en el producto de marginales"}

<!--en:924b514e-->
[Verificación de la ley 0.314 / S de variación total]{.kicker}

<!--en:e147bd47-->
Como dos de los tres modos gaussianos comparten la misma media vertical ($y = -1.5$), la marginal $p^1$ tiene $3$ picos mientras que $p^2$ tiene $2$ picos; así, el producto independiente $p^1 \otimes p^2$ crea **$3 \times 2 = 6$ manchas** ($3$ modos reales + $3$ modos fantasma que concentran $0.32$ de la masa):

<!--en:e459aa63-->
::: {.slide title="Orden aleatorio frente a reenmascaramiento por confianza"}

<!--en:e35b5032-->
[Por qué el orden por confianza de MaskGIT / LLaDA busca los modos]{.kicker}

<!--en:7d38edcc-->
En la práctica, MaskGIT (Chang et al., 2022) y LLaDA (Nie et al., 2025) extraen tokens candidatos en todas las posiciones enmascaradas, **conservan la realización con mayor confianza** (mayor probabilidad marginal predicha) y vuelven a enmascarar el resto. Probarlo en la tabla exacta de 2 tokens revela un sesgo oculto:

<!--en:5949ac13-->
- **Orden fijo (1 token/paso):** Error de independencia nulo ($\mathrm{TV} = 0.000$); recupera la entropía exacta de $4.840$ nats y los pesos de los modos $[0.500, 0.300, 0.200]$.

<!--en:92531e14-->
- **Reenmascaramiento por confianza ($\mathrm{TV} = 0.179$, peor que 2 saltos aleatorios con $0.157$):** Como las realizaciones del modo con menor peso ($\pi_3 = 0.20$) tienen menor probabilidad marginal, pierden la comparación de confianza y se sobrescriben, lo que desploma el peso del modo 3 de **$0.200$ a $0.072$** y reduce la entropía a $4.41$ nats.

<!--en:bd6f9a4b-->
::: {.slide title="Límite inferior de la ELBO para modelos de eliminación de ruido factorizados"}

<!--en:15da59d1-->
[Por qué la ELBO discreta con T finito supera la entropía real en I / T]{.kicker}

<!--en:60809271-->
Se entrena `MaskedMLP` ($K = 32, T = 32$) durante $6{,}000$ actualizaciones con pares de la mezcla cuantizada y se evalúa la ELBO discreta exacta sumada sobre los $T = 32$ pasos y todos los patrones de máscara:

<!--en:08ed2835-->
- **Deducción analítica del límite inferior $H(X^1, X^2) + I(X^1; X^2)/T$:**
  - Cuando $X^1$ y $X^2$ se desenmascaran en pasos distintos (probabilidad $1 - 1/T$), su entropía cruzada esperada es $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$.
  - Cuando ambos se desenmascaran en el mismo paso (probabilidad $1/T$), predecirlos de forma independiente desde $([\textrm{M}], [\textrm{M}])$ cuesta $H(X^1) + H(X^2) = H(X^1, X^2) + I(X^1; X^2)$.
  - Por tanto, ninguna red inversa factorizada puede bajar de $H + I/T = 4.840 + 0.479/32 = \mathbf{4.855\text{ nats}}$ (el MLP entrenado alcanza **$4.856\text{ nats}$**, a $0.001$ nats del límite teórico).

<!--en:677a48fe-->
::: {.slide title="Desenmascaramiento entrenado frente a exacto según el número de pasos"}

<!--en:8ed4ec7d-->
[Separación del error de independencia en paralelo y el error de la red]{.kicker}

<!--en:d34b9134-->
Sumar la distribución de salida exacta de `unmask` para el modelo entrenado `pair_model` frente al oráculo de la tabla exacta en $S \in \{32, 8, 2, 1\}$ pasos separa el error paralelo $1/S$ del error de aproximación de la red:

<!--en:235d36ff-->
- **1 paso ($\mathrm{TV} = 0.315$):** Dominado por completo por el error de independencia en paralelo ($0.314$); el diagrama de dispersión llena de forma visible los **tres modos fantasma** donde se cruzan las columnas y filas de los modos.

<!--en:cc067256-->
- **32 pasos ($\mathrm{TV} = 0.020$):** El error paralelo se reduce $32\times$ hasta $0.010$ y deja el error fijo de aproximación de la red ($\approx 0.010$).

<!--en:9b06ac2f-->
::: {.slide title="Escalado a prendas binarias de 784 tokens en Fashion-MNIST"}

<!--en:f0e47f31-->
[Cota en bits por píxel y desenmascaramiento en 100 pasos]{.kicker}

<!--en:c3601525-->
Umbralizar Fashion-MNIST a píxeles binarios $\{0, 1\}$ con el token de máscara $[\textrm{M}] = 2$ convierte cada imagen en $L = 784$ tokens. Se entrena una `MaskedUNet` de 3 canales de entrada y 2 de salida ($T = 100$) durante $6{,}000$ actualizaciones:

<!--en:cb636943-->
- **Compresión $4\times$ sobre píxeles independientes:** La cota variacional alcanza **$\approx 0.170\text{ bits/pixel}$** ($\approx 133$ bits por prenda) frente a $0.702\text{ bits/pixel}$ ($\approx 550$ bits) para marginales de píxeles independientes.

<!--en:e84840d5-->
- **Generación en 100 pasos ($\approx 8$ píxeles desenmascarados por salto):** Produce siluetas coherentes de prendas binarias.

<!--en:cf3d13f3-->
::: {.slide title="Diagnóstico del fallo del desenmascaramiento en paralelo en imágenes"}

<!--en:d54de35c-->
[Por qué 4 saltos fragmentan las prendas en motas]{.kicker}

<!--en:683a6c2f-->
Desenmascaramiento de $L = 784$ píxeles binarios en $S = 4$ saltos ($\approx 196$ por salto) frente a $S = 100$ o $784$ saltos ($\approx 1$ por salto):

<!--en:91d6d9fa-->
- **4 pasos ($9\times$ más motas que los datos reales):** En el salto 1 se extraen $\approx 196$ píxeles de forma independiente de la marginal totalmente enmascarada, lo que genera ruido de sal y pimienta no correlacionado que los saltos posteriores no pueden borrar.

<!--en:02fa7647-->
- **100 frente a 784 pasos (caída de $10\,\mathrm{SE}$ en motas):** Refinar de $100$ a $784$ pasos elimina el $70\%$ del exceso de motas con la *misma U-Net entrenada*, lo que demuestra que los artefactos de 100 pasos se debían al error de independencia en paralelo.

<!--en:a725fb6c-->
::: {.slide title="Unificación de GPT, AR independiente del orden y BERT"}

<!--en:94a88708-->
[Modelos de secuencias como casos particulares de la difusión enmascarada]{.kicker}

<!--en:c7de0916-->
- **Autorregresivo (GPT) y AR independiente del orden:** Desenmascarar $1$ token por llamada ($L$ llamadas en total, $\mathrm{TV} = 0$) siguiendo un prefijo causal de izquierda a derecha o una permutación aleatoria $\sigma$ entrenada en $u \sim U(0, 1)$ con peso $1/u$.

<!--en:432211d9-->
- **Modelo de lenguaje de difusión enmascarada (MDLM / LLaDA):** Entrenado en $u \sim U(0, 1)$ con peso $1/u$, pero revela $\approx L/S$ tokens por llamada en paralelo; intercambia un error de independencia $\propto 1/S$ por $L/S\times$ menos llamadas secuenciales (cada una es una pasada completa sobre las $L$ posiciones, sin caché KV).

<!--en:b2116ba3-->
- **Modelo de lenguaje enmascarado (BERT):** Un único nivel fijo de enmascaramiento $u = 0.15$; no puede generar desde el inicio totalmente enmascarado $u = 1.0$.

<!--en:0510fd7c-->
::: {.slide title="El capítulo §{num:chap_diffusion} en retrospectiva: fortalezas y fronteras abiertas"}

<!--en:8fe36042-->
[Comparación de modelos de difusión y flujo en el espacio de diseño]{.kicker}

<!--en:ca65da3f-->
A lo largo de las nueve secciones, todos los generadores continuos y discretos siguen un mismo principio (**regresión hacia el punto limpio en todos los niveles de corrupción e integración inversa desde ruido puro o máscara completa**):

<!--en:75b92111-->
| Capacidad generativa | Cómo la logran la difusión y el flow matching | Compromiso inherente y frontera abierta |

<!--en:116280d5-->
| **Entrenamiento estable con una sola red** | Regresión por mínimos cuadrados sobre $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \mathbf{u}_t$ o $\log p(\mathbf{x}_0^i \mid \mathbf{x}_t)$ | Elimina la inestabilidad minimax de las GAN, pero requiere integración en varios pasos en inferencia |

<!--en:3bf226d6-->
| **Verosimilitudes exactas y cobertura de modos** | ELBO continua ($w(\lambda) \equiv 1$) y cambio de variables de la ODE | La mejor ponderación para verosimilitud ($w \equiv 1$) difiere de la mejor para calidad perceptual ($e^{-\lambda/2}$) |

<!--en:1e557e9c-->
| **Muestreo rápido con ODE en $20$-$50$ pasos** | DDIM determinista, Heun de segundo orden y solucionadores multipaso | Aún $20$-$50\times$ más lento que los generadores de 1 paso sin destilación secundaria de aplicaciones de flujo |

<!--en:4cacbd64-->
| **Escalado a alta resolución ($512^2+$)** | Difusión latente (VAE) + Diffusion Transformers con `adaLN-Zero` | Añade un pipeline de dos etapas donde la modelabilidad del autocodificador es un cuello de botella para la FD de las muestras |

<!--en:ee3a1a0a-->
| **Generación paralela de tokens discretos** | Difusión enmascarada absorbente ($w_t = (\bar\alpha_{t-1}-\bar\alpha_t)/(1-\bar\alpha_t)$) | Las revelaciones simultáneas introducen un error de independencia $\propto 1/S$ y no pueden revisar tokens ya fijados |

<!--en:a9b7773e-->
::: {.slide title="Repaso de conceptos: distribuciones a posteriori absorbentes y error en paralelo"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:7b309179-->
Comprobar el dominio de los mecanismos de la difusión discreta y enmascarada:

<!--en:09b9ac8e-->
1. **Visibilidad en el núcleo absorbente frente al uniforme:** Bajo un núcleo de corrupción uniforme $\mathbf{Q}_t = (1 - \beta_t)\mathbf{I} + (\beta_t/K)\mathbf{1}\mathbf{1}^\top$, cada valor de token tiene probabilidad a posteriori positiva incluso en posiciones no enmascaradas. ¿Qué pregunta debe responder una red en cada token visible bajo el núcleo uniforme que nunca tiene que responder bajo el núcleo absorbente?

<!--en:8bd11106-->
2. **Pesos de la ELBO con programación lineal:** Para un par de tokens ($L = 2$) bajo una programación lineal $\bar\alpha_t = 1 - t/T$ con $T = 32$ pasos, ¿cuáles son los pesos de paso $w_1$ y $w_{32}$, y cuál es el recuento ponderado esperado de tokens enmascarados en cualquier paso $t$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:2c954566-->
1. Bajo el núcleo uniforme, la red debe inferir **si cada token visible es un dato limpio real o fue remuestreado aleatoriamente por el ruido**; bajo el núcleo absorbente, se garantiza que cualquier token visible ($\neq [\textrm{M}]$) es $100\%$ limpio.

<!--en:af7e3e43-->
2. Como $w_t = 1/t$, se obtiene **$w_1 = 1$** y **$w_{32} = 1/32$**. En el paso $t$, el número esperado de tokens enmascarados es $L(t/T) = 2t/32$, por lo que el recuento ponderado esperado es $(2t/32) \cdot (1/t) = \mathbf{1/16 = L/T}$ en cada paso $t$.

<!--en:215bece6-->
::: {.slide title="Repaso de conceptos: distribuciones a posteriori absorbentes y error en paralelo (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:1a1cd0da-->
3. **Separación entre error paralelo y error de la red:** En el par de la mezcla cuantizada, un muestreador oráculo exacto tiene un error de variación total de $0.314 / S$, mientras que el modelo entrenado `pair_model` tiene $\mathrm{TV} = 0.020$ con $S = 32$ pasos. ¿Aumentar el presupuesto del muestreador a $S = 1{,}024$ pasos reducirá el error de variación total de la red entrenada por debajo de $0.005$?

<!--en:23db34b8-->
**Respuesta:**

<!--en:0e8da30b-->
3. **No:** Con $S = 32$, el error de independencia en paralelo es $0.314/32 \approx 0.010$ y el error propio de aproximación condicional de la red entrenada es $\approx 0.010$. Tomar $S = 1{,}024$ elimina el término $0.314/S$, pero el error de la red de $\approx 0.010$ permanece fijo sea cual sea el número de pasos.

<!--en:67572005-->
::: {.slide title="Resumen: modelos de difusión discreta y enmascarada"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:faf9cb35-->
| Concepto / Fórmula | Expresión matemática | Propiedad clave / Escalado | Papel en la difusión discreta |

<!--en:affff6b7-->
| **Cadena directa absorbente** | $\bar{\mathbf{Q}}_t = \bar\alpha_t\mathbf{I} + (1 - \bar\alpha_t)\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ | Cada token sobrevive $t$ pasos con prob. $\bar\alpha_t = \prod_{s \le t}(1-\beta_s)$ | Lleva cualquier secuencia a la máscara completa $[\textrm{M}]^L$ en $\bar\alpha_T = 0$ |

<!--en:cd2431a4-->
| **Distribución a posteriori absorbente por paso** | $q(\mathbf{x}_{t-1} = \mathbf{x}_0 \mid [\textrm{M}], \mathbf{x}_0) = w_t = \frac{\bar\alpha_{t-1}-\bar\alpha_t}{1-\bar\alpha_t}$ | Los tokens no enmascarados se copian ($\mathbf{x}_t$); las máscaras revierten con prob. $w_t$ | Concentra toda la divergencia KL en las posiciones enmascaradas |

<!--en:a767ec5a-->
| **ELBO de difusión enmascarada** | $\sum_{t=1}^T w_t\,\mathbb{E}_q\!\big[\sum_{i:\mathbf{x}_t^i=[\textrm{M}]} -\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)\big]$ | Límite continuo $\int_0^1 \frac{1}{u}\mathbb{E}_u[\ell]\,du$; $w_t = 1/t$ si es lineal | Cota invariante a la programación; el predictor óptimo es independiente del tiempo |

<!--en:c94ca324-->
| **Límite inferior de la ELBO factorizada** | $H(X^1, X^2) + \frac{1}{T}I(X^1; X^2)$ | El exceso sobre la entropía desaparece cuando $1/T \to 0$ | El MLP entrenado de 2 tokens iguala el límite teórico con un margen de $0.001$ nats |

<!--en:6dc120df-->
| **Error de independencia en paralelo** | $q_S = (1 - \frac{1}{S})p + \frac{1}{S}p^1 \otimes p^2$ | $\mathrm{TV}(q_S, p) = \mathrm{TV}(p^1 \otimes p^2, p)/S \propto 1/S$ | Las revelaciones simultáneas muestrean del producto de marginales (motas/fantasmas) |
