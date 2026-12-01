<!--en:a7514c01-->
# La regla delta

<!--en:8c450eec-->
Como vimos en la :numref:`sec_matrix-state`, las memorias matriciales aditivas almacenan cada nuevo par al sumar $\mathbf{v}_t \mathbf{k}_t^\top$ al contenido de $\mathbf{S}_{t-1}$. Esto funciona mientras cada clave se escriba una sola vez. En textos y código reales es frecuente *reasignar* claves. Por ejemplo, un programa ejecuta `rate = 0.05` y más tarde cambia el valor con `rate = 0.07`. En un relato, un personaje se traslada de París a Roma. Con escrituras aditivas, la consulta de una clave escrita dos veces devuelve la suma del valor anterior y el nuevo. Si la clave se actualiza repetidas veces, los valores obsoletos ocultan el más reciente. ¿Cómo puede una memoria matricial de tamaño fijo sobrescribir el valor asociado a una clave?

<!--en:dbcf1af4-->
La respuesta es *leer antes de escribir*. Calculamos el valor que la memoria predice en ese momento para $\mathbf{k}_t$ ($\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$) y escribimos solo la corrección correspondiente al error de predicción, $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$. Esta *regla delta* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021` da un paso de descenso de gradiente en línea sobre la pérdida cuadrática de recuperación $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ durante la pasada hacia adelante (en inglés, forward pass). Primero deduciremos la geometría de la proyección que efectúa la regla delta. Al comparar claves aleatorias con claves correlacionadas, mediremos tanto la mejora al reasignar claves como la pérdida de señal que supone la corrección. Luego combinaremos la regla con un decaimiento escalar en `GatedDeltaNet` :cite:`Yang.Kautz.Hatamizadeh.2024` y evaluaremos la recurrencia por segmentos mediante la resolución de sistemas triangulares :cite:`Yang.Wang.Zhang.ea.2024`. Por último, veremos cómo las memorias de secuencias resuelven distintas variantes de un problema de regresión en línea.

<!--en:addf4128-->
## Escrituras aditivas

<!--en:eddc9cf6-->
### Una clave escrita dos veces

<!--en:a29e2b5a-->
Cuantifiquemos primero cuánto falla la recuperación con escrituras aditivas al reasignar una clave. Si escribimos una clave unitaria $\mathbf{k}$ un total de $R$ veces con los valores $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$, una memoria aditiva devuelve la suma sin ponderar de esos valores:

<!--en:cff7d725-->
más la interferencia entre claves $\sum_i (\mathbf{k}_i^\top \mathbf{k})\mathbf{v}_i$. Un decaimiento escalar $a_t \in (0, 1)$ atenúa los valores antiguos respecto a los más recientes, pero afecta por igual a *todas* las claves de la misma antigüedad. Así, la información que se escribió una sola vez se desvanece tan rápido como los valores obsoletos de las claves reasignadas (ejercicio :exref:`ex_dn-decay`).

<!--en:f3e9a211-->
Para distinguir el efecto de la reasignación de claves (en inglés, rebinding) del de la interferencia entre claves, `overwrite_recall` prueba 8 claves ortonormales en $\mathbb{R}^{64}$. Escribe cada clave $R \in \{1, 2, 4, 8\}$ veces con valores extraídos de un diccionario de códigos (en inglés, codebook) de 32 vectores unitarios. Luego mide con qué frecuencia el vecino más cercano a $\mathbf{S}\mathbf{k}$ en el diccionario de códigos coincide con el valor más reciente $\mathbf{v}^{(R)}$.

<!--en:b915f5a8-->
Incluso sin interferencia entre las 8 claves ortonormales en $\mathbb{R}^{64}$, la exactitud de recuperación (en inglés, recall) del último valor con escrituras aditivas baja de $1.00$ con $R = 1$ a $0.51$ con $R = 2$ (como elegir al azar entre los dos valores sumados) y a $0.21$ con $R = 8$ (ejercicio :exref:`ex_dn-order`).

<!--en:8acc7bc5-->
## Las escrituras como pasos de gradiente

<!--en:bb340002-->
### La regla delta

<!--en:f57461fa-->
Para reemplazar el valor asociado a $\mathbf{k}_t$ y alterar lo menos posible las demás direcciones, medimos el error cuadrático de predicción de la memoria para el nuevo par $(\mathbf{k}_t, \mathbf{v}_t)$:

<!--en:1e62642d-->
y damos un paso de descenso de gradiente $\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t \nabla_{\mathbf{S}} \ell_t(\mathbf{S}_{t-1})$ con tamaño de paso (*intensidad de escritura*, en inglés, write strength) $\beta_t$:

<!--en:d9cace69-->
Esta es la *regla delta* :cite:`Widrow.Hoff.1960,Schlag.Irie.Schmidhuber.2021`. Leemos la predicción actual $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$ y sumamos la corrección de rango uno $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$. Este paso de gradiente se da *dentro de la pasada hacia adelante* para cada token, tanto durante el entrenamiento como durante la inferencia. Si la clave es unitaria ($\|\mathbf{k}_t\| = 1$), consultar $\mathbf{k}_t$ justo después de aplicar la :eqref:`eq_dn-delta` devuelve $\mathbf{S}_t \mathbf{k}_t = (1 - \beta_t)\hat{\mathbf{v}}_t + \beta_t \mathbf{v}_t$. El nuevo valor reemplaza por completo al anterior cuando $\beta_t = 1$. Cuando $\beta_t \in (0, 1)$, obtenemos una combinación convexa de ambos. (En cambio, la escritura aditiva $\mathbf{v}_t \mathbf{k}_t^\top$ da un paso de ascenso de gradiente sobre la alineación lineal $\mathbf{v}_t^\top \mathbf{S}\mathbf{k}_t$, que carece de punto de saturación).

<!--en:76991b4b-->
### La transición

<!--en:1fe3a9c3-->
Al sacar $\mathbf{S}_{t-1}$ como factor común en la :eqref:`eq_dn-delta`, obtenemos la matriz de transición que actúa sobre el contenido previo de la memoria:

<!--en:32eb5d1a-->
Para una clave unitaria $\mathbf{k}_t$, la matriz simétrica $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ deja fijo cada vector de cualquier subespacio ortogonal a $\mathbf{k}_t$ (valor propio $1$). En la dirección de $\mathbf{k}_t$, el factor de escala es el valor propio $1 - \beta_t$ (:numref:`fig_dn-geometry`):

<!--en:a57359f2-->
- $\beta_t = 0$: identidad (no se escribe nada).

<!--en:1f04d7b4-->
- $\beta_t \in (0, 1)$: contracción parcial en la dirección de $\mathbf{k}_t$.

<!--en:fe753b0e-->
- $\beta_t = 1$: proyección ortogonal $\mathbf{I} - \mathbf{k}_t \mathbf{k}_t^\top$, que borra por completo la componente en la dirección de $\mathbf{k}_t$ antes de escribir $\mathbf{v}_t \mathbf{k}_t^\top$.

<!--en:e62cd025-->
- $\beta_t = 2$: reflexión de Householder $\mathbf{I} - 2\mathbf{k}_t \mathbf{k}_t^\top$ (valor propio $-1$), que invierte el signo de la componente en la dirección de $\mathbf{k}_t$.

<!--en:c79aec36-->
![La transición $\mathbf{I} - \beta\mathbf{k}\mathbf{k}^\top$ actúa sobre un vector $\mathbf{s}$ del plano que generan una clave unitaria $\mathbf{k}$ y una dirección ortogonal a ella. La componente en la dirección de $\mathbf{k}$ se multiplica por $1 - \beta$. Se conserva con $\beta = 0$, se reduce a la mitad con $\beta = 0.5$, se anula con $\beta = 1$ y cambia de signo con $\beta = 2$. La componente ortogonal se conserva.](../img/mdl-modernrnn-delta-geometry.svg)

<!--en:aec4f32b-->
Del valor propio $1 - \beta_t\|\mathbf{k}_t\|^2$ se deducen dos consecuencias:

<!--en:bcc7b4af-->
1. **Las claves de norma unitaria evitan la inestabilidad:** Con $\|\mathbf{k}_t\| = 1$ y $\beta_t \in [0, 2]$, todos los valores propios de la transición pertenecen al intervalo $[-1, 1]$. Por tanto, la evolución homogénea del estado de la memoria nunca produce un crecimiento geométrico sin límite.

<!--en:cbc20745-->
2. **Los valores propios negativos permiten contar módulo 2 (paridad):** Cuando $\beta_t \in [0, 1]$, todos los valores propios de la transición son no negativos. Con esta restricción y con precisión finita, no se puede seguir la paridad en secuencias de longitud arbitraria :cite:`Grazzi.Siems.Franke.ea.2025`. Si ampliamos el intervalo de $\beta_t$ hasta $2$, son posibles las reflexiones (valor propio $-1$). Cada token que se cuenta hace alternar el estado almacenado. Así se calcula la paridad exacta para cualquier longitud. En la :numref:`subsec_dn-state-tracking` comprobamos si una capa entrenada encuentra esta solución.

<!--en:c0e1690e-->
### El costo de la corrección

<!--en:1d613e91-->
Con claves ortonormales, $\beta_t = 1$ borra el valor obsoleto de una clave reasignada sin afectar a las demás. ¿Qué ocurre cuando $n > d_k$ o cuando las claves son vectores unitarios aleatorios? En estos casos, dos claves distintas $\mathbf{k}_i$ y $\mathbf{k}_t$ pueden tener un solapamiento $\mathbf{k}_t^\top \mathbf{k}_i$ distinto de cero. Con esa intensidad de escritura, cada paso posterior de la regla delta en la dirección de $\mathbf{k}_t$ elimina por proyección la componente en la dirección de $\mathbf{k}_t$ de la contribución $\mathbf{v}_i \mathbf{k}_i^\top$. En ese paso, la señal que se lee con la clave $i$ se multiplica por $1 - (\mathbf{k}_t^\top \mathbf{k}_i)^2 \approx 1 - 1/d_k$, donde la aproximación corresponde al caso de claves unitarias aleatorias independientes. Por tanto, tras $m$ escrituras aleatorias posteriores, en promedio solo queda una fracción $(1 - 1/d_k)^m \approx e^{-m/d_k}$ de la señal de un par antiguo.

<!--en:7e6fe857-->
Para ver cuándo ayuda el borrado selectivo y cuándo perjudica, `delta_rule(beta)` implementa las escrituras en línea con la regla delta. Con `correction_cost` medimos tanto el error cuadrático de lectura como la exactitud de recuperación por vecino más cercano. Fijamos la anchura en $d = 64$ y variamos el número de rondas de escritura y la correlación entre las claves:

<!--en:1441e30b-->
Comparamos cuatro reglas de memoria (`additive`, `delta, β = 1`, `delta, β = 0.5` y `least squares`). La última ajusta la memoria por mínimos cuadrados una vez disponibles todos los pares. Para ello, `np.linalg.lstsq` minimiza $\sum_{s} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ sobre todos los pares a la vez. Estudiamos tres casos: (1) 8 claves ortonormales que se escriben 4 veces cada una, (2) $n \in \{32, 64, 128, 256\}$ claves unitarias aleatorias independientes que se escriben una sola vez y (3) 64 claves correlacionadas ($\rho = 0.5$) que también se escriben una sola vez:

<!--en:d27535cd-->
La tabla muestra las ventajas y los costos de la proyección en línea:

<!--en:9033da41-->
- **Reasignación de claves (`8 orthonormal keys, 4 writes`):** La regla `delta` alcanza una exactitud de recuperación de $1.00$ tanto con $\beta = 1$ como con $\beta = 0.5$ (errores cuadráticos de $0.00$ y $0.33$, respectivamente). Tanto `additive` como `least squares` sin ponderación dan el mismo peso a los 4 valores asignados a cada clave. La primera regla los suma y la segunda los promedia. Ambas alcanzan solo una exactitud de recuperación de $0.28$.

<!--en:359c6209-->
- **Claves correlacionadas (`64 keys, ρ = 0.5`):** Como todas las claves comparten una dirección, `additive` acumula en esa componente la contribución de cada valor (error cuadrático de $5.82$ y exactitud de recuperación de $0.54$). En cambio, `delta` resta la predicción en la dirección compartida antes de escribir (exactitud de recuperación de $0.77$ con $\beta = 1$ y de $0.89$ con $\beta = 0.5$).

<!--en:ed75b2fa-->
- **Más claves independientes que dimensiones (`128 keys`, `256 keys`):** El error cuadrático de `delta, β = 1` es menor que el de `additive` ($1.06$ frente a $1.99$ con $n = 128$), pero la exactitud de recuperación por vecino más cercano también es *menor* ($0.53$ frente a $0.96$). ¿Por qué? Al acercar las lecturas de los pares más antiguos a $\mathbf{0}$, el error cuadrático se acerca a $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$. Al mismo tiempo, la señal de esos pares se debilita respecto a la de los más recientes. Con un tamaño de paso menor, $\beta = 0.5$, se obtiene tanto un error cuadrático menor ($0.67$) como una exactitud de recuperación mucho mayor ($0.82$). De ahí la conveniencia de usar $\beta_t$ como puerta dependiente de la entrada. Así, la red puede usar $\beta_t \approx 1$ para sobrescribir el valor de una clave reasignada y un $\beta_t$ menor cuando acumula información.

<!--en:e86329ae-->
## Gated DeltaNet

<!--en:8fbf6ef5-->
### Decaimiento y corrección

<!--en:dfe58852-->
Como la regla delta modifica $\mathbf{S}_{t-1}$ solo en la dirección de la clave actual $\mathbf{k}_t$, las componentes ortogonales a las claves recientes nunca decaen por sí solas. *Gated DeltaNet* :cite:`Yang.Kautz.Hatamizadeh.2024` combina un factor de decaimiento escalar dependiente de la entrada $a_t \in (0, 1)$ (para el olvido global) con la actualización direccional de rango uno de la regla delta (para sobrescribir de forma selectiva el valor asociado a la clave):

<!--en:5e0c0ee7-->
Las dos puertas cumplen funciones distintas. Según cómo se combinen sus valores, la capa puede tratar un par nuevo de tres maneras (véase la :numref:`fig_dn-gate-modes`). Con $a_t$ próximo a cero, la capa borra casi todo el contenido previo y conserva el par nuevo. Esa es la respuesta adecuada ante un cambio de tema. Con $a_t \approx 1$ y $\beta_t = 1$, sustituye el valor asociado a la clave actual y apenas altera las lecturas de las claves ortogonales, como en la prueba anterior de reasignación de claves. Con $a_t \approx 1$ y un $\beta_t$ pequeño, la lectura se acerca solo en parte al valor nuevo. Así, varias escrituras con claves similares producen un promedio ponderado en el que también cuentan los valores anteriores.

<!--en:ea903058-->
![Un paso de Gated DeltaNet sobre una memoria de $2 \times 2$ con tres configuraciones de las puertas. Las flechas representan las lecturas en la dirección de la clave actual $\mathbf{k}_t$ (azul) y en la de una clave ortogonal (morado), antes del paso (líneas discontinuas) y después (líneas continuas). Un factor de decaimiento $a_t$ próximo a cero atenúa casi por completo el contenido previo de la memoria y deja el par nuevo. Con $a_t \approx 1$, una intensidad de escritura $\beta_t = 1$ sustituye el valor asociado a $\mathbf{k}_t$ por $\mathbf{v}_t$ y apenas altera la lectura de la otra clave. Con un $\beta_t$ pequeño, la lectura se acerca solo en parte a $\mathbf{v}_t$.](../img/mdl-modernrnn-gated-delta-modes.svg)

<!--en:5dbd7fcc-->
### Cálculo por segmentos

<!--en:1e26dab2-->
La transición $a_t(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ es una matriz de $d_k \times d_k$. Por tanto, un barrido directo token a token multiplicaría matrices de $d_k \times d_k$ con un costo de $O(T d_k^3)$. :citet:`Yang.Wang.Zhang.ea.2024` mostraron cómo evaluar la :eqref:`eq_dn-gated` por segmentos de tamaño $m$ mediante la *representación WY*. Reescribamos la :eqref:`eq_dn-gated` como una actualización aditiva con decaimiento $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$, con *valor corregido efectivo* $\mathbf{u}_t = \beta_t(\mathbf{v}_t - a_t \mathbf{S}_{t-1}\mathbf{k}_t)$. En un segmento de longitud $m$ con estado inicial $\mathbf{S}_0$, al desarrollar la recurrencia obtenemos $a_t \mathbf{S}_{t-1}\mathbf{k}_t = \gamma_t \mathbf{S}_0 \mathbf{k}_t + \sum_{s < t} L_{ts}(\mathbf{k}_s^\top \mathbf{k}_t)\mathbf{u}_s$, donde $L_{ts} = \prod_{r=s+1}^t a_r$ y $\gamma_t = \prod_{r=1}^t a_r$. De aquí resulta un sistema lineal triangular inferior de $m \times m$ con unos en la diagonal para los valores corregidos $\mathbf{u}_1, \ldots, \mathbf{u}_m$ del segmento:

<!--en:03c87c24-->
Como el miembro derecho es una función afín de $\mathbf{S}_0$, `delta_rule_writes` resuelve el sistema triangular inferior de $m \times m$ con unos en la diagonal y matriz $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$. El cálculo se hace en paralelo en todos los segmentos y cabezas. Para los dos miembros derechos se obtienen las soluciones $\mathbf{W} = \mathbf{M}^{-1}(\boldsymbol{\beta} \odot \mathbf{V})$ y $\mathbf{Z} = \mathbf{M}^{-1}((\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K})$. Así podemos calcular $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ una vez conocido $\mathbf{S}_0$.

<!--en:38c5a861-->
Sustituimos $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ en la expresión del estado final del segmento, $\mathbf{S}_m = \gamma_m \mathbf{S}_0 + \mathbf{U}^\top \mathbf{D}\mathbf{K}$, donde $\mathbf{D}$ es la matriz diagonal de los factores de decaimiento acumulados desde cada posición hasta el final del segmento. Así expresamos la transición de estado mediante una recurrencia matricial afín entre los $T / m$ segmentos:

<!--en:82ede4ce-->
El barrido de $(\mathbf{A}, \mathbf{W}^\top \mathbf{D}\mathbf{K})$ a lo largo de los $T / m$ segmentos requiere solo $(T/m) d_k^3$ operaciones. Este costo es del mismo orden que el de los productos matriciales dentro de los segmentos, $O(T d_k^2)$, cuando $m \approx d_k$. Después calculamos $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ y obtenemos todas las salidas $\mathbf{Y}$ mediante productos matriciales por lotes.

<!--en:90e5770f-->
Para comprobar `chunked_delta_rule`, implementamos primero una versión secuencial de referencia, `delta_rule_recurrent`, que procesa un token a la vez:

<!--en:1e07fc2a-->
Comparamos ahora `chunked_delta_rule` con tamaños de segmento $m \in \{16, 64\}$ y `delta_rule_recurrent` en una secuencia aleatoria de longitud $T = 256$ con claves normalizadas a norma uno:

<!--en:1a831ded-->
El algoritmo por segmentos reproduce los resultados de la recurrencia token a token con un error relativo de $\sim 10^{-7}$.

<!--en:2cdc020d-->
### La capa

<!--en:f9495a07-->
`GatedDeltaNet` es una subclase de `d2l.GatedLinearAttention` (véase la :numref:`sec_matrix-state`). Solo añade la proyección `W_beta` que calcula la intensidad de escritura ($\beta_{t,h} = \sigma(\mathbf{w}_{\beta,h}^\top \mathbf{x}_t + b_{\beta,h}) \in (0, 1)$ por cabeza) y redefine `memory` para llamar a `chunked_delta_rule`. Los demás componentes son idénticos: la convolución causal de anchura 4, las consultas y claves normalizadas con la norma $\ell_2$, el decaimiento escalar por cabeza, la normalización RMS por cabeza y la puerta de salida SiLU.

<!--en:08491a83-->
### Reasignación de claves

<!--en:b55ef495-->
¿Puede una capa `GatedDeltaNet` entrenada sobrescribir el valor de una clave reasignada cuando a `GatedLinearAttention` le cuesta hacerlo? Probamos un `SeqLM` de un solo bloque ($d = 64$, 4 cabezas de dimensión 16 y escalas temporales iniciales de decaimiento $[256, 2048]$) en la tarea `d2l.associative_recall`. Elegimos 16 claves de entre 128 y tomamos los valores de un conjunto de 16. A 8 de las 16 claves les asignamos un nuevo valor apenas 2 escrituras después de la asignación inicial (`num_rebound=8, gap=2`). Con un intervalo tan corto, ambas asignaciones tienen casi la misma antigüedad. Por eso, el decaimiento global difícilmente distingue el valor nuevo del anterior sin atenuar también la información de las claves escritas una sola vez. (Usamos un solo bloque porque un modelo aditivo de dos bloques puede aproximar un paso de la regla delta al combinar ambos bloques. Véase el ejercicio :exref:`ex_dn-rebinding`.)

<!--en:5a3d9dae-->
Usamos `recall_by_kind` para medir por separado la exactitud de recuperación para las claves reasignadas (`rebound`) y para las escritas una sola vez (`~rebound`). Entrenamos `GatedLinearAttention` y `GatedDeltaNet` en la tarea de reasignación de claves con 16 pares, con dos semillas aleatorias por modelo:

<!--en:f35b0ad3-->
Al añadir el cabezal `W_beta` de 260 parámetros, la exactitud de recuperación para las claves reasignadas sube de aproximadamente $0.9$ (`gated linear attention`) a $0.96$ o más (`Gated DeltaNet`). La diferencia con la exactitud de recuperación para las claves escritas una sola vez queda en unos $2$ puntos porcentuales o menos.

<!--en:7df486a6-->
### Seguimiento del estado

<!--en:74e16226-->
En todos los experimentos anteriores, la memoria debía almacenar algo y devolverlo más tarde. Otra tarea es *seguir* un estado que puede cambiar con cada token. Por ejemplo, ¿bajo qué vaso está la bola después de varios intercambios? ¿Sigue abierta una cita entre comillas? En el caso más sencillo, ¿es impar o par el número de unos leídos hasta ahora? Para representar la paridad basta un solo bit de estado. Un 1 lo invierte y un 0 lo deja como está. No hace falta conservar ningún dato durante mucho tiempo, pero hay que leer todos los bits. Si se omite un solo uno, se invierte la paridad en todas las respuestas posteriores.

<!--en:5c22d934-->
Una GRU resuelve esta tarea como lo haría un programa. Sus puertas tienen acceso al estado anterior $\mathbf{h}_{t-1}$, de modo que en un solo paso puede aplicar la regla «invertir el bit si la entrada es 1». Las recurrencias lineales de este capítulo prescinden de la dependencia del estado para poder entrenarse en paralelo. Sus factores de decaimiento y sus escrituras dependen solo de la entrada (véase la :numref:`sec_linear-recurrence`). Para invertir un bit almacenado, una recurrencia de este tipo tiene que multiplicar una coordenada del estado por un número negativo. El factor de decaimiento $\mathbf{z}_t \in (0, 1)$ de una minGRU puede reducir la magnitud de una coordenada y siempre conserva su signo. La regla delta tiene la misma limitación cuando la intensidad de escritura viene dada por una sigmoide, porque entonces la transición de la :eqref:`eq_dn-transition` tiene un valor propio $1 - \beta_t \in (0, 1)$ en la dirección de la clave. Con $\beta_t \in (0, 2)$, el valor propio puede acercarse tanto como se quiera a $-1$. Supongamos que, cada vez que lee un 1, una capa escribe un valor $\mathbf{v}$ con $\beta_t = 2$ asociado a una clave unitaria fija $\mathbf{k}$. Con cada 0, la capa deja la memoria intacta. Con cada 1, la lectura cambia según $\mathbf{S}_t\mathbf{k} = 2\mathbf{v} - \mathbf{S}_{t-1}\mathbf{k}$. Si la memoria empieza vacía, la lectura alterna entre $2\mathbf{v}$ y $\mathbf{0}$ e indica así la paridad.

<!--en:1841b126-->
Esta solución existe, pero ¿se descubre durante el entrenamiento? Entrenamos un `d2l.SeqLM` de dos bloques y anchura 64, con la misma profundidad que usan :citet:`Grazzi.Siems.Franke.ea.2025` para esta tarea. Usamos cadenas aleatorias de 64 bits para que el modelo devuelva en cada paso la paridad de los bits leídos hasta entonces. Después lo probamos con cadenas de 256 bits. Así distinguimos un modelo que aprendió la regla de otro que solo se ajustó a las longitudes del entrenamiento. Comparamos cuatro mezcladores de secuencias: una GRU, una minGRU, `GatedDeltaNet` y `GatedDeltaNetReflect`. La única diferencia entre las dos últimas capas es que la última multiplica por dos la salida de la sigmoide que determina la intensidad de escritura. Si el razonamiento anterior es correcto, la GRU y la capa con $\beta_t \in (0, 2)$ deberían acertar en todas las posiciones, incluso más allá de la longitud de entrenamiento. La minGRU y la regla delta con sigmoide deberían fallar. En cadenas más largas que las del entrenamiento, su exactitud debería caer al nivel del azar, $0.5$.

<!--en:504dc123-->
Entrenamos dos veces cada mezclador y presentamos la exactitud para dos intervalos de posiciones: de la 1 a la 64, que se vieron durante el entrenamiento, y de la 65 a la 256, que solo aparecen en la prueba:

<!--en:89905f1c-->
En ambas ejecuciones, la GRU acierta en todas las posiciones, tanto dentro de la longitud de entrenamiento como más allá. La minGRU y la regla delta con sigmoide cometen errores. En las primeras 64 posiciones, ambas superan el nivel del azar. La exactitud de la minGRU está un poco por encima de $0.5$ y la de Gated DeltaNet se sitúa aproximadamente entre $0.75$ y $0.8$. Sin embargo, ninguna aprendió la regla. Más allá de la posición 64, ambas aciertan con una frecuencia de $0.50$, como al lanzar una moneda. Duplicar la intensidad de escritura cambia el resultado. `GatedDeltaNetReflect` alcanza una exactitud de $1.00$ dentro de la longitud de entrenamiento y la mantiene hasta los 256 bits. Las dos ejecuciones reflejan el comportamiento habitual. En unas cincuenta ejecuciones adicionales, el modelo generalizó de esta manera en todas salvo una. Incluso en esa ejecución, alcanzó una exactitud cercana a $0.9$ más allá de la posición 64. Por tanto, la linealidad es compatible con el seguimiento del estado. Las recurrencias lineales prescinden de las actualizaciones que dependen del estado. En esas condiciones, la capacidad de una memoria matricial para seguir un estado depende del intervalo de valores propios de su matriz de transición. La minGRU carece tanto de un valor propio negativo como de una puerta con acceso al estado. Un segundo bloque tampoco aporta el signo que falta y el modelo falla.

<!--en:c4603589-->
Sin embargo, la reflexión es sensible a la intensidad de escritura. Al duplicar la salida de la sigmoide, solo nos acercamos a $\beta_t = 2$, por lo que cada inversión atenúa un poco la señal del bit almacenado. Si al terminar el entrenamiento la intensidad queda por debajo de 2, el modelo pierde exactitud en cadenas largas (ejercicio :exref:`ex_dn-parity`). Las tareas de seguimiento del estado más difíciles, como seguir la posición de varios vasos a medida que se intercambian, requieren más de una reflexión por token.

<!--en:31afd808-->
## La memoria como regresión

<!--en:e4d09b7e-->
Podemos interpretar todas las memorias matriciales de este capítulo y la atención softmax como métodos de regresión. En todos estos métodos, a medida que se lee la secuencia, se ajusta un predictor que toma como entrada las claves $\mathbf{K}_t \in \mathbb{R}^{t \times d_k}$ y predice los valores $\mathbf{V}_t \in \mathbb{R}^{t \times d_v}$ :cite:`Wang.Shi.Fox.2025`. En la regresión lineal por mínimos cuadrados, el minimizador exacto de $\sum_{s \le t} \|\mathbf{S}\mathbf{k}_s - \mathbf{v}_s\|^2$ es:

<!--en:4251c516-->
donde se sustituye $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$ por la pseudoinversa de la matriz de Gram cuando $t < d_k$. Examinemos los dos factores de la :eqref:`eq_dn-least-squares` (véase la :numref:`tab_dn-regression`):

<!--en:7943d2dd-->
- La **atención lineal** conserva solo el primer factor, el momento cruzado sin normalizar $\mathbf{V}_t^\top \mathbf{K}_t = \sum_{s \le t} \mathbf{v}_s \mathbf{k}_s^\top$. Omite la inversa de la matriz de Gram $(\mathbf{K}_t^\top \mathbf{K}_t)^{-1}$, que elimina la correlación entre claves solapadas.

<!--en:af53bcef-->
- **La regla delta** da un paso de gradiente estocástico en línea por token hacia la solución de la :eqref:`eq_dn-least-squares`. Por su parte, **Gated DeltaNet** aplica decaimiento de pesos (en inglés, weight decay) antes de cada paso ($a_t < 1$). Si sustituimos el paso de gradiente explícito por el paso proximal implícito $\arg\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$, obtenemos el tamaño de paso normalizado $\beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$ de Longhorn :cite:`Liu.Wang.Wu.ea.2024` (ejercicio :exref:`ex_dn-implicit`). Si conservamos explícitamente $(\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$, obtenemos el método de mínimos cuadrados recursivos (en inglés, recursive least squares) (ejercicio :exref:`ex_dn-rls`).

<!--en:83f55fe6-->
- La **atención softmax** aplica en cada consulta el método de Nadaraya-Watson a todos los pares almacenados. Se trata de una regresión *no paramétrica* con función núcleo (en inglés, kernel regression, véase la :numref:`sec_attention-pooling`). Así evita la compresión paramétrica a costa de una caché KV de tamaño $O(t)$.

<!--en:ab92c337-->
También podemos actualizar el ajuste exacto par a par. Cada par añade a $\mathbf{K}_t^\top \mathbf{K}_t$ el término de rango uno $\mathbf{k}_t\mathbf{k}_t^\top$. Por eso, con la fórmula de Sherman-Morrison (véase la :numref:`subsec_mdl-block-matrices`) podemos actualizar la inversa sin volver a invertir la matriz. Este es el método de mínimos cuadrados recursivos. Además de la memoria, conserva un segundo estado matricial de $d_k \times d_k$ (ejercicio :exref:`ex_dn-rls`).

<!--en:c87f7ae0-->
:Las memorias como regresiones sobre los pares leídos hasta el momento.

<!--en:99d76f8d-->
| Memoria | Qué ajusta | Cómo | Estado |

<!--en:e898c6e8-->
| Atención softmax | media de todos los valores ponderada por la función núcleo | en cada consulta | todos los pares |

<!--en:496a3722-->
| Atención lineal | $\mathbf{V}^\top\mathbf{K}$, mínimos cuadrados sin corregir la correlación entre claves | una suma por par | $d_v \times d_k$ |

<!--en:bb77d212-->
| Atención lineal con compuertas | el mismo ajuste, con mayor peso para los pares recientes | una suma por par | $d_v \times d_k$ |

<!--en:1e980258-->
| Regla delta | ajuste aproximado por mínimos cuadrados | un paso de gradiente por par | $d_v \times d_k$ |

<!--en:c5cb210f-->
| Gated DeltaNet | ajuste aproximado por mínimos cuadrados con decaimiento de pesos | un paso de gradiente por par | $d_v \times d_k$ |

<!--en:de31b8ab-->
En todas estas arquitecturas se aprende en dos escalas temporales. Durante la pasada hacia adelante, los *pesos rápidos* (en inglés, fast weights) del estado $\mathbf{S}_t$ se ajustan a las asociaciones entre claves y valores del contexto actual. Los *pesos lentos* (en inglés, slow weights) de la red ($\mathbf{W}_{qkv}, \mathbf{W}_a, \mathbf{W}_\beta, \ldots$) se entrenan por retropropagación con múltiples secuencias para producir claves, valores, consultas y tamaños de paso que hagan eficaz ese ajuste en línea. Sin embargo, incluso con una regla de escritura óptima, una matriz de $d_v \times d_k$ tiene un rango finito y solo puede almacenar un número finito de bits. En la :numref:`sec_hybrids` medimos ese límite y mostramos cómo se puede superar al intercalar una pequeña proporción de capas de atención completa.

<!--en:30ac03ff-->
## Resumen

<!--en:644547ce-->
Como las memorias matriciales aditivas superponen todas las escrituras para una misma clave, al consultar una clave reasignada se obtiene la suma de los valores anteriores y el nuevo. Antes de escribir, la regla delta lee la predicción actual $\mathbf{S}_{t-1}\mathbf{k}_t$ y añade solo la corrección del error $\beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$. Esto equivale a dar un paso de descenso de gradiente en línea sobre $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$. La transición $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ contrae la memoria de forma selectiva en la dirección de $\mathbf{k}_t$. El borrado selectivo supera a las escrituras aditivas cuando se reasignan claves o cuando estas están correlacionadas. Sin embargo, un borrado intenso ($\beta_t = 1$) puede debilitar las señales anteriores cuando se solapan muchas claves aleatorias. `GatedDeltaNet` combina una intensidad de escritura $\beta_t$ dependiente de la entrada con un factor de decaimiento escalar $a_t$ por cabeza. Evalúa la recurrencia en paralelo por segmentos mediante la resolución de un sistema triangular inferior (`delta_rule_writes`) y un barrido entre segmentos (`chunked_delta_rule`). Así recupera de forma fiable los valores de las claves reasignadas en la tarea de recuperación asociativa.

<!--en:2294243a-->
## Ejercicios

<!--en:abdd1c3b-->
1. **El orden no importa.** Demuestre que el estado de la memoria aditiva tras una secuencia de escrituras no depende del orden en que se efectúen. Deduzca que, a partir de la memoria aditiva por sí sola, ninguna regla de lectura, por ingeniosa que sea, puede determinar cuál de los $R$ valores asociados a una misma clave se escribió en último lugar. Calcule la exactitud de recuperación que alcanza la mejor regla cuando los $R$ valores son distintos. Si el diccionario de códigos pasa de 32 a 1024 valores, ¿cómo cambia la exactitud de recuperación medida tras ocho escrituras? ¿Por qué?
   :exlabel:`ex_dn-order`

<!--en:00fc44cb-->
1. [code] **Decaimiento en lugar de corrección.** Incorpore un factor de decaimiento constante a la escritura aditiva de `overwrite_recall` para obtener $\mathbf{S} \leftarrow a\mathbf{S} +
   \mathbf{v}\mathbf{k}^\top$.
    1. Para $R = 2, 4, 8$, encuentre el mayor factor de decaimiento $a$ con el que se recupera el valor más reciente al menos el 95 % de las veces. ¿Por qué depende la respuesta del número de escrituras que separan dos escrituras de la misma clave? ¿Por qué un factor menor nunca perjudica la recuperación en esta prueba?
    1. Sustituya ahora las claves ortonormales por 16 claves unitarias aleatorias de dimensión 64. Reescriba 8 de ellas $R$ veces como antes y escriba las otras 8 una sola vez al principio. Al final, mida la exactitud de recuperación para cada tipo de clave. ¿Qué regla de escritura funciona bien para ambos tipos?
   :exlabel:`ex_dn-decay`

<!--en:e3c84f91-->
1. **El paso implícito.** Demuestre que el minimizador de $\tfrac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 +
   \tfrac{\beta}{2}\|\mathbf{S}\mathbf{k} - \mathbf{v}\|^2$ es $\mathbf{S}_{t-1} - \frac{\beta}{1 + \beta\|\mathbf{k}\|^2}
   (\mathbf{S}_{t-1}\mathbf{k} - \mathbf{v})\mathbf{k}^\top$. (Como pista, iguale el gradiente a cero y multiplique el resultado por $\mathbf{k}$ para hallar primero $\mathbf{S}\mathbf{k}$). Indique los valores propios de la transición y demuestre que el paso recupera el nuevo par de forma exacta solo en el límite $\beta \to \infty$.
   :exlabel:`ex_dn-implicit`

<!--en:8eea3d19-->
1. [code] **Mínimos cuadrados recursivos.** El ajuste por mínimos cuadrados regularizados se aproxima a la solución de la :eqref:`eq_dn-least-squares` cuando $\lambda \to 0$. Se puede actualizar el ajuste con cada nuevo par si la memoria conserva también $\mathbf{P}_t =
   (\mathbf{K}_t^\top \mathbf{K}_t + \lambda\mathbf{I})^{-1}$.
    1. Use la fórmula de Sherman-Morrison de la :numref:`subsec_mdl-block-matrices` para deducir cómo se actualizan $\mathbf{P}_t$ y $\mathbf{S}_t$ al incorporar un nuevo par. Demuestre que la actualización de $\mathbf{S}_t$ es una regla delta que escribe en la dirección de $\mathbf{P}_t\mathbf{k}_t$ en lugar de la de $\mathbf{k}_t$. ¿Cuántos números almacena ahora el estado, frente a los $d_v d_k$ de la regla delta?
    1. Implemente el método y compárelo con la regla delta en la prueba de sobrescritura. Si los mínimos cuadrados recursivos dan el mejor ajuste al conjunto de todos los pares, ¿por qué recuperan tan mal el valor más reciente? ¿Cómo se podría corregir este problema?
   :exlabel:`ex_dn-rls`

<!--en:78302446-->
1. [code] **Paridad.** ● En `GatedDeltaNet`, una sigmoide determina la intensidad de escritura, por lo que el valor propio $1 - \beta_t$ de la transición en la dirección de la clave pertenece a $(0, 1)$. Con $2\sigma(\cdot)$ en lugar de $\sigma(\cdot)$, el valor propio pertenece a $(-1, 1)$.
    1. Aun así, una capa entrenada solo puede aproximarse a $\beta_t = 2$. En la construcción de la :numref:`subsec_dn-state-tracking` para calcular la paridad, use $\beta = 2 - \epsilon$ para cada token que se cuenta. Demuestre que, tras contar $n$ tokens, la lectura es $\big(1 - (\epsilon - 1)^n\big)\mathbf{v}$. ¿A qué ritmo disminuye la diferencia entre la lectura tras un recuento impar y la lectura tras un recuento par? Para $\epsilon = 0.01$, ¿cuántos tokens hay que contar para que esa diferencia caiga por debajo del 1 % de $\|\mathbf{v}\|$? ¿Qué implica esto al leer el estado con precisión finita?
    1. En la :numref:`subsec_dn-state-tracking` se probaron los modelos con cadenas que cuadruplicaban la longitud de las de entrenamiento. Vuelva a entrenar `Gated DeltaNet, 2σ` y pruébelo con cadenas de 1024 y de 4096 bits. ¿A partir de qué longitud empieza a disminuir la exactitud? ¿Concuerda esa longitud con su respuesta a la primera parte?
   :exlabel:`ex_dn-parity`

<!--en:23506d47-->
1. [code] **Otras formas de tratar la reasignación de claves.** En el experimento de reasignación de claves se fijaron tres condiciones para que solo la regla de escritura pudiera corregir un valor. Flexibilice una condición a la vez y explique cada resultado.
    1. Desactive el decaimiento de la atención lineal con compuertas. Para ello, redefina el método `decays`, que devuelve $\log a_t$, para que devuelva ceros con la misma forma. Así se cumple $a_t = 1$ en cada paso. Vuelva a entrenar el modelo. ¿Cómo cambia la exactitud de recuperación para las claves reescritas y para las que se escribieron una sola vez?
    1. Restablezca el decaimiento y permita que cada reescritura ocurra en cualquier posición posterior a la primera escritura (`gap=None` en `task`). ¿Se reduce la diferencia entre las dos capas? Explique el resultado a partir de la antigüedad de los dos valores.
    1. Entrene ambas capas con dos bloques en lugar de uno. ¿Cómo pueden dos capas aditivas corregir juntas un valor?
   :exlabel:`ex_dn-rebinding`

<!--en:e74aae10-->
[Discusiones](https://d2l.discourse.group/t/36784)

<!--en:6f6e76f7-->
La regla delta y Gated DeltaNet<br>**corrección del error por lectura previa · geometría de la proyección ortogonal y la reflexión de Householder · cálculo por segmentos mediante sistemas triangulares en forma WY · memoria como regresión en línea**

<!--en:149202ac-->
::: {.slide title="Por qué fallan las memorias matriciales aditivas al reasignar claves"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:6ba14efa-->
En los programas y los relatos, el estado cambia continuamente. Un programa pasa de `rate = 0.05` $\to$ `rate = 0.07` y un personaje puede pasar de París a Roma. Si se escribe una clave unitaria $\mathbf{k}$ un total de $R$ veces con los valores $\mathbf{v}^{(1)}, \ldots, \mathbf{v}^{(R)}$, la memoria aditiva devuelve la suma sin ponderar de esos valores:

<!--en:cb551021-->
Se prueban $8$ claves ortonormales en $\mathbb{R}^{64}$ (sin interferencia entre claves). Cada clave se escribe $R \in \{1, 2, 4, 8\}$ veces:

<!--en:aa850fde-->
Aunque el número de dimensiones es $8\times$ el de claves, la exactitud de recuperación del último valor con escrituras aditivas cae al nivel del azar ($0.51$) con $R = 2$ y baja a $0.21$ con $R = 8$. El decaimiento global $a_t < 1$ atenúa los valores antiguos a costa de atenuar indiscriminadamente *todas* las claves.

<!--en:046c7199-->
::: {.slide title="La regla delta: un paso de gradiente en línea sobre la pérdida de recuperación"}

<!--en:f42cfda6-->
[Lectura antes de la escritura]{.kicker}

<!--en:6c14dae3-->
- **Lectura antes de la escritura:** Primero se lee la predicción $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}\mathbf{k}_t$ y luego se escribe la corrección $\beta_t(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$, proporcional al residuo.

<!--en:6002e646-->
- **Sustitución exacta con $\beta_t = 1$:** Si $\|\mathbf{k}_t\| = 1$, se obtiene $\mathbf{S}_t \mathbf{k}_t = \mathbf{v}_t$ en un solo paso.

<!--en:e1d289da-->
::: {.slide title="Geometría de la proyección en la matriz de transición de la regla delta"}

<!--en:7e4ea30e-->
[Borrado direccional]{.kicker}

<!--en:30cb410d-->
Al sacar $\mathbf{S}_{t-1}$ como factor común en la actualización delta, se obtiene la matriz de transición que multiplica al estado por la derecha:

<!--en:12dd69bc-->
Para una clave unitaria ($\|\mathbf{k}_t\| = 1$), la matriz $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ tiene valor propio **$1$** en el subespacio de dimensión $(d_k - 1)$ ortogonal a la clave, $\mathbf{k}_t^\perp$, y valor propio **$1 - \beta_t$** en la dirección de $\mathbf{k}_t$:

<!--en:1e237e32-->
- **$\beta_t = 0$:** Identidad $\mathbf{I}$ (la memoria se conserva intacta)

<!--en:c73bdf92-->
- **$\beta_t \in (0, 1)$:** Contracción parcial en la dirección de $\mathbf{k}_t$

<!--en:c91fd284-->
- **$\beta_t = 1$:** Proyección ortogonal $\mathbf{I} - \mathbf{k}_t\mathbf{k}_t^\top$ (borra por completo la componente en la dirección de $\mathbf{k}_t$ antes de escribir $\mathbf{v}_t \mathbf{k}_t^\top$)

<!--en:37a8eb53-->
- **$\beta_t = 2$:** Reflexión de Householder $\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ (valor propio $-1$, que invierte el signo de la componente en la dirección de $\mathbf{k}_t$)

<!--en:c8f2b5b0-->
::: {.slide title="Estabilidad con claves unitarias y cálculo de la paridad mediante reflexiones de Householder"}

<!--en:add1fec0-->
[Propiedades espectrales]{.kicker}

<!--en:560229c2-->
- **Estabilidad con la norma $\ell_2$ acotada:** En la dirección de $\mathbf{k}_t$, el valor propio $\lambda_{\mathbf{k}} = 1 - \beta_t\|\mathbf{k}_t\|^2$ queda en $[-1, 1]$ para todo $\beta_t \in [0, 2]$ si la clave tiene norma unitaria ($\|\mathbf{k}_t\| = 1$) o menor.

<!--en:c175820e-->
- **Los valores propios negativos permiten calcular la paridad:** Con el solo decaimiento positivo $a_t > 0$ no se puede contar módulo $2$. Con $\beta_t = 2$ y sin decaimiento global, la reflexión de Householder ($\lambda_{\mathbf{k}} = -1$) hace alternar la lectura ($\mathbf{0} \leftrightarrow 2\mathbf{v}$).

<!--en:37abad06-->
::: {.slide title="La pérdida de señal como costo oculto de la corrección"}

<!--en:c035ecef-->
[Muchas claves aleatorias en un espacio de dimensión fija]{.kicker}

<!--en:047642b0-->
- **Contracción colateral:** Para cada clave unitaria aleatoria posterior $\mathbf{k}_s$, el valor esperado del cuadrado de su producto escalar con $\mathbf{k}_i$ es $1/d_k$. En promedio, cada paso multiplica la señal almacenada de $\mathbf{v}_i$ por $1 - 1/d_k$.

<!--en:3068966a-->
- **Decaimiento al acumular claves:** Tras $m = 2d_k$ escrituras aleatorias con $\beta = 1$, la señal de los primeros pares conserva en promedio una fracción $e^{-2} \approx 13.5\%$ de su magnitud inicial.

<!--en:d926a87d-->
::: {.slide title="Comparación de cuatro reglas de escritura en tres regímenes" layout="code"}

<!--en:b8ef1134-->
[Regla aditiva, regla delta y mínimos cuadrados]{.kicker}

<!--en:c4fb8137-->
Se comparan `additive`, `delta, β = 1`, `delta, β = 0.5` y el ajuste por mínimos cuadrados `least squares`. Este último ajusta todos los pares a la vez, una vez disponibles ($\mathbf{S}^\star = \mathbf{V}^\top \mathbf{K}(\mathbf{K}^\top \mathbf{K})^+$). La anchura es $d = 64$.

<!--en:f14e0e5a-->
::: {.slide title="Cuándo conviene el borrado selectivo y por qué se debe aprender βt"}

<!--en:2cc16424-->
[Interpretación de la tabla de reglas de escritura]{.kicker}

<!--en:ab32d595-->
El benchmark distingue tres casos que justifican aprender una puerta dependiente de la entrada $\beta_t \in (0, 1)$:

<!--en:ff529376-->
1. **Reasignación de claves (`8 orthonormal keys, 4 writes`):** Con `delta` ($\beta = 1$ o $0.5$), la **exactitud de recuperación del último valor es de $1.00$**. En cambio, `additive` suma y `least squares` sin ponderación promedia los $4$ valores asociados a cada clave (exactitud de recuperación de $0.28$ en ambos casos).

<!--en:de46967a-->
2. **Claves correlacionadas (`64 keys, ρ = 0.5`):** La regla `additive` acumula en la componente común a las claves la contribución de cada valor (error de $5.82$ y exactitud de recuperación de $0.54$). En cambio, `delta` resta la predicción en esa dirección antes de escribir (exactitud de recuperación de **$0.89$** con $\beta = 0.5$).

<!--en:ba406d64-->
3. **Más claves independientes que dimensiones (`128 keys`, `256 keys`):** Con $n = 128$, `delta, β = 1` tiene *menor* error cuadrático que `additive` ($1.06$ frente a $1.99$), pero una exactitud de recuperación *menor* ($0.53$ frente a $0.96$). Acercar a $\mathbf{0}$ las lecturas de los pares antiguos lleva su error cuadrático hacia $\|\mathbf{0} - \mathbf{v}_j\|^2 = 1$ y debilita la señal de esos pares. Al reducir el tamaño de paso a la mitad ($\beta = 0.5$), la **exactitud de recuperación sube a $0.82$** y el **error cuadrático baja a $0.67$**.

<!--en:2141b3e2-->
::: {.slide title="Gated DeltaNet: decaimiento global y sobrescritura selectiva"}

<!--en:3792beea-->
[Recurrencia de Gated DeltaNet]{.kicker}

<!--en:954507c4-->
- **Tres modos de funcionamiento (Yang et al., 2024):**
  1. **Borrado global ($a_t \to 0$):** Se borra el contenido previo de toda la matriz al cambiar de tema.
  2. **Actualización selectiva de una clave ($a_t \approx 1, \beta_t \to 1$):** Se sobrescribe el valor asociado a $\mathbf{k}_t$ y se conserva la información en $\mathbf{k}_t^\perp$.
  3. **Acumulación gradual ($a_t \approx 1, \beta_t \approx 0.2$):** La escritura asociativa apenas atenúa las señales anteriores.

<!--en:fdc094b9-->
::: {.slide title="Cálculo por segmentos mediante la resolución de un sistema triangular inferior (forma WY)"}

<!--en:39be9e78-->
[Sistema triangular de cada segmento]{.kicker}

<!--en:5ced0d7e-->
- **Representación WY:** La recurrencia delta se reescribe como $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{u}_t \mathbf{k}_t^\top$ con los valores corregidos $\mathbf{u}_t$.

<!--en:55dac04e-->
- **Resolución en paralelo de sistemas triangulares de $m \times m$:** Para todos los segmentos, se resuelven en paralelo $\mathbf{M}\mathbf{W} = \boldsymbol{\beta} \odot \mathbf{V}$ y $\mathbf{M}\mathbf{Z} = (\boldsymbol{\beta} \odot \boldsymbol{\gamma}) \odot \mathbf{K}$ para obtener $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$.

<!--en:fbc50197-->
::: {.slide title="Barrido matricial entre segmentos y verificación numérica"}

<!--en:eceb3ce9-->
[Algoritmo por segmentos verificado]{.kicker}

<!--en:b8891f38-->
Al sustituir $\mathbf{U} = \mathbf{W} - \mathbf{Z}\mathbf{S}_0^\top$ en la expresión del estado final del segmento, se obtiene una recurrencia matricial afín entre los $T/m$ segmentos:

<!--en:7941f9e5-->
- **Complejidad equilibrada:** Componer las matrices $\mathbf{A}^{(c)}$ de los $T/m$ segmentos cuesta $(T/m)d_k^3$ operaciones de punto flotante. Si el tamaño cumple $m \approx d_k$, el costo es del mismo orden que el de los productos GEMM dentro de los segmentos, $O(T d_k^2)$.

<!--en:a0132ae6-->
::: {.slide title="Implementación de GatedDeltaNet como subclase que sustituye directamente a GLA"}

<!--en:597bc086-->
[Diseño sencillo orientado a objetos]{.kicker}

<!--en:9c8d1db4-->
Como `GatedLinearAttention` (§{sec_matrix-state}) encapsula la recurrencia del estado en `memory(X, Q, K, V, log_a)`, `GatedDeltaNet` solo añade una proyección lineal `W_beta` ($d \to h$) y redefine `memory`:

<!--en:c98a55d1-->
Se heredan sin cambios la convolución causal de anchura 4, las consultas y claves normalizadas con la norma $\ell_2$, la inicialización loguniforme del decaimiento de cada cabeza, RMSNorm por cabeza y la puerta de salida SiLU.

<!--en:383f1923-->
::: {.slide title="Experimento de reasignación de claves: sobrescritura poco después de la primera escritura"}

<!--en:edf40355-->
[Resultados del benchmark de reasignación de claves]{.kicker}

<!--en:c17b2812-->
Se compara un modelo `GatedLinearAttention` de 1 bloque con un modelo `GatedDeltaNet` de 1 bloque ($d = 64$, $4$ cabezas de $16 \times 16$) en una tarea de recuperación asociativa con $16$ pares. A $8$ de las $16$ claves se les asigna un nuevo valor apenas **`gap=2` escrituras después de la asignación inicial**:

<!--en:81718780-->
- **Por qué `gap=2` aísla el efecto de la regla delta:** Si se sobrescribe el valor de una clave apenas $2$ pares después de la primera asignación, ambas asignaciones tienen casi la misma antigüedad. Por eso, el decaimiento global $a_t$ no puede atenuar el valor anterior sin atenuar también los valores de las claves que se escribieron una sola vez antes de ese paso.

<!--en:f18a6bdc-->
- **Sobrescritura fiable:** Al añadir la proyección de $260$ parámetros `W_beta`, la exactitud de recuperación para las claves reasignadas sube a **$0.96$ o más** en todas las ejecuciones. Supera la de `GatedLinearAttention` (aproximadamente $0.9$) y queda a unos $2$ puntos porcentuales o menos de la obtenida para las claves escritas una sola vez.

<!--en:667d2e70-->
::: {.slide title="Por qué se probó 1 bloque: con dos bloques se aproxima un paso de la regla delta"}

<!--en:ed9152e6-->
[Interacción entre capas]{.kicker}

<!--en:20632a06-->
- **Dos capas aditivas emulan un paso de la regla delta:** El bloque 1 (`GLA`) puede leer la predicción $\hat{\mathbf{v}}_t = \mathbf{S}_{t-1}^{(1)}\mathbf{k}_t$ e incorporarla al flujo residual para que el bloque 2 (`GLA`) escriba $(\mathbf{v}_t - \hat{\mathbf{v}}_t)\mathbf{k}_t^\top$.

<!--en:4cb86c2b-->
- **Ventaja de aplicar la regla delta dentro de cada capa:** `GatedDeltaNet` lee antes de escribir en *cada una de las capas*, sea cual sea el número de reasignaciones $R$. Así, las capas más profundas quedan libres para el razonamiento.

<!--en:ac5f68bf-->
::: {.slide title="Paso proximal implícito de la regla delta (Longhorn)"}

<!--en:63b3626e-->
[Estabilidad incondicional sin normalizar las claves]{.kicker}

<!--en:a7ae83c3-->
- **Función objetivo del paso proximal implícito (Liu et al., 2024):** La función $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ alcanza su mínimo en el *nuevo* estado $\mathbf{S}_t$.

<!--en:6d44d6ad-->
- **Estabilidad incondicional:** El valor propio en la dirección de la clave es $\frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ para cualquier norma $\|\mathbf{k}_t\|$ no nula y todo $\beta_t > 0$.

<!--en:56b68b56-->
::: {.slide title="Los mezcladores de secuencias como métodos de regresión en línea"}

<!--en:f8ac5a25-->
[La memoria como regresión en tiempo de prueba]{.kicker}

<!--en:a7c172a4-->
- **Pesos rápidos ($\mathbf{S}_t$):** Durante la pasada hacia adelante, ajustan la regresión lineal $\mathbf{S}_t \mathbf{k}_s \approx \mathbf{v}_s$ a los tokens $1\ldots t$ del contexto.

<!--en:b0062406-->
- **Pesos lentos ($\theta$):** Se entrenan con AdamW en el bucle externo para determinar cómo se calculan $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t, a_t, \beta_t)$.

<!--en:337a5401-->
::: {.slide title="Clasificación de las memorias de secuencias como algoritmos de regresión"}

<!--en:de5cfb1c-->
[Tabla comparativa de regresiones]{.kicker}

<!--en:c760839b-->
| Memoria de secuencias | Función objetivo o estimador de la regresión en contexto | Actualización en línea por token con el par clave-valor $(\mathbf{k}_t, \mathbf{v}_t)$ | Estado que se conserva |

<!--en:f2a5d482-->
| **Atención lineal** | Momento cruzado sin normalizar $\mathbf{V}_t^\top \mathbf{K}_t$ (omite $(\mathbf{K}_t^\top\mathbf{K}_t)^{-1}$) | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:b7ec41c0-->
| **Atención lineal con compuertas** | Momento cruzado con ponderación exponencial | $\mathbf{S}_t = a_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:0881a85e-->
| **DeltaNet** | SGD en línea sobre $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:df73f627-->
| **Gated DeltaNet** | SGD en línea con decaimiento de pesos $a_t \in (0, 1)$ | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | $d_v \times d_k$ |

<!--en:392b9550-->
| **Longhorn (paso implícito)** | Paso proximal $\min_{\mathbf{S}} \frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|^2 + \frac{\beta_t}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ | Regla delta con tamaño de paso normalizado $\frac{\beta_t}{1 + \beta_t\|\mathbf{k}_t\|^2}$ | $d_v \times d_k$ |

<!--en:5b253289-->
| **Mínimos cuadrados recursivos** | Solución exacta de la regresión ridge $\mathbf{V}_t^\top\mathbf{K}_t(\mathbf{K}_t^\top\mathbf{K}_t + \lambda\mathbf{I})^{-1}$ | Actualización de Sherman-Morrison en la dirección de $\mathbf{P}_t\mathbf{k}_t$ | $d_v d_k + d_k^2$ |

<!--en:e3054842-->
| **Atención softmax** | Regresión no paramétrica de Nadaraya-Watson con función núcleo | Añade $(\mathbf{k}_t, \mathbf{v}_t)$ a la caché y evalúa la regresión en cada consulta | $t \times (d_k + d_v)$ |

<!--en:d9a85aa2-->
::: {.slide title="Repaso de conceptos: transiciones de la regla delta y resolución de sistemas por segmentos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:b1fef131-->
Comprobar el dominio de la regla delta con estas tres preguntas:

<!--en:88f4dcb5-->
1. Se supone que $\mathbf{S}_{t-1}\mathbf{k}_t = \hat{\mathbf{v}}_t$. Si se aplica la regla delta con una clave unitaria $\|\mathbf{k}_t\| = 1$ y una intensidad de escritura $\beta_t = 0.5$, ¿qué devuelve la lectura $\mathbf{S}_t \mathbf{k}_t$ inmediatamente después? ¿Qué ocurre con $\mathbf{S}_t \mathbf{q}$ para cualquier consulta $\mathbf{q} \perp \mathbf{k}_t$?

<!--en:a8e0db03-->
2. ¿Por qué la actualización proximal implícita de Longhorn sustituye $\beta_t$ por $\tilde{\beta}_t = \beta_t / (1 + \beta_t\|\mathbf{k}_t\|^2)$? ¿Por qué un paso implícito no puede calcular la paridad exacta?

<!--en:7e6824e2-->
3. En `chunked_delta_rule`, ¿por qué la matriz del sistema de cada segmento, $\mathbf{M} = \mathbf{I} + \textrm{diag}(\boldsymbol{\beta})\,\textrm{tril}_{-1}(\mathbf{L} \odot \mathbf{K}\mathbf{K}^\top)$, es triangular inferior con unos en la diagonal?

<!--en:557b98b6-->
**Respuestas:**

<!--en:cf367c97-->
1. $\mathbf{S}_t \mathbf{k}_t = (1 - 0.5)\hat{\mathbf{v}}_t + 0.5\mathbf{v}_t = \mathbf{\tfrac{1}{2}(\hat{\mathbf{v}}_t + \mathbf{v}_t)}$ (la media de la predicción anterior y el nuevo valor). Si $\mathbf{q} \perp \mathbf{k}_t$, entonces $\mathbf{k}_t^\top \mathbf{q} = 0$, por lo que $\mathbf{S}_t \mathbf{q} = \mathbf{\mathbf{S}_{t-1}\mathbf{q}}$ (la lectura **permanece intacta**).

<!--en:4117543a-->
2. Al resolver $\mathbf{S} - \mathbf{S}_{t-1} + \beta_t(\mathbf{S}\mathbf{k}_t - \mathbf{v}_t)\mathbf{k}_t^\top = \mathbf{0}$, se usa la predicción *posterior a la actualización* $\mathbf{S}\mathbf{k}_t$. Para una clave de norma no nula, el valor propio en la dirección de la clave es $1 - \tilde{\beta}_t\|\mathbf{k}_t\|^2 = \frac{1}{1 + \beta_t\|\mathbf{k}_t\|^2} \in (0, 1)$ para todo $\beta_t > 0$. Así se evita sobrepasar el valor objetivo sin normalizar la clave, pero se excluyen los valores propios negativos, en particular el que se necesita para calcular la paridad mediante reflexiones ($\lambda = -1$).

<!--en:a5193fad-->
3. Por causalidad, al calcular el valor corregido $\mathbf{u}_t$ en el paso $t$, solo intervienen otras escrituras del segmento si corresponden a pasos anteriores $s < t$. La operación $\textrm{tril}_{-1}$ deja ceros en la diagonal y por encima de ella. Al sumar la identidad, cada elemento diagonal de $\mathbf{M}$ vale $1$.

<!--en:8c964813-->
::: {.slide title="Resumen: la regla delta y Gated DeltaNet"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:ed4ad812-->
| Concepto o componente | Forma matemática | Capacidad principal y contrapartida |

<!--en:dc754dcf-->
| **Regla delta** | $\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t(\mathbf{v}_t - \mathbf{S}_{t-1}\mathbf{k}_t)\mathbf{k}_t^\top$ | Paso de gradiente en línea sobre $\frac{1}{2}\|\mathbf{S}\mathbf{k}_t - \mathbf{v}_t\|^2$ con lectura previa a la escritura |

<!--en:41170557-->
| **Geometría de la transición** | $\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ ($\|\mathbf{k}_t\| = 1$) | Valor propio $1$ en $\mathbf{k}_t^\perp$ y $1 - \beta_t$ en la dirección de $\mathbf{k}_t$ (proyección con $\beta=1$, reflexión con $\beta=2$) |

<!--en:7ec0b203-->
| **Costo de la pérdida de señal** | Fracción de señal restante $(1 - 1/d_k)^m \approx e^{-m/d_k}$ tras $m$ escrituras aleatorias | Con $\beta_t = 1$, el borrado intenso debilita la señal de las primeras claves que se solapan con otras. Aprender $\beta_t \in (0, 1)$ permite equilibrar la sobrescritura y la conservación de la señal |

<!--en:7b244eb5-->
| **Gated DeltaNet** | $\mathbf{S}_t = a_t\mathbf{S}_{t-1}(\mathbf{I} - \beta_t\mathbf{k}_t\mathbf{k}_t^\top) + \beta_t\mathbf{v}_t\mathbf{k}_t^\top$ | Combina el decaimiento global de cada cabeza $a_t$ con la sobrescritura selectiva de valores mediante $\beta_t$ (exactitud de recuperación de $0.96+$ para las claves reasignadas) |

<!--en:7bb2223d-->
| **Algoritmo WY por segmentos** | Resolución de sistemas triangulares ($\mathbf{M}\mathbf{W}, \mathbf{M}\mathbf{Z}$) y barrido entre segmentos | Evalúa transiciones matriciales de $d_k \times d_k$ con $O(T d_k^2)$ operaciones en total mediante productos matriciales GEMM en paralelo en los Tensor Core |
