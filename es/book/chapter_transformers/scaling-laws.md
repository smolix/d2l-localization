<!--en:b7e6a72e-->
# Leyes de escalado

<!--en:c4c0d6c2-->
Al preentrenar un modelo de lenguaje Transformer (véase la :numref:`sec_gpt`), dos magnitudes globales determinan el costo de cómputo. La primera es el **número $N$ de parámetros sin contar los embeddings** en los $L$ bloques Transformer. La segunda es el **número $D$ de tokens de entrenamiento** que el optimizador procesa sucesivamente. Cada token requiere un número predecible de operaciones de punto flotante (en inglés, floating-point operations, FLOPs) por parámetro. Por eso, si fijamos el presupuesto de cómputo de entrenamiento $C$ (en FLOPs), aumentar el tamaño del modelo $N$ obliga a reducir el presupuesto de datos $D$, y viceversa. ¿Conviene entrenar un modelo más grande durante menos pasos o uno más pequeño con más tokens?

<!--en:71ccda42-->
Las **leyes de escalado de las redes neuronales** (en inglés, neural scaling laws) :cite:`kaplan2020scaling` mostraron que, a lo largo de varios órdenes de magnitud de $N$ y $D$, la pérdida de entropía cruzada en validación sigue una superficie suave $\mathcal{L}(N, D)$ descrita por una ley de potencias. Más tarde, :citet:`hoffmann2022training` mostraron que minimizar la pérdida para un cómputo de preentrenamiento fijo $C \approx 6 N D$ exige aumentar el número de parámetros del modelo $N^*(C)$ y el de tokens de entrenamiento $D^*(C)$ en **la misma proporción** ($N^* \propto C^{1/2}, D^* \propto C^{1/2}$, con aproximadamente $D^* / N^* \approx 20$ tokens por parámetro, véase la :numref:`fig_mdl-transformers-chinchilla`). En esta sección deducimos la fórmula para el recuento de parámetros $N \approx 12 L d^2$ y la regla de los FLOPs $C \approx 6 N D$. Comprobamos ambas con los recuentos exactos de operaciones de cada operador. Después entrenamos 15 modelos en WikiText-103 en una cuadrícula que combina 5 tamaños y 3 presupuestos de tokens. Por último, explicamos por qué, al tener en cuenta el **costo de inferencia**, los modelos actuales de pesos abiertos tienden a ser más pequeños y a entrenarse con muchos más tokens por parámetro de los que indica la proporción de Chinchilla.

<!--en:b9a7e99d-->
## Recuento de parámetros ($N \approx 12 L d^2$) y de FLOPs ($C \approx 6 N D$)

<!--en:73aba09e-->
### Bloques frente a embeddings

<!--en:3160c592-->
Consideremos un `GPT` denso de $L$ bloques cuya capa oculta tiene anchura $d$, con atención multicabeza estándar ($H_{\textrm{kv}} = H$) y `SwiGLU` de anchura $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ (véase la :numref:`sec_transformer-block`). El recuento se desglosa así:

<!--en:d6cebebe-->
- Cada subcapa de atención contiene cuatro matrices de proyección de $d \times d$ ($\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$), con **$4 d^2$** parámetros en total.

<!--en:fdce0f52-->
- Cada red prealimentada (FFN) con `SwiGLU` contiene tres matrices ($\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ y $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$), con **$8 d^2$** parámetros en total.

<!--en:6a6fc888-->
- Por tanto, cada bloque contiene **$12 d^2$** parámetros en sus matrices (más $2d$ factores de ganancia de `RMSNorm`). Los $L$ bloques suman

  $$N \;=\; 12 L d^2$$

  parámetros matriciales sin contar los embeddings. La tabla de embeddings de tokens, compartida entre la entrada y la salida, añade $V d$ parámetros:

<!--en:8a9d89b6-->
Tanto en nuestro `GPT` de 6 bloques, que modela el lenguaje byte a byte, como en GPT-2 Small, de 12 bloques, comprobamos que el número de parámetros sin contar los embeddings es igual a $12 L d^2$, salvo la contribución despreciable de orden $O(Ld)$ de los factores de ganancia de la normalización y los sesgos:

<!--en:da12482e-->
### Seis FLOPs por parámetro y token ($C \approx 6 N D$)

<!--en:ab1ec4af-->
¿Por qué procesar un token de entrenamiento requiere aproximadamente $6 N$ FLOPs para los $N = 12 L d^2$ parámetros de las proyecciones lineales?

<!--en:b42a6bac-->
1. **Pasada hacia adelante ($2 N$ FLOPs por token):** Al multiplicar el vector de un token $\mathbf{x} \in \mathbb{R}^{d_{\textrm{in}}}$ por una matriz de pesos $\mathbf{W} \in \mathbb{R}^{d_{\textrm{in}} \times d_{\textrm{out}}}$, efectuamos $d_{\textrm{in}} d_{\textrm{out}}$ operaciones de multiplicación y suma ($= 2 P$ FLOPs, donde $P = d_{\textrm{in}} d_{\textrm{out}}$ es el número de parámetros de la matriz). Al sumar las contribuciones de los $N$ parámetros matriciales para los $D$ tokens, obtenemos $2 N D$ FLOPs en la pasada hacia adelante.

<!--en:3811d602-->
2. **Pasada hacia atrás ($4 N$ FLOPs por token):** La retropropagación a través de $\mathbf{Y} = \mathbf{X}\mathbf{W}$ requiere *dos* multiplicaciones de matrices por token para una proyección con $P$ parámetros. La primera calcula $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$ FLOPs) y la segunda calcula $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$ FLOPs). En total, la pasada hacia atrás requiere $4 N D$ FLOPs.

<!--en:6753554b-->
Al sumar los FLOPs de las pasadas hacia adelante y hacia atrás, obtenemos la aproximación fundamental del cómputo de entrenamiento :cite:`kaplan2020scaling`:

<!--en:c4d8ba6a-->
(Si incluimos los productos $Q K^\top$ y $A V$ en una ventana de contexto de longitud $T$, se añaden $12 L T d D$ FLOPs. El primero calcula las puntuaciones de atención y el segundo combina los valores según los pesos de atención. El costo adicional equivale a multiplicar $6 N D$ por $1 + \frac{T}{6d}$, un factor cercano a $1$ siempre que $T \ll 6d$. Si la implementación omite la mitad enmascarada de la matriz de atención causal, la corrección se reduce a la mitad).

<!--en:e35a756b-->
### Comprobación de los cálculos con recuentos de operaciones

<!--en:b0e9cd2e-->
Podemos comprobar directamente la :eqref:`eq_six_nd` con el recuento exacto de FLOPs que proporciona el framework para un solo paso de entrenamiento de `gpt(256, act='gelu')`:

<!--en:be97e161-->
En PyTorch, `FlopCounterMode` cuenta los FLOPs de cada operador.

<!--en:2f0d4996-->
El análisis de costos de XLA cuenta los FLOPs del programa compilado para la CPU.

<!--en:3a148e0d-->
Según las mediciones, la pasada hacia atrás requiere aproximadamente el doble de operaciones que la pasada hacia adelante ($2.0\text{--}2.1\times$). Si en la estimación $6 N D$ tenemos en cuenta el cabezal de salida que comparte pesos con la tabla de embeddings y el término de atención $12 L T d D$, la estimación difiere del recuento exacto de los operadores en un pequeño porcentaje.

<!--en:84b18ab8-->
## Estudio de escalado con modelos pequeños en WikiText-103

<!--en:be99b4fa-->
### Cinco tamaños de modelo con tres presupuestos de datos

<!--en:1a4381eb-->
Para observar de primera mano cómo influye la escala, entrenamos **15 modelos** en WikiText-103. La cuadrícula cruza cinco arquitecturas con $N \in [0.3\textrm{M}, 14\textrm{M}]$ parámetros sin contar los embeddings (con valores de `(d, L, H)` desde `(96, 3, 4)` hasta `(384, 8, 8)`) con tres presupuestos de $s \in \{500, 1000, 2000\}$ pasos. Estos corresponden a $D \in \{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\}$ bytes de entrenamiento:

<!--en:6f3071c2-->
Una vez cargado el corpus, entrenamos las $5 \times 3 = 15$ configuraciones `(size, budget)` con una tasa de aprendizaje máxima que depende de la anchura, $\eta = 2 \times 10^{-3} \cdot (256 / d)$. Para cada modelo registramos el número de parámetros sin contar los embeddings en `Ns` y la entropía cruzada de validación en `val`:

<!--en:99d9b157-->
### Pérdida en función del tamaño del modelo, del presupuesto de datos y del cómputo

<!--en:544bdad0-->
Representamos la entropía cruzada de validación en función del número $N$ de parámetros sin contar los embeddings, con escala logarítmica en ese eje y una curva por cada presupuesto de tokens $D$. También la representamos en función del cómputo de entrenamiento total $C = 6 N D$:

<!--en:32fec6eb-->
Volvemos a representar las mismas 15 pérdidas de validación en función del cómputo de entrenamiento total $C = 6 N D$. También imprimimos los resultados de tres ejecuciones con un cómputo similar ($C \approx 2\text{--}3 \times 10^{14}\textrm{ FLOPs}$, con un factor de como máximo $2\times$ entre el mayor y el menor). Así vemos cómo aumenta el tamaño óptimo del modelo para el presupuesto de cómputo a medida que crece ese presupuesto:

<!--en:9c2394cd-->
Destacan dos patrones:

<!--en:800641f1-->
1. Con el mayor presupuesto de tokens ($2{,}000$ pasos, $D = 16.4\textrm{M}$ bytes), la pérdida de validación disminuye de forma casi lineal con $\log N$ en los modelos pequeños y medianos. La curva se aplana al llegar al modelo más grande ($N = 14.16\textrm{M}$), pues incluso con $2{,}000$ pasos ($D/N \approx 1.2$ bytes por parámetro) los datos siguen siendo escasos para entrenar $14\textrm{M}$ parámetros.

<!--en:0d8dc7f6-->
2. Al representar las pérdidas de las 15 ejecuciones en función del número total de FLOPs de entrenamiento $C = 6 N D$, la envolvente inferior traza la **frontera de Pareto entre cómputo y pérdida**. Con poco cómputo, los modelos pequeños alcanzan la menor pérdida. Con más cómputo, los modelos mayores los superan cuando se entrenan durante suficientes pasos.

<!--en:0caaf108-->
## Asignación óptima para el presupuesto de cómputo (escalado de Chinchilla)

<!--en:fa3d0698-->
### Ley paramétrica de Chinchilla

<!--en:dcf8a1fa-->
:citet:`hoffmann2022training` y, en un nuevo ajuste, :citet:`Besiroglu.Erdil.Barnett.ea.2024` modelan la superficie de la función de pérdida de validación $\mathcal{L}(N, D)$ como la suma de tres términos. El primero es el límite inferior de la pérdida de validación que impone la entropía del texto, $L_\infty$. Los otros dos son penalizaciones que siguen leyes de potencias en $N$ y $D$, respectivamente:

<!--en:0bd0635c-->
### Reparto óptimo para el presupuesto de cómputo ($N^*(C)$ y $D^*(C)$)

<!--en:e67a1825-->
Para minimizar la :eqref:`eq_chinchilla_law` respecto a $N$ y $D$ con la restricción $C = 6 N D$, sustituimos $D = C / (6N)$ e imponemos la condición $\partial \mathcal{L} / \partial N = 0$. Así obtenemos leyes de potencias tanto para el tamaño óptimo del modelo $N^*(C)$ como para el presupuesto óptimo de tokens $D^*(C)$:

<!--en:b48111c1-->
donde

<!--en:3c95af28-->
![Curvas de nivel de la pérdida según la ley de Chinchilla en función del número de parámetros y de tokens de entrenamiento. Las constantes proceden del nuevo ajuste de Besiroglu et al. (2024) y se presentan más adelante. Cada línea discontinua representa un presupuesto de cómputo constante $C = 6ND$. Los puntos indican el modelo óptimo para cada presupuesto y la línea naranja muestra la trayectoria óptima para el presupuesto de cómputo. El cuadrado de Chinchilla coincide con el óptimo de su presupuesto y oculta el punto correspondiente. Llama 3 8B tiene un presupuesto cercano al de Chinchilla, pero queda lejos de la trayectoria porque su tamaño es la décima parte del óptimo.](../img/mdl-transformers-chinchilla.svg)

<!--en:fa5e0893-->
Como $\alpha \approx \beta \approx 0.34\text{--}0.37$, los exponentes satisfacen $a \approx b \approx 0.5$. Cuando el cómputo de entrenamiento $C$ aumenta por un factor de $100\times$, tanto el tamaño del modelo $N^*$ como el número de tokens de entrenamiento $D^*$ aumentan por un factor de $\sim 10\times$. Así, la proporción óptima para el presupuesto de cómputo se mantiene casi constante en $D^* / N^* \approx 20$ tokens por parámetro.

<!--en:c3d85ec4-->
Esta no fue la primera respuesta a la pregunta. Dos años antes, :citet:`kaplan2020scaling` habían ajustado leyes de potencias del mismo tipo. Concluyeron que convenía dedicar al tamaño del modelo la mayor parte de cualquier aumento del presupuesto de cómputo, según la relación $N^* \propto C^{0.73}$. Para los datos, esto dejaba un crecimiento de solo $D^* \propto C^{0.27}$ (véase la :numref:`fig_mdl-transformers-kaplan-chinchilla`). La discrepancia entre los dos estudios se debe principalmente a la programación de la tasa de aprendizaje. Kaplan et al. usaron la misma programación en todos los entrenamientos. Para los presupuestos de tokens más pequeños, tomaron la pérdida de checkpoints intermedios, cuando la tasa de aprendizaje aún no había completado su decaimiento. Así se sobreestima la pérdida al entrenar con menos tokens y se subestima la mejora que aportan los datos adicionales. Además, sus modelos eran pequeños, con un máximo de $1.5\textrm{B}$ parámetros. Hoffmann et al. entrenaron modelos de hasta $16\textrm{B}$ parámetros y adaptaron la programación cosenoidal de la tasa de aprendizaje a la duración de cada entrenamiento. Hicimos lo mismo en la cuadrícula anterior. Por eso, cada uno de los 15 entrenamientos tiene su propio horizonte del decaimiento cosenoidal. En el ejercicio :exref:`ex_scaling-laws-frozen-learning-rate` se mide qué ocurre si se usa un horizonte común.

<!--en:6bd3bd5e-->
![Tamaño óptimo del modelo en función del presupuesto de cómputo de entrenamiento según los dos exponentes publicados, $0.73$ (Kaplan et al.) y $0.5$ (Hoffmann et al.). Ambas rectas pasan por el mismo modelo en $10^{18}$ FLOPs. Solo sus pendientes proceden de los estudios. Si el presupuesto aumenta por un factor de $100\times$, el tamaño óptimo del modelo aumenta por un factor de $29\times$ con el primer exponente y de $10\times$ con el segundo. El cuadrado indica la posición de Chinchilla.](../img/mdl-transformers-kaplan-chinchilla.svg)

<!--en:d1633d65-->
La función `optimum` que aparece a continuación evalúa la :eqref:`eq_chinchilla_optimum` para el presupuesto de entrenamiento de Chinchilla, $C = 5.76 \times 10^{23}$ FLOPs. Primero usa las constantes que publicaron Hoffmann et al. y luego las del nuevo ajuste de Besiroglu et al.:

<!--en:5168d889-->
### Entrenamiento más allá del óptimo de Chinchilla para la inferencia

<!--en:e7c562b1-->
¿Por qué se entrenó Llama 3 8B (véase la :numref:`fig_mdl-transformers-chinchilla`), un modelo de 8000 millones de parámetros, con $15\textrm{T}$ tokens ($D / N \approx 1{,}875$ tokens por parámetro, casi $100\times$ la proporción de Chinchilla)? Con el mismo cómputo de preentrenamiento, la asignación óptima según Chinchilla sería un modelo de $70\textrm{B}$ parámetros entrenado con $1.4\textrm{T}$ tokens para $C \approx 7 \times 10^{23}$ FLOPs.

<!--en:1fcebce4-->
Porque Chinchilla minimiza **solo los FLOPs de preentrenamiento $6 N D$**. El cálculo omite los $2 N D_{\textrm{inf}}$ FLOPs de inferencia y la memoria de la caché KV que requiere la atención de solicitudes de inferencia tras el despliegue del modelo :cite:`Sardana.Portes.Doubov.ea.2024`. Al seguir una curva de nivel de la pérdida $\mathcal{L}(N, D) = \mathcal{L}_{\textrm{target}}$, vemos que un modelo de 8000 millones de parámetros entrenado más allá del óptimo con $15\textrm{T}$ tokens alcanza una pérdida cercana a la de un modelo de $30\textrm{B}\text{--}40\textrm{B}$ parámetros entrenado según la asignación de Chinchilla. Con el modelo más pequeño, el costo de generar cada token posterior en inferencia se reduce por un factor de $4\text{--}5\times$:

<!--en:30ac03ff-->
## Resumen

<!--en:ac4cdbb6-->
Un Transformer denso de $L$ capas y anchura $d$ con SwiGLU ($d_{\textrm{ff}} \approx \frac{8}{3}d$) tiene **$N \approx 12 L d^2$** parámetros matriciales sin contar los embeddings ($4 L d^2$ en la atención y $8 L d^2$ en la FFN). El entrenamiento requiere **$C \approx 6 N D$** FLOPs para procesar $D$ tokens ($2 N D$ en la pasada hacia adelante y $4 N D$ en la pasada hacia atrás, véase la :eqref:`eq_six_nd`). Según la **ley de escalado de Chinchilla** $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ (véase la :eqref:`eq_chinchilla_law`), para cada presupuesto de cómputo de preentrenamiento $C = 6 N D$ hay un reparto que minimiza la pérdida de validación. En ese reparto, el número de parámetros y el de tokens crecen como potencias del presupuesto, con exponentes $a = \beta/(\alpha+\beta) \approx 0.5$ y $b = \alpha/(\alpha+\beta) \approx 0.5$, respectivamente (de la :eqref:`eq_chinchilla_optimum` a la :eqref:`eq_chinchilla_allocation`). Así se obtienen unos $D^* / N^* \approx 20$ tokens por parámetro. Al tener en cuenta el **cómputo de inferencia durante la vida útil del modelo** ($2 N D_{\textrm{inf}}$) y la latencia al atender solicitudes de inferencia, el óptimo del cómputo total se desplaza a lo largo de la curva de nivel de la pérdida hacia modelos de menor tamaño $N$. Estos modelos se entrenan más allá del óptimo de preentrenamiento, con cientos o miles de tokens por parámetro.

<!--en:2294243a-->
## Ejercicios

<!--en:517384ad-->
1. **Corrección del recuento de FLOPs por las puntuaciones de atención ($1 + T / (6d)$).** La :eqref:`eq_six_nd` omite los productos que calculan las puntuaciones de atención y combinan los valores, $\mathbf{Q}\mathbf{K}^\top$ y $\mathbf{A}\mathbf{V}$, así como el producto del cabezal de salida $\mathbf{H}^{(L)}\mathbf{E}^\top$.
   1. Demuestre que, en un modelo de $L$ bloques, anchura $d$ y longitud de ventana $T$, los productos escalares de la atención requieren $4 L T^2 d$ FLOPs por ventana en la pasada hacia adelante ($4 L T d$ FLOPs por token). Demuestre que, al sumar las pasadas hacia adelante y hacia atrás, estos productos requieren $12 L T d$ FLOPs por token (o $6 L T d$ cuando FlashAttention aprovecha la estructura triangular de la máscara causal).
   2. Calcule el cociente entre $6 L T d$ y $6 N = 72 L d^2$ para demostrar que la atención causal añade al recuento de FLOPs de las proyecciones lineales una fracción de $T / (12 d)$ (o de $T / (6 d)$ si se calculan también los bloques de la matriz de atención que están por completo enmascarados). ¿Para qué longitud del contexto $T^*$ requiere la atención tantos FLOPs como las proyecciones lineales de Llama 3 8B ($d = 4096$)?

<!--en:f84661f4-->
2. **Parámetros totales y parámetros sin contar los embeddings en la cuadrícula de escalado.** En el barrido de valores en WikiText-103 probamos 5 tamaños de modelo, todos con un vocabulario de bytes ($V = 256$). Con ese vocabulario, $V d$ representa a lo sumo alrededor del $7\%$ de $12 L d^2$. Vuelva a ejecutar `census` para las mismas cinco redes troncales `(d, L, H)`, esta vez con un vocabulario BPE de $V = 128{,}256$ tokens (Llama 3). ¿Qué fracción del total de parámetros correspondería a la tabla de embeddings en el modelo más pequeño (`d=96, L=3`) y en el más grande (`d=384, L=8`)? ¿Por qué :citet:`kaplan2020scaling` ajustan las leyes de potencias en función de $N_{\textrm{non-emb}} = 12 L d^2$ en lugar de $N_{\textrm{total}}$?
   :exlabel:`ex_scaling-laws-embedding-count`

<!--en:8e91ef28-->
3. **Horizonte del decaimiento cosenoidal ajustado al presupuesto frente a un horizonte fijo.** En las 15 ejecuciones del estudio de escalado, cada presupuesto de pasos $s \in \{500, 1000, 2000\}$ tuvo su propia programación cosenoidal de la tasa de aprendizaje. La tasa llegó a cero en el paso $s$. Adaptar la programación a la duración de cada ejecución fue la corrección decisiva que introdujeron :citet:`hoffmann2022training` en el método de :citet:`kaplan2020scaling`. Repita el entrenamiento del modelo mediano `(192, 4, 6)` para los tres presupuestos con un único horizonte fijo del decaimiento cosenoidal, `num_steps=2000` en `LMOptimizer`. Limítese a consultar la pérdida de validación en los pasos 500, 1000 y 2000. ¿En cuánto se sobreestima la pérdida de las ejecuciones cortas si la tasa de aprendizaje no llega a cero en $s = 500$ y $s = 1000$?
   :exlabel:`ex_scaling-laws-frozen-learning-rate`

<!--en:a47d04bb-->
4. **Ajuste de la ley de Chinchilla a la cuadrícula de 15 puntos.** Use `scipy.optimize.minimize` (o una búsqueda en cuadrícula combinada con mínimos cuadrados no lineales) para ajustar los parámetros $(L_\infty, A, B, \alpha, \beta)$ de la :eqref:`eq_chinchilla_law` a los 15 puntos `(N, D, val_loss)` del barrido de valores en WikiText-103. ¿Qué exponentes de escalado $a = \beta/(\alpha+\beta)$ y $b = \alpha/(\alpha+\beta)$ se obtienen con esta cuadrícula de 15 puntos cuando cada token es un byte?
   :exlabel:`ex_scaling-laws-fit-grid`

<!--en:a20fe21b-->
5. **Optimización del cómputo durante la vida útil del modelo con una demanda de inferencia $D_{\textrm{inf}}$.** Si se entrena un modelo de tamaño $N$ con $D$ tokens y se despliega para atender una demanda de inferencia de $D_{\textrm{inf}}$ tokens, el modelo consume $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$ FLOPs en toda su vida útil.
   1. Aplique el método de los multiplicadores de Lagrange con la restricción $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$. Demuestre que, en el punto $(N^*, D^*)$ que minimiza el cómputo durante la vida útil del modelo, el cociente de los rendimientos marginales satisface la igualdad

      $$\frac{\beta B (D^*)^{-\beta}}{\alpha A (N^*)^{-\alpha}} \;=\; \frac{6 N^* D^*}{6 N^* D^* + 2 N^* D_{\textrm{inf}}} \;=\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^*}}.$$

   2. Compruebe que cuando $D_{\textrm{inf}} = 0$ se recupera la condición de equilibrio de Chinchilla $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$. Calcule numéricamente $(N^*, D^*)$ para la pérdida objetivo $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$ cuando $D_{\textrm{inf}} \in \{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\}$ tokens.
   :exlabel:`ex_scaling-laws-training-for-inference`

<!--en:ad025382-->
6. **Guardado selectivo de activaciones y regla de $8 N D$.** Cuando el guardado selectivo de activaciones se aplica a bloques completos, solo se guarda la entrada $\mathbf{X}^{(\ell-1)}$ de cada bloque durante la pasada hacia adelante ($2 N D$ FLOPs). Durante la retropropagación se repite una vez la pasada hacia adelante de cada bloque antes de calcular los productos matriciales de la pasada hacia atrás ($4 N D$ FLOPs). Demuestre que el guardado selectivo de activaciones cambia la fórmula del cómputo de preentrenamiento de $C \approx 6 N D$ a $C \approx 8 N D$. Al sustituir $6$ por $8$ en la :eqref:`eq_chinchilla_optimum`, determine por qué factores se multiplican $N^*(C)$ y $D^*(C)$ con un presupuesto fijo de $C$ FLOPs.

<!--en:128c43b6-->
[Discusiones](https://d2l.discourse.group/t/36780)

<!--en:e771fb7a-->
Leyes de escalado de las redes neuronales y entrenamiento óptimo para el presupuesto de cómputo (Chinchilla)<br>**N ≈ 12Ld² y C ≈ 6ND · cuadrícula de escalado con 15 modelos · curvas de igual cómputo · óptimo de Chinchilla · entrenamiento más allá del óptimo para la inferencia**

<!--en:01b31777-->
::: {.slide title="Por qué es imprescindible planificar un entrenamiento de 10²⁵ FLOPs antes de iniciarlo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:57bce442-->
- El preentrenamiento de un modelo de lenguaje de vanguardia supone una inversión de capital que se hace una sola vez y exige miles de GPU durante meses ($3.8 \times 10^{25}\text{ FLOPs}$ en el caso de Llama 3 405B).

<!--en:c7f196dd-->
- **La pregunta fundamental sobre el reparto:** ¿Cómo conviene repartir, dado un presupuesto fijo de cómputo de entrenamiento $C \approx 6 N D$, el cómputo $C$ entre los parámetros del modelo $N$ y los tokens de entrenamiento $D$ para minimizar la pérdida de validación $\mathcal{L}(N, D)$?

<!--en:6e893d87-->
::: {.slide title="Recuento de parámetros en bloques (12Ld²) frente a embeddings (Vd)"}

<!--en:90b25bbf-->
[Recuento de parámetros]{.kicker}

<!--en:4fe3c052-->
En un Transformer denso de $L$ bloques y anchura $d$ con $H_{\text{kv}} = H$ y `SwiGLU` ($d_{\text{ff}} \approx \frac{8}{3}d$), cada bloque contiene $4d^2$ pesos en la atención y $8d^2$ pesos en la FFN:

<!--en:c85e2d1a-->
- **Vocabulario pequeño ($V = 256$ bytes):** La tabla de embeddings contiene solo el $1.4\%$ de los $4.79\text{M}$ parámetros del modelo ($N_{\text{blocks}} = 12.01\,L d^2$).

<!--en:d5514c9c-->
- **Vocabulario BPE grande ($V = 50{,}257$ en GPT-2 Small):** Las tablas de embeddings de tokens y de embeddings posicionales contienen $39.4\text{M}$ (el $31.6\%$) de los $124.4\text{M}$ parámetros. Los 12 bloques contienen $85.0\text{M}$ ($12.02\,L d^2$).

<!--en:fd08bfb3-->
::: {.slide title="Implementación del recuento de parámetros"}

<!--en:90b25bbf-2-->
[Recuento de parámetros]{.kicker}

<!--en:445b2c32-->
::: {.slide title="Por qué el entrenamiento requiere seis FLOPs por parámetro y token"}

<!--en:65fdc80c-->
[La ley C ≈ 6ND]{.kicker}

<!--en:4998f802-->
- Cada proyección lineal $\mathbf{Y} = \mathbf{X}\mathbf{W}$ con $P = d_{\text{in}} d_{\text{out}}$ parámetros se aplica a $D$ tokens. Al sumar los costos de todas las proyecciones se obtiene:
  $$C \approx \underbrace{2 N D}_{\text{forward}} + \underbrace{4 N D}_{\text{backward}} = 6 N D$$

<!--en:3f5f8bbe-->
- **Pasada hacia adelante ($2P$ FLOPs por token):** $\mathbf{Y} = \mathbf{X}\mathbf{W}$

<!--en:d3bf5a09-->
- **Pasada hacia atrás ($4P$ FLOPs por token):** Gradiente respecto a las activaciones $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ ($2P$) + gradiente respecto a los pesos $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ ($2P$)

<!--en:80ec9019-->
::: {.slide title="Costo de los productos escalares de la atención"}

<!--en:547e34fe-->
[Contribución de la atención al recuento de FLOPs]{.kicker}

<!--en:b0e8eced-->
- En cada bloque, la atención también calcula $\mathbf{Q}\mathbf{K}^\top$ y $\mathbf{A}\mathbf{V}$ ($4Td$ FLOPs por token en la pasada hacia adelante frente a $24d^2$ FLOPs por token para las proyecciones lineales). La corrección relativa es $T / (6d)$ (o $T / (12d)$ si se omiten los bloques enmascarados de la matriz de atención causal).

<!--en:8416a8ec-->
- **Contexto corto ($T \ll 6d$):** La corrección es de apenas $\approx +8\%$ en el GPT entrenado byte a byte ($T = 128, d = 256$).

<!--en:5e7f7910-->
- **Umbral para contextos largos ($T \ge 6d$):** En Llama 3 8B, la atención iguala el costo en FLOPs de las proyecciones al alcanzar $T = 6d = 24{,}576$ tokens ($d = 4{,}096$).

<!--en:04d9fdad-->
::: {.slide title="Verificación de C ≈ 6ND con recuentos exactos de operaciones" only="pytorch"}

<!--en:f795cc80-->
[Comprobación empírica del recuento de FLOPs]{.kicker}

<!--en:6eebfcbf-->
Se miden las pasadas hacia adelante y hacia atrás de un paso completo de `gpt(256, act='gelu')` con un lote de forma $(64, 128)$ ($D_{\text{step}} = 8{,}192$ tokens). El recuento de `FlopCounterMode` confirma el cálculo teórico:

<!--en:447e8b6d-->
El recuento exacto de FLOPs de las multiplicaciones de matrices es **$1.082 \times 6 N D$**. El factor coincide hasta el tercer decimal con $1 + \frac{4 L T d}{2 N} = 1.082$. La razón entre los recuentos de las pasadas hacia atrás y hacia adelante es **$\mathbf{2.00}$** ($4 N D$ frente a $2 N D$).

<!--en:1bfbea00-->
::: {.slide title="Verificación de C ≈ 6ND con recuentos exactos de operaciones" only="jax"}

<!--en:f795cc80-2-->
[Comprobación empírica del recuento de FLOPs]{.kicker}

<!--en:83d14f1a-->
Se miden las pasadas hacia adelante y hacia atrás de un paso completo de `gpt(256, act='gelu')` con un lote de forma $(64, 128)$ ($D_{\text{step}} = 8{,}192$ tokens). El análisis del HLO del paso compilado con `cost_analysis()` confirma el cálculo teórico:

<!--en:518ebe35-->
El análisis de costos del HLO da **$1.116 \times 6 N D$** FLOPs y una razón de **$2.06$** entre las pasadas hacia atrás y hacia adelante. Ambos valores superan por un pequeño porcentaje las predicciones para las multiplicaciones de matrices. El factor previsto es $1 + \frac{4 L T d}{2 N} = 1.082$ y la razón prevista es $2$ ($4 N D$ frente a $2 N D$).

<!--en:25750c16-->
::: {.slide title="Estudio empírico de escalado con 15 modelos en WikiText-103"}

<!--en:e531ac0c-->
[Diseño de la cuadrícula de escalado]{.kicker}

<!--en:43d4b08f-->
Para observar directamente las leyes de escalado de las redes neuronales, se entrenan **15 modelos GPT byte a byte** en una cuadrícula de $5 \times 3$ configuraciones. Entre el modelo más pequeño y el mayor hay un factor de $43\times$ en el número $N$ de parámetros sin contar los embeddings. Cada tamaño se combina con tres presupuestos de datos $D$:

<!--en:7e8a068b-->
| Factor experimental | Valores en los 15 entrenamientos | Alcance y finalidad |

<!--en:bdfc8c0d-->
| **5 tamaños de la red troncal `(d, L, H)`** | `(96, 3, 4)`, `(128, 3, 4)`, `(192, 4, 6)`, `(256, 6, 8)`, `(384, 8, 8)` | $N \in [0.33\text{M},\; 14.16\text{M}]$ parámetros sin contar los embeddings (máximo de $43\times$ el mínimo) |

<!--en:b44b3ffd-->
| **3 presupuestos de pasos ($s$ pasos)** | $500$, $1{,}000$, $2{,}000$ pasos ($8{,}192$ bytes/paso) | $D \in \{4.1\text{M},\; 8.2\text{M},\; 16.4\text{M}\}$ bytes ($\le 6\%$ de un corpus de $270\text{M}$ bytes) |

<!--en:0844045d-->
| **Tasa de aprendizaje máxima ajustada a la anchura** | $\eta_{\max}(d) = 2 \times 10^{-3} \cdot (256 / d)$ | La tasa de aprendizaje óptima de AdamW es inversamente proporcional a la anchura $d$ |

<!--en:d94ec85a-->
| **Horizonte del decaimiento cosenoidal ajustado a cada presupuesto** | Calentamiento de $\max(100, s/10)$ pasos y decaimiento cosenoidal hasta $0$ en el paso $s$ | Evaluación de cada entrenamiento al final de su propia programación de la tasa de aprendizaje |

<!--en:c95a1b47-->
::: {.slide title="Un horizonte común de decaimiento cosenoidal distorsiona los exponentes de escalado"}

<!--en:80b628f4-->
[Error de método experimental]{.kicker}

<!--en:2db1feaa-->
- **Corrección de Hoffmann et al. (2022) al método de Kaplan et al. (2020):** Si se usa una única programación cosenoidal de $2{,}000$ pasos, en el paso $500$ la tasa de aprendizaje aún está cerca de su máximo ($\eta_{500} \approx 0.9\,\eta_{\max}$).

<!--en:46964393-->
- **Sesgo sistemático con presupuestos pequeños:** Si se mide la pérdida en checkpoints intermedios antes de que termine el decaimiento de la tasa de aprendizaje, se sobreestima la pérdida de los entrenamientos cortos. Así, aumentar el número de tokens $D$ parece menos ventajoso que aumentar el número de parámetros $N$.

<!--en:9b405c36-->
::: {.slide title="Resultados del estudio: al aumentar solo N, la pérdida disminuye cada vez menos"}

<!--en:3819a9f6-->
[Superficie empírica de escalado]{.kicker}

<!--en:96a546c8-->
- **Aumento de $N$ con un número fijo de tokens $D$:** Al triplicar el tamaño del modelo ($0.59\text{M} \to 1.77\text{M}$), la pérdida disminuye en $0.05\text{--}0.09\text{ nats}$. Al triplicar el tamaño entre modelos mayores ($4.72\text{M} \to 14.16\text{M}$), la reducción es de solo $0.02\text{--}0.04\text{ nats}$ porque en $500\text{--}2{,}000$ pasos el modelo de $14.16\text{M}$ parámetros recibe pocos datos.

<!--en:c6ff6572-->
- **Aumento de $D$ con un tamaño de modelo fijo $N$:** Al cuadruplicar el número de tokens ($4.1\text{M} \to 16.4\text{M}$), la pérdida de validación disminuye en **$0.20\text{--}0.27\text{ nats}$** en todos los tamaños de modelo.

<!--en:dc0bfcc0-->
::: {.slide title="A igual cómputo, los modelos más pequeños entrenados con más tokens alcanzan menor pérdida"}

<!--en:cc89a756-->
[Frontera de Pareto del cómputo]{.kicker}

<!--en:4a2a1b2c-->
- **Pérdida de los 15 entrenamientos en función del total de FLOPs $C = 6 N D$:** En los intervalos de cómputo $C$ que comparten las curvas de distintos tamaños, el **modelo más pequeño entrenado con más tokens** siempre alcanza una pérdida de validación menor.

<!--en:e41fb840-->
- **Comparación con presupuestos de cómputo similares:**
  - $N = 14.16\text{M}$ con $D = 4.1\text{M}$ ($C = 3.5 \times 10^{14}$): **$1.42\text{ nats}$**
  - $N = 4.72\text{M}$ con $D = 8.2\text{M}$ ($C = 2.3 \times 10^{14}$): **$1.34\text{ nats}$**
  - $N = 1.77\text{M}$ con $D = 16.4\text{M}$ ($C = 1.7 \times 10^{14}$): **$1.29\text{ nats}$** (la menor pérdida con la *mitad* de los FLOPs del modelo más grande).

<!--en:aa7ee6b2-->
::: {.slide title="Ley de escalado paramétrica de Chinchilla"}

<!--en:ad7f80de-->
[Superficie paramétrica de la función de pérdida]{.kicker}

<!--en:87174072-->
- Hoffmann et al. (2022) expresan la pérdida de validación $\mathcal{L}(N, D)$ como la suma de tres términos:
  $$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

<!--en:d00ebf57-->
- **Límite inferior de entropía ($L_\infty \approx 1.7\text{--}1.8$):** Entropía irreducible del lenguaje natural

<!--en:c0b133b6-->
- **Capacidad del modelo ($A / N^\alpha$) y tamaño de la muestra de datos ($B / D^\beta$):** Penalizaciones que siguen leyes de potencias con $\alpha \approx 0.35, \beta \approx 0.37$

<!--en:65d4d0d7-->
::: {.slide title="Deducción del reparto óptimo para el presupuesto de cómputo: N*(C) y D*(C)"}

<!--en:96ee8bde-->
[Optimización con restricciones]{.kicker}

<!--en:6a370cef-->
Para minimizar $\mathcal{L}(N, D)$ con un presupuesto de cómputo fijo $C = 6 N D$, sustituir el número de tokens por $D = C / (6N)$ para obtener $\mathcal{L}(N, C/(6N))$ e igualar a cero la derivada respecto a $N$:

<!--en:73fcc85d-->
- **Igualdad de los rendimientos marginales ($\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$):** En el punto óptimo para el presupuesto de cómputo, las penalizaciones por el tamaño finito del modelo y por la cantidad finita de datos disminuyen a ritmos proporcionales:
  $$N^*(C) = G\left(\frac{C}{6}\right)^a, \qquad D^*(C) = G^{-1}\left(\frac{C}{6}\right)^b$$
  donde $a = \frac{\beta}{\alpha + \beta}$, $b = \frac{\alpha}{\alpha + \beta}$ y $G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$.

<!--en:293c5ae9-->
- **Escalado en igual proporción ($a \approx b \approx 0.5$):** Como $\alpha \approx \beta$, al aumentar el cómputo $C$ por un factor de $100\times$, **tanto $N^*$ como $D^*$ aumentan por un factor de $\sim 10\times$**.

<!--en:837229fa-->
::: {.slide title="Curvas de igual cómputo y trayectoria óptima para el presupuesto de cómputo"}

<!--en:9914b045-->
[Intuición geométrica]{.kicker}

<!--en:8e4846b4-->
- **Rectas de igual presupuesto de cómputo (discontinuas, con pendiente $-1$ en escala logarítmica en ambos ejes):** En cada recta, el cómputo de entrenamiento $C = 6 N D$ es constante.

<!--en:8c24a580-->
- **Trayectoria óptima para el presupuesto de cómputo (línea naranja, pendiente $\approx +1$):** Une los puntos de tangencia $(N^*(C), D^*(C))$ entre cada recta de presupuesto y la curva de nivel de menor pérdida alcanzable con ese presupuesto.

<!--en:a3700fa1-->
- **Regla de los 20 tokens por parámetro:** A lo largo de la trayectoria naranja se cumple $D^* / N^* \approx 20$ tokens por parámetro (`Chinchilla`, con 70 000 millones de parámetros, se entrenó con $1.4\text{T}$ tokens).

<!--en:bc13df1d-->
::: {.slide title="Curvas de igual cómputo y trayectoria óptima para el presupuesto de cómputo (cont.)"}

<!--en:9914b045-2-->
[Intuición geométrica]{.kicker}

<!--en:6c12c439-->
Evaluar la expresión en forma cerrada del óptimo $N^*(C), D^*(C)$ para dos ajustes publicados con el presupuesto de Chinchilla de $C = 5.76 \times 10^{23}$ FLOPs:

<!--en:9569ad11-->
::: {.slide title="Cómo se explica la diferencia entre Kaplan (2020) y Chinchilla (2022)"}

<!--en:13b166b0-->
[Por qué cambiaron los exponentes]{.kicker}

<!--en:f3ded24d-->
- **Kaplan et al. (2020):** Obtuvieron $N^* \propto C^{0.73}, D^* \propto C^{0.27}$ al medir la pérdida en pasos intermedios, antes de que la tasa de aprendizaje completara su decaimiento programado, y al excluir del recuento los parámetros de los embeddings $V d$.

<!--en:019278e0-->
- **Chinchilla (2022) y estudios de replicación:** Al ajustar el horizonte del decaimiento cosenoidal a cada presupuesto de $s$ pasos y contar todos los parámetros y FLOPs, se obtiene $N^* \propto C^{0.50}, D^* \propto C^{0.50}$ ($D^* / N^* \approx 20$).

<!--en:d0c703e0-->
::: {.slide title="Por qué los modelos desplegados se entrenan con muchos más tokens por parámetro de los que indica Chinchilla"}

<!--en:acef1204-->
[Escalado que tiene en cuenta la inferencia]{.kicker}

<!--en:b34a3f48-->
Comparar los modelos recientes de pesos abiertos con el óptimo de preentrenamiento que les corresponde según Chinchilla:

<!--en:4f730c05-->
- **Chinchilla solo optimiza el costo de preentrenamiento ($6 N D$):** Asigna un **costo nulo** a los FLOPs de inferencia ($2 N$ por token generado) y a la VRAM que se usa para atender solicitudes de inferencia tras la publicación del modelo.

<!--en:f49b6d65-->
- **La pérdida varía poco cerca del óptimo:** Al entrenar `Llama 3 8B` con $15\text{T}$ tokens ($1{,}875\text{ tokens/param}$, con un tamaño de $0.10\times$ el óptimo de Chinchilla para ese presupuesto), la pérdida solo aumenta en $+0.054\text{ nats}$ respecto a la del modelo óptimo según Chinchilla, de $\sim 80\text{B}$ parámetros. A cambio, **el costo de generar cada token de inferencia se reduce por un factor de $\sim 10\times$**.

<!--en:8f110e0c-->
::: {.slide title="Cómputo durante la vida útil del modelo: equilibrio entre preentrenamiento y atención de solicitudes de inferencia"}

<!--en:ffcf5006-->
[Costo total de propiedad]{.kicker}

<!--en:dc1a06a2-->
- El cómputo total durante la vida útil del modelo, con $D$ tokens de entrenamiento y $D_{\text{inf}}$ tokens generados durante la inferencia, es
  $$C_{\mathrm{lifetime}}(N, D) = 6 N D + 2 N D_{\mathrm{inf}}$$

<!--en:f82da7cc-->
- **Umbral de amortización de Llama 3 8B ($D = 15\text{T}$) frente a un modelo de 34 000 millones de parámetros entrenado según Chinchilla y con la misma pérdida:** Los $5.9 \times 10^{23}$ FLOPs adicionales del entrenamiento inicial ahorran $5.2 \times 10^{10}\text{ FLOPs}$ por token generado. El ahorro compensa el cómputo inicial adicional al generar **$D_{\text{inf}} \approx 11.3\text{T}$ tokens de inferencia**.

<!--en:3fd13d7a-->
::: {.slide title="Repaso de conceptos: recuento de FLOPs y asignación del presupuesto"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:025f4585-->
Tres cálculos para comprobar lo aprendido sobre las leyes de escalado:

<!--en:684dcdda-->
1. **Cómputo de GPT-2 Small y corrección por atención:** GPT-2 Small tiene $N = 124\text{M}$ parámetros en total ($d = 768$) y se entrenó con unos $D = 10\text{B}$ tokens y una longitud del contexto de $T = 1{,}024$. Estimar los $6ND$ FLOPs de entrenamiento y la corrección relativa $T / (6d)$ por el costo de la atención.

<!--en:26099519-->
2. **Presupuesto de cómputo 100× mayor:** Si un laboratorio multiplica su presupuesto de cómputo de preentrenamiento $C$ por $100\times$ (de $10^{23}$ a $10^{25}\text{ FLOPs}$), ¿qué factores de escala debe aplicar al número de parámetros del modelo $N^*$ y al de tokens de entrenamiento $D^*$ para seguir la trayectoria óptima de Chinchilla para el presupuesto de cómputo ($a \approx b \approx 0.5$)?

<!--en:86abd34e-->
3. **Guardado selectivo de activaciones ($8ND$):** Al aplicar el guardado selectivo de activaciones a bloques completos, se vuelve a calcular la pasada hacia adelante ($2ND$) una vez durante la retropropagación ($4ND$). ¿Cómo cambia la fórmula del costo de entrenamiento por token?

<!--en:557b98b6-->
**Respuestas:**

<!--en:8f73aac5-->
1. **$C \approx 6 \times (1.24 \times 10^8) \times 10^{10} \approx \mathbf{7.4 \times 10^{18}\text{ FLOPs}}$**. El término de atención añade un $T / (6d) = 1024 / (6 \times 768) \approx \mathbf{22.2\%}$ al costo de las proyecciones lineales.

<!--en:59176b1f-->
2. Tanto $N^*$ como $D^*$ se multiplican por **$100^{0.5} = \mathbf{10\times}$**. Así se mantiene constante la proporción $D^* / N^* \approx 20$ tokens por parámetro.

<!--en:055a1c49-->
3. El cómputo de entrenamiento total aumenta un $33\%$, de $C \approx 6 N D$ a **$C \approx (2 + 2 + 4) N D = \mathbf{8 N D}$**. A cambio, la memoria de activaciones por capa es de orden $O(1)$.

<!--en:e3222d32-->
::: {.slide title="Resumen: leyes de escalado de los parámetros y los FLOPs y ley de Chinchilla"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:8702d295-->
| Ley o magnitud | Fórmula | Interpretación y regla práctica |

<!--en:e6dac5e6-->
| **Parámetros sin contar los embeddings** | $N \approx 12 L d^2$ ($4 L d^2$ en la atención $+ 8 L d^2$ en la FFN) | Error relativo $<1\%$ en modelos densos. Sumar $V d$ si se comparte la tabla de embeddings entre la entrada y la salida |

<!--en:a9c049c2-->
| **FLOPs de entrenamiento** | $C \approx 6 N D \cdot \bigl(1 + \frac{T}{6d}\bigr)$ | $2ND$ en la pasada hacia adelante $+ 4ND$ en la pasada hacia atrás. La atención solo domina el costo cuando $T \gtrsim 6d$ |

<!--en:9d4de3d2-->
| **Superficie de la función de pérdida de Chinchilla** | $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ | Suma del límite inferior de entropía, el error por la capacidad limitada del modelo y el error por la cantidad limitada de datos |

<!--en:02db57ea-->
| **Reparto óptimo para el presupuesto de cómputo** | $N^*(C) \propto C^{\frac{\beta}{\alpha+\beta}} \approx C^{0.5},\; D^*(C) \propto C^{0.5}$ | Aumentar $N$ y $D$ en la misma proporción que $\sqrt{C}$ y mantener la relación $D^* / N^* \approx 20\text{ tokens/param}$ |

<!--en:93494dbf-->
| **Desplazamiento del óptimo al incluir la inferencia** | Minimizar $6 N D + 2 N D_{\text{inf}}$ a lo largo de la curva $\mathcal{L}(N,D)=\mathcal{L}_0$ | Entrenar modelos más pequeños con $200\text{--}2{,}000\text{ tokens/param}$ para reducir considerablemente el costo de atender solicitudes de inferencia |
