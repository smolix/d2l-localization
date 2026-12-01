<!--en:641953e1-->
# Generalización en el aprendizaje profundo

<!--en:d6e3203f-->
En la :numref:`sec_generalization_basics`, un polinomio de grado 19 con $20$ parámetros interpoló $20$ puntos de datos con ruido, pero en los datos de prueba produjo errores enormes. Según esa intuición clásica, el perceptrón multicapa (en inglés, multilayer perceptron, MLP) que usamos para Fashion-MNIST en la :numref:`sec_mlp-implementation`, con $203{,}530$ parámetros para $60{,}000$ imágenes de entrenamiento ($3.4$ parámetros por imagen), debería presentar un sobreajuste (en inglés, overfitting) considerable, sobre todo si lo entrenamos hasta que interpole todas y cada una de las imágenes de entrenamiento. Sin embargo, alcanzó una exactitud del $\sim 87\%$ en imágenes que nunca había visto. Como veremos más adelante, incluso si entrenamos la misma arquitectura con solo $1{,}000$ imágenes hasta alcanzar una exactitud de entrenamiento del $100\%$, clasifica correctamente alrededor del $80\%$ de las imágenes que nunca ha visto.

<!--en:9eb3bf99-->
Entender por qué generalizan las redes muy sobreparametrizadas es uno de los principales problemas abiertos del aprendizaje automático actual. En esta sección combinamos experimentos controlados con resultados exactos para modelos que podemos analizar matemáticamente. Así identificamos cuatro aspectos fundamentales del problema:

<!--en:252d352b-->
1. **Memorización de etiquetas aleatorias:** Los MLP estándar alcanzan con facilidad una exactitud de entrenamiento del $100\%$ con etiquetas completamente aleatorias :cite:`zhang2021understanding`. Esto demuestra que las cotas clásicas de capacidad independientes de la distribución, como las basadas en la dimensión VC, no explican por qué estos modelos generalizan cuando se entrenan con las etiquetas verdaderas.

<!--en:2960a683-->
2. **Doble descenso:** Al aumentar la anchura de la capa oculta hasta superar el umbral de interpolación $h = n$, observamos un pico en el error de prueba justo en $h = n$, donde la matriz de características es casi singular. Después se produce un *segundo descenso* porque los parámetros adicionales permiten elegir interpoladores de menor norma :cite:`Belkin.Hsu.Ma.ea.2019`.

<!--en:749683d0-->
3. **Sesgo implícito del descenso de gradiente:** En un sistema lineal con infinitas soluciones de pérdida nula, el descenso de gradiente que parte de cero selecciona automáticamente el interpolador de norma mínima con la pérdida cuadrática. Con datos linealmente separables y pérdida logística, la dirección del vector de pesos converge a la normal al separador de margen máximo :cite:`Soudry.Hoffer.Nacson.ea.2018`.

<!--en:847ab152-->
4. **Aprendizaje de la señal antes que el ruido y parada temprana:** En conjuntos de datos con ruido, el descenso de gradiente ajusta los patrones estructurados sin ruido mucho antes de memorizar las etiquetas alteradas :cite:`Arpit.Jastrzebski.Ballas.ea.2017`. Por eso, la *parada temprana* (en inglés, early stopping) es un regularizador muy eficaz.

<!--en:0083e8bb-->
## Memorización y capacidad

<!--en:3ed959a8-->
### Etiquetas aleatorias

<!--en:ff98899d-->
Para medir la capacidad de memorización por sí sola, seguimos el método de :citet:`zhang2021understanding`. Extraemos $2{,}000$ imágenes del conjunto de entrenamiento de Fashion-MNIST ($1{,}000$ para entrenamiento y $1{,}000$ para validación) y $2{,}000$ imágenes de prueba. Definimos las clases auxiliares `ArrayData` y `Tracker`, junto con un `MLP` de 256 unidades con inicialización de He. Entrenamos el modelo dos veces durante 200 épocas cada vez, primero con las etiquetas verdaderas (`fraction=0`) y después con etiquetas completamente aleatorias (`fraction=1`):

<!--en:6639dbaf-->
Dos clases auxiliares sencillas facilitan los experimentos que siguen. `ArrayData` agrupa los datos de los arrays de NumPy en minilotes (en inglés, minibatches) y baraja los ejemplos durante el entrenamiento. `Tracker` hereda de `Trainer` y registra en cada época la exactitud de cada conjunto de datos que incluyamos con su nombre en un diccionario.

<!--en:bee31f7e-->
Usamos el mismo MLP de 256 unidades con activación ReLU de la :numref:`sec_mlp-implementation`. Esta vez usamos la inicialización de He (:numref:`subsec_he_init`) en lugar de `std=0.01` para que el entrenamiento avance desde la época 1. Los sesgos se inicializan en cero y las entradas se aplanan de antemano.

<!--en:48189174-->
Ahora definimos `corrupt(y, fraction, rng)` para sustituir cada etiqueta de entrenamiento por una clase elegida al azar con distribución uniforme en $\{0, \ldots, 9\}$. La probabilidad de sustituir cada etiqueta es `fraction`. Entrenamos `MLP(num_hiddens=256, lr=0.1)` durante $200$ épocas con `fraction = 0` (etiquetas verdaderas) y con `fraction = 1` (etiquetas completamente aleatorias). Representamos la evolución de la exactitud tanto en entrenamiento como en prueba:

<!--en:03e58df0-->
Veamos qué muestran las dos ejecuciones de entrenamiento:

<!--en:18ad0d53-->
- Con las **etiquetas verdaderas**, la exactitud de entrenamiento alcanza el $100\%$ entre las épocas 60 y 90, mientras que la exactitud de prueba se estabiliza por encima del $80\%$, incluso con solo $1{,}000$ imágenes de entrenamiento.

<!--en:fd3c32cc-->
- Con **etiquetas completamente aleatorias**, la misma arquitectura y el mismo optimizador también alcanzan una exactitud de entrenamiento del $100\%$, aunque tardan algo más (entre $\sim 120$ y $150$ épocas). La exactitud de prueba se mantiene en el $10\%$, el nivel que se obtiene al clasificar al azar.

<!--en:43366802-->
### Límites de las cotas de capacidad y papel del sesgo inductivo

<!--en:a90b446d-->
Con etiquetas aleatorias, el MLP alcanza un error de entrenamiento nulo ($\epsilon_{\mathcal{S}}(f) = 0$), aunque el verdadero error poblacional es $\epsilon(f) = 0.90$. Consideremos *cualquier* cota independiente de la distribución de la forma $\epsilon(f) \leq \epsilon_{\mathcal{S}}(f) + B(\mathcal{F}, n, \delta)$. Si, para un tamaño de muestra y un nivel de confianza fijos, el término adicional solo depende de la clase de hipótesis $\mathcal{F}$, debe cumplirse $B(\mathcal{F}, n, \delta) \geq 0.90$. Por eso, la cota tampoco ofrece una garantía útil con las etiquetas verdaderas (ejercicio :exref:`ex_generalization-deep-complexity`).

<!--en:f8ea95b9-->
Según el *teorema de que no hay almuerzo gratis* (en inglés, no free lunch theorem) :cite:`Wolpert.1996`, ningún algoritmo de aprendizaje puede generalizar en todas las distribuciones. La generalización depende de que su *sesgo inductivo* (en inglés, inductive bias) concuerde con la estructura de los datos reales. Este sesgo determina qué función interpolante prefiere el algoritmo entre las infinitas posibles. Por ejemplo, el clasificador del vecino más cercano interpola el $100\%$ de los datos de entrenamiento y, aun así, generaliza bien siempre que las entradas cercanas compartan etiqueta :cite:`Cover.Hart.1967`.

<!--en:60598fcf-->
## Doble descenso

<!--en:2b6cd1b4-->
### El umbral de interpolación y el condicionamiento

<!--en:c79c8e74-->
¿Qué ocurre cuando la anchura $h$ de la capa oculta supera el tamaño de la muestra $n$? Probemos un modelo de *características aleatorias* (en inglés, random features) fácil de analizar :cite:`Rahimi.Recht.2007`. Mantenemos fijos los pesos de la primera capa $\mathbf{W}^{(1)} \in \mathbb{R}^{784 \times 10000}$ tras la inicialización de He. Centramos las imágenes respecto a la media de las $n = 1{,}000$ imágenes de entrenamiento y calculamos de antemano las $10{,}000$ características ReLU aleatorias para entrenamiento y prueba (`H` y `H_test`). Representamos las etiquetas mediante una matriz con codificación one-hot `Y` y definimos `error(H, W2, y)`:

<!--en:63bf0de5-->
Probamos 15 valores de la anchura `h` de la capa oculta, de $50$ a $10{,}000$. Para ajustar los pesos de salida $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$, usamos las primeras `h` columnas de características `H[:, :h]` y calculamos la solución de norma mínima por mínimos cuadrados (`np.linalg.lstsq`). En cada ajuste registramos el menor valor singular en `s_min[h]` y la norma de Frobenius de la matriz de pesos en `norm[h]`:

<!--en:d3163073-->
Así obtenemos la conocida curva de *doble descenso* :cite:`Belkin.Hsu.Ma.ea.2019`:

<!--en:693834c8-->
1. **Curva clásica en U ($h < n$):** El error de prueba baja del $\sim 30\%$ con $h = 50$ al $\sim 23\%$ cerca de $h = 200$. Después se dispara hasta el $\sim 90\%$ justo en el *umbral de interpolación* $h = n = 1{,}000$.

<!--en:702d0898-->
2. **Segundo descenso ($h > n$):** A medida que $h$ supera $n = 1{,}000$ y crece hasta $10{,}000$, todos los modelos interpolan el conjunto de entrenamiento. Aun así, el error de prueba vuelve a caer hasta el $\sim 20\%$, por debajo del error del mejor modelo subparametrizado.

<!--en:806231fe-->
¿Por qué se dispara el error de prueba en $h = n$ y vuelve a bajar cuando $h \gg n$? Examinemos el menor valor singular $s_{\min}$ de $\mathbf{H}_{:, :h}$ y la norma de Frobenius $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$:

<!--en:f2d17f43-->
Cuando $h = n = 1{,}000$, $\mathbf{H}$ es una matriz cuadrada de $1000 \times 1000$ cuyo menor valor singular $s_{\min}$ es muy pequeño. Al calcular la única solución exacta $\mathbf{H}^{-1}\mathbf{Y}$, se divide la componente del ruido de las etiquetas en esa dirección por $s_{\min}$. Así, la norma $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ alcanza valores de cientos o más. Cuando $h \gg n$, las columnas adicionales dan lugar, para cada salida, a un subespacio afín de dimensión $(h - n)$ formado por interpoladores exactos. Así, la solución de *norma mínima* puede evitar las direcciones mal condicionadas y reducir $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ hasta $\sim 2$. De hecho, si mantenemos fijo $h = 1{,}000$ y duplicamos el tamaño del conjunto de entrenamiento de $n = 500$ a $n = 1{,}000$, el ajuste sin regularización cae justo en el umbral $h = n$ y el error de prueba *sube* del $\sim 30\%$ al $85\text{--}90\%$:

<!--en:4cab65f5-->
## Sesgo implícito del descenso de gradiente

<!--en:407a21a4-->
El segundo descenso se produjo porque `lstsq` eligió el interpolador de *norma mínima* entre infinitas soluciones con pérdida nula. Lo notable es que el propio descenso de gradiente tiene esa misma preferencia. Se trata de un *sesgo implícito* (o *regularización implícita*) que actúa incluso sin un término de penalización explícito.

<!--en:e6918419-->
### Interpolación de norma mínima con pérdida cuadrática

<!--en:f0ff2f79-->
En un sistema lineal sobreparametrizado $\mathbf{H}\mathbf{w} = \mathbf{y}$ ($h > n$, con filas linealmente independientes), el único interpolador de norma mínima es $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$.

<!--en:6f79f12a-->
**Proposición.** El descenso de gradiente aplicado a $L(\mathbf{w}) = \frac{1}{2}\|\mathbf{H}\mathbf{w} - \mathbf{y}\|_2^2$, con punto inicial $\mathbf{w}_0 = \mathbf{0}$ y un tamaño de paso que garantice la convergencia, converge al interpolador de norma mínima $\mathbf{w}^\star$.

<!--en:62e29c84-->
**Demostración.** Cada gradiente $\nabla L(\mathbf{w}) = \mathbf{H}^\top(\mathbf{H}\mathbf{w} - \mathbf{y})$ pertenece al espacio fila de $\mathbf{H}$. Si partimos de $\mathbf{w}_0 = \mathbf{0}$, tanto los vectores sucesivos $\mathbf{w}_t$ como su límite $\mathbf{w}_{\infty} = \mathbf{H}^\top\mathbf{a}$ pertenecen al espacio fila de $\mathbf{H}$ (:numref:`fig_mdl-mlp-min-norm`). Como $\mathbf{H}\mathbf{w}_{\infty} = \mathbf{H}\mathbf{H}^\top\mathbf{a} = \mathbf{y}$, obtenemos $\mathbf{a} = (\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$ y $\mathbf{w}_{\infty} = \mathbf{w}^\star$. Para cualquier otro interpolador $\mathbf{w}^\star + \mathbf{v}$ se cumple $\mathbf{H}\mathbf{v} = \mathbf{0}$, de modo que $\mathbf{v} \perp \mathbf{w}^\star$. Por tanto, el cuadrado de su norma vale $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$ y su norma es estrictamente mayor que la del interpolador de norma mínima. $\blacksquare$

<!--en:3127daa2-->
![En un sistema lineal subdeterminado con una sola ecuación $\mathbf{h}^\top\mathbf{w} = y$, el descenso de gradiente avanza en dirección perpendicular al hiperplano de soluciones. Por eso, si parte de $\mathbf{0}$ (azul), llega a la solución de norma mínima $\mathbf{w}^\star$. Si parte de $\mathbf{w}_0 \neq \mathbf{0}$ (naranja), conserva la componente de $\mathbf{w}_0$ en el espacio nulo.](../img/mdl-mlp-min-norm.svg)

<!--en:b74f1d51-->
Comprobemos esta proposición numéricamente en un sistema de $20$ ecuaciones con $100$ incógnitas. Comparemos la inicialización en $\mathbf{w}_0 = \mathbf{0}$ con una inicialización aleatoria:

<!--en:f71ad080-->
### Clasificación de margen máximo con pérdida logística

<!--en:13a028a2-->
Con datos de clasificación binaria linealmente separables ($y_i \in \{-1, +1\}$) y pérdida logística (entropía cruzada) $\sum_i \log(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i))$, se cumple que $\|\mathbf{w}_t\|_2 \to \infty$ cuando $t \to \infty$. :citet:`Soudry.Hoffer.Nacson.ea.2018` demostraron que la *dirección* $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ converge, a una tasa de $1/\log t$, a la normal al *separador de margen máximo* de la máquina de vectores de soporte de margen duro (en inglés, hard-margin support vector machine, SVM) (:numref:`fig_mdl-mlp-max-margin`). Esto se debe a que los vectores de soporte con los márgenes más pequeños dominan la cola de $\log(1 + e^{-m})$, que decrece exponencialmente. En el ejercicio :exref:`ex_generalization-deep-implicit-bias` se estudia cómo el cambio de escala de las capas complica la medición de los márgenes mediante la norma de los parámetros en redes ReLU multicapa.

<!--en:15bbbbb2-->
![En la regresión logística con datos linealmente separables, el descenso de gradiente hace girar $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ hacia la normal al hiperplano de margen máximo (izquierda). La dirección converge a un ritmo logarítmico y sigue cambiando mucho después de que la exactitud de entrenamiento alcance el $100\%$ (derecha).](../img/mdl-mlp-max-margin.svg)

<!--en:99fdd486-->
## Parada temprana

<!--en:fcf4a76f-->
Incluso cuando un MLP tiene capacidad suficiente para memorizar etiquetas alteradas, el descenso de gradiente aprende *primero los patrones estructurados sin ruido* y memoriza *mucho después el ruido en las etiquetas* :cite:`Arpit.Jastrzebski.Ballas.ea.2017`. Reasignemos al azar el $20\%$ de las etiquetas del conjunto de entrenamiento de $1{,}000$ imágenes. Durante 200 épocas, midamos por separado la exactitud en los ejemplos de entrenamiento que conservan la etiqueta correcta, en los que quedan mal etiquetados (según la etiqueta incorrecta que recibieron) y en las $1{,}000$ imágenes de validación con etiquetas correctas:

<!--en:e81d015c-->
En la época 20, el MLP ya clasifica correctamente más del $80\%$ de las imágenes de entrenamiento con etiquetas correctas y ha memorizado menos del $20\%$ de las etiquetas erróneas. La exactitud de validación alcanza su máximo en esta fase inicial y disminuye cuando el MLP memoriza el ruido en las últimas épocas. Con la *parada temprana*, detenemos el entrenamiento cuando transcurre un número determinado de épocas sin que mejore el rendimiento de validación. Llamamos *paciencia* (en inglés, patience) a ese número de épocas (véase el ejercicio :exref:`ex_generalization-deep-patience`). A continuación, restauramos el checkpoint con el mejor resultado de validación. Así recuperamos varios puntos porcentuales de exactitud de prueba y ahorramos recursos de cálculo. En mínimos cuadrados lineales, la parada temprana tiene un efecto análogo al del decaimiento de pesos (en inglés, weight decay) con penalización $\ell_2$ (véase el ejercicio :exref:`ex_generalization-deep-early-stopping-ridge`):

<!--en:bb6d2653-->
Una excepción conocida a la parada temprana es el *grokking* :cite:`Power.Burda.Edwards.ea.2022` (véanse la :numref:`fig_grokking` y el ejercicio :exref:`ex_generalization-deep-grokking`). En tareas algorítmicas pequeñas, como la suma modular, las redes entrenadas con decaimiento de pesos memorizan rápidamente la tabla de entrenamiento. La exactitud de validación se mantiene cerca del nivel del azar durante un tiempo $100\times$ mayor y luego sube de golpe al $100\%$.

<!--en:e316326b-->
![Grokking (:citet:`Power.Burda.Edwards.ea.2022`). En aritmética modular, la exactitud de entrenamiento alcanza su máximo en $\sim 10^3$ pasos. Solo después de $\sim 10^5$ pasos se observa el salto en la exactitud de validación que indica que la red generaliza.](../img/mdl-mlp-grokking.svg)

<!--en:30ac03ff-->
## Resumen

<!--en:65b03958-->
Las redes neuronales sobreparametrizadas pueden memorizar etiquetas completamente aleatorias y, aun así, generalizar bien con datos estructurados. Por eso, las cotas de capacidad independientes de la distribución no aportan información y la explicación debe buscarse en el sesgo inductivo. En mínimos cuadrados con características aleatorias, el error de prueba se dispara en el umbral de interpolación $h = n$ porque el menor valor singular $s_{\min}(\mathbf{H})$ es tan pequeño que la norma $\|\mathbf{W}^{(2)}\|$ aumenta mucho. El error de prueba desciende por segunda vez para $h \gg n$ porque la interpolación de norma mínima reparte los pesos entre características redundantes. Al partir de cero, el descenso de gradiente encuentra automáticamente este interpolador de norma mínima con la pérdida cuadrática. Con la pérdida logística, la dirección del vector de pesos converge a la normal al separador de margen máximo. Como el descenso de gradiente también ajusta los patrones coherentes antes de memorizar las etiquetas alteradas, la parada temprana basada en un conjunto de validación actúa como un regularizador sencillo y eficaz.

<!--en:2294243a-->
## Ejercicios

<!--en:6e0d4f0a-->
1. **Límites de las medidas de complejidad.** Considere una cota de generalización válida para cualquier distribución de datos. Con probabilidad de al menos $1 - \delta$ al extraer $n$ ejemplos de entrenamiento, todo clasificador $f$ de una clase $\mathcal{F}$ satisface

    $$\epsilon(f) \leq \epsilon_\mathcal{S}(f) + B(\mathcal{F}, n, \delta).$$

    Aquí $\epsilon(f)$ es el error poblacional y $\epsilon_\mathcal{S}(f)$ es el error de entrenamiento. El término $B$ depende solo de $\mathcal{F}$, $n$ y $\delta$, al igual que el término $c\sqrt{(v + \log(1/\delta))/n}$ de la cota VC. En el texto vimos cómo el argumento de las etiquetas aleatorias pone de manifiesto los límites de una cota de este tipo para 1000 imágenes.
    1. Suponga que el entrenamiento también encuentra un clasificador de $\mathcal{F}$ con error de entrenamiento nulo en las 60 000 imágenes de entrenamiento de Fashion-MNIST cuando las etiquetas se eligen al azar con distribución uniforme, como observaron :citet:`zhang2021understanding` en clasificadores de imágenes. ¿Qué cota inferior se deduce para $B(\mathcal{F}, 60{,}000, \delta)$? ¿Qué garantiza entonces la cota de generalización para la red entrenada con las etiquetas verdaderas?
    1. En muchas cotas posteriores, el segundo término puede depender del clasificador que se obtiene al entrenar, por ejemplo, a través de la norma de sus pesos o de sus márgenes en los ejemplos de entrenamiento. ¿Qué paso del argumento deja de ser válido? ¿Cómo debe comportarse esa magnitud en el entrenamiento con etiquetas aleatorias para que la cota aporte información en el caso de las etiquetas verdaderas?
   :exlabel:`ex_generalization-deep-complexity`

<!--en:6c2fa552-->
1. [code] **Parada basada en la paciencia.** `FashionMNIST` usa el conjunto de prueba de Fashion-MNIST como datos de validación. Reserve en su lugar 10 000 imágenes de entrenamiento como conjunto de validación. Entrene un MLP con una capa oculta de 256 unidades, como en la :numref:`sec_mlp-implementation`, con las imágenes restantes durante un número fijo de épocas suficiente para que el modelo se sobreajuste. Registre la pérdida de validación y la exactitud de prueba al final de cada época. Una regla de parada con tolerancia $\theta$ y paciencia $k$ detiene el entrenamiento cuando transcurren $k$ épocas consecutivas sin que la pérdida de validación disminuya en más de $\theta$ respecto del mejor valor previo. La regla conserva entonces los parámetros de la época con la menor pérdida de validación hasta ese momento.
    1. Fije $\theta$ y aplique la regla a las curvas registradas para $k \in \{1, 5, 20\}$. Para cada $k$, indique la época en que se detiene el entrenamiento, la época cuyos parámetros se conservan y la exactitud de prueba en ambas.
    1. ¿Cómo depende de $k$ la exactitud de prueba en la época cuyos parámetros se conservan? Relacione esta dependencia con las fluctuaciones de la pérdida de validación de una época a otra.

    *Adaptado de Michael Nielsen,
    [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap3.html),
    capítulo 3.*
   :exlabel:`ex_generalization-deep-patience`

<!--en:31c4eb74-->
1. [code] **Decaimiento de pesos en el umbral.** Sustituya el ajuste de norma mínima del experimento de doble descenso por la solución de la regresión ridge $\mathbf{W}^{(2)} = (\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
   \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top\mathbf{Y}$ de la :numref:`sec_weight_decay`. Al igual que en esa sección, se promedia el error cuadrático sobre los $n$ ejemplos.
    1. Represente el error de prueba en función de la anchura para $\lambda \in \{10^{-5},
       10^{-3}, 10^{-1}\}$. ¿Qué ocurre con el pico en $h = n$?
    1. Demuestre que la solución de la regresión ridge tiende a la solución de norma mínima cuando $\lambda \to 0$ para $h > n$. Como ayuda, escriba $(\frac{1}{n}\mathbf{H}^\top\mathbf{H} + \lambda
       \mathbf{I})^{-1}\frac{1}{n}\mathbf{H}^\top =
       \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top + n\lambda \mathbf{I})^{-1}$.
    1. Para cada anchura, elija $\lambda$ con las 1000 imágenes de validación. ¿Sigue presentando dos descensos la curva de error del modelo tras este ajuste?

<!--en:2d7b934c-->
1. **Parada temprana y decaimiento de pesos.** ● La parada temprana limita el número de épocas de entrenamiento, mientras que el decaimiento de pesos limita la magnitud de los pesos. Los mínimos cuadrados lineales permiten precisar esta relación. Suponga que $\mathbf{X}^\top\mathbf{X}/n$ tiene valores propios $\mu_i > 0$ y que $\mathbf{w}^*$ minimiza $L(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$. Aplique el descenso de gradiente a $L$ a partir de $\mathbf{w}_0 = \mathbf{0}$ con una tasa de aprendizaje $\eta < 1/\max_i \mu_i$.
    1. Demuestre que, tras $t$ pasos, la coordenada de $\mathbf{w}_t$ en la dirección del $i$-ésimo vector propio es igual a $1 - (1 - \eta\mu_i)^t$ veces la coordenada correspondiente de $\mathbf{w}^*$.
    1. En el minimizador de $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|^2$, esa misma coordenada se multiplica por $\mu_i/(\mu_i + \lambda)$ (véase la :numref:`subsec_wd-shrinkage`). ¿Para qué valor de $\lambda$, en función de $\eta$ y $t$, coinciden aproximadamente los dos factores tanto en las direcciones con $\eta\mu_i t \ll 1$ como en aquellas con $\eta\mu_i t \gg 1$?

    *Adaptado de Ian Goodfellow, Yoshua Bengio y Aaron Courville,
    [Deep Learning](https://www.deeplearningbook.org/contents/regularization.html),
    sección 7.8.*
   :exlabel:`ex_generalization-deep-early-stopping-ridge`

<!--en:f73ebc79-->
1. **Sesgo implícito de la pérdida logística.** ● Con datos linealmente separables, el descenso de gradiente con pérdida logística hace que la dirección del vector de pesos converja a la normal al separador de margen máximo :cite:`Soudry.Hoffer.Nacson.ea.2018`. Considere etiquetas $y_i \in \{-1, +1\}$.
    1. Para un predictor lineal $f(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}$, demuestre que, si los datos son separables, la pérdida $\sum_i \log\left(1 + \exp(-y_i \mathbf{w}^\top\mathbf{x}_i)\right)$ es positiva para todo $\mathbf{w}$, pero su ínfimo es cero. Deduzca que $\|\mathbf{w}_t\|$ crece sin límite cuando el descenso de gradiente hace que la pérdida tienda a cero. Por tanto, solo la dirección $\mathbf{w}_t/\|\mathbf{w}_t\|$ puede converger.
    1. Para una red ReLU de dos capas $f(\mathbf{x}) = \sum_j v_j \max(0, \mathbf{w}_j^\top\mathbf{x})$, demuestre que sustituir $(\mathbf{w}_j, v_j)$ por $(c_j\mathbf{w}_j, v_j/c_j)$ con $c_j > 0$ deja $f$ inalterada. Halle el ínfimo de $\sum_j (\|\mathbf{w}_j\|^2 + v_j^2)$ entre todos estos cambios de escala e indique cuándo se alcanza. Explique por qué el margen que se mide con la norma de los parámetros de la red, a diferencia del que se mide con $\|\mathbf{w}\|$ en el predictor lineal, no depende únicamente de la función $f$.
   :exlabel:`ex_generalization-deep-implicit-bias`

<!--en:17eab2c6-->
1. [extended] **Grokking.** ●● Reproduzca el experimento de :citet:`Power.Burda.Edwards.ea.2022`. Entrene una red pequeña (los autores usan un Transformer de dos capas, pero también funciona un MLP ancho con pares de vectores one-hot) para predecir $c = (a + b) \bmod 97$ a partir del par $(a, b)$. Elija al azar el 50 % de todos los pares y úselos para entrenar la red con decaimiento de pesos durante $10^5$ pasos o más. Represente la exactitud de entrenamiento y la de validación en función del logaritmo del número de pasos. Compare las curvas con la :numref:`fig_grokking`. ¿Cómo varía el tiempo que tarda la red en generalizar al cambiar la fracción de pares que se usa para el entrenamiento o la intensidad del decaimiento de pesos?
   :exlabel:`ex_generalization-deep-grokking`

<!--en:d3ba6d68-->
[Discusiones](https://d2l.discourse.group/t/7473)

<!--en:9329a875-->
Generalización en el aprendizaje profundo<br>**memorización de etiquetas aleatorias · doble descenso · sesgo implícito hacia la norma mínima y el margen máximo · parada temprana y grokking**

<!--en:55236420-->
::: {.slide title="La paradoja de la sobreparametrización en el aprendizaje profundo"}

<!--en:553a1a5a-->
[Intuición clásica frente a intuición moderna]{.kicker}

<!--en:ee76a4d4-->
- **Umbral clásico ($p / n = 1.0$):** Un polinomio de grado 19 ($p = 20$) que interpola $n = 20$ puntos con ruido presenta fuertes oscilaciones (MSE de prueba $\geq 10^5$, frente a $0.01$ para el polinomio cúbico verdadero).

<!--en:a290b741-->
- **MLP sobreparametrizados ($p \gg n$):** El MLP de 256 unidades ($p = 203{,}530$) alcanza una exactitud de prueba del $\sim 87\%$ al entrenarlo con $n = 60{,}000$ imágenes ($p/n = 3.4$). La exactitud de prueba llega al $\approx 80\%$ al entrenarlo con $n = 1{,}000$ imágenes ($p/n = 203.5$), con una exactitud de entrenamiento del $100\%$.

<!--en:4194577f-->
- **La incógnita:** Para explicar por qué el modelo generaliza con $p/n = 203.5$, hay que examinar su capacidad, el condicionamiento en $h = n$ y el sesgo implícito del SGD.

<!--en:15f29f2f-->
::: {.slide title="Experimento 1: memorización de etiquetas aleatorias frente a etiquetas verdaderas"}

<!--en:7c5e26a4-->
[Memorización y capacidad]{.kicker}

<!--en:38a596cb-->
Como en el experimento de Zhang et al. (2017), se entrena el MLP de 256 unidades con inicialización de He ($203{,}530$ parámetros) durante $200$ épocas con $n = 1{,}000$ imágenes de Fashion-MNIST. En un entrenamiento se usan las etiquetas verdaderas y en el otro se eligen las etiquetas al azar con distribución uniforme:

<!--en:45396116-->
- **Etiquetas verdaderas (`fraction = 0`):** La exactitud de entrenamiento alcanza el $100\%$ entre las épocas 60 y 90, mientras que la de prueba se estabiliza por encima del $80\%$.

<!--en:d944e4ea-->
- **Etiquetas aleatorias (`fraction = 1`):** Con la misma red y la misma tasa de aprendizaje del SGD, también se alcanza **el $100\%$ de exactitud de entrenamiento** (en $\sim 120$-$150$ épocas). La exactitud de prueba se mantiene en el $10\%$, el nivel del azar.

<!--en:3bc6fc35-->
::: {.slide title="Por qué las cotas de capacidad independientes de la distribución no aportan información"}

<!--en:d950441c-->
[Memorización y capacidad · Teoría]{.kicker}

<!--en:551d9ac6-->
- **El número de parámetros por sí solo no basta:** Si se aproxima la dimensión VC por el número de parámetros, $v \approx p = 203{,}530$, con $n = 60{,}000$ ejemplos se obtiene $\sqrt{p/n} \approx 1.84 > 1$.

<!--en:ca0aa3db-->
- **Las etiquetas aleatorias dejan sin valor *toda* cota de clase que ignore las etiquetas:** Para un nivel de confianza fijo, $B(\mathcal{F}, n, \delta)$ solo depende de la clase de funciones $\mathcal{F}$ y del tamaño de la muestra $n$. Si se alcanza $\epsilon_{\mathcal{S}}(f) = 0$ con etiquetas aleatorias ($\epsilon(f) = 0.90$), entonces debe cumplirse $B(\mathcal{F}, n, \delta) \ge 0.90$ también con las etiquetas verdaderas.

<!--en:0c3fa671-->
::: {.slide title="El teorema de que no hay almuerzo gratis y el papel del sesgo inductivo"}

<!--en:b7e2d2c7-->
[Sesgo inductivo]{.kicker}

<!--en:16b4b38c-->
- **Teorema de que no hay almuerzo gratis (Wolpert, 1996):** Al promediar con igual peso todos los etiquetados posibles de las entradas no vistas, todos los algoritmos de aprendizaje tienen exactamente el mismo error de prueba esperado.

<!--en:3fc66d3e-->
- **Interpolación $\neq$ sobreajuste:** El clasificador del vecino más cercano alcanza el $100\%$ de exactitud de entrenamiento. A medida que crece la muestra, el vecino más cercano se aproxima a la entrada de prueba. Si las probabilidades de las clases varían de forma continua en su entorno, el error de prueba asintótico es $\le 2\epsilon^\star$.

<!--en:0c91e187-->
- **Sesgo inductivo del aprendizaje profundo:** En los MLP sobreparametrizados, el SGD ajusta la señal coherente antes que el ruido. En los modelos lineales estudiados, el sesgo implícito favorece la norma mínima o el margen máximo, según la pérdida.

<!--en:7d6c645e-->
::: {.slide title="Curva clásica en U del error de prueba por el compromiso entre sesgo y varianza frente a la sobreparametrización"}

<!--en:3103dfad-->
[Del régimen clásico al moderno]{.kicker}

<!--en:5b849fbd-->
En el régimen clásico de subparametrización ($h < n$), al aumentar la capacidad disminuye el error de entrenamiento, mientras que el error de prueba describe una curva en U:

<!--en:05bb43c4-->
- **Subajuste (lado izquierdo de la U):** Muy pocas características para captar la señal verdadera

<!--en:0424cf8d-->
- **Sobreajuste al acercarse a $h = n$ (lado derecho de la U):** Con apenas los parámetros necesarios para interpolar los $n$ puntos con ruido, el modelo se ve obligado a oscilar con gran amplitud entre los ejemplos de entrenamiento.

<!--en:3a5469f7-->
- **Más allá de la gráfica:** ¿Qué ocurre cuando la anchura $h$ *supera* el tamaño de la muestra $n$ ($h \gg n$) y, entre los infinitos interpoladores con error nulo, se elige el de **norma mínima**?

<!--en:dee8e5b3-->
::: {.slide title="Doble descenso en mínimos cuadrados con características aleatorias"}

<!--en:b009b6bf-->
[Doble descenso · Experimento]{.kicker}

<!--en:c567aad3-->
Se fijan los pesos aleatorios de una capa ReLU con inicialización de He y se calcula su salida $\mathbf{H} = \mathrm{ReLU}((\mathbf{X} - \bar{\mathbf{x}})\mathbf{W}^{(1)}) \in \mathbb{R}^{n \times h}$ para $n = 1{,}000$ imágenes. Para ajustar $\mathbf{W}^{(2)} \in \mathbb{R}^{h \times 10}$, se calcula la solución de norma mínima por mínimos cuadrados (`np.linalg.lstsq`) para distintas anchuras $h \in [50, 10{,}000]$:

<!--en:ca5a9411-->
- **Curva clásica en U ($h < 1{,}000$):** El error de prueba baja al $\sim 23\%$ en $h = 200$ y luego se dispara hasta el $\sim 90\%$ justo en el **umbral de interpolación** $h = n = 1{,}000$.

<!--en:2bd65166-->
- **Segundo descenso ($h > 1{,}000$):** Una vez superado $h = n$, el error de entrenamiento se mantiene en $0$, pero el error de prueba cae hasta el $\sim 20\%$ en $h = 10{,}000$, por debajo del error del mejor modelo con $h < n$.

<!--en:b8facbfc-->
::: {.slide title="Por qué se dispara el error de prueba en h = n: una matriz casi singular"}

<!--en:80d3b2cd-->
[Doble descenso · Condicionamiento]{.kicker}

<!--en:0f3bdc78-->
El menor valor singular $s_{\min}(\mathbf{H})$ y la norma de los pesos $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ explican tanto el pico del error de prueba en $h = n$ como su descenso cuando $h \gg n$:

<!--en:bb639f5f-->
- **En $h = n = 1{,}000$:** $\mathbf{H}$ es una matriz cuadrada de $1000 \times 1000$ y el sistema tiene una única solución exacta $\mathbf{W}^{(2)} = \mathbf{H}^{-1}\mathbf{Y}$. Las características aleatorias presentan direcciones casi colineales ($s_{\min} \sim 10^{-4}\text{--}10^{-2}$). Por eso, al invertir $\mathbf{H}$, la componente correspondiente del ruido de las etiquetas se divide por $s_{\min}$ y la norma $\|\mathbf{W}^{(2)}\|_{\textrm{F}}$ se dispara.

<!--en:9aeadd02-->
- **En $h = 10{,}000 \gg n$:** Para cada salida, las características adicionales dan lugar a un subespacio afín de dimensión $9{,}000$ formado por interpoladores exactos. Así, el ajuste de norma mínima reparte los pesos entre direcciones bien condicionadas ($\|\mathbf{W}^{(2)}\|_{\textrm{F}} \approx 2.2\text{--}2.4$).

<!--en:29673f34-->
::: {.slide title="Cuándo disminuye la exactitud de prueba al añadir datos de entrenamiento"}

<!--en:7b7a8540-->
[Doble descenso · Tamaño de la muestra]{.kicker}

<!--en:3d8e85c3-->
El sistema está mal condicionado a lo largo de la diagonal $h = n$. Por eso, si se aumenta el tamaño de la muestra $n$ y se mantiene *fija* la anchura de la capa oculta en $h = 1{,}000$, un modelo sobreparametrizado puede alcanzar el umbral de interpolación:

<!--en:c6b4cb7e-->
Con la anchura fija en $h = 1{,}000$ y $n = 500$ imágenes de entrenamiento, el modelo está en el régimen sobreparametrizado, lejos del umbral ($h = 2n$, error de prueba del $\sim 28\text{--}30\%$). Al duplicar el conjunto de entrenamiento hasta $n = 1{,}000$, se alcanza el umbral $h = n$ y el error de prueba sube al $85\text{--}89\%$. La regularización mediante una penalización ridge $\ell_2$ atenúa el efecto del factor $1/s_{\min}$ y elimina este pico.

<!--en:dc0cbaec-->
::: {.slide title="Sesgo implícito 1: ajuste de norma mínima en mínimos cuadrados"}

<!--en:66eaebe6-->
[Sesgo implícito · Pérdida cuadrática]{.kicker}

<!--en:aa3f1bc5-->
Para $h \gg n$, el interpolador de norma mínima que eligió `lstsq` generalizó bien. ¿Cómo se obtiene ese mismo interpolador sin un regularizador explícito? **El descenso de gradiente que parte de $\mathbf{w}_0 = \mathbf{0}$ lo encuentra automáticamente**.

<!--en:6b37eda1-->
- **Invariancia del espacio fila:** Cada paso de gradiente es una combinación lineal de las filas de $\mathbf{H}$. Si se parte de $\mathbf{w}_0 = \mathbf{0}$, el vector $\mathbf{w}_t = \mathbf{H}^\top\mathbf{a}_t$ permanece ortogonal a $\mathrm{null}(\mathbf{H})$ en cada iteración.

<!--en:f32160e9-->
- **Optimalidad por el teorema de Pitágoras:** Al converger ($\mathbf{H}\mathbf{w}^\star = \mathbf{y}$), se obtiene $\mathbf{w}^\star = \mathbf{H}^\top(\mathbf{H}\mathbf{H}^\top)^{-1}\mathbf{y}$. Cualquier otro interpolador $\mathbf{w}^\star + \mathbf{v}$ ($\mathbf{H}\mathbf{v} = \mathbf{0}$) tiene una norma estrictamente mayor. Su norma al cuadrado es $\|\mathbf{w}^\star\|_2^2 + \|\mathbf{v}\|_2^2$.

<!--en:fd37da4b-->
::: {.slide title="Verificación numérica del sesgo implícito hacia la solución de norma mínima"}

<!--en:8b4ea807-->
[Sesgo implícito · Verificación]{.kicker}

<!--en:159f438f-->
Tras $2{,}000$ pasos de descenso de gradiente sin regularización en un sistema subdeterminado de $20 \times 100$, se confirma el papel de la inicialización $\mathbf{w}_0$:

<!--en:bc89d438-->
- **Inicialización en $\mathbf{w}_0 = \mathbf{0}$:** El descenso de gradiente converge a la solución exacta de norma mínima $\mathbf{w}^\star$ (`distance to w* = 0.0`, norma inferior a $1$).

<!--en:e8a032cd-->
- **Inicialización aleatoria $\mathbf{w}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:** También se interpolan los datos (`residual` del orden del error de redondeo), pero se conserva la componente inicial en el espacio nulo $\mathbf{v}_0 \in \mathrm{null}(\mathbf{H})$. La norma final de los pesos supera en un factor mayor que $10\times$ la obtenida al partir de cero.

<!--en:cf945634-->
::: {.slide title="Sesgo implícito 2: dirección de margen máximo en clasificación"}

<!--en:71c999ed-->
[Sesgo implícito · Clasificación]{.kicker}

<!--en:5c3129a8-->
¿Qué sesgo implícito tiene el descenso de gradiente en un problema de clasificación con datos linealmente separables ($y_i \in \{-1, +1\}$) y pérdida logística (entropía cruzada) $\sum_i \log(1 + e^{-y_i \mathbf{w}^\top\mathbf{x}_i})$?

<!--en:04fe0a0e-->
- **La norma diverge y la dirección converge:** Como $\log(1 + e^{-m}) > 0$ para todo margen finito, $\|\mathbf{w}_t\|_2 \to \infty$, mientras que $\mathbf{w}_t / \|\mathbf{w}_t\|_2$ gira hacia la dirección normal al **separador de margen máximo** de la SVM de margen duro (Soudry et al., 2018).

<!--en:29a93567-->
- **Por qué siguen aumentando los márgenes tras alcanzar el $100\%$ de exactitud de entrenamiento:** Los ejemplos con los márgenes más pequeños dominan el gradiente porque la contribución de cada ejemplo decrece con su margen ($\propto e^{-y_i\mathbf{w}^\top\mathbf{x}_i}$). Así, el error de prueba puede seguir disminuyendo mucho después de que el error de entrenamiento llegue a $0$.

<!--en:9db6eafb-->
::: {.slide title="Sesgo temporal: el SGD ajusta la señal antes que el ruido"}

<!--en:a79ae95a-->
[Parada temprana · Dinámica]{.kicker}

<!--en:8444ac05-->
En conjuntos de datos con ruido, el descenso de gradiente aprende los patrones en un orden temporal marcado (Arpit et al., 2017). Se reasigna al azar el $20\%$ de las $1{,}000$ etiquetas de Fashion-MNIST (queda un $\sim 18\%$ de etiquetas incorrectas). Se registra por separado la exactitud en los ejemplos de entrenamiento con etiqueta correcta, en los que tienen etiqueta incorrecta y en las imágenes de validación con etiqueta correcta.

<!--en:8d9a2fe5-->
- **Épocas 1-20 (primero se aprende la señal):** Los gradientes de las imágenes bien etiquetadas apuntan en direcciones similares. Así, la exactitud de entrenamiento en esas imágenes supera el $80\%$, mientras que se memoriza menos del $20\%$ de las etiquetas incorrectas. La exactitud de validación alcanza aquí su máximo.

<!--en:77032a5d-->
- **Épocas 20-200 (fase de memorización):** A medida que disminuyen los residuos de los ejemplos bien etiquetados, el SGD ajusta incluso las etiquetas incorrectas que contradicen los patrones aprendidos. La exactitud en esas etiquetas llega al $\sim 100\%$ y, como consecuencia, la exactitud de validación baja varios puntos.

<!--en:f4790bfe-->
::: {.slide title="La parada temprana y su excepción: el grokking"}

<!--en:33b8ba30-->
[Parada temprana frente a grokking]{.kicker}

<!--en:aecaebc9-->
Con la *parada temprana*, se detiene el entrenamiento cuando deja de mejorar el rendimiento de validación durante el intervalo de paciencia. Se recupera el mejor checkpoint de validación para evitar la memorización del ruido en las últimas épocas. En tareas algorítmicas con decaimiento de pesos puede observarse el fenómeno opuesto (*grokking*, Power et al., 2022).

<!--en:12d0dddf-->
- **La parada temprana como regresión ridge implícita:** En mínimos cuadrados lineales, detener el entrenamiento tras $t$ pasos con tasa de aprendizaje $\eta$ tiene un efecto similar al del decaimiento de pesos $\ell_2$ con $\lambda \approx 1/(\eta t)$.

<!--en:682d8142-->
- **La excepción del grokking (derecha):** En la suma modular $(a + b) \bmod 97$ con decaimiento de pesos, la exactitud de entrenamiento ya alcanza el $100\%$ al cabo de $10^3$ pasos. La exactitud de validación se mantiene en el nivel del azar hasta que salta al $100\%$ a los $10^5$ pasos.

<!--en:54ad670e-->
::: {.slide title="Repaso de conceptos: capacidad, condicionamiento y sesgo implícito"}

<!--en:ffcb46a8-->
[Repaso]{.kicker}

<!--en:aad3af10-->
Comprobar la comprensión de los fenómenos de generalización en los modelos modernos

<!--en:7244ade2-->
1. **Cálculo con etiquetas alteradas:** Se reasigna el $20\%$ de un total de $1{,}000$ etiquetas eligiendo al azar y con igual probabilidad una de las $10$ clases. Si en la época 200 la red ha memorizado el $100\%$ del conjunto de entrenamiento alterado, ¿qué exactitud cabe esperar al evaluarla con las etiquetas de entrenamiento *verdaderas*, sin alterar?

<!--en:5316a23b-->
2. **Descenso de gradiente con inicialización nula o no nula:** Para la ecuación lineal $w_1 + 2w_2 = 4$ ($\mathbf{h} = (1, 2)^\top$), ¿a qué punto converge el descenso de gradiente si parte de $\mathbf{w}_0 = (0, 0)$? ¿Y si parte de $\mathbf{w}_0 = (1, 1)$?

<!--en:0a9321f8-->
3. **Eliminación del pico del doble descenso:** La penalización $\ell_2$ de la regresión ridge añade el término $\lambda\mathbf{I}$ a la matriz de las ecuaciones normales. ¿Por qué desaparece así el pico del error de prueba en el umbral de interpolación $h = n$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:343e5323-->
1. **Exactitud esperada del $82\%$ con las etiquetas verdaderas:** Una etiqueta reasignada coincide por azar con la clase verdadera en una proporción de $1/10$ de los casos. Por tanto, se espera que el $0.20 \times (9/10) = 18\%$ de las etiquetas de entrenamiento sean incorrectas y que la red las memorice.

<!--en:955deb99-->
2. **Proyección sobre la recta $w_1 + 2w_2 = 4$:** Desde $(0, 0)$, el descenso de gradiente converge al punto de norma mínima $\mathbf{w}^\star = \frac{4}{5}(1, 2) = (0.8, 1.6)$ (norma $1.79$). Desde $(1, 1)$, avanza en la dirección de $\mathbf{h}$ hasta $(1, 1) + \frac{4 - 3}{5}(1, 2) = (1.2, 1.4)$ (norma $1.84$).

<!--en:6ef97a64-->
3. **Atenuación del efecto de $s_{\min}$:** La regresión ridge sustituye el inverso de cada valor singular, $1/s_i$, por $s_i / (s_i^2 + n\lambda)$. Así se limita la amplificación del ruido en las direcciones con valores singulares muy pequeños ($s_{\min} \approx 0$) en el umbral $h = n$.

<!--en:30c7ea67-->
::: {.slide title="Resumen de la generalización en el aprendizaje profundo"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:a9db3c5f-->
- **Capacidad y doble descenso:** La memorización de etiquetas aleatorias muestra que las cotas VC que ignoran las etiquetas no aportan información. El error de prueba se dispara en $h = n$ ($s_{\min}(\mathbf{H}) \approx 0$) y disminuye para $h \gg n$.

<!--en:b350eb56-->
- **Sesgo implícito espacial:** Al partir de $\mathbf{w}_0 = \mathbf{0}$, el descenso de gradiente con pérdida cuadrática encuentra el interpolador de norma $\ell_2$ mínima. Con pérdida logística, el vector de pesos gira hacia la dirección normal al separador de margen máximo de la SVM.

<!--en:bfa7a552-->
- **Sesgo implícito temporal:** El SGD ajusta las etiquetas correctas y coherentes en $\sim 20$ épocas antes de memorizar el ruido. En mínimos cuadrados lineales, la parada temprana tiene un efecto similar al de la regresión ridge con $\lambda \approx 1/(\eta t)$.
