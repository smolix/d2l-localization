<!--en:03f9ff0c-->
# Decaimiento de pesos

<!--en:d2c240c4-->
En la :numref:`sec_generalization_basics` controlamos la complejidad del modelo de la forma más rudimentaria posible. Cambiamos el número de características polinómicas (en inglés, polynomial features), una cantidad discreta igual a $k + 1$. Sin embargo, la selección discreta de características pronto llega a su límite. En problemas de alta dimensión con cientos o miles de características, hay $2^d$ subconjuntos posibles. Peor aún, como vimos, cuando un polinomio se sobreajusta (en inglés, overfitting), sus pesos $w_j$ alcanzan magnitudes de millones o más para que las contribuciones de características casi colineales se cancelen entre sí.

<!--en:5617c51f-->
Para ver el problema de fondo en su forma más sencilla, con solo dos características, imaginemos que queremos predecir la temperatura ambiente a partir de dos termómetros situados uno al lado del otro. Sus lecturas, $x_1$ y $x_2$, dan la temperatura real más una pequeña fluctuación de ruido independiente en cada termómetro. Consideremos dos modelos lineales cuyos pesos suman $2$:

<!--en:302b7fd5-->
- El **modelo A** fija $\mathbf{w} = (1, 1)^\top$ y suma las dos lecturas. Al dividir esa suma por dos, obtenemos la media. Si el ruido de ambos sensores tiene la misma varianza, la varianza del ruido de la media es la mitad de la de un solo sensor.

<!--en:64d1378c-->
- El **modelo B** fija $\mathbf{w} = (501, -499)^\top$. Cuando coinciden las lecturas, $501 x_1 - 499 x_2 = 2 x_1$ da el mismo resultado que el modelo A. Pero basta una pequeña discrepancia $x_1 - x_2$ entre los sensores para que las salidas de ambos modelos difieran en $500$ veces esa discrepancia.

<!--en:248ab259-->
Supongamos que, en una pequeña muestra de entrenamiento, $x_1 - x_2$ presenta por azar una ligera correlación con el ruido de las etiquetas. El método de mínimos cuadrados sin regularización puede elegir pesos como $(501, -499)^\top$ para reducir apenas el error de entrenamiento y luego cometer grandes errores con las nuevas lecturas. ¿Cómo podemos conservar las $d$ características en el modelo sin que los pesos se disparen en las direcciones que los datos apenas determinan?

<!--en:62a4fbf6-->
En estadística, la solución clásica se conoce como *regresión ridge* o *regularización de Tikhonov* :cite:`Hoerl.Kennard.1970,tikhonov1977solutions` y, en aprendizaje profundo, como *decaimiento de pesos* (en inglés, weight decay). Consiste en añadir directamente a la función de pérdida una penalización suave sobre el cuadrado de la norma euclidiana de los pesos, $\|\mathbf{w}\|_2^2$. En esta sección deducimos el decaimiento de pesos desde cuatro perspectivas complementarias. Estudiamos la optimización con penalización, el decaimiento multiplicativo en cada paso del descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD), las distribuciones a priori gaussianas de la estadística bayesiana y la contracción espectral (en inglés, spectral shrinkage) en las direcciones de los vectores propios de $\mathbf{X}^\top\mathbf{X}$. Implementamos el decaimiento de pesos en los cuatro frameworks, tanto desde cero como de forma concisa.

<!--en:25b1b282-->
## Penalizaciones basadas en normas

<!--en:a655a4ce-->
### La pérdida penalizada

<!--en:aabc9f3c-->
Sin restringir el número de características, controlamos la capacidad efectiva de un modelo lineal al penalizar el cuadrado de la norma $\ell_2$ de su vector de pesos, $\|\mathbf{w}\|_2^2 = \sum_{j=1}^d w_j^2$. Al añadir esta penalización a la pérdida por error cuadrático medio $L(\mathbf{w}, b)$ con una *constante de regularización* no negativa $\lambda \geq 0$, obtenemos el objetivo regularizado:

<!--en:1876425b-->
Una vez más, el factor $\frac{1}{2}$ cancela el $2$ al derivar $\|\mathbf{w}\|_2^2$. Observemos tres propiedades básicas de la :eqref:`eq_wd-objective`:

<!--en:4eb7520a-->
1. **Compromiso entre ajuste y penalización mediante $\lambda$:** Si fijamos $\lambda = 0$, recuperamos los mínimos cuadrados sin regularización. Al aumentar $\lambda$, penalizamos más los pesos grandes y acercamos $\mathbf{w}$ a $\mathbf{0}$ (en el límite, $\mathbf{w} \to \mathbf{0}$ cuando $\lambda \to \infty$).

<!--en:ea57fc3f-->
2. **Por qué dejamos el sesgo $b$ sin penalizar:** El sesgo $b$ ajusta el nivel medio de la salida para que coincida con la media de los valores objetivo $y$. Si acercáramos $b$ a cero, sesgaríamos las predicciones hacia el cero de la escala elegida. El efecto dependería, por ejemplo, de si medimos $y$ en kelvin o en grados Celsius. La sensibilidad del modelo a las perturbaciones de la entrada seguiría siendo la misma.

<!--en:73450303-->
3. **Importancia del escalado de características:** La expresión $\sum_j w_j^2$ suma los cuadrados de los coeficientes en sus escalas originales. Por eso, si expresamos una característica en milímetros en lugar de metros, su peso $w_j$ se divide por $1{,}000$ y su contribución a la penalización se divide por $10^6$. En la práctica, antes de aplicar una penalización isótropa sobre $\|\mathbf{w}\|_2^2$, se estandarizan las características para que tengan escalas comparables (media cero y varianza unitaria).

<!--en:a4462d77-->
¿Por qué penalizar el cuadrado de la norma $\ell_2$? En el ejemplo de los dos termómetros, con los pesos $(1, 1)^\top$ tenemos $\|\mathbf{w}\|_2^2 = 2$, mientras que con $(501, -499)^\top$ tenemos $\|\mathbf{w}\|_2^2 = 500{,}002$. Por tanto, incluso un valor diminuto de $\lambda > 0$ favorece claramente la suma de las dos lecturas con igual peso frente a la resta de sus contribuciones con pesos grandes.

<!--en:b540d608-->
### El decaimiento de pesos en el paso de gradiente

<!--en:6d47223b-->
¿Cómo cambia la regla de actualización del SGD con minilotes (en inglés, minibatches) al añadir la penalización $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$? Dado que $\nabla_{\mathbf{w}}\left(\frac{\lambda}{2}\|\mathbf{w}\|_2^2\right) = \lambda \mathbf{w}$, el paso de gradiente con penalización es

<!--en:64f716a8-->
Veamos el primer término del lado derecho. **Antes de dar el paso de gradiente habitual $-\eta\,\partial L / \partial \mathbf{w}$ que determinan los datos, multiplicamos el vector de pesos por $(1 - \eta\lambda) < 1$. Cuando este factor es positivo y cercano a uno, la multiplicación acerca los pesos un poco a cero («decaen») en cada actualización.** Por este factor de contracción multiplicativo $(1 - \eta\lambda)$, en aprendizaje profundo se llama *decaimiento de pesos* a la regularización $\ell_2$. En el SGD estándar, añadir $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ a la pérdida equivale a multiplicar los pesos por $(1 - \eta\lambda)$ antes de aplicar el paso de gradiente calculado en los pesos originales. Con optimizadores adaptativos como Adam (véase el :numref:`chap_optimization`), la actualización cambia si aplicamos el decaimiento multiplicativo por separado, como hace *AdamW*.

<!--en:1d00da26-->
### La penalización $\ell_1$ y la dispersidad

<!--en:3cd5388f-->
¿Qué ocurriría si sustituyéramos el cuadrado de la norma $\ell_2$, $\|\mathbf{w}\|_2^2 = \sum_j w_j^2$, por la norma $\ell_1$, $\|\mathbf{w}\|_1 = \sum_j |w_j|$? En estadística, este método se conoce como *Lasso* :cite:`Tibshirani.1996`. La geometría de los conjuntos que definen ambas restricciones revela una diferencia notable (:numref:`fig_ridge_geometry`). Al minimizar la pérdida sobre los datos $L(\mathbf{w})$ con la restricción $\|\mathbf{w}\|_2^2 \leq r^2$, buscamos en un disco de contorno suave (una bola en $\mathbb{R}^d$). Las curvas de nivel elípticas de la pérdida casi siempre tocan la frontera en un punto donde *cada* coordenada $w_j$ es pequeña pero distinta de cero. En cambio, al minimizar $L(\mathbf{w})$ con la restricción $\|\mathbf{w}\|_1 \leq r$, buscamos en un rombo (un politopo cruzado) cuyos vértices se sitúan sobre los ejes de coordenadas. A menudo, el primer contacto de las curvas de nivel elípticas se produce en uno de esos vértices. En ese punto, muchas coordenadas $w_j$ valen *exactamente cero*. Esta propiedad se llama *dispersidad* (en inglés, sparsity). El modelo selecciona así de forma automática las características que conservan un peso distinto de cero.

<!--en:62e1b98b-->
![Geometría de las restricciones de la regresión ridge con norma $\ell_2$ (izquierda) y de la regresión Lasso con norma $\ell_1$ (derecha). Las curvas de nivel elípticas de la pérdida sobre los datos $L(\mathbf{w})$ se expanden desde el mínimo sin regularización $\hat{\mathbf{w}}$. Suelen tocar la circunferencia $\ell_2$ lejos de los ejes, por lo que ambos pesos son distintos de cero. En cambio, a menudo tocan un vértice del rombo $\ell_1$ justo sobre un eje, de modo que $w_2 = 0$.](../img/mdl-linreg-ridge-geometry.svg)

<!--en:90e0766f-->
### Una distribución a priori gaussiana para los pesos

<!--en:ff0dd985-->
En la :numref:`subsec_normal_distribution_and_squared_loss` dedujimos la pérdida cuadrática sobre los datos mediante máxima verosimilitud bajo el supuesto de ruido de observación gaussiano. La estadística bayesiana ofrece una interpretación probabilística igual de directa del decaimiento de pesos. Supongamos que, antes de observar los datos, asignamos a los pesos una *distribución a priori* gaussiana isótropa de media cero. Cada peso cumple $w_j \sim \mathcal{N}(0, \tau^2)$ y los pesos son independientes, de modo que $p(\mathbf{w}) \propto \exp(-\|\mathbf{w}\|_2^2 / (2\tau^2))$. Por su parte, las etiquetas siguen la distribución $y \mid \mathbf{x}, \mathbf{w}, b \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x} + b, \sigma^2)$.

<!--en:8a07b62f-->
Por el teorema de Bayes, la *densidad a posteriori* satisface la relación $p(\mathbf{w} \mid \mathbf{X}, \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{X}, \mathbf{w}, b)\,p(\mathbf{w})$. Maximizar esta densidad equivale a minimizar su logaritmo cambiado de signo. Así, la estimación del *máximo a posteriori* (en inglés, maximum a posteriori, MAP) se obtiene al minimizar la expresión

<!--en:d0e19a01-->
Al dividir toda la expresión por $n / \sigma^2$, recuperamos la función objetivo con decaimiento de pesos de la :eqref:`eq_wd-objective` con $\lambda = \sigma^2 / (n\tau^2)$. Este cociente tiene una interpretación natural. Si tenemos mayor certeza a priori de que los pesos son pequeños (menor $\tau^2$) o si las observaciones contienen más ruido (mayor $\sigma^2$), se necesita una regularización más fuerte, con un valor mayor de $\lambda$. En cambio, cuando el tamaño de la muestra crece sin límite ($n \to \infty$), la penalización pierde fuerza ($\lambda = \sigma^2 / (n\tau^2) \to 0$) porque, con suficientes observaciones, los propios datos determinan la estimación.

<!--en:d961af34-->
## Decaimiento de pesos desde cero

<!--en:43535bbc-->
Para ver cómo ayuda el decaimiento de pesos a un modelo con casi tantos pesos como ejemplos de entrenamiento, construyamos un problema de regresión con datos sintéticos de alta dimensión. La dimensión $d = 200$ se acerca al tamaño de la muestra de entrenamiento $n_{\textrm{train}} = 300$. En concreto, muestreamos las entradas $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{200})$ y generamos las etiquetas según la ecuación

<!--en:57c56608-->
con $300$ ejemplos de entrenamiento (en minilotes de 20) y $1{,}000$ ejemplos de validación. Para ello usamos `SyntheticRegressionData` de la :numref:`sec_oo-design`. Las coordenadas del vector de pesos verdadero $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top$ tienen una escala de $\tau = 0.1$. El ruido es considerable, pues su desviación estándar $\sigma = 1$ es comparable a la de la señal sin ruido, $\|\mathbf{w}^*\| = \sqrt{2} \approx 1.4$. Aunque en principio bastan 300 ejemplos para identificar los 200 pesos, pronto veremos que los datos apenas permiten determinar muchas de sus combinaciones lineales.

<!--en:72b723fe-->
Antes de entrenar el modelo, fijemos dos valores de referencia para la pérdida de validación. Si las entradas son normales estándar independientes, $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$, y el ruido sigue la distribución $\epsilon \sim \mathcal{N}(0, \sigma^2)$, la pérdida esperada en $(\mathbf{w}, b^*)$ es $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + \frac{1}{2}\sigma^2$ (:numref:`sec_linear_scratch`). Por tanto, un modelo constante que ignora las 200 entradas y siempre predice $b^*$ tiene una pérdida esperada de $\frac{1}{2}(\|\mathbf{w}^*\|^2 + \sigma^2) = \frac{1}{2}(2 + 1) = 1.5$. Con los parámetros del oráculo $(\mathbf{w}^*, b^*)$, la pérdida esperada es $\sigma^2/2 = 0.5$. Para justificar sus 200 pesos, cualquier modelo que entrenemos debe lograr una pérdida claramente inferior a 1.5.

<!--en:c647d9d5-->
### El modelo penalizado

<!--en:e4a9ef3a-->
Definimos `l2_penalty(w)` para que devuelva $\frac{1}{2}\|\mathbf{w}\|_2^2$:

<!--en:7c914706-->
Creamos una subclase de `LinearRegressionScratch`, la clase de la :numref:`sec_oo-design` que implementa la versión orientada a objetos del modelo de la :numref:`sec_linear_scratch`. Solo tenemos que modificar `training_step` para que devuelva el valor de la función objetivo penalizada de la :eqref:`eq_wd-objective`. A partir de él calculamos el gradiente para la optimización. Es importante que `validation_step` siga dando la pérdida cuadrática sin penalización. Así podemos comparar directamente la calidad de las predicciones para distintos valores de $\lambda$ mediante la pérdida de validación.

<!--en:22cdfdb8-->
### Entrenamiento con y sin penalización

<!--en:568dc56d-->
Escribamos la función `train_scratch(lambd, data)` para entrenar `WeightDecayScratch` durante 50 épocas con una tasa de aprendizaje $\eta = 0.05$ (750 pasos de SGD) y trazar las curvas de entrenamiento y validación durante el proceso. La función devuelve el modelo ajustado, la pérdida de validación de cada época y la norma del vector de pesos aprendidos $\|\mathbf{w}\|_2$. Como referencia, el vector de pesos verdadero $\mathbf{w}^* = (0.1, \ldots, 0.1)^\top \in \mathbb{R}^{200}$ tiene norma $\|\mathbf{w}^*\|_2 = \sqrt{200 \times 0.1^2} \approx 1.4$.

<!--en:94afbb21-->
Empezamos con `lambd = 0`, lo que desactiva por completo la regularización.

<!--en:15941bf7-->
La pérdida de entrenamiento cae aproximadamente al intervalo de 0.2 a 0.3. Queda muy por debajo de 0.5, la pérdida mínima debida al ruido que se alcanza en esperanza con los parámetros verdaderos. Esto confirma que el modelo memoriza el ruido de las 300 etiquetas de entrenamiento. La pérdida de validación, en cambio, alcanza un mínimo de entre 0.8 y 1.0 tras solo dos o tres épocas. A partir de ahí aumenta de forma sostenida y suele terminar entre 1.1 y 1.9. Al cabo de 50 épocas, el modelo de 200 pesos ha perdido gran parte de la ventaja inicial. A menudo su pérdida iguala la del modelo que siempre predice $b^*$ (1.5) y a veces incluso la supera. Es un ejemplo clásico de sobreajuste. ¿Por qué alcanza la pérdida de validación su mínimo tan pronto, tras solo 30 a 45 pasos de gradiente? Veremos el motivo cuando examinemos qué direcciones del espacio de pesos aprende primero el descenso de gradiente.

<!--en:2098c14c-->
A continuación activamos el decaimiento de pesos. Para elegir $\lambda$ sin tener que adivinar su valor, usamos la fórmula de la distribución a priori gaussiana. Con $\sigma = 1$, $n = 300$ y una escala de $\tau = 0.1$ para los pesos verdaderos, la estimación MAP indica que debemos usar $\lambda = \sigma^2/(n\tau^2) = \frac{1}{3}$.

<!--en:3e068915-->
Ahora la curva de entrenamiento muestra el valor de la función objetivo penalizada, que se mantiene claramente por encima de 0.5. La penalización evita que el modelo se ajuste al ruido de las etiquetas de entrenamiento. La pérdida de validación se estabiliza entre 0.75 y 1.05 aproximadamente y luego apenas varía. Queda así muy por debajo del valor de referencia de 1.5 del predictor constante. A su vez, la norma del vector de pesos pasa de cerca de 2 a unos 1.2, un valor incluso *menor* que la norma verdadera $\|\mathbf{w}^*\| \approx 1.4$. Aunque la regularización contrae el vector de pesos hasta una longitud inferior a la verdadera, los pesos regularizados generalizan mucho mejor que los pesos sin regularizar.

<!--en:346aa533-->
¿Cuánto ganamos realmente? Si tomamos como referencia el modelo sin penalización al cabo de las 50 épocas, el decaimiento de pesos reduce la pérdida de validación entre una cuarta parte y la mitad. Sin embargo, si detenemos el entrenamiento de ese mismo modelo en su mejor época, la mejora es pequeña. En ambos casos la pérdida se sitúa entre 0.8 y 1.0 aproximadamente. La diferencia práctica está en la estabilidad. Como el decaimiento de pesos modifica la propia función objetivo, la solución sigue siendo buena por mucho que prolonguemos el entrenamiento. En cambio, sin penalización debemos detenernos en el momento adecuado, y la pérdida de entrenamiento por sí sola no da ninguna pista para identificarlo. Para entender *por qué* tanto la regularización como la parada temprana (en inglés, early stopping) se comportan así, examinemos el vector de pesos y veamos qué componentes eliminó realmente la penalización.

<!--en:7008eeb7-->
## Contracción en las direcciones de los vectores propios

<!--en:ba87bc4b-->
¿Por qué se reduce tanto el error de validación al añadir $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$? ¿Qué efecto tiene la penalización además de reducir la magnitud de los pesos? Podemos obtener una respuesta en forma cerrada si expresamos el minimizador exacto de la función objetivo de la regresión ridge en la base de vectores propios de la matriz de covarianza de las características.

<!--en:89d8783c-->
### El estimador ridge

<!--en:b2d9375f-->
Supongamos que las características y las etiquetas están centradas, de modo que $b = 0$. Escribamos en forma matricial la función objetivo de la regresión ridge de la :eqref:`eq_wd-objective`:

<!--en:bdbbe0c5-->
Al igualar el gradiente a cero, $\nabla_{\mathbf{w}} L_{\lambda}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y}) + \lambda \mathbf{w} = \mathbf{0}$, obtenemos las ecuaciones normales regularizadas:

<!--en:a04b02fa-->
Veamos la consecuencia algebraica inmediata. La matriz $\mathbf{X}^\top\mathbf{X}$ es singular siempre que haya menos ejemplos que características. Por ejemplo, con $n = 20$ y $d = 200$, la matriz $\mathbf{X}^\top\mathbf{X}$ tiene al menos 180 valores propios nulos (ejercicio :exref:`ex_weight-decay-more-weights`). Incluso en ese caso, al sumar $n\lambda\mathbf{I}$ para cualquier $\lambda > 0$, cada valor propio aumenta en $n\lambda > 0$. Por tanto, la matriz $\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}$ es estrictamente definida positiva e invertible.

<!--en:405eb427-->
### Factores de contracción

<!--en:34461345-->
Para ver cómo actúa la :eqref:`eq_wd-ridge-normal` en cada dirección del espacio de características, sea $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ la matriz de $d \times d$ de los segundos momentos muestrales de las características (la matriz de covarianza, ya que las características están centradas). Como $\mathbf{S}$ es simétrica y semidefinida positiva (:numref:`sec_linear-algebra`), admite la descomposición en valores propios $\mathbf{S} = \sum_{j=1}^d \mu_j \mathbf{v}_j \mathbf{v}_j^\top$, con valores propios $\mu_1 \geq \mu_2 \geq \cdots \geq \mu_d \geq 0$ y vectores propios ortonormales $\mathbf{v}_1, \ldots, \mathbf{v}_d$. Aquí, $\mu_j = \frac{1}{n}\|\mathbf{X}\mathbf{v}_j\|_2^2$ mide la varianza empírica (la dispersión) de las entradas de entrenamiento en la dirección de $\mathbf{v}_j$.

<!--en:35373209-->
En esta base de vectores propios, $\mathbf{S}$ actúa sobre $\mathbf{v}_j$ al multiplicarlo por $\mu_j$, mientras que $(\mathbf{S} + \lambda\mathbf{I})^{-1}$ actúa sobre $\mathbf{v}_j$ al dividirlo por $\mu_j + \lambda$. Siempre que $\mu_j > 0$, al comparar la componente del estimador ridge $\mathbf{v}_j^\top \hat{\mathbf{w}}_{\lambda}$ con la componente del estimador de mínimos cuadrados sin regularización $\mathbf{v}_j^\top \hat{\mathbf{w}}_0$, obtenemos

<!--en:1d54113c-->
La componente en la dirección de cada vector propio $\mathbf{v}_j$ se multiplica por su propio *factor de contracción* (:numref:`fig_ridge_shrinkage`):

<!--en:393d6b6f-->
![Factor de contracción de la regresión ridge $\mu / (\mu + \lambda)$ en la dirección de un vector propio con valor propio $\mu$, en función de la constante de regularización $\lambda$ (escala logarítmica). En una dirección bien determinada por los datos, la componente apenas cambia mientras $\lambda \ll \mu$ y se contrae con fuerza hacia cero cuando $\lambda \gg \mu$. El factor vale $\frac{1}{2}$ cuando $\lambda = \mu$ (puntos). En las direcciones con $\mu = 0$, la componente se anula para todo $\lambda > 0$ (línea discontinua).](../img/mdl-linreg-ridge-shrinkage.svg)

<!--en:e71d251e-->
Esto explica cómo funciona la regresión ridge. **El decaimiento de pesos aplica un filtro direccional que adapta la contracción a la varianza de cada dirección, en lugar de contraer todas las componentes por igual.**

<!--en:a1f86f4a-->
- En las **direcciones bien determinadas**, donde los datos varían mucho ($\mu_j \gg \lambda$), las observaciones determinan la pendiente con precisión. El factor de contracción $\mu_j / (\mu_j + \lambda) \approx 1$ apenas modifica la estimación de mínimos cuadrados.

<!--en:ce283d24-->
- En las **direcciones mal determinadas**, los datos apenas varían ($\mu_j \ll \lambda$), como ocurre con la diferencia $x_1 - x_2$ entre las lecturas de los dos termómetros casi idénticos. El método de mínimos cuadrados sin regularización divide el ruido por un valor diminuto de $\mu_j$, por lo que el coeficiente estimado puede alcanzar magnitudes enormes (su varianza es $\sigma^2 / (n \mu_j)$). En cambio, la regresión ridge multiplica ese coeficiente por $\mu_j / (\mu_j + \lambda) \approx \mu_j / \lambda \ll 1$ y atenúa la componente ruidosa.

<!--en:fe31a261-->
- En las **direcciones no observadas del espacio nulo** ($\mu_j = 0$), la regresión ridge fija en $0$ la componente del vector de pesos.

<!--en:b5c33d76-->
### Las direcciones que determinan los datos

<!--en:867f67b7-->
Comprobemos esta interpretación espectral con las $d = 200$ características del conjunto de datos `data`. Primero calculamos los valores propios $\mu_j$ de $\mathbf{S} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ a partir de las 300 entradas de entrenamiento (sin centrar, lo que apenas altera el espectro), junto con los factores de contracción para $\lambda = \frac{1}{3}$. Como en la :numref:`sec_linear-algebra`, `eigh` devuelve los valores propios en orden ascendente y los vectores propios en las columnas de la segunda salida. También contamos cuántos valores propios son menores que $\lambda$. Estos identifican las direcciones mal determinadas en las que la regresión ridge reduce en más de la mitad la magnitud de la coordenada de mínimos cuadrados:

<!--en:c00fdb38-->
Ningún valor propio es nulo. Los 300 vectores de entrada generan todo el espacio de pesos, de dimensión 200. Sin embargo, los datos determinan algunas direcciones con mucha más precisión que otras. Los valores propios abarcan casi dos órdenes de magnitud, desde unas centésimas hasta aproximadamente 3.2. Cerca de una cuarta parte (entre 50 y 60 direcciones) queda por debajo de $\lambda = \frac{1}{3}$. En el conjunto de las direcciones, los factores de contracción van aproximadamente de 0.1 a 0.9. Su suma define el *número efectivo de parámetros* $\textrm{df}(\lambda) = \sum_j \mu_j/(\mu_j + \lambda)$. En este caso, $\textrm{df}(\frac{1}{3}) \approx 127$, por lo que el modelo regularizado, aun con sus 200 pesos, se comporta como si tuviera unos 127 parámetros efectivos.

<!--en:ab762a42-->
¿Cuánto afecta un valor propio muy pequeño a la estimación por mínimos cuadrados? En la dirección del vector propio $\mathbf{v}_j$, el ruido de las etiquetas añade $\frac{1}{n}(\mathbf{X}\mathbf{v}_j)^\top\boldsymbol{\epsilon}$ a $\frac{1}{n}\mathbf{v}_j^\top\mathbf{X}^\top\mathbf{y}$. Esta perturbación aleatoria tiene desviación estándar $\sigma\sqrt{\mu_j/n}$ porque $\|\mathbf{X}\mathbf{v}_j\|^2 = n\mu_j$. El método de mínimos cuadrados divide la perturbación por $\mu_j$. Por tanto, el desplazamiento de la coordenada $\mathbf{v}_j^\top\hat{\mathbf{w}}_0$ tiene una desviación estándar de $\sigma/\sqrt{n\mu_j}$. Esta es de unos 0.06 cuando $\mu_j = 1$, pero llega a 0.3 cuando $\mu_j = 0.04$. Como la magnitud típica de las coordenadas verdaderas en esta base es de apenas $\|\mathbf{w}^*\|/\sqrt{200} = 0.1$, el ruido domina la estimación por mínimos cuadrados en las direcciones con los valores propios más pequeños. Por su parte, las entradas de validación siguen una distribución normal estándar isótropa. Por la invariancia de $\|\mathbf{w} - \mathbf{w}^*\|_2^2 = \sum_j c_j^2$ ante transformaciones ortogonales, un error $c_j$ en la dirección $\mathbf{v}_j$ aumenta la pérdida de validación esperada en $c_j^2/2$, independientemente de $\mu_j$. Comprobémoslo directamente. Proyectemos el error de los parámetros $\mathbf{w} - \mathbf{w}^*$ de ambos modelos entrenados sobre los vectores propios (`V.T @ (w - w_star)`) y comparemos el error cuadrático total acumulado en las $k$ direcciones mal determinadas con el acumulado en las demás:

<!--en:97e1e654-->
Al desglosar el error por direcciones, vemos dónde se concentra. Sin regularización, alrededor de una cuarta parte de los vectores propios concentra más de la mitad del error cuadrático total de los parámetros. El error en esas direcciones suele estar entre 0.8 y 2.2, frente a apenas 0.5 en todas las demás juntas. El decaimiento de pesos divide el error en las direcciones mal determinadas por un factor de entre dos y seis y reduce ligeramente el de las demás. Así, el error en cada grupo queda aproximadamente entre 0.3 y 0.5. Incluso en las direcciones mejor determinadas, el ruido de las etiquetas es considerable en relación con la magnitud de las coordenadas verdaderas. Por eso, multiplicar las coordenadas estimadas por factores de entre 0.5 y 0.9 elimina más ruido que señal. Como comprobación básica, si tomamos la mitad del error cuadrático total de los parámetros y le sumamos $\sigma^2/2 = 0.5$, obtenemos aproximadamente la pérdida de validación que observamos en cada entrenamiento. En unas cincuenta direcciones mal condicionadas, el decaimiento de pesos aplicó simultáneamente la misma atenuación selectiva que aplica en la dirección de la diferencia $x_1 - x_2$ entre las lecturas de los dos termómetros.

<!--en:b41b9fdf-->
Este análisis espectral también responde a la pregunta que dejamos pendiente. ¿Por qué alcanzó el modelo sin penalización su pérdida de validación mínima tras solo dos o tres épocas? Para entenderlo, consideremos el descenso de gradiente con lote completo sobre la pérdida sin penalización. Cada paso multiplica la distancia entre la coordenada actual en la dirección $\mathbf{v}_j$ y su valor de mínimos cuadrados por $1 - \eta\mu_j$. Tomemos tantos pasos como en una época del experimento (15 pasos con $\eta = 0.05$). En una dirección con un valor propio grande ($\mu_j = 3.2$), ya se ha recorrido el $1 - 0.84^{15} \approx 93\%$ de la distancia inicial. En una dirección con un valor propio pequeño ($\mu_j = 0.04$), apenas se ha recorrido el $1 - 0.998^{15} \approx 3\%$. Con los pasos correspondientes a dos épocas, el descenso de gradiente prácticamente ha convergido en las direcciones bien determinadas y apenas ha avanzado en las ruidosas. El resultado se parece mucho al del estimador ridge. Podemos cuantificar la semejanza. Si partimos de pesos cercanos a cero, tras $t$ pasos alcanzamos aproximadamente la fracción $1 - (1 - \eta\mu_j)^t$ de la coordenada de mínimos cuadrados en la dirección $\mathbf{v}_j$. Esta fracción se aproxima al factor de contracción de la regresión ridge $\mu_j/(\mu_j + \lambda)$ con $\lambda \approx 1/(\eta t)$. Ambos factores se aproximan a $1$ cuando $\mu_j \gg 1/(\eta t)$ y a $\eta t \mu_j$ cuando $\mu_j \ll 1/(\eta t)$. En el experimento con $\eta = 0.05$, el mejor momento para detener el entrenamiento fue entre los pasos 30 y 45. Esto da un valor de $1/(\eta t)$ entre $0.45$ y $0.67$, del mismo orden de magnitud que el valor $\lambda = \frac{1}{3}$ indicado por la distribución a priori. Sin embargo, si seguimos entrenando, el modelo se ajusta cada vez más al ruido de las etiquetas en las direcciones mal determinadas y la pérdida de validación vuelve a subir. Por tanto, la *parada temprana* constituye por sí misma una forma de regularización. En este experimento, el modelo con parada temprana predice igual de bien que el modelo con decaimiento de pesos. Aplicar la parada temprana es más difícil porque el momento óptimo para detenerse cambia con la tasa de aprendizaje y el ruido de minilote. Para identificarlo, hay que seguir la pérdida de validación a lo largo de cada entrenamiento (ejercicio :exref:`ex_weight-decay-early-stopping`).

<!--en:d52bb9d8-->
## Implementación concisa

<!--en:ca6763fe-->
Como el decaimiento de pesos es habitual en el entrenamiento de redes neuronales, todos los principales frameworks de aprendizaje profundo permiten que el optimizador aplique la actualización de la :eqref:`eq_wd-update` sin necesidad de modificar la función de pérdida. Además de práctica, esta integración es eficiente. El optimizador ya recorre todos los parámetros una vez por paso, por lo que aplicar el factor de decaimiento apenas añade costo computacional. Los frameworks también admiten reglas de actualización distintas para cada parámetro. Así podemos aplicar el decaimiento solo a los pesos y dejar los sesgos sin penalizar.

<!--en:46a15796-->
A partir de `d2l.LinearRegression` definimos la subclase `WeightDecay` y pasamos el hiperparámetro de decaimiento de pesos `wd` al optimizador SGD del framework en `configure_optimizers`. Excluimos el sesgo del decaimiento para que solo se penalicen los pesos $\mathbf{w}$, como en la :eqref:`eq_wd-objective`.

<!--en:90d19965-->
En Gluon, pasamos el hiperparámetro de decaimiento de pesos directamente como `wd` al crear una instancia de `Trainer`. Gluon multiplica el decaimiento de cada parámetro por el valor de su atributo `wd_mult`. Por eso, al fijar `wd_mult = 0` para el sesgo, lo excluimos del decaimiento.

<!--en:2d516e0f-->
Los optimizadores de PyTorch aceptan el argumento `weight_decay`. Dividimos los parámetros en dos grupos para aplicar `weight_decay` solo a `net.weight` y dejar `net.bias` sin regularizar. Como en la :numref:`sec_linear_concise`, inicializamos los pesos con valores extraídos de $\mathcal{N}(0, 0.01^2)$ y el sesgo con cero. Para ello, aplicamos `weight_init` después de que la primera pasada hacia adelante cree los parámetros de la capa de inicialización diferida.

<!--en:024a5fac-->
Los optimizadores de Keras aceptan el argumento `weight_decay` y multiplican cada variable por $1 - \eta \cdot$ `weight_decay` antes de cada actualización. Con una llamada a `exclude_from_weight_decay`, excluimos el sesgo de la contracción.

<!--en:a2ebde8c-->
Aunque `optax.sgd` no incluye directamente el decaimiento de pesos, Optax permite componer optimizadores al encadenar transformaciones del gradiente. Aquí, `add_decayed_weights` suma al gradiente de cada parámetro el producto de `wd` por ese parámetro. Con `masked` restringimos la transformación a los parámetros que cumplen un predicado, en este caso los arrays con más de una dimensión. Así se incluye la matriz de pesos y se excluye el vector de sesgos.

<!--en:e2aa15a0-->
Para reproducir exactamente las actualizaciones de `train_scratch(lambd, data)`, debemos cambiar la escala de ambos hiperparámetros. La función de pérdida por error cuadrático integrada en el framework omite el factor $\frac{1}{2}$ que usamos antes. Por eso, reducimos la tasa de aprendizaje a la mitad, a 0.025, como en la :numref:`sec_linear_concise`. El optimizador aplica el término de decaimiento $\lambda\mathbf{w}$ por separado del cálculo de la pérdida, de modo que el cambio de escala de la pérdida solo duplica el gradiente de los datos. Al reducir la tasa de aprendizaje a la mitad, debemos duplicar el hiperparámetro de decaimiento de pesos del optimizador hasta $2\lambda = \frac{2}{3}$. Así conservamos en cada paso el mismo factor de contracción $1 - 0.025 \cdot \frac{2}{3} = 1 - \frac{1}{60}$.

<!--en:f3701270-->
La norma de los pesos que obtenemos (alrededor de 1.2) coincide con la que obtuvimos en la implementación desde cero con $\lambda = \frac{1}{3}$. La pérdida de validación es aproximadamente el doble de la que obtuvimos entonces, por lo que también concuerda si tenemos en cuenta el factor de 2 en el error cuadrático medio del framework. La curva de entrenamiento muestra ahora el error cuadrático medio sin penalización, ya que el optimizador aplica el decaimiento fuera de la función de pérdida.

<!--en:7ef42fab-->
En la práctica, basta con pasar este único hiperparámetro al optimizador para activar el decaimiento de pesos. Fuera de los benchmarks sintéticos, rara vez conocemos de antemano el nivel de ruido $\sigma$ o la escala $\tau$ de la distribución a priori. Por eso, solemos ajustar $\lambda$ comparando en los datos de validación los resultados de entrenamientos con distintos valores. El análisis basado en la norma se aplica directamente a los modelos lineales, cuyos pesos son las pendientes de la propia función. Para las funciones no lineales es más difícil medir la complejidad con rigor. Los espacios de Hilbert con núcleo reproductor (en inglés, reproducing kernel Hilbert spaces, RKHS), por ejemplo, permiten extender las penalizaciones basadas en normas a funciones no lineales, aunque los métodos de núcleo clásicos resultan poco eficientes con conjuntos de datos muy grandes. Aun así, aplicar el decaimiento a los pesos de las capas de una red neuronal sigue siendo una de las técnicas de regularización más fiables del aprendizaje profundo actual.

<!--en:30ac03ff-->
## Resumen

<!--en:142c3a5e-->
Al añadir a la función objetivo de entrenamiento una penalización basada en el cuadrado de la norma $\ell_2$, $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$, y dejar el sesgo $b$ sin penalizar, evitamos que los modelos de alta dimensión amplifiquen el ruido en las direcciones que corresponden a combinaciones de características casi colineales. En el SGD con minilotes, esta penalización multiplica $\mathbf{w}$ por $(1 - \eta\lambda)$ antes de cada paso de gradiente. De ahí el nombre *decaimiento de pesos*. La penalización corresponde a la estimación del máximo a posteriori con una distribución a priori gaussiana isótropa $w_j \sim \mathcal{N}(0, \tau^2)$ y $\lambda = \sigma^2/(n\tau^2)$. Los vértices de la bola de la norma $\ell_1$ hacen que algunos pesos sean exactamente cero. En cambio, la penalización $\ell_2$ es suave y actúa como filtro direccional en la base de vectores propios de $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$. Al multiplicar cada componente de mínimos cuadrados por $\mu_j/(\mu_j + \lambda)$, se conservan las componentes en las direcciones bien determinadas por los datos ($\mu_j \gg \lambda$), se atenúan con fuerza las de las direcciones ruidosas ($\mu_j \ll \lambda$) y se anulan las de las direcciones no observadas del espacio nulo ($\mu_j = 0$).

<!--en:2294243a-->
## Ejercicios

<!--en:f004ea9f-->
1. **La actualización con penalización $\ell_1$.** Sustituya la penalización $\frac{\lambda}{2}\|\mathbf{w}\|^2$ por $\lambda \sum_j |w_j|$.
    1. Deduzca la actualización del SGD con minilotes para $\mathbf{w}$. Use el subgradiente $\operatorname{sign}(w_j)$ del ejercicio :exref:`ex_linear-regression-laplace-noise` en lugar de la derivada de $|w_j|$.
    1. Compare el cambio que produce la penalización por sí sola en $w_j$ en un paso de esta actualización con el que produce en la actualización de la :eqref:`eq_wd-update`. Considere un valor grande y otro pequeño de $|w_j|$.
    1. La actualización del apartado (a) casi nunca hace que $w_j$ sea exactamente cero. Divídala en un paso de gradiente sobre $L$ seguido de un paso de penalización. Modifique este último para que fije $w_j$ en cero siempre que, de otro modo, cambiara el signo de $w_j$. Relacione el resultado con la selección de características que efectúa Lasso. El paso modificado es la *umbralización suave*, el paso proximal de la norma $\ell_1$ (:numref:`subsec_mdl-proximal-operators`).

<!--en:45bb8ce5-->
1. **Contracción frente a penalización.** Se puede aplicar el decaimiento de pesos de dos maneras. Una consiste en contraer los pesos antes del paso de gradiente y la otra, en sumar $\frac{\lambda}{2}\|\mathbf{w}\|^2$ a la pérdida $L$.
    1. Demuestre que la actualización $\mathbf{w} \leftarrow (1-\eta\lambda)\mathbf{w} - \eta\nabla L$ es idéntica a un paso de gradiente sobre la pérdida penalizada $L + \frac{\lambda}{2}\|\mathbf{w}\|^2$.
    1. Suponga que, antes del paso, se multiplica cada coordenada del gradiente por una constante fija $a_j > 0$. Si primero se contraen los pesos y luego se da el paso de gradiente, se obtiene la primera actualización. Si se usa el gradiente de la pérdida penalizada, se obtiene la segunda:

       $$w_j \leftarrow (1-\eta\lambda)\, w_j - \eta a_j \,\partial_{w_j} L
       \qquad \textrm{and} \qquad
       w_j \leftarrow w_j - \eta a_j \left(\partial_{w_j} L + \lambda w_j\right).$$

       Determine para qué valores de $a_j$ coinciden las dos actualizaciones y por qué factor se multiplica $w_j$ en la segunda cuando $\partial_{w_j} L = 0$. Muchos optimizadores de aprendizaje profundo cambian la escala del gradiente de esta manera. ¿En cuál de las dos actualizaciones sigue siendo $\lambda$ la misma tasa de decaimiento para todos los pesos?

    *Adaptado de Simon Prince,
    [Understanding Deep Learning](https://udlbook.github.io/udlbook/),
    problema 9.5.*
   :exlabel:`ex_weight-decay-shrinkage-vs-penalty`

<!--en:790c804a-->
1. [code] **Regresión ridge como problema de mínimos cuadrados aumentado.** Centre las 300 entradas de entrenamiento y sus etiquetas para que desaparezca el término de sesgo. Calcule el estimador ridge para $\lambda = \frac{1}{3}$ de dos maneras.
    1. Resuelva directamente el sistema lineal de la :eqref:`eq_wd-ridge-normal`, por ejemplo con `np.linalg.solve`.
    1. Aplique el método de mínimos cuadrados ordinarios con `lstsq`. Para formar la matriz, apile $\mathbf{X}$ sobre $\sqrt{n\lambda}\,\mathbf{I}$. Para formar el vector de etiquetas, añada al final de $\mathbf{y}$ un total de $d$ ceros.

    Compruebe que los dos resultados coinciden salvo por los errores de redondeo y explique por qué. Compare luego la norma del resultado con la que devolvió `train_scratch(lambd, data)`. Indique qué diferencias entre los procedimientos podrían explicar una discrepancia entre ambas normas.

    *Adaptado de Hastie, Tibshirani y Friedman,
    [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/),
    ejercicio 3.12.*
   :exlabel:`ex_weight-decay-augmented-least-squares`

<!--en:293e151d-->
1. [code] **Barrido de valores de $\lambda$.** Entrene `WeightDecayScratch` con `data` para cada valor de $\lambda \in \{0.01, 0.1, 0.3, 1, 3, 10, 30\}$.
    1. Represente la pérdida de validación final y la norma de $\mathbf{w}$ en función de $\lambda$, con el eje horizontal en escala logarítmica. Trace líneas horizontales para los valores que devuelve `train_scratch(0, data)` e indique qué valor de $\lambda$ da la menor pérdida de validación.
    1. Calcule $\textrm{df}(\lambda)$ para esos mismos valores a partir de los valores propios de la :numref:`subsec_wd-shrinkage`. Represente la pérdida de validación en función de $\textrm{df}(\lambda)$ y compare la forma de la curva con la de la :numref:`fig_capacity_vs_error`.
    1. ¿Se aproxima el valor $\lambda = \frac{1}{3}$ que sugiere la distribución a priori al mejor valor del barrido? Genere datos con dos niveles de ruido, $\sigma = 0.5$ y $\sigma = 2$. Vuelva a calcular el valor de $\lambda$ que sugiere la distribución a priori en cada caso y compruebe si sigue de cerca el mejor valor del barrido correspondiente.

<!--en:3fb0d4b3-->
1. [code] **Parada temprana frente a decaimiento de pesos.** En esta sección, la pérdida de validación del modelo sin penalización alcanza su mínimo tras dos o tres épocas. Ese mínimo es aproximadamente igual a la pérdida de validación final del modelo con $\lambda = \frac{1}{3}$.
    1. Al minimizar la pérdida sin penalización mediante descenso de gradiente con lote completo, cada paso multiplica la distancia entre la coordenada en la dirección de $\mathbf{v}_j$ y su valor de mínimos cuadrados por $1 - \eta\mu_j$. Si se parte de pesos cercanos a cero, tras $t$ pasos la coordenada alcanza aproximadamente una fracción $1 - (1 - \eta\mu_j)^t$ de su valor de mínimos cuadrados. Represente este factor en función de $\mu_j$ para los valores propios de la :numref:`subsec_wd-shrinkage`. Tome como valores de $t$ los números de pasos correspondientes a una, dos y cincuenta épocas de 15 pasos con $\eta = 0.05$. Represente junto a estas curvas el factor de contracción de la regresión ridge $\mu_j/(\mu_j + \lambda)$ para $\lambda = \frac{1}{3}$. ¿Con qué valor de $t$ se obtiene la curva más cercana a la de la regresión ridge?
    1. Entrene `WeightDecayScratch` con $\lambda = 0$ durante dos épocas y descomponga el error en las direcciones de los vectores propios como en la :numref:`subsec_wd-shrinkage`. Compare el error cuadrático en las $k$ direcciones mal determinadas y en las restantes con los valores que se muestran allí para 50 épocas con $\lambda = 0$ y con $\lambda = \frac{1}{3}$.
    1. Repita el entrenamiento sin penalización con $\eta = 0.01$ y con $\eta = 0.1$. Consulte `trainer.history` para identificar la mejor época en cada caso. Explique cómo cambia esa época e indique qué requisito práctico tiene la parada temprana que no tiene la penalización.
   :exlabel:`ex_weight-decay-early-stopping`

<!--en:0f14076e-->
1. [code] **Más pesos que ejemplos.** ● Genere datos con 200 características y solo 20 ejemplos de entrenamiento, con pesos verdaderos iguales a $0.01$, sesgo $0.05$ y ruido $\sigma = 0.01$. Agrupe los ejemplos en minilotes de 5.
    1. Calcule los valores propios de $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ para las 20 entradas de entrenamiento. ¿Cuántos son cero? ¿Por qué el descenso de gradiente nunca modifica las componentes de los pesos en las direcciones de los vectores propios correspondientes?
    1. Entrene con $\lambda = 0$ y con $\lambda = 3$ durante 30 épocas con una tasa de aprendizaje de 0.01. En cada caso, parta una vez de la inicialización aleatoria de `WeightDecayScratch` y otra de $\mathbf{w} = \mathbf{0}$ (pase `sigma=0`). Antes del entrenamiento, prediga las cuatro pérdidas de validación a partir de la norma de la proyección del vector de pesos inicial sobre las direcciones indeterminadas. Compare luego las predicciones con los resultados.
    1. Compare las cuatro pérdidas con la de un modelo que predice $b^*$ para cualquier entrada. ¿Qué se logró aquí con el decaimiento de pesos? ¿Qué sería imposible lograr con cualquier valor de $\lambda$?
   :exlabel:`ex_weight-decay-more-weights`

<!--en:844ede37-->
[Discusiones](https://d2l.discourse.group/t/98)

<!--en:caa16659-->
[Discusiones](https://d2l.discourse.group/t/99)

<!--en:564dca37-->
[Discusiones](https://d2l.discourse.group/t/236)

<!--en:6b4232f4-->
[Discusiones](https://d2l.discourse.group/t/17979)

<!--en:c0d49fbb-->
Decaimiento de pesos y regularización espectral<br>
**Penalización ℓ₂ de la regresión ridge · decaimiento multiplicativo · dispersidad de Lasso con ℓ₁ · distribución a priori gaussiana para la estimación MAP · contracción en las direcciones de los vectores propios**

<!--en:4119b181-->
::: {.slide title="Por qué falla la selección de características cuando estas son colineales"}

<!--en:9cc4c16d-->
[Motivación: el problema de los dos termómetros]{.kicker}

<!--en:35b2b139-->
- **Modelo A ($\mathbf{w} = (1, 1)^\top$):** Suma las lecturas $x_1 \approx x_2$ con igual peso y tiene $\|\mathbf{w}\|_2^2 = 2$. La media es la mitad de esa suma. Con ruidos independientes de igual varianza, la media tiene la mitad de la varianza de ruido de un sensor.

<!--en:3f744e10-->
- **Modelo B ($\mathbf{w} = (501, -499)^\top$):** Tiene $\|\mathbf{w}\|_2^2 = 500{,}002$ y se ajusta a pequeñas fluctuaciones de ruido en $x_1 - x_2$. Una deriva de $2^\circ$ entre los sensores produce una desviación de $+1{,}000$ respecto a la salida del modelo A.

<!--en:a66da479-->
- **Control continuo de la capacidad:** Penalizar $\|\mathbf{w}\|_2^2$ conserva las $d$ características y atenúa de forma continua las componentes en las direcciones mal determinadas.

<!--en:2cf057f6-->
::: {.slide title="La función objetivo con penalización ℓ₂ (regresión ridge)"}

<!--en:f724b79a-->
[Riesgo empírico penalizado]{.kicker}

<!--en:a2293c59-->
- **Cota de Lipschitz para la sensibilidad:** Al acotar $\|\mathbf{w}\|_2$, se acota el cambio en la salida mediante la desigualdad $|\mathbf{w}^\top(\mathbf{x} - \mathbf{x}')| \leq \|\mathbf{w}\|_2\|\mathbf{x} - \mathbf{x}'\|_2$.

<!--en:95ba93f3-->
- **Sesgo sin penalización y características estandarizadas:** El intercepto $b$ solo desplaza el nivel de referencia de la salida, por lo que se deja sin penalizar. Conviene estandarizar las características para que tengan varianza unitaria.

<!--en:a5866a01-->
::: {.slide title="Por qué la regularización ℓ₂ se llama «decaimiento de pesos»"}

<!--en:e991f98c-->
[Contracción multiplicativa en cada paso]{.kicker}

<!--en:6503debe-->
- **Contracción multiplicativa:** Antes del paso de gradiente $-\eta\nabla_{\mathbf{w}} L_{\mathcal{B}}$ calculado a partir de los datos, se acerca $\mathbf{w}$ a $\mathbf{0}$ mediante una multiplicación por el factor positivo $(1 - \eta\lambda) < 1$.

<!--en:8ea25100-->
- **Decaimiento geométrico en direcciones sin refuerzo del gradiente:** Si $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \mathbf{0}$ en cada paso y el factor de contracción se mantiene fijo entre cero y uno, los pesos decaen según $(1 - \eta\lambda)^t$.

<!--en:49101ecf-->
::: {.slide title="Geometría de las restricciones: regresión ridge con ℓ₂ frente a dispersidad de Lasso con ℓ₁"}

<!--en:d00aec2a-->
[Por qué Lasso anula coordenadas y la regresión ridge suele conservarlas todas distintas de cero]{.kicker}

<!--en:fd70f1b9-->
Por dualidad lagrangiana, minimizar $L(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_p^p$ equivale a minimizar $L(\mathbf{w})$ en la bola $\|\mathbf{w}\|_p \leq r$ con el radio correspondiente a la penalización.

<!--en:e83f8235-->
- **Regresión ridge con $\ell_2$ (disco de contorno suave $\|\mathbf{w}\|_2 \leq r$):** Al expandirse, las curvas de nivel elípticas de $L(\mathbf{w})$, centradas en $\hat{\mathbf{w}}$, suelen tocar la circunferencia fuera de los ejes. En ese punto son tangentes a ella y todas las coordenadas son distintas de cero. La penalización favorece $(1, 1)^\top$ frente a $(2, 0)^\top$.

<!--en:2a112d62-->
- **Lasso con $\ell_1$ (rombo con vértices marcados $\|\mathbf{w}\|_1 \leq r$):** Los vértices de la bola $\ell_1$ definida por $\sum_j |w_j| \leq r$ se encuentran sobre los ejes de coordenadas. Las curvas de nivel de la pérdida suelen tocar primero un vértice, de modo que $w_2 = 0$ (**dispersidad** / selección de características).

<!--en:01998736-->
::: {.slide title="Perspectiva bayesiana: estimación MAP con una distribución a priori gaussiana"}

<!--en:93ba63e2-->
[Deducción probabilística de λ]{.kicker}

<!--en:47ad64fc-->
- **Distribución a priori gaussiana de media cero $w_j \sim \mathcal{N}(0, \tau^2)$:** Al maximizar la densidad a posteriori se obtiene la regresión ridge con $\lambda = \sigma^2 / (n\tau^2)$ ($1/3$ para $\sigma = 1, n = 300, \tau = 0.1$).

<!--en:e504a23b-->
::: {.slide title="Experimento de alta dimensión con 200 características y 300 ejemplos"}

<!--en:e315e401-->
[Preparación del experimento desde cero]{.kicker}

<!--en:c46e546c-->
- **Valores de referencia:** Con los parámetros del oráculo $(\mathbf{w}^*, b^*)$, la pérdida esperada es $\frac{1}{2}\sigma^2 = 0.50$. Con el predictor constante $\mathbf{w} = \mathbf{0}$, asciende a $\frac{1}{2}(\|\mathbf{w}^*\|_2^2 + \sigma^2) = 1.50$.

<!--en:d7956d5f-->
::: {.slide title="Modelo sin regularización (λ = 0) frente al modelo con decaimiento según la distribución a priori (λ = 1/3)"}

<!--en:89652da5-->
[El decaimiento de pesos corrige el sobreajuste]{.kicker}

<!--en:74f6b6bb-->
Para $\sigma = 1.0, n = 300, \tau = 0.1$, la fórmula de la distribución a priori gaussiana da $\lambda = \sigma^2 / (n\tau^2) = 1 / (300 \times 0.01) = \frac{1}{3}$:

<!--en:75036030-->
- **Sin penalización ($\lambda = 0$):** La pérdida de entrenamiento baja a $\sim 0.25$, muy por debajo de la pérdida mínima debida al ruido ($0.50$). La pérdida de validación sube a $1.1$-$1.9$ y a menudo iguala o supera la del predictor constante, de $1.50$.

<!--en:0c756b35-->
- **Con penalización ($\lambda = 1/3$):** La pérdida de validación se estabiliza en torno a $0.75$-$1.05$ y la norma de los pesos se mantiene pequeña ($\|\hat{\mathbf{w}}\|_2 \approx 1.2$).

<!--en:993f4194-->
::: {.slide title="Perspectiva espectral: contracción en la base de vectores propios de XᵀX/n"}

<!--en:680c30fc-->
[Por qué el decaimiento de pesos filtra cada dirección de manera distinta]{.kicker}

<!--en:ec37b8fe-->
- **Filtrado según la varianza:** Conserva las componentes en las direcciones bien determinadas ($\mu_j \gg \lambda$), atenúa con fuerza las de las direcciones colineales ruidosas ($\mu_j \ll \lambda$) y anula las del espacio nulo ($\mu_j = 0$).

<!--en:665447b2-->
::: {.slide title="Gráfica del factor de contracción direccional μ/(μ + λ)"}

<!--en:343e4f78-->
[Filtrado según la varianza]{.kicker}

<!--en:3c7644a3-->
- **Umbral de contracción a la mitad ($\mu_j = \lambda$):** En una dirección propia donde la varianza empírica de las características es igual a $\lambda$, el coeficiente de mínimos cuadrados se reduce a la mitad ($\frac{\mu_j}{\mu_j + \lambda} = \frac{1}{2}$).

<!--en:e3497bb9-->
- **Anulación de las componentes en el espacio nulo ($\mu_j = 0$):** La componente del vector de pesos en cualquier dirección no observada ($d > n$ o características exactamente duplicadas) se fija en $0$.

<!--en:4ac8d736-->
- **Solución del problema de los dos termómetros:** Si $x_1 \approx x_2$, la dirección de la suma $\mathbf{v}_+ = (1, 1)^\top/\sqrt{2}$ tiene valor propio $\mu_+ \approx 2 \gg \lambda$ y su componente se conserva casi intacta. La dirección de la diferencia $\mathbf{v}_- = (1, -1)^\top/\sqrt{2}$ tiene valor propio $\mu_- \approx 10^{-6} \ll \lambda$ y su componente se reduce casi a cero, de modo que $\hat{w}_1 \approx \hat{w}_2 \approx 1$.

<!--en:510ac963-->
::: {.slide title="Espectro y desglose del error en las 200 características"}

<!--en:f29b11c5-->
[Dónde se concentra el error]{.kicker}

<!--en:6a2c0ce3-->
- **Eliminación selectiva del ruido:** Hay $k \approx 55$ valores propios por debajo de $\lambda = 1/3$ ($\operatorname{df} \approx 127$). Con $\lambda = 1/3$, el error cuadrático en esas direcciones ruidosas se reduce por un factor de $2\times$-$6\times$.

<!--en:3f1b23b9-->
::: {.slide title="Parada temprana: por qué el SGD sin regularización alcanza pronto su menor pérdida de validación"}

<!--en:136eff50-->
[Dinámica espectral del descenso de gradiente]{.kicker}

<!--en:726e8dea-->
- **Velocidad de convergencia según el valor propio:** En la dirección de $\mathbf{v}_j$, cada paso del descenso de gradiente con lote completo multiplica la distancia a $\hat{w}_{0,j}$ por $(1 - \eta\mu_j)$. Tras el mismo número de pasos que en 1 época ($15$ pasos con $\eta = 0.05$), la distancia inicial se ha reducido en un $93\%$ si $\mu_j = 3.2$ y en solo un $3\%$ si $\mu_j = 0.04$.

<!--en:96c00333-->
- **Parada temprana como filtro espectral:** Al detener el descenso de gradiente con lote completo tras $T$ pasos, se obtiene el filtro $1 - (1 - \eta\mu_j)^T \approx \mu_j / (\mu_j + 1/(\eta T))$. Así se aproxima el efecto de la regresión ridge sin añadir una penalización.

<!--en:d03d2765-->
::: {.slide title="Implementación concisa del decaimiento de pesos en el optimizador"}

<!--en:e9edcc83-->
[Grupos de parámetros y máscaras del framework]{.kicker}

<!--en:2b37fcbb-->
- **Sesgo sin penalización:** El optimizador aplica el decaimiento solo a los pesos.

<!--en:ca7208b3-->
::: {.slide title="Ajuste de hiperparámetros cuando el MSE del framework omite el factor 1/2"}

<!--en:40f83385-->
[Comprobación del entrenamiento con la implementación concisa]{.kicker}

<!--en:a7b7a9a6-->
El error cuadrático medio (MSE) del framework omite el factor $\frac{1}{2}$ en la pérdida sobre los datos, por lo que el gradiente de esa pérdida se duplica ($2\nabla L$). El optimizador aplica el decaimiento de pesos fuera de la función de pérdida. En el SGD, esto equivale a sumar `wd` $\cdot\,\mathbf{w}$ al gradiente de los datos antes del paso de actualización:

<!--en:357f75db-->
- **Reducir `lr` a la mitad y duplicar `wd`:** Para conservar tanto el paso de gradiente de los datos $-\eta \nabla L$ como el factor de decaimiento multiplicativo por paso $(1 - \eta\lambda) = 1 - 0.05 \times \frac{1}{3} = 1 - \frac{1}{60}$, se fijan `lr = 0.025` ($\eta/2$) y `wd = 2 * lambd` ($2/3$).

<!--en:cc7c8950-->
- **Misma solución:** Con la implementación concisa se obtiene la misma norma de los pesos, $\|\hat{\mathbf{w}}\|_2 \approx 1.2$. El MSE de validación es el doble de la pérdida de la implementación desde cero porque se omite el factor $\frac{1}{2}$.

<!--en:7dbe50c1-->
::: {.slide title="Repaso de conceptos: distribuciones a priori, contracción y decaimiento adaptativo"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:807bdf5d-->
Responder a estas tres preguntas:

<!--en:d05c6f63-->
1. **Costo de contraer el vector de pesos verdadero:** En el benchmark de 200 características ($\|\mathbf{w}^*\|_2^2 = 2.0$, pérdida de validación esperada $\frac{1}{2}\|\mathbf{w} - \mathbf{w}^*\|_2^2 + 0.5$), ¿qué pérdida de validación se obtiene con $\mathbf{w} = 0.8\,\mathbf{w}^*$?

<!--en:6849d372-->
2. **Parámetros efectivos cuando $\lambda = \mu_j$:** Para una matriz de diseño con $10$ características, la matriz de segundos momentos muestrales tiene los valores propios $\mu = 2.0$ ($5\times$), $0.5$ ($3\times$) y $0$ ($2\times$). ¿Cuánto vale $\operatorname{df}(\lambda)$ cuando $\lambda = 0.5$?

<!--en:545920f3-->
3. **Decaimiento desacoplado de pesos (AdamW frente a la penalización $\ell_2$):** Si un optimizador adaptativo precondiciona cada componente del gradiente con un factor $a_j > 0$, comparar la actualización desacoplada $w_j \leftarrow (1 - \eta\lambda)w_j - \eta a_j \partial_{w_j} L$ con la actualización acoplada $w_j \leftarrow w_j - \eta a_j (\partial_{w_j} L + \lambda w_j)$. ¿En cuál de las dos decaen todos los pesos a la misma tasa, independientemente de $a_j$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:297edb21-->
1. Al reducir $\mathbf{w}^*$ en un $20\%$, se obtiene una pérdida de validación esperada de $\frac{1}{2}\|(0.8 - 1)\mathbf{w}^*\|_2^2 + 0.5 = \frac{1}{2}(0.04)(2.0) + 0.5 = 0.54$. Esta pérdida supera en solo $0.04$ la pérdida mínima de los parámetros del oráculo ($0.50$), frente al costo de $> 0.70$ por ajustar el ruido sin regularización.

<!--en:9e6a6bf3-->
2. $\operatorname{df}(0.5) = 5 \cdot \frac{2.0}{2.0 + 0.5} + 3 \cdot \frac{0.5}{0.5 + 0.5} + 2 \cdot \frac{0}{0 + 0.5} = 5(0.8) + 3(0.5) + 0 = 5.5$ parámetros efectivos de un total de $10$.

<!--en:300dc7f0-->
3. La **actualización desacoplada** (`AdamW`) multiplica todos los pesos por el mismo factor de contracción $(1 - \eta\lambda)$. En la actualización acoplada, el factor de contracción de la coordenada $j$ es $(1 - \eta a_j \lambda)$, por lo que el decaimiento es insuficiente en las coordenadas con gradientes grandes en pasos anteriores ($a_j \ll 1$).

<!--en:ba43a2dd-->
::: {.slide title="Resumen e ideas clave"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:5a8c4df5-->
| Perspectiva sobre el decaimiento de pesos | Formulación matemática | Idea principal o mecanismo |

<!--en:9a18c861-->
| **Optimización con penalización** | $\min_{\mathbf{w}, b} L(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ | Se acota la constante de Lipschitz $\|\mathbf{w}\|_2$. El sesgo $b$ nunca se penaliza. Las características deben estandarizarse |

<!--en:d74fc69a-->
| **Paso multiplicativo del SGD** | $\mathbf{w} \leftarrow (1 - \eta\lambda)\mathbf{w} - \eta \nabla_{\mathbf{w}} L_{\mathcal{B}}$ | En cada paso se contrae $\mathbf{w}$ hacia $\mathbf{0}$ por el factor $1 - \eta\lambda$ antes de aplicar el gradiente de la pérdida sobre los datos |

<!--en:00b36fae-->
| **Geometría de las restricciones ($\ell_2$ frente a $\ell_1$)** | Bola de borde suave $\|\mathbf{w}\|_2 \leq r$ frente a rombo $\|\mathbf{w}\|_1 \leq r$ | Con $\ell_2$, la regresión ridge reparte el peso entre características correlacionadas $(1,1)$. Con $\ell_1$, la solución de Lasso suele situarse en un vértice sobre un eje (dispersidad) |

<!--en:68a148ea-->
| **Distribución a priori en la estimación bayesiana MAP** | $w_j \sim \mathcal{N}(0, \tau^2),\, \epsilon \sim \mathcal{N}(0, \sigma^2) \Rightarrow \lambda = \frac{\sigma^2}{n\tau^2}$ | La constante de regularización óptima es proporcional a la relación ruido-señal $\sigma^2/\tau^2$ y decrece como $1/n$ |

<!--en:158b27bf-->
| **Contracción espectral** | $\mathbf{v}_j^\top\hat{\mathbf{w}}_\lambda = \frac{\mu_j}{\mu_j + \lambda}(\mathbf{v}_j^\top\hat{\mathbf{w}}_0)$, $\operatorname{df}(\lambda) = \sum_j \frac{\mu_j}{\mu_j+\lambda}$ | Conserva las componentes en las direcciones bien determinadas ($\mu_j \gg \lambda$) y atenúa con fuerza el ruido en las direcciones mal condicionadas ($\mu_j \ll \lambda$) |
