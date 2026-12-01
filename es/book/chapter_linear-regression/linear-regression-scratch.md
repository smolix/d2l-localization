<!--en:bf55a7a0-->
# Implementación de la regresión lineal desde cero

<!--en:6c096796-->
Ya conocemos la teoría de la regresión lineal (:numref:`sec_linear_regression`) y disponemos de un conjunto de datos sintéticos con parámetros verdaderos conocidos (:numref:`sec_synthetic-regression-data`). Ahora podemos aplicar esa teoría a los datos mediante código. En esta sección construimos desde cero cada componente del pipeline de entrenamiento: la inicialización de los parámetros, la pasada hacia adelante del modelo lineal, la pérdida cuadrática, el cálculo de los gradientes por diferenciación automática, el iterador de minilotes (en inglés, minibatches) y el bucle de actualización del descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD). Para ello solo usamos operaciones aritméticas básicas con tensores y diferenciación automática. Al escribir cada paso a mano, vemos cómo se propagan los gradientes y cómo influyen en la convergencia hiperparámetros como la tasa de aprendizaje. Una vez que entendamos cómo funciona cada componente, en la :numref:`sec_oo-design` los organizaremos en clases reutilizables (`Module`, `DataModule` y `Trainer`). En la :numref:`sec_linear_concise` expresaremos el mismo modelo en unas pocas líneas con capas del framework, funciones de pérdida integradas y optimizadores.

<!--en:1396cf9a-->
## Modelo, pérdida y gradiente

<!--en:ddf0cb95-->
Empecemos por generar $2{,}000$ ejemplos sintéticos ($1{,}000$ para entrenamiento y $1{,}000$ para validación) con los parámetros verdaderos $\mathbf{w}^* = (2, -3.4)^\top$ y $b^* = 4.2$ y con ruido de desviación estándar $\sigma = 0.01$:

<!--en:4eeafb8a-->
### Los parámetros

<!--en:0c91ca15-->
El modelo tiene un vector de pesos $\mathbf{w} \in \mathbb{R}^2$ y un sesgo escalar $b \in \mathbb{R}$. Inicializamos los pesos con valores pequeños que extraemos al azar de $\mathcal{N}(0, 0.01^2)$ y fijamos el sesgo en $0$. En la regresión lineal funciona igual de bien inicializar todos los parámetros en cero (véase el ejercicio :exref:`ex_linear-regression-scratch-initialization`). Sin embargo, al apilar capas ocultas en el :numref:`chap_perceptrons`, será esencial romper las simetrías con pesos aleatorios.

<!--en:18f3ed98-->
Especificamos `requires_grad=True` en ambos tensores para que el motor de diferenciación automática de PyTorch registre todas las operaciones en las que intervienen.

<!--en:b9d0e3cc-->
Llamamos a `attach_grad()` en ambos parámetros para reservar sus búferes de gradiente e indicar a MXNet que registre las operaciones que se ejecuten dentro de `autograd.record()`.

<!--en:e4c67612-->
Encapsulamos cada tensor en una `tf.Variable` para que `GradientTape` de TensorFlow lo siga automáticamente.

<!--en:4e829160-->
Los arrays de JAX son valores inmutables. `jax.grad` deriva las funciones puras directamente respecto a sus argumentos sin modificar ningún indicador de los arrays.

<!--en:9a7f0043-->
### La pasada hacia adelante

<!--en:ac1c3252-->
Partimos de la matriz de diseño $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$ de un minilote, del vector de pesos $\mathbf{w} \in \mathbb{R}^{d \times 1}$ y del sesgo escalar $b$. Para obtener la predicción lineal $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, basta con un producto matriz-vector y una suma con broadcasting:

<!--en:762f27d1-->
### La pérdida

<!--en:348530b5-->
A continuación implementamos la mitad del error cuadrático medio (en inglés, mean squared error, MSE), $L(\mathbf{w}, b) = \frac{1}{2|\mathcal{B}|}\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$. Damos a `y` forma de vector columna `(-1, 1)` para que coincida con la de `y_hat`. Si un tensor tuviera forma `(n, 1)` y el otro `(n,)`, al restarlos se aplicaría broadcasting sin aviso y obtendríamos una matriz de forma `(n, n)` con las diferencias entre todas las parejas de predicciones y etiquetas. Este error es difícil de detectar porque el entrenamiento sigue su curso. La media de las $n^2$ diferencias al cuadrado alcanza su mínimo cuando cada predicción coincide con la media de las etiquetas. Por eso el SGD lleva $\mathbf{w}$ a $\mathbf{0}$ y $b$ a $\bar{y}$. La pérdida desciende gradualmente hasta la mitad de la varianza de las etiquetas, que en nuestros datos corresponde a una pérdida de $\frac{1}{2}(2^2 + 3.4^2) \approx 7.8$. Por tanto, una curva de pérdida descendente apenas da indicios de que el código sea correcto. Más adelante compararemos la pérdida con el valor que debería alcanzar y los parámetros con sus valores verdaderos.

<!--en:699278a4-->
### El gradiente

<!--en:7ced92d2-->
Antes de confiar el cálculo a la diferenciación automática, comprobemos en un solo minilote de 32 ejemplos que produce los mismos gradientes que las fórmulas que dedujimos a mano en la :numref:`subsec_linear-regression-minibatch-sgd`:

<!--en:a0c1cb57-->
Extraigamos los primeros 32 ejemplos de entrenamiento `(Xb, yb)` y comparemos los gradientes analíticos con los que obtenemos por diferenciación automática:

<!--en:be03f928-->
Al comparar los gradientes elemento a elemento, la mayor diferencia es cero o, a lo sumo, $\sim 10^{-7}$ debido al redondeo en `float32`. Esto confirma que la diferenciación automática calcula el gradiente de minilote que esperábamos. A partir de aquí, dejamos que el framework diferencie automáticamente la pasada hacia adelante y la función de pérdida.

<!--en:d5d9a066-->
## Entrenamiento desde cero

<!--en:0a21023b-->
### La actualización

<!--en:03d148cf-->
En cada paso actualizamos los parámetros en sentido opuesto a sus gradientes, $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta\,(\nabla_{\mathbf{w}} L, \nabla_b L)$. Nos aseguramos de que la propia actualización de parámetros quede fuera del grafo computacional.

<!--en:5573628b-->
### Minilotes

<!--en:6b6d15f0-->
Para recorrer el conjunto de datos en minilotes aleatorios de tamaño $|\mathcal{B}|$, el generador `minibatches` elige una nueva permutación aleatoria de los índices $0, \ldots, n - 1$ al inicio de cada época. Luego usa rebanadas sucesivas de esos índices, de tamaño `batch_size`, para entregar los minilotes (ejercicio :exref:`ex_linear-regression-scratch-why-reshuffle`):

<!--en:d3378927-->
Con $1{,}000$ ejemplos de entrenamiento y `batch_size=32`, en una época obtenemos $\lceil 1000 / 32 \rceil = 32$ minilotes. Hay $31$ lotes completos (en inglés, batches) de $32$ ejemplos cada uno y un último lote con los $8$ restantes. Examinemos una pasada por el generador y veamos qué ocurre si por descuido recorremos el *mismo* generador por segunda vez.

<!--en:99101c97-->
En cada par `(Xb, yb)` que entrega el generador, las formas son `(32, 2)` y `(32, 1)`, respectivamente, salvo en el último minilote, que contiene menos ejemplos. En la primera pasada (una *época*) obtenemos los $32$ minilotes previstos. En la segunda no obtenemos ninguno. Un generador de Python es de un solo uso y se agota sin aviso. Por eso el bucle de entrenamiento vuelve a llamar a `minibatches(...)` al inicio de cada época.

<!--en:b53114de-->
### El bucle de entrenamiento

<!--en:002ca26c-->
Reunimos ahora todos los pasos del bucle de entrenamiento en `train(lr, num_epochs, batch_size)`. En cada época recorremos los minilotes de `minibatches(X, y, batch_size)`. Para cada minilote calculamos la pérdida, la derivamos respecto a `w` y `b` y aplicamos el paso de SGD:

<!--en:ce25bb1f-->
Al final de cada iteración ponemos a cero cada gradiente porque PyTorch suma el nuevo gradiente al que ya tiene almacenado en vez de reemplazarlo (:numref:`sec_autograd`).

<!--en:23eb57f1-->
El bucle principal de entrenamiento ocupa apenas una docena de líneas de código. Con esos mismos cuatro pasos (pasada hacia adelante $\rightarrow$ pérdida $\rightarrow$ pasada hacia atrás $\rightarrow$ actualización de parámetros, como muestra la :numref:`fig_linreg_sgd_cycle`) entrenamos todas las redes profundas del resto del libro.

<!--en:eea94d0a-->
![Un paso de SGD con minilotes. En la pasada hacia adelante se calculan las predicciones para un minilote. La función de pérdida las resume en un solo número y en la pasada hacia atrás se calcula el gradiente de esa pérdida respecto a los parámetros. La actualización desplaza los parámetros en sentido opuesto al gradiente. El ciclo se repite con el siguiente minilote.](../img/mdl-linreg-sgd-cycle.svg)

<!--en:c9217201-->
## Comprobación de la implementación

<!--en:c974d439-->
### La pérdida esperada

<!--en:8504ecd2-->
¿Hasta qué valor debería bajar la pérdida si el entrenamiento tiene éxito? Incluso con los parámetros verdaderos $(\mathbf{w}^*, b^*)$, los residuos son iguales al ruido gaussiano con el signo cambiado, $\hat{y}^{(i)} - y^{(i)} = -\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$. Con estos parámetros, la pérdida esperada alcanza la *pérdida mínima debida al ruido* (en inglés, irreducible noise floor):

<!--en:bac96f95-->
En cambio, en la inicialización ($\mathbf{w} \approx \mathbf{0}, b = 0$), el residuo se aproxima por $-y = -(\mathbf{x}^\top\mathbf{w}^* + b^* + \epsilon)$. Esta cantidad tiene media $-b^* = -4.2$ y varianza $\|\mathbf{w}^*\|_2^2 + \sigma^2 = 2^2 + (-3.4)^2 + 0.01^2 = 15.5601$. Por tanto, con esta aproximación, la pérdida inicial esperada es

<!--en:151e1dda-->
Así pues, durante el entrenamiento esperamos que la pérdida disminuya cinco órdenes de magnitud, desde aproximadamente $16.6$ hasta la pérdida mínima debida al ruido, $0.00005$.

<!--en:6b0922c6-->
El mismo cálculo también predice con qué *rapidez* debería disminuir la pérdida. Para valores cualesquiera de los parámetros, el residuo es $r = \mathbf{x}^\top(\mathbf{w} - \mathbf{w}^*) + (b - b^*) - \epsilon$. Las dos características son variables independientes con distribución normal estándar y el ruido es independiente de ambas. Por eso, cada término cruzado tiene esperanza cero y obtenemos

<!--en:7de38882-->
El gradiente de esta pérdida esperada respecto a $(\mathbf{w}, b)$ es el *error de los parámetros* $(\mathbf{w} - \mathbf{w}^*, b - b^*)$. Por tanto, un paso de gradiente de tamaño $\eta$ multiplica el error de los parámetros por $1 - \eta$ y el *exceso de pérdida* (en inglés, excess loss) sobre ese mínimo por $(1 - \eta)^2$. Los gradientes de minilote solo coinciden en promedio con el gradiente esperado. Por eso, la trayectoria que se obtiene es aproximada. Con $\eta = 0.03$, una época de $32$ actualizaciones con minilotes debería dividir el exceso de pérdida por un factor de aproximadamente $1 / (1 - 0.03)^{64} \approx 7$.

<!--en:cd477beb-->
### La ejecución de entrenamiento

<!--en:b042a525-->
Ejecutemos `train` durante 10 épocas con una tasa de aprendizaje $\eta = 0.03$ y un tamaño de minilote $|\mathcal{B}| = 32$. Representemos en escala logarítmica la pérdida de validación medida al final de cada época:

<!--en:4c17ff8c-->
En escala logarítmica, la pérdida de validación desciende en línea recta, tal como esperábamos. Al principio se reduce por un factor de aproximadamente $7\times$ por época. Hacia la época 7 u 8 se estabiliza cerca de la pérdida mínima debida al ruido, cuyo valor previsto es $5 \times 10^{-5}$. Comparemos el exceso de pérdida medido con la predicción en forma cerrada en cada una de las primeras siete épocas.

<!--en:079d514b-->
En las primeras épocas, el exceso de pérdida medido y el previsto casi coinciden. Poco a poco se separan y, en la época 7, difieren a lo sumo por un factor de 3 o 4. ¿A qué se debe esta pequeña diferencia? Para obtener la predicción idealizada, supusimos que la matriz de segundos momentos muestrales $\mathbf{H} = \frac{1}{n}\sum_i \tilde{\mathbf{x}}^{(i)}(\tilde{\mathbf{x}}^{(i)})^\top$ (véase el ejercicio :exref:`ex_linear-regression-scratch-stability`) era exactamente la matriz identidad. En una muestra de $1{,}000$ ejemplos, los valores propios se desvían a lo sumo alrededor de un $10\%$ del valor teórico de $1$. A lo largo de varias épocas, estas pequeñas desviaciones se acumulan, de modo que la pérdida observada disminuye un poco más deprisa o más despacio de lo previsto. Tanto la tasa de decaimiento como la pérdida mínima debida al ruido concuerdan con la teoría.

<!--en:4312a4f3-->
### Los parámetros recuperados

<!--en:f9d55cac-->
Como el conjunto de datos es sintético, también podemos comparar los parámetros aprendidos $(\mathbf{w}, b)$ directamente con sus valores verdaderos $\mathbf{w}^* = (2, -3.4)^\top$ y $b^* = 4.2$:

<!--en:6ec9bfe6-->
Recuperamos tanto los pesos como el sesgo con un error de una milésima como máximo en cada parámetro. Este resultado concuerda con la escala del error estándar, $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$, que obtuvimos al resolver el problema de mínimos cuadrados en la :numref:`sec_synthetic-regression-data`.

<!--en:f319e23f-->
### La tasa de aprendizaje

<!--en:0236cbb5-->
¿Qué ocurre si elegimos mal la tasa de aprendizaje? Ejecutemos el mismo bucle de 10 épocas con cuatro tasas de aprendizaje que abarcan tres órdenes de magnitud, $\eta \in \{0.003, 0.03, 0.3, 3\}$, y mostremos la pérdida de validación final de cada ejecución (ejercicio :exref:`ex_linear-regression-scratch-stability`):

<!--en:1ad5d5bb-->
Los resultados concuerdan con la teoría en todos los casos. Con $\eta = 0.003$, en cada paso el error se multiplica por $0.997$, de modo que apenas disminuye. Tras diez épocas, la pérdida se sitúa entre $2$ y $3$, cerca del valor previsto de $16.6 \times 0.997^{640} \approx 2.4$. Con $\eta = 0.3$, ya en la primera época se alcanza la pérdida mínima debida al ruido. Con $\eta = 3$, cada actualización cambia el signo del error y aproximadamente duplica su magnitud. Pronto se produce un desbordamiento y se obtiene `nan`. El límite de estabilidad de $2$ depende de la *escala de los datos*, pues en este caso las características tienen varianza unitaria. Por tanto, ese límite no es una constante universal del SGD. Si multiplicamos una característica por $s > 1$, la curvatura de la pérdida en la dirección del peso correspondiente se multiplica por $s^2$ y la tasa de aprendizaje máxima estable se reduce a aproximadamente $2 / s^2$. Esta es una de las principales razones prácticas para estandarizar las características de entrada antes del entrenamiento (:numref:`sec_pandas`).

<!--en:d1b55dc8-->
En la :numref:`sec_oo-design` organizaremos los componentes de entrenamiento que acabamos de implementar en tres clases reutilizables (`Module`, `DataModule` y `Trainer`). Después, en la :numref:`sec_linear_concise`, veremos cómo sustituir los tensores, la función de pérdida y la rutina de actualización que escribimos a mano por componentes integrados del framework.

<!--en:30ac03ff-->
## Resumen

<!--en:b48c5d36-->
Un bucle de entrenamiento completo solo requiere cuatro operaciones básicas: una pasada hacia adelante parametrizada $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, el cálculo de una pérdida escalar $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$, la diferenciación automática en modo inverso y una actualización de SGD con minilotes que se ejecuta con el registro de gradientes desactivado. Que la curva de pérdida descienda no basta para demostrar que el código esté libre de errores. Incluso si las formas de los tensores no coinciden y el error pasa inadvertido, la pérdida puede disminuir hasta acercarse a la mitad de la varianza de las etiquetas. Por eso comprobamos la implementación de forma cuantitativa con datos sintéticos. La pérdida de validación desciende de forma exponencial. En cada época, el exceso de pérdida se multiplica aproximadamente por el factor previsto $(1 - \eta)^{64}$ hasta que la pérdida se estabiliza cerca de la pérdida mínima debida al ruido, $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$. Los parámetros aprendidos se aproximan a los parámetros verdaderos $(\mathbf{w}^*, b^*)$ con un error de $O(\sigma/\sqrt{n})$. Con tamaños de paso pequeños, el entrenamiento avanza despacio. Con tamaños de paso moderados, la pérdida alcanza pronto ese mínimo. Con tamaños de paso superiores a $2/\mu_{\max}$, los parámetros sobrepasan el mínimo de la función cuadrática y divergen.

<!--en:2294243a-->
## Ejercicios

<!--en:b8f90efc-->
1. [code] **Inicialización en casos extremos.** `init_params` genera los pesos al azar con una desviación estándar de `sigma=0.01`. Prediga si durante el entrenamiento se alcanzará la pérdida mínima debida al ruido en cada uno de estos dos casos: cuando todos los pesos se inicializan exactamente en cero y cuando `sigma=1000`. Use la :eqref:`eq_linreg-scratch-expected-loss` para estimar cuántas épocas más se necesitan en el segundo caso con una tasa de aprendizaje de 0.03. Compruebe su estimación.
   :exlabel:`ex_linear-regression-scratch-initialization`

<!--en:96f68e6e-->
2. [code] **Segundas derivadas.** Calcule a mano la hessiana de $3 \times 3$ de la pérdida del minilote respecto a $\boldsymbol{\theta} = (\mathbf{w}, b)$ e indique de qué cantidades depende. Luego calcúlela por diferenciación automática con `torch.func.hessian` (véase la :numref:`sec_autograd`). Use el mismo minilote de datos sintéticos en ambos cálculos, uno en la inicialización y otro después del entrenamiento. Compare ambos resultados con su fórmula y con la curvatura de la pérdida esperada de la :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:dc815248-->
2. [code] **Segundas derivadas.** Calcule a mano la hessiana de $3 \times 3$ de la pérdida del minilote respecto a $\boldsymbol{\theta} = (\mathbf{w}, b)$ e indique de qué cantidades depende. Luego calcúlela por diferenciación automática con `jax.hessian` (o con `jax.jacrev(jax.grad(...))`, véase la :numref:`sec_autograd`). Use el mismo minilote de datos sintéticos en ambos cálculos, uno en la inicialización y otro después del entrenamiento. Compare ambos resultados con su fórmula y con la curvatura de la pérdida esperada de la :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:aeb9463d-->
2. [code] **Segundas derivadas.** Calcule a mano la hessiana de $3 \times 3$ de la pérdida del minilote respecto a $\boldsymbol{\theta} = (\mathbf{w}, b)$ e indique de qué cantidades depende. Luego calcúlela por diferenciación automática. Para ello, registre el cálculo del gradiente dentro de un `tf.GradientTape` externo y llame a `jacobian` (véase la :numref:`sec_autograd`). Use el mismo minilote de datos sintéticos en ambos cálculos, uno en la inicialización y otro después del entrenamiento. Compare ambos resultados con su fórmula y con la curvatura de la pérdida esperada de la :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:fefd91d7-->
2. [code] **Segundas derivadas.** Calcule a mano la hessiana de $3 \times 3$ de la pérdida del minilote respecto a $\boldsymbol{\theta} = (\mathbf{w}, b)$ e indique de qué cantidades depende. Como `autograd` de MXNet admite la diferenciación en modo inverso de primer orden (véase la :numref:`sec_autograd`), construya las tres columnas de la hessiana mediante diferencias centrales del gradiente obtenido por diferenciación automática: $(\nabla L(\boldsymbol{\theta} + h\mathbf{e}_j) - \nabla L(\boldsymbol{\theta} - h\mathbf{e}_j)) / (2h)$. Use el mismo minilote de datos sintéticos en ambos cálculos, uno en la inicialización y otro después del entrenamiento. Compare ambos resultados con su fórmula y con la curvatura de la pérdida esperada de la :eqref:`eq_linreg-scratch-expected-loss`.

<!--en:14ab5122-->
1. [code] **Estabilidad y tamaño del minilote.** ● Al aplicar el descenso de gradiente a la pérdida esperada, las iteraciones divergen para $\eta > 2$. Sea $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$ una entrada a la que se añade un $1$ para el sesgo.
    1. Para el descenso de gradiente con lote completo, demuestre que cada paso multiplica la diferencia entre los parámetros y la solución de mínimos cuadrados por la matriz $\mathbf{I} - \eta \mathbf{H}$, donde $\mathbf{H}$ es la media de $\tilde{\mathbf{x}}\tilde{\mathbf{x}}^\top$ en el conjunto de entrenamiento. Calcule los valores propios de $\mathbf{H}$ y prediga el límite superior de las tasas de aprendizaje estables.
    1. Entrene con minilotes de tamaño 1000, 32 y 1. Use el mismo número de actualizaciones en cada ejecución, por ejemplo, 320. Elija un conjunto de tasas de aprendizaje para la comparación. Para cada tamaño de minilote, encuentre la mayor tasa de ese conjunto con la que la pérdida de entrenamiento final sea inferior a $10^{-3}$.
    1. Para un paso con un solo ejemplo, considere la componente del error de los parámetros en la dirección de $\tilde{\mathbf{x}}$. Demuestre que, en ausencia de ruido, el paso multiplica esa componente por $1 - \eta \|\tilde{\mathbf{x}}\|^2$. Use $\mathbb{E}\|\tilde{\mathbf{x}}\|^2 = 3$ para explicar el límite que encontró con minilotes de un solo ejemplo.
   :exlabel:`ex_linear-regression-scratch-stability`

<!--en:74705400-->
1. **Por qué volver a barajar los datos.** `minibatches` elige un nuevo orden aleatorio en cada época. Explique qué propiedad del gradiente de minilote se conserva así. A continuación, construya un orden fijo del conjunto de entrenamiento, por ejemplo, según el valor de la etiqueta, con el que el SGD con minilotes se comporte de forma distinta si se mantiene ese orden en todas las épocas. Describa la trayectoria de $(\mathbf{w}, b)$ dentro de una época y de una época a otra.
   :exlabel:`ex_linear-regression-scratch-why-reshuffle`

<!--en:7ff3e9e9-->
1. [code] **Pérdidas robustas.** ● Sustituya `squared_loss` por el error absoluto medio `d2l.reduce_mean(d2l.abs(y_hat - d2l.reshape(y, (-1, 1))))`.
    1. Entrene con los datos sintéticos y compare los parámetros recuperados y la curva de pérdida con los que obtuvo con la pérdida cuadrática.
    1. Cambie una etiqueta de entrenamiento a $y^{(5)} = 10{,}000$, como en la :numref:`subsec_linear-regression-loss-function`, y entrene con ambas pérdidas. Registre $b$ después de cada actualización por minilote y represéntelo en función del número de iteración para ambas ejecuciones. Explique la forma de la curva del sesgo obtenida con la pérdida cuadrática e indique qué determina su valor final.
    1. Con los datos alterados, sustituya la pérdida por la media, en cada minilote, de la pérdida de Huber

        $$l_\delta(y, y') = \begin{cases}\frac{1}{2}(y-y')^2 & \textrm{ if } |y-y'| \leq \delta \\ \delta \left(|y-y'| - \frac{\delta}{2}\right) & \textrm{ otherwise,}\end{cases}$$

        cuya parte cuadrática coincide con la pérdida cuadrática de esta sección. Entrene para cada valor de $\delta \in \{1, 10, 10^2, 10^3, 10^4\}$. Represente la distancia $|\hat{b} - b^*|$ entre el sesgo aprendido y el sesgo $b^* = 4.2$ con el que se generaron los datos en función de $\delta$, con ambos ejes en escala logarítmica. Explique la forma de la curva a partir de la derivada de $l_\delta$ respecto a $y'$ y relacione el resultado con las curvas de penalización de la :numref:`fig_linreg-loss-menu`.
   :exlabel:`ex_linear-regression-scratch-robust-losses`

<!--en:b47a84f9-->
[Discusiones](https://d2l.discourse.group/t/42)

<!--en:a5e79d23-->
[Discusiones](https://d2l.discourse.group/t/43)

<!--en:e66727b4-->
[Discusiones](https://d2l.discourse.group/t/201)

<!--en:fa843179-->
[Discusiones](https://d2l.discourse.group/t/17976)

<!--en:87b5f1cc-->
Implementación de la regresión lineal desde cero<br>
**parámetros tensoriales · prevención de errores de broadcasting · verificación de la diferenciación automática · bucle de SGD con minilotes · límite inferior de convergencia**

<!--en:147014b3-->
::: {.slide title="Por qué una curva de pérdida descendente nunca basta para demostrar que el código es correcto"}

<!--en:49269ae8-->
[Un riesgo al depurar sistemas]{.kicker}

<!--en:a3e84709-->
- **Error silencioso de broadcasting:** Al restar el tensor de etiquetas 1D `y` de forma `(32,)` al tensor `y_hat` de forma `(32, 1)`, el broadcasting produce una matriz de forma `(32, 32)` con las $1{,}024$ diferencias entre todos los pares de predicciones y etiquetas.

<!--en:f92390c6-->
- **Curva de pérdida engañosa:** Al minimizar la media de los $32 \times 32$ errores al cuadrado, las predicciones se acercan a $\bar{y}$. La pérdida disminuye gradualmente mientras $\mathbf{w} \to \mathbf{0}$ en lugar de acercarse a $\mathbf{w}^* = (2, -3.4)^\top$.

<!--en:53c48109-->
- **Doble comprobación:** Verificar que la pérdida de validación se acerca a la pérdida mínima debida al ruido ($\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$) y que se recuperan los parámetros verdaderos ($\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$).

<!--en:8eb89377-->
::: {.slide title="Inicialización de parámetros con seguimiento de gradientes"}

<!--en:019b723c-->
[Preparación desde cero]{.kicker}

<!--en:5ace2010-->
- **Seguimiento de gradientes:** Los parámetros se crean de modo que el framework pueda derivar la pérdida respecto a ellos.

<!--en:d824ed01-->
::: {.slide title="Pasada hacia adelante y cambio de forma para evitar errores en la pérdida cuadrática"}

<!--en:ec3910ed-->
[Operaciones básicas del modelo y de la función de pérdida]{.kicker}

<!--en:9af2bf17-->
- **Alineación de formas para evitar errores:** `squared_loss` llama a `d2l.reshape(y, (-1, 1))` antes de restar. Así, la resta se hace elemento a elemento y produce un vector de residuos de forma `(32, 1)`.

<!--en:05ff6b5e-->
::: {.slide title="Verificación de la diferenciación automática con el gradiente analítico"}

<!--en:f07244df-->
[Comprobación del gradiente]{.kicker}

<!--en:7754519d-->
- **Coincidencia dentro de la precisión de cálculo:** Los gradientes que calcula `autograd` en modo inverso coinciden con $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top\mathbf{r}$ y $\partial_b L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{1}^\top\mathbf{r}$ hasta el épsilon de máquina de `float32` ($\sim 10^{-7}$).

<!--en:4ab5cc17-->
::: {.slide title="Por qué es esencial volver a barajar los datos en cada época del SGD"}

<!--en:695c58aa-->
[Invariante del muestreo estocástico]{.kicker}

<!--en:35b439d3-->
- **La ausencia de sesgo requiere muestreo aleatorio:** Si se elige un minilote al azar con probabilidad uniforme, se cumple $\mathbb{E}[\nabla L_{\mathcal{B}}] = \nabla L$. Con una media de las etiquetas del lote de $\bar{y}_{\mathcal{B}} \approx 4.2 \pm 0.7$, el sesgo $b$ aumenta de forma sostenida hacia $b^* = 4.2$.

<!--en:4a84ee4c-->
- **Problema de los datos ordenados:** Si se ordenan los ejemplos por etiqueta, el lote 1 contiene las 32 etiquetas más negativas ($\bar{y}_{\mathcal{B}} \approx -4.6$). Esto hace que $b$ disminuya y *se aleje* de $4.2$, y que los parámetros oscilen con gran amplitud en cada época.

<!--en:a158ab12-->
::: {.slide title="El generador de minilotes y su agotamiento tras una pasada"}

<!--en:85923e2b-->
[Error frecuente al recorrer los datos]{.kicker}

<!--en:5f2da984-->
- **Agotamiento del generador de un solo uso:** Un generador de Python se agota tras una pasada y produce $0$ lotes en un segundo bucle `for`. Volver a llamar a `minibatches(...)` en cada época.

<!--en:ef71ecd5-->
::: {.slide title="Actualización en cuatro pasos y bucle de entrenamiento en doce líneas"}

<!--en:d811697c-->
[Bucle completo desde cero]{.kicker}

<!--en:e2ea1656-->
- **Precaución con la diferenciación automática:** La actualización de parámetros se ejecuta fuera del registro de gradientes y en cada paso se usa solo el gradiente del minilote actual.

<!--en:55e6850d-->
::: {.slide title="Predicción de la tasa de convergencia antes de ejecutar el código"}

<!--en:2139f508-->
[Teoría cuantitativa de la curva de pérdida]{.kicker}

<!--en:6764b800-->
- **Exceso de pérdida inicial:** Si se parte de un punto cercano a $(\mathbf{0}, 0)$, el exceso de pérdida inicial es $\frac{1}{2}(2^2 + (-3.4)^2 + 4.2^2) \approx 16.6$. Este valor supera en más de $5$ órdenes de magnitud la pérdida mínima debida al ruido, $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:ea4970a5-->
- **Contracción por época ($32$ pasos con $\eta = 0.03$):** En el cálculo con el gradiente esperado, cada paso multiplica el error de los parámetros por $(1 - \eta) = 0.97$ y el exceso de pérdida por $0.97^2$. Así, tras una época se espera que quede una fracción $0.97^{64} \approx 1/7$ del exceso de pérdida anterior (**reducción de $7\times$ por época**).

<!--en:a7de162c-->
::: {.slide title="Ejecución de entrenamiento con descenso exponencial hasta la pérdida mínima debida al ruido"}

<!--en:63718f6d-->
[Comprobación empírica]{.kicker}

<!--en:b6bfb9ed-->
Al ejecutar `train(lr=0.03)` durante 10 épocas, se observa que al principio la pérdida disminuye exponencialmente por un factor de $7\times$ por época y después se estabiliza cerca de la pérdida mínima debida al ruido que predice la teoría:

<!--en:8e013550-->
En escala logarítmica, la convergencia exponencial $(1 - \eta)^{64k}$ se aprecia como una recta descendente durante las primeras 7 épocas, hasta que el exceso de pérdida cae por debajo de la pérdida mínima debida al ruido, $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:2846cf2d-->
::: {.slide title="Verificación de la recuperación de los parámetros (2, −3.4) y 4.2"}

<!--en:086ee197-->
[Comprobación de la exactitud de los parámetros]{.kicker}

<!--en:84b2d4bf-->
- **Error estadístico frente a error numérico:** Los pesos y el sesgo aprendidos difieren de los parámetros verdaderos $(\mathbf{w}^*, b^*)$ en cantidades del orden del error estándar, $\sim \sigma / \sqrt{n} \approx 3.2 \times 10^{-4}$.

<!--en:b6701c45-->
- **Por qué la pérdida por sí sola no revela desviaciones del orden de $10^{-3}$:** Una desviación de $5 \times 10^{-4}$ en cada parámetro aumenta la pérdida de validación esperada en apenas $\sim 4 \times 10^{-7}$ ($<1\%$ de la pérdida mínima debida al ruido, que es de $5 \times 10^{-5}$).

<!--en:828fab7c-->
::: {.slide title="Tasa de aprendizaje y estabilidad: convergencia lenta frente a divergencia"}

<!--en:3881afee-->
[Límites del tamaño de paso]{.kicker}

<!--en:b2122e15-->
- **Intervalo de estabilidad del descenso de gradiente con lote completo ($0 < \eta < 2/\mu_{\max}$):** En el experimento con minilotes, la tasa $\eta = 0.003$ da lugar a un descenso lento (pérdida final $\approx 2$-$3$). Con $\eta \in \{0.03, 0.3\}$, se alcanza la pérdida mínima debida al ruido de $5 \times 10^{-5}$. Con $\eta = 3 > 2$, el error se multiplica aproximadamente por $1 - 3 = -2$ en cada paso y el desbordamiento da lugar a `nan`.

<!--en:bcbe2478-->
::: {.slide title="Repaso de conceptos: gradientes, cambio de escala de la pérdida y estabilidad" only="pytorch"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:29e819e3-->
¿Cómo funciona el bucle de entrenamiento en estos tres casos?

<!--en:5e4cecdf-->
1. **Omisión de `zero_grad()`:** Si se omite `param.grad.zero_()` en el bucle de entrenamiento, ¿qué vector se resta en el paso $t$ del valor de `param`? ¿Cómo evolucionan los parámetros al minimizar una función cuadrática en forma de cuenco?

<!--en:eed58c33-->
2. **Pérdida como suma frente a pérdida media:** Una función de pérdida calcula la *suma* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ en un minilote de tamaño $|\mathcal{B}| = 32$ sin dividir por $2|\mathcal{B}|$. ¿Qué tasa de aprendizaje $\eta$ reproduce el paso de la implementación desde cero con $\eta_{\textrm{scratch}} = 0.03$?

<!--en:ce98df1a-->
3. **Estabilidad al cambiar la escala de una característica:** Si se multiplica la característica $x_1$ por $10$, su varianza pasa a ser $100$ en lugar de $1$. ¿Qué ocurre con la tasa de aprendizaje máxima estable $\eta_{\max}$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:9f78f5fc-->
1. Si no se pone el gradiente a cero, en el paso $t$ se resta $\eta \sum_{s=1}^t \mathbf{g}_s$ (la tasa de aprendizaje por la suma de todos los gradientes hasta ese paso). Esto equivale a usar momentum sin atenuar los gradientes anteriores. Los parámetros sobrepasan el mínimo y oscilan sin converger.

<!--en:7e0d5430-->
2. La pérdida calculada como suma equivale a $2|\mathcal{B}| = 64$ veces la pérdida de la implementación desde cero. Por tanto, su gradiente es $64\mathbf{g}$. Para obtener el mismo paso, se divide la tasa de aprendizaje por $64$ y se obtiene $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$.

<!--en:0e672b88-->
3. Al multiplicar $x_1$ por $10$, el mayor valor propio de la hessiana $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ aumenta en un factor de aproximadamente $10^2 = 100$. El límite de estabilidad $\eta_{\max} = 2 / \mu_{\max}$ se reduce en la misma proporción ($100\times$) y pasa de $\approx 2$ a $\approx 0.02$.

<!--en:c669f7b8-->
::: {.slide title="Repaso de conceptos: gradientes, cambio de escala de la pérdida y estabilidad" except="pytorch"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:96ed735b-->
¿Cómo funciona el bucle de entrenamiento en estos dos casos?

<!--en:7dea0389-->
1. **Pérdida como suma frente a pérdida media:** Una función de pérdida calcula la *suma* $\sum_{i \in \mathcal{B}} (\hat{y}^{(i)} - y^{(i)})^2$ en un minilote de tamaño $|\mathcal{B}| = 32$ sin dividir por $2|\mathcal{B}|$. ¿Qué tasa de aprendizaje $\eta$ reproduce el paso de la implementación desde cero con $\eta_{\textrm{scratch}} = 0.03$?

<!--en:db60e24c-->
2. **Estabilidad al cambiar la escala de una característica:** Si se multiplica la característica $x_1$ por $10$, su varianza pasa a ser $100$ en lugar de $1$. ¿Qué ocurre con la tasa de aprendizaje máxima estable $\eta_{\max}$?

<!--en:557b98b6-2-->
**Respuestas:**

<!--en:d54fb870-->
1. La pérdida calculada como suma equivale a $2|\mathcal{B}| = 64$ veces la pérdida de la implementación desde cero. Por tanto, su gradiente es $64\mathbf{g}$. Para obtener el mismo paso, se divide la tasa de aprendizaje por $64$ y se obtiene $\eta = 0.03 / 64 \approx 4.69 \times 10^{-4}$.

<!--en:0154e750-->
2. Al multiplicar $x_1$ por $10$, el mayor valor propio de la hessiana $\mathbf{H} = \frac{1}{n}\mathbf{X}^\top\mathbf{X}$ aumenta en un factor de aproximadamente $10^2 = 100$. El límite de estabilidad $\eta_{\max} = 2 / \mu_{\max}$ se reduce en la misma proporción ($100\times$) y pasa de $\approx 2$ a $\approx 0.02$.

<!--en:ba43a2dd-->
::: {.slide title="Resumen e ideas clave"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:737a3372-->
| Etapa del entrenamiento | Operación matemática | Precauciones de implementación | Comprobación cuantitativa ($\sigma = 0.01, n = 1000$) |

<!--en:215f3976-->
| **1. Pasada hacia adelante y pérdida** | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$, $L_{\mathcal{B}} = \frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | Cambiar la forma de `y` a `(-1, 1)` para evitar el broadcasting `(B,) - (B, 1) -> (B, B)` | Pérdida inicial $\mathbb{E}[L(\mathbf{0}, 0)] \approx 16.6$ |

<!--en:eda190b3-->
| **2. Pasada hacia atrás** | $\nabla_{\mathbf{w}} L_{\mathcal{B}} = \frac{1}{|\mathcal{B}|}\mathbf{X}^\top(\hat{\mathbf{y}} - \mathbf{y})$ | Comparar el gradiente de `autograd` con el de la fórmula deducida a mano en un solo lote | Discrepancia máxima $\lesssim 10^{-7}$ (épsilon de máquina de `float32`) |

<!--en:617925ae-->
| **3. Actualización de parámetros con SGD** | $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ | Actualizar los parámetros fuera del registro de la diferenciación automática y usar solo el gradiente actual | El descenso de gradiente con lote completo es estable si $0 < \eta < 2/\mu_{\max}$. Con minilotes y $\eta=0.03$, la pérdida se reduce al principio por un factor de aproximadamente $7\times$ por época |

<!--en:72b424e3-->
| **4. Nuevo orden aleatorio en cada época** | Permutación uniforme de $\{0, \ldots, n-1\}$ | Crear un generador en cada época para evitar reutilizar el que se agota tras la época 1 | La pérdida se estabiliza en $\sigma^2/2 = 5 \times 10^{-5}$. El error en los pesos satisface $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_\infty \lesssim 10^{-3}$ |

<!--en:c7efc539-->
**A continuación (diseño orientado a objetos e implementación concisa):** Primero se organiza este bucle básico en las clases reutilizables `Module`, `DataModule` y `Trainer` (`LinearRegressionScratch`). Después se sustituyen los componentes escritos a mano por capas de alto nivel, funciones de pérdida de error cuadrático medio (MSE) y optimizadores del framework (`LinearRegression`).
