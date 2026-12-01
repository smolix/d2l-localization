<!--en:dbe3d8d5-->
# Datos sintéticos

<!--en:c9dd53f3-->
Los conjuntos de datos reales son difíciles de manejar y nunca vienen con las respuestas. Si entrenamos un algoritmo nuevo con registros reales de viviendas y obtenemos un vector de pesos $\hat{\mathbf{w}}$, no tenemos forma de conocer los parámetros verdaderos $\mathbf{w}^*$ que generaron los datos ni la pérdida mínima debida al ruido. Antes de aplicar una implementación a datos reales, quienes tienen experiencia en investigación la prueban con *datos sintéticos* generados a partir de un modelo conocido.

<!--en:007751a8-->
En un conjunto de datos sintéticos controlamos la distribución de las características (en inglés, features), los valores verdaderos de los pesos $\mathbf{w}^*$ y del sesgo $b^*$, el tamaño de la muestra $n$ y el nivel de ruido $\sigma$. Así podemos comprobar el código de dos maneras. Primero, verificamos si los parámetros aprendidos $(\hat{\mathbf{w}}, \hat{b})$ se acercan a $(\mathbf{w}^*, b^*)$. Después, comparamos la pérdida final con la pérdida mínima debida al ruido, cuyo valor teórico es $\frac{1}{2}\sigma^2$. En esta sección generamos el conjunto de datos sintéticos que usaremos en las tres secciones siguientes, examinamos sus diagramas de dispersión y calculamos el ajuste por mínimos cuadrados (en inglés, least squares) que nos servirá de referencia.

<!--en:ad7b0083-->
## Generación de los datos

<!--en:ef4135b1-->
Para trabajar con el álgebra matricial de varias características y, a la vez, facilitar la visualización, generamos $n = 1{,}000$ ejemplos de entrenamiento con $d = 2$ características. Para obtener la matriz de diseño $\mathbf{X} \in \mathbb{R}^{1000 \times 2}$, extraemos sus elementos de forma independiente de una distribución normal estándar, $X_{ij} \sim \mathcal{N}(0, 1)$. Generamos las etiquetas (en inglés, labels) a partir del modelo lineal

<!--en:ceffe8eb-->
con los parámetros verdaderos

<!--en:ddd6fb7a-->
y ruido gaussiano aditivo $\epsilon^{(i)} \sim \mathcal{N}(0, \sigma^2)$ con desviación estándar $\sigma = 0.01$. La señal $(\mathbf{X}\mathbf{w}^* + b^*)$ varía en una escala de varias unidades, mientras que el nivel de ruido $\sigma = 0.01$ es cientos de veces menor. Por tanto, cualquier optimizador que funcione correctamente debería recuperar $\mathbf{w}^*$ y $b^*$ con un error de unas pocas milésimas como máximo.

<!--en:11e04bc9-->
Como JAX utiliza claves explícitas para generar números seudoaleatorios de forma funcional (:numref:`sec_ndarray`), el generador de datos recibe un argumento adicional, la clave `key`. La obtenemos con `d2l.get_key`, una función auxiliar con estado.

<!--en:0f375d73-->
Extraigamos $2{,}000$ ejemplos con $\mathbf{w}^* = (2, -3.4)$, $b^* = 4.2$ y $\sigma = 0.01$. Reservaremos los primeros $1{,}000$ para el entrenamiento y los $1{,}000$ restantes para la validación. Los ejemplos de validación proceden de la misma distribución que los de entrenamiento, pero nunca los usamos durante el ajuste. Al evaluar la pérdida en esos ejemplos, medimos el error de predicción del modelo en datos nuevos. Examinaremos esta distinción en detalle en la :numref:`sec_generalization_basics`.

<!--en:5245bfbb-->
Cada fila de `X` contiene un vector de características de dos dimensiones y cada fila de `y` contiene la etiqueta escalar correspondiente. Podemos hacer una comprobación básica de inmediato si examinamos el primer ejemplo y despejamos su ruido, $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$.

<!--en:3ad23f9c-->
Compruebe a mano el cálculo para el primer ejemplo. El valor de $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ coincide con $y^{(1)}$ salvo por una pequeña perturbación extraída de la distribución $\mathcal{N}(0, 0.01^2)$.

<!--en:27181f46-->
## Inspección de los datos

<!--en:f9f75fac-->
Antes de ajustar ningún modelo, representemos la etiqueta $y$ frente a cada una de las características $x_1$ y $x_2$ por separado:

<!--en:91fc7890-->
Cada diagrama de dispersión muestra una tendencia lineal clara con el signo esperado. El valor de $y$ aumenta con $x_1$ (pendiente $+2$) y disminuye más deprisa al aumentar $x_2$ (pendiente $-3.4$). ¿Por qué los puntos de cada diagrama 2D forman una banda gruesa en vez de una línea muy fina si el nivel de ruido $\sigma = 0.01$ es tan pequeño? Al representar $y$ solo frente a $x_2$, se omite la variación de $x_1$ de un punto a otro. El término omitido $2 x_1$ tiene una desviación estándar de $2$, de modo que los puntos se dispersan verticalmente en una banda de varias unidades de ancho. En las proyecciones marginales 2D de una relación multivariante, la variación de las coordenadas que no se representan siempre se manifiesta como dispersión vertical aparente.

<!--en:afe3cea8-->
## Recuperación de los parámetros

<!--en:956882f2-->
En la :numref:`subsec_linear-regression-analytic-solution` dedujimos la solución en forma cerrada a partir de las ecuaciones normales. Calculemos ahora la solución exacta por mínimos cuadrados $(\hat{\mathbf{w}}, \hat{b})$ para los 1000 ejemplos con `lstsq` y la matriz de diseño aumentada $[\mathbf{X}, \mathbf{1}]$. Así obtenemos el ajuste de referencia para esta muestra finita. En la sección siguiente intentaremos reproducirlo mediante SGD con minilotes (:numref:`sec_linear_scratch`):

<!--en:7c381e18-->
Ahora mostramos los errores de estimación observados junto con el error estándar previsto $\sigma / \sqrt{n}$.

<!--en:fd42669e-->
Aunque `lstsq` minimiza la pérdida empírica con precisión de máquina, las estimaciones $(\hat{\mathbf{w}}, \hat{b})$ difieren de los valores verdaderos $(2, -3.4, 4.2)$ en la cuarta cifra decimal. Esa pequeña discrepancia se debe al *error estadístico de estimación*. Por azar, las 1000 realizaciones del ruido $\boldsymbol{\epsilon}$ presentan una ligera correlación con las columnas de $\mathbf{X}$. Por eso, las pendientes del plano de mínimos cuadrados cambian en una cantidad del orden de $\sigma / \sqrt{n} = 0.01 / \sqrt{1000} \approx 3 \times 10^{-4}$ (ejercicio :exref:`ex_synthetic-regression-data-recovery-under-noise`). El límite lo imponen los datos. Incluso con un cálculo numérico exacto, ningún estimador insesgado que use estos 1000 puntos con ruido tiene un error cuadrático esperado menor (la *cota de Cramér-Rao*). En una ejecución concreta, el azar puede acercar la estimación al valor verdadero. En el ejercicio :exref:`ex_synthetic-regression-data-misspecified` veremos qué ocurre cuando la función que genera los datos es no lineal. En ese caso, el método de mínimos cuadrados encuentra su mejor aproximación lineal para la distribución de las características.

<!--en:30ac03ff-->
## Resumen

<!--en:80072e72-->
Generamos datos sintéticos a partir del modelo lineal conocido $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$, con $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ y $\sigma = 0.01$. Así disponemos de dos referencias cuantitativas que los datos reales no ofrecen. Conocemos tanto la pérdida mínima debida al ruido, $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$, como los parámetros verdaderos. Al representar $y$ frente a una sola coordenada $x_j$, la variación de las características que quedan fuera del gráfico se refleja en la dispersión vertical. Así, un plano casi sin ruido aparece como una banda ancha en dos dimensiones. Incluso la solución exacta de mínimos cuadrados se desvía de $(\mathbf{w}^*, b^*)$ por un error estadístico de estimación del orden de $\sigma/\sqrt{n}$ ($\approx 3 \times 10^{-4}$ para $n = 1{,}000$). Ese orden de magnitud indica con qué exactitud esperamos recuperar los parámetros mediante optimización iterativa en la sección siguiente.

<!--en:2294243a-->
## Ejercicios

<!--en:26bd0fb8-->
1. [code] **Recuperación de los parámetros en presencia de ruido.** ● Repita el ajuste por mínimos cuadrados de la :numref:`subsec_synthetic-regression-data-recovery` con 1000 conjuntos de datos independientes para cada configuración que se indica a continuación. Mida la desviación estándar del error de estimación $\hat{w}_1 - w_1^*$ del primer peso.
    1. Varíe `noise` entre los valores de $\{0.001, 0.01, 0.1, 1\}$ con 1000 ejemplos de entrenamiento. Luego varíe el número $n$ de ejemplos de entrenamiento entre los valores de $\{10, 100, 1{,}000, 10{,}000\}$ con `noise=0.01`. Represente ambas series de mediciones junto con la predicción $\sigma/\sqrt{n}$ en ejes logarítmicos.
    1. Halle el menor $n$ para el que la medición difiere de $\sigma/\sqrt{n}$ en un 10 % como máximo. Indique qué aproximación empleada para obtener esa predicción deja de ser válida con menos ejemplos.
    1. Escriba $\tilde{\mathbf{X}} = [\mathbf{X}, \mathbf{1}]$, $\tilde{\mathbf{w}}^* = (\mathbf{w}^*, b^*)$ y $\hat{\tilde{\mathbf{w}}} = (\hat{\mathbf{w}}, \hat{b})$. Demuestre a partir de las ecuaciones normales que $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ y deduzca de esta igualdad la covarianza $\textrm{Cov}(\hat{\tilde{\mathbf{w}}}) = \sigma^2(\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$ para una matriz de diseño fija. A continuación, genere características correlacionadas mediante $x_2 = \rho x_1 + \sqrt{1 - \rho^2}\, z$, con $x_1$ y $z$ independientes y de distribución normal estándar, para $\rho \in \{0, 0.9, 0.99\}$. Use la fórmula de la covarianza para predecir el error estándar de $\hat{w}_1$ y compruebe la predicción numéricamente. Explique por qué las predicciones $\hat{\tilde{\mathbf{w}}}^\top \tilde{\mathbf{x}}$, con $\tilde{\mathbf{x}} = (\mathbf{x}, 1)$, siguen siendo exactas en ejemplos nuevos de la misma distribución aun cuando los pesos se estiman con poca exactitud.
   :exlabel:`ex_synthetic-regression-data-recovery-under-noise`

<!--en:7fb8973a-->
1. [code] **Un modelo que no se ajusta a los datos.** ● Añada a cada etiqueta el término $c\,x_1^2$ con $c = 0.5$, de modo que las etiquetas dejen de seguir una función lineal de las características. Ajuste el modelo lineal por mínimos cuadrados como en esta sección.
    1. A partir de $\mathbb{E}[x_1^2] = 1$ y $\mathbb{E}[x_1^3] = 0$, prediga cuáles de las estimaciones $\hat{w}_1$, $\hat{w}_2$ y $\hat{b}$ se alejarán de sus valores verdaderos y en cuánto, aproximadamente.
    1. Compruebe la predicción con $n \in \{100, 1{,}000, 10{,}000\}$ ejemplos de entrenamiento. ¿Qué errores de estimación disminuyen al aumentar $n$ y cuáles no? ¿Cómo se comparan los que disminuyen con $\sigma/\sqrt{n}$?
    1. Con los datos originales de esta sección, una implementación correcta pasaría una prueba que detectara cualquier error en los parámetros superior a $10^{-3}$, unos tres errores estándar. ¿Daría esa prueba por defectuosa una implementación correcta con los datos modificados? Explique qué se puede deducir del éxito o el fracaso de la prueba cuando el modelo no se ajusta a los datos.
   :exlabel:`ex_synthetic-regression-data-misspecified`

<!--en:b667324b-->
1. **La pérdida mínima debida al ruido y la fluctuación de la pérdida observada.** En la sección siguiente evaluaremos una ejecución de entrenamiento por su pérdida de validación, la media de $\frac{1}{2}(\hat{y} - y)^2$ en los 1000 ejemplos de validación.
    1. Demuestre que, para un ejemplo nuevo, la pérdida esperada de un modelo con los parámetros verdaderos es $\sigma^2/2$ y que ningún otro valor de los parámetros da una pérdida esperada menor. En torno a ese mínimo se estabiliza la pérdida de validación en una ejecución de entrenamiento correcta.
    1. Para $\epsilon \sim \mathcal{N}(0, \sigma^2)$ se cumple que $\mathbb{E}[\epsilon^4] = 3\sigma^4$. Calcule la desviación estándar de la pérdida $\frac{1}{2}\epsilon^2$ de un solo ejemplo. A partir de ella, calcule el error estándar de la pérdida de validación para los parámetros verdaderos en $n' = 1{,}000$ ejemplos y expréselo como fracción de ese mínimo.
    1. [code] Compruebe ambos resultados con los parámetros verdaderos en muchos conjuntos de validación independientes. Use el resultado del apartado (a) para hallar el menor error de los parámetros que aumente la pérdida esperada en un error estándar de la pérdida de validación. Compárelo con el umbral de $10^{-3}$ para el error de los parámetros del ejercicio anterior.
   :exlabel:`ex_synthetic-regression-data-loss-floor`

<!--en:e071e12b-->
[Discusiones](https://d2l.discourse.group/t/6662)

<!--en:be388e90-->
[Discusiones](https://d2l.discourse.group/t/6663)

<!--en:6f0f1fa4-->
[Discusiones](https://d2l.discourse.group/t/6664)

<!--en:b998e753-->
[Discusiones](https://d2l.discourse.group/t/17975)

<!--en:2ed41750-->
Datos sintéticos para regresión: verificación con los parámetros verdaderos<br>
**parámetros conocidos · generador gaussiano · pérdida mínima debida al ruido · error estadístico de estimación**

<!--en:ff3e9dca-->
::: {.slide title="¿Por qué depurar el código de aprendizaje automático con datos sintéticos?"}

<!--en:66f66102-->
[El dilema de la depuración]{.kicker}

<!--en:f6e6f2c3-->
- **Ambigüedad de los datos reales:** Cuando la pérdida se estanca con datos reales, ¿está mal especificado el modelo, están dañadas las etiquetas o hay un fallo en el código que pasa inadvertido?

<!--en:54e67ecc-->
- **Verdad de referencia controlada:** Al generar $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ con $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$ y $\sigma = 0.01$, el modelo lineal y la pérdida cuadrática son estadísticamente óptimos por construcción.

<!--en:4d99c362-->
- **Criterio cuantitativo para superar la prueba:** Si la pérdida no se acerca a la pérdida mínima debida al ruido, $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$, o si las estimaciones de los parámetros verdaderos $(\mathbf{w}^*, b^*)$ quedan fuera de la tolerancia de $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$, conviene revisar el código.

<!--en:d7691e62-->
::: {.slide title="Proceso generador de datos con parámetros verdaderos"}

<!--en:697851d4-->
[Especificación matemática]{.kicker}

<!--en:4dc08b7b-->
- **Parámetros verdaderos y alta relación señal-ruido (SNR):** Pesos $\mathbf{w}^* = (2, -3.4)^\top$, sesgo $b^* = 4.2$ y desviación estándar de la señal $\sqrt{2^2 + (-3.4)^2} \approx 3.94$ (unas $400\times$ la desviación estándar del ruido, $\sigma = 0.01$)

<!--en:e01df669-->
- **División en entrenamiento y validación:** Al extraer $2{,}000$ ejemplos independientes e idénticamente distribuidos, se obtienen $1{,}000$ ejemplos de entrenamiento para el ajuste y $1{,}000$ de validación para la evaluación fuera de la muestra.

<!--en:820c5e2f-->
::: {.slide title="Implementación del generador de datos sintéticos"}

<!--en:88a2d6d8-->
[Generación vectorizada de datos]{.kicker}

<!--en:b4b76810-->
- **Forma de columna explícita `(-1, 1)`:** Al cambiar la forma de `w` a `(d, 1)`, se garantiza que `matmul(X, w)` produzca una columna de forma `(n, 1)`. Esta coincide con la forma de `eps`, `(n, 1)`, y así se evita que el broadcasting produzca por error una suma externa de forma `(n, n)`.

<!--en:20fb2ed6-->
::: {.slide title="División explícita de claves del generador de números seudoaleatorios (PRNG) en JAX" only="jax"}

<!--en:901bc94e-->
[Aleatoriedad sin estado · JAX]{.kicker}

<!--en:0e314633-->
- **Por qué dividir las claves:** Si se usa la *misma* `key` para generar `X` y `eps`, se reutiliza la misma fuente de aleatoriedad en ambas extracciones normales. `jax.random.split` genera de forma determinista dos subclaves independientes, `key1` y `key2`.

<!--en:c17ceb2e-->
::: {.slide title="Inspección de los tensores generados y del ruido observado"}

<!--en:0c466f91-->
[Comprobación básica de los datos]{.kicker}

<!--en:f25e1fa3-->
Se extraen $2{,}000$ ejemplos y se examina el primer par de entrenamiento $(\mathbf{x}^{(1)}, y^{(1)})$ junto con el ruido observado en ese ejemplo, $\epsilon^{(1)} = y^{(1)} - (\mathbf{w}^{*\top}\mathbf{x}^{(1)} + b^*)$:

<!--en:4c44d0b0-->
Comprobar directamente que $2 x_1^{(1)} - 3.4 x_2^{(1)} + 4.2$ coincide con la etiqueta observada $y^{(1)}$ salvo por la pequeña perturbación gaussiana $\epsilon^{(1)}$, del orden de $\sigma = 0.01$.

<!--en:2fbb2298-->
::: {.slide title="Por qué los diagramas de dispersión marginales en 2D muestran bandas anchas"}

<!--en:9914b045-->
[Intuición geométrica]{.kicker}

<!--en:458d70d1-->
Si $\sigma = 0.01$ es tan pequeño, ¿por qué al representar $y$ frente a $x_1$ y a $x_2$ por separado aparecen nubes de puntos de varias unidades de espesor vertical en lugar de líneas muy finas?

<!--en:149b790b-->
- **Proyección al omitir una variable:** En el espacio 3D $(x_1, x_2, y)$, casi todos los $1{,}000$ puntos quedan dentro de un margen vertical de $\pm 0.03$ ($3\sigma$) respecto al plano inclinado $y = 2x_1 - 3.4x_2 + 4.2$.

<!--en:7c7cd578-->
- **Varianza de la característica omitida:** Al proyectar sobre $(x_2, y)$, la contribución de la coordenada omitida de cada punto, $2x_1 \sim \mathcal{N}(0, 4)$, se refleja en la dispersión vertical ($\textrm{std} = 2.0$). Al proyectar sobre $(x_1, y)$, esa contribución es $-3.4x_2$ ($\textrm{std} = 3.4$).

<!--en:93b1bc7d-->
En los diagramas de dispersión marginales en 2D de una función multivariante, la variación de las características que no se representan siempre se refleja en la dispersión vertical.

<!--en:7360c17c-->
::: {.slide title="Pérdida mínima debida al ruido con los parámetros verdaderos"}

<!--en:42df1fda-->
[Referencia teórica]{.kicker}

<!--en:5ca1df46-->
- **Pérdida mínima debida al ruido:** Como las futuras realizaciones del ruido $\epsilon \sim \mathcal{N}(0, \sigma^2)$ son independientes de $\mathbf{x}$, *ningún* predictor puede alcanzar una pérdida de validación esperada inferior a $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:15095610-->
- **Fluctuación en una muestra finita:** Con $n' = 1{,}000$ ejemplos de validación, la media muestral de $\frac{1}{2}\epsilon^2$ fluctúa alrededor de $5 \times 10^{-5}$ con un error estándar de $\sigma^2/\sqrt{2n'} \approx 2.2 \times 10^{-6}$.

<!--en:06a33aae-->
::: {.slide title="Recuperación de los parámetros I: el error de estimación depende linealmente del ruido"}

<!--en:58261667-->
[Análisis estadístico de la recuperación de los parámetros]{.kicker}

<!--en:2eff2f8a-->
- **Cancelación de la señal:** Al sustituir $\mathbf{y} = \tilde{\mathbf{X}}\tilde{\mathbf{w}}^* + \boldsymbol{\epsilon}$ en las ecuaciones normales, el vector de parámetros verdaderos $\tilde{\mathbf{w}}^*$ se cancela en la expresión del error.

<!--en:1075f988-->
- **Ausencia de sesgo y límite sin ruido:** Como $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$, $\hat{\tilde{\mathbf{w}}}$ es un estimador insesgado ($\mathbb{E}[\hat{\tilde{\mathbf{w}}}] = \tilde{\mathbf{w}}^*$) y recupera $\tilde{\mathbf{w}}^*$ con precisión de máquina cuando $\sigma = 0$.

<!--en:95fa89b9-->
::: {.slide title="Recuperación de los parámetros II: con características isótropas se cumple X̃ᵀX̃ ≈ nI"}

<!--en:e1feba22-->
[Ley de los grandes números aplicada a la matriz de Gram]{.kicker}

<!--en:3168b44a-->
- **Concentración en la diagonal:** Los segundos momentos muestrales $\frac{1}{n}\sum_{i=1}^n (x_j^{(i)})^2$ se concentran en un intervalo estrecho alrededor de $\mathbb{E}[x_j^2] = 1$.

<!--en:9d5dac77-->
- **Desacoplamiento fuera de la diagonal:** Las medias muestrales de los productos cruzados $\frac{1}{n}\sum_{i=1}^n x_j^{(i)} x_k^{(i)}$ se concentran alrededor de $\mathbb{E}[x_j x_k] = 0$. Así se desacoplan los errores de los tres parámetros.

<!--en:7bea5ef7-->
::: {.slide title="Recuperación de los parámetros III: el límite inferior del error estándar, σ/√n"}

<!--en:51037c3f-->
[El límite estadístico]{.kicker}

<!--en:0933f563-->
- **Dependencia de la raíz cuadrada del tamaño de la muestra:** Dividir el error de estimación por un factor de $10\times$ exige multiplicar el número de ejemplos de entrenamiento por $100\times$ ($n = 100{,}000$). En cambio, dividir $\sigma$ por $10\times$ reduce de inmediato el error en un factor de $10\times$.

<!--en:ba157fba-->
- **Covarianza exacta:** La fórmula $\operatorname{Cov}(\hat{\tilde{\mathbf{w}}} \mid \tilde{\mathbf{X}}) = \sigma^2 (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}$ muestra que, cuando las características se acercan a la colinealidad, la varianza aumenta en las direcciones que los datos determinan peor.

<!--en:3cc55571-->
::: {.slide title="Verificación con código del ajuste de referencia por mínimos cuadrados"}

<!--en:bad5a28e-->
[Patrón de referencia]{.kicker}

<!--en:a6d08a77-->
Se resuelven las ecuaciones normales para los $n = 1{,}000$ ejemplos de entrenamiento con `lstsq` y se comparan los errores observados en los parámetros con $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$:

<!--en:a571df4e-->
- **Tolerancia para superar la prueba:** Al converger, se espera que cualquier optimizador iterativo de este capítulo estime cada parámetro con un error de hasta $\sim 10^{-3}$ ($\approx 3\text{ SE}$) respecto a su valor en $(\mathbf{w}^*, b^*)$.

<!--en:c26d20c4-->
::: {.slide title="Repaso de conceptos: pérdida mínima debida al ruido, tamaño de la muestra y colinealidad"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:a53f3b8a-->
Predecir el efecto cuantitativo de cada modificación del benchmark con datos sintéticos:

<!--en:bf23bb97-->
1. **Tamaño de la muestra frente al ruido:** ¿Cuál es el error estándar de $\hat{w}_1$ en los casos (a) $n = 100, \sigma = 0.01$ y (b) $n = 1{,}000, \sigma = 0.1$?

<!--en:8c48b484-->
2. **Término cuadrático omitido:** Las etiquetas se generan según $y = 2x_1 - 3.4x_2 + 4.2 + 0.5x_1^2 + \epsilon$, con $x_1, x_2 \sim \mathcal{N}(0, 1)$, y se ajusta el modelo lineal $\hat{y} = w_1 x_1 + w_2 x_2 + b$. ¿Qué parámetro absorbe el valor medio del término omitido $0.5x_1^2$ cuando $n \to \infty$?

<!--en:628ea3a3-->
3. **Características correlacionadas:** Si $x_2 = 0.99 x_1 + \sqrt{1 - 0.99^2}\,z$, ¿por qué la magnitud típica del error de cada peso $|\hat{w}_j - w_j^*|$ aumenta en un factor de $\sim 7\times$ mientras que las predicciones $\hat{\mathbf{w}}^\top\mathbf{x}$ siguen siendo cercanas a los valores verdaderos en nuevos puntos de prueba de la misma distribución?

<!--en:557b98b6-->
**Respuestas:**

<!--en:ca2b99de-->
1. (a) $\sigma / \sqrt{n} = 0.01 / \sqrt{100} = 10^{-3}$. (b) $0.1 / \sqrt{1000} \approx 3.16 \times 10^{-3}$.

<!--en:b068f1be-->
2. Se cumple que $\mathbb{E}[x_1^2] = 1$ y $\mathbb{E}[x_1 \cdot x_1^2] = \mathbb{E}[x_1^3] = 0$. Por tanto, el término cuadrático $0.5x_1^2$ es ortogonal a $x_1$. También es ortogonal a $x_2$, que es independiente de la primera característica y tiene media cero. El término desplaza la media de las etiquetas en $+0.5$, por lo que $\hat{b} \to 4.2 + 0.5 = 4.7$ mientras que $\hat{\mathbf{w}} \to (2, -3.4)^\top$.

<!--en:b38b5dce-->
3. Cuando $x_1 \approx x_2$, la varianza en la dirección de la diferencia $x_1 - x_2$, medida sobre un eje unitario, es muy pequeña ($1 - \rho = 0.01$). Por eso aumenta $\operatorname{Var}(\hat{w}_1 - \hat{w}_2)$. En los nuevos puntos de prueba de la misma distribución también se cumple $x_1 \approx x_2$, de modo que las predicciones dependen casi por completo de la suma $\hat{w}_1 + \hat{w}_2$, que sí se estima con precisión.

<!--en:ba43a2dd-->
::: {.slide title="Resumen e ideas clave"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:4f24074f-->
| Magnitud de referencia | Fórmula o definición | Valor en el ejemplo | Uso diagnóstico en las secciones siguientes |

<!--en:c31a22e8-->
| **Generador de datos** | $\mathbf{y} = \mathbf{X}\mathbf{w}^* + b^* + \boldsymbol{\epsilon}$ | $\mathbf{w}^* = (2, -3.4)^\top$, $b^* = 4.2$, $\sigma = 0.01$ | Modelo lineal con parámetros conocidos para las pruebas ($n = 1{,}000$ ejemplos de entrenamiento y $1{,}000$ de validación) |

<!--en:e3ccc6b9-->
| **Pérdida mínima debida al ruido** | $\mathbb{E}[L(\mathbf{w}^*, b^*)] = \frac{1}{2}\sigma^2$ | $5 \times 10^{-5}$ (o $\sigma^2 = 10^{-4}$ sin el factor $\frac{1}{2}$) | Nivel en torno al cual deberían estabilizarse las curvas de pérdida de entrenamiento y de validación |

<!--en:6b9d7afe-->
| **Error de estimación** | $\hat{\tilde{\mathbf{w}}} - \tilde{\mathbf{w}}^* = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\boldsymbol{\epsilon}$ | Exactamente cero cuando $\sigma = 0$ | Distinción entre el error de estimación debido al ruido y el error de optimización |

<!--en:3e6f3f25-->
| **Error estándar de los parámetros** | $\operatorname{SE}(\hat{w}_j) \approx \sigma / \sqrt{n}$ | $0.01 / \sqrt{1000} \approx 3.2 \times 10^{-4}$ | Tolerancia de $3\text{ SE} \approx 10^{-3}$ para aceptar o rechazar los pesos recuperados |
