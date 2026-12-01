<!--en:7cc9ced7-->
# Evaluación de clasificadores

<!--en:121a3d5c-->
El modelo de regresión softmax para Fashion-MNIST clasifica correctamente alrededor del $83\%$ de las imágenes de validación. ¿Una mayor exactitud (en inglés, accuracy) implica siempre que el clasificador es mejor? Solo cuando todas las clases tienen la misma importancia y todos los tipos de error tienen exactamente el mismo costo. En la práctica, tres situaciones frecuentes rompen esa simetría:

<!--en:7a43f517-->
1. **Desequilibrio de clases:** Cuando la clase positiva que nos interesa es poco frecuente (por ejemplo, si el $1\%$ de los pacientes tiene una enfermedad o el $0.1\%$ de las transacciones son fraudulentas), un clasificador inútil que predice siempre la clase mayoritaria alcanza una exactitud del $99\%$ o del $99.9\%$ sin detectar un solo positivo.

<!--en:d8351fee-->
2. **Costos asimétricos de los errores:** Pasar por alto una enfermedad que pone en peligro la vida del paciente (un falso negativo) tiene un costo mucho mayor que solicitar una prueba adicional por una falsa alarma (un falso positivo).

<!--en:a8597bfb-->
3. **Decisiones basadas en probabilidades:** Las reglas de decisión que se aplican a continuación utilizan directamente los valores numéricos de las probabilidades predichas $\hat{\mathbf{y}}$. Estas probabilidades solo son fiables si el clasificador está *calibrado*.

<!--en:14a27c94-->
En esta sección desarrollamos métricas y herramientas de diagnóstico para las tres situaciones. Estudiamos la *precisión* y la *exhaustividad* (en inglés, recall), los *umbrales de decisión según los costos*, los *diagramas de fiabilidad* (en inglés, reliability diagrams) y el *error de calibración esperado* (en inglés, expected calibration error, ECE). También estudiamos el *escalado por temperatura* (en inglés, temperature scaling), que se aplica después del entrenamiento.

<!--en:a1da9ee3-->
## Límites de la exactitud

<!--en:417aa5c5-->
### Desequilibrio de clases

<!--en:2bd57e26-->
Supongamos que hacemos una prueba de detección a $100{,}000$ personas para identificar una enfermedad cuya prevalencia es del $1\%$ ($1{,}000$ personas enfermas y $99{,}000$ sanas). Una regla trivial que ignora todos los resultados y predice siempre *sano* alcanza una exactitud del $99\%$ sin detectar un solo caso de enfermedad. Comparémosla ahora con una prueba de detección real que identifica al $90\%$ de los pacientes enfermos, pero da positivo por error en el $5\%$ de las personas sanas:

<!--en:a1277acc-->
| | enfermos (positivos) | sanos (negativos) |

<!--en:604bf2a8-->
| **clasificados como enfermos** | $900$ (TP) | $4{,}950$ (FP) |

<!--en:1ec73e35-->
| **clasificados como sanos** | $100$ (FN) | $94{,}050$ (TN) |

<!--en:5177f649-->
Las cuatro celdas de esta matriz de confusión binaria de $2 \times 2$ contienen los recuentos de *verdaderos positivos* ($\textrm{TP} = 900$), *falsos positivos* ($\textrm{FP} = 4{,}950$), *falsos negativos* ($\textrm{FN} = 100$) y *verdaderos negativos* ($\textrm{TN} = 94{,}050$). Al sumar los elementos de la diagonal y dividir por el total, obtenemos la exactitud (con el porcentaje redondeado): $94{,}950 / 100{,}000 = 95\%$. Por tanto, si solo consideramos la exactitud, la regla inútil «siempre sano» ($99\%$) queda por delante de una prueba que salva vidas ($95\%$).

<!--en:e532ec36-->
Para evaluar la detección de casos positivos, usamos dos proporciones con denominadores distintos. La *exhaustividad* (también llamada *sensibilidad* o *tasa de verdaderos positivos*) es la fracción de las personas enfermas que dan positivo. La *precisión* (o *valor predictivo positivo*) es la fracción de las personas con resultado positivo que tienen la enfermedad:

<!--en:7295cc2f-->
La primera columna reúne a todas las personas enfermas, de modo que la exhaustividad es $\textrm{recall} = 900 / 1{,}000 = 0.90$ (frente a $0$ con la regla «siempre sano»). La primera fila reúne a todas las personas con resultado positivo, de modo que la precisión es $\textrm{precision} = 900 / 5{,}850 \approx 0.15$. Solo el $15\%$ de quienes dan positivo tiene la enfermedad. Aunque solo el $5\%$ de las personas sanas da positivo, este grupo es tan numeroso que las falsas alarmas ($4{,}950$) superan los $900$ verdaderos positivos (el efecto del teorema de Bayes que vimos en la :numref:`subsec_probability_hiv_app`). En este ejemplo de detección clínica en dos etapas, una exhaustividad del $90\%$ con una precisión del $15\%$ se ajusta al objetivo de la primera prueba. Esta prueba económica detecta a casi todos los pacientes enfermos. Solo los $5{,}850$ pacientes que dan positivo pasan a la prueba de confirmación definitiva.

<!--en:6e6fd21c-->
Mantengamos fijas la exhaustividad intrínseca de la prueba ($0.90$) y su tasa de falsas alarmas ($0.05$) mientras variamos la prevalencia de la enfermedad entre los valores del conjunto $\{0.1\%, 1\%, 10\%, 50\%\}$:

<!--en:d197867b-->
En esta comparación, al variar la prevalencia mantenemos fija la respuesta del *clasificador* tanto entre las personas enfermas como entre las sanas. Por eso se conservan la exhaustividad y la tasa de falsas alarmas, mientras que la precisión depende en gran medida de la *prevalencia en la población*.

<!--en:95def482-->
### Costos asimétricos

<!--en:ba3b1ab3-->
Supongamos que pasar por alto a un paciente enfermo cuesta $\kappa_{\textrm{FN}} = 100$, mientras que una falsa alarma cuesta $\kappa_{\textrm{FP}} = 1$ (y un acierto cuesta $0$). Con estas penalizaciones, la regla «siempre sano» tiene un costo esperado de $100 \times 1{,}000 / 100{,}000 = 1.00$ por persona. El costo esperado de la prueba de detección es de $(100 \times 100 + 1 \times 4{,}950) / 100{,}000 \approx 0.15$ por persona, casi la séptima parte.

<!--en:fb21cc52-->
En general, supongamos que un clasificador estima la probabilidad $p = P(\textrm{sick} \mid \mathbf{x})$ de que un paciente esté enfermo. Predecir *sano* tiene un costo esperado de $p\,\kappa_{\textrm{FN}}$ y predecir *enfermo* tiene un costo esperado de $(1 - p)\,\kappa_{\textrm{FP}}$. Predecir *enfermo* minimiza el costo esperado siempre que

<!--en:4be2540d-->
Si los costos son iguales ($\kappa_{\textrm{FN}} = \kappa_{\textrm{FP}}$), recuperamos el umbral habitual de $1/2$ (clasificación por argmax). Sin embargo, con $\kappa_{\textrm{FN}} = 100$ y $\kappa_{\textrm{FP}} = 1$, el umbral óptimo baja a $1/101 \approx 0.01$. Incluso un riesgo predicho del $2\%$ justifica clasificar al paciente como positivo. Al bajar el umbral, la exhaustividad puede aumentar y la precisión suele disminuir. Cuando no se especifican los costos, en la práctica se suele resumir este compromiso con la media armónica de la precisión y la exhaustividad, la *puntuación F1* $= 2\,\textrm{precision}\cdot\textrm{recall}/(\textrm{precision} + \textrm{recall})$. Otra opción habitual es recorrer todos los umbrales con la curva ROC y la curva de precisión-exhaustividad (véanse los ejercicios :exref:`ex_classification-roc-curves` y :exref:`ex_classification-auc-ranking-probability`).

<!--en:fc7e81a1-->
## Calibración

<!--en:0901b61b-->
### Diagramas de fiabilidad

<!--en:9a6aa76c-->
Las reglas de decisión que tienen en cuenta los costos, como la de la :eqref:`eq_cost-threshold`, usan directamente el valor numérico de $p$. Por eso requieren que el clasificador esté *calibrado*. Entre los ejemplos para los que el clasificador indica una confianza de $\hat{p} \approx 0.80$, debería acertar en aproximadamente el $80\%$ de los casos.

<!--en:7637c572-->
En un problema con $q$ clases, comprobamos la calibración de la clase predicha. Para cada predicción del conjunto de validación, registramos la *confianza* $\hat{p}^{(i)} = \max_j \hat{y}^{(i)}_j$ y el indicador de acierto $c^{(i)} = \mathbf{1}(\operatorname{argmax}_j \hat{y}^{(i)}_j = y^{(i)})$. Agrupamos los ejemplos en los intervalos de confianza predicha $[0, 0.1), [0.1, 0.2), \ldots, [0.9, 1.0]$ y comparamos la confianza media $\bar{p}_b$ de cada intervalo con su exactitud empírica $a_b$. Al representar $a_b$ en función de $\bar{p}_b$, obtenemos un *diagrama de fiabilidad*. Los puntos de un modelo perfectamente calibrado se sitúan sobre la diagonal $a_b = \bar{p}_b$ en la población. La media de las diferencias absolutas entre exactitud y confianza, ponderada por el número de ejemplos de cada intervalo, define el *error de calibración esperado* (ECE):

<!--en:f2496eb4-->
Entrenemos en Fashion-MNIST la versión concisa del modelo `SoftmaxRegression` y recopilemos los logits `O` y las etiquetas `y` del conjunto de validación. Calculemos las estadísticas de fiabilidad de cada intervalo y el ECE, y tracemos el diagrama de fiabilidad:

<!--en:360c46ef-->
Para calcular la confianza de cada predicción, aplicamos en NumPy la función softmax con desplazamiento de los logits para mantener la estabilidad numérica (véase la :numref:`sec_softmax_scratch`) y tomamos la probabilidad máxima de cada fila.

<!--en:0fa013f2-->
A continuación, `reliability(conf, correct, num_bins=10)` usa `np.bincount` para agrupar las predicciones de validación en diez intervalos de igual amplitud según su confianza. Para cada intervalo, devuelve el recuento de muestras `n`, la confianza media `mean_conf` y la exactitud empírica `acc`. También devuelve `ece`, el error de calibración esperado ponderado por el número de muestras de cada intervalo:

<!--en:8dd1aa37-->
Seleccionamos solo los intervalos con al menos $100$ predicciones (`used = n >= 100`) para evitar que las fluctuaciones de las proporciones calculadas con muestras pequeñas distorsionen la curva. Representamos `acc[used]` en función de `mean_conf[used]` y trazamos también la diagonal ideal $y = x$:

<!--en:568a4892-->
En todos los intervalos con suficientes predicciones ($n_b \geq 100$), la exactitud empírica difiere de la confianza media en ocho puntos porcentuales como máximo. La curva queda ligeramente *por encima* de la diagonal (confianza media de $\sim 81\%$ frente a una exactitud de $\sim 83\%$, con un ECE inferior a $0.03$). Las redes profundas sobreparametrizadas suelen mostrar un marcado exceso de confianza. En cambio, el modelo de regresión softmax, de poca profundidad, ya está bien calibrado en Fashion-MNIST, aunque su confianza es ligeramente inferior a su exactitud.

<!--en:3b6a1d9b-->
### Escalado por temperatura

<!--en:5d23e99b-->
Cuando un diagrama de fiabilidad revela un desajuste de calibración, el *escalado por temperatura* :cite:`Guo.Pleiss.Sun.Weinberger.2017` permite corregirlo después del entrenamiento con un solo parámetro. Mantenemos fijos los pesos entrenados, dividimos los logits por una temperatura escalar $T > 0$ (véase la :numref:`sec_softmax`) y ajustamos $T$ para minimizar la entropía cruzada en una partición de validación reservada. Como la división por $T > 0$ conserva el orden de los logits, el escalado por temperatura mantiene intactas todas las predicciones de clase y, por tanto, la exactitud. Solo cambia la escala de la confianza ($T > 1$ reduce la confianza cuando es excesiva y $T < 1$ la aumenta cuando es insuficiente). Ajustemos $T$ con la primera mitad del conjunto de validación de Fashion-MNIST y comprobemos el ECE en la segunda mitad:

<!--en:1fafa900-->
La curva de fiabilidad indica que el modelo subestima ligeramente su probabilidad de acierto. En consonancia con ello, la temperatura ajustada queda justo por debajo de $1$ ($T \approx 0.9$) y el ECE, ya muy pequeño, apenas cambia.

<!--en:30ac03ff-->
## Resumen

<!--en:ac2f57c3-->
La exactitud por sí sola es una medida adecuada solo cuando las clases están equilibradas y todos los errores cuestan lo mismo. Cuando escasean los ejemplos positivos, los verdaderos negativos dominan la exactitud global. Por eso evaluamos la detección de positivos con dos medidas. La *exhaustividad* ($\textrm{TP}/(\textrm{TP}+\textrm{FN})$) es la fracción de los positivos reales que detecta el clasificador y es una propiedad intrínseca de este. La *precisión* ($\textrm{TP}/(\textrm{TP}+\textrm{FP})$) es la fracción de las predicciones positivas que son correctas. Según el teorema de Bayes, la precisión varía con la prevalencia en la población. Si los falsos negativos tienen un costo $\kappa_{\textrm{FN}}$ y los falsos positivos tienen un costo distinto $\kappa_{\textrm{FP}}$, la regla que minimiza el costo esperado consiste en predecir la clase positiva cuando $p > \kappa_{\textrm{FP}}/(\kappa_{\textrm{FP}} + \kappa_{\textrm{FN}})$. Esta regla requiere que las probabilidades predichas estén calibradas. Los diagramas de fiabilidad y el error de calibración esperado permiten comprobar hasta qué punto la confianza predicha coincide con la exactitud observada. Después del entrenamiento, ajustamos una sola temperatura $T > 0$ con datos reservados. Así cambiamos la escala de la confianza sin alterar la exactitud.

<!--en:2294243a-->
## Ejercicios

<!--en:54de36c7-->
1. **Decisiones óptimas y opción de abstenerse.** En un problema multiclase, sea $\kappa_{ij}$ el costo de predecir la clase $i$ cuando la clase verdadera es $j$, y sea $p(j \mid x)$ la probabilidad de la clase $j$ dada la entrada $x$.
    1. Exprese el costo esperado de predecir $i$ en función de los costos y de $p(j \mid x)$. Indique la regla que selecciona el valor óptimo de $i$. Compruebe que, para dos clases, la regla se reduce a la :eqref:`eq_cost-threshold`.
    1. Suponga que acertar cuesta $0$ y equivocarse cuesta $\lambda_s$. Permita que el clasificador opte por *abstenerse* de predecir, con un costo fijo de $\lambda_r < \lambda_s$. Deduzca qué umbral debe superar la probabilidad de la clase más probable para que predecir cueste menos, en esperanza, que abstenerse.
    1. En el diagnóstico médico, remitir un caso a un especialista cuesta poco en comparación con un diagnóstico erróneo. Suponga que $\lambda_r/\lambda_s = 0.05$. Calcule el umbral e indique qué debería hacer el clasificador ante una predicción con una confianza de $0.9$. Describa luego un caso en el que comunicar la distribución completa $p(y \mid x)$ resulte más útil para el médico que predecir una clase o abstenerse.

    *Adaptado de Kevin Murphy,
    [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html),
    ejercicio 5.1.*

<!--en:172e14ac-->
1. **Pérdida ponderada por clase.** En el ejemplo de la prueba de detección de la :numref:`subsec_beyond-accuracy`, pasar por alto a un paciente enfermo cuesta mucho más que una falsa alarma. Asigne a cada clase $j$ un peso $w_j > 0$ y entrene $f$ con la pérdida media ponderada por clase

   $$\frac{1}{n} \sum_{i=1}^n w_{y^{(i)}}\, l\big(f(\mathbf{x}^{(i)}), y^{(i)}\big),$$

   donde $l$ es la pérdida de entropía cruzada e $y^{(i)}$ es la clase del ejemplo $i$. Así, cada ejemplo de la clase $j$ cuenta $w_j$ veces.
    1. Suponga que, al extraer los ejemplos de entrenamiento, la probabilidad a priori de la clase es $p(y)$ y la densidad condicional dada la clase es $p(\mathbf{x} \mid y)$. Considere otra distribución con las mismas densidades condicionales y con probabilidades a priori de clase proporcionales a $w_y\, p(y)$. Demuestre que la esperanza de la pérdida ponderada por clase en la distribución original es proporcional a la esperanza de la pérdida sin ponderar en la nueva distribución. Indique qué cambio en los datos de entrenamiento produciría el mismo efecto sin modificar la pérdida.
    1. Fije una entrada $\mathbf{x}$ con probabilidades de clase $p(j \mid \mathbf{x})$ y suponga que el modelo puede producir cualquier distribución $\hat{\mathbf{y}}$. Demuestre que la pérdida ponderada esperada
       $$-\sum_j w_j\, p(j \mid \mathbf{x}) \log \hat{y}_j$$
       alcanza su mínimo cuando $\hat{y}_j \propto w_j\, p(j \mid \mathbf{x})$.
    1. Para las dos clases «sano» y «enfermo», determine qué umbral debe superar $p(\textrm{sick} \mid \mathbf{x})$ para que el $\arg\max$ de esta distribución $\hat{\mathbf{y}}$ sea «enfermo». Elija los pesos de modo que el umbral coincida con el de la :eqref:`eq_cost-threshold`. Explique por qué elegir $w_\textrm{sick} > w_\textrm{healthy}$ aumenta la exhaustividad y qué efecto tiene esta elección sobre el número de falsos positivos.

<!--en:eacb1094-->
1. **Calibración y utilidad.** En un problema de diez clases, todas las clases tienen el mismo número de ejemplos.
    1. Un clasificador ignora la entrada, asigna una probabilidad de $0.1$ a cada clase y resuelve los empates al azar. Demuestre que está calibrado y calcule su exactitud.
    1. Otro clasificador acierta en el 95 % de los ejemplos y siempre indica una confianza de $1$. Trace su diagrama de fiabilidad y calcule su error de calibración esperado.
    1. Explique por qué la calibración y la exactitud miden aspectos distintos y por qué ninguna puede sustituir a la otra cuando se usa el umbral de la :eqref:`eq_cost-threshold` para tomar una decisión.

<!--en:c44b4167-->
1. [code] **Curvas ROC.** Un clasificador binario que asigna una puntuación $s \in (0, 1)$ a la clase positiva puede usar cualquier umbral $\tau \in [0, 1]$, no solo el habitual de $\frac{1}{2}$. La regla consiste en predecir la clase positiva siempre que $s > \tau$. La *curva ROC* representa la tasa de verdaderos positivos (exhaustividad) en función de la tasa de falsos positivos $\textrm{FP}/(\textrm{FP}+\textrm{TN})$ a medida que $\tau$ disminuye de $1$ a $0$. Simule $1000$ ejemplos positivos y $1000$ negativos con puntuaciones $s = \sigma(z)$, donde $\sigma(z) = 1/(1 + \exp(-z))$ es la función sigmoide. Use $z \sim \mathcal{N}(\mu, 1)$ para los positivos y $z \sim \mathcal{N}(0, 1)$ para los negativos.
    1. Calcule y trace la curva ROC para cada valor de $\mu \in \{0, 1, 2\}$. Indique a qué puntos del gráfico corresponden los valores extremos $\tau = 1$ y $\tau = 0$.
    1. Demuestre que, si las puntuaciones del clasificador son independientes de las etiquetas, su curva ROC traza la diagonal en esperanza.
    1. Para $\mu = 2$, trace la *curva de precisión-exhaustividad*. Represente la precisión en función de la exhaustividad al variar $\tau$, primero con igual número de positivos y negativos y luego con un 1 % de ejemplos positivos. Para aproximar esta última proporción, conserve 1000 negativos y extraiga 10 positivos. También puede ajustar los pesos para obtenerla exactamente. Explique por qué, al variar solo la prevalencia, la curva ROC de la población se mantiene mientras que la curva de precisión-exhaustividad desciende. Indique cuál de las dos describe mejor la prueba de detección de esta sección.
   :exlabel:`ex_classification-roc-curves`

<!--en:12f1181f-->
1. [code] **El AUC como probabilidad de ordenar correctamente un par.** ● Este ejercicio utiliza las curvas ROC y las puntuaciones simuladas del ejercicio :exref:`ex_classification-roc-curves`.
    1. Suponga que no hay empates entre puntuaciones. Demuestre que el área bajo la curva ROC es igual a la probabilidad de que un ejemplo positivo elegido al azar obtenga una puntuación mayor que la de un ejemplo negativo elegido al azar. Así, el área resume la calidad de la ordenación sin necesidad de elegir un umbral.
    1. Calcule esta probabilidad en forma cerrada para las puntuaciones simuladas y compárela con el área bajo cada curva calculada mediante la regla del trapecio.
    1. Evalúe el modelo entrenado de regresión softmax con la curva ROC y el AUC en las imágenes de validación de dos clases $a$ y $b$. Tome $a$ como clase positiva y use la puntuación $s = \sigma(o_a - o_b)$, la sigmoide de la diferencia entre los dos logits. Hágalo para los pares «zapatilla deportiva» frente a «sandalia» y «camisa» frente a «camiseta». Compare el orden de los dos valores del AUC con los elementos de la matriz de confusión $\mathbf{C}$ de la :numref:`sec_softmax_scratch` correspondientes a esos pares. Explique por qué ambos diagnósticos pueden diferir.
   :exlabel:`ex_classification-auc-ranking-probability`

<!--en:a409f106-->
1. [code] **Escalado por temperatura.** En el texto se ajusta $T$ con la primera mitad de las imágenes de validación.
    1. Trace los diagramas de fiabilidad de la segunda mitad antes y después del escalado y demuestre que la exactitud se mantiene.
    1. Ajuste ahora $T$ con las imágenes de entrenamiento y compare el resultado con el valor de $T$ del texto. Explique por qué conviene ajustar la temperatura con datos que no se usaron para entrenar el modelo.
    1. Calcule el error de calibración esperado del modelo sin escalado con 5, 10 y 20 intervalos. ¿En qué medida depende el resultado de cómo se agrupen las predicciones en intervalos?

<!--en:9e600c28-->
[Discusiones](https://d2l.discourse.group/t/6808)

<!--en:a3a9a641-->
[Discusiones](https://d2l.discourse.group/t/6809)

<!--en:b6d8a399-->
[Discusiones](https://d2l.discourse.group/t/6810)

<!--en:9edc49e3-->
[Discusiones](https://d2l.discourse.group/t/17981)

<!--en:e439b3a5-->
Evaluación de clasificadores: precisión, exhaustividad, costos y calibración<br>**desequilibrio de clases · exhaustividad y precisión · efecto de la prevalencia según el teorema de Bayes · umbrales de decisión según los costos · diagramas de fiabilidad · ECE · escalado por temperatura**

<!--en:c21a7ab4-->
::: {.slide title="Cuándo una mayor exactitud indica un peor clasificador"}

<!--en:62a3c34a-->
[Límites de la exactitud como único criterio]{.kicker}

<!--en:2dc8e637-->
El clasificador de Fashion-MNIST alcanzó una exactitud de $\sim 83\%$ con $10$ clases equilibradas y el mismo costo para cada error. Tres condiciones rompen esa simetría:

<!--en:7f2be955-->
- **Fuerte desequilibrio de clases:** Con una prevalencia de la enfermedad del $1\%$, predecir siempre *sano* da una exactitud del $99\%$ pese a detectar **cero** casos positivos.

<!--en:b5c7af0a-->
- **Costos asimétricos de los errores:** Pasar por alto una enfermedad ($\mathrm{FN}$) cuesta mucho más que solicitar una prueba de confirmación por una falsa alarma ($\mathrm{FP}$).

<!--en:f5adff1c-->
- **Decisiones basadas en probabilidades:** Las reglas de decisión aplican el umbral directamente a $\hat{p} = P(y \mid \mathbf{x})$ y requieren que la confianza de las predicciones coincida con la exactitud empírica (*calibración*).

<!--en:66b01190-->
::: {.slide title="Matriz de confusión binaria con desequilibrio de clases"}

<!--en:4b57af78-->
[Caso de referencia con una prevalencia de la enfermedad del 1 %]{.kicker}

<!--en:38dd4b89-->
Se aplica una prueba de detección a $100{,}000$ personas con una prevalencia del $1\%$ ($1{,}000$ enfermas y $99{,}000$ sanas). La prueba detecta al $90\%$ de las personas enfermas ($\mathrm{TP}=900, \mathrm{FN}=100$) y da positivo por error en el $5\%$ de las sanas ($\mathrm{FP}=4{,}950, \mathrm{TN}=94{,}050$):

<!--en:90f3dd51-->
- **La paradoja de la exactitud:** Al sumar los aciertos de la diagonal y dividir por el total, se obtiene una exactitud de $(900 + 94{,}050) / 100{,}000 = 94.95\%$. Según este único criterio, la regla inútil de predecir *«siempre sano»* ($99.0\%$) supera a una prueba que detecta al $90\%$ de los pacientes enfermos.

<!--en:2a0dba2f-->
- **Por qué falla la exactitud:** Los verdaderos negativos ($\mathrm{TN} = 94{,}050$) aportan la mayoría de los aciertos. Incluso si se detectara a los $1{,}000$ pacientes enfermos, esos aciertos representarían solo el $1\%$ del total de personas evaluadas.

<!--en:8780283e-->
::: {.slide title="Detección de positivos: exhaustividad y precisión"}

<!--en:c641e01c-->
[Proporción por columna frente a proporción por fila]{.kicker}

<!--en:5c68dd5e-->
Para evaluar la detección de positivos sin que predominen los verdaderos negativos ($\mathrm{TN}$), se usan dos proporciones complementarias:

<!--en:7da917ce-->
- **Exhaustividad ($900/1{,}000 = 0.90$):** Fracción de pacientes enfermos que la prueba detecta (frente a $0.00$ con la regla *«siempre sano»*)

<!--en:67d72881-->
- **Precisión ($900/5{,}850 \approx 0.154$):** Fracción de las personas con resultado positivo que están enfermas. Solo el $5.85\%$ de la población pasa a la prueba de confirmación.

<!--en:af5f1a62-->
::: {.slide title="Cómo varía la precisión con la prevalencia en la población"}

<!--en:333579bb-->
[El teorema de Bayes en la evaluación de clasificadores]{.kicker}

<!--en:7f7cf0ff-->
Se mantienen fijas la exhaustividad intrínseca ($0.90$) y la tasa de falsas alarmas ($\mathrm{FPR} = 0.05$) mientras se varía la prevalencia de la enfermedad $\pi = P(\text{sick})$.

<!--en:59c56994-->
::: {.slide title="Dependencia de la precisión respecto a la prevalencia según el teorema de Bayes"}

<!--en:333579bb-2-->
[El teorema de Bayes en la evaluación de clasificadores]{.kicker}

<!--en:0450a6a6-->
- **Medidas intrínsecas y medidas que dependen de la prevalencia:** En esta comparación, las tasas del *clasificador* dentro de cada clase se mantienen fijas (exhaustividad y $\mathrm{FPR}$). Según el teorema de Bayes, la precisión
  $$P(\text{sick} \mid \text{flagged}) = \frac{\text{recall}\cdot\pi}{\text{recall}\cdot\pi + \mathrm{FPR}\cdot(1-\pi)}$$
  varía con la prevalencia $\pi$ en la población.

<!--en:85831bb4-->
::: {.slide title="Costos asimétricos de los errores y riesgo esperado"}

<!--en:cb88d5b6-->
[Evaluación según los costos de los errores]{.kicker}

<!--en:3a866b7c-->
Cuando los falsos negativos y los falsos positivos tienen costos distintos, $\kappa_{\mathrm{FN}}$ y $\kappa_{\mathrm{FP}}$ respectivamente, se evalúan los clasificadores según el **costo esperado por persona**.

<!--en:35b887c3-->
- **Comparación numérica ($\kappa_{\mathrm{FN}} = 100,\; \kappa_{\mathrm{FP}} = 1$):**
  - *«Siempre sano»* ($\mathrm{FN} = 1{,}000,\; \mathrm{FP} = 0$): cuesta $1.00$ por persona.
  - *Prueba de detección* ($\mathrm{FN} = 100,\; \mathrm{FP} = 4{,}950$): cuesta $0.1495$ por persona. Su **costo es $6.7\times$ menor** pese a que su exactitud es $4$ puntos porcentuales menor.

<!--en:8e1b91e4-->
::: {.slide title="Deducción del umbral de decisión óptimo de Bayes"}

<!--en:076d49bb-->
[De las probabilidades a las acciones óptimas]{.kicker}

<!--en:bbbca929-->
Dada una probabilidad calibrada $p = P(\text{sick} \mid \mathbf{x})$, el costo esperado de predecir *sano* es $p\,\kappa_{\mathrm{FN}}$ y el de predecir *enfermo* es $(1 - p)\,\kappa_{\mathrm{FP}}$.

<!--en:ea54bb2a-->
- **Costos iguales ($\kappa_{\mathrm{FN}} = \kappa_{\mathrm{FP}}$):** Se recupera el umbral habitual $\tau^* = 1/2$ ($\operatorname{argmax}$).

<!--en:49482fe1-->
- **Relación de costos de 100:1:** El umbral baja a $\tau^* = 1/101 \approx 0.01$, por lo que incluso un riesgo estimado del $2\%$ justifica clasificar el caso como positivo.

<!--en:43f709e7-->
::: {.slide title="Efectos del umbral de decisión sobre la precisión, la exhaustividad, la puntuación F1 y la curva ROC"}

<!--en:c13417d3-->
[Barrido de valores del umbral de decisión]{.kicker}

<!--en:e9f2b293-->
Al variar el umbral de decisión $\tau \in [0, 1]$, se establece un compromiso entre la exhaustividad, por un lado, y la precisión y las falsas alarmas, por otro.

<!--en:591bc0a4-->
- **Reducción de $\tau$ ($\tau \downarrow$):** La **exhaustividad aumenta o se mantiene** ($\mathrm{TP} \uparrow$) y la **precisión puede disminuir** al incorporarse falsos positivos ($\mathrm{FP} \uparrow$).

<!--en:73bcfe64-->
- **Puntuación F1:** La media armónica $\mathrm{F1} = \frac{2\,\mathrm{precision}\cdot\mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}$ es baja si la precisión o la exhaustividad es baja.

<!--en:1f622393-->
- **Curvas que abarcan todos los umbrales:** La curva **ROC** ($\mathrm{TPR}$ frente a $\mathrm{FPR}$, con un $\mathrm{AUC}$ invariante respecto a la prevalencia) y la curva de **precisión-exhaustividad** (mucho más informativa cuando la clase positiva representa el $1\%$ de los casos).

<!--en:2c5195d4-->
::: {.slide title="¿Qué significa que un clasificador esté calibrado?"}

<!--en:6537ad3b-->
[Estimaciones fiables de probabilidad]{.kicker}

<!--en:a4dd37e4-->
Para un clasificador de $q$ clases, definir la **confianza** y el **indicador de acierto** de cada predicción.

<!--en:a9c4539b-->
- **Calibración de la clase predicha:** Entre los ejemplos con una confianza predicha $\hat{p} \approx \alpha$, la proporción de aciertos debe aproximarse a ese valor. La condición exacta en la población es $P(c = 1 \mid \hat{p} = \alpha) = \alpha$.

<!--en:35cce9da-->
- **Calibración y exactitud miden aspectos distintos:** Un clasificador que siempre predice la distribución uniforme $(0.1, \ldots, 0.1)$ para $10$ clases equilibradas está perfectamente calibrado (exactitud del $10\%$ con una confianza de $0.10$), pero sus predicciones no aportan información.

<!--en:727e01a7-->
::: {.slide title="Intervalos de confianza predicha y error de calibración esperado (ECE)"}

<!--en:75da51a1-->
[Medición del desajuste de calibración]{.kicker}

<!--en:562bb15b-->
Dividir $[0, 1]$ en $B = 10$ intervalos de confianza predicha $I_b = [\frac{b-1}{B}, \frac{b}{B})$, con el extremo derecho incluido en el último intervalo. Comparar, en cada intervalo, la confianza media $\bar{p}_b$ con la exactitud empírica $a_b$.

<!--en:5d769cde-->
- **Intervalos vacíos en el extremo inferior:** Por el principio del palomar, $\max_j \hat{y}_j \ge 1/10$. Por tanto, el intervalo $[0, 0.1)$ siempre tiene $n_1 = 0$ predicciones.

<!--en:7c3b4d31-->
::: {.slide title="Cálculo de la fiabilidad por intervalo y del ECE"}

<!--en:75da51a1-2-->
[Medición del desajuste de calibración]{.kicker}

<!--en:ab55c32d-->
::: {.slide title="Evaluación de la calibración de la regresión softmax"}

<!--en:9383ef3c-->
[Tabla de fiabilidad por intervalo en Fashion-MNIST]{.kicker}

<!--en:59705f61-->
Se evalúa `reliability(conf, correct)` con las $10{,}000$ predicciones de validación de Fashion-MNIST:

<!--en:2eea5ac8-->
::: {.slide title="Lectura de la tabla de fiabilidad por intervalo"}

<!--en:9383ef3c-2-->
[Tabla de fiabilidad por intervalo en Fashion-MNIST]{.kicker}

<!--en:b33beed6-->
- **Interpretación de los recuentos por intervalo:** Los intervalos desde $[0.4, 0.5)$ hasta $[0.9, 1.0]$ reúnen cerca del $97\%$ de las predicciones. En cada uno, la exactitud empírica y la confianza media difieren a lo sumo en unos $6$ puntos porcentuales. El resultado global es $\mathrm{ECE} < 0.03$.

<!--en:13df292b-->
::: {.slide title="Visualización del diagrama de fiabilidad"}

<!--en:3ba326c5-->
[Exceso y defecto de confianza]{.kicker}

<!--en:3dfc2f94-->
- **Diagrama de fiabilidad:** Representa $a_b$ en función de $\bar{p}_b$ para todos los intervalos con $n_b \ge 100$.

<!--en:6b4db8e0-->
- **Diagonal de referencia ($a_b = \bar{p}_b$):** La diagonal punteada indica la posición esperada de los puntos de un clasificador perfectamente calibrado.

<!--en:2a0712af-->
- **Posición respecto a la diagonal:** Los puntos *por encima* de la diagonal indican que el modelo **subestima su probabilidad de acierto** ($a_b > \bar{p}_b$). Los puntos *por debajo* indican que **la sobreestima** ($a_b < \bar{p}_b$).

<!--en:817f3cb1-->
- **Redes poco profundas frente a redes profundas:** La curva del modelo lineal queda ligeramente por encima de la diagonal (confianza $\approx 81\%$ frente a una exactitud $\approx 83\%$). Las curvas de las redes profundas suelen quedar muy por debajo (se necesita $T > 1$).

<!--en:ed540d09-->
::: {.slide title="Recalibración tras el entrenamiento mediante escalado por temperatura"}

<!--en:e1319a8c-->
[Recalibración con un solo parámetro mediante un ajuste convexo en la temperatura inversa]{.kicker}

<!--en:7caab417-->
El **escalado por temperatura** (Guo et al., 2017) mantiene fijos los pesos entrenados y ajusta un único escalar $T > 0$ en una partición de validación reservada. El objetivo es minimizar en esa partición el logaritmo negativo de la verosimilitud (NLL) de $\mathrm{softmax}(\mathbf{o} / T)$.

<!--en:98a62738-->
- **Por qué se usan datos reservados y se conserva la exactitud:** Al ajustar $T$ con datos de validación, se tienen en cuenta los márgenes que el modelo obtiene al generalizar. Como $T > 0$ conserva el orden de los logits, **el 100 % de las predicciones de clase se mantienen** y la exactitud global sigue siendo la misma.

<!--en:8c3d38a9-->
::: {.slide title="Ajuste de la temperatura con datos reservados"}

<!--en:e1319a8c-2-->
[Recalibración con un solo parámetro mediante un ajuste convexo en la temperatura inversa]{.kicker}

<!--en:65f6cbbe-->
::: {.slide title="Repaso de conceptos: precisión de una prueba de detección, opción de abstenerse y ECE"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:fa8481cd-->
Resolver estos tres problemas de diagnóstico y toma de decisiones:

<!--en:d6457292-->
1. **Prueba de detección con menos falsas alarmas:** En el ejemplo de la enfermedad con una prevalencia del $1\%$ ($1{,}000$ personas enfermas y $99{,}000$ sanas), una prueba mejorada conserva la exhaustividad del $90\%$ ($\mathrm{TP} = 900$) y reduce la tasa de falsas alarmas entre las personas sanas del $5\%$ al $1\%$. ¿Cuáles son los nuevos valores de exactitud y precisión? ¿Supera la exactitud de la regla *«siempre sano»* ($99.0\%$)?

<!--en:6d0eab8e-->
2. **Abstención y derivación a un especialista (ejercicio 1):** Un diagnóstico correcto cuesta $0$, un diagnóstico erróneo cuesta $\lambda_s = 100$ y remitir un caso dudoso a un especialista cuesta $\lambda_r = 5$. ¿Qué valor debe superar la confianza $\hat{p}$ de la clase más probable para que el clasificador automático emita un diagnóstico en vez de abstenerse?

<!--en:917f4e5b-->
3. **Cambio de temperatura:** El modelo de Fashion-MNIST subestima ligeramente su probabilidad de acierto. Si se dividen todos sus logits por $T = 2$, ¿qué ocurre con la exactitud de validación y con el ECE?

<!--en:3ce78fc4-->
**Respuestas:** **(1)** Con $\mathrm{FP} = 0.01 \times 99{,}000 = 990$ y $\mathrm{TN} = 98{,}010$, la exactitud es de $(900 + 98{,}010)/100{,}000 = 98.91\%$ (aún por debajo del $99.0\%$) y la precisión sube del $15.4\%$ al $900 / (900 + 990) \approx 47.6\%$. **(2)** Al emitir un diagnóstico, el costo esperado del error es $(1 - \hat{p})\lambda_s$. Diagnosticar cuesta menos que abstenerse cuando $(1 - \hat{p})\lambda_s < \lambda_r$ $\iff$ $\hat{p} > 1 - \lambda_r/\lambda_s = 1 - 5/100 = 0.95$. **(3)** La exactitud se mantiene porque se conserva el orden de los logits. Con $T = 2$, los valores de confianza bajan aún más y se acercan a $0.10$, de modo que se acentúa la falta de confianza y aumenta el ECE.

<!--en:7ea8b25c-->
::: {.slide title="Resumen: métricas, decisiones y calibración"}

<!--en:27de615d-->
[Resumen de la sección]{.kicker}

<!--en:ff2d443b-->
| Diagnóstico o herramienta | Definición matemática | Qué problema resuelve |

<!--en:542b9593-->
| **Exhaustividad (sensibilidad / TPR)** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FN}) = P(\hat{y}=1 \mid y=1)$ | Fracción de casos realmente positivos que se detectan. Se mantiene si solo cambia la prevalencia |

<!--en:049239ba-->
| **Precisión (PPV)** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FP}) = P(y=1 \mid \hat{y}=1)$ | Fracción de predicciones positivas que son correctas. Varía con la prevalencia según el teorema de Bayes |

<!--en:50b503c3-->
| **Umbral de decisión de Bayes según los costos** | Predecir la clase positiva si y solo si $p > \frac{\kappa_{\mathrm{FP}}}{\kappa_{\mathrm{FP}} + \kappa_{\mathrm{FN}}}$ | Minimiza el costo esperado cuando los costos son asimétricos ($\kappa_{\mathrm{FN}}=100, \kappa_{\mathrm{FP}}=1$ $\implies$ $\tau^* = 1/101$) |

<!--en:4a4c17d5-->
| **Diagrama de fiabilidad y ECE** | $\mathrm{ECE} = \sum_{b=1}^B \frac{n_b}{n}\big|a_b - \bar{p}_b\big|$ | Comprueba si la confianza media de las predicciones $\bar{p}_b$ coincide con la exactitud empírica $a_b$ en cada intervalo |

<!--en:5abb9706-->
| **Escalado por temperatura** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o}/T),\; T^* = \operatorname{argmin}_T \mathrm{NLL}_{\mathrm{val}}(T)$ | Recalibración posterior al entrenamiento con datos reservados. El ajuste es unidimensional y convexo respecto a la temperatura inversa. La exactitud nunca cambia |
