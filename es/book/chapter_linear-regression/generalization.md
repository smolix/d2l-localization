<!--en:7ea9f141-->
# Generalización

<!--en:b5997d01-->
Imaginemos a dos estudiantes universitarias, Ellie e Irene, que se preparan para el examen final de estadística con exámenes de años anteriores. Ellie memoriza palabra por palabra cada pregunta junto con su respuesta numérica exacta. En esos exámenes de práctica obtiene un 100 %. Irene, en cambio, se esfuerza por entender los conceptos y las fórmulas. En las preguntas de práctica obtiene un 92 % porque a veces comete errores de cálculo. Sin embargo, cuando llega el examen final con problemas completamente nuevos, Irene obtiene un 90 % y Ellie apenas sabe cómo resolverlos.

<!--en:9313bc46-->
En los modelos de aprendizaje automático también hay una diferencia entre memorizar y generalizar. Obtener buenos resultados en el *conjunto de entrenamiento* (en inglés, training set) es solo un paso. Ese conjunto es finito y ya lo conocemos. El objetivo último es hacer predicciones exactas en ejemplos nuevos extraídos de la población de la que procede el conjunto. A esta capacidad la llamamos *generalización*. En el ejemplo anterior de regresión lineal con datos sintéticos, ajustamos 3 parámetros a 1000 ejemplos. Por eso, la memorización era imposible y la pérdida de entrenamiento seguía de cerca a la de validación. Sin embargo, cuando una clase de modelos tiene flexibilidad suficiente para ajustarse a cada punto por separado, reducir a cero el error de entrenamiento puede *empeorar* las predicciones en datos nuevos. En esta sección formalizamos la distinción entre el error de entrenamiento y el error de generalización. Ilustramos el *subajuste* (en inglés, underfitting) y el *sobreajuste* (en inglés, overfitting) mediante el ajuste de curvas polinómicas y examinamos la *descomposición de sesgo y varianza*. Por último, presentamos los *conjuntos de validación* y la *validación cruzada de $K$ pliegues* (en inglés, K-fold cross-validation) para fundamentar la selección de modelos.

<!--en:cd72bf41-->
## Error de entrenamiento y error de generalización

<!--en:2c48fcfa-->
En el aprendizaje supervisado suponemos que tanto los ejemplos de entrenamiento como los futuros ejemplos de prueba que encontraremos al desplegar el modelo se extraen de forma independiente de una misma distribución de probabilidad $P(\mathbf{x}, y)$. Este es el supuesto de que las observaciones son *independientes e idénticamente distribuidas* (i.i.d.).

<!--en:1c5db665-->
Sea $\mathcal{D} = \{(\mathbf{x}^{(1)}, y^{(1)}), \ldots, (\mathbf{x}^{(n)}, y^{(n)})\}$ un conjunto finito de entrenamiento formado por $n$ ejemplos i.i.d. extraídos de $P$. El *error de entrenamiento* (o *riesgo empírico*) de un predictor $f$ con función de pérdida $l$ es la media muestral de la pérdida en $\mathcal{D}$:

<!--en:4bb91793-->
En cambio, el *error de generalización* (también llamado *riesgo verdadero* o *riesgo poblacional*) es la pérdida esperada en un ejemplo nuevo $(\mathbf{x}, y)$ extraído de $P$:

<!--en:c430f55b-->
Buscamos una función $f$ que minimice el riesgo verdadero $R[f]$, pero nunca tenemos acceso directo a la distribución $P$. Solo observamos la muestra finita $\mathcal{D}$, por lo que el algoritmo de entrenamiento minimiza en su lugar $R_{\textrm{emp}}[f]$ (*minimización del riesgo empírico*).

<!--en:fc0cd05c-->
¿Por qué puede $R_{\textrm{emp}}[\hat{f}]$ subestimar tanto el valor de $R[\hat{f}]$? Supongamos que elegimos una función *fija* $f$ antes de observar $\mathcal{D}$. En ese caso, por la ley de los grandes números, $R_{\textrm{emp}}[f]$ convergería a $R[f]$. La media muestral sería insesgada y, si la pérdida tuviera varianza finita, sus fluctuaciones serían de orden $1/\sqrt{n}$. Sin embargo, el modelo entrenado $\hat{f}$ *no* se fija con independencia de $\mathcal{D}$. Lo elegimos entre todos los modelos de una clase $\mathcal{F}$ precisamente para minimizar el error en $\mathcal{D}$. Siempre que $\mathcal{F}$ tenga flexibilidad suficiente para ajustarse a fluctuaciones fortuitas del ruido en $\mathcal{D}$, el error de entrenamiento $R_{\textrm{emp}}[\hat{f}]$ subestima sistemáticamente el riesgo verdadero $R[\hat{f}]$ (ejercicio :exref:`ex_generalization-optimism`). Para medir $R[\hat{f}]$ sin ese sesgo optimista, debemos evaluar $\hat{f}$ en un *conjunto de prueba* (o *conjunto de validación*) independiente, $\mathcal{D}'$, que hayamos reservado sin utilizarlo para ajustar los parámetros del modelo.

<!--en:4a3f835e-->
## Subajuste y sobreajuste

<!--en:a1bcfabb-->
Al comparar el error de entrenamiento con el error de validación, podemos diagnosticar dos problemas opuestos:

<!--en:cd9d45aa-->
- **Subajuste (sesgo alto):** El modelo es demasiado rígido para captar la tendencia que subyace a los datos. Por eso, el error de entrenamiento y el de validación se mantienen *ambos* altos y próximos entre sí.

<!--en:634b0b44-->
- **Sobreajuste (varianza alta):** El modelo es tan flexible para el tamaño del conjunto de datos que se ajusta tanto a la señal como al ruido aleatorio de los ejemplos de entrenamiento. El error de entrenamiento se reduce a un valor ínfimo y el de validación sube a un valor mucho mayor. Así se abre una amplia *brecha de generalización* (en inglés, generalization gap), $R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$.

<!--en:086d9497-->
### Ajuste de curvas polinómicas

<!--en:b34799c2-->
Sin salir de la regresión lineal, podemos observar desde el subajuste hasta el sobreajuste catastrófico, pasando por un ajuste equilibrado. Supongamos que extraemos una entrada escalar $x$ de la distribución uniforme en $[-1, 1]$ y obtenemos la etiqueta verdadera al sumar ruido gaussiano al valor de una curva suave,

<!--en:91d838d4-->
con $\sigma = 0.1$. Si medimos el error en la población mediante la esperanza del error cuadrático $(\hat{y} - y)^2$, el error mínimo debido al ruido es $\sigma^2 = 0.01$. Incluso con la función verdadera $f^*(x)$, el error cuadrático esperado es de $0.01$ porque el ruido $\epsilon$ es impredecible.

<!--en:c2c23688-->
Para ajustar una curva mediante regresión lineal, transformamos la entrada escalar $x$ en un vector de *características polinómicas* (en inglés, polynomial features) cuyos componentes son monomios: $(1, x, x^2, \ldots, x^k)^\top \in \mathbb{R}^{k+1}$. Un polinomio de grado $k$

<!--en:c5d98834-->
es no lineal en $x$, pero **lineal en los pesos $\mathbf{w} = (w_0, \ldots, w_k)^\top$**. Por tanto, para ajustar un polinomio de cualquier grado $k$ a $n$ puntos de entrenamiento, basta con construir la matriz de diseño de Vandermonde $\mathbf{X} \in \mathbb{R}^{n \times (k+1)}$, con elementos $X_{ij} = (x^{(i)})^j$, y llamar a `lstsq` (como hicimos en la :numref:`subsec_linear-regression-analytic-solution`). Generemos $n = 20$ puntos de entrenamiento y $1{,}000$ puntos de prueba (suficientes para estimar con precisión el error de prueba). Comparemos luego tres grados: $k = 1$ (una recta), $k = 3$ (una cúbica) y $k = 19$ (un polinomio de grado 19 con $20$ parámetros para $20$ puntos):

<!--en:9b3ff767-->
En el código siguiente, `features(x, d)` construye la matriz de diseño $[1, x, \ldots, x^d]$ y `fit_degree` obtiene los pesos exactos del ajuste por mínimos cuadrados. La función `mse` calcula el error cuadrático medio (en inglés, mean squared error, MSE). Omitimos el factor $\frac{1}{2}$ para que el error mínimo debido al ruido sea $\sigma^2 = 0.01$:

<!--en:9695510b-->
Representemos los ajustes de grados $1$, $3$ y $19$ junto con los $20$ puntos de entrenamiento con ruido y la cúbica verdadera:

<!--en:1d9b90b0-->
En estos tres gráficos se aprecia cómo se manifiestan los dos problemas clásicos del aprendizaje supervisado:

<!--en:d83a0a22-->
- **Grado $k = 1$ (subajuste):** Una recta no puede curvarse para seguir la forma de S de la cúbica. Se aleja tanto de los puntos de entrenamiento como de los de prueba.

<!--en:9091c11c-->
- **Grado $k = 3$ (ajuste adecuado):** Una cúbica tiene exactamente la misma flexibilidad que $f^*$. La curva ajustada apenas se distingue de la verdadera.

<!--en:7c44acf5-->
- **Grado $k = 19$ (sobreajuste):** Con $k + 1 = 20$ parámetros y $n = 20$ puntos de entrenamiento distintos, el polinomio tiene suficientes grados de libertad para interpolar todos y cada uno de los puntos de entrenamiento (ejercicio :exref:`ex_generalization-exact-polynomial`). Sin embargo, entre los puntos la curva oscila tanto que el error de prueba aumenta varios órdenes de magnitud.

<!--en:7dafdefa-->
¿Qué ocurre con los propios pesos aprendidos $w_j$ cuando el polinomio se sobreajusta? Para cada uno de los tres grados, imprimamos el error de entrenamiento, el error de prueba y el mayor valor absoluto de los pesos, $\max_j |\hat{w}_j|$:

<!--en:b0f77b78-->
Aunque los valores exactos varían ligeramente de una muestra aleatoria a otra, las diferencias entre grados son muy marcadas. Con el grado $1$, los errores son grandes en ambos conjuntos (el MSE de prueba ronda $2$, aproximadamente $200\times$ el error mínimo debido al ruido, $\sigma^2 = 0.01$). Con el grado $3$, tanto el error de entrenamiento como el de prueba se acercan a ese mínimo, $\sigma^2 = 0.01$, y el mayor peso se acerca al coeficiente principal verdadero, $5.6$. Con el grado $19$, el error de entrenamiento cae muy por debajo de ese mínimo, prácticamente hasta cero, mientras que el de prueba aumenta muchos órdenes de magnitud. Los pesos explican este comportamiento. El polinomio de grado $19$ tiene enormes coeficientes positivos y negativos. En las $20$ entradas de entrenamiento, sus contribuciones se compensan casi por completo, pero en el resto del intervalo dan lugar a valores enormes.

<!--en:50796478-->
Al recorrer todos los grados del $1$ al $19$, podemos representar la transición completa en escala logarítmica:

<!--en:331518a3-->
A medida que aumenta $k$, el error de entrenamiento disminuye de forma monótona, ya que añadir $x^{k+1}$ solo amplía el subespacio de funciones disponibles para el ajuste por mínimos cuadrados. El error queda muy por debajo de $\sigma^2$ al llegar a $k = 19$. El error de prueba, en cambio, traza la clásica **curva en forma de U**. Al desaparecer el subajuste, cae con rapidez hasta alcanzar el mínimo en $k = 3$ (o en un grado cercano). Luego aumenta varios órdenes de magnitud a medida que las potencias adicionales de $x$ se ajustan al ruido aleatorio de los 20 puntos de entrenamiento. Como $x^{17}$ y $x^{19}$ toman valores casi idénticos en $[-1, 1]$, el polinomio de grado alto pasa por los 20 puntos con ruido al compensar enormes múltiplos positivos de una potencia con enormes múltiplos negativos de la otra. En la :numref:`sec_weight_decay` corregiremos esta inestabilidad directamente mediante el decaimiento de pesos (en inglés, weight decay).

<!--en:78261cde-->
### Sesgo y varianza

<!--en:ab554fd4-->
¿Por qué la curva del error de generalización tiene forma de U al variar la complejidad del modelo? Descompongamos el error cuadrático esperado de un modelo $\hat{f}_{\mathcal{D}}$ entrenado con un conjunto de datos aleatorio $\mathcal{D}$. Evaluemos ese error en un punto de prueba $x$ donde $y = f^*(x) + \epsilon$, con $\mathbb{E}[\epsilon] = 0$, $\mathrm{Var}(\epsilon) = \sigma^2$ y $\epsilon$ independiente de $\mathcal{D}$. Denotemos por $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$ el predictor medio sobre todos los posibles conjuntos de entrenamiento de tamaño $n$. Sumemos y restemos $f^*(x)$ y $\bar{f}(x)$ dentro de $\mathbb{E}_{\mathcal{D}, \epsilon}[(\hat{f}_{\mathcal{D}}(x) - y)^2]$. Como los términos cruzados se anulan, obtenemos la conocida *descomposición de sesgo y varianza*:

<!--en:35f2b920-->
El error de prueba esperado de cualquier modelo es la suma de tres términos no negativos:

<!--en:79ddc690-->
1. **Sesgo al cuadrado $(\bar{f}(x) - f^*(x))^2$:** Es el cuadrado de la diferencia entre la predicción *media* de los modelos ajustados y el valor verdadero $f^*(x)$, incluso si calculamos la media sobre infinitos conjuntos de entrenamiento. Los modelos rígidos tienen un sesgo alto, como ocurre al ajustar una recta ($k = 1$) a una curva cúbica.

<!--en:2280d8c0-->
2. **Varianza $\mathbb{E}_{\mathcal{D}}[(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x))^2]$:** Mide cuánto varía la predicción del modelo ajustado al pasar de una muestra aleatoria de entrenamiento $\mathcal{D}$ a otra. En los modelos demasiado flexibles ($k = 12$), las predicciones cambian mucho con cada nueva muestra de 20 puntos, por lo que la varianza es muy alta.

<!--en:0310920f-->
3. **Ruido irreducible $\sigma^2$:** Es la varianza de la etiqueta $y$ en torno a $f^*(x)$. Ningún predictor puede lograr un error cuadrático esperado inferior a esa varianza.

<!--en:37273f6a-->
En el experimento con polinomios podemos medir directamente los tres términos. Mantengamos fijas las $20$ entradas de entrenamiento y volvamos a muestrear solo el ruido de sus etiquetas. Como los pesos de mínimos cuadrados dependen linealmente de $\mathbf{y}$ y el ruido tiene media cero, el ajuste medio $\bar{f}$ coincide con el ajuste a las etiquetas sin ruido $f^*(x^{(i)})$. Así obtenemos el sesgo al cuadrado de forma exacta. Para estimar la varianza en cada punto de prueba, repetimos el ajuste con $200$ realizaciones independientes del ruido de entrenamiento:

<!--en:763db1e2-->
Estas curvas explican por qué el error de prueba tiene forma de U. El sesgo al cuadrado es alto en los grados $1$ y $2$, pero cae a cero en el grado $3$, el primero cuya familia de polinomios incluye la función cúbica verdadera. La varianza, en cambio, aumenta con cada grado. Parte de un valor cercano a $\sigma^2(k+1)/n$ (la varianza del ruido multiplicada por el número de parámetros por ejemplo, véase el ejercicio :exref:`ex_generalization-optimism`) y acaba por superar en varios órdenes de magnitud el error mínimo debido al ruido. En el subajuste predomina la contribución del *sesgo* al error y en el sobreajuste predomina la de la *varianza*. La :numref:`fig_capacity_vs_error` ilustra de forma idealizada este compromiso, habitual en la estadística clásica y en el aprendizaje automático. El error de entrenamiento disminuye de forma sostenida al aumentar la complejidad. El error de prueba esperado alcanza su mínimo en un nivel intermedio de complejidad y nunca baja de $\sigma^2$.

<!--en:4dd70eaf-->
![Errores de entrenamiento y de prueba en función de la complejidad del modelo. A la izquierda del nivel óptimo de complejidad, el modelo se subajusta y ambos errores son altos. A la derecha, el modelo se sobreajusta, el error de entrenamiento cae por debajo del nivel de ruido y la brecha de generalización se amplía.](../img/mdl-gen-capacity-error.svg)

<!--en:c3e400e7-->
### Complejidad del modelo

<!--en:affdfaae-->
Como muestra de forma esquemática la :numref:`fig_capacity_vs_error`, al aumentar la complejidad del modelo (su capacidad), disminuye el sesgo y aumenta la varianza. El modelo generaliza mejor cuando la suma del sesgo al cuadrado y la varianza alcanza su mínimo. En los modelos paramétricos clásicos, la complejidad depende del número de parámetros $p$ y de la magnitud de los pesos $\|\mathbf{w}\|$. En el aprendizaje profundo (:numref:`sec_generalization_deep`), veremos cómo la regularización, el diseño de la arquitectura y el tamaño del conjunto de datos modifican esta curva.

<!--en:26c55598-->
### Tamaño del conjunto de datos

<!--en:496a1fa8-->
Además de limitar la complejidad del modelo, la forma más directa de reducir la varianza es recopilar *más datos de entrenamiento*. Para un grado polinómico fijo $k$, ajustar el polinomio a $n = 1{,}000$ puntos en vez de a $n = 20$ atenúa el efecto del ruido aleatorio al promediar. Así podemos estimar con precisión incluso los coeficientes de los términos de grado alto. La varianza de estimación de las predicciones, promediada sobre las entradas de entrenamiento, disminuye como $(k + 1)\sigma^2 / n$. Veamos qué ocurre con los ajustes de grados $1$, $3$ y $19$ al generar nuevos conjuntos de entrenamiento de tamaños cada vez mayores, desde $n = 20$ hasta $n = 1{,}000$ ejemplos:

<!--en:1c35303b-->
El contraste es claro. El polinomio de grado 19, que se sobreajustaba con pocos datos, mejora mucho al aumentar el tamaño del conjunto de datos. Con $n = 100$, su error de prueba ya ha caído varios órdenes de magnitud y, con $n = 1{,}000$, el polinomio se ajusta a la curva cúbica verdadera. En cambio, la recta sigue subajustada y su error de prueba apenas cambia (se mantiene cerca de $2$). Recopilar más datos reduce la *varianza*, pero nunca elimina el *sesgo*. Un modelo solo puede ser «demasiado complejo» *en relación con la señal y los datos disponibles para restringirlo*. Este principio ayuda a explicar por qué el aprendizaje profundo cobró tanto impulso cuando los grandes conjuntos de datos digitales se volvieron habituales. En la :numref:`sec_generalization_deep` veremos cómo las redes profundas introducen variaciones importantes en la curva clásica.

<!--en:74c55b18-->
## Selección de modelos

<!--en:c9b2f4f2-->
### Conjuntos de validación

<!--en:1cc150eb-->
En el experimento con datos sintéticos conocíamos $f^*(x)$ y generamos a voluntad 1000 puntos de prueba. En un problema real, ¿cómo deberíamos elegir hiperparámetros como el grado $k$ del polinomio, la tasa de aprendizaje $\eta$ o la intensidad $\lambda$ del decaimiento de pesos?

<!--en:07709ba8-->
Nunca debemos elegir los hiperparámetros minimizando el error de entrenamiento, porque este siempre favorece al modelo más complejo ($k = 19$), propenso a memorizar los datos. Tampoco debemos ajustarlos consultando una y otra vez el *conjunto de prueba* final, pues el ruido de ese conjunto influiría en nuestras decisiones de diseño (:numref:`chap_classification_generalization`). Por eso dividimos los datos disponibles en tres conjuntos disjuntos:

<!--en:f7043caa-->
1. **Conjunto de entrenamiento:** Lo usamos para ajustar los parámetros del modelo $(\mathbf{w}, b)$ con cada configuración candidata de hiperparámetros.

<!--en:5236b1b2-->
2. **Conjunto de validación:** Lo usamos para comparar las configuraciones candidatas de hiperparámetros y elegir la mejor (*selección de modelos*).

<!--en:e184c8d0-->
3. **Conjunto de prueba:** Lo reservamos hasta el final. Solo entonces evaluamos el modelo elegido *una sola vez* con esos datos para dar una estimación insesgada de su error de generalización.

<!--en:aeef62b2-->
### Validación cruzada

<!--en:37bff4b9-->
Cuando el conjunto de datos es pequeño (por ejemplo, $n = 20$ o $n = 100$ registros clínicos), reservar el 20 % de los datos como conjunto de validación fijo deja muy pocos ejemplos para entrenar y también muy pocos para validar de forma fiable. Con la *validación cruzada de $K$ pliegues*, cada ejemplo sirve para ambos fines (:numref:`fig_kfold_cv`). Dividimos el conjunto de datos al azar en $K$ subconjuntos disjuntos de igual tamaño, llamados *pliegues* (en inglés, folds), $\mathcal{D}_1, \ldots, \mathcal{D}_K$ (por lo general, $K = 5$ o $K = 10$). En la ronda $i \in \{1, \ldots, K\}$, entrenamos el modelo desde cero con los $K - 1$ pliegues que forman $\mathcal{D} \setminus \mathcal{D}_i$ y calculamos la pérdida de validación en el pliegue reservado $\mathcal{D}_i$. La media de las $K$ pérdidas de validación es la puntuación de la validación cruzada de $K$ pliegues. Una vez elegido el mejor valor del hiperparámetro, volvemos a entrenar el modelo con los $n$ ejemplos. En el caso extremo $K = n$, llamado *validación cruzada dejando uno fuera* (en inglés, leave-one-out cross-validation), cada pliegue contiene un solo punto de datos. En el ajuste lineal por mínimos cuadrados, una identidad algebraica permite calcular los $n$ residuos de la validación cruzada dejando uno fuera a partir de un *único* ajuste, sin volver a entrenar el modelo $n$ veces (véase el ejercicio :exref:`ex_generalization-leave-one-out-shortcut`).

<!--en:c6002132-->
![En la validación cruzada de $K$ pliegues ($K = 5$ en la figura), el conjunto de datos se divide en $K$ pliegues. En cada ronda se reserva un pliegue para la validación (en naranja) y se entrena el modelo con los $K - 1$ pliegues restantes.](../img/mdl-mlp-kfold.svg)

<!--en:61f923f5-->
Los pliegues deben formarse a partir de una permutación *aleatoria*, porque los datos reales suelen llegar ordenados. Además, con solo cuatro puntos por pliegue, la estimación que se obtiene de una sola partición es ruidosa. Por eso, en el código siguiente, `kfold_splits` genera diez particiones aleatorias independientes de $K = 5$ pliegues cada una (validación cruzada *repetida*), y `cv_error` promedia el error de validación de un ajuste polinómico sobre todos los pliegues de las diez particiones:

<!--en:81726eba-->
Elijamos el grado del polinomio usando únicamente los $20$ ejemplos de entrenamiento. Para que la comparación sea justa, evaluemos todos los grados con los mismos pliegues. Comprobemos hasta qué punto el grado elegido coincide con el que minimiza el error en el conjunto de prueba, al que la validación cruzada nunca tiene acceso:

<!--en:74e4b441-->
Tracemos en un mismo gráfico la curva de validación cruzada de 5 pliegues y la del error de prueba para los 19 grados:

<!--en:77649078-->
Sin consultar el conjunto de prueba, la validación cruzada repetida de 5 pliegues localiza de forma fiable el mínimo de la curva del error de prueba. Suele elegir el grado $3$ y, en ocasiones, un grado cercano cuyo error de prueba apenas se distingue del mínimo. Cerca del mínimo, los valores de ambas curvas difieren poco en términos relativos. La curva de validación cruzada fluctúa algo más porque promedia el error sobre $20$ puntos en vez de $1{,}000$. En los grados altos, ambas curvas suben varios órdenes de magnitud. La curva de validación cruzada puede empezar a subir incluso antes que la del error de prueba. En cada ronda se entrena con solo $16$ puntos en vez de $20$, de modo que un polinomio de grado $15$ ya interpola los $16$ puntos de entrenamiento. Los puntos de validación cercanos a los extremos de $[-1, 1]$ pueden quedar fuera del intervalo cubierto por el ajuste. Allí, los valores de los polinomios de grado alto se disparan. Sin embargo, con una sola muestra de $20$ puntos, cualquiera de las dos curvas puede ser la primera en subir.

<!--en:6198c14f-->
¿Cómo deberíamos elegir $K$? En cada ronda se usa solo una fracción $(K - 1) / K$ del conjunto de datos para entrenar el modelo. Por eso el modelo ajustado da resultados ligeramente peores que uno entrenado con los $n$ ejemplos. La validación cruzada de $K$ pliegues tiene, por tanto, un ligero sesgo pesimista (en el ejercicio :exref:`ex_generalization-fold-cross-validation` se calcula su valor exacto). Al llegar a $K = n$ (validación cruzada *dejando uno fuera*), ese sesgo casi desaparece. Sin embargo, en general este método exige $n$ ajustes distintos por cada configuración candidata. En un algoritmo de aprendizaje inestable, como un árbol de decisión, quitar un solo ejemplo puede cambiar todo el modelo. En ese caso, los $n$ conjuntos de entrenamiento casi idénticos pueden dar una estimación más ruidosa que una partición con menos pliegues. Por eso se suele elegir $K = 5$ o $K = 10$ cuando cada ajuste es costoso :cite:`Kohavi.1995`. El método de mínimos cuadrados es de bajo costo y estable. Un único ajuste proporciona los $n$ residuos de la validación cruzada dejando uno fuera, y el ajuste varía suavemente con los datos.

<!--en:8ae8eea5-->
Midamos el sesgo y el ruido en el caso del polinomio cúbico. Generamos 500 conjuntos de entrenamiento de 20 puntos cada uno. En cada conjunto ajustamos el polinomio a los 20 puntos y registramos su error de prueba. Con esos mismos 20 puntos estimamos también ese error de tres maneras: mediante validación cruzada dejando uno fuera ($K = 20$, un punto por pliegue), mediante validación cruzada de 5 pliegues con una sola partición aleatoria y mediante validación cruzada de 5 pliegues repetida con diez particiones:

<!--en:cab2d4c8-->
En promedio, la estimación que se obtiene al dejar uno fuera difiere del error de prueba en apenas una décima parte de ese error o menos. Las dos estimaciones por validación cruzada de 5 pliegues son mayores. Esto refleja el sesgo pesimista de entrenar con 16 puntos en vez de 19. Entre las tres estimaciones, la que se obtiene al dejar uno fuera también presenta la menor desviación estándar en las 500 muestras. Por tanto, aquí no se cumple la idea habitual de que esta estimación es la más ruidosa. Usar diez particiones aleatorias distintas de 5 pliegues reduce la dispersión, aunque esta sigue siendo mayor que al dejar uno fuera. Gran parte de esa dispersión depende de cuáles sean los 20 puntos de la muestra. La forma de repartirlos influye menos. En el ajuste por mínimos cuadrados, la validación cruzada dejando uno fuera tiene un costo bajo y ofrece la estimación más exacta de las tres. Para las redes de los capítulos posteriores, un solo ajuste tarda minutos u horas, por lo que una partición con pocos pliegues sigue siendo la opción práctica.

<!--en:0e4d0f3f-->
Aquí pudimos elegir entre grados polinómicos discretos porque las características seguían la jerarquía natural $1, x, x^2, \ldots, x^k$. ¿Qué hacemos cuando un conjunto de datos tiene cientos de características sin un orden natural y no está claro en qué orden eliminar las columnas? En la :numref:`sec_weight_decay` sustituiremos la selección discreta de características por una penalización continua sobre la norma de los pesos.

<!--en:30ac03ff-->
## Resumen

<!--en:3be107a9-->
El aprendizaje supervisado minimiza el riesgo empírico $R_{\textrm{emp}}[f]$ en una muestra de entrenamiento finita con el objetivo de lograr un riesgo poblacional bajo, $R[f] = \mathbb{E}[l(f(\mathbf{x}), y)]$, en datos nuevos. Durante la optimización se elige $\hat{f}$ precisamente por su ajuste al conjunto de entrenamiento. Por eso, siempre que la clase de modelos sea lo bastante flexible para absorber el ruido de las etiquetas, $R_{\textrm{emp}}[\hat{f}]$ tiende a subestimar el riesgo poblacional. El error cuadrático de prueba esperado se descompone en el sesgo al cuadrado, la varianza de estimación y el ruido irreducible $\sigma^2$. Los modelos rígidos presentan subajuste y un sesgo alto. Con muestras pequeñas, los modelos demasiado flexibles presentan sobreajuste y una varianza alta. Al aumentar el tamaño de la muestra de entrenamiento, la varianza disminuye en proporción a $1/n$ sin que se reduzca el sesgo. El error de entrenamiento siempre favorece la memorización y las consultas repetidas contaminan el conjunto de prueba final. Por eso debemos elegir los hiperparámetros con una partición de validación reservada para ese fin o mediante validación cruzada de $K$ pliegues.

<!--en:2294243a-->
## Ejercicios

<!--en:f38db785-->
1. **Cuando no se cumple el supuesto i.i.d.** Dé tres ejemplos en los que la dependencia entre las observaciones de un conjunto de datos desaconseje tratarlas como independientes e idénticamente distribuidas. Para cada ejemplo, indique si una partición aleatoria en conjuntos de entrenamiento y validación sobreestima o subestima el error de generalización. Describa una partición que evite el problema.

<!--en:84574531-->
1. **Regresión polinómica exacta.** Demuestre que, si las $n$ entradas de entrenamiento $x^{(1)}, \ldots, x^{(n)}$ son distintas entre sí, existe un polinomio de grado a lo sumo $n-1$ que se ajusta exactamente a las $n$ etiquetas. Explique en qué paso se usa el supuesto de que las entradas son distintas. ¿Qué solución devuelve el método de mínimos cuadrados cuando dos entradas coinciden pero sus etiquetas difieren?
   :exlabel:`ex_generalization-exact-polynomial`

<!--en:81da4550-->
1. [code] **Una base mejor para el grado 19.** Las potencias $x^{17}$ y $x^{19}$ difieren en menos de 0.05 en todo el intervalo $[-1, 1]$, por lo que las columnas de `features(x, 19)` correspondientes a esas potencias son casi paralelas. Los polinomios de Chebyshev $T_0, \ldots, T_{19}$ generan el mismo espacio de funciones, pero sus valores se mantienen entre $-1$ y $1$ en ese intervalo.
    1. Antes de hacer los cálculos, considere el error de entrenamiento, el error de prueba y el mayor valor absoluto de los pesos. Si ajusta un polinomio de grado 19 a los 20 puntos de entrenamiento en la base de Chebyshev, ¿cuáles de esas cantidades cambiarán y en cuánto?
    1. Compruebe su predicción en varias ejecuciones. Sustituya `features(x, 19)` por `np.polynomial.chebyshev.chebvander(x, 19)` tanto para las entradas de entrenamiento como para las de prueba. Compare los números de condición de las dos matrices de diseño (`np.linalg.cond`), los errores de entrenamiento y de prueba y el mayor valor absoluto de los pesos en cada ajuste.
    1. Explique por qué ambos ajustes dan el mismo polinomio en aritmética exacta. Al calcular en float64, ¿qué resultados difieren entre las dos bases y por qué? ¿Resuelve el cambio de base el problema de sobreajuste del polinomio de grado 19 con 20 puntos? ¿Qué indica su respuesta sobre el uso de la magnitud de los pesos como medida de complejidad?
   :exlabel:`ex_generalization-chebyshev-basis`

<!--en:dd082c3f-->
1. **Optimismo del error de entrenamiento.** ● Considere un ajuste por mínimos cuadrados con una matriz de diseño fija $\mathbf{X}$ de $n \times p$ y de rango columna completo. Las etiquetas son $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$, y los términos de ruido son independientes, con media cero y varianza $\sigma^2$. Las predicciones del modelo ajustado son $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$, donde $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$.
    1. Demuestre que el error de entrenamiento esperado es $\mathbb{E}[\|\mathbf{y} - \hat{\mathbf{y}}\|^2]/n = \sigma^2 (n - p)/n$. Como pista, observe que $\mathbf{y} - \hat{\mathbf{y}} = (\mathbf{I} - \mathbf{H})\boldsymbol{\epsilon}$ y que la traza de $\mathbf{I} - \mathbf{H}$ es $n - p$.
    1. Genere nuevas etiquetas $\mathbf{y}' = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}'$ para las mismas entradas. Demuestre que el error esperado de $\hat{\mathbf{y}}$ respecto a esas etiquetas es $\sigma^2 (n + p)/n$ y que, por tanto, el error de entrenamiento lo subestima en $2\sigma^2 p/n$. Demuestre que $\sigma^2 p/n$ es la media de las varianzas de las predicciones en las $n$ entradas.
    1. Evalúe ambas expresiones para el ajuste cúbico de la :numref:`subsec_polynomial-curve-fitting` ($n = 20$, $p = 4$, $\sigma = 0.1$). Compare los resultados con los errores de entrenamiento y de prueba del polinomio de grado 3 en varias ejecuciones del experimento. Explique las diferencias. ¿Cuánto fluctúa el error de entrenamiento en torno a su esperanza de una ejecución a otra? ¿Por qué la fórmula del apartado (b), que se cumple en las entradas de entrenamiento, no se aplica de forma exacta a las entradas de prueba?
   :exlabel:`ex_generalization-optimism`

<!--en:ba8184ec-->
1. **Validación cruzada de $K$ pliegues.**
    1. Suponga que un modelo entrenado con $m$ ejemplos tiene un error de generalización esperado $R(m) = R_\infty + c/m$, con $c > 0$. En cada ronda se entrena el modelo con $(K-1)n/K$ ejemplos. Calcule el sesgo de la estimación obtenida mediante validación cruzada de $K$ pliegues respecto a $R(n)$, el error del modelo entrenado con los $n$ ejemplos. Exprese el sesgo como fracción de $R(n) - R_\infty$ y evalúe esa fracción para $K = 2$, $5$, $10$ y $n$.
    1. Tras elegir el valor de un hiperparámetro mediante validación cruzada, se vuelve a entrenar el modelo final con los $n$ ejemplos. Explique por qué este paso se complica si el valor óptimo del hiperparámetro depende del tamaño del conjunto de entrenamiento. Dé un ejemplo.
   :exlabel:`ex_generalization-fold-cross-validation`

<!--en:47c9e25c-->
1. **Atajo para la validación cruzada dejando uno fuera.** ● En general, la validación cruzada dejando uno fuera requiere $n$ ajustes del modelo. Considere el método de mínimos cuadrados con la matriz de diseño $\mathbf{X}$, cuyas filas son $\mathbf{x}^{(i)\top}$. Sea $\mathbf{A} = \mathbf{X}^\top\mathbf{X}$ y suponga que sigue siendo invertible al eliminar una fila cualquiera de $\mathbf{X}$ y recalcular el producto. Sea $\hat{y}^{(i)}$ la predicción en $\mathbf{x}^{(i)}$ del ajuste con los $n$ ejemplos. Sea $\hat{y}^{(-i)}$ la predicción en $\mathbf{x}^{(i)}$ del ajuste que omite el ejemplo $i$. Sea $h_i = \mathbf{x}^{(i)\top}\mathbf{A}^{-1}\mathbf{x}^{(i)}$. Use la identidad de Sherman-Morrison (véase la :numref:`sec_mdl-linear-maps`)

   $$(\mathbf{A} - \mathbf{u}\mathbf{u}^\top)^{-1} = \mathbf{A}^{-1} + \frac{\mathbf{A}^{-1}\mathbf{u}\mathbf{u}^\top\mathbf{A}^{-1}}{1 - \mathbf{u}^\top\mathbf{A}^{-1}\mathbf{u}}$$

   con $\mathbf{u} = \mathbf{x}^{(i)}$ para demostrar que

   $$y^{(i)} - \hat{y}^{(-i)} = \frac{y^{(i)} - \hat{y}^{(i)}}{1 - h_i}.$$

   Indique qué costo tiene entonces la validación cruzada dejando uno fuera para el método de mínimos cuadrados en comparación con un solo ajuste.
   :exlabel:`ex_generalization-leave-one-out-shortcut`

<!--en:28d26529-->
[Discusiones](https://d2l.discourse.group/t/96)

<!--en:23a46fe2-->
[Discusiones](https://d2l.discourse.group/t/97)

<!--en:95269eaa-->
[Discusiones](https://d2l.discourse.group/t/234)

<!--en:05accb8d-->
[Discusiones](https://d2l.discourse.group/t/17978)

<!--en:f767027c-->
Generalización, sesgo y varianza, y selección de modelos<br>
**riesgo empírico frente a riesgo poblacional · subajuste y sobreajuste · descomposición de sesgo y varianza · validación cruzada**

<!--en:a80eaca0-->
::: {.slide title="Memorización de muestras frente a aprendizaje de patrones de la población"}

<!--en:a3151f50-->
[El problema central del aprendizaje supervisado]{.kicker}

<!--en:c5ee794c-->
Al ajustar los 20 pesos de un polinomio a 20 puntos de una curva cúbica con ruido, la pérdida de entrenamiento cae a cero, pero el modelo comete errores enormes con entradas nuevas:

<!--en:56b52286-->
- **Grado 1 (izquierda, subajuste):** La recta es demasiado rígida para seguir los puntos o reproducir la curva verdadera.

<!--en:6e1b0671-->
- **Grado 3 (centro, ajuste equilibrado):** El modelo pertenece a la familia cúbica y sigue la curva verdadera, representada con una línea discontinua.

<!--en:e4f6d8c4-->
- **Grado 19 (derecha, sobreajuste):** Con $20$ parámetros, la curva pasa por los $20$ puntos con ruido y oscila con fuerza entre ellos.

<!--en:08a2e3c6-->
::: {.slide title="Riesgo empírico (error de entrenamiento) frente a riesgo poblacional"}

<!--en:0db3be39-->
[Fundamentos estadísticos]{.kicker}

<!--en:ecd5e67a-->
- **Riesgo empírico ($R_{\textrm{emp}}[f]$):** Es la pérdida media en los $n$ ejemplos de entrenamiento de $\mathcal{D}$ y se minimiza durante el entrenamiento.

<!--en:0a0d1324-->
- **Riesgo poblacional ($R[f]$):** Es la pérdida esperada en ejemplos nuevos extraídos de $P(\mathbf{x}, y)$. Mide el rendimiento que cabe esperar del modelo en producción según la función de pérdida elegida.

<!--en:0bef1c71-->
- **Brecha de generalización ($R[\hat{f}] - R_{\textrm{emp}}[\hat{f}]$):** Mide cuánto mayor es el error de $\hat{f}$ en datos nuevos que en $\mathcal{D}$.

<!--en:2873800f-->
::: {.slide title="Por qué el error de entrenamiento tiende a subestimar el riesgo"}

<!--en:8b8cb0a6-->
[El optimismo de la minimización del riesgo empírico]{.kicker}

<!--en:06a07257-->
- **Sesgo de selección en la optimización:** Como se elige $\hat{f}$ para minimizar la pérdida *en $\mathcal{D}$*, cada parámetro ajustado absorbe $\sigma^2/n$ del ruido de entrenamiento.

<!--en:b05015f8-->
- **Interpolación exacta con $p = n = 20$:** El MSE esperado en el conjunto de entrenamiento es cero ($\sigma^2(1 - 20/20) = 0$) incluso al ajustar el modelo a ruido puro.

<!--en:55125c69-->
::: {.slide title="Regresión polinómica mediante ajuste lineal con monomios"}

<!--en:fc98be7a-->
[Benchmark con capacidad controlada]{.kicker}

<!--en:96923815-->
- **Lineal en los pesos $\mathbf{w}$:** Al transformar $x \in [-1, 1]$ en $[1, x, x^2, \ldots, x^d]$, el ajuste de un polinomio de grado $d$ se convierte en un problema lineal de mínimos cuadrados $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ con $n = 20$ puntos generados a partir de $f^*(x) = 5 + 1.2x - 3.4x^2 + 5.6x^3$ ($\sigma = 0.1$).

<!--en:af1359d9-->
::: {.slide title="Errores y crecimiento extremo de los pesos en los grados 1, 3 y 19"}

<!--en:d089375c-->
[Diagnóstico cuantitativo]{.kicker}

<!--en:8606e48a-->
- **Por qué crecen tanto los pesos en el grado 19:** Las columnas de las potencias $x^{17}$ y $x^{19}$ son casi colineales en $[-1, 1]$. El ajuste por mínimos cuadrados pasa por los 20 puntos porque los términos con coeficientes enormes de signos alternos ($|\hat{w}_j| > 10^6$) se compensan.

<!--en:557b6dcf-->
::: {.slide title="Curva en U del error de prueba para los grados del 1 al 19"}

<!--en:9cdfe102-->
[Evolución del error de entrenamiento frente al de generalización]{.kicker}

<!--en:4ea7dcf9-->
Al variar el grado $d$ del polinomio de $1$ a $19$, el error de entrenamiento disminuye de forma monótona y el error de prueba sigue una curva en U:

<!--en:3fa20c0f-->
- **Error de entrenamiento monótono:** La familia de polinomios de grado a lo sumo $d+1$ incluye como subconjunto propio a la de grado a lo sumo $d$ (basta fijar $w_{d+1} = 0$). Por tanto, añadir monomios *nunca* aumenta el error de entrenamiento del ajuste por mínimos cuadrados.

<!--en:d07b767c-->
- **Mínimo del error de prueba ($d = 3$):** El MSE de prueba disminuye dos órdenes de magnitud al pasar de $d = 1$ a $d = 3$. Después aumenta sin cesar a medida que los parámetros adicionales se ajustan al ruido.

<!--en:c839f5b2-->
- **Regla de diagnóstico:** Un error de entrenamiento alto indica **subajuste**. Un error de entrenamiento bajo con una brecha de generalización amplia indica **sobreajuste**.

<!--en:4a8bec10-->
::: {.slide title="Descomposición de sesgo y varianza del error de prueba esperado"}

<!--en:e0f68c0c-->
[Descomposición teórica]{.kicker}

<!--en:d4eefabf-->
- **Sesgo al cuadrado:** Cuadrado de la diferencia sistemática entre la predicción media y el valor verdadero. En una familia demasiado rígida, esta diferencia persiste incluso con infinitos datos y su cuadrado domina el error ($d = 1, 2$).

<!--en:1ba9fa50-->
- **Varianza y ruido $\sigma^2$:** La varianza mide la sensibilidad de $\hat{f}_{\mathcal{D}}$ al ruido aleatorio de la muestra de entrenamiento. Predomina en los modelos flexibles ($d \gg 3$) y se suma al error mínimo debido al ruido, $\sigma^2$.

<!--en:0a3b1f63-->
::: {.slide title="Medición empírica del sesgo al cuadrado y de la varianza según el grado del polinomio"}

<!--en:e27703c7-->
[Medición de los términos de la descomposición]{.kicker}

<!--en:6990fe85-->
Se mantienen fijas las entradas de los 20 puntos de entrenamiento y se genera ruido nuevo $200$ veces. Para cada grado se calculan $\textrm{bias}^2$ a partir del ajuste medio sin ruido y $\textrm{variance}$ a partir de la dispersión de los 200 ajustes:

<!--en:33ffb342-->
- **El sesgo al cuadrado se anula en $d = 3$:** Es muy alto en $d = 1, 2$ porque las rectas y las parábolas no pueden reproducir una cúbica. Es cero para todo $d \geq 3$ porque el modelo de grado $d \geq 3$ puede representar exactamente $f^*(x)$.

<!--en:d9dd2c86-->
- **La varianza crece de forma monótona:** Para grados bajos, su valor es $\approx \sigma^2 (d + 1) / n$. Se dispara cuando la matriz de Vandermonde se vuelve casi singular cerca de $d = 19$.

<!--en:e9f91d15-->
- **Compromiso óptimo:** La suma $\textrm{bias}^2 + \textrm{variance} + \sigma^2$ alcanza su mínimo en $d = 3$.

<!--en:6d170059-->
::: {.slide title="Complejidad del modelo y curva clásica de capacidad"}

<!--en:7c95bcd5-->
[Compromiso entre sesgo y varianza]{.kicker}

<!--en:c22b41aa-->
En las familias clásicas de modelos paramétricos, al aumentar la capacidad disminuye la contribución del sesgo al error y aumenta la de la varianza:

<!--en:4c00590a-->
- **A la izquierda del óptimo (subajuste):** La capacidad del modelo es demasiado baja. El sesgo alto mantiene elevados tanto el riesgo de entrenamiento como el riesgo poblacional.

<!--en:7f907292-->
- **A la derecha del óptimo (sobreajuste):** La capacidad del modelo supera lo que permiten determinar los $n$ ejemplos. El error de entrenamiento cae por debajo del error mínimo debido al ruido, $\sigma^2$, mientras que la varianza eleva el error de prueba esperado.

<!--en:624a6044-->
- **Norma de los pesos como medida continua de la capacidad:** Incluso en grado 19, si la norma $\|\mathbf{w}\|_2$ del vector de coeficientes es pequeña, el polinomio no puede presentar grandes oscilaciones en el intervalo estudiado. Esta observación motiva el uso del decaimiento de pesos en la siguiente sección.

<!--en:4096a239-->
::: {.slide title="Tamaño del conjunto de datos: más datos reducen la varianza, pero nunca el sesgo"}

<!--en:9c5b6a25-->
[Complejidad muestral]{.kicker}

<!--en:12a23c24-->
- **La varianza disminuye como $O(p / n)$:** Al aumentar $n$ de $20$ a $1{,}000$, el MSE de prueba del polinomio de grado 19 cae hasta el error mínimo debido al ruido, $\sigma^2 = 0.01$. El de la recta de grado 1, que presenta subajuste, sigue cerca de $2$.

<!--en:eb53ea68-->
::: {.slide title="Selección fundamentada de modelos: división de los datos en tres conjuntos"}

<!--en:87009fb6-->
[Prevención de la fuga de datos del conjunto de prueba]{.kicker}

<!--en:debdfbc8-->
- **Nunca seleccionar el modelo por el error de entrenamiento:** Este error siempre favorece al modelo más complejo ($d = 19$), propenso a memorizar los datos.

<!--en:12ce1a69-->
- **Nunca ajustar los hiperparámetros con el conjunto de prueba:** Si se consulta repetidamente ese conjunto para elegir los hiperparámetros, estos terminan por ajustarse al ruido de los datos de prueba.

<!--en:0b6b670c-->
- **División de los datos en tres partes:** Ajustar $(\mathbf{w}, b)$ con la **partición de entrenamiento**, seleccionar los hiperparámetros $(d, \eta, \lambda)$ con la **partición de validación** y evaluar el modelo elegido **una sola vez** con la **partición de prueba**.

<!--en:ff85cd75-->
::: {.slide title="Validación cruzada de K pliegues con pocos datos"}

<!--en:2d8e0a6f-->
[Validación que aprovecha cada ejemplo]{.kicker}

<!--en:ac7601b1-->
Cuando hay pocos datos ($n = 20$), reservar una partición de validación reduce el número de ejemplos disponibles para el entrenamiento. La **validación cruzada de $K$ pliegues** divide los $n$ ejemplos en $K$ pliegues del mismo tamaño:

<!--en:30ab67d3-->
- **Cambiar de pliegue de validación en cada ronda:** En la ronda $k \in \{1, \ldots, K\}$, entrenar desde cero con $K - 1$ pliegues ($\frac{K-1}{K}n$ ejemplos) y validar con el pliegue reservado $k$. Al final, promediar las $K$ puntuaciones de validación.

<!--en:2512e619-->
- **Volver a ajustar el modelo elegido:** Tras seleccionar el mejor valor del hiperparámetro $d^*$, volver a entrenar el modelo final con los $n$ ejemplos.

<!--en:c6067596-->
- **Elección de $K$ ($5$ o $10$ frente a $K = n$):** Con un $K$ menor, se entrena con menos ejemplos por ronda (ligero sesgo pesimista). La validación cruzada dejando uno fuera ($K = n$) da una estimación casi insesgada, pero en general requiere $n$ ajustes (uno en el caso de mínimos cuadrados).

<!--en:f204b35d-->
::: {.slide title="Selección del grado mediante validación cruzada de 5 pliegues"}

<!--en:9cdd0844-->
[Validación cruzada en código]{.kicker}

<!--en:9844a1b9-->
Solo se usan los $n = 20$ ejemplos de entrenamiento ($K = 5$, de modo que en cada ronda se entrena con $16$ puntos y se valida con $4$). Así, la validación cruzada de 5 pliegues localiza el mínimo de la curva del error de prueba sin consultar el conjunto de prueba:

<!--en:8eebeba5-->
- **Exactitud de la selección de modelos:** La validación cruzada suele elegir el grado $3$ o un grado cercano cuyo MSE de prueba apenas difiere del mínimo en términos relativos.

<!--en:044aed6b-->
- **Por qué el error de validación cruzada puede subir antes con grados altos:** En cada ronda se entrena con $16$ puntos en vez de con $20$. Por eso, el polinomio de grado $15$ ya interpola todos los puntos de entrenamiento y sus predicciones se disparan en los puntos de validación cercanos a los extremos del intervalo.

<!--en:9c510e18-->
::: {.slide title="Repaso de conceptos: brechas de riesgo, tamaño de la muestra y costo de la validación cruzada"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:68409f50-->
Aplicar los principios de generalización y selección de modelos a estos tres problemas:

<!--en:4cf64398-->
1. **Significación estadística de una brecha:** Un modelo tiene una pérdida de entrenamiento de $0.020$ y una pérdida de validación de $0.030$ en $n' = 400$ ejemplos reservados para validación. La pérdida por ejemplo tiene una desviación estándar de $\sigma_l = 0.04$. ¿Podría esta brecha de $0.010$ deberse a una fluctuación aleatoria del conjunto de validación?

<!--en:4ae045cc-->
2. **Cuándo recopilar más datos:** El modelo A tiene un error de entrenamiento de $1.9$ y un error de validación de $2.0$. El modelo B tiene un error de entrenamiento de $10^{-14}$ y un error de validación de $10^4$. ¿En cuál de los dos modelos mejorará el rendimiento en validación si se recopilan $10\times$ más ejemplos de entrenamiento?

<!--en:a221614a-->
3. **Atajo para la validación cruzada dejando uno fuera:** Aplicar directamente este método a $19$ grados polinómicos con $n = 20$ puntos requiere $19 \times 20 = 380$ ajustes. Con la identidad $y^{(i)} - \hat{y}^{(-i)} = (y^{(i)} - \hat{y}^{(i)}) / (1 - H_{ii})$, donde $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top$, ¿cuántos ajustes se necesitan?

<!--en:557b98b6-->
**Respuestas:**

<!--en:c66f09e5-->
1. El error estándar es $\sigma_l / \sqrt{n'} = 0.04 / 20 = 0.002$. La brecha de $0.010$ equivale a $5$ errores estándar, por lo que es poco probable que se deba solo a una fluctuación del conjunto de validación.

<!--en:a866d94e-->
2. **El modelo B** presenta sobreajuste y tiene una varianza alta. Recopilar más datos reduce mucho esa varianza. El modelo A presenta subajuste y tiene un sesgo alto. Con más datos, el error de validación sigue cerca de $2.0$, por lo que se necesita una clase de modelos más flexible.

<!--en:cef60fdd-->
3. Bastaría con **$19$ ajustes** (uno por grado) si la identidad se pudiera aplicar a todos los grados. Para cada ajuste, los residuos y los elementos diagonales $H_{ii}$ permiten calcular los residuos exactos de la validación cruzada dejando uno fuera en $O(n)$ operaciones aritméticas, siempre que ningún elemento diagonal valga uno. Para el grado 19 con 20 puntos de abscisas distintas, todos esos elementos valen uno y el cociente queda indefinido.

<!--en:ba43a2dd-->
::: {.slide title="Resumen e ideas clave"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:e2056880-->
| Concepto o fenómeno | Expresión matemática | Dependencia de la escala o comportamiento | Medida práctica o solución |

<!--en:5bb08370-->
| **Riesgo empírico frente a riesgo verdadero** | $R_{\textrm{emp}}[f] = \frac{1}{n}\sum_i l_i$ frente a $R[f] = \mathbb{E}[l]$ | $\mathbb{E}[R_{\textrm{emp}}] = \sigma^2(1 - p/n) < \mathbb{E}[R]$ | Nunca evaluar ni seleccionar modelos por su error de entrenamiento |

<!--en:918aa186-->
| **Subajuste (sesgo alto)** | $\textrm{bias}^2(x) = (\bar{f}(x) - f^*(x))^2 \gg \sigma^2$ | Errores de entrenamiento y de validación altos ($d=1$) | Aumentar la capacidad del modelo o añadir características (recopilar más datos no ayuda) |

<!--en:ccb0de51-->
| **Sobreajuste (varianza alta)** | $\operatorname{Var}(\hat{f}_{\mathcal{D}}(x)) \approx \sigma^2 p / n \gg \sigma^2$ | Error de entrenamiento $\to 0$, mientras el error de validación se dispara ($d=19$) | Añadir datos de entrenamiento ($n \uparrow$), reducir $p$ o aplicar decaimiento de pesos (§{sec_weight_decay}) |

<!--en:d7bdba68-->
| **Identidad de sesgo y varianza** | $\mathbb{E}[(y - \hat{f}(x))^2] = \textrm{bias}^2 + \operatorname{Var} + \sigma^2$ | Curva en U del riesgo de prueba, con un mínimo en el grado intermedio $d^*$ | Equilibrar la capacidad de aproximación con el tamaño de la muestra $n$ |

<!--en:4ad79e5a-->
| **Validación y validación cruzada de $K$ pliegues** | Pérdida media en los $K$ pliegues $\mathcal{D}_k$ reservados por turno para validación | Entrenamiento con $\frac{K-1}{K}n$ puntos por ronda ($K=5$ o $10$) | Ajustar todos los hiperparámetros con el conjunto de validación o mediante validación cruzada y usar el conjunto de prueba una sola vez |
