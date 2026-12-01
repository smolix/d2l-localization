<!--en:8b5b7d76-->
# Predicción de precios de viviendas en Kaggle

<!--en:86972bcd-->
En benchmarks de imágenes como Fashion-MNIST, los datos ya vienen preparados: los píxeles forman cuadrículas uniformes, sus valores están en $[0, 1]$ y no falta ninguno. Los datos tabulares del mundo real rara vez están tan ordenados. En esta sección final del capítulo abordamos la competición de Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques). Los datos que recopiló :citet:`De-Cock.2011` proceden de ventas de inmuebles en Ames (Iowa) entre 2006 y 2010. Hay $1{,}460$ viviendas etiquetadas para entrenamiento y $1{,}459$ viviendas sin etiquetar para prueba. Cada vivienda se describe mediante $79$ atributos heterogéneos, tanto numéricos como categóricos. Sus escalas abarcan cinco órdenes de magnitud y faltan valores en $19$ columnas.

<!--en:143bd6dc-->
Al recorrer de extremo a extremo este pipeline para datos tabulares, combinamos herramientas que vimos del :numref:`chap_preliminaries` al :numref:`chap_perceptrons`. Preprocesamos los datos con `pandas` sin fuga de datos (en inglés, data leakage) y aplicamos una transformación logarítmica al valor objetivo. Mediante validación cruzada de $K$ pliegues (en inglés, folds), comparamos los modelos de regresión lineal que sirven de referencia con perceptrones multicapa (en inglés, multilayer perceptrons, MLP). Usamos los mismos pliegues para todos los modelos. En los MLP aplicamos la inicialización de He y la regularización por decaimiento de pesos (en inglés, weight decay).

<!--en:0b0e4c29-->
## El conjunto de datos y la métrica log-RMSE

<!--en:1ccd247b-->
Con `d2l.download` descargamos y almacenamos en caché los archivos CSV de entrenamiento y de prueba. Luego los cargamos en objetos DataFrame de `pandas` (:numref:`sec_pandas`):

<!--en:ea077454-->
La llamada a `read_house_prices()` carga las dos tablas en `raw_train` y `raw_test`. Sus formas confirman que la tabla de entrenamiento contiene $1{,}460$ viviendas y $81$ columnas (entre ellas `SalePrice`) y la de prueba, $1{,}459$ viviendas y $80$ columnas:

<!--en:7140d33c-->
Al examinar las primeras cuatro filas de `raw_train` en algunas de sus columnas iniciales y finales, vemos una combinación representativa de códigos enteros (`Id`, `MSSubClass`), categorías expresadas como cadenas (`MSZoning`, `SaleType`, `SaleCondition`), medidas continuas (`LotFrontage`) y el valor objetivo en dólares (`SalePrice`):

<!--en:2f10f892-->
De los $79$ atributos predictivos que quedan al eliminar el índice de fila `Id`, que no aporta información, $36$ se almacenan como números y $43$ como cadenas. A menudo, un valor faltante indica que la vivienda carece de cierta característica, como ocurre con `PoolQC = NaN` en las viviendas sin piscina.

<!--en:983b377c-->
Los precios de las viviendas van de $\$34{,}900$ a $\$755{,}000$. Por eso, un error de $\$50{,}000$ es catastrófico para una primera vivienda económica, pero modesto para una mansión. Kaggle evalúa, por tanto, la exactitud *relativa* de las predicciones mediante la raíz del error cuadrático medio (en inglés, root mean squared error, RMSE) de los *logaritmos* de los precios:

<!--en:7d17b4be-->
Cuando $\delta = |\log \hat{y} - \log y|$ es pequeño, se cumple $\hat{y}/y = e^{\pm \delta} \approx 1 \pm \delta$. Así, una log-RMSE de $0.135$ corresponde a un error porcentual típico de aproximadamente el $13.5\%$. Al entrenar los modelos para predecir $\log y$ con pérdida cuadrática, optimizamos directamente el cuadrado de la métrica de la competición.

<!--en:89c3dba3-->
## Preprocesamiento sin fuga de datos

<!--en:01737d51-->
Para convertir los objetos DataFrame originales en matrices de características de tipo float32, debemos seguir con cuidado cuatro pasos que implementamos más abajo en `preprocess(train, *others)`:

<!--en:9c8615c1-->
1. **Convertir los códigos numéricos de las categorías en cadenas:** La columna `MSSubClass` usa números ($20, 60, 90, \ldots$) para designar tipos de vivienda (de 1 planta, de 2 plantas o dúplex). Al convertirla al tipo `str`, evitamos que el modelo trate los códigos $90$ y $20$ como cantidades cuya proporción tenga significado.

<!--en:1412fb40-->
2. **Estandarizar las características numéricas solo con estadísticas del *conjunto de entrenamiento*:** Calculamos las medias $\mu$ y las desviaciones estándar $s$ exclusivamente en `train` y aplicamos $(x - \mu)/s$ tanto a la tabla de entrenamiento como a las de validación o prueba. Así, todas las características numéricas quedan en una escala unitaria para el descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) y el decaimiento de pesos. A la vez, evitamos la *fuga de datos* de las filas de validación o prueba.

<!--en:0ec41510-->
3. **Imputar los valores numéricos faltantes con $0$ (la media tras la estandarización):** Al sustituir los elementos `NaN` de las columnas estandarizadas por `0`, imputamos cada medida faltante por la media de su columna en el conjunto de entrenamiento, expresada en la escala original (ejercicio :exref:`ex_kaggle-house-mean-imputation`).

<!--en:a86c491c-->
4. **Aplicar la codificación one-hot a las características categóricas (`pd.get_dummies(..., dummy_na=True)`):** Convertimos cada columna categórica en un conjunto de indicadores binarios, incluido uno explícito para `NaN`. Con `reindex(..., fill_value=0)` alineamos las columnas de validación o prueba para que coincidan exactamente con las de entrenamiento:

<!--en:668e94f2-->
Al ejecutar `preprocess(raw_train, raw_test)` con las tablas completas de la competición, transformamos los $79$ atributos originales en dos matrices de diseño de tipo `float32`, `X_train` y `X_test`. Ambas tienen las columnas alineadas y contienen $345$ características por vivienda:

<!--en:27200e13-->
Por último, `KaggleHouse(d2l.DataModule)` combina `preprocess` con el centrado del valor objetivo en escala logarítmica. El módulo guarda en `self.offset` la media de los logaritmos de los precios de la partición de entrenamiento ($\approx 12.02$) y la resta de $\log(\textrm{SalePrice})$. Así, la red parte del nivel de referencia adecuado desde el paso 1 (ejercicio :exref:`ex_kaggle-house-scaling`):

<!--en:d2c4dcfb-->
## Selección de modelos mediante validación cruzada de $K$ pliegues

<!--en:ad827284-->
### Partición compartida en 5 pliegues y modelo lineal de referencia

<!--en:cf5af55f-->
Con solo $1{,}460$ viviendas etiquetadas, si reservamos una única partición de validación del $20\%$ ($292$ viviendas), el error estándar de la log-RMSE entre pliegues es de varias centésimas. La función auxiliar `k_fold_data(raw, k)` divide `raw` al azar en $K$ pliegues y crea un módulo de datos `KaggleHouse` para cada ronda. Así, los datos del pliegue de validación nunca intervienen en el cálculo de las estadísticas de las características de entrenamiento:

<!--en:0b94ae91-->
A partir de la lista de pliegues `folds`, ya preparada, y de la función `make_model`, que crea los modelos, `k_fold` entrena un modelo nuevo en cada ronda durante `max_epochs` épocas. Promedia la pérdida cuadrática de las últimas cinco épocas antes de tomar la raíz cuadrada para atenuar las fluctuaciones entre épocas. Por último, muestra la log-RMSE media de entrenamiento y la de validación para el conjunto de pliegues:

<!--en:09de5faa-->
Generamos una sola vez la partición compartida en 5 pliegues `folds`. Así evaluamos todos los modelos candidatos que siguen con exactamente las mismas cinco combinaciones de entrenamiento y validación:

<!--en:002090af-->
Definamos primero `make_linear` para crear el modelo lineal de referencia con `d2l.LinearRegression` ($100$ épocas, tamaño del lote de $64$ y tasa de aprendizaje $\eta = 0.02$):

<!--en:26abd8a1-->
Al ejecutar `k_fold(folds, make_linear)`, entrenamos el modelo lineal de referencia sin regularización en las cinco rondas y guardamos en `linear` los vectores de log-RMSE de entrenamiento y de validación:

<!--en:93525c5e-->
En la validación cruzada de 5 pliegues, el modelo lineal de referencia alcanza una log-RMSE de validación de $\sim 0.15$ (un error típico de $\sim 15\%$ en el precio), frente a una log-RMSE de entrenamiento de $\sim 0.11$.

<!--en:da553caa-->
### Un MLP con decaimiento de pesos

<!--en:7d395a05-->
Construyamos ahora `HouseMLP`, un MLP con una sola capa oculta de $64$ unidades ReLU ($\sim 22{,}000$ parámetros, lo que equivale a $\sim 19$ parámetros por vivienda de entrenamiento en cada ronda). Inicializamos los pesos con el método de He y aplicamos el decaimiento de pesos $\ell_2$ con coeficiente `wd` exclusivamente a las matrices de pesos (se excluyen los sesgos):

<!--en:7d0a3ca9-->
Hacemos un barrido de valores de `wd` con `wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]` en la partición compartida en 5 pliegues `folds`. Representamos las RMSE medias de entrenamiento y de validación junto con la RMSE de validación del modelo lineal de referencia:

<!--en:8fa8c6bb-->
Elegimos el valor del decaimiento de pesos `best` que da la menor RMSE media de validación en los 5 pliegues. También podemos examinar la diferencia pareada `mlp[best][1] - linear[1]` en cada pliegue. Al comparar ambos modelos en el mismo pliegue, se cancela el ruido del muestreo de los pliegues:

<!--en:2889386f-->
La curva de validación cruzada tiene la típica forma de U. Con un decaimiento de pesos débil (`wd = 0.001`), el modelo presenta sobreajuste (en inglés, overfitting). La RMSE es de $\sim 0.09$ en los pliegues de entrenamiento y de $\sim 0.15$ a $0.18$ en validación, peor que con la regresión lineal. Un decaimiento intermedio (`wd = 0.03` o `0.1`) da el mejor resultado, con una RMSE de validación entre $\sim 0.13$ y $0.14$, inferior a la del modelo lineal de referencia en la mayoría de los pliegues. Un decaimiento excesivo (`wd = 0.3`) produce subajuste (en inglés, underfitting).

<!--en:6de16f63-->
## Envío de predicciones

<!--en:9c921ce6-->
Una vez elegido el valor del decaimiento de pesos `best` mediante validación cruzada de 5 pliegues, volvemos a entrenar `HouseMLP` con las $1{,}460$ viviendas etiquetadas. También podemos usar un ensamble de los 5 modelos de los pliegues (véase el ejercicio :exref:`ex_kaggle-house-fold-ensemble`). A las predicciones centradas les sumamos `data.offset`, la media de los logaritmos de los precios de entrenamiento. Aplicamos la exponencial para obtener las predicciones en dólares y las guardamos en `submission.csv`:

<!--en:30ac03ff-->
## Resumen

<!--en:a3455337-->
La regresión con datos tabulares reales requiere un preprocesamiento riguroso y sin fuga de datos. Eliminamos los identificadores arbitrarios de fila y convertimos en cadenas los códigos numéricos que representan categorías. Estandarizamos las columnas numéricas con las medias y las desviaciones estándar de la partición de entrenamiento antes de sustituir los valores faltantes por ceros. Aplicamos la codificación one-hot a las características categóricas con un indicador explícito de ausencia de datos. Centramos los logaritmos de los valores objetivo restándoles su media de entrenamiento. Evaluamos todos los modelos candidatos con los mismos $K = 5$ pliegues de validación cruzada. En cada ronda volvemos a ajustar el preprocesador con los cuatro pliegues de entrenamiento. Así, al comparar dos modelos pliegue por pliegue, se cancela el ruido del muestreo de los pliegues. En Ames Housing, el ajuste del decaimiento de pesos $\ell_2$ reduce el sobreajuste de un MLP con ReLU y 22 000 parámetros. Su log-RMSE inicial, entre $\sim 0.15$ y $0.18$, baja por debajo de la del modelo lineal de referencia ($\sim 0.15$) hasta situarse entre $\sim 0.13$ y $0.14$. Sin embargo, los árboles de decisión potenciados por gradiente siguen siendo muy competitivos cuando las características tabulares son heterogéneas (ejercicio :exref:`ex_kaggle-house-trees`).

<!--en:2294243a-->
## Ejercicios

<!--en:7d839c80-->
1. [code] **Imputación por la media.** `preprocess` sustituye cada valor numérico faltante por la media de su columna en el conjunto de entrenamiento. La llamada a `pd.get_dummies` con `dummy_na=True` también añade, para cada característica categórica, una columna que indica si falta el valor.
    1. Identifique una característica numérica de este conjunto de datos para la que la ausencia de datos no sea aleatoria respecto al precio de venta.
    1. Explique qué sesgo introduciría la imputación por la media por sí sola en esa característica. ¿En qué dirección desplazaría las predicciones para las viviendas afectadas? Determine si un modelo lineal puede eliminar ese sesgo con las columnas indicadoras que ya crea `preprocess`.
    1. En una variante, use la imputación por la mediana en lugar de la imputación por la media. En otra, conserve la imputación por la media y añada, para cada característica imputada, una columna binaria que indique si faltaba el valor. Compare mediante validación cruzada los errores de las tres variantes.

    *Adaptado de Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), ejercicio 2.*
   :exlabel:`ex_kaggle-house-mean-imputation`

<!--en:0395dfd0-->
1. [code] **Cambio de escala de las características y del valor objetivo.** Elimine la estandarización de `preprocess`. Como `fillna(0)` solo imputa la media de la columna si esta se ha estandarizado, sustituya explícitamente los valores numéricos faltantes por las medias de las columnas correspondientes en el conjunto de entrenamiento.
    1. Repita la validación cruzada del modelo lineal con la tasa de aprendizaje de $0.02$ que se usó en esta sección y describa cómo evoluciona la pérdida de entrenamiento.
    1. Con los datos sin estandarizar, estime la mayor tasa de aprendizaje con la que el modelo lineal se entrena sin divergir. Basta con que la estimación difiera del máximo en un factor de diez como máximo. Compare el error de validación cruzada tras $100$ épocas con el del pipeline con estandarización y explique ambas observaciones.
    1. Restablezca la estandarización, pero entrene el modelo con los logaritmos de los precios sin restarles la media. Compare el error de validación cruzada tras $100$ épocas con el que obtuvo con los valores objetivo centrados y explique la diferencia.
    1. Con el pipeline de esta sección, registre al final de cada época la RMSE del modelo lineal y la media de sus residuos, ambas en el pliegue de validación. En las épocas en que la RMSE da un salto, ¿qué magnitud se desplaza? Cada vivienda tiene exactamente 44 características one-hot iguales a 1 (45 entradas iguales a 1 si se cuenta el sesgo). Explique por qué un paso de SGD cambia la predicción media más de lo que cambia cualquier peso individual. Compruebe si al reducir la tasa de aprendizaje a la mitad desaparecen los saltos.
   :exlabel:`ex_kaggle-house-scaling`

<!--en:1aea780b-->
1. [code] **Árboles de decisión potenciados por gradiente.** Con datos tabulares como estos, los ensambles de árboles de decisión suelen predecir mejor que las redes neuronales :cite:`Grinsztajn.Oyallon.Varoquaux.2022,Shwartz-Ziv.Armon.2022`. Elija un modelo de árboles de decisión potenciados por gradiente, por ejemplo, `GradientBoostingRegressor` de scikit-learn. También puede usar XGBoost o LightGBM si tiene instalada alguna de estas bibliotecas. En cada ronda de `folds`, ajuste el modelo a los logaritmos centrados de los precios de las filas de entrenamiento y calcule la RMSE en el pliegue de validación. Compare la RMSE media con la de cada modelo de esta sección. ¿Qué propiedades de los datos favorecen a los árboles?
   :exlabel:`ex_kaggle-house-trees`

<!--en:592d3903-->
1. [code] **Fuga de información del valor objetivo.** Si una característica se registra solo después del suceso que se quiere predecir o como consecuencia de él, las puntuaciones de validación parecen mejores sin que el modelo prediga mejor una vez desplegado.
    1. Identifique al menos una característica de los datos originales que probablemente solo se registre después de la venta. Explique por qué la validación cruzada no detecta el problema.
    1. Compruebe el mecanismo empíricamente. Añada una característica sintética igual al logaritmo del precio de venta más un término de ruido gaussiano de pequeña magnitud. Repita la validación cruzada e indique cuánto cambia la RMSE de validación.

    *Adaptado de Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), ejercicio 7.*

<!--en:c82b598b-->
1. [code] **Ensamble de modelos de los pliegues frente al reentrenamiento.** En la :numref:`subsec_kaggle_submission` reentrenamos el MLP seleccionado con todas las viviendas. Otra opción es usar los cinco modelos de la validación cruzada. Cada modelo predice el logaritmo del precio de las viviendas de prueba con el preprocesamiento de su propia ronda. Luego se promedian las cinco predicciones de cada vivienda.
    1. Implemente este ensamble y envíe tanto sus predicciones como las del modelo reentrenado. Compare las dos puntuaciones de la tabla de clasificación entre sí y con la RMSE de validación cruzada.
    1. Cada modelo del ensamble se entrenó con cuatro quintas partes de las viviendas. Aun así, ¿por qué podría el ensamble predecir mejor que el modelo reentrenado con todas ellas?
    1. Explique por qué el error de entrenamiento del modelo reentrenado no sustituye a la estimación obtenida mediante validación cruzada.
   :exlabel:`ex_kaggle-house-fold-ensemble`

<!--en:625aa578-->
1. [code] **Codificación por el valor objetivo.** ● La *codificación por el valor objetivo* sustituye cada categoría de una columna categórica por la media del logaritmo del precio de venta entre las filas de entrenamiento de esa categoría. Así, la característica ocupa una sola columna, mientras que `preprocess` crea una columna por categoría.
    1. Para cada columna categórica con más de diez categorías, use la codificación por el valor objetivo en lugar de la codificación one-hot. En cada ronda, calcule la media de cada categoría con las filas de entrenamiento. Si una categoría no aparece en esas filas, asígnele la media del logaritmo del precio de venta en todo el conjunto de entrenamiento de esa ronda. Estandarice las columnas codificadas del mismo modo que las características numéricas. Compare el error de validación cruzada con el de la codificación one-hot.
    1. La codificación anterior calcula el valor de cada fila de entrenamiento a partir de una media que incluye la etiqueta de esa misma fila. Aplique ahora la codificación fuera del pliegue a las filas de entrenamiento. En cada ronda, divida esas filas en cinco partes y codifique cada parte con las medias por categoría calculadas a partir de las otras cuatro. Compare el error de validación cruzada con el de la codificación dentro de la muestra. Explique cómo influye el número de filas de una categoría en la diferencia entre ambas codificaciones.

<!--en:8f418750-->
1. **Media geométrica.** ● Un ensamble de $K$ modelos produce las predicciones $z_1, \ldots, z_K$ del logaritmo del precio de una vivienda. Si se promedian esas predicciones y se aplica la exponencial al resultado, se obtiene la media geométrica de los precios predichos.
    1. Compare $\exp\bigl(\frac{1}{K}\sum_{k=1}^K z_k\bigr)$ con la media en la escala de precios $\frac{1}{K}\sum_{k=1}^K e^{z_k}$. Indique cuál de las dos nunca supera a la otra, demuestre la desigualdad y precise cuándo coinciden.
    1. Sea $\log y$ el logaritmo del precio real de la vivienda. Demuestre que la media en la escala logarítmica satisface

       $$\Bigl(\log y - \frac{1}{K}\sum_{k=1}^K z_k\Bigr)^2 \leq \frac{1}{K}\sum_{k=1}^K \left(\log y - z_k\right)^2.$$

       Determine si el logaritmo de la media en la escala de precios satisface la misma cota para todas las predicciones $z_1, \ldots, z_K$.

<!--en:5c2a5e24-->
[Discusiones](https://d2l.discourse.group/t/106)

<!--en:cdb2dfd6-->
[Discusiones](https://d2l.discourse.group/t/107)

<!--en:4deadd74-->
[Discusiones](https://d2l.discourse.group/t/237)

<!--en:80443f51-->
[Discusiones](https://d2l.discourse.group/t/17988)

<!--en:4de4134e-->
Predicción de precios de viviendas en Kaggle con aprendizaje automático de extremo a extremo sobre datos tabulares<br>**Métrica log-RMSE · preprocesamiento sin fuga de datos · validación cruzada con 5 pliegues compartidos · MLP con decaimiento de pesos · envío de predicciones**

<!--en:9f443437-->
::: {.slide title="De las cuadrículas regulares de píxeles a los datos tabulares desordenados"}

<!--en:f17369c6-->
[El desafío final del capítulo]{.kicker}

<!--en:47da4bd0-->
- **Datos escasos y heterogéneos:** Solo $1{,}460$ viviendas etiquetadas de Ames ($+1{,}459$ viviendas de prueba). De las $79$ columnas, $35$ son numéricas y sus escalas abarcan de $10^0$ a $10^5$. Las otras $44$ son categóricas tras convertir `MSSubClass` en cadenas. Hay valores `NaN` en $19$ columnas.

<!--en:d987567b-->
- **Métrica de evaluación relativa:** Los precios de venta van de $\$34.9\textrm{k}$ a $\$755\textrm{k}$ (un factor de $22\times$ entre los extremos). Las predicciones se evalúan con la **log-RMSE**.

<!--en:95acc75a-->
- **Riesgo de sobreajuste ($\sim 19$ parámetros por vivienda):** Con $345$ características tras la codificación one-hot, son esenciales el preprocesamiento sin fuga de datos, la validación cruzada de 5 pliegues y el decaimiento de pesos $\ell_2$.

<!--en:8d47fe5d-->
::: {.slide title="Inspección de la tabla original de Ames Housing"}

<!--en:7bfee4f9-->
[Estructura de los datos originales]{.kicker}

<!--en:607cfb81-->
Al cargar los archivos CSV con `read_house_prices()`, se obtiene una tabla de entrenamiento de $1{,}460 \times 81$ (`Id`, $79$ características y `SalePrice`) y una tabla de prueba de $1{,}459 \times 80$:

<!--en:69a6a794-->
- **Medidas numéricas y categorías codificadas como números:** `LotFrontage` mide una longitud en pies (con $259$ filas con valor `NaN`). En cambio, `MSSubClass` usa enteros ($20, 60, 90, \ldots$) para indicar el tipo de vivienda (de 1 planta, de 2 plantas o dúplex), por lo que se debe convertir a `str`.

<!--en:bafe2bf8-->
- **Ausencia de datos informativa:** En muchos atributos categóricos, como `PoolQC` o `Alley`, el valor `NaN` indica que la vivienda carece de piscina o de acceso por callejón, respectivamente. En esos casos el registro es correcto.

<!--en:c2c492a8-->
- **Riesgo del identificador de fila:** La columna `Id` ($1, 2, \ldots, 1460$) carece de valor predictivo. Se debe eliminar antes del entrenamiento para impedir que el modelo memorice los índices de las filas.

<!--en:3d1d6b06-->
::: {.slide title="Por qué Kaggle evalúa con la log-RMSE en lugar de la RMSE en dólares"}

<!--en:802cbaba-->
[Métrica de la competición]{.kicker}

<!--en:db193024-->
- **Interpretación como error porcentual:** Dado que $\log(\hat{y}/y) \approx (\hat{y} - y)/y$, una log-RMSE de $0.135$ corresponde a un margen típico de aproximadamente un 14 % por encima o por debajo del precio real en todos los intervalos de precios ($e^{\pm 0.135} \approx \pm 14\%$).

<!--en:b0cc2d46-->
- **Correspondencia entre la pérdida y la métrica:** Al predecir $z_i = \log y_i$ con el error cuadrático medio como pérdida, se minimiza exactamente el cuadrado de la métrica de la competición.

<!--en:e396d7cc-->
::: {.slide title="Pasos 1 y 2: estandarización e imputación por la media"}

<!--en:e60639a6-->
[Preprocesamiento sin fuga de datos]{.kicker}

<!--en:66f52119-->
- **Cambio de escala a varianza unitaria:** Cada característica numérica se estandariza para que tenga media cero y varianza unitaria. Así, los pesos $w_j$ de todas las características quedan en igualdad de condiciones ante la penalización $\frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$.

<!--en:6ad23529-->
- **Imputar con cero equivale a imputar por la media:** Tras estandarizar con $\hat{\mu}_j, \hat{s}_j$, sustituir los valores faltantes por cero (`fillna(0)`) equivale a imputar la media exacta de cada característica en el conjunto de entrenamiento, sin fuga de datos.

<!--en:ab0607e1-->
::: {.slide title="Pasos 3 y 4: codificación one-hot con una columna indicadora de ausencia de datos"}

<!--en:e60639a6-2-->
[Preprocesamiento sin fuga de datos]{.kicker}

<!--en:a52d5912-->
- **Conservación de la información que aportan los valores `NaN`:** `pd.get_dummies(df, dummy_na=True)` crea una columna indicadora binaria por cada categoría observada y una columna explícita `_nan` (p. ej., `PoolQC_nan = 1` para las viviendas sin piscina).

<!--en:728baa2e-->
- **Alineación del vocabulario (`reindex`):** Se descartan las categorías del conjunto de prueba que no aparecen en `train`. Para cada categoría de `train` ausente en `test`, se rellena la columna con $0$ (`reindex(columns=train_cols, fill_value=0)`).

<!--en:7361cd56-->
::: {.slide title="Pipeline completo de preprocesamiento sin fuga de datos"}

<!--en:99e67f6c-->
[Código de preprocesamiento]{.kicker}

<!--en:0a7f1905-->
Los cuatro pasos se ajustan solo con `train` y se aplican del mismo modo a las tablas de `*others` (`val` o `test`). Así, los $79$ atributos originales se convierten en $345$ características de tipo `float32`:

<!--en:f09674d1-->
::: {.slide title="Centrado del valor objetivo en KaggleHouse"}

<!--en:ce8b981a-->
[Normalización del valor objetivo]{.kicker}

<!--en:6aed2a05-->
- **¿Por qué centrar $\log y \approx 12.02$?** Al inicializar la red, las salidas están cerca de $0$. Si los valores objetivo rondan $12.02$, el MSE inicial es de $12^2 = 144$ y la red pierde las primeras épocas ajustando el sesgo de salida.

<!--en:e4b119f9-->
- **Valores objetivo de media cero ($y_i - \bar{y}_{\textrm{train}}$):** Al restar `self.offset`, la RMSE en el paso 0 es de $\approx 0.40$. Para obtener la predicción en dólares, se vuelve a sumar `self.offset` antes de aplicar la exponencial, como en `np.exp(pred + data.offset)`.

<!--en:980c3863-->
::: {.slide title="Validación cruzada con 5 pliegues compartidos sin fuga de datos"}

<!--en:984980b5-->
[Protocolo de selección de modelos]{.kicker}

<!--en:7b09ca11-->
Con solo $1{,}460$ viviendas etiquetadas, si se usa una única partición de validación del $20\%$ ($292$ viviendas), el error estándar de la log-RMSE entre pliegues es de varias centésimas y supera la diferencia entre los modelos candidatos.

<!--en:525a5238-->
- **Partición en 5 pliegues (`k_fold_data`):** La función baraja las filas de `raw_train` una sola vez y las divide en $K = 5$ pliegues de $292$ viviendas cada uno.

<!--en:afc241b9-->
- **Preprocesamiento por pliegue:** En cada ronda se crea una instancia de `KaggleHouse(train_4_folds, val_1_fold)`. Se recalculan $\hat{\mu}, \hat{s}$, las columnas indicadoras y `offset` solo con las $1{,}168$ viviendas de entrenamiento.

<!--en:91644d16-->
- **Pliegues compartidos para la comparación pareada:** Al evaluar todos los modelos candidatos en *exactamente los mismos 5 pliegues*, el ruido del muestreo de los pliegues se cancela al calcular las diferencias entre pares de modelos.

<!--en:d2db4767-->
::: {.slide title="Evaluación de la regresión lineal como modelo de referencia"}

<!--en:74421b4b-->
[Modelo de referencia]{.kicker}

<!--en:53f34ce9-->
Antes de ajustar un MLP, se evalúa `d2l.LinearRegression` en los $5$ pliegues ($100$ épocas, tamaño del lote de $64$ y tasa de aprendizaje $\eta = 0.02$). Se promedia la pérdida de las últimas $5$ épocas para atenuar las fluctuaciones del SGD de una época a otra:

<!--en:58669af3-->
- **Rendimiento del modelo de referencia:** La log-RMSE es de $\sim 0.11$ en entrenamiento y **de $\sim 0.15$ en validación** (error típico del $\sim 15\%$ en el precio). La log-RMSE de validación varía de $\sim 0.12$ a $\sim 0.19$ entre pliegues debido a unas pocas mansiones con precios atípicos en uno de ellos.

<!--en:f385900e-->
::: {.slide title="Construcción de HouseMLP con 64 unidades ReLU y decaimiento de pesos"}

<!--en:8cdff7d2-->
[Arquitectura del MLP regularizado]{.kicker}

<!--en:aebf22db-->
`HouseMLP` ($345 \to 64 \to 1$, $\sim 22{,}200$ parámetros) usa la inicialización de He y aplica el decaimiento de pesos solo a las matrices de pesos:

<!--en:8a9eaca4-->
::: {.slide title="Validación cruzada del decaimiento de pesos y su curva en U"}

<!--en:cb824272-->
[Barrido de hiperparámetros]{.kicker}

<!--en:a3775e69-->
- El barrido de valores de `wd` en $\{0.001, \ldots, 0.3\}$ sobre los $5$ pliegues compartidos da la típica curva en U:

<!--en:27e0649d-->
- **Regularización insuficiente (`wd = 0.001`):** El modelo se sobreajusta a las $1{,}168$ viviendas de entrenamiento (RMSE de entrenamiento de $\sim 0.09$). La RMSE de validación sube a $\sim 0.15$-$0.18$ y no mejora respecto a la regresión lineal.

<!--en:eeeacf0d-->
- **Valores con mejor resultado (`wd = 0.03` o `0.1`):** La regularización limita las normas de los pesos. La RMSE de validación baja a **$\sim 0.13$-$0.15$**, por debajo de la del modelo lineal de referencia.

<!--en:1316d320-->
- **Regularización excesiva (`wd = 0.3`):** Los pesos se reducen demasiado y el subajuste se observa tanto en la partición de entrenamiento como en la de validación ($\sim 0.17$).

<!--en:576b81ad-->
::: {.slide title="Validación cruzada del decaimiento de pesos (cont.)"}

<!--en:58e1e3ed-->
[Resultados del barrido en pantalla]{.kicker}

<!--en:c349da10-->
Para cada valor del decaimiento de pesos se muestran las RMSE medias de entrenamiento y de validación en los $5$ pliegues, junto con el intervalo de valores de la RMSE de validación por pliegue:

<!--en:f391de69-->
::: {.slide title="Comparación pareada con el modelo lineal de referencia en cada pliegue"}

<!--en:db51a481-->
[Verificación estadística]{.kicker}

<!--en:b9aa2924-->
Como ambos modelos se evaluaron en los mismos $5$ pliegues, se puede examinar la diferencia pareada $\textrm{RMSE}_{\textrm{MLP}} - \textrm{RMSE}_{\textrm{linear}}$ en cada pliegue:

<!--en:97193fd9-->
- **Reducción de varianza mediante el emparejamiento:** La RMSE de validación varía en $\pm 0.04$ entre particiones según el pliegue que contenga las ventas atípicas de viviendas de lujo. Aun así, la diferencia pareada favorece al MLP regularizado en casi todos los pliegues, con una reducción media de $\sim 0.006$-$0.014$ en la RMSE de validación.

<!--en:10a37373-->
- **Rendimiento con datos tabulares:** El MLP regularizado de 64 unidades reduce la log-RMSE en $\sim 0.01$ en promedio respecto a la regresión lineal. Sin embargo, con datos tabulares heterogéneos, los árboles de decisión potenciados por gradiente (XGBoost o LightGBM) siguen siendo muy competitivos (véanse los ejercicios).

<!--en:9cdc40e4-->
::: {.slide title="Reentrenamiento con las 1460 viviendas y escritura de submission.csv"}

<!--en:b4b68a78-->
[Pipeline de envío final]{.kicker}

<!--en:224293f9-->
Una vez que la validación cruzada de 5 pliegues selecciona el mejor valor del decaimiento de pesos, `best`, se ajusta un nuevo preprocesador `KaggleHouse(raw_train, raw_test)` y se reentrena `HouseMLP` con **las $1{,}460$ viviendas etiquetadas** durante $100$ épocas:

<!--en:0b4e2d0f-->
- **Centrado inverso y exponenciación:** Al volver a sumar `data.offset` a las predicciones de los logaritmos centrados de los precios y aplicar `np.exp(...)`, se obtienen los precios en dólares para `submission.csv`.

<!--en:6fd28289-->
::: {.slide title="Repaso de conceptos: fuga de datos, log-RMSE y sesgo de selección"}

<!--en:ffcb46a8-->
[Repaso]{.kicker}

<!--en:2859bf3b-->
Comprobar lo aprendido sobre el modelado de datos tabulares de extremo a extremo:

<!--en:2f8f67a5-->
1. **Carácter relativo de la log-RMSE:** La vivienda A se vende por $\$100{,}000$ y el modelo predice $\$125{,}000$. La vivienda B se vende por $\$400{,}000$ y el modelo predice $\$500{,}000$. Comparar los errores cuadráticos de ambas viviendas en la escala de dólares y en la escala logarítmica.

<!--en:7d9a3d92-->
2. **Fuga de datos difícil de detectar:** Se ejecuta `preprocess(raw_train)` una sola vez sobre las $1{,}460$ filas *antes* de dividirlas en $5$ pliegues de validación cruzada. ¿Qué dos tipos de información del pliegue de validación se filtran al entrenamiento?

<!--en:6aa8cfd3-->
3. **Maldición del ganador en la selección de modelos:** Si se elige la menor RMSE de validación entre $M$ configuraciones de hiperparámetros evaluadas en los 5 pliegues, ¿es ese mínimo una estimación insesgada de la RMSE en el conjunto de prueba?

<!--en:557b98b6-->
**Respuestas:**

<!--en:775ee339-->
1. **Igual error logarítmico:** Los errores cuadráticos en la escala de dólares difieren por un factor de $16\times$ ($\$25\textrm{k}^2$ frente a $\$100\textrm{k}^2$). En ambos casos, el cociente es $\hat{y}/y = 1.25$, por lo que el error cuadrático en la escala logarítmica es exactamente el mismo, $(\log 1.25)^2 \approx 0.223^2 \approx 0.050$.

<!--en:d9ab4df1-->
2. **Información que se filtra:** Las filas de validación intervienen tanto en el cálculo de las medias y desviaciones estándar de las características ($\hat{\mu}_j, \hat{s}_j$, usadas para el cambio de escala y la imputación por la media) como en la elección del vocabulario de categorías. Así, ambos tipos de información llegan a los datos de entrenamiento de cada ronda.

<!--en:c8a33cbd-->
3. **Sesgo de selección a la baja:** No, porque $\mathbb{E}[\min_{m=1\dots M} \hat{R}_m] \le \min_m \mathbb{E}[\hat{R}_m]$. Con $M = 6$ configuraciones candidatas en $5$ pliegues, el sesgo optimista es muy pequeño. Si se prueban cientos de configuraciones de hiperparámetros, se necesita una partición independiente reservada para la prueba.

<!--en:998426d4-->
::: {.slide title="Resumen del pipeline de extremo a extremo para datos tabulares en Kaggle"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:1d474969-->
| Etapa del pipeline | Decisión de implementación | Fundamento matemático o estadístico | Problema que se evita |

<!--en:a5818245-->
| **Métrica y valor objetivo** | Predecir $z_i = \log y_i - \bar{z}_{\textrm{train}}$ con el MSE como pérdida | $\sqrt{\textrm{MSE}(\log y, \log \hat{y})} = \textrm{log-RMSE}$ ($\approx \%$ de error) | El MSE en la escala de dólares da demasiado peso a las mansiones. Usar $\log y \approx 12$ sin centrar retrasa el aprendizaje en la época 1 |

<!--en:3f645e4b-->
| **Tipos de datos** | Eliminar `Id` y convertir `MSSubClass` a `str` | Los identificadores de fila son arbitrarios y los códigos numéricos representan categorías nominales | Se evita que el modelo memorice el orden de las filas o interprete el código de los dúplex como una cantidad ($90 = 4.5 \times 20$) |

<!--en:392784c1-->
| **Cambio de escala de las características numéricas** | $x_{ij} \leftarrow (x_{ij} - \hat{\mu}_{\textrm{train}}) / \hat{s}_{\textrm{train}}$ y después `fillna(0)` | Iguala las escalas de las características para el SGD y la penalización $\ell_2$. En la nueva escala, $0 =$ media de entrenamiento | Calcular $\hat{\mu}, \hat{s}$ sobre toda la tabla introduce en el entrenamiento información sobre las distribuciones de validación y de prueba |

<!--en:a15be92c-->
| **Características categóricas** | `get_dummies(dummy_na=True)` + `reindex` | Un indicador binario por categoría y una columna `_nan` por característica categórica ($345$ columnas en total en la matriz de diseño) | Se evita perder la información que aporta un valor faltante (p. ej., `PoolQC = NaN` indica que la vivienda carece de piscina) |

<!--en:30d66bd0-->
| **Selección de modelos** | Validación cruzada con 5 pliegues compartidos (`k_fold`) | Media de los resultados de $5$ particiones de validación (de $292$ viviendas cada una) y diferencias pareadas entre modelos | Con una sola partición de $292$ viviendas, el error varía varias centésimas según la partición elegida. El MLP sin regularización se sobreajusta ($0.16$) |

<!--en:390074be-->
| **Envío de predicciones** | Reentrenar con `wd = best` en las $1{,}460$ viviendas | $\hat{y} = \exp(\hat{z} + \bar{z}_{\textrm{train}})$ devuelve la predicción a la escala en dólares | El error de entrenamiento del modelo reentrenado no ofrece una estimación válida de su capacidad de generalización |
