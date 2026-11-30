<!--en:b65ff061-->
# Preprocesamiento de datos

<!--en:ac629468-->
Hasta ahora trabajamos con datos sintéticos que ya venían en tensores con la forma y el tipo de datos que pedíamos. Sin embargo, para aplicar el aprendizaje profundo a problemas reales, debemos extraer datos desordenados de archivos en formatos muy diversos y preprocesarlos para obtener tensores numéricos limpios. Convertir una tabla de registros sin procesar en tensores que un modelo pueda usar exige más criterio estadístico de lo que sugiere la modesta palabra *preprocesamiento*.

<!--en:ce41a30d-->
Consideremos el ejemplo que usaremos a lo largo de esta sección. Se trata de una pequeña tabla con diez ventas de viviendas. Para cada venta se registran el número de habitaciones (`NumRooms`), el material del techo (`RoofType`), la superficie en pies cuadrados (`Area`) y el precio de venta en dólares (`Price`). Pese a su tamaño, la tabla ilustra los tres obstáculos que impiden usar datos tabulares sin procesar como entrada directa de una red neuronal:

<!--en:aff6de83-->
1. **Valores faltantes:** En tres de las diez viviendas falta el número de habitaciones y en cuatro falta el tipo de techo. Estos son los valores faltantes (en inglés, missing values) de la tabla.

<!--en:c8d5ad2d-->
2. **Campos de texto categóricos:** El tipo de techo se registra con una palabra (`Slate` o `Tile`), mientras que las redes neuronales solo operan con números.

<!--en:aee723ce-->
3. **Escalas no comparables:** La superficie expresada en pies cuadrados tiene un valor numérico unas $500$ veces mayor que el número de habitaciones.

<!--en:466b0b25-->
Cada obstáculo exige una decisión estadística. Si descartáramos las filas incompletas, perderíamos la mayor parte de la tabla. Si codificáramos los tipos de techo como `0, 1, 2`, introduciríamos un orden que esas categorías no tienen. Si dejáramos la superficie en pies cuadrados sin cambiar de escala, dominaría las distancias y los gradientes. La biblioteca [pandas](https://pandas.pydata.org/) es la herramienta estándar de Python para trabajar con datos tabulares :cite:`McKinney.2010`. A continuación seguimos el pipeline de preprocesamiento de la :numref:`fig_pandas_pipeline` para convertir un archivo CSV sin procesar en tensores de características y de valores objetivo de tipo `float32`.

<!--en:d1256220-->
![De un archivo a tensores. `read_csv` carga el archivo de texto en un DataFrame con valores faltantes y columnas de texto. Tras la imputación, la codificación y el cambio de escala, cada elemento es un número. Con `to_numpy`, los datos pasan al framework para formar los tensores `X` e `y`.](../img/pandas-pipeline.svg)

<!--en:0bec74d9-->
Primero importamos `pandas` con su alias habitual `pd`, el módulo `os` de Python para manejar rutas de archivos y el framework de aprendizaje profundo. Necesitaremos el framework en el último paso, cuando convirtamos la tabla limpia en tensores.

<!--en:40c8182f-->
Como en la sección anterior, importamos el módulo de arrays de MXNet con el alias `mnp` para que `np` siga designando la biblioteca NumPy estándar.

<!--en:6377cb64-->
## Carga e inspección de datos

<!--en:8de79155-->
### Archivos CSV

<!--en:85dceda1-->
Los archivos de *valores separados por comas* (en inglés, comma-separated values, CSV) almacenan datos tabulares en texto plano. La primera línea contiene los encabezados de las columnas y cada línea posterior contiene un registro con los campos separados por comas. Escribimos el conjunto de datos de las diez viviendas en `../data/house_tiny.csv`. Los campos vacíos, como el que precede a la primera coma en `,Tile,2100,290000` o los que quedan entre dos comas consecutivas, indican valores que no se registraron:

<!--en:ac8cad5e-->
Al llamar a `pd.read_csv`, obtenemos un *DataFrame* de pandas a partir del archivo. Es una tabla bidimensional en la que cada columna tiene un nombre y un tipo de datos. En el margen izquierdo aparece el índice de las filas (de $0$ a $9$):

<!--en:1a5030b3-->
`pandas` sustituyó automáticamente cada campo vacío y ciertos tokens estándar, como `NA`, por `NaN` (*no es un número*, en inglés, not a number). Este es el valor centinela que indica un *valor faltante*.

<!--en:e795d840-->
### Tipos de datos y resúmenes estadísticos

<!--en:10599656-->
Antes de modificar un conjunto de datos recién cargado, compruebe con `data.info()` cuántas filas y columnas tiene, cuántos valores hay registrados en cada columna y qué tipo de datos se ha inferido para cada una:

<!--en:a16d9825-->
En las $10$ filas, `Area` y `Price` tienen todos sus valores (`int64`). La columna `NumRooms` tiene $7$ valores observados (`float64`) y `RoofType` tiene $6$ (`str` u `object` en versiones anteriores de pandas). Aunque `NumRooms` cuenta habitaciones enteras, pandas convirtió la columna a `float64`. Según la norma IEEE 754, `NaN` es un patrón de bits de punto flotante, por lo que los arrays estándar de enteros no pueden representar valores faltantes.

<!--en:d878a275-->
Para cada columna numérica, `data.describe()` muestra cuántos valores se observaron, su media, la desviación estándar muestral (`std`), el mínimo, los cuartiles y el máximo:

<!--en:4962ecbc-->
Los valores de `NumRooms` van de $2$ a $5$ (media de $3.29$), mientras que los de `Area` van de $850$ a $2{,}600$ pies cuadrados (media de $1{,}654$) y los de `Price`, de $\$127{,}500$ a $\$375{,}000$.

<!--en:d133bad8-->
### Separación de las entradas y la variable objetivo

<!--en:23501e3d-->
En el aprendizaje supervisado, usamos las columnas de *entrada* (en inglés, input) para predecir los valores de la *variable objetivo* (en inglés, target). Estos valores también se llaman *etiquetas* (en inglés, labels). En este ejemplo, `Price` es la variable objetivo y cada una de las demás columnas (`NumRooms`, `RoofType` y `Area`) contiene una *característica* (en inglés, feature). Separar la variable objetivo desde el principio evita que, al transformar las características, modifiquemos esa variable o incorporemos información sobre ella a las entradas. Para seleccionar por posición con índices que comienzan en $0$, usamos `.iloc`. Así, `data.iloc[:, :3]` selecciona las tres primeras columnas y `data.iloc[:, 3]` selecciona la cuarta:

<!--en:f2898d23-->
La selección por posición es concisa, pero depende del orden de las columnas. Si en un pipeline de producción se insertara o reordenara una columna del archivo CSV y cambiara la posición de la variable objetivo, `data.iloc[:, 3]` seleccionaría otra columna sin avisar. La selección por nombre (`targets = data['Price']` e `inputs = data.drop(columns='Price')`) evita este riesgo (ejercicio 1).

<!--en:6f99219b-->
## Limpieza y codificación

<!--en:5e41f017-->
### Valores faltantes

<!--en:bfbfb570-->
Es frecuente que falten valores cuando los sensores dejan de transmitir, quienes responden a una encuesta omiten preguntas o los registros históricos no recogen algún dato. Al encadenar `.isna()` con `.sum()`, contamos los valores faltantes de cada columna (`True` cuenta como $1$):

<!--en:46ff9ca1-->
Hay tres estrategias habituales, cada una con sus propias ventajas y desventajas estadísticas (:numref:`fig_pandas_missing`):

<!--en:1512aa37-->
* La **eliminación** descarta toda fila (o columna) que contenga un valor faltante. Es fácil de implementar, pero se pierden datos. Cuando los valores no faltan de forma completamente aleatoria, la eliminación sesga la muestra restante. Esto ocurre, por ejemplo, si el número de habitaciones se omite con mayor frecuencia en los apartamentos de un solo ambiente.

<!--en:b41df4a5-->
* La **imputación** reemplaza cada `NaN` por una estimación, como la media o la mediana de la columna. Así se conservan todas las filas, a costa de usar aproximaciones que reducen la dispersión aparente de los valores de la columna.

<!--en:34d313dd-->
* Los **indicadores de ausencia de datos** combinan la imputación con una columna binaria ($0/1$) que indica, para cada valor, *si* faltaba antes de la imputación. Así, el modelo puede aprovechar la información que aporta la ausencia de datos, por ejemplo, si el número de habitaciones se omite sobre todo en las propiedades de lujo. El costo es una característica adicional por cada columna en la que se imputan valores.

<!--en:31a6c28a-->
![Tres formas de tratar un número de habitaciones faltante en las primeras cuatro filas de `NumRooms`. La eliminación descarta la fila. La imputación sustituye el valor faltante por la media de los siete recuentos observados, $23/7 \approx 3.29$. Con un indicador de ausencia de datos, se imputa la misma media y se añade una columna que indica dónde faltaba el valor.](../img/pandas-missing.svg)

<!--en:39da6f9d-->
En la tabla de diez viviendas, al eliminar las filas incompletas (`inputs.dropna()`), quedan muy pocos datos:

<!--en:da798ae3-->
Si eliminamos las filas incompletas, perdemos $6$ de las $10$ viviendas (el $60\%$ del conjunto de datos). Por eso imputamos los valores faltantes. Con `inputs.fillna(inputs.mean(numeric_only=True))` sustituimos cada `NaN` numérico por la media de los valores observados en su columna (la mediana es preferible cuando los valores atípicos distorsionan la media). Dejamos la columna de texto `RoofType` para el paso siguiente, en el que codificaremos las categorías:

<!--en:70c74629-->
Las filas $1$, $4$ y $8$ contienen ahora $23/7 \approx 3.285714$, la media de los siete recuentos de habitaciones observados. Ninguna vivienda tiene $3.29$ habitaciones. La media imputada sirve como sustituto estadístico neutro del valor faltante.

<!--en:787d4116-->
### Características categóricas

<!--en:8bb77bde-->
Si contamos la ausencia de datos como un estado distinto, `RoofType` tiene tres categorías sin orden: `Slate`, `Tile` o `NaN`. Asignar a cada categoría un código entero, por ejemplo $\textrm{Slate} = 0$, $\textrm{Tile} = 1$ y $\textrm{missing} = 2$, obligaría a cualquier combinación lineal de las características a situar `Tile` a medio camino entre `Slate` y un techo cuyo material se desconoce. Así impondríamos una métrica y un orden artificiales.

<!--en:8b5673cf-->
La *codificación one-hot* (*codificación con variables indicadoras*, en inglés, dummy variable encoding) evita este problema al sustituir una columna de $k$ categorías por $k$ columnas indicadoras binarias ($0/1$). En cada fila, el elemento de la categoría activa vale $1.0$ y los otros $k - 1$ elementos valen $0.0$. En `pandas`, `pd.get_dummies` codifica todas las columnas de texto o de tipo categórico y conserva intactas las numéricas. Con `dummy_na=True` se añade un indicador explícito de ausencia de datos, `RoofType_nan`, y con `dtype=float` se almacenan los valores $0.0/1.0$ en punto flotante en lugar de valores booleanos:

<!--en:cc29cb56-->
En cada fila, `RoofType_Slate`, `RoofType_Tile` y `RoofType_nan` suman $1.0$. Por eso, si el modelo incluye un término de sesgo como intercepto, una de las columnas es redundante. De igual modo, para una columna con dos estados y sin valores faltantes basta un solo indicador $0/1$. La codificación one-hot es adecuada cuando hay pocas categorías. En cambio, cuando una columna contiene decenas de miles de categorías (como códigos postales, identificadores de usuario o palabras de un vocabulario), cada categoría se representa con un *embedding* compacto que el modelo puede aprender (:numref:`sec_rnn`).

<!--en:17fe6280-->
## Cambio de escala y conversión

<!--en:06d1b556-->
### Estandarización

<!--en:93ec79f7-->
Aunque todas las columnas de `inputs` son ahora numéricas, `NumRooms` y `Area` tienen escalas de medida incompatibles. En las unidades originales, una diferencia de $2$ habitaciones tiene un valor numérico menor que una de $3$ pies cuadrados. Sin un cambio de escala, la superficie en pies cuadrados dominaría tanto las distancias euclidianas como las penalizaciones de los pesos. Como veremos en la :numref:`sec_linear_scratch` y en el :numref:`chap_optimization`, las diferencias de escala de varios órdenes de magnitud alargan los valles del paisaje de la función de pérdida y los hacen tan estrechos que el descenso de gradiente avanza más despacio.

<!--en:bae88d00-->
La *estandarización* (*normalización mediante puntuaciones z*) lleva las características continuas a una escala común al transformar cada elemento $x$ según la expresión

<!--en:91bd0bce-->
donde $\mu$ es la media muestral de la columna y $\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$ es su desviación estándar muestral (el denominador $n - 1$ de la corrección de Bessel se deduce en la :numref:`sec_prob`). Cada columna estandarizada tiene media $0$ y desviación estándar $1$. Así, cada observación expresa a cuántas desviaciones estándar se encuentra de la media, sin unidades, tanto si registramos la superficie en pies cuadrados como si lo hicimos en metros cuadrados. Como los indicadores one-hot ya toman valores en $\{0, 1\}$, solo estandarizamos las columnas `['NumRooms', 'Area']`:

<!--en:6aa7ee4b-->
En la fila $6$ ($5$ habitaciones y $2{,}600$ pies cuadrados), los valores estandarizados son $(1.89, 1.70)$. En ambas características, la vivienda se sitúa aproximadamente entre $1.7$ y $1.9$ desviaciones estándar por encima de la media. En cambio, los tres recuentos de habitaciones que imputamos con la media, en las filas $1$, $4$ y $8$, tienen ahora un valor de $0.0$. La :numref:`fig_pandas_imputation_spread` muestra un efecto de la imputación. Los tres recuentos imputados coinciden con la media $\mu$, por lo que aportan cero al numerador de $\sigma$, mientras que $n$ aumenta de $7$ a $10$. Por eso, la desviación estándar del número de habitaciones baja de $1.11$ a $0.91$ y aumenta la magnitud de las puntuaciones $z$ de los valores observados (la puntuación pasa de $1.54$ a $1.89$ en la fila $6$).

<!--en:4b779329-->
![Número de habitaciones antes y después de la imputación con la media. Los tres valores imputados (en naranja) coinciden con la media $\mu$ de los siete valores observados. Por eso, la columna presenta menos dispersión que los datos originales y su desviación estándar baja de $1.11$ a $0.91$.](../img/pandas-imputation-spread.svg)

<!--en:d1b9fb70-->
Cuando dividimos un conjunto de datos en un *conjunto de entrenamiento* (en inglés, training set) y un *conjunto de prueba* (en inglés, test set), hay una regla metodológica fundamental. **Debemos determinar todos los estadísticos del preprocesamiento, incluidas las medias o medianas de imputación, los vocabularios de categorías y los parámetros de estandarización $(\mu, \sigma)$, exclusivamente a partir del conjunto de entrenamiento** y aplicarlos sin cambios al conjunto de prueba (:numref:`fig_pandas_leakage`). Si calculamos los estadísticos con ambos conjuntos, se filtra al entrenamiento información de los datos reservados para la prueba (*fuga de datos*, en inglés, data leakage) y las puntuaciones de prueba resultan demasiado optimistas. En la :numref:`sec_kaggle_house` aplicaremos esta regla en un benchmark inmobiliario completo (véase también el ejercicio 4).

<!--en:ade36895-->
![Orden de la división de los datos y del ajuste de los estadísticos. (a) Si los estadísticos se calculan con todas las filas, ya incorporan información del conjunto de prueba y la puntuación de prueba resulta demasiado optimista. (b) Si se calculan solo con el conjunto de entrenamiento, se aplican sin cambios a ambos conjuntos y los datos de prueba quedan fuera del ajuste.](../img/pandas-leakage-split.svg)

<!--en:086d9872-->
### Conversión a tensores

<!--en:8ece07d9-->
Por último, `.to_numpy(dtype='float32')` extrae las columnas limpias como arrays de NumPy con valores de punto flotante de 32 bits. Así se reduce la precisión respecto al tipo `float64` que pandas usa de forma predeterminada. Para el constructor de tensores del framework (:numref:`sec_ndarray`) buscamos arrays contiguos en memoria, una propiedad que la conversión por sí sola no garantiza:

<!--en:d59833f0-->
La matriz de características `X` tiene forma `(10, 5)` (una fila por cada una de las $10$ viviendas y una columna por cada una de las $2$ características numéricas estandarizadas y los $3$ indicadores del tipo de techo). El vector de la variable objetivo `y` tiene forma `(10,)`. Ambos son de tipo `float32`. Antes de llegar a esta etapa, los pipelines de producción suelen combinar varias tablas relacionales y comprobar si hay registros dañados o valores centinela (como `-9999` para una coordenada desconocida). Una vez organizados en una matriz de diseño $\mathbf{X}$, los datos sirven de entrada a las operaciones de álgebra lineal de la sección siguiente.

<!--en:30ac03ff-->
## Resumen

<!--en:ce69806d-->
En la práctica, los conjuntos de datos tabulares casi siempre contienen valores faltantes, campos de texto categóricos y columnas numéricas con escalas muy distintas. Las redes neuronales, en cambio, requieren tensores limpios de tipo `float32`. En `pandas`, cargamos un archivo CSV en un DataFrame con `read_csv`. Con `info()` y `describe()` examinamos los tipos de las columnas, el número de valores faltantes y la distribución de los valores. Desde el principio separamos la columna de la variable objetivo de las características de entrada. Para tratar los valores faltantes, podemos recurrir a la eliminación, a la imputación (por ejemplo, con la media o la mediana del conjunto de entrenamiento en las columnas numéricas) o a columnas indicadoras de ausencia de datos. Convertimos las columnas categóricas sin orden en columnas indicadoras binarias ($0/1$) mediante la codificación one-hot (`get_dummies`) para no imponer un orden numérico artificial. Estandarizamos las columnas numéricas continuas para que tengan media cero y varianza unitaria ($x \mapsto (x - \mu)/\sigma$), con estadísticos calculados exclusivamente en el conjunto de entrenamiento. Por último, `.to_numpy(dtype='float32')` permite pasar los datos del DataFrame limpio directamente al constructor de tensores del framework de aprendizaje profundo.

<!--en:2294243a-->
## Ejercicios

<!--en:9dff5489-->
1. [code] **Selección de columnas por nombre o por posición.** En esta sección, separamos las características y la variable objetivo de `data` mediante los índices enteros de sus columnas con `data.iloc[:, :3]` y `data.iloc[:, 3]`. Suponga que en una versión actualizada de `house_tiny.csv` se inserta una columna nueva, `YearBuilt`, entre `Area` y `Price`.
    1. Al aplicar la selección por posición al archivo actualizado, ¿qué columnas asignarán `data.iloc[:, :3]` y `data.iloc[:, 3]` a `inputs` y `targets`, respectivamente? ¿Lanzará una excepción alguna de las líneas de código posteriores de esta sección o se podrá llegar al entrenamiento sin advertir que el modelo aprenderá a predecir una variable objetivo equivocada?
    1. Reescriba el código que separa las características de la variable objetivo utilizando los nombres de las columnas (por ejemplo, con `data['Price']` y `data.drop(...)`). Haga que `targets` siempre extraiga `Price` y que `inputs` conserve todas las demás columnas, aunque cambie su orden o se añadan características. Para más detalles, consulte la guía de usuario de pandas sobre [indexación y selección de datos](https://pandas.pydata.org/docs/user_guide/indexing.html).

<!--en:cf8fb6ba-->
1. [code] **Comparación de estrategias de imputación.** Impute los valores faltantes de `NumRooms` de tres formas distintas: (i) con la media, (ii) con la mediana y (iii) con la media y una columna indicadora binaria `NumRooms_isna`.
    1. Tanto para la imputación con la media como para la imputación con la mediana, calcule la media muestral y la desviación estándar muestral de la columna `NumRooms` una vez completada. Compárelas con la media y la desviación estándar de los $7$ valores observados originalmente. Indique si la desviación estándar aumenta o disminuye en cada caso y explique por qué.
    1. Suponga que, en un conjunto de datos inmobiliarios más grande, el valor de `NumRooms` se omite sobre todo en las mansiones de lujo. ¿Qué número de habitaciones recibe el modelo para esas mansiones si solo se imputa con la media? Un modelo lineal predice el precio mediante una suma ponderada de las columnas de entrada más un término de sesgo. Explique cómo puede usar la columna indicadora adicional `NumRooms_isna` para compensar esa subestimación sistemática del número de habitaciones.
    1. Indique con claridad qué supuesto estadístico hace cada uno de los tres métodos (eliminación, imputación solo con la media e imputación con un indicador) sobre el mecanismo que causa la ausencia de datos.

    *Adaptado de Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), ejercicio 2.*

<!--en:ff4bddec-->
1. **Características categóricas de cardinalidad alta.** La codificación one-hot transforma una columna con $k$ categorías distintas en $k$ columnas binarias (o $k + 1$ con `dummy_na=True`).
    1. Suponga que una tabla de $n = 10^6$ viviendas contiene una columna `ZipCode` con $k = 10^4$ códigos postales distintos y sin valores faltantes. Calcule cuántos gigabytes ocupa la matriz resultante de la codificación one-hot si se almacena en formato denso con valores de punto flotante de 64 bits (`float64`). Indique qué fracción de sus elementos es distinta de cero.
    1. Suponga que la tabla incluye además una columna `ListingID` con una cadena de texto que identifica de forma única cada fila. Compare tres formas de tratar `ListingID`: (i) aplicar la codificación one-hot, (ii) asignar a cada identificador un vector de embedding que el modelo pueda aprender y (iii) eliminar la columna por completo. Con cada método, ¿qué puede aprender un modelo de `ListingID` que también le sirva para una vivienda recién puesta en venta cuyo `ListingID` nunca apareció en el conjunto de entrenamiento? ¿Qué método debería elegir?

    *Adaptado de Kaggle Learn, [Intermediate Machine Learning](https://www.kaggle.com/learn/intermediate-machine-learning), ejercicio 3.*

<!--en:25e0610d-->
1. [code] **Cuantificación de la fuga de datos.** En el texto principal, imputamos los valores faltantes de `NumRooms` y estandarizamos `NumRooms` y `Area` con la media muestral y la desviación estándar calculadas a partir de las $10$ filas. Divida ahora `data` en un conjunto de entrenamiento con las primeras $8$ filas (`data.iloc[:8]`) y un conjunto de prueba con las últimas $2$ filas (`data.iloc[8:]`).
    1. Vuelva a ejecutar el pipeline de preprocesamiento de modo que la media de imputación y los parámetros de estandarización ($\mu$ y $\sigma$) se calculen *exclusivamente a partir de las $8$ filas de entrenamiento*. A continuación, use esos parámetros de entrenamiento sin modificarlos para imputar y estandarizar los datos de ambos conjuntos. Compare los valores estandarizados de las filas de prueba con los obtenidos al calcular $\mu$ y $\sigma$ a partir de las $10$ filas.
    1. Explique con precisión qué información sobre las viviendas reservadas para la prueba se filtró en las características de entrenamiento al usar la tabla completa.
    1. Suponga que una característica categórica o numérica toma un valor constante en todas las filas de entrenamiento (por lo que su desviación estándar de entrenamiento es $\sigma = 0$), pero varía en las filas de prueba. ¿Qué resultado da la fórmula de estandarización $(x - \mu)/\sigma$ en cada conjunto si sus parámetros se calculan solo con los datos de entrenamiento? ¿Cómo debería tratar un pipeline de preprocesamiento robusto las características con varianza cero?

<!--en:c257ee4f-->
[Discusiones](https://d2l.discourse.group/t/28)

<!--en:57ef34d9-->
[Discusiones](https://d2l.discourse.group/t/29)

<!--en:0803c89b-->
[Discusiones](https://d2l.discourse.group/t/195)

<!--en:f86cdb85-->
[Discusiones](https://d2l.discourse.group/t/17967)

<!--en:c5c7fd28-->
De los datos tabulares sin procesar a los tensores limpios<br>**inspección del esquema · mecanismos de ausencia de datos · codificación one-hot · estandarización mediante puntuaciones z · fuga de datos**

<!--en:23c7040f-->
::: {.slide title="Por qué una red neuronal no puede recibir directamente datos tabulares sin procesar"}

<!--en:28312297-->
[Pipeline de preprocesamiento]{.kicker}

<!--en:50bae54b-->
- **Tipos heterogéneos y valores faltantes:** En la práctica, los registros CSV combinan columnas numéricas (`int64`, `float64`), categorías escritas como texto libre (`"Slate"`, `"Tile"`) y valores sin registrar (`NaN`). Los kernels que operan sobre tensores requieren búferes densos y homogéneos de valores de punto flotante.

<!--en:c02a3a12-->
- **Escalas no comparables:** En el conjunto de datos de precios de viviendas, los valores de `Area` ($\sim 10^3\text{ sq ft}$) son aproximadamente $500\times$ mayores que los de `NumRooms` ($\sim 10^0$). Sin un cambio de escala, esta diferencia distorsiona las distancias y los gradientes.

<!--en:914ad08b-->
- **El preprocesamiento exige criterio estadístico:** Cada decisión impone un supuesto explícito sobre lo que el modelo podrá aprender. Hay que elegir entre eliminar filas con `NaN` e imputar los valores faltantes, entre usar códigos enteros y usar la codificación one-hot, y entre ajustar el cambio de escala con toda la tabla y ajustarlo solo con los datos de entrenamiento.

<!--en:154cefe4-->
::: {.slide title="Carga de registros CSV sin procesar en un DataFrame" layout="tall-output"}

<!--en:3f392d64-->
[Carga de datos tabulares]{.kicker}

<!--en:943e21a3-->
- **Datos tabulares en texto plano:** Los archivos de valores separados por comas (CSV) guardan un registro por línea, con los campos delimitados por comas. Los campos vacíos (p. ej., el primero en `,Tile,2100,290000` o el que queda entre dos comas consecutivas) indican mediciones sin registrar.

<!--en:324be320-->
- **Reconocimiento automático de valores centinela:** Al leer el archivo de texto, `pd.read_csv` crea un `DataFrame` 2D con un nombre y un tipo para cada columna, y sustituye los campos vacíos por `NaN` (*no es un número*).

<!--en:c90e1699-->
- **Conjunto de datos de ejemplo (`house_tiny.csv`):** Para cada una de las 10 ventas de viviendas se registran el número de habitaciones (`NumRooms`), el material del techo (`RoofType`), la superficie (`Area`, en pies cuadrados) y el precio de venta (`Price`, en dólares).

<!--en:e8ae1235-->
::: {.slide title="Revisión de los tipos de datos del esquema y de las estadísticas descriptivas"}

<!--en:7722b2cd-->
[Exploración de los datos]{.kicker}

<!--en:862ac963-->
- **`data.info()` muestra un efecto de la norma IEEE 754:** Aunque el número de habitaciones es entero, `NumRooms` se convierte a `float64` porque los arrays estándar de enteros no pueden representar el patrón de bits de punto flotante `NaN`.

<!--en:7125bf5b-->
| Columna | Valores no nulos | Tipo de datos | Función en el preprocesamiento |

<!--en:39fc4178-->
| `NumRooms` | 7 / 10 | `float64` | Característica continua (3 valores `NaN`) |

<!--en:07564b2a-->
| `RoofType` | 6 / 10 | `str` | Característica categórica (4 valores `NaN`) |

<!--en:a7c3cb0d-->
| `Area` | 10 / 10 | `int64` | Característica continua (sin valores faltantes) |

<!--en:ec418802-->
| `Price` | 10 / 10 | `int64` | Etiqueta objetivo $y$ para el aprendizaje supervisado |

<!--en:a9351fa4-->
- **`data.describe()` muestra las diferencias de escala** entre los valores observados ($\bar{x}_{\text{Area}} = 1{,}654\text{ sq ft}$ frente a $\bar{x}_{\text{Rooms}} = 3.29$):

<!--en:f2899e05-->
::: {.slide title="Separación inicial de las características de entrada (X) y las etiquetas objetivo (y)"}

<!--en:16837912-->
[Buenas prácticas de preprocesamiento]{.kicker}

<!--en:1be0cf1d-->
- **Aislar $y$ antes de transformar $X$:** Separar las características de la variable objetivo `Price` *antes* de imputar valores o cambiar la escala para que ningún estadístico de la variable objetivo se filtre en $\mathbf{X}$.

<!--en:1f4bdf0a-->
- **Seleccionar las columnas por nombre:** Si cambia el orden de las columnas o se inserta una nueva, `data.drop(columns='Price')` sigue excluyendo la variable objetivo aunque `.iloc[:, :3]` pase a seleccionar otras columnas.

<!--en:f6a66b75-->
::: {.slide title="Diagnóstico de valores faltantes y riesgos de eliminar filas"}

<!--en:029aa6b8-->
[Datos faltantes]{.kicker}

<!--en:42124db4-->
- **Recuento de valores faltantes (`isna().sum()`):** Se suman los valores de la máscara booleana de ausencia de datos en cada columna (faltan 3 en `NumRooms` y 4 en `RoofType`).

<!--en:97a15f12-->
- **Por qué falla `dropna()` en la práctica:**
  1. **Pérdida de observaciones:** Al eliminar las filas incompletas (`inputs.dropna()`), solo se conservan **4 de las 10 viviendas** y se descarta el $60\%$ del conjunto de datos.
  2. **Sesgo de selección:** Si los datos *no* faltan de forma completamente aleatoria (p. ej., si el número de habitaciones se omite con mayor frecuencia en los apartamentos de un solo ambiente o en las propiedades de lujo), eliminar filas sesga la muestra restante.

<!--en:1897840c-->
::: {.slide title="Imputación de valores numéricos e indicadores de ausencia de datos" layout="tall-output"}

<!--en:4346bc26-->
[Estrategias de imputación]{.kicker}

<!--en:6c7ea474-->
- **Imputación con la media o la mediana:** En este ejemplo, se sustituyen los valores `NaN` numéricos por la media $\mu_{\text{Rooms}} \approx 3.29$. Concentrar los valores imputados en $\mu$ reduce la desviación estándar muestral $\sigma$ ($1.11 \to 0.91$).

<!--en:c4fe4c52-->
- **Indicador de ausencia de datos (`is_na`):** Con un indicador binario $0/1$, el peso correspondiente en un modelo lineal ajusta la predicción cuando la ausencia del dato aporta información (p. ej., en propiedades de lujo).

<!--en:cb211df0-->
::: {.slide title="Codificación de características categóricas mediante vectores one-hot ortogonales"}

<!--en:5d81bef2-->
[Representación de categorías]{.kicker}

<!--en:66855c8b-->
- **Por qué fallan los identificadores enteros en categorías sin orden:** Asignar $\textrm{Slate}=0, \textrm{Tile}=1, \textrm{missing}=2$ obliga a cualquier capa lineal $\mathbf{x}^\top \mathbf{w}$ a situar `Tile` a medio camino entre `Slate` y un tipo de techo sin registrar. Esto impone un orden y una distancia artificiales.

<!--en:09097672-->
- **Vectores de base one-hot en $\mathbb{R}^K$:** `pd.get_dummies(..., dummy_na=True, dtype=float)` representa $K$ categorías mediante $K$ columnas ortogonales con valores $0/1$ (incluida `RoofType_nan` como canal de ausencia de datos). La distancia euclidiana entre dos categorías distintas es siempre $\sqrt{2}$.

<!--en:82d11788-->
::: {.slide title="Tabla ampliada con codificación one-hot y limitaciones cuando hay muchas categorías"}

<!--en:5d81bef2-2-->
[Representación de categorías]{.kicker}

<!--en:bbab1b72-->
- **Suma constante por fila:** En cada fila se cumple `Slate + Tile + nan = 1.0`. Cada categoría activa una coordenada distinta de $\mathbb{R}^K$, de modo que sus vectores son ortogonales entre sí.

<!--en:26c8db4b-->
- **Limitación cuando hay muchas categorías:** Con $K = 50{,}000$ códigos postales o tokens, más del $99.99\%$ de los elementos de cada vector one-hot son ceros. Usar en su lugar una matriz de **embeddings** aprendidos $\mathbf{E} \in \mathbb{R}^{K \times d}$ ($d \ll K$).

<!--en:50b159e5-->
::: {.slide title="Tabla ampliada con codificación one-hot (cont.)"}

<!--en:78544ca5-->
[Codificación one-hot en el código]{.kicker}

<!--en:812643a6-->
`pd.get_dummies` con `dummy_na=True` asigna a cada categoría de `RoofType`, incluida `NaN`, su propia columna de valores $0/1$:

<!--en:eedb1bec-->
::: {.slide title="Escalado de características: por qué las diferencias de escala distorsionan la optimización"}

<!--en:0cbb6873-->
[Estandarización]{.kicker}

<!--en:d80d0a60-->
- **Unidades incompatibles:** En las unidades originales, $\Delta\text{Area} = 3\text{ sq ft}$ tiene mayor valor numérico que $\Delta\text{NumRooms} = 2\text{ rooms}$. Esta diferencia de escalas distorsiona las distancias euclidianas, el decaimiento de pesos $L_2$ y los gradientes.

<!--en:416262fe-->
- **Valles mal condicionados:** Una diferencia de escala de un factor de $500\times$ alarga los valles de la pérdida, cuya curvatura describe la hessiana $\nabla^2 \mathcal{L}$. Esto obliga al descenso de gradiente a avanzar en zigzag con una tasa de aprendizaje muy pequeña.

<!--en:8bdbd096-->
- **La estandarización mediante puntuaciones z** centra y escala cada columna continua para que tenga **media $0$** y **varianza unitaria ($1$)**:
  $$z_i = \frac{x_i - \mu}{\sigma}, \qquad \sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$$

<!--en:15459e60-->
::: {.slide title="Estandarización de características continuas sin alterar los indicadores binarios"}

<!--en:bb0c84a3-->
[Estandarización en el código]{.kicker}

<!--en:fdf2f195-->
- **Cambiar la escala solo de las características continuas:** Se estandarizan las columnas `['NumRooms', 'Area']`. Las columnas one-hot `RoofType_*` mantienen sus valores en $\{0.0, 1.0\}$ para seguir indicando la ausencia o presencia de cada categoría.

<!--en:51435f5d-->
- **Interpretación de las puntuaciones $z$:** La fila 6 (5 habitaciones, $2{,}600\text{ sq ft}$) pasa a tener los valores $(+1.89, +1.70)$. En ambas características, la vivienda está $\approx 1.7\text{--}1.9\sigma$ por encima de la media.

<!--en:c9a33a59-->
- **Los valores imputados pasan a valer $0$:** En las filas 1, 4 y 8 se imputó la media $\mu_{\text{Rooms}}$, por lo que el número estandarizado de habitaciones vale exactamente $0.0$ en las tres filas.

<!--en:2fbd5b98-->
::: {.slide title="Estandarización de características continuas (cont.)"}

<!--en:e7dff884-->
[Tabla estandarizada]{.kicker}

<!--en:e427e2e3-->
`NumRooms` y `Area` contienen ahora puntuaciones $z$ y los indicadores `RoofType_*` conservan sus valores $0/1$:

<!--en:74bfef84-->
::: {.slide title="Regla de oro del preprocesamiento: ajuste con los datos de entrenamiento y aplicación a los de prueba"}

<!--en:f4309661-->
[Regla metodológica]{.kicker}

<!--en:f153de7e-->
- **Cómo se produce la fuga de datos:** Si se calculan las medias de imputación, los esquemas de categorías o $(\mu, \sigma)$ con toda la tabla antes de dividirla, se filtran estadísticos de la distribución de prueba en las características de entrenamiento.

<!--en:b2a0f2ac-->
- **Ajuste solo con $\mathcal{D}_{\text{train}}$:** Fijar los valores de $(\mu_{\text{train}}, \sigma_{\text{train}})$ y aplicarlos sin cambios a $\mathcal{D}_{\text{val}}$ y a $\mathcal{D}_{\text{test}}$.

<!--en:e553fc66-->
- **Protección ante una varianza nula:** Si $\sigma_{\text{train}} = 0$, aplicar $\sigma \leftarrow \max(\sigma, \epsilon)$ para evitar la división por cero.

<!--en:8c492ec8-->
::: {.slide title="Repaso de conceptos: detección de fugas de datos y errores de codificación"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:ff3db804-->
Identificar el error estadístico o de implementación en cada fragmento de código de preprocesamiento:

<!--en:8ae1abc8-->
1. **Fragmento A:** Estandarizar las columnas numéricas del DataFrame completo con `df[num] = (df[num] - df[num].mean()) / df[num].std()` y luego dividirlo con `train, test = df.iloc[:800], df.iloc[800:]`.

<!--en:f41ce3e3-->
2. **Fragmento B:** Codificar las categorías de `Neighborhood` (`"Downtown"`, `"Suburb"`, `"Rural"`) con los enteros `0, 1, 2` antes de usarlas como entrada de un modelo de regresión lineal $\hat{y} = \mathbf{x}^\top \mathbf{w} + b$.

<!--en:ab960894-->
3. **Fragmento C:** Llamar a `pd.get_dummies(train_df)` y a `pd.get_dummies(test_df)` por separado cuando `"Slate"` aparece en `train_df` pero nunca en `test_df`.

<!--en:557b98b6-->
**Respuestas:**

<!--en:357fefc8-->
1. **Fuga de datos:** Las filas de prueba $800\ldots N$ influyeron en $\mu$ y $\sigma$. Calcular `mu, sigma` solo con `train` y usar esos parámetros de entrenamiento para transformar tanto `train` como `test`.

<!--en:449bb554-->
2. **Orden y distancias artificiales:** Un único peso $w_{\text{neigh}}$ obliga a que se cumpla $\hat{y}(\text{Suburb}) - \hat{y}(\text{Downtown}) = \hat{y}(\text{Rural}) - \hat{y}(\text{Suburb})$. Usar en su lugar la codificación one-hot.

<!--en:c6f50498-->
3. **Dimensiones incompatibles entre entrenamiento y prueba:** En `test_df` faltará la columna `RoofType_Slate`. En la multiplicación de matrices, las formas serán incompatibles o los pesos se aplicarán a características equivocadas. Alinear las columnas de `test_df` con las de `train_df`.

<!--en:ee7b98bb-->
::: {.slide title="Conversión de DataFrames limpios en tensores contiguos de tipo float32"}

<!--en:c7e41231-->
[Conversión a tensores]{.kicker}

<!--en:fe14a989-->
- **Reducción de precisión (`float64` $\to$ `float32`):** Por defecto, pandas usa números de punto flotante de 64 bits (8 B por valor) o una combinación de columnas de tipo `bool` y `object`. Para los valores de punto flotante, la conversión con `.to_numpy(dtype='float32')` reduce a la mitad la memoria por valor (4 B). El tipo resultante coincide con el de los pesos de las capas en la GPU que usan esa precisión.

<!--en:09027f43-->
::: {.slide title="Resumen: de las tablas sin depurar a las matrices de diseño listas para el modelo"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:54c2f27e-->
| Etapa del preprocesamiento | Operación de pandas o del framework | Objetivo estadístico | Reglas para producción y prevención de fugas de datos |

<!--en:a8e48da4-->
| **Revisión del esquema y las escalas** | `df.info()`, `df.describe()` | Detectar la conversión a punto flotante por la presencia de `NaN`, las columnas de texto y las diferencias de escala | Examinar las distribuciones y los valores centinela antes de construir el modelo |

<!--en:29abff42-->
| **Separación de la variable objetivo** | `df.drop(columns='Price')`, `df['Price']` | Separar la matriz de diseño $\mathbf{X}$ de las etiquetas objetivo $\mathbf{y}$ | Seleccionar las columnas por nombre y evitar la selección por posición con `.iloc`, que depende del orden de las columnas |

<!--en:92d5bde1-->
| **Valores numéricos faltantes** | `fillna(train_mean)` + indicador `isna()` | Conservar las filas sin introducir sesgo de selección y aprovechar la información que aporta la ausencia de datos | Calcular la media o la mediana de imputación **solo con $\mathcal{D}_{\text{train}}$** |

<!--en:31b2cb67-->
| **Categorías sin orden** | `pd.get_dummies(..., dummy_na=True)` | Representar las $K$ categorías mediante vectores de base ortogonales en $\mathbb{R}^K$ | Fijar el esquema de categorías a partir de **$\mathcal{D}_{\text{train}}$** y usar embeddings si $K \gg 10^2$ |

<!--en:eba388f1-->
| **Cambio de escala de características continuas** | $(x - \mu_{\text{train}}) / \sigma_{\text{train}}$ | Llevar las características a una escala común ($\mu=0, \sigma=1$) y mejorar el condicionamiento de la curvatura de la función de pérdida | Calcular $(\mu, \sigma)$ **solo con $\mathcal{D}_{\text{train}}$** y mantener los valores $0/1$ de los indicadores one-hot |

<!--en:cdf9598c-->
| **Construcción de tensores** | `tensor(df.to_numpy(dtype='float32'))` | Reunir columnas de distintos tipos en un búfer contiguo de tipo `float32` | Comprobar la forma `(N, D)` de la matriz de características y la forma `(N,)` del vector objetivo |
