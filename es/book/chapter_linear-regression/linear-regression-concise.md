<!--en:216c2dac-->
# Implementación concisa de la regresión lineal

<!--en:3cb13709-->
En la :numref:`sec_linear_scratch` implementamos la regresión lineal desde cero a partir de tensores. Reservamos memoria para los parámetros y definimos la pasada hacia adelante (en inglés, forward pass) del modelo afín, la pérdida cuadrática, la diferenciación en modo inverso, el generador de minilotes (en inglés, minibatches) y el paso de actualización del descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD). En la :numref:`sec_oo-design` organizamos estos componentes en clases base reutilizables (`d2l.Module`, `d2l.DataModule` y `d2l.Trainer`). Comprobamos que, al entrenar `LinearRegressionScratch` con `trainer.fit(model, data)`, reproducíamos los resultados de referencia.

<!--en:491c2121-->
Para un modelo lineal de 3 parámetros, fue sencillo definir y probar a mano los tensores de parámetros y las reglas de actualización. Sin embargo, las arquitecturas modernas como ResNet-50 (:numref:`sec_resnet`) o GPT (:numref:`sec_gpt`) manejan entre millones y miles de millones de parámetros distribuidos en decenas de capas y se entrenan con optimizadores adaptativos con estado. Por eso, los frameworks de aprendizaje profundo como PyTorch :cite:`Paszke.Gross.Massa.ea.2019`, JAX :cite:`Frostig.Johnson.Leary.2018` (con Flax y Optax), TensorFlow :cite:`Abadi.Barham.Chen.ea.2016` y MXNet :cite:`Chen.Li.Li.ea.2015` ofrecen, sin configuración adicional, capas optimizadas para el hardware, funciones básicas de pérdida verificadas con pruebas numéricas y optimizadores estándar. En esta sección veremos con qué concisión podemos expresar la regresión lineal al incorporar estos componentes de alto nivel a `d2l.Module` y `d2l.Trainer`.

<!--en:4d13c0fd-->
## La capa totalmente conectada

<!--en:64f7f409-->
En la implementación concisa, la subclase `LinearRegression(d2l.Module)` encapsula una sola capa totalmente conectada (en inglés, fully connected layer) integrada en el framework, con una unidad de salida. Para inicializar la capa, la subclase extrae los pesos de $\mathcal{N}(0, 0.01^2)$ y fija el sesgo (en inglés, bias) en cero.

<!--en:a8c98ebc-->
En PyTorch, `nn.LazyLinear(1)` solo requiere la dimensión de salida al construir la capa. En la primera pasada hacia adelante determina automáticamente el número de características de entrada $d$.

<!--en:e7a2cb3c-->
En Gluon, `nn.Dense(1)` también espera a que el primer minilote pase por la capa para determinar automáticamente la dimensión de entrada.

<!--en:39b2baee-->
En Keras, `layers.Dense(1)` también espera a la primera llamada para determinar automáticamente la anchura de la entrada.

<!--en:510d8f4e-->
Las capas de Flax NNX reservan memoria para los parámetros en el momento de su construcción. Por eso, `nnx.Linear` requiere tanto la dimensión de entrada (`num_inputs`, que fijamos en `2`) como la dimensión de salida (`1`).

<!--en:0877220c-->
`LinearRegression` ni siquiera necesita definir `forward`. Hereda el método `Module.forward` que definimos en la :numref:`sec_oo-design`. Este método delega el cálculo directamente en `self.net(X)`.

<!--en:6f5e4337-->
## La función de pérdida

<!--en:94bd9db2-->
En lugar de escribir $(\hat{y} - y)^2 / 2$ a mano, delegamos el cálculo de `loss` en la función integrada del framework que calcula el error cuadrático medio (en inglés, mean squared error, MSE). El error cuadrático medio estándar omite el factor $\frac{1}{2}$ de la pérdida que implementamos desde cero. Por tanto, su valor es el doble y se estabiliza en $\sigma^2 = 10^{-4}$ en vez de en $\sigma^2 / 2$.

<!--en:0d66f2a1-->
En MXNet, `gluon.loss.L2Loss` ya incluye el factor $\frac{1}{2}$, por lo que multiplicamos su resultado por $2$ para obtener el error cuadrático medio estándar.

<!--en:8aa0af9a-->
## El optimizador

<!--en:73e27925-->
De forma análoga, `configure_optimizers` devuelve el optimizador SGD con minilotes integrado en el framework. Al crearlo, le pasamos los parámetros registrados en el módulo y la tasa de aprendizaje (en inglés, learning rate) `self.lr`:

<!--en:ae027837-->
## Entrenamiento con componentes del framework

<!--en:a5c1ad1c-->
Una vez definido `LinearRegression`, creamos instancias del módulo de datos y del modelo. Para el modelo elegimos una tasa de aprendizaje de $\eta = 0.015$, la mitad de la tasa $\eta = 0.03$ de la implementación desde cero. Así compensamos que el gradiente del MSE es el doble. Para entrenar el modelo, solo queda crear el entrenador con `d2l.Trainer(max_epochs=10)` y llamar a `trainer.fit(model, data)`:

<!--en:0e49b824-->
Como en la implementación desde cero, la pérdida de validación final queda a una distancia de la pérdida mínima debida al ruido (en inglés, noise floor) de aproximadamente un $3\%$ o menos. En esta implementación, ese mínimo teórico es $\sigma^2 = 10^{-4}$. Añadamos el método auxiliar `get_w_b` para extraer de la capa del framework el tensor de pesos y el sesgo aprendidos y compararlos con $(\mathbf{w}^*, b^*)$:

<!--en:89073002-->
Una vez más, los errores en $\hat{\mathbf{w}}$ y $\hat{b}$ no superan aproximadamente una milésima, como en la ejecución de entrenamiento desde cero. El resultado coincide porque, independientemente de quién haya escrito la capa, predominan las mismas fuentes de error: el ruido en las etiquetas de los $1{,}000$ ejemplos y la distancia que aún queda por recorrer después de $10$ épocas.

<!--en:632d52e1-->
En las tres secciones anteriores pudimos comprobar los resultados porque conocíamos los parámetros verdaderos (en inglés, ground-truth parameters). Cuando trabajamos con conjuntos de datos reales, desconocemos esos parámetros. En la :numref:`sec_generalization_basics` veremos cómo evaluar los modelos exclusivamente con datos reservados (en inglés, held-out data).

<!--en:30ac03ff-->
## Resumen

<!--en:5350d0e0-->
Con las API de alto nivel de los frameworks, para implementar la regresión lineal basta con una capa densa dentro de una subclase de `d2l.Module`. Esta subclase delega `loss` en la función integrada de error cuadrático medio y `configure_optimizers` en el optimizador SGD integrado. El error cuadrático medio estándar omite el factor $\frac{1}{2}$ de la función objetivo que implementamos desde cero. Por eso se duplican tanto la pérdida, que se estabiliza en $\sigma^2 = 10^{-4}$, como su gradiente. Al reducir la tasa de aprendizaje a la mitad, a $\eta = 0.015$, reproducimos las actualizaciones de parámetros de la implementación desde cero. Como `LinearRegression` cumple el contrato de `d2l.Module`, `d2l.Trainer` ajusta el modelo sin que tengamos que modificar el pipeline de datos ni el bucle de entrenamiento.

<!--en:2294243a-->
## Ejercicios

<!--en:762c1537-->
1. [code] **Una capa sin sesgo.** Construya `LinearRegression` con una capa sin sesgo y entrene el modelo como en esta sección. En cada framework, la capa densa tiene un argumento que desactiva el sesgo.
    1. Antes del entrenamiento, prediga el valor en el que se estabilizará la pérdida de validación. Use la fórmula del error cuadrático esperado de la :numref:`sec_linear_scratch` y tenga en cuenta el factor de $2$ del error cuadrático medio. Compruebe después su predicción.
    1. Prediga a qué valores convergerán los pesos y a qué distancia quedarán de $\mathbf{w}^*$. Como las características tienen media cero, la ausencia del sesgo tiene el mismo efecto sobre los pesos que un ruido en las etiquetas con desviación estándar $b^* = 4.2$. Este efecto interviene tanto en el error de estimación de la :numref:`subsec_synthetic-regression-data-recovery` como en la bola de ruido del SGD con minilotes (:numref:`sec_linear_regression`). Compare su predicción con los errores de los pesos tras el entrenamiento.
   :exlabel:`ex_linear-regression-concise-no-bias`

<!--en:ca87da4a-->
1. [code] **Varias salidas.** Cambie de 1 a 2 el número de salidas de la capa de `LinearRegression`. Después de crear `data`, añada a `data.y` una segunda columna de etiquetas $y_2 = \mathbf{x}^\top \mathbf{w}_2^* + b_2^* + \epsilon_2$. Calcúlela a partir de `data.X` con los parámetros generadores que elija y con ruido de la misma magnitud.
    1. Demuestre que, al sumar las pérdidas cuadráticas de las dos salidas, el problema se descompone en dos regresiones lineales independientes, una por salida. Deduzca que los parámetros aprendidos para una salida no dependen de las etiquetas de la otra.
    1. Las funciones de pérdida del framework promedian los errores al cuadrado sobre todos los elementos de la matriz de $|\mathcal{B}| \times 2$ correspondiente al minilote $\mathcal{B}$. El promedio abarca tanto los ejemplos como las salidas. Indique por qué factor se reduce el gradiente respecto a los parámetros de cada salida en comparación con el modelo de una sola salida. Indique también qué tasa de aprendizaje reproduce la ejecución de entrenamiento de ese modelo. Para comprobarlo, entrene ambos modelos con los mismos parámetros iniciales y los mismos minilotes.

<!--en:7929096a-->
1. [code] **Escala de las características y tamaño de paso.** Multiplique por 100 la primera columna de `data.X` después de crear `data` y mantenga `data.y` sin cambios. Así, el peso generador de esa característica pasa a ser $0.02$. Recuerde que, según el ejercicio :exref:`ex_linear-regression-scratch-stability`, el descenso de gradiente diverge cuando $\eta$ supera $2/\mu_{\max}$, donde $\mu_{\max}$ es el mayor valor propio de la hessiana $\mathbf{H}$ de la pérdida.
    1. Calcule $\mathbf{H}$ para `LinearRegression.loss` y estime sus valores propios antes y después del cambio de escala.
    1. Prediga la mayor tasa de aprendizaje con la que el entrenamiento no diverge, tanto antes como después del cambio de escala. Compruebe ambas predicciones entrenando el modelo con tasas cercanas a cada valor predicho.
    1. Para una tasa de aprendizaje apenas inferior al nuevo límite, prediga cuántas actualizaciones necesita el segundo peso para reducir su error por un factor de 100. Compare la predicción con una medición. A continuación, estandarice la característica cuya escala cambió, como en la :numref:`sec_pandas`, y demuestre que `lr=0.015` vuelve a funcionar.

<!--en:532140ec-->
1. [code] **Error de optimización frente a error de estimación.** ● Entrene `LinearRegression` con `lr=0.015` y `max_epochs=10` en `SyntheticRegressionData`. Asigne a `num_train` cada uno de los valores $5, 50, 500, 5{,}000$ y use `batch_size=min(32, num_train)`. En cada ejecución, calcule la distancia $\|\hat{\mathbf{w}} - \mathbf{w}^*\|_2$ entre los pesos aprendidos y los pesos generadores $\mathbf{w}^*$ almacenados en `data.w`. Compárela con la distancia de la solución de mínimos cuadrados a los pesos generadores. Obtenga esa solución con los mismos datos de entrenamiento, como en la subsección sobre recuperación de parámetros (:numref:`subsec_synthetic-regression-data-recovery`).
    1. Cuente las actualizaciones de parámetros en cada ejecución y explique el cociente entre los dos errores para cada valor de `num_train`.
    1. Determine cuántas épocas se necesitan para que, en la ejecución con `num_train=5`, el error quede entre la mitad y el doble del error de la solución de mínimos cuadrados.

<!--en:0b6a5df3-->
[Discusiones](https://d2l.discourse.group/t/44)

<!--en:7b39ab9d-->
[Discusiones](https://d2l.discourse.group/t/45)

<!--en:08464b8d-->
[Discusiones](https://d2l.discourse.group/t/204)

<!--en:f95ef81b-->
[Discusiones](https://d2l.discourse.group/t/17977)

<!--en:cbdf3032-->
Implementación concisa de la regresión lineal<br>
**capas del framework · inferencia diferida de la forma · cambio de escala de la pérdida MSE · optimizadores integrados · reutilización de Trainer**

<!--en:94d766df-->
::: {.slide title="¿Por qué pasar del código escrito desde cero a las API concisas de los frameworks?"}

<!--en:7b7950ad-->
[El paso a las redes profundas]{.kicker}

<!--en:63979fb0-->
- **Capas optimizadas para el hardware:** Sustituir la reserva manual de memoria para `w, b` y el cálculo `matmul(X, w) + b` por una sola capa densa del framework

<!--en:58ce7236-->
- **Funciones de pérdida y optimizadores probados:** Sustituir la implementación manual de `squared_loss` y los bucles que recorren los parámetros por el MSE y el optimizador `SGD` integrados en el framework

<!--en:ec52a503-->
- **Sin cambios en Trainer:** Se reutilizan `SyntheticRegressionData` y `d2l.Trainer` tal como se definieron en la sección sobre diseño orientado a objetos.

<!--en:e139fa15-->
::: {.slide title="Modelo conciso con una sola capa totalmente conectada" except="jax"}

<!--en:352e813a-->
[API de capas del framework]{.kicker}

<!--en:eb94e965-->
- **`forward` heredado e inferencia diferida de la forma:** `d2l.Module.forward(X)` delega el cálculo directamente en `self.net(X)`. La capa densa del framework determina automáticamente la dimensión de entrada $d = 2$ al recibir el primer minilote.

<!--en:8eac08be-->
::: {.slide title="Modelo conciso con una sola capa totalmente conectada" only="jax"}

<!--en:352e813a-2-->
[API de capas del framework]{.kicker}

<!--en:ea7a10ee-->
- **`forward` heredado y formas definidas al crear la capa:** `d2l.Module.forward(X)` delega el cálculo directamente en `self.net(X)`. La capa `nnx.Linear` reserva memoria para los parámetros al crearse, por lo que se indica explícitamente la dimensión de entrada $d = 2$.

<!--en:1b8d75bb-->
::: {.slide title="Inicialización de parámetros con pesos gaussianos pequeños y sesgo cero" only="pytorch"}

<!--en:eb1bfb15-->
[Inicialización de los pesos y el sesgo]{.kicker}

<!--en:ba3aa3e2-->
- **Capa de inicialización diferida (`LazyLinear`):** Crear los tensores con sus formas definitivas mediante una llamada de prueba `model(data.X[:1])`. Después, aplicar `normal_(0, 0.01)` al tensor de pesos y `zeros_` al sesgo.

<!--en:e2c9a444-->
::: {.slide title="Inicialización de parámetros con pesos gaussianos pequeños y sesgo cero" only="tensorflow"}

<!--en:eb1bfb15-2-->
[Inicialización de los pesos y el sesgo]{.kicker}

<!--en:003ab0e4-->
- **Inicializador diferido (`Dense`):** Especificar `RandomNormal(stddev=0.01)` al crear la capa. Los pesos se crean al recibir el primer minilote y el sesgo se inicializa en cero.

<!--en:3c42279e-->
::: {.slide title="Inicialización de parámetros con pesos gaussianos pequeños y sesgo cero" only="mxnet"}

<!--en:eb1bfb15-3-->
[Inicialización de los pesos y el sesgo]{.kicker}

<!--en:f11542b9-->
- **Inicializador diferido (`Dense`):** Especificar `init.Normal(0.01)` al crear la capa. Los pesos se crean al recibir el primer minilote y el sesgo se inicializa en cero.

<!--en:58574123-->
::: {.slide title="Inicialización de parámetros con pesos gaussianos pequeños y sesgo cero" only="jax"}

<!--en:eb1bfb15-4-->
[Inicialización de los pesos y el sesgo]{.kicker}

<!--en:b35203da-->
- **Capa de inicialización inmediata (`nnx.Linear`):** Al crear la capa, se reserva memoria para los arrays con `num_inputs=2`, `kernel_init=normal(0.01)` y `rngs`. El sesgo se inicializa en cero.

<!--en:3ea06a6a-->
::: {.slide title="Pérdida MSE del framework y reducción a la mitad de la tasa de aprendizaje"}

<!--en:1f879c30-->
[Cambio de escala de la pérdida y relación entre hiperparámetros]{.kicker}

<!--en:131b0402-->
- **Por qué reducir $\eta$ a la mitad, de $0.03$ a $0.015$:** El MSE estándar del framework omite el factor $\frac{1}{2}$ de la implementación desde cero. Así se duplican tanto la pérdida (la pérdida mínima debida al ruido es $\sigma^2 = 10^{-4}$) como el gradiente ($2\mathbf{g}$). Con la tasa reducida a $\eta = 0.015$, el paso $-\eta(2\mathbf{g}) = -0.03\mathbf{g}$ coincide exactamente con el de la implementación desde cero.

<!--en:bae01c36-->
::: {.slide title="Configuración del optimizador integrado del framework"}

<!--en:291636bc-->
[Abstracción del optimizador]{.kicker}

<!--en:02937ffb-->
- **Detección automática de parámetros:** El framework recorre el árbol de módulos y reúne todos los parámetros registrados. Así, el optimizador no necesita una lista de tensores preparada a mano.

<!--en:aa09aa3b-->
::: {.slide title="Entrenamiento y recuperación de parámetros con componentes del framework"}

<!--en:ad59a9d8-->
[Ejecución de extremo a extremo de la implementación concisa]{.kicker}

<!--en:1ec8b0dd-->
Al ajustar `LinearRegression(lr=0.015)` con `d2l.Trainer(max_epochs=10)`, se reproduce exactamente el mismo ritmo de convergencia de $7\times$ por época y se recuperan los parámetros con errores de hasta unos $10^{-3}$:

<!--en:32f65357-->
- **Pérdida mínima debida al ruido de $\sigma^2 = 10^{-4}$:** Como el MSE del framework omite el factor $\frac{1}{2}$, la pérdida se estabiliza en $\sigma^2 = 10^{-4}$. Su raíz cuadrada, $\sqrt{10^{-4}} = 0.01 = \sigma$, da la media cuadrática del error de predicción en las unidades de la etiqueta.

<!--en:e16d0b29-->
::: {.slide title="Extracción y verificación de los parámetros aprendidos por la capa"}

<!--en:7d61e8cc-->
[Inspección de los pesos de la capa del framework]{.kicker}

<!--en:5f696322-->
- **Concordancia con los parámetros verdaderos:** Las diferencias entre los pesos y el sesgo aprendidos y sus valores verdaderos $(\mathbf{w}^*, b^*)$ son, en valor absoluto, de unas pocas veces el error estándar $\sigma / \sqrt{n} \approx 3 \times 10^{-4}$ como máximo.

<!--en:482f8a71-->
::: {.slide title="Tres niveles de abstracción: desde cero → desde cero con objetos → implementación concisa"}

<!--en:8ec5c9f8-->
[Progresión didáctica del capítulo]{.kicker}

<!--en:431354f0-->
- **Funciones independientes:** Tensores `w, b`, funciones `linreg` y `squared_loss` escritas a mano, una pasada hacia atrás implementada a mano y un generador `minibatches` de una sola pasada

<!--en:34d4069e-->
- **Desde cero con objetos (`LinearRegressionScratch`):** El modelo encapsula los tensores y un optimizador `SGD(lr=0.03)` propio en `d2l.Module`. Se entrena con `SyntheticRegressionData` y `d2l.Trainer`.

<!--en:8e0b237b-->
- **Implementación concisa (`LinearRegression`):** Se usan las capas densas, el MSE y el optimizador `SGD(lr=0.015)` integrados en el framework. Se reutilizan `DataModule` y `Trainer` sin cambios.

<!--en:f0188e78-->
::: {.slide title="Repaso de conceptos: cambio de escala de la pérdida, ausencia de sesgo y varias salidas"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:8a6cd163-->
Responder estas tres preguntas para comprobar lo aprendido sobre las convenciones del framework para las capas y las funciones de pérdida.

<!--en:8873dcbc-->
1. **Por qué la pérdida se estabiliza en el doble:** Con el mismo generador de datos sintéticos, ¿por qué la pérdida se estabiliza cerca de $10^{-4}$ en la implementación concisa y cerca de $5 \times 10^{-5}$ en la implementación desde cero?

<!--en:3086bcab-->
2. **Omisión del sesgo (`bias=False`):** Si se desactiva el sesgo en `LinearRegression` para este conjunto de datos ($b^* = 4.2$, características de media cero $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$), ¿en qué valor se estabiliza el MSE de validación?

<!--en:4fd74cfa-->
3. **Escala del MSE con dos salidas:** Si `LinearRegression` predice $2$ salidas en lugar de $1$, el framework calcula el MSE como el promedio de los cuadrados de los $2|\mathcal{B}|$ elementos de la matriz de residuos. ¿Cómo afecta esto al gradiente de cada salida y a la tasa de aprendizaje equivalente?

<!--en:557b98b6-->
**Respuestas:**

<!--en:468759fe-->
1. El MSE del framework se calcula como $\frac{1}{|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$, sin el factor $\frac{1}{2}$ de la implementación desde cero. Por tanto, con los parámetros verdaderos, su valor esperado es $\mathbb{E}[\epsilon^2] = \sigma^2 = (0.01)^2 = 10^{-4}$ en lugar de $\frac{1}{2}\sigma^2 = 5 \times 10^{-5}$.

<!--en:11312eaf-->
2. Como $\mathbb{E}[\mathbf{x}] = \mathbf{0}$, los pesos siguen convergiendo a valores cercanos a $\mathbf{w}^* = (2, -3.4)^\top$. El intercepto $b^* = 4.2$ queda en cada residuo porque el modelo lo omite. Esto eleva el nivel mínimo del MSE a $(b^*)^2 + \sigma^2 = 4.2^2 + 10^{-4} \approx 17.64$.

<!--en:83067e78-->
3. Al dividir por $2|\mathcal{B}|$ en lugar de $|\mathcal{B}|$, el gradiente respecto a los parámetros de cada salida se reduce a la mitad. Por tanto, al duplicar la tasa de aprendizaje hasta $\eta = 0.03$, se recupera el tamaño de paso del modelo de una sola salida.

<!--en:ba43a2dd-->
::: {.slide title="Resumen e ideas clave"}

<!--en:d018528e-->
[Resumen]{.kicker}

<!--en:f6e8f2c0-->
| Componente | Implementación desde cero | Implementación concisa con el framework | Qué se conserva o se deduce |

<!--en:a6b92315-->
| **Modelo y parámetros** | `LinearRegressionScratch` (`self.w`, `self.b`) | `LinearRegression` (capa densa del framework) | Hereda `Module.forward(X) -> self.net(X)` |

<!--en:ddcf88cc-->
| **Función de pérdida** | $\frac{1}{2|\mathcal{B}|}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$ | MSE integrado | Se omite el factor $1/2 \implies$ pérdida y gradiente $2\times$ mayores |

<!--en:8b6518eb-->
| **Optimizador y tamaño de paso** | `SGD` propio con $\eta = 0.03$ | `SGD` integrado con $\eta = 0.015$ | Reducir $\eta$ a la mitad conserva exactamente la actualización de parámetros $-\eta\nabla L$ |

<!--en:91431fa0-->
| **Pérdida mínima debida al ruido y recuperación de parámetros** | Mínimo de $\sigma^2/2 = 5 \times 10^{-5}$ | Mínimo de $\sigma^2 = 10^{-4}$ ($\sqrt{\text{MSE}} = \sigma = 0.01$) | Ambas implementaciones recuperan $(\mathbf{w}^*, b^*)$ con un margen de error de $\sim 3\sigma/\sqrt{n} \approx 10^{-3}$ |
