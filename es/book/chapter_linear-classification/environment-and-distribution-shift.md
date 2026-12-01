<!--en:83fb8e63-->
# Entorno y cambio de distribución

<!--en:54e53241-->
Todas las garantías del apartado anterior (:numref:`chap_classification_generalization`) se basaban en un supuesto implícito. Dábamos por hecho que los datos de despliegue procedían exactamente de la misma distribución que los conjuntos de entrenamiento y de prueba. En la práctica, este supuesto falla continuamente. Se modernizan los escáneres y las cámaras, las oleadas estacionales de gripe alteran la prevalencia de la enfermedad de un día para otro y cambia el habla coloquial de cada región. Peor aún, el despliegue de un modelo puede *por sí solo* hacer que la población cambie de conducta. Supongamos que un banco descubre en sus registros históricos que quienes solicitan un préstamo con zapatos oxford lo devuelven con mayor frecuencia que quienes usan calzado deportivo. El banco despliega entonces un clasificador que aprueba las solicitudes del primer grupo y rechaza las del segundo. En cuestión de semanas, todos los solicitantes acuden al banco con zapatos oxford y la tasa de impago subyacente sigue igual. Es un ejemplo clásico de la *ley de Goodhart*: cuando un indicador estadístico se convierte en un objetivo para la toma de decisiones, pierde validez la correlación que lo hacía útil.

<!--en:ef31390f-->
En esta sección estudiamos cómo detectar y corregir el cambio de distribución (en inglés, distribution shift) entre una *distribución de origen* (en inglés, source distribution) $p_S(\mathbf{x}, y)$, de la que tenemos datos de entrenamiento etiquetados, y una *distribución de destino* (en inglés, target distribution) $p_T(\mathbf{x}, y)$, de la que solo observamos las entradas $\mathbf{x}$ sin etiquetar durante el despliegue. Distinguimos tres tipos clásicos de cambio pasivo según qué factores de la distribución conjunta cambien y cuáles se conserven. Deducimos e implementamos la *corrección del cambio de covariables mediante ponderación por importancia* y la *corrección del cambio de etiquetas mediante la matriz de confusión*. Por último, estudiamos el cambio de concepto y los bucles de retroalimentación.

<!--en:97a1eb6d-->
## Tipos de cambio de distribución

<!--en:5723e1f6-->
Sin *algún* supuesto estructural que relacione $p_S(\mathbf{x}, y)$ con $p_T(\mathbf{x}, y)$, la adaptación a un dominio de destino sin etiquetas es matemáticamente imposible. Supongamos que sigue cumpliéndose $p_T(\mathbf{x}) = p_S(\mathbf{x})$, pero que de un día para otro se intercambian en secreto las etiquetas de gatos y perros ($p_T(y = \textrm{cat} \mid \mathbf{x}) = p_S(y = \textrm{dog} \mid \mathbf{x})$). Ningún algoritmo que solo observe imágenes de destino sin etiquetar podrá detectar el intercambio.

<!--en:0a5eae36-->
Toda distribución conjunta se puede factorizar de dos maneras:

<!--en:de79d1b2-->
En los dos primeros regímenes, una distribución condicional permanece invariante mientras cambia la marginal correspondiente. En el tercero cambia la propia distribución condicional de la etiqueta dada la entrada. Así distinguimos los tres regímenes clásicos de cambio de distribución (:numref:`fig_mdl-clf-shift-types`):

<!--en:47945c8c-->
| Régimen de cambio | Qué cambia | Qué permanece fijo | Contexto causal típico |

<!--en:969d4dfb-->
| **Cambio de covariables** | $p(\mathbf{x})$ | $p(y \mid \mathbf{x})$ | las características $\mathbf{x}$ causan la etiqueta $y$ |

<!--en:a0c7d4b4-->
| **Cambio de etiquetas** | $p(y)$ | $p(\mathbf{x} \mid y)$ | la etiqueta $y$ causa las características $\mathbf{x}$ |

<!--en:beed80f0-->
| **Cambio de concepto** | $p(y \mid \mathbf{x})$ | a menudo, $p(\mathbf{x})$ | la definición de la etiqueta varía con el tiempo o de un lugar a otro |

<!--en:a10b7c61-->
![Tres regímenes de cambio de distribución para una entrada unidimensional $x$ y dos clases. Arriba se muestra la distribución de origen $p_S$ y abajo, la de destino $p_T$. La línea de puntos indica la frontera de decisión óptima. El cambio de covariables desplaza $p(x)$, mientras que $p(y \mid x)$ y la frontera verdadera permanecen fijas. El cambio de etiquetas altera las probabilidades a priori de las clases $p(y)$ y mantiene fija $p(x \mid y)$, por lo que la frontera de Bayes se desplaza hacia la clase menos frecuente. El cambio de concepto altera directamente $p(y \mid x)$.](../img/mdl-clf-shift-types.svg)

<!--en:02b268f9-->
### Cambio de covariables, cambio de etiquetas y cambio de concepto

<!--en:14b9ab62-->
1. **Cambio de covariables ($p(y \mid \mathbf{x})$ invariante):** Este régimen surge de forma natural cuando $\mathbf{x}$ causa $y$. Supongamos que entrenamos un clasificador para distinguir gatos de perros con fotografías reales (:numref:`fig_cat-dog-train`) y lo desplegamos para clasificar dibujos (:numref:`fig_cat-dog-test`). Un gato dibujado sigue siendo un gato ($p(y \mid \mathbf{x})$ no cambia), pero la distribución marginal de las entradas $p(\mathbf{x})$ se ha desplazado a otra región del espacio de píxeles. Aunque la verdadera frontera de Bayes sigue en su sitio, un modelo mal especificado o de capacidad limitada que se ajuste a las fotografías de origen tendrá mayor exactitud donde sea alta la densidad $p_S(\mathbf{x})$ y puede cometer muchos errores donde se concentre la distribución de destino $p_T(\mathbf{x})$.

<!--en:883103e9-->
2. **Cambio de etiquetas ($p(\mathbf{x} \mid y)$ invariante):** Este régimen surge de forma natural cuando $y$ causa $\mathbf{x}$. Por ejemplo, las enfermedades causan síntomas. Durante una epidemia de gripe, la prevalencia $p(y)$ de la enfermedad aumenta con rapidez, mientras que la distribución de los síntomas $p(\mathbf{x} \mid y)$ entre quienes la padecen permanece igual. Por el teorema de Bayes, $p(y \mid \mathbf{x}) \propto p(\mathbf{x} \mid y)\,p(y)$. Por tanto, un cambio en las probabilidades a priori de las clases desplaza la frontera de decisión óptima. Para corregir el cambio de etiquetas basta con estimar $q$ cocientes, uno por clase. En cada uno se divide la probabilidad a priori de la clase en el dominio de destino por la correspondiente en el dominio de origen. Así se evita estimar una razón de densidades en el espacio de alta dimensión de las entradas $\mathbf{x}$.

<!--en:d27cd01c-->
3. **Cambio de concepto (cambia $p(y \mid \mathbf{x})$):** El significado de la propia etiqueta varía de un lugar a otro o con el tiempo. Así ocurre con los nombres que reciben los refrescos en los distintos condados de Estados Unidos (:numref:`fig_popvssoda`), con los criterios diagnósticos que evolucionan y con la intención de compra que varía según la estación.

<!--en:9dd3d137-->
![Fotografías del dominio de origen para entrenar un clasificador que distinga gatos de perros (ilustraciones de Lafeez Hossain / 500px / Getty Images, ilkermetinkursova / iStock / Getty Images Plus, GlobalP / iStock / Getty Images Plus y Musthafa Aboobakuru / 500px / Getty Images).](../img/cat-dog-train.png)

<!--en:8426f49e-->
![Dibujos del dominio de destino en los que el clasificador debe distinguir gatos de perros durante el despliegue (ilustraciones de SIBAS_minich / iStock / Getty Images Plus, Ghrzuzudu / iStock / Getty Images Plus, id-work / DigitalVision Vectors / Getty Images y Yime / iStock / Getty Images Plus).](../img/cat-dog-test.png)

<!--en:77daf79b-->
![Cambio de concepto geográfico. El mapa muestra la palabra más frecuente para una bebida gaseosa azucarada («pop», «soda» o «coke») en cada condado de Estados Unidos (CC-BY: Alan McConchie, PopVsSoda.com).](../img/popvssoda.png)

<!--en:8bbdf031-->
## Corrección del cambio de covariables

<!--en:2dbf84a4-->
### Pesos de importancia

<!--en:7dbd49dc-->
En el despliegue queremos minimizar el *riesgo en el dominio de destino* (en inglés, target risk) $R_T[f] = \mathbb{E}_{(\mathbf{x}, y) \sim p_T}[l(f(\mathbf{x}), y)]$. Supongamos que hay un cambio de covariables ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$) y que el soporte de la distribución de origen cubre el de la distribución de destino ($p_S(\mathbf{x}) > 0$ dondequiera que $p_T(\mathbf{x}) > 0$). En estas condiciones, al multiplicar y dividir por $p_S(\mathbf{x})$, podemos expresar ese riesgo como una esperanza respecto a la distribución de *origen* :cite:`Shimodaira.2000`:

<!--en:7e4604f3-->
donde $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ es el *peso de importancia* (en inglés, importance weight) de la entrada $\mathbf{x}$. Al aproximar la esperanza de la :eqref:`eq_covariate-shift-identity` con los $n$ ejemplos etiquetados de origen, obtenemos la *minimización del riesgo empírico ponderado*:

<!--en:6c77d41e-->
Veamos por qué es indispensable la *superposición de soportes* (en inglés, support overlap), es decir, que $p_S(\mathbf{x}) > 0$ dondequiera que $p_T(\mathbf{x}) > 0$. Supongamos que una empresa médica emergente recoge muestras de sangre de pacientes de edad avanzada que padecen una enfermedad y obtiene las muestras de control exclusivamente de estudiantes universitarios sanos de 20 años. Ninguna reponderación puede aportar controles sanos de edad avanzada allí donde $p_S(\mathbf{x}) = 0$. Incluso cuando los soportes se superponen, los valores extremos de la razón de densidades en la cola derecha (:numref:`fig_mdl-clf-density-ratio`) pueden hacer que unos pocos puntos dominen la suma. Esto reduce drásticamente el *tamaño efectivo de la muestra* (en inglés, effective sample size) $n_{\textrm{eff}} = (\sum_i \beta_i)^2 / \sum_i \beta_i^2$. Al recortar los pesos mediante $\min(\beta_i, c)$, obtenemos un $n_{\textrm{eff}}$ mucho mayor a costa de un pequeño sesgo.

<!--en:9794efd0-->
![Arriba se muestran la densidad de origen $p_S = \mathcal{N}(0, 1)$ y la densidad de destino desplazada $p_T = \mathcal{N}(2, 1)$. Abajo se muestra el peso de importancia resultante $\beta(x_1) = p_T(x_1)/p_S(x_1) = e^{2x_1 - 2}$ en escala logarítmica, con umbral de recorte $c = 5$.](../img/mdl-clf-density-ratio.svg)

<!--en:6d35b765-->
### Estimación de los pesos con un clasificador de dominio

<!--en:35625807-->
¿Cómo podemos estimar $\beta(\mathbf{x}) = p_T(\mathbf{x}) / p_S(\mathbf{x})$ sin estimar por separado las densidades $p_S$ y $p_T$ en un espacio de alta dimensión? Reunimos las $n$ entradas de origen (con etiqueta de dominio $z = 0$) y las $m$ entradas de destino sin etiquetar (con etiqueta de dominio $z = 1$). Con estos datos entrenamos por regresión logística binaria un *clasificador de dominio* (en inglés, domain classifier) $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$ con logit $h(\mathbf{x})$. Por el teorema de Bayes,

<!--en:c38897ee-->
Podemos omitir el factor constante $n/m$ porque cambia la escala de la función objetivo sin alterar su minimizador. Así, ponderamos cada ejemplo de origen por $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ (o por $\min(\exp(h(\mathbf{x}^{(i)})), c)$).

<!--en:d96af1fd-->
El clasificador de dominio también sirve para detectar si hay algún cambio que corregir. Si $p_T(\mathbf{x}) = p_S(\mathbf{x})$, nada distingue las entradas de origen de las de destino. Con entradas de ambos dominios que no se usaron para entrenarlo, el clasificador solo acierta al nivel del azar ($1/2$ cuando $n = m$). Por tanto, una exactitud claramente superior a ese nivel indica que la distribución de las entradas ha cambiado. Esta comprobación se conoce como *prueba de dos muestras con un clasificador* (en inglés, classifier two-sample test) :cite:`Lopez-Paz.Oquab.2017`. Para detectar un cambio de etiquetas hay una comprobación aún menos costosa. Aplicamos el clasificador desplegado a las entradas de destino sin etiquetar y comparamos la frecuencia con que predice cada clase con la frecuencia correspondiente en los datos de validación de origen. Conviene vigilar ambos indicadores durante el despliegue, ya que para corregir un cambio primero hay que detectarlo.

<!--en:d6423074-->
### Un ejemplo bidimensional

<!--en:75ff9b02-->
Veamos cómo mejora un clasificador lineal al reponderar los ejemplos con un clasificador de dominio. Consideremos un problema en 2D donde $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$, $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$ y la etiqueta verdadera es $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$. Como la frontera verdadera es una parábola que se abre hacia arriba, la mejor frontera lineal cerca de $(0, 0)$ es casi horizontal y clasifica mal muchos puntos cerca de $(2, 0)$. Generamos $n = 1{,}000$ puntos de origen y $1{,}000$ puntos de destino. Ajustamos el clasificador de dominio logístico $h(\mathbf{x})$ para estimar $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ y comparamos la regresión logística sin ponderación, con pesos de importancia y con pesos de importancia recortados ($c = 5$):

<!--en:acd3485d-->
El único método de aprendizaje que necesitamos es la regresión logística ponderada, que entrenamos mediante descenso de gradiente. Como vimos en la :numref:`subsec_softmax_and_derivatives`, el gradiente de la entropía cruzada respecto al logit es el residuo $\sigma(\mathbf{w}^\top \mathbf{x} + b) - y$. Por tanto, ponderar el ejemplo $i$ por $\beta_i$ equivale a multiplicar su residuo por $\beta_i$.

<!--en:0bc3bb7a-->
Primero reunimos `X_src` (etiqueta de dominio $z = 0$) y `X_tgt` ($z = 1$) para entrenar el clasificador de dominio `(w_h, b_h)` con `fit_logreg`. Comparamos el logit aprendido $h(\mathbf{x})$ con la expresión analítica del logaritmo de la razón de densidades gaussianas, $2x_1 - 2$. Examinamos los pesos de importancia `beta` que se obtienen para los ejemplos de origen y el tamaño efectivo de la muestra `ess`. En las últimas líneas extraemos nuevas entradas de origen y de destino y medimos con qué frecuencia el clasificador de dominio las distingue correctamente:

<!--en:48c2ce96-->
Con entradas nuevas, el clasificador de dominio distingue el origen del destino con una exactitud de aproximadamente $0.84$, frente a $0.50$ por azar. Por tanto, este cambio es fácil de detectar. Ningún clasificador puede lograr una exactitud mayor en este problema. Las dos distribuciones gaussianas solo difieren en la media de $x_1$. La regla óptima es $x_1 > 1$ y acierta con probabilidad $\Phi(1) \approx 0.84$, donde $\Phi$ es la función de distribución acumulada de la normal estándar.

<!--en:5a179b8b-->
A continuación usamos `fit_logreg` para entrenar tres clasificadores con los datos etiquetados de origen `(X_src, y_src)`. El primero se entrena sin ponderación (`'unweighted'`), el segundo con los pesos de importancia sin modificar (`'weighted'`) y el tercero con pesos recortados (`'clipped'`) a un máximo de $5$. Evaluamos la exactitud de cada clasificador en `X_tgt` y `X_src`:

<!--en:4fdaaa71-->
Para ver por qué la reponderación ayuda tanto, representamos las nubes de puntos de destino y de origen, con el área de cada marcador de origen proporcional a su peso `beta`. En la misma gráfica trazamos la parábola verdadera $x_2 = \frac{1}{2}x_1^2 - 1$ y las fronteras de decisión lineales de los modelos `'unweighted'` y `'weighted'`:

<!--en:4f073357-->
En la nube de destino desplazada, la exactitud del modelo entrenado sin ponderación apenas se sitúa entre el $\sim 50\%$ y el $60\%$. Incluso predecir siempre la clase mayoritaria da mejor resultado (una exactitud del $\sim 70\%$). En cambio, la reponderación por importancia inclina la frontera de decisión lineal de modo que sigue la rama derecha de la parábola. Así, la exactitud en el dominio de destino sube al $\sim 95\%$ con *cero* etiquetas de destino.

<!--en:e87f632d-->
Sería un error concluir que siempre debemos reponderar los ejemplos cuando hay un cambio de covariables. Aquí la reponderación ayudó porque una recta no puede seguir una parábola. El modelo está mal especificado y tiene que elegir en qué región lograr mayor exactitud. Si el modelo es lo bastante flexible para ajustarse a $p(y \mid \mathbf{x})$ dondequiera que haya datos de origen, la reponderación no aporta nada, pues la función objetivo ponderada y la no ponderada tienen el mismo minimizador :cite:`Shimodaira.2000`. Las redes profundas se acercan a este régimen. Cuando alcanzan una pérdida de entrenamiento baja, el efecto de los pesos de importancia se atenúa :cite:`Byrd.Lipton.2019`. En WILDS, una colección de cambios de distribución observados en la práctica, los métodos diseñados para esos cambios rara vez superan la minimización del riesgo empírico convencional :cite:`Koh.Sagawa.Marklund.ea.2021`. En la práctica, el cambio de covariables se aborda sobre todo mediante el entrenamiento con datos más variados y el ajuste fino (en inglés, fine-tuning) con unos pocos ejemplos etiquetados de destino.

<!--en:7021f174-->
## Corrección del cambio de etiquetas

<!--en:019d54c4-->
Cuando hay un cambio de etiquetas, se mantiene la igualdad $p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$, pero cambian las proporciones de las clases ($p_T(y) \neq p_S(y)$). La misma identidad de ponderación por importancia asigna a cada ejemplo de origen de clase $y$ un peso igual a la razón entre las probabilidades a priori de esa clase, $\beta(y) = p_T(y) / p_S(y)$. Como conocemos $p_S(y)$ a partir de las etiquetas de entrenamiento, solo queda estimar las proporciones de las clases en el dominio de destino, $\mathbf{p}_T \in \mathbb{R}^q$, a partir de datos de destino *sin etiquetar*.

<!--en:b0619740-->
### Estimación de las proporciones de las clases en el dominio de destino mediante la matriz de confusión

<!--en:4b05189b-->
Sea $\mathbf{C} \in \mathbb{R}^{q \times q}$ la matriz de confusión del clasificador de origen, normalizada por columnas como en la :numref:`sec_softmax_scratch`. Estimamos sus elementos $C_{ij} = P_S(\hat{c} = i \mid y = j)$ con datos de validación etiquetados del dominio de origen. Cada columna corresponde a una clase real. El denominador es el número de ejemplos de esa clase y el numerador cuenta cuántos reciben la predicción indicada por la fila. Como $\hat{c}$ depende solo de $\mathbf{x}$ y la distribución $p(\mathbf{x} \mid y)$ permanece invariante ante un cambio de etiquetas, la igualdad $P_T(\hat{c} = i \mid y = j) = C_{ij}$ también se cumple en el dominio de destino. Por la ley de la probabilidad total, el vector $\boldsymbol{\mu} \in \mathbb{R}^q$ de frecuencias con que se predice cada clase para las entradas de destino sin etiquetar satisface la siguiente igualdad :cite:`Saerens.Latinne.Decaestecker.2002,Lipton.Wang.Smola.2018`

<!--en:46921c63-->
La matriz $\mathbf{C}$ es invertible si el clasificador acierta en más de la mitad de los ejemplos de cada clase ($C_{jj} > 1/2$, véase el ejercicio :exref:`ex_environment-and-distribution-shift-label-shift-system`). Siempre que la matriz sea invertible, podemos resolver el sistema lineal de $q \times q$ y obtener las proporciones de las clases en el dominio de destino, $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$, sin una sola etiqueta de destino. Supongamos además que las probabilidades predichas por el clasificador de origen se aproximan a la distribución a posteriori de origen $p_S(y \mid \mathbf{x})$. Este requisito es más exigente que la calibración de la clase predicha de la :numref:`sec_classification`. En ese caso, la regla de Bayes permite adaptar las predicciones al dominio de destino de inmediato y sin reentrenar el modelo. Basta con sumar al logit de cada clase el logaritmo de la razón entre sus probabilidades a priori de destino y de origen, $\log(\hat{p}_T(y) / p_S(y))$.

<!--en:26d47f84-->
Probemos en Fashion-MNIST la inversión de la matriz de confusión y el ajuste de los logits con la regla de Bayes. Primero entrenamos `d2l.SoftmaxRegression` con la partición de entrenamiento equilibrada. Para los datos de validación, recopilamos los logits `O`, las etiquetas `y` y las clases predichas `pred = O.argmax(axis=1)`:

<!--en:6604117c-->
A continuación, dividimos al azar los $10{,}000$ ejemplos de validación en dos grupos. Reservamos $5{,}000$ imágenes para el conjunto de validación de origen `src`, con el que estimamos la matriz de confusión `C` de $10 \times 10$, normalizada por columnas. De las imágenes restantes, agrupadas en `pool`, extraemos un conjunto de destino `tgt` con clases desequilibradas. Aproximadamente el $50\%$ de las prendas son camisas ($400$ camisas y $45$ prendas de cada una de las demás clases). Luego resolvemos el sistema con `p_hat = np.linalg.solve(C, mu)` a partir de las frecuencias `mu` con que el clasificador predice cada clase en las imágenes de destino sin etiquetar:

<!--en:3840b3cf-->
Por último, adaptamos las predicciones del clasificador a la distribución de destino estimada. Para cada clase, calculamos el logaritmo de la razón entre su probabilidad a priori estimada en el dominio de destino y su probabilidad a priori en el de origen con `log_w = np.log(np.maximum(p_hat, 1e-6) / 0.1)`. Sumamos estos valores a los logits de destino `O[tgt]` y comparamos la exactitud en el dominio de destino antes y después del ajuste:

<!--en:189e12b9-->
El clasificador sin ajustar predice «camisa» solo para una proporción de las imágenes de destino que oscila entre el $\sim 20\%$ y el $40\%$, pues confunde otras camisas con prendas similares que cubren el torso. Aun así, $\mathbf{C}^{-1}\boldsymbol{\mu}$ corrige el efecto de esa confusión y da una proporción estimada de camisas cercana al valor real (aproximadamente $0.50$). El error suele ser de unas pocas centésimas, aunque en ocasiones llega casi a una décima. Al sumar $\log(\hat{\mathbf{p}}_T / 0.1)$ a los logits, la exactitud en el dominio de destino aumenta aproximadamente entre 5 y 15 puntos porcentuales sin usar etiquetas de destino ni dar un solo paso de gradiente.

<!--en:2bef31d8-->
## Cambio de concepto y retroalimentación

<!--en:d7ef2ea8-->
Cuando el *cambio de concepto* altera la propia distribución $p(y \mid \mathbf{x})$, las etiquetas históricas quedan obsoletas. Ninguna reponderación por importancia de los datos antiguos permite aprender la nueva regla de etiquetado. Es indispensable hacer un seguimiento continuo del modelo con un pequeño flujo de ejemplos recién etiquetados. Además, hay que aplicar periódicamente un ajuste fino (en inglés, fine-tuning) o reentrenar el modelo.

<!--en:a75b302b-->
Se necesita aún más cuidado cuando las predicciones de un modelo desencadenan *acciones que modifican los futuros datos de entrenamiento*. Así surgen la *predicción performativa* (en inglés, performative prediction) y los *bucles de retroalimentación* (en inglés, feedback loops). En la vigilancia policial predictiva (:numref:`fig_mdl-clf-feedback-loop`), enviar más patrullas a los barrios donde se prevé mayor delincuencia hace que allí se registren más incidentes. Si usamos esos registros sesgados de detenciones en la siguiente ronda de entrenamiento, reforzamos la predicción inicial en un bucle que se amplifica sin control. Para romper o auditar estos bucles, se requiere exploración aleatorizada o una recopilación independiente de datos. Así pasamos del aprendizaje supervisado pasivo al *aprendizaje por refuerzo* (en inglés, reinforcement learning) (:numref:`chap_reinforcement_learning`).

<!--en:d7b0ea77-->
![Bucle de retroalimentación que se amplifica sin control en la vigilancia policial predictiva. Las predicciones del modelo guían la asignación de patrullas, la presencia de patrullas determina dónde se observan incidentes y los incidentes registrados forman el siguiente conjunto de datos de entrenamiento.](../img/mdl-clf-feedback-loop.svg)

<!--en:30ac03ff-->
## Resumen

<!--en:40d9f9d1-->
Para adaptar un modelo a un entorno de despliegue sin etiquetas, es indispensable que alguna propiedad estructural se mantenga entre la distribución de origen $p_S(\mathbf{x}, y)$ y la de destino $p_T(\mathbf{x}, y)$. Al factorizar estas distribuciones, distinguimos el cambio de covariables ($p(y \mid \mathbf{x})$ permanece fija mientras varía $p(\mathbf{x})$), el cambio de etiquetas ($p(\mathbf{x} \mid y)$ permanece fija mientras varía $p(y)$) y el cambio de concepto (varía $p(y \mid \mathbf{x})$). Ante un cambio de covariables con superposición de soportes, ponderar las pérdidas de origen por $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x}) \propto \exp(h(\mathbf{x}))$ permite ajustar los modelos mal especificados al riesgo en el dominio de destino. Estimamos esos pesos con un clasificador de dominio logístico que distingue las entradas de origen de las entradas de destino sin etiquetar. Ante un cambio de etiquetas, invertimos la matriz de confusión de origen mediante $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ para recuperar las proporciones de las clases a partir de las predicciones sobre datos de destino sin etiquetar. Después adaptamos los logits calibrados directamente al sumarles $\log(\hat{\mathbf{p}}_T/\mathbf{p}_S)$. Cuando el cambio de concepto o los bucles de retroalimentación provocados por las decisiones alteran el propio entorno, la reponderación pasiva resulta insuficiente. Los sistemas desplegados necesitan nuevas etiquetas de destino y exploración independiente.

<!--en:2294243a-->
## Ejercicios

<!--en:efe39533-->
1. **Falta de soporte.** Suponga que hay un cambio de covariables y que $p_S(\mathbf{x}) = 0$ en una región $\mathcal{A}$ del espacio de entradas con probabilidad $\pi > 0$ en el dominio de destino. Suponga también que $p_S(\mathbf{x}) > 0$ en el resto del espacio. Defina $\beta(\mathbf{x}) = p_T(\mathbf{x})/p_S(\mathbf{x})$ fuera de $\mathcal{A}$.
    1. Demuestre que el riesgo ponderado en el dominio de origen $\mathbb{E}_{(\mathbf{x}, y) \sim p_S}[\beta(\mathbf{x})\, l(f(\mathbf{x}), y)]$ es igual al riesgo en el dominio de destino una vez excluida la contribución de $\mathcal{A}$. Exprese el término que falta como el producto de $\pi$ por una esperanza condicional.
    1. Explique por qué ninguna elección de pesos para los ejemplos de origen permite recuperar el término que falta. Construya dos modelos que coincidan fuera de $\mathcal{A}$ y tengan el mismo riesgo ponderado en el dominio de origen, pero riesgos distintos en el dominio de destino.

<!--en:56d1269d-->
1. [code] **Cuándo falla la reponderación.** El código de la :numref:`subsec_covariate-shift-correction` (`fit_logreg`, `X_src`, `X_tgt`, `label`) sitúa la media de la distribución de destino en $(2, 0)$. Haga un barrido de valores de la media de destino $(s, 0)$ para $s \in \{0, 0.5, 1, 2, 3, 4, 6\}$. Mantenga fijos $n = 1000$ y la regla de etiquetado.
    1. Para cada $s$, indique la exactitud del clasificador de dominio $h$ en un conjunto reservado que reúna datos de ambos dominios. Explique qué indica el aumento de la exactitud con $s$ sobre la facilidad para detectar el cambio.
    1. Para cada $s$, registre la exactitud en el dominio de destino de los modelos sin pesos, con pesos de importancia y con pesos recortados ($c = 5$). Registre también la exactitud que se obtiene al predecir siempre la clase más frecuente del dominio de destino. Explique por qué la exactitud en ese dominio, por sí sola, no permite determinar si la reponderación funcionó para valores grandes de $s$.
   :exlabel:`ex_environment-and-distribution-shift-when-reweighting-fails`

<!--en:0c928452-->
1. **El sistema lineal del cambio de etiquetas.** Sea $\mathbf{C}$ la matriz de confusión normalizada por columnas de la :eqref:`eq_label-shift-system`.
    1. Demuestre que $\mathbf{C}$ es invertible siempre que $C_{jj} > \frac{1}{2}$ para cada clase $j$. Como pista, suponga que $\mathbf{v}^\top \mathbf{C} = \mathbf{0}$ para algún $\mathbf{v} \neq \mathbf{0}$. Examine la columna $j$ para la cual $|v_j|$ es máximo y use que los elementos de esa columna suman 1.
    1. Dé un ejemplo de un clasificador para el cual $\mathbf{C}$ sea singular y describa qué información puede aportar aún $\boldsymbol{\mu}$ sobre $\mathbf{p}_T$ en ese caso.
    1. Para dos clases, demuestre que un error $\delta$ en la proporción $\mu_1$ de predicciones positivas modifica la proporción estimada de casos positivos en $\delta/(C_{11} - C_{10})$. Utilice el error estándar $\sqrt{\mu_1 (1 - \mu_1)/m}$ de una proporción estimada a partir de $m$ entradas de destino. Calcule cuántas entradas de destino se necesitan en el ejemplo de la prueba de detección para estimar la proporción de pacientes enfermos con un error estándar de 0.01. Repita el cálculo en la misma población para una prueba con menor capacidad de discriminación, con $C_{11} = 0.6$ y $C_{10} = 0.4$.
   :exlabel:`ex_environment-and-distribution-shift-label-shift-system`

<!--en:1b4b48e6-->
1. [code] **Pesos aprendidos frente a pesos verdaderos.** ● Reutilice el barrido de valores del ejercicio :exref:`ex_environment-and-distribution-shift-when-reweighting-fails` para las medias de destino $(s, 0)$.
    1. Deduzca el logaritmo de la razón de densidades verdadera $\log(p_T(\mathbf{x})/p_S(\mathbf{x}))$ en función de $s$ y compárelo con el logit aprendido $h$ para cada $s$. Explique cómo puede el clasificador de dominio alcanzar una exactitud alta para valores grandes de $s$ aunque $h$ diste mucho del logaritmo de la razón verdadera.
    1. Demuestre que, bajo la distribución de origen, los pesos verdaderos satisfacen $\mathbb{E}[\beta(\mathbf{x})] = 1$ y $\mathbb{E}[\beta(\mathbf{x})^2] = e^{s^2}$. Por tanto, para valores grandes de $n$, el tamaño efectivo de la muestra es aproximadamente $n e^{-s^2}$. Evalúe esta expresión para $n = 1000$ y $s = 1, 2, 3$.
    1. Para cada $s$, calcule el tamaño efectivo de la muestra de origen observada tanto con los pesos verdaderos como con los aprendidos. Explique por qué, para $s = 2$, el valor muestral suele ser mucho mayor que $1000\, e^{-4} \approx 18$. ¿Qué implica esto al evaluar la fiabilidad de un ajuste reponderado a partir de la muestra por sí sola? ¿Basta con recortar los pesos en $c = 5$ para subsanar la escasez de datos?
   :exlabel:`ex_environment-and-distribution-shift-learned-true-weights`

<!--en:1ddf9dad-->
1. **Supuestos sobre el cambio de distribución a partir de datos sin etiquetar.** ● En un dominio de origen con dos clases, $p_S(y = 1) = p_S(y = 0) = \frac{1}{2}$ y la entrada escalar satisface $x \mid y = 1 \sim \mathcal{N}(1, 1)$ y $x \mid y = 0 \sim \mathcal{N}(-1, 1)$. Por tanto, $p_S(y = 1 \mid x) = 1/(1 + \exp(-2x))$. Las entradas de destino sin etiquetar siguen la distribución de mezcla

   $$p_T(x) = 0.8\, \mathcal{N}(x; 1, 1) + 0.2\, \mathcal{N}(x; -1, 1).$$

    1. Suponga que hay un cambio de etiquetas. Indique $p_T(y = 1)$ y el umbral de $x$ del clasificador óptimo de Bayes en el dominio de destino.
    1. Suponga ahora que hay un cambio de covariables con la misma $p_T(x)$. Calcule numéricamente $p_T(y = 1)$ e indique el umbral óptimo de Bayes.
    1. Utilice los resultados para explicar por qué ningún estadístico de la muestra de destino sin etiquetar permite determinar cuál de las dos correcciones de esta sección corresponde aplicar.

<!--en:df536fb8-->
[Discusiones](https://d2l.discourse.group/t/105)

<!--en:2b5f0b30-->
Entorno y cambio de distribución: cambios de covariables, de etiquetas y de concepto<br>**factorizaciones de la distribución conjunta · cambio de covariables · ponderación por importancia mediante la razón de densidades · clasificador de dominio · corrección del cambio de etiquetas por inversión de la matriz de confusión · bucles de retroalimentación**

<!--en:2dfa0987-->
::: {.slide title="Cuando la exactitud es alta en las pruebas y cae al desplegar el modelo"}

<!--en:94f4a38d-->
[La brecha entre la prueba y el despliegue]{.kicker}

<!--en:a0f00715-->
Todas las garantías estadísticas de §{chap_classification_generalization} suponían que los datos de despliegue procedían exactamente de la misma distribución $p_S(\mathbf{x}, y)$ que las particiones de entrenamiento y prueba. En la práctica, las distribuciones de despliegue $p_T(\mathbf{x}, y)$ cambian continuamente:

<!--en:a0c9122d-->
- **Cambios pasivos y activos:** Se modernizan las cámaras y los escáneres de los hospitales, cambia el tipo de imagen (fotografías $\to$ dibujos) y las epidemias estacionales alteran la prevalencia de una enfermedad de un día para otro. Las personas adaptan su conducta de forma estratégica a las reglas de decisión en uso (*ley de Goodhart*: si se conceden préstamos a quienes llevan zapatos oxford, los solicitantes cambian de calzado sin que disminuya el riesgo de impago).

<!--en:cb8fed40-->
::: {.slide title="Por qué la adaptación sin etiquetas requiere supuestos de invariancia"}

<!--en:09e25449-->
[Imposibilidad de la transferencia sin supuestos]{.kicker}

<!--en:d69db0cf-->
En el despliegue se observan ejemplos etiquetados **de origen** $\{(\mathbf{x}^{(i)}, y^{(i)})\}_{i=1}^n \sim p_S(\mathbf{x}, y)$ y entradas **de destino sin etiquetar** $\{\tilde{\mathbf{x}}^{(j)}\}_{j=1}^m \sim p_T(\mathbf{x})$:

<!--en:7899ced6-->
- **Contraejemplo de intercambio deliberado de etiquetas:** Suponer que $p_T(\mathbf{x}) = p_S(\mathbf{x})$ y que, para las mismas entradas, las etiquetas se intercambian de un día para otro sin que se advierta el cambio ($p_T(y = \text{cat} \mid \mathbf{x}) = p_S(y = \text{dog} \mid \mathbf{x})$).

<!--en:3d84c082-->
- **Falta de identificabilidad a partir de entradas sin etiquetar:** Como $p_T(\mathbf{x}) = p_S(\mathbf{x})$, ninguna prueba que use solo entradas de destino sin etiquetar puede detectar el intercambio (exactitud del $100\%$ en origen $\to 0\%$ en destino).

<!--en:e43a2351-->
::: {.slide title="Dos factorizaciones definen tres tipos de cambio"}

<!--en:7405723d-->
[Taxonomía de los cambios de distribución]{.kicker}

<!--en:6a97d696-->
Toda distribución conjunta $p(\mathbf{x}, y)$ admite dos factorizaciones, una para cada posible sentido de la relación causal:

<!--en:a3d5fbba-->
- **Cambio de covariables ($\mathbf{x} \to y$):** $p(\mathbf{x})$ cambia mientras $p(y \mid \mathbf{x})$ permanece invariante (p. ej., fotografías $\to$ dibujos).

<!--en:9bb1fb78-->
- **Cambio de etiquetas ($y \to \mathbf{x}$):** $p(y)$ cambia mientras $p(\mathbf{x} \mid y)$ permanece invariante (p. ej., un aumento de casos de gripe en invierno).

<!--en:9cd2161c-->
- **Cambio de concepto:** La propia regla condicional $p(y \mid \mathbf{x})$ varía según el lugar o la época («soda» frente a «pop»).

<!--en:bc394a6a-->
::: {.slide title="Comparación geométrica de los tres tipos de cambio"}

<!--en:08a4baa3-->
[Densidades de entrada en 1D y fronteras óptimas de Bayes]{.kicker}

<!--en:909db329-->
Las densidades conjuntas $p(x, y)$ corresponden al origen (arriba) y al destino (abajo). La línea de puntos indica la frontera óptima de Bayes:

<!--en:96f65616-->
- **Cambio de covariables (izquierda):** $p(x)$ se desplaza hacia la derecha mientras $p(y \mid x)$ y la frontera de Bayes permanecen fijas. Aun así, un modelo mal especificado que se ajusta donde $p_S(x)$ es alta puede fallar donde se concentra $p_T(x)$.

<!--en:c3af0068-->
- **Cambio de etiquetas (centro) y cambio de concepto (derecha):** Al variar $p(y)$, la frontera se desplaza hacia la clase menos frecuente porque $p(y \mid x) \propto p(x \mid y)p(y)$. El cambio de concepto altera directamente $p(y \mid x)$.

<!--en:b12f28a4-->
::: {.slide title="Comparación detallada del cambio de covariables y el cambio de etiquetas"}

<!--en:4f8a2437-->
[Por qué los modelos mal especificados necesitan reponderación]{.kicker}

<!--en:28d2d95a-->
- **Cambio de covariables ($p(y \mid \mathbf{x})$ invariante):** Si $\mathcal{F}$ contuviera la verdadera distribución $p(y \mid \mathbf{x})$, el ajuste con infinitos datos de origen sería óptimo en todas partes. Un modelo de capacidad limitada (una recta para una frontera curva) pierde exactitud en las regiones donde la densidad $p_S(\mathbf{x})$ es baja.

<!--en:62049350-->
- **Cambio de etiquetas ($p(\mathbf{x} \mid y)$ invariante):** Para la adaptación bastan las **$q$ proporciones de las clases** $p_T(y)$ en el dominio de destino. No se necesita una razón de densidades en $\mathbb{R}^d$.

<!--en:ff172ae8-->
::: {.slide title="Cambio de concepto por variación de la regla de etiquetado"}

<!--en:cb46dc40-->
[Variación geográfica y temporal de la regla de etiquetado]{.kicker}

<!--en:2a51ddf3-->
- **Cambio de significado de las etiquetas:** En el cambio de concepto varía la propia distribución condicional $p(y \mid \mathbf{x})$. En Estados Unidos, las mismas características de un producto o la misma descripción de una bebida reciben etiquetas distintas según la región: `"pop"` en el Medio Oeste, `"soda"` en el noreste y `"coke"` en el sur.

<!--en:6453997c-->
- **Por qué las entradas sin etiquetar no bastan para corregir el cambio de concepto:** Cuando $p(y \mid \mathbf{x})$ varía sin que cambie $p(\mathbf{x})$, las etiquetas históricas quedan obsoletas. Para adaptar el modelo se necesita un flujo pequeño pero continuo de etiquetas nuevas del dominio de destino y se debe aplicar un ajuste fino o reentrenar el modelo de forma continua.

<!--en:8a275c23-->
::: {.slide title="Ponderación por importancia ante un cambio de covariables"}

<!--en:a81010f9-->
[Adaptación del entrenamiento en el dominio de origen al riesgo en el dominio de destino]{.kicker}

<!--en:ef9f61c4-->
Si hay un cambio de covariables ($p_T(y \mid \mathbf{x}) = p_S(y \mid \mathbf{x}) = p(y \mid \mathbf{x})$) y el soporte de origen cubre el de destino ($p_S(\mathbf{x}) > 0$ dondequiera que $p_T(\mathbf{x}) > 0$), el riesgo en el dominio de destino se puede expresar como una esperanza ponderada respecto a $p_S$ (Shimodaira, 2000):

<!--en:c25c175a-->
- **Minimización del riesgo empírico ponderado (ERM):** Con $n$ ejemplos etiquetados del dominio de origen, minimizar $\frac{1}{n}\sum_{i=1}^n \beta_i\,l(f(\mathbf{x}^{(i)}), y^{(i)})$.

<!--en:792928be-->
::: {.slide title="Superposición de soportes, pesos extremos en la cola derecha y recorte de pesos"}

<!--en:f868944a-->
[Varianza y tamaño efectivo de la muestra]{.kicker}

<!--en:8cbc7d28-->
La ponderación por importancia presenta dos riesgos estadísticos fundamentales:

<!--en:6fff7f6c-->
- **Falta de soporte ($p_S(\mathbf{x}) = 0$ donde $p_T(\mathbf{x}) > 0$):** Si el grupo de control de origen solo incluye personas de 20 años y los pacientes del dominio de destino tienen 70 años, el peso $\beta(\mathbf{x})$ no está definido para esos pacientes. Ninguna reponderación de los datos de personas de 20 años puede producir datos de personas de 70 años.

<!--en:3471f16d-->
- **Pesos extremos y tamaño efectivo de la muestra ($n_{\text{eff}}$):** Para $p_S = \mathcal{N}(0,1)$ y $p_T = \mathcal{N}(2,1)$, el peso $\beta(x_1) = e^{2x_1 - 2}$ alcanza aproximadamente $55$ cuando $x_1 = 3$. Estos pesos reducen drásticamente el tamaño efectivo de la muestra:
  $$n_{\mathrm{eff}} = \frac{\big(\sum_{i=1}^n \beta_i\big)^2}{\sum_{i=1}^n \beta_i^2} \ll n$$

<!--en:e438db2a-->
- **Recorte de pesos:** El recorte $\tilde{\beta}_i = \min(\beta_i, c)$ (p. ej., con $c = 5$) introduce un pequeño sesgo a cambio de una gran reducción de la varianza.

<!--en:136979a0-->
::: {.slide title="Estimación de razones de densidades con un clasificador de dominio"}

<!--en:93c25ad8-->
[Cómo evitar la estimación de densidades en muchas dimensiones]{.kicker}

<!--en:b5d2e64d-->
En vez de estimar $p_S(\mathbf{x})$ y $p_T(\mathbf{x})$ por separado en $\mathbb{R}^d$, reunir $n$ entradas de origen ($z = 0$) y $m$ entradas de destino sin etiquetar ($z = 1$) y entrenar un **clasificador de dominio** logístico $P(z = 1 \mid \mathbf{x}) = \sigma(h(\mathbf{x}))$:

<!--en:28df1aa0-->
- **Fórmula directa para la razón de densidades:** $\beta(\mathbf{x}) = \frac{n}{m}\exp(h(\mathbf{x})) \propto \exp(h(\mathbf{x}))$, sin necesidad de **ninguna etiqueta de destino**.

<!--en:e65227a4-->
::: {.slide title="Planteamiento del benchmark de cambio de covariables en 2D"}

<!--en:a50ab8b3-->
[Frontera verdadera parabólica con una distribución gaussiana desplazada]{.kicker}

<!--en:b65ccb42-->
Se toman como distribuciones de origen y de destino $p_S = \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$ y $p_T = \mathcal{N}((2, 0)^\top, \mathbf{I}_2)$. En ambos dominios rige la misma regla verdadera de etiquetado $y = \mathbf{1}(x_2 > \frac{1}{2}x_1^2 - 1)$:

<!--en:573e3f4a-->
::: {.slide title="Entrenamiento del clasificador de dominio y estimación de los pesos de importancia"}

<!--en:a50ab8b3-2-->
[Frontera verdadera parabólica con una distribución gaussiana desplazada]{.kicker}

<!--en:748d079d-->
Se combinan `X_src` ($z = 0$) y `X_tgt` ($z = 1$) para entrenar el clasificador de dominio. Su logit $h(\mathbf{x})$ estima el logaritmo de la razón de densidades. A partir de él se calculan los pesos de importancia de los ejemplos de origen $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ y el tamaño efectivo de la muestra ponderada:

<!--en:729b2237-->
::: {.slide title="Recuperación del logaritmo de la razón de densidades con el clasificador de dominio"}

<!--en:a50ab8b3-3-->
[Frontera verdadera parabólica con una distribución gaussiana desplazada]{.kicker}

<!--en:3bca8e64-->
- **Logaritmo de la razón de densidades y recorte de pesos:** El logit aprendido $h(\mathbf{x}) \approx 2x_1 - 2$ concuerda con $\log(p_T/p_S)$. Al recortar los pesos para que $\beta_i \le 5$, aumenta $n_{\mathrm{eff}}$ hasta $\sim 200$.

<!--en:a8f9c840-->
- **Cambio detectado:** La exactitud del clasificador de dominio en datos reservados ($\approx 0.84$) coincide con el máximo de Bayes, $\Phi(1) \approx 0.84$ (frente a $0.50$ por azar).

<!--en:fd881cc7-->
::: {.slide title="Regresión logística ponderada por importancia"}

<!--en:871ff5c1-->
[Minimización del riesgo empírico sin pesos, con pesos de importancia o con pesos recortados]{.kicker}

<!--en:71c34a45-->
Ponderar el residuo que aporta cada ejemplo de origen al gradiente por $\beta_i = \exp(h(\mathbf{x}^{(i)}))$ dentro de `fit_logreg`:

<!--en:8501e968-->
::: {.slide title="Mayor exactitud en el dominio de destino con regresión logística ponderada"}

<!--en:871ff5c1-2-->
[Minimización del riesgo empírico sin pesos, con pesos de importancia o con pesos recortados]{.kicker}

<!--en:7de4b298-->
Con la reponderación, la exactitud en el dominio de destino pasa del intervalo $\sim 50\%$-$60\%$ al $\sim 95\%$ sin usar una sola etiqueta de destino:

<!--en:5beb1ee8-->
::: {.slide title="Cómo inclinan los pesos de importancia la frontera de decisión lineal"}

<!--en:cf7f8ecb-->
[Efecto geométrico de la corrección del cambio de covariables]{.kicker}

<!--en:5a38eb1c-->
La gráfica muestra la nube de origen (área de cada círculo $\propto \beta_i$), la nube de destino desplazada (naranja) y las fronteras lineales ajustadas. Así se explica el aumento de entre $35$ y $45$ puntos porcentuales en la exactitud:

<!--en:884d1431-->
- **Frontera lineal sin ponderación (verde):** Cerca de $(0, 0)$, la recta se ajusta a la parte inferior de la parábola y es casi horizontal ($x_2 \approx -0.6$). Clasifica mal casi la mitad de los puntos de la nube de destino en torno a $(2, 0)$.

<!--en:7b67bb2b-->
- **Frontera con ponderación por importancia (roja):** El ajuste da menos peso a los puntos en la zona $x_1 \le 0$ y más a los puntos de origen de la cola derecha ($x_1 > 1$). Así, la recta se inclina y sigue de cerca la rama derecha de la parábola, donde se concentran los datos de destino.

<!--en:4968e2d5-->
::: {.slide title="Corrección del cambio de etiquetas mediante la matriz de confusión"}

<!--en:3ff023dc-->
[Estimación del cambio de distribución mediante caja negra (BBSE / Saerens et al.)]{.kicker}

<!--en:1a9a84b4-->
Si hay **cambio de etiquetas** ($p_T(\mathbf{x} \mid y) = p_S(\mathbf{x} \mid y)$, $p_T(y) \neq p_S(y)$), ¿cómo se estiman las probabilidades a priori de las clases en el dominio de destino, representadas por el vector $\mathbf{p}_T \in \mathbb{R}^q$, a partir de entradas de destino **sin etiquetar**?

<!--en:dc78cf53-->
- **Invariancia de la matriz de confusión $\mathbf{C}$ normalizada por columnas:** Cada columna corresponde a una clase real y cada fila, a una clase predicha. Como $p(\mathbf{x} \mid y)$ es invariante, el elemento $C_{ij} = P(\hat{c}(\mathbf{x}) = i \mid y = j)$ tiene el mismo valor en ambos dominios. Indica qué proporción de los ejemplos de la clase real de esa columna recibe la predicción de esa fila.

<!--en:c8fb6fcf-->
- **Ley de la probabilidad total aplicada a la distribución de las predicciones $\boldsymbol{\mu}$ en el dominio de destino:**
  $$\mu_i = P_T(\hat{c}(\mathbf{x}) = i) = \sum_{j=1}^q C_{ij}\,p_T(y = j) \iff \mathbf{C}\,\mathbf{p}_T = \boldsymbol{\mu}$$

<!--en:3576789e-->
::: {.slide title="Inversión de C para recuperar las proporciones de las clases en el dominio de destino"}

<!--en:15753c27-->
[Ejemplo clínico resuelto y condición de invertibilidad]{.kicker}

<!--en:45e63f26-->
Si $\mathbf{C}$ es invertible (basta con que la exhaustividad de cada clase cumpla $C_{jj} > 1/2$), la solución $\hat{\mathbf{p}}_T = \mathbf{C}^{-1}\boldsymbol{\mu}$ permite recuperar las probabilidades a priori de las clases en el dominio de destino sin usar una sola etiqueta de ese dominio:

<!--en:d0321a42-->
- **Ejemplo clínico resuelto (sensibilidad del $90\%$, tasa de falsos positivos del $5\%$):** En invierno, una clínica registra una proporción de resultados positivos de $\mu_2 = 13.5\%$:
  $$0.05(1 - p) + 0.90p = 0.135 \implies 0.85p = 0.085 \implies p = 0.10$$
  Así se obtiene una prevalencia real de gripe del $10\%$. Del total de pacientes, el $4.5\%$ recibe un resultado positivo sin tener gripe y el $1\%$ recibe un resultado negativo pese a tenerla.

<!--en:3eae04ad-->
::: {.slide title="Corrección del cambio de etiquetas en Fashion-MNIST"}

<!--en:e1e70e85-->
[Aumento de la proporción de camisas al 50 % y ajuste inmediato de los logits con la regla de Bayes]{.kicker}

<!--en:02f1364c-->
Estimar $\mathbf{C}$ con $5{,}000$ imágenes de validación con proporciones de clase aproximadamente iguales. Evaluar el modelo en un conjunto de destino sin etiquetar donde **la proporción de camisas pasa del $10\%$ a cerca del $50\%$**:

<!--en:e65a3660-->
::: {.slide title="Ajuste inmediato de los logits con la regla de Bayes"}

<!--en:e1e70e85-2-->
[Aumento de la proporción de camisas al 50 % y ajuste inmediato de los logits con la regla de Bayes]{.kicker}

<!--en:33175287-->
- **Ajuste inmediato de los logits con la regla de Bayes:** Al sumar $\log\frac{\hat{p}_T(y)}{p_S(y)}$ al logit de cada clase, la exactitud en el dominio de destino aumenta $\sim 5\text{--}15$ puntos porcentuales sin dar un solo paso de gradiente.

<!--en:b7e348e3-->
- **Sin reentrenamiento:** Los pesos del modelo de origen permanecen fijos. Solo cambian las probabilidades a priori de las clases.

<!--en:a11dc798-->
::: {.slide title="Cambio de concepto y bucles de retroalimentación performativos"}

<!--en:a3c2dd61-->
[Cuando el modelo modifica su propio entorno]{.kicker}

<!--en:fc31d780-->
En los sistemas sociotécnicos en uso, las predicciones van más allá de describir el mundo. Desencadenan **acciones** que alteran las distribuciones de los datos futuros (*predicción performativa*):

<!--en:a471d16c-->
- **Bucle de retroalimentación descontrolado en la vigilancia policial predictiva:** Si se predice una delincuencia alta en el barrio $A$, se envían más patrullas a $A$. Con más patrullas se registran más infracciones menores en $A$, mientras que el barrio $B$ queda sin patrullas. Al reentrenar el modelo con los registros de detenciones, se refuerza el sesgo inicial.

<!--en:66418113-->
- **Cómo romper los bucles de retroalimentación:** La reponderación pasiva por importancia no recupera los datos que dejan de observarse por las propias decisiones del modelo. Para auditar estos bucles se necesita exploración aleatorizada (problemas de bandidos o aprendizaje por refuerzo, RL) o una medición independiente de los resultados.

<!--en:231ae278-->
::: {.slide title="Repaso de conceptos: diagnóstico y corrección del cambio de distribución"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:bd9216d9-->
Poner a prueba la comprensión del cambio de distribución, tanto de su diagnóstico como de sus fundamentos matemáticos:

<!--en:f09d1907-->
1. **Clasificación de los cambios:** Identificar si en cada caso se produce un *cambio de covariables*, un *cambio de etiquetas* o un *cambio de concepto*. *(a)* Se mejora el contraste de la cámara de un peaje de autopista. *(b)* Una ola de calor en verano triplica la proporción de pedidos de sandalias en una tienda en línea. *(c)* Un manual de psiquiatría modifica los criterios diagnósticos de un trastorno.

<!--en:1189f46d-->
2. **Razón entre pesos de importancia:** En el ejemplo gaussiano en 2D, donde $\beta(\mathbf{x}) = \exp(2x_1 - 2)$, ¿cuántas veces mayor es el peso del punto de origen situado en $(3, 0)$ que el del punto situado en $(1, 0)$? Para valores grandes de $n$, ¿cuál es el tamaño efectivo de la muestra como fracción del total, $n_{\text{eff}} / n = 1 / \mathbb{E}_S[\beta^2]$, si la distancia entre las medias es $s = 2$ ($\mathbb{E}_S[\beta^2] = e^{s^2}$)?

<!--en:5e562342-->
3. **Imposibilidad de identificar el cambio sin conocer las causas (ejercicio 5):** Si las entradas de destino $x$ sin etiquetar se desplazan hacia valores positivos, ¿existe alguna prueba estadística que permita determinar, solo con esas entradas, si se produjo un *cambio de covariables* o un *cambio de etiquetas*?

<!--en:667fad3d-->
**Respuestas:** **(1)** *(a)* Cambio de covariables (cambia $p(\mathbf{x})$ y se mantiene fija la distribución condicional de la identidad del vehículo $p(y\mid\mathbf{x})$). *(b)* Cambio de etiquetas (cambia $p(y)$ y se mantiene fija la distribución condicional de las fotos del producto $p(\mathbf{x}\mid y)$). *(c)* Cambio de concepto (cambia $p(y\mid\mathbf{x})$). **(2)** $\beta(3,0) = e^4 \approx 54.6$ frente a $\beta(1,0) = e^0 = 1$ ($54.6\times$ el peso del segundo punto). La fracción teórica es de aproximadamente el 1.83 %. Para una muestra de 1000 ejemplos, esto equivale a $n_{\mathrm{eff}} \approx n e^{-s^2} = 1000 e^{-4} \approx 18.3$ ejemplos efectivos. **(3)** No. La misma distribución marginal de destino $p_T(x)$ puede surgir si cambia $p_T(x)$ y se mantiene fija $p(y\mid x)$ (el umbral óptimo permanece fijo) o si aumenta $p_T(y=1)$ y se mantiene fija $p(x\mid y)$ (el umbral óptimo cambia). Para elegir la corrección adecuada hay que conocer las relaciones causales del dominio.

<!--en:4da51157-->
::: {.slide title="Resumen: tipos de cambio de distribución y sus correcciones"}

<!--en:27de615d-->
[Resumen de la sección]{.kicker}

<!--en:1787017a-->
| Tipo de cambio | Factor invariante | Algoritmo de corrección | Requisito principal y posible dificultad |

<!--en:13851209-->
| **Cambio de covariables** | $p(y \mid \mathbf{x})$ permanece invariante (cambia $p(\mathbf{x})$) | Minimización del riesgo empírico mediante ponderación por importancia. El peso $\beta(\mathbf{x}) = \frac{p_T(\mathbf{x})}{p_S(\mathbf{x})} \propto \exp(h(\mathbf{x}))$ se estima con un clasificador de dominio logístico | Se requiere superposición de soportes ($p_S > 0$ dondequiera que $p_T > 0$). Recortar los pesos mediante $\min(\beta_i, c)$ para preservar $n_{\mathrm{eff}}$ |

<!--en:699ea068-->
| **Cambio de etiquetas** | $p(\mathbf{x} \mid y)$ permanece invariante (cambia $p(y)$) | Resolver $\mathbf{C}\,\hat{\mathbf{p}}_T = \boldsymbol{\mu}$ para estimar las probabilidades a priori de las clases en el dominio de destino. Reponderar con $\hat{p}_T(y)/p_S(y)$ o ajustar los logits con $+\log\frac{\hat{p}_T(y)}{p_S(y)}$ | La matriz de confusión de origen $\mathbf{C}$ debe ser invertible. Basta con que la exhaustividad supere la mitad en cada clase ($C_{jj} > 1/2$) |

<!--en:f2083461-->
| **Cambio de concepto** | Ninguno de los dos (varía $p(y \mid \mathbf{x})$) | Seguimiento continuo con datos de destino recién etiquetados y ajuste fino o reentrenamiento periódicos | Las entradas de destino sin etiquetar no permiten detectar el cambio de concepto cuando $p(\mathbf{x})$ permanece fija |

<!--en:e8a7654e-->
| **Bucles de retroalimentación** | Efecto performativo de las acciones del modelo sobre $p_T(\mathbf{x}, y)$ | Recopilar datos independientes y reservarlos para la evaluación sin filtrarlos según las decisiones del modelo. Usar exploración aleatorizada | El reentrenamiento con registros censurados por el modelo genera bucles descontrolados en los que se refuerzan las propias predicciones |
