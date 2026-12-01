<!--en:a44c40a3-->
# Regresión lineal

<!--en:6c9e1436-->
La *regresión* es la herramienta principal de la predicción cuantitativa cuando el valor objetivo representa una cantidad en lugar de una categoría discreta. Por ejemplo, podemos estimar el precio de venta de una vivienda a partir de su superficie y antigüedad, prever cuánto tiempo permanecerá un paciente en el hospital a partir de sus signos vitales o predecir la demanda de electricidad del próximo trimestre. La regresión también es un banco de pruebas ideal para el aprendizaje profundo. En la *regresión lineal* ya encontramos, en su forma más sencilla y clara, casi todos los componentes del entrenamiento de redes neuronales. Entre ellos están las pasadas hacia adelante parametrizadas, las funciones de pérdida basadas en la máxima verosimilitud (en inglés, maximum likelihood), el descenso de gradiente estocástico con minilotes (en inglés, minibatch stochastic gradient descent), los sistemas de entrenamiento reutilizables, los métodos para evaluar la generalización y la regularización mediante la norma de los pesos.

<!--en:6749e303-->
En la :numref:`sec_linear_regression` comenzamos por formular el modelo afín y la pérdida cuadrática. Obtenemos una solución en forma cerrada mediante una proyección ortogonal y resolvemos el mismo problema de forma iterativa mediante el descenso de gradiente estocástico con minilotes (SGD con minilotes). También relacionamos la pérdida cuadrática con la máxima verosimilitud bajo un modelo gaussiano. Antes de trabajar con datos reales, en la :numref:`sec_synthetic-regression-data` construimos un benchmark sintético. Conocemos los parámetros verdaderos $(\mathbf{w}^*, b^*)$ y el nivel de ruido $\sigma$, lo que nos da una referencia exacta para probar el código. En las tres secciones siguientes construimos el pipeline de entrenamiento por etapas. Primero trabajamos directamente con tensores y usamos diferenciación automática (:numref:`sec_linear_scratch`). Después distribuimos el código entre las clases reutilizables `Module`, `DataModule` y `Trainer`, que usaremos en el resto del libro (:numref:`sec_oo-design`). Por último, expresamos el pipeline en unas pocas líneas con las capas y los optimizadores de alto nivel del framework (:numref:`sec_linear_concise`).

<!--en:210521c9-->
Ajustar el modelo a los datos de entrenamiento es solo la mitad del problema. En la :numref:`sec_generalization_basics` usamos el ajuste de curvas polinómicas para distinguir el error de entrenamiento del error de generalización. Descomponemos el error de prueba esperado en tres términos: sesgo al cuadrado, varianza y ruido. También mostramos cómo elegir la complejidad del modelo mediante particiones de validación y validación cruzada de $K$ pliegues, sin consultar los datos de prueba. Por último, en la :numref:`sec_weight_decay` controlamos el sobreajuste (en inglés, overfitting) en espacios de alta dimensión al añadir una penalización proporcional al cuadrado de la norma $\ell_2$. Vemos cómo el decaimiento de pesos (en inglés, weight decay) reduce de manera selectiva las componentes del vector de pesos en las direcciones que las entradas de entrenamiento determinan con poca precisión.

<!--en:19c19f7b-->
Redes neuronales lineales para regresión<br>
**modelos afines · pérdida cuadrática · ecuaciones normales · SGD con minilotes · generalización · decaimiento de pesos**

<!--en:a5fce629-->
::: {.slide title="La regresión lineal como aprendizaje profundo en miniatura"}

<!--en:678b9332-->
[El banco de pruebas]{.kicker}

<!--en:2a45b287-->
- **Pasada hacia adelante parametrizada y pérdida:** Predecir con $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ y medir el desajuste con la pérdida $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$, basada en la máxima verosimilitud bajo un modelo gaussiano.

<!--en:ade204c0-->
- **Solución exacta en forma cerrada frente a iteración escalable:** Con las ecuaciones normales $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ se obtiene la proyección ortogonal de $\mathbf{y}$ en tiempo $O(nd^2 + d^3)$. Cada paso del SGD con minilotes requiere un tiempo $O(|\mathcal{B}|d)$.

<!--en:03fa90b0-->
- **Dos fallos recurrentes:** Un error silencioso de broadcasting entre tensores de formas distintas ($(32,) - (32, 1) \to 32 \times 32$) puede pasar inadvertido porque la pérdida sigue disminuyendo. Un polinomio de grado alto que interpola 20 puntos con ruido falla al predecir con datos nuevos.

<!--en:536c67b9-->
::: {.slide title="De los fundamentos a un pipeline de entrenamiento reutilizable"}

<!--en:c7d201c1-->
[Etapas del diseño]{.kicker}

<!--en:4004a8f2-->
- **Teoría y oráculo sintético:** Formular el modelo afín, la pérdida cuadrática, las ecuaciones normales y la actualización del SGD con minilotes. Comprobar los resultados tomando como referencia los parámetros verdaderos $(\mathbf{w}^*, b^*)$ y la pérdida mínima debida al ruido $\sigma^2/2$.

<!--en:ecdd1c6c-->
- **Tres niveles de implementación:** Construir desde cero el bucle con tensores y diferenciación automática, separar sus componentes en `Module` / `DataModule` / `Trainer` y reemplazar las implementaciones propias por las capas densas y los optimizadores del framework.

<!--en:6686eb27-->
- **Generalización y decaimiento de pesos:** Distinguir el subajuste del sobreajuste mediante el análisis del sesgo y la varianza y la validación cruzada de $K$ pliegues. Atenuar el ruido en las direcciones de colinealidad mediante la contracción de los coeficientes que produce la penalización $\ell_2$ de la regresión ridge.

<!--en:5b6075a6-->
::: {.slide title="Benchmarks utilizados a lo largo del capítulo"}

<!--en:418d9f93-->
[Referencias cuantitativas]{.kicker}

<!--en:acad204f-->
- **Proyección y pruebas con datos sintéticos:** Al ajustar una recta a los 3 puntos $(0,1),(1,1),(2,0)$ se obtiene $\hat{\mathbf{w}} = (7/6, -1/2)^\top$, con $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$. Para $n = 1{,}000$ ejemplos con $\mathbf{w}^* = (2, -3.4)^\top, b^* = 4.2, \sigma = 0.01$, la pérdida baja de $16.6$ a $\sigma^2/2 = 5 \times 10^{-5}$.

<!--en:f8c01af4-->
- **Ajuste de curvas polinómicas ($n = 20$):** Con muestras ruidosas de un polinomio cúbico ($\sigma = 0.1$), el modelo de grado $1$ presenta subajuste. Con el de grado $3$, el error de prueba alcanza $\sigma^2 = 0.01$ y con el de grado $19$ se dispara.

<!--en:7d373300-->
- **Regresión ridge en dimensión alta ($d = 200, n = 300$):** La penalización derivada de la distribución a priori, con $\lambda = \sigma^2/(n\tau^2) = 1/3$, reduce el número efectivo de parámetros a $\operatorname{df} \approx 127$.

<!--en:5ce72ec9-->
::: {.slide title="El bucle completo del aprendizaje supervisado"}

<!--en:33b69155-->
[Perspectiva de extremo a extremo]{.kicker}

<!--en:061cdd10-->
Todos los modelos del resto del libro, desde los perceptrones multicapa hasta los Transformers, reutilizan el mismo pipeline que se construye en este capítulo:

<!--en:9797c31e-->
- **Pasada hacia adelante y pérdida (`Module`):** Transformar las entradas del minilote $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$ en predicciones $\hat{\mathbf{y}}$ y evaluar la pérdida empírica penalizada $L_{\mathcal{B}}(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$.

<!--en:b3aa3992-->
- **Pasada hacia atrás y actualización (`Trainer`):** Calcular el gradiente de $L_{\mathcal{B}}$ mediante diferenciación automática en modo inverso y actualizar los parámetros según $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$.

<!--en:40a2f71b-->
- **Validación y selección (`DataModule`):** Evaluar el riesgo al final de cada época con los datos reservados para validación. Usar esas mediciones para ajustar los hiperparámetros $(\eta, |\mathcal{B}|, \lambda)$ sin introducir una fuga de datos del conjunto de prueba.

<!--en:462821b0-->
Como red neuronal, la regresión lineal consta de una sola capa totalmente conectada con $d$ entradas y $1$ neurona de salida lineal.
