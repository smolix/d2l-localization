<!--en:5ed86b2f-->
# Cálculo

<!--en:4220625a-->
En la antigua Grecia, Archimedes calculó el área de un círculo mediante polígonos regulares inscritos con un número de lados cada vez mayor, $n \to \infty$ (:numref:`fig_circle_area`). A medida que los triángulos se estrechan, su altura se aproxima a $r$ y la suma de sus bases se aproxima a la longitud de la circunferencia, $2\pi r$. Así se obtiene un área de $\frac{1}{2} r (2\pi r) = \pi r^2$. Tanto el cálculo integral como el *cálculo diferencial* se basan en la idea de aproximar magnitudes asociadas a curvas mediante tramos lineales y tomar el límite cuando el tamaño de los pasos tiende a cero.

<!--en:6972b253-->
![Polígonos regulares de 4, 5, 6 y 8 lados inscritos en un círculo. A medida que aumenta el número de lados, el área del polígono se aproxima a la del círculo.](../img/polygon-circle.svg)

<!--en:4737c3fd-->
En el aprendizaje profundo, el cálculo diferencial es el motor de la *optimización*. Entrenar un modelo consiste en ajustar sus parámetros para minimizar una función de pérdida escalar (en inglés, loss function) que mide el error de ajuste del modelo a los ejemplos de entrenamiento. Con millones o miles de millones de parámetros, explorar cada uno por ensayo y error exigiría millones de pasadas hacia adelante (en inglés, forward pass) por actualización. La *derivada* indica la tasa de cambio instantánea de la pérdida respecto a cada parámetro. Al reunir todas las derivadas parciales obtenemos el vector *gradiente*, que apunta en la dirección de máximo ascenso (en inglés, steepest ascent). La *regla de la cadena* combina los gradientes de las capas anidadas en una sola pasada hacia atrás (en inglés, backward pass).

<!--en:5fdcc53c-->
A lo largo de esta sección estudiaremos las derivadas, los gradientes y la regla de la cadena con un mismo ejemplo de regresión lineal, lo bastante sencillo como para comprobar cada valor a mano. En la :numref:`sec_autograd` veremos cómo los frameworks de aprendizaje profundo automatizan estos cálculos para cualquier programa.

<!--en:da5733be-->
## Derivadas

<!--en:410f022f-->
### La derivada como límite

<!--en:c07f7586-->
Supongamos que un modelo con un solo parámetro predice el mismo valor $w$ para todos los ejemplos. Lo evaluamos con tres ejemplos de entrenamiento cuyas etiquetas son $1$, $1$ y $0$. Al sumar los errores cuadráticos, obtenemos

<!--en:1f3f0fd4-->
Para $w = 1$, la pérdida es $L(1) = 1$:

<!--en:49143084-->
Para ver cómo cambia $L(w)$ ante una pequeña perturbación $h \neq 0$, evaluamos el cociente incremental (en inglés, difference quotient) $\frac{L(1+h) - L(1)}{h}$ a medida que $h$ disminuye de $10^{-1}$ a $10^{-5}$:

<!--en:4dbac01b-->
Del desarrollo $L(1+h) = 1 + 2h + 3h^2$ se deduce que $\frac{L(1+h) - L(1)}{h} = 2 + 3h \to 2$ cuando $h \to 0$. Formalmente, para una función $f: \mathbb{R} \rightarrow \mathbb{R}$, la *derivada* de $f$ en $x$ es el límite

<!--en:8965ea4d-->
Geométricamente, el cociente incremental es la pendiente de la *recta secante* que pasa por $P = (x, f(x))$ y $Q = (x+h, f(x+h))$. Cuando $h \to 0$, la secante gira hasta coincidir en el límite con la *recta tangente* en $P$, cuya pendiente es $f'(x)$ (:numref:`fig_calc_secant_tangent`).

<!--en:fc6c518d-->
![El cociente incremental $(f(x+h)-f(x))/h$ es la pendiente de la secante que pasa por $P$ y $Q$. Cuando $h \to 0$, el punto $Q$ se acerca a $P$ y la secante tiende a la tangente en $P$, cuya pendiente es $f'(x)$.](../img/calculus-secant-tangent.svg)

<!--en:440f161e-->
Algunas funciones tienen puntos en los que no son derivables. Por ejemplo, la gráfica de $|x|$ tiene un punto anguloso en $x = 0$ (pendiente $-1$ por la izquierda y $+1$ por la derecha). En clasificación, el problema es aún mayor. La exactitud (en inglés, accuracy) es una medida discreta y su gráfica es plana ($f'(x) = 0$) casi en todas partes. Solo presenta saltos donde cambia la clase predicha, por lo que el gradiente no ofrece ninguna orientación. Por eso, para entrenar los clasificadores minimizamos pérdidas sustitutas suaves (en inglés, smooth surrogate losses), como la entropía cruzada (:numref:`fig_calc_surrogate`).

<!--en:0c1ae89c-->
![El error 0-1 ($1$ para una predicción incorrecta y $0$ para una correcta) y una pérdida sustituta suave en función de una puntuación $z$ que es positiva cuando el clasificador acierta. El error 0-1 es constante en cada uno de los dos tramos, por lo que su pendiente no aporta información. La pérdida sustituta tiene pendiente negativa en todos los puntos e indica en qué dirección ajustar los parámetros.](../img/calculus-surrogate-loss.svg)

<!--en:f6f622c0-->
### Reglas de derivación

<!--en:7edc5a78-->
Si $y = f(x)$, escribimos $f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x)$. Algunas derivadas elementales de uso frecuente son

<!--en:d202ca95-->
y las combinaciones de funciones derivables $f, g$ satisfacen las siguientes reglas

<!--en:91fc6fb9-->
La :numref:`fig_calc_product_rule` ilustra la regla del producto mediante el área de un rectángulo de $f(x) \times g(x)$ (las demostraciones completas se encuentran en la :numref:`sec_mdl-single_variable_calculus`). Al aplicar estas reglas a $L(w) = 3w^2 - 4w + 2$, obtenemos directamente $L'(w) = 6w - 4$, por lo que $L'(1) = 2$.

<!--en:05e15158-->
![Interpretación geométrica de la regla del producto mediante el área de un rectángulo. Cuando $x$ aumenta en $h$, las longitudes de los lados $f(x)$ y $g(x)$ aumentan aproximadamente en $f'(x) h$ y $g'(x) h$, respectivamente. Al rectángulo se añaden dos franjas estrechas y una esquina de área aproximada $f'(x) g'(x) h^2$, despreciable cuando $h$ es pequeño.](../img/calculus-product-rule.svg)

<!--en:aa98099f-->
### Aproximación lineal de primer orden y mínimos

<!--en:ecac162d-->
Al multiplicar $\frac{f(x+h) - f(x)}{h} \approx f'(x)$ por $h$, obtenemos la *aproximación lineal de primer orden*

<!--en:973eeb45-->
Como $L'(1) = 2 > 0$, al disminuir $w$ se reduce la pérdida. Damos un paso en sentido opuesto al que indica la derivada mediante la actualización $w \leftarrow w - \eta L'(w)$, con tamaño de paso $\eta = 0.1$. Así, $w$ pasa de $1$ a $1 - 0.1(2) = 0.8$ y $L$ disminuye de $1$ a $L(0.8) = 0.72$. Este valor se aproxima a la predicción de la tangente, $1 + 2(-0.2) = 0.60$. La diferencia de $0.12$ se debe al término cuadrático $3h^2$, que recoge la curvatura y se omite en la aproximación lineal. En todo mínimo local de una función suave, la tangente debe ser horizontal ($f'(x) = 0$). Al resolver $L'(w) = 6w - 4 = 0$, obtenemos el único minimizador global $w^* = 2/3$, que es la media muestral de las tres etiquetas $1, 1, 0$.

<!--en:4658ee63-->
## Derivadas parciales y gradientes

<!--en:7133f178-->
### Derivadas parciales

<!--en:74b944d0-->
Asignemos ahora a los tres ejemplos las entradas escalares $0$, $1$ y $2$, con las etiquetas $1$, $1$ y $0$, respectivamente. Ajustemos a estos datos la función afín $w_1 + w_2 \cdot \textrm{input}$:

<!--en:7dbf47ff-->
Para calcular la *derivada parcial* de una función de varias variables $y = f(x_1, \ldots, x_n)$ respecto a $x_i$, variamos solo la coordenada $i$ y mantenemos fijas todas las demás variables:

<!--en:279daf91-->
En el punto $(w_1, w_2) = (1, 0)$, si fijamos $w_2 = 0$, obtenemos $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$, por lo que $\frac{\partial L}{\partial w_1}(1, 0) = 2$. Si fijamos $w_1 = 1$, obtenemos $L(1, w_2) = 5w_2^2 + 4w_2 + 1$, cuya derivada es $10w_2 + 4$. Por tanto, $\frac{\partial L}{\partial w_2}(1, 0) = 4$ (:numref:`fig_calc_partial_slices`).

<!--en:991c3fdd-->
![Pérdida $L(w_1, w_2)$ del modelo de la recta cerca de $\mathbf{w} = (1, 0)$ (punto negro). Al fijar $w_2 = 0$, se obtiene la curva naranja, que representa la pérdida del modelo constante. Al fijar $w_1 = 1$, se obtiene la curva verde. Las tangentes a estas curvas en el punto negro (líneas discontinuas) tienen pendientes $\partial L / \partial w_1 = 2$ y $\partial L / \partial w_2 = 4$, respectivamente.](../img/calculus-partial-slices.svg)

<!--en:4716713d-->
Para expresar el problema con matrices y vectores (:numref:`sec_linear-algebra`), escribimos cada ejemplo como una fila $(1, \textrm{input}_i)$ de la matriz $\mathbf{X}$. Así obtenemos

<!--en:29578a16-->
Podemos comprobar numéricamente estas derivadas parciales. Para ello, definimos `line_loss(w)` y una función auxiliar de diferencias finitas (en inglés, finite differences), `numerical_gradient(f, w, h=1e-6)`. Esta última incrementa una sola coordenada de `w` cada vez, con un paso de $h = 10^{-6}$ en `float64`:

<!--en:c3351956-->
Al evaluar `numerical_gradient(line_loss, w)` en $\mathbf{w} = (1, 0)$, recuperamos las derivadas parciales analíticas $(2, 4)$ con un error de truncamiento de orden $O(h) \approx 10^{-6}$:

<!--en:f69ccbce-->
Para estimar el gradiente con `numerical_gradient`, bastan $n$ evaluaciones adicionales de $f$ para $n$ parámetros si se reutiliza el valor inicial. El código mostrado vuelve a calcular ese valor en cada iteración, por lo que evalúa la función dos veces por coordenada. Cuando $n = 10^8$, el costo es prohibitivo.

<!--en:72af8e7f-->
### Límites de precisión numérica de las diferencias finitas

<!--en:94c23282-->
Las diferencias finitas también pierden precisión por cancelación en la aritmética de punto flotante cuando $h$ es demasiado pequeño. En precisión finita, el épsilon de la máquina es $\epsilon \approx 2.2 \times 10^{-16}$ en `float64` y $\epsilon \approx 1.2 \times 10^{-7}$ en `float32`. En la resta $f(x+h) - f(x)$ se cancelan las primeras cifras significativas porque los dos números son casi iguales (*cancelación catastrófica*). Al calcular el cociente, dividimos el residuo de redondeo, de magnitud $\sim \epsilon$, por $h$. Por tanto, al reducir el paso, disminuye el *error de truncamiento* ($\propto h$) y aumenta el *error de redondeo* ($\propto \epsilon / h$):

<!--en:950c97dc-->
Para comparar la aritmética de 64 bits de NumPy con el formato de punto flotante de 32 bits que se usa por defecto en aprendizaje profundo, convertimos la serie de tamaños de paso `h` al tipo `float32` y la guardamos en el tensor `h32` del framework:

<!--en:17a8b425-->
Evaluamos ahora `quotient_error(loss, 1, 2, ...)` en $w = 1$ (donde la derivada exacta es $L'(1) = 2$) para los $61$ tamaños de paso, tanto en `float64` (`h`) como en `float32` (`h32`). Sobre las curvas de error trazamos la recta del error de truncamiento $3h$ y, para `float32`, la asíntota del error de redondeo $\epsilon / h$:

<!--en:0937cbaa-->
Al equilibrar ambos errores, $3h \approx \epsilon / h$, obtenemos el tamaño de paso óptimo $h^* \approx \sqrt{\epsilon / 3}$. Incluso con ese paso se pierde la mitad de las cifras de precisión del formato. El menor error es de $\sim 10^{-8}$ para $h \approx 10^{-8}$ en `float64` y de $\sim 10^{-4}$ para $h \approx 10^{-4}$ en `float32`. La derivación analítica mediante la regla de la cadena evita tanto el costo de orden $O(n)$ como la pérdida de precisión de orden $\sqrt{\epsilon}$. Por eso reservamos las diferencias finitas en `float64` para comprobar gradientes en pruebas unitarias.

<!--en:4f6e3e89-->
### El gradiente y el máximo descenso

<!--en:14b6cb3a-->
Al concatenar las $n$ derivadas parciales de $f: \mathbb{R}^n \to \mathbb{R}$, obtenemos el vector *gradiente* $\nabla_{\mathbf{x}} f(\mathbf{x}) = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})^\top$, que tiene la misma forma que $\mathbf{x}$. Con este vector generalizamos la :eqref:`eq_calculus-linear-1d` a perturbaciones simultáneas $\mathbf{h} \in \mathbb{R}^n$:

<!--en:5c5f70c8-->
Consideremos un paso $\mathbf{h} = t\mathbf{d}$ de longitud $t > 0$ en la dirección del vector unitario $\mathbf{d}$ ($\|\mathbf{d}\|_2 = 1$). Por la :eqref:`eq_dot_cos`, se cumple $f(\mathbf{x} + t\mathbf{d}) - f(\mathbf{x}) \approx t\,\|\nabla f(\mathbf{x})\|\cos\theta$. Por tanto, $\nabla f(\mathbf{x})$ apunta en la dirección de *máximo ascenso* ($\theta = 0^\circ$). El vector $-\nabla f(\mathbf{x})$ apunta en la dirección de *máximo descenso* (en inglés, steepest descent), para la que $\theta = 180^\circ$. Además, $\nabla f(\mathbf{x})$ es perpendicular al conjunto de nivel que pasa por $\mathbf{x}$ ($\theta = 90^\circ$) (:numref:`fig_calc_gradient_field`).

<!--en:b4eb400a-->
![Conjuntos de nivel de la pérdida $L(w_1, w_2)$ del modelo de la recta. Cada gradiente (en rojo) es perpendicular al conjunto de nivel que pasa por su punto de origen y apunta en el sentido en que aumenta la pérdida. Desde $\mathbf{w} = (1, 0)$ (punto negro), el descenso de gradiente con $\eta = 0.1$ (en naranja) da el primer paso en la dirección de $-\nabla L$, que no apunta al mínimo, y luego avanza en zigzag hacia él.](../img/calculus-gradient-field.svg)

<!--en:5b0e695d-->
De aquí surge el *descenso de gradiente* (en inglés, gradient descent), cuya regla de actualización es $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$. Si partimos de $\mathbf{w} = (1, 0)$ con una tasa de aprendizaje (en inglés, learning rate) $\eta = 0.1$, en un paso llegamos a $(1, 0) - 0.1(2, 4) = (0.8, -0.4)$ y la pérdida baja de $1.0$ a $0.4$. ¿Por qué el método de máximo descenso recorre en zigzag el valle de la :numref:`fig_calc_gradient_field` en lugar de avanzar directamente hacia el mínimo global $\mathbf{w}^* = (7/6, -1/2)$? Porque la dirección de «máximo descenso» es aquella en la que más disminuye la función por unidad de longitud euclidiana del paso $\|\mathbf{h}\|_2$, y esa longitud depende de las unidades de cada coordenada. Al estirar el eje de una característica (en inglés, feature), las curvas de nivel se aplanan y la dirección de $-\nabla L$ se desvía de la que apunta al mínimo. Por eso son tan importantes en la práctica la estandarización de las características (:numref:`sec_pandas`) y el precondicionamiento de la curvatura (:numref:`chap_optimization`).

<!--en:dba3e234-->
### Identidades del cálculo matricial

<!--en:48b96484-->
Con tres identidades para el gradiente respecto a un vector (:numref:`sec_mdl-matrix-calculus`), podemos derivar expresiones vectoriales sin escribir cada coordenada:

<!--en:43c872a0-->
Al desarrollar $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{w} - 2(\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \mathbf{y}^\top\mathbf{y}$ y aplicar estas reglas, obtenemos

<!--en:67a5b0f2-->
Es decir, cada componente del gradiente es el doble del producto escalar entre la columna correspondiente de la matriz de características $\mathbf{X}$ y el vector de residuos $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$. En el óptimo se cumple $\nabla L(\mathbf{w}^*) = \mathbf{0}$, de modo que el vector de errores de predicción es ortogonal a cada columna de características.

<!--en:ce6ecec8-->
## La regla de la cadena

<!--en:6f8e0b0d-->
Las redes profundas componen muchas capas anidadas, como en $y = f_L(f_{L-1}(\cdots f_1(\mathbf{x})\cdots))$. La *regla de la cadena* permite derivar estas composiciones sin desarrollarlas.

<!--en:ec5a11eb-->
Para las funciones escalares $z = f(u)$ y $u = g(x)$, las tasas de cambio se multiplican, de modo que $\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$. En general, si $z = f(u_1, \ldots, u_m)$ y cada variable intermedia satisface $u_j = g_j(x_1, \ldots, x_n)$, multiplicamos las tasas de cambio a lo largo de cada camino $x_i \to u_j \to z$ y sumamos los productos de todos los caminos paralelos:

<!--en:04b6fd58-->
donde $\mathbf{J} \in \mathbb{R}^{m \times n}$ es la *matriz jacobiana* de $\mathbf{u}$ respecto a $\mathbf{x}$, con elementos $J_{ji} = \frac{\partial u_j}{\partial x_i}$. Para una aplicación afín $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{y}$, la matriz jacobiana es $\mathbf{J} = \mathbf{A}$.

<!--en:c0949c8c-->
Resolvamos a mano un ejemplo sencillo. Sea $z = u^2 + v$, con $u = x_1 x_2$ y $v = x_2^2$. Evaluemos las derivadas en $(x_1, x_2) = (1, 2)$. La entrada $x_2$ influye en $z$ por dos caminos, uno que pasa por $u$ y otro por $v$ (:numref:`fig_calc_chain_paths`). Cada camino aporta el producto de sus derivadas locales. Al sumar las dos contribuciones obtenemos $\partial z / \partial x_2 = 4 \cdot 1 + 1 \cdot 4 = 8$.

<!--en:02554915-->
![Regla de la cadena para $z = u^2 + v$, con $u = x_1 x_2$ y $v = x_2^2$, en el punto $(x_1, x_2) = (1, 2)$. Cada recuadro muestra el valor de una variable (en negro) y la derivada de $z$ respecto a esa variable (en rojo). Cada flecha roja indica una derivada local. A lo largo de cada camino se multiplican las derivadas y, donde confluyen dos caminos, como en $x_2$, se suman sus contribuciones.](../img/calculus-parallel-dag.svg)

<!--en:f63a3677-->
Descompongamos el cálculo de la pérdida del modelo de la recta $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ en dos etapas. (1) La función interna calcula los residuos $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ y tiene matriz jacobiana $\mathbf{J} = \mathbf{X}$. (2) La función externa calcula la norma al cuadrado $L = \|\mathbf{r}\|^2$ y tiene gradiente $\nabla_{\mathbf{r}} L = 2\mathbf{r}$. Con la regla de la cadena en varias variables volvemos a obtener $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r})$ en dos pasadas:

<!--en:6936402f-->
En la *pasada hacia adelante* (en inglés, forward pass) calculamos $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ y $L = \mathbf{r}^\top\mathbf{r}$. La *pasada hacia atrás* (en inglés, backward pass) aplica la *retropropagación* (en inglés, backpropagation). En este ejemplo, multiplicamos $2\mathbf{r}$ por la izquierda por $\mathbf{X}^\top$. Así obtenemos el gradiente exacto respecto a todos los parámetros a un costo cercano al de una pasada hacia adelante. En la :numref:`sec_autograd` veremos cómo el motor de diferenciación automática del framework se encarga de esta pasada hacia atrás.

<!--en:30ac03ff-->
## Resumen

<!--en:825f904e-->
La derivada $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ da la pendiente de la recta tangente y la aproximación lineal local $f(x+h) \approx f(x) + f'(x)h$. Para $f: \mathbb{R}^n \to \mathbb{R}$, el gradiente $\nabla_{\mathbf{x}} f(\mathbf{x})$ reúne todas las derivadas parciales y satisface $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}$. El gradiente apunta en la dirección de máximo ascenso, perpendicular a los conjuntos de nivel. En esta propiedad se basa el descenso de gradiente $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$. Las diferencias finitas requieren $O(n)$ evaluaciones y pierden precisión por cancelación catastrófica ($\sim \sqrt{\epsilon}$). En cambio, la regla de la cadena en varias variables $\nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z$ propaga los gradientes exactos desde la pérdida hasta todos los parámetros en una sola pasada hacia atrás (*retropropagación*).

<!--en:2294243a-->
## Ejercicios

<!--en:11ffcb1a-->
1. **Derivación de $x^x$ cuando varían tanto la base como el exponente.** Para $x > 0$, considere la función $f(x) = x^x$, en la que $x$ aparece tanto en la base como en el exponente.
    1. Explique por qué es incorrecto aplicar solo la regla de la potencia (tomar el exponente como constante para obtener $x \cdot x^{x-1} = x^x$) y por qué también es incorrecto aplicar solo la regla de la exponencial (tomar la base como constante para obtener $x^x \log x$).
    1. Escriba la potencia en la forma $x^x = e^{x \log x}$ y aplique la regla de la cadena y la del producto para hallar $f'(x)$. Observe que la derivada correcta es la *suma* de las dos respuestas incorrectas del apartado 1. Explique por qué ocurre esto aplicando la regla de la cadena en dos variables a $g(u, v) = u^v$ a lo largo de la recta $u = x, v = x$.

<!--en:e70f34e9-->
1. **Por qué el error cuadrático da la media y el error absoluto da la mediana.** Suponga que un modelo de un solo parámetro predice el valor constante $w \in \mathbb{R}$ para $n$ ejemplos de entrenamiento con etiquetas escalares $y_1, \ldots, y_n$.
    1. Derive la suma de errores cuadráticos $L_2(w) = \sum_{i=1}^n (w - y_i)^2$ respecto a $w$, iguale la derivada a cero y demuestre que el único minimizador es la *media* muestral $w^* = \frac{1}{n}\sum_{i=1}^n y_i$.
    1. Considere ahora la suma de errores absolutos $L_1(w) = \sum_{i=1}^n |w - y_i|$. Demuestre que, en cualquier punto $w$ distinto de todas las etiquetas $y_i$, la derivada $L_1'(w)$ es igual al número de etiquetas estrictamente menores que $w$ menos el número de etiquetas estrictamente mayores que $w$. ¿Para qué valores de $w$ no existe $L_1'(w)$? Deduzca que $L_1(w)$ alcanza su mínimo en cualquier *mediana* muestral de $\{y_1, \ldots, y_n\}$.
    1. Para las cuatro etiquetas $\{1, 1, 0, 10\}$, calcule el minimizador de $L_2$ (la media) y el de $L_1$ (la mediana). ¿Qué ocurre con cada minimizador si el valor atípico $10$ se registra por error como $100$?

<!--en:8d227e94-->
1. **Gradiente de la norma euclidiana.** Calcule el gradiente $\nabla_{\mathbf{x}} f(\mathbf{x})$ de la norma euclidiana sin elevar al cuadrado, $f(\mathbf{x}) = \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$, para cualquier vector no nulo $\mathbf{x} \neq \mathbf{0}$. Compruebe que $\|\nabla_{\mathbf{x}} f(\mathbf{x})\|_2 = 1$ en todo punto donde exista el gradiente. ¿Qué ocurre con el gradiente en el origen $\mathbf{x} = \mathbf{0}$ y por qué?

<!--en:5253e0cf-->
1. **Estabilidad del descenso de gradiente según el tamaño de paso.** Considere la minimización de la función cuadrática isótropa $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$, en forma de cuenco, mediante la actualización de descenso de gradiente $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$ con tasa de aprendizaje $\eta > 0$.
    1. A partir de $\mathbf{x}_0 = (1, 1)^\top$, calcule $\mathbf{x}_1$ y el nuevo valor del objetivo $f(\mathbf{x}_1)$ tras un solo paso con cada una de las tres tasas de aprendizaje $\eta = 0.1$, $\eta = 1.0$ y $\eta = 2.0$.
    1. Exprese $\mathbf{x}_{k+1}$ en forma cerrada en función de $\mathbf{x}_k$ y $\eta$. ¿Para qué intervalo de tasas de aprendizaje $\eta > 0$ disminuye estrictamente el valor de $f(\mathbf{x})$ al dar un paso de descenso de gradiente desde cualquier punto no nulo $\mathbf{x}_k \neq \mathbf{0}$? ¿Qué valor de $\eta$ lleva directamente al mínimo global $\mathbf{x}^* = \mathbf{0}$ en un solo paso? ¿Qué ocurre cuando $\eta > 1$?
    1. Caracterice los puntos estacionarios $\mathbf{x}$ en los que un paso de descenso de gradiente deja intacto el vector de parámetros ($\mathbf{x}_{k+1} = \mathbf{x}_k$), tanto para $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ como para una función objetivo diferenciable cualquiera $f$.

<!--en:2aa487b4-->
1. [code] **Diferencias centrales frente a diferencias hacia adelante.** ● La *diferencia hacia adelante* $\frac{f(x+h) - f(x)}{h}$ que analizamos en esta sección es unilateral y tiene un error de truncamiento $O(h)$. La *diferencia central* simétrica

   $$\frac{f(x+h) - f(x-h)}{2h}$$

   evalúa $f$ en $x+h$ y en $x-h$, de modo que se cancelan las contribuciones de orden $O(h)$ de los términos cuadráticos. Escriba una versión de `quotient_error` que use diferencias centrales y evalúela para todos los valores de $h$ de la malla logarítmica en `float64`:
    1. Para la pérdida cuadrática $L(w) = 3w^2 - 4w + 2$ en $w = 1$, trace las curvas de error de las diferencias hacia adelante y centrales en una misma gráfica con ambos ejes en escala logarítmica. ¿Por qué, para una función cuadrática, el error de la diferencia central ya es del orden del épsilon de la máquina ($\sim 10^{-16}$) incluso con un paso tan grande como $h = 10^{-1}$?
    1. Repita ahora la comparación con una función no cuadrática, $f(x) = e^x$, en $x = 0$ (donde $f'(0) = 1$). Compare la pendiente de la rama de la curva de diferencias centrales donde predomina el error de truncamiento para valores grandes de $h$ con la pendiente $1$ de la rama correspondiente de las diferencias hacia adelante. Identifique el tamaño de paso óptimo $h^*$ y el mínimo error alcanzable con cada método. Explique ambos resultados mediante el desarrollo de Taylor $e^{\pm h} = 1 \pm h + \frac{h^2}{2} \pm \frac{h^3}{6} + \cdots$.

<!--en:d457ddb3-->
1. [code] **Comprobación de gradientes en `float64` frente a `float32`.** ● Las diferencias finitas son demasiado lentas para el entrenamiento. Sin embargo, las diferencias finitas centrales son el método de referencia para comprobar, mediante pruebas unitarias, gradientes deducidos a mano o calculados con kernels personalizados.
    1. Escriba una función `central_gradient(f, x, h=1e-5)` que estime $\nabla f(\mathbf{x})$ para $f: \mathbb{R}^n \to \mathbb{R}$ mediante diferencias centrales. Úsela en `float64` para comprobar la identidad del gradiente de una forma cuadrática $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$. Elija una matriz aleatoria $\mathbf{A}$ de $5 \times 5$ *no simétrica* y evalúe el gradiente en un vector aleatorio $\mathbf{x} \in \mathbb{R}^5$. Indique el error relativo máximo entre las cinco coordenadas.
    1. Repita la comprobación con la fórmula *incorrecta* $2\mathbf{A}\mathbf{x}$ (un error frecuente cuando se pasa por alto que $\mathbf{A}$ no es simétrica). ¿Cuál es ahora el error relativo?
    1. Por último, repita la comprobación de la fórmula correcta $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ en el formato de 32 bits `float32`, con tensores del framework, para cada $h \in \{10^{-1}, 10^{-2}, \ldots, 10^{-6}\}$. ¿Qué valor de $h$ da el menor error relativo en `float32`? ¿Por qué difiere del valor óptimo $h^* \approx 10^{-4}$ de las diferencias hacia adelante? ¿Qué umbral de error relativo permite distinguir claramente una implementación correcta del gradiente de una incorrecta en `float32`?

<!--en:f162ccbe-->
[Discusiones](https://d2l.discourse.group/t/32)

<!--en:c02ea5db-->
[Discusiones](https://d2l.discourse.group/t/33)

<!--en:6e9d2b15-->
[Discusiones](https://d2l.discourse.group/t/197)

<!--en:1575f8ea-->
[Discusiones](https://d2l.discourse.group/t/17969)

<!--en:0cc0fd39-->
Cálculo diferencial: derivadas, gradientes, matrices jacobianas y regla de la cadena<br>**aproximaciones lineales locales · pendientes de las tangentes · máximo descenso · grafos dirigidos acíclicos (DAG) de cálculo · límites de las diferencias finitas**

<!--en:9b0361c4-->
::: {.slide title="Por qué el cálculo impulsa el aprendizaje y guía la optimización"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:b0b2ea51-->
- **Las pérdidas sustitutas suaves reemplazan la exactitud 0-1, constante por tramos:** El error es una función escalonada con pendiente cero casi en todas partes. Las pérdidas suaves, como la entropía cruzada y el error cuadrático medio (MSE), admiten una aproximación local por la tangente $f(x+h) \approx f(x) + f'(x)h$.

<!--en:7233b752-->
- **Un gradiente frente a $d+1$ tanteos a ciegas:** Perturbar $d = 10^9$ pesos uno a uno requiere $10^9$ pasadas hacia adelante. En una sola pasada hacia atrás se obtiene $\nabla_{\mathbf{w}}\mathcal{L}$, que indica la dirección de ascenso en las $d$ coordenadas.

<!--en:83777c05-->
::: {.slide title="De las pendientes de las secantes a la derivada"}

<!--en:bd012d73-->
[Cálculo de una variable]{.kicker}

<!--en:fbf2101b-->
- La **derivada** $f'(x)$ es la tasa de cambio instantánea. Es el límite de la **pendiente de la secante** que pasa por $(x, f(x))$ y $(x+h, f(x+h))$ cuando $h \to 0$:
  $$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$

<!--en:fd6e97a0-->
- Para $L(w) = 3w^2 - 4w + 2$ en $w = 1$, del desarrollo $L(1+h) = 1 + 2h + 3h^2$ se obtiene $\frac{L(1+h)-L(1)}{h} = 2 + 3h \to 2$:

<!--en:2de1039e-->
::: {.slide title="La recta tangente como aproximación lineal local"}

<!--en:2e4fe053-->
[Linealidad local]{.kicker}

<!--en:9b1d2771-->
- **Desarrollo de Taylor de primer orden alrededor de $a$:**
  $$f(x) \approx f(a) + f'(a)(x - a)$$
  En $w = 1$ ($L(1) = 1$, $L'(1) = 2$), la recta tangente es $T(w) = 1 + 2(w - 1) = 2w - 1$.

<!--en:53adeff8-->
- **Por qué la linealidad local justifica el descenso de gradiente:** Si la derivada es distinta de cero, un paso pequeño $\Delta w = -\eta L'(w)$ con tasa de aprendizaje $\eta > 0$ reduce la pérdida:
  $$L\big(w - \eta L'(w)\big) \approx L(w) - \eta \big[L'(w)\big]^2 < L(w)$$

<!--en:c87398d1-->
- Un paso desde $w = 1$ con $\eta = 0.1$ lleva a $w = 1 - 0.1(2) = 0.8$ y reduce $L$ de $1.0$ a $0.72$ (la tangente predice $0.60$). Al resolver $L'(w^*) = 6w^* - 4 = 0$ se obtiene el mínimo global $w^* = 2/3$.

<!--en:d422adfc-->
::: {.slide title="Reglas elementales de derivación y regla del producto"}

<!--en:8761149c-->
[Derivación analítica]{.kicker}

<!--en:65cfcb23-->
| Función | Derivada $\frac{d}{dx}$ | Regla | Fórmula |

<!--en:3ae81821-->
| Constante $C$ | $0$ | **Linealidad** | $(\alpha u + \beta v)' = \alpha u' + \beta v'$ |

<!--en:48112488-->
| Potencia $x^n$ | $n x^{n-1}$ | **Producto** | $(u\,v)' = u'v + u\,v'$ |

<!--en:3def97e7-->
| Exponencial $e^x$ | $e^x$ | **Cociente** | $(u/v)' = (u'v - u\,v')/v^2$ |

<!--en:df4c84c5-->
| Logaritmo $\ln x$ | $1/x$ | **$3w^2 - 4w + 2$** | $3(2w) - 4(1) = 6w - 4$ |

<!--en:f94a93c3-->
- **Geometría de la regla del producto:** El rectángulo de área $f(x)g(x)$ crece al aumentar el argumento en $h$. Se añaden dos franjas de área total aproximada $g(x)f'(x)h + f(x)g'(x)h$ y una esquina de área $O(h^2)$ que tiende a cero cuando $h \to 0$.

<!--en:ef667715-->
::: {.slide title="Derivadas parciales y cortes de una superficie de varias variables"}

<!--en:a36b8745-->
[Cálculo de varias variables]{.kicker}

<!--en:f0c122a0-->
- Para $f: \mathbb{R}^n \to \mathbb{R}$, la **derivada parcial** $\frac{\partial f}{\partial x_i}$ mide la pendiente del corte unidimensional que se obtiene al mantener fijas todas las coordenadas salvo $x_i$:
  $$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}$$

<!--en:9747374f-->
- Para la pérdida del modelo de la recta $L(w_1, w_2) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$, los cortes por $\mathbf{w} = (1, 0)$ dan $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ y $L(1, w_2) = 5w_2^2 + 4w_2 + 1$. Por tanto, en ese punto $\frac{\partial L}{\partial w_1} = 2$ y $\frac{\partial L}{\partial w_2} = 4$:

<!--en:4ea1b61f-->
::: {.slide title="Vector gradiente, máximo ascenso, máximo descenso y curvas de nivel"}

<!--en:3353e0e3-->
[Geometría del gradiente]{.kicker}

<!--en:74437d8b-->
- Al apilar las $n$ derivadas parciales se obtiene el **gradiente** $\nabla_{\mathbf{x}} f(\mathbf{x}) = \big[\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\big]^\top \in \mathbb{R}^n$.

<!--en:0f24fd93-->
- Por la identidad del producto escalar, la tasa de cambio en la dirección del vector unitario $\mathbf{u}$, que forma un ángulo $\theta$ con $\nabla f(\mathbf{x})$, es $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \cos\theta$. La desigualdad de Cauchy-Schwarz da los valores extremos:
  - **Máximo ascenso ($\theta = 0^\circ$):** $\nabla f(\mathbf{x})$ apunta en la dirección en que la función crece más rápido.
  - **Máximo descenso ($\theta = 180^\circ$):** $-\nabla f(\mathbf{x})$ apunta en la dirección en que la función decrece más rápido.
  - **Gradiente ortogonal a las curvas de nivel ($\theta = 90^\circ$):** $D_{\mathbf{u}} f = 0$ en la dirección tangente a las curvas $f(\mathbf{x}) = c$.

<!--en:17539517-->
::: {.slide title="Aproximación lineal en varias variables y paso de descenso de gradiente"}

<!--en:106df48d-->
[Optimización de primer orden]{.kicker}

<!--en:8cf03165-->
Al perturbar simultáneamente las $n$ coordenadas con el vector $\boldsymbol{\epsilon} \in \mathbb{R}^n$, se suman las variaciones lineales correspondientes a cada eje:

<!--en:8a82567b-->
- **Disminución local garantizada:** Al elegir el paso de descenso de gradiente $\boldsymbol{\epsilon} = -\eta \nabla_{\mathbf{x}} f(\mathbf{x})$ con una tasa de aprendizaje pequeña $\eta > 0$, se obtiene
  $$f\big(\mathbf{x} - \eta \nabla_{\mathbf{x}} f(\mathbf{x})\big) \approx f(\mathbf{x}) - \eta \big\|\nabla_{\mathbf{x}} f(\mathbf{x})\big\|_2^2 \le f(\mathbf{x})$$

<!--en:2421b398-->
- Siempre que $\nabla_{\mathbf{x}} f(\mathbf{x}) \neq \mathbf{0}$ y $\eta$ sea lo bastante pequeña para que la aproximación lineal sea válida, el valor de $f$ disminuye estrictamente en cada paso.

<!--en:623ff18a-->
- **Por qué zigzaguea el descenso de gradiente:** En el modelo de la recta, en el punto $\mathbf{w}_0 = [1, 0]^\top$ el gradiente es $\nabla L(\mathbf{w}_0) = [2, 4]^\top$. Tras un paso con $\eta = 0.1$ se obtiene
  $$\mathbf{w}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix}, \quad L(\mathbf{w}_1) = 0.40 < 1.0$$

<!--en:37669c17-->
- Como $-\nabla L$ es perpendicular a las curvas de nivel *elípticas* y no apunta hacia su centro $\mathbf{w}^* = [7/6, -1/2]^\top$, la trayectoria desciende en zigzag por el valle.

<!--en:a3bdabb4-->
::: {.slide title="Regla de la cadena en varias variables y DAG de cálculo"}

<!--en:f5f26c40-->
[Composición de funciones y DAG]{.kicker}

<!--en:073f9d6b-->
- **Regla de la cadena para un solo camino:** Si $z = f(u)$ y $u = g(x)$, se multiplican las sensibilidades locales a lo largo de las aristas del camino $x \to u \to z$:
  $$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$$

<!--en:c1ea5a0b-->
- **Regla de la cadena en varias variables en un DAG:** Si $y = f(\mathbf{u})$ depende de los nodos intermedios $u_1, \ldots, u_m$ y cada $u_i = g_i(\mathbf{x})$ depende de las entradas $x_1, \ldots, x_n$, se cumple
  $$\frac{\partial y}{\partial x_j} = \sum_{i=1}^m \frac{\partial y}{\partial u_i} \frac{\partial u_i}{\partial x_j} \quad \Longleftrightarrow \quad \nabla_{\mathbf{x}} y = \mathbf{J}^\top \nabla_{\mathbf{u}} y$$

<!--en:3f877869-->
- **Regla del grafo:** Multiplicar los pesos de las aristas (derivadas locales) a lo largo de cada camino dirigido de $x_j$ a $y$ y luego **sumar los productos de todos los caminos paralelos**.

<!--en:ef967a43-->
::: {.slide title="Ejemplo resuelto: suma de las contribuciones de caminos paralelos en un DAG de cálculo"}

<!--en:554e0ed7-->
[Aplicación de la regla de la cadena en varias variables]{.kicker}

<!--en:f5ceab83-->
Para $z = u^2 + v$, con $u = x_1 x_2$ y $v = x_2^2$, en el punto $(x_1, x_2) = (1, 2)$:

<!--en:701e3104-->
- **Pasada hacia adelante (azul):** $u = 2,\; v = 4 \implies z = 2^2 + 4 = 8$.

<!--en:0f568de6-->
- **Pasada hacia atrás (rojo):** Los adjuntos que se propagan desde la salida son $\frac{\partial z}{\partial u} = 2u = 4$ y $\frac{\partial z}{\partial v} = 1$. Con ellos se obtiene
  $$\frac{\partial z}{\partial x_1} = 4 \cdot 2 = 8, \quad \frac{\partial z}{\partial x_2} = 4(1) + 1(4) = 8$$

<!--en:6098f9b6-->
- Al reutilizar $\frac{\partial z}{\partial u} = 4$ se evita desarrollar simbólicamente $z(x_1, x_2)$.

<!--en:710b680e-->
::: {.slide title="Identidades del cálculo matricial y matrices jacobianas de funciones vectoriales"}

<!--en:08e5232d-->
[Cálculo vectorial y matricial]{.kicker}

<!--en:ed87852b-->
| Expresión | Función $f(\mathbf{x})$ | Gradiente o matriz jacobiana | Aplicación en aprendizaje profundo |

<!--en:f7baacb3-->
| **Forma lineal** | $\mathbf{a}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$ | Neurona lineal $\mathbf{w}^\top \mathbf{x} + b$ |

<!--en:0569b947-->
| **Forma cuadrática** | $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | Producto hessiana-vector ($2\mathbf{A}\mathbf{x}$ si $\mathbf{A} = \mathbf{A}^\top$) |

<!--en:1cd38ae2-->
| **Norma $L_2$ al cuadrado** | $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}\|\mathbf{x}\|_2^2 = 2\mathbf{x}$ | Decaimiento de pesos y residuos en el error cuadrático medio (MSE) |

<!--en:ad10c17c-->
| **Mínimos cuadrados** | $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ | $\nabla_{\mathbf{w}} L = 2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | Gradiente por lotes en regresión lineal |

<!--en:441ef7f1-->
| **Aplicación vectorial** | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n},\; (\mathbf{J}_{\mathbf{f}})_{ij} = \frac{\partial f_i}{\partial x_j}$ | Composición de capas: $\mathbf{J}_{\mathbf{f} \circ \mathbf{g}} = \mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ |

<!--en:4c9b0701-->
Para cualquier aplicación afín $\mathbf{u} = \mathbf{A}\mathbf{x} + \mathbf{b}$, se cumple $\mathbf{J}_{\mathbf{u}}(\mathbf{x}) = \mathbf{A}$. Por tanto, propagar $\nabla_{\mathbf{u}} y$ hacia atrás equivale a multiplicar ese gradiente por $\mathbf{A}^\top$ a la izquierda. Así se obtiene $\nabla_{\mathbf{x}} y = \mathbf{A}^\top \nabla_{\mathbf{u}} y$.

<!--en:dc5877d2-->
::: {.slide title="De la regla de la cadena a la retropropagación mediante productos vector-jacobiana"}

<!--en:37c3ee3d-->
[Pasadas hacia adelante y hacia atrás]{.kicker}

<!--en:abcf1fe8-->
- **Grafo de dos etapas ($\mathbf{w} \to \mathbf{r} \to L$):** En la pasada hacia adelante se calculan $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ y $L = \|\mathbf{r}\|_2^2$.

<!--en:2c7c60c4-->
- **Producto vector-jacobiana (VJP) en la pasada hacia atrás:** A partir de $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ se obtiene $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r})$ con $O(mn)$ operaciones de punto flotante (FLOP):

<!--en:67634904-->
::: {.slide title="¿Por qué no basta con usar diferencias finitas numéricas?"}

<!--en:01e101ba-->
[Derivación numérica frente a derivación analítica]{.kicker}

<!--en:2a67ea66-->
La aproximación $f'(x) \approx \frac{f(x+h) - f(x)}{h}$ tiene **dos limitaciones decisivas** en aprendizaje profundo:

<!--en:45c0f3f8-->
1. **Curva en V del error numérico:**
   - **$h$ demasiado grande:** El error de truncamiento del desarrollo de Taylor crece como $O(h)$ (o como $O(h^2)$ para las diferencias centrales).
   - **$h$ demasiado pequeño:** Al calcular $f(x+h) - f(x)$ con dos números de punto flotante casi iguales, se pierden cifras significativas (**cancelación catastrófica**). El error es $\sim \epsilon / h$, lo que limita la precisión de la aproximación en `float32` a $\sim 4$ cifras correctas.

<!--en:b6cf0bff-->
2. **Aumento del costo de cálculo de orden $O(d)$:** Perturbar $d = 10^9$ pesos requiere **$10^9 + 1$ pasadas hacia adelante** por paso. La diferenciación automática en modo inverso (§{sec_autograd}) requiere **una sola pasada hacia atrás**.

<!--en:8e717126-->
::: {.slide title="Repaso de conceptos sobre gradientes, curvas de nivel y regla de la cadena"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:fc0740c9-->
1. **Geometría del gradiente:** En $\mathbf{x} = (1, 2)$, el gradiente es $\nabla f(\mathbf{x}) = [3, -4]^\top$. ¿Cuál es el vector unitario $\mathbf{u}^*$ de **máximo descenso**? ¿Cuál es la tasa de cambio $D_{\mathbf{u}^*} f(\mathbf{x})$? ¿Qué vector es tangente a la curva de nivel en ese punto?

<!--en:db4a526f-->
2. **Un error común en cálculo matricial:** Para la matriz no simétrica $\mathbf{A} = [[1, 2], [0, 1]]$ y el vector $\mathbf{x} = [1, 1]^\top$, ¿cuánto vale $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x})$? ¿Por qué es incorrecta la expresión $2\mathbf{A}\mathbf{x}$?

<!--en:f068524e-->
3. **Costo del cálculo en redes profundas:** Para $d = 10^8$ parámetros, ¿cuántas pasadas hacia adelante requiere por paso el método de diferencias centrales? ¿Cuántas pasadas hacia adelante y hacia atrás requiere la retropropagación?

<!--en:557b98b6-->
**Respuestas:**

<!--en:13e7aad7-->
1. $\|\nabla f\|_2 = 5 \implies \mathbf{u}^* = \mathbf{[-3/5,\, 4/5]^\top}$, con una tasa de cambio de $-\|\nabla f\|_2 = \mathbf{-5}$. Un vector tangente es $\mathbf{[4, 3]^\top}$ ($3(4) - 4(3) = 0$).

<!--en:c9c83500-->
2. $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x} = \mathbf{[4, 4]^\top}$. Como $\mathbf{A} \neq \mathbf{A}^\top$, usar $2\mathbf{A}\mathbf{x} = [6, 2]^\top$ omite el término con la matriz transpuesta que exige la regla del producto.

<!--en:06c13fb1-->
3. Las diferencias centrales requieren **$2d = 2 \times 10^8$ pasadas hacia adelante**. La retropropagación requiere **1 pasada hacia adelante + 1 pasada hacia atrás** ($\approx 2\text{--}3\times$ el costo de una pasada hacia adelante).

<!--en:0ce49791-->
::: {.slide title="Resumen de los objetos del cálculo, sus formas, su geometría y su papel en la optimización"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:4db68606-->
| Objeto del cálculo | Fórmula | Forma | Interpretación geométrica | Aplicación en aprendizaje profundo |

<!--en:3d998d7e-->
| **Derivada** $f'(x)$ | $\lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$ | `()` | Pendiente de la tangente en $x$ | Aproximación lineal en 1D $f(x+h) \approx f(x) + f'(x)h$ |

<!--en:66674809-->
| **Derivada parcial** $\frac{\partial f}{\partial x_i}$ | Derivada con las coordenadas $x_{j \neq i}$ fijas | `()` | Pendiente del corte en la dirección del eje $i$ | Sensibilidad de la pérdida a un solo peso $w_i$ |

<!--en:4d8c76bd-->
| **Gradiente** $\nabla_{\mathbf{x}} f(\mathbf{x})$ | $[\partial f/\partial x_1, \ldots, \partial f/\partial x_n]^\top$ | **`(n,)`** | Dirección de máximo ascenso ($\perp$ a las curvas de nivel) | Paso de descenso $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}}\mathcal{L}$ |

<!--en:2d9a0cbf-->
| **Matriz jacobiana** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ | $(\mathbf{J}_{\mathbf{f}})_{ij} = \partial f_i / \partial x_j$ | **`(m, n)`** | Transformación lineal local $\mathbf{J}\mathbf{h}$ | Matriz de sensibilidades entre capas |

<!--en:8b4f33b9-->
| **Regla de la cadena (VJP)** | $\nabla_{\mathbf{x}} y = \mathbf{J}_{\mathbf{u}}(\mathbf{x})^\top \nabla_{\mathbf{u}} y$ | `(n,)` | Suma de las contribuciones de todos los caminos del DAG | Retropropagación en modo inverso (§{sec_autograd}) |

<!--en:bde749dc-->
| **Diferencia finita** | $\frac{f(x+h)-f(x-h)}{2h}$ | $2d$ evaluaciones | Pendiente de la secante en $[x-h, x+h]$ | Comprobación de gradientes con pruebas unitarias en `float64` |
