<!--en:619d9ce6-->
# Estabilidad numérica e inicialización

<!--en:6b4ccaff-->
En la :numref:`sec_mlp-implementation`, inicializamos los pesos de un MLP de una sola capa oculta con la distribución $\mathcal{N}(0, 0.01^2)$. La red aprendió despacio durante la primera época, pero se recuperó y alcanzó una exactitud del $87\%$. ¿Qué ocurre si apilamos *diez* capas ocultas de anchura $256$ con la misma inicialización $\mathcal{N}(0, 0.01^2)$? Diez épocas después, la pérdida sigue en $\log 10 \approx 2.30$ y la exactitud se mantiene en el $10\%$, lo que se obtiene al adivinar al azar. En cambio, si inicializamos los pesos con $\mathcal{N}(0, 1)$, las activaciones y los gradientes alcanzan valores enormes. Una sola actualización del descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) cambia tanto los pesos que en la siguiente pasada hacia adelante (en inglés, forward pass) se produce un desbordamiento y aparecen `inf` y `NaN`.

<!--en:638f0ea2-->
Como vimos en la :numref:`sec_backprop`, las activaciones se propagan hacia adelante y los gradientes hacia atrás mediante un producto de $K$ factores que combinan matrices de pesos y pendientes en una red de $K$ capas. A menos que cada capa conserve la varianza de la señal con un factor multiplicativo cercano a $1$, las señales *se desvanecen* exponencialmente hasta cero o *explotan* exponencialmente hasta el infinito. En esta sección cuantificamos cómo se propaga la varianza de una capa a la siguiente y deducimos las reglas de inicialización de *Xavier* y de *He*. Las comprobamos en un MLP de 10 capas con Fashion-MNIST y demostramos por qué, para romper la simetría de permutación entre las unidades ocultas, elegimos pesos iniciales *aleatorios* en lugar de asignarles a todos una misma constante.

<!--en:599549e0-->
## Desvanecimiento y explosión del gradiente

<!--en:c29aeb4a-->
### Un producto de factores por capa

<!--en:8a30052a-->
Consideremos un MLP de $K$ capas. Las ecuaciones $\mathbf{Z}^{(k)} = \mathbf{H}^{(k-1)}\mathbf{W}^{(k)} + \mathbf{b}^{(k)}$ y $\mathbf{H}^{(k)} = \phi(\mathbf{Z}^{(k)})$ describen sus capas ocultas de anchura $h$. La recurrencia hacia atrás de la :numref:`sec_backprop` propaga los gradientes respecto a las activaciones de una capa a la anterior mediante la expresión

<!--en:b878e592-->
Al desarrollar la :eqref:`eq_grad-step` desde la última capa oculta, $K - 1$, hasta la capa $k$, expresamos el gradiente en la capa $k$ mediante un producto de $K - 1 - k$ factores que combinan matrices de pesos y pendientes:

<!--en:cdfd896b-->
Consideremos un solo ejemplo. En la pasada hacia atrás, el gradiente entrante es el vector fila $\mathbf{g}'$ y el que se propaga a la capa anterior es el vector fila $\mathbf{g}$. La capa tiene anchura $h$ y sus pesos $w_{ij}$ se extraen de forma independiente de una misma distribución con media $0$ y varianza $\tau^2$. En la inicialización, suponemos que los pesos, las pendientes y los gradientes entrantes son aproximadamente independientes. Con este supuesto, el valor esperado del cuadrado de cada coordenada $g_i = \sum_{j=1}^h w_{ij}\,\phi'(z_j)\,g'_j$ es

<!--en:d2d46673-->
Al atravesar $t$ capas, la media de los cuadrados (en inglés, mean square) de las componentes del gradiente se multiplica por $\big(h\,\tau^2\,\mathbb{E}[\phi'(z)^2]\big)^t$. Con ReLU y preactivaciones de distribución simétrica, la derivada $\phi'(z) \in \{0, 1\}$ vale $1$ en la mitad de los casos. Por tanto, $\mathbb{E}[\phi'(z)^2] = 1/2$ y el factor multiplicativo por capa es $\frac{1}{2}h\tau^2$. Para una anchura de $h = 256$:

<!--en:f73d5832-->
- Con $\tau = 0.01$, el factor por capa es $256 \times 10^{-4} / 2 = 0.0128$. Tras $9$ saltos entre capas, la media de los cuadrados de las componentes del gradiente se reduce a $0.0128^9 \approx 10^{-17}$ veces su valor inicial (**desvanecimiento del gradiente**).

<!--en:3e2701a1-->
- Con $\tau = 1$, el factor por capa es $256 \times 1 / 2 = 128$. Tras $9$ saltos entre capas, la media de los cuadrados de las componentes del gradiente aumenta hasta $128^9 \approx 10^{19}$ veces su valor inicial (**explosión del gradiente**).

<!--en:e8d8a418-->
- Con activaciones sigmoides, $\sigma'(z) \leq 1/4$, de modo que $\mathbb{E}[\sigma'(z)^2] \leq 1/16$. Incluso si $h\tau^2 = 1$, cada capa divide la media de los cuadrados de las componentes del gradiente por un factor de al menos $16$ (:cite:`bengio1994learning`).

<!--en:ca9168f5-->
Comprobemos estas tres predicciones directamente con `moments` al inicializar una red de 10 capas de anchura 256:

<!--en:137fee9b-->
Comparemos tres configuraciones: ReLU con $\tau = 0.01$ (como en la :numref:`sec_mlp-implementation`), ReLU con $\tau = 1$ y la sigmoide con $\tau^2 = 1/256$. En este último caso, $h\tau^2 = 1$, de modo que aislamos la atenuación debida exclusivamente a la función de activación.

<!--en:f8e3de8f-->
Con el eje vertical en escala logarítmica, las tres curvas son aproximadamente rectas. Sus pendientes concuerdan con las que predice el factor multiplicativo de la :eqref:`eq_grad-factor`. En la capa 1, la media de los cuadrados de las componentes del gradiente alcanza valores de $10^{-17}$, $10^{19}$ y $5 \times 10^{-12}$, respectivamente.

<!--en:0e079cbe-->
## Inicialización de los parámetros

<!--en:5c833bd7-->
### Inicialización de Xavier

<!--en:77cbf842-->
¿Cómo elegimos la varianza inicial de los pesos $\tau^2$ para que el factor multiplicativo de cada capa sea igual a $1$? Consideremos una capa lineal $o_j = \sum_{i=1}^{n_{\textrm{in}}} x_i w_{ij}$. El *número de entradas por unidad* (en inglés, fan-in) cuenta las conexiones que llegan a cada unidad de salida y se denota por $n_{\textrm{in}}$. El *número de salidas por unidad* (en inglés, fan-out) cuenta las conexiones que salen de cada unidad de entrada y se denota por $n_{\textrm{out}}$. Los pesos $w_{ij}$ son independientes e idénticamente distribuidos, con media $0$ y varianza $\tau^2$. Las entradas $x_i$ no están correlacionadas entre sí y tienen media $0$ y varianza $\gamma^2$. En la pasada hacia adelante, $\mathbb{E}[o_j] = 0$ y

<!--en:e5af2726-->
Para conservar la varianza de las activaciones al atravesar la capa en la pasada hacia adelante, se requiere $n_{\textrm{in}}\tau^2 = 1$. Según la :eqref:`eq_grad-factor`, si la pendiente es unitaria, conservar la varianza del gradiente en la pasada hacia atrás requiere $n_{\textrm{out}}\tau^2 = 1$. Cuando $n_{\textrm{in}} \neq n_{\textrm{out}}$, la *inicialización de Xavier* (o *inicialización de Glorot*, :cite:`Glorot.Bengio.2010`) usa la media entre el número de entradas por unidad de salida y el número de salidas por unidad de entrada:

<!--en:ef2affa7-->
y los pesos se extraen de la distribución normal $\mathcal{N}\!\left(0, \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}\right)$ o de la distribución uniforme con la misma varianza $U\!\left(-\sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}},\, \sqrt{\frac{6}{n_{\textrm{in}} + n_{\textrm{out}}}}\right)$. La inicialización de Xavier es la elección habitual para las activaciones lineales y para las activaciones centradas en cero con pendiente unitaria en el origen, como $\tanh$.

<!--en:f236de38-->
### Inicialización de He

<!--en:14da1bfc-->
En una capa ReLU, al poner a cero los valores negativos de una preactivación $z$ con distribución simétrica y media cero, la media de sus cuadrados se reduce a la mitad: $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$. Con pesos independientes de media cero, la igualdad $\mathbb{E}[o_j^2] = n_{\textrm{in}}\tau^2\,\mathbb{E}[x_i^2]$ se cumple incluso si las entradas $x_i = \mathrm{ReLU}(z_i)$ tienen media positiva. Por tanto, la media de los cuadrados de las activaciones $v^{(k)} = \mathbb{E}[(h_i^{(k)})^2]$ varía al atravesar una capa ReLU según la relación

<!--en:bd4df883-->
Por tanto, para mantener $v^{(k)} = v^{(k-1)}$ de una capa a la siguiente, debemos duplicar la varianza inicial de los pesos respecto a la que usaríamos en una capa lineal para conservar la varianza en la pasada hacia adelante:

<!--en:edd302ce-->
Esta es la *inicialización de He* (o *inicialización de Kaiming*, :cite:`He.Zhang.Ren.ea.2015`), la elección habitual para las redes ReLU. Sin embargo, las capas estándar de los frameworks suelen usar por defecto una varianza de $1/(3n_{\textrm{in}})$ o de $1/n_{\textrm{in}}$, o bien la inicialización de Xavier, salvo que se elija explícitamente la de He.

<!--en:982ea333-->
### Efecto de la profundidad en las activaciones, los gradientes y el entrenamiento

<!--en:9c31edf9-->
Comparemos primero las inicializaciones $\mathcal{N}(0, 0.01^2)$, de Xavier ($\tau^2 = 1/256$) y de He ($\tau^2 = 2/256$) con el experimento sintético `moments(*relu, ...)`, que recorre las 10 capas de una red ReLU:

<!--en:17810156-->
Con $\mathcal{N}(0, 0.01^2)$, la media de los cuadrados de las activaciones cae hasta $\sim 10^{-19}$ en la capa 10. Con Xavier, se reduce a la mitad en cada capa ReLU ($\sim 2^{-10} \approx 10^{-3}$ en la capa 10). Con la inicialización de He, tanto la media de los cuadrados de las activaciones como la de los gradientes se mantienen en la escala $O(1)$. Para ver cómo influye la propagación de las señales en el entrenamiento, definimos `DeepMLP`, un clasificador con 10 capas ocultas ReLU. La función `std(n_in, n_out)` fija la desviación estándar de los pesos iniciales de cada capa:

<!--en:679f4878-->
En los tres experimentos usamos exactamente la misma arquitectura y los mismos hiperparámetros. Solo cambia `std(n_in, n_out)`. Comparemos las curvas de entrenamiento y la exactitud final de validación de cada experimento.

<!--en:afdfdcfb-->
Las curvas de las 10 épocas de entrenamiento concuerdan estrechamente con las predicciones del análisis de la varianza:

<!--en:2eb8e19b-->
- Con $\mathcal{N}(0, 0.01^2)$, las medias de los cuadrados tanto de las activaciones en la capa 10 ($\sim 10^{-19}$) como de los gradientes en la capa 1 ($\sim 10^{-17}$) son prácticamente nulas. Por eso, la pérdida de entrenamiento permanece en $\log 10 \approx 2.30$ y la exactitud de validación en el $10\%$.

<!--en:d6e96f7a-->
- Con Xavier, la media de los cuadrados de las señales se divide por $2$ en cada capa ReLU, lo que da un factor acumulado de $2^{-10} \approx 10^{-3}$. Por eso, el aprendizaje es más lento en la primera época, pero luego la red se recupera y supera el $80\%$ de exactitud.

<!--en:77545992-->
- Con la inicialización de He, tanto la media de los cuadrados de las activaciones como la de los gradientes se mantienen en una escala del orden de $1$ en las 10 capas. La pérdida de entrenamiento disminuye de forma sostenida desde la primera época.

<!--en:54c68d86-->
Sin embargo, la inicialización por sí sola no resuelve todos los problemas de la profundidad. El análisis de la varianza solo describe la red en el paso $0$. Una vez que el SGD actualiza los pesos, nada garantiza que el factor por capa de la :eqref:`eq_grad-factor` se mantenga cerca de $1$. Por eso, las redes con decenas o cientos de capas recurren a mecanismos que actúan durante todo el entrenamiento. Las capas de normalización (:numref:`sec_batch_norm`) reajustan la escala de las activaciones en cada paso. Las conexiones residuales (:numref:`sec_resnet`) ofrecen a las señales y a los gradientes un camino que evita el paso por cada capa. El recorte de gradientes (en inglés, gradient clipping) (:numref:`sec_rnn`) limita la magnitud de los gradientes cuando se produce una explosión ocasional. Una buena inicialización pone en marcha el entrenamiento. A partir de ahí, estos mecanismos mantienen las señales en una escala adecuada.

<!--en:e65a6e87-->
## Simetría entre unidades ocultas

<!--en:44ae8e55-->
¿Por qué deben ser *aleatorios* los pesos iniciales? ¿Qué ocurre si asignamos a cada elemento de $\mathbf{W}^{(1)}$ la constante determinista $c = \sqrt{2 / n_{\textrm{in}}}$? La razón es la simetría de permutación entre las unidades ocultas de una capa. Supongamos que al inicio todas las columnas de $\mathbf{W}^{(1)}$ son idénticas entre sí y que también lo son todas las filas de $\mathbf{W}^{(2)}$. Entonces, cada unidad oculta calcula la misma activación en la pasada hacia adelante y recibe el mismo gradiente en la pasada hacia atrás. El SGD actualiza todas las unidades de la misma manera en cada paso, de modo que una capa de 256 unidades actúa como una sola neurona. Comprobemos qué ocurre en una capa de 16 unidades con pesos a la escala de He. Con pesos constantes, las columnas del gradiente son idénticas (la diferencia entre unidades es `0.00`). Con pesos aleatorios a esa misma escala, el gradiente de cada unidad tiene una dirección distinta.

<!--en:30ac03ff-->
## Resumen

<!--en:a3dd97c5-->
En un MLP de $K$ capas de anchura $h$ con pesos de varianza inicial $\tau^2$, cada capa multiplica la media de los cuadrados de las componentes del gradiente por un factor aproximado de $h\tau^2\,\mathbb{E}[\phi'(z)^2]$. En las capas ReLU del análisis, ese mismo factor multiplica la media de los cuadrados de las activaciones. A menos que el factor se mantenga cerca de $1$, las señales se desvanecen o explotan exponencialmente con la profundidad. La inicialización de Xavier fija $\tau^2 = 2/(n_{\textrm{in}} + n_{\textrm{out}})$ para equilibrar las varianzas de las dos pasadas en capas lineales y en capas con $\tanh$. Para capas de igual anchura, la inicialización de He duplica esa varianza hasta $\tau^2 = 2/n_{\textrm{in}}$ para compensar el efecto de ReLU, que anula las entradas negativas. Así, una red con muchas capas ReLU apiladas se entrena sin dificultad desde la primera época. Para romper la simetría de permutación entre las unidades ocultas de una capa, elegimos los pesos al azar y de forma independiente. Si se les asigna una misma constante, todas las unidades reciben gradientes y actualizaciones idénticos durante todo el entrenamiento. Después del paso $0$, las arquitecturas más profundas combinan una inicialización que preserva la varianza con capas de normalización y conexiones residuales. Así mantienen las señales en una escala adecuada a medida que cambian los pesos.

<!--en:2294243a-->
## Ejercicios

<!--en:48c5c491-->
1. **Cotas de la norma espectral.** Considere un solo ejemplo escrito como vector columna. Según la :eqref:`eq_grad-step`, para propagar hacia atrás el gradiente $\mathbf{g}'$ que llega a la capa $k$, se le aplica la matriz $\mathbf{M}^{(k)} = \mathbf{W}^{(k)} \operatorname{diag}\bigl(\phi'(\mathbf{z}^{(k)})\bigr)$. Aquí, $\operatorname{diag}(\cdot)$ coloca los elementos de un vector en la diagonal de una matriz cuyos demás elementos son cero. Por tanto, el gradiente de la :eqref:`eq_grad-product` se obtiene al aplicar el producto de $K - 1 - k$ matrices de este tipo al gradiente de la capa superior. La norma espectral (el mayor valor singular) es submultiplicativa, es decir, $\|\mathbf{A}\mathbf{B}\|_2 \le \|\mathbf{A}\|_2 \|\mathbf{B}\|_2$.
    1. Demuestre la submultiplicatividad a partir de la definición $\|\mathbf{A}\|_2 = \max_{\mathbf{x} \neq 0} \|\mathbf{A}\mathbf{x}\| / \|\mathbf{x}\|$.
    1. Use esta propiedad para acotar la norma del gradiente en función de las normas $\|\mathbf{M}^{(k)}\|_2$ de los factores. ¿Qué condición sobre estas normas impide que la cota crezca geométricamente con la profundidad?
    1. La cota obtenida es solo una cota superior. Explique por qué la condición del apartado anterior descarta la explosión del gradiente, pero permite su desvanecimiento. Dé dos matrices de $2 \times 2$ que cumplan la condición con igualdad y cuyo producto tenga norma espectral estrictamente menor que uno.

<!--en:4e3099cf-->
1. **Otras simetrías.** Además de la permutación de las unidades ocultas, hay otros cambios de parámetros que conservan la función de un MLP. Considere un MLP con una sola capa oculta en el que la unidad oculta $j$ tiene pesos de entrada $\mathbf{w}_j$, sesgo $b_j$ y pesos de salida $\mathbf{v}_j$.
    1. Demuestre que $\textrm{ReLU}(\alpha z) = \alpha\, \textrm{ReLU}(z)$ para $\alpha > 0$. Use esta identidad para demostrar que sustituir $(\mathbf{w}_j, b_j, \mathbf{v}_j)$ por $(\alpha \mathbf{w}_j, \alpha b_j, \mathbf{v}_j / \alpha)$ conserva la función de una red ReLU.
    1. Encuentre una transformación de los parámetros de una sola unidad oculta que conserve la función de una red con activación $\tanh$.
    1. Una configuración de unidades ocultas idénticas es un punto fijo de la permutación. Si el descenso de gradiente parte de esa configuración, las unidades siguen siendo idénticas. Encuentre los parámetros de una unidad que la transformación del apartado anterior deja sin cambios. Luego demuestre que, si se inicializan en cero todos los pesos y sesgos de una red con activación $\tanh$, el descenso de gradiente solo modifica el sesgo de salida en cada paso.

    *Adaptado de Simon Prince, [Understanding Deep Learning](https://udlbook.github.io/udlbook/), problemas 3.5, 4.3 y 7.15.*

<!--en:baee39dd-->
1. **Número de entradas por unidad frente al promedio de entradas y salidas por unidad.** Como en :citet:`He.Zhang.Ren.ea.2015`, considere una red lineal de $K$ capas. En la capa $k$, a cada unidad de salida llegan $n_{k-1}$ conexiones y de cada unidad de entrada salen $n_k$ conexiones. Los pesos de esa capa se extraen de una distribución con varianza $\tau_k^2$. Según el cálculo de la :numref:`subsec_xavier`, la capa $k$ multiplica la varianza de la señal en la pasada hacia adelante por $n_{k-1}\tau_k^2$ y la de la señal en la pasada hacia atrás por $n_k\tau_k^2$.
    1. Fije $\tau_k^2 = 1/n_{k-1}$ en cada capa. Demuestre que la varianza se conserva en la pasada hacia adelante y que, en la pasada hacia atrás, se multiplica por un factor total de $n_K / n_0$ para cualquier profundidad.
    1. Alterne las anchuras según la sucesión $100, 400, 100, 400, \ldots$ y use la inicialización de Xavier en todas las capas. Calcule el factor por el que un par de capas $100 \to 400 \to 100$ multiplica la varianza en la pasada hacia adelante y el factor acumulado tras 50 pares de este tipo.
    1. Mantenga fijas las anchuras de entrada y de salida de la red. ¿Con cuál de las dos reglas se mantienen ambas varianzas entre múltiplos positivos de sus valores iniciales que son independientes de la profundidad, cualquiera que sea la sucesión de anchuras intermedias?

<!--en:6086de9e-->
1. **Varianza al aplicar ReLU.** ● La deducción de la :numref:`subsec_he_init` sigue la evolución de la media de los cuadrados $\mathbb{E}[\textrm{ReLU}(z)^2]$ en lugar de la varianza. La razón se ve en la preactivación de la capa siguiente, $o = \sum_i x_i w_i$. Con entradas $x_i = \textrm{ReLU}(z_i)$ y pesos independientes de media cero, se cumple $\textrm{Var}[o] = n_\textrm{in}\tau^2 \mathbb{E}[x_i^2]$ cualquiera que sea la media de $x_i$.
    1. Para $z \sim \mathcal{N}(0, \nu^2)$, calcule $\mathbb{E}[\textrm{ReLU}(z)]$ y $\textrm{Var}[\textrm{ReLU}(z)]$. Demuestre que la varianza vale $\left(\tfrac{1}{2} - \tfrac{1}{2\pi}\right)\nu^2$ en lugar de $\tfrac{1}{2}\nu^2$.
    1. Un atajo tentador consiste en usar $\textrm{Var}[x_i]$ en lugar de $\mathbb{E}[x_i^2]$ en el cálculo de Xavier. Demuestre que con este atajo se obtiene $\tau^2 = 2 / \bigl(n_\textrm{in}(1 - 1/\pi)\bigr)$ en lugar de $2/n_\textrm{in}$. Calcule el factor por el que cada capa ReLU inicializada de este modo multiplica en realidad la media de los cuadrados y el factor total tras cincuenta capas.

<!--en:88cff96b-->
1. [code] **Redes con tangente hiperbólica.** ● Repita la medición de la :numref:`subsec_variance_propagation` con $\tanh$ en lugar de ReLU, con la inicialización de Xavier y con cincuenta capas. Cada capa transforma la media de los cuadrados $m$ de su entrada en $m' = \mathbb{E}[\tanh(z)^2]$, donde $z$ sigue aproximadamente una distribución $\mathcal{N}(0, m)$.
    1. Use la aproximación $\tanh(z)^2 \approx z^2 - \tfrac{2}{3}z^4$ para valores pequeños de $z$ y demuestre que $m' \approx m - 2m^2$. Al atravesar muchas capas, ¿la media de los cuadrados se mantiene constante, decrece geométricamente o decrece más despacio? Demuestre que la media de los cuadrados en la capa $k$ es aproximadamente $1/(2k)$ para valores grandes de $k$.
    1. Compruebe la predicción con un gráfico de la media de los cuadrados medida en función del número de capa. Use una escala logarítmica en ambos ejes. ¿Qué ocurre con el gradiente?

<!--en:8491e425-->
[Discusiones](https://d2l.discourse.group/t/103)

<!--en:8a1e9085-->
[Discusiones](https://d2l.discourse.group/t/104)

<!--en:343f3bc1-->
[Discusiones](https://d2l.discourse.group/t/235)

<!--en:cf9d931e-->
[Discusiones](https://d2l.discourse.group/t/17986)

<!--en:1e42f171-->
Estabilidad numérica e inicialización que preserva la varianza<br>**desvanecimiento y explosión de productos · cambio de escala de la varianza por capa · inicializaciones de Xavier y de He · ruptura de simetría**

<!--en:36794125-->
::: {.slide title="Por qué falla un MLP de 10 capas con N(0, 0.01²) o N(0, 1)"}

<!--en:c58ff381-->
[El cuello de botella de la profundidad]{.kicker}

<!--en:34852d63-->
- **Pesos demasiado pequeños ($\mathcal{N}(0, 0.01^2)$):** Tras $9$ saltos entre capas ocultas de anchura $h = 256$, la media de los cuadrados de los gradientes cae a $10^{-17}$ veces su valor inicial. La pérdida se estanca en $\log 10 \approx 2.30$ (un $10\%$ de exactitud, como al predecir al azar).

<!--en:7f9873eb-->
- **Pesos demasiado grandes ($\mathcal{N}(0, 1)$):** Tras $9$ saltos entre capas, la media de los cuadrados de los gradientes se multiplica por $10^{19}$. En redes más profundas, los valores superan el límite de `float32` de $3.4 \times 10^{38}$ y el desbordamiento da lugar a `inf`/`NaN` en el paso $1$.

<!--en:6afdc5ed-->
- **Principio de conservación de la varianza:** Tanto las activaciones en la pasada hacia adelante como los gradientes en la pasada hacia atrás deben mantener una varianza $O(1)$ en todas las capas desde el paso $0$.

<!--en:63fbf695-->
::: {.slide title="El gradiente en la pasada hacia atrás como producto de matrices de las capas"}

<!--en:afa11a40-->
[Desvanecimiento y explosión de productos]{.kicker}

<!--en:28b55daf-->
- **Producto de matrices a través de las capas:** Al desarrollar la recurrencia desde la capa $K-1$ hasta la capa $k$, se multiplican $t = K - 1 - k$ operadores que combinan pendientes y matrices de pesos, cada uno de la forma $\odot\,\phi'(\mathbf{Z}^{(l)})\mathbf{W}^{(l)\top}$.

<!--en:94c763b1-->
- **Sensibilidad exponencial:** Incluso una desviación del $10\%$ por capa, acumulada a lo largo de $50$ capas, da un factor de $0.9^{50} \approx 0.005$ (desvanecimiento) o de $1.1^{50} \approx 117$ (explosión).

<!--en:0a6509db-->
::: {.slide title="Factor multiplicativo de la varianza del gradiente por capa: hτ²𝔼[φ′(z)²]"}

<!--en:e56c9270-->
[Cálculo del cambio de escala de la varianza]{.kicker}

<!--en:7fd2d082-->
- **ReLU ($\mathbb{E}[\phi'(z)^2] = 1/2$):** Para $h = 256$ y $\tau = 0.01$, el factor que multiplica la varianza es $0.0128\times$ por capa ($10^{-17}$ tras $9$ saltos). Con $\tau = 1$, el factor es $128\times$ por capa ($10^{19}$ tras $9$ saltos).

<!--en:220b0a96-->
- **Sigmoide ($\mathbb{E}[\sigma'(z)^2] \le 1/16$):** Incluso con $h\tau^2 = 1$, la varianza se reduce al menos $16\times$ por capa (factor acumulado $\le 1.5 \times 10^{-11}$ tras $9$ saltos).

<!--en:c5fffff4-->
::: {.slide title="Comprobación empírica a lo largo de 10 capas"}

<!--en:94c7300a-->
[Medición del desvanecimiento y la explosión del gradiente]{.kicker}

<!--en:af5e246f-->
- **Configuración:** En cada uno de los tres regímenes se miden la media de los cuadrados de las activaciones y la de los gradientes al inicializar una red de 10 capas de anchura 256.

<!--en:4a136dca-->
- **Crecimiento y decrecimiento exponenciales:** Un factor constante por capa da una recta en un gráfico semilogarítmico. Las medias de los cuadrados medidas siguen aproximadamente esas rectas.

<!--en:f3871358-->
- **Predicciones y mediciones en la capa 1:**
  - ReLU, $\tau = 0.01$: $\sim 10^{-17}$ (desvanecimiento del gradiente)
  - ReLU, $\tau = 1$: $\sim 10^{19}$ (explosión del gradiente)
  - Sigmoide, $\tau = 1/16$: $\sim 5 \times 10^{-12}$

<!--en:edaf5129-->
::: {.slide title="Por qué se desvanece el gradiente con la sigmoide incluso al ajustar la escala de los pesos"}

<!--en:9c46fa1f-->
[Mecanismos de desvanecimiento y explosión del gradiente]{.kicker}

<!--en:81af88af-->
- **El dilema de la sigmoide:** Como $\sigma'(z) \le 1/4$, al fijar $h\tau^2 = 1$ la varianza del gradiente se divide por un factor $\ge 16$ en cada capa. Al aumentar la escala de los pesos ($h\tau^2 \ge 16$), las preactivaciones $z$ caen en las colas de saturación ($|z| \gg 3$), donde $\sigma'(z) \to 0$ aún más rápido.

<!--en:5ba738db-->
- **La explosión del gradiente impide elegir un tamaño de paso adecuado:** Si los gradientes de la capa 1 son $10^9\times$ mayores que los de la capa 10, ninguna tasa de aprendizaje $\eta$ permite entrenar ambas capas a la vez.

<!--en:0cc72979-->
::: {.slide title="Inicialización de Xavier para equilibrar las varianzas en ambas pasadas"}

<!--en:76c01ec8-->
[Inicialización de Xavier (Glorot)]{.kicker}

<!--en:2aecfc5e-->
- **Dos criterios de conservación:** Conservar la varianza en la pasada hacia adelante exige $n_{\textrm{in}}\tau^2 = 1$. Conservar la varianza del gradiente en la pasada hacia atrás exige $n_{\textrm{out}}\tau^2 = 1$.

<!--en:2cbfd82c-->
- **Solución de compromiso de Xavier (Glorot y Bengio, 2010):** Al promediar el número de entradas por unidad de salida y el número de salidas por unidad de entrada, se obtiene $\frac{1}{2}(n_{\textrm{in}} + n_{\textrm{out}})\tau^2 = 1 \implies \tau^2 = \frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$.

<!--en:ef375c98-->
::: {.slide title="Inicialización de He (Kaiming) para redes ReLU"}

<!--en:c732d6f8-->
[Inicialización de He]{.kicker}

<!--en:75161159-->
- **ReLU reduce el segundo momento a la mitad:** Al sustituir por cero los valores negativos de una preactivación $z$ con distribución simétrica y media cero, se obtiene $\mathbb{E}[\mathrm{ReLU}(z)^2] = \frac{1}{2}\mathbb{E}[z^2]$.

<!--en:c6f37b02-->
- **Regla de He o Kaiming (He et al., 2015):** Duplicar la varianza de los pesos hasta $\tau^2 = 2 / n_{\textrm{in}}$ para que se cumpla $\frac{1}{2}n_{\textrm{in}}\tau^2 = 1$ por muchas capas ReLU que se apilen.

<!--en:822722b9-->
::: {.slide title="Medición de la media de los cuadrados de las activaciones en 10 capas ReLU"}

<!--en:df02c2d8-->
[Xavier frente a He al aumentar la profundidad]{.kicker}

<!--en:607b82f1-->
- **Configuración:** Se comparan tres inicializaciones en 10 capas ReLU de anchura $h = 256$. En cada capa, el factor que multiplica la media de los cuadrados de las activaciones es 2 veces mayor con He que con Xavier.

<!--en:178ca3f1-->
- **$\mathcal{N}(0, 0.01^2)$:** La media de los cuadrados de las activaciones cae a $\sim 10^{-19}$ en la capa 10.

<!--en:3c42d7f9-->
- **Xavier ($\tau^2 = 1/h$):** Cada capa ReLU multiplica la media de los cuadrados de las activaciones por $1/2$. El factor acumulado en 10 capas es $2^{-10} \approx 10^{-3}$.

<!--en:998fed5d-->
- **He ($\tau^2 = 2/h$):** Tanto la media de los cuadrados de las activaciones como la de los gradientes en la pasada hacia atrás se mantienen cerca de $1$, con una variación máxima de un factor de aproximadamente $2$ en las 10 capas.

<!--en:b2b0a80f-->
::: {.slide title="Construcción de un DeepMLP parametrizado de 10 capas"}

<!--en:58b892f1-->
[Construcción de una red profunda]{.kicker}

<!--en:396523d9-->
Para comprobar cómo la escala inicial de los pesos determina si la red se puede entrenar, `DeepMLP(std, lr, depth=10, width=256)` apila $10$ capas ocultas ReLU ($784 \to 256 \times 10 \to 10$) e inicializa los pesos de cada capa con la desviación estándar `std(n_in, n_out)`.

<!--en:0c33c1bf-->
::: {.slide title="Entrenamiento de un MLP de 10 capas con Fashion-MNIST"}

<!--en:e1f62e58-->
[Efecto en el entrenamiento real]{.kicker}

<!--en:ff060616-->
- **Configuración:** Se entrena un `DeepMLP` con 10 capas ocultas ReLU ($784 \to 256 \times 10 \to 10$) durante 10 épocas con Fashion-MNIST y una tasa de aprendizaje $\eta = 0.05$.

<!--en:a37fd9a7-->
- **$\mathcal{N}(0, 0.01^2)$:** La red no aprende. La pérdida permanece en $\log 10 \approx 2.30$ y la exactitud en el $10\%$.

<!--en:e075bf74-->
- **Xavier:** El entrenamiento avanza lentamente en la época 1 porque la media de los cuadrados de la señal se reduce a $2^{-10}$ veces su valor inicial. Después, el aprendizaje se recupera y la exactitud supera el $80\%$.

<!--en:da1becf4-->
- **Inicialización de He:** La pérdida de entrenamiento disminuye con rapidez desde la época 1 y la exactitud de validación alcanza el $85$-$87\%$ sin dificultad.

<!--en:9cec53a9-->
::: {.slide title="Advertencia sobre los frameworks: rara vez usan la inicialización de He por defecto" only="pytorch"}

<!--en:81d0cf5f-->
[Riesgo de los valores predeterminados del framework]{.kicker}

<!--en:0b5ea8d0-->
Las capas lineales estándar de los frameworks *no* usan por defecto la inicialización de He. Con los valores predeterminados, la señal se atenúa capa a capa en una pila profunda de capas ReLU sin conexiones residuales.

<!--en:70fe5b9b-->
| Capa del framework | Distribución integrada predeterminada | Varianza de los pesos $\tau^2$ | Factor multiplicativo de ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:d41ca2ae-->
| **PyTorch** `nn.Linear` | $U(-1/\sqrt{n_{\textrm{in}}}, 1/\sqrt{n_{\textrm{in}}})$ | $\frac{1}{3 n_{\textrm{in}}}$ | $\frac{1}{6} \approx 0.167$ por capa |

<!--en:a176ba22-->
| **Inicialización normal de He explícita** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ por capa** |

<!--en:af974185-->
::: {.slide title="Advertencia sobre los frameworks: rara vez usan la inicialización de He por defecto" only="tensorflow"}

<!--en:81d0cf5f-2-->
[Riesgo de los valores predeterminados del framework]{.kicker}

<!--en:0b5ea8d0-2-->
Las capas lineales estándar de los frameworks *no* usan por defecto la inicialización de He. Con los valores predeterminados, la señal se atenúa capa a capa en una pila profunda de capas ReLU sin conexiones residuales.

<!--en:70fe5b9b-2-->
| Capa del framework | Distribución integrada predeterminada | Varianza de los pesos $\tau^2$ | Factor multiplicativo de ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:99c8d8d8-->
| **TensorFlow** `Dense` | Uniforme de Glorot ($n_{\textrm{in}} = n_{\textrm{out}} = h$) | $\frac{1}{n_{\textrm{in}}}$ | $\frac{1}{2} = 0.500$ por capa |

<!--en:a176ba22-2-->
| **Inicialización normal de He explícita** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ por capa** |

<!--en:d45ea19f-->
::: {.slide title="Advertencia sobre los frameworks: rara vez usan la inicialización de He por defecto" only="jax"}

<!--en:81d0cf5f-3-->
[Riesgo de los valores predeterminados del framework]{.kicker}

<!--en:0b5ea8d0-3-->
Las capas lineales estándar de los frameworks *no* usan por defecto la inicialización de He. Con los valores predeterminados, la señal se atenúa capa a capa en una pila profunda de capas ReLU sin conexiones residuales.

<!--en:70fe5b9b-3-->
| Capa del framework | Distribución integrada predeterminada | Varianza de los pesos $\tau^2$ | Factor multiplicativo de ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:395606e2-->
| **JAX / Flax** `nnx.Linear` | Normal de LeCun $\mathcal{N}(0, 1/n_{\textrm{in}})$ | $\frac{1}{n_{\textrm{in}}}$ | $\frac{1}{2} = 0.500$ por capa |

<!--en:a176ba22-3-->
| **Inicialización normal de He explícita** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ por capa** |

<!--en:7188d439-->
::: {.slide title="Advertencia sobre los frameworks: rara vez usan la inicialización de He por defecto" only="mxnet"}

<!--en:81d0cf5f-4-->
[Riesgo de los valores predeterminados del framework]{.kicker}

<!--en:0b5ea8d0-4-->
Las capas lineales estándar de los frameworks *no* usan por defecto la inicialización de He. Con los valores predeterminados, la señal se atenúa capa a capa en una pila profunda de capas ReLU sin conexiones residuales.

<!--en:70fe5b9b-4-->
| Capa del framework | Distribución integrada predeterminada | Varianza de los pesos $\tau^2$ | Factor multiplicativo de ReLU $\frac{1}{2}h\tau^2$ ($h = 256$) |

<!--en:5f412ff8-->
| **MXNet** `nn.Dense` | Uniforme $U(-0.07, 0.07)$ | $\frac{0.07^2}{3} \approx 0.00163$ | $\approx 0.209$ por capa |

<!--en:a176ba22-4-->
| **Inicialización normal de He explícita** | $\mathcal{N}(0, 2/n_{\textrm{in}})$ | $\frac{2}{n_{\textrm{in}}}$ | **$1.000$ por capa** |

<!--en:51a32fc7-->
::: {.slide title="Ruptura de simetría: por qué los pesos no pueden ser constantes"}

<!--en:2eb43f08-->
[Simetría de permutación]{.kicker}

<!--en:68a045b5-->
¿Por qué no inicializar cada elemento de $\mathbf{W}^{(1)}$ de forma determinista con la constante $c = \sqrt{2/n_{\textrm{in}}}$ si así se obtiene exactamente la media de los cuadrados de la inicialización de He, $c^2 = 2/n_{\textrm{in}}$?

<!--en:05f80feb-->
- **Invariancia ante permutaciones:** La salida de un MLP se mantiene si se permutan de la misma manera las columnas de $\mathbf{W}^{(1)}$ y las filas correspondientes de $\mathbf{W}^{(2)}$.

<!--en:cdd4e784-->
- **El SGD conserva la simetría:** Si todas las columnas de $\mathbf{W}^{(1)}$ tienen inicialmente el mismo valor en cada elemento ($c$) y lo mismo ocurre con las filas de $\mathbf{W}^{(2)}$ ($c_{\textrm{out}}$), todas las unidades ocultas reciben el mismo gradiente (diferencia de `0.00` en el ejemplo anterior). Siguen siendo idénticas durante todo el entrenamiento, de modo que una capa de anchura $h$ equivale a $1$ unidad.

<!--en:e0e6ac62-->
::: {.slide title="Problemas del entrenamiento que la inicialización por sí sola no resuelve"}

<!--en:62517a61-->
[Límites de la inicialización]{.kicker}

<!--en:afea9464-->
- **Cambio de las correlaciones tras el paso 1:** La igualdad $\mathrm{Var}[o_j] = n_{\textrm{in}}\tau^2\gamma^2$ supone que los pesos y las entradas son independientes en el paso $0$. Una vez que el SGD actualiza $\mathbf{W}^{(k)}$, el factor multiplicativo de cada capa puede desviarse de $1$.

<!--en:5864a9b8-->
- **Simetría de ReLU ante cambios de escala:** Como $\mathrm{ReLU}(\alpha z) = \alpha\,\mathrm{ReLU}(z)$ para $\alpha > 0$, multiplicar los pesos de entrada y el sesgo de una unidad por $\alpha$ y sus pesos de salida por $1/\alpha$ conserva la función de la red, pero puede alterar las normas de los gradientes.

<!--en:720b02ec-->
- **Estabilización de arquitecturas profundas ($K \ge 50$):** Combinar la inicialización de He o de Xavier con **BatchNorm / LayerNorm** y **conexiones de salto residuales**.

<!--en:d3f14a32-->
::: {.slide title="Repaso de conceptos: escalas de inicialización y simetría"}

<!--en:ffcb46a8-->
[Repaso]{.kicker}

<!--en:603c9650-->
Comprobar la comprensión de la propagación de la varianza y la ruptura de simetría:

<!--en:8f97d295-->
1. **Cálculo de la escala de He:** En la primera capa del MLP con ReLU para Fashion-MNIST ($n_{\textrm{in}} = 784 \to n_{\textrm{out}} = 256$), ¿qué desviación estándar $\tau$ deben tener los pesos según Xavier? ¿Y según He?

<!--en:0979bfea-->
2. **Inicialización de los pesos con ReLU con fuga:** Una capa oculta usa ReLU con fuga $\phi(z) = \max(z, \alpha z)$ con $\alpha = 0.1$. Si $z$ tiene una distribución simétrica de media cero y toma el valor cero con probabilidad nula, ¿cuánto vale $\mathbb{E}[\phi'(z)^2]$? ¿Qué varianza $\tau^2$ deben tener los pesos para preservar la media de los cuadrados de las activaciones?

<!--en:b0dab5ba-->
3. **Ruptura de simetría mediante los sesgos:** Si todos los pesos empiezan en cero ($\mathbf{W}^{(1)} = \mathbf{0}, \mathbf{W}^{(2)} = \mathbf{0}$) y los elementos de $\mathbf{b}^{(1)}$ se inicializan con valores aleatorios distintos, ¿reciben las unidades ocultas gradientes distintos para sus pesos de entrada en el paso 1?

<!--en:557b98b6-->
**Respuestas:**

<!--en:9e4a8204-->
1. **Desviación estándar $\tau$ en la primera capa:** Con Xavier se obtiene $\tau = \sqrt{2/(784 + 256)} = \sqrt{2/1040} \approx 0.0439$. Con He se obtiene $\tau = \sqrt{2/784} = 1/19.8 \approx 0.0505$ ($5\times$ el valor de $0.01$).

<!--en:5ea0a7f4-->
2. **ReLU con fuga:** $\phi'(z)^2 = 1$ si $z > 0$ (con probabilidad $1/2$) y vale $\alpha^2$ si $z < 0$ (con probabilidad $1/2$). Por tanto, $\mathbb{E}[\phi'(z)^2] = \frac{1 + \alpha^2}{2}$ y $\tau^2 = \frac{2}{(1 + \alpha^2)n_{\textrm{in}}}$.

<!--en:3e6d2b8c-->
3. **Pesos nulos:** Si $\mathbf{W}^{(2)} = \mathbf{0}$, entonces $\partial L / \partial \mathbf{H} = (\partial L / \partial \mathbf{O})\mathbf{W}^{(2)\top} = \mathbf{0}$. Por tanto, $\partial L / \partial \mathbf{W}^{(1)} = \mathbf{0}$ para *todas* las unidades ocultas en el paso 1, sea cual sea $\mathbf{b}^{(1)}$. Con pesos de salida nulos, los sesgos aleatorios por sí solos no diferencian los gradientes de los pesos de entrada en ese paso.

<!--en:236a66ff-->
::: {.slide title="Resumen de la estabilidad numérica y la inicialización"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:07434fe5-->
| Inicialización o régimen | Varianza de los pesos $\tau^2$ | Factor multiplicativo por capa (para $\text{ReLU}$ salvo indicación) | Factor acumulado de la media de los cuadrados en una red de 10 capas | Uso y comportamiento en el aprendizaje profundo |

<!--en:13dee1ec-->
| **Escala fija pequeña $\mathcal{N}(0, 0.01^2)$** | $10^{-4}$ | $\frac{1}{2}h(10^{-4}) = 0.0128$ | $\sim 10^{-17}$ (desvanecimiento) | Las primeras capas dejan de aprender y la pérdida del MLP de 10 capas se estanca en $\log 10$ |

<!--en:ecd409c2-->
| **Escala fija grande $\mathcal{N}(0, 1)$** | $1$ | $\frac{1}{2}h(1) = 128$ | $\sim 10^{19}$ (explosión) | Provoca un desbordamiento en `float32` que da lugar a `inf`/`NaN`, o desestabiliza el SGD |

<!--en:a5df54e8-->
| **Sigmoide ($\sigma(z)$)** | $1/n_{\textrm{in}}$ | $\mathbb{E}[\sigma'(z)^2] \le 1/16$ | $\le 16^{-9} \approx 10^{-11}$ | La pendiente $\le 1/4$ y la saturación en las colas provocan el desvanecimiento del gradiente |

<!--en:334271e3-->
| **Xavier / Glorot** | $\frac{2}{n_{\textrm{in}} + n_{\textrm{out}}}$ | $\frac{1}{2}$ con ReLU y $1$ con $\tanh$ cerca del origen | $2^{-10} \approx 10^{-3}$ con ReLU | Habitual en capas lineales, capas con $\tanh$ y capas de proyección de los mecanismos de atención |

<!--en:f10688e3-->
| **He / Kaiming** | $\frac{2}{n_{\textrm{in}}}$ | $\frac{1}{2}n_{\textrm{in}}\bigl(\frac{2}{n_{\textrm{in}}}\bigr) = 1$ | $\approx 1.0$ en todas las capas | Habitual en redes con ReLU o GELU. Incluso las redes profundas aprenden desde la primera época |

<!--en:9e2c6d60-->
| **Pesos constantes ($w_{ij} = c$)** | Varianza nula, media de los cuadrados $c^2 = 2/n_{\textrm{in}}$ | Matriz de rango $1$ que no conserva la norma en general | Todas las columnas son idénticas | Se mantiene la simetría de permutación y las $h$ unidades actúan como $1$ sola |
