<!--en:15e3bac5-->
# Métodos de curvatura: Newton, cuasi-Newton y regiones de confianza

<!--en:01b52458-->
El descenso de gradiente nunca mide la curvatura de la función que minimiza;
solo la padece. La dirección más empinada limita el tamaño de paso, la
dirección más plana avanza entonces con lentitud y el número de iteraciones
crece con el número de condición $\kappa$, o con $\sqrt\kappa$ al incorporar
momentum (:numref:`subsec_mdl-momentum-acceleration`). En el ejemplo recurrente
del capítulo, $\tfrac12(x_1^2 + 1000\,x_2^2)$, esto supuso $6{,}908$ pasos de
descenso de gradiente, o $315$ con momentum. Sin embargo, cualquiera puede
resolver este problema a simple vista: basta con dividir cada coordenada del
gradiente por su curvatura ($1$ o $1000$) y un solo paso cae directamente en el
mínimo. ¿Qué puede lograr un optimizador cuando tiene en cuenta la curvatura en
lugar de limitarse a sobrellevarla?

<!--en:151ea6bb-->
La respuesta clásica es el método de Newton, anterior en siglo y medio al
descenso de gradiente. En cada iteración, ajusta una aproximación cuadrática a
la función objetivo y salta directamente al minimizador de esa cuadrática. En
esta sección analizamos con qué rapidez converge ese paso, cuánto cuesta, dónde
falla y cuánta información de curvatura se puede recuperar solo a partir de los
gradientes cuando no se dispone de segundas derivadas. Cerca de un mínimo, el
método de Newton es extraordinariamente rápido; en una red neuronal, sin
embargo, construir la hessiana resulta demasiado costoso y, en funciones no
convexas, el método se ve atraído hacia puntos de silla (en inglés, saddle
points) con la misma facilidad que hacia mínimos. Después examinamos dos
remedios: los métodos cuasi-Newton, que reconstruyen la curvatura a partir de
diferencias sucesivas de gradientes, y los métodos de región de confianza (en
inglés, trust-region methods), que restringen cada paso a un entorno donde el
modelo cuadrático coincide realmente con la función.

<!--en:f655f1b2-->
Para entrenar redes profundas, estos métodos clásicos se emplean mucho menos
que los optimizadores de primer orden, y conviene explicar con franqueza por
qué. Una hessiana completa es demasiado grande para construirla y el ruido de
minilote estropea las estimaciones de curvatura basadas en diferencias de
gradientes. Aun así, las ideas subyacentes reaparecen en todo el aprendizaje
profundo: el cambio de escala por coordenada de Adam actúa como un sustituto
diagonal de la hessiana inversa de Newton
(:numref:`sec_mdl-adaptive-stochastic-methods`), y la amortiguación que se
añade a las matrices de curvatura desempeña la misma función estabilizadora que
una región de confianza. El resultado central que conviene retener es la
convergencia cuadrática del método de Newton en la
:eqref:`eq_mdl-opt-newton-error`; la subsección sobre métodos cuasi-Newton se
puede omitir en una primera lectura. De la
:numref:`sec_mdl-gradient-based-optimization` retomamos dos ingredientes: la
condición de Armijo para la búsqueda lineal con retroceso (en inglés,
backtracking line search) y la función de prueba $\tfrac12 x^2 + \cos y$, cuyo
punto de silla detuvo al descenso de gradiente.

<!--en:5e0e312d-->
## El método de Newton

<!--en:d80462f5-->
El descenso de gradiente construye una aproximación lineal de $f$ en el punto
actual. Como una función lineal no tiene mínimo, el algoritmo no puede elegir
su propia longitud de paso y depende de una tasa de aprendizaje externa. Una
aproximación cuadrática, en cambio, tiene un mínimo único siempre que se curve
hacia arriba, y nos proporciona un paso cuya longitud queda fijada
automáticamente por la geometría local.

<!--en:7cce7f9c-->
### El paso de Newton

<!--en:90912a05-->
El método de Newton deja que la curvatura local determine tanto la dirección
como la longitud del paso (:numref:`subsec_gd-newton`). Al escribir
$\mathbf{g}_k = \nabla f(\mathbf{x}_k)$, aproximamos $f$ cerca de
$\mathbf{x}_k$ mediante su desarrollo de Taylor de segundo orden en el
desplazamiento $\mathbf{p}$:

<!--en:d7c7cc92-->
Cuando la hessiana $\nabla^2 f(\mathbf{x}_k)$ es definida positiva, el modelo
$m_k$ forma un cuenco estrictamente convexo con un único minimizador, que se
obtiene igualando a cero el gradiente:
$\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\,\mathbf{p} = \mathbf{0}$.
Despejar $\mathbf{p}$ y desplazarse a ese punto produce el **método de
Newton**:

<!--en:fe5c3358-->
![Un paso de Newton sobre $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ desde $x_k = 1$. El modelo $m_k$ (línea discontinua) comparte el valor, la pendiente y la curvatura de $f$ en $x_k$, y el paso $p$ avanza hasta el minimizador del modelo, $x_{k+1} = \tfrac12$. El minimizador de $f$ es $x^\star = 0$.](../img/mdl-opt-newton-model.svg)

<!--en:6ac405c8-->
La :numref:`fig_mdl-opt-newton-model` muestra uno de estos pasos en una
dimensión. Observemos que en la :eqref:`eq_mdl-opt-newton-step` no aparece
ningún tamaño de paso: la hessiana inversa cambia la escala de cada dirección
según su curvatura. En términos más generales, la dirección de Newton pertenece
a la familia de pasos precondicionados $\mathbf{d} = -\mathbf{P}^{-1}\nabla f$
con una matriz definida positiva $\mathbf{P}$ (aquí $\mathbf{P} = \nabla^2 f$).
Toda dirección de este tipo es una dirección de descenso, ya que
$\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f < 0$. De
hecho, la dirección de Newton es precisamente la dirección de descenso más
pronunciado cuando la longitud de los pasos se mide en la norma inducida por la
hessiana en lugar de la norma euclidiana (ejercicio
:exref:`ex_mdl-gradient-based-optimization-show-that-is-de`).

<!--en:d5358fc2-->
En una función cuadrática definida positiva
$\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, el modelo de Taylor es exacto,
así que un único paso de Newton cae de inmediato en el minimizador:
$\mathbf{x}_1 = \mathbf{x}_0 - \mathbf{A}^{-1}\mathbf{A}\mathbf{x}_0 = \mathbf{0}$,
sin importar el número de condición $\kappa$. La razón va más allá de una
cancelación matricial. El método de Newton es **invariante bajo
transformaciones afines**, lo que significa que su trayectoria no depende de la
elección de coordenadas. Bajo cualquier cambio de variables lineal invertible
$\mathbf{x} = \mathbf{T}\mathbf{y}$, aplicar el método de Newton a
$f(\mathbf{T}\mathbf{y})$ produce las imágenes exactas de los iterados de
Newton para $f$. El descenso de gradiente, en cambio, altera su camino ante
cualquier matriz $\mathbf{T}$ no ortogonal, mientras que un múltiplo escalar de
una matriz ortogonal solo reescala el tamaño de paso efectivo (ejercicio
:exref:`ex_mdl-gradient-based-optimization-newton-show-that-any`). Como siempre
existe una transformación lineal que convierte cualquier cuadrática definida
positiva en una esfera perfecta, el número de condición no puede afectar al
método de Newton. Para este método, un valle alargado no es más que un cuenco
redondo dibujado sobre papel estirado.

<!--en:ba1c9b52-->
### Convergencia cuadrática

<!--en:33bcb181-->
Para una función objetivo general no cuadrática, el modelo de Taylor es solo
una aproximación local, por lo que un paso ya no basta. Lo que se conserva es
una rapidez notable. Una vez que el iterado entra en un entorno de un
minimizador, el método de Newton converge mucho más deprisa que de forma
geométrica, y la demostración apenas requiere el teorema fundamental del
cálculo. Sea $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ el error en la
iteración $k$.

<!--en:6e300e8f-->
**Proposición (convergencia cuadrática).** *Sea $\nabla f(\mathbf{x}^\star) = \mathbf{0}$
y supongamos que, en una bola alrededor de $\mathbf{x}^\star$, la hessiana
satisface $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ y
$\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\| \le L_2\|\mathbf{x} - \mathbf{y}\|$.
Si $\mathbf{x}_k$ pertenece a la bola, entonces*

<!--en:191178d2-->
**Demostración.** Abreviemos $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$. Como
$\nabla f(\mathbf{x}^\star) = \mathbf{0}$, al restar $\mathbf{x}^\star$ a la
actualización de Newton obtenemos
$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$.
Al aplicar el teorema fundamental del cálculo a lo largo del segmento que une
$\mathbf{x}^\star$ con $\mathbf{x}_k$, la diferencia de gradientes se expresa
como $\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$,
de modo que la expresión entre corchetes se convierte en
$\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$.
Dado que $\mathbf{x}_k$ y $\mathbf{x}^\star + t\mathbf{e}_k$ están separados
por $(1 - t)\mathbf{e}_k$, la cota de Lipschitz sobre la hessiana acota la norma
de esta integral por
$\int_0^1 L_2(1 - t)\|\mathbf{e}_k\|^2\,dt = \tfrac{L_2}{2}\|\mathbf{e}_k\|^2$.
Combinar esto con $\|(\nabla^2 f_k)^{-1}\| \le 1/\mu$ completa la
demostración. $\blacksquare$

<!--en:058a3289-->
Para ver qué implica la :eqref:`eq_mdl-opt-newton-error`, multiplicamos ambos
lados por $L_2/(2\mu)$:
$\tfrac{L_2}{2\mu}\|\mathbf{e}_{k+1}\| \le \big(\tfrac{L_2}{2\mu}\|\mathbf{e}_k\|\big)^2$.
El error escalado se eleva al cuadrado en cada paso. Si parte por debajo de
$1$, decrece de forma monótona y todos los iterados posteriores permanecen
dentro de la bola. Una vez que baja de $0.1$, cae a $10^{-2}$, $10^{-4}$ y
$10^{-8}$, con lo que el número de cifras exactas se duplica aproximadamente en
cada iteración. Comparemos esto con el descenso de gradiente en el ejemplo
recurrente, que necesita unos $1{,}150$ pasos para ganar una sola
cifra. La salvedad está escrita en las propias hipótesis: esta tasa cuadrática
es estrictamente local y no garantiza nada mientras el iterado no esté ya cerca
de $\mathbf{x}^\star$.

<!--en:00daebf2-->
Lejos de $\mathbf{x}^\star$, el paso de Newton puro puede pasarse de largo
incluso cuando la hessiana es definida positiva. La salvaguarda habitual es la
**amortiguación** (en inglés, damping): actualizamos mediante
$\mathbf{x}_k + \alpha_k\mathbf{p}_k$ en la dirección de Newton
$\mathbf{p}_k = -(\nabla^2 f(\mathbf{x}_k))^{-1}\mathbf{g}_k$ y elegimos
$\alpha_k \le 1$ por retroceso hasta que se cumpla la condición de Armijo
$f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\,\alpha\,\mathbf{g}_k^\top\mathbf{p}_k$
(la forma para direcciones generales de la regla de Armijo de la
:numref:`sec_mdl-gradient-based-optimization`). Cerca de un minimizador con
hessiana definida positiva, el paso completo $\alpha = 1$ supera esta prueba
automáticamente siempre que $c < \tfrac12$, de modo que la amortiguación no
añade costo adicional en cuanto comienza la convergencia cuadrática.

<!--en:7040e56b-->
Para comprobar estas predicciones en código, utilizamos una regresión logística
con regularización $\ell_2$ sobre $n = 200$ ejemplos sintéticos en $d = 5$
dimensiones,

<!--en:bfbfcef0-->
con etiquetas binarias $y_i = \pm 1$ muestreadas de un modelo logístico
(escribimos $\nu$ para el coeficiente de decaimiento de pesos y reservamos
$\lambda$ para los valores propios). La celda de preparación siguiente también
calcula un óptimo de referencia $\mathbf{w}^\star$ con $4{,}000$ pasos de
gradiente de tamaño $\eta = 0.5$, muy por debajo de $2/L$, porque aquí
$L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ vale aproximadamente
$0.4$ (ejercicio
:exref:`ex_mdl-gradient-based-optimization-smoothness-constants`).

<!--en:8280cebb-->
Ahora podemos comprobar ambas predicciones directamente. En la función
cuadrática $\mathrm{diag}(1, 1000)$ del ejemplo recurrente, un
único paso de Newton debería sustituir los
$\log 10^6/\log(1001/999) \approx 6{,}908$ pasos que necesita el descenso de
gradiente con su tamaño de paso fijo óptimo
(:numref:`subsec_mdl-momentum-acceleration`). En la pérdida logística no
cuadrática, el exponente de la norma del gradiente debería duplicarse
aproximadamente en cada iteración una vez iniciada la fase local.

<!--en:37274c65-->
Ambas predicciones se cumplen. En la cuadrática, un único paso de Newton lleva
el error a cero, mientras que el descenso de gradiente con paso fijo óptimo
solo lo contrae por un factor de $0.998$ en cada paso y requiere $6{,}908$
iteraciones. En la pérdida logística, la norma del gradiente parte de unas
pocas décimas y cae por debajo de $10^{-8}$ en la quinta iteración, con un
exponente que se duplica aproximadamente en cuanto se vuelve pequeña. Tras solo
seis iteraciones, el iterado de Newton coincide con el óptimo de referencia
hasta aproximadamente $10^{-15}$, lo que iguala la precisión de la propia
referencia. Seis resoluciones de sistemas lineales han logrado lo que requirió
$4{,}000$ pasos de gradiente.

<!--en:1313a13d-->
### El costo de un paso

<!--en:28ecbc48-->
Por desgracia, comparar únicamente el número de iteraciones favorece en exceso
al método de Newton. La hessiana contiene $d^2$ elementos, y resolver el
sistema lineal de la :eqref:`eq_mdl-opt-newton-step` requiere por lo general
$O(d^3)$ operaciones por paso. Para $d = 5$ este costo es despreciable, pero en
una red neuronal con una cifra tan modesta como $10^8$ parámetros, la
hessiana tiene $10^{16}$ elementos, lo que descarta el método de Newton exacto
antes siquiera de dar el primer paso (:numref:`subsec_gd-newton`). Las
alternativas prácticas aproximan la hessiana a partir de los gradientes, como
en los métodos cuasi-Newton siguientes, o utilizan precondicionadores
diagonales y estructurados de bajo costo
(:numref:`sec_mdl-adaptive-stochastic-methods`).

<!--en:fc55be48-->
### Puntos de silla

<!--en:af739f3f-->
El costo computacional no es el único inconveniente del método de Newton, ni el
más instructivo. Como el paso de Newton resuelve $\nabla m_k = \mathbf{0}$,
salta al punto estacionario del modelo cuadrático sin importar si ese punto es
un mínimo, un máximo o un punto de silla. Volvamos a la función
$f(x, y) = \tfrac12 x^2 + \cos y$ de la
:numref:`sec_mdl-gradient-based-optimization`, que tiene un punto de silla en el
origen y un mínimo igual a $-1$ en $(0, \pi)$, y partamos de $(0.5, 0.3)$. En
este punto el gradiente es $(0.5, -\sin 0.3) = (0.5, -0.296)$, y la hessiana
$\mathrm{diag}(1, -\cos 0.3) = \mathrm{diag}(1, -0.955)$ es indefinida: la
superficie se curva hacia arriba a lo largo de $x$ y hacia abajo a lo largo de
$y$. ¿Hacia dónde mueve $y$ un paso de Newton desde este punto, en comparación
con un paso simple de gradiente de tamaño $\eta = 1$?

<!--en:22e08fab-->
El primer paso de Newton lleva $x$ a $0$ e $y$ a $0.3 - \tan 0.3 = -0.0093$; el
segundo lleva $y$ a $2.7 \times 10^{-7}$. Vemos la rápida convergencia local de
Newton (aquí incluso cúbica, pues $y - \tan y \approx -y^3/3$), que conduce el
iterado directamente al punto de silla $(0, 0)$ con $f = 1$. El descenso de
gradiente desplaza $y$ en sentido opuesto por $0.60$, $1.16$, $2.07$,
$2.95$, $3.140$ y $3.1416$, hasta alcanzar el mínimo $(0, \pi)$ con $f = -1$.
El modelo más rico ha conducido al peor punto. Como la curvatura a lo largo de
$y$ es negativa, el punto estacionario del modelo cuadrático es un punto de
silla, y el método de Newton es incapaz de distinguir entre un punto de silla y
un mínimo. Una región de confianza (:numref:`subsec_mdl-trust-region`) corrige
este defecto.

<!--en:600a83e4-->
## Métodos cuasi-Newton

<!--en:ac09dcdb-->
El método de Newton requiere segundas derivadas explícitas. ¿Podemos, en su lugar, inferir la curvatura a partir de los gradientes que ya estamos calculando? Cuando el gradiente cambia rápidamente a lo largo de un paso, la función objetivo debe presentar una curvatura elevada en esa dirección. Un optimizador que registre estos cambios puede construir gradualmente un modelo de la hessiana sin evaluar nunca una segunda derivada.

<!--en:32d76912-->
### El método de la secante

<!--en:e901e2b9-->
En una dimensión la idea es inmediata: la pendiente de la cuerda que une los dos últimos gradientes estima $f''$,

<!--en:cd360d48-->
Este es el **método de la secante**, que consiste en el paso de Newton con $f''(x_k)$ sustituida por una diferencia finita de gradientes. Consideremos $f(x) = e^x - 2x$, cuyo minimizador es $\log 2 \approx 0.6931$, desde $x_0 = 0$ y $x_1 = 1$. La primera pendiente de la secante es $h_1 = (e - 2) - (1 - 2) = e - 1 \approx 1.718$, lo que produce $x_2 = 1 - (e - 2)/1.718 \approx 0.582$. A partir de ahí, los errores disminuyen como $1.1 \times 10^{-1}$, $1.6 \times 10^{-2}$, $9.3 \times 10^{-4}$, $7.7 \times 10^{-6}$ y $3.6 \times 10^{-9}$. Cada error equivale aproximadamente a la mitad del producto de los dos anteriores (el factor de un medio proviene de $f'''/(2f'')$ en el minimizador), de modo que el número de dígitos correctos crece en un factor cercano a $1.6$ por paso. Esto es algo más lento que el factor de $2$ del método de Newton, pero cada iteración requiere solo una evaluación del gradiente y ninguna segunda derivada. En una cuadrática unidimensional $\tfrac{\lambda}{2}x^2$, la pendiente de la secante es exactamente igual a $\lambda$, y el paso desde $x_1$ cae directamente en el minimizador.

<!--en:41130dd9-->
En $d$ dimensiones, la condición de la secante análoga es una sola ecuación vectorial, lo cual dista mucho de bastar para determinar una matriz de $d \times d$: un paso solo revela la curvatura a lo largo de una dirección. Necesitamos una regla fundamentada para completar las direcciones restantes.

<!--en:84a54ba0-->
### BFGS

<!--en:84c00ad4-->
Un método **cuasi-Newton** mantiene una aproximación $\mathbf{M}_k$ a la inversa de la hessiana y la actualiza tras cada paso a partir del cambio observado en el gradiente. Después de pasar de $\mathbf{x}_k$ a $\mathbf{x}_{k+1}$, registramos el par secante

<!--en:f143abb1-->
En una cuadrática $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, la diferencia de gradientes satisface $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$, por lo que la verdadera inversa de la hessiana lleva $\mathbf{y}_k$ de vuelta a $\mathbf{s}_k$. Exigimos que la aproximación actualizada $\mathbf{M}_{k+1}$ obedezca la misma **ecuación de la secante**:

<!--en:5d315373-->
Entre todas las matrices simétricas que satisfacen la :eqref:`eq_mdl-opt-secant`, **BFGS** (llamado así por Broyden, Fletcher, Goldfarb y Shanno) elige la más cercana a la estimación anterior $\mathbf{M}_k$ en una norma de Frobenius adecuadamente ponderada:

<!--en:93da3cbe-->
Incluso sin deducir la :eqref:`eq_mdl-opt-bfgs`, podemos leer directamente cómo funciona (sin el índice $k$ en el par, por claridad). El factor de la derecha $\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top$ envía $\mathbf{y}$ a cero, porque $\gamma\,\mathbf{s}^\top\mathbf{y} = 1$, mientras deja intacto todo vector ortogonal a $\mathbf{s}$. Así, el primer término borra lo que $\mathbf{M}_k$ predecía previamente en la dirección de $\mathbf{y}$, y el segundo término incorpora la nueva observación: $\mathbf{M}_{k+1}\mathbf{y} = \gamma\,\mathbf{s}\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$, con lo que se satisface la ecuación de la secante.

<!--en:b0eff1b1-->
Igual de importante es que la actualización conserva el carácter definido positivo, lo que garantiza que la siguiente dirección de búsqueda $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$ siga siendo una dirección de descenso. Para cualquier vector no nulo $\mathbf{z}$, tomemos $\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$, de modo que $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$. Cuando $\mathbf{M}_k \succ 0$ y $\gamma > 0$, ambos términos son no negativos y no pueden anularse simultáneamente: $\mathbf{w} = \mathbf{0}$ implica $\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\,\mathbf{y}$, lo que exige $\mathbf{s}^\top\mathbf{z} \neq 0$. El requisito $\gamma > 0$ es la **condición de curvatura** $\mathbf{y}_k^\top\mathbf{s}_k > 0$, es decir, la pendiente direccional aumentó a lo largo del paso. Se cumple automáticamente en cualquier objetivo estrictamente convexo; en objetivos generales, la búsqueda lineal la impone mediante una segunda comprobación conocida como la condición de Wolfe :cite:`Nocedal.Wright.2006`.

<!--en:96d48c84-->
¿Con qué rapidez reconstruyen los pares secantes la curvatura real? Ejecutemos BFGS desde $(1, 1)$ en la cuadrática bidimensional $\mathrm{diag}(1, 10)$, con $\mathbf{M}_0 = \mathbf{I}$ y la búsqueda lineal exacta $\alpha = -\mathbf{g}^\top\mathbf{p}/(\mathbf{p}^\top\mathbf{A}\mathbf{p})$, e inspeccionemos tanto $\mathbf{x}$ como $\mathbf{M}$ tras cada paso.

<!--en:cd58327d-->
Tras un solo paso, $\mathbf{M}_1 \approx \mathrm{diag}(1.009, 0.100)$ ya se acerca a $\mathbf{A}^{-1}$ a lo largo de la dirección empinada que acaba de explorar. Tras el segundo paso, $\mathbf{M}_2 = \mathbf{A}^{-1}$ salvo el redondeo de punto flotante y $\mathbf{x}_2 = \mathbf{0}$. Este comportamiento bidimensional se generaliza con claridad: en cualquier cuadrática definida positiva de dimensión $d$ con búsquedas lineales exactas, cada ecuación de la secante sigue cumpliéndose tras las actualizaciones posteriores, y los pasos son mutuamente $\mathbf{A}$-conjugados ($\mathbf{s}_i^\top\mathbf{A}\mathbf{s}_j = 0$ para $i \neq j$). Al cabo de $d$ pasos, $\mathbf{M}_d\mathbf{A} = \mathbf{I}$ y BFGS alcanza el minimizador exacto (ejercicio :exref:`ex_mdl-gradient-based-optimization-bfgs-quadratic`).

<!--en:ffc8f0b3-->
La terminación finita, sin embargo, se cumple específicamente para cuadráticas con búsquedas lineales exactas y no debe tomarse como una garantía general. En objetivos no cuadráticos, las búsquedas lineales son inexactas, la hessiana real varía de un paso a otro y los gradientes estocásticos corrompen $\mathbf{y}_k$: la diferencia entre dos gradientes de minilote suele estar dominada por el ruido de muestreo más que por la curvatura. Además, el método BFGS completo almacena una matriz densa de $d \times d$. **L-BFGS** evita ese costo de memoria al conservar solo los $m$ pares secantes más recientes y aplicar la aproximación resultante de la inversa de la hessiana (una identidad escalada más una corrección de rango como máximo $2m$) en tiempo y memoria $O(md)$ :cite:`Liu.Nocedal.1989`. Funciona muy bien en problemas deterministas de escala media, aunque resulta poco práctico cuando el ruido independiente de cada minilote vuelve poco fiables las diferencias de gradientes.

<!--en:7422edf9-->
## Regiones de confianza

<!--en:68dacd73-->
El método de Newton se desvió en $(0.5, 0.3)$ porque confió en su modelo cuadrático local en todo el espacio. Ese modelo se construyó a partir de las derivadas en un único punto y solo refleja fielmente a $f$ en sus proximidades. Un método de región de confianza toma esta limitación al pie de la letra: conserva toda la información de curvatura, incluidas las direcciones de curvatura negativa, y acota en cambio el paso a una región donde el modelo resulta fiable.

<!--en:241c8585-->
### El subproblema

<!--en:1764bdfd-->
En $(0.5, 0.3)$, el modelo cuadrático de $\tfrac12 x^2 + \cos y$ tiene curvatura $-0.955$ a lo largo de $y$. Como se curva hacia abajo sin cota, no tiene sentido pedir su mínimo sin restricciones. Un **método de región de confianza** minimiza en cambio el modelo cuadrático dentro de una bola de radio $\Delta_k$, que representa hasta dónde creemos que se mantiene válida la aproximación:

<!--en:304c8522-->
Aquí $\mathbf{B}_k$ es la hessiana exacta o una aproximación simétrica a ella. Restringir $\mathbf{p}$ a una bola cerrada garantiza que exista un minimizador incluso cuando $\mathbf{B}_k$ tiene valores propios negativos, porque toda función continua alcanza un mínimo en un conjunto compacto. Mejor aún, las soluciones exactas de este problema con restricciones admiten una caracterización muy limpia.

<!--en:30837a6e-->
**Proposición (solución del subproblema).** *Un paso $\mathbf{p}$ con $\|\mathbf{p}\| \le \Delta$ resuelve la :eqref:`eq_mdl-opt-trust-region` si y solo si existe un $\tau \ge 0$ tal que*

<!--en:ec7fd0da-->
Este resultado es el teorema 4.1 de :citet:`Nocedal.Wright.2006`; el ejercicio :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` demuestra la suficiencia de estas condiciones. Geométricamente, la región de confianza suma un desplazamiento uniforme $\tau$ a cada valor propio de $\mathbf{B}$, lo justo para que la cuadrática desplazada sea convexa. Se presentan dos casos. Cuando $\mathbf{B}$ es definida positiva y el paso de Newton sin restricciones ya cae dentro de la bola, tenemos $\tau = 0$ y damos el paso de Newton. En caso contrario, la solución se sitúa en la frontera $\|\mathbf{p}\| = \Delta$, y $\tau$ es la raíz de la ecuación escalar $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ en $\tau > -\lambda_{\min}(\mathbf{B})$, donde el miembro izquierdo decrece estrictamente a medida que $\tau$ crece.

<!--en:004edda7-->
Esta ecuación escalar solo carece de raíz en el *caso difícil* (en inglés, hard case) degenerado, cuando $\mathbf{g}$ es ortogonal a los vectores propios asociados al menor valor propio de $\mathbf{B}$ (que se explora en el apartado d del ejercicio :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle`). Como veremos en la :numref:`sec_mdl-constrained-optimization-duality`, el desplazamiento $\tau$ es el multiplicador de Lagrange que impone la restricción $\tfrac12\|\mathbf{p}\|^2 \le \tfrac12\Delta^2$.

<!--en:4b290ee5-->
Entre iteraciones, el radio $\Delta_k$ se adapta según lo bien que el modelo haya predicho el descenso real de $f$. Tras resolver la :eqref:`eq_mdl-opt-trust-region`, formamos el cociente entre el descenso real y el descenso predicho:

<!--en:eada3770-->
Un cociente cercano a $1$ indica que el modelo cuadrático se ajustó bien a la función objetivo. En la siguiente implementación, aceptamos el paso siempre que $r_k > 0.1$. De forma independiente, reducimos el radio a $\Delta \leftarrow \Delta/4$ cuando $r_k < \tfrac14$, y lo duplicamos cuando $r_k > \tfrac34$ y el paso alcanzó la frontera $\|\mathbf{p}_k\| = \Delta_k$.

<!--en:0cb55930-->
### El paso de región de confianza en un punto de silla

<!--en:e8888092-->
Calculemos a mano un paso de región de confianza en $(0.5, 0.3)$ con $\Delta = 0.5$. En este punto, $\mathbf{g} = (0.5, -0.296)$ y $\mathbf{B} = \mathrm{diag}(1, -0.955)$. Para que $\mathbf{B} + \tau\mathbf{I}$ sea semidefinida positiva se requiere $\tau \ge 0.955$, por lo que $\tau = 0$ es imposible y el paso debe situarse en la frontera de la bola. El sistema de optimalidad da $(1 + \tau)p_1 = -0.5$ y $(\tau - 0.955)p_2 = 0.296$ sujeto a $p_1^2 + p_2^2 = 0.25$, cuya solución es $\tau \approx 1.60$ y $\mathbf{p} \approx (-0.19, 0.46)$. Al desplazarnos a $(0.31, 0.76)$, $f$ baja de $1.080$ a $0.771$. Como el modelo predijo un descenso de $0.316$ y el descenso real es de $0.309$, el cociente es $r = 0.98$, por lo que el paso se acepta y el radio se duplica. Lo decisivo es que el paso de región de confianza *se aleja* del punto de silla a lo largo de la dirección de curvatura negativa en la que el modelo desciende, mientras que el paso de Newton sin restricciones $(-0.5, -0.31)$ avanzaba directamente hacia él.

<!--en:c3ed8ad5-->
Para ver adónde conduce esta solución del subproblema a lo largo de varias iteraciones, implementamos primero `tr_step(g, B, Delta)`, que devuelve el paso de Newton sin restricciones cuando $\mathbf{B} \succ \mathbf{0}$ y $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$, y en caso contrario aplica bisección sobre $\tau$ hasta que $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$:

<!--en:d307f7bd-->
Desde $\mathbf{x} = (0.5, 0.3)$ con $\Delta = 0.5$, ejecutamos ahora seis iteraciones de región de confianza sobre $f_s$ y mostramos en cada paso el iterado, el valor del objetivo, la norma del paso $\|\mathbf{p}\|$, el desplazamiento $\tau$, el cociente de concordancia $r$ y el radio $\Delta$:

<!--en:11ee997e-->
La primera fila coincide con el cálculo a mano. El radio se duplica de $0.5$ a $1$ y luego a $2$, mientras que el tercer paso (con cociente $0.41$) se acepta sin modificar el radio. Para el tercer iterado, $(0.18, 1.75)$, el algoritmo ya ha entrado en la cuenca donde la hessiana es definida positiva. A partir del siguiente iterado, el paso de Newton sin restricciones cabe dentro de la bola de la región de confianza con $\tau = 0$, de modo que el método se convierte de forma natural en el método de Newton y converge cuadráticamente al mínimo $(0, \pi)$ con $f = -1$. Bastan seis iteraciones; la :numref:`fig_mdl-opt-trust-region-saddle` contrasta ambas trayectorias.

<!--en:e65c793e-->
![El método de Newton y un método de región de confianza desde $(0.5,0.3)$ en $\tfrac12 x^2 + \cos y$, donde la hessiana es $\mathrm{diag}(1,-0.96)$. (a) El modelo cuadrático local forma una superficie de silla: el paso de Newton se mueve hacia su punto estacionario, mientras que minimizar el modelo sobre la bola de radio $\Delta = 0.5$ sigue la dirección de curvatura negativa y se aleja del punto de silla. (b) El método de Newton converge cuadráticamente al punto de silla $(0,0)$ con $f = 1$, mientras que el método de región de confianza (mostrado con su radio inicial) alcanza el mínimo $(0,\pi)$ con $f = -1$ en seis pasos a medida que su radio se expande por $0.5, 1, 2$.](../img/mdl-opt-trust-region-saddle.svg)

<!--en:03fa4ae5-->
Resolver con exactitud el subproblema de región de confianza requiere factorizar $\mathbf{B}_k + \tau\mathbf{I}$ para cada valor de prueba de $\tau$. Las implementaciones a gran escala lo resuelven en cambio de forma aproximada mediante productos hessiana-vector, cada uno con un costo similar al de una sola evaluación del gradiente (:numref:`sec_mdl-matrix-calculus-autodiff`). Incluso con esa aceleración, ni BFGS ni los métodos de región de confianza sustituyen al descenso de gradiente estocástico en objetivos grandes y ruidosos de aprendizaje profundo.

<!--en:9d50f73c-->
El punto de silla de $\tfrac12 x^2 + \cos y$ ha hecho tropezar ya a dos optimizadores: el descenso de gradiente se estancó en él al partir de la recta $y = 0$, y el método de Newton fue directo hacia él desde un punto genérico. Una región de confianza logra escapar, pero solo al contrastar cada modelo local con la función objetivo real. Sin embargo, existe una amplia clase de funciones en las que ninguna de estas precauciones resulta necesaria: funciones sin puntos de silla ni cuencas espurias, y donde todo punto estacionario es un mínimo global. Identificar esas funciones es el tema de la :numref:`sec_mdl-convexity`.

<!--en:30ac03ff-->
## Resumen

<!--en:0300390b-->
El método de Newton minimiza un modelo cuadrático local de $f$ en cada
iteración. Resuelve cualquier función cuadrática definida positiva en un solo
paso, sin importar el número de condición, y cerca de un minimizador con una
hessiana definida positiva y lipschitziana eleva el error al cuadrado en cada
paso. Esa rapidez conlleva dos obstáculos: cada paso exige $O(d^2)$ de memoria
y $O(d^3)$ operaciones, muy por encima de lo que puede permitirse una red
neuronal, y los puntos de silla atraen el paso sin restricciones con la misma
fuerza que los mínimos. BFGS evita las segundas derivadas explícitas al
reconstruir la hessiana inversa a partir de las diferencias de pasos y
gradientes anteriores, y la recupera por completo en $d$ pasos en una función
cuadrática de dimensión $d$. Los métodos de región de confianza hacen seguro el
uso de cualquier modelo cuadrático: confinan cada paso a una bola, comparan la
disminución prevista con la real de $f$ y amplían o reducen la bola en
consecuencia.

<!--en:2294243a-->
## Ejercicios

<!--en:0cf47e1b-->
1. **Reparametrización y precondicionamiento.** Sea $\mathbf{T}$ una matriz
   invertible y $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$, de modo que
   $\mathbf{x} = \mathbf{T}\mathbf{y}$ es un cambio de coordenadas.
    1. Exprese $\nabla h$ y $\nabla^2 h$ mediante las derivadas de $f$.
       Demuestre que los iterados de Newton de la :eqref:`eq_mdl-opt-newton-step`
       para $h$, iniciados en $\mathbf{y}_0 = \mathbf{T}^{-1}\mathbf{x}_0$,
       satisfacen $\mathbf{y}_k = \mathbf{T}^{-1}\mathbf{x}_k$, donde
       $\mathbf{x}_k$ son los iterados de Newton para $f$.
    1. Ejecute descenso de gradiente con tamaño de paso $\eta$ sobre $h$ y
       transforme de vuelta cada iterado mediante
       $\mathbf{x}_k = \mathbf{T}\mathbf{y}_k$. Demuestre que los iterados
       transformados siguen
       $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$
       para una matriz definida positiva $\mathbf{P}$, y halle $\mathbf{P}$.
       Según el ejercicio
       :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b, esta es la
       dirección de máximo descenso en la norma $\|\cdot\|_{\mathbf{P}}$.
       ¿Cómo se expresa $\|\mathbf{x}\|_{\mathbf{P}}$ en las coordenadas
       $\mathbf{y}$?
    1. Para $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$ con
       $\mathbf{A} = \mathrm{diag}(1, 1000)$, la función cuadrática con
       $\kappa = 1000$ de la subsección sobre el método de Newton, halle una
       matriz diagonal $\mathbf{T}$ para la cual el descenso de gradiente sobre
       $h$ con $\eta = 1$ alcance el minimizador en un solo paso. ¿Qué requiere
       construir una matriz $\mathbf{T}$ así para una matriz $\mathbf{A}$
       definida positiva general?
   :exlabel:`ex_mdl-gradient-based-optimization-newton-show-that-any`

<!--en:69a8e86d-->
1. [code] **BFGS en una función cuadrática.** ● Sea
   $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} - \mathbf{b}^\top\mathbf{x}$
   con $\mathbf{A}$ definida positiva, y ejecute BFGS según la
   :eqref:`eq_mdl-opt-bfgs` con búsquedas lineales exactas partiendo de
   $\mathbf{M}_0 = \mathbf{I}$.
    1. Demuestre que una búsqueda lineal exacta a lo largo de $\mathbf{p}_k$ da
       $\nabla f(\mathbf{x}_{k+1})^\top\mathbf{p}_k = 0$, y que
       $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$.
    1. Demuestre la propiedad hereditaria: si
       $\mathbf{M}_k\mathbf{y}_j = \mathbf{s}_j$ para todo $j < k$ y los pasos
       $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$, $\mathbf{s}_k$ son
       $\mathbf{A}$-conjugados, entonces
       $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$ para todo $j \le k$.
       (Sugerencia:
       $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$
       para $j < k$). Concluya que tras $d$ pasos linealmente independientes se
       cumple $\mathbf{M}_d\mathbf{A} = \mathbf{I}$.
    1. Ejecute el bucle de BFGS del texto en dimensión $d = 6$, sobre una
       función cuadrática rotada aleatoriamente con valores propios de $1$ a
       $1000$. Imprima
       $\max_{j \le k}\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\|$ después
       de cada paso y confirme que se mantiene al nivel del error de redondeo y
       que $\mathbf{M}_6 = \mathbf{A}^{-1}$. ¿A qué distancia del minimizador
       queda el descenso de gradiente con su mejor paso fijo tras los mismos
       seis gradientes?
    1. La actualización simétrica de rango uno
       $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}}$
       también satisface la ecuación de la secante. Demuestre mediante un
       ejemplo de $2 \times 2$ que no tiene por qué mantenerse definida positiva
       aunque $\mathbf{y}^\top\mathbf{s} > 0$, e indique cuál de las dos
       comprobaciones del texto falla en este caso.
   :exlabel:`ex_mdl-gradient-based-optimization-bfgs-quadratic`

<!--en:d83e27a0-->
1. [code] **Región de confianza en un punto de silla.** ● Considere el modelo
   $m(\mathbf{p}) = \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top\mathbf{B}\mathbf{p}$
   con $\mathbf{B} = \mathrm{diag}(1, -1)$ y
   $\mathbf{g} = (\tfrac12, -\tfrac{3}{10})$.
    1. Demuestre que $m$ no está acotado inferiormente en $\mathbb{R}^2$ y que
       el punto de Newton
       $-\mathbf{B}^{-1}\mathbf{g} = (-\tfrac12, -\tfrac{3}{10})$ es un punto de
       silla de $m$ y no un mínimo.
    1. Demuestre que las condiciones de la proposición del subproblema son
       suficientes: si $(\mathbf{B} + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}$
       con $\tau \ge 0$, $\mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}$ y
       $\tau(\Delta - \|\mathbf{p}\|) = 0$, entonces todo
       $\|\mathbf{q}\| \le \Delta$ satisface
       $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\|\mathbf{p}\|^2 - \|\mathbf{q}\|^2) \ge m(\mathbf{p})$.
       (Sugerencia: desarrolle $m(\mathbf{q}) - m(\mathbf{p})$ alrededor de
       $\mathbf{p}$ y use $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$).
    1. Para $\Delta = \tfrac12$, halle $\tau \ge 1$ por bisección en
       $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ (la
       respuesta es $\tau \approx 1.65$, $\mathbf{p} \approx (-0.19, 0.46)$) y
       compruebe que el paso aumenta la coordenada con curvatura negativa,
       mientras que el paso de Newton la disminuye.
    1. Sustituya $\mathbf{g}$ por $(\tfrac12, 0)$. Demuestre que
       $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \tfrac12/(1 + \tau) \le \tfrac14$
       para todo $\tau > 1$, de modo que la ecuación de la frontera no tiene
       solución con $\tau > 1$. Halle directamente los minimizadores en la bola
       (tienen $\tau = 1$ y $p_2 = \pm\sqrt{\Delta^2 - p_1^2}$) y explique en
       una frase qué hace la bola con una dirección de curvatura negativa que el
       gradiente no ve.
   :exlabel:`ex_mdl-gradient-based-optimization-trust-region-saddle`

<!--en:72a34797-->
[Discusiones](https://d2l.discourse.group/t/36879)

<!--en:171a968a-->
Métodos de curvatura: Newton, cuasi-Newton y regiones de confianza<br>**Paso de Newton · invariancia afín · convergencia cuadrática · BFGS · subproblema de región de confianza**

<!--en:3cdc8bb0-->
::: {.slide title="Respetar la curvatura frente a modelarla"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:2d402d5c-->
En $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ desde $(1, 1)$, modelar la curvatura transforma el número de iteraciones:

<!--en:46a3c113-->
- **Descenso de gradiente ($6{,}908$ pasos):** Usa un único tope escalar $L = 1000$, de modo que el eje empinado limita $\eta < 2/L$ mientras el eje plano avanza con lentitud.

<!--en:0db2f273-->
- **Momentum de bola pesada ($315$ pasos):** Usa $\mu = 1, L = 1000$ para igualar el decaimiento de los modos a $\sqrt{\kappa}$.

<!--en:ead6e19d-->
- **Método de Newton ($1$ paso):** Usa la hessiana completa $\nabla^2 f = \mathrm{diag}(1, 1000)$ para reescalar cada coordenada según su curvatura exacta.

<!--en:b06b5fe4-->
::: {.slide title="El modelo de Taylor de segundo orden y el paso de Newton"}

<!--en:e5b15e13-->
[Método de Newton]{.kicker}

<!--en:073b4e08-->
El **método de Newton** minimiza la aproximación cuadrática local de Taylor $m_k(\mathbf{p})$ alrededor de $\mathbf{x}_k$:

<!--en:8e8c69f3-->
- **Mínimo único del cuenco:** Cuando $\nabla^2 f(\mathbf{x}_k) \succ \mathbf{0}$, imponer $\nabla m_k(\mathbf{p}) = \mathbf{0}$ da $\mathbf{x}_{k+1} = \mathbf{x}_k - (\nabla^2 f(\mathbf{x}_k))^{-1}\nabla f(\mathbf{x}_k)$.

<!--en:166bbdf5-->
- **Paso unitario natural:** La hessiana inversa fija automáticamente tanto la dirección como las unidades físicas del paso ($\eta = 1$).

<!--en:e55b00e6-->
::: {.slide title="Descenso más pronunciado precondicionado y geometría"}

<!--en:e5b15e13-2-->
[Método de Newton]{.kicker}

<!--en:0e7a74c4-->
Para cualquier precondicionador simétrico definido positivo $\mathbf{P} \succ \mathbf{0}$, el paso $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ es el descenso más pronunciado en la norma de Mahalanobis $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\mathbf{d}}$:

<!--en:40cefbac-->
- **Unifica familias de optimización:** $\mathbf{P} = \mathbf{I}$ recupera GD; una matriz diagonal $\mathbf{P}$ da AdaGrad/Adam; $\mathbf{P} = \nabla^2 f(\mathbf{x}_k)$ da el método de Newton.

<!--en:a8ecd584-->
::: {.slide title="La invariancia afín elimina el número de condición"}

<!--en:e5b15e13-3-->
[Método de Newton]{.kicker}

<!--en:40d8837e-->
Bajo cualquier cambio de coordenadas invertible $\mathbf{x} = \mathbf{T}\mathbf{y}$ con $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$, el gradiente y la hessiana se transforman como $\nabla h = \mathbf{T}^\top \nabla f$ y $\nabla^2 h = \mathbf{T}^\top \nabla^2 f\,\mathbf{T}$, por lo que:

<!--en:92314ebd-->
- **Invariancia total respecto a $\kappa$:** Como $\mathbf{T} = \mathbf{A}^{-1/2}$ transforma cualquier valle cuadrático alargado $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ en una esfera isótropa ($\kappa = 1$), la trayectoria de Newton es completamente insensible al número de condición.

<!--en:0fe5252c-->
::: {.slide title="Convergencia cuadrática local: descomposición del error"}

<!--en:92320639-->
[Demostración de convergencia]{.kicker}

<!--en:ff9d50c3-->
Cerca de un minimizador no cuadrático $\mathbf{x}^\star$ donde $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, ¿con qué rapidez disminuye el error $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$?

<!--en:7b2701b3-->
- **Paso 1: Expresar el nuevo error mediante la hessiana en $\mathbf{x}_k$:** Restar $\mathbf{x}^\star$ de la actualización de Newton y sacar factor común $(\nabla^2 f_k)^{-1}$:
  $$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\Big[\nabla^2 f_k\,\mathbf{e}_k - \big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\Big]$$

<!--en:ea1e47b4-->
- **Paso 2: Aplicar el teorema fundamental del cálculo:** Escribir la diferencia de gradientes como una integral de la hessiana a lo largo del segmento $\mathbf{x}^\star + t\mathbf{e}_k$:
  $$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$$

<!--en:0d5d7ed3-->
- **Paso 3: Combinar dentro de la integral:** El residuo entre corchetes es $\int_0^1 \big[\nabla^2 f(\mathbf{x}_k) - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$.

<!--en:dd09816c-->
::: {.slide title="Convergencia cuadrática local: duplicación de cifras"}

<!--en:92320639-2-->
[Demostración de convergencia]{.kicker}

<!--en:8b88cef0-->
Cuando $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ y $\nabla^2 f$ es $L_2$-Lipschitz cerca de $\mathbf{x}^\star$, el residuo integral es a lo sumo $\tfrac{L_2}{2}\|\mathbf{e}_k\|^2$:

<!--en:d82b1cf1-->
- **Duplicación de cifras exactas:** Una vez que el error escalado cumple $\frac{L_2}{2\mu}\|\mathbf{e}_k\| < 10^{-1}$, cada paso de Newton eleva el error al cuadrado ($10^{-1} \to 10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$).

<!--en:6597604e-->
- **Newton amortiguado:** Lejos de $\mathbf{x}^\star$, el retroceso de Armijo a lo largo de $\mathbf{p}_k$ garantiza el descenso y acepta automáticamente $\alpha_k = 1$ cerca de $\mathbf{x}^\star$.

<!--en:d6437345-->
::: {.slide title="Método de Newton en valles y en la pérdida logística"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:0451e1a4-->
Se prueba el método de Newton en la función cuadrática con $\kappa = 1000$ dada por $\mathrm{diag}(1, 1000)$ y en una regresión logística con regularización $\ell_2$ ($n = 200$ ejemplos, $d = 5$ pesos, $\nu = 0.1$):

<!--en:09fd8e35-->
- En el valle con $\kappa = 1000$, $1$ paso de Newton sustituye a $6{,}908$ pasos de descenso de gradiente.

<!--en:df6d91a3-->
- En la pérdida logística no cuadrática, $\|\nabla f\|$ se eleva al cuadrado en cada paso ($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-3}$ $\to$ $10^{-6}$ $\to$ $10^{-11}$ $\to$ $10^{-17}$) e iguala $4{,}000$ pasos de descenso de gradiente en $6$ resoluciones de sistemas lineales.

<!--en:9313d397-->
::: {.slide title="Por qué el método de Newton exacto falla a escala del aprendizaje profundo"}

<!--en:bd602953-->
[Costo computacional]{.kicker}

<!--en:fe17f1b1-->
- **Memoria cuadrática y cómputo cúbico:** Almacenar $\nabla^2 f(\mathbf{x}_k)$ cuesta $O(d^2)$ de memoria y resolver $(\nabla^2 f_k)\mathbf{p}_k = -\mathbf{g}_k$ cuesta $O(d^3)$ operaciones de punto flotante por paso.

<!--en:99761b6d-->
- **Barrera de escala:** Manejable para una capa lineal con $d = 10^4$ ($400\text{ MB}$), pero una red convolucional o un ViT con $d = 10^8$ requiere $40\text{ PB}$ y un LLM con $d = 10^{11}$ requiere $10^{33}\text{ FLOPs}$.

<!--en:f41441c1-->
- **Solución:** Actualizaciones cuasi-Newton de baja memoria (L-BFGS) y precondicionadores diagonales o de Kronecker.

<!--en:4c7e7f6a-->
::: {.slide title="Atracción hacia puntos de silla en superficies no convexas"}

<!--en:4585c242-->
[Dificultades no convexas]{.kicker}

<!--en:c1828f25-->
Como el método de Newton salta a $\nabla m_k(\mathbf{p}) = \mathbf{0}$, se ve atraído hacia puntos de silla y máximos siempre que $\nabla^2 f$ tiene valores propios negativos:

<!--en:9852ee79-->
- **Paso en sentido contrario:** En $f(x,y) = \tfrac12 x^2 + \cos y$ en $(0.5, 0.3)$, dividir $-\sin y$ por $f_{yy} = -\cos y < 0$ invierte el signo de la actualización y arrastra a Newton cuesta arriba hacia el punto de silla $(0, 0)$.

<!--en:89279411-->
::: {.slide title="Newton frente al descenso de gradiente cerca de un punto de silla"}

<!--en:4585c242-2-->
[Dificultades no convexas]{.kicker}

<!--en:561ee039-->
Al iniciar ambos métodos en $(0.5, 0.3)$ sobre $f(x, y) = \tfrac12 x^2 + \cos y$, se observa cómo un modelo local más rico puede converger a un punto estacionario peor:

<!--en:a6534960-->
El método de Newton se ve arrastrado hacia el punto de silla $(0, 0)$ con $f = 1$ en tres pasos, mientras que el descenso de gradiente ($\eta = 1$) sigue el gradiente negativo cuesta abajo hasta el mínimo global $(0, \pi)$ con $f = -1$.

<!--en:96f4d0c5-->
::: {.slide title="Inferencia de la curvatura a partir de gradientes: regla de la secante"}

<!--en:0666593d-->
[Métodos cuasi-Newton]{.kicker}

<!--en:8d95ab26-->
En 1D, el **método de la secante** estima $f''(x_k)$ a partir de los dos últimos gradientes:

<!--en:5edd0033-->
- **Convergencia superlineal:** Los errores cumplen $e_{k+1} \approx C e_k e_{k-1}$, y las cifras exactas se multiplican por la razón áurea $\approx 1.618$ en cada paso usando solo primeras derivadas.

<!--en:cc0e7763-->
::: {.slide title="La ecuación de la secante multivariante y BFGS"}

<!--en:0666593d-2-->
[Métodos cuasi-Newton]{.kicker}

<!--en:bd38ed44-->
En $d$ dimensiones, un **método cuasi-Newton** mantiene una aproximación simétrica definida positiva $\mathbf{M}_k \approx (\nabla^2 f(\mathbf{x}_k))^{-1}$ y la actualiza a partir del paso observado y la diferencia de gradientes:

<!--en:d1377c59-->
- **La ecuación de la secante:** En una cuadrática $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$, por lo que se exige que $\mathbf{M}_{k+1}$ lleve $\mathbf{y}_k$ de vuelta a $\mathbf{s}_k$:
  $$\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k$$

<!--en:b4415e0d-->
- **La actualización BFGS:** Como $d$ ecuaciones no determinan de forma única una matriz simétrica de $d \times d$, **BFGS** selecciona la matriz simétrica más cercana a $\mathbf{M}_k$ (en una norma de Frobenius ponderada) que satisface $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$:
  $$\mathbf{M}_{k+1} = \big(\mathbf{I} - \gamma_k\mathbf{s}_k\mathbf{y}_k^\top\big)\,\mathbf{M}_k\,\big(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top\big) + \gamma_k\mathbf{s}_k\mathbf{s}_k^\top, \qquad \gamma_k = \frac{1}{\mathbf{y}_k^\top \mathbf{s}_k}$$

<!--en:03b83d92-->
::: {.slide title="Cómo conserva BFGS el carácter definido positivo"}

<!--en:0666593d-3-->
[Métodos cuasi-Newton]{.kicker}

<!--en:d7345a7e-->
Con $\mathbf{w} = (\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)\mathbf{z}$ y $\gamma_k = 1/(\mathbf{y}_k^\top\mathbf{s}_k)$, la forma cuadrática de BFGS es:

<!--en:cd00b45e-->
- **Borrado y escritura:** $(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)$ anula $\mathbf{y}_k$, y $+\gamma_k\mathbf{s}_k\mathbf{s}_k^\top$ escribe $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$.

<!--en:b9af28c9-->
- **Condición de curvatura:** Siempre que $\mathbf{M}_k \succ \mathbf{0}$ y $\mathbf{y}_k^\top\mathbf{s}_k > 0$ (impuesta por la búsqueda lineal de Wolfe), se garantiza que $\mathbf{M}_{k+1} \succ \mathbf{0}$.

<!--en:fd7c2ef7-->
::: {.slide title="BFGS recupera la inversa exacta de la hessiana en d pasos"}

<!--en:0666593d-4-->
[Métodos cuasi-Newton]{.kicker}

<!--en:cc93c9a1-->
En $\mathbf{A} = \mathrm{diag}(1, 10)$ desde $(1, 1)$ con $\mathbf{M}_0 = \mathbf{I}$ y búsqueda lineal exacta, BFGS explora la dirección empinada en el paso 1 y recupera $\mathbf{A}^{-1} = \mathrm{diag}(1, 0.1)$ con exactitud en el paso $d = 2$:

<!--en:85c20af9-->
- **L-BFGS para $d$ grande:** Almacenar una matriz densa $\mathbf{M}_k$ de $d \times d$ sigue costando $O(d^2)$ de memoria. **L-BFGS** almacena solo los $m$ pares más recientes $\{(\mathbf{s}_j, \mathbf{y}_j)\}$ y aplica $\mathbf{M}_k\mathbf{g}_k$ en tiempo y memoria $O(md)$, ideal para problemas deterministas aunque vulnerable al ruido de minilote en $\mathbf{y}_k$.

<!--en:7ec0f921-->
::: {.slide title="Métodos de región de confianza: acotar el radio del modelo"}

<!--en:7e615035-->
[Regiones de confianza]{.kicker}

<!--en:780aac47-->
El método de Newton cayó en el punto de silla de $\tfrac12 x^2 + \cos y$ porque confió en su aproximación local de Taylor en todo $\mathbb{R}^d$. Un **método de región de confianza** conserva el modelo cuadrático completo, incluidas las direcciones de curvatura negativa, pero restringe el paso $\mathbf{p}$ a una bola de radio $\Delta_k$:

<!--en:64d48c32-->
- **Siempre bien planteado:** Como la bola cerrada $\{\mathbf{p} : \|\mathbf{p}\| \le \Delta_k\}$ es compacta y $m_k$ es continua, siempre existe un minimizador global del subproblema, incluso cuando $\mathbf{B}_k = \nabla^2 f(\mathbf{x}_k)$ es indefinida o definida negativa.

<!--en:7321c6b9-->
- **Escape de puntos de silla:** A lo largo de cualquier vector propio de $\mathbf{B}_k$ con valor propio negativo, el modelo cuadrático se curva hacia abajo, por lo que minimizar $m_k$ dentro de la bola empuja automáticamente $\mathbf{p}$ hasta la frontera $\|\mathbf{p}\| = \Delta_k$, lejos del punto de silla.

<!--en:1c175282-->
::: {.slide title="Condiciones de optimalidad para la bola de región de confianza"}

<!--en:7e615035-2-->
[Regiones de confianza]{.kicker}

<!--en:f761d83d-->
Un vector $\|\mathbf{p}\| \le \Delta$ minimiza globalmente $m_k(\mathbf{p})$ dentro de la bola si y solo si existe $\tau \ge 0$ tal que:

<!--en:e254b72c-->
- **Interior ($\tau = 0$):** Cuando $\mathbf{B} \succ \mathbf{0}$ y $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$, se toma el paso de Newton puro.

<!--en:88b4d0f1-->
- **Frontera ($\tau > -\lambda_{\min}(\mathbf{B})$):** Desplaza todos los valores propios hacia arriba hasta que $\mathbf{B} + \tau\mathbf{I} \succ \mathbf{0}$ y $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$, e invierte las direcciones de curvatura negativa para escapar de los puntos de silla.

<!--en:2b44a7b4-->
::: {.slide title="Escape de un punto de silla con un paso de región de confianza"}

<!--en:7e615035-3-->
[Regiones de confianza]{.kicker}

<!--en:8d156676-->
Resolución a mano del subproblema de región de confianza en $\mathbf{x}_0 = (0.5, 0.3)$ para $f(x,y) = \tfrac12 x^2 + \cos y$ con radio $\Delta = 0.5$:

<!--en:d5e5b3dc-->
- **Derivadas locales:** $\mathbf{g} = (0.5, -0.296)$ y $\mathbf{B} = \mathrm{diag}(1, -0.955)$.

<!--en:f8fa9537-->
- **Umbral de positividad:** Exigir $\mathbf{B} + \tau\mathbf{I} = \mathrm{diag}(1 + \tau,\, \tau - 0.955) \succeq \mathbf{0}$ obliga a que $\tau \ge 0.955 > 0$, por lo que el paso debe situarse en la frontera $\|\mathbf{p}\| = 0.5$.

<!--en:80912560-->
- **Sistema en la frontera:** Resolver $(1 + \tau)p_1 = -0.5$ y $(\tau - 0.955)p_2 = 0.296$ sujeto a $p_1^2 + p_2^2 = 0.25$:
  $$\tau \approx 1.60, \qquad \mathbf{p} \approx (-0.19,\, +0.46), \qquad \mathbf{x}_1 = \mathbf{x}_0 + \mathbf{p} \approx (0.31,\, 0.76)$$

<!--en:72787237-->
- **Comparación con Newton:** El método de Newton sin restricciones avanzó a $(-0.5, -0.31)$ *hacia* el punto de silla $(0, 0)$, mientras que la matriz desplazada $(\mathbf{B} + \tau\mathbf{I}) \succ \mathbf{0}$ invierte el signo de $p_2$ y *se aleja* del punto de silla, lo que reduce $f$ de $1.080$ a $0.771$.

<!--en:d23d7de4-->
::: {.slide title="Control adaptativo del radio mediante el cociente de concordancia"}

<!--en:7e615035-4-->
[Regiones de confianza]{.kicker}

<!--en:1124b561-->
Tras calcular el paso candidato $\mathbf{p}_k$, el algoritmo compara la reducción real de la pérdida con la reducción predicha por el modelo cuadrático:

<!--en:01c8610b-->
- Cuando $r_k > 0.75$ en la frontera, $\Delta_k$ se duplica ($0.5 \to 1 \to 2$); una vez que el paso de Newton cabe dentro de la bola ($k \ge 3$), $\tau = 0$ y el método se convierte en Newton puro y alcanza $(0, \pi)$ en $6$ pasos.

<!--en:be2f2547-->
::: {.slide title="Comparación de trayectorias: Newton frente a región de confianza"}

<!--en:7e615035-5-->
[Regiones de confianza]{.kicker}

<!--en:ce0b7a3d-->
- **Panel (a): Superficie de silla local:** En $(0.5, 0.3)$, el modelo cuadrático $m_0(\mathbf{p})$ es una silla hiperbólica. Newton puro salta a su punto estacionario en el origen, mientras que minimizar $m_0$ dentro de la bola $\|\mathbf{p}\| \le 0.5$ sigue el eje $y$, que se curva hacia abajo.

<!--en:fc66f655-->
- **Panel (b): Trayectoria global:** La región de confianza escapa de la región indefinida en dos pasos, expande $\Delta$, da pasos de Newton puros ($\tau = 0$) a partir del cuarto paso y converge cuadráticamente al mínimo global $(0, \pi)$.

<!--en:a4e42d60-->
::: {.slide title="Repaso de conceptos: curvatura, costo y amortiguación"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:ab3740d8-->
Preguntas de repaso sobre los métodos de segundo orden y cuasi-Newton:

<!--en:e7825b8e-->
1. Si el método de Newton ha entrado en su cuenca de convergencia cuadrática con error escalado $\frac{L_2}{2\mu}\|\mathbf{e}_k\| = 10^{-1}$, ¿cuántos pasos de Newton se necesitan para alcanzar $10^{-8}$, en comparación con el descenso de gradiente con $\kappa = 10^3$?

<!--en:2a2faf18-->
2. En un subproblema de región de confianza con $\mathbf{B} = \mathrm{diag}(1, 4)$, $\mathbf{g} = (1, 4)$ y radio $\Delta = 2$, ¿cuáles son el multiplicador óptimo $\tau$ y el paso óptimo $\mathbf{p}$?

<!--en:1358f6eb-->
3. ¿Por qué requiere BFGS la condición de curvatura $\mathbf{y}_k^\top \mathbf{s}_k > 0$?

<!--en:a1c61764-->
**Respuestas:** **(1) 3 pasos de Newton:** El error escalado se eleva al cuadrado en cada paso ($10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-4}$ $\to$ $10^{-8}$). El descenso de gradiente con $\kappa = 10^3$ necesita $\approx 1{,}150$ pasos por dígito, es decir, unos **$8{,}050$ pasos** para siete dígitos. **(2) $\tau = 0$ y $\mathbf{p} = (-1, -1)$:** Aquí $\mathbf{B} \succ \mathbf{0}$ y el paso de Newton sin restricciones $-\mathbf{B}^{-1}\mathbf{g} = (-1, -1)$ tiene norma $\sqrt{2} \approx 1.414 < \Delta = 2$, por lo que cabe estrictamente dentro de la bola. **(3) Para mantener $\mathbf{M}_{k+1} \succ \mathbf{0}$:** En la forma cuadrática $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + (\mathbf{s}_k^\top\mathbf{z})^2 / (\mathbf{y}_k^\top\mathbf{s}_k)$, el carácter definido positivo se conserva si y solo si $\mathbf{y}_k^\top\mathbf{s}_k > 0$.

<!--en:9526d5ca-->
::: {.slide title="Resumen: métodos de segundo orden y de curvatura"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:250c6568-->
| Método | Paso / subproblema | Tasa de convergencia | Memoria y cómputo por paso | Papel y limitación en aprendizaje profundo |

<!--en:92089457-->
| **Newton puro** | $\mathbf{p}_k = -(\nabla^2 f_k)^{-1}\mathbf{g}_k$ | Cuadrática ($\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\|\mathbf{e}_k\|^2$), invariante afín | Memoria $O(d^2)$, resolución $O(d^3)$ | Prohibitivo para $d$ grande; atraído por puntos de silla |

<!--en:18679a90-->
| **Newton amortiguado** | $\mathbf{x}_k + \alpha_k \mathbf{p}_k$ con búsqueda lineal de Armijo | Descenso global si $\nabla^2 f_k \succ \mathbf{0}$; cuadrática local ($\alpha_k = 1$) | Memoria $O(d^2)$, resolución $O(d^3)$ | Evita sobrepasarse lejos de $\mathbf{x}^\star$; aún requiere $\nabla^2 f_k \succ \mathbf{0}$ |

<!--en:052258c2-->
| **BFGS / L-BFGS** | Actualización de rango 2 que resuelve $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ | Superlineal ($d$ pasos en una cuadrática de dimensión $d$) | BFGS: $O(d^2)$; L-BFGS: $O(md)$ | Estándar para ajustes deterministas de escala media; sensible al ruido de minilote |

<!--en:f6373c9a-->
| **Región de confianza** | $\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p})$ $\iff$ $(\mathbf{B}_k + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}_k$ | Escapa de puntos de silla de curvatura negativa; cuadrática local | Resolución del subproblema por paso | Motivó la amortiguación espectral ($\mathbf{B} + \tau\mathbf{I}$) en precondicionadores de segundo orden |
