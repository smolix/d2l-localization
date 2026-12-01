<!--en:df8214b0-->
# Descenso de gradiente y curvatura

<!--en:384ebabe-->
En la práctica, la tasa de aprendizaje (en inglés, learning rate) suele elegirse
por ensayo y error: escogemos un valor, observamos la pérdida y lo reducimos si
el entrenamiento diverge. Como cada paso avanza en sentido opuesto al gradiente
de la pérdida, el gradiente fija la dirección y la tasa de aprendizaje determina
únicamente la distancia. Sin embargo, una mala elección de esa distancia vuelve
el entrenamiento desesperadamente lento o inestable. ¿Hasta qué punto podemos
confiar en un paso a lo largo del gradiente y cuántas iteraciones nos impone ese
límite?

<!--en:3cda0bea-->
Una función de solo dos variables ya pone de manifiesto la dificultad.
Consideremos el cuenco elíptico $f(x, y) = \tfrac12(x^2 + 10\,y^2)$, cuya
curvatura es diez veces más pronunciada a lo largo de $y$ que a lo largo de $x$,
y partamos de $(2, 1)$, donde $f = 7$ y $\nabla f = (2, 10)$. Al dar un paso de
tamaño $\eta$ en sentido contrario al gradiente llegamos a
$(2 - 2\eta,\, 1 - 10\eta)$. Con $\eta = 0.01$, la pérdida apenas se mueve y
baja a $6.01$. Con $\eta = 0.1$, cae con fuerza hasta $1.62$. Con $\eta = 0.25$,
*aumenta* hasta $12.4$. Todos esos pasos apuntaban cuesta abajo; lo único que
cambió fue la longitud del paso.

<!--en:ab4f8d17-->
La culpable es la curvatura. Un paso lo bastante corto para resultar seguro a lo
largo del eje $y$, muy empinado, avanza con extrema lentitud a lo largo del eje
$x$, mucho más plano. Incluso la mejor tasa de aprendizaje fija necesita $69$
iteraciones para reducir el error en un factor de $10^6$ (seis dígitos de
precisión). Si ampliamos la razón de curvaturas a $1000$ (nuestro ejemplo a lo
largo del capítulo, $\tfrac12(x_1^2 + 1000\,x_2^2)$), el descenso de gradiente
necesita $6{,}908$ pasos. Añadir momentum rebaja ese recuento a $315$.
Trabajaremos a mano con el cuenco más suave, cuya hessiana $\mathrm{diag}(1, 10)$
facilita comprobar cada número, y citaremos los recuentos correspondientes para
el ejemplo más rígido que recorre el capítulo.

<!--en:8bf0f06f-->
Construimos el análisis en tres etapas. Primero, formalizamos la suavidad para
convertir la aproximación lineal local de la
:numref:`sec_mdl-multivariable_calculus` en una garantía sobre pasos finitos, lo
que conduce al lema de descenso (:eqref:`eq_mdl-opt-descent-lemma`). A
continuación, resolvemos el descenso de gradiente de forma exacta en funciones
cuadráticas, donde la razón de curvaturas surge como el número de condición y
fija el paso óptimo (:eqref:`eq_mdl-opt-optimal-step`). Por último, introducimos
el momentum y deducimos su ley de convergencia en $\sqrt\kappa$
(:eqref:`eq_mdl-opt-hb-rate`). A lo largo de esta sección, los métodos solo
respetan la curvatura sin modelarla; los métodos que la modelan directamente,
como el método de Newton, aparecen en la :numref:`sec_mdl-curvature-methods`.
Además, aquí suponemos gradientes exactos y dejamos los gradientes ruidosos del
entrenamiento por minilotes para la
:numref:`sec_mdl-stochastic-gradient-methods`. Todo el código que sigue utiliza
NumPy puro, de modo que cada actualización se puede leer directamente junto a su
ecuación.

<!--en:7ad2277a-->
## Direcciones de descenso y suavidad

<!--en:c6f64149-->
Cada paso de gradiente resuelve dos cuestiones: en qué dirección moverse y cuánto
avanzar. La primera tiene una respuesta inmediata a partir del desarrollo de
Taylor de primer orden. La segunda exige saber con qué rapidez puede cambiar el
propio gradiente, un supuesto que convierte una aproximación lineal local en una
garantía para pasos de longitud finita.

<!--en:2badfefb-->
### La dirección más pronunciada

<!--en:ffdb048f-->
En el ejemplo inicial avanzamos en la dirección $-\nabla f$ sin preguntarnos si
habría otra dirección mejor. Para ver por qué el gradiente negativo es la
elección natural, desarrollemos $f : \mathbb{R}^d \to \mathbb{R}$ hasta el
primer orden. Un paso pequeño de tamaño $\eta > 0$ a lo largo de una dirección
$\mathbf{d}$ cambia el valor de la función en

<!--en:085324e4-->
Hasta el primer orden, el cambio es $\eta$ veces la derivada direccional
$\nabla f(\mathbf{x})^\top \mathbf{d}$. Decimos que $\mathbf{d}$ es una
**dirección de descenso** en $\mathbf{x}$ siempre que
$\nabla f(\mathbf{x})^\top \mathbf{d} < 0$.

<!--en:f16c6ba1-->
**Proposición (direcciones de descenso y la más pronunciada).** *Sea $f$
diferenciable en $\mathbf{x}$ con $\nabla f(\mathbf{x}) \neq \mathbf{0}$.*

<!--en:f51e7d57-->
1. *Si $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$, entonces
   $f(\mathbf{x} + \eta\,\mathbf{d}) < f(\mathbf{x})$ para todo $\eta > 0$
   suficientemente pequeño.*

<!--en:915e23af-->
2. *Entre todos los vectores unitarios, la derivada direccional se minimiza de
   forma única en el gradiente negativo normalizado:*

<!--en:9fda6ef0-->
**Demostración.** Para la primera afirmación, definimos
$\varphi(\eta) = f(\mathbf{x} + \eta\,\mathbf{d})$. Por la regla de la cadena,
$\varphi'(0) = \nabla f(\mathbf{x})^\top \mathbf{d} < 0$, de modo que el
cociente de diferencias $(\varphi(\eta) - \varphi(0))/\eta$ es estrictamente
negativo para todo $\eta > 0$ suficientemente pequeño; por tanto,
$\varphi(\eta) < \varphi(0)$. Para la segunda afirmación, la desigualdad de
Cauchy-Schwarz da
$\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|\,\|\mathbf{d}\| = -\|\nabla f(\mathbf{x})\|$
para todo vector unitario $\mathbf{d}$, con igualdad si y solo si $\mathbf{d}$
es un múltiplo escalar negativo de $\nabla f(\mathbf{x})$. El único vector
unitario con esa propiedad es $-\nabla f(\mathbf{x})/\|\nabla f(\mathbf{x})\|$,
que alcanza la cota. $\blacksquare$

<!--en:11b66a64-->
En el cuenco inicial, la dirección unitaria más pronunciada en $(2, 1)$ es
$-(2, 10)/\sqrt{104} = (-0.196, -0.981)$, con pendiente
$-\|\nabla f\| = -10.198$. La dirección coordenada $(-1, 0)$ también apunta
cuesta abajo, pero con una pendiente mucho más suave de $-2$. De hecho, las
direcciones de descenso llenan todo el semiespacio abierto de vectores que
forman un ángulo agudo con $-\nabla f$; el gradiente negativo solo selecciona la
más pronunciada. Como este resultado rige las pendientes (el límite de pasos
arbitrariamente cortos), comprobamos a continuación con qué fidelidad predicen
esas pendientes la disminución real en un paso finito pequeño, $\eta = 0.01$,
para cuatro direcciones unitarias.

<!--en:ca1de743-->
Con $\eta = 0.01$, cada cambio real coincide con $\eta$ multiplicado por la
pendiente direccional con un margen del uno por ciento, de modo que el
modelo de primer orden es una guía fiable para pasos cortos. La diferenciabilidad
no promete nada más allá de eso: una disminución para pasos suficientemente
pequeños. Hasta qué punto deben ser pequeños esos pasos «suficientemente
pequeños» es la cuestión que abordamos a continuación.

<!--en:9cc17f4a-->
### Suavidad y el lema de descenso

<!--en:da9c59ce-->
El **descenso de gradiente** repite el paso de descenso más pronunciado con un
**tamaño de paso** (o tasa de aprendizaje) fijo $\eta > 0$:

<!--en:7a5226f7-->
A lo largo de esta sección, $k$ indexa las iteraciones y abreviamos
$\mathbf{g}_k = \nabla f(\mathbf{x}_k)$. El desarrollo de Taylor de primer orden
justificó la dirección $-\mathbf{g}_k$, pero no dice hasta dónde podemos confiar
en ella: en cuanto el iterado se desplaza lo suficiente como para que el
gradiente cambie de forma considerable, $\mathbf{g}_k$ deja de describir $f$.
Para certificar un tamaño de paso finito, necesitamos una cota sobre la rapidez
con la que puede variar el gradiente.

<!--en:6293e642-->
**Definición ($L$-suavidad).** Una función diferenciable $f$ es **$L$-suave** si
su gradiente cambia como máximo en $L$ por unidad de distancia:

<!--en:c415e265-->
Cuando $f$ es dos veces continuamente diferenciable, la $L$-suavidad equivale a
exigir que todos los valores propios de su hessiana pertenezcan a $[-L, L]$. Los
valores propios acotados implican la :eqref:`eq_mdl-opt-smoothness` al integrar
la hessiana a lo largo del segmento que une $\mathbf{y}$ con $\mathbf{x}$, y el
recíproco se obtiene tomando el límite de un cociente de diferencias (ejercicio
:exref:`ex_mdl-gradient-based-optimization-smoothness-constants`a). En resumen,
$L$ acota la curvatura en todas las direcciones. El cuenco inicial tiene
hessiana constante $\mathrm{diag}(1, 10)$, por lo que $L = 10$. En cambio, una
función cuya curvatura crece sin cota carece de una constante de suavidad global:
$\tfrac14 x^4$ tiene $f''(x) = 3x^2$, de modo que no existe ningún $L$ global
finito. Abordaremos ese caso enseguida mediante la búsqueda lineal con retroceso
(en inglés, backtracking line search).

<!--en:71281cbf-->
La suavidad convierte el plano tangente local en una cota superior global, un
techo cuadrático:

<!--en:3edee3cc-->
Geométricamente, la gráfica de $f$ nunca puede elevarse por encima de su plano
tangente en $\mathbf{x}$ más de $\tfrac{L}{2}$ veces la distancia al cuadrado.
Antes de demostrar esta desigualdad, sustituyamos un paso de gradiente
$\mathbf{y} = \mathbf{x} - \eta\,\mathbf{g}$ y observemos cómo compiten los dos
términos. La disminución lineal de primer orden $\eta\,\|\mathbf{g}\|^2$ crece de
forma proporcional a $\eta$, mientras que la penalización cuadrática por
curvatura $\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ crece como $\eta^2$. Para valores
pequeños de $\eta$, gana la disminución lineal; en $\eta = 2/L$, ambos términos
se cancelan exactamente.

<!--en:018bd01e-->
**Proposición (lema de descenso).** *Si $f$ es $L$-suave, entonces el paso de
gradiente de la :eqref:`eq_mdl-opt-gd-step` satisface*

<!--en:0e55d43e-->
*En particular, $f$ disminuye estrictamente siempre que $0 < \eta < 2/L$ y
$\mathbf{g}_k \neq \mathbf{0}$. La disminución garantizada se maximiza en
$\eta = 1/L$, donde
$f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$.*

<!--en:ef0294e1-->
**Demostración.** Primero establecemos el techo cuadrático de la
:eqref:`eq_mdl-opt-quadratic-ceiling`. Restringimos $f$ al segmento entre
$\mathbf{x}$ e $\mathbf{y}$ mediante
$\psi(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$ para $t \in [0, 1]$, de
modo que
$\psi'(t) = \nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x}))^\top (\mathbf{y} - \mathbf{x})$.
Al aplicar el teorema fundamental del cálculo, Cauchy-Schwarz y la condición de
Lipschitz de la :eqref:`eq_mdl-opt-smoothness`, obtenemos

<!--en:6ce317e1-->
Al sustituir el paso de gradiente $\mathbf{y} = \mathbf{x}_k - \eta\,\mathbf{g}_k$,
resulta

<!--en:97b8ac03-->
El factor $\eta(1 - L\eta/2)$ es estrictamente positivo si y solo si
$0 < \eta < 2/L$, y alcanza su máximo en $\eta = 1/L$. $\blacksquare$

<!--en:21f0cd1a-->
Observemos que la demostración solo compara gradientes entre $\mathbf{x}_k$ y
los puntos del segmento hacia $\mathbf{x}_{k+1}$, por lo que basta con que
$\nabla f$ sea $L$-Lipschitz en ese segmento. Pongamos a prueba el lema en el
cuenco inicial, donde $\|\mathbf{g}\|^2 = 104$ y $L = 10$. En
$\eta = 1/L = 0.1$, la cota garantiza $f \le 7 - 104/20 = 1.8$. En
$\eta = 0.01$, garantiza $f \le 7 - 104 \cdot 0.01 \cdot 0.95 = 6.012$. En
$\eta = 0.25 > 2/L$, el factor $1 - L\eta/2$ se vuelve negativo y la cota supera
el valor inicial, por lo que no ofrece ninguna garantía. ¿Hasta qué punto son
ajustadas estas cotas en comparación con los valores que alcanzan realmente los
tres pasos?

<!--en:509e9a9b-->
Para los dos pasos estables, las cotas son notablemente ajustadas: $6.0102$
queda justo por debajo de $6.012$, y $1.62$ se sitúa claramente por debajo de
$1.8$. En $\eta = 0.25$, la cota $13.5$ queda muy por encima del valor inicial
$f = 7$ y, en efecto, el paso se excede hasta $12.375$. La
:numref:`fig_mdl-opt-descent-lemma-slice` representa ambas curvas en función de
$\eta$. A lo largo de la dirección de búsqueda,
$\mathbf{g}^\top\mathrm{diag}(1, 10)\,\mathbf{g} = 1004$, de modo que el objetivo
real es la parábola $7 - 104\,\eta + 502\,\eta^2$, mientras que el techo
cuadrático es $7 - 104\,\eta + 520\,\eta^2$. Las dos parábolas se ciñen tanto
entre sí porque este gradiente apunta casi a lo largo del eje rígido, donde la
curvatura direccional es prácticamente $L$.

<!--en:9a138444-->
![El lema de descenso en el ejemplo inicial. A lo largo de $-\mathbf{g}$ desde $(2,1)$, el objetivo real es la parábola inferior y el techo cuadrático $f-\eta\|\mathbf{g}\|^2+\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ es la superior, tangente en $\eta=0$. Minimizar el techo en $\eta=1/L=0.1$ garantiza $f\le 1.8$, y el paso alcanza $1.62$. Más allá de $2/L=0.2$, el techo supera el valor inicial y no ofrece garantía alguna; en $\eta=0.25$, el objetivo sube a $12.4$.](../img/mdl-opt-descent-lemma-slice.svg)

<!--en:34f134c7-->
En suma, el paso $\eta = 1/L$ minimiza el techo cuadrático, y se garantiza que
$f$ permanece por debajo de ese techo. La
:numref:`sec_mdl-single_variable_calculus` desarrolla el mismo argumento
geométrico en una variable.

<!--en:c7df1c87-->
### Puntos estacionarios sin convexidad

<!--en:190a3f20-->
Sorprendentemente, el lema de descenso por sí solo, sin ningún supuesto de
convexidad, impone ya un límite cuantitativo en una ejecución larga: el gradiente
no puede permanecer grande para siempre.

<!--en:340e8d12-->
**Proposición (el descenso de gradiente encuentra puntos estacionarios
aproximados).** *Sea $f$ una función $L$-suave y acotada inferiormente por
$f_{\mathrm{low}}$, y apliquemos la :eqref:`eq_mdl-opt-gd-step` con
$\eta = 1/L$. Entonces, para todo $K \ge 1$,*

<!--en:03e6b2b2-->
**Demostración.** En $\eta = 1/L$, el lema de descenso se reescribe como
$\|\mathbf{g}_k\|^2 \le 2L\,(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1}))$. Al sumar
sobre $k = 0, \ldots, K-1$, el miembro derecho se simplifica en una suma
telescópica igual a
$2L\,(f(\mathbf{x}_0) - f(\mathbf{x}_K)) \le 2L\,(f(\mathbf{x}_0) - f_{\mathrm{low}})$.
Como el mínimo de $K$ números es a lo sumo su media, dividir por $K$ proporciona
la cota. $\blacksquare$

<!--en:15085452-->
Así, entre los primeros $K$ iterados, al menos uno tiene una norma del gradiente
al cuadrado de orden $O(1/K)$, sin usar nada más que una cota inferior de $f$ y
una constante de suavidad. Conviene tener presente que este resultado supone un
$L$ global; las redes ReLU no son suaves, de modo que para ellas la cota sirve
como modelo idealizado más que como garantía formal.

<!--en:80db5be2-->
Sin embargo, un gradiente pequeño no garantiza un mínimo. Consideremos
$f(x, y) = \tfrac12 x^2 + \cos y$, acotada inferiormente por $-1$ y $1$-suave
(su hessiana $\mathrm{diag}(1, -\cos y)$ tiene valores propios en $[-1, 1]$).
Iniciar el descenso de gradiente con $\eta = 1$ en $(1, 0)$ lleva $x$ a $0$ en
un solo paso y nunca modifica $y$, ya que $\partial f/\partial y = -\sin y$ se
anula en $y = 0$. El algoritmo se detiene en $(0, 0)$ con $f = 1$: un punto de
silla (en inglés, saddle point) donde $f$ se curva hacia arriba a lo largo de $x$
y hacia abajo a lo largo de $y$, lejos del verdadero valor mínimo $-1$ en
$(0, \pi)$. El teorema sigue siendo válido porque el gradiente se anula en el
punto de silla, pero no puede indicarnos a qué tipo de punto estacionario
llegamos. El estancamiento en sí es un accidente del punto de partida. Si en
cambio partimos de $(1, y_0)$ con cualquier $y_0 \neq 0$ pequeño, cada paso
$y \leftarrow y + \eta \sin y$ aleja $y$ de $0$ hasta que la ejecución se asienta
en un mínimo. En general, los puntos iniciales desde los que el descenso de
gradiente converge a un punto de silla con una dirección de curvatura negativa
forman un conjunto de medida cero (:numref:`subsec_opt-intro-saddles`), de modo
que una inicialización aleatoria lo evita, aunque los iterados pueden demorarse
en sus proximidades durante mucho tiempo. En los objetivos convexos el problema
no se plantea: todo punto estacionario es automáticamente un mínimo global
(:numref:`sec_mdl-convexity`).

<!--en:0e939d12-->
### Búsqueda lineal con retroceso

<!--en:4462ad16-->
Usar $\eta = 1/L$ presupone que conocemos $L$. En la práctica rara vez lo
conocemos e incluso cuando existe un $L$ global, la curvatura local varía a lo
largo del paisaje de la función de pérdida, lo que vuelve demasiado conservadora
una única constante global. Una **búsqueda lineal** (en inglés, line search)
adapta el tamaño de paso durante la ejecución. Dado un paso candidato $\eta$,
solo lo acepta si la disminución real alcanza al menos una fracción fija
$c \in (0, 1)$ de la disminución predicha por el modelo de primer orden: la
**condición de Armijo** (o condición de descenso suficiente) :cite:`Armijo.1966`:

<!--en:dc35ef3d-->
El miembro derecho es la predicción lineal de Taylor con su pendiente reducida
por un factor $c$. El **retroceso** parte de un paso de prueba optimista $\eta_0$
y divide $\eta$ repetidamente por la mitad hasta que se cumpla la
:eqref:`eq_mdl-opt-armijo`. Por el lema de descenso, la prueba se supera con
seguridad en cuanto $1 - L\eta/2 \ge c$, o equivalentemente
$\eta \le 2(1-c)/L$. Por consiguiente, el bucle siempre termina tras un número
finito de reducciones a la mitad y devuelve un paso
$\eta \ge \min\big(\eta_0,\, (1-c)/L\big)$ (dentro de un factor de dos del umbral
teórico) sin necesidad de conocer $L$ de antemano.

<!--en:f8be104c-->
Mejor aún, esta garantía solo exige $L$ en la región que los iterados visitan
realmente. Tomemos la función cuártica $f(x) = \tfrac14 x^4$, que no tiene $L$
global, partiendo de $x_0 = 3$ con $c = \tfrac12$. Como el retroceso nunca
aumenta $f$, todos los iterados permanecen en $[-3, 3]$, donde
$f''(x) = 3x^2 \le 27$. Un paso de prueba con $\eta \le 1/27$ lleva $x$ a
$x(1 - \eta x^2)$, valor comprendido entre $\tfrac23 x$ y $x$, lo que mantiene
todo el segmento dentro de $[-3, 3]$, de modo que $L = 27$ basta localmente. Dado
que la curvatura de la cuártica es pronunciada lejos del origen y se anula cerca
de cero, ningún tamaño de paso fijo único resulta adecuado para toda la
trayectoria. Comparemos ambas estrategias desde $x_0 = 3$: un paso fijo
$\eta = 0.3$ (que sería completamente seguro cerca del origen) y la búsqueda con
retroceso a partir de $\eta_0 = 1$.

<!--en:b9516343-->
El paso fijo diverge de inmediato: tras solo seis iteraciones,
$|x_6| \approx 6.5 \times 10^{103}$. Como la actualización
$x \mapsto x(1 - \eta x^2)$ reduce $|x|$ si y solo si $\eta x^2 < 2$, un paso
fijo desde $x_0 = 3$ converge para $\eta < 2/9 \approx 0.22$ y diverge por encima
de ese valor. Observemos que este umbral de estabilidad es $2/9$, no
$2/f''(x_0) = 2/27$; la regla $2/f''(x_0)$ corresponde a las funciones
cuadráticas. Un paso hacia el origen experimenta la media de $f''$ entre $0$ y
$x$ (que es $x^2$) en lugar de su valor máximo $3x^2$. El lema de descenso debe
protegerse frente a la peor curvatura a lo largo del segmento y, por tanto, solo
certifica un tercio del verdadero intervalo seguro.

<!--en:8bbb6eb0-->
El retroceso, en cambio, acepta $0.031$ en el primer paso. Su intento anterior,
$0.0625$, no supera la prueba de Armijo, que en esta cuártica se cumple si y
solo si $\eta x^2 \le 0.456$ (aproximadamente $\eta \le 0.05$ en $x_0 = 3$). A
medida que el iterado se acerca al origen y la curvatura se aplana, los pasos
aceptados crecen de forma automática ($0.0625, 0.125, 0.25, 0.5, 1.0$, cada uno
cercano a $0.3/x^2$) porque la búsqueda lineal sondea la curvatura local sobre la
marcha. El entrenamiento en aprendizaje profundo rara vez recurre al retroceso,
ya que la pérdida de un minilote es demasiado ruidosa para comparar dos pasos
candidatos de manera fiable y cada intento cuesta una pasada hacia adelante
adicional. En su lugar, el entrenamiento suele fijar el tamaño de paso de
antemano mediante una programación (:numref:`sec_scheduler`).

<!--en:c2afc66a-->
### Suavidad relajada y recorte de gradientes

<!--en:74d2d8d9-->
Una programación no puede reaccionar cuando el iterado entra en una región de
alta curvatura. La salvaguarda que emplea el entrenamiento ante esto es el
recorte de gradientes (en inglés, gradient clipping), y la función cuártica
muestra por qué funciona. La curvatura $f''(x) = 3x^2$ no está acotada, pero solo
es grande donde el gradiente $f'(x) = x^3$ también lo es: $3x^2 \le 4 + |x|^3$
para todo $x$. Una función dos veces diferenciable es **$(L_0, L_1)$-suave** si
su curvatura queda acotada de este modo por su gradiente
:cite:`Zhang.He.Sra.ea.2020`:

<!--en:a264463f-->
donde la norma de la izquierda es el mayor valor propio absoluto de la hessiana.
Al fijar $L_1 = 0$ se recupera la $L$-suavidad, y la cuártica cumple la
condición con $L_0 = 4$ y $L_1 = 1$. Bajo esta condición, el paso que puede
certificar el lema de descenso ya no es una constante $1/L$. Es de orden
$1/(L_0 + L_1\|\mathbf{g}\|)$: un paso fijo donde el gradiente es pequeño y una
*distancia* fija $\eta\,\|\mathbf{g}\|$ de orden $1/L_1$ donde es grande. El
recorte de gradientes, que sustituye $\mathbf{g}$ por
$\min(1, c/\|\mathbf{g}\|)\,\mathbf{g}$ para un umbral $c$, da pasos de esta
forma sin costo adicional. En la cuártica con $c = 1$, el paso $\eta = 0.3$ que
antes divergía desplaza ahora $x$ en $0.3$ por iteración hasta que $|x| \le 1$,
y a partir de ahí converge (ejercicio
:exref:`ex_mdl-gradient-based-optimization-relaxed-smoothness`).

<!--en:544a7560-->
## El modelo cuadrático y el número de condición

<!--en:59dcafc2-->
Al inicio prometimos explicar por qué un cuenco requiere $69$ pasos y otro
$6{,}908$. Ambas funciones objetivo son cuadráticas, y en una cuadrática
podemos resolver el descenso de gradiente en forma cerrada. Sorprendentemente,
el número de iteraciones se reduce a una única cantidad: el cociente entre la
mayor curvatura y la menor.

<!--en:0ecb335e-->
### Valles mal condicionados

<!--en:17992a6e-->
Antes de escribir ninguna expresión algebraica, observemos la
:numref:`fig_mdl-opt-gd-bowl-vs-valley`, que contrasta el descenso de gradiente
en dos funciones cuadráticas. En un cuenco redondo, los iterados avanzan casi en
línea recta hacia el mínimo. En un valle alargado, las paredes son empinadas
mientras que el fondo es plano: cualquier paso cercano al límite de estabilidad
que imponen las paredes cruza de largo el valle y rebota de una pared a otra,
mientras apenas avanza por el fondo. El resultado es la clásica trayectoria en
zigzag. (El valle mostrado usa $\mathrm{diag}(1, 20)$ con $\eta = 0.097$, justo
por debajo de su límite de estabilidad $0.1$, lo que produce los factores de
contracción indicados en el pie de figura.)

<!--en:4d3bf1db-->
![Descenso de gradiente en dos funciones cuadráticas $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$. Izquierda: en un cuenco bien condicionado, los iterados se dirigen casi en línea recta hacia el mínimo. Derecha: en un valle mal condicionado, un paso cercano al límite de estabilidad hace que el modo empinado sobrepase el mínimo y alterne de signo (factor $-0.94$), mientras que el eje lento se contrae solo por $0.90$ en cada paso.](../img/mdl-opt-gd-bowl-vs-valley.svg)

<!--en:5aed6a80-->
Las funciones cuadráticas merecen un análisis completo porque toda función
suave se comporta como una de ellas cerca de un mínimo estricto. Alrededor de un
minimizador $\mathbf{x}^\star$ con hessiana definida positiva $\mathbf{A}$, el
desarrollo de Taylor de segundo orden aproxima $f$ mediante
$f(\mathbf{x}^\star) + \tfrac12 (\mathbf{x}-\mathbf{x}^\star)^\top \mathbf{A}\, (\mathbf{x}-\mathbf{x}^\star)$.
Al trasladar el minimizador al origen y descartar la constante aditiva obtenemos
nuestro problema modelo:

<!--en:41e611fb-->
Su gradiente es $\mathbf{A}\mathbf{x}$ y su hessiana es $\mathbf{A}$, de modo
que su constante de suavidad es $L = \lambda_{\max}$. El cociente entre la mayor
curvatura y la menor,

<!--en:ac051a53-->
es el **número de condición** del problema. Vale $10$ para el cuenco
inicial $\mathrm{diag}(1, 10)$ y $10^3$ para el ejemplo a lo largo del capítulo.
Como $\mathbf{A}$ es simétrica y definida positiva, $\kappa$ coincide con el
cociente de valores singulares $\kappa(\mathbf{A})$ introducido en la
:numref:`subsec_mdl-condition-number`.

<!--en:b2a1dc71-->
### Contracción por modo y límite de estabilidad

<!--en:2a04ace3-->
El zigzag de la :numref:`fig_mdl-opt-gd-bowl-vs-valley` proviene directamente
del límite del tamaño de paso impuesto por la dirección más empinada. Para
determinar con precisión ese límite y ver cuánto frena la dirección plana,
resolvamos de forma exacta el descenso de gradiente en una función cuadrática,
empezando, como siempre, por una sola variable.

<!--en:d3250905-->
Tomemos $f(u) = \tfrac{\lambda}{2} u^2$ con $\lambda > 0$. Un paso de gradiente
lleva $u_k$ a $u_{k+1} = u_k - \eta\lambda u_k$, de modo que

<!--en:82e5f3fd-->
Cada iteración multiplica el error por el mismo factor escalar
$1 - \eta\lambda$. Hay convergencia si y solo si $|1 - \eta\lambda| < 1$, es
decir, $0 < \eta < 2/\lambda$. En el punto óptimo $\eta = 1/\lambda$, el iterado
llega a $0$ en un solo paso. Para $1/\lambda < \eta < 2/\lambda$, el factor es
negativo, por lo que $u_k$ cambia de signo en cada paso mientras disminuye hacia
cero. Para $\lambda = 10$, por ejemplo, $\eta = 0.1$ da el factor $0$,
$\eta = 0.19$ da $-0.9$ y $\eta = 0.21$ da $-1.1$, lo que diverge.

<!--en:99c3e351-->
La función cuadrática de dimensión $d$ conserva exactamente la misma estructura.
Como $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$, la actualización de la
:eqref:`eq_mdl-opt-gd-step` se convierte en

<!--en:3b20366c-->
Cada paso aplica el mismo operador lineal, de modo que tras $k$ pasos tenemos
$\mathbf{x}_k = (\mathbf{I} - \eta\mathbf{A})^k\mathbf{x}_0$. Como $\mathbf{A}$
es simétrica, admite una base ortonormal de vectores propios
(:numref:`sec_mdl-eigendecompositions`). Expresemos $\mathbf{x}_k$ en esta base
de vectores propios mediante las coordenadas $u_i^{(k)}$. La matriz
$\mathbf{I} - \eta\mathbf{A}$ comparte los mismos vectores propios con valores
propios $1 - \eta\lambda_i$, por lo que las coordenadas se desacoplan por
completo y evolucionan de forma independiente:

<!--en:fde67aa1-->
Así pues, el descenso de gradiente en una función cuadrática de dimensión $d$ no
es más que $d$ copias independientes de la recurrencia de una variable: una por
cada valor propio, o **modo**. De los factores $1 - \eta\lambda_i$ se siguen de
inmediato dos consecuencias:

<!--en:e66e3b1a-->
* La **convergencia** requiere $|1 - \eta \lambda_i| < 1$ para todo modo, lo que
  se reduce a $0 < \eta < 2/\lambda_{\max} = 2/L$. Este umbral es el **límite de
  estabilidad**. En las funciones cuadráticas, la cota $2/L$ que el lema de
  descenso garantizaba como suficiente es también estrictamente necesaria. Si
  $\eta$ supera ese valor, el factor del modo más rígido cae por debajo de $-1$:
  esa coordenada oscila con amplitud creciente incluso mientras todos los demás
  modos decaen limpiamente.

<!--en:83bb6276-->
* La **velocidad** viene determinada por el modo más lento. La norma del error
  decae como $\rho(\eta)^k$, donde $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ es
  el **radio espectral** de $\mathbf{I} - \eta\mathbf{A}$, es decir, la mayor
  magnitud de sus valores propios.

<!--en:368941cf-->
Para $\mathbf{A} = \mathrm{diag}(1, 10)$, el límite de estabilidad es
$\eta = 0.2$. Antes de ejecutar el barrido de valores siguiente, intentemos
predecir qué tamaño de paso deja el menor error tras $60$ pasos desde $(1, 1)$:
¿el prudente $0.02$, el favorito del lema de descenso $0.1 = 1/L$ o uno más
cercano al límite?

<!--en:253a9101-->
El prudente $\eta = 0.02$ es seguro pero lento ($\rho = 0.98$, lo que deja un
error de $0.3$ tras $60$ pasos). Con $\eta = 0.1$, el modo rígido se anula en un
solo paso, pero el modo lento sigue limitando la tasa global a $\rho = 0.9$.
Curiosamente, $\eta = 0.19$ comparte exactamente esa misma tasa $\rho = 0.9$ por
el motivo opuesto: ahora el modo rígido oscila con factor $-0.9$. Entre ambos,
$\eta = 2/11 \approx 0.182$ equilibra los dos extremos y supera a cualquier otra
opción por dos órdenes de magnitud ($\rho = 0.818$, error de
$8.3 \times 10^{-6}$). Justo en el límite $\eta = 0.2$, el modo rígido tiene
factor $-1$ y alterna indefinidamente entre $\pm 1$, por lo que
$\|\mathbf{x}_{60}\| = 1.0$. Si lo superamos ligeramente con $\eta = 0.21$,
sesenta iteraciones inflan el error hasta $3 \times 10^{2}$.

<!--en:6d5bee82-->
### El paso óptimo

<!--en:4ae17cd2-->
Dentro del intervalo estable, ¿qué tamaño de paso fijo $\eta$ converge más
rápido? El barrido de valores apunta directamente a la respuesta: equilibrar los
dos modos extremos. Para cualquier $\eta$ fijo, la aplicación
$\lambda \mapsto |1 - \eta\lambda|$ traza una forma de V con vértice en
$\lambda = 1/\eta$. En el intervalo $[\lambda_{\min}, \lambda_{\max}]$, una
función en forma de V alcanza su máximo en uno de los extremos, de modo que
$\rho(\eta) = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$.
Una vez que $\eta$ supera $1/\lambda_{\max}$, aumentarlo aún más ayuda al modo
lento en $\lambda_{\min}$, pero perjudica al modo rígido en $\lambda_{\max}$.

<!--en:4f4ad9d4-->
**Proposición (paso fijo óptimo en una función cuadrática).** *Para
$f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$, el factor de
convergencia $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ se minimiza con*

<!--en:865c33dc-->
**Demostración.** Para todo $\eta$, se tiene
$\rho(\eta) \ge \max(1 - \eta\lambda_{\min},\, \eta\lambda_{\max} - 1)$, y el
máximo de dos números es al menos tan grande como cualquier combinación convexa
de ellos. Al elegir los pesos $\lambda_{\max}/(\lambda_{\min}+\lambda_{\max})$ y
$\lambda_{\min}/(\lambda_{\min}+\lambda_{\max})$, los términos en $\eta$ se
cancelan limpiamente:

<!--en:2b9d00d6-->
La igualdad se cumple solo cuando ambos términos coinciden,
$1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$, lo que da
$\eta = \eta^\star$. En $\eta^\star$, los dos extremos valen
$(\kappa - 1)/(\kappa + 1)$, y la forma de V mantiene todo valor propio interior
por debajo de esa altura, de modo que la cota se alcanza. $\blacksquare$

<!--en:03a7eea2-->
La :numref:`fig_mdl-opt-eta-tent` ilustra esta demostración en
$\mathrm{diag}(1, 10)$: la V óptima es aquella cuyos dos extremos se sitúan a la
misma altura. Aquí $\eta^\star = 2/11$ y $\rho = 9/11 = 0.818$, por lo que ganar
seis dígitos requiere $\log 10^6/\log(11/9) \approx 69$ pasos. En el ejemplo a
lo largo del capítulo ($\kappa = 1000$), $\rho = 999/1001$, y esos mismos seis
dígitos exigen $6{,}908$ pasos.

<!--en:6c436804-->
![Los factores de contracción por modo $|1-\eta\lambda|$ forman una V con vértice en $\lambda = 1/\eta$, y el factor de convergencia $\rho(\eta)$ es el mayor de sus valores en los valores propios extremos $\lambda_{\min} = 1$ y $\lambda_{\max} = 10$. Elegir $\eta = 0.1$ elimina de inmediato el modo rígido, pero deja el modo lento con una contracción de $0.9$; el paso óptimo $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ iguala ambos extremos en $(\kappa-1)/(\kappa+1) = 9/11$. Bajar cualquiera de los dos extremos elevaría el otro.](../img/mdl-opt-eta-tent.svg)

<!--en:65536caa-->
Cuando $\kappa = 1$ (un cuenco perfectamente redondo), $\rho = 0$ y un solo paso
alcanza el mínimo. Para $\kappa$ grande,
$(\kappa-1)/(\kappa+1) \approx 1 - 2/\kappa$, de modo que
$\log(1/\rho) \approx 2/\kappa$, y reducir el error en un factor $\epsilon$
requiere aproximadamente $\tfrac{\kappa}{2}\log\tfrac1\epsilon$ iteraciones:
**el número de iteraciones del descenso de gradiente crece linealmente con el
número de condición**. El cuello de botella se ve en una sola frase: la
estabilidad obliga al paso a obedecer al modo más rígido,
$\eta \lesssim 2/\lambda_{\max}$, lo que hace que el modo más plano avance solo
$\eta\,\lambda_{\min} \approx 2/\kappa$ por iteración.

<!--en:31255647-->
En $\eta^\star$, el factor $\rho$ es incluso más fuerte que una tasa asintótica.
En $\mathrm{diag}(1, 10)$, los dos factores por modo son $+9/11$ y $-9/11$ (la
fila $\eta = 2/11$ del barrido de valores): el modo lento se contrae de forma
monótona mientras el modo rígido alterna de signo. Como ambas coordenadas se
reducen en la misma magnitud, $\|\mathbf{x}_k\|$ se contrae por
$(\kappa-1)/(\kappa+1)$ en cada paso, no solo en promedio.

<!--en:44b82a2f-->
### El borde de estabilidad

<!--en:2d254bb2-->
El límite de estabilidad sugiere una receta sencilla para las redes neuronales:
calcular la **agudeza** (en inglés, sharpness), es decir, el mayor valor propio
de la hessiana $\lambda_{\max}(\nabla^2 f)$, y fijar $\eta < 2/\lambda_{\max}$.
En la práctica, el entrenamiento de una red neuronal no coopera, porque la
hessiana evoluciona a lo largo de la trayectoria. Con descenso de gradiente con
lote completo, la agudeza suele subir hasta alcanzar aproximadamente $2/\eta$ y
luego oscila en torno a ese umbral; mientras tanto, la pérdida disminuye a largo
plazo aunque salte hacia arriba en muchos pasos individuales
:cite:`Cohen.Kaur.Li.ea.2021`. La :numref:`subsec_gd-edge-of-stability` ejecuta
este experimento en una red $\tanh$ pequeña y lo analiza en detalle. Aquí
planteamos una pregunta más concreta: ¿qué parte de este comportamiento explica
nuestro modelo cuadrático?

<!--en:6f4c89ba-->
Aproximadamente la mitad. En la base de vectores propios de la hessiana, el
factor multiplicativo del modo principal es $1 - \eta\lambda_{\max}$, que cae
por debajo de $-1$ precisamente cuando $\lambda_{\max} > 2/\eta$. Esa coordenada
alterna entonces de signo con amplitud creciente, lo que explica cómo una
pérdida con tendencia general descendente puede presentar picos en pasos
individuales. Sin embargo, en una función cuadrática fija ese crecimiento
divergiría hacia el infinito. Lo que hace bajar de nuevo la agudeza queda fuera
de la aproximación cuadrática: el término de Taylor de tercer orden, que el
modelo cuadrático ignora, convierte la oscilación en una deriva gradual hacia
regiones más planas y de menor agudeza :cite:`Damian.Nichani.Lee.2023`. El
ejercicio :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`
muestra que añadir momentum desplaza este umbral de estabilidad a
$(2 + 2\beta)/\eta$.

<!--en:8dcf4f5e-->
### De las funciones cuadráticas a las funciones convexas

<!--en:1e769f29-->
Lo que se mantiene más allá de las funciones cuadráticas es la dependencia
lineal con $\kappa$. Una función diferenciable es convexa si se sitúa sobre cada
uno de sus planos tangentes o por encima de ellos, y $\mu$-fuertemente convexa
si los supera con un margen cuadrático,
$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2$
para todo $\mathbf{x}, \mathbf{y}$; la :numref:`sec_mdl-convexity` desarrolla
ambas nociones. Si $f$ es $L$-suave y $\mu$-fuertemente convexa, en cada punto
queda acotada entre dos funciones cuadráticas de curvaturas $\mu$ y $L$. El
cociente $\kappa = L/\mu$ sustituye a $\lambda_{\max}/\lambda_{\min}$, y el
descenso de gradiente con $\eta = 1/L$ satisface

<!--en:733f0037-->
lo que de nuevo requiere $O(\kappa\log\tfrac1\epsilon)$ iteraciones. Si $f$ es
suave y convexa sin ser fuertemente convexa, el descenso de gradiente sigue
convergiendo al óptimo global, aunque con la tasa sublineal más lenta $O(1/k)$;
si prescindimos por completo de la convexidad, solo queda la cota de
estacionariedad de la :eqref:`eq_mdl-opt-stationarity-rate`. Las demostraciones
se apoyan en la convexidad y se desarrollan en la
:numref:`subsec_mdl-convergence-rates`, que también compara estas cotas
generales con la tasa más ajustada que se alcanza en las funciones cuadráticas.

<!--en:49d722bd-->
## Momentum y aceleración

<!--en:a30d1252-->
El descenso de gradiente requiere $O(\kappa)$ iteraciones porque un único tamaño
de paso debe adaptarse a la vez al modo más rígido y al más plano. El momentum
mantiene la misma evaluación única del gradiente por paso, pero modifica la regla
de actualización para que ambos modos puedan contraerse a la misma tasa.

<!--en:3d92a1fc-->
### Momentum de bola pesada

<!--en:5b5bdcfc-->
La geometría del valle sugiere de inmediato qué cambiar. A lo largo de las
paredes empinadas, los gradientes consecutivos apuntan en direcciones opuestas
(el movimiento en zigzag de la :numref:`fig_mdl-opt-gd-bowl-vs-valley`), por lo
que promediar los gradientes recientes cancela la oscilación. A lo largo del
fondo plano, los gradientes consecutivos son pequeños pero siempre están
alineados, de modo que acumularlos aumenta la velocidad. Un mecanismo sencillo
logra ambas cosas: dotar al iterado de una velocidad con memoria. El **momentum
de bola pesada** (en inglés, heavy-ball momentum) :cite:`Polyak.1964` sustituye
el paso de gradiente estándar por

<!--en:c166b355-->
donde $\beta \in [0, 1)$ es el parámetro de momentum. La velocidad $\mathbf{v}_k$
es una suma con decaimiento exponencial de los gradientes pasados. Como
$\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$, al eliminar $\mathbf{v}$ se
obtiene la forma equivalente de dos pasos

<!--en:a6ffccb9-->
Cada actualización da un paso de gradiente y suma $\beta$ veces el
desplazamiento anterior; con $\beta = 0$ se recupera el descenso de gradiente
ordinario.

<!--en:72aeae36-->
En una función cuadrática, los modos vuelven a desacoplarse. En un solo modo con
gradiente $\lambda u_k$, la actualización de dos pasos es
$u_{k+1} = (1 + \beta - \eta\lambda)\, u_k - \beta\, u_{k-1}$, de modo que cada
iterado depende de sus dos predecesores. Una recurrencia de segundo orden de este
tipo es la contraparte discreta de un oscilador armónico amortiguado (una bola
pesada que rueda en un cuenco con fricción $1 - \beta$), donde $\beta$ controla
el amortiguamiento.

<!--en:3e27f3a6-->
La :numref:`fig_mdl-opt-momentum-damping` muestra los tres regímenes resultantes
en $\mathrm{diag}(1, 10)$, todos con el paso óptimo del descenso de gradiente
$\eta = 2/11$. Con demasiado poco momentum, la trayectoria zigzaguea de forma muy
parecida al descenso de gradiente estándar. Con la cantidad justa, se estabiliza
con suavidad tras un único sobreimpulso. Con demasiado momentum, la bola arrastra
un exceso de inercia y describe una espiral alrededor del mínimo. A continuación
calcularemos las tasas de convergencia exactas de los tres regímenes y
descubriremos que alcanzar la tasa más rápida posible exige también un tamaño de
paso mayor.

<!--en:551c4325-->
![Momentum de bola pesada en el valle de $\kappa=10$ dado por $\tfrac12(x^2+10y^2)$, todas las ejecuciones con el paso $\eta=2/11$ del descenso de gradiente. Con demasiado poco momentum se produce un zigzag como en el descenso de gradiente (el coeficiente $1+\beta-\eta\lambda_{\max}$ del modo rígido es negativo y da una raíz real negativa); el valor de $\beta$ con amortiguamiento crítico para este paso es el más rápido; con demasiado momentum la trayectoria describe una espiral alrededor del mínimo. Alcanzar la tasa óptima de $\sqrt\kappa$ igual a $0.52$ requiere el paso mayor $\eta_{\mathrm{HB}}$ de la :eqref:`eq_mdl-opt-hb-tuning`, con el cual $\beta=0.05$ divergiría.](../img/mdl-opt-momentum-damping.svg)

<!--en:05b2d0a1-->
### La ley de $\sqrt{\kappa}$

<!--en:dbe43576-->
Mostremos ahora que, con el par adecuado $(\eta, \beta)$, todos los modos se
contraen a la misma tasa $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. Para
$\kappa = 10$, este par óptimo es $\beta^\star \approx 0.27$ y
$\eta_{\mathrm{HB}} \approx 0.23$, lo que reduce el factor de contracción de
$0.82$ en el descenso de gradiente a $0.52$ y alcanza seis dígitos en $27$ pasos
en lugar de $69$. Sorprendentemente, todo el resultado se deduce de un único
hecho algebraico relativo a un solo modo.

<!--en:9f2c41b3-->
**Proposición (el momentum de bola pesada contrae todos los modos a $\sqrt\beta$).**
*Sea $0 < \beta < 1$. En $f(u) = \tfrac{\lambda}{2}u^2$, los iterados del
momentum de bola pesada cumplen
$u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$. Siempre que
$(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2$, ambas raíces del
polinomio característico tienen módulo $\sqrt\beta$, y se cumple
$|u_k| \le C\,k\,\beta^{k/2}$ para $k \ge 1$ y una constante $C$ que depende de
$u_0$, $u_1$ y $\eta\lambda$. El factor lineal $k$ solo es necesario en los dos
extremos, donde la raíz es repetida.*

<!--en:85b2d681-->
**Demostración.** Sustituimos la solución de prueba $u_k = z^k$ en la
recurrencia y dividimos por $z^{k-1}$ para obtener la ecuación característica

<!--en:07bb9106-->
El producto de las dos raíces es $\beta$. Estas forman un par de complejos
conjugados siempre que el discriminante $(1 + \beta - \eta\lambda)^2 - 4\beta$
sea negativo, es decir, cuando $|1 + \beta - \eta\lambda| < 2\sqrt\beta$, lo que
equivale a $(1 - \sqrt\beta)^2 < \eta\lambda < (1 + \sqrt\beta)^2$. Como los
complejos conjugados $z, \bar z$ satisfacen $|z|^2 = z\bar z = \beta$, ambas
raíces tienen módulo $\sqrt\beta$ independientemente de $\lambda$, y la solución
general $u_k = a z^k + b \bar z^k$ cumple $|u_k| \le (|a| + |b|)\beta^{k/2}$.
En los dos extremos, el discriminante se anula y obtenemos una raíz real doble
$(1 + \beta - \eta\lambda)/2 = \pm\sqrt\beta$. Una raíz repetida $z$ da lugar a
la solución general $u_k = (a + bk)z^k$, lo que explica el factor adicional $k$.
$\blacksquare$

<!--en:035c2353-->
**Corolario (el ajuste).** Situamos los dos modos extremos justo en los extremos
del intervalo de raíces complejas: $\eta\lambda_{\min} = (1 - \sqrt\beta)^2$ y
$\eta\lambda_{\max} = (1 + \sqrt\beta)^2$. Todo valor propio intermedio queda
entonces dentro del intervalo, de modo que cada modo tiene raíz de módulo
$\sqrt\beta$. Al extraer raíces cuadradas se obtiene
$\sqrt{\eta\lambda_{\max}} - \sqrt{\eta\lambda_{\min}} = 2\sqrt\beta$ y
$\sqrt{\eta\lambda_{\max}} + \sqrt{\eta\lambda_{\min}} = 2$. Despejar $\eta$
en la segunda ecuación y dividir la primera por la segunda produce
$\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$. Con el ajuste

<!--en:0d2ce7d5-->
el momentum de bola pesada contrae todos los modos a la tasa

<!--en:a3abe1f7-->
Comparemos esto con la :eqref:`eq_mdl-opt-optimal-step`: el momentum sustituye
$\kappa$ por $\sqrt\kappa$ y reduce drásticamente la complejidad en iteraciones
de $O(\kappa \log \tfrac1\epsilon)$ a $O(\sqrt{\kappa} \log \tfrac1\epsilon)$
:cite:`Polyak.1964`. Para $k$ finito, las raíces dobles en los dos modos
extremos añaden un modesto costo adicional logarítmico: el error escala como
$k\rho^k$, de modo que con $\log(1/\rho) \approx 2/\sqrt\kappa$, alcanzar una
exactitud $\epsilon$ equivale a resolver
$k \approx \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$, es
decir, la ley asintótica más una corrección de orden $\sqrt\kappa\log\kappa$.

<!--en:e297c5dc-->
La :numref:`fig_mdl-opt-hb-eigenvalues` ilustra visualmente esta demostración
para $\kappa = 10$. A la izquierda, el módulo de la raíz dominante se mantiene
constante en $\sqrt\beta$ a lo largo de todo el intervalo de raíces complejas. A
la derecha, en el plano complejo, el par de raíces de cada modo se sitúa
exactamente sobre la circunferencia de radio $\sqrt{\beta^\star} = 0.52$,
mientras que los factores multiplicativos reales del descenso de gradiente se
extienden hasta $\pm 0.82$. Al permitir que las raíces salgan del eje real, el
momentum hace que los modos rígido y plano compartan un único módulo pequeño en
lugar de obligar al modo plano a avanzar con lentitud a razón de $1 - 2/\kappa$.

<!--en:edabf38e-->
La proposición explica también las tasas exactas de las tres trayectorias de la
:numref:`fig_mdl-opt-momentum-damping`, donde $\eta = 2/11$ sitúa los dos modos
en $\eta\lambda = 0.18$ y $1.82$. Con $\beta = 0.85$, ambos modos quedan
estrictamente dentro del intervalo: la tasa de contracción es
$\sqrt{0.85} = 0.92$ y las raíces complejas producen el sobreimpulso en espiral.
El menor valor de $\beta$ cuyo intervalo aún captura el modo lento,
$\beta = (1 - \sqrt{2/11})^2 \approx 0.33$, es la opción más rápida para este
tamaño de paso y alcanza una tasa de $0.57$. Con $\beta = 0.05$, el intervalo
$[0.60, 1.50]$ deja fuera ambos modos: el modo lento recibe una raíz real de
$0.81$, mientras que el modo rígido recibe una raíz real negativa que cambia de
signo en cada paso, una alternancia que un oscilador físico en tiempo continuo
nunca puede producir.

<!--en:60006109-->
![Momentum de bola pesada con el ajuste de la :eqref:`eq_mdl-opt-hb-tuning` en el ejemplo con $\kappa=10$. (a) Para un $\beta$ fijo, el módulo de la raíz mayor permanece constante en $\sqrt\beta$ siempre que las raíces son complejas; el ajuste óptimo sitúa los dos modos extremos en los extremos de ese intervalo. (b) En el plano complejo, el par de raíces de cada modo (etiquetado con su valor propio $\lambda$) se sitúa sobre la circunferencia de radio $\sqrt{\beta^\star}=0.52$, mientras que los factores del descenso de gradiente abarcan $[-0.82,0.82]$ sobre el eje real. Los modos extremos son raíces dobles, lo que introduce el factor $k$ en el error.](../img/mdl-opt-hb-eigenvalues.svg)

<!--en:3134804e-->
Conviene tener en cuenta que este teorema de $\sqrt\kappa$ solo se cumple de
forma estricta para funciones cuadráticas. :citet:`Lessard.Recht.Packard.2016`
construyeron una función unidimensional, suave y fuertemente convexa en la que
el momentum de bola pesada con el ajuste de la :eqref:`eq_mdl-opt-hb-tuning` no
converge desde ciertas inicializaciones y atrapa los iterados en un ciclo límite
estable (ejercicio
:exref:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`). Por tanto,
el uso generalizado del momentum de bola pesada en el aprendizaje profundo
:cite:`Sutskever.Martens.Dahl.ea.2013` se apoya en la aproximación cuadrática
local y en el éxito empírico más que en un teorema de convergencia global.

<!--en:a3c89752-->
### Anticipación de Nesterov

<!--en:80323b27-->
Una pequeña modificación recupera una garantía global: evaluar el gradiente no en
la posición actual $\mathbf{x}_k$, sino en el punto adelantado (en inglés,
look-ahead) $\mathbf{x}_k + \beta\,\mathbf{v}_k$ al que está a punto de
llevarnos el momentum. El **gradiente acelerado de Nesterov**
:cite:`Nesterov.1983` se actualiza mediante

<!--en:bfc4090c-->
Ese desplazamiento del punto de evaluación es la única diferencia respecto al
momentum de bola pesada. De forma intuitiva, si el momentum está a punto de
llevar el iterado más allá del mínimo, el gradiente en el punto adelantado ya
apunta cuesta arriba y frena antes de que se produzca el sobreimpulso.

<!--en:87987171-->
**Proposición (Nesterov en funciones cuadráticas).** *Sea $\kappa = L/\mu$. Con
$\eta = 1/L$ y $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$, todo modo de una
función cuadrática con valores propios en $[\mu, L]$ tiene raíces características
de módulo a lo sumo $1 - 1/\sqrt\kappa$, con una raíz doble en el modo lento
$\lambda = \mu$. En consecuencia, el error queda acotado por
$C\,k\,(1 - 1/\sqrt\kappa)^k$.*

<!--en:2e92f57f-->
**Demostración.** En un solo modo con valor propio $\lambda$, escribimos
$a = 1 - \eta\lambda \in [0, 1 - 1/\kappa]$. La actualización de la velocidad
pasa a ser $v_{k+1} = a\beta v_k - \eta\lambda u_k$, lo que da
$u_{k+1} = a u_k + a\beta v_k$. Al sustituir $v_k = u_k - u_{k-1}$ obtenemos la
recurrencia $u_{k+1} = (1 + \beta)a\,u_k - \beta a\,u_{k-1}$, cuyo polinomio
característico $z^2 - (1 + \beta)a\,z + \beta a$ tiene discriminante
$a\,[(1 + \beta)^2 a - 4\beta]$. Con nuestra elección de $\beta$, se tiene
$(1 + \beta)^2 = 4\kappa/(\sqrt\kappa + 1)^2$. En el modo lento
$a = (\kappa - 1)/\kappa$, el corchete vale
$4(\kappa - 1)/(\sqrt\kappa + 1)^2 - 4\beta = 4\beta - 4\beta = 0$, lo que da
una raíz doble en $(1 + \beta)a/2 = (\sqrt\kappa - 1)/\sqrt\kappa = 1 - 1/\sqrt\kappa$.
Todo modo más rígido tiene un $a$ menor, por lo que el corchete resulta
estrictamente negativo y produce raíces complejas (o raíces en $0$ cuando
$a = 0$) de módulo
$\sqrt{\beta a} < \sqrt{\beta(1 - 1/\kappa)} = 1 - 1/\sqrt\kappa$.
$\blacksquare$

<!--en:82d7778b-->
En funciones cuadráticas, el factor de contracción de Nesterov es $0.684$ para
$\kappa = 10$, $0.900$ para $\kappa = 100$ y $0.968$ para $\kappa = 1000$, algo
más lento que los valores $0.519$, $0.818$ y $0.939$ del momentum de bola
pesada, pero con el mismo escalado en $\sqrt\kappa$. Lo decisivo es que, a
diferencia del momentum de bola pesada, el método de Nesterov conserva sus
garantías más allá de las funciones cuadráticas, resultado que enunciamos aquí
sin demostración :cite:`Nesterov.2018`. En toda función $\mu$-fuertemente
convexa y $L$-suave, la actualización de Nesterov con el mismo $\beta$ constante
satisface $f(\mathbf{x}_k) - f^\star \le C\,(1 - 1/\sqrt\kappa)^k$. (Conviene
prestar atención a las unidades: esta cota se refiere a la brecha en el valor de
la función $f - f^\star$, que escala como el cuadrado de la distancia, por lo
que su exponente es la mitad del de la proposición sobre funciones cuadráticas.)
En funciones convexas suaves sin convexidad fuerte, una programación
$\beta_k \to 1$ alcanza $f(\mathbf{x}_k) - f^\star = O(1/k^2)$, lo que mejora el
$O(1/k)$ del descenso de gradiente. Además, esta velocidad no se puede superar
en general: ningún método que construya sus iterados únicamente a partir de
gradientes pasados puede mejorar $O(1/k^2)$ ni la dependencia en $\sqrt\kappa$
en el peor caso, siempre que la dimensión sea grande en relación con el número
de iteraciones :cite:`Nemirovski.Yudin.1983`. El ejercicio
:exref:`ex_mdl-gradient-based-optimization-first-order-lower-bound` construye la
función del peor caso que demuestra este límite.

<!--en:b3f46b77-->
Verifiquemos ahora los recuentos de iteraciones que citamos al comienzo de la
sección. En $\mathrm{diag}(1, \kappa)$ desde $(1, 1)$, ganar seis dígitos
debería costarle al descenso de gradiente aproximadamente
$\tfrac{\kappa}{2}\log 10^6 \approx 6.9\,\kappa$ pasos, y al momentum de bola
pesada algo más de $6.9\sqrt\kappa$.

<!--en:e88f2e82-->
La tabla confirma todas las predicciones. El número de pasos del descenso de
gradiente dividido por $\kappa$ permanece fijo en $6.9$ y llega a $6{,}908$
iteraciones en $\kappa = 1000$, mientras que el momentum de bola pesada termina
en solo $315$. Observemos que la razón $k/\sqrt\kappa$ del momentum de bola
pesada aumenta gradualmente ($8.5$, $9.3$, $10.0$) porque cada modo extremo
tiene una raíz doble: su matriz de iteración de $2\times 2$ forma un bloque de
Jordan, es decir, un valor propio repetido con un único vector propio
(:numref:`subsec_mdl-jordan`), cuya $k$-ésima potencia introduce el factor $k$.
La predicción refinada $k \approx \tfrac{\sqrt\kappa}{2}(\log 10^6 + \log k)$
coincide muy de cerca ($8.6$, $9.2$, $9.8$), y en $\kappa = 10^4$ el momentum de
bola pesada necesita $1{,}056$ pasos, una razón de $10.6$ (ejercicio
:exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`). Las $508$
iteraciones de Nesterov en $\kappa = 1000$ quedan exactamente entre ambos, tal
como predice su factor de contracción de $0.968$ frente al $0.939$ del momentum
de bola pesada. Como los tres métodos evalúan un solo gradiente por paso, la
aceleración del momentum no exige trabajo adicional de gradiente. Sin embargo,
$\sqrt\kappa$ es también el límite de lo que pueden lograr los gradientes por sí
solos: según la cota inferior de primer orden, ningún método construido
únicamente a partir de gradientes pasados puede superarlo en dimensiones altas.
Eliminar por completo la dependencia respecto a $\kappa$ exige un paso que
modele realmente la curvatura (:numref:`sec_mdl-curvature-methods`).

<!--en:30ac03ff-->
## Resumen

<!--en:f3afa704-->
La suavidad limita hasta qué punto se puede confiar en un paso de gradiente:
en una función objetivo $L$-suave, el descenso está garantizado hasta
$\eta = 2/L$. En una función cuadrática, el mejor paso fijo contrae el error en
un factor de $(\kappa - 1)/(\kappa + 1)$ por iteración, lo que hace que el
número de pasos crezca linealmente con el número de condición $\kappa$, ya que
el modo más rígido dicta la estabilidad mientras que el más plano determina el
avance. El momentum iguala todos los modos a una tasa de contracción común
$\sqrt\beta$, y su factor ajustado $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ reduce
el número de iteraciones de $O(\kappa)$ a $O(\sqrt\kappa)$ sin ningún costo
adicional en el cálculo de gradientes. En las redes neuronales, la agudeza
aumenta hasta alcanzar el límite de estabilidad $2/\eta$ del tamaño de paso
elegido, un fenómeno que el modelo cuadrático explica solo en parte. Quedan
abiertas tres preguntas: qué puede lograr un optimizador cuando modela la
curvatura directamente (:numref:`sec_mdl-curvature-methods`), cuándo se garantiza
que un punto estacionario es un mínimo global (:numref:`sec_mdl-convexity`) y
qué cambia cuando los gradientes son ruidosos
(:numref:`sec_mdl-stochastic-gradient-methods`).

<!--en:2294243a-->
## Ejercicios

<!--en:460959d6-->
1. **Direcciones de descenso precondicionadas.** La proposición de la
   :numref:`subsec_mdl-descent-directions` mide la longitud de una dirección
   con la norma euclidiana. Elegir una norma distinta produce una dirección de
   descenso más pronunciado diferente.
    1. Demuestre que $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ es una
       dirección de descenso para toda matriz definida positiva $\mathbf{P}$.
    1. Mida la longitud mediante
       $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$.
       Demuestre que el minimizador de $\nabla f(\mathbf{x})^\top \mathbf{d}$
       sobre $\|\mathbf{d}\|_{\mathbf{P}} = 1$ es proporcional a
       $-\mathbf{P}^{-1}\nabla f(\mathbf{x})$, e identifique la matriz
       $\mathbf{P}$ que recupera la dirección de Newton
       $-\big(\nabla^2 f(\mathbf{x})\big)^{-1}\nabla f(\mathbf{x})$, tema de
       la :numref:`sec_mdl-curvature-methods`. El cambio de variables
       $\mathbf{u} = \mathbf{P}^{1/2}\mathbf{d}$ reduce el problema al caso
       euclidiano.
   :exlabel:`ex_mdl-gradient-based-optimization-show-that-is-de`

<!--en:3a1f2474-->
1. [code] **Constantes de suavidad.** La constante de suavidad $L$ de la
   :eqref:`eq_mdl-opt-smoothness` acota la curvatura de $f$ y, para una pérdida
   logística, se puede calcular directamente a partir de los datos.
    1. Sea $f$ dos veces continuamente diferenciable y $L$-suave. Demuestre que
       $\|\nabla^2 f(\mathbf{x})\,\mathbf{v}\| \le L\,\|\mathbf{v}\|$ para
       todo $\mathbf{x}$ y $\mathbf{v}$, y concluya que todo valor propio de
       la hessiana pertenece a $[-L, L]$. Esto establece la implicación
       recíproca de la equivalencia enunciada después de la
       :eqref:`eq_mdl-opt-smoothness`.
    1. Considere

       $$
       f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\, \mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2
       $$

       con etiquetas $y_i = \pm 1$ y $\nu = 0.1$ (la función `loss` que
       usaremos en la celda de datos de la :numref:`subsec_mdl-why-not-newton`),
       donde $\mathbf{x}_i^\top$ es la $i$-ésima fila de
       $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n = 200$, $d = 5$, con
       elementos gaussianos estándar independientes). Demuestre que
       $L = \lambda_{\max}(\mathbf{X}^\top \mathbf{X})/(4n) + \nu$ es una
       constante de suavidad válida y que la hessiana alcanza esta cota en
       $\mathbf{w} = \mathbf{0}$.
    1. Calcule este valor de $L$ para una matriz $\mathbf{X}$ de $200 \times 5$
       con elementos gaussianos estándar y etiquetas $y_i \in \{\pm 1\}$
       muestreadas con
       $P(y_i = 1) = 1/(1 + \exp(-\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}}))$
       para $\mathbf{w}_{\mathrm{true}} = (1, -2, 1.5, 0, 2)$. En cada
       realización aleatoria el resultado queda cerca de $0.4$; explique por
       qué a partir de
       $\lambda_{\max}(\mathbf{X}^\top\mathbf{X})/n \approx (1 + \sqrt{d/n})^2$
       para elementos gaussianos estándar. Cuente cuántos pasos necesitan
       $\eta = 0.5$ (el paso de referencia) y $\eta = 1/L$ desde
       $\mathbf{w} = \mathbf{0}$ para alcanzar
       $\|\nabla f(\mathbf{w})\| \le 10^{-10}$. ¿Cuál es más rápido? ¿Se
       mantiene $\eta = 0.5$ por debajo de $2/L$?
   :exlabel:`ex_mdl-gradient-based-optimization-smoothness-constants`

<!--en:93c3beac-->
1. [code] **Recorte en la función cuártica.** Tome $f(x) = \tfrac14 x^4$ y la
   actualización recortada $x \leftarrow x - \eta \min(1, c/|g|)\, g$ con
   $g = x^3$.
    1. Demuestre que $3x^2 \le 4 + |x|^3$ para todo $x$, con igualdad en
       $|x| = 2$, de modo que $f$ satisface la
       :eqref:`eq_mdl-opt-relaxed-smoothness` con $L_0 = 4$ y $L_1 = 1$.
       Demuestre también que ningún $L_0$ sirve con $L_1 = 0$.
    1. Ejecute la actualización recortada desde $x_0 = 3$ con $\eta = 0.3$ y
       $c = 1$, el tamaño de paso con el que la iteración sin recorte alcanzó
       $6.5 \times 10^{103}$ en seis pasos. ¿Cuántos pasos se recortan y cuánto
       desplaza a $x$ cada uno de ellos?
    1. Demuestre que la actualización recortada reduce $|x|$ en cada paso,
       desde cualquier punto inicial $x_0 \neq 0$, siempre que
       $\eta\, c^{2/3} < 2$. Analice por separado el caso recortado
       $|x| > c^{1/3}$ y el caso sin recorte. ¿Por qué ningún paso fijo sin
       recorte puede tener esta propiedad?
   :exlabel:`ex_mdl-gradient-based-optimization-relaxed-smoothness`

<!--en:b1602e0b-->
1. **Descenso más pronunciado en otras normas.** ● El problema
   :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b mide la
   longitud mediante una norma $\|\cdot\|_{\mathbf{P}}$ inducida por un
   producto interno. Las normas que no provienen de un producto interno
   producen direcciones de descenso más pronunciado de una forma muy distinta.
    1. Halle los minimizadores de $\nabla f(\mathbf{x})^\top \mathbf{d}$ sobre
       $\|\mathbf{d}\|_\infty = 1$ y sobre $\|\mathbf{d}\|_1 = 1$, junto con
       sus pendientes mínimas, e indique cuándo es único cada minimizador.
    1. Sea el parámetro una matriz cuyo gradiente $\mathbf{G}$ tiene SVD
       reducida
       $\mathbf{G} = \mathbf{U}\, \mathrm{diag}(\sigma_i)\, \mathbf{V}^\top$,
       sea la pendiente direccional de $\mathbf{D}$ igual a
       $\operatorname{tr}(\mathbf{G}^\top \mathbf{D})$ y mida la longitud con
       la norma espectral $\|\mathbf{D}\|_2$. Demuestre que la pendiente mínima
       sobre $\|\mathbf{D}\|_2 \le 1$ es $-\sum_i \sigma_i$, y que se alcanza
       en $\mathbf{D} = -\mathbf{U} \mathbf{V}^\top$, el factor polar que Muon
       aplica a su matriz de momentum (:numref:`sec_muon`). Escribir
       $\operatorname{tr}(\mathbf{G}^\top \mathbf{D}) = \sum_i \sigma_i\, \mathbf{u}_i^\top \mathbf{D}\, \mathbf{v}_i$
       es un primer paso útil. Esta es la perspectiva del descenso más
       pronunciado de :citet:`Bernstein.Newhouse.2024`.
   :exlabel:`ex_mdl-gradient-based-optimization-steepest-other-norms`

<!--en:a6a20331-->
1. [code] **Bola pesada: la raíz doble y el factor $k$.** ● Aplique el método
   de la bola pesada de la :eqref:`eq_mdl-opt-heavy-ball` a
   $f(u) = \tfrac{\lambda}{2} u^2$.
    1. Escriba una iteración como una transformación lineal sobre el estado
       $(u_k, u_{k-1})$ y demuestre que el polinomio característico de su
       matriz de $2 \times 2$ viene dado por la
       :eqref:`eq_mdl-opt-hb-char-poly`.
    1. Con el ajuste de la :eqref:`eq_mdl-opt-hb-tuning`, los dos modos
       extremos tienen valores propios dobles $\sqrt{\beta^\star}$ y
       $-\sqrt{\beta^\star}$. Demuestre que en ese caso la matriz tiene un
       único vector propio y que la $k$-ésima potencia del bloque de Jordan
       $\left(\begin{smallmatrix}\rho&1\\0&\rho\end{smallmatrix}\right)$ tiene
       el elemento $k\rho^{k-1}$ por encima de la diagonal.
    1. Con $\|\mathbf{e}_k\| \approx k\rho^k$ y
       $\log(1/\rho) \approx 2/\sqrt\kappa$, resuelva numéricamente
       $k = \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$ para
       $\epsilon = 10^{-6}$ y $\kappa \in \{10, 100, 1000\}$, y compare
       $k/\sqrt\kappa$ con la columna $8.5$, $9.3$, $10.0$ de la celda de
       momentum.
    1. Ejecute el método de la bola pesada de la celda de momentum para
       $\kappa = 10^4$ y compare su número de pasos con su predicción. Explique
       por qué el cociente $k/\sqrt\kappa$ nunca se estabiliza en una constante
       a medida que crece $\kappa$.
   :exlabel:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`

<!--en:743268cd-->
1. [code] **La bola pesada más allá de las funciones cuadráticas.** ●
   :citet:`Lessard.Recht.Packard.2016` definen una función unidimensional
   mediante su gradiente:

   $$
   \nabla f(x) = \begin{cases} 25x, & x < 1, \\ x + 24, & 1 \le x < 2, \\ 25x - 24, & x \ge 2. \end{cases}
   $$

    1. Demuestre que $f$ es $\mu$-fuertemente convexa con $\mu = 1$ y
       $L$-suave con $L = 25$.
    1. Ejecute el método de la bola pesada con el ajuste de la
       :eqref:`eq_mdl-opt-hb-tuning` durante $300$ pasos desde $x_0 = 3.3$ con
       velocidad inicial nula, y ejecute el método de Nesterov de la
       :eqref:`eq_mdl-opt-nesterov` con $\eta = 1/L$ y
       $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$ desde el mismo punto
       inicial, donde $\kappa = L/\mu$. Represente $x_k$ en función de $k$ para
       ambos métodos.
    1. Los iterados de la bola pesada se aproximan a un ciclo de periodo tres
       que visita el tramo $x < 1$ dos veces y el tramo $x \ge 2$ una vez.
       Exprese la actualización de la bola pesada a lo largo de estos tramos
       como un sistema lineal para los tres puntos del ciclo, resuélvalo y
       compare su solución con la simulación.
    1. Repita la ejecución de la bola pesada desde una cuadrícula de puntos
       iniciales en $[-6, 6]$ e indique la fracción que acaba en el ciclo. Cada
       tramo de $f$ es una función cuadrática con curvatura en $[\mu, L]$; ¿por
       qué el análisis por modos que sustenta la :eqref:`eq_mdl-opt-hb-rate` no
       se aplica a $f$?
   :exlabel:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`

<!--en:f6efc0e8-->
1. [code] **Una cota inferior para los métodos de primer orden.** ● En este
   problema se deduce la parte $O(1/k^2)$ de la cota de
   :citet:`Nemirovski.Yudin.1983` citada en la
   :numref:`subsec_mdl-momentum-acceleration` (el caso convexo suave), según la
   construcción de :citet:`Nesterov.2018`. Aquí, un método de primer orden es
   cualquier algoritmo cuyos iterados satisfacen
   $\mathbf{x}_k \in \mathbf{x}_0 + \mathrm{span}\{\nabla f(\mathbf{x}_0), \ldots, \nabla f(\mathbf{x}_{k-1})\}$;
   tome $\mathbf{x}_0 = \mathbf{0}$. Para $p \le d$, sea
   $\mathbf{A}_p \in \mathbb{R}^{d \times d}$ nula salvo en su bloque principal
   de $p \times p$, que es tridiagonal con $2$ en la diagonal y $-1$ en ambas
   diagonales adyacentes, y defina

   $$
   f_p(\mathbf{x}) = \frac{L}{4} \left( \tfrac12\, \mathbf{x}^\top \mathbf{A}_p\, \mathbf{x} - x_1 \right).
   $$

    1. Demuestre que $f_p$ es convexa y $L$-suave.
    1. Demuestre que si $\mathbf{x}$ tiene soporte en las primeras $j$
       coordenadas, entonces $\nabla f_p(\mathbf{x})$ tiene soporte en las
       primeras $j + 1$. Concluya que el $k$-ésimo iterado de todo método de
       primer orden tiene soporte en las primeras $k$ coordenadas.
    1. Demuestre que el minimizador de $f_p$ tiene elementos
       $x_i^\star = 1 - i/(p+1)$ para $i \le p$ y cero más allá, que el valor
       mínimo es $-\frac{L}{8}\big(1 - \frac{1}{p+1}\big)$ y que
       $\|\mathbf{x}^\star\|^2 \le (p+1)/3$.
    1. Sea $2k + 1 \le d$. Las funciones $f_{2k+1}$ y $f_k$ coinciden en todos
       los vectores con soporte en las primeras $k$ coordenadas. Use este hecho
       para demostrar que, con $\mathbf{x}^\star$ como minimizador de
       $f_{2k+1}$, todo método de primer orden aplicado a $f_{2k+1}$ satisface

       $$
       f_{2k+1}(\mathbf{x}_k) - \min f_{2k+1} \;\ge\; \frac{3L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{32\,(k+1)^2}.
       $$

       Como la construcción exige $d \ge 2k + 1$, la cota rige aproximadamente
       las primeras $d/2$ iteraciones. En dimensión fija, las ejecuciones
       largas pueden acabar haciéndolo mejor asintóticamente, pero en las redes
       neuronales con $d$ del orden de millones esta restricción nunca supone
       un límite práctico.
    1. Para $k \in \{5, 10, 25, 50, 100, 200, 400\}$, ejecute $k$ pasos de
       descenso de gradiente con $\eta = 1/L$ y de la actualización de Nesterov
       de la :eqref:`eq_mdl-opt-nesterov` con $\eta = 1/L$ y
       $\beta_j = (j-1)/(j+2)$ en el paso $j = 1, 2, \ldots$ sobre $f_{2k+1}$
       con $d = 2k + 1$, y divida cada brecha de suboptimalidad por la cota
       inferior. ¿Qué cociente permanece acotado a medida que crece $k$?
   :exlabel:`ex_mdl-gradient-based-optimization-first-order-lower-bound`

<!--en:c7a7842b-->
1. [code] **Borde de estabilidad con momentum.** ●●
   :citet:`Cohen.Kaur.Li.ea.2021` señalan que, al añadir momentum, la agudeza
   se estabiliza en un umbral distinto de $2/\eta$.
    1. Use la matriz de iteración del problema
       :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`a para
       demostrar que el método de la bola pesada de la
       :eqref:`eq_mdl-opt-heavy-ball` sobre $f(x) = \tfrac{\lambda}{2} x^2$ con
       $0 \le \beta < 1$ converge si y solo si $0 < \eta\lambda < 2 + 2\beta$.
       Deduzca el intervalo de estabilidad correspondiente para la
       actualización de Nesterov de la :eqref:`eq_mdl-opt-nesterov`.
    1. Modifique el experimento del borde de estabilidad de la
       :numref:`subsec_gd-edge-of-stability` para entrenar con el método de la
       bola pesada y con la actualización de Nesterov para
       $\beta \in \{0.25, 0.5\}$, y elija para cada ejecución un tamaño de paso
       cuyo umbral predicho esté entre $5$ y $12$. Compare la evolución de la
       agudeza tanto con $2/\eta$ como con el umbral obtenido en (a).
    1. ¿En qué umbral se estabiliza la agudeza? ¿Qué implica esto para elegir
       $\eta$ a partir de una agudeza medida en la inicialización cuando se
       entrena con momentum?
   :exlabel:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`

<!--en:5e70b3c6-->
[Discusiones](https://d2l.discourse.group/t/36828)

<!--en:5b12aebe-->
Descenso de gradiente y curvatura<br>**descenso más pronunciado · L-suavidad · lema de descenso · número de condición · momentum de bola pesada y de Nesterov**

<!--en:8adc0246-->
::: {.slide title="Una dirección cuesta abajo, tres longitudes de paso"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:9d674010-->
En $f(x, y) = \tfrac12(x^2 + 10y^2)$ desde $\mathbf{x}_0 = (2, 1)$ ($f = 7, \nabla f = (2, 10)$), $-\nabla f$ fija la dirección mientras que $\eta$ determina la longitud del paso:

<!--en:f335525c-->
- **Demasiado tímido ($\eta = 0.01$):** Avanza a $(1.98, 0.90)$ con $f = 6.01$; seguro pero desesperadamente lento.

<!--en:54bcab67-->
- **Adecuado ($\eta = 0.10 = 1/L$):** Elimina el modo empinado $y$ en un solo paso ($f = 1.62$), mientras que el modo plano $x$ avanza lentamente a razón de $0.9\times$ por paso.

<!--en:d07795f0-->
- **Demasiado agresivo ($\eta = 0.25 > 2/L$):** Sobrepasa la pared empinada hasta $(1.50, -1.50)$ ($f = 12.38$) y diverge.

<!--en:785823e8-->
::: {.slide title="Modelo de Taylor de primer orden y direcciones de descenso"}

<!--en:1558a39d-->
[Descenso más pronunciado]{.kicker}

<!--en:4ad15dd3-->
Al desarrollar $f$ alrededor de $\mathbf{x}$ a lo largo de un vector unitario $\|\mathbf{d}\| = 1$ para un $\eta > 0$ pequeño:

<!--en:b83b23ef-->
- **Semiespacio de descenso:** Toda dirección con $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ reduce $f$ para $\eta > 0$ suficientemente pequeño.

<!--en:0a446eeb-->
- **Optimalidad por Cauchy-Schwarz:** $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|$, alcanzada de forma única por $\mathbf{d}^\star = -\nabla f(\mathbf{x}) / \|\nabla f(\mathbf{x})\|$.

<!--en:295b0f85-->
::: {.slide title="Comparación de pendientes direccionales en pasos finitos"}

<!--en:1558a39d-2-->
[Descenso más pronunciado]{.kicker}

<!--en:d5a70980-->
En $f(x, y) = \tfrac12(x^2 + 10y^2)$ en $(2, 1)$, el gradiente negativo normalizado es $(-0.196, -0.981)$ con pendiente direccional $-\|\nabla f\| = -10.198$. En un paso corto $\eta = 0.01$, los cambios reales de la pérdida coinciden con $\eta \nabla f^\top \mathbf{d}$ dentro de un $1\%$:

<!--en:03f82dcf-->
La diferenciabilidad por sí sola solo garantiza descenso para pasos *infinitesimalmente* pequeños. Para certificar un tamaño de paso finito $\eta > 0$, es preciso acotar con qué rapidez puede cambiar el propio gradiente a lo largo del paso.

<!--en:134dbb59-->
::: {.slide title="L-suavidad y el techo cuadrático global"}

<!--en:b16fe7c7-->
[Suavidad]{.kicker}

<!--en:622308cc-->
Una función diferenciable $f$ es **$L$-suave** si su gradiente es $L$-Lipschitz ($\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$):

<!--en:65229589-->
- **Criterio de la hessiana:** Para funciones $C^2$, la $L$-suavidad se cumple si y solo si todos los valores propios de $\nabla^2 f(\mathbf{x})$ pertenecen a $[-L, L]$.

<!--en:fa0b58ec-->
- **Garantía geométrica:** La gráfica de $f$ nunca se eleva por encima de su plano tangente más allá de la parábola isótropa $\tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$.

<!--en:f63f3e6b-->
::: {.slide title="El lema de descenso y el techo de paso 2/L"}

<!--en:b16fe7c7-2-->
[Suavidad]{.kicker}

<!--en:32fa87b0-->
Al sustituir la actualización del descenso de gradiente $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\mathbf{g}_k$ (donde $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$) en el techo cuadrático se obtiene el **lema de descenso**:

<!--en:52f4830a-->
- **Ganancia lineal frente a penalización por curvatura:** La caída de primer orden $-\eta\|\mathbf{g}_k\|^2$ domina para $\eta$ pequeños, mientras que la penalización por curvatura en el peor caso $+\tfrac{L}{2}\eta^2\|\mathbf{g}_k\|^2$ crece cuadráticamente en $\eta$.

<!--en:d348b669-->
- **Ventana de descenso estricto:** El factor $\eta(1 - L\eta/2)$ es estrictamente positivo si y solo si $0 < \eta < 2/L$. En $\eta = 2/L$, la ganancia lineal y la penalización por curvatura se cancelan por completo.

<!--en:f670969c-->
- **Paso óptimo en el peor caso:** Minimizar el techo cuadrático selecciona $\eta = 1/L$, lo que certifica una disminución por paso dada por $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$.

<!--en:3cb4d066-->
::: {.slide title="Visualización del techo cuadrático a lo largo de un paso"}

<!--en:b16fe7c7-3-->
[Suavidad]{.kicker}

<!--en:9803d732-->
En $f(x,y) = \tfrac12(x^2 + 10y^2)$ desde $(2, 1)$, se tiene $L = 10$ y $\|\mathbf{g}_0\|^2 = 104$:

<!--en:f4683ca5-->
- En $\eta = 1/L = 0.1$, el techo garantiza $f \le 1.8$ y el paso alcanza $1.62$.

<!--en:91263d23-->
- Más allá de $2/L = 0.2$, el techo supera $f(\mathbf{x}_0) = 7$ y en $\eta = 0.25$ la pérdida real sube a $12.375$.

<!--en:d608d0b7-->
::: {.slide title="Búsqueda de puntos estacionarios sin convexidad"}

<!--en:1f829d82-->
[Garantías no convexas]{.kicker}

<!--en:1b650644-->
Incluso en paisajes no convexos, el lema de descenso por sí solo impide que la norma del gradiente permanezca grande indefinidamente cuando $f$ está acotada inferiormente por $f_{\mathrm{low}}$:

<!--en:f6d74da4-->
- **Suma telescópica de las caídas por paso:** En $\eta = 1/L$, reescribir el lema de descenso como $\|\mathbf{g}_k\|^2 \le 2L\big(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1})\big)$ y sumar sobre $k = 0, \ldots, K-1$:
  $$\sum_{k=0}^{K-1} \|\nabla f(\mathbf{x}_k)\|^2 \le 2L\big(f(\mathbf{x}_0) - f(\mathbf{x}_K)\big) \le 2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)$$

<!--en:0f81be53-->
- **Tasa sublineal hacia la estacionariedad:** Como el mínimo en $K$ pasos es a lo sumo la media,
  $$\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}$$

<!--en:e7121176-->
Entre los primeros $K$ iterados, al menos uno tiene norma del gradiente $\|\nabla f(\mathbf{x}_k)\| = O(1/\sqrt{K})$, lo que exige únicamente $L$-suavidad y una cota inferior del objetivo.

<!--en:164aba61-->
::: {.slide title="Por qué la estacionariedad no garantiza un mínimo"}

<!--en:4585c242-->
[Trampas no convexas]{.kicker}

<!--en:877ea37d-->
Sin convexidad, $\nabla f(\mathbf{x}) = \mathbf{0}$ no distingue un mínimo de un punto de silla:

<!--en:3287f79a-->
- **Trampa de silla:** $f(x, y) = \tfrac12 x^2 + \cos y$ está acotada inferiormente por $-1$ y es globalmente $1$-suave ($\nabla^2 f = \mathrm{diag}(1, -\cos y)$).

<!--en:da125a4d-->
- **Detención en un paso:** Desde $(1, 0)$ con $\eta = 1/L = 1$, el descenso de gradiente salta directamente a $(0, 0)$, donde $\nabla f(0, 0) = \mathbf{0}$.

<!--en:8f60dbb2-->
- **Meseta subóptima:** GD queda inmovilizado de forma permanente en el punto de silla $f(0, 0) = +1$, dos unidades por encima del mínimo global $f(0, \pi) = -1$.

<!--en:0e41449b-->
- **Un accidente de medida cero:** Solo los puntos iniciales sobre la recta $y = 0$ acaban aquí; desde cualquier $y_0 \neq 0$ pequeño, GD escapa hacia un mínimo.

<!--en:aa97340c-->
::: {.slide title="Búsqueda lineal con retroceso y la regla de Armijo"}

<!--en:f4b57e7c-->
[Tamaños de paso adaptativos]{.kicker}

<!--en:a65dfbd5-->
Cuando $L$ se desconoce o varía localmente (p. ej., $f(x) = \tfrac14 x^4$), la **búsqueda lineal con retroceso** divide un paso de prueba por la mitad ($\eta \leftarrow \eta/2$) hasta que se cumple la condición de Armijo ($c \in (0, 1)$):

<!--en:510cf596-->
- **Descenso suficiente:** Acepta $\eta$ en cuanto la reducción real de la pérdida alcanza la fracción $c$ de la caída lineal de Taylor.

<!--en:3554e19a-->
- **Terminación automática:** Se garantiza que supera la prueba cuando $\eta \le 2(1-c)/L_{\mathrm{loc}}$ y devuelve $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ sin conocer $L_{\mathrm{loc}}$.

<!--en:5397076d-->
::: {.slide title="Retroceso frente a paso fijo en un cuenco cuártico"}

<!--en:f4b57e7c-2-->
[Tamaños de paso adaptativos]{.kicker}

<!--en:9d711c29-->
En $f(x) = \tfrac14 x^4$ desde $x_0 = 3$ con $c = \tfrac12$, la actualización $x \mapsto x(1 - \eta x^2)$ contrae $|x|$ si y solo si $\eta x_0^2 < 2$ ($\eta < 2/9 \approx 0.22$), mientras que la curvatura local en $x_0 = 3$ es $f''(3) = 27$:

<!--en:86185a52-->
Un paso fijo $\eta = 0.3$ (seguro cerca del origen) diverge hasta $6.5 \times 10^{103}$ en $6$ pasos desde $x_0 = 3$. El retroceso parte de $\eta = 0.031 < 1/27$ y duplica $\eta$ automáticamente a medida que el iterado entra en regiones más planas cerca de cero.

<!--en:46e40197-->
::: {.slide title="El modelo cuadrático y el número de condición"}

<!--en:d5f2d7c0-->
[Geometría cuadrática]{.kicker}

<!--en:2ce7919d-->
Cerca de cualquier minimizador local estricto $\mathbf{x}^\star$ con hessiana definida positiva $\mathbf{A} = \nabla^2 f(\mathbf{x}^\star) \succ \mathbf{0}$, trasladar $\mathbf{x}^\star$ al origen produce el modelo cuadrático canónico:

<!--en:c5c1f4de-->
- **Espectro:** $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max} = L$.

<!--en:5d5cf9bd-->
- **Número de condición:** $\kappa = \lambda_{\max} / \lambda_{\min} \ge 1$ mide la razón entre la curvatura más pronunciada y la más plana ($\kappa = 10$ en el cuenco suave, $\kappa = 1000$ en el benchmark del capítulo).

<!--en:7a6770fd-->
::: {.slide title="Desacoplamiento espectral en recursiones escalares"}

<!--en:d5f2d7c0-2-->
[Geometría cuadrática]{.kicker}

<!--en:b3282647-->
Como $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$, el descenso de gradiente aplica el operador lineal $\mathbf{x}_{k+1} = (\mathbf{I} - \eta\mathbf{A})\mathbf{x}_k$. Expresar $\mathbf{x}_k$ en la base ortonormal de vectores propios de $\mathbf{A}$ con coordenadas $u_i^{(k)}$ desacopla por completo las $d$ variables:

<!--en:655459b9-->
- **Límite de estabilidad exacto:** Cada modo se contrae si y solo si $|1 - \eta\lambda_i| < 1$ para todo $i$, lo que exige $0 < \eta < 2/\lambda_{\max} = 2/L$. Así, el umbral suficiente $2/L$ del lema de descenso es también *estrictamente necesario* en funciones cuadráticas.

<!--en:380f7444-->
- **El radio espectral rige la velocidad:** La norma del error en el peor caso decae como $\rho(\eta)^k$, donde $\rho(\eta) = \max_i |1 - \eta\lambda_i| = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$ queda determinado por los dos valores propios extremos.

<!--en:c47d427b-->
::: {.slide title="Barrido de tamaños de paso en torno al límite de estabilidad"}

<!--en:d5f2d7c0-3-->
[Geometría cuadrática]{.kicker}

<!--en:2d4d976f-->
En $\mathbf{A} = \mathrm{diag}(1, 10)$ desde $\mathbf{x}_0 = (1, 1)$, el límite de estabilidad es $2/\lambda_{\max} = 0.20$:

<!--en:0f2f8d0d-->
- Con $\eta = 0.10 = 1/L$, el modo rígido se anula en $1$ paso ($1 - 10\eta = 0$), pero el modo lento avanza con lentitud a $1 - \eta = 0.90$.

<!--en:7acf753a-->
- Con $\eta = 2/11 \approx 0.182$, ambos modos se contraen por $9/11 \approx 0.818$ ($+9/11$ y $-9/11$), lo que reduce el error tras $60$ pasos en dos órdenes de magnitud.

<!--en:e19e9cb5-->
::: {.slide title="El paso fijo óptimo equilibra los modos extremos"}

<!--en:d5f2d7c0-4-->
[Geometría cuadrática]{.kicker}

<!--en:d1d8cfda-->
Como $\lambda \mapsto |1 - \eta\lambda|$ tiene forma de V en $[\lambda_{\min}, \lambda_{\max}]$, $\rho(\eta)$ se minimiza igualando las magnitudes de contracción en los dos extremos:

<!--en:e2cebd80-->
- **Tasa de contracción óptima:**
  $$\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$$

<!--en:2f34e9ee-->
- **Complejidad lineal en iteraciones:** Alcanzar $\|\mathbf{x}_k\| \le \epsilon\|\mathbf{x}_0\|$ requiere $k \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ pasos ($69$ para $\kappa=10$, $6{,}908$ para $\kappa=1000$).

<!--en:db51c521-->
::: {.slide title="Entrenamiento de redes neuronales en el borde de estabilidad"}

<!--en:1977ae3e-->
[Dinámica del aprendizaje profundo]{.kicker}

<!--en:db920d74-->
- **Agudización progresiva:** Durante el descenso de gradiente con lote completo en redes profundas, la agudeza máxima de la hessiana $\lambda_{\max}(\nabla^2 f(\mathbf{x}_k))$ sube hasta alcanzar el límite de estabilidad $2/\eta$ y oscila en torno a él.

<!--en:87430ab3-->
- **Por qué se producen picos de pérdida:** Cuando $\lambda_{\max} > 2/\eta$, el factor multiplicativo del modo principal $1 - \eta\lambda_{\max} < -1$ oscila con amplitud creciente.

<!--en:995af7ff-->
- **Autoestabilización más allá de las cuadráticas:** Los términos de Taylor de tercer orden acoplan la oscilación con la variación de la curvatura y dirigen el iterado hacia regiones más planas donde $\lambda_{\max} \approx 2/\eta$.

<!--en:d5878e84-->
::: {.slide title="Cómo la convexidad mejora las garantías de convergencia"}

<!--en:612a075e-->
[Jerarquía de tasas]{.kicker}

<!--en:94274138-->
Añadir supuestos estructurales sobre $f$ eleva el descenso de gradiente ($\eta = 1/L$) de la estacionariedad local a la optimalidad global y la convergencia geométrica:

<!--en:7b13f436-->
| Clase de función objetivo | Supuesto matemático | Tasa garantizada con $\eta = 1/L$ | Pasos para exactitud $\epsilon$ |

<!--en:c1468507-->
| **Suave no convexa** | $\nabla f$ es $L$-Lipschitz, $f \ge f_{\mathrm{low}}$ | $\min_{k < K}\|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L(f_0 - f_{\mathrm{low}})}{K}$ | $O(1/\epsilon^2)$ para $\|\nabla f\| \le \epsilon$ |

<!--en:b5cf2347-->
| **Suave convexa** | $L$-suave y $\nabla^2 f(\mathbf{x}) \succeq \mathbf{0}$ | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | $O(1/\epsilon)$ para $f - f^\star \le \epsilon$ |

<!--en:71e414ea-->
| **Fuertemente convexa** | $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$ ($\kappa = L/\mu$) | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | $O(\kappa \log(1/\epsilon))$ |

<!--en:8e11488b-->
| **Cuadrática en $\eta^\star$** | $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $\eta^\star = \frac{2}{\mu + L}$ | $f(\mathbf{x}_k) - f^\star \le \bigl(\frac{\kappa - 1}{\kappa + 1}\bigr)^{2k}(f_0 - f^\star)$ | $\approx \frac{\kappa}{4}\log(1/\epsilon)$ para $f - f^\star$ |

<!--en:b81f2fe0-->
::: {.slide title="Momentum de bola pesada: velocidad con memoria"}

<!--en:331a968b-->
[Momentum]{.kicker}

<!--en:e24ed384-->
El descenso de gradiente requiere $O(\kappa)$ pasos porque un paso sin memoria no puede amortiguar las oscilaciones empinadas sin frenar las direcciones planas. El **momentum de bola pesada** de Polyak mantiene una velocidad ponderada exponencialmente $\mathbf{v}_k$ y actualiza $\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}$:

<!--en:faff339e-->
- **Recurrencia de dos pasos:** Al eliminar $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$ se obtiene $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla f(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$.

<!--en:48d9cbf3-->
- **Acción doble:** Los gradientes opuestos a lo largo de las paredes empinadas se cancelan; los gradientes alineados a lo largo del fondo plano acumulan velocidad.

<!--en:87de0bb8-->
::: {.slide title="Polinomio característico de un modo con momentum"}

<!--en:e4b5ea71-->
[Análisis del momentum]{.kicker}

<!--en:918df085-->
En la base de vectores propios de una cuadrática $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, cada modo $u_k$ con valor propio $\lambda$ obedece la recurrencia lineal de segundo orden $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$. Al sustituir $u_k = z^k$ se obtiene la ecuación característica:

<!--en:7c0f438d-->
- **Régimen de raíces complejas conjugadas:** El discriminante $(1 + \beta - \eta\lambda)^2 - 4\beta$ es no positivo siempre que:
  $$(1 - \sqrt{\beta})^2 \le \eta\lambda \le (1 + \sqrt{\beta})^2$$

<!--en:0d95b1e5-->
- **Módulo de raíz igualado:** Cuando las raíces $z, \bar{z}$ son complejas conjugadas, su producto es el término constante $z\bar{z} = |z|^2 = \beta$, de modo que **ambas raíces tienen módulo $|z| = \sqrt{\beta}$ con independencia de $\lambda$**.

<!--en:fbc84172-->
- **Raíces dobles en los extremos:** En las dos fronteras $\eta\lambda = (1 \pm \sqrt{\beta})^2$, una raíz real repetida $z = \pm\sqrt{\beta}$ introduce un prefactor lineal $|u_k| \le C\,k\,\beta^{k/2}$.

<!--en:276c8073-->
::: {.slide title="Ajuste óptimo del momentum de bola pesada y ley √κ"}

<!--en:e4b5ea71-2-->
[Análisis del momentum]{.kicker}

<!--en:532cab75-->
Colocar los valores propios extremos $\lambda_{\min}$ y $\lambda_{\max}$ justo en los extremos del intervalo de raíces complejas, $\eta\lambda_{\min} = (1 - \sqrt{\beta})^2$ y $\eta\lambda_{\max} = (1 + \sqrt{\beta})^2$, sitúa cada modo en la circunferencia de radio $\sqrt{\beta^\star}$ con tamaño de paso $\eta_{\mathrm{HB}} = 4 / (\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}})^2$:

<!--en:f57e51b6-->
- **Tasa de contracción acelerada:** Cada modo se contrae a la tasa
  $$\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$$

<!--en:ffa67498-->
- **Aceleración:** La complejidad en iteraciones pasa de $O(\kappa\log\tfrac{1}{\epsilon})$ a $O(\sqrt{\kappa}\log\tfrac{1}{\epsilon})$.

<!--en:7b77af16-->
::: {.slide title="Aceleración de Nesterov y garantías globales"}

<!--en:fbc4ca8c-->
[Métodos acelerados]{.kicker}

<!--en:9d86986d-->
El **gradiente acelerado de Nesterov** evalúa $\nabla f$ en el punto adelantado $\tilde{\mathbf{x}}_k = \mathbf{x}_k + \beta\mathbf{v}_k$:

<!--en:52deeb4f-->
- **Frenado anticipado:** Si el momentum lleva el iterado cuesta arriba, $\nabla f(\tilde{\mathbf{x}}_k)$ apunta hacia atrás y frena *antes* de sobrepasar el mínimo.

<!--en:6fbfbee4-->
- **Tasas óptimas minimax:** Alcanza $O(\sqrt{\kappa}\log(1/\epsilon))$ globalmente en todos los objetivos $L$-suaves y $\mu$-fuertemente convexos, y $O(1/k^2)$ en objetivos suaves convexos (igualando la cota inferior de Nemirovski-Yudin).

<!--en:9f8aa561-->
::: {.slide title="Evaluación del escalado de iteraciones según κ"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:58a88bb3-->
Medir el número exacto de iteraciones necesarias para alcanzar $\|\mathbf{x}_k\| \le 10^{-6}\|\mathbf{x}_0\|$ en $\mathrm{diag}(1, \kappa)$ desde $(1, 1)$ confirma las leyes de escalado lineal en $\kappa$ frente a $\sqrt{\kappa}$:

<!--en:68e0af14-->
- El **descenso de gradiente** permanece fijo en $k/\kappa \approx 6.9$ ($6{,}908$ pasos en $\kappa = 1000$).

<!--en:349bfd98-->
- El **momentum de bola pesada** termina en $315$ pasos en $\kappa = 1000$; su razón $k/\sqrt{\kappa}$ aumenta gradualmente ($8.5$ $\to$ $10.0$) debido al prefactor de raíz doble del bloque de Jordan $k\rho_{\mathrm{HB}}^k$, en concordancia con $k \approx \frac{\sqrt{\kappa}}{2}(\log 10^6 + \log k)$.

<!--en:feabfc93-->
::: {.slide title="Repaso de conceptos: tamaños de paso y tasas de momentum"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:500bb39c-->
Sea la función objetivo cuadrática $f(x_1, x_2) = \tfrac12(x_1^2 + 100\,x_2^2)$ con valores propios $\lambda_{\min} = 1$, $\lambda_{\max} = 100$ ($\kappa = 100$):

<!--en:afa3b209-->
1. ¿Cuál es la tasa de aprendizaje estable máxima para el descenso de gradiente, el paso fijo óptimo $\eta^\star$ y el factor de contracción por paso $\rho(\eta^\star)$?

<!--en:3abbe8ed-->
2. ¿Aproximadamente cuántos pasos de descenso de gradiente se necesitan para reducir $\|\mathbf{x}_k\|$ en un factor de $10^{-6}$?

<!--en:78cc9e20-->
3. ¿Qué factor de contracción $\rho_{\mathrm{HB}}$ alcanza el momentum de bola pesada ajustado y aproximadamente cuántos pasos necesita (incluido el término logarítmico de la raíz doble)?

<!--en:fa08144f-->
**Respuestas:** **(1)** Límite de estabilidad: $2/L = 0.02$. Paso óptimo: $\eta^\star = 2/(1 + 100) = 2/101 \approx 0.0198$. Factor de contracción: $\rho(\eta^\star) = 99/101 \approx 0.9802$. **(2)** $\log(10^6)/\log(101/99) \approx \frac{100}{2}\ln(10^6) \approx 691$ pasos. **(3)** Con $\sqrt{\kappa} = 10$, $\rho_{\mathrm{HB}} = (10 - 1)/(10 + 1) = 9/11 \approx 0.818$. El decaimiento geométrico puro predice $69$ pasos, y el factor de raíz doble $k\rho_{\mathrm{HB}}^k$ añade $\frac{\sqrt{\kappa}}{2}\ln k \approx 24$ pasos, lo que coincide con los $93$ pasos medidos.

<!--en:fdd970e4-->
::: {.slide title="Resumen: métodos de primer orden y curvatura"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:96a945e3-->
| Método / Concepto | Regla de paso / Fórmula | Contracción / Garantía | Idea clave |

<!--en:0a0b4b5e-->
| **Lema de descenso** | $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$, $0 < \eta < 2/L$ | $\Delta f \le -\eta(1 - L\eta/2)\|\mathbf{g}_k\|^2$ | La curvatura máxima $L$ limita el paso seguro a $2/L$ |

<!--en:af29671f-->
| **Retroceso (Armijo)** | Reducir $\eta$ a la mitad hasta que $f(\mathbf{x} - \eta\mathbf{g}) \le f(\mathbf{x}) - c\eta\|\mathbf{g}\|^2$ | Halla $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ | Se adapta a la curvatura local sin conocer $L$ |

<!--en:afbea15c-->
| **GD de paso fijo óptimo** | $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ | $\rho_{\mathrm{GD}} = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$ | El número de iteraciones escala linealmente con $\kappa = L/\mu$ |

<!--en:e05fbbf9-->
| **Momentum de bola pesada** | $\mathbf{v}_{k+1} = \beta^\star\mathbf{v}_k - \eta_{\mathrm{HB}}\mathbf{g}_k$ | $\rho_{\mathrm{HB}} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$ | Las raíces complejas igualan todos los modos en el módulo $\sqrt{\beta^\star}$ |

<!--en:f12bf86d-->
| **Anticipación de Nesterov** | $\mathbf{v}_{k+1} = \beta\mathbf{v}_k - \frac{1}{L}\nabla f(\mathbf{x}_k + \beta\mathbf{v}_k)$ | $\rho_{\mathrm{NAG}} = 1 - \frac{1}{\sqrt{\kappa}}$ ($O(1/k^2)$ si $\mu=0$) | Alcanza el $O(\sqrt{\kappa})$ óptimo de forma global más allá de las cuadráticas |
