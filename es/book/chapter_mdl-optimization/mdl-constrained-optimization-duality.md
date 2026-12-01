<!--en:2867bcfd-->
# Optimización con restricciones

<!--en:0e94fa30-->
Hasta ahora, cada parámetro que optimizamos podía tomar cualquier valor real, por lo que encontrar un mínimo consistía en buscar un punto donde se anulara el gradiente. Muchas magnitudes en aprendizaje profundo no tienen esa libertad. Los pesos de atención deben ser no negativos y sumar uno, el recorte de gradientes (en inglés, gradient clipping) limita la norma de una actualización a un umbral, un presupuesto de norma restringe el tamaño de un vector de pesos y una máquina de vectores de soporte exige que todo margen de entrenamiento sea al menos uno. Cuando las variables deben permanecer dentro de una región factible, el gradiente rara vez se anula en el óptimo y el criterio del gradiente nulo de las secciones anteriores deja de funcionar. ¿Cómo reconocemos un punto óptimo bajo restricciones y cómo lo calculamos?

<!--en:40c9fac7-->
El recorte de gradientes ofrece el ejemplo concreto más sencillo. Supongamos que queremos recortar el vector $\mathbf{y} = (3, 4)$ para que su norma sea como máximo $1$. Un cambio de escala a longitud unitaria devuelve $(0.6, 0.8)$, que es el punto del disco unitario más cercano a $\mathbf{y}$. En otras palabras, $(0.6, 0.8)$ minimiza la distancia al cuadrado $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ sobre el disco $\|\mathbf{x}\| \le 1$, y alcanza el valor óptimo $f = 8$. Sin embargo, allí el gradiente es $(-2.4, -3.2)$, lejos de cero. Lo que hace que $(0.6, 0.8)$ sea óptimo es que ninguna dirección *permitida* reduce $f$: todo desplazamiento que mantiene $\|\mathbf{x}\| \le 1$ o bien aumenta $f$, o bien lo deja inalterado a primer orden. Para abordar problemas como este necesitamos tanto un sustituto para la condición de gradiente nulo como un sustituto para el descenso de gradiente ordinario, que por sí solo se saldría directamente de la región factible.

<!--en:e2aca00f-->
El sustituto de «el gradiente es cero» introduce un escalar por cada restricción, denominado su *multiplicador*, que mide con qué intensidad presiona el óptimo contra esa restricción. En $(0.6, 0.8)$, la frontera empuja en sentido contrario con intensidad $4$ a lo largo de la normal exterior, de modo que $(-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$. Los multiplicadores proporcionan las condiciones de optimalidad de primer orden: la condición de Lagrange para restricciones de igualdad y las condiciones de Karush-Kuhn-Tucker (KKT) para desigualdades. Por su parte, la proyección que llevó $(3, 4)$ a $(0.6, 0.8)$ sugiere un algoritmo directo: dar un paso ordinario de gradiente y proyectar después sobre el punto factible más cercano. Cuando una frontera rígida se reemplaza por una penalización con vértice, como la penalización de valor absoluto que el lasso impone a cada peso, la proyección se generaliza a un *paso proximal*, que lleva los pesos pequeños a ceros exactos. A lo largo de toda la sección, la convexidad (:numref:`sec_mdl-convexity`) es lo que convierte estas condiciones en garantías de optimalidad global y asegura que los algoritmos converjan.

<!--en:c13c2743-->
Tres ideas articulan la sección: las condiciones KKT y su suficiencia para problemas convexos, la desigualdad del ángulo obtuso que caracteriza a una proyección y la umbralización suave (en inglés, soft-thresholding).

<!--en:44420906-->
## Restricciones de igualdad y multiplicadores de Lagrange

<!--en:4d911d1c-->
### Tangencia y condición de Lagrange

<!--en:22daf9e8-->
Las restricciones de igualdad son más sencillas que las de desigualdad, así que empecemos sustituyendo el disco sólido del ejemplo de recorte por su frontera: minimizar $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ con $\mathbf{y} = (3, 4)$ sobre la circunferencia unitaria, escrita como $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$. De manera más general, queremos minimizar una función objetivo diferenciable $f : \mathbb{R}^n \to \mathbb{R}$ sujeta a una única restricción de igualdad,

<!--en:e4132a97-->
Como la región factible es una superficie (una curva en dos dimensiones) y no una región de dimensión completa, todo desplazamiento factible debe permanecer sobre esa superficie.

<!--en:2cdfffbb-->
La :numref:`fig_mdl-opt-lagrange-tangency` ilustra la firma geométrica de un óptimo. Supongamos que nos situamos en un punto factible donde un conjunto de nivel de $f$ *cruza* la circunferencia. Entonces $\nabla f$ tiene una componente no nula a lo largo de la circunferencia, de modo que deslizarse sobre ella en sentido opuesto a esa componente reduce $f$ sin salir de la región factible. Un punto así no puede ser óptimo. Un óptimo solo puede darse donde el conjunto de nivel es *tangente* a la circunferencia, de manera que todo desplazamiento a lo largo de ella deja $f$ inalterada a primer orden. Como las curvas tangentes comparten vectores normales paralelos, $\nabla f$ debe ser un múltiplo escalar de $\nabla h$ en el óptimo.

<!--en:c119099e-->
![Minimización de $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$ con $\mathbf{y}=(3,4)$ sobre la circunferencia unitaria $h(\mathbf{x})=0$. Donde un conjunto de nivel cruza la circunferencia, $\nabla f$ tiene una componente a lo largo de la restricción, lo que proporciona una dirección de descenso factible. En $\mathbf{x}^\star=(0.6,0.8)$, el conjunto de nivel es tangente a la circunferencia y $\nabla f=-4\,\nabla h$. El punto antípoda $(-0.6,-0.8)$ también satisface la condición de tangencia, con $\nu=-6$, y es el máximo.](../img/mdl-opt-lagrange-tangency.svg)

<!--en:00542f2e-->
**Proposición (condición de Lagrange).** *Sea $\mathbf{x}^\star$ un mínimo local de $f$ en $\{\mathbf{x} : h(\mathbf{x}) = 0\}$. Supongamos que $f$ es diferenciable en $\mathbf{x}^\star$, que $h$ es continuamente diferenciable cerca de $\mathbf{x}^\star$ y que $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$. Entonces existe un único escalar $\nu^\star$, el **multiplicador de Lagrange**, tal que*

<!--en:a8e53cd0-->
En palabras, el gradiente de la función objetivo queda equilibrado por un múltiplo del vector normal a la restricción. Esta es la misma condición de Lagrange demostrada en la :numref:`subsec_mdl-lagrange`, donde la restricción se escribe como $g(\mathbf{x}) = c$ y la condición como $\nabla f = \mu\,\nabla g$. Tomar $h = g - c$ y $\nu = -\mu$ reconcilia ambas formas; aquí empleamos el signo más porque coincide con el signo del lagrangiano que introducimos a continuación.

<!--en:8c81616a-->
Al comprobar el punto de tangencia $(0.6, 0.8)$ en la :numref:`fig_mdl-opt-lagrange-tangency`, obtenemos $\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$ y $\nabla h = \mathbf{x} = (0.6, 0.8)$. Los dos vectores son efectivamente paralelos, con $\nabla f = -4\,\nabla h$, lo que da $\nu^\star = 4$.

<!--en:45f64196-->
El supuesto $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ es el primer ejemplo de una **calificación de restricciones** (en inglés, constraint qualification), y resulta esencial, no un mero tecnicismo. Consideremos la minimización de $f(\mathbf{x}) = x_1$ sujeta a $h(\mathbf{x}) = x_1^2 + x_2^2 = 0$. La región factible consta del único punto $\mathbf{0}$, que es automáticamente el mínimo. Sin embargo, $\nabla f(\mathbf{0}) = (1, 0)$ mientras que $\nabla h(\mathbf{0}) = \mathbf{0}$, de modo que ningún multiplicador $\nu^\star$ puede satisfacer la :eqref:`eq_mdl-opt-lagrange-condition`. Como la región factible se ha reducido a un único punto sin direcciones tangentes, el argumento de tangencia no tiene de dónde sujetarse.

<!--en:9cb507a0-->
### El lagrangiano

<!--en:075d0b3e-->
Observemos que tenemos dos incógnitas, $\mathbf{x}$ y $\nu$, y dos requisitos: gradientes paralelos y factibilidad. Ambos requisitos se pueden agrupar en la estacionariedad de una sola función de $(\mathbf{x}, \nu)$, llamada **lagrangiano**, que suma al objetivo la restricción ponderada por su multiplicador:

<!--en:d2e34577-->
Igualar a cero todas las derivadas parciales de $\mathcal{L}$ produce

<!--en:0e95aa19-->
con lo que se recuperan a la vez la :eqref:`eq_mdl-opt-lagrange-condition` y la restricción de igualdad. De este modo, un problema de optimización con restricciones en $\mathbf{x}$ se convierte en un problema de estacionariedad sin restricciones en $(\mathbf{x}, \nu)$.

<!--en:150fe69f-->
Resolvamos el problema de la circunferencia unitaria mediante el lagrangiano. La estacionariedad respecto a $\mathbf{x}$ da $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$, de modo que $\mathbf{x} = \mathbf{y}/(1 + \nu)$ debe situarse en la recta que pasa por el origen y por $\mathbf{y}$. Imponer la factibilidad, $\|\mathbf{x}\| = 1$, exige entonces $|1 + \nu| = \|\mathbf{y}\| = 5$, lo que produce dos soluciones:

<!--en:ee3fa255-->
* $\nu = 4$: $\mathbf{x} = (0.6, 0.8)$, a distancia $4$ de $\mathbf{y}$, con $f = 8$;

<!--en:8446d07f-->
* $\nu = -6$: $\mathbf{x} = (-0.6, -0.8)$, a distancia $6$ de $\mathbf{y}$, con $f = 18$.

<!--en:d9631d07-->
La segunda solución es el punto de la circunferencia *más alejado* de $\mathbf{y}$. Esto pone de relieve una salvedad importante: la condición de Lagrange es necesaria, no suficiente, porque se cumple en todo punto estacionario de $f$ sobre la superficie, incluidos máximos y puntos de silla. Aquí el signo del multiplicador distingue el mínimo del máximo. Cuando pasemos a las restricciones de desigualdad en la sección siguiente, las condiciones KKT convertirán ese signo en una regla general.

<!--en:6b4aea98-->
Cuando hay múltiples restricciones de igualdad $h_j(\mathbf{x}) = 0$ para $j = 1, \ldots, p$, cada restricción recibe su propio multiplicador y el lagrangiano pasa a ser $\mathcal{L} = f + \sum_j \nu_j h_j$. Siempre que los gradientes de las restricciones $\nabla h_j(\mathbf{x}^\star)$ sean linealmente independientes, el mismo razonamiento muestra que $\nabla f(\mathbf{x}^\star)$ pertenece al *espacio generado* por las normales a las restricciones; es decir, el gradiente de la función objetivo queda equilibrado por una combinación lineal de los gradientes de las restricciones.

<!--en:290942e6-->
### El punto más cercano en un hiperplano

<!--en:a7816eb9-->
El problema con restricciones más sencillo con una restricción lineal busca el punto de un hiperplano más cercano al origen: minimizar $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|^2$ sujeto a $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$. Igualar a cero el gradiente de $\mathcal{L} = \tfrac12\|\mathbf{x}\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$ da $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$, por lo que el punto más cercano debe situarse a lo largo del vector normal $\mathbf{a}$. Al sustituir $\mathbf{x} = -\nu\mathbf{a}$ en la restricción se obtiene $-\nu\|\mathbf{a}\|^2 = b$, lo que fija $\nu^\star = -b/\|\mathbf{a}\|^2$. Por tanto, la solución y el valor óptimo son

<!--en:904be79b-->
Geométricamente, el punto más cercano se sitúa a distancia $b/\|\mathbf{a}\|$ a lo largo de la normal unitaria $\mathbf{a}/\|\mathbf{a}\|$, lo que coincide con la fórmula de proyección de la :numref:`sec_mdl-geometry-linear-algebraic-ops`.

<!--en:d86f540d-->
Para $\mathbf{a} = (3, 4)$ y $b = 5$, llegamos de nuevo a $(0.6, 0.8)$, esta vez con $\nu^\star = -0.2$ y $p^\star = \tfrac12$: la recta $3x_1 + 4x_2 = 5$ es tangente a la circunferencia unitaria en $(0.6, 0.8)$. El multiplicador es más que un recurso algebraico. Si desplazamos ligeramente $b$ de $5$ a $5.1$, alejando un poco la recta del origen, el valor óptimo aumenta en aproximadamente $0.02 = -\nu^\star \cdot 0.1$. Como mostrará la :numref:`subsec_mdl-shadow-prices` con toda generalidad, esto es lo que mide siempre un multiplicador: la sensibilidad del valor óptimo ante un desplazamiento de su restricción.

<!--en:845d66e9-->
## Restricciones de desigualdad y condiciones KKT

<!--en:6d439bac-->
### Restricciones activas e inactivas

<!--en:a58f414a-->
La mayoría de las restricciones en aprendizaje automático son unilaterales: una
norma debe ser como máximo $r$, una probabilidad al menos $0$, o no debe
superarse un presupuesto de recursos. Escribimos las restricciones de
desigualdad en la forma estándar

<!--en:a2168a9b-->
de modo que cada función $g_i$ es negativa en el interior estricto de su región
y cero en su frontera. En una solución $\mathbf{x}^\star$, toda desigualdad cae
en uno de dos regímenes. Si $g_i(\mathbf{x}^\star) < 0$, la restricción es
**inactiva**: la solución se encuentra estrictamente en el interior de la
región, por lo que localmente la restricción no tiene efecto. Si
$g_i(\mathbf{x}^\star) = 0$, la restricción es **activa**: la solución se sitúa
justo sobre la frontera, donde la desigualdad actúa como una igualdad.

<!--en:a34f5462-->
El recorte de gradientes ilustra ambos regímenes con claridad. Supongamos que
proyectamos un vector $\mathbf{y}$ sobre la bola euclidiana de radio $r$ al
minimizar $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ sujeto a
$g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - r^2) \le 0$. Al introducir un
multiplicador $\lambda$, la estacionariedad de $f + \lambda g$ produce
$(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$, de modo que
$\mathbf{x} = \mathbf{y}/(1 + \lambda)$ es siempre un cambio de escala radial de
$\mathbf{y}$. Qué régimen se aplica depende de $\|\mathbf{y}\|$:

<!--en:9c6e1853-->
* Si $\|\mathbf{y}\| \le r$, entonces $\mathbf{y}$ ya es factible y minimiza $f$
  directamente. La restricción es inactiva, $\lambda^\star = 0$ y
  $\mathbf{x}^\star = \mathbf{y}$; por ejemplo, $\mathbf{y} = (0.3, 0.4)$ con
  $r = 1$ permanece sin cambios.

<!--en:4e5d4527-->
* Si $\|\mathbf{y}\| > r$, ningún punto interior puede ser óptimo, ya que todo
  mínimo interior tendría que ser un mínimo sin restricciones de $f$, y el único
  mínimo sin restricciones es el punto no factible $\mathbf{y}$. Por tanto, la
  restricción debe ser activa, y $\|\mathbf{x}^\star\| = r$ impone
  $\lambda^\star = \|\mathbf{y}\|/r - 1 > 0$. Para $\mathbf{y} = (3, 4)$ y
  $r = 1$, obtenemos $\lambda^\star = 4$, $\mathbf{x}^\star = (0.6, 0.8)$ y
  $p^\star = \tfrac12 \cdot 4^2 = 8$.

<!--en:85e5d559-->
Ambos casos se resumen en una sola fórmula,

<!--en:7b0983c6-->
que deja intactos los vectores cortos y cambia la escala de los largos a norma
$r$. Aplicado a un vector de gradiente, esto constituye el *recorte de
gradientes* :cite:`Pascanu.Mikolov.Bengio.2013`. En código, la distinción de
casos se reduce a un único `max`, y podemos comprobar directamente que, en el
punto recortado, el gradiente de $f$ se cancela con $\lambda^\star$ veces el
gradiente de la restricción $\nabla g(\mathbf{x}) = \mathbf{x}$.

<!--en:84fda57e-->
La estacionariedad se cumple aunque $\nabla f$ está lejos de cero: el gradiente
de la función objetivo $(-2.4, -3.2)$ y el empuje de la frontera $(2.4, 3.2)$
suman cero, y el multiplicador $\lambda^\star = 4$ da la razón entre sus
longitudes.

<!--en:c8995615-->
Observemos el significado geométrico del signo del multiplicador. Como
$g(\mathbf{x})$ crece al salir de la bola, su gradiente $\nabla g = \mathbf{x}$
apunta hacia afuera. La estacionariedad escrita como
$-\nabla f = \lambda\nabla g$ con $\lambda > 0$ indica que la dirección de
descenso $-\nabla f$ tira hacia afuera, mientras que la pared de la frontera
empuja en sentido contrario. Si $-\nabla f$ apuntara hacia adentro, podríamos
dar un paso hacia el interior de la bola para reducir $f$, por lo que el punto
no sería óptimo. Un multiplicador negativo queda, por tanto, descartado:
$\lambda = -6$ seleccionaría el punto lejano $(-0.6, -0.8)$ sobre la
circunferencia, que es un máximo y no un mínimo sobre el disco. A diferencia de
una restricción de igualdad, una pared de desigualdad empuja en un solo sentido.

<!--en:1430fa5b-->
### Condiciones de Karush-Kuhn-Tucker

<!--en:3d991241-->
Al combinar restricciones de desigualdad y de igualdad obtenemos el problema
general de optimización

<!--en:cd35ba8a-->
Su **lagrangiano** asigna un multiplicador a cada restricción y exige que los
multiplicadores de desigualdad sean no negativos:

<!--en:06da237d-->
En todo mínimo local $\mathbf{x}^\star$ donde se cumpla una calificación de
restricciones (precisaremos cuáles en la subsección siguiente), existen
multiplicadores que satisfacen las cuatro **condiciones de Karush-Kuhn-Tucker
(KKT)** :cite:`Karush.1939,Kuhn.Tucker.1951`:

<!--en:abfae1b8-->
Ya vimos las tres primeras condiciones en los ejemplos anteriores: un equilibrio
de gradientes, el cumplimiento de las propias restricciones y la restricción de
signo unilateral sobre los multiplicadores de desigualdad. La cuarta, la
**holgura complementaria** (en inglés, complementary slackness), establece que
para cada $i$ al menos uno entre $\lambda_i^\star$ y $g_i(\mathbf{x}^\star)$
debe anularse. En consecuencia, toda restricción inactiva
($g_i(\mathbf{x}^\star) < 0$) recibe automáticamente $\lambda_i^\star = 0$ y
desaparece de la ecuación de estacionariedad. Conviene tener presente una
asimetría sutil: un multiplicador positivo garantiza que la restricción es
activa, pero una restricción activa puede tener $\lambda_i^\star = 0$ si toca
$\mathbf{x}^\star$ sin ejercer fuerza alguna. En el ejemplo de la proyección
sobre la bola, la holgura complementaria codifica exactamente la distinción de
casos que hicimos a mano, y en $(0.6, 0.8)$ tenemos
$\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$.

<!--en:bbd23a40-->
La :numref:`fig_mdl-opt-kkt-active-set` muestra conjuntamente la geometría de la
estacionariedad y la factibilidad dual. En el óptimo, la dirección de descenso
$-\nabla f$ debe ser una combinación lineal no negativa de las normales
exteriores de las restricciones activas. De forma equivalente, $-\nabla f$
pertenece al cono generado por esas normales exteriores (el *cono normal*),
mientras que las restricciones inactivas no aportan nada.

<!--en:426e7ac3-->
![Geometría de las condiciones KKT sobre una región factible definida por dos restricciones de desigualdad. En (a), una restricción es activa en $\mathbf{x}^\star$ y la otra es inactiva: $-\nabla f$ se alinea con la normal exterior activa con $\lambda_1 > 0$, mientras que $\lambda_2 = 0$. En (b), ambas restricciones son activas en una esquina, por lo que $-\nabla f$ debe situarse en el cono normal sombreado generado por ambas normales exteriores. Los arcos naranjas muestran conjuntos de nivel de $f$ alrededor de su minimizador sin restricciones (+).](../img/mdl-opt-kkt-active-set.svg)

<!--en:98f28c69-->
Al igual que la condición de Lagrange, las condiciones KKT son condiciones de
primer orden y no son suficientes por sí solas. Consideremos la minimización de
$f(x) = -x^2$ en $[-1, 1]$, formulada como $x - 1 \le 0$ y $-1 - x \le 0$. En
$x = 0$, el gradiente se anula, ambas restricciones son inactivas y asignar cero
a ambos multiplicadores satisface las cuatro condiciones KKT; sin embargo,
$x = 0$ es el *máximo*. Los verdaderos mínimos $x = \pm 1$ también son puntos
KKT, cada uno con multiplicador $2$ en su restricción de frontera activa.

<!--en:3ee3f851-->
### Calificaciones de restricciones y suficiencia

<!--en:7a5416b2-->
Esto deja dos preguntas complementarias. Primero, ¿cuándo está *garantizado* que
un mínimo local satisfaga las condiciones KKT? Segundo, ¿cuándo está
*garantizado* que un punto KKT sea un mínimo?

<!--en:166c0f5e-->
Para la primera pregunta, la respuesta es análoga al caso con igualdades: un
mínimo debe satisfacer las condiciones KKT siempre que se cumpla una
calificación de restricciones. La condición general más habitual es la
*calificación de restricciones por independencia lineal* (en inglés, linear
independence constraint qualification, LICQ). Supongamos que $\mathbf{x}^\star$
es un mínimo local del problema de la :eqref:`eq_mdl-opt-standard-problem` con
$f$, $g_i$ y $h_j$ continuamente diferenciables. Si los gradientes de todas las
restricciones de desigualdad activas junto con los gradientes de todas las
restricciones de igualdad,
$\{\nabla g_i(\mathbf{x}^\star) : g_i(\mathbf{x}^\star) = 0\} \cup \{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\}$,
son linealmente independientes, entonces se garantiza la existencia de
multiplicadores que satisfacen la :eqref:`eq_mdl-opt-kkt`
(:citet:`Nocedal.Wright.2006`, capítulo 12). La LICQ generaliza directamente
$\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, y el ejercicio
:exref:`ex_mdl-constrained-degenerate-constraints` ilustra qué puede fallar
cuando no se cumple.

<!--en:98df1be5-->
En los problemas convexos existe una comprobación mucho más sencilla que solo
requiere encontrar un único punto factible, en lugar de examinar gradientes en
la solución desconocida. Llamamos *convexo* al problema de la
:eqref:`eq_mdl-opt-standard-problem` cuando $f$ y cada $g_i$ son convexas y cada
$h_j$ es afín. Un problema convexo satisface la **condición de Slater**
:cite:`Slater.1950` si existe un punto $\bar{\mathbf{x}}$ tal que

<!--en:4aad0c89-->
En términos sencillos, $\bar{\mathbf{x}}$ debe ser factible y situarse
estrictamente en el interior de cada restricción de desigualdad curva; si todas
las restricciones son afines, la mera factibilidad ya satisface la condición de
Slater. (Cuando $f$ o alguna $g_i$ solo está definida en un subconjunto de
$\mathbb{R}^n$, caso que no se dará aquí, $\bar{\mathbf{x}}$ debe pertenecer
también al interior relativo de ese dominio). Para la bola euclidiana,
$\bar{\mathbf{x}} = \mathbf{0}$ sirve de inmediato porque
$g(\mathbf{0}) = -r^2/2 < 0$. Siempre que se cumpla la condición de Slater en un
problema convexo con $f$ y $g_i$ diferenciables, todo mínimo es un punto KKT
:cite:`Boyd.Vandenberghe.2004`. La razón de fondo es la dualidad fuerte, que la
:numref:`subsec_mdl-strong-duality` deduce a partir de esa misma condición.

<!--en:aa6929d5-->
La convexidad también resuelve la segunda pregunta y proporciona el resultado
más útil de esta sección.

<!--en:e34b34f1-->
**Proposición (suficiencia de las condiciones KKT bajo convexidad).** *En el
problema de la :eqref:`eq_mdl-opt-standard-problem`, sean $f$ y cada $g_i$
convexas y diferenciables, y sea cada $h_j$ afín. Si
$(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$
satisface las condiciones KKT de la :eqref:`eq_mdl-opt-kkt`, entonces
$\mathbf{x}^\star$ es un mínimo global.*

<!--en:5342166d-->
**Demostración.** Definimos
$\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$.
Como $\lambda_i^\star \ge 0$, la función $\varphi$ es una combinación no
negativa de funciones convexas más términos afines, por lo que $\varphi$ es
convexa. La estacionariedad establece que
$\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$, de modo que $\mathbf{x}^\star$
es un minimizador *global* de $\varphi$ en todo $\mathbb{R}^n$. Tomemos ahora
cualquier punto factible $\mathbf{x}$. Dado que $\lambda_i^\star \ge 0$,
$g_i(\mathbf{x}) \le 0$ y $h_j(\mathbf{x}) = 0$, tenemos

<!--en:9c7ce807-->
donde la última igualdad se sigue de la holgura complementaria
($\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$) y de la factibilidad primal
($h_j(\mathbf{x}^\star) = 0$). $\blacksquare$

<!--en:5fe45b2c-->
Observemos un principio más amplio escondido en esta breve demostración. Para
*cualesquiera* multiplicadores fijos con $\boldsymbol{\lambda} \ge 0$, la
primera desigualdad vale para todo punto factible $\mathbf{x}$, por lo que
minimizar el lagrangiano respecto a $\mathbf{x}$ siempre da una cota inferior
del óptimo restringido; con los multiplicadores KKT, esa cota inferior es
exacta. La :numref:`sec_mdl-lagrangian-duality` construye toda la teoría de la
dualidad a partir de esta observación. Así pues, en los problemas convexos las
condiciones KKT son siempre suficientes y, bajo la condición de Slater, también
son necesarias, de modo que caracterizan por completo los mínimos globales.

<!--en:1763ee2b-->
## Proyecciones y descenso de gradiente proyectado

<!--en:bf130831-->
Las condiciones KKT indican cómo *reconocer* un óptimo y, con restricciones
sencillas, permiten obtenerlo a mano. Para *calcular* soluciones de forma más
general, combinamos el descenso de gradiente con la operación del punto factible
más cercano: damos un paso de gradiente estándar y, siempre que salga de la
región factible, lo proyectamos de vuelta a su interior.

<!--en:84098937-->
### Proyección sobre un conjunto convexo

<!--en:8c34800f-->
Para un conjunto convexo cerrado no vacío $C \subseteq \mathbb{R}^n$, la
**proyección** de un punto $\mathbf{y}$ sobre $C$ es el único punto de $C$
más cercano a $\mathbf{y}$,

<!--en:a4eeda9a-->
¿Por qué existe siempre un único minimizador? Porque podemos intersecar $C$ con
una bola cerrada grande centrada en $\mathbf{y}$ sin excluir el óptimo; esa
intersección es cerrada y acotada (por tanto, compacta), de modo que el objetivo
continuo alcanza allí su mínimo. La convexidad estricta de la distancia al
cuadrado descarta luego cualquier empate, lo que convierte a $\Pi_C$ en una
aplicación bien definida.

<!--en:78c5d641-->
Ya calculamos dos proyecciones en forma cerrada: sobre un hiperplano (el
problema del punto más cercano) y sobre una bola (la fórmula de recorte). La
proyección sobre un semiespacio $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\}$
se obtiene de inmediato a partir de la fórmula del hiperplano. Si $\mathbf{y}$
ya satisface la desigualdad, lo dejamos tal cual; si la infringe, nos desplazamos
en línea recta a lo largo de $\mathbf{a}$ hasta el hiperplano frontera:

<!--en:a472c276-->
Las proyecciones sobre conjuntos convexos cerrados admiten una caracterización
geométrica notablemente limpia. Sea $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$ el
minimizador de $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ sobre $C$. Para cualquier
otro punto $\mathbf{x} \in C$, la convexidad garantiza que todo el segmento de
recta entre $\hat{\mathbf{x}}$ y $\mathbf{x}$ permanece dentro de $C$. Por
tanto, desplazarse desde $\hat{\mathbf{x}}$ hacia $\mathbf{x}$ no puede reducir
el objetivo a primer orden, de modo que su derivada direccional es no negativa:
$(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$.
Al cambiar el signo se obtiene la **desigualdad del ángulo obtuso** (o
desigualdad variacional):

<!--en:d655ce84-->
Geométricamente, el vector *residuo* $\mathbf{y} - \Pi_C(\mathbf{y})$ forma un
ángulo de al menos $90^\circ$ con el vector que va de $\Pi_C(\mathbf{y})$ a
todo punto $\mathbf{x} \in C$ (:numref:`fig_mdl-opt-projection-inequality`,
panel (a)). Dicho de otro modo, el hiperplano que pasa por $\Pi_C(\mathbf{y})$
con normal $\mathbf{y} - \Pi_C(\mathbf{y})$ es un *hiperplano de soporte* de
$C$ y deja todo el conjunto $C$ en su lado opuesto.

<!--en:d2333d33-->
![(a) El residuo $\mathbf{y}-\Pi_C(\mathbf{y})$ forma un ángulo de al menos $90^\circ$ con toda dirección hacia el interior de $C$, de modo que $C$ queda por completo en el lado opuesto de la recta de soporte que pasa por $\Pi_C(\mathbf{y})$. (b) La proyección sobre un conjunto convexo cerrado nunca aumenta las distancias: $\|\mathbf{u}-\mathbf{v}\|\le\|\mathbf{x}-\mathbf{x}'\|$.](../img/mdl-opt-projection-inequality.svg)

<!--en:b44cc86a-->
Comprobemos esta desigualdad en nuestro ejemplo recurrente. Al
proyectar $\mathbf{y} = (3, 4)$ sobre el disco unitario, el residuo es
$(2.4, 3.2) = 4\,(0.6, 0.8)$: una vez más, el multiplicador por la normal
exterior. Para todo $\mathbf{x}$ con $\|\mathbf{x}\| \le 1$,

<!--en:9d0550fe-->
donde la primera desigualdad utiliza Cauchy-Schwarz,
$\mathbf{u}^\top\mathbf{v} \le \|\mathbf{u}\|\,\|\mathbf{v}\|$. Aquí la recta
de soporte es $3x_1 + 4x_2 = 5$, el mismo hiperplano del ejemplo del punto más
cercano.

<!--en:e201122f-->
Igual de importante es que la desigualdad del ángulo obtuso también es
*suficiente*. Supongamos que un punto $\hat{\mathbf{x}} \in C$ satisface la
:eqref:`eq_mdl-opt-proj-variational` y escribamos
$\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$, cuyo gradiente
en $\hat{\mathbf{x}}$ es $\hat{\mathbf{x}} - \mathbf{y}$. Como una función
convexa diferenciable se mantiene siempre por encima de sus planos tangentes
(:numref:`sec_mdl-convexity`), tenemos
$\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$.
Por hipótesis, el último término es no negativo para todo $\mathbf{x} \in C$,
por lo que $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$ en todo $C$, lo
que demuestra que $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$. Así, la
:eqref:`eq_mdl-opt-proj-variational` *caracteriza por completo* la proyección.
Todas las propiedades que necesitamos para los algoritmos proyectados se deducen
directamente de ella; en primer lugar, el hecho de que las proyecciones nunca
estiran las distancias.

<!--en:642a6c04-->
**Proposición (las proyecciones son no expansivas).** *Para un conjunto convexo
cerrado no vacío $C$ y cualesquiera $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$,*

<!--en:2d947fd4-->
**Demostración.** Tomemos $\mathbf{u} = \Pi_C(\mathbf{x})$ y
$\mathbf{v} = \Pi_C(\mathbf{y})$. Al aplicar la
:eqref:`eq_mdl-opt-proj-variational` dos veces (primero en $\mathbf{x}$ con
$\mathbf{v} \in C$ y luego en $\mathbf{y}$ con $\mathbf{u} \in C$) se obtiene

<!--en:f0a903c8-->
Al sumar estas dos desigualdades resulta
$(\mathbf{x} - \mathbf{y} - (\mathbf{u} - \mathbf{v}))^\top(\mathbf{v} - \mathbf{u}) \le 0$,
lo que se reordena como

<!--en:13a2457c-->
por Cauchy-Schwarz. Al dividir por $\|\mathbf{u} - \mathbf{v}\|$ concluye la
demostración (y cuando $\|\mathbf{u} - \mathbf{v}\| = 0$, la afirmación es
trivial). $\blacksquare$

<!--en:002a81d0-->
El panel (b) de la :numref:`fig_mdl-opt-projection-inequality` ilustra esta
propiedad: dos puntos fuera del disco están siempre al menos tan separados como
sus proyecciones. Aquí la convexidad de $C$ es esencial. Tomemos el conjunto no
convexo de dos puntos $C = \{-1, 1\}$: entonces $y = 0.01$ se proyecta en $1$
mientras que $y = -0.01$ se proyecta en $-1$, lo que convierte una separación de
entrada de $0.02$ en una separación de salida de $2$; además, en $y = 0$ la
proyección ni siquiera es única. La proyección sobre un conjunto no convexo
puede ser discontinua y multivaluada.

<!--en:a93e0f23-->
### Descenso de gradiente proyectado

<!--en:6b02b539-->
El **descenso de gradiente proyectado** (en inglés, projected gradient descent,
PGD) convierte la proyección en un método iterativo al proyectar después de cada
paso de gradiente:

<!--en:5fab0a77-->
Cada iterado permanece factible por construcción. Mejor aún, los puntos fijos de
PGD son precisamente los puntos estacionarios con restricciones. Para cualquier
función diferenciable $f$, conjunto convexo cerrado $C$ y tamaño de paso
$\eta > 0$, la ecuación de punto fijo
$\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$
se cumple si y solo si $\mathbf{x}^\star \in C$ satisface la desigualdad del
ángulo obtuso (:eqref:`eq_mdl-opt-proj-variational`) con
$\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$. Al cancelar
$\mathbf{x}^\star$ y dividir por $\eta > 0$, esa desigualdad se transforma en

<!--en:e01cc0fe-->
En términos sencillos, ninguna dirección factible es una dirección de descenso.
Esta es la condición de primer orden general con restricciones, que se reduce a
$\nabla f(\mathbf{x}^\star) = \mathbf{0}$ cuando $C = \mathbb{R}^n$. Cuando $f$
es convexa, la desigualdad del plano tangente hace que esta condición sea de
inmediato suficiente para un mínimo global; cuando $f$ es no convexa, certifica
la estacionariedad. Y cuando $C = \{\mathbf{x} : g_i(\mathbf{x}) \le 0\}$ para
funciones $g_i$ convexas y diferenciables que satisfacen la condición de Slater,
equivale a las condiciones KKT.

<!--en:8764d31a-->
¿Ralentiza el paso adicional de proyección al descenso de gradiente?
Sorprendentemente, no, y la no expansividad ofrece una demostración de tres
líneas.

<!--en:7a541b5f-->
**Proposición (PGD contrae al menos tan rápido como GD).** *Sea $C$ un conjunto
no vacío, cerrado y convexo, sea $f$ dos veces continuamente diferenciable con
$\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ para algún
$0 < \mu \le L$, sea $\mathbf{x}^\star$ el minimizador de $f$ sobre $C$ y sea
$\eta > 0$. Entonces los iterados de la :eqref:`eq_mdl-opt-pgd` satisfacen*

<!--en:203438c2-->
**Demostración.** (i) Como $\mathbf{x}^\star$ es un punto fijo de PGD, podemos
escribir $\mathbf{x}^\star = \Pi_C(\mathbf{b})$ con
$\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$.
(ii) Esa elección de $\mathbf{b}$ es el paso clave: al aplicar la no expansividad
a $\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$ y $\mathbf{b}$ eliminamos la
proyección por completo,

<!--en:ad13a624-->
(iii) Por el teorema fundamental del cálculo a lo largo del segmento que une
$\mathbf{x}^\star$ con $\mathbf{x}_k$, tenemos
$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}_k - \mathbf{x}^\star)$,
donde
$\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$.
Esta hessiana promediada es simétrica y tiene todos sus valores propios en
$[\mu, L]$, de modo que todo valor propio de $\mathbf{I} - \eta\bar{\mathbf{H}}$
tiene la forma $1 - \eta h$ con $h \in [\mu, L]$ y magnitud como máximo $\rho$.
Por tanto, el miembro derecho es como máximo
$\rho\,\|\mathbf{x}_k - \mathbf{x}^\star\|$. $\blacksquare$

<!--en:79b0690d-->
Una vez que el paso (ii) elimina la proyección, solo queda la contracción del
descenso de gradiente sin restricciones. Para una cuadrática
$f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$, tenemos
$\bar{\mathbf{H}} = \mathbf{A}$, y el paso (iii) recupera el factor exacto por
modo $|1 - \eta\lambda_i(\mathbf{A})|$ de la
:numref:`sec_mdl-gradient-based-optimization`, que es estrictamente menor que
$1$ siempre que $0 < \eta < 2/L$. Para una función $f$ convexa y $L$-suave que
no es fuertemente convexa, PGD con $\eta = 1/L$ conserva igualmente la tasa
$O(1/k)$ del valor del objetivo propia del descenso de gradiente
:cite:`Nesterov.2018`.

<!--en:732dfb84-->
Comprobemos cuán ajustado resulta el factor de contracción $\rho$ en la
práctica. Consideremos la cuadrática mal condicionada
$f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ con número de condición
$\kappa = 10^3$, minimizada sobre el semiespacio $x_1 + x_2 \ge 1$ (escrito como
$g(\mathbf{x}) = 1 - x_1 - x_2 \le 0$). Podemos resolver las condiciones KKT a
mano: el minimizador sin restricciones $\mathbf{0}$ no es factible, por lo que
la restricción debe estar activa. La estacionariedad,
$(x_1, 1000\,x_2) - \lambda(1, 1) = \mathbf{0}$, da $x_1 = \lambda$ y
$x_2 = \lambda/1000$; al sustituir en $x_1 + x_2 = 1$ obtenemos
$\lambda^\star = 1000/1001 \approx 0.999$,
$\mathbf{x}^\star = (1000/1001,\; 1/1001) \approx (0.999, 0.001)$ y
$p^\star = 500/1001 \approx 0.4995$.

<!--en:91a77350-->
Ejecutemos ahora PGD con tamaño de paso $\eta = 0.0015$, holgadamente por debajo
del límite de estabilidad $2/L = 0.002$. La proposición garantiza un factor por
paso de $\rho = \max(1 - \eta,\ |1 - 1000\,\eta|) = 0.9985$. Si partimos de
$(3, 4)$ a una distancia $4.47$ de $\mathbf{x}^\star$, esa cota predice hasta
$\log(4.47 \times 10^6)/\log(1/\rho) \approx 10{,}200$ pasos para alcanzar una
distancia de $10^{-6}$. El siguiente código ejecuta PGD e inspecciona la peor
razón en un solo paso, el recuento real de pasos, el momento en que cada paso
empieza a chocar con la frontera, la razón de contracción a lo largo de la
frontera y el gradiente final.

<!--en:c50285cf-->
La mayor razón en un solo paso, $0.9977$, se acerca a $\rho = 0.9985$, por lo
que la cota del peor caso por paso es casi exacta. Sin embargo, el recuento
total de pasos depara una grata sorpresa: $738$ pasos en lugar de $10{,}200$.
Los diagnósticos impresos muestran el porqué: la trayectoria se desarrolla en
dos fases bien diferenciadas. Durante la primera fase, la restricción permanece
inactiva tras el paso inicial: la coordenada rígida $x_2$ colapsa en unas pocas
decenas de iteraciones, mientras que la coordenada plana $x_1$ avanza lentamente
hacia el interior por un factor $1 - \eta$ en cada paso, igual que en el
descenso de gradiente sin restricciones. Alcanzar la recta frontera desde
$x_1 = 3$ requiere aproximadamente $\log 3 / \eta \approx 730$ pasos. A partir
del paso $733$, cada actualización alcanza la frontera y se proyecta sobre la
recta $x_1 + x_2 = 1$. A lo largo de esa recta, la cuadrática tiene curvatura
$(1 + 1000)/2 = 500.5$, de modo que la distancia a $\mathbf{x}^\star$ se reduce
en un factor de $1 - 500.5\,\eta = 0.249$ por paso (la tasa exacta del descenso
de gradiente unidimensional sobre la recta), y bastan unos pocos pasos
adicionales para completar la ejecución. Aunque $\rho$ debe cubrir la peor
curvatura en cualquier dirección del plano, una vez que la restricción se vuelve
activa solo importa la curvatura *a lo largo de la frontera*. Por último,
observemos el gradiente al terminar:
$(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$. Lejos de
anularse, nos devuelve el multiplicador $\lambda^\star = 1000/1001$ que
dedujimos a mano.

<!--en:1be411be-->
PGD es una herramienta habitual siempre que $\Pi_C$ sea económica de calcular.
Las restricciones de no negatividad proyectan sobre el ortante no negativo al
poner a cero los elementos negativos, y las restricciones de norma máxima en
las filas de una matriz de pesos reescalan cada fila sobre una bola después de
cada actualización. Quizá la aplicación más célebre en el aprendizaje profundo
sea la generación de ejemplos adversarios mediante ascenso de gradiente
proyectado sobre una perturbación de entrada $\boldsymbol{\delta}$ con
$\|\boldsymbol{\delta}\|_\infty \le \epsilon$, donde la proyección recorta
cada elemento al intervalo $[-\epsilon, \epsilon]$
:cite:`Madry.Makelov.Schmidt.ea.2018`. Conviene tener en cuenta que el recorte
de gradientes también emplea una proyección sobre una bola, pero proyecta el
*vector gradiente* en lugar de los parámetros, por lo que no corresponde a PGD
para ninguna restricción sobre los pesos (el ejercicio
:exref:`ex_mdl-constrained-projected-fixed-points` destaca esta diferencia). Lo
que sí logra el recorte es mantener un paso seguro allí donde la curvatura crece
con el gradiente (:numref:`subsec_mdl-relaxed-smoothness`).

<!--en:09ad72b6-->
### Proyección sobre el símplex

<!--en:80593b7c-->
Los pesos de atención y las probabilidades de clase viven en el **símplex de
probabilidad** $\Delta = \{\mathbf{x} : \mathbf{x} \ge 0,\; \sum_i x_i = 1\}$.
Dado un vector de puntuaciones reales $\mathbf{y}$, ¿cómo encontramos el punto
más cercano en $\Delta$? El problema

<!--en:e2a099d1-->
es un pequeño **programa cuadrático** (en inglés, quadratic program, QP), es
decir, un objetivo cuadrático convexo sujeto a restricciones afines, y las
condiciones KKT lo reducen a hallar un único escalar. Introduzcamos un
multiplicador $\tau$ para la restricción de suma y multiplicadores
$\lambda_i \ge 0$ para las restricciones de no negatividad $-x_i \le 0$. La
estacionariedad da $x_i - y_i + \tau - \lambda_i = 0$, y la holgura
complementaria divide las coordenadas en dos grupos. Allí donde $x_i > 0$, debe
cumplirse $\lambda_i = 0$ y, por tanto, $x_i = y_i - \tau$. Allí donde
$x_i = 0$, la estacionariedad da $\lambda_i = \tau - y_i$, y la factibilidad
dual $\lambda_i \ge 0$ impone $y_i \le \tau$. Al reunir ambos casos se obtiene

<!--en:a7567159-->
En otras palabras, proyectar sobre el símplex desplaza todas las puntuaciones
hacia abajo en un mismo umbral $\tau$ y recorta a cero los resultados negativos.
Sorprendentemente, esta fórmula de umbral satisface de forma automática la
estacionariedad, la holgura complementaria, la factibilidad dual y la no
negatividad para *cualquier* $\tau$; solo la restricción de suma unitaria
$\sum_i x_i = 1$ fija el valor de $\tau$. Como el miembro izquierdo
$\varphi(\tau) = \sum_i \max(y_i - \tau, 0)$ es continuo, lineal a trozos y
estrictamente decreciente donde es positivo, existe un único $\tau$ que resuelve
$\varphi(\tau) = 1$.

<!--en:511c9c0a-->
Un cálculo rápido a mano muestra cómo hallar $\tau$. Tomemos el vector ya
ordenado $\mathbf{y} = (0.9, 0.5, -0.2)$ y supongamos que las $k$ puntuaciones
mayores sobreviven por encima de cero. Entonces la condición de suma
$\sum_{j \le k}(y_j - \tau) = 1$ determina el umbral candidato
$\tau_k = (\sum_{j \le k} y_j - 1)/k$, que solo es coherente si la $k$-ésima
puntuación permanece estrictamente por encima de $\tau_k$:

<!--en:4174c0d5-->
* $k = 1$: $\tau_1 = -0.1$ y $y_1 = 0.9 > \tau_1$;

<!--en:458a2c11-->
* $k = 2$: $\tau_2 = 0.2$ y $y_2 = 0.5 > \tau_2$;

<!--en:ab7ce4bb-->
* $k = 3$: $\tau_3 \approx 0.067$, pero $y_3 = -0.2 < \tau_3$.

<!--en:caabe2a3-->
La mayor elección válida es $k = 2$, lo que da $\tau = 0.2$ y
$\mathbf{x}^\star = (0.7, 0.3, 0)$ (:numref:`fig_mdl-opt-simplex-threshold`). A
modo de comparación, la función softmax aplicada a las mismas puntuaciones
produce $(0.50, 0.33, 0.17)$ y mantiene estrictamente positivo cada elemento.

<!--en:88237bd5-->
![Proyección de $\mathbf{y}=(0.9,0.5,-0.2)$ sobre el símplex de probabilidad en (a): cada puntuación se desplaza hacia abajo en el umbral $\tau=0.2$ y se recorta a cero, con $\tau$ fijado de forma única por $\sum_i x_i=1$. La función softmax sobre las mismas puntuaciones en (b) mantiene todas las coordenadas estrictamente positivas.](../img/mdl-opt-simplex-threshold.svg)

<!--en:4054936f-->
Dos observaciones sencillas convierten este cálculo manual en un algoritmo
general. En primer lugar, el *soporte* $\{i : x_i^\star > 0\}$ está formado
siempre por las puntuaciones mayores: si $y_i > y_j$ y $x_j^\star > 0$, entonces
$x_i^\star \ge y_i - \tau > y_j - \tau = x_j^\star > 0$. (Las restricciones de
signo *activas* corresponden a las demás coordenadas nulas). En segundo lugar,
una vez ordenadas las puntuaciones como $u_1 \ge \cdots \ge u_n$, la prueba
$u_k > \tau_k$ se cumple para todo $k$ hasta el tamaño real del soporte y falla
a partir de ahí. En efecto, al reordenar $u_k > \tau_k$ se obtiene
$\sum_{j < k}(u_j - u_k) < 1$, que equivale a $\varphi(u_k) < 1 = \varphi(\tau)$;
como $\varphi$ es estrictamente decreciente, esto equivale a $u_k > \tau$. Por
tanto, ordenamos $\mathbf{y}$, elegimos el mayor $k$ con $u_k > \tau_k$ y
fijamos $\tau = \tau_k$, con un costo temporal de $O(n \log n)$
:cite:`Held.Wolfe.Crowder.1974,Duchi.Shalev-Shwartz.Singer.ea.2008`.

<!--en:460011a7-->
Cuando se aplica a puntuaciones de atención, esta proyección sobre el símplex se
conoce como *sparsemax* :cite:`Martins.Astudillo.2016`, porque asigna peso
exactamente nulo a las posiciones con puntuación baja. Softmax y sparsemax solo
difieren en un término de regularización: al desarrollar la distancia al
cuadrado se ve que sparsemax maximiza
$\mathbf{y}^\top\mathbf{x} - \tfrac12\|\mathbf{x}\|^2$ sobre $\Delta$, mientras
que softmax maximiza $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$, es decir,
sustituye la penalización cuadrática por la entropía de Shannon
(:numref:`sec_mdl-lagrangian-duality`).

<!--en:8734eafe-->
Siempre que implementamos una proyección, conviene verificar su salida. Los
residuos KKT constituyen la primera comprobación natural, aunque debemos tener
cuidado con cuáles discriminan realmente. La celda siguiente prueba seis
puntuaciones aleatorias tanto con el $\tau$ calculado como con un valor
perturbado $\tau + 0.3$, y luego comprueba el certificado de optimalidad de la
desigualdad del ángulo obtuso (:eqref:`eq_mdl-opt-proj-variational`). Como el
miembro izquierdo de la :eqref:`eq_mdl-opt-proj-variational` es afín en
$\mathbf{x}$, su máximo sobre $\Delta$ se alcanza en un vértice, de modo que
basta probar los $n$ vectores de la base canónica $\mathbf{e}_i$ para certificar
todo el símplex.

<!--en:b2effafc-->
Por lo general, entre tres y cinco de las seis coordenadas quedan en cero
exacto; se trata de las restricciones activas de no negatividad, cada una con el
multiplicador positivo $\tau - y_i$. Observemos la trampa de diagnóstico: la
estacionariedad, la holgura complementaria y la factibilidad dual se cumplen
salvo error de redondeo *tanto* para el $\tau$ correcto como para el incorrecto.
Solo la restricción de suma detecta el fallo, por lo que comprobar únicamente
esos tres residuos no basta para confirmar la solución. El certificado de los
vértices sí lo hace: verificar que
$\max_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$
salvo error de redondeo demuestra que ningún punto del símplex está más cerca de
$\mathbf{y}$.

<!--en:1529c3d8-->
## Operadores proximales y descenso por coordenadas

<!--en:3f65a794-->
### Umbralización suave y operador proximal

<!--en:c18103f7-->
Una frontera rígida no es la única forma de mantener los pesos bajo control. El
**lasso** :cite:`Tibshirani.1996` sustituye esa pared rígida por una
penalización $\ell_1$ con un punto anguloso sumada a una pérdida de mínimos
cuadrados,

<!--en:3f97adc0-->
cuyo minimizador suele fijar muchas coordenadas exactamente en cero. Escribimos
el peso de la penalización como $\lambda$ a propósito, porque actúa como el
multiplicador de Lagrange de una restricción de norma $\|\mathbf{w}\|_1 \le c$:
todo minimizador de $F$ también minimiza la pérdida de mínimos cuadrados bajo el
presupuesto $\ell_1$ de valor $c$ que consume y, recíprocamente, todo
presupuesto $c > 0$ corresponde a alguna penalización $\lambda$. La
:numref:`subsec_mdl-weight-decay-duality` demuestra ambas direcciones, tanto
para el lasso como para el decaimiento de pesos $\ell_2$.

<!--en:97537f1d-->
Para ver qué ocurre numéricamente, fijemos un vector disperso $\mathbf{w}$ en
$\mathbb{R}^8$ con cinco coordenadas nulas, generemos $n = 100$ observaciones
lineales con ruido y tomemos $\lambda = 3$. Elegimos el tamaño de paso
$\eta = 1/L$, donde $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ es el mayor
valor propio de $\mathbf{A}^\top\mathbf{A}$ y la constante de suavidad del
término de mínimos cuadrados.

<!--en:06eb0212-->
Aquí $L$ suele situarse entre $130$ y $190$, mientras que las normas cuadradas
de las columnas $\|\mathbf{a}_j\|^2$ de $\mathbf{A}$ se sitúan en torno a $100$.

<!--en:d8237e1b-->
El algoritmo más directo que podemos probar es el descenso por subgradiente.
Recordemos de la :numref:`sec_mdl-convexity` que los subgradientes de $|w|$ son
$\mathrm{sign}(w)$ para $w \neq 0$ y todo el intervalo $[-1, 1]$ en el punto
anguloso $w = 0$. Al elegir $\mathrm{sign}(\mathbf{w})$ en cada paso obtenemos
la actualización
$\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w})\right)$.
¿Recupera los cinco ceros?

<!--en:bd403d4e-->
Fracasa por completo a la hora de producir ceros exactos. Ninguna coordenada cae
en cero, y las cinco coordenadas *nulas* (las que se fijaron en cero) cambian de
signo en casi todas las iteraciones, rebotando de un lado a otro con una
amplitud aproximada de $\eta\lambda$. El culpable es el punto anguloso en cero.
En la solución verdadera del lasso, el gradiente suave de una coordenada nula
tiene magnitud estrictamente menor que $\lambda$. Cerca de cero, por tanto, el
término de penalización $-\eta\lambda\,\mathrm{sign}(w_j)$ domina el paso y
empuja la coordenada al otro lado del cero una distancia cercana a $\eta\lambda$
cada vez. Como el descenso por subgradiente elige una sola pendiente del
intervalo $[-\lambda, \lambda]$ en cada paso, un tamaño de paso fijo nunca puede
asentarse en la pendiente exacta que cancela el gradiente suave.

<!--en:2a6d8839-->
La solución es sencilla: en lugar de linealizar la penalización con punto
anguloso, la tratamos de forma *exacta*. Empecemos en una dimensión por
minimizar $\lambda|x| + \tfrac12(x - z)^2$ respecto a $x \in \mathbb{R}$. Como
la función objetivo es convexa, $x$ es óptimo si y solo si $0$ pertenece a su
conjunto de subgradientes:

<!--en:2b775dc5-->
* Si $x \neq 0$, la función objetivo es diferenciable en $x$, de modo que
  $\lambda\,\mathrm{sign}(x) + x - z = 0$. Cuando $x > 0$, esto da
  $x = z - \lambda$, lo que exige $z > \lambda$; cuando $x < 0$, da
  $x = z + \lambda$, lo que exige $z < -\lambda$.

<!--en:1e8a04c0-->
* Si $x = 0$, los subgradientes forman el intervalo $[-\lambda, \lambda] - z$,
  que contiene al $0$ si y solo si $|z| \le \lambda$.

<!--en:88aca6e5-->
Estos dos casos particionan la recta real y se combinan en la **umbralización
suave**,

<!--en:4cb4e898-->
Toda entrada de magnitud como máximo $\lambda$ pasa exactamente a cero, mientras
que las entradas mayores se contraen hacia cero en $\lambda$. Por ejemplo, con
$\lambda = 0.7$, $z = 0.5$ se lleva a $0$, $z = 2$ a $1.3$ y $z = -2$ a $-1.3$
(:numref:`fig_mdl-opt-soft-threshold`). Esa zona muerta $[-\lambda, \lambda]$
explica precisamente cómo la regularización $\ell_1$ genera dispersidad exacta,
mientras que la regularización $\ell_2$ solo contrae los pesos hacia cero sin
llegar nunca a anularlos.

<!--en:124f61ce-->
![Umbralización suave $\mathrm{prox}_{\lambda|\cdot|}(z)$ para $\lambda = 0.7$ (línea continua). Las entradas en la zona muerta $[-\lambda, \lambda]$ se llevan a $0$, como ocurre con $z = 0.5$, y todas las demás se desplazan hacia $0$ en $\lambda$, como ocurre con $z = 2$. La línea discontinua es la identidad. La línea punteada es la aplicación correspondiente a la penalización cuadrática $\tfrac12 x^2$, que reduce a la mitad cada entrada y no envía ninguna a cero salvo $z = 0$.](../img/mdl-opt-soft-threshold.svg)

<!--en:ba42acd8-->
La umbralización suave es un caso particular de una operación mucho más general.
El **operador proximal** de una función $\psi$ establece un compromiso entre
reducir $\psi(\mathbf{x})$ y permanecer cerca de un punto de referencia
$\mathbf{z}$:

<!--en:6ceb6e5b-->
Esta aplicación está bien definida para toda función *convexa propia y cerrada*
$\psi$; es decir, convexa, con valores en $\mathbb{R} \cup \{+\infty\}$, finita
al menos en algún punto y con epígrafo cerrado. En esas condiciones, la función
objetivo de la :eqref:`eq_mdl-opt-prox` es $1$-fuertemente convexa y, por tanto,
tiene un único minimizador :cite:`Parikh.Boyd.2014`.

<!--en:93a4d220-->
Tres casos especiales muestran cómo el operador proximal unifica ideas que ya
conocemos:

<!--en:88cc9f1d-->
* Cuando $\psi = 0$, el operador proximal es la aplicación identidad.

<!--en:3c483480-->
* Cuando $\psi$ es la función *indicadora* de un conjunto convexo cerrado $C$
  (igual a $0$ en $C$ y a $+\infty$ fuera), todo minimizador debe pertenecer a
  $C$, por lo que el operador proximal se reduce a la proyección euclidiana
  $\mathrm{prox}_\psi = \Pi_C$. Los operadores proximales son proyecciones
  generalizadas de conjuntos a funciones.

<!--en:d11e8a0c-->
* Cuando $\psi = \lambda\|\cdot\|_1$, la función objetivo se separa por completo
  entre coordenadas, de modo que el operador proximal aplica la umbralización
  suave de la :eqref:`eq_mdl-opt-soft-threshold` coordenada a coordenada.

<!--en:a61c63d7-->
El ejercicio :exref:`ex_mdl-constrained-group-lasso-prox` deduce el operador
proximal de la norma euclidiana, que anula todo un bloque de pesos de una vez, y
el ejercicio :exref:`ex_mdl-convexity-moreau-decomposition` demuestra que el
operador proximal de una norma y la proyección sobre su bola dual suman la
identidad.

<!--en:62e1f35c-->
### Descenso de gradiente proximal

<!--en:bdb3a728-->
La función objetivo del lasso tiene la forma compuesta $F = s + \psi$, que
combina una pérdida suave $s$ con una penalización no suave $\psi$ cuyo operador
proximal es económico de evaluar. Supongamos que $s$ es convexa con gradiente
$L$-lipschitziano, que $\psi$ es convexa propia y cerrada, y que
$0 < \eta \le 1/L$. Por el lema de descenso
(:numref:`sec_mdl-gradient-based-optimization`, con $1/\eta \ge L$), $s$ queda
acotada superiormente por el modelo cuadrático
$s(\mathbf{x}_k) + \nabla s(\mathbf{x}_k)^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2\eta}\|\mathbf{x} - \mathbf{x}_k\|^2$.
En lugar de linealizar también $\psi$, minimizamos esta cota superior cuadrática
de $s$ junto con la función $\psi$ *exacta*. Al completar el cuadrado se obtiene
que el minimizador es

<!--en:35f13d69-->
que consiste en un paso de gradiente ordinario sobre la parte suave seguido de
un paso proximal sobre la parte con punto anguloso. Al iterar esta actualización,

<!--en:e22965fb-->
obtenemos el **descenso de gradiente proximal**, conocido como **ISTA** (en
inglés, iterative shrinkage-thresholding algorithm) cuando
$\psi = \lambda\|\cdot\|_1$. Este método engloba tanto el descenso de gradiente
proyectado (si se toma $\psi$ como la indicadora de $C$) como el descenso de
gradiente ordinario (si se toma $\psi = 0$).

<!--en:ede157e7-->
Aunque $F$ no es diferenciable, el descenso de gradiente proximal con
$\eta = 1/L$ alcanza la misma tasa $O(1/k)$ que el descenso de gradiente suave:
$F(\mathbf{x}_k) - F^\star \le L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$
(:citet:`Beck.Teboulle.2009`, teorema 3.1). Además, si $s$ es dos veces
continuamente diferenciable y $\mu$-fuertemente convexa
($\mu\mathbf{I} \preceq \nabla^2 s$), la demostración de contracción de PGD se
traslada sin cambios, porque solo necesita que $\mathbf{x}^\star$ sea un punto
fijo y que $\mathrm{prox}_{\eta\psi}$ sea no expansivo, igual que $\Pi_C$ (el
ejercicio :exref:`ex_mdl-convexity-accelerated-proximal-gradient` lo demuestra).

<!--en:d427314f-->
Para el lasso, el paso proximal es la umbralización suave con umbral
$\eta\lambda$, que lleva directamente a cero toda coordenada situada a menos de
$\eta\lambda$ de cero. Ese umbral coincide exactamente con la amplitud de
oscilación del descenso por subgradiente, de modo que ISTA debería mantener
limpiamente en cero las coordenadas nulas. Comprobémoslo.

<!--en:fce9cfda-->
Tras las mismas cincuenta iteraciones (con el mismo costo por paso que el
descenso por subgradiente), ISTA recupera el soporte exacto: fija en cero las
cinco coordenadas nulas y deja distintas de cero las tres coordenadas activas.
Esos tres elementos se sitúan a menos de aproximadamente $0.05$ de los valores fijados; no
pueden acercarse mucho más, porque la penalización $\ell_1$ contrae hacia cero
incluso la solución verdadera del lasso en aproximadamente
$\lambda/\|\mathbf{a}_j\|^2 \approx 0.03$.

<!--en:4d9571de-->
### Descenso por coordenadas

<!--en:d78978af-->
Puede omitir esta subsección en una primera lectura: el descenso por coordenadas
es el método de resolución estándar para el lasso, aunque no es la forma en que
se entrenan las redes neuronales.

<!--en:d357e652-->
En el lasso, minimizar respecto a una sola coordenada $w_j$ manteniendo fijas
todas las demás se reduce exactamente al problema unidimensional que acabamos de
resolver. Sea $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$
el residuo calculado sin la coordenada $j$. El $j$-ésimo subproblema,
$\tfrac12\|\mathbf{a}_j w_j - \mathbf{r}_{-j}\|^2 + \lambda|w_j|$, coincide
salvo una constante aditiva con
$\|\mathbf{a}_j\|^2\left(\tfrac12(w_j - c_j/\|\mathbf{a}_j\|^2)^2 + (\lambda/\|\mathbf{a}_j\|^2)|w_j|\right)$,
donde $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$. La umbralización suave con
umbral $\lambda/\|\mathbf{a}_j\|^2$ lo resuelve en forma cerrada:

<!--en:c804bd73-->
Siempre que la correlación $c_j$ de una característica con el residuo actual
tenga magnitud como máximo $\lambda$, su peso se fija de inmediato en cero.
Recorrer cíclicamente las coordenadas con esta actualización es el algoritmo en
que se basa el popular paquete `glmnet` :cite:`Friedman.Hastie.Tibshirani.2010`.
Al actualizar el residuo de forma incremental tras cada cambio de coordenada, un
barrido completo por las $d$ coordenadas cuesta lo mismo que una sola evaluación
del gradiente.

<!--en:e2cf5614-->
El mismo principio se aplica a cualquier función objetivo diferenciable $f$ con
constantes de suavidad por coordenada $L_j$,

<!--en:a3a5856d-->
donde al minimizar la cota superior cuadrática respecto a $t$ se obtiene la
actualización de **descenso por coordenadas**

<!--en:fef6bcd5-->
Como $L_j$ mide la curvatura a lo largo de un solo eje, puede ser mucho menor
que la constante de suavidad global $L$, lo que permite dar pasos más grandes:
en nuestro problema de lasso, $L_j = \|\mathbf{a}_j\|^2 \approx 100$, frente a
$L \in [130, 190]$. Para una cuadrática definida positiva
$f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$,
la cota superior es exacta con $L_j = A_{jj}$, y la actualización

<!--en:af85d9c1-->
minimiza $f$ exactamente a lo largo de la coordenada $j$. Al recorrer
cíclicamente todas las coordenadas se recupera la clásica iteración de
Gauss-Seidel para $\mathbf{A}\mathbf x = \mathbf b$.

<!--en:3ac6ec87-->
¿Cuánto más rápido es un barrido por coordenadas que un paso de ISTA del mismo
costo? Contemos cuántas pasadas sobre los datos necesita cada método para
reducir la brecha del objetivo $F(\mathbf{w}) - F^\star$ por debajo de $10^{-8}$
en nuestro problema de lasso.

<!--en:a811257b-->
En la gráfica logarítmica, ambos métodos trazan líneas rectas (convergencia
lineal), pero el descenso por coordenadas cae con mucha mayor pendiente y suele
alcanzar una brecha de $10^{-8}$ al cabo de cuatro a seis barridos, frente a entre doce
y veinticinco pasos de ISTA. Nada de lo que demostramos en esta sección predice
esa aceleración exacta. Las tasas más ajustadas para el descenso por coordenadas
se demuestran cuando las coordenadas se eligen al azar :cite:`Nesterov.2012`; los
barridos cíclicos como el nuestro también convergen a una tasa garantizada, pero
con constantes más débiles :cite:`Beck.Tetruashvili.2013`.

<!--en:4bd45453-->
El descenso por coordenadas tiene una limitación importante. Si un punto
anguloso no suave no se separa entre coordenadas, el descenso por coordenadas
puede atascarse lejos del óptimo: para $f(x, y) = \max(|x|, |y|)$ en $(1, 1)$,
moverse solo a lo largo de $x$ o solo a lo largo de $y$ no puede disminuir $f$,
aunque el mínimo global $0$ se encuentre en el origen. El descenso por
coordenadas funciona en el lasso precisamente porque su penalización no suave
$\lambda\sum_j |w_j|$ es separable por coordenadas :cite:`Tseng.2001`. Para
modelos lineales dispersos y minimización alterna por bloques sigue siendo el
método preferido. Para entrenar redes neuronales densas, sin embargo, no
desempeña ningún papel, ya que los aceleradores modernos están diseñados para
multiplicaciones de matrices en paralelo más que para actualizaciones escalares
secuenciales.

<!--en:7d63bb3a-->
Observemos un patrón común en todo lo que hicimos en esta sección: cada vez que
queríamos un multiplicador, primero resolvíamos para $\mathbf{x}$. En la
:numref:`sec_mdl-lagrangian-duality` daremos la vuelta a la pregunta para
averiguar cómo resolver los multiplicadores *directamente*, y cómo cualquier
elección de multiplicadores ofrece un certificado que demuestra que ningún punto
factible puede mejorar una cota inferior dada. El ejemplo de recorte, con
$\lambda^\star = 4$ y $p^\star = 8$, será su caso de apertura.

<!--en:30ac03ff-->
## Resumen

<!--en:b098ac35-->
En un óptimo con restricciones, el gradiente no tiene por qué anularse; en
cambio, ninguna dirección factible puede reducir la función objetivo. Para una
única restricción de igualdad con $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$,
esto significa que $\nabla f + \nu\nabla h = \mathbf{0}$ para un multiplicador
de Lagrange $\nu$ que mide con qué fuerza presiona la solución contra la
restricción. Al añadir restricciones de desigualdad se obtienen las cuatro
condiciones KKT, donde la factibilidad dual ($\lambda_i \ge 0$) impone barreras
unidireccionales y la holgura complementaria ($\lambda_i g_i = 0$) anula el
multiplicador de toda restricción inactiva. En los problemas convexos, todo
punto KKT es un mínimo global y, bajo una calificación de restricciones (como
LICQ o la condición de Slater), todo mínimo es un punto KKT.

<!--en:6f2ced4d-->
Para calcular soluciones con restricciones de forma iterativa, el descenso de
gradiente proyectado aplica una proyección euclidiana $\Pi_C$ después de cada
paso de gradiente. Como la proyección sobre un conjunto convexo cerrado es
única, está caracterizada por la desigualdad del ángulo obtuso y es no
expansiva, el descenso de gradiente proyectado conserva la tasa de convergencia
del descenso de gradiente sin restricciones. Las proyecciones sobre una bola,
un semiespacio y el símplex de probabilidad se reducen, en cada caso, a
determinar un único multiplicador escalar. Por último, el operador proximal
generaliza la proyección de conjuntos a funciones no suaves: la umbralización
suave es el operador proximal de $\lambda|\cdot|$, y tanto ISTA como el
descenso por coordenadas la utilizan para resolver el lasso con ceros exactos
que el descenso por subgradiente no puede alcanzar.

<!--en:2294243a-->
## Ejercicios

<!--en:f75c9832-->
1. **Restricciones degeneradas.** La condición de Lagrange
   (:eqref:`eq_mdl-opt-lagrange-condition`) y las condiciones KKT
   (:eqref:`eq_mdl-opt-kkt`) se cumplen en un mínimo solo bajo una
   calificación de restricciones. Cada uno de los siguientes problemas
   incumple una.
    1. Minimice $f(\mathbf{x}) = x_1 + x_2^2$ sobre $\mathbb{R}^3$ sujeto a
       $h_1(\mathbf{x}) = x_3 = 0$ y $h_2(\mathbf{x}) = x_3 - x_1^2 = 0$.
       Demuestre que la región factible es una recta, encuentre el
       minimizador y demuestre que ambos gradientes de las restricciones son
       distintos de cero en todo punto. Demuestre que no existen
       multiplicadores $\nu_1, \nu_2$ que satisfagan
       $\nabla f + \nu_1 \nabla h_1 + \nu_2 \nabla h_2 = \mathbf{0}$ en el
       minimizador. Describa la misma recta mediante otras dos restricciones
       de igualdad para las que sí existan multiplicadores. ¿Es una
       calificación de restricciones una propiedad de la región factible o
       de las funciones que la describen?
    1. Minimice $f(x) = x$ sobre $\mathbb{R}$ sujeto a $x^2 \le 0$. Encuentre
       $p^\star$ y demuestre que ningún $\lambda \ge 0$ satisface la
       condición de estacionariedad KKT en el minimizador. ¿Cuál falla entre
       LICQ y la condición de Slater? Explique por qué en cada caso.
    1. Minimice $f(x) = x$ sobre $\mathbb{R}$ sujeto a la restricción
       $-x \le 0$ escrita dos veces, $g_1(x) = g_2(x) = -x$. Demuestre que
       LICQ falla y que la condición de Slater se cumple. Encuentre todos los
       pares $(\lambda_1^\star, \lambda_2^\star)$ que satisfacen las
       condiciones KKT en el minimizador. Bajo las restricciones relajadas
       $-x \le u_1$ y $-x \le u_2$, calcule el valor óptimo
       $p^\star(u_1, u_2)$ y compruebe que todo par KKT satisface
       $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$
       para todo $\mathbf{u}$. ¿Es $p^\star$ diferenciable en $\mathbf{0}$?
       ¿Qué sustituye a la relación
       $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$?
   :exlabel:`ex_mdl-constrained-degenerate-constraints`

<!--en:ad250440-->
1. **Puntos fijos proyectados.** Para un conjunto convexo cerrado $C$, los
   puntos fijos del descenso de gradiente proyectado (:eqref:`eq_mdl-opt-pgd`)
   son los puntos estacionarios con restricciones, sea cual sea el tamaño de
   paso $\eta > 0$.
    1. Sea $C = \{\mathbf{x} : \mathbf{x} \ge 0\}$. Demuestre que
       $\mathbf{x}^\star$ es un punto fijo si y solo si, para cada coordenada
       $i$, se cumple $\partial f / \partial x_i (\mathbf{x}^\star) = 0$ con
       $x_i^\star \ge 0$, o bien
       $\partial f / \partial x_i (\mathbf{x}^\star) > 0$ con
       $x_i^\star = 0$. Demuestre que estas condiciones son las condiciones
       KKT para las restricciones $-x_i \le 0$ y exprese los multiplicadores
       en función de $\nabla f(\mathbf{x}^\star)$.
    1. El recorte de gradientes aplica la actualización
       $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\Pi_{B_c}(\nabla f(\mathbf{x}_k))$,
       donde $B_c = \{\mathbf{z} : \|\mathbf{z}\| \le c\}$. Encuentre los
       puntos fijos de esta actualización y compárelos con los del descenso
       de gradiente proyectado sobre la bola de parámetros
       $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$. ¿Cuál de las dos
       actualizaciones resuelve un problema con restricciones?
    1. Los pesos binarios restringen un parámetro al conjunto no convexo
       $C = \{-1, 1\}$, y proyectar sobre $C$ redondea al elemento más
       cercano (a $1$ en caso de empate). Sea $f(x) = \tfrac12 (x - a)^2$ con
       $0 < a < 1$. ¿Para qué tamaños de paso es $x = 1$ un punto fijo de la
       :eqref:`eq_mdl-opt-pgd`? ¿Y para cuáles lo es $x = -1$? ¿Qué hacen los
       iterados cuando $\eta$ supera ambos intervalos? ¿Qué punto minimiza
       $f$ sobre $C$? ¿Satisface alguno de los dos puntos
       $f'(x^\star)(x - x^\star) \ge 0$ para todo $x \in C$? ¿Qué paso del
       argumento del punto fijo falla para este conjunto?
    1. Ejecute la celda de PGD en el semiespacio con $\eta = 2.2/1000$ en
       lugar de $0.0015$. La proyección es no expansiva; ¿por qué diverge aun
       así la ejecución? ¿Qué factor de la proposición de contracción supera
       a $1$?
   :exlabel:`ex_mdl-constrained-projected-fixed-points`

<!--en:96f784cf-->
1. [code] **Sparsemax y la bola $\ell_1$.** La función `project_simplex`
   calcula la proyección sobre el símplex (:eqref:`eq_mdl-opt-simplex`), que
   corresponde a sparsemax; su primera salida es el vector proyectado.
    1. Demuestre que sumar la misma constante a todas las puntuaciones deja
       inalterada la proyección. Divida las puntuaciones por una temperatura
       $T > 0$ y sean $u_1 > u_2$ los dos mayores elementos de $\mathbf{y}$.
       Demuestre que la proyección de $\mathbf{y} / T$ es one-hot exactamente
       cuando $T \le u_1 - u_2$, y halle su límite cuando $T \to \infty$.
       Represente el número de elementos distintos de cero de la proyección
       de $\mathbf{y} / T$ frente a $T$ para diez puntuaciones normales
       estándar.
    1. Sea $S$ el soporte de $\mathbf{x}^\star$ y suponga que ningún $y_i$ es
       igual al umbral $\tau$. Deduzca la matriz jacobiana
       $\partial \mathbf{x}^\star / \partial \mathbf{y}$ a partir de la
       :eqref:`eq_mdl-opt-simplex` :cite:`Martins.Astudillo.2016` y
       compruébela frente a diferencias finitas centrales. ¿Cuántas
       operaciones aritméticas necesita la pasada hacia atrás a través de
       sparsemax para una entrada de longitud $n$?
    1. Demuestre que la proyección sobre la bola $\ell_1$
       $\{\mathbf{x} : \|\mathbf{x}\|_1 \le z\}$ conserva los signos de
       $\mathbf{y}$ y, cuando $\|\mathbf{y}\|_1 > z$, es igual a
       $\mathrm{sign}(\mathbf{y}) \odot z\,\Pi_\Delta(|\mathbf{y}| / z)$
       :cite:`Duchi.Shalev-Shwartz.Singer.ea.2008`. Impleméntela con
       `project_simplex`. Certifique el resultado mediante la desigualdad
       variacional
       $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$,
       comprobada en los $2n$ puntos $\pm z\,\mathbf{e}_i$. ¿Por qué bastan
       estos puntos?

<!--en:4f2ce876-->
1. **Condiciones de segundo orden en la esfera.** ● La condición de Lagrange
   es una condición de primer orden y no distingue los mínimos de los puntos
   de silla. Una prueba de segundo orden debe tener en cuenta la curvatura de
   la restricción.
    1. Sean $f$ y $h$ dos veces continuamente diferenciables, y sea
       $\mathbf{x}^\star$ un punto que satisface la
       :eqref:`eq_mdl-opt-lagrange-condition` con multiplicador $\nu^\star$.
       Para toda curva $\mathbf{x}(t)$ sobre $\{h = 0\}$ con
       $\mathbf{x}(0) = \mathbf{x}^\star$ y
       $\dot{\mathbf{x}}(0) = \mathbf{v}$, demuestre que

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|_{t=0} = \mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\, \mathbf{v},$$

       con el lagrangiano (:eqref:`eq_mdl-opt-lagrangian-eq`). Concluya que
       $\mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}\, \mathbf{v} \ge 0$
       para toda dirección tangente $\mathbf{v}$ en un mínimo local. ¿Por qué
       la hessiana de $f$ por sí sola no es la matriz adecuada para esta
       prueba? Recíprocamente, la definición positiva en el espacio tangente
       implica un mínimo local estricto (:citet:`Nocedal.Wright.2006`,
       capítulo 12).
    1. Sea $\mathbf{A}$ simétrica con valores propios distintos
       $a_1 < a_2 < \cdots < a_n$ y vectores propios unitarios
       $\mathbf{q}_1, \ldots, \mathbf{q}_n$, y minimice
       $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$ sujeto a
       $\mathbf{x}^\top \mathbf{x} = 1$. Demuestre que los puntos de Lagrange
       son $\pm \mathbf{q}_i$ con $\nu^\star = -a_i$, y halle los valores
       propios de $\nabla^2_{\mathbf{x}} \mathcal{L}$ en el espacio tangente
       en $\mathbf{q}_i$. ¿Qué puntos de Lagrange son mínimos locales, cuáles
       son máximos locales y cuáles son puntos de silla? ¿Cuántas direcciones
       de descenso independientes tiene $\mathbf{q}_i$?
    1. El descenso de gradiente proyectado sobre la esfera,
       $\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \|\mathbf{x} - \eta \nabla f(\mathbf{x})\|$,
       proyecta sobre un conjunto no convexo. Demuestre que, para esta $f$,
       coincide con la iteración de la potencia para
       $\mathbf{I} - 2\eta \mathbf{A}$. Suponga que $a_1 + a_n > 0$.
       Partiendo de un punto inicial aleatorio, ¿qué hacen los iterados
       $\mathbf{x}_k$ y los valores $f(\mathbf{x}_k)$? ¿Cómo depende la
       respuesta de $\eta > 0$?

<!--en:d77d2b57-->
1. **Umbralización suave por bloques (el lasso de grupo).** La penalización
   $\lambda\|\mathbf{w}\|_2$ sobre un vector completo solo tiene un punto
   anguloso en $\mathbf{w} = \mathbf{0}$. Sus subgradientes son
   $\mathbf{w}/\|\mathbf{w}\|$ para $\mathbf{w} \neq \mathbf{0}$ y todos los
   vectores de la bola unitaria en $\mathbf{0}$ (multiplicados por $\lambda$).
    1. Demuestre que
       $\mathrm{prox}_{\lambda\|\cdot\|_2}(\mathbf{z}) = \max\left(0,\; 1 - \lambda/\|\mathbf{z}\|\right)\mathbf{z}$.
    1. Compare el patrón de ceros con el de la umbralización suave coordenada
       a coordenada (:eqref:`eq_mdl-opt-soft-threshold`). ¿Cuándo devuelve el
       operador proximal por bloques exactamente $\mathbf{0}$? ¿Puede anular
       una sola coordenada de un bloque?
    1. ¿Qué efecto produce sobre una red la penalización
       $\lambda\sum_u\|\mathbf{w}_u\|_2$, sumada sobre los vectores
       $\mathbf{w}_u$ de pesos de salida de las unidades ocultas $u$ de la red?
    1. [code] Compruebe el apartado (a) frente a una minimización por fuerza
       bruta sobre una cuadrícula 2D para $\mathbf{z} = (0.3, 0.4)$ y
       $\mathbf{z} = (3, 4)$ con $\lambda = 1$. Las respuestas son
       $\mathbf{0}$ y $(2.4, 3.2)$; ¿dónde ha aparecido $(2.4, 3.2)$ en esta
       sección?
   :exlabel:`ex_mdl-constrained-group-lasso-prox`

<!--en:48a48c5d-->
1. **Descomposición de Moreau.** ● La *conjugada convexa* de $\psi$ es
   $\psi^*(\mathbf{y}) = \sup_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$.
   Para una función $\psi$ convexa, propia y cerrada, dos hechos la conectan
   con el operador proximal (:eqref:`eq_mdl-opt-prox`):
   $\mathbf{x} = \mathrm{prox}_\psi(\mathbf{z})$ exactamente cuando
   $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$ (el conjunto de
   subgradientes), y $\mathbf{y} \in \partial \psi(\mathbf{x})$ exactamente
   cuando $\mathbf{x} \in \partial \psi^*(\mathbf{y})$
   :cite:`Parikh.Boyd.2014`.
    1. Deduzca la descomposición de Moreau
       $\mathbf{z} = \mathrm{prox}_\psi(\mathbf{z}) + \mathrm{prox}_{\psi^*}(\mathbf{z})$.
    1. La conjugada de $\psi = \lambda\|\cdot\|_1$ es la indicadora de la
       caja $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$. Demuestre
       que la descomposición expresa la umbralización suave
       (:eqref:`eq_mdl-opt-soft-threshold`) como $\mathbf{z}$ menos una copia
       recortada de $\mathbf{z}$.
    1. La conjugada de $\psi = \lambda\|\cdot\|_2$ es la indicadora de la
       bola $\ell_2$ de radio $\lambda$, cuyo operador proximal es la
       proyección sobre la bola, es decir, la aplicación de recorte por norma
       del recorte de gradientes. Utilice la descomposición para recuperar la
       fórmula de umbralización suave por bloques del ejercicio del lasso de
       grupo a partir de la fórmula de recorte. Para $\mathbf{z} = (3, 4)$ y
       $\lambda = 1$, ¿qué dos vectores de esta sección suman $\mathbf{z}$?
   :exlabel:`ex_mdl-convexity-moreau-decomposition`

<!--en:78145982-->
1. [code] **Gradiente proximal acelerado.** ● FISTA
   :cite:`Beck.Teboulle.2009` añade momentum a la actualización de ISTA
   (:eqref:`eq_mdl-opt-ista`) para $F = s + \psi$. Con
   $\mathbf{v}_1 = \mathbf{x}_0$ y $t_1 = 1$, itera para $k \ge 1$

   $$\begin{aligned}\mathbf{x}_k &= \mathrm{prox}_{\eta \psi}\bigl(\mathbf{v}_k - \eta \nabla s(\mathbf{v}_k)\bigr), \\ t_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t_k^2}\Bigr), \\ \mathbf{v}_{k+1} &= \mathbf{x}_k + \frac{t_k - 1}{t_{k+1}}\,(\mathbf{x}_k - \mathbf{x}_{k-1}).\end{aligned}$$

   Con $\eta = 1/L$, su brecha del objetivo satisface
   $F(\mathbf{x}_k) - F^\star \le 2L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(k+1)^2$,
   frente a $O(1/k)$ para ISTA.
    1. Demuestre que el operador proximal es no expansivo,
       $\|\mathrm{prox}_{\eta\psi}(\mathbf{u}) - \mathrm{prox}_{\eta\psi}(\mathbf{v})\| \le \|\mathbf{u} - \mathbf{v}\|$,
       al sumar las dos desigualdades de subgradiente que caracterizan a
       $\mathrm{prox}_{\eta\psi}(\mathbf{u})$ y
       $\mathrm{prox}_{\eta\psi}(\mathbf{v})$, como en la demostración para
       las proyecciones.
    1. Añada FISTA a la celda de ISTA, en el mismo lasso, y represente
       $F(\mathbf{x}_k) - F^\star$ de ambos métodos durante 100 pasos en un
       eje logarítmico, con $F^\star$ obtenido tras $10^4$ pasos de ISTA.
       ¿Qué método va por delante tras 10 pasos? ¿Y tras 30? Explique la
       recta de ISTA mediante la proposición de contracción de PGD y el
       apartado (a).
    1. ¿Es $F(\mathbf{x}_k)$ monótona a lo largo de los iterados de FISTA?
    1. Sustituya $\mathbf{A}$ por una matriz gaussiana de $30 \times 100$,
       fije los mismos tres coeficientes distintos de cero y ejecute ambos
       métodos durante 1000 pasos. ¿En qué intervalo de $k$ va ahora por
       delante FISTA? ¿Por qué termina ISTA igualmente con una fase lineal
       rápida, aunque $\mathbf{A}^\top\mathbf{A}$ sea singular?
   :exlabel:`ex_mdl-convexity-accelerated-proximal-gradient`

<!--en:6b68d4f6-->
[Discusiones](https://d2l.discourse.group/t/36831)

<!--en:27bad0b5-->
Optimización con restricciones<br>**Multiplicadores de Lagrange · condiciones KKT · proyecciones euclidianas y sobre el símplex · operadores proximales e ISTA · descenso por coordenadas**

<!--en:3fc41ac8-->
::: {.slide title="Cuando el óptimo tiene gradiente no nulo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:97a948a1-->
Proyectar $\mathbf{y} = (3, 4)$ sobre el disco unitario $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ minimiza $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$:

<!--en:a15989bd-->
- **Gradiente no nulo en $\mathbf{x}^\star = (0.6, 0.8)$:** $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$.

<!--en:672eed55-->
- **Equilibrio de fuerzas:** Ningún desplazamiento factible reduce $f$ porque la normal exterior a la frontera $\nabla g(\mathbf{x}^\star)$ empuja en sentido contrario con multiplicador $\lambda^\star = 4$.

<!--en:e9075685-->
::: {.slide title="Restricciones de igualdad y tangencia de conjuntos de nivel"}

<!--en:b87e66e5-->
[Multiplicadores de Lagrange]{.kicker}

<!--en:e1612161-->
Minimización de una función objetivo diferenciable $f(\mathbf{x})$ sobre una superficie de igualdad $h(\mathbf{x}) = 0$ (como la circunferencia unitaria $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$):

<!--en:63c21f14-->
- **Los conjuntos de nivel secantes no pueden ser óptimos:** Si un conjunto de nivel de $f$ cruza $\{h = 0\}$, entonces $\nabla f$ tiene una componente no nula tangente a la superficie, lo que proporciona una dirección de descenso factible.

<!--en:76fdca57-->
- **Condición de tangencia:** En todo extremo local $\mathbf{x}^\star$ donde $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$, el conjunto de nivel de $f$ es tangente a $\{h = 0\}$, por lo que sus vectores normales son paralelos:
  $$\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}$$

<!--en:75a136d9-->
::: {.slide title="El lagrangiano y la estacionariedad en la circunferencia"}

<!--en:b87e66e5-2-->
[Multiplicadores de Lagrange]{.kicker}

<!--en:6e363a63-->
Ambos requisitos, normales paralelas y factibilidad $h(\mathbf{x}) = 0$, se agrupan en una sola función de $(\mathbf{x}, \nu)$, el **lagrangiano**:

<!--en:942b48ff-->
- **Resolución del problema de la circunferencia unitaria ($\mathbf{y} = (3, 4)$):**
  1. La estacionariedad $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$ sitúa $\mathbf{x} = \frac{\mathbf{y}}{1 + \nu}$ en la semirrecta que pasa por $\mathbf{y}$.
  2. La factibilidad $\|\mathbf{x}\|_2 = 1$ exige $|1 + \nu| = \|\mathbf{y}\|_2 = 5$, lo que produce dos soluciones:
     - **$\nu^\star = +4$:** $\mathbf{x}^\star = (0.6, 0.8)$ a distancia $4$ de $\mathbf{y}$ ($f = 8$, el **mínimo global**).
     - **$\nu = -6$:** $\mathbf{x} = (-0.6, -0.8)$ a distancia $6$ de $\mathbf{y}$ ($f = 18$, el **máximo global**).

<!--en:5c616901-->
- **Por qué importa $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$:** En $\min x_1$ sujeto a $h(x_1, x_2) = x_1^2 + x_2^2 = 0$, el único punto factible $\mathbf{0}$ tiene $\nabla f(\mathbf{0}) = (1, 0)$ pero $\nabla h(\mathbf{0}) = \mathbf{0}$, por lo que no existe ningún multiplicador $\nu$.

<!--en:71a31778-->
::: {.slide title="Punto más cercano en un hiperplano y precios sombra"}

<!--en:b87e66e5-3-->
[Multiplicadores de Lagrange]{.kicker}

<!--en:f3911b8f-->
Minimizar $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ sobre el hiperplano $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ da $\mathbf{x} = -\nu\mathbf{a}$ y:

<!--en:235ccc85-->
- **Precio sombra:** Derivar $p^\star(b)$ respecto al umbral $b$ revela $\frac{\partial p^\star(b)}{\partial b} = -\nu^\star$.

<!--en:0b83bc9f-->
::: {.slide title="Restricciones de desigualdad: paredes activas frente a inactivas"}

<!--en:337be85b-->
[Restricciones de desigualdad]{.kicker}

<!--en:1a5c79be-->
Minimizar $\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$ sobre la bola sólida $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - r^2) \le 0$ se divide en dos regímenes:

<!--en:2b5a606c-->
- **Inactiva ($g(\mathbf{x}^\star) < 0$, $\|\mathbf{y}\| < r$):** $\mathbf{x}^\star = \mathbf{y}$ queda en el interior de la bola y $\lambda^\star = 0$.

<!--en:46fd58d2-->
- **Activa ($g(\mathbf{x}^\star) = 0$, $\|\mathbf{y}\| \ge r$):** $\mathbf{x}^\star = r\mathbf{y}/\|\mathbf{y}\|$ se sitúa sobre la esfera frontera con $\lambda^\star \ge 0$.

<!--en:2ba6b73b-->
::: {.slide title="Verificación del equilibrio de fuerzas en el recorte de gradientes"}

<!--en:337be85b-2-->
[Restricciones de desigualdad]{.kicker}

<!--en:4f206d35-->
Para $\mathbf{y} = (3, 4)$ y radio $r = 1$, la fórmula de la restricción activa da $\lambda^\star = 5/1 - 1 = 4$ y $\mathbf{x}^\star = (0.6, 0.8)$:

<!--en:a3f667c5-->
**Por qué los multiplicadores de desigualdad deben ser no negativos ($\lambda^\star \ge 0$):** Como $\nabla g(\mathbf{x}^\star)$ apunta *hacia afuera* de la región factible $\{g \le 0\}$, la estacionariedad $-\nabla f(\mathbf{x}^\star) = \lambda^\star \nabla g(\mathbf{x}^\star)$ con $\lambda^\star \ge 0$ asegura que la dirección de descenso $-\nabla f$ tire hacia afuera contra la pared. Si $\lambda^\star < 0$, $-\nabla f$ apuntaría *hacia adentro*, por lo que avanzar hacia el interior reduciría $f$.

<!--en:e2295582-->
::: {.slide title="Las cuatro condiciones de Karush-Kuhn-Tucker (KKT)"}

<!--en:03246263-->
[Condiciones KKT]{.kicker}

<!--en:5e79d6f2-->
Para $\min_{\mathbf{x}} f(\mathbf{x})$ sujeto a $g_i(\mathbf{x}) \le 0$ y $h_j(\mathbf{x}) = 0$, formar $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})$:

<!--en:b2d6f59f-->
- **Factibilidad:** Primal ($g_i(\mathbf{x}^\star) \le 0, h_j(\mathbf{x}^\star) = 0$) y dual ($\lambda_i^\star \ge 0$).

<!--en:93edc294-->
- **Holgura complementaria:** $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ para todo $i$ (las paredes inactivas ejercen fuerza nula).

<!--en:88c8e0a1-->
::: {.slide title="Geometría del cono normal en restricciones activas"}

<!--en:03246263-2-->
[Condiciones KKT]{.kicker}

<!--en:6148fd1d-->
Por holgura complementaria, las restricciones inactivas ($g_i(\mathbf{x}^\star) < 0$) tienen $\lambda_i^\star = 0$ y desaparecen de la suma de estacionariedad. Sea $\mathcal{A}(\mathbf{x}^\star) = \{i : g_i(\mathbf{x}^\star) = 0\}$ el conjunto activo, con $\lambda_i^\star \ge 0$:

<!--en:de7c92a7-->
- **El cono normal:** En un óptimo, la dirección de descenso más pronunciado $-\nabla f(\mathbf{x}^\star)$ debe situarse dentro del cono convexo generado por las normales exteriores $\nabla g_i(\mathbf{x}^\star)$ de las paredes activas.

<!--en:0f8b3ad5-->
- **Advertencia sin convexidad:** En $\min_{x \in [-1, 1]} -x^2$, el punto interior $x = 0$ satisface las cuatro condiciones KKT con $\lambda_1 = \lambda_2 = 0$, pero $x = 0$ es el *máximo* global.

<!--en:00a52566-->
::: {.slide title="Calificaciones de restricciones: LICQ y condición de Slater"}

<!--en:449fc0b5-->
[Necesidad y suficiencia de KKT]{.kicker}

<!--en:561d1d6d-->
Dos condiciones de regularidad garantizan que todo mínimo local es un punto KKT (para evitar cúspides degeneradas en la frontera donde colapsan los gradientes de las restricciones):

<!--en:5ab442db-->
- **1. Calificación de restricciones por independencia lineal (LICQ; problemas suaves generales):**
  Los gradientes de todas las desigualdades activas y de todas las igualdades en $\mathbf{x}^\star$,
  $$\big\{\nabla g_i(\mathbf{x}^\star) : i \in \mathcal{A}(\mathbf{x}^\star)\big\} \cup \big\{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\big\},$$
  son linealmente independientes.

<!--en:3174f87d-->
- **2. Condición de Slater (problemas convexos: $f, g_i$ convexas, $h_j$ afines):**
  Existe un único punto estrictamente factible $\bar{\mathbf{x}}$ que satisface:
  $$g_i(\bar{\mathbf{x}}) < 0 \;\text{ (for all non-affine } g_i\text{)}, \qquad g_i(\bar{\mathbf{x}}) \le 0 \;\text{ (for affine } g_i\text{)}, \qquad h_j(\bar{\mathbf{x}}) = 0 \;\forall\,j$$
  Comprobar la condición de Slater solo requiere hallar un punto interior (p. ej., $\bar{\mathbf{x}} = \mathbf{0}$ para cualquier bola de norma de radio $r > 0$), sin conocer $\mathbf{x}^\star$ de antemano.

<!--en:6d26d651-->
::: {.slide title="Demostración de la suficiencia de KKT bajo convexidad"}

<!--en:449fc0b5-2-->
[Necesidad y suficiencia de KKT]{.kicker}

<!--en:71287f67-->
En problemas convexos ($f$ y $g_i$ convexas y diferenciables, $h_j$ afines), las condiciones KKT son **siempre suficientes** para la optimalidad global, sin necesidad de ninguna calificación de restricciones:

<!--en:048fea72-->
- **Proposición:** Si $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ satisface las condiciones KKT en un problema convexo, entonces $f(\mathbf{x}^\star) \le f(\mathbf{x})$ para todo punto factible $\mathbf{x}$.

<!--en:ea213e18-->
- **Demostración en tres líneas:**
  1. Fijar los multiplicadores KKT y considerar $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) = f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})$. Como $\lambda_i^\star \ge 0$, $\varphi(\mathbf{x})$ es una suma ponderada no negativa de funciones convexas más funciones afines, por lo que $\varphi$ es convexa en $\mathbb{R}^n$.
  2. Por estacionariedad KKT, $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$, de modo que $\mathbf{x}^\star$ es un minimizador global sin restricciones de $\varphi$: $\varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star)$ para todo $\mathbf{x} \in \mathbb{R}^n$.
  3. Para cualquier punto factible $\mathbf{x}$ ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$), la holgura complementaria ($\lambda_i^\star g_i(\mathbf{x}^\star) = 0$) implica:
     $$f(\mathbf{x}) \ge f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) = \varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star) = f(\mathbf{x}^\star)$$

<!--en:c81b9aec-->
::: {.slide title="Proyección euclidiana sobre un conjunto convexo cerrado"}

<!--en:ffb1cc92-->
[Proyecciones]{.kicker}

<!--en:db2b6ee0-->
Para todo conjunto convexo cerrado y no vacío $C \subseteq \mathbb{R}^n$, la **proyección euclidiana** $\Pi_C(\mathbf{y})$ lleva $\mathbf{y} \in \mathbb{R}^n$ al único punto más cercano de $C$:

<!--en:874ec675-->
- **Existencia y unicidad:** La intersección de $C$ con una bola cerrada centrada en $\mathbf{y}$ forma un conjunto compacto (lo que garantiza la existencia por continuidad), y la convexidad fuerte con parámetro $1$ de $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ garantiza la unicidad.

<!--en:f497f485-->
- **Catálogo en forma cerrada de proyecciones elementales:**
  - *Bola euclidiana $\{ \|\mathbf{x}\|_2 \le r \}$:* $\Pi_C(\mathbf{y}) = \frac{\mathbf{y}}{\max(1,\, \|\mathbf{y}\|_2 / r)}$.
  - *Caja alineada con los ejes $[a_i, b_i]$:* $\Pi_C(\mathbf{y})_i = \min\big(b_i, \max(a_i, y_i)\big)$ (recorte coordenada a coordenada).
  - *Semiespacio $\{ \mathbf{a}^\top\mathbf{x} \ge b \}$:* $\Pi_C(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\, b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|_2^2}\,\mathbf{a}$.

<!--en:ba489448-->
::: {.slide title="Desigualdad variacional del ángulo obtuso"}

<!--en:ffb1cc92-2-->
[Proyecciones]{.kicker}

<!--en:9c649b53-->
Un punto $\hat{\mathbf{x}} \in C$ es la proyección $\Pi_C(\mathbf{y})$ si y solo si el vector residuo $\mathbf{y} - \hat{\mathbf{x}}$ forma un ángulo obtuso (o recto) $\ge 90^\circ$ con toda cuerda factible $\mathbf{x} - \hat{\mathbf{x}}$ en $C$ ($\forall\,\mathbf{x} \in C$):

<!--en:48925e4e-->
- **Necesidad:** Avanzar a lo largo de $(1-\theta)\hat{\mathbf{x}} + \theta\mathbf{x} \in C$ no puede reducir $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$, por lo que $\nabla\varphi(\hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) = (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$.

<!--en:5a320c57-->
- **Suficiencia:** Por la cota tangente para la función convexa $\varphi$, $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge \varphi(\hat{\mathbf{x}})$.

<!--en:19d25f80-->
::: {.slide title="Demostración de la no expansividad de las proyecciones"}

<!--en:ffb1cc92-3-->
[Proyecciones]{.kicker}

<!--en:eafd7bae-->
Proyectar dos puntos sobre un conjunto convexo cerrado $C$ nunca aumenta la distancia euclidiana entre ellos:

<!--en:ba347460-->
- **Demostración en tres líneas:** Sumar las desigualdades del ángulo obtuso $(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0$ y $(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0$ (donde $\mathbf{u} = \Pi_C(\mathbf{x}), \mathbf{v} = \Pi_C(\mathbf{y})$) para obtener $\|\mathbf{u} - \mathbf{v}\|_2^2 \le (\mathbf{x} - \mathbf{y})^\top(\mathbf{u} - \mathbf{v})$, y aplicar Cauchy-Schwarz.

<!--en:f7328b02-->
::: {.slide title="Descenso de gradiente proyectado y puntos fijos"}

<!--en:a5da397f-->
[Descenso de gradiente proyectado]{.kicker}

<!--en:9457b46a-->
El **descenso de gradiente proyectado (PGD)** alterna un paso de gradiente con la proyección euclidiana sobre $C$:

<!--en:aadb6a96-->
- **Certificado de punto fijo:** $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))$ si y solo si $\nabla f(\mathbf{x}^\star)^\top(\mathbf{x} - \mathbf{x}^\star) \ge 0$ para todo $\mathbf{x} \in C$ (no hay dirección de descenso factible; óptimo global cuando $f$ es convexa).

<!--en:618d29f5-->
::: {.slide title="Por qué PGD contrae tan rápido como GD sin restricciones"}

<!--en:a5da397f-2-->
[Descenso de gradiente proyectado]{.kicker}

<!--en:407b2fae-->
¿Ralentiza la convergencia añadir un paso de proyección tras cada actualización de gradiente? En una función $\mu$-fuertemente convexa y $L$-suave ($\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$), la no expansividad garantiza *exactamente el mismo* factor de contracción en el peor caso $\rho = \max(|1 - \eta\mu|, |1 - \eta L|)$ que el descenso de gradiente sin restricciones:

<!--en:8502c261-->
- **Paso 1: Escribir $\mathbf{x}^\star$ como punto fijo:** $\mathbf{x}^\star = \Pi_C\big(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)\big)$.

<!--en:4e5e3f43-->
- **Paso 2: Eliminar $\Pi_C$ mediante la no expansividad:**
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| = \big\|\Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)) - \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))\big\| \le \big\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\big\|$$

<!--en:52b8d0d8-->
- **Paso 3: Aplicar el teorema fundamental del cálculo:** Con $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$ ($\mu\mathbf{I} \preceq \bar{\mathbf{H}} \preceq L\mathbf{I}$),
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \big\|(\mathbf{I} - \eta\bar{\mathbf{H}})(\mathbf{x}_k - \mathbf{x}^\star)\big\| \le \max\big(|1 - \eta\mu|,\, |1 - \eta L|\big)\,\|\mathbf{x}_k - \mathbf{x}^\star\|$$

<!--en:09fb2a26-->
::: {.slide title="Dinámica en dos fases de PGD en el valle con κ = 1000"}

<!--en:a5da397f-3-->
[Descenso de gradiente proyectado]{.kicker}

<!--en:f3d08a2a-->
Minimizar $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ sobre el semiespacio $x_1 + x_2 \ge 1$ ($\mathbf{x}^\star = (\frac{1000}{1001}, \frac{1}{1001})$, $\lambda^\star = \frac{1000}{1001}$) mediante PGD con $\eta = 1.5 \times 10^{-3}$ desde $(3, 4)$:

<!--en:b2b5a5ad-->
- **¿Por qué $738$ pasos en lugar de $10{,}200$?** Tras un primer paso proyectado, el iterado se desplaza lentamente por el interior hasta el paso $732$ a la tasa lenta $1 - \eta = 0.9985$. Al alcanzar la recta frontera $x_1 + x_2 = 1$ en el paso $733$, la cuadrática restringida sobre la recta tiene curvatura $500.5$ y se contrae a $1 - 500.5\eta = 0.249$ por paso.

<!--en:8745beec-->
::: {.slide title="Proyección sobre el símplex de probabilidad (sparsemax)"}

<!--en:8ffaa442-->
[Proyección sobre el símplex]{.kicker}

<!--en:80f6d60d-->
Para proyectar un vector de puntuaciones $\mathbf{y} \in \mathbb{R}^n$ sobre el símplex de probabilidad $\Delta = \{\mathbf{x} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{x} = 1\}$, resolver $\min_{\mathbf{x} \in \Delta}\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$:

<!--en:538d112d-->
- **Estacionariedad y holgura KKT:** Con multiplicador $\tau$ para $\sum_i x_i = 1$ y $\lambda_i \ge 0$ para $-x_i \le 0$, la estacionariedad $x_i - y_i + \tau - \lambda_i = 0$ y $\lambda_i x_i = 0$ se reducen a $x_i^\star = \max(y_i - \tau,\, 0)$, donde $\tau$ queda determinado de forma única por la restricción de suma unitaria:
  $$\sum_{i=1}^n \max(y_i - \tau,\, 0) = 1$$

<!--en:b39abe67-->
- **Ordenación y umbralización exactas en $O(n\log n)$:** Ordenar $u_1 \ge \cdots \ge u_n$, formar $\tau_k = \frac{1}{k}\big(\sum_{j=1}^k u_j - 1\big)$ y elegir el mayor $k$ con $u_k > \tau_k$.

<!--en:b3b793df-->
::: {.slide title="Certificación de proyecciones sobre el símplex mediante pruebas en vértices"}

<!--en:8ffaa442-2-->
[Proyección sobre el símplex]{.kicker}

<!--en:9338f552-->
Como $x_i(\tau) = \max(y_i - \tau, 0)$ y $\lambda_i(\tau) = \max(0, \tau - y_i)$ satisfacen la estacionariedad, la factibilidad dual y la holgura complementaria para *todo* escalar $\tau$, comprobar solo esos tres residuos KKT no detecta un $\tau$ incorrecto:

<!--en:a3bd6bd8-->
- Solo la restricción de suma unitaria $\sum_i x_i = 1$ y el certificado del ángulo obtuso evaluado en los $n$ vértices del símplex $\mathbf{e}_i$, $\max_{1 \le i \le n}(\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$, certifican que $\mathbf{x}^\star = \Pi_\Delta(\mathbf{y})$.

<!--en:a7174e79-->
::: {.slide title="Por qué el descenso por subgradiente no produce dispersidad"}

<!--en:f48e9910-->
[Operadores proximales]{.kicker}

<!--en:b9c976c0-->
El **lasso** minimiza $F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2 + \lambda\|\mathbf{w}\|_1$ ($\mathbf{A} \in \mathbb{R}^{100 \times 8}$, $5$ pesos nulos fijados, $\lambda = 3$). ¿Qué ocurre si se ejecuta el descenso por subgradiente $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\big(\mathbf{A}^\top(\mathbf{A}\mathbf{w}_k - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w}_k)\big)$ con $\eta = 1/L$?

<!--en:a33a045c-->
**Por qué los pasos de subgradiente oscilan en torno al cero:** En una coordenada fijada en cero, el gradiente suave tiene magnitud $< \lambda$, por lo que el impulso del subgradiente $\pm\eta\lambda$ lo supera, cambia el signo de la coordenada en casi cada paso y deja $0$ ceros exactos.

<!--en:f53f0da1-->
::: {.slide title="Umbralización suave y operador proximal"}

<!--en:f48e9910-2-->
[Operadores proximales]{.kicker}

<!--en:d30e774d-->
El **operador proximal** minimiza una penalización convexa no suave $\psi(\mathbf{x})$ con un anclaje cuadrático a $\mathbf{z}$:

<!--en:ea1bbf69-->
- **Umbralización suave 1D ($\psi(x) = \lambda|x|$):** Por la regla de Fermat $0 \in \lambda\partial|x| + (x - z)$, $\mathrm{prox}_{\lambda|\cdot|}(z) = \mathrm{sign}(z)\max(|z| - \lambda, 0)$, con una **zona muerta** exactamente nula para $|z| \le \lambda$.

<!--en:e65d17ab-->
::: {.slide title="El descenso de gradiente proximal (ISTA) recupera ceros exactos"}

<!--en:f48e9910-3-->
[Operadores proximales]{.kicker}

<!--en:e94d170e-->
Para funciones objetivo compuestas $F(\mathbf{w}) = s(\mathbf{w}) + \psi(\mathbf{w})$ donde $s$ es convexa y $L$-suave y $\psi$ es convexa propia y cerrada, el **descenso de gradiente proximal** minimiza la cota superior cuadrática de $L$-suavidad de $s$ más la penalización $\psi$ *exacta*:

<!--en:1e49517a-->
- Cuando $\psi(\mathbf{w}) = \lambda\|\mathbf{w}\|_1$, esta actualización es **ISTA** (Iterative Shrinkage-Thresholding Algorithm): su zona muerta $[-\eta\lambda, \eta\lambda]$ absorbe la amplitud exacta de oscilación del descenso por subgradiente y recupera limpiamente los $5$ ceros fijados.

<!--en:32fc2098-->
::: {.slide title="Descenso por coordenadas cíclico en el lasso"}

<!--en:07d2c9a4-->
[Descenso por coordenadas]{.kicker}

<!--en:81f2c977-->
Como $\|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$ se separa por coordenadas, minimizar el lasso a lo largo de un solo peso $w_j$ (con residuo parcial $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ y correlación $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$) tiene una forma cerrada exacta:

<!--en:a4b62c49-->
- **Por qué los barridos por coordenadas superan a ISTA:** Cada paso por coordenada utiliza su propia curvatura de una sola columna $L_j = \|\mathbf{a}_j\|_2^2 \approx 100$ en lugar del techo global de valores propios $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) \approx 160$, y alcanza $10^{-8}$ en $4$-$6$ pasadas frente a $12$-$25$ para ISTA.

<!--en:6e44ef82-->
::: {.slide title="Repaso de conceptos: KKT, proyección sobre el símplex y operador proximal"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:e713842f-->
Resolver estos tres cálculos con las reglas KKT y proximales:

<!--en:1b806048-->
1. Se proyectan $\mathbf{y}_1 = (1.5, 2.0)$ y $\mathbf{y}_2 = (0.3, 0.4)$ sobre el disco unitario $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$. ¿Cuáles son el punto óptimo $\mathbf{x}^\star$ y el multiplicador KKT $\lambda^\star$ para cada uno?

<!--en:9426e669-->
2. Proyectar el vector de puntuaciones $\mathbf{y} = (0.9, 0.5, -0.2)$ sobre el símplex de probabilidad $\Delta$: ¿qué coordenadas sobreviven ($k$), cuál es el umbral $\tau$ y cuál es $\Pi_\Delta(\mathbf{y})$?

<!--en:66611403-->
3. Evaluar el operador de umbralización suave $\mathrm{prox}_{\lambda|\cdot|}(z)$ con $\lambda = 0.7$ en $z = 0.5$ y en $z = -2.0$.

<!--en:59d4060d-->
**Respuestas:** **(1)** $\|\mathbf{y}_1\|_2 = 2.5 > 1$ (activa): $\lambda^\star = 2.5 - 1 = \mathbf{1.5}$ y $\mathbf{x}^\star = \mathbf{y}_1 / 2.5 = \mathbf{(0.6, 0.8)}$. $\|\mathbf{y}_2\|_2 = 0.5 < 1$ (inactiva): $\lambda^\star = \mathbf{0}$ y $\mathbf{x}^\star = \mathbf{(0.3, 0.4)}$. **(2)** Umbrales candidatos $\tau_k = (\sum_{j \le k} y_j - 1)/k$: $\tau_1 = -0.1 < 0.9$ (válido), $\tau_2 = (1.4 - 1)/2 = 0.2 < 0.5$ (válido), $\tau_3 = 0.2/3 \approx 0.067 \not< -0.2$ (no válido). Por tanto, $k = 2$, $\tau = \mathbf{0.2}$ y $\Pi_\Delta(\mathbf{y}) = \mathbf{(0.7, 0.3, 0.0)}$. **(3)** En $z = 0.5$, $|0.5| \le 0.7$ cae dentro de la zona muerta, así que $\mathrm{prox}_{0.7|\cdot|}(0.5) = \mathbf{0}$. En $z = -2.0$, $\mathrm{prox}_{0.7|\cdot|}(-2.0) = -(2.0 - 0.7) = \mathbf{-1.3}$.

<!--en:c6788622-->
::: {.slide title="Resumen: optimización con restricciones y operadores"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:fc612d2e-->
| Problema / Método | Condición matemática / Actualización | Garantía de optimalidad / Tasa | Papel en aprendizaje profundo y ML |

<!--en:f2b24e1f-->
| **Lagrange con igualdades** | $\nabla f(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}$, $h_j = 0$ | Necesaria bajo LICQ; $\nu_j^\star = -\partial p^\star/\partial b_j$ | Proyecciones sobre hiperplanos, restricciones de normalización |

<!--en:5747d380-->
| **KKT con desigualdades** | Estacionariedad, factibilidad primal/dual ($\lambda_i^\star \ge 0$), $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ | Suficiente para problemas convexos; necesaria bajo Slater | Recorte de gradientes, SVM, regularización por presupuesto de norma |

<!--en:82ba748b-->
| **Proyección euclidiana $\Pi_C$** | $(\mathbf{y} - \Pi_C(\mathbf{y}))^\top(\mathbf{x} - \Pi_C(\mathbf{y})) \le 0\;\forall\mathbf{x}\in C$ | Única y no expansiva ($\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \le \|\mathbf{x}-\mathbf{y}\|$) | PGD $\mathbf{x}_{k+1} = \Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k))$ contrae al menos tan rápido como GD (mismo $\rho$) |

<!--en:950ef665-->
| **Proyección sobre el símplex** | $x_i^\star = \max(y_i - \tau, 0)$ con $\sum_i x_i^\star = 1$ | Ordenación y umbralización exacta en $O(n\log n)$ | Pesos de atención `sparsemax` con elementos exactamente nulos |

<!--en:4db68f42-->
| **Gradiente proximal (ISTA)** | $\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}(\mathbf{w}_k - \eta\nabla s(\mathbf{w}_k))$ | $O(1/k)$ convexo, lineal $(1-\mu/L)^k$ fuertemente convexo | La umbralización suave $\mathrm{prox}_{\lambda\|\cdot\|_1}$ crea dispersidad exacta en los pesos |
