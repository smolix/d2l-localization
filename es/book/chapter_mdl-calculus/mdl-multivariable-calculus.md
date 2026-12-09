<!--en:9042de8d-->
# Cálculo multivariable

<!--en:d665c952-->
En la sección anterior estudiamos una pérdida como función de un solo peso manteniendo fijos todos los demás. El entrenamiento real nunca funciona así. Cada paso del descenso de gradiente desplaza ligeramente todos los pesos a la vez, de modo que necesitamos saber cómo responde la pérdida a un desplazamiento conjunto y cuál la hace disminuir más rápido. Tener un millón de pendientes por separado, una por peso, no responde por sí solo a ninguna de las dos preguntas.

<!--en:9609d42b-->
Sin embargo, bajo una hipótesis modesta, esas pendientes responden a ambas. Cuando la pérdida es diferenciable, el vector de pendientes, llamado *gradiente*, predice a la vez y a primer orden el efecto de cualquier pequeño desplazamiento conjunto y apunta en la dirección de máximo crecimiento. Para ir más allá y distinguir un mínimo local de un punto de silla, necesitamos una tabla simétrica de segundas derivadas, la *hessiana*, que mide cómo se curva la superficie. Esta sección desarrolla qué revelan estos dos objetos sobre una función de varias variables. Cómo calcula en la práctica un programa el gradiente de una red grande es un problema distinto, del que se ocupa a continuación la :numref:`sec_mdl-chain-rule-graphs`.

<!--en:e339dc63-->
La :numref:`sec_calculus` ya enunció las reglas de derivación y puso en práctica el gradiente. Aquí aportamos los fundamentos, tal como hizo la :numref:`sec_mdl-single_variable_calculus` para una variable: demostramos cuándo se cumple la aproximación lineal y cómo las segundas derivadas clasifican los puntos críticos. Dos resultados sostienen toda la sección: el modelo lineal multivariable y el criterio de la segunda derivada. La breve subsección sobre planos tangentes y el material final sobre multiplicadores de Lagrange se pueden omitir sin problema en una primera lectura. A lo largo de la sección pondremos a prueba cada idea con un ejemplo conductor: la función log-sum-exp de dos variables $f(x, y) = \log(e^x + e^y)$ evaluada en $(0, \log 2)$. Su gradiente resultará ser la conocida función softmax.

<!--en:b50c0c6c-->
## Derivadas parciales y el gradiente

<!--en:7133f178-->
### Derivadas parciales

<!--en:5dc90f87-->
Si fijamos todos los pesos excepto $w_1$, la pérdida se convierte en una función de una sola variable. Su derivada ordinaria es la *derivada parcial* $\partial\ell/\partial w_1$ de la :numref:`sec_calculus`: geométricamente, es la pendiente del corte unidimensional de la gráfica de $\ell$ que se obtiene al variar únicamente $w_1$. Al igual que en el cálculo de una variable, esta pendiente predice el efecto de un pequeño cambio $\epsilon_1$ solo en $w_1$,

<!--en:75602cac-->
Calculemos las derivadas parciales de nuestro ejemplo conductor $f(x, y) = \log(e^x + e^y)$. Al mantener $y$ fijo y derivar respecto a $x$ obtenemos $\partial f/\partial x = e^x/(e^x+e^y)$, y por simetría $\partial f/\partial y = e^y/(e^x+e^y)$. En el punto $(0, \log 2)$ tenemos $e^x = 1$ y $e^y = 2$, de modo que $f(0, \log 2) = \log 3 \approx 1.0986$, $\partial f/\partial x = \tfrac13$ y $\partial f/\partial y = \tfrac23$. En otras palabras, variar ligeramente solo $y$ hace crecer $f$ el doble de rápido que variar ligeramente solo $x$.

<!--en:7a74358f-->
### Diferenciabilidad y el gradiente

<!--en:21c17cf5-->
Las derivadas parciales indican la pendiente a lo largo de cada eje coordenado, uno a la vez. No determinan automáticamente qué ocurre cuando todas las coordenadas se mueven juntas, por ejemplo al dar desde $(0, \log 2)$ un paso $\boldsymbol{\epsilon} = (0.01, -0.03)$. Resulta tentador suponer que los dos cambios por coordenada se suman y dan $\tfrac13 \cdot 0.01 + \tfrac23 \cdot (-0.03)$. Esa suposición es en realidad una afirmación fuerte sobre cómo se comporta $f$ cerca del punto, y requiere una hipótesis.

<!--en:5cf303bd-->
La hipótesis es que, cerca de $\mathbf{w}$, la función $\ell$ se comporta de forma lineal salvo un error que se anula más rápido que el tamaño de paso. Formalmente, decimos que $\ell$ es *diferenciable* en $\mathbf{w}$ si existe una transformación lineal $\Lambda$ tal que

<!--en:866dcc0f-->
donde $o(\|\boldsymbol{\epsilon}\|)$ denota cualquier resto que, al dividirse por $\|\boldsymbol{\epsilon}\|$, tiende a cero cuando $\boldsymbol{\epsilon} \to \mathbf{0}$.

<!--en:5f3438e4-->
Siempre que existe tal transformación lineal $\Lambda$, las derivadas parciales la determinan por completo. Al sustituir $\boldsymbol{\epsilon} = h\mathbf{e}_i$ en la :eqref:`eq_mdl-differentiable`, dividir ambos lados por $h$ y hacer tender $h \to 0$, se obtiene necesariamente $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$. Como $\Lambda$ es lineal, su acción sobre cualquier paso conjunto $\boldsymbol{\epsilon}$ queda entonces fijada:

<!--en:9f29497a-->
Llamamos *gradiente* de $\ell$ a este vector columna $\nabla_{\mathbf{w}}\ell$ de derivadas parciales. Al sustituirlo de nuevo en la :eqref:`eq_mdl-differentiable` obtenemos la aproximación lineal multivariable

<!--en:036a5e0b-->
Comparemos esto con la aproximación de una variable $f(x+\epsilon) \approx f(x) + \epsilon f'(x)$: la forma es idéntica, pero la pendiente escalar se reemplaza por un vector y la multiplicación ordinaria por un producto escalar. El gradiente es el único vector cuyo producto escalar con un paso da el cambio de primer orden en $\ell$. De todas las maneras de pensar en un gradiente, esta es la que conviene recordar. A lo largo de este libro, tratamos el gradiente como un vector columna.

<!--en:9064f264-->
Volviendo a nuestro ejemplo conductor en $(0, \log 2)$, tenemos $\nabla f = [\tfrac13, \tfrac23]^\top$. Al sustituir $\boldsymbol{\epsilon} = (0.01, -0.03)$ en la :eqref:`eq_mdl-nabla_use` se predice $f(0.01, \log 2 - 0.03) \approx \log 3 + \tfrac13 \cdot 0.01 - \tfrac23 \cdot 0.03 \approx 1.081946$. Observemos que en *todo* punto $(x, y)$, los dos elementos de $\nabla f$ son positivos y suman uno: el gradiente de log-sum-exp es la función softmax $\mathbf{p} = \operatorname{softmax}(x, y)$, con elementos $e^x/(e^x+e^y)$ y $e^y/(e^x+e^y)$.

<!--en:95cb5786-->
Conviene detenerse a ver por qué la diferenciabilidad exige más que la mera existencia de las derivadas parciales. Consideremos $f(x, y) = 2xy/(x^2+y^2)$ con $f(0, 0) = 0$. A lo largo de ambos ejes coordenados, $f$ es idénticamente cero, por lo que ambas derivadas parciales en el origen son $0$, lo que deja la función constante $0$ como el único modelo lineal posible. Sin embargo, a lo largo de la diagonal $x = y \neq 0$ tenemos $f(x, x) = 1$ sin importar cuánto nos acerquemos al origen, así que allí no puede cumplirse ninguna aproximación lineal. En este caso $f$ ni siquiera es continua en el origen, y el ejercicio :exref:`ex_mdl-multivariable-calculus-no-gradient` muestra que incluso una función continua puede tener todas las derivadas parciales y aun así no ser diferenciable.

<!--en:4bb642c6-->
Por fortuna, rara vez tenemos que comprobar la :eqref:`eq_mdl-differentiable` directamente. Una condición suficiente muy práctica es que todas las derivadas parciales existan en un entorno de $\mathbf{w}$ y sean continuas en $\mathbf{w}$ :cite:`Rudin.1976`. Como las derivadas parciales de log-sum-exp son continuas en todo punto, es diferenciable en todo punto.

<!--en:00caad63-->
La definición de diferenciabilidad solo garantiza que el error de aproximación es $o(\|\boldsymbol{\epsilon}\|)$, es decir, que disminuye más rápido que $\|\boldsymbol{\epsilon}\|$. ¿Cuánto más rápido es en la práctica? Antes de ejecutar la siguiente celda, estime en qué factor se reduce el error del modelo lineal cuando dividimos el paso $\boldsymbol{\epsilon} = (0.01, -0.03)$ por diez. El siguiente experimento utiliza solo NumPy para comprobarlo.

<!--en:e161ad41-->
En $\|\boldsymbol{\epsilon}\| \approx 0.03$, el modelo lineal se desvía del valor real en $1.79 \times 10^{-4}$ (solo en la cuarta cifra decimal), y cada reducción del paso en un factor de diez reduce la diferencia en un factor de cien. Eso significa que el error es de segundo orden en el paso, algo bastante más ajustado de lo que garantiza la diferenciabilidad por sí sola. Pronto, la hessiana nos permitirá predecir esta diferencia con precisión (:numref:`subsec_mdl-second-order-taylor`).

<!--en:f2122ebd-->
### Derivadas direccionales

<!--en:fab1b612-->
Hasta ahora hemos usado el gradiente para predecir pasos pequeños. También proporciona la pendiente instantánea exacta a lo largo de cualquier dirección, no solo de los ejes coordenados. Tomemos cualquier vector unitario $\mathbf{u}$, sustituyamos $\boldsymbol{\epsilon} = h\mathbf{u}$ en la :eqref:`eq_mdl-nabla_use`, dividamos por $h$ y hagamos tender $h \to 0$. El resto $o(\|h\mathbf{u}\|)$ se anula y queda

<!--en:66f78010-->
El límite de la izquierda es la *derivada direccional* de $\ell$ a lo largo de $\mathbf{u}$; el lado derecho muestra que es la proyección del gradiente sobre $\mathbf{u}$. Por tanto, un único vector codifica a la vez la pendiente en todas las direcciones posibles.

<!--en:5d5cd1b1-->
Tres direcciones en nuestro ejemplo conductor en $(0, \log 2)$ ilustran toda la gama de comportamientos. A lo largo de la diagonal $\mathbf{u} = (1, 1)/\sqrt{2}$, la pendiente es $(\tfrac13 + \tfrac23)/\sqrt{2} = 1/\sqrt{2} \approx 0.707$. De hecho, esta pendiente es la misma en *todo* punto, porque $f(x+t, y+t) = \log\bigl(e^t(e^x+e^y)\bigr) = f(x, y) + t$: recorrer una distancia $\sqrt{2}\,t$ a lo largo de la diagonal siempre incrementa $f$ en $t$. Avanzar en sentido opuesto al gradiente, a lo largo de $\mathbf{u} = -(1, 2)/\sqrt{5}$, da la pendiente $-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$. Por último, a lo largo de $\mathbf{u} = (2, -1)/\sqrt{5}$, la pendiente es $(\tfrac23 - \tfrac23)/\sqrt{5} = 0$, de modo que a primer orden $f$ no cambia en absoluto en esa dirección.

<!--en:a4ad7a20-->
## La geometría de los gradientes

<!--en:500b6622-->
### Descenso más pronunciado

<!--en:d27dcf6d-->
El descenso de gradiente (:numref:`sec_linear_regression`) desplaza los
parámetros una distancia pequeña en la dirección en la que la pérdida disminuye
más rápido. Según la :eqref:`eq_mdl-directional-derivative`, buscamos el vector
unitario $\mathbf{v}$ cuya proyección $\mathbf{v}\cdot\nabla\ell$ sea lo más
negativa posible. En la :numref:`sec_calculus` identificamos esta dirección a
partir del coseno del ángulo entre $\mathbf{v}$ y el gradiente; la desigualdad
de Cauchy-Schwarz ofrece una demostración aún más limpia y confirma que la
dirección es única.

<!--en:e8815def-->
**Proposición (ascenso y descenso más pronunciados).** *En cualquier punto donde
$\nabla \ell \neq \mathbf{0}$, entre todos los vectores unitarios $\mathbf{v}$,
la derivada direccional $\mathbf{v}\cdot\nabla \ell$ alcanza su máximo en
$\mathbf{v} = \nabla\ell/\|\nabla\ell\|$ y su mínimo en
$\mathbf{v} = -\nabla\ell/\|\nabla\ell\|$. Por tanto, $+\nabla \ell$ es la
dirección de ascenso más pronunciado y $-\nabla \ell$ es la dirección de
descenso más pronunciado.*

<!--en:d5b6b0f0-->
**Demostración.** La desigualdad de Cauchy-Schwarz
(:numref:`sec_mdl-geometry-linear-algebraic-ops`) establece que
$|\mathbf{v}\cdot\mathbf{g}| \le \|\mathbf{v}\|\|\mathbf{g}\|$, con igualdad si
y solo si $\mathbf{v}$ y $\mathbf{g}$ son colineales. Para un vector unitario
$\mathbf{v}$ y $\mathbf{g} = \nabla \ell$, esto se escribe como

<!--en:e1cca1c3-->
Cada cota se alcanza de forma única en un vector unitario colineal con
$\nabla \ell$: la cota superior en $\mathbf{v} = \nabla \ell/\|\nabla \ell\|$ y
la cota inferior en $\mathbf{v} = -\nabla \ell/\|\nabla \ell\|$. $\blacksquare$

<!--en:46f8d59e-->
En nuestro ejemplo conductor en $(0, \log 2)$, la dirección de
descenso más pronunciado es $-(1, 2)/\sqrt{5}$, con pendiente
$-\|\nabla f\| = -\sqrt{5}/3 \approx -0.745$, la más negativa de las tres que
calculamos hace un momento. Dar un paso en la dirección de
$-\nabla_{\mathbf{w}} \ell$ produce la conocida actualización del descenso de
gradiente

<!--en:20cbf4ef-->
Observemos que la actualización no normaliza el gradiente. La longitud del paso
es $\eta\|\nabla\ell\|$, que se reduce de forma natural a medida que el
gradiente se hace más pequeño cerca de un mínimo.

<!--en:5472a183-->
Es fácil pasar por alto que «unitaria» en la proposición significa longitud
*euclidiana* unitaria, y que se trata de una decisión de modelado más que de una
ley de la naturaleza. Si en su lugar restringimos cada coordenada del paso a
tener magnitud como máximo uno, el paso de descenso más pronunciado pasa a ser
$-\operatorname{sign}(\nabla \ell)$ aplicado coordenada a coordenada. En
$(0, \log 2)$, ese paso es $(-1, -1)$, con pendiente
$-(\tfrac13 + \tfrac23) = -1$. Los optimizadores adaptativos como Adam, que
dividen cada coordenada de la actualización entre una estimación móvil de su
escala (:numref:`chap_optimization`), se comportan de manera mucho más parecida
a este paso de signo que al descenso más pronunciado euclidiano. El ejercicio
:exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` explora el
descenso más pronunciado bajo otras normas.

<!--en:73afaf3f-->
### Gradientes y conjuntos de nivel

<!--en:7da5b9ec-->
También podemos leer el gradiente directamente en un mapa de curvas de nivel,
sin hablar siquiera de pasos. Un *conjunto de nivel* de $\ell$ es la colección
de todos los puntos donde $\ell$ toma un valor fijo $c$. Como desplazarse por un
conjunto de nivel mantiene $\ell$ constante, la derivada direccional en
cualquier dirección tangente debe anularse.

<!--en:dde884f0-->
**Proposición (los gradientes son normales a los conjuntos de nivel).** *Sea
$\ell$ diferenciable en $\mathbf{x}$. Entonces $\nabla \ell(\mathbf{x})$ es
ortogonal a toda dirección tangente en $\mathbf{x}$ al conjunto de nivel
$\{\mathbf{x}' : \ell(\mathbf{x}') = c\}$ que pasa por $\mathbf{x}$.*

<!--en:2e27f53d-->
**Demostración.** Un vector $\mathbf{v}$ es *tangente* al conjunto de nivel en
$\mathbf{x}$ si $\mathbf{v} = \boldsymbol{\gamma}'(0)$ para alguna curva
diferenciable $\boldsymbol{\gamma}(t)$ contenida en el conjunto de nivel con
$\boldsymbol{\gamma}(0) = \mathbf{x}$. A lo largo de esa curva,
$\ell(\boldsymbol{\gamma}(t)) = c$ para todo $t$, de modo que la derivada de
$t \mapsto \ell(\boldsymbol{\gamma}(t))$ en $t = 0$ debe ser cero. A primer
orden, $\boldsymbol{\gamma}(t) = \mathbf{x} + t\mathbf{v} + o(t)$, así que de la
:eqref:`eq_mdl-nabla_use` se deduce que esta derivada es igual a
$\mathbf{v}\cdot\nabla \ell(\mathbf{x})$. Por consiguiente,
$\mathbf{v}\cdot\nabla \ell(\mathbf{x}) = 0$. $\blacksquare$

<!--en:5183af45-->
Comprobemos esto en nuestro ejemplo conductor. El conjunto de
nivel de $f$ que pasa por $(0, \log 2)$ es la curva $e^x + e^y = 3$. Al
diferenciar a lo largo de ella obtenemos $e^x\,dx + e^y\,dy = 0$, por lo que la
dirección tangente en $(0, \log 2)$ es $(e^y, -e^x) = (2, -1)$. Al calcular el
producto escalar con el gradiente confirmamos que
$(2, -1)\cdot(\tfrac13, \tfrac23) = 0$, la dirección de pendiente nula que
encontramos antes.

<!--en:af3ecb54-->
En un mapa de curvas de nivel, el gradiente cruza por tanto cada curva en ángulo
recto y apunta hacia valores mayores. Además, si dos curvas de nivel contiguas
difieren en $\Delta c$ y están separadas por una distancia $d$, la pendiente al
cruzarlas es aproximadamente $\Delta c/d$, de modo que el gradiente es más largo
allí donde las curvas de nivel están más juntas
(:numref:`fig_mdl-cal-gradient-field`).

<!--en:6bb54c29-->
![Curvas de nivel de una pérdida $\ell$ (en gris) con $\nabla \ell$ en varios puntos. Cada gradiente es normal a su curva de nivel, apunta hacia valores mayores y es más largo allí donde las curvas están más juntas.](../img/mdl-cal-gradient-field.svg)

<!--en:52d86457-->
### Planos tangentes

<!--en:e52694e6-->
Si descartamos el término de error de la aproximación lineal de la
:eqref:`eq_mdl-nabla_use` y denotamos por $z$ la altura predicha, obtenemos el
*plano tangente* a la gráfica de $f$ en $\mathbf{x}_0$,

<!--en:08cb7848-->
Para nuestro ejemplo conductor en $(0, \log 2)$, este plano es
$z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$. Al reescribir la
:eqref:`eq_mdl-tangent_plane` como
$\nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$
se ve de inmediato que el vector $[\nabla f(\mathbf{x}_0), -1]^\top$ es normal
al plano tangente en el espacio $(\mathbf{x}, z)$. Si descartamos su coordenada
de altura queda $\nabla f(\mathbf{x}_0)$, que es el vector normal a la curva de
nivel en el plano base (:numref:`fig_mdl-tangent-plane`).

<!--en:ae25551e-->
![Superficie $z = f(\mathbf{x})$ (en azul) con su plano tangente en un punto (en naranja). El vector $[-\nabla f, 1]$, opuesto a $[\nabla f, -1]$, es normal al plano (flecha negra). Al descartar la coordenada de altura queda un múltiplo de $\nabla f$, que en el plano base (flecha naranja) es normal a la curva de nivel que pasa por el punto (en negro).](../img/mdl-cal-tangent-plane.svg)

<!--en:bba23847-->
### Puntos críticos

<!--en:786f5445-->
Las pérdidas del aprendizaje profundo son demasiado complejas para minimizarse
en forma cerrada; sin embargo, el modelo lineal proporciona una condición
necesaria que todo mínimo debe cumplir, y el descenso de gradiente se detiene
justo donde se cumple esta condición. A lo largo de este análisis, supongamos
que $f$ está definida en todo $\mathbb{R}^n$ y es diferenciable en
$\mathbf{x}_0$.

<!--en:063e4186-->
Si $\nabla f(\mathbf{x}_0) \neq \mathbf{0}$, podemos dar un paso en dirección
opuesta tomando $\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}_0)$ con
$\eta > 0$. Según la :eqref:`eq_mdl-nabla_use`, el cambio resultante en $f$ es
$-\eta\|\nabla f(\mathbf{x}_0)\|^2 + o(\eta)$, que es estrictamente negativo
para todo $\eta$ suficientemente pequeño. Así, $\mathbf{x}_0$ no puede ser un
mínimo local; al repetir el argumento con $+\eta$ se ve que tampoco puede ser
un máximo local. Por tanto, **en cualquier mínimo o máximo local,
$\nabla f(\mathbf{x}_0) = \mathbf{0}$.** Los puntos donde el gradiente se anula
se denominan *puntos críticos*. Esta condición de primer orden es necesaria, no
suficiente, y el siguiente ejemplo muestra qué más hace falta para asegurarse de
que hemos encontrado un extremo global.

<!--en:547e3db0-->
Consideremos $\psi(x, y) = x e^{-x^2-y^2}$, una superficie con una colina
positiva para $x > 0$ y una depresión negativa simétrica para $x < 0$. Sus
derivadas parciales son

<!--en:7971326b-->
Al igualar a cero la segunda derivada parcial, necesariamente $x = 0$ o $y = 0$.
Como $x = 0$ hace que la primera derivada parcial sea igual a
$e^{-y^2} \neq 0$, debe cumplirse $y = 0$, y entonces $1 - 2x^2 = 0$ da
$x = \pm 1/\sqrt{2}$. Los dos puntos críticos tienen los valores
$\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$.

<!--en:04843eea-->
Sin embargo, para concluir que $(-1/\sqrt{2}, 0)$ es el mínimo *global*,
también necesitamos saber que realmente existe un mínimo global. Fuera del disco
de radio $R = 2$, el decaimiento exponencial impone
$|\psi| \le R e^{-R^2} < 0.04$, mientras que dentro del disco
$\psi(-1/\sqrt{2}, 0) \approx -0.43$. Como $\psi$ es continua, alcanza su mínimo
en el disco cerrado; puesto que ese mínimo está por debajo de $-0.04$, no puede
situarse en la frontera y debe ser un mínimo global de $\psi$ en todo
$\mathbb{R}^2$ y, por tanto, un punto crítico. Al comparar los dos candidatos,
identificamos $(-1/\sqrt{2}, 0)$ como el mínimo global, y el mismo argumento
identifica $(+1/\sqrt{2}, 0)$ como el máximo global. Si se omite la comprobación
de existencia, el razonamiento falla: $x^3$ tiene un único punto crítico, pero
no alcanza un mínimo en ningún punto.

<!--en:1bd324ae-->
Observemos también lo que la información de primer orden no puede hacer: tanto
el mínimo como el máximo tienen gradiente nulo, de modo que el gradiente por sí
solo no basta para distinguirlos. Para ello recurrimos a las segundas derivadas
(:numref:`subsec_mdl-second-derivative-test`).

<!--en:02e03698-->
## La hessiana

<!--en:2afa2b9f-->
### Simetría de la hessiana

<!--en:b49b02b8-->
El modelo lineal solo captura el comportamiento de primer orden. Que un punto
crítico sea un mínimo, un máximo o ninguno de los dos depende de cómo se curva
la superficie al separarse de su plano tangente, y la curvatura se mide con
segundas derivadas. Una función de $n$ variables tiene $n^2$ segundas derivadas
parciales,

<!--en:0c3bccd8-->
que reunimos en la matriz *hessiana*

<!--en:82a7531b-->
El elemento $(i, j)$ mide la rapidez con la que cambia la $j$-ésima pendiente al
desplazarnos a lo largo de la coordenada $x_i$. La hessiana también se denota
por $\nabla^2 f$, y cuando la función y el punto quedan claros por el contexto
escribimos $\mathbf{H}$.

<!--en:134409d4-->
Para la función log-sum-exp, escribamos $(x_1, x_2) = (x, y)$ y derivemos una
vez más los elementos de la función softmax $p_i = e^{x_i}/(e^{x_1}+e^{x_2})$.
Al aplicar la regla del cociente obtenemos
$\partial p_i/\partial x_j = p_i\delta_{ij} - p_ip_j$, donde $\delta_{ij}$ vale
$1$ si $i = j$ y $0$ en caso contrario. En forma matricial,

<!--en:75497027-->
Esta matriz de $2 \times 2$ tiene valor propio $0$ a lo largo de $(1, 1)$ y
valor propio $\tfrac49$ a lo largo de $(1, -1)$. El valor propio nulo coincide
con lo que ya vimos: a lo largo de la diagonal $(1, 1)$,
$f(x+t, y+t) = f(x, y) + t$ es completamente lineal y no tiene curvatura alguna. Volveremos a encontrar esta hessiana singular y semidefinida positiva
en el criterio de la segunda derivada.

<!--en:92ea69bb-->
Los $n^2$ elementos de una hessiana no son independientes. Siempre que $f$ sea
dos veces diferenciable con continuidad, el orden de derivación no importa y la
hessiana es simétrica, un resultado clásico conocido como el teorema de
Clairaut-Schwarz :cite:`Rudin.1976`. Esta simetría resulta fundamental:
garantiza valores propios reales y vectores propios ortogonales mediante el
teorema espectral (:numref:`sec_mdl-eigendecompositions`), lo que hace posible el
criterio de la segunda derivada.

<!--en:103ee04b-->
**Proposición (simetría de la hessiana; Clairaut-Schwarz).** *Supongamos que las
primeras derivadas parciales de $f$ y las derivadas parciales mixtas
$\frac{\partial^2 f}{\partial x_i \partial x_j}$ y
$\frac{\partial^2 f}{\partial x_j \partial x_i}$ existen cerca de $\mathbf{x}$, y
que las parciales mixtas son continuas en $\mathbf{x}$. Entonces*

<!--en:ee15da65-->
*Cuando esto se cumple para todos $i, j$, la hessiana es simétrica:
$\mathbf{H}_f = \mathbf{H}_f^\top$.*

<!--en:e3e96e43-->
**Demostración.** La idea consiste en obtener ambas derivadas parciales mixtas
como límites de la *misma* cantidad, la segunda diferencia simétrica

<!--en:c6a7b59c-->
que permanece visiblemente inalterada al intercambiar $i$ y $j$. Nuestro
objetivo es expresar $\Delta_h$ como una parcial mixta evaluada en un punto
cercano. Definimos la función de una variable
$\varphi(t) = f(\mathbf{x}+t\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+t\mathbf{e}_i)$,
de modo que $h^2\Delta_h = \varphi(h)-\varphi(0)$. Al aplicar el teorema del
valor medio (:numref:`sec_mdl-mvt`) dos veces, primero a $\varphi$ y luego a lo
largo de $x_j$ a la diferencia de primeras derivadas parciales dentro de
$\varphi'$, obtenemos dos números $\tau$ y $\sigma$ entre $0$ y $h$ tales que

<!--en:272b6d9c-->
Así,
$\Delta_h = \frac{\partial^2 f}{\partial x_j \partial x_i}(\boldsymbol{\xi}_h)$
en un punto $\boldsymbol{\xi}_h$ situado dentro del cuadrado con vértices
$\mathbf{x}$ y $\mathbf{x} + h\mathbf{e}_i + h\mathbf{e}_j$, a una distancia de
como máximo $\sqrt{2}\,|h|$ de $\mathbf{x}$. Al intercambiar los papeles
de $i$ y $j$, $\Delta_h$ no cambia y resulta
$\Delta_h = \frac{\partial^2 f}{\partial x_i \partial x_j}(\boldsymbol{\xi}'_h)$
en otro punto del mismo cuadrado. Al hacer $h \to 0$, la continuidad de las
parciales mixtas en $\mathbf{x}$ lleva ambas expresiones a las dos parciales
mixtas en $\mathbf{x}$. Como coinciden para todo $h$, sus límites también deben
coincidir. $\blacksquare$

<!--en:11f2dc33-->
La hipótesis de continuidad es estrictamente necesaria: existen funciones cuyas
derivadas parciales mixtas existen en todo punto, pero no son continuas en el
origen, donde discrepan.

<!--en:1dff931d-->
### Aproximación de Taylor de segundo orden

<!--en:c69bc4fe-->
Así como el gradiente proporciona la mejor aproximación lineal de $f$, la
hessiana proporciona la mejor aproximación *cuadrática*. Para ver de dónde
proceden los coeficientes, conviene leerlos primero en una función cuadrática
exacta. Tomemos
$f(x_1, x_2) = a + b_1x_1 + b_2x_2 + c_{11}x_1^{2} + c_{12}x_1x_2 + c_{22}x_2^{2}$.
Al evaluar su valor, su gradiente y su hessiana (:eqref:`eq_mdl-hess_def`) en el
origen obtenemos

<!--en:07fb403d-->
y al reunir estas piezas recuperamos el polinomio con exactitud:
$f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}_f(\mathbf{0})\, \mathbf{x}$.
El factor $\tfrac12$ cancela el factor $2$ que aparece al derivar un cuadrado.

<!--en:16751e39-->
Para una función general $f$, esta cuadrática deja de ser exacta, pero
restringir $f$ a un segmento de recta muestra cuál es su exactitud. Supongamos
que $f$ es dos veces diferenciable con continuidad cerca del segmento que une
$\mathbf{x}_0$ con $\mathbf{x}$. Escribamos el desplazamiento como
$\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}_0$ y consideremos el corte de una
variable $\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$. Según el modelo
lineal (:eqref:`eq_mdl-nabla_use`), su primera derivada es
$\varphi'(t) = \sum_i \frac{\partial f}{\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i$.
Como cada derivada parcial de esta suma es a su vez diferenciable, al aplicar el
mismo paso una vez más obtenemos la segunda derivada:
$\varphi''(t) = \sum_{i,j} \delta_j\frac{\partial^2 f}{\partial x_j\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i = \boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}_0 + t\boldsymbol{\delta})\,\boldsymbol{\delta}$.

<!--en:ef94d952-->
Aplicamos ahora a $\varphi$, entre $0$ y $1$, el teorema de Taylor de grado uno
en una variable con resto de Lagrange (:numref:`subsec_mdl-taylor-series`):
existe algún $\tau \in (0, 1)$ tal que
$\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$. Al volver a
escribirlo en función de $f$ obtenemos

<!--en:a0630ce3-->
Esta identidad es exacta, al precio de evaluar la hessiana en un punto
intermedio desconocido $\boldsymbol{\xi}$ del segmento en lugar de hacerlo en
$\mathbf{x}_0$. Como las segundas derivadas parciales son continuas, sustituir
$\mathbf{H}_f(\boldsymbol{\xi})$ por $\mathbf{H}_f(\mathbf{x}_0)$ modifica el
término cuadrático como máximo en
$\tfrac12\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}_f(\mathbf{x}_0)\|\,\|\boldsymbol{\delta}\|^2 = o(\|\boldsymbol{\delta}\|^2)$.
De aquí se obtiene la *aproximación de Taylor de segundo orden*:

<!--en:e7499c49-->
Este modelo cuadrático solo se desvía de $f$ por un error que se anula más
rápido que el cuadrado del tamaño de paso, y es la única cuadrática con esa
propiedad. Siempre que $f$ tenga tres derivadas continuas, el error es de tercer
orden respecto al paso.

<!--en:90c65b03-->
A lo largo de cualquier dirección $\mathbf{v}$, un paso $t\mathbf{v}$ produce un
término cuadrático igual a $\tfrac{t^2}{2}\mathbf{v}^\top\mathbf{H}\mathbf{v}$.
El número
$\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}_0 + t\mathbf{v})\big|_{t=0}$
es la *segunda derivada direccional*: mide la curvatura del corte de $f$ a lo
largo de $\mathbf{v}$.

<!--en:7e6611aa-->
Ahora podemos explicar la brecha que dejó el modelo lineal en la primera celda
de código. Para el paso $\boldsymbol{\epsilon} = (0.01, -0.03)$ desde
$(0, \log 2)$, la hessiana (:eqref:`eq_mdl-lse-hessian`) predice una corrección de
segundo orden de
$\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon_1 - \epsilon_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$,
que coincide estrechamente con la brecha medida de $1.786 \times 10^{-4}$.
Comprobemos en código tanto los valores propios de $\mathbf{H}$ como las brechas
predichas.

<!--en:8acdc02d-->
Tanto la matriz como sus valores propios, $0$ y $\tfrac49$, coinciden con la
:eqref:`eq_mdl-lse-hessian`. Las brechas predichas de $1.7778 \times 10^{-4}$ y
$1.7778 \times 10^{-6}$ concuerdan con los valores medidos de
$1.786 \times 10^{-4}$ y $1.779 \times 10^{-6}$ en dos o tres cifras
significativas. El diminuto residuo de aproximadamente $10^{-6}$ en la primera
brecha proviene del término de tercer orden; cuando el paso se reduce en un
factor de diez, ese residuo cae aproximadamente mil veces y desaparece por
debajo de los dígitos mostrados.

<!--en:bb925f99-->
En el ejemplo de log-sum-exp, una dirección era completamente plana. Veamos
ahora una función que se curva en ambas direcciones:
$\psi(x, y) = xe^{-x^2-y^2}$ en el punto base $\mathbf{x}_0 = (-1, 0)$. A partir
de las derivadas parciales que calculamos antes, $\psi(-1, 0) = -e^{-1}$ y
$\nabla \psi(-1, 0) = (-e^{-1}, 0)$, y al derivar una vez más obtenemos
$\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$. Al sustituir estos valores en la
:eqref:`eq_mdl-second_taylor` resulta el modelo cuadrático
$q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$. Como muestra la
:numref:`fig_mdl-taylor-quadratic`, la superficie y su aproximación cuadrática
son casi indistinguibles cerca de $(-1, 0)$ y se separan a mayor distancia.

<!--en:6b6b4742-->
![La superficie $z = xe^{-x^2-y^2}$ (azul) y su cuadrática de Taylor de segundo orden en el punto base $(-1, 0)$ (naranja). Ambas coinciden allí en valor, pendiente y curvatura, por lo que son casi indistinguibles cerca del punto base y se separan más lejos.](../img/mdl-cal-taylor-quadratic.svg)

<!--en:c8a7b475-->
Si el error de este modelo cuadrático es realmente de tercer orden, duplicar el
tamaño de paso debería multiplicar la brecha aproximadamente por ocho. La
siguiente celda evalúa $\psi$ y $q$ con pasos de $d$ en cada coordenada desde
$(-1, 0)$ para comprobarlo.

<!--en:db07343c-->
Como cabía esperar, la brecha se anula en el punto base, y duplicar el paso de
$0.05$ a $0.1$ la multiplica por algo menos de ocho (de $0.000119$ a
$0.000921$), lo que concuerda con un resto de tercer orden. Ajustar esta
cuadrática local y saltar directamente a *su* mínimo en cada paso constituye el
método de Newton, que introdujimos en una variable en la
:numref:`subsec_mdl-newton` y desarrollamos como optimizador multivariable en la
:numref:`subsec_gd-newton`.

<!--en:9c91f467-->
### Criterio de la segunda derivada

<!--en:dc9e1acd-->
En un punto crítico $\mathbf{x}_0$, el término lineal de la
:eqref:`eq_mdl-second_taylor` desaparece. Por tanto, cerca de $\mathbf{x}_0$ la
función se comporta como su término cuadrático salvo un error de
$o(\|\mathbf{x} - \mathbf{x}_0\|^2)$; así, que $f$ aumente o disminuya al
alejarnos en una dirección $\mathbf{v}$ viene determinado por el signo de
$\mathbf{v}^\top\mathbf{H}\mathbf{v}$, siempre que esa curvatura sea distinta de
cero.

<!--en:c8fc0703-->
Los valores propios de $\mathbf{H}$ organizan estos signos con claridad. Como
$\mathbf{H}$ es simétrica, el teorema espectral
(:numref:`sec_mdl-eigendecompositions`) garantiza una base ortonormal de vectores
propios $\mathbf{q}_i$ con valores propios reales $\lambda_i$. Al desarrollarla
en esta base, la forma cuadrática se convierte en una suma ponderada de
cuadrados:

<!--en:17c69ad4-->
A partir de esta fórmula podemos leer la geometría local de un vistazo. Si todos
los $\lambda_i > 0$, la curvatura es estrictamente positiva en todas las
direcciones y es al menos $\lambda_{\min}\|\mathbf{v}\|^2$. Si los valores
propios tienen signos mixtos, la superficie se curva hacia arriba a lo largo de
unos vectores propios y hacia abajo a lo largo de otros.

<!--en:d90e5c7f-->
**Proposición (condiciones de segundo orden).** *Sea $f$ dos veces diferenciable
con continuidad cerca de un punto crítico $\mathbf{x}_0$, y escribamos
$\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$.*

<!--en:e2a9cbcb-->
1. *Si $\mathbf{x}_0$ es un mínimo local, entonces $\mathbf{H} \succeq 0$ (todos
   los valores propios son $\ge 0$).*

<!--en:cb1fc083-->
2. *Si $\mathbf{H} \succ 0$ (todos los valores propios son $> 0$), entonces
   $\mathbf{x}_0$ es un mínimo local estricto.*

<!--en:6bd2b7a4-->
3. *Si $\mathbf{H}$ tiene valores propios de ambos signos, entonces
   $\mathbf{x}_0$ no es ni un mínimo local ni un máximo local, con independencia
   de que existan valores propios nulos: es un punto de silla.*

<!--en:c7980fe2-->
*Los enunciados correspondientes para máximos se obtienen aplicando la
proposición a $-f$. Cuando $\mathbf{H}$ es singular y semidefinida, no se aplica
ni el caso 2 ni el caso 3, y el criterio de la segunda derivada no es
concluyente.*

<!--en:e74fe08c-->
**Demostración.** (1) Supongamos, por el contrario, que
$\mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$ para alguna dirección $\mathbf{v}$. El
corte de una variable $\varphi(t) = f(\mathbf{x}_0 + t\mathbf{v})$ cumple
$\varphi'(0) = \nabla f(\mathbf{x}_0)\cdot\mathbf{v} = 0$ y
$\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$. Por el criterio de la
segunda derivada en una variable, $\varphi$ tiene un máximo local estricto en
$t = 0$, de modo que $f$ toma valores estrictamente menores que
$f(\mathbf{x}_0)$ arbitrariamente cerca de $\mathbf{x}_0$, lo que contradice la
hipótesis de que $\mathbf{x}_0$ es un mínimo local.

<!--en:268cc3ef-->
(2) Este paso requiere cuidado, porque debemos controlar el resto de manera
uniforme en todas las direcciones a la vez. Con la identidad exacta de Taylor y
$\nabla f(\mathbf{x}_0) = \mathbf{0}$, tenemos
$f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$
para algún $\boldsymbol{\xi}$ del segmento que va de $\mathbf{x}_0$ a
$\mathbf{x}_0 + \boldsymbol{\delta}$. Descomponemos la hessiana como
$\mathbf{H}_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$.
Por la :eqref:`eq_mdl-quadform-eig`, el término principal satisface
$\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda_{\min}\|\boldsymbol{\delta}\|^2$.
Por la continuidad de las segundas derivadas parciales,
$\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\| \le \tfrac12\lambda_{\min}$
para todo $\boldsymbol{\delta}$ suficientemente pequeño. Al combinar ambas cotas
obtenemos
$f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac12\bigl(\lambda_{\min} - \tfrac12\lambda_{\min}\bigr)\|\boldsymbol{\delta}\|^2 = \tfrac14\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$
para todo $\boldsymbol{\delta} \neq \mathbf{0}$ suficientemente pequeño.

<!--en:982c362b-->
(3) A lo largo de un vector propio con $\lambda > 0$, el corte $\varphi$ cumple
$\varphi'(0) = 0$ y $\varphi''(0) = \lambda > 0$, por lo que $f$ toma valores
estrictamente mayores que $f(\mathbf{x}_0)$ arbitrariamente cerca de
$\mathbf{x}_0$. A lo largo de un vector propio con $\lambda < 0$, toma valores
estrictamente menores. $\blacksquare$

<!--en:38887e85-->
De los tres enunciados, el segundo es el que conviene recordar y el único cuya
demostración exige verdadero trabajo. Observemos además que el caso no
concluyente no es una mera nota teórica al pie: a lo largo de un vector propio
con valor propio nulo, el modelo cuadrático es completamente plano y el
comportamiento queda en manos de los términos de orden superior. Por ejemplo,
$x^2 + y^4$ y $x^2 - y^4$ comparten la misma hessiana
$\operatorname{diag}(2, 0)$ en el origen, pero la primera tiene allí un mínimo
estricto mientras que la segunda tiene un punto de silla (el ejercicio
:exref:`ex_mdl-multivariable-calculus-flat` lleva este fenómeno aún más lejos).
La :numref:`fig_mdl-cal-second-derivative-test` ilustra los cuatro casos sobre
los modelos cuadráticos de nuestros ejemplos conductores.

<!--en:c2d40d5c-->
![Curvas de nivel del modelo cuadrático $\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ (gris), direcciones de sus vectores propios con sus valores propios (trazo discontinuo) y flechas de descenso $-\mathbf{H}\mathbf{v}$ (rojo). (a) $\mathbf{H}\succ 0$: un mínimo, todas las flechas de descenso apuntan hacia adentro. (b) $\mathbf{H}\prec 0$: un máximo. (c) Indefinida: un punto de silla; el descenso entra a lo largo de un vector propio y sale a lo largo del otro. (d) Singular y semidefinida: el modelo cuadrático es plano a lo largo del vector propio nulo, y el segundo orden no es concluyente.](../img/mdl-cal-second-derivative-test.svg)

<!--en:70d2d1a3-->
En la :numref:`fig_mdl-cal-second-derivative-test`, el panel (a) muestra la
hessiana de $\psi$ en $(-1/\sqrt{2}, 0)$, que equivale a
$e^{-1/2}\operatorname{diag}(2\sqrt{2}, \sqrt{2})$, mientras que el panel (b)
muestra su opuesta en $(+1/\sqrt{2}, 0)$. El panel (c) corresponde al origen de
$x^4 + y^4 - 4xy$, cuya hessiana es
$\left(\begin{smallmatrix} 0 & -4 \\ -4 & 0 \end{smallmatrix}\right)$. El panel
(d) reutiliza la hessiana de log-sum-exp (:eqref:`eq_mdl-lse-hessian`) solo como
matriz de ejemplo: la función log-sum-exp no tiene ningún punto crítico porque
su gradiente, la función softmax, nunca se anula.

<!--en:668d5c21-->
¿Qué ocurre cuando implementamos numéricamente el criterio de la segunda
derivada y lo ejecutamos sobre una dirección plana? Una hessiana construida con
diferencias finitas casi nunca produce un valor propio exactamente igual a cero,
así que debemos elegir una tolerancia por debajo de la cual un valor propio se
considere nulo. En la siguiente celda, la diferencia mixta centrada `fxy` es la
segunda diferencia (:eqref:`eq_mdl-second-difference`) con paso $2h$ anclada en
$(x-h, y-h)$.

<!--en:b10167e7-->
En $(-1/\sqrt{2}, 0)$, los valores propios resultan ser $0.858$ y $1.716$ (en
concordancia con $\sqrt{2}e^{-1/2}$ y $2\sqrt{2}e^{-1/2}$), lo que confirma el
mínimo global hallado antes. En $(+1/\sqrt{2}, 0)$, ambos cambian de signo, lo
que confirma un máximo. En el origen de $x^4 + y^4 - 4xy$, los valores propios
son $\pm 4$, lo que da un punto de silla cuyas direcciones de ascenso y
descenso, $(1, -1)$ y $(1, 1)$, están rotadas respecto a los ejes coordenados.
El cuarto punto es el más instructivo. En el origen de $x^2 + y^4$, las
diferencias finitas devuelven $2h^2 = 2 \times 10^{-8}$ a lo largo de la
dirección plana; como este valor queda por debajo de nuestra tolerancia, el
programa indica con acierto «inconclusive» (no concluyente), aunque el origen es
un mínimo estricto. La información de segundo orden no puede ver el crecimiento
cuártico, y solo la tolerancia evita que la prueba numérica afirme lo contrario.

<!--en:f99c801e-->
### Puntos de silla en alta dimensión

<!--en:fd6c0cb3-->
En $n$ dimensiones, un mínimo local requiere que los $n$ valores propios de la
hessiana sean no negativos, y un mínimo no degenerado requiere que los $n$ sean
estrictamente positivos. Si los signos de los valores propios en un punto
crítico aleatorio se comportaran como lanzamientos independientes de una moneda,
los $n$ resultarían positivos con probabilidad $2^{-n}$, una cantidad ya
ínfima cuando $n$ es grande.

<!--en:f6774257-->
Sorprendentemente, esta heurística de la moneda en realidad *sobrestima* la
probabilidad de hallar un mínimo. Consideremos matrices simétricas aleatorias
del conjunto ortogonal gaussiano, cuyos elementos diagonales tienen el doble de
varianza que los elementos fuera de la diagonal. Incluso para $n = 2$, la
probabilidad exacta de que ambos valores propios sean positivos es
$(1 - 1/\sqrt{2})/2 \approx 0.146$ en lugar de $0.25$ (ejercicio
:exref:`ex_mdl-multivariable-calculus-random-hessians`). Para $n$ grande, la
probabilidad decae mucho más rápido que una exponencial, como
$\exp\bigl(-\tfrac{\ln 3}{4}n^2\bigr)$ :cite:`Dean.Majumdar.2006`, porque los
valores propios de una matriz simétrica aleatoria se repelen entre sí y casi
nunca se agrupan a un solo lado del cero.

<!--en:f3f27090-->
Así pues, en paisajes aleatorios de alta dimensión, los puntos críticos con
valores típicos (altos) de la función son abrumadoramente puntos de silla. Solo
en valores bajos de la función la hessiana se desplaza hacia valores propios
positivos para que comiencen a dominar los mínimos :cite:`Bray.Dean.2007`. Las
redes neuronales muestran el mismo comportamiento: cuando el método de Newton
localiza puntos críticos en la superficie de la función de pérdida de redes
pequeñas, los puntos críticos de pérdida alta son puntos de silla
:cite:`Dauphin.Pascanu.Gulcehre.ea.2014`. En la práctica, cuando un optimizador
se estanca en una pérdida alta, un mal mínimo local es la explicación menos
probable. El optimizador puede estar demorándose cerca de un punto de silla o,
con mayor frecuencia aún, atravesando una región mal condicionada donde el
gradiente no es pequeño en absoluto.

<!--en:74573f56-->
## Optimización con restricciones y multiplicadores de Lagrange

<!--en:92f59f8e-->
Hasta ahora, las variables podían desplazarse en cualquier dirección. En cambio, muchos problemas de aprendizaje automático restringen los parámetros a una superficie: pesos normalizados a longitud unitaria, probabilidades obligadas a sumar uno o el punto de una curva más cercano al origen. En todos estos casos queremos minimizar $f(\mathbf{x})$ sujeto a una restricción $g(\mathbf{x}) = c$. La condición sin restricciones $\nabla f = \mathbf{0}$ deja de cumplirse, ya que en el mejor punto factible $\nabla f$ no tiene por qué anularse; basta con que no produzca ninguna disminución de primer orden a lo largo de los desplazamientos que permanecen en la superficie de restricción. Lo notable es que la condición que sustituye a $\nabla f = \mathbf{0}$ se deduce directamente de la geometría de los conjuntos de nivel, sin necesidad de segundas derivadas.

<!--en:20b5305b-->
Supongamos que $f$ y $g$ son diferenciables. En un punto factible, los desplazamientos infinitesimales admisibles son las direcciones $\mathbf{v}$ tangentes a la superficie de restricción $\{g = c\}$. En un minimizador local con restricciones $\mathbf{x}^\star$, ningún desplazamiento admisible puede disminuir $f$ a primer orden, de modo que $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$ para toda dirección tangente $\mathbf{v}$. Como $-\mathbf{v}$ también es tangente, debe cumplirse la igualdad: $\nabla f(\mathbf{x}^\star)$ es ortogonal a toda dirección tangente. Por la proposición sobre conjuntos de nivel, $\nabla g(\mathbf{x}^\star)$ también es ortogonal a toda dirección tangente, lo que obliga a ambos gradientes a alinearse.

<!--en:af1fec9d-->
**Proposición (condición de Lagrange).** *Sea $\mathbf{x}^\star$ un minimizador local de $f$ en $\{\mathbf{x} : g(\mathbf{x}) = c\}$. Supongamos que $f$ es diferenciable en $\mathbf{x}^\star$, que $g$ es continuamente diferenciable cerca de $\mathbf{x}^\star$ y que $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$. Entonces existe un escalar $\mu$, llamado multiplicador de Lagrange, tal que*

<!--en:f5ce028e-->
**Demostración.** La demostración se apoya en un hecho geométrico sobre el conjunto de restricción. Bajo las dos últimas hipótesis, $\{g = c\}$ es una superficie suave cerca de $\mathbf{x}^\star$, y todo vector $\mathbf{v}$ que satisface $\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ es la velocidad $\boldsymbol{\gamma}'(0)$ de una curva diferenciable $\boldsymbol{\gamma}$ contenida en $\{g = c\}$ con $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$ :cite:`Rudin.1976`. A lo largo de tal curva, la función de una variable $t \mapsto f(\boldsymbol{\gamma}(t))$ tiene un mínimo local en $t = 0$, por lo que su derivada allí debe anularse. Al igual que en la demostración sobre conjuntos de nivel, esa derivada es igual a $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star)$. En consecuencia, $\nabla f(\mathbf{x}^\star)$ es ortogonal a todo el hiperplano de vectores $\mathbf{v}$ ortogonales a $\nabla g(\mathbf{x}^\star)$. Los únicos vectores ortogonales a ese hiperplano son los múltiplos escalares de $\nabla g(\mathbf{x}^\star)$, de modo que $\nabla f(\mathbf{x}^\star) = \mu\nabla g(\mathbf{x}^\star)$. $\blacksquare$

<!--en:2568b0a5-->
Geométricamente, en un óptimo con restricciones los gradientes de $f$ y $g$ son paralelos, lo que significa que el conjunto de nivel de $f$ que pasa por $\mathbf{x}^\star$ es tangente a la superficie de restricción. Algebraicamente, al combinar las $n$ ecuaciones de la :eqref:`eq_mdl-lagrange-condition` con la restricción $g(\mathbf{x}) = c$, se obtienen $n + 1$ ecuaciones con las $n + 1$ incógnitas $\mathbf{x}$ y $\mu$.

<!--en:6f721060-->
Como ejemplo concreto, hallemos los puntos de la hipérbola $xy = 1$ más cercanos al origen: queremos minimizar $f(x, y) = x^2 + y^2$ sujeto a $g(x, y) = xy = 1$. Los gradientes son $\nabla f = (2x, 2y)$ y $\nabla g = (y, x)$, y se cumple $\nabla g \neq \mathbf{0}$ en toda la hipérbola. La condición de Lagrange da $2x = \mu y$ y $2y = \mu x$. Al sustituir la segunda ecuación en la primera se obtiene $4x = \mu^2 x$, es decir, $x(4 - \mu^2) = 0$. Como $x = 0$ es imposible sobre $xy = 1$, debe cumplirse $\mu = \pm 2$. Elegir $\mu = -2$ impone $y = -x$ y, por tanto, $xy = -x^2 = 1$, que no tiene solución real. Queda entonces $\mu = 2$ y $x = y$, lo que produce los dos candidatos $(1, 1)$ y $(-1, -1)$, ambos con $f = 2$. Dado que $f = x^2 + 1/x^2$ crece sin cota cuando $x \to 0$ o $|x| \to \infty$ en cada rama, existe un mínimo global, de modo que estos dos puntos son efectivamente los más cercanos. En $(1, 1)$, la circunferencia $x^2 + y^2 = 2$ toca tangencialmente la hipérbola y $\nabla f = (2, 2) = 2\,\nabla g$ (:numref:`fig_mdl-lagrange-tangency`).

<!--en:4fce73a6-->
![El punto de $xy = 1$ más cercano al origen. En $(1, 1)$ la circunferencia $x^2+y^2=2$ es tangente a la hipérbola y $\nabla f = (2,2) = 2\nabla g$, por lo que $\mu = 2$; la solución simétrica $(-1,-1)$ queda fuera del recuadro. En un punto factible que no es óptimo los dos gradientes apuntan en direcciones distintas, y $\nabla f$ conserva una componente a lo largo de la restricción.](../img/mdl-cal-lagrange-tangency.svg)

<!--en:a8a6a271-->
La hipérbola facilita representar la geometría, pero la misma herramienta nos devuelve directamente al ejemplo conductor. Consideremos maximizar $\mathbf{z}\cdot\mathbf{p} - \sum_i p_i\log p_i$ sobre los vectores de probabilidad $\mathbf{p}$ sujetos a $\sum_i p_i = 1$. Al escribir la condición de Lagrange se obtiene $z_i - \log p_i - 1 = \mu$ para cada coordenada $i$, lo que implica $p_i \propto e^{z_i}$. La distribución óptima es, por tanto, la distribución softmax, y el valor máximo alcanzado es la función log-sum-exp (:numref:`sec_mdl-lagrangian-duality`).

<!--en:d64b21bc-->
La hipótesis de regularidad $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ no puede omitirse: sin ella, puede no existir ningún multiplicador de Lagrange (el ejercicio :exref:`ex_mdl-multivariable-calculus-rayleigh` ofrece un contraejemplo claro). Más adelante, la :numref:`sec_mdl-constrained-optimization-duality` extiende esta condición a restricciones de desigualdad mediante las condiciones KKT, y la :numref:`sec_mdl-lagrangian-duality` desarrolla el problema dual.

<!--en:f272a6fc-->
Todos los resultados de esta sección dieron por conocido el gradiente. Para una fórmula de dos variables en una pizarra, calcularlo a mano resulta inmediato. Para una red neuronal con un millón de pesos, obtener el gradiente de manera eficiente es la parte difícil.

<!--en:30ac03ff-->
## Resumen

<!--en:c5a25a9a-->
Una función diferenciable varía, a primer orden, según el producto escalar del paso con su gradiente; el mero hecho de tener derivadas parciales no lo garantiza. Geométricamente, el gradiente negativo apunta en la dirección de descenso más pronunciado y el gradiente es normal a todo conjunto de nivel. Un orden más arriba, la hessiana simétrica define la aproximación cuadrática local: en un punto crítico, los signos de sus valores propios distinguen mínimos, máximos y puntos de silla, mientras que una hessiana singular y semidefinida hace que el criterio no sea concluyente. Cuando las variables se restringen a una superficie de restricción $g(\mathbf{x}) = c$, la geometría de los conjuntos de nivel sustituye $\nabla f = \mathbf{0}$ por la condición de Lagrange $\nabla f = \mu\nabla g$.

<!--en:2294243a-->
## Ejercicios

<!--en:9541909e-->
1. **Derivadas direccionales sin gradiente.** Sea $f(x, y) = x^2 y / (x^2 + y^2)$ para $(x, y) \neq (0, 0)$ y $f(0, 0) = 0$.
    1. Demuestre que $f$ es continua en el origen.
    1. Calcule las dos derivadas parciales de $f$ en el origen y la derivada direccional allí a lo largo de todo vector unitario $\mathbf{u} = [\cos\theta, \sin\theta]^\top$.
    1. Demuestre que ningún vector $\mathbf{g}$ produce estas derivadas direccionales como $\mathbf{u}\cdot\mathbf{g}$, de modo que $f$ no es diferenciable en el origen. ¿Qué hipótesis de la condición suficiente de diferenciabilidad de la :numref:`subsec_mdl-gradient` falla? ¿Qué muestra esta función que no muestra el contraejemplo $2xy/(x^2+y^2)$ de esa subsección?
   :exlabel:`ex_mdl-multivariable-calculus-no-gradient`

<!--en:472b9572-->
1. **Gradientes de un cuenco alargado.** Sea $f(x, y) = x^2 + \kappa y^2$ con $\kappa \ge 1$. Su minimizador es el origen, y $\kappa$ mide cuánto más intensamente se curva $f$ a lo largo de $y$ que a lo largo de $x$.
    1. Halle una dirección tangente a la curva de nivel de $f$ que pasa por $(1, 1)$, compruebe que es ortogonal a $\nabla f(1, 1)$ y calcule el ángulo entre $-\nabla f(1, 1)$ y la dirección $-[1, 1]^\top$ que va de $(1, 1)$ al minimizador. ¿En qué puntos $(x, y) \neq (0, 0)$ apunta el gradiente negativo hacia el minimizador?
    1. Halle el menor valor del coseno de este ángulo sobre todos los puntos $(x, y) \neq (0, 0)$ y los puntos donde se alcanza. (Sugerencia: haga $\rho = y/x$ y minimice respecto a $\rho$). Evalúelo para $\kappa = 10$. ¿Qué implica este resultado para un paso de descenso de gradiente sobre una pérdida de este tipo a medida que $\kappa$ crece?

<!--en:01af43f9-->
1. **Direcciones planas.**
    1. Dé tres funciones de $(x, y)$ que tengan un punto crítico en el origen con hessiana $\operatorname{diag}(2, 0)$ allí: una con un mínimo local estricto, una con un mínimo local no estricto y una sin mínimo local.
    1. La función $f(x, y) = (x - y^2)(x - 2y^2)$ también tiene hessiana $\operatorname{diag}(2, 0)$ en el origen. Demuestre que su restricción a toda recta que pasa por el origen tiene un mínimo local estricto allí. Esboce la región del plano donde $f < 0$ y demuestre que, sin embargo, el origen no es un mínimo local de $f$. ¿Qué implica esto al analizar un punto crítico probando la pérdida a lo largo de unas pocas direcciones?
    1. La *silla de mono* $f(x, y) = x^3 - 3xy^2$ tiene un punto crítico en el origen. Calcule su hessiana allí, escriba $f$ en coordenadas polares y halle las direcciones a lo largo de las cuales $f$ disminuye. ¿Cómo escala $\|\nabla f\|$ con la distancia al origen en comparación con el punto de silla $x^2 - y^2$? ¿Qué implica esto para el descenso de gradiente iniciado cerca de cada uno de estos dos puntos de silla?
   :exlabel:`ex_mdl-multivariable-calculus-flat`

<!--en:31a5798a-->
1. [code] **Hessianas aleatorias.** ● Un mínimo local requiere que los $n$ valores propios de la hessiana sean no negativos, y uno no degenerado requiere que todos sean positivos; la heurística de lanzar una moneda de la sección sitúa esta última probabilidad en $2^{-n}$. Pruebe esta heurística con matrices simétricas aleatorias $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$, donde la matriz $\mathbf{G}$ de $n \times n$ tiene elementos normales estándar independientes.
    1. Para $n = 2$, demuestre que $s = (a_{11} + a_{22})/2$, $d = (a_{11} - a_{22})/2$ y $a_{12}$ son variables normales estándar independientes, y que $\mathbf{A} \succ 0$ exactamente cuando $s > \sqrt{d^2 + a_{12}^2}$. Use la simetría rotacional de la distribución normal estándar en tres dimensiones para calcular $P(\mathbf{A} \succ 0)$ de forma exacta y compárela con $2^{-2}$.
    1. Estime $P(\mathbf{A} \succ 0)$ mediante Monte Carlo para $n = 1, \ldots, 6$, con $10^6$ realizaciones aleatorias para $n \le 5$ y $10^7$ realizaciones, generadas por lotes, para $n = 6$. Represente $\log P$ frente a $n$ junto con $\log 2^{-n}$ y ajuste un polinomio cuadrático en $n$ a sus estimaciones. :citet:`Dean.Majumdar.2006` demuestran que $\log P \approx -\tfrac{\ln 3}{4} n^2$ para $n$ grande. Compare este coeficiente con el coeficiente cuadrático de su ajuste. ¿La heurística sobreestima o subestima la probabilidad de un mínimo, y qué propiedad de los valores propios ignora?
    1. Para $n$ grande, el menor valor propio de $\mathbf{A}$ se sitúa cerca de $-2\sqrt{n}$. Para $n = 5, 10, 20$, halle el desplazamiento $\beta$ para el cual la mitad de las matrices $\mathbf{A} + \beta\mathbf{I}$ son definidas positivas y compárelo con $2\sqrt{n}$. En los paisajes aleatorios de :citet:`Bray.Dean.2007`, la hessiana en un punto crítico se comporta como una matriz desplazada de este tipo, con un desplazamiento que crece a medida que disminuye el valor de la función aleatoria en el punto crítico. ¿Qué sugiere su resultado sobre los puntos críticos de pérdida baja?
   :exlabel:`ex_mdl-multivariable-calculus-random-hessians`

<!--en:c1f37814-->
1. [extended] **Puntos de silla de una red lineal.** ●● Sea $\mathbf{A}$ una matriz simétrica de $n \times n$ con valores propios $\lambda_1 > \lambda_2 > \cdots > \lambda_n > 0$ y vectores propios ortonormales $\mathbf{q}_1, \ldots, \mathbf{q}_n$. Una red lineal con una unidad oculta, pesos de entrada $\mathbf{v}$ y pesos de salida $\mathbf{u}$ lleva $\mathbf{x}$ a $\mathbf{u}\mathbf{v}^\top\mathbf{x}$. Entrenada con entradas blanqueadas ($\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$) y valores objetivo $\mathbf{A}\mathbf{x}$, la mitad de su error cuadrático esperado es

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\|_F^2.$$

   :citet:`Baldi.Hornik.1989` demostraron que los mínimos locales de estas redes lineales son globales. Este problema deduce el conjunto completo de puntos críticos y lo compara con la relación entre pérdida e índice que :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` midieron para redes no lineales; el *índice* de un punto crítico es la fracción de valores propios negativos de su hessiana.
    1. Calcule $\nabla_{\mathbf{u}} \ell$ y $\nabla_{\mathbf{v}} \ell$. Demuestre que los puntos críticos son el origen y los puntos $\mathbf{u} = \alpha\mathbf{q}_i$, $\mathbf{v} = (\lambda_i / \alpha)\mathbf{q}_i$ con $\alpha \neq 0$, y calcule $\ell$ en cada uno de ellos.
    1. Calcule los valores propios de la hessiana de $2n \times 2n$ en el punto equilibrado $\mathbf{u} = \mathbf{v} = \sqrt{\lambda_i}\,\mathbf{q}_i$ y en el origen. (En la base de vectores propios, la hessiana se descompone en bloques de $2 \times 2$, uno por cada par de coordenadas a lo largo de $\mathbf{q}_j$ en $\mathbf{u}$ y en $\mathbf{v}$). ¿Cuántos valores propios son negativos en cada punto crítico? Explique el valor propio nulo mediante una simetría de $\ell$ y concluya que todo mínimo local es global.
    1. Tome $n = 4$, $(\lambda_1, \ldots, \lambda_4) = (4, 3, 2, 1)$ y una base ortonormal aleatoria de vectores propios. Ejecute el método de Newton desde muchos puntos iniciales aleatorios de distintas escalas y registre la pérdida y el índice de cada punto crítico al que llega. La hessiana es singular en todos los puntos críticos distintos del origen, por lo que debe calcular cada paso de Newton por mínimos cuadrados. Represente la pérdida frente al índice, como en la figura 1 de :citet:`Dauphin.Pascanu.Gulcehre.ea.2014`. ¿Con qué frecuencia termina el método de Newton en cada tipo de punto crítico, y dónde termina el descenso de gradiente a partir de inicializaciones aleatorias pequeñas?
    1. Sustituya $\mathbf{u}\mathbf{v}^\top$ por $\mathbf{U}\mathbf{V}^\top$ con dos unidades ocultas, de modo que $\mathbf{U}$ y $\mathbf{V}$ sean matrices de $4 \times 2$. Prediga los valores de pérdida de los puntos críticos a partir del análisis de rango uno y confírmelos con el método de Newton. ¿Cuántos valores propios nulos tiene la hessiana en los puntos críticos, y qué simetría los explica? ¿Es el índice una función monótona de la pérdida?

<!--en:477fa8f6-->
1. **Multiplicadores de Lagrange y el cociente de Rayleigh.** Sea $\mathbf{A}$ una matriz simétrica de $n \times n$. Maximice $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$ sujeto a $g(\mathbf{x}) = \|\mathbf{x}\|^2 = 1$.
    1. Escriba la condición de Lagrange y demuestre que se reduce a $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$: todo punto crítico con restricciones es un vector propio unitario y su multiplicador es el valor propio.
    1. Demuestre que $f(\mathbf{x}) = \mu$ en todo punto crítico con restricciones. ¿Por qué existe un máximo con restricciones? Concluya que el máximo es $\lambda_{\max}(\mathbf{A})$ y el mínimo es $\lambda_{\min}(\mathbf{A})$.
    1. Para $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right)$, halle los maximizadores y minimizadores junto con sus valores, y compruebe en un maximizador que el conjunto de nivel de $f$ que pasa por él es tangente a la circunferencia unitaria.
    1. ¿Qué hipótesis de la proposición de Lagrange satisface $g(\mathbf{x}) = \|\mathbf{x}\|^2$ en todos los puntos de la esfera unitaria? Ahora minimice la función lineal $\mathbf{c}^\top\mathbf{x}$, con $\mathbf{c} \neq \mathbf{0}$, sujeta a $\|\mathbf{x}\|^2 = 0$. ¿Cuál es el minimizador y por qué ningún multiplicador $\mu$ satisface $\nabla f = \mu\nabla g$ allí?
   :exlabel:`ex_mdl-multivariable-calculus-rayleigh`

<!--en:a8c7d176-->
[Discusiones](https://d2l.discourse.group/t/413)

<!--en:1ac47d7c-->
[Discusiones](https://d2l.discourse.group/t/1090)

<!--en:f7019250-->
[Discusiones](https://d2l.discourse.group/t/1091)

<!--en:f7019250-2-->
[Discusiones](https://d2l.discourse.group/t/1091)

<!--en:f2a77a06-->
Cálculo multivariable<br>**derivadas parciales · el gradiente · derivadas direccionales · conjuntos de nivel · la hessiana · puntos críticos · multiplicadores de Lagrange**

<!--en:deb05fe5-->
::: {.slide title="Desplazamientos conjuntos en millones de pesos"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:f565375c-->
- **De cortes a pasos conjuntos:** El descenso de gradiente actualiza los $N = 10^6$ pesos simultáneamente mediante $\boldsymbol{\epsilon} \in \mathbb{R}^N$.

<!--en:6b5f5e37-->
- **Un vector para las pendientes de primer orden:** El **gradiente** columna $\nabla_{\mathbf{w}}\ell$ predice cualquier pequeño desplazamiento conjunto mediante $\boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell$ y apunta en la dirección de máximo ascenso.

<!--en:720887e0-->
- **Una matriz para la curvatura de la superficie:** La **hessiana** simétrica $\mathbf{H}_\ell$ captura la curvatura direccional y distingue mínimos de puntos de silla.

<!--en:242317d8-->
::: {.slide title="Derivadas parciales y el ejemplo log-sum-exp"}

<!--en:965259cb-->
[Cortes coordenados]{.kicker}

<!--en:57a9f6f1-->
- **Derivada de un corte coordenado:** Fijar todas las coordenadas excepto $w_i$ define la derivada parcial $\partial\ell/\partial w_i$.

<!--en:cf40847b-->
- **Log-sum-exp $f(x, y) = \log(e^x + e^y)$:** $\frac{\partial f}{\partial x} = \frac{e^x}{e^x+e^y}$ y $\frac{\partial f}{\partial y} = \frac{e^y}{e^x+e^y}$ forman el vector de probabilidad $\mathbf{p} = \operatorname{softmax}(x, y)$.

<!--en:34153e63-->
- **En $(0, \log 2)$:** $f = \log 3$ y $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$.

<!--en:619a6ab1-->
::: {.slide title="Diferenciabilidad multivariable y el gradiente"}

<!--en:2e3fe40a-->
[Modelo lineal de primer orden]{.kicker}

<!--en:e28c9c4b-->
- **Diferenciabilidad multivariable:** $\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$.

<!--en:980d5a1e-->
- **Por qué las parciales fijan la transformación lineal:** Evaluar a lo largo de $\boldsymbol{\epsilon} = h\mathbf{e}_i$ impone $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$, de modo que $\Lambda(\boldsymbol{\epsilon}) = \sum_i \epsilon_i \frac{\partial\ell}{\partial w_i}$.

<!--en:0f527002-->
- **Predicción conjunta en $(0, \log 2)$:** El paso $\boldsymbol{\epsilon} = (0.01, -0.03)$ predice $\Delta f \approx \tfrac{1}{3}(0.01) + \tfrac{2}{3}(-0.03) = -0.01667$.

<!--en:2ed3f7f0-->
::: {.slide title="Por qué las derivadas parciales por sí solas no bastan"}

<!--en:2287b2d2-->
[Escollo de la diferenciabilidad]{.kicker}

<!--en:31485fc9-->
- **Cresta patológica $f(x, y) = \frac{2xy}{x^2+y^2}$ ($f(0,0)=0$):** Se anula idénticamente a lo largo de ambos ejes ($\partial_x f(0,0) = \partial_y f(0,0) = 0$), pero vale $1$ a lo largo de la diagonal $y = x \neq 0$.

<!--en:9897e685-->
- **Condición suficiente $C^1$:** Si todas las derivadas parciales existen en un entorno de $\mathbf{w}$ y son **continuas** en $\mathbf{w}$, se garantiza que $\ell$ es diferenciable en $\mathbf{w}$.

<!--en:041912a5-->
::: {.slide title="Comprobación empírica: el error lineal decae como O(‖ε‖²)"}

<!--en:1b718c47-->
[Verificación numérica]{.kicker}

<!--en:68524fd6-->
La diferenciabilidad solo garantiza que el error de la aproximación lineal es $o(\|\boldsymbol{\epsilon}\|)$, pero para funciones suaves como log-sum-exp, reducir el paso $\boldsymbol{\epsilon} = (0.01, -0.03)$ en un factor de diez reduce la diferencia en un factor de cien:

<!--en:6487f384-->
En $\|\boldsymbol{\epsilon}\| = 3.2 \times 10^{-2}$, el modelo lineal se desvía en $1.786 \times 10^{-4}$; reducir $\|\boldsymbol{\epsilon}\|$ en $10\times$ y $100\times$ baja la diferencia a $1.779 \times 10^{-6}$ y $1.778 \times 10^{-8}$, lo que muestra un decaimiento cuadrático $O(\|\boldsymbol{\epsilon}\|^2)$ del error.

<!--en:c81fbf5f-->
::: {.slide title="Derivadas direccionales: pendientes en cualquier dirección"}

<!--en:4d2b930e-->
[Proyecciones del gradiente]{.kicker}

<!--en:3328504c-->
- **Fórmula de la derivada direccional:** Para cualquier vector unitario $\mathbf{u}$ ($\|\mathbf{u}\|_2 = 1$), $D_{\mathbf{u}}\ell(\mathbf{w}) = \lim_{h \to 0}\frac{\ell(\mathbf{w}+h\mathbf{u})-\ell(\mathbf{w})}{h} = \mathbf{u}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w})$.

<!--en:47c9c10f-->
- **Tres direcciones en $(0, \log 2)$ con $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$:**
  - La dirección de desplazamiento $(1, 1)/\sqrt{2}$ da $+1/\sqrt{2} \approx +0.707$.
  - El máximo descenso $-(1, 2)/\sqrt{5}$ da $-\sqrt{5}/3 \approx -0.745$.
  - La tangente a la curva de nivel $(2, -1)/\sqrt{5}$ da $0$.

<!--en:2b09798f-->
::: {.slide title="Máximo descenso mediante Cauchy-Schwarz"}

<!--en:106df48d-->
[Optimización de primer orden]{.kicker}

<!--en:f33723a9-->
- **Cota de Cauchy-Schwarz para pendientes direccionales:** Para cualquier vector unitario $\mathbf{v}$ ($\|\mathbf{v}\|_2 = 1$),
  $$-\|\nabla \ell\|_2 \le \mathbf{v} \cdot \nabla \ell \le \|\nabla \ell\|_2$$

<!--en:c5c10359-->
- **Direcciones únicas de máxima pendiente:** La cota superior se alcanza únicamente en $\mathbf{v} = +\nabla \ell / \|\nabla \ell\|_2$ (máximo ascenso) y la inferior en $\mathbf{v} = -\nabla \ell / \|\nabla \ell\|_2$ (máximo descenso).

<!--en:650d5635-->
- **Dependencia de la norma (SGD frente a Adam):** Qué se entiende por «máximo descenso» depende de la norma que restringe el paso: bajo la restricción de caja $\ell_\infty$ dada por $\|\mathbf{v}\|_\infty \le 1$, el paso de máximo descenso es $-\operatorname{sign}(\nabla \ell)$ coordenada a coordenada, muy parecido a las actualizaciones normalizadas de Adam.

<!--en:180fe76d-->
::: {.slide title="Los gradientes son ortogonales a los conjuntos de nivel"}

<!--en:33e43f76-->
[Geometría de las curvas de nivel]{.kicker}

<!--en:a4a0c32b-->
- **Demostración mediante curvas de nivel:** Para cualquier curva $\boldsymbol{\gamma}(t)$ contenida en $\{\ell(\mathbf{x}) = c\}$ con $\boldsymbol{\gamma}(0) = \mathbf{x}$ y velocidad $\mathbf{v} = \boldsymbol{\gamma}'(0)$, derivar $\ell(\boldsymbol{\gamma}(t)) = c$ da $0 = \mathbf{v}\cdot\nabla\ell(\mathbf{x})$.

<!--en:5a4c17df-->
- **Comprobación de LSE en $(0, \log 2)$:** La curva de nivel $e^x + e^y = 3$ tiene tangente $\mathbf{v} = (e^y, -e^x) = (2, -1)$, ortogonal a $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$.

<!--en:ad11918a-->
::: {.slide title="Planos tangentes a superficies de pérdida"}

<!--en:d3267e4f-->
[Linealización de superficies]{.kicker}

<!--en:5c66016f-->
- **Gráfica de la aproximación lineal:** Suprimir el resto $o(\|\mathbf{x} - \mathbf{x}_0\|)$ en el desarrollo de primer orden define el **plano tangente** a la superficie $z = f(\mathbf{x})$ en $\mathbf{x}_0$:
  $$z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0)$$

<!--en:7fcb4898-->
- **Normal a la superficie 3D frente a normal a la curva de nivel 2D:** Reescribir el plano como $\nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$ muestra que $[\nabla f(\mathbf{x}_0), -1]^\top$ (o $[-\nabla f(\mathbf{x}_0), 1]^\top$) es normal al plano tangente en el espacio $(\mathbf{x}, z)$.

<!--en:fa432f02-->
- **Corte horizontal:** Proyectar esa normal 3D sobre el plano base elimina la componente $z$ y deja a $\nabla f(\mathbf{x}_0)$ normal a la curva de nivel.

<!--en:b49993f4-->
::: {.slide title="Puntos críticos y comprobación de existencia global"}

<!--en:1bcd4dc3-->
[Optimalidad de primer orden]{.kicker}

<!--en:753637cc-->
- **Puntos críticos ($\nabla f(\mathbf{x}_0) = \mathbf{0}$):** Para $\psi(x, y) = x e^{-x^2 - y^2}$, imponer $\nabla\psi = \mathbf{0}$ obliga a $y = 0$ y $x = \pm 1/\sqrt{2}$ ($\psi \approx \mp 0.4289$).

<!--en:20d50000-->
- **Por qué las comprobaciones globales son obligatorias:** $\nabla f = \mathbf{0}$ por sí solo no demuestra que exista un mínimo ($x^3$ en $0$).

<!--en:b841664c-->
- **Cota en un disco compacto:** Fuera de $R = 2$, $|\psi| \le 2e^{-4} < 0.04$, por lo que el teorema de los valores extremos certifica que $(-1/\sqrt{2}, 0)$ es el mínimo global.

<!--en:dad70a1a-->
::: {.slide title="La matriz hessiana y la curvatura de log-sum-exp"}

<!--en:c0496c30-->
[Segundas derivadas parciales]{.kicker}

<!--en:3e5b35a0-->
- **Elementos de la hessiana:** $[\mathbf{H}_f(\mathbf{x})]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x})$ mide cómo cambia la pendiente $j$ a lo largo del eje $i$.

<!--en:135dcc7e-->
- **Hessiana de log-sum-exp:** Derivar $p_i = e^{x_i}/\sum_k e^{x_k}$ da $\mathbf{H}_f(\mathbf{x}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$.

<!--en:b190d2df-->
- **Espectro en $(0, \log 2)$:** Valor propio $0$ a lo largo de $(1, 1)^\top$ (dirección de desplazamiento plana) y $\tfrac{4}{9}$ a lo largo de $(1, -1)^\top$.

<!--en:02a899d7-->
::: {.slide title="Simetría de la hessiana: teorema de Clairaut-Schwarz"}

<!--en:eb70e62e-->
[Parciales mixtas]{.kicker}

<!--en:4f61e472-->
- **Teorema de Clairaut-Schwarz:** Cuando las parciales mixtas $\partial^2_{ij}f$ y $\partial^2_{ji}f$ son continuas en $\mathbf{x}$, son iguales, por lo que $\mathbf{H}_f(\mathbf{x}) = \mathbf{H}_f(\mathbf{x})^\top$.

<!--en:e775a1aa-->
- **Demostración con segunda diferencia simétrica:** Ambos órdenes son límites del mismo cociente simétrico de cuatro esquinas $\Delta_h$ respecto a $i \leftrightarrow j$.

<!--en:57e24984-->
- **Ventaja del teorema espectral:** Toda hessiana $C^2$ tiene valores propios reales y una base ortonormal de vectores propios.

<!--en:eb0abae3-->
::: {.slide title="Desarrollo de Taylor multivariable de segundo orden"}

<!--en:88aa9790-->
[Aproximación cuadrática]{.kicker}

<!--en:3d4f3430-->
- **Reducción a un corte 1D ($\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$):** $\varphi'(t) = \nabla f\cdot\boldsymbol{\delta}$ y $\varphi''(t) = \boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$.

<!--en:82879b0a-->
- **Forma exacta de Lagrange:** $f(\mathbf{x}_0 + \boldsymbol{\delta}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$ para algún $\boldsymbol{\xi}$ en el segmento.

<!--en:8fe5c80c-->
- **Cuenco cuadrático local:** Reemplazar $\mathbf{H}_f(\boldsymbol{\xi})$ por $\mathbf{H}_f(\mathbf{x}_0)$ deja un resto $o(\|\boldsymbol{\delta}\|^2)$ ($O(\|\boldsymbol{\delta}\|^3)$ para $C^3$).

<!--en:9b515222-->
::: {.slide title="Predicción de la brecha del modelo lineal con la hessiana"}

<!--en:fc917b85-->
[Exactitud de segundo orden]{.kicker}

<!--en:63962d6f-->
Para log-sum-exp en $(0, \log 2)$ con paso $\boldsymbol{\epsilon} = (0.01, -0.03)$, el término cuadrático $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon} = \tfrac{1}{9}(\epsilon_1 - \epsilon_2)^2$ $= \tfrac{1}{9}(0.04)^2$ $\approx 1.7778 \times 10^{-4}$ predice la brecha medida de $1.786 \times 10^{-4}$ con dos cifras (con un error inferior al 0.5 %):

<!--en:0c325ce8-->
La diminuta diferencia residual ($\approx 8 \times 10^{-7}$) entre la brecha real y $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon}$ es el término de Taylor de tercer orden $O(\|\boldsymbol{\epsilon}\|^3)$, que disminuye mil veces cuando $\|\boldsymbol{\epsilon}\|$ se reduce diez veces.

<!--en:a055ef9d-->
::: {.slide title="Visualización de una superficie curva y su paraboloide de Taylor"}

<!--en:a5996e51-->
[Ajuste cuadrático en 3D]{.kicker}

<!--en:208711af-->
- **Modelo cuadrático de $\psi(x, y) = x e^{-x^2 - y^2}$ en $(-1, 0)$:** Con $\psi(-1, 0) = -e^{-1}$, $\nabla \psi(-1, 0) = (-e^{-1}, 0)^\top$ y $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$, la cuadrática de Taylor de segundo orden es:
  $$q(x, y) = e^{-1}\bigl(-1 - (x + 1) + (x + 1)^2 + y^2\bigr)$$

<!--en:e4142b94-->
- **Coincidencia geométrica:** Cerca de $(-1, 0)$, la superficie $z = \psi(x, y)$ (azul) y su paraboloide de Taylor $z = q(x, y)$ (naranja) coinciden en valor, gradiente y curvatura.

<!--en:568bfc03-->
::: {.slide title="Verificación del escalado cúbico del resto de Taylor"}

<!--en:8283c3dc-->
[Resto de tercer orden]{.kicker}

<!--en:06e1dc4b-->
Evaluar $\psi(x, y)$ y su aproximación cuadrática de segundo orden $q(x, y)$ en los pasos $(-1 + d, d)$ a partir de $(-1, 0)$ confirma que el resto escala como $O(d^3)$:

<!--en:e8bd4623-->
Duplicar el paso coordenado $d$ de $0.05$ a $0.10$ multiplica la brecha $|\psi - q|$ por casi $8 = 2^3$ ($0.000119 \to 0.000921$). Saltar directamente al minimizador de este modelo cuadrático local en cada paso constituye el método de Newton multivariable.

<!--en:2b9d7c63-->
::: {.slide title="Criterio de la segunda derivada mediante valores propios"}

<!--en:4115ea21-->
[Clasificación de puntos críticos]{.kicker}

<!--en:df1d8a8c-->
En un punto crítico $\nabla f(\mathbf{x}_0) = \mathbf{0}$, desarrollar $\mathbf{v}$ en la base de vectores propios ortonormal $\{(\lambda_i, \mathbf{q}_i)\}$ de la matriz hessiana simétrica $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ diagonaliza la forma cuadrática:

<!--en:b6fb7f74-->
**Proposición (condiciones de optimalidad de segundo orden en $\nabla f(\mathbf{x}_0) = \mathbf{0}$):**

<!--en:f1a17e96-->
1. **Condición necesaria para un mínimo local:** Si $\mathbf{x}_0$ es un mínimo local, entonces $\mathbf{H} \succeq 0$ (todos los $\lambda_i \ge 0$).

<!--en:5437e4c3-->
2. **Condición suficiente para un mínimo local estricto:** Si $\mathbf{H} \succ 0$ (todos los $\lambda_i > 0$), entonces para $\boldsymbol{\delta} \ne \mathbf{0}$ pequeño, $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac{1}{4}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$, por lo que $\mathbf{x}_0$ es un mínimo local estricto (y si $\mathbf{H} \prec 0$, un máximo local estricto).

<!--en:050c2b4f-->
3. **Punto de silla:** Si $\mathbf{H}$ tiene tanto valores propios estrictamente positivos como estrictamente negativos, $f$ crece a lo largo de los vectores propios positivos y decrece a lo largo de los negativos, por lo que $\mathbf{x}_0$ es un **punto de silla**.

<!--en:e1914550-->
::: {.slide title="Cuatro regímenes de curvatura en puntos críticos"}

<!--en:b8d63b39-->
[Clasificación geométrica]{.kicker}

<!--en:bf2979a1-->
- **(a) $\mathbf{H} \succ 0$ (mínimo local):** Todos los valores propios son positivos ($\psi$ en $(-1/\sqrt{2}, 0)$); las curvas de nivel son elipses y $-\mathbf{H}\mathbf{v}$ apunta hacia adentro.

<!--en:9688b44b-->
- **(b) $\mathbf{H} \prec 0$ (máximo local):** Todos los valores propios son negativos ($\psi$ en $(+1/\sqrt{2}, 0)$); la superficie se curva hacia abajo en todas las direcciones.

<!--en:cc85f50d-->
- **(c) $\mathbf{H}$ indefinida (punto de silla):** Signos mixtos ($\lambda = \pm 4$ en $x^4 + y^4 - 4xy$ en $\mathbf{0}$); las curvas de nivel hiperbólicas fluyen hacia adentro a lo largo de un eje y hacia afuera a lo largo del otro.

<!--en:92161b68-->
- **(d) $\mathbf{H}$ singular semidefinida (no concluyente):** El valor propio nulo deja el control en manos de los términos de orden superior ($x^2 + y^4$ es un mínimo y $x^2 - y^4$ es un punto de silla, aunque ambas tienen $\mathbf{H}(\mathbf{0}) = \operatorname{diag}(2, 0)$).

<!--en:2ab5fd70-->
::: {.slide title="Clasificación numérica y trampas de direcciones planas"}

<!--en:de9e7a8c-->
[Hessianas por diferencias finitas]{.kicker}

<!--en:c3d2a13b-->
Calcular una hessiana de $2 \times 2$ mediante segundas diferencias centradas y clasificar los puntos críticos según sus valores propios exige una tolerancia positiva `tol` para el cero, de modo que el error de truncamiento de las diferencias finitas en direcciones cuárticas planas no se confunda con curvatura real:

<!--en:27a54583-->
En el valle $x^2 + y^4$ en $(0, 0)$, la verdadera segunda derivada parcial $\partial_{yy} f(0, 0)$ es $0$, pero las diferencias finitas con paso $h = 10^{-4}$ devuelven $2h^2 = 2 \times 10^{-8} > 0$. Fijar `tol=1e-6` marca con acierto el criterio de segundo orden como **no concluyente**.

<!--en:22b609ce-->
::: {.slide title="Por qué dominan los puntos de silla en alta dimensión"}

<!--en:35911c1c-->
[Teoría de matrices aleatorias]{.kicker}

<!--en:4684577f-->
- **Repulsión de valores propios en hessianas aleatorias:** En $n$ dimensiones, un mínimo local requiere que los $n$ valores propios sean positivos. Para matrices simétricas aleatorias del conjunto GOE, $P(\mathbf{H} \succ 0) \sim \exp(-\frac{\ln 3}{4}n^2) \ll 2^{-n}$.

<!--en:2c53a462-->
- **Pérdida frente a índice (Dauphin et al., 2014):** Los puntos críticos de pérdida alta son abrumadoramente puntos de silla (alta proporción de $\lambda_i$ negativos), mientras que los mínimos locales se concentran cerca del nivel mínimo global de pérdida.

<!--en:4cd049ec-->
::: {.slide title="Optimización con restricciones y multiplicadores de Lagrange"}

<!--en:ef374ef9-->
[Superficies de restricción]{.kicker}

<!--en:3dc97455-->
- **Restricción de $\mathbf{x}$ a $\{g(\mathbf{x}) = c\}$:** En un óptimo local restringido $\mathbf{x}^\star$, cualquier desplazamiento $\mathbf{v}$ tangente a la superficie de restricción debe producir un cambio nulo de primer orden en $f$, por lo que $\mathbf{v} \cdot \nabla f(\mathbf{x}^\star) = 0$.

<!--en:289f71f3-->
- **Alineación de gradientes en la tangencia:** Como $\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$ es normal a la superficie de restricción, todo vector ortogonal a $\nabla g(\mathbf{x}^\star)$ es también ortogonal a $\nabla f(\mathbf{x}^\star)$, lo que impone la **condición de Lagrange**:
  $$\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$$

<!--en:319f81f9-->
- **Ejemplo resuelto ($\min x^2 + y^2$ sobre $xy = 1$):** $(2x, 2y) = \mu(y, x)$ con $xy = 1$ produce $\mu = 2$ y los puntos más cercanos $\pm(1, 1)$ a distancia al cuadrado $2$.

<!--en:ba3d41c5-->
::: {.slide title="Repaso de conceptos: cálculo multivariable"}

<!--en:b6d9a92f-->
[Repaso y práctica]{.kicker}

<!--en:2102d872-->
Comprobar la comprensión de las derivadas direccionales, los valores propios de la hessiana y los multiplicadores de Lagrange:

<!--en:f9c4ee5f-->
1. **Derivada direccional y conjuntos de nivel:** En $(0, \log 2)$, la función log-sum-exp tiene $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$. ¿Cuál es el valor máximo posible de la derivada direccional $D_{\mathbf{u}}f$ sobre todos los vectores unitarios $\mathbf{u}$, y a lo largo de qué vector unitario $\mathbf{u}$ se alcanza?

<!--en:44261c89-->
2. **Clasificación mediante la hessiana:** Si $\nabla f(\mathbf{x}_0) = \mathbf{0}$ y $\mathbf{H}_f(\mathbf{x}_0) = \begin{bmatrix} 1 & 3 \\ 3 & 1 \end{bmatrix}$, ¿es $\mathbf{x}_0$ un mínimo local, un máximo local o un punto de silla?

<!--en:37c65462-->
3. **Multiplicador de Lagrange para entropía máxima:** Maximizar $\mathbf{z} \cdot \mathbf{p} - \sum_i p_i \log p_i$ sujeto a $g(\mathbf{p}) = \sum_i p_i = 1$ da $z_i - \log p_i - 1 = \mu$. ¿Qué distribución de probabilidad $\mathbf{p}^\star$ resuelve esta ecuación?

<!--en:557b98b6-->
**Respuestas:**

<!--en:d4e69fb7-->
1. Por Cauchy-Schwarz, la derivada direccional máxima es $\|\nabla f\|_2 = \sqrt{(1/3)^2 + (2/3)^2} = \sqrt{5}/3 \approx 0.745$, y se alcanza a lo largo de $\mathbf{u} = \nabla f / \|\nabla f\|_2 = \frac{1}{\sqrt{5}}(1, 2)^\top$.

<!--en:a0acc007-->
2. $\mathbf{H}_f(\mathbf{x}_0)$ tiene traza $2$ y determinante $1 - 9 = -8 < 0$ (valores propios $\lambda_1 = 4 > 0$ a lo largo de $(1,1)^\top$ y $\lambda_2 = -2 < 0$ a lo largo de $(1,-1)^\top$). Como los valores propios tienen signos opuestos, $\mathbf{x}_0$ es un **punto de silla** a pesar de que los elementos diagonales son positivos.

<!--en:53acb240-->
3. Al resolver $z_i - \log p_i - 1 = \mu$ se obtiene $p_i = e^{z_i - 1 - \mu} \propto e^{z_i}$; normalizar para que $\sum_i p_i = 1$ produce la distribución **softmax** $p_i^\star = e^{z_i} / \sum_k e^{z_k}$.

<!--en:7555a790-->
::: {.slide title="Resumen: herramientas de cálculo multivariable"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:3eff081a-->
| Objeto matemático / regla | Fórmula y condición | Interpretación geométrica y en aprendizaje profundo |

<!--en:23f07d28-->
| **Modelo lineal multivariable** | $\ell(\mathbf{w}+\boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$ | Se cumple cuando las parciales son continuas ($C^1$); predice movimientos conjuntos de los pesos |

<!--en:1b16d638-->
| **Derivada direccional** | $D_{\mathbf{u}}\ell(\mathbf{w}) = \mathbf{u} \cdot \nabla_{\mathbf{w}}\ell(\mathbf{w})$ ($\|\mathbf{u}\|_2 = 1$) | Pendiente instantánea a lo largo del rayo $\mathbf{u}$; acotada en $[-\|\nabla\ell\|_2, +\|\nabla\ell\|_2]$ |

<!--en:68cf66de-->
| **Descenso más pronunciado y curvas de nivel** | $\mathbf{u}^\star = -\nabla\ell / \|\nabla\ell\|_2$; $\mathbf{v}_{\text{tangent}} \cdot \nabla\ell = 0$ | $-\nabla\ell$ apunta cuesta abajo, perpendicular a los conjuntos de nivel $\{\ell = c\}$ |

<!--en:5ccef131-->
| **Hessiana simétrica $\mathbf{H}_f$** | $[\mathbf{H}_f]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$ | Captura la curvatura de la superficie; para log-sum-exp, $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ |

<!--en:d9329394-->
| **Modelo de Taylor de segundo orden** | $f(\mathbf{x}_0+\boldsymbol{\delta}) \approx f(\mathbf{x}_0) + \nabla f\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$ | Paraboloide cuadrático local; explica la brecha $O(\|\boldsymbol{\delta}\|^2)$ del plano tangente |

<!--en:0045b466-->
| **Criterio de la segunda derivada** | $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \sum_i \lambda_i (\mathbf{q}_i^\top\mathbf{v})^2$ en $\nabla f(\mathbf{x}_0)=\mathbf{0}$ | $\lambda_i > 0 \Rightarrow$ mín. estricto; $\lambda_i < 0 \Rightarrow$ máx. estricto; signos mixtos $\Rightarrow$ punto de silla |

<!--en:5a5a07b6-->
| **Multiplicadores de Lagrange** | $\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$ sobre $g(\mathbf{x}) = c$ | El conjunto de nivel de $f$ es tangente a la superficie de restricción ($\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$) |
