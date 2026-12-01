<!--en:572c847e-->
# Dualidad

<!--en:e7119089-->
Cuando un solucionador iterativo deja de avanzar y notifica convergencia, queda
una pregunta natural: ¿es realmente óptimo el punto que devolvió? Para una
función convexa sin restricciones, un gradiente nulo zanja la cuestión de
inmediato (:numref:`sec_mdl-convexity`). Con restricciones, sin embargo, el
óptimo suele situarse en la frontera con un gradiente distinto de cero
(:numref:`sec_mdl-constrained-optimization-duality`), por lo que esa prueba
sencilla desaparece. Por ello, tanto los solucionadores numéricos como las
demostraciones matemáticas necesitan una herramienta distinta: una cota inferior
fiable del valor óptimo. En esta sección desarrollamos un método sistemático
para construir tales cotas y revelamos qué miden realmente los multiplicadores
de Lagrange de las condiciones KKT.

<!--en:52215460-->
Para ver la dificultad de forma concreta, volvamos al problema de recorte de la
:numref:`subsec_mdl-kkt-conditions`. Allí minimizamos la distancia cuadrática
$\tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ al punto objetivo
$\mathbf{x}_0 = (3, 4)$ sobre el disco unitario $\|\mathbf{x}\| \le 1$, y
obtuvimos el óptimo $\mathbf{x}^\star = (0.6, 0.8)$ con valor óptimo $8$. (Aquí
escribimos $\mathbf{x}_0$ en lugar de $\mathbf{y}$, y reservamos $\mathbf{y}$
para las etiquetas y, más adelante, para el argumento de la conjugada convexa).
Imaginemos ahora que un solucionador iterativo se detiene en
$\mathbf{x} = (0.55, 0.835)$. Este punto es factible, ya que
$\|\mathbf{x}\|^2 = 0.9997 \le 1$, y alcanza un valor del objetivo de $8.01$.
¿Cómo podemos saber si $8.01$ está cerca del óptimo o si algún otro punto del
disco alcanza $7$? El gradiente en el verdadero óptimo es $(-2.4, -3.2)$, muy
lejos de cero, y el disco contiene infinitos puntos, por lo que comprobarlos
uno por uno queda descartado.

<!--en:777003f0-->
La idea clave consiste en incorporar la restricción al objetivo. Sumamos al
objetivo un múltiplo no negativo $\lambda \ge 0$ de la función de restricción
$\tfrac12(\|\mathbf{x}\|^2 - 1)$. En todo punto factible este término añadido
es no positivo, de modo que minimizar el objetivo modificado sobre *todo*
$\mathbb{R}^2$ debe producir un valor no mayor que el óptimo con restricciones.
Cada elección de $\lambda \ge 0$ produce así una cota inferior mediante una
minimización sin restricciones, y $\lambda = 4$ da una cota de $8$, lo que
demuestra de inmediato que el valor $8.01$ del solucionador dista como máximo
$0.01$ del óptimo. Buscar la cota más ajustada de este tipo define un problema
de optimización asociado, el *problema dual*. Sorprendentemente, el problema
dual es siempre convexo, incluso cuando el problema original no lo es. En un
problema convexo con un punto estrictamente factible, su valor óptimo coincide
con el óptimo con restricciones, y sus multiplicadores óptimos indican con qué
rapidez mejora el valor óptimo cuando se relaja cada restricción.

<!--en:5ccb2b35-->
A continuación, usamos primero esta idea de acotación para demostrar la
optimalidad en el problema de recorte y enunciamos la *dualidad débil*, un
argumento de dos líneas válido para todo problema de optimización. Después
establecemos la *dualidad fuerte* para problemas convexos, cuya demostración
contiene el único paso geométrico sutil de la sección, e interpretamos los
multiplicadores óptimos como *precios sombra* (en inglés, shadow prices), lo
que conecta directamente el decaimiento de pesos con las restricciones de
norma. Tras presentar la *conjugada convexa* como una herramienta práctica para
calcular duales de problemas con restricciones lineales (que se puede leer por
encima en una primera lectura), desarrollamos tres ejemplos reveladores: la
máquina de vectores de soporte, la asignación de potencia por llenado de agua
(en inglés, water-filling) y un problema no convexo cuya mejor cota dual queda
estrictamente por debajo de su óptimo. Todos los cálculos son lo bastante
pequeños para NumPy, y `d2l` se encarga de las gráficas.

<!--en:40c031e5-->
## El problema dual

<!--en:e47938fc-->
Nuestro primer objetivo es demostrar que ningún punto factible del problema de
recorte alcanza un valor inferior a $8$, sin comprobar los puntos factibles uno
por uno. Toda cota inferior de esta sección se apoya en una sola observación
elemental: en cualquier punto factible, toda función de restricción de
desigualdad es no positiva.

<!--en:67511456-->
### Una cota inferior a partir de un multiplicador

<!--en:57d90043-->
Recordemos el problema de recorte: minimizar
$f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$ con
$\mathbf{x}_0 = (3, 4)$, sujeto a
$g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$. Incluir el factor
$\tfrac12$ en $g$ solo sirve para que su gradiente sea igual a $\mathbf{x}$.
Por las condiciones KKT ya conocemos la solución:
$\mathbf{x}^\star = \mathbf{x}_0 / \|\mathbf{x}_0\| = (0.6, 0.8)$ con valor
óptimo $p^\star = \tfrac12(5 - 1)^2 = 8$, y multiplicador óptimo
$\lambda^\star = 4$, determinado por la condición de estacionariedad
$\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$.

<!--en:0bb19240-->
Tomemos ahora cualquier multiplicador $\lambda \ge 0$ y cualquier punto
factible $\mathbf{x}$. Como $g(\mathbf{x}) \le 0$ y $\lambda \ge 0$, su
producto $\lambda g(\mathbf{x})$ es no positivo, lo que implica
$f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$. Minimizar el miembro
izquierdo sobre todo $\mathbb{R}^2$ solo puede reducirlo aún más, de modo que
ese mínimo sin restricciones es como máximo $f(\mathbf{x})$. Dado que esto se
cumple para todo $\mathbf{x}$ factible, también se cumple para el mejor
$\mathbf{x}$ factible:

<!--en:12379109-->
Evaluemos el miembro izquierdo de forma explícita. La función que minimizamos
es el lagrangiano
$\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2 + \tfrac\lambda2(\|\mathbf{x}\|^2 - 1)$.
Para cualquier $\lambda \ge 0$, se trata de una cuadrática convexa en
$\mathbf{x}$ con hessiana $(1 + \lambda)\mathbf{I}$, por lo que su único
minimizador se alcanza donde se anula el gradiente
$(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$:
$\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$. Al aumentar $\lambda$,
$\mathbf{x}_0$ se contrae con más fuerza hacia el origen. Al sustituir
$\mathbf{x}(\lambda)$ de vuelta en el lagrangiano (usando
$\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ y
$\|\mathbf{x}_0\|^2 = 25$), obtenemos
$\tfrac12\|\mathbf{x}(\lambda) - \mathbf{x}_0\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$
y $\tfrac\lambda2\|\mathbf{x}(\lambda)\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$.
Al combinar estas dos fracciones se cancela un factor $(1 + \lambda)$, y el
valor mínimo queda expresado como una función sencilla de $\lambda$:

<!--en:8ea99047-->
Los dos términos tiran en direcciones opuestas. A medida que $\lambda$ crece,
el primer término sube hacia $12.5$, mientras que el segundo (procedente de la
constante $-\tfrac12$ dentro de $g$) desciende linealmente sin cota. La cota
inferior más ajustada se encuentra donde estos dos efectos se equilibran.

<!--en:bf076653-->
Sustituir algunos valores hace concreto este equilibrio: $q(0) = 0$,
$q(1) = 5.75$, $q(2) = 7.33$, $q(3) = 7.875$, $q(4) = 8$, $q(5) = 7.92$ y
$q(8) = 7.11$. Cada uno de estos valores es una cota inferior válida de
$p^\star$. Al derivar obtenemos
$q'(\lambda) = \tfrac{25}{2(1 + \lambda)^2} - \tfrac12$, que se anula cuando
$(1 + \lambda)^2 = 25$, es decir, $\lambda = 4$. Como
$q''(\lambda) = -25/(1 + \lambda)^3 < 0$, $\lambda = 4$ es el único máximo y
alcanza $q(4) = 10 - 2 = 8 = p^\star$. La mejor cota inferior iguala el
verdadero óptimo, y el multiplicador que la logra es el multiplicador KKT. Esto
certifica que el valor $8.01$ del solucionador dista como máximo $0.01$ del
óptimo; incluso una elección sin optimizar como $\lambda = 3$ ya certifica que
dista como máximo $0.135$.

<!--en:f09aa88d-->
¿Por qué alcanza el óptimo $\lambda = 4$? Observemos el valor de la restricción
en el minimizador del lagrangiano:
$g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$. Cuando
$\lambda < 4$, el multiplicador es demasiado débil para atraer el minimizador
al interior del disco unitario (por ejemplo, $\mathbf{x}(1) = (1.5, 2)$ tiene
norma $2.5$), de modo que $g(\mathbf{x}(\lambda)) > 0$ y la cota refleja un
punto no factible. Cuando $\lambda > 4$, el multiplicador atrae el minimizador
demasiado hacia el interior (por ejemplo, $\mathbf{x}(8)$ tiene norma
$\tfrac59$), de modo que $\lambda g(\mathbf{x}(\lambda)) < 0$ vuelve a hacer
bajar la cota. Justo en $\lambda = 4$, el minimizador
$\mathbf{x}(4) = (0.6, 0.8)$ cae sobre la circunferencia frontera, el término
de penalización $\lambda g(\mathbf{x}(\lambda))$ se anula y la cota coincide
con el objetivo de un punto factible.

<!--en:ff322069-->
Representemos $q(\lambda)$ junto con $p^\star$ sobre una cuadrícula de valores
de $\lambda$ para ver cómo se comportan estas cotas.

<!--en:820973a4-->
La curva resultante es cóncava y se mantiene en todo punto por debajo de la
recta horizontal $p^\star = 8$, a la que toca una sola vez en $\lambda = 4$.
Sorprendentemente, la concavidad aquí no tiene nada que ver con la geometría
del disco: como demostraremos ahora, la función dual es cóncava para *todo*
problema de optimización.

<!--en:0f078303-->
### La función dual de Lagrange

<!--en:dc07b7a5-->
Nada en el argumento de acotación anterior dependía del problema de recorte.
Apliquemos la misma construcción al problema general con restricciones de la
:numref:`subsec_mdl-kkt-conditions`,

<!--en:8fc1451c-->
con valor óptimo $p^\star$, definido como el ínfimo de $f$ sobre todos los
puntos factibles (con $p^\star = +\infty$ si no existe ningún punto factible).
Aquí $\mathcal{D}$ es el dominio en el que están definidas $f$ y todas las
funciones de restricción; es $\mathbb{R}^n$ salvo que conservemos un conjunto
como restricción dura, como haremos con $[0, 1]$ en el ejemplo de brecha de
dualidad al final de esta sección. El lagrangiano introduce un multiplicador
por cada restricción,

<!--en:593d2a74-->
con $\lambda_i \ge 0$ para las desigualdades y $\nu_j \in \mathbb{R}$ sin
restricción de signo para las igualdades. Escribimos $\boldsymbol{\lambda} \succeq 0$
para indicar que $\lambda_i \ge 0$ en cada coordenada $i$.

<!--en:d1c47070-->
Al minimizar el lagrangiano respecto a $\mathbf{x}$ con los multiplicadores
fijos, nuestra construcción de cotas inferiores se convierte en una función de
$(\boldsymbol{\lambda}, \boldsymbol{\nu})$. La **función dual de Lagrange** es

<!--en:49672262-->
En palabras, $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ indica hasta dónde
puede bajar $f$ una vez que eliminamos las restricciones duras y las
sustituimos por penalizaciones lineales ponderadas por $\boldsymbol{\lambda}$ y
$\boldsymbol{\nu}$. En el problema de recorte, esto dio la
:eqref:`eq_mdl-opt-ball-dual`. En general, el ínfimo no tiene por qué
alcanzarse, e incluso puede ser $-\infty$. Por ejemplo, supongamos que
minimizamos $x$ sujeto a $-x \le 0$: el lagrangiano $(1 - \lambda)x$ no está
acotado inferiormente salvo cuando $\lambda = 1$, por lo que $q(1) = 0$ y
$q(\lambda) = -\infty$ para cualquier otro $\lambda$. Una cota de $-\infty$ es
trivialmente válida, pero inútil. El conjunto de multiplicadores donde
$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ se denomina el *dominio
efectivo* de $q$; cuando deduzcamos más adelante el dual de la máquina de
vectores de soporte, esta restricción implícita de dominio aparecerá como una
restricción de igualdad explícita.

<!--en:1eca180d-->
Dos propiedades fundamentales de $q$ se cumplen sin ningún supuesto sobre $f$,
$g_i$ o $h_j$, ni siquiera convexidad o diferenciabilidad.

<!--en:f61675fa-->
**Proposición (la función dual es cóncava).** *Para cualquier problema primal,
$q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ en la
:eqref:`eq_mdl-opt-dual-function` es cóncava.*

<!--en:a6b2ddff-->
**Demostración.** Fijemos cualquier $\mathbf{x} \in \mathcal{D}$. Como los
multiplicadores entran linealmente en $\mathcal{L}$, la aplicación
$(\boldsymbol{\lambda}, \boldsymbol{\nu}) \mapsto \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$
es afín. La función dual $q$ es el ínfimo puntual de esta familia de funciones
afines. Su **hipógrafo** (el conjunto de puntos situados sobre su gráfica o por
debajo de ella) es, por tanto, la intersección de los semiespacios situados por
debajo de esas funciones afines. Como toda intersección de conjuntos convexos es
convexa, $q$ es cóncava. $\blacksquare$

<!--en:b449d6fc-->
La :numref:`fig_mdl-opt-dual-envelope` muestra esta construcción para el
problema de recorte. Cada recta discontinua es el lagrangiano de un
$\mathbf{x}$ fijo como función de $\lambda$, y $q$ es la curva que permanece
por debajo de todas ellas. El objetivo del problema de recorte resulta ser
convexo, pero el argumento nunca utilizó ese hecho: una envolvente inferior de
rectas es cóncava sea cual sea la forma de $f$ y $g$.

<!--en:8dd7c903-->
![La función dual del problema de recorte como envolvente inferior. Cada $\mathbf{x}$ fijo aporta una recta $\lambda \mapsto \mathcal{L}(\mathbf{x}, \lambda)$ (discontinua), y $q(\lambda)$ es el valor más bajo que toma cualquiera de estas rectas en $\lambda$. Las rectas trazadas corresponden a los minimizadores $\mathbf{x}(\lambda) = \mathbf{x}_0/(1+\lambda)$ para varios valores de $\lambda$, y cada una toca a $q$ en su propio $\lambda$ (puntos). La recta de $\mathbf{x}^\star = \mathbf{x}(4)$ es horizontal porque $g(\mathbf{x}^\star) = 0$; toca a $q$ en el máximo $d^\star = q(4) = p^\star = 8$.](../img/mdl-opt-dual-envelope.svg)

<!--en:4cc68c5a-->
**Proposición (dualidad débil).** *Si $\mathbf{x}$ es factible y
$\boldsymbol{\lambda} \succeq 0$, entonces
$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f(\mathbf{x})$. En consecuencia,*

<!--en:480fe1c0-->
**Demostración.** Para cualquier $\mathbf{x}$ factible y cualquier
$\boldsymbol{\lambda} \succeq 0$, tenemos $\lambda_i g_i(\mathbf{x}) \le 0$
(ya que $\lambda_i \ge 0$ y $g_i(\mathbf{x}) \le 0$) y
$\nu_j h_j(\mathbf{x}) = 0$. Por tanto,

<!--en:1bcd02d2-->
Al tomar el supremo sobre $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ con
$\boldsymbol{\lambda} \succeq 0$ a la izquierda y el ínfimo sobre los
$\mathbf{x}$ factibles a la derecha se obtiene la
:eqref:`eq_mdl-opt-weak-duality`. $\blacksquare$

<!--en:21660043-->
La dualidad débil es la desigualdad de dos líneas que convirtió cada
$q(\lambda)$ del problema de recorte en una cota inferior certificada. También
es el mecanismo exacto detrás de la suficiencia de las condiciones KKT en la
:numref:`subsec_mdl-kkt-conditions`, donde evaluar la misma cadena en los
multiplicadores KKT vuelve ajustadas ambas desigualdades mediante la holgura
complementaria.

<!--en:569722bc-->
Maximizar $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ sobre
$\boldsymbol{\lambda} \succeq 0$ y $\boldsymbol{\nu}$ se denomina el **problema
dual**. Como maximiza una función cóncava sobre un conjunto convexo, el
problema dual es *siempre* un problema de optimización convexa, incluso cuando
el problema primal es fuertemente no convexo. Su valor óptimo $d^\star$ es la
cota inferior más ajustada que puede ofrecer esta construcción, y todo
$(\boldsymbol{\lambda}, \boldsymbol{\nu})$ factible para el dual proporciona
una cota inferior válida. La diferencia no negativa $p^\star - d^\star \ge 0$
es la **brecha de dualidad**. En el problema de recorte la brecha fue cero,
mientras que nuestro último ejemplo resuelto mostrará una brecha estricta. La
siguiente pregunta natural es cuándo podemos garantizar de antemano que la
brecha se anula.

<!--en:8d7df980-->
## Dualidad fuerte

<!--en:3c57ca05-->
En el problema de recorte, la mejor cota dual coincidió exactamente con el
óptimo primal. Sin embargo, en un problema no convexo la cota dual puede
quedarse estrictamente por debajo y certificar solo una parte de la respuesta.
Por fortuna, bastan dos condiciones suaves (la convexidad y un único punto
estrictamente factible) para cerrar la brecha. Una interpretación geométrica
sencilla de los valores alcanzables de la restricción y del objetivo muestra
por qué ambas son necesarias.

<!--en:9ad8f1db-->
### Condición de Slater

<!--en:ca1f9704-->
**Proposición (la condición de Slater implica dualidad fuerte).** *Supongamos
que el problema es convexo ($f$ y cada $g_i$ son convexas, y cada $h_j$ es
afín) y satisface la condición de Slater
(:numref:`subsec_mdl-constraint-qualifications`): existe un punto factible
$\bar{\mathbf{x}}$ en el interior relativo de $\mathcal{D}$ tal que
$g_i(\bar{\mathbf{x}}) < 0$ para toda restricción de desigualdad $g_i$ que no
sea afín. Entonces $d^\star = p^\star$ y, siempre que $p^\star$ sea finito, el
óptimo dual se alcanza.*

<!--en:82193ac2-->
Se trata de la misma calificación de restricciones que introdujimos para
problemas convexos en la :numref:`subsec_mdl-kkt-conditions`: al menos un punto
debe situarse estrictamente en el interior de todas las restricciones de
desigualdad curvas. (Véase :citet:`Boyd.Vandenberghe.2004`, sección 5.3.2,
para la demostración completa en varias dimensiones). El problema de recorte
satisface la condición de Slater sin esfuerzo: tanto $f$ como $g$ son convexas,
y el origen $\mathbf{0}$ cumple $g(\mathbf{0}) = -\tfrac12 < 0$. Así,
$q(4) = p^\star$ estaba garantizado incluso antes de calcular una sola derivada.

<!--en:5b53975c-->
Para entender *por qué* la convexidad y la factibilidad estricta cierran la
brecha, consideremos un problema con una única restricción de desigualdad
$g(\mathbf{x}) \le 0$. Asociemos cada punto $\mathbf{x} \in \mathcal{D}$ al par
$(g(\mathbf{x}), f(\mathbf{x}))$ formado por el valor de la restricción y el
valor del objetivo, y reunamos todos los puntos situados por encima y a la
derecha de estos pares:

<!--en:13a2b897-->
En este plano $(u, t)$, los puntos factibles corresponden a $u \le 0$, de modo
que el óptimo primal $p^\star$ es la menor altura $t$ que alcanza $\mathcal{A}$
sobre el eje vertical $u = 0$. Fijemos ahora $\lambda \ge 0$. Entre todos los
pares $(u, t)$ aportados por un $\mathbf{x}$ dado, la función lineal
$t + \lambda u$ se minimiza en $(g(\mathbf{x}), f(\mathbf{x}))$, por lo que
$q(\lambda) = \inf_{(u, t) \in \mathcal{A}} (t + \lambda u)$. Geométricamente,
tomamos una recta $t + \lambda u = c$ de pendiente $-\lambda$ y la desplazamos
hacia arriba desde abajo hasta que apenas sostenga a $\mathcal{A}$; su
intercepto en el eje vertical $u = 0$ es $q(\lambda)$. Como todo el conjunto
$\mathcal{A}$ queda sobre esta recta de soporte o por encima de ella, el
intercepto $q(\lambda)$ nunca puede superar a $p^\star$. Esto hace visible la
dualidad débil (:numref:`fig_mdl-opt-primal-dual-gap`).

<!--en:63c7230c-->
![Geometría de la dualidad mediante rectas de soporte. Cada $\mathbf{x}$ se asigna a $(g(\mathbf{x}),f(\mathbf{x}))$; el conjunto sombreado $\mathcal{A}$ contiene estos pares y todos los puntos situados por encima y a la derecha de ellos. Al evaluar la función dual en $\lambda$, se desplaza hacia arriba una recta de pendiente $-\lambda$ hasta que sostenga a $\mathcal{A}$ desde abajo, y su intercepto en $u=0$ es $q(\lambda)$. (a) El problema de recorte: $\mathcal{A}$ es convexo y $\mathbf{0}$ es estrictamente factible, por lo que la recta de soporte óptima toca el conjunto en $(0,p^\star)$ con pendiente $-4$, lo que da $d^\star=p^\star=8$. (b) Minimización de $-x^2$ en $[0,1]$ sujeta a $x\le\tfrac12$: $\mathcal{A}$ no es convexo, por lo que la recta de soporte más alta pasa estrictamente por debajo de $(0,p^\star)$ y deja $d^\star=-\tfrac12<-\tfrac14=p^\star$.](../img/mdl-opt-primal-dual-gap.svg)

<!--en:fd143e5f-->
Con esta geometría a la vista, la demostración de la dualidad fuerte para una
sola restricción de desigualdad resulta transparente.

<!--en:84ceb212-->
**Demostración (una restricción de desigualdad con $g(\bar{\mathbf{x}}) < 0$ y $p^\star$ finito).**
En primer lugar, $\mathcal{A}$ es convexo. Tomemos dos puntos cualesquiera
$(u_1, t_1)$ y $(u_2, t_2)$ en $\mathcal{A}$, aportados por $\mathbf{x}_1$ y
$\mathbf{x}_2$, y cualquier $\theta \in [0, 1]$. Por la convexidad de $g$, el
punto intermedio
$\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ satisface
$g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$,
y la misma desigualdad vale para $f$. Por tanto, la combinación convexa de
$(u_1, t_1)$ y $(u_2, t_2)$ pertenece a $\mathcal{A}$.

<!--en:1b9651b0-->
En segundo lugar, $(0, p^\star)$ se encuentra en la frontera de $\mathcal{A}$:
es límite de puntos de $\mathcal{A}$, mientras que
$(0, p^\star - \varepsilon) \notin \mathcal{A}$ para todo $\varepsilon > 0$.
Todo punto de la frontera de un conjunto convexo admite una recta de soporte:
existe un vector no nulo $(\lambda, \gamma) \neq (0, 0)$ tal que
$\gamma t + \lambda u \ge \gamma p^\star$ para todo $(u, t) \in \mathcal{A}$
(:citet:`Boyd.Vandenberghe.2004`, sección 2.5.2; se trata del mismo hecho
geométrico que origina los subgradientes en la :numref:`sec_mdl-convexity`).
Como $\mathcal{A}$ se extiende indefinidamente hacia arriba y hacia la derecha,
necesariamente $\gamma \ge 0$ y $\lambda \ge 0$.

<!--en:c053643c-->
¿Podría ser $\gamma = 0$? De ser así, la recta de soporte sería vertical y
$\lambda > 0$, lo que impondría $\lambda u \ge 0$ (y, por tanto, $u \ge 0$) en
todo $\mathcal{A}$. Esto contradice la existencia del punto estrictamente
factible $\bar{\mathbf{x}}$, que aporta $u = g(\bar{\mathbf{x}}) < 0$. Por
consiguiente, $\gamma > 0$. Al dividir por $\gamma$ obtenemos
$t + (\lambda/\gamma)\,u \ge p^\star$ para todo $(u, t) \in \mathcal{A}$, lo
que significa que $q(\lambda/\gamma) \ge p^\star$. Junto con la dualidad débil,
resulta $q(\lambda/\gamma) = p^\star$: el óptimo dual se alcanza y coincide con
$p^\star$. $\blacksquare$

<!--en:50f6400b-->
Observemos con qué claridad se separan las dos hipótesis en la demostración. La
convexidad se usa una sola vez, para que $\mathcal{A}$ sea convexo y exista una
recta de soporte en $(0, p^\star)$. La condición de Slater se usa una sola vez,
para impedir que esa recta de soporte sea vertical, lo cual correspondería a un
multiplicador infinito. En el panel (a) de la
:numref:`fig_mdl-opt-primal-dual-gap`, correspondiente al problema de recorte,
un punto de norma $\|\mathbf{x}\| = r$ tiene un objetivo mínimo
$\tfrac12(5 - r)^2$ y un valor de restricción $u = \tfrac12(r^2 - 1)$, de modo
que la frontera inferior de $\mathcal{A}$ es la curva
$t = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$. Su pendiente en $u = 0$ es $-4$,
en coincidencia con la recta de soporte óptima de pendiente
$-\lambda^\star = -4$. El panel (b) adelanta el ejemplo no convexo del final de
esta sección: allí $\mathcal{A}$ se curva en sentido contrario, por lo que toda
recta por debajo de $\mathcal{A}$ pasa estrictamente por debajo de
$(0, p^\star)$.

<!--en:fc55be48-->
### Puntos de silla

<!--en:5d43e006-->
La dualidad fuerte también puede reformularse únicamente mediante el
lagrangiano, sin siquiera mencionar la función dual. Observemos que podemos
reescribir el problema primal como un problema min-max: para cualquier
$\mathbf{x} \in \mathcal{D}$,

<!--en:66d24b5c-->
Si $\mathbf{x}$ incumple alguna restricción, podemos escalar el multiplicador
correspondiente para llevar $\mathcal{L}$ a $+\infty$; si $\mathbf{x}$ es
factible, lo máximo que pueden lograr los multiplicadores es fijar
$\lambda_i = 0$ en cada restricción inactiva, con lo que queda $f(\mathbf{x})$.
En consecuencia,
$p^\star = \inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \mathcal{L}$,
mientras que, por definición,
$d^\star = \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L}$.
La dualidad débil no es más que la desigualdad universal
$\sup \inf \le \inf \sup$, que vale para cualquier función de dos variables. La
dualidad fuerte afirma que podemos intercambiar el orden de la minimización y
la maximización sin alterar el valor. Cuando ambos óptimos se alcanzan, esta
posibilidad de intercambio equivale a la existencia de un punto de silla del
lagrangiano.

<!--en:165d5173-->
**Proposición (la dualidad fuerte equivale a un punto de silla).** *Supongamos
que se cumple la dualidad fuerte y que ambos óptimos se alcanzan, en un óptimo
primal $\mathbf{x}^\star$ y un óptimo dual
$(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Entonces
$(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ es un*
**punto de silla** *del lagrangiano: para todo $\mathbf{x} \in \mathcal{D}$,
todo $\boldsymbol{\lambda} \succeq 0$ y todo $\boldsymbol{\nu}$,*

<!--en:37ec584e-->
*Recíprocamente, cualquier punto de silla de $\mathcal{L}$ sobre
$\mathbf{x} \in \mathcal{D}$ y $(\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu})$
cierra la brecha de dualidad, con valor de silla $p^\star = d^\star$.*

<!--en:b00567e3-->
**Demostración.** Por definición de $q$ y por la dualidad débil,

<!--en:c316cfea-->
donde la última desigualdad se cumple porque $\lambda_i^\star \ge 0$ y
$g_i(\mathbf{x}^\star) \le 0$ hacen que cada término de penalización sea no
positivo. La dualidad fuerte ($d^\star = p^\star$) obliga a que todas las
desigualdades de esta cadena sean igualdades. La igualdad de la izquierda
significa que $\mathbf{x}^\star$ minimiza
$\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, lo
que da la desigualdad derecha de la :eqref:`eq_mdl-opt-saddle-point`. La
igualdad de la derecha impone $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$,
que es la holgura complementaria. Así, para cualesquiera
$\boldsymbol{\lambda} \succeq 0$ y $\boldsymbol{\nu}$,
$\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}^\star) + \sum_i \lambda_i g_i(\mathbf{x}^\star)
\le f(\mathbf{x}^\star)
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$,
lo que proporciona la desigualdad izquierda de la
:eqref:`eq_mdl-opt-saddle-point`.

<!--en:22beb46f-->
Recíprocamente, si $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$
es un punto de silla, entonces

<!--en:8b6455d8-->
lo que muestra que $p^\star \le d^\star$. La dualidad débil aporta la
desigualdad inversa, por lo que $p^\star = d^\star$. $\blacksquare$

<!--en:6b69060b-->
En el ejemplo de recorte, el punto de silla es
$(\mathbf{x}^\star, \lambda^\star) = ((0.6, 0.8), 4)$: apartar $\mathbf{x}$ de
$\mathbf{x}^\star$ aumenta $\mathcal{L}(\cdot, 4)$, mientras que variar
$\lambda$ deja constante $\mathcal{L}(\mathbf{x}^\star, \lambda) = 8$ porque
$g(\mathbf{x}^\star) = 0$.

<!--en:ec0ee7dc-->
La dualidad fuerte aporta tres ventajas prácticas:

<!--en:a38b5087-->
- *El dual puede ser más sencillo o más pequeño que el primal.* El dual de la
  máquina de vectores de soporte tiene una variable por punto de datos, con
  restricciones de signo sencillas y a lo sumo una igualdad; el dual de la
  regresión ridge del ejercicio :exref:`ex_mdl-lagrangian-duality-ridge-dual`
  se reduce a un sistema lineal de tamaño igual al número de ejemplos en lugar
  de la dimensión de las características.

<!--en:ea7c6fd1-->
- *Cada punto dual proporciona un criterio de parada.* Para cualquier
  $\mathbf{x}$ factible en el primal y cualquier
  $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ factible en el dual, la brecha
  $f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ acota por arriba
  cuánto puede alejarse $f(\mathbf{x})$ de $p^\star$.

<!--en:a84c9e43-->
- *La solución dual ayuda a recuperar la solución primal.* Por la
  :eqref:`eq_mdl-opt-saddle-point`, $\mathbf{x}^\star$ se encuentra *entre* los
  minimizadores de
  $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$.
  Cuando ese minimizador es único (por ejemplo, cuando $f$ es estrictamente
  convexa), proporciona de inmediato $\mathbf{x}^\star$, como en el problema de
  recorte donde $\mathbf{x}(4) = \mathbf{x}_0 / 5 = \mathbf{x}^\star$. Cuando
  el minimizador no es único, la factibilidad y la holgura complementaria
  seleccionan $\mathbf{x}^\star$ dentro del conjunto de minimizadores. En un
  programa lineal, $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star)$ es
  constante en $\mathbf{x}$; en la SVM con un término constante sin penalizar
  que veremos más adelante, minimizar el lagrangiano deja indeterminado el
  término constante y la holgura complementaria lo fija.

<!--en:a4c21721-->
La proposición del punto de silla también zanja la necesidad de las condiciones
KKT, cuya suficiencia para problemas convexos establecimos en la
:numref:`subsec_mdl-kkt-conditions`. Supongamos que un problema convexo con
$f$, $g_i$ y $h_j$ diferenciables en $\mathcal{D} = \mathbb{R}^n$ satisface la
condición de Slater y alcanza su óptimo en $\mathbf{x}^\star$. Entonces se
cumple la dualidad fuerte y se alcanza un óptimo dual
$(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Como $\mathbf{x}^\star$
minimiza
$\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ en
todo $\mathbb{R}^n$, su gradiente $\nabla_{\mathbf{x}} \mathcal{L}$ se anula
allí y, como acabamos de ver, también se cumple la holgura complementaria.
Junto con la factibilidad primal y dual, estas son precisamente las cuatro
condiciones KKT: bajo la condición de Slater, son a la vez necesarias y
suficientes.

<!--en:d4685887-->
Por último, la estructura min-max aparece incluso en problemas de aprendizaje
profundo sin restricciones explícitas. Las redes generativas antagónicas
(:numref:`sec_basic_gan`) y el entrenamiento adversarial se formulan
directamente como juegos $\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$
:cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014,Madry.Makelov.Schmidt.ea.2018`. Sin
un punto de silla, una brecha puede separar sus valores $\min\max$ y
$\max\min$. Incluso cuando existe un punto de silla, dar pasos simultáneos de
descenso de gradiente en la variable que se minimiza y de ascenso en la que se
maximiza puede no converger: para el sencillo objetivo bilineal $xy$, cuyo
punto de silla es el origen, el descenso-ascenso simultáneo describe una
espiral hacia afuera para todo tamaño de paso positivo
(ejercicio :exref:`ex_mdl-lagrangian-duality-descent-ascent`).

<!--en:d3317854-->
## Los multiplicadores como precios

<!--en:235d3159-->
¿Cuánto vale una restricción? En el problema de recorte, si ampliamos ligeramente el disco unitario, ¿cuánto más podemos acercarnos a $\mathbf{x}_0$? El multiplicador de Lagrange óptimo responde directamente a esa pregunta. Más aún, el mismo argumento de sensibilidad revela que, para una pérdida convexa, el decaimiento de pesos y una restricción de norma sobre los pesos describen exactamente la misma familia de soluciones.

<!--en:1ef82dda-->
### Precios sombra

<!--en:97163e32-->
Para medir el valor de cada restricción, perturbamos su lado derecho y observamos cómo cambia el objetivo óptimo. Para los vectores de perturbación $\mathbf{u} \in \mathbb{R}^m$ y $\mathbf{v} \in \mathbb{R}^p$, definimos el valor óptimo perturbado

<!--en:bf4ceac2-->
En $(\mathbf{0}, \mathbf{0})$ recuperamos el óptimo original $p^\star(\mathbf{0}, \mathbf{0})$, mientras que tomar $u_i > 0$ relaja la $i$-ésima restricción de desigualdad. Ya vimos esta función desde el punto de vista geométrico: para una única restricción de desigualdad, $p^\star(u)$ es la menor altura $t$ que alcanza el conjunto $\mathcal{A}$ de la :numref:`fig_mdl-opt-primal-dual-gap` en la coordenada horizontal $u$. La frontera inferior de $\mathcal{A}$ es la gráfica de $p^\star(u)$, y la recta de soporte de pendiente $-\lambda^\star$ queda por debajo de ella en todo punto. La siguiente proposición extiende esa desigualdad geométrica a cualquier número de restricciones.

<!--en:c38c6829-->
**Proposición (los multiplicadores son precios sombra).** *Supongamos que se cumple la dualidad fuerte con óptimo dual $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$. Entonces, para todo $\mathbf{u}$ y $\mathbf{v}$,*

<!--en:84e66b9f-->
*y si $p^\star$ es diferenciable en $(\mathbf{0}, \mathbf{0})$, entonces $\nabla_{\mathbf{u}} p^\star = -\boldsymbol{\lambda}^\star$ y $\nabla_{\mathbf{v}} p^\star = -\boldsymbol{\nu}^\star$ en ese punto.*

<!--en:278a6978-->
**Demostración.** Sea $\mathbf{x}$ cualquier punto factible para el problema perturbado, de modo que $g_i(\mathbf{x}) \le u_i$ y $h_j(\mathbf{x}) = v_j$. A partir de la dualidad fuerte, la definición de $q$ como un ínfimo, la condición $\lambda_i^\star \ge 0$ y las restricciones perturbadas, obtenemos

<!--en:c4a5b3e5-->
Al tomar el ínfimo sobre todos los puntos $\mathbf{x}$ factibles del problema perturbado se obtiene la :eqref:`eq_mdl-opt-shadow-price`. Si $p^\star$ es diferenciable en el origen, la función no negativa $p^\star(\mathbf{u}, \mathbf{v}) - p^\star(\mathbf{0}, \mathbf{0}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$ alcanza su mínimo global de $0$ en $(\mathbf{0}, \mathbf{0})$, por lo que su gradiente debe anularse allí. $\blacksquare$

<!--en:1ef9ea18-->
El multiplicador óptimo $\lambda_i^\star$ se denomina **precio sombra** de la restricción $i$: mide la tasa a la que mejora el valor óptimo al relajar dicha restricción. Observemos que la :eqref:`eq_mdl-opt-shadow-price` es global y vale para perturbaciones de *cualquier* tamaño. Relajar la restricción $i$ en $u_i > 0$ puede reducir el valor óptimo como máximo en $\lambda_i^\star u_i$, mientras que endurecerla en la misma cantidad eleva el valor óptimo al menos en $\lambda_i^\star u_i$; a primer orden, cuando $p^\star$ es diferenciable, el cambio es $-\lambda_i^\star u_i$. Una restricción inactiva tiene $\lambda_i^\star = 0$ por holgura complementaria, lo cual coincide con la intuición: aflojar una restricción que no está activa no puede mejorar el óptimo.

<!--en:92c79868-->
Comprobemos esto en el problema de recorte. Relajar $g(\mathbf{x}) \le 0$ a $g(\mathbf{x}) \le u$ amplía el disco al radio $r = \sqrt{1 + 2u}$, lo que da $p^\star(u) = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$ (la frontera inferior de $\mathcal{A}$ que calculamos antes), cuya derivada en $u = 0$ es efectivamente $-4 = -\lambda^\star$. Si relajamos la restricción en $u = \tfrac12$ (un disco de radio $\sqrt2$), el nuevo óptimo es $p^\star(\tfrac12) = \tfrac12(5 - \sqrt2)^2 \approx 6.43$, muy por encima de la cota inferior global $8 - 4 \cdot \tfrac12 = 6$ que garantiza la :eqref:`eq_mdl-opt-shadow-price`.

<!--en:b2f67a97-->
Conviene tener presente una sutileza: el multiplicador depende de la escala de la restricción. Aquí $\lambda^\star = 4$ fija el precio de $u$, que es la *mitad* del cuadrado del radio y no el radio $r$ en sí. Por unidad de radio, la regla de la cadena da $\mathrm{d}p^\star / \mathrm{d}r = -(5 - r)$, que equivale a $r$ veces la derivada respecto a $u$ y coincide con $-\lambda^\star$ solo porque $r = 1$. Un cambio de escala en una restricción produce un cambio de escala proporcional en su multiplicador: escribir $\|\mathbf{x}\|^2 - 1 \le 0$ sin el factor $\tfrac12$ reduciría el multiplicador a la mitad, es decir, a $2$.

<!--en:3a522141-->
El problema del punto más cercano de la :numref:`subsec_mdl-closest-point` ilustra el caso de igualdad. Allí, el mínimo de $\tfrac12\|\mathbf{x}\|^2$ sobre el hiperplano $\mathbf{a}^\top\mathbf{x} = b$ es $p^\star(b) = b^2 / (2\|\mathbf{a}\|^2)$, y la relación $\partial p^\star / \partial b = -\nu^\star$ es la :eqref:`eq_mdl-opt-shadow-price` aplicada a la perturbación $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$, que desplaza el hiperplano a $b + v$. Esto explica el aumento de $0.02 = 0.2 \cdot 0.1$ que observamos numéricamente en aquella sección.

<!--en:cb335928-->
### Decaimiento de pesos y restricciones de norma

<!--en:7c9c65b7-->
En el aprendizaje profundo, solemos controlar la complejidad del modelo añadiendo decaimiento de pesos (:numref:`sec_weight_decay`) a una pérdida de entrenamiento $\ell(\mathbf{w})$ o imponiendo una restricción estricta de norma sobre los pesos. Con la convención de este libro, estos dos problemas son

<!--en:4688b0a2-->
En un punto estacionario del problema penalizado se cumple $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$. En el problema restringido, al introducir un multiplicador $\lambda \ge 0$ para $g(\mathbf{w}) = \tfrac12\|\mathbf{w}\|^2 - \tfrac12 r^2$ se obtiene la condición de estacionariedad de KKT $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$: exactamente la misma ecuación, donde el coeficiente de decaimiento de pesos desempeña el papel del multiplicador de Lagrange.

<!--en:450b5476-->
Cuando la pérdida $\ell$ es *convexa*, esta equivalencia funciona en ambas direcciones. Para pasar de la penalización a la restricción, sea $\mathbf{w}_\lambda$ un minimizador del objetivo penalizado y elijamos el presupuesto de norma $r = \|\mathbf{w}_\lambda\|$. Entonces $\mathbf{w}_\lambda$ es factible, la restricción está activa (por lo que se cumple la holgura complementaria) y la estacionariedad de KKT se satisface automáticamente. Como las condiciones KKT son suficientes para problemas convexos (:numref:`subsec_mdl-kkt-conditions`), $\mathbf{w}_\lambda$ resuelve el problema restringido.

<!--en:bce1c70c-->
En sentido inverso, de la restricción a la penalización, tomemos cualquier presupuesto $r > 0$. El origen $\mathbf{w} = \mathbf{0}$ es estrictamente factible, de modo que se cumple la condición de Slater. Si el mínimo restringido se alcanza en $\mathbf{w}^\star$, la necesidad de las condiciones KKT proporciona un multiplicador $\lambda^\star(r) \ge 0$, y $\mathbf{w}^\star$ minimiza el objetivo penalizado convexo $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\|\mathbf{w}\|^2$. Siempre que $\lambda^\star > 0$, el término cuadrático vuelve estrictamente convexo este objetivo, por lo que $\mathbf{w}^\star$ es su único minimizador; cuando el presupuesto tiene holgura, $\lambda^\star = 0$ y el problema penalizado se reduce a una minimización sin regularización. Por la proposición del precio sombra, $\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$: el coeficiente de decaimiento de pesos es la reducción marginal de la pérdida de entrenamiento por unidad de la mitad de la norma al cuadrado.

<!--en:325d14fc-->
De hecho, ninguna de las dos direcciones depende específicamente de la norma $\ell_2$. Sustituyamos $\tfrac12\|\mathbf{w}\|^2$ por cualquier penalización convexa $\Omega(\mathbf{w})$, como la norma $\ell_1$ $\|\mathbf{w}\|_1$ empleada en Lasso (:numref:`subsec_mdl-proximal-operators`). Todo minimizador $\mathbf{w}_\lambda$ de $\ell + \lambda\Omega$ resuelve el problema restringido con presupuesto $\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$, ya que cualquier $\mathbf{w}$ dentro de ese presupuesto satisface $\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$. Recíprocamente, para una pérdida $\ell$ convexa y cualquier presupuesto estrictamente superior a $\inf \Omega$, se cumple la condición de Slater, y la proposición del punto de silla garantiza que todo minimizador restringido también minimiza $\ell + \lambda^\star\Omega$.

<!--en:b0e393c0-->
Sin embargo, la convexidad de $\ell$ es esencial para que la equivalencia sea completa. En una pérdida no convexa, un punto estacionario del problema penalizado sigue siendo un punto KKT del problema restringido correspondiente, pero los conjuntos de soluciones globales pueden diferir y ciertos presupuestos de norma pueden resultar inalcanzables para *cualquier* peso de penalización $\lambda$ (ejercicio :exref:`ex_mdl-lagrangian-duality-penalty-nonconvex`).

<!--en:96d1aa2c-->
Conviene señalar una tercera interpretación del mismo término cuadrático. Para una pérdida cuadrática con varianza del ruido $\sigma^2$ y una distribución a priori gaussiana isotrópica $\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$ sobre los pesos, la penalización $\tfrac\lambda2\|\mathbf{w}\|^2$ con $\lambda = \sigma^2/\tau^2$ es el logaritmo negativo de la distribución a priori salvo una constante y un factor de escala global (:numref:`sec_mdl-maximum_likelihood`). Así, un mismo número $\lambda$ admite tres lecturas: como coeficiente de decaimiento de pesos, como multiplicador de Lagrange de un presupuesto de norma y como cociente entre la varianza del ruido y la varianza a priori.

<!--en:16d30b1e-->
Verifiquemos esta equivalencia numéricamente. Para la pérdida convexa de mínimos cuadrados $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2$ sobre datos aleatorios, resolvemos el problema penalizado en forma cerrada mediante $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$, fijamos $r = \|\mathbf{w}_\lambda\|$ y luego resolvemos el problema restringido mediante descenso de gradiente proyectado con tamaño de paso $1/\lambda_{\max}(\mathbf{A}^\top\mathbf{A})$, proyectando sobre la bola de radio $r$ por recorte. ¿Recupera el método restringido los mismos pesos y coincide el multiplicador calculado a partir de la estacionariedad (al tomar el producto interno de $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ con $\mathbf{w}$ para obtener $\lambda = -\mathbf{w}^\top\nabla\ell(\mathbf{w}) / r^2$) con $\lambda$?

<!--en:ba5f24c4-->
En todas las filas, la solución restringida coincide con la penalizada hasta la precisión de máquina, y el multiplicador recuperado a partir de la estacionariedad coincide con $\lambda$ en los seis decimales impresos (los presupuestos exactos $r$ varían con la realización aleatoria). La penalización y la restricción son dos parametrizaciones de la misma trayectoria de soluciones, y el multiplicador de Lagrange traduce entre ambas.

<!--en:1a6399a9-->
## La conjugada convexa

<!--en:483b3ac5-->
Evaluar la función dual $q$ suele requerir resolver una nueva minimización sin
restricciones para cada elección de los multiplicadores. Sin embargo, cuando
las restricciones son lineales, podemos separar el trabajo común y resolver esa
minimización de una vez por todas. Para las restricciones
$\mathbf{A}\mathbf{x} \preceq \mathbf{b}$, el lagrangiano es
$f(\mathbf{x}) + \boldsymbol{\lambda}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$,
por lo que

<!--en:a119b51f-->
Observemos que el ínfimo depende de $f$ y únicamente del vector
$\mathbf{A}^\top\boldsymbol{\lambda}$, no de $\mathbf{A}$ ni de $\mathbf{b}$
por separado. Si calculamos, una sola vez para cada función objetivo habitual
$f$, el valor de
$\inf_{\mathbf{x}} [f(\mathbf{x}) - \mathbf{y}^\top\mathbf{x}]$ en función de
$\mathbf{y}$, entonces el dual de *cualquier* problema con restricciones
lineales y objetivo $f$ se puede leer directamente en una tabla de consulta.
Esa tabla de consulta es la conjugada convexa.

<!--en:9e0ca218-->
### Rectas de soporte

<!--en:7ffc00d6-->
Empecemos en una dimensión con $f(x) = \tfrac12 x^2$ y elijamos una pendiente
$y = 2$. ¿Qué rectas $t = 2x + c$ de pendiente $2$ permanecen siempre sobre la
parábola o por debajo de ella? Necesitamos que $2x + c \le \tfrac12 x^2$ para
todo $x$, es decir, $c \le \min_x (\tfrac12 x^2 - 2x) = -2$, mínimo que se
alcanza en $x = 2$. La más alta de esas rectas, $t = 2x - 2$, es tangente a la
parábola en $(2, 2)$, donde $f'(2) = 2$. Al bajar una recta de pendiente $2$
hasta que toque la gráfica, su intercepto vertical queda en $-2$, y el número
$\max_x (2x - \tfrac12 x^2) = 2$ es el opuesto de ese intercepto, como muestra
la :numref:`fig_mdl-opt-conjugate-intercept`(a).

<!--en:f906f08d-->
![La conjugada convexa como recta de soporte. (a) Para $f(x)=\tfrac12x^2$ y pendiente $2$, al bajar la recta discontinua de pendiente $2$ hasta que toque la gráfica se llega a $x=2$ con intercepto $-2$, de modo que $f^*(2)=2$. (b) Para $f(x)=|x|$, una recta de pendiente $\tfrac12$ se apoya en la gráfica en el origen con intercepto $0$, mientras que una recta de pendiente $2$ crece más rápido que $|x|$ para cualquier intercepto, lo que da $f^*(\tfrac12)=0$ y $f^*(2)=+\infty$. Así, la conjugada es finita precisamente para las pendientes que admiten una recta de soporte por debajo de la gráfica.](../img/mdl-opt-conjugate-intercept.svg)

<!--en:4d2a6fe7-->
La **conjugada convexa** (también conocida como transformada de
Fenchel-Legendre) de una función
$f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ registra este intercepto
cambiado de signo para cada vector de pendientes $\mathbf{y}$ (usamos un
asterisco $*$ para las conjugadas y una estrella $\star$ para los óptimos):

<!--en:ff5caa31-->
En términos geométricos, $f^*(\mathbf{y})$ es el opuesto del intercepto
vertical de la función afín más alta de pendiente $\mathbf{y}$ que se mantiene
en todo punto por debajo de la gráfica de $f$. En lugar de describir $f$
mediante sus valores puntuales, la conjugada describe $f$ mediante su familia
de rectas de soporte. Para $f(x) = \tfrac12 x^2$ y cualquier pendiente $y$, el
supremo se alcanza en $x = y$, lo que da $f^*(y) = \tfrac12 y^2$: la función
cuadrática es su propia conjugada.

<!--en:a533e28a-->
Permitir que $f$ tome el valor $+\infty$ es una forma cómoda de codificar un
dominio restringido: los puntos donde $f(\mathbf{x}) = +\infty$ nunca
contribuyen al supremo, y la convexidad de una función de valores extendidos de
este tipo equivale a la convexidad de su epígrafo.

<!--en:2b703676-->
El propio supremo también puede ser $+\infty$. Tomemos $f(x) = |x|$ y pendiente
$y = 2$. Para $x > 0$, $2x - |x| = x$ crece sin cota: ninguna recta de
pendiente $2$ puede mantenerse por debajo de la gráfica en forma de V, por más
bajo que sea su intercepto. En cambio, siempre que $|y| \le 1$, se cumple
$yx - |x| \le 0$ con igualdad en $x = 0$, de modo que la recta de pendiente $y$
que pasa por el origen se apoya en la gráfica. Por tanto, $f^*(y) = 0$ para
$|y| \le 1$ y $f^*(y) = +\infty$ en caso contrario
(:numref:`fig_mdl-opt-conjugate-intercept`(b)). En otras palabras, la conjugada
del valor absoluto es la *función indicadora* del intervalo $[-1, 1]$, es decir,
la función que vale $0$ dentro del conjunto y $+\infty$ fuera de él.

<!--en:a5ea470b-->
De la :eqref:`eq_mdl-opt-conjugate` se desprenden de inmediato dos propiedades.
En primer lugar, $f^*$ es *siempre* convexa, con independencia de que $f$ lo
sea. Para cada $\mathbf{x}$ fijo, la expresión
$\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ es afín en $\mathbf{y}$, y el
supremo puntual de funciones afines es convexo porque su epígrafo es la
intersección de los semiespacios situados por encima de ellas (la imagen
especular exacta del argumento que hacía cóncava a $q$).

<!--en:f61859de-->
En segundo lugar, como $f^*(\mathbf{y})$ es el supremo sobre todo $\mathbf{x}$,
se tiene $f^*(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ para
todo $\mathbf{x}$ y todo $\mathbf{y}$. Al reordenar los términos se obtiene la
**desigualdad de Fenchel-Young**,

<!--en:42eae714-->
La igualdad se cumple si y solo si $\mathbf{x}$ alcanza el supremo en la
:eqref:`eq_mdl-opt-conjugate`. Cuando $f$ es convexa y diferenciable, esto
ocurre precisamente cuando $\mathbf{y} = \nabla f(\mathbf{x})$, ya que entonces
$\mathbf{x} \mapsto \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ es cóncava y
alcanza su máximo donde se anula su gradiente. Aquí la convexidad importa: el
doble pozo no convexo $\phi_0(x) = (x^2 - 1)^2$ cumple $\phi_0'(0) = 0$, pero
$\phi_0^*(0) = -\min \phi_0 = 0$ y $\phi_0(0) + \phi_0^*(0) = 1 > 0$, porque
$x = 0$ es un máximo local y no un punto donde una recta horizontal se apoye en
la gráfica por debajo. Para el par autoconjugado $\tfrac12\|\mathbf{x}\|^2$, la
desigualdad de Fenchel-Young se reduce a la conocida desigualdad
$\mathbf{y}^\top\mathbf{x} \le \tfrac12\|\mathbf{x}\|^2 + \tfrac12\|\mathbf{y}\|^2$.

<!--en:acbc5454-->
¿Se pierde información al pasar a la conjugada? Para toda función convexa $f$
que sea *propia* (nunca vale $-\infty$ ni es idénticamente $+\infty$) y
*cerrada* (su epígrafo es un conjunto cerrado), sus rectas de soporte determinan
por completo la gráfica, y tomar la conjugada por segunda vez recupera $f$:
$f^{**} = f$ :cite:`Rockafellar.1970`. Cuando $f$ no es convexa (y está acotada
inferiormente por al menos una función afín), $f^{**}$ es la función convexa
cerrada más ajustada que queda por debajo de $f$, es decir, su envolvente
convexa (ejercicio :exref:`ex_mdl-convexity-conjugate-pairs`d).

<!--en:95b3ffb0-->
Estos son los cuatro pares conjugados que usamos en esta sección y en sus
ejercicios:

<!--en:b2bb5740-->
- $\tfrac12\|\mathbf{x}\|^2$ y $\tfrac12\|\mathbf{y}\|^2$, el par
  autoconjugado;

<!--en:81105514-->
- $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ y
  $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$ para $\mathbf{A} \succ 0$
  (se alcanza en $\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$);

<!--en:157c6b6b-->
- $e^x$ y $y \log y - y$ para $y > 0$, con valor $0$ en $y = 0$ y $+\infty$
  para $y < 0$ (se alcanza en $x = \log y$, así que, por ejemplo,
  $f^*(1) = -1$ y $f^*(e) = 0$);

<!--en:9df6acd0-->
- $\lambda\|\mathbf{x}\|_1$ y la indicadora de la caja
  $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$, versión vectorial del
  valor absoluto anterior.

<!--en:59df5aa5-->
### Duales de problemas con restricciones lineales

<!--en:5a8221ce-->
Volvamos ahora al problema con restricciones lineales que motivó la conjugada:
minimizar $f(\mathbf{x})$ sujeto a $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$.
Al sacar un signo menos del ínfimo, este se convierte directamente en el
supremo que define $f^*$:

<!--en:4184aaa8-->
Para restricciones de igualdad $\mathbf{A}\mathbf{x} = \mathbf{b}$, exactamente
las mismas tres líneas producen
$q(\boldsymbol{\nu}) = -f^*(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$,
sin restricción de signo sobre $\boldsymbol{\nu}$. Esto ofrece una segunda
explicación de por qué $q$ es cóncava: $f^*$ es convexa, su argumento es lineal
en $\boldsymbol{\lambda}$ y el signo menos invierte la convexidad en
concavidad.

<!--en:b2742340-->
Probemos la :eqref:`eq_mdl-opt-dual-conjugate` en el ejemplo más sencillo
posible: hallar el punto más cercano al origen en un semiplano,
$\min_{\mathbf{x}} \tfrac12\|\mathbf{x}\|^2$ sujeto a
$\mathbf{a}^\top\mathbf{x} \le b$, con $\mathbf{a} = (1, 2)$ y $b = -1$. Como
el origen infringe la restricción ($\mathbf{a}^\top\mathbf{0} = 0 > -1$), esta
debe estar activa en el óptimo. Al sustituir
$f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|^2$ y $\|\mathbf{a}\|^2 = 5$ en la
:eqref:`eq_mdl-opt-dual-conjugate` se obtiene la función dual en un solo paso:

<!--en:53adc8f5-->
Al igualar $q'(\lambda) = 1 - 5\lambda = 0$ se obtiene $\lambda^\star = \tfrac15$
y $d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$. El minimizador del
lagrangiano en $\lambda^\star$ es el punto que alcanza el supremo de la
conjugada, $\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$. Si
comprobamos directamente, $\mathbf{a}^\top\mathbf{x} = -1 = b$ y
$f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$, por lo que la
dualidad débil certifica que $\mathbf{x}$ es óptimo. Esto coincide con la
fórmula de proyección $(b / \|\mathbf{a}\|^2)\,\mathbf{a}$ de la
:numref:`subsec_mdl-closest-point`, obtenida aquí para un hiperplano distinto;
además, mientras que el primal tenía dos variables, el dual tenía una sola y se
resolvió en una única línea.

<!--en:28adf05c-->
### Log-sum-exp y entropía

<!--en:f28e32a3-->
En todo el aprendizaje profundo, la función softmax convierte puntuaciones sin
normalizar en probabilidades mediante exponenciación y normalización. ¿Por qué
exponenciales y no alguna otra función positiva? La conjugada de la función
log-sum-exp, $\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$, da una
respuesta clara. Sea
$\Delta = \{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$
el símplex de probabilidad y $H(\mathbf{p}) = -\sum_i p_i \log p_i$ la entropía
de Shannon.

<!--en:9985e750-->
Para calcular
$\mathrm{lse}^*(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$,
comprobemos primero cuándo puede ser finito el supremo. Si alguna coordenada
$p_i$ es negativa, hacer tender $x_i \to -\infty$ lleva
$\mathbf{p}^\top\mathbf{x}$ a $+\infty$ mientras $\mathrm{lse}(\mathbf{x})$
permanece acotada, de modo que el supremo es $+\infty$. Si
$\mathbf{1}^\top\mathbf{p} \neq 1$, desplazar todas las coordenadas con una
constante $\mathbf{x} = c\mathbf{1}$ da
$c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$ (ya que
$\mathrm{lse}(c\mathbf{1}) = c + \log n$), que de nuevo diverge cuando
$c \to \pm\infty$. Por tanto, $\mathrm{lse}^*(\mathbf{p})$ solo es finita en el
símplex de probabilidad $\Delta$.

<!--en:4eea0f23-->
Para $\mathbf{p}$ en el interior de $\Delta$ (todos los $p_i > 0$), al igualar
a cero el gradiente respecto a $\mathbf{x}$ se obtiene
$\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$, ecuación cuya solución es
$\mathbf{x} = \log\mathbf{p}$ (salvo una constante aditiva), con valor
$\sum_i p_i \log p_i$. Si $\mathbf{p}$ se encuentra en la frontera de $\Delta$
con algún $p_i = 0$, no existe ningún maximizador finito porque las salidas de
softmax son siempre estrictamente positivas; no obstante, al hacer tender esas
coordenadas $x_i \to -\infty$ se aproxima el mismo valor, de modo que la
fórmula se extiende de forma continua a todo $\Delta$ bajo la convención
habitual $0 \log 0 = 0$. Como $\mathrm{lse}$ es convexa y finita en todo punto,
se cumple $\mathrm{lse}^{**} = \mathrm{lse}$, lo que produce el par conjugado

<!--en:5a8c8d02-->
Leamos en palabras la segunda línea de la :eqref:`eq_mdl-opt-lse-entropy`:
log-sum-exp es el máximo de una puntuación esperada
$\mathbf{p}^\top\mathbf{x}$ más una bonificación de entropía $H(\mathbf{p})$
sobre todas las distribuciones de $n$ resultados. ¿Qué distribución alcanza
este máximo? Por la condición de igualdad de Fenchel-Young, es
$\mathbf{p} = \nabla\mathrm{lse}(\mathbf{x})$, cuyo $i$-ésimo elemento es
$\partial\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$, precisamente
la función softmax (cuya hessiana calculamos en la :numref:`sec_mdl-convexity`).
Dicho de otro modo, entre todas las distribuciones que alcanzan la misma
puntuación esperada $\mathbf{p}^\top\mathbf{x}$, la función softmax es la de
mayor entropía, lo que coincide con la derivación de entropía máxima de la
:numref:`subsec_mdl-max-entropy-derivation` (y el ejercicio
:exref:`ex_mdl-lagrangian-duality-max-entropy` deduce la función softmax desde
el lado de las restricciones). Sin el término de entropía, maximizar
$\mathbf{p}^\top\mathbf{x}$ sobre $\Delta$ concentra toda la masa en
$\arg\max_i x_i$; añadir entropía suaviza esa selección rígida hasta convertirla
en una distribución de probabilidad suave. Exactamente la misma construcción de
conjugación, aplicada al generador convexo de una $f$-divergencia, produce las
cotas variacionales empleadas para entrenar las $f$-GAN
(:numref:`sec_mdl-f-gan-dual`).

<!--en:20a08b01-->
## Ejemplos resueltos

<!--en:320f6403-->
Resolvemos ahora tres ejemplos que muestran lo que revela la dualidad en la
práctica. En la máquina de vectores de soporte, la holgura complementaria
concentra la solución en un puñado de puntos de datos, mientras que el dual solo
accede a los datos a través de productos internos. En el llenado de agua, el
multiplicador de Lagrange tiene unidades de ingeniería concretas: tasa de
comunicación por unidad de potencia. Por último, un problema no convexo
unidimensional ilustra la brecha de dualidad estricta que la convexidad evita.

<!--en:f15cda19-->
### El dual de la máquina de vectores de soporte

<!--en:c216616e-->
Dados unos datos de entrenamiento linealmente separables $(\mathbf{x}_i, y_i)$
con etiquetas $y_i \in \{\pm 1\}$, la máquina de vectores de soporte
:cite:`Boser.Guyon.Vapnik.1992`
busca el hiperplano separador $\mathbf{w}^\top\mathbf{x} + b = 0$ con el mayor
margen posible. Su problema primal es

<!--en:d5ee7aa7-->
Como la distancia de un punto $\mathbf{x}$ al hiperplano es
$|\mathbf{w}^\top\mathbf{x} + b| / \|\mathbf{w}\|$
(:numref:`sec_mdl-geometry-linear-algebraic-ops`), los dos hiperplanos de margen
$\mathbf{w}^\top\mathbf{x} + b = \pm 1$ se encuentran a una distancia
$1/\|\mathbf{w}\|$ a cada lado de la frontera de decisión, es decir, separados
por $2/\|\mathbf{w}\|$. Por tanto, minimizar $\tfrac12\|\mathbf{w}\|^2$ maximiza
el margen. Se trata de un programa cuadrático convexo con una desigualdad afín
por punto de entrenamiento. Como las restricciones son afines, la condición de
Slater solo exige que exista un punto factible, que obtenemos al cambiar la
escala de cualquier par separador $(\mathbf{w}, b)$ hasta que todos los puntos
tengan un margen de al menos $1$. Así queda garantizada la dualidad fuerte.

<!--en:e4ee6636-->
Introducimos un multiplicador no negativo $\alpha_i \ge 0$ para cada restricción
y formamos el lagrangiano:

<!--en:df442b4c-->
Para calcular la función dual
$q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$, observemos primero
que $\mathcal{L}$ es afín en el término constante no penalizado $b$, con
coeficiente $-\sum_i \alpha_i y_i$. Salvo que ese coeficiente se anule, hacer
tender $b \to \pm\infty$ lleva $\mathcal{L}$ a $-\infty$, de modo que
$q(\boldsymbol{\alpha}) = -\infty$ siempre que $\sum_i \alpha_i y_i \neq 0$.
Aquí vemos en acción el dominio efectivo de la :eqref:`eq_mdl-opt-dual-function`:
la condición de finitud $\sum_i \alpha_i y_i = 0$ se convierte en una
restricción de igualdad explícita en el dual. Sobre este dominio el término en
$b$ desaparece y queda una función cuadrática estrictamente convexa en
$\mathbf{w}$, cuyo mínimo único se alcanza donde
$\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$:

<!--en:1afe8d33-->
Así, el vector de pesos óptimo es una combinación lineal de las entradas de
entrenamiento, ponderadas por sus multiplicadores. Al sustituir esta expresión
en $\mathcal{L}$, obtenemos el **dual de la SVM**:

<!--en:8653be82-->
Dos consecuencias llamativas se desprenden antes siquiera de elegir un método de
resolución. En primer lugar, la holgura complementaria,
$\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$, indica que todo
punto con $\alpha_i > 0$ debe cumplir
$y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$, por lo que se sitúa justo sobre uno
de los hiperplanos de margen. Estos puntos son los **vectores de soporte**. En
la :numref:`fig_mdl-opt-svm-margin` solo pueden encontrarse entre los cuatro
puntos rodeados con un círculo. Sus restricciones están activas y sus normales
equilibran $\nabla f$, como en la :numref:`fig_mdl-opt-kkt-active-set`, mientras
que todo punto con $\alpha_i = 0$ desaparece por completo de $\mathbf{w}$. En
segundo lugar, las entradas de entrenamiento aparecen en la
:eqref:`eq_mdl-opt-svm-dual` exclusivamente mediante productos internos
$\mathbf{x}_i^\top\mathbf{x}_j$. Sustituir esos productos internos por una
función núcleo $k(\mathbf{x}_i, \mathbf{x}_j)$ produce de inmediato un
clasificador no lineal, una estructura que la formulación primal oculta.

<!--en:191df6e3-->
![Separación de margen máximo de los ocho puntos que emplea la celda de código siguiente. La línea continua es la frontera de decisión $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$ con $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ y $b^\star = -\tfrac37$. Las líneas discontinuas son los hiperplanos de margen $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$, separados por una distancia $2/\|\mathbf{w}^\star\|$. Solo los cuatro puntos rodeados con un círculo, que se encuentran sobre un hiperplano de margen, pueden tener $\alpha_i > 0$.](../img/mdl-opt-svm-margin.svg)

<!--en:8796a539-->
La restricción de igualdad $\sum_i \alpha_i y_i = 0$ surgió únicamente porque
el término constante no penalizado $b$ dejaba el lagrangiano afín en una
dirección. Para mantener la región factible dual tan sencilla como el ortante no
negativo (donde la proyección solo recorta a cero los elementos negativos),
resolvemos en el código una variante muy cercana en la que incorporamos el
término constante a los pesos: añadimos a cada entrada una característica
constante $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$, definimos
$\tilde{\mathbf{w}} = (\mathbf{w}, b)$ y minimizamos
$\tfrac12\|\tilde{\mathbf{w}}\|^2$ sujeto a
$y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$. Como esta variante
también penaliza $b$, su frontera de decisión puede diferir ligeramente de la
:eqref:`eq_mdl-opt-svm-primal`; a cambio, su lagrangiano es estrictamente
convexo en todas las variables primales, lo que elimina la restricción de
igualdad. Si definimos
$\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$, el
dual pasa a ser

<!--en:b25ab82b-->
una función cuadrática cóncava sobre el ortante no negativo. El ascenso de
gradiente proyectado (la actualización de la :numref:`subsec_mdl-projected-gd`
con el signo del paso invertido) itera
$\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\, \boldsymbol{\alpha} + \eta\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$
con el tamaño de paso seguro $\eta = 1/\lambda_{\max}(\mathbf{Q})$. Ejecutemos
este ascenso sobre ocho puntos en el plano y comprobemos tres predicciones:
¿separa los datos el hiperplano recuperado?, ¿corresponden todos los
multiplicadores positivos a puntos de margen $1$? y ¿coincide el valor dual con
el valor primal?

<!--en:9455b74d-->
Se cumplen las tres predicciones. Cuatro multiplicadores son positivos, y
precisamente esos cuatro puntos tienen margen $1$; los otros cuatro presentan
márgenes entre $1.29$ y $2.43$ con $\alpha_i = 0$. Las cifras impresas coinciden
con la solución exacta
$\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$, es decir,
$\mathbf{w}^\star = (\tfrac47, \tfrac47)$ y $b^\star = -\tfrac37$, con
$p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$ y una brecha de dualidad
cercana a $10^{-16}$. (La igualdad entre los valores primal y dual también se
sigue directamente de la identidad
$\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ en el óptimo; véase el
ejercicio :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`a).

<!--en:130d0530-->
La salida también pone de relieve un matiz sobre la interpretación de las
soluciones duales. Como el objetivo primal $\tfrac12\|\tilde{\mathbf{w}}\|^2$ es
estrictamente convexo, el óptimo primal $\tilde{\mathbf{w}}^\star$ es único. El
óptimo dual $\boldsymbol{\alpha}^\star$ *no* lo es. Aquí
$\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$, donde $\mathbf{G}$ es la matriz de
$8 \times 3$ con filas $y_i\tilde{\mathbf{x}}_i^\top$, por lo que $\mathbf{Q}$
tiene rango como máximo $3$. Como los cuatro vectores de soporte corresponden a
cuatro vectores en $\mathbb{R}^3$, son linealmente dependientes: existe un
vector no nulo $\mathbf{d}$ con soporte en esos cuatro índices tal que
$\mathbf{G}^\top\mathbf{d} = \mathbf{0}$. Desplazar $\boldsymbol{\alpha}^\star$
a lo largo de $\mathbf{d}$ deja intacto el término cuadrático (ya que
$\mathbf{Q}\mathbf{d} = \mathbf{0}$) y también el término lineal, porque todo
vector de soporte tiene margen $1$:
$\mathbf{1}^\top\mathbf{d} = \sum_i d_i\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$.
Por consiguiente, todo un segmento de vectores de multiplicadores es óptimo, y
todos producen el mismo $\tilde{\mathbf{w}}^\star$ y el mismo valor dual; el
ascenso proyectado desde $\mathbf{0}$ solo devuelve un punto de ese segmento. En
cada extremo del segmento, uno de los cuatro puntos de margen $1$ tiene en
realidad $\alpha_i = 0$ (ejercicio
:exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`c).
Recordemos que la holgura complementaria funciona en un solo sentido:
$\alpha_i > 0$ garantiza margen $1$, pero tener margen $1$ no obliga a que
$\alpha_i > 0$.

<!--en:c48a714f-->
### Llenado de agua

<!--en:5b6754a6-->
El segundo ejemplo resuelto tiene tanto una solución en forma cerrada como una
imagen física difícil de olvidar. Supongamos que un transmisor debe repartir un
presupuesto total de potencia $P$ entre $n$ canales de comunicación
independientes. El canal $i$ tiene una potencia de ruido de fondo $N_i > 0$, y
asignarle una potencia $P_i \ge 0$ produce una tasa de transmisión de
$\log(1 + P_i / N_i)$ nats por uso :cite:`Cover.Thomas.1999`. (Cover y Thomas
incluyen un factor $\tfrac12$ para un canal gaussiano real, lo que cambia la
escala del multiplicador de Lagrange siguiente sin alterar la asignación
óptima). Para maximizar la tasa total, resolvemos

<!--en:70620c6d-->
Maximizar la función cóncava $U$ equivale a minimizar la función convexa $-U$
bajo restricciones afines. Como existe una asignación factible estrictamente
positiva, se cumple la condición de Slater y las condiciones KKT son a la vez
necesarias y suficientes. Al introducir un multiplicador $\nu$ para la igualdad
del presupuesto $\sum_i P_i - P = 0$ y multiplicadores $\lambda_i \ge 0$ para
las restricciones de no negatividad $-P_i \le 0$, la estacionariedad del
lagrangiano de $-U$ adopta la forma

<!--en:4e29a72a-->
Veamos ahora los dos casos. Cuando el canal $i$ recibe potencia positiva
($P_i > 0$), la holgura complementaria impone $\lambda_i = 0$, de modo que
$N_i + P_i = 1/\nu$: todos los canales activos alcanzan exactamente el mismo
nivel total $1/\nu$. Cuando el canal $i$ no recibe potencia ($P_i = 0$), la
factibilidad dual $\lambda_i = \nu - 1/N_i \ge 0$ exige $N_i \ge 1/\nu$. Si
denotamos por $\theta = 1/\nu$ este umbral común, la asignación óptima toma la
forma compacta

<!--en:b5214aa9-->
Esta es la clásica regla de **llenado de agua**. Imaginemos cada canal como un
recipiente cuyo fondo se sitúa a altura $N_i$ y vertamos un volumen $P$ de agua
en el conjunto de recipientes. Como ilustra la
:numref:`fig_mdl-opt-water-filling`, el agua se nivela a una superficie uniforme
$\theta$: aporta la mayor potencia a los canales menos ruidosos y deja por
completo seco cualquier recipiente cuyo fondo supere $\theta$. Como
$\sum_i \max(\theta - N_i, 0)$ es continua, lineal a trozos, nula para
$\theta \le \min_i N_i$ y estrictamente creciente para $\theta > \min_i N_i$,
cualquier presupuesto $P > 0$ determina un nivel de agua único $\theta$, que el
método de bisección halla sin esfuerzo. (La proyección sobre el símplex de la
:numref:`subsec_mdl-projected-gd` tiene la misma estructura de umbral invertida:
restar un nivel común a cada coordenada y recortar en cero).

<!--en:b05e09bd-->
![Llenado de agua para los niveles de ruido de fondo y el presupuesto de la celda de código siguiente: verter $P=3$ unidades de potencia en recipientes con fondos a altura $N_i$ llena los tres canales menos ruidosos hasta el nivel común $\theta=1/\nu^\star\approx1.43$ y asigna $P_i^\star=\theta-N_i$ a cada uno, mientras que los dos recipientes con fondos por encima de $\theta$ no reciben nada, tal como exige la holgura complementaria.](../img/mdl-opt-water-filling.svg)

<!--en:f6a6baeb-->
La proposición del precio sombra confiere a $\nu^\star$ un significado
ingenieril inmediato. Como maximizar $U$ equivale a minimizar $-U$, relajar el
presupuesto de $P$ a $P + v$ hace variar $-U^\star$ a razón de $-\nu^\star$, de
modo que $\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$: el
multiplicador óptimo es la tasa de comunicación adicional obtenida por cada
unidad extra de potencia. Calculemos la asignación por llenado de agua para
cinco canales y contrastemos esta predicción del precio sombra con diferencias
finitas en $P \pm 10^{-4}$.

<!--en:41b0307d-->
El presupuesto de potencia se cumple hasta la precisión de máquina, los tres
canales activos se sitúan en el nivel común
$\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$ y los canales ruidosos en
$1.6$ y $2.5$ permanecen secos, tal como exige la factibilidad dual. Además, el
multiplicador $\nu^\star = 1/\theta = 0.697674$ coincide con la sensibilidad por
diferencias finitas $\mathrm{d}U^\star / \mathrm{d}P$ en las seis cifras
impresas.

<!--en:9e5deb0e-->
### Una brecha de dualidad explícita

<!--en:9c3ae3c3-->
La dualidad débil se cumple en todo problema, pero la dualidad fuerte no. Un
ejemplo no convexo unidimensional hace concreta esta brecha. Sobre el dominio
$\mathcal{D} = [0, 1]$, consideremos

<!--en:5b958b5c-->
Como $f(x) = -x^2$ es cóncava en lugar de convexa, el problema es no convexo. La
región factible es $[0, \tfrac12]$ y el mínimo se sitúa en el extremo derecho,
$p^\star = f(\tfrac12) = -\tfrac14$. Dualizamos solo la restricción
$g(x) \le 0$, y mantenemos $\mathcal{D} = [0, 1]$ como restricción dura de
dominio para que el ínfimo de la :eqref:`eq_mdl-opt-dual-function` recorra
$[0, 1]$ (la dualidad débil se aplica sin cambios). Para cualquier
$\lambda \ge 0$, el lagrangiano
$\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ es cóncavo en $x$, por
lo que su mínimo en $[0, 1]$ debe alcanzarse en uno de los dos extremos:
$\mathcal{L}(0, \lambda) = -\lambda/2$ o
$\mathcal{L}(1, \lambda) = \lambda/2 - 1$. Por tanto,

<!--en:8f787b2a-->
que es lineal a trozos y cóncava, como estaba garantizado. Las dos rectas se
cortan en $\lambda^\star = 1$, donde $d^\star = -\tfrac12 < -\tfrac14 = p^\star$:
una brecha de dualidad estricta de $\tfrac14$. Representemos $q(\lambda)$ junto
con $p^\star$ para comparar esta curva dual no convexa con la gráfica del
recorte al comienzo de la sección.

<!--en:4f77df99-->
A diferencia de la curva del recorte, que ascendía con suavidad hasta tocar
$p^\star$, esta curva en pico alcanza su máximo en $-\tfrac12$, un cuarto entero
por debajo del óptimo primal. Existe sin duda un punto estrictamente factible
($x = \tfrac14$ pertenece al interior de $\mathcal{D}$ con
$g(\tfrac14) = -\tfrac14 < 0$), de modo que la brecha se debe por completo a la
falta de convexidad y no a un fallo de la condición de Slater. Si volvemos al
panel (b) de la :numref:`fig_mdl-opt-primal-dual-gap`, la curva imagen
$\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\}$ se curva hacia abajo,
por lo que ninguna recta de soporte por debajo de $\mathcal{A}$ puede alcanzar
$(0, p^\star)$; la más alta, de pendiente $-1$, solo certifica $-\tfrac12$.

<!--en:95b911ce-->
Quedan dos retos abiertos. En primer lugar, en un problema no convexo, el dual
puede acotar el óptimo pero no tiene por qué alcanzarlo. En segundo lugar,
incluso cuando existe un punto de silla, actualizar $\mathbf{x}$ y
$\boldsymbol{\lambda}$ de forma simultánea puede no converger, una dificultad
central en el entrenamiento minimax. Aunque entrenar una red profunda completa
es un problema no convexo, muchos de sus componentes básicos (proyecciones,
actualizaciones recortadas, ajustes de la última capa y subproblemas convexos de
región de confianza) son convexos, y todo lo expuesto en esta sección se aplica
directamente a ellos. Sin embargo, hasta ahora todas las deducciones de este
capítulo han supuesto aritmética real exacta; en la sección siguiente
analizaremos qué ocurre cuando la precisión de punto flotante finita, y no el
propio algoritmo de optimización, determina la respuesta.

<!--en:30ac03ff-->
## Resumen

<!--en:859aafdf-->
En todo problema de optimización con restricciones, la función dual de Lagrange
$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$
es cóncava y satisface la dualidad débil, $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$,
de modo que cada elección de $\boldsymbol{\lambda} \succeq 0$ certifica una cota inferior del
óptimo primal. Cuando el problema primal es convexo y satisface la condición de
Slater (un punto estrictamente factible para todas las desigualdades no afines), la
dualidad fuerte cierra la brecha ($d^\star = p^\star$) y los óptimos primales y duales
alcanzados forman un punto de silla del lagrangiano. En el caso de restricciones lineales, el dual se reduce
a la conjugada convexa,
$q(\boldsymbol{\lambda}) = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$,
lo que convierte directamente pares conjugados como log-sum-exp y la entropía negativa
en formulaciones duales. Bajo dualidad fuerte, los multiplicadores óptimos actúan como
precios sombra ($\lambda_i^\star = -\partial p^\star / \partial u_i$ y
$\nu_j^\star = -\partial p^\star / \partial v_j$ allí donde $p^\star$ es
diferenciable). Esto explica por qué el decaimiento de pesos equivale a una restricción de norma para
pérdidas convexas, por qué los multiplicadores de las SVM se anulan fuera de los vectores de soporte y por qué el
multiplicador del llenado de agua $1/\theta$ mide la tasa de comunicación por unidad de
potencia. Sin convexidad, puede persistir una brecha de dualidad estricta, como muestra la
minimización de $-x^2$ en $[0, 1]$ sujeta a $x \le \tfrac12$.

<!--en:2294243a-->
## Ejercicios

<!--en:3cb5eba8-->
1. **Pares conjugados.** Calcule cada conjugada
   a partir de la :eqref:`eq_mdl-opt-conjugate`.
    1. $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ con $\lambda > 0$.
    1. $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$ con
       $\mathbf{A} \succ 0$. ¿Qué establece la desigualdad de Fenchel-Young
       (:eqref:`eq_mdl-opt-fenchel-young`) para este par?
    1. La función softplus $f(t) = \log(1 + e^t)$ en $\mathbb{R}$. La entropía
       cruzada binaria de un logit $t$ frente a una etiqueta suave $p \in [0, 1]$ es
       $\log(1 + e^t) - pt$. Use la desigualdad de Fenchel-Young para demostrar que es al menos
       la entropía binaria $H(p) = -p\log p - (1-p)\log(1-p)$, con igualdad
       exactamente cuando $p = 1/(1 + e^{-t})$, la sigmoide de $t$. Escriba la
       diferencia como una divergencia KL.
    1. El doble pozo $\phi_0(x) = (x^2 - 1)^2$ de la
       :numref:`subsec_mdl-recognizing-convexity` (la función $\phi$ allí presentada
       sin su inclinación $x/2$) no es convexo. Halle su envolvente convexa
       $\phi_0^{**}$ y el conjunto en el que $\phi_0^{**} < \phi_0$.

   *Adaptado de Boyd y Vandenberghe,
   [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/),
   ejemplos 3.22 y 3.26.*
   :exlabel:`ex_mdl-convexity-conjugate-pairs`

<!--en:9843fc77-->
1. **Entropía máxima y temperatura.** La entropía de un vector de probabilidades
   $\mathbf{p} \in \mathbb{R}^n$ es $H(\mathbf{p}) = -\sum_i p_i \log p_i$.
   En este ejercicio se deduce la función softmax desde el enfoque de las restricciones.
    1. Maximice $H$ sujeta a $\sum_i p_i = 1$ con un multiplicador de Lagrange,
       sin tener en cuenta las restricciones de signo $p_i \ge 0$. Demuestre que el
       único punto estacionario es la distribución uniforme. ¿Por qué omitir
       las restricciones de signo no cambia la respuesta?
    1. Fije unas puntuaciones $s_1, \ldots, s_n$, no todas iguales, y un valor objetivo $\bar s$
       estrictamente entre $\min_i s_i$ y $\max_i s_i$, y añada la restricción
       $\sum_i p_i s_i = \bar s$. Demuestre que el maximizador es
       $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$ para un escalar $\beta$
       determinado por el multiplicador de la restricción de puntuación. Demuestre que la
       puntuación media bajo $\mathrm{softmax}(\beta\mathbf{s})$ crece estrictamente
       con $\beta$, de modo que existe un único $\beta$ que alcanza el valor objetivo.
    1. Sea $H^\star(\bar s)$ la entropía máxima. Demuestre que
       $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$, de modo que el multiplicador
       asigna un precio a la restricción de puntuación tal como el multiplicador de la
       :numref:`subsec_mdl-closest-point` asigna un precio al término constante $b$. ¿Para qué
       valores objetivo $\bar s$ es negativo $\beta$? ¿Qué ocurre con la temperatura de
       softmax $1/\beta$ cuando $\bar s$ se acerca a $\max_i s_i$?
   :exlabel:`ex_mdl-lagrangian-duality-max-entropy`

<!--en:86524813-->
1. **Un certificado dual para la minimización $\ell_1$.** La búsqueda de bases,

   $$\min_{\mathbf{x}}\; \|\mathbf{x}\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   con $\mathbf{A} \in \mathbb{R}^{m \times n}$ y $m < n$, selecciona una solución
   dispersa de un sistema lineal subdeterminado. Sus restricciones son afines,
   por lo que la condición de Slater solo requiere un punto factible y garantiza
   $d^\star = p^\star$ siempre que el sistema tenga solución. La conjugada de
   $\|\cdot\|_1$ es la función indicadora de la caja
   $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le 1\}$.
    1. Use la versión con restricciones de igualdad de la :eqref:`eq_mdl-opt-dual-conjugate` para demostrar
       que, tras sustituir $\boldsymbol{\nu}$ por $-\boldsymbol{\nu}$, el
       problema dual es $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$
       sujeto a $\|\mathbf{A}^\top \boldsymbol{\nu}\|_\infty \le 1$.
    1. Resuelva ambos problemas a mano para $\mathbf{A} = (1\;\; 2)$ y $b = 2$,
       y compruebe que $d^\star = p^\star$.
    1. Sean $\mathbf{x}^\star$ y $\boldsymbol{\nu}^\star$ óptimos. Demuestre
       que $x_i^\star = 0$ siempre que
       $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| < 1$, y que
       $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$
       siempre que $x_i^\star \neq 0$. Dado un candidato $\mathbf{x}$ con
       $\mathbf{A}\mathbf{x} = \mathbf{b}$, ¿qué condiciones debe cumplir un
       vector $\boldsymbol{\nu}$ para certificar que $\mathbf{x}$ es
       óptimo sin resolver el problema?

<!--en:0d13d622-->
1. **Vectores de soporte y valor dual.** En el dual de la SVM con el término constante incorporado
   (:eqref:`eq_mdl-opt-svm-dual-folded`), sea $\boldsymbol{\alpha}^\star$
   óptimo y sea
   $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$.
    1. Demuestre que $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ al
       escribir las condiciones KKT del dual sobre el ortante. Concluya que
       el valor óptimo dual coincide con el valor primal
       $\tfrac12 \|\tilde{\mathbf{w}}^\star\|^2$.
    1. Demuestre que eliminar un punto de entrenamiento con $\alpha_j^\star = 0$ deja
       a los multiplicadores restantes como solución óptima del problema reducido y no modifica
       $\tilde{\mathbf{w}}^\star$. En la validación dejando uno fuera, cada
       uno de los $n$ puntos se clasifica con la SVM entrenada sobre los otros
       $n - 1$ puntos. Concluya que la tasa de error dejando uno fuera es, como máximo,
       la fracción de puntos con $\alpha_i^\star > 0$, para todo
       $\boldsymbol{\alpha}^\star$ óptimo. ¿Qué $\boldsymbol{\alpha}^\star$ óptimo
       proporciona la mejor cota?
    1. [code] La matriz $\mathbf{Q}$ de la celda de la SVM tiene rango $3$. Sea $S$
       el conjunto de los cuatro índices con $\alpha_i^\star > 0$ y sea $\mathbf{G}_S$ la matriz formada por las
       filas correspondientes de `G`. Halle un vector no nulo $\mathbf{d} \in \mathbb{R}^4$
       con $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$ (use `np.linalg.svd` sobre
       $\mathbf{G}_S^\top$), y desplace $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$ en
       cada dirección hasta que alguna coordenada alcance cero. Verifique que ambos
       extremos son factibles para el dual, tienen valor dual $\tfrac{41}{98}$ y producen
       el mismo $\tilde{\mathbf{w}}^\star$. ¿Qué punto de margen $1$ tiene
       $\alpha_i = 0$ en cada extremo? ¿Qué implica esto acerca de identificar
       un «vector de soporte» a partir de los multiplicadores? (Debería obtener los extremos
       $(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ y
       $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$).
   :exlabel:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`

<!--en:f06790ef-->
1. [code] **Descenso-ascenso de gradiente.** ● Los métodos primal-duales y el
   entrenamiento de las GAN actualizan al mismo tiempo la variable de minimización mediante descenso de gradiente y la
   variable de maximización mediante ascenso de gradiente.
    1. Para el juego bilineal $\min_x \max_y\, xy$, cuyo punto de silla es el
       origen, escriba el descenso-ascenso simultáneo,
       $x \leftarrow x - \eta y$ e $y \leftarrow y + \eta x$, como una transformación
       lineal. Demuestre que todo punto inicial no nulo se aleja en espiral del punto de silla para
       todo $\eta > 0$. Demuestre que la versión alterna, en la que la
       actualización de $y$ usa el nuevo valor de $x$, es una transformación lineal con determinante $1$.
       ¿Cómo se comportan sus iterados para $\eta < 2$?
    1. Ejecute el descenso-ascenso simultáneo sobre el lagrangiano
       $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$
       del problema del punto más cercano de la :numref:`subsec_mdl-closest-point`, aquí
       con $\mathbf{a} = (1, 2)$, $b = 1$ y el punto inicial
       $\mathbf{x} = \mathbf{0}$, $\nu = 0$. Halle los tamaños de paso para los que los
       iterados convergen a
       $(\mathbf{x}^\star, \nu^\star)$. Dedúzcalos a partir de los valores propios de
       la actualización que actúa sobre el par
       $(\mathbf{a}^\top \mathbf{x} / \|\mathbf{a}\|, \nu)$ y sobre las
       componentes de $\mathbf{x}$ ortogonales a $\mathbf{a}$.
    1. Añada $\tfrac{\epsilon}{2} x^2$ con $0 < \epsilon \le 2$ al
       objetivo del juego bilineal. ¿Para qué tamaños de paso converge ahora el descenso-ascenso
       simultáneo? ¿Qué término del lagrangiano del
       apartado anterior desempeña el papel de $\epsilon$?
   :exlabel:`ex_mdl-lagrangian-duality-descent-ascent`

<!--en:1194be41-->
1. [code] **Penalización frente a restricción sin convexidad.** ● Para una pérdida
   convexa, la :numref:`subsec_mdl-weight-decay-duality` muestra que el decaimiento de pesos y
   una restricción de norma recorren las mismas soluciones. Considere en cambio la pérdida
   unidimensional no convexa $\ell(w) = (w - 1)^2 (w - 3)^2 - w$, cuyos mínimos
   locales se sitúan cerca de $w = 1.16$ y $w = 3.11$.
    1. Sobre una cuadrícula fina de $w$, calcule los minimizadores penalizados
       $w_\lambda = \mathrm{argmin}_w\, \ell(w) + \tfrac\lambda2 w^2$ para
       valores de $\lambda$ en una cuadrícula logarítmica, y el óptimo con restricciones
       $p^\star(r) = \min \{\ell(w) : w^2 \le r^2\}$ para $r \in [0, 3.2]$. Represente
       los puntos $(w_\lambda^2, \ell(w_\lambda))$ sobre la curva
       $(r^2, p^\star(r))$. ¿Qué presupuestos $r$ nunca coinciden con la norma $|w_\lambda|$
       de un minimizador penalizado?
    1. Demuestre que $w_\lambda$ minimiza $\ell(w) + \tfrac\lambda2 w^2$ si y
       solo si la recta de pendiente $-\tfrac\lambda2$ que pasa por
       $(w_\lambda^2, \ell(w_\lambda))$ queda por debajo de todos los puntos del conjunto
       $\{(w^2, \ell(w)) : w \in \mathbb{R}\}$. Use este resultado y la
       interpretación geométrica de las rectas de soporte de la :numref:`fig_mdl-opt-primal-dual-gap` para
       explicar los presupuestos ausentes.
    1. Elija un presupuesto $r$ en el intervalo ausente en el que la restricción esté
       activa. Calcule el multiplicador KKT $\lambda$ de la solución con restricciones,
       con la restricción escrita como $\tfrac12 w^2 \le \tfrac12 r^2$
       igual que en el texto, y halle un punto donde el objetivo penalizado con este
       $\lambda$ sea menor. Calcule la brecha de dualidad $p^\star(r) - d^\star(r)$
       del problema con restricciones.
   :exlabel:`ex_mdl-lagrangian-duality-penalty-nonconvex`

<!--en:c7b7aec4-->
1. [extended] **Transporte óptimo entrópico.** ●● Dados dos vectores de probabilidades
   $\mathbf{p} \in \mathbb{R}^n$ y $\mathbf{r} \in \mathbb{R}^m$ y una matriz de costos
   $\mathbf{C} \in \mathbb{R}^{n \times m}$, el transporte óptimo busca
   el plan más económico $\boldsymbol{\Gamma}$ que traslada la masa $\mathbf{p}$ a
   la masa $\mathbf{r}$,

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \;\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   un programa lineal con $nm$ variables. La regularización entrópica
   :cite:`Cuturi.2013` añade $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$
   al objetivo, con $\varepsilon > 0$; sea $\boldsymbol{\Gamma}_\varepsilon$
   el óptimo regularizado. Su resolución mediante iteraciones de Sinkhorn se usa para
   comparar distribuciones :cite:`Peyre.Cuturi.2019`.
    1. Forme el lagrangiano con los términos
       $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$
       para las restricciones marginales. Demuestre que
       $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\, \mathbf{K}\, \mathrm{diag}(\mathbf{v})$
       con $K_{ij} = e^{-C_{ij} / \varepsilon}$, $u_i = e^{\phi_i / \varepsilon}$
       y $v_j = e^{\psi_j / \varepsilon}$. ¿Por qué se pueden omitir del lagrangiano las restricciones de signo
       $\Gamma_{ij} \ge 0$?
    1. Demuestre que la función dual es

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       y que maximizarla exactamente respecto a $\boldsymbol{\phi}$ con
       $\boldsymbol{\psi}$ fijo produce la actualización de Sinkhorn
       $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$, elemento a elemento.
       Concluya que el algoritmo de Sinkhorn es un ascenso por coordenadas en bloques sobre una
       función cóncava y que su valor dual nunca decrece. ¿Por qué todo
       valor dual es una cota inferior de $\mathrm{OT}$?
    1. Sea $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$,
       y admita que todo plan factible satisface
       $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$.
       Demuestre que
       $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$.
    1. Suponga que los costos pertenecen a $[0, 1]$. En float64, $e^{-x}$ se redondea a cero
       para valores de $x$ por encima de unos $745$. ¿Para qué valores de $\varepsilon$ pueden anularse elementos de
       $\mathbf{K}$ y qué ocurre entonces con las actualizaciones multiplicativas
       $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$? Explique por qué
       actualizar $\boldsymbol{\phi}$ y $\boldsymbol{\psi}$ directamente, con una operación
       log-sum-exp en lugar de los productos con $\mathbf{K}$, evita el
       problema.
   :exlabel:`ex_mdl-lagrangian-duality-entropic-ot`

<!--en:35adf513-->
1. [code] **El dual de la regresión ridge.** Escriba
   $\min_{\mathbf{w}}\tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$,
   con $\mathbf{A} \in \mathbb{R}^{n \times d}$, como
   $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\|\mathbf{z}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$
   sujeto a $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$,
   con multiplicador $\boldsymbol{\alpha} \in \mathbb{R}^n$.
    1. Minimice el lagrangiano respecto a $\mathbf{z}$ y $\mathbf{w}$ para obtener
       $\mathbf{z} = \boldsymbol{\alpha}$, $\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$
       y la función dual
       $q(\boldsymbol{\alpha}) = -\tfrac12\|\boldsymbol{\alpha}\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$.
       ¿Por qué se cumple la dualidad fuerte?
    1. Maximice $q$ para obtener
       $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$
       y
       $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$.
       Explique por qué la solución es una combinación de las filas de $\mathbf{A}$,
       del mismo modo que el vector de pesos de la SVM es una combinación de los puntos de datos, y por qué
       los datos intervienen solo a través de $\mathbf{A}\mathbf{A}^\top$.
    1. Para $n = 20$ ejemplos y $d = 50$ características, verifique numéricamente que
       la resolución primal
       $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$
       y la fórmula dual coinciden con una precisión cercana a $10^{-14}$, y que los valores primal y
       dual son iguales. ¿Qué resolución resulta más económica cuando $n \ll d$? ¿Qué se obtiene al
       sustituir $\mathbf{A}\mathbf{A}^\top$ por una matriz de núcleo?
   :exlabel:`ex_mdl-lagrangian-duality-ridge-dual`

<!--en:b81ac181-->
[Discusiones](https://d2l.discourse.group/t/36860)

<!--en:5c6046df-->
Dualidad<br>**Función dual de Lagrange · dualidad débil y fuerte · condición de Slater · precios sombra · conjugadas de Fenchel · SVM y llenado de agua**

<!--en:540d09bf-->
::: {.slide title="Certificación de optimalidad con gradiente distinto de cero"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:0bb3660b-->
Suponer que un solucionador iterativo para $\min_{\|\mathbf{x}\|_2 \le 1}\tfrac12\|\mathbf{x} - \mathbf{x}_0\|_2^2$ ($\mathbf{x}_0 = (3, 4)$) se detiene en el punto factible $\mathbf{x} = (0.55, 0.835)$ con $f(\mathbf{x}) = 8.01 \ge p^\star$:

<!--en:f701a7a6-->
- **Por qué fallan las comprobaciones sin restricciones:** En el óptimo con restricciones $\mathbf{x}^\star = (0.6, 0.8)$, $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$.

<!--en:3e61db22-->
- **Certificado dual de cota inferior:** Para todo $\lambda \ge 0$, $\lambda g(\mathbf{x}) \le 0$ en el disco, por lo que minimizar $f(\mathbf{x}) + \lambda g(\mathbf{x})$ sobre todo $\mathbb{R}^2$ certifica una cota inferior rigurosa $q(\lambda) \le p^\star$.

<!--en:f595dfb0-->
::: {.slide title="Incorporación de restricciones en cotas inferiores sin restricciones"}

<!--en:1ca48427-->
[El problema dual]{.kicker}

<!--en:09442e20-->
Para el problema de recorte ($f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$, $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$, $\|\mathbf{x}_0\|^2 = 25$), fijar cualquier $\lambda \ge 0$:

<!--en:b0f4da25-->
- **Minimización sin restricciones en forma cerrada:** Igualar $\nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) = (\mathbf{x} - \mathbf{x}_0) + \lambda\mathbf{x} = \mathbf{0}$ produce el único minimizador $\mathbf{x}(\lambda) = \frac{\mathbf{x}_0}{1 + \lambda}$.

<!--en:a6f7d250-->
- **Evaluación de la cota inferior $q(\lambda) = \mathcal{L}(\mathbf{x}(\lambda), \lambda)$:**
  $$q(\lambda) = \frac{25}{2}\frac{\lambda^2}{(1+\lambda)^2} + \frac{\lambda}{2}\left(\frac{25}{(1+\lambda)^2} - 1\right) = \frac{25}{2}\frac{\lambda}{1 + \lambda} - \frac{\lambda}{2}$$

<!--en:396871de-->
- **Cota inferior más ajustada:** Igualar $q'(\lambda) = \frac{25}{2(1+\lambda)^2} - \frac12 = 0$ selecciona $\lambda^\star = 4$, donde $q(4) = 10 - 2 = \mathbf{8 = p^\star}$, lo que demuestra de inmediato que $8.01$ dista como máximo $0.01$ del óptimo.

<!--en:d8f6f97d-->
::: {.slide title="Visualización de la función dual en el disco unitario"}

<!--en:1ca48427-2-->
[El problema dual]{.kicker}

<!--en:ef3dec2e-->
Cada $\lambda \ge 0$ proporciona una cota inferior válida $q(\lambda) \le p^\star = 8$:

<!--en:b9addcaf-->
- Para $\lambda < 4$, $\mathbf{x}(\lambda)$ queda fuera del disco ($g > 0$).

<!--en:4a46c5ed-->
- Para $\lambda > 4$, $\mathbf{x}(\lambda)$ se atrae estrictamente hacia el interior ($g < 0$).

<!--en:37b63ff7-->
- En $\lambda^\star = 4$, $\mathbf{x}(4) = (0.6, 0.8)$ cae sobre la circunferencia frontera ($g = 0$).

<!--en:f521a4e5-->
::: {.slide title="La función dual de Lagrange es siempre cóncava"}

<!--en:1ca48427-3-->
[El problema dual]{.kicker}

<!--en:0187b497-->
La **función dual de Lagrange** es el ínfimo sin restricciones de $\mathcal{L}$ sobre $\mathbf{x} \in \mathcal{D}$:

<!--en:a91621ee-->
- **Concavidad universal:** Para cada $\mathbf{x}$ fijo, $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ es afín en $(\boldsymbol{\lambda}, \boldsymbol{\nu})$. Como el ínfimo puntual de rectas afines es siempre cóncavo, **$q$ es cóncava incluso cuando el primal es no convexo**.

<!--en:488fad6a-->
::: {.slide title="Dualidad débil y brecha de dualidad"}

<!--en:1ca48427-4-->
[El problema dual]{.kicker}

<!--en:e15cea5a-->
Maximizar la función dual cóncava sobre multiplicadores factibles para el dual ($\boldsymbol{\lambda} \succeq \mathbf{0}$) define el **problema dual** convexo:

<!--en:875372b1-->
- **Demostración en dos líneas de la dualidad débil ($d^\star \le p^\star$):** Para todo $\mathbf{x}$ factible para el primal ($g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$) y todo $(\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu})$ factible para el dual, cada término de penalización cumple $\lambda_i g_i(\mathbf{x}) \le 0$ y $\nu_j h_j(\mathbf{x}) = 0$:
  $$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{z} \in \mathcal{D}}\mathcal{L}(\mathbf{z}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x}) \le f(\mathbf{x})$$

<!--en:78108cda-->
- **Brecha de dualidad y certificados de parada:** La diferencia no negativa $p^\star - d^\star \ge 0$ es la **brecha de dualidad**. Todo par $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ factible para el dual acota de inmediato la suboptimalidad de cualquier candidato $\mathbf{x}$ factible para el primal mediante $f(\mathbf{x}) - p^\star \le f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$.

<!--en:f79c54ae-->
::: {.slide title="Condición de Slater y dualidad fuerte"}

<!--en:ba03859a-->
[Dualidad fuerte]{.kicker}

<!--en:e4ac947e-->
- **Condición de Slater ($\Rightarrow d^\star = p^\star$):** Si el problema primal es convexo ($f, g_i$ convexas, $h_j$ afines) y existe un punto $\bar{\mathbf{x}} \in \mathrm{relint}(\mathcal{D})$ con $g_i(\bar{\mathbf{x}}) < 0$ (para las $g_i$ no afines), $g_i(\bar{\mathbf{x}}) \le 0$ (para las $g_i$ afines) y $h_j(\bar{\mathbf{x}}) = 0$, entonces **se cumple la dualidad fuerte ($d^\star = p^\star$)** y existen multiplicadores duales óptimos $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$.

<!--en:7a1b5090-->
- **Atajo afín:** Cuando todas las desigualdades son lineales o afines (programas lineales, SVM), basta la mera factibilidad.

<!--en:142df958-->
::: {.slide title="Geometría de rectas de soporte en la dualidad fuerte"}

<!--en:ba03859a-2-->
[Dualidad fuerte]{.kicker}

<!--en:861c196b-->
Para una sola desigualdad $g(\mathbf{x}) \le 0$, formar el conjunto epígrafo de valores alcanzables de la restricción y del objetivo:

<!--en:6a1a37d9-->
- **Visualización de $p^\star$ y $q(\lambda)$:** $p^\star$ es la menor altura $t$ de $\mathcal{A}$ sobre el eje vertical $u = 0$. Evaluar $q(\lambda) = \inf_{(u,t)\in\mathcal{A}}(t + \lambda u)$ empuja desde abajo una recta de pendiente $-\lambda$ hasta que sirva de soporte a $\mathcal{A}$; su intercepto en $u = 0$ es $q(\lambda)$.

<!--en:40b4247a-->
- **Por qué funcionan la convexidad y Slater:** La convexidad hace convexo a $\mathcal{A}$ para que exista una recta de soporte en $(0, p^\star)$; el punto de Slater $u = g(\bar{\mathbf{x}}) < 0$ impide que esa recta sea vertical.

<!--en:0bc188e7-->
::: {.slide title="Puntos de silla e intercambio min-max"}

<!--en:ba03859a-3-->
[Dualidad fuerte]{.kicker}

<!--en:ef6d22c8-->
Los óptimos primal y dual son los dos órdenes de un juego min-max sobre $\mathcal{L}$:

<!--en:11695b42-->
- **Equivalencia de punto de silla:** $d^\star = p^\star$ con óptimos alcanzados se cumple si y solo si $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ es un punto de silla ($\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$).

<!--en:369a91ec-->
- **Necesidad de las condiciones KKT:** Minimizar respecto a $\mathbf{x}$ da $\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{0}$, y $d^\star = p^\star$ impone $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$.

<!--en:ed1deffa-->
::: {.slide title="Juegos min-max en aprendizaje profundo: GAN y robustez"}

<!--en:ba03859a-4-->
[Dualidad fuerte]{.kicker}

<!--en:5ccc136e-->
- **Recuperación primal y reducción de dimensión:** Cuando $f$ es estrictamente convexa, $\mathbf{x}^\star = \mathrm{argmin}_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ recupera la solución primal a partir del dual de $n$ variables (p. ej., SVM con núcleo cuando $n \ll d$).

<!--en:d5426d44-->
- **Inestabilidad rotacional en GAN y entrenamiento adversarial:** En un juego bilineal $\min_x\max_y xy$, el descenso-ascenso de gradiente simultáneo multiplica el radio por $\sqrt{1 + \eta^2} > 1$ en cada paso y traza una espiral hacia afuera salvo que se estabilice con extragradiente o amortiguamiento.

<!--en:55b6a930-->
::: {.slide title="Multiplicadores de Lagrange como precios sombra"}

<!--en:cdaeec6a-->
[Sensibilidad y precios]{.kicker}

<!--en:50ad3a7f-->
¿Cuánto mejora el valor óptimo si se relajan las restricciones a $g_i(\mathbf{x}) \le u_i$ y $h_j(\mathbf{x}) = v_j$? Sea $p^\star(\mathbf{u}, \mathbf{v})$ el valor óptimo perturbado:

<!--en:028e0d65-->
- **Cota inferior global de sensibilidad:** Bajo dualidad fuerte con óptimo dual $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$, todo $\mathbf{x}$ factible para $(\mathbf{u}, \mathbf{v})$ satisface:
  $$p^\star(\mathbf{0}, \mathbf{0}) = q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) \le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
  Tomar el ínfimo sobre los $\mathbf{x}$ factibles del problema perturbado produce:
  $$p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$$

<!--en:2ee71d49-->
- **Precio sombra diferencial:** Donde $p^\star(\mathbf{u}, \mathbf{v})$ sea diferenciable en $(\mathbf{0}, \mathbf{0})$,
  $$\lambda_i^\star = -\frac{\partial p^\star}{\partial u_i}(\mathbf{0}, \mathbf{0}), \qquad \nu_j^\star = -\frac{\partial p^\star}{\partial v_j}(\mathbf{0}, \mathbf{0})$$

<!--en:da50e5fc-->
::: {.slide title="Equivalencia entre decaimiento de pesos y presupuestos de norma"}

<!--en:cdaeec6a-2-->
[Sensibilidad y precios]{.kicker}

<!--en:75e10d57-->
Para $\ell(\mathbf{w})$ convexa, añadir una penalización $\ell_2$ traza el mismo camino de soluciones que restringir los pesos a una bola de norma:

<!--en:17c7c1c0-->
- **Estacionariedad KKT idéntica:** Ambos comparten $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$.

<!--en:99d55019-->
- **Correspondencia biyectiva:** El minimizador penalizado $\mathbf{w}_\lambda$ resuelve el problema sobre la bola de radio $r = \|\mathbf{w}_\lambda\|_2$, y el multiplicador de la bola cumple $\lambda^\star = -\partial p^\star/\partial(\tfrac12 r^2)$.

<!--en:18ad2d61-->
::: {.slide title="Verificación numérica: penalización frente a proyección sobre la bola"}

<!--en:cdaeec6a-3-->
[Sensibilidad y precios]{.kicker}

<!--en:754fc022-->
Con una pérdida convexa de mínimos cuadrados $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$ ($30 \times 5$), se resuelve en forma cerrada el problema de regresión ridge penalizado para $\lambda \in \{0.1, 1.0, 10.0\}$, se fija $r = \|\mathbf{w}_\lambda\|_2$ y se ejecuta PGD sobre la bola de radio $r$:

<!--en:2c96b715-->
- PGD sobre la bola de norma recupera la solución penalizada $\mathbf{w}_\lambda$ hasta la precisión de máquina ($10^{-16}$), y el multiplicador obtenido de $-\mathbf{w}^\top\nabla\ell(\mathbf{w})/r^2$ coincide con $\lambda$ en los seis decimales.

<!--en:96041f54-->
::: {.slide title="La conjugada convexa de Fenchel: rectas de soporte"}

<!--en:d2ab5ffe-->
[Conjugadas convexas]{.kicker}

<!--en:65a75c17-->
La **conjugada convexa** (o conjugada de Fenchel) $f^*(\mathbf{y})$ codifica una función $f(\mathbf{x})$ mediante los interceptos de sus hiperplanos de soporte de pendiente $\mathbf{y}$:

<!--en:28214bb8-->
- **Siempre convexa y biconjugación:** $f^*$ es un supremo puntual de funciones afines de $\mathbf{y}$ y, por tanto, siempre es convexa. Si $f$ es propia, cerrada y convexa, entonces $f^{**} = f$.

<!--en:dd0b2ccc-->
- **Desigualdad de Fenchel-Young ($\forall\,\mathbf{x}, \mathbf{y}$):**
  $$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$$
  Para $f$ convexa y diferenciable, la igualdad se cumple si y solo si $\mathbf{y} = \nabla f(\mathbf{x})$.

<!--en:6e5df341-->
::: {.slide title="Cuatro pares esenciales de conjugadas de Fenchel"}

<!--en:d2ab5ffe-2-->
[Conjugadas convexas]{.kicker}

<!--en:1847b3ff-->
- **Cuadráticas:** $\tfrac12\|\mathbf{x}\|_2^2$ es autoconjugada ($\tfrac12\|\mathbf{y}\|_2^2$), y $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ ($\mathbf{A} \succ \mathbf{0}$) tiene por conjugada $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$.

<!--en:7af9ec43-->
- **Exponencial $\leftrightarrow$ entropía:** $f(x) = e^x$ tiene por conjugada $f^*(y) = y\log y - y$ para $y > 0$ (alcanzada en $x^\star = \log y$).

<!--en:149fc90c-->
- **Penalización $\ell_1$ $\leftrightarrow$ caja $\ell_\infty$:** $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ tiene por conjugada $I_{\{\|\mathbf{y}\|_\infty \le \lambda\}}(\mathbf{y})$.

<!--en:775bb9c9-->
::: {.slide title="Duales en una línea para problemas con restricciones lineales"}

<!--en:d2ab5ffe-3-->
[Conjugadas convexas]{.kicker}

<!--en:61bf9ddb-->
Para cualquier problema con restricciones lineales $\min_{\mathbf{x}} f(\mathbf{x})$ sujeto a $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ (o $\mathbf{A}\mathbf{x} = \mathbf{b}$), la función dual $q(\boldsymbol{\lambda})$ se reduce directamente a la conjugada de Fenchel $f^*$:

<!--en:8760bba9-->
- **Ejemplo resuelto (punto más cercano en un semiplano):** Minimizar $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ sujeto a $\mathbf{a}^\top\mathbf{x} \le b$ con $\mathbf{a} = (1, 2)$ ($\|\mathbf{a}\|^2 = 5$) y $b = -1$.

<!--en:8f97ead0-->
- **Dual en una línea mediante $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|_2^2$:**
  $$q(\lambda) = -f^*(-\lambda\mathbf{a}) - b\lambda = -\tfrac12\lambda^2\|\mathbf{a}\|_2^2 - b\lambda = \lambda - \tfrac52\lambda^2 \quad (\lambda \ge 0)$$

<!--en:742ac6eb-->
- Al igualar $q'(\lambda) = 1 - 5\lambda = 0$ se obtiene $\lambda^\star = \tfrac15$, $d^\star = p^\star = \tfrac{1}{10}$ y el óptimo primal $\mathbf{x}^\star = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$.

<!--en:f59a4c1d-->
::: {.slide title="Log-sum-exp y entropía de Shannon negativa"}

<!--en:d2ab5ffe-4-->
[Conjugadas convexas]{.kicker}

<!--en:c9be4cad-->
La conjugada de Fenchel de $\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^n e^{x_i}$ es la entropía de Shannon negativa sobre el símplex de probabilidad $\Delta$:

<!--en:fd0dbf9d-->
- **Ley variacional de la biconjugada ($\mathrm{lse}^{**} = \mathrm{lse}$):** $\mathrm{lse}(\mathbf{x}) = \max_{\mathbf{p} \in \Delta}(\mathbf{p}^\top\mathbf{x} + H(\mathbf{p}))$, alcanzada de forma única en $\mathbf{p}^\star = \mathrm{softmax}(\mathbf{x})$.

<!--en:8ef88646-->
::: {.slide title="Obtención del dual de la máquina de vectores de soporte (SVM)"}

<!--en:158c57bf-->
[Duales resueltos: SVM]{.kicker}

<!--en:f2f8fe4e-->
Para datos linealmente separables $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ con $y_i \in \{\pm 1\}$, la SVM de margen duro maximiza el margen geométrico $2/\|\mathbf{w}\|_2$ al resolver el programa cuadrático convexo:

<!--en:57672f7c-->
- **Formación y minimización del lagrangiano ($\alpha_i \ge 0$):**
  $$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\mathbf{w}\|_2^2 + \sum_{i=1}^n \alpha_i\big(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)$$
  1. **Minimizar respecto a $b$:** $\partial_b\mathcal{L} = -\sum_{i=1}^n \alpha_i y_i = 0$ (en caso contrario, $\inf_b \mathcal{L} = -\infty$).
  2. **Minimizar respecto a $\mathbf{w}$:** $\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{w} - \sum_{i=1}^n \alpha_i y_i \mathbf{x}_i = \mathbf{0} \implies \mathbf{w}^\star = \sum_{i=1}^n \alpha_i^\star y_i \mathbf{x}_i$.

<!--en:c1d32d3d-->
::: {.slide title="Vectores de soporte y el truco del núcleo"}

<!--en:158c57bf-2-->
[Duales resueltos: SVM]{.kicker}

<!--en:3b063b7b-->
Al sustituir $\mathbf{w}^\star = \sum_i \alpha_i^\star y_i \mathbf{x}_i$ y $\sum_i \alpha_i y_i = 0$ en $\mathcal{L}$ se obtiene el **dual de la SVM**:

<!--en:3d50d0bf-->
- **Dispersidad de los vectores de soporte:** Por holgura complementaria, $\alpha_i^\star > 0$ solo en los puntos activos sobre el margen $y_i(\mathbf{w}^{\star\top}\mathbf{x}_i + b^\star) = 1$.

<!--en:f780dc02-->
- **Truco del núcleo:** El entrenamiento y la predicción dependen de $\mathbf{x}_i$ únicamente a través de productos internos $\mathbf{x}_i^\top\mathbf{x}_j \mapsto k(\mathbf{x}_i, \mathbf{x}_j)$.

<!--en:3207b5fb-->
::: {.slide title="Resolución del dual de la SVM por ascenso de gradiente proyectado"}

<!--en:158c57bf-3-->
[Duales resueltos: SVM]{.kicker}

<!--en:0ed65246-->
Incorporar el término constante $b$ en $\tilde{\mathbf{w}} = (\mathbf{w}, b)$ con $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$ convierte el dual en $\max_{\boldsymbol{\alpha} \succeq \mathbf{0}}\big(\mathbf{1}^\top\boldsymbol{\alpha} - \tfrac12\boldsymbol{\alpha}^\top\mathbf{Q}\boldsymbol{\alpha}\big)$ sobre el ortante no negativo, resuelto por ascenso de gradiente proyectado:

<!--en:b00c4e70-->
- Los $4$ multiplicadores positivos tienen margen $1.0000$, y $p^\star = d^\star = 41/98 \approx 0.418367$ con brecha $10^{-16}$.

<!--en:c10b61ee-->
::: {.slide title="Asignación de potencia por llenado de agua entre canales"}

<!--en:bc8a5ac0-->
[Duales resueltos: llenado de agua]{.kicker}

<!--en:c11bcb6d-->
Repartir la potencia total $P > 0$ entre $n$ canales con niveles de ruido de fondo $N_i > 0$ para maximizar la capacidad de Shannon total:

<!--en:c63d1530-->
- **Estacionariedad KKT:** Con multiplicador $\nu$ en $\sum_i P_i = P$ y $\lambda_i \ge 0$ en $-P_i \le 0$ ($\lambda_i P_i = 0$), la estacionariedad exige $\frac{1}{N_i + P_i} = \nu - \lambda_i$.

<!--en:d9cce500-->
- **Nivel de agua uniforme $\theta = 1/\nu^\star$:** Los canales activos se llenan hasta $\theta$ ($P_i^\star = \max(\theta - N_i,\, 0)$), donde $\theta$ resuelve:
  $$\sum_{i=1}^n \max(\theta - N_i,\, 0) = P$$

<!--en:142662f4-->
::: {.slide title="Verificación del llenado de agua y su precio sombra"}

<!--en:bc8a5ac0-2-->
[Duales resueltos: llenado de agua]{.kicker}

<!--en:325c41bb-->
Con niveles de ruido de fondo $\mathbf{N} = (0.1, 0.4, 0.8, 1.6, 2.5)$ y presupuesto total $P = 3.0$, la bisección halla el nivel de agua $\theta$ y verifica que el multiplicador de Lagrange $\nu^\star = 1/\theta$ iguala la capacidad marginal $\mathrm{d}U^\star / \mathrm{d}P$:

<!--en:3292990f-->
- Los tres canales menos ruidosos se llenan hasta $N_i + P_i^\star = \theta = 1.433333$, los dos canales ruidosos ($N_i > \theta$) permanecen secos ($P_4^\star = P_5^\star = 0$), y $\nu^\star = 1/\theta = 0.697674$ coincide con $\mathrm{d}U^\star/\mathrm{d}P$ en seis cifras.

<!--en:23951907-->
::: {.slide title="Cuando falla la dualidad fuerte: una brecha de dualidad explícita"}

<!--en:87f9b99b-->
[Dualidad no convexa]{.kicker}

<!--en:70c8d4fc-->
Para ver por qué la convexidad es necesaria para la dualidad fuerte, minimizar el objetivo *cóncavo* $f(x) = -x^2$ sobre $\mathcal{D} = [0, 1]$ sujeto a $g(x) = x - \tfrac12 \le 0$ ($p^\star = f(\tfrac12) = -\tfrac14$):

<!--en:e61145f4-->
- Aunque $x = 1/4$ es estrictamente factible ($g(1/4) = -1/4 < 0$), la no convexidad deja una brecha de dualidad estricta $p^\star - d^\star = 1/4$.

<!--en:72a18dda-->
::: {.slide title="Repaso de conceptos: cotas duales, precios y niveles de agua"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:aad51b96-->
Comprobar la comprensión de los certificados duales, los precios sombra y el llenado de agua:

<!--en:24bd50c0-->
1. En el problema de recorte al disco ($p^\star = 8$), un algoritmo se detiene en un punto factible con $f(\mathbf{x}) = 8.01$. Sin hallar $\lambda^\star = 4$, ¿qué cota de suboptimalidad certifica el multiplicador no optimizado $\lambda = 3$ ($q(3) = 7.875$)?

<!--en:fa0e6d78-->
2. El recorte de $(3, 4)$ al disco unitario ($\tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$) tiene $p^\star(0) = 8$ y multiplicador óptimo $\lambda^\star = 4$. Si se relaja la restricción en $u = \tfrac12$ (ampliando el disco a radio $r = \sqrt{2}$), ¿qué cota inferior sobre $p^\star(\tfrac12)$ garantiza el precio sombra y cómo se compara con el verdadero $p^\star(\tfrac12)$?

<!--en:4a34f4e3-->
3. En el llenado de agua con niveles de ruido de fondo $(0.1, 0.4, 0.8, 1.6, 2.5)$, ¿cómo se calcula a mano el nivel de agua exacto $\theta = 1.433333$ para $P = 3$?

<!--en:e41de942-->
**Respuestas:** **(1)** La dualidad débil garantiza $p^\star \ge q(3) = 7.875$, lo que certifica de inmediato que $f(\mathbf{x}) - p^\star \le 8.01 - 7.875 = \mathbf{0.135}$. **(2)** La cota global de sensibilidad garantiza $p^\star(\tfrac12) \ge p^\star(0) - \lambda^\star u = 8 - 4(\tfrac12) = \mathbf{6.00}$. El nuevo óptimo exacto es $\tfrac12(5 - \sqrt{2})^2 \approx \mathbf{6.43} > 6.00$. **(3)** Si se supone que los $3$ canales menos ruidosos están activos, $\sum_{i=1}^3(\theta - N_i) = 3\theta - (0.1 + 0.4 + 0.8) = 3 \implies 3\theta = 4.3 \implies \theta = \mathbf{4.3/3 \approx 1.4333}$, lo cual es coherente, ya que $0.8 < 1.4333 < 1.6$.

<!--en:2c677b90-->
::: {.slide title="Resumen: dualidad lagrangiana y conjugadas"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:ac4e390e-->
| Concepto / Teorema | Enunciado matemático | Hipótesis requeridas | Significado práctico |

<!--en:3f9e48a0-->
| **Función dual de Lagrange $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$** | $\inf_{\mathbf{x} \in \mathcal{D}}\big(f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})\big)$ | Ninguna | Siempre cóncava en $(\boldsymbol{\lambda}, \boldsymbol{\nu})$, incluso con primal no convexo |

<!--en:8503bd9b-->
| **Dualidad débil** | $d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ | Ninguna | Cualquier $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ factible para el dual certifica una cota inferior de $p^\star$ |

<!--en:32eadba3-->
| **Dualidad fuerte (Slater)** | $d^\star = p^\star$ y punto de silla de $\mathcal{L}$ | Primal convexo + punto interior estricto $\bar{\mathbf{x}}$ | Brecha de dualidad nula; condiciones KKT necesarias y suficientes |

<!--en:f2c8c8ba-->
| **Precios sombra** | $p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$ | Dualidad fuerte ($d^\star = p^\star$) | $\lambda_i^\star = -\partial p^\star/\partial u_i$; equipara el decaimiento de pesos con un presupuesto de norma |

<!--en:25c79312-->
| **Conjugada de Fenchel $f^*(\mathbf{y})$** | $\sup_{\mathbf{x}}(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x}))$; $\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$ | $f^{**} = f$ si es propia, cerrada y convexa | El dual con restricciones lineales es $-f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$; $\mathrm{lse}^* = -H$ |
