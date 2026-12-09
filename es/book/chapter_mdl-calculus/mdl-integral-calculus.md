<!--en:81957c7e-->
# Cálculo integral

<!--en:73387004-->
En capítulos anteriores utilizamos variables aleatorias continuas sin
preguntarnos cómo se calculan sus probabilidades. Describimos una distribución
normal mediante su densidad
(:numref:`subsec_normal_distribution_and_squared_loss`), escribimos una pérdida
esperada como un promedio sobre esa densidad y dimos ambas por sentadas. En
esta sección nos preguntamos cómo sumar una magnitud distribuida de forma
continua sobre un intervalo.

<!--en:5dd8cefa-->
La distribución normal estándar, la conocida curva de campana, muestra por qué
la suma continua requiere cuidado. Una variable aleatoria normal estándar $Z$
tiene densidad $p(z)=e^{-z^2/2}/\sqrt{2\pi}$. En $z=0$ la curva alcanza una
altura $p(0)\approx 0.40$, pero la probabilidad de caer exactamente en cero es
$P(Z=0)=0$, y lo mismo ocurre con cualquier otro punto aislado. Los intervalos,
en cambio, sí tienen probabilidad: $P(-1\le Z\le 1)\approx 0.68$.
Geométricamente, ese número es el área bajo $p$ entre $-1$ y $1$, y
$1/\sqrt{2\pi}$ es la constante que hace que el área total bajo la curva sea
igual a $1$. ¿De dónde proviene $\sqrt{2\pi}$ y cómo calculamos $0.68$?

<!--en:e7ee3c58-->
Estas preguntas van mucho más allá de la curva de campana. Toda probabilidad y
toda pérdida esperada sobre una variable continua es un área de este tipo.
Entrenar un modelo mediante muestreo aleatorio, como hacen los autocodificadores
variacionales y los métodos de gradiente de política, requiere además derivar un
área así respecto a un parámetro del modelo.

<!--en:c8aae28d-->
La estrategia es sencilla: dividir el área en franjas delgadas, sumar sus áreas
y hacer que la anchura de las franjas tienda a cero. El límite es la integral. El
teorema fundamental del cálculo sustituye entonces esta suma infinita por la
operación inversa de la derivación, lo que resuelve la mayoría de las
integrales en una sola línea. Sin embargo, no resuelve la curva de campana,
cuya constante de normalización $\sqrt{2\pi}$ exige dar un rodeo por dos
dimensiones. Tres resultados articulan la sección: el teorema fundamental
(:eqref:`eq_mdl-ftc`), la fórmula de cambio de variables en varias dimensiones
(:eqref:`eq_mdl-change_var_nd`) y la integral gaussiana
(:eqref:`eq_mdl-gaussian-integral`). Si ya domina el cálculo de primer año,
puede pasar directamente a la :numref:`subsec_mdl-improper-integrals`. Derivar
una integral respecto a un parámetro se apoya en todas estas herramientas y
tiene su propia sección en la :numref:`sec_mdl-expectation-gradients`. Dejamos
fuera la teoría de la medida y la integral de Lebesgue, y remitimos a quienes
deseen profundizar a la :numref:`sec_mdl-calculus-further-reading`.

<!--en:2211b404-->
## La integral definida

<!--en:af6782fc-->
### Sumas de Riemann

<!--en:967307db-->
Una densidad de probabilidad expresa la probabilidad por unidad de longitud, de
modo que en un intervalo corto de anchura $\epsilon$ la probabilidad es
aproximadamente la densidad multiplicada por la anchura. En un intervalo más
largo, lo dividimos en franjas delgadas, multiplicamos la altura por la anchura
en cada franja y sumamos los resultados. Nada en esta idea es exclusivo de las
densidades: la misma receta funciona para cualquier función.

<!--en:0ade4caf-->
Empecemos con un caso que podemos resolver a mano. Tomemos $f(x)=x^2$ en
$[0,1]$ y dividamos el intervalo en $N$ franjas de igual anchura
$\epsilon=1/N$. En la $i$-ésima franja $[i/N,(i+1)/N]$, aproximamos el área
mediante un rectángulo cuya altura es el valor de $f$ en el extremo izquierdo,
$(i/N)^2$. Al sumar los $N$ rectángulos obtenemos

<!--en:93004c0d-->
donde el paso intermedio utiliza la identidad clásica
$\sum_{i=0}^{N-1}i^2=(N-1)N(2N-1)/6$. A medida que crece $N$, las sumas de
rectángulos convergen a $\tfrac13$ con una diferencia respecto al límite de
aproximadamente $\tfrac1{2N}$, un error de primer orden en la anchura
$\epsilon$ de las franjas.

<!--en:2e9ddb04-->
La función auxiliar `left_sum` implementa esta **regla del extremo izquierdo**
para cualquier función $f$: divide $[a,b]$ en franjas de anchura $\epsilon$ y
evalúa $f$ en el extremo izquierdo de cada franja, como muestra la
:numref:`fig_mdl-riemann`. Utilizaremos `left_sum` para todas las sumas sobre
cuadrícula de esta sección; empezaremos con una comprobación rápida sobre $x^2$.

<!--en:e08dedd3-->
Las sumas numéricas coinciden con la fórmula cerrada en todos los dígitos
impresos.

<!--en:a9584cc3-->
**La definición.** Nada en esta construcción exige franjas de igual anchura ni
extremos izquierdos. De forma más general, una *partición*
$P:a=x_0<x_1<\cdots<x_N=b$ divide $[a,b]$ en subintervalos, una *etiqueta*
$\xi_i\in[x_{i-1},x_i]$ elige un punto de muestra dentro de cada franja y la
*norma* $\|P\|=\max_i(x_i-x_{i-1})$ mide la anchura de la franja más ancha. Una
función acotada $f$ es **integrable según Riemann** en $[a,b]$ si existe un
único número $I$ al que se aproxima toda suma etiquetada cuando la norma tiende
a cero, con independencia de cómo se elijan las etiquetas:

<!--en:8e16c1b6-->
En resumen, la integral definida es el límite común de las sumas de franjas
cuando estas se hacen arbitrariamente delgadas. El cálculo a mano anterior
establece que $\int_0^1x^2\,dx=\tfrac13$. Toda función continua en $[a,b]$ es
integrable según Riemann, al igual que toda función acotada con un número
finito de discontinuidades de salto :cite:`Rudin.1976`. Algunas funciones
acotadas patológicas, como la función indicadora de los números racionales,
carecen de integral de Riemann; la integral de Lebesgue
(:numref:`sec_mdl-calculus-further-reading`) extiende la integración a ellas y
coincide con la integral de Riemann siempre que esta existe.

<!--en:4ff489cd-->
Dos propiedades elementales se deducen directamente de la definición y
sustentarán las demostraciones que siguen. En primer lugar, la integral es
**monótona**: si $f\le g$ en todo $[a,b]$, entonces cada suma etiquetada de $f$
es menor o igual que la suma etiquetada correspondiente de $g$, y al tomar
límites se conserva la desigualdad, de modo que
$\int_a^b f\,dx\le\int_a^b g\,dx$. En segundo lugar, es **aditiva sobre
subintervalos**: para cualesquiera $a\le b\le c$,
$\int_a^c f\,dx=\int_a^b f\,dx+\int_b^c f\,dx$, porque toda partición que
incluya el punto $b$ se divide de forma exacta en una partición de $[a,b]$ y
otra de $[b,c]$.

<!--en:2bba8b76-->
**El ejemplo de la sección.** Hasta llegar a la integral gaussiana,
mantendremos un ejemplo concreto a lo largo de la sección:

<!--en:776f4223-->
Veremos por qué su valor es $\tfrac12\log5$ en cuanto establezcamos la regla de
evaluación (:eqref:`eq_mdl-ftc-eval`). La :numref:`fig_mdl-riemann` ilustra los
rectángulos de extremo izquierdo bajo esta curva para tres anchuras de franja.

<!--en:d4d913a1-->
![Rectángulos de extremo izquierdo bajo $f(x)=x/(1+x^2)$ en $[0,2]$ para anchuras de franja $\epsilon=0.5$, $0.2$ y $0.05$. Cada franja toma la altura de $f$ en su extremo izquierdo, y las sumas de rectángulos se aproximan al área $\tfrac12\log 5$ cuando $\epsilon\to0$.](../img/mdl-cal-riemann.svg)

<!--en:33d74fb0-->
¿Con qué rapidez convergen las sumas por la izquierda a $\tfrac12\log5$? Para
$x^2$ en $[0,1]$, el error era $\tfrac1{2N}=\tfrac\epsilon2$. Si la
convergencia de primer orden es lo habitual, hacer las franjas diez veces más
delgadas debería reducir el error en un factor de diez. Comprobémoslo
imprimiendo el error junto a $0.2\,\epsilon$.

<!--en:2246bccb-->
Cada vez que $\epsilon$ se reduce en un factor de diez, el error también se
reduce diez veces, y cada suma queda por debajo del valor exacto. La constante
$0.2$ resulta ser la mitad de $f(2)-f(0)=0.4$. No es casualidad: deduciremos la
fórmula que lo explica en cuanto dispongamos del teorema fundamental.

<!--en:20ce65d1-->
### Área con signo

<!--en:42f8d280-->
Los rectángulos situados por debajo del eje horizontal tienen altura negativa
$f(\xi_i)<0$ y entran en la suma de Riemann con signo menos. Por tanto, la
integral mide el área *con signo*: las regiones donde $f<0$ contribuyen
negativamente, como en $\int_0^1(-1)\,dx=-1$. Por convención, integrar de
derecha a izquierda también cambia el signo del resultado:
$\int_b^a f\,dx=-\int_a^b f\,dx$. Esta convención garantiza que la aditividad se
cumpla con independencia del orden de $a$, $b$ y $c$. La
:numref:`fig_mdl-signed-area` ilustra ambas convenciones sobre una misma curva.

<!--en:dd655c43-->
![Área con signo. Los lóbulos por encima del eje cuentan positivamente y el lóbulo por debajo cuenta negativamente, de modo que $\int_a^b f$ suma las regiones sombreadas con sus signos; invertir los límites recorre la misma área de derecha a izquierda y cambia el signo del total.](../img/mdl-cal-signed-area.svg)

<!--en:3e4441c9-->
## El teorema fundamental

<!--en:8b88b7d2-->
### El teorema

<!--en:2b543337-->
Sumar franjas dio $\tfrac13$ para $x^2$ solo porque $\sum i^2$ tiene una forma
cerrada. En el ejemplo que seguimos a lo largo de la sección, la suma por la
izquierda es $\sum_i\epsilon\cdot i\epsilon/(1+i^2\epsilon^2)$, y ninguna
identidad algebraica permite simplificarla. Necesitamos una manera de evaluar
integrales sin sumar franjas en absoluto.

<!--en:cb3d5695-->
La clave consiste en tratar el límite superior como una variable. Fijamos un
punto base $a$ y definimos la **función de área acumulada**

<!--en:e90860c0-->
que registra el área con signo acumulada desde $a$ hasta $x$. Esta sola función
codifica toda integral definida de $f$: por aditividad, el área sobre cualquier
intervalo $[x_1,x_2]$ es la diferencia de dos áreas acumuladas,

<!--en:0cad1a8f-->
como muestra la :numref:`fig_mdl-area-subtract`. Encontrar $F$ resuelve, por
tanto, todo el problema.

<!--en:fff7de60-->
![El área bajo $f$ desde $x_1$ hasta $x_2$ como la diferencia de dos áreas acumuladas desde el punto base $a$ en el borde izquierdo de la gráfica: $\int_{x_1}^{x_2} f\,dx=\int_a^{x_2} f\,dx-\int_a^{x_1} f\,dx$.](../img/mdl-cal-sub-area.svg)

<!--en:28ae0544-->
¿Cómo cambia $F$ cuando desplazamos $x$ ligeramente hacia la derecha? La
:numref:`fig_mdl-ftc-sliver` muestra el área acumulada hasta $x$ junto con la
franja delgada de anchura $\epsilon$ que se añade al pasar a $x+\epsilon$. Esa
franja es casi un rectángulo de altura $f(x)$, de modo que
$F(x+\epsilon)-F(x)\approx\epsilon f(x)$. Dividir por $\epsilon$ sugiere que
$F'(x)=f(x)$.

<!--en:235afbdb-->
![El área acumulada $F(x)$ bajo $f(y)=y/(1+y^2)$ desde $a=0$ hasta $x=1.2$ (claro), y la franja añadida al avanzar hasta $x+\epsilon$ (oscuro). La franja se aproxima al rectángulo discontinuo de altura $f(x)$, por lo que $F(x+\epsilon)-F(x)\approx\epsilon f(x)$.](../img/mdl-cal-ftc-sliver.svg)

<!--en:e11e10e8-->
**Teorema (teorema fundamental del cálculo).** *Sea $f$ integrable según
Riemann en $[a,b]$, sea $F(x)=\int_a^x f(y)\,dy$ y supongamos que $f$ es
continua en un punto $x\in(a,b)$. Entonces $F$ es diferenciable en $x$ y*

<!--en:168c283b-->
*En otras palabras, la tasa a la que se acumula el área es igual a la altura
actual de la curva.*

<!--en:e2549c0c-->
**Demostración.** Desplacemos $x$ en $\epsilon>0$ y observemos el área añadida.
Por la :eqref:`eq_mdl-area-fn` y la aditividad, el cambio consiste en una sola
franja,

<!--en:bd2f9058-->
Sean $m_\epsilon = \inf_{[x,x+\epsilon]} f$ y
$M_\epsilon = \sup_{[x,x+\epsilon]} f$ las cotas constantes más ajustadas de $f$
en esta franja; ambas son finitas porque toda función integrable está acotada.
Como $m_\epsilon\le f\le M_\epsilon$ en todo $[x,x+\epsilon]$, la monotonía de
la integral encierra el área de la franja entre dos rectángulos de anchura
$\epsilon$:

<!--en:54357a0c-->
Dividamos ahora por $\epsilon$. Como $f$ es continua en $x$, para cualquier
$\delta>0$, el intervalo completo $[x,x+\epsilon]$ queda finalmente contenido en
la región donde $|f(y)-f(x)|<\delta$. Por consiguiente, tanto $m_\epsilon$ como
$M_\epsilon$ convergen a $f(x)$ cuando $\epsilon \to 0$, y el acotamiento obliga
a que $\lim_{\epsilon\to 0}\frac{F(x+\epsilon)-F(x)}{\epsilon}=f(x)$. Cuando
$\epsilon<0$, la franja queda a la izquierda de $x$, y rigen las mismas cotas
porque ambos cambios de signo se cancelan en el cociente de diferencias. Ese límite
es $F'(x)$. $\blacksquare$

<!--en:c0757783-->
Observemos que la demostración solo empleó la monotonía y la aditividad, las dos
propiedades extraídas de la definición. El teorema convierte el problema de
hallar un área en el problema de encontrar una **primitiva**, una función $G$
que satisface $G'=f$, la cual a menudo se lee directamente de la tabla de
derivadas de la :numref:`sec_mdl-derivative_table`. Cualquier primitiva
proporciona la integral definida mediante la **regla de evaluación**: *si $f$ es
continua en $[a,b]$ y $G'=f$ en todo $[a,b]$, entonces*

<!--en:b85506ac-->
¿Por qué sirve cualquier primitiva y no solo $F$? Porque $F$ y $G$ comparten
la misma derivada $f$ en $(a,b)$, así que su diferencia $G-F$ tiene derivada
cero y debe ser constante por el teorema del valor medio
(:numref:`sec_mdl-mvt`). Esa constante aditiva se cancela en
$G(b)-G(a)=F(b)-F(a)=\int_a^b f\,dx$.

<!--en:8d02e0d5-->
El requisito «en todo $[a,b]$» es esencial. Como $(-1/x)'=x^{-2}$, aplicar la
regla sin más da $\int_{-1}^1x^{-2}\,dx=[-1/x]_{-1}^1=-2$, una respuesta
negativa para un integrando estrictamente positivo. La regla no se aplica aquí
porque $G'=f$ falla en $x=0$, donde ninguna de las dos funciones está definida;
de hecho, la integral diverge (:numref:`subsec_mdl-improper-integrals`).

<!--en:7a88cc9f-->
Leída al revés, toda fórmula de derivación se convierte en una integral:
$(y^3)'=3y^2$ da $\int_0^1y^2\,dy=\tfrac13$ sin necesidad de una sola franja, y
$(e^t)'=e^t$ da $\int_0^xe^t\,dt=e^x-1$. En el ejemplo que seguimos a lo largo de
la sección, probemos con $G(x)=\tfrac12\log(1+x^2)$. Por la regla de la cadena,
$G'(x)=\tfrac12\cdot\frac{2x}{1+x^2}=\frac{x}{1+x^2}$, de modo que

<!--en:dda8efd9-->
lo que confirma el límite al que se aproximaban nuestras sumas de Riemann.

<!--en:300688aa-->
**El error de la regla del extremo izquierdo.** La regla de evaluación también
explica de dónde salió la constante $0.2$ en el error de la suma por la
izquierda. En la franja que comienza en $x_i$, un desarrollo de primer orden da
$f(x)\approx f(x_i)+f'(x_i)(x-x_i)$. Al integrar sobre $[x_i,x_i+\epsilon]$ se
ve que el área real de la franja supera a su rectángulo $\epsilon f(x_i)$ en
aproximadamente $\tfrac{\epsilon^2}2f'(x_i)$. Sumar estos excesos triangulares
en todas las franjas produce $\tfrac\epsilon2$ multiplicado por una suma por la
izquierda de $f'$, que aproxima
$\tfrac\epsilon2\int_a^bf'\,dx=\tfrac\epsilon2(f(b)-f(a))$. A primer orden en
$\epsilon$,

<!--en:31ed91a8-->
Para $x^2$ en $[0,1]$ esto da $-\tfrac\epsilon2=-\tfrac1{2N}$, lo que coincide
con el término principal del error que hallamos a mano. En el ejemplo de la
sección, $f(0)=0$ y $f(2)=0.4$ dan $-0.2\,\epsilon$. Esta estimación pertenece
más al análisis numérico que al cálculo puro, pero explica el error residual en
otros tres experimentos de esta sección y sirve como nivel de referencia frente
al cual se evalúa el muestreo aleatorio en la :numref:`subsec_mdl-monte-carlo`.

<!--en:d1600935-->
En realidad, el teorema fundamental afirma más que $\int_0^2f=G(2)-G(0)$: la
función de área acumulada $F(x)$ debe ser igual a $G(x)-G(0)$ en todo $x$.
Comprobémoslo calculando $F$ como una suma acumulada por la izquierda en $[0,2]$
y comparándola con $G(x)-G(0)$ en cada punto de la cuadrícula. Ambas no
coincidirán hasta la precisión de máquina, porque la suma por la izquierda en
$[0,x]$ arrastra el sesgo $\tfrac\epsilon2\bigl(f(0)-f(x)\bigr)$. Ese sesgo
alcanza su máximo donde $f$ tiene su pico, en $x=1$ donde $f(1)=\tfrac12$, por
lo que la discrepancia máxima en todo el intervalo debe ser $\tfrac\epsilon4$.

<!--en:771398f4-->
Para cada anchura de franja, la discrepancia máxima es $\tfrac\epsilon4$, tal
como se predijo. La suma acumulada sigue a la primitiva en todo el intervalo,
no solo en el extremo derecho $x=2$.

<!--en:8e74dd3a-->
### Integrales impropias

<!--en:6eadbc44-->
Las densidades normal, exponencial y muchas otras densidades de probabilidad
viven en dominios no acotados, mientras que la :eqref:`eq_mdl-riemann` define
integrales solo sobre un intervalo finito $[a,b]$. Extendemos la definición de
la misma manera en que la construimos: tomando un límite. La **integral
impropia** sobre $[a,\infty)$ es

<!--en:5dc23f38-->
el área acumulada hasta $b$ en el límite cuando $b$ crece sin cota. Si este
límite existe y es finito, la integral *converge*; en caso contrario, *diverge*.
Para integrar sobre toda la recta real, dividimos $\int_{-\infty}^\infty f\,dx$
en cualquier punto conveniente en dos integrales impropias unilaterales, y
*ambas* deben converger de forma independiente. Un límite simétrico no basta:
$\int_{-b}^b x\,dx=0$ para todo $b$, pero $\int_0^\infty x\,dx=\infty$, de modo
que $\int_{-\infty}^\infty x\,dx$ no existe.

<!--en:9cf0fe3f-->
La ley de potencias $x^{-s}$ (con exponente $s>0$) es la referencia habitual
para decidir si una cola decae lo bastante rápido como para encerrar un área
finita. Al aplicar la regla de evaluación en $[1,b]$ y tomar $b\to\infty$
obtenemos

<!--en:32554d86-->
(En $s=1$ la expresión toma la forma $0/0$; la integral definida es $\log b$,
que es el límite de la fórmula cuando $s\to 1$ y diverge cuando $b\to\infty$).
Así, $\int_1^\infty x^{-2}\,dx=1$ mientras que $\int_1^\infty x^{-1}\,dx=\infty$:
la línea divisoria entre el área finita y la infinita se sitúa exactamente en
$s=1$.

<!--en:e894816c-->
Las leyes de potencias son las distribuciones canónicas **de colas pesadas**
(:numref:`sec_mdl-random_variables`, donde también se examina cómo afectan las
colas pesadas a los promedios). Para una densidad con cola $p(x)\propto x^{-s}$,
la constante de normalización es finita solo cuando $s>1$, y la media, que se
comprueba aplicando el mismo criterio a $x\cdot x^{-s}=x^{1-s}$, es finita solo
cuando $s>2$.

<!--en:f39f6695-->
El mismo recurso al límite permite tratar un integrando que diverge en un
extremo: $\int_0^1 f\,dx=\lim_{a\to0^+}\int_a^1 f\,dx$. Para la ley de potencias
$x^{-s}$, la condición se invierte:

<!--en:702f2a49-->
mientras que la integral diverge para $s\ge1$. En $s=\tfrac12$, por ejemplo,
$x^{-1/2}$ se dispara hacia infinito en $0$, pero el área bajo la curva es solo
$2$. Cerca del infinito, una ley de potencias debe caer más rápido que $1/x$
para tener área finita; cerca de cero, debe crecer más despacio que $1/x$.

<!--en:b26a8fb9-->
Cuando aproximamos numéricamente una integral impropia, intervienen dos errores
distintos: recortamos el dominio en un $b$ finito y sumamos franjas de anchura
finita $\epsilon$. En $\int_0^\infty e^{-x}\,dx = 1$, podemos separarlos. A
continuación imprimimos la integral parcial exacta
$\int_0^b e^{-x}\,dx = 1-e^{-b}$ (obtenida de la primitiva $-e^{-x}$) junto a
una suma por la izquierda con $\epsilon = 10^{-3}$.

<!--en:c1435161-->
Las integrales parciales exactas convergen a $1$ con rapidez: el *error de
truncamiento* por detenerse en $b$ es $e^{-b}$, ya por debajo de la sexta cifra
decimal en $b=20$. Sin embargo, las sumas por la izquierda se estabilizan cerca
de $1.0005$ en lugar de $1$. Ese residuo es el *error de discretización*, el
sesgo de la regla del extremo izquierdo
$\tfrac{\epsilon}{2}\bigl(f(0)-f(b)\bigr)\to\tfrac{\epsilon}{2}=0.0005$. A orden
principal, ambos errores se suman: aumentar $b$ elimina el error de
truncamiento, mientras que reducir $\epsilon$ elimina el error de
discretización.

<!--en:4c957a4a-->
### Integración por partes

<!--en:6b0f29d6-->
Cada regla de derivación, leída a través de la regla de evaluación, produce una
regla de integración correspondiente. La regla del producto se convierte en la
integración por partes.

<!--en:27a6f6bf-->
Para funciones continuamente diferenciables $u$ y $v$ en $[a,b]$,

<!--en:ad961390-->
donde $[\,h(x)\,]_a^b$ abrevia $h(b)-h(a)$. La demostración ocupa una línea: por
la regla del producto, $uv$ es una primitiva de $u'v + uv'$, de modo que la
:eqref:`eq_mdl-ftc-eval` da $\int_a^b (u'v + uv')\,dx = [\,u(x)v(x)\,]_a^b$, y al
restar $\int_a^b u'v\,dx$ en ambos miembros se obtiene la :eqref:`eq_mdl-parts`.

<!--en:7e7f1d5d-->
Esta fórmula traslada una derivada de un factor al otro a costa de un término de
frontera. Resulta ventajosa siempre que el nuevo integrando $u'v$ sea más
sencillo que $uv'$. Al elegir $u(x)=x$ y $v'(x)=e^{-x}$ (por lo que $u'=1$ y
$v=-e^{-x}$), aplicar la :eqref:`eq_mdl-parts` en $[0,b]$ y hacer $b\to\infty$,
obtenemos

<!--en:818d9f3f-->
El término de frontera se anula porque $x e^{-x}\to 0$ en ambos extremos, lo que
deja la integral impropia que acabamos de evaluar. Esta integral es la media de
la distribución exponencial (:numref:`sec_mdl-distributions`).

<!--en:7d820ae9-->
Como las esperanzas son integrales de productos, un recurso recurrente en
probabilidad y aprendizaje automático consiste en trasladar una derivada desde
un factor intratable hacia uno tratable. La curva de campana muestra esta
técnica en su forma más limpia. Consideremos el peso de campana sin normalizar
$w(z)=e^{-z^2/2}$, que satisface $w'(z)=-z\,w(z)$. Sea $g$ continuamente
diferenciable con $g(z)w(z)\to0$ cuando $z\to\pm\infty$, y supongamos que las dos
integrales siguientes convergen. Al integrar por partes en $[-a,b]$ y tomar
después $a\to\infty$ y $b\to\infty$ por separado, obtenemos

<!--en:49d13c7a-->
Bajo el peso de campana, multiplicar por $z$ tiene el mismo efecto que derivar
$g$. Ambas hipótesis se cumplen para todo polinomio $g$. Tomar $g(z)=z$ da
$\int z^2 w\,dz=\int w\,dz$: la media de $z^2$ bajo el peso de campana es $1$,
sea cual sea el valor de la constante de normalización $\int w\,dz$
(demostraremos que es $\sqrt{2\pi}$ en la :eqref:`eq_mdl-normal-normalizer`).
Tomar $g(z)=z^3$ da $\int z^4 w\,dz=3\int z^2 w\,dz=3\int w\,dz$, así que la
media de $z^4$ es $3$. Una vez normalizado $w$ para obtener la densidad normal
estándar $p=w/\sqrt{2\pi}$, esto se convierte en
$\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$, conocida como la identidad de Stein
para la normal estándar. Trasladar una derivada desde un factor desconocido hacia
uno conocido es también el paso clave detrás del score matching
(:numref:`sec_mdl-score-matching-diffusion-flow`, :cite:`Hyvarinen.2005`). En
$\mathbb{R}^d$, la regla correspondiente traslada una divergencia en lugar de una
derivada unidimensional; la :numref:`sec_mdl-dyn-vector-calculus` introduce la
divergencia, el laplaciano y esa identidad multivariable donde se necesitan por
primera vez.

<!--en:de0b02a1-->
### Sustitución

<!--en:abb50eeb-->
Leer la regla de la cadena al revés a través de la regla de evaluación produce
la regla de sustitución. Supongamos que $u$ es continuamente diferenciable en
$[a,b]$ y que $f$ es continua en un intervalo que contiene a $u([a,b])$, con
primitiva $G$. Por la regla de la cadena, $(G\circ u)'(x)=f(u(x))\,u'(x)$, de
modo que

<!--en:b05fe747-->
Leída de derecha a izquierda, esta es la **fórmula de cambio de variables**

<!--en:ae4e6292-->
En otras palabras, una integral en $y$ se puede reescribir como una integral en
$x$ siempre que multipliquemos el integrando por el factor de estiramiento local
$du/dx$. Observemos que $u$ ni siquiera necesita ser monótona.

<!--en:3389df6d-->
Una sola franja delgada hace transparente el factor de estiramiento. Dividamos
$[a,b]$ en franjas de anchura $\epsilon$. La aplicación $u$ lleva la franja en
$x$ a una franja de anchura aproximadamente $\epsilon\,u'(x)$ en $y=u(x)$, donde
la curva tiene altura $f(y)=f(u(x))$. Su área es, por tanto,
$f(u(x))\,u'(x)\,\epsilon$, que es la cantidad que suma la integral en $x$
(:numref:`fig_mdl-rect-transform`).

<!--en:6d9d886b-->
![Una franja delgada bajo la sustitución $y=u(x)$. A la izquierda, el lado de $x$ (el miembro derecho de la fórmula): una franja de anchura $\epsilon$ en $x$ y altura $f(u(x))$. A la derecha, el lado de $y$: su imagen, de anchura $\epsilon\,u'(x)$ y la misma altura. Igualar ambas áreas requiere el factor $du/dx$.](../img/mdl-cal-rect-trans.svg)

<!--en:f8f236fc-->
En la práctica, la sustitución funciona identificando el patrón
$f(u(x))\,u'(x)$ dentro de un integrando. En $\int_0^1 x\,e^{-x^2}\,dx$, tomamos
$u(x)=x^2$ de modo que $u'(x)=2x$: el integrando es $\tfrac12 e^{-u(x)}u'(x)$, y

<!--en:a7c9b2bc-->
Aquí el factor $x$ aportó el $u'(x)$ que requiere la sustitución. Si quitamos
esa $x$, queda $\int e^{-x^2}\,dx$, que no tiene primitiva elemental y es
precisamente la integral detrás de la constante de normalización $1/\sqrt{2\pi}$
de la curva de campana. Para evaluarla en la :eqref:`eq_mdl-gaussian-integral`,
obtendremos el factor que falta pasando a dos dimensiones y cambiando a
coordenadas polares.

<!--en:ba1369f1-->
## Integrales múltiples

<!--en:8734f6e5-->
A partir de aquí citamos sin demostración dos teoremas clásicos, ambos tomados de
:cite:`Folland.1999`: el teorema de Fubini y la fórmula de cambio de variables
en varias variables.

<!--en:09f7dd6b-->
### Integrales dobles y el teorema de Fubini

<!--en:ee8a7b57-->
Dado que el camino hacia $\int e^{-x^2}\,dx$ pasa por dos dimensiones,
extendemos primero la integración de intervalos a regiones del plano.
Consideremos la superficie de campana bidimensional $f(x,y)=e^{-x^2-y^2}$ sobre
el cuadrado $[-2,2]^2$, que encierra un volumen por encima del plano base.
Aproximamos ese volumen igual que aproximamos las áreas: cubrimos la base con
cuadrados de $\epsilon\times\epsilon$, levantamos sobre cada cuadrado una
columna de altura $f$ y sumamos los volúmenes de las columnas
(:numref:`fig_mdl-bell-surface`). Para una función $f$ definida en un rectángulo
$R=[a,b]\times[c,d]$, el límite de estas sumas de cajas cuando $\epsilon\to0$ es
la **integral doble** $\iint_R f(x,y)\,dx\,dy$, el volumen con signo bajo la
superficie.

<!--en:499ce3ba-->
![La superficie de campana $z=e^{-x^2-y^2}$ sobre el cuadrado $[-2,2]^2$. Al cubrir la base con cuadrados de $\epsilon\times\epsilon$ ($\epsilon=0.5$) y colocar una caja de altura $f$ sobre cada uno, se aproxima el volumen bajo la superficie; la columna de cajas resaltada para un $x$ fijo corresponde a una suma interior en el teorema de Fubini.](../img/mdl-cal-bell-surface.svg)

<!--en:6d0f838b-->
¿Cómo podemos calcular un volumen así con las herramientas unidimensionales?
Cualquier suma finita puede calcularse en el orden que deseemos. Al indexar los
cuadrados de la cuadrícula mediante $i$ a lo largo de $x$ y $j$ a lo largo de
$y$, podemos sumar las cajas columna por columna (:numref:`fig_mdl-sum-order`):

<!--en:3a56b328-->
La suma interior es la aproximación por el extremo izquierdo de
$\int_c^d f(a+\epsilon i,y)\,dy$, el área de la sección transversal de la
superficie en $x=a+\epsilon i$ (la columna resaltada en la
:numref:`fig_mdl-bell-surface`), y la suma exterior integra el área de esa
rebanada a lo largo de $x$.

<!--en:e74d833f-->
![Suma de una cuadrícula de celdas de $\epsilon\times\epsilon$ con esquina en $(a,c)$, indexadas mediante $i$ a lo largo de $x$ y $j$ a lo largo de $y$. (1) Se suma cada columna, con $i$ fijo, sobre $j$. (2) Se suman los totales de las columnas de izquierda a derecha. Reordenar una suma finita no altera el resultado; este hecho discreto sustenta la integración iterada.](../img/mdl-cal-sum-order.svg)

<!--en:30e9bdcd-->
Reordenar una suma finita sobre una cuadrícula es elemental, pero garantizar que
la igualdad se mantenga en el límite $\epsilon\to0$ requiere un teorema y una
condición. El **teorema de Fubini** establece que, si $f$ es **absolutamente
integrable** en $R$, es decir, $\iint_R|f(x,y)|\,dx\,dy<\infty$, entonces la
integral doble coincide con cualquiera de las dos integrales iteradas:

<!--en:efd8535c-->
En términos geométricos, un volumen se puede calcular rebanada a rebanada en
cualquiera de las dos direcciones. Cuando $f\ge0$, la misma igualdad se cumple
sin ninguna comprobación de integrabilidad, e incluso permite que los tres
miembros valgan $+\infty$ (*teorema de Tonelli*). Por tanto, las densidades de
probabilidad, las pérdidas cuadráticas y otros integrandos no negativos no
requieren verificación; sin embargo, para un integrando con signo debemos
comprobar primero que $\iint|f|<\infty$. El teorema de Fubini interviene cada
vez que marginalizamos una variable de una densidad conjunta o intercambiamos
una esperanza con otra integral.

<!--en:aaaf16c2-->
El caso particular más frecuente es un integrando que es producto de dos
funciones, $f(x,y)=g(x)h(y)$. Como $g(x)$ es constante respecto a $y$, sale
directamente de la integral interior, $\int_c^d g(x)h(y)\,dy=g(x)\int_c^d
h(y)\,dy$, lo que da

<!--en:94765d32-->
Un integrando que se factoriza en un producto se integra factor a factor. De
manera crucial, la campana bidimensional se factoriza así,
$e^{-x^2-y^2}=e^{-x^2}e^{-y^2}$, y el cálculo de la integral gaussiana que
hacemos a continuación se apoya en esta observación.

<!--en:662d6769-->
La hipótesis de integrabilidad absoluta no es una mera formalidad. Consideremos
$f(x,y)=(x^2-y^2)/(x^2+y^2)^2$ en $[0,1]^2$. Una derivación rápida muestra que
$\partial_y\bigl(y/(x^2+y^2)\bigr)=f(x,y)$, de modo que la regla de evaluación
da $\int_0^1 f(x,y)\,dy=\frac1{1+x^2}$ para $x>0$, y al integrar respecto a $x$
se obtiene $\int_0^1\frac{dx}{1+x^2}=\arctan 1=\frac\pi4$. Sin embargo,
$f(x,y)=-f(y,x)$, así que integrar en el orden inverso produce $-\frac\pi4$.
Los dos órdenes discrepan porque $\iint|f|=\infty$: cerca del origen, $|f|$
crece como el inverso del cuadrado de la distancia y su volumen total diverge.

<!--en:2242680f-->
Cuando el dominio $D$ no es un rectángulo, $\int_D f(\mathbf x)\,d\mathbf x$ se
define por *extensión por cero*: fijamos $f$ igual a $0$ fuera de $D$ e
integramos sobre cualquier rectángulo que contenga a $D$.

<!--en:58d9221d-->
### Cambio de variables en varias dimensiones

<!--en:5ead0ade-->
El factor de estiramiento unidimensional $du/dx$ se generaliza de forma natural
a dimensiones superiores, y las transformaciones lineales ya muestran la forma
que debe adoptar. Una transformación lineal escala toda área o volumen por el
valor absoluto de su determinante (:numref:`sec_mdl-linear-maps`), mientras que
el signo del determinante solo registra la orientación. Por ejemplo, la
aplicación $\boldsymbol\phi(u,v)=(au,bv)$ con $a,b>0$ tiene determinante $ab$ y
estira el disco unidad (de área $\pi$) hasta formar la elipse
$x^2/a^2+y^2/b^2\le1$, cuya área es, por tanto, $\pi ab$.

<!--en:5cd0035a-->
Localmente, una aplicación no lineal suave se comporta como una aplicación
lineal, con su matriz jacobiana como aproximación lineal; el factor de escala
del volumen varía de un punto a otro. Sea $\Omega\subseteq\mathbb{R}^n$ un
conjunto abierto y sea $\boldsymbol{\phi}:\Omega\to\mathbb{R}^n$ un
**difeomorfismo $C^1$** sobre su imagen: $\boldsymbol{\phi}$ es continuamente
diferenciable e inyectiva, y su matriz jacobiana $\mathbf J_{\boldsymbol\phi}$
(la matriz de derivadas parciales de la :numref:`sec_mdl-matrix-calculus`)
satisface $\det\mathbf J_{\boldsymbol\phi}(\mathbf{x})\neq 0$ en todo $\Omega$.
La inyectividad impide que la aplicación pliegue el espacio sobre sí mismo, y un
determinante distinto de cero impide que aplane una región a una dimensión
inferior. Bajo estas condiciones, para toda función $f$ absolutamente
integrable,

<!--en:584659ed-->
Un cubo infinitesimal de volumen $d\mathbf x$ en $\mathbf x$ se transforma en un
paralelepípedo infinitesimal de volumen
$|\det\mathbf J_{\boldsymbol\phi}(\mathbf x)|\,d\mathbf x$ en
$\mathbf y=\boldsymbol\phi(\mathbf x)$, y el determinante jacobiano ajusta el
integrando para compensar esa distorsión local. La
:numref:`fig_mdl-cov-jacobian` muestra juntas las imágenes unidimensional y
bidimensional.

<!--en:6c4f198b-->
![Izquierda: la sustitución unidimensional escala un segmento de longitud $\epsilon$ por $u'(x)$. Derecha: en dos dimensiones, una transformación lineal $\boldsymbol\phi$ envía el cuadrado unidad a un paralelogramo cuya área es el factor de volumen $|\det\mathbf J_{\boldsymbol\phi}|$.](../img/mdl-cal-cov-jacobian.svg)

<!--en:df3cacee-->
¿Por qué la :eqref:`eq_mdl-change_var_nd` lleva el valor absoluto
$|\det\mathbf J_{\boldsymbol\phi}|$ en lugar de $\det\mathbf J_{\boldsymbol\phi}$?
Porque el miembro izquierdo integra sobre un conjunto no orientado, no entre
extremos ordenados. En una dimensión, el orden de los límites aporta el signo:
si $u$ es decreciente, los límites en la :eqref:`eq_mdl-change_var` quedan
invertidos mientras $u'<0$, de modo que los dos signos negativos se cancelan y
podemos integrar de forma equivalente sobre el intervalo imagen con $|u'|$. Las
regiones en $\mathbb R^n$ no tienen un orden natural, por lo que solo esta forma
sin signo se generaliza.

<!--en:040fad8b-->
Cuando $f$ es una densidad de probabilidad, la :eqref:`eq_mdl-change_var_nd`
indica cómo se transforma una densidad bajo una aplicación suave e invertible,
que es precisamente la manera en que un flujo normalizante (normalizing flow) calcula la densidad de su salida
(:numref:`sec_mdl-joint-distributions`).

<!--en:b84cc57e-->
### La integral gaussiana

<!--en:5186e4a4-->
La constante de normalización $1/\sqrt{2\pi}$ de la curva de campana proviene de
la integral unidimensional $\int_{-\infty}^\infty e^{-x^2}\,dx$. Aquí el
teorema fundamental no puede proporcionarnos una forma cerrada: sin duda existe
una primitiva porque $e^{-x^2}$ es continua, pero se trata de una función
esencialmente nueva que no puede expresarse mediante funciones elementales.
Sorprendentemente, la integral sobre toda la recta real aún puede evaluarse en
forma cerrada dando un rodeo por dos dimensiones. El argumento consta de tres
pasos y es el cálculo más elegante de la sección. (Una vez normalizada, la
primitiva es la **función de error**
$\operatorname{erf}(x)=\frac2{\sqrt\pi}\int_0^x e^{-t^2}\,dt$, que tiende a
$1$ cuando $x\to\infty$ en virtud del resultado que vamos a demostrar; las
bibliotecas estándar la ofrecen como `math.erf`).

<!--en:33d9b2c8-->
**I. Elevar al cuadrado y factorizar.** En el cuadrado $[-b,b]^2$, la regla del
producto (:eqref:`eq_mdl-fubini-product`) da
$\iint_{[-b,b]^2}e^{-x^2-y^2}\,dx\,dy=\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2$.
Al tomar el límite $b\to\infty$ en ambos miembros obtenemos

<!--en:bc724c0e-->
El cuadrado de nuestra integral unidimensional es el volumen bajo la campana
bidimensional, y esa superficie presenta simetría rotacional alrededor del
origen.

<!--en:fcdfe0e2-->
**II. Coordenadas polares.** La simetría rotacional invita a usar coordenadas
polares, $\boldsymbol{\phi}(r,\theta)=(r\cos\theta, r\sin\theta)$, en el
conjunto abierto $\Omega=(0,\infty)\times(0,2\pi)$, donde la aplicación es
inyectiva. Su determinante jacobiano es

<!--en:e5f62053-->
Geométricamente, una celda polar con lado radial $dr$ y longitud de arco
$r\,d\theta$ tiene un área aproximada de $r\,dr\,d\theta$
(:numref:`fig_mdl-polar-cell`), lo que refleja el hecho de que las celdas más
alejadas del origen son más anchas. De manera decisiva, este factor $r$ aporta
el factor $x$ que faltaba en nuestro ejemplo de sustitución
$\int_0^1 x\,e^{-x^2}\,dx$.

<!--en:6f513685-->
![Cuadrícula polar con una celda sombreada: lado radial $dr$ y lado de arco $r\,d\theta$, con un área aproximada de $r\,dr\,d\theta$. El cambio a coordenadas polares multiplica el integrando por $|\det\mathbf J_{\boldsymbol\phi}|=r$.](../img/mdl-cal-polar-cell.svg)

<!--en:22ad8e1d-->
**III. Integrar.** Al aplicar la :eqref:`eq_mdl-change_var_nd` y usar la
primitiva $-\tfrac12 e^{-r^2}$ de $r e^{-r^2}$, obtenemos

<!--en:5952535a-->
Al tomar la raíz cuadrada positiva de la :eqref:`eq_mdl-gauss-square` resulta

<!--en:d9296166-->
Así pues, el área total bajo $e^{-x^2}$ es $\sqrt\pi\approx 1.7725$.

<!--en:678379d4-->
Tres precisiones técnicas hacen que este argumento sea completamente riguroso.
En primer lugar, como el integrando es no negativo, las integrales sobre
cuadrados crecientes y sobre discos crecientes convergen al mismo límite: todo
disco cabe dentro de algún cuadrado y todo cuadrado dentro de algún disco, por
lo que la forma de la región creciente no importa. En segundo lugar, la
aplicación polar omite la semirrecta no negativa $\theta=0$, que tiene área cero
y no aporta nada a la integral. En tercer lugar, aplicamos el cambio de
variables en los rectángulos acotados $(0,b)\times(0,2\pi)$, donde el integrando
está acotado y es continuo, y luego hacemos tender $b\to\infty$.

<!--en:f5bd54cd-->
La constante de normalización de la distribución normal estándar se deduce ahora
mediante una sola sustitución. Al sustituir $z=\sqrt2\,x$ en la
:eqref:`eq_mdl-change_var` se obtiene

<!--en:5177a623-->
Dividir la campana $e^{-z^2/2}$ por $\sqrt{2\pi}\approx 2.5066$ escala su área
total a $1$, y de ahí procede la constante en la densidad normal estándar.

<!--en:f6e8e65f-->
Comprobemos el paso I numéricamente: ¿de verdad los cuadrados crecientes
$[-b,b]^2$ recubren todo el plano y convergen a $\pi$? El código siguiente
calcula la suma sobre la cuadrícula bidimensional en $[-b,b]^2$ con
$\epsilon=0.01$, junto con el volumen exacto sobre el cuadrado
$\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2=\pi\operatorname{erf}(b)^2$ y el valor
límite $\pi$.

<!--en:a54b9382-->
Las sumas sobre la cuadrícula siguen de cerca a $\pi\operatorname{erf}(b)^2$ y
ascienden hacia $\pi$; para $b=3$, el volumen que queda fuera del cuadrado es
solo de alrededor de $10^{-4}$. La concordancia hasta cuatro o más cifras
decimales con $\epsilon=0.01$ tiene una explicación sencilla: para un integrando
par en un intervalo simétrico, el sesgo de primer orden de la regla del extremo
izquierdo, $\tfrac\epsilon2\bigl(f(-b)-f(b)\bigr)$, se anula idénticamente.

<!--en:62dbbb81-->
Ahora también podemos calcular la probabilidad de la normal estándar
$P(-1\le Z\le1)\approx0.68$. Al sustituir $z=\sqrt2\,t$, el área bajo
$p(z)=e^{-z^2/2}/\sqrt{2\pi}$ se convierte en una función de error:

<!--en:90ddfaba-->
Ambas preguntas que planteamos sobre la curva de campana quedan respondidas, y
la aparente paradoja de que $p(0)\approx 0.40$ mientras $P(Z=0)=0$ desaparece:
una densidad mide probabilidad por unidad de longitud, y un solo punto es un
intervalo de longitud cero.

<!--en:2db71535-->
Una pregunta del inicio sigue abierta. Entrenar un modelo mediante muestreo
aleatorio exige saber cómo cambia un área de este tipo cuando varía un parámetro
de la densidad, y para ello necesitamos derivar una integral.

<!--en:30ac03ff-->
## Resumen

<!--en:c5d3a035-->
La integral definida es el límite de sumas de franjas delgadas y mide el área
con signo bajo una curva. El teorema fundamental del cálculo sustituye ese
límite por el cálculo de primitivas: como la función de área acumulada satisface
$F'=f$, cualquier primitiva $G$ da $\int_a^b f\,dx=G(b)-G(a)$. La
integración por partes y la sustitución son las reglas del producto y de la
cadena leídas al revés. En varias dimensiones, el teorema de Fubini reduce las
integrales de volumen a integrales iteradas unidimensionales, y el factor de
estiramiento del cambio de variables pasa a ser
$|\det\mathbf J_{\boldsymbol\phi}|$, la distorsión local de volumen. Al
combinarlo con las coordenadas polares, se obtiene
$\int_{-\infty}^\infty e^{-x^2}\,dx=\sqrt\pi$ y la constante de normalización
de la distribución normal estándar, $\sqrt{2\pi}$.

<!--en:2294243a-->
## Ejercicios

<!--en:70d37b4c-->
1. **Activaciones como áreas acumuladas.** Sea $H$ la función escalón unitario,
   con $H(t)=1$ para $t>0$ y $H(t)=0$ para $t\le 0$. Sea
   $\phi(t)=e^{-t^2/2}/\sqrt{2\pi}$ la densidad gaussiana estándar y
   $\Phi(x)=\int_{-\infty}^x \phi(t)\,dt$ su función de distribución.
    1. Demuestre que $\int_{-\infty}^{x} H(t)\,dt=\mathrm{ReLU}(x)$. ¿Qué
       hipótesis del teorema fundamental (:eqref:`eq_mdl-ftc`) falla en
       $x=0$? ¿Cuáles son las derivadas laterales de la integral en ese punto?
    1. Escriba $\Phi(x)=\Phi(0)+\int_0^x \phi(t)\,dt$ para concluir que
       $\Phi'=\phi$. A continuación, sustituya $t=\sqrt2\,s$ para demostrar
       que $\Phi(x)=\tfrac12\bigl(1+\operatorname{erf}(x/\sqrt2)\bigr)$.
    1. La activación GELU de la :numref:`sec_mlp` es $x\Phi(x)$. Obtenga su
       derivada, encuentre los puntos donde esta alcanza su valor máximo y mínimo, y
       evalúela en ellos con `math.erf`. ¿En qué intervalo se encuentra la
       pendiente de GELU y cómo se compara ese intervalo con las pendientes
       $0$ y $1$ de ReLU?
   :exlabel:`ex_mdl-integral-calculus-activation-areas`

<!--en:06b2d838-->
1. **Colas pesadas.** La *densidad de Pareto* con índice de cola $\alpha>0$ es
   $p(x)=\alpha x^{-\alpha-1}$ para $x\ge 1$ y $p(x)=0$ en caso contrario. La
   *densidad de Cauchy* es $p(x)=\tfrac{1}{\pi(1+x^2)}$ en $\mathbb R$.
    1. Demuestre que la densidad de Pareto está normalizada para todo
       $\alpha>0$. ¿Para qué valores de $\alpha$ son finitos $\mathbb{E}[X]$ y
       $\mathbb{E}[X^2]$? Calcule $\mathbb{E}[X]$ cuando sea finito.
    1. Demuestre que la densidad de Cauchy está normalizada mediante la
       primitiva $\arctan x$ de $\tfrac{1}{1+x^2}$.
    1. Demuestre que $\int_{-b}^{b} x\,p(x)\,dx=0$ para la densidad de Cauchy y
       todo $b>0$. ¿Por qué, sin embargo, la densidad de Cauchy no tiene media
       según la definición de $\int_{-\infty}^{\infty}$ que sigue a la
       :eqref:`eq_mdl-improper`? ¿Con qué rapidez crece
       $\int_0^b x\,p(x)\,dx$ con $b$?
   :exlabel:`ex_mdl-integral-calculus-heavy-tails`

<!--en:2abfc861-->
1. **Función gamma por partes.** La *función gamma* es
   $\Gamma(t)=\int_0^\infty u^{t-1}e^{-u}\,du$. Para $t<1$, el integrando no
   está acotado en $u=0$ y la integral cerca de $0$ se define mediante un
   límite, $\int_0^1=\lim_{a\to 0^+}\int_a^1$,
   como en la :numref:`subsec_mdl-improper-integrals`.
    1. ¿Para qué valores de $t$ converge la integral en $u=0$? Compare esta
       condición con el criterio para $\int_0^1x^{-s}\,dx$
       de la :numref:`subsec_mdl-improper-integrals`.
    1. Integre por partes (:eqref:`eq_mdl-parts`) para un $t>0$ arbitrario y
       demuestre que $\Gamma(t+1)=t\,\Gamma(t)$; concluya que $\Gamma(n+1)=n!$
       para todo entero $n\ge 0$. ¿Dónde utiliza el argumento la condición
       $t>0$? Use el resultado para calcular la varianza de la densidad
       exponencial $e^{-u}$ en $u\ge 0$, cuya media calculamos
       en la :numref:`subsec_mdl-integration-by-parts`.
    1. Sustituya $u=x^2$ y use la
       integral gaussiana (:eqref:`eq_mdl-gaussian-integral`) para evaluar $\Gamma(\tfrac12)$.
    1. La regla del producto (:eqref:`eq_mdl-fubini-product`), aplicada $d$
       veces, da $\int_{\mathbb R^d}e^{-\|\mathbf x\|^2}\,d\mathbf x=\pi^{d/2}$.
       En forma polar, la misma integral es
       $S_{d-1}\int_0^\infty r^{d-1}e^{-r^2}\,dr$, donde $S_{d-1}$ es el área
       superficial de la esfera unitaria en $\mathbb R^d$. Demuestre que la
       integral radial es $\tfrac12\Gamma(d/2)$ y deduzca que
       $S_{d-1}=2\pi^{d/2}/\Gamma(d/2)$. Integre $S_{d-1}r^{d-1}$ sobre
       $r\in[0,1]$ para demostrar que la bola unitaria tiene volumen
       $V_d=\pi^{d/2}/\Gamma(d/2+1)$. Evalúe $V_d$ para
       $d\in\{1,2,3,5,10,20\}$ y explique por qué $V_d\to0$. Una cuadrícula de
       puntos medios con tres puntos por eje en el cubo $[-1,1]^{10}$ tiene
       $3^{10}$ puntos; ¿qué fracción de ellos queda dentro de la bola unitaria
       y qué indica esto sobre las cuadrículas en dimensiones altas?
   :exlabel:`ex_mdl-integral-calculus-gamma-function`

<!--en:f960e2d3-->
1. **Intercambio del orden.** El teorema de Fubini (:eqref:`eq_mdl-fubini`),
   junto con la extensión por cero para regiones que no son rectángulos,
   permite elegir el orden de integración.
    1. La integral interior de
       $\int_0^1\bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ no tiene una
       primitiva elemental. Dibuje la región triangular de integración,
       invierta el orden y evalúe la integral en forma cerrada.
    1. Sea $X\ge 0$ una variable aleatoria con densidad $p$. Escriba
       $x=\int_0^x dt$ dentro de $\mathbb{E}[X]=\int_0^\infty x\,p(x)\,dx$ e
       intercambie las dos integrales para demostrar que
       $\mathbb{E}[X]=\int_0^\infty P(X>t)\,dt$. ¿Por qué es válido el
       intercambio incluso cuando $\mathbb{E}[X]=\infty$? Compruebe la fórmula
       con la densidad $\lambda e^{-\lambda x}$ para $x\ge 0$.
   :exlabel:`ex_mdl-integral-calculus-order-of-integration`

<!--en:b46b3b27-->
1. **Constantes de normalización y momentos gaussianos.** En el texto
   normalizamos la distribución normal estándar y calculamos sus momentos con
   la identidad de Stein (:eqref:`eq_mdl-stein-1d`) para el peso de campana.
   Sea
   $p(x)=\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\bigl(-\tfrac{(x-\mu)^2}{2\sigma^2}\bigr)$
   con $\sigma>0$.
    1. Sustituya $x=\mu+\sigma z$ y use la :eqref:`eq_mdl-normal-normalizer`
       para demostrar que $p$ está normalizada. ¿Qué valores de $\mu$ y
       $\sigma^2$ tiene la densidad $\tfrac{1}{\sqrt\pi}e^{-x^2}$?
    1. Sea $X$ una variable aleatoria con densidad $p$ y sea $g$ una función
       continuamente diferenciable tal que $g(x)\,p(x)\to 0$ cuando
       $x\to\pm\infty$. Use $p'(x)=-\tfrac{x-\mu}{\sigma^2}\,p(x)$ y la
       integración por partes para demostrar que

       $$\mathbb{E}\bigl[(X-\mu)\,g(X)\bigr]=\sigma^2\,\mathbb{E}\bigl[g'(X)\bigr].$$

       Deduzca que $\mathbb{E}[(X-\mu)^2]=\sigma^2$ y
       $\mathbb{E}[(X-\mu)^4]=3\sigma^4$.
    1. Sea $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ una matriz de covarianza
       de $d\times d$ con $\mathbf L$ invertible. Use el cambio de variables
       $\mathbf x=\mathbf L\mathbf z$ en la :eqref:`eq_mdl-change_var_nd` y la
       regla del producto (:eqref:`eq_mdl-fubini-product`) para demostrar que

       $$\int_{\mathbb R^d}\exp\bigl(-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x\bigr)\,d\mathbf x=(2\pi)^{d/2}\,(\det\boldsymbol\Sigma)^{1/2}.$$
   :exlabel:`ex_mdl-integral-calculus-gaussian-normalizers`

<!--en:f9848e28-->
[Discusiones](https://d2l.discourse.group/t/414)

<!--en:ef7207b9-->
[Discusiones](https://d2l.discourse.group/t/1092)

<!--en:575bcd2a-->
[Discusiones](https://d2l.discourse.group/t/1093)

<!--en:575bcd2a-2-->
[Discusiones](https://d2l.discourse.group/t/1093)

<!--en:27621000-->
Cálculo integral<br>**sumas de Riemann · teorema fundamental · integrales impropias · integración por partes y sustitución · teorema de Fubini · determinantes jacobianos · integral gaussiana**

<!--en:edca331b-->
::: {.slide title="Por qué las probabilidades continuas requieren integración"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:48151c5e-->
- **La paradoja de la normal estándar:** Para $Z \sim \mathcal{N}(0, 1)$, la altura de la densidad alcanza su máximo en $p(0) \approx 0.40$, pero la probabilidad de un punto aislado es $P(Z = 0) = 0$; solo los intervalos tienen área positiva ($P(-1 \le Z \le 1) = \int_{-1}^1 p(z)\,dz \approx 0.683$).

<!--en:75e695cd-->
- **Dos preguntas fundamentales:** ¿Cómo se evalúan las integrales definidas mediante primitivas y por qué $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi}$?

<!--en:36944eab-->
::: {.slide title="Sumas de Riemann: división del área en rectángulos delgados"}

<!--en:7bf231b4-->
[La integral definida]{.kicker}

<!--en:8ff882e6-->
- **Rectángulos de extremo izquierdo para $f(x) = x^2$ en $[0, 1]$:** Al dividir $[0, 1]$ en $N$ franjas de anchura $\epsilon = 1/N$ se obtiene la suma cerrada exacta:
  $$\sum_{i=0}^{N-1} \frac{1}{N}\left(\frac{i}{N}\right)^2 = \frac{1}{3} - \frac{1}{2N} + \frac{1}{6N^2}$$
  que converge a $\tfrac{1}{3}$ con un error de primer orden $\approx \tfrac{1}{2N} = \tfrac{\epsilon}{2}$.

<!--en:caa36b8e-->
- **Integral de Riemann general:** Una función acotada $f$ es **integrable según Riemann** en $[a, b]$ si toda suma de partición etiquetada $\sum_{i=1}^N f(\xi_i)(x_i - x_{i-1})$ converge al mismo límite $\int_a^b f(x)\,dx$ cuando la anchura máxima de franja $\|P\| \to 0$.

<!--en:dfb5bd3a-->
::: {.slide title="Error de discretización de primer orden de las sumas por la izquierda"}

<!--en:2659a6a2-->
[Tasa de convergencia]{.kicker}

<!--en:fcb33cec-->
En la integral de ejemplo $\int_0^2 \frac{x}{1 + x^2}\,dx = \tfrac{1}{2}\log 5 \approx 0.804719$, reducir diez veces la anchura de franja $\epsilon$ reduce diez veces el error de la suma por la izquierda:

<!--en:f234c9c0-->
**Por qué el error es $\tfrac{\epsilon}{2}(f(a) - f(b)) = -0.2\epsilon$:** Al sumar el exceso triangular $\tfrac{\epsilon^2}{2}f'(x_i)$ sobre cada rectángulo izquierdo se obtiene $\tfrac{\epsilon}{2}\int_a^b f'(x)\,dx = \tfrac{\epsilon}{2}(f(b) - f(a))$.

<!--en:3780589b-->
::: {.slide title="Área con signo y monotonía de la integral"}

<!--en:0f14c9c2-->
[Propiedades de la integral]{.kicker}

<!--en:ee3352e6-->
- **Área con signo por encima y por debajo del eje:** Los lóbulos por debajo del eje horizontal ($f(\xi_i) < 0$) entran en las sumas de Riemann con altura negativa y se restan del área total.

<!--en:e11b39e4-->
- **Límites orientados:** Integrar de derecha a izquierda cambia el signo de las anchuras de las franjas, por lo que $\int_b^a f(x)\,dx = -\int_a^b f(x)\,dx$.

<!--en:ec2341a2-->
- **Monotonía:** Si $f(x) \le g(x)$ en todo $[a, b]$, toda suma etiquetada de $f$ queda acotada por la de $g$, de modo que $\int_a^b f(x)\,dx \le \int_a^b g(x)\,dx$.

<!--en:c52ad75a-->
::: {.slide title="Aditividad en intervalos y función de área acumulada"}

<!--en:a70c85ab-->
[Área acumulada]{.kicker}

<!--en:af432810-->
- **Aditividad sobre subintervalos:** Toda partición que contiene $b \in [a, c]$ se divide en particiones de $[a, b]$ y $[b, c]$, por lo que $\int_a^c f\,dx = \int_a^b f\,dx + \int_b^c f\,dx$.

<!--en:d359362d-->
- **La función de área acumulada $F(x)$:** Fijar un punto base $a$ y tratar el extremo superior $x$ como variable:
  $$F(x) = \int_a^x f(y)\,dy$$

<!--en:64049371-->
- **Toda integral es una diferencia de $F$:** Por aditividad, el área sobre $[x_1, x_2]$ es $\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1)$.

<!--en:43974c66-->
::: {.slide title="El teorema fundamental del cálculo"}

<!--en:9cf82324-->
[Tasa de acumulación de área]{.kicker}

<!--en:c5b466c7-->
- **Teorema (parte 1 del teorema fundamental):** Sea $f$ integrable según Riemann en $[a, b]$ y sea $F(x) = \int_a^x f(y)\,dy$. En todo punto interior $x \in (a, b)$ donde $f$ es continua, $F$ es diferenciable y
  $$\frac{dF}{dx}(x) = f(x)$$

<!--en:cce2750c-->
- **Demostración por acotación mediante monotonía y aditividad:** Desplazar $x \mapsto x+\epsilon$ ($\epsilon > 0$) añade una sola franja $F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy$. Al fijar $m_\epsilon = \inf_{[x, x+\epsilon]} f$ y $M_\epsilon = \sup_{[x, x+\epsilon]} f$, la monotonía encierra la franja entre dos rectángulos:
  $$m_\epsilon \le \frac{F(x+\epsilon) - F(x)}{\epsilon} \le M_\epsilon$$
  Por la continuidad de $f$ en $x$, se cumple $m_\epsilon, M_\epsilon \to f(x)$ cuando $\epsilon \to 0$.

<!--en:26aad0cf-->
::: {.slide title="La regla de evaluación y dificultades con las primitivas"}

<!--en:08418c91-->
[Cálculo de integrales]{.kicker}

<!--en:a4e99498-->
- **Regla de evaluación (parte 2 del teorema fundamental):** Si $f$ es continua en $[a, b]$ y $G'(x) = f(x)$ para **todo** $x \in [a, b]$, entonces $\int_a^b f(x)\,dx = G(b) - G(a)$.

<!--en:da638df0-->
- **Ejemplo de la sección:** $\int_0^2 \frac{x}{1+x^2}\,dx = [\tfrac{1}{2}\log(1+x^2)]_0^2 = \tfrac{1}{2}\log 5$.

<!--en:8afaec73-->
- **Escollo de la primitiva singular:** Escribir $\int_{-1}^1 x^{-2}\,dx = [-1/x]_{-1}^1 = -2$ es falso porque $-1/x$ diverge en $x = 0 \in [-1, 1]$.

<!--en:fbd21dda-->
::: {.slide title="Verificación de la función de área acumulada en [0, 2]"}

<!--en:2997b726-->
[Comprobación numérica]{.kicker}

<!--en:8f470d3b-->
Al comparar la suma acumulada por la izquierda $F(x) = \int_0^x \frac{y}{1+y^2}\,dy$ con $G(x) - G(0) = \tfrac{1}{2}\log(1+x^2)$ en toda la cuadrícula $[0, 2]$, se confirma que la discrepancia máxima se produce en $x = 1$ (donde $f(1) = \tfrac{1}{2}$ alcanza su pico) y vale $\tfrac{\epsilon}{2}f(1) = \tfrac{\epsilon}{4}$:

<!--en:df5925d0-->
::: {.slide title="Integrales impropias y leyes de potencias de colas pesadas"}

<!--en:7306033f-->
[Dominios no acotados y divergencias]{.kicker}

<!--en:5b390940-->
- **Umbrales de convergencia de leyes de potencias:**
  - Cola no acotada $\int_1^\infty x^{-s}\,dx = \frac{1}{s-1}$: converge si y solo si $s > 1$.
  - Divergencia en un extremo $\int_0^1 x^{-s}\,dx = \frac{1}{1-s}$: converge si y solo si $s < 1$.

<!--en:103ddd8a-->
- **Existencia de momentos con colas pesadas ($p(x) \propto x^{-s}$):** Normalizable para $s > 1$, media finita para $s > 2$ y varianza finita para $s > 3$.

<!--en:b3cacb68-->
::: {.slide title="Error de truncamiento frente a error de discretización"}

<!--en:524a4b8f-->
[Riesgo de la cuadratura numérica]{.kicker}

<!--en:554f5dda-->
Aproximar una integral impropia $\int_0^\infty e^{-x}\,dx = 1$ en una cuadrícula finita $[0, b]$ con anchura de franja $\epsilon = 10^{-3}$ introduce dos errores independientes: el **error de truncamiento** del dominio $e^{-b}$ y el **error de discretización** por franjas $\tfrac{\epsilon}{2} = 0.0005$:

<!--en:ef5683e2-->
Aumentar el corte $b$ de $1$ a $20$ lleva el error de truncamiento $e^{-b}$ por debajo de $10^{-8}$, pero la suma por la izquierda alcanza una meseta en $1.000500$: hacer $b \to \infty$ nunca reduce el sesgo de discretización $\tfrac{\epsilon}{2}(f(0) - 0) = 0.0005$.

<!--en:47fefa9b-->
::: {.slide title="Integración por partes e identidad de Stein"}

<!--en:56883621-->
[Inversión de la regla del producto]{.kicker}

<!--en:34809084-->
- **Integración por partes:** $\int_a^b u(x)v'(x)\,dx = [u(x)v(x)]_a^b - \int_a^b u'(x)v(x)\,dx$.

<!--en:35b43f13-->
- **Identidad de Stein para $w(z) = e^{-z^2/2}$ ($w' = -zw$):** Integrar $g'(z)w(z)$ por partes da $\mathbb{E}[Z\,g(Z)] = \mathbb{E}[g'(Z)]$ para $Z \sim \mathcal{N}(0, 1)$, de donde resultan $\mathbb{E}[Z^2] = 1$ y $\mathbb{E}[Z^4] = 3$ sin primitivas.

<!--en:404c679e-->
::: {.slide title="Cambio de variables (sustitución) en 1D"}

<!--en:4d85c067-->
[Inversión de la regla de la cadena]{.kicker}

<!--en:93faff63-->
- **Regla de la cadena leída al revés:** Si $G' = f$, entonces $(G \circ u)'(x) = f(u(x))\,u'(x)$, por lo que la regla de evaluación produce la **fórmula de cambio de variables en 1D**:
  $$\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx$$

<!--en:e4d8fa37-->
- **Factor de estiramiento geométrico $du/dx$:** Una franja de anchura $\epsilon$ en $x$ se transforma en una franja imagen en $y = u(x)$ de anchura $\Delta y \approx u'(x)\epsilon$ y altura $f(u(x))$.

<!--en:d3a0c459-->
- **Ejemplo resuelto:** En $\int_0^1 x e^{-x^2}\,dx$, tomar $y = u(x) = x^2$ ($dy = 2x\,dx$) aporta el factor derivada $u'(x)$ y da $\tfrac{1}{2}\int_0^1 e^{-y}\,dy = \tfrac{1 - e^{-1}}{2} \approx 0.316$.

<!--en:727073f3-->
::: {.slide title="Integrales dobles y volumen bajo una superficie"}

<!--en:63c272e7-->
[Integrales múltiples]{.kicker}

<!--en:8a433bfe-->
- **De intervalos a rectángulos $R = [a, b] \times [c, d]$:** Cubrir el plano base con cuadrados de $\epsilon \times \epsilon$ de área $\epsilon^2$, levantar una columna vertical de altura $f(x_i, y_j)$ sobre cada celda y tomar el límite cuando $\epsilon \to 0$:
  $$\iint_R f(x, y)\,dx\,dy = \lim_{\epsilon \to 0} \sum_{i, j} \epsilon^2 f(x_i, y_j)$$

<!--en:0f081fb1-->
- **Volumen con signo:** Al igual que en 1D, las regiones donde $f(x, y) > 0$ aportan volumen positivo y las regiones donde $f(x, y) < 0$ aportan volumen negativo.

<!--en:b1b7e542-->
- **Campana gaussiana 2D:** La superficie $z = e^{-x^2 - y^2}$ sobre $[-2, 2]^2$ es simétrica por rotación y se factoriza como $e^{-x^2}e^{-y^2}$.

<!--en:08014634-->
::: {.slide title="Teorema de Fubini y factorización de integrales de productos"}

<!--en:a29e0d06-->
[Integración iterada]{.kicker}

<!--en:e2809f9b-->
- **Teorema de Fubini:** Si $f$ es **absolutamente integrable** en $R$ ($\iint_R |f| < \infty$), o si $f \ge 0$ en todo el dominio (**teorema de Tonelli**), la integral doble se puede calcular cortando en rebanadas en cualquiera de los dos órdenes:
  $$\iint_R f(x,y)\,dx\,dy = \int_a^b\!\left(\int_c^d f(x,y)\,dy\right)dx$$

<!--en:c53c604c-->
- **Los integrandos producto se separan por completo:** Cuando $f(x, y) = g(x)h(y)$, el factor interior sale fuera y $\iint_R g(x)h(y)\,dx\,dy = \bigl(\int_a^b g\,dx\bigr)\bigl(\int_c^d h\,dy\bigr)$.

<!--en:b9a1eaee-->
- **Por qué importa $\iint |f| < \infty$:** Para $f(x,y) = \frac{x^2-y^2}{(x^2+y^2)^2}$ en $[0,1]^2$, $\iint |f| = \infty$ y ambos órdenes discrepan ($+\frac{\pi}{4}$ frente a $-\frac{\pi}{4}$).

<!--en:26d649a0-->
::: {.slide title="Cambio de variables multivariable y determinante jacobiano"}

<!--en:665ad500-->
[Distorsión de volumen en R^n]{.kicker}

<!--en:a3a7cdc0-->
- **Del estiramiento 1D $|u'(x)|$ al factor de volumen $n$-dimensional $|\det \mathbf{J}_{\boldsymbol{\phi}}|$:** Sea $\boldsymbol{\phi} : \Omega \to \mathbb{R}^n$ un difeomorfismo $C^1$ (continuamente diferenciable, inyectivo y con $\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x}) \ne 0$ en todo el abierto $\Omega$).

<!--en:d4ebffcd-->
- **Teorema de cambio de variables:** Para toda $f$ absolutamente integrable,
  $$\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,\bigl|\det \mathbf{J}_{\boldsymbol{\phi}}\bigr|\,d\mathbf{x}$$

<!--en:b8bcabae-->
- **Significado geométrico:** Localmente, $\boldsymbol{\phi}$ actúa como su matriz jacobiana $\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})$ y transforma un cubo infinitesimal de volumen $d\mathbf{x}$ en un paralelepípedo de volumen $|\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|\,d\mathbf{x}$.

<!--en:47376c4d-->
::: {.slide title="Transformación de densidades en flujos normalizantes"}

<!--en:4eaa37a6-->
[Modelos generativos profundos]{.kicker}

<!--en:7015dbbc-->
- **Conservación de la masa de probabilidad ($\mathbf{Y} = \boldsymbol{\phi}(\mathbf{X})$):** $P(\mathbf{Y} \in \boldsymbol{\phi}(\Omega)) = P(\mathbf{X} \in \Omega)$ impone que $p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x}))\,|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})| = p_{\mathbf{X}}(\mathbf{x})$.

<!--en:9f20ada0-->
- **Fórmula exacta de la log-verosimilitud:** $\log p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x})) = \log p_{\mathbf{X}}(\mathbf{x}) - \log|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|$.

<!--en:9c46888b-->
- **Impacto arquitectónico:** Las capas de flujo triangulares o de acoplamiento evalúan $\log|\det\mathbf{J}_{\boldsymbol{\phi}}|$ en $O(n)$ en lugar de $O(n^3)$.

<!--en:513e765a-->
::: {.slide title="Cálculo de la integral gaussiana en coordenadas polares"}

<!--en:dfb5f10c-->
[La constante de normalización √(2π)]{.kicker}

<!--en:b29c4bfb-->
Como $e^{-x^2}$ carece de primitiva elemental, $I = \int_{-\infty}^\infty e^{-x^2}\,dx$ se evalúa elevándola al cuadrado para formar una integral 2D y pasando a coordenadas polares $\boldsymbol{\phi}(r, \theta) = (r\cos\theta, r\sin\theta)$:

<!--en:4676b943-->
- **1. Elevar al cuadrado y factorizar (Fubini):** $I^2 = \iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy$.

<!--en:d53f6f0f-->
- **2. Determinante jacobiano polar:** Una celda polar de lados $dr$ y $r\,d\theta$ tiene un factor de volumen $|\det \mathbf{J}_{\boldsymbol{\phi}}(r, \theta)| = r(\cos^2\theta + \sin^2\theta) = r$.

<!--en:42689474-->
- **3. Integrar con el factor $r$ obtenido:**
  $$I^2 = \int_0^{2\pi}\!\!\int_0^\infty r e^{-r^2}\,dr\,d\theta = 2\pi \cdot \frac{1}{2} = \pi$$
  Al tomar la raíz cuadrada se obtiene $I = \sqrt{\pi} \approx 1.7725$.

<!--en:963c915f-->
::: {.slide title="Recubrimiento del plano y probabilidades de la normal estándar"}

<!--en:f989df99-->
[Verificación en código]{.kicker}

<!--en:29733ffb-->
Al sustituir $z = \sqrt{2}\,x$ ($dz = \sqrt{2}\,dx$) en $\int_{-\infty}^\infty e^{-x^2}\,dx = \sqrt{\pi}$ se obtiene la constante de normalización de la normal estándar $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi} \approx 2.5066$, y $P(-1 \le Z \le 1) = \operatorname{erf}(1/\sqrt{2}) \approx 0.6827$:

<!--en:c6ff3f56-->
¿Por qué las sumas sobre la cuadrícula 2D en $[-b, b]^2$ con $\epsilon = 0.01$ coinciden con $\pi\operatorname{erf}(b)^2$ hasta 6 dígitos aunque la regla del extremo izquierdo suele ser $O(\epsilon)$? Para un integrando par en un intervalo simétrico $[-b, b]$, el sesgo de primer orden $\tfrac{\epsilon}{2}(f(-b) - f(b))$ se anula idénticamente.

<!--en:a165e868-->
::: {.slide title="Repaso de conceptos: cálculo integral"}

<!--en:b6d9a92f-->
[Repaso y práctica]{.kicker}

<!--en:f1702164-->
Comprobar la comprensión del teorema fundamental, el cambio de variables y los momentos gaussianos:

<!--en:d7287dae-->
1. **GELU y ReLU como integrales:** Sea $\phi(t) = \frac{1}{\sqrt{2\pi}}e^{-t^2/2}$ la densidad normal estándar y $\Phi(x) = \int_{-\infty}^x \phi(t)\,dt$ su función de distribución acumulada. Mediante el teorema fundamental y la regla del producto, ¿cuál es la derivada de la activación $\mathrm{GELU}$, $\mathrm{GELU}(x) = x\Phi(x)$?

<!--en:6cc9f463-->
2. **Intercambio del orden de integración (Fubini):** La integral interior de $\int_0^1 \bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ no tiene primitiva elemental. Invertir el orden de integración sobre el triángulo $0 \le y \le x \le 1$ y evaluarla en forma cerrada.

<!--en:bec54e73-->
3. **Constante de normalización de la gaussiana multivariante:** Para una matriz de covarianza $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ de dimensión $d$ ($\det \mathbf{L} > 0$), usar $\mathbf{x} = \mathbf{L}\mathbf{z}$ para evaluar $\int_{\mathbb{R}^d} \exp(-\tfrac{1}{2}\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x})\,d\mathbf{x}$.

<!--en:557b98b6-->
**Respuestas:**

<!--en:8f1e644c-->
1. Por el teorema fundamental, $\Phi'(x) = \phi(x)$, de modo que la regla del producto da $\mathrm{GELU}'(x) = \Phi(x) + x\phi(x)$.

<!--en:6ef9a3ae-->
2. El triángulo $0 \le y \le x \le 1$ se divide en rebanadas verticales con $0 \le x \le 1$ y $0 \le y \le x$: $\int_0^1 \bigl(\int_0^x e^{-x^2}\,dy\bigr)\,dx = \int_0^1 x e^{-x^2}\,dx = \tfrac{1}{2}(1 - e^{-1})$, ya que la integral interior en $y$ aporta exactamente el factor $x$ que faltaba.

<!--en:292d4801-->
3. Bajo $\mathbf{x} = \mathbf{L}\mathbf{z}$, se tiene $|\det \mathbf{J}| = |\det \mathbf{L}| = (\det \boldsymbol{\Sigma})^{1/2}$ y $\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x} = \|\mathbf{z}\|_2^2$, por lo que Fubini factoriza la integral en $(\det \boldsymbol{\Sigma})^{1/2}\prod_{i=1}^d \int_{-\infty}^\infty e^{-z_i^2/2}\,dz_i = (2\pi)^{d/2}(\det \boldsymbol{\Sigma})^{1/2}$.

<!--en:89076e84-->
::: {.slide title="Resumen: herramientas de cálculo integral"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:9e71216e-->
| Teorema o técnica | Fórmula matemática | Papel en probabilidad y aprendizaje profundo |

<!--en:082cdf91-->
| **Integral definida y sesgo** | $\int_a^b f(x)\,dx = \lim_{\|P\|\to 0}\sum_i f(\xi_i)\Delta x_i$ | El sesgo de la suma por la izquierda es $\tfrac{\epsilon}{2}(f(a)-f(b))$; se anula en campanas simétricas |

<!--en:7954d658-->
| **Teorema fundamental del cálculo** | $\frac{d}{dx}\int_a^x f(y)\,dy = f(x)$; $\int_a^b f(x)\,dx = G(b)-G(a)$ | Sustituye la suma de franjas por el cálculo de primitivas ($G'=f$ en $[a,b]$) |

<!--en:ba75b645-->
| **Criterio impropio de ley de potencias** | $\int_1^\infty x^{-s}dx = \frac{1}{s-1}$ ($s>1$); $\int_0^1 x^{-s}dx = \frac{1}{1-s}$ ($s<1$) | Determina cuándo las distribuciones de colas pesadas tienen media y varianza finitas |

<!--en:8c9a0c3b-->
| **Integración por partes y Stein** | $\int_a^b u v'\,dx = [uv]_a^b - \int_a^b u'v\,dx$; $\mathbb{E}[g'(Z)] = \mathbb{E}[Z g(Z)]$ | Traslada derivadas fuera de densidades desconocidas (score matching y cálculo de momentos) |

<!--en:5cb74a5b-->
| **Teorema de Fubini** | $\iint_R f\,dx\,dy = \int_a^b(\int_c^d f\,dy)dx$ ($\iint\|f\|<\infty$ o $f\ge 0$) | Marginaliza densidades conjuntas; factoriza integrales de productos independientes |

<!--en:5083570e-->
| **Cambio de variables en dimensión $n$** | $\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_\Omega f(\boldsymbol{\phi}(\mathbf{x}))\|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})\|\,d\mathbf{x}$ | Ajusta las densidades mediante $\log\|\det\mathbf{J}_{\boldsymbol{\phi}}\|$ en flujos normalizantes |

<!--en:b34ba343-->
| **Integral gaussiana** | $\int_{-\infty}^\infty e^{-x^2}dx = \sqrt{\pi}$ $\implies$ $\int_{-\infty}^\infty e^{-z^2/2}dz = \sqrt{2\pi}$ | Demostrada con coordenadas polares 2D ($\|\det\mathbf{J}\| = r$); normaliza $\mathcal{N}(0,1)$ |
