<!--en:3ec0ae36-->
# Ecuaciones diferenciales ordinarias neuronales, adjuntos y flujos continuos

<!--en:61c098a0-->
Un bloque residual suma una corrección a su entrada, al igual que un paso del
método de Euler (:numref:`sec_mdl-euler-runge-kutta`). Si una red residual
(:numref:`sec_resnet`) es una solución numérica de una ecuación diferencial,
¿qué ganamos al tomar la ecuación misma como modelo y cuál es su costo?

<!--en:280e6a9e-->
El modelado generativo ofrece una respuesta. La máxima verosimilitud requiere
la densidad de lo que produce un modelo. Un flujo normalizante (en inglés,
normalizing flow) es una red invertible, de modo que esta densidad se obtiene
mediante la fórmula del cambio de variables. Dicha fórmula exige calcular el
determinante de la matriz jacobiana de la red en cada muestra, una matriz con
$3072$ filas para una imagen en color de $32\times32$ píxeles. En tiempo
continuo el determinante se convierte en una traza, y esta se puede estimar
con una sola pasada hacia atrás.

<!--en:e28a9e26-->
Una *ecuación diferencial ordinaria neuronal* (en inglés, Neural ODE)
:cite:`Chen.Rubanova.Bettencourt.ea.2018` toma la ecuación misma como modelo:
una ecuación diferencial
$\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ cuyo campo es
una red y cuya solución en un tiempo final es la salida. Tanto entrenarla como
calcular su densidad se reducen a integrar una ecuación adicional junto con el
estado. Para el entrenamiento es la ecuación *adjunta*, desarrollada
en la década de 1950 dentro del control óptimo para estudiar cómo cambia el
costo de una trayectoria con sus controles
:cite:`Pontryagin.Boltyanskii.Gamkrelidze.ea.1962`. Para la densidad, es
una integral de la traza de la matriz jacobiana.

<!--en:7323cb06-->
En comparación con una pila de bloques residuales, el modelo gana una
aplicación invertible, un número de pasos que deja de formar parte del modelo,
un gradiente que no requiere almacenar activaciones y una densidad calculable.
Cada ventaja tiene una contrapartida, y en esta sección medimos las cuatro: un
flujo sobre la recta no puede intercambiar dos puntos, un campo entrenado
queda ligado a su solucionador, el gradiente calculado sin almacenar estados
sufre deriva y la traza barata resulta ruidosa.

<!--en:039fa3d0-->
Entrenaremos un modelo de este tipo a través de un solucionador, deduciremos
las ecuaciones adjuntas y seguiremos la evolución de una densidad a lo largo
del flujo. Los resultados clave son las ecuaciones adjuntas y la regla de la
traza (:eqref:`eq_mdl-ode-instant-cov`), sobre la cual descansan las
verosimilitudes de los modelos de difusión; quien solo busque la segunda puede
empezar en la :numref:`sec_mdl-continuous-normalizing-flows`. Ninguna sección
posterior depende de la subsección sobre memoria y deriva.

<!--en:a4c4b28f-->
Las celdas siguientes entrenan a través de los pasos de Euler y RK4 de la
:numref:`sec_mdl-euler-runge-kutta`: el bucle `solve` ejecuta $N$ de ellos, de
tamaño $T/N$, y un valor negativo de $T$ recorre el campo hacia atrás. La
comprobación del adjunto, más adelante, utiliza la espiral $\mathbf A$, su
punto inicial $\mathbf{x}_0$ y la exponencial de matriz
$e^{\mathbf Cs}=\mathbf Ve^{\boldsymbol\Lambda s}\mathbf V^{-1}$ de la
:numref:`sec_mdl-odes-solvers`.

<!--en:004b65b2-->
## Ecuaciones diferenciales ordinarias neuronales

<!--en:94a4b39f-->
Una ecuación diferencial ordinaria neuronal es en lo que se convierte una red
residual cuando su profundidad se transforma en tiempo.

<!--en:206b61be-->
### De los bloques residuales a un modelo continuo

<!--en:fcc08f69-->
Coloquemos un bloque residual :cite:`He.Zhang.Ren.ea.2016` junto a un paso de
Euler hacia adelante de la ecuación diferencial ordinaria (ODE)
$\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$:

<!--en:dc80332b-->
Con $h=1$ y $\mathbf{f}(\cdot,t_l)=\mathbf{f}_{\boldsymbol\theta_l}$, ambas
actualizaciones corresponden a la misma fórmula. Una ResNet cuyos bloques
tienen pesos distintos es, por tanto, un campo dependiente del tiempo
muestreado en los instantes de cada capa e integrado mediante el método de
Euler con pasos unitarios (la :numref:`fig_mdl-dyn-resnet-as-euler` muestra el
caso en que todos los bloques comparten un mismo campo). Su horizonte es su
profundidad: diez bloques integran el campo hasta el tiempo $10$.

<!--en:e3318bb5-->
![Izquierda: una pila de bloques residuales que comparten un mismo campo, en la que cada bloque suma la rama aprendida a una conexión de identidad. Derecha: las mismas actualizaciones interpretadas como pasos de Euler hacia adelante de tamaño $h=1$, junto al flujo exacto del mismo campo, del cual se desvían.](../img/mdl-dyn-resnet-as-euler.svg)

<!--en:3fa3454f-->
Para tomar el límite, fijamos el horizonte $T$, mantenemos un único vector de
parámetros $\boldsymbol\theta$ para todos los instantes y dejamos que los
pasos se reduzcan. En el lenguaje de las capas, la red se vuelve más profunda
mientras cada capa corrige menos. (El campo puede seguir dependiendo de $t$:
la red recibe $t$ como entrada, y así un solo vector de parámetros sirve para
bloques distintos.) Con $N$ pasos de tamaño $h=T/N$ en los instantes $t_n=nh$,

<!--en:8f3c7b5b-->
La convergencia sigue la cota de error de Euler de la
:numref:`sec_mdl-euler-runge-kutta`: para un campo suave y lipschitziano en
$\mathbf{x}$, el iterado de Euler tras $N$ pasos dista $O(h)$ de la solución
exacta. La **ecuación diferencial ordinaria neuronal** es el objeto límite: el
modelo cuya salida es la solución $\mathbf{x}(T)$ de
$\dot{\mathbf{x}}=\mathbf{f}_{\boldsymbol\theta}(\mathbf{x},t)$ con
$\mathbf{x}(0)=\mathbf{x}_0$. Los parámetros definen el campo. El solucionador
(Euler, RK4 o un método adaptativo) se elige después y modifica la aplicación
calculada, su costo y su error, pero no el modelo.

<!--en:78e1b1f8-->
La aplicación exacta y la aplicación calculada pueden diferir en naturaleza,
no solo en exactitud. El campo $\dot{x}=-x$ tiene el flujo exacto
$\Phi_t(x)=e^{-t}x$, una biyección de $\mathbb{R}$ para todo $t$. Un solo paso
de Euler con $h=1$ calcula $x+1\cdot(-x)=0$ y lleva toda entrada a cero. La
aplicación exacta, en cambio, es una biyección siempre que el campo sea
continuo en $t$ y globalmente lipschitziano en $\mathbf{x}$: recorrer el campo
hacia atrás desde $\mathbf{x}(T)$ vuelve a ser un problema con exactamente una
solución, y esa solución conduce de regreso al punto inicial
(:numref:`sec_mdl-ode-existence-uniqueness`).

<!--en:8d4b2254-->
### Conservación del orden en la recta

<!--en:d41344bf-->
La invertibilidad es una ventaja, pero también una restricción. ¿Es una ODE
neuronal al menos tan expresiva como la pila de bloques residuales de la que
procede? En la recta real no lo es, y una figura muestra por qué. En el plano
$(t,x)$, las trayectorias de un campo lipschitziano nunca se cruzan. Dos
trayectorias que intercambiaran $-1$ y $1$ tendrían que encontrarse en el
camino (panel (a) de la :numref:`fig_mdl-dyn-flow-order`).

<!--en:1e2e2419-->
![(a) En la recta, las trayectorias de un campo lipschitziano nunca se cruzan (aquí $\dot x=-x$), de modo que la aplicación en tiempo $T$ conserva el orden; el par discontinuo que intercambia $-1$ y $1$ necesitaría dos soluciones que pasaran por un mismo punto. (b) El paso residual $x+f(x)$ con $f(x)=-2x$ intercambia los puntos en un paso: es un paso de Euler con $hL=2$, no un flujo. (c) Una dimensión adicional elimina la obstrucción: la rotación de ángulo $\pi$ lleva $(x,0)$ a $(-x,0)$ a lo largo de semicircunferencias que pasan sin encontrarse (colores como en (b)).](../img/mdl-dyn-flow-order.svg)

<!--en:44369b70-->
**Proposición (los flujos en $\mathbb{R}$ conservan el orden).** *Sea
$f(x,t)$ continua en $t$ y globalmente lipschitziana en $x$, y denotemos por
$\Phi_t(x)$ la solución en el instante $t$ que parte de $x$ en el instante
$0$. Entonces, para todo $T>0$, la aplicación $\Phi_T$ es estrictamente
creciente.*

<!--en:5f08ee53-->
**Demostración.** Sean $x<y$ y supongamos que $\Phi_T(x)\ge\Phi_T(y)$. La
función $g(t)=\Phi_t(y)-\Phi_t(x)$ es continua, con $g(0)>0$ y $g(T)\le0$;
por el teorema del valor intermedio existe algún $s\in(0,T]$ tal que
$g(s)=0$: ambas trayectorias se encuentran en el instante $s$ en un punto $z$.
Recorramos ahora el tiempo hacia atrás desde $s$. Las dos trayectorias
invertidas $\tau\mapsto\Phi_{s-\tau}(x)$ y $\tau\mapsto\Phi_{s-\tau}(y)$
resuelven el mismo problema de valor inicial $\dot{w}=-f(w,s-\tau)$,
$w(0)=z$, cuyo campo vuelve a ser lipschitziano. Por el teorema de
Picard-Lindelöf ese problema tiene una única solución, de modo que las dos
trayectorias invertidas coinciden; en $\tau=s$ esto implica $x=y$, lo cual es
una contradicción. $\blacksquare$

<!--en:566fb035-->
La demostración descansa en una sola idea: aplicar la unicidad hacia atrás
desde el instante de encuentro. En consecuencia, ninguna ODE neuronal en
$\mathbb{R}$ realiza $x\mapsto-x$: esa aplicación envía $-1$ a $1$ y $1$ a
$-1$, lo que invierte su orden.

<!--en:b5c7fc25-->
El bloque residual $x+f(x)$ con $f(x)=-2x$ sí la realiza, en un solo paso
(panel (b) de la :numref:`fig_mdl-dyn-flow-order`). Ese bloque es el paso de
Euler con $h=1$ de $\dot{x}=-2x$, cuyo flujo exacto $e^{-2t}x$ nunca invierte
el orden. Ambas afirmaciones concuerdan porque un paso de Euler $x+hf(x)$ de
un campo con constante de Lipschitz $L$ es necesariamente creciente cuando
$hL<1$: para $x>y$,

<!--en:9e0d45eb-->
que es positivo cuando $hL<1$. Aquí $hL=2$, de modo que el paso puede invertir
el orden. Un paso finito no es un flujo, y la proposición no lo restringe.

<!--en:7765bd2c-->
Una dimensión más elimina la obstrucción. El campo de rotación
$\dot{\mathbf{x}}=\mathbf K\mathbf{x}$ de la :numref:`sec_mdl-odes-solvers`,
con $\mathbf K=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$,
tiene como flujo $e^{s\mathbf K}=\cos s\,\mathbf{I}+\sin s\,\mathbf K$, que
gira el plano un ángulo $s$. Recorrido $\pi$ veces más rápido, como
$\dot{\mathbf{x}}=\pi \mathbf K\mathbf{x}$, tiene como aplicación en tiempo uno

<!--en:ebcc7ca2-->
Lleva $(x,0)$ a $(-x,0)$ a lo largo de semicircunferencias, y las trayectorias
pasan una junto a la otra en el plano sin encontrarse (panel (c) de la
:numref:`fig_mdl-dyn-flow-order`). Añadir dimensiones de esta manera se llama
*aumento* (en inglés, augmentation) :cite:`Dupont.Doucet.Teh.2019`: la entrada
$x$ se incrusta como $(x,0)$, el flujo evoluciona en el plano y se lee la
primera coordenada. Un flujo es una reorganización continua del espacio, y en
una recta no hay espacio para que dos puntos pasen uno junto al otro.

<!--en:e1d42208-->
### Entrenamiento a través del solucionador

<!--en:d63fc094-->
La pasada hacia adelante de una ODE neuronal es un bucle de $N$ pasos del
solucionador. La forma directa de entrenarla consiste en *discretizar y luego
diferenciar*: incluir el solucionador en el grafo de cálculo, calcular la
pérdida sobre $\mathbf{x}_N$ y retropropagar a través de los pasos
desenrollados. Con Euler como solucionador, el programa es una ResNet de $N$
bloques que comparten un mismo conjunto de pesos, por lo que la diferenciación
automática habitual basta para entrenarla.

<!--en:47a782d9-->
Probemos esto en una tarea deliberadamente sencilla: llevar $64$ puntos de la
circunferencia unitaria a los puntos correspondientes de la elipse centrada en
$(1.5,0)$ con semiejes $1.2$ y $0.4$, un estiramiento y una traslación. El
flujo exacto del campo afín
$\dot{\mathbf{x}}=\mathrm{diag}(\ln1.2,\ln0.4)\,\mathbf{x}+\mathbf{c}$ logra
esto sin error para un $\mathbf{c}$ adecuado, de modo que cualquier error que
observemos no se deberá a la falta de una solución. ¿Seguirá alcanzando el
campo entrenado los valores objetivo al integrarlo con exactitud, o solo con
los diez pasos con los que se entrenó? En el primer caso el entrenamiento ha
encontrado un flujo; en el segundo, solo un programa de diez pasos.

<!--en:659806cd-->
El campo tiene una capa oculta de $32$ unidades tanh, la pérdida es el error
cuadrático medio en los puntos finales y Adam
(:numref:`sec_mdl-adaptive-stochastic-methods`) ejecuta las iteraciones $0$ a
$400$ sobre el lote completo con una tasa de aprendizaje de $0.05$, reducida a
$0.005$ en las últimas cien. Entrenamos dos veces desde los mismos pesos
iniciales: una a través de $N=10$ pasos de Euler de tamaño $h=0.1$, y otra a
través de diez pasos de RK4, que evalúa el campo cuatro veces por paso.

<!--en:09607c16-->
Fijados la circunferencia de origen `X0_ring`, la elipse objetivo `X1_ring` y
la inicialización compartida `seed`, `train` ajusta el campo vectorial `net`
de dos capas con activación `tanh` retropropagando a través de 10 pasos de
`solve(step, net, X, 1.0, 10)` para cada solucionador de `solvers`:

<!--en:8ad0ddf1-->
Ambas pérdidas bajan del orden de la unidad a menos de $10^{-5}$. A juzgar por
la pérdida con la que se entrenaron, los dos campos son igual de buenos.

<!--en:11fc4897-->
Siguen dos pruebas. La primera plantea nuestra pregunta de forma directa:
integramos cada campo entrenado con su propio solucionador con $N=100$ y
$N=1000$ pasos (con $Nh=1$ en todo momento). Cuanto mayor es $N$, más se acerca
la aplicación calculada al flujo exacto en tiempo uno del campo. Antes de
ejecutar la celda, intente prever qué efecto tiene esto en ambos errores
finales. La segunda prueba evalúa la invertibilidad, la primera ventaja de
nuestra lista. Avanzamos el campo entrenado con Euler durante $N$ pasos y luego
retrocedemos $N$ pasos, y medimos a qué distancia del punto de partida termina
el recorrido de ida y vuelta. Un flujo exacto devolvería cada punto a su inicio.

<!--en:0f72bf5b-->
Veamos primero el recorrido de ida y vuelta, en la última columna. Se desvía de
su punto de partida aproximadamente $0.055$ con $N=10$, $0.0055$ con $N=100$ y
$0.00055$ con $N=1000$, diez veces menos al multiplicar los pasos por diez.
Cada par de pasos de Euler hacia adelante y hacia atrás deja un residuo de
orden $h^2$, y $N$ pares acumulan $O(h)$, el orden de Euler. Recorrer el campo
hacia atrás deshace el flujo exacto, pero solo deshace el programa de Euler en
el límite $h\to0$. Un programa de Euler con $hL<1$ sí tiene inversa, puesto que
cada uno de sus pasos es entonces una biyección (ejercicio
:exref:`ex_mdl-odes-solvers-residual-logdet`). Sin embargo, esa inversa está
formada por pasos implícitos, no por pasos de Euler con $-h$.

<!--en:6114031a-->
Pasemos a los errores finales. Con el número de pasos del entrenamiento, ambos
campos quedan a unas pocas milésimas de sus valores objetivo. Sorprendentemente,
refinar los pasos empeora el campo entrenado con Euler: su error *aumenta* hasta
unos $0.02$ y luego deja de cambiar. El entrenamiento ajustó el programa de diez
pasos. El flujo exacto en tiempo uno de ese campo, aproximado por $N=1000$, queda
a $0.02$ de los valores objetivo, menos de un $2\%$ del semieje mayor de la
elipse: el campo define un flujo cercano a su programa de diez pasos, no
idéntico a él.

<!--en:83c02613-->
El campo entrenado con RK4 muestra el mismo error con diez, cien y mil pasos.
Diez pasos de RK4 ya calculan el flujo de un campo tan suave con todas las
cifras mostradas, de modo que ajustar el programa equivalió a ajustar el flujo,
y el número de pasos queda libre tras el entrenamiento. Un campo entrenado a
través de un solucionador tosco es un programa; uno entrenado a través de un
solucionador exacto es un flujo.

<!--en:373f1702-->
Sin embargo, esa exactitud debe pagarse en cada iteración. Entrenar con RK4
evalúa el campo cuarenta veces por iteración y retropropaga a través de las
cuarenta evaluaciones; entrenar con Euler, diez veces. Cien pasos de Euler o un
solucionador de segundo orden cambiarían el recuento y nada más. La alternativa
es sacar por completo el solucionador del entrenamiento: ajustar el campo por
regresión sobre valores objetivo conocidos en forma cerrada, con una sola
evaluación del campo por ejemplo, de modo que lo que se ajusta sea un flujo
desde el principio. Así es como aprenden sus campos la
:numref:`sec_mdl-score-matching-diffusion-flow` y la
:numref:`sec_mdl-flow-matching-transport`.

<!--en:6a8a6f37-->
## El método adjunto

<!--en:2d0e6275-->
El entrenamiento nos dio el gradiente del programa de diez pasos, y el programa
y el flujo resultaron ser aplicaciones distintas. ¿Son también distintos sus
gradientes? ¿Y es siquiera posible calcular el gradiente del flujo cuando ningún
programa finito lo calcula?

<!--en:b0560b32-->
Sí se puede, gracias a una idea que ya encierra la diferenciación en modo
inverso. El modo inverso propaga hacia atrás, de una capa a otra, la derivada
de la pérdida respecto a las activaciones de cada capa; en la
:numref:`subsec_mdl-backpropagation` la llamamos el adjunto de un nodo. El
método adjunto propaga la misma magnitud hacia atrás en el tiempo, con un nodo
$\mathbf{x}(t)$ en cada instante. Su objeto central es el *estado adjunto*
$\mathbf{a}(t)=\partial\mathcal{L}/\partial\mathbf{x}(t)$, el gradiente de la
pérdida respecto al estado en el instante $t$, que resulta obedecer una ecuación
diferencial lineal propia.

<!--en:ca9aa749-->
### El caso escalar

<!--en:9f081418-->
Antes del enunciado general, desarrollaremos un ejemplo completo en el que todas
las magnitudes tienen forma cerrada. Consideremos $\dot{x}=\theta x$ con
$x(0)=x_0$ y la pérdida $\mathcal{L}=\tfrac12x(T)^2$ en el punto final. De forma
directa, $x(T)=e^{\theta T}x_0$, de modo que
$\partial x(T)/\partial\theta=T\,x(T)$ y

<!--en:58badf27-->
Con $\theta=T=x_0=1$, este valor es $e^2=7.389$.

<!--en:ee57688a-->
El adjunto llega al mismo valor por otro camino. Una pequeña perturbación
$\delta$ en el estado en el instante $t$ crece hasta $e^{\theta(T-t)}\delta$ al
llegar al instante $T$ y modifica la pérdida en $x(T)\,e^{\theta(T-t)}\delta$,
por lo que $a(t)=e^{\theta(T-t)}x(T)$. Este adjunto resuelve la ODE
$\dot{a}=-\theta a$ hacia atrás a partir del valor final $a(T)=x(T)$, que es la
derivada de la pérdida $\ell(x)=\tfrac12x^2$ en $x(T)$. Un cambio $\delta\theta$
en el parámetro altera la velocidad en $x(t)\,\delta\theta$ en cada instante, ya
que $\partial f/\partial\theta=x$, y el adjunto traduce cada una de estas
perturbaciones en un cambio de la pérdida. Al sumar a lo largo del tiempo,

<!--en:15085c72-->
El integrando es constante: $x$ crece hacia adelante, $a$ se reduce en el mismo
factor al leerlo hacia adelante y su producto permanece en $x(T)^2$
(:numref:`fig_mdl-dyn-adjoint-timeline`). El gradiente es el área bajo esa
curva.

<!--en:655bfd40-->
![El adjunto escalar para $\dot x=\theta x$ con $\theta=1$, $x_0=1$ y $T=1$: el estado crece hacia adelante, el adjunto se integra hacia atrás a partir del gradiente de la pérdida $a(1)=x(1)$ y su producto es constante; el gradiente respecto al parámetro es el área sombreada, $Tx(T)^2=e^2$.](../img/mdl-dyn-adjoint-timeline.svg)

<!--en:e26f1e92-->
### Las ecuaciones adjuntas

<!--en:dfed7c73-->
El caso general conserva la estructura del caso escalar: un adjunto que avanza
hacia atrás desde el gradiente de la pérdida y un gradiente respecto a los
parámetros que integra el adjunto contra
$\partial\mathbf{f}/\partial\boldsymbol\theta$.

<!--en:baa5bc0e-->
**Proposición (las ecuaciones adjuntas).** *Sea $\mathbf{f}$ continuamente
diferenciable en $\mathbf{x}$ y $\boldsymbol\theta$, sea $\mathbf{x}(t)$ la
solución de $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},\boldsymbol\theta,t)$ (el
campo $\mathbf{f}_{\boldsymbol\theta}$, con los parámetros escritos como
argumento) en $[0,T]$ a partir de un $\mathbf{x}(0)$ fijo, y sea
$\mathcal{L}=\ell(\mathbf{x}(T))$ para una función $\ell$ diferenciable.
Entonces el estado adjunto satisface la ODE lineal*

<!--en:edd4527b-->
*integrada hacia atrás desde $T$, y el gradiente respecto a los parámetros es la integral*

<!--en:be73ad5f-->
*con ambas derivadas parciales evaluadas a lo largo de la trayectoria
$(\mathbf{x}(t),\boldsymbol\theta,t)$* :cite:`Chen.Rubanova.Bettencourt.ea.2018`.

<!--en:a7705efa-->
**Demostración (variacional).** Perturbemos los parámetros en una cantidad
infinitesimal $\delta\boldsymbol\theta$. Como $\mathbf{f}$ es $C^1$, la
solución es diferenciable respecto a $\boldsymbol\theta$, y la perturbación de
primer orden $\delta\mathbf{x}(t)$ de la trayectoria obedece la *linealización*
de la dinámica (basta con derivar la ODE respecto a $\boldsymbol\theta$ y
aplicar la regla de la cadena):

<!--en:f85d4ed7-->
Definamos $\mathbf{a}(t)$ mediante la ODE hacia atrás (:eqref:`eq_mdl-ode-adjoint`)
y derivemos el producto $\mathbf{a}^\top\delta\mathbf{x}$:

<!--en:e1f11d93-->
Los términos que acoplan el estado se cancelan, y la ODE adjunta se definió
precisamente para que así fuera. Integremos de $0$ a $T$, usando
$\delta\mathbf{x}(0)=\mathbf{0}$ en el extremo izquierdo:

<!--en:261acfaf-->
El lado izquierdo es
$\nabla\ell(\mathbf{x}(T))^\top\delta\mathbf{x}(T)=\delta\mathcal{L}$, la
variación de primer orden de la pérdida; el lado derecho es lineal en
$\delta\boldsymbol\theta$ con el coeficiente de la
:eqref:`eq_mdl-ode-adjoint-grad`. Falta identificar $\mathbf{a}$ con el estado
adjunto. Apliquemos el mismo argumento con $\delta\boldsymbol\theta=\mathbf{0}$
y una perturbación $\delta\mathbf{x}(s)$ introducida en el instante $s$: el
producto $\mathbf{a}^\top\delta\mathbf{x}$ es entonces constante en $[s,T]$, por
lo que
$\delta\mathcal{L}=\mathbf{a}(T)^\top\delta\mathbf{x}(T)=\mathbf{a}(s)^\top\delta\mathbf{x}(s)$,
y la solución de la :eqref:`eq_mdl-ode-adjoint` es
$\partial\mathcal{L}/\partial\mathbf{x}(s)$. $\blacksquare$

<!--en:bae1c200-->
La ODE hacia atrás es lineal en $\mathbf{a}$, con la matriz jacobiana
transpuesta como matriz del sistema. Cada paso calcula
$\mathbf{a}^\top\partial\mathbf{f}/\partial\mathbf{x}$, un producto
vector-jacobiana, lo que cuesta una pasada en modo inverso a través de
$\mathbf{f}$ (:numref:`sec_mdl-matrix-calculus-autodiff`). Esa misma pasada
devuelve $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$, el
integrando del gradiente respecto a los parámetros, sin importar cuántos
parámetros haya. (Un campo ReLU es solo $C^1$ a trozos, por lo que la
proposición no lo cubre, aunque la diferenciación automática sigue derivando
tramo a tramo el solucionador desenrollado. Las activaciones suaves como tanh o
GELU sí satisfacen la hipótesis.)

<!--en:5556e8f7-->
### La retropropagación como adjunto discreto

<!--en:1b4ded32-->
Ahora podemos colocar la retropropagación a través del programa de Euler junto a
la ODE adjunta, línea por línea. Para abreviar las fórmulas, supongamos que el
campo es autónomo y denotemos por $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$
su matriz jacobiana. Derivemos el programa
$\mathbf{x}_{n+1}=\mathbf{x}_n+h\,\mathbf{f}(\mathbf{x}_n,\boldsymbol\theta)$
con la regla de la cadena, con
$\mathbf{a}_n=\partial\mathcal{L}/\partial\mathbf{x}_n$. La matriz jacobiana de
un paso es $\mathbf{I}+h\mathbf J(\mathbf{x}_n)$, de modo que

<!--en:1bcdbd46-->
Comparemos esto con un paso explícito de Euler de la ODE adjunta
(:eqref:`eq_mdl-ode-adjoint`) desde $t_{n+1}$ hacia atrás hasta $t_n$:

<!--en:cca13e9b-->
Las dos actualizaciones solo difieren en dónde se evalúa la matriz jacobiana: al
inicio $\mathbf{x}_n$ del paso hacia adelante o en su extremo $\mathbf{x}_{n+1}$.
La suma de la :eqref:`eq_mdl-ode-discrete-adjoint` es una regla del rectángulo
para la integral de la :eqref:`eq_mdl-ode-adjoint-grad`. Así, la retropropagación a
través de un solucionador es un *adjunto discreto*, mientras que un solucionador
aplicado a la ODE adjunta es el *adjunto continuo* discretizado. La literatura
denomina a estas dos vías «discretizar y luego optimizar» (en inglés,
discretize-then-optimize), que corresponde al «discretizar y luego diferenciar» de
nuestra ejecución de entrenamiento, y «optimizar y luego discretizar» (en
inglés, optimize-then-discretize) :cite:`Kidger.2022`. La primera produce el
gradiente exacto del programa, la segunda aproxima el gradiente del flujo y,
para Euler, ambos gradientes difieren en primer orden en $h$. De todo lo visto
en esta subsección, esta es la afirmación clave.

<!--en:e8df48fa-->
El ejemplo escalar muestra ambos gradientes a la vez. Para $\dot{x}=\theta x$,
el programa de Euler es $x_N=(1+h\theta)^Nx_0$, por lo que
$\partial x_N/\partial\theta=Nh(1+h\theta)^{N-1}x_0=T\,x_N/(1+h\theta)$ y el
adjunto discreto da
$\partial\mathcal{L}/\partial\theta=T\,x_N^2/(1+h\theta)$. Con
$\theta=T=x_0=1$, esto vale $6.116$ para $N=10$, $7.244$ para $N=100$ y $7.374$
para $N=1000$, frente al valor exacto $e^2=7.389$. Las diferencias $1.27$,
$0.145$ y $0.0148$ se reducen por un factor de diez cada vez que $N$ se
multiplica por diez.

<!--en:1a36c9c6-->
El campo espiral de la :numref:`sec_mdl-odes-solvers`,
$\dot{\mathbf{x}}=\mathbf A\mathbf{x}$ con
$\mathbf A=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$,
ofrece la misma comprobación en dos dimensiones con todos los ingredientes en
forma cerrada. Para un campo lineal, la matriz jacobiana es $\mathbf A$ en todo
punto, de modo que las dos recurrencias anteriores coinciden exactamente. Lo que
queda por medir es el error que ambas cometen respecto al flujo, cuando los
estados, el adjunto y la suma se calculan con Euler.

<!--en:d975588e-->
Tomemos como $\boldsymbol\theta$ los elementos de $\mathbf A$ y
$\mathcal{L}=\tfrac12\|\mathbf{x}(T)\|^2$. La trayectoria es
$e^{\mathbf At}\mathbf{x}_0$, el adjunto es
$\mathbf{a}(t)=e^{\mathbf A^\top(T-t)}\mathbf{x}(T)$ (la solución de
$\dot{\mathbf{a}}=-\mathbf A^\top\mathbf{a}$) y, como
$\partial\mathbf{f}/\partial A_{ij}=x_j\mathbf{e}_i$, el gradiente de la
:eqref:`eq_mdl-ode-adjoint-grad` pasa a ser
$\partial\mathcal{L}/\partial \mathbf A=\int_0^T\mathbf{a}(t)\,\mathbf{x}(t)^\top dt$.

<!--en:6bc091a1-->
La celda implementa a mano el barrido hacia atrás de la
:eqref:`eq_mdl-ode-discrete-adjoint` para $T=2$. Su primera línea de salida
contrasta el barrido con las diferencias finitas centradas del mismo programa en
$N=1000$ pasos, lo que solo confirma que el barrido está bien programado. La
distancia que importa es la que hay respecto al gradiente del flujo exacto. Para
medirla, la celda evalúa la integral del adjunto continuo mediante la regla del
trapecio con $2000$ intervalos, usando $\mathbf{a}$ y $\mathbf{x}$ obtenidos de
la exponencial de matriz, y la compara con el adjunto discreto para tres números
de pasos.

<!--en:5288d26e-->
El barrido coincide con las diferencias finitas hasta aproximadamente $10^{-10}$,
la exactitud de las propias diferencias. Su brecha respecto al gradiente del
flujo cae de $2.9\times10^{-2}$ a $2.8\times10^{-3}$ y a $2.8\times10^{-4}$: un
factor de diez menos cada vez que $N$ se multiplica por diez, como en el caso
escalar.

<!--en:96b45bd4-->
### Memoria y deriva

<!--en:1ae882e5-->
La ODE adjunta necesita $\mathbf{x}(t)$ en cada paso hacia atrás, porque la
matriz jacobiana se evalúa en ese punto. Existen dos formas de proporcionarlo:
almacenar los estados hacia adelante, como hace la retropropagación, lo que
cuesta una memoria proporcional a $N$; o reintegrar $\dot{\mathbf{x}}=\mathbf{f}$
hacia atrás desde $\mathbf{x}(T)$ junto con $\mathbf{a}$, lo que mantiene la
memoria constante en $N$ a cambio de una evaluación adicional del campo por
paso. La segunda opción suena demasiado buena para ser cierta, y el caso más
sencillo muestra por qué: amplifica los errores.

<!--en:3b047a94-->
Para $\dot{x}=-\lambda x$ con $\lambda>0$, la integración hacia atrás resuelve
$\dot{x}=+\lambda x$. Por tanto, un error absoluto $\delta$ en el valor
almacenado $x(T)$ se convierte en $e^{\lambda T}\delta$ al llegar a $t=0$.

<!--en:0549bb3b-->
¿Qué tamaño tiene $\delta$? Imaginemos un estado con dos modos. Uno decae a la
tasa $\lambda=50$, la tasa rápida del ejemplo rígido de la
:numref:`sec_mdl-stiffness-implicit`, mientras que el otro apenas se mueve.
Supongamos que el modo rápido apunta a lo largo de una diagonal, de modo que
todas las coordenadas contienen una componente de él. En el instante $T$, el
modo rápido ya se ha extinguido, las coordenadas almacenadas son del orden de la
unidad y la precisión doble redondea cada una a aproximadamente $10^{-16}$. El
redondeo no distingue modos: parte del error cae a lo largo de la dirección
rápida, así que $\delta\approx10^{-16}$. El estado inicial reconstruido se
desvía entonces en $2.7\times10^{-11}$ para $T=0.25$, en $7\times10^{-6}$ para
$T=0.5$ y en $5\times10^{5}$ para $T=1$, una cifra mayor que el propio estado.
Un número en precisión doble almacena unos dieciséis dígitos, y un factor de
$e^{50}\approx5\times10^{21}$ supera en cinco dígitos esa capacidad. El
ejercicio :exref:`ex_mdl-odes-solvers-backward-reconstruction` mide este
crecimiento.

<!--en:967a9b07-->
Para la espiral, cuyos valores propios tienen parte real $-0.5$, el factor en
$T=2$ es solo $e$. Un flujo que se contrae con fuerza hacia adelante se expande
con la misma fuerza hacia atrás, de modo que la reintegración ahorra memoria a
costa de la deriva. Para campos rígidos, el *guardado de checkpoints*
(:numref:`subsec_mdl-checkpointing`) es la opción más robusta: almacena el
estado solo en unos pocos checkpoints y vuelve a calcular los estados
intermedios hacia adelante desde el checkpoint anterior, de modo que nada se
integra nunca a contracorriente del flujo. Con un checkpoint cada $\sqrt N$
pasos, el barrido hacia atrás mantiene unos $2\sqrt N$ estados ($63$ en lugar de
$1000$ para $N=1000$) a costa de una pasada hacia adelante adicional.

<!--en:8359a983-->
Esto nos deja tres vías para obtener un gradiente. ¿Cuál conviene usar? La
retropropagación a través del solucionador, con checkpoints cuando escasea la
memoria: devuelve el gradiente exacto del programa que se ejecuta en realidad.
El adjunto continuo es aquello a lo que converge ese gradiente y la fórmula con
la que razonamos. Reintegrar el estado es un último recurso, reservado para
campos no rígidos.

<!--en:bf80cdb3-->
## Flujos normalizantes continuos

<!--en:5216900a-->
Una ecuación diferencial ordinaria neuronal desplaza puntos. Un modelo generativo entrenado por máxima verosimilitud debe indicar además qué probabilidad tiene cada una de sus salidas, por lo que ahora seguimos una densidad a lo largo del flujo.

<!--en:aab8ecf9-->
### Densidad a lo largo de un flujo

<!--en:d9b3f234-->
Al hacer pasar muestras a través de un flujo, este se convierte en un generador: basta extraer $\mathbf{x}(0)$ de una densidad sencilla $p_0$ e integrar. Entrenar un generador de este tipo por máxima verosimilitud requiere conocer la densidad de la salida. Un *flujo normalizante* es una red invertible entrenada de esta manera, y su densidad se obtiene mediante la fórmula del cambio de variables de la :numref:`sec_mdl-joint-distributions`: para una aplicación invertible y diferenciable $\mathbf{g}$ con matriz jacobiana $\mathbf J_{\mathbf{g}}$,

<!--en:781ca0e0-->
La log-densidad disminuye en el logaritmo del factor por el que $\mathbf{g}$ expande el volumen cerca de $\mathbf{x}$. Un flujo normalizante compuesto por muchas capas necesita un log-determinante por cada capa y cada muestra. Un determinante general cuesta $O(d^3)$ operaciones, cerca de $2\times10^{10}$ para el valor $d=3072$ de una imagen en color de $32\times32$. Por eso, los flujos discretos restringen sus capas a matrices jacobianas triangulares, cuyo determinante es el producto de la diagonal, o a matrices jacobianas de la forma identidad más rango bajo, como $\det(\mathbf{I}+\mathbf{u}\mathbf{v}^\top)=1+\mathbf{v}^\top\mathbf{u}$. Ambos determinantes cuestan $O(d)$.

<!--en:86f7c172-->
En tiempo continuo la fórmula se simplifica. Empecemos por una dimensión. El campo $\dot{x}=\theta x$ en $\mathbb{R}$ tiene el flujo $\Phi_t(x)=e^{\theta t}x$, que estira cada intervalo por un factor $e^{\theta t}$. La densidad transportada se divide por ese factor de estiramiento, de modo que $\log p_t(x(t))=\log p_0(x_0)-\theta t$ y $\tfrac{d}{dt}\log p_t(x(t))=-\theta$. El número $\theta$ es la matriz jacobiana de $1\times1$ del campo y, por tanto, también su traza.

<!--en:99fdb001-->
La espiral es nuestro ejemplo a lo largo del capítulo en dos dimensiones. Su flujo $e^{\mathbf At}=e^{-t/2}e^{t\mathbf K}$ consiste en una rotación seguida de una contracción por $e^{-t/2}$ (:numref:`sec_mdl-odes-solvers`). Un disco se transforma en otro cuyo radio es $e^{-t/2}$ veces el original, por lo que su área se multiplica por $e^{-t}$ y la densidad a lo largo de cada trayectoria aumenta en un factor $e^{t}$. Aquí $\operatorname{tr}\mathbf A=-1$, así que la tasa de cambio de la log-densidad vuelve a ser menos la traza. La :numref:`fig_mdl-dyn-divergence-volume` representa este caso junto a un campo que conserva el área y otro que la expande: el disco más oscuro de la espiral, en $t=1.2$, tiene $e^{-1.2}\approx0.30$ del área del más claro.

<!--en:d39f283b-->
![Un disco de muestras transportado por los flujos exactos de tres campos lineales, mostrado en $t=0$, $0.6$ y $1.2$ (más oscuro cuanto más tarde); la línea punteada es la trayectoria del centro. La densidad a lo largo de una trayectoria cambia por el factor $e^{-t\operatorname{tr}\mathbf A}$: aumenta donde el flujo se contrae (izquierda, la espiral), permanece constante en el punto de silla que conserva el área aunque cambie la forma (centro), y disminuye donde el flujo se expande (derecha).](../img/mdl-dyn-divergence-volume.svg)

<!--en:a7f839ca-->
### El cambio de variables instantáneo

<!--en:70769ca4-->
Ambos ejemplos eran lineales y en los dos la log-densidad variaba a razón de menos la traza. El caso general solo requiere una propiedad de los determinantes: en un paso corto, la aplicación de flujo está cerca de la identidad, y el determinante de una matriz cercana a la identidad viene regido por su traza.

<!--en:ecf0cd39-->
**Lema.** *Para toda matriz cuadrada $\mathbf J$, $\det(\mathbf{I}+h\mathbf J)=1+h\operatorname{tr}\mathbf J+O(h^2)$.*

<!--en:53f0f366-->
**Demostración.** La fórmula de permutaciones (:numref:`subsec_mdl-determinant-general`) expresa el determinante como una suma con signo, sobre todas las permutaciones, de productos con un elemento de cada fila y cada columna. Toda permutación distinta de la identidad escoge al menos dos elementos fuera de la diagonal, cada uno de orden $O(h)$, por lo que aporta $O(h^2)$. La permutación identidad aporta $\prod_i(1+hJ_{ii})=1+h\sum_iJ_{ii}+O(h^2)$. $\blacksquare$

<!--en:3e83488d-->
**Proposición (cambio de variables instantáneo).** *Sea $\dot{\mathbf{x}}=\mathbf{f}(\mathbf{x},t)$ con $\mathbf{f}$ continuamente diferenciable en $(\mathbf{x},t)$ y globalmente lipschitziana en $\mathbf{x}$, de modo que cada aplicación de flujo $\Phi_t$ es una biyección $C^1$ con inversa $C^1$ (la solución de un campo $C^1$ es $C^1$ respecto a su valor inicial :cite:`Hairer.Norsett.Wanner.1993`, y la inversa recorre el campo hacia atrás). Sea $\mathbf{x}(0)\sim p_0$ para una densidad positiva y diferenciable $p_0$. Entonces la densidad $p_t$ de $\mathbf{x}(t)$ existe y es positiva, y a lo largo de cada trayectoria* :cite:`Chen.Rubanova.Bettencourt.ea.2018`

<!--en:9f2ca7b2-->
**Demostración.** La densidad existe por la :eqref:`eq_mdl-ode-discrete-cov` aplicada a la biyección $\Phi_t$, y es positiva porque $p_0$ lo es y la matriz jacobiana de una aplicación con inversa diferenciable es no singular. En un intervalo corto, el flujo avanza mediante la aplicación $\Phi_{t\to t+h}(\mathbf{x})=\mathbf{x}+\int_t^{t+h}\mathbf{f}(\mathbf{x}(s),s)\,ds$. Al derivar respecto a $\mathbf{x}$ y usar la continuidad de $\mathbf J$, su matriz jacobiana es $\mathbf{I}+h\mathbf J+o(h)$, donde $\mathbf J=\partial\mathbf{f}/\partial\mathbf{x}$ se evalúa en $(\mathbf{x}(t),t)$ y $o(h)$ agrupa los términos que se anulan más rápido que $h$. Aplicamos la :eqref:`eq_mdl-ode-discrete-cov` a esta aplicación y desarrollamos con el lema, que tolera la perturbación: sustituir $h\mathbf J$ por $h\mathbf J+o(h)$ solo altera el determinante en $o(h)$. Para $h$ pequeño el determinante está cerca de $1$ y, por tanto, es positivo, de modo que se puede omitir el valor absoluto:

<!--en:66f6e58c-->
usando $\log(1+u)=u+O(u^2)$. Restamos $\log p_t(\mathbf{x}(t))$, dividimos por $h$ y hacemos tender $h\to0$. $\blacksquare$

<!--en:533ac7dd-->
Las hipótesis parecen más exigentes de lo que son. Solo piden que toda aplicación de flujo sea una biyección suave, algo que garantiza un campo con activaciones suaves y lipschitzianas como tanh. La esencia de la proposición está en esa única línea con la traza.

<!--en:2ebe0b4b-->
La traza de la matriz jacobiana es la *divergencia* $\nabla\cdot\mathbf{f}$ del campo, es decir, la tasa local a la que el flujo expande el volumen. Donde el campo separa las muestras ($\operatorname{tr}\mathbf J>0$), la log-densidad a lo largo de cada trayectoria disminuye, y donde las comprime, aumenta. Al integrar la :eqref:`eq_mdl-ode-instant-cov` a lo largo de una trayectoria se obtiene

<!--en:fb553e40-->
La suma de log-determinantes por capa de un flujo discreto se ha convertido en una integral de trazas. Un modelo que la calcula integrando el par $(\mathbf{x},\log p)$ con cualquier solucionador de ecuaciones diferenciales ordinarias es un **flujo normalizante continuo** (en inglés, continuous normalizing flow, CNF) :cite:`Chen.Rubanova.Bettencourt.ea.2018`. No exige ninguna restricción sobre la arquitectura de $\mathbf{f}$. Para evaluar la densidad de un punto dado $\mathbf{x}(T)$, integramos el campo hacia atrás desde ese punto hasta $\mathbf{x}(0)$, acumulamos la traza en el camino y evaluamos $p_0$ allí. Las verosimilitudes de los modelos de difusión se calculan así (:numref:`sec_diffusion-design-space`). Nada en la fórmula privilegia un sentido del tiempo: los generadores de la :numref:`sec_mdl-score-matching-diffusion-flow` y la :numref:`sec_mdl-flow-matching-transport` sitúan el ruido en el tiempo final y los datos en $t=0$, y la misma fórmula sirve para ellos.

<!--en:f988200a-->
Para un campo lineal, la integral de la traza es $t\operatorname{tr}\mathbf A$, y al comparar la :eqref:`eq_mdl-ode-cnf-likelihood` con la :eqref:`eq_mdl-ode-discrete-cov` para la aplicación $e^{\mathbf At}$ resulta $\log\det e^{\mathbf At}=t\operatorname{tr}\mathbf A$. Para una matriz diagonalizable $\mathbf A=\mathbf V\boldsymbol\Lambda \mathbf V^{-1}$, la identidad también se deduce en una línea a partir de los valores propios,

<!--en:8998433d-->
y la comparación de ambas fórmulas la demuestra para toda $\mathbf A$.

<!--en:df06a3de-->
La proposición sigue una trayectoria a la vez. Formulada para toda la densidad en conjunto, la misma ley es la ecuación de continuidad de la mecánica de fluidos, que se deduce en la :numref:`sec_mdl-fokker-planck-probability-flow` junto con el término que añade el ruido.

<!--en:0ca8b110-->
### Comprobación de la integral de la traza

<!--en:40874600-->
Un campo lineal constituye una prueba débil de la proposición: su traza es constante y la integral es solo $t\operatorname{tr}\mathbf A$. Un campo no lineal es una prueba verdadera, porque su traza cambia a lo largo de la trayectoria. Tomemos el campo plano $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)$ con $8$ unidades ocultas y pesos aleatorios. Su matriz jacobiana y su traza son explícitas:

<!--en:c12583f6-->
mediante la propiedad cíclica $\operatorname{tr}\big(\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1\big)=\operatorname{tr}\big(\mathrm{diag}(\mathbf{s})\,\mathbf W_1\mathbf W_2\big)$. La celda integra el par $(\mathbf{x},\int\operatorname{tr}\mathbf J\,dt)$ con RK4 hasta $T=1$ y conserva la trayectoria. Imprime la menor y la mayor traza encontradas en el recorrido y luego compara la integral con $\log|\det D\Phi_T|$, donde la matriz jacobiana $D\Phi_T$ de la aplicación de flujo se calcula mediante diferencias finitas centradas de la propia aplicación de flujo.

<!--en:2b35f98d-->
La traza sí varía: la primera línea muestra el intervalo que recorre a lo largo de la trayectoria. La anchura del intervalo depende de la realización aleatoria de los pesos. Lo habitual es una décima o más, y en algunas realizaciones el intervalo contiene el cero, de modo que el flujo expande el área en un tramo del recorrido y la comprime en otro. Sin embargo, la integral y el log-determinante coinciden en ocho dígitos o más, la exactitud del solucionador y de las diferencias finitas. Nada en la proposición hacía uso de la linealidad.

<!--en:4394988b-->
### El estimador de la traza de Hutchinson

<!--en:baad29a4-->
La fórmula anterior para $\operatorname{tr}\mathbf J$ aprovechaba la estructura de un campo de una sola capa. En una red general, la traza requiere los $d$ elementos diagonales de $\mathbf J$, lo que cuesta $d$ pasadas en modo inverso, una por coordenada. La traza ya ha sustituido un determinante de $O(d^3)$ por $d$ pasadas. Una proyección aleatoria sustituye esas $d$ pasadas por una sola y devuelve una estimación insesgada pero ruidosa :cite:`Hutchinson.1989`.

<!--en:a6b9d35a-->
**Proposición (estimador de Hutchinson).** *Para toda matriz $\mathbf M\in\mathbb{R}^{d\times d}$ y todo vector aleatorio $\boldsymbol\epsilon\in\mathbb{R}^d$ con $\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]=\mathbf{I}$, como un vector gaussiano estándar o un vector de Rademacher con elementos independientes $\pm1$ equiprobables,*

<!--en:3074738e-->
**Demostración.** $\mathbb{E}[\boldsymbol\epsilon^\top \mathbf M\boldsymbol\epsilon] =\mathbb{E}[\operatorname{tr}(\mathbf M\boldsymbol\epsilon\boldsymbol\epsilon^\top)] =\operatorname{tr}(\mathbf M\,\mathbb{E}[\boldsymbol\epsilon\boldsymbol\epsilon^\top]) =\operatorname{tr}(\mathbf M)$, por la propiedad cíclica de la traza y su linealidad, que le permite conmutar con la esperanza. $\blacksquare$

<!--en:1fd7b7eb-->
El estimador solo accede a $\mathbf J$ mediante $\boldsymbol\epsilon^\top \mathbf J$, un producto vector-jacobiana que equivale a una pasada en modo inverso a través de $\mathbf{f}$ con $\boldsymbol\epsilon$ como semilla, sin llegar a formar la matriz jacobiana. Para el campo de una capa oculta, el producto es explícito,

<!--en:c53f2a8c-->
y cuesta aproximadamente lo mismo que evaluar $\mathbf{f}$. Un CNF calcula uno de estos productos en cada evaluación del campo, por lo que la verosimilitud cuesta una pasada hacia atrás adicional por cada evaluación del campo. Este es el método que :citet:`Grathwohl.Chen.Bettencourt.ea.2018` denominaron FFJORD.

<!--en:a2050259-->
La proposición afirma que el promedio sobre varias sondas converge a la traza. No dice con qué rapidez, y para una sola sonda esa es toda la cuestión. Con $\mathbf S=(\mathbf J+\mathbf J^\top)/2$, una sonda de Rademacher tiene varianza $2\sum_{i\ne j}S_{ij}^2$ y una sonda gaussiana tiene varianza $2\sum_{i,j}S_{ij}^2$, la misma suma pero incluyendo la diagonal (ejercicio :exref:`ex_mdl-odes-solvers-hutchinson-variance`). La traza solo ve la diagonal de $\mathbf J$, mientras que el ruido de una sonda de Rademacher solo procede de lo que queda fuera de ella.

<!--en:5ed4ca9a-->
Probemos el estimador en un campo de dimensión $d=50$ cuya traza podemos predecir: una parte aleatoria de una capa oculta con $64$ unidades tanh y una atracción hacia el origen, $\mathbf{f}(\mathbf{x})=\mathbf W_2\tanh(\mathbf W_1\mathbf{x}+\mathbf{b}_1)-\mathbf{x}$. Su matriz jacobiana es $\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$, de modo que la atracción aporta $-50$ a la traza y la parte aleatoria un número de orden uno. La atracción también suma $-\boldsymbol\epsilon^\top\boldsymbol\epsilon$ a cada estimación. Para una sonda de Rademacher esto vale exactamente $-50$, y todo el ruido proviene de la parte aleatoria. Para una sonda gaussiana, $\boldsymbol\epsilon^\top\boldsymbol\epsilon$ es a su vez aleatorio, y las dos fórmulas de varianza indican cuánto cuesta eso. Difieren en el término diagonal $2\sum_iS_{ii}^2$, y aquí cada $S_{ii}=J_{ii}$ está cerca de $-1$, así que la varianza de una sonda gaussiana debería superar a la de una sonda de Rademacher en aproximadamente $2\cdot50=100$. La celda extrae $m=1000$ sondas de cada tipo y calcula cada $\boldsymbol\epsilon^\top\mathbf J$ en modo inverso.

<!--en:28dcd5a5-->
Evaluamos ahora el producto vector-jacobiana en modo inverso $\boldsymbol\epsilon_k^\top \mathbf{J}$ en `x` para las $m = 1000$ sondas de Rademacher (`E`) y gaussianas (`E_gauss`), y comparamos las estimaciones de la traza $\boldsymbol\epsilon_k^\top \mathbf{J}\boldsymbol\epsilon_k$ y sus desviaciones estándar con una sola sonda frente a la traza exacta `tr_tanh - d`:

<!--en:c4fc66f0-->
Ambos promedios se sitúan a unos pocos errores estándar de la traza exacta, como corresponde a estimaciones insesgadas. Una sonda de Rademacher tiene una desviación estándar cercana a $5$, una décima parte de la traza: una sola pasada hacia atrás sitúa la traza con un margen del diez por ciento, mientras que el valor exacto requiere $50$ pasadas. Una sonda gaussiana tiene una desviación estándar de aproximadamente $11$, y $11^2-5^2=96$, cerca del $100$ previsto. Las sondas de Rademacher nunca son más ruidosas y, en este caso, resultan mucho más limpias.

<!--en:87424c23-->
Ese diez por ciento es propio de este campo, no del estimador. Sin la atracción hacia el origen, cada estimación de Rademacher se desplazaría exactamente en $+50$: la desviación estándar seguiría siendo $5$, la traza sería de orden uno y una sola sonda apenas diría nada sobre ella. A cuál de los dos casos se parece un modelo en alta dimensión es el tema del ejercicio :exref:`ex_mdl-odes-solvers-hutchinson-variance`.

<!--en:f0b08144-->
Una verosimilitud necesita algo más que una traza: necesita la integral $\int_0^T\operatorname{tr}\mathbf J\,dt$ a lo largo de una trayectoria, es decir, una estimación por paso del solucionador. Las sondas pueden suministrarse de dos maneras: manteniendo una sola sonda fija durante toda la integración, o extrayendo una nueva en cada paso. ¿Qué cabe esperar? Una sonda fija ve la suma $\sum_nh\,\mathbf J(\mathbf x_n)$ como una única matriz y estima su traza una sola vez, por lo que su ruido es el de una única estimación sea cual sea $N$. Las sondas nuevas cometen errores independientes, cada uno ponderado por $h=1/N$, de modo que el ruido de su suma decrece como $1/\sqrt N$. La siguiente celda sigue una trayectoria de Euler del mismo campo hasta $T=1$ con $N=10$, $100$ y $1000$ pasos y repite cada política $200$ veces con sondas de Rademacher, tomando $\boldsymbol\epsilon^\top\mathbf J$ del producto explícito anterior.

<!--en:913446d5-->
La integral exacta vuelve a estar cerca de $-50$, y las medias de ambas políticas coinciden con ella dentro del error de muestreo: la estimación es insesgada en ambos casos. Las dispersiones concuerdan con lo previsto. Una sonda fija presenta una desviación estándar de entre $5$ y $6$ para todo $N$. Las sondas nuevas se sitúan entre $1.5$ y $1.8$ con $N=10$, entre $0.5$ y $0.6$ con $N=100$ y justo por debajo de $0.2$ con $N=1000$: en cada fila, el valor de la sonda fija dividido por $\sqrt N$.

<!--en:d6fa6158-->
Las sondas nuevas tienen unas treinta veces menos ruido con $N=1000$ y cuestan lo mismo. ¿Por qué mantener fija la sonda? Porque una sonda fija deja al solucionador una ecuación diferencial ordinaria. Con $\boldsymbol\epsilon$ fijo, la estimación $\boldsymbol\epsilon^\top\mathbf J(\mathbf{x})\boldsymbol\epsilon$ es una función determinista del estado, de modo que sirve cualquier solucionador, un método adaptativo puede controlar su error y las ecuaciones adjuntas proporcionan el gradiente. Con una sonda nueva en cada evaluación, el lado derecho es ruido, y un solucionador que compare dos evaluaciones para ajustar el tamaño de paso estaría comparando dos realizaciones aleatorias. Nuestra celda pudo usar sondas nuevas porque sus pasos de Euler estaban fijados de antemano. FFJORD mantiene la sonda fija y acepta el ruido.

<!--en:9e9bfc2e-->
El entrenamiento puede convivir con ese ruido, porque nunca necesita una verosimilitud exacta, sino solo insesgada. La estimación entra linealmente en la log-verosimilitud, por lo que tanto la log-verosimilitud estimada como su gradiente son también insesgados, y un gradiente estocástico no pide más (:numref:`sec_mdl-stochastic-gradient-methods`). El ruido de las sondas se promedia en el minilote y a lo largo de las iteraciones, igual que el propio ruido del minilote. Lo que una sola sonda fija no puede ofrecer es la verosimilitud de un punto aislado. Un error de $5$ en la log-verosimilitud supone un factor de $e^5\approx150$ en la densidad, así que para ese fin se promedian muchas sondas, se extraen sondas nuevas sobre una cuadrícula fija de pasos o se calcula la traza exacta.

<!--en:879b4963-->
El único ruido en esta sección residía en las sondas; las trayectorias en sí eran deterministas. Un modelo de difusión añade ruido nuevo al estado en cada paso, y los incrementos que escalan como $\sqrt{h}$ invalidan los desarrollos de Taylor en los que se apoyaba esta sección. Integrar una ecuación de ese tipo requiere un cálculo propio (:numref:`sec_mdl-sdes`).

<!--en:30ac03ff-->
## Resumen

<!--en:96efdf57-->
Un bloque residual es un paso de Euler, y un único campo con pasos cada vez
más pequeños da lugar a una ecuación diferencial ordinaria neuronal, cuyo flujo
exacto es invertible y cuyo número de pasos queda en manos de un solucionador.
Ambas ventajas tienen límites: en $\mathbb{R}$ un flujo conserva el orden, de
modo que $x\mapsto-x$ necesita una segunda dimensión, y un campo entrenado a
través de diez pasos de Euler se ajusta al programa de diez pasos, mientras que
uno entrenado con RK4 se ajusta al flujo a cambio de cuatro veces más
evaluaciones del campo. El gradiente de una pérdida sobre $\mathbf{x}(T)$ es la
integral de $(\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a}$ a
lo largo de la trayectoria, donde la variable adjunta $\mathbf{a}$ resuelve una
ecuación diferencial ordinaria lineal hacia atrás a partir de
$\nabla\ell(\mathbf{x}(T))$; la retropropagación a través de Euler es exacta
para el programa y queda a $O(h)$ de este gradiente. Volver a integrar el
estado hacia atrás ahorra memoria, pero amplifica un error almacenado por un
factor de $e^{\lambda T}$ en un modo que decae a tasa $\lambda$. A lo largo de
una trayectoria se cumple $\tfrac{d}{dt}\log p_t=-\operatorname{tr}\mathbf J$:
una traza allí donde un flujo discreto necesita un determinante. El estimador
de Hutchinson obtiene la traza con un producto vector-jacobiana por sonda, sin
sesgo pero con un ruido que el entrenamiento promedia y una verosimilitud
aislada no.

<!--en:2294243a-->
## Ejercicios

<!--en:858e94b6-->
1. [code] **Lo que un flujo no puede representar.** ● Dos trayectorias de un
   campo con constante de Lipschitz $L$ satisfacen
   $e^{-Lt}\|\mathbf{x}-\mathbf{y}\|\le\|\Phi_t(\mathbf{x})-\Phi_t(\mathbf{y})\|\le e^{Lt}\|\mathbf{x}-\mathbf{y}\|$
   (ejercicio :exref:`ex_mdl-odes-solvers-trajectory-separation` de la
   :numref:`sec_mdl-odes-solvers`), y en la :numref:`subsec_mdl-flow-order` se
   demostró que ningún flujo en $\mathbb{R}$ invierte el orden
   :cite:`Dupont.Doucet.Teh.2019`.
    1. Sea $d=1$. Use la cota inferior para dar una segunda demostración de que
       $\Phi_T$ es estrictamente creciente y demuestre que
       $\Phi_T(1)-\Phi_T(-1)\ge2e^{-LT}$. ¿Cuál de las dos afirmaciones, la de
       orden o la de distancia, proporciona la proposición del texto, y cuál
       necesita la cota?
    1. El ejemplo de entrenamiento lleva los puntos de la circunferencia $(0,\pm1)$,
       separados por una distancia de $2$, a $(1.5,\pm0.4)$, separados por
       $0.8$. Demuestre que el flujo exacto en tiempo $T$ de un campo con
       constante de Lipschitz $L$ solo puede lograrlo si
       $LT\ge\ln2.5\approx0.92$, mientras que el eje largo, estirado de $2$ a
       $2.4$, solo exige $LT\ge\ln1.2$. Un campo tanh con una capa oculta
       cumple $L\le\|\mathbf W_2\|_2\|\mathbf W_1\|_2$ porque $\tanh$ es
       $1$-Lipschitz. Calcule esta cota para el campo entrenado con RK4 y
       compruebe la desigualdad.
    1. Sumerja $\mathbb{R}$ en $\mathbb{R}^2$ mediante $x\mapsto(x,0)$.
       Demuestre que todo campo lineal $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$
       cuya aplicación en tiempo uno envía $(x,0)$ a $(-x,0)$ para todo $x$
       cumple $e^{\mathbf C}=-\mathbf{I}$. *Pista: un valor propio $-1$ de
       $e^{\mathbf C}$ proviene de un valor propio $\mu$ de $\mathbf C$ con
       $e^{\mu}=-1$, que no es real.* Encuentre un campo de este tipo cuyas
       trayectorias sean elipses en lugar de circunferencias.
    1. Modifique la celda de entrenamiento para ajustar la aplicación
       $x\mapsto-x$ sobre $64$ puntos equiespaciados de $[-1,1]$ con un campo de
       dimensión de entrada y salida $1$ y $N=10$ pasos de Euler. ¿Qué produce
       el modelo entrenado y por qué la pérdida se estabiliza en un valor que
       puede predecir antes del entrenamiento? Repita el experimento con un
       campo de dimensión $2$, entradas $(x,0)$ y la pérdida sobre la primera
       coordenada.
    1. Entrene de nuevo el modelo unidimensional con $N=1$ y $h=1$, y evalúelo
       con $N=1$ y con $N=100$ pasos de tamaño $h=0.01$. Relacione ambos
       resultados con la proposición y con la condición $hL<1$.
   :exlabel:`ex_mdl-odes-solvers-flow-expressivity`

<!--en:673b0e48-->
1. **Adjunto con una pérdida acumulada.** ● Las ecuaciones adjuntas (la
   :eqref:`eq_mdl-ode-adjoint` y la :eqref:`eq_mdl-ode-adjoint-grad`) tratan
   una pérdida sobre el punto final. Regularizadores como la energía cinética
   $\int_0^T\|\mathbf{f}(\mathbf{x}(t),\boldsymbol\theta,t)\|^2\,dt$ de
   :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` acumulan un costo a lo largo de la
   trayectoria. Sea

   $$
   \mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol\theta, t)\,dt .
   $$

    1. Extienda la demostración variacional de la :eqref:`eq_mdl-ode-adjoint`
       para demostrar que el adjunto adquiere un término fuente,
       $\dot{\mathbf{a}} = -(\partial\mathbf{f}/\partial\mathbf{x})^\top\mathbf{a} - \nabla_{\mathbf{x}}\ell$
       con $\mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$, y que
       $\partial\mathcal{L}/\partial\boldsymbol\theta = \int_0^T \big((\partial\mathbf{f}/\partial\boldsymbol\theta)^\top\mathbf{a} + \nabla_{\boldsymbol\theta}\ell\big)\,dt$.
    1. En su lugar, :citet:`Finlay.Jacobsen.Nurbekyan.ea.2020` añaden al estado
       una coordenada $E$ con $\dot{E} = \ell$ y $E(0) = 0$, y suman $E(T)$ a
       la pérdida del punto final. Aplique la :eqref:`eq_mdl-ode-adjoint` al
       estado extendido $(\mathbf{x},E)$ y demuestre que reproduce el apartado
       (a).
    1. Para la energía cinética, $\ell = \|\mathbf{f}\|^2$. Escriba
       $\nabla_{\mathbf{x}}\ell$ como un producto vector-jacobiana. ¿Cuántas
       pasadas en modo inverso a través de $\mathbf{f}$ requiere entonces un
       paso de la ODE adjunta?
   :exlabel:`ex_mdl-odes-solvers-running-loss-adjoint`

<!--en:7e8e8432-->
1. [code] **Reconstrucción hacia atrás de la trayectoria.** ● El adjunto
   continuo puede evitar el almacenamiento de los estados de la pasada hacia
   adelante integrando $\mathbf{x}(t)$ hacia atrás desde $\mathbf{x}(T)$ junto
   con $\mathbf{a}(t)$. En la :numref:`sec_mdl-adjoint-method` se mostró que un
   modo que decae a tasa $\lambda$ amplifica entonces un error $\delta$ en el
   estado almacenado $\mathbf{x}(T)$ hasta $e^{\lambda T}\delta$.
    1. Sea $\mathbf R$ la rotación de $0.6$ radianes y
       $\mathbf C=\mathbf R\,\mathrm{diag}(-50,-1)\,\mathbf R^\top$. Integre
       $\dot{\mathbf{x}}=\mathbf C\mathbf{x}$ desde $(1,1)$ hasta el tiempo $T$
       con $2000$ pasos de RK4 (`solve` con `rk4_step`), y luego integre hacia
       atrás desde el resultado durante el mismo tiempo, con un horizonte
       negativo. Indique el error de reconstrucción para $T=0.25$, $0.5$, $1$ y
       $2$, y compare su crecimiento con $e^{50T}\delta$. ¿Qué valor de
       $\delta$ se ajusta? ¿Por qué está más cerca de $10^{-17}$ que del
       $10^{-16}$ del texto? *Pista: ¿qué magnitud tienen las coordenadas de
       $\mathbf{x}(T)$?*
    1. Repita el experimento con la propia $\mathrm{diag}(-50,-1)$. A partir de
       $T=0.5$, reconstruye el inicio con mucha mayor exactitud que
       $\mathbf C$. ¿Por qué?
    1. El guardado selectivo de activaciones
       (:numref:`subsec_activation_checkpointing`) almacena el estado al inicio
       de cada segmento de la trayectoria. Un esquema híbrido reconstruye los
       estados dentro de un segmento integrando hacia atrás desde el checkpoint
       situado al final. Para la matriz $\mathbf C$ del apartado (a), ¿cuál es
       la mayor duración de segmento para la cual la deriva $e^{50T}\delta$ con
       $\delta=10^{-16}$ se mantiene por debajo de $10^{-8}$?
   :exlabel:`ex_mdl-odes-solvers-backward-reconstruction`

<!--en:d7fbb18e-->
1. **Log-determinante de un paso residual.** ●● El cambio de variables
   instantáneo de la :eqref:`eq_mdl-ode-instant-cov` es un límite de pasos
   infinitesimales. Un paso residual finito
   $F(\mathbf{x})=\mathbf{x}+\mathbf{g}(\mathbf{x})$ necesita su
   log-determinante exacto, como en las redes residuales invertibles de
   :citet:`Behrmann.Grathwohl.Chen.ea.2019`.
    1. Sea $\mathbf{g}$ Lipschitz con constante $c<1$. Para $d=1$, el argumento
       de una línea de la :numref:`subsec_mdl-flow-order` (un paso de Euler es
       creciente cuando $hL<1$) muestra que $F$ es estrictamente creciente y,
       por tanto, inyectiva. Para un $d$ general, escriba
       $F(\mathbf{x})=\mathbf{y}$ como una ecuación de punto fijo para
       $\mathbf{x}$ y use el teorema del punto fijo de Banach, como en la
       demostración de Picard-Lindelöf, para demostrar que $F$ es una biyección
       de $\mathbb{R}^d$. ¿Con qué rapidez converge la iteración de punto fijo?
    1. Demuestre que $\|\mathbf J_{\mathbf{g}}\|\le c$, donde
       $\mathbf J_{\mathbf{g}}$ es la matriz jacobiana de $\mathbf{g}$, y use
       los valores propios de $\mathbf J_{\mathbf{g}}$ para demostrar que

       $$
       \log\det(\mathbf{I} + \mathbf J_{\mathbf{g}})
       = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\big(\mathbf J_{\mathbf{g}}^k\big).
       $$

    1. Un paso de Euler tiene $\mathbf{g}=h\mathbf{f}$ y
       $\mathbf J_{\mathbf{g}}=h\mathbf J$. Compare
       $\log\det(\mathbf{I}+h\mathbf J)$ con el término
       $h\operatorname{tr}\mathbf J$ que acumula la
       :eqref:`eq_mdl-ode-cnf-likelihood` en cada paso. ¿Qué magnitud tiene la
       diferencia por paso y cuál es su total a lo largo de $T/h$ pasos?
    1. El estimador de Hutchinson de la :eqref:`eq_mdl-ode-hutchinson` estima
       $\operatorname{tr}(\mathbf J_{\mathbf{g}}^k)$ mediante
       $\boldsymbol{\epsilon}^\top \mathbf J_{\mathbf{g}}^k\boldsymbol{\epsilon}$.
       ¿Cuántos productos vector-jacobiana por sonda cuesta la serie truncada
       tras $K$ términos?
   :exlabel:`ex_mdl-odes-solvers-residual-logdet`

<!--en:ffb74c1c-->
1. [code] **Varianza del estimador de Hutchinson.** ● El estimador de la
   :eqref:`eq_mdl-ode-hutchinson` estima $\operatorname{tr}\mathbf M$ mediante
   $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ con una sola
   sonda $\boldsymbol{\epsilon}$. Sea $\mathbf S=(\mathbf M+\mathbf M^\top)/2$,
   de modo que
   $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}=\boldsymbol{\epsilon}^\top \mathbf S\boldsymbol{\epsilon}$.
    1. Demuestre que la varianza de
       $\boldsymbol{\epsilon}^\top \mathbf M\boldsymbol{\epsilon}$ es
       $2\|\mathbf S\|_F^2$ para sondas gaussianas y
       $2\sum_{i\neq j}S_{ij}^2$ para sondas de Rademacher. ¿Para qué matrices
       es exacta una sola sonda de Rademacher?
    1. Forme explícitamente la matriz jacobiana
       $\mathbf J=\mathbf W_2\,\mathrm{diag}(\mathbf{s})\,\mathbf W_1-\mathbf{I}$
       del campo con atracción hacia el origen a partir de los pesos y el punto
       del experimento de Hutchinson (es de $50\times50$). Evalúe ambas
       varianzas y compare sus raíces cuadradas con las dos desviaciones
       estándar de una sonda que imprimió el experimento. ¿Cuántas sondas
       necesita cada distribución para alcanzar un error estándar de $0.01$?
    1. En un CNF, $\mathbf M$ es la matriz jacobiana
       $\partial\mathbf{f}/\partial\mathbf{x}$ en dimensión $d$. Suponga que
       todos los elementos tienen una magnitud comparable. ¿Cómo escala con $d$
       el error estándar relativo
       $\sqrt{\textrm{Var}}/|\operatorname{tr}\mathbf M|$ de una sonda cuando
       los elementos de la diagonal comparten signo y cuando sus signos son
       aleatorios?
    1. Durante el entrenamiento, cada uno de los $B$ puntos de un minilote
       tiene su propia trayectoria y su propia sonda fija. ¿Cómo depende de $B$
       el ruido de la log-verosimilitud media? ¿Para qué valor de $B$ iguala al
       ruido que tiene un solo punto con sondas nuevas en $N=100$ pasos?
   :exlabel:`ex_mdl-odes-solvers-hutchinson-variance`

<!--en:f0af9483-->
1. [code] **Adjuntos discreto y continuo.** ●● La retropropagación a través de
   un solucionador deriva el programa ejecutado, mientras que un solucionador
   aplicado a la ODE adjunta de la :eqref:`eq_mdl-ode-adjoint` aproxima el
   gradiente del flujo exacto :cite:`Kidger.2022`. Compare ambas recurrencias
   paso a paso para un campo autónomo con matriz jacobiana
   $\mathbf J(\mathbf{x})=\partial\mathbf{f}/\partial\mathbf{x}$ y estados de
   la pasada hacia adelante $\mathbf{x}_n$.
    1. Para Euler hacia adelante, el adjunto discreto de la
       :eqref:`eq_mdl-ode-discrete-adjoint` calcula
       $\mathbf{a}_n=(\mathbf{I}+h\mathbf J(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$,
       mientras que un paso de Euler explícito de la ODE adjunta desde
       $t_{n+1}$ hacia atrás hasta $t_n$ calcula
       $\mathbf{a}_n=\mathbf{a}_{n+1}+h\mathbf J(\mathbf{x}_{n+1})^\top\mathbf{a}_{n+1}$.
       Acote la diferencia entre ambas actualizaciones para una $\mathbf{f}$
       suave. En un campo lineal ambas coinciden, y el texto señaló que la
       brecha respecto al gradiente del flujo es entonces el propio error de
       Euler. Concrete esto para el programa escalar $x_N=(1+h\theta)^Nx_0$:
       demuestre que la recurrencia calcula el gradiente
       $T\,x_N^2/(1+h\theta)$ hallado en el texto y que este equivale a
       $T\,x(T)^2\big(1-h\theta(1+\theta T)\big)+O(h^2)$.
    1. Derive un paso de Heun
       $\mathbf{x}_{n+1}=\mathbf{x}_n+\tfrac{h}{2}\big[\mathbf{f}(\mathbf{x}_n)+\mathbf{f}(\mathbf{u}_n)\big]$
       con $\mathbf{u}_n=\mathbf{x}_n+h\mathbf{f}(\mathbf{x}_n)$ para obtener
       su recurrencia del adjunto discreto. Demuestre que esta recurrencia es
       un paso de Heun de la ODE adjunta de $t_{n+1}$ a $t_n$ en el que
       $\mathbf J(\mathbf{x}_{n+1})$ se sustituye por $\mathbf J(\mathbf{u}_n)$.
       ¿En qué orden en $h$ difieren ambas actualizaciones?
    1. Para un campo lineal $\mathbf{f}(\mathbf{x})=\mathbf A\mathbf{x}$, un
       paso de RK4 multiplica el estado por $R(h\mathbf A)$, donde
       $R(z)=1+z+z^2/2+z^3/6+z^4/24$ es la función de estabilidad de RK4
       (:numref:`sec_mdl-euler-runge-kutta`; el ejercicio
       :exref:`ex_mdl-odes-solvers-rotating-modes` de esa sección la estudia en
       el eje imaginario). Demuestre que el adjunto discreto de RK4 es un paso
       de RK4 de la ODE adjunta.
    1. Sustituya el paso de Euler de `loss_and_grad_unrolled` por un paso de
       RK4 y calcule el gradiente de la pérdida desenrollada mediante
       diferencias finitas centradas en lugar de un barrido hacia atrás escrito
       a mano. Mida su brecha respecto al gradiente del adjunto continuo
       `g_cont` para $N=5$, $10$, $20$, $40$ y $80$ pasos. La regla del
       trapecio que calcula `g_cont` usa `n_quad = 2000` intervalos y solo
       alcanza una exactitud cercana a $10^{-7}$, así que refínela primero.
       ¿Qué pendiente mide? ¿Qué orden hereda el gradiente calculado a través
       de un solucionador de orden $p$?
   :exlabel:`ex_mdl-odes-solvers-re-derive-adjoint-equations`

<!--en:cd6fda23-->
1. [code] **Fórmula de Liouville.** ●● El cambio de variables instantáneo
   siguió una densidad a lo largo de una trayectoria. En este ejercicio se
   demuestra de una segunda manera, a través de la matriz jacobiana
   $\mathbf M(t)=D\Phi_t(\mathbf{x}_0)$ de la propia aplicación de flujo.
    1. Derive
       $\tfrac{d}{dt}\Phi_t(\mathbf{x}_0)=\mathbf{f}(\Phi_t(\mathbf{x}_0),t)$
       respecto a $\mathbf{x}_0$ para obtener la ecuación variacional
       $\dot{\mathbf M}=\mathbf J(\mathbf{x}(t),t)\,\mathbf M$ con
       $\mathbf M(0)=\mathbf{I}$.
    1. Demuestre la fórmula de Jacobi
       $\tfrac{d}{dt}\det \mathbf M=\operatorname{tr}(\mathbf M^{-1}\dot{\mathbf M})\det \mathbf M$
       para una $\mathbf M(t)$ invertible. *Pista: escriba
       $\det \mathbf M(t+h)=\det \mathbf M(t)\,\det\big(\mathbf{I}+h\mathbf M^{-1}\dot{\mathbf M}+O(h^2)\big)$
       y use el lema.*
    1. Concluya que
       $\log|\det D\Phi_T(\mathbf{x}_0)|=\int_0^T\operatorname{tr}\mathbf J(\mathbf{x}(t),t)\,dt$
       y deduzca la :eqref:`eq_mdl-ode-cnf-likelihood` a partir del cambio de
       variables discreto de la :eqref:`eq_mdl-ode-discrete-cov` aplicado a la
       biyección $\Phi_T$. Para un campo lineal, el resultado es la
       :eqref:`eq_mdl-ode-jacobi`.
    1. Integre $\dot{\mathbf M}=\mathbf J\mathbf M$ con RK4 junto con el campo
       tanh de $8$ unidades de la
       :numref:`sec_mdl-continuous-normalizing-flows`, en la celda que
       comprueba la integral de la traza (antes de que el experimento de
       Hutchinson reutilice los nombres de sus pesos), y compare
       $\log|\det \mathbf M(1)|$ con la integral de la traza y con el
       log-determinante que imprime esa celda.
   :exlabel:`ex_mdl-neural-odes-liouville`

<!--en:d7268f3f-->
[Discusiones](https://d2l.discourse.group/t/36868)

<!--en:089815a4-->
ODE neuronales, sensibilidad adjunta y flujos continuos<br>**ResNet de profundidad continua · ODE adjunta de Pontryagin · regla de la traza de Liouville · FFJORD de Hutchinson**

<!--en:7b8ccb28-->
::: {.slide title="Por qué los flujos normalizantes discretos topan con un muro O(d³)"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:c0c27b4b-->
Entrenar una capa discreta invertible $\mathbf{g} : \mathbb{R}^d \to \mathbb{R}^d$ por máxima verosimilitud exige el determinante jacobiano:

<!--en:adfa5c5d-->
- **El muro $O(d^3)$ del determinante:** Para una imagen RGB de $32 \times 32$ ($d = 3072$), $\det\mathbf{J}_{\mathbf{g}}$ cuesta $\approx 2 \times 10^{10}$ operaciones de punto flotante por capa, lo que impone restricciones triangulares o de acoplamiento.

<!--en:110c1108-->
- **Salida en tiempo continuo:** Sustituir las capas discretas por $\dot{\mathbf{x}} = \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ convierte $\log|\det\mathbf{J}|$ en la integral de la **traza** $-\int_0^T \operatorname{tr}(\mathbf{J})\,dt$, estimada de forma insesgada con 1 VJP.

<!--en:8aae0207-->
::: {.slide title="Redes residuales como discretizaciones de Euler hacia adelante"}

<!--en:9d2ab3cf-->
[De ResNet a las ODE]{.kicker}

<!--en:e1dec338-->
Colocar un bloque residual junto a un paso de Euler hacia adelante de una ODE revela que una ResNet es un sistema dinámico discretizado con tamaño de paso unitario $h = 1$:

<!--en:5ab5a57a-->
- **Bloque residual discreto ($l = 0, \ldots, L-1$):**
  $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}_{\boldsymbol{\theta}_l}(\mathbf{x}_l)$$

<!--en:e82272b9-->
- **Paso de Euler hacia adelante ($t_n = nh$):**
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$

<!--en:d697a073-->
- **Brecha cualitativa entre pasos y flujos:** En $\dot{x} = -x$, el flujo exacto $\Phi_t(x) = e^{-t}x$ es una biyección suave para todo $t \in \mathbb{R}$, mientras que un solo paso de Euler con $h = 1$ aplica $x \mapsto x - x = 0$ y colapsa todo $\mathbb{R}$ sobre el origen.

<!--en:a6b72098-->
::: {.slide title="El límite de las ODE neuronales: cuatro ventajas y cuatro contrapartidas"}

<!--en:e87e59a5-->
[El modelo continuo]{.kicker}

<!--en:14312d2d-->
Tomar el límite continuo $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ intercambia cuatro ventajas teóricas por cuatro contrapartidas prácticas:

<!--en:a30a93f2-->
- **1. Flujo biyectivo $\Phi_T$** $\leftrightarrow$ las trayectorias que no se cruzan conservan el orden en 1D.

<!--en:dd33f6ba-->
- **2. Solucionador adaptativo en evaluación** $\leftrightarrow$ el entrenamiento con Euler tosco ajusta un programa discreto.

<!--en:7418d847-->
- **3. ODE adjunta con memoria $O(1)$** $\leftrightarrow$ la integración hacia atrás del estado amplifica el redondeo en $e^{\lambda T}$.

<!--en:decef7ec-->
- **4. Verosimilitud por traza $-\operatorname{tr}(\mathbf{J})$** $\leftrightarrow$ las sondas de Hutchinson añaden varianza de Monte Carlo.

<!--en:1109e72b-->
::: {.slide title="Contrapartida 1: los flujos continuos en la recta conservan el orden"}

<!--en:00351b3f-->
[Capacidad expresiva topológica]{.kicker}

<!--en:795a5d87-->
Como las trayectorias de una ODE lipschitziana no pueden cruzarse en el espacio-tiempo, una ODE neuronal 1D tiene una capacidad expresiva estrictamente menor que la de un bloque residual de 1 paso:

<!--en:c6a0cba0-->
- **Monotonía estricta en $\mathbb{R}$:** Si $x < y$, sus trayectorias bajo $\dot{z} = f(z, t)$ nunca pueden encontrarse (por la unicidad de Picard-Lindelöf aplicada hacia atrás desde cualquier cruce), de modo que $\Phi_T(x) < \Phi_T(y)$ para todo $T > 0$.

<!--en:9ddf84aa-->
- **Por qué falla la reflexión $x \mapsto -x$ en 1D:** Intercambiar $-1$ y $+1$ invierte el orden. Un paso residual discreto $x + f(x)$ con $f(x) = -2x$ logra $x \mapsto -x$ porque $hL = 2 > 1$ salta por encima del cruce.

<!--en:48e010a7-->
- **Solución mediante aumento en 2D:** Incrustar $x \mapsto (x, 0) \in \mathbb{R}^2$ y rotar con $\dot{\mathbf{x}} = \pi\mathbf{K}\mathbf{x}$ produce $\Phi_1 = e^{\pi\mathbf{K}} = -\mathbf{I}$, que lleva $(x, 0) \to (-x, 0)$ a lo largo de semicircunferencias sin cruces.

<!--en:4505c23d-->
::: {.slide title="Discretizar y luego optimizar: entrenamiento a través de un solucionador"}

<!--en:aec61804-->
[Configuración del entrenamiento]{.kicker}

<!--en:31dc0fee-->
Para llevar $64$ puntos de la circunferencia unitaria a una elipse centrada en $(1.5, 0)$ con semiejes $(1.2, 0.4)$, se entrena una red `tanh` de 32 unidades retropropagando directamente a través de $N = 10$ pasos desenrollados ($h = 0.1$) de **Euler** o de **RK4**:

<!--en:87472d31-->
Evaluadas con el objetivo de 10 pasos con el que se entrenaron, ambas ejecuciones reducen el MSE final desde $O(1)$ hasta menos de $10^{-5}$.

<!--en:365e1832-->
::: {.slide title="Contrapartida 2: ¿se aprendió un flujo continuo o un programa?"}

<!--en:50dded7f-->
[Refinamiento en evaluación]{.kicker}

<!--en:6069aa9b-->
¿Qué ocurre si se evalúan los campos vectoriales entrenados con más pasos ($N = 100$ y $N = 1000$, manteniendo $Nh = 1$) para acercarse a sus verdaderos flujos continuos en tiempo 1, o si se comprueba la invertibilidad de ida y vuelta?

<!--en:8f14f44b-->
- **Euler entrenó un programa de 10 pasos:** Refinar el tamaño de paso hace que la red entrenada con Euler funcione *peor* (el error salta de $9 \times 10^{-4}$ a $2 \times 10^{-2}$), porque sus pesos compensaban el error de truncamiento de un paso tosco $h = 0.1$.

<!--en:801b1b5b-->
- **RK4 entrenó un verdadero flujo:** Como 10 pasos de RK4 ya eran exactos hasta la precisión de trabajo, su error final se mantiene en el mismo valor (alrededor de $10^{-3}$) para todos los números de pasos $N \in \{10, 100, 1000\}$.

<!--en:58243b4e-->
- **Error discreto de ida y vuelta:** Ejecutar $N$ pasos de Euler hacia adelante seguidos de $N$ pasos de Euler hacia atrás se desvía de $\mathbf{x}_0$ en $O(h) = O(1/N)$ ($5.5 \times 10^{-2} \to 5.5 \times 10^{-4}$).

<!--en:0d3a0d4e-->
::: {.slide title="Tres paradigmas para entrenar campos vectoriales continuos"}

<!--en:1498b5e7-->
[Compromisos computacionales]{.kicker}

<!--en:b9133b2a-->
- **Euler hacia adelante desenrollado ($N = 10$):** Cuesta $10$ evaluaciones hacia adelante $+ 10$ hacia atrás y memoria $O(N)$, pero ajusta la discretización tosca de 10 pasos (refinar $N$ en evaluación aumenta el error).

<!--en:fbecd518-->
- **RK4 clásico desenrollado ($N = 10$):** Cuesta $40$ evaluaciones hacia adelante $+ 40$ hacia atrás, y coincide con el flujo continuo verdadero hasta $O(h^4)$ con cualquier solucionador en evaluación.

<!--en:3732bd81-->
- **Score matching y flow matching (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** Ajustan por regresión directamente sobre valores objetivo en forma cerrada con **1 evaluación hacia adelante + 1 hacia atrás** y memoria $O(1)$, sin solucionador de ODE en el bucle de entrenamiento.

<!--en:1240b7f9-->
::: {.slide title="Retropropagación continua: el estado adjunto a(t)"}

<!--en:7136f201-->
[El método adjunto]{.kicker}

<!--en:5ef57e8d-->
En una red discreta, la diferenciación automática en modo inverso propaga la sensibilidad $\mathbf{a}_l = \frac{\partial\mathcal{L}}{\partial\mathbf{x}_l}$ hacia atrás desde la capa $l+1$ hasta la capa $l$. En tiempo continuo, se sigue el **estado adjunto** en cada instante $t \in [0, T]$:

<!--en:4c731ce5-->
- **Caso escalar resuelto ($\dot{x} = \theta x$, $x(0) = x_0$, $\mathcal{L} = \frac{1}{2}x(T)^2$):**
  - **Diferenciación directa:** Como $x(T) = e^{\theta T}x_0$, $\frac{\partial\mathcal{L}}{\partial\theta} = x(T)\frac{\partial x(T)}{\partial\theta} = T\,x(T)^2$ ($= e^2 \approx 7.389$ en $\theta = T = x_0 = 1$).
  - **Perspectiva adjunta:** Una perturbación del estado $\delta x(t)$ en el instante $t$ se amplifica por el flujo restante $e^{\theta(T-t)}$ hasta el instante $T$, de modo que $a(t) = e^{\theta(T-t)}x(T)$, que satisface la ODE hacia atrás $\dot{a}(t) = -\theta a(t)$.

<!--en:23fef549-->
::: {.slide title="Geometría del adjunto escalar: producto constante a(t)x(t)"}

<!--en:dcd3b746-->
[Geometría del adjunto]{.kicker}

<!--en:f47ab2d5-->
Una perturbación del parámetro $\delta\theta$ altera la velocidad en el instante $t$ en $\frac{\partial f}{\partial\theta}\delta\theta = x(t)\delta\theta$, y el adjunto $a(t)$ convierte esa alteración en su impacto final sobre $\mathcal{L}$:

<!--en:e18ecb4d-->
- **Crecimiento hacia adelante del estado:** $x(t) = e^{\theta t}x_0$ crece exponencialmente desde $t = 0$ hasta $T$.

<!--en:9ae4bb02-->
- **Decaimiento del adjunto hacia atrás:** $a(t) = e^{\theta(T-t)}x(T)$ crece hacia atrás de $T$ a $0$ (decrece al leerlo de izquierda a derecha).

<!--en:58c0ff51-->
- **Cancelación exacta en el producto:**
  $$\frac{\partial\mathcal{L}}{\partial\theta} = \int_0^T a(t)\,\frac{\partial f}{\partial\theta}(x(t), \theta)\,dt = \int_0^T x(T)^2\,dt = T\,x(T)^2$$

<!--en:c5422a85-->
::: {.slide title="Ecuaciones adjuntas continuas de Pontryagin"}

<!--en:d0c01ef8-->
[Teorema general]{.kicker}

<!--en:0ba99427-->
Para $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ y la pérdida final $\mathcal{L} = \ell(\mathbf{x}(T))$, el adjunto $\mathbf{a}(t) = \frac{\partial\mathcal{L}}{\partial\mathbf{x}(t)}$ y el gradiente respecto a los parámetros se resuelven hacia atrás en el tiempo desde $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$:

<!--en:64fb8d88-->
- **Un VJP por paso:** Ambos productos son productos vector-jacobiana estándar en modo inverso inicializados con $\mathbf{a}(t)$, sin formar nunca la matriz jacobiana de $d \times d$.

<!--en:120cf72e-->
::: {.slide title="Demostración variacional de las ecuaciones adjuntas continuas"}

<!--en:5d5ccc2a-->
[Deducción]{.kicker}

<!--en:ae603824-->
¿Por qué aparecen el signo menos y la matriz jacobiana transpuesta $-(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top$ en la ODE adjunta hacia atrás?

<!--en:ab6a3122-->
1. **Linealizar una perturbación de parámetros ($\delta\boldsymbol{\theta}$):** Al diferenciar $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)$ se obtiene cómo evoluciona la perturbación de la trayectoria $\delta\mathbf{x}(t)$ desde $\delta\mathbf{x}(0) = \mathbf{0}$:
   $$\delta\dot{\mathbf{x}}(t) = \frac{\partial\mathbf{f}}{\partial\mathbf{x}}\,\delta\mathbf{x}(t) + \frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,\delta\boldsymbol{\theta}$$

<!--en:001f8da6-->
2. **Diferenciar el emparejamiento $\mathbf{a}(t)^\top\delta\mathbf{x}(t)$:** Por la regla del producto, elegir $\dot{\mathbf{a}} = -(\frac{\partial\mathbf{f}}{\partial\mathbf{x}})^\top\mathbf{a}$ hace que los términos de acoplamiento del estado se cancelen de forma idéntica:
   $$\frac{d}{dt}\left(\mathbf{a}^\top\delta\mathbf{x}\right) = \dot{\mathbf{a}}^\top\delta\mathbf{x} + \mathbf{a}^\top\delta\dot{\mathbf{x}} = -\mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\delta\mathbf{x} + \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta} = \mathbf{a}^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\delta\boldsymbol{\theta}$$

<!--en:642205c9-->
3. **Integrar de $0$ a $T$:** Con $\delta\mathbf{x}(0) = \mathbf{0}$ y $\mathbf{a}(T)^\top\delta\mathbf{x}(T) = \delta\mathcal{L}$ se obtiene $\delta\mathcal{L} = \left(\int_0^T \mathbf{a}(t)^\top\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\,dt\right)\delta\boldsymbol{\theta}$.

<!--en:dd12bc7a-->
::: {.slide title="Discretizar y luego optimizar frente a optimizar y luego discretizar"}

<!--en:e06cfaa8-->
[Adjunto discreto frente a continuo]{.kicker}

<!--en:d4585228-->
- **Discretizar y luego optimizar (retropropagación):** Diferencia el programa de Euler de $N$ pasos de forma exacta mediante $\mathbf{a}_n = (\mathbf{I} + h\mathbf{J}(\mathbf{x}_n))^\top\mathbf{a}_{n+1}$ (con un checkpoint cada $\sqrt{N}$ pasos, manteniendo unos $2\sqrt{N}$ estados).

<!--en:3ab86c91-->
- **Optimizar y luego discretizar (adjunto continuo):** Integra $\dot{\mathbf{a}} = -\mathbf{J}^\top\mathbf{a}$ hacia atrás; si $\mathbf{x}(t)$ se reintegra hacia atrás sin checkpoints, un modo contractivo $\lambda = 50$ amplifica el redondeo en `fp64` en un factor de $e^{50T} \approx 5 \times 10^{21}$.

<!--en:42592fb6-->
::: {.slide title="Medición del adjunto discreto frente al continuo en 2D"}

<!--en:1b718c47-->
[Verificación numérica]{.kicker}

<!--en:07cedd21-->
En la espiral plana $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ con pérdida $\mathcal{L} = \frac{1}{2}\|\mathbf{x}(T)\|^2$ en $T = 2$, la integral del adjunto continuo es $\frac{\partial\mathcal{L}}{\partial\mathbf{A}} = \int_0^T \mathbf{a}(t)\mathbf{x}(t)^\top\,dt$:

<!--en:d7204d29-->
::: {.slide title="Contrapartida 3: la integración hacia atrás amplifica la deriva en e^(λT)"}

<!--en:0b618086-->
[Memoria frente a deriva numérica]{.kicker}

<!--en:29a0a0e2-->
Evaluar la matriz jacobiana $\mathbf{J}(\mathbf{x}(t))$ durante la pasada hacia atrás del adjunto requiere los estados hacia adelante $\mathbf{x}(t)$. ¿Qué falla si se descarta la cinta hacia adelante y se reintegra $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$ hacia atrás desde $\mathbf{x}(T)$ con memoria $O(1)$?

<!--en:cd8dfc72-->
- **Contracción hacia adelante = explosión hacia atrás:** Un modo estable hacia adelante $\dot{x} = -\lambda x$ ($\lambda > 0$) se convierte en un modo inestable hacia atrás $\dot{x} = +\lambda x$ al integrarlo de $T$ a $0$.

<!--en:91ce63f4-->
- **Amplificación catastrófica del redondeo en float64:** En un modo rígido $\lambda = 50$, el redondeo en `float64` de magnitud $\delta \approx 10^{-16}$ en el estado terminal almacenado $\mathbf{x}(T)$ crece hasta $e^{50T}\delta$:
  - En $T = 0.25$: la deriva es $e^{12.5} \cdot 10^{-16} \approx 2.7 \times 10^{-11}$.
  - En $T = 1.00$: la deriva es $e^{50} \cdot 10^{-16} \approx 5 \times 10^{5}$ (lo que destruye por completo la trayectoria y el gradiente).

<!--en:97aa55fa-->
**Buena práctica de sistemas:** Usar **discretizar y luego optimizar** (retropropagación a través del solucionador) con **guardado selectivo de activaciones** cada $\sqrt{N}$ pasos: se almacenan solo $2\sqrt{N} \approx 63$ estados para $N = 1000$ y se recalculan los segmentos *hacia adelante* en el tiempo, de modo que ningún modo se integra nunca contra su dirección estable.

<!--en:59a580f8-->
::: {.slide title="Ecuación de Liouville: cambio de variables instantáneo"}

<!--en:f63dcac2-->
[Flujos normalizantes continuos]{.kicker}

<!--en:f51b625b-->
En un paso corto $h$, la matriz jacobiana del flujo $\mathbf{I} + h\mathbf{J} + o(h)$ satisface $\det(\mathbf{I} + h\mathbf{J}) = 1 + h\operatorname{tr}(\mathbf{J}) + O(h^2)$. Tomar el límite $h \to 0$ produce la **regla de la traza de Liouville**:

<!--en:a28eef25-->
- **Sin determinantes $O(d^3)$:** Se integra la log-densidad a lo largo de la trayectoria usando solo la traza de primer orden.

<!--en:e530ae49-->
::: {.slide title="La divergencia como contracción de volumen y cambio de densidad"}

<!--en:9914b045-->
[Intuición geométrica]{.kicker}

<!--en:fffe81dd-->
Integrar $-\operatorname{tr}(\mathbf{J})$ de $0$ a $T$ sustituye la suma de log-determinantes de capa de costo $O(d^3)$ por una única integral de camino:

<!--en:277c5376-->
- **Caso particular lineal (fórmula de Jacobi):** Para $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$, $\det(e^{\mathbf{A}t}) = e^{t\operatorname{tr}\mathbf{A}}$. En la espiral contractiva ($\operatorname{tr}\mathbf{A} = -0.5 - 0.5 = -1$), el área del disco se reduce por un factor de $e^{-1.2} \approx 0.30$ en $t = 1.2$, mientras que la densidad a lo largo de cada trayectoria aumenta en un factor de $e^{+1.2} \approx 3.32$.

<!--en:c98c53ce-->
::: {.slide title="Verificación de la integral de la traza en un flujo no lineal"}

<!--en:1b718c47-2-->
[Verificación numérica]{.kicker}

<!--en:3915a277-->
En un campo vectorial no lineal de 8 unidades `tanh` $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1)$, la divergencia $\operatorname{tr}\mathbf{J}(\mathbf{x})$ varía de forma continua a lo largo de la trayectoria, y su integral temporal con RK4 coincide con el log-determinante por diferencias finitas $\log|\det D\Phi_1(\mathbf{x}_0)|$ en 8 dígitos:

<!--en:178fed37-->
::: {.slide title="Estimador de la traza de Hutchinson y FFJORD"}

<!--en:892c09d3-->
[Estimación estocástica de la traza]{.kicker}

<!--en:b3110c1f-->
Para toda sonda isótropa $\boldsymbol{\epsilon}$ con $\mathbb{E}[\boldsymbol{\epsilon}\boldsymbol{\epsilon}^\top] = \mathbf{I}$, el **estimador de Hutchinson** calcula $\operatorname{tr}(\mathbf{J})$ en **un** VJP en modo inverso:

<!--en:29a8ec71-->
- **Rademacher ($\epsilon_i \in \{\pm 1\}$) supera a la gaussiana:** Como $\epsilon_i^2 \equiv 1$ de forma determinista, las sondas de Rademacher tienen **varianza diagonal nula** ($2\sum_{i \neq j} S_{ij}^2$ frente a $2\sum_{i,j} S_{ij}^2$ en las gaussianas).

<!--en:e45d9dfc-->
::: {.slide title="Comparación de sondas de Rademacher frente a gaussianas en d = 50"}

<!--en:6326b828-->
[Varianza del estimador]{.kicker}

<!--en:65c12617-->
En $\mathbf{f}(\mathbf{x}) = \mathbf{W}_2\tanh(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) - \mathbf{x}$ en $d = 50$ dimensiones, la atracción $-\mathbf{x}$ aporta $-1$ a cada elemento diagonal $J_{ii}$ ($\operatorname{tr}\mathbf{J} \approx -50$). Como $\boldsymbol{\epsilon}^\top\boldsymbol{\epsilon} = d = 50$ de forma determinista para las sondas de Rademacher, estas evitan la penalización de varianza diagonal $2\sum_i J_{ii}^2 \approx 100$ de las sondas gaussianas:

<!--en:ff1dd51c-->
::: {.slide title="Contrapartida 4: sonda fija frente a sondas nuevas en una trayectoria"}

<!--en:49ab8b88-->
[Compromiso de diseño en FFJORD]{.kicker}

<!--en:126e6c22-->
Al integrar $\int_0^T \boldsymbol{\epsilon}^\top\mathbf{J}(\mathbf{x}(t))\boldsymbol{\epsilon}\,dt$ en $N$ pasos del solucionador, ¿conviene mantener fija una sola sonda $\boldsymbol{\epsilon}$ durante toda la trayectoria o extraer una $\boldsymbol{\epsilon}_n$ nueva en cada paso?

<!--en:94dfc910-->
- **Sondas nuevas ($\text{SD} \propto 1/\sqrt{N}$):** Los errores independientes de cada paso se promedian (la desviación estándar baja de $1.7$ con $N=10$ a $0.17$ con $N=1000$), pero inyectan ruido blanco en el lado derecho de la ODE y alteran los controladores de tamaño de paso adaptativo.

<!--en:70f3774d-->
- **Sonda fija (estándar en FFJORD):** Mantener $\boldsymbol{\epsilon}$ fijo conserva la ODE aumentada determinista y suave para RK45 y la retropropagación adjunta, mientras SGD con minilotes promedia la varianza $O(1)$ de la sonda entre ejemplos e iteraciones de entrenamiento.

<!--en:30c238e5-->
::: {.slide title="Bloques residuales invertibles frente a flujos continuos"}

<!--en:d2e8dcc7-->
[Serie de contracción discreta]{.kicker}

<!--en:c32ff1ee-->
¿Qué ocurre si se mantienen pasos residuales discretos $F(\mathbf{x}) = \mathbf{x} + \mathbf{g}(\mathbf{x})$ en lugar de tomar el límite continuo $h \to 0$?

<!--en:8a783be6-->
- **Invertibilidad por contracción de Banach ($c < 1$):** Si $\mathbf{g}$ tiene constante de Lipschitz $c = \|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ (normalización espectral), entonces $\mathbf{x} = \mathbf{y} - \mathbf{g}(\mathbf{x})$ es una aplicación contractiva, lo que hace de $F$ una biyección global cuya inversa se calcula por iteración de punto fijo a tasa geométrica $c^k$.

<!--en:f9e34fbb-->
- **Log-determinante en serie de potencias (i-ResNet):** Cuando $\|\mathbf{J}_{\mathbf{g}}\|_2 \le c < 1$, desarrollar $\log(1 + \lambda_i)$ en los valores propios de $\mathbf{J}_{\mathbf{g}}$ expresa el log-determinante discreto como una serie infinita de trazas:
  $$\log\det(\mathbf{I} + \mathbf{J}_{\mathbf{g}}) = \sum_{k=1}^\infty \frac{(-1)^{k+1}}{k}\operatorname{tr}\!\left(\mathbf{J}_{\mathbf{g}}^k\right)$$

<!--en:87249839-->
- **Por qué ganan los flujos continuos:** Una ResNet invertible discreta debe restringir $\|\mathbf{J}_{\mathbf{g}}\|_2 < 1$ y pagar $K$ VJP secuenciales por capa para truncar la serie de potencias, mientras que un flujo normalizante continuo solo necesita **el término lineal de traza $k = 1$** $h\operatorname{tr}(\mathbf{J})$, sin límite de Lipschitz.

<!--en:a0363035-->
::: {.slide title="Adjuntos con costo acumulado y regularización de energía cinética"}

<!--en:9ec76c86-->
[Extensión de la ODE adjunta]{.kicker}

<!--en:54cd0d73-->
En la práctica, los flujos normalizantes continuos suelen ampliar la pérdida final $\ell_T(\mathbf{x}(T))$ con una penalización integral acumulada $\mathcal{L} = \ell_T(\mathbf{x}(T)) + \int_0^T \ell(\mathbf{x}(t), \boldsymbol{\theta}, t)\,dt$ para favorecer trayectorias rectas y no rígidas:

<!--en:e453a38a-->
- **ODE adjunta con término fuente continuo:** Al extender la demostración variacional se añade $-\nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t)$ como fuente continua que inyecta sensibilidad durante la pasada hacia atrás:
  $$\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^{\!\top}\mathbf{a}(t) - \nabla_{\mathbf{x}}\ell(\mathbf{x}(t), \boldsymbol{\theta}, t), \qquad \mathbf{a}(T) = \nabla\ell_T(\mathbf{x}(T))$$

<!--en:c16d833e-->
- **Regularización de energía cinética y norma de Frobenius de la matriz jacobiana (RNODE):** Penalizar $\ell(\mathbf{x}, \boldsymbol{\theta}, t) = \|\mathbf{f}(\mathbf{x}, \boldsymbol{\theta}, t)\|^2 + \lambda\|\mathbf{J}(\mathbf{x}, t)\|_F^2$ evita trayectorias curvas y rígidas y reduce en órdenes de magnitud las evaluaciones del solucionador adaptativo.

<!--en:2bf2e644-->
::: {.slide title="Repaso de conceptos: capacidad expresiva, adjuntos y densidades"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:5301bcce-->
Comprobar la comprensión de las ecuaciones diferenciales ordinarias neuronales y los flujos normalizantes continuos:

<!--en:acdd2a93-->
1. **Obstrucción de flujos en 1D:** ¿Por qué un bloque residual de 1 capa $x \mapsto x - 3x = -2x$ puede invertir la orientación de la recta real, mientras que ninguna ecuación diferencial ordinaria neuronal lipschitziana $\dot{x} = f(x, t)$ en $\mathbb{R}$ puede llevar $(-1, 1) \mapsto (2, -2)$?

<!--en:179fb183-->
2. **Guardado de checkpoints frente a integración hacia atrás:** En un sistema con un modo de decaimiento rápido $\lambda = 50$ durante $T = 1$, ¿por qué el guardado selectivo de activaciones permanece estable mientras que reintegrar el estado hacia atrás pierde los 16 dígitos de precisión de `float64`?

<!--en:dbfb637a-->
3. **Elección del estimador de la traza:** Para una matriz jacobiana diagonal $\mathbf{J} = \mathrm{diag}(c_1, \ldots, c_d)$, ¿cuál es la varianza de una sola sonda de **Rademacher** de Hutchinson $\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:45690742-->
1. En 1D, las trayectorias continuas de $-1$ y $+1$ tendrían que cruzarse en algún instante intermedio $s \in (0, T)$ para invertir el orden, lo que contradice la unicidad de Picard-Lindelöf. Un paso discreto con $hL = 3 > 1$ atraviesa el origen de un solo salto.

<!--en:f71290ac-->
2. El guardado selectivo de activaciones almacena estados durante la pasada hacia adelante y solo vuelve a calcular segmentos cortos **hacia adelante** en el tiempo ($e^{-50\Delta t}$ contrae los errores), sin integrar nunca hacia atrás, donde $e^{+50T} \approx 5 \times 10^{21}$ dispara los errores de redondeo.

<!--en:18858dd5-->
3. **Cero.** Para una matriz diagonal, $S_{ij} = 0$ para todo $i \ne j$, y $\sum_i \epsilon_i^2 c_i = \sum_i (\pm 1)^2 c_i = \sum_i c_i = \operatorname{tr}(\mathbf{J})$ es exacto con una sola sonda de Rademacher.

<!--en:e58b2a6d-->
::: {.slide title="Resumen: ecuaciones diferenciales ordinarias neuronales, adjuntos y flujos continuos"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:043dda0e-->
| Componente | Ecuación continua | Costo computacional y compromiso práctico |

<!--en:21023a7a-->
| **Aplicación directa de una ecuación diferencial ordinaria neuronal** | $\mathbf{x}(T) = \mathbf{x}_0 + \int_0^T \mathbf{f}_{\boldsymbol{\theta}}(\mathbf{x}(t), t)\,dt$ | Aplicación biyectiva $\Phi_T$; requiere un solucionador preciso (RK4) o regresión directa para aprender un flujo verdadero |

<!--en:d446f1bf-->
| **ODE adjunta continua** | $\dot{\mathbf{a}}(t) = -\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right)^\top\mathbf{a}(t)$, $\mathbf{a}(T) = \nabla\ell(\mathbf{x}(T))$ | Propaga la sensibilidad hacia atrás mediante 1 VJP/paso; usar guardado de checkpoints hacia adelante para evitar la deriva de $e^{\lambda T}$ |

<!--en:d0958aa9-->
| **Gradiente respecto a los parámetros** | $\frac{\partial\mathcal{L}}{\partial\boldsymbol{\theta}} = \int_0^T \left(\frac{\partial\mathbf{f}}{\partial\boldsymbol{\theta}}\right)^\top\mathbf{a}(t)\,dt$ | La retropropagación a través de Euler es exacta para el programa discreto y está a $O(h)$ del gradiente del flujo |

<!--en:8d2cec5d-->
| **Log-densidad instantánea** | $\frac{d}{dt}\log p_t(\mathbf{x}(t)) = -\operatorname{tr}\!\left(\frac{\partial\mathbf{f}}{\partial\mathbf{x}}\right) = -\nabla\cdot\mathbf{f}$ | Sustituye los determinantes jacobianos discretos de $O(d^3)$ por una integral 1D de la traza a lo largo de la trayectoria |

<!--en:f671b1a5-->
| **Traza de Hutchinson (FFJORD)** | $\operatorname{tr}(\mathbf{J}) = \mathbb{E}\!\left[\boldsymbol{\epsilon}^\top\mathbf{J}\boldsymbol{\epsilon}\right]$ ($\epsilon_i \in \{\pm 1\}$) | Traza insesgada en 1 VJP por paso; las sondas de Rademacher eliminan la varianza diagonal |
