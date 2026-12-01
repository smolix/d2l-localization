<!--en:ac979613-->
# Ecuaciones diferenciales ordinarias

<!--en:bd4e339e-->
Un paso de gradiente, un bloque residual y un paso de un muestreador de difusión tienen algo en común, como afirmaba la introducción del capítulo: cada uno es un desplazamiento corto a lo largo de una flecha que indica cuán rápido cambia un estado. En la siguiente sección examinaremos cuán buenos son tales pasos; en esta nos preguntamos *de qué* son pasos. Supongamos que se prescribe una velocidad en cada punto, como el viento en un mapa meteorológico, y que soltamos un globo en ese campo. ¿Queda determinada su trayectoria? ¿Podrían separarse dos globos soltados en el mismo lugar? ¿Podemos saber dónde estaba el globo hace una hora? ¿Y dónde termina?

<!--en:0ee53314-->
Las leyes de Newton de 1687 son reglas de este tipo: indican cómo cambia el estado de un cuerpo, no dónde estará. Que una regla así tenga exactamente una solución no es automático. El teorema que lo garantiza, demostrado por Picard y Lindelöf en la década de 1890, exige que la velocidad no cambie demasiado bruscamente de un punto a otro, y veremos una regla de aspecto inofensivo que no supera esta prueba.

<!--en:ae83bcd0-->
Los modelos necesitan este teorema. Cuando una red proporciona la velocidad y la salida del modelo es el lugar al que el movimiento lleva la entrada, la unicidad convierte la salida en una función de la entrada, y recorrer el movimiento hacia atrás invierte esa función, justo lo que necesita un flujo generativo. Para una regla lineal podemos hacer aún más y escribir la solución de forma explícita. Los valores propios de su matriz indican si el movimiento decae, crece o gira; a partir de ellos se leen la memoria de un modelo de espacio de estados (:numref:`sec_ssm`) y la convergencia de una ejecución de entrenamiento.

<!--en:e1e96b0c-->
Comenzamos con dos movimientos que se pueden resolver a mano, demostramos el teorema y luego resolvemos por completo las ecuaciones lineales. Todo lo que sigue se apoya en dos resultados: una regla de velocidad que cambia suavemente tiene una única trayectoria por cada punto, y las partes reales de los valores propios de una regla lineal deciden si su movimiento decae. Las dos últimas subsecciones, dedicadas a un sistema que crece antes de decaer y al péndulo, pueden omitirse en una primera lectura.

<!--en:599e8650-->
## Campos vectoriales y flujos

<!--en:2f9a9cca-->
### Decaimiento, rotación y la espiral

<!--en:8b01ff8c-->
El movimiento más sencillo es el *decaimiento*. La regla «moverse hacia cero a una rapidez proporcional a la distancia» corresponde a la ecuación $\dot x=-x$, donde el punto indica la derivada respecto al tiempo. Su solución a partir de $x(0)=x_0$ es

<!--en:a9000deb-->
como se comprueba al derivar: $\dot x=-e^{-t}x_0=-x$. Cada unidad de tiempo multiplica la distancia al origen por $e^{-1}\approx0.37$.

<!--en:667375d6-->
A continuación viene la *rotación*. En el plano, hagamos que la velocidad sea la posición girada un ángulo recto,

<!--en:f7768700-->
es decir, $\dot x_1=-x_2$ y $\dot x_2=x_1$. La velocidad es perpendicular a la posición, porque $\mathbf x^\top\mathbf K\mathbf x=-x_1x_2+x_2x_1=0$, de modo que la longitud de $\mathbf x$ nunca cambia:

<!--en:9ea145aa-->
Un punto se mueve sobre una circunferencia y, dado que su rapidez $\|\mathbf K\mathbf x\|$ es igual a su radio $\|\mathbf x\|$, gira a un radián por unidad de tiempo: una vuelta completa tarda $2\pi$.

<!--en:966ce3da-->
Si sumamos la mitad del decaimiento a la rotación obtenemos la ecuación que servirá como ejemplo a lo largo de esta sección y las dos siguientes,

<!--en:2ec604b3-->
La parte de rotación no cambia la longitud y la parte de decaimiento la reduce: $\tfrac{d}{dt}\|\mathbf x\|^2=2\mathbf x^\top\mathbf A\mathbf x =-\|\mathbf x\|^2$. Volvemos a tener la ecuación de decaimiento, ahora para la longitud al cuadrado, de modo que $\|\mathbf x(t)\|^2=e^{-t}\|\mathbf x_0\|^2$ y $\|\mathbf x(t)\|=e^{-t/2}\|\mathbf x_0\|$. Un punto pierde longitud a tasa $\tfrac12$ mientras gira a velocidad angular unitaria: describe una espiral hacia el origen (:numref:`fig_mdl-dyn-ode-field`). Los valores propios de $\mathbf A$ son $-0.5\pm\mathrm i$. Su parte real, $-\tfrac12$, determina el decaimiento y su parte imaginaria, $\pm1$, la velocidad angular. Esto no es casualidad: la :numref:`sec_mdl-linear-odes-stability` muestra que toda ecuación lineal de este tipo es una suma de decaimientos, crecimientos y rotaciones, uno por cada valor propio.

<!--en:f91522e7-->
![Una ODE como campo de velocidades. Las tenues flechas de la cuadrícula representan el campo $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$ con $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$ y valores propios $-0.5\pm\mathrm{i}$. Las dos curvas de color son trayectorias: cada una sigue la flecha local en todo instante y describe una espiral hacia el origen, el único punto donde el campo se anula (un punto fijo).](../img/mdl-dyn-ode-field.svg)

<!--en:8473b749-->
### El problema de valor inicial

<!--en:d8a01198-->
La mayoría de las reglas de movimiento no son lineales, por lo que necesitamos una formulación que las abarque todas. El problema general especifica una regla de velocidad y un punto de partida:

<!--en:2370ac69-->
Aquí $\mathbf x(t)\in\mathbb R^d$ es el estado. La función $\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ es un **campo vectorial**: asocia una flecha a cada punto en cada instante. Una **trayectoria** es un camino diferenciable cuya tangente en cada instante coincide con la flecha en su posición actual.

<!--en:bc7cc0b4-->
El vector $\mathbf x_0$ es el **valor inicial**, y la :eqref:`eq_mdl-ode-ivp` recibe el nombre de **problema de valor inicial**. Cuando $\mathbf f$ no depende de $t$, el sistema es **autónomo**: las flechas permanecen fijas y solo cambia el estado. El decaimiento, la rotación y la espiral corresponden a los campos autónomos $\mathbf f(\mathbf x)=-\mathbf x$, $\mathbf K\mathbf x$ y $\mathbf A\mathbf x$. Un mapa meteorológico no es autónomo, ya que el viento cambia mientras el globo vuela.

<!--en:b719a2ba-->
Al integrar ambos lados de $0$ a $t$ (:numref:`sec_mdl-integral_calculus`) obtenemos la **forma integral** equivalente

<!--en:63fe6b33-->
La solución es el punto inicial más la velocidad acumulada. El camino desconocido aparece en ambos lados, por lo que sigue siendo una ecuación y no una fórmula, pero la demostración de existencia que sigue trabaja precisamente con ella.

<!--en:35f1e2e1-->
### Existencia y unicidad

<!--en:a76ea117-->
¿Tiene todo problema de valor inicial una solución, y solo una? No siempre. Consideremos $\dot x=\sqrt{|x|}$ a partir de $x_0=0$. El camino constante $x\equiv0$ es solución. También lo es, para cada tiempo de espera $c\ge0$,

<!--en:278b3773-->
ya que $\dot x_c=(t-c)/2=\sqrt{x_c}$ para $t>c$. Una partícula en reposo puede partir en cualquier instante. Las soluciones se abren en abanico desde el eje, una por cada instante de partida (panel (a) de la :numref:`fig_mdl-dyn-uniqueness-fan`), y llamaremos a esta figura el *abanico*. Un modelo definido por este campo no asignaría una única salida a su entrada. La causa es la pendiente de $\sqrt{|x|}$, que no está acotada en $0$: un desplazamiento pequeño $x$ produce una velocidad $\sqrt{|x|}$ mucho mayor.

<!--en:f5768a72-->
![Dos campos que el teorema siguiente no cubre. (a) Soluciones de $\dot{x} = \sqrt{|x|}$ que pasan por $x(0) = 0$: la solución constante $x \equiv 0$ y una solución parabólica $x_c(t) = (t-c)^2/4$ para cada instante de partida $c$. La pendiente de $\sqrt{|x|}$ no está acotada en el origen, de modo que ninguna constante acota cuán rápido cambia la velocidad allí (falla la condición de Lipschitz del teorema) y la solución no es única. (b) Soluciones de $\dot x = x^2$ desde $x_0 = 2$, $1$ y $1/2$ (puntos). Aquí la pendiente del campo está acotada cerca de cada punto, pero no por una única constante para todo $x$, y cada solución, $x_0/(1 - x_0 t)$, existe solo hasta el instante $t = 1/x_0$ (línea discontinua), donde alcanza el infinito.](../img/mdl-dyn-uniqueness-fan.svg)

<!--en:9d595415-->
Para un campo con buen comportamiento, se puede construir una solución iterando la forma integral (:eqref:`eq_mdl-ode-integral-form`): proponemos un camino, leemos las velocidades que el campo prescribe a lo largo de él, las acumulamos desde el inicio para obtener un nuevo camino y repetimos el proceso. Esto es la **iteración de Picard**. Para $\dot x=x$ con $x_0=1$, partimos del camino constante $\varphi_0\equiv1$ y definimos $\varphi_{k+1}(t)=1+\int_0^t\varphi_k(s)\,ds$:

<!--en:7e12dc24-->
Los iterados convergen a la solución $e^t$. Aquí cada iteración añade un término de la serie de Taylor de $e^t$; para otros campos los iterados tienen otro aspecto, pero siguen convergiendo siempre que el campo no cambie demasiado bruscamente de un punto a otro. El teorema precisa qué significa «demasiado bruscamente».

<!--en:cb1256c8-->
**Teorema (Picard-Lindelöf).** *Sea $\mathbf{f}(\mathbf{x}, t)$ continua en $t$ y globalmente Lipschitz en $\mathbf{x}$: existe una constante $L$ tal que*

<!--en:62a8e952-->
*Entonces el problema de valor inicial (:eqref:`eq_mdl-ode-ivp`) tiene exactamente una solución en $[0, T]$, para todo $\mathbf{x}_0$ y todo $T>0$* :cite:`Coddington.Levinson.1955`.

<!--en:46993648-->
Este es el teorema que permite definir un modelo mediante un campo. La constante $L$ acota cuán rápido pueden cambiar las flechas de un punto a otro. El decaimiento tiene $L=1$, y un campo lineal $\mathbf A\mathbf x$ tiene $L=\|\mathbf A\|$, donde la norma de una matriz es, aquí y en el resto de la sección, su norma espectral: el mayor factor por el que la matriz estira un vector (:numref:`subsec_mdl-normal-matrices`). El abanico muestra lo que ocurre cuando no existe tal $L$ cerca de $0$. La demostración prueba que los iterados de Picard convergen, y que lo hacen a la única solución.

<!--en:28dd6e72-->
**Demostración.** Un camino continuo $\boldsymbol\varphi$ en $[0,\delta]$ resuelve el problema si y solo si es un punto fijo del **operador de Picard**

<!--en:f0293896-->
En palabras, $P$ es una ronda de iteración de Picard: lee las velocidades a lo largo de un camino propuesto y las acumula desde el inicio. (Toda solución satisface la forma integral; recíprocamente, un punto fijo continuo es diferenciable por el teorema fundamental del cálculo, con la derivada adecuada y el valor inicial correcto.)

<!--en:4055bcbd-->
El paso que no es rutinario consiste en llevar la cota de Lipschitz al interior de la integral. Para dos caminos en $[0,\delta]$, escribimos $d(\boldsymbol\varphi,\boldsymbol\psi)=\max_{t\le\delta}\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\|$. Entonces, para $t\le\delta$,

<!--en:d089a3c2-->
Con $\delta=1/(2L)$, cada aplicación de $P$ reduce a la mitad la distancia entre dos caminos candidatos.

<!--en:9df1fa46-->
Partimos del camino constante $\boldsymbol\varphi_0\equiv\mathbf x_0$ y definimos $\boldsymbol\varphi_{k+1}=P\boldsymbol\varphi_k$. Los iterados consecutivos difieren entonces a lo sumo en $2^{-k}d(\boldsymbol\varphi_1,\boldsymbol\varphi_0)$, y estas diferencias se suman como una serie geométrica. Así, los iterados convergen en la distancia $d$, es decir, uniformemente en $[0,\delta]$, a un camino $\boldsymbol\varphi$. Damos por sentado un hecho del análisis: el límite uniforme de caminos continuos es continuo. Como $d(P\boldsymbol\varphi_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi_k,\boldsymbol\varphi)\to0$, los caminos $P\boldsymbol\varphi_k=\boldsymbol\varphi_{k+1}$ convergen tanto a $P\boldsymbol\varphi$ como a $\boldsymbol\varphi$. Por tanto, $\boldsymbol\varphi=P\boldsymbol\varphi$: el límite es una solución. Dos soluciones $\boldsymbol\varphi,\boldsymbol\psi$ cumplirían $d(\boldsymbol\varphi,\boldsymbol\psi)=d(P\boldsymbol\varphi,P\boldsymbol\psi)\le\tfrac12d(\boldsymbol\varphi,\boldsymbol\psi)$, por lo que coinciden.

<!--en:fc07dcde-->
Por último, reiniciamos en $t=\delta$ a partir de $\boldsymbol\varphi(\delta)$. La longitud de paso $1/(2L)$ no depende de dónde se encuentre la solución, porque $L$ es la misma en todas partes, de modo que $\lceil 2LT\rceil$ tramos de esta longitud cubren $[0,T]$, con una única solución en cada uno. $\blacksquare$

<!--en:75ec1886-->
El teorema exige una cota de Lipschitz y que esta valga globalmente, y cada requisito descarta un fallo distinto. El abanico muestra qué ocurre sin cota de Lipschitz. Sin la cota global, la solución puede explotar. El campo $\dot x=x^2$ es suave y podemos resolverlo. Como $\tfrac{d}{dt}(-1/x)=\dot x/x^2=1$, la cantidad $-1/x$ crece a tasa unitaria: $-1/x(t)=t-1/x_0$, y por tanto

<!--en:d2b4e5c3-->
que, desde un inicio $x_0>0$, alcanza el infinito en el tiempo finito $t=1/x_0$ (panel (b) de la :numref:`fig_mdl-dyn-uniqueness-fan`). El último paso de la demostración explica por qué el teorema no lo cubre. En el intervalo $|x|\le\rho$, el campo es Lipschitz con $L=2\rho$, pues $|x^2-y^2|=|x+y|\,|x-y|$. En consecuencia, la longitud de reinicio $1/(2L)=1/(4\rho)$ se encoge a medida que la solución crece, y los reinicios pueden sumar un tiempo finito. Un campo que es Lipschitz solo en conjuntos acotados garantiza una solución únicamente durante un tiempo limitado.

<!--en:0c163fe6-->
### La aplicación de flujo

<!--en:7936817d-->
Un modelo generativo desplaza toda una nube de puntos iniciales a la vez, así que ahora fijamos el campo y variamos el punto de partida. Tomemos primero el caso sencillo, un campo que no cambia con el tiempo; el viento regresará al final de la subsección. Para un campo autónomo y globalmente Lipschitz, escribimos

<!--en:ab63f527-->
para el estado en el instante $t$ de la única trayectoria que parte de $\mathbf x_0$. Esta **aplicación de flujo** $\Phi_t:\mathbb R^d\to\mathbb R^d$ desplaza todo el espacio hacia adelante un tiempo $t$ siguiendo las flechas.

<!--en:1d1c4ba7-->
Para el decaimiento, la aplicación de flujo es $\Phi_t(x)=e^{-t}x$. Fluir durante $s$ y luego durante $t$ produce $\Phi_t(\Phi_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi_{t+s}(x)$, y $\Phi_{-t}(x)=e^{t}x$ deshace $\Phi_t$. La misma ley vale para todo campo autónomo:

<!--en:c7637be7-->
La razón es que las flechas no cambian con el tiempo: el camino $\tau\mapsto\mathbf x(s+\tau)$ parte de $\Phi_s(\mathbf x_0)$ y sigue las mismas flechas, así que por unicidad es la trayectoria desde ese punto. El ejemplo del decaimiento sugiere que la ley también vale para tiempos negativos. Así es, porque recorrer un campo hacia atrás equivale a aplicar el mismo teorema a un segundo campo.

<!--en:f53277a2-->
**Corolario (la aplicación de flujo es una biyección).** *Sea $\mathbf f(\mathbf x)$ un campo autónomo y globalmente Lipschitz. Entonces $\Phi_t$ existe para todo $t\in\mathbb R$, y cada $\Phi_t$ es una biyección de $\mathbb R^d$ con inversa $\Phi_{-t}$. Si, en cambio, $\mathbf f(\mathbf x,t)$ depende del tiempo y satisface las hipótesis del teorema, entonces para todo $T>0$ la aplicación que lleva el estado en el instante $0$ al estado en el instante $T$ es una biyección de $\mathbb R^d$.*

<!--en:e3cd9d92-->
**Demostración.** El campo $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ es Lipschitz con la misma $L$. Un camino $\mathbf x(t)$ resuelve $\dot{\mathbf x}=\mathbf f$ en $[-T,0]$ si y solo si $\mathbf y(s)=\mathbf x(-s)$ resuelve $\dot{\mathbf y}=\mathbf g$ en $[0,T]$, puesto que $\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$. Al aplicar el teorema a $\mathbf g$ obtenemos una solución única hacia atrás en el tiempo para cada punto inicial, de modo que $\Phi_t$ está definida para todo $t$ real. La ley de composición (:eqref:`eq_mdl-ode-flow-group`), cuyo argumento no empleó el signo de $s$ ni el de $t$, da entonces $\Phi_{-t}\circ\Phi_t=\Phi_t\circ\Phi_{-t}=\Phi_0=\mathrm{id}$.

<!--en:94db6126-->
La inversión temporal no necesitaba que las flechas permanecieran quietas. Para un campo dependiente del tiempo, reproducimos la película hacia atrás desde el instante $T$: un camino $\mathbf x(t)$ resuelve $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ en $[0,T]$ si y solo si $\mathbf y(s)=\mathbf x(T-s)$ resuelve $\dot{\mathbf y}=\mathbf g(\mathbf y,s)$ con $\mathbf g(\mathbf y,s)=-\mathbf f(\mathbf y,T-s)$. Este campo $\mathbf g$ vuelve a ser continuo en el tiempo y Lipschitz con la misma $L$, así que, por el teorema, de cada punto $\mathbf z$ sale exactamente un camino invertido. Leído hacia adelante, es la única trayectoria que termina en $\mathbf z$ en el instante $T$: cada estado final proviene de exactamente un estado inicial. $\blacksquare$

<!--en:c26b9f7b-->
Un campo que cambia con el tiempo pierde la ley (:eqref:`eq_mdl-ode-flow-group`) únicamente en esa forma. Una hora de viento desde el mediodía y una hora desde la medianoche son aplicaciones distintas, de modo que la aplicación depende tanto del instante inicial como de la duración. Escribimos $\Phi_{s\to t}(\mathbf x)$ para el estado en el instante $t$ de la trayectoria que pasa por $\mathbf x$ en el instante $s$. Viajar de $s$ a $r$ y luego de $r$ a $t$ equivale a viajar de $s$ a $t$, por el mismo argumento de unicidad de antes:

<!--en:1e330f49-->
Los tres instantes pueden aparecer en cualquier orden, por lo que $\Phi_{t\to s}$ invierte $\Phi_{s\to t}$. Para un campo autónomo se cumple $\Phi_{s\to t}=\Phi_{t-s}$, y la :eqref:`eq_mdl-ode-two-time-flow` se reduce a la ley anterior. Conservamos el símbolo $\Phi_t$ para un campo dependiente del tiempo como abreviatura de $\Phi_{0\to t}$. La ley de dos tiempos no es una mera formalidad: los muestreadores de pocos pasos de la :numref:`sec_diffusion-few-step` entrenan una red para imitar la propia $\Phi_{s\to t}$, y algunos toman esta ley como señal de entrenamiento: dos saltos cortos de la red deben coincidir con su salto largo.

<!--en:d7a7c3a9-->
Una consecuencia es que dos trayectorias distintas nunca se encuentran en el mismo punto al mismo tiempo: al retroceder desde tal encuentro, el teorema solo permite un camino. Para un viento Lipschitz, esto responde a las tres primeras preguntas del inicio. La trayectoria del globo queda determinada, dos globos soltados juntos permanecen juntos y reproducir el mapa meteorológico hacia atrás muestra dónde estaban hace una hora.

<!--en:bcd2fcda-->
Un flujo generativo necesita una aplicación invertible del ruido a los datos cuya inversa pueda calcularse, y los campos de muchas redes neuronales cumplen este requisito. Un campo construido a partir de transformaciones lineales y activaciones Lipschitz, como $\mathbf f(\mathbf x)=\mathbf W_2\tanh(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2$, es globalmente Lipschitz, con una constante $L$ acotada por el producto de las normas de los pesos y las constantes de las activaciones ($\|\mathbf W_2\|\,\|\mathbf W_1\|$ en este caso). El modelo de la :numref:`sec_mdl-neural-odes-cnf`, cuyo campo también puede depender del tiempo, está por tanto bien planteado y, por el corolario, su aplicación de la entrada a la salida es una biyección.

<!--en:446f45d2-->
## ODE lineales y estabilidad

<!--en:2595a71a-->
La última pregunta de la introducción (dónde termina el movimiento) tiene una
respuesta completa para una familia de sistemas. Los campos lineales admiten una
solución en forma cerrada y describen la mayoría de los demás campos cerca de
un punto donde el campo se anula.

<!--en:7281cc67-->
### La exponencial de matriz

<!--en:345cfc3f-->
La ecuación escalar $\dot x=ax$ tiene como solución $x(t)=e^{at}x_0$. Para un
sistema lineal

<!--en:ae3221f4-->
buscamos la misma forma con una matriz en el exponente. Para cualquier matriz
cuadrada $\mathbf C$, definimos la **exponencial de matriz** mediante la serie
de potencias que define $e^z$:

<!--en:1b352714-->
La serie converge para toda matriz. Estirar mediante una matriz y luego mediante
otra estira a lo sumo por el producto de ambos factores,
$\|\mathbf C\mathbf D\|\le\|\mathbf C\|\,\|\mathbf D\|$, de modo que
$\|\mathbf C^k\| \le \|\mathbf C\|^k$. Así, término a término, la serie queda
dominada por la serie escalar de $e^{\|\mathbf C\|}$, que converge.

<!--en:43a6e932-->
**Proposición (la exponencial de matriz resuelve las ODE lineales).**
*$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ es la única solución de
$\dot{\mathbf{x}} = \mathbf A\mathbf{x}$, $\mathbf{x}(0) = \mathbf{x}_0$.*

<!--en:ee7a9e8c-->
**Demostración.** Derivamos la serie de la :eqref:`eq_mdl-ode-matrix-exp-series`
con $\mathbf C = \mathbf At$ término a término (lo cual es válido: en cualquier
intervalo acotado de $t$, la serie derivada sigue convergiendo uniformemente por
la misma dominación):

<!--en:9e9b1908-->
Por tanto, $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ satisface la ODE y, en
$t = 0$, la serie se reduce a $\mathbf I$, de modo que
$\mathbf{x}(0) = \mathbf{x}_0$. La unicidad se sigue del teorema de
Picard-Lindelöf: el campo $\mathbf{x} \mapsto \mathbf A\mathbf{x}$ es
Lipschitz con constante $L = \|\mathbf A\|$. $\blacksquare$

<!--en:bc952285-->
Una serie infinita de potencias de matrices todavía no es una fórmula fácil de
interpretar. La descomposición en valores propios la convierte en $d$
exponenciales escalares. Recordemos de la :numref:`sec_mdl-eigendecompositions`
que, si $\mathbf A$ tiene $d$ vectores propios independientes $\mathbf v_j$ con
$\mathbf A\mathbf v_j=\lambda_j\mathbf v_j$, entonces con
$\mathbf V=(\mathbf v_1,\ldots,\mathbf v_d)$ y
$\boldsymbol\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$ se cumple que
$\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$.

<!--en:e4f797a5-->
Entonces las potencias se simplifican en cascada,
$(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$, porque
cada par adyacente $\mathbf V^{-1} \mathbf V$ se cancela, y al sumar la serie de
la :eqref:`eq_mdl-ode-matrix-exp-series` obtenemos

<!--en:77e474f4-->
La sección de valores propios citó esta fórmula y nos dejó su desarrollo. Lo que
expresa es que el sistema se desacopla. Al desarrollar el estado inicial en la base
de vectores propios, $\mathbf{x}_0 = \sum_j c_j \mathbf{v}_j$, resulta

<!--en:bd858bd3-->
A lo largo de cada dirección propia el sistema equivale a la ecuación escalar
$\dot{x} = \lambda_j x$, que evoluciona de forma independiente de las demás.
Cada término $c_je^{\lambda_jt}\mathbf v_j$ recibe el nombre de **modo** del
sistema.

<!--en:dbce9cfe-->
Para la espiral podemos hacerlo mejor que con la fórmula general. Su matriz es
una suma, $\mathbf A=-\tfrac12\mathbf I+\mathbf K$, y conviene separar la
exponencial tal como $e^{p+q}=e^pe^q$ se separa para números. En el caso de
matrices, la regla $e^{\mathbf P+\mathbf Q}=e^{\mathbf P}e^{\mathbf Q}$ vale
cuando $\mathbf P\mathbf Q=\mathbf Q\mathbf P$, ya que entonces
$(\mathbf P+\mathbf Q)^k$ se desarrolla mediante el teorema del binomio igual
que para números. La matriz identidad conmuta con cualquier matriz, así que
$e^{\mathbf At}=e^{-t/2}e^{\mathbf Kt}$. Como $\mathbf K^2=-\mathbf I$, las
potencias de $\mathbf K$ recorren cíclicamente
$\mathbf I,\mathbf K,-\mathbf I,-\mathbf K$, y la serie de $e^{\mathbf Kt}$ se
divide en términos pares e impares, que son las series de $\cos t$ y $\sin t$:

<!--en:df743f23-->
El flujo se contrae en un factor $e^{-t/2}$ y gira un ángulo de $t$ radianes,
tal como dedujimos directamente del campo. Partiendo de $\mathbf x_0=(2,0)$, en
$t=2$ el estado es $e^{-1}(2\cos2,\,2\sin2)=(-0.306,\,0.669)$, con longitud
$2e^{-1}=0.736$. Para esta matriz $\mathbf A$, los vectores propios y los
valores propios $-0.5\pm\mathrm i$ son complejos, pero el producto
$\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ es real.

<!--en:bea92a39-->
Una advertencia: cuando las dos matrices no conmutan, la separación falla. Para
$\mathbf P=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ y
$\mathbf Q=\mathbf P^\top$, cuyos cuadrados son ambos nulos, se tiene
$e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q)
=\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$, mientras que
$e^{\mathbf P+\mathbf Q}$ tiene $\cosh1\approx1.54$ en ambos elementos de la
diagonal.

<!--en:0efa22f7-->
Existe un tercer camino hacia $e^{\mathbf At}$ que no necesita ni series ni
vectores propios: el límite de interés compuesto $(\mathbf I+t\mathbf A/n)^n$
cuando $n\to\infty$. Cada factor desplaza el estado a lo largo del campo durante
el breve intervalo $t/n$. ¿Con qué rapidez se alcanza el límite? En la base de
vectores propios, el producto es
$\mathbf V\,\mathrm{diag}\bigl((1+\lambda_jt/n)^n\bigr)\mathbf V^{-1}$, así que
basta analizar un único valor propio. Como $\log(1+z)=z-z^2/2+\cdots$,

<!--en:cfd8262b-->
de modo que cada término $(1+\lambda_jt/n)^n$ tiende a $e^{\lambda_jt}$ y se
desvía en una fracción $|\lambda_jt|^2/(2n)$ de su magnitud. Para la espiral en
$t=2$, esta fracción es $2.5/n$ para ambos valores propios y
$|e^{\lambda t}|=e^{-1}$, lo que predice un error cercano a $0.9/n$. La celda
siguiente calcula $e^{\mathbf At}$ a partir de la descomposición en valores
propios y compara ese resultado con la capitalización compuesta para tres valores de $n$.

<!--en:8fe34dd5-->
El estado $(-0.3062,\,0.6690)$ y su longitud $0.735759$ coinciden con los
valores calculados a mano. La capitalización compuesta converge a la velocidad
predicha y no más deprisa: el mayor elemento de su error, multiplicado por $n$,
permanece en $0.90$ desde $n=2^{10}$ hasta $n=2^{24}$. Se trata de interés
compuesto con una tasa de interés matricial: define bien la exponencial, pero la
calcula mal. Tras casi diecisiete millones de periodos de capitalización, el
error sigue siendo de $5\times10^{-8}$.

<!--en:306500e0-->
### Estabilidad a partir de los valores propios

<!--en:0aca417e-->
La forma desacoplada muestra de un vistazo si un sistema lineal se estabiliza.
Escribamos cada valor propio como $\lambda_j = a_j + \mathrm i\, b_j$. Su modo
tiene magnitud $|e^{\lambda_j t}| = e^{a_j t}$, puesto que
$e^{\mathrm i b_jt}=\cos b_jt+\mathrm i\sin b_jt$ tiene módulo uno. La parte
real determina el crecimiento o el decaimiento, y la parte imaginaria determina
la rotación. Para una matriz $\mathbf A$ diagonalizable, esto da lugar a la
siguiente clasificación.

<!--en:d3a7b15d-->
* Si $\operatorname{Re}\lambda_j < 0$ para todo $j$, todos los modos decaen y
  $\mathbf{x}(t) \to \mathbf{0}$ desde cualquier punto inicial: el origen es
  **asintóticamente estable**. El modo más lento fija la tasa de decaimiento
  $-\max_j \operatorname{Re}\lambda_j$.

<!--en:99178dfa-->
* Si $\operatorname{Re}\lambda_j > 0$ para algún $j$, ese modo crece
  exponencialmente y todo punto inicial con una componente en la dirección de
  $\mathbf v_j$ se aleja: el origen es **inestable**.

<!--en:97cb202f-->
* En el caso intermedio, un modo con $\operatorname{Re}\lambda_j=0$ ni crece ni
  decae: permanece inmóvil o gira indefinidamente, como ocurría con la rotación.

<!--en:a85812f1-->
Un par complejo $a\pm\mathrm ib$ corresponde a la espiral con tasas generales:
una rotación con velocidad angular $b$ que decae o crece según el signo de $a$.
Para verlo, escribamos el vector propio de $\lambda=a+\mathrm ib$ como
$\mathbf v=\mathbf p+\mathrm i\mathbf q$, con vectores reales
$\mathbf p,\mathbf q$ (independientes, ya que $b\ne0$). Las partes real e
imaginaria de $\mathbf A\mathbf v=(a+\mathrm ib)\mathbf v$ son

<!--en:577c02aa-->
Así pues, $\mathbf A$ lleva el plano generado por $\mathbf p$ y $\mathbf q$ a
sí mismo y, en la base $(\mathbf q,\mathbf p)$, corresponde a la matriz
$a\mathbf I+b\mathbf K$. El cálculo de la espiral produce entonces

<!--en:bf71c9cc-->
un escalado por $e^{at}$ compuesto con una rotación de ángulo $bt$. El mismo
bloque, iterado en tiempo discreto en lugar de integrado en flujo continuo,
aparece en la :numref:`subsec_mdl-complex-rotation`.

<!--en:89cabb74-->
En dos dimensiones esto deja seis configuraciones, y la
:numref:`fig_mdl-dyn-phase-portraits` muestra un campo de cada tipo. Con valores
propios reales, el origen es un **nodo estable** (ambos negativos), un
**nodo inestable** (ambos positivos) o un **punto de silla** (en inglés, saddle;
uno de cada signo). Con un par complejo es una **espiral estable**, una
**espiral inestable** o, cuando la parte real es cero, un **centro** (se excluye
el valor propio nulo, pues produce toda una recta de puntos en reposo). La
espiral estable es nuestro ejemplo a lo largo del capítulo.

<!--en:e6d676d3-->
![Seis sistemas lineales en el plano. Fila superior, valores propios reales: un nodo estable (ambos negativos), un nodo inestable (ambos positivos) y un punto de silla (signos opuestos), con las direcciones propias en línea discontinua; las trayectorias entran o salen a lo largo de ellas. Fila inferior, un par complejo $a\pm\mathrm{i}b$: una espiral estable ($a<0$), una espiral inestable ($a>0$) y un centro ($a=0$, órbitas cerradas).](../img/mdl-dyn-phase-portraits.svg)

<!--en:7f1b4832-->
Durante el entrenamiento nos encontramos sobre todo con la fila superior. El
descenso de gradiente en tiempo continuo sobre una pérdida cuadrática
$\tfrac12\mathbf x^\top\mathbf H\mathbf x$ corresponde al campo lineal
$\dot{\mathbf x}=-\mathbf H\mathbf x$, y una matriz simétrica $\mathbf H$ tiene
valores propios reales, por lo que una pérdida de este tipo solo produce nodos y
puntos de silla. Para que haya rotación hace falta un campo que no sea un
gradiente, como los dos jugadores de la GAN más pequeña, que giran en torno a su
equilibrio formando un centro (:numref:`sec_gan_convergence`).

<!--en:cf9a38ab-->
Cuando $\mathbf A$ no tiene suficientes vectores propios para ser
diagonalizable, los modos adquieren factores polinómicos $t^ke^{\lambda t}$.
Estos solo alteran el veredicto en los valores propios situados sobre el eje
imaginario, y el ejercicio :exref:`ex_mdl-odes-solvers-repeated-eigenvalue`
desarrolla el caso más sencillo.

<!--en:abbd8d90-->
### Sistemas lineales con entrada

<!--en:5d616bcb-->
Hasta ahora nada impulsaba el sistema desde el exterior. El estado de un modelo
de espacio de estados que lee una secuencia (:numref:`sec_ssm`) obedece a una
ecuación lineal con una entrada $\mathbf u(t)$, que entra en el estado a través
de una matriz $\mathbf B$:

<!--en:f5cf7235-->
La exponencial de matriz también resuelve esta ecuación, y una sola observación
basta para hallar la solución. Sin la entrada, la cantidad
$e^{-\mathbf At}\mathbf x(t)$ permanece fija en $\mathbf x_0$: es el estado
llevado de vuelta al instante $0$ siguiendo el movimiento libre. Con la entrada,
solo puede cambiar al ritmo al que esta lo impulsa. En efecto, como
$\tfrac{d}{dt}e^{-\mathbf At}=-e^{-\mathbf At}\mathbf A$, la regla del producto
da
$\tfrac{d}{dt}\bigl(e^{-\mathbf At}\mathbf x\bigr)
=e^{-\mathbf At}(\dot{\mathbf x}-\mathbf A\mathbf x)
=e^{-\mathbf At}\mathbf B\mathbf u$,
y el miembro derecho ya no contiene $\mathbf x$. Al integrar de $0$ a $t$ y
multiplicar por $e^{\mathbf At}$ obtenemos

<!--en:31f4da8a-->
Esta es la fórmula de **variación de constantes**, llamada así porque se permite
que la constante $\mathbf x_0$ de la solución libre $e^{\mathbf At}\mathbf x_0$
varíe con el tiempo. El estado resulta ser el valor inicial decaído más todas
las entradas pasadas, cada una atenuada según el tiempo transcurrido desde su
llegada.

<!--en:cfb77810-->
Un modelo de secuencias recibe su entrada a razón de una muestra por paso, no en
cada instante. Dividamos entonces el tiempo en pasos de longitud $h$, con
tiempos de la cuadrícula $t_n=nh$ y estados $\mathbf x_n=\mathbf x(t_n)$, y
supongamos que la entrada permanece constante durante cada paso,
$\mathbf u(s)=\mathbf u_n$ para $s\in[t_n,t_n+h)$. Esto se denomina *retención
de orden cero* (en inglés, zero-order hold). Aplicamos la
:eqref:`eq_mdl-ode-variation-of-constants` a un paso que parte de $\mathbf x_n$
en el instante $t_n$. La constante $\mathbf u_n$ sale de la integral y, con el
cambio $\tau=t_{n+1}-s$, queda $\int_0^he^{\mathbf A\tau}d\tau$, la misma matriz
en todos los pasos. Por tanto, los estados en la cuadrícula obedecen a una
recurrencia lineal exacta, sin ninguna aproximación:

<!--en:c336ec23-->
donde la última forma requiere que $\mathbf A$ sea invertible. En una dimensión
resultan $\bar a=e^{h\lambda}$ y $\bar b=(e^{h\lambda}-1)\,b/\lambda$, los
coeficientes sobre los que se construyen los modelos de espacio de estados de la
:numref:`subsec_zoh` (allí el paso se denota por $\Delta$ y el estado por $h$).

<!--en:52c33c5b-->
Lo esencial es recordar que $|e^{h\lambda}|=e^{h\operatorname{Re}\lambda}<1$
para todo paso $h>0$ siempre que $\operatorname{Re}\lambda<0$: la recurrencia
exacta es estable siempre que la ecuación lo sea. Comparemos esto con el factor
$1+h\lambda$ de un periodo de capitalización, que sigue el campo durante un
tiempo $h$ sin volver a consultarlo. En $\dot x=-50x$ con $h=0.05$, el factor
exacto es $e^{-2.5}=0.08$, mientras que $1+h\lambda=-1.5$ invierte el signo del
estado y lo amplifica. Avanzar a lo largo del campo de esta manera es el método
de Euler, y la :numref:`sec_mdl-euler-runge-kutta` muestra qué efectos tiene ese
factor $-1.5$ en una ejecución de entrenamiento.

<!--en:099e5971-->
La recurrencia solo es exacta mientras la entrada permanece constante en cada
paso, y un modelo de secuencias lee muestras de una señal que varía entre ellas.
¿Qué costo tiene entonces la retención? La celda siguiente ejecuta la
recurrencia escalar en $\dot x=\lambda x+\sin t$ desde $x(0)=1$ hasta $T=2$,
manteniendo la entrada fija en su valor al inicio de cada paso, y compara el
resultado con la solución en forma cerrada. Lo hace para una tasa lenta
$\lambda=-1$ y otra rápida $\lambda=-50$, e imprime $1+h\lambda$ junto al factor
exacto $e^{h\lambda}$.

<!--en:7c3dea74-->
La recurrencia en sí no introduce aproximación alguna, por lo que el único error
procede de la retención, que supone que el seno permanece inmóvil durante cada
paso. Este error disminuye aproximadamente en proporción al paso: para
$\lambda=-1$ vale $0.068$, $0.0097$ y $0.0018$ con $h=0.5$, $0.1$ y $0.02$. La
fila que conviene examinar es $\lambda=-50$ con $h=0.5$, un paso veinticinco
veces más largo que el tiempo $1/|\lambda|$ en que el estado olvida. Allí el
factor exacto es $1.4\times10^{-11}$ y el error es $0.0016$, mientras que el
factor $1+h\lambda=-24$ habría hecho divergir el estado. Los modelos de la
:numref:`subsec_zoh` se apoyan en este hecho: mientras las tasas sigan siendo
negativas, ningún tamaño de paso que elija el entrenamiento hará crecer la
recurrencia.

<!--en:dd19c715-->
### Crecimiento transitorio

<!--en:30c707b9-->
Queda pendiente una salvedad respecto al veredicto basado en los valores
propios. Cuando todos los modos decaen, el estado tiende a cero, pero su
longitud $\|\mathbf x(t)\|$ no tiene por qué disminuir en todo el trayecto. Una
matriz triangular lo ilustra:

<!--en:9bc15eb9-->
con valores propios $-1$ y $-2$, ambos negativos. La segunda fila solo involucra
a $x_2$, por lo que $x_2(t)=e^{-2t}$. La primera fila queda entonces como
$\dot x_1=-x_1+10e^{-2t}$, una ecuación de decaimiento con entrada, y la
:eqref:`eq_mdl-ode-variation-of-constants` da

<!--en:e086a4b3-->
La primera coordenada parte de $0$ y aumenta hasta que su derivada
$10(2e^{-2t}-e^{-t})$ se anula, en $e^{-t}=\tfrac12$. En ese instante,
$t=\log2\approx0.69$, vale $10(\tfrac12-\tfrac14)=2.5$ y $x_2=\tfrac14$, de modo
que un estado que comenzó con longitud $1$ alcanza ahora una longitud de
$\sqrt{2.5^2+0.25^2}\approx2.51$. A partir de ahí $x_1$ decae y, a largo plazo,
se comporta como $10e^{-t}$, la tasa del modo más lento
(:numref:`fig_mdl-dyn-nonnormal-transient`).

<!--en:d21267ac-->
![Longitud $\|\mathbf x(t)\|$ del estado del sistema triangular, iniciado en $\mathbf x_0=(0,1)$, en un eje logarítmico. Crece hasta $2.51$ en $t=\log 2$ antes de decaer como $10e^{-t}$. Línea discontinua: $\|e^{\boldsymbol\Lambda t}\|_2=e^{-t}$ para $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$, la mayor longitud que puede tener un estado inicial unitario en el instante $t$ bajo la matriz diagonal con los mismos valores propios. Ambas curvas terminan con la misma pendiente, que es todo lo que determinan los valores propios.](../img/mdl-dyn-nonnormal-transient.svg)

<!--en:c485631a-->
La razón es la misma de la :numref:`subsec_mdl-transient-growth`, que trata el
caso en tiempo discreto en detalle: los vectores propios $\mathbf v_1=(1,0)$ y
$\mathbf v_2=(0.995,\,-0.0995)$ generan rectas separadas por apenas $5.7^\circ$,
de modo que el vector corto $\mathbf x_0=10.0\,\mathbf v_1-10.05\,\mathbf v_2$
es la diferencia de dos vectores largos. Como decaen a ritmos distintos, la
cancelación cesa antes de que ambos se hayan extinguido. Los valores propios
determinan la tasa asintótica de decaimiento, no la magnitud del transitorio.
Conviene recordarlo ante una curva de entrenamiento: una ejecución con momentum
que converge puede crecer durante sus primeros pasos (ejercicio
:exref:`ex_mdl-odes-solvers-transient-growth`).

<!--en:ae06ad0c-->
### Linealización en puntos fijos

<!--en:4fd8dcc1-->
Pocos campos no lineales tienen solución en forma cerrada, pero cerca de un
punto donde el campo se anula se comportan como uno lineal. Un **punto fijo** de
un campo autónomo es un estado $\mathbf x^\star$ con
$\mathbf f(\mathbf x^\star)=\mathbf 0$: una partícula situada allí nunca se
mueve. Para una función $\mathbf f$ continuamente diferenciable y un
desplazamiento pequeño $\boldsymbol\delta(t)=\mathbf x(t)-\mathbf x^\star$, el
teorema de Taylor (:numref:`sec_mdl-multivariable_calculus`) da

<!--en:a98974d9-->
Cerca del punto fijo, el campo coincide con el campo lineal de su matriz
jacobiana $\mathbf J$, salvo un resto que se anula más rápido que el
desplazamiento. ¿Podemos ignorar ese resto? En la mayoría de los casos, sí. Un
punto fijo es **hiperbólico** si ningún valor propio de $\mathbf J$ tiene parte
real nula. Para un punto fijo hiperbólico, el teorema de Hartman-Grobman
:cite:`Hartman.1960,Grobman.1959`, que citamos sin demostración, establece que
cerca de $\mathbf x^\star$ las trayectorias del campo no lineal coinciden con
las de $\dot{\boldsymbol\delta}=\mathbf J\boldsymbol\delta$, salvo un cambio
continuo de coordenadas. Los valores propios de la matriz jacobiana deciden
entonces la estabilidad local según la clasificación anterior.

<!--en:0dff507b-->
Para el descenso de gradiente en tiempo continuo,
$\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$, esta es una afirmación conocida
expresada con otras palabras. Los puntos fijos son los puntos críticos de la
pérdida y la matriz jacobiana es $-\mathbf H$, menos la hessiana. Un mínimo con
curvatura positiva en todas las direcciones es, por tanto, un nodo estable, y un
punto de silla de la pérdida es un punto de silla del flujo.

<!--en:e3d2063f-->
El péndulo amortiguado es el único campo no lineal que desarrollamos en detalle.
En unidades de tiempo que hacen igual a uno el cociente $g/\ell$ entre la
gravedad y la longitud, su ángulo $\phi$ respecto al punto más bajo obedece a
$\ddot\phi=-\sin\phi-c\dot\phi$, con coeficiente de amortiguamiento $c\ge0$. Con
la velocidad angular $\omega=\dot\phi$ se convierte en un sistema de primer
orden, escrito aquí junto con su matriz jacobiana:

<!--en:24a31142-->
Los puntos fijos cumplen $\omega=0$ y $\sin\phi=0$: el péndulo colgando en
$\phi=0$ y en equilibrio invertido en $\phi=\pi$.

<!--en:60785559-->
* En el punto más bajo, $\mathbf J$ tiene polinomio característico
  $\lambda^2+c\lambda+1$, con raíces
  $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$ para $c<2$. En $c=0.5$ son
  $-0.25\pm0.97\,\mathrm i$, una espiral estable. Es el amortiguamiento
  oscilatorio de un péndulo que se suelta: oscila con un periodo cercano a
  $2\pi/0.97$ mientras su amplitud decae como $e^{-t/4}$.

<!--en:cc525fe9-->
* En el punto más alto, el polinomio es $\lambda^2+c\lambda-1$, cuyas raíces
  $(-c\pm\sqrt{c^2+4})/2$ tienen producto $-1$, de modo que una es positiva y
  la otra negativa para todo $c$. En $c=0.5$ son $0.78$ y $-1.28$: un punto de
  silla. Solo los estados iniciales situados sobre una curva se aproximan al
  punto más alto; corresponden al péndulo impulsado hacia arriba con la
  velocidad justa para quedar en reposo, en equilibrio como un lápiz sobre su
  punta.

<!--en:366728f2-->
El mismo cálculo, una matriz jacobiana y sus valores propios, clasifica los
puntos fijos de cualquier campo suave, con una excepción. Cuando ningún valor
propio tiene parte real positiva, pero alguno cae sobre el eje imaginario, la
linealización no decide la estabilidad. Los campos $\dot x=-x^3$ y
$\dot x=x^3$ tienen ambos matriz jacobiana $0$ en el origen. El primero es
estable, con $x(t)=x_0/\sqrt{1+2x_0^2t}\to0$; el segundo escapa al infinito en
$t=1/(2x_0^2)$.

<!--en:c4e36fcf-->
Solo pudimos distinguir ambos casos porque sabíamos resolverlos. La idea de
Lyapunov, de 1892, resuelve estas situaciones sin necesidad de hallar la
solución: buscar una magnitud que el movimiento solo pueda disminuir. Una
**función de Lyapunov** para un punto fijo $\mathbf x^\star$ es una función
continuamente diferenciable $V$ del estado tal que $V(\mathbf x^\star)=0$ y
$V(\mathbf x)>0$ en cualquier otro punto cercano, cuyo valor no aumenta a lo
largo de ninguna trayectoria:

<!--en:876dacfc-->
La expresión intermedia aplica la regla de la cadena y solo requiere el campo,
no la trayectoria. Un estado que comienza donde $V$ es pequeño nunca puede
alcanzar una región donde $V$ sea mayor, así que permanece cerca de
$\mathbf x^\star$: el punto fijo es estable. Si la desigualdad es estricta fuera
de $\mathbf x^\star$, los estados cercanos convergen a él. Para los dos campos
cúbicos tomamos $V(x)=x^2$, con derivada $2x\dot x$. Bajo $\dot x=-x^3$ resulta
$-2x^4$ y el origen es estable. Bajo $\dot x=x^3$ resulta $+2x^4$: ahora $x^2$
crece a lo largo de toda trayectoria y el origen es inestable.

<!--en:6b03b1f3-->
De hecho, ya hemos usado esta idea. Para la espiral, la longitud al cuadrado
$V=\|\mathbf x\|^2$ cumplía $\dot V=-V$. En el descenso de gradiente en tiempo
continuo, la pérdida medida respecto a su valor en un mínimo aislado es una
función de Lyapunov cerca de ese mínimo, puesto que
$\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\|\nabla\mathcal L\|^2$
(ejercicio :exref:`ex_mdl-odes-solvers-gradient-flow-orbits`). Y el péndulo
cuenta con su energía $E=\tfrac12\omega^2+1-\cos\phi$, suma de cinética y
potencial, que es nula en el punto más bajo y varía a razón de

<!--en:7ad57f3f-->
El amortiguamiento solo puede disipar energía. Esto vale para oscilaciones de
cualquier amplitud, lejos del punto más bajo, donde la matriz jacobiana nada
puede decir. La desigualdad no es estricta, pues la energía se detiene durante
un instante en cada punto de retorno, donde $\omega=0$. Demostrar que el péndulo
amortiguado llega aun así al reposo requiere un argumento adicional que
omitimos. La matriz jacobiana ofrece una receta; una función de Lyapunov, no:
hay que proponerla, y una energía o una pérdida suele ser la primera opción.

<!--en:2f244db9-->
Hasta aquí una fórmula ha hecho todo el trabajo. Para un campo dado por una red
no existe fórmula alguna, y una computadora solo puede dar pasos: leer la
flecha, avanzar un poco y volver a leerla. ¿Cuánto se desvían esos pasos de la
trayectoria que imitan? ¿Y pueden fallar allí donde la ecuación no falla?

<!--en:30ac03ff-->
## Resumen

<!--en:6323980f-->
Una ecuación diferencial ordinaria asigna una velocidad a cada punto, y la
primera pregunta es si eso determina un movimiento. Cuando el campo es
globalmente Lipschitz, así ocurre: por cada punto pasa una única trayectoria,
hacia adelante y hacia atrás, de modo que la aplicación de flujo es una
biyección y un modelo se puede definir mediante un campo. Los sistemas
lineales se resuelven mediante
$e^{\mathbf At}=\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$: las partes
reales de los valores propios determinan el decaimiento y las partes
imaginarias, la rotación. Una entrada que se mantiene constante en cada paso
convierte la ecuación en una recurrencia exacta y estable para cualquier
tamaño de paso cuando la ecuación es estable. Los valores propios dan la tasa
de decaimiento a largo plazo, no la magnitud del transitorio, y en un punto
fijo hiperbólico clasifican un campo no lineal a través de su matriz
jacobiana. Cuando la matriz jacobiana no decide, o cuando el
desplazamiento es grande, lo hace una función de Lyapunov: una magnitud, como
una energía o una pérdida, que ninguna trayectoria puede aumentar. Nada de
esto calcula una trayectoria cuando no existe una fórmula.

<!--en:2294243a-->
## Ejercicios

<!--en:9dc8c524-->
1. **Un exponente, dos fallos.** Considere $\dot x=|x|^\alpha$ para
   $\alpha>0$.
    1. Para $0<\alpha<1$, halle todas las soluciones con $x(0)=0$ y compruebe
       que $\alpha=\tfrac12$ produce el abanico de la
       :numref:`fig_mdl-dyn-uniqueness-fan`. ¿Qué hipótesis del teorema de
       Picard-Lindelöf falla y en qué punto?
    1. Para $\alpha=1$, el teorema es aplicable. ¿Cuánto vale $L$ y cuál es la
       solución que parte de $x(0)=0$?
    1. Para $\alpha>1$ y $x_0>0$, resuelva la ecuación como se resolvió
       $\dot x=x^2$ en el texto (derive $x^{1-\alpha}$) y halle el instante en
       que la solución alcanza el infinito. ¿Qué hipótesis falla ahora? Demuestre
       que, aun así, la solución que parte de $x(0)=0$ es única. (Dos
       soluciones permanecen ambas en $|x|\le1$ durante un tiempo breve, donde
       el campo es Lipschitz con constante $\alpha$; aplique el paso de
       unicidad de la demostración en un intervalo corto y luego reinicie.)
    1. Invierta el tiempo en el caso $\alpha=\tfrac12$. La ecuación
       $\dot x=-\sqrt x$ para $x\ge0$ describe, en unidades adecuadas, el
       nivel de agua en un recipiente que se vacía por un orificio en el fondo
       (ley de Torricelli). Demuestre que toda solución alcanza $0$ en tiempo
       finito y permanece allí. Un recipiente vacío no indica cuándo se vació:
       ¿qué afirmación del corolario sobre la aplicación de flujo falla?
   :exlabel:`ex_mdl-odes-solvers-uniqueness-exponent`

<!--en:c275d724-->
1. **Separación de trayectorias.** Considere un campo de la forma
   $\mathbf{f}(\mathbf{x}) = \mathbf W_2 \tanh(\mathbf W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$,
   el tipo de campo que integra una ecuación diferencial ordinaria neuronal
   (:numref:`sec_mdl-neural-odes-cnf`).
    1. Demuestre que $\mathbf{f}$ es Lipschitz con constante
       $L = \|\mathbf W_2\|\,\|\mathbf W_1\|$ en la norma espectral. ¿Qué
       propiedad de $\tanh$ utiliza la demostración? ¿Cambia la cota al
       sustituir $\tanh$ por ReLU?
    1. Sean $\mathbf{x}(t)$ y $\mathbf{y}(t)$ dos trayectorias de un campo
       autónomo con constante de Lipschitz $L$. Derive
       $\|\mathbf{x}(t) - \mathbf{y}(t)\|^2$ y demuestre que

       $$
       e^{-Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\|
       \le \|\mathbf{x}(t) - \mathbf{y}(t)\|
       \le e^{Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\| .
       $$

       ¿Qué implica la cota inferior para dos trayectorias que parten de
       puntos distintos? ¿Qué implican ambas cotas para las constantes de
       Lipschitz de $\Phi_T$ y de su inversa?
   :exlabel:`ex_mdl-odes-solvers-trajectory-separation`

<!--en:7a64e5f0-->
1. **Un valor propio repetido.** La matriz
   $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\0&\lambda\end{smallmatrix}\right)$,
   con $\lambda$ real, tiene un único valor propio y solo una dirección
   propia, de modo que la :eqref:`eq_mdl-ode-matrix-exp-eig` no se le puede
   aplicar.
    1. Escriba $\mathbf A=\lambda\mathbf I+\mathbf N$ y use
       $\mathbf N^2=\mathbf 0$ para demostrar que
       $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\0&1\end{smallmatrix}\right)$.
       ¿Por qué se puede separar aquí la exponencial?
    1. Partiendo de $\mathbf x_0=(0,1)$, la primera coordenada es
       $te^{\lambda t}$. Para $\lambda<0$, halle su valor máximo y el instante
       en que se alcanza. ¿Para qué valores de $\lambda$ cambia el factor $t$
       el veredicto que daría el signo de $\lambda$ por sí solo?
    1. Haga que los dos valores propios de la matriz de la
       :numref:`subsec_mdl-ode-transient-growth` se acerquen entre sí. Para
       $\left(\begin{smallmatrix}-1&10\\0&-1-\varepsilon\end{smallmatrix}\right)$
       y $\mathbf x_0=(0,1)$, calcule $x_1(t)$ y su límite cuando
       $\varepsilon\to0$. ¿Qué ocurre con el ángulo entre las dos direcciones
       propias en ese límite y qué indica eso sobre una matriz que no se puede
       diagonalizar?
   :exlabel:`ex_mdl-odes-solvers-repeated-eigenvalue`

<!--en:6c7425ef-->
1. [code] **Retención de orden cero.** Considere la ecuación escalar
   $\dot x=\lambda x+b\,u(t)$ con $\lambda<0$. (El ejercicio sobre reglas de
   discretización de la :numref:`sec_ssm` compara esta retención con otras
   tres formas de convertir la ecuación en una recurrencia.)
    1. Especialice la :eqref:`eq_mdl-ode-zoh` a una dimensión para obtener
       $\bar a=e^{h\lambda}$ y $\bar b=(e^{h\lambda}-1)\,b/\lambda$, y halle
       el límite de $\bar b$ cuando $\lambda\to0$. Demuestre que, para una
       entrada constante, la recurrencia y la ecuación se estabilizan en el
       mismo valor.
    1. Con las muestras $u(t_n)$ de una entrada variable, la recurrencia
       resuelve la ecuación impulsada por una función escalonada. Argumente
       que esa función escalonada equivale, en promedio, a la entrada
       retrasada en $h/2$, y concluya que, a primer orden en $h$, el error en
       el instante $T$ tiene magnitud
       $\tfrac h2\bigl|\int_0^Te^{\lambda(T-s)}\,b\,u'(s)\,ds\bigr|$. Evalúe
       esta expresión para $\lambda=-1$, $b=1$, $u=\sin$ y $T=2$. ¿Cuánto se
       aproxima a los tres errores que imprime la celda de la
       :numref:`subsec_mdl-ode-driven-linear` para $\lambda=-1$?
    1. Modifique la celda de esa subsección para que muestree la entrada en el
       punto medio de cada paso, $u(t_n+h/2)$. ¿Cómo disminuye ahora el error
       con $h$ para $\lambda=-1$, y por qué?
   :exlabel:`ex_mdl-odes-solvers-zero-order-hold`

<!--en:af708a52-->
1. [code] **Crecimiento transitorio y no normalidad.** ● El texto muestra una
   matriz con crecimiento transitorio. En este ejercicio se analiza cómo
   depende ese crecimiento del ángulo entre los vectores propios y se vuelve a
   encontrar en el método de momentum.
    1. Para $\mathbf A_\nu=\left(\begin{smallmatrix}-1&\nu\\0&-2\end{smallmatrix}\right)$
       y $\mathbf x_0=(0,1)$, demuestre que $x_1(t)=\nu(e^{-t}-e^{-2t})$ y
       halle el máximo de $x_1$ y el instante en que se produce. Halle
       numéricamente el menor valor de $\nu$ para el cual $\|\mathbf x(t)\|$
       llega a superar $\|\mathbf x_0\|$.
    1. Calcule el ángulo entre los dos vectores propios de $\mathbf A_\nu$ en
       función de $\nu$, exprese $\mathbf x_0$ en la base de vectores propios
       y explique el crecimiento como la cancelación de dos componentes
       grandes.
    1. Calcule numéricamente $\max_t\|e^{\mathbf A_\nu t}\|_2$ para
       $\nu=1,5,10,20$ y compárelo con el máximo de la trayectoria que parte
       de $(0,1)$. ¿Por qué el primer valor nunca puede ser menor que el
       segundo?
    1. El momentum de bola pesada sobre $\mathcal L(x)=\tfrac\lambda2x^2$ da
       lugar a la recurrencia $x_{k+1}=(1+\beta-\eta\lambda)x_k-\beta x_{k-1}$,
       que el ejercicio :exref:`ex_mdl-odes-solvers-heavy-ball-ode` de la
       :numref:`sec_mdl-euler-runge-kutta` deduce a partir de un oscilador
       amortiguado. Se trata de la transformación lineal
       $(x_{k+1},x_k)=\mathbf M(x_k,x_{k-1})$ con
       $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\1&0\end{smallmatrix}\right)$.
       Demuestre que $\mathbf M$ no es normal, es decir,
       $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$ (las matrices
       normales tienen vectores propios ortogonales y no presentan crecimiento
       transitorio; véase la :numref:`subsec_mdl-transient-growth`). Para
       $\beta=0.9$, calcule sus valores propios en $\eta\lambda=0.1$ y en
       $\eta\lambda=3$, y compruebe que su módulo es $\sqrt\beta\approx0.95$
       en ambos casos. Ejecute ambas configuraciones partiendo del reposo,
       $x_0=x_{-1}=1$. ¿En cuál de las dos crece $\|(x_{k+1},x_k)\|$ antes de
       decaer, durante cuántos pasos, hasta qué valor máximo y qué ocurre con
       la pérdida en el primer paso? ¿Qué indica esto sobre interpretar las
       primeras iteraciones de una ejecución con momentum como divergencia?
   :exlabel:`ex_mdl-odes-solvers-transient-growth`

<!--en:8c220ea4-->
1. **Un flujo de gradiente no puede girar en círculo.** Sea $\mathcal L$ una
   función dos veces continuamente diferenciable y acotada inferiormente, y
   considere el flujo de gradiente
   $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$.
    1. Demuestre que
       $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\|\nabla\mathcal L(\mathbf x(t))\|^2$.
       Concluya que ninguna trayectoria vuelve a un punto del que ha salido,
       de modo que un flujo de gradiente no tiene órbitas cerradas ni centros.
    1. Integre la identidad de $0$ a $T$ y demuestre que
       $\min_{t\le T}\|\nabla\mathcal L(\mathbf x(t))\|^2\le(\mathcal L(\mathbf x_0)-\inf\mathcal L)/T$.
       ¿Qué supuestos sobre la pérdida no necesitó esta cota?
    1. El juego $\min_{x_1}\max_{x_2}x_1x_2$, en el que $x_1$ desciende y
       $x_2$ asciende sobre el valor $x_1x_2$, tiene el campo $\dot x_1=-x_2$,
       $\dot x_2=x_1$: la rotación $\mathbf K$. Demuestre que este campo no es
       el gradiente negativo de ninguna función. (Compare
       $\partial f_1/\partial x_2$ con $\partial f_2/\partial x_1$.) ¿Qué
       implica entonces el apartado (a) sobre la diferencia entre entrenar una
       única pérdida y entrenar a dos jugadores uno contra otro?
   :exlabel:`ex_mdl-odes-solvers-gradient-flow-orbits`

<!--en:08d9d6ed-->
1. **Límites de la linealización.**
    1. El campo $\dot x=x^2$ tiene matriz jacobiana $0$ en el origen, igual
       que los dos campos cúbicos del texto. Su solución de la
       :numref:`sec_mdl-ode-existence-uniqueness` es válida para todo punto
       inicial $x_0$. Halle los puntos iniciales desde los cuales el estado se
       aproxima al origen. ¿Es el origen estable, inestable o estable solo por
       un lado? ¿Qué dice el teorema de Hartman-Grobman sobre estos tres
       campos?
    1. Para el péndulo amortiguado, halle el amortiguamiento $c$ para el cual
       el punto de reposo inferior pasa de ser una espiral a un nodo. Bosqueje
       el retrato de fase cerca del punto inferior para $c=0.5$, $c=2$ y
       $c=4$, y describa cómo se mueve un péndulo al soltarlo en cada caso.
    1. La pérdida $\mathcal L(w_1,w_2)=\tfrac12(w_1w_2-1)^2$ corresponde a la
       red lineal profunda más pequeña posible: un producto de dos pesos
       ajustado al valor objetivo $1$. Escriba su flujo de gradiente
       $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$, halle todos los puntos
       fijos y clasifique el origen. Demuestre que en todo punto de la curva
       $w_1w_2=1$ la matriz jacobiana tiene los valores propios $0$ y
       $-(w_1^2+w_2^2)$. ¿Por qué ningún punto de una curva de puntos fijos
       puede ser hiperbólico y qué sigue indicando el valor propio negativo?
   :exlabel:`ex_mdl-odes-solvers-linearization-limits`

<!--en:da2ea984-->
[Discusiones](https://d2l.discourse.group/t/36837)

<!--en:e7f22f91-->
Ecuaciones diferenciales ordinarias, retratos de fase y flujos<br>**campos vectoriales · unicidad de Picard-Lindelöf · biyecciones de flujo · exponencial de matriz · retratos de fase**

<!--en:4e05de68-->
::: {.slide title="¿Cuándo determina un campo de velocidades un movimiento único?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:654a794b-->
- **Lipschitz global ($\dot{x} = -x, x_0 = 1$):** Solución única $x(t) = e^{-t}$ en todo $[0, T]$, que define un flujo invertible $\Phi_t(x_0) = e^{-t}x_0$.

<!--en:1979111b-->
- **No Lipschitz ($\dot{x} = \sqrt{|x|}, x_0 = 0$):** Infinitas soluciones $x_c(t) = (t-c)^2/4$ se ramifican desde $0$, lo que rompe la unicidad y la invertibilidad.

<!--en:90374138-->
- **Solo Lipschitz local ($\dot{x} = x^2, x_0 > 0$):** Única localmente, pero explota a $\infty$ en el tiempo finito $t^\star = 1/x_0$.

<!--en:09fd35c3-->
::: {.slide title="Movimientos elementales: decaimiento exponencial y rotación"}

<!--en:b47479c8-->
[Bloques básicos]{.kicker}

<!--en:b2ec6167-->
- **Decaimiento radial ($\dot{x} = -x$):** La velocidad apunta hacia adentro en proporción a la distancia y reduce $|x(t)| = e^{-t}|x_0|$.

<!--en:942c478a-->
- **Rotación ortogonal ($\dot{\mathbf{x}} = \mathbf{K}\mathbf{x}$ con $\mathbf{K} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$):** Como $\mathbf{x}^\top\mathbf{K}\mathbf{x} = 0$, la velocidad es perpendicular a la posición y conserva la longitud $\frac{d}{dt}\|\mathbf{x}\|^2 = 0$ a velocidad angular unitaria.

<!--en:c054243a-->
- **Espiral plana combinada ($\mathbf{A} = -\tfrac12\mathbf{I} + \mathbf{K}$):** Los valores propios $\lambda = -0.5 \pm \mathrm{i}$ decaen como $e^{-t/2}$ mientras giran a $1\text{ rad/s}$.

<!--en:d33fce0d-->
::: {.slide title="Ejemplo de referencia: decaimiento más rotación es una espiral"}

<!--en:884f9431-->
[Campos vectoriales]{.kicker}

<!--en:49299a46-->
Al combinar la mitad de la tasa de decaimiento con una rotación unitaria se obtiene el sistema plano de referencia $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$:

<!--en:da3aab77-->
- **Matriz del sistema:** $\mathbf{A} = -\tfrac{1}{2}\mathbf{I} + \mathbf{K} = \left(\begin{smallmatrix}-0.5 & -1 \\ 1 & -0.5\end{smallmatrix}\right)$.

<!--en:9e1a3119-->
- **Evolución de la longitud:** El término de rotación $\mathbf{K}$ conserva la longitud mientras $-\tfrac{1}{2}\mathbf{I}$ la contrae:
  $$\frac{d}{dt}\|\mathbf{x}\|^2 = 2\,\mathbf{x}^\top \mathbf{A}\mathbf{x} = -\|\mathbf{x}\|^2$$

<!--en:7fa8a8fd-->
- **Trayectoria en espiral:** La norma decae como $\|\mathbf{x}(t)\| = e^{-t/2}\|\mathbf{x}_0\|$ mientras gira a $1$ rad/s hacia el punto fijo $\mathbf{x}^\star = \mathbf{0}$.

<!--en:baba7de1-->
- **Firma de valores propios:** $\mathbf{A}$ tiene valores propios complejos $\lambda = -0.5 \pm \mathrm{i}$ (parte real $=$ tasa de decaimiento $-\tfrac{1}{2}$, parte imaginaria $=$ velocidad angular $\pm 1$).

<!--en:65c8ab99-->
::: {.slide title="El problema de valor inicial y su forma integral"}

<!--en:b2ddf5af-->
[Definiciones formales]{.kicker}

<!--en:b21552be-->
Una ecuación diferencial ordinaria general de primer orden prescribe un vector de velocidad en cada punto e instante, junto con un estado inicial:

<!--en:8e5d6e64-->
- **Campo vectorial ($\mathbf{f}: \mathbb{R}^d \times \mathbb{R} \to \mathbb{R}^d$):** Asigna una flecha de velocidad $\mathbf{f}(\mathbf{x}, t)$ a cada posición $\mathbf{x}$ en el instante $t$. El sistema es **autónomo** cuando $\mathbf{f}(\mathbf{x})$ no depende de $t$ (las flechas permanecen fijas mientras las partículas se mueven).

<!--en:b783c574-->
- **Trayectoria ($\mathbf{x}(t)$):** Curva diferenciable que pasa por $\mathbf{x}_0$ cuya tangente $\dot{\mathbf{x}}(t)$ coincide con la flecha local $\mathbf{f}(\mathbf{x}(t), t)$ en todo instante.

<!--en:fee421ef-->
- **Forma integral equivalente:** Integrar ambos lados de $0$ a $t$ mediante el teorema fundamental del cálculo expresa el estado como el valor inicial más la velocidad acumulada:
  $$\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds$$

<!--en:f4144cab-->
::: {.slide title="Cuándo falla la unicidad: ramificación no Lipschitz"}

<!--en:db490683-->
[Contraejemplo]{.kicker}

<!--en:2d395cab-->
Si la velocidad cambia demasiado bruscamente cerca de un punto, una sola condición inicial puede originar infinitas trayectorias válidas:

<!--en:2e5e7f0d-->
- **La ecuación del abanico:** Considerar $\dot{x} = \sqrt{|x|}$ partiendo del reposo ($x_0 = 0$).

<!--en:5a1fcc94-->
- **Infinitas soluciones:** Además de $x(t) \equiv 0$, una partícula puede esperar en $0$ hasta cualquier instante de partida $c \ge 0$ y luego salir a lo largo de una parábola:
  $$x_c(t) = \begin{cases} 0, & t \le c \\ (t - c)^2 / 4, & t > c \end{cases}$$

<!--en:1693e18f-->
- **Causa fundamental:** La derivada $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}} \to \infty$ cuando $x \to 0^+$. Ninguna constante lineal $L$ puede acotar $|f(x) - f(0)| \le L|x - 0|$ cerca del origen.

<!--en:4f4bfefe-->
::: {.slide title="Iteración de Picard: construcción de soluciones mediante integración"}

<!--en:76c65690-->
[Existencia constructiva]{.kicker}

<!--en:0417702b-->
El **operador integral de Picard** $P$ lleva cualquier camino continuo $\boldsymbol{\varphi}$ a un camino refinado:

<!--en:3501dffe-->
- **Equivalencia de punto fijo:** $\boldsymbol{\varphi} = P\boldsymbol{\varphi}$ si y solo si $\boldsymbol{\varphi}$ resuelve la ODE.

<!--en:83949e4d-->
- **Contracción de Banach:** Cuando $\mathbf{f}$ es globalmente $L$-Lipschitz, elegir $\delta = 1/(2L)$ reduce a la mitad la distancia entre caminos en cada paso, y $\lceil 2LT \rceil$ reinicios uniformes cubren cualquier horizonte $[0, T]$.

<!--en:2cda6d9c-->
::: {.slide title="Teorema de existencia y unicidad de Picard-Lindelöf"}

<!--en:0fcbf466-->
[Teorema central]{.kicker}

<!--en:f041125c-->
Una cota global sobre cuán rápido cambia el campo vectorial de un punto a otro convierte el operador de Picard $P$ en una contracción estricta:

<!--en:e5fa8317-->
**Teorema (Picard-Lindelöf):** Si $\mathbf{f}(\mathbf{x}, t)$ es continua en $t$ y **globalmente $L$-Lipschitz** en $\mathbf{x}$,
$$\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\| \qquad \text{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^d,\; t \in [0, T],$$
entonces $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$, $\mathbf{x}(0) = \mathbf{x}_0$ tiene **exactamente una** solución en $[0, T]$ para todo $\mathbf{x}_0$ y todo $T > 0$.

<!--en:3667f4ce-->
- **Contracción en intervalos cortos:** Al medir la distancia entre caminos con $d(\boldsymbol{\varphi}, \boldsymbol{\psi}) = \max_{t \le \delta}\|\boldsymbol{\varphi}(t) - \boldsymbol{\psi}(t)\|$ y llevar la constante de Lipschitz al interior de la integral, se obtiene:
  $$d(P\boldsymbol{\varphi}, P\boldsymbol{\psi}) \le \int_0^\delta L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds \le L\delta\,d(\boldsymbol{\varphi}, \boldsymbol{\psi})$$

<!--en:468633f8-->
- **Extensión global:** Elegir $\delta = \frac{1}{2L}$ reduce a la mitad la distancia en cada paso de Picard, lo que garantiza convergencia y unicidad en $[0, \delta]$. Como $L$ es global, $\delta$ no depende del estado, de modo que $\lceil 2LT \rceil$ reinicios cubren todo $[0, T]$.

<!--en:80952ad5-->
::: {.slide title="Lipschitz local sin cota global: explosión en tiempo finito"}

<!--en:49c0f019-->
[Límites del teorema]{.kicker}

<!--en:43a03770-->
Cuando $f(x) = x^2$ es solo *localmente* Lipschitz ($L_\rho = 2\rho$ en $|x| \le \rho$), la solución escapa a $+\infty$ en tiempo finito:

<!--en:036df52c-->
- **Por qué el teorema deja de aplicarse:** A medida que $x(t)$ crece, el paso seguro de Picard $\delta_\rho = 1/(2L_\rho) = 1/(4\rho)$ se encoge y los reinicios pueden sumar un tiempo finito. Solo garantizan una solución durante un tiempo limitado; el instante de explosión $t^\star = 1/x_0$ se lee directamente de la fórmula.

<!--en:f72b3a4b-->
::: {.slide title="La aplicación de flujo es una biyección suave del espacio"}

<!--en:be301acf-->
[Aplicaciones de flujo e invertibilidad]{.kicker}

<!--en:83aadfbc-->
Al fijar un campo vectorial globalmente Lipschitz y variar $\mathbf{x}_0$ se define la **aplicación de flujo** $\Phi_t(\mathbf{x}_0) = \mathbf{x}(t)$:

<!--en:7c5b9f23-->
- **Biyección y no cruce:** El campo con el tiempo invertido ($\dot{\mathbf{y}} = -\mathbf{f}(\mathbf{y}, T-s)$) también es globalmente $L$-Lipschitz, de modo que dos trayectorias distintas nunca pueden cruzarse en el espacio-tiempo y $\Phi_T : \mathbb{R}^d \to \mathbb{R}^d$ es una biyección suave.

<!--en:f1777f28-->
::: {.slide title="Sistemas lineales y la serie de la exponencial de matriz"}

<!--en:9b37e004-->
[ODE lineales]{.kicker}

<!--en:68508eaa-->
Así como $\dot{x} = ax$ se resuelve mediante $x(t) = e^{at}x_0$, el sistema lineal de dimensión $d$, $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$, se resuelve mediante la serie de potencias de la **exponencial de matriz**:

<!--en:006ccca1-->
- **Convergencia universal:** La submultiplicatividad de la norma espectral ($\|\mathbf{A}^k\| \le \|\mathbf{A}\|^k$) garantiza que la serie quede dominada término a término por la exponencial escalar convergente $e^{\|\mathbf{A}\||t|}$.

<!--en:927b1c1b-->
- **Derivación término a término:** Al derivar la serie se comprueba que $\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0$ es la única solución de Picard-Lindelöf ($L = \|\mathbf{A}\|_2$):
  $$\frac{d}{dt}e^{\mathbf{A}t} = \sum_{k=1}^\infty \frac{\mathbf{A}^k t^{k-1}}{(k-1)!} = \mathbf{A}\sum_{j=0}^\infty \frac{(\mathbf{A}t)^j}{j!} = \mathbf{A}e^{\mathbf{A}t}$$

<!--en:367e8dea-->
::: {.slide title="Desacoplamiento espectral en modos propios independientes"}

<!--en:54cce930-->
[Descomposición en valores propios]{.kicker}

<!--en:5e432331-->
Al diagonalizar $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ las potencias se simplifican en forma telescópica, $(\mathbf{A}t)^k = \mathbf{V}(\boldsymbol{\Lambda}t)^k\mathbf{V}^{-1}$, y desacoplan la exponencial de matriz:

<!--en:18568d64-->
- **Superposición de modos:** Desarrollar $\mathbf{x}_0 = \sum_{j=1}^d c_j\mathbf{v}_j$ desacopla el sistema en $d$ exponenciales escalares independientes $\mathbf{x}(t) = \sum_{j=1}^d c_j e^{\lambda_j t}\mathbf{v}_j$.

<!--en:ecdd5b1d-->
::: {.slide title="Exponencial de matriz en forma cerrada para la espiral plana"}

<!--en:0b66c979-->
[Matrices que conmutan]{.kicker}

<!--en:5529fb2b-->
Como $-\tfrac12\mathbf{I}$ y $\mathbf{K}$ conmutan, $e^{(-\frac12\mathbf{I} + \mathbf{K})t} = e^{-t/2\mathbf{I}}e^{\mathbf{K}t}$:

<!--en:c79b4d08-->
- **Potencias cíclicas de $\mathbf{K}$:** Como $\mathbf{K}^2 = -\mathbf{I}$, las potencias pares suman $\cos t\,\mathbf{I}$ y las impares suman $\sin t\,\mathbf{K}$.

<!--en:9e1dfab1-->
- **Advertencia sobre la no conmutación:** Cuando $\mathbf{P}\mathbf{Q} \neq \mathbf{Q}\mathbf{P}$, $e^{\mathbf{P}+\mathbf{Q}} \neq e^{\mathbf{P}}e^{\mathbf{Q}}$.

<!--en:8426aec9-->
::: {.slide title="El interés compuesto matricial solo converge como O(1/n)"}

<!--en:1b718c47-->
[Verificación numérica]{.kicker}

<!--en:15235b60-->
Dar $n$ pasos cortos de longitud $t/n$ a lo largo del campo lineal produce la aproximación de interés compuesto $(\mathbf{I} + t\mathbf{A}/n)^n \approx e^{\mathbf{A}t}$, cuyo error en cada valor propio queda regido por $\log(1 + z) = z - z^2/2 + \cdots$:

<!--en:afbe814b-->
::: {.slide title="Espectro de valores propios y retratos de fase planos"}

<!--en:72437262-->
[Clasificación de estabilidad]{.kicker}

<!--en:81a2caed-->
Al escribir cada valor propio como $\lambda_j = a_j + \mathrm{i}\,b_j$, la magnitud del modo escala como $|e^{\lambda_j t}| = e^{a_j t}$ mientras rota a velocidad angular $b_j$:

<!--en:1043917c-->
- **Estabilidad asintótica ($\max_j a_j < 0$):** Todos los modos decaen a $\mathbf{0}$ a la tasa fijada por el valor propio más lento, $-\max_j \operatorname{Re}\lambda_j$.

<!--en:57be10ce-->
- **Inestabilidad ($\max_j a_j > 0$):** Todo estado inicial con una componente en la dirección de un vector propio expansivo $\mathbf{v}_j$ escapa exponencialmente.

<!--en:53ba49e5-->
- **Flujos de gradiente frente a juegos:** El descenso de gradiente continuo $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ tiene una hessiana simétrica $\mathbf{H}$ con valores propios puramente reales (solo nodos y puntos de silla, fila superior); los juegos min-max como las GAN tienen valores propios complejos que giran en centros o espirales (fila inferior).

<!--en:a09199eb-->
::: {.slide title="Sistemas lineales forzados y variación de constantes"}

<!--en:6f1aa65e-->
[Modelos de espacio de estados]{.kicker}

<!--en:9477a65c-->
En un modelo de espacio de estados (SSM) en tiempo continuo, una secuencia de entrada externa $\mathbf{u}(t)$ impulsa el estado oculto mediante una matriz de entrada $\mathbf{B}$:

<!--en:98b5fe48-->
- **Factor integrante ($e^{-\mathbf{A}t}$):** Llevar el estado de vuelta a $t = 0$ a lo largo del movimiento libre cancela el término $\mathbf{A}\mathbf{x}$ mediante la regla del producto:
  $$\frac{d}{dt}\left(e^{-\mathbf{A}t}\mathbf{x}(t)\right) = e^{-\mathbf{A}t}\big(\dot{\mathbf{x}}(t) - \mathbf{A}\mathbf{x}(t)\big) = e^{-\mathbf{A}t}\mathbf{B}\mathbf{u}(t)$$

<!--en:7e4e36fb-->
- **Fórmula de variación de constantes:** Integrar de $0$ a $t$ y multiplicar por $e^{\mathbf{A}t}$ expresa el estado como el valor inicial decaído más una convolución sobre todas las entradas pasadas:
  $$\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0 + \int_0^t e^{\mathbf{A}(t-s)}\,\mathbf{B}\mathbf{u}(s)\,ds$$

<!--en:80628228-->
::: {.slide title="Retención de orden cero: discretización exacta para SSM"}

<!--en:8b924e9f-->
[Recurrencia exacta]{.kicker}

<!--en:f4f354e6-->
Mantener la entrada constante en cada paso ($\mathbf{u}(s) = \mathbf{u}_n$ en $[t_n, t_n + h)$) produce la **recurrencia ZOH exacta** para modelos de espacio de estados (S4, Mamba):

<!--en:6d0092e4-->
- **Estabilidad incondicional:** Siempre que $\operatorname{Re}\lambda < 0$, se cumple $|\bar{a}| = e^{h\operatorname{Re}\lambda} < 1$ para *cualquier* tamaño de paso $h > 0$ (en $\lambda = -50, h = 0.05$, $\bar{a} = e^{-2.5} \approx 0.082$, mientras que el factor de Euler $1 + h\lambda = -1.5$ diverge).

<!--en:1e1623a0-->
::: {.slide title="Evaluación de la retención de orden cero en modos rápidos y lentos"}

<!--en:f473cea7-->
[Experimento numérico]{.kicker}

<!--en:7969fa86-->
Integrar $\dot{x} = \lambda x + \sin t$ hasta $T = 2$ con la entrada constante en cada paso solo introduce un error de retención de $O(h)$ sobre el seno variable, nunca una inestabilidad, ni siquiera con $h|\lambda| = 25$:

<!--en:47f3c515-->
En $\lambda = -50$ y $h = 0.5$, el paso es $25\times$ más largo que el tiempo de relajación $1/|\lambda|$; sin embargo, la recurrencia ZOH permanece completamente estable ($e^{h\lambda} = 1.4 \times 10^{-11}$, error $1.6 \times 10^{-3}$) mientras que $1 + h\lambda = -24$ diverge.

<!--en:212a1247-->
::: {.slide title="Matrices no normales y crecimiento transitorio antes del decaimiento"}

<!--en:c11ee6eb-->
[Dinámica transitoria]{.kicker}

<!--en:fa2e9b03-->
Cuando $\mathbf{A}\mathbf{A}^\top \neq \mathbf{A}^\top\mathbf{A}$, unos vectores propios casi paralelos pueden provocar un crecimiento transitorio considerable antes del decaimiento asintótico:

<!--en:bc1fe4fc-->
- **Pico de $2.5\times$ en la norma:** Aunque $\lambda_1 = -1, \lambda_2 = -2 < 0$, los vectores propios forman un ángulo de $5.7^\circ$, de modo que $\|\mathbf{x}(t)\|$ sube hasta $2.51$ en $t = \log 2$ antes de decaer (lo que explica los picos iniciales con momentum).

<!--en:06620a31-->
::: {.slide title="Linealización local en puntos fijos hiperbólicos"}

<!--en:8f51ad16-->
[Sistemas no lineales]{.kicker}

<!--en:8e2928ec-->
Cerca de un punto fijo $\mathbf{f}(\mathbf{x}^\star) = \mathbf{0}$, una ODE no lineal suave se comporta como su linealización mediante la matriz jacobiana $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta}$:

<!--en:4a1c5a2d-->
- **Teorema de Hartman-Grobman:** Si $\mathbf{x}^\star$ es **hiperbólico** ($\operatorname{Re}\lambda_j \neq 0$ para todo $j$), el flujo no lineal local es topológicamente conjugado a $\dot{\boldsymbol{\delta}} = \mathbf{J}\boldsymbol{\delta}$.

<!--en:2dec53fc-->
- **Péndulo amortiguado ($\ddot{\phi} + 0.5\dot{\phi} + \sin\phi = 0$):** El punto inferior $(0, 0)$ tiene $\lambda = -0.25 \pm 0.97\mathrm{i}$ (espiral estable); el punto superior $(\pi, 0)$ tiene $\lambda = +0.78, -1.28$ (punto de silla inestable).

<!--en:2a22073e-->
::: {.slide title="Repaso de conceptos: unicidad, espectros y discretización"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:807395a5-->
Comprobar la comprensión sobre campos vectoriales, exponenciales de matriz y estabilidad local:

<!--en:9936dd28-->
1. **Existencia y unicidad globales:** ¿Cuál de los campos escalares $\dot{x} = \tanh(x)$, $\dot{x} = x^3$ y $\dot{x} = |x|^{1/3}$ garantiza una trayectoria única en $[0, T]$ desde cualquier punto inicial $x_0 \in \mathbb{R}$?

<!--en:4d0972e1-->
2. **Retratos de flujos de gradiente:** ¿Puede el descenso de gradiente en tiempo continuo $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$ sobre una pérdida dos veces diferenciable $\mathcal{L}$ describir una espiral alrededor de un punto crítico $\mathbf{x}^\star$?

<!--en:c1574285-->
3. **Estabilidad del paso en SSM:** Para $\dot{x} = -100x + u(t)$ discretizada con paso $h = 0.1$, comparar el factor multiplicativo exacto de estado ZOH $\bar{a}$ con el factor multiplicativo lineal ingenuo $1 + h\lambda$.

<!--en:557b98b6-->
**Respuestas:**

<!--en:812de3bd-->
1. Solo $\dot{x} = \tanh(x)$ (globalmente Lipschitz con $L = \max \operatorname{sech}^2(x) = 1$). El campo $x^3$ diverge en tiempo finito para $x_0 \ne 0$, y $|x|^{1/3}$ incumple la unicidad de Lipschitz en $x_0 = 0$.

<!--en:6e02cb6f-->
2. **No:** En cualquier punto crítico, la matriz jacobiana de $-\nabla\mathcal{L}$ es menos la hessiana simétrica $-\mathbf{H}(\mathbf{x}^\star)$, cuyos valores propios son puramente reales ($\mathrm{i}b_j = 0$). Los flujos de gradiente forman nodos y puntos de silla, nunca espirales ni centros.

<!--en:484476c9-->
3. La retención ZOH exacta da $\bar{a} = e^{-10} \approx 4.5 \times 10^{-5}$ (contracción estable), mientras que $1 + h\lambda = 1 - 10 = -9$ diverge en un factor de $9\times$ por paso.

<!--en:277fad9d-->
::: {.slide title="Resumen: ecuaciones diferenciales ordinarias y flujos"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:a9beea2b-->
| Concepto | Forma matemática | Papel en el aprendizaje profundo y los sistemas |

<!--en:6e7a2e03-->
| **Teorema de Picard-Lindelöf** | $\|\mathbf{f}(\mathbf{x},t) - \mathbf{f}(\mathbf{y},t)\| \le L\|\mathbf{x} - \mathbf{y}\|$ | Garantiza trayectorias únicas que no se cruzan en $[0, T]$ |

<!--en:9944859b-->
| **Aplicación de flujo biyectiva** | $\Phi_T(\mathbf{x}_0) = \mathbf{x}(T)$, $\Phi_T^{-1} = \Phi_{-T}$ | Hace invertibles las ecuaciones diferenciales ordinarias neuronales y los flujos normalizantes continuos |

<!--en:3dcc1f3b-->
| **Exponencial de matriz** | $e^{\mathbf{A}t} = \mathbf{V}\mathrm{diag}(e^{\lambda_1 t}, \ldots, e^{\lambda_d t})\mathbf{V}^{-1}$ | Desacopla la dinámica lineal en $d$ modos propios independientes |

<!--en:5638d654-->
| **Estabilidad por valores propios** | $\lambda_j = a_j + \mathrm{i}b_j \implies |e^{\lambda_j t}| = e^{a_j t}$ | La parte real $a_j < 0$ fija la tasa de decaimiento; la parte imaginaria $b_j$ fija la rotación |

<!--en:3bf046c9-->
| **Retención de orden cero (ZOH)** | $\mathbf{x}_{n+1} = e^{\mathbf{A}h}\mathbf{x}_n + \mathbf{A}^{-1}(e^{\mathbf{A}h}-\mathbf{I})\mathbf{B}\mathbf{u}_n$ | Recurrencia exacta e incondicionalmente estable para modelos de espacio de estados |

<!--en:50dcccbc-->
| **Linealización jacobiana** | $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$ | Clasifica puntos fijos (mínimos frente a puntos de silla en flujos de gradiente) |
