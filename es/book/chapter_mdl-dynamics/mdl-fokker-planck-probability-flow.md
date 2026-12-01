<!--en:5deb788f-->
# La ecuación de Fokker-Planck y el flujo de probabilidad

<!--en:723a8449-->
En la sección anterior simulamos el proceso de Ornstein-Uhlenbeck, la ecuación diferencial estocástica $dX=-X\,dt+\sqrt2\,dW$ que atrae una partícula hacia el origen mientras la perturba con ruido. Cada ejecución produjo trayectorias distintas y ninguna trayectoria individual se puede predecir. Sin embargo, algo se repite de una ejecución a otra. Si lanzamos cien mil partículas desde $x=2$ y observamos su histograma en el instante $t=0.5$, en cada ejecución aparece la misma curva acampanada, centrada cerca de $1.21$ y con una desviación estándar cercana a $0.80$. La aleatoriedad de las trayectorias se promedia y la densidad de la nube evoluciona de forma determinista. ¿Qué ecuación gobierna su movimiento?

<!--en:1a69af30-->
Adriaan Fokker y Max Planck escribieron esa ecuación para partículas sometidas a una fuerza constante y a sacudidas aleatorias :cite:`Fokker.1914,Planck.1917`, y Andrey Kolmogorov demostró que rige la densidad de toda difusión :cite:`Kolmogorov.1931`. Consta de dos términos: la deriva (en inglés, drift) arrastra la densidad y el ruido la suaviza. Ese suavizado también puede expresarse como transporte, un flujo que desplaza la probabilidad desde las zonas de alta densidad hacia las de baja densidad. Desde el punto de vista de la densidad, el ruido actúa como una velocidad determinista.

<!--en:f2ff599e-->
Esto resulta fundamental para los modelos generativos. Un modelo de difusión genera datos ejecutando hacia atrás un proceso que añade ruido. No existe ninguna aplicación que devuelva el punto final de una trayectoria ruidosa a su inicio, pues muchos puntos iniciales conducen al mismo punto final. Sin embargo, conocemos cómo cambió la densidad de toda la nube y podemos construir procesos cuya densidad evolucione en sentido contrario. Uno de ellos es una ecuación diferencial ordinaria, obtenida al sustituir el ruido por el flujo saliente; sus partículas tienen el mismo histograma que el proceso estocástico en todo instante. El otro es de nuevo un proceso estocástico que transforma ruido en datos. En ambos podemos elegir tanto la deriva como la cantidad de ruido. Solo hay una magnitud que no podemos elegir: la dirección en la que crece la log-densidad en cada punto e instante.

<!--en:3fe6f6c5-->
Comprobamos cada paso en el proceso de Ornstein-Uhlenbeck y en una densidad de «datos» bimodal para la cual esa dirección tiene forma cerrada. Con datos reales es desconocida, y esa es la cuestión que dejamos abierta. Si las deducciones se olvidan, conviene recordar tres ecuaciones: la ecuación de Fokker-Planck (:eqref:`eq_mdl-dyn-fokker-planck`), la identidad (:eqref:`eq_mdl-dyn-diffusion-as-transport`) que convierte su término de suavizado en transporte y la familia de procesos inversos (:eqref:`eq_mdl-dyn-reverse-family`). Quien domine el teorema de la divergencia puede omitir la :numref:`sec_mdl-dyn-vector-calculus`, y la fórmula de la verosimilitud junto con el cálculo del sesgo del final pueden quedar para una segunda lectura.

<!--en:3d4de2cc-->
## De trayectorias a densidades

<!--en:b8bb2d34-->
### Trayectorias y marginales

<!--en:6373d13a-->
Toda SDE de esta sección tiene la forma

<!--en:43f40f67-->
con una deriva $\mathbf{f} : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$, una amplitud escalar de ruido $g(t)$, un movimiento browniano $\mathbf W$ de dimensión $d$ y un punto inicial aleatorio $\mathbf{X}_0 \sim p_0$. En un paso corto, la partícula se desplaza $\mathbf f\,dt$ más una sacudida gaussiana independiente de varianza $g^2\,dt$ en cada coordenada.

<!--en:8acbd7ce-->
Una realización del movimiento browniano produce una trayectoria $\mathbf{X}_t$, distinta en cada ejecución. El objeto de esta sección es, en cambio, la densidad $p_t(\mathbf{x})$ de la variable aleatoria $\mathbf{X}_t$, denominada **marginal temporal**. Esta promedia sobre ambas fuentes de aleatoriedad, la realización aleatoria de $\mathbf{X}_0$ y el ruido a lo largo del recorrido, y ese promedio la vuelve determinista.

<!--en:3aac8262-->
Nuestro proceso de referencia es el proceso de Ornstein-Uhlenbeck (OU) de la :numref:`sec_mdl-ornstein-uhlenbeck`, $dX = -\theta X\,dt + g\,dW$. Si parte de un punto $X_0 = x_0$, su marginal es el núcleo gaussiano, que escribimos como

<!--en:6649c4d8-->
Tomamos $\theta = 1$ y $g = \sqrt{2}$ en todo el desarrollo, de modo que la varianza se satura en $g^2/(2\theta)=1$ y la distribución estacionaria es $\mathcal{N}(0, 1)$. La deriva desplaza el centro de la nube y el ruido la ensancha; la ecuación de Fokker-Planck convertirá ambas acciones en operadores sobre $p_t$.

<!--en:24fd990a-->
### Marginales simuladas

<!--en:a2355ded-->
En la sección sobre SDE comparamos los momentos de una nube así con el núcleo. Aquí examinamos el histograma completo: $100{,}000$ partículas parten de $x_0 = 2$ y avanzan mediante pasos de Euler-Maruyama de tamaño $\Delta t = 0.002$ (:numref:`sec_mdl-euler-maruyama`), y en $t=0.1$, $0.5$ y $2$ representamos la nube frente a su densidad gaussiana exacta.

<!--en:41271ca0-->
En los tres instantes el histograma se ajusta a su curva. Según la :eqref:`eq_mdl-dyn-ou-marginal`, las curvas tienen media $2e^{-t}$ y desviación estándar $\sqrt{1-e^{-2t}}$; se trazan a partir de la fórmula, no se ajustan a la nube. En $t = 2$ la media sigue siendo $2e^{-2}\approx0.27$, a aproximadamente un cuarto de desviación estándar de la distribución estacionaria $\mathcal{N}(0, 1)$: olvidar el punto de partida lleva tiempo. Esta es una sola ejecución, pero las tres curvas con las que coincide no contienen aleatoriedad. Una segunda ejecución diferiría en cada trayectoria y coincidiría con las mismas curvas. Es hora de encontrar la ecuación que las mueve.

<!--en:44670dc0-->
## La ecuación de Fokker-Planck

<!--en:04849f06-->
Una trayectoria no se puede derivar respecto al tiempo, pero el promedio de una función suave de $\mathbf X_t$ sobre todas las trayectorias sí. Transformar una afirmación sobre promedios en una afirmación sobre la densidad exige trasladar las derivadas de la función a la densidad, y para ello hacen falta tres resultados sobre campos en $\mathbb R^d$.

<!--en:f6675c26-->
### Divergencia, laplaciano e integración por partes

<!--en:da7698ce-->
Los tres se construyen a partir del gradiente de la :numref:`sec_mdl-multivariable_calculus`, y cada uno tiene un significado físico que volveremos a necesitar. Sea $\mathbf{u} : \mathbb{R}^d \to \mathbb{R}^d$ un campo vectorial suave, que imaginamos como la velocidad de un fluido, y $\psi : \mathbb{R}^d \to \mathbb{R}$ un campo escalar suave.

<!--en:c20c886b-->
**Divergencia.** Queremos saber cuánto fluido sale de una caja pequeña por unidad de tiempo. La **divergencia** de $\mathbf u$ es el campo escalar

<!--en:ff5cd6fa-->
Es la tasa neta a la que el fluido abandona una caja infinitesimal alrededor de $\mathbf{x}$, dividida por el volumen de la caja: positiva en una fuente y negativa en un sumidero. Dos campos en el plano ilustran el espectro de comportamientos. El campo expansivo $\mathbf u=(x_1,x_2)$ tiene $\nabla\cdot\mathbf u=1+1=2$, por lo que toda caja de área $A$ pierde fluido a tasa $2A$, esté donde esté. La rotación $\mathbf u=(-x_2,x_1)$ tiene $\nabla\cdot\mathbf u=0+0=0$: el fluido circula y ninguna caja gana ni pierde fluido. Por tanto, una divergencia nula no implica un campo nulo. La :numref:`fig_mdl-dyn-divergence-boxes` comprueba ambas afirmaciones en una misma caja.

<!--en:8596b229-->
![La divergencia como flujo saliente neto en la caja de lado $0.5$ centrada en $(0.6,0.4)$. Cada flecha verde es la componente normal del campo en el punto medio de un lado, dirigida hacia fuera para el flujo saliente y hacia dentro para el entrante. (a) Para $\mathbf u=(x_1,x_2)$, el fluido entra por los lados izquierdo e inferior y sale por el derecho y el superior; el flujo saliente supera al entrante en $2\times$ el área. (b) Para la rotación $\mathbf u=(-x_2,x_1)$, el flujo entrante por los lados derecho e inferior iguala al saliente por los otros dos.](../img/mdl-dyn-divergence-boxes.svg)

<!--en:9ab22b6a-->
Al sumar el flujo saliente de muchas cajas pequeñas, cada cara interior se cancela y solo queda el flujo a través de la frontera exterior. Este es el **teorema de la divergencia**: para una región acotada $\Omega$ con normal unitaria exterior $\mathbf{n}$,

<!--en:dc9fdda4-->
La divergencia total dentro de una región iguala el flujo neto saliente a través de su frontera. En una dimensión es el teorema fundamental del cálculo, $\int_a^b u'(x)\,dx = u(b) - u(a)$. Usamos el teorema sin demostración; se demuestra en cualquier texto de cálculo multivariable.

<!--en:9d08c5cb-->
**Laplaciano.** Queremos medir cómo se compara una función con su entorno. El **laplaciano** es la divergencia del gradiente (delante de una función, $\Delta$ designa este operador y no un incremento como en $\Delta t$),

<!--en:5ef247a9-->
Compara $\psi$ en un punto con su promedio sobre una esfera pequeña de radio $r$ centrada en ese punto: ese promedio es $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, como se demuestra en el ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`. En una dimensión, con $\psi(x)=x^2$, la «esfera» es el par de puntos $x\pm r$, el promedio es $\frac12\big((x-r)^2+(x+r)^2\big)=x^2+r^2$ y $\frac{r^2}{2}\psi''=r^2$, de modo que la fórmula se cumple sin resto (en $x=1$, con $r=0.3$, el promedio es $1.09$). Así, $\Delta \psi > 0$ significa que $\psi$ está por debajo del promedio de su vecindad. Un laplaciano nulo no implica una función constante: $\psi=x_1^2-x_2^2$ tiene $\Delta \psi=2-2=0$ e iguala su promedio sobre cada circunferencia.

<!--en:d5f8ad32-->
**Integración por partes.** Es la versión en dimensión $d$ de la regla unidimensional de la :numref:`subsec_mdl-integration-by-parts` y es la herramienta que traslada una derivada de un factor al otro. Si $\psi$ y $\mathbf{u}$ son suaves y $\psi\,\mathbf u$ decae con suficiente rapidez en el infinito (en esta sección, porque $\psi$ se anula fuera de un conjunto acotado o porque ambos factores tienen colas gaussianas), entonces

<!--en:46d98936-->
La derivada pasa de $\mathbf u$ a $\psi$ y el signo cambia.

<!--en:0929cfd6-->
**Demostración.** La regla del producto da $\nabla \cdot (\psi \mathbf{u}) = \nabla \psi \cdot \mathbf{u} + \psi\, \nabla \cdot \mathbf{u}$. Integramos ambos miembros sobre una bola de radio $R$ y hacemos $R \to \infty$. Por el teorema de la divergencia, el miembro izquierdo es el flujo de $\psi\mathbf{u}$ a través de la esfera de radio $R$, que tiende a cero bajo la hipótesis de decaimiento. $\blacksquare$

<!--en:9df5453d-->
Aplicada dos veces, primero con $\mathbf{u} = \nabla p$ y luego intercambiando los papeles, traslada un laplaciano completo dentro de la integral y los dos signos se cancelan: $\int \psi\, \Delta p = -\int\nabla \psi\cdot\nabla p = \int p\, \Delta \psi$.

<!--en:a6416302-->
### Del lema de Itô a la PDE

<!--en:5d25c5a3-->
Deducimos ahora la ecuación para $p_t$. En todo lo que sigue suponemos que $\mathbf f$ es continuamente diferenciable en $\mathbf x$ y continua en $t$, que $g$ es continua, que $p_t$ es suave y positiva, y que se puede derivar respecto a $t$ bajo el signo integral.

<!--en:00f83b33-->
La idea es observar la nube a través de promedios. Si $\phi$ es una función meseta suave que vale $1$ en una caja pequeña y $0$ fuera de otra ligeramente mayor, entonces $\mathbb{E}[\phi(\mathbf{X}_t)]$ es aproximadamente la probabilidad de esa caja. Saber cómo cambia cada uno de esos promedios con el tiempo determina cómo cambia la densidad. Tomemos, pues, cualquier **función de prueba** suave $\phi : \mathbb{R}^d \to \mathbb{R}$ que se anule fuera de un conjunto acotado.

<!--en:f991ded3-->
El lema de Itô (:numref:`sec_mdl-ito-lemma`) es la regla de la cadena para las trayectorias de una SDE. Para $d\mathbf X=\mathbf f\,dt+\mathbf G\,d\mathbf W$, añade a la regla de la cadena ordinaria el término de segundo orden $\tfrac12\sum_{ij}(\mathbf G\mathbf G^\top)_{ij}\,\partial_i\partial_j\phi$, porque el incremento browniano al cuadrado $(dW)^2$ es del orden de $dt$ en lugar de despreciable. Con $\mathbf{G} = g(t)\, \mathbf I$, ese término es $\tfrac12 g^2$ por el laplaciano de $\phi$:

<!--en:5a8063f0-->
La función cambia según una parte de deriva —la regla de la cadena más la corrección del laplaciano— y una parte de ruido. Tomemos ahora esperanzas. La integral de Itô de $g\nabla\phi$ tiene media cero, porque cada incremento browniano es independiente del integrando al inicio de ese incremento (:numref:`sec_mdl-ito-integral`). La parte de ruido desaparece:

<!--en:c8811a6f-->
El promedio de $\phi$ varía a la tasa promedio que proporcionó el lema de Itô. Ambos miembros son integrales respecto a la densidad marginal. Al escribir $\mathbb{E}[\,\cdot\,] = \int (\cdot)\, p_t(\mathbf{x})\, d\mathbf{x}$ y pasar $d/dt$ bajo la integral, obtenemos

<!--en:890b0a15-->
Las derivadas del miembro derecho aún actúan sobre $\phi$; las trasladamos a $p_t$ mediante la integración por partes (:eqref:`eq_mdl-dyn-integration-by-parts`). Como $\phi$ se anula fuera de un conjunto acotado, no aparecen términos de frontera ni hace falta suponer decaimiento alguno para $p_t$. El término de deriva requiere un paso, con $\psi=\phi$ y $\mathbf u=\mathbf fp_t$; el de difusión requiere dos y sus signos se cancelan:

<!--en:e9bb5405-->
Al sustituir ambos se obtiene una sola integral con $\phi$:

<!--en:bcd9e346-->
Esto se cumple para toda función de prueba $\phi$. La expresión entre paréntesis es continua, y una función continua cuya integral con cualquier función meseta sea cero es nula (una función meseta situada donde es positiva daría una integral positiva). Por tanto, el paréntesis se anula punto a punto y $p_t$ satisface la **ecuación de Fokker-Planck**, también llamada *ecuación de Kolmogorov hacia adelante*:

<!--en:438eb6f8-->
El primer término corresponde a la contribución de la deriva y el segundo, a la del ruido. Para un ruido matricial $\mathbf G\,d\mathbf W$, el segundo término pasa a ser $\tfrac12\sum_{ij}\partial_i\partial_j(a_{ij}p_t)$ con $\mathbf a=\mathbf G\mathbf G^\top$; en el ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise` se analiza qué cambia. :citet:`Risken.1996` recopila las numerosas variantes de esta ecuación utilizadas en física.

<!--en:b359bd42-->
La deducción solo demuestra una implicación: la marginal de la SDE satisface la ecuación. Más adelante necesitaremos el recíproco, es decir, que una solución que parte de $p_0$ *es* la marginal, y para ello la ecuación debe admitir una única solución. Así ocurre bajo condiciones suaves que cumplen todas las derivas que empleamos: $g>0$ y una deriva que sea de Lipschitz en $\mathbf x$ de manera uniforme en $t$, es decir, con una pendiente en $\mathbf x$ acotada por una misma constante para todo $t$. Entre las densidades de probabilidad con una distribución inicial dada, la solución es entonces única (:citet:`Bogachev.Krylov.Rockner.ea.2015` ofrecen enunciados precisos). Usaremos esta unicidad sin demostración y lo indicaremos cuando recurramos a ella.

<!--en:98c1c432-->
### La ecuación del calor y los dos términos

<!--en:4ee8c4fe-->
Si anulamos la deriva, la ecuación de Fokker-Planck se reduce a la **ecuación del calor**,

<!--en:d1b88882-->
La densidad aumenta allí donde está por debajo del promedio de su vecindad. Antes de cualquier enunciado general, lo comprobamos en un punto. Tomemos $g=1$, $d=1$ y $p_t=\mathcal N(0,t)$, la distribución del movimiento browniano iniciado en $0$. Con $p=e^{-x^2/(2t)}/\sqrt{2\pi t}$, la derivación directa da $\partial_tp=p\,\big(\tfrac{x^2}{2t^2}-\tfrac1{2t}\big)$ y $\partial_{xx}p=p\,\big(\tfrac{x^2}{t^2}-\tfrac1t\big)$. En $x=0$, $t=1$: $p=0.399$, $\partial_tp=-0.1995$ y $\tfrac12\partial_{xx}p=-0.1995$. El pico desciende exactamente a la tasa que predice el laplaciano.

<!--en:b30f59aa-->
Más en general, una gaussiana $\mathcal N(\mathbf m,v_t\mathbf I)$ satisface la ecuación del calor cuando su varianza crece como $v_t=v_0+g^2t$ si $g$ es constante, o como $v_t=v_0+\int_0^tg(\tau)^2\,d\tau$ cuando $g$ varía con el tiempo. Esta es la ley $\textrm{Var}(W_t)=t$ del movimiento browniano. El ruido por sí solo forma la familia de *explosión de varianza* (en inglés, variance-exploding) de la :numref:`sec_mdl-why-randomness`, que los modelos de difusión emplean con un $g(t)$ creciente.

<!--en:2959e017-->
Leamos ahora los dos términos de la :eqref:`eq_mdl-dyn-fokker-planck`. El primero, $-\nabla \cdot (\mathbf{f} p)$, es la *advección*: reduce la densidad allí donde la deriva extrae de una caja pequeña más masa de la que introduce. El segundo, $\tfrac12 g^2 \Delta p$, es la *difusión*: eleva la densidad donde está por debajo del promedio de su vecindad y la rebaja donde está por encima. Es la corrección $(dW)^2 = dt$ de Itô vista en la densidad.

<!--en:8212a5d8-->
### Soluciones gaussianas de la ecuación de OU

<!--en:d37b718d-->
Para el proceso de OU conocemos la respuesta en forma cerrada, lo que permite poner a prueba la ecuación sobre toda una familia de soluciones. Con $f(x) = -\theta x$ en una dimensión, la :eqref:`eq_mdl-dyn-fokker-planck` toma la forma

<!--en:9f2dd602-->
La incógnita de una ecuación diferencial parcial es toda una función, y rara vez se encuentra a mano. Aquí tenemos suerte: para una gaussiana, la ecuación se reduce a dos ecuaciones diferenciales ordinarias, una para la media y otra para la varianza.

<!--en:cf23432a-->
**Proposición (soluciones gaussianas de la ecuación de OU).** *Sea $p(x, t) = \mathcal{N}(x; m(t), v(t))$ una densidad gaussiana con media diferenciable $m(t)$ y varianza $v(t) > 0$. Entonces $p$ satisface la ecuación de Fokker-Planck del proceso de OU si y solo si*

<!--en:4ad842c0-->
**Demostración.** Para una gaussiana, $\partial_x p = -\frac{x - m}{v}\, p$. La derivación directa convierte cada miembro de la PDE en $p$ multiplicado por un polinomio cuadrático en $(x - m)$:

<!--en:5e319ad4-->
mientras que, al escribir $x = (x - m) + m$ en el término de deriva,

<!--en:4996f511-->
Las funciones $1, (x - m), (x - m)^2$ son linealmente independientes, de modo que ambos miembros coinciden para todo $x$ solo si coinciden los coeficientes: $\dot{m} = -\theta m$ del término lineal y $\dot{v} = g^2 - 2\theta v$ del término cuadrático (el término constante repite esta última ecuación). $\blacksquare$

<!--en:95cbf5a7-->
La media decae y la varianza se relaja hacia $g^2/(2\theta)$. Al resolver las dos ODE desde $m(0)=m_0$ y $v(0)=v_0$ se obtiene

<!--en:751a0016-->
Para un inicio puntual, $v_0=0$, esta expresión coincide con el núcleo de la :eqref:`eq_mdl-dyn-ou-marginal` en todo $t>0$, por lo que la densidad de transición de la :numref:`sec_mdl-ornstein-uhlenbeck` satisface la ecuación de Fokker-Planck.

<!--en:2db35c03-->
El punto fijo $\dot m = \dot v = 0$ es $m = 0$, $v = g^2/(2\theta)$: la gaussiana estacionaria es el estado estacionario $\partial_t p = 0$ de la PDE (en el ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density` se deduce sin suponer una forma gaussiana). Al tomar $\theta = 0$ se recupera la relación $\dot v = g^2$ de la ecuación del calor.

<!--en:28a8b1f4-->
Esta suerte tiene una causa y un límite. La deriva es lineal, de modo que una gaussiana sigue siendo gaussiana y sus dos primeros momentos forman un sistema cerrado. Para la deriva de doble pozo $f(x)=x-x^3$ del mismo ejercicio, la ecuación para $\mathbb{E}[X^2]$ contiene $\mathbb{E}[X^4]$, la de $\mathbb{E}[X^4]$ contiene $\mathbb{E}[X^6]$, y la cadena nunca se cierra.

<!--en:2dfe2d3a-->
### Linealidad y mezclas

<!--en:c6f01e8a-->
Los datos reales tampoco son gaussianos, así que necesitamos una densidad con más estructura que aún podamos seguir en forma cerrada. Con una deriva lineal, una mezcla gaussiana cumple ese papel. Nuestra densidad de «datos» de referencia es

<!--en:c2cc3da6-->
dos modas bien separadas de desviación estándar $0.5$. Una muestra de $p_0$ elige primero una componente $\mathcal N(\mu_k,v_k)$ y luego un punto de ella. Según el núcleo de la :eqref:`eq_mdl-dyn-ou-marginal`, $X_t$ es $\alpha_tX_0$ más una variable independiente $\mathcal N(0,\sigma_t^2)$. Dada la componente, es por tanto la suma de dos gaussianas independientes, con media $\alpha_t\mu_k$ y varianza $\alpha_t^2v_k+\sigma_t^2$; al promediar sobre la componente se obtiene la marginal: la mezcla de las componentes evolucionadas. Con $\theta=1$ y $g=\sqrt2$, resulta la mezcla de $\mathcal N\big(\pm2e^{-t},\,1-0.75\,e^{-2t}\big)$, en forma cerrada en todo instante.

<!--en:ee4190d7-->
El mismo hecho se desprende directamente de la ecuación de Fokker-Planck, que es lineal en $p$. Una mezcla $w_1p^{(1)}_t+w_2p^{(2)}_t$ de soluciones es por tanto también solución y, por la unicidad enunciada después de la :eqref:`eq_mdl-dyn-fokker-planck`, es la marginal correspondiente a la distribución inicial mixta. Bajo el proceso de OU, cada componente gaussiana sigue por separado las ODE de los momentos (:eqref:`eq_mdl-dyn-moment-odes`).

<!--en:884adef6-->
Todos los experimentos a partir de aquí utilizan esta marginal, así que la definimos una sola vez junto con su función de distribución acumulada (CDF) y un muestreador. Los parámetros son argumentos explícitos para que puedan modificarse en los ejercicios.

<!--en:37e79d75-->
Con la forma cerrada ya implementada en código, podemos introducirla directamente en la PDE. Evaluamos ambos miembros en una cuadrícula en $t=0.25$, $1$ y $3$, con $\partial_t$ mediante una diferencia centrada en el tiempo y las derivadas respecto a $x$ mediante `np.gradient`. Las diferencias finitas dejan un residuo incluso para una solución exacta, por lo que la celda utiliza dos cuadrículas, la segunda el doble de fina: el error de truncamiento de estos esquemas de segundo orden debe reducirse en un factor de cuatro.

<!--en:edc9233c-->
El residuo está entre tres y cinco órdenes de magnitud por debajo de $\partial_tp$ en cada instante ($4\times10^{-6}$ frente a $0.44$ en $t=0.25$; en $t=3$ la densidad apenas se mueve y $10^{-6}$ se compara con $3\times10^{-3}$), y la cuadrícula más fina lo divide por cuatro en los tres instantes. Lo que queda es error de truncamiento. El razonamiento no necesitaba este cálculo; la celda sirve para descartar cualquier error en el código del que dependen todos los experimentos posteriores.

<!--en:132c8017-->
## La función score

<!--en:5e1bb060-->
El término de suavizado de la ecuación de Fokker-Planck resultará ser
transporte disfrazado, y la velocidad de ese transporte se construye a partir
de un único campo: el gradiente de $\log p_t$. La identidad
$\nabla p=p\,\nabla\log p$ lo introduce dentro del laplaciano
(:numref:`sec_mdl-continuity-equation`). Todas las construcciones a partir de
ahí necesitan este campo, así que lo examinamos primero, tomando la mezcla como
ejemplo principal.

<!--en:1479a3a8-->
### Definición y geometría

<!--en:f3caede8-->
La pregunta es qué dirección, desde un punto $\mathbf x$, conduce más
rápidamente hacia puntos más probables. El **score** de una densidad $p_t$
responde a ella:

<!--en:3709530f-->
El score es un campo vectorial sobre el espacio de datos que apunta cuesta
arriba en la log-densidad. El gradiente se toma respecto a la entrada
$\mathbf{x}$, no respecto a los parámetros de un modelo; en la
:numref:`sec_mdl-fisher-divergence` introdujimos este score respecto a los
datos y lo contrastamos con el score respecto a los parámetros de la máxima
verosimilitud.

<!--en:ca846ffe-->
La longitud de $\mathbf s_t$ es la tasa a la que crece $\log p_t$, es decir,
$\|\nabla p_t\|/p_t$. Por tanto, es grande donde la densidad es pequeña pero
varía, en las colas y en los valles entre modas, y no donde la densidad es
grande. El score se anula en los puntos críticos de $p_t$: modas, mínimos y
puntos de silla, que su derivada permite distinguir.

<!--en:25857132-->
Consideremos primero una gaussiana. Para
$p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf I)$, la
log-densidad es $-\|\mathbf{x} - \boldsymbol{\mu}\|^2 / (2v) + \textrm{const}$,
de modo que

<!--en:e101fcf5-->
Este es el resorte lineal de la :numref:`sec_mdl-fisher-divergence`: atrae
hacia la media y es más rígido cuanto menor es la varianza. Con $\mu=0$,
$v=0.25$ y $x=1$ vale $-4$, cuatro veces la atracción con varianza unitaria.
Para una covarianza general, el resorte es
$-\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu})$. La
:numref:`fig_mdl-dyn-score-field` muestra el campo de score de una densidad
bimodal en dos dimensiones.

<!--en:106c121a-->
![El score $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$ de una mezcla gaussiana de dos componentes, representado sobre las curvas de nivel de la densidad. Las flechas apuntan cuesta arriba y se anulan en los puntos críticos; los puntos naranjas marcan las dos modas, y el punto de simetría entre ellas es otro cero, con distinta curvatura. Las flechas tienen la longitud real $\|\nabla p\|/p$, acotada a $4$ en las colas lejanas, donde crece sin límite; son cortas cerca de las modas y del punto de silla.](../img/mdl-dyn-score-field.svg)

<!--en:7e1f7b00-->
### El score de una mezcla gaussiana

<!--en:1b9bcac3-->
Nuestra densidad de datos es una mezcla, así que necesitamos su score en una
forma que podamos evaluar e interpretar. Para $p(x) = \sum_k w_k\, N_k(x)$ con
pesos $w_k$ y componentes $N_k(x)=\mathcal{N}(x; \mu_k, v_k)$, derivamos
$\log p$ directamente:

<!--en:21d566ba-->
El score de la mezcla es un promedio ponderado de los resortes de cada
componente. El peso $r_k(x)$ es la *responsabilidad* de la componente $k$, es
decir, la probabilidad a posteriori de que un punto en $x$ provenga de ella,
como en la :numref:`sec_mdl-fisher-divergence`. Para dos componentes con pesos
iguales, medias $\pm\mu$ y una varianza común $v_0$, las responsabilidades se
reducen a una función logística de $x$ y el score adopta la forma cerrada

<!--en:d031ed00-->
Cerca de cada moda $\tanh \to \pm 1$ y el score coincide con el resorte local
$-(x \mp \mu)/v_0$. Para la mezcla de referencia, con $\mu=2$ y $v_0=0.25$,
resulta $s_0(x)=8\tanh(8x)-4x$. En $x = 0$ el score se anula, lo que da el
tercer punto crítico, y crece desde cero con pendiente

<!--en:3abfdc56-->
Una pendiente positiva indica que $x=0$ es un mínimo de la densidad, un
repulsor del flujo cuesta arriba $\dot x=s_0(x)$. La mezcla tiene dos modas
exactamente cuando $\mu^2>v_0$; para $\mu^2\le v_0$ se fusionan en una sola
(ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`).

<!--en:636765c7-->
En el código usamos la fórmula general de la :eqref:`eq_mdl-dyn-mixture-score`,
con una función softmax numéricamente estable para las responsabilidades,
porque los experimentos posteriores necesitan el score de $p_t$ en todo
instante. La forma con tangente hiperbólica, los ceros y la pendiente $60$
sirven para verificar la implementación.

<!--en:79b9e352-->
Las comprobaciones se cumplen: ambas fórmulas coinciden hasta la precisión de
máquina, y los ceros y la pendiente están donde los calculamos. Lo que añade la
gráfica es dónde el score es grande: en el valle entre las modas, donde la
densidad es casi nula pero su logaritmo sube de forma pronunciada hacia
cualquiera de las dos modas, y en las colas.

<!--en:c59094b0-->
## La ecuación de continuidad y la ODE de flujo de probabilidad

<!--en:b301868d-->
La ecuación de Fokker-Planck describe partículas que se mueven al azar. ¿Qué
ley rige a las partículas que se mueven de forma determinista? Resulta que
ambas leyes coinciden una vez que el ruido se escribe como una velocidad.

<!--en:5434c366-->
### Conservación de la probabilidad

<!--en:d5af3bd9-->
Olvidemos el ruido por un momento. Supongamos que cada partícula sigue un campo
de velocidades, $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$. ¿Qué PDE
obedece su densidad $q_t$? La probabilidad ni se crea ni se destruye, de modo
que la masa dentro de una región fija $\Omega$ solo puede cambiar al fluir a
través de su frontera. Las partículas cruzan una pequeña porción de la frontera
a una tasa igual al producto de la densidad por la velocidad. Llamamos a esta
densidad de flujo la **corriente de probabilidad**, $\mathbf j=q\,\mathbf u$:
en cada punto indica la tasa, por unidad de área, a la que la probabilidad
cruza una superficie situada allí. El balance de masa de la región es

<!--en:1d6af6d8-->
donde el teorema de la divergencia de la :eqref:`eq_mdl-dyn-divergence-theorem`
convirtió el flujo a través de la frontera en una integral de volumen. La masa
interior cambia a una tasa igual a menos el flujo saliente neto. Como $\Omega$
es arbitraria, los integrandos coinciden punto a punto, lo que da la **ecuación
de continuidad**:

<!--en:13d525ca-->
La densidad en un punto disminuye a la tasa a la que diverge la corriente en
ese punto. En una dimensión, el balance se escribe
$\partial_t \int_a^b q\,dx = j(a) - j(b)$: lo que entra en $a$ menos lo que
sale en $b$. La :numref:`fig_mdl-dyn-fokker-planck-flux` lo ilustra.

<!--en:fd321551-->
![La ecuación de continuidad como balance de flujo. Aquí la velocidad es una deriva constante $f$ y la densidad se denota $p$: $f$ arrastra la densidad $p(x)$ (azul), lo que produce la corriente de probabilidad $j(x)=f\,p(x)$. En la ventana de $a$ a $b$, situada en el flanco derecho de la campana, la masa interior (naranja) crece a la tasa $j(a)-j(b)$, el flujo entrante neto: entra más corriente en $a$ de la que sale en $b$ porque la densidad es mayor en $a$.](../img/mdl-dyn-fokker-planck-flux.svg)

<!--en:1c5e2f77-->
El balance también indica qué ocurre en los bordes del dominio. En todo
$\mathbb R^d$ suponemos que la corriente decae en el infinito. Para la ecuación
de Fokker-Planck esto significa que $\mathbf fp_t$ y $\nabla p_t$ decaen, algo
que las colas gaussianas garantizan aunque la deriva OU crezca linealmente. Al
integrar la :eqref:`eq_mdl-dyn-continuity` sobre $\mathbb{R}^d$ obtenemos
entonces $\frac{d}{dt}\int q_t = 0$: la probabilidad total se conserva. En un
dominio acotado, una frontera *reflectante* impone $\mathbf j\cdot\mathbf n=0$,
por lo que la masa también se conserva allí, mientras que una frontera
*absorbente* impone $q=0$ y la masa puede salir.

<!--en:77fd497c-->
Dos casos sencillos muestran la ecuación en acción en una dimensión. Para una
traslación, $u=c$, la ecuación es $\partial_tq+c\,\partial_xq=0$, cuya solución
es $q_t(x)=q_0(x-ct)$: el perfil se desliza sin cambiar de forma. Para una
contracción, $u=-x$, cada partícula se mueve según $x(t)=x(0)e^{-t}$, la nube
se encoge en un factor $e^{-t}$ y, como la masa de cada intervalo se conserva,
la densidad transportada a lo largo de cada trayectoria aumenta en un factor
$e^{t}$.

<!--en:3112051c-->
La contracción sugiere una regla general para la densidad que percibe una
partícula en movimiento. Al desarrollar la divergencia con la regla del
producto,

<!--en:858624cb-->
la ecuación de continuidad queda
$\partial_tq+\mathbf u\cdot\nabla q=-q\,\nabla\cdot\mathbf u$. El lado
izquierdo es la tasa de cambio de $q$ a lo largo de una trayectoria
$\mathbf x(t)$ de $\dot{\mathbf x}=\mathbf u$, por la regla de la cadena. Al
dividir por $q$,

<!--en:328ec41f-->
A lo largo de una trayectoria, la log-densidad disminuye a la tasa de la
expansión local. Para la contracción, $\nabla\cdot u=-1$ y la log-densidad
crece a tasa $1$, como calculamos arriba. Las trayectorias de
$\dot{\mathbf x}=\mathbf u$ se llaman las **características** de la ecuación de
continuidad. Esta regla es el cambio de variables instantáneo de la
:numref:`sec_mdl-continuous-normalizing-flows`, demostrado allí a lo largo de
trayectorias.

<!--en:e3734599-->
### La difusión como transporte

<!--en:c3ae7de3-->
La ecuación de Fokker-Planck (:eqref:`eq_mdl-dyn-fokker-planck`) todavía no es
una ecuación de continuidad: junto al término de transporte
$-\nabla \cdot (\mathbf{f} p)$ tiene un laplaciano. La regla de la cadena
convierte el laplaciano en un término de transporte. Es un cálculo de una sola
línea, y el más trascendente de la sección. Dondequiera que $p > 0$,

<!--en:24bf620d-->
que es la derivada de $\log p$ escrita al revés y, por tanto,

<!--en:432932dd-->
El término de difusión es la divergencia de una corriente, igual a la densidad
multiplicada por $+\tfrac12 g^2\nabla\log p$. Al pasarlo al lado izquierdo de
una ecuación de continuidad aparece con signo menos, como una velocidad
$-\tfrac12 g^2\nabla\log p$.

<!--en:4bc28830-->
**Proposición (Fokker-Planck es una ecuación de continuidad).** *Dondequiera
que $p_t > 0$, la ecuación de Fokker-Planck
(:eqref:`eq_mdl-dyn-fokker-planck`) es equivalente a*

<!--en:f59a5933-->
**Demostración.** Sustituimos la :eqref:`eq_mdl-dyn-diffusion-as-transport` en
la :eqref:`eq_mdl-dyn-fokker-planck` y combinamos las dos divergencias:

<!--en:4e081798-->
En el plano de las densidades, la SDE mueve la probabilidad como si cada
partícula siguiera la velocidad $\mathbf u_t$: la deriva más un empuje en
sentido contrario al gradiente de la log-densidad. La corriente correspondiente
es

<!--en:a3744fe6-->
La ecuación del calor muestra qué aspecto tiene esta velocidad. Tomemos
$\mathbf f=0$ y $p_t=\mathcal N(0,v_t)$ en una dimensión con $v_t=v_0+g^2t$. El
score es $-x/v_t$, de modo que

<!--en:8dcf4565-->
La velocidad apunta hacia afuera desde el centro, es proporcional a la
distancia a este y se debilita a medida que la densidad se ensancha. La ODE
$\dot x=g^2x/(2v_t)$ es separable:
$\frac{d}{dt}\log x=\frac{g^2}{2v_t}=\frac12\frac{d}{dt}\log v_t$, por lo que

<!--en:d862a973-->
Cada partícula se estira en el mismo factor, y una gaussiana estirada por
$\sqrt{v_t/v_0}$ tiene varianza $v_t$, la misma varianza que produce el
movimiento browniano. Con $v_0=g=1$ y $t=3$, cada partícula duplica su
distancia al centro. En cambio, una partícula browniana que parte de $x=1$
acaba en $1$ más una realización aleatoria de desviación estándar
$\sqrt3\approx1.73$. Ambos procesos coinciden en el histograma en todo
instante, pero mueven las partículas individuales de forma distinta
(:numref:`fig_mdl-dyn-diffusion-outward-flow`).

<!--en:b52985ed-->
![La ecuación del calor $\partial_tp=\frac12\partial_{xx}p$ desde $p_0=\mathcal N(0,1)$, resuelta como un flujo. (a) La densidad en $t=0$ y en $t=3$, con la velocidad $u_0(x)=x/2$ representada como flechas sobre el eje: hacia afuera y proporcional a la distancia. La partícula en $x=1$ se desplaza hasta $x=2$ en $t=3$, y la densidad que transporta se reduce a la mitad. (b) Trayectorias del flujo $x(0)\sqrt{1+t}$, suaves y sin cruces, frente a tres trayectorias brownianas desde $x=1$ y su envolvente de una desviación estándar $1\pm\sqrt t$.](../img/mdl-dyn-diffusion-outward-flow.svg)

<!--en:3f0d4629-->
Esta construcción tiene un límite. Cuando $v_0\to0$, la velocidad en tiempos
pequeños es $g^2x/(2g^2t)=x/(2t)$, que no está acotada cuando $t\to0$. Un flujo
determinista solo puede dispersar una masa puntual en una gaussiana mediante un
campo que diverge al inicio, porque un flujo lipschitziano lleva un punto a un
único punto.

<!--en:03838ec2-->
La siguiente celda ejecuta este ejemplo. A partir de una muestra de
$20{,}000$ puntos de $\mathcal N(0,1)$, forma una nube browniana en $t=3$ (al
sumar un incremento independiente $\mathcal N(0,3)$) y una nube de flujo al
integrar $\dot x=x/(2(1+t))$ con el método de Heun
(:numref:`sec_mdl-euler-runge-kutta`). Imprime ambas desviaciones estándar y
cuánto se aparta la nube de flujo de la muestra inicial duplicada.

<!--en:2bae5f92-->
Ambas nubes tienen desviación estándar $2.00$ salvo un error de muestreo del
orden de $0.01$, y la aplicación de flujo coincide con $x\mapsto2x$ salvo un
error del método de Heun inferior a $10^{-5}$. Impulsos aleatorios y un
estiramiento determinista han producido el mismo histograma.

<!--en:d7a1b7fe-->
### La ODE de flujo de probabilidad

<!--en:4cdcd580-->
La ecuación del calor fue solo un ejemplo. La proposición anterior indica que
la misma construcción funciona para toda SDE de nuestra forma: seguir la
velocidad $\mathbf u_t$ da una ODE,

<!--en:ab8dde3c-->
la **ODE de flujo de probabilidad** :cite:`song2021score`. La proposición
siguiente es el primero de los dos resultados que los modelos generativos toman
de esta sección.

<!--en:bcbf2838-->
**Proposición (el gemelo determinista).** *Sea $p_t$ la densidad marginal de
$d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$, con $\mathbf{X}_0 \sim p_0$,
supuesta suave y positiva, de modo que resuelve la ecuación de Fokker-Planck.
Supongamos que $\mathbf u_t$ es continua en $t$, continuamente diferenciable en
$\mathbf x$ y lipschitziana en $\mathbf x$ con una constante independiente de
$t$. Sea $\mathbf{x}(t)$ la solución de la :eqref:`eq_mdl-dyn-pf-ode` con
$\mathbf{x}(0) \sim p_0$. Entonces $\mathbf{x}(t) \sim p_t$ para todo $t$: la
ODE y la SDE comparten todas las marginales temporales.*

<!--en:fa7688b1-->
**Demostración.** Por el teorema de existencia y unicidad de la
:numref:`sec_mdl-ode-existence-uniqueness`, un campo lipschitziano con
constante independiente de $t$ tiene exactamente una trayectoria que pasa por
cada punto, hacia adelante y hacia atrás, por lo que su aplicación en el
instante $t$ es una biyección de $\mathbb R^d$. Sea $q_t$ la densidad del
estado de la ODE. Aquí no hay circularidad: el campo $\mathbf{u}_t$ se
construye a partir de $p$, no de $q$, así que es una velocidad conocida y $q_t$
obedece la ecuación de continuidad
$\partial_t q + \nabla \cdot (q \mathbf{u}_t)=0$. Por la proposición anterior,
$p_t$ resuelve la misma ecuación, y ambas parten de $q_0 = p_0$. La deducción
de la regla de la log-densidad de la :eqref:`eq_mdl-dyn-log-density-rule` solo
utilizó esta PDE, de modo que a lo largo de cada característica $\log q_t$ y
$\log p_t$ varían a la misma tasa $-\nabla\cdot\mathbf u_t$ y parten iguales.
Como las características alcanzan todo punto, $q_t = p_t$ en todas partes.
$\blacksquare$

<!--en:52f109a3-->
La hipótesis de Lipschitz se cumple para la deriva OU y para el score de una
gaussiana o de una mezcla gaussiana con varianzas positivas en sus componentes,
cuya pendiente está acotada para $t$ en $[0,T]$.

<!--en:1dc37f5b-->
Las marginales coinciden; las trayectorias, no. Una trayectoria de la SDE es
irregular y cruza otras trayectorias. Una trayectoria de la ODE es suave, y dos
trayectorias nunca se encuentran en el mismo punto en el mismo instante, por
unicidad (panel (b) de la :numref:`fig_mdl-dyn-diffusion-outward-flow`).

<!--en:02bb7aee-->
La ODE también proporciona una verosimilitud. Al integrar la regla de la
log-densidad de la :eqref:`eq_mdl-dyn-log-density-rule` con $q_t=p_t$ a lo
largo de una trayectoria de $0$ a $T$ obtenemos

<!--en:ad9a3717-->
La log-densidad de un punto de datos es la log-densidad de su imagen en el
instante $T$, que es casi gaussiana y fácil de evaluar, más la expansión
acumulada por el camino. Con un score aprendido en lugar del exacto, esto es,
salvo el error del solucionador, la log-densidad del *modelo* definido por ese
campo :cite:`song2021score`. Es una de las dos cifras con las que se presenta
la verosimilitud de un modelo de difusión; la otra es una cota variacional
(:numref:`sec_diffusion-design-space`).

<!--en:5c5184eb-->
### Comparación de las marginales de la SDE y la ODE

<!--en:b1e8732b-->
El flujo del calor era un estiramiento de una sola gaussiana. En la mezcla la
proposición tiene más trabajo: la densidad cambia de forma, de dos modas a una,
y el proceso irregular y el suave deben seguir coincidiendo en ella en todo
instante. A partir de una única muestra de $p_0$ lanzamos dos nubes de
$20{,}000$ partículas: una sigue la SDE con pasos del método de Euler-Maruyama
y la otra la ODE de flujo de probabilidad con pasos de Heun y el score exacto.
Como referencia calculamos la distancia de Kolmogorov-Smirnov de una muestra
de cada nube a la función de distribución acumulada (CDF) exacta de $p_t$, es
decir, la mayor diferencia entre la CDF empírica y la exacta. Para una muestra
exacta de tamaño $n$, esta distancia supera $1.36/\sqrt n$ solo el $5\%$ de las
veces. Antes de mirar la salida, adivine en cuál de las dos nubes cambia más la
distancia de una instantánea a la siguiente.

<!--en:ea80f902-->
En la mayoría de las ejecuciones, ambas nubes permanecen dentro de la banda de
$0.0096$ en los tres instantes, con distancias de entre aproximadamente $0.003$
y $0.01$. Un valor ligeramente por encima de la banda no es motivo de alarma:
la banda es un umbral del $5\%$, y una muestra exacta lo supera una de cada
veinte veces. En $t=0.25$ la marginal sigue siendo bimodal y ambos histogramas
reproducen sus dos modas; en $t=1$ ya tiene una sola moda (el instante de
fusión es $0.78$, ejercicio
:exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`).

<!--en:a737b9c2-->
Ahora la respuesta. La distancia de la ODE es la misma en los tres instantes,
hasta el último dígito impreso. Una aplicación estrictamente creciente que lleva
$p_0$ a $p_t$ transporta consigo la CDF empírica de la muestra, por lo que la
nube de la ODE conserva la distancia que tenía su muestra inicial y solo añade
el error del solucionador. La nube de la SDE se vuelve a sortear por efecto del
ruido en cada paso, y su distancia fluctúa.

<!--en:3a916e91-->
## Inversión temporal

<!--en:72df63eb-->
La SDE hacia adelante transforma los datos en ruido. Para generar datos necesitamos recorrer el proceso hacia atrás, del ruido a los datos. Esto puede parecer imposible: la ecuación del calor no puede resolverse hacia atrás a partir de una densidad final arbitraria, porque el suavizado destruye detalles que nada puede restituir. No la resolvemos hacia atrás. La familia hacia adelante $p_t$ ya viene dada, y solo buscamos un proceso que la recorra en orden inverso (:numref:`fig_mdl-dyn-forward-reverse`); su deriva contendrá $\nabla\log p_t$, que conserva los detalles destruidos. La ODE de flujo de probabilidad es uno de estos procesos cuando se integra hacia atrás. Para la SDE la respuesta es menos evidente: el proceso hacia atrás vuelve a ser una difusión, y su deriva lleva el doble de la corrección de score de la ODE.

<!--en:5d32bcbb-->
![Marginales hacia adelante de la mezcla de ejemplo $p_0=\frac12\mathcal N(-2,0.25)+\frac12\mathcal N(2,0.25)$ bajo el proceso OU con $\theta=1$ y $g=\sqrt2$, exactas en todo instante. Los procesos inversos de esta sección recorren las mismas marginales de derecha a izquierda. La meseta en $t\approx0.78$ indica el instante en que se fusionan las dos modas.](../img/mdl-dyn-forward-reverse.svg)

<!--en:422b0f12-->
### Regla de Bayes en un paso infinitesimal

<!--en:ce5f1f52-->
Para invertir un paso pequeño, aplicamos la regla de Bayes y nos preguntamos de dónde provino una partícula. En un intervalo breve $\tau$, el paso hacia adelante es la distribución gaussiana de Euler-Maruyama (:numref:`sec_mdl-euler-maruyama`):

<!--en:d5d184dc-->
Condicionemos ahora en el punto final $\mathbf{x}_{t+\tau} = \mathbf{y}$. La regla de Bayes expresa los puntos de partida probables como el núcleo de transición hacia adelante reponderado por la marginal en el instante $t$:

<!--en:c7687878-->
Un punto de partida es probable si pudo haber alcanzado $\mathbf y$ y si ya era probable al principio. Tomemos logaritmos y desarrollemos $\log p_t(\mathbf{x})$ alrededor del punto final: $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y}) \cdot \nabla \log p_t(\mathbf{y})$. El paso $\mathbf x-\mathbf y$ es de orden $\sqrt{\tau}$, de modo que el término cuadrático despreciado es de orden $\tau$ y solo modifica la distribución a posteriori a un orden superior. Al mismo orden podemos evaluar $\mathbf f$ en $\mathbf y$ en lugar de en $\mathbf x$, ya que $\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)$ es de orden $\sqrt\tau$ y va multiplicado por $\tau$. Al sumar un término lineal al exponente de una gaussiana, la media se desplaza en el producto de la varianza por la pendiente, mientras que la varianza permanece invariable (basta con completar el cuadrado). El exponente es $-\|\mathbf{x} - (\mathbf{y} - \mathbf{f}(\mathbf y,t)\,\tau)\|^2 / (2 g^2 \tau)$, la varianza es $g^2\tau$ y la pendiente es $\nabla \log p_t(\mathbf{y})$:

<!--en:708e3d72-->
Un paso hacia atrás es un impulso gaussiano con la misma varianza $g^2\tau$, cuya deriva es la deriva hacia adelante corregida por el factor completo $g^2$ multiplicado por el score. La marginal $p_t$ actúa como una distribución a priori que desvía el paso invertido hacia donde se encontraba la densidad de los datos.

<!--en:b2871f17-->
### La SDE inversa en el tiempo

<!--en:87065731-->
El cálculo en un solo paso es una heurística: desarrolla a primer orden y parte de un núcleo aproximado. :citet:`Anderson.1982` demostró que ofrece la respuesta exacta para todo el proceso. Enunciamos su teorema sin demostración: la inversión temporal de la difusión $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ es la **ecuación diferencial estocástica inversa en el tiempo** (en inglés, reverse-time SDE)

<!--en:c01c2576-->
integrada desde $t = T$ hasta $t = 0$. Aquí $\bar{\mathbf{W}}$ es un movimiento browniano que avanza hacia atrás en el tiempo; en una simulación equivale a un incremento gaussiano independiente en cada paso hacia atrás. Si parte de $\mathbf{X}_T \sim p_T$, el proceso tiene marginal $p_t$ en cada instante intermedio y en $t=0$ produce la densidad de los datos. El teorema caracteriza el proceso invertido en su totalidad; a continuación demostramos únicamente la afirmación sobre las marginales, que es la parte necesaria para el muestreo.

<!--en:c3b9e5aa-->
Leída en forma de pasos, la ecuación anterior reproduce el cálculo de la subsección previa. Ir de $t+\tau$ a $t$ corresponde a un paso $dt=-\tau$, por lo que la partícula se desplaza en $-[\mathbf f-g^2\nabla\log p_t]\,\tau$ más un impulso de varianza $g^2\tau$, lo que coincide con la gaussiana de la :eqref:`eq_mdl-dyn-reverse-step`. Resulta más cómodo calcular con un reloj que avance hacia adelante. En el **reloj invertido** $\bar t=T-t$, el mismo proceso es una SDE ordinaria con deriva $-\mathbf f+g^2\,\nabla\log p_t$ y ruido $g$: la deriva cambia de signo con el sentido del tiempo, mientras que al ruido no le afecta.

<!--en:8bee5a33-->
El caso más sencillo se puede comprobar a mano. Tomemos el proceso OU en régimen estacionario, $p_t=\mathcal N(0,1)$ para todo $t$, con $\theta=1$, $g=\sqrt2$ y score $-x$. La velocidad de flujo de probabilidad es $-x-\tfrac12\cdot2\cdot(-x)=0$: las partículas de la ODE no se mueven, así que la nube permanece en $\mathcal N(0,1)$. En el reloj invertido, la SDE inversa tiene deriva $-f+g^2s_t=x-2x=-x$ y ruido $\sqrt2$, es decir, el mismo proceso OU. El proceso OU estacionario es su propio inverso.

<!--en:7a1b6361-->
Con $\tfrac12g^2$ en lugar de $g^2$, la deriva inversa sería $x-x=0$ y la nube se dispersaría como un movimiento browniano en vez de permanecer estacionaria. Por tanto, la SDE inversa necesita el factor completo $g^2$, el doble de la corrección de la ODE. Una familia de muestreadores explica este factor.

<!--en:23970973-->
**Proposición (una sola familia, marginales fijas).** *Sea $p_t$ la densidad marginal de la SDE hacia adelante, bajo las hipótesis de la proposición del gemelo determinista y con $\mathbf f$ lipschitziana en $\mathbf x$. Para cualquier $\lambda \ge 0$, la SDE inversa en el tiempo con amplitud de ruido $\lambda g$ y deriva*

<!--en:184f6410-->
*tiene marginales $p_t$ cuando parte de $p_T$. La elección $\lambda = 1$ es la SDE inversa de Anderson (:eqref:`eq_mdl-dyn-reverse-sde`); la elección $\lambda = 0$ es la ODE de flujo de probabilidad (:eqref:`eq_mdl-dyn-pf-ode`).*

<!--en:c90b185e-->
Cuanto más ruido inyecta un muestreador, mayor es su corrección de score.

<!--en:67a709fd-->
**Demostración.** Trabajemos en el reloj invertido $\bar t = T - t$ y sea $q_{\bar t} = p_{T-\bar t}$, la evolución de la densidad recorrida en sentido inverso, de modo que $\partial_{\bar t} q = -\partial_t p = \nabla \cdot (\mathbf{f} q) - \tfrac12 g^2 \Delta q$, con $\mathbf f$ y $g$ evaluadas en el instante hacia adelante $T-\bar t$. Un proceso $d\mathbf{Y} = \mathbf{b}'\,d\bar t + \lambda g\, d\mathbf{W}$ en el reloj invertido tiene su propia ecuación de Fokker-Planck $\partial_{\bar t} q = -\nabla \cdot (q\, \mathbf{b}') + \tfrac{\lambda^2}{2} g^2 \Delta q$. Para que ambas coincidan necesitamos que

<!--en:b2df838d-->
donde *ambos* laplacianos se pasaron a forma de transporte mediante la :eqref:`eq_mdl-dyn-diffusion-as-transport`. La igualdad se cumple para $\mathbf{b}' = -\mathbf{f} + \tfrac{1+\lambda^2}{2} g^2 \nabla \log q$. Una deriva $\mathbf b'$ en el reloj invertido equivale a una deriva $-\mathbf b'$ en el tiempo hacia adelante, lo que da la :eqref:`eq_mdl-dyn-reverse-family`. Resta pasar de la igualdad de las ecuaciones de evolución y del mismo punto de partida $q_0 = p_T$ a la igualdad de las marginales, paso que requiere unicidad. Para $\lambda = 0$, se trata del argumento a lo largo de las características del gemelo determinista. Para $\lambda > 0$, es la unicidad enunciada después de la :eqref:`eq_mdl-dyn-fokker-planck`, que no demostramos; resulta aplicable porque $\mathbf b'$ es lipschitziana cuando lo son $\mathbf f$ y $\mathbf u_t$. $\blacksquare$

<!--en:e2b67213-->
La demostración también explica el factor de dos. Un proceso inverso con ruido $\lambda g$ suaviza su propia densidad, de modo que su deriva debe deshacer dos suavizados. Un término $\tfrac12 g^2 \nabla \log p_t$ cancela el suavizado hacia adelante; esa es toda la corrección de la ODE de flujo de probabilidad, que no inyecta ruido. Un término adicional $\tfrac{\lambda^2}2 g^2 \nabla \log p_t$ compensa el suavizado causado por el propio ruido del proceso inverso. El caso $\lambda = 1$ de Anderson contiene ambas mitades. Sin embargo, las marginales no determinan la deriva de forma única: cualquier otra deriva con las mismas marginales difiere de $\mathbf b'$ en un campo $\mathbf w$ tal que $\nabla\cdot(q\mathbf w)=0$, y en el ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-divergence-free` se construyen tales campos.

<!--en:83b394fb-->
¿Para qué sirve esta libertad? El ruido permite al muestreador olvidar. La ODE arrastra hasta $t=0$ cualquier error en la distribución del estado, ya provenga de un inicio que no coincide exactamente con $p_T$ o de un paso anterior: su aplicación es una biyección y no pierde nada. El ruido de una SDE elimina parte de ese error (en el ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch` se precisan ambas afirmaciones). A cambio, el término del score es mayor y un paso largo con ruido introduce su propio error. Los muestreadores de los modelos de difusión eligen $\lambda$ teniendo esto en cuenta (:numref:`sec_diffusion-samplers`). Sea cual sea la elección, el muestreador necesita el mismo campo $\nabla\log p_t$, de modo que una sola estimación del score sirve para toda la familia.

<!--en:18047dc2-->
La :numref:`fig_mdl-dyn-lambda-family` muestra tres valores de $\lambda$ en la mezcla de ejemplo. Las trayectorias deterministas se bifurcan hacia las dos modas cerca de $\bar t\approx2.2$, es decir, cerca del instante hacia adelante $0.78$, donde la marginal deja de ser bimodal.

<!--en:41ac9ef8-->
![Trayectorias inversas en el tiempo desde los mismos cuatro puntos iniciales en $t=T$, calculadas con el score exacto de la mezcla de ejemplo, deriva $\mathbf{f} - \tfrac{1+\lambda^2}{2} g^2 \nabla \log p_t$ y ruido $\lambda g$. La ODE de flujo de probabilidad ($\lambda = 0$) es determinista; $\lambda = 0.5$ y la SDE inversa de Anderson ($\lambda = 1$) añaden ruido y una mayor corrección de score. Los tres histogramas en $t=0$, de $20{,}000$ partículas cada uno (derecha), coinciden con la densidad de los datos $p_0$.](../img/mdl-dyn-lambda-family.svg)

<!--en:c519badb-->
### Muestreo inverso en el tiempo

<!--en:94cdf334-->
Generemos datos con el score exacto en lugar de una red entrenada. Solo para este experimento hacemos los datos asimétricos. Las modas conservan sus posiciones y anchuras, pero cuatro quintas partes de la masa quedan a la izquierda: $p_0=0.8\,\mathcal N(-2,0.25)+0.2\,\mathcal N(2,0.25)$. Un muestreador que parta de ruido simétrico debe entonces acertar tanto las proporciones como las modas, una prueba en la que puede fallar.

<!--en:1574b215-->
Extraemos $20{,}000$ puntos de $\mathcal{N}(0, 1)$, que sustituye a $p_T$ en $T = 3$, e integramos la SDE inversa de Anderson hasta $t = 0$ con pasos de Euler-Maruyama en el reloj invertido. La celda mide primero cuán lejos está $p_T$ de $\mathcal N(0,1)$ y luego compara la muestra con los datos: la masa a la izquierda del origen, las medias y anchuras de las modas, y la distancia KS respecto a $p_0$ junto a la de una muestra exacta del mismo tamaño.

<!--en:37c994ca-->
El muestreador recupera los datos. Sus modas se sitúan a una distancia de aproximadamente $0.02$ de $\pm2$, sus anchuras se acercan a $0.5$ y cuatro quintas partes de las partículas terminan a la izquierda, con un margen de una centésima. Esta última cifra es la que conviene observar. La mitad de las partículas partió a la derecha del origen, y nada en el muestreador menciona los pesos salvo el score. ¿Dónde los guarda el score? No cerca de $t=0$. Allí, las responsabilidades de la :eqref:`eq_mdl-dyn-mixture-score` valen $0$ o $1$ donde la densidad no es despreciable, y el score coincide con uno de los dos resortes $-(x\pm2)/0.25$, sean cuales sean los pesos. Se trata de la ceguera del score ante los pesos de modas distantes que vimos en la :numref:`sec_mdl-fisher-divergence`. Tampoco en $t=3$. Allí las dos componentes son casi la misma gaussiana, y la responsabilidad de la izquierda se aproxima a su peso, $0.8$, en cualquier posición de la partícula. Pero los dos resortes también coinciden casi por completo: difieren en $2m_t/v_t$, para medias de las componentes $\mp m_t$ y varianza $v_t$, es decir, $0.2$ en $t=3$ frente a $16$ en $t=0$. Promediar dos resortes casi iguales con pesos $0.8$ y $0.2$ produce un pequeño empuje constante hacia la izquierda y no decide la moda de ninguna partícula.

<!--en:f53b09bb-->
Los pesos actúan en el tramo intermedio, mientras las modas se separan. Ambas componentes tienen la misma responsabilidad en el punto $x^*_t=v_t\ln(0.8/0.2)/(2m_t)$. Es más probable que una partícula a la izquierda de este punto provenga de la componente izquierda y, bajo el proceso inverso, terminará allí con mayor probabilidad. En $t=3$, el punto divisorio se encuentra en $x^*\approx7$, muy a la derecha de todas las partículas. En $t=1$, ha retrocedido hasta $0.85$, por lo que una partícula en $x=+0.5$ sigue teniendo más probabilidades de acabar a la izquierda que a la derecha. En $t=0$, se sitúa en $0.09$, en el valle, pero para entonces el valle ya está vacío. Con ruido alto, los pesos están en todas partes y no deciden nada; con ruido bajo decidirían, pero ya no queda ninguna partícula allí.

<!--en:612bbd4c-->
El punto de partida no era del todo exacto, pero apenas importó. Con pesos desiguales, $p_T$ no ha olvidado los datos por completo: su media es $-1.2\,e^{-3}\approx-0.06$, y la primera línea muestra una brecha de hasta $0.0145$ respecto a $\mathcal N(0,1)$, frente a un pico de $0.40$. El ruido de la SDE inversa diluye casi por completo este desajuste: cuesta aproximadamente $0.002$ de la masa de la moda izquierda, menos que el ruido binomial de $0.003$ de la fracción impresa. La ODE de flujo de probabilidad, que no olvida nada, perdería varias veces esa cantidad (ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`).

<!--en:39077580-->
El muestreador no es exacto, y la línea de la distancia KS apenas deja entreverlo. Ambas distancias son del orden de la banda de $0.0096$. La del muestreador suele ser mayor y supera la banda en aproximadamente una de cada seis ejecuciones, mientras que una muestra exacta lo hace en una de cada veinte. Una sola ejecución de este tamaño no basta para distinguir un muestreador así de uno exacto. Además del inicio, existe una segunda fuente de error: la discretización. El método de Euler-Maruyama tiene orden débil uno (:numref:`sec_mdl-euler-maruyama`), por lo que su salida arrastra un sesgo proporcional al tamaño de paso. Ese sesgo se refleja en las anchuras, pero una sola ejecución no permite medirlo allí: el error de Monte Carlo de una anchura estimada con $M$ muestras es la anchura dividida por $\sqrt{2M}$, es decir, unos $0.003$ para la moda izquierda con sus $16{,}000$ muestras y $0.006$ para la moda derecha con $4{,}000$.

<!--en:e4f1abe9-->
El sesgo se puede aislar sin muestrear. Para datos gaussianos $\mathcal N(2,0.25)$, es decir, solo la moda derecha, la marginal es una gaussiana $\mathcal N(m_t,v_t)$ con score $-(x-m_t)/v_t$, de modo que cada paso inverso es afín en $x$, y la media $m$ y la varianza $V$ del estado del muestreador siguen una recurrencia exacta. Si denotamos por $\kappa_t=\theta-g^2/v_t$ la pendiente de la deriva inversa, la recurrencia es $m\leftarrow m+\Delta t\,(\kappa_tm+g^2m_t/v_t)$ y $V\leftarrow(1+\kappa_t\Delta t)^2V+g^2\Delta t$. Si parte de la distribución exacta $p_T$, la recurrencia no tiene más error que el de discretización. La celda la evalúa en mallas uniformes de $300$ a $2{,}400$ pasos y luego reparte $1{,}500$ pasos de dos maneras: de forma uniforme y con $1{,}000$ de ellos en $t\le0.5$.

<!--en:b707ca9a-->
En las cuatro primeras mallas, el exceso de anchura sobre $0.5$ es $0.0096$, $0.0047$, $0.0024$ y $0.0012$: se reduce a la mitad cuando el paso se reduce a la mitad, como corresponde a un sesgo de primer orden. Con $600$ pasos, la malla de la ejecución de muestreo, vale $0.005$. Ese es aproximadamente el exceso esperable en las anchuras impresas, y es del mismo orden que sus errores de Monte Carlo: una sola ejecución de muestreo no puede resolverlo, mientras que la recurrencia sí.

<!--en:77f9f8fc-->
Las dos últimas líneas plantean dónde conviene colocar los pasos. Repartir $1{,}500$ pasos de manera uniforme elimina seis décimas partes del sesgo de $600$ pasos. Hacer los pasos diez veces más finos únicamente en $t\le0.5$, también con $1{,}500$ pasos en total, elimina casi nueve décimas partes. Un refinamiento por un factor de diez divide por diez el sesgo procedente de la parte refinada, de modo que la caída de $0.0047$ a $0.0006$ muestra que casi todo el sesgo de la salida proviene de los pasos en $t\le0.5$, la última sexta parte del recorrido inverso.

<!--en:b0e28ba9-->
Dos efectos se combinan. La deriva inversa es más pronunciada allí, con pendiente $\theta-g^2/v_0=1-8=-7$ en $t=0$ frente a $-1$ cerca de $t=T$, de modo que cada paso comete un error mayor. Además, un error cometido al principio del recorrido inverso se contrae en cada paso posterior mediante el factor $(1+\kappa_t\Delta t)^2<1$ de la recurrencia, mientras que un error cometido en los últimos pasos llega tal cual a la salida. Para datos más estrechos, la pendiente $\theta-g^2/v_0$ crece sin cota y el paso alcanza entonces el límite de estabilidad de la :numref:`sec_mdl-stiffness-implicit`; aquí estamos lejos de él. El ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-step-placement` mide ambos efectos y busca la mejor ubicación de los pasos.

<!--en:069819aa-->
Todo esto descansaba en un score que podíamos escribir explícitamente. Los datos eran una mezcla de dos componentes, y los únicos errores restantes eran el sesgo de Euler-Maruyama y la pequeña diferencia entre $p_T$ y $\mathcal N(0,1)$. Los datos reales no ofrecen tal fórmula, y calcular $p_t$ a partir de la ecuación de Fokker-Planck queda fuera de cuestión: una cuadrícula con $100$ celdas por eje tiene $100^d$ incógnitas, donde $d$ cuenta píxeles. Hay que aprender el score (:numref:`sec_mdl-score-matching-diffusion-flow`). En el caso de las imágenes, disponemos de muestras de $p_0$ y nada más.

<!--en:30ac03ff-->
## Resumen

<!--en:a280bae1-->
La densidad de una SDE $d\mathbf X=\mathbf f\,dt+g\,d\mathbf W$ obedece la
ecuación de Fokker-Planck $\partial_tp=-\nabla\cdot(\mathbf fp)+\tfrac12g^2\Delta p$:
la deriva transporta la densidad y el ruido la suaviza. Como
$\nabla p=p\nabla\log p$, el suavizado es en sí mismo un transporte con velocidad
$-\tfrac12g^2\nabla\log p$, de modo que la misma densidad evoluciona según una ecuación
diferencial ordinaria, la ODE de flujo de probabilidad
$\dot{\mathbf x}=\mathbf f-\tfrac12g^2\nabla\log p_t$. Esta ODE tiene las mismas
marginales que la SDE en todo instante, trayectorias suaves que nunca se cruzan y una
verosimilitud. Las mismas densidades se pueden recorrer en orden inverso mediante una familia
de procesos con ruido $\lambda g$ y deriva
$\mathbf f-\tfrac{1+\lambda^2}2g^2\nabla\log p_t$. Una mitad de la corrección del score
deshace el suavizado directo y el resto compensa el propio ruido del
muestreador; por eso la SDE inversa de Anderson ($\lambda=1$) aplica el doble
de corrección que la ODE ($\lambda=0$). Demostramos esto para las
marginales, suponiendo la unicidad de la ecuación de Fokker-Planck; para el
proceso completo nos remitimos al teorema de Anderson. Guiada por el score exacto, la
SDE inversa transformó ruido simétrico en una mezcla con pesos $0.8$ y
$0.2$, y recuperó tanto las modas como las proporciones; estas últimas se deciden a
niveles intermedios de ruido, mientras las modas se separan. En todos estos muestreadores la
única incógnita es el score $\nabla\log p_t$.

<!--en:2294243a-->
## Ejercicios

<!--en:4f5c5338-->
1. **El laplaciano como promedio.** Promediar una función suave $\psi$ sobre la esfera de
   radio $r$ centrada en $\mathbf{x}$ da
   $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$, como se indicó
   en la :numref:`sec_mdl-dyn-vector-calculus`.
    1. Sea $\mathbf{e}$ una variable distribuida uniformemente sobre la esfera unitaria de
       $\mathbb{R}^d$. Demuestre por simetría que $\mathbb{E}[e_i] = 0$,
       $\mathbb{E}[e_i e_j] = \delta_{ij}/d$ y
       $\mathbb{E}[e_i e_j e_k] = 0$. Utilice estos momentos en un desarrollo
       de Taylor de $\psi(\mathbf{x} + r\mathbf{e})$ para demostrar la fórmula
       del promedio. ¿Por qué no aparece ningún término en $r^3$?
    1. En una dimensión, la esfera es el par de puntos $x \pm \delta$.
       Demuestre que un paso de Euler explícito de la ecuación del calor
       $\partial_t p = D\,\partial_{xx} p$, en el que $\partial_{xx} p$ se sustituye
       por la diferencia centrada $(p_{i+1} - 2p_i + p_{i-1})/\delta^2$,
       fija cada nuevo $p_i$ como una combinación ponderada de $p_{i-1}$, $p_i$
       y $p_{i+1}$ cuyos pesos suman uno. Encuentre el mayor paso
       $\Delta t$ para el cual los tres pesos son no negativos. ¿Por qué la
       iteración nunca puede entonces crear un nuevo máximo?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`

<!--en:f1cd7307-->
1. **Momentos a partir de la forma débil.** La ley de evolución de la
   :eqref:`eq_mdl-dyn-expectation-evolution` se dedujo para funciones de prueba
   que se anulan fuera de un conjunto acotado. Suponga que también es válida para
   funciones polinómicas $\phi$, lo cual queda justificado por las colas gaussianas
   de las densidades de esta sección.
    1. Para el proceso OU unidimensional, sustituya $\phi(x) = x$ y
       $\phi(x) = x^2$ y deduzca las ODE para la media $m(t)$ y la varianza
       $v(t)$ de $X_t$. Demuestre que coinciden con las ODE de momentos de la
       :eqref:`eq_mdl-dyn-moment-odes` para toda distribución inicial $p_0$, sea gaussiana
       o no. Compruébelo con `mixture_params` al calcular la media y
       la varianza de la mezcla bimodal en el instante $t$.
    1. Para la SDE lineal $d\mathbf{X} = \mathbf A\mathbf{X}\,dt + g\,d\mathbf{W}$
       en $\mathbb{R}^d$ con una matriz constante $\mathbf A$, utilice
       $\phi(\mathbf{x}) = x_i$ y $\phi(\mathbf{x}) = x_i x_j$ para demostrar que
       la media y la covarianza satisfacen
       $\dot{\mathbf{m}} = \mathbf A\mathbf{m}$ y
       $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^\top + g^2 \mathbf I$.
       ¿Qué ecuación matricial debe resolver una covarianza estacionaria?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`

<!--en:aeb683b2-->
1. **Densidad estacionaria a partir de una corriente nula.**
    1. Imponga $\partial_t p = 0$ en la ecuación de Fokker-Planck del proceso OU,
       $0 = \theta\,\partial_x(x p) + \tfrac12 g^2 \partial_{xx} p$.
       Integre una vez respecto a $x$ y argumente, a partir del decaimiento en el infinito, que la
       constante de integración, que es el opuesto de la corriente de probabilidad
       (:eqref:`eq_mdl-dyn-probability-current`), se anula. Resuelva la
       ODE de primer orden resultante y demuestre que
       $p_\infty = \mathcal{N}(0, g^2/(2\theta))$ sin suponer una
       forma gaussiana.
    1. Repita el argumento para una deriva general $f(x)$ con $g$ constante y
       exprese $p_\infty$ mediante un potencial $U$ tal que $f = -U'$. Recíprocamente,
       dada una densidad $p \propto e^{-E(x)}$, encuentre la deriva que hace estacionaria
       a $p$ y exprésela en función del score de $p$.
    1. Aplique el resultado a la deriva de doble pozo $f(x) = x - x^3$ con
       $g = \sqrt{2}$ y halle las modas de $p_\infty$. ¿Qué falla para
       la deriva inestable $f(x) = \theta x$ con $\theta > 0$?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-stationary-density`

<!--en:7e2ec036-->
1. **Fusión de modas.** Considere la mezcla simétrica de dos componentes con el
   score de la :eqref:`eq_mdl-dyn-tanh-score`.
    1. Deduzca la :eqref:`eq_mdl-dyn-tanh-score` a partir de la fórmula de
       responsabilidades de la :eqref:`eq_mdl-dyn-mixture-score`.
    1. Demuestre que el score tiene tres ceros cuando $\mu^2 > v_0$ y solo el
       cero $x = 0$ cuando $\mu^2 \le v_0$. Clasifique cada cero como máximo
       local o mínimo local de la densidad. (Pista: la pendiente en $0$ es
       $(\mu^2-v_0)/v_0^2$).
    1. Bajo el proceso OU, la mezcla sigue siendo simétrica, con medias de las
       componentes $\pm\mu e^{-\theta t}$ y la varianza de cada componente calculada por
       `mixture_params`. Encuentre el instante $t^*$ en el que $p_t$ deja de ser
       bimodal para los parámetros de la sección: $\mu = 2$, $v_0 = 0.25$,
       $\theta = 1$ y $g = \sqrt{2}$.
    1. ¿Qué significa el cambio en $t^*$ para un muestreador en tiempo inverso que
       parte de ruido? (:citet:`Biroli.Bonnaire.deBortoli.ea.2024`
       analizan el equivalente en alta dimensión de esta ruptura de simetría
       y lo denominan especiación).
   :exlabel:`ex_mdl-fokker-planck-probability-flow-mode-merging`

<!--en:710a6b8a-->
1. [code] **Ruido dependiente del estado.** ● Para una SDE
   $d\mathbf X=\mathbf f\,dt+\mathbf G(\mathbf X,t)\,d\mathbf W$ con ruido
   matricial, escriba $\mathbf a=\mathbf G\mathbf G^\top$. La corrección de Itô
   es entonces $\tfrac12\sum_{ij}a_{ij}\,\partial_i\partial_j\phi$, y dos
   integraciones por partes,
   $\int p\,a_{ij}\,\partial_i\partial_j\phi=\int\phi\,\partial_i\partial_j(a_{ij}p)$,
   producen $\partial_tp=-\nabla\cdot\mathbf j$ con la corriente

   $$
   j_i=f_i\,p-\tfrac12\sum_k\partial_k(a_{ik}\,p)
   $$

   y, al dividir por $p$, la velocidad de flujo de probabilidad

   $$
   \mathbf u=\mathbf f-\tfrac12\,\mathbf a\,\nabla\log p-\tfrac12\,\nabla\cdot\mathbf a,
   \qquad(\nabla\cdot\mathbf a)_i=\sum_k\partial_ka_{ik}.
   $$

   Una matriz constante solo sustituye $g^2$ por $\mathbf a$ en el término del score;
   una $\mathbf a$ dependiente del estado añade el último término. Considere ahora
   $dX = g(X)\,dW$ sin deriva y con una función suave positiva $g$, sobre la circunferencia
   $[0, 1)$ con condiciones de contorno periódicas.
    1. Particularice la corriente matricial y la velocidad general anteriores
       a esta SDE. Demuestre que una densidad estacionaria tiene corriente
       constante, que la periodicidad obliga a que esa constante se anule,
       y halle $p_\infty$.
    1. Al sustituir la constante $g^2$ de la :eqref:`eq_mdl-dyn-fokker-planck` por
       $g(x)^2$ se obtiene la PDE $\partial_t p = \tfrac12 g(x)^2\,\partial_{xx} p$.
       ¿Qué densidad estacionaria predice esta PDE?
    1. Simule $50{,}000$ partículas que parten de la distribución uniforme
       con el método de Euler-Maruyama, $g(x) = 1 + \tfrac12 \sin(2\pi x)$ y
       $\Delta t = 10^{-3}$ hasta $t = 2$, y reduzca las posiciones módulo $1$.
       Compare el histograma con ambas predicciones. ¿Dónde se acumulan
       las partículas y por qué?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise`

<!--en:1d1bfa73-->
1. [code] **Fokker-Planck en una cuadrícula.** ● Divida $[-6, 6]$ en $N$ celdas
   de anchura $\delta = 12/N$ con centros $x_i$, y sea $p_i(t)$ la
   aproximación de la densidad en la celda $i$. Una discretización conservativa de
   la ecuación del proceso OU asigna a cada cara interior $x_{i+1/2}$ la corriente

   $$j_{i+1/2} = f(x_{i+1/2})\,\frac{p_i + p_{i+1}}{2} - \frac{g^2}{2}\,\frac{p_{i+1} - p_i}{\delta},$$

   anula la corriente a través de las dos caras exteriores y evoluciona según
   $\dot{p}_i = -(j_{i+1/2} - j_{i-1/2})/\delta$. Esto forma un sistema lineal
   $\dot{\mathbf{p}} = \mathbf F\mathbf{p}$.
    1. Demuestre que $\sum_i p_i\,\delta$ se conserva para todo $\mathbf{p}$
       (el equivalente discreto del teorema de la divergencia,
       :eqref:`eq_mdl-dyn-divergence-theorem`) e indique qué condición de contorno de
       la :numref:`sec_mdl-continuity-equation` imponen las corrientes exteriores
       nulas.
    1. Construya $\mathbf F$ para $\theta = 1$, $g = \sqrt{2}$ y
       $\delta = 0.05$. Parta de la mezcla bimodal `p_t(x, 0.0)` en los
       centros de las celdas e integre hasta $t = 0.5$ con Euler explícito con paso
       $\Delta t = 10^{-3}$ y con Euler implícito con paso $\Delta t = 10^{-2}$ (una
       llamada a `np.linalg.solve` por paso). Compare ambos resultados con
       `p_t(x, 0.5)`.
    1. Aumente el paso de Euler explícito a partir de $10^{-3}$ y encuentre el mayor
       paso que permanece estable en una ejecución hasta $t = 5$, tiempo suficiente para que
       crezca un modo inestable originado por el error de redondeo. Relacione este paso con
       el valor propio más negativo $-\nu$ de $\mathbf F$ mediante la cota
       $\Delta t < 2/\nu$ de la :numref:`sec_mdl-stiffness-implicit`. ¿Cómo cambia el
       límite cuando $\delta$ se reduce a la mitad? Compárelo con la condición
       del ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`b.
    1. Una cuadrícula con $100$ celdas por eje en $d$ dimensiones tiene $100^d$
       incógnitas. Evalúe este recuento para $d = 2$ y para $d = 784$, el
       recuento de píxeles de una imagen de $28 \times 28$. ¿Qué implica esto sobre cómo
       utilizan los modelos de difusión la ecuación de Fokker-Planck?

   *Adaptado de :citet:`Sarkka.Solin.2019`, ejercicio 5.3.*
   :exlabel:`ex_mdl-fokker-planck-probability-flow-grid`

<!--en:f4321fd8-->
1. **Campos de velocidad de divergencia nula.** ● Sea $\mathbf R$ una matriz
   antisimétrica constante de $d \times d$.
    1. Demuestre que $\nabla \cdot (p\,\mathbf R\nabla \log p) = 0$ para toda
       densidad suave positiva $p$. Concluya que, para todo
       $\beta \in \mathbb{R}$, la ODE
       $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) + \beta \mathbf R \nabla \log p_t(\mathbf{x})$,
       con $\mathbf{u}_t$ definida en la :eqref:`eq_mdl-dyn-pf-velocity`, tiene las
       mismas marginales que la ODE de flujo de probabilidad.
    1. Tome el proceso OU bidimensional en estado estacionario,
       $p_t = \mathcal{N}(\mathbf{0}, \frac{g^2}{2\theta} \mathbf I)$ para
       todo $t$, y $\mathbf R = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$.
       Demuestre que la velocidad de flujo de probabilidad se anula y describa las
       trayectorias de la ODE modificada.
    1. Introduzca ahora la rotación en la propia SDE:
       $d\mathbf{X} = (-\theta \mathbf I + \beta \mathbf R)\mathbf{X}\,dt + g\,d\mathbf{W}$
       en $\mathbb{R}^2$. Utilice la ecuación de la covarianza del ejercicio
       :exref:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`b para
       demostrar que $\frac{g^2}{2\theta} \mathbf I$ es una covarianza estacionaria
       para todo $\beta$, de modo que la SDE tiene la misma densidad estacionaria que
       en (b). Calcule su corriente estacionaria, dada por la
       :eqref:`eq_mdl-dyn-probability-current` para esta SDE. ¿Por qué falla en dos dimensiones el argumento del
       ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density`a,
       que obliga a que una corriente estacionaria se anule?
    1. Suponga que $\mathbf{f} = -\nabla U$, de modo que $\mathbf{u}_t$ es un
       campo de gradiente. Entre todos los campos de velocidad $\mathbf{w}$ para los que
       $p_t$ satisface la ecuación de continuidad (:eqref:`eq_mdl-dyn-continuity`),
       demuestre que $\mathbf{u}_t$ tiene la menor energía cinética
       $\mathbb{E}_{p_t}\|\mathbf{w}\|^2$. La formulación de Benamou-Brenier
       :cite:`Benamou.Brenier.2000` minimiza la misma energía también sobre la trayectoria
       $p_t$.
   :exlabel:`ex_mdl-fokker-planck-probability-flow-divergence-free`

<!--en:00cec83e-->
1. **Paso inverso gaussiano exacto.** ● Sea $p_t = \mathcal{N}(m_t, v_t)$ una
   marginal gaussiana del proceso OU. En un paso $\tau$, la transición directa exacta es
   $X_{t+\tau} \mid X_t = x \sim \mathcal{N}(\alpha_\tau x, \sigma_\tau^2)$
   con $\alpha_\tau = e^{-\theta\tau}$ y
   $\sigma_\tau^2 = \frac{g^2}{2\theta}(1 - e^{-2\theta\tau})$, según el
   núcleo de la :eqref:`eq_mdl-dyn-ou-marginal`.
    1. Utilice el condicionamiento gaussiano para demostrar que

       $$X_t \mid X_{t+\tau} = y \;\sim\; \mathcal{N}\!\left(\frac{\sigma_\tau^2\, m_t + \alpha_\tau v_t\, y}{v_{t+\tau}},\; \frac{\sigma_\tau^2\, v_t}{v_{t+\tau}}\right).$$

       Aquí $v_{t+\tau} = \alpha_\tau^2 v_t + \sigma_\tau^2$ es la varianza
       marginal en el instante $t + \tau$.
    1. Desarrolle la media y la varianza hasta primer orden en $\tau$ y
       recupere el paso inverso de la :eqref:`eq_mdl-dyn-reverse-step`, incluido
       el factor completo $g^2$ delante del score.
   :exlabel:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`

<!--en:6e3a5872-->
1. [code] **Ubicación de los pasos.** ● La función `em_reverse_width` devuelve
   la anchura de salida exacta del método de Euler-Maruyama inverso sobre los datos
   $\mathcal N(2, 0.25)$ para cualquier malla temporal. En el texto se compararon dos mallas de
   $1{,}500$ pasos.
    1. Parta de la malla uniforme de $600$ pasos y haga los pasos diez
       veces más finos solo en $t \le c$, para
       $c \in \{0.1, 0.25, 0.5, 1, 2\}$. Registre el número de pasos y
       el exceso de anchura. Un refinamiento por un factor de diez divide entre diez el sesgo
       de la parte refinada. Utilice esto para calcular la proporción del sesgo de $600$ pasos
       que proviene de los pasos en $t \le c$. ¿Cuántos pasos adicionales
       en $t \le 0.1$ equivalen a los $900$ pasos uniformes adicionales del
       texto? El texto señala dos razones por las que dominan estos pasos. Mida
       cada una en la malla uniforme: para el único paso que sale de
       $t \in \{0.1, 0.5, 3\}$, calcule el error en $V$ que comete
       cuando parte del valor exacto $v_t$, y el factor por el que los
       pasos posteriores multiplican este error antes de $t = 0$.
    1. Con un presupuesto de $N = 1{,}500$ pasos, pruebe las mallas
       $t_i = T\,(i/N)^\rho$ para $\rho \in \{1, 1.5, 2, 3, 4, 6\}$. ¿Qué valor de
       $\rho$ produce el menor exceso? ¿Por qué vuelve a empeorar el resultado
       cuando $\rho$ es grande?
    1. ¿Sigue siendo el sesgo en la malla cuadrática, $\rho = 2$, de primer orden en
       $1/N$? Compruébelo con $N = 750$, $1{,}500$ y $3{,}000$. ¿Qué ha
       cambiado la malla: el orden o la constante?
    1. Repita (b) para datos más estrechos, $v_0 = 0.01$, donde la pendiente de la
       deriva inversa en $t = 0$ es $1 - 2/0.01 = -199$, y compare cada
       exceso con la anchura objetivo $0.1$. ¿Cómo se desplaza el mejor $\rho$?
       ¿Qué sugiere esto para datos cuya varianza es pequeña en algunas
       direcciones? (La :numref:`sec_diffusion-samplers` concentra los pasos de
       los muestreadores de imágenes hacia el ruido bajo mediante una malla de ley de potencias en el
       nivel de ruido).
   :exlabel:`ex_mdl-fokker-planck-probability-flow-step-placement`

<!--en:fffb6fde-->
1. [extended] **Desajuste de la distribución a priori: ODE frente a SDE.** ●● Los muestreadores parten de
   la referencia $q_T = \mathcal{N}(0, 1)$ en lugar de la $p_T$ exacta.
   Este proyecto compara cómo la SDE inversa y la ODE de flujo de probabilidad
   inversa trasladan ese desajuste hasta $t = 0$. Utilice los pesos
   desiguales $w=(0.8, 0.2)$ del muestreador inverso de la
   :numref:`sec_mdl-time-reversal`, que hacen que $p_T$ difiera visiblemente de
   $q_T$ para valores pequeños de $T$: pase `**uneven` a `p_t`, `score_t`, `mixture_cdf`
   y `sample_p0`, y
   `score=lambda x, t: score_t(x, t, **uneven)` a `pf_velocity`.
    1. Ejecute la SDE inversa de Anderson como en el texto y la ODE de flujo de
       probabilidad en tiempo inverso con pasos de Heun, ambas desde $q_T$, para
       $T \in \{0.25, 0.5, 1, 2, 3\}$ con paso $\Delta t = 0.005$. Registre
       la fracción de muestras con $x < 0$, cuyo valor objetivo es $0.8$. La
       SDE en $T = 3$ corresponde a la ejecución del texto.
    1. El teorema de Anderson se cumple para todo el proceso: si parte de
       $X_T = y$, la SDE inversa produce $X_0 \sim p(x_0 \mid x_T = y)$.
       Utilice esto para predecir la masa de la moda izquierda de la SDE como la esperanza sobre
       $y \sim q_T$ de una responsabilidad de $p_T$
       (:eqref:`eq_mdl-dyn-mixture-score`). Para la ODE, utilice el hecho de que su aplicación
       de $x_T$ a $x_0$ es creciente y lleva $p_T$ a $p_0$, y
       prediga la masa de la moda izquierda a partir de la CDF de la distribución normal estándar y las CDF
       de $p_T$ y $p_0$. Evalúe ambas predicciones mediante cuadratura y
       compárelas con las mediciones.
    1. Sea $q_0$ la ley de la salida de un muestreador. Utilice la desigualdad de procesamiento
       de datos de la :numref:`sec_mdl-tv-pinsker` para demostrar que la salida de la ODE
       satisface $D_{\textrm{KL}}(q_0 \| p_0) = D_{\textrm{KL}}(q_T \| p_T)$,
       mientras que la salida de la SDE satisface
       $D_{\textrm{KL}}(q_0 \| p_0) \le D_{\textrm{KL}}(q_T \| p_T)$.
    1. Calcule $D_{\textrm{KL}}(q_T \| p_T)$ y $D_{\textrm{KL}}(q_0 \| p_0)$ de la SDE
       mediante cuadratura para cada $T$. La
       distribución a posteriori $p(x_0 \mid x_T = y)$ es una mezcla gaussiana de dos componentes
       cuyas componentes se obtienen del ejercicio
       :exref:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`a,
       de modo que $q_0$ es una integral unidimensional sobre $y$. ¿En qué factor
       reduce la SDE el desajuste en $T = 1$?
    1. Repita la medición de (a) en $T = 1$ para los muestreadores de la
       familia de la :eqref:`eq_mdl-dyn-reverse-family` con
       $\lambda \in \{0, 0.5, 1, 2\}$. ¿Qué muestreador utilizaría cuando el
       horizonte directo $T$ debe ser corto? ¿Qué limita cuán grande puede ser $\lambda$
       con un tamaño de paso fijo?
   :exlabel:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`

<!--en:2c61b585-->
[Discusiones](https://d2l.discourse.group/t/36839)

<!--en:1a871a8c-->
La ecuación de Fokker-Planck, SDE inversas y flujo de probabilidad<br>**PDE de la densidad marginal · función score · difusión como transporte · ODE de flujo de probabilidad · inversión temporal de Anderson**

<!--en:f650b20c-->
::: {.slide title="100 000 trayectorias aleatorias dibujan exactamente el mismo histograma"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:bbe0f240-->
Bajo la SDE de Ornstein-Uhlenbeck $dX = -X\,dt + \sqrt{2}\,dW$, cada trayectoria individual es impredecible. Sin embargo, lanzar $100{,}000$ partículas desde $x_0 = 2$ produce exactamente el mismo histograma acampanado $\mathcal{N}(2e^{-t}, 1 - e^{-2t})$ en cada ejecución:

<!--en:6d088baf-->
**De trayectorias aleatorias a densidades deterministas:** ¿Qué ecuación diferencial parcial mueve la densidad marginal $p_t(\mathbf{x})$ de la nube de una SDE y cómo se puede ejecutar hacia atrás esa evolución del ruido a los datos?

<!--en:574bcf43-->
::: {.slide title="Cálculo vectorial: divergencia, laplaciano e integración por partes"}

<!--en:b6b1294c-->
[Preliminares matemáticos]{.kicker}

<!--en:b9624fe0-->
Convertir el lema de Itô para promedios de partículas en una PDE para $p_t(\mathbf{x})$ se apoya en tres operadores multivariables:

<!--en:66198edd-->
- **Divergencia ($\nabla \cdot \mathbf{u} = \sum_{i=1}^d \partial_i u_i$):** Flujo saliente neto por unidad de volumen ($\nabla\cdot(x_1, x_2) = 2$; rotación pura $\nabla\cdot(-x_2, x_1) = 0$). Por el **teorema de la divergencia**, $\int_\Omega \nabla\cdot\mathbf{u}\,d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u}\cdot\mathbf{n}\,dS$.

<!--en:b59cbca8-->
- **Laplaciano ($\Delta \psi = \nabla \cdot \nabla \psi = \sum_{i=1}^d \partial_i^2 \psi$):** Mide cuánto se sitúa $\psi(\mathbf{x})$ por debajo de su promedio esférico local ($\bar{\psi}_r(\mathbf{x}) - \psi(\mathbf{x}) \approx \frac{r^2}{2d}\Delta\psi(\mathbf{x})$).

<!--en:56eb066a-->
- **Integración por partes:** Para campos que decaen en el infinito, trasladar $\nabla\cdot$ invierte el signo una vez, mientras que trasladar $\Delta$ lo invierte dos veces:
  $$\int \psi\,(\nabla\cdot\mathbf{u})\,d\mathbf{x} = -\int \nabla\psi \cdot \mathbf{u}\,d\mathbf{x}, \quad \int \psi\,\Delta p\,d\mathbf{x} = \int p\,\Delta\psi\,d\mathbf{x}$$

<!--en:cf59c634-->
::: {.slide title="Deducción de Fokker-Planck, I: evolución esperada de una función meseta"}

<!--en:fbb3dd92-->
[Deducción en forma débil]{.kicker}

<!--en:42d389d2-->
Una trayectoria irregular de una SDE $\mathbf{X}_t$ no tiene derivada temporal, pero la esperanza $\mathbb{E}[\phi(\mathbf{X}_t)]$ de cualquier función de prueba suave de soporte compacto («función meseta») $\phi: \mathbb{R}^d \to \mathbb{R}$ es diferenciable en el tiempo:

<!--en:c541b8d2-->
1. **Aplicar el lema de Itô multivariable:** A lo largo de $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$, la corrección $(dW)^2 = dt$ añade $\frac{1}{2}g(t)^2\Delta\phi$:
   $$d\phi(\mathbf{X}_t) = \left(\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right)dt + g(t)\,\nabla\phi(\mathbf{X}_t) \cdot d\mathbf{W}_t$$

<!--en:e5d90590-->
2. **Tomar esperanzas sobre todas las trayectorias:** Como la integral de Itô tiene media cero ($\mathbb{E}[\int g\nabla\phi \cdot d\mathbf{W}] = 0$), el término estocástico desaparece por completo:
   $$\frac{d}{dt}\mathbb{E}\!\left[\phi(\mathbf{X}_t)\right] = \mathbb{E}\!\left[\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right]$$

<!--en:0e60aa0e-->
::: {.slide title="Deducción de Fokker-Planck, II: integración por partes"}

<!--en:4fd84fb0-->
[La PDE de la densidad]{.kicker}

<!--en:ab315503-->
Trasladar las derivadas de la función meseta de prueba $\phi(\mathbf{x})$ a $p_t(\mathbf{x})$ mediante integración por partes conduce a la **PDE de Fokker-Planck**:

<!--en:6e5180dc-->
- **Dos operadores en competencia:** La **advección** de primer orden $-\nabla\cdot(\mathbf{f}p_t)$ transporta masa a lo largo de la deriva $\mathbf{f}$, mientras que la **difusión** de segundo orden $\tfrac12 g^2\Delta p_t$ suaviza los picos hacia los valles.

<!--en:6d56de9e-->
::: {.slide title="Advección frente a difusión y la ecuación del calor"}

<!--en:9a713599-->
[Interpretación física]{.kicker}

<!--en:66024b42-->
Cada operador del miembro derecho de $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ moldea la nube de probabilidad de forma complementaria:

<!--en:118e9e58-->
- **Advección ($-\nabla\cdot(\mathbf{f}p_t)$):** Transporte determinista de primer orden por la deriva. Aumenta la densidad allí donde el campo vectorial $\mathbf{f}$ introduce en una caja pequeña más masa de probabilidad de la que extrae.

<!--en:fa237b86-->
- **Difusión ($\frac{1}{2}g(t)^2\Delta p_t$):** Suavizado laplaciano de segundo orden, correspondiente a la corrección $(dW)^2 = dt$ de Itô en la densidad. Rebaja los picos ($\Delta p_t < 0$) y rellena los valles ($\Delta p_t > 0$).

<!--en:bee3c388-->
- **La ecuación del calor ($\mathbf{f} = \mathbf{0}$):** Al anular la deriva queda $\partial_t p_t = \frac{1}{2}g(t)^2\Delta p_t$. Cualquier gaussiana isotrópica $\mathcal{N}(\mathbf{m}, v_t\mathbf{I})$ la satisface con varianza de crecimiento lineal $v_t = v_0 + \int_0^t g(\tau)^2\,d\tau$ (en $x=0, t=1, g=1$, tanto $\partial_t p$ como $\frac{1}{2}\partial_{xx}p$ valen $-\frac{1}{2\sqrt{2\pi}} \approx -0.1995$).

<!--en:74e1d709-->
::: {.slide title="ODE de los momentos gaussianos para Ornstein-Uhlenbeck"}

<!--en:22211144-->
[Cierre exacto de momentos]{.kicker}

<!--en:e4dbf22a-->
Al sustituir un ansatz gaussiano $p(x, t) = \mathcal{N}(x; m(t), v(t))$ en la PDE de Fokker-Planck de OU en 1D $\partial_t p = \theta\partial_x(xp) + \tfrac12 g^2\partial_{xx}p$, la PDE se reduce a dos ODE escalares:

<!--en:07c60fda-->
- **Equilibrio estacionario ($\dot{m} = \dot{v} = 0$):** En $m_\infty = 0$ y $v_\infty = \frac{g^2}{2\theta}$, la compresión hacia dentro de la deriva cancela en todo punto la difusión laplaciana hacia fuera.

<!--en:bbeed52a-->
::: {.slide title="Linealidad de Fokker-Planck y marginales de mezclas"}

<!--en:2ce89724-->
[Referencia bimodal]{.kicker}

<!--en:354e9947-->
Como la PDE de Fokker-Planck es lineal en $p_t$, cualquier mezcla convexa de soluciones gaussianas $p_0(x) = \sum_k w_k \mathcal{N}(x; \mu_k, v_{0,k})$ evoluciona aplicando las ODE de los momentos a cada componente de forma independiente:

<!--en:2aae11fc-->
Duplicar la cuadrícula espacial de $4{,}001$ a $8{,}001$ puntos divide el residuo de la PDE por diferencias centradas en un factor de $4.0\times$ en todo instante $t$, lo que confirma la convergencia de segundo orden del esquema a cero.

<!--en:7eb37a64-->
::: {.slide title="La función score: dirección de ascenso de la log-densidad"}

<!--en:80f5b137-->
[El campo score]{.kicker}

<!--en:fb066839-->
El **score** de una densidad de probabilidad $p_t(\mathbf{x})$ es el gradiente de su log-densidad respecto al estado $\mathbf{x}$:

<!--en:33ece05f-->
- **El score gaussiano es un resorte lineal:** Para $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf{I})$,
  $$\nabla_{\mathbf{x}}\log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}$$
  que atrae las partículas hacia la media $\boldsymbol{\mu}$ con rigidez $1/v$.

<!--en:7a48d211-->
- **Puntos críticos y colas:** $\mathbf{s}_t(\mathbf{x}) = \mathbf{0}$ en las modas, mínimos locales y puntos de silla de $p_t$, mientras que $\|\mathbf{s}_t(\mathbf{x})\|$ alcanza sus mayores valores en los valles de baja densidad y las colas lejanas, donde $\log p_t$ cambia bruscamente.

<!--en:1a6a452e-->
::: {.slide title="Score en forma cerrada de una mezcla gaussiana"}

<!--en:8449628a-->
[Resortes ponderados por responsabilidad]{.kicker}

<!--en:93d47b2a-->
Para una mezcla $p(x) = \sum_k w_k N_k(x)$ con componentes gaussianas $N_k(x) = \mathcal{N}(x; \mu_k, v_k)$, derivar $\log p(x)$ expresa el score como un promedio de los resortes de cada componente ponderado por las probabilidades a posteriori:

<!--en:30f4e3e3-->
- **Fórmula bimodal simétrica ($w_1 = w_2 = \frac{1}{2}$, $\mu_k = \pm\mu$, $v_k = v_0$):** Las responsabilidades se reducen a una sigmoide logística, lo que produce el score con tangente hiperbólica:
  $$s_0(x) = \frac{\mu\tanh(\mu x / v_0) - x}{v_0} = 8\tanh(8x) - 4x \qquad (\mu = 2, v_0 = 0.25)$$

<!--en:ab63569d-->
- **Criterio de bimodalidad:** El origen $x = 0$ tiene pendiente $s_0'(0) = \frac{\mu^2 - v_0}{v_0^2} = 60 > 0$ (un mínimo de densidad que separa dos modas en $\approx \pm 2$ siempre que $\mu^2 > v_0$; las modas se fusionan en una sola cuando $\mu_t^2 \le v_t$).

<!--en:9bb70960-->
::: {.slide title="Verificación del score de la mezcla y la geometría del valle"}

<!--en:1b718c47-->
[Verificación numérica]{.kicker}

<!--en:fa3b70a1-->
Comparar el score general con responsabilidades softmax `score_t(x, 0)` frente a la fórmula analítica con `tanh` confirma la coincidencia hasta la precisión de máquina y pone de relieve la pronunciada fuerza restauradora en el valle central:

<!--en:5a12088d-->
::: {.slide title="Conservación de la probabilidad y ecuación de continuidad"}

<!--en:2697c2dd-->
[Transporte determinista]{.kicker}

<!--en:c8b69982-->
Cuando las partículas se mueven de forma determinista según un campo de velocidades de una ODE $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$, la masa de probabilidad se conserva. El flujo que cruza una superficie por unidad de área y tiempo es la **corriente de probabilidad** $\mathbf{j}(\mathbf{x}, t) = q_t(\mathbf{x})\mathbf{u}(\mathbf{x}, t)$:

<!--en:a1d92721-->
- **Balance integral de masa:** Por el teorema de la divergencia, la tasa de cambio de la probabilidad dentro de cualquier región $\Omega$ es igual a menos el flujo saliente neto por la frontera:
  $$\frac{d}{dt}\int_\Omega q_t\,d\mathbf{x} = -\oint_{\partial\Omega} \mathbf{j}\cdot\mathbf{n}\,dS = -\int_\Omega \nabla\cdot(q_t\mathbf{u})\,d\mathbf{x}$$

<!--en:cb5f3398-->
- **La ecuación de continuidad:** La conservación punto a punto exige:
  $$\partial_t q_t + \nabla \cdot (q_t\,\mathbf{u}) = 0$$

<!--en:f70beae0-->
- **Log-densidad a lo largo de las características:** Al desarrollar $\nabla\cdot(q_t\mathbf{u}) = \mathbf{u}\cdot\nabla q_t + q_t\nabla\cdot\mathbf{u}$ se recupera la regla de la traza de Liouville $\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla\cdot\mathbf{u}(\mathbf{x}(t), t)$.

<!--en:0b4439a1-->
::: {.slide title="La identidad clave: la difusión como transporte"}

<!--en:299904ec-->
[Puente entre SDE y ODE]{.kicker}

<!--en:d0798315-->
Con $\nabla p_t = p_t\nabla\log p_t$ se convierte el laplaciano de segundo orden $\tfrac12 g^2\Delta p_t$ en una divergencia de transporte de primer orden:

<!--en:5fbb5b45-->
- **Velocidad de flujo de probabilidad $\mathbf{u}_t$:** En el plano de las densidades marginales, los impulsos brownianos aleatorios actúan igual que una velocidad determinista $-\tfrac12 g^2\nabla\log p_t$ que empuja la probabilidad cuesta abajo.

<!--en:90d206d8-->
::: {.slide title="Ejemplo resuelto: la ecuación del calor como flujo"}

<!--en:a8607d2b-->
[Flujo de probabilidad hacia afuera]{.kicker}

<!--en:07448e14-->
Para un movimiento browniano puro ($\mathbf{f} = \mathbf{0}, g = 1$) que parte de $p_0 = \mathcal{N}(0, v_0)$, se tiene $p_t = \mathcal{N}(0, v_t)$ con $v_t = v_0 + t$ y score $\nabla\log p_t(x) = -x/v_t$:

<!--en:2665687d-->
- **Velocidad de flujo hacia afuera:**
  $$u_t(x) = -\frac{1}{2}g^2\nabla\log p_t(x) = \frac{x}{2v_t} = \frac{x}{2(v_0 + t)}$$

<!--en:00c4231c-->
- **Trayectorias exactas de la ODE:** Al separar variables en $\dot{x} = \frac{x}{2(v_0 + t)}$ se obtienen rayos suaves sin cruces:
  $$x(t) = x(0)\sqrt{\frac{v_0 + t}{v_0}}$$

<!--en:74eac005-->
- **Mismo histograma, trayectorias distintas:** Para $v_0 = 1$ en $t = 3$, la ODE estira cada partícula de forma determinista por un factor $\sqrt{4} = 2\times$ y reproduce así la marginal $\mathcal{N}(0, 4)$ de las trayectorias brownianas irregulares.

<!--en:6bdf1eea-->
::: {.slide title="Simulación del flujo del calor: impulsos brownianos frente a ODE con Heun"}

<!--en:1b718c47-2-->
[Verificación numérica]{.kicker}

<!--en:4fcb6a25-->
A partir de $20{,}000$ realizaciones aleatorias $z \sim \mathcal{N}(0, 1)$, tanto sumar un incremento browniano $\mathcal{N}(0, 3)$ como integrar $\dot{x} = \frac{x}{2(1+t)}$ con el método de Heun producen una nube $\mathcal{N}(0, 2^2)$ en $T = 3$:

<!--en:4ba932b1-->
::: {.slide title="La ODE de flujo de probabilidad: gemelo determinista de una SDE"}

<!--en:44f0b790-->
[ODE de flujo de probabilidad]{.kicker}

<!--en:f9862ba6-->
Para cualquier SDE $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$, definir una ODE con velocidad $\mathbf{u}_t$ produce un proceso determinista que comparte exactamente la misma densidad marginal $p_t(\mathbf{x})$ en todo instante $t \in [0, T]$:

<!--en:0a70aa1a-->
- **Por qué coinciden las marginales:** Como $\mathbf{u}_t$ satisface $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$, la densidad de la ODE $q_t$ y la densidad de la SDE $p_t$ obedecen exactamente la misma ecuación de continuidad desde $q_0 = p_0$, por lo que $\log q_t$ y $\log p_t$ varían a la misma tasa $-\nabla\cdot\mathbf{u}_t$ a lo largo de cada trayectoria característica.

<!--en:0cd4e6b1-->
- **Evaluación exacta de la verosimilitud:** Al integrar la regla de la traza de Liouville de $0$ a $T$ se convierte cualquier modelo de difusión basado en score en un flujo normalizante continuo:
  $$\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\,dt$$

<!--en:8bfbe9b3-->
::: {.slide title="Comparación de marginales de SDE y PF-ODE en la mezcla"}

<!--en:e8c39627-->
[Evolución bimodal]{.kicker}

<!--en:119bdd86-->
Evolución de $20{,}000$ partículas de la mezcla bimodal $p_0 = \frac{1}{2}\mathcal{N}(-2, 0.25) + \frac{1}{2}\mathcal{N}(2, 0.25)$ mediante el método de Euler-Maruyama en la SDE OU frente al método de Heun en la ODE de flujo de probabilidad:

<!--en:acb3b65f-->
::: {.slide title="Comparación de marginales de SDE y PF-ODE en la mezcla (cont.)"}

<!--en:e8c39627-2-->
[Evolución bimodal]{.kicker}

<!--en:9bac3446-->
¿Por qué `KS(ODE)` es igual en todo $t$? En 1D, la aplicación de flujo $\Phi_t$ de la ODE es estrictamente creciente y lleva la CDF verdadera $F_0$ a $F_t$, de modo que transporta los cuantiles empíricos de la muestra inicial sin añadir ruido estocástico de remuestreo.

<!--en:9efce19b-->
::: {.slide title="Inversión temporal: recorrido inverso de las marginales"}

<!--en:d10dc090-->
[Inversión generativa]{.kicker}

<!--en:438bd955-->
La SDE directa suaviza los datos $p_0$ hasta convertirlos en ruido $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$ (con la fusión de las dos modas en $t^* \approx 0.78$). ¿Cómo se puede ejecutar el proceso de derecha a izquierda ($t: T \to 0$) para generar datos a partir de ruido?

<!--en:61e7dca1-->
- **Por qué aquí es posible el flujo inverso del calor:** Resolver hacia atrás la ecuación del calor $\partial_t p = \frac{1}{2}g^2\Delta p$ desde un perfil desconocido es un problema mal planteado. Aquí, en cambio, las marginales directas $p_t$ **ya están fijadas**, y su score $\nabla\log p_t$ aporta la fuerza restauradora exacta cuesta arriba que deshace el suavizado.

<!--en:611653a0-->
::: {.slide title="Regla de Bayes infinitesimal en un paso hacia atrás"}

<!--en:307dbea5-->
[Deducción de la deriva inversa]{.kicker}

<!--en:c3c4c136-->
Por la regla de Bayes, $p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\,p_t(\mathbf{x})$. Al expandir $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y})\cdot\nabla\log p_t(\mathbf{y})$ y completar el cuadrado en el exponente gaussiano, la media hacia atrás se desplaza en $+g^2\tau\nabla\log p_t(\mathbf{y})$, lo que da la **SDE inversa en el tiempo de Anderson** ($t : T \to 0$):

<!--en:3b6c243a-->
::: {.slide title="La SDE inversa en el tiempo de Anderson y el factor de dos"}

<!--en:342b2927-->
[Difusión inversa en el tiempo]{.kicker}

<!--en:b7318c67-->
Al tomar el límite continuo $\tau \to 0$ se obtiene la **SDE inversa en el tiempo de Anderson**, integrada hacia atrás desde $t = T$ hasta $t = 0$:

<!--en:375ab9e9-->
- **Reloj invertido hacia adelante ($\bar{t} = T - t \in [0, T]$):** Avanzar en $\bar{t}$ ($d\bar{t} = -dt > 0$) cambia el signo de la deriva determinista y conserva la amplitud de ruido $g$:
  $$d\mathbf{Y}_{\bar{t}} = \Big[-\mathbf{f}(\mathbf{Y}_{\bar{t}}, T - \bar{t}) + g(T - \bar{t})^2\,\nabla\log p_{T-\bar{t}}(\mathbf{Y}_{\bar{t}})\Big]\,d\bar{t} + g(T - \bar{t})\,d\mathbf{W}_{\bar{t}}$$

<!--en:4f8a437d-->
- **Comprobación básica en el proceso OU estacionario ($p_t \equiv \mathcal{N}(0, 1)$, $f = -x$, $g = \sqrt{2}$, $s_t = -x$):**
  - **ODE de flujo de probabilidad:** $u_t(x) = f - \frac{1}{2}g^2 s_t = -x - 1(-x) = 0$ (las partículas permanecen inmóviles).
  - **SDE inversa en $\bar{t}$:** La deriva es $-f + g^2 s_t = +x + 2(-x) = -x$ con ruido $\sqrt{2}$ (el proceso OU estacionario es su propia inversión temporal). Con solo $\frac{1}{2}g^2$, la deriva inversa sería $0$ y la nube se expandiría como un movimiento browniano puro.

<!--en:20c708bf-->
::: {.slide title="Familia λ de muestreadores inversos con las mismas marginales"}

<!--en:d97b7a5b-->
[Unificación de muestreadores ODE y SDE]{.kicker}

<!--en:751d3f38-->
¿Por qué la SDE inversa lleva el **doble** de corrección de score ($g^2\nabla\log p_t$) que la ODE de flujo de probabilidad ($\frac{1}{2}g^2\nabla\log p_t$)? Ambas pertenecen a una familia uniparamétrica de procesos inversos con amplitud de ruido $\lambda g$ ($\lambda \ge 0$):

<!--en:ef5e0dcb-->
- **Deriva de la familia inversa ($t: T \to 0$):**
  $$\mathbf{b}_\lambda(\mathbf{x}, t) = \mathbf{f}(\mathbf{x}, t) - \frac{1 + \lambda^2}{2}g(t)^2\,\nabla\log p_t(\mathbf{x})$$

<!--en:486ec2b8-->
- **Por qué se necesitan dos mitades:** En el reloj invertido $\bar{t} = T - t$, el primer $+\frac{1}{2}g^2\nabla\log p_t$ deshace el suavizado directo de Fokker-Planck ($\lambda = 0$, la **ODE de flujo de probabilidad**). Inyectar ruido inverso $\lambda g\,d\mathbf{W}_{\bar{t}}$ añade un nuevo suavizado laplaciano $+\frac{\lambda^2}{2}g^2\Delta p_t$, que exige una atracción adicional $+\frac{\lambda^2}{2}g^2\nabla\log p_t$ cuesta arriba para cancelarlo ($\lambda = 1$, la **SDE inversa de Anderson**).

<!--en:ad0689b9-->
::: {.slide title="Generación de modas asimétricas a partir de ruido simétrico"}

<!--en:4b09b2eb-->
[Muestreo inverso en el tiempo]{.kicker}

<!--en:3d27183e-->
Se inician $20{,}000$ partículas desde ruido simétrico a priori $\mathcal{N}(0, 1)$ en $T = 3$ y se integra la SDE inversa de Anderson hasta $t = 0$ sobre la mezcla **asimétrica** $p_0 = 0.8\,\mathcal{N}(-2, 0.25) + 0.2\,\mathcal{N}(2, 0.25)$:

<!--en:537810b7-->
::: {.slide title="Generación de modas asimétricas a partir de ruido simétrico (cont.)"}

<!--en:4b09b2eb-2-->
[Muestreo inverso en el tiempo]{.kicker}

<!--en:300ee2e5-->
- **¿Cuándo asigna el score los pesos 80 % / 20 % de las modas?**
  - **No en $t = 0$:** En cada moda, $r_k(x) \in \{0, 1\}$, por lo que $s_0(x) \approx -(x \pm 2)/0.25$ es ciego a los pesos de la mezcla $(0.8, 0.2)$.
  - **No en $t = 3$:** Ambas componentes se solapan cerca de $\mathcal{N}(0, 1)$, así que sus resortes casi coinciden.
  - **Con ruido intermedio ($t \approx 1$):** El punto divisorio de igual responsabilidad $x_t^* = \frac{v_t}{2m_t}\ln\frac{0.8}{0.2}$ cruza por $+0.85$ y dirige las partículas en $x \in (0, 0.85)$ hacia la moda izquierda, más pesada, mientras los dos picos se separan.

<!--en:a76fd3fa-->
::: {.slide title="Sesgo de discretización y ubicación de pasos cerca de t = 0"}

<!--en:183c9730-->
[Dónde importan más los pasos del solucionador]{.kicker}

<!--en:e061e2ab-->
Seguir la recurrencia exacta de la varianza de Euler-Maruyama inverso en una única moda gaussiana $\mathcal{N}(2, 0.25)$ ($\text{true width} = 0.5$) aísla el sesgo de discretización sin ruido de Monte Carlo:

<!--en:c6a19b9b-->
- **El 97 % del sesgo proviene de $t \le 0.5$:** Refinar los pasos $10\times$ solo en la última sexta parte del recorrido inverso ($t \in [0, 0.5]$) reduce el exceso de anchura de $0.0047$ a $0.0006$.

<!--en:c6ac5a24-->
- **Dos causas que se acumulan:** (1) La pendiente de la deriva inversa $\kappa_t = \theta - g^2/v_t$ es más pronunciada en $t = 0$ ($1 - 2/0.25 = -7$ frente a $-1$ cerca de $t = T$), y (2) los errores tempranos en $t$ grande se contraen con cada factor de paso posterior $(1 + \kappa_t\Delta t)^2 < 1$, mientras que los errores cerca de $t = 0$ llegan a la salida sin atenuarse.

<!--en:18ffc04c-->
::: {.slide title="Repaso de conceptos: Fokker-Planck, scores e inversión temporal"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:46ed138e-->
Comprobar la comprensión de la evolución de densidades y los procesos inversos en el tiempo:

<!--en:281303fa-->
1. **Score de una gaussiana estrecha:** Para $p(x) = \mathcal{N}(x; 3, 0.1^2)$, ¿cuál es el score $s(x) = \nabla_x \log p(x)$ en $x = 3.2$ y hacia dónde apunta?

<!--en:15889d86-->
2. **Ruido inverso personalizado ($\lambda = \sqrt{3}$):** Si un muestreador inverso en el tiempo para $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ inyecta ruido de amplitud $\sqrt{3}\,g$, ¿qué deriva $\mathbf{b}(\mathbf{x}, t)$ debe usar para conservar las marginales exactas $p_t$?

<!--en:80c65ec3-->
3. **Desajuste a priori en $t = T$:** ¿Por qué la SDE inversa de Anderson ($\lambda = 1$) recupera los pesos $0.8 / 0.2$ de las modas a partir de $\mathcal{N}(0, 1)$ en $T = 3$ con mayor exactitud que la ODE determinista de flujo de probabilidad ($\lambda = 0$)?

<!--en:557b98b6-->
**Respuestas:**

<!--en:75eb8786-->
1. $s(x) = -\frac{x - 3}{0.01} = -100(x - 3)$, por lo que $s(3.2) = -20$, y apunta con fuerza hacia la izquierda (de vuelta a la moda $\mu = 3$).

<!--en:d7c5fb5b-->
2. Al aplicar $\mathbf{b}_\lambda = \mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$ con $\lambda^2 = 3$ se obtiene $\mathbf{b}_{\sqrt{3}} = \mathbf{f} - 2g^2\nabla\log p_t$.

<!--en:867a3d20-->
3. Para un $T = 3$ finito, $p_T$ conserva aún una media $-1.2e^{-3} \approx -0.06 \ne 0$. Como la PF-ODE es una biyección determinista, preserva hasta $t = 0$ los cuantiles exactos de la CDF del inicio desajustado $\mathcal{N}(0, 1)$, mientras que la inyección de ruido de la SDE inversa mezcla y diluye el desajuste inicial de la distribución a priori.

<!--en:96152d03-->
::: {.slide title="Resumen: Fokker-Planck, flujo de probabilidad e inversión temporal"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:50c29906-->
| Ecuación / Objeto | Forma matemática | Papel en el modelado generativo |

<!--en:95222129-->
| **PDE de Fokker-Planck** | $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ | Evolución determinista de la densidad marginal $p_t(\mathbf{x})$ de una SDE |

<!--en:f6c3a5c8-->
| **Función score** | $\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = \frac{\nabla p_t(\mathbf{x})}{p_t(\mathbf{x})}$ | Apunta en ascenso sobre la log-densidad; única incógnita necesaria para la inversión |

<!--en:4f46bbc5-->
| **Difusión como transporte** | $\frac{1}{2}g^2\Delta p_t = \nabla\cdot\big(p_t \cdot \frac{1}{2}g^2\nabla\log p_t\big)$ | Convierte el suavizado laplaciano en una velocidad de continuidad $-\frac{1}{2}g^2\mathbf{s}_t$ |

<!--en:2ab80947-->
| **ODE de flujo de probabilidad** | $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\nabla\log p_t(\mathbf{x})$ | Gemelo determinista con las mismas marginales $p_t$ que la SDE; proporciona verosimilitudes exactas |

<!--en:4fc36745-->
| **SDE inversa de Anderson** | $d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\nabla\log p_t(\mathbf{X})\big]\,dt + g(t)\,d\bar{\mathbf{W}}$ | Genera datos $p_0$ a partir de ruido $p_T$; el factor completo $g^2$ deshace el ruido hacia adelante y hacia atrás |

<!--en:79a6903a-->
| **Familia de muestreadores $\lambda$** | Deriva $\mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$, ruido $\lambda g$ | Interpola entre la ODE determinista ($\lambda=0$) y la SDE inversa ($\lambda=1$) |
