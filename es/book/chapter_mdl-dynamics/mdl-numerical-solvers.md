<!--en:546b4f5c-->
# Solucionadores numéricos

<!--en:e43f4612-->
Quien haya entrenado una red ha visto alguna vez dispararse una ejecución porque la tasa de aprendizaje era demasiado grande. Resulta tentador culpar a la superficie de la función de pérdida, con sus valles pronunciados y sus mesetas. Sin embargo, ocurre lo mismo con la pérdida más sencilla que existe. El descenso de gradiente sobre el cuenco $\mathcal L(x)=25x^2$ da el paso $x\leftarrow x-\eta\cdot 50x$, y para cualquier tasa de aprendizaje superior a $\eta=0.04$ los iterados crecen sin cota, aunque el cuenco tenga un único mínimo y nada en él sea difícil. Si el problema no es la pérdida, ¿cuál es?

<!--en:91530045-->
La respuesta proviene de una disciplina más antigua. El descenso de gradiente es una resolución paso a paso de la ecuación diferencial $\dot x=-50x$, que indica avanzar cuesta abajo a una velocidad proporcional a la pendiente. Es la misma ecuación de decaimiento resuelta en la :numref:`sec_mdl-odes-solvers`, cincuenta veces más rápida, y su solución exacta $x(t)=e^{-50t}x_0$ decae a cero desde cualquier punto de partida. En 1768, Euler propuso resolver una ecuación así siguiendo la flecha durante un breve intervalo $h$ para volver a leerla después; la tasa de aprendizaje desempeña el papel de $h$. Cada paso multiplica $x$ por $1-50h$. Con $h=0.01$ el factor es $0.5$ y la solución calculada decae como la verdadera. Con $h=0.05$ el factor es $-1.5$, mientras que el exacto es $e^{-2.5}=0.08$, y la solución calculada cambia de signo y crece. La ecuación es estable; los pasos no lo son. En la sección anterior, los valores propios de una ecuación determinaron su movimiento exacto. Aquí, esos mismos valores propios deciden qué tamaño de paso puede seguir ese movimiento.

<!--en:fa89fc08-->
El aprendizaje profundo se topa con esta brecha entre una ecuación y sus pasos siempre que da pasos: en el descenso de gradiente (:numref:`sec_gd`), en las capas de una red residual (:numref:`sec_resnet`) y en los muestreadores de los modelos de difusión y de flow matching (:numref:`sec_diffusion-samplers`). Un muestreador evalúa una red una o dos veces en cada paso, de modo que el número de pasos fija el costo de generar una imagen.

<!--en:38fc6e00-->
Tres preguntas determinan el valor de una solución paso a paso. ¿Cuánto se desvía de la solución verdadera? ¿Cómo puede desviarse menos con el mismo trabajo? ¿Y cuán largo puede ser un paso antes de que los errores crezcan en lugar de extinguirse? Resulta que un único objeto responde a las tres: el factor por el que un paso multiplica la solución, que para Euler en el cuenco era $1-50h$. Al final volveremos al descenso de gradiente y nos preguntaremos qué aportaría un mejor solucionador al entrenamiento.

<!--en:645cb1c5-->
## Euler hacia adelante

<!--en:5d44593e-->
Una trayectoria es su punto de partida más la velocidad acumulada por el camino. En un paso corto, la propuesta de Euler es la más tosca posible: suponer que la velocidad mantiene el valor que tiene al principio. Veamos primero qué produce esto en una ecuación cuya respuesta conocemos.

<!--en:0f030a11-->
Tomemos $\dot x=x$ desde $x_0=1$ hasta $T=1$, donde la respuesta es $e=2.718$. Dividamos el intervalo en $n$ pasos de longitud $h=1/n$ y avancemos en cada paso con la velocidad de su inicio: $x\leftarrow x+hx=(1+1/n)x$. Tras $n$ pasos, $x_n=(1+1/n)^n$. Esto equivale a un dólar al 100 % de interés anual compuesto $n$ veces al año:

<!--en:de84b685-->
| error | 0.718 | 0.468 | 0.277 | 0.153 | 0.080 | 0.041 | 0.0037 |

<!--en:ef86f06a-->
Los cocientes entre errores consecutivos son $1.53,1.69,1.82,1.90,1.95$: duplicar el número de pasos se acerca cada vez más a reducir el error a la mitad. Incluso la capitalización diaria se queda a más de un tercio de centavo de los $e$ dólares.

<!--en:e1d340b7-->
Ya nos encontramos antes con este límite lento. La capitalización $(\mathbf I+t\mathbf A/n)^n$ de la :numref:`sec_mdl-odes-solvers` era el método de Euler antes de recibir nombre: $n$ pasos de longitud $t/n$ a lo largo de un campo lineal. El desarrollo que obtuvimos allí, $(1+\lambda t/n)^n\approx e^{\lambda t}\bigl(1-\tfrac{(\lambda t)^2}{2n}\bigr)$, da el error del dólar con $\lambda t=1$: es aproximadamente $e/(2n)=1.36\,h$. A un error proporcional a $h$ lo llamaremos orden uno.

<!--en:82b26256-->
Para un campo general $\mathbf f(\mathbf x,t)$, con tamaño de paso $h$ y malla $t_n = nh$, donde a partir de aquí $n$ cuenta los pasos dados hasta el momento, el método de **Euler hacia adelante** (en inglés, forward Euler) es

<!--en:6aeaa37c-->
El método sigue la flecha en el punto actual durante un tiempo $h$ y luego vuelve a leer el campo. De forma equivalente, es el desarrollo de Taylor de la solución verdadera truncado después del término lineal, y el error de un paso es el primer término descartado. Si $\|\ddot{\mathbf{x}}(t)\| \le M$ a lo largo de la solución, entonces

<!--en:bc4a5936-->
El resto $\mathbf r_n$ es el **error local**: lo que se pierde en un paso cuando se parte de la solución verdadera. Lo que queremos conocer es el **error global**, es decir, la distancia a la solución verdadera tras dar todos los pasos hasta un horizonte fijo $T$. Un error local de orden $h^2$ no produce un error global de orden $h^2$. Llegar a $T$ requiere $T/h$ pasos, sus errores locales se acumulan y cada paso puede amplificar el error ya cometido. Así se pierde una potencia de $h$. La demostración es breve y su estructura importa más que su constante.

<!--en:81759ae2-->
**Proposición (Euler converge con orden 1).** *Sea $\mathbf{f}$ $L$-Lipschitz en $\mathbf{x}$, es decir, $\|\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)\|\le L\|\mathbf x-\mathbf y\|$ para todo $\mathbf x$, $\mathbf y$ y $t$, y supongamos que la solución de $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ con $\mathbf x(0)=\mathbf x_0$ satisface $\|\ddot{\mathbf{x}}(t)\| \le M$ en $[0, T]$. Entonces los iterados de Euler de la :eqref:`eq_mdl-ode-euler-update` desde el mismo punto inicial cumplen*

<!--en:b42bdd0e-->
**Demostración.** Sea $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$, y restemos la identidad de Taylor anterior de la actualización de la :eqref:`eq_mdl-ode-euler-update`:

<!--en:d1761ff8-->
Cada paso multiplica el error existente como máximo por $1 + hL$ y suma a lo sumo $Mh^2/2$. Al desplegar la recurrencia desde $\varepsilon_0 = 0$ se suma una serie geométrica:

<!--en:9a66f6c6-->
donde usamos $(1 + hL)^n \le e^{nhL} \le e^{LT}$. $\blacksquare$

<!--en:9273439c-->
Para $\dot x=x$ en $[0,1]$ tenemos $M=\max|\ddot x|=e$ y $L=1$, por lo que la cota es $\tfrac e2(e-1)h=2.3\,h$, frente al error verdadero $1.36\,h$: el orden correcto, pero con una constante pesimista. La estructura de la cota reaparece en todo solucionador. Un error local de orden $h^{p+1}$ por paso se convierte en un error global de orden $h^p$ tras $T/h$ pasos, inflado por el factor $e^{LT}$ que mide con qué intensidad amplifica la dinámica los errores anteriores. Un método con un error global de orden $h^p$ tiene **orden** $p$; Euler tiene orden $1$.

<!--en:019c23f2-->
El factor $e^{LT}$ es la parte tosca. La constante $L$ registra cuán empinado es el campo, pero no en qué dirección se inclina, de modo que la cota no distingue un campo que separa las trayectorias de uno que las acerca. Para la ecuación del cuenco $\dot x=-50x$ en $[0,1]$ el factor es $e^{50}\approx5\times10^{21}$, inútil para cualquier paso que pueda dar una computadora, aunque los pasos pequeños sigan bien el decaimiento. Un campo contractivo necesita un análisis propio, al que llegaremos después de elevar el orden.

<!--en:60d9f9de-->
## Métodos de Runge-Kutta

<!--en:276d4a4e-->
El método de Euler se compromete con la pendiente al inicio del paso mientras la trayectoria se curva y se aleja de ella. Los métodos de Runge-Kutta miden la pendiente en puntos interiores del paso y combinan esas mediciones. La :numref:`fig_mdl-dyn-solver-geometry` muestra un paso de tamaño $h=1$ en $\dot x=x$ desde $x=1$.

<!--en:7a3f026f-->
![Un paso de tamaño $h=1$ en $\dot x=x$ desde $x=1$. (a) El método de Euler sigue la pendiente inicial y llega a $2$. (b) El método del punto medio da medio paso solo para medir la pendiente allí, $1.5$, y llega a $2.5$. (c) RK4 mide cuatro pendientes, $1$, $1.5$, $1.75$ y $2.75$, las promedia con los pesos $\tfrac16(1,2,2,1)$ y llega a $2.708$; el valor exacto es $e=2.718$.](../img/mdl-dyn-solver-geometry.svg)

<!--en:30fba58b-->
### Punto medio, Heun y RK4

<!--en:3fb3d4fc-->
La mejora más sencilla, el **método del punto medio**, da medio paso de Euler solo para medir la pendiente allí y después da el paso real con esa pendiente. Si escribimos $\mathbf f(\mathbf x)$ para un campo que no depende del tiempo, el método es $\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \tfrac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$. Una sola línea de Taylor en una dimensión muestra por qué ayuda:

<!--en:9ac2361f-->
El desarrollo exacto es $x(t+h) = x + h\dot{x} + \tfrac{h^2}{2}\ddot{x} + O(h^3)$ con $\ddot{x} = \tfrac{d}{dt} f(x(t)) = f' f$, de modo que el término en $h^2$ ahora es correcto en lugar de faltar. El error local es $O(h^3)$ y el orden global es $2$, a cambio de dos evaluaciones del campo por paso.

<!--en:e7c79286-->
El método del punto medio dedica su primera evaluación a medio paso. En cambio, el **método de Heun** da un paso de prueba completo de Euler y promedia las pendientes en los dos extremos del paso:

<!--en:da5f42f5-->
Si el método del punto medio equivale a la regla del punto medio para una integral, este equivale a la regla del trapecio. La misma línea de Taylor le da el mismo orden $2$, con las mismas dos evaluaciones. De los dos, el método de Heun es el que conviene recordar, porque muchos muestreadores de difusión lo utilizan (:numref:`sec_diffusion-samplers`).

<!--en:7943ba0a-->
Cuatro mediciones de la pendiente dan lugar al método estándar de propósito general de la computación científica, el **método de Runge-Kutta clásico (RK4)**, que se remonta a Kutta en 1901:

<!--en:e6175620-->
La actualización promedia cuatro mediciones de la pendiente y da peso doble a las dos del punto medio. Estos son los pesos de la regla de Simpson, $\int_a^b g \approx \tfrac{b-a}{6}\bigl(g(a) + 4g(\tfrac{a+b}{2}) + g(b)\bigr)$, que integra polinomios cúbicos de forma exacta, con la contribución del punto medio repartida entre dos mediciones.

<!--en:811dac54-->
### La función de estabilidad

<!--en:0f1418a3-->
¿Por qué orden $4$? En un campo lineal la respuesta requiere un solo cálculo. Consideremos la ecuación escalar $\dot y=\lambda y$, con $\lambda$ real o complejo. Se conoce como la *ecuación de prueba* y representa a la vez todos los campos lineales: cada modo de $\dot{\mathbf x}=\mathbf A\mathbf x$ la satisface, donde $\lambda$ es un valor propio de $\mathbf A$ (:numref:`sec_mdl-odes-solvers`). Su solución exacta adquiere el factor $e^{h\lambda}$ al cabo de un tiempo $h$. Cada método multiplica $y$ por una función fija de $z=h\lambda$ en cada paso, y podemos comparar esa función con $e^z$.

<!--en:c529b63f-->
**Proposición (funciones de estabilidad).** *En la ecuación de prueba, con $z=h\lambda$, un paso de cada método multiplica $y$ por su **función de estabilidad** $R(z)$:*

<!--en:e2bd3ed2-->
**Demostración.** Para RK4, las cuatro mediciones son $k_1=\lambda y$, $k_2=\lambda y(1+\tfrac z2)$, $k_3=\lambda y(1+\tfrac z2+\tfrac{z^2}4)$ y $k_4=\lambda y(1+z+\tfrac{z^2}2+\tfrac{z^3}4)$, obtenida cada una al sustituir la anterior. La actualización es $y+\tfrac z6\left(6+3z+z^2+\tfrac{z^3}4\right)y$, que equivale al polinomio enunciado multiplicado por $y$. Para Euler es $y+zy$. Para el método del punto medio es $y+h\lambda(y+\tfrac z2y)$ y para Heun es $y+\tfrac z2(y+(1+z)y)$; ambos dan $(1+z+\tfrac{z^2}2)y$. $\blacksquare$

<!--en:606372e4-->
Cada $R$ es el polinomio de Taylor del factor exacto $e^z$, truncado en el orden del método. Para RK4, $e^z-R_{\textrm{RK4}}(z)=z^5/120+O(z^6)$, de modo que en esta ecuación un paso comete un error de $O(h^5)$ y $T/h$ pasos cometen un error de $O(h^4)$. En campos no lineales cuatro veces continuamente diferenciables y lipschitzianos en $\mathbf x$, una coincidencia más larga del desarrollo de Taylor produce los mismos órdenes: el método del punto medio y el de Heun tienen orden $2$, y RK4 tiene orden $4$ :cite:`Hairer.Norsett.Wanner.1993`. No demostramos este resultado: el desarrollo de cuatro evaluaciones anidadas ocupa varias páginas y aporta poco. La función de estabilidad es el concepto clave de esta sección. Lo cerca que sigue a $e^z$ en torno a $z=0$ determina la exactitud de un método, y lo grande que llega a ser lejos de cero decidirá qué pasos son estables.

<!--en:f6b8e29a-->
### Orden a igual costo

<!--en:4b9f8926-->
Queda por medir los órdenes y comparar los métodos con el mismo número de evaluaciones del campo. En código, los dos extremos de la familia ocupan solo unas pocas líneas cada uno para un campo `f` que no depende del tiempo.

<!--en:565e2302-->
En ejes log-log, $\textrm{error} \approx C h^p$ es una recta de pendiente $p$, por lo que las pendientes medidas deben ser $1$ y $4$. Lo comprobamos en la espiral $\dot{\mathbf x}=\mathbf A\mathbf x$ de la :numref:`fig_mdl-dyn-ode-field`, cuyos valores propios son $-0.5\pm\mathrm i$. Un punto sobre ella pierde longitud a razón de $\tfrac12$ mientras gira a velocidad unitaria, así que desde $\mathbf x_0=(2,0)$ el estado exacto en $T=2$ es $e^{-1}(2\cos 2,\,2\sin 2)=(-0.306,\,0.669)$, de longitud $0.736$ (:numref:`sec_mdl-odes-solvers`).

<!--en:2a614077-->
En un campo lineal podemos predecir tanto las constantes como las pendientes. En la espiral, un paso de cualquiera de los dos solucionadores es una rotación combinada con un cambio de escala, al igual que el movimiento exacto. Por tanto, un solucionador cuyo factor se desvía en cierta fracción en cada modo se desvía en esa misma fracción de la longitud $0.736$ del punto final exacto. Para Euler, esa fracción es la obtenida en la capitalización compuesta, $|\lambda T|^2/(2n)$. Aquí $|\lambda T|^2=5$, de modo que Euler debería desviarse en $2.5/n$ de la longitud, es decir, en $1.84/n$.

<!--en:ada0ab01-->
Para RK4, la fracción proviene de la función de estabilidad. Un paso se desvía en la fracción $|z|^5/120$, con $|z|=|\lambda T|/n=\sqrt5/n$, y los errores de $n$ pasos se suman. La suma equivale a $5^{5/2}/(120\,n^4)$ de la longitud, o $0.343/n^4$. La celda reduce el paso a la mitad seis veces, desde $8$ pasos hasta $512$.

<!--en:182a4789-->
Las pendientes ajustadas son $1.04$ y $4.02$, algo por encima de $1$ y $4$ porque el ajuste incluye pasos tan gruesos como $h=0.25$, donde los términos siguientes de los desarrollos aún cuentan. Con $512$ pasos los errores son $3.6\times10^{-3}$ y $5.0\times10^{-12}$, justo lo que predicen $1.84/n$ y $0.343/n^4$. Sin embargo, las pendientes ocultan el costo. RK4 evalúa el campo cuatro veces por paso, así que una comparación justa le asigna una cuarta parte de los pasos. Con las mismas $512$ evaluaciones del campo, es decir, $128$ pasos, RK4 alcanza $1.3\times10^{-9}$, seis órdenes de magnitud por debajo de Euler. Para igualar ese error, la ley $1.84/n$ de Euler exige más de mil millones de pasos. En general, un método de orden $p$ necesita un número de pasos proporcional a $\varepsilon^{-1/p}$ para lograr un error $\varepsilon$.

<!--en:55edef41-->
Los solucionadores prácticos también eligen el tamaño de paso sobre la marcha. Un *par encajado* como el de Dormand-Prince calcula soluciones de órdenes $4$ y $5$ a partir de las mismas evaluaciones y toma su diferencia como estimación del error local :cite:`Dormand.Prince.1980`. El solucionador acorta entonces el paso donde la estimación es grande y lo alarga donde es pequeña. El ejercicio :exref:`ex_mdl-odes-solvers-adaptive-steps` construye el controlador más sencillo de este tipo.

<!--en:6207ca76-->
Todos estos métodos comienzan cada paso desde cero y descartan las pendientes medidas en el paso anterior. Un método *multipaso* las conserva. El más sencillo, el **método de Adams-Bashforth** de dos pasos, evalúa el campo una vez por paso y extrapola a partir de las dos últimas lecturas:

<!--en:8f796d9e-->
La expresión entre corchetes es $\mathbf f(\mathbf x_n)+\tfrac12[\mathbf f(\mathbf x_n)-\mathbf f(\mathbf x_{n-1})]$, es decir, la recta que pasa por las dos lecturas prolongada medio paso más. Es una estimación de la pendiente en la mitad del paso siguiente, de modo que equivale al método del punto medio, pero con esa pendiente tomada de la memoria sin necesidad de una segunda evaluación: orden $2$ al costo de Euler. Se pierden dos cosas. El primer paso no tiene predecesor y debe darse con un método de un paso, y los pesos $\tfrac32$ y $-\tfrac12$ solo valen para pasos iguales y deben recalcularse cuando cambia el tamaño de paso. Cuando una evaluación consiste en una pasada por una red grande, el ahorro compensa ambos inconvenientes, y los muestreadores multipaso de la :numref:`sec_diffusion-samplers` se construyen sobre este paso.

<!--en:eaa695e8-->
## Rigidez y métodos implícitos

<!--en:eb60392d-->
El orden mide la exactitud de un paso cuando es pequeño. La estabilidad plantea
una pregunta distinta: si los errores de muchos pasos se atenúan o se
amplifican. Para Euler y RK4, la respuesta impone un límite al tamaño de paso,
por poca exactitud que necesitemos.

<!--en:ad8c863b-->
El sistema más pequeño que muestra el problema tiene dos modos desacoplados,
$\dot{\mathbf x}=\mathrm{diag}(-50,-1)\,\mathbf x$ desde $(1,1)$, que seguimos
hasta $T=1$. Para entonces, el modo rápido ha decaído hasta
$e^{-50}\approx10^{-22}$ y el lento se sitúa en $e^{-1}=0.368$. A partir de
$t\approx0.1$ solo queda el modo lento, y pasos de $h=0.1$ bastarían para
seguirlo bien. Sin embargo, la coordenada rápida sigue la ecuación del
comienzo, $\dot x=-50x$, y Euler la multiplica por $1-50h$ en cada paso
mientras dure la integración. Un sistema es **rígido** (en inglés, stiff)
cuando algunos valores propios de la matriz jacobiana tienen partes reales
negativas grandes en comparación con el ritmo al que varía la solución de
interés: un modo que ya desapareció hace tiempo sigue fijando el tamaño de
paso.

<!--en:10b3cea0-->
¿Qué pasos están permitidos? La función de estabilidad da la respuesta. En la
ecuación de prueba $\dot y=\lambda y$, cuya solución decae si y solo si
$\operatorname{Re}\lambda<0$, un método transforma $y_0$ en $R(z)^ny_0$ tras
$n$ pasos. Por tanto, el modo calculado decae si y solo si $|R(z)|<1$. Para
Euler hacia adelante esto equivale a $|1+z|<1$, y para un $\lambda<0$ real
resulta $-2<h\lambda<0$, o bien

<!--en:05b129df-->
Para el cuenco, $2/|\lambda|=2/50=0.04$ es la tasa de aprendizaje por encima de
la cual crecían los iterados del comienzo.

<!--en:e55b4c44-->
Por debajo de ese límite también obtenemos lo que le faltaba a la cota de error
del método de Euler: un análisis para un campo contractivo. Cada paso
multiplica ahora el error ya cometido por $|1+h\lambda|<1$, mientras que la
demostración general solo podía acotar este factor por $1+hL$. Para
$h\le1/|\lambda|$, la suma geométrica de aquella demostración se mantiene por
debajo de $1/(h|\lambda|)$, y la cota pasa a ser $Mh/(2|\lambda|)$: la cota
anterior sin su exponencial. Para la ecuación del cuenco desde $x_0=1$, donde
$M=2500$, esto da $25\,h$, a menos de un factor de tres del error verdadero.

<!--en:19b1ec62-->
### Euler hacia atrás

<!--en:31d5282a-->
Acortar el paso es una salida. La otra parece extraña al principio: dar el paso
de Euler con la pendiente al *final* del paso,

<!--en:06eda6da-->
Este es el método de **Euler hacia atrás** (en inglés, backward Euler). La
incógnita $\mathbf x_{n+1}$ aparece en ambos lados, un inconveniente que
dejaremos para después de ver lo que logra el método.

<!--en:1b9fb10a-->
**Proposición (Euler hacia atrás es estable para todo paso).** *En la ecuación
de prueba con $\operatorname{Re}\lambda<0$, Euler hacia atrás tiene la función
de estabilidad $R(z)=1/(1-z)$, y $|R(z)|<1$ para todo paso $h>0$.*

<!--en:a485a3d3-->
**Demostración.** Un paso es $y_{n+1}=y_n+h\lambda y_{n+1}$, por lo que
$y_{n+1}=y_n/(1-z)$, y
$|1-z|\ge\operatorname{Re}(1-z)=1-\operatorname{Re}z>1$ cuando
$\operatorname{Re}z<0$. $\blacksquare$

<!--en:37d55f17-->
El motivo se entiende sin necesidad de álgebra. Euler hacia adelante extrapola
con la pendiente del punto donde se encuentra, y en un modo abrupto esa
pendiente, mantenida durante un paso largo, lo lleva mucho más allá de cero.
Euler hacia atrás busca el punto cuya propia pendiente conduce de vuelta al
punto actual. Un punto que casi ha decaído apenas tiene pendiente, de modo que
ningún paso es lo bastante largo para sobrepasar el cero.

<!--en:6a77b7b3-->
Pasemos ahora al inconveniente: el campo se evalúa en un punto que aún no se
conoce, de modo que cada paso requiere resolver una ecuación, un sistema lineal
cuando el campo es lineal y unas pocas iteraciones de Newton en caso contrario
(ejercicio :exref:`ex_mdl-odes-solvers-stiff-newton`). Estos métodos se llaman
*implícitos*; Euler y RK4, que calculan el nuevo estado mediante una fórmula,
son *explícitos*. Un paso implícito justifica el costo de resolver la ecuación
cuando es la estabilidad, y no la exactitud, la que fijaría el paso de un
método explícito.

<!--en:dfc130dd-->
Ejecutamos ahora ambos métodos sobre el sistema de dos modos con cinco tamaños
de paso, usando en Euler hacia atrás una resolución de sistema lineal por paso.
Podemos predecir la primera fila: con $h=0.1$, Euler hacia adelante multiplica
la coordenada rápida por $1-5=-4$ diez veces.

<!--en:1efc0272-->
Con $h=0.1$, ambos métodos aproximan el modo lento con un margen de alrededor
del $5\%$ respecto al valor verdadero ($0.349$ y $0.386$ frente a $0.368$), lo
bastante exacto para muchos fines. Sin embargo, Euler hacia adelante devuelve
$4^{10}\approx10^6$ para la componente rápida, cuyo valor real es $10^{-22}$.
Con $h=0.05$, su factor es el $-1.5$ del comienzo, aplicado veinte veces. Con
$h=0.04$, el factor es $-1$, de modo que la componente rápida cambia de signo en
cada paso y nunca se reduce. (El cero de la fila $h=0.02$ es exacto: allí
$1-50h=0$, y un solo paso elimina el modo rápido). Euler hacia adelante
necesita $h<0.04$, un paso con el que el modo lento ya tiene un error cercano
al $2\%$. Pedíamos un $5\%$, y la estabilidad nos obligó a calcular un $2\%$.

<!--en:ae40c71a-->
Euler hacia atrás es estable para cualquier tamaño de paso. Su error en el modo
lento es el error $O(h)$ de un método de primer orden, por lo que la
estabilidad no aporta exactitud.

<!--en:fded8e25-->
### Regiones de estabilidad

<!--en:c5efb513-->
Euler hacia adelante tiene un límite para el tamaño de paso y Euler hacia atrás
no tiene ninguno. ¿Dónde se sitúan los demás métodos? Una representación del
plano $z$ los muestra todos a la vez. La **región de estabilidad** de un método
es el conjunto $\{z:|R(z)|<1\}$ donde su actualización decae. Un método es
**A-estable** si su región contiene todo el semiplano izquierdo abierto
$\operatorname{Re}z<0$: hace que todo modo decreciente decaiga, sea cual sea
el paso :cite:`Dahlquist.1963`. Euler hacia atrás es A-estable, ya que su
región es todo lo que queda fuera del disco unitario cerrado centrado en $+1$.

<!--en:a0efdaf4-->
La :numref:`fig_mdl-dyn-stability-regions` señala estos ejemplos. El paso
$h=0.05$ del comienzo en $\dot x=-50x$ corresponde al punto $z=-2.5$, fuera del
disco de Euler, y $h=0.01$ corresponde a $z=-0.5$, dentro de él. La espiral,
con $\lambda=-0.5\pm\mathrm i$, da $|1+z|^2=(1-h/2)^2+h^2$, que es menor que
$1$ si y solo si $h<0.8$; en $h=0.8$, sus dos puntos $-0.4\pm0.8\,\mathrm i$
se encuentran sobre la circunferencia. Una rotación pura sitúa $z$ sobre el eje
imaginario, que solo toca el disco de Euler en el origen, por lo que Euler
hacia adelante hace crecer una oscilación sin amortiguación para cualquier
tamaño de paso (ejercicios :exref:`ex_mdl-odes-solvers-rotating-modes` y
:exref:`ex_mdl-odes-solvers-symplectic-euler`). El paso exacto $e^{z}$ de la
:numref:`subsec_mdl-ode-driven-linear` tiene módulo menor que uno en todo el
semiplano izquierdo, un comportamiento que Euler hacia atrás imita y Euler
hacia adelante no.

<!--en:88e11a72-->
![Regiones de estabilidad en el plano complejo de $z = h\lambda$ para la ecuación de prueba $\dot{y} = \lambda y$; un modo decreciente se sitúa en el semiplano izquierdo. Euler hacia adelante solo decae dentro del disco $\lvert 1 + z \rvert < 1$, cuya intersección con el eje real es $-2 < h\lambda < 0$; RK4 lo amplía a una región lobulada que alcanza $\approx -2.79$ sobre el eje real; Euler hacia atrás es estable en todo el plano salvo en el disco centrado en $+1$, en particular en todo el semiplano izquierdo, lo que constituye la A-estabilidad. Los puntos marcados son el paso $h=0.05$ del comienzo, su paso $h=0.01$ y la espiral en $h=0.8$, en el borde del disco de Euler.](../img/mdl-dyn-stability-regions.svg)

<!--en:16211bed-->
Ningún método de Runge-Kutta explícito es A-estable, por muchas etapas que
tenga. Su función $R$ es un polinomio (ejercicio
:exref:`ex_mdl-odes-solvers-rotating-modes`), y todo polinomio no constante
crece sin límite a medida que $z$ avanza por el eje real negativo. Por tanto,
un orden mayor no resuelve la rigidez. La región de RK4 termina sobre el eje
real en $z=-2.79$, la raíz negativa de $R_{\textrm{RK4}}(z)=1$. En la ecuación
del cuenco permite $h<2.79/50=0.056$, frente al $0.04$ de Euler, y evalúa el
campo cuatro veces por paso. Por eso se reservan los métodos implícitos para
campos rígidos, mientras que los explícitos son la opción habitual en los demás
casos. El campo rígido que quienes leen este libro encontrarán con mayor
frecuencia es el gradiente de una pérdida cuya curvatura es grande en unas
direcciones y pequeña en otras.

<!--en:cfd6ef4d-->
## El descenso de gradiente como método numérico

<!--en:b47892d7-->
En la introducción tratamos una sola coordenada. Con varias, el mismo factor
aparece una vez por cada valor propio de la hessiana. Descender de forma
continua sobre una pérdida $\mathcal L$, siempre en la dirección del gradiente
negativo, constituye el **flujo de gradiente**

<!--en:9553715e-->
un campo que se anula en los puntos críticos de $\mathcal L$ y a lo largo de
cuyas trayectorias la pérdida solo disminuye:
$\tfrac{d}{dt}\mathcal L(\mathbf{x}(t)) = \nabla \mathcal L^\top \dot{\mathbf{x}} = -\|\nabla \mathcal L\|^2 \le 0$.
El descenso de gradiente con tasa de aprendizaje $\eta$,
$\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla \mathcal L(\mathbf{x}_k)$,
es el método de Euler hacia adelante de la :eqref:`eq_mdl-ode-euler-update`
aplicado a este flujo con $h = \eta$.

<!--en:851035c2-->
En la :numref:`sec_mdl-gradient-based-optimization` dedujimos el límite superior
de la tasa de aprendizaje $\eta<2/\lambda_{\max}(\mathbf H)$ en una función
cuadrática con hessiana $\mathbf H$ y estudiamos la velocidad por debajo de ese
límite. No repetiremos el estudio de la velocidad, pero volveremos a deducir el
límite en tres flechas, porque el camino hasta él es precisamente lo que aporta
la perspectiva de los métodos numéricos. Denotemos por
$\boldsymbol\delta=\mathbf x-\mathbf x^\star$ el desplazamiento desde un mínimo
$\mathbf x^\star$ con hessiana $\mathbf H$. Cerca del mínimo el flujo se
linealiza y cada valor propio $\lambda_i$ de $\mathbf H$ se convierte en un modo
que decae a tasa $-\lambda_i$, una copia de la ecuación de prueba:

<!--en:f96333d6-->
El límite de la tasa de aprendizaje es, por tanto, la frontera del disco de
estabilidad de Euler, que el modo más empinado alcanza en
$z=-\eta\lambda_{\max}=-2$. La primera flecha mantiene fija la hessiana, de
modo que este límite se refiere a una función cuadrática. En una red, la
hessiana cambia durante el entrenamiento y una ejecución por encima del límite a
menudo no diverge: su mayor valor propio vuelve hacia $2/\eta$ y la pérdida
sigue disminuyendo a largo plazo, aunque no en cada paso
(:numref:`subsec_mdl-edge-of-stability`).

<!--en:71f04f56-->
Si esta interpretación es correcta, el límite proviene del método de Euler y
otro método numérico debe tener un límite distinto. Pongamos a prueba esta
predicción en el valle sobre el que la :numref:`sec_mdl-gradient-based-optimization`
hace un barrido de valores de la tasa de aprendizaje,
$\mathcal L(\mathbf x)=\tfrac12\mathbf x^\top\mathbf H\mathbf x$ con
$\mathbf H=\mathrm{diag}(10,1)$ (en esa sección aparece primero la coordenada
plana). Su flujo de gradiente $\dot{\mathbf x}=-\mathbf H\mathbf x$ tiene un
modo empinado con tasa $-10$ y uno plano con tasa $-1$. Desde $(1,1)$ damos
$100$ pasos de tamaño $\eta$ con tres métodos. Euler hacia adelante es el
descenso de gradiente, con su límite en $2/10=0.2$. RK4 evalúa el gradiente
cuatro veces por paso y, dado que su región alcanza $-2.79$ en el eje real
(:numref:`fig_mdl-dyn-stability-regions`), su límite debería ser $0.279$. Euler
hacia atrás, $\mathbf x_{k+1}=(\mathbf I+\eta\mathbf H)^{-1}\mathbf x_k$, no
debería tener ninguno. Para cada ejecución, la celda imprime los factores por
los que un paso multiplica los dos modos, $R(-10\eta)$ y $R(-\eta)$, y la
longitud del iterado al cabo de los $100$ pasos. Los factores se miden al
aplicar un paso a la matriz identidad.

<!--en:fc2b09ff-->
Cada método tiene su propio límite, allí donde termina su región de estabilidad.
Euler hacia adelante converge en $\eta=0.19$, con un factor de $-0.9$ en el modo
empinado, y diverge en $\eta=0.21$, con $-1.1$. RK4 todavía converge en
$\eta=0.27$ y diverge en $0.29$. Euler hacia atrás converge en $\eta=0.25$, por
encima del límite del descenso de gradiente, y en $\eta=25$, muy por encima de
ambos, donde sus factores son $0.004$ y $0.038$ y cien pasos no dejan nada
medible del iterado. Al comienzo nos preguntábamos cuál es el problema, si no es
la pérdida. La respuesta es que el límite es un cociente. La pérdida aporta el
denominador, $\lambda_{\max}$, y el método numérico aporta el numerador, que es
$2$ para Euler hacia adelante y $2.79$ para RK4. Euler hacia atrás no tiene
límite alguno.

<!--en:ff23c38a-->
¿Deberíamos entonces entrenar con RK4? No. Su límite es $1.4$ veces mayor y cada
paso requiere cuatro gradientes, por lo que cada gradiente hace avanzar el flujo
como máximo $0.07$, frente a $0.2$ en el descenso de gradiente. Los gradientes
adicionales sirven para seguir más de cerca la trayectoria del flujo de
gradiente, pero a un optimizador no le sirve de nada la trayectoria: lo que
busca es el punto donde termina. Además, apartarse de la trayectoria no es solo
un error. Hasta segundo orden en $\eta$, los iterados del descenso de gradiente
siguen el flujo de una pérdida modificada que penaliza los gradientes grandes,
de modo que el error que comete Euler como método numérico actúa como
regularizador (ejercicio
:exref:`ex_mdl-odes-solvers-implicit-gradient-regularization`).

<!--en:07317821-->
Los dos métodos también fallan de distinta manera. El factor del modo empinado
de Euler sale del intervalo estable por $-1$, y el iterado salta de un lado a
otro del fondo del valle y cae cada vez más alto. El factor de RK4 es positivo
en todo el eje real y sale por $+1$: en $\eta=0.29$ vale $1.187$, y el iterado
se aleja del mínimo sin cambiar de signo ni una sola vez. El zigzag también es
propio del método de Euler. El momentum, su remedio habitual, resuelve una
ecuación diferente: la bola pesada de Polyak discretiza
$m\ddot{\mathbf x}+c\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$, el
movimiento de una bola con masa y fricción :cite:`Polyak.1964` (ejercicio
:exref:`ex_mdl-odes-solvers-heavy-ball-ode`).

<!--en:59ac732b-->
Euler hacia atrás no hace más que mejorar al crecer el paso, ya que sus factores
$1/(1+\eta\lambda_i)$ disminuyen. La dificultad reside en resolver la ecuación
de cada paso. Su actualización
$\mathbf x_{k+1}=\mathbf x_k-\eta\nabla\mathcal L(\mathbf x_{k+1})$ indica que
el gradiente de
$\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$ se anula en
$\mathbf x_{k+1}$, lo que, para una pérdida convexa, lo convierte en el paso
proximal $\mathrm{prox}_{\eta\mathcal L}(\mathbf x_k)$ de la
:numref:`subsec_mdl-proximal-operators`, aplicado a la propia pérdida. En nuestra
función cuadrática esto se reduce a un único sistema lineal. En una red supone
un problema de optimización propio en cada paso y, para valores grandes de
$\eta$, es el mismo problema que queríamos resolver desde el principio.

<!--en:326727c5-->
El valle es el sistema rígido de la :numref:`sec_mdl-stiffness-implicit` en una
versión más suave, con tasas $10$ y $1$ en lugar de $50$ y $1$, y con $\eta$ en
lugar de $h$. Para cualquier $\eta<0.2$, el factor $1-\eta$ del descenso de
gradiente en el modo plano se mantiene por encima de $0.8$ (la tabla muestra
$0.81$ en $\eta=0.19$), de modo que la dirección plana pierde menos de una
quinta parte de su longitud por paso, por bien que avance la dirección empinada.
En general, pierde menos que la fracción $2\lambda_{\min}/\lambda_{\max}$, es
decir, una parte de cada quinientas cuando el número de condición es $1000$. La
estabilidad fija $\eta$ a través de $\lambda_{\max}$, y luego $\lambda_{\min}$
determina la velocidad; así pues, el número de condición de la hessiana es la
rigidez del flujo de gradiente. En una función cuadrática, una tasa de
aprendizaje divergente es una inestabilidad del método numérico.

<!--en:6a75e3de-->
En esta sección conocíamos los valores propios de cada campo antes de dar el
primer paso, porque habíamos escrito el campo nosotros mismos. Un campo definido
por una red no viene con esa lista. La :numref:`sec_mdl-neural-odes-cnf` toma un
campo aprendido como el propio modelo, con capas que hacen las veces de pasos de
Euler, y analiza cómo se entrena un modelo así y qué efecto tiene sobre una
densidad de probabilidad.

<!--en:30ac03ff-->
## Resumen

<!--en:3d6884e8-->
Un solucionador numérico sustituye una trayectoria por pasos y se evalúa
mediante dos propiedades. Su orden $p$ indica con qué rapidez disminuye el
error al reducir el paso: un error local $O(h^{p+1})$ se acumula en un error
global $O(h^p)$, con $p=1$ para Euler y $p=4$ para RK4. Su región de
estabilidad indica qué pasos no se disparan: Euler hacia adelante requiere
$|1+h\lambda|<1$, Euler hacia atrás es estable en todo el semiplano izquierdo y
resuelve una ecuación en cada paso, y un sistema es rígido cuando un modo
rápido que ya ha decaído hace tiempo sigue imponiendo el tamaño de paso. En un
campo lineal, ambas propiedades se leen en la función de estabilidad
$R(h\lambda)$, el factor por el que un paso multiplica cada modo. El descenso
de gradiente equivale a Euler hacia adelante sobre
$\dot{\mathbf x}=-\nabla\mathcal L$, de modo que su límite
$\eta<2/\lambda_{\max}(\mathbf H)$ es la frontera de la región de Euler y el
mal condicionamiento equivale a la rigidez.

<!--en:2294243a-->
## Ejercicios

<!--en:34455f45-->
1. [code] **Tamaño de paso adaptativo.** ● Un par encajado estima el error
   local a partir de dos métodos de distinto orden. El par más sencillo usa
   las etapas $\mathbf{k}_1 = \mathbf{f}(\mathbf{x})$ y
   $\mathbf{k}_2 = \mathbf{f}(\mathbf{x} + h\mathbf{k}_1)$ del método de Heun:
   el valor de Euler $\mathbf{x} + h\mathbf{k}_1$ y el valor de Heun
   $\mathbf{x} + \tfrac{h}{2}(\mathbf{k}_1 + \mathbf{k}_2)$ difieren en
   $\Delta = \tfrac{h}{2}\|\mathbf{k}_2 - \mathbf{k}_1\|$. Un controlador
   acepta el paso, conservando el valor de Heun, cuando $\Delta \le \texttt{tol}$,
   y en cualquier caso continúa con el tamaño de paso

   $$
   h \leftarrow h \min\!\Big(2,\ \max\!\big(0.2,\ 0.9\sqrt{\texttt{tol}/\Delta}\,\big)\Big).
   $$

    1. ¿Qué orden del error local supone el exponente $1/2$?
    1. Implemente el controlador partiendo de $h = 0.1$ y acortando el último
       paso para que termine en $T$. Integre el campo en espiral `f` desde
       `x0` hasta $T = 2$ para $\texttt{tol} = 10^{-2}, 10^{-3}, \ldots, 10^{-6}$.
       Cuente las evaluaciones del campo, incluidas las de los pasos
       rechazados, y compare el error respecto al punto final exacto `x_true`.
       ¿Cómo escala el número de evaluaciones con $\texttt{tol}$?
    1. Integre el campo de `A_stiff` desde $(1, 1)$ hasta $T = 10$ con
       $\texttt{tol} = 10^{-3}$ y represente los tamaños de paso aceptados
       frente al tiempo. ¿En qué valor se estabilizan después de que el modo
       rápido ha decaído? Explique ese valor mediante la función de estabilidad
       de Heun $1 + z + z^2/2$ de la :eqref:`eq_mdl-ode-stability-function`.
   :exlabel:`ex_mdl-odes-solvers-adaptive-steps`

<!--en:2313d4b8-->
1. **Modos rotatorios.** ● El ejemplo rígido tiene valores propios reales. Un
   valor propio complejo $\lambda$ interviene a través de $z = h\lambda$, la
   coordenada de la :numref:`fig_mdl-dyn-stability-regions`, y su parte
   imaginaria puede decidir si un paso es estable.
    1. Para el campo en espiral de la :numref:`fig_mdl-dyn-ode-field`, con
       valores propios $-0.5 \pm \mathrm i$, en el texto vimos que Euler hacia
       adelante decae para $h < 0.8$. Halle el mayor paso de este tipo para el
       método de Heun a partir de su función de estabilidad en la
       :eqref:`eq_mdl-ode-stability-function` (la condición es una ecuación
       cúbica en $h$; resuélvala numéricamente), y también para RK4. El método
       de Heun evalúa el campo dos veces por paso y RK4 cuatro veces. ¿Cuál de
       los tres métodos avanza más tiempo por evaluación del campo sin crecer?
    1. Para el campo rotacional
       $\dot{\mathbf{x}} = \left(\begin{smallmatrix}0&-b\\b&0\end{smallmatrix}\right)\mathbf{x}$,
       demuestre que Euler hacia adelante multiplica $\|\mathbf{x}\|$ por
       $\sqrt{1 + h^2 b^2}$ en cada paso y que Euler hacia atrás lo divide por
       el mismo factor. ¿Por qué factor modifica cada método $\|\mathbf{x}\|$
       tras una vuelta completa, es decir, $2\pi/(hb)$ pasos, cuando $hb = 0.1$?
    1. La función de estabilidad de RK4 es la última fórmula de la
       :eqref:`eq_mdl-ode-stability-function`, y su módulo al cuadrado sobre el
       eje imaginario determina la rotación. Demuestre que
       $|R(\mathrm iy)|^2 = 1 - y^6/72 + y^8/576$ para $y$ real, y halle el
       intervalo de $hb$ en el que RK4 no amplifica la rotación.
    1. Un método de Runge-Kutta explícito de $s$ etapas calcula
       $\mathbf{k}_i = \mathbf{f}\big(\mathbf{x}_n + h\sum_{j<i} a_{ij}\mathbf{k}_j\big)$
       para $i = 1, \ldots, s$ y
       $\mathbf{x}_{n+1} = \mathbf{x}_n + h\sum_{i} b_i\mathbf{k}_i$, como hace
       RK4 en la :eqref:`eq_mdl-ode-rk4-update`. Demuestre que su función de
       estabilidad es un polinomio en $z$ de grado a lo sumo $s$. ¿Por qué
       descarta esto la A-estabilidad para los métodos explícitos?
   :exlabel:`ex_mdl-odes-solvers-rotating-modes`

<!--en:26e4fb3e-->
1. [code] **Pasos implícitos en un campo no lineal rígido.** ● El sistema
   rígido del texto es lineal y diagonal, de modo que cada paso de Euler hacia
   atrás requería resolver un sistema lineal. Considere en su lugar el péndulo
   amortiguado $\dot\phi=\omega$, $\dot\omega=-\sin\phi-c\,\omega$ de la
   :numref:`subsec_mdl-ode-linearization` con amortiguamiento fuerte $c=50$,
   desde $(\phi,\omega)=(1,0)$ hasta $T=2$.
    1. Calcule los valores propios de su matriz jacobiana
       $\mathbf J(\phi,\omega)=\left(\begin{smallmatrix}0&1\\-\cos\phi&-c\end{smallmatrix}\right)$
       en el punto inferior, $(0,0)$, y los límites de tamaño de paso que
       imponen a Euler hacia adelante y a RK4.
    1. Demuestre que, tras el transitorio rápido, el movimiento satisface de
       forma aproximada $\dot\phi=-\sin\phi/c$, y calcule $\phi(2)$ a partir de
       esta ecuación unidimensional.
    1. Un paso de Euler hacia atrás resuelve
       $\mathbf g(\mathbf y)=\mathbf y-\mathbf x_n-h\mathbf f(\mathbf y)=\mathbf 0$
       para $\mathbf y=\mathbf x_{n+1}$. Escriba la iteración de Newton
       $\mathbf y\leftarrow\mathbf y-(\mathbf I-h\mathbf J(\mathbf y))^{-1}\mathbf g(\mathbf y)$
       correspondiente e implemente Euler hacia atrás con tres iteraciones de
       Newton por paso, partiendo de $\mathbf x_n$.
    1. Ejecute Euler hacia adelante, RK4 y Euler hacia atrás con $n=20$, $33$,
       $36$ y $100$ pasos iguales ($h=0.1$, $0.061$, $0.056$ y $0.02$), frente
       a una referencia calculada con `rk4` y $2^{16}$ pasos. ¿Qué ejecuciones
       se disparan? ¿Lo predicen los límites del apartado a? A continuación,
       halle para cada método el menor $n$ con un error en el punto final
       inferior a $10^{-4}$ y cuente las evaluaciones del campo y de la matriz
       jacobiana que requiere. ¿Para qué método fija $n$ la exactitud y para
       cuál la estabilidad?
   :exlabel:`ex_mdl-odes-solvers-stiff-newton`

<!--en:b151aa68-->
1. [code] **Euler simpléctico y descomposición.** ● El oscilador armónico
   $\dot q=p$, $\dot p=-q$ conserva $q^2+p^2$. Euler hacia adelante se aleja en
   espiral de sus órbitas circulares y Euler hacia atrás cae en espiral hacia el
   interior. La actualización de *Euler simpléctico* avanza $q$ con el valor
   anterior de $p$ y luego $p$ con el nuevo valor de $q$:
   $q_{n+1}=q_n+hp_n$, $p_{n+1}=p_n-hq_{n+1}$.
    1. Escriba la actualización como una matriz $\mathbf S_h$ que actúa sobre
       $(q,p)$ y demuestre que $\det\mathbf S_h=1$ para todo $h$, de modo que
       conserva el área igual que el flujo exacto, mientras que la matriz de
       Euler hacia adelante tiene determinante $1+h^2$.
    1. Demuestre que los valores propios de $\mathbf S_h$ son distintos y están
       sobre la circunferencia unidad si y solo si $0<h<2$. ¿Qué ocurre en
       $h=2$ y para $h>2$?
    1. Demuestre que la actualización conserva exactamente $q^2+p^2+hqp$. ¿Qué
       forma tiene su conjunto de nivel que pasa por $(1,0)$ y cuánto puede
       alejarse del origen la órbita calculada para $h=0.5$ y para $h=1$?
       (Pista: los ejes de la forma cuadrática tienen longitudes en razón
       $\sqrt{(2+h)/(2-h)}$).
    1. Integre desde $(1,0)$ hasta $T=200$ con Euler hacia adelante, Euler
       hacia atrás y Euler simpléctico para $h=0.1$ y $h=1$, e indique el mayor
       y el menor valor de $\|(q,p)\|$ a lo largo de cada ejecución.
    1. La actualización es el flujo exacto de $\dot q=p$ con $p$ fijo durante
       un tiempo $h$, seguido del flujo exacto de $\dot p=-q$ con $q$ fijo.
       Escriba los dos generadores $\mathbf P$ y $\mathbf Q$, cuya suma es la
       matriz del oscilador, calcule $e^{h\mathbf P}$, $e^{h\mathbf Q}$ y
       $e^{h(\mathbf P+\mathbf Q)}$, y demuestre que
       $e^{h\mathbf Q}e^{h\mathbf P}=\mathbf S_h$ difiere de
       $e^{h(\mathbf P+\mathbf Q)}$ en términos de orden $h^2$. La forma
       cerrada de la espiral en la :numref:`sec_mdl-odes-solvers` descompuso
       una exponencial sin error alguno. ¿Qué propiedad utilizada allí falla
       aquí? La descomposición simétrica
       $e^{h\mathbf Q/2}e^{h\mathbf P}e^{h\mathbf Q/2}$ es el integrador
       *leapfrog* del Monte Carlo hamiltoniano :cite:`Neal.2011`; ¿cuál es su
       orden?
   :exlabel:`ex_mdl-odes-solvers-symplectic-euler`

<!--en:2302f9cb-->
1. [code] **Regularización implícita del gradiente.** ●● El descenso de
   gradiente equivale a Euler hacia adelante sobre el flujo de gradiente
   (:numref:`sec_mdl-gd-as-solver`), por lo que cada paso se aparta del flujo
   de $\mathcal L$ en $O(\eta^2)$. El análisis del error hacia atrás busca un
   campo modificado $\tilde{\mathbf{f}} = \mathbf{f} + \eta\mathbf{f}_1$ cuyo
   flujo exacto al cabo de un tiempo $\eta$ coincida con un paso de Euler hasta
   $O(\eta^3)$. :citet:`Barrett.Dherin.2021` hallan que, para el descenso de
   gradiente, este campo vuelve a ser un campo gradiente, correspondiente a la
   pérdida modificada

   $$
   \tilde{\mathcal L}(\mathbf{x}) = \mathcal L(\mathbf{x}) + \frac{\eta}{4}\|\nabla \mathcal L(\mathbf{x})\|^2 .
   $$

    1. Desarrolle el flujo exacto de $\tilde{\mathbf{f}}$ durante un tiempo
       $\eta$ hasta segundo orden y demuestre que
       $\mathbf{f}_1 = -\tfrac12(\partial\mathbf{f}/\partial\mathbf{x})\,\mathbf{f}$.
       Deduzca $\tilde{\mathcal L}$ para $\mathbf{f} = -\nabla \mathcal L$.
       ¿Qué regiones del espacio de parámetros penaliza el término añadido?
    1. Para $\mathcal L(x) = \tfrac{\lambda}{2}x^2$ con $0 < \eta\lambda < 1$,
       demuestre que los iterados del descenso de gradiente se sitúan
       exactamente sobre el flujo de gradiente de $\tfrac{\tilde{\lambda}}{2}x^2$
       con $\tilde{\lambda} = -\log(1 - \eta\lambda)/\eta$. Desarrolle
       $\tilde{\lambda}$ en potencias de $\eta$ y compárelo con la curvatura de
       $\tilde{\mathcal L}$.
    1. El descenso de gradiente sobre esta función cuadrática sigue
       convergiendo para $1 < \eta\lambda < 2$, con iterados que alternan de
       signo. Las trayectorias de un campo autónomo escalar con constante de
       Lipschitz no pueden cruzarse, de modo que la aplicación de tiempo $\eta$
       de dicho campo conserva el orden. Concluya que ningún campo de ese tipo
       toma los valores de los iterados en los instantes $k\eta$. Para una
       función cuadrática con hessiana $\mathbf H$ en $d$ dimensiones,
       demuestre que, para todo punto inicial con componente a lo largo del
       vector propio principal, los iterados no se sitúan sobre el flujo de
       ningún campo gradiente
       $-\nabla\big(\tfrac12\mathbf{x}^\top\tilde{\mathbf H}\mathbf{x}\big)$
       en cuanto $\eta \ge 1/\lambda_{\max}(\mathbf H)$.
    1. Para $\mathcal L(x) = x^4/4 + x^2/2$ y $x_0 = 1.5$, ejecute el descenso
       de gradiente hasta $T = 1$ con $\eta = 0.1, 0.05, 0.025, 0.0125$.
       Calcule los flujos de gradiente de $\mathcal L$ y de
       $\tilde{\mathcal L}$ hasta $T = 1$ con `rk4` y muchos pasos, el segundo
       por separado para cada $\eta$. Ajuste las pendientes de los dos errores
       en el punto final del descenso de gradiente frente a $\eta$.
   :exlabel:`ex_mdl-odes-solvers-implicit-gradient-regularization`

<!--en:de4ebfaa-->
1. **Bola pesada como ODE discretizada.** ● El momentum de bola pesada
   $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla \mathcal L(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$
   discretiza la ecuación
   $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})$
   de una bola de masa $m$ y fricción $c$.
    1. Sustituya $\ddot{\mathbf{x}}(t_k)$ por la diferencia central
       $(\mathbf{x}_{k+1} - 2\mathbf{x}_k + \mathbf{x}_{k-1})/h^2$ y
       $\dot{\mathbf{x}}(t_k)$ por la diferencia hacia atrás
       $(\mathbf{x}_k - \mathbf{x}_{k-1})/h$. Demuestre que se obtiene la
       actualización de bola pesada y exprese $\eta$ y $\beta$ en función de
       $m$, $c$ y $h$.
    1. Para $\mathcal L(x) = \tfrac{\lambda}{2}x^2$, la ODE es un oscilador
       amortiguado, críticamente amortiguado cuando $c = 2\sqrt{m\lambda}$.
       Exprese esta condición en función de $\eta$, $\beta$ y $\lambda$. La
       recurrencia de bola pesada está críticamente amortiguada cuando su
       polinomio característico $z^2 - (1 + \beta - \eta\lambda)z + \beta$
       tiene una raíz doble. Halle el valor correspondiente de $\beta$ y
       compare ambas condiciones cuando $\eta\lambda$ es pequeño.
    1. La recurrencia de bola pesada sobre esta función cuadrática converge si
       y solo si $0 < \eta\lambda < 2(1 + \beta)$ para $0 \le \beta < 1$ (el
       ejercicio
       :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a
       de la :numref:`sec_mdl-gradient-based-optimization` pide demostrarlo).
       Traduzca la condición a una sobre $h$, $m$, $c$ y $\lambda$. La ODE
       decae para todo $\lambda > 0$, pero su discretización no. ¿Cuál es el
       mayor paso estable $h$ cuando $c \to 0$, expresado mediante la
       frecuencia angular $\sqrt{\lambda/m}$ del oscilador? ¿Qué valor propio
       de la hessiana de una función cuadrática mal condicionada fija el límite
       del paso?
   :exlabel:`ex_mdl-odes-solvers-heavy-ball-ode`

<!--en:c211ac20-->
[Discusiones](https://d2l.discourse.group/t/36897)

<!--en:bbb83c9e-->
Solucionadores numéricos de ecuaciones diferenciales ordinarias: exactitud, rigidez y optimización<br>**Euler y Runge-Kutta · error local frente a error global · función de estabilidad R(z) · rigidez y A-estabilidad · descenso de gradiente**

<!--en:ba7c2bbb-->
::: {.slide title="Por qué el descenso de gradiente se dispara en un cuenco sencillo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:7ea217b6-->
Cuando una ejecución de entrenamiento diverge con una tasa de aprendizaje $\eta$ grande, resulta tentador culpar a una superficie de la función de pérdida patológica. Sin embargo, la divergencia ocurre en la parábola convexa más sencilla $\mathcal{L}(x) = 25x^2$:

<!--en:0d986400-->
- **Descenso de gradiente como método de Euler:** La actualización $x_{k+1} = x_k - \eta \cdot 50x_k = (1 - 50\eta)x_k$ es un paso de Euler hacia adelante de tamaño $h = \eta$ sobre la ecuación diferencial ordinaria de flujo de gradiente $\dot{x} = -50x$.

<!--en:908210d3-->
- **Flujo exacto frente a pasos discretos:** La trayectoria continua verdadera $x(t) = e^{-50t}x_0$ decae monótonamente a cero desde cualquier punto inicial.

<!--en:bb99b826-->
- **Inestabilidad por tamaño de paso:** Con $h = 0.01$, Euler multiplica por $1 - 50(0.01) = 0.5$ y converge; con $h = 0.05$, el flujo exacto se reduce en un factor $e^{-2.5} \approx 0.082$, pero Euler multiplica por $1 - 50(0.05) = -1.5$, cambia de signo y se dispara.

<!--en:a82f52d0-->
La ecuación diferencial $\dot{x} = -50x$ es completamente estable; los **pasos numéricos** son inestables siempre que $h > 2/50 = 0.04$.

<!--en:07faf183-->
::: {.slide title="Euler hacia adelante como interés compuesto en un campo vectorial"}

<!--en:b9a796ef-->
[Solucionador de primer orden]{.kicker}

<!--en:5c8283f8-->
Con tamaño de paso $h = T/n$ e instantes de la malla $t_n = nh$, **Euler hacia adelante** congela la flecha de velocidad al inicio de cada paso:

<!--en:478ff266-->
- **Interés compuesto en $\dot{x} = x$ ($x_0 = 1, T = 1$):** En $n$ pasos se calcula $x_n = (1 + 1/n)^n \to e \approx 2.7183$.

<!--en:9f2059d6-->
- **Exactitud de primer orden ($p = 1$):** Duplicar $n$ reduce a la mitad el error final $|x_n - e| \approx \frac{e}{2n} \approx 1.36\,h$.

<!--en:2f40e769-->
::: {.slide title="Error de truncamiento local frente a acumulación del error global"}

<!--en:44a9369d-->
[Análisis del error I]{.kicker}

<!--en:740bea4f-->
- **Error de truncamiento local ($\|\mathbf{r}_n\| \le \frac12 M h^2$):** Un solo paso de Euler iniciado sobre la trayectoria verdadera comete un error de $O(h^2)$.

<!--en:c04dd962-->
- **Recurrencia del error en un paso:** Para un campo $L$-Lipschitz, el error global $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$ cumple $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac12 M h^2$.

<!--en:1c341ff4-->
- **Por qué se pierde una potencia de $h$:** Sumar $n = T/h$ pasos divide por $h$ y produce un orden global $p = 1$: $\varepsilon_n \le \frac{Mh}{2L}(e^{LT} - 1) = O(h)$.

<!--en:81157bf2-->
::: {.slide title="Demostración de la convergencia global de orden 1 de Euler hacia adelante"}

<!--en:0c621399-->
[Análisis del error II]{.kicker}

<!--en:40db3060-->
Al desplegar la recurrencia $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac{1}{2}Mh^2$ desde $\varepsilon_0 = 0$ a lo largo de $n \le T/h$ pasos se suma una serie geométrica:

<!--en:7ffe9e99-->
- **Dónde se pierde una potencia de $h$:** Acumular $T/h$ errores locales de tamaño $O(h^{p+1})$ divide por $h$ y produce un error global de **orden $p$** ($O(h^p)$).

<!--en:23a774b8-->
- **Cuándo $e^{LT}$ es ajustada frente a pesimista:** En el caso expansivo $\dot{x} = x$ ($L=1, M=e$), la cota da $2.3h$ frente al error verdadero $1.36h$. En el caso contractivo $\dot{x} = -50x$, $L = 50$ ignora el signo de la pendiente y predice $e^{50} \approx 5 \times 10^{21}$, mientras que los pasos estables en realidad contraen los errores anteriores en un factor $|1 - 50h| < 1$.

<!--en:4fedd32f-->
::: {.slide title="Sondeo de pendientes dentro del paso: geometría de Runge-Kutta"}

<!--en:571d3e30-->
[Solucionadores de orden superior]{.kicker}

<!--en:9cdbaa4a-->
Euler hacia adelante se compromete con la pendiente inicial mientras la trayectoria se curva. Los **métodos de Runge-Kutta** sondean el campo vectorial en puntos intermedios dentro del paso para cancelar términos de Taylor de orden superior:

<!--en:79046679-->
En $\dot{x} = x$ desde $x_0 = 1$ con un único paso gigante $h = 1$ (valor exacto $e \approx 2.718$): Euler llega a $2.0$, el punto medio a $2.5$ y RK4 de 4 etapas a $2.708$ (a menos de un $0.4\%$ de error).

<!--en:72a7c90f-->
::: {.slide title="Solucionadores de segundo orden: punto medio y método de Heun"}

<!--en:48cdf035-->
[Métodos de orden 2]{.kicker}

<!--en:0cc698ad-->
Evaluar el campo vectorial **dos veces por paso** iguala la segunda derivada $\ddot{x} = f'(x)f(x)$ de orden $O(h^2)$ del desarrollo de Taylor verdadero, y deja un error local $O(h^3)$ y un error global de **orden $p = 2$**:

<!--en:c2c62708-->
- **Método explícito del punto medio:** Da medio paso de prueba de Euler para medir la pendiente en el punto medio $t_n + h/2$:
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \frac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$$

<!--en:40551695-->
- **Verificación por Taylor (1D):**
  $$x + h f\!\left(x + \tfrac{h}{2}f\right) = x + hf + \tfrac{h^2}{2}f'f + O(h^3)$$

<!--en:7ff0d111-->
- **Método de Heun (regla explícita del trapecio):** Da un paso completo de prueba de Euler y promedia las pendientes inicial y final:
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + \frac{h}{2}\Big[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}\big(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n)\big)\Big]$$

<!--en:d264344f-->
- **Papel en los modelos de difusión:** Los muestreadores modernos de difusión y de flow matching (como EDM) emplean el método de Heun para reducir drásticamente el número de pasos.

<!--en:283822c8-->
::: {.slide title="Runge-Kutta clásico de cuarto orden (RK4)"}

<!--en:bfe7f948-->
[El solucionador de referencia]{.kicker}

<!--en:a70a245a-->
**RK4 clásico** sondea cuatro pendientes por paso (inicio $\mathbf{k}_1$, dos puntos medios $\mathbf{k}_2, \mathbf{k}_3$ y extremo $\mathbf{k}_4$) combinadas con los pesos de Simpson:

<!--en:a5848813-->
- **Exactitud de cuarto orden ($O(h^4)$):** Reducir $h$ a la mitad disminuye el error global en un factor $2^4 = 16\times$ (frente a $2\times$ en Euler y $4\times$ en Heun) con un costo de $4$ evaluaciones del campo por paso.

<!--en:82dc0d4a-->
::: {.slide title="La función de estabilidad R(z) en la ecuación de prueba"}

<!--en:06e0b45b-->
[Polinomio unificador]{.kicker}

<!--en:6ac81d98-->
En un modo propio escalar $\dot{y} = \lambda y$ ($z = h\lambda$), cada paso del solucionador multiplica el estado por su **función de estabilidad** $y_{n+1} = R(z)y_n$:

<!--en:80c84f4e-->
- **Polinomios de Taylor explícitos:** Euler $R(z) = 1 + z$ ($p=1$); punto medio y Heun $R(z) = 1 + z + \tfrac12 z^2$ ($p=2$); RK4 trunca $e^z$ hasta $\frac{1}{24}z^4$ ($p=4$).

<!--en:d4573137-->
- **Dos papeles de $R(z)$:** La aproximación a $e^z$ cerca de $z = 0$ fija el **orden de exactitud** $p$; la región $\{|R(z)| < 1\}$ determina la **estabilidad numérica**.

<!--en:1436ad64-->
::: {.slide title="Implementación en código de Euler hacia adelante y RK4"}

<!--en:a5a60910-->
[Implementación limpia]{.kicker}

<!--en:28680d2e-->
Ambos solucionadores explícitos solo requieren un bucle de $n$ pasos de tamaño $h = T/n$ y evaluaciones del campo vectorial `f(x)`:

<!--en:fd9db6c2-->
::: {.slide title="Orden de exactitud a igual trabajo computacional"}

<!--en:1cf1469e-->
[Evaluación en la espiral]{.kicker}

<!--en:47a8e1a0-->
En la espiral plana $\mathbf{A} = -\frac{1}{2}\mathbf{I} + \mathbf{K}$ ($\lambda = -0.5 \pm \mathrm{i}$, $|\lambda T|^2 = 5$ en $T = 2$), $R(z)$ predice errores globales de $1.84/n$ para Euler y $0.343/n^4$ para RK4:

<!--en:d9f8dd70-->
- **Pendientes log-log medidas:** La regresión lineal confirma un orden de $1.04$ para Euler y de $4.02$ para RK4.

<!--en:f15f84e0-->
- **Igual presupuesto (512 evaluaciones):** $512$ pasos de Euler dan un error de $3.6 \times 10^{-3}$, mientras que $128$ pasos de RK4 ($4 \times 128 = 512$ evaluaciones) alcanzan $1.3 \times 10^{-9}$, seis órdenes de magnitud más exacto.

<!--en:31451ab8-->
- **Costo de Euler para igualar a RK4:** Alcanzar $1.3 \times 10^{-9}$ con Euler requiere $n \approx 1.4 \times 10^9$ evaluaciones.

<!--en:f28a6094-->
::: {.slide title="Tamaños de paso adaptativos e integradores simplécticos"}

<!--en:31657a86-->
[Solucionadores especializados]{.kicker}

<!--en:7a5786de-->
- **Control adaptativo del paso (Dormand-Prince RK45):** Compara órdenes encajados $p$ y $p+1$ en las mismas etapas ($\Delta = \|\hat{\mathbf{x}} - \mathbf{x}\|$) y ajusta $h \leftarrow 0.9\,h(\text{tol}/\Delta)^{1/(p+1)}$.

<!--en:f2c8eea6-->
- **Euler simpléctico y leapfrog (HMC):** Actualizar $q_{n+1} = q_n + h p_n$ y luego $p_{n+1} = p_n - h q_{n+1}$ en osciladores hamiltonianos preserva exactamente el área del espacio de fases ($\det\mathbf{S}_h = 1$) para todo $h$, y mantiene las órbitas acotadas para $h < 2$.

<!--en:f4bd28f2-->
::: {.slide title="Rigidez: los modos rápidos extinguidos siguen limitando el paso"}

<!--en:6d547161-->
[El cuello de botella de la rigidez]{.kicker}

<!--en:b76babdd-->
Un sistema es **rígido** cuando un modo de decaimiento rápido obliga a usar pasos explícitos diminutos mucho después de que ese modo se haya extinguido:

<!--en:9e46467c-->
- **La trampa de la estabilidad:** En $t = 0.1$, $x_1(t) = e^{-50t}$ ya desapareció y $h = 0.1$ sigue a $e^{-t}$ con un error del $5\%$. Sin embargo, Euler hacia adelante multiplica $x_1$ por $1 - 50(0.1) = -4$ en cada paso y diverge salvo que $h < 2/50 = 0.04$.

<!--en:8994408e-->
::: {.slide title="Euler hacia atrás y A-estabilidad incondicional"}

<!--en:82949b24-->
[Solucionadores implícitos]{.kicker}

<!--en:dabc3368-->
**Euler hacia atrás** evalúa la flecha de velocidad en el *extremo final* del paso:

<!--en:b2d6b740-->
- **A-estabilidad incondicional:** $|(1 - z)^{-1}| < 1$ en todo el semiplano izquierdo $\operatorname{Re}z < 0$ (con $h = 0.1, \lambda = -50$, amortigua por un factor de $1/6$ en cada paso en lugar de divergir).

<!--en:24e4a138-->
- **Compromiso computacional:** Requiere resolver un sistema lineal o aplicar el método de Newton en cada paso.

<!--en:9cb54836-->
::: {.slide title="Medición de la rigidez: pasos explícitos frente a implícitos"}

<!--en:f473cea7-->
[Experimento numérico]{.kicker}

<!--en:82d1b9fa-->
Comparación entre Euler hacia adelante y Euler hacia atrás en $\dot{\mathbf{x}} = \mathrm{diag}(-50, -1)\mathbf{x}$ para $T = 1$ con tamaños de paso $h \in [0.01, 0.10]$:

<!--en:6b79e2f9-->
Con $h = 0.10$, ambos métodos siguen el modo lento $e^{-1} \approx 0.3679$ con un margen del $5\%$ ($0.3487$ y $0.3855$), pero Euler hacia adelante hace diverger el modo rápido hasta $1.0 \times 10^6$, mientras que Euler hacia atrás lo amortigua hasta $1.7 \times 10^{-8}$.

<!--en:830cd541-->
::: {.slide title="Regiones de estabilidad en el plano complejo z = hλ"}

<!--en:d317149d-->
[A-estabilidad]{.kicker}

<!--en:456894ca-->
La **región de estabilidad** $\{z \in \mathbb{C} : |R(z)| < 1\}$ de un método indica qué combinaciones de tamaño de paso $h$ y valor propio $\lambda$ decaen:

<!--en:136fe23c-->
- **Disco de Euler hacia adelante ($|1 + z| < 1$):** Disco unitario centrado en $-1$, que llega hasta $z = -2$ en el eje real. Las rotaciones sin amortiguación ($z = \mathrm{i}hb$) quedan fuera del disco y describen una espiral hacia afuera para todo $h > 0$.

<!--en:bac227e0-->
- **Región lobulada de RK4:** Llega hasta $z \approx -2.79$ en el eje real negativo y cubre un intervalo del eje imaginario.

<!--en:0c16df45-->
- **Ningún método RK explícito es A-estable:** Todo método de Runge-Kutta explícito de $s$ etapas tiene un polinomio $R(z)$ de grado $\le s$, que diverge cuando $|z| \to \infty$. Solo los métodos implícitos, como Euler hacia atrás, cubren todo el semiplano izquierdo $\operatorname{Re}z < 0$ (**A-estabilidad**).

<!--en:85195b7e-->
::: {.slide title="El descenso de gradiente es Euler hacia adelante sobre el flujo de gradiente"}

<!--en:1c4ce518-->
[La optimización como dinámica]{.kicker}

<!--en:5ee043f2-->
El descenso más pronunciado en tiempo continuo sobre una pérdida $\mathcal{L}(\mathbf{x})$ define el **flujo de gradiente** $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$, a lo largo del cual $\frac{d}{dt}\mathcal{L}(\mathbf{x}(t)) = -\|\nabla\mathcal{L}\|^2 \le 0$. El descenso de gradiente con tasa de aprendizaje $\eta$ es Euler hacia adelante con $h = \eta$:

<!--en:0d3a0a16-->
- **Límite de la tasa de aprendizaje:** Cada valor propio $\lambda_i > 0$ de la hessiana $\mathbf{H}$ evoluciona con $z_i = -\eta\lambda_i$. La estabilidad $|1 - \eta\lambda_i| < 1$ para todos los modos exige:
  $$\eta < \frac{2}{\lambda_{\max}(\mathbf{H})}$$

<!--en:f57ab85f-->
- **El mal condicionamiento es rigidez:** Con $\eta$ limitada por la mayor curvatura $\lambda_{\max}$, la dirección más plana $\lambda_{\min}$ se contrae como máximo en $2\lambda_{\min}/\lambda_{\max} = 2/\kappa$ por paso.

<!--en:c16e7de7-->
::: {.slide title="Tres métodos numéricos en un valle cuadrático mal condicionado"}

<!--en:f473cea7-2-->
[Experimento numérico]{.kicker}

<!--en:45d0e585-->
Integración del flujo de gradiente $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ sobre $\mathcal{L}(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top\mathrm{diag}(10, 1)\mathbf{x}$ durante $100$ pasos de tamaño $\eta$:

<!--en:d0323da4-->
**El límite es un cociente:** La hessiana de la pérdida aporta el denominador $\lambda_{\max} = 10$, mientras que la frontera real de estabilidad del método aporta el numerador ($2 / 10 = 0.20$ para Euler, $2.79 / 10 = 0.279$ para RK4 e $\infty$ para Euler hacia atrás).

<!--en:411d1ff6-->
::: {.slide title="Por qué los optimizadores de aprendizaje profundo usan Euler (y momentum)"}

<!--en:a723b9bd-->
[Compromisos del sistema]{.kicker}

<!--en:735171b8-->
- **Tiempo máximo de flujo por gradiente:** Con $\lambda_{\max} = 10$, Euler avanza $0.200$ unidades de tiempo de flujo por evaluación del gradiente, mientras que RK4 de 4 etapas solo avanza $0.279/4 = 0.070$ unidades por gradiente.

<!--en:54eb5147-->
- **Puntos finales frente a trayectorias:** En optimización solo importa alcanzar $\mathbf{x}^\star$, y el error hacia atrás de Euler regulariza implícitamente $\mathcal{L}(\mathbf{x}) + \frac{\eta}{4}\|\nabla\mathcal{L}(\mathbf{x})\|^2$.

<!--en:97d1095f-->
- **El momentum cambia la ecuación diferencial:** El momentum de bola pesada discretiza un oscilador amortiguado de segundo orden $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla\mathcal{L}$ para lograr un escalado en $\sqrt{\kappa}$ con $1$ gradiente/paso.

<!--en:397ebff9-->
::: {.slide title="Repaso de conceptos: orden, rigidez y regiones de estabilidad"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:1e5981e1-->
Resolver estas tres preguntas sobre métodos numéricos:

<!--en:1b0cb434-->
1. **Escalado del error frente al trabajo:** Se reduce a la mitad el tamaño de paso $h \to h/2$ en una ecuación diferencial ordinaria suave. ¿En qué factor disminuye el error global para el **método de Heun** y para **RK4**?

<!--en:250cae3c-->
2. **Límite de paso en la espiral:** Para la espiral plana con valores propios $\lambda = -0.5 \pm \mathrm{i}$, Euler hacia adelante cumple $|1 + h\lambda|^2 = (1 - 0.5h)^2 + h^2$. ¿Cuál es el mayor tamaño de paso $h$ para el cual los iterados de Euler decaen?

<!--en:c41a9a82-->
3. **Modo de divergencia:** Cuando $\eta$ supera ligeramente el límite de estabilidad en $\dot{x} = -10x$, ¿en qué se diferencia visualmente la divergencia de **Euler** en $\eta = 0.21$ de la de **RK4** en $\eta = 0.29$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:65ad4bbd-->
1. Con Heun (orden 2) disminuye en $2^2 = 4\times$; con RK4 (orden 4), en $2^4 = 16\times$.

<!--en:cd9ec00d-->
3. El factor multiplicativo de Euler $R(-2.1) = 1 - 2.1 = -1.1 < -1$ es negativo, por lo que los iterados **zigzaguean** por el fondo del valle con amplitud creciente. El polinomio de RK4 $R(-2.9) = +1.187 > 1$ es positivo, por lo que los iterados **ascienden de forma monótona** por un mismo lado sin cambiar de signo.

<!--en:5ec6dc14-->
::: {.slide title="Resumen: métodos numéricos y estabilidad"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:dd344759-->
| Método / Concepto | Actualización o fórmula | Orden $p$ | Condición de estabilidad ($z = h\lambda$) | Papel en el aprendizaje profundo |

<!--en:6c7f95b6-->
| **Euler hacia adelante** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n, t_n)$ | $1$ ($O(h)$) | $\|1 + z\| < 1$ ($h < 2/\|\lambda\|$) | Descenso de gradiente, bloques ResNet, DDIM |

<!--en:eced7ecc-->
| **Método de Heun** | $\mathbf{x}_n + \frac{h}{2}[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n))]$ | $2$ ($O(h^2)$) | $\|1 + z + \frac{1}{2}z^2\| < 1$ | Muestreadores de 2 etapas para difusión y flow matching |

<!--en:fe10109e-->
| **RK4 clásico** | $\mathbf{x}_n + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$ | $4$ ($O(h^4)$) | $\|1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}\| < 1$ | Flujos normalizantes continuos de alta exactitud |

<!--en:b5539711-->
| **Euler hacia atrás** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1})$ | $1$ ($O(h)$) | $\|(1 - z)^{-1}\| < 1$ (A-estable en $\operatorname{Re}z < 0$) | Sistemas rígidos y optimización proximal |

<!--en:5c013ba7-->
| **Flujo de gradiente** | $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$, $\mathbf{J} = -\mathbf{H}$ | — | $\eta < 2/\lambda_{\max}(\mathbf{H})$ con Euler | Explica la divergencia por tasa de aprendizaje y el número de condición $\kappa$ |
