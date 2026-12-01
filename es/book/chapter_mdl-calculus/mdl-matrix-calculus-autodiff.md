<!--en:321a9f76-->
# Diferenciación automática

<!--en:0648fb11-->
A lo largo de la parte de Fundamentos de este libro, todos los gradientes procedían de una sola llamada al motor de diferenciación automática del framework. En la sección anterior vimos qué calcula matemáticamente esa llamada: la derivada de una red es un producto de matrices jacobianas, una por capa, y el orden en que multiplicamos esas matrices determina el costo. Sin embargo, un programa real no es una lista ordenada de matrices, sino una secuencia de sumas, multiplicaciones y llamadas a funciones. ¿Cómo extrae un framework esos factores a partir de código convencional y cómo los multiplica en el orden más barato?

<!--en:1631e647-->
En una red moderna se aprecia de inmediato cuánto ahorra el orden más barato. Consideremos un modelo con $10^8$ parámetros que produce una única pérdida escalar $\ell$. Cada paso de entrenamiento necesita la derivada de $\ell$ respecto a los $10^8$ parámetros. El enfoque directo por diferencias finitas perturba un parámetro cada vez, vuelve a ejecutar la red y divide el cambio en $\ell$ por la perturbación. Esto exige $10^8$ ejecuciones por paso. A 10 ms por ejecución, calcular un solo gradiente llevaría $10^6$ s, casi doce días, y la elección del tamaño de paso seguiría introduciendo errores de truncamiento y de redondeo. La retropropagación devuelve las $10^8$ derivadas, exactas salvo el redondeo de punto flotante, por aproximadamente el costo de tres ejecuciones hacia adelante, unos 30 ms. Esta sección explica adónde va a parar ese factor de $10^8$.

<!--en:ed16a9dd-->
La idea central es sorprendentemente sencilla: un producto de matrices jacobianas se puede evaluar desde cualquiera de los dos extremos. Si partimos del extremo de entrada, cada pasada propaga hacia adelante una dirección de entrada, de modo que $10^8$ entradas exigen $10^8$ pasadas. Si partimos del extremo de la pérdida, cada pasada propaga hacia atrás una dirección de salida, y una pérdida escalar tiene una única salida.

<!--en:625eb165-->
En la :numref:`sec_autograd` vimos cómo invocar ambos modos en un framework de aprendizaje profundo. Aquí veremos cómo funcionan internamente. Construiremos desde cero el modo directo (en inglés, forward mode) y el modo inverso (en inglés, reverse mode) en unas pocas decenas de líneas de Python, demostraremos que devuelven derivadas verdaderas, seguiremos a mano una pasada hacia atrás y mediremos el costo de cada modo. Después combinaremos ambos modos para calcular la curvatura de segundo orden a lo largo de una dirección y para derivar la solución de una ecuación sin diferenciar a través del propio solucionador. Dos ideas destacan sobre el resto: evaluar un programa sobre *números duales* produce derivadas de forma automática (la única proposición de esta sección), y cada barrido cuesta solo un pequeño múltiplo de una evaluación del programa, ya que el modo directo necesita un barrido por dirección de entrada y el modo inverso uno por dirección de salida. Quien lea el texto por primera vez puede dejar la :numref:`subsec_mdl-composing-products` para una segunda lectura.

<!--en:1f40d413-->
Tres pequeños ejemplos recurrentes servirán de hilo conductor: la función log-sum-exp del capítulo $\ell(\mathbf x)=\log\sum_j e^{x_j}$, cuyo gradiente es la función softmax; la aplicación del plano $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ de la sección anterior; y la expresión polinómica $y=(uv+u)^2$, lo bastante pequeña como para seguirla por completo a mano.

<!--en:857f9054-->
En toda esta sección usamos las siguientes importaciones.

<!--en:7286bb23-->
## Modo directo y números duales

<!--en:12712f02-->
### Números duales

<!--en:c9c7c82f-->
Queremos obtener tanto el valor de un programa como su derivada en una sola ejecución, sin ningún tamaño de paso que ajustar ni ninguna fórmula simbólica para $f'$ escrita de antemano. El truco consiste en una extensión sorprendentemente pequeña de los números reales. Añadimos un nuevo símbolo $\varepsilon$ distinto de cero cuyo cuadrado se anula:

<!--en:227df8ba-->
Con esta única regla, calculamos con expresiones de la forma $a+b\varepsilon$, llamadas *números duales*, aplicando las reglas ordinarias del álgebra. Todas las reglas de derivación de la :numref:`sec_mdl-single_variable_calculus` funcionan descartando los términos de segundo orden, y fijar $\varepsilon^2=0$ incorpora ese descarte directamente en la aritmética.

<!--en:0b154256-->
Veamos qué ocurre cuando aplicamos esta regla a $3+\varepsilon$. Al elevarlo al cuadrado y al cubo obtenemos

<!--en:fb75e3df-->
Observemos los coeficientes de $\varepsilon$: $6$ y $27$ son las derivadas de $x^2$ y $x^3$ en $x=3$. No invocamos ninguna regla de derivación; las derivadas surgieron directamente de la multiplicación. Lo mismo vale para cualquier producto. Al multiplicar dos números duales y descartar el término en $\varepsilon^2$ obtenemos

<!--en:197effbc-->
Si $b$ y $d$ son las derivadas de dos magnitudes cuyos valores son $a$ y $c$, entonces $ad+bc$ es la derivada de su producto. La multiplicación de números duales es, sin más, la regla del producto.

<!--en:37da98d4-->
Quien lea esto con escepticismo puede objetar que ningún número puede ser distinto de cero y tener cuadrado nulo. Ningún número real puede serlo, por supuesto, pero una matriz sí. Tomemos $\varepsilon=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$. Entonces $\varepsilon^2=\mathbf 0$, el número dual $a+b\varepsilon$ se convierte en la matriz de $2\times2$ dada por $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)$, y la multiplicación de matrices ordinaria $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)\left(\begin{smallmatrix}c&d\\0&c\end{smallmatrix}\right)=\left(\begin{smallmatrix}ac&ad+bc\\0&ac\end{smallmatrix}\right)$ reproduce la :eqref:`eq_mdl-dual-mul`. Los números duales son tan concretos como las matrices de $2\times2$, del mismo modo que los números complejos son tan concretos como las rotaciones y los cambios de escala del plano.

<!--en:741a785b-->
Los programas reales también llaman a funciones elementales como $\sin$, $\exp$ y $\log$. Para una función $\varphi$ dada por su serie de Taylor en torno a $a$, al sustituir $a+b\varepsilon$ en la serie se anulan todos los términos a partir de $(b\varepsilon)^2$, de modo que solo queda la aproximación lineal:

<!--en:ca831bcd-->
Así, la propia álgebra impone que $e^{a+b\varepsilon}=e^a+e^a b\,\varepsilon$ y $\sin(a+b\varepsilon)=\sin a+(\cos a)\,b\,\varepsilon$. Para una primitiva que es solo diferenciable en $a$ en lugar de analítica, adoptamos la fórmula anterior como definición de su acción sobre los números duales. En ambos casos, la parte en $\varepsilon$ obedece la regla de la cadena: la derivada entrante $b$ del argumento se multiplica por la derivada local $\varphi'(a)$.

<!--en:6b5f4848-->
**Proposición (los números duales calculan derivadas).** *Sea $f$ una expresión construida a partir de constantes, la identidad, sumas, productos y primitivas $\varphi$ (como $\sin$, $\exp$, $\log$). Supongamos que cada primitiva es diferenciable en el argumento que recibe cuando $f$ se evalúa en $x$ (para $\log$, un argumento positivo). Entonces, evaluar la misma expresión sobre el número dual $x+\varepsilon$ produce*

<!--en:e49bb84e-->
**Demostración.** Procedemos por inducción estructural sobre la expresión. Una constante $c$ se representa como $c+0\varepsilon$ y la identidad como $x+1\varepsilon$, por lo que sus partes en $\varepsilon$ son sus derivadas, $0$ y $1$. Supongamos ahora que dos subexpresiones satisfacen $g(x+\varepsilon)=g(x)+g'(x)\varepsilon$ y $h(x+\varepsilon)=h(x)+h'(x)\varepsilon$. Su suma tiene parte en $\varepsilon$ igual a $g'+h'=(g+h)'$. Por la :eqref:`eq_mdl-dual-mul`, su producto tiene parte en $\varepsilon$ igual a $g'h+gh'=(gh)'$. Por último, aplicar una primitiva $\varphi$ a $g$ produce, por la regla anterior con $a=g(x)$ y $b=g'(x)$, la parte en $\varepsilon$ dada por $\varphi'(g(x))\,g'(x)=(\varphi\circ g)'(x)$. Toda forma de combinar subexpresiones conserva la propiedad, por lo que la expresión completa satisface la :eqref:`eq_mdl-dual-eval`. $\blacksquare$

<!--en:6948668f-->
Por tanto, para derivar un programa lo ejecutamos sobre $x+\varepsilon$ y leemos la parte en $\varepsilon$ de la salida. Los programas con bucles y ramificaciones también se manejan de forma automática: para cualquier entrada fija, el programa ejecuta una única secuencia concreta de operaciones elementales, que es una expresión exactamente de esta forma, y la ejecución con números duales deriva ese camino de ejecución (la :numref:`subsec_autograd_control_flow` lo demuestra en los frameworks). Conviene tener en cuenta, sin embargo, que el resultado es la derivada del camino ejecutado, que coincide con $f'(x)$ solo si todas las entradas cercanas toman las mismas ramas. Un programa que devuelve `x` si `x != 0` y `0.0` en caso contrario calcula la identidad, pero en $x=0$ ejecuta la rama constante y la ejecución con números duales devuelve una pendiente $0$. Este es el mismo fallo que encontramos con $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ en la :numref:`subsec_mdl-nonsmooth-training`. La parte en $\varepsilon$ de la entrada, aquí $1$, se llama *semilla* (en inglés, seed). Nunca se construye una expresión simbólica para $f'$ ni se elige ningún tamaño de paso; el único error es el redondeo de punto flotante.

<!--en:eacd806e-->
### Un motor de modo directo

<!--en:7d348b44-->
La sobrecarga de operadores convierte esta álgebra directamente en código. La clase `Dual` que sigue almacena un valor $a$ junto con su parte derivada $b$, que llamamos *tangente* y escribimos como $\dot v$ para una magnitud $v$. Implementa la :eqref:`eq_mdl-dual-mul` para `*` y dota a `sin`, `exp` y `log` de la regla de primitivas. Un contador de clase `ops` lleva la cuenta de cuántas operaciones primitivas se han ejecutado, lo que usaremos para medir el costo en la :numref:`subsec_mdl-cost-asymmetry`.

<!--en:574827a6-->
Probemos `Dual` con $f(x)=\sin(x^2)+e^x$ en $x=1.3$ pasándole $1.3+\varepsilon$, y comparemos su parte en $\varepsilon$ con la derivada calculada a mano $f'(x)=2x\cos(x^2)+e^x$:

<!--en:a240c9e2-->
Una sola ejecución devuelve tanto el valor de la función, $4.6622$, como la derivada, $3.360101$, que coinciden con la fórmula analítica en todos los dígitos impresos.

<!--en:90a10706-->
Sin embargo, un ejemplo de una sola variable oculta la principal limitación del modo directo. Consideremos la función log-sum-exp en la entrada tridimensional $\mathbf x=(1,-0.5,2)$, cuyo gradiente es la función softmax $\partial\ell/\partial x_j=e^{x_j}/\sum_k e^{x_k}=p_j$. ¿Cuántas pasadas necesita el modo directo para obtener este gradiente completo? Fijar la semilla de la entrada $j$ en $1$ y la de todas las demás entradas en $0$ produce únicamente la derivada parcial $\partial\ell/\partial x_j$ en la parte en $\varepsilon$ de la salida, y nada más.

<!--en:4f9c4181-->
Hacen falta tres pasadas. Cada pasada vuelve a calcular el mismo valor $2.371539$ y recupera solo un elemento de la función softmax: $0.253716$, $0.056612$ o $0.689672$. En general, un gradiente sobre $n$ entradas requiere $n$ pasadas. Para la red de $10^8$ parámetros del principio, esto nos devuelve exactamente a $10^8$ ejecuciones del programa. El modo directo elimina el tamaño de paso de las diferencias finitas, pero no el número de ejecuciones.

<!--en:63962663-->
### Tangentes vectoriales y columnas de la matriz jacobiana

<!--en:7c11e887-->
Consideremos ahora una aplicación con valores vectoriales $\mathbf f:\mathbb R^n\to\mathbb R^m$ con matriz jacobiana $\mathbf J$ de $m\times n$. ¿Qué calcula una sola pasada hacia adelante? Supongamos que inicializamos las semillas de las entradas con una dirección arbitraria $\mathbf v$, asignando $x_j+v_j\varepsilon$ a la entrada $j$. Al aplicar nuestra proposición al corte unidimensional $t\mapsto f_i(\mathbf x+t\mathbf v)$ se ve que la salida $i$ resulta ser $f_i(\mathbf x)+(\nabla f_i\cdot\mathbf v)\,\varepsilon$. Por tanto, reunir las partes en $\varepsilon$ de las $m$ salidas produce el vector $\mathbf J\mathbf v$, conocido como *producto jacobiana-vector* (en inglés, Jacobian-vector product, JVP). Cuando $\mathbf v$ es el $j$-ésimo vector de la base canónica $\mathbf e_j$, el JVP extrae la columna $j$ de $\mathbf J$. Una pasada hacia adelante transporta una dirección de entrada a través de toda la aplicación.

<!--en:cc2575ea-->
Comprobémoslo en la aplicación del plano $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ en $(0.5,0.5)$. Su matriz jacobiana, cuya fila $i$ contiene las derivadas parciales de la salida $i$, es

<!--en:7c90f53d-->
Dos pasadas hacia adelante, con semilla $\mathbf e_1$ primero y $\mathbf e_2$ después, recuperan sus dos columnas.

<!--en:df092509-->
Observemos que nada en `Dual` obliga a que la tangente sea un escalar. Si asignamos a $x$ la tangente vectorial $(1,0)$ y a $y$ la tangente vectorial $(0,1)$, cada operación propaga ambas direcciones de entrada simultáneamente, y la tangente de la salida $i$ pasa a ser la fila $i$ de $\mathbf J$. ¿Puede una sola pasada recuperar la matriz completa?

<!--en:5da44a95-->
Sí puede, aunque el ahorro es ilusorio. Cada operación sobre tangentes actúa ahora sobre arrays de longitud $n$, de modo que esa única pasada realiza aproximadamente $n$ veces más aritmética que una pasada escalar. Contar pasadas y contar operaciones aritméticas no es lo mismo, y mediremos directamente la aritmética en la :numref:`subsec_mdl-cost-asymmetry`. Para una pérdida escalar con $10^8$ entradas, el modo directo exige bien $10^8$ pasadas escalares o bien una sola pasada que transporte tangentes de longitud $10^8$. De cualquier modo, el trabajo total escala como $n$ ejecuciones del programa.

<!--en:bc687f26-->
## Modo inverso y la cinta

<!--en:85c480ff-->
### Dos órdenes de un mismo producto

<!--en:3c0d36da-->
Para eliminar el factor $n$, debemos multiplicar la cadena de derivadas en
el orden opuesto. En la :numref:`sec_mdl-matrix-calculus` vimos que la
matriz jacobiana de un programa de $K$ pasos, $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$,
es el producto de las matrices jacobianas de cada paso,

<!--en:eaba6426-->
y que la forma de agrupar este producto con paréntesis determina su costo: para tres capas
de anchura $1000$ multiplicadas por la izquierda por un vector fila, asociar desde la
izquierda requiere $3\times10^6$ multiplicaciones, mientras que asociar desde la derecha
requiere $2\times10^9$ (:numref:`fig_mdl-cal-jacobian-chain-order`). Un motor de
diferenciación automática nunca materializa estas matrices jacobianas de forma explícita.
En su lugar, propaga un vector semilla paso a paso. El modo directo
multiplica por la derecha una dirección columna $\mathbf v$; el modo inverso
multiplica por la izquierda un vector fila $\mathbf u^\top$:

<!--en:3e2a583c-->
Como hay un vector semilla desde el principio, cada paso es un producto matriz-vector
y nunca un producto matriz-matriz. A la izquierda, una dirección de entrada
avanza para producir el JVP $\mathbf J\mathbf v$. A la derecha, una dirección de salida
retrocede para producir el *producto vector-jacobiana* (en inglés, vector-Jacobian product, VJP)
$\mathbf u^\top\mathbf J$, una combinación lineal de las filas de $\mathbf J$
ponderadas por $\mathbf u$. Tomar $\mathbf u=\mathbf e_i$ extrae la fila $i$ de
$\mathbf J$.

<!--en:5f2e9d3f-->
De esta simetría se desprende la regla fundamental de costo de la diferenciación
automática. El modo directo requiere un barrido por cada dirección de entrada, mientras que
el modo inverso requiere un barrido por cada dirección de salida, y cada barrido cuesta solo
un pequeño múltiplo constante de evaluar el programa una vez. Para programas construidos
con $+,-,\times,\div$, Baur y Strassen demostraron que calcular todas las derivadas
parciales a la vez toma como máximo un múltiplo fijo del número de operaciones del propio
programa, entre tres y cinco según qué operaciones se cuenten
:cite:`Baur.Strassen.1983`. Una pérdida escalar tiene una matriz jacobiana de $1\times n$,
una sola fila, por lo que un único barrido inverso con semilla $1$ devuelve el gradiente completo de una
vez. La :numref:`fig_mdl-cal-jacobian-shapes` ilustra esta regla en función de
las formas de las matrices.

<!--en:2081d8d7-->
![La forma de la matriz jacobiana decide qué modo resulta más económico. Una pérdida escalar tiene una matriz jacobiana de $1\times n$: una fila, un VJP, una pasada hacia atrás. Una aplicación con una sola entrada tiene una matriz jacobiana de $m\times 1$: una columna, un JVP, una pasada hacia adelante. Una matriz jacobiana completa de $m\times n$ cuesta $\min(m,n)$ pasadas con el modo más económico.](../img/mdl-cal-jacobian-shapes.svg)

<!--en:256bd843-->
Los dos modos evalúan exactamente el mismo producto de matrices desde extremos opuestos. Qué
extremo conviene depende únicamente de la forma de $\mathbf J$: el modo más económico es aquel
cuyo número de semillas coincide con el lado más corto. La pérdida de una red neuronal, con una
sola salida escalar y millones o miles de millones de parámetros, tiene la matriz jacobiana más
desequilibrada que cabe imaginar.

<!--en:4d903979-->
### La cinta

<!--en:f2777096-->
El modo directo y el modo inverso propagan cantidades fundamentalmente distintas. En un
programa que lleva una entrada $x$ a una salida $y$, la tangente $\dot v$ de una variable
intermedia $v$ mide con qué rapidez cambia $v$ cuando la entrada se desplaza en la dirección
$\dot x$. En cambio, el *adjunto* $\bar v$ introducido en
la :numref:`sec_mdl-chain-rule-graphs` es la derivada total de la salida final
$y$ respecto a $v$, sumada sobre todos los caminos desde $v$ hasta $y$. Una tangente
depende solo de los pasos *anteriores* a $v$, mientras que un adjunto depende de los pasos
*posteriores* a $v$. En $y=v^2$ con $v=3x$, por ejemplo, tenemos $\dot v=3\dot x$
que llega desde abajo y $\bar v=2v$ que llega desde arriba.

<!--en:96343d67-->
Esta asimetría determina cómo se ejecuta cada modo
(:numref:`fig_mdl-cal-fwd-vs-rev`). Como las tangentes avanzan en el mismo sentido
que los valores, el modo directo termina en una sola pasada junto con el propio
programa; `Dual` nunca necesita recordar valores intermedios anteriores. Los adjuntos, sin embargo,
viajan en sentido contrario al flujo de ejecución: calcular el adjunto de un nodo requiere
los adjuntos de todos los nodos que lo consumen, y estos solo existen después de que el
programa haya alcanzado su salida. Por tanto, el modo inverso se ejecuta en dos fases. Primero
ejecuta el programa hacia adelante mientras registra cada operación elemental; después
reproduce ese registro en sentido inverso. Este registro recibe el nombre de *cinta* (en inglés, tape), o lista de
Wengert, por la lista de operaciones elementales que :citet:`Wengert.1964`
introdujo para el modo directo; invertir esa lista da lugar al modo inverso, introducido
por :citet:`Linnainmaa.1970`.

<!--en:a626b35d-->
![Modo directo y modo inverso en una cadena $x\to a\to b\to\ell$. Ambos evalúan la cadena de izquierda a derecha (gris). El modo directo (arriba) propaga las tangentes $\dot v$ junto con los valores, una dirección de entrada por barrido. El modo inverso (abajo) ejecuta primero la cadena y luego propaga hacia atrás los adjuntos $\bar v$, las derivadas totales de $\ell$ respecto a $v$, a partir de la semilla $\bar\ell=1$, una dirección de salida por barrido, lo que para una pérdida escalar constituye el gradiente completo.](../img/mdl-cal-fwd-vs-rev.svg)

<!--en:6767a7ab-->
Podemos construir un motor funcional de modo inverso en unas cuarenta líneas de Python. Cada
nodo de la cinta almacena su valor en la pasada hacia adelante, sus nodos padre y una pequeña
clausura hacia atrás. Dado el propio adjunto $g$ del nodo, esa clausura suma la
contribución del nodo al adjunto de cada padre: para $c=a+b$ suma $g$ a ambos
padres, mientras que para $c=ab$ suma $b\,g$ a $\bar a$ y $a\,g$ a $\bar b$.
La función `backprop` ordena topológicamente el grafo para que cada nodo aparezca
después de sus padres, inicializa con $1$ el adjunto de la salida e invoca las clausuras
en orden inverso. Al igual que `Dual`, la clase mantiene un contador `ops` tanto para
los pasos hacia adelante como para los pasos hacia atrás.

<!--en:02af19cd-->
Aunque `Var` solo implementa `+` y `*`, eso ya basta para nuestro
tercer ejemplo recurrente, $y=(uv+u)^2$. Antes de ejecutar el código, tracemos a mano todo el
barrido hacia atrás en $u=2$, $v=-3$. La pasada hacia adelante registra tres
operaciones elementales: $t=uv=-6$, después $r=t+u=-4$ y finalmente
$y=r\cdot r=16$. El barrido hacia atrás recorre los nodos en un orden topológico inverso
como $y,r,t,u,v$, lo que garantiza que cada nodo se procese solo después de todos los nodos
que dependen de él (`backprop` visita $v$ antes que $u$, lo cual es igualmente
válido). Cada adjunto es la suma de las contribuciones que llegan por sus aristas
salientes, donde cada contribución multiplica el adjunto del nodo consumidor por la derivada
local:

<!--en:c7df6e3e-->
| nodo | aristas salientes y sus contribuciones | adjunto |

<!--en:c12abaa9-->
| $y$ | ninguna: la semilla | $\bar y=1$ |

<!--en:bc60dad5-->
| $r$ | ambos argumentos de $y=r\cdot r$: $\bar y\,r+\bar y\,r$ | $\bar r=-8$ |

<!--en:5029bc4a-->
| $u$ | $r=t+u$ y $t=uv$: $\bar r\cdot1+\bar t\cdot v$ | $\bar u=-8+24=16$ |

<!--en:965a9a41-->
La derivación directa de $y=(uv+u)^2$ confirma ambos resultados:
$\partial y/\partial u=2(uv+u)(v+1)=2(-4)(-2)=16$ y
$\partial y/\partial v=2(uv+u)\,u=2(-4)(2)=-16$. Observemos lo decisiva que es la
acumulación en dos puntos del grafo: $r$ alimenta ambos argumentos del
producto final, y $u$ alimenta tanto a $t$ como a $r$ (:numref:`fig_mdl-cal-tape-dag`).
Sobrescribir en lugar de sumar dejaría $\bar r=-4$ e incluso con $\bar r$
corregido dejaría $\bar u$ en $-8$ o en $24$, según qué
clausura se ejecutara al final. Como un adjunto suma sobre todas las aristas salientes
(la suma sobre caminos de la regla de la cadena), toda clausura hacia atrás debe acumular con
`+=`.

<!--en:e64de405-->
![La cinta de $y=(uv+u)^2$ en $u=2$, $v=-3$. Cada recuadro muestra el valor en la pasada hacia adelante de su nodo; la etiqueta naranja muestra su adjunto, la derivada de $y$ respecto a ese nodo. El grafo es un diamante, no una cadena: $u$ alimenta tanto a $t=uv$ como a $r=t+u$, y $r$ alimenta ambos argumentos de $y=r\cdot r$, por lo que los adjuntos de $r$ y $u$ son sumas de dos contribuciones.](../img/mdl-cal-tape-dag.svg)

<!--en:ab1c3beb-->
Al registrar la misma expresión con `Var` y ejecutar un único barrido hacia atrás
obtenemos:

<!--en:20528c20-->
Estos valores coinciden con $\bar u$ y $\bar v$ de nuestra traza manual. Un framework de
aprendizaje profundo de producción ejecuta exactamente el mismo algoritmo a escala de tensores y produce
las mismas dos derivadas:

<!--en:78224e75-->
Un framework de producción difiere de nuestro motor de juguete `Var` en tres aspectos
prácticos, ninguno de los cuales altera el algoritmo subyacente. En primer lugar, sus nodos almacenan
tensores completos en lugar de escalares, de modo que cada clausura hacia atrás implementa el VJP
de una operación tensorial completa, como $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ y $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$ (:numref:`subsec_mdl-layer-vjp`) para la multiplicación
de matrices. En segundo lugar, su biblioteca de primitivas es mucho mayor, y cada una viene acompañada
de una regla VJP optimizada a mano. En tercer lugar, los frameworks construyen el grafo de cálculo de
una de dos maneras. Una *cinta inmediata* (en inglés, eager tape) registra las operaciones dinámicamente a medida que se ejecuta el programa,
tal como hace `Var`. Un *trazador* (en inglés, tracer), en cambio, ejecuta el programa una vez sobre
entradas abstractas (marcadores de posición) para capturar su secuencia de operaciones, construye la
regla linealizada de modo directo para cada paso y luego transpone e invierte la
secuencia. Ambas vías producen exactamente el mismo barrido hacia atrás. Aplicado a una red
neuronal, este barrido en modo inverso es lo que en aprendizaje profundo se denomina *retropropagación*
:cite:`Rumelhart.Hinton.Williams.ea.1988`.

<!--en:7e8a283f-->
PyTorch registra de forma inmediata: cada operación sobre un tensor con
`requires_grad=True` añade un nodo al grafo, y `backward()` reproduce
esos nodos en orden inverso.

<!--en:a7dafd20-->
MXNet registra de forma inmediata dentro de `autograd.record()`, y `backward()` reproduce el
grafo registrado en orden inverso.

<!--en:f1393209-->
TensorFlow registra de forma inmediata dentro de un contexto `GradientTape`, y `tape.gradient`
reproduce la cinta en orden inverso.

<!--en:96ec8a30-->
JAX es un trazador: `jax.grad` registra la función y devuelve una nueva función de Python
que ejecuta el barrido hacia atrás transpuesto.

<!--en:3e2fc1b5-->
Los frameworks también heredan la hipótesis de la proposición sobre números duales: cada
primitiva debe ser diferenciable en el argumento que recibe. El enmascaramiento es donde
esta hipótesis falla con mayor frecuencia en la práctica. Supongamos que sumamos $\log x_i$
sobre los elementos reales de un vector con relleno (en inglés, padding) y que un `where` fija en cero los elementos
de relleno. Un `where` elige entre dos valores que ya se han calculado previamente, por lo que
$\log$ se ejecuta igualmente sobre el relleno, aquí $x_2=0$. La pasada hacia adelante
no se ve afectada: el $-\infty$ se descarta y la pérdida es $\log 2\approx0.6931$.
En el barrido hacia atrás, sin embargo, `where` envía el adjunto $0$ hacia la
rama descartada, y el VJP de $\log$ lo multiplica por la derivada local
$1/0=\infty$. En aritmética de punto flotante, $0\cdot\infty$ no es $0$, sino NaN.

<!--en:8de4e867-->
La primera línea devuelve el gradiente $(0.5, \textrm{NaN})$, aunque la pérdida
no depende en absoluto del elemento de relleno y la derivada verdadera allí es
$0$. Un solo NaN no es un defecto local: todo parámetro aguas arriba de $x_2$
lo recibe. La segunda línea muestra el remedio estándar, el *doble where*. Un
`where` interno sustituye los elementos enmascarados por un valor inofensivo, aquí $1$, antes de que
la primitiva los reciba, de modo que nunca se forma una derivada local infinita
y el gradiente es $(0.5, 0)$. Acotar el argumento lejos de la frontera del
dominio cumple el mismo propósito. La misma trampa aguarda a $\sqrt{x}$ en $0$ y,
con ella, a una norma calculada como $\sqrt{\sum_i x_i^2}$ en $\mathbf x=\mathbf 0$.

<!--en:ed05ecae-->
### Gradientes de los parámetros

<!--en:97c95277-->
Hasta ahora, el producto de matrices jacobianas de la :eqref:`eq_mdl-ad-jacobian-product` ha seguido
las derivadas respecto a la entrada de la red, mientras que el entrenamiento necesita
las derivadas respecto a sus pesos. Por fortuna, los gradientes de los pesos salen
de ese mismo barrido hacia atrás mediante la regla VJP de cada capa
(:numref:`subsec_mdl-layer-vjp`). Para una capa lineal
$\mathbf h_k=\mathbf W_k\mathbf h_{k-1}$ con matriz de pesos $\mathbf W_k$ de
forma $d_k\times d_{k-1}$, esa regla establece

<!--en:c4e74c98-->
el producto exterior del adjunto que llega desde arriba y la activación almacenada
desde abajo. Intuitivamente, un peso importa en proporción tanto a la fuerza con que su
salida afecta a la pérdida como a la magnitud de su activación de entrada. Lo que importa para
nuestro análisis de costos es cuánta aritmética exige esta regla.

<!--en:a6a36849-->
Formar el producto exterior $\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top$ requiere
$d_kd_{k-1}$ multiplicaciones, el mismo número que el producto matriz-vector
hacia adelante $\mathbf W_k\mathbf h_{k-1}$. Propagar el adjunto a la capa anterior,
$\bar{\mathbf h}_{k-1}^\top=\bar{\mathbf h}_k^\top\mathbf W_k$, requiere
otras $d_kd_{k-1}$ multiplicaciones. Medido en multiplicaciones, el barrido hacia atrás
cuesta, por tanto, aproximadamente el doble que una pasada hacia adelante, de modo que una pasada hacia adelante más un
barrido hacia atrás cuestan unas tres pasadas hacia adelante, lo que coincide con la cifra de 30 ms del
inicio. El modo directo, en cambio, tendría que tratar cada peso individual
como su propia dirección de entrada, lo que exigiría $d_kd_{k-1}$ pasadas solo para una
capa. Por eso ningún framework entrena redes neuronales en modo directo.

<!--en:5f7e7738-->
### Costo de los dos modos

<!--en:8998dd7d-->
Como construimos ambos motores por nuestra cuenta, podemos medir directamente su número de operaciones
en lugar de apoyarnos en argumentos asintóticos. Tomemos
$f(\mathbf x)=(\sum_j x_j^2)^2$ sobre $n=200$ entradas $x_j=0.01\,j$ para
$j=1,\ldots,200$. Elegimos un polinomio construido únicamente con $+$ y $\times$ para
que `Var` pueda registrarlo sin añadir clausuras de `exp` y `log` (que
reproducirían los métodos de `Dual`). Su gradiente es
$\nabla f=4\bigl(\sum_jx_j^2\bigr)\mathbf x$, y una evaluación directa ejecuta
$2n+1=401$ operaciones primitivas: $n$ cuadrados, $n$ sumas y un cuadrado
final. El modo directo necesitará claramente $200$ pasadas de $401$ operaciones cada una.
Antes de leer la salida siguiente, deténgase e intente adivinar cuántas operaciones necesitará el
modo inverso.

<!--en:7964c23b-->
El modo directo ejecutó $80{,}200=n(2n+1)$ operaciones, mientras que el modo inverso
ejecutó solo $802=2(2n+1)$: $401$ registradas durante la pasada hacia adelante y $401$
clausuras hacia atrás durante el barrido. La razón es $100=n/2$, y ambos
gradientes coinciden en todos los dígitos impresos. Para estos motores, el número de pasadas difiere en
un factor de $n$ y el número de operaciones en $n/2$; con $n=10^8$, eso recupera el
factor del inicio salvo la misma pequeña constante.

<!--en:8e277217-->
A primera vista, el factor de dos medido podría parecer contradictorio con el factor
de tres citado antes. No lo es: `Var.ops` cuenta cada clausura hacia atrás
como una sola operación, aunque la clausura de la multiplicación realiza dos
multiplicaciones por sí misma. Contar directamente las multiplicaciones escalares da $402$
en el barrido hacia atrás frente a $201$ en la pasada hacia adelante, por lo que calcular el valor
y el gradiente juntos cuesta tres veces lo que cuesta el valor solo, igual que en la
capa lineal. Incluir las sumas que acumulan adjuntos eleva el
barrido hacia atrás a $1204$ operaciones y el factor total a cuatro, todavía holgadamente
dentro de la cota de Baur-Strassen.

<!--en:2a0a7821-->
El modo inverso intercambia memoria por esta velocidad. La cinta debe conservar los $401$
valores intermedios registrados hasta que el barrido hacia atrás los consuma, mientras que
el modo directo, al igual que el programa original, solo mantiene los valores actuales junto con
sus tangentes.

<!--en:bddf54f6-->
### Guardado selectivo de activaciones

<!--en:d69166c9-->
Un cálculo de $T$ pasos registrados mantiene $T$ valores intermedios activos en
memoria hasta que el barrido hacia atrás los alcanza. En una red neuronal profunda, esos
valores son las activaciones de cada capa para cada ejemplo del lote, y la
memoria de activaciones, más que la aritmética, suele ser lo que limita el tamaño del lote o la
profundidad.

<!--en:0ef3f644-->
El remedio más sencillo divide la cinta en segmentos de $s$ pasos. Durante la
pasada hacia adelante, guardamos solo uno de cada $s$ valores, los $T/s$ *checkpoints*, y
descartamos todo lo intermedio. Cuando el barrido hacia atrás llega a un segmento,
recalcula los $s$ pasos de ese segmento a partir de su checkpoint guardado sobre una cinta
temporal, recorre hacia atrás esa cinta corta y la libera de inmediato. En cualquier instante,
la memoria solo almacena los $T/s$ checkpoints más un segmento activo de longitud $s$.
Elegir $s$ para equilibrar estos dos términos minimiza el pico de memoria:

<!--en:00293899-->
El mínimo se obtiene igualando $M'(s)=1-T/s^2=0$ o directamente a partir de la
desigualdad AM-GM $T/s+s\ge2\sqrt T$. Ahora el pico de memoria crece solo como la raíz
cuadrada de la longitud del cálculo en lugar de hacerlo linealmente. Como cada paso se
recalcula una sola vez, el cómputo adicional equivale apenas a una pasada hacia adelante extra. Para
$T=400$, las longitudes de segmento $s=1,5,10,20,100,400$ producen un pico de memoria de
$M=401,85,50,40,104,401$, con el mínimo en $s=20=\sqrt{400}$. Con $T=10^4$,
los segmentos de longitud $s=100$ almacenan solo $200$ valores en lugar de $10{,}000$
:cite:`Chen.Xu.Zhang.ea.2016`. La :numref:`fig_mdl-cal-checkpointing` ilustra
este esquema.

<!--en:52736240-->
![Guardado selectivo de activaciones en una cinta de $T$ pasos. El modo inverso ordinario (arriba) conserva los $T$ valores hasta que el barrido hacia atrás los utiliza. El guardado selectivo (abajo) conserva uno de cada $s$ valores; cuando el barrido hacia atrás alcanza un segmento, este se recalcula a partir de su checkpoint y luego se recorre hacia atrás. La memoria es $T/s+s$, que vale $2\sqrt T$ en $s=\sqrt T$, a cambio de una pasada hacia adelante adicional.](../img/mdl-cal-checkpointing.svg)

<!--en:e8451f9d-->
Un aspecto clave es que el guardado selectivo de activaciones altera el tiempo y la memoria sin modificar en absoluto el gradiente,
siempre que el recálculo sea determinista: los valores intermedios recalculados
son entonces idénticos, por lo que las derivadas resultantes coinciden bit a bit con las del modo
inverso ordinario. Los frameworks de aprendizaje profundo ofrecen este compromiso por
bloques de la red: guardan solo la entrada de cada bloque con checkpoint y vuelven a ejecutar
el bloque durante la retropropagación. Allí la condición requiere cuidado. Un bloque que se vuelve a ejecutar
genera una nueva máscara de dropout a menos que se restaure el estado del generador de números aleatorios,
la normalización por lotes actualiza sus estadísticas acumuladas por segunda vez y
los kernels de GPU no deterministas no tienen por qué reproducir los bits de la primera ejecución. Al aplicar la misma idea
de forma recursiva dentro de cada segmento, la memoria se reduce hasta $O(\log T)$ a
cambio de $O(T\log T)$ en recálculo.

<!--en:86307fa2-->
## Composición de productos jacobianos

<!--en:c3a4f568-->
La diferenciación automática ofrece los dos operadores lineales que acabamos de
construir con nuestros motores de ejemplo: el JVP en modo directo
$\mathbf J\mathbf v$ y el VJP en modo inverso $\mathbf u^\top\mathbf J$. Cuando
ambos están disponibles como primitivas componibles, podemos calcular la
curvatura direccional, diferenciar a través de solucionadores numéricos o
ensamblar matrices jacobianas completas cuando haga falta.

<!--en:2b19da33-->
La diferenciación automática de MXNet ofrece solo el VJP en modo inverso, por lo
que el código de MXNet siguiente sortea la ausencia del JVP.

<!--en:4ecc4658-->
### Productos jacobiana-vector y vector-jacobiana

<!--en:df07a826-->
En la :numref:`subsec_autograd_fwd_rev` conocimos las API de los frameworks para
ambos productos. Evaluémoslos en la aplicación del plano en $(0.5,0.5)$ con
$\mathbf v=\mathbf u=(1,2)$. Con la matriz jacobiana que calculamos antes con
`Dual`, esperamos $\mathbf J\mathbf v=(1+2\cdot0.8776,\ 0.5+2)=(2.7552,\ 2.5)$ y
$\mathbf u^\top\mathbf J=(1+2\cdot0.5,\ 0.8776+2)=(2,\ 2.8776)$, y las
llamadas al framework coinciden directamente con estos valores.

<!--en:8ee9d5d7-->
La diferenciación automática de MXNet solo admite el modo inverso. Esta pestaña
construye $\mathbf J$ a partir de dos VJP, uno por fila, y luego la multiplica
por $\mathbf v$; en una aplicación de $2\times2$, esto no cuesta más que dos
JVP.

<!--en:a3e400f4-->
Tanto un JVP como un VJP cuestan un solo barrido y propagan únicamente un vector
de información de derivadas, aunque el VJP también debe conservar en su cinta
los valores intermedios de la pasada hacia adelante. Ensamblar una matriz
jacobiana densa de $m\times n$ requiere $\min(m,n)$ barridos en el modo más
barato, además de almacenar $mn$ números. Materializar la matriz completa es la
opción adecuada cuando $n$ es pequeño, como en este ejemplo de $2\times2$, o
cuando un algoritmo necesita su determinante, como en los flujos normalizantes
que transforman densidades de probabilidad mediante $|\det\mathbf J|$.

<!--en:ef532a0e-->
### Productos hessiana-vector

<!--en:a7fa6dbb-->
Para un modelo con $n=10^6$ parámetros, la matriz hessiana tiene $10^{12}$
elementos, que ocuparían 4 TB en float32. Sin embargo, los métodos de
optimización de segundo orden rara vez necesitan la matriz en sí. El método de
Newton usa la hessiana solo para resolver $\mathbf H\mathbf d=-\nabla\ell$ y
obtener el paso de actualización $\mathbf d$, y Newton-CG (o Newton truncado)
resuelve ese sistema lineal mediante gradiente conjugado, un solucionador
iterativo que accede a $\mathbf H$ únicamente a través de productos
matriz-vector $\mathbf H\mathbf v$ :cite:`Nocedal.Wright.2006,Martens.2010`.
¿Podemos calcular $\mathbf H\mathbf v$ sin llegar a formar $\mathbf H$?

<!--en:63508c37-->
Sí, al componer el modo inverso y el modo directo. Como la hessiana es la matriz
jacobiana de la aplicación gradiente $\nabla\ell$, el producto
$\mathbf H\mathbf v$ es un JVP del gradiente que mide con qué rapidez cambia
este en la dirección de $\mathbf v$:

<!--en:f447f6eb-->
Un barrido inverso evalúa $\nabla\ell$, y una pasada en modo directo a través de
ese cálculo del gradiente, inicializada con la tangente $\mathbf v$, lo
diferencia en la dirección de $\mathbf v$. Esta composición se denomina *directo
sobre inverso* (en inglés, forward over reverse) :cite:`Pearlmutter.1994`. Con
independencia de la dimensión $n$, su costo es solo un pequeño múltiplo constante
del cálculo de un único gradiente.

<!--en:0e4d455a-->
La función log-sum-exp ofrece una prueba limpia con una respuesta en forma
cerrada. Su gradiente es la función softmax $\mathbf p$, de modo que su hessiana
es la matriz jacobiana de softmax (:numref:`sec_mdl-matrix-calculus`; de forma
equivalente, la matriz de covarianza de un vector one-hot $\mathbf e_J$ con $J$
extraído de $\mathbf p$). Por tanto,

<!--en:874d19b5-->
donde $\odot$ denota la multiplicación elemento a elemento. Evaluar el lado
derecho requiere solo $3n$ multiplicaciones y nunca construye una matriz de
$n\times n$. En $\mathbf x=(1,-0.5,2)$ y $\mathbf v=(1,0.5,-1)$, tenemos
$\mathbf p=(0.2537,0.0566,0.6897)$ y $\mathbf p^\top\mathbf v=-0.4077$, lo que
da

<!--en:90ad5fe4-->
Esta comprobación es genuina, a diferencia de probar con una forma cuadrática
$\tfrac12\mathbf x^\top\mathbf A\mathbf x$. En una cuadrática, el gradiente en
$\mathbf v$ coincide con $\mathbf H\mathbf v$, por lo que una implementación con
errores podría pasar la prueba; en cambio, para log-sum-exp, $\mathbf H$ varía
con $\mathbf x$, y el gradiente en $\mathbf v$,
$\operatorname{softmax}(\mathbf v)=(0.574,0.348,0.078)$, está muy lejos de
$\mathbf H\mathbf v$.

<!--en:b9dd75ad-->
Con ambos modos disponibles, el esquema directo sobre inverso ocupa una sola
línea de código.

<!--en:0b19e3fd-->
MXNet carece de modo directo y su diferenciación automática de segundo orden no
cubre `exp`. Por tanto, esta pestaña evalúa la :eqref:`eq_mdl-hvp` directamente
como una diferencia central del gradiente en modo inverso con paso $h=10^{-4}$
en float64, y coincide con la fórmula analítica en aproximadamente ocho dígitos.

<!--en:86cf1417-->
Los productos calculados coinciden con la :eqref:`eq_mdl-ad-lse-hessian` en
todos los dígitos impresos, sin llegar a formar la matriz hessiana de
$3\times3$. En el ejercicio
:exref:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`, construirá el
mismo producto directamente a partir de nuestras clases `Dual` y `Var` y
comparará el esquema directo sobre inverso con el esquema inverso sobre inverso.

<!--en:7c3fde0d-->
### Diferenciación implícita

<!--en:4c2a45a6-->
No todas las magnitudes de interés provienen de una fórmula explícita. Muchas se
definen de forma implícita como la solución de una ecuación y se calculan
mediante un solucionador iterativo: el punto fijo de una recurrencia, el
equilibrio de un sistema físico o el minimizador de un problema de optimización
interno. Registrar veinte iteraciones de Newton en una cinta y retropropagar a
través de todas ellas funciona, pero almacena cada iterado intermedio y
diferencia la trayectoria particular que siguió el solucionador. ¿Podemos
obtener la derivada únicamente a partir de la ecuación que define la solución?

<!--en:0e8cd33d-->
Empecemos por el caso más sencillo posible: una sola ecuación con una incógnita,
$g(x,\theta)=x^2-\theta=0$, cuya solución es $x^\star=\sqrt\theta$. En lugar de
diferenciar la forma cerrada, diferenciamos la identidad
$x^\star(\theta)^2-\theta\equiv0$ directamente respecto a $\theta$. Esto da
$2x^\star\,dx^\star/d\theta-1=0$, y al despejar la derivada obtenemos

<!--en:ebcdcd34-->
que es efectivamente la derivada de $\sqrt\theta$ (igual a $0.25$ en
$\theta=4$). Lo decisivo es que nunca usamos una fórmula explícita para
$x^\star$, sino solo la ecuación $g(x,\theta)=0$ y el valor de la propia
solución.

<!--en:efbb7563-->
El resultado general es el *teorema de la función implícita* :cite:`Rudin.1976`,
que enunciamos sin demostración. Sea $\mathbf g(\mathbf x,\boldsymbol\theta)$
una aplicación de $\mathbb R^d\times\mathbb R^p$ en $\mathbb R^d$; supongamos
que $\mathbf g$ es continuamente diferenciable cerca de una solución
$(\mathbf x^\star,\boldsymbol\theta)$ de $\mathbf g=\mathbf 0$ y que la matriz
jacobiana $\partial\mathbf g/\partial\mathbf x$ es invertible en ese punto.
Entonces, en un entorno de $\boldsymbol\theta$, la solución es una función
diferenciable $\mathbf x^\star(\boldsymbol\theta)$. Al aplicar la regla de la
cadena a la identidad
$\mathbf g(\mathbf x^\star(\boldsymbol\theta),\boldsymbol\theta)\equiv\mathbf 0$
obtenemos
$\frac{\partial\mathbf g}{\partial\mathbf x}\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
+\frac{\partial\mathbf g}{\partial\boldsymbol\theta}=\mathbf 0$, y por tanto

<!--en:87c3eecb-->
Ambas matrices jacobianas del lado derecho se evalúan únicamente en la solución
$(\mathbf x^\star,\boldsymbol\theta)$. Calcular la matriz de derivadas completa
cuesta resolver un sistema lineal con $\partial\mathbf g/\partial\mathbf x$ por
cada parámetro, sin importar cuántas iteraciones haya necesitado el
solucionador. Mejor aún, en forma de VJP basta con resolver un solo sistema
lineal para todos los parámetros a la vez:
$\mathbf u^\top\partial\mathbf x^\star/\partial\boldsymbol\theta
=-\mathbf a^\top\partial\mathbf g/\partial\boldsymbol\theta$, donde el vector
adjunto $\mathbf a$ resuelve
$(\partial\mathbf g/\partial\mathbf x)^\top\mathbf a=\mathbf u$.

<!--en:5d2f2aea-->
Este mismo principio sustenta varias técnicas importantes del aprendizaje
automático: el método adjunto para diferenciar a través de solucionadores de
ecuaciones diferenciales ordinarias (:numref:`sec_mdl-adjoint-method`), los
modelos de equilibrio profundo :cite:`Bai.Kolter.Koltun.2019` que definen una
capa completa como un punto fijo
$\mathbf z^\star=\mathbf f(\mathbf z^\star,\boldsymbol\theta)$ y la entrenan
mediante la :eqref:`eq_mdl-implicit-grad`, y la optimización de hiperparámetros
basada en gradientes a través de una minimización interna.

<!--en:7e035981-->
Probemos la :eqref:`eq_mdl-implicit-grad` en un sistema no lineal de $2\times2$,
$g_1=x_1^2+\theta x_2-2=0$ y $g_2=x_1x_2+\theta-1=0$, resuelto con veinte pasos
de Newton, y comparemos el gradiente implícito con una diferencia central de la
salida del solucionador.

<!--en:c1d8902e-->
Ambos vectores coinciden con toda la precisión de la diferencia finita, y ninguna
de las veinte iteraciones de Newton apareció en la fórmula implícita. Como la
derivada depende solo de $\mathbf g$ y de la solución $\mathbf x^\star$,
cualquier solucionador que converja a la misma raíz produce el mismo gradiente.

<!--en:1ec136f4-->
Como cualquier teorema, el teorema de la función implícita tiene dos límites
claros, y ambos son fáciles de observar en la práctica. En primer lugar,
$\partial\mathbf g/\partial\mathbf x$ debe ser invertible en la solución. En el
ejemplo escalar $x^2=\theta$, cuando $\theta=0$ se tiene
$\partial g/\partial x=2x^\star=0$, por lo que la fórmula divide por cero, lo
que refleja la tangente vertical de $\sqrt\theta$ en el origen. En segundo
lugar, la fórmula supone que el solucionador ha convergido realmente. Para ver
qué ocurre cuando no lo ha hecho, ejecutemos el método de Newton sobre $x^2=4$
partiendo de $x=1$ y detengámonos antes de tiempo tras $k=1,2,3$ pasos;
compararemos la fórmula implícita $1/(2\tilde x_k)$ evaluada en el iterado no
convergido $\tilde x_k$ con la derivada del propio solucionador desenrollado
durante $k$ pasos (estimada mediante una diferencia central respecto a $\theta$).

<!--en:15e7b68c-->
Tras uno, dos y tres pasos, el método de Newton alcanza $2.5$, $2.05$ y
$2.00061$. Frente a la derivada verdadera $0.25$, la fórmula implícita devuelve
$0.2000$, $0.2439$ y $0.2499$, mientras que la derivada desenrollada da
$0.5000$, $0.2900$ y $0.2509$. Ambas son imprecisas antes de la convergencia: la
fórmula implícita hereda el error residual del solucionador, y la derivada
desenrollada, que diferencia el camino truncado de iteración, se desvía aún más
en este caso. La solución es sencilla: dejar primero que el solucionador
converja.

<!--en:88dbf7c8-->
Queda abierto un problema fundamental. La diferenciación automática calcula el
producto $\mathbf J_K\cdots\mathbf J_1$ con exactitud salvo el redondeo de
punto flotante, pero no puede alterar el valor de ese producto. A lo largo de
muchas capas, un producto largo de matrices jacobianas puede seguir
encogiéndose o explotando geométricamente (:numref:`sec_mdl-matrix-calculus`), y
un gradiente exacto de $10^{-20}$ no resulta más útil para el entrenamiento que
el cero. Controlar el desvanecimiento y la explosión del gradiente exige una
inicialización cuidadosa y decisiones de arquitectura adecuadas, temas que
abordaremos a partir de la :numref:`sec_numerical_stability`.

<!--en:30ac03ff-->
## Resumen

<!--en:9533ec94-->
La derivada de un programa es el producto de las matrices jacobianas de sus
pasos elementales, y la diferenciación automática evalúa ese producto sobre un
vector semilla para que cada paso sea un producto matriz-vector en lugar de un
producto matriz-matriz. El modo directo ejecuta el programa sobre números duales
para calcular un producto jacobiana-vector (una dirección de entrada) por
pasada; el modo inverso registra una cinta durante la pasada hacia adelante y la
recorre hacia atrás para calcular un producto vector-jacobiana (una dirección de
salida) por pasada. La forma de la matriz jacobiana determina qué modo resulta
más económico. Como una pérdida escalar tiene una única salida, un solo barrido
hacia atrás devuelve los gradientes de todos los parámetros con aproximadamente
tres veces el costo de evaluar la pérdida. En $(\sum_j x_j^2)^2$ con $n=200$
entradas, el modo inverso requirió $802$ operaciones frente a $80{,}200$ del modo
directo. La memoria de la cinta crece linealmente con la longitud $T$ del
cálculo, y el guardado selectivo de activaciones reduce el pico de memoria a
$2\sqrt T$ a cambio de una pasada hacia adelante adicional. Por último, componer
el modo directo sobre el modo inverso calcula productos hessiana-vector con un
pequeño múltiplo constante de una evaluación del gradiente, y el teorema de la
función implícita deriva la salida de un solucionador resolviendo un único
sistema lineal en la solución convergida.

<!--en:2294243a-->
## Ejercicios

<!--en:a52fb2b6-->
1. [code] **Pasos duales y complejos.** Tome
   $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ en $\mathbf x_0=(0.5,0.5)$ y la
   segunda columna $\mathbf J\mathbf e_2=(\cos0.5,\ 1)$ de su matriz jacobiana.
   La diferencia central
   $(\mathbf f(\mathbf x_0+t\mathbf e_2)-\mathbf f(\mathbf x_0-t\mathbf e_2))/(2t)$
   tiene un error de truncamiento de orden $t^2$ más un error de redondeo de
   orden $u/t$, donde $u\approx10^{-16}$ es la unidad de redondeo en float64.
    1. Prediga el mejor paso y el error mínimo, y luego compruebe la predicción
       para $t=10^{-1},10^{-2},\ldots,10^{-12}$ (debería obtener aproximadamente
       $2\times10^{-11}$ cerca de $t=10^{-5}$). Compare el resultado con una
       pasada de `Dual` con semilla $\mathbf e_2$. ¿Por qué no interviene ningún
       tamaño de paso en el cálculo con números duales?
    1. Repita (a) para la primera columna $\mathbf J\mathbf e_1$ y explique por
       qué la diferencia central es exacta en ese caso para todo $t$, salvo por
       el redondeo. (Indicación: $\mathbf f$ es un polinomio de grado dos en
       $x$).
    1. Sustituir $\varepsilon$ por la unidad imaginaria $i$ da la estimación de
       paso complejo $\operatorname{Im}\mathbf f(\mathbf x_0+it\mathbf e_2)/t$
       :cite:`Squire.Trapp.1998`, válida para una función $\mathbf f$ que se
       extienda analíticamente a argumentos complejos, como ocurre aquí.
       Desarrolle $\mathbf f(\mathbf x_0+it\mathbf e_2)$ hasta tercer orden en
       $t$ y demuestre que el error de la estimación es $O(t^2)$. ¿Por qué esta
       estimación no resta números casi iguales?
    1. Evalúe la estimación de paso complejo con la aritmética compleja de NumPy
       para $t=10^{-1},10^{-2},\ldots,10^{-20}$ y compare sus errores con los de
       (a). ¿Qué diferencia entre $\varepsilon^2=0$ e $i^2=-1$ provoca el error
       $O(t^2)$ del paso complejo?

<!--en:170a9bf5-->
1. [code] **Gradiente de hiperparámetros.** La regresión ridge con una
   penalización $\lambda_j>0$ por característica ajusta

   $$\mathbf w^\star(\boldsymbol\lambda)=\operatorname*{argmin}_{\mathbf w}\ \|\mathbf X\mathbf w-\mathbf y\|^2+\sum_{j=1}^d\lambda_jw_j^2$$

   sobre los datos de entrenamiento $(\mathbf X,\mathbf y)$, y su pérdida de
   validación sobre los datos $(\mathbf X_{\text{v}},\mathbf y_{\text{v}})$ es
   $V(\boldsymbol\lambda)=\|\mathbf X_{\text{v}}\mathbf w^\star(\boldsymbol\lambda)-\mathbf y_{\text{v}}\|^2$.
    1. Demuestre que $\mathbf w^\star$ satisface
       $\mathbf g(\mathbf w,\boldsymbol\lambda)=(\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda))\,\mathbf w-\mathbf X^\top\mathbf y=\mathbf 0$,
       y use la :eqref:`eq_mdl-implicit-grad` para deducir
       $\partial\mathbf w^\star/\partial\boldsymbol\lambda$.
    1. Demuestre que $\nabla_{\boldsymbol\lambda}V=-\mathbf a\odot\mathbf w^\star$,
       donde $\mathbf a$ resuelve un sistema lineal con la matriz
       $\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda)$,
       e indique su lado derecho. ¿Cuántos sistemas lineales necesita resolver
       la vía directa a través de $\partial\mathbf w^\star/\partial\boldsymbol\lambda$
       para $d$ penalizaciones, y cuántos necesita esta vía adjunta?
    1. Implemente $V$ y el gradiente adjunto en NumPy para datos aleatorios con
       $50$ ejemplos de entrenamiento, $50$ ejemplos de validación y $d=10$
       características. Compruebe el gradiente frente a diferencias centrales de
       $V$.

    *Adaptado de Alan Edelman y Steven G. Johnson,
    [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf),
    MIT 18.S096, IAP 2023, problema 1.*

<!--en:00f5d7af-->
1. [code] **Producto hessiana-vector.** ● La función
   $f(\mathbf x)=\bigl(\sum_j x_j^2\bigr)^2$ de la
   :numref:`subsec_mdl-cost-asymmetry`, evaluada en las entradas `xs0` con
   $n=200$, se construye únicamente con sumas y multiplicaciones, de modo que
   tanto `Dual` como `Var` pueden evaluarla.
    1. Deduzca $\nabla f$ y la hessiana $\mathbf H$ de $f$, y escriba
       $\mathbf H\mathbf v$ en una forma que nunca construya $\mathbf H$.
    1. Extraiga una dirección aleatoria $\mathbf v$, envuelva cada entrada $x_j$
       como `Var(Dual(x_j, v_j))` y ejecute `backprop`. Demuestre que las partes
       de valor de los adjuntos resultantes forman $\nabla f$ y que sus partes
       en $\varepsilon$ forman $\mathbf H\mathbf v$, y compare ambos resultados
       con (a) y con el producto hessiana-vector de la :numref:`subsec_mdl-hvp`
       aplicado a la misma $f$. ¿Qué operaciones de las clausuras hacia atrás se
       ejecutan en aritmética dual y por qué esto hace que el cálculo sea de
       modo directo sobre modo inverso en el sentido de la :eqref:`eq_mdl-hvp`?
    1. En su lugar, anide la cinta dentro de sí misma. Envuelva cada entrada
       como `Var(Var(x_j))` y ejecute `backprop`; ahora los adjuntos son objetos
       `Var`. Forme $\sum_j(\nabla f)_jv_j$ a partir de ellos y ejecute
       `backprop` sobre esa expresión para obtener $\mathbf H\mathbf v$ mediante
       modo inverso sobre modo inverso. Cuente los objetos `Var` que crea cada
       método, por ejemplo con un contador en `Var.__init__`, y compare ambos
       recuentos con el de un gradiente ordinario. ¿Qué método registra la
       pasada hacia atrás y qué costo tiene eso en memoria?
   :exlabel:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`

<!--en:f3e2a5f3-->
1. [code] **Guardado de checkpoints en la cinta.** ● Sea
   $x_k=x_{k-1}-0.01\,x_{k-1}^2$ para $k=1,\ldots,T$ con $T=400$ y $x_0=1$, y
   derive $x_T$ respecto a $x_0$. Como `Var` no tiene resta, registre cada paso
   como `x + (-0.01) * x * x`.
    1. Registre la cadena en la cinta con `backprop` sin modificar y cuente los
       nodos que mantiene la cinta cuando comienza el barrido hacia atrás.
    1. La función `backprop` inicializa el adjunto de salida con la semilla $1$.
       Generalícela para que acepte cualquier semilla. Demuestre que registrar
       un segmento $x_i\mapsto x_j$ a partir de una nueva hoja para $x_i$ y
       ejecutar la función `backprop` generalizada desde $x_j$ con la semilla
       $\partial x_T/\partial x_j$ devuelve $\partial x_T/\partial x_i$ en el
       adjunto de la hoja.
    1. Implemente el esquema de la :numref:`fig_mdl-cal-checkpointing` con
       segmentos de $s$ pasos: una pasada hacia adelante con números de punto
       flotante ordinarios que almacene $x_0,x_s,x_{2s},\ldots$, seguida de una
       pasada hacia atrás que vuelva a registrar un segmento cada vez, del
       último al primero, y aplique (b). Compruebe que el resultado coincide con
       el gradiente de (a).
    1. Para $s\in\{1,5,10,20,100,400\}$, indique el número de checkpoints
       almacenados, el tamaño máximo de la cinta en pasos y el número de
       evaluaciones del paso $x\mapsto x-0.01x^2$, incluida la primera pasada
       hacia adelante. Confirme la memoria $T/s+s$ de la
       :eqref:`eq_mdl-ad-checkpoint-memory`, es decir, $401,85,50,40,104,401$, y
       su minimizador $s=\sqrt T=20$. Repita el barrido de valores para $T=100$
       y $T=1600$ sobre los divisores $s\le800$ de $T$ (un único segmento de
       $1600$ pasos supera el límite de recursión predeterminado de Python en
       `backprop`). ¿Cómo escala con $T$ el valor de $s$ que minimiza la memoria
       y cuántas evaluaciones del paso necesita el mejor esquema?

<!--en:6fe9c6e5-->
1. [extended] **Capa de equilibrio.** ●● Una capa de equilibrio profundo
   :cite:`Bai.Kolter.Koltun.2019` produce como salida el punto fijo

   $$\mathbf z^\star=\tanh(\mathbf W\mathbf z^\star+\mathbf c),$$

   donde $\mathbf c$ depende de la entrada de la capa. Sea la pérdida
   $\ell=\tfrac12\|\mathbf z^\star-\mathbf y\|^2$, y escriba
   $\mathbf D=\operatorname{diag}\bigl(1-(z^\star_1)^2,\ldots,1-(z^\star_d)^2\bigr)$
   para la derivada de $\tanh$ en el punto fijo.
    1. Demuestre que la aplicación $\mathbf z\mapsto\tanh(\mathbf W\mathbf z+\mathbf c)$
       es una contracción cuando $\|\mathbf W\|_2<1$, de modo que el punto fijo
       existe y es único, y que entonces $\mathbf I-\mathbf D\mathbf W$ es
       invertible. Use la :eqref:`eq_mdl-implicit-grad` para deducir
       $\nabla_{\mathbf W}\ell$, y demuestre que es igual a
       $(\mathbf D\mathbf a)(\mathbf z^\star)^\top$ para el adjunto $\mathbf a$
       que resuelve
       $(\mathbf I-\mathbf D\mathbf W)^\top\mathbf a=\mathbf z^\star-\mathbf y$.
    1. Tome $d=20$, una matriz $\mathbf G\in\mathbb R^{d\times d}$ con
       distribución normal estándar, $\mathbf S=\mathbf G+\mathbf G^\top$ y
       $\mathbf W=\rho\,\mathbf S/\|\mathbf S\|_2$ para
       $\rho\in\{0.5,0.9,0.99\}$, y extraiga los elementos de $\mathbf c$ y
       $\mathbf y$ de forma independiente de $\mathcal N(0,0.1^2)$. En NumPy,
       calcule $\mathbf z^\star$ mediante iteración de punto fijo y el gradiente
       de (a) resolviendo un sistema lineal. Compruebe algunos de sus elementos
       frente a diferencias centrales de $\ell$.
    1. La diferenciación desenrollada ejecuta $K$ iteraciones desde
       $\mathbf z_0=\mathbf 0$ y retropropaga a través de todas ellas.
       Implemente a mano este barrido hacia atrás, con un VJP por iteración.
       Represente gráficamente en función de $K$ el error del gradiente
       desenrollado respecto al gradiente de (b), junto con el error hacia
       adelante $\|\mathbf z_K-\mathbf z^\star\|$. Compare la tasa de
       decaimiento de ambos errores con el radio espectral de
       $\mathbf D\mathbf W$. ¿Cómo se comporta el cociente entre los dos errores
       a medida que crece $K$, y por qué? ¿Cómo escala con $K$ la memoria de
       cada gradiente?
    1. Sustituya la resolución del sistema lineal por $m$ pasos de la iteración
       $\mathbf a\leftarrow(\mathbf z^\star-\mathbf y)+(\mathbf D\mathbf W)^\top\mathbf a$
       partiendo de $\mathbf a=\mathbf 0$, una serie de Neumann truncada que
       :citet:`Geng.Zhang.Bai.ea.2021` emplean como *gradiente fantasma*.
       Demuestre que este adjunto truncado da el mismo gradiente que la
       retropropagación a través de $m$ iteraciones iniciadas en
       $\mathbf z^\star$. Represente gráficamente el coseno entre el gradiente
       truncado y el exacto en función de $m$ para cada $\rho$. El gradiente
       para $m=1$ no necesita resolver ningún sistema lineal y corresponde a la
       retropropagación libre de jacobiana de :citet:`Fung.Heaton.Li.ea.2022`.
       ¿Sigue siendo una dirección de descenso para $\ell$?

<!--en:0fb82e53-->
1. [code] **Segundas derivadas en una pasada hacia adelante.** Añada
   $\varepsilon$ con $\varepsilon^3=0$ (pero $\varepsilon^2\neq0$) y escriba
   $a+b\varepsilon+c\varepsilon^2$ como una terna $(a,b,c)$.
    1. Deduzca el producto
       $(a,b,c)(a',b',c')=(aa',\ ab'+ba',\ ac'+bb'+ca')$ y demuestre que, para
       una función analítica $\varphi$,
       $\varphi(a+b\varepsilon+c\varepsilon^2)=\varphi(a)+\varphi'(a)\,b\,\varepsilon+\bigl(\varphi'(a)\,c+\tfrac12\varphi''(a)\,b^2\bigr)\varepsilon^2$.
    1. Implemente `Dual2` con `__add__`, `__mul__`, `sin` y `exp`, y evalúe
       $f(x)=\sin(x^2)+e^x$ en $(1.3,1,0)$. Demuestre que el resultado es
       $(f(1.3),\ f'(1.3),\ \tfrac12f''(1.3))$, y compruebe
       $f''(1.3)\approx-3.2806$ frente a la fórmula calculada a mano
       $f''(x)=2\cos x^2-4x^2\sin x^2+e^x$.
    1. Para $\ell:\mathbb R^n\to\mathbb R$ con entradas inicializadas con la
       dirección semilla $\mathbf v$, ¿qué devuelve la parte en $\varepsilon^2$?
       (Respuesta: $\tfrac12\mathbf v^\top\mathbf H\mathbf v$, un número).
       ¿Cuántas pasadas de este tipo hacen falta para obtener el vector
       $\mathbf H\mathbf v$ por polarización, frente a una sola pasada de modo
       directo sobre modo inverso?
    1. Escriba $\varepsilon$ como una matriz de $3\times3$ con
       $\varepsilon^3=\mathbf 0$ y verifique el producto de (a) mediante
       multiplicación de matrices.

<!--en:d09b7bf1-->
[Discusiones](https://d2l.discourse.group/t/36827)

<!--en:7cb316d6-->
Diferenciación automática<br>**números duales y modo directo · modo inverso y la cinta · gradientes de parámetros · guardado de checkpoints · HVP · diferenciación implícita**

<!--en:bbc05a5a-->
::: {.slide title="12 días frente a 30 milisegundos: la brecha de 10⁸ parámetros"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:651d8fa2-->
- **Diferencias finitas ($10^8$ pasadas):** Perturbar $10^8$ parámetros uno por uno a 10 ms/pasada toma ~11.6 días por paso.

<!--en:c0a65159-->
- **Diferenciación automática en modo inverso (1 barrido):** Devuelve las $10^8$ derivadas parciales exactas en ~3 veces el tiempo de una pasada hacia adelante (~30 ms).

<!--en:ae40f438-->
- **Columnas frente a filas de $\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$:** El modo directo propaga 1 columna de entrada por pasada; el modo inverso propaga 1 fila de salida.

<!--en:2610faa3-->
::: {.slide title="Números duales: truncamiento algebraico de series de Taylor"}

<!--en:332313f5-->
[Álgebra del modo directo]{.kicker}

<!--en:4f28132f-->
- **Aritmética dual ($a + b\varepsilon$ con $\varepsilon^2 = 0$):** $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$ codifica la regla del producto automáticamente.

<!--en:6b04d306-->
- **Potencias exactas en $x = 3$:** $(3 + \varepsilon)^2 = 9 + 6\varepsilon$ y $(3 + \varepsilon)^3 = 27 + 27\varepsilon$ sin error por tamaño de paso.

<!--en:f06cbc23-->
- **Isomorfismo con matrices de $2 \times 2$:** $a + b\varepsilon \leftrightarrow \left(\begin{smallmatrix}a & b \\ 0 & a\end{smallmatrix}\right)$.

<!--en:8c27ac44-->
::: {.slide title="Demostración de que la evaluación dual devuelve derivadas exactas"}

<!--en:9dbe3b2b-->
[Inducción estructural]{.kicker}

<!--en:095e02f6-->
- **Primitivas sobrecargadas:** Definir $\varphi(a + b\varepsilon) = \varphi(a) + \varphi'(a)b\varepsilon$ garantiza $f(x + 1\varepsilon) = f(x) + f'(x)\varepsilon$ para cualquier programa compuesto.

<!--en:41439316-->
- **Demostración por inducción estructural:** Los casos base ($c + 0\varepsilon$, $x + 1\varepsilon$) y los pasos inductivos ($+$, $\times$, $\varphi \circ g$) conservan las derivadas exactas del camino ejecutado, incluso a través de bucles y ramificaciones.

<!--en:ef769299-->
::: {.slide title="Implementación de números duales mediante sobrecarga de operadores"}

<!--en:19b3043c-->
[Motor de modo directo]{.kicker}

<!--en:b58b88bd-->
En Python, una breve clase `Dual(a, b)` sobrecarga `+`, `*`, `sin`, `exp` y `log` para propagar en paralelo el valor `a` y la tangente `b` ($\dot{v}$). Evaluar $f(x) = \sin(x^2) + e^x$ en `Dual(1.3, 1.0)` devuelve $f(1.3)$ y $f'(1.3) = 2x\cos(x^2) + e^x$ en una sola llamada:

<!--en:76955e2d-->
Tanto el valor de la función ($4.6622$) como la derivada ($3.360101$) coinciden con la fórmula analítica en todos los dígitos impresos, sin ningún tamaño de paso que ajustar.

<!--en:fb520941-->
::: {.slide title="Modo directo en log-sum-exp: una pasada por entrada"}

<!--en:c192c596-->
[El cuello de botella O(n)]{.kicker}

<!--en:4786f646-->
- **Una derivada parcial por ejecución:** Inicializar la entrada $j$ con `Dual(x_j, 1.0)` extrae solo $\partial\ell/\partial x_j = p_j$, por lo que se requieren $n$ pasadas para $n$ entradas.

<!--en:0e36160e-->
::: {.slide title="Productos jacobiana-vector (JVP) y tangentes vectoriales"}

<!--en:a9290b1c-->
[Columnas frente a aritmética]{.kicker}

<!--en:40fe3780-->
- **JVP direccional:** Inicializar las entradas con $\mathbf{x} + \mathbf{v}\varepsilon$ evalúa $\mathbf{f}(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ en una pasada.

<!--en:549b80fc-->
- **Ilusión de la tangente vectorial:** Pasar tangentes en array de longitud $n$ ($\mathbf{I}_n$) se ejecuta en una sola llamada de Python, pero realiza la misma aritmética vectorial $O(n)$ en cada operación primitiva.

<!--en:a7b8faee-->
::: {.slide title="Dos órdenes de asociación: JVP (derecha) frente a VJP (izquierda)"}

<!--en:6eb31bba-->
[Regla de complejidad]{.kicker}

<!--en:2a8139a2-->
- **Nunca materializar matrices jacobianas intermedias:** Los motores de diferenciación automática multiplican un vector semilla a través de $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$ paso a paso, ya sea en modo directo ($\mathbf{J}\mathbf{v} = \mathbf{J}_K(\cdots(\mathbf{J}_1\mathbf{v}))$) o inverso:
  $$\mathbf{u}^\top\mathbf{J} = \bigl((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1}\cdots\bigr)\mathbf{J}_1$$

<!--en:6452ac3f-->
- **Ajustarse a la dimensión más corta de $\mathbf{J} \in \mathbb{R}^{m \times n}$:**
  - **Modo directo:** $1$ barrido por dirección de entrada ($n$ barridos para la matriz $\mathbf{J}$ completa; ideal cuando $n \ll m$).
  - **Modo inverso:** $1$ barrido por dirección de salida ($m$ barridos para la matriz $\mathbf{J}$ completa; para una pérdida escalar $m = 1$, **un barrido** da el gradiente completo).

<!--en:1d7d183c-->
::: {.slide title="Por qué el modo inverso necesita una cinta (lista de Wengert)"}

<!--en:b5685e3f-->
[Asimetría de ejecución]{.kicker}

<!--en:2ee9baee-->
- **Tangentes ($\dot{v}$) frente a adjuntos ($\bar{v}$):**
  - La tangente $\dot{v} = \frac{\mathrm{d}v}{\mathrm{d}x}$ depende solo de las operaciones **anteriores** a $v$ y fluye hacia adelante junto con los valores sin guardar historial.
  - El adjunto $\bar{v} = \frac{\mathrm{d}\ell}{\mathrm{d}v}$ depende de cada consumidor **posterior** a $v$ ($\bar{v} = \sum_c \bar{c}\frac{\partial c}{\partial v}$) y fluye hacia atrás en contra de la ejecución.

<!--en:71f2c2b4-->
- **Ejecución en dos fases (Wengert, 1964; Linnainmaa, 1970):** El modo inverso primero ejecuta el programa hacia adelante registrando cada operación y valor intermedio en una **cinta**, y luego recorre esa cinta en orden topológico inverso desde $\bar{\ell} = 1$.

<!--en:147356e1-->
::: {.slide title="Anatomía de un motor de cinta en modo inverso de 40 líneas"}

<!--en:4676a2d3-->
[Motor de modo inverso]{.kicker}

<!--en:cc945a28-->
- **1. Nodo del DAG (`Var`):** Almacena `.value`, `.grad` (inicializado en `0.0`), `._parents` y `._backward(g)`.

<!--en:56ae4a61-->
- **2. Clausuras locales de VJP:** La suma añade `g` a ambos padres; el producto multiplica `g` por el `.value` hacia adelante del *otro* padre.

<!--en:46eb9ca7-->
- **3. Ordenamiento topológico en postorden:** Recorrer `reversed(order)` desde `node.grad = 1.0` garantiza que el adjunto de cada hijo se acumule antes de ejecutar `v._backward(v.grad)`.

<!--en:6ad7674e-->
::: {.slide title="Seguimiento a mano de una cinta en diamante: por qué += es obligatorio"}

<!--en:96013fee-->
[Nodos con múltiples consumidores]{.kicker}

<!--en:dff78b7e-->
- **Cinta hacia adelante de $y = (uv + u)^2$ en $(2, -3)$:** Registra $t = uv = -6$, $r = t + u = -4$ e $y = r \cdot r = 16$.

<!--en:373f8058-->
- **Barrido inverso desde $\bar{y} = 1$:**
  - El nodo $r$ alimenta **ambos** factores de $y = r \cdot r$, por lo que $\bar{r} = \bar{y}r + \bar{y}r = -4 + (-4) = -8$ y $\bar{t} = \bar{r}(1) = -8$.
  - La entrada $u$ alimenta **tanto** $r = t+u$ como $t = uv$, por lo que $\bar{u} = \bar{r}(1) + \bar{t}(v) = -8 + (-8)(-3) = 16$, mientras que $\bar{v} = \bar{t}(u) = -16$.

<!--en:0da59514-->
- **Por qué `+=` es esencial:** Sobrescribir con `=` en los nodos con múltiples salidas $r$ y $u$ descarta caminos paralelos.

<!--en:74423e35-->
::: {.slide title="Cinta de juguete frente a diferenciación automática en frameworks"}

<!--en:f989df99-->
[Verificación en código]{.kicker}

<!--en:5d0bb75e-->
Tanto la cinta `Var` de 40 líneas como la diferenciación automática de un framework de producción (que extiende `Var` a VJP sobre tensores) devuelven $\partial y/\partial u = 16$ y $\partial y/\partial v = -16$:

<!--en:1e6d563a-->
::: {.slide title="Por qué los gradientes de parámetros cuestan ~3 pasadas hacia adelante"}

<!--en:37a84155-->
[Presupuesto aritmético]{.kicker}

<!--en:525f526d-->
- **Tres productos matriciales por capa ($\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$):**
  1. Pasada hacia adelante: $\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$ ($d_k d_{k-1}$ multiplicaciones, guarda $\mathbf{h}_{k-1}$).
  2. Gradiente de los pesos: $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k\mathbf{h}_{k-1}^\top$ ($d_k d_{k-1}$ multiplicaciones).
  3. Propagación del adjunto: $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top\bar{\mathbf{h}}_k$ ($d_k d_{k-1}$ multiplicaciones).

<!--en:b99048fe-->
- **Costo total:** $3\times$ una pasada hacia adelante (dentro de la cota $3\text{--}5\times$ de Baur-Strassen).

<!--en:6c3ac6bf-->
::: {.slide title="Medición de la brecha de operaciones: 80 200 frente a 802"}

<!--en:a55ebaca-->
[Benchmark empírico]{.kicker}

<!--en:80cf68d6-->
- **Benchmark $f(\mathbf{x}) = (\sum_{j=1}^{200} x_j^2)^2$ ($2n+1 = 401$ operaciones):** El modo directo toma $200 \times 401 = 80{,}200$ operaciones; el modo inverso toma $2 \times 401 = 802$ operaciones (aceleración de $100\times$).

<!--en:4f0b3537-->
::: {.slide title="El cuello de botella de la memoria y el guardado selectivo de activaciones"}

<!--en:c67bfd6a-->
[Compromiso memoria-cómputo]{.kicker}

<!--en:8d42df11-->
- **Por qué el modo inverso está limitado por memoria:** Un cálculo de $T$ pasos almacena las $T$ activaciones intermedias en la cinta hasta que el barrido hacia atrás las consume.

<!--en:dd199fef-->
- **Guardado selectivo cada $s$ pasos (Chen et al., 2016):** Guardar solo $T/s$ checkpoints durante la pasada hacia adelante; durante el barrido hacia atrás, recalcular cada segmento de longitud $s$ a partir de su checkpoint sobre una cinta local de tamaño $s$.

<!--en:ce0e78af-->
- **Longitud óptima de segmento $s^\star = \sqrt{T}$:** El pico de memoria es
  $$M(s) = \frac{T}{s} + s \ge 2\sqrt{T}$$
  Con $T = 400$ ($s^\star = 20$), el pico de memoria se reduce $10\times$ ($401 \to 40$) a cambio de solo **una pasada hacia adelante adicional**.

<!--en:8ef60dce-->
::: {.slide title="Primitivas componibles: JVP y VJP en frameworks" only="pytorch,tensorflow,jax"}

<!--en:3c39c8b8-->
[API de los frameworks]{.kicker}

<!--en:77f637f8-->
Los frameworks modernos exponen ambos operadores lineales, `jvp` en modo directo ($\mathbf{J}\mathbf{v}$) y `vjp` en modo inverso ($\mathbf{u}^\top\mathbf{J}$), como transformaciones componibles de orden superior. En $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ evaluada en $(0.5, 0.5)^\top$ con $\mathbf{v} = \mathbf{u} = (1, 2)^\top$:

<!--en:4be003e2-->
Tanto $\mathbf{J}\mathbf{v} = (2.7552, 2.5)^\top$ como $\mathbf{u}^\top\mathbf{J} = (2.0, 2.8776)$ requieren un solo barrido y nunca reservan memoria para una matriz de $m \times n$. Materializar la matriz jacobiana densa $\mathbf{J}$ solo cuando $\min(m, n)$ sea pequeño o cuando se necesite $\det \mathbf{J}$ (p. ej., flujos normalizantes).

<!--en:f154ddaf-->
::: {.slide title="Primitivas componibles: JVP y VJP en frameworks" only="mxnet"}

<!--en:3c39c8b8-2-->
[API de los frameworks]{.kicker}

<!--en:176a8091-->
El modo directo da $\mathbf{J}\mathbf{v}$ y el modo inverso da $\mathbf{u}^\top\mathbf{J}$. En $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ evaluada en $(0.5, 0.5)^\top$ con $\mathbf{v} = \mathbf{u} = (1, 2)^\top$:

<!--en:2da4ced5-->
La diferenciación automática de MXNet solo admite el modo inverso. Esta pestaña construye $\mathbf{J}$ a partir de dos VJP, uno por fila, y luego la multiplica por $\mathbf{v}$; en una aplicación de $2\times2$, esto no cuesta más que dos JVP. Materializar la matriz jacobiana densa $\mathbf{J}$ solo cuando $\min(m, n)$ sea pequeño o cuando se necesite $\det \mathbf{J}$ (p. ej., flujos normalizantes).

<!--en:7e9d2325-->
::: {.slide title="Productos hessiana-vector (HVP) sin formar H"}

<!--en:5591a93f-->
[Diferenciación automática de segundo orden]{.kicker}

<!--en:2ef33b9a-->
- **Evitar la hessiana de 4 TB ($n = 10^6$):** Los métodos de segundo orden solo necesitan $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}(\mathbf{x})\mathbf{v} = \left.\frac{d}{dt}\nabla\ell(\mathbf{x} + t\mathbf{v})\right|_{t=0}$.

<!--en:2a7f9002-->
- **Truco directo sobre inverso de Pearlmutter:** Ejecutar un JVP en modo directo (inicializado con la tangente $\mathbf{v}$) a través del gradiente en modo inverso calcula $\mathbf{H}\mathbf{v}$ en tiempo y memoria $O(n)$ sin registrar una segunda cinta.

<!--en:85b08e80-->
::: {.slide title="Verificación del HVP directo sobre inverso en log-sum-exp" only="pytorch,tensorflow,jax"}

<!--en:f5176dd2-->
[Comprobación en forma cerrada]{.kicker}

<!--en:8f7befdf-->
Para log-sum-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$, el gradiente es $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$ y la hessiana es $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, de modo que $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ en $3n$ multiplicaciones escalares:

<!--en:3a726c4f-->
En $\mathbf{x} = (1, -0.5, 2)^\top$ y $\mathbf{v} = (1, 0.5, -1)^\top$, el esquema directo sobre inverso devuelve $(0.3571, 0.0514, -0.4085)^\top$ y coincide con $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ en todos los dígitos sin construir una matriz de $3 \times 3$.

<!--en:78e43d13-->
::: {.slide title="Verificación del HVP en log-sum-exp" only="mxnet"}

<!--en:f5176dd2-2-->
[Comprobación en forma cerrada]{.kicker}

<!--en:8f7befdf-2-->
Para log-sum-exp $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$, el gradiente es $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$ y la hessiana es $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, de modo que $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ en $3n$ multiplicaciones escalares:

<!--en:b6f0d506-->
MXNet carece de modo directo y su diferenciación automática de segundo orden no cubre `exp`. Por tanto, esta pestaña evalúa $\mathbf{H}\mathbf{v}$ como una diferencia central del gradiente en modo inverso con paso $h=10^{-4}$ en float64: en $\mathbf{x} = (1, -0.5, 2)^\top$ y $\mathbf{v} = (1, 0.5, -1)^\top$ devuelve $(0.3571, 0.0514, -0.4085)^\top$ y coincide con $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ sin construir una matriz de $3 \times 3$.

<!--en:8d284edf-->
::: {.slide title="Diferenciación implícita a través de solucionadores iterativos"}

<!--en:e6863620-->
[Teorema de la función implícita]{.kicker}

<!--en:fc9c9162-->
- **Capas de equilibrio ($\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta}) = \mathbf{0}$):** Diferenciar en la raíz da $\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^{-1}\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ con memoria $O(1)$ (sin cinta desenrollada del solucionador).

<!--en:9cd03012-->
- **Un solo sistema lineal adjunto:** Resolver $\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^\top\mathbf{a} = \mathbf{u}$ una sola vez para $\mathbf{a} \in \mathbb{R}^d$ y luego formar $\mathbf{u}^\top\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$.

<!--en:0a39f007-->
::: {.slide title="Gradiente implícito frente a desenrollar 20 pasos de Newton"}

<!--en:c43b303c-->
[Gradientes independientes del solucionador]{.kicker}

<!--en:4d2a6e25-->
En el sistema no lineal de $2 \times 2$ dado por $g_1(x, \theta) = x_1^2 + \theta x_2 - 2 = 0$ y $g_2(x, \theta) = x_1 x_2 + \theta - 1 = 0$ en $\theta = 0.3$, calcular $-\bigl(\frac{\partial \mathbf{g}}{\partial \mathbf{x}}\bigr)^{-1}\frac{\partial \mathbf{g}}{\partial \theta}$ una sola vez en la raíz convergida $\mathbf{x}^\star$ coincide con las diferencias centrales del solucionador de Newton de 20 pasos en 8 dígitos:

<!--en:7063b21f-->
El costo de memoria es $O(1)$ respecto al número de pasos del solucionador $K$, y cualquier solucionador (Newton, aceleración de Anderson, iteración de punto fijo) que alcance $\mathbf{x}^\star$ produce exactamente el mismo gradiente implícito.

<!--en:7bc07111-->
::: {.slide title="Dos modos de fallo de la diferenciación implícita"}

<!--en:de8134d3-->
[Condiciones de contorno]{.kicker}

<!--en:b8430f07-->
- **1. Matriz jacobiana singular ($\partial g/\partial x = 0$):** En $\theta = 0$ para $x^2 - \theta = 0$, $1/(2x^\star)$ divide por cero.

<!--en:b573b9d4-->
- **2. Solucionador no convergido ($\tilde{x}_k \not\to x^\star$):** En $k = 1$ para $\theta = 4$, tanto el gradiente implícito ($0.20$) como el desenrollado ($0.50$) se alejan de $0.25$ hasta $k \ge 3$.

<!--en:7ad5fa4d-->
::: {.slide title="Lo que la diferenciación automática no corrige: productos mal condicionados"}

<!--en:9b2d7c33-->
[Perspectiva arquitectónica]{.kicker}

<!--en:eedf1d6a-->
- **Evaluación exacta de un número que se desvanece:** Si 50 capas reducen cada una las activaciones en un factor de $0.5\times$, la diferenciación automática en modo inverso calcula $0.5^{50} \approx 8.9 \times 10^{-16}$ con rapidez y exactitud, pero el entrenamiento se estanca.

<!--en:d0f98d52-->
- **Soluciones arquitectónicas:** Mantener los valores singulares de $\mathbf{J}_K \cdots \mathbf{J}_1$ cerca de $1$ requiere inicialización de Xavier/He, LayerNorm/BatchNorm y conexiones de salto residual.

<!--en:6ba822ce-->
::: {.slide title="Repaso de conceptos: diferenciación automática"}

<!--en:b6d9a92f-->
[Repaso y práctica]{.kicker}

<!--en:2fa9c400-->
Comprobar el dominio del modo directo frente al inverso, el guardado selectivo de activaciones y la diferenciación implícita:

<!--en:247cb8b0-->
1. **Elección del modo más barato:** Se tiene un codificador $\mathbf{f} : \mathbb{R}^{3} \to \mathbb{R}^{1000}$ que transforma 3 parámetros de pose de cámara en una columna renderizada de 1000 píxeles, y se necesita su matriz jacobiana completa $\mathbf{J}$ de $1000 \times 3$. ¿Cuántos barridos necesita el modo directo frente al modo inverso?

<!--en:b1d28632-->
2. **Presupuesto de guardado selectivo de activaciones:** Una red recurrente profunda se desenrolla durante $T = 10{,}000$ pasos temporales. ¿Cuántos estados intermedios debe almacenar el modo inverso estándar y cuál es el pico mínimo de memoria $2\sqrt{T}$ que se alcanza con el guardado selectivo óptimo de un solo nivel?

<!--en:d1992386-->
3. **Resolución implícita adjunta:** En la regresión ridge $\mathbf{w}^\star(\boldsymbol{\lambda})$ con $d = 5000$ penalizaciones de regularización $\lambda_j$, calcular $\partial\mathbf{w}^\star/\partial\boldsymbol{\lambda}$ directamente requiere resolver $5000$ sistemas lineales. ¿Cuántos sistemas lineales requiere resolver la vía adjunta mediante VJP para calcular el gradiente de la pérdida de validación escalar $V(\mathbf{w}^\star(\boldsymbol{\lambda}))$ respecto a las $5000$ penalizaciones?

<!--en:27050d7c-->
::: {.slide title="Repaso de conceptos: diferenciación automática (cont.)"}

<!--en:b6d9a92f-2-->
[Repaso y práctica]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:98a9757b-->
1. Aquí $n = 3 \ll m = 1000$: **el modo directo solo necesita $3$ barridos de JVP** (uno por columna de entrada $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3$, sin memoria de cinta), mientras que el modo inverso requeriría $1000$ barridos de VJP.

<!--en:25ded5b3-->
2. El modo inverso estándar almacena los $10{,}000$ estados; guardar un checkpoint cada $s^\star = \sqrt{10{,}000} = 100$ pasos mantiene como máximo $T/s + s = 100 + 100 = 200$ estados en memoria (una **reducción de memoria de $50\times$** a cambio de una pasada hacia adelante adicional).

<!--en:0bf63e8e-->
3. **Solo $1$ sistema lineal:** Resolver $(\partial\mathbf{g}/\partial\mathbf{w})^\top \mathbf{a} = \nabla_{\mathbf{w}} V$ una sola vez para el vector adjunto $\mathbf{a} \in \mathbb{R}^{5000}$ proporciona las $5000$ derivadas respecto a los hiperparámetros mediante $-\mathbf{a}^\top(\partial\mathbf{g}/\partial\boldsymbol{\lambda})$.

<!--en:f38cfc42-->
::: {.slide title="Resumen: modos y costos de la diferenciación automática"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:060e1ce6-->
| Método / técnica | Mecanismo matemático | Perfil de complejidad y memoria |

<!--en:93e98a4f-->
| **Modo directo (JVP)** | Números duales $f(\mathbf{x}+\mathbf{v}\varepsilon) = f(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$ ($\varepsilon^2=0$) | $1$ pasada por semilla de entrada ($n$ pasadas para $\mathbb{R}^n \to \mathbb{R}^m$); memoria adicional $O(1)$ |

<!--en:7d67e925-->
| **Modo inverso (VJP)** | Cinta hacia adelante + barrido inverso $\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$ | $1$ barrido por semilla de salida ($1$ barrido para pérdida escalar, $\sim 3\times$ operaciones de punto flotante hacia adelante); memoria de cinta $O(T)$ |

<!--en:8ee8d5ac-->
| **Gradiente de pesos de una capa** | $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k \mathbf{h}_{k-1}^\top$, $\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top \bar{\mathbf{h}}_k$ | $2 d_k d_{k-1}$ multiplicaciones hacia atrás frente a $1 d_k d_{k-1}$ hacia adelante |

<!--en:644e5d60-->
| **Guardado selectivo de activaciones** | Guardar uno de cada $s$ pasos; recalcular segmentos de longitud $s$ | Reduce la memoria de cinta de $T$ a $T/s + s = 2\sqrt{T}$ con $s = \sqrt{T}$ (+1 pasada hacia adelante) |

<!--en:4107acde-->
| **HVP directo sobre inverso** | $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}\mathbf{v} = \frac{d}{dt}\nabla\ell(\mathbf{x}+t\mathbf{v})\big|_{t=0}$ | Producto hessiana-vector exacto en $O(1)$ barridos sin almacenar la hessiana en $O(n^2)$ |

<!--en:4e8aa0fe-->
| **Diferenciación implícita** | $\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta})=\mathbf{0}$ $\Rightarrow$ $(\frac{\partial\mathbf{g}}{\partial\mathbf{x}})^\top\mathbf{a} = \mathbf{u}$, $\nabla_{\boldsymbol{\theta}}\ell = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ | Diferencia raíces convergidas en $1$ sistema lineal y memoria $O(1)$ |
