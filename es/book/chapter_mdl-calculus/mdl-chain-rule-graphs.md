<!--en:79fa9fa0-->
# La regla de la cadena en grafos computacionales

<!--en:9b276d51-->
Cada paso de entrenamiento en este libro comienza con una sola llamada, `backward()` o `grad`, que devuelve la pendiente de la pérdida respecto a cada peso de la red. En la :numref:`sec_mdl-multivariable_calculus` vimos qué significan esas pendientes: juntas forman el gradiente, el vector que predice cómo cambia la pérdida ante cualquier pequeño desplazamiento conjunto de los parámetros. Lo que aún no hemos explicado es cómo calcula un programa millones de estas pendientes aproximadamente en el tiempo que tarda en evaluar la red unas pocas veces. El enfoque ingenuo, que consiste en perturbar ligeramente un peso cada vez y volver a ejecutar la red para cada perturbación, requiere una pasada independiente por peso y se vuelve inviable con rapidez.

<!--en:1cc5c285-->
La regla de la cadena logra un rendimiento mucho mejor, y el motivo se ve con claridad incluso antes de escribir una sola expresión algebraica. Una red neuronal es una composición profunda de funciones simples, por lo que las derivadas respecto a sus numerosos pesos comparten casi todo el trabajo: la influencia de cada peso debe atravesar las capas posteriores para llegar a la pérdida. Una única fórmula anidada oculta esta estructura compartida, mientras que un *grafo computacional* la deja al descubierto: un nodo para cada valor intermedio y una arista dirigida para cada dependencia directa. Vista sobre un grafo, la regla de la cadena se convierte en una suma sobre caminos, y aprovechar el trabajo compartido equivale a elegir cómo agrupar esa suma. Agrupar los caminos desde la salida hacia atrás produce la derivada respecto a cada entrada en una sola pasada. Esa agrupación es la retropropagación.

<!--en:d586f615-->
Para que cada paso sea concreto y fácil de comprobar a mano, trabajaremos en todo momento con pequeños grafos de variables escalares con valores enteros. Todo el desarrollo se apoya en un único resultado de la :numref:`sec_mdl-multivariable_calculus`: cerca de cualquier punto donde una función es diferenciable, su cambio se aproxima mediante el producto escalar del paso con su gradiente, es decir, el modelo lineal de la :numref:`subsec_mdl-gradient`. En las dos secciones siguientes extenderemos esta idea a capas que transforman vectores en vectores y mediremos su costo computacional en redes reales.

<!--en:c290ea67-->
## La regla de la cadena como suma sobre caminos

<!--en:1672aa14-->
### Un grafo de escalares

<!--en:d0d323f9-->
Comencemos con un ejemplo concreto lo bastante pequeño como para seguirlo por completo a mano. Cuatro entradas escalares $w, x, y, z$ pasan por dos capas de variables intermedias para producir una única salida escalar:

<!--en:8e2b508f-->
Estas ecuaciones definen un grafo dirigido acíclico (:numref:`fig_mdl-chain-1`), donde cada nodo almacena un valor intermedio y cada flecha indica una dependencia funcional directa. Las operaciones de elevar al cuadrado no tienen nada de especial; las elegimos solo porque mantienen como enteros exactos todos los valores intermedios y las derivadas. A lo largo de esta sección, $f$ denota la salida escalar del grafo en estudio.

<!--en:77989587-->
![Grafo de dependencias de la :eqref:`eq_mdl-multi_func_def`: cada nodo representa una variable y cada arista dirigida indica una dependencia funcional directa.](../img/mdl-cal-chain-net1.svg)

<!--en:1a33eb2a-->
### Dos caminos a través de un paso

<!--en:e8af79fb-->
Antes de abordar todo el grafo, consideremos solo su paso compuesto final, $f(u(a,b), v(a,b))$, y preguntémonos cómo responde $f$ al perturbar $a$ en una pequeña cantidad $\epsilon$. Ambos nodos intermedios registran la perturbación según sus derivadas parciales: $u$ pasa a $u + \epsilon\frac{\partial u}{\partial a}$ y $v$ pasa a $v + \epsilon\frac{\partial v}{\partial a}$. Al sustituir ambos desplazamientos en la aproximación lineal de primer orden (:numref:`subsec_mdl-gradient`) de $f$, obtenemos

<!--en:e949353b-->
Al identificar el coeficiente de $\epsilon$ obtenemos la derivada de la función compuesta respecto a $a$, que constituye la regla de la cadena en varias variables:

<!--en:50a33455-->
Observemos los dos símbolos distintos de diferenciación; a partir de aquí los mantendremos estrictamente separados. La $\partial$ curva denota la derivada de la función que define un único nodo respecto a uno de sus argumentos directos, con sus demás argumentos fijos. La $\mathrm{d}$ recta denota la derivada *total* $\mathrm{d}f/\mathrm{d}a$, que permite que responda toda variable posterior a $a$. (Para un nodo de entrada, la derivada total coincide con la derivada parcial ordinaria de $f$ vista únicamente como función de las entradas). Geométricamente, hay dos *caminos* dirigidos por los que $a$ influye en $f$: $a \to u \to f$ y $a \to v \to f$. Cada camino aporta el producto de las derivadas a lo largo de sus aristas, y la derivada total suma esas contribuciones sobre todos los caminos.

<!--en:2b3a028d-->
Esta deducción refleja la demostración de la regla de la cadena en una variable (:numref:`sec_mdl-derivative_table`): introducimos el cambio lineal de las funciones internas en el modelo lineal de la función externa. Sin embargo, como dos variables se desplazan de forma simultánea, $f$ debe ser *diferenciable* en $(u, v)$, no solo poseer derivadas parciales. Recordemos el contraejemplo $2xy/(x^2+y^2)$ de la :numref:`subsec_mdl-gradient`: a lo largo de la diagonal $x = y = t$, ambas derivadas parciales se anulan en el origen, por lo que la regla de la cadena prediría una derivada de $0$ en $t = 0$, pero la función salta de forma discontinua de $0$ a $1$ en ese punto.

<!--en:c5d798b3-->
### Derivadas de arista y derivadas totales

<!--en:f322f94e-->
El mismo razonamiento se extiende por inducción a cualquier grafo dirigido acíclico. Definimos la *derivada de arista* (en inglés, edge derivative) de un nodo respecto a uno de sus padres como la derivada parcial de la función de ese nodo respecto a dicho padre, con todos los demás padres fijos. Entonces la derivada total de una salida $f$ respecto a una entrada $x$ es

<!--en:61a80f28-->
En palabras, cada camino dirigido de $x$ a $f$ multiplica las tasas locales de cambio a lo largo de sus aristas, y la derivada total suma esos productos.

<!--en:8dbb8527-->
Un grafo con una conexión de salto (en inglés, skip connection) deja claro por qué nunca deben confundirse las derivadas de arista y las derivadas totales. Consideremos el sistema de cinco nodos

<!--en:aef4de5c-->
Aquí $f$ depende de $r$ y $s$, y también directamente de $p$ mediante una arista de salto (:numref:`fig_mdl-chain-2`). En consecuencia, la entrada $y$ llega a $f$ por tres caminos distintos: $y \to p \to r \to f$, el atajo $y \to p \to f$ y $y \to q \to s \to f$. Las derivadas de arista locales son $\partial f/\partial r = \partial f/\partial p = \partial f/\partial s = 1$, $\partial r/\partial p = 2p$, $\partial s/\partial q = 2q$, $\partial p/\partial y = 1$ y $\partial q/\partial y = -1$. Al sumar los productos de los tres caminos obtenemos

<!--en:fc5cf4d8-->
Podemos comprobarlo directamente al sustituir todo en $f$: $f = (x+y)^2 + (x+y) + (x-y)^2$, cuya derivada respecto a $y$ es, en efecto, $1 + 4y$. En $(x, y) = (1, 2)$, tenemos $p = 3$ y $q = -1$, de modo que los tres caminos aportan $6 + 1 + 2 = 9 = 1 + 4 \cdot 2$. Observemos la marcada distinción en el nodo $p$: la derivada de *arista* $\partial f/\partial p$ es solo $1$ (con $r$ fijo), mientras que la derivada *total* $\mathrm{d}f/\mathrm{d}p$ tiene en cuenta tanto la arista de salto como la ruta indirecta a través de $r$, lo que da $2p + 1 = 7$. Confundir estas dos magnitudes es el error más frecuente al aplicar la regla de la cadena en varias variables.

<!--en:9d185778-->
![Grafo de dependencias de la :eqref:`eq_mdl-multi_func_def_2`. La entrada $y$ llega a $f$ por tres caminos: $y\to p\to r\to f$, la arista de salto $y\to p\to f$ y $y\to q\to s\to f$.](../img/mdl-cal-chain-net2.svg)

<!--en:1d9f6bb7-->
Esta perspectiva de suma sobre caminos también explica cómo viajan los gradientes por las arquitecturas profundas. Los mecanismos que abren o cierran caminos, como las puertas de una LSTM (:numref:`sec_lstm`) o las conexiones de salto de una red residual (:numref:`sec_resnet`), moldean el aprendizaje de forma directa al controlar qué caminos llevan la señal de gradiente de vuelta hacia las capas anteriores.

<!--en:c3c9823b-->
## Retropropagación

<!--en:5cbd0f46-->
Como identidad matemática, la suma sobre caminos de la :eqref:`eq_mdl-chain-rule-paths`
es completamente general: proporciona todas las derivadas de cualquier grafo computacional.
Sin embargo, resulta inviable como algoritmo literal, porque el número de caminos
puede crecer de manera exponencial con la profundidad. Incluso una cadena sencilla de $m$ etapas con dos
nodos en paralelo por etapa contiene ya $2^m$ caminos de principio a fin.
Por fortuna, esos caminos se solapan en gran medida, y cualquier producto parcial compartido por muchos
caminos solo necesita calcularse una vez. El orden en que factorizamos esos
productos parciales compartidos determina el costo computacional.

<!--en:b052fdcc-->
### Modo directo

<!--en:0d53ea45-->
Comparemos dos formas de factorizar la suma en la función de cuatro entradas de la
:eqref:`eq_mdl-multi_func_def` en el punto $(w, x, y, z) = (1, 1, -2, 1)$. Una
*pasada hacia adelante* (en inglés, forward pass) evalúa los nodos en orden topológico: $a = 1^2 = 1$,
$b = 3^2 = 9$, $u = 10^2 = 100$, $v = (-8)^2 = 64$ y $f = 164^2 = 26896$.
A partir de estos valores de los nodos obtenemos todas las derivadas de arista locales:

<!--en:6fe669d2-->
Cada derivada de arista es un número local que se calcula únicamente a partir de un nodo y de sus
padres inmediatos.

<!--en:0de02097-->
Para hallar $\mathrm{d}f/\mathrm{d}w$, observemos que los cuatro caminos de $w$ a $f$
pasan primero por $a$ o $b$ y luego por $u$ o $v$. Al factorizar los caminos
desde la entrada $w$ hacia adelante por el grafo obtenemos

<!--en:fc39b061-->
Las dos sumas entre paréntesis son $\mathrm{d}u/\mathrm{d}w = 160$ y
$\mathrm{d}v/\mathrm{d}w = 64$, las derivadas totales de los nodos intermedios
respecto a $w$. Propagar de este modo la sensibilidad a una entrada hacia adelante por
el grafo se denomina *modo directo* (en inglés, forward mode). Podemos verificar este cálculo
en Python puro:

<!--en:01324504-->
El modo directo devuelve $\mathrm{d}f/\mathrm{d}w = 73472$, pero ninguna de sus
derivadas intermedias se puede reutilizar para $x$, $y$ o $z$: tanto
$\mathrm{d}u/\mathrm{d}w$ como $\mathrm{d}v/\mathrm{d}w$ dependen exclusivamente de $w$.
Como entrenar una red neuronal requiere las derivadas de una única pérdida escalar
respecto a todos los parámetros, calcularlas entrada por entrada desaprovecha
la mayor parte de la estructura compartida.

<!--en:bdf523ee-->
### Adjuntos y pasada hacia atrás

<!--en:d99fe186-->
La solución consiste en invertir la perspectiva: fijar la salida en lugar de la
entrada. En el modo directo fijábamos una entrada y nos preguntábamos cómo respondía a ella cada nodo
posterior. Ahora fijamos la única salida $f$ y nos preguntamos cómo responde esta a
cada nodo anterior. Definimos el *adjunto* (en inglés, adjoint) $\bar{n}$ de un nodo $n$ como la derivada
total $\mathrm{d}f/\mathrm{d}n$ de la salida respecto a $n$, es decir,
la suma de los productos de derivadas de arista sobre todos los caminos dirigidos de $n$ a
$f$. Cada uno de esos caminos debe salir de $n$ por uno de sus hijos inmediatos $c$,
y los caminos restantes de $c$ a $f$ suman $\bar{c}$. Al agrupar la suma sobre caminos
de la :eqref:`eq_mdl-chain-rule-paths` según esta primera arista se obtiene una sencilla
recurrencia:

<!--en:d431eb95-->
En el segundo miembro solo aparecen derivadas de arista locales y los adjuntos de los nodos posteriores.
Si partimos de $\bar f = 1$ y recorremos los nodos en orden
topológico inverso, el adjunto de cada hijo ya se conoce cuando lo necesitamos.
En el grafo con arista de salto de la :eqref:`eq_mdl-multi_func_def_2`, por ejemplo, la
recurrencia da $\bar r = 1$ y
$\bar p = \bar r \cdot 2p + \bar f \cdot 1 = 7$, lo que coincide con la derivada total
que hallamos antes. Al aplicar el mismo barrido al grafo de cuatro entradas obtenemos:

<!--en:058ba842-->
* $\bar{a} = \bar{u}\cdot 20 + \bar{v}\cdot(-16) = 1312$ y
  $\bar{b} = \bar{u}\cdot 20 + \bar{v}\cdot 16 = 11808$;

<!--en:febc6148-->
* $\bar{w} = \bar{x} = \bar{a}\cdot 2 + \bar{b}\cdot 6 = 73472$ y
  $\bar{y} = \bar{z} = \bar{a}\cdot 2 - \bar{b}\cdot 6 = -68224$.

<!--en:f6c81987-->
Así, una sola *pasada hacia atrás* (en inglés, backward pass) produce las derivadas parciales respecto a
las cuatro entradas a la vez (:numref:`fig_mdl-cal-backward-sweep`). Ejecutemos este
barrido hacia atrás en Python, reutilizando las derivadas de arista de la celda anterior.

<!--en:154bbe90-->
![(a) La pasada hacia adelante registra cada valor de nodo y cada derivada de arista local. (b) La pasada hacia atrás acumula los adjuntos a partir de $\bar f = 1$, lo que da $\bar a = 328\cdot 20 + 328\cdot(-16) = 1312$ y $\bar w = 1312\cdot 2 + 11808\cdot 6 = 73472$.](../img/mdl-cal-backward-sweep.svg)

<!--en:91d07a0e-->
Las derivadas respecto a $w$ y $x$ coinciden, al igual que las de
$y$ y $z$, porque $f$ solo depende de sus entradas mediante las combinaciones
$w + x$ y $y + z$.

<!--en:5f9e192e-->
Un breve recuento de operaciones concreta esta ventaja. El modo directo necesita seis
multiplicaciones por entrada (dos para cada una de las derivadas $\mathrm{d}u/\mathrm{d}w$,
$\mathrm{d}v/\mathrm{d}w$ y $\mathrm{d}f/\mathrm{d}w$), es decir, $24$ en total para
las cuatro entradas. La pasada hacia atrás requiere cuatro multiplicaciones para calcular
$\bar a$ y $\bar b$ y luego dos por entrada, es decir, $12$ en total, porque
recorre la parte superior compartida del grafo una sola vez. Un factor de dos en un
grafo de juguete es modesto, pero la brecha se amplía rápidamente con el número de entradas:
cada entrada adicional le cuesta al modo directo una pasada completa por el grafo,
mientras que la pasada hacia atrás solo necesita dos multiplicaciones más.

<!--en:c4e1ee21-->
### Retropropagación en un framework

<!--en:7d234ed0-->
El cálculo de derivadas mediante la propagación de adjuntos desde la salida hacia las
entradas es la *retropropagación* :cite:`Rumelhart.Hinton.Williams.ea.1988`, que
la :numref:`sec_backprop` aplica a los perceptrones multicapa. Todo motor moderno de
diferenciación automática ejecuta las mismas dos pasadas: registra los
valores intermedios (o las operaciones necesarias para formar las derivadas de arista) durante
la pasada hacia adelante y luego acumula los adjuntos durante la pasada hacia atrás.
Contrastemos nuestro cálculo manual con la diferenciación automática del framework
con las mismas cuatro entradas.

<!--en:b511dc74-->
El framework devuelve $(73472, 73472, -68224, -68224)$, valores que coinciden con los adjuntos
de nuestro cálculo manual. La coincidencia es exacta y no aproximada
porque cada número intermedio es un entero menor que $2^{24}$, que la precisión
simple representa sin error de redondeo.

<!--en:674d3790-->
Hasta ahora cada nodo de los grafos ha sido un escalar, y podíamos contar
las multiplicaciones a mano con facilidad. En una red neuronal real, cada
capa transforma un vector en otro, de modo que las derivadas de arista pasan a ser matrices y
el orden en que se multiplican importa mucho más que el
orden de las multiplicaciones escalares. Damos ese paso en
la :numref:`sec_mdl-matrix-calculus`.

<!--en:30ac03ff-->
## Resumen

<!--en:80fc84f9-->
En un grafo computacional, la derivada total de una salida respecto a una
entrada es igual a la suma, sobre todos los caminos dirigidos entre ambas, de los productos de
las derivadas de arista locales. El adjunto de un nodo, es decir, la derivada total de la
salida respecto a ese nodo, recoge todos los caminos que parten de él. Al factorizar
esos caminos según su primera arista saliente se obtiene una recurrencia que, ejecutada hacia atrás
desde la salida, calcula todos los adjuntos en una sola pasada. Esta acumulación inversa
es la retropropagación. En cambio, propagar una entrada hacia adelante calcula
solo la derivada de esa entrada, motivo por el cual derivar una pérdida escalar respecto
a muchos parámetros se hace siempre hacia atrás.

<!--en:2294243a-->
## Ejercicios

<!--en:fd8d1db7-->
1. [code] **Pasada hacia atrás para dos unidades tanh.** Una red con una
   entrada $x$, dos unidades ocultas y una salida calcula, para un valor
   objetivo $t$,

   $$h_i = \tanh(w_i x + b_i) \quad (i = 1, 2), \qquad f = v_1 h_1 + v_2 h_2, \qquad \ell = \tfrac12 (f - t)^2.$$

    1. Dibuje el grafo de dependencias de $\ell$. En Python puro, escriba una
       pasada hacia adelante que almacene cada valor intermedio y una pasada
       hacia atrás que devuelva las derivadas parciales de $\ell$ respecto a
       los seis parámetros $w_1, b_1, w_2, b_2, v_1, v_2$. Compruébelas con la
       diferenciación automática en $x = 1.5$, $t = 0.5$ y
       $(w_1, b_1, w_2, b_2, v_1, v_2) = (0.5, 0, -1, 0.2, 1, -0.5)$. ¿Qué
       derivada intermedia reutilizan las seis derivadas parciales?
    1. Fije $w_1 = 5$ y $x = 2$ sin cambiar los demás valores. Calcule
       $\partial \ell / \partial w_1$ con la pasada hacia atrás en Python puro
       y explique su magnitud a partir del producto de las derivadas de arista
       a lo largo de su camino. Compárelo con el valor que devuelve la
       diferenciación automática en precisión simple y explique la diferencia.
       ¿Qué implica esto para el entrenamiento de una unidad cuya preactivación
       es grande?
    1. Fije $w_1 = w_2$, $b_1 = b_2$ y $v_1 = v_2$. Demuestre a partir de la
       pasada hacia atrás que ambas unidades reciben gradientes idénticos, de
       modo que el descenso de gradiente las mantiene idénticas en cada paso.
       ¿Qué implica esto para la inicialización de las unidades ocultas?

<!--en:f18a9b71-->
1. **Caminos a través de una pila residual.** ● En un modelo unidimensional de
   las redes residuales de la :numref:`sec_resnet`, los bloques escalares
   calculan $x_{l+1} = x_l + g_l(x_l)$ para $l = 0, \ldots, m-1$ con funciones
   diferenciables $g_l$.
    1. Use la regla de la cadena para escribir $\partial x_m / \partial x_0$
       como un producto de $m$ factores.
    1. Desarrolle el producto y asocie cada término con un camino dirigido de
       $x_0$ a $x_m$ en el grafo de dependencias. ¿Cuántos caminos hay y
       cuántos pasan exactamente por $k$ de las funciones $g_l$? Compare el
       número de caminos con el número de multiplicaciones que necesita una
       pasada hacia atrás para calcular $\partial x_m / \partial x_0$.
    1. En una red entrenada de $m = 54$ bloques residuales,
       :citet:`Veit.Wilber.Belongie.2016` encontraron que casi todo el gradiente
       fluye por los caminos que atraviesan de $5$ a $17$ bloques. ¿Qué
       fracción de todos los caminos representan? Suponga ahora que
       $g_l'(x_l) = c > 0$ para cada bloque. ¿Qué valor de $c$ hace que los
       caminos que atraviesan alrededor de $11$ bloques sean los que más
       contribuyen a $\partial x_m / \partial x_0$? ¿Y qué proporción de la
       derivada aportan entonces los caminos que atraviesan de $5$ a $17$
       bloques?

<!--en:94a5ffd8-->
1. [code] **Comprobación de gradientes en precisión simple.** ● Una
   comprobación de gradientes compara una pasada hacia atrás con la diferencia
   central $\bigl(f(w + h, x, y, z) - f(w - h, x, y, z)\bigr) / (2h)$. Sea $f$
   la función de la :eqref:`eq_mdl-multi_func_def`, cuya derivada parcial
   exacta en $(w, x, y, z) = (1, 1, -2, 1)$ es
   $\partial f / \partial w = 73472$.
    1. Implemente $f$ en NumPy y calcule la diferencia central en este punto
       para $h = 10^{-1}, 10^{-2}, \ldots, 10^{-12}$, una vez en `float64` y
       otra en `float32`. Represente el error relativo frente a $h$ en ejes
       doblemente logarítmicos para ambas precisiones y determine el mejor valor
       de $h$ y el menor error relativo en cada caso.
    1. El error de la diferencia central consta de una parte de truncamiento de
       orden $h^2$ más una parte de redondeo de orden
       $\varepsilon_{\textrm{mach}} |f| / h$, donde el épsilon de máquina
       $\varepsilon_{\textrm{mach}}$ es aproximadamente $2.2 \times 10^{-16}$
       para `float64` y $1.2 \times 10^{-7}$ para `float32`. ¿En qué factores
       deberían cambiar el mejor valor de $h$ y el menor error relativo al
       pasar de `float64` a `float32`? Compare los factores predichos con los
       de la gráfica.
    1. ¿Qué tolerancia sobre el error relativo puede usar una comprobación de
       gradientes en `float32` sin rechazar una pasada hacia atrás correcta?
       ¿Por qué se ejecutan las comprobaciones de gradientes en doble
       precisión?
    1. ¿Por qué la estimación en `float32` se vuelve exactamente cero para los
       valores más pequeños de $h$?
   :exlabel:`ex_mdl-multivariable-calculus-gradient-check`

<!--en:c1136f50-->
[Discusiones](https://d2l.discourse.group/t/36877)

<!--en:6517b282-->
La regla de la cadena en grafos computacionales<br>**DAG de dependencias · derivadas de arista frente a totales · suma sobre caminos · modo directo · adjuntos y retropropagación**

<!--en:93948f9f-->
::: {.slide title="Por qué una pasada hacia atrás sustituye a un millón de perturbaciones"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:5cfd0b5d-->
- **Cuello de botella de las perturbaciones:** Perturbar uno a uno $N = 10^8$ parámetros requiere $10^8$ pasadas hacia adelante independientes.

<!--en:1368ff45-->
- **Subcaminos posteriores compartidos:** El efecto de cada parámetro inicial atraviesa exactamente las mismas capas superiores para llegar a la pérdida escalar $f$.

<!--en:72a78c07-->
- **Retropropagación como factorización de caminos:** Agrupar la regla de la cadena como suma sobre caminos desde $f$ hacia atrás reutiliza cada derivada posterior para todas las entradas.

<!--en:8eb9ca3e-->
::: {.slide title="Representación de una función como grafo de cálculo"}

<!--en:438da543-->
[Grafos dirigidos acíclicos]{.kicker}

<!--en:0932638a-->
- **Ejemplo entero concreto de 4 entradas:** Cuatro entradas $(w, x, y, z)$ pasan por los nodos de la capa 1, $a = (w + x + y + z)^2$ y $b = (w + x - y - z)^2$, y luego por los de la capa 2, $u = (a + b)^2$ y $v = (a - b)^2$, para producir la salida escalar:
  $$f(u, v) = (u + v)^2$$

<!--en:67869503-->
- **Nodos y aristas dirigidas:** Cada nodo almacena una variable intermedia, y una arista dirigida $n \to c$ indica que la fórmula que define al nodo $c$ toma directamente a $n$ como argumento.

<!--en:4504860f-->
- **Aritmética entera exacta:** Elevar al cuadrado mantiene como enteros exactos todos los valores de los nodos y las derivadas, lo que permite comprobar cada paso sin redondeo de punto flotante.

<!--en:7affa82f-->
::: {.slide title="Propagación de una perturbación por ramas paralelas"}

<!--en:27498137-->
[Regla de la cadena en varias variables]{.kicker}

<!--en:38f697ae-->
- **1. Perturbar los hijos intermedios:** Perturbar $a \mapsto a + \epsilon$ desplaza $u$ en $\Delta u \approx \epsilon\frac{\partial u}{\partial a}$ y $v$ en $\Delta v \approx \epsilon\frac{\partial v}{\partial a}$.

<!--en:a85ed1ea-->
- **2. Sustituir en el modelo lineal de $f(u, v)$:** $\Delta f \approx \frac{\partial f}{\partial u}\Delta u + \frac{\partial f}{\partial v}\Delta v$.

<!--en:d98145bd-->
- **3. Sumar las ramas paralelas:** $\frac{\mathrm{d}f}{\mathrm{d}a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}$.

<!--en:e6dae895-->
::: {.slide title="Derivadas de arista (∂) frente a derivadas totales (d)"}

<!--en:1fcc4bdb-->
[Notación y semántica]{.kicker}

<!--en:77a0a0c5-->
- **Derivada de arista $\frac{\partial c}{\partial n}$:** Derivada parcial local de la fórmula del hijo $c$ respecto al padre $n$, con **todos los demás padres directos de $c$ fijos**.

<!--en:5d5ec7d4-->
- **Derivada total (adjunto) $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$:** Tasa de cambio total de la salida final $f$ cuando se perturba el nodo $n$ y **todos los nodos posteriores responden** a lo largo de cada camino dirigido $n \to \cdots \to f$.

<!--en:8e055180-->
::: {.slide title="La regla de la cadena general como suma sobre caminos"}

<!--en:45b0fbda-->
[Fórmula de suma sobre caminos]{.kicker}

<!--en:9709fb0f-->
- **Regla de la cadena como suma sobre caminos:** $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to \cdots \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ (multiplicar a lo largo de las aristas de cada camino y sumar entre caminos paralelos).

<!--en:a9cf7fbd-->
- **Explosión exponencial de la enumeración ingenua:** Un grafo de $m$ etapas con 2 nodos paralelos por etapa tiene $2^m$ caminos; la programación dinámica (AD) factoriza los nodos compartidos en tiempo $O(|\text{Edges}|)$.

<!--en:8a58818e-->
::: {.slide title="Conexiones de salto e interferencia de múltiples caminos"}

<!--en:b02ff776-->
[Ejemplo resuelto]{.kicker}

<!--en:44e25374-->
- **Un DAG de 5 nodos con arista de salto:** Sean $p = x + y$, $q = x - y$, $r = p^2$, $s = q^2$ y $f(r, p, s) = r + p + s$.

<!--en:c869085c-->
- **Tres caminos de $y$ a $f$:** El camino $y \to p \to r \to f$ aporta $1 \cdot 2p \cdot 1 = 2p$, la arista de salto $y \to p \to f$ aporta $1 \cdot 1 = 1$ y el camino $y \to q \to s \to f$ aporta $1 \cdot 2q \cdot (-1) = -2q$:
  $$\frac{\mathrm{d}f}{\mathrm{d}y} = 2p + 1 - 2q = 1 + 4y$$

<!--en:404c69f0-->
- **En $(x, y) = (1, 2)$ ($p = 3, q = -1$):** Los tres caminos aportan $6 + 1 + 2 = 9 = 1 + 4(2)$.

<!--en:0e5cc713-->
- **Derivada de arista frente a total en el nodo $p$:** La arista de salto directa tiene $\frac{\partial f}{\partial p} = 1$ (con $r$ fijo), mientras que la derivada total es $\frac{\mathrm{d}f}{\mathrm{d}p} = 2p + 1 = 7$.

<!--en:321b69d6-->
::: {.slide title="Lección arquitectónica: ResNet y las puertas moldean los caminos"}

<!--en:8db841f9-->
[Conexión con el aprendizaje profundo]{.kicker}

<!--en:35b09515-->
- **Pila residual ($x_{l+1} = x_l + g_l(x_l)$):** Cada bloque se ramifica en una arista de salto identidad (pendiente $1$) y una rama residual (pendiente $g_l'$), lo que da $\frac{\mathrm{d}x_m}{\mathrm{d}x_0} = \prod_{l=0}^{m-1}(1 + g_l'(x_l))$.

<!--en:2b648add-->
- **Ensamble de caminos ($2^m$ caminos):** Al desarrollar el producto se obtienen $\binom{m}{k}$ caminos que pasan por $k$ bloques no lineales y saltan $m - k$ bloques con pendiente unitaria (Veit et al., 2016).

<!--en:122b468d-->
::: {.slide title="Pasada hacia adelante y derivadas de arista locales"}

<!--en:9b873311-->
[Seguimiento manual: paso 1]{.kicker}

<!--en:4945d9ff-->
- **Valores hacia adelante en $(1, 1, -2, 1)$:** La capa 1 da $a = 1^2 = 1$ y $b = 3^2 = 9$; la capa 2 da $u = 10^2 = 100$ y $v = (-8)^2 = 64$; la salida es $f = 164^2 = 26{,}896$.

<!--en:ca63b1e8-->
- **Las 14 pendientes de arista se conocen de inmediato:** Las derivadas parciales locales ($\partial a/\partial w = 2$, $\partial b/\partial w = 6$, $\partial u/\partial a = 20$, $\partial v/\partial a = -16$, $\partial f/\partial u = 328$) dependen solo de cada nodo y sus padres inmediatos.

<!--en:8665f67e-->
::: {.slide title="Modo directo: factorización de caminos desde una entrada"}

<!--en:7ce6ceb6-->
[Acumulación hacia adelante]{.kicker}

<!--en:e7cd3689-->
- **Propagar hacia adelante la sensibilidad respecto a una entrada:** Con $w$ fijo, se calcula $\mathrm{d}a/\mathrm{d}w = 2, \mathrm{d}b/\mathrm{d}w = 6 \implies \mathrm{d}u/\mathrm{d}w = 160, \mathrm{d}v/\mathrm{d}w = 64 \implies \mathrm{d}f/\mathrm{d}w = 328(160 + 64) = 73{,}472$.

<!--en:860f9882-->
- **Por qué el modo directo escala mal con $N$:** Las tangentes intermedias $\mathrm{d}u/\mathrm{d}w$ y $\mathrm{d}v/\mathrm{d}w$ son específicas de $w$, por lo que se requieren $N$ barridos independientes ($4 \times 6 = 24$ multiplicaciones) para $N$ entradas.

<!--en:13504114-->
::: {.slide title="Ejecución del modo directo en Python puro"}

<!--en:f989df99-->
[Verificación en código]{.kicker}

<!--en:cd26a198-->
Ejecutar la pasada hacia adelante y propagar la sensibilidad a $w$ en Python confirma $\mathrm{d}f/\mathrm{d}w = 73472$ con un costo de $6$ multiplicaciones para esa única entrada:

<!--en:dcf580d5-->
::: {.slide title="Ejecución del modo directo en Python puro (cont.)"}

<!--en:f989df99-2-->
[Verificación en código]{.kicker}

<!--en:592d05ac-->
Calcular el gradiente completo para las $4$ entradas en modo directo requiere $4 \times 6 = 24$ multiplicaciones ($N$ barridos hacia adelante independientes para $N$ entradas).

<!--en:05832826-->
::: {.slide title="Adjuntos y factorización de caminos en modo inverso"}

<!--en:9efce640-->
[Acumulación hacia atrás]{.kicker}

<!--en:8c634445-->
- **Invertir la perspectiva y fijar la salida $f$:** Definir el **adjunto** $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ del nodo $n$ como la derivada total de la salida final $f$ respecto a $n$, partiendo de $\bar{f} = 1$.

<!--en:5e555481-->
- **Agrupar los caminos por su primera arista saliente:** Cada camino de $n$ a $f$ pasa primero por algún hijo inmediato $c$ de $n$, y los caminos restantes de $c$ a $f$ suman $\bar{c}$:
  $$\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\,\frac{\partial c}{\partial n}$$

<!--en:d5d3e295-->
- **Un solo barrido inverso para todas las entradas:** Recorrer los nodos en orden topológico inverso garantiza que el adjunto $\bar{c}$ de cada hijo esté listo antes de calcular $\bar{n}$.

<!--en:c41ef000-->
::: {.slide title="Seguimiento del barrido hacia atrás en todos los nodos"}

<!--en:ec6dc05e-->
[Seguimiento manual: paso 2]{.kicker}

<!--en:2b5a03c6-->
- **Recurrencia descendente de adjuntos ($\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$):** Partir de $\bar{f} = 1 \implies \bar{u} = \bar{v} = 328 \implies \bar{a} = 1{,}312, \bar{b} = 11{,}808$.

<!--en:1312de57-->
- **Las 4 entradas en 12 multiplicaciones:** $\bar{w} = \bar{x} = 1312(2) + 11808(6) = 73{,}472$ y $\bar{y} = \bar{z} = 1312(2) - 11808(6) = -68{,}224$.

<!--en:2eb455af-->
::: {.slide title="Ejecución del barrido hacia atrás en Python puro"}

<!--en:f989df99-3-->
[Verificación en código]{.kicker}

<!--en:1052c74e-->
Como $\bar{a} = 1312$ y $\bar{b} = 11808$ ya resumen toda la parte superior del grafo, cada entrada adicional cuesta solo $2$ multiplicaciones en la capa inferior:

<!--en:d69a416f-->
Comprobación de simetría: $w$ y $x$ intervienen en $a$ y $b$ solo a través de $w + x$, por lo que $\bar{w} = \bar{x} = 73472$; de forma análoga, $y$ y $z$ solo intervienen a través de $y + z$ con signo menos en $b$, de modo que $\bar{y} = \bar{z} = -68224$.

<!--en:fd1a39e6-->
::: {.slide title="Verificación de adjuntos manuales con diferenciación automática"}

<!--en:9964fa76-->
[Ejecución en el framework]{.kicker}

<!--en:63e288a5-->
Todo motor moderno de diferenciación automática ejecuta exactamente este algoritmo en dos fases: registrar los valores durante la pasada hacia adelante y acumular los adjuntos durante `backward()`:

<!--en:427a0e63-->
El framework devuelve `[73472., 73472., -68224., -68224.]`, resultado que coincide bit a bit con el cálculo manual porque todo entero intermedio es menor que $2^{24} \approx 1.68 \times 10^7$, el límite exacto de enteros en IEEE 754 `float32`.

<!--en:61726cf6-->
::: {.slide title="Dificultad práctica: comprobación de gradientes en float32"}

<!--en:1b718c47-->
[Verificación numérica]{.kicker}

<!--en:184a2502-->
- **Errores contrapuestos en diferencias centrales:** El error de truncamiento escala como $O(h^2)$ para $h$ grande, mientras que la cancelación sustractiva escala como $O(\varepsilon_{\text{mach}}|f|/h)$ para $h$ pequeño, lo que produce un valor óptimo $h^\star \propto \varepsilon_{\text{mach}}^{1/3}$ y un error mínimo $O(\varepsilon_{\text{mach}}^{2/3})$.

<!--en:fc0dffbe-->
- **Por qué `float64` es imprescindible:** `float64` alcanza un error relativo de $\sim 10^{-11}$ en $h^\star \approx 10^{-5}$, mientras que `float32` se estanca en $\sim 10^{-4}$ y se anula por subdesbordamiento ($w + h == w$) para $h \le 10^{-8}$.

<!--en:56d4b52f-->
::: {.slide title="Repaso de conceptos: regla de la cadena en grafos de cálculo"}

<!--en:b6d9a92f-->
[Repaso y práctica]{.kicker}

<!--en:e76c05a1-->
Resolver estas tres preguntas sobre grafos de cálculo y adjuntos:

<!--en:417a71d1-->
1. **Derivada de arista frente a derivada total:** En el grafo $p = x + y$, $r = p^2$, $f = r + 3p$, ¿cuáles son la derivada de arista $\frac{\partial f}{\partial p}$ y la derivada total (adjunto) $\bar{p} = \frac{\mathrm{d}f}{\mathrm{d}p}$ en $p = 4$?

<!--en:a47c490d-->
2. **Adjunto intermedio compartido:** En una red con dos unidades ocultas $h_1, h_2$, predicción $f = v_1 h_1 + v_2 h_2$ y pérdida $\ell = \tfrac{1}{2}(f - t)^2$, ¿qué adjunto se calcula una sola vez y se reutiliza para todos los pesos de la red?

<!--en:b73da965-->
3. **Problema de simetría (inicialización de pesos):** Si dos unidades ocultas $h_1 = \tanh(w_1 x + b_1)$ y $h_2 = \tanh(w_2 x + b_2)$ se inicializan de forma idéntica ($w_1 = w_2$, $b_1 = b_2$, $v_1 = v_2$), ¿qué ocurre con sus adjuntos $\bar{w}_1, \bar{w}_2$ durante la retropropagación?

<!--en:557b98b6-->
**Respuestas:**

<!--en:5bfb03e0-->
1. La derivada de arista directa con $r$ fijo es $\frac{\partial f}{\partial p} = 3$. La derivada total suma ambos caminos que parten de $p$: $\bar{p} = \frac{\partial f}{\partial r}\frac{\partial r}{\partial p} + \frac{\partial f}{\partial p} = 1(2p) + 3 = 2(4) + 3 = 11$.

<!--en:29209686-->
2. Todos los caminos de los parámetros hacia $\ell$ pasan por $f$, de modo que el adjunto de la predicción $\bar{f} = \frac{\mathrm{d}\ell}{\mathrm{d}f} = f - t$ se calcula una sola vez y lo comparten todos los parámetros.

<!--en:fb20f7c0-->
3. Como los dos caminos son simétricos, $\bar{h}_1 = \bar{h}_2$, $\bar{w}_1 = \bar{w}_2$ y $\bar{b}_1 = \bar{b}_2$ en cada paso, por lo que el descenso de gradiente actualiza ambas unidades de forma idéntica siempre. Las unidades ocultas deben inicializarse con asimetría aleatoria.

<!--en:ccb5a959-->
::: {.slide title="Resumen: grafos de cálculo y retropropagación"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:6d283e1c-->
| Concepto / Método | Fórmula matemática | Papel computacional y arquitectónico |

<!--en:f1f67057-->
| **Derivada de arista ($\partial$)** | $\frac{\partial c}{\partial n}$ (demás padres directos de $c$ fijos) | Sensibilidad local de una sola operación elemental |

<!--en:d4f5c287-->
| **Derivada total ($\mathrm{d}$ / $\bar{n}$)** | $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ (responden todos los nodos posteriores) | Sensibilidad real de la salida final $f$ al nodo intermedio $n$ |

<!--en:62309da6-->
| **Regla de la cadena como suma sobre caminos** | $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ | Explica las vías rápidas de gradiente de las conexiones de salto ($2^m$ caminos en las ResNet) |

<!--en:dbf5df8e-->
| **Barrido en modo directo** | $\dot{n} = \frac{\mathrm{d}n}{\mathrm{d}x_j} = \sum_{p \in \mathrm{parents}(n)} \frac{\partial n}{\partial p}\dot{p}$ | Propaga hacia adelante una semilla de entrada; requiere $N$ barridos para $N$ parámetros |

<!--en:2b231e80-->
| **Modo inverso (retropropagación)** | $\bar{f} = 1$, $\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\frac{\partial c}{\partial n}$ | Propaga hacia atrás una semilla de salida; calcula los $N$ gradientes en $1$ barrido |

<!--en:326e6598-->
| **Comprobación por diferencia central** | $\frac{f(w+h)-f(w-h)}{2h} = f'(w) + O(h^2) + O(\frac{\varepsilon_{\text{mach}}}{h})$ | Debe ejecutarse en `float64` ($h \approx 10^{-5}$) para evitar el límite inferior de redondeo de `float32` |
