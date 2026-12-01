<!--en:f4c72ea5-->
# Cálculo matricial

<!--en:73790c9f-->
En las dos últimas secciones tratamos la pérdida como una función de variables escalares. En la :numref:`sec_mdl-multivariable_calculus` reunimos su gradiente en una columna de derivadas parciales, y en la :numref:`sec_mdl-chain-rule-graphs` calculamos esa columna mediante una pasada hacia atrás sobre un grafo con un número por nodo. Sin embargo, una red neuronal no se escribe en escalares: cada capa transforma un vector en otro vector y sus pesos forman una matriz. ¿Cuál es la derivada de una pérdida respecto a un vector o una matriz, y cómo la calculamos para toda una capa a la vez?

<!--en:a9950bb3-->
Una red lo bastante pequeña como para resolverla a mano muestra qué hace falta. Consideremos una red con dos entradas, dos unidades ocultas ReLU y una salida,

<!--en:3d87584d-->
donde $\boldsymbol\varphi$ aplica $\max(0,\cdot)$ a cada elemento. En $\mathbf x=(1,1)$, las preactivaciones son $\mathbf W_1\mathbf x+\mathbf b=(3,-2)$, de modo que la segunda unidad oculta está desactivada, el vector oculto es $(3,0)$ y la salida es $g=6$. Un paso de entrenamiento plantea tres preguntas sobre esta salida. En primer lugar, si la entrada varía en un $\boldsymbol\delta$ pequeño, la salida cambia en $2\delta_1+4\delta_2$, una fila de dos números que corresponde a la transpuesta del gradiente columna. En segundo lugar, si la matriz de pesos varía en $\Delta\mathbf W_1$, la salida cambia en $2\,\Delta W_{11}+2\,\Delta W_{12}$ y no se ve afectada por la segunda fila, por lo que la derivada respecto a una matriz es a su vez una matriz, $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$. En tercer lugar, la capa oculta $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ transforma un vector en otro vector. Ni una pendiente escalar ni un vector gradiente describen su derivada, pero la salida depende de $\mathbf W_1$ únicamente a través de esa capa.

<!--en:9896c009-->
Equivocarse al calcular a mano este tipo de derivadas es sorprendentemente fácil. Si se omite una transpuesta en una matriz de pesos cuadrada, las dimensiones siguen coincidiendo, no se produce ningún error y el entrenamiento se desvía sin aviso. Las tablas de referencia de derivadas matriciales acumulan cientos de fórmulas, pero consultar tablas apenas protege contra esa clase de descuidos.

<!--en:1fb10f31-->
Esta sección responde a las tres preguntas con un único objeto y un único principio. La derivada de una función vectorial es una matriz, la *matriz jacobiana*, definida como su mejor aproximación lineal. Al componer funciones se multiplican sus matrices jacobianas, de modo que la derivada de una red se convierte en un producto de matrices, una por capa. Todos los gradientes que necesita una capa (formas lineales y cuadráticas, mínimos cuadrados, productos matriciales y la función softmax) se obtienen entonces con un solo método: escribir el cambio de primer orden de la función y leer el gradiente como su coeficiente. Ese mismo método produce la pasada hacia atrás de cada capa empleada en la :numref:`sec_backprop`, así como $\mathbf p-\mathbf y$, el gradiente del clasificador de la :numref:`subsec_softmax_and_derivatives`.

<!--en:da468fe6-->
Conviene recordar tres resultados: el producto de matrices jacobianas de la :eqref:`eq_mdl-jacobian-product`, la regla de que un gradiente siempre tiene la misma forma que su variable y la regla hacia atrás de la :eqref:`eq_mdl-matmul-vjp` para un producto matricial. En una primera lectura se puede omitir la demostración de la regla de la cadena, pero no el método diferencial (:numref:`subsec_mdl-differential-method`), ya que todo lo que sigue depende de él.

<!--en:857f9054-->
A lo largo de esta sección utilizamos las siguientes importaciones.

<!--en:85828374-->
## La matriz jacobiana

<!--en:034d0cbc-->
### La mejor aproximación lineal

<!--en:e8b70472-->
Cerca de $\mathbf x=(1,1)$, la capa oculta de la red inicial es afín, por lo que su aproximación lineal es exacta en ese punto y no deja ningún error que estudiar. Comencemos, por tanto, con una función curva que reutilizaremos como ejemplo a lo largo de esta sección y la siguiente, y volveremos a la red una vez establecida la definición:

<!--en:57c9a288-->
En $\mathbf x_0$, la función toma el valor $\mathbf f(\mathbf x_0)=(0.9794,\ 0.6250)$. Cada una de las dos salidas tiene dos derivadas parciales: $\partial f_1/\partial x=1$, $\partial f_1/\partial y=\cos y=0.8776$, $\partial f_2/\partial x=x=0.5$ y $\partial f_2/\partial y=1$. Disponemos estos cuatro números en una matriz con una fila por salida y una columna por entrada,

<!--en:fec0a449-->
La columna $j$ registra cómo responden ambas salidas cuando cambia la entrada $j$. Esta matriz es la derivada de $\mathbf f$ en $\mathbf x_0$, en el sentido de que $\mathbf f(\mathbf x_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ para $\boldsymbol\delta$ pequeños, y ninguna otra matriz aproxima a $\mathbf f$ tan de cerca.

<!--en:5b6eb18a-->
En una variable, la derivada es la pendiente de la recta que mejor se ajusta localmente, $f(x+\delta)\approx f(x)+f'(x)\,\delta$. La generalización al caso vectorial se basa en la misma aproximación local. Decimos que $\mathbf f:\mathbb R^n\to\mathbb R^m$ es *diferenciable* en $\mathbf x$ si existe una matriz $\mathbf J\in\mathbb R^{m\times n}$ tal que

<!--en:d2d1660b-->
es decir, el error del modelo lineal $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$ dividido entre $\|\boldsymbol\delta\|$ tiende a cero cuando $\boldsymbol\delta\to\mathbf 0$. Cuando dicha matriz existe, es única. La llamamos *matriz jacobiana* $\mathbf J_{\mathbf f}(\mathbf x)$, y sus elementos son las derivadas parciales:

<!--en:03a5d172-->
Para ver por qué, sustituyamos la perturbación $\boldsymbol\delta=t\,\mathbf e_j$ (un pequeño paso a lo largo del eje coordenado $j$) en la :eqref:`eq_mdl-jacobian-linearization` y observemos la componente $i$. Al dividir entre $t$ y hacer $t\to0$, queda $\partial f_i/\partial x_j$ en la posición $(i,j)$, independientemente de la matriz $\mathbf J$ de partida. Las derivadas parciales proporcionan, por tanto, los elementos de $\mathbf J$, mientras que la aproximación lineal es lo que la define.

<!--en:5c101401-->
La mera existencia de las derivadas parciales no garantiza la diferenciabilidad. Consideremos la función $f(x,y)=2xy/(x^2+y^2)$ con $f(0,0)=0$ de la :numref:`subsec_mdl-gradient`: ambas derivadas parciales valen $0$ en el origen, pero $f$ vale $1$ en toda la diagonal $x=y$. La única candidata a matriz jacobiana es el vector fila nulo, cuyo error de aproximación a lo largo de la diagonal sigue siendo $1$ por pequeño que sea $\boldsymbol\delta$, de modo que $f$ no tiene matriz jacobiana en el origen. La continuidad de las derivadas parciales basta para descartar ese comportamiento: si todas las derivadas parciales $\partial f_i/\partial x_j$ existen en un entorno de $\mathbf x$ y son continuas en $\mathbf x$, entonces $\mathbf f$ es diferenciable en $\mathbf x$ :cite:`Rudin.1976`.

<!--en:d6346454-->
La :numref:`fig_mdl-cal-jacobian-ellipse` ilustra la definición geométricamente: cerca de $\mathbf x_0$, la función actúa como su matriz jacobiana. Una circunferencia de radio $r$ centrada en $\mathbf x_0$ se transforma casi exactamente en la elipse $\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$ ($\|\boldsymbol\delta\|=r$), cuyos semiejes miden $r$ veces los valores singulares de $\mathbf J$ (como se muestra en la :numref:`sec_mdl-svd-low-rank`, toda matriz transforma la circunferencia unitaria en una elipse con esos semiejes). Aquí los valores singulares son $1.706$ y $0.329$, de modo que la circunferencia de radio $0.35$ se convierte en una elipse de semiejes $0.60$ y $0.12$. La mayor separación entre la imagen real y la elipse es $0.061$ para $r=0.35$ y $0.015$ para $r=0.175$: reducir el radio a la mitad divide esa separación entre cuatro.

<!--en:6e36b754-->
![Una función diferenciable equivale localmente a su matriz jacobiana. Dos circunferencias de radio $0.35$ y $0.175$ centradas en $\mathbf x_0=(0.5,0.5)$ (izquierda) y sus imágenes bajo $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ (derecha, en azul) frente a las elipses $\mathbf f(\mathbf x_0)+\mathbf J(\mathbf x_0)\boldsymbol\delta$ (en naranja discontinuo). Los semiejes de cada elipse equivalen al radio multiplicado por los valores singulares $1.71$ y $0.33$ de $\mathbf J$. Reducir el radio a la mitad disminuye la mayor separación entre la imagen y la elipse de $0.061$ a $0.015$, que corresponde al resto $o(\|\boldsymbol\delta\|)$.](../img/mdl-cal-jacobian-ellipse.svg)

<!--en:52fa1559-->
La definición garantiza que el error del modelo lineal dividido entre $\|\boldsymbol\delta\|$ tiende a cero, pero no indica con qué rapidez. Reduzcamos una perturbación por factores de diez sucesivos y examinemos ese cociente.

<!--en:c916787b-->
El cociente desciende de $0.09$ a $0.009$, $0.0009$ y $0.00009$. Tiende a cero, lo que confirma el resto $o(\|\boldsymbol\delta\|)$ de la definición. Además, se divide entre diez cada vez que $\|\boldsymbol\delta\|$ se divide entre diez, lo que significa que el error en sí se divide entre cien y es $O(\|\boldsymbol\delta\|^2)$. La definición solo garantiza la primera propiedad; el decaimiento cuadrático más rápido se cumple porque $\mathbf f$ tiene segundas derivadas continuas.

<!--en:aaee95f0-->
### Gradientes, hessianas y forma de una derivada

<!--en:99eab6cd-->
Tanto el gradiente como la hessiana de la :numref:`sec_mdl-multivariable_calculus` son casos particulares de la matriz jacobiana. Verlos así resuelve una duda sobre la forma que surge en toda derivación a mano: si una derivada es una fila o una columna, y cómo debe disponerse la derivada respecto a una matriz.

<!--en:3c0fda6b-->
Para una función escalar $f:\mathbb R^n\to\mathbb R$ ($m=1$), la matriz jacobiana es una sola fila, $\partial f/\partial\mathbf x=[\partial f/\partial x_1,\ldots,\partial f/\partial x_n]$, y la :eqref:`eq_mdl-jacobian-linearization` se convierte en el desarrollo de primer orden $f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\,\boldsymbol\delta$. En la :numref:`sec_mdl-multivariable_calculus` escribimos el gradiente como un vector columna. Ambos son la transpuesta uno del otro,

<!--en:a2b3c086-->
y en este libro usamos ambos, cada uno con su propósito. Las matrices jacobianas de funciones vectoriales son de $m\times n$, con una fila por salida, para que la regla de la cadena que veremos a continuación se componga sin transpuestas. Los gradientes de funciones escalares son vectores columna, $\nabla_{\mathbf x}f$, que coinciden con la forma de $\mathbf x$ para que el optimizador pueda restarlos directamente. En la red inicial, $\partial g/\partial\mathbf x=(2,\ 4)$ es una matriz jacobiana de $1\times2$, mientras que $\nabla_{\mathbf x}g=(2,4)^\top$ es el gradiente columna.

<!--en:09191df4-->
Una función escalar de una matriz $\mathbf W\in\mathbb R^{p\times q}$ requiere una convención adicional. Definimos su gradiente $\nabla_{\mathbf W}f$ como la matriz de $p\times q$ con elementos $\partial f/\partial W_{ij}$, que coincide con la forma de $\mathbf W$. El desarrollo de primer orden toma entonces la forma

<!--en:6ed0c8ac-->
donde el producto interno $\langle\cdot,\cdot\rangle$ multiplica elemento a elemento dos matrices de la misma forma y suma los productos, igual que el producto escalar habitual de ambas matrices aplanadas como vectores. En otras palabras, el cambio de primer orden de $f$ es la suma, sobre todos los elementos, de «sensibilidad por perturbación». En el ejemplo inicial, $\nabla_{\mathbf W_1}g$ es la matriz de $2\times2$ dada por $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$, y $\langle\nabla_{\mathbf W_1}g,\Delta\mathbf W_1\rangle=2\,\Delta W_{11}+2\,\Delta W_{12}$ recupera el cambio que obtuvimos antes. Esto proporciona una única comprobación básica para todas las fórmulas de la sección: un gradiente siempre tiene la forma de su variable. Si un gradiente deducido no la tiene, falta una transpuesta.

<!--en:485f2187-->
Derivar una vez más introduce la hessiana. El campo gradiente $\nabla f:\mathbb R^n\to\mathbb R^n$ es en sí mismo una función vectorial, y su matriz jacobiana es la matriz de segundas derivadas parciales, la hessiana $\mathbf H_f$, cuyos elementos son $[\mathbf H_f]_{ij}=\partial^2 f/\partial x_i\partial x_j$. En rigor, $[\mathbf J_{\nabla f}]_{ij}=\partial^2 f/\partial x_j\partial x_i$ toma las dos derivadas en orden inverso, pero ambas coinciden, y $\mathbf H_f$ es simétrica, siempre que las derivadas parciales mixtas sean continuas (el teorema de Clairaut-Schwarz de la :numref:`sec_mdl-multivariable_calculus`).

<!--en:c2908534-->
## La regla de la cadena para matrices jacobianas

<!--en:97899d81-->
Una red neuronal es una composición de capas. En un grafo de escalares, la regla de la cadena sumaba el producto de las derivadas a lo largo de cada camino desde una entrada hasta una salida (:numref:`subsec_mdl-chain-rule-paths`). Cuando las capas son aplicaciones vectoriales, esa suma sobre caminos se convierte en un producto de matrices.

<!--en:98da1538-->
### La composición como producto de matrices

<!--en:58801f19-->
**Proposición (regla de la cadena).** *Si $\mathbf f:\mathbb R^n\to\mathbb R^p$ es diferenciable en $\mathbf x$ y $\mathbf g:\mathbb R^p\to\mathbb R^m$ es diferenciable en $\mathbf f(\mathbf x)$, entonces $\mathbf g\circ\mathbf f$ es diferenciable en $\mathbf x$ y*

<!--en:70d285b2-->
**Demostración.** Escribamos $\mathbf y=\mathbf f(\mathbf x)$, $\mathbf A=\mathbf
J_{\mathbf f}(\mathbf x)$ y $\mathbf B=\mathbf J_{\mathbf g}(\mathbf y)$. La idea consiste en sustituir el modelo lineal de $\mathbf f$ en el modelo lineal de $\mathbf g$. Por la :eqref:`eq_mdl-jacobian-linearization`, $\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta
+o(\|\boldsymbol\delta\|)$. Si llamamos $\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$ a ese desplazamiento y lo evaluamos en $\mathbf g$, obtenemos

<!--en:f9e388d4-->
La segunda igualdad se apoya en dos hechos. En primer lugar, al multiplicar un resto $o(\|\boldsymbol\delta\|)$ por la matriz fija $\mathbf B$, sigue siendo $o(\|\boldsymbol\delta\|)$. En segundo lugar, como $\|\boldsymbol\eta\|\le\|\mathbf A\|\,\|\boldsymbol\delta\|+o(\|\boldsymbol\delta\|)$ está acotado por un múltiplo constante de $\|\boldsymbol\delta\|$, el resto $o(\|\boldsymbol\eta\|)$ procedente de $\mathbf g$ también es $o(\|\boldsymbol\delta\|)$; este es el único paso que no es puramente algebraico. Por tanto, el coeficiente de $\boldsymbol\delta$ es una matriz que satisface la :eqref:`eq_mdl-jacobian-linearization` y, por unicidad, es la matriz jacobiana de la composición: $\mathbf J_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$. $\blacksquare$

<!--en:45fafdb2-->
Al examinar un solo elemento del producto se recupera la suma escalar sobre caminos: $[\mathbf B\mathbf A]_{ik}=\sum_j (\partial g_i/\partial y_j)(\partial f_j/\partial x_k)$ suma, sobre todas las variables intermedias $y_j$, el producto de las derivadas a lo largo de cada camino desde $x_k$ hasta $g_i$.

<!--en:8b504874-->
### La matriz jacobiana de una red

<!--en:68938a3f-->
Si volvemos a la red del inicio, podemos verla como una composición de tres aplicaciones: la transformación afín $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$, la activación ReLU $\mathbf h=\boldsymbol\varphi(\mathbf a)$ y la salida lineal $g=\mathbf w_2^\top\mathbf h$. La primera aplicación ya es afín, por lo que su matriz jacobiana es $\mathbf W_1$; el sesgo desplaza el valor sin cambiar la pendiente. La función ReLU actúa sobre cada elemento de forma independiente, con pendiente $1$ donde $a_i>0$ y $0$ donde $a_i<0$, de modo que su matriz jacobiana es la matriz diagonal $\operatorname{diag}(\mathbf m)$ formada a partir de la *máscara* $\mathbf m$ de estas pendientes. Por último, la aplicación de salida tiene matriz jacobiana $\mathbf w_2^\top$. En $\mathbf x=(1,1)$, donde $\mathbf a=(3,-2)$ y $\mathbf m=(1,0)$, la regla de la cadena multiplica los tres factores:

<!--en:1ead6a0f-->
La máscara anula el segundo elemento de $\mathbf w_2^\top$, por lo que la segunda fila de $\mathbf W_1$ nunca llega a la salida: los pesos de una unidad inactiva no aportan nada a la derivada (:numref:`fig_mdl-cal-relu-net-jacobian`). La fila resultante $(2,4)$ coincide con el cambio $2\delta_1+4\delta_2$ del ejemplo inicial. Para una entrada distinta, la máscara cambia y con ella la matriz jacobiana. Por ejemplo, en $\mathbf x=(2,-3)$ las preactivaciones son $(-4,5)$, la máscara pasa a ser $(0,1)$ y $\mathbf J_g=(0,\ -1)\,\mathbf W_1=(-3,\ 1)$. Como ReLU es lineal por tramos, una diferencia finita a lo largo de cada eje reproduce estos elementos exactamente para cualquier paso lo bastante pequeño como para mantener fija la máscara (ejercicio :exref:`ex_mdl-matrix-calculus-relu-jacobian`).

<!--en:e51639d5-->
![La matriz jacobiana de la red ReLU 2-2-1 en $\mathbf x=(1,1)$ es el producto de tres matrices. La preactivación de la segunda unidad es $-2$, por lo que su elemento de la máscara es $0$ y la segunda fila de $\mathbf W_1$ nunca llega a la salida: $\mathbf J_g=\mathbf w_2^\top\operatorname{diag}(1,0)\,\mathbf W_1=(2,\ 4)$.](../img/mdl-cal-relu-net-jacobian.svg)

<!--en:20bd6e44-->
Todo perceptrón multicapa se construye a partir de los mismos dos tipos de factores. Una capa densa $\mathbf x\mapsto\mathbf W\mathbf x$ tiene matriz jacobiana $\mathbf W$. Una activación elemento a elemento $\boldsymbol\varphi(\mathbf x)=(\varphi(x_1),\ldots,\varphi(x_n))$ no acopla coordenadas distintas, por lo que su matriz jacobiana es diagonal: $\mathbf J_{\boldsymbol\varphi}(\mathbf x)=\operatorname{diag}\bigl(\varphi'(x_1),\ldots,\varphi'(x_n)\bigr)$. Esto supone que $\varphi$ es diferenciable en todo $x_i$; ReLU no tiene derivada en $0$, punto en el que los frameworks asignan un valor fijo por convención (:numref:`sec_mdl-tangent-fails`). Una red de profundidad $K$ es una composición $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$, y al iterar la :eqref:`eq_mdl-jacobian-chain` su derivada se convierte en un único producto,

<!--en:407c25d6-->
donde cada factor se evalúa en la entrada de su propia capa. Cuando se alternan capas densas y activaciones, esto se convierte en $\mathbf J=\operatorname{diag}(\boldsymbol\varphi_K')\,\mathbf W_K\cdots
\operatorname{diag}(\boldsymbol\varphi_1')\,\mathbf W_1$: matrices de pesos intercaladas con matrices diagonales. Como multiplicar un vector por una matriz diagonal solo escala cada elemento, cada factor de activación cuesta $O(n)$ operaciones en lugar de $O(n^2)$.

<!--en:d9a0f71e-->
Definamos ahora en código la red 2-2-1, que reutilizaremos más adelante en esta sección, y comparemos el producto $\mathbf w_2^\top\operatorname{diag}(\mathbf m)\mathbf W_1$ con el gradiente que devuelve la diferenciación automática.

<!--en:d7a68f3f-->
Ambas líneas imprimen $(2,4)$, como cabía esperar.

<!--en:2baa70c8-->
El producto de la :eqref:`eq_mdl-jacobian-product` también muestra cuánto puede crecer o reducirse una derivada a través de una red profunda. Cuando todos los factores son la misma matriz $\mathbf W$ (como en una red recurrente que aplica una única matriz de pesos en cada paso, sin tener en cuenta las activaciones), el producto se simplifica a $\mathbf W^K$. Para una matriz diagonalizable $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ se tiene $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$, de modo que para $K$ grande su norma crece o decrece como $|\lambda_{\max}|^K$, donde $\lambda_{\max}$ es el valor propio de mayor magnitud: $0.9^{50}\approx0.005$, mientras que $1.1^{50}\approx117$. Este comportamiento exponencial constituye el problema del desvanecimiento y explosión del gradiente en redes profundas y recurrentes (:numref:`sec_numerical_stability`, :numref:`sec_bptt`). Conviene recordar que $|\lambda_{\max}|^K$ solo describe la tasa a largo plazo. Cuando los vectores propios en $\mathbf V$ están lejos de ser ortogonales, el producto puede crecer durante muchos pasos antes de acabar decayendo (:numref:`subsec_mdl-transient-growth`), y un producto de factores distintos viene regido por los valores singulares en lugar de los valores propios (:numref:`subsec_mdl-jacobian-products`).

<!--en:9b2e77ec-->
Observemos, sin embargo, una limitación importante de la :eqref:`eq_mdl-jacobian-product` para el entrenamiento: proporciona la derivada respecto a la *entrada*. Las matrices de pesos $\mathbf W_k$ aparecen en ella como factores fijos y no como variables, por lo que todavía no indica cómo cambia la salida cuando varía un peso. Calcular los gradientes respecto a los pesos requiere una regla adicional por capa, que se deduce y aplica a esta misma red en la :numref:`subsec_mdl-layer-vjp`.

<!--en:79443745-->
### El orden de multiplicación

<!--en:a3fdaf4e-->
Como la multiplicación de matrices es asociativa, podemos agrupar con paréntesis el producto de la :eqref:`eq_mdl-jacobian-product` en cualquier orden y obtener exactamente la misma matriz. Sin embargo, distintas agrupaciones difieren enormemente en costo, en un factor que crece con la anchura de la red. En el entrenamiento buscamos el gradiente de una pérdida escalar $\ell$, por lo que la cadena comienza por la izquierda con un vector fila: la matriz jacobiana $\mathbf u^\top=\partial\ell/\partial\mathbf h_K$ de $1\times h$ de la pérdida respecto a la salida $\mathbf h_K$ de la última capa. Multiplicar desde la izquierda mantiene cada resultado intermedio como un vector fila, de modo que cada paso es un producto matriz-vector. En cambio, multiplicar desde la derecha forma costosos productos matriz-matriz a lo largo de toda la cadena hasta que el vector fila llega al final. El orden económico es el que mantiene cada paso como un producto matriz-vector.

<!--en:4106138b-->
Un rápido recuento de operaciones concreta esta diferencia. Consideremos $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ con formas $1\times h$, $h\times h$, $h\times h$ y $h\times n$, donde $h=n=1000$, y recordemos que multiplicar una matriz de $p\times q$ por una matriz de $q\times r$ cuesta $pqr$ multiplicaciones. Desde la izquierda calculamos tres productos matriz-vector, con un total de $h^2+h^2+hn=3\times10^6$ multiplicaciones. Desde la derecha, formar $\mathbf J_2\mathbf J_1$ y luego $\mathbf J_3(\mathbf J_2\mathbf J_1)$ cuesta $h^2n=10^9$ multiplicaciones en cada paso, y el producto final con $\mathbf u^\top$ añade $hn=10^6$, lo que suma $2.001\times10^9$. Tres millones frente a dos mil millones supone un factor de alrededor de $670$, es decir, $2h/3$ (:numref:`fig_mdl-cal-jacobian-chain-order`).

<!--en:c504c6ba-->
![Dos órdenes para $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ con $h=n=1000$. Desde la izquierda cada resultado intermedio es una fila de $1\times h$ y cada paso es un producto matriz-vector: $3\times10^6$ multiplicaciones. Desde la derecha los dos primeros pasos son productos matriz-matriz de $10^9$ multiplicaciones cada uno. Las formas, no la profundidad, determinan el costo.](../img/mdl-cal-jacobian-chain-order.svg)

<!--en:c4f1a8a7-->
Estos dos órdenes corresponden a dos sentidos de recorrido a través de la red. Multiplicar desde la izquierda propaga la sensibilidad de la salida hacia atrás a través de las capas, con un costo de un producto matriz-vector por capa. Multiplicar desde la derecha es el orden económico cuando hay un vector columna $\mathbf v$ en el extremo derecho de la cadena: propaga hacia adelante una única dirección de entrada y produce $\mathbf J\mathbf v$. Los algoritmos que automatizan estos dos órdenes se denominan diferenciación automática en modo inverso y en modo directo (:numref:`sec_mdl-matrix-calculus-autodiff`).

<!--en:38e2c0b9-->
El recuento anterior suponía capas de igual anchura. Cuando los factores tienen formas distintas, ninguno de los dos órdenes de extremo a extremo tiene por qué ser óptimo. En una cadena, la parentización más económica se puede hallar mediante programación dinámica (ejercicio :exref:`ex_mdl-matrix-calculus-chain-order`); en un grafo de cálculo general, el problema es NP-completo :cite:`Naumann.2008`.

<!--en:0029658b-->
## Derivadas respecto a vectores y matrices

<!--en:3de79ba0-->
Entrenar una capa requiere el gradiente de una pérdida escalar respecto tanto a vectores como a matrices: su entrada, sus pesos y su sesgo. En esta sección deducimos todos los gradientes necesarios con un único método que devuelve automáticamente cada resultado con la forma de su variable.

<!--en:43032a0d-->
### El método diferencial

<!--en:0fef6d9f-->
Escribamos $d\mathbf x$ para una pequeña perturbación de la variable y $df$ para la parte del cambio resultante en $f$ que es lineal en $d\mathbf x$, es decir, el término $\mathbf J\boldsymbol\delta$ de la :eqref:`eq_mdl-jacobian-linearization` con $\boldsymbol\delta$ renombrado como $d\mathbf x$. Por la :eqref:`eq_mdl-jacobian-linearization` y la :eqref:`eq_mdl-matrix-gradient`, esta parte lineal es un producto interno con el gradiente,

<!--en:039cd052-->
tanto para variables vectoriales ($\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$) como para variables matriciales. Podemos interpretar la :eqref:`eq_mdl-differential-rule` de dos maneras. Dado el gradiente, indica cómo responde $f$ ante una pequeña perturbación. Dada $f$, ofrece una receta directa para el gradiente: calcular $df$ con las reglas habituales de derivación, reordenarlo en la forma $\langle\mathbf M,\,d\mathbf x\rangle$ y leer $\nabla f=\mathbf M$. Esta lectura es inequívoca porque una función lineal de $d\mathbf x$ puede escribirse como $\langle\mathbf M,d\mathbf x\rangle$ para una sola $\mathbf M$: al tomar $d\mathbf x$ como la matriz con un único $1$ en la posición $(i,j)$ y ceros en el resto, queda aislado $M_{ij}$.

<!--en:d7cf8408-->
Cuatro reglas conocidas bastan para calcular $df$. En primer lugar, el diferencial es lineal. En segundo lugar, cumple la regla del producto $d(\mathbf A\mathbf B)=d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$, ya que al desarrollar $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ el resultado difiere de $\mathbf A\mathbf B+d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ solo en el término de segundo orden $d\mathbf A\,d\mathbf B$. En tercer lugar, conmuta con la transposición, $d(\mathbf A^\top)=(d\mathbf A)^\top$. En cuarto lugar, una función escalar aplicada elemento a elemento cumple la regla de la cadena escalar en cada elemento, $d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$, donde $\odot$ denota la multiplicación elemento a elemento.

<!--en:4c3fabeb-->
Para reordenar $df$ en la forma $\langle\mathbf M,d\mathbf x\rangle$, solo hace falta una herramienta más. La *regla de traslado* pasa un factor situado junto a $d\mathbf x$ al otro lado del producto interno:

<!--en:61e38222-->
lo que se deduce directamente de la propiedad cíclica de la traza, $\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X)$: $\operatorname{tr}(\mathbf A^\top\mathbf B\mathbf C)=\operatorname{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr) =\operatorname{tr}(\mathbf C\mathbf A^\top\mathbf B)=\operatorname{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$. En palabras, un factor a la izquierda de la variable pasa al otro lado como su transpuesta a la izquierda, mientras que un factor a la derecha pasa como su transpuesta a la derecha. Un factor elemento a elemento pasa sin cambios, $\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$, puesto que ambos lados son iguales a $\sum_{ij}A_{ij}B_{ij}C_{ij}$.

<!--en:e93aad74-->
Los dos casos más sencillos ocupan una línea cada uno. Para una forma lineal, $d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$, de modo que $\nabla_{\mathbf x}\,\mathbf a^\top\mathbf x=\mathbf a$. Para una forma cuadrática, la regla del producto actúa sobre ambas apariciones de $\mathbf x$:

<!--en:5ebf0cf9-->
En la segunda igualdad transpusimos una matriz de $1\times1$: $d\mathbf x^\top\mathbf A\mathbf x$ es un escalar, por lo que es igual a su propia transpuesta $\mathbf x^\top\mathbf A^\top d\mathbf x$. Al leer el coeficiente obtenemos $\nabla_{\mathbf x}\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$, que se simplifica a $2\mathbf A\mathbf x$ siempre que $\mathbf A$ sea simétrica.

<!--en:259581d6-->
Escribir los índices ofrece una segunda vía. Elemento a elemento, la misma derivada es $\partial\bigl(\sum_{ij}x_iA_{ij}x_j\bigr)/\partial x_k=\sum_jA_{kj}x_j+\sum_ix_iA_{ik}$, lo que recupera el $k$-ésimo elemento de $(\mathbf A+\mathbf A^\top)\mathbf x$. Las deducciones con índices son más largas, pero no dejan dudas sobre las transpuestas; en la :numref:`sec_backprop` se utilizan para deducir la regla del producto matricial.

<!--en:a9834374-->
Una comprobación básica y rápida para cualquier identidad matricial consiste en fijar todas las matrices en tamaño $1\times1$, caso en el que la fórmula debe reducirse a la regla escalar habitual. El gradiente de la forma cuadrática supera esta prueba, ya que $\frac{d}{dx}(ax^2)=2ax=(a+a)x$. Esta *comprobación de $1\times1$* detecta de forma fiable un coeficiente erróneo o un término omitido, pero no percibe las transpuestas ni el orden de los factores porque las matrices de $1\times1$ conmutan y son iguales a sus propias transpuestas. La regla de la forma detecta la mayoría de los errores de transposición, aunque lamentablemente no cuando el factor es cuadrado, que es justo el escollo que advertimos al principio de la sección. Para factores cuadrados, solo una comprobación numérica detecta el error. Tomemos $\mathbf A=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ y $\mathbf x=(1,2)$. Entonces $\mathbf x^\top\mathbf A\mathbf x=x_1x_2$, cuyo verdadero gradiente $(x_2,x_1)=(2,1)$ es igual a $(\mathbf A+\mathbf A^\top)\mathbf x$. La conjetura ingenua $2\mathbf A\mathbf x=(4,0)$, sugerida por la regla escalar $2ax$, supera la comprobación de $1\times1$, tiene la forma correcta y aun así es errónea.

<!--en:67c6a4bd-->
El método diferencial maneja variables matriciales sin esfuerzo adicional. Para la pérdida de mínimos cuadrados $\ell=\|\mathbf W\mathbf x-\mathbf y\|^2$ con residuo $\mathbf r=\mathbf W\mathbf x-\mathbf y$, variar $\mathbf W$ produce $d\mathbf r=d\mathbf W\,\mathbf x$, y la regla de traslado pasa $\mathbf x$ al otro lado: $d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\,\mathbf x\rangle =\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$. Por tanto,

<!--en:714d5ea5-->
un producto exterior de rango uno entre el residuo y la entrada, automáticamente con la forma de $\mathbf W$. Cuando en cambio varía $\mathbf x$, se tiene $d\mathbf r=\mathbf W\,d\mathbf x$ y $\nabla_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$. En ambos casos, el gradiente es el doble del residuo multiplicado por la transpuesta del factor que multiplica a la variable.

<!--en:8706aec4-->
### Reglas hacia atrás de una capa

<!--en:fa1d68a4-->
Dentro de una red, una capa $\mathbf Y=\mathbf F(\mathbf X)$ es un paso en un cálculo largo que termina en una pérdida escalar $\ell$. Formar su matriz jacobiana completa queda fuera de toda cuestión: una matriz de pesos de $1000\times1000$ aplicada a un minilote de $1000$ ejemplos produce $10^6$ salidas a partir de $10^6$ pesos, de modo que la matriz jacobiana de las salidas respecto a los pesos tendría $10^{12}$ elementos. Por fortuna, la retropropagación necesita mucho menos. Todo lo que debe hacer una capa es transformar el gradiente de la pérdida respecto a su salida en los gradientes respecto a sus entradas y pesos. Siguiendo la :numref:`subsec_mdl-backpropagation`, escribimos $\bar{\mathbf Y}=\nabla_{\mathbf Y}\ell$ para el adjunto de $\mathbf Y$, que ahora es una matriz de la misma forma que $\mathbf Y$ y contiene la derivada total de la pérdida respecto a cada elemento de $\mathbf Y$.

<!--en:04dfef0b-->
**Proposición (regla hacia atrás de una capa).** *Sea $\mathbf Y=\mathbf F(\mathbf X)$ diferenciable en $\mathbf X$ y sea $\ell$ una función escalar diferenciable de $\mathbf Y$. Entonces el adjunto $\bar{\mathbf X}$ de la composición $\ell(\mathbf F(\mathbf X))$ es la única matriz que satisface*

<!--en:601c1b10-->
*donde $d\mathbf Y$ es el cambio de primer orden de $\mathbf F$ producido por $d\mathbf X$.*

<!--en:4c2f99ea-->
**Demostración.** Por la regla de la cadena (:eqref:`eq_mdl-jacobian-chain`), considerando las matrices como vectores aplanados, la parte lineal de la composición es la parte lineal de $\ell$ aplicada a la parte lineal de $\mathbf F$: $d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$. Como $d\mathbf Y$ es lineal en $d\mathbf X$, también lo es $d\ell$, lo que significa que puede escribirse como $\langle\mathbf M,d\mathbf X\rangle$ para una única matriz $\mathbf M$. Por la :eqref:`eq_mdl-differential-rule`, $\mathbf M=\bar{\mathbf X}$. $\blacksquare$

<!--en:cafb61c0-->
En la práctica, aplicar esta proposición equivale a aplicar la regla de traslado. Para una capa vectorial con $d\mathbf y=\mathbf J\,d\mathbf x$, se obtiene $\langle\bar{\mathbf y},\mathbf J\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$, de modo que $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$: la regla hacia atrás de una capa es la transpuesta de su linealización. La transpuesta de una transformación lineal también se denomina su adjunto, de donde procede el nombre. Escrito como $\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$, esto corresponde a un solo paso del orden de izquierda a derecha en la :eqref:`eq_mdl-jacobian-product`. El producto de un vector fila por una matriz jacobiana recibe el nombre de *producto vector-jacobiana* (en inglés, vector–Jacobian product, VJP). La proposición permite calcularlo para variables matriciales sin llegar a formar la matriz jacobiana.

<!--en:0eaf380a-->
La derivada más frecuente en aprendizaje profundo es la de un producto matricial. Según procesemos un minilote o un solo vector, los pesos se sitúan a la derecha o a la izquierda de los datos, así que deduzcamos ambas disposiciones a la vez. Un minilote $\mathbf X\in\mathbb R^{n\times d}$ con un ejemplo por fila (la convención seguida en todo el texto principal) multiplica la matriz de pesos $\mathbf W\in\mathbb R^{d\times q}$ para producir $\mathbf Y=\mathbf X\mathbf W$. La regla del producto da $d\mathbf Y=d\mathbf X\,\mathbf W+\mathbf X\,d\mathbf W$, y la regla de traslado separa el producto interno en un término por variable: $\langle\bar{\mathbf Y},d\mathbf X\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\,d\mathbf W\rangle =\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$. Al leer ambos coeficientes obtenemos

<!--en:7b52796b-->
Para un solo ejemplo escrito como vector columna, $\mathbf y=\mathbf W\mathbf x$, exactamente el mismo cálculo da

<!--en:77b78cc0-->
lo que reproduce el patrón de la :eqref:`eq_mdl-lstsq-grad`: el gradiente de los pesos es el producto exterior del adjunto de salida con la entrada. Las dos disposiciones son transpuestas entre sí. Si $\mathbf x_i^\top$ y $\bar{\mathbf y}_i^\top$ son las filas de $\mathbf X$ y $\bar{\mathbf Y}$, la fórmula del minilote $\mathbf X^\top\bar{\mathbf Y}=\sum_i\mathbf x_i\bar{\mathbf y}_i^\top$ suma uno de esos productos exteriores por cada ejemplo.

<!--en:7309c379-->
La pasada hacia atrás de una capa lineal consta, por tanto, de dos productos matriciales, cada uno del mismo tamaño que el producto hacia adelante: la pasada hacia adelante cuesta $ndq$ multiplicaciones y la pasada hacia atrás cuesta $2ndq$. Comprobar las formas confirma ambas transpuestas: $\bar{\mathbf Y}\mathbf W^\top$ tiene forma $n\times d$ como $\mathbf X$, y $\mathbf X^\top\bar{\mathbf Y}$ tiene forma $d\times q$ como $\mathbf W$. Las reglas hacia atrás para operaciones matriciales más elaboradas (inversas, determinantes y descomposiciones) se deducen exactamente con el mismo método :cite:`Giles.2008b`.

<!--en:b65c8f43-->
Otras dos capas completan un perceptrón multicapa. Una activación elemento a elemento $\mathbf Y=\boldsymbol\varphi(\mathbf X)$ tiene $d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$, de modo que al trasladar $\varphi'(\mathbf X)$ al otro lado del producto interno se obtiene $\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$, es decir, la matriz jacobiana diagonal vista antes aplicada directamente como una máscara. La suma de un sesgo $\mathbf y=\mathbf z+\mathbf b$ tiene $d\mathbf y=d\mathbf b$, por lo que $\bar{\mathbf b}=\bar{\mathbf y}$. Para un minilote, el sesgo se propaga por broadcasting a lo largo de las filas mediante $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$, lo que constituye otro producto matricial y da $\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$, es decir, la suma del adjunto sobre todos los ejemplos. Estas tres reglas locales son los bloques básicos con los que la :numref:`sec_backprop` construye la pasada hacia atrás completa de un perceptrón multicapa.

<!--en:416a7444-->
También nos permiten deducir la matriz de gradientes de los pesos del ejemplo inicial. Al recorrer hacia atrás la red de la :numref:`fig_mdl-cal-relu-net-jacobian` desde $\bar g=1$, capa por capa, en $\mathbf x=(1,1)$, obtenemos:

<!--en:039dbbd0-->
1. La salida $g=\mathbf w_2^\top\mathbf h$ da $\bar{\mathbf h}=\mathbf w_2=(2,-1)$ y $\bar{\mathbf w}_2=\mathbf h=(3,0)$.

<!--en:f0ee916a-->
2. La ReLU da $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$, y el sesgo da $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$.

<!--en:032d0326-->
3. La aplicación afín $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ da $\bar{\mathbf W}_1=\bar{\mathbf a}\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$ y $\bar{\mathbf x}=\mathbf W_1^\top\bar{\mathbf a}=(2,4)$.

<!--en:f6f4346c-->
Observemos que $\bar{\mathbf x}$ es la transpuesta de la fila jacobiana $(2,4)$ que hallamos antes, y $\bar{\mathbf W}_1$ es la matriz que obtuvimos al principio al perturbar ligeramente los pesos. Diferenciar `g` respecto a $\mathbf W_1$, $\mathbf b$ y $\mathbf w_2$ en código confirma los tres arrays.

<!--en:c07086a7-->
Conviene fijarse en dónde caen los ceros. La unidad oculta inactiva deja tres ceros: una fila nula en $\bar{\mathbf W}_1$, un cero en $\bar{\mathbf b}$ y un cero en $\bar{\mathbf w}_2$ (porque $w_{2,2}$ multiplica su salida $h_2=0$). Un paso de entrenamiento con esta entrada deja intactos los cuatro parámetros de esa unidad.

<!--en:ab481cff-->
Todavía queda pendiente la prueba numérica que detecta una transpuesta mal colocada en un factor cuadrado. Una prueba que no puede fallar no demuestra nada, así que diseñamos esta para dejar al descubierto el error: cada factor a continuación es una matriz cuadrada aleatoria (y, por tanto, no simétrica), e imprimimos cada regla correcta junto a una conjetura errónea plausible de la misma forma. Probamos tanto la forma cuadrática como el producto matricial. Para el producto, diferenciamos el escalar $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$ para una matriz aleatoria $\bar{\mathbf Y}$; por la proposición de la regla hacia atrás, sus gradientes respecto a $\mathbf X$ y $\mathbf W$ son precisamente $\bar{\mathbf X}$ y $\bar{\mathbf W}$.

<!--en:74ac018c-->
Las reglas deducidas imprimen `True` y las conjeturas erróneas imprimen `False`. Aquí el diseño de la prueba importa aún más que su resultado. Con factores rectangulares, por ejemplo $\mathbf X$ de forma $3\times4$ y $\mathbf W$ de forma $4\times2$, las dos conjeturas erróneas del producto ni siquiera se ejecutarían: una transpuesta mal colocada provocaría un error de forma antes de comparar ningún número, lo que demuestra que la regla de la forma cumple su cometido. Del mismo modo, con una matriz $\mathbf A$ simétrica, la conjetura errónea $2\mathbf A\mathbf x$ habría coincidido con el verdadero gradiente y habría pasado desapercibida en la prueba. El caso traicionero es un factor cuadrado y no simétrico, de modo que eso es lo que debe generar una comprobación numérica.

<!--en:d0ceddc4-->
La regla del producto matricial maneja con la misma facilidad pérdidas en las que ambos factores de un producto son incógnitas, como la pérdida de factorización de matrices $\|\mathbf X-\mathbf U\mathbf V\|_F^2$ del ejercicio :exref:`ex_mdl-matrix-calculus-matmul-rules`. En todos los casos, la regla hacia atrás multiplica el adjunto entrante por las transpuestas de todo aquello que multiplicó a la variable en la pasada hacia adelante. Conviene fijarse también en qué valores de la pasada hacia adelante necesita cada regla: $\mathbf X$ y $\mathbf W$ para el producto matricial, $\varphi'(\mathbf X)$ para la activación y ninguno para el sesgo. Una pasada hacia atrás debe conservar esos valores intermedios de la pasada hacia adelante, un costo de memoria que la :numref:`sec_mdl-matrix-calculus-autodiff` mide directamente.

<!--en:5acc5c1a-->
### Softmax y entropía cruzada

<!--en:d092ce06-->
La derivada que un clasificador evalúa con mayor frecuencia es la de la función softmax compuesta con la pérdida de entropía cruzada. La función softmax convierte un vector de puntuaciones $\mathbf z$, los *logits*, en un vector de probabilidades: definiendo $S=\sum_k e^{z_k}$, tenemos $p_i=e^{z_i}/S$. La misma regla del cociente que dio la hessiana de log-sum-exp en la :numref:`sec_mdl-multivariable_calculus` para dos logits produce la matriz jacobiana de softmax para cualquier número de clases. Escribiendo $\delta_{ij}=1$ si $i=j$ y $0$ en caso contrario,

<!--en:3d2707f7-->
En palabras, aumentar el logit $i$ incrementa $p_i$ a una tasa $p_i(1-p_i)$ y reduce todas las demás probabilidades $p_j$ a una tasa $p_ip_j$. Como comprobación rápida, $\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$ porque las probabilidades suman uno. Esto debe cumplirse, ya que sumar la misma constante a todos los logits deja $\mathbf p$ sin cambios; en consecuencia, la matriz jacobiana de softmax es siempre singular.

<!--en:9bcc8f9a-->
Observemos que $\mathbf J_{\operatorname{softmax}}$ es también simétrica, una propiedad que una matriz jacobiana arbitraria no tiene por qué cumplir. La razón es que en realidad es una hessiana: la función softmax es el gradiente de la función log-sum-exp $\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$, nuestro ejemplo a lo largo del capítulo, porque $\partial\operatorname{LSE}/\partial z_i=e^{z_i}/S=p_i$, y la matriz jacobiana de un gradiente es su hessiana. Lo que la :eqref:`eq_mdl-softmax-jacobian` añade a esa fórmula de dos logits es una interpretación estadística limpia de la matriz. Es la matriz de covarianza de un vector one-hot extraído con probabilidades $\mathbf p$, de modo que para todo $\mathbf z$ y todo vector $\mathbf v$ la forma cuadrática $\mathbf v^\top\mathbf J\mathbf v=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2$ es la varianza de los elementos de $\mathbf v$ bajo la distribución $\mathbf p$. Como una varianza nunca es negativa, esta hessiana es semidefinida positiva en todo punto, lo que demuestra que log-sum-exp es convexa. Un vector constante $\mathbf v$ tiene varianza nula, lo que recupera una vez más el vector del espacio nulo $\mathbf 1$.

<!--en:a37d3975-->
Compongamos ahora softmax con la pérdida de entropía cruzada $\ell=-\sum_i y_i\log p_i$ respecto a una distribución objetivo $\mathbf y$. La regla de la cadena multiplica la fila $\partial\ell/\partial\mathbf p=(-y_i/p_i)_i$ por la :eqref:`eq_mdl-softmax-jacobian`, y el álgebra se simplifica notablemente:

<!--en:d8179c49-->
El gradiente respecto a los logits es la probabilidad predicha menos el valor objetivo, la fórmula escrita como $\hat{\mathbf y}-\mathbf y$ en la :numref:`subsec_softmax_and_derivatives`. Como el último paso solo utilizó $\sum_iy_i=1$, el resultado vale para cualquier vector de probabilidades $\mathbf y$, no solo para etiquetas one-hot; así, el suavizado de etiquetas (en inglés, label smoothing) y los valores objetivo de destilación obedecen exactamente la misma fórmula. Para un valor objetivo que no suma uno, el gradiente es en cambio $(\sum_iy_i)\,\mathbf p-\mathbf y$. En $\mathbf z=(1,-0.5,2)$, por ejemplo, tenemos $\mathbf p=(0.254,\ 0.057,\ 0.690)$; con la segunda clase como valor objetivo, el gradiente es $(0.254,\ -0.943,\ 0.690)$.

<!--en:14f97036-->
En la práctica, las bibliotecas fusionan softmax y la entropía cruzada en una sola primitiva por estabilidad numérica (:numref:`subsec_softmax-implementation-revisited`, :numref:`subsec_mdl-stable-softmax`). A continuación calculamos la matriz jacobiana de softmax en $\mathbf z$ mediante diferenciación automática e imprimimos sus valores propios, que según nuestro argumento de la varianza deben ser no negativos y uno de ellos igual a cero. Luego diferenciamos la pérdida fusionada tanto para el valor objetivo one-hot anterior como para el valor objetivo two-hot $\mathbf y=(1,1,0)$, cuyos elementos no suman uno.

<!--en:45ba0539-->
Los valores propios son $0$, $0.079$ y $0.378$: un cero, correspondiente a la dirección $\mathbf 1$, y dos valores positivos. Para el valor objetivo one-hot, el gradiente de la pérdida fusionada es $\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$, lo que coincide con nuestro cálculo a mano. Para el valor objetivo two-hot, sin embargo, devuelve $(-0.4926,-0.8868,1.3793)$, que es $2\mathbf p-\mathbf y$ en lugar del $\mathbf p-\mathbf y$ impreso a su lado. «Predicción menos valor objetivo» es una propiedad de los valores objetivo que suman uno, no de la pérdida por sí sola.

<!--en:2673f521-->
Aquí multiplicamos $\mathbf J_K\cdots\mathbf J_1$ a mano para una cadena sencilla de tres capas. En la práctica, un programa debe manejar grafos de cálculo arbitrarios que se ramifican y convergen, conservar los valores de la pasada hacia adelante que necesita cada regla hacia atrás y calcular todos los gradientes con un costo que se mantenga como un pequeño múltiplo constante del costo de evaluar la red, sin importar cuántos parámetros tenga. Ese programa es la diferenciación automática, el tema de la :numref:`sec_mdl-matrix-calculus-autodiff`.

<!--en:30ac03ff-->
## Resumen

<!--en:e9db935f-->
La matriz jacobiana de una aplicación $\mathbf f:\mathbb R^n\to\mathbb R^m$ es
la matriz de $m\times n$ de su mejor aproximación lineal, cuyos elementos son
$[\mathbf J_{\mathbf f}]_{ij}=\partial f_i/\partial x_j$; tanto el gradiente
(una sola fila, escrita como columna) como la hessiana (la matriz jacobiana del
gradiente) son casos particulares de ella. La derivada de una red respecto a su
entrada es el producto de las matrices jacobianas de sus capas,
$\mathbf J_K\cdots\mathbf J_1$, y el orden de multiplicación determina el costo:
tres millones frente a dos mil millones de multiplicaciones para tres capas de
anchura $1000$. La regla diferencial $df=\langle\nabla f,d\mathbf x\rangle$
permite obtener automáticamente cada gradiente que necesita una capa con la
forma de su variable, incluidas las reglas hacia atrás del producto matricial
$\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ y
$\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$, así como la simplificación de
softmax con entropía cruzada a $\mathbf p-\mathbf y$. Aunque la regla de la
forma y la comprobación de $1\times1$ detectan la mayoría de los errores en una
deducción a mano, una transpuesta mal colocada en un factor cuadrado escapa a
ambas y exige una prueba numérica con una matriz no simétrica.

<!--en:2294243a-->
## Ejercicios

<!--en:ccf39f10-->
1. **Matriz jacobiana de una red ReLU.** Sea
   $\mathbf g(\mathbf x)=\mathbf W_2\,\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$
   con $\mathbf W_1\in\mathbb R^{h\times n}$, $\mathbf b\in\mathbb R^h$,
   $\mathbf W_2\in\mathbb R^{m\times h}$ y la activación ReLU elemento a elemento
   $\boldsymbol\varphi$. Suponga que ningún elemento de la preactivación
   $\mathbf W_1\mathbf x+\mathbf b$ es cero. Por la
   :eqref:`eq_mdl-jacobian-chain`,
   $\mathbf J_{\mathbf g}(\mathbf x)=\mathbf W_2\mathbf M(\mathbf x)\mathbf W_1$,
   donde la matriz diagonal $\mathbf M(\mathbf x)$ tiene el elemento $1$ para
   cada unidad oculta activa y $0$ para cada unidad inactiva.
    1. Demuestre que
       $\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J_{\mathbf g}(\mathbf x)\,\boldsymbol\delta$
       se cumple de forma exacta para todo $\boldsymbol\delta$ suficientemente
       pequeño, de modo que el resto en la
       :eqref:`eq_mdl-jacobian-linearization` se anula idénticamente. Para la
       red 2-2-1 de esta sección en $\mathbf x=(1,1)$, halle el mayor $r$ tal
       que esto se cumpla para todo $\boldsymbol\delta$ con
       $\|\boldsymbol\delta\|_\infty<r$. Para $n=m=2$, ¿en qué se diferencia la
       imagen de una circunferencia pequeña bajo $\mathbf g$ de la que aparece
       en la :numref:`fig_mdl-cal-jacobian-ellipse`?
    1. Suponga que hay $k$ unidades ocultas activas en $\mathbf x$. Demuestre
       que $\operatorname{rank}\mathbf J_{\mathbf g}(\mathbf x)\le k$. Para
       $n=m=2$ y $k=1$, ¿cuál es la imagen de una circunferencia pequeña
       alrededor de $\mathbf x$?
    1. Describa el conjunto de entradas en las que alguna preactivación es cero.
       ¿Qué le ocurre a $\mathbf J_{\mathbf g}$ cuando $\mathbf x$ cruza este
       conjunto?
   :exlabel:`ex_mdl-matrix-calculus-relu-jacobian`

<!--en:2d87440b-->
1. [code] **Orden más económico de la cadena.** ● Por la
   :eqref:`eq_mdl-jacobian-product`, la matriz jacobiana de una cadena de $K$
   aplicaciones es $\mathbf J_K\cdots\mathbf J_1$, con
   $\mathbf J_k\in\mathbb R^{d_k\times d_{k-1}}$. Multiplicar una matriz de
   $p\times q$ por una matriz de $q\times r$ cuesta $pqr$ multiplicaciones.
    1. Exprese los costos del orden hacia adelante, que multiplica desde la
       derecha, y del orden hacia atrás, que multiplica desde la izquierda, en
       función de $d_0,\ldots,d_K$. Evalúe ambos para
       $(d_0,\ldots,d_4)=(1000,10,1000,10,1000)$, una aplicación cuyas capas
       alternan entre anchas y estrechas, y compárelos con el recuento de esta
       sección para $(1\times h)(h\times h)(h\times h)(h\times n)$.
    1. Escriba un algoritmo de programación dinámica sobre las subcadenas
       $\mathbf J_j\cdots\mathbf J_i$ que encuentre la parentización
       más económica y ejecútelo con las dimensiones de (a). ¿Qué
       orden elige y cuánto más económico resulta que el mejor de los dos
       órdenes de (a)?
    1. Para una salida escalar, $d_K=1$, compare el óptimo con el orden hacia
       atrás en unos cuantos miles de vectores de dimensiones aleatorios, con
       $K$ entre $2$ y $6$ y cada $d_0,\ldots,d_{K-1}$ extraído uniformemente de
       $\{1,\ldots,10\}$. Caracterice los vectores para los que algún otro orden
       resulta más económico.
   :exlabel:`ex_mdl-matrix-calculus-chain-order`

<!--en:9ab95190-->
3. [code] **Reglas hacia atrás de un producto matricial.**
    1. Para $\mathbf Y=\mathbf X\mathbf W$, deduzca la
       :eqref:`eq_mdl-matmul-vjp` mediante el método diferencial y dedúzcala
       de nuevo por índices para confirmar las transpuestas.
    1. Verifique ambas reglas con el producto vector-jacobiana
       `backward(head_grad)` en
       $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$
       y un adjunto aleatorio $\bar{\mathbf Y}$. Cuente las multiplicaciones del
       producto hacia adelante y de los dos productos hacia atrás.
    1. Para la pérdida de factorización $\|\mathbf X-\mathbf U\mathbf V\|_F^2$
       con $\mathbf R=\mathbf X-\mathbf U\mathbf V$, compruebe numéricamente que
       $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ y
       $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. A continuación, escriba
       el paso de mínimos cuadrados alternantes que iguala un gradiente a cero
       con el otro factor fijo, y demuestre que cada paso consiste en resolver
       un único sistema lineal.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:099dd688-->
3. [code] **Reglas hacia atrás de un producto matricial.**
    1. Para $\mathbf Y=\mathbf X\mathbf W$, deduzca la
       :eqref:`eq_mdl-matmul-vjp` mediante el método diferencial y dedúzcala
       de nuevo por índices para confirmar las transpuestas.
    1. Verifique ambas reglas con el producto vector-jacobiana
       `torch.func.vjp` en
       $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$
       y un adjunto aleatorio $\bar{\mathbf Y}$. Cuente las multiplicaciones del
       producto hacia adelante y de los dos productos hacia atrás.
    1. Para la pérdida de factorización $\|\mathbf X-\mathbf U\mathbf V\|_F^2$
       con $\mathbf R=\mathbf X-\mathbf U\mathbf V$, compruebe numéricamente que
       $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ y
       $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. A continuación, escriba
       el paso de mínimos cuadrados alternantes que iguala un gradiente a cero
       con el otro factor fijo, y demuestre que cada paso consiste en resolver
       un único sistema lineal.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c364a51f-->
3. [code] **Reglas hacia atrás de un producto matricial.**
    1. Para $\mathbf Y=\mathbf X\mathbf W$, deduzca la
       :eqref:`eq_mdl-matmul-vjp` mediante el método diferencial y dedúzcala
       de nuevo por índices para confirmar las transpuestas.
    1. Verifique ambas reglas con el producto vector-jacobiana
       `tape.gradient(..., output_gradients=...)` en
       $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$
       y un adjunto aleatorio $\bar{\mathbf Y}$. Cuente las multiplicaciones del
       producto hacia adelante y de los dos productos hacia atrás.
    1. Para la pérdida de factorización $\|\mathbf X-\mathbf U\mathbf V\|_F^2$
       con $\mathbf R=\mathbf X-\mathbf U\mathbf V$, compruebe numéricamente que
       $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ y
       $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. A continuación, escriba
       el paso de mínimos cuadrados alternantes que iguala un gradiente a cero
       con el otro factor fijo, y demuestre que cada paso consiste en resolver
       un único sistema lineal.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:c0ec462d-->
3. [code] **Reglas hacia atrás de un producto matricial.**
    1. Para $\mathbf Y=\mathbf X\mathbf W$, deduzca la
       :eqref:`eq_mdl-matmul-vjp` mediante el método diferencial y dedúzcala
       de nuevo por índices para confirmar las transpuestas.
    1. Verifique ambas reglas con el producto vector-jacobiana
       `jax.vjp` en
       $\mathbf X\in\mathbb R^{3\times4}$, $\mathbf W\in\mathbb R^{4\times2}$
       y un adjunto aleatorio $\bar{\mathbf Y}$. Cuente las multiplicaciones del
       producto hacia adelante y de los dos productos hacia atrás.
    1. Para la pérdida de factorización $\|\mathbf X-\mathbf U\mathbf V\|_F^2$
       con $\mathbf R=\mathbf X-\mathbf U\mathbf V$, compruebe numéricamente que
       $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ y
       $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$. A continuación, escriba
       el paso de mínimos cuadrados alternantes que iguala un gradiente a cero
       con el otro factor fijo, y demuestre que cada paso consiste en resolver
       un único sistema lineal.
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`

<!--en:871cc9b3-->
4. **Producto vector-jacobiana de softmax.** Una pasada hacia atrás nunca forma
   la matriz jacobiana de softmax de la :eqref:`eq_mdl-softmax-jacobian`. Lleva
   el adjunto $\mathbf u=\bar{\mathbf p}$ de las probabilidades al adjunto
   $\bar{\mathbf z}=\mathbf J_{\operatorname{softmax}}^\top\mathbf u$ de los
   logits.
    1. Demuestre que
       $\mathbf J_{\operatorname{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\,\mathbf 1\bigr)$,
       donde $\odot$ es el producto elemento a elemento. Para $n$ clases, cuente
       las operaciones de esta fórmula y las necesarias para formar
       $\mathbf J_{\operatorname{softmax}}$ y multiplicarla por $\mathbf u$.
    1. La autoatención aplica softmax a cada fila de una matriz de puntuaciones
       $\mathbf S$ de $n\times n$ y produce los pesos $\mathbf P$. ¿Cuántos
       elementos tiene la matriz jacobiana de $\mathbf P$ respecto a
       $\mathbf S$, y cuántos de ellos pueden ser distintos de cero? Para
       $n=4096$ tokens en float32, compare la memoria que ocupan la matriz
       jacobiana completa, sus elementos distintos de cero y el adjunto de
       $\mathbf S$ que devuelve la fórmula de (a) aplicada fila por fila.

<!--en:cefb1804-->
1. [code] **La matriz jacobiana de LayerNorm.** La normalización por capas
   :cite:`Ba.Kiros.Hinton.2016` lleva $\mathbf x\in\mathbb R^n$ a
   $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$, con
   $\mu=\frac1n\sum_ix_i$ y $\sigma^2=\frac1n\sum_i(x_i-\mu)^2>0$ (sin escala
   aprendida ni $\epsilon$).
    1. Demuestre mediante el método diferencial que
       $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$.
       *Indicación:* $d\mu=\frac1n\mathbf 1^\top d\mathbf x$ y
       $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$.
    1. Demuestre que $\mathbf 1$ y $\hat{\mathbf x}$ son ortogonales y que
       $\|\hat{\mathbf x}\|^2=n$. Concluya que $\sigma\mathbf J$ es la
       proyección ortogonal sobre el complemento de
       $\operatorname{span}\{\mathbf 1,\hat{\mathbf x}\}$ y que
       $\operatorname{rank}\mathbf J=n-2$ para $n\ge2$. ¿Qué dos cambios en la
       entrada no puede detectar LayerNorm y por qué?
    1. Compruebe (a) y los dos vectores del espacio nulo frente a la matriz
       jacobiana calculada por diferenciación automática para un vector
       aleatorio $\mathbf x\in\mathbb R^5$, e imprima los valores propios de
       $\mathbf J$.

<!--en:d89dd310-->
1. **Gradiente del log-determinante.** ● Un flujo normalizante
   :cite:`rezende2015variational` hace pasar un vector aleatorio $\mathbf X$
   por capas invertibles. Para una capa $\mathbf Y=\mathbf g(\mathbf X)$, la
   log-densidad de $\mathbf Y$ en $\mathbf g(\mathbf x)$ es
   $\log p_{\mathbf X}(\mathbf x)-\log|\det\mathbf J_{\mathbf g}(\mathbf x)|$,
   por la fórmula de cambio de variables para densidades. Para una capa lineal
   $\mathbf x\mapsto\mathbf A\mathbf x$, la corrección es $-\log|\det\mathbf A|$,
   por lo que el entrenamiento por máxima verosimilitud diferencia
   $\log|\det\mathbf A|$ respecto a $\mathbf A$.
    1. Desarrolle $\det(\mathbf I+t\mathbf M)$ hasta primer orden en $t$ y
       utilice
       $\det(\mathbf A+d\mathbf A)=\det\mathbf A\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$
       para deducir la fórmula de Jacobi
       $d\det\mathbf A=\det\mathbf A\,\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$
       para una matriz invertible $\mathbf A$. Concluya con la
       :eqref:`eq_mdl-differential-rule` que
       $\nabla_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$. ¿Por qué no
       importa el signo de $\det\mathbf A$?
    1. Compruebe la identidad en una matriz invertible aleatoria de $3\times3$
       mediante diferencias centrales de `np.linalg.slogdet`.
    1. ¿Cómo se comporta la norma del gradiente cuando $\mathbf A$ se acerca a
       una matriz singular? ¿Qué implica esto para una capa de flujo cuya matriz
       de pesos es casi singular?

<!--en:7e8e86cf-->
1. **Gradiente de la norma espectral.** ● La normalización espectral
   :cite:`Miyato.Kataoka.Koyama.ea.2018` divide cada matriz de pesos
   $\mathbf W$ de una red por su mayor valor singular $\sigma_1(\mathbf W)$, por
   lo que el entrenamiento diferencia $\sigma_1$.
    1. Sea $\mathbf S$ una matriz simétrica real con un valor propio simple
       $\lambda$ y un vector propio unitario $\mathbf q$, y pertúrbela a
       $\mathbf S+t\mathbf E$ con $\mathbf E$ simétrica. Dé por sentado que
       $\lambda(t)$ y $\mathbf q(t)$, definidos por
       $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ y
       $\mathbf q^\top\mathbf q=1$, son diferenciables cerca de $t=0$ (el
       teorema de la función implícita garantiza esto porque $\lambda$ es
       simple). Diferencie ambas ecuaciones en $t=0$ para demostrar el teorema
       de Hellmann-Feynman $\lambda'(0)=\mathbf q^\top\mathbf E\,\mathbf q$, y
       obtenga $\nabla_{\mathbf S}\lambda$ para el producto interno
       $\operatorname{tr}(\mathbf A^\top\mathbf B)$.
    1. Aplique (a) a
       $\sigma_1(\mathbf W)^2=\lambda_{\max}(\mathbf W^\top\mathbf W)$ para
       demostrar que $\nabla_{\mathbf W}\sigma_1=\mathbf u_1\mathbf v_1^\top$
       cuando $\sigma_1>0$ es simple, donde $\mathbf u_1$ y $\mathbf v_1$ son
       los vectores singulares izquierdo y derecho principales. ¿Por qué es
       necesario que $\sigma_1>0$? Considere
       $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$ cerca de
       $\mathbf w=\mathbf 0$. Compruebe la fórmula mediante diferencias
       centrales en una matriz aleatoria de $5\times3$ en NumPy.
    1. Calcule $\sigma_1(\mathbf I+t\operatorname{diag}(1,-1))$ para valores
       pequeños de $t$ de ambos signos. ¿Es diferenciable $\sigma_1$ en la
       matriz identidad de $2\times2$, y qué hipótesis de (a) falla allí?

    *Adaptado de Alan Edelman y Steven G. Johnson,
    [Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf),
    MIT 18.S096, IAP 2023, problema 3.*

<!--en:37006531-->
[Discusiones](https://d2l.discourse.group/t/36857)

<!--en:e1f80a3e-->
Cálculo matricial<br>**la matriz jacobiana · regla de la cadena y orden de multiplicación · método diferencial · reglas hacia atrás de una capa (VJP) · softmax y entropía cruzada**

<!--en:d0f87d05-->
::: {.slide title="De nodos escalares a capas vectoriales y matriciales"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:96efe379-->
- **Red ReLU 2-2-1 en $\mathbf{x} = (1, 1)^\top$:** $g(\mathbf{x}) = \mathbf{w}_2^\top\boldsymbol{\varphi}(\mathbf{W}_1\mathbf{x} + \mathbf{b})$ da $\mathbf{a} = (3, -2)^\top$, $\mathbf{h} = (3, 0)^\top$ y $g = 6$.

<!--en:64181478-->
- **Tres formas distintas de derivada:** Matriz jacobiana de entrada $\partial g/\partial\mathbf{x} \in \mathbb{R}^{1 \times 2}$, gradiente de pesos $\nabla_{\mathbf{W}_1}g \in \mathbb{R}^{2 \times 2}$ y matriz jacobiana de la capa oculta $\partial\mathbf{h}/\partial\mathbf{x} \in \mathbb{R}^{2 \times 2}$.

<!--en:48cd7aad-->
- **Riesgo de errores de transposición:** Omitir una transpuesta en una matriz de pesos cuadrada no produce ningún error de forma; el método diferencial lo evita.

<!--en:13c16d9b-->
::: {.slide title="La matriz jacobiana: mejor transformación lineal para funciones vectoriales"}

<!--en:d4577a42-->
[Definición y elementos]{.kicker}

<!--en:ad547e4e-->
- **Linealización vectorial de primer orden:** $\mathbf{f}(\mathbf{x} + \boldsymbol{\delta}) = \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$, donde $[\mathbf{J}_{\mathbf{f}}(\mathbf{x})]_{ij} = \frac{\partial f_i}{\partial x_j}(\mathbf{x}) \in \mathbb{R}^{m \times n}$.

<!--en:132eb3c0-->
- **Lectura por filas y columnas:** La fila $i$ es $\nabla f_i(\mathbf{x})^\top$; la columna $j$ es $\partial\mathbf{f}/\partial x_j$.

<!--en:d8265172-->
- **Función curva $(x+\sin y, y+x^2/2)^\top$ en $(0.5, 0.5)^\top$:** $\mathbf{J}_{\mathbf{f}} = \left(\begin{smallmatrix}1 & \cos 0.5 \\ 0.5 & 1\end{smallmatrix}\right)$.

<!--en:4642dbb5-->
::: {.slide title="Geometría de la matriz jacobiana: de circunferencias a elipses"}

<!--en:7dff711d-->
[Distorsión por valores singulares]{.kicker}

<!--en:1b9d1321-->
- **Distorsión afín local:** Cerca de $\mathbf{x}_0 = (0.5, 0.5)^\top$, $\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta})$ actúa como la transformación lineal $\mathbf{f}(\mathbf{x}_0) + \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}$.

<!--en:d5894f06-->
- **Los valores singulares rigen los semiejes:** Toda matriz transforma una circunferencia de radio $r$ en una elipse de semiejes $r\sigma_1$ y $r\sigma_2$, donde $\sigma_1 \approx 1.706$ y $\sigma_2 \approx 0.329$ son los valores singulares de $\mathbf{J}(\mathbf{x}_0)$.

<!--en:fb9bbdf0-->
- **Convergencia cuadrática de la separación:** Con radio $r = 0.35$, la imagen real (azul) se desvía de la elipse jacobiana (naranja discontinua) como máximo en $0.061$; reducir el radio a la mitad, a $r = 0.175$, divide la separación entre cuatro hasta $0.015$.

<!--en:03a44dab-->
::: {.slide title="Verificación del decaimiento cuadrático del resto jacobiano"}

<!--en:7484a6ca-->
[Comprobación empírica]{.kicker}

<!--en:3f8fcdd9-->
Reducir el paso $\boldsymbol{\delta}$ por factores de diez sucesivos confirma que el error relativo de la aproximación lineal $\|\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta}) - \mathbf{f}(\mathbf{x}_0) - \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}\| / \|\boldsymbol{\delta}\|$ se anula linealmente con $\|\boldsymbol{\delta}\|$:

<!--en:5c404f30-->
**Condición suficiente para la matriz jacobiana:** Al igual que en §{sec_mdl-multivariable_calculus}, la sola existencia de derivadas parciales no basta ($2xy/(x^2+y^2)$ carece de matriz jacobiana en $\mathbf{0}$); si todas las derivadas parciales $\partial f_i / \partial x_j$ son **continuas** cerca de $\mathbf{x}$, $\mathbf{f}$ es diferenciable en $\mathbf{x}$ y las funciones suaves ($C^2$) tienen un error $O(\|\boldsymbol{\delta}\|^2)$.

<!--en:7ef510b6-->
::: {.slide title="Disposición de numerador frente a denominador y reglas de forma"}

<!--en:f2a77ed4-->
[Convenciones de forma]{.kicker}

<!--en:3ec2624f-->
- **Matriz jacobiana $\mathbf{J}_{\mathbf{f}} \in \mathbb{R}^{m \times n}$ (disposición de numerador):** Se compone directamente mediante $\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}$ sin transpuestas.

<!--en:c94acb1a-->
- **Gradiente $\nabla_{\mathbf{X}} f$ (invariante de forma):** Coincide siempre con la forma exacta de $\mathbf{X}$ (columna $\mathbb{R}^{n \times 1}$ o matriz $\mathbb{R}^{p \times q}$) mediante $df = \langle \nabla_{\mathbf{X}} f, d\mathbf{X}\rangle$.

<!--en:0f5e69ed-->
- **Hessiana $\mathbf{H}_f = \mathbf{J}_{\nabla f} \in \mathbb{R}^{n \times n}$:** Matriz jacobiana del campo gradiente.

<!--en:9297b85f-->
::: {.slide title="Regla de la cadena para matrices jacobianas: multiplicación matricial"}

<!--en:4bd86744-->
[Composición de funciones]{.kicker}

<!--en:992e4c41-->
- **Regla de la cadena matricial:** Si $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^p$ y $\mathbf{g} : \mathbb{R}^p \to \mathbb{R}^m$ son diferenciables, entonces $\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\,\mathbf{J}_{\mathbf{f}}(\mathbf{x})$.

<!--en:7f494752-->
- **Demostración en tres líneas:** $\boldsymbol{\eta} = \mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|) \implies \mathbf{g}(\mathbf{y}+\boldsymbol{\eta}) = \mathbf{g}(\mathbf{y}) + \mathbf{B}\mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$.

<!--en:b168b3d1-->
- **Relación con la suma sobre caminos:** $[\mathbf{B}\mathbf{A}]_{ik} = \sum_{j=1}^p \frac{\partial g_i}{\partial y_j}\frac{\partial f_j}{\partial x_k}$.

<!--en:12f6e8d1-->
::: {.slide title="Matriz jacobiana de un perceptrón multicapa"}

<!--en:1ab75ad2-->
[Factores por capa]{.kicker}

<!--en:f631a960-->
- **Tres capas compuestas en la red $\mathrm{ReLU}$ 2-2-1:**
  1. La capa afín $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$ tiene matriz jacobiana $\mathbf{J}_1 = \mathbf{W}_1$.
  2. La activación $\mathrm{ReLU}$ elemento a elemento $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$ desacopla las coordenadas, por lo que su matriz jacobiana es diagonal: $\mathbf{J}_2 = \operatorname{diag}(\mathbf{m})$, con máscara indicadora $m_i = \mathbf{1}(a_i > 0)$.
  3. La capa de salida $g = \mathbf{w}_2^\top \mathbf{h}$ tiene matriz jacobiana fila de $1 \times 2$, $\mathbf{J}_3 = \mathbf{w}_2^\top$.

<!--en:25c61bfd-->
- **En $\mathbf{x} = (1, 1)^\top$ ($\mathbf{a} = (3, -2)^\top$, $\mathbf{m} = (1, 0)^\top$):** El producto da $(2, 4)$:
  $$\mathbf{J}_g(\mathbf{x}) = \mathbf{w}_2^\top \operatorname{diag}(\mathbf{m})\,\mathbf{W}_1$$

<!--en:0fbfc3f8-->
::: {.slide title="Comprobación de la matriz jacobiana de la red 2-2-1 en código"}

<!--en:0b41a912-->
[Verificación con diferenciación automática]{.kicker}

<!--en:05c5b73e-->
Para una red de $K$ capas, $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$, iterar la regla de la cadena produce $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$, que intercala matrices de pesos $\mathbf{W}_k$ con máscaras diagonales de activación de costo $O(n)$, $\operatorname{diag}(\boldsymbol{\varphi}_k')$:

<!--en:f64209b0-->
::: {.slide title="Productos profundos de matrices jacobianas: desvanecimiento y explosión de normas"}

<!--en:5695923a-->
[Escalado espectral]{.kicker}

<!--en:f992edef-->
- **Escalado exponencial con la profundidad ($\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$):** Para una matriz repetida $\mathbf{W} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{W}^K = \mathbf{V}\boldsymbol{\Lambda}^K\mathbf{V}^{-1}$ escala como $|\lambda_{\max}|^K$.

<!--en:439bb8d8-->
- **Con profundidad $K = 50$:** $|\lambda_{\max}| = 0.9 \implies 0.9^{50} \approx 0.005$ (desvanecimiento); $|\lambda_{\max}| = 1.1 \implies 1.1^{50} \approx 117$ (explosión).

<!--en:89772c56-->
- **Gradientes de entrada frente a gradientes de pesos:** $\mathbf{J}_K \cdots \mathbf{J}_1$ da $\partial g/\partial\mathbf{x}$; el entrenamiento necesita $\nabla_{\mathbf{W}_k}\ell$.

<!--en:72f7e9ca-->
::: {.slide title="Asociatividad y la brecha de costo de 670×"}

<!--en:a688e324-->
[Orden de multiplicación]{.kicker}

<!--en:db9d17e9-->
- **Mismo producto, distintas parentizaciones:** Para diferenciar una pérdida escalar $\ell$, se multiplica un vector fila $\mathbf{u}^\top = \partial\ell/\partial\mathbf{h}_3$ de $1 \times h$ por $\mathbf{J}_3\mathbf{J}_2\mathbf{J}_1$ (con $h = n = 1000$).

<!--en:d649d55e-->
- **De izquierda a derecha (modo inverso / VJP):** $(((\mathbf{u}^\top \mathbf{J}_3)\mathbf{J}_2)\mathbf{J}_1)$ mantiene cada resultado intermedio como un vector fila de $1 \times h$: tres productos matriz-vector con un costo de $h^2 + h^2 + hn = 3 \times 10^6$ multiplicaciones.

<!--en:a6cb1ef8-->
- **De derecha a izquierda (trampa matriz-matriz):** Formar primero $\mathbf{J}_2\mathbf{J}_1$ y $\mathbf{J}_3(\mathbf{J}_2\mathbf{J}_1)$ cuesta $2h^2n + hn = 2.001 \times 10^9$ multiplicaciones, es decir, es **$667\times$ ($2h/3$) más lento**.

<!--en:764cda10-->
::: {.slide title="El método diferencial: una regla sustituye a las tablas"}

<!--en:13e64b06-->
[Diferenciales de primer orden]{.kicker}

<!--en:324d75e8-->
- **Paso 1: Expandir $df$:** Aplicar linealidad, regla del producto matricial $d(\mathbf{A}\mathbf{B}) = (d\mathbf{A})\mathbf{B} + \mathbf{A}(d\mathbf{B})$, transpuesta $d(\mathbf{A}^\top) = (d\mathbf{A})^\top$ y regla elemento a elemento $d\varphi(\mathbf{X}) = \varphi'(\mathbf{X})\odot d\mathbf{X}$.

<!--en:4a59db87-->
- **Paso 2: Ajustar al producto interno canónico:** Reordenar en la forma $df = \langle \mathbf{M}, d\mathbf{X}\rangle = \operatorname{tr}(\mathbf{M}^\top d\mathbf{X})$ y leer $\nabla_{\mathbf{X}} f = \mathbf{M}$.

<!--en:47121926-->
::: {.slide title="La regla de traslado de la traza para aislar dX"}

<!--en:9b4b7f38-->
[Álgebra de adjuntos]{.kicker}

<!--en:4aef26e1-->
- **Identidad cíclica de la traza ($\operatorname{tr}(\mathbf{U}\mathbf{V}) = \operatorname{tr}(\mathbf{V}\mathbf{U})$):**
  - Factor por la izquierda: $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$.
  - Factor por la derecha: $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$.
  - Máscara de Hadamard: $\langle \mathbf{A}, \mathbf{B} \odot \mathbf{C}\rangle = \langle \mathbf{A} \odot \mathbf{B}, \mathbf{C}\rangle$.

<!--en:f450828a-->
::: {.slide title="Deducción de gradientes lineales, cuadráticos y de mínimos cuadrados"}

<!--en:e0bca90d-->
[Deducciones resueltas]{.kicker}

<!--en:8808a9f1-->
- **1. Forma lineal $\mathbf{a}^\top\mathbf{x}$:** $df = \langle \mathbf{a}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}$.

<!--en:a20088bb-->
- **2. Forma cuadrática $\mathbf{x}^\top\mathbf{A}\mathbf{x}$:** $df = \langle (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ($= 2\mathbf{A}\mathbf{x}$ solo si $\mathbf{A} = \mathbf{A}^\top$).

<!--en:7c4f3b2d-->
- **3. Mínimos cuadrados $\|\mathbf{W}\mathbf{x} - \mathbf{y}\|_2^2$:** $d\ell = \langle 2\mathbf{r}\mathbf{x}^\top, d\mathbf{W}\rangle \implies \nabla_{\mathbf{W}}\ell = 2(\mathbf{W}\mathbf{x} - \mathbf{y})\mathbf{x}^\top$.

<!--en:15c5760f-->
::: {.slide title="Comprobaciones básicas: forma, escalar 1×1 y prueba no simétrica"}

<!--en:2bbfdc94-->
[Depuración de gradientes matriciales]{.kicker}

<!--en:58ec089c-->
- **1. Comprobación de forma:** Detecta transpuestas omitidas en matrices rectangulares ($p \neq q$), pero no en matrices cuadradas ($p = q$).

<!--en:4d887d7a-->
- **2. Comprobación escalar de $1 \times 1$:** Detecta factores de $2$ y signos omitidos, pero pasa por alto todas las transpuestas.

<!--en:c7c6cd46-->
- **3. Prueba numérica no simétrica:** Comparar con la diferenciación automática en una matriz cuadrada aleatoria no simétrica detecta *todos* los errores.

<!--en:4c25d777-->
::: {.slide title="La regla hacia atrás general (VJP) de una capa"}

<!--en:03a307b1-->
[Adjuntos de capa]{.kicker}

<!--en:9e452ada-->
- **Sin matrices jacobianas tensoriales de $10^{12}$ elementos:** Una capa $\mathbf{Y} = \mathbf{F}(\mathbf{X})$ lleva el adjunto entrante $\bar{\mathbf{Y}} = \nabla_{\mathbf{Y}}\ell$ directamente a $\bar{\mathbf{X}} = \nabla_{\mathbf{X}}\ell$.

<!--en:7e16b360-->
- **Identidad de dualidad de adjuntos:** $\bar{\mathbf{X}}$ es la única matriz que satisface $\langle \bar{\mathbf{X}}, d\mathbf{X}\rangle = \langle \bar{\mathbf{Y}}, d\mathbf{Y}\rangle$ para todo $d\mathbf{X}$.

<!--en:a3d8b867-->
- **VJP vectorial:** Cuando $d\mathbf{y} = \mathbf{J}\,d\mathbf{x}$, se tiene $\bar{\mathbf{x}} = \mathbf{J}^\top\bar{\mathbf{y}}$.

<!--en:61c352a7-->
::: {.slide title="Reglas hacia atrás para la multiplicación de matrices por lotes"}

<!--en:7d71c639-->
[Primitivas básicas de un MLP]{.kicker}

<!--en:4748213d-->
- **Multiplicación de matrices por lotes ($\mathbf{Y} = \mathbf{X}\mathbf{W}$):** $\langle \bar{\mathbf{Y}}, (d\mathbf{X})\mathbf{W} + \mathbf{X}(d\mathbf{W})\rangle$ da de inmediato $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$ y $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$.

<!--en:0cd524c4-->
- **Reglas elemento a elemento y de sesgo:** $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X}) \implies \bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$; $\mathbf{Z} = \mathbf{Y} + \mathbf{1}\mathbf{b}^\top \implies \bar{\mathbf{b}} = \bar{\mathbf{Z}}^\top\mathbf{1}$.

<!--en:4ed495b8-->
::: {.slide title="Detección en código de errores de transposición en matrices cuadradas"}

<!--en:1b718c47-->
[Verificación numérica]{.kicker}

<!--en:53ac6452-->
Se pueden probar directamente las reglas hacia atrás del producto matricial diferenciando la sonda escalar $s = \langle \bar{\mathbf{Y}}, \mathbf{X}\mathbf{W}\rangle$ en matrices aleatorias **cuadradas no simétricas** de $3 \times 3$, junto con errores de transposición plausibles de la misma forma:

<!--en:16ad2ee2-->
Cada regla deducida imprime `True`, mientras que cada conjetura errónea plausible (`2 A x`, `Ybar W` y `(X^T Ybar)^T`) imprime `False`. Probar siempre las reglas hacia atrás personalizadas en matrices no simétricas.

<!--en:9df08b40-->
::: {.slide title="Cálculo a mano de todos los gradientes de pesos de la red 2-2-1"}

<!--en:94e42837-->
[Barrido completo de capas]{.kicker}

<!--en:fab30781-->
Al aplicar las tres reglas VJP locales hacia atrás desde $\bar{g} = 1$ en $\mathbf{x} = (1, 1)^\top$ (donde $\mathbf{a} = (3, -2)^\top$, máscara $\mathbf{m} = (1, 0)^\top$ y $\mathbf{h} = (3, 0)^\top$) se obtienen todos los gradientes de parámetros de la red 2-2-1:

<!--en:e6d335c1-->
1. **Capa de salida $g = \mathbf{w}_2^\top\mathbf{h}$:** $\bar{\mathbf{h}} = \bar{g}\mathbf{w}_2 = (2, -1)^\top$ y $\bar{\mathbf{w}}_2 = \bar{g}\mathbf{h} = (3, 0)^\top$.

<!--en:aee07695-->
2. **$\mathrm{ReLU}$ y sesgo $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$, $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$:** $\bar{\mathbf{a}} = \mathbf{m} \odot \bar{\mathbf{h}} = (2, 0)^\top$ y $\bar{\mathbf{b}} = \bar{\mathbf{a}} = (2, 0)^\top$.

<!--en:4bc45c8f-->
3. **Primera capa lineal:** $\bar{\mathbf{W}}_1 = \bar{\mathbf{a}}\mathbf{x}^\top$ $= \begin{pmatrix} 2 & 2 \\ 0 & 0 \end{pmatrix}$ y $\bar{\mathbf{x}} = \mathbf{W}_1^\top\bar{\mathbf{a}} = (2, 4)^\top$.

<!--en:dfa56fb2-->
::: {.slide title="Matriz jacobiana de softmax y convexidad de log-sum-exp"}

<!--en:c389af16-->
[Derivadas del clasificador]{.kicker}

<!--en:235473c4-->
- **Matriz jacobiana de softmax:** Derivar $p_i = e^{z_i}/\sum_k e^{z_k}$ produce $\mathbf{J}_{\operatorname{softmax}}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$, con vector del espacio nulo $\mathbf{1}$ por la invariancia ante desplazamientos.

<!--en:d23277f6-->
- **Demostración estadística de la convexidad de LSE:** Como $\mathbf{p} = \nabla\operatorname{LSE}(\mathbf{z})$, se cumple $\mathbf{v}^\top\mathbf{H}_{\operatorname{LSE}}\mathbf{v} = \operatorname{Var}_{I \sim \mathbf{p}}(v_I) \ge 0$ en todo punto.

<!--en:a74927d0-->
::: {.slide title="Softmax + entropía cruzada se reduce a p − y"}

<!--en:09e7377e-->
[Gradiente respecto a los logits]{.kicker}

<!--en:4d9220bf-->
- **Cancelación limpia de $1/p_i$:** Multiplicar $\frac{\partial\ell}{\partial p_i} = -\frac{y_i}{p_i}$ por $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ cancela $p_i$ en el denominador.

<!--en:6eaf1fbd-->
- **Fórmula del gradiente respecto a los logits:** $\nabla_{\mathbf{z}}\ell = \bigl(\sum_{i=1}^C y_i\bigr)\mathbf{p} - \mathbf{y}$, que se reduce a $\mathbf{p} - \mathbf{y}$ siempre que $\sum_{i=1}^C y_i = 1$.

<!--en:80eb705c-->
::: {.slide title="Verificación del espectro de softmax y escollo del valor objetivo two-hot"}

<!--en:f989df99-->
[Verificación en código]{.kicker}

<!--en:513c7091-->
Con los logits $\mathbf{z} = (1, -0.5, 2)^\top$, la matriz jacobiana de softmax tiene un valor propio nulo (a lo largo de $\mathbf{1}$) y dos valores propios positivos, mientras que un valor objetivo two-hot sin normalizar $\mathbf{y} = (1, 1, 0)^\top$ ($\sum_i y_i = 2$) tiene gradiente $2\mathbf{p} - \mathbf{y}$ en lugar de $\mathbf{p} - \mathbf{y}$:

<!--en:43215298-->
::: {.slide title="Repaso de conceptos: cálculo matricial"}

<!--en:b6d9a92f-->
[Repaso y práctica]{.kicker}

<!--en:712482ed-->
Usar el método diferencial, la regla de traslado de la traza y la regla de la cadena para matrices jacobianas para responder estas tres preguntas:

<!--en:dbe7b769-->
1. **Gradiente de la factorización de matrices:** Para la pérdida $\ell(\mathbf{U}, \mathbf{V}) = \tfrac{1}{2}\|\mathbf{U}\mathbf{V} - \mathbf{X}\|_F^2$ con residuo $\mathbf{R} = \mathbf{U}\mathbf{V} - \mathbf{X} \in \mathbb{R}^{m \times n}$, $\mathbf{U} \in \mathbb{R}^{m \times r}$ y $\mathbf{V} \in \mathbb{R}^{r \times n}$, usar $d\ell = \langle \mathbf{R}, (d\mathbf{U})\mathbf{V} + \mathbf{U}(d\mathbf{V})\rangle$ para hallar $\nabla_{\mathbf{U}}\ell$ y $\nabla_{\mathbf{V}}\ell$.

<!--en:1e08faa9-->
2. **Complejidad del VJP de softmax:** En autoatención sobre $C$ clases o tokens, formar $\mathbf{J}_{\operatorname{softmax}} \in \mathbb{R}^{C \times C}$ y multiplicar por $\mathbf{u}$ cuesta $O(C^2)$ operaciones. ¿Con qué rapidez se puede evaluar $\mathbf{J}_{\operatorname{softmax}}^\top\mathbf{u} = (\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ sin formar $\mathbf{J}$?

<!--en:043b5c49-->
3. **Parámetros de una unidad ReLU muerta:** En la red $\mathrm{ReLU}$ 2-2-1 en $\mathbf{x} = (1, 1)^\top$, la unidad oculta 2 tuvo preactivación $a_2 = -2 < 0$. ¿Qué parámetros de la unidad 2 recibieron un gradiente distinto de cero en este ejemplo?

<!--en:557b98b6-->
**Respuestas:**

<!--en:bef67de6-->
1. Aplicar la regla de traslado de la traza da $d\ell = \langle \mathbf{R}\mathbf{V}^\top, d\mathbf{U}\rangle + \langle \mathbf{U}^\top\mathbf{R}, d\mathbf{V}\rangle$, de modo que $\nabla_{\mathbf{U}}\ell = \mathbf{R}\mathbf{V}^\top \in \mathbb{R}^{m \times r}$ y $\nabla_{\mathbf{V}}\ell = \mathbf{U}^\top\mathbf{R} \in \mathbb{R}^{r \times n}$ (ambos con la forma de su variable).

<!--en:16ff99d8-->
2. Reescribir $(\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ $= \mathbf{p} \odot \bigl(\mathbf{u} - (\mathbf{p}^\top\mathbf{u})\mathbf{1}\bigr)$ solo requiere un producto escalar $\mathbf{p}^\top\mathbf{u}$, una resta por broadcasting y una multiplicación elemento a elemento: **tiempo y memoria $O(C)$** en lugar de $O(C^2)$.

<!--en:208a945b-->
3. **Ninguno:** La fila 2 de $\bar{\mathbf{W}}_1$ es $(0, 0)$, $\bar{b}_2 = 0$ (porque $m_2 = 0$) y $\bar{w}_{2,2} = h_2 = 0$. Si una unidad $\mathrm{ReLU}$ es negativa en todo el conjunto de entrenamiento, el descenso de gradiente nunca actualiza sus pesos («$\mathrm{ReLU}$ muerta»).

<!--en:1f9deb9b-->
::: {.slide title="Resumen: cálculo matricial y reglas hacia atrás de las capas"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:58d4cc85-->
| Operación / concepto | Fórmula hacia adelante | Matriz jacobiana / regla VJP hacia atrás |

<!--en:0ba85676-->
| **Linealización de una aplicación vectorial** | $\mathbf{y} = \mathbf{f}(\mathbf{x}) : \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{f}(\mathbf{x}+\boldsymbol{\delta}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}\boldsymbol{\delta}$, $[\mathbf{J}_{\mathbf{f}}]_{ij} = \frac{\partial f_i}{\partial x_j}$ |

<!--en:f36a3421-->
| **Regla de la cadena y orden del VJP** | $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ | $\mathbf{u}^\top\mathbf{J} = ((\mathbf{u}^\top\mathbf{J}_K)\cdots)\mathbf{J}_1$ ($O(Kh^2)$ frente a $O(Kh^3)$ de derecha a izquierda) |

<!--en:9008e8e7-->
| **Diferencial y regla de traslado** | $df = \langle \nabla_{\mathbf{X}}f, d\mathbf{X}\rangle = \operatorname{tr}((\nabla_{\mathbf{X}}f)^\top d\mathbf{X})$ | $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$ $= \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$ |

<!--en:3c8a69e8-->
| **Forma cuadrática** | $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $\nabla_{\mathbf{x}} f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ ($= 2\mathbf{A}\mathbf{x}$ si y solo si $\mathbf{A} = \mathbf{A}^\top$) |

<!--en:3b908d6a-->
| **Capa lineal por lotes** | $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$, $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$, $\bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top\mathbf{1}$ |

<!--en:a29b74ac-->
| **Activación elemento a elemento** | $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X})$ | $\bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$ (máscara diagonal en $O(n)$ operaciones) |

<!--en:f93de165-->
| **Softmax y entropía cruzada** | $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$, $\ell = -\mathbf{y}^\top\log\mathbf{p}$ | $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$; $\nabla_{\mathbf{z}}\ell = \mathbf{p} - \mathbf{y}$ (cuando $\sum_i y_i = 1$) |
