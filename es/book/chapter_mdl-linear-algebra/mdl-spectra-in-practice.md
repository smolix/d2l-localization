<!--en:e1e173bc-->
# Espectros en la práctica

<!--en:3780cc39-->
En la :numref:`sec_mdl-eigendecompositions`, las matrices eran lo bastante
pequeñas como para factorizarlas a mano, y sus valores propios cumplieron cada
promesa: el error del navegante se redujo a $1/4$ en cada clic, tal como
predijo el segundo valor propio. Fuera de los ejemplos de libro de texto, ambas
comodidades desaparecen. La matriz de enlaces de la web tiene miles de millones
de filas, de modo que nadie escribe su polinomio característico ni calcula una
descomposición en valores propios completa. Incluso cuando se conocen los
valores propios, estos garantizan menos de lo que parece. Un bloque de Jordan
cuyos dos valores propios son $0.99$ alcanzó una norma de 37 antes de decaer
(:numref:`subsec_mdl-jordan`), y la retropropagación a través de una red
recurrente multiplica un gradiente por cincuenta matrices *diferentes* en lugar
de aplicar una misma matriz cincuenta veces.

<!--en:195de91f-->
Esta sección aborda esos dos problemas por turno. Primero, ¿qué podemos
averiguar sobre los valores propios de una matriz demasiado grande para
factorizarla? Sorprendentemente mucho: los elementos por sí solos confinan
todos los valores propios a unos pocos discos en el plano complejo, y el
producto matriz-vector repetido, la única operación que sigue siendo económica a
gran escala, encuentra el mayor valor propio y su vector propio. Así es como se
calculó PageRank originalmente. Segundo, ¿qué no nos dicen los valores
propios sobre un número finito de pasos o sobre un producto de matrices
cambiantes? Aquí la respuesta invita a la cautela. Los valores propios
gobiernan el comportamiento a largo plazo de las potencias de una sola matriz;
para cualquier otra situación necesitamos normas matriciales y, en última
instancia, los valores singulares de la :numref:`sec_mdl-svd-low-rank`.

<!--en:4ef0bfe2-->
No todos los temas que siguen tienen el mismo peso en el aprendizaje profundo,
y conviene saber dónde centrar la atención. Tres ideas reaparecen a lo largo
del libro. La iteración de la potencia (en inglés, power iteration;
:numref:`subsec_mdl-power-iteration`) estima el mayor estiramiento de una capa
y constituye el motor de la normalización espectral
(:numref:`subsec_mdl-spectrum-control`). El crecimiento transitorio y los
productos de matrices jacobianas (:numref:`subsec_mdl-transient-growth`,
:numref:`subsec_mdl-jacobian-products`) proporcionan la base matemática de la
explosión y el desvanecimiento del gradiente de la :numref:`sec_bptt`. Y las
matrices aleatorias de la :numref:`subsec_mdl-random-matrices` modelan las
matrices de pesos de la :numref:`sec_numerical_stability` en la inicialización.
El teorema de Gershgorin y PageRank son resultados clásicos que aparecen con
menos frecuencia en el aprendizaje profundo, por lo que quien tenga prisa puede
hojear ambos; los pseudoespectros (:numref:`subsec_mdl-pseudospectra`) son un
diagnóstico especializado que también puede omitirse en una primera lectura.
Todos los ejemplos numéricos que siguen utilizan NumPy.

<!--en:cfbcdcaf-->
## Localización y cálculo de valores propios

<!--en:97d3f7a4-->
### Discos de Gershgorin

<!--en:58f1ed31-->
¿Podemos saber aproximadamente dónde se encuentran los valores propios de una
matriz sin llegar a calcularlos? Para una matriz diagonal, los valores propios
son los elementos de la diagonal. La intuición sugiere que, si los elementos
fuera de la diagonal son pequeños, los valores propios deberían permanecer
cerca de esos elementos diagonales. El teorema siguiente precisa esa intuición,
y su demostración ocupa solo tres líneas.

<!--en:13b558b5-->
**Teorema (Gershgorin** :cite:`Gershgorin.1931`**).** *Sea
$\mathbf{A}=(a_{ij})$ una matriz cualquiera de $n\times n$, y para cada fila
$i$ sea $r_i=\sum_{j\neq i}|a_{ij}|$ la suma de los valores absolutos de sus
elementos fuera de la diagonal. Sea $\mathcal{D}_i$ el disco cerrado en el
plano complejo con centro $a_{ii}$ y radio $r_i$. Entonces todo valor propio de
$\mathbf{A}$ pertenece a la unión $\bigcup_i\mathcal{D}_i$.*

<!--en:f0b641ba-->
**Demostración.** Supongamos que $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ con
$\mathbf{v}\neq\mathbf 0$, y elijamos un índice $i$ donde $\mathbf{v}$ tiene su
elemento de mayor magnitud, de modo que $|v_i|\ge|v_j|$ para todo $j$ y
$v_i\neq0$. Al leer la fila $i$ de $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$
obtenemos

<!--en:49a45144-->
Al dividir ambos lados por $v_i$ y tomar valores absolutos, usamos el hecho de
que $|v_j/v_i|\le 1$ para todo $j$:

<!--en:b20da78d-->
lo que indica que $\lambda\in\mathcal{D}_i$. $\blacksquare$

<!--en:79e0d74d-->
Observemos lo que muestra en realidad la demostración: cada valor propio cae en
el disco de la fila donde su vector propio es mayor. Como no conocemos esa fila
de antemano, el teorema solo garantiza que todo valor propio se encuentra en
algún lugar de la unión de los $n$ discos. Para verlo en acción, consideremos la
matriz no simétrica

<!--en:871f4793-->
Sus tres discos tienen centros en $4$, $4$ y $1$, con radios $1$, $1.5$ y $0.5$.
Los dos discos centrados en $4$ se solapan (de hecho, uno está contenido en el
otro), mientras que el disco centrado en $1$ queda completamente separado de
ellos, ya que $|4-1|=3>1.5+0.5$. Los verdaderos valores propios son
$3.99\pm0.96i$ y $1.03$: el par complejo conjugado se sitúa dentro de los dos
discos centrados en $4$, y el valor propio real se sitúa dentro del disco
aislado centrado en $1$. La :numref:`fig_mdl-la-gershgorin` muestra los discos
junto con los valores propios.

<!--en:70ab8624-->
![Discos de Gershgorin de la matriz de $3\times3$ del texto (centros en los elementos diagonales y radios dados por las sumas de los valores absolutos de los elementos fuera de la diagonal en cada fila) y sus valores propios (cruces). Los dos discos solapados centrados en 4 contienen juntos dos valores propios, el par complejo; el disco disjunto centrado en 1 contiene el tercero.](../img/mdl-la-gershgorin.svg)

<!--en:f5d358d4-->
Esa separación, con dos valores propios en el par solapado y uno en el disco
aislado, no es casualidad. *Si una unión de $m$ discos es conexa y disjunta de
todos los discos restantes, contiene exactamente $m$ valores propios*, contados
con su multiplicidad. La razón es la continuidad: al escalar los elementos
fuera de la diagonal desde cero hasta sus valores efectivos, los valores
propios parten de los elementos diagonales y se desplazan de forma continua,
por lo que nunca pueden saltar el hueco vacío entre grupos separados de discos
:cite:`Horn.Johnson.2012`. Comprobemos numéricamente los centros, los radios y
los valores propios.

<!--en:6df61825-->
Aquí el par complejo se sitúa a una distancia de $0.96$ respecto de $4$, muy
cerca del contorno del disco interior de radio $1$, lo que muestra que la cota
de Gershgorin puede resultar casi ajustada.

<!--en:89731b45-->
Un corolario inmediato no requiere cálculo alguno. Si $\mathbf{A}$ es
*diagonalmente dominante en sentido estricto* con elementos diagonales positivos, es
decir, $a_{ii}>r_i$ para todo $i$, entonces todos los discos quedan
estrictamente en el semiplano derecho abierto. El cero no puede ser un valor
propio, por lo que $\mathbf{A}$ es automáticamente invertible. Si $\mathbf{A}$
es además simétrica, sus valores propios son reales y estrictamente positivos,
lo que la convierte en una matriz definida positiva.

<!--en:b5c7190c-->
### Iteración de la potencia

<!--en:12cb0c67-->
Los discos de Gershgorin solo localizan los valores propios de forma
aproximada. ¿Qué hacemos si queremos un valor propio preciso de una matriz con
mil millones de filas? Factorizar una matriz así está fuera de cuestión, pero
si es dispersa todavía podemos multiplicarla por un vector a bajo costo. ¿Qué
ocurre si partimos de un vector $\mathbf{v}_0$ y lo multiplicamos por
$\mathbf{A}$ una y otra vez?

<!--en:0fec5fef-->
El desarrollo en potencias
$\mathbf{A}^k\mathbf{x} = \sum_i c_i\lambda_i^k\mathbf{v}_i$ de la
:numref:`subsec_mdl-diagonalization` da la respuesta. Supongamos que
$\mathbf{A}$ es diagonalizable con vectores propios $\mathbf{v}_i$, ordenados
según la magnitud de sus valores propios, y que el mayor valor propio es
*estrictamente dominante*, es decir,
$|\lambda_1|>|\lambda_2|\ge\cdots\ge|\lambda_n|$. (Cuando $\mathbf{A}$ es real,
la dominancia estricta obliga a que $\lambda_1$ también sea real, porque un
valor propio complejo compartiría su módulo con su conjugado complejo). Al
desarrollar $\mathbf{v}_0=\sum_i c_i\mathbf{v}_i$ y sacar factor común
$\lambda_1^k$ obtenemos

<!--en:5a0cda42-->
Cada cociente $|\lambda_i/\lambda_1|$ para $i\ge 2$ es estrictamente menor que
$1$, por lo que todos los términos restantes tienden a cero a medida que $k$
crece. Siempre que $c_1\neq 0$, el paréntesis converge a $c_1\mathbf{v}_1$.
Así, la dirección de $\mathbf{A}^k\mathbf{v}_0$ se aproxima al vector propio
dominante $\mathbf{v}_1$ con un error que decae como $|\lambda_2/\lambda_1|^k$,
mientras que su longitud se escala en cada paso por un factor que tiende a
$|\lambda_1|$. Para evitar el desbordamiento por exceso o por defecto de los
elementos, normalizamos el vector a longitud unitaria tras cada multiplicación;
este sencillo bucle es la *iteración de la potencia*
:cite:`Golub.Van-Loan.1996`. Cuando $\mathbf{A}$ es simétrica, podemos lograr
algo aún mejor para el valor propio en sí: el cociente de Rayleigh del
iterado actual converge a $\lambda_1$ con la tasa cuadrática
$|\lambda_2/\lambda_1|^{2k}$. Como los vectores propios de una matriz simétrica
son ortogonales, una desalineación direccional de magnitud $\delta$ desplaza el
cociente de Rayleigh solo en $O(\delta^2)$ (ejercicio
:exref:`ex_mdl-eigendecomposition-power-iteration-rates`).

<!--en:358f4c83-->
Podemos ver ambas tasas en un ejemplo concreto de $2\times 2$. En la
:numref:`sec_linear-algebra` calculamos los iterados de
$\mathbf{S}=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$
partiendo de $\mathbf{e}_1$: $(2,1)$, $(5,4)$, $(14,13)$ y, en general,
$\bigl((3^k+1)/2,\,(3^k-1)/2\bigr)$. En función de los vectores propios
unitarios $\mathbf{v}_1=(1,1)/\sqrt2$ y $\mathbf{v}_2=(1,-1)/\sqrt2$, tenemos
$\mathbf{e}_1=(\mathbf{v}_1+\mathbf{v}_2)/\sqrt2$, de modo que

<!--en:89e04bde-->
Con $|\lambda_2/\lambda_1|=1/3$, el error direccional se reduce en un factor de
$3$ en cada paso: el seno del ángulo con $\mathbf{v}_1$ es $0.316$, $0.110$ y
$0.037$ para $k=1,2,3$. Mientras tanto, el error del cociente de Rayleigh se
reduce en un factor de $9$ por paso: $0.2$, $0.024$ y $0.0027$. La
:numref:`fig_mdl-la-power-iter` representa ambas curvas en escala logarítmica.

<!--en:d5557aff-->
![Iteración de la potencia sobre $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ partiendo de $\mathbf e_1$. El error de dirección se reduce en un factor de 3 por paso, mientras que la estimación del valor propio mejora en un factor de 9 por paso, la tasa cuadrática derivada de los vectores propios ortogonales. Las líneas discontinuas muestran $3^{-k}$ y $2\cdot9^{-k}$.](../img/mdl-la-power-iter.svg)

<!--en:60bc8016-->
¿Cuándo puede fallar la iteración de la potencia? Dos supuestos de la
:eqref:`eq_mdl-power-iter` resultan decisivos. Primero, el vector inicial
necesita una componente no nula en la dirección de $\mathbf{v}_1$
($c_1\neq 0$); elegir $\mathbf{v}_0$ al azar garantiza esto con probabilidad
uno. Segundo, el mayor valor propio debe ser estrictamente dominante. Si un par
complejo conjugado comparte el mayor módulo, la componente dominante del
iterado rota indefinidamente en lugar de estabilizarse sobre una sola recta.
El cociente de normas consecutivas oscila entonces sin cesar, tal como ocurrió
con la matriz de ejemplo de la :numref:`subsec_mdl-complex-rotation`. Aun en
ese caso, sin embargo, la media geométrica $\|\mathbf A^k\mathbf v_0\|^{1/k}$
sigue convergiendo al mayor módulo.

<!--en:57f7afb6-->
Las matrices con elementos estrictamente positivos evitan por completo este
problema: como veremos en la :numref:`subsec_mdl-pagerank`, el teorema de
Perron-Frobenius garantiza un valor propio real, simple y estrictamente
dominante. Comprobémoslo ejecutando 200 pasos de iteración de la potencia sobre
una matriz aleatoria de $5\times 5$ con elementos extraídos uniformemente de
$[0,1]$, partiendo de un vector aleatorio, y comparando el cociente final de
normas con el verdadero mayor módulo de los valores propios.

<!--en:aa1feedf-->
En cada realización aleatoria, el cociente de normas coincide con el mayor
módulo de los valores propios en todos los dígitos impresos. Para ver cuán
habitual es esta rápida convergencia, calculemos la razón de brecha
$|\lambda_2/\lambda_1|$ en 10 000 matrices positivas de este tipo. A modo de
comparación, generamos también 10 000 matrices con elementos gaussianos
estándar, que carecen de garantía de positividad, y medimos con qué frecuencia
sus valores propios dominantes forman un par complejo conjugado.

<!--en:28a95d0e-->
Con elementos positivos uniformes, la razón de brecha se sitúa aproximadamente
entre $0.14$ y $0.37$ en nueve de cada diez realizaciones aleatorias, de modo
que 200 iteraciones reducen el error de dirección muy por debajo de la
precisión de punto flotante. En cambio, con elementos gaussianos, alrededor de
cuatro de cada diez realizaciones aleatorias presentan un par dominante
complejo, y en esas matrices el cociente de normas nunca se estabiliza.

<!--en:cd04626c-->
### PageRank

<!--en:bdcc93ad-->
En las matrices con elementos no negativos, el vector propio dominante suele
ser precisamente el objeto que nos interesa, y la iteración de la potencia es
la forma de calcularlo. Para precisar cuándo ese vector propio es único y tiene
buen comportamiento, llamamos *irreducible* a una matriz no negativa si, en el
grafo dirigido que coloca una arista $j\to i$ siempre que $a_{ij}>0$, todo nodo
puede alcanzar a cualquier otro. El *teorema de Perron-Frobenius*
:cite:`Horn.Johnson.2012` garantiza que toda matriz no negativa irreducible tiene
un valor propio real y positivo igual al mayor módulo de entre todos sus
valores propios, que este valor propio es simple y que su vector propio puede
elegirse con elementos estrictamente positivos. Si todos los elementos de la
matriz son estrictamente positivos, este valor propio es además estrictamente
dominante, es decir, cualquier otro valor propio tiene un módulo estrictamente
menor.

<!--en:e70e0e8c-->
El algoritmo PageRank original de Google :cite:`Brin.Page.1998` convierte la
ordenación de páginas web precisamente en un problema de vectores propios de
este tipo. Consideremos una web en miniatura de tres páginas con los enlaces
$1\to2$, $2\to1$ y $2\to3$. Un navegante aleatorio sigue un enlace saliente
elegido uniformemente al azar. La página $3$ no tiene enlaces salientes, así
que reparamos ese callejón sin salida permitiendo que el navegante salte desde
la página $3$ a cualquier página con igual probabilidad. La matriz de
transición reparada $\mathbf{P}$ es estocástica por columnas, donde la columna
$j$ contiene las probabilidades de clic salientes de la página $j$:

<!--en:97973814-->
A largo plazo, la fracción de tiempo que el navegante pasa en cada página es la
distribución estacionaria $\boldsymbol{\pi}$ que satisface
$\mathbf{P}\boldsymbol{\pi}=\boldsymbol{\pi}$. Podemos resolver esto a mano:
las filas $1$ y $3$ dan ambas $\pi_1=\tfrac12\pi_2+\tfrac13\pi_3=\pi_3$, y al
sustituir $\pi_1=\pi_3$ de nuevo en la fila $1$ obtenemos
$\pi_2=\tfrac43\pi_3$. Al normalizar los elementos para que sumen $1$ resulta
$\boldsymbol{\pi}=(0.3,0.4,0.3)$. La página $2$ ocupa el primer lugar porque la
página $1$ le envía todos sus clics, mientras que la página $2$ reparte los
suyos entre las páginas $1$ y $3$. Los valores propios de $\mathbf{P}$ son $1$,
$-\tfrac23$ y $0$, por lo que la iteración de la potencia desde cualquier
distribución inicial converge a una tasa de $2/3$ por paso.

<!--en:4dedcb62-->
De hecho, *toda* matriz estocástica por columnas tiene $1$ como valor propio de
mayor módulo. En primer lugar, como cada columna suma $1$, se cumple
$\mathbf{1}^\top\mathbf{P}=\mathbf{1}^\top$, lo que significa que $1$ es un
valor propio de $\mathbf{P}^\top$ y, por tanto, también de $\mathbf{P}$ (una
matriz y su transpuesta comparten el mismo polinomio característico, ya que
$\det\mathbf{X}^\top=\det\mathbf{X}$). En segundo lugar, al aplicar el teorema
de Gershgorin a $\mathbf{P}^\top$, cuyas filas son las columnas de
$\mathbf{P}$, cada valor propio queda dentro de un disco con centro
$p_{ii}\ge 0$ y radio $1-p_{ii}$; todos esos discos están contenidos en el
disco unitario.

<!--en:5a014a71-->
Sin embargo, la web real es más compleja que nuestro ejemplo de tres páginas:
contiene ciclos de enlaces y grupos aislados de páginas de los que un navegante
no puede escapar. La matriz reparada $\mathbf{P}$ puede dejar entonces de ser
irreducible o tener varios valores propios de módulo $1$. Por ejemplo, un ciclo
simple de cuatro páginas tiene valores propios $\pm 1$ y $\pm i$, por lo que la
iteración de la potencia sin amortiguamiento nunca se estabiliza en él
(ejercicio :exref:`ex_mdl-eigendecomposition-pagerank-damping`). PageRank
resuelve ambos problemas a la vez iterando la matriz *amortiguada*

<!--en:59a39ac2-->
que describe a un navegante que sigue un enlace aleatorio con probabilidad
$0.85$ y se teletransporta a una página elegida uniformemente al azar con
probabilidad $0.15$. Como todos los elementos de $\mathbf{G}$ son estrictamente
positivos, el teorema de Perron-Frobenius se aplica por construcción. Mejor
aún, :citet:`Haveliwala.Kamvar.2003` demuestran que
$|\lambda_2(\mathbf{G})|\le\alpha$, de modo que el error de la iteración de la
potencia se reduce al menos por un factor de $0.85$ en cada paso, sin importar
cuán enredado sea el grafo de enlaces. Esa sola cota hizo viable PageRank a
escala web: cincuenta barridos reducen el error en más de un factor de $3000$
($0.85^{50}\approx 3\times 10^{-4}$), independientemente de cuántos miles de
millones de páginas contenga el grafo.

<!--en:3df2dfa3-->
A escala web, $\mathbf{P}$ se almacena en formato disperso con un elemento por
enlace, y la matriz densa $\mathbf{G}$ nunca se construye de forma explícita.
Para cualquier vector de probabilidad $\mathbf{p}$ (donde
$\mathbf{1}^\top\mathbf{p}=1$), podemos evaluar
$\mathbf{G}\mathbf{p}=\alpha\mathbf{P}\mathbf{p}+(1-\alpha)\tfrac1n\mathbf{1}$
con un único producto matriz-vector disperso más un desplazamiento constante.
La reparación de los callejones sin salida para las páginas sin enlaces
salientes es un término de rango uno que se trata de la misma manera.

<!--en:e6957210-->
## Iteración y estabilidad

<!--en:833db468-->
### El radio espectral

<!--en:bb43f978-->
La iteración de la potencia destacó un único número: el mayor módulo de los
valores propios. Ese número se denomina *radio espectral*,
$\rho(\mathbf{A})=\max_i|\lambda_i|$, y rige la tasa de crecimiento a largo
plazo de las potencias de una única matriz fija. La fórmula de Gelfand lo
precisa: para toda matriz cuadrada $\mathbf{A}$ y toda norma matricial,

<!--en:039e84e6-->
La mitad más sencilla de este enunciado,
$\rho(\mathbf{A})\le\|\mathbf{A}^k\|^{1/k}$ para todo $k\ge 1$, corresponde al
ejercicio :exref:`ex_mdl-eigendecomposition-spectral-radius-norms`.

<!--en:b72bdc5c-->
Lo que la fórmula de Gelfand *no* indica es qué ocurre en un paso $k$ fijo y
finito, y ya vimos dos matrices donde esa brecha importa. La matriz de
cizallamiento
$\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ tiene
$\rho(\mathbf{T})=1$, pero sus potencias
$\mathbf{T}^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ crecen
sin cota, de modo que $\rho\le 1$ ni siquiera mantiene acotados los iterados.
El bloque de Jordan $\mathbf{J}_2(0.99)$ tiene $\rho<1$ y acaba decayendo a
cero, pero sus potencias alcanzan una norma de $37$ antes de descender, por lo
que $\rho<1$ no descarta un gran crecimiento transitorio. ¿Cuándo controlan,
entonces, los valores propios *cada* paso y no solo el límite lejano?

<!--en:30ac121b-->
### Matrices normales

<!--en:709d24c4-->
Ambos contraejemplos, la matriz de cizallamiento y el bloque de Jordan, son
defectuosos: carecen de suficientes vectores propios para formar una base.
Pasemos directamente al extremo opuesto y consideremos las matrices que admiten
una base *ortonormal* de vectores propios. Una matriz así actúa de forma
independiente a lo largo de direcciones mutuamente perpendiculares, por lo que
sus valores propios deberían describir todo su comportamiento en cada paso.

<!--en:f288ab87-->
Una matriz real se llama *normal* si conmuta con su transpuesta,
$\mathbf{A}^\top\mathbf{A}=\mathbf{A}\mathbf{A}^\top$ (para una matriz
compleja, sustituimos la transpuesta por la transpuesta conjugada
$\mathbf{A}^*$ y exigimos $\mathbf{A}^*\mathbf{A}=\mathbf{A}\mathbf{A}^*$). Las
matrices simétricas, las matrices ortogonales y los bloques de rotación y
cambio de escala $r\mathbf{R}_\theta$ de la
:numref:`subsec_mdl-complex-rotation` son todos normales. En cambio, el ejemplo
recurrente
$\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ no es
normal:
$\mathbf{A}\mathbf{A}^\top=\left(\begin{smallmatrix}5&5\\5&10\end{smallmatrix}\right)$,
mientras que
$\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$.
Esa falta de conmutatividad explica por qué sus iterados describieron espirales
a lo largo de elipses en lugar de círculos.

<!--en:8c40641f-->
El *teorema espectral complejo* :cite:`Horn.Johnson.2012` caracteriza esta
clase por completo: una matriz es normal si y solo si posee una base ortonormal
de vectores propios sobre $\mathbb{C}$, es decir,
$\mathbf{A}=\mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ con $\mathbf{U}$
unitaria ($\mathbf{U}^*\mathbf{U}=\mathbf{I}$). La demostración sigue el mismo
argumento inductivo que el teorema espectral real de la
:numref:`subsec_mdl-spectral-theorem`.

<!--en:fc5aaf26-->
Para medir la amplificación máxima en un solo paso, denotamos por
$\|\mathbf{X}\|_2=\max_{\|\mathbf{x}\|=1}\|\mathbf{X}\mathbf{x}\|$ la *norma
espectral* de $\mathbf{X}$, es decir, el mayor factor por el que $\mathbf{X}$
puede estirar un vector. Como un cambio de base unitario conserva las
longitudes euclidianas, toda potencia de una matriz normal satisface

<!--en:da05fbcc-->
Para una matriz normal, los valores propios controlan la amplificación máxima
en cada paso $k$, no solo asintóticamente.

<!--en:f7227730-->
¿Qué ocurre cuando $\mathbf{A}$ es diagonalizable,
$\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, pero no es normal?
En ese caso la matriz de vectores propios $\mathbf{V}$ ya no es ortogonal, y la
submultiplicatividad de la norma espectral solo proporciona la cota superior

<!--en:01376cd7-->
El prefactor $\kappa_2(\mathbf{V})$ es el número de condición
(:numref:`subsec_mdl-condition-number`) de la matriz de vectores propios. Vale
$1$ cuando los vectores propios son ortogonales y crece arbitrariamente cuando
dos vectores propios apuntan casi en la misma dirección. El crecimiento
transitorio que permite tiene una causa geométrica clara: la cancelación.
Cuando los vectores propios son casi paralelos, un vector unitario ordinario
solo puede expresarse como una combinación de componentes propias enormes que
casi se cancelan entre sí. Al aplicar $\mathbf{A}$ repetidamente, esas
componentes decaen a ritmos distintos, la delicada cancelación se deshace y la
longitud del iterado se dispara antes de que el decaimiento exponencial común
acabe imponiéndose.

<!--en:dd19c715-->
### Crecimiento transitorio

<!--en:ae2ff35d-->
La matriz más sencilla que presenta este crecimiento transitorio es la matriz
triangular superior de $2\times 2$

<!--en:ece013d5-->
Sus valores propios son los elementos diagonales $0.9$ y $0.8$. Ambos están
bien dentro del círculo unitario y, como son distintos, $\mathbf{M}$ es
diagonalizable. Calculemos a mano sus vectores propios y desarrollemos en ellos
el vector unitario $\mathbf{e}_2=(0,1)$. Para $\lambda=0.9$, la segunda fila de
$\mathbf{M}-0.9\mathbf{I}$ da $-0.1v_2=0$, de donde $\mathbf{v}_1=(1,0)$. Para
$\lambda=0.8$, la primera fila de $\mathbf{M}-0.8\mathbf{I}$ da
$0.1v_1+4v_2=0$, de donde $\mathbf{v}_2=(-40,1)$. Observemos lo próximas que
están estas dos direcciones: el ángulo entre ellas es de solo
$\arctan(1/40)\approx 1.4^\circ$. Al expresar $\mathbf{e}_2$ en esta base casi
paralela obtenemos $\mathbf{e}_2=40\mathbf{v}_1+\mathbf{v}_2$, y al aplicar el
desarrollo de potencias en vectores propios
(:numref:`subsec_mdl-diagonalization`) resulta

<!--en:8a4b4d40-->
En $k=0$, un vector de longitud $1$ se forma como la diferencia de dos
componentes propias de longitud cercana a $40$. Ambas componentes decaen en
cada paso, pero como $0.8^k$ disminuye más rápido que $0.9^k$, su cancelación
se deshace y la suma crece al principio. La primera coordenada
$40(0.9^k-0.8^k)$ alcanza su máximo donde se anula su derivada respecto a $k$,
es decir, donde $(9/8)^k=\ln 0.8/\ln 0.9$, lo que ocurre en $k\approx 6.4$ con
un valor cercano a $10.8$. La :numref:`fig_mdl-la-transient-cancel` ilustra las
dos componentes en $k=0$ y en $k=6$. Como comparación, la cota general de la
:eqref:`eq_mdl-nonnormal-power-bound` con vectores propios unitarios tiene
$\kappa_2(\mathbf{V})=80$ y predice
$\|\mathbf{M}^6\|_2\le 80\cdot 0.9^6\approx 42.5$. La cota se cumple, aunque es
conservadora por un factor de cuatro respecto al máximo real de $10.8$.

<!--en:6a84b1a9-->
![Crecimiento de $\mathbf M^k\mathbf e_2$ antes del decaimiento. Izquierda: en $k=0$, el vector unitario $\mathbf e_2$ es la diferencia de dos componentes propias de longitud cercana a 40 que casi se cancelan. Derecha: seis pasos después, ambas componentes han decaído por $0.9^6$ y $0.8^6$, lo que rompe la cancelación y produce un vector más de diez veces más largo. El eje vertical está estirado unas 30 veces; dibujados a escala, $\mathbf v_1$ y $\mathbf v_2$ solo forman un ángulo de $1.4^\circ$.](../img/mdl-la-transient-cancel.svg)

<!--en:1e27a491-->
Comprobemos este cálculo numéricamente y comparemos $\mathbf{M}$ con la matriz
diagonal $\boldsymbol{\Lambda}=\operatorname{diag}(0.9,0.8)$, que tiene
exactamente los mismos valores propios pero es normal.

<!--en:aadf0122-->
Expresado en los vectores propios unitarios, $\mathbf{e}_2$ tiene dos
coeficientes de magnitud cercana a $40$, lo que coincide con las longitudes de
$40\mathbf{v}_1$ y $\mathbf{v}_2$. La norma espectral $\|\mathbf{M}^k\|_2$ sube
hasta $10.8$ en $k=6$, mientras que $\|\boldsymbol{\Lambda}^k\|_2$ nunca supera
su valor inicial de $1$. Aunque ambas matrices comparten los mismos valores
propios, la matriz normal contrae desde el primer paso, mientras que la matriz
no normal crece más de diez veces antes de decaer. El panel izquierdo de la
:numref:`fig_mdl-la-transient-growth` representa ambas trayectorias en escala
logarítmica; pasado el máximo, las dos curvas acaban descendiendo con la misma
pendiente $\log 0.9$, tal como garantiza la fórmula de Gelfand.

<!--en:9b516838-->
![Izquierda: $\|\mathbf M^k\|_2$ y $\|\boldsymbol\Lambda^k\|_2$ para los mismos valores propios 0.9 y 0.8; $\mathbf M$ sube hasta 10.8 en $k=6$ antes de que ambas curvas decaigan con pendiente $\log 0.9$. Derecha: los $\varepsilon$-pseudoespectros para $\varepsilon=0.05,0.1,0.2,0.4$; alrededor de la matriz normal $\boldsymbol\Lambda$ son discos de radio $\varepsilon$, mientras que alrededor de $\mathbf M$ sobresalen mucho más allá del círculo unitario.](../img/mdl-la-transient-growth.svg)

<!--en:25473ad4-->
### Pseudoespectros

<!--en:57f5db21-->
Esta subsección añade una herramienta de diagnóstico de la no normalidad más
que un fenómeno nuevo, y puede omitirse en una primera lectura. Además del
crecimiento transitorio, un segundo síntoma de la no normalidad es la extrema
sensibilidad de los valores propios ante pequeñas perturbaciones. Para hacer
visible esa sensibilidad, el *$\varepsilon$-pseudoespectro* reúne todo número
complejo que pasa a ser valor propio de $\mathbf{A}+\mathbf{E}$ para alguna
perturbación $\mathbf{E}$ de norma espectral como máximo $\varepsilon$.
Afortunadamente, el mismo conjunto puede calcularse directamente a partir de la
*resolvente* $(z\mathbf{I}-\mathbf{A})^{-1}$:

<!--en:dd534921-->
donde la norma de la resolvente se considera infinita en los valores propios de
$\mathbf{A}$. Demostrar la equivalencia entre estas dos descripciones es el
ejercicio :exref:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`.
Para una matriz normal, la norma de la resolvente en $z$ es el inverso de la
distancia de $z$ al valor propio más cercano, de modo que
$\Lambda_\varepsilon(\mathbf{A})$ es la unión de los discos de radio
$\varepsilon$ centrados en los valores propios. Para una matriz no normal como
$\mathbf{M}$, la norma de la resolvente puede ser mucho mayor, como podemos
comprobar en $z=1$, sobre la circunferencia unitaria.

<!--en:d13b722a-->
Para $\boldsymbol{\Lambda}$, la norma de la resolvente es $10$, el inverso de
la distancia $0.1$ entre $1$ y el valor propio $0.9$. Para $\mathbf{M}$ salta a
$200.3$: una pequeña perturbación de tamaño $1/200.3\approx 0.005$ ya lleva un
valor propio de $\mathbf{M}$ a la circunferencia unitaria, mientras que
$\boldsymbol{\Lambda}$ requiere una perturbación veinte veces mayor, de tamaño
$0.1$ (panel derecho de la :numref:`fig_mdl-la-transient-growth`). Como el
redondeo en punto flotante actúa como una pequeña perturbación sobre los
elementos de la matriz, los valores propios calculados numéricamente de una
matriz fuertemente no normal pueden resultar sorprendentemente inexactos. La
:numref:`sec_mdl-linear-algebra-further-reading` profundiza en esta idea
mediante el teorema matricial de Kreiss.

<!--en:430b18b7-->
### Productos de matrices jacobianas

<!--en:0f25ecc4-->
Hasta ahora hemos multiplicado un vector repetidamente por la *misma* matriz.
Las redes neuronales recurrentes (:numref:`sec_bptt`) rompen incluso ese
supuesto. Una capa recurrente actualiza su estado oculto mediante
$\mathbf{h}_t=\phi(\mathbf{W}\mathbf{h}_{t-1}+\cdots)$, con la misma matriz de
pesos $\mathbf{W}$ en cada paso, pero la retropropagación a través del tiempo
multiplica el gradiente por la secuencia de matrices jacobianas de cada paso
$\mathbf{D}_t=\partial\mathbf{h}_t/\partial\mathbf{h}_{t-1}$:

<!--en:374b355b-->
Como la no linealidad $\phi$ se evalúa en un estado oculto distinto en cada
paso temporal, las matrices jacobianas $\mathbf{D}_1,\ldots,\mathbf{D}_T$ son
matrices diferentes, y la teoría de las potencias de una sola matriz deja de
aplicarse.

<!--en:959ff8d5-->
De hecho, los radios espectrales de los factores individuales no dicen nada
sobre su producto. Consideremos las dos matrices de $2\times 2$

<!--en:c04b4aa4-->
Tanto $\mathbf{D}_1$ como $\mathbf{D}_2$ son nilpotentes con $\rho=0$, de modo
que toda potencia de cualquiera de las dos se anula ya en el segundo paso. Sin
embargo, su producto tiene $\rho=4$: $\mathbf{D}_1$ copia la segunda coordenada
en la primera y la duplica, y $\mathbf{D}_2$ la devuelve a la segunda y la
vuelve a duplicar.

<!--en:a8f2515a-->
Conviene, por tanto, distinguir bien tres magnitudes al estudiar
transformaciones lineales iteradas. El *radio espectral* da la tasa asintótica
de crecimiento de las potencias de una matriz fija. La *norma espectral* acota
cualquier producto finito de matrices cambiantes, porque la submultiplicatividad
implica $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2\le\prod_t\|\mathbf{D}_t\|_2$ (en
el ejemplo anterior, $4\le 2\cdot 2$). Por último, el *exponente de Lyapunov
máximo*

<!--en:f2ae87c8-->
mide la tasa media de crecimiento logarítmico por paso a lo largo de un
producto largo de matrices cambiantes. Cuando los factores son matrices
aleatorias independientes e idénticamente distribuidas, este límite existe con
probabilidad uno bajo condiciones suaves :cite:`Furstenberg.Kesten.1960`.

<!--en:fbe5d67d-->
Cuando un gradiente se propaga hacia atrás a través de una secuencia de
matrices jacobianas con $\mu>0$, crece exponencialmente y explota; cuando
$\mu<0$, se reduce exponencialmente y se desvanece
:cite:`bengio1994learning,Pascanu.Mikolov.Bengio.2013`. Los remedios habituales
en aprendizaje profundo actúan sobre las normas y las matrices jacobianas, más
que sobre los valores propios. La inicialización ortogonal
:cite:`Saxe.McClelland.Ganguli.2014` elige una matriz de pesos ortogonal para
que una recurrencia lineal conserve la longitud euclidiana de todo vector en
cada paso, una garantía mucho más fuerte que $\rho=1$. El recorte de gradientes
limita directamente la norma del gradiente tras la retropropagación. Las
arquitecturas con puertas, como las LSTM y las GRU, modifican las propias
matrices jacobianas y crean caminos a lo largo de los cuales determinadas
direcciones pasan con factores cercanos a $1$
(:numref:`subsec_bptt-gradient-pathologies`).

<!--en:3f1f985e-->
### Matrices aleatorias en la inicialización

<!--en:8c5e8c7e-->
¿Qué tamaño tienen el radio espectral y la norma espectral de las matrices de
pesos aleatorias de una red neuronal recién inicializada? Consideremos una
matriz $\mathbf{A}$ de $n\times n$ con elementos gaussianos estándar
independientes, conocida como el *ensamble de Ginibre* real
:cite:`Ginibre.1965`. Cuando $n\to\infty$, los valores propios reescalados por
$1/\sqrt{n}$ se distribuyen uniformemente sobre el disco unitario en el plano
complejo. Esta es la *ley circular*, que :citet:`Tao.Vu.2010` demostraron en
general para elementos independientes e idénticamente distribuidos de media $0$
y varianza $1$. La ley circular indica dónde se concentran casi todos
los valores propios, aunque por sí sola no descarta algunos valores atípicos
aislados. Un teorema distinto establece que ningún valor atípico escapa del
círculo unitario, de modo que $\rho(\mathbf{A})/\sqrt{n}\to 1$ con probabilidad
uno :cite:`Geman.1986`.

<!--en:7a366850-->
La norma espectral se comporta de forma muy distinta:
$\|\mathbf{A}\|_2/\sqrt{n}\to 2$ :cite:`Yin.Bai.Krishnaiah.1988`. Se trata de
un caso particular de la ley de Marchenko-Pastur
(:numref:`subsec_mdl-sample-covariance-mp`) con relación de aspecto $c=1$: el
mayor valor propio de $\tfrac1n\mathbf{A}^\top\mathbf{A}$ converge al borde
superior $(1+\sqrt{c})^2=4$, y $\|\mathbf{A}\|_2^2$ es $n$ veces ese valor
propio. Incluso con $n=1000$, una sola realización aleatoria queda muy cerca de
ambos límites asintóticos.

<!--en:aac88fc8-->
Para $n$ grande, el radio espectral queda a un pequeño porcentaje de
$\sqrt{n}$, mientras que el mayor estiramiento se sitúa cerca de $2\sqrt{n}$:
una matriz gaussiana aleatoria estira ciertos vectores el doble de lo que sus
valores propios harían esperar. Los esquemas estándar de inicialización dividen
los pesos aleatorios por $\sqrt{\textrm{fan-in}}$ por un motivo completamente
distinto. Con elementos de varianza $1/n$, obtenemos
$\mathbb{E}\|\mathbf{A}\mathbf{x}\|^2=\|\mathbf{x}\|^2$ para todo vector fijo
$\mathbf{x}$, de modo que las longitudes al cuadrado se conservan en promedio.
Tener un radio espectral cercano a $1$ es solo un efecto secundario y, como
mostró la :numref:`subsec_mdl-jacobian-products`, no controla un producto de
matrices distintas. Sorprendentemente, un producto largo de matrices
independientes con esta misma escala *encoge* un vector típico y produce
$\mu<0$, aunque cada factor individual conserve la longitud al cuadrado en
promedio. La razón es la concavidad del logaritmo: para un vector unitario
$\mathbf{x}$, la esperanza de $\log\|\mathbf{A}\mathbf{x}\|^2$ es estrictamente
menor que el logaritmo de la esperanza de $\|\mathbf{A}\mathbf{x}\|^2$ (que es
$\log 1 = 0$), y son los logaritmos los que se suman a lo largo de un producto
profundo (ejercicio :exref:`ex_mdl-eigendecomposition-lyapunov-random-products`).

<!--en:167805fb-->
Tanto la matriz no normal $\mathbf{M}$ como la matriz gaussiana aleatoria
apuntan a la misma conclusión: los valores propios dicen poco sobre cuánto
estira una matriz los vectores en un número finito de pasos y, para matrices
rectangulares, ni siquiera existen. Para medir el estiramiento directamente, en
matrices de cualquier forma, pasamos a continuación a los valores singulares de
la :numref:`sec_mdl-svd-low-rank`.

<!--en:30ac03ff-->
## Resumen

<!--en:3e86da7d-->
Incluso sin factorizar una matriz, los discos de Gershgorin ubican sus valores
propios directamente a partir de sus elementos, y la iteración de la potencia
extrae el par propio dominante a la tasa geométrica $|\lambda_2/\lambda_1|$,
que es el mecanismo en que se basa PageRank. El radio espectral
$\rho(\mathbf{A})$ rige la tasa a largo plazo de las potencias de una sola
matriz fija y nada más: una matriz no normal puede crecer de forma drástica
antes de decaer, y los valores propios de los factores individuales no revelan
nada sobre un producto de matrices cambiantes. Para productos de aplicaciones
cambiantes, la norma espectral acota los pasos finitos y el exponente de
Lyapunov máximo proporciona la tasa media a largo plazo. Una matriz gaussiana
aleatoria de $n\times n$ en la inicialización pone de manifiesto la brecha
entre los valores propios y el estiramiento: su radio espectral es cercano a
$\sqrt{n}$, mientras que su norma espectral es cercana a $2\sqrt{n}$.

<!--en:2294243a-->
## Ejercicios

<!--en:360736b9-->
1. **Radio espectral y normas.** El radio espectral acota inferiormente toda
   potencia de una matriz y, en el caso de las matrices normales, también la
   acota superiormente.
    1. Demuestre que $\rho(\mathbf{A})\le\|\mathbf{A}^k\|_2^{1/k}$ para toda
       matriz cuadrada $\mathbf{A}$ y todo $k\ge1$.
    1. La cadena de igualdades de la :eqref:`eq_mdl-normal-power-norm` utiliza
       dos hechos sin demostración. Demuestre que
       $\|\mathbf{U}\mathbf{X}\mathbf{U}^*\|_2=\|\mathbf{X}\|_2$ para toda
       matriz unitaria $\mathbf{U}$ y toda matriz cuadrada $\mathbf{X}$, y que
       la norma espectral de una matriz diagonal es el mayor módulo de sus
       elementos diagonales.
    1. Demuestre que el recíproco de la :eqref:`eq_mdl-normal-power-norm` no se
       cumple: encuentre una matriz de $3\times3$ que no sea normal pero que
       satisfaga $\|\mathbf{A}^k\|_2=\rho(\mathbf{A})^k$ para todo $k\ge1$.
    1. Dado un $t>0$, construya una matriz diagonalizable de $2\times2$ con
       radio espectral $1/2$ y $\|\mathbf{A}\|_2>t$.
   :exlabel:`ex_mdl-eigendecomposition-spectral-radius-norms`

<!--en:97b33b61-->
1. [code] **Tasas de la iteración de la potencia.** Sea $\mathbf{S}$ la matriz
   de la :numref:`fig_mdl-la-power-iter`.
    1. Según la :eqref:`eq_mdl-power-iter`, la desalineación entre el iterado y
       $\mathbf{v}_1$ decae a la tasa $|\lambda_2/\lambda_1|=1/3$. ¿Cuántas
       iteraciones se necesitan para reducirla en un factor de $100$?
    1. Sea $\mathbf{A}$ una matriz simétrica con vector propio unitario
       $\mathbf{v}_1$ asociado a $\lambda_1$, y sea
       $\mathbf{x}=\mathbf{v}_1+\delta\mathbf{u}$ para un vector unitario
       $\mathbf{u}$ ortogonal a $\mathbf{v}_1$. Demuestre que el cociente de
       Rayleigh de la :numref:`subsec_mdl-rayleigh` satisface
       $R(\mathbf{x})-\lambda_1=O(\delta^2)$, sin término lineal en $\delta$.
       ¿A qué tasa se aproxima entonces a $\lambda_1$ el cociente de Rayleigh
       de los iterados de la potencia? ¿En qué parte del argumento se utiliza
       que $\mathbf A$ es simétrica?
    1. Repita el experimento de la :numref:`fig_mdl-la-power-iter` para
       $\left(\begin{smallmatrix}1&0.1\\0.1&1\end{smallmatrix}\right)$, que
       tiene los mismos vectores propios que $\mathbf S$ y los valores propios
       1.1 y 0.9, partiendo de un vector inicial aleatorio. Represente
       gráficamente el seno del ángulo respecto a $\mathbf v_1$ y el error del
       cociente de Rayleigh en escala logarítmica durante 30 pasos. Prediga
       ambas pendientes y el número de pasos que necesita cada error para
       reducirse en un factor de 100, y explique por qué esta matriz converge
       mucho más lentamente que $\mathbf S$.
   :exlabel:`ex_mdl-eigendecomposition-power-iteration-rates`

<!--en:0a32180b-->
1. [code] **Pseudoespectros y crecimiento transitorio.** ● Sea $\mathbf{M}$ la
   matriz no normal de la :eqref:`eq_mdl-nonnormal-example` y
   $\boldsymbol\Lambda=\operatorname{diag}(0.9,0.8)$ la matriz normal con los
   mismos valores propios, como en la :numref:`subsec_mdl-transient-growth`.
    1. Demuestre la igualdad de los dos conjuntos de la
       :eqref:`eq_mdl-pseudospectrum`. Primero demuestre que
       $\|(z\mathbf I-\mathbf A)^{-1}\|_2=1/\sigma_{\min}(z\mathbf I-\mathbf A)$,
       donde $\sigma_{\min}(\mathbf X)=\min_{\|\mathbf x\|=1}\|\mathbf X\mathbf x\|$.
       Para una inclusión, tome vectores unitarios $\mathbf u$ y $\mathbf v$
       tales que $(z\mathbf{I}-\mathbf{A})\mathbf{v}=\sigma\mathbf{u}$, con
       $\sigma=\sigma_{\min}(z\mathbf I-\mathbf A)$, y demuestre que $z$ es un
       valor propio de $\mathbf{A}+\sigma\mathbf{u}\mathbf{v}^*$. Para la otra,
       aplique $(z\mathbf I-\mathbf A)\mathbf x=\mathbf E\mathbf x$ a un vector
       propio $\mathbf x$ de $\mathbf A+\mathbf E$. A partir de las normas de
       la resolvente mostradas en la :numref:`subsec_mdl-pseudospectra`, ¿qué
       tamaño debe tener una perturbación para que $z=1$ sea un valor propio de
       una versión perturbada de $\mathbf{M}$, y qué tamaño necesita en el caso
       de $\boldsymbol\Lambda$?
    1. Suponga que $\|\mathbf{A}^k\|_2\le K_0$ para todo $k\ge0$. Demuestre que
       para $|z|>1$ la serie $\sum_{k\ge0}\mathbf{A}^k/z^{k+1}$ converge a
       $(z\mathbf{I}-\mathbf{A})^{-1}$, y concluya que

       $$
       \sup_{k\ge0}\|\mathbf{A}^k\|_2\;\ge\;K(\mathbf{A})=\sup_{|z|>1}\,(|z|-1)\,\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2 .
       $$

       La cantidad $K(\mathbf{A})$ se denomina constante de Kreiss. Reformule
       la cota en función de los pseudoespectros: si
       $\Lambda_\varepsilon(\mathbf{A})$ contiene un punto a distancia $\delta$
       fuera del círculo unitario, ¿qué tamaño mínimo debe alcanzar alguna
       potencia de $\mathbf{A}$?
    1. Evalúe $K(\mathbf{M})$ numéricamente en una cuadrícula de puntos $z$ con
       $|z|>1$, y compárelo con el mayor valor de $\|\mathbf{M}^k\|_2$ obtenido
       en la :numref:`subsec_mdl-transient-growth`. Calcule
       $K(\boldsymbol\Lambda)$ a mano.
   :exlabel:`ex_mdl-eigendecomposition-pseudospectra-transient-growth`

<!--en:3196912e-->
1. [code] **Amortiguamiento en PageRank.** ● Sea $\mathbf{P}$ una matriz
   estocástica por columnas de $n\times n$ y sea
   $\mathbf{G}=\alpha\mathbf{P}+(1-\alpha)\tfrac1n\mathbf{1}\mathbf{1}^\top$
   con $0<\alpha<1$ la matriz amortiguada de la :numref:`subsec_mdl-pagerank`.
    1. Sea $\mathbf{P}\mathbf{x}=\lambda\mathbf{x}$. Demuestre que
       $\mathbf{1}^\top\mathbf{x}=0$ siempre que $\lambda\neq1$, y que
       $\mathbf{G}\mathbf{x}=\alpha\lambda\mathbf{x}$ siempre que
       $\mathbf{1}^\top\mathbf{x}=0$.
    1. El valor propio $1$ de $\mathbf{P}$ puede estar repetido, como ocurre
       cuando los enlaces se dividen en grupos desconectados. Puede utilizar
       que toda matriz estocástica por columnas $\mathbf P$ tiene un vector
       propio no negativo para el valor propio 1 (una distribución
       estacionaria). Demuestre que los vectores $\mathbf{x}$ de este espacio
       propio con $\mathbf{1}^\top\mathbf{x}=0$ forman un subespacio de
       dimensión una unidad menor que la del espacio propio. Concluya que,
       cuando $\mathbf{P}$ es diagonalizable, los valores propios de
       $\mathbf{G}$ son $1$ y
       $\alpha\lambda_2(\mathbf{P}),\ldots,\alpha\lambda_n(\mathbf{P})$, lo que
       proporciona la cota $|\lambda_2(\mathbf{G})|\le\alpha$ de
       :citet:`Haveliwala.Kamvar.2003`.
    1. Cuatro páginas se enlazan en un ciclo, $1\to2\to3\to4\to1$. Halle los
       valores propios de su matriz de enlaces $\mathbf{P}$. ¿Por qué la
       iteración de la potencia sin amortiguamiento iniciada en la página $1$
       no converge nunca?
    1. Con $\alpha=0.85$ y el ciclo de (c), ejecute la iteración de la potencia
       sobre $\mathbf{G}$ partiendo de la página $1$, y cuente las iteraciones
       hasta que la distancia $\ell_1$ a la distribución estacionaria caiga por
       debajo de $10^{-8}$. Compare el resultado con la predicción
       $0.85^k\le10^{-8}$ de (b).
    1. Compruebe numéricamente en el ejemplo de tres páginas de la
       :numref:`subsec_mdl-pagerank` que los valores propios de $\mathbf G$ son
       $\alpha$ veces los de $\mathbf P$, salvo el valor propio 1, y que la
       distribución estacionaria pasa de $(0.3,0.4,0.3)$ a aproximadamente
       $(0.303,0.394,0.303)$. ¿Por qué el amortiguamiento la desplaza hacia la
       distribución uniforme?
   :exlabel:`ex_mdl-eigendecomposition-pagerank-damping`

<!--en:693ae722-->
1. [code] **Exponentes de Lyapunov de productos aleatorios.** ●● Sean
   $\mathbf{D}_1,\mathbf{D}_2,\ldots$ matrices independientes de $n\times n$
   con elementos independientes $\mathcal{N}(0,1/n)$ (un modelo lineal de las
   matrices jacobianas de una red profunda con inicialización según el número
   de entradas por unidad), y sea $\mathbf{x}_0$ un vector unitario. Según la
   :numref:`subsec_mdl-random-matrices`, cada factor tiene un radio espectral
   cercano a $1$ cuando $n$ es grande. La
   :numref:`subsec_mdl-jacobian-products` resume el crecimiento del producto
   mediante su exponente de Lyapunov máximo

   $$
   \mu=\lim_{T\to\infty}\frac1T\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|,
   $$

   que existe con probabilidad uno según el teorema de Furstenberg y Kesten.
    1. Demuestre que $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2=\|\mathbf{x}\|^2$
       para todo $\mathbf{x}$ fijo, de modo que este cambio de escala conserva
       las normas al cuadrado en promedio.
    1. Sean $\mathbf{u}_0=\mathbf{x}_0$ y
       $\mathbf{u}_t=\mathbf{x}_t/\|\mathbf{x}_t\|$ para los iterados
       $\mathbf{x}_t=\mathbf{D}_t\cdots\mathbf{D}_1\mathbf{x}_0$. Dadas
       $\mathbf{D}_1,\ldots,\mathbf{D}_{t-1}$, ¿cuál es la distribución de
       $n\|\mathbf{D}_t\mathbf{u}_{t-1}\|^2$? Utilice la respuesta para
       escribir $\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ como suma
       de términos independientes. A partir de
       $\mathbb{E}\log\chi^2_n=\psi(n/2)+\log2$, donde $\psi$ es la función
       digamma, deduzca la forma cerrada de :citet:`Cohen.Newman.1984`

       $$
       \mu=\tfrac12\bigl(\psi(n/2)+\log2-\log n\bigr).
       $$

    1. Demuestre que $\mu<0$ para todo $n$, aunque se cumpla (a). Evalúe $\mu$
       en forma cerrada para $n=1$ mediante
       $\psi(1/2)=-\gamma_{\textrm{E}}-2\log2$, donde
       $\gamma_{\textrm{E}}\approx0.5772$ es la constante de Euler. A partir de
       $\psi(x)=\log x-\tfrac1{2x}+O(x^{-2})$, demuestre que
       $\mu\approx-1/(2n)$ cuando $n$ es grande.
    1. Simule $T=10^4$ pasos con renormalización para $n\in\{1,2,5,50\}$, y
       compare el exponente medido con (b) y con los logaritmos del radio
       espectral y del mayor valor singular de los factores individuales. ¿En
       qué factor se reduce una entrada típica en una red lineal de anchura
       $50$ y profundidad $100$ con esta inicialización? ¿Qué indica la
       comparación sobre las tres magnitudes de la
       :numref:`subsec_mdl-jacobian-products`?
   :exlabel:`ex_mdl-eigendecomposition-lyapunov-random-products`

<!--en:fb71d175-->
[Discusiones](https://d2l.discourse.group/t/36876)

<!--en:6a644630-->
Espectros en la práctica<br>**Discos de Gershgorin · iteración de la potencia y PageRank · crecimiento transitorio no normal · productos de jacobianas · matrices aleatorias**

<!--en:363792c5-->
::: {.slide title="Matrices de mil millones de filas y valores propios engañosos"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:02f75663-->
- **La escala impide factorizar en $O(n^3)$:** A escala de la web o de los LLM, solo los productos matriz-vector $\mathbf{A}\mathbf{v}$ son asequibles.

<!--en:faea6a4b-->
- **Crecimiento transitorio en pasos finitos:** Aun cuando todos los $|\lambda_i| < 1$, las potencias no normales $\|\mathbf{M}^k\|_2$ pueden multiplicarse por diez antes de decaer.

<!--en:5518b10c-->
- **Matrices jacobianas cambiantes en BPTT:** La retropropagación recurrente multiplica $T$ matrices distintas $\mathbf{D}_1^\top\cdots\mathbf{D}_T^\top$, donde los valores propios individuales no garantizan nada.

<!--en:75657658-->
::: {.slide title="Discos de Gershgorin: acotar valores propios desde los elementos"}

<!--en:f76e120b-->
[Localización de valores propios]{.kicker}

<!--en:debe8bad-->
- **Discos de suma por filas:** Para cada fila $i$ de $\mathbf{A}$, definir el disco $\mathcal{D}_i$ con centro $a_{ii}$ y radio $r_i = \sum_{j \neq i} |a_{ij}|$.

<!--en:3b253ada-->
- **Demostración en tres líneas:** Si $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ y $|v_i| = \max_j |v_j| > 0$, la fila $i$ da $(\lambda - a_{ii})v_i = \sum_{j \neq i} a_{ij}v_j$, por lo que:
  $$|\lambda - a_{ii}| \le \sum_{j \neq i} |a_{ij}|\,\frac{|v_j|}{|v_i|} \le r_i$$

<!--en:4068d52a-->
- **Componentes conexas y dominancia diagonal:** Una unión disjunta de $m$ discos encierra $m$ valores propios; si $a_{ii} > r_i$ para todo $i$, entonces $0 \notin \bigcup_i \mathcal{D}_i$, luego $\mathbf{A}$ es invertible (y definida positiva si es simétrica).

<!--en:6b25c62d-->
::: {.slide title="Verificación de los discos de Gershgorin en una matriz de 3×3"}

<!--en:f76e120b-2-->
[Localización de valores propios]{.kicker}

<!--en:2d7278cd-->
Para $\mathbf{A} = \left(\begin{smallmatrix}4&1&0\\-1&4&0.5\\0.5&0&1\end{smallmatrix}\right)$, los dos discos solapados en torno a $4$ encierran el par complejo $3.99 \pm 0.96i$, mientras que el disco aislado en torno a $1$ encierra $1.03$:

<!--en:21d294f6-->
**Cota casi ajustada:** Los valores propios complejos están a distancia $0.96$ del centro $4$, casi rozando la frontera de radio $1$ del primer disco.

<!--en:94379014-->
::: {.slide title="La iteración de la potencia extrae el par propio dominante"}

<!--en:69eb0e75-->
[Cálculo de valores propios a escala]{.kicker}

<!--en:6d55e295-->
- **Multiplicación y normalización repetidas:** Cuando $|\lambda_1| > |\lambda_2| \ge \cdots \ge |\lambda_n|$ y $\mathbf{v}_0 = \sum_i c_i\mathbf{v}_i$ tiene $c_1 \neq 0$, sacar factor común $\lambda_1^k$ da:
  $$\mathbf{A}^k\mathbf{v}_0 = \lambda_1^k\Bigl(c_1\mathbf{v}_1 + \sum_{i \ge 2} c_i\Bigl(\frac{\lambda_i}{\lambda_1}\Bigr)^k \mathbf{v}_i\Bigr)$$

<!--en:905f40ba-->
- **Tasa lineal de dirección ($|\lambda_2/\lambda_1|^k$):** Normalizar $\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|$ alinea $\mathbf{v}_k$ con $\mathbf{v}_1$ a tasa geométrica $|\lambda_2/\lambda_1|$ ($1/3$ por paso en $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$).

<!--en:9d267347-->
- **Tasa cuadrática de Rayleigh ($|\lambda_2/\lambda_1|^{2k}$):** Para una matriz $\mathbf{A}$ simétrica, los vectores propios ortogonales hacen que un error angular de $\delta$ desplace $R(\mathbf{v}_k)$ solo en $O(\delta^2)$ ($1/9$ por paso en $\mathbf{S}$).

<!--en:d9168e09-->
::: {.slide title="Iteración de la potencia en código y cuándo falla"}

<!--en:9a5869a5-->
[Iteración de la potencia]{.kicker}

<!--en:0617b8d9-->
En una matriz positiva de $5 \times 5$, 200 pasos de iteración de la potencia recuperan $|\lambda_1|$ con 10 decimales, mientras que las matrices con un par dominante complejo conjugado nunca estabilizan su dirección:

<!--en:2c28ae53-->
**Matrices positivas frente a gaussianas:** En $10{,}000$ realizaciones aleatorias de $5 \times 5$, las matrices positivas uniformes tienen un valor propio real estrictamente dominante el $100\%$ de las veces (razón de brecha $0.14$-$0.37$), mientras que las matrices gaussianas estándar presentan un par dominante complejo $\sim 40\%$ de las veces, lo que hace oscilar indefinidamente el cociente de normas.

<!--en:27aac536-->
::: {.slide title="PageRank y el teorema de Perron-Frobenius"}

<!--en:4c92166b-->
[Vectores propios a escala web]{.kicker}

<!--en:e579a3e5-->
- **Perron-Frobenius:** Toda matriz estrictamente positiva tiene un único valor propio real y estrictamente dominante $\lambda_1 = \rho(\mathbf{A})$ con un vector propio positivo.

<!--en:00a3ec43-->
- **Matriz de Google amortiguada ($\alpha = 0.85$):** Combinar la matriz estocástica por columnas $\mathbf{P}$ con una teletransportación uniforme $\mathbf{G} = \alpha\mathbf{P} + (1-\alpha)\tfrac{1}{n}\mathbf{1}\mathbf{1}^\top$ rompe callejones sin salida y ciclos, y acota $|\lambda_2(\mathbf{G})| \le 0.85$.

<!--en:a0b7fd87-->
- **Barrido disperso:** Evalúa $\mathbf{G}\mathbf{p} = \alpha\mathbf{P}\mathbf{p} + \tfrac{1-\alpha}{n}\mathbf{1}$ en $O(\text{edges})$.

<!--en:a9f1a7cf-->
::: {.slide title="El radio espectral solo gobierna el límite lejano"}

<!--en:9248b6ab-->
[Iteración y estabilidad]{.kicker}

<!--en:4888cdff-->
- **Fórmula de Gelfand:** $\rho(\mathbf{A}) = \max_i |\lambda_i| = \lim_{k\to\infty} \|\mathbf{A}^k\|^{1/k}$ fija únicamente la tasa asintótica para $k \to \infty$.

<!--en:235ccd88-->
- **Por qué $\rho \le 1$ falla para $k$ finito:** El cizallamiento $\mathbf{T}$ tiene $\rho = 1$ pero $\|\mathbf{T}^k\|_2 \sim k \to \infty$, y $\mathbf{J}_2(0.99)$ tiene $\rho = 0.99 < 1$ pero sube hasta $37$ en $k = 100$.

<!--en:614a4031-->
::: {.slide title="Matrices normales frente a amplificación no normal"}

<!--en:77049e3b-->
[Aplicaciones normales frente a no normales]{.kicker}

<!--en:1f9bb4bd-->
- **Normal ($\mathbf{A}^\top\mathbf{A} = \mathbf{A}\mathbf{A}^\top$):** La base unitaria de vectores propios $\mathbf{A} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^*$ garantiza $\|\mathbf{A}^k\|_2 = \rho(\mathbf{A})^k$ en cada paso $k$.

<!--en:9f12ec49-->
- **Cota no normal:** Cuando los vectores propios no son ortogonales, $\|\mathbf{A}^k\|_2 \le \kappa_2(\mathbf{V})\rho(\mathbf{A})^k$.

<!--en:35e37ed0-->
- **Ruptura de la cancelación:** Los vectores propios casi paralelos ($\kappa_2(\mathbf{V}) \gg 1$) hacen que grandes componentes que se cancelan en $k = 0$ se desacoplen para $k$ finito.

<!--en:6118cb1f-->
::: {.slide title="Crecimiento transitorio por vectores propios casi paralelos"}

<!--en:dbba610a-->
[Dinámica no normal]{.kicker}

<!--en:ee57fef8-->
- **Valores propios distintos en el disco unitario:** $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ tiene $\lambda_1 = 0.9$ y $\lambda_2 = 0.8$, con vectores propios $\mathbf{v}_1 = (1, 0)$ y $\mathbf{v}_2 = (-40, 1)$ separados solo por $1.4^\circ$.

<!--en:8e39f269-->
- **Ruptura de la cancelación:** Al escribir $\mathbf{e}_2 = (0, 1) = 40\mathbf{v}_1 + \mathbf{v}_2$ se obtiene:
  $$\mathbf{M}^k\mathbf{e}_2 = \begin{bmatrix}40(0.9^k - 0.8^k) \\ 0.8^k\end{bmatrix}$$

<!--en:47f4a7ef-->
- **Pico diez veces mayor en $k = 6$:** Como $0.8^k$ decae más rápido que $0.9^k$, la diferencia alcanza un pico de $\|\mathbf{M}^6\|_2 \approx 10.8$ antes de decaer.

<!--en:8a6d6298-->
::: {.slide title="Comparación en código entre M no normal y Λ normal"}

<!--en:dbba610a-2-->
[Dinámica no normal]{.kicker}

<!--en:5172015d-->
Aunque $\mathbf{M} = \left(\begin{smallmatrix}0.9&4\\0&0.8\end{smallmatrix}\right)$ y $\boldsymbol{\Lambda} = \operatorname{diag}(0.9, 0.8)$ comparten exactamente los mismos valores propios, $\boldsymbol{\Lambda}^k$ contrae de forma monótona desde el paso 1 mientras $\mathbf{M}^k$ amplifica diez veces:

<!--en:5b4b919d-->
::: {.slide title="Pseudoespectros y sensibilidad de los valores propios"}

<!--en:f3abd0d1-->
[Diagnóstico de la no normalidad]{.kicker}

<!--en:39d21b5e-->
- **$\varepsilon$-pseudoespectro $\Lambda_\varepsilon(\mathbf{A})$:** Conjunto de todos los $z \in \mathbb{C}$ que son valores propios de $\mathbf{A} + \mathbf{E}$ para alguna perturbación $\|\mathbf{E}\|_2 \le \varepsilon$, o equivalentemente donde la norma de la resolvente cumple:
  $$\|(z\mathbf{I} - \mathbf{A})^{-1}\|_2 \ge \frac{1}{\varepsilon}$$

<!--en:cb394462-->
- **Discos normales frente a expansión no normal:** En $z = 1$, $\|(\mathbf{I} - \boldsymbol{\Lambda})^{-1}\|_2 = 1/(1 - 0.9) = 10$, mientras que $\|(\mathbf{I} - \mathbf{M})^{-1}\|_2 = 200.3$: una pequeña perturbación de tamaño $\varepsilon \approx 0.005$ lleva un valor propio de $\mathbf{M}$ a la circunferencia unitaria.

<!--en:0c305e28-->
::: {.slide title="Productos de matrices jacobianas cambiantes en redes recurrentes"}

<!--en:6e8ced2d-->
[Retropropagación a través del tiempo]{.kicker}

<!--en:c6bc1682-->
- **Matrices jacobianas cambiantes en BPTT:** La retropropagación multiplica $T$ matrices distintas por paso: $\nabla_{\mathbf{h}_0}\mathcal{L} = \mathbf{D}_1^\top\mathbf{D}_2^\top\cdots\mathbf{D}_T^\top\nabla_{\mathbf{h}_T}\mathcal{L}$.

<!--en:51a52ce8-->
- **Radio espectral nulo, pero el producto explota:** Las matrices nilpotentes $\mathbf{D}_1 = \left(\begin{smallmatrix}0&2\\0&0\end{smallmatrix}\right)$ y $\mathbf{D}_2 = \left(\begin{smallmatrix}0&0\\2&0\end{smallmatrix}\right)$ tienen ambas $\rho = 0$, pero $\mathbf{D}_2\mathbf{D}_1 = \operatorname{diag}(0, 4)$ tiene $\rho = 4$ y explota como $4^{T/2}$.

<!--en:2a03068a-->
::: {.slide title="Tres magnitudes para transformaciones lineales iteradas"}

<!--en:b054dd38-->
[Jerarquía de estabilidad]{.kicker}

<!--en:0dd4b945-->
- **Radio espectral $\rho(\mathbf{A})$:** Tasa asintótica ($k \to \infty$) de crecimiento de las potencias de *una matriz fija*.

<!--en:f330e47e-->
- **Norma espectral $\|\mathbf{A}\|_2 = \sigma_1$:** Estiramiento máximo en 1 paso; acota productos finitos $\|\mathbf{D}_T\cdots\mathbf{D}_1\|_2 \le \prod_t \|\mathbf{D}_t\|_2$.

<!--en:362b268a-->
- **Exponente de Lyapunov máximo $\mu$:** Tasa exponencial a largo plazo $\lim_{T\to\infty}\frac{1}{T}\log\|\mathbf{D}_T\cdots\mathbf{D}_1\mathbf{x}_0\|$ de matrices cambiantes.

<!--en:5fd65042-->
::: {.slide title="Matrices de pesos aleatorias en la inicialización"}

<!--en:35911c1c-->
[Teoría de matrices aleatorias]{.kicker}

<!--en:40ce8d1d-->
- **Ley circular frente a estiramiento $2\times$:** Una matriz gaussiana de $n \times n$ tiene $\rho(\mathbf{A}) \approx \sqrt{n}$, pero un estiramiento máximo $\|\mathbf{A}\|_2 \approx 2\sqrt{n}$.

<!--en:bcc5f510-->
- **Paradoja del producto profundo ($\mu < 0$):** El cambio de escala por número de entradas por unidad $\mathcal{N}(0, 1/n)$ conserva $\mathbb{E}\|\mathbf{D}\mathbf{x}\|^2 = \|\mathbf{x}\|^2$, pero la concavidad de $\log$ hace que los productos profundos se encojan a tasa $\mu \approx -1/(2n)$.

<!--en:7f1e7b86-->
::: {.slide title="Por qué el aprendizaje profundo necesita los valores singulares"}

<!--en:fc9c4e1c-->
[Puente hacia la SVD]{.kicker}

<!--en:5718d64b-->
- **Cuatro vacíos que los valores propios no cubren:** Capas rectangulares ($m \neq n$), cizallamientos defectuosos, crecimiento transitorio no normal y la brecha de estiramiento $2\times$ en pesos gaussianos aleatorios.

<!--en:1a3806a6-->
- **La solución mediante SVD (§{sec_mdl-svd-low-rank}):** Bases ortonormales separadas de entrada ($\mathbf{V}$) y salida ($\mathbf{U}$) descomponen *toda* matriz en estiramientos no negativos $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$.

<!--en:c1b2f971-->
::: {.slide title="Repaso de conceptos: discos, iteración de la potencia y estabilidad"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:548ea2c8-->
1. **Invertibilidad por Gershgorin:** Usar los discos de Gershgorin para explicar de un vistazo por qué $\mathbf{A} = \left(\begin{smallmatrix}5&-1&1\\2&6&-1\\0&1&4\end{smallmatrix}\right)$ es necesariamente invertible sin calcular su determinante.

<!--en:492f2992-->
2. **Tasa de la iteración de la potencia:** Para una matriz simétrica $\mathbf{S}$ con valores propios $\lambda_1 = 3$ y $\lambda_2 = 1$, ¿en qué factor se reduce el error del cociente de Rayleigh $3 - R(\mathbf{v}_k)$ en cada paso de la iteración de la potencia?

<!--en:a6dbd879-->
3. **Radio espectral frente a norma:** ¿Garantiza $\rho(\mathbf{A}) \le 1$ que $\|\mathbf{A}^k\|_2$ permanezca acotada para todo $k \ge 1$? Dar un contraejemplo de $2 \times 2$.

<!--en:32f0878e-->
**Respuestas:**
**1.** Los tres discos de filas tienen centros $5, 6, 4$ y radios $2, 3, 1$; como $a_{ii} > r_i$ en cada fila, todos los discos están estrictamente en $\operatorname{Re}(z) \ge 3 > 0$, por lo que $0$ no puede ser valor propio y $\mathbf{A}$ es invertible.
**2.** El error de dirección se reduce en $|\lambda_2/\lambda_1| = 1/3$ por paso, mientras que el error del cociente de Rayleigh se reduce a la tasa cuadrática $(1/3)^2 = 1/9$ por paso.
**3.** No: la matriz de cizallamiento defectuosa $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ tiene $\rho(\mathbf{T}) = 1$, pero $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ cumple $\|\mathbf{T}^k\|_2 \sim k \to \infty$.

<!--en:00ace665-->
::: {.slide title="Resumen: espectros en la práctica"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:e125323f-->
- **Localización y extracción de valores propios:** Los discos de Gershgorin acotan el espectro en $O(n^2)$, la iteración de la potencia converge como $|\lambda_2/\lambda_1|^k$ y el amortiguamiento de PageRank acota $|\lambda_2(\mathbf{G})| \le 0.85$.

<!--en:abed2638-->
- **Estabilidad más allá de los valores propios:** Las matrices no normales crecen hasta $\kappa_2(\mathbf{V})\rho(\mathbf{A})^k$, las matrices jacobianas cambiantes de BPTT requieren normas espectrales y puertas, y las matrices gaussianas estiran por $2\sqrt{n}$.
