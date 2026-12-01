<!--en:57266ae0-->
# Descomposiciones en valores propios

<!--en:f32cc06a-->
En la :numref:`sec_mdl-linear-maps` nos preguntamos qué le hace una matriz al
espacio cuando se aplica una sola vez. Sin embargo, muchos cálculos en
aprendizaje automático aplican la misma matriz una y otra vez. Una red lineal
profunda con capas idénticas calcula $\mathbf A^{50}\mathbf x$ tras 50 capas, y
el descenso de gradiente sobre una función objetivo cuadrática multiplica el
error por la misma matriz fija en cada paso. En todos estos casos queremos saber
si la señal crece, se extingue o se estabiliza, y con qué rapidez ocurre.
Calcular explícitamente las potencias de la matriz produce los números, pero no
los explica.

<!--en:0639cfe4-->
Un paseo aleatorio (en inglés, random walk) entre dos páginas web es la versión
más pequeña de esta cuestión. Supongamos que un navegante que está en la
página 1 permanece en ella o hace clic hacia la página 2 con probabilidad $1/2$
en cada caso; desde la página 2 permanece allí con probabilidad $3/4$ y regresa a
la página 1 con probabilidad $1/4$. Sea $\mathbf p_k$ el vector con las
probabilidades de estar en cada página tras $k$ clics. Cada clic multiplica este
vector por una matriz fija,

<!--en:2c3b1c80-->
cuyas columnas recogen las probabilidades de clic desde cada página y, por
tanto, suman uno. Partiendo de la página 1 con $\mathbf p_0=(1,0)$, las primeras
distribuciones son $(0.5,0.5)$, $(0.375,0.625)$, $(0.344,0.656)$ y
$(0.336,0.664)$. Los cambios se reducen con cada clic, como si el paseo se
estabilizara en una distribución fija. ¿Dónde está el navegante tras 50 clics y
con qué rapidez converge la distribución? PageRank plantea exactamente la misma
pregunta para toda la web.

<!--en:7d044185-->
La clave consiste en reescribir el vector inicial en las coordenadas de unas
pocas direcciones especiales, los vectores propios, a lo largo de las cuales la
matriz actúa como la multiplicación por un número. En esas coordenadas, cada
componente evoluciona de forma independiente como una potencia escalar
$\lambda^k$.

<!--en:b70522ee-->
En la :numref:`sec_linear-algebra` ya vimos los vectores propios como las
direcciones que una matriz solo estira: la matriz simétrica
$\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ estira
$(1,1)$ por un factor de 3 y $(1,-1)$ por un factor de 1, y para toda matriz
simétrica teníamos $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$. Aquí
eliminamos el requisito de simetría. Aprenderemos a hallar los valores propios
de una matriz cuadrada arbitraria, veremos cuándo existe un conjunto completo de
vectores propios y qué lo sustituye cuando no existe, y luego demostraremos por
qué la simetría garantiza mucho más.

<!--en:7eca0eaa-->
Tres resultados son los que tienen mayor peso: el desarrollo en vectores propios
(:eqref:`eq_mdl-eig-power-expansion`) de $\mathbf A^k\mathbf x$, el teorema
espectral y la forma cuadrática expresada como una suma ponderada de cuadrados
(:eqref:`eq_mdl-quadform`). Quien tenga prisa puede pasar directamente de la
:numref:`subsec_mdl-diagonalization` a la :numref:`subsec_mdl-spectral-theorem`.
Dejamos dos cuestiones prácticas para la :numref:`sec_mdl-spectra-in-practice`:
cómo localizar y calcular los valores propios cuando una matriz es grande, y las
situaciones en las que los valores propios pueden resultar engañosos. A lo largo
de esta sección calculamos con NumPy, cuya función `eig` devuelve valores
propios complejos siempre que una matriz real los tiene.

<!--en:9e830aa9-->
## Valores propios y diagonalización

<!--en:bbd9d45a-->
### Vectores propios y valores propios

<!--en:3fb5db39-->
Ciertos vectores de entrada solo ven modificada su escala al aplicar $\mathbf P$,
como si la matriz fuera un único número. Al aplicar $\mathbf P$ a $(1,2)$ se
obtiene $\mathbf P(1,2)=(\tfrac12+\tfrac12,\ \tfrac12+\tfrac32)=(1,2)$, que
permanece intacto, mientras que al aplicar $\mathbf P$ a $(1,-1)$ resulta
$(\tfrac12-\tfrac14,\ \tfrac12-\tfrac34)=\tfrac14(1,-1)$. A lo largo de la
primera dirección, $\mathbf P$ multiplica por $1$; a lo largo de la segunda,
multiplica por $1/4$.

<!--en:7547fdec-->
En general, un vector no nulo $\mathbf v$ se denomina *vector propio* (en inglés,
eigenvector) de una matriz cuadrada $\mathbf A$, con *valor propio* (en inglés,
eigenvalue) correspondiente $\lambda$, si

<!--en:8f490631-->
En términos geométricos, $\mathbf A$ solo estira un vector propio por el factor
$\lambda$ e invierte su sentido cuando $\lambda<0$. Para la matriz del navegante
$\mathbf P$, los pares propios $(\lambda,\mathbf v)$ son $(1,(1,2))$ y
$(\tfrac14,(1,-1))$. Excluimos el vector nulo como vector propio porque
satisface trivialmente la :eqref:`eq_mdl-eigpair` para todo $\lambda$. Sin
embargo, todas las soluciones de $\mathbf A\mathbf v=\lambda\mathbf v$ para un
$\lambda$ fijo, junto con $\mathbf 0$, forman un subespacio lineal denominado
*espacio propio* (en inglés, eigenspace) de $\lambda$.

<!--en:1ad31c5d-->
El valor propio $\lambda=0$, en cambio, es perfectamente válido. Significa que
$\mathbf A\mathbf v=\mathbf 0$ para algún $\mathbf v$ no nulo, de modo que una
matriz cuadrada es singular si y solo si $0$ es uno de sus valores propios.
Observemos también que una matriz real no tiene por qué poseer vectores propios
reales: una rotación de $90^\circ$ gira toda dirección no nula del plano. Sus
valores propios resultan ser complejos, un caso que abordaremos en la
:numref:`subsec_mdl-complex-rotation`.

<!--en:21f79e0e-->
Resulta tentador confundir los vectores propios con los ejes de la elipse que se
produce cuando una matriz invertible de $2\times2$ actúa sobre la circunferencia
unitaria. La :numref:`fig_mdl-la-eig-ellipse` muestra por qué ambos conceptos
son distintos. Para la matriz simétrica $\mathbf S$, los vectores propios sí se
sitúan sobre los ejes de la elipse. Sin embargo, para la matriz triangular
superior $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$ no ocurre
así: sus vectores propios son $(1,0)$ con $\lambda=1$ y $(1,1)$ con $\lambda=2$,
mientras que los ejes de la elipse apuntan a $58^\circ$ y $-32^\circ$ (la
:numref:`sec_mdl-svd-low-rank` muestra cómo calcularlos). Los ejes de la elipse
marcan las direcciones de mayor y menor estiramiento, mientras que los vectores
propios marcan las direcciones que no sufren ninguna rotación. Para las matrices
simétricas, estos dos conjuntos de direcciones siempre coinciden, como demuestra
el teorema espectral de la :numref:`subsec_mdl-spectral-theorem`; para matrices
generales, no tienen por qué coincidir.

<!--en:a18eae54-->
![La circunferencia unitaria (línea discontinua) y su imagen (azul). Izquierda: para la matriz simétrica $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$, los vectores propios unitarios (verde) se alinean con los ejes de la elipse y sus imágenes (rojo) se escalan por 3 y 1 (para $\lambda=1$ ambas flechas coinciden). Derecha: para la matriz triangular superior $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$, los vectores propios $(1,0)$ y $(1,1)$ no coinciden con los ejes de la elipse (gris).](../img/mdl-la-eig-ellipse.svg)

<!--en:be5929af-->
### El polinomio característico

<!--en:a3f12851-->
Identificamos los vectores propios de $\mathbf P$ por inspección, pero ese
método no sirve para matrices más grandes. Para hallar los valores propios de
cualquier matriz cuadrada de forma sistemática, pasamos $\lambda\mathbf v$ al
lado izquierdo de la :eqref:`eq_mdl-eigpair` y sacamos factor común $\mathbf v$:

<!--en:187a344a-->
Existe una solución no nula $\mathbf v$ si y solo si
$\mathbf A-\lambda\mathbf I$ tiene un espacio nulo no trivial; es decir, si y
solo si es singular, de modo que $\det(\mathbf A-\lambda\mathbf I)=0$. Al
desarrollar este determinante se obtiene un polinomio de grado $n$ en $\lambda$,
denominado *polinomio característico* $p(\lambda)=\det(\mathbf A-\lambda\mathbf I)$.
Sus raíces son precisamente los valores propios de $\mathbf A$. Una vez conocida
una raíz $\lambda$, resolver el sistema lineal homogéneo
(:eqref:`eq_mdl-eigvalue_der`) proporciona su espacio propio.

<!--en:7ae7175b-->
Apliquemos este procedimiento a la matriz del navegante:

<!--en:4c5c9a7c-->
Las raíces son $1$ y $1/4$, que coinciden con los dos factores de escala que
observamos antes. Como $\mathbf P-\lambda\mathbf I$ es singular en cada raíz,
basta una sola fila para hallar el vector propio. Para $\lambda=1$, la primera
fila de $\mathbf P-\mathbf I$ da $-\tfrac12v_1+\tfrac14v_2=0$, por lo que
$v_2=2v_1$ y podemos elegir $\mathbf v=(1,2)$. Para $\lambda=\tfrac14$, la
primera fila de $\mathbf P-\tfrac14\mathbf I$ da $\tfrac14v_1+\tfrac14v_2=0$, lo
que produce $\mathbf v=(1,-1)$. Tengamos presente que todo vector propio solo
queda determinado salvo un factor escalar no nulo: si $\mathbf v$ es un vector
propio, también lo es $c\mathbf v$ para cualquier $c\neq0$, ya que ambos lados
de la :eqref:`eq_mdl-eigpair` se escalan por $c$.

<!--en:73bc5548-->
En la práctica confiamos esta álgebra a una biblioteca numérica. La función
`eig` de NumPy devuelve los valores propios junto con una matriz cuyas columnas
son los vectores propios correspondientes; la última línea del código siguiente
comprueba la :eqref:`eq_mdl-eigpair` para todos los pares a la vez.

<!--en:df74775f-->
El orden, la escala y el signo quedan a discreción de la biblioteca: aquí `eig`
devuelve los valores propios $1/4$ y $1$, y las columnas son vectores unitarios
paralelos a $(1,-1)$ y $(1,2)$.

<!--en:af6b5808-->
En realidad, las bibliotecas numéricas no construyen ni resuelven el polinomio
característico. Para $n\ge5$ no existe una fórmula general en forma cerrada por
radicales para las raíces de un polinomio, e incluso para valores moderados de
$n$ las raíces son sumamente sensibles a mínimos errores de redondeo en los
coeficientes del polinomio. En su lugar, `eig` aplica una sucesión de cambios de
base ortogonales que llevan gradualmente la matriz a una forma triangular sin
alterar sus valores propios. Una matriz triangular muestra sus valores propios
directamente en la diagonal: restar $\lambda\mathbf I$ la mantiene triangular, y
el determinante de una matriz triangular es el producto de los elementos de su
diagonal (:numref:`subsec_mdl-determinant-general`). Para matrices demasiado
grandes para factorizarlas, la iteración de la potencia
(:numref:`subsec_mdl-power-iteration`) extrae los valores propios dominantes
empleando solo productos matriz-vector.

<!--en:29539ed5-->
### Diagonalización

<!--en:194a2070-->
Ya podemos responder a nuestra pregunta inicial sobre $\mathbf P^{50}\mathbf p_0$.
Reunimos los dos vectores propios de $\mathbf P$ como columnas de una matriz
$\mathbf V$ y colocamos sus valores propios en la diagonal de
$\boldsymbol\Lambda$:

<!--en:5af99181-->
Escritas una junto a otra por columnas, las dos ecuaciones de vectores propios
$\mathbf P\mathbf v_i=\lambda_i\mathbf v_i$ se resumen en
$\mathbf P\mathbf V=\mathbf V\boldsymbol\Lambda$. Como
$\det\mathbf V=-1-2=-3\neq0$, la matriz $\mathbf V$ es invertible, con
$\mathbf V^{-1}=\tfrac13\left(\begin{smallmatrix}1&1\\2&-1\end{smallmatrix}\right)$.
Al multiplicar por la derecha por $\mathbf V^{-1}$ obtenemos

<!--en:c013e877-->
Leamos esta factorización de derecha a izquierda en tres pasos: cambiar a las
coordenadas de vectores propios ($\mathbf V^{-1}$), escalar cada coordenada de
forma independiente por su valor propio ($\boldsymbol\Lambda$) y volver a las
coordenadas originales ($\mathbf V$). Una matriz cuadrada $\mathbf A$ que puede
escribirse como $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, con
$\mathbf V$ invertible y $\boldsymbol\Lambda$ diagonal, se denomina
*diagonalizable*, y la propia factorización es su *descomposición en valores
propios* (en inglés, eigendecomposition). Tal factorización existe si y solo si
$\mathbf A$ posee $n$ vectores propios linealmente independientes con los que
formar las columnas de $\mathbf V$.

<!--en:9c027785-->
Calcular potencias de una matriz diagonalizable se vuelve inmediato. En un
producto de $k$ copias de $\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$, cada par
adyacente $\mathbf V^{-1}\mathbf V$ se cancela:

<!--en:f1a41cf9-->
Las potencias de una matriz diagonalizable se reducen así a potencias de
escalares. Al aplicar $\mathbf A^k$ a un vector $\mathbf x$ y escribir
$\mathbf c=\mathbf V^{-1}\mathbf x$ para las coordenadas de $\mathbf x$ en la
base de vectores propios (de modo que $\mathbf x=\sum_i c_i\mathbf v_i$),
obtenemos

<!--en:062341cf-->
Cada coordenada propia evoluciona de forma independiente como la sucesión
geométrica $c_i\lambda_i^k$. Para el navegante que parte de la página 1,
$\mathbf c=\mathbf V^{-1}\mathbf p_0=\tfrac13(1,2)=(\tfrac13,\tfrac23)$, lo que
proporciona en forma cerrada la distribución tras cualquier número $k$ de clics:

<!--en:15192317-->
Esto resuelve por completo la pregunta inicial. A medida que $k$ crece, el
segundo término se anula y la distribución se acerca a $\boldsymbol\pi=(1/3,2/3)$:
a largo plazo, el navegante pasa el doble de tiempo en la página 2 que en la
página 1. El error restante vale $\tfrac23\,4^{-k}$ en cada elemento y apunta
siempre a lo largo del vector propio $(1,-1)$. Cada clic divide ese error por
$4$, de modo que tras 10 clics ha bajado a $6\times10^{-7}$ y tras 50 clics es
inferior a $10^{-30}$. Como comprobación básica, tomar $k=3$ da
$(\tfrac13+\tfrac1{96},\ \tfrac23-\tfrac1{96})=(0.34375,0.65625)$, que coincide
con la tercera iteración que calculamos al principio. La
:numref:`fig_mdl-la-markov-iterates` ilustra la geometría: como los elementos de
cada $\mathbf p_k$ suman uno, las iteraciones se deslizan a lo largo de la recta
$x+y=1$ hacia el punto donde la corta el vector propio de $\lambda=1$.

<!--en:2bf48901-->
![Las distribuciones $\mathbf p_k$ del navegante se deslizan a lo largo de $x+y=1$ hacia $\boldsymbol\pi=(1/3,2/3)$, donde el vector propio $(1,2)$ de $\lambda=1$ corta la recta. El error apunta a lo largo del vector propio $(1,-1)$ de $\lambda=1/4$ y se reduce en un factor de 4 en cada clic.](../img/mdl-la-markov-iterates.svg)

<!--en:85118567-->
Verifiquemos que cincuenta multiplicaciones de matrices y el desarrollo en
vectores propios de dos términos producen el mismo $\mathbf p_{50}$, y
comprobemos el cociente entre errores consecutivos.

<!--en:2c5b619d-->
Ambos cálculos coinciden y cada cociente de errores consecutivos es $0.25$. El
valor propio $1$ gobierna la parte de $\mathbf p_0$ que sobrevive, mientras que
el valor propio $1/4$ gobierna la parte que se extingue.

<!--en:27981af0-->
El mismo procedimiento sirve para otras funciones de una matriz diagonalizable.
Cuando ningún valor propio es cero,
$\mathbf A^{-1}=\mathbf V\boldsymbol\Lambda^{-1}\mathbf V^{-1}$: basta invertir
cada valor propio de la diagonal. De modo análogo, la exponencial de matriz
$e^{\mathbf A t}=\mathbf V e^{\boldsymbol\Lambda t}\mathbf V^{-1}$, que resuelve
la ecuación diferencial lineal $\dot{\mathbf x}=\mathbf A\mathbf x$, se
construye aplicando la exponencial a cada valor propio; la
:numref:`sec_mdl-odes-solvers` la desarrolla en detalle.

<!--en:c69ce60d-->
**Semejanza.** La descomposición en valores propios muestra que $\mathbf P$ y
$\boldsymbol\Lambda$ representan exactamente la misma transformación lineal
escrita en dos bases distintas. En general, dos matrices relacionadas mediante
$\mathbf A'=\mathbf B\mathbf A\mathbf B^{-1}$ para alguna matriz invertible
$\mathbf B$ se denominan *semejantes*. La siguiente proposición confirma que un
cambio de base no altera los valores propios de una matriz. Se apoya en la
multiplicatividad del determinante vista en la :numref:`sec_mdl-linear-maps`,

<!--en:cb744fdd-->
que en particular da $\det(\mathbf B^{-1})=1/\det\mathbf B$ a partir de
$\mathbf B\mathbf B^{-1}=\mathbf I$.

<!--en:1b5c7c3c-->
**Proposición (las matrices semejantes comparten el polinomio característico).**
*Para toda matriz cuadrada $\mathbf A$ y toda matriz invertible $\mathbf B$,*

<!--en:8d49e44c-->
**Demostración.** Reescribimos
$\lambda\mathbf I=\mathbf B(\lambda\mathbf I)\mathbf B^{-1}$ y sacamos factor
común $\mathbf B$ y $\mathbf B^{-1}$:
$\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)
=\det\bigl(\mathbf B(\mathbf A-\lambda\mathbf I)\mathbf B^{-1}\bigr)
=\det\mathbf B\,\det(\mathbf A-\lambda\mathbf I)\,\det\mathbf B^{-1}
=\det(\mathbf A-\lambda\mathbf I)$. $\blacksquare$

<!--en:e4ad40da-->
Por tanto, las matrices semejantes tienen los mismos valores propios con las
mismas multiplicidades como raíces, y cualquier magnitud determinada por el
polinomio característico es un *invariante de semejanza*. Los dos invariantes
más útiles son el determinante y la traza. Para toda matriz diagonalizable,

<!--en:a2aa7212-->
Así, el determinante es el producto de los valores propios: toda distorsión de
volumen que introduce $\mathbf V$ la deshace $\mathbf V^{-1}$, de modo que solo
queda el escalado de los ejes de $\boldsymbol\Lambda$. Para la traza usamos su
propiedad cíclica (:numref:`subsec_mdl-einsum`),

<!--en:fd940d24-->
que se cumple para cualesquiera $\mathbf X$ e $\mathbf Y$ cuyos productos sean
cuadrados. Al elegir $\mathbf X=\mathbf V$ e
$\mathbf Y=\boldsymbol\Lambda\mathbf V^{-1}$ se obtiene

<!--en:743470f9-->
Así, la traza es la suma de los valores propios. En la matriz del navegante
podemos comprobar ambas identidades de un vistazo:
$\operatorname{tr}\mathbf P=\tfrac12+\tfrac34=\tfrac54=1+\tfrac14$ y
$\det\mathbf P=\tfrac38-\tfrac18=\tfrac14=1\cdot\tfrac14$. Para cualquier matriz
de $2\times2$, estos dos números fijan directamente ambos valores propios como
las raíces de $\lambda^2-(\operatorname{tr})\lambda+\det$.

<!--en:7ffdcb0d-->
De hecho, ambas identidades se cumplen para *toda* matriz cuadrada, sea
diagonalizable o no, siempre que contemos los valores propios sobre $\mathbb C$
con sus multiplicidades como raíces. Por el *teorema fundamental del álgebra*
(que damos por sabido), todo polinomio de grado $n$ se factoriza por completo
sobre $\mathbb C$:

<!--en:d37bb527-->
Al sustituir $\lambda=0$ se obtiene de inmediato $\det\mathbf A=\prod_i\lambda_i$.
Para la traza, comparamos los coeficientes de $\lambda^{n-1}$ en ambos lados. En
el lado derecho, el coeficiente es $(-1)^{n-1}\sum_i\lambda_i$. En el lado
izquierdo, solo el producto de los elementos de la diagonal de
$\mathbf A-\lambda\mathbf I$ alcanza grado $n-1$, lo que da
$(-1)^{n-1}\sum_i a_{ii}$. Por consiguiente,
$\operatorname{tr}\mathbf A=\sum_i\lambda_i$. Como los valores propios no reales
de una matriz real aparecen en pares complejos conjugados, tanto la suma como el
producto siguen siendo reales.

<!--en:a27d3c47-->
Por último, el rango de una matriz diagonalizable coincide con su número de
valores propios no nulos, contados con multiplicidad: multiplicar por las
matrices invertibles $\mathbf V$ y $\mathbf V^{-1}$ conserva las dimensiones, de
modo que $\operatorname{rank}\mathbf A=\operatorname{rank}\boldsymbol\Lambda$.
El ejercicio :exref:`ex_mdl-eigendecomposition-rank-zero-eigenvalues` examina
qué ocurre cuando una matriz no es diagonalizable.

<!--en:446c9fb2-->
### Multiplicidad algebraica y geométrica

<!--en:6bea9831-->
La matriz del navegante tenía dos valores propios distintos y produjo dos
vectores propios linealmente independientes. No fue casualidad: los valores
propios distintos siempre producen vectores propios independientes.

<!--en:eee4e989-->
**Proposición (los valores propios distintos dan vectores propios independientes).**
*Los vectores propios asociados a valores propios distintos son linealmente
independientes. En particular, toda matriz de $n\times n$ con $n$ valores
propios distintos es diagonalizable.*

<!--en:9d7aed42-->
**Demostración.** Supongamos, por reducción al absurdo, que ciertos vectores
propios $\mathbf{v}_1,\ldots,\mathbf{v}_m$ con valores propios distintos
$\lambda_1,\ldots,\lambda_m$ son linealmente dependientes. Entre todas las
relaciones de dependencia no triviales, elegimos una con el menor número posible
de coeficientes no nulos, $\sum_{i=1}^{m} c_i\mathbf{v}_i = \mathbf 0$, y
renumeramos si hace falta para que $c_m\neq0$. Una relación así debe tener al
menos dos coeficientes no nulos, ya que $c_m\mathbf{v}_m=\mathbf 0$ por sí sola
obligaría a que $\mathbf{v}_m=\mathbf 0$. Ahora aplicamos $\mathbf{A}$ a la
relación y restamos $\lambda_m$ veces la relación original:

<!--en:19e8c82c-->
El término en $\mathbf{v}_m$ desaparece y queda una relación más corta. Sin
embargo, sigue siendo no trivial: cualquier otro coeficiente no nulo $c_i$
($i<m$) sobrevive como $c_i(\lambda_i-\lambda_m)\neq0$ porque los valores
propios son distintos. Esto entra en contradicción con la minimalidad de la
relación elegida. Cuando $\mathbf A$ tiene $n$ valores propios distintos, sus
$n$ vectores propios independientes forman una base de $\mathbb C^n$ (o de
$\mathbb R^n$ si todos los valores propios son reales), por lo que $\mathbf{V}$
es invertible. $\blacksquare$

<!--en:678684c9-->
Cuando los valores propios se repiten, debemos distinguir dos recuentos. El
número de veces que $\lambda$ aparece como raíz del polinomio característico es
su *multiplicidad algebraica* $a(\lambda)$. La dimensión de su espacio propio
(el número de vectores propios linealmente independientes que aporta) es su
*multiplicidad geométrica* $g(\lambda)$.

<!--en:d92953d6-->
**Proposición.** *Para todo valor propio $\lambda$ de una matriz cuadrada,
$1\le g(\lambda)\le a(\lambda)$.*

<!--en:39d7ac7d-->
**Demostración.** Como $\mathbf A-\lambda\mathbf I$ es singular, su espacio nulo
es no trivial, lo que da $g\ge1$. Para la cota superior, elegimos una base
$\mathbf v_1,\ldots,\mathbf v_g$ del espacio propio, la ampliamos a una base de
$\mathbb C^n$ y colocamos esos vectores de base como las columnas de
$\mathbf B$. Las primeras $g$ columnas de $\mathbf A\mathbf B$ son
$\lambda\mathbf v_1,\ldots,\lambda\mathbf v_g$, de modo que en esta nueva base
la matriz adopta una forma triangular superior por bloques:

<!--en:e8b175ab-->
Por la :eqref:`eq_mdl-similar-charpoly`, esta matriz tiene el mismo polinomio
característico $p$ que $\mathbf A$. Escribamos la variable del polinomio como
$t$, ya que $\lambda$ representa ahora nuestro valor propio fijo. Restar
$t\mathbf I$ conserva la estructura triangular superior por bloques, con bloques
diagonales $(\lambda-t)\mathbf I_g$ y $\mathbf Y-t\mathbf I$. Como el
determinante de una matriz triangular superior por bloques es el producto de los
determinantes de sus bloques diagonales (:numref:`subsec_mdl-determinant-general`),
resulta $p(t)=(\lambda-t)^g\det(\mathbf Y-t\mathbf I)$. Así pues,
$(\lambda-t)^g$ divide al polinomio característico, lo que implica $a\ge g$.
$\blacksquare$

<!--en:3832abe5-->
Un valor propio nunca puede aportar más vectores propios independientes que su
multiplicidad como raíz, aunque sí puede aportar menos. Elijamos ahora una base
de cada espacio propio y reunamos todos los vectores elegidos. Son conjuntamente
independientes: si una combinación lineal suya es igual a cero, agrupamos los
términos por valor propio; cada grupo es cero o un vector propio, y la
proposición sobre valores propios distintos obliga a que todos los grupos se
anulen. Por consiguiente, una matriz posee a lo sumo $\sum_\lambda g(\lambda)$
vectores propios linealmente independientes. Sobre $\mathbb C$, las
multiplicidades algebraicas suman $n$ y $g(\lambda)\le a(\lambda)$ para todo
$\lambda$, lo que proporciona un criterio preciso: *los vectores propios de
$\mathbf A$ generan $\mathbb C^n$ si y solo si $g(\lambda)=a(\lambda)$ para todo
valor propio complejo $\lambda$*.

<!--en:510fa46a-->
Para que una matriz real tenga una base de vectores propios *reales*, todos sus
valores propios deben ser también reales. La rotación de $90^\circ$ dada por
$\mathbf R_{90}=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$
muestra por qué ese requisito adicional es indispensable: sus valores propios
$\pm i$ cumplen ambos $g=a=1$, de modo que posee una base de vectores propios
complejos completa, pero ningún vector propio real.

<!--en:8eec5fab-->
Cuando hay valores propios repetidos, la diagonalizabilidad puede fallar por
completo. El contraejemplo más sencillo es el *cizallamiento* (en inglés, shear)
de la :numref:`subsec_mdl-composition`:

<!--en:414e3129-->
Su polinomio característico es $(1-\lambda)^2$, de modo que $\lambda=1$ tiene
multiplicidad algebraica $2$. Sin embargo,
$(\mathbf{T}-\mathbf{I})\mathbf{v}=\mathbf 0$ se convierte en
$\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf v=\mathbf 0$,
lo que impone $v_2=0$. El espacio propio es solo la recta generada por $(1,0)$,
por lo que la multiplicidad geométrica es $1$. No existe una base de vectores
propios y el cizallamiento no es diagonalizable. Toda matriz con
$g(\lambda)<a(\lambda)$ para algún valor propio se denomina *defectuosa*. La
:numref:`fig_mdl-la-defective-shear` hace visible esa carencia: el cizallamiento
desliza lateralmente cada recta horizontal en proporción a su altura y deja el
eje horizontal como la única recta que pasa por el origen y conserva su
dirección. (En contraste, una matriz diagonalizable de $2\times2$ con un valor
propio repetido $\lambda$ tendría que ser $\lambda\mathbf I$, que conserva todas
las direcciones).

<!--en:abf8defe-->
![Acción del cizallamiento defectuoso sobre el plano. Cada recta horizontal se desliza hacia la derecha una distancia proporcional a su altura, lo que inclina la cuadrícula, mientras el eje $x$ (verde) se transforma en sí mismo: $\mathbf{T}\mathbf{e}_1=\mathbf{e}_1$ es la única dirección propia, con $\lambda=1$. El otro vector de base adquiere una componente horizontal, $\mathbf{T}\mathbf{e}_2=(1,1)$, de modo que no se conserva ninguna segunda dirección: multiplicidad geométrica 1 frente a multiplicidad algebraica 2.](../img/mdl-la-defective-shear.svg)

<!--en:70272054-->
Iterar el cizallamiento muestra cómo el carácter defectuoso cambia el
comportamiento de las potencias de una matriz:
$\mathbf T^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$, de
modo que $\mathbf T^k\mathbf e_2=(k,1)$ crece sin cota aunque el único valor
propio sea $1$. Ningún desarrollo puro en vectores propios puede producir ese
factor lineal $k$. La subsección siguiente explica de dónde proviene.

<!--en:1d90e9b8-->
### La forma normal de Jordan

<!--en:9a1af67d-->
Cuando la multiplicidad geométrica se queda corta, no existe una base de
vectores propios. ¿Qué estructura ocupa su lugar? Para lo que sigue en este
libro, una consecuencia es la más importante: un valor propio defectuoso
multiplica $\lambda^k$ por un polinomio en $k$. Sobre los números complejos,
toda matriz cuadrada es semejante a una matriz diagonal por bloques construida a
partir de *bloques de Jordan*

<!--en:3066d4b8-->
que son bloques de $m\times m$ con un único valor propio $\lambda$ en la
diagonal y valores iguales a $1$ en la superdiagonal inmediatamente superior.
Esta factorización es la *forma normal de Jordan* :cite:`Horn.Johnson.2012`, que
usaremos sin demostración. Por la :eqref:`eq_mdl-similar-charpoly`, tiene los
mismos valores propios que la matriz original.

<!--en:a1e2deb3-->
Cada bloque de Jordan aporta exactamente un vector propio, a saber, su primer
vector de base. Por tanto, la multiplicidad geométrica de $\lambda$ es el número
de bloques que contienen $\lambda$, mientras que su multiplicidad algebraica es
la suma de sus tamaños. En particular, una matriz es diagonalizable si y solo si
todos sus bloques de Jordan tienen tamaño $1\times1$. El cizallamiento
$\mathbf T$ de la :eqref:`eq_mdl-defective-shear` es el único bloque
$\mathbf{J}_2(1)$.

<!--en:0f68a56c-->
Al aplicarlo repetidamente, un bloque de Jordan hace algo más que escalar.
Escribamos $\mathbf{J}_m(\lambda)=\lambda\mathbf{I}+\mathbf{N}$, donde
$\mathbf{N}$ tiene elementos iguales a $1$ justo encima de la diagonal y ceros
en el resto. Geométricamente, $\mathbf N$ actúa como un desplazamiento que lleva
cada vector de base al anterior, de modo que $\mathbf N^m=\mathbf 0$ (toda
matriz con alguna potencia nula se llama *nilpotente*). Como $\mathbf{I}$ y
$\mathbf{N}$ conmutan, podemos desarrollar las potencias mediante el teorema del
binomio. Para $m=2$, todos los términos a partir del tercero contienen
$\mathbf{N}^2=\mathbf 0$, por lo que queda

<!--en:3222bd81-->
A largo plazo, el valor propio sigue decidiendo entre crecimiento y
decrecimiento, pero ahora aparece multiplicado por un polinomio en $k$ (de grado
$m-1$ para un bloque de $m\times m$). Cuando $|\lambda|=1$, como en el
cizallamiento, las iteraciones presentan una deriva lineal. Cuando $|\lambda|$
es ligeramente menor que $1$, ocurre algo más sorprendente: el elemento superior
derecho $k\lambda^{k-1}$ crece al principio, alcanza un máximo cerca de
$k\approx-1/\log|\lambda|$ y solo después decae hacia cero. Para $\lambda=0.99$
ese máximo se sitúa cerca de $k\approx100$, donde el elemento llega a
$100\cdot0.99^{99}\approx37$. Comprobemos numéricamente esta predicción.

<!--en:3cd4939b-->
Todos los valores propios de $\mathbf{J}$ valen $0.99$, y sin embargo la norma
de sus potencias sube hasta cerca de $37$ en $k=100$ y sigue siendo $27$ en
$k=200$ antes de que el factor exponencial $0.99^k$ acabe imponiéndose. Los
valores propios por sí solos no advierten de este crecimiento transitorio, un
fenómeno que retomaremos en la :numref:`subsec_mdl-transient-growth`.

<!--en:fc74a323-->
Los bloques de Jordan representan una forma en que una matriz real puede carecer
de una base de vectores propios reales: tiene demasiado pocos vectores propios.
La segunda forma es de naturaleza muy distinta. Una matriz real puede carecer de
vectores propios reales en un plano porque *rota* ese plano.

<!--en:d56e2042-->
### Valores propios complejos

<!--en:61406e46-->
Consideremos la rotación en el plano por un ángulo $\theta$
(:numref:`subsec_mdl-orthogonal-matrices`),

<!--en:2218bb3a-->
Siempre que $\theta$ no sea un múltiplo de $\pi$, $\mathbf{R}_\theta$ gira todo
vector real no nulo y no deja ningún vector propio real. Su polinomio
característico $\lambda^2-2\cos\theta\,\lambda+1$ tiene las raíces complejas
conjugadas $\lambda=\cos\theta\pm i\sin\theta=e^{\pm i\theta}$. Aquí el módulo
$|\lambda|=1$ refleja que $\mathbf{R}_\theta$ conserva las longitudes, mientras
que el argumento $\pm\theta$ registra el ángulo de rotación.

<!--en:12b2c821-->
Veamos ahora la matriz de $2\times2$ que nos acompaña a lo largo del capítulo,
cuyos elementos no muestran ninguna rotación evidente:

<!--en:4c1e32b4-->
Su polinomio característico es $\lambda^2-4\lambda+5$, cuyas raíces son
$\lambda=2\pm i=\sqrt5\,e^{\pm i\theta}$ con
$\theta=\arctan\tfrac12\approx26.6^\circ$. Para hallar un vector propio de
$2+i$, leemos la segunda fila de $\mathbf A-(2+i)\mathbf I$, que da
$-w_1+(1-i)w_2=0$. Al fijar $w_2=1$ resulta

<!--en:4709f305-->
¿Dónde se esconde la rotación? Tomemos cualquier matriz real $\mathbf{A}$ con un
par propio complejo $\mathbf{A}\mathbf{w}=\lambda\mathbf{w}$, donde
$\lambda=a+ib$ y $b\neq0$, y separemos el vector propio en sus partes real e
imaginaria, $\mathbf{w}=\mathbf{u}+i\mathbf{v}$. Al desarrollar
$\mathbf{A}(\mathbf{u}+i\mathbf{v})=(a+ib)(\mathbf{u}+i\mathbf{v})$ e igualar
las partes real e imaginaria se obtiene

<!--en:28826672-->
Ambas imágenes permanecen dentro de $\operatorname{span}\{\mathbf{u},\mathbf{v}\}$,
de modo que este subespacio es invariante bajo $\mathbf{A}$. Además, es un
auténtico plano bidimensional. Si $\mathbf u$ y $\mathbf v$ fueran linealmente
dependientes, su espacio generado sería una sola recta (no el origen, porque
$\mathbf w\neq\mathbf 0$) transformada en sí misma, sobre la cual $\mathbf A$
actuaría multiplicando por algún escalar real $\mu$. Eso impondría
$\mathbf A\mathbf w=\mu\mathbf w$, lo que haría que $\lambda=\mu$ fuera real en
contradicción con $b\neq0$. Colocar $\mathbf{v}$ y $\mathbf{u}$ como columnas de
$\mathbf{B}=[\mathbf{v}\;\;\mathbf{u}]$ convierte las dos identidades en
$\mathbf{A}\mathbf{B}=\mathbf{B}\left(\begin{smallmatrix}a & -b\\ b & \phantom{-}a\end{smallmatrix}\right)$
o, de forma equivalente,

<!--en:d6afe2c1-->
En la base $(\mathbf v,\mathbf u)$ de su plano invariante, $\mathbf{A}$ actúa
como un bloque de rotación y escalado $r\mathbf R_\theta$: escala por el módulo
$r$ y rota un ángulo dado por el argumento $\theta$. Como la deducción solo
empleó $\mathbf A\mathbf w=\lambda\mathbf w$, este bloque no depende de cómo se
escale o se rote en fase $\mathbf w$. La relación también funciona en sentido
inverso: si identificamos $(x,y)\in\mathbb{R}^2$ con el número complejo $x+iy$,
el bloque lleva $(x,y)$ a $(ax-by,\,bx+ay)$, que equivale a la multiplicación
compleja por $a+ib$.

<!--en:292387ad-->
Para nuestra matriz de ejemplo $\mathbf A$, tenemos
$\mathbf B=\left(\begin{smallmatrix}-1&1\\0&1\end{smallmatrix}\right)$ y
$\mathbf B^{-1}\mathbf A\mathbf B=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$,
que escala por $\sqrt5$ y rota $26.6^\circ$. Cabría esperar que cada paso
alargue cualquier vector por el factor $\sqrt5\approx2.24$. Calculemos el bloque
a partir del vector propio que devuelve `eig` y sigamos las longitudes reales de
las iteraciones $\mathbf A^k(1,0)$.

<!--en:4d4942de-->
Con independencia del vector propio que elija `eig`, el bloque resultante es
$\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$. Sin embargo, las
longitudes de los vectores *no* crecen por un factor constante de $2.24$ en cada
paso. A lo largo de la trayectoria
$(1,0)\to(1,-1)\to(-1,-4)\to(-9,-11)\to(-31,-24)$, los cocientes de normas paso
a paso oscilan aproximadamente entre $1.4$ y $3.5$. El motivo es que el escalado
solo es uniforme en las coordenadas $(\mathbf v,\mathbf u)$, que no son
ortonormales. De vuelta en las coordenadas estándar, las iteraciones describen
una espiral hacia fuera sobre elipses estiradas y completan una vuelta entera
aproximadamente cada $2\pi/\theta\approx13.6$ pasos. Solo la media geométrica a
largo plazo $\|\mathbf A^k\mathbf x\|^{1/k}$ se estabiliza en $\sqrt5$ (y
alcanza $2.25$ en $k=20$). El movimiento es una rotación rígida con escalado
uniforme en coordenadas estándar únicamente cuando la matriz es *normal*, una
propiedad que definiremos en la :numref:`subsec_mdl-normal-matrices`.

<!--en:43b636e4-->
Salvo un cambio de base real, toda matriz cuadrada real se construye a partir de
los tres comportamientos elementales que hemos descubierto, solos o combinados:
estiramiento a lo largo de una recta, cizallamiento dentro de un bloque de
Jordan y rotación con escalado en un plano. Esta descomposición se conoce como
*forma de Jordan real* :cite:`Horn.Johnson.2012`.

<!--en:0c27975a-->
## Matrices simétricas y formas cuadráticas

<!--en:e72e701b-->
### El teorema espectral

<!--en:17238fe8-->
¿Qué matrices garantizan una base de vectores propios real y ortonormal? La
simetría elimina los dos obstáculos que acabamos de encontrar: descarta tanto
los valores propios complejos como la falta de vectores propios. La matriz
simétrica $\mathbf S$ de la :numref:`sec_linear-algebra` muestra qué ocurre.
Sus vectores propios unitarios $(1,1)/\sqrt2$ y $(1,-1)/\sqrt2$ son
perpendiculares, lo que da

<!--en:f42cda1b-->
Como la matriz de vectores propios $\mathbf V$ es ortogonal
($\mathbf V^\top\mathbf V=\mathbf I$), su inversa es igual a su transpuesta. El
teorema espectral garantiza que esto se cumple para *toda* matriz simétrica
real. Es el teorema central de este capítulo: las matrices definidas positivas,
el cociente de Rayleigh y toda la :numref:`sec_mdl-svd-low-rank` se apoyan en
él.

<!--en:87c242cf-->
**Teorema (teorema espectral).** *Toda matriz simétrica real $\mathbf{A}$ tiene
valores propios reales y una base ortonormal de vectores propios reales. De forma
equivalente,*

<!--en:aa852b09-->
*donde $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$
es real y $\mathbf{V}$ es ortogonal.*

<!--en:29312ef2-->
Lo demostramos en tres pasos: primero, todo valor propio es real; segundo, los
vectores propios correspondientes a valores propios distintos son ortogonales;
tercero, siempre existe una base de vectores propios ortonormal completa. Para
vectores complejos usamos el producto interno hermitiano
$\langle\mathbf x,\mathbf y\rangle=\mathbf x^*\mathbf y$, donde $\mathbf x^*$ es
la transpuesta conjugada (que se reduce al producto escalar ordinario sobre
vectores reales). El único resultado externo que tomamos prestado es que el
polinomio característico tiene al menos una raíz compleja (el teorema
fundamental del álgebra), lo que asegura la existencia de al menos un par propio
sobre $\mathbb{C}$. Las partes (i) y (ii) ocupan solo dos líneas cada una; el
trabajo de fondo está en la parte (iii).

<!--en:2231843f-->
**Demostración, parte (i): los valores propios son reales.** Supongamos que
$\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ con $\mathbf{v}\neq\mathbf 0$,
admitiendo por el momento elementos complejos. Como $\mathbf{A}$ es real y
simétrica, $\mathbf A^*=\mathbf A^\top=\mathbf A$, y por tanto

<!--en:55fb82c3-->
Como $\mathbf{v}^*\mathbf{v}=\|\mathbf v\|^2>0$, podemos dividir ambos miembros
por esta cantidad para obtener $\lambda=\bar\lambda$: el valor propio tiene que
ser real. Su vector propio también se puede elegir real, ya que resuelve el
sistema homogéneo real $(\mathbf A-\lambda\mathbf I)\mathbf v=\mathbf 0$.
$\blacksquare$

<!--en:7a35d955-->
**Demostración, parte (ii): los vectores propios de valores propios distintos
son ortogonales.** Sean $\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$ y
$\mathbf{A}\mathbf{v}=\mu\mathbf{v}$ con $\lambda\neq\mu$, donde ambos valores
propios y ambos vectores propios son reales por la parte (i). Si usamos
$\mathbf{A}=\mathbf{A}^\top$ para trasladar $\mathbf{A}$ al otro lado del
producto interno, obtenemos

<!--en:ef744ba9-->
Por tanto, $(\lambda-\mu)\langle\mathbf{u},\mathbf{v}\rangle=0$. Como
$\lambda\neq\mu$, necesariamente $\langle\mathbf{u},\mathbf{v}\rangle=0$.
$\blacksquare$

<!--en:4ca5174c-->
**Demostración, parte (iii): una base de vectores propios ortonormal.**
Razonamos por inducción sobre $n$; para $n=1$ la afirmación es inmediata. Para
$n>1$, la parte (i) proporciona un par propio real $(\lambda_1,\mathbf{v}_1)$
con $\|\mathbf{v}_1\|=1$. Consideremos el complemento ortogonal
$U=\mathbf{v}_1^{\perp}$ de dimensión $(n-1)$. La simetría garantiza que
$\mathbf{A}$ lleva $U$ a sí mismo: para cualquier $\mathbf{x}\in U$,

<!--en:d5425b69-->
Elijamos una base ortonormal de $U$ y dispongamos sus vectores como las columnas
de $\mathbf Q\in\mathbb R^{n\times(n-1)}$. Como toda columna de
$\mathbf A\mathbf Q$ pertenece a $U$, podemos escribir
$\mathbf A\mathbf Q=\mathbf Q\mathbf C$, donde
$\mathbf C=\mathbf Q^\top\mathbf A\mathbf Q$ representa la restricción de
$\mathbf A$ a $U$. Observemos que $\mathbf C$ es simétrica,
$\mathbf C^\top=\mathbf Q^\top\mathbf A^\top\mathbf Q=\mathbf C$, y tiene tamaño
$(n-1)\times(n-1)$. Por hipótesis de inducción,
$\mathbf C=\mathbf V'\boldsymbol\Lambda'\mathbf V'^\top$ para alguna matriz
ortogonal $\mathbf V'$. Fijémonos ahora en las columnas de
$\mathbf Q\mathbf V'$: son ortonormales porque
$(\mathbf Q\mathbf V')^\top\mathbf Q\mathbf V'=\mathbf V'^\top\mathbf V'=\mathbf I$;
pertenecen a $U$, de modo que son ortogonales a $\mathbf v_1$; y son vectores
propios de $\mathbf A$, porque
$\mathbf A\mathbf Q\mathbf V'=\mathbf Q\mathbf C\mathbf V'=\mathbf Q\mathbf V'\boldsymbol\Lambda'$.
Al añadirlas a $\mathbf v_1$ se obtiene la matriz ortogonal
$\mathbf V=[\mathbf v_1\;\mathbf Q\mathbf V']$, que satisface
$\mathbf A\mathbf V=\mathbf V\boldsymbol\Lambda$. $\blacksquare$

<!--en:6d6fb659-->
Geométricamente, la :eqref:`eq_mdl-spectral` descompone cualquier transformación
lineal simétrica en tres acciones limpias. Primero, $\mathbf V^\top$ alinea los
vectores propios ortonormales con los ejes coordenados: una rotación pura,
posiblemente combinada con una reflexión (para la matriz $\mathbf S$ anterior,
$\det\mathbf V=-1$). Después, $\boldsymbol\Lambda$ estira cada eje coordenado
según su valor propio. Por último, $\mathbf V$ devuelve los ejes a su posición
original. Esto demuestra para toda matriz simétrica lo que el panel izquierdo de
la :numref:`fig_mdl-la-eig-ellipse` ilustraba para $\mathbf S$.

<!--en:ae3d4ae4-->
Toda matriz $\mathbf A$, rectangular o cuadrada, produce una matriz simétrica
$\mathbf A^\top\mathbf A$. Su forma cuadrática
$\mathbf x^\top\mathbf A^\top\mathbf A\mathbf x=\|\mathbf A\mathbf x\|^2$ nunca
puede ser negativa, una propiedad que nombramos, comprobamos y aprovechamos a
continuación.

<!--en:8a59a4a6-->
### Matrices definidas positivas

<!--en:f45197f6-->
¿Puede la forma cuadrática $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ tomar valores
negativos? Esta sola pregunta decide si un punto crítico de una superficie de
pérdida es un mínimo, si una matriz es una covarianza válida y si un
problema de mínimos cuadrados tiene solución única. Una matriz simétrica
$\mathbf{A}$ es *semidefinida positiva* (en inglés, positive semidefinite, PSD),
lo que se escribe $\mathbf{A}\succeq0$, si

<!--en:3cbccb37-->
y *definida positiva* (en inglés, positive definite, PD), lo que se escribe
$\mathbf{A}\succ0$, si la desigualdad es estricta para todo $\mathbf{x}$ no
nulo. Por ejemplo,
$\mathbf x^\top\mathbf S\mathbf x=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2$
es estrictamente positiva siempre que $\mathbf x\neq\mathbf 0$, luego
$\mathbf S\succ0$, mientras que
$\left(\begin{smallmatrix}1&0\\0&-1\end{smallmatrix}\right)$ no es ni PD ni PSD
porque $\mathbf e_2$ da $-1$. Completar el cuadrado a mano pronto se vuelve
inviable en dimensiones mayores, pero los valores propios resuelven la cuestión
de forma limpia para cualquier matriz simétrica.

<!--en:159f020a-->
**Proposición (carácter definido a partir de los valores propios).** *Para una
matriz simétrica $\mathbf{A}$,*

<!--en:0dbf8bc1-->
**Demostración.** Aplicamos el teorema espectral para escribir
$\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ y cambiamos a las
coordenadas de los vectores propios $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ (un
cambio de base ortogonal que conserva las longitudes). Entonces

<!--en:fa60b274-->
En las coordenadas de los vectores propios, la forma cuadrática es una suma
ponderada de cuadrados cuyos pesos son los valores propios. Si todo
$\lambda_i\ge0$, esta suma es claramente no negativa. Recíprocamente, al
sustituir $\mathbf{x}=\mathbf{v}_j$ se obtiene $\mathbf y=\mathbf e_j$ y
$\mathbf{v}_j^\top\mathbf{A}\mathbf{v}_j=\lambda_j$, lo que obliga a que
$\lambda_j\ge0$. El caso definido positivo se sigue con el mismo argumento y
desigualdades estrictas, ya que $\mathbf y\neq\mathbf 0$ siempre que
$\mathbf x\neq\mathbf 0$. $\blacksquare$

<!--en:a8965fb8-->
Comprobemos la :eqref:`eq_mdl-quadform` en $\mathbf S$ con
$\mathbf x=\mathbf e_1$: las coordenadas propias son
$\mathbf y=\mathbf V^\top\mathbf e_1=(1/\sqrt2,1/\sqrt2)$, y la suma ponderada
da $3\cdot\tfrac12+1\cdot\tfrac12=2$, que coincide con
$\mathbf e_1^\top\mathbf S\mathbf e_1=s_{11}$. Tres consecuencias explican la
mayoría de las apariciones de las matrices definidas positivas en el aprendizaje
profundo:

<!--en:bfdc9812-->
* **Ser PD implica ser invertible.** Si $\mathbf{A}\succ0$ y
  $\mathbf{A}\mathbf{x}=\mathbf 0$, entonces
  $\mathbf{x}^\top\mathbf{A}\mathbf{x}=0$, lo que obliga a que
  $\mathbf{x}=\mathbf 0$.

<!--en:68167778-->
* **Las matrices de Gram y de covarianza son PSD.** Para cualquier matriz
  $\mathbf{X}$,
  $\mathbf{x}^\top\mathbf{X}^\top\mathbf{X}\mathbf{x}=\|\mathbf{X}\mathbf{x}\|^2\ge0$,
  luego $\mathbf X^\top\mathbf X\succeq0$. Es estrictamente PD si y solo si
  $\mathbf{X}$ tiene rango columna completo (de modo que
  $\mathbf{X}\mathbf{x}=\mathbf 0$ implique $\mathbf{x}=\mathbf 0$). Como la
  covarianza muestral de datos centrados es una matriz de Gram dividida por el
  número de muestras, es siempre PSD.

<!--en:0919117f-->
* **Una hessiana PD garantiza un mínimo local estricto.** Supongamos que $f$ es
  dos veces continuamente diferenciable con $\nabla f(\mathbf x^*)=\mathbf 0$, y
  que su hessiana $\nabla^2 f(\mathbf x^*)$ (la matriz simétrica de segundas
  derivadas parciales) es PD. Para cualquier paso pequeño $\boldsymbol\delta$,
  el desarrollo de Taylor de segundo orden
  (:numref:`subsec_mdl-second-order-taylor`) da
  $f(\mathbf x^*+\boldsymbol\delta)=f(\mathbf x^*)+\tfrac12\boldsymbol\delta^\top\nabla^2 f(\mathbf x^*)\boldsymbol\delta+o(\|\boldsymbol\delta\|^2)$.
  Por la :eqref:`eq_mdl-quadform`, el término cuadrático es al menos
  $\tfrac12\lambda_{\min}\|\boldsymbol\delta\|^2>0$, así que $\mathbf x^*$ es un
  mínimo local estricto. Esta condición es suficiente, pero no necesaria:
  $f(x)=x^4$ tiene un mínimo estricto en $0$ aunque su segunda derivada en ese
  punto sea $0$.

<!--en:c565d01d-->
El carácter definido positivo también admite una prueba algorítmica rápida, la
*factorización de Cholesky*: $\mathbf{A}\succ0$ si y solo si
$\mathbf{A}=\mathbf{L}\mathbf{L}^\top$ para una matriz triangular inferior
$\mathbf{L}$ con elementos positivos en la diagonal. Una implicación es inmediata:
una matriz $\mathbf{L}$ así es invertible, por lo que
$\mathbf{x}^\top\mathbf{A}\mathbf{x}=\|\mathbf{L}^\top\mathbf{x}\|^2>0$ para
todo $\mathbf{x}$ no nulo. Intentar una factorización de Cholesky es la forma
numérica estándar de comprobar si una matriz es definida positiva, y resulta
mucho más económica que calcular todos los valores propios. Como ventaja
adicional, el mismo factor $\mathbf{L}$ transforma muestras gaussianas estándar
independientes $\mathbf z$ en muestras $\mathbf L\mathbf z$ con covarianza
$\mathbf L\mathbf L^\top=\mathbf A$.

<!--en:11c70960-->
Geométricamente, los signos de los valores propios determinan la forma de la
superficie $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ (:numref:`fig_mdl-la-psd`):
un cuenco cuando todos los valores propios son positivos, un surco plano a lo
largo de cualquier dirección con valor propio nulo, y una silla de montar cuando
los signos se mezclan.

<!--en:0c0093ad-->
![La superficie de la forma cuadrática $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ para tres matrices diagonales adopta su forma según los signos de los valores propios: un cuenco cuando todos los $\lambda_i>0$ (definida positiva), un surco cuando un $\lambda_i=0$ (semidefinida positiva) y una silla de montar para signos mixtos (indefinida).](../img/mdl-la-psd.svg)

<!--en:25f08722-->
Podemos ver la condición de rango para las matrices de Gram directamente en sus
valores propios. A continuación comparamos una matriz alta $\mathbf{X}$ con
columnas independientes, cuya matriz $\mathbf X^\top\mathbf X$ debe ser PD, con
otra cuya segunda columna es el doble de la primera, que debe producir una
matriz PSD con un valor propio nulo.

<!--en:c1ef47ea-->
Ambos valores propios son estrictamente positivos en el caso de rango completo.
En el caso dependiente, uno cae a cero: la forma cuadrática se anula a lo largo
de $(2,-1)$, exactamente la dirección que $\mathbf X$ lleva a cero.

<!--en:9b214841-->
### El cociente de Rayleigh

<!--en:9880eb1d-->
La :eqref:`eq_mdl-quadform` hace más que comprobar signos: convierte
el mayor y el menor valor propio en soluciones de problemas de optimización.
Para una matriz simétrica $\mathbf{A}$, definimos el *cociente de Rayleigh*

<!--en:e0393cc2-->
Este cociente mide la forma cuadrática por unidad de longitud al cuadrado y,
siempre que $\mathbf{x}$ es un vector propio, $R(\mathbf{x})$ coincide con su
valor propio. En toda esta subsección ordenamos los valores propios por su valor
con signo, $\lambda_1\ge\cdots\ge\lambda_n$, en lugar de por su magnitud.

<!--en:b3fc5281-->
**Proposición (Rayleigh).** *Para una matriz simétrica $\mathbf{A}$ con valores
propios $\lambda_1\ge\cdots\ge\lambda_n$,*

<!--en:5bc1af9b-->
*y el máximo y el mínimo se alcanzan en los vectores propios correspondientes.*

<!--en:0b420877-->
**Demostración.** Un cambio de escala en $\mathbf{x}$ deja $R(\mathbf{x})$
invariante, de modo que podemos limitarnos a vectores unitarios. Al tomar
$\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ se conserva la norma
($\|\mathbf y\|=\|\mathbf x\|=1$) y la :eqref:`eq_mdl-quadform` pasa a ser
$R(\mathbf x)=\sum_i\lambda_i y_i^2$. Se trata de un promedio ponderado de los
valores propios con pesos no negativos $y_i^2$ que suman $1$. Todo promedio se
sitúa entre su valor mínimo y su valor máximo, así que
$\lambda_n\le R(\mathbf x)\le\lambda_1$. Al concentrar todo el peso en una sola
coordenada, en $\mathbf x=\mathbf v_1$ o $\mathbf x=\mathbf v_n$, se alcanzan
ambas cotas. $\blacksquare$

<!--en:34f6061a-->
Para nuestra matriz simétrica de ejemplo $\mathbf S$, esto indica que
$R(\mathbf x)$ recorre el intervalo $[1,3]$: alcanza su máximo en la dirección
del vector propio a $45^\circ$ y su mínimo en la del vector propio a
$135^\circ$. Toda dirección intermedia combina los valores propios $1$ y $3$ en
proporción al cuadrado de sus coordenadas propias.

<!--en:9fcb735f-->
Maximizar sobre subespacios recupera también todos los valores propios
intermedios: el *teorema de Courant-Fischer* establece que
$\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$, el
mayor cociente de Rayleigh garantizado sobre todos los subespacios $U$ de
dimensión $j$ (el ejercicio
:exref:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`d guía los pasos
de la demostración).

<!--en:77548198-->
Dos aplicaciones de los valores propios extremos reaparecen a lo largo de este
libro. Primero, para cualquier matriz $\mathbf A$, el mayor cociente de Rayleigh
de $\mathbf A^\top\mathbf A$ es
$\max_{\mathbf x\neq\mathbf 0}\|\mathbf A\mathbf x\|^2/\|\mathbf x\|^2$, el
cuadrado del mayor factor por el que $\mathbf A$ puede estirar un vector.
Segundo, consideremos el descenso de gradiente sobre una función cuadrática
convexa $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf A\mathbf x$ con
$\mathbf A\succ0$, cuya actualización es
$\mathbf x\leftarrow(\mathbf I-\eta\mathbf A)\mathbf x$. Por la
:eqref:`eq_mdl-eig-power-expansion`, cada coordenada propia se multiplica por
$1-\eta\lambda_i$ en cada paso, de modo que la iteración converge desde
cualquier punto inicial si y solo si $|1-\eta\lambda_i|<1$ para todo $i$, es
decir, $0<\eta<2/\lambda_{\max}$. El mayor valor propio acota así el tamaño de
paso (es la constante de suavidad $L$ de la
:numref:`sec_mdl-gradient-based-optimization`), y para tamaños de paso
$\eta\le1/\lambda_{\max}$ el menor valor propio determina la tasa de contracción
más lenta, $1-\eta\lambda_{\min}$. Su cociente $\lambda_{\max}/\lambda_{\min}$
es el número de condición de $\mathbf A$, que la
:numref:`subsec_mdl-condition-number` generaliza a matrices arbitrarias.

<!--en:5f778ebe-->
### Covarianza muestral y ley de Marchenko-Pastur

<!--en:1a59b3bd-->
Cuando buscamos estructura en datos de alta dimensión, examinamos los mayores
valores propios de la matriz de covarianza muestral. Sin embargo, para juzgar
qué valores propios son realmente grandes, primero necesitamos una referencia:
¿qué aspecto tienen los valores propios cuando los datos no contienen ninguna
estructura? Supongamos que extraemos $n$ muestras de ruido puro en $d$
dimensiones, con coordenadas independientes de media $0$ y varianza $1$ (de modo
que la covarianza real es $\mathbf I$), y las apilamos como filas de
$\mathbf X\in\mathbb R^{n\times d}$. ¿Se agrupan cerca de $1$ los valores
propios de la covarianza muestral $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$?
Para cualquier vector unitario $\mathbf w$, el cociente de Rayleigh
$\mathbf w^\top\mathbf C\mathbf w$ es la varianza muestral de los datos
proyectados sobre $\mathbf w$. Por consiguiente, los valores propios extremos de
$\mathbf C$ son las varianzas muestrales en las direcciones de mayor y menor
variabilidad: precisamente las magnitudes que el análisis de componentes
principales interpreta como estructura (:numref:`subsec_mdl-pca`).

<!--en:7d4bb3e7-->
Sorprendentemente, *no* se agrupan cerca de $1$. Hagamos tender
$d,n\to\infty$ manteniendo fija la *relación de aspecto* $c=d/n\le1$. Entonces
el histograma de valores propios de $\mathbf C$ converge a una densidad
determinista con soporte en el intervalo

<!--en:76069afe-->
conocido como el *grueso de Marchenko-Pastur* (en inglés, Marchenko-Pastur
bulk) :cite:`Marchenko.Pastur.1967`, y siempre que el ruido tenga un cuarto
momento finito, los valores propios extremos convergen exactamente a sus bordes.
Cuando $c>1$, la matriz $\mathbf C$ tiene rango como máximo $n<d$, por lo que al
menos $d-n$ valores propios son idénticamente cero además del grueso. Incluso
con cuatro muestras por dimensión ($c=1/4$), los valores propios del ruido puro
se extienden por todo el intervalo $[0.25,2.25]$: la varianza muestral en la
dirección aleatoria más pronunciada supera el doble de la varianza real,
mientras que en la más tenue es solo una cuarta parte. Con $n=4000$ y $d=1000$,
este límite asintótico es ya sorprendentemente preciso. Comprobémoslo.

<!--en:96dd23cd-->
En cada ejecución, el menor y el mayor valor propio caen a unas pocas centésimas
de los bordes predichos, $0.25$ y $2.25$. Cualquier valor propio situado dentro
de este grueso es indistinguible del ruido puro; solo un valor propio claramente
por encima del borde superior aporta indicios de estructura real. El ejercicio
:exref:`ex_mdl-eigendecomposition-spiked-covariance` examina cuán intensa debe
ser una señal para que su valor propio escape del grueso.

<!--en:293d28b6-->
En toda esta sección dimos por sentadas dos cosas: que realmente podemos
calcular los valores propios de una matriz, y que esos valores propios describen lo
que hacen sus potencias tras un puñado de pasos tan bien como tras muchos. Para
matrices grandes y para matrices lejos de ser simétricas, ninguna de las dos
suposiciones es segura. La :numref:`sec_mdl-spectra-in-practice` aborda ambas
cuestiones.

<!--en:30ac03ff-->
## Resumen

<!--en:fbf997b0-->
En coordenadas de vectores propios, una matriz diagonalizable actúa como una
lista de escalares, $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$,
lo que explica su aplicación repetida en cadenas de Markov, redes lineales
profundas y descenso de gradiente sobre funciones cuadráticas. Existe una base
de vectores propios completa sobre $\mathbb C$ si y solo si la multiplicidad
geométrica de cada valor propio coincide con su multiplicidad algebraica; en
caso contrario, los bloques de Jordan introducen factores polinómicos en $k$
que pueden provocar un crecimiento transitorio, mientras que los pares
complejos conjugados corresponden a una rotación y un escalado en un plano
invariante. Las matrices simétricas reales evitan ambos inconvenientes: siempre
tienen valores propios reales y una base de vectores propios ortonormal. Sus
formas cuadráticas se convierten en sumas ponderadas de cuadrados, de modo que
los signos de los valores propios determinan si la matriz es definida positiva
y los valores propios extremos son los extremos del cociente de Rayleigh. Por
último, los valores propios de una covarianza muestral de ruido puro se
extienden por el intervalo de Marchenko-Pastur, por lo que solo los valores
propios situados por encima del borde superior del grueso indican una
estructura real.

<!--en:2294243a-->
## Ejercicios

<!--en:bd59a684-->
1. **Traza, determinante y carácter definido.** Las identidades de la
   :eqref:`eq_mdl-det-eig` y la :eqref:`eq_mdl-tr-eig` determinan ambos
   valores propios de una matriz de $2\times2$ a partir de su suma y su
   producto.
    1. Halle los valores propios de
       $\left(\begin{smallmatrix}4&1\\1&4\end{smallmatrix}\right)$ solo a
       partir de su traza y su determinante, sin formar el polinomio
       característico. A continuación, halle sus vectores propios. Haga lo
       mismo para la matriz $\mathbf P$ del navegante, cuya traza es $5/4$ y
       cuyo determinante es $1/4$.
    1. Demuestre que una matriz simétrica de $2\times2$ es definida positiva
       si y solo si su traza y su determinante son ambos positivos. ¿Qué
       condiciones de signo sobre la traza y el determinante caracterizan que
       sea semidefinida positiva?
    1. Cada una de las matrices
       $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$,
       $\left(\begin{smallmatrix}1&2\\2&1\end{smallmatrix}\right)$ y
       $\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ es la
       hessiana de la función cuadrática
       $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ en su punto
       crítico $\mathbf{0}$. Utilice (b) para decidir para cada $f$ si el
       origen es un mínimo estricto, un mínimo no estricto o un punto de
       silla. Para el punto de silla, indique una dirección a lo largo de la
       cual $f$ decrece.
    1. Demuestre que el factor de Cholesky $\mathbf{L}$ de
       $\left(\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\right)$ tiene como
       elementos diagonales $\sqrt a$ y $\sqrt{(ac-b^2)/a}$. ¿Por qué
       coinciden las condiciones para que exista un factor con diagonal
       positiva con el criterio de (b)?
   :exlabel:`ex_mdl-eigendecomposition-trace-determinant`

<!--en:3db8ce94-->
1. **Rango y valores propios nulos.** En esta sección se muestra que el rango
   de una matriz diagonalizable es igual al número de sus valores propios no
   nulos, contados con multiplicidad.
    1. Halle el rango y los valores propios de
       $\mathbf{N}=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$.
       ¿Qué paso del argumento para matrices diagonalizables falla en el caso
       de $\mathbf{N}$?
    1. Sea $g_0$ la multiplicidad geométrica del valor propio $0$ de una
       matriz $\mathbf{A}$ de $n\times n$, con $g_0=0$ cuando $0$ no es valor
       propio. Demuestre que $\operatorname{rank}\mathbf{A}=n-g_0$ para toda
       matriz cuadrada. Concluya que el rango es al menos igual al número de
       valores propios no nulos contados con multiplicidad algebraica, con
       igualdad si y solo si el valor propio $0$ no es defectuoso.
    1. Los *valores singulares* de una matriz son
       $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$, las raíces
       cuadradas de los valores propios de la matriz semidefinida positiva
       $\mathbf A^\top\mathbf A$. Halle los valores singulares de $\mathbf{N}$
       y del bloque de Jordan $\mathbf{J}_m(0)$ de la
       :numref:`subsec_mdl-jordan`. Compare el número de valores singulares no
       nulos con el rango y con el número de valores propios no nulos.
   :exlabel:`ex_mdl-eigendecomposition-rank-zero-eigenvalues`

<!--en:5aa1e4c1-->
1. **La matriz de centrado.** Sea $\mathbf{1}\in\mathbb{R}^n$ el vector de
   unos y $\mathbf{H}=\mathbf{I}-\tfrac1n\mathbf{1}\mathbf{1}^\top$.
    1. Demuestre que $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ es semidefinida
       positiva; para ello, escriba
       $\mathbf{x}^\top(n\mathbf{I}-\mathbf{1}\mathbf{1}^\top)\mathbf{x}$ como
       una suma de cuadrados de las diferencias $x_i-x_j$. A continuación,
       halle todos los valores propios de
       $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ y sus vectores propios.
    1. Demuestre que $\mathbf{H}$ es simétrica y cumple
       $\mathbf{H}^2=\mathbf{H}$, y deduzca sus valores propios y su rango a
       partir de (a).
    1. Sean las filas de $\mathbf{X}\in\mathbb{R}^{n\times d}$ un conjunto de
       $n$ muestras. Al restar la media muestral a cada fila se obtiene
       $\mathbf{H}\mathbf{X}$, de modo que la covarianza muestral es
       $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{H}\mathbf{X}$. Demuestre que
       $\mathbf{C}\succeq0$ y $\operatorname{rank}\mathbf{C}\le n-1$. ¿Cuántos
       valores propios nulos tiene como mínimo la covarianza muestral de
       embeddings de dimensión $512$ calculada a partir de un minilote de
       $256$ ejemplos? Este es el caso $c=d/n>1$ de la
       :numref:`subsec_mdl-sample-covariance-mp`. ¿Qué operaciones sobre
       $\mathbf{C}$ descarta esta situación?

   *Adaptado de Gilbert Strang,
   [MIT 18.065 Problem Sets](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/cd4c57b7e61b8ca9fdd3511a30aca052_MIT18_065S18PSets.pdf),
   problemas de la lección 13, problema 4.*
   :exlabel:`ex_mdl-eigendecomposition-centering-matrix`

<!--en:be95b9c1-->
1. [code] **Exactitud de los valores propios calculados.** ● El algoritmo que
   subyace a `np.linalg.eigvals` es estable hacia atrás: devuelve los valores
   propios exactos de una matriz $\mathbf{A}+\mathbf{E}$ con
   $\|\mathbf{E}\|_2$ del orden de $\epsilon_{\textrm{mach}}\|\mathbf{A}\|_2$,
   donde $\epsilon_{\textrm{mach}}\approx2.2\times10^{-16}$ en precisión doble
   :cite:`Golub.Van-Loan.1996`. Una pequeña perturbación puede desplazar un
   valor propio defectuoso en una potencia fraccionaria de $\varepsilon$.
    1. Sean $\mathbf{e}_1,\ldots,\mathbf{e}_m$ los vectores de la base
       canónica. Demuestre que
       $\mathbf{J}_m(\lambda)+\varepsilon\,\mathbf{e}_m\mathbf{e}_1^\top$, que
       sitúa $\varepsilon$ en la esquina inferior izquierda del bloque de
       Jordan, tiene los valores propios $\lambda+\varepsilon^{1/m}\omega$,
       donde $\omega$ recorre las raíces $m$-ésimas de la unidad.
    1. Para $m=1,\ldots,4$, forme $\mathbf{Q}\mathbf{J}_m(2)\mathbf{Q}^\top$
       con una matriz ortogonal $\mathbf{Q}$ obtenida de la factorización QR
       de una matriz gaussiana, y registre la mediana sobre $20$ realizaciones
       aleatorias de $\max_i|\hat\lambda_i-2|$ para los valores propios
       calculados $\hat\lambda_i$. Compárela con
       $\epsilon_{\textrm{mach}}^{1/m}$. Repita el procedimiento con la matriz
       simétrica $\mathbf{Q}(2\mathbf{I})\mathbf{Q}^\top$.
    1. Sean $\mathbf{A}$ y $\mathbf{E}$ matrices simétricas. Utilice la
       proposición de Rayleigh de la :numref:`subsec_mdl-rayleigh` para
       demostrar que
       $\lambda_{\max}(\mathbf{A}+\mathbf{E})\le\lambda_{\max}(\mathbf{A})+\|\mathbf{E}\|_2$
       y
       $\lambda_{\min}(\mathbf{A}+\mathbf{E})\ge\lambda_{\min}(\mathbf{A})-\|\mathbf{E}\|_2$.
       ¿Cómo explica esto el resultado simétrico de (b)?
    1. Demuestre el teorema de Courant-Fischer
       $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$
       para una matriz simétrica $\mathbf A$ con
       $\lambda_1\ge\cdots\ge\lambda_n$. Para la cota superior, interseque $U$
       con $\operatorname{span}(\mathbf v_j,\ldots,\mathbf v_n)$, que tiene
       dimensión $n-j+1$, de modo que la intersección es al menos una recta;
       para la cota inferior, tome
       $U=\operatorname{span}(\mathbf v_1,\ldots,\mathbf v_j)$. Deduzca la
       desigualdad de Weyl
       $|\lambda_j(\mathbf A+\mathbf E)-\lambda_j(\mathbf A)|\le\|\mathbf E\|_2$
       para todo $j$, que extiende (c) a todos los valores propios.
   :exlabel:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`

<!--en:cb98fd12-->
1. [code] **Picos por encima del grueso.** ● La
   :numref:`subsec_mdl-sample-covariance-mp` trata el grueso de
   Marchenko-Pastur como el intervalo de los valores propios de ruido puro.
   Suponga que los datos contienen una dirección real: las $n$ muestras tienen
   coordenadas gaussianas independientes de varianza $1$, salvo la primera
   coordenada, cuya varianza es $1+\beta$. Cuando $n\to\infty$ con $c=d/n$
   fijo, :citet:`Baik.Silverstein.2006` demuestran que el mayor valor propio
   de $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{X}$ converge a

   $$
   \lambda_{\max}\to\begin{cases}(1+\sqrt c)^2, & \beta\le\sqrt c,\\
   (1+\beta)\left(1+c/\beta\right), & \beta>\sqrt c.\end{cases}
   $$

    1. Para $n=2000$ y $d=500$, calcule el mayor valor propio de $\mathbf{C}$
       para $\beta\in\{0,0.3,0.5,0.7,1,2\}$, promediado sobre cinco
       realizaciones aleatorias, y compárelo con la predicción.
    1. Fije $d=500$ y $\beta=0.4$. Utilice la fórmula para hallar el tamaño de
       muestra $n$ por encima del cual el mayor valor propio sale del grueso.
       A continuación, aumente el número de muestras para
       $n\in\{500,1000,2000,4000,8000\}$ y compare el mayor valor propio con
       el borde del grueso, con la predicción y con el mayor valor propio para
       $\beta=0$ con el mismo $n$. ¿Por qué resulta difícil apreciar la
       separación en $n=4000$?
    1. En la práctica, se conservan las componentes principales cuyos valores
       propios superan el borde del grueso. ¿Qué valor debe alcanzar la
       varianza de una dirección cuando $c=1/4$ para conservarla? ¿Cuántas
       muestras por dimensión se necesitan para detectar una dirección cuya
       varianza supera a las demás en un $10\%$?
   :exlabel:`ex_mdl-eigendecomposition-spiked-covariance`

<!--en:74216e99-->
[Discusiones](https://d2l.discourse.group/t/411)

<!--en:91071da4-->
[Discusiones](https://d2l.discourse.group/t/1086)

<!--en:d25e7816-->
[Discusiones](https://d2l.discourse.group/t/1087)

<!--en:d25e7816-2-->
[Discusiones](https://d2l.discourse.group/t/1087)

<!--en:0ad021f7-->
Descomposiciones en valores propios<br>**vectores propios · diagonalización y potencias de matrices · espectros defectuosos y complejos · teorema espectral · formas cuadráticas**

<!--en:07e092c7-->
::: {.slide title="Aplicación repetida de matrices: ¿adónde lleva P⁵⁰?"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:51515f10-->
- **Transformaciones lineales iteradas en aprendizaje automático:** Las redes lineales profundas aplican $\mathbf{W}^{50}\mathbf{x}$, el descenso de gradiente sobre una cuadrática actualiza los errores mediante $(\mathbf{I} - \eta\mathbf{H})^k$ y las cadenas de Markov iteran matrices de transición $\mathbf{p}_{k+1} = \mathbf{P}\mathbf{p}_k$.

<!--en:b931c8b8-->
- **Un navegante aleatorio entre dos páginas:** Desde la página 1, clic a la 1 o a la 2 con probabilidad $1/2$ cada una; desde la página 2, regreso a la 1 con probabilidad $1/4$ o permanencia con $3/4$:
  $$\mathbf{P} = \begin{bmatrix}1/2 & 1/4 \\ 1/2 & 3/4\end{bmatrix}$$

<!--en:a5bc4ceb-->
- **Estabilización rápida:** Partiendo de $\mathbf{p}_0 = (1, 0)$, las iteraciones pasan por $(0.5, 0.5)$ $\to$ $(0.375, 0.625)$ $\to$ $(0.344, 0.656)$. Los vectores propios explican tanto el límite como la tasa de convergencia exacta.

<!--en:d1b9821f-->
::: {.slide title="Vectores propios: direcciones que una matriz solo estira"}

<!--en:55623f5d-->
[Definición fundamental]{.kicker}

<!--en:16d1c86a-->
- **Ecuación de par propio ($\mathbf{v} \neq \mathbf{0}$):** Un vector no nulo $\mathbf{v}$ es un *vector propio* de $\mathbf{A}$ con *valor propio* $\lambda$ si $\mathbf{A}$ actúa sobre $\mathbf{v}$ como una multiplicación escalar pura:
  $$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$$

<!--en:5700a82a-->
- **Pares propios de la matriz del navegante:** $\mathbf{P}(1, 2) = 1\cdot(1, 2)$ (dirección estacionaria, $\lambda_1 = 1$) y $\mathbf{P}(1, -1) = \tfrac{1}{4}(1, -1)$ (dirección de error decreciente, $\lambda_2 = 1/4$).

<!--en:66b1f7ef-->
- **Direcciones sin rotación frente a ejes de estiramiento máximo:** Los vectores propios marcan direcciones que *no rotan*; coinciden con los ejes de la elipse imagen de la circunferencia unitaria en matrices simétricas, pero no en matrices generales.

<!--en:fc67d781-->
::: {.slide title="Cálculo de valores propios mediante det(A − λI) = 0"}

<!--en:a7d96a6e-->
[Polinomio característico]{.kicker}

<!--en:9220199f-->
- **Condición de singularidad:** Al reescribir $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ como $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ se ve que existe un vector propio no nulo $\mathbf{v}$ si y solo si $\mathbf{A} - \lambda\mathbf{I}$ es singular:
  $$p(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I}) = 0$$

<!--en:9ed3f91b-->
- **Ejemplo de $2 \times 2$ (matriz del navegante):** $\det(\mathbf{P} - \lambda\mathbf{I}) = (\tfrac{1}{2}-\lambda)(\tfrac{3}{4}-\lambda) - \tfrac{1}{8} = \lambda^2 - \tfrac{5}{4}\lambda + \tfrac{1}{4} = (\lambda - 1)(\lambda - \tfrac{1}{4})$, con raíces $\lambda_1 = 1$ y $\lambda_2 = 1/4$.

<!--en:7a873051-->
- **Cálculo de los espacios propios:** Sustituir $\lambda_1 = 1$ en $(\mathbf{P} - \mathbf{I})\mathbf{v} = \mathbf{0}$ da $-\tfrac{1}{2}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_1 = (1, 2)$; sustituir $\lambda_2 = 1/4$ da $\tfrac{1}{4}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_2 = (1, -1)$.

<!--en:5c8470bc-->
::: {.slide title="Cómo calculan las bibliotecas los valores propios en la práctica"}

<!--en:6b28b2b8-->
[Métodos numéricos de valores propios]{.kicker}

<!--en:dc9d14ac-->
- **Nunca resolver $p(\lambda) = 0$ directamente:** Para $n \ge 5$ no existe una fórmula cerrada por radicales, y las raíces de un polinomio son catastróficamente sensibles al redondeo en los coeficientes.

<!--en:827cdce7-->
- **Semejanza ortogonal iterativa (QR / Schur):** Los algoritmos aplican $\mathbf{A}_{k+1} = \mathbf{Q}_k^\top\mathbf{A}_k\mathbf{Q}_k$ para anular los elementos fuera de la diagonal conservando los valores propios.

<!--en:b023b24c-->
- **Lectura triangular:** Una vez en forma triangular superior, $\det(\mathbf{U} - \lambda\mathbf{I}) = \prod_i (u_{ii} - \lambda)$ muestra todos los valores propios en la diagonal.

<!--en:91f67ff8-->
::: {.slide title="La diagonalización convierte potencias de matrices en escalares"}

<!--en:68039e91-->
[Diagonalización]{.kicker}

<!--en:75bae96a-->
- **Factorización en base de vectores propios ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$):** Apilar $n$ vectores propios independientes como columnas de $\mathbf{V}$ produce $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$.

<!--en:b4aabba2-->
- **Cancelación telescópica de potencias:** Los pares interiores $\mathbf{V}^{-1}\mathbf{V} = \mathbf{I}$ se cancelan en $\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}$, de modo que $\mathbf{A}^k\mathbf{x} = \sum_{i=1}^n c_i\lambda_i^k\mathbf{v}_i$ ($\mathbf{c} = \mathbf{V}^{-1}\mathbf{x}$).

<!--en:c67927b8-->
- **Forma cerrada del navegante:** $\mathbf{p}_k = \tfrac{1}{3}(1, 2) + \tfrac{2}{3}(\tfrac{1}{4})^k(1, -1) \to (1/3, 2/3)$ al dividirse el error por $4$ en cada clic.

<!--en:dd43fd2c-->
::: {.slide title="Verificación del desarrollo cerrado en vectores propios"}

<!--en:5efedb90-->
[Diagonalización en código]{.kicker}

<!--en:4b09123a-->
Cincuenta multiplicaciones de matrices $\mathbf{P}^{50}\mathbf{p}_0$ y la fórmula de potencias escalares $\sum_i c_i \lambda_i^{50}\mathbf{v}_i$ coinciden hasta la precisión de máquina, y los errores consecutivos se dividen por $4$ en cada paso:

<!--en:e940118e-->
**Funciones generales de matrices:** El mismo procedimiento en la base de vectores propios define la inversa $\mathbf{A}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^{-1}\mathbf{V}^{-1}$ (cuando todos los $\lambda_i \neq 0$) y la exponencial de matriz $e^{\mathbf{A}t} = \mathbf{V}e^{\boldsymbol{\Lambda}t}\mathbf{V}^{-1}$ para ecuaciones diferenciales en tiempo continuo $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$.

<!--en:e9430aeb-->
::: {.slide title="Invariantes de semejanza: traza y determinante"}

<!--en:4aaadf4b-->
[Semejanza e invariantes]{.kicker}

<!--en:df7b6c5b-->
- **Independencia de la base:** Las matrices semejantes $\mathbf{A}' = \mathbf{B}\mathbf{A}\mathbf{B}^{-1}$ comparten exactamente el mismo polinomio característico $\det(\mathbf{A} - \lambda\mathbf{I}) = \prod_{i=1}^n (\lambda_i - \lambda)$.

<!--en:a9366444-->
- **Identidades de traza y determinante:** $\operatorname{tr}\mathbf{A} = \sum_{i=1}^n \lambda_i$ y $\det\mathbf{A} = \prod_{i=1}^n \lambda_i$ se cumplen para toda matriz cuadrada.

<!--en:4ec40e25-->
- **Atajo de $2 \times 2$:** $p(\lambda) = \lambda^2 - (\operatorname{tr}\mathbf{A})\lambda + \det\mathbf{A} = 0$.

<!--en:57c0eb7c-->
::: {.slide title="Los valores propios distintos garantizan independencia"}

<!--en:9852fda4-->
[Multiplicidad y diagonalizabilidad]{.kicker}

<!--en:7aac4cfe-->
- **Valores propios distintos $\implies$ vectores propios independientes:** La demostración por dependencia mínima al aplicar $\mathbf{A} - \lambda_m\mathbf{I}$ muestra que $n$ valores propios distintos siempre diagonalizan $\mathbf{A}$.

<!--en:76573358-->
- **Cota de multiplicidad ($1 \le g(\lambda) \le a(\lambda)$):** La multiplicidad geométrica $g(\lambda) = \dim\ker(\mathbf{A} - \lambda\mathbf{I})$ nunca supera la multiplicidad como raíz $a(\lambda)$.

<!--en:989bd8ce-->
- **Criterio de diagonalizabilidad:** $\mathbf{A}$ es diagonalizable sobre $\mathbb{C}$ si y solo si $g(\lambda) = a(\lambda)$ para todo valor propio $\lambda$.

<!--en:6da75ed7-->
::: {.slide title="Matrices defectuosas: el cizallamiento carece de base propia"}

<!--en:230650df-->
[Cuando la diagonalización falla]{.kicker}

<!--en:4f08bac6-->
- **Raíz repetida ($\lambda = 1$ dos veces):** Para el cizallamiento horizontal $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, $\det(\mathbf{T} - \lambda\mathbf{I}) = (1 - \lambda)^2 = 0$, de modo que la multiplicidad algebraica es $a(1) = 2$.

<!--en:78bf7c71-->
- **Una sola dirección propia ($g(1) = 1$):** Resolver $(\mathbf{T} - \mathbf{I})\mathbf{v} = \left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf{v} = \mathbf{0}$ impone $v_2 = 0$ y deja solo el eje horizontal $\operatorname{span}\{(1, 0)\}$.

<!--en:d8a2e493-->
- **Deriva lineal bajo potencias:** Como $g(1) < a(1)$, $\mathbf{T}$ es *defectuosa*; sus potencias $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ crecen linealmente en $k$ aunque $\lambda = 1$.

<!--en:227feb56-->
::: {.slide title="Los bloques de Jordan multiplican λᵏ por un polinomio en k"}

<!--en:0f2d91f9-->
[Forma normal de Jordan]{.kicker}

<!--en:abd93422-->
- **Bloque de Jordan ($\mathbf{J}_m(\lambda) = \lambda\mathbf{I} + \mathbf{N}$):** El desplazamiento nilpotente $\mathbf{N}^m = \mathbf{0}$ produce $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$.

<!--en:cd5fe572-->
- **Amplificación transitoria:** Con $\lambda = 0.99$, $k(0.99)^{k-1}$ sube hasta $37.0$ en $k = 100$ antes de decaer.

<!--en:123cc1fe-->
::: {.slide title="Los bloques de Jordan multiplican λᵏ por un polinomio en k (cont.)"}

<!--en:0f2d91f9-2-->
[Forma normal de Jordan]{.kicker}

<!--en:b8d52b9d-->
::: {.slide title="Los valores propios complejos codifican rotación y escalado"}

<!--en:7a8e3bc2-->
[Espectros complejos en matrices reales]{.kicker}

<!--en:98e9804b-->
- **Plano invariante real:** Separar $\mathbf{A}(\mathbf{u} + i\mathbf{v}) = (a + ib)(\mathbf{u} + i\mathbf{v})$ en partes real e imaginaria da $\mathbf{B}^{-1}\mathbf{A}\mathbf{B} = r\mathbf{R}_\theta$ en la base $\mathbf{B} = [\mathbf{v}\;\;\mathbf{u}]$.

<!--en:7ad9bf2b-->
- **Módulo y ángulo:** Escala por $r = \sqrt{a^2 + b^2}$ y rota un ángulo $\theta = \arg(a + ib)$.

<!--en:c1f34002-->
- **Matriz de ejemplo $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$:** $\lambda = 2 \pm i = \sqrt{5}\,e^{\pm i\,26.6^\circ}$.

<!--en:1da9503e-->
::: {.slide title="Espirales elípticas de la matriz de ejemplo A"}

<!--en:241031c3-->
[Espectros complejos en código]{.kicker}

<!--en:001bb5f3-->
Extraer las partes real e imaginaria del vector propio complejo transforma $\mathbf{A}$ en el bloque exacto $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$, mientras que las coordenadas estándar muestran cocientes de normas no uniformes en cada paso:

<!--en:a23ab865-->
::: {.slide title="Espirales elípticas de la matriz de ejemplo A (cont.)"}

<!--en:241031c3-2-->
[Espectros complejos en código]{.kicker}

<!--en:23094045-->
**Por qué los cocientes por paso oscilan entre $1.4$ y $3.5$:** La rotación con escalado solo es uniforme en la base no ortogonal $(\mathbf{v}, \mathbf{u})$; en coordenadas estándar, las iteraciones trazan una espiral sobre elipses inclinadas cuya media geométrica de crecimiento se estabiliza en $\sqrt{5} \approx 2.236$.

<!--en:ae095b18-->
::: {.slide title="Tres comportamientos elementales de las matrices cuadradas reales"}

<!--en:52fed4ce-->
[Síntesis de la forma de Jordan real]{.kicker}

<!--en:a5f7d86b-->
- **1. Valores propios reales distintos:** Escalado exponencial puro $\lambda_i^k$ a lo largo de ejes reales (matriz del navegante $\mathbf{P}$, matriz simétrica $\mathbf{S}$).

<!--en:8d9b3577-->
- **2. Bloque de Jordan defectuoso:** Deriva o crecimiento transitorio de tipo polinomio por exponencial $k\lambda^{k-1}$ (cizallamiento $\mathbf{T}$, $\mathbf{J}_2(0.99)$).

<!--en:366a9ee5-->
- **3. Par complejo conjugado:** Rotación con escalado $r^k\mathbf{R}_{k\theta}$ en un plano 2D invariante (matriz de ejemplo $\mathbf{A}$).

<!--en:31c29a8e-->
::: {.slide title="El teorema espectral para matrices simétricas reales"}

<!--en:c572779f-->
[Matrices simétricas]{.kicker}

<!--en:934f22cc-->
- **Teorema espectral ($\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** Valores propios reales $\boldsymbol{\Lambda}$ y vectores propios ortonormales $\mathbf{V}^\top\mathbf{V} = \mathbf{I}$.

<!--en:2831ea0a-->
- **Parte (i), $\lambda$ real:** $\lambda\|\mathbf{v}\|^2 = \mathbf{v}^*\mathbf{A}\mathbf{v} = \bar{\lambda}\|\mathbf{v}\|^2 \implies \lambda \in \mathbb{R}$.

<!--en:c65b9c45-->
- **Parte (ii), $\mathbf{v}_i$ ortogonales:** $(\lambda - \mu)\mathbf{u}^\top\mathbf{v} = 0 \implies \mathbf{u} \perp \mathbf{v}$ para $\lambda \neq \mu$.

<!--en:15632d1d-->
::: {.slide title="Demostración inductiva y geometría del teorema espectral"}

<!--en:c572779f-2-->
[Matrices simétricas]{.kicker}

<!--en:061efea5-->
- **Demostración, parte (iii) (inducción en el complemento ortogonal):** Dado un vector propio unitario $\mathbf{v}_1$ de $\mathbf{A}$, la simetría mantiene invariante el subespacio de dimensión $(n-1)$ dado por $U = \mathbf{v}_1^\perp$, porque $\mathbf{x} \perp \mathbf{v}_1 \implies (\mathbf{A}\mathbf{x})^\top\mathbf{v}_1 = \mathbf{x}^\top(\mathbf{A}\mathbf{v}_1) = \lambda_1(\mathbf{x}^\top\mathbf{v}_1) = 0$.

<!--en:dc98e144-->
- **Restricción a $U$:** Elegir una base ortonormal $\mathbf{Q} \in \mathbb{R}^{n \times (n-1)}$ de $U$ produce una matriz simétrica más pequeña de $(n-1) \times (n-1)$, $\mathbf{C} = \mathbf{Q}^\top\mathbf{A}\mathbf{Q}$, cuya base de vectores propios ortonormales completa $\mathbf{V} = [\mathbf{v}_1\;\;\mathbf{Q}\mathbf{V}']$.

<!--en:3a880094-->
- **Geometría de rotación, escalado y rotación:** Como $\mathbf{V}^{-1} = \mathbf{V}^\top$, aplicar una matriz simétrica $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ rota los ejes propios ortonormales sobre los ejes estándar ($\mathbf{V}^\top$), estira cada eje por $\lambda_i$ ($\boldsymbol{\Lambda}$) y rota de vuelta ($\mathbf{V}$).

<!--en:de6b2b71-->
- **Ejemplo de matriz simétrica $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$:** Los vectores propios unitarios $(1, 1)/\sqrt{2}$ ($\lambda_1 = 3$) y $(1, -1)/\sqrt{2}$ ($\lambda_2 = 1$) son mutuamente ortogonales y se alinean directamente con los semiejes de la elipse de salida.

<!--en:328c3b8e-->
::: {.slide title="Formas cuadráticas y matrices definidas positivas"}

<!--en:12555027-->
[Formas cuadráticas]{.kicker}

<!--en:38094e0a-->
- **Suma de cuadrados en coordenadas propias:** Sustituir $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ e $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ desacopla cualquier forma cuadrática simétrica:
  $$\mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y} = \sum_{i=1}^n \lambda_i\,y_i^2 = \sum_{i=1}^n \lambda_i (\mathbf{v}_i^\top\mathbf{x})^2$$

<!--en:472b6319-->
- **Carácter definido según los signos de los valores propios:**
  - *Definida positiva* ($\mathbf{A} \succ 0$, cuenco): $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0$ para todo $\mathbf{x} \neq \mathbf{0} \iff$ todos los $\lambda_i > 0$.
  - *Semidefinida positiva* ($\mathbf{A} \succeq 0$, surco): $\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0$ para todo $\mathbf{x} \iff$ todos los $\lambda_i \ge 0$.
  - *Indefinida* (silla de montar): valores propios $\lambda_i$ de signos mixtos.

<!--en:bb2fce15-->
::: {.slide title="Matrices de Gram, hessianas y prueba de Cholesky"}

<!--en:1e9896d3-->
[Matrices definidas positivas en ML]{.kicker}

<!--en:1337be84-->
- **Dónde aparecen las matrices PD y PSD en el aprendizaje profundo:**
  - *Matrices de Gram y de covarianza:* Para cualquier $\mathbf{X}$, $\mathbf{x}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{x} = \|\mathbf{X}\mathbf{x}\|^2 \ge 0$, luego $\mathbf{X}^\top\mathbf{X} \succeq 0$, y $\mathbf{X}^\top\mathbf{X} \succ 0 \iff \mathbf{X}$ tiene rango columna completo.
  - *Mínimos locales estrictos:* En un punto crítico $\nabla f(\mathbf{x}^\star) = \mathbf{0}$, una hessiana PD $\nabla^2 f(\mathbf{x}^\star) \succ 0$ acota inferiormente el término de Taylor de segundo orden por $\tfrac{1}{2}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$.
  - *Factorización de Cholesky ($\mathbf{A} = \mathbf{L}\mathbf{L}^\top$):* Comprobar si existe un factor de Cholesky triangular inferior $\mathbf{L}$ con diagonal positiva es la prueba numérica más rápida para $\mathbf{A} \succ 0$ y genera gaussianas correlacionadas $\mathbf{L}\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{A})$.

<!--en:ba99387b-->
::: {.slide title="El cociente de Rayleigh acota el estiramiento cuadrático"}

<!--en:d2aaf5d0-->
[Caracterización variacional]{.kicker}

<!--en:89916bcc-->
- **Promedio convexo de valores propios:** Para $\mathbf{x}$ unitario ($\mathbf{y} = \mathbf{V}^\top\mathbf{x}$), $R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} = \sum_{i=1}^n \lambda_i y_i^2 \in [\lambda_{\min}, \lambda_{\max}]$.

<!--en:16caa032-->
- **Estiramiento máximo:** En $\mathbf{A}^\top\mathbf{A}$, $\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|^2 = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) = \|\mathbf{A}\|_2^2$.

<!--en:5a86c1fe-->
- **Límite del descenso de gradiente:** En $\tfrac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x}$, $|1 - \eta\lambda_i| < 1$ exige $0 < \eta < 2/\lambda_{\max}$.

<!--en:8604b65e-->
::: {.slide title="Ruido en la covarianza muestral: ley de Marchenko-Pastur"}

<!--en:05948379-->
[Estadística en alta dimensión]{.kicker}

<!--en:23b0ae88-->
- **Grueso de Marchenko-Pastur:** Para $n$ muestras de ruido puro en $\mathbb{R}^d$ ($c = d/n$), los valores propios de $\mathbf{C} = \tfrac{1}{n}\mathbf{X}^\top\mathbf{X}$ se extienden sobre $[(1 - \sqrt{c})^2, (1 + \sqrt{c})^2]$ ($[0.25, 2.25]$ con $c = 1/4$).

<!--en:96172acd-->
- **Detección de señal:** Solo los valores propios que superan $(1 + \sqrt{c})^2$ reflejan estructura real en los datos.

<!--en:ccc614e8-->
::: {.slide title="Repaso de conceptos: valores propios, potencias y carácter definido"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:097cb772-->
1. **Valores propios a partir de la traza y el determinante:** Una matriz de $2 \times 2$ tiene $\operatorname{tr}\mathbf{A} = 8$ y $\det\mathbf{A} = 15$. ¿Cuáles son sus valores propios?

<!--en:2ec0b02b-->
2. **Dos formas de comprobar el carácter definido positivo:** Sin calcular las raíces de $p(\lambda)$, dar dos demostraciones independientes de que $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ es estrictamente definida positiva.

<!--en:0e8baef2-->
3. **Deficiencia de rango cuando $d > n$:** Si se calcula una matriz de covarianza muestral $\mathbf{C}$ de $512 \times 512$ a partir de un minilote de $n = 256$ embeddings centrados, ¿cuántos valores propios nulos debe tener $\mathbf{C}$ como mínimo?

<!--en:349c6fac-->
**Respuestas:**
**1.** Raíces de $\lambda^2 - 8\lambda + 15 = (\lambda - 3)(\lambda - 5) = 0$, luego $\lambda_1 = 5$ y $\lambda_2 = 3$.
**2.** (i) $\operatorname{tr}\mathbf{S} = 4 > 0$ y $\det\mathbf{S} = 3 > 0$, por lo que ambos valores propios reales son positivos; (ii) al completar el cuadrado se obtiene $\mathbf{x}^\top\mathbf{S}\mathbf{x} = x_1^2 + x_2^2 + (x_1 + x_2)^2 > 0$ para todo $\mathbf{x} \neq \mathbf{0}$.
**3.** Centrar $256$ filas deja un rango de a lo sumo $n - 1 = 255$, por lo que $\mathbf{C}$ tiene al menos $512 - 255 = 257$ valores propios nulos y no se puede invertir sin regularización.

<!--en:b878817b-->
::: {.slide title="Resumen: descomposiciones en valores propios"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:4617f689-->
| Concepto | Forma matemática | Propiedad clave / Papel en el aprendizaje profundo |

<!--en:b33c887e-->
| **Par propio y polinomio** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$, $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$ | Direcciones invariantes escaladas por $\lambda$; $\operatorname{tr}\mathbf{A} = \sum_i \lambda_i$ y $\det\mathbf{A} = \prod_i \lambda_i$ |

<!--en:bbd9fc94-->
| **Diagonalización y potencias** | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$, $\mathbf{A}^k\mathbf{x} = \sum_i c_i \lambda_i^k \mathbf{v}_i$ | Existe si y solo si $g(\lambda) = a(\lambda)$ para todo $\lambda$; desacopla la dinámica a $k$ pasos en potencias escalares |

<!--en:69f87fcb-->
| **Casos defectuosos y complejos** | $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$, $\lambda = r e^{\pm i\theta}$ | La falta de vectores propios causa crecimiento transitorio $k\lambda^{k-1}$; los pares complejos rotan y escalan un plano 2D |

<!--en:ce6541e9-->
| **Teorema espectral** | $\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ | Toda matriz simétrica real tiene valores propios reales y una base de vectores propios ortonormal ($\mathbf{V}^{-1} = \mathbf{V}^\top$) |

<!--en:4ce070cf-->
| **Forma cuadrática y Rayleigh** | $\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_i \lambda_i y_i^2$, $R(\mathbf{x}) \in [\lambda_{\min}, \lambda_{\max}]$ | $\mathbf{A} \succ 0 \iff$ todos los $\lambda_i > 0$; acota el tamaño de paso del descenso de gradiente a $\eta < 2/\lambda_{\max}$ |

<!--en:f8d35536-->
| **Grueso de Marchenko-Pastur** | $\lambda(\tfrac{1}{n}\mathbf{X}^\top\mathbf{X}) \in [(1-\sqrt{c})^2, (1+\sqrt{c})^2]$ | Los valores propios muestrales de ruido puro se extienden según $c = d/n$; solo los picos sobre $(1+\sqrt{c})^2$ son señal |
