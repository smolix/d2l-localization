<!--en:7def598f-->
# Descomposición en valores singulares y aproximación de bajo rango

<!--en:215fd002-->
En la :numref:`sec_mdl-eigendecompositions` vimos cómo la descomposición en valores propios describe una matriz cuadrada en función de las direcciones que se limita a estirar, y convierte las potencias de una matriz en simples potencias de números. Sin embargo, la mayoría de las matrices del aprendizaje profundo no son así. Una matriz de pesos transforma entradas de una anchura en salidas de otra, y una matriz de datos tiene una fila por ejemplo y una columna por característica. Ninguna de ellas se aplica repetidamente sobre su propia salida, ni tiene por qué ser cuadrada. Incluso cuando una matriz *es* cuadrada, los valores propios pueden fallarnos. La matriz de cizallamiento (en inglés, shear) $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ es *defectuosa*, pues tiene una única dirección de vector propio allí donde el plano necesita dos, y en la :numref:`sec_mdl-spectra-in-practice` encontramos una matriz cuya sexta potencia estira un vector diez veces aunque sus dos valores propios sean menores que 1. Necesitamos una factorización que exista para *toda* matriz, mida el estiramiento directamente e indique cuán pocos números bastan para aproximar bien una matriz grande.

<!--en:20b036c5-->
Una fotografía concreta facilita apreciar este último requisito. Una imagen en escala de grises de un gato, de $400\times500$ píxeles, no es más que una matriz de 200 000 números. Como cualquier matriz, puede escribirse como una suma de piezas de rango uno, cada una formada por el producto exterior de una sola columna y una sola fila. Sorprendentemente, solo veinte piezas bien elegidas (18 020 números, es decir, el 9 % de los datos originales) reproducen la fotografía con un error relativo de apenas un 8 % (:numref:`fig_mdl-la-eckart-young`). ¿Qué veinte piezas lo logran? ¿Podrían hacerlo mejor otras veinte? Esa misma pregunta aparece en todo el aprendizaje profundo: indica cuántos parámetros necesita un adaptador de ajuste fino (en inglés, fine-tuning) para un modelo grande y qué direcciones de un conjunto de datos merece realmente la pena conservar.

<!--en:ed208837-->
La idea clave consiste en dejar de exigir que una sola base sirva a la vez para las entradas y para las salidas. Si permitimos una base ortonormal para el espacio de entrada y otra distinta para el espacio de salida, *toda* matriz se reduce a una lista de estiramientos independientes y no negativos $\sigma_1\ge\sigma_2\ge\cdots\ge0$. A partir de esa única lista podemos leer el rango de una matriz, su mejor aproximación de bajo rango, el análisis de componentes principales, las soluciones de mínimos cuadrados y la sensibilidad de un sistema lineal a los errores de medición. Recordemos que en la :numref:`sec_linear-algebra` se introdujeron dos formas de medir el tamaño de una matriz: la norma de Frobenius $\|\mathbf{A}\|_F$ (la raíz cuadrada de la suma de los cuadrados de sus elementos) y la norma espectral $\|\mathbf{A}\|_2$ (el mayor factor por el que $\mathbf{A}$ puede estirar un vector unitario). En esta sección, ambas se convierten en funciones sencillas de los valores singulares $\sigma_i$.

<!--en:e200037c-->
Dos resultados principales sostienen lo que sigue: la existencia de la descomposición en valores singulares (en inglés, singular value decomposition, SVD) para cualquier matriz, y el teorema de Eckart-Young, que garantiza que truncar la descomposición ofrece la mejor aproximación de cada rango. A partir de ahí, la pseudoinversa y el número de condición se deducen en unas pocas líneas. La subsección final conecta estas herramientas con el aprendizaje profundo moderno y puede omitirse en una primera lectura. Todos los experimentos numéricos siguientes usan NumPy; a lo largo de la sección, $\mathbf{T}$ denota la matriz de cizallamiento y $\mathbf{A}$ denota una matriz general, salvo indicación en contrario.

<!--en:606d4afb-->
## La descomposición en valores singulares

<!--en:77b308ce-->
### La factorización y su geometría

<!--en:cbeef8ae-->
En la :numref:`sec_linear-algebra` vimos que la matriz simétrica $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ transforma la circunferencia unitaria en una elipse cuyos semiejes siguen sus vectores propios $(1,1)$ y $(-1,1)$, con semilongitudes 3 y 1. Sorprendentemente, una matriz *no simétrica* también transforma la circunferencia unitaria en una elipse (o la aplana en un segmento de recta si la matriz es singular), como demostraremos en breve. La diferencia es que las direcciones ortogonales de entrada que caen sobre los ejes de esta elipse ya no coinciden con esos mismos ejes. En su lugar hay dos marcos ortonormales, uno para el espacio de entrada y otro para el espacio de salida, y la descomposición en valores singulares identifica ambos.

<!--en:58ba3010-->
**Teorema (descomposición en valores singulares).** *Toda matriz real $\mathbf{A}$ de $m\times n$ se puede escribir como*

<!--en:065d86f6-->
*donde $\mathbf{U}\in\mathbb{R}^{m\times m}$ y $\mathbf{V}\in\mathbb{R}^{n\times n}$ son ortogonales ($\mathbf{U}^\top\mathbf{U}=\mathbf{I}$, $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$) y $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ es nula salvo los elementos no negativos $\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ en su diagonal principal.* Las columnas $\mathbf{v}_i$ de $\mathbf{V}$ son los *vectores singulares derechos*, las columnas $\mathbf{u}_i$ de $\mathbf{U}$ son los *vectores singulares izquierdos* y los elementos diagonales $\sigma_i$ son los *valores singulares*.

<!--en:5901abc9-->
En términos geométricos, *toda* matriz, sea cual sea su forma, es una transformación ortogonal seguida de un estiramiento diagonal y de una segunda transformación ortogonal. Al escribir $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$ y leer la columna $i$, la acción queda explícita dirección por dirección:

<!--en:c94a78ec-->
Cada dirección de entrada $\mathbf{v}_i$ se lleva a la dirección de salida correspondiente $\mathbf{u}_i$, estirada en un factor $\sigma_i$; cuando $n>m$, las direcciones de entrada sobrantes $\mathbf{v}_{m+1},\ldots,\mathbf{v}_n$ se anulan. Al leer la :eqref:`eq_mdl-svd` de derecha a izquierda, la aplicación de $\mathbf{A}$ a un vector $\mathbf{x}$ se desarrolla en tres etapas:

<!--en:63fa7c68-->
1. $\mathbf{V}^\top$ rota la entrada para que cada vector singular derecho $\mathbf{v}_i$ se alinee con el eje coordenado $\mathbf{e}_i$;

<!--en:5db33b8b-->
2. $\boldsymbol{\Sigma}$ estira el eje $i$ por un factor $\sigma_i$ y, cuando $m\ne n$, añade coordenadas nulas o descarta las sobrantes para ajustarse a la dimensión de salida;

<!--en:82aeabb5-->
3. $\mathbf{U}$ rota los ejes estirados para que el eje $i$ apunte a lo largo de $\mathbf{u}_i$.

<!--en:5d3fac5f-->
Aquí, «rotación» es una forma abreviada y cómoda de referirse a una transformación ortogonal, que también puede incluir una reflexión.

<!--en:ab918194-->
La :numref:`fig_mdl-la-svd-action` ilustra estas tres etapas para el cizallamiento $\mathbf{T}$. Sus valores singulares son $\sigma_1=1.618$ y $\sigma_2=0.618$; el primer vector singular derecho $\mathbf{v}_1$ apunta a $58.3^\circ$ por encima del eje $x$, mientras que su dirección imagen $\mathbf{u}_1$ apunta a $31.7^\circ$. Como los marcos de entrada y de salida difieren, $\mathbf{U}\ne\mathbf{V}$. Deduciremos estos valores exactos en la :numref:`subsec_mdl-svd-via-ata`.

<!--en:a0bb0486-->
![El cizallamiento $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ actuando sobre la circunferencia unitaria, leído de izquierda a derecha: $\mathbf{V}^\top$ rota en $-58.3^\circ$, $\boldsymbol{\Sigma}$ estira en $\varphi=1.618$ a lo largo de $x$ y en $1/\varphi=0.618$ a lo largo de $y$, y $\mathbf{U}$ rota en $31.7^\circ$. El marco de entrada $\{\mathbf{v}_i\}$ y el marco de salida $\{\mathbf{u}_i\}$ difieren.](../img/mdl-la-svd-action.svg)

<!--en:23e082e8-->
En $n$ dimensiones, las mismas tres etapas deforman la esfera unitaria en un elipsoide cuyos semiejes son los vectores $\sigma_i\mathbf{u}_i$. Si solo $r<n$ de las direcciones de entrada tienen valores singulares positivos, las $n-r$ direcciones restantes se anulan y la imagen es un elipsoide plano de dimensión $r$ contenido en el espacio generado por $\mathbf{u}_1,\ldots,\mathbf{u}_r$.

<!--en:7671f562-->
**Formas compacta y reducida.** Sea $r$ el número de valores singulares positivos (en la :numref:`subsec_mdl-svd-subspaces` comprobaremos que $r$ es precisamente el rango de $\mathbf{A}$). Todas las filas y columnas de $\boldsymbol{\Sigma}$ más allá de las $r$ primeras son nulas, por lo que los vectores singulares asociados a ellas no aportan nada al producto. Al eliminar esos elementos nulos se obtiene la *SVD compacta*, $\mathbf{A}=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$, donde $\mathbf{U}_r\in\mathbb{R}^{m\times r}$ y $\mathbf{V}_r\in\mathbb{R}^{n\times r}$ contienen los $r$ primeros vectores singulares y $\boldsymbol{\Sigma}_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$. Entre la forma completa y la compacta se sitúa la *SVD reducida* (en inglés, thin SVD), la forma que las bibliotecas numéricas devuelven por defecto cuando se solicita, que conserva $\min(m,n)$ columnas en $\mathbf{U}$ y $\mathbf{V}$ y sigue registrando los valores singulares nulos cuando $r<\min(m,n)$. Para una matriz de $3\times2$ con rango 2, los factores completos tienen formas $3\times3$, $3\times2$ y $2\times2$, mientras que los factores de la SVD reducida tienen formas $3\times2$, $2\times2$ y $2\times2$ (que aquí coinciden con la SVD compacta porque la matriz tiene rango columna completo). Las formas completa y reducida difieren siempre que la matriz no sea cuadrada, y la reducida y la compacta siempre que sea de rango deficiente. La :numref:`fig_mdl-la-svd-forms` representa una matriz de $6\times4$ con rango 3, para la cual las tres formas difieren.

<!--en:3e459e71-->
![Formas de los factores de la SVD de una matriz de $m\times n$ con rango $r$, dibujadas a escala para $m=6$, $n=4$ y $r=3$: (a) completa, (b) reducida, (c) compacta y (d) la suma diádica de $r$ términos de rango uno. Los cuadrados rellenos en la diagonal de $\boldsymbol{\Sigma}$ son valores singulares positivos y el cuadrado discontinuo es un valor singular nulo. Las partes discontinuas de $\mathbf{U}$ y $\mathbf{V}^\top$ solo multiplican ceros de $\boldsymbol{\Sigma}$, por lo que cada forma más pequeña descarta algunas de ellas sin alterar el producto.](../img/mdl-la-svd-forms.svg)

<!--en:d0680536-->
**La suma diádica.** Al desarrollar el producto de la SVD compacta columna por fila, $\mathbf{A}$ se expresa como una suma ponderada de matrices de rango uno, llamadas a menudo *díadas*:

<!--en:2ecf1d3f-->
Cada término $\mathbf{u}_i\mathbf{v}_i^\top$ es el producto exterior de una dirección de salida y una dirección de entrada, escalado por su valor singular, y los términos ya aparecen ordenados de mayor a menor peso. Para el cizallamiento, $\mathbf{T}=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top+\varphi^{-1}\,\mathbf{u}_2\mathbf{v}_2^\top$, lo que descompone la matriz en una pieza de peso $1.618$ y una segunda de peso $0.618$. Conservar solo las piezas de mayor peso es la idea que sustenta la aproximación de bajo rango en la :numref:`subsec_mdl-eckart-young`.

<!--en:6c4b9b93-->
### Existencia

<!--en:4670fa6f-->
¿De dónde provienen los valores $\sigma_i$ y los vectores $\mathbf{v}_i$ y $\mathbf{u}_i$? ¿Y por qué resultan ortonormales las direcciones de salida? El teorema espectral de la :numref:`subsec_mdl-spectral-theorem` garantiza que toda matriz simétrica tiene una base ortonormal de vectores propios con valores propios reales. Podemos aplicarlo a la *matriz de Gram* $\mathbf{A}^\top\mathbf{A}$, la matriz de $n\times n$ formada por los productos escalares entre las columnas de $\mathbf{A}$. Esta matriz es simétrica y semidefinida positiva (:numref:`subsec_mdl-psd`), porque $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$ para todo vector $\mathbf{x}$.

<!--en:7a0e69fe-->
**Demostración de la :eqref:`eq_mdl-svd` (existencia).** Por el teorema espectral, $\mathbf{A}^\top\mathbf{A}$ tiene una base ortonormal de vectores propios $\mathbf{v}_1,\ldots,\mathbf{v}_n$ con valores propios $\lambda_1\ge\cdots\ge\lambda_n$. Todo valor propio es no negativo porque $\lambda_i=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\|\mathbf{A}\mathbf{v}_i\|^2$. Definimos

<!--en:41a4e115-->
Así, los valores singulares son las raíces cuadradas de los valores propios de la matriz de Gram, y $r$ cuenta los positivos. Para cada $i\le r$, definimos $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$. La comprobación crucial es que estos vectores transformados resultan automáticamente ortonormales, lo cual se deduce de que $\mathbf{v}_j$ es un vector propio de $\mathbf{A}^\top\mathbf{A}$ y de que los vectores $\mathbf{v}_i$ son ortonormales:

<!--en:0ec35a98-->
La ortonormalidad del marco de entrada se transmite, pues, directamente a través de $\mathbf{A}^\top\mathbf{A}$ al marco de salida. A continuación comprobamos las dimensiones. Como los $r$ vectores ortonormales $\mathbf{u}_1,\ldots,\mathbf{u}_r$ pertenecen a $\mathbb{R}^m$, tenemos $r\le m$, y como hay $n$ valores propios en total, $r\le n$; por tanto, $r\le\min(m,n)$ y $\lambda_i=0$ para todo $i>r$. Completamos $\mathbf{u}_1,\ldots,\mathbf{u}_r$ hasta formar una base ortonormal $\mathbf{u}_1,\ldots,\mathbf{u}_m$ de $\mathbb{R}^m$ (por ejemplo, aplicando Gram-Schmidt a cualquier completación). Para $r<i\le n$, $\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$, de modo que $\mathbf{A}\mathbf{v}_i=\mathbf{0}$. Al comparar $\mathbf{A}\mathbf{V}$ con $\mathbf{U}\boldsymbol{\Sigma}$ columna por columna, la columna $i$ de $\mathbf{U}\boldsymbol{\Sigma}$ es $\sigma_i\mathbf{u}_i$ para $i\le\min(m,n)$ (que se anula cuando $i>r$) y $\mathbf{0}$ para $i>m$ (donde $\boldsymbol{\Sigma}$ no tiene elemento diagonal). En todos los casos, la columna $i$ de $\mathbf{A}\mathbf{V}$ coincide con la columna $i$ de $\mathbf{U}\boldsymbol{\Sigma}$. Por consiguiente, $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$, y al multiplicar por la derecha por $\mathbf{V}^\top=\mathbf{V}^{-1}$ obtenemos $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$. $\blacksquare$

<!--en:9d92fdeb-->
Esta demostración es también una receta: diagonalizar la matriz simétrica $\mathbf{A}^\top\mathbf{A}$, extraer raíces cuadradas para obtener los valores singulares y transformar los vectores propios mediante $\mathbf{A}$ para conseguir los vectores singulares izquierdos.

<!--en:44f04639-->
Resolvamos a mano el caso del cizallamiento para ver cada paso en acción. Para $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, la matriz de Gram es $\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$. Tiene traza 3 y determinante 1, por lo que su polinomio característico es $\lambda^2-3\lambda+1$, cuyos valores propios son $(3\pm\sqrt5)/2$. Al introducir la razón áurea $\varphi=(1+\sqrt5)/2$, que satisface $\varphi^2=\varphi+1$, estos valores propios se simplifican con elegancia a $\varphi^2$ y $\varphi^{-2}$. Los valores singulares son, por tanto, $\sigma_1=\varphi\approx1.618$ y $\sigma_2=1/\varphi\approx0.618$, y su producto es $1=|\det\mathbf{T}|$.

<!--en:d8f7618b-->
Ahora calculamos los vectores singulares. Para el primer vector singular derecho $(x,y)$, la primera fila de $(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ es $(1-\varphi^2)x+y=0$; al usar $\varphi^2-1=\varphi$ obtenemos $y=\varphi x$, de modo que $\mathbf{v}_1\propto(1,\varphi)$. Al aplicar $\mathbf{T}$ resulta $\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\,(\varphi,1)$, por lo que $\mathbf{u}_1\propto(\varphi,1)$. Ambos vectores tienen longitud $\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$, lo que da $\mathbf{v}_1\approx(0.526,0.851)$ con un ángulo de $\arctan\varphi=58.3^\circ$ y $\mathbf{u}_1\approx(0.851,0.526)$ a $31.7^\circ$. El segundo par se obtiene por ortogonalidad, $\mathbf{v}_2=(-\varphi,1)/\sqrt{\varphi+2}$ y $\mathbf{u}_2=(-1,\varphi)/\sqrt{\varphi+2}$, y efectivamente $\mathbf{T}\mathbf{v}_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}_2$, ya que $(1-\varphi)\varphi=-1$. Tanto $\mathbf{V}$ como $\mathbf{U}$ son rotaciones $\mathbf{R}_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{smallmatrix}\right)$, así que el cizallamiento se factoriza como

<!--en:47393a35-->
Geométricamente, el cizallamiento rota el plano $-58.3^\circ$, lo estira por un factor $1.618$ a lo largo del eje $x$ y $0.618$ a lo largo del eje $y$, y lo vuelve a rotar solo $31.7^\circ$. Los dos ángulos suman $90^\circ$ porque $\mathbf{u}_1$ no es más que $\mathbf{v}_1$ con sus coordenadas intercambiadas, lo que refleja la simetría $\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$ para la matriz de intercambio $\mathbf{J}=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$.

<!--en:36678fdf-->
¿Coincide `np.linalg.svd` de NumPy con nuestro cálculo a mano? Como los vectores singulares solo quedan determinados salvo el signo (:numref:`subsec_mdl-svd-uniqueness`), la celda siguiente guarda la matriz de cizallamiento en `A` y primero fija los signos para que $\mathbf{u}_1$ quede en el primer cuadrante y $\mathbf{U}$ sea una rotación propia.

<!--en:1e2c6b65-->
Coincide: la biblioteca devuelve $\varphi$ y $1/\varphi$ junto con las dos rotaciones de la :eqref:`eq_mdl-shear-svd`.

<!--en:88c7593a-->
La misma construcción funciona sin cambios para una matriz rectangular. Consideremos la matriz de $3\times2$ con filas $(3,1)$, $(1,3)$ y $(0,2)$. Su matriz de Gram es $\left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, con valores propios $12\pm\sqrt{40}$. La celda siguiente ejecuta directamente los tres pasos de la demostración (vectores propios de $\mathbf{A}^\top\mathbf{A}$, raíces cuadradas y $\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$) y compara el resultado con `np.linalg.svd`.

<!--en:7c62d6a9-->
Ambos caminos producen $\sigma_1=\sqrt{12+\sqrt{40}}\approx4.281$ y $\sigma_2=\sqrt{12-\sqrt{40}}\approx2.382$. Como garantizaba la demostración, los vectores transformados $\mathbf{u}_i$ resultan ortonormales, y tanto $\mathbf{U}$ como $\mathbf{V}$ coinciden con la salida de la biblioteca salvo el signo.

<!--en:a244dc02-->
### Unicidad y máximo estiramiento

<!--en:a52a07e5-->
¿Es única la SVD de una matriz? Los *valores* singulares siempre son únicos, porque son las raíces cuadradas de los valores propios de $\mathbf{A}^\top\mathbf{A}$, que $\mathbf{A}$ determina por completo. Los *vectores* singulares, en cambio, tienen tres tipos de libertad:

<!--en:ceb306e0-->
* Para un valor singular $\sigma_i>0$ simple (no repetido), la única elección posible es un cambio conjunto de signo $(\mathbf{u}_i,\mathbf{v}_i)\to(-\mathbf{u}_i,-\mathbf{v}_i)$. Ambos vectores deben cambiar de signo juntos, porque invertir solo uno infringiría $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$.

<!--en:9390dce3-->
* Para un valor singular repetido $\sigma>0$ con conjunto de índices $\mathcal{I}$, las columnas $\mathbf{V}_{\mathcal I}$ se pueden rotar mediante cualquier matriz ortogonal $\mathbf{Q}$ del tamaño adecuado para obtener $\mathbf{V}_{\mathcal I}\mathbf{Q}$, siempre que $\mathbf{U}_{\mathcal I}$ se rote con la *misma* $\mathbf{Q}$ a fin de conservar $\mathbf{U}_{\mathcal I}=\mathbf{A}\mathbf{V}_{\mathcal I}/\sigma$.

<!--en:e4ef4b12-->
* Para $\sigma=0$, los vectores del espacio nulo $\mathbf{v}_{r+1},\ldots,\mathbf{v}_n$ y los del espacio nulo izquierdo $\mathbf{u}_{r+1},\ldots,\mathbf{u}_m$ se pueden rotar de forma totalmente independiente, ya que no aparecen en la suma diádica (:eqref:`eq_mdl-svd-dyadic`).

<!--en:c52651fe-->
Esta libertad explica por qué dos bibliotecas numéricas, o incluso la misma biblioteca en dos máquinas distintas, pueden devolver signos opuestos para los vectores singulares, y por qué nuestras celdas de código fijan una convención de signos antes de imprimir los vectores.

<!--en:96cb4a17-->
Más allá de factorizar $\mathbf{A}$, el mayor valor singular tiene un significado geométrico directo: es el mayor factor por el cual $\mathbf{A}$ puede estirar cualquier vector unitario,

<!--en:544416cb-->
Esto se deduce de inmediato de la proposición de Rayleigh de la :numref:`subsec_mdl-rayleigh`, según la cual, sobre los vectores unitarios $\mathbf{x}$, la forma cuadrática $\mathbf{x}^\top\mathbf{S}\mathbf{x}$ de una matriz simétrica $\mathbf{S}$ alcanza su máximo en su vector propio principal, con un valor igual a su mayor valor propio. Al tomar $\mathbf{S}=\mathbf{A}^\top\mathbf{A}$, vemos que $\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$ se maximiza en $\mathbf{x}=\mathbf{v}_1$ con valor $\lambda_1=\sigma_1^2$. Así, $\sigma_1$ es precisamente la norma espectral $\|\mathbf{A}\|_2$ de la :numref:`sec_linear-algebra`: para el cizallamiento, ningún vector unitario se estira más de $\varphi=1.618$, y $\mathbf{v}_1$ alcanza ese estiramiento. Los demás valores singulares resuelven el mismo problema de maximización una vez descartados los vectores singulares derechos anteriores, un procedimiento llamado *deflación*: $\sigma_k=\max\{\|\mathbf{A}\mathbf{x}\| : \|\mathbf{x}\|=1,\ \mathbf{x}\perp\mathbf{v}_1,\ldots,\mathbf{v}_{k-1}\}$. De hecho, el ejercicio :exref:`ex_mdl-svd-low-rank-norms-singular-values`a invierte esta lógica y construye toda la SVD únicamente a partir del estiramiento máximo, sin invocar el teorema espectral.

<!--en:f6f86406-->
### Valores singulares y valores propios

<!--en:4d90fcfb-->
¿Cómo se relacionan los valores singulares con los valores propios? Al sustituir la :eqref:`eq_mdl-svd` en las dos matrices de Gram y usar $\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ y $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$, obtenemos

<!--en:d41030c0-->
Ambas expresiones son descomposiciones en valores propios de matrices simétricas: los vectores singulares derechos son los vectores propios de $\mathbf{A}^\top\mathbf{A}$, los vectores singulares izquierdos son los vectores propios de $\mathbf{A}\mathbf{A}^\top$ y los cuadrados $\sigma_i^2$ son los valores propios no nulos que comparten ambas matrices de Gram. Cuando $\mathbf{A}$ es simétrica y semidefinida positiva, su SVD y su descomposición en valores propios coinciden, con $\mathbf{U}=\mathbf{V}$.

<!--en:e2f37a27-->
Para cualquier otra matriz, sin embargo, ambas descomposiciones difieren, y es un error frecuente suponer que los valores singulares coinciden con los módulos de los valores propios. Consideremos la matriz que usamos como ejemplo a lo largo del capítulo, $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$, cuyos valores propios son $2\pm i$, ambos de módulo $\sqrt5\approx2.236$ (:numref:`sec_mdl-eigendecompositions`). Su matriz de Gram $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ tiene traza 15 y determinante 25, de donde se obtiene $\sigma_{1,2}^2=(15\pm5\sqrt5)/2$ y, por tanto, $\sigma_{1,2}=(5\pm\sqrt5)/2\approx3.618,\,1.382$, lejos de $2.236$. Aun así, una identidad limpia vincula ambas listas para toda matriz cuadrada:

<!--en:ed9397d1-->
La primera igualdad se cumple porque las matrices ortogonales tienen determinante $\pm1$, y la segunda porque el determinante es el producto de todos los valores propios. Para una matriz de $2\times2$ con un par conjugado de valores propios de módulo común $|\lambda|$, esto obliga a que $|\lambda|=\sqrt{\sigma_1\sigma_2}$; aquí, en efecto, $\sqrt{3.618\cdot1.382}=\sqrt5$. Esta identidad también recupera la interpretación geométrica de volumen del determinante vista en la :numref:`sec_mdl-linear-maps`: las rotaciones conservan el área, de modo que el estiramiento diagonal $\boldsymbol{\Sigma}$ explica todo el cambio de área, y nuestra matriz de ejemplo transforma el cuadrado unitario en un paralelogramo de área $3.618\cdot1.382=5$.

<!--en:94ab5a4e-->
**Cálculo de la SVD en la práctica.** Aunque nuestra demostración de existencia construye la SVD a partir de $\mathbf{A}^\top\mathbf{A}$, las bibliotecas numéricas nunca forman ese producto. Formar $\mathbf{A}^\top\mathbf{A}$ eleva al cuadrado el número de condición (:numref:`subsec_mdl-condition-number`), lo que puede borrar los valores singulares pequeños en aritmética de punto flotante. En su lugar, las bibliotecas aplican transformaciones ortogonales directamente a $\mathbf{A}$ para reducirla a forma bidiagonal (bidiagonalización de Golub-Kahan) y luego diagonalizan esa matriz bidiagonal :cite:`Golub.Van-Loan.1996`.

<!--en:a148c0ea-->
### Los cuatro subespacios fundamentales

<!--en:739aeb42-->
¿Qué entradas anula $\mathbf{A}$ y qué salidas puede alcanzar? En la :numref:`sec_mdl-linear-maps` llamamos a estos conjuntos espacio nulo y espacio columna, y definimos el rango como el número de columnas linealmente independientes. Como $\mathbf{U}$ y $\mathbf{V}$ son invertibles, multiplicar por ellas no altera ninguna dimensión, de modo que $\operatorname{rank}\mathbf{A}=\operatorname{rank}\boldsymbol{\Sigma}$, que es el recuento de los elementos diagonales no nulos:

<!--en:37dfcf75-->
En otras palabras, el rango cuenta las direcciones que sobreviven sin anularse. Combinado con una tolerancia de redondeo (véase más abajo), contar los valores singulares es la forma numéricamente más fiable de determinar el rango. Tiene un costo mayor que la eliminación gaussiana, pero es mucho más estable: una perturbación $\mathbf{E}$, como un error de redondeo en punto flotante, no desplaza ningún valor singular en más de $\|\mathbf{E}\|_2$ (desigualdad de Weyl en la :numref:`subsec_mdl-eckart-young`). Por tanto, cabe fiarse de una brecha clara entre valores singulares grandes y diminutos.

<!--en:8c328207-->
Mejor aún: dividir los vectores singulares en el índice $r$ proporciona bases ortonormales explícitas para los cuatro subespacios fundamentales de $\mathbf{A}$ directamente a partir de la suma diádica (:eqref:`eq_mdl-svd-dyadic`):

<!--en:b076611e-->
* El **espacio columna** (imagen) de $\mathbf{A}$ es $\operatorname{span}\{\mathbf{u}_1,\ldots,\mathbf{u}_r\}$, porque toda salida $\mathbf{A}\mathbf{x}=\sum_{i\le r}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i$ es una combinación lineal de estos vectores, y cada uno se alcanza mediante $\mathbf{u}_i=\mathbf{A}(\mathbf{v}_i/\sigma_i)$.

<!--en:0e5550ad-->
* El **espacio nulo** de $\mathbf{A}$ es $\operatorname{span}\{\mathbf{v}_{r+1},\ldots,\mathbf{v}_n\}$, porque según la misma fórmula $\mathbf{A}\mathbf{x}=\mathbf{0}$ se cumple si y solo si $\mathbf{v}_i^\top\mathbf{x}=0$ para todo $i\le r$ (los vectores $\mathbf{u}_i$ son independientes y los valores $\sigma_i$ son positivos), lo que significa que $\mathbf{x}$ es ortogonal a $\mathbf{v}_1,\ldots,\mathbf{v}_r$.

<!--en:fa36ab35-->
* El **espacio fila** (espacio columna de $\mathbf{A}^\top$) es $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_r\}$ y el **espacio nulo izquierdo** (espacio nulo de $\mathbf{A}^\top$) es $\operatorname{span}\{\mathbf{u}_{r+1},\ldots,\mathbf{u}_m\}$; esto se obtiene al aplicar los mismos dos argumentos a $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$, que intercambia los papeles de los vectores $\mathbf{u}_i$ y $\mathbf{v}_i$.

<!--en:d299833e-->
Esto ofrece una imagen muy clara de cualquier transformación lineal. El espacio de entrada se divide en dos partes ortogonales: el espacio fila de dimensión $r$ y el espacio nulo de dimensión $(n-r)$. Del mismo modo, el espacio de salida se divide en el espacio columna de dimensión $r$ y el espacio nulo izquierdo de dimensión $(m-r)$. Sobre el espacio fila, $\mathbf{A}$ lleva cada $\mathbf{v}_i$ a $\sigma_i\mathbf{u}_i$, una biyección sobre el espacio columna; todo lo que pertenece al espacio nulo se envía a cero.

<!--en:cfd22fc9-->
Para verlo en el caso no trivial más sencillo, consideremos la matriz singular $\mathbf{B}=\left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ de la :numref:`sec_mdl-linear-maps`. Su matriz de Gram $\left(\begin{smallmatrix}20&10\\10&5\end{smallmatrix}\right)$ tiene valores propios 25 y 0, por lo que $\sigma_1=5$, $\sigma_2=0$ y $r=1$. Los cuatro subespacios son las rectas generadas por

<!--en:32931c56-->
Aquí, el espacio columna es la recta $y=2x$ a lo largo de $\mathbf{u}_1$, y el espacio nulo izquierdo es la recta perpendicular a lo largo de $\mathbf{u}_2$. En el plano de entrada, el espacio nulo es la recta a lo largo de $(1,-2)$, perpendicular a la fila $(2,1)$ que genera el espacio fila. La :numref:`fig_mdl-la-svd-subspaces` ilustra la geometría general; como veremos en la :numref:`subsec_mdl-pseudoinverse`, la pseudoinversa recorre en sentido inverso la biyección del espacio fila al espacio columna.

<!--en:5f330662-->
![Los cuatro subespacios fundamentales. $\mathbf{A}$ aplica el espacio fila $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_r\}$ de forma biyectiva sobre el espacio columna $\operatorname{span}\{\mathbf{u}_1,\dots,\mathbf{u}_r\}$ mediante $\mathbf{v}_i\mapsto\sigma_i\mathbf{u}_i$, y envía el espacio nulo a cero. La pseudoinversa $\mathbf{A}^{+}$ (línea discontinua) recorre la aplicación en sentido inverso, $\sigma_i\mathbf{u}_i\mapsto\mathbf{v}_i$, y envía el espacio nulo izquierdo a cero.](../img/mdl-la-svd-subspaces.svg)

<!--en:4cc5fccf-->
**Rango numérico.** En aritmética de punto flotante no cabe esperar que una matriz matemáticamente de rango deficiente tenga valores singulares literalmente iguales a cero; por lo general, el error de redondeo deja valores diminutos de orden $\epsilon_{\text{mach}}\sigma_1$. En la práctica, el rango se decide, pues, mediante un umbral. La función `np.linalg.matrix_rank` de NumPy cuenta los valores singulares por encima de $\sigma_1\max(m,n)\,\epsilon_{\text{mach}}$, una tolerancia que escala de forma natural tanto con el mayor valor singular como con las dimensiones de la matriz. Veamos qué aspecto tienen en realidad los valores singulares «cero» de una matriz de $4\times4$ con rango 2.

<!--en:f4dd954c-->
Dos valores singulares son de orden uno, mientras que los otros dos son puro ruido de redondeo: $10^{-15}$ o menores, muy por debajo de la tolerancia. Puede ocurrir que el redondeo deje uno de ellos exactamente en cero, pero rara vez ocurre con ambos. Contar ceros exactos daría, por tanto, un rango erróneo, mientras que el umbral recupera el verdadero rango de 2.

<!--en:0074b762-->
## Aproximación de bajo rango

<!--en:a314113a-->
### Mejor aproximación de bajo rango

<!--en:d86b51f8-->
Podemos volver ahora a la fotografía del gato del inicio de la sección: ¿qué
veinte piezas de rango uno conviene conservar? La suma diádica de la
:eqref:`eq_mdl-svd-dyadic` ya ordena las piezas de $\mathbf{A}$ de mayor a menor
peso, por lo que la elección natural consiste en conservar los $k$ primeros
términos. Así obtenemos la *SVD truncada*,

<!--en:aa89522a-->
La matriz $\mathbf{A}_k$ tiene rango como máximo $k$, y almacenarla solo
requiere $k$ valores singulares, $k$ columnas de longitud $m$ y $k$ columnas de
longitud $n$, es decir, un total de $k(m+n+1)$ números en lugar de $mn$. Para
nuestra fotografía de $400\times500$ con $k=20$, esto supone 18 020 números
frente a 200 000. Surgen de inmediato dos preguntas: ¿qué magnitud tiene el
error de aproximación? ¿Podría alguna matriz de rango $k$ más ingeniosa lograr
un resultado aún mejor?

<!--en:93f91be8-->
**Normas matriciales como valores singulares.** Para medir el error de
aproximación necesitamos una norma matricial. La norma de Frobenius de la
:numref:`sec_linear-algebra`, $\|\mathbf{A}\|_F^2=\sum_{ij}a_{ij}^2$, suma los
cuadrados de las longitudes de las columnas de $\mathbf{A}$, que son los
elementos diagonales de $\mathbf{A}^\top\mathbf{A}$; por tanto,
$\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$. Al sustituir
la SVD y aplicar la propiedad cíclica de la traza (:numref:`sec_mdl-linear-maps`)
para desplazar $\mathbf{V}$, obtenemos

<!--en:66067072-->
La norma de Frobenius es, por tanto, la raíz cuadrada de la suma de los
cuadrados de los valores singulares, de donde se deduce de inmediato que
multiplicar por una matriz ortogonal a izquierda o derecha nunca la altera. Para
el cizallamiento, $1+1+0+1=3=\varphi^2+\varphi^{-2}$. Por su parte, la norma
espectral es el mayor valor singular, $\|\mathbf{A}\|_2=\sigma_1$, según la
:eqref:`eq_mdl-sigma1-variational`.

<!--en:c18b13f4-->
Con ambas normas expresadas en función de los valores singulares, podemos
enunciar el teorema central de aproximación del álgebra lineal.

<!--en:93d32511-->
**Teorema (Eckart-Young-Mirsky).** *Sea $\sigma_i=0$ para $i>r$. Para todo
$k\ge0$, el menor error en norma espectral alcanzable por una matriz de rango
como máximo $k$ es*

<!--en:2208ecb1-->
*y el menor error cuadrático de Frobenius es
$\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i>k}\sigma_i^2$.
Ambos mínimos se alcanzan en la SVD truncada $\mathbf{B}=\mathbf{A}_k$.*

<!--en:d4bf4831-->
En resumen, ninguna matriz de rango $k$ supera a la SVD truncada en ninguna de
las dos normas: la mejor aproximación de rango $k$ comete un error igual al
primer valor singular omitido (en norma espectral) o a la energía combinada de
todos los valores singulares omitidos (en norma de Frobenius). Eckart y Young
demostraron el caso de Frobenius :cite:`Eckart.Young.1936`, y Mirsky lo extendió
después a toda norma invariante bajo la multiplicación por matrices ortogonales
a ambos lados :cite:`Mirsky.1960`. Demostramos primero la cota en norma
espectral; la cota de Frobenius se deduce luego con claridad de un ingrediente
adicional, la desigualdad de Weyl, que surge directamente del mismo argumento.

<!--en:fcfbd92f-->
Antes de escribir la demostración general, imaginemos $n=3$ y $k=1$. Cualquier
matriz $\mathbf{B}$ de rango uno colapsa a cero un plano completo de entradas,
mientras que los dos primeros vectores singulares derechos de $\mathbf{A}$
generan otro plano. En $\mathbb{R}^3$, dos planos que pasan por el origen deben
intersecarse al menos en una recta. A lo largo de esa recta, $\mathbf{B}$
produce cero mientras $\mathbf{A}$ estira cada vector al menos por un factor
$\sigma_2$, de modo que $\mathbf{A}-\mathbf{B}$ debe estirar algún vector
unitario al menos por $\sigma_2$ (:numref:`fig_mdl-la-svd-dimension-count`). La
demostración siguiente traslada este recuento de dimensiones a $n$ dimensiones.

<!--en:c04b9e2f-->
![Recuento de dimensiones detrás de Eckart-Young para $n=3$, $k=1$: el plano $\ker\mathbf{B}$ y el plano generado por los dos primeros vectores singulares derechos deben cortarse en una recta. En esa recta $\mathbf{B}$ se anula mientras $\mathbf{A}$ sigue estirando al menos por un factor $\sigma_2$.](../img/mdl-la-svd-dimension-count.svg)

<!--en:900e34e7-->
**Demostración (norma espectral).** *En primer lugar, el truncamiento alcanza
$\sigma_{k+1}$.* El residuo
$\mathbf{A}-\mathbf{A}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ ya
está en forma de SVD compacta con mayor valor singular $\sigma_{k+1}$, por lo
que $\|\mathbf{A}-\mathbf{A}_k\|_2=\sigma_{k+1}$ según la
:eqref:`eq_mdl-sigma1-variational`. Del mismo modo, la
:eqref:`eq_mdl-frobenius-singular` da
$\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$.

<!--en:7357527d-->
*En segundo lugar, ninguna matriz de rango como máximo $k$ puede mejorar esta
cota.* Si $k\ge r$, el error es cero y no hay nada que demostrar; supongamos
entonces $k<r$ y sea $\operatorname{rank}\mathbf{B}\le k$. Por el teorema de
rango-nulidad (:numref:`sec_mdl-linear-maps`), el espacio nulo
$\mathcal{K}=\ker\mathbf{B}$ tiene dimensión al menos $n-k$. Por su parte, el
espacio $\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_{k+1}\}$
generado por los $k+1$ primeros vectores singulares derechos tiene dimensión $k+1$. Como
estas dos dimensiones suman más que $n$, los subespacios deben compartir un
vector no nulo:

<!--en:adafd794-->
donde la igualdad es la fórmula de la dimensión para dos subespacios y la
desigualdad usa $\dim(\mathcal{K}+\mathcal{V})\le n$. (Para verificar la fórmula
de la dimensión, extendemos una base de $\mathcal{K}\cap\mathcal{V}$ por
separado a una base de $\mathcal{K}$ y a una base de $\mathcal{V}$; los vectores
reunidos son linealmente independientes, generan $\mathcal{K}+\mathcal{V}$ y son
en total $\dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}\cap\mathcal{V})$).
Tomemos un vector unitario $\mathbf{x}\in\mathcal{K}\cap\mathcal{V}$ y
desarrollémoslo como $\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$ con
$\sum_i c_i^2=1$. Entonces $\mathbf{B}\mathbf{x}=\mathbf{0}$, y con
$\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ junto con la ortonormalidad de los
$\mathbf{u}_i$,

<!--en:45c3494d-->
Por tanto,
$\|\mathbf{A}-\mathbf{B}\|_2\ge\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|\ge\sigma_{k+1}$.
$\blacksquare$

<!--en:f49f1112-->
Conviene repetir la geometría en una sola frase: cualquier matriz competidora
$\mathbf{B}$ de rango $k$ debe anular al menos una dirección dentro del espacio
generado por los $k+1$ primeros vectores singulares derechos, y $\mathbf{A}$
estira cada dirección de ese espacio generado al menos por $\sigma_{k+1}$. Para
el cizallamiento $\mathbf{T}$ con $k=1$, el truncamiento
$\mathbf{T}_1=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\0.447&0.724\end{smallmatrix}\right)$
tiene un error de $1/\varphi=0.618$ en ambas normas (el residuo tiene rango uno,
por lo que sus normas espectral y de Frobenius coinciden), y ninguna matriz de
rango uno puede acercarse más.

<!--en:6c64e862-->
Para completar el teorema en norma de Frobenius, primero extraemos una
desigualdad general de perturbación a partir de la cota en norma espectral que
acabamos de demostrar.

<!--en:0f64085d-->
**Lema (desigualdad de Weyl para valores singulares).** *Para cualesquiera dos
matrices $\mathbf{X},\mathbf{Y}$ de la misma forma e índices $i,j\ge1$ con
$i+j-1\le\min(m,n)$,*

<!--en:f2c571f5-->
**Demostración.** Sean $\mathbf{X}_{i-1}$ y $\mathbf{Y}_{j-1}$ las SVD truncadas
de la :eqref:`eq_mdl-truncated-svd` (con $\mathbf{X}_0=\mathbf{0}$). Su suma
$\mathbf{X}_{i-1}+\mathbf{Y}_{j-1}$ tiene rango como máximo $i+j-2$, por lo que
aplicar la cota inferior en norma espectral a $\mathbf{X}+\mathbf{Y}$ con
$k=i+j-2$ da
$\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\|\mathbf{X}+\mathbf{Y}-\mathbf{X}_{i-1}-\mathbf{Y}_{j-1}\|_2$.
Por la desigualdad triangular y la parte de alcanzabilidad de Eckart-Young, el
segundo miembro es como máximo
$\|\mathbf{X}-\mathbf{X}_{i-1}\|_2+\|\mathbf{Y}-\mathbf{Y}_{j-1}\|_2=\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y})$.
$\blacksquare$

<!--en:b4337401-->
En palabras, sumar $\mathbf{Y}$ a $\mathbf{X}$ puede elevar el $(i+j-1)$-ésimo
valor singular por encima del $i$-ésimo valor singular de $\mathbf{X}$ a lo sumo
en $\sigma_j(\mathbf{Y})$. Al fijar $j=1$ y aplicar la desigualdad en ambos
sentidos se obtiene que perturbar una matriz mediante $\mathbf{Y}$ no desplaza
ningún valor singular en más de $\|\mathbf{Y}\|_2$ :cite:`Horn.Johnson.2012`; en
el ejercicio :exref:`ex_mdl-svd-low-rank-weyl-perturbation` se desarrollan los
detalles.

<!--en:d75344c7-->
**Demostración (norma de Frobenius).** Aplicamos el lema de Weyl con
$\mathbf{X}=\mathbf{A}-\mathbf{B}$, $\mathbf{Y}=\mathbf{B}$ y $j=k+1$. Como
$\operatorname{rank}\mathbf{B}\le k$, tenemos $\sigma_{k+1}(\mathbf{B})=0$, lo
que da $\sigma_{k+i}(\mathbf{A})\le\sigma_i(\mathbf{A}-\mathbf{B})$ para todo
$i\ge1$. Al elevar al cuadrado, sumar sobre $i$ y aplicar la
:eqref:`eq_mdl-frobenius-singular`,

<!--en:5abcff95-->
cota que alcanza el truncamiento $\mathbf{A}_k$. $\blacksquare$

<!--en:1cadbd57-->
**Unicidad del minimizador.** Una diferencia sutil separa ambas normas. En la
norma espectral, la mejor aproximación de rango $k$ nunca es única cuando
$k\ge1$ y $\sigma_{k+1}>0$: para $\mathbf{A}=\operatorname{diag}(3,2,1)$ y
$k=1$, toda matriz $\mathbf{B}=\operatorname{diag}(3+t,0,0)$ con $|t|\le1$ da
$\|\mathbf{A}-\mathbf{B}\|_2=\max(|t|,2,1)=2=\sigma_2$. En la norma de
Frobenius, en cambio, $\mathbf{A}_k$ es el *único* minimizador siempre que
$\sigma_k>\sigma_{k+1}$ o $\sigma_{k+1}=0$ (en cuyo caso $\mathbf{A}_k=\mathbf{A}$)
:cite:`Golub.Van-Loan.1996`. Esta unicidad es una de las razones por las que el
análisis de componentes principales, que veremos a continuación, se formula en
norma de Frobenius.

<!--en:c4480424-->
Probemos ahora el teorema con nuestra fotografía del gato de $400\times500$. El
teorema de Eckart-Young fija el error espectral de cada truncamiento en
$\sigma_{k+1}$, pero no indica con qué rapidez decaen los valores singulares de
una imagen real ni cuánto peor rinde un competidor natural de rango $k$. La
celda siguiente carga `img/cat1.jpg`, la convierte a escala de grises mediante
los pesos estándar de luminancia para rojo, verde y azul, y construye los
truncamientos con `np.einsum` (que multiplica sus entradas y suma sobre cada
índice omitido tras la flecha; dado que la fila $i$ de `Vt` es
$\mathbf{v}_i^\top$, `'i,mi,in->mn'` calcula la suma diádica).

<!--en:ae5b5bb0-->
El error espectral coincide con $\sigma_{k+1}$ en cada rango, tal como garantiza
el teorema, y el rango 20 almacena solo un 9 % de los números con un error
relativo del 8 %. En la :numref:`fig_mdl-la-eckart-young`, el gato aparece como
una mancha brillante en rango 1, una silueta reconocible con cuatro patas en
rango 5 e inconfundiblemente un gato tumbado boca arriba en rango 20. El panel
izquierdo revela por qué bastan tan pocas piezas: en los cien primeros índices,
los valores singulares decaen aproximadamente según una ley de potencias,
$\sigma_i\propto i^{-1.1}$.

<!--en:af0703e5-->
![Eckart-Young en una fotografía de $400\times500$. Izquierda: los valores singulares decrecen aproximadamente según una ley de potencias (ejes log-log; la banda sombreada marca los veinte conservados en el panel de rango 20). Derecha: los truncamientos $\mathbf{A}_k$ con su error relativo de Frobenius y la fracción $k(m+n+1)/mn$ de los números originales que almacenan.](../img/mdl-la-eckart-young.svg)

<!--en:b59687a6-->
**La proporción de energía.** La fórmula del error de Frobenius ofrece una regla
práctica para elegir $k$. La fracción de la «energía» cuadrática total
$\sum_i\sigma_i^2$ conservada por el truncamiento de rango $k$ es

<!--en:89a75956-->
lo que significa que el error relativo de Frobenius es la raíz cuadrada de uno
menos la proporción de energía. Conservar el 95 % de la energía corresponde así
a un error relativo de $\sqrt{0.05}\approx22\%$, mientras que conservar el 99 %
reduce el error al 10 %. Conviene, sin embargo, interpretar esta proporción con
cuidado. En la fotografía, $\sigma_1^2$ por sí solo concentra el 89 % de la
energía porque una imagen constante tiene rango uno (todas las filas son
idénticas) y el brillo medio de la fotografía es alto, de modo que la primera
díada captura sobre todo esa media. El rango 4 ya conserva el 95 % de la energía
(con un 21 % de error relativo), mientras que una vez restado el valor medio de
los píxeles, alcanzar el 95 % requiere rango 8 en lugar de 4 (como verificamos en
la :numref:`subsec_mdl-spectrum-control`). Siempre es aconsejable comprobar si una
media no nula domina $\sigma_1$, o restar primero la media, tal como hace el
análisis de componentes principales.

<!--en:36b18338-->
Para ver cuánto ahorra Eckart-Young frente a un esquema ingenuo de rango 20, las
últimas líneas de la celda seleccionan las 20 columnas reales de la fotografía
con mayor norma y proyectan todas las columnas sobre su espacio generado (la
idea detrás de las descomposiciones CUR, que aproximan una matriz mediante
subconjuntos de sus propias filas y columnas). Su error relativo es de 0.31, casi
cuatro veces peor que el 0.08 de la SVD truncada.

<!--en:d2716bb4-->
**Truncamiento como eliminación de ruido.** La compresión no es el único motivo
para truncar una SVD; la eliminación de ruido (en inglés, denoising) es otro.
Supongamos que una matriz observada de $m\times n$ ($m\le n$) consta de una
señal de bajo rango más ruido aleatorio, $\mathbf{A}=\mathbf{B}+\mathbf{N}$,
donde los elementos de $\mathbf{N}$ son independientes con media cero y
desviación estándar $\sigma_{\text{noise}}$. Por la ley de Marchenko-Pastur de
la :numref:`subsec_mdl-sample-covariance-mp` aplicada a
$\mathbf{N}\mathbf{N}^\top/n$, los valores singulares de una matriz de ruido
grande se concentran dentro del intervalo
$[(\sqrt n-\sqrt m)\sigma_{\text{noise}},(\sqrt n+\sqrt m)\sigma_{\text{noise}}]$.
Las componentes de señal cuyos valores singulares sobresalen claramente por
encima del borde superior se distinguen con nitidez del grueso del ruido,
mientras que las más débiles desaparecen en él. Para matrices cuadradas con un
nivel de ruido conocido, Gavish y Donoho demostraron que el umbral duro
asintóticamente óptimo es
$\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}\approx2.309\sqrt n\,\sigma_{\text{noise}}$,
situado ligeramente por encima del borde del ruido $2\sqrt n\,\sigma_{\text{noise}}$
:cite:`Gavish.Donoho.2014`. En el ejercicio
:exref:`ex_mdl-svd-low-rank-optimal-hard-threshold` se deduce la constante
$4/\sqrt3$.

<!--en:d5af3c15-->
### Análisis de componentes principales

<!--en:713127de-->
Supongamos que disponemos de un conjunto de datos cuyos ejemplos son las filas
de $\mathbf{X}\in\mathbb{R}^{n\times d}$, con $n$ puntos de datos y $d$
características. A menudo, la mayor parte de la variación de los datos se
concentra en unas pocas direcciones. Surgen dos preguntas naturales: ¿qué
dirección unitaria captura la mayor varianza de los datos? ¿Y qué subespacio
afín de dimensión $k$ aproxima los puntos con el menor error cuadrático?
Sorprendentemente, ambas preguntas tienen exactamente la misma respuesta: la SVD
truncada de los datos centrados.

<!--en:b9629589-->
**Centrado.** Fijemos primero cualquier subespacio de dimensión $k$ con
proyector ortogonal $\mathbf{P}$ y preguntémonos qué desplazamiento $\mathbf{c}$
minimiza el error cuadrático total de reconstrucción
$\sum_i\|(\mathbf{I}-\mathbf{P})(\mathbf{x}_i-\mathbf{c})\|^2$. Esta función
objetivo es cuadrática y convexa en $\mathbf{c}$, y su gradiente
$-2(\mathbf{I}-\mathbf{P})\sum_i(\mathbf{x}_i-\mathbf{c})$ se anula en la media
muestral $\mathbf{c}=\bar{\mathbf{x}}$, con independencia de $\mathbf{P}$. El
mejor subespacio afín pasa siempre, por tanto, por la media, así que empezamos
por *centrar* los datos:
$\tilde{\mathbf{X}}=\mathbf{X}-\mathbf{1}\bar{\mathbf{x}}^\top$. Su covarianza
empírica es la matriz simétrica semidefinida positiva
$\mathbf{C}=\tfrac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$. (Usar el factor
insesgado $\tfrac1{n-1}$ reescala todos los valores propios por igual y no
cambia ni las direcciones principales ni la fracción de varianza que explican).

<!--en:8c725c8f-->
**Proposición (PCA mediante Rayleigh).** *Entre todos los vectores unitarios
$\mathbf{w}$, la varianza proyectada
$\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$
alcanza su máximo en el primer vector propio de $\mathbf{C}$, que es el primer
vector singular derecho $\mathbf{v}_1$ de $\tilde{\mathbf{X}}$, con varianza
máxima $\sigma_1^2/n$.*

<!--en:bb618499-->
**Demostración.** Al proyectar un punto centrado sobre $\mathbf{w}$ se obtiene
la coordenada escalar $\tilde{\mathbf{x}}^\top\mathbf{w}$, cuya varianza
empírica es
$\tfrac1n\sum_i(\tilde{\mathbf{x}}_i^\top\mathbf{w})^2=\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$.
Por la proposición de Rayleigh de la :numref:`subsec_mdl-rayleigh`, esta forma
cuadrática alcanza su máximo en el primer vector propio de $\mathbf{C}$, con
valor $\lambda_1(\mathbf{C})$. Por la :eqref:`eq_mdl-svd-gram`,
$\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$,
de modo que los vectores propios de $\mathbf{C}$ son los vectores singulares
derechos $\mathbf{v}_i$ de $\tilde{\mathbf{X}}$ y sus valores propios son
$\sigma_i^2/n$. $\blacksquare$

<!--en:f94c8024-->
Entre los vectores unitarios ortogonales a $\mathbf{v}_1$, la varianza alcanza
su máximo en $\mathbf{v}_2$; al continuar por inducción obtenemos las $k$
primeras *direcciones principales* $\mathbf{v}_1,\ldots,\mathbf{v}_k$, donde la
componente $i$ explica una varianza $\sigma_i^2/n$. Comprobemos ahora el error
de reconstrucción. Proyectar cada punto centrado sobre
$\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_k\}$ equivale a multiplicar
$\tilde{\mathbf{X}}$ por la derecha por $\mathbf{V}_k\mathbf{V}_k^\top$. Como
$\mathbf{V}^\top\mathbf{V}_k$ selecciona las $k$ primeras columnas de la
identidad,

<!--en:e55917e2-->
Proyectar sobre las $k$ primeras direcciones principales es, por tanto, idéntico
a tomar la SVD truncada de rango $k$ de los datos centrados. Por Eckart-Young en
norma de Frobenius, ninguna otra proyección —ni de hecho ninguna otra matriz de
rango $k$— puede reconstruir los puntos centrados con un error cuadrático menor.
La varianza descartada $\sum_{i>k}\sigma_i^2/n$ coincide con el error cuadrático
medio de reconstrucción, y la proporción de varianza explicada es la proporción
de energía de la :eqref:`eq_mdl-energy-ratio` aplicada a $\tilde{\mathbf{X}}$.

<!--en:ace4706c-->
La :numref:`fig_mdl-la-pca` muestra una nube de 300 puntos con desviaciones
estándar 3 y 0.8 a lo largo de ejes rotados $\pi/5=36^\circ$, junto con sus dos
ejes principales. En la población, la primera dirección concentra
$9/9.64\approx93.4\%$ de la varianza y se alinea con el eje mayor. La celda
siguiente comprueba con qué exactitud una muestra finita de 300 puntos recupera
estos valores.

<!--en:45926ed7-->
![Nube de 300 puntos centrada en $(1,0.6)$ con desviaciones estándar 3 y 0.8 a lo largo de ejes rotados $36^\circ$, junto con sus ejes principales trazados desde la media, cada uno de longitud igual a dos desviaciones estándar, $2\sigma_i/\sqrt{n}$. El primer eje apunta en la dirección de mayor varianza.](../img/mdl-la-pca.svg)

<!--en:eb56a887-->
En distintas realizaciones aleatorias, la primera dirección principal explica
aproximadamente entre el 91 % y el 95 % de la varianza y queda a pocos grados
del verdadero eje mayor. Sin embargo, si olvidamos centrar los datos, el primer
vector singular se inclina hacia la media de la nube en cuanto el desplazamiento
de la media supera la dispersión de los puntos; pasa entonces a describir
*dónde* se sitúa la nube en lugar de *cómo* varía. En el ejercicio
:exref:`ex_mdl-svd-low-rank-centering-pca` se cuantifica este efecto.

<!--en:cb16e640-->
## Resolución de sistemas lineales con la SVD

<!--en:a8b1ed70-->
### La pseudoinversa y los mínimos cuadrados

<!--en:4e9c3e4a-->
Un sistema lineal $\mathbf{A}\mathbf{x}=\mathbf{b}$ con más ecuaciones que
incógnitas no suele tener solución exacta, mientras que uno con menos ecuaciones
que incógnitas tiene infinitas. En ambas situaciones buscamos la solución de
mínimos cuadrados presentada en la
:numref:`sec_mdl-geometry-linear-algebraic-ops` (donde escribimos el valor
objetivo como $\mathbf{b}$ en lugar de $\mathbf{y}$),

<!--en:95b8d1f1-->
y cuando varios vectores $\mathbf{x}$ alcanzan el mismo residuo mínimo, elegimos
el de menor norma.

<!--en:5f298f1e-->
Consideremos primero el ejemplo subdeterminado más sencillo: una sola ecuación
con dos incógnitas, $x_1+x_2=2$. Sus soluciones forman una recta completa y el
residuo es cero en todos sus puntos. ¿Qué punto de la recta debemos elegir? Aquí
$\mathbf{A}=(1\;\;1)$ tiene un único valor singular no nulo $\sigma_1=\sqrt2$,
vector singular derecho $\mathbf{v}_1=(1,1)/\sqrt2$ y $u_1=1$. La ecuación fija
la coordenada de $\mathbf{x}$ a lo largo de $\mathbf{v}_1$ en $\sqrt2$, mientras
que la coordenada en la dirección del espacio nulo $\mathbf{v}_2=(1,-1)/\sqrt2$
no afecta al residuo en absoluto. Al fijar en cero esa coordenada libre se
obtiene $(1,1)$, el pie de la perpendicular desde el origen a la recta, con
norma $\sqrt2$; cualquier otra solución $(1+t,1-t)$ tiene una norma al cuadrado
estrictamente mayor, igual a $2+2t^2$ (:numref:`fig_mdl-la-min-norm`).

<!--en:b8a0c51e-->
![Mínimos cuadrados con una ecuación y dos incógnitas. Cada punto de la recta resuelve $x_1+x_2=2$; la pseudoinversa devuelve el más cercano al origen, es decir, el pie de la perpendicular.](../img/mdl-la-min-norm.svg)

<!--en:1f796974-->
La regla general invierte cada valor singular no nulo y transpone los factores
ortogonales. La *pseudoinversa de Moore-Penrose* de $\mathbf{A}$ es

<!--en:63f78361-->
donde $\boldsymbol{\Sigma}^{+}$ tiene forma $n\times m$, la forma transpuesta de
$\boldsymbol{\Sigma}$. Geométricamente, $\mathbf{A}^{+}$ invierte todo
estiramiento reversible y envía el espacio nulo izquierdo a cero. Para el
cizallamiento,
$\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$;
para $\mathbf{A}=(1\;\;1)$,
$\mathbf{A}^{+}=\mathbf{v}_1\sigma_1^{-1}u_1=(\tfrac12,\tfrac12)^\top$, de modo
que $\mathbf{A}^{+}\cdot2=(1,1)$.

<!--en:81e3b766-->
**Proposición (mínimos cuadrados de norma mínima).** *Entre todos los
minimizadores de $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$, el único de menor norma
es $\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$.*

<!--en:e0de77af-->
**Demostración.** Cambiamos de variables a las bases singulares con
$\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ y $\mathbf{c}=\mathbf{U}^\top\mathbf{b}$.
Como $\mathbf{U}$ es ortogonal, conserva la norma euclidiana, por lo que

<!--en:0e7f86a1-->
Rotar hacia las bases singulares desacopla el sistema en ecuaciones escalares
independientes. La primera suma se minimiza término a término al tomar
$y_i=c_i/\sigma_i$ para $i\le r$. La segunda suma es una constante fija, la
componente de $\mathbf{b}$ fuera del espacio columna, que ninguna elección de
$\mathbf{x}$ puede reducir. Mientras tanto, las coordenadas $y_i$ para $i>r$ no
intervienen en el residuo y, dado que $\|\mathbf{x}\|=\|\mathbf{y}\|$,
igualarlas a cero produce el único minimizador de menor norma. Esa elección es
$\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$, que al volver a las variables
originales da
$\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$.
$\blacksquare$

<!--en:35587565-->
En las bases singulares, minimizar el residuo y minimizar la norma rigen
coordenadas completamente disjuntas ($i\le r$ frente a $i>r$), por lo que ambos
objetivos se alcanzan a la vez. Cuando $\mathbf{A}$ es cuadrada e invertible,
cada $\sigma_i$ es positivo y
$\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$.
Sin embargo, esa misma fórmula revela el principal peligro de los mínimos
cuadrados: dividir entre un $\sigma_i$ diminuto multiplica cualquier ruido en
$\mathbf{b}$ a lo largo de $\mathbf{u}_i$ por $1/\sigma_i$.

<!--en:a18ef6a0-->
Dos remedios estándar controlan estas direcciones inestables. La *regresión
ridge* minimiza $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2$
para $\lambda>0$, lo que produce
$\mathbf{x}_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$.
En cambio, la *pseudoinversa truncada* $\mathbf{x}_k$ conserva solo los primeros
$k$ términos singulares de $\mathbf{A}^{+}\mathbf{b}$. Al sustituir la SVD y
observar que
$\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$,
ambas soluciones adoptan una forma de filtro muy clara:

<!--en:3b731726-->
Ambas parten de los términos de la pseudoinversa sin regularizar,
$\mathbf{u}_i^\top\mathbf{b}/\sigma_i$. La regresión ridge escala la componente
$i$ mediante el factor de filtro suave $\sigma_i^2/(\sigma_i^2+\lambda)$, que
permanece cerca de 1 cuando $\sigma_i^2\gg\lambda$ y se contrae hacia 0 cuando
$\sigma_i^2\ll\lambda$; el truncamiento aplica una función escalón abrupta de 1
o 0. Para $\lambda=1$, los valores singulares $3$, $1$ y $0.3$ reciben los
factores de filtro $0.9$, $0.5$ y $0.083$. En un modelo lineal entrenado con
pérdida cuadrática, el decaimiento de pesos (:numref:`sec_weight_decay`)
coincide exactamente con la regresión ridge, y estos factores de filtro muestran
con precisión qué direcciones amortigua.

<!--en:52285a07-->
**Las ecuaciones normales.** La vía clásica de los libros de texto para resolver
mínimos cuadrados consiste en resolver las ecuaciones normales
$\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}$. Para cualquier
$\mathbf{A}$, sus soluciones son los minimizadores de mínimos cuadrados (ya que
$\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})=\mathbf{0}$ establece que el
residuo es ortogonal al espacio columna), y la solución es única siempre que
$\mathbf{A}$ tenga rango columna completo. Sin embargo, desde el punto de vista
numérico, formar $\mathbf{A}^\top\mathbf{A}$ es una mala idea porque eleva al
cuadrado el número de condición (:numref:`subsec_mdl-condition-number`). Por
tanto, las bibliotecas modernas resuelven los problemas de mínimos cuadrados
mediante la SVD o una factorización QR.

<!--en:e3b138d3-->
Probemos la pseudoinversa en un sistema sobredeterminado y en otro
subdeterminado. El primero ajusta una recta $b\approx x_1+x_2 t$ a las cuatro
observaciones $\mathbf{b}=(6,5,7,10)$ en $t=1,2,3,4$; el segundo es nuestra
ecuación única $x_1+x_2=2$.

<!--en:b54fea9d-->
La pseudoinversa y `np.linalg.lstsq` coinciden en la recta ajustada
$3.5+1.4t$, con residuo $\sqrt{4.2}\approx2.049$, y para la ecuación única la
pseudoinversa devuelve el pie de la perpendicular, $(1,1)$.

<!--en:57bea96c-->
### El número de condición

<!--en:c66e5bf6-->
En la práctica, los elementos de un sistema lineal provienen de mediciones con
ruido o del redondeo en precisión finita. Antes de confiar en una solución
calculada, debemos saber cuánto puede alterar la respuesta un cambio diminuto en
los datos. Un sencillo sistema de $2\times2$ muestra lo drástica que puede ser
esa amplificación. Consideremos $\mathbf{K}\mathbf{x}=\mathbf{b}$ con
$\mathbf{K}=\left(\begin{smallmatrix}1&1\\1&1.0001\end{smallmatrix}\right)$ y
$\mathbf{b}=(2,2.0001)$. Su solución exacta es $\mathbf{x}=(1,1)$. Si
modificamos $b_2$ en apenas $10^{-4}$, hasta $2.0002$, la solución salta por
completo a $(0,2)$. Una perturbación de unas tres partes en $10^5$ en los datos
ha cambiado totalmente la respuesta. Los valores singulares de $\mathbf{K}$, de
aproximadamente $2.00005$ y $5\times10^{-5}$, explican por qué.

<!--en:086baca6-->
El *número de condición* de una matriz $\mathbf{A}$ de rango $r$ es el cociente
entre su mayor y su menor valor singular no nulo,

<!--en:7179f882-->
Geométricamente, $\kappa(\mathbf{A})$ mide con cuánta desigualdad estira
$\mathbf{A}$ las distintas direcciones: para $\mathbf{K}$ vale alrededor de
$4\times10^4$, mientras que para el cizallamiento es solo
$\varphi^2\approx2.618$. Cuando $\mathbf{A}$ es simétrica definida positiva, sus
valores singulares coinciden con sus valores propios, de modo que
$\kappa=\lambda_{\max}/\lambda_{\min}$, lo que recupera el número de condición
de los cuencos cuadráticos de la :numref:`subsec_mdl-rayleigh`. La siguiente
proposición demuestra que $\kappa(\mathbf{A})$ es el factor exacto de
amplificación en el peor caso para los errores relativos al resolver un sistema
lineal.

<!--en:eccb035e-->
**Proposición (amplificación del error).** *Sea $\mathbf{A}$ cuadrada e
invertible, $\mathbf{A}\mathbf{x}=\mathbf{b}$ con $\mathbf{b}\ne\mathbf{0}$, y
supongamos que una perturbación $\delta\mathbf{b}$ desplaza la solución a
$\mathbf{x}+\delta\mathbf{x}$. Entonces*

<!--en:1622e42d-->
*y para toda $\mathbf{A}$ existen $\mathbf{b}$ y $\delta\mathbf{b}$ que alcanzan
la igualdad.*

<!--en:798f848f-->
**Demostración.** De $\mathbf{A}\,\delta\mathbf{x}=\delta\mathbf{b}$ se tiene
$\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$. El mayor valor singular de
$\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$ es
$1/\sigma_n$, por lo que la :eqref:`eq_mdl-sigma1-variational` da
$\|\delta\mathbf{x}\|\le\sigma_n^{-1}\|\delta\mathbf{b}\|$. De forma análoga,
$\mathbf{b}=\mathbf{A}\mathbf{x}$ da $\|\mathbf{b}\|\le\sigma_1\|\mathbf{x}\|$.
Al combinar ambas desigualdades se obtiene

<!--en:37472fe0-->
La igualdad se cumple en ambas cotas simultáneamente cuando
$\mathbf{b}=\mathbf{u}_1$ (lo que hace que $\mathbf{x}=\sigma_1^{-1}\mathbf{v}_1$
sea lo más corto posible para un término independiente unitario) y
$\delta\mathbf{b}=\varepsilon\mathbf{u}_n$ (lo que hace que
$\delta\mathbf{x}=\varepsilon\sigma_n^{-1}\mathbf{v}_n$ sea lo más grande
posible para una perturbación de tamaño $\varepsilon$). $\blacksquare$

<!--en:d0aa2913-->
Por tanto, el error relativo de los datos se amplifica como máximo en un factor
$\kappa$. Con $\kappa=10^4$, un error relativo de $10^{-8}$ en $\mathbf{b}$
puede crecer hasta $10^{-4}$ en $\mathbf{x}$, lo que cuesta cuatro dígitos de
exactitud. En nuestro ejemplo de $2\times2$, el cambio relativo en $\mathbf{b}$
es $10^{-4}/\|\mathbf{b}\|\approx3.5\times10^{-5}$, de modo que la cota permite
un cambio relativo de $1.41$ en $\mathbf{x}$, y el cambio efectivo es $1.0$. La
perturbación $(0,10^{-4})$ proyecta $1/\sqrt2$ de su longitud sobre la dirección
más amplificada $\mathbf{u}_2\approx(1,-1)/\sqrt2$, mientras que $\mathbf{b}$
apunta casi directamente a lo largo de $\mathbf{u}_1$.

<!--en:e21deea8-->
En el extremo ideal, una matriz ortogonal tiene todos sus valores singulares
iguales a 1, por lo que $\kappa=1$: las rotaciones y las reflexiones nunca
amplifican el error. Por eso calcular con los factores ortogonales $\mathbf{U}$
y $\mathbf{V}$ es numéricamente seguro, y por eso una matriz de pesos
inicializada ortogonalmente conserva la norma de todo vector de entrada. En el
extremo opuesto, formar la matriz de Gram eleva al cuadrado el número de
condición,

<!--en:37296b6e-->
porque la :eqref:`eq_mdl-svd-gram` es la SVD de $\mathbf{A}^\top\mathbf{A}$,
con valores singulares $\sigma_i^2$ (para cualquier matriz $\mathbf{A}$ de
cualquier rango). Para el cizallamiento, $\kappa$ salta de
$\varphi^2\approx2.62$ a $\varphi^4\approx6.85$. La celda siguiente verifica
nuestro ejemplo de $2\times2$ y compara $\kappa(\mathbf{A})$ con
$\kappa(\mathbf{A}^\top\mathbf{A})$ para la matriz de ajuste de recta anterior.

<!--en:7cd5297c-->
La salida confirma nuestro cálculo a mano: la solución salta de $(1,1)$ a
$(0,2)$, con $\kappa(\mathbf{K})\approx40{,}002$. Incluso para la modesta matriz
de ajuste de recta de $4\times2$, $\kappa=7.47$, por lo que formar las
ecuaciones normales ya elevaría el número de condición a $\kappa^2=55.8$.

<!--en:482971da-->
**El condicionamiento y la forma de un cuenco.** Un número de condición grande
también se manifiesta directamente en la optimización como conjuntos de nivel
alargados. Para una función objetivo de mínimos cuadrados
$\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ con rango columna completo, la
hessiana es $\mathbf{H}=\mathbf{A}^\top\mathbf{A}$, cuyos conjuntos de nivel son
elipsoides con semiejes proporcionales a $1/\sigma_i$ a lo largo de los vectores
$\mathbf{v}_i$. Por tanto, las curvas de nivel tienen una razón de ejes
$\kappa(\mathbf{A})$, mientras que la propia hessiana tiene número de condición
$\kappa(\mathbf{A})^2$. En un valle tan estrecho, el descenso de gradiente
zigzaguea entre las paredes empinadas y avanza lentamente por el fondo
(:numref:`fig_mdl-la-condition`), con una tasa de convergencia regida por
$\kappa(\mathbf{H})$ que deduciremos en la
:numref:`sec_mdl-gradient-based-optimization`.

<!--en:4ca3db05-->
![Descenso de gradiente sobre un cuenco cuadrático bien condicionado ($\kappa(\mathbf{H})=1.3$, curvas de nivel casi circulares, un camino casi recto) frente a uno mal condicionado ($\kappa(\mathbf{H})=18$, una trayectoria en zigzag a través del valle estrecho). Los títulos de los paneles indican el número de condición $\kappa(\mathbf{H})$ de la hessiana; las curvas de nivel se alargan según su raíz cuadrada, un factor de aproximadamente $4.2$ en el segundo panel.](../img/mdl-la-condition.svg)

<!--en:9fe4db5b-->
## La SVD en el aprendizaje profundo

<!--en:cd0c9c2a-->
Tres preguntas recurrentes en el entrenamiento moderno de modelos grandes
dependen directamente de los valores singulares de una matriz de pesos: cuántos
parámetros necesita un adaptador de ajuste fino, cómo construir una
actualización que trate por igual todas las direcciones del espacio de pesos y
cuánto puede estirar una sola capa su entrada.

<!--en:ee942c44-->
### Actualizaciones de bajo rango

<!--en:c3626c51-->
Actualizar todos los parámetros de un modelo grande preentrenado durante el
ajuste fino resulta costoso tanto en memoria como en cómputo. LoRA
:cite:`Hu.Shen.Wallis.ea.2021` evita este costo al congelar cada matriz de pesos
preentrenada $\mathbf{W}\in\mathbb{R}^{m\times n}$ y aprender solo una
corrección de rango $k$, $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$, donde
$\mathbf{B}\in\mathbb{R}^{m\times k}$ y $\mathbf{A}\in\mathbb{R}^{k\times n}$
(aquí $\mathbf{A}$ sigue la notación del artículo para la proyección descendente
de $k\times n$, no la matriz genérica de subsecciones anteriores). El adaptador
emplea $k(m+n)$ parámetros entrenables en lugar de $mn$. Para una capa de
$4096\times4096$ con $k=8$, el número de parámetros baja de $16{,}777{,}216$ a
$8\cdot8192=65{,}536$, es decir, solo un 0.39 %. Como ilustra la
:numref:`fig_mdl-la-lora`, el peso congelado y la derivación de bajo rango
actúan en paralelo sobre la misma entrada y suman sus salidas.

<!--en:f61d605c-->
![Arquitectura LoRA para una capa. La matriz preentrenada $\mathbf{W}$ (los $mn = 16.8$ millones de parámetros para $m=n=4096$) permanece congelada; una derivación paralela comprime primero la entrada a $k=8$ dimensiones con $\mathbf{A}$ y luego la expande de nuevo con $\mathbf{B}$, de modo que solo se entrenan $k(m+n) \approx 65.5$ mil parámetros (alrededor del $0.39\%$). Las dos ramas se suman: $\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$. Tras el entrenamiento, $\mathbf{B}\mathbf{A}$ se puede fusionar en $\mathbf{W}$, por lo que el despliegue no conlleva ningún costo adicional.](../img/mdl-la-lora.svg)

<!--en:dcbb3191-->
¿Qué nos indica aquí el teorema de Eckart-Young y qué *no* nos indica? Si el
ajuste fino completo produjera una actualización con valores singulares
$\sigma_1\ge\sigma_2\ge\cdots$, entonces Eckart-Young garantiza que ningún
adaptador de rango $k$ puede aproximar esa actualización concreta con un error
menor que $\sigma_{k+1}$ en norma espectral o $(\sum_{i>k}\sigma_i^2)^{1/2}$ en
norma de Frobenius. Lo que *no* determina es qué adaptador aprende en realidad
el descenso de gradiente. LoRA funciona siempre que *alguna* actualización de
bajo rango alcance una pérdida baja, incluso si no es la aproximación de rango
$k$ más cercana a la actualización del ajuste fino completo. La existencia de
tales soluciones de bajo rango para muchas tareas posteriores constituye el
hallazgo empírico detrás de LoRA. El ejercicio
:exref:`ex_mdl-svd-low-rank-weyl-perturbation` acota cuánto puede perturbar un
adaptador de rango $k$ los valores singulares de $\mathbf{W}$.

<!--en:5b3d41ca-->
### Actualizaciones ortogonalizadas

<!--en:035c65b5-->
El optimizador Muon :cite:`Jordan.Jin.Boza.ea.2024` no actualiza una matriz de
pesos en la dirección de su matriz de momentum en bruto $\mathbf{M}$, sino en la
del *factor polar* de $\mathbf{M}$, es decir, la matriz que conserva los
vectores singulares de $\mathbf{M}$ mientras fija en 1 todos los valores
singulares no nulos. La :numref:`sec_muon` motiva y desarrolla el optimizador
completo; aquí aportamos las dos herramientas de álgebra lineal en las que se
apoya: qué es el factor polar y cómo calcularlo usando únicamente
multiplicaciones de matrices.

<!--en:72c06407-->
**La descomposición polar.** Para una matriz cuadrada $\mathbf{A}$, insertar
$\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ en la SVD la descompone en un factor
ortogonal multiplicado por un estiramiento simétrico:

<!--en:2fea36e8-->
Aquí $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ es ortogonal (por ser producto de
matrices ortogonales) y
$\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$ es simétrica
semidefinida positiva con valores propios $\sigma_i$. Toda matriz cuadrada se
descompone así en un estiramiento simétrico seguido de una aplicación ortogonal,
el análogo matricial de escribir un número complejo en forma polar como
$z=e^{i\theta}|z|$. Observemos que $\mathbf{Q}$ no tiene por qué ser una
rotación pura: cuando $\mathbf{A}$ es invertible,
$\det\mathbf{Q}=\operatorname{sign}\det\mathbf{A}$, de modo que $\mathbf{Q}$
incluye una reflexión siempre que $\det\mathbf{A}<0$. Para el cizallamiento
$\mathbf{T}$, la :eqref:`eq_mdl-shear-svd` da
$\mathbf{Q}=\mathbf{R}_{31.7^\circ}\mathbf{R}_{58.3^\circ}^\top=\mathbf{R}_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\-1&2\end{smallmatrix}\right)$
(ya que $\tan26.6^\circ=\tfrac12$) y
$\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\1&3\end{smallmatrix}\right)$.
Al comprobar el producto se confirma que
$\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\0&5\end{smallmatrix}\right)=\mathbf{T}$
y $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$.

<!--en:fadf1e59-->
Para una matriz rectangular $\mathbf{M}$ con SVD reducida
$\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$, el factor polar
sigue siendo $\mathbf{U}\mathbf{V}^\top$: comparte los vectores singulares de
$\mathbf{M}$ y tiene todos sus valores singulares iguales a 1, de modo que sus
columnas (cuando $m\ge n$) o sus filas (cuando $m\le n$) son ortonormales.
Cuando $\mathbf{M}$ tiene rango deficiente ($r<\min(m,n)$), el factor polar no
es único, y la elección canónica natural es $\mathbf{U}_r\mathbf{V}_r^\top$ a
partir de la SVD compacta. El ejercicio
:exref:`ex_mdl-svd-low-rank-polar-procrustes` demuestra que, para una matriz
cuadrada, $\mathbf{U}\mathbf{V}^\top$ es además la matriz ortogonal más cercana
a $\mathbf{A}$ en la norma de Frobenius.

<!--en:5b1191e1-->
**Polinomios impares de una matriz.** Calcular una SVD completa de cada matriz
de pesos en cada paso de entrenamiento sería prohibitivamente lento. Por
fortuna, podemos transformar los valores singulares sin tocar los vectores
singulares usando únicamente multiplicaciones de matrices.

<!--en:1356a816-->
**Proposición (los polinomios impares actúan sobre los valores singulares).**
*Sea $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ una SVD reducida
y sea $p(\sigma)=\sum_j c_j\sigma^{2j+1}$ un polinomio impar. Entonces*

<!--en:7310fd38-->
**Demostración.** Como
$\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$, al
tomar potencias se obtiene
$(\mathbf{X}^\top\mathbf{X})^j=\mathbf{V}\boldsymbol{\Sigma}^{2j}\mathbf{V}^\top$,
y al multiplicar por la izquierda por
$\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ resulta
$\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j=\mathbf{U}\boldsymbol{\Sigma}^{2j+1}\mathbf{V}^\top$.
Al sumar sobre $j$ concluye la demostración. $\blacksquare$

<!--en:9301d807-->
Por tanto, cualquier polinomio matricial impar deja intactas $\mathbf{U}$ y
$\mathbf{V}$ y aplica la función escalar $p$ de forma independiente a cada valor
singular. Para alcanzar el factor polar $\mathbf{U}\mathbf{V}^\top$, basta con
un polinomio impar $p$ cuya aplicación repetida lleve todo valor singular
positivo a 1.

<!--en:daa8383c-->
**Newton-Schulz.** La clásica *iteración de Newton-Schulz*
$\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$
aplica el polinomio cúbico $p(\sigma)=\tfrac12(3\sigma-\sigma^3)$ a cada valor
singular. Sus puntos fijos son $0$ y $\pm1$. En $(0,1]$, $p$ empuja cada valor
hacia arriba sin sobrepasar nunca 1, ya que
$p(\sigma)-\sigma=\tfrac12\sigma(1-\sigma^2)\ge0$ y $p$ alcanza su máximo en
$p(1)=1$. De hecho, $p$ lleva todo el intervalo $(0,\sqrt3)$ a $(0,1]$, de modo
que todo valor inicial en esta *cuenca inmediata* de 1 converge a 1, mientras
que valores iniciales mayores pueden comportarse de forma errática (ejercicio
:exref:`ex_mdl-svd-low-rank-newton-schulz-basin`). Escalar la matriz inicial
como $\mathbf{X}_0=\mathbf{M}/\|\mathbf{M}\|_F$ garantiza que todos los valores
singulares comiencen dentro de $(0,1]$, porque
$\|\mathbf{M}\|_F\ge\sigma_1(\mathbf{M})$. Todo valor singular nulo permanece en
cero (pues $p(0)=0$), por lo que una matriz $\mathbf{M}$ de rango deficiente
converge limpiamente a $\mathbf{U}_r\mathbf{V}_r^\top$.

<!--en:9fbfab92-->
¿Cuántas iteraciones requiere esto? Cerca de 0,
$p(\sigma)\approx\tfrac32\sigma$, de modo que un valor singular pequeño $s$
crece en un factor de $3/2$ por paso y necesita aproximadamente
$\log_{3/2}(1/s)$ pasos para alcanzar orden uno. Cerca de 1, el desarrollo da
$p(1-e)=1-\tfrac32e^2+\tfrac12e^3$: el error se eleva aproximadamente al
cuadrado en cada paso y se reduce de orden uno a $10^{-6}$ en unos cuatro pasos
adicionales. Al unir ambas fases se predicen aproximadamente
$\log_{3/2}(1/s_{\min})+4$ pasos, determinados por el menor valor singular
normalizado $s_{\min}=\sigma_{\min}(\mathbf{M})/\|\mathbf{M}\|_F$. Probemos esta
estimación aproximada en una matriz aleatoria de $6\times4$ que hace las veces
de momentum.

<!--en:099bde0f-->
El número real de pasos coincide con la predicción con un margen de una sola
iteración, y el iterado queda a menos de $10^{-5}$ del factor polar exacto
obtenido mediante una SVD completa. Como $s_{\min}$ varía entre realizaciones
aleatorias, también lo hace el número de pasos; una matriz $\mathbf{M}$ con
rango casi deficiente tarda más. En la práctica, Muon sustituye el polinomio
cúbico por un polinomio quíntico ajustado que sacrifica la convergencia exacta
a 1 a cambio de velocidad (:numref:`subsec_muon-newton-schulz`).

<!--en:e28da1fa-->
### Medición y control del espectro

<!--en:09391158-->
La tercera pregunta plantea cuánto puede estirar su entrada una capa lineal, y
el mayor valor singular la responde directamente. En un sentido más amplio, el
espectro singular completo indica si una matriz está realmente cerca de tener
bajo rango. Por ello, las recetas de entrenamiento modernas acotan, inspeccionan
y aproximan los valores singulares sin pagar nunca el costo de una SVD completa.

<!--en:87012e6f-->
**Normalización espectral.** Por la :eqref:`eq_mdl-sigma1-variational`, una capa
lineal $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ satisface
$\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\|\le\sigma_1\|\mathbf{x}-\mathbf{x}'\|$,
con igualdad siempre que $\mathbf{x}-\mathbf{x}'$ se alinee con $\mathbf{v}_1$.
La menor constante que acota cuánto puede amplificar una aplicación las
diferencias en la entrada es su *constante de Lipschitz*, de modo que aquí la
constante de Lipschitz es $\sigma_1=\|\mathbf{W}\|_2$. Dividir $\mathbf{W}$ por
$\sigma_1$ limita el estiramiento de la capa a 1, una técnica que estabiliza el
entrenamiento de los discriminadores de GAN
:cite:`Miyato.Kataoka.Koyama.ea.2018`. En lugar de calcular una SVD completa,
$\sigma_1$ se estima mediante iteración de la potencia sobre
$\mathbf{W}^\top\mathbf{W}$ (:numref:`subsec_mdl-power-iteration`). En la
práctica, se alternan $\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ y
$\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$, normalizando en cada medio
paso; juntas equivalen a una multiplicación por $\mathbf{W}^\top\mathbf{W}$, con
$\|\mathbf{W}\mathbf{v}\|$ como estimación de $\sigma_1$. Cada ronda acerca
$\mathbf{v}$ a $\mathbf{v}_1$ y reduce el error aproximadamente en un factor de
$(\sigma_2/\sigma_1)^2$. :citet:`Miyato.Kataoka.Koyama.ea.2018` observaron
empíricamente que basta una sola ronda por paso de entrenamiento cuando se parte
del vector del paso anterior. (En una capa convolucional, cambiar la forma del
núcleo a una matriz 2D proporciona una aproximación a la norma espectral de la
convolución, aunque no su valor exacto).

<!--en:c7346e11-->
**Medición del espectro.** La cifra anterior del 0.39 % para LoRA suponía que
basta el rango 8. Que una matriz esté realmente cerca de tener bajo rango
depende por completo de la rapidez con que decaen sus valores singulares, por lo
que conviene medir antes de truncar. La celda siguiente compara dos matrices de
$400\times500$: una matriz gaussiana aleatoria sin estructura alguna y la
fotografía del gato tras restar el valor medio de los píxeles.

<!--en:894bccc4-->
El contraste es marcado. Los valores singulares de la matriz gaussiana se
extienden a lo largo del intervalo de Marchenko-Pastur
$[\sqrt n-\sqrt m,\sqrt n+\sqrt m]\approx[2.4,42.4]$ de la
:numref:`subsec_mdl-eckart-young`, sin caída brusca: capturar el 95 % de su
energía requiere un rango de aproximadamente 270 sobre 400, de modo que un
adaptador de bajo rango emplearía en realidad *más* parámetros que la matriz
original. La fotografía centrada, en cambio, alcanza el 95 % de su energía con
rango 8, lo que corresponde a un adaptador con menos del 4 % de los parámetros.
Ninguna de las dos matrices es un peso entrenado de una red neuronal, así que
este par solo ilustra los dos extremos; en LoRA, la matriz relevante es la
actualización específica de la tarea, cuyo espectro debe medirse en lugar de
suponerse.

<!--en:7bff6add-->
**SVD aleatorizada.** Cuando una matriz es demasiado grande para factorizarla
directamente, la *SVD aleatorizada* :cite:`Halko.Martinsson.Tropp.2011` calcula
una aproximación precisa de rango $k$ usando solo un puñado de productos
matriz-vector con $\mathbf{A}$. Su ingrediente principal es un *buscador de la
imagen* (en inglés, range finder): se multiplica $\mathbf{A}$ por una matriz
gaussiana aleatoria $\boldsymbol{\Omega}$ con algo más de $k$ columnas, se
ortonormalizan las columnas de $\mathbf{A}\boldsymbol{\Omega}$ para obtener
$\mathbf{Q}$ y se calcula la SVD de la matriz mucho más pequeña
$\mathbf{Q}^\top\mathbf{A}$. Siempre que los valores singulares decaen, las
direcciones singulares dominantes prevalecen en toda combinación lineal
aleatoria de las columnas de $\mathbf{A}$, por lo que $\mathbf{Q}$ las captura
con alta probabilidad. El ejercicio
:exref:`ex_mdl-svd-low-rank-randomized-range-finder` implementa este algoritmo
junto con un refinamiento por iteración de la potencia para espectros de
decaimiento lento, y la :numref:`sec_mdl-linear-algebra-further-reading` lo sitúa
en el contexto más amplio del sketching aleatorizado.

<!--en:023afb51-->
Por último, conviene tener presentes tres limitaciones de la SVD. En primer
lugar, una SVD completa cuesta $O(mn\min(m,n))$ operaciones (aproximadamente
$4096^3\approx7\times10^{10}$ para una sola matriz de pesos de
$4096\times4096$), razón por la cual algoritmos prácticos como Newton-Schulz y
los buscadores aleatorizados de la imagen recurren exclusivamente a productos de
matrices. En segundo lugar, el bajo rango es una propiedad de los datos, nunca
una garantía gratuita, como acaba de mostrar la matriz gaussiana. En tercer
lugar, la SVD solo captura estructura *lineal*: los puntos situados sobre una
circunferencia en el plano forman una matriz de datos de rango 2, aunque la
circunferencia sea intrínsecamente unidimensional. Comprender funciones curvas y
estructuras no lineales requiere derivadas, tema que abordamos en el próximo
capítulo.

<!--en:30ac03ff-->
## Resumen

<!--en:4eca3bac-->
Toda matriz real $\mathbf{A}$, con independencia de su forma, admite una base
ortonormal de entrada $\{\mathbf{v}_i\}$ y una base ortonormal de salida
$\{\mathbf{u}_i\}$ entre las cuales actúa como una simple lista de
estiramientos no negativos, $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ con
$\sigma_1\ge\sigma_2\ge\cdots\ge0$. La factorización se obtiene al aplicar el
teorema espectral a la matriz de Gram $\mathbf{A}^\top\mathbf{A}$, con
$\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$.

<!--en:4d7b1626-->
De esa única lista ordenada de valores singulares se desprenden de inmediato
cinco magnitudes fundamentales: el rango (el número de $\sigma_i$ positivos),
las normas espectral y de Frobenius ($\|\mathbf{A}\|_2=\sigma_1$ y
$\|\mathbf{A}\|_F^2=\sum_i\sigma_i^2$), la aproximación óptima de rango $k$
dada por la SVD truncada $\mathbf{A}_k$ (Eckart-Young, que sobre datos
centrados se convierte en el análisis de componentes principales), la
pseudoinversa de Moore-Penrose $\mathbf{A}^{+}$ (que devuelve la solución de
mínimos cuadrados de norma mínima) y el número de condición
$\kappa=\sigma_1/\sigma_r$ (que acota la amplificación del error relativo). En
el aprendizaje profundo, ese mismo espectro singular determina el tamaño de los
adaptadores de ajuste fino de bajo rango, define el factor polar que emplea
Muon y proporciona la constante de Lipschitz que controla la normalización
espectral.

<!--en:2294243a-->
## Ejercicios

<!--en:632be335-->
1. **Normas y estiramiento máximo.** En el texto obtuvimos la
   :eqref:`eq_mdl-sigma1-variational` a partir del teorema espectral. El
   estiramiento máximo también permite construir la SVD por sí solo.
    1. Sea $\sigma_1=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$, suponga
       que $\sigma_1>0$ y construya una SVD sin recurrir al teorema espectral.
       (i) Demuestre que el máximo se alcanza en algún vector unitario
       $\mathbf{v}_1$ y defina $\mathbf{u}_1=\mathbf{A}\mathbf{v}_1/\sigma_1$.
       (ii) Para un vector unitario $\mathbf{w}\perp\mathbf{v}_1$, la función
       $t\mapsto\|\mathbf{A}(\mathbf{v}_1+t\mathbf{w})\|^2/(1+t^2)$ tiene un
       máximo en $t=0$, de modo que su derivada allí se anula. Deduzca que
       $\mathbf{u}_1^\top\mathbf{A}\mathbf{w}=0$: $\mathbf{A}$ lleva
       $\mathbf{v}_1^\perp$ a $\mathbf{u}_1^\perp$. (iii) Aplique recursión a
       la restricción de $\mathbf{A}$ a $\mathbf{v}_1^\perp$. ¿Dónde intervino
       la compacidad de la esfera unitaria?
    1. Demuestre que
       $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F \le \sqrt{r}\,\|\mathbf{A}\|_2$
       con $r = \operatorname{rank}\mathbf{A}$. ¿Qué matrices alcanzan la
       igualdad en cada lado?
    1. El cociente $\|\mathbf{A}\|_F^2/\|\mathbf{A}\|_2^2$ se denomina *rango
       estable* de $\mathbf{A}$; por (b), se encuentra entre 1 y
       $\operatorname{rank}\mathbf{A}$. Calcúlelo en forma cerrada para el
       espectro decreciente $\sigma_i=e^{-i/12}$, $i=0,\ldots,255$ (una serie
       geométrica), y demuestre que se necesita rango 18 para retener el 95 %
       de la energía de este espectro. A continuación, estime el rango estable
       de la matriz gaussiana de $400\times500$ de la
       :numref:`subsec_mdl-spectrum-control` a partir de
       $\|\mathbf{G}\|_F^2\approx mn$ y $\sigma_1\approx\sqrt m+\sqrt n$, y
       compárelo con el rango aproximado de 270 que retiene el 95 % de su
       energía. ¿Por qué puede ser el rango estable mucho menor que el rango?
   :exlabel:`ex_mdl-svd-low-rank-norms-singular-values`

<!--en:acf48602-->
1. **Cota de perturbación de Weyl.** Una actualización $\boldsymbol{\Delta}$,
   por ejemplo una actualización LoRA de rango $k$, $\mathbf{B}\mathbf{A}$ (con
   las letras del artículo), modifica los valores singulares de una matriz de
   pesos $\mathbf{W}$. La desigualdad de Weyl (:eqref:`eq_mdl-weyl-singular`),
   demostrada en la :numref:`subsec_mdl-eckart-young`, limita cuánto pueden
   desplazarse.
    1. Fije $j = 1$ en la :eqref:`eq_mdl-weyl-singular` y aplique la
       desigualdad en ambos sentidos para deducir
       $|\sigma_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma_i(\mathbf{W})|\le\sigma_1(\boldsymbol{\Delta})$
       para todo $i$.
    1. Tome $\mathbf{W} = \operatorname{diag}(1, 2)$ y
       $\boldsymbol{\Delta} = 0.1\,\mathbf{1}\mathbf{1}^\top$. Calcule los
       valores singulares de $\mathbf{W}+\boldsymbol{\Delta}$ y compare cada
       cambio con $\sigma_1(\boldsymbol{\Delta})$.
    1. Sea ahora $\operatorname{rank}\boldsymbol{\Delta}\le k$. La demostración
       para la norma de Frobenius en la :numref:`subsec_mdl-eckart-young`
       aplica la :eqref:`eq_mdl-weyl-singular` con $j = k+1$ a una matriz de
       rango como máximo $k$. Aplique el mismo paso a $\boldsymbol{\Delta}$
       para obtener las desigualdades de entrelazamiento
       $\sigma_{i+k}(\mathbf{W})\le\sigma_i(\mathbf{W}+\boldsymbol{\Delta})$ y
       $\sigma_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma_i(\mathbf{W})$.
       Úselas para demostrar que los rangos de $\mathbf{W}+\boldsymbol{\Delta}$
       y de $\mathbf{W}$ difieren en como máximo $k$, y que a lo sumo $k$
       valores singulares de $\mathbf{W}+\boldsymbol{\Delta}$ superan a
       $\sigma_1(\mathbf{W})$, por grande que sea
       $\sigma_1(\boldsymbol{\Delta})$. ¿Por qué la cota de (a) no permite
       obtener estas conclusiones?
   :exlabel:`ex_mdl-svd-low-rank-weyl-perturbation`

<!--en:e054d0e4-->
1. [code] **Centrado en PCA y Fashion-MNIST.** Sean las filas de
   $\mathbf{X}\in\mathbb{R}^{n\times d}$ puntos de datos con fila media
   $\bar{\mathbf{x}}$ y covarianza $\mathbf{C}$, como en el análisis de
   componentes principales de la :numref:`subsec_mdl-pca`.
    1. Demuestre que
       $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$.
    1. Genere una nube como la de la :numref:`subsec_mdl-pca` (300 puntos con
       desviaciones estándar 3 y 0.8 a lo largo de ejes rotados un ángulo
       $\pi/5$) y desplace cada punto en $c\,(1,-1)/\sqrt2$ para
       $c\in\{0, 1, 3, 10, 30\}$. Para cada $c$, calcule el primer vector
       singular derecho de los datos *sin centrar*, su ángulo respecto al eje
       principal $(\cos\frac\pi5, \sin\frac\pi5)$ y el cociente
       $\sigma_1^2/\sum_i\sigma_i^2$.
    1. Use (a) para predecir, a partir de los valores propios de $\mathbf{C}$,
       el desplazamiento en el que el primer vector singular gira desde el eje
       principal hacia la media.
    1. Use (a) de nuevo para aproximar el cociente
       $\sigma_1^2/\sum_i\sigma_i^2$ para $c$ grande y halle su límite cuando
       $c\to\infty$. En $c = 10$, el cociente se acerca a la proporción de varianza
       explicada de los datos centrados. ¿Refleja esta coincidencia los datos o
       el desplazamiento elegido?
    1. Cargue las imágenes de prueba de camisetas y pantalones de Fashion-MNIST
       mediante `d2l.FashionMNIST`, como en la
       :numref:`sec_mdl-geometry-linear-algebraic-ops`, aplánelas en vectores
       de longitud 784, céntrelos y calcule los dos primeros vectores
       singulares derechos. Represente las dos clases en el plano de las dos
       primeras componentes principales. ¿Qué fracción de la varianza concentran
       estas dos direcciones? Calcule el ángulo entre $\mathbf{v}_1$ y la
       diferencia de las medias de las clases
       $\bar{\mathbf{x}}_{\text{trouser}}-\bar{\mathbf{x}}_{\text{t-shirt}}$,
       y explique por qué ambas direcciones son cercanas pero no iguales. Por
       último, reconstruya una camiseta a partir de sus primeras 5, 20 y 50
       componentes e indique el error relativo en cada caso.
   :exlabel:`ex_mdl-svd-low-rank-centering-pca`

<!--en:81a78a47-->
1. [code] **Límite sin regularización ridge y descenso de gradiente.** Un
   modelo lineal sobreparametrizado tiene más parámetros que ecuaciones, por lo
   que el problema de mínimos cuadrados admite infinitos minimizadores. El
   apartado (a) vale para cualquier forma y rango; (b) y (c) usan
   $\mathbf{A}\in\mathbb{R}^{m\times n}$ con $m < n$.
    1. Use la forma de filtro (:eqref:`eq_mdl-ridge-filter`) para demostrar que
       $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$
       cuando $\lambda\to0^{+}$, para una matriz $\mathbf{A}$ de cualquier
       forma y rango. ¿Por qué no existe
       $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ cuando $m<n$?
    1. El descenso de gradiente sobre
       $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ con tamaño de paso
       $0 < \eta < 2/\sigma_1^2$ actualiza según
       $\mathbf{x}_{t+1} = \mathbf{x}_t-\eta\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}_t-\mathbf{b})$.
       Demuestre que $\mathbf{x}_t-\mathbf{x}_0$ permanece en el espacio fila
       de $\mathbf{A}$ y que $\mathbf{x}_t$ converge a
       $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}_0$.
       ¿Qué solución selecciona la inicialización $\mathbf{x}_0 = \mathbf{0}$?
    1. Compruebe (a) y (b) para una matriz gaussiana $\mathbf{A}$ de
       $20\times50$ y un vector gaussiano $\mathbf{b}$: ejecute el descenso de
       gradiente desde $\mathbf{x}_0 = \mathbf{0}$ y desde un $\mathbf{x}_0$
       aleatorio, y compare ambos límites y sus normas con
       $\mathbf{A}^{+}\mathbf{b}$.
   :exlabel:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`

<!--en:e3255a09-->
1. [code] **Cuenca de Newton-Schulz.** La iteración de Newton-Schulz
   $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$
   de la :numref:`subsec_mdl-orthogonalized-updates` parte de
   $\mathbf{X} = \mathbf{M}/\|\mathbf{M}\|_F$.
    1. Sea $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ una SVD
       reducida. Demuestre directamente, sin usar la
       :eqref:`eq_mdl-odd-polynomial`, que un paso produce
       $\mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$ con
       $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ aplicado a cada elemento de la
       diagonal.
    1. Demuestre que $(0,\sqrt3)$ es la cuenca inmediata de 1: $p$ lo lleva
       dentro de $(0, 1]$ y las iteraciones $p(p(\cdots p(\sigma_0)))$
       convergen a 1 para todo $\sigma_0\in(0,\sqrt3)$. Demuestre que algunos
       valores iniciales mayores que $\sqrt3$ también llegan a 1 (pruebe con
       $2.15$) y otros no (pruebe con 2). Desarrolle $p(1-e)$ en potencias de
       $e$. ¿Con qué rapidez se reduce la distancia a 1 una vez que es pequeña?
    1. Para una matriz gaussiana $\mathbf{M}$ de $6\times4$, cuente los pasos
       hasta lograr $\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\|_F < 10^{-6}$
       cuando la iteración parte de $\mathbf{M}/c$ con $c = \|\mathbf{M}\|_F$ y
       con $c = \sigma_1(\mathbf{M})$. Compare ambos recuentos con
       $\log_{3/2}(1/s_{\min})+4$, donde $s_{\min}$ es el menor valor singular
       tras el cambio de escala. ¿Por qué Muon divide entre $\|\mathbf{M}\|_F$
       aunque $\sigma_1(\mathbf{M})$ ahorre un paso?
    1. Inicie la iteración desde $\mathbf{M}/c$ con
       $c = \sigma_1(\mathbf{M})/2$ y con $c = \sigma_1(\mathbf{M})/2.5$. ¿A qué
       converge en cada caso? Explique ambos resultados con el polinomio $p$ de
       (b).
   :exlabel:`ex_mdl-svd-low-rank-newton-schulz-basin`

<!--en:62944835-->
1. [code] **Factor polar y Procrustes.** ● La descomposición polar
   (:eqref:`eq_mdl-polar`) escribe una matriz cuadrada como
   $\mathbf{A} = \mathbf{Q}\mathbf{P}$, con $\mathbf{Q}$ ortogonal y
   $\mathbf{P}$ simétrica semidefinida positiva.
    1. Demuestre que $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ queda
       determinada por $\mathbf{A}$, y que $\mathbf{Q}$ queda determinada por
       $\mathbf{A}$ cuando $\mathbf{A}$ es invertible. Dé dos descomposiciones
       polares distintas de $\operatorname{diag}(1, 0)$.
    1. Demuestre que $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ es una matriz
       ortogonal lo más cercana posible a $\mathbf{A}$ en la norma de
       Frobenius. Reduzca el problema a maximizar
       $\operatorname{tr}(\mathbf{R}^\top\mathbf{A})$ sobre las matrices
       ortogonales $\mathbf{R}$.
    1. Dos espacios de embeddings que difieren en una rotación pueden alinearse
       a partir de puntos emparejados
       $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ al minimizar
       $\|\mathbf{R}\mathbf{X}-\mathbf{Y}\|_F$ sobre las matrices ortogonales
       $\mathbf{R}$. Use (b) para demostrar que el minimizador es el factor
       polar de $\mathbf{Y}\mathbf{X}^\top$. Pruébelo con $d = 50$, $N = 1000$,
       una matriz ortogonal aleatoria $\mathbf{R}$ (el factor $\mathbf{Q}$ de
       una descomposición QR de una matriz gaussiana), una matriz gaussiana
       $\mathbf{X}$ y $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$, donde
       $\mathbf{E}$ tiene elementos i.i.d. $\mathcal{N}(0, s^2)$ para
       $s\in\{0, 0.1, 1, 3\}$. Compare $\|\hat{\mathbf{R}}-\mathbf{R}\|_F/\sqrt d$
       para esta estimación y para la estimación de mínimos cuadrados sin
       restricciones $\mathbf{Y}\mathbf{X}^{+}$.
   :exlabel:`ex_mdl-svd-low-rank-polar-procrustes`

<!--en:e4bbc2a2-->
1. [code] **Buscador aleatorizado de la imagen.** ● La SVD aleatorizada de la
   :numref:`subsec_mdl-spectrum-control` multiplica $\mathbf{A}$ por una matriz
   gaussiana $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$, ortonormaliza
   $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ en $\mathbf{Q}$ y trunca a rango
   $k$ la SVD de $\mathbf{Q}^\top\mathbf{A}$.
    1. Impleméntela. Construya $\mathbf{A}\in\mathbb{R}^{1000\times500}$ como
       $\mathbf{U}\operatorname{diag}(\sigma_1,\ldots,\sigma_{500})\mathbf{V}^\top$
       con matrices ortonormales aleatorias $\mathbf{U}$ y $\mathbf{V}$, una
       vez con el decaimiento rápido $\sigma_i = e^{-i/5}$ y otra con el
       decaimiento lento $\sigma_i = 1/i$. Para $k = 20$ y $p\in\{0, 5, 10\}$,
       divida el error en norma espectral del resultado de rango $k$ entre
       $\sigma_{k+1}$, el mínimo de la :eqref:`eq_mdl-eckart-young`, y promedie
       sobre 10 realizaciones aleatorias de $\boldsymbol\Omega$. ¿Por qué el
       sobremuestreo por sí solo basta para un espectro pero no para el otro?
    1. Sustituya $\mathbf{Y}$ por
       $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$ para
       $q\in\{1, 2\}$. ¿Cómo cambian los cocientes para cada espectro? Explique
       el efecto de $q$ a partir de los valores singulares de
       $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$. ¿Cuántos productos con
       $\mathbf{A}$ o $\mathbf{A}^\top$ cuesta cada variante?
   :exlabel:`ex_mdl-svd-low-rank-randomized-range-finder`

<!--en:0cd07d81-->
1. [code] **Umbral duro óptimo.** ●● El umbral
   $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ de
   :citet:`Gavish.Donoho.2014` se deduce del comportamiento de una sola
   componente de señal. Sea
   $\mathbf{A} = \theta\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$ una matriz de
   $n\times n$, con vectores unitarios $\mathbf{u},\mathbf{v}$, $\theta > 0$ y
   $\mathbf{N}$ con elementos gaussianos i.i.d.
   $\mathcal{N}(0, \sigma_{\text{noise}}^2)$. Escriba
   $x = \theta/(\sqrt n\,\sigma_{\text{noise}})$ y sea
   $(\sigma_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ la primera terna singular
   de $\mathbf{A}$, con el signo del par elegido de modo que
   $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$. Cuando $n\to\infty$,
   :citet:`Benaych-Georges.Nadakuditi.2012` demuestran que $\sigma_1$ tiende al
   borde del grueso espectral $2\sqrt n\,\sigma_{\text{noise}}$ y que los
   vectores singulares se vuelven ortogonales a $\mathbf{u}$ y $\mathbf{v}$
   cuando $x\le1$, mientras que para $x > 1$

   $$\frac{\sigma_1}{\sqrt n\,\sigma_{\text{noise}}}\to x+\frac1x,\qquad
   (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad
   (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$$

   La transición en $x = 1$ es la contraparte en valores singulares de la
   transición en valores propios en $\beta = \sqrt c$ del ejercicio
   :exref:`ex_mdl-eigendecomposition-spiked-covariance`
   de la :numref:`sec_mdl-eigendecompositions`.

    1. Dos estimaciones de la señal $\theta\,\mathbf{u}\mathbf{v}^\top$ son el
       truncamiento de rango uno $\sigma_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$
       y la matriz nula. Exprese el error cuadrático de Frobenius de cada una
       en función de $\theta$, $\sigma_1$, $\mathbf{u}^\top\hat{\mathbf{u}}$ y
       $\mathbf{v}^\top\hat{\mathbf{v}}$.
    1. Use los límites para demostrar que el truncamiento tiene menor error
       asintótico exactamente cuando $x > \sqrt3$, y que el valor singular en
       $x = \sqrt3$ es $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$. ¿Qué
       intensidades de señal producen un valor singular por encima del borde
       del ruido que, sin embargo, conviene descartar?
    1. Compruebe (a) y (b) para $n = 500$ y $\sigma_{\text{noise}} = 1/\sqrt n$,
       con $x\in\{0.5, 1.2, 1.5, \sqrt3, 2, 3\}$ y 10 realizaciones aleatorias
       en cada caso: compare $\sigma_1$, los cosenos al cuadrado y ambos
       errores con sus límites.
   :exlabel:`ex_mdl-svd-low-rank-optimal-hard-threshold`

<!--en:a4371b20-->
[Discusiones](https://d2l.discourse.group/t/36826)

<!--en:534fc39e-->
Descomposición en valores singulares y aproximación de bajo rango<br>**dos bases ortonormales · cuatro subespacios · Eckart-Young y PCA · pseudoinversa y condicionamiento · LoRA y Muon**

<!--en:6349d81d-->
::: {.slide title="Por qué una sola base no basta en el aprendizaje profundo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:c1455a7b-->
- **Capas rectangulares y tablas de datos:** Las matrices de pesos $\mathbf{W} \in \mathbb{R}^{m \times n}$ y las tablas de datos $\mathbf{X} \in \mathbb{R}^{n \times d}$ no son cuadradas, por lo que no tienen valores propios.

<!--en:6cda47d3-->
- **Dos bases ortonormales ($\mathbf{V}$ y $\mathbf{U}$):** Emparejar una base de entrada $\mathbf{V}$ con una base de salida $\mathbf{U}$ reduce *toda* matriz a estiramientos no negativos $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$.

<!--en:e9c0303f-->
- **Compresión de bajo rango:** Conservar $k = 20$ piezas de rango 1 de una foto de un gato de $400 \times 500$ usa un $9\%$ del almacenamiento con un $8\%$ de error relativo.

<!--en:5b7ae00f-->
::: {.slide title="La SVD: rotar, estirar a lo largo de los ejes, rotar"}

<!--en:c638361f-->
[La factorización]{.kicker}

<!--en:5c02b670-->
- **Teorema ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$):** Toda matriz real de $m \times n$ se factoriza en una matriz ortogonal $\mathbf{U} \in \mathbb{R}^{m \times m}$ (vectores singulares izquierdos $\mathbf{u}_i$), una diagonal $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$ con $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$ y una ortogonal $\mathbf{V} \in \mathbb{R}^{n \times n}$ (vectores singulares derechos $\mathbf{v}_i$).

<!--en:ef55f139-->
- **Acción direccional ($\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$):** Al leer $\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{x}$ de derecha a izquierda, se rota el marco de entrada $\{\mathbf{v}_i\}$ sobre los ejes coordenados ($\mathbf{V}^\top$), se estira el eje $i$ por $\sigma_i$ ($\boldsymbol{\Sigma}$) y se rota sobre el marco de salida $\{\mathbf{u}_i\}$ ($\mathbf{U}$).

<!--en:2721299c-->
::: {.slide title="Formas completa, reducida, compacta y diádica de la SVD"}

<!--en:c5c8a7c2-->
[Representaciones de la SVD]{.kicker}

<!--en:0279e1f4-->
- **SVD completa frente a SVD reducida:** La SVD completa conserva matrices ortogonales cuadradas $\mathbf{U}_{m\times m}, \mathbf{V}_{n\times n}$; la SVD reducida conserva $p = \min(m, n)$ columnas (`full_matrices=False`).

<!--en:a8c3cac7-->
- **SVD compacta ($r = \operatorname{rank}\mathbf{A}$):** Conserva solo los estiramientos positivos $\sigma_1 \ge \cdots \ge \sigma_r > 0$.

<!--en:fb35f186-->
- **Suma diádica:** $\mathbf{A} = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ ordena los productos exteriores de rango 1 de mayor a menor peso.

<!--en:33106fe2-->
::: {.slide title="Demostración de existencia: teorema espectral en AᵀA"}

<!--en:04d85825-->
[Por qué siempre existe la SVD]{.kicker}

<!--en:1fbc43da-->
- **1. Diagonalizar la matriz de Gram semidefinida positiva $\mathbf{A}^\top\mathbf{A}$:** Los vectores propios ortonormales $\mathbf{v}_1, \ldots, \mathbf{v}_n$ tienen valores propios $\lambda_1 \ge \cdots \ge \lambda_n \ge 0$.

<!--en:0a5b5b14-->
- **2. Transformar hacia adelante ($\sigma_i = \sqrt{\lambda_i}$):** Para $i \le r$, definir $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$; para $i > r$, $\|\mathbf{A}\mathbf{v}_i\|^2 = 0 \implies \mathbf{A}\mathbf{v}_i = \mathbf{0}$.

<!--en:3ebde1a3-->
- **3. Ortonormalidad automática:** $\mathbf{u}_i^\top\mathbf{u}_j = \frac{\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \delta_{ij}$.

<!--en:ac5ce1c0-->
::: {.slide title="Ejemplo resuelto: SVD del cizallamiento defectuoso T"}

<!--en:3edeee5b-->
[SVD a mano y numérica]{.kicker}

<!--en:1d57f2ef-->
- **Estiramientos según la razón áurea:** Para $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, $\mathbf{T}^\top\mathbf{T} = \left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ tiene $\operatorname{tr} = 3, \det = 1$ y valores propios $\lambda = (3 \pm \sqrt{5})/2 = \varphi^2, \varphi^{-2}$, donde $\varphi = (1+\sqrt{5})/2 \approx 1.618$, lo que da $\sigma_1 = \varphi \approx 1.618$ y $\sigma_2 = 1/\varphi \approx 0.618$.

<!--en:ae7a0261-->
- **Ángulos de entrada y de salida:** Resolver $(\mathbf{T}^\top\mathbf{T} - \varphi^2\mathbf{I})\mathbf{v}_1 = \mathbf{0}$ produce $\mathbf{v}_1 \propto (1, \varphi)$ a $58.3^\circ$ y $\mathbf{u}_1 = \mathbf{T}\mathbf{v}_1/\varphi \propto (\varphi, 1)$ a $31.7^\circ$, por lo que $\mathbf{T} = \mathbf{R}_{31.7^\circ}\operatorname{diag}(\varphi, 1/\varphi)\mathbf{R}_{58.3^\circ}^\top$:

<!--en:23abfc76-->
::: {.slide title="Ejemplo resuelto: SVD del cizallamiento defectuoso T (cont.)"}

<!--en:3edeee5b-2-->
[SVD a mano y numérica]{.kicker}

<!--en:5f55c37e-->
::: {.slide title="Construcción en código de una SVD rectangular a partir de AᵀA"}

<!--en:3edeee5b-3-->
[SVD a mano y numérica]{.kicker}

<!--en:d138db82-->
Aplicar la receta de la demostración a una matriz de $3 \times 2$ ($\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$, $\lambda = 12 \pm \sqrt{40}$) reproduce `np.linalg.svd` salvo cambios conjuntos de signo $(\mathbf{u}_i, \mathbf{v}_i) \mapsto (-\mathbf{u}_i, -\mathbf{v}_i)$:

<!--en:43def4c0-->
**Por qué las bibliotecas usan la bidiagonalización de Golub-Kahan:** Aunque $\mathbf{A}^\top\mathbf{A}$ demuestra la existencia, formar $\mathbf{A}^\top\mathbf{A}$ en punto flotante eleva al cuadrado el número de condición $\kappa(\mathbf{A})^2$ y borra los valores singulares pequeños. Los métodos de SVD en producción aplican transformaciones ortogonales directamente a $\mathbf{A}$.

<!--en:6786d638-->
::: {.slide title="Estiramiento máximo, normas y relación con los valores propios"}

<!--en:1d0451bf-->
[Valores singulares frente a valores propios]{.kicker}

<!--en:895624a0-->
- **Normas a partir de los valores singulares:** $\|\mathbf{A}\|_2 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \sigma_1$ (alcanzado en $\mathbf{v}_1$) y $\|\mathbf{A}\|_F^2 = \sum_{i=1}^r \sigma_i^2$.

<!--en:87b68b3b-->
- **Valores singulares $\neq$ módulos de los valores propios:** La matriz de ejemplo $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ tiene $|\lambda_{1,2}| = \sqrt{5} \approx 2.236$, mientras que $\sigma_1 \approx 3.618, \sigma_2 \approx 1.382$.

<!--en:8800d6ef-->
- **Identidad de volumen:** $|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| = 5$.

<!--en:e5633e34-->
::: {.slide title="Los cuatro subespacios fundamentales a partir de la SVD"}

<!--en:8d124865-->
[Geometría de subespacios]{.kicker}

<!--en:e24b019b-->
- **Rango exacto ($r = \#\{\sigma_i > 0\}$):** Las matrices ortogonales conservan la dimensión, por lo que $\operatorname{rank}\mathbf{A} = \operatorname{rank}\boldsymbol{\Sigma} = r$.

<!--en:65b49f33-->
- **Bases ortonormales para los cuatro subespacios:**
  - *Espacio fila* $\operatorname{col}(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_r\} \subseteq \mathbb{R}^n$
  - *Espacio nulo* $\ker(\mathbf{A}) = \operatorname{span}\{\mathbf{v}_{r+1}, \ldots, \mathbf{v}_n\} \subseteq \mathbb{R}^n$
  - *Espacio columna* $\operatorname{col}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}_1, \ldots, \mathbf{u}_r\} \subseteq \mathbb{R}^m$
  - *Espacio nulo izquierdo* $\ker(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \ldots, \mathbf{u}_m\} \subseteq \mathbb{R}^m$

<!--en:bcdaf05a-->
- **Biyección sobre el espacio fila:** $\mathbf{A}$ aplica $\mathbf{v}_i \mapsto \sigma_i\mathbf{u}_i$ ($i \le r$) de forma biyectiva y anula $\ker\mathbf{A}$.

<!--en:ab12972a-->
::: {.slide title="Rango numérico y umbralización en punto flotante"}

<!--en:af221f3a-->
[Geometría de subespacios en la práctica]{.kicker}

<!--en:32f43893-->
- **Los ceros exactos no son fiables:** El error de redondeo perturba los valores singulares hasta en $\|\mathbf{E}\|_2 \sim \epsilon_{\text{mach}}\sigma_1$ (desigualdad de Weyl), por lo que un cero matemático suele aparecer como un número diminuto de orden $10^{-15}\sigma_1$ y solo a veces como un $0$ exacto.

<!--en:bafa107f-->
- **Tolerancia estándar para el rango:** `np.linalg.matrix_rank` cuenta los valores singulares que superan $\text{tol} = \sigma_1 \max(m, n)\,\epsilon_{\text{mach}}$:

<!--en:0de1e335-->
::: {.slide title="SVD truncada y teorema de Eckart-Young"}

<!--en:b543f5a2-->
[Mejor aproximación de bajo rango]{.kicker}

<!--en:ffd7cb7c-->
- **SVD truncada de rango $k$:** $\mathbf{A}_k = \sum_{i=1}^k \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ almacena $k(m + n + 1)$ números en lugar de $mn$.

<!--en:2abd922f-->
- **Teorema de Eckart-Young-Mirsky:** $\mathbf{A}_k$ minimiza $\|\mathbf{A} - \mathbf{B}\|$ sobre todas las matrices con $\operatorname{rank}\mathbf{B} \le k$ tanto en norma espectral ($\sigma_{k+1}$) como en norma de Frobenius ($\sqrt{\sum_{i>k}\sigma_i^2}$).

<!--en:ff4cebcb-->
- **Unicidad:** Es única en norma de Frobenius siempre que $\sigma_k > \sigma_{k+1}$.

<!--en:08e958b3-->
::: {.slide title="Demostración de Eckart-Young por intersección de subespacios"}

<!--en:446a2f57-->
[Demostración de Eckart-Young]{.kicker}

<!--en:1c08f8b4-->
- **Recuento de dimensiones ($\dim\mathcal{K} + \dim\mathcal{V} > n$):** Cualquier competidora $\mathbf{B}$ con $\operatorname{rank}\mathbf{B} \le k$ tiene un espacio nulo $\mathcal{K} = \ker\mathbf{B}$ de dimensión al menos $n - k$, mientras que $\mathcal{V} = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_{k+1}\}$ tiene dimensión $k + 1$.

<!--en:8aa8500f-->
- **Intersección no trivial:** Como $(n - k) + (k + 1) = n + 1 > n$, $\mathcal{K} \cap \mathcal{V}$ contiene un vector unitario $\mathbf{x} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i$ ($\sum c_i^2 = 1$) para el cual $\mathbf{B}\mathbf{x} = \mathbf{0}$.

<!--en:af7cdcdc-->
- **Cota inferior:** Sobre este $\mathbf{x}$, $\mathbf{A}$ aún estira al menos en un factor $\sigma_{k+1}$:
  $$\|\mathbf{A} - \mathbf{B}\|_2^2 \ge \|\mathbf{A}\mathbf{x}\|^2 = \sum_{i=1}^{k+1} c_i^2\sigma_i^2 \ge \sigma_{k+1}^2$$

<!--en:d2fe36ab-->
::: {.slide title="Desigualdad de Weyl y demostración en norma de Frobenius"}

<!--en:bbe6e269-->
[Perturbación y cota de Frobenius]{.kicker}

<!--en:c675117a-->
- **Lema de Weyl:** $\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) \le \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y})$, al comparar $\mathbf{X} + \mathbf{Y}$ con el truncamiento de rango $(i+j-2)$, $\mathbf{X}_{i-1} + \mathbf{Y}_{j-1}$.

<!--en:301f86d1-->
- **Estabilidad 1-Lipschitz ($j = 1$):** $|\sigma_i(\mathbf{A} + \mathbf{E}) - \sigma_i(\mathbf{A})| \le \|\mathbf{E}\|_2$.

<!--en:b02dc226-->
- **Demostración en norma de Frobenius ($j = k + 1$):** $\sigma_i(\mathbf{A} - \mathbf{B}) \ge \sigma_{k+i}(\mathbf{A}) \implies \|\mathbf{A} - \mathbf{B}\|_F^2 \ge \sum_{i>k}\sigma_i^2$.

<!--en:8325b921-->
::: {.slide title="Eckart-Young en una fotografía de 400×500"}

<!--en:f4d7a406-->
[Compresión de bajo rango]{.kicker}

<!--en:0401e6b4-->
- **Decaimiento según una ley de potencias ($\sigma_i \propto i^{-1.1}$):** Como las imágenes naturales tienen valores singulares que decaen rápidamente, $k = 20$ díadas capturan el $99.4\%$ de la energía de Frobenius ($8\%$ de error relativo) con solo el $9\%$ de los parámetros, y superan casi en $4\times$ a la proyección sobre las 20 columnas mayores de la imagen ($31\%$ de error).

<!--en:ee83e44a-->
::: {.slide title="Proporción de energía, centrado y eliminación de ruido con SVD"}

<!--en:ac2363f5-->
[Elección del rango k]{.kicker}

<!--en:fc7bc863-->
- **Proporción de energía de Frobenius:** La fracción de energía cuadrática total conservada en el rango $k$ determina directamente el error relativo de Frobenius:
  $$\text{Energy}(k) = \frac{\sum_{i \le k} \sigma_i^2}{\sum_{i=1}^r \sigma_i^2} = 1 - \frac{\|\mathbf{A} - \mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2}$$

<!--en:6bc9b36e-->
- **Dominio de la media y eliminación de ruido de Gavish-Donoho:** En la fotografía sin centrar, $\sigma_1^2$ concentra el $89\%$ de la energía solo por el brillo medio; bajo ruido aditivo $\mathbf{A} = \mathbf{B} + \mathbf{N}$ ($\sigma_{\text{noise}}$), la umbralización dura óptima descarta los valores singulares menores que $\tfrac{4}{\sqrt{3}}\sqrt{n}\,\sigma_{\text{noise}} \approx 2.309\sqrt{n}\,\sigma_{\text{noise}}$.

<!--en:e8285937-->
::: {.slide title="Proporción de energía, centrado y eliminación de ruido con SVD (cont.)"}

<!--en:ac2363f5-2-->
[Elección del rango k]{.kicker}

<!--en:12883fff-->
::: {.slide title="Análisis de componentes principales mediante SVD centrada"}

<!--en:01a7963e-->
[Reducción de dimensionalidad]{.kicker}

<!--en:71672a77-->
- **Centrar primero ($\tilde{\mathbf{X}} = \mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^\top$):** El plano afín óptimo de dimensión $k$ pasa siempre por la media muestral $\bar{\mathbf{x}}$, con covarianza $\mathbf{C} = \tfrac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \tfrac{1}{n}\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$.

<!--en:870e8729-->
- **Varianza máxima = error mínimo:** Por Rayleigh y Eckart-Young, los primeros vectores singulares derechos $\mathbf{v}_1, \ldots, \mathbf{v}_k$ de $\tilde{\mathbf{X}}$ maximizan a la vez la varianza proyectada ($\sigma_i^2/n$) y minimizan el error de reconstrucción:
  $$\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top = \tilde{\mathbf{X}}_k$$

<!--en:1ea42704-->
::: {.slide title="Varianza y error de reconstrucción de PCA en código"}

<!--en:653250e1-->
[PCA en la práctica]{.kicker}

<!--en:e8327347-->
En una nube de 300 puntos rotada $36^\circ$ con desviaciones estándar poblacionales $3.0$ y $0.8$, la SVD de los datos centrados recupera el eje principal e iguala el error cuadrático medio de rango 1 con $\sigma_2^2/n$:

<!--en:e463bb22-->
**¿Qué ocurre si no se centran los datos?** Sin restar `X.mean(0)`, $\mathbf{v}_1$ apunta desde el origen hacia el centro de masa de la nube $\bar{\mathbf{x}}$ en lugar de seguir su eje de mayor dispersión.

<!--en:aa02b9ce-->
::: {.slide title="La pseudoinversa de Moore-Penrose A⁺"}

<!--en:c3ab6d89-->
[Resolución de sistemas lineales]{.kicker}

<!--en:6941a537-->
- **Inversión de los estiramientos no nulos:** Para cualquier $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$, la *pseudoinversa de Moore-Penrose* $\mathbf{A}^+ \in \mathbb{R}^{n \times m}$ es:
  $$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$$
  donde $\boldsymbol{\Sigma}^+_{ii} = 1/\sigma_i$ para $\sigma_i > 0$ y $0$ en caso contrario.

<!--en:584dadfc-->
- **Mínimos cuadrados de norma mínima ($\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$):** En coordenadas singulares $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ y $\mathbf{c} = \mathbf{U}^\top\mathbf{b}$, $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 = \sum_{i \le r}(\sigma_i y_i - c_i)^2 + \sum_{i > r} c_i^2$.

<!--en:5a3a695e-->
- **Papeles disjuntos:** Fijar $y_i = c_i/\sigma_i$ ($i \le r$) minimiza el residuo, mientras que fijar las coordenadas del espacio nulo $y_i = 0$ ($i > r$) minimiza $\|\mathbf{x}\| = \|\mathbf{y}\|$.

<!--en:b89786e5-->
::: {.slide title="La regresión ridge como filtro espectral"}

<!--en:e5951b8f-->
[Mínimos cuadrados regularizados]{.kicker}

<!--en:88887837-->
- **Por qué son peligrosos los valores singulares pequeños:** En $\mathbf{A}^+\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\mathbf{v}_i$, dividir entre un $\sigma_i$ diminuto amplifica el ruido de medición a lo largo de $\mathbf{u}_i$ en un factor $1/\sigma_i$.

<!--en:dce07e2d-->
- **Factores de filtro en regresión ridge frente a SVD truncada:** La regresión ridge $\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 + \lambda\|\mathbf{x}\|^2$ (decaimiento de pesos) atenúa suavemente las direcciones con $\sigma_i^2 \ll \lambda$ en lugar de cortarlas de golpe:
  $$\mathbf{x}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b} = \sum_{i=1}^r \underbrace{\frac{\sigma_i^2}{\sigma_i^2 + \lambda}}_{\text{ridge filter}} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i$$

<!--en:476fa6b8-->
::: {.slide title="La regresión ridge como filtro espectral (cont.)"}

<!--en:e5951b8f-2-->
[Mínimos cuadrados regularizados]{.kicker}

<!--en:dd6280ee-->
::: {.slide title="El número de condición κ(A) = σ₁ / σᵣ"}

<!--en:7fee687a-->
[Sensibilidad y condicionamiento]{.kicker}

<!--en:951dbff6-->
- **Cociente de estiramientos extremos:** $\kappa(\mathbf{A}) = \sigma_1/\sigma_r \ge 1$ ($\kappa = 1$ para una matriz ortogonal $\mathbf{Q}$; $\kappa = \infty$ para matrices singulares).

<!--en:8952f9ff-->
- **Amplificación del error relativo:** Perturbar $\mathbf{A}\mathbf{x} = \mathbf{b}$ en $\delta\mathbf{b}$ amplifica el error relativo de la solución como máximo en un factor $\kappa(\mathbf{A})$: $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$.

<!--en:334a9eb7-->
- **Cuadrado de la matriz de Gram:** $\kappa(\mathbf{A}^\top\mathbf{A}) = (\sigma_1/\sigma_r)^2 = \kappa(\mathbf{A})^2$.

<!--en:532e26c1-->
::: {.slide title="Amplificación del número de condición y valles estrechos"}

<!--en:8ac50f08-->
[Condicionamiento en código y optimización]{.kicker}

<!--en:1a3f826c-->
- **Zigzagueo en el descenso de gradiente:** En $\tfrac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2$, los conjuntos de nivel tienen una razón de ejes $\kappa(\mathbf{A})$ mientras que la hessiana $\mathbf{H} = \mathbf{A}^\top\mathbf{A}$ tiene número de condición $\kappa(\mathbf{A})^2$, lo que hace que el descenso de gradiente rebote entre las paredes empinadas del valle.

<!--en:1a4f4500-->
::: {.slide title="LoRA: adaptación de bajo rango de pesos preentrenados"}

<!--en:c282af95-->
[La SVD en el aprendizaje profundo moderno]{.kicker}

<!--en:66c5e62b-->
- **Rama paralela de rango $k$:** LoRA congela una matriz de pesos preentrenada $\mathbf{W} \in \mathbb{R}^{m \times n}$ y aprende una actualización de rango $k$, $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$ ($\mathbf{B} \in \mathbb{R}^{m \times k}$, $\mathbf{A} \in \mathbb{R}^{k \times n}$):
  $$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$$

<!--en:d88c4699-->
- **Compresión de parámetros de $256\times$:** Para una capa Transformer de $4096 \times 4096$ ($16.8\text{M}$ pesos), el rango $k = 8$ entrena solo $k(m+n) = 65{,}536$ parámetros ($0.39\%$) y se fusiona en $\mathbf{W}$ sin costo adicional en inferencia.

<!--en:e7632779-->
- **Qué establece Eckart-Young:** Cualquier actualización completa $\Delta\mathbf{W}_{\text{full}}$ puede aproximarse con un error máximo de $\sigma_{k+1}(\Delta\mathbf{W}_{\text{full}})$ mediante un adaptador de rango $k$; LoRA funciona cuando *alguna* actualización de bajo rango alcanza una pérdida baja, un hallazgo empírico más que una consecuencia de Eckart-Young.

<!--en:bb7116ae-->
::: {.slide title="Descomposición polar y el bucle de Newton-Schulz de Muon"}

<!--en:3404bb3f-->
[Actualizaciones matriciales ortogonalizadas]{.kicker}

<!--en:848c8ee2-->
- **Factor polar ($\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$):** Matriz ortogonal más cercana ($\sigma_i \to 1$), utilizada por Muon para actualizar todas las direcciones activas a escala unitaria.

<!--en:16ebe4d9-->
- **Bucle de Newton-Schulz con productos matriciales:** Iterar $\mathbf{X}_{t+1} = \tfrac{1}{2}(3\mathbf{X}_t - \mathbf{X}_t\mathbf{X}_t^\top\mathbf{X}_t)$ a partir de $\mathbf{M}/\|\mathbf{M}\|_F$ aplica $p(\sigma) = \tfrac{1}{2}(3\sigma - \sigma^3) \to 1$.

<!--en:01874494-->
::: {.slide title="Descomposición polar y el bucle de Newton-Schulz de Muon (cont.)"}

<!--en:3404bb3f-2-->
[Actualizaciones matriciales ortogonalizadas]{.kicker}

<!--en:caa05cc5-->
::: {.slide title="Normalización espectral y medición del decaimiento"}

<!--en:12a018c4-->
[Control y auditoría de espectros]{.kicker}

<!--en:4324e5b6-->
- **Control de Lipschitz mediante $\sigma_1 = \|\mathbf{W}\|_2$:** Como $\|\mathbf{W}\mathbf{x} - \mathbf{W}\mathbf{x}'\| \le \sigma_1\|\mathbf{x} - \mathbf{x}'\|$, la normalización espectral divide $\mathbf{W}$ por una estimación de $\sigma_1$ actualizada con 1 paso de iteración de la potencia alternada ($\mathbf{u} \leftarrow \mathbf{W}\mathbf{v}$, $\mathbf{v} \leftarrow \mathbf{W}^\top\mathbf{u}$) por actualización.

<!--en:0cf125e8-->
- **El bajo rango debe medirse, no suponerse:** Comparar una matriz de ruido gaussiano de $400 \times 500$ con la fotografía centrada del gato muestra por qué la compresión de bajo rango requiere decaimiento espectral:

<!--en:77589ef0-->
::: {.slide title="Repaso de conceptos: SVD, Eckart-Young y condicionamiento"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:f2fddd7e-->
1. **Valores singulares frente a valores propios:** Para $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ con valores propios $2 \pm i$ ($|\lambda| = \sqrt{5}$), ¿son sus valores singulares iguales a $\sqrt{5}$? ¿Cómo se relacionan $\sigma_1, \sigma_2$ con $\det\mathbf{A} = 5$?

<!--en:e4ee50ac-->
2. **Número de condición del cizallamiento:** El cizallamiento $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ tiene valores singulares $\sigma_1 = \varphi$ y $\sigma_2 = 1/\varphi$ ($\varphi \approx 1.618$). ¿Cuánto valen $\kappa(\mathbf{T})$ y $\kappa(\mathbf{T}^\top\mathbf{T})$?

<!--en:56eaab30-->
3. **Pseudoinversa subdeterminada:** ¿Qué solución $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ devuelve la pseudoinversa para la única ecuación $x_1 + x_2 = 2$, y por qué?

<!--en:51647851-->
**Respuestas:**
**1.** No: $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ tiene valores propios $\sigma_{1,2}^2 = (15 \pm 5\sqrt{5})/2$, lo que da $\sigma_1 \approx 3.618$ y $\sigma_2 \approx 1.382$; su producto es $\sigma_1\sigma_2 = 5 = |\det\mathbf{A}| = |\lambda_1\lambda_2|$.
**2.** $\kappa(\mathbf{T}) = \sigma_1/\sigma_2 = \varphi / (1/\varphi) = \varphi^2 \approx 2.618$, y formar la matriz de Gram lo eleva al cuadrado a $\kappa(\mathbf{T}^\top\mathbf{T}) = \varphi^4 \approx 6.854$.
**3.** $\hat{\mathbf{x}} = (1, 1)$, el único punto de la recta $x_1 + x_2 = 2$ más cercano al origen (componente nula a lo largo del vector del espacio nulo $(1, -1)$).

<!--en:bdfd89ce-->
::: {.slide title="Resumen: descomposición en valores singulares"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:90899ac6-->
| Concepto / herramienta | Expresión matemática | Propiedad clave y papel en el aprendizaje profundo |

<!--en:7e10e6bb-->
| **SVD y suma diádica** | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ | Existe para cualquier matriz de $m \times n$; $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$ con $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ |

<!--en:a31b6905-->
| **Cuatro subespacios y normas** | $r = \#\{\sigma_i > 0\}$, $\|\mathbf{A}\|_2 = \sigma_1$, $\|\mathbf{A}\|_F^2 = \sum \sigma_i^2$ | $\mathbf{v}_{1..r}$ generan el espacio fila, $\mathbf{v}_{r+1..n}$ el espacio nulo, $\mathbf{u}_{1..r}$ el espacio columna y $\mathbf{u}_{r+1..m}$ el espacio nulo izquierdo |

<!--en:6dcfc3e0-->
| **Eckart-Young y PCA** | $\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$, $\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i>k} \sigma_i^2$ | La SVD truncada $\mathbf{A}_k$ es la aproximación óptima de rango $k$; en datos centrados, $\tilde{\mathbf{X}}_k$ da el PCA |

<!--en:46013541-->
| **Pseudoinversa y ridge** | $\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$, filtro $\frac{\sigma_i^2}{\sigma_i^2 + \lambda}$ | $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ es el ajuste de mínimos cuadrados de norma mínima; la regresión ridge amortigua el ruido de $\sigma_i$ pequeños |

<!--en:507f86d3-->
| **Número de condición $\kappa(\mathbf{A})$** | $\kappa(\mathbf{A}) = \sigma_1/\sigma_r$, $\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$ | Acota la amplificación del error y el alargamiento del valle; $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ |

<!--en:a15e9770-->
| **LoRA, Muon y Lipschitz** | $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$, $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$, $\mathbf{W}/\sigma_1$ | LoRA comprime adaptadores; Newton-Schulz calcula $\mathbf{U}\mathbf{V}^\top$ para Muon; $\sigma_1$ acota el estiramiento de la capa |
