<!--en:abc623fb-->
# Bayes ingenuo

<!--en:2528f4d3-->
En la :numref:`sec_softmax_concise` entrenamos la regresión softmax en
Fashion-MNIST aplicando descenso de gradiente directamente sobre la
probabilidad de la etiqueta dada la imagen. Ese ajuste produjo 7850
parámetros (un peso por cada píxel y clase, más diez términos constantes),
alcanzó aproximadamente un 83 % de exactitud y superó la comprobación de
calibración de la :numref:`sec_classification`. Sin embargo, el descenso de
gradiente no es la única forma de construir un clasificador. En su lugar,
podemos describir cómo genera cada clase sus imágenes, capturando el aspecto
típico de un abrigo o una sandalia, y dejar que el teorema de Bayes invierta
esa descripción para obtener una predicción. ¿Qué tal funciona esta
alternativa y a qué renunciamos al elegirla?

<!--en:1430b057-->
El obstáculo inmediato es la escala. Describir qué aspecto tienen los abrigos
implica asignar una probabilidad a cada imagen posible. Incluso si
simplificamos cada píxel a un solo bit (con tinta o en blanco), hay muchas
más imágenes posibles de $28\times28$ que átomos en el universo observable,
mientras que solo disponemos de 60 000 imágenes de entrenamiento. El
clasificador de *Bayes ingenuo* (en inglés, naive Bayes) sortea este
obstáculo con un único supuesto audaz: una vez conocida la clase, las
características no aportan información unas sobre otras.

<!--en:50359633-->
Esta idea se remonta al trabajo pionero de Maron sobre la clasificación de
documentos según las palabras que contienen :cite:`Maron.1961`, y fue la base
de los filtros de spam de la década de 1990
:cite:`Sahami.Dumais.Heckerman.ea.1998`. Bajo el supuesto de independencia,
un filtro de spam solo necesita saber con qué frecuencia aparece cada palabra
en el spam frente al correo normal, y un clasificador de prendas solo
necesita saber con qué frecuencia tiene tinta cada píxel en cada clase. El
entrenamiento se reduce a contar y la predicción se reduce a multiplicar.

<!--en:5dfbbf4b-->
Bayes ingenuo es el clasificador *generativo* más sencillo, construido a
partir de un modelo de cómo produce cada clase sus entradas. Se ajusta en una
sola pasada por los datos sin necesidad de un optimizador, y maneja las
características faltantes con limpieza al omitir sus factores. Su supuesto
de independencia es evidentemente falso para las imágenes, como ocurre con la
mayoría de los datos reales, y ningún otro modelo ilustra con tanta claridad
qué efecto tiene un supuesto de independencia falso sobre las decisiones y
las probabilidades de un clasificador.

<!--en:052c1db3-->
Esta sección sirve como caso de estudio del capítulo. Tras las cotas de
generalización de la :numref:`sec_mdl-generalization-bounds`, las matemáticas
aquí son ligeras; el valor reside en reunir las herramientas del capítulo en
un único modelo concreto. La máxima verosimilitud ajusta sus parámetros, una
distribución a posteriori beta los suaviza, el bootstrap añade una barra de
error a su exactitud y una comprobación de fiabilidad pone a prueba sus
probabilidades.

<!--en:f2b9cc2a-->
La siguiente implementación utiliza NumPy puro; el framework de aprendizaje
profundo solo proporciona el cargador de datos.

<!--en:f509a7a0-->
## El teorema de Bayes para la clasificación

<!--en:baf7914a-->
Existen dos vías para obtener la probabilidad de una etiqueta dada una
entrada. Anteriormente en este libro aprendimos esa probabilidad de forma
directa. Aquí tomamos la vía indirecta mediante un modelo de las entradas,
vemos por qué resulta intratable en toda su generalidad y la hacemos viable
con el supuesto que da nombre al clasificador.

<!--en:23886dc9-->
### La vía generativa

<!--en:55333ae3-->
Un clasificador asigna una etiqueta $y\in\{1,\ldots,K\}$ a una entrada
$\mathbf x$. Si conociéramos la verdadera distribución a posteriori
$p(y\mid\mathbf x)$ (la probabilidad de cada etiqueta dada la entrada), la
regla de decisión que acierta con mayor frecuencia elige la etiqueta más
probable,

<!--en:2adc04ad-->
En Fashion-MNIST, $K=10$. Si cada uno de los 784 píxeles se registra como
con tinta o en blanco, entonces $\mathbf x$ es uno de los $2^{784}$ patrones
binarios posibles. Como $784\log_{10}2=236.0$, esto equivale a
aproximadamente $10^{236}$ imágenes distintas. Una tabla de consulta para
$p(y\mid\mathbf x)$ necesitaría una fila por cada patrón, y 60 000 imágenes
de entrenamiento dejan prácticamente todas vacías.

<!--en:78c00ee4-->
El teorema de Bayes (:numref:`sec_mdl-joint-distributions`) reescribe la
distribución a posteriori como
$p(y\mid\mathbf x)=p(\mathbf x\mid y)\,p(y)/p(\mathbf x)$. Como el
denominador $p(\mathbf x)$ no depende de $y$, no puede alterar qué clase
alcanza el máximo:

<!--en:804afcdf-->
Para cada clase, el clasificador multiplica la probabilidad de la imagen
bajo esa clase por la frecuencia general de la clase. Llamamos a este
producto $p(\mathbf x\mid y)\,p(y)$ el *numerador de Bayes*. Al dividir los
$K$ numeradores por su suma se restituye $p(\mathbf x)$ y se recupera la
distribución a posteriori completa.

<!--en:5e9fcc3d-->
Esto divide la clasificación en dos grandes familias. Un *clasificador
generativo* modela cómo se originan las entradas de cada clase combinando la
distribución condicional de la clase $p(\mathbf x\mid y)$ con la
distribución a priori $p(y)$, y luego aplica el teorema de Bayes. Un
*clasificador discriminativo* modela $p(y\mid\mathbf x)$ directamente y
nunca describe cómo se generan las entradas; la regresión softmax
(:numref:`sec_softmax`) es el ejemplo prototípico.

<!--en:d1524dfe-->
Cabe objetar con razón que el teorema de Bayes no ha resuelto el problema de
escala: $p(\mathbf x\mid y)$ sigue siendo una distribución sobre $2^{784}$
patrones. Esa objeción es acertada, y la regla de la cadena de la
probabilidad señala exactamente dónde reside la explosión combinatoria. Al
desarrollar una característica cada vez,

<!--en:cd96d3d4-->
Cada factor se condiciona a todo el historial de características anteriores,
de modo que el último factor por sí solo requiere una tabla sobre $2^{d-1}$
historiales. La siguiente subsección prescinde por completo de esos
historiales.

<!--en:01f7eb83-->
### El supuesto ingenuo

<!--en:2922b056-->
Para estimar $p(\mathbf x\mid y)$ a partir de un conjunto de datos realista,
necesitamos muchos menos parámetros. El supuesto ingenuo afirma, en términos
sencillos, que una vez conocida la clase de la prenda, saber que un píxel
tiene tinta no aporta información adicional sobre ningún otro píxel. En
símbolos, las características son *condicionalmente independientes dada la
etiqueta*, de modo que cada factor de la regla de la cadena olvida su
historial:

<!--en:346e9efb-->
Para píxeles binarios, cada factor queda determinado por un único número: la
probabilidad de que el píxel $i$ tenga tinta en la clase $y$. Una
distribución $p(\mathbf x\mid y)$ sin restricciones requiere $2^{784}-1$
probabilidades libres por clase, mientras que el modelo factorizado solo
requiere $784$. Cada uno de esos 784 números es una frecuencia ordinaria que
se estima a partir de 6000 imágenes de entrenamiento por clase con un error
estándar de como máximo $0.5/\sqrt{6000}\approx0.0065$
(:numref:`sec_mdl-statistics`). Ambos modelos necesitan además $K-1=9$
números para la probabilidad a priori de la clase.

<!--en:56282045-->
Observemos que este supuesto es una condición conjunta sobre las $d$
características a la vez; no basta con comprobar pares de características
para verificarlo. Dentro de una misma clase, supongamos que $x_1$ y $x_2$
son bits equilibrados independientes y que $x_3=x_1\oplus x_2$ vale $1$
cuando exactamente uno de ellos es $1$. Cada par de características es
independiente, pero la tercera queda completamente determinada por las otras
dos. Como resultado, el patrón $(1,1,1)$ tiene una probabilidad real de $0$,
mientras que el producto de las tres marginales le asigna $\tfrac18$
(ejercicio :exref:`ex_mdl-naive-bayes-xor`).

<!--en:32dd066f-->
Representada como un grafo dirigido con una flecha desde cada variable hacia
aquellas sobre las que influye directamente, la factorización forma una
estrella: la etiqueta $y$ es el padre de todas las características y no hay
aristas que conecten las características entre sí
(:numref:`fig_mdl-naive-independence`, izquierda). Un modelo más rico que
conserve las dependencias condicionales entre características añade aristas
entre ellas (derecha).

<!--en:a7cfdb0c-->
![Estructuras de independencia condicional. Izquierda: en Bayes ingenuo, la etiqueta $y$ es padre de cada característica y ninguna arista conecta las características entre sí, lo que representa $p(\mathbf x\mid y)=\prod_i p(x_i\mid y)$. Derecha: un modelo que conserva la dependencia condicional entre características añade aristas entre ellas.](../img/mdl-prob-naive-independence.svg)

<!--en:20a644af-->
Al sustituir la factorización de la :eqref:`eq_mdl-naive_assumption` en el
teorema de Bayes obtenemos la *regla de Bayes ingenuo* :cite:`Maron.1961`:

<!--en:9a362235-->
En el caso de las imágenes, este supuesto es claramente falso. Los píxeles
vecinos de una prenda tienen tinta juntos o quedan en blanco juntos porque
pertenecen a la misma manga o al mismo dobladillo. A continuación mediremos
hasta qué punto falla el supuesto en Fashion-MNIST y qué consecuencias tiene
ese fallo para el clasificador.

<!--en:635cadee-->
### Un filtro de spam de dos palabras

<!--en:808a1cf3-->
Antes de pasar a 784 píxeles, desarrollemos a mano el ejemplo más pequeño
posible. Consideremos un filtro de correo electrónico que solo inspecciona
dos características binarias: si un mensaje contiene la palabra «free» y si
contiene «meeting». Supongamos que el conjunto de entrenamiento consta de
diez mensajes (4 de spam y 6 normales) con los siguientes recuentos:

<!--en:d758ca69-->
| | spam (4 correos) | normal (6 correos) |

<!--en:98230d4c-->
| contiene «free» | 3 | 1 |

<!--en:6dc72ec6-->
| contiene «meeting» | 0 | 4 |

<!--en:d34c566d-->
Un simple recuento proporciona todos los números que necesita el modelo. La
probabilidad a priori es $\hat p(\text{spam})=4/10=0.4$. La palabra «free»
aparece en $3/4$ de los correos de spam y en $1/6$ de los correos normales,
mientras que «meeting» aparece en $0/4$ de los de spam y en $4/6$ de los
normales. Supongamos ahora que un mensaje nuevo contiene «free» y no
contiene «meeting». Sus dos numeradores de Bayes son

<!--en:df1d6b32-->
lo que da una probabilidad a posteriori de spam de
$0.30/(0.30+0.033)=0.90$. El mismo cálculo resulta aún más transparente
expresado mediante cocientes de probabilidades. Cada característica
observada multiplica el cociente de probabilidades a priori por su razón de
verosimilitudes, es decir, la probabilidad de lo observado bajo la hipótesis
de spam dividida por su probabilidad bajo correo normal:

<!--en:92aa849d-->
Un cociente de probabilidades de $9$ a $1$ corresponde a una probabilidad de
$9/10$. El clasificador de 784 píxeles que construiremos a continuación
repite exactamente este mismo cálculo, solo que con 784 razones de
verosimilitudes en lugar de dos. Volveremos a este pequeño filtro tres veces
más: cuando un recuento sea cero, cuando pasemos a logaritmos y cuando una
característica se cuente dos veces.

<!--en:dcc5b874-->
## Aprendizaje por conteo

<!--en:b7a14c19-->
La regla de Bayes ingenuo requiere la probabilidad a priori de la clase y una
probabilidad por cada clase y característica. ¿De dónde provienen estas
estimaciones y cómo puede una computadora evaluar un producto de 785
probabilidades sin que se pierdan por subdesbordamiento numérico (en inglés,
underflow)?

<!--en:4b6feeb1-->
### Máxima verosimilitud y suavizado

<!--en:c50f2d7c-->
En el filtro de spam nos limitamos a usar las frecuencias observadas. La
máxima verosimilitud justifica esa elección y muestra también dónde falla.
Escribamos $\theta_{iy}=p(x_i=1\mid y)$ para la probabilidad de que la
característica $i$ esté activa en la clase $y$. Supongamos que la clase $y$
aparece $n_y$ veces entre $n$ ejemplos de entrenamiento y que la
característica $i$ está activa en $n_{iy}$ de esos ejemplos. Bajo la
factorización de Bayes ingenuo, la log-verosimilitud de todo el conjunto de
entrenamiento se descompone en un término para la probabilidad a priori de la
clase y un término independiente para cada clase y característica:

<!--en:ab49bbbb-->
Cada término entre corchetes es la log-verosimilitud de obtener $n_{iy}$ caras
en $n_y$ lanzamientos de una moneda con sesgo $\theta_{iy}$, por lo que cada
parámetro puede ajustarse por separado. Como la estimación de máxima
verosimilitud del sesgo de una moneda es su frecuencia observada
(:numref:`sec_mdl-maximum_likelihood`), obtenemos
$\hat\theta_{iy}=n_{iy}/n_y$ y $\hat p(y)=n_y/n$.

<!--en:e88fffc2-->
Sin embargo, usar directamente las frecuencias observadas entraña un riesgo
grave. Si la característica $i$ nunca aparece en los ejemplos de entrenamiento
de la clase $y$, entonces $\hat\theta_{iy}=0$, y cualquier ejemplo futuro con
la característica $i$ activa recibe un numerador de Bayes igual a $0$ para la
clase $y$, sin importar lo que indiquen todas las demás características. Una
sola característica veta la clase. El filtro de spam de dos palabras ya tiene
uno de esos ceros: «meeting» nunca apareció en los cuatro correos de spam de
entrenamiento, de modo que un mensaje que contenga tanto «free» como «meeting»
obtiene un numerador de spam de $0.4\cdot\frac34\cdot0=0$ y se clasifica como
normal con total certeza. Más adelante comprobaremos con qué frecuencia un
píxel de Fashion-MNIST nunca aparece entintado en una clase dada.

<!--en:8a6cb7da-->
El remedio estándar es el *suavizado de Laplace* (en inglés, Laplace
smoothing) :cite:`Laplace.1814`: añadir un ejemplo imaginario con la
característica activa y otro con ella inactiva, lo que da

<!--en:042dae21-->
Esto acerca ligeramente cada estimación a $\tfrac12$ y garantiza que ninguna
probabilidad estimada sea nunca $0$ ni $1$.

<!--en:eb1e1212-->
El suavizado de Laplace también tiene una interpretación bayesiana muy clara.
Con una distribución a priori uniforme sobre $\theta$, observar $n_{iy}$
éxitos en $n_y$ ensayos produce la distribución a posteriori
$\mathrm{Beta}(n_{iy}+1,\,n_y-n_{iy}+1)$, cuya media es precisamente
$(n_{iy}+1)/(n_y+2)$ (:numref:`sec_mdl-exponential-family`); Laplace llamó a
esto la regla de sucesión.

<!--en:178e0bd3-->
Al volver al filtro de spam de dos palabras, el suavizado cambia las
probabilidades estimadas de «free» y «meeting» a $4/6$ y $1/6$ en el spam, y a
$2/8$ y $5/8$ en el correo normal, mientras mantiene la probabilidad a
priori en $0.4$. El mensaje que contiene ambas palabras tiene ahora
numeradores de Bayes de $0.4\cdot\frac46\cdot\frac16=0.044$ y
$0.6\cdot\frac28\cdot\frac58=0.094$, lo que da una probabilidad de spam de
$0.32$ en lugar de $0$. Por su parte, el primer mensaje («free» sin «meeting»)
baja de $0.90$ a $0.80$, lo que refleja que cuatro correos de spam son un
indicio modesto de que el spam nunca menciona una reunión.

<!--en:f8975eb4-->
### Puntuaciones en espacio logarítmico

<!--en:6b883235-->
Incluso con suavizado, evaluar directamente la regla de Bayes ingenuo
multiplica $d+1$ números entre $0$ y $1$, y para una imagen ese producto es
ínfimo. Si cada factor fuera $\tfrac12$, el producto de 784 factores sería
$2^{-784}\approx10^{-236}$. El menor número positivo de punto flotante de
precisión simple es aproximadamente $1.4\cdot10^{-45}$ y el menor número
positivo de precisión doble es aproximadamente $4.9\cdot10^{-324}$, por lo que
el producto cae de inmediato a $0$ por subdesbordamiento en precisión simple.
La precisión doble resiste $2^{-784}$, pero no las puntuaciones de imágenes
reales que calcularemos más adelante, algunas de las cuales descienden cerca
de $10^{-1000}$.

<!--en:58741644-->
Tomar logaritmos convierte el producto en una suma. Como $\log$ es
estrictamente creciente, no altera la clase ganadora (en la
:numref:`sec_mdl-numerical-stability-conditioning` se analiza esta técnica en
general). Si definimos la *puntuación de clase* $s_y(\mathbf x)$ como el
logaritmo del numerador de Bayes, la regla de decisión pasa a ser

<!--en:71226b70-->
Una suma de 785 logaritmos sustituye a un producto de 785 probabilidades, y
todos los términos permanecen finitos siempre que ninguna probabilidad sea
$0$, algo que el suavizado garantiza. Para el filtro de spam sin suavizado, las
puntuaciones logarítmicas del primer mensaje son $\log0.30=-1.20$ y
$\log\frac1{30}=-3.40$; su diferencia, $2.20=\log 9$, es precisamente el
logaritmo del cociente de probabilidades a posteriori que calculamos a mano.

<!--en:2f2c76ae-->
### Fronteras de decisión lineales

<!--en:73adb544-->
Para características binarias, la puntuación de clase se simplifica en una
forma muy familiar, y esa forma revela qué clasificadores puede representar
Bayes ingenuo. Una característica binaria aporta $\log\theta_{iy}$ cuando está
activa y $\log(1-\theta_{iy})$ cuando está inactiva, de modo que
$\log p(x_i\mid y)=x_i\log\theta_{iy}+(1-x_i)\log(1-\theta_{iy})$. Al agrupar
los términos que multiplican a $x_i$ y los que no lo hacen obtenemos

<!--en:2a520fa6-->
Cada píxel entintado suma $w_{iy}$, el logaritmo del cociente de probabilidades
(en inglés, log-odds) de que el píxel $i$ tenga tinta en la clase $y$, y el término
constante $b_y$ es la puntuación de una imagen completamente en blanco. Como
cada puntuación de clase es afín en $\mathbf x$, la frontera de decisión entre
dos clases cualesquiera, donde sus puntuaciones empatan, es un hiperplano
:cite:`Bishop.2006`. Este es el primero de los dos resultados de esta sección
que conviene recordar: Bayes ingenuo de Bernoulli es un clasificador lineal
perteneciente exactamente a la misma familia que la regresión softmax, con
arrays de parámetros exactamente con las mismas formas ($784\times10$ pesos y
$10$ términos constantes). Los dos métodos solo difieren en cómo eligen esos
números: mediante el conteo de frecuencias o mediante descenso de gradiente
sobre $p(y\mid\mathbf x)$. Para dos clases, la distribución a posteriori se
reduce a una sigmoide de la diferencia de puntuaciones,
$p(y=1\mid\mathbf x)=\operatorname{sigmoid}\bigl((\mathbf w_1-\mathbf w_0)^\top\mathbf x+b_1-b_0\bigr)$,
que tiene exactamente la misma forma que la regresión logística (ejercicio
:exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`).

<!--en:0ead35cf-->
Que la frontera siga siendo lineal depende de la distribución de las
características. Bayes ingenuo gaussiano modela cada característica continua
$x_i$ en la clase $y$ como una distribución gaussiana con media $\mu_{iy}$ y
varianza $\sigma_{iy}^2$, lo que aporta $-(x_i-\mu_{iy})^2/(2\sigma_{iy}^2)$ a
la puntuación de clase. Si cada característica comparte la misma varianza en
todas las clases, los términos $x_i^2$ son idénticos en todas las
puntuaciones, se cancelan en toda comparación entre pares y dejan una frontera
lineal. Con varianzas específicas de cada clase, los términos $x_i^2$
sobreviven y la frontera se vuelve cuadrática en cada $x_i$, aunque sigue sin
incluir términos cruzados $x_ix_j$ (ejercicio
:exref:`ex_mdl-naive-bayes-gaussian-boundaries`).

<!--en:1a697642-->
El caso gaussiano permite visualizar cuánto importa el método de ajuste. En la
:numref:`fig_mdl-naive-genvdisc`, las dos características están fuertemente
correlacionadas dentro de cada clase, lo que inclina ambas nubes de puntos en
diagonal. Bayes ingenuo ajusta cada clase con una gaussiana alineada con los
ejes (con varianzas iguales en ambas clases, por lo que su frontera es una
línea recta). Como las elipses alineadas con los ejes ignoran la inclinación,
la frontera resultante atraviesa ambas nubes y clasifica mal el 19 % de los
puntos. El panel derecho muestra la frontera lineal obtenida al ajustar
$p(y\mid\mathbf x)$ directamente con suficientes datos. Esta se alinea con la
inclinación y alcanza una tasa de error del 7 %, que es óptima para este
problema: ningún clasificador de ningún tipo puede hacerlo mejor.

<!--en:fb6999d3-->
![Dos vías hacia un clasificador lineal sobre los mismos datos, donde las dos características están correlacionadas dentro de cada clase. Izquierda: el ajuste generativo ingenuo modela cada clase como una gaussiana con características independientes (elipses a una y dos desviaciones estándar) y deduce la frontera mediante el teorema de Bayes. Derecha: la frontera lineal ajustada directamente a $p(y\mid\mathbf x)$. Las tasas de error son valores poblacionales para probabilidades a priori iguales.](../img/mdl-prob-naive-genvdisc.svg)

<!--en:06059a11-->
Históricamente, el texto, más que los píxeles, ha sido la aplicación
emblemática de Bayes ingenuo: un filtro de spam real es solo el ejemplo de dos
palabras escalado a decenas de miles de palabras
:cite:`Manning.Raghavan.Schutze.2008`. Un documento puede representarse bien
por qué palabras aparecen o bien por cuántas veces ocurre cada una, y la
puntuación de clase es lineal en ambos casos. Aquí nos quedamos con los
píxeles; el ejercicio :exref:`ex_mdl-naive-bayes-two-event-models` desarrolla
ambos modelos de sucesos para texto y muestra cómo pueden discrepar sobre un
mismo documento.

<!--en:6108c417-->
## Fashion-MNIST mediante conteo

<!--en:8af2e41b-->
Un filtro de spam de dos palabras es fácil de comprobar a mano. Solo probándolo
sabremos si ese mismo conteo sencillo funciona con 784 píxeles visiblemente
correlacionados, y con Fashion-MNIST podemos comparar el resultado directamente
con la regresión softmax sobre exactamente las mismas imágenes.

<!--en:392ba6f4-->
### Píxeles binarios

<!--en:7a702270-->
Fashion-MNIST :cite:`Xiao.Rasul.Vollgraf.2017` consta de 60 000 imágenes de
entrenamiento y 10 000 de prueba repartidas en diez clases de prendas, cada una
en una cuadrícula de $28\times28$ en escala de grises
(:numref:`sec_fashion_mnist`). Como los píxeles del fondo valen estrictamente
$0$, podemos convertir cada imagen en un vector binario asignando $x_i=1$ donde
el píxel $i$ es positivo (parte de la prenda) y $x_i=0$ en el fondo. El cargador
de datos entrega las imágenes sin procesar de ambas particiones, que aplanamos
en vectores de 784 características binarias.

<!--en:c352e32b-->
Aproximadamente la mitad de los píxeles tienen tinta. Cada clase tiene 6000
imágenes de entrenamiento y 1000 imágenes de prueba, de modo que la distribución
a priori estimada es uniforme e igual a $0.1$, y suma la misma constante a la
puntuación de cada clase; conservamos el término de la distribución a priori en
el código para que la implementación siga siendo general.

<!--en:83adc49d-->
### Plantillas y muestras

<!--en:6947299e-->
El entrenamiento solo requiere dos recuentos: el número de imágenes de cada
clase, $n_y$, y el número de esas imágenes en las que cada píxel tiene tinta,
$n_{iy}$. La celda siguiente guarda las estimaciones con suavizado de Laplace
$\hat\theta_{iy}$ en `P_xy`, con una fila por clase. Al mismo tiempo, responde a
la pregunta práctica que planteamos sobre el suavizado: ¿cuántos píxeles nunca
tienen tinta en las imágenes de entrenamiento de una clase y cuántas imágenes de
prueba tienen tinta en alguno de ellos?

<!--en:5a5dd9f8-->
Los recuentos nulos son bastante raros aquí: cuatro de las diez clases no tienen
ninguno, los pantalones tienen 13 y las zapatillas tienen 57 (ya que son bajas y
dejan en blanco la parte superior del recuadro). En todo el conjunto de prueba,
solo 5 imágenes tienen tinta en un píxel que nunca apareció con tinta en su
clase verdadera durante el entrenamiento. Sin suavizado, cada una de esas cinco
imágenes recibiría una puntuación de $-\infty$ para su clase verdadera y
quedaría mal clasificada por mucho que los otros 783 píxeles la respaldaran.

<!--en:2ca4132a-->
Como cada fila de `P_xy` registra la fracción de imágenes de entrenamiento en
las que cada píxel tiene tinta, podemos cambiar la forma de las diez filas de
nuevo a imágenes de $28\times28$ para ver qué ha aprendido el modelo sobre cada
clase de prenda.

<!--en:03c0b14b-->
Las plantillas resultantes parecen contornos suaves y difusos de las diez
prendas. Como cada plantilla es solo la media por píxel de su clase, ese
desenfoque refleja la variación real en la forma y la posición de las prendas.
Cualquier modelo que reproduzca las frecuencias por píxel de los datos, suponga
o no independencia, produce exactamente las mismas plantillas; el desenfoque
pertenece a los datos, no al supuesto. Lo que añade el supuesto ingenuo es la
afirmación de que estas medias, junto con la distribución a priori, son todo lo
que hace falta saber. Para ver qué implica esa afirmación, podemos generar
imágenes sintéticas a partir del modelo lanzando una moneda independiente con
probabilidad $\hat\theta_{iy}$ para cada píxel.

<!--en:af45edc5-->
Cada muestra capta la silueta general correcta, pero sus bordes son irregulares
y moteados porque cada píxel del contorno se decide con su propio lanzamiento
independiente de moneda. Podemos cuantificar esa diferencia visual directamente.
Al recorrer una fila de una imagen real, la tinta y el fondo se alternan solo
unas pocas veces; en una muestra del modelo deberían alternarse con mucha mayor
frecuencia. A continuación comparamos tanto la proporción global de tinta como
el número medio de cambios entre tinta y fondo por fila en el conjunto de
entrenamiento y en 1000 muestras generadas por clase.

<!--en:cfb189a6-->
Las muestras contienen la misma cantidad global de tinta que los datos reales,
como debe ser, ya que cada píxel tiene la probabilidad marginal correcta. Sin
embargo, saltan entre tinta y fondo con mucha más frecuencia: alrededor de 5
cambios por fila en lugar de 3 en los suéteres, y unos 8 en lugar de 3 en las
sandalias y los bolsos. Las prendas reales tienen contornos suaves porque los
píxeles vecinos tienden a coincidir, y esa coincidencia local es precisamente lo
que descarta el supuesto de independencia.

<!--en:0ab99c4f-->
### Comprobación del supuesto

<!--en:6bcb9b92-->
Las muestras generadas muestran cómo falla el supuesto de independencia en la
imagen en conjunto; un solo par de píxeles lo concreta con cifras precisas.
Consideremos dos píxeles vecinos a lo largo del dobladillo inferior de los
suéteres, en la fila 26 y las columnas 14 y 15. Si esos dos píxeles fueran
condicionalmente independientes dada la clase, la fracción de suéteres en los
que ambos tienen tinta sería igual al producto de sus fracciones individuales de
tinta. Comparemos ese producto con la frecuencia conjunta real tanto en los
suéteres de entrenamiento como en los 1000 suéteres muestreados.

<!--en:f62c59a8-->
Cada píxel tiene tinta en aproximadamente el 55 % de los suéteres. Bajo
independencia, ambos deberían tener tinta a la vez en un
$0.55\times0.55\approx30\%$ de ellos. En los datos reales, ambos tienen tinta en
el 54 % de los suéteres, casi tan a menudo como cada píxel por separado. El
dobladillo de un suéter llega a la fila 26 o se queda antes, por lo que estos
dos píxeles vecinos actúan casi como una sola característica registrada dos
veces. Las muestras del modelo, por construcción, coinciden con el producto.

<!--en:58e1c0c4-->
### Exactitud de prueba

<!--en:7f16ad43-->
Para clasificar el conjunto de prueba, usamos la forma afín de la
:eqref:`eq_mdl-naive_bayes_affine`. Calculamos los pesos $w_{iy}$ y los términos
constantes $b_y$ a partir de `P_xy` y `P_y`, puntuamos cada imagen de prueba
frente a las diez clases en una sola multiplicación de matrices y guardamos las
predicciones para el análisis siguiente. La regresión softmax alcanzó
aproximadamente un 83 % de exactitud con puntuaciones de esta misma forma;
¿cuánto perdemos al limitarnos a contar?

<!--en:e53b6e8d-->
Bayes ingenuo clasifica correctamente alrededor del 71 % de las imágenes de
prueba, muy por encima del nivel de referencia del 10 % correspondiente al azar.
Como el conteo no conlleva aleatoriedad, esta cifra es completamente
determinista de una ejecución a otra; en breve pondremos una barra de error a su
incertidumbre de muestreo.

<!--en:17c62bb0-->
La exactitud de entrenamiento es igual de informativa. En las 60 000 imágenes
usadas para ajustarlo, el modelo acierta el 72 % de las veces, solo un punto
porcentual más que en las imágenes de prueba no vistas. Un modelo que se hubiera
sobreajustado a su conjunto de entrenamiento mostraría una amplia brecha entre
ambas cifras; aquí apenas hay ninguna. Por tanto, los errores no se deben a la
falta de datos de entrenamiento. El modelo comete los mismos fallos en su propio
conjunto de entrenamiento que en imágenes nuevas porque sus supuestos son
demasiado restrictivos: en el lenguaje de la :numref:`sec_mdl-statistics`, el
error está dominado por el sesgo y no por la varianza. Reunir más imágenes
apenas cambiaría el resultado. Lo que necesitamos es un mejor conjunto de
parámetros, y la comparación con la regresión softmax que veremos a continuación
confirmará que existe un clasificador lineal mucho mejor dentro de la misma
familia de modelos.

<!--en:245ffa89-->
Estas puntuaciones logarítmicas también permiten comprobar qué habría ocurrido
si hubiéramos evaluado directamente el producto original de la
:eqref:`eq_mdl-naive_bayes`. Como cada puntuación es el logaritmo natural de un
numerador de Bayes, al dividir por $\log 10$ se obtiene su exponente en base 10.
Comparemos los numeradores con el menor número positivo de precisión simple y
con el menor número *normal* de precisión doble, por debajo del cual la
precisión doble empieza a perder exactitud.

<!--en:e62c2add-->
Los numeradores de Bayes abarcan aproximadamente desde $10^{-32}$ hasta
$10^{-1000}$, y la clase ganadora de una imagen típica se sitúa cerca de
$10^{-81}$. En el 96 % de las imágenes de prueba, incluso el mayor de los diez
numeradores cae por debajo del menor número positivo en punto flotante de
precisión simple, de modo que los productos directos en precisión simple verían
diez ceros y no podrían clasificarlas en absoluto. En precisión doble, el 44 %
de todos los numeradores caen por debajo del menor número normal en float64,
aunque casi todos pertenecen a clases perdedoras. El numerador mayor sigue
siendo representable en todas salvo tres imágenes de cada diez mil, así que el
producto directo en float64 iguala la exactitud en el espacio logarítmico con
una diferencia de a lo sumo una imagen de cada diez mil. Aun así, la precisión
doble resiste 784 píxeles solo con un margen modesto: con $10^{-81}$ como
puntuación ganadora típica, una entrada cuatro veces más larga también sufriría
subdesbordamiento en float64. Trabajar en el espacio logarítmico mantiene todas
las puntuaciones cómodamente dentro del intervalo ordinario de punto flotante.

<!--en:98467770-->
## Evaluación del clasificador

<!--en:38e2726e-->
Una exactitud global del 71 % plantea de inmediato tres preguntas. ¿Qué precisión tiene esa estimación? ¿Qué confusiones explican el 29 % restante? ¿Y podemos fiarnos de las probabilidades que informa el clasificador?

<!--en:205f914b-->
### Barras de error

<!--en:f2fc7cf4-->
La exactitud en prueba es un promedio sobre 10 000 imágenes de prueba aleatorias, de modo que otra muestra de prueba produciría una cifra ligeramente distinta. Cada imagen de prueba da un único resultado de Bernoulli: acierto o error. Es el mismo lanzamiento de moneda con el que comenzó el capítulo, repetido una vez por imagen de prueba, por lo que la exactitud observada $\hat p$ es la media muestral de $n$ lanzamientos y tiene un error estándar $\sqrt{\hat p(1-\hat p)/n}$ (:numref:`sec_mdl-statistics`). Para $\hat p=0.706$ y $n=10{,}000$,

<!--en:7824612d-->
lo que da un intervalo de confianza del 95 % que se extiende aproximadamente $0.9$ puntos porcentuales en cada dirección. El bootstrap (:numref:`sec_mdl-statistics`) ofrece una segunda comprobación sin fórmulas: remuestreamos las imágenes de prueba con reemplazo, recalculamos la exactitud en cada remuestra y tomamos el 95 % central de la distribución resultante.

<!--en:d0c9c079-->
El intervalo bootstrap va de aproximadamente 0.70 a 0.715, en consonancia con la semianchura binomial de $0.009$. Conviene, por tanto, informar la exactitud como $71\%\pm0.9$ puntos; los decimales de «70.59 %» son ruido de muestreo. Al comparar dos clasificadores sobre exactamente el mismo conjunto de prueba, sus errores están correlacionados, por lo que un análisis emparejado de las diferencias por imagen es mucho más preciso que comparar dos intervalos de confianza por separado (ejercicio :exref:`ex_mdl-naive-bayes-paired-comparison`).

<!--en:1bf52104-->
### Confusiones y pesos

<!--en:b93f8ffb-->
La exactitud global indica con qué frecuencia se equivoca el clasificador; la matriz de confusión de la :numref:`sec_classification` muestra *cómo* se equivoca. Según la convención de la :numref:`sec_softmax_scratch`, las filas corresponden a las clases predichas y las columnas a las clases verdaderas, de modo que cada columna rastrea dónde terminan las 1000 imágenes de prueba de una prenda determinada.

<!--en:92025f49-->
Una tabla de recuentos de $10\times10$ resulta mucho más fácil de leer si extraemos los errores más frecuentes. A continuación imprimimos los seis elementos fuera de la diagonal más grandes, expresados de la clase verdadera a la predicha, junto con la exactitud individual de cada clase (su elemento diagonal dividido por la suma de su columna).

<!--en:dc9bf60b-->
Los errores están muy concentrados. Los abrigos se clasifican erróneamente como suéteres 372 veces y los suéteres como abrigos 242 veces; las camisas se confunden con suéteres, abrigos y camisetas más de 200 veces cada una; y las sandalias se confunden con zapatillas deportivas 232 veces. Los pantalones (91 %) y las zapatillas deportivas (89 %) resultan fáciles, mientras que los abrigos (48 %) y las camisas (17 %) son mucho más difíciles. Se trata exactamente de los mismos dos grupos de confusión que dieron problemas a la regresión softmax en la :numref:`sec_softmax_scratch` (las cuatro prendas de la parte superior del cuerpo y los tres tipos de calzado), pero al modelo por recuento le va mucho peor con las prendas superiores: la regresión softmax reconocía las camisas entre el 40 % y el 60 % de las veces, mientras que Bayes ingenuo apenas acierta una de cada seis.

<!--en:1c9cad54-->
¿Es el 71 % el techo de cualquier clasificador lineal sobre píxeles binarios? La regresión softmax define hiperplanos de exactamente la misma forma, pero elige sus pesos minimizando la entropía cruzada de $p(y\mid\mathbf x)$. Entrenemos una regresión softmax sobre esos mismos píxeles binarios mediante descenso de gradiente estocástico con minilotes, de modo que solo cambie el procedimiento de ajuste. La actualización aprovecha el resultado de la :numref:`sec_softmax` según el cual el gradiente de la entropía cruzada respecto a los logits es el vector de probabilidades predichas menos la etiqueta one-hot.

<!--en:e36a88c8-->
La regresión softmax alcanza alrededor de un 83 % de exactitud, doce puntos porcentuales por encima de Bayes ingenuo, y reduce aproximadamente a la mitad los errores entre suéteres y abrigos. La familia de modelos lineales no es, pues, el cuello de botella; la brecha proviene por completo de cómo el recuento fija los pesos. Al examinar la calibración a continuación precisaremos por qué el recuento distorsiona esos pesos.

<!--en:3165f0cf-->
Antes, observar directamente los pesos de Bayes ingenuo muestra en qué características se apoya el clasificador para separar dos clases. La diferencia de puntuaciones entre suéter y abrigo es una función afín con vector de pesos $\mathbf w_{\text{pullover}}-\mathbf w_{\text{coat}}$: cada vez que el píxel $i$ tiene tinta en lugar de estar en blanco, desplaza la puntuación hacia suéter en el elemento $i$ de este vector. Representemos este vector diferencia como una imagen de $28\times28$, con el rojo a favor de suéter y el azul a favor de abrigo, e imprimamos su elemento de mayor magnitud junto con los recuentos subyacentes.

<!--en:5adc5400-->
Los píxeles rojos recorren ambos costados de la imagen y las filas superiores, donde los suéteres tienen tinta con más frecuencia que los abrigos. Los píxeles azules llenan el torso con pesos cercanos a $-1$, aunque sería un error interpretar esos píxeles azules como un indicio fuerte de abrigo cuando tienen tinta. Recordemos que cada peso mide la puntuación de un píxel con tinta *en relación* con uno en blanco. Un píxel del torso tiene tinta en cerca del 99 % de los suéteres y en más del 99.5 % de los abrigos, de modo que verlo con tinta apenas altera la balanza (unos $-0.01$ nats). El peso de $-1$ es en realidad lo que el modelo suma a favor de suéter en la rara ocasión en que un píxel del torso queda en blanco. En la práctica, la decisión se toma en los costados. Mientras tanto, el peso individual más grande, de unos 3 nats, aparece en una esquina con tinta en aproximadamente veinte suéteres y cero abrigos, por lo que su magnitud depende sobre todo del pseudorrecuento de Laplace y no de datos abundantes.

<!--en:df319108-->
Antes de seguir criticando el ajuste generativo, observemos una ventaja real que tiene sobre un modelo discriminativo. Si en el momento de la prueba faltan algunos píxeles, por ejemplo ocultos tras una oclusión, Bayes ingenuo omite sus factores en el producto. Bajo el modelo generativo esto es matemáticamente exacto, porque marginalizar $p(x_i\mid y)$ sobre ambos valores de un $x_i$ no observado suma $1$. La regresión softmax carece de una regla de marginalización equivalente y debe imputar valores para los píxeles faltantes (ejercicio :exref:`ex_mdl-naive-bayes-missing-pixels`).

<!--en:0f5e0631-->
### Calibración

<!--en:30c7f4fc-->
Las puntuaciones de clase hacen más que ordenar las diez clases. Al exponenciarlas se recuperan los numeradores de Bayes, y al normalizarlas se recupera el denominador $p(\mathbf x)$ que descartamos antes, de modo que las probabilidades a posteriori del modelo son la función softmax de sus puntuaciones:

<!--en:0f451339-->
Cada predicción viene acompañada, por tanto, de una confianza declarada: la mayor de esas probabilidades a posteriori. Como en la :numref:`sec_classification`, un clasificador está *calibrado* cuando sus confianzas declaradas coinciden con las frecuencias empíricas: entre todas las predicciones hechas con confianza $c$, una fracción $c$ debería ser realmente correcta. Para evaluar la calibración, agrupamos las imágenes de prueba en intervalos de confianza predicha y comparamos la confianza media declarada con la exactitud real en cada intervalo.

<!--en:e374e2c6-->
El *error de calibración esperado* (en inglés, expected calibration error, ECE) condensa esta tabla en un solo número: el promedio ponderado de la brecha entre la confianza declarada y la exactitud alcanzada en cada intervalo, ponderado por la fracción de imágenes de prueba en ese intervalo. A continuación calculamos la función softmax en su forma numéricamente estable restando primero la puntuación más alta (:numref:`subsec_mdl-stable-softmax`), e imprimimos también la brecha mediana entre la primera y la segunda puntuación de clase más altas.

<!--en:30976603-->
El resultado llama la atención: en promedio, el modelo declara un 99 % de confianza cuando solo acierta el 71 % de sus predicciones. Aproximadamente el 92 % de todas las imágenes de prueba cae en el intervalo superior, donde el modelo declara certeza hasta la tercera cifra decimal pero solo acierta alrededor del 73 % de las veces. En los tres intervalos inferiores, declara entre un 73 % y un 99.6 % de confianza mientras alcanza apenas entre un 35 % y un 42 % de exactitud. Como todos los intervalos presentan exceso de confianza, el error de calibración esperado coincide con la diferencia entre la confianza media y la exactitud, alrededor de 0.29, frente a menos de 0.03 para la regresión softmax en la :numref:`sec_classification`. La ordenación de las confianzas aún contiene señal útil, ya que la exactitud crece de un intervalo a otro, pero las probabilidades declaradas no se pueden tomar al pie de la letra.

<!--en:ce03c085-->
El culpable es el mismo fenómeno que vimos en el dobladillo del suéter: los píxeles correlacionados se cuentan como pruebas independientes. La versión más simple de este fallo es una sola característica duplicada varias veces, y la aritmética ocupa tres líneas. Consideremos dos clases con probabilidades a priori $\pi_0$ y $\pi_1$, y una característica $x$ con razón de verosimilitudes $r(x)=p(x\mid y=1)/p(x\mid y=0)$. Supongamos que el conjunto de datos contiene $k$ copias idénticas de $x$. Como las $k$ copias coinciden siempre, no aportan más información que una sola copia, por lo que el verdadero logaritmo del cociente de probabilidades a posteriori es $\log(\pi_1/\pi_0)+\log r(x)$. Sin embargo, Bayes ingenuo trata las copias como condicionalmente independientes, multiplica $k$ factores idénticos $p(x\mid y)$ y devuelve

<!--en:0b78aafa-->
La información duplicada multiplica por $k$ el logaritmo del cociente de probabilidades. Cuando las probabilidades a priori son iguales, multiplicar el logaritmo del cociente de probabilidades por una constante positiva nunca cambia su signo, así que Bayes ingenuo predice exactamente la misma clase para cualquier $k$, pero declara un cociente de probabilidades a posteriori de $\bar r^k$ donde corresponde $\bar r$, con $\bar r=\max(r,1/r)$. Este es el segundo resultado de esta sección que conviene recordar: la ordenación sobrevive, mientras que la confianza se desploma.

<!--en:31f35936-->
Un ejemplo numérico hace palpable esta inflación. Tomemos un indicio que acierta el 80 % de las veces, con $p(x=1\mid y=1)=0.8$ y $p(x=1\mid y=0)=0.2$, de modo que $r=4$ cuando el indicio está activo. Una sola copia da la confianza correcta de $0.80$. Almacenar dos, tres, cuatro y cinco copias empuja la confianza declarada por Bayes ingenuo a $0.94$, $0.985$, $0.996$ y $0.999$, aunque sus predicciones sigan acertando solo el 80 % de las veces. Duplicar la palabra «free» en nuestro filtro de spam de dos palabras produce el mismo efecto: el cociente de probabilidades del primer mensaje salta de $9$ a $\frac23\cdot4.5^2\cdot3=40.5$, lo que eleva la probabilidad declarada de spam a $0.976$.

<!--en:2a135536-->
Conviene no exagerar hasta qué punto queda a salvo la ordenación: el argumento anterior depende de que las probabilidades a priori sean iguales, y esa salvedad importa. Con un cociente de probabilidades a priori $\pi_1/\pi_0=1/5$ y $r=4$, una sola copia da un cociente a posteriori de $4/5$ y predice correctamente la clase $0$; dos copias dan $16/5$ e invierten la predicción hacia la clase $1$. La evidencia repetida puede imponerse a una probabilidad a priori que una sola observación no debería revertir. La ordenación solo permanece intacta cuando la evidencia ya coincide con la probabilidad a priori o cuando una sola copia basta para superarla.

<!--en:efcbca16-->
En Fashion-MNIST, los 784 píxeles no son copias literales unos de otros, pero amplios parches de ellos están estrechamente correlacionados. Los dos píxeles del dobladillo se comportaron casi como una misma característica contada dos veces, y decenas de esas regiones correlacionadas se acumulan hasta crear una brecha mediana de unos 60 nats entre la primera y la segunda puntuación de clase más altas. Como $e^{-60}\approx10^{-26}$, la función softmax convierte una brecha de 60 nats en una confianza declarada de $1.000$. El hecho de que Bayes ingenuo siga ordenando las clases de forma útil pese a un exceso de confianza extremo es una propiedad clásica del modelo :cite:`Domingos.Pazzani.1997`. Aun así, la ordenación no sale del todo indemne: los parches correlacionados varían de tamaño, por lo que una región amplia de píxeles redundantes puede imponerse fácilmente a una región menor que aporta información independiente. Este desequilibrio ofrece una explicación plausible de los doce puntos porcentuales perdidos frente a la regresión softmax, que puede reducir el peso de los píxeles que solo repiten a sus vecinos, aunque nuestro experimento por sí solo no aísla ese mecanismo.

<!--en:50b9c716-->
El exceso de confianza tiene una corrección a posteriori notablemente sencilla, que aquí solo nombramos. El escalado por temperatura (en inglés, temperature scaling; :numref:`sec_classification`) divide todas las puntuaciones de clase por un único escalar $T$ ajustado sobre datos de validación reservados, sin alterar en absoluto la ordenación de las clases; para $k$ copias idénticas y probabilidades a priori iguales, fijar $T=k$ recupera la distribución a posteriori exacta. El ejercicio :exref:`ex_mdl-naive-bayes-temperature-scaling` ajusta $T$ para nuestro modelo por recuento. El exceso de confianza tampoco es exclusivo de Bayes ingenuo: las redes neuronales profundas pueden padecer el mismo sesgo, aunque por lo general en menor grado y según su arquitectura y su receta de entrenamiento :cite:`Guo.Pleiss.Sun.Weinberger.2017`, de modo que comprobar la fiabilidad es una buena práctica para cualquier clasificador cuyas probabilidades vayan a guiar decisiones.

<!--en:9d34a5aa-->
Queda abierta una pregunta natural. Con 6000 imágenes por clase, el ajuste discriminativo ganó con holgura. Con muy pocos ejemplos de entrenamiento, sin embargo, el orden suele invertirse: :citet:`Ng.Jordan.2002` demostraron que los parámetros de Bayes ingenuo convergen tras un número de ejemplos logarítmico en la dimensión $d$, mientras que la regresión logística puede requerir un número lineal en $d$. El ejercicio :exref:`ex_mdl-naive-bayes-generative-vs-discriminative` explora este cruce en suéteres y abrigos.

<!--en:30ac03ff-->
## Resumen

<!--en:3dcb4f74-->
El teorema de Bayes convierte un modelo generativo de cómo cada clase produce
sus entradas en un clasificador, pero estimar una tabla sin restricciones de
$p(\mathbf x\mid y)$ sobre $10^{236}$ imágenes binarias es imposible. Suponer
independencia condicional entre las características dada la clase reduce el
modelo a una única frecuencia por clase y característica, suavizada con un
pseudorrecuento de Laplace, de modo que el entrenamiento se reduce a contar.
Como el logaritmo del numerador de Bayes ingenuo es afín en las
características binarias, Bayes ingenuo de Bernoulli es un clasificador lineal
perteneciente exactamente a la misma familia de modelos que la regresión
softmax.

<!--en:697b29bb-->
En Fashion-MNIST, este clasificador por recuento alcanza aproximadamente
$71\%\pm0.9$ puntos porcentuales, doce puntos por debajo de la regresión
softmax ajustada directamente sobre los mismos píxeles binarios. Informa una
confianza media del 99 %, porque trata los píxeles correlacionados como
evidencia independiente y la evidencia duplicada multiplica el logaritmo del
cociente de probabilidades. Ese exceso extremo de confianza muestra por qué
conviene comprobar la calibración siempre que las probabilidades de un
clasificador se utilicen en la práctica.

<!--en:2294243a-->
## Ejercicios

<!--en:7da238f9-->
1. **XOR y el supuesto ingenuo.** Los cuatro puntos $(0,0)$, $(0,1)$,
   $(1,0)$ y $(1,1)$ llevan las etiquetas $y=x_1\oplus x_2$, es decir, $0$,
   $1$, $1$ y $0$. Cada punto aparece una vez en el conjunto de entrenamiento.
    1. Calcule las estimaciones de máxima verosimilitud de $p(y)$ y de
       $\theta_{iy}=p(x_i=1\mid y)$, así como las puntuaciones de clase de los
       cuatro puntos. ¿Qué predicciones produce la regla de Bayes ingenuo de
       la :eqref:`eq_mdl-naive_bayes`?
    1. Demuestre que ninguna elección de los parámetros de Bayes ingenuo de
       Bernoulli clasifica correctamente los cuatro puntos, usando la forma
       afín de las puntuaciones dada en la :eqref:`eq_mdl-naive_bayes_affine`.
       ¿Por qué no sirven los parámetros degenerados $\theta_{iy}\in\{0,1\}$?
       (Cada clase debe asignar probabilidad positiva a sus dos puntos).
    1. Reemplace los dos factores $p(x_1\mid y)\,p(x_2\mid y)$ por una tabla
       conjunta $p(x_1,x_2\mid y)$. En el lenguaje de las redes bayesianas
       :cite:`Koller.Friedman.2009`, esto añade la arista entre $x_1$ y $x_2$
       que muestra el panel derecho de la :numref:`fig_mdl-naive-independence`.
       Estime este modelo a partir de los cuatro puntos y demuestre que los
       clasifica correctamente. ¿Por qué su puntuación de clase deja de ser
       afín en $\mathbf x$?
    1. Dentro de una misma clase, sean $x_1$ y $x_2$ bits equiprobables
       independientes y sea $x_3=x_1\oplus x_2$. Demuestre que todo par de las
       tres características es independiente. Compare la probabilidad de cada
       uno de los ocho patrones con el producto de las tres marginales. ¿Por
       qué comprobar todas las correlaciones por pares dentro de una clase no
       basta para confirmar el supuesto de la :eqref:`eq_mdl-naive_assumption`?
   :exlabel:`ex_mdl-naive-bayes-xor`

<!--en:e80a7c37-->
1. **Bayes ingenuo como regresión logística.** Considere dos clases
   $y\in\{0,1\}$ con la probabilidad a priori $\pi_1=p(y=1)$ y los parámetros
   de Bernoulli $\theta_{iy}=p(x_i=1\mid y)$.
    1. Demuestre que la distribución a posteriori de Bayes ingenuo es
       $p(y=1\mid\mathbf x)=\operatorname{sigmoid}(\mathbf w^\top\mathbf x+b)$
       con $\operatorname{sigmoid}(z)=1/(1+e^{-z})$ y
       $w_i=\log\frac{\theta_{i1}(1-\theta_{i0})}{\theta_{i0}(1-\theta_{i1})}$.
       Exprese $b$ en función de los $\theta_{iy}$ y de $\pi_1$. ¿Qué signo
       tiene $w_i$ para un píxel que aparece con tinta con más frecuencia en la
       clase $1$ que en la clase $0$?
    1. Demuestre que, recíprocamente, todo par $(\mathbf w,b)$ proviene de
       alguna elección de $\theta_{iy}\in(0,1)$ y $\pi_1\in(0,1)$. Por tanto,
       Bayes ingenuo y la regresión logística definen el mismo conjunto de
       distribuciones a posteriori y difieren solo en cómo lo ajustan.
    1. Suponga que las dos clases del conjunto de entrenamiento son
       linealmente separables. ¿Cómo cambia la verosimilitud condicional de la
       regresión logística cuando un par separador $(\mathbf w,b)$ se
       multiplica por un factor $t\to\infty$? ¿Qué implica esto para el
       estimador de máxima verosimilitud de $(\mathbf w,b)$? ¿Qué par
       $(\mathbf w,b)$ devuelve Bayes ingenuo con suavizado de Laplace sobre
       los mismos datos?
   :exlabel:`ex_mdl-naive-bayes-discussion-after-eqref-eq`

<!--en:3f340057-->
1. **Distribuciones condicionales por clase gaussianas.** Una única
   característica sigue $x\mid y=0\sim\mathcal N(0,1)$ y
   $x\mid y=1\sim\mathcal N(0,4)$, y ambas clases tienen probabilidad a priori
   $1/2$.
    1. Halle el conjunto de valores de $x$ que el clasificador de Bayes asigna
       a la clase $1$. ¿Por qué ningún umbral sobre $x$ puede producir este
       conjunto? ¿Qué característica transformada convierte la frontera en un
       umbral?
    1. En $d$ dimensiones, Bayes ingenuo gaussiano con varianzas específicas de
       cada clase tiene la puntuación de clase
       $$\log p(y)-\sum_{i=1}^d\left[\frac{(x_i-\mu_{iy})^2}{2\sigma_{iy}^2}+\frac12\log\left(2\pi\sigma_{iy}^2\right)\right].$$
       Demuestre que la frontera entre dos clases es una superficie cuadrática
       sin términos cruzados $x_ix_j$.
    1. Dos clases en dos dimensiones tienen probabilidades a priori iguales y
       las distribuciones condicionales por clase
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$ y
       $\mathcal N(\mathbf 0,\boldsymbol\Sigma_-)$ con
       $\boldsymbol\Sigma_\pm=\left(\begin{smallmatrix}1&\pm\rho\\\pm\rho&1\end{smallmatrix}\right)$
       para algún $0<\rho<1$. Demuestre que la diferencia entre las dos
       puntuaciones de clase es $2\rho x_1x_2/(1-\rho^2)$, de modo que el
       clasificador de Bayes asigna la clase $+$ exactamente cuando
       $x_1x_2>0$, y que cada puntuación individual también depende de
       $x_1^2+x_2^2$. Ambas clases tienen las mismas marginales, por lo que
       Bayes ingenuo gaussiano no supera el azar ni siquiera con datos
       ilimitados. Bajo $\mathcal N(\mathbf 0,\boldsymbol\Sigma_+)$,
       $P(x_1x_2>0)=\frac12+\frac1\pi\arcsin\rho$ (fórmula de Sheppard). Halle
       el error de Bayes en función de $\rho$ y evalúelo para $\rho=0.1$ y
       $\rho=0.9$.
   :exlabel:`ex_mdl-naive-bayes-gaussian-boundaries`

<!--en:ae5df3bc-->
1. **Dos modelos de sucesos para texto.** Un vocabulario $V$ consta de cuatro
   palabras: *gol*, *partido*, *voto* y *encuesta*. El conjunto de
   entrenamiento contiene tres documentos de deportes («gol gol partido»,
   «gol partido partido» y «partido voto») y tres documentos de política
   («voto encuesta encuesta», «voto voto partido» y «encuesta voto»). El modelo
   multinomial trata un documento como una secuencia de realizaciones
   aleatorias independientes de palabras extraídas de una distribución
   específica de la clase sobre $V$. El modelo de Bernoulli registra, para cada
   palabra de $V$, únicamente si aparece o no en el documento.
    1. Estime ambos modelos con suavizado de Laplace. Para el modelo
       multinomial, sume $1$ al recuento de cada palabra en una clase y $|V|$
       al recuento total de la clase. Para el modelo de Bernoulli, estime la
       probabilidad de que aparezca una palabra mediante $(n_{iy}+1)/(n_y+2)$,
       donde $n_{iy}$ es el número de documentos de la clase $y$ que contienen
       la palabra $i$.
    1. Clasifique el documento «gol partido encuesta encuesta» con ambos
       modelos. ¿Qué palabras determinan cada decisión?
    1. Concatene un documento consigo mismo $k$ veces. ¿Cómo cambia el
       logaritmo del cociente de probabilidades a posteriori en cada modelo? En
       textos reales, una palabra que aparece una vez en un documento tiende a
       repetirse :cite:`Church.Gale.1995`, un resultado que reproduce el
       ejercicio :exref:`ex_mdl-distributions-word-burstiness` de la
       :numref:`sec_mdl-distributions`. ¿Qué supuesto del modelo multinomial
       infringe este fenómeno?
   :exlabel:`ex_mdl-naive-bayes-two-event-models`

<!--en:9dfa4f0e-->
1. [code] **Comparación pareada.** En el texto comparamos Bayes ingenuo con la
   regresión softmax según sus exactitudes, `pred` frente a `pred_sr`.
    1. Aplique bootstrap a la diferencia de acierto por imagen, utilizando los
       mismos índices remuestreados para ambos modelos, e indique un intervalo
       del 95 % para la diferencia de exactitudes.
    1. Compare la anchura de este intervalo con la de los dos intervalos
       marginales y con el error estándar no pareado
       $\sqrt{p_1(1-p_1)/n+p_2(1-p_2)/n}$. Calcule la correlación entre los dos
       vectores de aciertos y úsela para explicar por qué ayuda emparejar las
       muestras.
    1. Cuente las imágenes de prueba en las que fallan ambos modelos, las que
       solo acierta Bayes ingenuo y las que solo acierta la regresión softmax.
       ¿Cuáles de estos recuentos determinan la diferencia de exactitudes?
       ¿Qué aspecto tendría la tabla para un modelo que solo difiriera de Bayes
       ingenuo en que corrige algunos de sus errores?
   :exlabel:`ex_mdl-naive-bayes-paired-comparison`

<!--en:a0d57b26-->
1. **Evidencia duplicada y correlacionada.** Dos clases tienen probabilidades
   a priori iguales y una característica binaria cumple
   $p(x=1\mid y=1)=0.8$ y $p(x=1\mid y=0)=0.2$.
    1. Un pipeline almacena la característica $k$ veces. Halle el menor valor
       de $k$ para el cual Bayes ingenuo declara al menos un 99.9 % de
       confianza en predicciones que aciertan el 80 % de las veces.
    1. Almacene ahora dos copias que coinciden solo parcialmente: dado $y$, la
       segunda copia coincide con la primera con probabilidad $q$ y, en caso
       contrario, es una nueva realización aleatoria de la misma distribución
       condicional por clase. Demuestre que ambas copias tienen la misma
       marginal que $x$, de modo que Bayes ingenuo sigue declarando
       $16/17\approx0.94$ cuando ambas copias valen $1$. Demuestre que la
       probabilidad a posteriori correcta es $r/(1+r)$ con
       $r=4(0.8+0.2q)/(0.2+0.8q)$ y evalúela para
       $q\in\{1,0.75,0.5,0.25,0\}$. ¿Cómo depende el recuento excesivo de la
       correlación entre las copias?
    1. Demuestre que dividir cada puntuación de clase por $T=k$ antes de
       aplicar la función softmax recupera la distribución a posteriori
       correcta en (a). ¿Por qué se necesitan probabilidades a priori iguales
       para ello? (El término de la distribución a priori también se divide por
       $k$).
   :exlabel:`ex_mdl-naive-bayes-duplicated-features`

<!--en:40c7328a-->
1. [code] **Cambio de etiquetas.** Bajo cambio de etiquetas
   (:numref:`sec_environment-and-distribution-shift`), la distribución a priori
   de destino $p_T(y)$ difiere de la distribución a priori de origen $p_S(y)$,
   mientras que $p(\mathbf x\mid y)$ permanece igual.
    1. Demuestre que la distribución a posteriori bajo la distribución a priori
       de destino es
       $p_T(y\mid\mathbf x)\propto p_S(y\mid\mathbf x)\,p_T(y)/p_S(y)$. ¿Por
       qué Bayes ingenuo no necesita reentrenarse para aplicarla?
    1. Construya un conjunto de prueba en el que los suéteres representen el
       90 % de las imágenes: los 1000 suéteres de prueba y 111 imágenes
       elegidas al azar de las demás clases. Compare la exactitud de `pred` en
       ese conjunto con la de la regla corregida de (a), con
       $p_T(\text{pullover})=0.9$ y $p_T(y)=1/90$ para cada una de las otras
       clases.
    1. La corrección suma $\log 9\approx2.2$ nats a la puntuación de los
       suéteres y resta $2.2$ a las demás. Compare esta magnitud con las
       diferencias entre puntuaciones de la celda
       `#mdl-naive-bayes-calibration-3` y explique el tamaño del cambio que
       midió en (b).
   :exlabel:`ex_mdl-naive-bayes-label-shift`

<!--en:7b102511-->
1. [code] **Escalado por temperatura.** ● El ejercicio
   :exref:`ex_mdl-naive-bayes-duplicated-features` muestra que dividir las
   puntuaciones de clase por $T=k$ deshace una duplicación de factor $k$ de las
   características. En Fashion-MNIST se desconoce la duplicación efectiva, de
   modo que el escalado por temperatura :cite:`Guo.Pleiss.Sun.Weinberger.2017`
   ajusta $T$ en datos reservados: la distribución a posteriori pasa a ser la
   función softmax aplicada a $s_y(\mathbf x)/T$.
    1. Vuelva a ajustar el modelo con las primeras $50{,}000$ imágenes de
       entrenamiento y elija $T$ minimizando la log-verosimilitud negativa
       media de la distribución a posteriori en las $10{,}000$ restantes. ¿Por
       qué $T$ no modifica la exactitud en prueba?
    1. Aplique la $T$ ajustada a las puntuaciones de ese mismo modelo entrenado
       con $50{,}000$ imágenes sobre el conjunto de prueba y repita la tabla de
       fiabilidad de la celda `#mdl-naive-bayes-calibration-3` con los extremos
       de los intervalos $0$, $0.5$, $0.7$, $0.9$, $0.99$ y $1$. Compare la
       confianza media declarada con la exactitud.
    1. En el planteamiento del ejercicio
       :exref:`ex_mdl-naive-bayes-duplicated-features`, demuestre que la
       desviación estándar de la diferencia de puntuaciones en datos reales es
       $\sqrt k$ veces la desviación estándar que predice el modelo. Calcule el
       cuadrado de este cociente para los pares suéter/abrigo, camiseta/camisa
       y suéter/camisa, y compárelo con la $T$ ajustada.
    1. Aplique la corrección de la distribución a priori del ejercicio
       :exref:`ex_mdl-naive-bayes-label-shift` a la distribución a posteriori
       escalada por temperatura, sobre el conjunto de prueba construido allí.
       ¿Por qué la distribución a priori corregida modifica muchas más
       predicciones tras el escalado por temperatura?
   :exlabel:`ex_mdl-naive-bayes-temperature-scaling`

<!--en:4cb400c9-->
1. [code] **Píxeles faltantes.** Oculte al azar la mitad de los píxeles de cada
   imagen de prueba mediante una máscara booleana `M` con la forma de `X_test`
   que valga `True` en los píxeles visibles.
    1. Demuestre que, bajo el modelo, marginalizar un píxel oculto en
       $p(\mathbf x\mid y)$ elimina su factor, de modo que la puntuación de los
       píxeles visibles es
       $\log p(y)+\sum_{i\text{ visible}}\log p(x_i\mid y)$. Impleméntelo con
       dos productos matriciales,
       `(X_test * M) @ np.log(P_xy).T + ((1 - X_test) * M) @ np.log(1 - P_xy).T`
       más el logaritmo de la probabilidad a priori, y compare la exactitud con
       el 71 % de las imágenes completas.
    1. En su lugar, rellene los píxeles ocultos con $0$, con $1$ o con la media
       de las imágenes de entrenamiento, y calcule las puntuaciones con la
       forma afín. Explique cada exactitud a partir de la
       :eqref:`eq_mdl-naive_bayes_affine`; ¿qué añade rellenar con $0$ a la
       puntuación de cada clase?
    1. Evalúe la regresión softmax del texto sobre las imágenes con los píxeles
       ocultos fijados en $0$. ¿De qué operación carece un modelo
       discriminativo frente a la que empleó el modelo generativo en (a)?
   :exlabel:`ex_mdl-naive-bayes-missing-pixels`

<!--en:905d616c-->
1. [extended] **Aprendizaje generativo frente a discriminativo.** ●●
   :citet:`Ng.Jordan.2002` comparan Bayes ingenuo con la regresión logística,
   que según el ejercicio :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`
   ajusta la misma familia de distribuciones a posteriori maximizando la
   verosimilitud condicional. Demuestran que los parámetros de Bayes ingenuo se
   aproximan a sus valores poblacionales tras un número de ejemplos logarítmico
   en $d$. En la regresión logística, el número de ejemplos necesario para
   aproximarse a su error asintótico es como máximo lineal en $d$, y en el peor
   caso también es al menos lineal en $d$. En muchos de sus $15$ conjuntos de
   datos, Bayes ingenuo logra el menor error de prueba en conjuntos de
   entrenamiento pequeños, y la regresión logística en conjuntos grandes.
    1. Suponga que cada clase tiene al menos $m$ ejemplos de entrenamiento. Use
       la desigualdad de Hoeffding
       (:numref:`sec_mdl-concentration-generalization`) y la cota de la unión
       para demostrar que las $2d$ estimaciones sin suavizar $\hat\theta_{iy}$
       de un modelo de dos clases se encuentran a una distancia máxima de
       $\varepsilon$ de sus valores poblacionales con probabilidad al menos
       $1-\delta$ cuando
       $$m\ge\frac{\log(4d/\delta)}{2\varepsilon^2}.$$
       Evalúe la cota para $d=784$, $\varepsilon=0.05$ y $\delta=0.05$.
    1. Una cota uniforme sobre $|\hat\theta_{iy}-\theta_{iy}|$ no acota por sí
       sola el cambio de las puntuaciones de clase. ¿Por qué no, en el caso de
       los píxeles con $\theta_{iy}$ próximo a $0$ o a $1$, como el píxel de la
       esquina que lleva el mayor peso entre suéter y abrigo en el texto? ¿Qué
       debe suponerse sobre los $\theta_{iy}$ para que las puntuaciones
       converjan a la misma velocidad que los parámetros?
    1. Restrinja los datos a suéteres y abrigos. Para los tamaños totales del
       conjunto de entrenamiento
       $n\in\{10,20,50,100,200,500,1000,2000,5000\}$ y para las $12{,}000$
       imágenes completas, extraiga subconjuntos de entrenamiento aleatorios
       que contengan ambas clases: $20$ para cada tamaño hasta $n=200$ y $5$
       para cada tamaño mayor. Ajuste Bayes ingenuo con suavizado de Laplace y
       la regresión logística sin decaimiento de pesos. Para $n$ pequeño, los
       datos de entrenamiento son linealmente separables y, según el ejercicio
       :exref:`ex_mdl-naive-bayes-discussion-after-eqref-eq`c, la pérdida
       logística no tiene minimizador, así que ejecute un número fijo de pasos
       de gradiente por lote completo desde una inicialización en cero.
       Represente los errores de prueba medios de ambos clasificadores frente a
       $n$ en un eje logarítmico con `d2l.plot`. ¿En qué intervalo de $n$, si
       existe alguno, tiene Bayes ingenuo el menor error?
    1. Repita (c) con datos sintéticos en los que se cumple el supuesto
       ingenuo: extraiga etiquetas equilibradas y muestree cada píxel de forma
       independiente de $\mathrm{Bernoulli}(\theta_{iy})$, con los
       $\theta_{iy}$ estimados a partir de todas las imágenes de entrenamiento
       de las dos clases. ¿Cómo cambian las dos curvas de aprendizaje y sus
       errores asintóticos?
    1. El teorema 4 de :citet:`Ng.Jordan.2002` acota el exceso de error de
       Bayes ingenuo mediante la probabilidad de que la diferencia de
       puntuaciones del modelo poblacional caiga cerca de cero. Compare esta
       probabilidad para los píxeles reales y para los datos sintéticos de (d),
       y explique cómo esta comparación, junto con los errores asintóticos de
       (c) y (d), da cuenta de los dos pares de curvas de aprendizaje.
   :exlabel:`ex_mdl-naive-bayes-generative-vs-discriminative`

<!--en:2fcf4a1f-->
[Discusiones](https://d2l.discourse.group/t/418)

<!--en:f8d644e1-->
[Discusiones](https://d2l.discourse.group/t/1100)

<!--en:847c7565-->
[Discusiones](https://d2l.discourse.group/t/1101)

<!--en:847c7565-2-->
[Discusiones](https://d2l.discourse.group/t/1101)

<!--en:ad1a4b34-->
Bayes ingenuo y clasificadores generativos frente a discriminativos<br>**generativo frente a discriminativo · independencia condicional · suavizado de Laplace · linealidad del logaritmo del cociente de probabilidades · calibración y exceso de confianza**

<!--en:cdbb7a1f-->
::: {.slide title="10^236 imágenes binarias, solo 60 000 ejemplos de entrenamiento"}

<!--en:ccb1ec6c-->
[Motivación y explosión combinatoria]{.kicker}

<!--en:06bfbcc7-->
En capítulos anteriores se entrenó la regresión softmax en Fashion-MNIST aplicando descenso de gradiente directamente sobre la probabilidad condicional de la etiqueta $p(y \mid \mathbf{x})$ ($7{,}850$ parámetros, $\approx 83\%$ de exactitud). ¿Y si en su lugar se modela cómo genera cada clase de prenda sus imágenes $p(\mathbf{x} \mid y)$ y se invierte mediante el teorema de Bayes?

<!--en:8bcfc1e2-->
- **El muro combinatorio:** Aunque cada uno de los $d = 28 \times 28 = 784$ píxeles se simplifique a un solo bit binario $x_i \in \{0, 1\}$ (con tinta o en blanco), existen $2^{784} \approx 10^{236}$ imágenes binarias distintas.

<!--en:a36d653c-->
- **Imposibilidad de tablas de consulta sin restricciones:** Especificar una distribución arbitraria $p(\mathbf{x} \mid y)$ requiere $2^{784} - 1$ probabilidades libres por clase, mientras que el conjunto de entrenamiento completo solo tiene $60{,}000$ imágenes ($6{,}000$ por clase).

<!--en:a80fe847-->
- **El atajo de Bayes ingenuo:** Suponer que, una vez conocida la clase $y$, las $d$ características son condicionalmente independientes, lo que reduce el entrenamiento a contar frecuencias de cada píxel y la predicción a sumar logaritmos del cociente de probabilidades.

<!--en:c2e62719-->
::: {.slide title="Teorema de Bayes: vía generativa frente a vía discriminativa"}

<!--en:140639c5-->
[Dos familias de clasificadores]{.kicker}

<!--en:3c842c97-->
- **Vía generativa (Bayes ingenuo):** Ajustar $p(\mathbf{x} \mid y)$ y $p(y)$ por separado para cada clase y luego invertir mediante el numerador de Bayes $p(y)\prod_i p(x_i \mid y)$.

<!--en:1e793eea-->
- **Vía discriminativa (regresión softmax):** Omitir el modelado de $p(\mathbf{x} \mid y)$ y optimizar directamente la frontera de decisión $p(y \mid \mathbf{x})$ mediante la log-verosimilitud negativa condicional.

<!--en:28e6bee8-->
::: {.slide title="El supuesto ingenuo de independencia condicional"}

<!--en:d1d2a0bb-->
[Factorización de la densidad condicional de la clase]{.kicker}

<!--en:fe882cdf-->
- **Olvido del historial de características:** Bayes ingenuo supone que, dada la clase $y$, conocer una característica $x_i$ no aporta información adicional sobre ninguna otra característica $x_j$:
  $$p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$$

<!--en:313fa164-->
- **Reducción exponencial de parámetros:** Para $d = 784$ características binarias y $K = 10$ clases, los $2^{784} - 1$ parámetros por clase se reducen a $784$ frecuencias de Bernoulli $\theta_{iy} = p(x_i = 1 \mid y)$ (cada una estimada con un error estándar $\le \frac{0.5}{\sqrt{6000}} \approx 0.0065$).

<!--en:5f5bdd82-->
- **Independencia conjunta frente a independencia por pares:** Que las características no estén correlacionadas por pares no implica independencia condicional conjunta (p. ej., si $x_1, x_2$ son bits equilibrados y $x_3 = x_1 \oplus x_2$, cada par es independiente, pero $p(1,1,1) = 0 \neq \frac{1}{8}$).

<!--en:1c9ce51b-->
::: {.slide title="Ejemplo resuelto: un filtro de spam de dos palabras a mano"}

<!--en:b08ecb18-->
[Razones de verosimilitudes multiplicativas]{.kicker}

<!--en:e41684d8-->
- **Multiplicación de la evidencia:** El cociente de probabilidades a priori ($2/3$), la presencia de `"free"` ($\times 4.5$) y la ausencia de `"meeting"` ($\times 3.0$) se multiplican para dar un cociente de probabilidades a posteriori de $9:1$ ($P = 0.90$).

<!--en:70533c54-->
- **Logaritmo del cociente de probabilidades aditivo:** En el espacio logarítmico, multiplicar razones de verosimilitudes se convierte en sumar logaritmos del cociente de probabilidades ($-0.41 + 1.50 + 1.10 = +2.20$ nats).

<!--en:773dd669-->
::: {.slide title="Recuento por máxima verosimilitud y vetos por recuento cero"}

<!--en:39c3e00f-->
[Suavizado de Laplace (sumar uno)]{.kicker}

<!--en:353bfa84-->
Bajo independencia condicional, la log-verosimilitud del conjunto de entrenamiento se desacopla en una log-verosimilitud independiente de lanzamiento de moneda para cada clase $y$ y característica $i$ (donde $n_y$ es el recuento de la clase y $n_{iy}$ es el recuento de la característica activa en la clase $y$):

<!--en:89ffa8ef-->
- **Patología del recuento cero en el MLE sin suavizar ($\hat{\theta}_{iy} = n_{iy}/n_y$):** Siempre que $n_{iy} = 0$ (como `"meeting"` en los $4$ correos de spam de entrenamiento), $\hat{\theta}_{iy} = 0$ y cualquier ejemplo de prueba futuro con $x_i = 1$ recibe un numerador de Bayes de $0$ para la clase $y$, por lo que una sola característica veta toda la clase.

<!--en:1e8ed807-->
- **Suavizado de Laplace (media a posteriori beta):** Añadir un ejemplo positivo imaginario y un ejemplo negativo imaginario produce la media a posteriori bajo una distribución a priori uniforme $\mathrm{Beta}(1,1)$:
  $$\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2} \in (0, 1)$$
  Con suavizado, un correo que contiene tanto `"free"` como `"meeting"` recibe una probabilidad de spam de $0.32$ en lugar de $0$.

<!--en:134262d9-->
::: {.slide title="Prevención del subdesbordamiento de punto flotante en espacio logarítmico"}

<!--en:1d7f3c62-->
[Puntuaciones aditivas por clase]{.kicker}

<!--en:1d1ce785-->
Multiplicar directamente $d = 784$ probabilidades de píxel $\prod_{i=1}^{784} p(x_i \mid y)$ en aritmética de punto flotante falla de forma catastrófica: si cada factor vale $1/2$, su producto es $2^{-784} \approx 10^{-236}$, muy por debajo del mínimo subnormal positivo de `float32` ($1.4 \times 10^{-45}$). Tomar el logaritmo convierte el producto en la **puntuación de clase** aditiva:

<!--en:077c822d-->
Inspeccionar los exponentes decimales $\log_{10} = s_y(\mathbf{x}) / \log 10$ en las $10{,}000$ imágenes de prueba de Fashion-MNIST confirma por qué el espacio logarítmico es indispensable:

<!--en:ddd90c3c-->
::: {.slide title="Teorema: Bayes ingenuo de Bernoulli es un clasificador lineal"}

<!--en:2568fb5b-->
[Matriz de pesos del logaritmo del cociente de probabilidades y término constante]{.kicker}

<!--en:9b4be85c-->
Para características binarias $x_i \in \{0, 1\}$, se puede escribir $\log p(x_i \mid y) = x_i \log\theta_{iy} + (1 - x_i)\log(1 - \theta_{iy})$. Al agrupar los términos que multiplican a $x_i$ y los independientes de $x_i$, se observa que toda puntuación de clase es una **función afín de $\mathbf{x}$**:

<!--en:ad8ebdc8-->
- **Arquitectura idéntica a la regresión softmax:** Bayes ingenuo de Bernoulli almacena una matriz de pesos $\mathbf{W}$ de $10 \times 784$ (donde $w_{iy}$ es el logaritmo del cociente de probabilidades de que el píxel $i$ tenga tinta en la clase $y$) y un vector de sesgo $\mathbf{b}$ de $10$ elementos (donde $b_y$ es la puntuación logarítmica de una imagen completamente en blanco).

<!--en:00d4aa93-->
- **Equivalencia binaria con la regresión logística:** Para $K = 2$ clases, $p(y = 1 \mid \mathbf{x}) = \operatorname{sigmoid}\bigl((\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + b_1 - b_0\bigr)$.

<!--en:23497d37-->
- **Fronteras de Bayes ingenuo gaussiano:** Para variables continuas $x_i \mid y \sim \mathcal{N}(\mu_{iy}, \sigma_{iy}^2)$, las varianzas compartidas ($\sigma_{iy}^2 = \sigma_i^2$) cancelan los términos cuadráticos $x_i^2$ y producen una frontera **lineal**, mientras que las varianzas específicas de cada clase generan una frontera **cuadrática diagonal** sin términos cruzados $x_i x_j$.

<!--en:9784bba2-->
::: {.slide title="Geometría de los hiperplanos generativos frente a los discriminativos"}

<!--en:d8f3bd2f-->
[Por qué las características correlacionadas inclinan la frontera]{.kicker}

<!--en:947782ef-->
- **Misma clase de hipótesis lineales, distintos ajustes:** ¿Por qué dos clasificadores lineales de exactamente la misma familia de modelos alcanzan tasas de error distintas?

<!--en:2a4bc89b-->
- **Ajuste generativo ingenuo (izquierda, $19\%$ de error):** Cuando las características $x_1, x_2$ están correlacionadas dentro de cada clase, las nubes verdaderas se inclinan en diagonal. Bayes ingenuo gaussiano ajusta elipses alineadas con los ejes ($\operatorname{Cov} = \operatorname{diag}$), e invertir esas elipses mal especificadas mediante la regla de Bayes sitúa el hiperplano en el ángulo incorrecto.

<!--en:5acd1b58-->
- **Ajuste discriminativo directo (derecha, $7\%$ de error):** Ajustar $p(y \mid \mathbf{x})$ directamente alinea el hiperplano con la inclinación de la correlación y alcanza la tasa de error óptima de Bayes.

<!--en:47516cf7-->
::: {.slide title="Entrenamiento de Bayes ingenuo en Fashion-MNIST en cuatro líneas"}

<!--en:5b479bd3-->
[Conteo en una sola pasada en código]{.kicker}

<!--en:fab6ee17-->
Tras binarizar Fashion-MNIST ($x_i = 1$ donde la intensidad en escala de grises es $> 0$, lo que da una proporción global de tinta de $0.50$), ajustar los $7{,}850$ parámetros requiere una sola pasada de conteo con cero pasos de gradiente:

<!--en:e79b6bb7-->
- **Por qué el suavizado de Laplace es imprescindible:** Las zapatillas nunca tienen tinta en $57$ píxeles cerca de la parte superior del recuadro durante el entrenamiento, y $5$ imágenes de prueba tienen tinta en un píxel que nunca apareció con tinta en su clase verdadera en $6{,}000$ ejemplos de entrenamiento; sin los pseudorrecuentos $+1 / +2$, las $5$ recibirían una puntuación de $-\infty$ para su clase verdadera.

<!--en:b093df2d-->
::: {.slide title="Plantillas de clase aprendidas frente a muestras de píxeles generadas"}

<!--en:47027d6d-->
[Qué recuerda y qué olvida el modelo generativo]{.kicker}

<!--en:4f04e8b6-->
**Plantillas de clase por píxel ($\hat{\theta}_{iy}$)**

<!--en:a931097e-->
**Muestras de monedas independientes por píxel**

<!--en:18b14184-->
- **Las plantillas reflejan las marginales de los datos:** Cada plantilla de la izquierda es la media exacta por píxel de $6{,}000$ imágenes de entrenamiento; cualquier modelo que iguale las marginales de los datos tiene exactamente las mismas plantillas.

<!--en:d4b16fde-->
- **Las muestras revelan la falacia de la independencia:** Lanzar $784$ monedas independientes con probabilidades $\hat{\theta}_{iy}$ (derecha) produce bordes irregulares y moteados porque los píxeles vecinos del contorno no se coordinan.

<!--en:bee84fa3-->
::: {.slide title="Cuantificación del fallo de independencia en prendas reales"}

<!--en:2d6f9bcd-->
[Transiciones por fila y correlaciones por pares en el dobladillo]{.kicker}

<!--en:a471f981-->
El fallo de la independencia condicional se puede medir tanto de forma global (contando los cambios entre tinta y fondo a lo largo de cada línea horizontal) como local (en dos píxeles adyacentes de la fila $26$, columnas $14$ y $15$, en el dobladillo inferior de los suéteres):

<!--en:19620fc2-->
- **Casi una característica registrada dos veces:** Cada píxel del dobladillo tiene tinta en el $55\%$ de los suéteres. La independencia predice que ambos tienen tinta a la vez en el $0.55^2 = 30\%$ de los suéteres, mientras que en los datos reales ambos tienen tinta a la vez en el **$54\%$** de los suéteres.

<!--en:0672c48b-->
::: {.slide title="Inferencia vectorizada y barras de error bootstrap"}

<!--en:456a1645-->
[Exactitud de prueba de 70.6 % ± 0.9 %]{.kicker}

<!--en:199ab188-->
Con la forma afín $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, una sola multiplicación de matrices `X_test @ W.T + b` clasifica las $10{,}000$ imágenes de prueba, y $1{,}000$ remuestras bootstrap verifican el error estándar binomial:

<!--en:86d95e34-->
- **Sesgo alto, brecha de sobreajuste casi nula:** La exactitud de entrenamiento ($71.7\%$) supera solo en alrededor de $1$ punto porcentual la exactitud de prueba ($70.6\% \pm 0.9\%$). Reunir más datos de entrenamiento no puede corregir el $29\%$ de error restante: el cuello de botella es el **sesgo** del supuesto de independencia.

<!--en:84f5e5a4-->
::: {.slide title="Comparación directa: Bayes ingenuo frente a regresión softmax"}

<!--en:1474b258-->
[Misma familia lineal, distinto objetivo]{.kicker}

<!--en:a12090b4-->
¿Es $71\%$ lo mejor que puede lograr cualquier clasificador lineal de hiperplanos sobre píxeles binarizados de $28 \times 28$? Entrenar una regresión softmax sobre los mismos vectores binarios $\mathbf{X}$ minimizando la entropía cruzada $-\sum_i \log p(y_i \mid \mathbf{x}_i)$ responde la pregunta:

<!--en:3984e686-->
- **Un salto de $12$ puntos porcentuales dentro de la misma familia de modelos:** La regresión softmax alcanza **alrededor del $83\%$** de exactitud y reduce aproximadamente a la mitad las confusiones suéter$\leftrightarrow$abrigo (alrededor de $300$ frente a $614$) porque el descenso de gradiente discriminativo ajusta los pesos de forma conjunta para evitar contar dos veces parches de píxeles correlacionados.

<!--en:9ec9e2c6-->
::: {.slide title="Análisis de la matriz de confusión por grupos de prendas"}

<!--en:d09f07b7-->
[Dónde falla más el recuento]{.kicker}

<!--en:e0eb0c4b-->
Extraer los seis elementos fuera de la diagonal más grandes de la matriz de confusión $N_{ij}$ de $10 \times 10$ (donde la columna $j$ es la clase verdadera y la fila $i$ es la clase predicha) identifica dónde pierde Bayes ingenuo esos $12$ puntos:

<!--en:b8f9c7af-->
- **Dos grandes grupos de confusión:** Las cuatro prendas de manga larga o de la parte superior (abrigo, suéter, camisa, camiseta) y las tres clases de calzado (sandalia, zapatilla deportiva, botín) concentran la gran mayoría de los errores, con las camisas reconocidas solo el **$17\%$** de las veces.

<!--en:b922892b-->
- **Las siluetas distintivas siguen siendo fáciles:** Las clases con perfiles espaciales únicos, como pantalones ($91\%$) y zapatillas deportivas ($89\%$), se separan con claridad incluso mediante recuentos independientes de píxeles.

<!--en:6b88886d-->
::: {.slide title="Pesos discriminantes del logaritmo del cociente de probabilidades"}

<!--en:47f35a52-->
[Interpretación de w_pullover - w_coat]{.kicker}

<!--en:fa42270c-->
- **Diferencia lineal del logaritmo del cociente de probabilidades ($\mathbf{w}_{\text{pullover}} - \mathbf{w}_{\text{coat}}$):** Cuando el píxel $i$ tiene tinta ($x_i = 1$) en lugar de estar en blanco ($x_i = 0$), desplaza el logaritmo del cociente de probabilidades entre suéter y abrigo en $w_{i,\text{pullover}} - w_{i,\text{coat}}$ nats.

<!--en:6ea25d8b-->
- **Por qué el torso azul ($-1$ nat) no vota por abrigo cuando tiene tinta:** Los píxeles del torso tienen tinta en $\approx 99.0\%$ de los suéteres y en $\approx 99.6\%$ de los abrigos, de modo que ver un píxel del torso con tinta desplaza el logaritmo del cociente en $\log\frac{0.990}{0.996} \approx -0.006$ nats. El peso de $-1$ nat procede de $-\log\frac{1-0.990}{1-0.996}$: es la penalización cuando un píxel del torso queda *en blanco*.

<!--en:e71d0431-->
- **Las decisiones se toman en los costados rojos:** Los píxeles externos de las mangas y los hombros impulsan la separación real en las prendas con tinta.

<!--en:11ee39e9-->
::: {.slide title="Auditoría de calibración: 99.2 % de confianza frente a 70.6 % de exactitud"}

<!--en:149cbf91-->
[Error de calibración esperado (ECE)]{.kicker}

<!--en:95c46a29-->
Al exponenciar y normalizar las puntuaciones de clase se recuperan las probabilidades a posteriori del modelo $p(y \mid \mathbf{x}) = \frac{\exp s_y(\mathbf{x})}{\sum_{y'} \exp s_{y'}(\mathbf{x})}$. Agrupar las $10{,}000$ predicciones de prueba en intervalos de confianza predicha deja al descubierto un grave **exceso de confianza**:

<!--en:83580eca-->
**El 92 % de las imágenes de prueba declaran una confianza $\ge 99.9\%$ (`1.000`):** En el conjunto de prueba, la brecha mediana entre las dos puntuaciones de clase más altas es de **$60$ nats** ($e^{-60} \approx 10^{-26}$), lo que produce un error de calibración esperado de $\mathrm{ECE} = 0.29$ (frente a $< 0.03$ para la regresión softmax).

<!--en:052d1692-->
::: {.slide title="Por qué las características correlacionadas causan exceso de confianza extremo"}

<!--en:b4b10ceb-->
[Teorema de la evidencia duplicada]{.kicker}

<!--en:b25afe35-->
- **La duplicación multiplica por $k$ el logaritmo del cociente de probabilidades:** Cuando un indicio con razón de verosimilitudes $r = 4$ ($80\%$ de exactitud real) se copia $k = 5$ veces, Bayes ingenuo informa un cociente de probabilidades de $4^5 = 1024$ ($99.9\%$ de confianza).

<!--en:d7df09cb-->
- **Corrección:** El escalado por temperatura $s_y(\mathbf{x})/T$ con $T = k$ restaura el logaritmo del cociente de probabilidades calibrado sin alterar la ordenación de las clases bajo probabilidades a priori iguales.

<!--en:95e73be7-->
::: {.slide title="Corrección a posteriori: escalado por temperatura y cambio de etiquetas"}

<!--en:bed13cdf-->
[Ajuste de probabilidades sin reentrenamiento]{.kicker}

<!--en:12482acf-->
Dos ajustes operativos corrigen las probabilidades de Bayes ingenuo en el momento de la prueba sin tocar las $7{,}840$ frecuencias de píxel aprendidas $\hat{\theta}_{iy}$:

<!--en:5ccd06b8-->
- **1. Escalado por temperatura ($p_T(y \mid \mathbf{x}) = \operatorname{softmax}\bigl(s_y(\mathbf{x})/T\bigr)$):** Dividir cada puntuación de clase por una única temperatura escalar $T > 1$ (ajustada minimizando la NLL en una partición de validación reservada) reduce las brechas de puntuación de $60$ nats a un logaritmo del cociente de probabilidades calibrado sin cambiar $\operatorname{argmax}_y s_y(\mathbf{x})$. Para $k$ características duplicadas con probabilidades a priori iguales, fijar $T = k$ recupera la distribución a posteriori exacta.

<!--en:78adc8b5-->
- **2. Adaptación al cambio de etiquetas sin reentrenamiento:** Si la probabilidad a priori de la clase en despliegue $p_T(y)$ difiere de la de entrenamiento $p_S(y)$ mientras $p(\mathbf{x} \mid y)$ permanece fijo (*cambio de etiquetas*), un clasificador generativo actualiza su término constante en una línea:
  $$s_y^{\mathrm{target}}(\mathbf{x}) = s_y^{\mathrm{source}}(\mathbf{x}) + \log\frac{p_T(y)}{p_S(y)}$$
  (El escalado por temperatura debe aplicarse *antes* de sumar el desplazamiento de la probabilidad a priori para que la suma de características de $60$ nats no opaque un desplazamiento de $2.2$ nats).

<!--en:aa24b3d7-->
::: {.slide title="Dónde ganan los clasificadores generativos: características faltantes"}

<!--en:327674dd-->
[Marginalización analítica exacta]{.kicker}

<!--en:f32707ad-->
- **Marginalización exacta:** Sumar sobre los píxeles ocultos $j \in \mathcal{U}$ elimina sus factores de la puntuación $s_y(\mathbf{x}_{\mathcal{V}}) = \log p(y) + \sum_{i \in \mathcal{V}} \log p(x_i \mid y)$.

<!--en:38fb3677-->
- **Trampa de la imputación con ceros:** Fijar $x_j = 0$ en $\mathbf{w}_y^\top\mathbf{x} + b_y$ trata los píxeles ocultos como fondo en blanco observado mediante $b_y = \log p(y) + \sum_j \log(1-\theta_{jy})$.

<!--en:9ffe30cf-->
::: {.slide title="El cruce de complejidad muestral de Ng y Jordan (2002)"}

<!--en:6ac9ebaf-->
[Curvas de aprendizaje O(log d) frente a O(d)]{.kicker}

<!--en:331b6f07-->
- **$n$ pequeño (Bayes ingenuo puede ganar):** Como las frecuencias de píxel en $1\text{D}$ están desacopladas, una cota de la unión sobre $2d$ parámetros necesita solo $n = O(\log d)$ muestras para alcanzar su error asintótico mínimo (baja varianza, mayor sesgo).

<!--en:df3f03f7-->
- **$n$ grande (gana el modelo discriminativo):** La regresión logística o softmax ajusta $d$ pesos acoplados y puede necesitar $n = O(d)$ muestras, pero alcanza un error asintótico menor. En todo el conjunto de entrenamiento de Fashion-MNIST: aproximadamente $83\%$ frente a $71\%$ de exactitud.

<!--en:bb42bee3-->
- **Las curvas ilustran de forma esquemática el teorema.** Comprobar si se cruzan en Fashion-MNIST y dónde ocurre queda como ejercicio.

<!--en:8df44132-->
::: {.slide title="Comparación entre clasificadores generativos y discriminativos"}

<!--en:9f41cf81-->
[Síntesis comparativa]{.kicker}

<!--en:1e4a6c96-->
| Dimensión | Bayes ingenuo de Bernoulli (generativo) | Regresión logística / softmax (discriminativo) |

<!--en:adcf4423-->
| **Objetivo probabilístico** | Verosimilitud conjunta $\prod_i p(\mathbf{x}_i \mid y_i)\,p(y_i)$ | Verosimilitud condicional $\prod_i p(y_i \mid \mathbf{x}_i)$ |

<!--en:b5cd81d3-->
| **Puntuación de decisión $s_y(\mathbf{x})$** | Afín $\mathbf{w}_y^\top \mathbf{x} + b_y$ ($w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$) | Afín $\mathbf{w}_y^\top \mathbf{x} + b_y$ (ajustada directamente con SGD) |

<!--en:54ab405b-->
| **Algoritmo de entrenamiento** | Recuento en forma cerrada en una sola pasada ($O(nd)$) | Optimización iterativa por gradiente durante varias épocas |

<!--en:dc2bcbbd-->
| **Complejidad muestral** | **$O(\log d)$** ejemplos para alcanzar el error asintótico mínimo | **$O(d)$** ejemplos para alcanzar el error asintótico mínimo |

<!--en:c657efae-->
| **Exactitud asintótica ($n \gg d$)** | Menor ($70.6\%$ en Fashion-MNIST; sesgo alto) | Mayor ($\approx 83\%$ en Fashion-MNIST; sesgo bajo) |

<!--en:0e5a3a14-->
| **Calibración de probabilidades** | Grave exceso de confianza ($\mathrm{ECE} = 0.29$; doble recuento) | Bien calibrada ($\mathrm{ECE} < 0.03$) |

<!--en:ae32d906-->
| **Características faltantes en prueba** | Marginalización exacta en forma cerrada (se omiten factores) | Sin regla de marginalización; requiere imputación |

<!--en:db472332-->
::: {.slide title="Repaso de conceptos: Bayes ingenuo y calibración"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:24a5f3cd-->
1. **¿Puede Bayes ingenuo de Bernoulli aprender XOR?** Sea $y = x_1 \oplus x_2$ sobre los cuatro puntos binarios $(0,0), (0,1), (1,0), (1,1)$. ¿Por qué ninguna elección de los parámetros de Bayes ingenuo de Bernoulli $\theta_{iy} \in (0, 1)$ clasifica correctamente los cuatro puntos?

<!--en:c3fcefad-->
2. **Indicio duplicado frente a una probabilidad a priori fuerte:** Dos clases tienen un cociente de probabilidades a priori $\frac{\pi_1}{\pi_0} = \frac{1}{5}$. Una característica binaria $x=1$ tiene razón de verosimilitudes $r = \frac{p(x=1\mid y=1)}{p(x=1\mid y=0)} = 4$, y el pipeline duplica $x$ tres veces ($k = 3$). ¿Qué clase predice la distribución a posteriori verdadera y qué clase predice Bayes ingenuo?

<!--en:527ecfca-->
3. **Por qué rellenar con ceros no es marginalizar:** En la puntuación afín $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, ¿por qué fijar un píxel oculto en $x_i = 0$ no marginaliza $x_i$ en $p(\mathbf{x} \mid y)$?

<!--en:55575ea1-->
::: {.slide title="Repaso de conceptos: Bayes ingenuo y calibración (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:549fd1ab-->
1. Bayes ingenuo de Bernoulli produce una puntuación afín del logaritmo del cociente de probabilidades $(\mathbf{w}_1 - \mathbf{w}_0)^\top \mathbf{x} + (b_1 - b_0)$, cuya frontera de decisión es un único hiperplano, mientras que XOR no es linealmente separable (de hecho, cada frecuencia marginal es $\hat{\theta}_{iy} = 1/2$, por lo que cada peso resulta $w_{iy} = \log 1 = 0$).

<!--en:df2c568e-->
2. El cociente de probabilidades a posteriori verdadero es $\frac{1}{5} \times 4 = \frac{4}{5} < 1$, que predice la **clase $0$** ($p(y=1\mid x=1) = 4/9 \approx 44\%$). Bayes ingenuo calcula un cociente de $\frac{1}{5} \times 4^3 = \frac{64}{5} = 12.8 > 1$, lo que invierte la predicción a la **clase $1$** con un $92.8\%$ de confianza declarada.

<!--en:75647432-->
3. Como $b_y = \log p(y) + \sum_{j=1}^d \log(1 - \theta_{jy})$ ya incluye $\log(1 - \theta_{iy})$ para cada píxel, fijar $x_i = 0$ puntúa el píxel $i$ como **fondo en blanco observado** ($p(x_i=0\mid y) = 1-\theta_{iy}$) en lugar de omitir el factor del píxel $i$ ($1$).

<!--en:c8912351-->
::: {.slide title="Resumen: Bayes ingenuo y clasificación generativa"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:f932efc8-->
| Concepto | Forma matemática | Papel en estadística y aprendizaje profundo |

<!--en:29f45595-->
| **Regla generativa de Bayes** | $\hat{y} = \operatorname{argmax}_y p(\mathbf{x} \mid y)\,p(y)$ | Invierte un modelo de datos condicional a la clase para obtener un clasificador |

<!--en:cbfaa886-->
| **Factorización ingenua** | $p(\mathbf{x} \mid y) = \prod_{i=1}^d p(x_i \mid y)$ | Reduce $2^d - 1$ elementos de la tabla por clase a $d$ marginales independientes |

<!--en:039f7267-->
| **Suavizado de Laplace** | $\hat{\theta}_{iy} = \frac{n_{iy} + 1}{n_y + 2}$ (media de $\mathrm{Beta}(1,1)$) | Impide que combinaciones de característica y clase no vistas ($n_{iy} = 0$) veten la clase $y$ |

<!--en:6b9c92a7-->
| **Puntuación afín del logaritmo del cociente de probabilidades** | $s_y(\mathbf{x}) = \mathbf{w}_y^\top \mathbf{x} + b_y$, $w_{iy} = \log\frac{\theta_{iy}}{1-\theta_{iy}}$ | Demuestra que Bayes ingenuo de Bernoulli es un clasificador lineal en la familia softmax |

<!--en:7bba0e4b-->
| **Sesgo por evidencia duplicada** | $\log\text{odds}_{\mathrm{NB}} = \log\frac{\pi_1}{\pi_0} + k\log r(x)$ | Las características correlacionadas multiplican el logaritmo del cociente de probabilidades e inflan la confianza ($\mathrm{ECE} = 0.29$) |

<!--en:39894a9b-->
| **Compromiso de Ng-Jordan** | Bayes ingenuo: $O(\log d)$ muestras; logística: $O(d)$ | El recuento generativo converge más rápido con $n$ pequeño; el SGD discriminativo gana con $n$ grande |
