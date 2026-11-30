<!--en:de6402d5-->
# De las capas totalmente conectadas a las convoluciones

<!--en:eef99ec7-->
Los perceptrones multicapa (en inglés, multilayer perceptron, MLP) del :numref:`chap_perceptrons` aplanan cada imagen para obtener un vector de números sin estructura espacial. Esta representación es adecuada para datos tabulares, pero resulta poco eficiente para las imágenes porque al aplanarlas se pierde la información sobre qué píxeles son vecinos. Para una fotografía de un megapíxel ($1000 \times 1000$) en escala de grises, incluso una capa oculta de solo 1000 unidades necesita $10^6 \times 10^3 = 10^9$ pesos (4 GB en fp32). Un mapa oculto de $1000 \times 1000$, a resolución completa, necesita $10^{12}$ pesos. Sin embargo, las imágenes naturales distan mucho de ser vectores arbitrarios de un millón de dimensiones. Los píxeles vecinos presentan una fuerte correlación (*localidad*) y una característica visual, como el bigote de un gato, tiene el mismo significado en cualquier parte de la imagen (*equivarianza a traslaciones*).

<!--en:9ac408b5-->
¿Qué ocurre si imponemos esos dos principios geométricos directamente a una capa densa que transforma una cuadrícula 2D de píxeles en una cuadrícula 2D de unidades ocultas? Por sí sola, la equivarianza a traslaciones reduce el número de pesos de $10^{12}$ a unos $4 \times 10^6$. Si además restringimos cada unidad oculta a un pequeño entorno local, solo quedan unos cientos de pesos. Al aplicar ambas restricciones, obtenemos una *capa convolucional*.

<!--en:11b632d3-->
## Equivarianza e invariancia

<!--en:12014b14-->
El juego infantil «¿Dónde está Wally?» (:numref:`img_waldo`) ilustra bien el reto de la percepción visual. En cada escena abundan las distracciones y Wally se esconde en algún lugar inesperado. Sin embargo, *el aspecto de Wally* no depende de *dónde esté*. Por eso podemos recorrer toda la imagen con un único detector de Wally. En cada posición aplicamos exactamente la misma regla para puntuar cada parche (en inglés, patch) según su parecido con Wally. Los pipelines modernos de detección de objetos :cite:`Girshick.Donahue.Darrell.ea.2014` y de segmentación semántica :cite:`Long.Shelhamer.Darrell.2015` se basan directamente en esta idea.

<!--en:9adfb91b-->
![¿Dónde está Wally? (Imagen cortesía de William Murphy (Infomatique))](../img/waldo-football.jpg)

<!--en:78a61406-->
Esta idea sugiere dos principios para las primeras capas de una red de visión:

<!--en:0d9b406b-->
1. Deben responder de la misma manera al mismo parche local en cualquier posición. Así, al desplazar la entrada, la salida se desplaza en la misma dirección y a la misma distancia.

<!--en:57981b65-->
1. Deben tener en cuenta solo un pequeño entorno local, sin depender de las partes distantes de la imagen. Este es el principio de *localidad*.

<!--en:cff4ba40-->
Las capas posteriores pueden combinar estas respuestas locales para formar patrones cada vez más grandes y abstractos, hasta llegar a una predicción para toda la imagen.

<!--en:32911ddc-->
Para formalizar el primer principio, sea $T_v$ el operador de traslación que desplaza una imagen según el vector de desplazamiento $v = (v_1, v_2)$. Este operador lleva el píxel $(i, j)$ a $(i + v_1, j + v_2)$, de modo que $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$. Una función $f$ que transforma una imagen en otra es *equivariante a traslaciones* si trasladar la entrada por un vector traslada la salida por ese mismo vector. En cambio, una función que asigna una etiqueta a una imagen es *invariante a traslaciones* si la etiqueta permanece idéntica al trasladar la entrada:

<!--en:a03a79ee-->
La :numref:`fig_why_conv_equivariance` representa la equivarianza a traslaciones mediante un diagrama conmutativo. Aquí $f$ compara una pequeña plantilla con cada ventana de la imagen. Esta es precisamente la operación que deduciremos a continuación. Desplazar primero la imagen y después comparar las ventanas con la plantilla produce el mismo mapa que hacer primero la comparación y después desplazar el resultado.

<!--en:4bcbf106-->
![Equivarianza a traslaciones. La entrada contiene un parche de $2\times 2$ lleno de unos. La función $f$ compara cada ventana de $2\times 2$ con ese parche, de modo que la respuesta es 4 donde la ventana cubre todo el parche. Desplazar la entrada según el vector $v = (3, 2)$ y aplicar después $f$ (fila inferior) da el mismo mapa que aplicar primero $f$ y desplazar después la respuesta (columna derecha).](../img/why-conv-equivariance.svg)

<!--en:62983fa5-->
Las dos propiedades cumplen funciones distintas. La *equivarianza* conserva la información sobre *dónde* aparece un patrón, mientras que la *invariancia* descarta su ubicación. Un detector de Wally debe ser equivariante para que su mapa de puntuaciones siga a Wally por toda la escena. En cambio, la respuesta a la pregunta «¿Está Wally en esta imagen?» debe ser invariante. Para obtener ese sí o ese no, al final se combinan los valores de todas las posiciones del mapa equivariante, por ejemplo, tomando el máximo.

<!--en:173ce326-->
## Restricciones sobre la capa totalmente conectada

<!--en:687768a8-->
Las dos restricciones se ven con claridad en una dimensión, donde podemos dibujar toda la matriz de pesos. Consideremos una señal de ocho muestras $x_0, \ldots, x_7$. A partir de esa señal, una capa totalmente conectada calcula las activaciones de ocho unidades ocultas según $h_i = u_i + \sum_k W_{i,k} x_k$. La matriz de pesos de $8 \times 8$ tiene 64 elementos independientes, como muestra el panel (a) de la :numref:`fig_why_conv_weight_sharing`.

<!--en:7c15e517-->
![Pesos de una capa lineal que transforma una señal unidimensional de 8 muestras (columnas) en las activaciones de 8 unidades ocultas (filas). Un mismo color representa un mismo peso y el blanco representa el cero. (a) Capa totalmente conectada. Cada peso es libre. (b) Capa equivariante a traslaciones. Cada peso depende solo del desplazamiento entre la entrada y la salida, por lo que los elementos de cada diagonal de la matriz tienen el mismo valor. (c) Capa equivariante y local. Solo los desplazamientos $-1$, $0$ y $1$ tienen pesos distintos de cero.](../img/why-conv-weight-sharing.svg)

<!--en:50da4510-->
¿Qué condición impone la equivarianza a traslaciones sobre $\mathbf{W}$? Dejemos por un momento de lado los sesgos (más adelante demostraremos que todos deben coincidir). Si introducimos un impulso unitario con un único 1 en la muestra $k$, la salida de la capa es la columna $k$ de $\mathbf{W}$. Si desplazamos el impulso a $k + 1$, la salida es la columna $k + 1$. Por equivarianza, la columna $k + 1$ debe coincidir con la columna $k$ desplazada una fila hacia abajo, es decir, $W_{i+1, k+1} = W_{i, k}$. Por tanto, los elementos de cada diagonal de $\mathbf{W}$ deben tener el mismo valor (matriz de *Toeplitz*), como en el panel (b). Cada diagonal corresponde a un único desplazamiento relativo $a = k - i$. Así, los 64 pesos libres se reducen a 15 (desplazamientos de $-7$ a $7$).

<!--en:d1306670-->
La localidad elimina casi todos los 15 pesos restantes. Si cada unidad oculta solo tiene en cuenta las muestras situadas a una distancia máxima de 1, se anulan los pesos de todos los desplazamientos fuera de $\{-1, 0, 1\}$. En el panel (c) solo quedan 3 pesos compartidos. Cada fila contiene los que corresponden a muestras de la señal. Así, la capa desliza una única plantilla de 3 pesos a lo largo de toda la señal. Para pasar de esta deducción en una dimensión a las imágenes 2D, basta con añadir un segundo índice espacial.

<!--en:c40f013b-->
En el caso de las imágenes, tanto la entrada $\mathbf{X}$ como la representación oculta $\mathbf{H}$ son cuadrículas bidimensionales. El píxel de entrada $[\mathbf{X}]_{k,l}$ ocupa la posición $(k, l)$ y la unidad oculta $[\mathbf{H}]_{i,j}$ ocupa la posición $(i, j)$. Al conectar cada unidad oculta con cada píxel, los pesos forman un tensor de cuarto orden $\mathsf{W}$ y los sesgos forman una matriz $\mathbf{U}$:

<!--en:509475b9-->
Ambas restricciones dependen de la posición *relativa* de cada píxel respecto a la unidad oculta $(i, j)$. Por eso usamos como índices los desplazamientos $a = k - i$ y $b = l - j$ y definimos $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$:

<!--en:82c1d42a-->
Los índices $a$ y $b$ representan desplazamientos que pueden ser positivos o negativos. Solo cambia la notación. Leemos $\mathsf{W}$ a lo largo de sus diagonales sin reducir todavía el número de parámetros. Para transformar una imagen de $1000 \times 1000$ en una cuadrícula oculta de $1000 \times 1000$, esta capa por sí sola aún necesita $10^6 \times 10^6 = 10^{12}$ pesos.

<!--en:c60a638e-->
### Equivarianza a traslaciones

<!--en:4b50c132-->
Como en una dimensión, una capa de la forma que expresa la :eqref:`eq_mlp_fourth_order` es equivariante a traslaciones si y solo si sus pesos y su sesgo son independientes de la posición $(i, j)$. Basta una línea para demostrar que compartir los pesos da lugar a la equivarianza. El recíproco explica por qué la convolución es inevitable, pues la equivarianza no deja otra posibilidad lineal.

<!--en:4758f4ad-->
En una imagen finita, un desplazamiento puede hacer que algunos píxeles queden fuera de sus límites. Para tratar estos casos, situamos la imagen en una cuadrícula infinita y aplicamos un relleno (en inglés, padding) de ceros fuera del soporte de la imagen. Así, nunca se pierde información al desplazarla en la cuadrícula. En imágenes finitas, la equivarianza se cumple de forma exacta lejos de los bordes de la imagen, un detalle que trataremos en la :numref:`sec_padding`.

<!--en:227468d0-->
**Proposición.** Consideremos en la cuadrícula infinita una entrada con un número finito de píxeles distintos de cero y una representación oculta. La capa de la :eqref:`eq_mlp_fourth_order` es equivariante a traslaciones para todo desplazamiento $v$ si y solo si existen un escalar $u$ y una matriz $\mathbf{K}$ tales que $[\mathbf{U}]_{i,j} = u$ y $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ para todos los índices $i, j, a, b$.

<!--en:80c83d83-->
**Demostración.** Si ni los pesos ni el sesgo dependen de $(i, j)$, al desplazar la entrada en $v$ se desplaza también la salida en $v$:

<!--en:df55eda6-->
Para demostrar el recíproco, supongamos que la capa es equivariante. La imagen formada solo por ceros es invariante ante cualquier desplazamiento y la capa la transforma en $\mathbf{U}$. Por tanto, $\mathbf{U} = T_v \mathbf{U}$ para todo $v$, de modo que el sesgo debe ser una constante $u$. Al restar $u$ de ambos lados, vemos que la parte lineal por sí sola también es equivariante. Introduzcamos una imagen con un único 1 en $(k, l)$ y ceros en las demás posiciones. La respuesta de la parte lineal en $(i, j)$ es $[\mathsf{W}]_{i,j,k,l}$. Al desplazar ese impulso en $v$, pasa a la posición $(k + v_1, l + v_2)$ y la equivarianza exige que $[\mathsf{W}]_{i, j, k+v_1, l+v_2} = [\mathsf{W}]_{i-v_1, j-v_2, k, l}$. Si tomamos $(k, l) = (a, b)$ y $v = (i, j)$, obtenemos $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{i,j,i+a,j+b} = [\mathsf{W}]_{0,0,a,b}$, valor independiente de $(i, j)$. $\blacksquare$

<!--en:159b4f9b-->
En resumen, al examinar la respuesta de la capa a un solo píxel luminoso, vemos que la equivarianza obliga a compartir los mismos pesos en todas las posiciones. Así, la expresión de la capa se reduce a

<!--en:f4f8e981-->
Cada unidad oculta aplica ahora el mismo patrón $\mathbf{K}$ centrado en sus propias coordenadas. En una imagen de $1000 \times 1000$ con relleno de ceros, solo los desplazamientos $a, b \in [-999, 999]$ pueden alcanzar un píxel distinto de cero desde una posición de la imagen. Así, el número de pesos se reduce de $10^{12}$ a $1999^2 \approx 4 \times 10^6$.

<!--en:5d2de8a7-->
### Localidad

<!--en:c55c08b0-->
Cuatro millones de pesos siguen siendo demasiados para un solo filtro, y la mayoría conectan una unidad oculta con píxeles situados al otro extremo de la imagen. Al imponer la *localidad*, exigimos que $[\mathbf{H}]_{i,j}$ dependa solo de los píxeles situados a una distancia máxima de $\Delta$ en cada eje. Por tanto, fijamos $[\mathbf{K}]_{a, b} = 0$ siempre que $|a| > \Delta$ o $|b| > \Delta$, y obtenemos

<!--en:76bc2a3e-->
Cada unidad oculta calcula ahora una suma ponderada sobre una ventana local de $(2\Delta+1) \times (2\Delta+1)$ centrada en $(i, j)$. Para ello solo necesita $(2\Delta+1)^2$ pesos compartidos y un sesgo. Son 9 pesos para $\Delta = 1$ (una ventana de $3 \times 3$) o 121 para $\Delta = 5$. Como $\Delta$ suele ser mucho menor que 10, bastan unas decenas o unos cientos de pesos en lugar de $4 \times 10^6$, sin perder resolución espacial en el mapa oculto.

<!--en:cc0521a8-->
La :eqref:`eq_conv-layer` define una *capa convolucional*, el componente básico de las *redes neuronales convolucionales* (en inglés, convolutional neural networks, CNN). La matriz compartida $\mathbf{K}$ se denomina *núcleo de convolución* (en inglés, convolution kernel) o *filtro*. Entre las primeras redes que emplearon la compartición de pesos en el espacio o en el tiempo se encuentran las redes neuronales con retardo temporal para el reconocimiento del habla :cite:`Waibel.Hanazawa.Hinton.ea.1989` y las redes invariantes a traslaciones de :citet:`Zhang.ea.1988`.

<!--en:1eac75f5-->
El número de pesos pasó de $10^{12}$ a $(2\Delta + 1)^2$ porque restringimos la clase de hipótesis a las aplicaciones locales y equivariantes a traslaciones. Este *sesgo inductivo* integrado (véase la :numref:`sec_generalization_deep`) mejora considerablemente la eficiencia muestral (en inglés, sample efficiency) cuando las características son locales e independientes de la posición, como los bordes y las texturas. Sin embargo, una sola capa no puede distinguir dos parches idénticos solo por su posición absoluta, por ejemplo, uno que corresponde a un ojo en la parte superior de una foto de pasaporte y otro a un orificio nasal más abajo. Al apilar varias capas con no linealidades, las unidades más profundas pueden integrar el contexto de regiones cada vez más amplias.

<!--en:e5caaa8c-->
## Convolución y correlación cruzada

<!--en:2685cbd7-->
En sentido estricto, el nombre «convolución» que usamos en aprendizaje profundo es algo impreciso. En matemáticas, la *convolución* discreta de dos funciones unidimensionales se define como $(f * g)(i) = \sum_a f(a) g(i-a)$ (en $\mathbb{R}^d$ se usa una integral). Esta operación mide el solapamiento entre $f$ y una copia *volteada* y desplazada de $g$. En dos dimensiones,

<!--en:6d41e24f-->
Comparemos esta expresión con la :eqref:`eq_conv-layer`, que toma el valor de $\mathbf{X}$ en la posición $(i + a, j + b)$ en lugar de $(i - a, j - b)$. Si escribimos $-a$ en lugar de $a$ y $-b$ en lugar de $b$, vemos que la suma de la :eqref:`eq_conv-layer` es la convolución matemática de $\mathbf{X}$ con el núcleo volteado $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$:

<!--en:dc12f185-->
Al voltear el núcleo, se invierte el orden de los pesos en ambos ejes, de modo que el peso de la esquina superior izquierda pasa a la esquina inferior derecha (:numref:`fig_conv_flipped_kernel`).

<!--en:80c9ec72-->
![Un núcleo $\mathbf{K}$ de $3 \times 3$ y su copia volteada $\mathbf{K}'$, con los desplazamientos $a$ y $b$ como índices de fila y columna, respectivamente. Al voltear el núcleo, se invierte el orden en ambos ejes. Los dos pesos sombreados pasan de los desplazamientos $(-1, -1)$ y $(-1, 0)$ a $(1, 1)$ y $(1, 0)$, respectivamente. La correlación cruzada con $\mathbf{K}$ equivale a la convolución con $\mathbf{K}'$.](../img/conv-flipped-kernel.svg)

<!--en:5ee1bcc7-->
La operación que se obtiene sin voltear el núcleo se llama, en rigor, *correlación cruzada*. Como las CNN aprenden los núcleos a partir de los datos, la distinción no afecta a la capacidad expresiva. Una capa que calcula la correlación cruzada con $\mathbf{K}$ aprende exactamente la misma familia de funciones que una capa que calcula la convolución con $\mathbf{K}'$. Los frameworks de aprendizaje profundo calculan la correlación cruzada y la llaman convolución. Seguimos esa convención en todo el libro.

<!--en:a2c36647-->
## Canales

<!--en:2da7a27a-->
Hasta aquí representamos cada entrada y cada mapa oculto mediante una sola cuadrícula en escala de grises. En una fotografía en color, cada píxel tiene tres valores de intensidad (rojo, verde y azul). Por tanto, la imagen es un tensor $\mathsf{X}$ de tercer orden con forma $3 \times \textrm{height} \times \textrm{width}$ y elementos $[\mathsf{X}]_{c,i,j}$. El eje de *canales* precede a los ejes espaciales y asocia un vector de características a cada píxel. La suma que calcula el núcleo abarca tanto las posiciones de la ventana local como todos los canales de entrada.

<!--en:054e1f79-->
Hay otra limitación igual de importante. Un solo núcleo produce un único mapa de respuesta, como el mapa de puntuaciones del detector de Wally en la :numref:`fig_waldo_mask`, y por tanto solo capta un patrón visual. Para obtener representaciones visuales más ricas, necesitamos detectar muchos patrones en paralelo, como bordes con distintas orientaciones, esquinas, contrastes de color y texturas. Por eso, la representación oculta $\mathsf{H}$ también es un tensor de tercer orden que se obtiene al apilar los mapas a lo largo del eje de *canales de salida*. A cada canal de salida $o$ le corresponden una rebanada del núcleo con sus propios pesos aprendidos y un sesgo $u_o$. Así, $\mathsf{K}$ es un tensor de cuarto orden:

<!--en:65beb6c1-->
Aquí $c$ recorre los canales de entrada y $o$ los de salida. En todo el capítulo escribimos el índice del canal de salida antes que el del canal de entrada. Cada canal de salida indica en qué posiciones de la cuadrícula aparece una característica aprendida. Por eso, los canales ocultos también se llaman *mapas de características* (en inglés, feature maps). Todos los mapas apilados forman la entrada de la capa siguiente. Con $c_\textrm{i}$ canales de entrada y $c_\textrm{o}$ canales de salida, la capa necesita $(2\Delta+1)^2 c_\textrm{i} c_\textrm{o}$ pesos y $c_\textrm{o}$ sesgos. Por tanto, una capa de $3 \times 3$ que transforma una imagen RGB en 64 mapas de características tiene solo $9 \cdot 3 \cdot 64 + 64 = 1{,}792$ parámetros, con independencia de la resolución de la imagen.

<!--en:be185e73-->
![Detector de Wally. La respuesta de un núcleo que reconoce a Wally alcanza su máximo en la posición del personaje (imagen cortesía de William Murphy (Infomatique)).](../img/waldo-mask.jpg)

<!--en:daa61dce-->
La deducción se aplica a cualquier número de dimensiones. Con el mismo razonamiento obtenemos convoluciones 1D cuyo núcleo se desliza sobre muestras de audio o tokens de texto, y convoluciones 3D cuyo núcleo se desliza sobre secuencias de fotogramas de video o imágenes médicas volumétricas.

<!--en:904f7cf3-->
La :eqref:`eq_conv-layer-channels` es la base del resto del capítulo. Como la dedujimos en una cuadrícula infinita idealizada, quedan tres cuestiones prácticas por resolver. ¿Cómo tratamos los márgenes de una imagen finita? ¿Cómo ampliamos el campo receptivo de las unidades de las capas más profundas? ¿Cómo combinamos los mapas de características para tomar una sola decisión sobre toda la imagen, como determinar si Wally aparece *en algún lugar* de la escena? Antes de abordar estas cuestiones, en la siguiente sección implementaremos la :eqref:`eq_conv-layer` en código.

<!--en:30ac03ff-->
## Resumen

<!--en:e36b09e5-->
Cuando aplanamos una imagen para convertirla en un vector sin estructura espacial, las capas densas resultan demasiado grandes para su uso práctico. Transformar una imagen de un megapíxel en una cuadrícula oculta del mismo tamaño requiere $10^{12}$ pesos. Dos supuestos naturales sobre las imágenes reducen esa cifra a unos cientos. La *equivarianza a traslaciones* exige que todas las posiciones compartan un mismo núcleo, como demostramos en la cuadrícula infinita, y la *localidad* restringe ese núcleo a una ventana pequeña. La capa resultante calcula la correlación cruzada, que en aprendizaje profundo se conoce universalmente como convolución. Al apilar varios canales de entrada y de salida, una sola capa puede detectar muchos patrones visuales a la vez y el número de parámetros sigue siendo independiente del tamaño de la imagen. Estas ventajas se derivan directamente del sesgo inductivo. Al descartar las aplicaciones arbitrarias que dependen de la posición, la capa convolucional logra una buena generalización en datos con estructura espacial.

<!--en:2294243a-->
## Ejercicios

<!--en:994fc53e-->
1. **Compartición de pesos en un anillo.** Repita el razonamiento de la :numref:`fig_why_conv_weight_sharing` para una señal de cuatro muestras en una cuadrícula periódica. Después de la última muestra viene de nuevo la primera, de modo que al desplazar la señal no se pierde ninguna muestra.
    1. Introduzca en la capa una señal con un único 1. Colóquelo en cada posición por turno y escriba la matriz de pesos de $4 \times 4$ de una capa equivariante a traslaciones. ¿Cuántos pesos libres tiene? Compare ese número con los $2 \cdot 4 - 1 = 7$ desplazamientos que hay cuando las cuatro muestras están rodeadas de ceros.
    1. Imponga la localidad con los desplazamientos $-1$, $0$ y $1$. ¿Qué elementos de la matriz pueden ser distintos de cero? ¿Cuáles de ellos no tienen equivalente en el panel (c) de la figura?

<!--en:21deb4f8-->
2. **Conmutatividad de la convolución.**
    1. Demuestre que la convolución de la :eqref:`eq_2d-conv-discrete` es conmutativa, es decir, que $f * g = g * f$.
    1. Defina la correlación cruzada mediante $(f \star g)(i, j) = \sum_a \sum_b f(i+a, j+b)\, g(a, b)$. Esta es la suma de la :eqref:`eq_conv-layer` con entrada $f$ y núcleo $g$. Exprese $(g \star f)(i, j)$ en función de los valores de $f \star g$ y determine a partir de esa expresión si la correlación cruzada es conmutativa.

<!--en:7773c061-->
3. **Convoluciones para audio.** Los datos de audio suelen representarse como una secuencia unidimensional de muestras.
    1. Deduzca la versión unidimensional de la :eqref:`eq_conv-layer`.
    1. Mencione una tarea de audio para la que resulte adecuada una capa local y equivariante a traslaciones en el tiempo, y otra para la que no lo sea. Justifique cada elección.
    1. Un espectrograma representa una grabación como un array bidimensional cuyos ejes son el tiempo y la frecuencia. La frecuencia se expresa en hercios en una escala lineal. Para cada eje, indique si es razonable suponer la equivarianza a traslaciones y justifique su respuesta según el efecto que tiene sobre el sonido un desplazamiento a lo largo de ese eje. Responda después a la misma pregunta para un eje de frecuencia en escala logarítmica.

<!--en:68319090-->
4. **Equivarianza frente a invariancia.** Un clasificador convolucional calcula los mapas de características $h(\mathsf{X})$ mediante una pila de capas de la forma dada en la :eqref:`eq_conv-layer-channels`, con no linealidades entre ellas. A continuación, calcula la predicción $g(h(\mathsf{X}))$ con un cabezal $g$.
    1. Suponga que la cuadrícula es periódica, de modo que después de la última columna viene de nuevo la primera. Por el razonamiento de la proposición, $h$ es equivariante a traslaciones en esa cuadrícula. Suponga que $g$ calcula la media de cada canal de $h(\mathsf{X})$ sobre todas las posiciones. Use la :eqref:`eq_equivariance_invariance` para demostrar que la predicción es invariante a traslaciones.
    1. Una imagen muestra un solo dígito en una de las nueve celdas de una cuadrícula de $3 \times 3$. La tarea consiste en identificar la celda. Explique por qué el clasificador del primer apartado no puede resolver esta tarea. Describa un cabezal $g$ que la resuelva a partir de los mismos mapas de características $h(\mathsf{X})$.

<!--en:a755c6d5-->
5. **Equivarianza a rotaciones.** ● En la proposición de esta sección dedujimos la compartición de pesos a partir de la equivarianza a traslaciones. Plantee la misma cuestión para las rotaciones. En la cuadrícula infinita de la proposición, sea $R$ el operador que gira una imagen $90^\circ$ alrededor del origen, de modo que $[R\mathbf{X}]_{i,j} = [\mathbf{X}]_{-j,i}$.
    1. Demuestre que la capa convolucional de la :eqref:`eq_conv-layer` satisface $f(R\mathbf{X}) = R f(\mathbf{X})$ para toda imagen $\mathbf{X}$ si y solo si $[\mathbf{K}]_{a,b} = [\mathbf{K}]_{-b,a}$ para todos los desplazamientos $(a, b)$.
    1. Para $\Delta = 1$, ¿cuántos pesos libres tiene un núcleo de este tipo? Demuestre que la respuesta del núcleo en el píxel que se evalúa no cambia al girar la imagen $90^\circ$ alrededor de ese píxel y que, por tanto, el núcleo no puede distinguir un borde vertical de uno horizontal.
    1. En lugar de restringir un solo núcleo, use cuatro canales de salida cuyos núcleos sean copias de un núcleo sin restricciones $\mathbf{K}$, giradas $0^\circ$, $90^\circ$, $180^\circ$ y $270^\circ$, respectivamente. Suponga que los cuatro canales comparten el sesgo. Demuestre que al girar la entrada se gira cada mapa de salida y se permutan cíclicamente los cuatro canales. ¿Qué información conserva esta capa que pierde el núcleo restringido del primer apartado?

<!--en:ad409fba-->
[Discusiones](https://d2l.discourse.group/t/64)

<!--en:23eb38f8-->
De las capas totalmente conectadas a las convoluciones<br>**equivarianza a traslaciones · localidad · compartición de pesos · correlación cruzada · canales**

<!--en:3b89280e-->
::: {.slide title="Por qué las capas densas resultan inviables con imágenes de alta resolución"}

<!--en:c1155a99-->
[El cuello de botella al aumentar la resolución]{.kicker}

<!--en:3a97f384-->
- **Crecimiento cuadrático de las conexiones:** Conectar cada píxel de una imagen de $1000 \times 1000$ en escala de grises a cada unidad de una cuadrícula oculta del mismo tamaño requiere $10^{12}$ pesos (**4 TB**). Con tres canales de entrada y tres de salida en RGB, se necesitan **36 TB**.

<!--en:87917efb-->
- **Incluso las proyecciones estrechas resultan inviables:** Proyectar una imagen RGB de 1 MP sobre solo 300 unidades ocultas requiere $9 \times 10^8$ pesos (**3.6 GB**).

<!--en:a642b4ad-->
- **Causa principal:** Las capas densas asignan un peso distinto a cada par de posiciones de entrada y salida e ignoran la proximidad espacial en 2D.

<!--en:aae17c5f-->
::: {.slide title="La percepción visual se basa en dos simetrías espaciales"}

<!--en:50ccdc3d-->
[La idea de «¿Dónde está Wally?»]{.kicker}

<!--en:5183f8a0-->
Buscar un patrón concreto en una escena llena de distracciones ilustra los dos principios geométricos que rigen las primeras capas de una red de visión.

<!--en:51cf2a23-->
- **Aspecto independiente de la posición:** Wally tiene el mismo aspecto en cualquier lugar, así que basta con comparar una misma plantilla local con cada parche de la escena.

<!--en:fa9adf73-->
- **Equivarianza a traslaciones:** Si se traslada la imagen de entrada, el mapa de respuesta del detector experimenta exactamente el mismo desplazamiento.

<!--en:33378b1f-->
- **Localidad:** Los primeros detectores de características solo necesitan examinar un pequeño entorno de cada píxel. Las capas más profundas combinan esa información para obtener el contexto global.

<!--en:cc3cedc3-->
::: {.slide title="Equivarianza frente a invariancia a traslaciones"}

<!--en:00a942ee-->
[Formalización de las simetrías espaciales]{.kicker}

<!--en:6794dc13-->
- **Operador de traslación $T_v$:** Desplaza la imagen según el vector $v = (v_1, v_2)$, de modo que $[T_v \mathbf{X}]_{i,j} = [\mathbf{X}]_{i-v_1, j-v_2}$.

<!--en:05db6145-->
- **Equivarianza ($f(T_v \mathbf{X}) = T_v f(\mathbf{X})$):** Los mapas de características se desplazan con la entrada y conservan la información sobre *dónde* aparecen los patrones para poder localizarlos.

<!--en:20bc109d-->
- **Invariancia ($f(T_v \mathbf{X}) = f(\mathbf{X})$):** Los clasificadores de imágenes completas aplican pooling a los mapas equivariantes en todas las posiciones, de modo que la etiqueta final no depende del desplazamiento.

<!--en:0a7c2355-->
::: {.slide title="La equivarianza como diagrama conmutativo"}

<!--en:8b462a97-->
[Desplazar y luego filtrar equivale a filtrar y luego desplazar]{.kicker}

<!--en:b2560476-->
Cuando $f$ puntúa cada ventana de $2 \times 2$ según su coincidencia con un parche de $2 \times 2$ de unos, los dos caminos del diagrama producen la misma cuadrícula de salida:

<!--en:a41b1c52-->
**Conmutación del filtro y la traslación:** Desplazar la entrada según $v = (3, 2)$ y aplicar después el filtro $f$ (camino inferior) produce exactamente el mismo mapa de respuesta que aplicar primero $f$ y desplazar después la salida según $v$ (camino derecho).

<!--en:bcda1502-->
::: {.slide title="La idea en 1D: de 64 pesos a 15 y luego a 3"}

<!--en:5df8652b-->
[Estructura de Toeplitz y localidad en 1D]{.kicker}

<!--en:8371d424-->
A partir de una señal 1D de 8 muestras, la capa calcula las activaciones de 8 unidades ocultas ($h_i = u_i + \sum_k W_{i,k} x_k$). Cada restricción geométrica reduce el número de pesos libres de la matriz $\mathbf{W}$ de $8 \times 8$:

<!--en:9fc3fee7-->
- **(a) Capa totalmente conectada (64 pesos):** Cada elemento $W_{i,k}$ es independiente.

<!--en:f27032e2-->
- **(b) Capa equivariante con matriz de Toeplitz (15 pesos):** Al desplazar un impulso unitario de $k$ a $k+1$, la salida se desplaza una fila hacia abajo ($W_{i+1,k+1} = W_{i,k}$). Por tanto, los elementos de $\mathbf{W}$ son constantes a lo largo de cada diagonal $a = k - i \in \{-7,\dots,7\}$.

<!--en:19279bc2-->
- **(c) Capa equivariante y local (3 pesos):** Si cada unidad solo considera las muestras a una distancia máxima de $\Delta = 1$, todos los elementos de las diagonales con $|a| > 1$ valen cero. Cada fila corresponde a una posición del mismo núcleo de 3 pesos.

<!--en:80c82f1a-->
::: {.slide title="Cambio de índices en una capa densa 2D mediante desplazamientos relativos"}

<!--en:b43a1599-->
[De los tensores de pesos 4D a los desplazamientos espaciales]{.kicker}

<!--en:a1a9adfb-->
- **Cambio de variables:** Usar el desplazamiento relativo $(a, b) = (k - i, l - j)$ como nuevo índice y definir $[\mathsf{V}]_{i, j, a, b} = [\mathsf{W}]_{i, j, i+a, j+b}$.

<!--en:7f68aafc-->
- **Aún no se reduce el número de pesos:** El cambio de índices solo recorre $\mathsf{W}$ por sus diagonales espaciales (quedan $10^{12}$ pesos libres hasta que se elimina la dependencia de $(i,j)$).

<!--en:20da5483-->
::: {.slide title="Proposición: compartir los pesos garantiza la equivarianza"}

<!--en:6ad2acb3-->
[Demostración de la suficiencia en la cuadrícula infinita]{.kicker}

<!--en:786a2fa5-->
- **Cuadrícula infinita con relleno de ceros:** Ningún píxel distinto de cero se pierde al cruzar el borde de la imagen durante una traslación.

<!--en:d019a06a-->
- **Suficiencia:** Al imponer $[\mathbf{U}]_{i,j} = u$ y $[\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$, la función $f$ conmuta con toda traslación $T_v$.

<!--en:30b86525-->
::: {.slide title="Demostración del recíproco: la equivarianza exige la compartición de pesos"}

<!--en:a1745b09-->
[Demostración de la necesidad mediante un impulso unitario]{.kicker}

<!--en:f574c4a1-->
- **1. Sesgo constante:** $T_v \mathbf{0} = \mathbf{0} \implies \mathbf{U} = T_v \mathbf{U}$, por lo que $[\mathbf{U}]_{i,j} = u$.

<!--en:46b9cb0b-->
- **2. Respuesta al impulso:** Para una entrada con un único $1$ en $(k,l)$, se comparan las respuestas antes y después de la traslación $v = (i,j)$. Al tomar los índices del impulso como desplazamientos relativos, la equivarianza exige que $[\mathsf{V}]_{i,j,a,b} = [\mathsf{W}]_{0,0,a,b} \equiv [\mathbf{K}]_{a,b}$.

<!--en:15bdabe2-->
- **Teorema de equivarianza:** Una capa afín conmuta con las traslaciones $\iff$ todas las posiciones comparten un núcleo $\mathbf{K}$ y un sesgo escalar $u$ ($10^{12} \to 4 \times 10^6$ pesos).

<!--en:f2e54e5e-->
::: {.slide title="La capa convolucional como resultado de imponer la localidad"}

<!--en:531bb03c-->
[Eliminación de los desplazamientos fuera de una ventana de $(2\Delta+1) \times (2\Delta+1)$]{.kicker}

<!--en:962baced-->
- **Ventana local $|a|, |b| \le \Delta$:** Los pesos de los desplazamientos lejanos se fijan en cero, de modo que cada unidad solo examina un entorno de $(2\Delta+1) \times (2\Delta+1)$.

<!--en:c8865c5f-->
- **Reducción de 11 órdenes de magnitud:** Para $\Delta = 1$ (núcleo de $3 \times 3$), se pasa de $10^{12}$ pesos (**4 TB**) a solo **9 pesos compartidos** (**36 B**).

<!--en:10e6b66f-->
::: {.slide title="Sesgo inductivo: eficiencia muestral frente a capacidad expresiva"}

<!--en:096cde0b-->
[Qué se gana y a qué se renuncia]{.kicker}

<!--en:5902303e-->
- **Eficiencia muestral:** Combinar la información de las $H \times W$ posiciones reduce el riesgo de sobreajuste al aprender estructuras visuales locales equivariantes a traslaciones.

<!--en:35076420-->
- **Limitación de una sola capa:** Con pesos compartidos, la capa no puede distinguir dos parches locales idénticos por su posición absoluta (p. ej., uno que corresponde a un ojo y otro a un orificio nasal).

<!--en:3060526f-->
- **Efecto de la profundidad:** Apilar capas con no linealidades amplía el campo receptivo y permite captar cómo se distribuyen las partes de un objeto completo.

<!--en:17ef3020-->
::: {.slide title="Convolución matemática frente a correlación cruzada"}

<!--en:e31fd85a-->
[Por qué las bibliotecas de aprendizaje profundo omiten el volteo del núcleo]{.kicker}

<!--en:d171eefe-->
- **Convención de signos:** La convolución matemática usa los índices $(i-a, j-b)$ y la correlación cruzada usa $(i+a, j+b)$.

<!--en:1e766698-->
- **Misma clase de hipótesis:** Girar los pesos aprendidos 180° da el núcleo $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$. Por eso los frameworks implementan la correlación cruzada y llaman «capa convolucional» a la capa que la calcula.

<!--en:21c579c9-->
::: {.slide title="De las cuadrículas en escala de grises a los tensores 3D con canales"}

<!--en:b139de3c-->
[Entradas con varios canales y mapas de características]{.kicker}

<!--en:8e9fdf8c-->
Las imágenes reales contienen varios valores por píxel (p. ej., rojo, verde y azul) y las capas ocultas deben detectar en paralelo decenas de patrones visuales distintos.

<!--en:a13814a6-->
- **Tensor de entrada $\mathsf{X} \in \mathbb{R}^{c_\textrm{i} \times H \times W}$:** Asocia un vector de dimensión $c_\textrm{i}$ a cada píxel $(i, j)$ ($c_\textrm{i} = 3$ para RGB).

<!--en:d78a6236-->
- **Limitación de un solo canal:** Un núcleo produce un único mapa de puntuaciones, como el mapa de activación del detector de Wally que se muestra a la derecha.

<!--en:a19d9807-->
- **Tensor de salida $\mathsf{H} \in \mathbb{R}^{c_\textrm{o} \times H \times W}$:** Apila $c_\textrm{o}$ **mapas de características** calculados en paralelo. Cada uno detecta un patrón aprendido distinto (bordes con distintas orientaciones, contrastes de color, texturas).

<!--en:be6bd6b3-->
::: {.slide title="El núcleo de convolución 4D y el número de parámetros"}

<!--en:0a4cbd46-->
[Conexiones entre cada par de canales de entrada y salida con pesos compartidos entre posiciones]{.kicker}

<!--en:e8a33ab5-->
- **Núcleo 4D $\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$:** Número total de parámetros $= c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$.

<!--en:b7d8816e-->
- **Independencia de la resolución:** Una capa de $3 \times 3$ con entrada RGB y 64 canales de salida usa $1{,}792$ parámetros tanto en imágenes de $28 \times 28$ como en imágenes de $4000 \times 4000$.

<!--en:4ea517b7-->
::: {.slide title="Más allá de las imágenes 2D: convoluciones 1D, 2D y 3D"}

<!--en:6e5465b7-->
[El mismo principio de simetría en distintas modalidades]{.kicker}

<!--en:978fc8f2-->
- **Cuadrículas 1D, 2D y 3D:** La equivarianza y la localidad dan lugar a convoluciones 1D en el tiempo $(c_\textrm{i}, T)$, 2D en imágenes $(c_\textrm{i}, H, W)$ y 3D en videos o volúmenes $(c_\textrm{i}, D, H, W)$.

<!--en:773ee4fb-->
- **Límite de la equivarianza:** En un espectrograma con escala lineal en Hz, desplazar todas las frecuencias por igual altera las razones entre las frecuencias de los armónicos. En un eje logarítmico, un cambio de tono que conserva esas razones se representa como una traslación para la convolución 2D. La escala mel aproxima este comportamiento a frecuencias altas.

<!--en:a4a422e7-->
::: {.slide title="Repaso de conceptos: deducción de la convolución y número de parámetros"}

<!--en:26a317d8-->
[Repaso de conceptos]{.kicker}

<!--en:e09e9983-->
Responder a estas tres preguntas a partir de los principios básicos:

<!--en:ee05fe7a-->
1. **Reducción del número de pesos en 28×28:** Una capa densa transforma una imagen de $28 \times 28$ con un solo canal en una cuadrícula de $28 \times 28$. ¿Cuántos pesos tiene? Si se usa relleno con ceros fuera de la imagen y se comparte un peso por cada desplazamiento relativo entre una posición de entrada y una de salida, ¿cuántos pesos libres quedan? ¿Cuántos quedan al restringir además la ventana local a $5 \times 5$ ($\Delta = 2$)?

<!--en:80e529a3-->
2. **Resolución frente a número de parámetros:** Una capa de $3 \times 3$ transforma $c_\textrm{i}=3$ canales de entrada en $c_\textrm{o}=64$ canales de salida. ¿Cuántos parámetros tiene para una imagen de $224 \times 224$? ¿Y para una de $1024 \times 1024$? Comparar con los $200{,}704$ pesos de la primera capa del MLP para Fashion-MNIST ($784 \to 256$).

<!--en:dcfaf507-->
3. **Anillo con condiciones de contorno periódicas:** En un anillo 1D de 4 muestras, el índice 4 equivale al 0. ¿Cuántos pesos libres tiene una matriz equivariante de $4 \times 4$ antes de imponer la localidad?

<!--en:382d96cc-->
**Respuestas:**
(1) La capa densa tiene $784^2 = 614{,}656$ pesos. Con un peso por desplazamiento relativo ($-27 \dots 27$ en cada eje), quedan $55^2 = 3{,}025$ pesos libres. Con una ventana local de $5 \times 5$, quedan $25$ pesos ($+1$ sesgo).
(2) En ambas resoluciones se usan $64 \times 3 \times 9 + 64 = 1{,}792$ parámetros ($< 0.9\%$ del número de pesos de la primera capa del MLP).
(3) Hay exactamente $4$ pesos libres. La matriz es circulante y cada fila se obtiene al desplazar la anterior 1 posición de forma cíclica. En una línea con relleno con ceros hay $2(4)-1 = 7$ pesos libres.

<!--en:ba43a2dd-->
::: {.slide title="Resumen y puntos clave"}

<!--en:ce12e85f-->
[Síntesis de la sección]{.kicker}

<!--en:39e6da9f-->
| Principio o mecanismo | Expresión matemática | Número de parámetros ($c_\textrm{i} \to c_\textrm{o}$, cuadrícula de $H \times W$) | Función en el aprendizaje profundo |

<!--en:f859eddc-->
| **Capa densa en una cuadrícula 2D** | $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$ | $c_\textrm{o} c_\textrm{i} H^2 W^2 + c_\textrm{o} HW$ | Conexiones espaciales arbitrarias, inviables a alta resolución |

<!--en:271fa928-->
| **Equivarianza a traslaciones** | $f(T_v \mathbf{X}) = T_v f(\mathbf{X}) \iff [\mathsf{V}]_{i,j,a,b} = [\mathbf{K}]_{a,b}$ (en la cuadrícula infinita, con un sesgo compartido por canal de salida) | $c_\textrm{o} c_\textrm{i} (2H-1)(2W-1) + c_\textrm{o}$ en la cuadrícula finita con relleno con ceros | Los pesos se comparten entre posiciones para que los mapas de características se desplacen con la entrada |

<!--en:33d2f4b2-->
| **Localidad ($\|a\|, \|b\| \le \Delta$)** | $[\mathbf{K}]_{a,b} = 0$ fuera de la ventana de $(2\Delta+1) \times (2\Delta+1)$ | $c_\textrm{o} c_\textrm{i} (2\Delta+1)^2 + c_\textrm{o}$ | Cada unidad se limita a su entorno local y el número de parámetros es independiente de $H, W$ |

<!--en:81a41628-->
| **Correlación cruzada frente a convolución** | $(\mathbf{X} \star \mathbf{K})_{i,j} = (\mathbf{K}' * \mathbf{X})_{i,j}$ | Idéntico | Todos los frameworks usan los índices $(i+a, j+b)$ sin voltear el núcleo |

<!--en:1d647a79-->
**A continuación (§{sec_conv_layer}):** Implementar la correlación cruzada 2D, diseñar a mano un núcleo para detectar bordes y *aprender* a detectar esos mismos bordes mediante descenso de gradiente. Expresar la convolución como una multiplicación de matrices (*im2col*) y analizar cómo crece el campo receptivo al apilar capas.
