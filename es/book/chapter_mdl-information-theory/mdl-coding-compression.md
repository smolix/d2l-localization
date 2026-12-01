<!--en:955d8db8-->
# Códigos, compresión y perplejidad

<!--en:b529caba-->
En la :numref:`sec_mdl-information_theory` interpretamos la entropía y la
entropía cruzada como longitudes medias de palabra código, lo que sugiere
que un modelo que alcanza una pérdida de $x$ bits por símbolo debería poder
comprimir un texto a aproximadamente $x$ bits por símbolo. Sin embargo, solo
comprobamos esa afirmación para una fuente conveniente cuyas sorpresas
resultaban ser números enteros de bits; nunca construimos un código para
ninguna otra distribución. Mientras no construyamos realmente un código así,
la relación entre la pérdida logarítmica y el tamaño de archivo sigue siendo
una analogía. Esta sección cierra esa brecha planteando dos preguntas:
¿podemos construir un código cuya longitud coincida con la pérdida
logarítmica de un modelo? ¿Y cuánto se acercan a ese límite los compresores
prácticos?

<!--en:ba75c91c-->
Los compresores cotidianos ya apuntan hacia la respuesta. Tomemos *The Time
Machine*, la novela de la :numref:`sec_text-sequence`, depurada a 173 428
caracteres sobre un alfabeto de 27 símbolos (las 26 letras minúsculas más el
espacio). El compresor de propósito general `zlib`, que sustituye las
cadenas repetidas por referencias hacia atrás y luego codifica los símbolos
por separado, almacena el texto en $2.84$ bits por carácter. En cambio, un
diminuto modelo de recuento que predice cada carácter a partir de los tres
anteriores y actualiza sus recuentos a medida que lee comprime el mismo
texto a $2.55$ bits por carácter. Una mejor predicción produce un archivo
más corto, y esta sección explica por qué. Una vez que un código convierte
la pérdida logarítmica en tamaño de archivo, una pérdida como los $1.2$ nats
por carácter de la introducción del capítulo se vuelve una tasa de
almacenamiento concreta, y comparar dos modelos resulta tan directo como
comparar las longitudes de los archivos que producen.

<!--en:a6359cbd-->
Avanzaremos hacia ese resultado en cuatro pasos. En primer lugar, nos
preguntamos cuán cortas pueden ser las palabras código cuando el receptor
debe segmentar un flujo binario sin separadores entre símbolos. En segundo
lugar, medimos la penalización de obligar a cada palabra código a usar un
número entero de bits y construimos un código de flujo que evita pagar esa
penalización en cada símbolo. En tercer lugar, pasamos a texto real, donde
cada carácter depende del pasado, para ver cuánto puede acortarse un archivo
y cómo entra en la longitud total el costo de aprender un modelo. Por último,
conectamos estas longitudes de código con la perplejidad, la métrica que
presentan los modelos de lenguaje sobre texto reservado. A lo largo de la
sección trabajamos en bits en lugar de nats porque las palabras código son
cadenas binarias; recordemos que $x$ bits equivalen a $x \ln 2$ nats.

<!--en:6ef38913-->
Además de las importaciones habituales del libro, necesitamos `re` para
preprocesar el texto y `zlib` como compresor de referencia.

<!--en:d5e24735-->
## Códigos de símbolos

<!--en:64cdf60f-->
Comencemos por el problema de comunicación más sencillo. Un emisor observa
un flujo de símbolos extraídos de forma independiente de una distribución
$P$ sobre $k$ resultados posibles y debe transmitirlos como una única cadena
binaria sin separadores entre símbolos, mientras que el receptor debe
recuperar la secuencia original sin ambigüedad.

<!--en:bf141446-->
### Códigos prefijo y la desigualdad de Kraft

<!--en:4691b3f7-->
En un código de símbolos, a cada resultado $i$ se le asigna una cadena
binaria, su *palabra código* (en inglés, codeword), de longitud $\ell_i$.
¿Cómo puede saber el receptor dónde termina una palabra código y dónde
empieza la siguiente sin un delimitador? La garantía más sencilla es que
ninguna palabra código sea prefijo de ninguna otra; un código así se llama
*libre de prefijos* (en inglés, prefix-free) o, simplemente, *código
prefijo*. Los números de teléfono siguen la misma regla: una vez que los
dígitos marcados coinciden con un número válido, ningún número más largo
comienza con esa misma secuencia, de modo que la central sabe de inmediato
que el número está completo. Para cuatro símbolos, el código $0, 10, 110,
111$ es libre de prefijos, y el flujo entrante `110010111` solo puede
segmentarse de una manera, como `110|0|10|111`.

<!--en:5f326970-->
![El código libre de prefijos $0, 10, 110, 111$ representado como un árbol binario. Cada palabra código es el camino desde la raíz hasta una hoja (arista izquierda $0$, arista derecha $1$), y ninguna palabra código atraviesa a otra. Una hoja a profundidad $\ell$ ocupa una fracción $2^{-\ell}$ del árbol; aquí las cuatro hojas agotan todo el presupuesto, $2^{-1} + 2^{-2} + 2^{-3} + 2^{-3} = 1$. Los símbolos $a, b, c, d$ y sus probabilidades pertenecen a la fuente diádica de la sección anterior.](../img/mdl-it-kraft-tree.svg)

<!--en:e86777f8-->
Visualizar un código prefijo como un árbol binario
(:numref:`fig_mdl-kraft-tree`) revela de inmediato la restricción sobre las
longitudes de las palabras código. Una palabra código de longitud $\ell$
termina en una hoja de profundidad $\ell$ y descarta todos sus
descendientes, con lo que ocupa una fracción $2^{-\ell}$ del árbol completo.
Como las distintas palabras código no pueden solaparse, las fracciones que
ocupan deben caber dentro de un único árbol, un presupuesto total de $1$, lo
que encarece las palabras código cortas. Las longitudes $(1, 2, 3, 3)$ de la
figura consumen $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$ y agotan
todo el árbol. En cambio, cuatro palabras código de longitud $1$ exigirían
un presupuesto de $2$, algo imposible porque solo existen dos cadenas
binarias de longitud $1$. Las longitudes $(1, 2, 4)$ consumen
$\tfrac12 + \tfrac14 + \tfrac1{16} = 0.8125$ y caben con holgura, por
ejemplo como $0, 10, 1100$.

<!--en:7f131411-->
El mismo árbol describe también una estrategia para el juego de preguntas de
sí o no de la :numref:`sec_mdl-information_theory`. Cada nodo interno
formula una pregunta binaria, y cada palabra código registra la secuencia de
respuestas que conduce a un símbolo. Si tomamos $0$ para «sí», el código
$0, 10, 110, 111$ pregunta «¿Es el primer símbolo?», luego «¿Es el segundo?»
y después «¿Es el tercero?». En la sección anterior usamos $1$ para «sí» y
obtuvimos la imagen especular, $1, 01, 001, 000$.

<!--en:c86975af-->
**Proposición (desigualdad de Kraft).** *Existe un código binario libre de
prefijos con longitudes de palabra código $\ell_1, \ldots, \ell_k$ si y solo
si*

<!--en:b2696b2c-->
**Demostración.** Asociamos cada palabra código binaria $c$ de longitud
$\ell$ con el intervalo semiabierto $[0.c,\, 0.c + 2^{-\ell})$, formado por
todos los números reales de $[0, 1)$ cuya expansión binaria comienza por
$c$. Por ejemplo, la palabra código $10$ corresponde a
$[0.10_2, 0.11_2) = [\tfrac{1}{2}, \tfrac{3}{4})$, que tiene anchura
$2^{-2}$. En la :numref:`fig_mdl-kraft-tree`, este intervalo representa la
hoja de $b$ junto con todo el subárbol eliminado debajo de ella. Dos
intervalos *diádicos* cualesquiera de este tipo están anidados o son
disjuntos: si $c$ es prefijo de $c'$, todo número que empieza por $c'$
también empieza por $c$, así que los intervalos están anidados; en caso
contrario, $c$ y $c'$ difieren en alguna posición dentro de la longitud más
corta, de modo que ningún número puede empezar por ambos y los intervalos
son disjuntos. Un código libre de prefijos corresponde, por tanto, a
intervalos disjuntos dentro de $[0, 1)$, cuya anchura total
$\sum_i 2^{-\ell_i}$ puede ser como máximo $1$.

<!--en:4f90e716-->
Recíprocamente, supongamos que las longitudes satisfacen la
:eqref:`eq_mdl-kraft`. Las ordenamos de forma no decreciente,
$\ell_1 \leq \cdots \leq \ell_k$, y colocamos intervalos de anchura
$2^{-\ell_i}$ uno junto a otro a partir de $0$. El $i$-ésimo intervalo
empieza en $s_i = \sum_{m < i} 2^{-\ell_m}$ y termina en
$s_i + 2^{-\ell_i} \leq 1$. Como toda longitud anterior cumple
$\ell_m \leq \ell_i$, cada término $2^{-\ell_m}$ de $s_i$ es un múltiplo
entero de $2^{-\ell_i}$ y, en consecuencia, el propio $s_i$ es un múltiplo
entero de $2^{-\ell_i}$. El $i$-ésimo intervalo es, por tanto, el intervalo
diádico de la palabra código dada por los primeros $\ell_i$ dígitos binarios
de $s_i$. Dado que estos intervalos son disjuntos, la primera parte de la
demostración garantiza que ninguna palabra código es prefijo de otra.
$\blacksquare$

<!--en:d699db34-->
Cabe destacar que el presupuesto de Kraft no es un efecto artificial de exigir
códigos libres de prefijos. Un código se denomina *unívocamente
decodificable* si toda concatenación de palabras código se segmenta de una
sola manera, incluso cuando algunas palabras código son prefijos de otras.
McMillan demostró que todo código unívocamente decodificable debe satisfacer
igualmente la :eqref:`eq_mdl-kraft` :cite:`McMillan.1956`
(ejercicio :exref:`ex_mdl-coding-compression-mcmillan`). Así, cualquier
conjunto de longitudes de palabra código alcanzable mediante un código
unívocamente decodificable ya puede alcanzarse con un código prefijo, de
modo que limitar nuestra atención a los códigos prefijo no supone pérdida
alguna.

<!--en:d56e45b1-->
### Longitudes de Shannon y la cota de entropía

<!--en:d4dd8c9a-->
Conocido el presupuesto, podemos preguntarnos qué longitudes de palabra
código minimizan la longitud esperada $\mathbb{E}[\ell] = \sum_i p_i \ell_i$.
Los símbolos frecuentes merecen claramente palabras código más cortas, pero
asignar una palabra código de longitud $1$ consume ya la mitad de todo el
presupuesto de Kraft.

<!--en:dd4cb698-->
Para encontrar el equilibrio ideal, relajemos temporalmente la restricción
de que sean enteras y tratemos las longitudes $\ell_i$ como números reales. Dejar
presupuesto sin gastar nunca ayuda, ya que acortar cualquier palabra código
reduce estrictamente $\mathbb{E}[\ell]$, por lo que el óptimo debe
satisfacer $\sum_i 2^{-\ell_i} = 1$. Por el método de Lagrange para la
optimización con restricciones de igualdad (:numref:`subsec_mdl-lagrange`),
el gradiente de la función objetivo debe ser proporcional al gradiente de la
restricción en el mínimo. La derivada de $\mathbb{E}[\ell]$ respecto a
$\ell_i$ es $p_i$, mientras que la derivada de $\sum_i 2^{-\ell_i}$ es
$-2^{-\ell_i}\ln 2$. De ahí se sigue que $2^{-\ell_i} = c\, p_i$ para una
única constante $c$ común a todos los $i$. Al sumar ambos miembros sobre $i$
resulta $c = 1$, lo que produce las longitudes reales óptimas y la longitud
esperada correspondiente:

<!--en:459e951b-->
La longitud ideal de cada símbolo es su *sorpresa* (en inglés, surprisal)
$\log_2(1/p_i)$, es decir, la autoinformación de la
:numref:`sec_mdl-information_theory` medida en bits, y la longitud esperada
resultante es la entropía binaria $H_2(P)$. Por supuesto, las palabras
código reales deben tener longitudes enteras. Para la fuente diádica
$P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$, las sorpresas $1, 2, 3, 3$
ya son enteras, por lo que el código de la :numref:`fig_mdl-kraft-tree`
alcanza $\mathbb{E}[\ell] = 1.75$ bits $= H_2(P)$ sin desperdicio alguno.
Para $P = (0.6, 0.3, 0.1)$, la primera del par de distribuciones que
empleamos en este capítulo, las sorpresas son $0.74$, $1.74$ y $3.32$ bits.
Al redondear cada una hacia arriba al siguiente entero se obtienen las
*longitudes de Shannon* $1, 2, 4$, el mismo perfil que cabía con holgura en
el árbol binario. Su suma de Kraft es $0.8125$ y su longitud esperada es
$\mathbb{E}[\ell] = 0.6 + 0.6 + 0.4 = 1.6$ bits, frente a $H_2(P) = 1.295$.

<!--en:05aed058-->
Incluso con longitudes enteras elegidas con cuidado, ningún código prefijo
puede bajar de la entropía, y las longitudes de Shannon nunca la superan en
más de un bit. Ambas cotas se deducen de una sola identidad de la
:numref:`sec_mdl-information_theory`, la descomposición de la entropía
cruzada, expresada aquí en bits (donde el subíndice $2$ y el superíndice
$(2)$ denotan logaritmos en base $2$). La pérdida logarítmica esperada de un
modelo $Q$ sobre datos extraídos de $P$ se descompone en la entropía de $P$
y la divergencia de Kullback-Leibler de $P$ a $Q$:

<!--en:ede2f048-->
Aquí, la no negatividad de la divergencia KL es la desigualdad de Gibbs:
ningún modelo puede alcanzar una pérdida logarítmica esperada menor que la
entropía verdadera de la fuente, y la igualdad se cumple solo cuando
$Q = P$. Para nuestro par de distribuciones, $P = (0.6, 0.3, 0.1)$ y
$Q = (0.2, 0.5, 0.3)$, las tres cantidades son $1.867 = 1.295 + 0.571$ bits
(salvo el redondeo en la última cifra decimal).

<!--en:e8739e72-->
**Proposición (la entropía acota la longitud del código).** *Sea $P$ una
distribución con $p_i > 0$ para todo $i$ (los símbolos de probabilidad nula
no necesitan palabra código). Todo código binario libre de prefijos
satisface $\mathbb{E}[\ell] \geq H_2(P)$, con igualdad si y solo si
$p_i = 2^{-\ell_i}$ para todo $i$. Recíprocamente, el* código de Shannon
*con longitudes $\ell_i = \lceil \log_2 (1/p_i) \rceil$ es libre de prefijos
y satisface $\mathbb{E}[\ell] < H_2(P) + 1$.*

<!--en:80da588d-->
**Demostración.** Para la cota inferior, comparamos el código con la
distribución de probabilidad que define implícitamente. Sea
$Z = \sum_i 2^{-\ell_i}$, que satisface $Z \leq 1$ por la desigualdad de
Kraft, y definamos la distribución normalizada $q_i = 2^{-\ell_i}/Z$. Al
despejar $\ell_i$ obtenemos $\ell_i = -\log_2 q_i - \log_2 Z$, y al tomar la
esperanza bajo $P$ resulta

<!--en:d9cab754-->
Ambos términos de exceso son no negativos:
$D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0$ por la desigualdad de Gibbs y
$-\log_2 Z \geq 0$ porque $Z \leq 1$. La igualdad exige que ambos se anulen,
es decir, $Q = P$ y $Z = 1$, o equivalentemente $p_i = 2^{-\ell_i}$ para
todo $i$. Para la cota superior, las longitudes de Shannon cumplen
$2^{-\ell_i} \leq p_i$, de modo que $\sum_i 2^{-\ell_i} \leq \sum_i p_i = 1$;
por tanto, cumplen la condición de Kraft y definen un código prefijo válido.
Como cada función techo añade estrictamente menos de un bit,
$\ell_i < \log_2(1/p_i) + 1$, y al promediar bajo $P$ se obtiene
$\mathbb{E}[\ell] < H_2(P) + 1$. $\blacksquare$

<!--en:48a72520-->
La identidad :eqref:`eq_mdl-code-length-decomp` es aún más informativa que
la cota que establece, pues muestra que un código prefijo solo puede
desperdiciar bits de dos maneras: al llevar implícita una distribución $Q$ distinta
de $P$, o al dejar sin gastar parte de su presupuesto de Kraft ($Z < 1$).
Para la distribución $P$ de nuestro ejemplo, el código de Shannon desperdicia
$1.6 - 1.295 = 0.305$ bits por símbolo, de los cuales solo $0.005$ bits
proceden del desajuste, mientras que $0.300$ bits se deben al presupuesto
sin gastar.

<!--en:0c4d7300-->
En conjunto, las dos partes de la proposición acotan la longitud esperada
óptima de cualquier código de símbolos entre $H_2(P)$ y $H_2(P) + 1$ bits.
Esta es precisamente la cota sobre el número esperado de preguntas de sí o
no anunciada en la :numref:`sec_mdl-information_theory`. El límite inferior
de la entropía se alcanza únicamente cuando todas las probabilidades son
potencias exactas de $\tfrac12$.

<!--en:8ff84aed-->
¿Cuánto de ese costo adicional de un bit puede recuperar un código de
símbolos más ingenioso? El algoritmo de Huffman :cite:`Huffman.1952`
construye un código prefijo óptimo fusionando repetidamente los dos símbolos
menos probables en un único símbolo combinado
(ejercicio :exref:`ex_mdl-coding-compression-huffman`), y es el codificador
de símbolos que emplea `zlib`. Para nuestra distribución $P$, el algoritmo
de Huffman elige las longitudes $1, 2, 2$ y promedia $1.4$ bits, apenas
$0.1$ bits por encima de la entropía, con lo que elimina dos tercios del
desperdicio del código de Shannon. Sin embargo, incluso un código de
símbolos óptimo tropieza con una barrera inevitable: ninguna palabra código
puede ser más corta que $1$ bit, y en una fuente muy asimétrica ese mínimo
de un bit absorbe casi todo el ahorro.

<!--en:2f06cde1-->
Consideremos una fuente que emite `a` con probabilidad $0.9$ y `b` con
probabilidad $0.1$. Su entropía es de $0.47$ bits por símbolo y cada `a`
aporta solo $\log_2(1/0.9) = 0.15$ bits de sorpresa. Aun así, todo código de
símbolos debe gastar al menos un bit entero en cada `a`, más de seis veces
su contenido de información. Si `a` aparece con probabilidad $0.999$, la
entropía cae a $0.011$ bits por símbolo, pero cualquier código de símbolos
sigue gastando $1$ bit. Esa penalización de «$+1$» es el costo de redondear
una vez por símbolo. Codificar bloques de $n$ símbolos a la vez permite
amortizarla: al tratar un bloque de $n$ símbolos como un único símbolo de un
alfabeto mayor, solo se redondea hacia arriba una vez por bloque, lo que
reduce el costo adicional por símbolo por debajo de $1/n$. Incluso codificar
*pares* de símbolos `a`/`b` con el algoritmo de Huffman rebaja de inmediato
la tasa de $1$ bit a $0.645$ bits por símbolo original.

<!--en:aca22a85-->
### Códigos desajustados y entropía cruzada

<!--en:4b029850-->
En la práctica, rara vez conocemos la distribución de datos verdadera $P$;
en su lugar, construimos el código a partir de un modelo $Q$. El código de
Shannon para $Q$ asigna longitudes $\ell_i = \lceil \log_2 (1/q_i) \rceil$,
lo que requiere $q_i > 0$ para todo símbolo que $P$ pueda emitir. Cuando se
aplica este código a datos generados realmente por $P$, su longitud esperada
satisface

<!--en:9583aa69-->
porque $\log_2(1/q_i) \leq \ell_i < \log_2(1/q_i) + 1$ se cumple para todo
símbolo $i$, y promediar bajo $P$ preserva ambas desigualdades. La entropía
cruzada es, por tanto, la longitud esperada de un código diseñado para el
modelo $Q$, salvo un único bit de redondeo, y por la
:eqref:`eq_mdl-ce2-decomp` la divergencia KL es la penalización exacta que
se paga por usar $Q$ en lugar de la distribución verdadera $P$.

<!--en:73c6da0b-->
Comprobemos estas cotas numéricamente. La celda siguiente construye el
código de Shannon para un modelo `q`, evalúa su longitud esperada bajo una
distribución de datos `p` e informa la suma de Kraft junto con la entropía
cruzada. Probamos ambas fuentes de esta sección con códigos coincidentes y
desajustados: la fuente diádica emparejada con un modelo uniforme y nuestra
distribución $P$ emparejada con $Q = (0.2, 0.5, 0.3)$.

<!--en:cafef30b-->
Las dos filas coincidentes reproducen nuestros cálculos a mano: aquí `CE2`
iguala la entropía y las longitudes esperadas son $1.75$ y $1.6$ bits. Las
filas desajustadas revelan el costo de usar un modelo equivocado. Construir
un código de Shannon a partir de $Q$ produce longitudes $3, 1, 2$, lo que
asigna sin querer la palabra código más larga al símbolo más frecuente de
$P$. Sobre datos de $P$, promedia $2.3$ bits por símbolo, de lleno dentro
del intervalo $1.867 \leq 2.3 < 2.867$ predicho por la
:eqref:`eq_mdl-wrong-code-length`. El código uniforme asigna dos bits a cada
símbolo de la fuente diádica; no se redondea nada, de modo que la cota
inferior se cumple con igualdad, y $2.0 = 1.75 + 0.25$ bits se descompone
con exactitud en la entropía más una divergencia KL de $0.25$ bits. Por
último, la columna de Kraft muestra cuánto presupuesto deja sin usar cada
código: nada para la fuente diádica, $0.1875$ para el código de Shannon de
$P$ y $0.125$ para el código construido a partir de $Q$.

<!--en:9a10ed87-->
Observemos una sutileza: la cota :eqref:`eq_mdl-wrong-code-length` se aplica
específicamente al código de Shannon de $Q$, no a cualquier código que pueda
construirse a partir de $Q$. El código de Huffman para $Q$ tiene longitudes
$2, 1, 2$, gasta todo el presupuesto de Kraft y promedia solo
$1.2 + 0.3 + 0.2 = 1.7 < 1.867$ bits sobre datos de $P$. No hay
contradicción: su distribución implícita es $(\tfrac14, \tfrac12, \tfrac14)$
en lugar de $Q$, y esa distribución diádica resulta estar más cerca de $P$.
Como mostró la :eqref:`eq_mdl-code-length-decomp`, el exceso de longitud de
un código depende únicamente de la distribución implícita que define y de su
presupuesto sin gastar; $Q$ solo influye a través de las longitudes de
palabra código que produce.

<!--en:28b96ce2-->
## Códigos de flujo y longitud de descripción

<!--en:7242c1d1-->
Un código de símbolos paga una penalización por redondeo en cada símbolo. A continuación construimos un código que redondea una sola vez por mensaje, lo conectamos directamente con un modelo de lenguaje y analizamos cómo contabilizar el costo de describir el propio modelo.

<!--en:12d7fa0c-->
### Codificación aritmética

<!--en:5949bb80-->
Codificar bloques de símbolos elimina la pérdida por redondeo de cada símbolo, pero choca de frente con una barrera combinatoria: un libro de códigos para bloques de $100$ símbolos binarios requeriría $2^{100}$ elementos, demasiados para almacenarlos. Lo que realmente buscamos es la eficiencia de un código de bloques sin su tabla de consulta: una única palabra código para todo el mensaje, calculada sobre la marcha a partir del propio mensaje. Los códigos de este tipo se denominan *códigos de flujo*, y la *codificación aritmética* :cite:`Rissanen.1976,Witten.Neal.Cleary.1987` es la construcción clásica. En lugar de buscar una palabra código en una tabla, la codificación aritmética representa el mensaje como un subintervalo de $[0, 1)$. La :numref:`fig_mdl-arith-intervals` ilustra la idea con el mensaje de diez símbolos `aaaaaaaaba`, generado por nuestra fuente sesgada con $q(\texttt{a}) = 0.9$ y codificado con el modelo verdadero.

<!--en:2c139e91-->
![Codificación aritmética del mensaje aaaaaaaaba con el modelo $q(\texttt{a}) = 0.9$. (a) Cada símbolo reduce el intervalo actual al subintervalo que le asigna el modelo; tras diez símbolos, la anchura restante es $w = 0.9^9 \cdot 0.1 = 0.0387$, la probabilidad del mensaje. (b) El intervalo final se codifica mediante un intervalo diádico contenido por completo en su interior. Ninguno de los intervalos diádicos de longitud $2^{-5}$ que se solapan con él cabe entero dentro, mientras que el intervalo de longitud $2^{-6}$ comprendido entre $0.390625$ y $0.40625$ sí lo hace. Su dirección binaria 011001 es la palabra código: seis bits para un mensaje cuya sorpresa es de $4.69$ bits.](../img/mdl-it-arith-intervals.svg)

<!--en:cd063fac-->
El codificador mantiene un intervalo actual, inicialmente $[0, 1)$. Para codificar el siguiente símbolo $x_i$, divide el intervalo actual en un subintervalo por cada símbolo posible, con anchuras proporcionales a las probabilidades condicionales del modelo $q(\cdot \mid x_{<i})$, y conserva únicamente el subintervalo correspondiente al símbolo que realmente ocurrió. Cada paso multiplica la anchura del intervalo por la probabilidad del símbolo observado, de modo que, tras procesar $x_1, \ldots, x_n$, el intervalo final tiene anchura

<!--en:b3446d4e-->
que es exactamente la probabilidad que el modelo asigna al mensaje completo. Como los distintos mensajes de longitud $n$ caen en intervalos disjuntos, cualquier punto dentro del intervalo final identifica el mensaje de forma única: un decodificador que ejecuta el mismo modelo comprueba qué subintervalo contiene el número transmitido, emite el símbolo correspondiente y reduce su propio intervalo al unísono. El decodificador también necesita saber cuándo detenerse, ya sea conociendo $n$ de antemano o mediante un símbolo específico de fin de mensaje, aunque aquí dejamos de lado ese costo de encuadre. Solo falta especificar en binario un punto dentro del intervalo final, y los intervalos diádicos de la demostración de Kraft lo resuelven de forma limpia.

<!--en:883afea4-->
Todo intervalo de anchura $w$ contiene con certeza un intervalo diádico de longitud $2^{-\ell}$ en cuanto elegimos $\ell = \lceil \log_2(1/w) \rceil + 1$. ¿Por qué? Porque esta elección garantiza $2^{-\ell} \leq w/2$, de modo que el primer múltiplo de $2^{-\ell}$ mayor o igual que el extremo izquierdo del intervalo cae en su mitad izquierda, y el intervalo diádico de longitud $2^{-\ell}$ que empieza allí no puede sobrepasar el extremo derecho. El panel (b) de la :numref:`fig_mdl-arith-intervals` muestra ambos casos: los intervalos diádicos de longitud $2^{-5}$ sobresalen más allá de los extremos del intervalo final, mientras que uno de longitud $2^{-6}$ cabe por completo dentro. Dado que $\ell < \log_2(1/w) + 2$, la longitud de la palabra código resultante satisface

<!--en:0189a65d-->
es decir, el mensaje se codifica con su sorpresa total bajo el modelo más como máximo dos bits adicionales (para una longitud de mensaje $n$ conocida). Ahora el redondeo ocurre una sola vez para todo el mensaje y no en cada símbolo. Además, las palabras código de distintos mensajes de longitud $n$ identifican intervalos diádicos contenidos en intervalos de mensaje disjuntos, por lo que, según la primera mitad de la demostración de Kraft, forman un código prefijo sobre los mensajes. Por tanto, la cota inferior de la entropía se aplica a mensajes completos igual que a símbolos individuales: sea cual sea el modelo que elijamos, la longitud esperada del código nunca puede ser inferior a la entropía del mensaje.

<!--en:1078c72e-->
Ejecutemos este procedimiento de reducción de intervalos sobre `aaaaaaaaba` y comparemos su longitud con la del código de Shannon símbolo a símbolo. La celda siguiente rastrea el intervalo, extrae la palabra código binaria, verifica que su intervalo diádico cabe dentro del intervalo final e imprime ambos recuentos de bits.

<!--en:ffb39522-->
La anchura final $0.0387$ coincide con el producto $0.9^9 \cdot 0.1$, como cabía esperar. El mensaje tiene $4.69$ bits de sorpresa y la codificación aritmética lo almacena en $6$ bits (`011001`), mientras que el código de Shannon símbolo a símbolo necesita $13$ bits porque gasta un bit entero en cada una de las nueve `a` de bajo costo. Como esta cadena concreta tiene la composición media de la fuente (nueve `a` y una `b`), su sorpresa es igual a $10\, H_2(0.9, 0.1) = 4.69$ bits; un mensaje con dos `b` requeriría más bits.

<!--en:954162c2-->
La reducción directa en punto flotante solo funciona para mensajes cortos. Como la anchura se contrae en un factor $q$ en cada paso, tras un centenar de símbolos los dos extremos resultan indistinguibles dentro de los $53$ bits de mantisa de un número de punto flotante de precisión doble (ejercicio :exref:`ex_mdl-information-theory-exact-arithmetic-coding`). Los codificadores aritméticos prácticos resuelven este problema con aritmética entera de anchura fija y emiten los bits iniciales en cuanto ambos extremos coinciden en ellos, y aplican un cambio de escala al intervalo de trabajo para mantener toda la precisión :cite:`Witten.Neal.Cleary.1987`. Con el cambio de escala, un mensaje puede ser arbitrariamente largo y el costo adicional de dos bits desaparece por símbolo: un texto de $n$ símbolos se almacena en $n$ veces la pérdida logarítmica media del modelo en bits.

<!--en:6df165bd-->
### Un modelo de lenguaje como compresor

<!--en:9fd24f67-->
Nada en la codificación aritmética supone que los símbolos sean independientes. Cualquier modelo condicional $q(\cdot \mid x_{<i})$ puede guiar la reducción del intervalo, siempre que el codificador y el decodificador calculen exactamente las mismas probabilidades del siguiente símbolo bit a bit en precisión finita. Al combinar un modelo de lenguaje autorregresivo con un codificador aritmético, se obtiene un compresor sin pérdidas: dados un tokenizador, un modelo y un codificador compartidos, cualquier documento se comprime hasta su sorpresa total bajo el modelo más como máximo dos bits. (Un formato de archivo práctico añade un pequeño costo adicional de encuadre y, si el propio modelo es fijo de antemano, ambas partes deben disponer ya de él).

<!--en:4008e618-->
El modelo más sencillo que aprende sobre la marcha es un modelo de recuento. Un *modelo adaptativo de orden $m$* predice cada carácter a partir de los $m$ caracteres que lo preceden inmediatamente, su *contexto* $s$, mediante

<!--en:e394b247-->
donde $c(s, x)$ cuenta cuántas veces ha seguido $x$ a $s$ hasta el momento, $c(s) = \sum_x c(s, x)$ es el recuento total del contexto $s$ y $k$ es el tamaño del alfabeto. Sumar $\tfrac12$ a cada recuento garantiza que ningún carácter reciba nunca probabilidad cero (lo que costaría infinitos bits). Un punto esencial es que el modelo actualiza sus recuentos *después* de codificar cada carácter. Como el decodificador aplica las mismas actualizaciones sobre los caracteres que ya recuperó, codificador y decodificador avanzan al unísono y nunca hace falta transmitir parámetros del modelo.

<!--en:2bab3136-->
Probemos este compresor con *The Time Machine*. La primera celda descarga y limpia el texto hasta dejar solo letras minúsculas y espacios, y luego define una función que calcula la longitud del código adaptativo en bits por carácter.

<!--en:aed24899-->
A continuación evaluamos contextos de longitud entre cero y cuatro y los comparamos con `zlib` en su nivel máximo de compresión. Los contextos más largos predicen mejor una vez que sus recuentos se han poblado, pero también tienen muchos más recuentos que aprender; la salida muestra en qué punto se invierte ese compromiso.

<!--en:a03802d4-->
Añadir contexto reduce la longitud del código de $4.08$ bits por carácter sin contexto a $2.55$ bits por carácter con tres caracteres de contexto, superando los $2.84$ de `zlib`. Sin embargo, añadir un cuarto carácter revierte la ganancia: el modelo de orden $4$ vuelve a subir a $2.78$ bits por carácter. La mayoría de sus $27^4 \approx 530{,}000$ contextos posibles aparecen con una frecuencia demasiado baja en la novela como para que el modelo aprenda sus probabilidades del siguiente carácter, y cada bit adicional gastado durante el calentamiento de esos recuentos va a parar directamente al archivo.

<!--en:3ac9df46-->
En cambio, sin contexto alguno hay muy poco que aprender. La primera línea de la salida indica la entropía de las frecuencias empíricas de las letras en la novela, $4.078$ bits por carácter, que es la tasa que lograría un codificador sin contexto si conociera esas frecuencias de antemano. El modelo de orden $0$ parte desde cero, y la última línea mide el costo exacto de aprenderlas: apenas $0.0011$ bits por carácter, o $183$ bits en todo el libro. Aprender $26$ frecuencias de letras es barato; aprender medio millón de contextos, no. (Volveremos sobre las columnas de nats y perplejidad en la :numref:`subsec_mdl-perplexity`).

<!--en:a0cf9fba-->
Un modelo adaptativo evita enviar parámetros, a costa de predecir mal al principio del archivo mientras aprende. Un modelo preentrenado adopta el compromiso opuesto: comprime bien cada archivo desde el primer byte, siempre que sus pesos ya se hayan compartido una vez. :citet:`Deletang.Ruoss.Duquenne.ea.2023` demuestran este compromiso con un modelo de lenguaje de 70 000 millones de parámetros. Al alimentar un codificador aritmético con sus probabilidades del siguiente token, se comprimen parches de imagen de ImageNet hasta el $43.4\%$ de su tamaño original (frente al $58.5\%$ de PNG) y audio de LibriSpeech hasta el $16.4\%$ (frente al $30.3\%$ de FLAC). Esas cifras excluyen el propio modelo: a dos bytes por parámetro, los pesos ocupan $140$ GB frente a $1$ GB por cada conjunto de datos, y una vez que se contabiliza el tamaño del modelo deja de superar a los códecs estándar.

<!--en:ee707b01-->
### Longitud mínima de descripción

<!--en:a2db1bd7-->
En nuestro experimento con *The Time Machine*, cada modelo adaptativo pagó por aprender sus recuentos sobre la marcha. Si eliminamos ese cargo, la ordenación se invierte por completo: si primero recopilamos los recuentos de toda la novela y luego evaluamos la misma novela con esos recuentos, el orden $4$ supera al orden $3$, el orden $5$ supera al orden $4$, y así sucesivamente, porque una tabla de consulta más grande puede memorizar el texto (ejercicio :exref:`ex_mdl-information-theory-adaptive-compression`). Juzgado únicamente por lo bien que se ajusta a los datos a posteriori, un modelo más rico nunca pierde. Sin embargo, a un receptor que no posea ya el modelo hay que enviarle primero su descripción. El principio de *longitud mínima de descripción* (en inglés, minimum description length, MDL) resuelve este problema al elegir el modelo $\mathcal{M}$ que minimiza la longitud total del código del modelo y los datos juntos:

<!--en:024a6e2e-->
donde $L(\mathcal{M})$ es el número de bits necesarios para especificar el modelo y $L(\mathcal{D}\mid\mathcal{M})$ es la pérdida logarítmica de los datos $\mathcal{D}$ bajo ese modelo, es decir, la longitud de su código en bits según las subsecciones anteriores. Con MDL, solo se prefiere un modelo más elaborado si ahorra más bits en los datos de lo que cuesta describirlo. En este sentido, MDL es la navaja de Occam cuantificada en bits. Además, cuando la descripción del modelo proviene de una distribución a priori mediante $L(\mathcal{M}) = -\log_2 P(\mathcal{M})$, minimizar la suma equivale a minimizar menos el logaritmo de la distribución a priori menos la log-verosimilitud, por lo que MDL coincide con la estimación de máximo a posteriori (:numref:`subsec_mdl-map`).

<!--en:766e626a-->
Un sencillo ejemplo de lanzamiento de moneda concreta ambos términos. Supongamos que $n = 1{,}000$ lanzamientos producen $600$ caras. La hipótesis de moneda equilibrada $\mathcal{M}_0$ no tiene parámetros que transmitir y codifica cada lanzamiento en $1$ bit, lo que da $L(\mathcal{D} \mid \mathcal{M}_0) = 1{,}000$ bits. La hipótesis de moneda sesgada $\mathcal{M}_1$ debe transmitir primero su sesgo $\theta$, lo que exige elegir una precisión finita. Como la proporción muestral de caras en $n$ lanzamientos fluctúa en la escala de $1/\sqrt{n}$, enviar dígitos de $\theta$ más finos que $1/\sqrt{n}$ desperdicia bits en describir ruido de muestreo (ejercicio :exref:`ex_mdl-information-theory-two-part-coin`). Una cuadrícula con espaciado $1/\sqrt{n}$ en $(0, 1)$ tiene $\sqrt{n}$ puntos, por lo que indicar el punto más cercano de la cuadrícula cuesta $L(\mathcal{M}_1) = \log_2 \sqrt{n} = \tfrac12 \log_2 1{,}000 \approx 5$ bits. Dado $\theta$, los datos ocupan $L(\mathcal{D} \mid \mathcal{M}_1) \approx 1{,}000\, H_2(0.6, 0.4) = 971$ bits, con un total de $976 < 1{,}000$ bits. Por tanto, MDL selecciona la moneda sesgada: gastar $5$ bits en el parámetro ahorra $29$ bits en los datos. Si solo hubiéramos observado $520$ caras, el ahorro en los datos habría sido de apenas $1.2$ bits, menos que el costo de $5$ bits del parámetro, y MDL mantendría la moneda equilibrada. Cobrar $\tfrac12 \log_2 n$ bits por cada parámetro real de esta manera se conoce como el *criterio de información bayesiano*.

<!--en:62628466-->
De hecho, nuestro experimento con *The Time Machine* ya aplicaba MDL. La longitud de un código adaptativo es una descripción completa válida de los datos, en la que el costo de aprender el modelo queda integrado directamente en el flujo de bits. Para el modelo de orden $0$, ese costo de aprendizaje es minúsculo: cobrar $\tfrac12 \log_2 n \approx 8.7$ bits por cada una de las $26$ frecuencias libres de letras predice unos $226$ bits, una cifra razonablemente cercana a los $183$ bits que observamos en realidad (el criterio conserva solo el término asintótico dominante). Para el modelo de orden $4$, aprender una distribución distinta para cada contexto observado costó más bits de los que ahorró el cuarto carácter de contexto, de modo que la longitud del código adaptativo favoreció automáticamente el orden $3$.

<!--en:df77b7eb-->
Observemos que un simple recuento ingenuo de parámetros habría errado por completo aquí. El modelo de orden $4$ tiene formalmente $27^4 \cdot 26 \approx 14$ millones de frecuencias libres; a $8.7$ bits cada una, el criterio de información bayesiano impondría una penalización de $120$ millones de bits a una novela que solo ocupa $1.4$ millones de bits sin comprimir a ocho bits por carácter. La asintótica basada en el número de parámetros supone muchos más datos que parámetros. En realidad, la mayoría de esos contextos de cuatro caracteres nunca aparecen y el código adaptativo no cobra nada por ellos. Siempre que un modelo tiene más parámetros que datos, incluidas las redes neuronales modernas, la longitud del código adaptativo es la longitud de descripción que sigue teniendo sentido.

<!--en:10ecbb25-->
## Tasa de entropía y secuencias típicas

<!--en:f8fc4d86-->
Hasta ahora hemos partido de un modelo dado y medido la longitud de su
código. Ahora invertimos la pregunta: para una fuente con memoria, ¿cuán
corto puede ser el código del *mejor modelo posible*?

<!--en:07d8aed1-->
### La tasa de entropía

<!--en:b2290da5-->
Para símbolos independientes, el límite inferior fundamental de compresión
es la entropía de un solo símbolo. Sin embargo, el texto real está lleno de
dependencias: después de `q` viene `u`, y después de `th` aparece `e` o `a`
con mucha mayor frecuencia que `z`. Para analizar fuentes con memoria,
supongamos que la secuencia $X_1, X_2, \ldots$ es *estacionaria*, es decir,
que la distribución conjunta de cualquier bloque de símbolos no cambia al
desplazarse en el tiempo.

<!--en:3470695a-->
Partimos de las entropías conjunta y condicional introducidas en la
:numref:`subsec_mdl-joint-conditional-entropy`. En el resto de esta sección,
$H$ denota la entropía en bits para variables aleatorias, mientras que
$H_2(p_1, \ldots, p_k)$ sigue denotando la entropía binaria de un vector de
probabilidades explícito. La entropía conjunta $H(X_1, \ldots, X_n)$ trata
un bloque completo de $n$ símbolos como una única variable aleatoria,
mientras que la entropía condicional
$H(X_n \mid X_{<n}) = \mathbb{E}\big[-\log_2 p(X_n \mid X_{<n})\big]$
mide la pérdida logarítmica esperada del mejor predictor posible del
siguiente símbolo, a saber, la propia fuente verdadera. Al aplicar
repetidamente la regla de la cadena $H(X, Y) = H(X) + H(Y \mid X)$, la
entropía del bloque se descompone en una suma de entropías condicionales,
$H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$. La *tasa de
entropía* de la fuente es el límite de la entropía condicional o, de manera
equivalente, el límite de la entropía por símbolo de bloques largos:

<!--en:26d85e27-->
Como la entropía del bloque es la suma de $n$ entropías condicionales, la
primera expresión es el promedio acumulado de los términos cuyo límite
aparece en la segunda. Para cualquier fuente estacionaria, ambos límites
existen y coinciden, y $\tfrac1n H(X_1, \ldots, X_n)$ decrece de forma
monótona hacia $H_{\textrm{rate}}$ :cite:`Cover.Thomas.1999`, resultados que
damos por sentados. La intuición es directa: condicionar nunca aumenta la
entropía (:numref:`sec_mdl-information_theory`), de modo que cada símbolo
adicional de contexto solo puede reducir la incertidumbre sobre el siguiente
símbolo, y el promedio acumulado de una sucesión no creciente es también no
creciente. Cuando los símbolos son independientes e idénticamente
distribuidos, ambos límites se reducen de inmediato a $H(X_1)$.

<!--en:110a8af0-->
Una cadena de Markov de dos estados muestra cuánto reduce la memoria este
límite inferior. Supongamos que la cadena emite `a` o `b`, permanece en el
símbolo actual con probabilidad $0.9$ y cambia con probabilidad $0.1$. Por
simetría, ambos símbolos aparecen con igual frecuencia, por lo que un
símbolo aislado tiene entropía $H(X_1) = 1$ bit. Sin embargo, dado el
símbolo anterior, el siguiente se comporta como una moneda sesgada con
probabilidad $0.1$ de cambiar, de modo que
$H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.47$ bits, y mirar más atrás no
aporta nueva información. La memoria por sí sola reduce el límite inferior
fundamental de $1$ bit por símbolo a $0.47$ (el ejercicio
:exref:`ex_mdl-coding-compression-markov-entropy-rate` analiza la cadena
general asimétrica de dos estados).

<!--en:40b24564-->
Para cualquier fuente estacionaria, ningún código unívocamente decodificable
puede promediar menos de $H_{\textrm{rate}}$ bits por símbolo. En efecto,
cualquier código para bloques de $n$ símbolos es un código de símbolos sobre
el alfabeto de bloques de $n$ símbolos; por la cota de entropía (extendida a
códigos unívocamente decodificables mediante el teorema de McMillan), debe
emplear al menos $H(X_1, \ldots, X_n)$ bits por bloque, y la monotonía
garantiza que $H(X_1, \ldots, X_n) \geq n H_{\textrm{rate}}$.

<!--en:43464c11-->
Igual de importante es que este límite inferior es alcanzable. Un
codificador aritmético guiado por las probabilidades condicionales
verdaderas de la fuente emplea estrictamente menos que la sorpresa del
mensaje más dos bits, según la :eqref:`eq_mdl-arith-bound`. Como la sorpresa
esperada de un bloque de $n$ símbolos bajo su propia distribución es
$H(X_1, \ldots, X_n)$, el codificador promedia menos de
$\tfrac1n H(X_1, \ldots, X_n) + \tfrac2n$ bits por símbolo, magnitud que
converge a $H_{\textrm{rate}}$ cuando $n$ crece.

<!--en:185fc9ad-->
En un experimento clásico, Shannon pidió a varias personas que adivinaran la
siguiente letra de un texto impreso en inglés y concluyó que su tasa de
entropía se sitúa aproximadamente entre $0.6$ y $1.3$ bits por carácter
:cite:`Shannon.1951`, muy por debajo de los $\log_2 27 = 4.75$ bits
necesarios para letras y espacios elegidos de forma uniforme al azar.
Observemos que cualquier compresor funcional establece una cota *superior*
para la tasa de entropía: los $2.55$ bits por carácter del modelo de recuento
de orden $3$ constituyen una de esas cotas superiores, mientras que ningún
compresor puede demostrar una cota inferior. Volviendo a la introducción del
capítulo, un modelo de lenguaje con una pérdida de $1.2$ nats por carácter
alcanza $1.73$ bits por carácter, muy por debajo de los $2.55$ del modelo de
recuento, aunque todavía por encima del extremo superior del intervalo de
Shannon.

<!--en:15c6674d-->
Las mejores cotas superiores actuales provienen de los modelos de lenguaje
de gran tamaño. Al guiar un codificador aritmético, el modelo de
:citet:`Deletang.Ruoss.Duquenne.ea.2023` comprime texto de Wikipedia a menos
de un bit por byte, dentro del intervalo de Shannon. Conviene tener
presentes tres salvedades antes de interpretar este valor como la tasa de
entropía del inglés: no se contabiliza el tamaño del modelo, parte del texto
de prueba puede haberse visto durante el entrenamiento y un byte de marcado
de Wikipedia no es un símbolo del alfabeto de $27$ letras de Shannon. Nadie
sabe en qué punto por debajo de estas cotas se encuentra la verdadera tasa.

<!--en:58e85772-->
### Secuencias típicas

<!--en:294b934f-->
Hasta ahora hemos acotado las longitudes de código *promedio*. ¿Cómo es un
único mensaje largo y cuántos mensajes probables existen realmente?
Responder a esto ilumina la entropía desde un segundo ángulo, como un
exponente que cuenta el conjunto de mensajes probables. Nada en el resto de
la sección depende de esta subsección, por lo que puede omitirla en una
primera lectura. Para trabajar con cifras concretas, consideremos símbolos
binarios independientes que toman el valor $1$ con probabilidad $0.3$, en
mensajes de longitud $n = 200$.

<!--en:20a6fea0-->
El mensaje más probable es el formado solo por ceros, con probabilidad
$0.7^{200} = 2^{-103}$. Un mensaje con $60$ unos (el recuento esperado)
tiene probabilidad $0.3^{60}\, 0.7^{140} = 2^{-176.3}$, que es igual a
$2^{-nH}$ con $H = H_2(0.3, 0.7) = 0.881$ bits; existen
$\binom{200}{60} = 2^{172.2}$ mensajes de este tipo. Por otro lado, el
número total de cadenas alcanza su máximo en $100$ unos, con $2^{195.9}$
cadenas, pero cada una tiene probabilidad $2^{-225}$, de modo que todas
juntas concentran solo $2^{-29}$ de la masa de probabilidad total. La
mayoría de los mensajes son improbables, y el mensaje más probable no es
representativo.

<!--en:63c5375f-->
Escribamos $x_{1:n}$ para denotar la secuencia $x_1, \ldots, x_n$. Como los
símbolos son independientes, la sorpresa por símbolo es una media muestral
de variables aleatorias i.i.d., cada una con esperanza $H = H_2(P)$. Por la
ley de los grandes números, esa media muestral converge en probabilidad a su
esperanza:

<!--en:eae91cc4-->
Por tanto, para cualquier tolerancia fija $\delta > 0$, un mensaje largo
tiene una sorpresa a una distancia menor que $n\delta$ de $nH$ bits con una
probabilidad que tiende a uno. Este fenómeno es la *propiedad de
equipartición asintótica* (en inglés, asymptotic equipartition property,
AEP), y los mensajes que reúne forman el *conjunto típico* con tolerancia
$\delta$:

<!--en:0b29f1d0-->
**Proposición (AEP).** *Sean $X_1, \ldots, X_n$ realizaciones aleatorias
independientes de una distribución $P$ sobre un alfabeto finito con entropía
binaria $H$, y sea $\delta > 0$. Entonces: (i) $P(A_\delta) \to 1$ cuando
$n \to \infty$; (ii) todo $x_{1:n} \in A_\delta$ satisface
$2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$; y (iii)
$|A_\delta| \leq 2^{n(H+\delta)}$, mientras que
$|A_\delta| \geq (1-\eta)\,2^{n(H-\delta)}$ siempre que
$P(A_\delta) \geq 1-\eta$.*

<!--en:ab5df52d-->
**Demostración.** El apartado (i) es inmediato a partir de la
:eqref:`eq_mdl-aep`, y el apartado (ii) se obtiene al exponenciar la
desigualdad que define $A_\delta$. Para el apartado (iii), al sumar las
cotas de (ii) sobre todos los elementos de $A_\delta$ se obtiene
$1 \geq P(A_\delta) > |A_\delta|\, 2^{-n(H+\delta)}$ y
$1 - \eta \leq P(A_\delta) < |A_\delta|\, 2^{-n(H-\delta)}$, de donde se
deducen directamente ambas cotas de tamaño. $\blacksquare$

<!--en:59f217fc-->
En la escala exponencial, por tanto, casi toda la masa de probabilidad se
concentra en aproximadamente $2^{nH}$ secuencias típicas, cada una con
probabilidad cercana a $2^{-nH}$. Conviene recordar que ese
«aproximadamente» oculta un factor de $2^{\pm n\delta}$, que resulta
considerable en longitudes finitas: para $n = 200$ y $\delta = 0.1$, ese
margen es de $2^{20}$.

<!--en:76eec4c5-->
La AEP conduce directamente al teorema de codificación de fuente de Shannon
:cite:`Shannon.1948,Cover.Thomas.1999`. Para comprimir, asignamos a cada
secuencia de $A_\delta$ un índice de longitud fija de
$\lceil n(H+\delta) \rceil$ bits y declaramos un fallo ante cualquier
mensaje atípico. El número de bits empleados por símbolo de la fuente se
denomina *tasa* del código; aquí la tasa es $H + \delta$ (salvo redondeo),
y la probabilidad de fallo cumple $P(A_\delta^c) \to 0$. Como $\delta > 0$
puede hacerse arbitrariamente pequeño, toda tasa superior a $H$ es
alcanzable. (Añadir al inicio un único bit indicador y recurrir a una copia
sin comprimir para los mensajes atípicos hace que el código sea
estrictamente sin pérdidas con la misma tasa asintótica). Recíprocamente,
cualquier código de longitud fija de tasa $R < H$ tiene solo $2^{nR}$
palabras código, por lo que puede representar un conjunto $B$ de como máximo
$2^{nR}$ mensajes. Al elegir $\delta < H - R$, obtenemos

<!--en:49e4c855-->
Así, todo código de longitud fija que opere a una tasa inferior a $H$ falla
con una probabilidad que tiende a uno. El mismo teorema se cumple para
fuentes estacionarias ergódicas con $H_{\textrm{rate}}$ en lugar de $H$, una
generalización que aceptamos sin demostración :cite:`Cover.Thomas.1999`.

<!--en:e4a77ede-->
Para esta fuente de Bernoulli podemos contar el conjunto típico *de forma
exacta*, ya que todos los mensajes con el mismo número $j$ de unos comparten
la misma probabilidad. La celda siguiente agrupa todas las $2^{200}$ cadenas
binarias según $j$, suma los recuentos y las probabilidades de los grupos
que cumplen la condición de tipicidad con $\delta = 0.1$, y compara el
tamaño resultante con el valor de referencia $2^{nH} = 2^{176.3}$.

<!--en:09a50fc0-->
Las $2^{188.8}$ cadenas típicas, las que contienen entre $44$ y $76$ unos,
representan solo una de cada $2^{11}$ cadenas binarias, pero en conjunto
concentran una probabilidad de $0.989$. Su recuento supera a $2^{nH}$ en un
factor de varios miles porque $\delta = 0.1$ admite cadenas con hasta $76$
unos, que son mucho más numerosas que las cercanas a $60$; aun así, el
tamaño se mantiene holgadamente dentro de las cotas de la proposición,
$0.989 \cdot 2^{156.3}$ y $2^{196.3}$. Representemos tanto la probabilidad
como la fracción de cadenas en función de $j$ para ver con qué claridad se
separan.

<!--en:9416aadf-->
Las dos curvas alcanzan su máximo muy separadas. La masa de probabilidad
alcanza su pico en $j = 60$, donde las cadenas representan solo una fracción
de $2^{-28}$ de todas las posibilidades; el recuento de cadenas alcanza su
máximo en $j = 100$, donde su probabilidad combinada es apenas $2^{-29}$. La
cadena más probable ($j = 0$, todo ceros) tiene probabilidad $2^{-103}$ y
queda completamente fuera de la gráfica. Las secuencias típicas no son ni
las cadenas más probables ni las más numerosas: se sitúan en la estrecha
banda donde el producto del recuento por la probabilidad individual es
mayor.

<!--en:d41f6833-->
El conjunto típico es una herramienta poderosa para las demostraciones,
aunque resulta un codificador poco práctico. Indexarlo directamente cuesta
$189$ bits por cada cadena típica, $13$ bits por encima de $nH = 176.3$, y
falla aproximadamente en uno de cada cien mensajes. En cambio, la
codificación aritmética con el modelo verdadero es estrictamente sin
pérdidas y promedia menos de $nH + 2 = 178.3$ bits según la
:eqref:`eq_mdl-arith-bound`. Lo que aporta el conjunto típico es intuición
geométrica: un mensaje largo refleja casi seguramente la composición
verdadera de la fuente, y aproximadamente $2^{nH}$ mensajes comparten esa
composición.

<!--en:3d4f72a2-->
## Perplejidad

<!--en:afae362e-->
En la práctica, el rendimiento de los modelos de lenguaje rara vez se
expresa como un tamaño de archivo. En su lugar, se informa de un único
número sobre texto reservado para evaluación, la *perplejidad*, que es la
longitud del código de esta sección expresada en otra unidad.

<!--en:85ed9a5a-->
### La perplejidad como factor de ramificación

<!--en:a9e52b6f-->
Dado un texto de $n$ tokens y un modelo que asigna las probabilidades del
token siguiente $q(\cdot \mid x_{<i})$, la pérdida logarítmica media por
token en nats y su exponencial, la *perplejidad*
:cite:`Jelinek.Mercer.Bahl.ea.1977`, se definen como

<!--en:74789041-->
Escrita sin argumentos de distribución, $\textrm{CE}$ denota la pérdida
empírica del modelo en este texto concreto; su esperanza sobre textos
extraídos de la fuente es la entropía cruzada entre la fuente y el modelo.
La segunda expresión muestra que la perplejidad es la inversa de la media
geométrica de las probabilidades asignadas a los tokens observados. Como se
introdujo en la :numref:`subsec_perplexity`, la perplejidad admite una
interpretación inmediata como un *factor de ramificación efectivo* (en
inglés, effective branching factor): un modelo que reparte su probabilidad
de manera uniforme entre $k$ tokens en cada paso tiene perplejidad $k$,
mientras que un predictor perfecto en una secuencia determinista tiene
perplejidad $1$.

<!--en:360635d7-->
Los resultados con *The Time Machine* de la :numref:`subsec_mdl-lm-compressor`
ilustran esto en texto por caracteres. Un modelo completamente desinformado
elegiría de forma uniforme entre los $27$ símbolos, lo que da una
perplejidad de $27$. Aprender solo las frecuencias de las letras reduce la
perplejidad a $16.91$ (aproximadamente $17$ opciones equiprobables por
carácter), y usar tres caracteres de contexto la baja hasta $5.84$: en
promedio, la incertidumbre del modelo sobre el siguiente carácter es similar
a la que produce el lanzamiento de un dado de seis caras. Observemos que el
código calculó la perplejidad como $2$ elevado a los bits por carácter,
mientras que la :eqref:`eq_mdl-perplexity-def` emplea $e$ elevado a los nats
por carácter; ambas expresiones dan el mismo número porque
$\textrm{PPL} = b^{\textrm{CE}_b}$ para cualquier base de logaritmo $b$
(ejercicio :exref:`ex_mdl-information-theory-show-that-perplexity-does`).

<!--en:fd31f853-->
### El límite inferior de la perplejidad

<!--en:8315cbe8-->
Así como la longitud del código no puede bajar de la tasa de entropía, la
perplejidad tiene un límite inferior fundamental: para una fuente
estacionaria, la perplejidad esperada es al menos $2^{H_{\textrm{rate}}}$.
Como $\textrm{CE}$ se mide en nats mientras que $H_{\textrm{rate}}$ en la
:eqref:`eq_mdl-entropy_rate` se mide en bits, un factor de $\ln 2$ permite
convertir entre ambas unidades.

<!--en:d2952965-->
**Proposición (límite inferior de la perplejidad).** *Sean
$X_1, \ldots, X_n$ muestras extraídas de una fuente estacionaria, sea $q$
cualquier modelo y sean $\textrm{CE}$ y $\textrm{PPL}$ la pérdida empírica y
la perplejidad de la :eqref:`eq_mdl-perplexity-def` para este texto bajo
$q$. Entonces*

<!--en:66160501-->
**Demostración.** Fijemos cualquier prefijo $x_{<i}$. La pérdida esperada
del modelo para el token siguiente dado $x_{<i}$ es la entropía cruzada
entre la distribución condicional verdadera $p(\cdot \mid x_{<i})$ y
$q(\cdot \mid x_{<i})$, que por la desigualdad de Gibbs es al menos igual a
la entropía condicional de la fuente. Al promediar sobre los prefijos se
obtiene
$\mathbb{E}[-\log q(X_i \mid X_{<i})] \geq \mathbb{E}[-\log p(X_i \mid
X_{<i})]$. Como la log-probabilidad de una secuencia se descompone en
$\log p(x_{1:n}) = \sum_i \log p(x_i \mid x_{<i})$, al sumar sobre $i$ y
dividir entre $n$ resulta
$\mathbb{E}[\textrm{CE}] \geq \tfrac{\ln 2}{n} H(X_1, \ldots, X_n) \geq
H_{\textrm{rate}} \ln 2$, donde la segunda desigualdad se sigue del
decrecimiento monótono de la entropía de bloque por símbolo. Por último,
como $e^x$ es convexa, la desigualdad de Jensen da
$\mathbb{E}[e^{\textrm{CE}}] \geq e^{\mathbb{E}[\textrm{CE}]}
\geq 2^{H_{\textrm{rate}}}$. $\blacksquare$

<!--en:57618e65-->
En resumen, ningún modelo puede mostrarse menos perplejo en promedio de lo
que permite la aleatoriedad intrínseca de la fuente. Para hacernos una idea
de la escala, supongamos que un texto tiene una tasa de entropía de un bit
por carácter, un valor dentro del intervalo estimado por Shannon para el
inglés. En ese caso, ningún modelo por caracteres podría bajar de una
perplejidad esperada de $2$ (equivalente al lanzamiento de una moneda
equilibrada por letra), y el $5.84$ del modelo de recuento de orden $3$
quedaría muy por encima de ese límite inferior. Para el texto real, el
límite inferior es tan incierto como la propia tasa de entropía, que solo
conocemos mediante cotas superiores.

<!--en:278754d0-->
Observemos con atención que la proposición acota una *esperanza*; la
perplejidad de un único texto corto puede quedar fácilmente por debajo de
ese límite inferior. Consideremos de nuevo la fuente que emite `a` con
probabilidad $0.9$, cuyo límite inferior es $2^H = 1.38$. Incluso bajo el
modelo verdadero, una cadena de diez símbolos obtiene una perplejidad
inferior a $1.38$ siempre que no contenga ninguna `b`, lo que ocurre con
probabilidad $0.9^{10} = 35\%$. Incluso en un texto largo de esta fuente, la
perplejidad cae por debajo de $2^H$ casi la mitad de las veces, aunque por
un margen que desaparece a medida que crece la longitud. De forma más
general, para una fuente ergódica evaluada con el modelo verdadero, la
perplejidad de un único texto largo converge a $2^{H_{\textrm{rate}}}$
cuando $n \to \infty$, un hecho que damos por sentado.

<!--en:9b221863-->
### Perplejidad entre distintos tokenizadores

<!--en:d878f4b9-->
Como la perplejidad se promedia por token, su valor depende directamente del
tokenizador, de modo que dos modelos solo se pueden comparar mediante la
perplejidad en bruto cuando comparten el mismo tokenizador. La
:numref:`subsec_bits-per-byte` ilustra este problema con tres tokenizadores
y lo resuelve dividiendo la sorpresa total entre el número de bytes del
texto. En el lenguaje de esta sección, esa corrección convierte de nuevo la
perplejidad en una longitud de código por unidad de texto sin procesar. Un
texto de $n_{\textrm{char}}$ caracteres dividido en $n_{\textrm{tok}}$
tokens tiene una longitud de código total de
$n_{\textrm{tok}} \log_2 \textrm{PPL}$ bits, lo que da

<!--en:917b7ae8-->
donde el denominador depende únicamente del propio texto. Cuando cada
carácter ocupa un byte, como en el texto de 27 símbolos, los bits por
carácter coinciden con los bits por byte empleados en el texto principal.

<!--en:ff43d975-->
Todas las magnitudes de esta sección, desde la longitud del código hasta la
perplejidad, dependen de un requisito crucial: tanto el codificador como el
decodificador deben poder evaluar la probabilidad $q(x_i \mid x_{<i})$ que
el modelo asigna a cada símbolo. Cuando dos distribuciones solo son
accesibles mediante muestras, como al comparar las salidas de un modelo
generativo con datos reales, no existe un código así. La
:numref:`sec_mdl-divergences-distances` y la
:numref:`sec_mdl-test-functions-transport` desarrollan métodos para comparar
distribuciones cuando solo disponemos de muestras.

<!--en:30ac03ff-->
## Resumen

<!--en:b533a5e5-->
La pérdida logarítmica de un modelo equivale a un tamaño de archivo una vez
que lo emparejamos con el código adecuado. Cualquier código prefijo símbolo
a símbolo debe redondear cada palabra código a un número entero de bits, lo
que sitúa su longitud esperada óptima entre $H_2(P)$ y $H_2(P) + 1$ bits. La
codificación aritmética elimina esa penalización por símbolo al redondear
solo una vez por mensaje: impulsada por cualquier modelo de predicción del
siguiente símbolo, incluido un modelo de lenguaje autorregresivo, comprime
una secuencia en su sorpresa total más como máximo dos bits. Bajo un modelo
desajustado $Q$, la longitud esperada del código es la entropía cruzada
$\textrm{CE}_2(P, Q)$, y la divergencia KL mide el costo adicional de usar
$Q$ en lugar de $P$. En *The Time Machine*, un modelo de recuento adaptativo
de orden $3$ comprime el texto a $2.55$ bits por carácter y supera a `zlib`,
mientras que el orden $4$ rinde peor porque los bits invertidos en aprender
sus contextos más infrecuentes superan lo que ahorra el carácter adicional,
lo que ilustra el principio de longitud mínima de descripción. Para fuentes
estacionarias con memoria, ningún código unívocamente decodificable promedia
menos bits por símbolo que la tasa de entropía $H_{\textrm{rate}}$. Por
último, la perplejidad es esta misma longitud de código exponenciada: actúa
como un factor de ramificación efectivo, cumple la cota inferior esperada
$2^{H_{\textrm{rate}}}$ y solo puede compararse entre distintos tokenizadores
tras convertirla de nuevo a bits por carácter o bits por byte.

<!--en:2294243a-->
## Ejercicios

<!--en:20e68d49-->
1. **Teorema de McMillan.** Un código es unívocamente decodificable si toda
   concatenación de palabras código se descompone de una única manera.
    1. Demuestre que el código $\{0, 01, 011\}$ es unívocamente decodificable,
       pero no libre de prefijos, y compruebe que satisface la desigualdad de
       Kraft.
    1. Demuestre que todo código unívocamente decodificable satisface la
       desigualdad de Kraft (:eqref:`eq_mdl-kraft`). Sugerencia: desarrolle
       $\big(\sum_i 2^{-\ell_i}\big)^m$ como una suma de
       $2^{-(\textrm{total length})}$ sobre todas las cadenas de $m$ palabras
       código y agrupe las cadenas según su longitud total $L$, donde
       $m \leq L \leq m \ell_{\max}$. La decodificabilidad unívoca admite como
       máximo $2^L$ cadenas de longitud total $L$, por lo que la suma es como
       máximo $m \ell_{\max}$. Tome la raíz $m$-ésima y haga que
       $m \to \infty$.
   :exlabel:`ex_mdl-coding-compression-mcmillan`

<!--en:87c2f9b7-->
1. **Códigos de Huffman.** El algoritmo de Huffman :cite:`Huffman.1952`
   construye un código prefijo de la siguiente manera: fusiona repetidamente
   los dos símbolos menos probables en uno solo con la suma de sus
   probabilidades y asigna luego $0$ y $1$ a los dos elementos de cada fusión.
    1. Ejecútelo sobre $P = (0.6, 0.3, 0.1)$ y sobre $(0.4, 0.3, 0.2, 0.1)$.
       Indique las longitudes de las palabras código y la longitud esperada de
       cada código, junto con el código de Shannon y $H_2$.
    1. Demuestre que el código de Huffman tiene la menor longitud esperada de
       todos los códigos prefijo. Primero muestre que en un código óptimo
       $p_i > p_j$ implica $\ell_i \leq \ell_j$, y que las dos palabras código
       más largas tienen la misma longitud y pueden elegirse como nodos
       hermanos en el árbol. Luego muestre que fusionar los dos símbolos menos
       probables $i, j$ reduce el problema en un símbolo con
       $\mathbb{E}[\ell] = \mathbb{E}[\ell'] + p_i + p_j$, donde $\ell'$ son
       las longitudes del código fusionado. Concluya por inducción.
       Sugerencia: intercambie dos palabras código y compare las longitudes
       esperadas.
    1. Para la fuente que emite `a` con probabilidad $0.9$, demuestre que todo
       código de símbolos emplea al menos un bit por símbolo. Luego codifique
       *pares* de símbolos como una fuente de cuatro símbolos con el algoritmo
       de Huffman y compruebe el valor de $0.645$ bits por símbolo original del
       texto. Haga lo mismo con ternas. ¿Cómo se compara el exceso sobre la
       entropía con la cota $1/n$ en cada caso?
    1. Considere el código de adivinación lineal con longitudes
       $1, 2, \ldots, k-1, k-1$. Ordene las probabilidades,
       $p_1 \geq \cdots \geq p_k$, y demuestre que el algoritmo de Huffman
       puede devolver estas longitudes siempre que $p_i \geq \sum_{j > i} p_j$
       para todo $i$, de modo que la adivinación lineal resulta entonces un
       código prefijo óptimo. La fuente $(0.4, 0.3, 0.2, 0.1)$ incumple esta
       condición. ¿Es óptima la adivinación lineal para ella?
   :exlabel:`ex_mdl-coding-compression-huffman`

<!--en:8fbfa6d4-->
1. [code] **Codificación aritmética exacta.** ● La reducción del intervalo
   de la :numref:`subsec_mdl-arithmetic-coding` almacena `lo` y `hi` como
   números de punto flotante. Extraiga un mensaje de $n = 1000$ símbolos, cada
   uno de los cuales es `a` con probabilidad $0.9$ y `b` en caso contrario.
    1. Ejecute la reducción en punto flotante sobre este mensaje con el
       modelo $q(\texttt{a}) = 0.9$. ¿Después de cuántos símbolos difiere
       `hi - lo` por primera vez del producto de las probabilidades en más de
       un $0.1\%$, y después de cuántos se vuelve cero? Relacione ambas
       respuestas con la mantisa de $53$ bits de un número de precisión
       doble.
    1. Repita la reducción con racionales exactos (`fractions.Fraction`).
       Elija un punto del intervalo final como hace la celda del texto, escriba
       un decodificador que vuelva a ejecutar el modelo para recuperar el
       mensaje y compare la longitud del código con la sorpresa del mensaje y
       con $n H_2(0.9, 0.1)$.
    1. Codifique el mismo mensaje con el modelo desajustado
       $q(\texttt{a}) = 0.7$. Compare el aumento en la longitud del código con
       $n D_{\textrm{KL}}^{(2)}(P \| Q)$. ¿Por qué difieren ambos números
       para un solo mensaje?
   :exlabel:`ex_mdl-information-theory-exact-arithmetic-coding`

<!--en:79ac6bd0-->
1. [extended] **Compresión con modelos de contexto adaptativos.** ●● La función
   `adaptive_bits` del texto proporciona una longitud de descripción completa
   en el sentido de la :eqref:`eq_mdl-mdl`, con el costo de aprender el modelo
   incluido en ella. Según la :eqref:`eq_mdl-arith-bound`, un codificador
   aritmético guiado por sus predicciones emplea como máximo dos bits más.
   :citet:`Blier.Ollivier.2018` utilizan este tipo de códigos precuenciales
   para medir la longitud de descripción de redes profundas.
    1. Amplíe el experimento del texto a $m = 0, 1, \ldots, 8$. Para cada $m$,
       compare la longitud del código adaptativo con la entropía cruzada por
       carácter del modelo de orden $m$ cuyos recuentos se toman de todo el
       texto, y con `zlib`.
    1. Explique por qué la longitud del código adaptativo presenta un mínimo en
       función de $m$ mientras que la entropía cruzada del modelo ajustado
       sigue disminuyendo. ¿Qué orden selecciona MDL? ¿Qué término de la
       :eqref:`eq_mdl-mdl` omite la entropía cruzada del modelo ajustado?
    1. Diseñe un modelo adaptativo que combine contextos de varios órdenes, por
       ejemplo, al recurrir a contextos más cortos cuando un contexto largo
       tiene pocos recuentos. Presente una tabla con los bits por carácter de
       cada modelo que haya probado, junto con `zlib`, y un párrafo sobre la
       decisión de diseño más determinante.
   :exlabel:`ex_mdl-information-theory-adaptive-compression`

<!--en:47d4aee8-->
1. **Código en dos partes para una moneda.** ● Una secuencia $\mathcal{D}$ de
   $n$ lanzamientos de moneda contiene $j$ caras, y $\hat\theta = j/n$. La
   hipótesis $\mathcal{M}_0$ corresponde a la moneda equilibrada: no tiene
   ningún parámetro que describir y $L(\mathcal{D} \mid \mathcal{M}_0) = n$
   bits. La hipótesis $\mathcal{M}_1$ corresponde a una moneda con sesgo
   $\theta$. Su codificador envía el punto $\theta_q$ más cercano a
   $\hat\theta$ en una cuadrícula de espaciado $\Delta$ en $(0, 1)$, lo que
   cuesta $L(\mathcal{M}_1) = \log_2(1/\Delta)$ bits, y el decodificador conoce
   $n$ y $\Delta$.
    1. Utilice la descomposición de la :eqref:`eq_mdl-ce2-decomp` para
       demostrar que
       $L(\mathcal{D} \mid \mathcal{M}_1) = n H_2(\hat\theta, 1 - \hat\theta)
       + n D_{\textrm{KL}}^{(2)}(\hat\theta \,\|\, \theta_q)$, donde la
       divergencia KL es la de las distribuciones de Bernoulli con estos
       parámetros. En nats, esta divergencia KL es
       $(\theta_q - \hat\theta)^2 / \big(2\hat\theta(1 - \hat\theta)\big)$ a
       segundo orden. Deduzca este desarrollo y demuestre que la longitud total
       (:eqref:`eq_mdl-mdl`) de $\mathcal{M}_1$ excede a
       $n H_2(\hat\theta, 1 - \hat\theta)$ en, como máximo, aproximadamente
       $\log_2(1/\Delta) + n\Delta^2 /
       \big(8\hat\theta(1 - \hat\theta) \ln 2\big)$ bits.
    1. ¿Qué espaciado $\Delta$ minimiza esta cota? El decodificador debe
       conocer $\Delta$ antes de decodificar $\theta_q$. ¿Por qué, entonces, no
       puede el código utilizar el minimizador? Demuestre que el espaciado
       $\Delta = 1/\sqrt{n}$, que depende solo de $n$, produce un exceso de
       $\tfrac{1}{2}\log_2 n + O(1)$ bits siempre que $\hat\theta$ se mantenga
       acotado lejos de $0$ y $1$.
    1. Tome $n = 1000$ y la aproximación
       $L(\mathcal{M}_1) + L(\mathcal{D} \mid \mathcal{M}_1) \approx
       n H_2(\hat\theta, 1 - \hat\theta) + \tfrac{1}{2}\log_2 n$ bits. El texto
       mostró que $\mathcal{M}_1$ gana en $j = 600$ por $24$ bits. ¿Qué
       hipótesis gana en $j = 520$? ¿Aproximadamente cuán lejos de $n/2$ debe
       situarse $j$ para que gane $\mathcal{M}_1$, y a cuántas desviaciones
       estándar $\sqrt{n}/2$ de $j$ bajo la moneda equilibrada equivale eso?
   :exlabel:`ex_mdl-information-theory-two-part-coin`

<!--en:729de451-->
1. **Tasa de entropía de una cadena de dos estados.** Una cadena sobre $\{\texttt{a},
   \texttt{b}\}$ pasa de `a` a `b` con probabilidad $0.1$ y de `b` a `a` con
   probabilidad $0.3$, y parte de su distribución estacionaria.
    1. Halle la distribución estacionaria y $H(X_1)$ en bits.
    1. Demuestre que $H(X_n \mid X_{n-1}) = \sum_s \pi_s H_2(r_s, 1 - r_s)$
       bits, donde $\pi$ es la distribución estacionaria y $r_s$ es la
       probabilidad de salida del estado $s$, y que la tasa de entropía es
       igual a este valor. Calcúlelo.
    1. Demuestre que $\tfrac1n H(X_1, \ldots, X_n) = \tfrac1n\big(H(X_1) +
       (n-1) H_{\textrm{rate}}\big)$ y que decrece hasta $H_{\textrm{rate}}$.
    1. Considere dos límites. Cuando ambas probabilidades de salida valen
       $\tfrac12$, la cadena es i.i.d. y la tasa es de $1$ bit. Cuando ambas
       probabilidades de salida valen $r$, la tasa tiende a $0$ cuando
       $r \to 0$, mientras que $H(X_1)$ permanece en $1$ bit. ¿Qué indica
       $H(X_1)$ sobre cuánto puede comprimirse la cadena?
    1. [code] Simule $10^5$ pasos de la primera cadena y codifíquelos con la
       función `adaptive_bits` del texto en los órdenes $0$, $1$ y $2$. ¿Qué
       órdenes alcanzan la tasa y a qué valor converge la longitud de orden
       $0$?
   :exlabel:`ex_mdl-coding-compression-markov-entropy-rate`

<!--en:5273ed94-->
1. [code] **Conjuntos típicos y de alta probabilidad.** ● El código de la
   :numref:`subsec_mdl-aep` declara típica una cadena binaria de longitud
   $n = 200$ de una fuente de Bernoulli con $p = 0.3$ cuando su sorpresa por
   símbolo dista en menos de $\delta = 0.1$ bits de la entropía $H$ en bits.
   Encuentra $2^{188.8}$ cadenas típicas, dentro de las cotas
   $0.989 \cdot 2^{156.3} \leq |A_\delta| \leq 2^{196.3}$ de la proposición de
   la AEP y muy por encima de $2^{nH} = 2^{176.3}$.
    1. ¿Cuál es la cadena más probable? Calcule su sorpresa por símbolo y
       decida si es típica. ¿Por qué no importa esta cadena para la compresión?
    1. Sea $A$ el conjunto típico y sea $B$ cualquier conjunto de cadenas con
       $P(B) \geq 1 - \eta$. Demuestre que
       $P(A \cap B) \geq 1 - \eta - P(A^c)$ y concluya que
       $|B| \geq \big(1 - \eta - P(A^c)\big)\, 2^{n(H - \delta)}$.
    1. El conjunto más pequeño con probabilidad al menos $0.9$ reúne cadenas en
       orden decreciente de probabilidad. Agrupe las cadenas según su número
       $j$ de unos, como hace el código, y calcule $\tfrac{1}{n}\log_2$ del
       tamaño de este conjunto para $n = 200$, $1000$, $5000$ y $20000$.
       Compárelo con $H$ y con $\tfrac{1}{n}\log_2 |A_\delta|$ para el mismo
       $n$. ¿Cuál de los dos conjuntos crece como $2^{nH}$, y por qué no lo
       hace el conjunto típico con un $\delta$ fijo?

   *Adaptado de David Tse,
   [EE376A/Stats376A: Information Theory, Homework 2](https://web.stanford.edu/~kedart/ee376a_winter1617/hw2.pdf),
   problema 6.*
   :exlabel:`ex_mdl-information-theory-typical-sets`

<!--en:066c53fb-->
1. **Perplejidad entre tokenizadores.** La perplejidad se calcula por token,
   por lo que depende de cómo se divida un texto en tokens.
    1. Demuestre que $b^{\textrm{CE}_b}$ es el mismo número para toda base
       logarítmica $b$, donde $\textrm{CE}_b$ es la entropía cruzada por token
       en unidades de base $b$.
    1. Se evalúan dos modelos de lenguaje sobre el mismo texto de $10^6$
       caracteres. El tokenizador del modelo A lo divide en $2.5 \times 10^5$
       tokens, y A alcanza una perplejidad por token de $20$. El tokenizador
       del modelo B lo divide en $6.7 \times 10^5$ tokens, y B alcanza una
       perplejidad por token de $8$. Convierta ambos resultados a bits por
       carácter con la :eqref:`eq_mdl-bpc`. ¿Qué modelo predice mejor el texto?
    1. Suponga que la tasa de entropía del texto es de un bit por carácter, un
       valor dentro del intervalo que :citet:`Shannon.1951` estimó para el
       inglés. Según la :eqref:`eq_mdl-ppl-floor`, la perplejidad esperada por
       token es al menos $2^{H}$, donde $H$ es la tasa de entropía por *token*
       en bits. ¿Cuál es la menor perplejidad que cualquier modelo puede
       alcanzar en esperanza con el tokenizador de A y con el de B? ¿Cuán lejos
       está cada modelo de su límite inferior?
    1. Explique en dos frases por qué las dos perplejidades no se pueden
       comparar directamente, mientras que los dos valores de bits por carácter
       sí.
   :exlabel:`ex_mdl-information-theory-show-that-perplexity-does`

<!--en:b609883f-->
[Discusiones](https://d2l.discourse.group/t/36865)

<!--en:4f6d93c6-->
Códigos, compresión y perplejidad<br>**códigos prefijo · desigualdad de Kraft · codificación aritmética · MDL · tasa de entropía · AEP · perplejidad**

<!--en:df5ebabc-->
::: {.slide title="¿Por qué una mejor predicción produce un archivo más corto?"}

<!--en:d0ab186a-->
[Motivación y pregunta central]{.kicker}

<!--en:689f618c-->
- **Compresión de *The Time Machine* ($173{,}428$ caracteres, $27$ símbolos):** ASCII sin comprimir ocupa $8.00\text{ bpc}$, un código fijo de 27 símbolos ocupa $4.75\text{ bpc}$, `zlib -9` ocupa $2.84\text{ bpc}$ y un diminuto modelo adaptativo de caracteres de orden 3 alcanza **$2.55\text{ bpc}$**.

<!--en:b174d907-->
- **Predicción = compresión:** Cualquier modelo causal $q(x_i \mid x_{<i})$ combinado con un codificador aritmético almacena $n$ símbolos en $-\sum_{i=1}^n \log_2 q(x_i \mid x_{<i}) + 2$ bits.

<!--en:4d3f989f-->
::: {.slide title="Códigos libres de prefijos y árboles binarios de codificación"}

<!--en:4082f2e0-->
[Segmentación sin ambigüedad]{.kicker}

<!--en:762adc7f-->
¿Cómo puede un receptor segmentar un flujo de bits concatenado sin caracteres delimitadores entre símbolos?

<!--en:7e11e393-->
- **Garantía libre de prefijos:** Un código de símbolos es *libre de prefijos* si ninguna palabra código es prefijo de otra. El flujo `110010111` bajo $\{0, 10, 110, 111\}$ se segmenta de forma única e instantánea como `110|0|10|111`.

<!--en:51955d5f-->
- **Geometría del árbol binario:** Cada palabra código de longitud $\ell_i$ ocupa una hoja a profundidad $\ell_i$ y descarta todos sus descendientes, con lo que consume una fracción $2^{-\ell_i}$ del árbol binario completo.

<!--en:a2687b4e-->
- **Agotamiento del árbol:** Las longitudes $(1, 2, 3, 3)$ consumen $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$ y no dejan hojas sin usar.

<!--en:096af2be-->
::: {.slide title="Desigualdad de Kraft: demostración por intervalos diádicos"}

<!--en:85a58c15-->
[Existencia de códigos prefijo]{.kicker}

<!--en:7c474ad8-->
Existe un código binario libre de prefijos con longitudes enteras $\ell_1, \ldots, \ell_k$ si y solo si:

<!--en:efb0a4e8-->
- **Necesidad ($\Rightarrow$):** La palabra código $c$ de longitud $\ell$ corresponde al intervalo diádico $[0.c, 0.c + 2^{-\ell}) \subset [0, 1)$. Libre de prefijos $\iff$ intervalos disjuntos $\implies$ anchura total $\le 1$.

<!--en:ce01114c-->
- **Suficiencia ($\Leftarrow$):** Ordenar $\ell_1 \le \cdots \le \ell_k$ y disponer anchuras $2^{-\ell_i}$ de izquierda a derecha; cada inicio $s_i$ es un múltiplo entero de $2^{-\ell_i}$.

<!--en:47480ced-->
::: {.slide title="Las longitudes óptimas coinciden con la sorpresa"}

<!--en:8f19752f-->
[Deducción mediante multiplicadores de Lagrange]{.kicker}

<!--en:2d4b40a7-->
Dadas unas probabilidades de símbolos $P = (p_1, \ldots, p_k)$, ¿qué longitudes de palabra código minimizan la longitud esperada $\mathbb{E}[\ell] = \sum_{i=1}^k p_i \ell_i$ sujeta al presupuesto de Kraft $\sum_{i=1}^k 2^{-\ell_i} = 1$?

<!--en:b0b1fca3-->
- **Relajación continua mediante multiplicadores de Lagrange:** Al derivar el lagrangiano $\sum_i p_i \ell_i + \lambda(\sum_i 2^{-\ell_i} - 1)$ respecto a $\ell_i$ se obtiene $p_i - \lambda (\ln 2) 2^{-\ell_i} = 0$, luego $2^{-\ell_i} \propto p_i$. Al sumar sobre $i$ resulta $2^{-\ell_i} = p_i$:
  $$\ell_i^* = \log_2 \frac{1}{p_i}, \qquad \mathbb{E}[\ell^*] = \sum_{i=1}^k p_i \log_2 \frac{1}{p_i} = H_2(P)$$

<!--en:40fd5b07-->
- **Redondeo a enteros (código de Shannon):** Las palabras código reales requieren longitudes enteras. Redondear hacia arriba cada longitud ideal produce las **longitudes de Shannon** $\ell_i = \lceil \log_2(1/p_i) \rceil$, que satisfacen automáticamente $2^{-\ell_i} \le p_i$ y cumplen la desigualdad de Kraft ($\sum_i 2^{-\ell_i} \le \sum_i p_i = 1$).

<!--en:c27ed736-->
::: {.slide title="Acotación fundamental por la entropía en códigos prefijo"}

<!--en:a472bb1d-->
[Cotas de codificación de fuente de Shannon]{.kicker}

<!--en:1d4dbac1-->
Con presupuesto de Kraft gastado $Z = \sum_i 2^{-\ell_i} \le 1$ y distribución implícita $q_i = 2^{-\ell_i}/Z$, la longitud esperada se descompone en tres términos:

<!--en:62fad30a-->
- **Cotas de Shannon:** Elegir $\ell_i = \lceil \log_2(1/p_i) \rceil < \log_2(1/p_i) + 1$ garantiza $H_2(P) \le \mathbb{E}_P[\ell] < H_2(P) + 1$.

<!--en:a328b4e4-->
::: {.slide title="Códigos de Shannon frente a Huffman y el límite de 1 bit"}

<!--en:2f633b76-->
[Códigos de símbolos óptimos]{.kicker}

<!--en:1d6955b0-->
- **Fusión voraz de Huffman:** Fusiona repetidamente los dos símbolos menos frecuentes de modo que $Z = 1$, lo que reduce la longitud esperada en $P = (0.6, 0.3, 0.1)$ de los $1.60$ bits de Shannon a $1.40$ bits ($H_2 = 1.295$).

<!--en:a0afcaaa-->
- **La barrera de 1 bit por símbolo:** Como toda palabra código tiene $\ell_i \ge 1$, *ningún código de símbolos* puede bajar de $1.00$ bit/símbolo, incluso cuando $P(\texttt{a}) = 0.9$ tiene $H_2(P) = 0.469$ bits.

<!--en:9f056d36-->
::: {.slide title="Códigos desajustados: la entropía cruzada es la longitud del archivo"}

<!--en:21aa5e6d-->
[Codificación bajo un modelo Q]{.kicker}

<!--en:809fc5c0-->
Al construir un código de Shannon $\ell_i = \lceil \log_2(1/q_i) \rceil$ a partir de un modelo $Q$ y aplicarlo a datos extraídos de $P$, su longitud de código esperada queda acotada por la entropía cruzada $\textrm{CE}_2(P, Q) = H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q)$:

<!--en:0fe7bec0-->
::: {.slide title="Codificación aritmética: un intervalo por mensaje"}

<!--en:76c9b6ec-->
[Códigos de flujo]{.kicker}

<!--en:90fe86e4-->
La **codificación aritmética** logra la eficiencia de la codificación por bloques sin una tabla de consulta al asignar sobre la marcha un mensaje completo $x_{1:n}$ de $n$ símbolos a un subintervalo de $[0, 1)$ de anchura $w = \prod_{i=1}^n q(x_i \mid x_{<i})$:

<!--en:398c375a-->
- En el paso $i$, el codificador subdivide el intervalo actual $[lo, hi)$ en proporción a $q(\cdot \mid x_{<i})$ y conserva el subintervalo del símbolo observado $x_i$.

<!--en:e07c8192-->
::: {.slide title="La cota de costo adicional de dos bits en codificación aritmética"}

<!--en:ad3980ce-->
[Selección de intervalos diádicos]{.kicker}

<!--en:be3a9948-->
Para especificar un intervalo diádico $[m 2^{-\ell}, (m+1)2^{-\ell})$ contenido íntegramente en $[lo, hi)$ de anchura $w = \prod_{i=1}^n q(x_i \mid x_{<i})$, se fija $\ell = \lceil\log_2(1/w)\rceil + 1$ ($2^{-\ell} \le w/2$):

<!--en:5b3e0420-->
- **Redondeo amortizado:** El redondeo ocurre *una sola vez* para todo el mensaje, por lo que el costo adicional por símbolo $2/n \to 0$ cuando $n \to \infty$.

<!--en:b6ea2d63-->
::: {.slide title="Codificación aritmética en código: 6 bits frente a 13 bits"}

<!--en:c8d0d138-->
[Demostración en vivo]{.kicker}

<!--en:d18a834c-->
En el mensaje de 10 símbolos `aaaaaaaaba` ($4.69$ bits de sorpresa con $q(\texttt{a}) = 0.9$), la codificación aritmética produce la palabra código de 6 bits `011001`, mientras que la codificación de Shannon símbolo a símbolo gasta 13 bits:

<!--en:ee2c364b-->
**Trampa de sistemas (subdesbordamiento de punto flotante de 53 bits):** La precisión doble IEEE-754 directa (`float64`) provoca el subdesbordamiento de `hi - lo` a cero tras $\sim 100$ símbolos. Los codificadores de producción usan registros enteros de anchura fija y emiten los bits iniciales cada vez que `lo` y `hi` coinciden en su bit más significativo.

<!--en:8929d7fa-->
::: {.slide title="Cualquier modelo de lenguaje autorregresivo es un compresor"}

<!--en:12794386-->
[Modelos adaptativos y preentrenados]{.kicker}

<!--en:0002b5ce-->
Como la codificación aritmética solo requiere probabilidades del siguiente símbolo $q(\cdot \mid x_{<i})$, *cualquier* predictor causal (desde una tabla de n-gramas hasta un LLM Transformer) se convierte en un compresor sin pérdidas:

<!--en:a8a09d86-->
- **Modelo adaptativo de recuento de orden $m$:** Predice el carácter $x_i$ a partir del contexto precedente de $m$ caracteres $s = x_{i-m:i}$ mediante recuentos acumulados suavizados sumando $\tfrac12$ (Krichevsky-Trofimov, $k = 27$):
  $$q(x \mid s) = \frac{c(s, x) + 1/2}{c(s) + k/2}$$

<!--en:da253bdd-->
- **Sin costo adicional por transmisión de parámetros:** Los recuentos se actualizan *después* de codificar cada carácter, por lo que el decodificador actualiza recuentos idénticos al unísono sin recibir ninguna tabla de cabecera.

<!--en:9243f885-->
::: {.slide title="Cualquier modelo de lenguaje autorregresivo es un compresor (cont.)"}

<!--en:12794386-2-->
[Modelos adaptativos y preentrenados]{.kicker}

<!--en:288fbc5c-->
::: {.slide title="Compresión de The Time Machine: compromiso de contexto"}

<!--en:34ccdfa8-->
[Benchmark empírico de compresión]{.kicker}

<!--en:1e616775-->
Evaluar longitudes de contexto adaptativas $m \in \{0, 1, 2, 3, 4\}$ en *The Time Machine* ($173{,}428$ caracteres) revela un compromiso de sesgo-varianza y calentamiento:

<!--en:5b055b1d-->
- **Por qué gana el orden 3 ($2.55$ bpc frente a `zlib` con $2.84$ bpc):** Tres caracteres capturan morfemas del inglés y aparecen con suficiente frecuencia para poblar los recuentos con rapidez; el orden 4 ($27^4 \approx 530{,}000$ contextos) desperdicia más bits en el calentamiento de contextos poco frecuentes de los que ahorra el cuarto carácter.

<!--en:29e69773-->
::: {.slide title="LLM preentrenados como compresores universales"}

<!--en:991563eb-->
[Compromiso paramétrico frente a adaptativo]{.kicker}

<!--en:f3e3782d-->
- **LLM congelado de 70 000 millones de parámetros + codificador aritmético (Delétang et al., 2023):** Comprime parches de ImageNet en bruto al **$43.4\%$** (superando el $58.5\%$ de PNG) y audio de LibriSpeech al **$16.4\%$** (superando el $30.3\%$ de FLAC).

<!--en:ae9fa077-->
- **Contrapartida del MDL en dos partes:** Si el receptor no dispone ya de los pesos de $140\text{ GB}$ ($2$ bytes/parámetro), transmitir el modelo infla un conjunto de datos de $1\text{ GB}$ a $>14{,}000\%$.

<!--en:9fa1a219-->
::: {.slide title="Longitud mínima de descripción (MDL) y BIC"}

<!--en:b190758a-->
[La navaja de Occam en bits]{.kicker}

<!--en:780a8e39-->
La **longitud mínima de descripción (MDL)** selecciona el modelo $\mathcal{M}$ que minimiza el tamaño total del archivo en dos partes:

<!--en:0952e315-->
- **Regla BIC ($\tfrac12\log_2 n$ bits/parámetro):** La incertidumbre empírica del parámetro escala como $1/\sqrt{n}$, por lo que una cuadrícula de $\sqrt{n}$ puntos cuesta $\approx 5$ bits con $n = 1{,}000$.

<!--en:8d8779eb-->
- **Ventaja precuencial adaptativa:** Paga solo por los contextos que realmente aparecen en el flujo de texto.

<!--en:dbed82b7-->
::: {.slide title="Tasa de entropía de fuentes estacionarias con memoria"}

<!--en:1b5f9ef6-->
[Límite fundamental para secuencias]{.kicker}

<!--en:2858e40b-->
Para un proceso estocástico estacionario $X_1, X_2, \ldots$ con memoria, el límite inferior fundamental de compresión por símbolo es la **tasa de entropía**:

<!--en:daacc86c-->
- **Decrecimiento monótono con el contexto:** Por la regla de la cadena $H(X_{1:n}) = \sum_{i=1}^n H(X_i \mid X_{<i})$ y el hecho de que condicionar nunca aumenta la entropía, $H(X_n \mid X_{<n})$ y su media de Cesàro $\frac{1}{n}H(X_{1:n})$ decrecen monótonamente hasta $H_{\textrm{rate}}$.

<!--en:1072edcf-->
- **Ejemplo de cadena de Markov persistente:** Sea $X_n \in \{\texttt{a}, \texttt{b}\}$ una cadena que permanece en su estado actual con probabilidad $0.9$ y cambia con probabilidad $0.1$. Por simetría, la marginal es uniforme ($H(X_1) = 1\text{ bit}$), pero dado $X_{n-1}$ la entropía de transición es $H_{\textrm{rate}} = H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.469\text{ bits/symbol}$.

<!--en:c1efbf3f-->
::: {.slide title="Cotas y alcanzabilidad de la tasa de entropía"}

<!--en:df413568-->
[Escala de compresión del inglés]{.kicker}

<!--en:da818ec5-->
- **Límite inferior fundamental:** Ningún código de bloques unívocamente decodificable puede promediar menos de $H_{\textrm{rate}}$ bits/símbolo, mientras que la codificación aritmética bajo el modelo condicional verdadero alcanza $\frac{1}{n}H(X_{1:n}) + \frac{2}{n} \to H_{\textrm{rate}}$.

<!--en:5d175a70-->
- **Progresión en inglés ($\textrm{PPL} = 2^{\textrm{bpc}}$):** Baja de uniforme $4.75\text{ bpc}$ ($\textrm{PPL} = 27$) a unigrama $4.08\text{ bpc}$, `zlib` $2.84\text{ bpc}$, orden 3 con $2.55\text{ bpc}$ ($\textrm{PPL} = 5.84$), modelo de lenguaje neuronal con $1.73\text{ bpc}$ y las cotas humanas de Shannon de $0.6\text{–}1.3\text{ bpc}$ ($\textrm{PPL} \approx 1.5\text{–}2.5$).

<!--en:2b047ccb-->
::: {.slide title="Propiedad de equipartición asintótica (AEP)"}

<!--en:e40900fb-->
[Secuencias típicas]{.kicker}

<!--en:e5ccdfce-->
Para realizaciones aleatorias i.i.d. $X_1, \ldots, X_n \sim P$ con entropía binaria $H = H_2(P)$, la ley débil de los grandes números implica $-\frac{1}{n}\log_2 P(X_{1:n}) = -\frac{1}{n}\sum_{i=1}^n \log_2 P(X_i) \xrightarrow{P} H$. El **conjunto típico** con tolerancia $\delta > 0$ es:

<!--en:bdf53575-->
- **1. Concentración ($P(A_\delta) \to 1$):** Casi toda la masa de probabilidad se concentra dentro de $A_\delta$ cuando $n \to \infty$.

<!--en:bb0eafb6-->
- **2. Equipartición de la probabilidad:** Toda secuencia típica $x_{1:n} \in A_\delta$ tiene probabilidad $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$.

<!--en:76f57354-->
- **3. Cardinalidad exponencial ($|A_\delta| \approx 2^{nH}$):** Al sumar las cotas de probabilidad sobre $A_\delta$ se obtiene $(1-\eta)2^{n(H-\delta)} \le |A_\delta| \le 2^{n(H+\delta)}$, lo que demuestra que indexar $A_\delta$ requiere $n(H+\delta)$ bits, mientras que cualquier código de longitud fija de tasa $R < H$ falla con probabilidad $\to 1$.

<!--en:4278d2c7-->
::: {.slide title="Las secuencias típicas no son las más probables"}

<!--en:8753fe86-->
[Geometría del conjunto típico]{.kicker}

<!--en:2d164132-->
Para $n = 200$ bits $\textrm{Bernoulli}(0.3)$ i.i.d. ($H = 0.881\text{ bits}$, $nH = 176.3\text{ bits}$, $\delta = 0.1$), la suma binomial exacta cuenta el conjunto típico ($44 \le j \le 76$ unos):

<!--en:1e5a55c1-->
::: {.slide title="Separación entre masa de probabilidad y recuento de cadenas"}

<!--en:f2c792d9-->
[Visualización de la concentración de la AEP]{.kicker}

<!--en:2501cbeb-->
¿Por qué el conjunto típico se concentra en torno a $j = np = 60$ unos y no en $j = 0$ ni en $j = 100$?

<!--en:69b2c525-->
- **Cadena más probable ($j = 0$, todo ceros):** Tiene probabilidad individual $0.7^{200} = 2^{-103}$, pero solo existe $\binom{200}{0} = 1$ cadena así, por lo que es completamente atípica ($0.515\text{ bits/symbol} \notin H \pm \delta$).

<!--en:8c6494e7-->
- **Cadenas más numerosas ($j = 100$ unos):** Existen $\binom{200}{100} = 2^{195.9}$ cadenas, pero cada una tiene una probabilidad diminuta de $2^{-225}$, con un total de $2^{-29}$.

<!--en:8b53fb2f-->
- **Banda típica ($j \approx 60$):** El producto $\binom{n}{j} p^j (1-p)^{n-j}$ alcanza su máximo donde $2^{172.2}$ cadenas tienen cada una probabilidad $\approx 2^{-176.3}$.

<!--en:00b96ff0-->
::: {.slide title="La perplejidad como longitud de código exponenciada"}

<!--en:577fed3b-->
[Evaluación de modelos de lenguaje]{.kicker}

<!--en:4828e5e6-->
Los modelos de lenguaje expresan la pérdida de entropía cruzada en datos reservados $\textrm{CE} = -\frac{1}{n}\sum_{i=1}^n \log q(x_i \mid x_{<i})$ mediante su exponencial, la **perplejidad**:

<!--en:ac23732f-->
- **Invariancia a la base:** Como $e^{\textrm{CE}} = 2^{\textrm{CE}/\ln 2} = b^{\textrm{CE}_b}$, la perplejidad es idéntica con independencia de si la pérdida se calcula en nats o en bits.

<!--en:9f63982f-->
- **Factor de ramificación efectivo:** Un modelo que reparte la probabilidad uniformemente entre $k$ tokens siguientes posibles en cada paso tiene $\textrm{CE}_2 = \log_2 k$ bits y $\textrm{PPL} = k$; un predictor determinista perfecto tiene $\textrm{PPL} = 1$.

<!--en:f398a658-->
- **Interpretabilidad en *The Time Machine*:** Un contexto de orden 3 reduce la incertidumbre sobre el siguiente carácter de $27$ posibilidades a un factor de ramificación efectivo de $5.84$ (aproximadamente el lanzamiento de un dado de seis caras por carácter).

<!--en:d33fea00-->
::: {.slide title="Cota inferior de la perplejidad esperada: 2 elevado a la tasa"}

<!--en:40fb7551-->
[Deducción con Gibbs y Jensen]{.kicker}

<!--en:f9390466-->
¿Cuánto puede bajar la perplejidad esperada en secuencias generadas por una fuente estacionaria con tasa de entropía $H_{\textrm{rate}}$ bits/token?

<!--en:0096fb46-->
**Proposición (cota inferior de la perplejidad):** Para cualquier fuente estacionaria $P$ y cualquier modelo autorregresivo $q$, $\mathbb{E}[\textrm{CE}] \ge H_{\textrm{rate}} \ln 2$ y $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge 2^{H_{\textrm{rate}}}$.

<!--en:43fbbe6b-->
- **Paso 1 (desigualdad de Gibbs puntual):** Condicionada al prefijo $x_{<i}$, la pérdida esperada del modelo es al menos la entropía condicional verdadera: $\mathbb{E}[-\log q(X_i \mid X_{<i})] \ge \mathbb{E}[-\log p(X_i \mid X_{<i})]$.

<!--en:72cc6028-->
- **Paso 2 (regla de la cadena y estacionariedad):** Al promediar sobre $i = 1, \ldots, n$ se obtiene $\mathbb{E}[\textrm{CE}] \ge \frac{\ln 2}{n}H(X_{1:n}) \ge H_{\textrm{rate}} \ln 2$.

<!--en:4276a7d9-->
- **Paso 3 (desigualdad de Jensen para la función convexa $e^x$):** $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge e^{\mathbb{E}[\textrm{CE}]} \ge e^{H_{\textrm{rate}}\ln 2} = 2^{H_{\textrm{rate}}}$. $\blacksquare$
  *(Precaución: la cota se aplica a la esperanza $\mathbb{E}[\textrm{PPL}]$; una única cadena afortunada de 10 caracteres formada solo por $\texttt{a}$ bajo $P(\texttt{a})=0.9$ queda por debajo de $2^H = 1.38$ con probabilidad $0.9^{10} = 35\%$).*

<!--en:6fb1241a-->
::: {.slide title="Comparación de la perplejidad entre distintos tokenizadores"}

<!--en:e07cd0b7-->
[Trampa de sistemas: granularidad de los tokens]{.kicker}

<!--en:0f533f6e-->
Como la perplejidad se define *por token*, los modelos con vocabularios distintos deben compararse mediante **bits por carácter (bpc)** o **bits por byte (bpb)**:

<!--en:0c22ecff-->
- **Subpalabras gruesas frente a caracteres finos ($10^6$ caracteres):** El modelo A ($2 \times 10^5$ tokens, $\textrm{PPL} = 32$) alcanza **$1.00\text{ bpc}$** y supera en un $33\%$ al modelo B ($5 \times 10^5$ tokens, $\textrm{PPL} = 8$, **$1.50\text{ bpc}$**), pese a tener una PPL por token $4\times$ mayor.

<!--en:f8bc10e9-->
::: {.slide title="Repaso de conceptos: códigos prefijo, AEP y perplejidad"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:2c6482d1-->
Comprobar la comprensión de la codificación de fuente y la evaluación de modelos de lenguaje:

<!--en:926f8480-->
1. **Longitudes de Shannon frente a Huffman:** Para $P = (0.6, 0.3, 0.1)$ ($H_2(P) = 1.295$ bits), ¿qué longitudes de palabra código y qué longitud esperada del código produce la regla de Shannon en comparación con el algoritmo de Huffman?

<!--en:08481864-->
2. **Indexación del conjunto típico frente a codificación aritmética:** Para $n = 200$ realizaciones aleatorias de $\textrm{Bernoulli}(0.3)$ ($nH = 176.3$ bits), indexar el conjunto típico con $\delta = 0.1$ ($2^{188.8}$ cadenas) cuesta $189$ bits. ¿Cómo se compara la codificación aritmética en longitud esperada y tasa de fallo?

<!--en:c24a41ca-->
3. **Modelo de referencia con vocabulario uniforme:** Un LLM recién inicializado asigna una probabilidad uniforme de $1/50{,}000$ a cada token de su vocabulario. ¿Cuáles son su perplejidad y su pérdida en bits por token y en nats por token?

<!--en:557b98b6-->
**Respuestas:**

<!--en:2ab0d8b7-->
1. **Códigos de símbolos:** Shannon redondea por exceso las sorpresas $(0.74, 1.74, 3.32)$ a $(1, 2, 4)$ y obtiene $\mathbb{E}[\ell] = 1.60\text{ bits}$ ($Z = 0.8125$). Huffman fusiona los dos símbolos menos frecuentes para obtener $(1, 2, 2)$ con $\mathbb{E}[\ell] = 1.40\text{ bits}$ ($Z = 1$).

<!--en:a976e473-->
2. **AEP frente a codificación aritmética:** Indexar $A_{0.1}$ emplea $189\text{ bits}$ ($12.7$ bits por encima de $nH$) y falla en el $1.1\%$ de los mensajes fuera de $A_{0.1}$; la codificación aritmética es estrictamente sin pérdidas en *todos* los mensajes y promedia menos de $nH + 2 = 178.3\text{ bits}$.

<!--en:1859996f-->
3. **LLM uniforme:** $\textrm{PPL} = 50{,}000$ (el factor de ramificación); la pérdida es $\log_2 50{,}000 \approx 15.61\text{ bits/token}$ o $\ln 50{,}000 \approx 10.82\text{ nats/token}$.

<!--en:fa34cf5b-->
::: {.slide title="Resumen: codificación de fuente y métricas de compresión"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:8dfa436a-->
| Concepto / método | Fórmula matemática / cota | Costo adicional por símbolo | Papel en aprendizaje profundo / compresión |

<!--en:afb4b1b8-->
| **Desigualdad de Kraft** | $\sum_{i=1}^k 2^{-\ell_i} \le 1$ | Presupuesto exacto del árbol / diádico | Necesaria y suficiente para códigos prefijo / unívocamente decodificables |

<!--en:e49b6b9d-->
| **Código de símbolos de Shannon** | $\ell_i = \lceil \log_2(1/q_i) \rceil$ | $\textrm{CE}_2(P, Q) \le \mathbb{E}_P[\ell] < \textrm{CE}_2 + 1$ | Vincula la entropía cruzada y la divergencia KL con la longitud de palabra código |

<!--en:ee889380-->
| **Codificación aritmética** | Subintervalo de anchura $w = \prod_i q(x_i \mid x_{<i})$ | $< \frac{2}{n}$ bits/símbolo ($\le 2$ bits en total) | Convierte cualquier LLM autorregresivo en un compresor universal |

<!--en:4be452fc-->
| **Principio MDL** | $\min_{\mathcal{M}}[L(\mathcal{M}) + L(\mathcal{D} \mid \mathcal{M})]$ | $\approx \frac{1}{2}\log_2 n$ bits por parámetro (BIC) | Penaliza el sobreajuste de contextos/parámetros directamente en bits |

<!--en:3d1e9406-->
| **Tasa de entropía** | $H_{\textrm{rate}} = \lim_{n\to\infty} H(X_n \mid X_{<n})$ | Cota inferior irreducible para secuencias estacionarias | Límite fundamental de compresión del lenguaje ($\approx 1$ bpc) |

<!--en:d05d501a-->
| **Perplejidad y bpc** | $\textrm{PPL} = e^{\textrm{CE}} = 2^{\textrm{CE}_2}$, $\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\log_2 \textrm{PPL}$ | $\mathbb{E}[\textrm{PPL}] \ge 2^{H_{\textrm{rate}}}$ | Evalúa los LLM; $\textrm{bpc}$ normaliza entre tokenizadores |
