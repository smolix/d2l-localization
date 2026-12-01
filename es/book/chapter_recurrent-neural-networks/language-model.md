<!--en:b65ef9b9-->
# Modelos de lenguaje

<!--en:ea0d00aa-->
El teclado de un teléfono inteligente que sugiere la siguiente palabra y un sistema de reconocimiento del habla que decide si alguien dijo «to recognize speech» (reconocer el habla) o «to wreck a nice beach» (destrozar una playa bonita) necesitan la misma capacidad. En ambos casos hay que asignar una puntuación numérica que refleje hasta qué punto es plausible un pasaje de texto. Como las dos frases suenan casi idénticas, la acústica por sí sola no basta para distinguirlas. La ambigüedad se resuelve al reconocer que la primera expresión resulta natural en inglés y la segunda, extravagante. Un *modelo de lenguaje* (en inglés, language model) permite emitir ese juicio. Dada una secuencia de tokens $x_1, \ldots, x_T$ de un vocabulario $\mathcal{V}$, como los tokens BPE que construimos en la :numref:`sec_text-sequence`, el modelo estima la probabilidad conjunta $P(x_1, \ldots, x_T)$.

<!--en:cf629f3b-->
A primera vista, asignar una probabilidad a cada secuencia posible parece una tarea imposible. Incluso con nuestro modesto vocabulario de 1024 tokens, ya hay $1024^{10} \approx 10^{30}$ secuencias de longitud diez. Por fortuna, la regla de la cadena de la probabilidad (véase la :numref:`sec_sequence`) expresa esta distribución conjunta intratable, sin aproximación alguna, como un producto de probabilidades condicionales. Cada factor es la probabilidad del siguiente token dado el prefijo $x_{<t} = x_1, \ldots, x_{t-1}$:

<!--en:941cbeb7-->
Por tanto, la tarea fundamental de un modelo de lenguaje es predecir el siguiente token. Con las mismas distribuciones condicionales podemos *puntuar* una secuencia existente. Para ello, multiplicamos las probabilidades o sumamos sus logaritmos. También podemos *generar* texto nuevo. Para ello, muestreamos $x_1$, luego muestreamos $x_2$ dado $x_1$ y continuamos paso a paso. Muchas tareas se pueden plantear como la continuación de un texto. Por ejemplo, al completar el prompt «La novela corta The Time Machine es obra de», respondemos a una pregunta sobre su autoría. Este es el principio en que se basan los modelos de lenguaje de gran tamaño actuales (véase la :numref:`sec_gpt`).

<!--en:1bba1592-->
Empezamos por el estimador más sencillo de estas probabilidades condicionales. Contamos las apariciones en un corpus y estudiamos por qué falla este método. Para evaluar las mejoras de forma objetiva, introducimos la perplejidad y comparamos dos métodos clásicos de suavizado (en inglés, smoothing). Después definimos los bits por byte para comparar modelos con distintos tokenizadores en igualdad de condiciones. Por último, construimos el cargador de datos (en inglés, data loader). Este suministra secuencias tokenizadas en minilotes (en inglés, minibatch) a los modelos de lenguaje neuronales de las próximas secciones.

<!--en:39db4a36-->
## Modelos de lenguaje de $n$-gramas

<!--en:a76b6357-->
### Modelos de Markov y recuentos

<!--en:60ddaf47-->
Cada factor de la :eqref:`eq_lm_factorization` depende del prefijo completo $x_{<t}$. Por eso, el número de contextos distintos crece sin límite a medida que aumenta $t$. Al aplicar la condición de Markov (véase la :numref:`subsec_markov-models`), limitamos el contexto a los $n-1$ tokens más recientes:

<!--en:c737b2b1-->
Aunque este supuesto es sin duda rudimentario (una oración difícilmente olvida su sujeto al cabo de dos palabras), reduce a un número finito los contextos posibles. Un modelo sin contexto ($n=1$) se denomina modelo de *unigramas*. Si la predicción depende de un solo token anterior ($n=2$), hablamos de un modelo de *bigramas*. Si depende de los dos tokens anteriores ($n=3$), hablamos de un modelo de *trigramas*. Con la estimación por máxima verosimilitud (en inglés, maximum likelihood estimation), cada probabilidad condicional es un cociente de recuentos del corpus. Si denotamos por $N(\cdot)$ el número de veces que aparece una tupla de tokens en el corpus de entrenamiento, obtenemos

<!--en:546f719e-->
la fracción empírica de veces en que, tras el contexto $(x_{t-n+1}, \ldots, x_{t-1})$, apareció $x_t$. Un modelo de lenguaje de $n$-gramas es tan solo una tabla de consulta (en inglés, lookup table) que contiene estas frecuencias relativas condicionales.

<!--en:b9080919-->
Estimemos las tablas de unigramas, bigramas y trigramas a partir de *The Time Machine*. Los modelos de lenguaje neuronales que veremos más adelante en este capítulo trabajan con tokens BPE. Aquí tokenizamos la novela corta por palabras para poder examinar a simple vista los pasajes generados. Volvemos a aplicar la normalización sencilla de la :numref:`sec_text-sequence`, que conserva solo letras minúsculas. Separamos el texto por los espacios en blanco y reservamos el 10 % final para la evaluación. El vocabulario contiene todas las palabras que aparecen en la partición de entrenamiento. Representamos cada palabra del texto de evaluación que no figura en el vocabulario con el token desconocido `<unk>`.

<!--en:933be907-->
La clase `NGramLM` que definimos a continuación guarda, para cada contexto observado de $(n-1)$ tokens, un contador de los tokens que aparecieron después de ese contexto en el entrenamiento. Con estos recuentos basta para evaluar la :eqref:`eq_ngram_mle` (usaremos el atributo `alpha` más adelante, al introducir el suavizado). El método `sample` prolonga un prefijo dado. En cada paso elige el siguiente token con una probabilidad proporcional a su recuento en el contexto de los $n-1$ tokens más recientes.

<!--en:489e2b04-->
Para ver qué recogen estas tablas, consultemos el modelo de trigramas con el contexto `"the time"`, una expresión frecuente a lo largo de esta novela corta sobre viajes en el tiempo.

<!--en:188a391a-->
En la partición de entrenamiento, `"the time"` aparece 87 veces. La palabra siguiente es `"traveller"` en cerca de la mitad de los casos y `"machine"` en aproximadamente un tercio. La tabla recoge así las expresiones centrales de la novela. Sin embargo, los contextos tan frecuentes como este son la excepción. Para más de cuatro de cada cinco pares de palabras observados, la tabla de recuentos registra una sola continuación posible.

<!--en:4732c6df-->
### Muestreo a partir de modelos de $n$-gramas

<!--en:174fadf5-->
Para generar texto aplicamos directamente la :eqref:`eq_lm_factorization`. Extraemos el siguiente token de la distribución condicional correspondiente al prefijo actual, lo añadimos al prefijo y repetimos el proceso. Un texto que parece fluido puede ocultar que el modelo ha memorizado fragmentos palabra por palabra. Por eso analizamos las muestras con la función de diagnóstico `longest_copy`. La función mide la longitud del tramo consecutivo más largo del texto generado que también aparece tal cual en el conjunto de entrenamiento.

<!--en:85013ca3-->
Partimos del prefijo `"the time"` en cada modelo y generamos 25 palabras. Dejamos el generador de números aleatorios sin una semilla explícita para obtener muestras nuevas en cada ejecución.

<!--en:37b1df53-->
El modelo de unigramas genera palabras según sus frecuencias en el corpus, sin coherencia gramatical. El modelo de bigramas encadena pares de palabras que resultan plausibles por separado, pero el texto pierde el rumbo porque cada palabra depende solo de la anterior. La muestra del modelo de trigramas ya recuerda mucho al estilo de H. G. Wells.

<!--en:816a4a7f-->
Sin embargo, con un corpus de 30 000 palabras, el texto del modelo de trigramas suena a Wells en gran medida porque buena parte de ese texto *es* de Wells. La longitud del fragmento copiado más largo lo revela de inmediato. Pasa de dos o tres palabras en el modelo de unigramas a unas pocas en el de bigramas y, por lo general, a entre siete y doce palabras consecutivas en el de trigramas. Cada vez que el muestreador llega a un par de palabras que tuvo un solo sucesor en el entrenamiento, la siguiente palabra queda determinada. Así, el modelo llega a reproducir literalmente cláusulas enteras de la novela corta. El modelo enlaza fragmentos memorizados en vez de generalizar. (Cuando se estiman a partir de miles de millones de palabras, las tablas de $n$-gramas sí captan una gran variedad de estructuras sintácticas locales del inglés. Por eso sirvieron de base durante décadas para el reconocimiento del habla y la traducción automática estadística).

<!--en:301e40d4-->
### Dispersidad de los recuentos

<!--en:7f06e922-->
Esta memorización es el síntoma visible de un cuello de botella estadístico más profundo. El número de $n$-gramas *posibles* es $|\mathcal{V}|^n$ y crece exponencialmente con $n$, mientras que el número de $n$-gramas distintos presentes en un corpus crece como máximo de forma lineal con la longitud del corpus. Podemos medir directamente la dispersidad (en inglés, sparsity) que esto produce. Basta con comprobar qué fracción de los $n$-gramas del texto reservado para evaluación no apareció ni una sola vez en el entrenamiento.

<!--en:2abafb50-->
En el texto reservado para la evaluación, aproximadamente una de cada doce palabras no apareció en el entrenamiento. La mitad de los pares de palabras y casi nueve de cada diez ternas tienen un recuento de cero. Para un contexto observado, el estimador de máxima verosimilitud de la :eqref:`eq_ngram_mle` asigna probabilidad cero a cualquier $n$-grama que no apareció en el entrenamiento. Basta un solo factor nulo en la :eqref:`eq_lm_factorization` para que un pasaje entero en inglés tenga probabilidad cero, aunque sea perfectamente válido.

<!--en:d49ea02e-->
### Frecuencia de palabra y ley de Zipf

<!--en:597eb530-->
¿Por qué se vuelven dispersas tan pronto las tablas de recuentos? La causa es la marcada asimetría de la distribución de frecuencias de las palabras en el lenguaje natural. Examinemos las diez palabras más frecuentes de *The Time Machine* con la clase `Vocab` de la :numref:`sec_text-sequence`, que ordena los tokens de mayor a menor frecuencia.

<!--en:3b9c2559-->
Las diez palabras más frecuentes no revelan nada sobre los viajes en el tiempo. Son palabras funcionales, a menudo llamadas *palabras vacías* (en inglés, stop words). Entre ellas hay artículos, pronombres y preposiciones. Casi cualquier novela victoriana daría una lista prácticamente idéntica. Llama la atención la rapidez con que caen las frecuencias. La décima palabra más frecuente ya tiene una frecuencia inferior a la quinta parte de la primera. Si representamos la frecuencia en función de la posición en una escala doblemente logarítmica, la curva sigue de cerca una recta salvo en las primeras posiciones. Esta forma es característica de una ley de potencias. En concreto, la frecuencia $n_i$ de la palabra que ocupa la posición $i^\textrm{th}$ en orden de frecuencia obedece a la *ley de Zipf*:

<!--en:7713d3dc-->
donde $s$ es un exponente y $c$ es una constante. La función auxiliar `zipf_fit` estima $s$ y $c$ al ajustar una recta en escala doblemente logarítmica para las posiciones de la 10 a la 1000.

<!--en:ee26fdd4-->
Aplicamos `zipf_fit` a las frecuencias de las palabras `freqs`, obtenidas de `vocab.token_freqs`. Mostramos el exponente ajustado $s$ y superponemos la recta de la ley de potencias a la gráfica de los recuentos empíricos.

<!--en:1d29f40e-->
El exponente ajustado es cercano a 1, como observó Zipf en distintas lenguas naturales. Las distribuciones que siguen una ley de potencias tienen una cola pesada. Aunque cada palabra rara aparece pocas veces, hay tantas palabras raras distintas que, en conjunto, representan una parte considerable de cualquier texto. Para comprobar si los bigramas y los trigramas se comportan de forma similar, calculamos sus curvas de frecuencia y ajustamos sus exponentes de Zipf. Medimos también la fracción de $n$-gramas distintos que aparecen una sola vez y trazamos las tres curvas en una misma gráfica.

<!--en:1e359bbf-->
Los pares y las ternas de palabras también siguen leyes de potencias, aunque con exponentes menores (aproximadamente 0.7 y 0.5, respectivamente). Para los modelos basados en recuentos es decisivo que la cola se vuelva mucho más pesada a medida que aumenta $n$. Mientras que la mitad de las palabras distintas aparecen una sola vez, entre los trigramas distintos esto ocurre en más de nueve de cada diez casos. Para cada uno de esos trigramas, la estimación de la probabilidad se basa en una sola observación. Esta cola pesada explica la gran cantidad de trigramas del texto de evaluación que no se observaron en el entrenamiento. Cualquier modelo que estime por separado las probabilidades de cada contexto necesita una cantidad de datos que crece exponencialmente con la longitud del contexto.

<!--en:452c1ec1-->
## Perplejidad y suavizado

<!--en:0d595c81-->
### Perplejidad

<!--en:4780f5ab-->
Al examinar las tablas de recuentos, descubrimos una marcada dispersidad que las muestras generadas habían ocultado. Antes de intentar corregir estas tablas, necesitamos una métrica cuantitativa con fundamento para determinar si un cambio mejora la generalización. Un punto de partida natural es evaluar la probabilidad conjunta del texto reservado para la evaluación. Sin embargo, la probabilidad de una secuencia disminuye exponencialmente con la longitud del documento. Cualquier modelo, sea cual sea su calidad, asigna una probabilidad mucho menor a *Guerra y paz*, de Tolstoy, que a *El principito*, de Saint-Exupéry. Necesitamos una media por token.

<!--en:1192a422-->
La teoría de la información nos da esa media. En la :numref:`subsec_info_theory_basics` vimos que la pérdida de entropía cruzada de un clasificador probabilístico equivale a la *sorpresa* (en inglés, surprisal) de la etiqueta verdadera. Es el logaritmo de la probabilidad asignada a esa etiqueta, con el signo cambiado. Como el modelo de lenguaje clasifica el siguiente token en cada posición, lo evaluamos mediante la sorpresa media de los $T$ tokens de la secuencia:

<!--en:3af94cfa-->
donde $P$ es la distribución predictiva del modelo y $x_t$ es el token observado en el paso $t$. Como al calcular la media dividimos por la longitud, podemos comparar documentos de distintas longitudes. En el procesamiento del lenguaje natural se suele indicar la exponencial del valor dado por la :eqref:`eq_avg_ce_for_lm`. Esta magnitud se conoce como *perplejidad* :cite:`Jelinek.Mercer.Bahl.ea.1977`:

<!--en:0bcc4e89-->
De forma equivalente, la perplejidad es la media geométrica de los inversos de las probabilidades que el modelo asigna a los tokens observados. Un modelo que asigna una probabilidad de $1/4$ a cada token que sirve de valor objetivo alcanza una perplejidad de 4. La incertidumbre es la misma que al elegir al azar entre cuatro candidatos equiprobables. Por tanto, es natural interpretar la perplejidad como el *factor de ramificación efectivo* (en inglés, effective branching factor) del modelo por token. Tres casos límite sirven de referencia para esta escala:

<!--en:c12f668a-->
* Un modelo que siempre asigna probabilidad 1 al token observado alcanza la perplejidad mínima posible de 1.

<!--en:d7d203d9-->
* Basta con que un modelo asigne probabilidad 0 a un solo token observado para que su perplejidad sea infinita.

<!--en:f8024e04-->
* Un modelo de referencia que usa la distribución uniforme sobre el vocabulario alcanza una perplejidad de $|\mathcal{V}|$. Para que un modelo sea útil, su perplejidad debe quedar por debajo de ese valor.

<!--en:b37ad5bc-->
Nuestros modelos de $n$-gramas estimados por máxima verosimilitud y sin suavizado caen de inmediato en el segundo caso. Como asignan probabilidad cero a cada $n$-grama ausente del entrenamiento, basta un solo trigrama nuevo en el texto de validación para que la perplejidad sea infinita. Para poder evaluar y comparar los modelos basados en recuentos, primero debemos *suavizar* los recuentos para eliminar los ceros.

<!--en:07b230ca-->
### Suavizado de Laplace

<!--en:731a7653-->
La solución clásica es el *suavizado de Laplace*, también llamado suavizado por adición de $\alpha$. Consiste en sumar una constante positiva $\alpha > 0$ a cada recuento y sumar $\alpha |\mathcal{V}|$ al denominador para que la distribución resultante siga normalizada:

<!--en:77add483-->
Ahora cada $n$-grama que no apareció en el entrenamiento recibe una probabilidad pequeña pero positiva. Para cualquier contexto que nunca se haya observado, el modelo usa por defecto la distribución uniforme con probabilidad $1/|\mathcal{V}|$ para cada token. La idea precede en dos siglos al modelado del lenguaje. Laplace la introdujo con $\alpha = 1$ para estimar la probabilidad de que el sol salga mañana, dado que hasta ahora ha salido todos los días.

<!--en:9e5c7f0e-->
Añadamos primero el método `prob` a `NGramLM` para aplicar el suavizado de Laplace. El método implementa la :eqref:`eq_laplace_smoothing` con la constante de suavizado `alpha` que almacena el modelo.

<!--en:b62afb89-->
Con `prob` ya definido, `eval_nll` suma las contribuciones de cada token de la secuencia a la log-verosimilitud negativa (en inglés, negative log-likelihood). Así podemos calcular la perplejidad en el texto de validación `words_val` para cada orden de los modelos de $n$-gramas.

<!--en:b397eda4-->
Con el suavizado de Laplace, el modelo de trigramas, que generaba las muestras más convincentes, obtiene con diferencia la *peor* perplejidad de validación. El modelo de bigramas apenas mejora la perplejidad del de unigramas. La dispersidad de los recuentos explica ambos resultados. Como el 87 % de los trigramas de validación no aparecieron en el entrenamiento, el modelo de trigramas suele producir estimaciones casi uniformes. Tampoco basta con ajustar $\alpha$. Incluso con el valor óptimo de $\alpha$ del ejercicio :exref:`ex_language-model-smoothing-constant`, la perplejidad del modelo de trigramas sigue por encima de 2400. La fluidez de las muestras resultó ser un indicador engañoso de la capacidad de generalización.

<!--en:a909f686-->
Estos resultados revelan los dos defectos principales del suavizado de Laplace. Primero, para un mismo contexto reparte la masa de probabilidad por igual entre todos los sucesores no observados, sin tener en cuenta lo plausible que es cada palabra en general. Segundo, no recurre a contextos más cortos. Así, para ese contexto la estimación de un trigrama no observado es la misma tanto si sus dos últimas palabras forman un bigrama frecuente como si forman un par poco plausible.

<!--en:a56a15c9-->
### Suavizado de Kneser–Ney

<!--en:e612c040-->
El suavizado de Kneser–Ney :cite:`Kneser.Ney.1995`, en la formulación interpolada de :citet:`Chen.Goodman.1999`, corrige ambos defectos y durante dos décadas dio lugar al mejor modelo de lenguaje basado en recuentos. Denotemos por $u$ un contexto de $n-1$ tokens, por $w$ el token siguiente y por $u'$ el contexto más corto que se obtiene al eliminar el token más antiguo de $u$. El método combina tres ideas que se complementan.

<!--en:69ac1cd8-->
La primera idea es el *descuento absoluto* (en inglés, absolute discounting). Los recuentos empíricos sobreestiman sistemáticamente las frecuencias reales de los sucesos raros. Un $n$-grama que apareció una sola vez en el entrenamiento aparecerá, en promedio, menos de una vez en una nueva muestra del mismo tamaño. Esto se debe al sesgo de selección entre los numerosos $n$-gramas raros. Al restar un descuento fijo $0 < D < 1$ a cada recuento distinto de cero, corregimos este sesgo al alza. La corrección tiene mayor efecto en los recuentos pequeños, donde la distorsión es mayor. En total, el descuento libera una masa de probabilidad de $D\,S(u)/N(u)$ en el contexto $u$, donde $S(u)$ es el número de tokens distintos que se observaron inmediatamente después de $u$ en el entrenamiento.

<!--en:ff6c7e41-->
La segunda idea es la *interpolación*. La masa que libera el descuento se asigna a la estimación de orden inmediatamente inferior $P_\textrm{KN}(w \mid u')$ en vez de repartirse de manera uniforme. Esta estimación se define de forma recursiva con la misma regla en cada orden, hasta llegar a la distribución uniforme $1/|\mathcal{V}|$ como caso base:

<!--en:507c0a9a-->
Con esta regla recursiva, la estimación para un contexto frecuente depende principalmente de sus propios recuentos empíricos. Si el contexto apareció con muchos sucesores distintos, la estimación da más peso al contexto más corto. Esto refleja la intuición de que un contexto con muchas continuaciones observadas también tiene mayor probabilidad de admitir continuaciones nuevas. Si un contexto $u$ nunca apareció en el entrenamiento, toda la masa de probabilidad pasa directamente al orden inferior y se cumple $P_\textrm{KN}(w \mid u) = P_\textrm{KN}(w \mid u')$.

<!--en:01548614-->
La tercera idea cambia *qué* se cuenta en los órdenes inferiores. Usamos la distribución de orden inferior principalmente para puntuar palabras que nunca aparecieron en el contexto más largo. Por eso, lo que debe medir es la facilidad con que una palabra aparece en contextos *nuevos*, en vez de su frecuencia bruta en el corpus. En el texto de entrenamiento, `"traveller"` aparece 49 veces, pero solo después de dos palabras distintas (`"time"` 48 veces y `"real"` una vez). En cambio, `"said"` aparece 76 veces tras 48 palabras distintas. Si usáramos la frecuencia bruta de los unigramas en un contexto desconocido, asignaríamos erróneamente a `"traveller"` una probabilidad casi tan alta como a `"said"`. Contar los predecesores distintos permite reconocer que `"traveller"` rara vez aparece sin `"time"`. (El ejemplo clásico en el procesamiento del lenguaje natural es `"Francisco"`, una palabra frecuente en las noticias, casi siempre precedida de `"San"`.) Por eso, en cada orden inferior al máximo, Kneser–Ney sustituye $N(u, w)$ por el *recuento de continuación* (en inglés, continuation count), es decir, el número de tokens distintos que preceden a $(u, w)$ en el entrenamiento. A partir de esos recuentos de continuación se calculan de forma análoga $N(u)$ y $S(u)$.

<!--en:6bda739e-->
Además, el parámetro de descuento $D$ admite una estimación sencilla en forma cerrada que dedujeron :citet:`Ney.Essen.Kneser.1994`. En cada orden se obtiene $D = c_1 / (c_1 + 2 c_2)$, donde $c_1$ y $c_2$ indican cuántos $n$-gramas distintos de ese orden tienen un recuento de exactamente uno o exactamente dos, respectivamente. En los órdenes inferiores al máximo se usan los recuentos de continuación.

<!--en:ee9a8339-->
La función `kneser_ney` que aparece a continuación implementa por completo la :eqref:`eq_kneser_ney`. Primero cuenta los $n$-gramas de orden máximo. Para cada orden inferior, obtiene los recuentos de continuación a partir de las tuplas distintas del orden inmediatamente superior. Luego calcula $N(u)$, $S(u)$ y $D$ y aplica la regla recursiva a lo largo de una secuencia de tokens. Devuelve la log-probabilidad (en nats) de cada token dado el prefijo disponible.

<!--en:4de59dac-->
Antes de evaluar toda la partición de validación, veamos cómo funciona Kneser–Ney con el contexto que ya conocemos, `"the time"`. A continuación mostramos el descuento $D$ de los trigramas y comparamos las probabilidades que asignan los métodos de Kneser–Ney y de Laplace a tres posibles continuaciones. La primera es `"traveller"`, que siguió a `"the time"` en 47 de las 87 apariciones de ese contexto en el entrenamiento. Las otras dos nunca siguieron a ese contexto en el entrenamiento y son `"was"` y `"filby"`.

<!--en:2a2d8957-->
El descuento de los trigramas es de aproximadamente $0.9$. Al restar casi una unidad del recuento de cada trigrama observado, se refleja el elevado nivel de ruido de los recuentos iguales a uno. Para un trigrama frecuente con un recuento de 47, restar $0.9$ apenas cambia la estimación. Así, la probabilidad de `"traveller"` se mantiene cerca de su frecuencia empírica de $47/87$, mientras que el suavizado de Laplace dispersa casi un tercio de esa masa por todo el vocabulario. La diferencia es aún más marcada en las continuaciones no observadas. El suavizado de Laplace asigna la misma probabilidad a `"was"` y a `"filby"`. Kneser–Ney tiene en cuenta que `"was"` aparece tras contextos muy variados y `"filby"` en muy pocos. Por eso, sus probabilidades difieren en más de un orden de magnitud. Midamos cuánto se reduce la perplejidad en el texto de validación.

<!--en:de24ffdd-->
Con Kneser–Ney se invierte por completo la ordenación de los modelos. Incluso su modelo de unigramas supera al de Laplace y el de bigramas reduce la perplejidad aproximadamente a la mitad. El de trigramas supera a los demás modelos basados en recuentos. Para los trigramas no observados, pasa gradualmente a estimaciones bien calibradas de bigramas y unigramas basadas en recuentos de continuación, con lo que evita recurrir a una estimación uniforme. Sin embargo, la mejora del modelo de trigramas respecto al de bigramas es modesta. Como la mayoría de los trigramas de validación nunca aparecieron en el entrenamiento, el modelo de trigramas recurre al de bigramas en la mayoría de las posiciones. La prueba decisiva para un modelo de lenguaje es alcanzar una perplejidad baja en texto *no observado*. La perplejidad será la principal métrica de referencia para evaluar los modelos neuronales que veremos a continuación.

<!--en:902dd94e-->
Aun así, Kneser–Ney comparte una limitación fundamental con todos los métodos basados en recuentos. El suavizado redistribuye masa de probabilidad hacia las combinaciones con recuento cero, pero no puede inferir cuáles de esas combinaciones son semánticamente plausibles. Una tabla de recuentos trata cada token como un símbolo indivisible y ajeno a los demás. Por eso no puede reconocer que `"cat"` y `"feline"` comparten funciones sintácticas y semánticas. Tampoco distingue entre la frase inocua `"I want to eat, grandma"` y la alarmante `"I want to eat grandma"`. Para compartir información estadística entre palabras y contextos afines, necesitamos aprender representaciones continuas. Por eso recurriremos a las redes neuronales en la :numref:`sec_rnn`.

<!--en:61bb8a82-->
### Bits por byte

<!--en:2734e2e1-->
La perplejidad tiene una limitación fundamental: depende de la tokenización elegida. En cada paso, un modelo de caracteres elige entre 27 símbolos y uno de palabras elige entre miles. Por eso, sus valores de perplejidad están en escalas completamente distintas y no se pueden comparar directamente. Sin embargo, la tokenización es una decisión interna de diseño (:numref:`sec_text-sequence`) y una métrica de evaluación justa debe ser invariante a esa elección. Basta con cambiar el denominador. En vez de dividir la sorpresa total por el número de tokens, la dividimos por el número de *bytes* del texto de evaluación, una cantidad que depende solo del texto. Si medimos la sorpresa en bits (con logaritmos en base 2), obtenemos los *bits por byte* (bpb):

<!--en:32a6a3d4-->
donde $B$ es la longitud del texto de evaluación en bytes con codificación UTF-8. Los bits por byte tienen una interpretación directa como tasa de compresión sin pérdida. En combinación con un codificador aritmético, un modelo que alcanza $\textrm{bpb}$ bits por byte comprime el texto hasta una fracción $\textrm{bpb}/8$ de su tamaño original en bytes.

<!--en:577da165-->
Para comparar directamente la perplejidad y los bits por byte, ajustamos modelos de trigramas al mismo texto de entrenamiento normalizado, primero con suavizado de Laplace y después con suavizado de Kneser–Ney. Usamos tres tokenizaciones: por caracteres, por palabras y con un vocabulario BPE de 1024 tokens. Para obtener este vocabulario, entrenamos el tokenizador de la :numref:`sec_text-sequence` con la partición de entrenamiento normalizada. Para que la comparación sea justa, hay que tener en cuenta un detalle. Cuando el modelo de palabras predice `<unk>`, aún no ha especificado *qué* palabra fuera del vocabulario apareció. Para codificar sin pérdida el texto de validación, el modelo debe codificar cada palabra desconocida letra por letra. Por eso sumamos $\log_2 27$ bits por cada letra y otros tantos por el espacio final. Ese es el costo por carácter si asignamos la misma probabilidad a cada uno de los 27 símbolos del texto normalizado.

<!--en:70815cf7-->
Si comparamos los tres modelos con suavizado de Laplace por sus valores de perplejidad, la diferencia entre los extremos supera los dos órdenes de magnitud. En bits por byte, los tres resultados quedan a menos de un tercio de bit entre sí. El modelo de caracteres, que parecía llevar una gran ventaja en perplejidad, pierde el primer puesto. Para un orden de Markov $n$ fijo, los tokens que representan unidades más grandes abarcan tramos más largos de texto. Dos palabras de contexto abarcan unos diez caracteres anteriores, mientras que dos caracteres apenas cubren una sílaba. El modelo de palabras ocuparía el primer puesto si no tuviera que codificar letra por letra las palabras fuera del vocabulario. Ese costo añade unos $0.6$ bits por byte y lo deja en último lugar con el suavizado de Laplace. La BPE sobre bytes evita por completo la penalización por elementos fuera del vocabulario (OOV) y consigue la mejor compresión. Esta es otra razón por la que los modelos de lenguaje modernos adoptan la tokenización de subpalabras.

<!--en:9cbe8956-->
En la última columna, el suavizado de Kneser–Ney ahorra más de medio bit por byte tanto en el modelo de trigramas BPE como en el de trigramas de palabras. En el modelo de trigramas de caracteres, el resultado apenas cambia. Con solo 27 símbolos, muy pocos trigramas de caracteres están ausentes del entrenamiento y el suavizado tiene poco efecto. Con unos $1.9$ bits por byte, el modelo de trigramas BPE con suavizado de Kneser–Ney es el mejor modelo de referencia basado en recuentos.

<!--en:426b3e15-->
Por tanto, los bits por byte son la métrica estándar para comparar modelos de lenguaje modernos con vocabularios distintos (por ejemplo, un modelo con un vocabulario de 50 000 tokens y otro con uno de 200 000). Tres referencias ayudan a interpretar la escala. En sus experimentos clásicos de predicción con participantes humanos, Shannon estimó que la entropía del inglés impreso era de aproximadamente 1 bit por carácter :cite:`Shannon.1951`. Los modelos de lenguaje neuronales modernos comprimen textos diversos de la web a mucho menos de 1 bit por byte. Los modelos basados en recuentos de esta sección se sitúan aproximadamente entre $1.9$ y $2.8$ bits por byte.

<!--en:5a5d5b73-->
## Partición de secuencias

<!--en:ee371335-->
Los modelos neuronales de lenguaje de las próximas secciones reciben minilotes (en inglés, minibatches) de subsecuencias de tokens BPE de longitud fija. El tokenizador de la :numref:`sec_text-sequence` produce esos tokens. Construyamos ahora el pipeline de datos.

<!--en:004ac7b6-->
Imaginemos el corpus tokenizado como una sola secuencia continua de identificadores de token $x_1, x_2, x_3, \ldots$. Una ventana de entrada de longitud $T$ que comienza en el índice $t$ contiene $x_t, \ldots, x_{t+T-1}$. La ventana de valores objetivo tiene la misma longitud y empieza un token más a la derecha ($x_{t+1}, \ldots, x_{t+T}$). Al recorrer la ventana de entrada, el modelo predice el siguiente token en cada posición. Así, cada ventana aporta $T$ valores objetivo para la predicción supervisada del siguiente token. Cualquier posición del corpus, salvo las de los últimos $T$ tokens, sirve de inicio para una ventana válida. Dos ventanas consecutivas comparten todas las posiciones menos una (:numref:`fig_lang_model_data`). Durante el entrenamiento, formamos minilotes con ventanas elegidas al azar para conseguir el barajado que requiere el descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD).

<!--en:ba53549f-->
![Las dos primeras ventanas de entrada de longitud $T = 5$ al comienzo de la secuencia de tokens BPE de *The Time Machine* (␣ indica un espacio inicial). Cada ventana de valores objetivo empieza un token después que la ventana de entrada correspondiente. Dos ventanas consecutivas comparten todas las posiciones menos una. Cada minilote reúne ventanas elegidas al azar.](../img/mdl-rnn-partitioning.svg)

<!--en:1025ad20-->
El siguiente constructor de `TimeMachine` implementa el pipeline de datos. Descarga la novela corta, entrena el tokenizador BPE de la :numref:`sec_text-sequence` y codifica el texto como una secuencia de identificadores enteros. Después, apila todas las ventanas superpuestas de longitud `num_steps` en dos arrays alineados, uno de entradas (`X`) y otro de valores objetivo (`Y`). En el modo BPE, el constructor guarda el tokenizador entrenado en `data.tokenizer` y en `data.vocab`, de modo que podamos recuperar el texto a partir de los identificadores. En ambos modos de tokenización podemos consultar el tamaño del vocabulario con `len(data.vocab)`.

<!--en:0013d7d6-->
Los arrays de MXNet almacenan números de tipo float32 salvo que se indique otro tipo. Por eso, el constructor de MXNet especifica que los identificadores de los tokens deben ser enteros.

<!--en:c72f1753-->
Reservamos las primeras `num_train` ventanas para el entrenamiento y `num_val` ventanas posteriores para la validación. Como las ventanas consecutivas comparten casi todos sus tokens, las que siguen inmediatamente a la partición de entrenamiento contendrían tokens que ya aparecieron como valores objetivo durante el entrenamiento. Para evitar la fuga de datos (en inglés, data leakage) por superposición entre las dos particiones, descartamos `num_steps` ventanas en el límite entre ambas. Durante la validación, recorremos los minilotes en orden, sin barajarlos.

<!--en:cdd0d6f8-->
Cada minilote consta de dos tensores de enteros de forma (`batch_size`, `num_steps`). Al decodificar una fila de ejemplo, comprobamos que `X` contiene la prosa de Wells y que la fila correspondiente de `Y` empieza exactamente un token más adelante en el texto.

<!--en:11e057a8-->
Una ventana de tokens BPE aporta mucho más contexto del que puede aprovechar una tabla de recuentos. Con las tablas de recuentos de palabras, los datos ya resultaban insuficientes con solo dos palabras de contexto. En la próxima sección, dedicada a las redes neuronales recurrentes, sustituiremos las tablas de consulta por una red neuronal que aprende a comprimir un prefijo de longitud arbitraria en un estado oculto (en inglés, hidden state).

<!--en:30ac03ff-->
## Resumen

<!--en:12388241-->
Un modelo de lenguaje asigna probabilidades a secuencias de tokens. La regla de la cadena de la probabilidad reduce esta tarea a la predicción del siguiente token, de modo que el mismo modelo sirve tanto para puntuar como para generar texto. Bajo el supuesto de Markov, los modelos de $n$-gramas estiman las probabilidades del siguiente token directamente a partir de los recuentos del corpus. Son fáciles de construir y pueden generar muestras con fluidez local. Sin embargo, el número de contextos posibles crece de forma exponencial y las frecuencias presentan las colas pesadas propias de la ley de Zipf. Por eso, la mayoría de los $n$-gramas observados aparecen una sola vez y los modelos tienden a memorizar el texto, lo que limita su capacidad de generalización. La perplejidad es la exponencial de la entropía cruzada media por token y mide el factor de ramificación efectivo del modelo. En el texto de validación, esta métrica pone de manifiesto el bajo rendimiento de los modelos de trigramas con suavizado de Laplace. El suavizado de Kneser–Ney interpolado aplica un descuento a los recuentos observados y redistribuye la masa de probabilidad liberada según los recuentos de continuación de orden inferior. Así se obtienen los mejores modelos basados en recuentos. Aun así, el método sigue sin poder generalizar entre tokens de significado afín. Como la perplejidad depende de la granularidad del vocabulario, expresamos la tasa de compresión en bits por byte para comparar modelos con distintos tokenizadores en una unidad común. Para preparar los datos que recibirán los modelos neuronales de lenguaje de las próximas secciones, convertimos el corpus tokenizado con BPE en pares de ventanas de longitud fija, una de entrada y otra de valores objetivo. Los pares consecutivos se superponen. Dejamos una separación entre las particiones de entrenamiento y validación para evitar la fuga de datos por esa superposición.

<!--en:2294243a-->
## Ejercicios

<!--en:30a1fcba-->
1. **Almacenamiento denso frente a almacenamiento disperso.** Considere un modelo de 5-gramas con un vocabulario de $|\mathcal{V}| = 50{,}000$ tokens que representan palabras.
    1. ¿Cuántos elementos contiene una tabla densa de las probabilidades condicionales de la :eqref:`eq_ngram_mle`?
    1. Suponga ahora que solo se almacenan los 5-gramas observados en un corpus de un billón de tokens, a razón de 16 bytes por elemento. ¿Cuánta memoria se necesita como máximo? ¿Qué fracción de todos los 5-gramas posibles cubre la tabla?
    1. El vocabulario de palabras de la :numref:`subsec_markov-models-and-n-grams` tiene $|\mathcal{V}| = 4{,}316$ entradas. El código de esa sección muestra el número de trigramas de palabras distintos que aparecen en el texto de entrenamiento. ¿Qué fracción de todos los trigramas posibles aparece en el entrenamiento? ¿Qué fracción de los trigramas de validación aparece en el entrenamiento? A la luz de estos resultados, ¿es la cobertura calculada en (b) una buena estimación de la frecuencia con que una consulta sobre texto nuevo encuentra en la tabla el 5-grama consultado?

<!--en:fcd0f1f2-->
1. [code] **Constante de suavizado.** Para los modelos de unigramas, bigramas y trigramas de palabras, haga un barrido de valores de $\alpha$ en la :eqref:`eq_laplace_smoothing`. Use los 19 valores $\alpha = 10^{k/4}$ para $k = -16, -15, \ldots, 2$ y represente la perplejidad de validación en función de $\alpha$ con el eje horizontal en escala logarítmica.
    1. ¿Cómo cambia el valor óptimo de $\alpha$ con $n$ y por qué?
    1. Ordene los tres modelos por su perplejidad de validación, cada uno con su valor óptimo de $\alpha$. ¿En qué difiere esta ordenación de la que se muestra en la :numref:`subsec_perplexity` con el valor predeterminado $\alpha = 0.01$ de `NGramLM`?
   :exlabel:`ex_language-model-smoothing-constant`

<!--en:1e5fc863-->
1. **Perplejidad con frecuencias desiguales.** En un corpus de entrenamiento con diez símbolos, uno ocupa el 91 % de las posiciones y cada uno de los otros nueve ocupa el 1 %.
    1. Calcule la perplejidad del modelo de unigramas estimado a partir de este corpus en un texto de prueba largo extraído de la misma distribución. ¿Cómo se compara el resultado con el tamaño del vocabulario, que es de diez símbolos?
    1. El modelo de unigramas de palabras de la :numref:`subsec_perplexity` elige entre miles de palabras distintas. Lea el valor de su perplejidad de validación e interprételo como el número efectivo de opciones equiprobables. Explique con la ley de Zipf de la :eqref:`eq_zipf_law` por qué ese número es mucho menor que $|\mathcal{V}|$.

    *Adaptado de Daniel Jurafsky y James H. Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), borrador de la tercera edición, ejercicio 3.12.*

<!--en:ab398937-->
1. **Ventanas superpuestas.** `d2l.TimeMachine` construye una fila de `num_steps + 1` tokens consecutivos por cada posición inicial posible en el corpus. Los primeros `num_steps` tokens de cada fila forman una fila de `X` y los últimos `num_steps` tokens forman la fila correspondiente de `Y`. Las primeras `num_train` filas se destinan al entrenamiento, las siguientes `num_steps` filas se descartan y las `num_val` filas posteriores se destinan a la validación (:numref:`subsec_partitioning-seqs`). Tome `num_steps=32`, `num_train=10000` y `num_val=5000`.
    1. Si cuenta tanto los tokens de entrada como los que sirven de valores objetivo, ¿qué posiciones del corpus abarcan las filas de entrenamiento y cuáles abarcan las de validación? ¿Cuántas posiciones compartirían ambas particiones si no se descartara ninguna fila? ¿Por qué daría esto una puntuación de validación artificialmente alta?
    1. ¿Cuántas veces por época sirve como valor objetivo un token situado en el interior del intervalo de entrenamiento?
    1. ¿Cuántas ventanas se obtienen al dividir el corpus completo, de unos 66 000 tokens, en ventanas de 32 tokens sin superposición? Compare esta partición con las 10 000 filas superpuestas de entrenamiento tanto por el número de ventanas como por el número de posiciones distintas del corpus que abarcan.

<!--en:79f73761-->
1. [code] **Normalización de secuencias de distintas longitudes.** ● `NGramLM` no tiene token de fin de secuencia. Entrene un modelo de bigramas `NGramLM` con $\alpha = 1$ y `vocab_size=3` a partir de una cadena corta formada con un vocabulario de tres símbolos. Use `prob` y la regla de la cadena de la :eqref:`eq_lm_factorization` para sumar las probabilidades de todas las secuencias de longitud 2 y, por separado, las de todas las secuencias de longitud 3.
    1. ¿Cuánto vale cada suma? ¿Qué indican ambas sumas sobre el modelo como distribución de probabilidad sobre secuencias cuya longitud no se fija de antemano?
    1. Añada un token de fin de secuencia al vocabulario, de modo que `vocab_size=4`, y agréguelo al final de la cadena de entrenamiento. Considere completa una secuencia en cuanto el modelo emita ese token. Demuestre que las probabilidades de todas las secuencias completas suman ahora exactamente uno. ¿Qué propiedad del modelo garantiza que la masa de probabilidad del conjunto de secuencias que nunca terminan sea cero?

    *Adaptado de Daniel Jurafsky y James H. Martin, [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/), borrador de la tercera edición, ejercicio 3.5.*

<!--en:8242db42-->
1. [code] **Trigramas observados y no observados.** ● Divida las posiciones del texto de validación, desde la tercera palabra en adelante, en dos grupos según si el trigrama de palabras que termina en cada posición apareció o no en el entrenamiento. Para cada modelo de palabras, el de bigramas y el de trigramas, use el mejor $\alpha$ obtenido en el barrido de valores del ejercicio :exref:`ex_language-model-smoothing-constant`. Calcule la log-verosimilitud negativa media de cada modelo en cada grupo. ¿En qué grupo es mejor el modelo de trigramas? ¿Cómo aprovecha esta diferencia el suavizado de Kneser–Ney de la :eqref:`eq_kneser_ney`?

<!--en:d7dcec1c-->
[Discusiones](https://d2l.discourse.group/t/117)

<!--en:7c88790f-->
[Discusiones](https://d2l.discourse.group/t/118)

<!--en:561d9376-->
[Discusiones](https://d2l.discourse.group/t/1049)

<!--en:08430c7a-->
[Discusiones](https://d2l.discourse.group/t/18012)

<!--en:80d3c89f-->
Modelos de lenguaje, perplejidad y bits por byte<br>**factorización mediante la regla de la cadena de la probabilidad · estimación por máxima verosimilitud (MLE) para n-gramas · ley de Zipf · perplejidad · suavizado de Laplace frente al de Kneser–Ney · bits por byte · ventanas deslizantes**

<!--en:eddb29b8-->
::: {.slide title="El problema central del modelado estadístico del lenguaje"}

<!--en:412fafa0-->
[Motivación y regla de la cadena de la probabilidad]{.kicker}

<!--en:06fe742c-->
- **Cómo abordar las $10^{30}$ secuencias posibles:** Con un vocabulario de 1024 tokens hay $1024^{10} \approx 10^{30}$ secuencias de longitud 10. La regla de la cadena de la probabilidad reduce la estimación de la probabilidad conjunta a un problema de clasificación para predecir el siguiente token en cada paso $t$.

<!--en:3a388259-->
- **Una distribución, dos operaciones:** Con las distribuciones condicionales $P(x_t \mid x_{<t})$ se pueden **puntuar** pasajes candidatos (p. ej., para distinguir frases homófonas en el reconocimiento automático del habla, ASR) y **generar** texto nuevo mediante muestreo ancestral de izquierda a derecha.

<!--en:1a7782c6-->
::: {.slide title="Truncamiento del contexto según Markov y máxima verosimilitud para n-gramas"}

<!--en:52a1f49e-->
[Modelos de lenguaje basados en recuentos]{.kicker}

<!--en:4068f894-->
Como el prefijo completo $x_{<t}$ crece sin límite, un **modelo de lenguaje de $n$-gramas** aplica una aproximación de Markov de orden $(n - 1)^\textrm{th}$ y estima cada probabilidad condicional mediante el cociente empírico de los recuentos $N(\cdot)$ del corpus de entrenamiento:

<!--en:f991a26f-->
- **Órdenes $n = 1, 2, 3$:** Unigrama ($n = 1$, sin contexto), bigrama ($n = 2$, 1 token anterior) y trigrama ($n = 3$, 2 tokens anteriores)

<!--en:083c66bf-->
- **Expresiones locales y continuaciones deterministas:** Tras `"the time"` ($N = 87$), el modelo de trigramas de palabras asigna una probabilidad de $0.54$ a `"traveller"` y de $0.31$ a `"machine"`. Sin embargo, **el $84\%$ de los pares de palabras observados en el entrenamiento tiene una única continuación posible según la tabla de recuentos**.

<!--en:72b9e203-->
::: {.slide title="Modelos de n-gramas basados en recuentos: construcción y muestreo"}

<!--en:c8bf2621-->
[Implementación desde cero]{.kicker}

<!--en:f6ad2b70-->
`NGramLM` asocia a cada contexto observado de $(n - 1)$ tokens un `Counter` que cuenta las apariciones de cada token sucesor:

<!--en:8a28df16-->
::: {.slide title="La ilusión de fluidez por memorización en los n-gramas de orden superior"}

<!--en:d03584e4-->
[Inspección cualitativa de las muestras frente a generalización real]{.kicker}

<!--en:5a8f9715-->
Para comprobar si la fluidez de las muestras se debe a la generalización o a la copia literal, `longest_copy` mide la longitud del tramo consecutivo más largo del texto generado que también aparece tal cual en el texto de entrenamiento:

<!--en:dfa57feb-->
**Por qué puede engañar la inspección de las muestras:** El modelo de unigramas genera palabras inconexas y el de bigramas encadena pares plausibles en su contexto inmediato. El texto del modelo de trigramas se parece mucho al de H. G. Wells **porque suele copiar literalmente tramos de 7 a 12 palabras consecutivas**. El siguiente token queda determinado cada vez que el muestreador llega a un par con una única continuación registrada. Esto ocurre con el $84\%$ de los pares observados en el entrenamiento.

<!--en:53e06b39-->
::: {.slide title="Dispersidad y crecimiento exponencial del número de contextos"}

<!--en:160996a8-->
[Cuello de botella estadístico de las tablas de recuentos]{.kicker}

<!--en:8ad9398e-->
¿Por qué los modelos de $n$-gramas de orden superior se limitan a memorizar el texto de entrenamiento y fallan con el texto de evaluación? El número de $n$-gramas *posibles* es $|\mathcal{V}|^n$ y crece exponencialmente con el orden. El número de combinaciones distintas observadas crece como máximo de forma lineal con la longitud del corpus:

<!--en:57bbbada-->
- **Recuentos nulos generalizados en el texto de evaluación:** En el $10\%$ final de *The Time Machine*, el $8.4\%$ de los unigramas de palabras (representados por `<unk>`), el $51.5\%$ de los bigramas de palabras y **el $87.0\%$ de los trigramas de palabras** no aparecieron en la partición de entrenamiento.

<!--en:ed4c65be-->
- **Complejidad de almacenamiento:** En vez de reservar memoria para un array denso de $|\mathcal{V}|^n$ elementos ($4316^3 \approx 8 \times 10^{10}$ elementos), la tabla hash anidada `self.cont[ctx][token]` solo almacena los $n$-gramas con recuento distinto de cero en el entrenamiento.

<!--en:1370743d-->
- **Probabilidad nula para todo el pasaje:** Con la estimación por máxima verosimilitud ($\hat{P} = N(\text{trigram}) / N(\text{bigram})$), un $n$-grama ausente del entrenamiento cuyo contexto sí se observó recibe probabilidad $0$. Basta uno de esos trigramas para que la probabilidad de todo el pasaje de validación sea $\prod_{t=1}^T \hat{P}(x_t \mid x_{<t}) = 0$.

<!--en:4357e78e-->
::: {.slide title="Ley de potencias de Zipf para las frecuencias de palabras en el lenguaje natural"}

<!--en:05986183-->
[Estadística del lenguaje natural]{.kicker}

<!--en:5e5f833c-->
Las tablas de recuentos se vuelven dispersas tan rápido porque la distribución de las frecuencias de palabras en el lenguaje natural es muy asimétrica. Estas frecuencias siguen la **ley de potencias de Zipf** en las posiciones $i = 1, 2, \ldots, |\mathcal{V}|$:

<!--en:d5fef681-->
- **Predominio de las palabras vacías:** Las 10 palabras más frecuentes (*the, I, and, of, a, to, was, in, that, my*) son palabras funcionales. La palabra que ocupa la posición 10 (`'my'`, $440$) tiene una frecuencia aproximadamente $5\times$ menor que la de la posición 1 (`'the'`, $2{,}261$).

<!--en:8c864e35-->
- **Pendiente en escala doblemente logarítmica:** El ajuste de una recta para las posiciones $10\text{--}1000$ da un exponente de Zipf de $s = 1.04 \approx 1$.

<!--en:a218c335-->
::: {.slide title="Colas pesadas de los unigramas a los trigramas: predominio de los casos con una sola aparición"}

<!--en:6fff9261-->
[Aumento de la dispersidad según la ley de Zipf]{.kicker}

<!--en:4fc832a4-->
Al representar en una misma gráfica de escala doblemente logarítmica la frecuencia en función de la posición para los unigramas, bigramas y trigramas de palabras, se observa cómo se aplanan las colas de las distribuciones. En ellas predominan cada vez más los casos con una sola aparición ($N = 1$) a medida que aumenta $n$:

<!--en:172bddaa-->
- **Disminución del exponente de Zipf:** El exponente pasa de $s = 1.04$ para los unigramas a $s = 0.69$ para los bigramas y a $s = 0.47$ para los trigramas.

<!--en:272dd8a1-->
- **Fuerte aumento de los casos con una sola aparición:** En *The Time Machine*, **el $52\%$ de las palabras distintas**, **el $82\%$ de los bigramas distintos** y **el $95\%$ de los trigramas distintos** aparecen *una sola vez* en todo el corpus.

<!--en:10bd0129-->
- **Consecuencia:** Si se estiman por separado las probabilidades para cada tupla de contexto, el tamaño del corpus necesario crece exponencialmente con cada token que se añade al contexto.

<!--en:97d19d6b-->
::: {.slide title="Perplejidad: factor de ramificación efectivo por token"}

<!--en:d2d03114-->
[Métrica de evaluación cuantitativa]{.kicker}

<!--en:97c865eb-->
- **Factor de ramificación efectivo:** Si se asigna una probabilidad de $1/k$ a cada token que sirve de valor objetivo, se obtiene $\textrm{PPL} = k$. La incertidumbre es la misma que al lanzar un dado equilibrado de $k$ caras en cada paso.

<!--en:66f0631d-->
- **Valores de referencia:** La perplejidad vale $\textrm{PPL} = 1$ con un oráculo determinista que siempre acierta, vale $|\mathcal{V}|$ con una distribución predictiva uniforme y llega a $\infty$ si algún token de prueba recibe probabilidad $0$.

<!--en:8d42b5a7-->
::: {.slide title="Suavizado de Laplace (por adición de α) y casos en que falla"}

<!--en:7a28ba67-->
[Suavizado clásico de recuentos]{.kicker}

<!--en:379af587-->
El **suavizado de Laplace (por adición de $\alpha$)** elimina las probabilidades nulas al sumar un pseudorrecuento $\alpha > 0$ al numerador de cada $n$-grama y $\alpha|\mathcal{V}|$ al denominador del contexto:

<!--en:b3eb89a2-->
- **Paradoja de la fluidez frente a la perplejidad:** Con el suavizado de Laplace ($\alpha = 0.01$), el modelo de trigramas es el que generó las muestras más parecidas a la prosa de Wells, pero obtiene la **peor perplejidad en validación ($2{,}481.4$ frente a $753.6$ para el modelo de bigramas)**.

<!--en:df1412c7-->
- **Por qué falla el suavizado de Laplace con $n = 3$:** Como el $87\%$ de los trigramas de validación no apareció en el entrenamiento, el suavizado de Laplace da estimaciones casi uniformes en la mayoría de las posiciones de validación. Cuando tampoco se observó el contexto de dos palabras (en cerca de la mitad de las posiciones), la probabilidad es exactamente $1/|\mathcal{V}|$ para cada token. El método ignora tanto la frecuencia general de las palabras como el contexto observado de una sola palabra que usa el modelo de bigramas, $(x_{t-1})$.

<!--en:f4873a7b-->
::: {.slide title="Suavizado de Kneser–Ney interpolado: descuento y retroceso a contextos más cortos"}

<!--en:7a929a77-->
[Suavizado de recuentos de vanguardia]{.kicker}

<!--en:1cbf0dc6-->
- **Descuento absoluto ($D \approx 0.93$):** Se resta $D = c_1 / (c_1 + 2c_2)$ de cada recuento distinto de cero para corregir el sesgo de selección de los casos con una sola aparición. Así se libera una masa de probabilidad de $D\,S(u)/N(u)$.

<!--en:9f5c2584-->
- **Interpolación recursiva:** La masa liberada se asigna a la distribución del contexto más corto, el sufijo $u' = u_{2:}$. La recursión llega hasta la distribución uniforme $1/|\mathcal{V}|$.

<!--en:89be6617-->
- **Recuentos de continuación en los órdenes inferiores:** Se cuenta cuántos *predecesores distintos* tiene $w$. Así se favorece a `"said"`, que aparece en contextos variados, frente a `"traveller"`, que aparece en muy pocos.

<!--en:0ce350cf-->
::: {.slide title="Implementación del suavizado de Kneser–Ney interpolado en Python"}

<!--en:c8bf2621-2-->
[Implementación desde cero]{.kicker}

<!--en:08f97d4a-->
`kneser_ney` calcula los recuentos de continuación, estima $D_k = c_1 / (c_1 + 2c_2)$ y evalúa la fórmula recursiva:

<!--en:e3eb5f91-->
::: {.slide title="Kneser–Ney frente a Laplace en continuaciones observadas y no observadas"}

<!--en:18c4776a-->
[Comparación empírica de métodos de suavizado]{.kicker}

<!--en:de8dbc27-->
La comparación de Kneser–Ney con Laplace ($\alpha = 0.01$), tanto para las continuaciones de `"the time"` ($N = 87$) como en toda la partición de validación, muestra por qué Kneser–Ney predominó durante dos décadas en el procesamiento estadístico del lenguaje natural:

<!--en:e6e980b2-->
- **Conservación de la probabilidad de los $n$-gramas frecuentes:** Para la continuación observada `"traveller"` ($N = 47$), restar $D \approx 0.93$ mantiene la probabilidad cerca de la frecuencia empírica ($P_{\textrm{KN}} = 0.53 \approx 47/87$). Con Laplace se pierde un tercio de esa masa ($\hat{P}_\alpha = 0.36$) al añadir $4{,}316 \times 0.01 = 43.16$ unidades ficticias al recuento.

<!--en:c4fab331-->
- **Distinción entre continuaciones no observadas:** Laplace asigna a `"was"` y `"filby"` exactamente la misma probabilidad ($7.7 \times 10^{-5}$). Kneser–Ney asigna a `"was"`, que aparece en muchos contextos, una probabilidad **$16\times$ mayor** que a `"filby"`, que aparece en pocos. Así se reduce $8\times$ la perplejidad de validación del modelo de trigramas ($2{,}481.4 \to 300.1$).

<!--en:36491e05-->
::: {.slide title="Por qué la perplejidad no permite comparar modelos con distintos tokenizadores"}

<!--en:fdbd278b-->
[Evaluación independiente del tokenizador]{.kicker}

<!--en:d3c5cfe4-->
- **Escalas incompatibles:** La perplejidad es la exponencial de la sorpresa total dividida por el número de tokens $T$. Por eso, las perplejidades del modelo de caracteres ($\textrm{PPL} \approx 6.4$), del modelo BPE-1024 ($\textrm{PPL} \approx 63$) y del modelo de palabras ($\textrm{PPL} \approx 300$) están en escalas incompatibles.

<!--en:6cebe169-->
- **Bits por byte ($\textrm{bpb}$):** La sorpresa total en base 2 se divide por la longitud $B$ del texto en bytes UTF-8. Esta longitud es independiente del tokenizador. El resultado en bits por byte determina la tasa ideal de compresión sin pérdida ($\textrm{bpb}/8$).

<!--en:96e41484-->
::: {.slide title="Comparación en bits por byte de las tokenizaciones por caracteres, con BPE y por palabras"}

<!--en:48f83f93-->
[Comparación de granularidades de tokenización]{.kicker}

<!--en:9c05b93b-->
Para comparar en la misma escala los modelos de trigramas con tokenización por caracteres, con BPE-1024 y por palabras, se evalúan los tres en el mismo texto de validación. En el modelo de palabras se añaden $\log_2 27$ bits por letra para codificar la palabra desconocida que corresponde a cada aparición de `<unk>`:

<!--en:284cbfea-->
- **De una razón de perplejidades de $400\times$ a una diferencia de $0.2$ bpb:** Con el suavizado de Laplace, las perplejidades van de $6.4$ a $2{,}481.4$, pero los bits por byte se sitúan en el intervalo $2.58\text{--}2.81$ bpb.

<!--en:7515a26d-->
- **Por qué BPE-1024 logra la mejor compresión ($1.90$ bpb con Kneser–Ney):** Dos tokens BPE abarcan $\sim 6$ caracteres de contexto (frente a 2 caracteres en el modelo de trigramas de caracteres), **sin costo por deletrear palabras representadas por `<unk>`**. En el modelo de trigramas de palabras, ese costo es de $\approx 0.6$ bpb.

<!--en:3b75e339-->
::: {.slide title="Ventanas deslizantes de entrada y de valores objetivo para entrenar redes neuronales"}

<!--en:67c7b5cb-->
[Partición de datos secuenciales]{.kicker}

<!--en:53e7a41d-->
Para entrenar los modelos de lenguaje neuronales de §{sec_rnn}–§{sec_decoding} mediante SGD con minilotes, se divide el corpus codificado con BPE, $x_1, x_2, \ldots$, en ventanas superpuestas de longitud $T = \texttt{num\_steps}$:

<!--en:db8bb7a7-->
- **Entrada alineada con valores objetivo desplazados 1 paso:** Una ventana que comienza en el índice $i$ forma la fila de entrada $\mathbf{X}_{i,:} = (x_i, \ldots, x_{i+T-1})$ y la fila de valores objetivo $\mathbf{Y}_{i,:} = (x_{i+1}, \ldots, x_{i+T})$.

<!--en:67ddad03-->
- **Supervisión densa ($T$ valores objetivo por fila):** En cada paso $t \in \{1, \ldots, T\}$ de una ventana se predice el siguiente token $x_{i+t}$ a partir del prefijo $(x_i, \ldots, x_{i+t-1})$.

<!--en:451aa98f-->
- **Muestreo aleatorio de minilotes:** Barajar los índices de inicio de las ventanas y formar minilotes de forma `(batch_size, num_steps)` reduce la correlación entre los gradientes de distintas actualizaciones de SGD.

<!--en:e3911ef1-->
::: {.slide title="Prevención de la fuga de datos entre ventanas de entrenamiento y de validación"}

<!--en:dee0267b-->
[Implementación del pipeline de datos y prevención de la fuga de datos]{.kicker}

<!--en:3e70d648-->
::: {.slide title="Prevención de la fuga de datos entre ventanas de entrenamiento y de validación (cont.)"}

<!--en:dee0267b-2-->
[Implementación del pipeline de datos y prevención de la fuga de datos]{.kicker}

<!--en:2e8c089b-->
- **Por qué se descartan `num_steps` ventanas en el límite entre particiones:** Dos ventanas consecutivas de longitud $T$ comparten $T - 1$ posiciones. Al omitir `windows[num_train : num_train + num_steps]`, se garantiza que las ventanas de validación queden fuera de las posiciones del corpus que aportaron valores objetivo al entrenamiento.

<!--en:4f346b10-->
::: {.slide title="Inspección de los minilotes del cargador de datos de TimeMachine"}

<!--en:80c2718c-->
[Comprobación de la forma y la alineación de los tensores]{.kicker}

<!--en:e5e99b0c-->
Cada minilote de `data.train_dataloader()` consta de dos tensores de identificadores enteros `(X, Y)` de forma `(batch_size, num_steps)`. Cada fila de `Y` se obtiene al desplazar la fila correspondiente de `X` una columna a la izquierda y completar la última columna con el siguiente identificador del corpus:

<!--en:154381af-->
::: {.slide title="Repaso de conceptos: suavizado, perplejidad y recuentos de continuación"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:b5401de3-->
Responder a estas tres preguntas cuantitativas sobre el suavizado, los bits por byte y los recuentos de continuación:

<!--en:507a57ec-->
1. **Dilución de la probabilidad por los pseudorrecuentos de Laplace:** En *The Time Machine*, `"the time"` aparece $N(u) = 87$ veces y le sigue `"traveller"` en $N(u, w) = 47$ de ellas ($|\mathcal{V}| = 4{,}316$). Calcular la probabilidad $\hat{P}_\alpha(\textrm{traveller} \mid \textrm{the time})$ con el suavizado de Laplace para $\alpha = 0.01$ y para $\alpha = 1.0$. ¿Por qué cae tanto la probabilidad con $\alpha = 1.0$?

<!--en:1cbdf2ab-->
2. **De la perplejidad a los bits por byte:** Un modelo neuronal de lenguaje con BPE alcanza una perplejidad de validación $\textrm{PPL} = 64.0$ en un texto donde cada token BPE ocupa en promedio $2.80$ bytes UTF-8. ¿Cuántos bits por byte ($\textrm{bpb}$) se obtienen? ¿A qué porcentaje de su tamaño original en bytes UTF-8 podría reducir el texto un codificador aritmético?

<!--en:b4347abb-->
3. **Recuentos de continuación en Kneser–Ney:** La palabra `"Francisco"` tiene una frecuencia bruta alta en los corpus de noticias, pero aparece casi exclusivamente después de `"San"`. Comparar la probabilidad de unigrama estimada por máxima verosimilitud (MLE) con la probabilidad de continuación de unigrama que usa Kneser–Ney al evaluar un bigrama no observado con un contexto como `"ate ___"`.

<!--en:b845d8e2-->
::: {.slide title="Repaso de conceptos: suavizado, perplejidad y recuentos de continuación (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:34b62cec-->
1. **$\alpha = 0.01$:** $(47 + 0.01) / (87 + 43.16) = 47.01 / 130.16 \approx 0.361$. **$\alpha = 1.0$:** $(47 + 1) / (87 + 4316) = 48 / 4403 \approx 0.0109$. Los $4{,}316$ pseudorrecuentos uniformes superan en número a las $87$ observaciones reales (aproximadamente $50\times$).

<!--en:35caf3b6-->
2. **$\textrm{bpb} = \log_2(64.0) / 2.80 = 6.00 / 2.80 \approx 2.14\text{ bits/byte}$**. Con compresión sin pérdida, el texto ocuparía el $2.14 / 8 \approx 26.8\%$ de su tamaño original en bytes.

<!--en:6b05e7e2-->
3. **Estimación por máxima verosimilitud (MLE) frente a probabilidad de continuación en unigramas:** La estimación por máxima verosimilitud del modelo de unigramas asigna una probabilidad alta a `"Francisco"` por su número total de apariciones. Kneser–Ney cuenta cuántos *predecesores distintos* tiene `"Francisco"` ($\approx 1$, `"San"`). Por eso le asigna una probabilidad cercana a cero después de `"ate"`.

<!--en:9f7c66ab-->
::: {.slide title="Resumen: modelado del lenguaje y métricas de evaluación"}

<!--en:408fcbdb-->
[Puntos clave de la sección]{.kicker}

<!--en:846a9ff4-->
| Modelo o métrica | Definición matemática | Ventaja principal | Limitación fundamental |

<!--en:37da18ea-->
| **Estimación por máxima verosimilitud (MLE) de $n$-gramas** | $\hat{P}(x_t \mid u) = \frac{N(u, x_t)}{N(u)}$ para $\|u\| = n - 1$ | Recuento rápido en una sola pasada que capta secuencias locales frecuentes | El $87\%$ de los trigramas de palabras de validación tiene recuento nulo: $N = 0 \implies \textrm{PPL} = \infty$ |

<!--en:fddeee29-->
| **Suavizado de Laplace (adición de $\alpha$)** | $\hat{P}_\alpha(x_t \mid u) = \frac{N(u, x_t) + \alpha}{N(u) + \alpha \lvert\mathcal{V}\rvert}$ | Garantiza $\hat{P}_\alpha > 0$ en todos los casos | Diluye el peso de los recuentos observados y, en contextos no observados, asigna a cada token la misma probabilidad $1/\lvert\mathcal{V}\rvert$ |

<!--en:e19b430c-->
| **Suavizado de Kneser–Ney interpolado** | $\frac{\max(N(u,w)-D, 0)}{N(u)} + \frac{D\,S(u)}{N(u)} P_{\textrm{KN}}(w \mid u')$ | Aplica un descuento a los casos con una sola aparición ($D \approx 0.9$) y recurre a los recuentos de continuación en contextos más cortos | Trata los tokens como símbolos discretos y ortogonales (`"cat"` $\perp$ `"feline"`) |

<!--en:fa707bc4-->
| **Perplejidad ($\textrm{PPL}$)** | $\exp\bigl(-\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})\bigr)$ | Factor de ramificación efectivo por token, normalizado por la longitud de la secuencia | La escala depende del tamaño del vocabulario del tokenizador, $\lvert\mathcal{V}\rvert$, y de la granularidad de sus tokens |

<!--en:2924c471-->
| **Bits por byte ($\textrm{bpb}$)** | $\frac{1}{B}\sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B}\log_2 \textrm{PPL}$ | Tasa de compresión sin pérdida ($\textrm{bpb}/8$) comparable entre tokenizadores | Si el tokenizador usa `<unk>`, hay que sumar explícitamente el costo de codificar carácter por carácter los elementos fuera del vocabulario (OOV) |
