<!--en:7d2738dd-->
# Decodificación y generación

<!--en:08fb384c-->
En las secciones anteriores del capítulo, evaluamos los modelos de lenguaje solo por la calidad de las probabilidades que asignan al siguiente token. Sin embargo, para *generar* texto, el modelo también debe elegir un token concreto en cada paso a partir de la distribución que predice. La elección importa mucho más de lo que cabría esperar, pues un mismo modelo produce textos muy distintos según la regla de selección. En la :numref:`sec_rnn-scratch` vimos la limitación de la regla más sencilla. Si el generador elige siempre el token más probable, pronto queda atrapado en bucles de repetición. ¿Cómo obtenemos entonces un texto fluido a partir de esas distribuciones?

<!--en:783cf422-->
Llamamos *decodificación* al algoritmo que convierte una secuencia de distribuciones del siguiente token en tokens de salida :cite:`Graves.2013,Holtzman.Buys.Du.ea.2020`. Las estrategias de decodificación se agrupan en dos grandes familias. Los algoritmos de *maximización* buscan una secuencia de salida con alta probabilidad conjunta según el modelo. En cambio, los algoritmos de *muestreo* (en inglés, sampling) extraen cada token al azar tras modificar o recortar la cola poco fiable de la distribución. A continuación desarrollamos los algoritmos de cada familia y los comparamos. Todas las reglas de decodificación acceden al modelo de lenguaje exclusivamente a través de la distribución del siguiente token. Por eso, los algoritmos que construimos aquí se aplican sin cambios a cualquier modelo de lenguaje autorregresivo, ya sea una RNN, un modelo de espacio de estados o un Transformer.

<!--en:bb75ee22-->
## El problema de la decodificación

<!--en:e8bcff04-->
Un modelo de lenguaje entrenado proporciona distribuciones condicionales del siguiente token. Dado cualquier prefijo $x_{<t} = x_1, \ldots, x_{t-1}$, el modelo devuelve $P(x_t \mid x_{<t})$. Como vimos en la :numref:`sec_sequence`, la regla de la cadena de la probabilidad relaciona estas distribuciones condicionales con la probabilidad conjunta de cualquier secuencia completa mediante la expresión $P(x_1, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{<t})$.

<!--en:1d6d7b00-->
La decodificación plantea el problema inverso. Dadas esas distribuciones condicionales, ¿qué secuencia debemos generar? A primera vista, encontrar la secuencia *más probable* parece el objetivo evidente, pero la maximización exacta resulta inviable en la práctica. Con un vocabulario $\mathcal{V}$ y un horizonte $T$, hay $|\mathcal{V}|^T$ continuaciones posibles. Para nuestro vocabulario de 1027 tokens y una continuación de 50 tokens, esto supone $1027^{50} > 10^{150}$ candidatas, muchísimas más de las que podríamos enumerar. Por tanto, en la práctica, cualquier decodificador debe limitarse a explorar una fracción diminuta del árbol de búsqueda y decidir en cada paso qué prefijos conservar.

<!--en:2c25784d-->
Aunque la búsqueda exacta fuera viable, la secuencia más probable a menudo *no* es la que buscamos. Cuando una tarea admite pocas salidas correctas, como ocurre al transcribir el habla o al traducir una oración técnica, buscar una secuencia de alta probabilidad da buenos resultados. En cambio, cuando muchas continuaciones son igualmente válidas, como en el diálogo o la escritura creativa, a cada una le corresponde necesariamente una masa de probabilidad diminuta. Esto se debe a que un modelo bien calibrado distribuye la probabilidad entre muchas trayectorias plausibles. Si obligamos al modelo a elegir el camino más probable, perdemos esa variedad natural. El muestreo la conserva al extraer los tokens directamente de la distribución aprendida.

<!--en:020919dc-->
La :numref:`fig_decoding-taskmap` agrupa las estrategias de decodificación según esta distinción. Los métodos de maximización, como la decodificación voraz (en inglés, greedy decoding) y la búsqueda en haz (en inglés, beam search), siguen siendo la opción habitual para tareas restringidas con pocas salidas válidas. Para la generación abierta, lo habitual es combinar el muestreo con el escalado por temperatura o con el truncamiento.

<!--en:9442431c-->
![Dos familias de reglas de decodificación. La búsqueda de secuencias de alta probabilidad es adecuada para tareas con pocas salidas aceptables. El muestreo conserva la diversidad en la generación abierta.](../img/mdl-rnn-decoding-taskmap.svg)

<!--en:2dec320f-->
### Un modelo de lenguaje para la decodificación

<!--en:2949d534-->
Para los experimentos usamos la implementación concisa del modelo de lenguaje con RNN de la :numref:`sec_rnn-concise`. El modelo tiene embeddings de dimensión 512, 128 unidades ocultas y una capa de salida que abarca los 1027 tokens BPE de *The Time Machine*. Aplica dropout tanto a los embeddings como a los estados ocultos. Empezamos por cargar de `d2l.TimeMachine` las ventanas de 32 tokens para el entrenamiento y la validación.

<!--en:534b9908-->
A continuación construimos la celda recurrente `d2l.RNN` y el modelo de lenguaje `d2l.RNNLM` en sus versiones concisas, con $d = 512$, $h = 128$, dropout y una tasa de aprendizaje `lr=4`.

<!--en:411f46c6-->
Si entrenamos `model` durante 10 épocas y fijamos el umbral del recorte de gradientes (en inglés, gradient clipping) con `gradient_clip_val=1`, volvemos a obtener una perplejidad de validación cercana a 60 en *The Time Machine*.

<!--en:366c915e-->
Todos los algoritmos de decodificación de esta sección acceden al modelo de lenguaje mediante una única interfaz independiente del modelo. La función `step_fn(ids)` recibe los identificadores de los tokens que forman el prefijo hasta ese paso y devuelve un vector de NumPy de una dimensión con los logits del siguiente token. Como la función devuelve directamente arrays de NumPy, podemos escribir cada decodificador una sola vez para los cuatro frameworks. Omitimos a propósito el estado oculto explícito porque cualquier modelo autorregresivo, ya sea recurrente o un Transformer, admite esa misma firma.

<!--en:24cee4d5-->
`tf.function` con `jit_compile=True` compila la pasada hacia adelante con XLA una vez por cada forma de entrada. Por eso, añadimos ceros al final de cada prefijo hasta que su longitud sea un múltiplo de 32 tokens. Así solo compilamos unas pocas formas. La red lee la secuencia de izquierda a derecha, por lo que el relleno (en inglés, padding) no modifica los logits de la última posición real, que es donde los leemos.

<!--en:780a38f6-->
`nnx.jit` compila la pasada hacia adelante una vez por cada forma de entrada. Por eso, añadimos ceros al final de cada prefijo hasta que su longitud sea un múltiplo de 32 tokens. Así solo compilamos unas pocas formas. La red lee la secuencia de izquierda a derecha, por lo que el relleno no modifica los logits de la última posición real, que es donde los leemos.

<!--en:d0f0069b-->
La contrapartida es una menor eficiencia. En cada llamada volvemos a evaluar la red sobre el prefijo *entero* solo para extraer un vector de logits. En una RNN podemos evitar ese trabajo adicional. Al final de la sección retomaremos el costo computacional de reevaluar el prefijo.

<!--en:820462cc-->
## Decodificación voraz

<!--en:9b9bef28-->
El decodificador más sencillo elige en cada paso un único token, el de mayor probabilidad condicional:

<!--en:b61727ba-->
Evaluamos el prefijo, elegimos el token de mayor puntuación, lo añadimos al prefijo y repetimos el proceso. La decodificación voraz solo requiere una evaluación del modelo por token generado y es completamente determinista. Un mismo prefijo siempre produce exactamente la misma continuación. La función auxiliar `show` que aparece a continuación decodifica los identificadores de los tokens y devuelve una cadena entre comillas. Representa los saltos de línea con `\n` y sustituye los demás caracteres no imprimibles por `U+FFFD`.

<!--en:6afb7af1-->
Como vimos en la :numref:`sec_rnn-scratch`, ambas continuaciones caen enseguida en bucles de repetición. La decodificación voraz tiene dos limitaciones inherentes. La primera es la *miopía*. Encadenar decisiones óptimas en cada paso no garantiza que la secuencia completa sea óptima. Supongamos que el modelo asigna al primer token las probabilidades $P(A) = 0.5$ y $P(B) = 0.4$. Tras $A$, el segundo paso es incierto (la continuación más probable tiene probabilidad $0.3$). Tras $B$, en cambio, el modelo predice la continuación con gran confianza (la probabilidad máxima es $0.9$). La decodificación voraz elige de inmediato $A$ y obtiene una secuencia con probabilidad conjunta $0.5 \times 0.3 = 0.15$. Así pasa por alto una secuencia mucho más probable, la que empieza por $B$ y tiene probabilidad $0.4 \times 0.9 = 0.36$ (:numref:`fig_greedy-myopia`).

<!--en:fb320ca7-->
![Miopía de la decodificación voraz en un ejemplo de dos pasos. La decodificación voraz elige como primer token el más probable, $A$, y obtiene la secuencia $AC$ con probabilidad conjunta $0.5 \times 0.3 = 0.15$. El camino que pasa por $B$, que el decodificador nunca explora, alcanza una probabilidad de $0.4 \times 0.9 = 0.36$.](../img/mdl-rnn-greedy-myopia.svg)

<!--en:3cd4f59e-->
La segunda limitación es la propia repetición. En cada paso, la decodificación voraz elige el token más probable de forma determinista y lo usa como entrada de la recurrencia. Por eso, el siguiente estado oculto es una función determinista del estado actual. Una vez que la trayectoria entra en un ciclo atractor, no hay ningún elemento aleatorio que pueda sacarla de él. Este fenómeno también se da en modelos mucho mayores que nuestra pequeña RNN. :citet:`Holtzman.Buys.Du.ea.2020` observaron la misma *degeneración del texto generado por redes neuronales* (en inglés, neural text degeneration) en modelos de lenguaje mil veces más grandes. Mostraron que, en la generación abierta de texto, maximizar la verosimilitud produce sistemáticamente una prosa repetitiva e insulsa que se distingue con claridad de la escritura humana.

<!--en:38fbc93f-->
## Búsqueda en haz

<!--en:fefe0f47-->
La decodificación voraz elige de inmediato un único camino y la búsqueda exhaustiva conserva todos los caminos posibles. La *búsqueda en haz* se sitúa entre ambos extremos y se controla con un solo hiperparámetro, el *ancho del haz* (en inglés, beam width) $w$. En cada paso conserva los $w$ prefijos con mayor puntuación. Partimos de los $w$ tokens iniciales más probables. En cada paso posterior extendemos cada prefijo activo con cada token del vocabulario. Puntuamos las $w \cdot |\mathcal{V}|$ extensiones candidatas según su log-probabilidad acumulada y podamos el haz hasta conservar solo las $w$ secuencias con mayor puntuación. Con $w = 1$ recuperamos la decodificación voraz. Si aumentamos $w$ lo suficiente para que nunca se descarte ningún candidato, recuperamos la búsqueda exhaustiva.

<!--en:831a3bd7-->
![Búsqueda en haz de ancho 2 con un vocabulario de cinco tokens. En cada paso se extiende cada prefijo activo con todos los tokens del vocabulario y se conservan solo los dos prefijos con mayor puntuación. En este ejemplo se conservan primero $A$ y $C$, luego $AB$ y $CE$ y, por último, $ABD$ y $CED$.](../img/mdl-rnn-beam-tree.svg)

<!--en:eaf1d5c2-->
La :numref:`fig_beam-search` ilustra tres pasos de búsqueda en haz con $w = 2$ y un vocabulario de cinco tokens $\mathcal{V} = \{A, B, C, D, E\}$ (omitimos el prompt común en la notación). Supongamos que $A$ y $C$ son los dos tokens iniciales más probables. En el paso 2 puntuamos las diez extensiones que se obtienen al añadir a cada prefijo un token $x' \in \mathcal{V}$,

<!--en:da32bd52-->
y conservamos las dos de mayor puntuación, por ejemplo, $AB$ y $CE$. En el paso 3 repetimos la expansión y conservamos $ABD$ y $CED$. La búsqueda exhaustiva tendría que puntuar las $5^3 = 125$ secuencias completas. La búsqueda en haz evalúa solo $5 + 10 + 10 = 25$ candidatos en total a lo largo de los tres pasos. En general, generar $T$ tokens tiene un costo de $O(w |\mathcal{V}| T)$, apenas $w$ veces el de la decodificación voraz y exponencialmente menor que el de la búsqueda exhaustiva.

<!--en:9ad4f8c0-->
Cuando una secuencia puede terminar antes de alcanzar la longitud máxima al emitir un token de fin de secuencia (en inglés, end-of-sequence token), hace falta corregir la puntuación para comparar candidatos de distinta longitud. La log-probabilidad de cada token es menor o igual que cero. Por eso, la log-probabilidad acumulada sin normalizar nunca aumenta al alargar la secuencia. Esto favorece indebidamente las hipótesis cortas. La solución habitual es la *normalización por longitud* (en inglés, length normalization) :cite:`Wu.Schuster.Chen.ea.2016`. Para un candidato que añade $T$ tokens a un prefijo de longitud $t_0$, la puntuación viene dada por

<!--en:3726c695-->
donde el exponente $\beta$ (por lo general, cercano a $0.75$) interpola entre la log-probabilidad sin normalizar ($\beta = 0$) y la log-probabilidad media por token ($\beta = 1$). En el código siguiente usamos `alpha` como nombre de este argumento, igual que :citet:`Wu.Schuster.Chen.ea.2016`.

<!--en:d1f9e36b-->
La implementación de `beam_search` que aparece a continuación conserva intactas las hipótesis completas (las que terminan en `eos_id`) y extiende solo los prefijos activos. Podemos aprovechar una optimización sencilla. Entre los $w$ mejores candidatos de cada paso puede haber a lo sumo $w$ extensiones de un mismo prefijo. Por tanto, para cada prefijo activo basta con seleccionar los $w$ tokens siguientes más probables, sin necesidad de ordenar las $|\mathcal{V}|$ extensiones.

<!--en:854ff1b2-->
Generemos continuaciones para los mismos dos prompts con $w = 1$ (lo que reproduce la decodificación voraz) y con $w = 4$. Mostremos en cada caso la puntuación de la mejor hipótesis, normalizada por longitud según la :eqref:`eq_beam-search-score`. Como el corpus carece de token de fin de secuencia, todos los candidatos añaden 30 tokens. El denominador constante $30^{0.75} \approx 12.8$ conserva el orden relativo de los candidatos.

<!--en:c38b9477-->
Al aumentar el ancho del haz, por lo general encontramos continuaciones más probables que con la decodificación voraz. No hay garantía de ello, pues la poda aproximada puede descartar un prefijo que más adelante habría dado lugar a una continuación más probable. Sin embargo, una probabilidad mayor no implica necesariamente una prosa *mejor*. En tareas de generación abierta, la búsqueda en haz con modelos de lenguaje de gran tamaño produce textos mucho más repetitivos que los escritos por personas :cite:`Holtzman.Buys.Du.ea.2020`. Más adelante cuantificaremos esa diferencia. En tareas más restringidas, como el reconocimiento automático del habla y la traducción automática, la búsqueda en haz con un ancho moderado (por lo general, de 4 a 10) sigue siendo el método de decodificación habitual :cite:`Sutskever.Vinyals.Le.2014,Wu.Schuster.Chen.ea.2016`.

<!--en:21d45b56-->
## Muestreo

<!--en:247e3da9-->
Si el modelo ha aprendido una distribución razonable sobre las continuaciones, la alternativa más natural a la maximización es aplicar directamente el *muestreo ancestral* (en inglés, ancestral sampling). Extraemos un token $x_t \sim P(x_t \mid x_{<t})$, lo añadimos a la secuencia y repetimos el proceso. El muestreo recupera la variedad que suprime la maximización, pero al muestrear sin ajustes surge un problema en la cola de la distribución. La función softmax asigna una probabilidad distinta de cero a cada token del vocabulario (mil tokens en este ejemplo y más de cien mil en los LLM modernos). Por eso, en cada paso, las diminutas probabilidades de miles de tokens poco plausibles suman una masa de probabilidad considerable. En consecuencia, el muestreo puro extrae con frecuencia algún token muy poco plausible. Si lo incorporamos al contexto, ese token puede desviar la generación del resto del pasaje. Es la misma acumulación de errores en la predicción iterada que vimos en la :numref:`sec_sequence`. :citet:`Holtzman.Buys.Du.ea.2020` llamaron a este fenómeno la *cola poco fiable* (en inglés, unreliable tail). Las probabilidades del modelo de lenguaje están bien calibradas para los tokens más probables, pero las estimaciones son ruidosas en el extremo de la cola. En la práctica, la solución consiste en modificar la forma de la distribución o truncarla antes de muestrear. Cuatro técnicas de uso común lo hacen de distintas maneras.

<!--en:69a3e2c4-->
El **escalado por temperatura** divide cada logit $o_x$ por un escalar positivo $\tau > 0$ antes de aplicar la función softmax:

<!--en:45022ec3-->
Al reducir $\tau$ por debajo de 1, la distribución se concentra en los tokens más probables (el muestreo converge a la decodificación voraz cuando $\tau \to 0$). Al elevar $\tau$ por encima de 1, la distribución se aplana y se acerca a la uniforme. Sin embargo, la temperatura cambia la escala de toda la distribución por igual, lo que limita su utilidad. Si reducimos la temperatura de la función softmax lo suficiente para suprimir la cola poco fiable, también perdemos la diversidad que aportan los distintos tokens plausibles de mayor probabilidad.

<!--en:26068160-->
El **muestreo top-$k$** trunca la distribución según la posición de los tokens en el orden de probabilidad. Conserva solo los $k$ tokens más probables, renormaliza sus probabilidades y extrae una muestra :cite:`Fan.Lewis.Dauphin.2018,Radford.Wu.Child.ea.2019`. El muestreo **top-$p$** (o muestreo *por núcleo*) trunca la distribución según la masa de probabilidad acumulada. Conserva el menor número de tokens más probables cuya masa acumulada alcanza al menos $p$ (por lo general, $p = 0.9$) :cite:`Holtzman.Buys.Du.ea.2020`. La distinción importa porque la entropía del modelo varía mucho de un token al siguiente. Cuando la siguiente palabra es casi segura, un valor fijo de $k = 20$ deja pasar diecinueve candidatos poco plausibles. En cambio, cuando hay decenas de palabras igualmente naturales, $k = 20$ puede reducir la diversidad de las continuaciones. El muestreo top-$p$ se adapta en cada paso. Reduce el conjunto de candidatos cuando la distribución está muy concentrada y lo amplía cuando es plana. Aun así, puede resultar demasiado voraz si la probabilidad de un solo token supera $p$ (por ejemplo, con probabilidad $0.95$ y $p = 0.9$ se excluye incluso una segunda opción plausible).

<!--en:acb0f461-->
El **muestreo min-$p$** fija el umbral en función de la probabilidad máxima que asigna el modelo :cite:`Nguyen.Baker.Neo.ea.2025`. Conserva cada token cuya probabilidad es al menos $p_{\min}$ veces la del token más probable (por ejemplo, $p_{\min} = 0.05$). Cuando el modelo predice con confianza, el umbral sube automáticamente y solo admite candidatos muy plausibles. Cuando hay incertidumbre, el umbral baja y permite explorar más opciones. :citet:`Nguyen.Baker.Neo.ea.2025` muestran que, a temperaturas elevadas, el rendimiento del muestreo con este umbral relativo se deteriora mucho menos que el del muestreo top-$p$. A esas temperaturas, un umbral absoluto de masa acumulada deja pasar gran parte de la cola aplanada.

<!--en:7fba9ca8-->
### Un muestreador unificado

<!--en:32830180-->
Como el escalado por temperatura y las reglas top-$k$, top-$p$ y min-$p$ actúan sobre la misma distribución del siguiente token, basta una función breve para aplicar cualquier combinación. En el código siguiente, `sample_next` devuelve el índice del token más probable cuando `temperature == 0`, como en la decodificación voraz. En los demás casos, calcula $P_\tau$ mediante la :eqref:`eq_temperature` y ordena los tokens de mayor a menor probabilidad. Luego calcula cuántos de los tokens más probables admite cada regla de truncamiento activa y conserva solo los que permite la más restrictiva. Por último, renormaliza sus probabilidades y extrae un token con el generador de números aleatorios `rng` de NumPy.

<!--en:6ffea234-->
La función `generate` reúne las operaciones del bucle de decodificación autorregresiva. En cada paso llama a `step_fn` y extrae el siguiente token con `sample_next`, a la que pasa por nombre los argumentos de la estrategia. Añade el token a la secuencia y termina antes de alcanzar la longitud prevista si se emite `eos_id`. Como el corpus de *The Time Machine* que usamos para la generación abierta carece de token de fin de secuencia, en los ejemplos generamos un número fijo de tokens.

<!--en:02e37da8-->
Con una distribución de ejemplo de cinco tokens cuyas probabilidades son $0.45, 0.25, 0.15, 0.10$ y $0.05$, podemos comprobar directamente cada umbral de corte. Con top-$k$ y $k = 2$ solo se conservan los tokens 0 y 1. Con top-$p$ y $p = 0.8$ se conservan los tokens 0, 1 y 2, cuya masa acumulada alcanza $0.85$. Con min-$p$ y $p_{\min} = 0.5$ se conservan los tokens con una probabilidad de al menos $0.5 \times 0.45 = 0.225$, de nuevo los tokens 0 y 1. Al extraer 1000 muestras con cada regla, comprobamos que los tokens observados coinciden exactamente con el soporte previsto.

<!--en:f4ee7f40-->
Como esperábamos, con cada regla solo se extraen tokens del soporte que queda tras el corte. Con top-$k$ y min-$p$ aparecen los tokens 0 y 1, y con top-$p$, los tokens del 0 al 2.

<!--en:f8bd92cc-->
### Umbrales de corte en un modelo entrenado

<!--en:4c4c2c5a-->
Para ver cómo se comportan estas tres reglas en un modelo de lenguaje real, tomemos las probabilidades que la RNN asigna al siguiente token después de `"The Time Traveller"`. Representémoslas de mayor a menor en una escala doblemente logarítmica. Así, cada regla de truncamiento tiene una interpretación geométrica sencilla. La regla top-$k$ traza una línea vertical fija en la posición $k$, sea cual sea la forma de la curva. La regla top-$p$ traza una línea vertical en la primera posición donde la masa de probabilidad acumulada alcanza $p$. La regla min-$p$ traza una línea *horizontal* a una altura igual a $p_{\min}$ veces la probabilidad máxima. Esa línea sube o baja según la confianza del modelo. Se descartan todos los tokens que quedan a la derecha de un corte vertical o por debajo del corte horizontal.

<!--en:c1bb947f-->
En la escala doblemente logarítmica, las probabilidades ordenadas descienden de forma gradual desde un valor entre $0.1$ y $0.25$ en la posición 1 hasta cerca de $10^{-3}$ en torno a la posición 100. A partir de ahí caen con mayor rapidez. Los cientos de tokens restantes forman la extensa cola de baja probabilidad que se recorta al truncar la distribución. Para ver cómo se adapta cada regla a la confianza del modelo, comparamos `"The Time Traveller"` con un prefijo más corto, `"The Time"`. En 11 de las 13 ocasiones en que este último aparece en la novela corta, le sigue `" Traveller"`. Por eso, la distribución presenta un pico muy pronunciado.

<!--en:f5f10d10-->
La regla top-$k$ conserva 20 tokens sea cual sea el contexto. En cambio, las dos reglas adaptativas reducen mucho el número de candidatos cuando el modelo predice con confianza. Después de `"The Time"`, domina el token más probable y ambas reglas descartan gran parte de los tokens. Con min-$p$ solo quedan unos pocos candidatos. Sin embargo, cuando el modelo muestra incertidumbre después de `"The Time
Traveller"`, las dos reglas se comportan de manera distinta. Para acumular el 90 % de la masa, top-$p$ debe adentrarse en la cola. Así admite bastante más de cien tokens, la mayoría con una probabilidad individual inferior al 1 %. La regla min-$p$ toma como única referencia al candidato más probable y conserva, a lo sumo, unas pocas decenas de tokens cuya probabilidad es al menos la vigésima parte de la máxima.

<!--en:62eec77a-->
### Comparación de estrategias con un mismo prefijo

<!--en:50395db5-->
Examinemos las continuaciones que produce cada estrategia. Empecemos por aplicar solo el escalado por temperatura con $\tau = 0.5$, $1.0$ y $2.0$.

<!--en:d6bd7bf6-->
Con $\tau = 0.5$, el muestreador se concentra en los tokens de alta probabilidad. Con $\tau = 1.0$, las salidas son visiblemente más variadas y a veces contienen palabras ininteligibles. Con $\tau = 2.0$, la distribución se aplana tanto que los tokens de la cola dominan el texto generado. El texto deja de ser reconocible como inglés e incluso aparecen secuencias de bytes que no codifican caracteres válidos en UTF-8. A continuación, comparamos las principales estrategias de decodificación con el mismo prompt y la configuración habitual de cada una.

<!--en:18aaf663-->
Con una RNN pequeña de una sola capa entrenada con una sola novela corta, ningún decodificador puede producir una prosa impecable. Además, con una sola muestra por regla, el azar pesa mucho en la comparación. Aun así, la diferencia cualitativa es clara. La decodificación voraz es determinista y cae en un ciclo de repeticiones. En esta comparación, cada muestreador produce un texto nuevo en cada llamada y evita ese ciclo. En la práctica, combinar una temperatura moderada con el truncamiento top-$p$ o min-$p$ ofrece un buen equilibrio entre fluidez y diversidad. Esta combinación es la opción habitual para la generación abierta.

<!--en:0e60f4c1-->
## Evaluación y costo

<!--en:9b628c08-->
### Calidad del texto generado

<!--en:9abb864c-->
Además de examinar pasajes aislados, ¿cómo podemos comparar sistemáticamente las estrategias de decodificación? La perplejidad evalúa el *modelo* con textos escritos por personas y reservados para la evaluación. Para comparar reglas de decodificación, puntuar las muestras según la verosimilitud que les asigna el propio modelo favorecería por construcción a los métodos de maximización. El muestreo sacrifica deliberadamente verosimilitud para ganar diversidad.

<!--en:dd3e4cc7-->
Aun así, los diagnósticos automáticos permiten detectar fallos concretos. Para cuantificar la repetición, usamos *distinct-3*, el cociente entre el número de 3-gramas distintos y el número total de 3-gramas de una continuación generada. La métrica vale 1 cuando no se repite ningún grupo de tres tokens consecutivos y se acerca a 0 cuando el texto entra en un bucle. A continuación, elegimos al azar 20 prefijos de seis tokens del conjunto de validación. A partir de cada uno generamos continuaciones de 100 tokens con la decodificación voraz, la búsqueda en haz ($w = 4$) y cada uno de los muestreadores. Para cada método presentamos la log-probabilidad media por token según el modelo y el valor medio de distinct-3.

<!--en:853abca4-->
Las dos métricas varían claramente en sentidos opuestos. Ambas estrategias de maximización alcanzan una log-probabilidad por token mucho mayor que cualquiera de los muestreadores. La búsqueda en haz suele superar por poco a la decodificación voraz. Sin embargo, ambas obtienen puntuaciones muy bajas en distinct-3 porque repiten la mayoría de sus 3-gramas. Los cuatro muestreadores alcanzan valores de distinct-3 cercanos a 1. Así se reproduce a pequeña escala el mismo compromiso entre verosimilitud y diversidad que documentaron :citet:`Holtzman.Buys.Du.ea.2020`.

<!--en:7dceee42-->
Con las cuatro reglas de muestreo, la diversidad se acerca al máximo, mientras que la log-probabilidad por token permite distinguirlas con claridad. El muestreo ancestral puro ($\tau = 1$) da la log-probabilidad media más baja (unos $-4$ nats por token). Los tres métodos de muestreo truncado elevan considerablemente esa media sin reducir el valor de distinct-3. Como cabía esperar por los recuentos anteriores de tokens conservados, top-$p$ ($0.9$) es la regla que más se acerca al muestreo puro, pues conserva el soporte más amplio de los tres métodos de truncamiento. Las reglas top-$k$ ($20$) y min-$p$ ($0.05$) descartan más tokens y elevan la log-probabilidad por token en aproximadamente un nat. Así comprobamos que truncar la cola produce el efecto buscado.

<!--en:b390c2f2-->
Las métricas automáticas como distinct-3 ayudan a detectar fallos concretos, pero no miden la coherencia, la veracidad ni el estilo. En última instancia, la calidad del texto en la generación abierta se juzga mediante lectores o evaluadores calibrados para aproximar el juicio humano. En tareas restringidas como la traducción, podemos comparar las salidas generadas con salidas de referencia. En suma, la perplejidad orienta la elección del *modelo*, mientras que las preferencias humanas o los benchmarks específicos de la tarea orientan la elección del *decodificador*.

<!--en:caeb89ac-->
### Costo de la generación

<!--en:4b9d2b19-->
Diseñamos `step_fn` como una función sin estado para poder usarla con cualquier modelo autorregresivo. Por eso, cada vez que generamos un token, volvemos a ejecutar la RNN sobre *todo* el prefijo. Generar una continuación de $T$ tokens cuesta así $O(T^2)$ actualizaciones de la celda. La generación autorregresiva es, además, *secuencial* por naturaleza. En el entrenamiento con teacher forcing se conocen de antemano los tokens de todas las posiciones. Durante la generación, en cambio, solo podemos puntuar el token $t + 1$ una vez elegido el token $t$. Esta dependencia secuencial es inevitable, pero una RNN puede prescindir por completo del recálculo cuadrático. Como el estado oculto ya resume el prefijo, basta con pasarlo de un paso al siguiente, como hacía `predict` en la :numref:`sec_rnn-scratch`. Así el costo se reduce a una sola actualización de la celda por token, sea cual sea la longitud de la secuencia. Los modelos sin estado recurrente evitan ese mismo recálculo al almacenar en caché lo que calcularon para cada token anterior. En ese caso, el costo en memoria crece con la longitud del prefijo (:numref:`chap_attention`).

<!--en:6b36e163-->
La principal ventaja de los modelos de lenguaje recurrentes en cuanto a eficiencia es que tanto el cálculo como la memoria necesarios por token generado se mantienen constantes. Ese mismo estado de tamaño fijo es también el cuello de botella (en inglés, bottleneck) del modelo. Toda la información que conserva del prefijo debe caber en solo 128 números de punto flotante (:numref:`subsec_rnn-constant-memory`). Ninguna técnica de decodificación puede recuperar matices si las distribuciones del siguiente token no captan la estructura de largo alcance. Aun así, como los decodificadores tratan el modelo como una caja negra, todos los algoritmos que desarrollamos aquí se aplican sin cambios a modelos mucho más potentes.

<!--en:b8e3a8a0-->
Con esto concluye la parte *Fundamentos*, en el punto donde se bifurcan las arquitecturas. La RNN predice el texto con un costo constante por token, pero en la práctica solo aprovecha los dos o tres últimos tokens del historial (:numref:`sec_rnn-scratch`). Como los gradientes se desvanecen en unos pocos pasos (:numref:`sec_bptt`), es poco probable que aprenda a aprovechar muchos más tokens. A partir de aquí se abren dos caminos. El primero conserva un estado de tamaño fijo y rediseña la recurrencia para que los gradientes se propaguen a lo largo de muchos pasos (:numref:`chap_modern_rnn`). El segundo prescinde de la compresión a un tamaño fijo. Conserva una representación de cada token anterior y aplica directamente a esas representaciones el mecanismo de *atención* (:numref:`chap_attention`), con un costo que crece con la longitud de la secuencia. Este mecanismo ocupa un lugar central en los modelos de lenguaje de gran tamaño modernos. Los tokenizadores de subpalabras, la evaluación en bits por byte y los algoritmos de decodificación de este capítulo se aplican directamente a cualquiera de estas arquitecturas.

<!--en:30ac03ff-->
## Resumen

<!--en:afbbd661-->
La decodificación convierte las distribuciones que un modelo de lenguaje predice para el siguiente token en secuencias concretas de tokens. Los métodos de maximización buscan salidas de alta probabilidad. La decodificación voraz toma una decisión local e irrevocable en cada paso, lo que da lugar a miopía y bucles de repetición. La búsqueda en haz conserva las $w$ mejores hipótesis y su costo es $w$ veces el de la decodificación voraz. Aplica la normalización por longitud cuando las secuencias candidatas pueden terminar antes de alcanzar la longitud máxima. Destaca en tareas restringidas con pocas salidas posibles. En la generación abierta, el muestreo preserva la diversidad natural. El escalado por temperatura (:eqref:`eq_temperature`) y el truncamiento de la cola con top-$k$, top-$p$ o min-$p$ evitan que los tokens poco probables de la cola desvíen la generación. Así se obtiene texto considerablemente más probable que el del muestreo puro, con la misma diversidad según distinct-3. Por último, la perplejidad evalúa los modelos y no los decodificadores. Pasar el estado oculto recurrente de un paso al siguiente evita el recálculo de costo $O(T^2)$ de una implementación directa de la decodificación sin estado.

<!--en:2294243a-->
## Ejercicios

<!--en:7ab29bc8-->
1. **Propiedades de la búsqueda en haz.**
    1. Considere un ancho del haz de 2, el vocabulario de cinco tokens de la :numref:`fig_beam-search` y tres pasos. Asigne probabilidades condicionales tales que la búsqueda en haz no devuelva la secuencia de tres tokens más probable. Calcule las probabilidades de ambas secuencias. ¿Qué muestra su ejemplo sobre cómo la búsqueda en haz puede pasar por alto la secuencia más probable?
    1. ¿Cuál es el menor ancho del haz que garantiza que, en $T$ pasos, la búsqueda en haz devuelva la más probable de las $|\mathcal{V}|^T$ secuencias, sea cual sea el modelo?
    1. Sea $w \leq |\mathcal{V}|$ y suponga que no aparece ningún token de fin de secuencia. Cuente las llamadas a `step_fn` que hace `beam_search` en $T$ pasos. Cuente también las llamadas que hace la búsqueda exhaustiva si evalúa cada prefijo una sola vez. Calcule ambos recuentos para $|\mathcal{V}| = 1{,}027$, $T = 50$ y $w = 4$.

<!--en:48af1f40-->
1. [code] **Normalización por longitud.** Ejecute `beam_search` con $w = 4$ para generar hasta 40 tokens después de cada uno de los prefijos `'The Time Traveller'` e `'It seemed to me that'`. Pase el identificador del carácter de salto de línea, `data.tokenizer.encode('\n')[0]`, como `eos_id` y pruebe los valores de $\beta$ (el argumento `alpha`) del conjunto $\{0, 0.75, 1.5\}$. Compare las longitudes y las log-probabilidades totales de las secuencias ganadoras y explique la tendencia con ayuda de la :eqref:`eq_beam-search-score`.

<!--en:253af518-->
1. **Truncamiento tras el escalado por temperatura.** `sample_next` aplica cada regla de truncamiento a la distribución $P_\tau$ de la :eqref:`eq_temperature`, ya escalada por temperatura. Exprese la condición de min-$p$, $P_\tau(x \mid x_{<t}) \geq p_{\min} \max_{x'} P_\tau(x' \mid x_{<t})$, en función de las probabilidades originales. Para la distribución de cinco tokens con probabilidades 0.45, 0.25, 0.15, 0.10 y 0.05, calcule qué conjuntos de tokens conservan las reglas top-$k$ con $k = 2$, top-$p$ con $p = 0.85$ y min-$p$ con $p_{\min} = 0.5$ cuando $\tau = 2$. ¿Cuál de las tres reglas conserva el mismo conjunto a cualquier temperatura?

<!--en:12cbddb1-->
1. [code] **Top-$p$ frente a min-$p$.** ● Con $\tau = 1.5$, haga un barrido de valores de $p$ para top-$p$ y de $p_{\min}$ para min-$p$. Elija cinco prefijos y, para cada configuración, genere una continuación de 50 tokens por prefijo. Calcule y registre dos medias sobre los tokens generados: el número medio de tokens que conserva la regla en cada paso y la log-probabilidad media del token extraído según el modelo sin escalado por temperatura. Represente la segunda media en función de la primera, con una curva por regla. Para un mismo número medio de tokens conservados, ¿qué regla extrae tokens más probables? Compare el resultado con los de :citet:`Nguyen.Baker.Neo.ea.2025`.

<!--en:059c475b-->
1. [code] **Costo constante por token.** ● Por cada token generado, `step_fn` vuelve a ejecutar la red sobre todo el prefijo. Por tanto, generar una continuación de $T$ tokens requiere $O(T^2)$ actualizaciones de la celda (:numref:`subsec_cost-of-generation`).
    1. Escriba una versión con estado de `step_fn` que conserve el estado oculto de `model.rnn` y procese solo el token más reciente, de modo que cada llamada actualice la celda una sola vez. Compruebe que `generate` produce la misma continuación con ambas versiones al usar la decodificación voraz.
    1. Mida el tiempo que tarda `generate` en generar 50, 200 y 800 tokens con cada versión. A partir de los cocientes entre los tiempos, estime cómo crece el tiempo de cada versión con el número de tokens. Explique cualquier desviación respecto al crecimiento cuadrático y al lineal que predice el recuento de actualizaciones de la celda.
    1. ¿Por qué no se puede aplicar directamente la misma sustitución a `beam_search`? ¿Qué información habría que registrar y actualizar para que funcionara?

<!--en:53a0047d-->
[Discusiones](https://d2l.discourse.group/t/338)

<!--en:e51f0e77-->
Decodificación y generación<br>**búsqueda voraz · búsqueda en haz y normalización por longitud · escalado por temperatura · muestreo top-k, por núcleo (top-p) y min-p · distinct-n y complejidad**

<!--en:382a8777-->
::: {.slide title="El problema de la decodificación: 10¹⁵⁰ continuaciones candidatas"}

<!--en:6a8b1bbc-->
[Motivación y espacio de búsqueda combinatorio]{.kicker}

<!--en:733a6174-->
- **La maximización global exacta es intratable:** Con un vocabulario de 1027 tokens BPE y un horizonte de 50 tokens, hay $1027^{50} > 10^{150}$ continuaciones posibles. Ningún decodificador puede enumerar todos los caminos del árbol de búsqueda.

<!--en:487ca1bd-->
- **El dilema entre maximización y muestreo:** Elegir siempre el token más probable atrapa enseguida al generador en bucles de repetición deterministas. Con el muestreo sin truncamiento, en cambio, se pueden extraer tokens de baja probabilidad de la cola y desviar el resto de la generación.

<!--en:e8e02fea-->
::: {.slide title="Dos familias de decodificadores: maximización frente a muestreo"}

<!--en:84ed5415-->
[Selección del decodificador según la tarea]{.kicker}

<!--en:425a8216-->
La elección entre buscar una secuencia de alta probabilidad y extraer una muestra al azar depende ante todo de la **entropía de la tarea**:

<!--en:f3c1f84e-->
- **Decodificadores por maximización (búsqueda voraz y búsqueda en haz):** Aproximan $\operatorname*{argmax}_{x_{1:T}} P(x_{1:T})$. Son los más adecuados para **tareas restringidas de baja entropía** (reconocimiento del habla, traducción automática, OCR), en las que una entrada admite pocas salidas correctas.

<!--en:c3b39c67-->
- **Decodificadores por muestreo truncado (temperatura, top-$k$, top-$p$, min-$p$):** Modifican o recortan la cola poco fiable de $P(x_t \mid x_{<t})$, donde se concentran los tokens de baja probabilidad. Luego extraen un token al azar según la distribución resultante. Son la opción habitual para la **generación abierta** (diálogo, escritura creativa), donde un modelo bien calibrado reparte la masa de probabilidad entre muchas continuaciones válidas.

<!--en:06a3d771-->
::: {.slide title="Interfaz independiente del modelo para los logits del siguiente token"}

<!--en:a4cfca2d-->
[Interfaz común a todos los decodificadores]{.kicker}

<!--en:fec58a6a-->
Todos los algoritmos de decodificación de esta sección acceden al modelo de lenguaje con RNN ya entrenado (`RNNLM`, $d = 512, h = 128$, perplejidad de validación $\approx 60$) solo a través de una función que actúa como caja negra. La función `step_fn(ids) -> logits` devuelve un vector 1D de NumPy de longitud $|\mathcal{V}| = 1{,}027$:

<!--en:b9eb8441-->
- **Independencia de la arquitectura y del framework:** `step_fn` recibe una lista de identificadores enteros de tokens y devuelve los logits del siguiente token en un array de NumPy. Así, el mismo código del decodificador funciona con una RNN, un modelo de espacio de estados o un Transformer en cualquier framework.

<!--en:6d5809a0-->
::: {.slide title="La miopía de la decodificación voraz"}

<!--en:7e9b065b-->
[Métodos de maximización I: búsqueda voraz]{.kicker}

<!--en:bf9249cd-->
- **Una llamada al modelo por token:** La decodificación es rápida y determinista. En cada paso se elige el token más probable y la elección es definitiva.

<!--en:86283f26-->
- **Por qué es miope elegir el token más probable en cada paso:** Si se elige $A$ en el paso 1 ($0.50 > 0.40$), las probabilidades del paso 2 están muy repartidas. La mejor continuación alcanza una probabilidad conjunta de $0.50 \times 0.30 = 0.15$. Así se descarta la rama $B$, cuya continuación más probable alcanza $0.40 \times 0.90 = 0.36$ ($2.4\times$ la probabilidad anterior).

<!--en:1840bcec-->
::: {.slide title="Degeneración del texto generado por redes neuronales: ciclos límite deterministas"}

<!--en:b898b6fc-->
[Por qué la decodificación voraz entra en un bucle]{.kicker}

<!--en:6dff4cdc-->
Al generar 50 tokens con decodificación voraz a partir de `'The Time Traveller'` y de `'It seemed to me that'`, se observa un segundo fallo, aún más grave, que consiste en la formación de **bucles de repetición**:

<!--en:0beb3d70-->
- **Atractores deterministas en el espacio de estados:** En una RNN autorregresiva con decodificación voraz, tanto $\mathbf{H}_t = g(\mathbf{H}_{t-1}, x_t)$ como $x_t = \operatorname*{argmax} \mathbf{O}_{t-1}$ son funciones deterministas. Si la trayectoria vuelve exactamente a un estado oculto por el que pasó unos tokens antes, queda atrapada para siempre en un ciclo periódico.

<!--en:86dc4ffd-->
- **El fenómeno también se observa en modelos grandes:** Holtzman et al. (2020) mostraron la misma **degeneración del texto generado por redes neuronales** en GPT-2 Large (774 millones de parámetros) al aplicar la maximización de la verosimilitud a la generación abierta.

<!--en:c195cb3a-->
::: {.slide title="Búsqueda en haz: conservación de las w mejores hipótesis parciales"}

<!--en:c03324e3-->
[Métodos de maximización II: búsqueda en haz]{.kicker}

<!--en:086e105d-->
La **búsqueda en haz** mitiga la miopía de la búsqueda voraz. En cada paso, el haz conserva los $w$ prefijos activos con mayor puntuación. La búsqueda voraz corresponde a un **ancho del haz** $w = 1$. Cuando $w \to \infty$, la búsqueda en haz se aproxima a la búsqueda exhaustiva.

<!--en:b8a8db5a-->
- **Bucle de expansión y poda (ancho del haz $w = 2$, $|\mathcal{V}| = 5$):**
  1. **Paso 1:** Conservar los $w = 2$ tokens iniciales más probables ($A$ y $C$).
  2. **Paso 2:** Extender cada prefijo activo con cada uno de los $|\mathcal{V}|$ tokens ($w|\mathcal{V}| = 10$ candidatos), puntuar los candidatos según su log-probabilidad acumulada $\log P(x_1) + \log P(x_2 \mid x_1)$ y conservar solo los $w = 2$ de mayor puntuación ($AB$ y $CE$).
  3. **Paso $T$:** El número total de candidatos puntuados crece linealmente con el número de pasos, según $O(w|\mathcal{V}|T)$ (en el ejemplo, $5 + 10 + 10 = 25$ en lugar de $|\mathcal{V}|^3 = 125$).

<!--en:552f8d43-->
::: {.slide title="Normalización por longitud cuando las hipótesis pueden terminar antes"}

<!--en:67f853f9-->
[Comparación de hipótesis de distinta longitud]{.kicker}

<!--en:157714a7-->
- **Por qué la log-verosimilitud sin normalizar ($\beta = 0$) favorece las secuencias cortas:** Cada término cumple $\log P \le 0$. Por tanto, al añadir tokens, la log-probabilidad acumulada nunca aumenta, lo que favorece la emisión prematura de `<eos>`.

<!--en:9943224d-->
- **Exponente de interpolación $\beta \in [0, 1]$ (Wu et al., 2016):** Con $\beta \approx 0.75$ se logra un equilibrio entre la log-probabilidad acumulada y la log-probabilidad media por token ($\beta = 1$).

<!--en:2645036f-->
::: {.slide title="Implementación de la búsqueda en haz con normalización por longitud"}

<!--en:98121462-->
[Implementación desde cero y evaluación]{.kicker}

<!--en:ea32d07b-->
De cada prefijo activo pueden quedar como máximo $w$ extensiones en el haz, por lo que basta con conservar sus $w$ tokens más probables:

<!--en:6a78f7c7-->
::: {.slide title="Implementación de la búsqueda en haz con normalización por longitud (cont.)"}

<!--en:98121462-2-->
[Implementación desde cero y evaluación]{.kicker}

<!--en:68b42c71-->
- **Mayor probabilidad según el modelo y repetición persistente:** Al ampliar el haz ($w = 1 \to 4$), se obtienen continuaciones con puntuaciones menos negativas al normalizar la log-probabilidad por longitud. Aun así, en la generación abierta el texto acaba repitiendo las mismas frases.

<!--en:3fdbf6ef-->
::: {.slide title="Muestreo ancestral y el problema de la cola poco fiable"}

<!--en:43fe5c69-->
[Métodos de muestreo: motivación]{.kicker}

<!--en:27761e91-->
- **Por qué el muestreo puro puede desviar la generación (Holtzman et al., 2020):** La función softmax asigna probabilidad positiva a los $|\mathcal{V}| = 1{,}027$ tokens. Tras `'The Time Traveller'`, los 140-174 tokens más probables reúnen el $90\%$ de la masa. Los $\sim 850$-890 tokens poco plausibles de la cola se reparten **hasta el $10\%$ en cada paso**.

<!--en:9d242715-->
- **Riesgo acumulado en 50 pasos:** Con una probabilidad del $10\%$ de extraer un token de la cola en cada paso, solo una fracción de $(1 - 0.1)^{50} \approx 0.005$ de las continuaciones de 50 tokens evita introducir un token de la cola que desvíe el contexto posterior.

<!--en:a50fdd45-->
::: {.slide title="Escalado por temperatura y cambios en la entropía de la distribución softmax"}

<!--en:deed951b-->
[Control del muestreo I: temperatura]{.kicker}

<!--en:4ddd5f76-->
El **escalado por temperatura** divide el vector de logits $\mathbf{o} \in \mathbb{R}^{|\mathcal{V}|}$ por $\tau > 0$ antes de aplicar la función softmax:

<!--en:09de5c76-->
- **Tres regímenes:** Cuando $\tau \to 0^+$, el muestreo converge a la elección voraz y determinista del token más probable. Con $\tau = 1$ se recupera el muestreo ancestral sin cambios. Con $\tau > 1$ la distribución se aplana y se acerca a la uniforme (con $\tau = 2.0$, los bytes de la cola producen texto que deja de ser reconocible como inglés e incluso secuencias no válidas en UTF-8).

<!--en:bfc1116f-->
- **Por qué la temperatura por sí sola es poco selectiva:** Reducir $\tau$ (p. ej., a $\tau = 0.5$) suprime la cola poco fiable solo a costa de reducir drásticamente la diversidad entre los 3-5 tokens plausibles más probables.

<!--en:01ad918e-->
::: {.slide title="Tres reglas de truncamiento de la cola: top-k, top-p y min-p"}

<!--en:d439d5db-->
[Control del muestreo II: truncamiento de la cola]{.kicker}

<!--en:e83c25f2-->
Para preservar las probabilidades relativas de los tokens más probables, en el **muestreo truncado** se ordenan los tokens por probabilidad decreciente, $P(x_{(1)}) \ge P(x_{(2)}) \ge \cdots \ge P(x_{(|\mathcal{V}|)})$. Se asigna probabilidad cero a los tokens posteriores a la posición de corte $K$. Se renormalizan las probabilidades de los tokens que quedan y se extrae uno al azar:

<!--en:c37bbcaf-->
| Regla de truncamiento | Soporte tras el truncamiento $\mathcal{S}$ | Distribución de ejemplo $(0.45, 0.25, 0.15, 0.10, 0.05)$ | Adaptación a la entropía del modelo |

<!--en:ac77fc54-->
| **Top-$k$** (Fan et al., 2018) | Número fijo de tokens, en orden de probabilidad: $\{x_{(1)}, \ldots, x_{(k)}\}$ | $k = 2 \implies \{0, 1\}$ (masa $0.70$) | **Ninguna (regla rígida):** Conserva $k$ tokens tanto si la entropía es cercana a $0$ como si es alta |

<!--en:28486a6e-->
| **Top-$p$ / por núcleo** (Holtzman et al., 2020) | Conjunto mínimo de los tokens más probables que cumple $\sum_{i=1}^K P(x_{(i)}) \ge p$ | $p = 0.80 \implies \{0, 1, 2\}$ (masa acumulada $0.85 \ge 0.80$) | **Masa acumulada:** Conserva menos tokens cuando la distribución está concentrada y más cuando es plana |

<!--en:3e64fabe-->
| **Min-$p$** (Nguyen et al., 2025) | Umbral mínimo relativo: $\{x : P(x) \ge p_{\min}\,P(x_{(1)})\}$ | $p_{\min} = 0.50 \implies P(x) \ge 0.225 \implies \{0, 1\}$ | **Respecto al token más probable:** El umbral es directamente proporcional a la probabilidad máxima $P(x_{(1)})$ |

<!--en:f65aa0b3-->
::: {.slide title="Muestreador unificado con reglas combinables en quince líneas"}

<!--en:c8bf2621-->
[Implementación desde cero]{.kicker}

<!--en:bc8537c5-->
Una vez ordenados los tokens de mayor a menor probabilidad, cada regla determina cuántos de los primeros se conservan (`keep`) para renormalizar sus probabilidades:

<!--en:76185249-->
::: {.slide title="Muestreador unificado con reglas combinables en quince líneas (cont.)"}

<!--en:c8bf2621-2-->
[Implementación desde cero]{.kicker}

<!--en:0d683c4f-->
::: {.slide title="Interpretación geométrica de los umbrales de corte en un modelo entrenado"}

<!--en:15f6d797-->
[Visualización del truncamiento en escala doblemente logarítmica]{.kicker}

<!--en:2d78347d-->
Se representan de mayor a menor, en escala doblemente logarítmica, las probabilidades que la RNN entrenada asigna al siguiente token tras `'The Time Traveller'`. Cada regla de truncamiento tiene así una interpretación geométrica:

<!--en:3ce6ad75-->
- **Tokens más probables y cola de la distribución:** Las probabilidades disminuyen gradualmente en las posiciones $1\text{--}100$ ($\approx 0.1 \to 10^{-3}$) y luego caen con rapidez a lo largo de una cola poco fiable de 900 tokens.

<!--en:00c3c71b-->
- **Cortes verticales y horizontales:**
  - **Top-$k$ ($k = 20$, línea magenta discontinua):** Línea vertical fija en la posición 20.
  - **Top-$p$ ($p = 0.9$, verde):** La línea vertical se sitúa en la primera posición donde la masa acumulada alcanza el $90\%$.
  - **Min-$p$ ($p_{\min} = 0.05$, rojo):** Línea horizontal al $5\%$ de la probabilidad máxima, la de la posición 1 ($0.05\,P(x_{(1)})$). Se descartan todos los tokens que quedan por debajo.

<!--en:ccb91191-->
::: {.slide title="Umbrales de corte adaptativos según la confianza del modelo"}

<!--en:a769b164-->
[Contextos con una predicción dominante o incierta]{.kicker}

<!--en:03b551d9-->
Tras el prefijo `'The Time Traveller'`, el siguiente token es incierto. Tras `'The Time'`, es muy predecible (en 11 de las 13 apariciones de este prefijo en la novela corta, le sigue `' Traveller'`). La comparación muestra cómo se comportan los tres umbrales de corte a distintos niveles de entropía:

<!--en:4d43d74a-->
- **Cuando el modelo predice con confianza (`'The Time'`, $P_{\max}$ alta):** Top-$k = 20$ admite sin necesidad 19 tokens poco probables. Tanto top-$p$ como min-$p$ reducen drásticamente la selección a unos pocos candidatos.

<!--en:ade848a3-->
- **Cuando la predicción es incierta (`'The Time Traveller'`, probabilidades similares entre los tokens más probables):** Para acumular el $90\%$ de la masa de probabilidad, **top-$p = 0.9$ debe adentrarse en la cola y conservar unos 140-175 tokens**. En cambio, **min-$p = 0.05$ solo conserva los tokens cuya probabilidad es como máximo $20\times$ menor que la máxima** (entre unas 10 y 30 opciones plausibles).

<!--en:5bd961bb-->
::: {.slide title="Comparación del texto generado con distintas estrategias de decodificación" layout="tall-output"}

<!--en:3661dca8-->
[Comparación cualitativa de las continuaciones]{.kicker}

<!--en:ad606adc-->
La mejora cualitativa se aprecia enseguida al generar continuaciones de 50 tokens a partir de `'The Time Traveller'` con la decodificación voraz, el muestreo puro ($\tau = 1$) y los tres métodos de muestreo truncado:

<!--en:16aa8159-->
- **Fin del ciclo y de las uniones inverosímiles:** La decodificación voraz cae en un bucle determinista. El muestreo puro con $\tau = 1$ a veces genera combinaciones inverosímiles de subpalabras. Las variantes `top-k=20`, `top-p=0.9` y `min-p=0.05` generan continuaciones variadas sin caer en bucles.

<!--en:4978ff99-->
::: {.slide title="Comparación cuantitativa de la verosimilitud y la diversidad (distinct-3)"}

<!--en:dee4a510-->
[Evaluación sistemática con 20 prompts]{.kicker}

<!--en:2be1a899-->
Para cuantificar el compromiso entre la **verosimilitud según el modelo** (log-probabilidad media por token generado) y la **diversidad léxica**, se usa **$\textrm{distinct-}3$**, el cociente entre el número de 3-gramas distintos y el total de 3-gramas. Un valor de $1.00$ indica que ninguno se repite. Para cada estrategia, la métrica se calcula en continuaciones de 100 tokens generadas a partir de 20 prefijos elegidos al azar:

<!--en:ff1fb113-->
- **Pérdida de diversidad al maximizar:** La decodificación voraz y la búsqueda en haz ($w = 4$) alcanzan las mayores log-probabilidades por token (de $\approx -1.5$ a $-2.2$ nats, con ventaja para la búsqueda en haz). Sin embargo, sus puntuaciones `distinct-3` caen a $\approx 0.15\text{--}0.30$ porque más del $70\%$ de las ocurrencias de 3-gramas son repeticiones.

<!--en:81167cad-->
- **Equilibrio con el muestreo truncado:** El muestreo puro ($\tau = 1$) alcanza un valor de `distinct-3` de $\approx 0.99$, pero la log-probabilidad es baja ($\approx -4.0$ nats por token). Con `top-k=20` y `min-p=0.05` se conserva casi la misma diversidad (`distinct-3` $\approx 0.97\text{--}0.99$) y la log-probabilidad por token aumenta en un nat, hasta $\approx -2.9$ nats.

<!--en:632b4a2f-->
::: {.slide title="Por qué la perplejidad evalúa los modelos y no los decodificadores"}

<!--en:943cfd09-->
[Distinción entre calidad del modelo y elección del decodificador]{.kicker}

<!--en:9f904d20-->
Un error frecuente al trabajar con modelos de lenguaje es intentar ordenar los algoritmos de decodificación según la perplejidad o la log-verosimilitud que el modelo asigna al texto generado:

<!--en:87baffb2-->
- **La perplejidad evalúa el modelo con textos escritos por personas:** $\textrm{PPL} = \exp(-\frac{1}{T}\sum_t \log P(x_t \mid x_{<t}))$ resume las probabilidades que el modelo asigna a los tokens observados en **pasajes de referencia reservados para la evaluación**, antes de que intervenga un decodificador.

<!--en:59ed3865-->
- **Por qué evaluar el texto generado por su verosimilitud es circular:** Puntuar las salidas generadas con $\frac{1}{T}\sum_t \log P(\hat{x}_t \mid \hat{x}_{<t})$ favorece por construcción a los métodos de maximización, como la decodificación voraz y la búsqueda en haz. Pueden resultar «ganadores» incluso si el texto degenera en un bucle (`"and the time traveller and the time traveller..."`).

<!--en:72463ab3-->
- **Cómo evaluar los decodificadores:** Usar indicadores de la forma del texto (`distinct-n`, tasa de repetición) para detectar la degeneración. En tareas restringidas, usar métricas que comparan la salida con una referencia (BLEU, COMET, WER). En generación abierta, recurrir a pruebas de preferencia a ciegas con lectores o a evaluadores calibrados.

<!--en:28fc4d68-->
::: {.slide title="Complejidad de la inferencia: O(T²) sin estado frente a O(T) con el estado en caché"}

<!--en:372b3dfb-->
[Costo computacional de la generación autorregresiva]{.kicker}

<!--en:c61c7b41-->
- **Reevaluación del prefijo sin estado (`step_fn(ids)`):** Volver a ejecutar la red sobre el prefijo $x_{1:t}$ en cada paso $t$ requiere en total $\sum_{t=1}^T t = O(T^2)$ actualizaciones de la celda.

<!--en:88289b0e-->
- **Conservación del estado recurrente (`predict`):** Pasar $\mathbf{H}_{t-1} \in \mathbb{R}^h$ al paso siguiente requiere **1 actualización de la celda por token** ($O(T)$ en total). El estado ocupa $512$ bytes, sea cual sea la longitud de la secuencia.

<!--en:1e1e25d2-->
- **Próximas arquitecturas (capítulos §{num:chap_attention} y §{num:chap_modern_rnn}):** Actualizar $\mathbf{H}_t$ mediante recurrencias con puertas o modelos de espacio de estados (SSM) permite que los gradientes se propaguen a lo largo de muchos pasos con un uso de memoria de $O(1)$ (§{chap_modern_rnn}). Otra opción es conservar los vectores de clave y de valor (K/V) de todos los tokens anteriores para la autoatención, con un costo de memoria de $O(T)$ (§{chap_attention} a §{num:chap_transformers}).

<!--en:c7f49bfa-->
::: {.slide title="Repaso de conceptos: búsqueda en haz, umbrales de corte y complejidad"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:0cb208d9-->
Comprobar cómo se comportan los algoritmos de decodificación y qué costo computacional tienen:

<!--en:a02a797a-->
1. **Llamadas a la función en la búsqueda en haz:** El tamaño del vocabulario es $|\mathcal{V}| = 1{,}027$, la longitud de generación es $T = 50$ y el ancho del haz es $w = 4$. Si no aparece `<eos>` antes del final, ¿cuántas veces llama `beam_search` a `step_fn` en los 50 pasos? ¿Cuántas llamadas requiere la búsqueda exhaustiva entre las $|\mathcal{V}|^T$ secuencias?

<!--en:b0675967-->
2. **Top-$p$ frente a min-$p$ en una distribución con un pico pronunciado:** En el paso $t$, el token más probable tiene probabilidad $P(x_{(1)}) = 0.95$, el segundo tiene probabilidad $P(x_{(2)}) = 0.04$ y los 1025 tokens restantes se reparten una masa de $0.01$. ¿Qué tokens se conservan exactamente en cada caso, (a) con top-$p$ y $p = 0.90$ y (b) con min-$p$ y $p_{\min} = 0.05$?

<!--en:bdbca0f0-->
3. **Invariancia de la selección respecto a la temperatura:** `sample_next` aplica top-$k$, top-$p$ y min-$p$ *después* del escalado por temperatura $P_\tau(x) \propto P(x)^{1/\tau}$. ¿Cuál de las tres reglas conserva **exactamente el mismo conjunto de tokens en el soporte** para toda temperatura $\tau > 0$?

<!--en:ff395747-->
::: {.slide title="Repaso de conceptos: búsqueda en haz, umbrales de corte y complejidad (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:3491b2b0-->
1. **`beam_search` hace $1 + 49 \times 4 = 197$ llamadas a `step_fn`** (1 llamada con el prompt inicial en el paso 1 y $w = 4$ llamadas por paso en los pasos $2, \ldots, 50$). Así se puntúan $1027 + 49 \times 4 \times 1027 = 202{,}319$ extensiones candidatas, frente a las $> 10^{150}$ secuencias de la búsqueda exhaustiva.

<!--en:3ed3a13a-->
2. **(a) Top-$p$ ($p = 0.90$) conserva solo $1$ token ($x_{(1)}$)** porque su probabilidad ya alcanza el umbral ($0.95 \ge 0.90$). La elección es puramente voraz y excluye al segundo token más probable, con un $4\%$ de probabilidad. **(b) Min-$p$ ($p_{\min} = 0.05$) conserva $1$ token ($x_{(1)}$)** porque el umbral de corte cumple $0.05 \times 0.95 = 0.0475 > 0.04$ (también conservaría $x_{(2)}$ si $P(x_{(2)}) \ge 0.0475$).

<!--en:d384d9c4-->
3. **La selección de top-$k$ es invariante para toda temperatura $\tau > 0$:** La función $p \mapsto p^{1/\tau}$ es estrictamente creciente para todo $\tau > 0$, por lo que conserva el orden de los tokens según su probabilidad. Los primeros $k$ tokens son siempre los mismos. En cambio, con top-$p$ y min-$p$ el tamaño del soporte puede cambiar cuando $\tau$ aplana o concentra la distribución.

<!--en:6f976ef6-->
::: {.slide title="Resumen: comparación de estrategias de decodificación"}

<!--en:408fcbdb-->
[Puntos clave de la sección]{.kicker}

<!--en:a28594fa-->
| Estrategia | Regla de selección o truncamiento | Hiperparámetro principal | Adaptación a la forma de la distribución | Llamadas al modelo por paso | Uso principal y limitación |

<!--en:88b79d39-->
| **Decodificación voraz** | $x_t = \operatorname*{argmax}_{x} P(x \mid x_{<t})$ | Ninguno ($\tau = 0$) | Elección determinista de un único token de probabilidad máxima | $1$ | Método de referencia rápido, con elecciones miopes y bucles de repetición deterministas |

<!--en:92908a68-->
| **Búsqueda en haz** | Conserva los $w$ prefijos con mayor puntuación según $\frac{1}{T^\beta}\sum \log P$ | Ancho del haz $w$, exponente de normalización por longitud $\beta \approx 0.75$ | Sigue $w$ caminos en paralelo | $w$ | Método estándar en tareas restringidas como la traducción automática (MT) y el reconocimiento automático del habla (ASR). Puede caer en bucles en la generación abierta |

<!--en:891be1ca-->
| **Muestreo con temperatura** | Muestreo de $P_\tau(x) \propto \exp(o_x / \tau)$ | Temperatura $\tau > 0$ | Concentración ($\tau < 1$) o aplanamiento ($\tau > 1$) de toda la distribución | $1$ | Ajuste global de la entropía. Al bajar la temperatura para reducir la masa de la cola también disminuye la diversidad entre los tokens más probables |

<!--en:d211dd93-->
::: {.slide title="Resumen: comparación de estrategias de decodificación (cont.)"}

<!--en:408fcbdb-2-->
[Puntos clave de la sección]{.kicker}

<!--en:a28594fa-2-->
| Estrategia | Regla de selección o truncamiento | Hiperparámetro principal | Adaptación a la forma de la distribución | Llamadas al modelo por paso | Uso principal y limitación |

<!--en:de4e8616-->
| **Muestreo top-$k$** | Muestrea entre los $k$ tokens más probables de $P_\tau$ | Número de tokens $k \in \{1, \ldots, \lvert\mathcal{V}\rvert\}$ | **Tamaño fijo $k$**, sea cual sea la confianza del modelo | $1$ | Corta la cola después de la posición $k$. Puede admitir hasta $k-1$ tokens poco plausibles cuando la distribución presenta un pico pronunciado |

<!--en:f6e50e7f-->
| **Top-$p$ (muestreo por núcleo)** | Conjunto mínimo de los tokens más probables que cumple $\sum_{i=1}^K P_\tau(x_{(i)}) \ge p$ | Masa acumulada $p \in (0, 1)$ (p. ej., $0.9$) | **Tamaño variable para un umbral fijo de masa acumulada** (menos tokens si la distribución está concentrada y más si es plana) | $1$ | Adaptación a la entropía. Con una temperatura $\tau$ alta puede incluir cientos de tokens de una cola plana |

<!--en:34b4d761-->
| **Muestreo min-$p$** | Conserva $\{x : P_\tau(x) \ge p_{\min} P_\tau(x_{(1)})\}$ | Umbral mínimo relativo $p_{\min}$ (p. ej., $0.05$) | **Se adapta a la confianza del modelo** (el umbral es directamente proporcional a la probabilidad máxima $P_{\max}$) | $1$ | Robustez a distintas temperaturas. Descarte de los tokens de la cola cuya probabilidad queda por debajo del umbral relativo |
