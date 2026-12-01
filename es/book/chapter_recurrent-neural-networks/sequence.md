<!--en:dc36ac7b-->
# Trabajo con secuencias

<!--en:61354138-->
Cuando un cliente de correo reconoce el prefijo «Gracias por su», es natural que proponga continuaciones como «ayuda» o «tiempo». Del mismo modo, un servicio meteorológico que registra la temperatura cada hora se basa en las lecturas recientes para pronosticar la siguiente. En ambos casos, una buena predicción depende tanto de lo que apareció antes como del orden en que apareció. Si reordenamos las palabras y escribimos «su gracias por», la continuación cambia por completo. Una curva de temperatura descendente también requiere un pronóstico muy distinto al de una curva ascendente. Ninguno de los modelos de los capítulos anteriores capta directamente esta estructura, porque todos transforman una sola entrada de forma fija (un vector $\mathbf{x} \in \mathbb{R}^d$) en una salida y tratan cada ejemplo como independiente de los demás. Una oración, una grabación de audio o una serie de mediciones de un sensor incumplen ambos supuestos. En cada caso, la longitud varía de una instancia a otra y los elementos dependen en gran medida unos de otros.

<!--en:8b55dc8b-->
En esta sección planteamos el modelado de secuencias como un problema de regresión que ya sabemos resolver. Predecimos cada elemento a partir de los anteriores. A medida que crece el historial, lo reducimos a una entrada de tamaño fijo de una de dos maneras. Podemos conservar una ventana con las observaciones más recientes o actualizar un resumen de todo lo observado hasta el momento. Para poner a prueba estas ideas en un caso en que conocemos los valores de referencia exactos (en inglés, ground truth), ajustamos un modelo autorregresivo lineal con una ventana fija a una onda sinusoidal con ruido. Como veremos, la predicción a un paso es sencilla. En cambio, la predicción iterada a varios pasos, que reutiliza las predicciones del modelo como entradas, es considerablemente más difícil. En el resto del capítulo aplicaremos estos mismos principios al texto.

<!--en:f65a78d3-->
## Datos secuenciales

<!--en:c68629c6-->
Una *secuencia* es una lista ordenada de vectores de características $\mathbf{x}_1, \ldots, \mathbf{x}_T$ o, en el caso escalar, de valores $x_1, \ldots, x_T$. El índice $t \in \mathbb{Z}^+$ indica el *paso temporal* (en inglés, time step) y la longitud $T$ puede variar de una secuencia a otra. Abundan los ejemplos conocidos. Un texto es una secuencia de caracteres, subpalabras o palabras. El audio, tanto de voz como de música, es una secuencia de muestras de la forma de onda o de tramas de un espectrograma. En las series temporales, como las cotizaciones bursátiles, las lecturas de sensores o los signos vitales de un paciente, las mediciones llegan una a una.

<!--en:a982c6e3-->
Seguimos suponiendo que las secuencias *completas*, como documentos enteros o estancias hospitalarias completas, se extraen de forma independiente de una misma distribución sobre secuencias. Sin embargo, no podemos suponer que los elementos *dentro de* una secuencia sean independientes. La medicación que recibe un paciente el décimo día de hospitalización depende en gran medida de lo sucedido en los nueve días anteriores. Esta dependencia interna es precisamente lo que hace que el pasado sea informativo. Si los elementos consecutivos fueran independientes, condicionar la predicción a las observaciones anteriores no aportaría información sobre la siguiente. Tampoco necesitamos suponer que todas las posiciones de una secuencia compartan la misma distribución marginal. El último párrafo de un documento suele ser muy distinto de la primera oración. A lo largo del tratamiento, el estado de un paciente evoluciona hacia la recuperación o el deterioro.

<!--en:894ca335-->
Las tareas de predicción con secuencias adoptan varias formas. Podemos asignar una sola etiqueta a toda una secuencia, como al clasificar el sentimiento que expresa una reseña de cine. También podemos generar una secuencia a partir de una entrada fija, como al describir una imagen, o transformar una secuencia de entrada en una secuencia de salida, como al traducir una oración o transcribir el habla. Sin embargo, antes de abordar cualquier tarea con valores objetivo supervisados, conviene modelar la secuencia misma mediante una estimación de su probabilidad conjunta $P(x_1, \ldots, x_T)$. Para estimar esta distribución no hacen falta etiquetas externas, porque cada elemento sirve de valor objetivo para la predicción a partir de los elementos anteriores. Además, un modelo que asigna probabilidades a las secuencias puede tanto generar secuencias nuevas como ordenar las candidatas. Por ejemplo, puede elegir la más plausible de dos transcripciones de un mismo fragmento de audio.

<!--en:e481b0b6-->
## Modelos autorregresivos

<!--en:578125aa-->
Consideremos una serie numérica, como un índice bursátil o un registro horario de temperaturas. A quien hace el pronóstico y debe decidir cómo actuar ante la próxima medición le interesa ante todo la distribución condicional del próximo valor dadas todas las observaciones disponibles hasta el momento:

<!--en:e8ba4994-->
Como el prefijo $x_1, \ldots, x_{t-1}$ aparece a lo largo de todo el capítulo, lo abreviamos como $x_{<t}$. Incluso cuando resulta difícil estimar la distribución condicional completa, su esperanza condicional $\mathbb{E}[x_t \mid x_{<t}]$ ofrece un resumen útil. Podríamos intentar aproximarlo mediante regresión lineal (véase la :numref:`sec_linear_regression`). Todo modelo que predice una señal por regresión a partir de sus propios valores pasados se denomina *modelo autorregresivo*, ya que tanto las características como el valor objetivo proceden de la misma serie.

<!--en:63696e68-->
Sin embargo, enseguida surge una dificultad. El número de observaciones del prefijo $x_{<t}$ que condicionan la predicción crece con $t$. Por tanto, en cada paso temporal tenemos un número distinto de características y no podemos introducirlas directamente en un modelo con una entrada de tamaño fijo. Dos estrategias generales resuelven el problema al comprimir el historial en una representación de tamaño fijo, como muestra la :numref:`fig_ar-vs-latent`. Ambas son autorregresivas y solo difieren en cuánta información del pasado conservan.

<!--en:2b317836-->
### Ventanas fijas

<!--en:fb800885-->
La primera estrategia condiciona la predicción solo a las $m$ observaciones más recientes, $x_{t-m}, \ldots, x_{t-1}$, y descarta todo el historial anterior. Para todo $t > m$, cada ejemplo de entrenamiento tiene exactamente $m$ características. Por tanto, podemos aplicar directamente cualquier arquitectura con una entrada de tamaño fijo, ya sea lineal o profunda. Esta es la forma clásica de la autorregresión y llamamos *longitud de la ventana* a $m$. Las ventanas fijas son sencillas de implementar. También es fácil calcular en paralelo las predicciones de distintos pasos temporales, porque cada una depende solo de la rebanada de la serie que le corresponde. Su inconveniente es que imponen un límite estricto al historial. El modelo no tiene acceso a nada de lo que ocurrió hace más de $m$ pasos.

<!--en:0be973ac-->
### Resúmenes latentes

<!--en:632e477a-->
En la segunda estrategia, mantenemos un resumen de tamaño fijo $\mathbf{h}_t$ que abarca todas las observaciones $x_1, \ldots, x_t$. Con cada valor nuevo, actualizamos el resumen de forma recursiva mediante $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$ y lo usamos para predecir el siguiente elemento mediante $\hat{x}_{t+1} = f(\mathbf{h}_t)$. Como nunca observamos $\mathbf{h}_t$ directamente, llamamos a este modelo *modelo autorregresivo latente*. El vector de estado $\mathbf{h}_t$ ocupa siempre la misma cantidad de memoria, por mucho que crezca la secuencia. Así, el modelo puede resumir un historial de longitud arbitraria en un espacio acotado. Las redes neuronales recurrentes (en inglés, recurrent neural networks, RNN), que estudiaremos en la :numref:`sec_rnn`, son modelos autorregresivos latentes que aprenden una función de transición $g$. Lo mismo ocurre con los modelos de espacio de estados del :numref:`chap_modern_rnn`. En esos capítulos, las cuestiones centrales de diseño son qué debe recordar el estado oculto (en inglés, hidden state) y cómo actualizarlo de forma fiable.

<!--en:3e444837-->
![Dos formas de proporcionar una entrada de tamaño fijo a un modelo de secuencias. (Izquierda) Una ventana fija condiciona la predicción a las últimas $m$ observaciones y descarta las demás. (Derecha) Un resumen latente mantiene un estado $\mathbf{h}_t$ de tamaño fijo que resume todo el pasado.](../img/mdl-rnn-ar-vs-latent.svg)

<!--en:56544633-->
### De las distribuciones condicionales a las secuencias

<!--en:b2ebf13c-->
Sea cual sea la representación que elijamos, las distribuciones condicionales a un paso determinan por completo un modelo probabilístico de toda la secuencia. Por la *regla de la cadena de la probabilidad*, cualquier distribución conjunta se puede expresar como un producto de distribuciones condicionales, una por paso temporal. Cada factor corresponde a la distribución de un elemento dados todos los anteriores:

<!--en:da6c1542-->
Para $t = 1$, el prefijo $x_{<1}$ está vacío y el primer factor es $P(x_1)$. Como esta identidad es exacta para cualquier distribución conjunta sobre secuencias, modelar el siguiente elemento equivale matemáticamente a modelar la secuencia completa. Por ejemplo, para una frase de tres palabras,

<!--en:db4e2c4c-->
de modo que, si un modelo asigna a esos tres factores las probabilidades $0.05$, $0.01$ y $0.2$, la probabilidad conjunta de la frase es $10^{-4}$. En la práctica, para puntuar una secuencia sumamos los logaritmos de las probabilidades condicionales en vez de multiplicar directamente esas probabilidades. Así evitamos el subdesbordamiento numérico (en inglés, underflow) en secuencias largas. Para generar una secuencia nueva, invertimos el proceso. Primero muestreamos $x_1$, luego muestreamos $x_2$ dado $x_1$ y seguimos usando cada nuevo valor para condicionar la distribución del siguiente.

<!--en:592d8204-->
En la :eqref:`eq_chain_rule` elegimos implícitamente un orden al factorizar la probabilidad de la secuencia de izquierda a derecha. En principio, cualquier permutación de los índices da una factorización matemáticamente válida. Sin embargo, cuando hay relaciones causales, suele ser mucho más fácil modelar el proceso en orden cronológico. Esto se debe a que predecir un efecto a partir de sus causas suele ser más sencillo que invertir el proceso :cite:`Peters.Janzing.Scholkopf.2017`. Como en la práctica también queremos predecir el futuro a partir del pasado, en todo el capítulo factorizamos las probabilidades de las secuencias de izquierda a derecha.

<!--en:1a1472de-->
Cuando los elementos de la secuencia son tokens discretos, cada distribución condicional actúa como un clasificador sobre el vocabulario. La tarea de estimar $P(x_1, \ldots, x_T)$ se conoce como *modelado del lenguaje* (en inglés, language modeling) y se estudia en la :numref:`sec_language-model`. En el resto de esta sección seguiremos trabajando con valores continuos para centrarnos en cómo funciona la predicción autorregresiva.

<!--en:cd034ab6-->
## Modelos de Markov y estacionariedad

<!--en:12aecfa3-->
Al usar una ventana fija, suponemos que podemos descartar las observaciones más antiguas sin perder capacidad predictiva. Al ajustar un único modelo para todos los pasos temporales, suponemos que la regla de predicción no cambia con el tiempo. Ambos supuestos corresponden a conceptos clásicos de la probabilidad y del análisis de series temporales.

<!--en:435b801b-->
### La condición de Markov

<!--en:455884ce-->
Si los $m$ pasos más recientes aportan tanta información para predecir como el historial completo, decimos que la secuencia satisface una *condición de Markov*. Dado el pasado reciente, el futuro es condicionalmente independiente del pasado lejano. Cuando $m = 1$, el proceso sigue un modelo de Markov de *primer orden*. En general, se trata de un modelo de Markov de orden $m^{\textrm{th}}$. Si se cumple la condición de primer orden, cada factor condicional de la :eqref:`eq_chain_rule` depende solo de la observación inmediatamente anterior. La probabilidad conjunta se reduce entonces a un producto de factores que dependen de pares consecutivos:

<!--en:0faf688e-->
Las secuencias reales rara vez cumplen exactamente una condición de Markov. En textos en lenguaje natural, ampliar el contexto sigue aportando información útil, aunque cada token adicional aporta menos que el anterior. Aun así, en la práctica suele ser necesario suponer una condición de Markov de orden $m^{\textrm{th}}$ para que sea viable evaluar el modelo y estimarlo con una cantidad finita de datos. Incluso los modelos de lenguaje de gran tamaño actuales limitan el historial a una ventana de contexto acotada. Para secuencias discretas, el modelo de Markov más sencillo estima $P(x_t \mid x_{t-1})$ directamente a partir del recuento de las veces que cada valor sigue a cada contexto. Este es el principio de los modelos de lenguaje de $n$-gramas que construiremos en la :numref:`sec_language-model`.

<!--en:93449f23-->
### Estacionariedad

<!--en:26549769-->
Al ajustar un único predictor para todos los pasos temporales, suponemos también que la *dinámica* que genera cada elemento a partir de los anteriores se mantiene en el tiempo. Los procesos con esta propiedad se denominan *homogéneos en el tiempo*. En aprendizaje automático es mucho más habitual llamarlos *estacionarios*, aunque este uso es menos preciso. Los valores observados pueden fluctuar mucho. Para un mismo contexto, la distribución condicional $P(x_t \mid x_{t-m}, \ldots, x_{t-1})$ permanece constante en el tiempo. Una regla de transición fija no exige que todas las observaciones estén idénticamente distribuidas. El final de un documento difiere del comienzo porque la misma regla se aplica en contextos distintos. La estacionariedad justifica agrupar ejemplos de distintos tramos de una secuencia o de varias secuencias. Al deslizar una ventana a lo largo de cada serie, reunimos esos ejemplos en un único conjunto de entrenamiento.

<!--en:53e956e5-->
## Predicción de una onda sinusoidal con ruido

<!--en:b18f8a64-->
Para ver cómo se aplican estos conceptos, usaremos datos sintéticos cuya señal sin ruido conocemos con exactitud. Ajustemos un modelo autorregresivo sencillo y comparemos la predicción a un paso con la predicción iterada a varios pasos.

<!--en:b283db49-->
### Datos y modelo

<!--en:0bd5863f-->
Generamos una serie de $T = 1000$ pasos temporales a partir de una onda sinusoidal con ruido, $x_t = \sin(0.01\, t) + \epsilon_t$, donde el ruido aditivo $\epsilon_t \sim \mathcal{N}(0, 0.2^2)$ se muestrea de forma independiente en cada paso. A esta frecuencia, un período completo abarca $2\pi / 0.01 \approx 628$ pasos.

<!--en:78791433-->
Al crear una instancia de `Data` y representar `data.x` en función de `data.time`, vemos aproximadamente un período y medio de la oscilación con ruido.

<!--en:48f794ca-->
Para obtener ejemplos de entrenamiento supervisado a partir de esta serie, usamos una ventana fija de longitud $m$. Cada ejemplo empareja el vector de características $(x_{t-m}, \ldots, x_{t-1})$ con la etiqueta $y = x_t$. Así obtenemos $T - m$ ejemplos en total, ya que descartamos los primeros $m$ elementos por falta de historial. Una alternativa habitual es el relleno con ceros (en inglés, zero padding). El método `lag_features` construye de una sola vez toda la matriz de características, con una columna por retardo (en inglés, lag). El cargador de datos usa para el entrenamiento los primeros 600 ejemplos, que abarcan algo menos de un período completo de la onda sinusoidal. La :numref:`fig_lag-matrix` muestra la tabla resultante para $m = 4$ y $T = 1000$.

<!--en:536cd0d5-->
![Características retardadas y etiquetas para $m = 4$ y $T = 1000$. La fila $i$ empareja los cuatro valores $(x_i, \ldots, x_{i+3})$ con la etiqueta $x_{i+4}$, de modo que la última de las 996 filas termina en $x_{1000}$. Las primeras 600 filas se usan para entrenamiento y las 396 restantes para validación.](../img/mdl-rnn-lag-matrix.svg)

<!--en:9540c9ec-->
Como predictor usamos una regresión lineal ordinaria con las $m = 4$ características retardadas. Es difícil imaginar un modelo autorregresivo más sencillo.

<!--en:34723083-->
### Predicción a un paso

<!--en:6ce4ef32-->
Empecemos por el caso sencillo. En cada paso temporal, predecimos $\hat{x}_t$ a partir de los $m$ valores *observados* inmediatamente anteriores, para $t > m$.

<!--en:2049d6a6-->
Superponemos la curva de las predicciones a un paso de `onestep_preds` a la de los valores observados de `labels` para los $T - m = 996$ pasos temporales.

<!--en:69295ffa-->
Las predicciones a un paso siguen de cerca la onda subyacente, incluso después de los primeros 600 ejemplos, cuando evaluamos el modelo con datos que quedan fuera de la partición de entrenamiento.

<!--en:679aecbc-->
### Predicción iterada a varios pasos

<!--en:4e234952-->
Predecir varios pasos por adelantado es mucho más difícil. Supongamos que las observaciones terminan en el paso temporal $t$ y queremos predecir $\hat{x}_{t+5}$. No podemos aplicar directamente el predictor a un paso porque aún no hemos observado $x_{t+1}, \ldots, x_{t+4}$. Para avanzar un paso temporal cada vez, volvemos a introducir en el modelo sus propias predicciones como si fueran observaciones reales:

<!--en:f16e4a8a-->
A partir del quinto paso, el modelo solo cuenta con sus propias predicciones anteriores. A $\hat{x}_{t+k}$ la llamamos *predicción a $k$ pasos*. El proceso de encadenar predicciones a un paso se denomina *predicción iterada* (en inglés, rollout). El siguiente código aplica el modelo lineal de forma iterada desde $t = 604$, el paso del último valor usado para el entrenamiento, hasta el final de la serie.

<!--en:4b2d52cc-->
En JAX, el bucle que recorre los pasos temporales se implementa con `jax.lax.scan`, que pasa la ventana de un paso al siguiente y apila las predicciones.

<!--en:bcdfab8c-->
La predicción iterada no logra seguir la oscilación. Parte de un valor cercano al nivel de la última ventana observada y se acerca poco a poco a una constante, mientras la onda real sigue subiendo y bajando. ¿Cómo puede fallar de esta manera un modelo con un error tan bajo a un paso? Basta con examinar los pesos aprendidos para entenderlo.

<!--en:2f3d04a5-->
Los cuatro pesos están cerca de $1/4$, de modo que el modelo ha aprendido a predecir la siguiente observación con la media de las cuatro anteriores. Para predecir a un paso, es una estrategia razonable. La onda sinusoidal varía como máximo $0.01$ por paso, mientras que el ruido aditivo tiene una desviación estándar de $0.2$. Al promediar cuatro mediciones ruidosas, reducimos la varianza del ruido a la cuarta parte (de $0.04$ a $0.01$). Como la curva varía lentamente, seguirla con uno o dos pasos de retraso introduce un sesgo despreciable. Sin embargo, cuando una media móvil (en inglés, moving average) recibe sus propias salidas como entradas, solo puede prolongar el nivel actual. Como los pesos suman algo menos de uno, ese nivel decae lentamente hacia el punto fijo de la predicción iterada, $b / (1 - \sum_i w_i)$, donde $b$ es el término de sesgo. El punto fijo es el cociente de dos números pequeños, por lo que el valor exacto de la asíntota varía de una ejecución a otra. El modelo nunca aprendió la curvatura de la onda sinusoidal porque hacerlo apenas mejoraba la función objetivo a un paso. A horizontes largos, esa omisión domina el error. La linealidad por sí sola no explica el fallo. Sin ruido, la onda sinusoidal satisface la relación de recurrencia exacta de segundo orden $x_t = 2\cos(0.01)\, x_{t-1} - x_{t-2}$. Por tanto, bastarían dos valores retardados con pesos cercanos a $2$ y $-1$ para reproducir la oscilación indefinidamente. Sin embargo, en presencia de ruido, esos pesos multiplicarían por cinco la varianza del ruido. Por eso, al minimizar el error cuadrático a un paso, el ajuste favorece el promedio (ejercicio :exref:`ex_sequence-window-length`).

<!--en:085ddbf8-->
### Crecimiento del error con el horizonte de predicción

<!--en:405b0864-->
Para medir con qué rapidez empeora la predicción al aumentar el horizonte $k$, calculamos simultáneamente las predicciones a $k$ pasos desde todas las posiciones iniciales válidas de la serie. La función auxiliar `k_step_pred` mantiene una lista de columnas, cada una con un elemento por posición inicial. Empieza con las $m$ columnas de valores retardados observados. En cada iteración, añade una columna de predicciones calculadas a partir de las $m$ columnas más recientes. En la lista de predicciones que devuelve, la columna de índice $(j-1)^{\textrm{th}}$ contiene las predicciones a $j$ pasos.

<!--en:abe2f551-->
Con `k_step_pred`, obtenemos predicciones iteradas hasta un horizonte de $k = 64$ pasos desde cada ventana inicial válida de `data.x`.

<!--en:f731a3f8-->
Para los horizontes $k \in \{1, 4, 16, 64\}$, trazamos las curvas de predicción obtenidas de `preds` para ver cómo se acumulan los errores al aumentar el horizonte.

<!--en:a76ee624-->
Las predicciones a 1 y a 4 pasos siguen de cerca la serie. La predicción a 16 pasos muestra un retraso apreciable. A 64 pasos, la predicción parece una copia de la onda con un retraso de unos 64 pasos y una amplitud visiblemente menor. La atenuación de la amplitud depende de cuánto le falte a la suma de los pesos para llegar a uno. Podemos cuantificar este deterioro mediante el error cuadrático medio respecto a los valores observados. Como nivel de referencia usamos la varianza de la serie, que es el error cuadrático medio de una predicción constante igual a la media.

<!--en:53c3df48-->
A un paso, el error cuadrático medio se sitúa cerca de $0.05$. Es la suma de la varianza del ruido irreducible, $0.2^2 = 0.04$, y la varianza del ruido que queda al promediar cuatro observaciones, $0.01$. El retraso de fase explica casi todo el crecimiento del error con $k$. La predicción a $k$ pasos reproduce aproximadamente el nivel que tenía la serie $k$ pasos antes. Para estimar el error cuadrático adicional, elevamos al cuadrado el cambio de la onda sinusoidal en $k$ pasos. Al promediar ese cuadrado sobre las fases $a$ de la onda, obtenemos

<!--en:7fbc9091-->
que vale $0.001$ para $k = 4$, $0.013$ para $k = 16$ y $0.20$ para $k = 64$. Al sumar el error cuadrático medio de referencia a un paso, de $0.05$, obtenemos errores previstos de aproximadamente $0.05$, $0.05$, $0.065$ y $0.25$, valores muy cercanos a los que medimos. A 64 pasos, el error es entre cuatro y seis veces el error a un paso y ya alcanza aproximadamente la mitad de la varianza de toda la serie.

<!--en:77e3794b-->
El error se debe al retraso de fase. Como el modelo promedia los valores de entrada, amortigua las perturbaciones de las predicciones que recibe en los pasos siguientes. Por eso la predicción iterada se acerca gradualmente a una constante. La predicción a $k$ pasos se aparta del valor objetivo porque la onda real ya ha avanzado. En general, si entrenamos un modelo con una función objetivo a un paso, solo aprende lo que ayuda a predecir el paso siguiente. Al iterar la predicción durante muchos pasos, el rendimiento depende de que el modelo capte la dinámica real del proceso. Una pérdida baja a un paso no garantiza que la haya aprendido.

<!--en:519dd121-->
En la predicción iterada a varios pasos puede surgir otro problema más conocido, que este modelo lineal amortiguado no presenta. Cada error de predicción afecta a las entradas de los pasos siguientes y puede propagarse hasta el final de la secuencia. Si el modelo amplifica las perturbaciones, la predicción iterada puede alejarse cada vez más de la distribución de datos. En el modelado del lenguaje, unos pocos tokens muestreados pueden llevar al generador a producir expresiones poco naturales, muy distintas de las que aparecían en el entrenamiento. La continuación puede desviarse del tema o caer en un bucle de repeticiones. Por una razón similar, los simuladores de sistemas físicos ajustados con datos pueden perder estabilidad en trayectorias largas. Dos estrategias generales ayudan a reducir este desajuste. Durante el entrenamiento, podemos presentar al modelo tanto historiales observados como sus propias predicciones. Así, los prefijos imperfectos pasan a formar parte de los datos de entrenamiento. Durante la inferencia, la regla de decodificación convierte cada distribución predicha en una salida concreta. Podemos diseñarla para que descarte opciones poco probables que desvíen la predicción iterada. Volveremos a esta estrategia en la :numref:`sec_decoding` al estudiar la generación de texto. Primero necesitamos convertir el texto sin procesar en tokens que los modelos de secuencias puedan utilizar.

<!--en:30ac03ff-->
## Resumen

<!--en:042a4f01-->
Los modelos autorregresivos plantean el modelado de secuencias como un problema de predicción supervisada. Estiman cada elemento a partir de los anteriores con una ventana fija que abarca las $m$ observaciones más recientes (el principio en que se basan los $n$-gramas) o con un estado latente de tamaño acotado que resume todo el pasado (el principio en que se basan las redes recurrentes). Según la regla de la cadena de la probabilidad, el producto de las distribuciones condicionales a un paso da un modelo probabilístico completo que permite puntuar y generar secuencias. El ajuste de un único modelo para todos los pasos temporales se basa en el supuesto de estacionariedad. Según este supuesto, la regla condicional que genera cada elemento a partir de su historial no cambia con el tiempo. Por último, predecir bien a un paso no garantiza buenas predicciones a varios pasos, porque el entrenamiento a un paso solo favorece el uso de características de corto alcance. En el ejemplo de la onda sinusoidal con ruido, el modelo lineal que promedia las observaciones se acerca al error mínimo debido al ruido en la predicción a un paso. A 64 pasos, el error es entre cuatro y seis veces el error a un paso. Esta diferencia se observa incluso antes de tener en cuenta la deriva acumulativa de los modelos cuyos errores se amplifican durante la predicción iterada.

<!--en:2294243a-->
## Ejercicios

<!--en:e17a120d-->
1. [code] **Longitud de la ventana.** `Data` proporciona `m=4` características retardadas y `d2l.LinearRegression` ajusta el modelo con ellas.
    1. Aumente `m` y vuelva a entrenar el modelo. ¿Cuál es el menor número de observaciones previas a partir del cual deja de disminuir el error de validación?
    1. Elimine el término de ruido de `Data` y ajuste el modelo con `m=2`. Compare los dos pesos con $2\cos(0.01)$ y $-1$. Use el modelo para generar una predicción iterada. Luego vuelva a introducir el ruido con desviaciones estándar entre $0.001$ y $0.2$. ¿A partir de qué nivel de ruido los pesos aprendidos hacen que el modelo pase de reproducir la curvatura a promediar las observaciones?
   :exlabel:`ex_sequence-window-length`

<!--en:c233aa95-->
1. [code] **Modelo autorregresivo no lineal.** Sustituya `d2l.LinearRegression` por un MLP pequeño que use las mismas cuatro características retardadas y vuelva a entrenar el modelo. Si lo considera oportuno, aumente el número de épocas. ¿Cómo cambian las predicciones a un paso y a varios pasos?

<!--en:738ab061-->
1. [code] **Crecimiento del error con el horizonte de predicción.** Para cada $k$, el último elemento de la lista que devuelve `k_step_pred(model, data.x, data.m, k)` contiene las predicciones a $k$ pasos de los valores de `data.x[data.m+k-1:]`.
    1. Para $k \in \{1, 2, 4, \ldots, 256\}$, represente el error cuadrático medio a $k$ pasos en función de $k$, con el eje horizontal en escala logarítmica. ¿Dónde se curva hacia arriba la gráfica? ¿Qué relación tiene esa curvatura con la atenuación de la amplitud de las predicciones a 16 y 64 pasos?
    1. Encuentre el menor valor de $k$ para el que el error cuadrático medio a $k$ pasos supera la varianza de la serie. Más allá de este horizonte, ¿qué ventaja ofrece la predicción del modelo frente a la predicción constante?

<!--en:67a27f26-->
1. [code] **Retardos espaciados y medias por bloques.** ● Conserve cuatro características para `d2l.LinearRegression`, pero haga que abarquen un historial más largo. En un caso, use los valores retardados $x_{t-1}, x_{t-2}, x_{t-4}, x_{t-8}$. En el otro, use las cuatro medias por bloques $\frac{1}{4}\sum_{i=0}^{3} x_{t-4j+i}$ para $j = 1, \ldots, 4$. Compare los errores de validación de ambas variantes con los que se obtienen para $m = 4$ y $m = 16$. ¿Qué forma de construir las características mejora la predicción? ¿Por qué?

<!--en:49cb9c6e-->
1. [code] **Cambios de régimen.** ● Sustituya la única onda sinusoidal de `Data` por una serie que alterne entre $\sin(0.01\,t)$ y $\sin(0.05\,t)$ cada 200 pasos temporales. Conserve el ruido aditivo. Así, ambos regímenes aparecen tanto en los ejemplos de entrenamiento como en los de validación. La serie que alterna entre los dos regímenes incumple el supuesto de estacionariedad de la :numref:`subsec_stationarity`. Aun así, ¿puede un único modelo lineal con $m = 4$ ajustarse a ambos regímenes? ¿Por qué? Indique el error de entrenamiento y el de validación para cada régimen por separado e identifique las posiciones de la serie donde peor se ajusta el modelo.

<!--en:c2442f26-->
[Discusiones](https://d2l.discourse.group/t/113)

<!--en:5e820f28-->
[Discusiones](https://d2l.discourse.group/t/114)

<!--en:215d9bd1-->
[Discusiones](https://d2l.discourse.group/t/1048)

<!--en:5fe44a9a-->
[Discusiones](https://d2l.discourse.group/t/18010)

<!--en:3b45919c-->
Trabajo con secuencias<br>**autorregresión · ventanas fijas frente a estado latente · regla de la cadena de la probabilidad · modelos de Markov · estacionariedad · error de predicción iterada a varios pasos**

<!--en:e638d5a8-->
::: {.slide title="Por qué los datos secuenciales incumplen el supuesto i.i.d."}

<!--en:687ed302-->
[Motivación e idea central]{.kicker}

<!--en:98feba81-->
- **Longitud variable y orden temporal estricto:** La longitud $T$ de un documento, una forma de onda del habla o una serie de signos vitales varía de un ejemplo a otro. Alterar el orden de las palabras (*«Gracias por su»* $\to$ *«su gracias por»*) destruye el sentido de la frase.

<!--en:bdd78ab7-->
- **Dependencia estadística interna:** Aunque se pueden muestrear trayectorias distintas de forma independiente, los elementos consecutivos $x_t$ *dentro de* una secuencia dependen en gran medida de su prefijo $x_{<t} = (x_1, \ldots, x_{t-1})$.

<!--en:d1c851ad-->
- **Pérdida de calidad al predecir a varios pasos:** Para $x_t = \sin(0.01t) + \epsilon_t$, un modelo lineal que usa los 4 valores anteriores alcanza un error cuadrático medio casi óptimo a 1 paso ($\approx 0.05$), pero falla en la predicción iterada a 64 pasos (error cuadrático medio $\approx 0.25$).

<!--en:c7598575-->
::: {.slide title="Tipos de problemas de aprendizaje con secuencias"}

<!--en:b245e065-->
[Formulación del problema]{.kicker}

<!--en:830718db-->
- **Transformaciones supervisadas de secuencias:** Se puede asignar una sola categoría a una secuencia de longitud variable (**secuencia a etiqueta**), generar una secuencia a partir de una entrada fija (**entrada fija a secuencia**) o transformar una secuencia de entrada $\mathbf{x}_{1:T}$ en una secuencia objetivo $\mathbf{y}_{1:T'}$ sin alineación con la entrada (**secuencia a secuencia**).

<!--en:332639bb-->
- **Estimación no supervisada de la densidad:** Para modelar la probabilidad conjunta $P(x_1, \ldots, x_T)$ no se necesita **ninguna etiqueta externa**, porque cada elemento $x_t$ sirve como valor objetivo en la predicción supervisada a partir de su prefijo $x_{<t}$.

<!--en:788e499d-->
- **Dos usos:** Una distribución conjunta sobre secuencias permite ordenar los candidatos por la probabilidad que les asigna el modelo (p. ej., al volver a puntuar transcripciones en el reconocimiento automático del habla) y generar secuencias por muestreo ancestral.

<!--en:710ee506-->
::: {.slide title="Predicción autorregresiva y crecimiento del prefijo"}

<!--en:2a007293-->
[Modelos autorregresivos]{.kicker}

<!--en:950f935f-->
- **Por qué «autorregresivo»:** Tanto las características que condicionan la predicción, $x_{<t}$, como el objetivo de regresión, $x_t$, proceden de *exactamente la misma* serie subyacente.

<!--en:6de9991f-->
- **El problema de la dimensión variable:** En $t = 2$, el prefijo $x_{<2}$ tiene 1 característica. En $t = 500$, el prefijo $x_{<500}$ tiene 499 características. Los predictores con entrada de tamaño fijo requieren un número constante de características.

<!--en:aabfae73-->
- **Dos estrategias de compresión:** **Truncar** el prefijo $x_{<t}$ a una ventana fija de los $m$ pasos más recientes o actualizar un **estado latente recursivo** $\mathbf{h}_{t-1}$.

<!--en:db51337e-->
::: {.slide title="Ventanas fijas frente a un estado autorregresivo latente"}

<!--en:8b8c5735-->
[Dos estrategias de compresión]{.kicker}

<!--en:4857d85a-->
Ambas estrategias plantean el pronóstico de secuencias como un problema de predicción con una entrada de tamaño fijo. Cada una acota la memoria de forma distinta:

<!--en:3da4c77d-->
- **Estrategia 1 (ventana fija de $m$ pasos):** Condicionar la predicción solo a las $m$ observaciones más recientes $(x_{t-m}, \ldots, x_{t-1})$ y descartar $x_{\le t-m-1}$:
  $$\hat{x}_t = f(x_{t-m}, \ldots, x_{t-1})$$
  Es una estrategia sencilla que permite calcular en paralelo las predicciones para todo $t$, pero impone un **límite estricto de memoria** de $m$ pasos (la base de los modelos de $n$-gramas).

<!--en:d0dbbf59-->
- **Estrategia 2 (resumen autorregresivo latente):** Mantener un vector de dimensión fija $\mathbf{h}_t \in \mathbb{R}^h$ y actualizarlo de forma recursiva en cada paso:
  $$\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$$
  Del estado se obtiene la predicción $\hat{x}_{t+1} = f(\mathbf{h}_t)$. Así se resumen historiales arbitrariamente largos en espacio $O(1)$ (la base de las RNN y de los modelos de espacio de estados).

<!--en:bf490b9c-->
::: {.slide title="Regla de la cadena de la probabilidad para factorizar probabilidades conjuntas de secuencias"}

<!--en:bbdb2912-->
[Fundamento probabilístico]{.kicker}

<!--en:fe68b496-->
- **Equivalencia exacta:** Las distribuciones condicionales a un paso $P(x_t \mid x_{<t})$ determinan por completo la probabilidad conjunta de toda la secuencia.

<!--en:3e497fd3-->
- **Puntuación en el dominio logarítmico:** El producto de cientos de probabilidades en $(0, 1)$ puede sufrir subdesbordamiento en `float32` y dar $0.0$. En su lugar, se suman los logaritmos de las probabilidades $\sum_{t=1}^T \log P(x_t \mid x_{<t})$.

<!--en:b64a6cf9-->
- **Orden causal de izquierda a derecha:** Factorizar en orden cronológico respeta la causalidad física y permite el muestreo ancestral paso a paso.

<!--en:a3ae875f-->
::: {.slide title="La condición de Markov: horizontes de memoria acotados"}

<!--en:1964c03e-->
[Supuestos estadísticos]{.kicker}

<!--en:e4ff6f51-->
- **Condición de Markov de orden $m^\textrm{th}$:** El valor futuro $x_t$ es condicionalmente independiente del pasado lejano $x_{\le t-m-1}$ dadas las $m$ observaciones más recientes.

<!--en:9d2ab183-->
- **Caso de primer orden ($m = 1$):** Cada elemento depende solo del que lo precede inmediatamente. Así se obtiene $P(x_{1:T}) = P(x_1)\prod_{t=2}^T P(x_t \mid x_{t-1})$.

<!--en:feea4588-->
- **Aproximación y viabilidad del cálculo:** El lenguaje natural nunca cumple exactamente la condición de Markov, pero las ventanas acotadas permiten trabajar con tablas de recuentos y modelos de contexto finito.

<!--en:ab249fe0-->
::: {.slide title="Estacionariedad: dinámica de transición homogénea en el tiempo"}

<!--en:1964c03e-2-->
[Supuestos estadísticos]{.kicker}

<!--en:051b6129-->
- **Ley condicional invariante en el tiempo:** Ajustar un *único* predictor $f$ para todos los pasos $t \in \{m+1, \ldots, T\}$ supone que la distribución de transición $P(x_t \mid x_{t-m:t-1})$ no cambia con $t$.

<!--en:66ff44fe-->
- **Dinámica estacionaria y valores cambiantes:** Una regla de transición fija *no* obliga a que la distribución marginal $P(x_t)$ permanezca constante. El último párrafo de una novela difiere de la primera línea porque la misma regla se aplica en un contexto distinto.

<!--en:9b988ba7-->
- **Agrupación de ventanas deslizantes:** La estacionariedad justifica extraer $T - m$ pares de entrenamiento de una sola trayectoria de longitud $T$.

<!--en:f6b56d59-->
::: {.slide title="Benchmark sintético: una onda sinusoidal con ruido"}

<!--en:49abe507-->
[Experimento controlado con una señal conocida]{.kicker}

<!--en:fea9fcac-->
Para probar la autorregresión con ventana fija en un caso cuya dinámica real se conoce de forma analítica, se generan $T = 1000$ pasos de una onda sinusoidal con ruido y con un período de $2\pi / 0.01 \approx 628$ pasos:

<!--en:4a2054ca-->
- **Proceso generador de datos:**
  $$x_t = \sin(0.01\,t) + \epsilon_t, \qquad \epsilon_t \stackrel{\textrm{i.i.d.}}{\sim} \mathcal{N}(0, 0.2^2)$$

<!--en:a840cb28-->
- **Escalas de la señal y del ruido:** La onda sin ruido cambia como máximo $0.01$ por paso ($|\cos(0.01t)| \cdot 0.01 \le 0.01$). El ruido blanco aditivo tiene una desviación estándar de $\sigma = 0.2$ ($20\times$ el cambio máximo de la señal en un paso) y una varianza irreducible de $\sigma^2 = 0.04$.

<!--en:7594587e-->
- **Partición de entrenamiento y validación:** Las primeras `num_train = 600` ventanas (aprox. 1 período completo) forman el conjunto de entrenamiento. Las restantes forman el conjunto de validación y sirven para evaluar la predicción fuera de la muestra.

<!--en:052fda9f-->
::: {.slide title="De una serie temporal a ventanas deslizantes de valores retardados"}

<!--en:f04c6d25-->
[Construcción de características para el aprendizaje supervisado]{.kicker}

<!--en:da2c398e-->
- **Apilado vectorizado de valores retardados:** Se extraen cuatro vistas desplazadas de `self.x` y se apilan como columnas para formar la matriz de características de $(T - m) \times m = 996 \times 4$. A cada fila le corresponde un elemento de la columna de valores objetivo $\mathbf{y} \in \mathbb{R}^{996 \times 1}$.

<!--en:3aad966d-->
- **Partición cronológica:** Las filas $1\text{--}600$ ($t = 5\text{--}604$) se usan para entrenar el modelo y las filas $601\text{--}996$ ($t = 605\text{--}1000$) para evaluar la predicción fuera de la muestra.

<!--en:b9f0c7f3-->
::: {.slide title="Entrenamiento de un modelo autorregresivo lineal con cuatro valores retardados"}

<!--en:2a3892d1-->
[Modelo y procedimiento de evaluación a un paso]{.kicker}

<!--en:523c29c2-->
Para ajustar el modelo de regresión lineal ordinaria $\hat{x}_t = w_1 x_{t-4} + w_2 x_{t-3} + w_3 x_{t-2} + w_4 x_{t-1} + b$, se minimiza el error cuadrático medio a 1 paso durante 5 épocas de SGD con minilotes ($\eta = 0.01$, tamaño del lote de $16$):

<!--en:3a05e635-->
**Protocolo de evaluación a un paso:** En `onestep_preds = model(features)`, cada predicción $\hat{x}_t$ se calcula, incluso en el tramo de validación $t > 604$, a partir de los cuatro valores **observados** $(x_{t-4}, x_{t-3}, x_{t-2}, x_{t-1})$ del conjunto de datos.

<!--en:91b01761-->
::: {.slide title="Las predicciones a un paso siguen la onda real"}

<!--en:2677fb3c-->
[Resultados a un paso]{.kicker}

<!--en:39032e4e-->
Cuando en cada paso se usan los cuatro valores observados anteriores, el modelo lineal sigue de cerca la onda sinusoidal subyacente tanto en la partición de entrenamiento como en la de validación:

<!--en:a8a43f4c-->
- **Eliminación de ruido casi óptima a 1 paso:** En toda la trayectoria $t \in [5, 1000]$, las predicciones a 1 paso (curva magenta de trazos) atenúan las fluctuaciones gaussianas de desviación estándar $\sigma = 0.2$ y siguen la fase de la onda real.

<!--en:f92da609-->
- **Generalización más allá de $t = 604$:** Como la dinámica de transición de la onda sinusoidal es estacionaria, la regla lineal ajustada con los primeros 600 ejemplos funciona igual de bien en los pasos $605\text{--}1000$ siempre que las ventanas contengan los valores retardados observados.

<!--en:77ea5e75-->
::: {.slide title="Predicción iterada a varios pasos con las propias predicciones como entrada"}

<!--en:07de0500-->
[Mecánica de la predicción iterada autorregresiva]{.kicker}

<!--en:220bbe27-->
Cuando las observaciones terminan en $t = 604$, para predecir $\hat{x}_{605}, \ldots, \hat{x}_{1000}$ se aplica una **predicción iterada** autorregresiva. Cada valor predicho $\hat{x}_{t+k}$ ocupa el lugar de la observación correspondiente en las ventanas de entrada que incluyen esa posición:

<!--en:af5894b8-->
- **Horizonte en que la entrada solo contiene predicciones:** En el paso $t + m + 1$ ($k = 5$ para $m = 4$), ya no queda ninguna observación en la ventana. El modelo usa exclusivamente sus propias salidas.

<!--en:2bcd2a8d-->
::: {.slide title="Fracaso total de la predicción iterada más allá del paso 604"}

<!--en:075d484e-->
[Resultados de la predicción iterada a varios pasos]{.kicker}

<!--en:9fbe045a-->
Pese a su bajo error de validación a 1 paso, el mismo modelo lineal es incapaz de reproducir la onda sinusoidal cuando encadena sus predicciones a partir de $t = 604$ sin nuevas observaciones:

<!--en:0651c91c-->
- **Ausencia de oscilación:** La curva de la predicción iterada (en magenta) parte del nivel de la última ventana observada $(x_{601}, x_{602}, x_{603}, x_{604})$ y deja de seguir las subidas y bajadas de la onda.

<!--en:cef9d610-->
- **Decaimiento exponencial lento hacia un punto fijo:** En vez de oscilar con un período de $628$ pasos, la trayectoria se aplana de inmediato y se aproxima de forma monótona a una asíntota horizontal mientras la serie real completa otro medio ciclo.

<!--en:c02ec21d-->
::: {.slide title="Por qué el error cuadrático medio (MSE) a un paso favorece una media móvil"}

<!--en:af04a726-->
[Diagnóstico estadístico del fallo]{.kicker}

<!--en:dccbba4f-->
- **El MSE a 1 paso favorece el promedio de observaciones ruidosas:** Con pesos $w_i \approx 0.25$, la varianza del ruido blanco se reduce a la cuarta parte ($\sigma^2/4 = 0.01$) y el sesgo por desfase a 1 paso es despreciable ($\sim 10^{-4}$).

<!--en:4781faeb-->
- **Penalización de la recurrencia exacta en el MSE a 1 paso:** La recurrencia exacta en ausencia de ruido, $x_t = 2\cos(0.01)x_{t-1} - x_{t-2}$, multiplica la varianza del ruido por un factor de $5\times$ ($5\sigma^2 = 0.20$).

<!--en:552b06d7-->
- **Convergencia de la predicción iterada a un punto fijo:** Al recibir sus propias salidas como entradas, la media móvil no puede sostener la oscilación y converge a $x^* = b / (1 - \sum w_i)$.

<!--en:193ff8de-->
::: {.slide title="Predicción iterada vectorizada a k pasos desde todas las posiciones iniciales"}

<!--en:2e30c887-->
[Medición del deterioro de la predicción al aumentar el horizonte]{.kicker}

<!--en:b7c339bf-->
Para medir la calidad de la predicción en función del horizonte $k \in \{1, 4, 16, 64\}$, `k_step_pred` itera el modelo $k$ pasos simultáneamente desde todos los índices iniciales válidos de la serie:

<!--en:618dd095-->
- **Retraso de fase y atenuación de la amplitud:** Para $k = 1$ y $k = 4$, las predicciones siguen la onda de cerca. Para $k = 16$ y $k = 64$, reproducen la serie con una amplitud visiblemente menor y un retraso de $\approx k$ pasos temporales.

<!--en:5197faa4-->
::: {.slide title="Crecimiento del error por retraso de fase al aumentar el horizonte k"}

<!--en:a6dd649e-->
[Análisis cuantitativo del efecto del horizonte]{.kicker}

<!--en:735308f8-->
La media móvil de 4 valores retardados predice aproximadamente el nivel que tenía la serie $k$ pasos antes ($\hat{x}_{t+k} \approx \sin(0.01\,t)$). Por eso, su MSE a $k$ pasos se aproxima a la suma del error de referencia a 1 paso debido al ruido ($0.05$) y la distancia cuadrática media entre los valores de la onda sinusoidal separados por $k$ pasos:

<!--en:9f022884-->
**Dos formas en que puede fallar la predicción iterada:**

<!--en:039a7e74-->
1. **Desajuste entre la función objetivo a un paso y el horizonte de predicción (caso observado aquí):** El modelo de media móvil *amortigua* las perturbaciones ($\sum w_i < 1$), por lo que los errores no crecen sin control. Aprender la curvatura necesaria para predecir a $k = 64$ apenas mejoraba la función objetivo a 1 paso.

<!--en:8d6e4f7c-->
2. **Deriva acumulativa de la predicción iterada (sesgo de exposición):** En los modelos que *amplifican* las perturbaciones, como los generadores autorregresivos de texto o los simuladores físicos, el error de predicción de cada paso desplaza la distribución de las entradas en el paso $t+1$. Así, los errores se acumulan rápidamente en predicciones iteradas largas.

<!--en:823b1d97-->
::: {.slide title="Repaso de conceptos: autorregresión y dinámica de la predicción iterada"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:e2b5af37-->
Resolver estos tres problemas para comprobar lo aprendido sobre la factorización autorregresiva y la predicción iterada:

<!--en:e3b85cfc-->
1. **Regla de la cadena frente a factorización de Markov:** Escribir la factorización exacta en 4 factores de $P(x_1, x_2, x_3, x_4)$ según (a) la regla general de la cadena de la probabilidad y (b) un modelo de Markov de orden $2^\textrm{nd}$ ($m = 2$). ¿Qué factor cambia?

<!--en:5d5545be-->
2. **Límite exacto de la predicción iterada con una media móvil:** En un modelo lineal con 4 retardos, los pesos son exactamente $w_1 = w_2 = w_3 = w_4 = 1/4$ y el sesgo es $b = 0$. Los últimos 4 valores observados son $(0.2, 0.4, 0.6, 0.8)$. ¿Cuál es la predicción a 1 paso $\hat{x}_{t+1}$? ¿A qué constante exacta converge la predicción si se itera indefinidamente?

<!--en:b0efc6ac-->
3. **Compromiso entre la reducción del ruido y el aprendizaje de la curvatura:** Si se reduce la desviación estándar del ruido de $\sigma = 0.2$ a $\sigma = 0$ y se ajusta una regresión lineal con $m = 2$ retardos, ¿qué pesos $(w_1, w_2)$ aprenderá para $(x_{t-2}, x_{t-1})$? ¿Cómo se comportará la predicción iterada durante 400 pasos?

<!--en:557b98b6-->
**Respuestas:**

<!--en:fbcd49f1-->
1. **(a)** $P(x_1)\,P(x_2 \mid x_1)\,P(x_3 \mid x_1, x_2)\,P(x_4 \mid x_1, x_2, x_3)$. **(b)** Solo cambia el cuarto factor. Al omitir $x_1$, queda $P(x_4 \mid x_2, x_3)$.

<!--en:4a1b7476-->
2. **$\hat{x}_{t+1} = 0.5$** (la tendencia ascendente se invierte de inmediato). Como la cantidad $x_{t-3} + 2x_{t-2} + 3x_{t-1} + 4\hat{x}_t$ se conserva al aplicar la recurrencia $\hat{x}_t = \frac{1}{4}\sum_{i=1}^4 x_{t-i}$, la predicción iterada converge a $(1(0.2) + 2(0.4) + 3(0.6) + 4(0.8)) / 10 = 6.0 / 10 = 0.60$.

<!--en:2c0b1dc6-->
3. **Pesos exactos del oscilador:** Con $\sigma = 0$, los pesos son $w_1 = -1$ (para $x_{t-2}$) y $w_2 = 2\cos(0.01) \approx 1.9999$ (para $x_{t-1}$). El error a 1 paso es cero y la predicción iterada reproduce exactamente la oscilación de forma indefinida.

<!--en:292a1eaf-->
::: {.slide title="Resumen: conceptos clave del modelado de secuencias"}

<!--en:408fcbdb-->
[Puntos clave de la sección]{.kicker}

<!--en:aab36ff3-->
| Concepto | Forma matemática | Propiedad clave o complejidad | Dificultad práctica |

<!--en:42240681-->
| **Factorización mediante la regla de la cadena** | $P(x_{1:T}) = \prod_{t=1}^T P(x_t \mid x_{<t})$ | Exacta para cualquier distribución conjunta. La puntuación se calcula con $\sum_t \log P(x_t \mid x_{<t})$ | El producto directo $\prod_t P(x_t \mid x_{<t})$ puede causar subdesbordamiento en `float32` en secuencias largas |

<!--en:6d50482b-->
| **Autorregresión de Markov con ventana fija** | $P(x_t \mid x_{<t}) = P(x_t \mid x_{t-m:t-1})$ | Entrada de dimensión fija $m$. Las $T - m$ ventanas se pueden procesar en paralelo | El modelo solo capta dependencias de hasta $m$ pasos |

<!--en:7d934a30-->
| **Estado autorregresivo latente** | $\mathbf{h}_t = g(\mathbf{h}_{t-1}, x_t)$, $\hat{x}_{t+1} = f(\mathbf{h}_t)$ | Con espacio $O(1)$, el estado de dimensión $h$ resume un prefijo $x_{\le t}$ de longitud arbitraria | En cada paso $t$, la actualización depende de la anterior. El estado es un cuello de botella en el que se pierde información |

<!--en:de4e056b-->
| **Estacionariedad (homogeneidad en el tiempo)** | $P(x_t \mid x_{t-m:t-1})$ independiente de $t$ | Justifica agrupar las ventanas deslizantes de todos los pasos $t$ en un solo conjunto de datos | El supuesto deja de cumplirse si la dinámica de transición cambia con el tiempo al pasar de un régimen a otro |

<!--en:db60c7d2-->
| **Predicción a 1 paso frente a predicción iterada a $k$ pasos** | $\hat{x}_{t+k} = f(\hat{x}_{t+k-m}, \ldots, \hat{x}_{t+k-1})$ | Para $k > m$, el predictor solo usa sus propias predicciones como entradas | Minimizar la pérdida a 1 paso favorece el suavizado local del ruido más que el aprendizaje de la dinámica a largo plazo |
