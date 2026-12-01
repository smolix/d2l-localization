<!--en:b311d0df-->
# Redes Q profundas

<!--en:128e2fcd-->
En la :numref:`sec_qlearning`, un agente aprendió una tabla de valores de acción una transición a la vez, a partir de transiciones que podría haber producido cualquier comportamiento. En la :numref:`sec_deeprl` sustituimos una tabla para la política por una red y la entrenamos en CartPole. Aplicar la misma idea a Q-learning parece un cambio de una sola línea: hacer que una red produzca los dos valores de acción y mantener la actualización. En el caso del gradiente de política, el cambio no tuvo ningún costo, porque nada en su deducción dependía de la tabla. En Q-learning, en cambio, la tabla forma parte del valor objetivo, $r + \gamma \max_{a'} Q(s', a')$. Una vez que la tabla pasa a ser una red, cada actualización desplaza el valor objetivo junto con la predicción, una sola actualización modifica los valores de estados nunca visitados y el argumento de contracción que aseguraba la convergencia del método tabular deja de aplicarse. ¿Puede una red conservar la libertad de la tabla para aprender a partir de cualquier transición?

<!--en:c4c3377b-->
En 2013, un grupo de DeepMind logró que el cambio funcionara: una red aprendió a jugar a siete juegos de Atari a partir de los píxeles de la pantalla, entrenada con un almacén de transiciones pasadas :cite:`mnih2013playing`. La llamaron red Q profunda (en inglés, deep Q-network, DQN). Para 2015, la misma red y los mismos hiperparámetros, ahora con una copia congelada de la red para calcular los valores objetivo, jugaban a 49 juegos, más de la mitad casi tan bien como un evaluador humano :cite:`mnih2015human`. Los dos mecanismos que la mantuvieron estable —el almacén de transiciones y la copia congelada— han formado parte de casi todos los métodos profundos off-policy desde entonces. Además, proporcionan al agente algo que las secciones anteriores no podían ofrecerle: actor-crítico utilizaba cada lote una sola vez y PPO durante unas pocas épocas, mientras que DQN entrena muchas veces con cada transición almacenada.

<!--en:d6dac93a-->
Primero mostramos por qué la sustitución directa puede fallar mediante un ejemplo de siete estados cuyos pesos crecen sin cota aunque no haya ruido de muestreo. Después construimos DQN en CartPole, retiramos la copia congelada para ver qué evita y terminamos con el sesgo que introduce el máximo en el valor objetivo y un pequeño cambio que lo reduce. En la :numref:`sec_regularized` sustituimos ese máximo por uno suave; aquí se mantiene el máximo duro.

<!--en:d4e4bda9-->
Volvemos a usar CartPole con un factor de descuento de $0.99$, pero especificamos el presupuesto de entrenamiento en $50{,}000$ pasos de interacción con el entorno porque la longitud de los episodios cambia a medida que mejora la política. El agente da un paso de gradiente cada dos pasos de interacción con el entorno, sobre un minilote de 128 transiciones almacenadas. Su red Q transforma un estado, a través de dos capas ocultas de 128 unidades, en un valor por acción, y la acción voraz es el argmax. La exploración es $\epsilon$-voraz, en la que $\epsilon$ desciende linealmente de 1 a 0.05 durante los primeros 10 000 pasos, mediante la función `linear_schedule` de la :numref:`sec_qlearning`. `make_env` construye el entorno, cuyo argumento opcional `copies` ofrece cada acción varias veces (sirve para el último experimento de la sección y vale 1 hasta entonces).

<!--en:951d39c8-->
A continuación, `make_qnet(seed, copies=1)` construye un MLP de dos capas ocultas con semilla que transforma el estado de dimensión 4 de CartPole en $2 \times \text{copies}$ valores de acción:

<!--en:fda610a6-->
Las capas de la red Q son `d2l.Linear`, cuya inicialización uniforme se describe en la :numref:`sec_deeprl`. Con la inicialización predeterminada de Flax, esta DQN resolvió CartPole en menos semillas en nuestras ejecuciones.

<!--en:61874785-->
## Fuentes de inestabilidad

<!--en:1c0358b2-->
### La actualización de semigradiente

<!--en:aebed964-->
Si sustituimos la tabla de la :numref:`sec_qlearning` por una red $Q_w$ con parámetros $w$, la actualización sigue siendo la misma: un paso de semigradiente hacia el valor objetivo con bootstrapping. Muestreamos una transición $(s, a, r, s')$, formamos el valor objetivo

<!--en:a77af6e1-->
mantenemos fijo $y$ y damos un paso del optimizador que acerca $Q_w(s, a)$ a $y$. La función indicadora elimina el bootstrap cuando el episodio termina en $s'$. Cada paso es un paso de regresión ordinaria hacia un número fijo. Sin embargo, la secuencia de pasos no constituye un descenso sobre ninguna función objetivo fija, porque ese número se desplaza con $w$, como observamos en la :numref:`sec_deeprl` para todo valor objetivo con bootstrapping. Por tanto, una pérdida decreciente muestra que la red se ajusta a sus valores objetivo actuales, no que estos sean correctos.

<!--en:c48b5ef8-->
En el caso de una tabla, la actualización esperada es un paso amortiguado de iteración de valores, y la actualización de Bellman es una contracción (:numref:`sec_valueiter`): reduce el mayor error sobre todos los estados en un factor $\gamma$. Una red no puede representar todas las funciones resultantes de esa actualización, por lo que cada regresión devuelve la función de su clase más próxima a los valores objetivo. «Más próxima» se mide por mínimos cuadrados sobre los datos de entrenamiento, donde el error en cada estado pesa en proporción a la frecuencia con que los datos lo visitan; con características lineales, este ajuste es una proyección. La actualización de Bellman reduce el error máximo, mientras que el ajuste reduce un error promedio ponderado por las visitas. Ambas medidas discrepan, y un ajuste que reduce el error ponderado puede agrandar el error en un estado poco visitado, que la siguiente actualización de Bellman traslada a los valores objetivo de los estados que conducen a él. Cuando los datos proceden de la política evaluada, ambas medidas concuerdan lo suficiente como para que las características lineales converjan :cite:`Tsitsiklis.VanRoy.1997`. Con datos de otra política, incluso las características lineales pueden divergir.

<!--en:1f9d0f60-->
### Datos correlacionados y valores objetivo móviles

<!--en:069d56a1-->
Dos acoplamientos hacen que el caso con redes sea más difícil en la práctica que el caso tabular. El primero está en los datos. Las transiciones consecutivas de un mismo episodio son casi idénticas, ya que el carro y el péndulo apenas se mueven de un paso al siguiente, de modo que entrenar sobre el flujo de datos a medida que llega actualiza muchas veces seguidas una región estrecha del espacio de estados. Una tabla solo modifica el elemento visitado, por lo que la correlación únicamente la ralentiza. Una red, en cambio, altera sus predicciones en muchos estados con cada paso (:numref:`fig_rl_table_vs_network`), así que una racha de actualizaciones similares puede sobrescribir lo aprendido en otras regiones.

<!--en:e39f7031-->
El segundo acoplamiento está en los valores objetivo. El valor objetivo $y$ contiene $Q_w$, de modo que cada paso del optimizador cambia tanto la predicción como el número hacia el que se ajusta la regresión. El crítico de la :numref:`sec_actorcritic` presentaba el mismo acoplamiento, pero se reajustaba con transiciones nuevas de la política actual tras cada actualización, por lo que cualquier error en los estados que visita la política quedaba pronto al descubierto y se corregía.

<!--en:8462ae85-->
### La tríada mortal y el contraejemplo de Baird

<!--en:b7a799b3-->
En la versión con redes de Q-learning coinciden tres ingredientes: *aproximación de funciones*, *bootstrapping* y *datos off-policy*, es decir, datos recopilados por una política distinta de aquella cuyos valores se aprenden. La :numref:`fig_rl_deadly_triad` sitúa los algoritmos de este capítulo y del anterior según los ingredientes que utilizan. Cada región con dos ingredientes contiene un método que converge bajo sus propias condiciones. El Q-learning tabular aplica bootstrapping con datos off-policy y converge bajo las condiciones sobre el tamaño de paso de la :numref:`sec_qlearning`. El aprendizaje lineal por diferencias temporales, que es el crítico de actor-crítico en su forma más sencilla, combina bootstrapping con aproximación de funciones y converge para características lineales cuando los datos proceden de la política evaluada. La clonación de comportamiento ajusta una red a datos off-policy sin bootstrapping, lo que equivale a una regresión supervisada hacia etiquetas fijas. Estas son condiciones suficientes, no un teorema sobre pares: el aprendizaje no lineal por diferencias temporales puede divergir incluso en el régimen on-policy :cite:`Tsitsiklis.VanRoy.1997`. El nombre *tríada mortal* (en inglés, deadly triad) designa la presencia simultánea de los tres ingredientes :cite:`Sutton.Barto.2018,vanHasselt.Doron.Strub.ea.2018`.

<!--en:cf009db2-->
El contraejemplo de Baird aísla la tríada en un problema lineal de siete estados :cite:`Baird.1995`. Todas las recompensas son cero, por lo que la verdadera función de valor es cero y se representa de forma exacta con $w = 0$. El cálculo utiliza actualizaciones esperadas por diferencias temporales, de modo que no hay ruido de muestreo. Pondera los siete estados de manera uniforme —una distribución off-policy— mientras evalúa una política que siempre pasa al estado 7:

<!--en:9265af0e-->
Tras una fase transitoria, los pesos crecen en cada barrido por un factor que se estabiliza en una constante: al cabo de mil barridos, su norma del supremo ha pasado de $10$ a $335$, y el valor que los pesos asignan al estado 7 es $677$, aunque su valor verdadero es cero. No interviene ningún error de muestreo, y un tamaño de paso menor frena la divergencia pero no la elimina. Como la verdadera función de valor es representable, la causa tampoco es un error de aproximación. Bajo la ponderación off-policy, la actualización esperada tiene una dirección a lo largo de la cual los pesos crecen :cite:`Sutton.Barto.2018`. En cambio, ponderar los estados según las visitas de la propia política evaluada detiene la divergencia, aunque los valores alcanzados resultan erróneos en los estados que esa ponderación nunca visita (ejercicio :exref:`ex_dqn-baird-on-policy`).

<!--en:7be64a52-->
La repetición de experiencias (en inglés, experience replay) y las redes objetivo (en inglés, target networks) no eliminan ningún ingrediente de la tríada. Reducen la correlación temporal y frenan los cambios de los valores objetivo, lo que vuelve mucho más estable el entrenamiento en la práctica, pero no restablece una garantía general de convergencia.

<!--en:23dec802-->
![La tríada mortal. Cada círculo representa un ingrediente, y cada región está ocupada por un algoritmo estudiado en estos dos capítulos; en el centro, donde coinciden los tres ingredientes a la vez, se sitúan DQN y el Q-learning sin interacción con el entorno, y allí el contraejemplo de Baird muestra que la divergencia es posible. Si se suprime cualquiera de los tres ingredientes, se dispone de un argumento de convergencia, cada uno bajo sus propias condiciones de tamaño de paso, cobertura y representación: la tríada es una señal de advertencia, no un teorema de si y solo si.](../img/mdl-rl-deadly-triad.svg)

<!--en:d64bdad9-->
## Repetición de experiencias y redes objetivo

<!--en:5f272508-->
DQN resuelve los dos acoplamientos mediante dos mecanismos, uno para cada uno. La :numref:`fig_rl_dqn_dataflow` muestra cómo encajan entre sí.

<!--en:2bfefa15-->
![Q-learning profundo como flujo de datos. La política de comportamiento actúa con la red en línea; las transiciones entran en el búfer de repetición y los minilotes muestreados uniformemente mezclan el orden temporal, lo que hace que los datos sean casi independientes y reutilizables. El valor objetivo de regresión se calcula mediante una copia congelada de la red, actualizada cada $C$ pasos, de modo que los valores objetivo permanecen fijos entre sincronizaciones. El gradiente fluye por un único camino, hacia la red en línea; la arista marcada que parte de la copia congelada no transporta gradiente. Cada transición almacenada lleva el indicador $\mathrm{term}$, y la máscara $1 - \mathrm{term}$ en el valor objetivo detiene el bootstrap solo ante una terminación real. El búfer representado está lleno y desaloja sus elementos más antiguos, el régimen estacionario de una ejecución larga; en las ejecuciones de esta sección, el presupuesto de 50 000 pasos nunca llena el anillo de 200 000 posiciones, por lo que no se desaloja ningún elemento.](../img/mdl-rl-dqn-dataflow.svg)

<!--en:55e44b01-->
### Repetición de experiencias

<!--en:2f2b808e-->
El remedio para los datos correlacionados es un *búfer de repetición de experiencias* (en inglés, experience replay buffer) :cite:`Lin.1992`. Cada transición se almacena en un gran array y cada minilote de entrenamiento se extrae uniformemente de ese array. Así, un minilote combina transiciones recogidas en momentos distintos, y cada transición se utiliza en muchas actualizaciones. Q-learning lo permite porque el valor objetivo de $(s, a, r, s')$ no depende de la política que eligió $a$. La repetición de experiencias tiene un inconveniente: la mayoría de las transiciones almacenadas fueron recogidas por políticas anteriores, de modo que un error en los valores objetivo puede persistir durante muchas actualizaciones hasta que el comportamiento actual vuelva a visitar los estados donde se produce.

<!--en:ff315f26-->
`ReplayBuffer` guarda los cinco campos de una transición en arrays preasignados: el estado, la acción, la recompensa, el estado siguiente y el indicador `term` que registra la terminación. `add` escribe una transición en la siguiente posición libre y sobrescribe la más antigua una vez que el array está lleno; `sample` extrae `batch_size` posiciones de manera uniforme y las devuelve como el objeto `Batch` de la :numref:`sec_policygradient`:

<!--en:1f440462-->
La capacidad en esta sección es de $200{,}000$ transiciones, mayor que el presupuesto de $50{,}000$ pasos, por lo que no se desaloja ninguna transición; el ejercicio :exref:`ex_dqn-shrink-buffer` analiza un búfer más pequeño. `sample` declara cada transición como un fragmento de episodio de longitud uno, porque un muestreo uniforme carece de orden episódico. En un lote así, `reward_to_go` es la propia recompensa, y la función `truncation_bootstrap` de la :numref:`sec_deeprl` suma $\gamma (1 - \mathrm{term})\, \hat{V}(s')$ para una estimación de valor dada $\hat V$, de modo que su suma coincide con el objetivo de un paso que calcula `td_target` en la :numref:`sec_actorcritic`. La repetición de experiencias solo deja disponible el objetivo de un paso, razón por la cual se combina con el bootstrapping de un paso. Un objetivo de $n$ pasos requiere transiciones consecutivas, por lo que el búfer tendría que conservar su orden (ejercicio :exref:`ex_dqn-nstep-replay`).

<!--en:c26cac42-->
### La red objetivo

<!--en:4e0657d7-->
El remedio para los valores objetivo móviles es la *red objetivo* :cite:`mnih2015human`. Una copia congelada $Q_{w^-}$ de la red en línea calcula cada término de bootstrap,

<!--en:d6901edc-->
y la copia se sincroniza con los pesos en línea, $w^- \leftarrow w$, cada $C$ pasos de interacción con el entorno (aquí, 250). Entre sincronizaciones, los valores objetivo permanecen fijos y la red en línea resuelve un problema de regresión ordinario. Las predicciones se retroalimentan en los valores objetivo una vez por sincronización en lugar de una vez por paso de gradiente. El crítico de la :numref:`sec_actorcritic` hacía bootstrapping con sus pesos más recientes porque cada lote era nuevo; la repetición de experiencias elimina esa frescura y DQN acepta valores objetivo con unos cientos de pasos de antigüedad a cambio de un problema de regresión que cambia despacio.

<!--en:2aad4569-->
Dos controles adicionales acotan el tamaño de cada paso. La pérdida de Huber es cuadrática para residuos menores que 1 y lineal por encima, por lo que su derivada respecto a la predicción nunca supera 1. El gradiente completo también contiene $\nabla_w Q_w(s, a)$, que la pérdida de Huber no acota, de modo que la actualización recorta la norma del gradiente de los parámetros a 10, el valor predeterminado de Stable-Baselines3 y no el del artículo original :cite:`Raffin.Hill.Gleave.ea.2021`. En el código, `q_values` ejecuta la red sobre un estado de NumPy sin registrar gradientes, `fit_q` da un paso de regresión con pérdida de Huber recortada de $Q_w(s, a)$ hacia los valores objetivo fijos $y$, y `q_step` implementa la actualización de DQN: los valores objetivo provienen de `batch.td_target` con el bootstrap $\max_{a'} Q_{w^-}(s', a')$ de la copia congelada.

<!--en:bee12a54-->
`q_values` es `d2l.forward_np`, que compila una pasada hacia adelante por estructura de red (:numref:`sec_utils`). El recorte de norma forma parte de la cadena del optimizador, y `q_step` se compila con el cálculo de `td_target` en su interior. Una función compilada recibe arrays, no un `d2l.Batch`, por lo que `q_step` toma las columnas del lote y reconstruye un `Batch` dentro solo para llamar a `td_target`.

<!--en:b53114de-->
### El bucle de entrenamiento

<!--en:02d20d5a-->
Las partes del algoritmo de aprendizaje que difieren entre frameworks provienen de `make_learner`: la copia congelada, el optimizador, `update` (que da un paso de la regla de actualización `step` sobre un lote muestreado) y `sync` (que copia los pesos en línea en la copia congelada).

<!--en:dec6d9e3-->
`nnx.cached_partial` vincula una sola vez la red, su copia y el optimizador al paso compilado, para que el bucle no recorra los módulos en cada llamada.

<!--en:d48e636d-->
El bucle actúa de forma $\epsilon$-voraz con la función `epsilon_greedy` de la :numref:`sec_qlearning`, que elige una acción aleatoria con probabilidad $\epsilon$ y el argmax en caso contrario, almacena cada transición y, tras el calentamiento de 1000 pasos, llama a `update` sobre un minilote muestreado cada dos pasos. Un único parámetro configura el experimento de esta sección. Con `use_target=True`, la copia se actualiza cada `sync_every` pasos. Con `use_target=False`, se actualiza tras cada paso, de modo que el valor objetivo lo calcula la propia red en línea, la variante directa sin red objetivo. El argumento `step` selecciona la regla de actualización y `copies`, el número de copias de cada acción. Al final de cada episodio, el generador devuelve el recuento de pasos, el retorno del episodio y la estimación de la red $\max_a Q_w(s_0, a)$ en el estado inicial centrado $s_0 = \mathbf{0}$.

<!--en:5fed1bb3-->
El búfer almacena `terminated`, nunca `truncated`. Un episodio de CartPole interrumpido a los 500 pasos termina en un estado que tiene continuación, y en la :numref:`sec_qlearning` vimos que enmascarar el bootstrap en ese punto enseña a la red que sobrevivir no vale nada; el ejercicio :exref:`ex_dqn-terminated-not-done` analiza qué saldría mal.

<!--en:ecb04604-->
### Ablación de la red objetivo

<!--en:3bbdd245-->
¿Es necesaria la copia congelada? Entrenamos tres semillas de cada variante, idénticas salvo por ese interruptor. Las afirmaciones siguientes sobre la frecuencia con que ocurre cada comportamiento entre semillas se comprobaron sobre veinte semillas por variante. Las redes se construyen fuera del bucle de entrenamiento para que celdas posteriores puedan evaluar a los agentes entrenados. `train_checked` envuelve a `train_dqn`: recopila los registros por episodio y, al finalizar el primer episodio posterior a cada múltiplo de 5000 pasos de interacción con el entorno, ejecuta la *política voraz* (en inglés, greedy policy), que siempre elige $\mathrm{argmax}_a Q_w(s, a)$, durante diez episodios en una copia independiente del entorno, y una vez más al agotar el presupuesto. `d2l.evaluate` es la evaluación de Monte Carlo de la :numref:`sec_valueiter`, que promedia los retornos de una política a lo largo de varios episodios, y `greedy` convierte una red Q en una política de este tipo. Estas comprobaciones no alteran el entrenamiento; las analizaremos una vez comprendidas las estimaciones de valor.

<!--en:c5068294-->
Con `train_checked`, entrenamos ahora tres semillas para cada variante de `arms = ('DQN', 'no target network')` y guardamos los registros de entrenamiento por episodio en `runs` y las puntuaciones de evaluación voraz periódica en `checks`:

<!--en:107c7b9d-->
Las semillas completan distintos números de episodios, por lo que representamos los resultados en función de los pasos de interacción con el entorno, la unidad en que se expresa el presupuesto. `d2l.on_grid` remuestrea los registros por episodio de cada ejecución sobre una cuadrícula común de pasos de interacción con el entorno, y `d2l.plot_curves` traza la mediana entre semillas junto con una banda que va de la semilla más baja a la más alta:

<!--en:6a4f41ed-->
Con una red objetivo, cada semilla mejora desde el retorno de la política aleatoria (unos 20) hasta retornos de varios cientos, aunque las curvas siguen siendo irregulares. El retorno de la política de comportamiento infravalora la política aprendida, porque la tasa de exploración final $\epsilon = 0.05$ sigue forzando una acción aleatoria en uno de cada veinte pasos. Sin red objetivo, el retorno nunca supera al de la política aleatoria y pronto cae a unos 9, la duración de un episodio en el que el carro recibe siempre el empuje en la misma dirección.

<!--en:e5baa4b5-->
Las estimaciones de valor muestran qué salió mal. El bucle de entrenamiento registra $\max_a Q_w(s_0, a)$ en el estado inicial centrado, y podemos anticipar dónde debería situarse al final. El búfer enmascara el bootstrap solo en `terminated`, por lo que la actualización sigue aplicando bootstrapping al superar el límite de 500 pasos, y el estado no contiene ningún reloj. Por tanto, la red aprende el valor de una tarea continua, en la que el límite de tiempo detiene la recogida de datos pero no el proceso. Una política que mantenga el péndulo en equilibrio indefinidamente obtiene $\sum_t \gamma^t = 1/(1-\gamma) = 100$ desde el inicio, y ninguna política obtiene más, porque cada paso otorga una recompensa de 1. La línea discontinua marca este techo:

<!--en:774b2742-->
La estimación de DQN asciende hacia el techo, mientras que sin red objetivo supera $10^8$. La divergencia se produce al alza y no en una dirección arbitraria porque CartPole otorga 1 en cada paso. Cada valor objetivo de una transición que no pone fin al episodio es $1 + \gamma \max_{a'} Q_w(s', a')$, una unidad más que una salida descontada de la propia red, y los parámetros compartidos que elevan $Q_w(s, a)$ hacia ese valor objetivo también elevan $Q_w(s', \cdot)$, porque $s'$ está cerca de $s$. El valor objetivo se mantiene por delante de la predicción en cada paso y nada detiene el ascenso. La :numref:`fig_rl_target_feedback` representa este ciclo y la única arista que corta la copia congelada.

<!--en:b745e16a-->
![Q-learning sin red objetivo en CartPole. Un paso de gradiente eleva $Q_w(s, a)$ hacia su valor objetivo $y$; los pesos compartidos elevan también $Q_w(s', \cdot)$; el siguiente valor objetivo se calcula a partir de $Q_w(s', \cdot)$ y sube con él, y el paso siguiente persigue ese valor objetivo más alto. En su lugar, una copia congelada $Q_{w^-}$ calcula el valor objetivo y corta así la arista marcada hasta la siguiente sincronización.](../img/mdl-rl-target-feedback.svg)

<!--en:547603cc-->
Una copia congelada mantiene el valor objetivo fijo durante 125 pasos de gradiente, de modo que los valores solo pueden ascender una sincronización a la vez. Supongamos que todos los valores parten de cero y que la red en línea se ajusta exactamente a sus valores objetivo entre dos sincronizaciones. Entonces, tras $n$ sincronizaciones, ningún valor supera

<!--en:7368074c-->
el retorno descontado de $n$ pasos con recompensa 1. El presupuesto abarca unas 196 sincronizaciones después del primer paso de gradiente, lo que acota el valor del estado inicial en unos 86. La estimación representada sigue de cerca esta cota, unos puntos por encima a partir de los 10 000 pasos, y termina por encima de 86 en todas las semillas porque la red generaliza: un paso que eleva el valor de un estado eleva también el de sus vecinos, de modo que el valor se propaga más rápido que una sola actualización de Bellman por sincronización (ejercicio :exref:`ex_dqn-sync-period`).

<!--en:f4528e64-->
Una red objetivo es una solución para esta retroalimentación, pero no la única. PQN :cite:`Gallici.Fellows.Ellis.ea.2025` prescinde tanto de la copia congelada como del búfer de repetición, normaliza las activaciones de todas las capas ocultas y recoge datos de muchos entornos en paralelo; el ejercicio :exref:`ex_dqn-layernorm` prueba esa normalización en CartPole.

<!--en:f1b8c48d-->
### Evaluación de la política voraz

<!--en:ff7ed917-->
La curva de retorno es un mal resumen de una ejecución: incluye las acciones exploratorias, su valor final depende del momento en que se detiene la ejecución y su mejor valor se elige tras observar toda la curva, lo que favorece artificialmente a cualquier método. Evaluamos, por tanto, la política voraz con presupuestos fijados de antemano. Estas son las comprobaciones que registró `train_checked`: el retorno de la política voraz en diez episodios cada 5000 pasos de interacción con el entorno y una evaluación adicional al final del presupuesto:

<!--en:113dd0c2-->
Evaluada de este modo, la política voraz de DQN se mantiene en su mayor parte en un retorno de unos 50 a 250 durante los primeros 30 000 pasos, con alguna comprobación temprana en 500, y luego alcanza 500 en la mayoría de las semillas entre los 35 000 y los 45 000 pasos. Una buena comprobación no es definitiva: algunas semillas retroceden después cientos de puntos, como ocurre con una semilla del listado impreso y como sucedió en aproximadamente la mitad de las veinte semillas. Sin red objetivo, la política voraz nunca supera unos 10 pasos en ninguna comprobación, por lo que entrenar durante más tiempo no la rescata. Aunque DQN entrena muchas veces con cada transición almacenada, necesita más pasos de interacción con el entorno para mantener el péndulo en equilibrio durante todo el episodio de los que necesitó PPO con cuatro épocas por lote en la :numref:`sec_ppo`.

<!--en:a4a3e02e-->
El retorno de la política voraz indica lo buena que es la política, no si la red sabe lo buena que es. :citet:`Hasselt.Guez.Silver.2016` contrastan una estimación de valor con el retorno descontado que realmente obtiene la política voraz, que es la magnitud que la estimación pretende predecir. `audit` calcula tres números para una red entrenada: el retorno voraz en 100 episodios, el retorno descontado de la política voraz en 20 episodios (`d2l.evaluate` con `gamma`) y la estimación $\max_a Q_w(s_0, a)$. Los episodios comienzan cerca del estado centrado, de modo que el retorno descontado mide el valor de $s_0$. Con el límite de 500 pasos, incluso una política perfecta obtiene solo $(1 - \gamma^{500})/(1 - \gamma) \approx 99.3$, ligeramente por debajo del techo de la tarea continua.

<!--en:1a6f6a89-->
Cuando la política voraz logra equilibrar el péndulo, la estimación se sitúa a unos ocho puntos del retorno descontado que obtiene la política, normalmente por debajo, porque los valores siguen ascendiendo al final del presupuesto: la gráfica anterior del valor del estado inicial aún no se ha estabilizado. Cuando la política voraz falla, lo que ocurrió en unas dos de cada cinco semillas, la estimación supera lo que la política obtiene, en más de 20 puntos en aproximadamente la mitad de esas ejecuciones. Con dos acciones, estas ejecuciones fallidas son la única señal de que la red promete más de lo que su política consigue, demasiado escasas y demasiado mezcladas con otros errores para medir el efecto. Una prueba más limpia requiere un máximo sobre más acciones.

<!--en:aa00c0b7-->
## Sobreestimación

<!--en:5f8d90a6-->
### El sesgo de maximización en cifras

<!--en:099f8fba-->
El valor objetivo de la :eqref:`eq_dqn_target` maximiza los valores de acción estimados. Para estimaciones con ruido, $\mathbb{E}[\max_{a'}\hat{Q}(s',a')]\geq\max_{a'}\mathbb{E}[\hat{Q}(s',a')]$, con desigualdad estricta cuando el ruido puede alterar qué acción resulta mayor. En la :numref:`sec_qlearning` mostramos este sesgo en una tabla, y en la :numref:`sec_regularized` vimos que el máximo duro es el límite $\beta\to0$ de la actualización suave con referencia uniforme. Con aproximación de funciones, el sesgo en un estado se propaga a los valores objetivo de los estados que conducen a él :cite:`Thrun.Schwartz.1993`.

<!--en:ad2acbcb-->
La siguiente simulación asigna a cuatro acciones el mismo valor verdadero de cero y suma ruido unitario independiente a cada estimación. El estimador simple selecciona y evalúa una acción con los mismos valores con ruido. El estimador doble selecciona con un conjunto de valores con ruido y evalúa con un segundo conjunto independiente :cite:`vanHasselt.2010`:

<!--en:6cbce485-->
El máximo de cuatro estimaciones con ruido unitario tiene un sesgo al alza de aproximadamente una unidad. Con estimaciones independientes para seleccionar y evaluar, el ruido del evaluador tiene media cero sea cual sea la acción seleccionada, y el sesgo medido es cercano a cero. La :numref:`fig_rl_max_bias` muestra que el sesgo del estimador simple crece con el número de acciones, mientras que el del estimador doble independiente permanece en cero. Un modelo de lenguaje que elige el siguiente token entre $10^5$ acciones sufriría un sesgo mucho mayor al tomar el máximo sobre estimaciones con ruido, una de varias razones por las que el postentrenamiento de modelos de lenguaje emplea gradientes de política en lugar de una red Q. Un conjunto de datos fijo agrava aún más el sesgo, porque ninguna interacción nueva corrige una acción sobrevalorada (:numref:`sec_offline`).

<!--en:ec722469-->
![El máximo de estimaciones con ruido está sesgado al alza. Izquierda: distribución de la mayor de cuatro estimaciones independientes del mismo valor verdadero cero, frente a la distribución de una sola estimación; el máximo presenta un sesgo medido de $1.03$. Derecha: el sesgo del estimador simple crece con el número de acciones, mientras que el del estimador doble independiente (donde un conjunto de estimaciones selecciona la acción y otro independiente la puntúa) resulta indistinguible de cero en todo el intervalo.](../img/mdl-rl-max-bias.svg)

<!--en:539886ec-->
### Double DQN

<!--en:17ea875b-->
El estimador doble necesita dos estimaciones de valor, y DQN ya cuenta con dos redes. Double DQN :cite:`Hasselt.Guez.Silver.2016` selecciona la acción con la red en línea y la evalúa con la red objetivo:

<!--en:651ad81e-->
Así, si la red en línea sobrevalora una acción por azar, la puntúa una red distinta. El cambio no requiere ninguna red nueva, solo una pasada hacia adelante adicional de la red en línea sobre $s'$. Las dos redes no son independientes, ya que la copia es la red en línea de hace, como máximo, 125 pasos de gradiente, por lo que Double DQN elimina solo parte del sesgo. Si la estimación evaluadora está correlacionada con la selectora con coeficiente $\rho$, el sesgo restante es $\rho$ veces el del estimador simple (ejercicio :exref:`ex_dqn-max-bias-closed-form`). El cambio en `q_step` ocupa tres líneas:

<!--en:06f726ac-->
### Acciones duplicadas

<!--en:280c9c0a-->
CartPole ofrece poco margen al máximo para elegir. El sesgo de la mayor de dos estimaciones independientes con ruido unitario es $1/\sqrt{\pi} \approx 0.56$, aproximadamente la mitad del valor con cuatro acciones, y el retraso de las sincronizaciones tira en sentido contrario de las estimaciones de dos acciones en el estudio de ablación. Para observar el sesgo en una red entrenada sin cambiar la tarea, ofrecemos cada acción de CartPole nueve veces. `make_env(copies=9)` expone 18 acciones, el tamaño del conjunto completo de acciones de Atari, y la acción $a$ empuja el carro igual que la acción $a \bmod 2$; `make_qnet(seed, copies=9)` tiene 18 salidas. Los duplicados no alteran ni los valores óptimos ni el techo de 100. Las 18 salidas son nueve estimaciones con ruido de cada uno de los dos valores, y el máximo en el valor objetivo escoge la más afortunada de nueve, es decir, el panel derecho de la :numref:`fig_rl_max_bias` en una red real. La siguiente celda entrena DQN y Double DQN con 18 acciones, así como Double DQN con dos, y audita cada red entrenada; DQN con dos acciones es la variante del estudio de ablación:

<!--en:ce0b73aa-->
Para cada variante imprimimos, por semilla, el retorno voraz, el retorno descontado de la política voraz y la estimación en el estado inicial:

<!--en:6a5bbd4b-->
Las estimaciones en el estado inicial del par de 18 acciones, frente al techo, a lo largo del entrenamiento:

<!--en:b9bc5cb9-->
Al ofrecer cada acción nueve veces, la estimación de DQN en el estado inicial termina por encima del techo en todas las semillas, por lo general de 10 a 30 puntos por encima. Cuando la política voraz equilibra el péndulo y obtiene cerca de 99, la estimación supera ese retorno en una magnitud similar. Ningún valor posible en la tarea supera el techo, de modo que la sobreestimación es segura sin necesidad de ninguna otra evaluación. En la gráfica, la estimación de DQN cruza el techo antes de los 40 000 pasos y sigue subiendo, mientras que la de Double DQN se mantiene cerca o por debajo. La estimación de Double DQN termina de 10 a 25 puntos más abajo en casi todas las semillas, cerca del techo, aunque una semilla cuya política falla aún puede sobrepasarlo. Algunas de las veinte ejecuciones de DQN con 18 acciones siguen subiendo a los 50 000 pasos, ya que el sesgo se retroalimenta mediante el bootstrap. Con dos acciones ambos valores objetivo coinciden salvo por unos pocos puntos y, con este presupuesto, el retorno voraz de ninguna variante difiere más allá de la variación entre semillas. En CartPole, el estimador doble hace que los valores sean más exactos sin cambiar lo bien que la política voraz equilibra el péndulo.

<!--en:3c10f2ec-->
Ya podemos entrenar una red de valor con transiciones de cualquier política, reutilizadas muchas veces, con una copia congelada que mantiene fijos los valores objetivo y una segunda estimación que impide que el máximo los infle. Ambas soluciones suponen que se puede calcular el máximo sobre las acciones: los dos empujes de CartPole y las 18 acciones del joystick de Atari forman una lista. El par de un motor es un número en un intervalo, y calcular un argmax sobre él constituye un problema de optimización propio en cada paso. La siguiente sección conserva la repetición de experiencias y la copia congelada, y sustituye el máximo por una segunda red entrenada para proponer la mejor acción, lo que completa la columna off-policy de la :numref:`fig_rl_roadmap`.

<!--en:30ac03ff-->
## Resumen

<!--en:81c838a6-->
Sustituir la tabla Q por una red combina aproximación de funciones, bootstrapping y datos off-policy, y los siete estados de Baird muestran que esta combinación puede diverger incluso cuando los valores verdaderos son representables y no hay ruido de muestreo. DQN conserva los tres ingredientes y corrige dos acoplamientos: un búfer de repetición rompe la correlación entre transiciones consecutivas y reutiliza cada una muchas veces, mientras que una red objetivo congelada mantiene fijos los valores objetivo de regresión entre sincronizaciones. En CartPole, eliminar la copia congelada dispara el valor del estado inicial por encima de $10^8$; con ella, el valor asciende una sincronización a la vez hacia el techo de 100, y la política voraz equilibra el péndulo durante los 500 pasos completos en la mayoría de las semillas entre los 35 000 y los 45 000 pasos de interacción con el entorno. El máximo en el valor objetivo sesga los valores al alza, tanto más cuantas más acciones haya para elegir, y al ofrecer cada acción nueve veces la estimación de DQN termina por encima del techo en todas las semillas. Double DQN selecciona la acción con la red en línea y la evalúa con la copia congelada, lo que elimina la mayor parte de ese sesgo al costo de una pasada hacia adelante adicional.

<!--en:2294243a-->
## Ejercicios

<!--en:3e98d4e8-->
1. [code] **Baird bajo ponderación on-policy.** El cálculo del contraejemplo de
   Baird en la :numref:`subsec_dqn-deadly-triad` pondera los siete estados por
   igual mediante `.mean(0)`. En forma matricial, un barrido es
   $\mathbf{w} \leftarrow \mathbf{w} + \alpha A \mathbf{w}$ con $\alpha = 0.01$ y

   $$A = \Phi^\top D (\gamma P - I) \Phi,$$

   donde $D$ es la matriz diagonal de los pesos de los estados y $P$ es la
   matriz de transición de la política evaluada, cuyas filas concentran toda la
   probabilidad en el estado 7.
    1. Calcule los valores propios de $A$ para $D = I/7$. Compare
       $1 + \alpha\lambda$, para el valor propio $\lambda$ con la mayor parte
       real, con el factor de crecimiento por barrido de la norma del supremo
       de $\mathbf{w}$ hacia el final de una ejecución de $20{,}000$ barridos.
    1. La política evaluada pasa al estado 7 y permanece en él, por lo que su
       distribución de visitas concentra todo el peso en el estado 7. Vuelva a
       ejecutar la iteración con esta ponderación. ¿A qué pesos y a qué valores
       de estado converge, y cómo se comparan esos valores con los verdaderos?
    1. Mezcle ambas ponderaciones, $\mathbf{d} = (1 - p)\,\mathbf{1}/7 + p\,\mathbf{e}_7$,
       y encuentre por bisección el menor $p$ para el cual ningún valor propio
       de $A$ tiene parte real positiva, para $\gamma \in \{0.9, 0.95, 0.99\}$.
       ¿Cómo depende del descuento la cantidad de peso off-policy que tolera la
       iteración?
   :exlabel:`ex_dqn-baird-on-policy`

<!--en:c4352e39-->
1. **Terminado, no finalizado.** `train_dqn` almacena `float(terminated)`, de
   modo que una transición que alcanza el límite temporal de 500 pasos de
   CartPole sigue aplicando bootstrap. Considere una implementación que almacena
   en su lugar `float(terminated or truncated)`.
    1. ¿A qué transiciones almacenadas afecta el cambio mientras la política
       voraz aún falla al cabo de unos cientos de pasos, y a cuáles una vez que
       todos los episodios alcanzan el límite?
    1. La observación no incluye un reloj, por lo que la red no puede distinguir
       un estado en el paso 499 de un estado equilibrado similar en el paso 50.
       Modele su estimación en estados equilibrados mediante un único número
       $q$, el valor de una tarea de un solo estado que otorga recompensa 1 en
       cada paso y se corta tras $H$ pasos. Con la máscara errónea, $H - 1$ de
       las $H$ transiciones de un episodio tienen como valor objetivo
       $1 + \gamma q$ y la última tiene como valor objetivo $1$. Demuestre que
       el punto fijo de la actualización promediada es
       $q = H / \big(H - \gamma (H - 1)\big)$ y evalúelo para $H = 500$ y
       $\gamma = 0.99$. La gráfica del valor del estado inicial de la
       :numref:`subsec_dqn-ablation` marca $1/(1 - \gamma)$ como techo. Compare
       $q$ con el valor del estado inicial de un episodio de 500 pasos cuando se
       conoce el tiempo restante, $(1 - \gamma^{H})/(1 - \gamma)$. ¿Cuál de los
       dos es el techo de la implementación errónea para una red sin reloj? ¿Qué
       indicaría una estimación final de $94$?
   :exlabel:`ex_dqn-terminated-not-done`

<!--en:56bc4aca-->
1. [code] **Sesgo de maximización en forma cerrada.** Sean $X_1, \ldots, X_m$
   las estimaciones de $m$ acciones con el mismo valor verdadero $0$,
   conjuntamente normales y cada una con varianza $\sigma^2$.
    1. Para $m = 2$ y estimaciones independientes, demuestre que
       $\mathbb{E}[\max(X_1, X_2)] = \sigma/\sqrt{\pi}$ a partir de
       $\max(x, y) = (x + y)/2 + |x - y|/2$.
    1. Las salidas de una misma red comparten sus capas ocultas, por lo que sus
       errores están correlacionados. Para $m = 2$ y correlación $c$ entre $X_1$
       y $X_2$, demuestre que el sesgo pasa a ser $\sigma \sqrt{(1 - c)/\pi}$.
    1. En Double DQN, la red objetivo evalúa la acción que selecciona la red en
       línea, y los errores de ambas redes están correlacionados. Modele la
       estimación evaluadora de la acción $a$ como
       $Y_a = \rho X_a + \sqrt{1 - \rho^2}\, Z_a$, donde $Z_1, \ldots, Z_m$
       tienen media cero y varianza $\sigma^2$ cada una y son independientes de
       $X_1, \ldots, X_m$, de modo que $Y_a$ tiene varianza $\sigma^2$ y
       correlación $\rho$ con $X_a$. Demuestre que el sesgo de
       $Y_{\mathrm{argmax}_a X_a}$ es $\rho\, \mathbb{E}[\max_a X_a]$.
    1. Compruebe los apartados (a) y (c) modificando la simulación de la
       :numref:`subsec_dqn-max-bias`: utilice dos acciones y genere la segunda
       estimación como `rho * est + np.sqrt(1 - rho**2) * noise`, con nuevo
       ruido normal estándar `noise`, para $\rho \in \{0, 0.5, 0.9\}$.
   :exlabel:`ex_dqn-max-bias-closed-form`

<!--en:666f19a7-->
1. [code] **Reutilización en la repetición y capacidad del búfer.** ● Una vez
   que el búfer contiene `warmup` transiciones, `train_dqn` da un paso de
   gradiente sobre `batch_size` $= 128$ transiciones muestreadas uniformemente
   cada `train_freq` $= 2$ pasos de interacción con el entorno. Con la capacidad
   predeterminada, no se descarta ninguna transición.
    1. Demuestre que una transición almacenada en el paso $t_0 \geq 1000$ se
       muestrea aproximadamente $64 \ln(50{,}000/t_0)$ veces en esperanza a lo
       largo de la ejecución, y evalúe esta expresión para
       $t_0 \in \{1000, 25{,}000, 49{,}000\}$. ¿De qué fase del entrenamiento
       proceden los datos que dominan las actualizaciones?
    1. Con una capacidad de 500 transiciones, ¿cuántas veces se muestrea una
       transición en esperanza mientras permanece en el búfer lleno? Compare
       este resultado con el apartado (a).
    1. Fije `buffer_size` en $500$ y en $5000$, y reduzca `warmup` a 500 para la
       capacidad menor, ya que `train_dqn` espera hasta que el búfer contiene
       `warmup` transiciones. Entrene una semilla para cada capacidad y compare
       la curva de retorno y la evolución del valor del estado inicial con la
       ejecución predeterminada. ¿En qué etapa del entrenamiento aparece el
       deterioro?
    1. Un búfer pequeño correlaciona las transiciones de un minilote y, además,
       descarta estados antiguos. Para separar ambos efectos, mantenga la
       capacidad predeterminada y modifique `ReplayBuffer.sample` para que
       devuelva `batch_size` transiciones consecutivas a partir de un índice
       inicial extraído uniformemente. Compare esta ejecución con la de
       capacidad 500. ¿Cuál de los dos efectos explica el deterioro del apartado
       (c)?
   :exlabel:`ex_dqn-shrink-buffer`

<!--en:4d7d3a57-->
1. [code] **El periodo de sincronización.** ● `train_dqn` copia los pesos en
   línea en la red objetivo cada `sync_every` $= 250$ pasos de interacción con
   el entorno, es decir, cada 125 pasos de gradiente.
    1. En la :numref:`subsec_dqn-ablation`, todos los valores tras $n$
       sincronizaciones quedan acotados por $(1 - \gamma^n)/(1 - \gamma)$. Evalúe
       esta cota al final del presupuesto para `sync_every`
       $\in \{10, 50, 250, 1000, 5000\}$, contando las sincronizaciones
       posteriores al primer paso de gradiente.
    1. Vuelva a ejecutar la variante de DQN con estos cinco valores, con dos
       semillas para cada uno, y registre la evaluación voraz al terminar el
       presupuesto y la evolución del valor del estado inicial. ¿Qué extremo del
       barrido de valores se comporta como la ejecución sin red objetivo? ¿En
       qué extremo limita la cota del apartado (a) lo que la ejecución puede
       alcanzar?
    1. La cota supone que todos los valores parten de cero y que la red en línea
       ajusta sus valores objetivo de manera exacta entre sincronizaciones. Con
       `sync_every` $= 250$, registre $\max_a Q_w(s_0, a)$ justo antes de cada
       una de las primeras 40 sincronizaciones de una semilla y represéntelo
       junto con la cota. ¿Dónde cruza la ejecución la cota por primera vez y
       cuál de los dos supuestos infringe ese cruce?
   :exlabel:`ex_dqn-sync-period`

<!--en:4d8f3f9a-->
1. **Valores objetivo de n pasos a partir de la repetición.** ● Varios sucesores
   de DQN sustituyen el valor objetivo de un paso de la :eqref:`eq_dqn_target`
   por un valor objetivo de $n$ pasos, el retorno de $n$ pasos de la
   :numref:`sec_actorcritic` con un máximo al final,

   $$y^{(n)}_t = \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n \max_{a'} Q_{w^-}(s_{t+n}, a'),$$

   escrito aquí para un episodio que continúa más allá del paso $t + n$.
    1. `ReplayBuffer.sample` devuelve transiciones aisladas. ¿Qué debe almacenar
       el búfer y cómo debe elegir `sample` sus índices para poder formar
       $y^{(n)}_t$?
    1. Escriba $y^{(n)}_t$ para un episodio que termina en el paso $t + j$ con
       $j < n$. ¿Cómo cambia si en su lugar el episodio se trunca en el paso
       $t + j$?
    1. Las acciones $a_{t+1}, \ldots, a_{t+n-1}$ fueron elegidas por la política
       de comportamiento $\epsilon$-voraz de una red anterior. Para $n = 2$ y
       $Q_{w^-} = Q^*$, escriba $\mathbb{E}[y^{(2)}_t \mid s_t, a_t]$ y
       demuestre que coincide con el valor objetivo de un paso de $Q^*$ solo si
       $a_{t+1}$ es voraz respecto a $Q^*$ con probabilidad uno. ¿De qué
       política estima el valor el objetivo de $n$ pasos?
    1. Los retornos de $n$ pasos de la :numref:`sec_actorcritic` no planteaban la
       cuestión del apartado (c). ¿Por qué no?
   :exlabel:`ex_dqn-nstep-replay`

<!--en:b24c3ccb-->
1. [code] **Baird con una red objetivo.** ●● DQN calcula su bootstrap a partir
   de una copia congelada de los pesos. En el cálculo del contraejemplo de Baird
   de la :numref:`subsec_dqn-deadly-triad`, calcule `delta` a partir de una
   copia `w_target` como `gamma * (Phi @ w_target)[6] - Phi @ w`, y asigne
   `w_target = w.copy()` cada $k$ barridos.
    1. Ejecute $100{,}000$ barridos para $k \in \{1, 10, 30, 100, 300, 1000\}$ y
       represente tanto la norma del supremo de $\mathbf{w}$ como el mayor error
       en los valores $\max_i |(\Phi \mathbf{w})_i|$. ¿Para qué valores de $k$
       converge la iteración y cómo depende su velocidad de $k$? ¿Por qué la
       norma del supremo de $\mathbf{w}$ no tiende a cero cuando los valores sí
       lo hacen?
    1. Demuestre que las siete filas de `Phi` son linealmente independientes, de
       modo que cualquier vector de valores objetivo queda representado de forma
       exacta por algún $\mathbf{w}$. Deduzca que, si la regresión entre dos
       sincronizaciones se resolviera de forma exacta, cada sincronización
       llevaría los valores $\mathbf{v}$ a $\gamma P \mathbf{v}$ bajo cualquier
       ponderación positiva de los estados. Utilice este resultado para explicar
       ambos extremos del apartado (a).
    1. En el contraejemplo de Tsitsiklis y Van Roy, dos estados no terminales
       tienen valores $w$ y $2w$ para un único peso $w$, y todas las recompensas
       son cero. El primer estado pasa al segundo, y el segundo permanece en sí
       mismo con probabilidad $1 - \xi$ y termina en caso contrario. Pondere
       ambos estados por igual. Demuestre que la regresión exacta por mínimos
       cuadrados hacia los valores objetivo de un peso congelado $w_k$ da
       $w_{k+1} = \gamma (6 - 4\xi)\, w_k / 5$, y que la iteración de
       semigradiente sin red objetivo diverge bajo la misma condición sobre
       $\gamma$ y $\xi$.
    1. Ambos ejemplos contienen los tres ingredientes de la tríada. ¿Qué
       propiedad de la clase de funciones separa el ejemplo que una red objetivo
       corrige del que no puede corregir?

    *Adaptado de Richard S. Sutton y Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    ejemplo 11.1.*
   :exlabel:`ex_dqn-baird-target-network`

<!--en:a9593da7-->
1. [extended] **LayerNorm en lugar de una red objetivo.** ●●
   :citet:`Gallici.Fellows.Ellis.ea.2025` demuestran que una red Q
   suficientemente ancha con LayerNorm, entrenada con una penalización $\ell_2$
   sobre los pesos de su última capa, satisface una condición de estabilidad
   para el aprendizaje por diferencias temporales sin red objetivo, incluso con
   datos off-policy. En sus experimentos, LayerNorm por sí sola bastó en todos
   los entornos salvo el contraejemplo de Baird.
    1. Inserte una capa LayerNorm después de cada capa lineal oculta de
       `make_qnet`, antes de la ReLU, y vuelva a ejecutar la variante sin red
       objetivo con tres semillas. Compare la evolución del valor del estado
       inicial y las evaluaciones voraces con ambas variantes de la
       :numref:`subsec_dqn-ablation`.
    1. Añada las mismas capas a la variante de DQN, que conserva su red
       objetivo. ¿Qué cambia LayerNorm en ese caso?
    1. Si alguna semilla del apartado (a) sigue divergiendo, añada una
       penalización $\ell_2$ sobre los pesos de la última capa lineal y
       encuentre el menor coeficiente que evita la divergencia. ¿Qué efecto
       tiene un coeficiente grande sobre los valores aprendidos?
    1. El teorema se refiere a redes suficientemente anchas y a una
       actualización regularizada. ¿Cuáles de sus supuestos cumple su
       experimento? ¿Qué resultados de los apartados (a) a (c) contradirían la
       afirmación del artículo y cuáles solo quedarían fuera de su alcance?
   :exlabel:`ex_dqn-layernorm`

<!--en:42be191d-->
[Discusiones](https://d2l.discourse.group/t/36804)

<!--en:486893f4-->
Redes Q profundas, búferes de repetición y Double DQN<br>**la tríada mortal · el contraejemplo de Baird · repetición de experiencias · redes objetivo · sesgo de maximización · Double DQN**

<!--en:09051ca5-->
::: {.slide title="Por qué el Q-learning neuronal directo se dispara por encima de 10^8"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:cd1bcb68-->
- **Bucle de retroalimentación desbocado:** En CartPole ($V^\infty = 100$ con $\gamma = 0.99$), ajustar $Q_w(s, a)$ directamente hacia $1 + \gamma \max_{a'} Q_w(s', a')$ eleva también $Q_w(s', \cdot)$ mediante los pesos compartidos y dispara las predicciones por encima de **$10^8$**, mientras el retorno voraz se desploma a $\sim 9$.

<!--en:6458e095-->
- **El avance de DQN (Mnih et al., 2015):** La repetición de experiencias y una red objetivo congelada $Q_{w^-}$ estabilizan el aprendizaje de valores off-policy.

<!--en:1748ced5-->
::: {.slide title="Por qué las actualizaciones de semigradiente chocan con mínimos cuadrados"}

<!--en:470751d7-->
[Fuentes de inestabilidad]{.kicker}

<!--en:6e52c0f2-->
- **Valores objetivo móviles:** Los pasos de semigradiente mantienen fijo $y$ mientras actualizan $w$, por lo que no constituyen descenso de gradiente sobre ninguna pérdida fija.

<!--en:fa09cfc0-->
- **Desajuste de normas:** La actualización de Bellman contrae en la norma del supremo $\|\cdot\|_\infty$, mientras que la regresión neuronal proyecta en una norma $L_2(d)$ ponderada por visitas que puede expandir $\|\cdot\|_\infty$.

<!--en:d4f25bd9-->
::: {.slide title="La tríada mortal y el contraejemplo de Baird"}

<!--en:db0f0718-->
[Teoría fundamental]{.kicker}

<!--en:bc6dbafd-->
- **La tríada mortal (Sutton y Barto, 2018):** La inestabilidad surge cuando coinciden simultáneamente la **aproximación de funciones**, el **bootstrapping** y los **datos off-policy**.

<!--en:3bd7a315-->
- **Contraejemplo de 7 estados de Baird (1995):** Función de valor lineal $v = \Phi \mathbf{w}$ (8 pesos, 7 estados), recompensas nulas en todos los estados ($V^* = \mathbf{0}$, representable de forma exacta mediante $\mathbf{w} = \mathbf{0}$) y actualizaciones esperadas exactas (sin ruido).

<!--en:824ae128-->
- Bajo una ponderación uniforme off-policy de los estados al evaluar una política que siempre salta al estado 7, $\|\mathbf{w}\|_\infty$ diverge exponencialmente de $10 \to 335$.

<!--en:800afc5b-->
::: {.slide title="Dónde se sitúan los algoritmos en la tríada mortal"}

<!--en:e9c6b82f-->
[Taxonomía algorítmica]{.kicker}

<!--en:1092ca7e-->
- **Dos ingredientes cualesquiera pueden converger:**
  - *Bootstrapping + off-policy (sin red):* El **Q-learning tabular** converge por contracción en $\|\cdot\|_\infty$.
  - *Aproximación de funciones + bootstrapping (on-policy):* **TD($0$) lineal / actor-crítico** converge bajo la distribución en régimen estacionario de la política evaluada (Tsitsiklis y Van Roy, 1997).
  - *Aproximación de funciones + off-policy (sin bootstrap):* La **clonación de comportamiento** es aprendizaje supervisado estándar sobre valores objetivo fijos.

<!--en:1334c912-->
- **Intersección central:** DQN y el aprendizaje por refuerzo sin interacción con el entorno combinan los tres ingredientes y requieren estabilización arquitectónica.

<!--en:9bd23766-->
::: {.slide title="Dos mecanismos arquitectónicos: repetición y redes objetivo"}

<!--en:d9229db3-->
[Arquitectura de DQN]{.kicker}

<!--en:dcc216fe-->
- **Mecanismo 1 (búfer de repetición de experiencias):** Almacena transiciones $(s, a, r, s', \textrm{term})$ en un anillo circular y muestrea minilotes uniformes; así rompe la correlación temporal y reutiliza cada transición decenas de veces.

<!--en:0198cf3d-->
- **Mecanismo 2 (red objetivo congelada $Q_{w^-}$):** Calcula el bootstrap $\max_{a'} Q_{w^-}(s', a')$ a partir de una copia congelada de los pesos que se sincroniza solo cada $C = 250$ pasos de interacción con el entorno, y mantiene estacionarios los valores objetivo durante $125$ pasos de gradiente.

<!--en:6f93c5df-->
::: {.slide title="Repetición de experiencias: búfer circular preasignado" layout="tight"}

<!--en:db513a2b-->
[Mecánica de la repetición]{.kicker}

<!--en:cfc13c85-->
- **Búfer circular ($200{,}000$ posiciones):** Sobrescribe las transiciones más antiguas en `ptr = (ptr + 1) % cap` y muestrea minilotes uniformes de $128$ fragmentos no correlacionados de 1 paso.

<!--en:f30d83c6-->
::: {.slide title="Repetición de experiencias: búfer circular preasignado (código)" layout="tight"}

<!--en:db513a2b-2-->
[Mecánica de la repetición]{.kicker}

<!--en:fe7c93aa-->
::: {.slide title="Regresión con red objetivo y pérdida de Huber recortada"}

<!--en:90a8fefb-->
[Implementación de la actualización]{.kicker}

<!--en:79e8791c-->
Entre sincronizaciones (cada $C = 250$ pasos), $Q_w$ resuelve una regresión de Huber estacionaria con la norma del gradiente recortada a `10.0`:

<!--en:8320039f-->
::: {.slide title="Bucle de entrenamiento de DQN en CartPole" layout="tight"}

<!--en:b0a65151-->
[Bucle de entrenamiento]{.kicker}

<!--en:d77fcefa-->
Tras un calentamiento de $1{,}000$ pasos, `train_dqn` actúa de forma $\epsilon$-voraz ($\epsilon: 1.0 \to 0.05$ en $10\text{k}$ pasos), actualiza cada `train_freq = 2` pasos y sincroniza $w^- \leftarrow w$ cada `sync_every = 250` pasos (o en cada paso si `use_target=False`):

<!--en:4620fd49-->
::: {.slide title="Bucle de entrenamiento de DQN en CartPole (cont.)" layout="tight"}

<!--en:b0a65151-2-->
[Bucle de entrenamiento]{.kicker}

<!--en:7df0f4b2-->
En cada paso de interacción con el entorno se actúa, se almacena la transición y luego se entrena y sincroniza según la frecuencia configurada:

<!--en:7f1aa261-->
Almacenar siempre `float(terminated)`, nunca `terminated or truncated`, para que los episodios que alcanzan el límite de tiempo de 500 pasos de CartPole sigan aplicando bootstrapping a su valor de continuación.

<!--en:405891d6-->
::: {.slide title="Ablación: retornos de comportamiento con y sin sincronización objetivo"}

<!--en:2f6749f2-->
[Ablación de la red objetivo]{.kicker}

<!--en:ea26f3b3-->
- Con la red objetivo congelada actualizada cada $250$ pasos (**DQN**), cada semilla asciende desde el retorno de la política aleatoria ($\sim 20$) hasta cientos de pasos (con una exploración $\epsilon = 0.05$ que aún aleatoriza $1$ de cada $20$ acciones).

<!--en:4461ad27-->
- **Sin red objetivo** (`use_target=False`, sincronizando tras cada paso), la política colapsa a $\sim 9$ pasos en todas las semillas y nunca se recupera.

<!--en:fd8ab646-->
::: {.slide title="Acotación de la propagación del valor entre sincronizaciones"}

<!--en:81350fdb-->
[Por qué funciona la red objetivo]{.kicker}

<!--en:2a98ddb3-->
- Sin red objetivo, los pesos compartidos elevan $Q_w(s', \cdot)$ junto con $Q_w(s, a)$ y llevan $\max_a Q_w(s_0, a) > 10^8$.

<!--en:094c384d-->
- **Cota de sincronización:** Si los valores parten de $0$ y se ajustan exactamente a los valores objetivo entre sincronizaciones, tras $n$ sincronizaciones con $r=1$ ningún valor puede superar:
  $$Q \le \sum_{k=0}^{n-1} \gamma^k = \frac{1 - \gamma^n}{1 - \gamma}$$

<!--en:237ccba5-->
- A lo largo de $50{,}000$ pasos ($n \approx 196$ sincronizaciones tras el calentamiento), la cota es $\approx 86$; la generalización de la red eleva $\max_a Q_w(s_0, a)$ ligeramente por encima de esta curva hacia el techo real de $100$.

<!--en:a719fa6e-->
::: {.slide title="Evaluación voraz periódica con presupuestos fijos de pasos"}

<!--en:024ded35-->
[Evaluación de políticas]{.kicker}

<!--en:0aeed4eb-->
Las curvas de retorno del entrenamiento mezclan acciones exploratorias $\epsilon$-voraces con mejoras de la política. Evaluar la **política voraz** determinista ($\operatorname{argmax}_a Q_w(s, a)$) durante 10 episodios en hitos fijos cada $5{,}000$ pasos ofrece un seguimiento insesgado del progreso:

<!--en:9f7466b0-->
- **Progreso de DQN:** Los retornos voraces se sitúan alrededor de $50$-$250$ durante los primeros $30{,}000$ pasos y luego alcanzan el techo de $500$ pasos en la mayoría de las semillas entre los $35{,}000$ y $45{,}000$ pasos (aunque algunas semillas retroceden temporalmente).

<!--en:f042b146-->
- **Sin red objetivo:** Nunca supera $\sim 10$ pasos en ningún punto de evaluación a lo largo de los $50{,}000$ pasos.

<!--en:7122e43b-->
::: {.slide title="Auditoría de las estimaciones de valor frente a retornos reales"}

<!--en:b9106305-->
[Calibración de valores]{.kicker}

<!--en:d38551fc-->
Un retorno voraz alto indica que la *ordenación del argmax* es buena, no que las *predicciones de valor* sean exactas. Siguiendo a van Hasselt, Guez y Silver (2016), `audit` compara $\max_a Q_w(s_0, a)$ con el retorno descontado real de la política a 500 pasos (techo de $(1 - 0.99^{500})/0.01 \approx 99.3$):

<!--en:1578fc72-->
- En las semillas resueltas, $Q_w(s_0, a)$ se sitúa a $\sim 8$ puntos de $99.3$; en las semillas fallidas (donde la política deja caer el péndulo pronto), la red suele **sobreestimar** su propio retorno descontado en $20+$ puntos.

<!--en:97b51fe1-->
::: {.slide title="Sesgo de maximización: por qué el máximo sobreestima"}

<!--en:bc589876-->
[Sesgo de sobreestimación]{.kicker}

<!--en:4c82cfe3-->
- Por la desigualdad de Jensen, el máximo de estimaciones ruidosas está sesgado al alza: $\mathbb{E}[\max_a \hat{Q}(s', a)] \ge \max_a \mathbb{E}[\hat{Q}(s', a)]$ (Thrun y Schwartz, 1993).

<!--en:17577cfb-->
- Para $m = 4$ acciones con valor verdadero $0$ y ruido independiente $\mathcal{N}(0, 1)$, el estimador simple $\max_a \hat{Q}(a)$ promedia **$+1.03$**.

<!--en:f5941ee7-->
- **Estimador doble (van Hasselt, 2010):** Seleccionar $a^\star = \operatorname{argmax}_a \hat{Q}^{(1)}(a)$ con una estimación y evaluar $\hat{Q}^{(2)}(a^\star)$ con una segunda estimación independiente tiene esperanza **$0.000$** para cualquier número de acciones $m$.

<!--en:e70eeab7-->
::: {.slide title="Double DQN: desacoplamiento de selección y evaluación"}

<!--en:85d73890-->
[Double DQN]{.kicker}

<!--en:391ab3f7-->
- **Selección y evaluación desacopladas (van Hasselt et al., 2016):** Se reutiliza la red en línea $Q_w$ para *seleccionar* $a^\star$ y la red objetivo $Q_{w^-}$ para *evaluarla*.

<!--en:6c00916a-->
::: {.slide title="Evidencia de sobreestimación con 18 acciones duplicadas"}

<!--en:e6766613-->
[Auditoría con 18 acciones]{.kicker}

<!--en:afd57b88-->
Ofrecer cada uno de los 2 empujes de CartPole $9$ veces (`copies=9`, 18 acciones, el tamaño del conjunto de acciones de Atari) deja intactos $Q^*$ y el techo $V^\infty = 100$, pero obliga a $\max_{a'}$ a elegir el más afortunado de $9$ cabezales de acción con ruido:

<!--en:bfea2a5c-->
- Con 18 acciones, **DQN estándar termina entre $10$ y $30$ puntos por encima del techo imposible de $100$ en todas las semillas**, mientras que **Double DQN** reduce las estimaciones en $10$-$25$ puntos para mantenerse cerca de $100$.

<!--en:c83ebc57-->
::: {.slide title="Double DQN mantiene las estimaciones de 18 acciones cerca del techo"}

<!--en:cdbe23e5-->
[Comparación de trayectorias de valor]{.kicker}

<!--en:816c0ca8-->
- Al seguir $\max_a Q_w(s_0, a)$ durante el entrenamiento en CartPole con 18 acciones, DQN estándar cruza el techo teórico de $100$ antes de los $40{,}000$ pasos y sigue subiendo a medida que el sesgo de maximización se retroalimenta mediante el bootstrap.

<!--en:5de72181-->
- El valor objetivo desacoplado de Double DQN mantiene la trayectoria de valores acotada cerca del techo verdadero de $100$ de la tarea continua.

<!--en:a712b046-->
::: {.slide title="Repaso de conceptos: tríada, frecuencia de sincronización y espacios de tokens"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:1775cdbb-->
Resolver estas tres preguntas de diseño:

<!--en:3e0b5ed6-->
1. **Identificación de la tríada:** ¿Qué ingredientes de la tríada mortal faltan en (a) Q-learning tabular, (b) REINFORCE on-policy con una red neuronal y (c) clonación de comportamiento?

<!--en:c976ac55-->
2. **Aumento del periodo de sincronización:** Si se aumenta `sync_every` de $C = 250$ a $C = 1{,}000$ con un presupuesto de $50{,}000$ pasos (calentamiento de $1{,}000$ pasos), ¿cuál es la cota superior teórica $(1 - \gamma^n)/(1 - \gamma)$ para $Q(s_0, a)$ tras $n = 49$ sincronizaciones con $\gamma = 0.99$?

<!--en:37199cdf-->
3. **Q-learning para los LLM:** ¿Por qué no se entrena una DQN estándar sobre el vocabulario de $m = 10^5$ tokens de un modelo de lenguaje?

<!--en:557b98b6-->
**Respuestas:**

<!--en:58007ad6-->
1. (a) Sin **aproximación de funciones**; (b) sin **bootstrapping** ni **datos off-policy**; (c) sin **bootstrapping**.

<!--en:9347ea17-->
2. Con $n = 49$ sincronizaciones, $(1 - 0.99^{49}) / 0.01 \approx \mathbf{38.9}$: una sincronización muy lenta estabiliza la regresión, pero frena la propagación del valor.

<!--en:9dc336cb-->
3. El máximo esperado de $m = 10^5$ variables de ruido de varianza unitaria es $\approx \mathbf{4.4\sigma}$ (acotado por $\sqrt{2 \ln 10^5} \approx 4.8\sigma$, y $Q_{w^-}$ sigue fuertemente correlacionada con $Q_w$), lo que genera un enorme sesgo de maximización a lo largo de $10^5$ cabezales.

<!--en:c5f03741-->
::: {.slide title="Resumen: estabilización del aprendizaje profundo de valores off-policy"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:e6a8810d-->
| Componente / Variante | Mecanismo | Modo de fallo evitado | Costo / Contrapartida |

<!--en:2c1036ed-->
| **Repetición de experiencias** | Muestreo uniforme de minilotes desde un búfer circular | Correlación temporal y olvido catastrófico | Requiere objetivo off-policy; usa fragmentos de 1 paso |

<!--en:226bca0c-->
| **Red objetivo ($Q_{w^-}$)** | Copia congelada sincronizada cada $C = 250$ pasos | Bucle de retroalimentación desbocado ($Q(s_0) > 10^8$) | Propaga la recompensa $1$ paso de horizonte por sincronización |

<!--en:3d051f78-->
| **Máscara de terminación** | Enmascarar el bootstrap en `terminated`, no en `truncated` | Enseñar erróneamente que sobrevivir hasta el paso 500 vale $0$ | Aprende el valor continuo $V^\infty = 1/(1-\gamma) = 100$ |

<!--en:ebfe42b6-->
| **Double DQN** | $Q_{w^-}(s', \operatorname{argmax}_{a'} Q_w(s', a'))$ | Sesgo de maximización al alza con muchas acciones | $1$ pasada hacia adelante adicional de la red en línea por actualización |
