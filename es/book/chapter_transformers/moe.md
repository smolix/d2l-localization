<!--en:34366326-->
# Mezcla de expertos (MoE)

<!--en:24e56bf8-->
En un Transformer denso (véase la :numref:`sec_scaling-laws`), cada token usa todos los parámetros. Duplicar el número de parámetros del modelo $N \approx 12 L d^2$ duplica tanto el costo de entrenamiento ($6 N$ operaciones de punto flotante por token) como el cómputo de inferencia ($2 N$ operaciones de punto flotante por token). ¿Podemos aumentar el número de parámetros almacenados, $N_{\textrm{total}}$, sin aumentar el número de parámetros activos por token, $N_{\textrm{active}}$?

<!--en:bd9da652-->
Como vimos en la :numref:`sec_transformer-block`, la red prealimentada (en inglés, feed-forward network, FFN) contiene dos tercios de los parámetros de un bloque denso ($8 d^2$ de un total de $12 d^2$). Se aplica **por posición** al vector de cada token $\mathbf{x} \in \mathbb{R}^d$ de forma independiente. Una capa de **mezcla dispersa de expertos (MoE)** (en inglés, sparse mixture of experts) :cite:`Jacobs.Jordan.Nowlan.ea.1991,Shazeer.Mirhoseini.Maziarz.ea.2017,Lepikhin.Lee.Xu.ea.2021,fedus2022switch` aprovecha esta independencia (véase la :numref:`fig_moe-layer`). Sustituye la única FFN del bloque por un conjunto de $E$ **expertos** en paralelo $\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\}$, cada uno con su propia FFN. Un **enrutador** (en inglés, router) lineal de bajo costo computacional $\mathbf{W}_r \in \mathbb{R}^{d \times E}$ distribuye cada token $\mathbf{x}$ solo entre los $k$ expertos con mayor puntuación ($1 \le k \ll E$).

<!--en:248a3558-->
## Cómputo condicional: parámetros almacenados frente a parámetros activos

<!--en:aa179bba-->
Consideremos un Transformer con MoE de $L$ capas. Cada bloque tiene $P_{\textrm{attn}}$ parámetros de atención, $E$ expertos SwiGLU de anchura intermedia $w$ entre los que elige el enrutador ($P_{\textrm{exp}} = 3 d w$ parámetros por experto) y $E_{\textrm{shared}}$ expertos compartidos siempre activos :cite:`Dai.Deng.Zhao.ea.2024`. Debemos almacenar los $E + E_{\textrm{shared}}$ expertos en memoria ($N_{\textrm{total}}$), aunque para cada token solo se ejecutan $k + E_{\textrm{shared}}$ expertos ($N_{\textrm{active}}$):

<!--en:85cc1f35-->
Veamos de qué manera $N_{\textrm{total}}$ y $N_{\textrm{active}}$ determinan el uso de distintos recursos del sistema.

<!--en:da877742-->
- El **número de operaciones de punto flotante por token (entrenamiento y prefill)** es proporcional a **$N_{\textrm{active}}$** ($C_{\textrm{train}} \approx 6 N_{\textrm{active}} D$).

<!--en:ba734586-->
- La **capacidad de VRAM** necesaria es proporcional a **$N_{\textrm{total}}$**, porque los $E$ expertos deben residir en la memoria del dispositivo.

<!--en:df01466a-->
- **Ancho de banda en la decodificación por lotes:** Si el tamaño del lote (en inglés, batch size) es $B = 1$, solo se leen de la memoria HBM los pesos de $k$ expertos para procesar un token ($N_{\textrm{active}}$ bytes de pesos). Sin embargo, en un lote (en inglés, batch) de $B$ tokens, distintos tokens activan distintos expertos. Cuando $B \gg E / k$, casi todos los $E$ expertos se activan para al menos un token del lote. Por tanto, en cada paso de decodificación se leen de la HBM casi **$N_{\textrm{total}}$** bytes de pesos y se ejecutan $2 B N_{\textrm{active}}$ operaciones de punto flotante.

<!--en:eb75457c-->
## Una capa de mezcla de expertos

<!--en:3e736b30-->
### Enrutamiento top-$k$

<!--en:6534e9aa-->
Para cada token $\mathbf{x} \in \mathbb{R}^d$, el enrutador calcula las probabilidades $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$ y selecciona el conjunto $T(\mathbf{x}) \subset \{1, \dots, E\}$ de los $k$ expertos con mayor puntuación. Usa sus probabilidades originales como pesos, $g_e(\mathbf{x}) = p_e(\mathbf{x})$. Renormalizarlas sobre $T(\mathbf{x})$ dejaría sin gradiente a un enrutador top-1 (véase el ejercicio :exref:`ex_moe-router-gradient`). Con estos pesos, el enrutador calcula la suma ponderada:

<!--en:2c19b664-->
![Capa de mezcla de expertos con ocho expertos, dos de ellos activos por token. El enrutador asigna una puntuación a cada experto. Se ejecutan los dos expertos con mayor probabilidad. Sus salidas se ponderan por sus respectivas probabilidades y se suman. Los otros seis expertos permanecen en memoria sin efectuar ningún cálculo para este token.](../img/mdl-transformers-moe.svg)

<!--en:5ed65233-->
### Distribución de tokens entre los búferes de capacidad fija de los expertos

<!--en:307a0d85-->
En el entrenamiento con código compilado o en el entrenamiento distribuido, cada experto $e \in \{1, \dots, E\}$ reserva de antemano memoria para un búfer de capacidad fija con $S = \lceil \gamma \cdot n k / E \rceil$ posiciones para un lote de $n$ tokens. Aquí, $n k / E$ es la carga por experto si el reparto es uniforme y $\gamma \ge 1$ es el **factor de capacidad** (con $\gamma = E$ se obtiene $S = n k$ y no se descarta ninguna asignación). Si se asignan más de $S$ tokens al experto $e$, las asignaciones sobrantes **se descartan**. Su contribución a la :eqref:`eq_moe-layer` es cero y esos tokens pasan por la conexión de salto residual del bloque que contiene la capa. La :numref:`fig_mdl-transformers-moe-capacity` muestra cómo se distribuyen seis tokens.

<!--en:2f9ece0f-->
![Distribución de seis tokens entre cuatro expertos. Se eligen los dos expertos con mayor puntuación para cada token. Con el factor de capacidad $\gamma = 1.25$, cada experto dispone de $S = 4$ posiciones. Las asignaciones entran en la cola de cada experto en el orden de los tokens. La quinta y la sexta asignaciones al experto 1 quedan fuera de sus $S$ posiciones y se descartan. Así, solo el segundo experto elegido procesa los tokens 5 y 6. Si se descartan todas las asignaciones de un token, este conserva solo la contribución de la conexión de salto residual.](../img/mdl-transformers-moe-capacity.svg)

<!--en:95562f67-->
`MoELayer` implementa el enrutador, la distribución de tokens entre los búferes de $S$ posiciones y la regla de descarte:

<!--en:1c2d7f25-->
Usamos dos funciones auxiliares, `moe_layers(model)` y `active_params(model)`. La primera reúne todos los submódulos `MoELayer` de la red. La segunda cuenta cuántos parámetros intervienen en la pasada hacia adelante (en inglés, forward pass) de un solo token. El recuento incluye una fracción $k / E$ de los parámetros del conjunto de expertos y todos los parámetros compartidos:

<!--en:d1b18641-->
Como `d2l.TransformerBlock` (véase la :numref:`sec_transformer-block`) admite el punto de extensión `ffn_factory`, basta con pasar una función lambda para sustituir la FFN densa por una capa `MoELayer` que selecciona 2 de sus 8 expertos por token:

<!--en:25f1d284-->
## Colapso del enrutamiento y equilibrio de carga

<!--en:b9e50d4b-->
### Carga desigual y retroalimentación positiva

<!--en:93613a2b-->
Ya en la inicialización, los pesos aleatorios del enrutador hacen que algunos expertos reciban más tokens que otros. Si se entrena sin un mecanismo de equilibrio de carga (en inglés, load balancing), un **bucle de retroalimentación positiva** amplifica esta asimetría hasta provocar el **colapso del enrutamiento** (en inglés, routing collapse) :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`. Los expertos que reciben más tokens en el paso 1 reciben actualizaciones por gradiente de mayor magnitud. En el paso 2 reducen más rápido la pérdida del modelo de lenguaje y, en el paso 3, el gradiente $\nabla_{\mathbf{W}_r}\mathcal{L}$ aumenta los logits que les asigna el enrutador. Sin intervención, unos pocos expertos pueden acabar ocupando la mayoría de las posiciones de la selección top-$k$, mientras que los demás reciben tan pocos tokens que no llegan a aprender nada.

<!--en:d4a80d0c-->
### Dos soluciones: pérdida auxiliar de equilibrio de carga y controlador de sesgo sin pérdida auxiliar

<!--en:7c05ef14-->
1. **Pérdida auxiliar de equilibrio de carga de Switch** :cite:`fedus2022switch`. Sea $f_e = \frac{1}{n k} \sum_{t=1}^n \mathbb{I}[e \in T(\mathbf{x}_t)]$ la fracción observada de asignaciones que el enrutador hace al experto $e$ en un lote de $n$ tokens. Sea $\bar{p}_e = \frac{1}{n}\sum_{t=1}^n p_e(\mathbf{x}_t)$ la probabilidad media que el enrutador asigna al experto $e$. A la pérdida de entrenamiento sumamos $\alpha \mathcal{L}_{\textrm{aux}}$, con

   $$
   \mathcal{L}_{\textrm{aux}} \;=\; E \sum_{e=1}^{E} f_e \, \bar{p}_e,
   $$
   :eqlabel:`eq_moe-aux`

   para penalizar las probabilidades altas $\bar{p}_e$ en los expertos con mucha carga (valores grandes de $f_e$). La pérdida auxiliar toma el valor $\mathcal{L}_{\textrm{aux}} = 1$ cuando $f_e = 1/E$ para todo $e$.

<!--en:847f4a3b-->
2. **Control dinámico del sesgo del enrutador sin pérdida auxiliar** (:citet:`Wang.Gao.Zeng.ea.2024`, método que se usa en DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024`). El gradiente $\nabla \mathcal{L}_{\textrm{aux}}$ modifica las representaciones de los tokens para favorecer el enrutamiento uniforme incluso cuando la especialización reduciría la pérdida del modelo de lenguaje. Por eso, este método equilibra la carga sin un gradiente auxiliar (DeepSeek-V3 conserva además una pérdida de equilibrio por secuencia con un peso muy pequeño). Cada experto mantiene un sesgo de selección no diferenciable $b_e$ que se suma *solo* al elegir los expertos top-$k$ ($T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$). Así, el sesgo no modifica los pesos $g_e(\mathbf{x})$ con que se combinan las salidas de los expertos. Después de cada paso, un controlador actualiza el sesgo según el signo de la diferencia entre la carga uniforme y la observada, con tasa $\eta_b$:

   $$
   b_e \;\leftarrow\; b_e \;+\; \eta_b \, \textrm{sign}\!\left(\frac{1}{E} - f_e\right).
   $$
   :eqlabel:`eq_moe-bias`

<!--en:26e114bc-->
### Comparación de métodos de equilibrio de carga

<!--en:3f0fa347-->
Añadimos `balance(rate)` a `MoELayer` y comparamos cinco configuraciones en un `GPT` de 2 bloques que modela el lenguaje byte a byte ($E = 8, k = 1$). Cada experto es una FFN de anchura completa, de modo que 1 experto activo equivale a 1 FFN densa. Comparamos (1) el modelo en la inicialización, (2) el entrenamiento sin equilibrio de carga, (3) un control con el **enrutador congelado** para comprobar si el colapso requiere retroalimentación entre el enrutador y los expertos, (4) la pérdida auxiliar de Switch ($\alpha = 0.01$) y (5) el control de sesgo sin pérdida auxiliar ($\eta_b = 10^{-2}$). Las configuraciones que se entrenan se ejecutan durante 800 pasos en WikiText-103:

<!--en:3c250a3e-->
Para examinar el equilibrio de carga del enrutamiento en el conjunto de validación, `evaluate_moe` registra la entropía cruzada de validación, las proporciones de tokens que recibe cada experto, ordenadas de mayor a menor, y la fracción de asignaciones descartadas. La función `measure` compara la pérdida de validación con el factor de capacidad configurado y la que se obtiene con un búfer que admite todas las asignaciones ($S = n k$, cero descartes):

<!--en:f152b65b-->
A continuación, cargamos `WikiText103` y definimos `small_gpt`, un `GPT` de 2 bloques que modela el lenguaje byte a byte y tiene anchura $d = 128$. Usa una FFN densa cuando `capacity_factor=None` y, en los demás casos, una capa `MoELayer` que selecciona 1 de sus 8 expertos por token. También definimos `freeze_router` para la configuración de control con el enrutador congelado:

<!--en:7a6ad75b-->
La función `balancing_run` entrena un `small_gpt` recién inicializado con un factor de capacidad $\gamma = 1.25$ y `num_steps=800`. Aplica la configuración de equilibrio de carga elegida y devuelve el resumen de `measure`:

<!--en:43f73fe0-->
Ejecutamos cada una de las cinco configuraciones con dos semillas independientes. La tabla recoge las pérdidas de validación (con y sin descartes en los búferes), la carga del experto más ocupado y las tasas de descarte:

<!--en:faf6c013-->
En cada capa MoE ordenamos los expertos según la proporción de tokens que reciben, de mayor a menor. Para cada posición, promediamos las proporciones de las dos capas. Al representar estas medias junto a la línea de referencia del reparto uniforme, $1/8 = 12.5\%$, vemos cómo ambos mecanismos de equilibrio de carga evitan el colapso del enrutamiento:

<!--en:178bd4bc-->
Sin equilibrio de carga (`no balancing`), los 3 expertos con mayor carga reciben en conjunto cerca del $70\%$ de todos los tokens enrutados, mientras que el de menor carga apenas recibe tokens. Con un factor de capacidad de $\gamma = 1.25$, se descarta entre la cuarta y la tercera parte de todas las asignaciones. Al congelar el enrutador (`frozen router`), la distribución final es algo menos desigual. Sin embargo, el modelo recién inicializado (`initialization`) ya presenta casi el mismo desequilibrio que el modelo entrenado sin equilibrio de carga. Por tanto, a esta escala, gran parte del desequilibrio se debe a las entradas. Con solo dos ejecuciones por fila, no podemos separar ese efecto del de la retroalimentación entre el aprendizaje de los expertos y las actualizaciones del enrutador (ejercicio :exref:`ex_moe-feedback`). Tanto la pérdida auxiliar de Switch como el controlador de sesgo sin pérdida auxiliar mantienen la proporción de tokens de cada experto cerca del valor ideal de $1/E = 12.5\%$. El experto con mayor carga recibe menos del doble de esa proporción y, con $\gamma = 1.25$, se descarta a lo sumo un pequeño porcentaje de las asignaciones.

<!--en:d9f18bcb-->
## Modelos de lenguaje con mezcla de expertos

<!--en:dc45bb73-->
### GPT con MoE frente a GPT denso con el mismo número de parámetros activos

<!--en:a5bbc824-->
Comparamos el GPT con MoE de 8 expertos, enrutamiento top-1 y carga equilibrada ($N_{\textrm{active}} = 0.43\textrm{M}$, $N_{\textrm{total}} = 2.26\textrm{M}$) con un GPT denso que tiene **exactamente el mismo número de parámetros activos y de operaciones de punto flotante por token** ($N_{\textrm{active}} = N_{\textrm{total}} = 0.43\textrm{M}$). Tras 6000 pasos de entrenamiento en WikiText-103, la comparación muestra la ventaja de la capacidad condicional dispersa con igual número de FLOP por token:

<!--en:7cad27bf-->
Entrenamos cada modelo en dos ejecuciones independientes de $6{,}000$ pasos, con la pérdida auxiliar de Switch en el modelo MoE ($\alpha = 0.01$). Evaluamos la pérdida de validación cada $250$ pasos para ver cuándo el modelo disperso supera al modelo denso de referencia:

<!--en:cfcab959-->
El modelo MoE empieza con una entropía cruzada de validación mayor que la del modelo denso. La reduce por debajo de la del modelo denso en los primeros 2000 pasos y termina con una ventaja de aproximadamente 0.05 nats, con el mismo número de operaciones de punto flotante por token.

<!--en:44ce90f9-->
### Expertos de grano fino y expertos compartidos en modelos publicados

<!--en:8ddbd8ab-->
Las familias recientes de modelos MoE de vanguardia (véase la :numref:`tab_moe-experts`) perfeccionan de dos maneras la configuración de grano grueso de Mixtral 8x7B, que usa 8 expertos y enrutamiento top-2 (véase la :numref:`fig_moe-fine-grained`):

<!--en:0bb64234-->
1. **División en expertos de grano fino:** Dividimos cada uno de los $E$ expertos de anchura completa en $m$ expertos de anchura $w / m$ y enviamos cada token a $m k$ de los $m E$ expertos. Así se mantienen los recuentos de parámetros almacenados y activos, a la vez que aumenta el número de combinaciones posibles de expertos activos. Por ejemplo, se pasa de $\binom{16}{2} = 120$ a $\binom{64}{8} \approx 4.4 \times 10^9$ con $m = 4$. Los modelos publicados van más lejos. Tienen entre $128$ y $256$ expertos y activan entre $4$ y $8$ por token. Así se reduce también la fracción de expertos activos.

<!--en:173fe92a-->
2. **Expertos compartidos** :cite:`Dai.Deng.Zhao.ea.2024`: Reservamos $E_{\textrm{shared}} \ge 1$ expertos de menor anchura que procesan *cada* token sin pasar por el enrutador. Estos expertos compartidos se encargan de las transformaciones gramaticales y de formato comunes, de modo que los expertos que selecciona el enrutador pueden especializarse sin redundancia.

<!--en:af320cbc-->
![Tres formas de distribuir los mismos parámetros entre los expertos. Cada rectángulo representa un experto y su anchura es proporcional al tamaño del experto. Los rectángulos resaltados indican los expertos seleccionados para un token. En la fila superior hay 16 expertos y cada token usa 2. En la fila central, los mismos parámetros se reparten entre 64 expertos de un cuarto de la anchura original y cada token usa 8. En la fila inferior, uno de los expertos de menor anchura pasa a ser un experto compartido que usan todos los tokens. Cada token selecciona además 7 de los otros 63. Las tres configuraciones almacenan el mismo número de parámetros y usan el mismo número de parámetros por token.](../img/mdl-transformers-moe-fine.svg)

<!--en:1192adf1-->
:Configuraciones de enrutamiento de expertos en modelos de lenguaje con MoE publicados.

<!--en:09647520-->
| Modelo | Expertos seleccionables por capa ($E$) | Expertos seleccionados por token ($k$) | Anchura del experto / $d$ | Experto compartido | Parámetros almacenados / activos |

<!--en:8775ba36-->
| Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` | 8 | 2 | 3.5 | ninguno | 46.7B / 12.9B = 3.6 |

<!--en:45fd708e-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | 256 | 8 | 0.29 | 1 | 671B / 37B = 18 |

<!--en:a43da2b6-->
| Qwen3-235B :cite:`Yang.Li.Yang.ea.2025` | 128 | 8 | 0.38 | ninguno | 235B / 22B = 11 |

<!--en:477bf832-->
| gpt-oss-120b :cite:`OpenAI.2025` | 128 | 4 | 1.0 | ninguno | 117B / 5.1B = 23 |

<!--en:30ac03ff-->
## Resumen

<!--en:e431bc08-->
Las capas de **mezcla de expertos (MoE)** (véase la :eqref:`eq_moe-layer`) sustituyen una red prealimentada densa por $E$ FFN, una por cada experto que puede seleccionar el enrutador. Para cada token, el enrutador activa solo los $k \ll E$ expertos con mayor puntuación. Así se desacopla el número de **parámetros almacenados $N_{\textrm{total}}$** (capacidad de memoria) del número de **parámetros activos $N_{\textrm{active}}$** (que determina el costo en operaciones de punto flotante por token). Sin equilibrio de carga, el uso de los expertos es muy desigual. Gran parte de ese desequilibrio ya existe en la inicialización y la retroalimentación positiva entre el enrutador y los expertos puede amplificarlo hasta provocar el **colapso del enrutamiento**. Tanto la **pérdida auxiliar de Switch** $\mathcal{L}_{\textrm{aux}} = E \sum_e f_e \bar{p}_e$ (véase la :eqref:`eq_moe-aux`) como los **sesgos dinámicos del enrutador sin pérdida auxiliar** $b_e \leftarrow b_e + \eta_b \textrm{sign}(1/E - f_e)$ (véase la :eqref:`eq_moe-bias`) mantienen la proporción de carga de cada experto cerca de $1/E$. Con el mismo número de parámetros activos y de operaciones de punto flotante durante el entrenamiento, un modelo de lenguaje con MoE y carga equilibrada alcanza una entropía cruzada de validación menor que la de un GPT denso. Las arquitecturas MoE recientes de pesos abiertos (véase la :numref:`tab_moe-experts`) subdividen los expertos en unidades **de grano fino** ($E \in [128, 256], k \in [4, 8]$). Así aumenta el número de combinaciones de expertos especializados. A menudo incluyen también un **experto compartido** siempre activo (véase la :numref:`fig_moe-fine-grained`).

<!--en:2294243a-->
## Ejercicios

<!--en:db75659d-->
1. **Gradiente del enrutador al renormalizar con $k = 1$ o con $k > 1$.** Muchas capas MoE renormalizan las probabilidades seleccionadas al dividir cada una por la suma de todas ellas: $g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$.
   1. Demuestre que, si aplica la misma renormalización cuando $k = 1$, el peso $g_{e^*}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ es constante. Se sigue que $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ y que el enrutador nunca recibe un gradiente de la pérdida de la tarea.
   2. Compruebe en el código que `MoELayer` evita este problema al ponderar la salida de cada experto seleccionado por su probabilidad original (por tanto, $g_{e^*}(\mathbf{x}) = p_{e^*}(\mathbf{x})$, como en Switch Transformer :cite:`fedus2022switch`).
   :exlabel:`ex_moe-router-gradient`

<!--en:e3657d89-->
2. **Mínimo y gradiente de la pérdida auxiliar de Switch.** Considere $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$ (véase la :eqref:`eq_moe-aux`), donde $f_e$ se trata como una constante mediante la detención del gradiente y $\sum_e \bar{p}_e = 1$.
   1. Calcule $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$ respecto al logit que el enrutador calcula para el token $t$, $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$. Demuestre que, para ese token, las derivadas respecto a los logits de todos los expertos se anulan a la vez si y solo si las cargas observadas son iguales ($f_1 = \dots = f_E = 1/E$).
   2. Use la desigualdad de Cauchy-Schwarz para demostrar que, cuando $\bar{p}_e = f_e$, se cumple $\mathcal{L}_{\textrm{aux}} \ge 1$ con igualdad si y solo si $f_e = 1/E$ para todo experto. Determine su valor máximo $E$ cuando el enrutamiento colapsa por completo en un solo experto ($f_1 = \bar{p}_1 = 1$).

<!--en:318fbb8d-->
3. **Separación de los efectos de la retroalimentación positiva y de la distribución desigual de las entradas.** En `balancing_run`, compare la configuración `frozen router` con `no balancing` en los pasos $100, 200, 400, 800$. Tome como referencia la proporción de tokens que recibe el experto más ocupado justo después de la inicialización. En el modelo de lenguaje byte a byte, esa proporción ya ronda un tercio. Repita la comparación con suficientes semillas para determinar si la proporción se aleja más de su valor inicial con el enrutador entrenable que con el congelado. ¿Qué ocurre si inicializa en cero todas las proyecciones de salida `W_2` de los expertos para que todos produzcan salidas idénticas en los primeros pasos?
   :exlabel:`ex_moe-feedback`

<!--en:e5a146b3-->
4. **Efecto del tamaño de paso en la dinámica del controlador de sesgo sin pérdida auxiliar.** Ejecute `balancing_run` con los valores de `bias_rate` $\eta_b \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$. Represente gráficamente la proporción de tokens que recibe el experto más ocupado y la pérdida de validación en función del paso de entrenamiento. ¿Por qué un tamaño de paso demasiado grande del controlador ($\eta_b = 10^{-1}$) hace que las cargas de los expertos oscilen de un paso al siguiente?
   :exlabel:`ex_moe-bias-controller`

<!--en:41fd2669-->
5. **Sobreajuste de un modelo MoE con muy pocos datos.** Repita la comparación de 6000 pasos entre `dense` y `MoE` (véase la :numref:`subsec_moe-gpt`), pero limite `data.train` a sus primeros $65{,}536$ bytes ($64\textrm{ KB}$) para que los modelos recorran el mismo texto cientos de veces. Represente gráficamente la pérdida de entrenamiento y la de validación para `dense` y `MoE`. ¿Por qué el modelo MoE de $2.26\textrm{M}$ parámetros memoriza el pequeño corpus mucho más rápido y empieza a sobreajustarse antes que el modelo denso de $0.43\textrm{M}$ parámetros, aunque ambos ejecutan exactamente el mismo número de operaciones de punto flotante por token?
   :exlabel:`ex_moe-data-regime`

<!--en:6fc416a1-->
6. **Expertos compartidos y expertos de grano fino con un presupuesto fijo.** Implemente una capa `SharedMoELayer` que, por token, ejecute 1 experto compartido siempre activo de anchura $w$ y los expertos que seleccione mediante enrutamiento top-$k$ entre $E$ expertos de anchura $w$. Compare tres configuraciones de la FFN en `small_gpt`. En las tres, la suma de las anchuras de los expertos almacenados es la misma ($16 \times 170$ por bloque), al igual que la de los expertos activos ($2 \times 170$ por bloque): (a) grano grueso, $E = 8, k = 1, w = 340$, (b) grano intermedio, $E = 16, k = 2, w = 170$, y (c) grano fino con un experto compartido, $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$. Compare las pérdidas de validación después de 800 pasos.
   :exlabel:`ex_moe-granularity`

<!--en:1af279af-->
[Discusiones](https://d2l.discourse.group/t/36779)

<!--en:273e2ae0-->
Transformers con mezcla dispersa de expertos (MoE)<br>**capacidad almacenada frente a capacidad activa · enrutamiento top-k · búferes de capacidad fija · pérdida auxiliar frente a control de sesgo · expertos de grano fino y expertos compartidos**

<!--en:af715f66-->
::: {.slide title="Desacoplamiento entre la capacidad del modelo y el número de operaciones de punto flotante"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:27131ec9-->
- **Transformer denso:** Para cada token se efectúan multiplicaciones con todas las matrices de pesos ($N_{\text{active}} = N_{\text{total}}$).

<!--en:c9350e15-->
- **Mezcla dispersa de expertos (MoE):** Sustituye la FFN de cada bloque ($8d^2$ de sus $12d^2$ parámetros) por $E$ **expertos** en paralelo, cada uno con su propia FFN. Cada token se distribuye solo entre los $k$ expertos con mayor puntuación ($1 \le k \ll E$).

<!--en:e552c184-->
- **Escala de los modelos de vanguardia:** `DeepSeek-V3` almacena **$671\text{B}$** parámetros y activa solo **$37\text{B}$** por token.

<!--en:91b963aa-->
::: {.slide title="Enrutamiento top-k en una capa de mezcla de expertos"}

<!--en:77065343-->
[Estructura de una capa MoE]{.kicker}

<!--en:2904a6ec-->
- **Enrutador lineal ($\mathbf{W}_r \in \mathbb{R}^{d \times E}$):** A partir del token $\mathbf{x} \in \mathbb{R}^d$, calcula las probabilidades de los expertos $\mathbf{p}(\mathbf{x}) = \mathrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$.

<!--en:9c114451-->
- **Selección dispersa top-$k$:** Selecciona el conjunto de índices $\mathcal{T}_k(\mathbf{x}) \subset \{1, \dots, E\}$ de los $k$ expertos con mayor puntuación y calcula la suma ponderada de sus salidas:
  $$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x}) \, \mathrm{FFN}_e(\mathbf{x})$$

<!--en:61921192-->
- **Cómputo nulo en los expertos no seleccionados:** Los $E - k$ expertos restantes permanecen en memoria sin efectuar una sola operación de punto flotante para el token $\mathbf{x}$.

<!--en:7267810b-->
::: {.slide title="Parámetros almacenados (N_total) frente a parámetros activos (N_active)"}

<!--en:90b25bbf-->
[Recuento de parámetros]{.kicker}

<!--en:daa4bf74-->
En un modelo MoE de $L$ bloques con $E$ expertos SwiGLU de anchura intermedia $w$ entre los que elige el enrutador ($3 d w$ pesos por experto) y $E_{\text{shared}}$ expertos compartidos siempre activos:

<!--en:9636f9fa-->
| Recurso o cuello de botella | De qué depende | Por qué |

<!--en:87c40101-->
| **Operaciones de punto flotante en el entrenamiento y el prefill** | **$N_{\text{active}}$** | Para cada token solo se ejecutan $k + E_{\text{shared}}$ expertos ($C \approx 6 N_{\text{active}} D$) |

<!--en:778bb19f-->
| **Capacidad de la VRAM de la GPU** | **$N_{\text{total}}$** | Los $E + E_{\text{shared}}$ expertos deben residir en la memoria HBM del dispositivo |

<!--en:330811ea-->
| **Ancho de banda en la decodificación por lotes** | **$N_{\text{active}} \to N_{\text{total}}$** | Cuando el tamaño del lote cumple $B \gg E/k$, los tokens del lote activan en conjunto a casi todos los $E$ expertos |

<!--en:3dc567eb-->
::: {.slide title="Cómo aprende el enrutador con la selección discreta top-k"}

<!--en:f575a4a5-->
[Gradientes del enrutador]{.kicker}

<!--en:0da5a734-->
- **Puerta diferenciable $p_e(\mathbf{x})$:** Para cada experto seleccionado $e \in \mathcal{T}_k(\mathbf{x})$, se aplica la regla de la cadena al peso escalar $p_e(\mathbf{x})$:
  $$\frac{\partial \mathcal{L}}{\partial p_e(\mathbf{x})} = \bigl(\nabla_{\mathrm{MoE}(\mathbf{x})} \mathcal{L}\bigr)^\top \mathrm{FFN}_e(\mathbf{x})$$

<!--en:3ce8554a-->
- **Problema crítico al renormalizar con $k = 1$:** Si se renormaliza cuando **$k = 1$**, el peso es constante: $g_{e^*} = p_{e^*} / p_{e^*} \equiv 1$. Por tanto, $\partial \mathrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ y el enrutador nunca aprende.

<!--en:bbbf4e86-->
::: {.slide title="Búferes de capacidad fija y descarte de tokens"}

<!--en:e69063d2-->
[Distribución de tokens en código compilado]{.kicker}

<!--en:83ebf274-->
- **Capacidad estática del búfer $S$ ($\gamma \ge 1$):** Los kernels compilados para GPU o TPU reservan memoria para un búfer estático de forma $(E, S, d)$ con capacidad
  $$S = \left\lceil \gamma \cdot \frac{n k}{E} \right\rceil$$
  donde $\gamma = 1.25$ deja un margen del $25\%$ por encima de la carga uniforme.

<!--en:8af8fa7c-->
- **Desbordamiento y descarte de tokens:** Si una asignación ocupa una posición $\text{rank} \ge S$ en la cola, se desvía a una posición ficticia de desbordamiento y se descarta. El token sigue por el flujo residual sin contribución de esa asignación.

<!--en:672a83d2-->
::: {.slide title="Distribución vectorizada de tokens, SwiGLU por lotes y extracción mediante índices" only="pytorch"}

<!--en:c6695647-->
[Implementación de MoELayer]{.kicker}

<!--en:43ebfe90-->
`MoELayer.forward` calcula la posición de cada asignación en la cola del experto mediante sumas acumuladas de indicadores one-hot. Distribuye los tokens en `buf` (la posición ficticia `E * S` recibe los desbordamientos). Ejecuta los $E$ expertos conjuntamente mediante multiplicaciones matriciales por lotes (`bmm`) y extrae los resultados mediante índices:

<!--en:b4d27d1a-->
::: {.slide title="Distribución vectorizada de tokens, SwiGLU por lotes y extracción mediante índices" only="jax"}

<!--en:c6695647-2-->
[Implementación de MoELayer]{.kicker}

<!--en:ea3ed559-->
`MoELayer.__call__` calcula la posición de cada asignación en la cola del experto mediante sumas acumuladas de indicadores one-hot. Distribuye los tokens en `buf` (`mode='drop'` ignora la posición `E * S`, que queda fuera de los límites). Ejecuta los $E$ expertos en paralelo y extrae los resultados mediante índices (`mode='fill', fill_value=0`):

<!--en:5088346f-->
::: {.slide title="Integración de MoELayer en un TransformerBlock"}

<!--en:c6695647-3-->
[Implementación de MoELayer]{.kicker}

<!--en:a9080f6a-->
::: {.slide title="Causas del enrutamiento desigual: distribución desigual de las entradas y retroalimentación positiva"}

<!--en:cb26526d-->
[Colapso del enrutamiento]{.kicker}

<!--en:fbf5fe9d-->
- **1. Distribución desigual de las entradas ($t = 0$):** El espacio (`' '`) representa el $18.9\%$ de los bytes de WikiText-103, por encima de $\gamma / E = 15.6\%$. Los bytes frecuentes y las representaciones con una media común hacen que los logits iniciales favorezcan a 1-2 expertos.

<!--en:5ab3ab07-->
- **2. Retroalimentación positiva a favor de los expertos más utilizados:** Estos expertos reciben más actualizaciones de gradiente y reducen la pérdida más rápido. El gradiente $\nabla_{\mathbf{W}_r}\mathcal{L}$ aumenta así su probabilidad $p_e(\mathbf{x})$. Los expertos menos utilizados pueden recibir muy pocos tokens para aprender.

<!--en:6c9e9e07-->
::: {.slide title="Solución 1: pérdida auxiliar de equilibrio de carga de Switch"}

<!--en:be4be804-->
[Equilibrio de carga mediante una pérdida auxiliar]{.kicker}

<!--en:2e72ebb6-->
- Switch Transformer (Fedus et al., 2022) añade una penalización auxiliar $\alpha \mathcal{L}_{\text{aux}}$ ($\alpha = 0.01$):
  $$\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e \, \bar{p}_e$$

<!--en:269efbe3-->
- Se aplica la detención del gradiente a $f_e$, mientras que $\bar{p}_e$ es diferenciable. Por eso, la derivada $\partial \mathcal{L}_{\text{aux}} / \partial \bar{p}_e = E f_e$ penaliza más la probabilidad asignada a los expertos sobrecargados ($f_e > 1/E$). Con un enrutamiento uniforme, la pérdida auxiliar vale $\mathcal{L}_{\text{aux}} = 1$.

<!--en:6e564aec-->
::: {.slide title="Solución 2: control dinámico del sesgo del enrutador sin pérdida auxiliar"}

<!--en:10321f9c-->
[Equilibrio de carga sin pérdida auxiliar]{.kicker}

<!--en:89ca26c4-->
- **Controlador de sesgo sin pérdida auxiliar de DeepSeek-V3 (Wang et al., 2024):**
  $$\mathcal{T}_k(\mathbf{x}) = \operatorname{argtop}_k\bigl(\mathbf{p}(\mathbf{x}) + \mathbf{b}\bigr), \qquad b_e \leftarrow b_e + \eta_b \, \mathrm{sign}\!\left(\frac{1}{E} - f_e\right)$$

<!--en:5e3ccfba-->
- Modifica *solo* la selección mediante $\operatorname{argtop}_k$. Los pesos $p_e(\mathbf{x})$ con que se combinan los expertos en $\sum_{e \in \mathcal{T}_k} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ conservan sus valores originales, sin interferencia en el gradiente.

<!--en:d41c67a5-->
::: {.slide title="Comparación de cinco configuraciones de enrutamiento en WikiText-103"}

<!--en:76b1be05-->
[Estudio de ablación del equilibrio de carga]{.kicker}

<!--en:d448e109-->
Se evalúan cinco configuraciones de enrutamiento con un GPT que modela el lenguaje byte a byte, con 2 bloques, 8 expertos y enrutamiento top-1 ($d = 128, \gamma = 1.25$). Se usan $800$ pasos en las configuraciones que se entrenan y dos semillas por configuración:

<!--en:060e7293-->
- **Desequilibrio inicial y tras entrenar sin equilibrar la carga:** Tanto en `initialization` como en `no balancing`, el experto más ocupado recibe $2.4\text{--}3.9\times$ la proporción que le correspondería con un reparto uniforme (el $30\%\text{--}49\%$ de todos los tokens). En ambos casos se descarta el **$20\%\text{--}36\%$** de las asignaciones.

<!--en:acd2e83c-->
- **Ambos métodos corrigen el colapso:** Tanto `auxiliary loss` ($\alpha = 0.01$) como `bias controller` ($\eta_b = 0.01$) mantienen la proporción de tokens del experto más ocupado por debajo de $2\times$ la proporción ideal. Con ambos métodos se descarta, como máximo, un pequeño porcentaje de las asignaciones y la pérdida de validación disminuye aproximadamente **$0.1\text{--}0.25\text{ nats/byte}$**.

<!--en:83d09c9d-->
::: {.slide title="Proporción de tokens por experto según el método de equilibrio de carga"}

<!--en:b9b5f205-->
[Distribución de la carga]{.kicker}

<!--en:f83096b3-->
- **Proporción de tokens por experto, de mayor carga (1) a menor (8):** Con `no balancing` (`C0`), los 3 expertos más ocupados reciben en conjunto cerca del $70\%$ de los tokens y el menos ocupado apenas recibe tokens.

<!--en:1703a36c-->
- **Uso uniforme ($1/8 = 12.5\%$):** Tanto con la pérdida auxiliar de Switch (`C1`) como con el controlador de sesgo sin pérdida auxiliar (`C2`), las proporciones de los 8 expertos quedan cerca de la línea negra horizontal que marca el reparto uniforme del $12.5\%$ por experto.

<!--en:8142aabb-->
::: {.slide title="Comparación con igual número de FLOP por token: MoE de 8 expertos frente a GPT denso"}

<!--en:0be646cb-->
[Diseño de la comparación controlada]{.kicker}

<!--en:46779968-->
¿Supera un modelo con capacidad condicional dispersa a un Transformer denso con **exactamente el mismo número de parámetros activos y de operaciones de punto flotante por token**? Se compara un GPT denso de 2 bloques con un GPT con MoE de 8 expertos y enrutamiento top-1 ($\gamma = 2$) durante $6{,}000$ pasos ($49\text{M}$ bytes):

<!--en:3865b339-->
- **Mismo cómputo por token ($0.43\text{M}$ parámetros activos por token):** En ambos modelos se ejecuta exactamente el mismo número de multiplicaciones de matrices por token en la atención y en la FFN.

<!--en:9ebf95a8-->
- **$5.3\times$ la capacidad de parámetros almacenados del GPT denso:** El modelo con MoE almacena $2.26\text{M}$ parámetros ($8$ redes prealimentadas de expertos por capa en lugar de $1$). El factor de capacidad $\gamma = 2$ evita que las ráfagas iniciales de bytes frecuentes provoquen descartes de asignaciones.

<!--en:1b75025a-->
::: {.slide title="El GPT con MoE acaba por superar al GPT denso con igual número de FLOP por token"}

<!--en:b8b7c7a0-->
[Curvas de aprendizaje con igual número de FLOP por token]{.kicker}

<!--en:e2a002ac-->
- **Desventaja inicial durante el calentamiento (pasos $0\text{--}1{,}500$):** El modelo MoE empieza con una pérdida ligeramente mayor. En cada paso, cada uno de los $8$ expertos recibe aportes al gradiente de solo $\sim 1/8$ de los tokens y su salida se multiplica por $p_e(\mathbf{x}) \approx 1/8$.

<!--en:672714c0-->
- **Cruce de las curvas y mejora de $\sim 0.05\text{-nat}$:** En los primeros $2{,}000$ pasos, los expertos especializados superan a la FFN densa. Con ambas semillas, la pérdida de validación final es **$0.05\text{ nats/byte}$ menor**. La mejora equivale a la que se obtiene al triplicar el número de operaciones de punto flotante de un modelo denso.

<!--en:13d5aabe-->
::: {.slide title="División en expertos de grano fino y uso de expertos compartidos"}

<!--en:e7ab229e-->
[Diseño de los modelos MoE actuales]{.kicker}

<!--en:96680bd3-->
- **1. División en expertos de grano fino (DeepSeekMoE, Dai et al., 2024):** Al dividir los $E = 16$ expertos de anchura completa ($k = 2$) en $m E = 64$ expertos de un cuarto de la anchura original ($m k = 8$), se conservan los recuentos de parámetros almacenados y activos. El número de combinaciones posibles de expertos activos pasa de $\binom{16}{2} = 120$ a $\binom{64}{8} \approx 4.4 \times 10^9$.

<!--en:9777922c-->
- **2. Expertos compartidos siempre activos:** Se reservan $E_{\text{shared}} \ge 1$ expertos que procesan *cada* token y se encargan de las transformaciones sintácticas comunes. Así, los expertos que selecciona el enrutador evitan duplicar ese trabajo.

<!--en:0fb83113-->
::: {.slide title="Configuraciones de expertos en modelos MoE de vanguardia de pesos abiertos"}

<!--en:3ec0f888-->
[Comparación de modelos de vanguardia]{.kicker}

<!--en:d27b198d-->
- **Enrutamiento de grano grueso (Mixtral 8x7B, 2024):** Hay $E = 8$ expertos de anchura completa. El enrutamiento top-$2$ activa los dos de mayor puntuación ($47\text{B}$ parámetros totales / $13\text{B}$ activos, una relación de $3.6\times$ entre la capacidad almacenada y la activa).

<!--en:a603e28f-->
- **Expertos de grano fino (Qwen3, DeepSeek-V3, gpt-oss):** Con $128\text{--}256$ expertos de menor anchura ($w/d \in [0.29, 1.0]$) y enrutamiento top-$4$ o top-$8$, **la capacidad almacenada equivale a $11\times\text{--}23\times$ la capacidad activa**. DeepSeek-V3 añade un experto compartido.

<!--en:ea4ae731-->
::: {.slide title="Repaso de conceptos: capacidad, pérdida y presupuesto de datos en modelos MoE"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:7c4e6378-->
Hacer los tres cálculos siguientes sobre el diseño de modelos MoE:

<!--en:0dbfb6ae-->
1. **Fracción de parámetros activos de los expertos:** Una capa tiene $E = 64$ expertos de anchura $w$, de los que el enrutador activa $k = 6$ por token. Además, incluye $E_{\text{shared}} = 2$ expertos compartidos siempre activos de la misma anchura $w$. ¿Qué fracción de los parámetros de todos los expertos de la capa se utiliza para procesar un solo token?

<!--en:01eade3f-->
2. **Cálculo de la pérdida auxiliar de Switch:** En una capa de $4$ expertos ($E = 4$), el experto 1 recibe el $50\%$ de las asignaciones de un minilote ($f_1 = \bar{p}_1 = 1/2$) y cada uno de los expertos 2, 3 y 4 recibe $1/6$ de ellas ($f_e = \bar{p}_e = 1/6$). ¿Cuánto vale $\mathcal{L}_{\text{aux}} = E \sum_{e=1}^4 f_e \bar{p}_e$?

<!--en:76c26a90-->
3. **Bytes de entrenamiento por experto:** En el entrenamiento de $6{,}000$ pasos con WikiText-103 ($64 \times 128 = 8{,}192$ bytes por paso), ¿cuántos bytes de entrenamiento pasan por la FFN densa y cuántos por cada experto de una capa MoE con 8 expertos, enrutamiento top-1 y carga equilibrada?

<!--en:557b98b6-->
**Respuestas:**

<!--en:0d4880a8-->
1. **$(k + E_{\text{shared}}) / (E + E_{\text{shared}}) = (6 + 2) / (64 + 2) = 8 / 66 \approx \mathbf{12.1\%}$** (además, se usa la pequeña matriz del enrutador, de $d \times 64$).

<!--en:8f149bd5-->
2. **$\mathcal{L}_{\text{aux}} = 4 \times \bigl(\frac{1}{2}\cdot\frac{1}{2} + 3 \cdot \frac{1}{6}\cdot\frac{1}{6}\bigr) = 4 \times \bigl(\frac{1}{4} + \frac{1}{12}\bigr) = 4 \times \frac{1}{3} \approx \mathbf{1.333}$** (por encima del mínimo de $1.000$ que se alcanza con un reparto uniforme).

<!--en:8e804441-->
3. Por la FFN densa pasan **$6{,}000 \times 8{,}192 \approx \mathbf{49.2\text{M}\text{ bytes}}$**, mientras que con el enrutamiento top-1 cada experto recibe solo $49.2\text{M} / 8 \approx \mathbf{6.1\text{M}\text{ bytes}}$. Esto explica por qué los modelos MoE se sobreajustan rápidamente con conjuntos de datos muy pequeños y necesitan grandes corpus de preentrenamiento.

<!--en:98a07d21-->
::: {.slide title="Resumen: Transformers con mezcla dispersa de expertos"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:b3f25dfb-->
- **Cómputo condicional con enrutamiento top-$k$:** La suma $\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ desacopla la capacidad almacenada $N_{\text{total}}$ del costo en operaciones de punto flotante por token, que depende del número de parámetros activos $N_{\text{active}}$.

<!--en:c795ea8c-->
- **Búferes estáticos y equilibrio de carga:** Se usan búferes de capacidad fija $S = \lceil \gamma n k / E \rceil$ y se equilibra la carga con la pérdida auxiliar de Switch o con el control dinámico del sesgo $b_e$ sin pérdida auxiliar.

<!--en:b0be0b78-->
- **Expertos de grano fino:** Los modelos MoE de vanguardia subdividen los expertos y aumentan el número de expertos activos por token ($E \to mE, k \to mk$). DeepSeek-V3 añade un experto compartido.
