<!--en:74dd50bf-->
# Modelos selectivos de espacio de estados

<!--en:71a1a449-->
La capa S4D de la :numref:`sec_ssm` trata por igual a todos los tokens con retardo $k$. Una entrada de hace $k$ pasos contribuye a la salida actual con el mismo peso de convolución $K_k$, tanto si era el sustantivo clave de un párrafo como si era una coma. El lenguaje natural exige una *selección basada en el contenido* (en inglés, content-based selection). La mayoría de los tokens se pueden descartar enseguida. Sin embargo, unos pocos son decisivos y aparecen en posiciones que varían de una oración a otra. Hay que escribirlos en la memoria con un peso alto y conservarlos durante cientos de pasos. ¿Puede un modelo de espacio de estados (en inglés, state space model, SSM) decidir, token por token, qué conservar y durante cuánto tiempo?

<!--en:3df61953-->
Dos modelos de secciones anteriores aportan cada uno la mitad de la respuesta:

<!--en:d6694381-->
- `MinGRU` (véase la :numref:`sec_linear-recurrence`) calcula la puerta de decaimiento (en inglés, decay gate) a partir del token de entrada actual. Según el token, puede conservar la información del estado anterior o sobrescribirla con información nueva. La semivida inicial de las puertas es de un paso y cada canal solo almacena un estado escalar.

<!--en:f8e4f3e1-->
- `S4D` (véase la :numref:`sec_ssm`) parte de semividas que van de $1$ a $\sim 700$ pasos entre los $N$ estados de cada canal, pero su dinámica es invariante en el tiempo.

<!--en:c765368b-->
Los modelos *selectivos* de espacio de estados que :citet:`Gu.Dao.2023` introdujeron con la arquitectura Mamba combinan ambas ideas. El tamaño de paso $\Delta_t$ del SSM discretizado, el vector de escritura $\mathbf{B}_t$ y el vector de lectura $\mathbf{C}_t$ pasan a depender de la entrada actual $\mathbf{x}_t$. Cuando $\Delta_t \to 0$, el estado se mantiene fijo y se ignora un token de relleno sin información. Con un valor grande de $\Delta_t$, se escribe un token relevante y se atenúa el contenido anterior del estado. Como la dinámica varía de un paso a otro, ya no se puede usar la convolución mediante la transformada rápida de Fourier (FFT). Aun así, el barrido asociativo paralelo de la :numref:`sec_linear-recurrence` permite entrenar la capa en $O(\log_2 T)$ rondas. A continuación comparamos `S4D` y `MinGRU` en la tarea de copia selectiva (en inglés, selective copying). Demostramos que un SSM selectivo de un solo estado equivale matemáticamente a una puerta de `MinGRU`. Implementamos `SelectiveSSM` y `Mamba` con un barrido adjunto personalizado que ahorra memoria en la pasada hacia atrás (`adjoint_scan`). Por último, examinamos cómo una capa Mamba entrenada incorpora información al estado y la evaluamos en el modelado del lenguaje byte a byte en WikiText-103.

<!--en:f8143667-->
## Copia selectiva

<!--en:7291086b-->
El benchmark sintético de *copia selectiva* de :citet:`Gu.Dao.2023` permite estudiar por separado la retención que depende del contenido (véase la :numref:`fig_selective_copy`). En nuestro experimento, partimos de $1{,}024$ posiciones ocupadas por tokens de relleno (`0`). Colocamos $4$ símbolos marcados, elegidos con igual probabilidad entre los tokens `2..9`, en posiciones *aleatorias* de ese tramo. Al final añadimos $4$ tokens de consulta (`1`). Al recibir el $j$-ésimo token de consulta, el modelo debe devolver el $j$-ésimo símbolo marcado en el orden de aparición (la exactitud esperada al adivinar al azar es $1/8 = 0.125$). Como las posiciones de los símbolos varían al azar de una secuencia a otra, cualquier filtro invariante en el tiempo que pondere las entradas solo por su retardo $T - s$ falla en esta tarea.

<!--en:07424092-->
![Tarea de copia selectiva. Entre los tokens de relleno (en gris) aparecen unos pocos símbolos marcados (en color) cuyas posiciones cambian de una secuencia a otra. Al recibir los tokens de consulta, el modelo debe devolver los símbolos en orden.](../img/mdl-modernrnn-selective-copy.svg)

<!--en:6f064d9f-->
Para evaluar los modelos en la tarea de copia selectiva, `train_copy` entrena una red durante 1500 pasos con Adam (`lr=3e-3`, tamaño del lote de 64) mediante `d2l.train_queries`. Luego mide la exactitud de las respuestas a las consultas en 1024 secuencias de prueba nuevas:

<!--en:dd4944da-->
La función auxiliar `copy_runs` realiza `num_runs=2` ejecuciones de entrenamiento de una misma arquitectura con semillas independientes. Muestra el número de parámetros y la exactitud de prueba de cada ejecución y devuelve los modelos entrenados:

<!--en:24462ae2-->
Primero comparamos modelos `d2l.SeqLM` de dos bloques y anchura $d = 48$. Como mezclador de secuencias usamos `d2l.S4D`, que es invariante en el tiempo, o `d2l.MinGRU`, que selecciona según la entrada:

<!--en:ecb89d7b-->
Como preveíamos, la exactitud de `S4D`, invariante en el tiempo, se mantiene cerca de la que se obtiene al adivinar al azar ($\le 0.20$). En cambio, `minGRU` selecciona según la entrada y alcanza una exactitud de entre $0.75$ y $0.95$ aproximadamente, según la ejecución. ¿Por qué funciona aquí `minGRU` si la semivida inicial de sus puertas es de un solo paso? Con esa inicialización, el modelo falló en la tarea de recuerdo diferido con un retardo fijo de 1000 pasos de la :numref:`sec_ssm`. En la copia selectiva, algunos símbolos marcados aparecen cerca de las consultas. Esto proporciona gradientes de corto alcance con los que las puertas aprenden poco a poco a conservar los símbolos durante tramos de relleno cada vez más largos (ejercicio :exref:`ex_mamba-short-memories`).

<!--en:c7b30ca8-->
## Dinámica selectiva

<!--en:13ac8514-->
### Tamaños de paso dependientes de la entrada

<!--en:d15b8501-->
Construimos el SSM selectivo en dos pasos. Consideremos primero un solo canal con un único estado ($N = 1$) y una tasa de decaimiento $\lambda = -1$. Con retención de orden cero (en inglés, zero-order hold, ZOH), como vimos en la :numref:`subsec_zoh`, la actualización es $h_t = e^{-\Delta} h_{t-1} + (1 - e^{-\Delta}) x_t$. Ahora hacemos que $\Delta$ dependa de la entrada: calculamos $\Delta_t = \textrm{softplus}(s_t) = \log(1 + e^{s_t}) > 0$ a partir de una proyección lineal $s_t = \mathbf{w}^\top \mathbf{x}_t + b$ del token actual. Al tomar la exponencial de $-\Delta_t$, obtenemos esta identidad algebraica exacta:

<!--en:1e1018f9-->
Si fijamos $z_t = \sigma(-s_t)$, la actualización con retención de orden cero (ZOH) toma la forma $h_t = z_t h_{t-1} + (1 - z_t) x_t$. Es la misma combinación convexa que usa `MinGRU` (véanse la :numref:`subsec_mingru` y el teorema 1 de :citet:`Gu.Dao.2023`). Cuando un token de relleno produce $s_t = -4.6$, obtenemos $\Delta_t \approx 0.01$ y $z_t = 0.99$. Así se conserva el $99\%$ del estado, con una semivida de 69 pasos. Cuando un símbolo marcado produce $s_t = 2$, obtenemos $\Delta_t \approx 2.1$ y $z_t \approx 0.12$, de modo que el nuevo símbolo reemplaza la mayor parte del estado anterior. Parametrizar la puerta mediante $\Delta_t = \textrm{softplus}(s_t)$ también permite aplicar directamente la inicialización con múltiples escalas temporales de S4D. Basta con elegir el sesgo $b$ de modo que $\textrm{softplus}(b) \in [0.001, 0.1]$ para que la semivida inicial de la puerta esté entre $7$ y $693$ pasos. Un solo tamaño de paso por canal $\Delta_{t,c}$ puede controlar a la vez $N$ estados con tasas de decaimiento distintas $\lambda_1, \ldots, \lambda_N$.

<!--en:b5f04c69-->
### Vectores de escritura y lectura

<!--en:3bac1b6d-->
Asignemos ahora a cada uno de los $H$ canales de la capa ($H = 2d$ en Mamba) un vector de estado de dimensión $N$, $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$. Inicializamos las tasas de decaimiento $\boldsymbol{\lambda} = (\lambda_1, \ldots, \lambda_N)^\top$ en $(-1, \ldots, -N)^\top$. A partir de la entrada actual de dimensión $H$, $\mathbf{x}_t$, la capa calcula los tamaños de paso por canal $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$ y dos direcciones comunes a todos los canales, una de escritura $\mathbf{B}_t \in \mathbb{R}^N$ y otra de lectura $\mathbf{C}_t \in \mathbb{R}^N$:

<!--en:6dcae741-->
A continuación, cada canal $c \in \{1, \ldots, H\}$ actualiza sus $N$ estados y obtiene su salida mediante estas ecuaciones:

<!--en:e9179c3d-->
![Un paso del SSM selectivo. A partir de la entrada $\mathbf{x}_t$ de $H$ canales, tres proyecciones calculan los tamaños de paso $\boldsymbol{\Delta}_t$ (uno por canal), el vector de escritura $\mathbf{B}_t$ y el vector de lectura $\mathbf{C}_t$ (ambos de longitud $N$). La fila $c$ del estado de $H \times N$ se multiplica por el factor de decaimiento $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ y recibe la contribución $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$. Para obtener la salida $y_{t,c}$, se lee esa fila con $\mathbf{C}_t$ y se suma el término de conexión directa $D_c\, x_{t,c}$.](../img/mdl-modernrnn-selective-ssm.svg)

<!--en:5947f02d-->
La :numref:`fig_selective_ssm` muestra dónde actúan las tres proyecciones. El vector $\boldsymbol{\Delta}_t$ determina la escala de cada fila del estado, una por canal. Los vectores $\mathbf{B}_t$ y $\mathbf{C}_t$ actúan a lo largo de las columnas y son comunes a todos los canales. Siguiendo a :citet:`Gu.Dao.2023`, en la :eqref:`eq_selective_ssm` conservamos el factor de decaimiento exacto de la retención de orden cero, $e^{\Delta_{t,c}\boldsymbol{\lambda}}$. Aproximamos el peso de entrada de esa discretización, $(e^{\Delta\lambda} - 1)/\lambda$, mediante el peso de Euler de primer orden $\Delta_{t,c}$. La aproximación es precisa cuando $\Delta|\lambda| \ll 1$. Con valores grandes de $\Delta_{t,c}$, permite que el peso de escritura supere $1/|\lambda|$ (véase el ejercicio :exref:`ex_mamba-approximate-write`). La tabla resume las formas de todas las magnitudes de la :eqref:`eq_selective_ssm`:

<!--en:46679d73-->
| Magnitud | Forma | Se calcula a partir de |

<!--en:2e3f1cfe-->
| entrada $\mathbf{x}_t$ | $H$ | la entrada de la capa en el paso $t$ |

<!--en:835819c6-->
| tamaños de paso $\boldsymbol{\Delta}_t$ | $H$, uno por canal | $\mathbf{x}_t$, mediante una proyección de rango $R$ con la matriz factorizada $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ |

<!--en:5eddf2e4-->
| vectores de escritura y lectura $\mathbf{B}_t$, $\mathbf{C}_t$ | $N$ cada uno, comunes a todos los canales | $\mathbf{x}_t$, mediante $\mathbf{W}_B, \mathbf{W}_C \in \mathbb{R}^{N \times H}$ |

<!--en:10a71d35-->
| tasas de decaimiento $\boldsymbol{\lambda}$ | $N$ por canal | parámetros que se inicializan en $-1, \ldots, -N$ y se aprenden durante el entrenamiento |

<!--en:f54727a9-->
| estado $\mathbf{h}_t^{(1)}, \ldots, \mathbf{h}_t^{(H)}$ | $H \times N$ | la recurrencia de la :eqref:`eq_selective_ssm` |

<!--en:0a63a890-->
| salida $\mathbf{y}_t$ | $H$ | lectura con $\mathbf{C}_t$ más el término de conexión directa $D_c x_{t,c}$ |

<!--en:11df5dd5-->
## La capa Mamba

<!--en:7838f754-->
### Proyecciones, convolución y puerta

<!--en:dd8885ff-->
El bloque `Mamba` :cite:`Gu.Dao.2023` integra el SSM selectivo en una arquitectura con proyecciones que mezclan los canales, una convolución causal por canal de anchura 4 y una puerta de salida multiplicativa de tipo SwiGLU (véase la :numref:`fig_mamba_block`):

<!--en:11710b31-->
1. Una proyección de entrada $\mathbf{W}_\textrm{in}$ expande la entrada de dimensión $d$ en dos ramas, cada una de anchura $H = 2d$.

<!--en:68104803-->
2. La primera rama pasa por una convolución causal por canal de anchura 4 y una activación SiLU antes de llegar al SSM selectivo. Así, $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ dependen de una ventana local de 4 tokens en vez de un único token aislado.

<!--en:9b3c8a18-->
3. Multiplicamos la salida del SSM elemento a elemento por la salida de la activación SiLU de la segunda rama y proyectamos el resultado a la anchura original $d$ mediante $\mathbf{W}_\textrm{out}$.

<!--en:fde4c352-->
4. Para reducir el número de parámetros, factorizamos $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ mediante un cuello de botella de rango $R = \lceil d / 16 \rceil$.

<!--en:ce92a697-->
![La capa Mamba. La entrada se proyecta en dos ramas de anchura $H = 2d$ cada una. La primera pasa por una convolución causal corta, una activación SiLU y el SSM selectivo. El SSM calcula los tamaños de paso y los vectores de escritura y lectura a partir de su entrada. La segunda rama pasa por una activación SiLU y actúa como puerta sobre el resultado de la primera. Una proyección final recupera la anchura $d$.](../img/mdl-modernrnn-mamba-block.svg)

<!--en:7f9cb1aa-->
### Entrenamiento mediante un barrido

<!--en:b56096ab-->
Como la :eqref:`eq_selective_ssm` sigue siendo una recurrencia afín $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ sobre un estado de $H \times N$ elementos en cada paso, `d2l.linear_scan` calcula los $T$ estados en paralelo. Sin embargo, ampliar el estado a $H \times N$ valores por token multiplica por $2N$ la memoria de activaciones. Si aplicamos la diferenciación automática directamente a las $\lceil \log_2 T \rceil$ rondas de un barrido por duplicación, se guardan $\sim 2\lceil \log_2 T \rceil$ tensores de forma $(B, T, H, N)$. Esto supone $\sim 2\textrm{ GB}$ por capa en nuestro pequeño modelo de copia y cientos de gigabytes a la escala de los LLM.

<!--en:75fe9810-->
Podemos evitar guardar los resultados de las rondas intermedias del barrido porque el gradiente de la pérdida respecto al estado, $\mathbf{g}_t = \partial \ell / \partial \mathbf{h}_t$, satisface durante la retropropagación la siguiente recurrencia afín en sentido temporal inverso:

<!--en:ba632191-->
con gradientes respecto a los parámetros $\partial \ell / \partial \mathbf{b}_t = \mathbf{g}_t$ y $\partial \ell / \partial \mathbf{a}_t = \mathbf{g}_t \odot \mathbf{h}_{t-1}$. Por tanto, para la pasada hacia atrás basta con llamar por segunda vez a `linear_scan` y recorrer la secuencia desde el final. Solo se necesitan los factores de decaimiento $\mathbf{a}$ y los estados $\mathbf{h}$ de la pasada hacia adelante (dos tensores en lugar de $\sim 20$). El kernel CUDA fusionado de Mamba reduce aún más el uso de memoria al mantener $\mathbf{h}$ en la SRAM del chip y volver a calcularlo durante la pasada hacia atrás, como se explica en la :numref:`sec_memory_precision`. Implementemos `adjoint_scan` con una pasada hacia atrás personalizada y comparemos los resultados con los de la diferenciación automática estándar.

<!--en:887f27cc-->
Con secuencias aleatorias de longitud $T = 100$, comprobamos que los gradientes de `adjoint_scan` coinciden, dentro de la precisión de float32, con los que se obtienen al aplicar la diferenciación automática estándar a `d2l.linear_scan`:

<!--en:d4f06fae-->
El gradiente del barrido personalizado en sentido temporal inverso coincide con el de la diferenciación automática con una discrepancia del orden de $\sim 10^{-6}$.

<!--en:869d223f-->
### Implementación

<!--en:70333e7b-->
`SelectiveSSM` implementa la :eqref:`eq_selective_ssm` e inicializa `dt_bias` de modo que $\textrm{softplus}(\textrm{dt\_bias})$ siga una distribución uniforme en escala logarítmica en el intervalo $[\textrm{dt\_min}, \textrm{dt\_max}] = [0.001, 0.1]$. Al pasar `selective=False`, se sustituyen $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ por constantes que se aprenden para cada canal. Así se obtiene una variante de control con dinámica lineal e invariante en el tiempo (LTI) dentro del mismo bloque Mamba.

<!--en:4ffe2f84-->
A continuación añadimos `log_coefficients` para calcular, en cada paso, los logaritmos de los factores de decaimiento $\Delta_{t,c}\boldsymbol{\lambda}$ y los términos de escritura $\Delta_{t,c} u_{t,c}\mathbf{B}_t$. Ambos tensores tienen forma `(batch_size, T, H, N)`. Añadimos también la pasada hacia adelante de la capa, que ejecuta `adjoint_scan` y contrae los tensores de estado con $\mathbf{C}_t$:

<!--en:0ec0e493-->
El módulo `Mamba` integra `SelectiveSSM` en la arquitectura de dos ramas de la :numref:`fig_mamba_block`. Primero amplía la anchura de $d$ a $2H = 4d$ mediante `W_in`. En la rama del SSM aplica la convolución causal por canal `conv` y la activación SiLU. Después modula la salida de esa rama con la puerta `silu(Z)` y la proyecta a la anchura original mediante `W_out`:

<!--en:4134d059-->
## Modelos Mamba entrenados

<!--en:6b8f7e8a-->
### Copia selectiva con Mamba

<!--en:9d5b5988-->
Entrenamos ahora `Mamba` ($N = 4$ estados por canal) y la variante de ablación `Mamba, not selective` en la tarea de copia selectiva. En esta variante, `selective=False` desactiva la selección y conserva exactamente las mismas proyecciones, la convolución de anchura 4 y la puerta SiLU:

<!--en:2a4d0b44-->
`Mamba` copia casi todos los símbolos. Su exactitud es del $95\%$ o más y suele acercarse al $100\%$, por encima de la de `minGRU`. En el modelo de control sin selección, la exactitud cae más de $30$ puntos porcentuales y varía mucho de una ejecución a otra, en consonancia con los resultados del estudio de ablación de :citet:`Gu.Dao.2023`. Ambos modelos tienen las mismas proyecciones, la misma convolución y la misma puerta, de modo que la diferencia se debe exclusivamente a la selección. En el ejercicio :exref:`ex_mamba-longer-sequences` se comprueba si, sin volver a entrenarlo, el modelo extrapola a secuencias de $4{,}096$ posiciones antes de las consultas.

<!--en:d256100e-->
### Contribuciones al estado

<!--en:26e52489-->
Para ver *cómo* `Mamba` retiene los cuatro símbolos marcados e ignora los tokens de relleno, descomponemos el estado final en el primer token de consulta en las contribuciones de cada posición $s \le T$. En el desarrollo de la recurrencia $\mathbf{h}_T = \sum_{s=1}^T (\prod_{r=s+1}^T \mathbf{a}_r) \odot \mathbf{b}_s$, calculamos la norma euclidiana del término de la posición $s$ tras el decaimiento. Esta norma, $\|\exp(\sum_{r=s+1}^T \log \mathbf{a}_r) \odot \mathbf{b}_s\|_2$, mide cuánto de lo que se escribió en la posición $s$ permanece en el estado en el paso $T$.

<!--en:6d8bc512-->
Al añadir `log_coefficients` a `d2l.S4D`, obtenemos los logaritmos de los factores de decaimiento y los términos de escritura de cada paso en el mismo formato `(batch_size, T, d, N)` que usa `SelectiveSSM`:

<!--en:ca84bbf6-->
¿Cuál de las dos capas conviene examinar? Como el entrenamiento no impone en qué capa se hace la selección, examinamos ambas. La función `layer_contributions` ejecuta los bloques que preceden a la capa que queremos estudiar. De esa capa extrae los logaritmos de los factores de decaimiento y los términos de escritura para una secuencia de prueba `X` que llega hasta el primer token de consulta inclusive (`X[:, :-3]`). Con esos valores evalúa `state_contributions`. Aplicamos la función a las dos capas de `S4D` y a las dos capas del modelo obtenido en cada una de las dos ejecuciones de entrenamiento de `Mamba`:

<!--en:6a43e6bd-->
Como la convolución causal de anchura 4 extiende el efecto de cada símbolo marcado a un máximo de 4 posiciones consecutivas, `symbol_windows` reúne las ventanas de 4 posiciones que comienzan en los símbolos. En conjunto, estas ventanas ocupan $\le 1.6\%$ de la secuencia. Para cada capa imprimimos la proporción de la contribución total al estado final que procede de esas ventanas. A continuación, para cada modelo elegimos la capa con la proporción más alta y representamos la contribución de cada una de las $1{,}025$ posiciones:

<!--en:dd011d86-->
Esa proporción depende de dónde caigan los símbolos en la secuencia concreta. Como medida local usamos el *cociente de pico* (en inglés, spike ratio). Dividimos la contribución máxima en la ventana de 4 pasos de un símbolo por la contribución del token de relleno inmediatamente anterior al símbolo. De nuevo, calculamos la mediana de este cociente en ambas capas a partir de los símbolos de 64 secuencias de prueba nuevas:

<!--en:cb5123e9-->
En el perfil de `S4D`, la contribución aumenta gradualmente hacia el final de la secuencia, donde se encuentran los tokens más recientes. Las ventanas de los símbolos solo aportan un pequeño porcentaje del estado, apenas superior al porcentaje de posiciones que ocupan. Un símbolo sí destaca respecto al token de relleno anterior, por un factor de unas pocas decenas como máximo. Esto ocurre porque un filtro fijo puede responder con más intensidad a un token que a otro. Sin embargo, el filtro no puede retener ese símbolo durante más tiempo. En una capa de `Mamba` que selecciona, la contribución de los símbolos supera la de los tokens de relleno vecinos por un factor que va de varios cientos a decenas de miles. Las cuatro ventanas aportan gran parte del estado de esa capa, a menudo la mayor parte. Durante el entrenamiento no se fija de antemano qué capa selecciona. En algunas ejecuciones seleccionan ambas. En otras solo selecciona una, que puede ser cualquiera de las dos. En ese caso, el cociente de pico de la otra no supera el de `S4D`. Por eso las tablas presentan ambas capas y el gráfico muestra la más selectiva.

<!--en:b5f6e63a-->
¿Cómo produce una capa un pico así? Cabe pensar que da un paso grande con cada símbolo para escribirlo y borrar la contribución de los tokens de relleno anteriores. Los tamaños de paso de los modelos entrenados indican otra cosa. Si promediamos sobre los $H = 96$ canales, el paso ante un símbolo no suele ser mayor que ante un token de relleno. En la selección intervienen muy pocos canales. Cada símbolo se conserva en dos o tres de ellos. Ante los tokens de relleno, estos canales dan pasos $\Delta_{t,c}$ de unos $10^{-5}$. Apenas hay decaimiento ni escritura, por lo que el estado permanece prácticamente fijo. Ante el símbolo, esos mismos canales dan pasos de entre $0.1$ y $1.5$, aproximadamente. Como el término de escritura $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$ es proporcional al paso, el símbolo se incorpora con fuerza al estado. Ese paso también atenúa ligeramente el contenido anterior del canal. El borrado parcial de la contribución del relleno previo apenas explica el pico. El pico se debe principalmente a una escritura intensa en unos pocos canales cuyo estado se había mantenido casi fijo.

<!--en:adb5ad39-->
### Modelado del lenguaje

<!--en:986607fd-->
Por último, comparamos `Mamba`, `minGRU` y `attention` en el benchmark de modelado del lenguaje byte a byte en WikiText-103 (`d2l.SeqLM`, 4 bloques de anchura $d = 256$, ventanas de 128 bytes y 1000 pasos). Primero cargamos el flujo de datos de `WikiText103` en ventanas de 128 bytes:

<!--en:ac9e82df-->
A continuación, definimos `text_model(mixer, d)` y configuramos en `arms` las cuatro variantes del experimento. Una de ellas, `minGRU, d=309` ($3.99\textrm{M}$ parámetros), tiene el mismo número de parámetros que `Mamba` con sus canales expandidos:

<!--en:6d9eadb8-->
Con `d2l.text_table` entrenamos cada arquitectura con dos semillas distintas, durante $1{,}000$ pasos por semilla. La tabla muestra la pérdida de validación por intervalos de posiciones dentro de la ventana y la latencia por paso:

<!--en:72084a19-->
`Mamba` alcanza una pérdida de $1.30$ nats por byte. Así iguala a la `LSTM` y la `GRU` completas de la :numref:`subsec_deep-rnn` y se entrena mediante un barrido paralelo. Su pérdida es menor que la de `minGRU` de igual anchura en $0.05$ nats por byte y que la de `minGRU, d=309` de igual número de parámetros en $0.03$ nats por byte. Por cada token, el barrido de `Mamba` procesa un estado de $H \times N = 512 \times 16 = 8{,}192$ valores ($32\times$ el tamaño del estado de `minGRU`, que contiene 256 valores). Por eso, sin fusión de operaciones, cada paso de entrenamiento tarda entre $2\times$ y $4\times$ lo que tarda con `minGRU`. Durante la inferencia, ese estado de $32d$ valores, junto con los $6d$ valores del búfer de la convolución de anchura 4, ocupa tanta memoria como la caché KV de solo 19 tokens de atención multicabeza. Podemos interpretar el estado de $H \times N$ de Mamba como una memoria matricial $\mathbf{S}_t$. Cada actualización incorpora el producto exterior $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ y la memoria se consulta con $\mathbf{C}_t$. Esta interpretación conduce directamente a las recurrencias con estado matricial y al entrenamiento por segmentos mediante productos de matrices de la :numref:`sec_matrix-state`.

<!--en:30ac03ff-->
## Resumen

<!--en:f723656f-->
Los modelos de espacio de estados invariantes en el tiempo ponderan las entradas anteriores solo en función del retardo y fallan en tareas que exigen seleccionar por contenido, como la copia selectiva. A partir de cada token de entrada, los modelos selectivos de espacio de estados calculan los tamaños de paso por canal $\boldsymbol{\Delta}_t = \textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ y los vectores de escritura y lectura $\mathbf{B}_t, \mathbf{C}_t$ comunes a todos los canales. Con un solo estado ($N = 1$), la identidad $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ da la puerta de actualización de `MinGRU`. En `Mamba`, las tasas de decaimiento de los $N$ estados se inicializan en $-1, \ldots, -N$ y los sesgos se eligen para que los tamaños de paso $\Delta$ sigan inicialmente una distribución uniforme en escala logarítmica. Así, el modelo combina la selección basada en el contenido con una memoria que opera en varias escalas temporales. Al diferenciar el barrido paralelo mediante un barrido en sentido temporal inverso (`adjoint_scan`), evitamos almacenar los resultados de las $O(\log_2 T)$ rondas intermedias de duplicación. En la copia selectiva, `Mamba` alcanza una exactitud del $95\%$ o más. Al desactivar la selectividad, la exactitud cae en $>30$ puntos porcentuales. Unos pocos canales explican el resultado: mantienen fijo su estado ante los tokens de relleno y escriben cada símbolo con un tamaño de paso grande. En el modelado byte a byte de WikiText-103, el modelo iguala a la LSTM y la GRU completas. Su pérdida es $0.03$ nats por byte menor que la de una `MinGRU` de igual número de parámetros.

<!--en:2294243a-->
## Ejercicios

<!--en:a04cb1a8-->
1. **Escritura aproximada.** Mamba conserva el factor de decaimiento $e^{\Delta\lambda}$ de la retención de orden cero, pero escribe con el peso $\Delta$ en lugar de $(e^{\Delta\lambda} - 1)/\lambda$.
   :exlabel:`ex_mamba-approximate-write`
    1. Para $\lambda = -1$, determine el umbral de $\Delta$ por debajo del cual los dos pesos difieren en menos del 10 %.
    1. Considere un solo estado con $\lambda = -1$, vector de escritura igual a 1 y peso de escritura exacto. Demuestre que, si el estado parte de cero, permanece en el menor intervalo que contiene el cero y todas las entradas recibidas hasta ese paso. Encuentre una secuencia de entradas en $[-1,
       1]$ para la que el estado con peso $\Delta$ salga de ese intervalo. ¿Qué mantiene acotados los valores del estado en un modelo Mamba entrenado?

<!--en:bc69a30c-->
1. **Memoria del barrido.** Considere una capa Mamba con $H$ canales y $N$ estados, un minilote de $B$ secuencias de longitud $T$ y números de 32 bits. Cuente cuántos bytes se guardan para la retropropagación del barrido en cada caso: (a) al retropropagar por las rondas del barrido por duplicación, (b) con el barrido adjunto y (c) con un kernel que solo guarda las entradas de la capa y vuelve a calcular los estados. Evalúe los tres casos para $H = 4096$, $N = 16$, $B = 8$ y $T =
   8192$ y compare los resultados con la capacidad de memoria de una GPU.

<!--en:690e2632-->
1. [code] **Secuencias más largas.** Evalúe, sin volver a entrenarlo, el modelo Mamba que se entrenó con 1024 posiciones antes de las consultas. Para la evaluación, use secuencias con 2048 y 4096 posiciones antes de las consultas (`num_fillers`).
   :exlabel:`ex_mamba-longer-sequences`
    1. ¿Sigue copiando los símbolos? Compare el resultado con el de la minGRU.
    1. Para cada canal de la capa más selectiva, calcule el factor de decaimiento de su estado más lento tras 1000 tokens de relleno. ¿Cuántos canales pueden retener un símbolo a lo largo de 4096 tokens de relleno?

<!--en:1c64297d-->
1. [code] **¿Qué parte debe ser selectiva?** ●
    1. Entre los dos modelos Mamba de esta sección hay dos variantes intermedias. Una usa tamaños de paso dependientes de la entrada y vectores de escritura y lectura $\mathbf{B}$ y $\mathbf{C}$ fijos. La otra usa tamaños de paso fijos y vectores $\mathbf{B}_t$ y $\mathbf{C}_t$ dependientes de la entrada. Entrene cada variante dos veces. ¿Cuáles resuelven la tarea? Relacione el resultado con los cocientes de pico medidos antes.
    1. En el modelo Mamba entrenado, considere las ventanas analizadas antes, que abarcan cuatro posiciones a partir de cada símbolo. En ambas capas, sustituya los tamaños de paso de esas ventanas por sus respectivas medianas en las posiciones de relleno. Así, ninguna capa podrá escribir los símbolos con un paso grande. ¿Cuánto disminuye la exactitud? Repita el experimento con los tamaños de paso de todas las posiciones fuera de las ventanas sustituidos por sus respectivas medianas dentro de las ventanas. Así, ninguna capa podrá omitir los tokens de relleno. A continuación, intervenga en una sola capa a la vez. ¿Concuerda el resultado con las proporciones del estado final que aportaban las ventanas en cada capa?

<!--en:81b109d3-->
1. [code] **Generación.** Añada un método `step` a `SelectiveSSM` y a `Mamba`. El método debe procesar un token a partir del estado del SSM y de las tres últimas entradas de la convolución. Debe devolver la salida y el nuevo estado. Compruebe que la evaluación paso a paso de una secuencia reproduce las salidas de la pasada hacia adelante. ¿Cuántos números conserva la capa de un token al siguiente?

<!--en:c8772a6f-->
1. [code] **Memorias iniciales cortas.** La minGRU aprendió a copiar aunque, al inicio, sus puertas solo retienen información durante aproximadamente un paso. Ponga a prueba la hipótesis de que las puertas aprenden gracias a los símbolos más cercanos a las consultas.
   :exlabel:`ex_mamba-short-memories`
    1. Registre los valores de las puertas de la minGRU en los tokens de relleno antes y después del entrenamiento. Para el modelo entrenado, registre la exactitud de cada consulta por separado y ordene los resultados por la distancia entre el símbolo y su consulta. ¿Qué símbolos copia mejor?
    1. Entrene el modelo Mamba con tamaños de paso iniciales entre 0.5 y 1 (`dt_min=0.5, dt_max=1.0`), de modo que cada estado parta de una memoria de dos pasos como máximo. ¿Aprende a copiar los símbolos con el presupuesto de entrenamiento disponible? Si es así, represente gráficamente los tamaños de paso de la primera capa en los tokens de relleno antes y después del entrenamiento.
    1. Repita ambas pruebas con 4096 posiciones antes de las consultas. Con esa longitud, es menos frecuente que un símbolo aparezca cerca de una consulta. Inicialice la minGRU como en el experimento de recuerdo a largo plazo de la :numref:`sec_ssm`.

<!--en:5b6bf7a0-->
[Discusiones](https://d2l.discourse.group/t/36782)

<!--en:c42b91b5-->
Modelos selectivos de espacio de estados (Mamba)<br>**copia selectiva · tamaños de paso dependientes de la entrada · dualidad entre softplus y sigmoide · VJP mediante barrido adjunto en sentido inverso · contribuciones al estado**

<!--en:8c4b3d87-->
::: {.slide title="Por qué los SSM invariantes en el tiempo fallan al seleccionar por contenido"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:79883ac6-->
- **Limitación de los núcleos con pesos fijos por retardo:** En §{sec_ssm}, `S4D` pondera cualquier token de hace $k$ pasos con el coeficiente fijo de convolución $K_k$, tanto si representa una entidad clave como si es un token de relleno sin información.

<!--en:73347de6-->
- **En el lenguaje natural, la selección depende del contenido:** Al leer, hay que dar más peso a los sustantivos relevantes al guardarlos en la memoria y conservarlos a lo largo de cláusulas de distinta longitud. Los tokens de relleno intermedios se pueden ignorar.

<!--en:8308fd11-->
- **Por qué ninguna convolución lineal e invariante en el tiempo (LTI) resuelve la copia selectiva:** Si los símbolos que se deben copiar ocupan posiciones aleatorias que cambian de una secuencia a otra, ningún peso fijo por retardo $K_k$ puede coincidir sistemáticamente con esos símbolos.

<!--en:3197f7d5-->
::: {.slide title="Combinación de la selectividad de minGRU con las múltiples escalas temporales de S4D"}

<!--en:ed2509af-->
[Unificación de dos paradigmas]{.kicker}

<!--en:3653a55f-->
- **Qué aporta `MinGRU` (§{sec_linear-recurrence}):** Una puerta $\mathbf{z}_t(\mathbf{x}_t)$ dependiente de la entrada, pero solo $N = 1$ escalar por canal y una semivida inicial de un paso ($\tau_{1/2} = 1$).

<!--en:6dc38fc1-->
- **Qué aporta `S4D` (§{sec_ssm}):** $N = 16$ tasas de decaimiento $-1, \ldots, -16$ por canal. Los tamaños de paso se distribuyen uniformemente en escala logarítmica (semividas de $0.4$ a $693$ pasos entre canales), pero el tamaño de paso $\Delta_c$ de cada canal es fijo en el tiempo.

<!--en:3eed9347-->
- **Qué combina `Mamba` (§{sec_mamba}):** Los parámetros $(\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t)$ dependen del token y actúan sobre un estado de $H \times N$ con múltiples escalas temporales. El entrenamiento utiliza un barrido paralelo y un barrido adjunto.

<!--en:97bc5d37-->
::: {.slide title="Benchmark de copia selectiva con retardos aleatorios de los símbolos"}

<!--en:00ffc4b0-->
[Prueba de estrés con datos sintéticos]{.kicker}

<!--en:0f986767-->
`copy_batch` evalúa la selección basada en el contenido en un horizonte de $1{,}028$ tokens:

<!--en:2393cf88-->
- **Estructura de la secuencia:** En $1{,}024$ posiciones inicialmente ocupadas por tokens de relleno (`0`), se colocan $4$ símbolos marcados (elegidos con igual probabilidad entre los tokens `2..9`) en **posiciones aleatorias**. Al final aparecen $4$ tokens de consulta (`1`) en los pasos $1{,}025 \ldots 1{,}028$.

<!--en:b06ff76c-->
- **Valor objetivo de la predicción:** Al llegar al $j$-ésimo token de consulta, devolver el $j$-ésimo símbolo marcado en el orden de aparición (exactitud al azar $= 1/8 = 0.125$).

<!--en:5ad85082-->
::: {.slide title="Comparación de referencia entre S4D invariante en el tiempo y minGRU selectiva"}

<!--en:d48e8fc2-->
[Resultados de referencia]{.kicker}

<!--en:c6827c56-->
Entrenamiento de `SeqLM` con 2 bloques ($d = 48$) durante $1{,}500$ pasos de Adam ($\text{lr} = 3 \times 10^{-3}$, tamaño del lote de $64$, dos ejecuciones por modelo):

<!--en:498aa7b0-->
- **La exactitud de `S4D` se mantiene cerca del nivel esperado al adivinar al azar ($\le 0.20$):** Con un peso fijo para cada retardo, no se pueden seguir los símbolos cuyas posiciones cambian al azar de una secuencia a otra.

<!--en:d747e48e-->
- **Por qué `minGRU` funciona ($\approx 0.75$-$0.95$) pese a la semivida inicial de 1 paso de sus puertas:** En la tarea de recuerdo diferido con retardo fijo, la espera es de $1{,}000$ pasos (§{sec_ssm}). En la copia selectiva, algunos símbolos marcados aparecen por azar a pocos pasos de las consultas. Los gradientes de corto alcance hacen que las puertas aprendan poco a poco a retener el estado ante los tokens de relleno `0`.

<!--en:8aaa421c-->
::: {.slide title="Dualidad exacta entre los tamaños de paso con softplus y las puertas sigmoides"}

<!--en:55c9f799-->
[Teorema 1 (Gu y Dao, 2023)]{.kicker}

<!--en:1c97577e-->
- **Equivalencia exacta en 1D ($N = 1, \lambda = -1$):** Al discretizar $h'(t) = -h(t) + x(t)$ con tamaño de paso $\Delta_t = \textrm{softplus}(s_t)$, se obtiene $h_t = z_t h_{t-1} + (1 - z_t)x_t$ (`MinGRU`).

<!--en:ee45d29d-->
- **Modulación del reloj:** Los tokens de relleno ($s_t = -4.6 \implies \Delta_t \approx 0.01, z_t \approx 0.99$) dejan el estado casi fijo. Los símbolos marcados ($s_t = +2.0 \implies \Delta_t \approx 2.13, z_t \approx 0.12$) reemplazan la mayor parte del estado anterior.

<!--en:45d00d72-->
::: {.slide title="Dinámica del SSM selectivo: Δt, Bt y Ct por token"}

<!--en:34f219aa-->
[Ecuaciones del SSM selectivo]{.kicker}

<!--en:48b69c47-->
- **Proyecciones dependientes de la entrada:** A partir de $\mathbf{x}_t \in \mathbb{R}^H$, una proyección de rango $R$ determina los tamaños de paso $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$. Otras dos proyecciones calculan los vectores compartidos $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$.

<!--en:0377c6c0-->
- **Factor de escritura de Euler:** Se conserva el factor de decaimiento exacto de la retención de orden cero (ZOH), $e^{\Delta_{t,c}\boldsymbol{\lambda}}$, y se usa el término de escritura de primer orden $\Delta_{t,c} x_{t,c}\mathbf{B}_t$.

<!--en:8cfe9031-->
::: {.slide title="Formas de los tensores y proyección de bajo rango para los tamaños de paso"}

<!--en:b6285020-->
[Detalles de la parametrización]{.kicker}

<!--en:c164efbf-->
Cada tensor de `SelectiveSSM` cumple una función específica en los $H = 2d$ canales que resultan de la expansión y las $N$ dimensiones del estado:

<!--en:94d07df3-->
| Magnitud | Forma | Parametrización o cálculo |

<!--en:0d86ba93-->
| **Entrada de los canales** $\mathbf{x}_t$ | $(H,)$ | Salida de la rama expandida tras una convolución causal con núcleo de anchura 4 y la activación SiLU |

<!--en:646bbaa1-->
| **Tamaños de paso** $\boldsymbol{\Delta}_t$ | $(H,)$ | $\textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ con un cuello de botella de rango $R$ en la factorización de la proyección $\mathbf{W}_\Delta \in \mathbb{R}^{H \times R} \times \mathbb{R}^{R \times H}$, donde $R = \lceil d/16 \rceil$ |

<!--en:e8bcd9a2-->
| **Sesgo inicial** $\mathbf{b}_\Delta$ | $(H,)$ | Se elige de modo que $\textrm{softplus}(\mathbf{b}_\Delta) \in [0.001, 0.1]$ siga una distribución uniforme en escala logarítmica (`dt + log(-expm1(-dt))`) |

<!--en:b8c2ab85-->
| **Escritura y lectura** $\mathbf{B}_t, \mathbf{C}_t$ | $(N,)$ cada vector | Proyecciones lineales $\mathbf{W}_B \mathbf{x}_t$ y $\mathbf{W}_C \mathbf{x}_t$ que comparten los $H$ canales |

<!--en:ef5a1a73-->
| **Tasas de decaimiento** $\boldsymbol{\lambda}$ | $(H, N)$ | $-\exp(\text{log\_neg\_rate})$, con valores iniciales $-1, -2, \ldots, -N$ en cada canal |

<!--en:6789646f-->
| **Estado recurrente** $\mathbf{h}_t$ | $(H, N)$ | Se actualiza con un decaimiento elemento a elemento $e^{\Delta_{t,c}\lambda_{c,n}}$ y una escritura mediante el producto exterior de rango 1 $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ |

<!--en:59c4e371-->
::: {.slide title="Estructura del bloque Mamba completo"}

<!--en:25c78882-->
[Arquitectura del bloque]{.kicker}

<!--en:8a324631-->
1. **Expansión de la entrada ($\mathbf{W}_\textrm{in}$):** Se proyecta la entrada de anchura $d$ en dos ramas $(\mathbf{U}, \mathbf{Z})$, cada una de anchura $H = 2d$.

<!--en:9c5b3585-->
2. **Convolución causal corta:** Una `Conv1d` causal por canal con núcleo de anchura $4$, seguida de $\textrm{SiLU}$, mezcla $4$ tokens consecutivos antes de calcular $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$. Así, la selección tiene en cuenta el contexto local.

<!--en:490d7a79-->
3. **SSM selectivo y puerta de tipo SwiGLU:** Se calcula el producto $\textrm{SSM}(\mathbf{U}) \odot \textrm{SiLU}(\mathbf{Z})$ y se proyecta el resultado a la anchura original $d$ mediante $\mathbf{W}_\textrm{out}$.

<!--en:a776225f-->
::: {.slide title="Aumento drástico de la memoria de activaciones en barridos 4D"}

<!--en:2fc3255e-->
[Cuello de botella del sistema]{.kicker}

<!--en:97b78b22-->
- **Sin atajo mediante la FFT:** Como $\boldsymbol{\Delta}_t$ varía con el tiempo, la convolución lineal e invariante en el tiempo deja de ser aplicable y se necesita un barrido paralelo 4D sobre $(B, T, H, N)$.

<!--en:7681259a-->
- **Expansión del estado (32×, $H = 2d, N = 16$):** La implementación básica de la diferenciación automática almacena $\sim 20$ tensores intermedios de las rondas de duplicación. Esto consume $\sim 2\text{ GB}$ por capa en experimentos pequeños y $\sim 190\text{ GB}$ por capa a escala de los LLM.

<!--en:879dbab0-->
::: {.slide title="Barrido adjunto: diferenciación mediante un barrido en sentido inverso"}

<!--en:30b2cfb2-->
[Retropropagación con bajo consumo de memoria]{.kicker}

<!--en:2966c4d5-->
- **Recurrencia lineal en sentido temporal inverso:** Se calcula $\mathbf{g}_{T:1}$ con una sola llamada a `linear_scan` que recorre la secuencia desde el final.

<!--en:63d58673-->
- **Reducción de la memoria (10×, `adjoint_scan`):** Solo se guardan $2$ tensores $(\mathbf{a}, \mathbf{h})$ frente a los $\sim 20$ tensores intermedios del barrido por duplicación.

<!--en:2e4a6ea6-->
::: {.slide title="Verificación del barrido adjunto con VJP personalizado mediante diferenciación automática"}

<!--en:5a9f82c4-->
[Verificación de los gradientes]{.kicker}

<!--en:859ae12c-->
Se comparan los gradientes $\partial \ell / \partial \mathbf{a}$ y $\partial \ell / \partial \mathbf{b}$ de `adjoint_scan` con los que se obtienen por diferenciación automática estándar de `linear_scan` en un lote de secuencias de longitud $T = 100$:

<!--en:785bef0c-->
Los gradientes del barrido adjunto en sentido temporal inverso coinciden con los de la diferenciación automática dentro de la precisión de `float32` ($\sim 10^{-6}$). El barrido adjunto consume solo una fracción de la memoria de activaciones.

<!--en:9310a8a7-->
::: {.slide title="Copia selectiva: Mamba frente a su variante sin selectividad"}

<!--en:337d8cee-->
[Ablación controlada]{.kicker}

<!--en:86e36aea-->
Se entrenan dos variantes de 2 bloques, `Mamba` ($N = 4$) y `Mamba, not selective` (`selective=False`). Ambas conservan exactamente las mismas proyecciones de entrada y salida, la convolución causal de anchura 4 y la puerta de salida SiLU. En la variante sin selectividad, $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ se fijan como constantes que se aprenden para cada canal:

<!--en:569bfac3-->
**La selectividad es el mecanismo decisivo:** `Mamba` alcanza **una exactitud de $0.95$ o más**, por lo general cercana a $1.00$. Al fijar $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ en el mismo bloque, la caída de exactitud es de **$>30$ puntos porcentuales** y el resultado varía mucho de una semilla a otra.

<!--en:6f6c6828-->
::: {.slide title="Descomposición del estado final por posición del token"}

<!--en:0d7e8d09-->
[Interpretabilidad mecanicista]{.kicker}

<!--en:a7348a4c-->
- **Norma de la contribución retenida por posición:** `state_contributions` mide la norma euclidiana de la contribución de la escritura en la posición $s$ que permanece en el estado final $\mathbf{h}_T$ tras el decaimiento.

<!--en:e093d374-->
- **Ventanas de la convolución de anchura 4:** Cada símbolo marcado influye en las posiciones $\{s, \ldots, s+3\}$. Las cuatro ventanas juntas abarcan $\le 1.6\%$ de los $1{,}025$ tokens.

<!--en:7f0da91b-->
::: {.slide title="Picos de Mamba en los símbolos marcados y predominio de los tokens recientes en S4D"}

<!--en:ac37ff83-->
[Perfil de contribuciones al estado]{.kicker}

<!--en:350b591a-->
Por capa, proporción de la contribución total al estado final que procede de las ventanas de los símbolos ($1.6\%$ de las posiciones). Para la capa más selectiva de cada modelo, contribución de cada una de las $1{,}025$ posiciones:

<!--en:a315ceb3-->
::: {.slide title="Medición de la selección: cociente de pico respecto al token de relleno anterior"}

<!--en:5acea507-->
[Pasos grandes en pocos canales]{.kicker}

<!--en:094e1515-->
El **cociente de pico** se obtiene al dividir la contribución máxima en la ventana de 4 tokens que comienza en cada símbolo por la contribución del token de relleno inmediatamente anterior al símbolo. Para cada una de las dos capas se muestra la mediana de este cociente entre los símbolos de $64$ secuencias de prueba:

<!--en:e7522159-->
- **Amplificación de varios órdenes de magnitud:** En una capa selectiva de `Mamba`, la contribución de los símbolos supera la de los tokens de relleno adyacentes por un factor de **cientos a decenas de miles**. En `S4D`, el factor alcanza como máximo unas pocas decenas. Un filtro fijo puede responder con más intensidad a un token que a otro, pero no puede retenerlo durante más tiempo. En algunas ejecuciones, ambas capas seleccionan los símbolos. En otras, solo una lo hace y puede ser cualquiera de las dos.

<!--en:416bdf3d-->
- **Pocos canales regulan la escritura:** **Dos o tres de los $H = 96$ canales** retienen cada símbolo. Ante los tokens de relleno dan pasos de $\Delta_{t,c} \approx 10^{-5}$. El estado apenas cambia y la contribución de la escritura es mínima. Ante el símbolo dan pasos de $\Delta_{t,c} \approx 0.1$ a $1.5$ y **lo escriben con fuerza** ($\Delta_{t,c} x_{t,c}\mathbf{B}_t$). Ese paso atenúa ligeramente el estado anterior. El pico se debe principalmente a la escritura intensa en los canales cuyo estado se había mantenido casi fijo.

<!--en:403564a1-->
::: {.slide title="Mamba frente a minGRU y la atención en WikiText-103 byte a byte"}

<!--en:a94e4287-->
[Benchmark de modelado del lenguaje]{.kicker}

<!--en:0d92956e-->
En ventanas de 128 bytes de WikiText-103 se comparan modelos de 4 bloques: `Mamba`, `minGRU` y `attention` causal ($d = 256$), además de `minGRU, d=309`, con el mismo número de parámetros que Mamba ($3.99\text{M}$ parámetros):

<!--en:323f8488-->
`Mamba` alcanza una pérdida de **$1.30$ nats por byte**. Iguala así a las LSTM y GRU secuenciales completas de §{sec_lstm} con un entrenamiento mediante barrido paralelo. Frente a `minGRU, d=309`, con el mismo número de parámetros, reduce la pérdida en **$0.03$ nats por byte**.

<!--en:dfd1fd50-->
::: {.slide title="Repaso de conceptos: puertas con softplus, tamaño del estado y barrido adjunto"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:aa6b5a39-->
Responder las tres preguntas siguientes:

<!--en:a6c53d9c-->
1. En un SSM selectivo de 1 estado ($N = 1, \lambda = -1$), ¿qué preactivación $s_t$ del tamaño de paso da un factor de retención discreto $z_t = e^{-\textrm{softplus}(s_t)} = 0.999$ (semivida de $\approx 693$ pasos)?

<!--en:5c336082-->
2. Para una capa `Mamba` con un ancho del modelo de $d = 256$ ($H = 2d = 512$, $N = 16$, convolución causal de anchura 4), ¿cuántos valores se conservan en total por secuencia durante la generación autorregresiva? ¿A cuántos tokens de una caché KV de atención ($2d$ valores por token) equivale esa cantidad?

<!--en:10174a7c-->
3. ¿Por qué `adjoint_scan` reduce la memoria de activaciones del barrido de $O(B T H N \log_2 T)$ a $O(B T H N)$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:eff4cdaf-->
1. Como $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t) = 0.999$, se requiere $-s_t = \log(0.999 / 0.001) = \log 999 \approx 6.91 \implies \mathbf{s_t \approx -6.91}$ ($\Delta_t \approx 0.001$).

<!--en:e716cf2a-->
2. El estado del SSM contiene $H \times N = 512 \times 16 = 8{,}192 = 32d$ números (el equivalente a $16$ tokens en la caché KV). La capa también conserva las últimas $3$ entradas de la convolución, de anchura $H = 2d$ ($3 \times 2d = 6d$ números, equivalentes a $3$ tokens en la caché KV). Para cualquier longitud de secuencia, se guardan en total **$38d = 9{,}728$ números, equivalentes a solo $19$ tokens en la caché KV de atención**.

<!--en:f22b1e91-->
3. La diferenciación automática estándar guarda la salida de cada ronda de duplicación ($\lceil \log_2 T \rceil$ rondas). `adjoint_scan` solo guarda la secuencia de estados $\mathbf{h}$ que devuelve la pasada hacia adelante y los factores de decaimiento $\mathbf{a}$. Con un solo barrido en sentido inverso calcula $\mathbf{g}_t = \mathbf{g}_t^{\text{direct}} + \mathbf{a}_{t+1}\odot \mathbf{g}_{t+1}$.

<!--en:d63c43f8-->
::: {.slide title="Resumen: modelos selectivos de espacio de estados (Mamba)"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:2d580cec-->
| Componente o modelo | Mecanismo matemático | Capacidad principal y resultado empírico |

<!--en:2e27813e-->
| **Identidad entre softplus y la puerta sigmoide** | $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ | Relación entre el tamaño de paso continuo $\Delta_t$ y la puerta de actualización de `MinGRU` $z_t$ |

<!--en:43566dd1-->
| **SSM selectivo (`Mamba`)** | $\mathbf{h}_t^{(c)} = e^{\Delta_{t,c}\boldsymbol{\lambda}} \odot \mathbf{h}_{t-1}^{(c)} + \Delta_{t,c} x_{t,c}\mathbf{B}_t$ | Los parámetros $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ dependen del token y las tasas $\lambda_n = -n$ aportan múltiples escalas temporales |

<!--en:22e64d30-->
| **VJP mediante el barrido adjunto** | $\mathbf{g}_t = \nabla_{\mathbf{h}_t}\ell + \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1}$ | Diferenciación mediante un barrido en sentido temporal inverso. Solo se guardan $2$ tensores en lugar de $\sim 20$ |

<!--en:bd861032-->
| **Copia selectiva** | $4$ símbolos en posiciones aleatorias de un tramo de $1{,}024$ posiciones inicialmente ocupadas por tokens de relleno | `Mamba` alcanza una exactitud de **$0.95$ o más** (`S4D` alcanza $\le 0.20$ y Mamba pierde $>30$ puntos porcentuales al desactivar la selección) |

<!--en:f2045d14-->
| **WikiText-103 byte a byte** | `SeqLM` de 4 bloques ($d = 256$, ventanas de $128$ bytes) | `Mamba` alcanza **$1.30$ nats por byte** (iguala a las LSTM y GRU y reduce la pérdida en $0.03$ nats por byte respecto a `minGRU, d=309`) |
