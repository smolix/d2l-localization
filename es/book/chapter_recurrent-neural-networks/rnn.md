<!--en:2e3dfeff-->
# Redes neuronales recurrentes

<!--en:9010c297-->
Los modelos de lenguaje basados en recuentos de la :numref:`sec_language-model` predicen cada token a partir de una ventana corta de tokens inmediatamente anteriores. En un modelo de trigramas, la predicción depende solo de los dos tokens anteriores. Nada de lo que aparece antes en el documento influye en ella. Ampliar la ventana pronto resulta inviable. Una tabla de recuentos que abarcara 20 tokens BPE tendría que registrar $1024^{20} \approx
10^{60}$ contextos. Incluso una red neuronal que toma como entrada una ventana fija de $m$ embeddings de tokens concatenados :cite:`Bengio.Ducharme.Vincent.ea.2003` carece de información sobre los tokens situados $m + 1$ pasos atrás o más. Además, su número de parámetros crece linealmente con $m$.

<!--en:c144152d-->
En la :numref:`sec_sequence` presentamos un enfoque fundamentalmente distinto. Un modelo autorregresivo *latente* comprime todo el historial en un vector de tamaño fijo, el *estado oculto* (en inglés, hidden state) $\mathbf{h}_{t-1}$, y predice el siguiente token a partir de ese resumen,

<!--en:41496a8b-->
Con esta recurrencia, el costo computacional por paso se mantiene constante por mucho que crezca el prefijo. Una *red neuronal recurrente* (en inglés, recurrent neural network, RNN) parametriza la función de transición $g$ mediante una capa de red neuronal que usa los mismos pesos en todos los pasos temporales :cite:`elman1990finding`. El *estado oculto* pasa de un paso temporal al siguiente. En cambio, en una red prealimentada, una *capa oculta* (en inglés, hidden layer) se sitúa entre la entrada y la salida dentro de un mismo paso. En esta sección formulamos el modelo de lenguaje con RNN, contamos sus parámetros y calculamos cuántas operaciones requiere. Lo implementamos tanto desde cero como con capas de alto nivel de los frameworks y usamos el texto de *The Time Machine* en ambos casos.

<!--en:f018dd4c-->
## Redes neuronales recurrentes con estados ocultos

<!--en:12c00de7-->
La forma más sencilla de entender una RNN es partir de un perceptrón multicapa (en inglés, multilayer perceptron, MLP) con una sola capa oculta (:numref:`sec_mlp`) y añadir una conexión recurrente. Consideremos un minilote (en inglés, minibatch) de $b$ ejemplos con $d$ características cada uno, representado por la matriz $\mathbf{X} \in \mathbb{R}^{b \times d}$. En todo el capítulo usamos $b$ para el tamaño del lote (en inglés, batch size) porque $n$ indica el orden del $n$-grama. Con esta entrada, una capa oculta ordinaria con función de activación $\phi$ calcula

<!--en:cf3f1e54-->
con $\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ y $\mathbf{b}_\textrm{h} \in \mathbb{R}^{1 \times h}$. A continuación, la proyección de salida $\mathbf{O} = \mathbf{H} \mathbf{W}_{\textrm{hq}} +
\mathbf{b}_\textrm{q}$ produce $q$ logits por ejemplo.

<!--en:84910a69-->
Supongamos ahora que recibimos una secuencia de minilotes de entrada $\mathbf{X}_t \in \mathbb{R}^{b \times d}$, uno por cada paso temporal $t$. Para que la representación oculta conserve información de los pasos anteriores, volvemos a introducir en la capa el estado oculto anterior $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ mediante una matriz de pesos recurrentes $\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$:

<!--en:fffc2b34-->
En cada paso reutilizamos los mismos cinco tensores de parámetros ($\mathbf{W}_{\textrm{xh}}$, $\mathbf{W}_{\textrm{hh}}$ y $\mathbf{b}_\textrm{h}$ en la capa recurrente, y $\mathbf{W}_{\textrm{hq}}$ y $\mathbf{b}_\textrm{q}$ en la capa de salida), a partir del estado inicial $\mathbf{H}_0 = \mathbf{0}$. Por eso, el número de parámetros es independiente de la longitud de la secuencia (:numref:`fig_rnn`). Al desenrollar una RNN a lo largo de $T$ pasos, obtenemos una red prealimentada de $T$ capas que comparten los mismos pesos.

<!--en:f8fdb8bc-->
![Una RNN con un estado oculto, desenrollada a lo largo de tres pasos temporales consecutivos. En cada paso se reutilizan los mismos pesos.](../img/mdl-rnn-unfolded.svg)

<!--en:fbe99ae0-->
La suma de los dos productos matriciales de la :eqref:`rnn_h_with_state` equivale a un solo producto. Para calcularlo, concatenamos las entradas en horizontal y las multiplicamos por los pesos apilados en vertical:

<!--en:cc9a3656-->
Sin embargo, las bibliotecas mantienen los dos productos separados porque durante el entrenamiento se conocen de antemano todas las entradas $\mathbf{X}_1, \ldots, \mathbf{X}_T$. Así, los productos $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ de los $T$ pasos se pueden calcular juntos en una sola operación por lotes, fuera del bucle temporal (ejercicio :exref:`ex_rnn-input-product`).

<!--en:6077e457-->
Además, un estado recurrente puede resolver tareas imposibles para *cualquier* modelo de ventana fija. Un ejemplo es indicar en cada paso si el recuento acumulado de unos en un flujo de bits es par o impar (paridad). Para cualquier ventana fija de longitud $m$, invertir un bit anterior a la ventana cambia la paridad real y deja intactos los últimos $m$ bits. En cambio, un estado recurrente de dos unidades puede seguir la paridad en secuencias de cualquier longitud.

<!--en:b147e31d-->
### Uso constante de memoria por paso

<!--en:429d7ff0-->
Para calcular $\mathbf{H}_t$ solo hacen falta $\mathbf{H}_{t-1}$ y $\mathbf{X}_t$. Por eso, durante la inferencia, la memoria necesaria y el número de operaciones por paso se mantienen constantes con independencia de la longitud de la secuencia. Con $h = 128$ unidades ocultas de tipo `float32`, el estado de una secuencia ocupa solo 512 bytes, tanto si el modelo ha leído diez tokens como si ha leído un millón. Esta huella de memoria constante impone un cuello de botella que obliga a comprimir el historial *con pérdida*. Cualquier detalle del prefijo que se quiera recordar debe caber en esos 512 bytes. La *atención* (:numref:`chap_attention`), en cambio, conserva una representación de cada token anterior a un costo que crece con la longitud de la secuencia.

<!--en:4279b8d5-->
### Modelos de lenguaje con RNN y teacher forcing

<!--en:3389c387-->
Un modelo de lenguaje con RNN recibe un identificador de token por paso y predice una distribución de probabilidad sobre los $q = |\mathcal{V}|$ tokens del vocabulario (:numref:`fig_rnn_train`). En el paso $t$, usamos los $b$ identificadores de token del minilote para seleccionar las filas correspondientes de la tabla de embeddings que aprende el modelo, $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$. Así formamos $\mathbf{X}_t \in \mathbb{R}^{b \times d}$. Esto equivale a multiplicar una matriz con codificación one-hot de $b \times |\mathcal{V}|$ por $\mathbf{E}$, sin almacenar los ceros ni multiplicar por ellos. La capa recurrente actualiza $\mathbf{H}_t$. La expresión $\textrm{softmax}(\mathbf{O}_t)$ define $P(x_{t+1} \mid x_{\leq t})$. La regla de la cadena de la probabilidad da la factorización $P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$ (:numref:`sec_language-model`).

<!--en:b0e9b03b-->
![Modelo de lenguaje con RNN entrenado mediante teacher forcing con los tokens BPE de *The Time Machine*. La secuencia de valores objetivo empieza un token después que la secuencia de entrada, de modo que en cada paso el modelo aprende a predecir el siguiente token.](../img/mdl-rnn-lm-shift.svg)

<!--en:203596c9-->
¿Cómo se distribuyen los parámetros y las operaciones de punto flotante? Con un vocabulario BPE de $|\mathcal{V}| = 1{,}027$ identificadores (1024 tokens BPE más tres tokens especiales), una anchura del embedding de $d = 64$ y una dimensión oculta de $h = 128$, la tabla desglosa los parámetros por componente.

<!--en:807410e2-->
| componente | forma | parámetros |

<!--en:9e14a303-->
| tabla de embeddings $\mathbf{E}$ | $1{,}027 \times 64$ | 65 728 |

<!--en:d1984a18-->
| pesos de entrada $\mathbf{W}_\textrm{xh}$ | $64 \times 128$ | 8192 |

<!--en:85ba896f-->
| pesos recurrentes $\mathbf{W}_\textrm{hh}$ | $128 \times 128$ | 16 384 |

<!--en:2d30135b-->
| sesgo de la capa oculta $\mathbf{b}_\textrm{h}$ | $128$ | 128 |

<!--en:ce6928fb-->
| pesos de salida $\mathbf{W}_\textrm{hq}$ | $128 \times 1{,}027$ | 131 456 |

<!--en:6f1afec4-->
| sesgo de salida $\mathbf{b}_\textrm{q}$ | $1{,}027$ | 1027 |

<!--en:d15b68cc-->
| total | | 222 915 |

<!--en:0b77848c-->
La capa recurrente tiene solo 24 704 parámetros (el 11 % del total del modelo) y requiere $24{,}576$ operaciones de multiplicación y suma por token. En cambio, la capa de embedding y la de salida tienen, respectivamente, una fila y un logit por token del vocabulario. Entre las dos reúnen el 89 % de los parámetros. Solo la proyección de salida requiere $128 \cdot 1{,}027 = 131{,}456$ operaciones de multiplicación y suma por token.

<!--en:7d5acca7-->
Durante el entrenamiento, en cada paso usamos como entrada el token *de referencia* (en inglés, ground-truth token) del corpus, independientemente de lo que haya predicho el modelo en el paso anterior. Este método se conoce como *teacher forcing*. Como conocemos de antemano todas las entradas de referencia de la ventana, calculamos la pérdida media de entropía cruzada de la ventana (el logaritmo de la perplejidad) en una sola pasada hacia adelante. Durante la generación, en cambio, cada token que elegimos por muestreo o por decodificación voraz sirve de entrada en el paso siguiente. Así, los errores pueden acumularse durante la predicción iterada, como vimos en la predicción iterada a varios pasos de la onda sinusoidal en la :numref:`sec_sequence`.

<!--en:6e98ae08-->
## Un modelo de lenguaje con RNN desde cero

<!--en:8dfc2025-->
Implementamos ahora desde cero los tres componentes de este modelo de lenguaje (la celda recurrente, la consulta de embeddings y la capa de salida).

<!--en:a5af1e41-->
### La celda recurrente

<!--en:d8506adb-->
La clase `RNNScratch` almacena los parámetros de la :eqref:`rnn_h_with_state` con $\phi = \tanh$. Muestreamos los elementos de $\mathbf{W}_{\textrm{xh}}$ y $\mathbf{W}_{\textrm{hh}}$ según la distribución $\mathcal{N}(0, \sigma^2)$ con $\sigma = 0.01$ e inicializamos $\mathbf{b}_\textrm{h}$ en cero. A esta escala, el radio espectral de $\mathbf{W}_{\textrm{hh}}$ es del orden de $\sigma\sqrt{h} \approx 0.11$. Por eso, en una celda sin entrenar, la influencia de los estados anteriores se atenúa rápidamente. Durante el entrenamiento, los pesos recurrentes pueden aumentar en magnitud donde haga falta.

<!--en:cc37ae95-->
Cada matriz de pesos tiene su propio objeto inicializador. En Keras, un inicializador sin semilla explícita devuelve los mismos valores en cada llamada. Por tanto, si compartiéramos un inicializador, las primeras filas de $\mathbf{W}_{\textrm{hh}}$ serían una copia de $\mathbf{W}_{\textrm{xh}}$.

<!--en:5dff0e62-->
En la pasada hacia adelante, recorremos el primer eje de `inputs`, que corresponde al tiempo. El tensor de entrada tiene forma (`num_steps`, `batch_size`, `num_inputs`). Si no se proporciona un estado oculto inicial, lo inicializamos con ceros. Devolvemos la lista de estados ocultos de todos los pasos junto con el estado final.

<!--en:243cb09c-->
La versión de MXNet lee los valores de los parámetros con `data()`, tanto aquí como en el modelo de lenguaje que implementamos más adelante.

<!--en:e8fdd30b-->
Al compilar el paso de entrenamiento, se desenrolla el bucle de Python y se genera una copia de la celda por cada paso temporal. Por eso, el tiempo de compilación aumenta con el número de pasos. La implementación concisa que aparece al final de esta sección usa `nnx.RNN`, que ejecuta la celda mediante `jax.lax.scan` y la compila una sola vez.

<!--en:90fb5dcf-->
Para comprobar las dimensiones de la celda recurrente, primero ejecutamos `RNNScratch` en una pasada hacia adelante con un minilote ficticio `X` de forma `(num_steps, batch_size, num_inputs)`.

<!--en:0690ee4a-->
Definimos ahora la función auxiliar `check_shape`, que volveremos a usar en capítulos posteriores. Con ella comprobamos que al apilar los elementos de `outputs` obtenemos un tensor de forma `(num_steps, batch_size, num_hiddens)` y que `state` tiene forma `(batch_size, num_hiddens)`.

<!--en:6cc5196a-->
### La capa de embedding y la capa de salida

<!--en:4bf033dd-->
`RNNLMScratch` combina una celda recurrente `rnn` con una tabla de embeddings `E` y una proyección de salida (`W_hq`, `b_q`). También admite tasas de dropout opcionales para los embeddings y los estados ocultos. Inicializamos las filas de la tabla de embeddings con valores de $\mathcal{N}(0, 1)$, en consonancia con la escala unitaria de las entradas one-hot. Para los pesos de salida usamos una escala de $\sigma = 0.01$ y fijamos el sesgo en cero. Así, antes del entrenamiento, el modelo produce logits cercanos a cero y una perplejidad inicial próxima a $|\mathcal{V}|$. Al heredar de `d2l.Classifier`, obtenemos la pérdida media de entropía cruzada. Redefinimos `validation_step` para registrar directamente esa pérdida durante la validación. Su exponencial da la perplejidad de validación.

<!--en:3dc8aab1-->
Como el cargador de datos entrega minilotes de forma (`batch_size`, `num_steps`), `embedding` transpone la matriz de identificadores de token antes de usarlos como índices en `E`. Devuelve un tensor de forma (`num_steps`, `batch_size`, `num_inputs`) cuyo primer eje es el temporal.

<!--en:53e82fb3-->
`output_layer` apila los estados de cada paso en un tensor de forma (`batch_size`, `num_steps`, `num_hiddens`) y aplica la proyección de salida compartida en un solo producto matricial por lotes. Por su parte, `forward` encadena la consulta de embeddings, el dropout, la celda recurrente y la proyección de salida.

<!--en:5a7fd894-->
Pasamos un minilote ficticio de índices de token de forma `(batch_size, num_steps)` por `RNNLMScratch` y comprobamos que el tensor de logits que devuelve, `outputs`, tiene forma `(batch_size, num_steps, vocab_size)`.

<!--en:603cdb6a-->
## Recorte de gradientes

<!--en:22d48032-->
Una RNN desenrollada reutiliza la misma función de transición en cada uno de los $T$ pasos. Al multiplicar las matrices jacobianas correspondientes, los gradientes pueden disminuir o crecer exponencialmente con $T$ (:numref:`sec_bptt`). Un pico del gradiente desplaza los parámetros una distancia euclidiana de $\eta\|\mathbf{g}\|$. Ese paso rebasa la región donde es válida la aproximación de Taylor de primer orden y deshace de una vez decenas de actualizaciones. El *recorte de gradientes* (en inglés, gradient clipping) permite conservar $\eta$ y limitar la norma global del gradiente, que se calcula sobre todos los parámetros del modelo. Para imponer el umbral $\theta$, proyectamos $\mathbf{g}$ sobre la bola de radio $\theta$:

<!--en:39f3c49c-->
Si la norma del gradiente supera $\theta$, se reduce a $\theta$ sin cambiar su dirección. Dentro de la bola se conserva el gradiente original (:numref:`fig_grad-clipping`).

<!--en:4b7d5c77-->
![Recorte de gradientes como proyección sobre la bola de radio $\theta$. La norma del gradiente $\mathbf{g}$ se reduce a $\theta$ sin cambiar su dirección. El gradiente $\mathbf{g}'$ se conserva porque está dentro de la bola.](../img/mdl-rnn-grad-clipping.svg)

<!--en:456e09f6-->
Siempre que `gradient_clip_val` sea positivo, `d2l.Trainer` (:numref:`sec_oo-design`) aplica la :eqref:`eq_grad_clipping` justo después de la retropropagación (en inglés, backpropagation) y antes del paso del optimizador.

<!--en:3b9ad0e3-->
El siguiente método reescala el gradiente de cada parámetro en la misma zona de memoria.

<!--en:e02a2032-->
El siguiente método devuelve los gradientes, reescalados si es necesario. El paso de entrenamiento compilado los pasa al optimizador.

<!--en:d1945d90-->
El entrenador de JAX actualiza los parámetros mediante una transformación de Optax dentro del paso de entrenamiento compilado. Por eso, el recorte también se aplica en ese paso. El método `prepare_optimizer` convierte `clip_gradients` en una transformación de Optax y la sitúa antes del optimizador del modelo en la cadena.

<!--en:e1f67b84-->
## Entrenamiento y evaluación

<!--en:cfd7668e-->
`d2l.TimeMachine` (:numref:`sec_language-model`) codifica la novela corta en 65 741 tokens BPE y entrega minilotes de ventanas superpuestas de $T = 32$ tokens cada una. Hay 50 000 ventanas de entrenamiento y 5000 de validación. Las dos particiones se separan con un intervalo de 32 ventanas para que ningún token de validación aparezca como valor objetivo durante el entrenamiento. Como cada ventana parte de $\mathbf{H}_0 = \mathbf{0}$, la retropropagación se *trunca* a 32 pasos (:numref:`sec_bptt`).

<!--en:f721ac6e-->
### Un modelo sencillo y el papel del recorte de gradientes

<!--en:c57174fa-->
Primero creamos una instancia del modelo de referencia de 222 915 parámetros ($d = 64$, $h = 128$, sin dropout). Para el descenso de gradiente estocástico (en inglés, stochastic gradient descent, SGD) usamos una tasa de aprendizaje de $\eta = 4$.

<!--en:ee526c68-->
Antes del entrenamiento, copiamos la matriz de embeddings inicializada al azar, `model.E`, y guardamos la copia como array de NumPy en `E_init`. Así podremos medir cuánto la modifica el SGD.

<!--en:5d567f25-->
A continuación calculamos la perplejidad inicial de validación `ppl_init` del modelo sin entrenar. Luego entrenamos `model` durante 10 épocas con recorte de gradientes y el umbral `gradient_clip_val=1`.

<!--en:949ad032-->
Al tomar la exponencial del valor final de la pérdida de entropía cruzada en validación, `trainer.history['val_loss'][-1]`, obtenemos la perplejidad de validación `ppl_plain` del modelo de referencia entrenado.

<!--en:24a5e874-->
La perplejidad inicial de validación se sitúa cerca de $|\mathcal{V}| = 1{,}027$. Aunque durante la primera época la pérdida suele subir muy por encima de su valor inicial, tras diez épocas el modelo con recorte de gradientes alcanza una perplejidad de validación de entre 85 y 100 aproximadamente. La perplejidad de entrenamiento cae por debajo de la mitad de la de validación a medida que el modelo, con sus 222 915 parámetros, empieza a sobreajustarse a los 50 000 tokens de entrenamiento.

<!--en:ec1de8a8-->
Para ver por qué el recorte de gradientes es esencial con $\eta = 4$, definimos la función auxiliar `unclipped_model()`, que crea una nueva instancia del modelo de referencia con exactamente la misma arquitectura y la misma tasa de aprendizaje.

<!--en:f550ae6b-->
Ahora entrenamos tres instancias independientes sin fijar una semilla aleatoria ni aplicar recorte de gradientes. En cada ejecución registramos en `ppl_runs` la perplejidad de validación de cada época y mostramos sus valores máximo y final.

<!--en:f22ae1c6-->
La inestabilidad se aprecia con claridad al representar, en un eje logarítmico, las tres curvas de perplejidad sin recorte de `ppl_runs` junto con la curva del modelo de referencia con recorte, `ppl_clipped`.

<!--en:0a3bc933-->
Sin recorte, los picos del gradiente provocan aumentos bruscos de la perplejidad de validación, que a veces supera con creces el valor de 1027 del modelo sin entrenar. En la mayoría de las ejecuciones, la perplejidad final supera el doble de la del modelo con recorte. Para expresar la perplejidad de validación del modelo con recorte en bits por byte (:numref:`subsec_bits-per-byte`), dividimos $\log_2 \textrm{ppl}$ por el número medio de bytes UTF-8 por token BPE ($\approx 2.8$):

<!--en:f07d3772-->
### Los embeddings con SGD y un modelo más ancho con dropout

<!--en:a1eb4ecc-->
Al examinar cuánto se desplazó cada fila de $\mathbf{E}$ durante las diez épocas de SGD, descubrimos un segundo cuello de botella. Primero extraemos la tabla de embeddings entrenada y la guardamos en el array de NumPy `E_final`.

<!--en:1fa5b557-->
Calculamos el desplazamiento euclidiano relativo `change` entre `E_final` y `E_init` para cada fila de la tabla de embeddings. Así vemos lo poco que se desplazó el vector de cada token.

<!--en:4e7ea808-->
La fila $i$ solo recibe contribuciones al gradiente de las posiciones donde aparece el token $i$. Como la pérdida se promedia sobre los $1{,}024 \times 32 = 32{,}768$ tokens del minilote, los tokens de frecuencia baja o moderada reciben gradientes muy pequeños. Con una tasa de aprendizaje uniforme en SGD, la matriz $\mathbf{E}$ apenas cambia. Los optimizadores adaptativos como Adam (:numref:`sec_adam`) ajustan el tamaño de paso de cada coordenada, por lo que los embeddings se desplazan mucho más, como veremos en los ejercicios. También podemos abordar el problema con el propio SGD. Al aumentar la anchura del embedding de $d = 64$ a $d = 512$, la matriz de entrada $\mathbf{W}_{\textrm{xh}}$, cuyos pesos se actualizan de forma densa, dispone de una base mucho más rica de características aleatorias. A la vez, aplicar dropout (0.1 en los embeddings y 0.5 en los estados ocultos) limita el sobreajuste.

<!--en:46865f07-->
Entrenamos este modelo más ancho y regularizado durante 10 épocas con la misma tasa de aprendizaje `lr=4` y el mismo umbral de recorte `gradient_clip_val=1`.

<!--en:58e26265-->
A partir de la pérdida de validación final, calculamos tanto la perplejidad de validación `ppl_scratch` como la tasa de compresión correspondiente en bits por byte.

<!--en:dc7aad2b-->
La perplejidad de validación, que antes se situaba entre 85 y 100, baja a cerca de 60. Con ello, la tasa pasa de entre 2.3 y 2.4 bits por byte a unos 2.1 bits por byte.

<!--en:62e01890-->
### Comparación con Kneser–Ney y horizonte efectivo de contexto

<!--en:a77bfe1a-->
¿Cómo se comparan estos 2.1 bits por byte con el resultado del suavizado de Kneser–Ney interpolado (:numref:`subsec_kneser-ney`)? Los $1.9$ bits por byte que alcanzó el modelo de trigramas de Kneser–Ney en la :numref:`sec_language-model` corresponden a otra preparación del texto. Allí se pasó el texto a minúsculas y solo se conservaron las letras y los espacios. Aquí modelamos la novela corta en su forma original, con mayúsculas, signos de puntuación y saltos de línea. Para que la comparación sea directa, ajustamos modelos de $n$-gramas con suavizado de Kneser–Ney ($n = 2, 3, 4$) con exactamente los mismos 50 000 tokens BPE de entrenamiento y los evaluamos en `val[32:]`. Cada token se evalúa como valor objetivo final de su ventana de validación de 32 tokens.

<!--en:dff26740-->
Para evaluar la RNN entrenada con exactamente los mismos tokens reservados para validación (`val[32:]`), seleccionamos la rebanada `[start:stop]` de ventanas de validación. Los valores objetivo finales de esas ventanas cubren `val[32:]`.

<!--en:576dfbc0-->
Ejecutamos `model` en modo de evaluación sobre `data.X[start:stop]` en lotes de 1024 ventanas. Así obtenemos la matriz `logp`, que contiene el logaritmo de la probabilidad asignada al valor objetivo en cada una de las 32 posiciones de cada ventana.

<!--en:dedd5c8c-->
La RNN y el modelo de trigramas obtienen casi el mismo promedio en bits por byte. ¿También hacen las mismas predicciones? La última columna de `logp` contiene los logaritmos de las probabilidades que la RNN asigna a los mismos tokens de `val[32:]` que evalúa `lp_kn`. Así podemos comparar los dos modelos token por token. También evaluamos su mezcla a partes iguales, $0.5\, P_\textrm{RNN} + 0.5\, P_\textrm{KN}$, la forma habitual de combinar un modelo de lenguaje neuronal con uno basado en recuentos :cite:`Mikolov.Kombrink.Burget.ea.2011`.

<!--en:5cbd35b8-->
Los dos modelos empatan en promedio, pero difieren al comparar las probabilidades que asignan a cada token. La RNN asigna una probabilidad mayor a cerca de la mitad de los tokens y el modelo de trigramas, a la otra mitad. La mezcla obtiene unos 0.06 bits por byte menos que el modelo de trigramas y supera así a ambos modelos por separado.

<!--en:7b751c7f-->
La mezcla solo puede mejorar el resultado en los casos en que los dos modelos asignan probabilidades distintas. Por tanto, los modelos han aprendido aspectos en parte distintos del texto. Esto hace que el empate resulte aún más sorprendente. ¿Por qué una red recurrente que lee los 32 tokens anteriores queda en torno a $\approx 2.1$ bits por byte, igual que un modelo de trigramas de Kneser–Ney que solo consulta los dos últimos? Para ver cuánto contexto aprovecha la RNN entrenada, representamos la media de bits por byte en validación para cada posición de la ventana, $1, \ldots, 32$, y la comparamos con el resultado del modelo de referencia de trigramas de Kneser–Ney.

<!--en:4c72dc90-->
La curva explica el empate. Casi toda la mejora se obtiene con el segundo token de contexto, que reduce la pérdida en unos 0.15 bits por byte, de unos 2.3 a unos 2.14. Con el tercer token, la pérdida baja una o dos centésimas más. Desde la posición 4 hasta la 32, la curva es plana. Aunque en la pasada hacia adelante el estado oculto *puede* depender de los 32 tokens, el modelo entrenado solo aprovecha los dos o tres últimos.

<!--en:d949a1e6-->
¿Por qué tan pocos? Una posible explicación está en la optimización. El gradiente que permitiría a la celda aprender a usar un token lejano se atenúa en cada paso hacia atrás. En la :numref:`sec_bptt` mediremos esa atenuación. La otra explicación está en los datos. Puede que 50 000 tokens de entrenamiento aporten poca información para aprender a predecir un token a partir de los que lo preceden en más de dos o tres posiciones. Los resultados que mostramos arriba para los modelos de Kneser–Ney respaldan esta segunda explicación. Estos modelos se ajustan mediante recuentos, sin gradientes que puedan desvanecerse, y su mejora se estabiliza con la misma longitud de contexto. El modelo de trigramas mejora en 0.15 bits por byte el resultado del modelo de bigramas, y el de 4-gramas mejora el de trigramas en solo 0.01. El experimento no permite distinguir entre las dos explicaciones. Para distinguirlas, necesitaríamos entrenar con los mismos tokens un modelo cuyos gradientes persistan incluso con retardos largos. En el :numref:`chap_modern_rnn` construiremos modelos de este tipo.

<!--en:6aa8a5c8-->
## Generación de texto

<!--en:b410e663-->
Una vez entrenado, el modelo de lenguaje genera texto de forma autorregresiva con `predict`. Primero prepara el estado oculto con los tokens del prefijo que proporciona el usuario. Después genera una continuación de `num_tokens` tokens y usa cada token elegido como entrada del paso siguiente. Si `temperature=0.0`, elige el token de mayor puntuación mediante argmax. En los demás casos, muestrea un token de la distribución que resulta de dividir los logits por la temperatura y aplicar la función softmax (véase la :numref:`sec_decoding`).

<!--en:d510cc22-->
Probemos `model.predict` con decodificación voraz (en inglés, greedy decoding) (`temperature=0.0`). Para ello, generemos una continuación de 50 tokens a partir del prompt `'The Time Traveller'`.

<!--en:d85ce0df-->
La decodificación voraz es determinista. Si al volver a una frase reciente el modelo recupera exactamente el mismo estado oculto y recibe el mismo token de entrada, repite ese ciclo indefinidamente. En la :numref:`sec_decoding` estudiaremos y corregiremos este fallo.

<!--en:d52bb9d8-->
## Implementación concisa

<!--en:682f888a-->
Las capas recurrentes de los frameworks fusionan el paso recurrente y el bucle temporal en kernels de bajo nivel optimizados. El módulo `RNN` que se muestra a continuación tiene la misma interfaz y la misma inicialización que `RNNScratch`. La clase `RNNLM` hereda de `RNNLMScratch` y sustituye la capa de embedding y la capa lineal por las versiones integradas.

<!--en:609d0f40-->
La capa recurrente de Gluon mantiene dos vectores de sesgo, uno para el término de entrada y otro para el término recurrente. Su suma desempeña el papel de $\mathbf{b}_\textrm{h}$ y ambos se inicializan en cero. Como Gluon usa ReLU por defecto, especificamos tanh como función de activación.

<!--en:ad602df2-->
`nn.RNN` mantiene dos vectores de sesgo, uno para el término de entrada y otro para el término recurrente. Su suma desempeña el papel de $\mathbf{b}_\textrm{h}$ y ambos se inicializan en cero.

<!--en:db30b25a-->
`SimpleRNN` espera entradas con el lote en el primer eje, por lo que `forward` intercambia los ejes de lote y tiempo tanto a la entrada como a la salida. Al igual que en `RNNScratch`, cada peso tiene su propio objeto inicializador.

<!--en:33109d39-->
Flax NNX ofrece `SimpleCell` para implementar una celda recurrente simple. La celda recibe la entrada de un paso temporal y un estado oculto explícito. `nnx.RNN` la aplica paso a paso a toda la secuencia de entrada. Como solo la proyección de entrada incluye un sesgo, la celda tiene un único vector de sesgo, igual que `RNNScratch`.

<!--en:2a748ce1-->
Por defecto, `nn.Embedding` inicializa los elementos de cada fila con muestras de $\mathcal{N}(0, 1)$. Los pesos de `nn.Linear` se inicializan de forma explícita.

<!--en:0cf1b81e-->
Para comprobar la implementación de alto nivel, creamos instancias de `RNN` y `RNNLM` con los mismos hiperparámetros ($d = 512$, $h = 128$ y la misma configuración de dropout).

<!--en:814872c1-->
Entrenamos ahora `RNNLM` durante 10 épocas con `gradient_clip_val=1`. Con el kernel recurrente fusionado, el tiempo transcurrido es una fracción del que requirió la implementación desde cero.

<!--en:c5c17e00-->
Por último, mostramos la perplejidad de validación del modelo con la implementación concisa, `ppl_concise`, junto con una continuación de 30 tokens generada mediante decodificación voraz a partir de `'The Time Traveller'`.

<!--en:30ac03ff-->
## Resumen

<!--en:3a785703-->
Una red neuronal recurrente actualiza un estado oculto de tamaño fijo a partir de la entrada actual y del estado anterior. Para ello usa los mismos pesos en todos los pasos temporales. Así, el uso de memoria y el costo de cálculo por paso se mantienen constantes, a costa de perder información al comprimir el historial en el vector de estado. Un modelo de lenguaje con RNN combina una tabla de embeddings, una celda recurrente con activación $\tanh$ y una proyección de salida cuya dimensión es el tamaño del vocabulario. Esta proyección concentra el 89 % de los parámetros del modelo de referencia. El modelo se entrena con teacher forcing para minimizar la entropía cruzada por token. El recorte de gradientes por norma global (véase la :eqref:`eq_grad_clipping`) evita que los picos del gradiente desestabilicen el entrenamiento cuando la tasa de aprendizaje es alta. En *The Time Machine*, los embeddings más anchos y el dropout llevan a la RNN entrenada con SGD a $\approx 2.1$ bits por byte, a la par del modelo de trigramas con suavizado de Kneser–Ney interpolado. En la práctica, la RNN básica entrenada solo aprovecha los dos o tres últimos tokens de contexto. En la :numref:`sec_bptt` mediremos hasta dónde se propagan sus gradientes.

<!--en:2294243a-->
## Ejercicios

<!--en:fe189bae-->
1. **Cálculo por separado del producto de entrada.** Sean $\mathbf{X}_t \in \mathbb{R}^{b \times d}$ y $\mathbf{H}_{t-1} \in \mathbb{R}^{b \times h}$ la entrada y el estado, respectivamente, de la :eqref:`rnn_h_with_state`.
    1. Durante el entrenamiento se conocen todas las entradas $\mathbf{X}_1, \ldots, \mathbf{X}_T$ de una ventana antes de calcular el primer paso temporal. ¿Cuál de los dos productos, $\mathbf{X}_t \mathbf{W}_{\textrm{xh}}$ o $\mathbf{H}_{t-1} \mathbf{W}_{\textrm{hh}}$, se puede calcular para los $T$ pasos con una sola multiplicación de matrices? ¿Qué forma tiene cada factor de esa multiplicación? ¿Qué producto debe permanecer dentro del bucle que recorre los pasos temporales en orden y por qué?
    1. Compare el trabajo por paso que queda dentro del bucle con el que requiere la forma concatenada $[\mathbf{X}_t, \mathbf{H}_{t-1}]$. Durante la generación, la entrada del paso $t$ es el token generado en el paso $t-1$. ¿Se mantiene en ese caso la ventaja de calcular los productos por separado?
   :exlabel:`ex_rnn-input-product`

<!--en:f74cda98-->
1. **Sesgo de exposición.** Con el teacher forcing (véase la :numref:`subsec_teacher-forcing`), cada paso de entrenamiento se condiciona al prefijo observado en el corpus. Durante la generación, cada paso se condiciona a las salidas anteriores del propio modelo. Esta discrepancia se llama *sesgo de exposición* :cite:`Ranzato.Chopra.Auli.ea.2016`.
    1. Suponga que, durante la generación, se extrae cada token de la distribución que predice el modelo para el siguiente token. Suponga también que el modelo asigna una probabilidad de $1 - \epsilon$ al siguiente token correcto siempre que el prefijo sea correcto. ¿Cuál es la probabilidad de que no haya ningún error en los $T$ tokens generados? Calcúlela para $\epsilon = 0.01$ y $T = 100$.
    1. El *muestreo programado* :cite:`Bengio.Vinyals.Jaitly.ea.2015` expone al modelo a sus propias salidas durante el entrenamiento. En cada paso, con cierta probabilidad, se usa como entrada un token extraído de la distribución que predijo el modelo en el paso anterior en lugar del token de referencia. ¿Qué propiedad del teacher forcing, aprovechada en la :numref:`subsec_teacher-forcing`, se pierde con este método? ¿Cómo cambia el cálculo para una ventana de entrenamiento?

<!--en:33a7f09f-->
1. **Una ventana dentro de una recurrencia.** El modelo neuronal de $n$-gramas lee una ventana fija que contiene los últimos $m$ embeddings de entrada. Tome $\phi$ como la función identidad y fije $\mathbf{b}_\textrm{h} = \mathbf{0}$ en la :eqref:`rnn_h_with_state`. Asigne al estado $h = md$ unidades.
    1. Elija $\mathbf{W}_{\textrm{xh}}$ y $\mathbf{W}_{\textrm{hh}}$ de modo que, a partir de $\mathbf{H}_0 = \mathbf{0}$, el estado sea la concatenación $\mathbf{H}_t = [\mathbf{X}_t, \mathbf{X}_{t-1}, \ldots, \mathbf{X}_{t-m+1}]$ para todo $t \geq m$.
    1. Demuestre que $\mathbf{W}_{\textrm{hh}}^m = \mathbf{0}$ y explique por qué esto implica que ninguna entrada de hace más de $m$ pasos influye en $\mathbf{H}_t$.
    1. Para $d = 256$ y $m = 20$, ¿cuántas unidades de estado requiere esta construcción? Explique qué debe hacer una RNN cuyo estado tiene solo 256 unidades en lugar de almacenar la ventana.

<!--en:39513a7a-->
1. [code] **Consulta de embeddings como producto.** Sea $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ una tabla de embeddings y sea $\mathbf{x}$ el vector de identificadores de token de un minilote de $b$ tokens.
    1. Calcule las entradas de dos maneras. Primero, seleccione las filas de $\mathbf{E}$ indicadas por $\mathbf{x}$. Después, multiplique la matriz con codificación one-hot de tamaño $b \times |\mathcal{V}|$ correspondiente a $\mathbf{x}$ por $\mathbf{E}$. Compruebe que los resultados coinciden. Mida el tiempo de ejecución de ambos métodos para $|\mathcal{V}| \in \{10^3, 10^4, 10^5\}$ con $d = b = 256$ e indique cómo crece el tiempo de ejecución de cada uno al aumentar $|\mathcal{V}|$.
    1. Calcule por diferenciación automática la derivada de la suma de todos los elementos de las filas seleccionadas respecto a $\mathbf{E}$. ¿Qué filas del gradiente son distintas de cero? ¿Qué contiene una fila cuando su token aparece varias veces en el minilote? Para $|\mathcal{V}| = 10^4$ y $b = 256$ identificadores elegidos al azar con una distribución uniforme, estime la fracción de filas que reciben un gradiente distinto de cero.

<!--en:4d502de9-->
1. **Paridad más allá de cualquier ventana.** ● Sea $x_1, x_2, \ldots$ una secuencia de bits. La salida deseada en el paso $t$ es la paridad de $x_1 + \cdots + x_t$.
    1. Demuestre que ningún modelo que lea solo las últimas $m$ entradas puede garantizar la salida correcta en todos los pasos para toda secuencia de longitud mayor que $m$, sea cual sea el valor finito de $m$.
    1. Sea $\phi$ una función de activación de umbral. Construya una RNN de la forma indicada en la :eqref:`rnn_h_with_state`, con dos unidades ocultas, cuya salida sea la paridad en cada paso para cualquier longitud de secuencia. Especifique los pesos y demuestre que una sola unidad oculta no basta.
    1. ¿Cuántos bits de información sobre $x_1, \ldots, x_t$ debe conservar el estado oculto para que las salidas de todos los pasos posteriores sean correctas? Relacione su respuesta con la descripción del estado como un resumen de tamaño fijo con pérdida de información en la :numref:`subsec_rnn-constant-memory`.

<!--en:b449ffe5-->
1. [code] **Estudio de ablación del recorte de gradientes.** `d2l.Trainer` aplica la proyección de la :eqref:`eq_grad_clipping` siempre que `gradient_clip_val` sea positivo.
    1. En cada actualización de la primera época, registre la norma del gradiente antes del recorte. Represente gráficamente los valores registrados. ¿Con qué frecuencia se recorta el gradiente y en qué momentos?
    1. En la mayoría de las ejecuciones sin recorte de esta sección, la perplejidad de validación dio saltos con `lr=4`. Reduzca la tasa de aprendizaje a la mitad tantas veces como sea necesario hasta completar tres ejecuciones consecutivas sin recorte y sin saltos en la perplejidad de validación. ¿Cómo se compara la perplejidad de validación de esas ejecuciones tras diez épocas con la de la ejecución con recorte y `lr=4`? ¿Qué hace posible, entonces, el recorte?
    1. Sustituya $\tanh$ por ReLU en `RNNScratch` y vuelva a entrenar el modelo con y sin recorte. ¿Sigue siendo necesario el recorte? Explique la diferencia respecto a la celda con $\tanh$ a partir del intervalo de valores que pueden tomar las componentes del estado oculto.

<!--en:cc145ae6-->
1. [code] **Cuánto historial aprovecha el modelo.** Cada ventana de entrenamiento parte de un estado nulo, por lo que el modelo nunca se entrena para usar más de `num_steps` tokens de contexto. La pérdida por posición mostró que en la práctica usa muchos menos. En cambio, `predict` transmite el estado de un paso al siguiente durante todo el prefijo y con cada token generado. Evalúe el modelo entrenado con 512 tokens consecutivos de validación de dos maneras. Primero, reinicie el estado a cero cada 32 tokens, como en el entrenamiento. Después, transmita el estado de un paso al siguiente durante los 512 tokens. Compare la entropía cruzada media de las dos evaluaciones. ¿Mejora el resultado al conservar el estado, empeora o queda igual? ¿Qué indica la respuesta sobre los estados que alcanza el modelo más allá de su horizonte de entrenamiento?

<!--en:afee1e6d-->
1. [code] **Adam.** Entrene el modelo de embeddings más anchos con el optimizador Adam de la :numref:`sec_adam` en lugar de SGD. Cree una subclase de `RNNLMScratch` y redefina `configure_optimizers` para que devuelva Adam con una tasa de aprendizaje de 0.003. Mantenga el umbral de recorte en 1.
    1. Con `emb_dropout=0.2`, evalúe los tokens `val[32:]` como en la comparación anterior. Compare el resultado en bits por byte con los del modelo entrenado con SGD, el trigrama y el 4-grama de Kneser–Ney y la mezcla de la RNN y el trigrama con $\lambda = 0.5$.
    1. Registre la pérdida de validación después de cada época, tanto con `emb_dropout=0.1` como con 0.2. ¿En qué época se alcanza el mínimo en cada caso? ¿Qué ocurre después?
    1. Vuelva a medir cuánto se desplazan las filas de la tabla de embeddings durante el entrenamiento. ¿Por qué se desplazan más con Adam que con SGD?

<!--en:03c85530-->
1. [code] **Tamaño del vocabulario y bits por byte.** ● Vuelva a entrenar el modelo con el embedding más ancho para los valores 512, 1024, 2048 y 4096 de `vocab_size` en `d2l.TimeMachine`. Como el número de ventanas depende del tamaño del vocabulario, divida cada conjunto de datos según las mismas proporciones de entrenamiento y validación. Construya cada conjunto una vez para obtener `n = len(data.X)` y vuelva a construirlo con `num_train=int(0.8 * n)` y `num_val=n - int(0.8 * n)`. (Si fijara `data.num_train` después, se saltaría el paso que excluye los tokens de validación de los valores objetivo de entrenamiento). Así, todos los modelos se entrenan y se validan con tramos de texto casi idénticos. Como las perplejidades por token no son comparables, compare los modelos en bits por byte.
    1. ¿Con qué tamaño de vocabulario se obtienen menos bits por byte?
    1. Al variar el tamaño del vocabulario, ¿cómo cambian el número de parámetros de la tabla de embeddings, el de la capa de salida y la longitud del corpus en tokens? ¿Cuál de estos efectos explica mejor la tendencia que observó?

<!--en:3b35e499-->
1. [code] **Generalización entre libros.** ● Cree una subclase de `d2l.TimeMachine` y redefina `_download` para que devuelva el texto de otra novela de H. G. Wells, como *The War of the Worlds* (libro electrónico n.º 36 de Project Gutenberg). Entrene el tokenizador y el modelo con ese texto.
    1. Evalúe el modelo en un fragmento de la nueva novela reservado para la evaluación y en *The Time Machine*. Codifique ambos textos con el tokenizador de la nueva novela. Indique la perplejidad por token y los bits por byte en ambos casos.
    1. Denote por $s = \log_2(\textrm{ppl})$ la sorpresa media por token y por $b$ el número de bytes por token del texto evaluado. Así, el número de bits por byte es $s / b$. El cociente entre los bits por byte en *The Time Machine* (TM) y los bits por byte en el fragmento reservado de la nueva novela (own) se descompone en dos factores:
       $$\frac{s_\textrm{TM}}{s_\textrm{own}} \cdot \frac{b_\textrm{own}}{b_\textrm{TM}}.$$
       El primer factor refleja las predicciones del modelo y el segundo, la compresión que logra el tokenizador. Mida ambos factores. ¿Cuál se aleja más de uno?

<!--en:f1f28c08-->
[Discusiones](https://d2l.discourse.group/t/336)

<!--en:f55f9823-->
[Discusiones](https://d2l.discourse.group/t/486)

<!--en:a25c74e6-->
[Discusiones](https://d2l.discourse.group/t/1052)

<!--en:63d2c5d7-->
[Discusiones](https://d2l.discourse.group/t/18014)

<!--en:6096a66f-->
Redes neuronales recurrentes<br>**recurrencia del estado oculto · compartición de pesos · memoria constante · teacher forcing · recorte de gradientes · comparación con Kneser–Ney · API de los frameworks**

<!--en:c90cea75-->
::: {.slide title="Por qué los modelos neuronales de ventana fija tienen un horizonte limitado"}

<!--en:726403da-->
[Motivación y estado autorregresivo latente]{.kicker}

<!--en:9ad13ba0-->
- **Crecimiento lineal del número de parámetros y límite estricto del contexto:** Al concatenar $m$ embeddings de anchura $d$, se añaden $d \times h$ pesos por retardo ($+8{,}192$ con $d=64, h=128$). El token $t - m - 1$ queda fuera de la ventana.

<!--en:a79209c3-->
- **Estado recurrente con pesos compartidos:** Una **RNN** comprime el prefijo en un vector de tamaño fijo $\mathbf{h}_t \in \mathbb{R}^h$ que se actualiza con los mismos pesos en cada paso. Así, el número de parámetros y el costo de cálculo por paso son $O(1)$ para cualquier longitud $T$.

<!--en:1a8e05db-->
::: {.slide title="De la capa oculta de un MLP a un estado recurrente"}

<!--en:bac143a7-->
[Formulación de la capa recurrente]{.kicker}

<!--en:6cfe2fa3-->
- **Notación para los minilotes:** Tamaño del lote $b$, anchura del embedding $d$, dimensión del estado oculto $h$, tamaño del vocabulario $q = |\mathcal{V}|$ y no linealidad $\phi = \tanh$

<!--en:53298d65-->
- **Cinco tensores de parámetros compartidos:** Los tensores $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}}, \mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ se reutilizan en cada paso temporal a partir del estado inicial $\mathbf{H}_0 = \mathbf{0}$.

<!--en:c1c8cb39-->
::: {.slide title="Desenrollado temporal de una RNN con pesos compartidos"}

<!--en:73cb4c60-->
[Desenrollado temporal y persistencia del estado]{.kicker}

<!--en:6b010e92-->
Al desenrollar una RNN a lo largo de $T$ pasos temporales, se obtiene una red prealimentada profunda de $T$ capas. Todas las capas comparten los mismos parámetros $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{b}_{\textrm{h}})$:

<!--en:4cdc5a39-->
- **Respuesta a un impulso escalar en 1D:** Considerar $h_t = \tanh(x_t + 0.5\,h_{t-1})$ con estado inicial $h_0 = 0$ e impulso $(x_1, x_2, x_3) = (1, 0, 0)$:
  - $t = 1$: $h_1 = \tanh(1 + 0) = 0.76$
  - $t = 2$: $h_2 = \tanh(0 + 0.5 \times 0.76) = 0.36$
  - $t = 3$: $h_3 = \tanh(0 + 0.5 \times 0.36) = 0.18$

<!--en:ab60d366-->
- **Persistencia de la memoria recurrente:** Incluso después de que la entrada vuelve a $0$, el efecto del impulso inicial persiste y se atenúa a un ritmo que depende de $\mathbf{W}_{\textrm{hh}}$.

<!--en:49847cd2-->
::: {.slide title="Entradas concatenadas frente a proyecciones de entrada por lotes"}

<!--en:951915fb-->
[Álgebra lineal y optimización de sistemas]{.kicker}

<!--en:63e0fdcd-->
- **Por qué se calculan los dos productos por separado:** Durante el entrenamiento con teacher forcing, se conocen de antemano las $T$ entradas de la ventana $\mathbf{X}_1, \ldots, \mathbf{X}_T$.

<!--en:9f36cd84-->
- **Cálculo de $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ fuera del bucle:** Los frameworks agrupan las $T$ proyecciones de entrada en una sola operación GEMM de dimensiones $(Tb \times d) \times (d \times h)$ en la GPU. En el bucle secuencial solo queda calcular el producto $\mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}}$ en cada paso $t$.

<!--en:d3a520fb-->
::: {.slide title="Capacidad expresiva y cuello de botella del estado de 512 bytes"}

<!--en:777f701a-->
[Capacidad teórica frente al cuello de botella del sistema]{.kicker}

<!--en:9f931c92-->
Sustituir una ventana finita por un estado oculto que se actualiza de forma recursiva implica un compromiso fundamental entre un **horizonte temporal ilimitado** y la **cantidad finita de información que el estado puede transmitir en cada paso**:

<!--en:3843e6a1-->
- **Tareas imposibles para cualquier ventana finita de longitud $m$ (paridad):** Supóngase que un modelo debe indicar en cada paso $t$ si la suma acumulada de bits $x_1 + \cdots + x_t$ es par o impar. Invertir el bit $x_{t-m}$ cambia la paridad real en el paso $t$ sin alterar los últimos $m$ bits $(x_{t-m+1}, \ldots, x_t)$. Por tanto, *todo* modelo con una ventana de longitud $m$ falla en alguna secuencia de longitud $T > m$. Una RNN con 2 unidades de umbral calcula la paridad para cualquier $T$.

<!--en:3e085b58-->
- **Huella de memoria constante de 512 bytes:** Como $\mathbf{H}_t$ solo depende de $(\mathbf{H}_{t-1}, \mathbf{X}_t)$, durante la inferencia se pueden descartar las activaciones anteriores. Con $h = 128$ unidades de tipo `float32`, el estado completo de una secuencia ocupa **$128 \times 4 = 512$ bytes** tanto si el prefijo tiene 10 tokens como si tiene $10^6$ tokens.

<!--en:a36e095e-->
- **Cuello de botella de la compresión con pérdida:** Todos los detalles que se conservan del pasado deben caber en esos 512 bytes. Al guardar información nueva, inevitablemente se sobrescriben valores anteriores de las componentes del estado. En cambio, con atención, la caché KV crece como $O(T)$.

<!--en:932be8f3-->
::: {.slide title="Arquitectura de un modelo de lenguaje con RNN y teacher forcing"}

<!--en:0f5dca6b-->
[Pipeline de extremo a extremo del modelo de lenguaje]{.kicker}

<!--en:46e1b6a8-->
En un modelo de lenguaje con RNN, la celda recurrente se sitúa entre una tabla de embeddings de entrada $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ y una capa de salida $(\mathbf{W}_{\textrm{hq}}, \mathbf{b}_{\textrm{q}})$ que produce un logit por token del vocabulario:

<!--en:7b93c8b3-->
- **Pasada hacia adelante paso a paso:**
  1. **Consulta de embeddings:** Los identificadores de token $\mathbf{x}_t \in \{0, \ldots, |\mathcal{V}|-1\}^b$ seleccionan las filas $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] \in \mathbb{R}^{b \times d}$. El resultado equivale al del producto con codificación one-hot $\textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ y se obtiene en tiempo $O(1)$ respecto al tamaño del vocabulario, sin multiplicar por ceros.
  2. **Actualización del estado recurrente:** $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}) \in \mathbb{R}^{b \times h}$.
  3. **Distribución del siguiente token:** $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}) \in \mathbb{R}^{b \times |\mathcal{V}|}$.

<!--en:517d60a2-->
- **Teacher forcing:** Durante el entrenamiento, la entrada del paso $t$ es siempre el **token de referencia** $x_t$ del corpus. Así, las $T$ pérdidas de entropía cruzada de una ventana se pueden evaluar en una sola pasada.

<!--en:31bbf4e0-->
::: {.slide title="¿Cómo se distribuyen los parámetros y las operaciones de punto flotante?"}

<!--en:e96758c3-->
[Recuento de parámetros y operaciones]{.kicker}

<!--en:19362e71-->
- **Modelo de referencia ($|\mathcal{V}| = 1{,}027, d = 64, h = 128$):** El modelo tiene $222{,}915$ parámetros y requiere $156{,}032$ operaciones de multiplicación y suma (MAC) por token.

<!--en:6698858e-->
- **La celda recurrente es pequeña ($11.1\%$ de los parámetros):** $\mathbf{W}_{\textrm{xh}}$ ($8{,}192$) y $\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}}$ ($16{,}512$) reúnen solo $24{,}704$ parámetros y representan el $15.8\%$ de las operaciones.

<!--en:7e7dfc01-->
- **Predominan las capas del tamaño del vocabulario ($88.9\%$ de los parámetros):** La tabla de embeddings $\mathbf{E}$ ($65{,}728$ parámetros, extracción mediante índices en $O(1)$) y la proyección de salida $\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$ ($132{,}483$ parámetros, $84.2\%$ de las operaciones de punto flotante) concentran la mayor parte de los parámetros y del cálculo.

<!--en:ffed11ca-->
::: {.slide title="Implementación de la celda recurrente desde cero"}

<!--en:c8bf2621-->
[Implementación desde cero]{.kicker}

<!--en:9115e713-->
`RNNScratch` inicializa $\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}} \sim \mathcal{N}(0, \sigma^2)$ con $\sigma = 0.01$. El radio espectral inicial es $\rho(\mathbf{W}_{\textrm{hh}}) \approx \sigma\sqrt{h} \approx 0.11$, lo que garantiza que la influencia del estado anterior se atenúe de forma estable al inicio. El bucle recorre el eje temporal, el primero de `inputs`, cuya forma es `(num_steps, batch_size, num_inputs)`:

<!--en:70f8ce36-->
::: {.slide title="Implementación de la celda recurrente desde cero (cont.)"}

<!--en:c8bf2621-2-->
[Implementación desde cero]{.kicker}

<!--en:e10119c5-->
::: {.slide title="Consulta de embeddings y proyección de salida por lotes"}

<!--en:e1ca47f7-->
[Clase que integra el modelo de lenguaje desde cero]{.kicker}

<!--en:d7067204-->
`RNNLMScratch` transpone el tensor de identificadores de token `X`: pasa de la forma `(b, T)`, con el lote en el primer eje, a `(T, b)`, con el tiempo en el primer eje. Con esos índices consulta la tabla `self.E`, inicializada a partir de $\mathcal{N}(0, 1)$. Luego ejecuta `self.rnn` y, con un solo producto matricial por lotes, proyecta todos los estados ocultos apilados de forma `(b, T, h)` en un tensor de logits de forma `(b, T, |V|)`:

<!--en:21d77543-->
::: {.slide title="Consulta de embeddings y proyección de salida por lotes (cont.)"}

<!--en:e1ca47f7-2-->
[Clase que integra el modelo de lenguaje desde cero]{.kicker}

<!--en:c9f625f4-->
**Comprobación básica de la perplejidad inicial:** Como $\mathbf{W}_{\textrm{hq}} \sim \mathcal{N}(0, 0.01^2)$ y $\mathbf{b}_{\textrm{q}} = \mathbf{0}$, el modelo sin entrenar produce logits cercanos a cero. Así se obtienen probabilidades cercanas al valor uniforme $1/|\mathcal{V}|$, una entropía cruzada de $\approx \log(1{,}027) = 6.93$ nats y una perplejidad inicial de $\approx 1{,}027$.

<!--en:0b186194-->
::: {.slide title="Recorte de gradientes por norma global para estabilizar las actualizaciones"}

<!--en:757b4dd3-->
[Protección frente a pasos de optimización excesivos]{.kicker}

<!--en:2d773ca4-->
- **Proyección radial sobre la bola:** La norma euclidiana global del gradiente $\|\mathbf{g}\|$ queda limitada a $\theta$ sin que cambie la dirección de la actualización. Así se evita que los picos poco frecuentes de la matriz jacobiana saquen los pesos de la cuenca de atracción.

<!--en:5aa28271-->
::: {.slide title="Entrenamiento de la RNN sencilla de referencia con recorte de gradientes"}

<!--en:8bdc3a27-->
[Entrenamiento del modelo de referencia y evaluación en bits por byte]{.kicker}

<!--en:1acf68fb-->
El modelo de referencia de 222 915 parámetros ($d = 64, h = 128$, sin dropout) se entrena con $50{,}000$ ventanas superpuestas de 32 tokens (`batch_size = 1024`) durante 10 épocas de SGD, con tasa de aprendizaje $\eta = 4$ y recorte de gradientes por norma global con umbral $\theta = 1$:

<!--en:0f733eff-->
- **Reinicio del estado en cada ventana:** Cada ventana de 32 tokens parte de $\mathbf{H}_0 = \mathbf{0}$, lo que limita la retropropagación a 32 pasos.

<!--en:16056a85-->
- **Convergencia:** Tras una primera época con altibajos, la perplejidad de validación baja de $1{,}027$ al intervalo aproximado de $85$ a $100$. Una perplejidad de $95$ equivale a $\log_2(95) / 2.78 \approx 2.36$ bits por byte. La pérdida de entrenamiento baja más deprisa a medida que el modelo, con sus 223 000 parámetros, se sobreajusta a los 50 000 tokens.

<!--en:dd764c09-->
::: {.slide title="Estudio de ablación: inestabilidad catastrófica sin recorte de gradientes"}

<!--en:041e3e39-->
[Por qué es esencial el recorte de gradientes]{.kicker}

<!--en:fcd810ea-->
Para aislar el efecto del recorte de gradientes, se entrenan tres instancias nuevas de exactamente el mismo modelo con $\eta = 4$ y sin recorte. Se trazan sus curvas de perplejidad de validación junto a la del modelo de referencia con recorte:

<!--en:7da81cf4-->
- **Picos pronunciados:** Sin el recorte con umbral $\theta = 1$, la explosión del gradiente provoca pasos que sacan los parámetros de la cuenca de atracción. En algunas ejecuciones, la perplejidad de validación se dispara muy por encima del nivel de $1{,}027$ del modelo sin entrenar.

<!--en:da3e44c7-->
- **Convergencia final poco fiable:** En la mayoría de las ejecuciones sin recorte con $\eta = 4$, la perplejidad final supera el doble de la del modelo con recorte.

<!--en:0d4aa0ef-->
::: {.slide title="Por qué las filas de embeddings con pocos aportes al gradiente apenas cambian con SGD"}

<!--en:d4759d1a-->
[Diagnóstico del cuello de botella al entrenar los embeddings con SGD]{.kicker}

<!--en:03bb7cbf-->
El desplazamiento euclidiano relativo $\|\mathbf{E}_{i,\textrm{final}} - \mathbf{E}_{i,\textrm{init}}\| / \|\mathbf{E}_{i,\textrm{init}}\|$, medido en cada una de las 1027 filas de $\mathbf{E}$ tras 10 épocas de SGD, revela un cuello de botella en la optimización:

<!--en:988550c2-->
- **Acumulación dispersa y densa de contribuciones al gradiente:** Los pesos densos $(\mathbf{W}_{\textrm{xh}}, \mathbf{W}_{\textrm{hh}}, \mathbf{W}_{\textrm{hq}})$ acumulan contribuciones de las $b \times T = 1{,}024 \times 32 = 32{,}768$ posiciones del minilote. En cambio, la fila de embeddings $\mathbf{E}_i$ recibe contribuciones *solo* de las pocas posiciones donde aparece el token $i$.

<!--en:2d97b70a-->
- **Por qué el SGD con tamaño de paso uniforme apenas modifica $\mathbf{E}$:** Al dividir el gradiente por $32{,}768$, las filas de los tokens de frecuencia baja o media reciben actualizaciones diminutas. En 10 épocas, cada fila se desplaza, en promedio, alrededor del $4\%$ de su longitud. Así, $\mathbf{E}$ funciona casi como una proyección aleatoria fija. Los optimizadores adaptativos como Adam ajustan el tamaño de paso de cada coordenada según el segundo momento del gradiente, por lo que $\mathbf{E}$ cambia con rapidez.

<!--en:f86eaf3c-->
- **Solución con SGD:** Ampliar la base de embeddings aleatorios ($d = 64 \to 512$) para que $\mathbf{W}_{\textrm{xh}}$ disponga de $8\times$ más características y añadir dropout (`emb_dropout = 0.1`, `dropout = 0.5`) para limitar el sobreajuste.

<!--en:fdbb9a50-->
::: {.slide title="Unos 2.1 bits por byte con embeddings más anchos y dropout"}

<!--en:7263ceb7-->
[Modelo más ancho con regularización]{.kicker}

<!--en:56062106-->
Al entrenar `RNNLMScratch` con $d = 512$, $h = 128$, `emb_dropout = 0.1` y `dropout = 0.5` ($740{,}355$ parámetros) en exactamente las mismas condiciones de SGD ($\eta = 4, \theta = 1$, 10 épocas), la perplejidad de validación se reduce en un tercio:

<!--en:8b74c607-->
- **Menor sobreajuste:** En comparación con el modelo de referencia sin regularización de $d = 64$, el dropout mantiene próximas las curvas de pérdida de entrenamiento y de validación. Tras 10 épocas, las pérdidas difieren en unos $0.3$ nats, frente a cerca de $1$ nat en el modelo de referencia.

<!--en:6a0ce83a-->
- **Mejora en validación:** La perplejidad de validación baja de $85\text{--}100$ a $\sim 60$. En bits por byte, esto equivale a pasar de $2.3\text{--}2.4$ a $\mathbf{\approx 2.1\text{ bpb}}$.

<!--en:f5b49679-->
::: {.slide title="Comparación de la RNN con modelos de n-gramas con suavizado de Kneser–Ney"}

<!--en:eb709ea0-->
[Modelo neuronal frente a modelos de referencia clásicos basados en recuentos]{.kicker}

<!--en:7cd6c4d9-->
¿Cómo se compara la RNN entrenada ($\approx 2.1$ bits por byte) con los modelos de $n$-gramas con suavizado de Kneser–Ney interpolado ($n = 2, 3, 4$)? Todos se entrenan con exactamente los mismos 50 000 tokens BPE y se evalúan en `val[32:]`.

<!--en:9bbd125c-->
- **Empate casi exacto en $\approx 2.1$ bits por byte:** La RNN con una ventana de 32 tokens obtiene casi el mismo resultado que el trigrama de Kneser–Ney ($2.09$ bits por byte) y el 4-grama ($2.08$ bits por byte), que solo consultan los 2 o 3 tokens anteriores, respectivamente.

<!--en:869ade2a-->
- **Errores complementarios (Mikolov et al., 2011):** Aunque el promedio de bits por byte es casi idéntico, cada modelo asigna mayor probabilidad que el otro a cerca de la mitad de los tokens de validación ($\approx 50\%$). La RNN usa representaciones semánticas continuas y Kneser–Ney distingue secuencias exactas de tokens. La mezcla $50/50$ de ambos, $0.5\,P_{\textrm{RNN}} + 0.5\,P_{\textrm{KN}}$, obtiene $\approx 0.06$ bits por byte menos que el trigrama por sí solo.

<!--en:3429193f-->
::: {.slide title="Análisis del horizonte efectivo de contexto de la RNN"}

<!--en:73a61aa9-->
[Por qué la RNN empató con el trigrama]{.kicker}

<!--en:e5c35f8b-->
Para entender el empate entre una red recurrente con 32 tokens de contexto y un modelo de trigramas, se representan los bits por byte en validación para cada posición $k \in \{1, \ldots, 32\}$ de la ventana. En la posición $k$, la predicción se condiciona a $k$ tokens de contexto:

<!--en:583234c1-->
- **Caída pronunciada con $k = 1 \to 2$ y posterior estabilización:** La pérdida de validación baja de $\approx 2.3$ bits por byte con 1 token de contexto a $\approx 2.14$ bits por byte con 2 tokens. Con 3 tokens disminuye entre $0.01$ y $0.02$ bits por byte más y luego **se mantiene en $\approx 2.12$ bits por byte desde la posición 4 hasta la 32**.

<!--en:f6962e48-->
- **Dos posibles causas que el experimento no distingue:** En la *optimización*, los gradientes se atenúan con cada paso hacia atrás (§{sec_bptt}). En cuanto a los *datos*, los modelos de Kneser–Ney se ajustan mediante recuentos y su mejora se estabiliza con la misma longitud de contexto ($2.24 \to 2.09 \to 2.08$ bits por byte para $n = 2, 3, 4$). Es posible que 50 000 tokens aporten poca información para predecir a partir de tokens más lejanos.

<!--en:16b90f70-->
::: {.slide title="Generación autorregresiva de texto y bucles en la decodificación voraz"}

<!--en:7ef1b2c5-->
[Inferencia y comportamiento durante la generación]{.kicker}

<!--en:fda9e23c-->
El método `predict` ejecuta primero un **bucle de preparación del estado con el prefijo**. Procesa uno a uno los tokens del prompt del usuario para obtener $\mathbf{H}_t$. Después ejecuta un **bucle de generación autorregresiva** que usa cada token elegido como entrada del paso siguiente:

<!--en:59633459-->
::: {.slide title="Generación autorregresiva de texto y bucles en la decodificación voraz (cont.)"}

<!--en:7ef1b2c5-2-->
[Inferencia y comportamiento durante la generación]{.kicker}

<!--en:ed338989-->
**Por qué la decodificación voraz (`temperature=0.0`) entra en bucle:** Tanto la actualización recurrente como $\operatorname*{argmax}_i o_i$ son funciones deterministas. Si coinciden exactamente el estado oculto $\mathbf{H}_t$ y el token de entrada con los de un paso anterior, se repite indefinidamente la misma secuencia de estados y tokens (§{sec_decoding}).

<!--en:1bfd8d04-->
::: {.slide title="Implementación concisa con los kernels de RNN del framework"}

<!--en:c8e3e606-->
[API de alto nivel de los frameworks]{.kicker}

<!--en:951e58f9-->
La capa de RNN integrada en el framework sustituye el bucle `for X in inputs:` de Python por un kernel fusionado:

<!--en:aca3e9b6-->
::: {.slide title="Implementación concisa con los kernels de RNN del framework (cont.)"}

<!--en:c8e3e606-2-->
[API de alto nivel de los frameworks]{.kicker}

<!--en:6239515a-->
`RNNLM` sustituye las capas implementadas desde cero por una capa de embedding y una capa densa integradas:

<!--en:734a4434-->
::: {.slide title="Verificación del entrenamiento y la perplejidad del RNNLM en su implementación concisa"}

<!--en:748522a6-->
[Equivalencia de resultados y reducción del tiempo de ejecución]{.kicker}

<!--en:c98e6cbc-->
Con la misma inicialización de pesos ($\mathcal{N}(0, 0.01^2)$ para los pesos de la celda y de la capa de salida, $\mathcal{N}(0, 1)$ para los embeddings), se reproducen la perplejidad de validación ($\sim 60$) y el ciclo de la decodificación voraz. La ejecución tarda una fracción del tiempo que requiere el bucle de Python:

<!--en:371888f4-->
::: {.slide title="Repaso de conceptos: formas, crecimiento del número de parámetros y horizonte de contexto"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:4c864519-->
Comprobar lo aprendido sobre cómo varía el número de parámetros de una RNN, las proyecciones por lotes y la combinación de predicciones de varios modelos:

<!--en:c7ca82ea-->
1. **Duplicación de la dimensión del estado oculto ($h: 128 \to 256$):** Si se duplica $h$ de $128$ a $256$ y se mantienen $d = 64$ y $|\mathcal{V}| = 1{,}027$, ¿por cuál de estos factores exactos ($1\times, 2\times, 4\times$) se multiplica el número de parámetros de (a) $\mathbf{E}$, (b) cada una de las matrices $\mathbf{W}_{\textrm{xh}}$ y $\mathbf{W}_{\textrm{hq}}$ y (c) $\mathbf{W}_{\textrm{hh}}$?

<!--en:c37d0441-->
2. **Proyección de entrada por lotes en entrenamiento frente a inferencia:** Durante el entrenamiento con teacher forcing en una ventana de $T = 32$ pasos, se puede calcular $\mathbf{X}_{1:T}\mathbf{W}_{\textrm{xh}}$ para los 32 pasos con un solo producto matricial antes de iniciar el bucle temporal. ¿Por qué *no* se puede aplicar esta optimización durante 32 pasos de generación autorregresiva de texto?

<!--en:197be394-->
3. **Por qué una mezcla 50/50 de probabilidades acota la sorpresa:** Supóngase que para el token $A$ se tienen $P_{\textrm{RNN}}(A) = 0.50$ y $P_{\textrm{KN}}(A) = 0.02$, mientras que para el token $B$ se tienen $P_{\textrm{RNN}}(B) = 0.02$ y $P_{\textrm{KN}}(B) = 0.50$. Comparar la sorpresa total en bits $-\log_2 P(A) - \log_2 P(B)$ de cada modelo por separado con la de su mezcla lineal $P_{\textrm{mix}} = \frac{1}{2}P_{\textrm{RNN}} + \frac{1}{2}P_{\textrm{KN}}$.

<!--en:3e03515d-->
::: {.slide title="Repaso de conceptos: formas, crecimiento del número de parámetros y horizonte de contexto (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:5d07996c-->
1. **(a) $1\times$** (el número de parámetros de $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ es independiente de $h$). **(b) $2\times$** (en $\mathbf{W}_{\textrm{xh}} \in \mathbb{R}^{d \times h}$ y $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$, el número de parámetros crece linealmente con $h$). **(c) $4\times$** (en $\mathbf{W}_{\textrm{hh}} \in \mathbb{R}^{h \times h}$, el número de parámetros crece de forma cuadrática, como $h^2$: $16{,}384 \to 65{,}536$).

<!--en:41ccc705-->
2. **Dependencia causal entre pasos sucesivos:** Durante la generación, el token de entrada $x_{t+1}$ solo se conoce al final del paso $t$, después de calcular el estado $\mathbf{H}_t$, obtener la proyección de salida $\mathbf{O}_t$ y muestrear $x_{t+1}$.

<!--en:201bf774-->
3. **Modelos por separado:** Cada modelo necesita $-\log_2(0.50) - \log_2(0.02) \approx 1.00 + 5.64 = 6.64\text{ bits}$. **Mezcla:** Con $P_{\textrm{mix}}(A) = P_{\textrm{mix}}(B) = 0.26$ se necesitan $2 \times (-\log_2 0.26) \approx 3.89\text{ bits}$. En este ejemplo se ahorran $2.75$ bits. En general, como $\frac{1}{2}(p+q) \ge \frac{1}{2}\max(p,q)$, la mezcla necesita a lo sumo $1$ bit más por token que el modelo que le asigna mayor probabilidad.

<!--en:a7226355-->
::: {.slide title="Resumen: los modelos de lenguaje con RNN de un vistazo"}

<!--en:408fcbdb-->
[Puntos clave de la sección]{.kicker}

<!--en:85e4e35f-->
| Componente o mecanismo | Expresión matemática | Formas ($b, T, d, h, \lvert\mathcal{V}\rvert$) | Aspectos computacionales y estadísticos clave |

<!--en:6420688d-->
| **Consulta de embeddings** | $\mathbf{X}_t = \mathbf{E}[\mathbf{x}_t] = \textrm{one\_hot}(\mathbf{x}_t)\mathbf{E}$ | $\mathbf{E}: (\lvert\mathcal{V}\rvert, d)$, $\mathbf{X}: (T, b, d)$ | Extracción mediante índices en $O(1)$ por fila. Con SGD, los gradientes dispersos hacen que las filas de los tokens poco frecuentes cambien lentamente |

<!--en:a53d8398-->
| **Actualización del estado recurrente** | $\mathbf{H}_t = \tanh(\mathbf{X}_t\mathbf{W}_{\textrm{xh}} + \mathbf{H}_{t-1}\mathbf{W}_{\textrm{hh}} + \mathbf{b}_{\textrm{h}})$ | $\mathbf{W}_{\textrm{xh}}: (d, h)$, $\mathbf{W}_{\textrm{hh}}: (h, h)$, $\mathbf{H}_t: (b, h)$ | $11\%$ de los parámetros del modelo de referencia. El estado ocupa $512$ bytes por secuencia para cualquier longitud $T$ |

<!--en:d2353111-->
| **Proyección de salida** | $\mathbf{O}_t = \mathbf{H}_t\mathbf{W}_{\textrm{hq}} + \mathbf{b}_{\textrm{q}}$, $\hat{\mathbf{P}}_{t+1} = \textrm{softmax}(\mathbf{O}_t)$ | $\mathbf{W}_{\textrm{hq}}: (h, \lvert\mathcal{V}\rvert)$, $\mathbf{O}: (b, T, \lvert\mathcal{V}\rvert)$ | $59\%$ de los parámetros del modelo de referencia y $84\%$ de las operaciones de multiplicación y acumulación por token. Ambas cantidades crecen en proporción a $\lvert\mathcal{V}\rvert$ |

<!--en:fc9ff7c6-->
| **Recorte de gradientes por norma global** | $\mathbf{g} \leftarrow \min(1, \theta / \|\mathbf{g}\|)\mathbf{g}$ | Norma global $\|\mathbf{g}\|$ calculada sobre el gradiente de todos los parámetros de $\Theta$ | Con una tasa de aprendizaje de $\eta = 4$, limita las actualizaciones de los pesos cuando el crecimiento de las matrices jacobianas produce picos en el gradiente |

<!--en:89b1cd36-->
| **Horizonte efectivo de contexto** | Pérdida en la posición $k \in \{1, \ldots, 32\}$ de la ventana | Se mantiene en $\approx 2.12$ bits por byte para $k \ge 4$ | La RNN básica con activación $\tanh$ iguala al modelo de 3-gramas con suavizado de Kneser–Ney. Solo aprovecha los últimos 2-3 tokens (por la atenuación de los gradientes, la escasez de datos o ambas causas) |
