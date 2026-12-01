<!--en:8e3f998d-->
# Optimización en la práctica

<!--en:060e9ca8-->
En los experimentos a pequeña escala de las secciones anteriores, cada ejecución de entrenamiento duraba unos segundos. Así podíamos recorrer cuadrículas de tasas de aprendizaje (en inglés, learning rates) y repetir una ejecución si una actualización provocaba la divergencia. En producción, una sola ejecución puede durar días o semanas, por lo que hay que fijar de antemano la mayoría de los ajustes. Sin protección, un solo pico del gradiente puede echar a perder horas de trabajo. El checkpoint final no debe depender de la elección aleatoria del último minilote (en inglés, minibatch).

<!--en:39b19ec8-->
Incluso a escalas extremas, el entrenamiento fiable se apoya en tres prácticas. Por ejemplo, PaLM, un modelo de $540$ mil millones de parámetros, se entrenó con $6{,}144$ chips TPU. Pese a que se aplicó el recorte de gradientes (en inglés, gradient clipping), la pérdida registró unos $20$ picos repentinos :cite:`chowdhery2022palm`. Las tres prácticas son las siguientes:

<!--en:01e4dbf6-->
1. **Protección frente a inestabilidades transitorias:** El **recorte de gradientes** por norma global (véase la :numref:`sec_rnn-scratch`) limita la longitud de los pasos anómalos del SGD y protege el acumulador del segundo momento de AdamW, $\mathbf{v}_t$, frente a picos transitorios del gradiente. El procedimiento de recuperación complementa el recorte y permite reanudar el entrenamiento desde un checkpoint anterior.

<!--en:9253ca9b-->
2. **Suavizado de los iterados:** Mantener una **media móvil exponencial (EMA)** (en inglés, exponential moving average) de los pesos del modelo elimina las fluctuaciones de alta frecuencia dentro de la bola de ruido (en inglés, noise ball) sin necesidad de reducir la tasa de aprendizaje hasta cero.

<!--en:c96c8651-->
3. **Calibración sistemática mediante ensayos breves:** Elegimos el tamaño del lote (en inglés, batch size) según el throughput del dispositivo y $b_{\text{noise}}$ (véase la :numref:`sec_batch_size`). Usamos valores predeterminados del optimizador que han dado buenos resultados en la práctica. Calibramos la tasa de aprendizaje máxima en un ensayo breve que abarca el $10\%$ de los pasos previstos. Después ejecutamos el programa completo con calentamiento y decaimiento (véase la :numref:`sec_scheduler`).

<!--en:b4c5e360-->
En esta sección examinamos las tres prácticas y las combinamos en una configuración de extremo a extremo. La aplicamos a un modelo de $3.3$ millones de parámetros y $4$ bloques, `TinyLM`, cuyos hiperparámetros aún no hemos ajustado.

<!--en:87bd8eb7-->
## Recorte de gradientes y recuperación tras un pico

<!--en:36d967f9-->
Como vimos para las redes recurrentes en la :numref:`sec_rnn-scratch`, el **recorte de gradientes** por norma global concatena los gradientes de todos los parámetros en un solo vector $\mathbf{g}$. Cada vez que su norma euclidiana $\|\mathbf{g}\|_2$ supera un umbral $\theta$, se cambia la escala del vector:

<!--en:2fab7803-->
Como el factor de escala $\theta / \|\mathbf{g}\|_2$ es el mismo para todas las capas, el recorte conserva la dirección del gradiente conjunto y limita a $\theta$ la norma euclidiana del gradiente que recibe el optimizador.

<!--en:349acad3-->
### El recorte como protección o como freno constante

<!--en:dae9801e-->
En la :numref:`sec_adam`, al entrenar `TinyLM` con SGD con momentum de $0.9$, la pérdida divergió a `inf` con $\eta = 1.0$ en los primeros $20$ pasos. ¿Es $\eta = 1.0$ una tasa demasiado alta en toda la superficie de la función de pérdida o solo durante la fase transitoria inicial, cuando los pesos recién inicializados producen gradientes grandes? Primero cargamos el flujo de datos de `WikiText103` ($b = 64$, longitud de ventana de $64$):

<!--en:fee13756-->
A continuación, `run(seed, lr, max_norm)` entrena `TinyLM` durante $2{,}000$ pasos de SGD con momentum de $0.9$ y un umbral de recorte de `max_norm`. La función devuelve la pérdida y la norma del gradiente antes del recorte para cada paso:

<!--en:743056b6-->
Probamos ahora las combinaciones $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ con dos semillas. Registramos en cuántos pasos se activa el recorte ($\|\mathbf{g}_t\|_2 > \theta$), el último paso en que se activa y la mediana de la norma del gradiente:

<!--en:4e44306d-->
Con $\eta = 1.0$ y un umbral de $\theta = 1.0$, el recorte solo se activa en unas decenas de pasos iniciales, todos anteriores al paso $50$. Durante los $1{,}950$ pasos restantes, la mediana de la norma del gradiente es de $\sim 0.25$ y el recorte no vuelve a activarse. Así se evita que la pérdida llegue a `inf` y se consigue reducirla a $\sim 1.61\text{--}1.64$ nats. Aquí el recorte actúa como **protección**. Se activa en $<2\%$ de los pasos para evitar que la pérdida se dispare durante la fase transitoria inicial y controlar el ruido del gradiente cuando su distribución tiene colas pesadas :cite:`Zhang.Karimireddy.Veit.ea.2020`. En cambio, con $\eta = 3.0$, el recorte se activa en cada paso mientras la norma del gradiente sigue siendo finita. Aun así, el entrenamiento fracasa. La pérdida se estanca en $100\text{--}200$ nats o llega a `inf` por desbordamiento. Cuando el recorte actúa continuamente como **freno**, la tasa de aprendizaje $\eta$ es demasiado alta :cite:`Godbole.Dahl.Gilmer.ea.2023`. En la práctica, fije $\theta$ en torno a $3\text{--}5\times$ la mediana de la norma del gradiente en régimen estacionario (por lo general, $\theta = 1.0$). Vigile la fracción de pasos en que se activa el recorte.

<!--en:261fb223-->
### Recorte con AdamW y procedimiento de recuperación tras un pico

<!--en:b20c82c5-->
Con AdamW (:numref:`sec_adam`), un solo gradiente anómalo $g \gg \sqrt{v_{t-1}}$ ya produce un paso de longitud a lo sumo $\eta(1-\beta_1)/\sqrt{1-\beta_2}$ ($\approx 3.2\,\eta$ con $\beta_2 = 0.999$ o $0.45\,\eta$ con $\beta_2 = 0.95$). Como el paso inmediato ya está acotado, **el recorte con AdamW protege el estado del segundo momento $\mathbf{v}_t$**. Sin recorte, un pico de $100\times$ la magnitud habitual del gradiente aporta $(1-\beta_2) \times 10^4$ veces el cuadrado del gradiente habitual a $v_t$. Esto eleva el denominador $\sqrt{\hat{v}_t}$ y paraliza el aprendizaje durante los siguientes $\sim 1/(1-\beta_2)$ pasos ($1{,}000$ pasos con $\beta_2 = 0.999$ y $20$ pasos con $\beta_2 = 0.95$).

<!--en:a9c6171a-->
A veces la pérdida presenta un pico repentino pese al recorte de gradientes y al uso de regularizadores auxiliares de los logits como la pérdida $z$ de PaLM, $10^{-4}\log^2(\sum_j e^{o_j})$ (véase el ejercicio :exref:`ex_practice-logit-drift`). En ese caso, el procedimiento habitual :cite:`chowdhery2022palm,zhang2022opt` consiste en **volver a un checkpoint guardado $\sim 100$ pasos antes del pico y omitir los $200\text{--}500$ minilotes que rodean al que lo desencadenó**. Para ello, hay que guardar checkpoints a intervalos regulares. Cada checkpoint debe incluir los pesos del modelo, los momentos del optimizador $(\mathbf{m}_t, \mathbf{v}_t)$, el contador de pasos del programa de la tasa de aprendizaje y el cursor del flujo de datos.

<!--en:d7a7e8d2-->
## Promedio de pesos (EMA)

<!--en:6ff92b20-->
Con una tasa de aprendizaje distinta de cero, incluso si es constante, los iterados estocásticos fluctúan continuamente alrededor del óptimo dentro de la bola de ruido (:numref:`sec_sgd`). Allí, un modo de curvatura $\lambda_{\text{curv}}$ tiene un tiempo de autocorrelación de $\sim 1/(\eta\lambda_{\text{curv}})$ pasos. Al mantener una **media móvil exponencial (EMA)** $\bar{\mathbf{x}}_t$ de los parámetros actuales $\mathbf{x}_t$ con un coeficiente de decaimiento $\alpha \in [0.99, 0.9999]$ :cite:`Polyak.Juditsky.1992`,

<!--en:c4f42261-->
promediamos los parámetros sobre una ventana de los últimos $1/(1-\alpha)$ pasos. Así se cancelan las fluctuaciones de la bola de ruido al evaluar el modelo sin alterar la trayectoria de los parámetros durante el entrenamiento.

<!--en:4696c73e-->
Comparamos el SGD a tasa constante ($\eta = 0.3$), con y sin EMA de los pesos, con el decaimiento cosenoidal de la tasa de aprendizaje. Para la EMA usamos $\alpha = 0.999$, con una ventana de $1{,}000$ pasos ($\approx 4.2$ épocas), y empezamos a calcularla después de la época $5$ para evitar el desfase inicial. En todos los casos entrenamos durante $15$ épocas ($3{,}525$ pasos) con `FashionCNN`. Primero cargamos `FashionMNIST` ($b = 256$) y definimos la función auxiliar `test_acc` para calcular la exactitud de validación:

<!--en:6b98a3f9-->
A continuación, definimos la función auxiliar `warmup_cosine` para la programación de la tasa de aprendizaje y una EMA de los pesos:

<!--en:a5506f4b-->
En PyTorch, `torch.optim.swa_utils.AveragedModel` mantiene la EMA de los pesos. Aquí solo hace falta definir la función que programa la tasa de aprendizaje.

<!--en:1e8688a2-->
`ema_of_weights` es una transformación de optax que mantiene la EMA en el estado del optimizador. La función `averaged` clona el modelo con esos pesos.

<!--en:f6379990-->
El bucle de entrenamiento `train_fashion` ejecuta el SGD sin momentum con la tasa que indica `schedule(t)` durante `num_epochs=15` épocas. Al final de cada época registra la exactitud en el conjunto de prueba reservado, tanto con los pesos actuales como con su EMA (que se empieza a calcular en la época `start=5`):

<!--en:5b76685d-->
Ejecutamos `train_fashion` con dos semillas, tanto con una tasa de aprendizaje constante ($\eta = 0.3$) como con decaimiento cosenoidal ($\eta: 0.3 \to 0$). Comparamos el intervalo de exactitudes obtenidas con los pesos actuales en las últimas cinco épocas con la exactitud final de la EMA:

<!--en:5d7c9265-->
Representamos la exactitud de prueba época por época para la primera semilla. Así vemos cómo la EMA con tasa de aprendizaje constante elimina de la curva las fluctuaciones asociadas a la bola de ruido.

<!--en:abd3eb0a-->
Con una tasa de aprendizaje constante, la exactitud de prueba con los pesos actuales fluctúa dentro de una banda de unos pocos puntos porcentuales durante las últimas cinco épocas. En ocasiones, la variación es mucho mayor por el mal resultado de una sola época. Con la EMA de los pesos, la exactitud sube gradualmente por la parte alta de la banda hasta aproximadamente el $91\%$. Así iguala la exactitud final del entrenamiento con decaimiento cosenoidal sin reducir en ningún momento la tasa de aprendizaje. Por tanto, durante la meseta de un programa WSD, la EMA de los pesos aproxima el resultado de una rama de enfriamiento sin pasos adicionales (véase la :numref:`subsec_scheduler-branching`). En los modelos de lenguaje, promediar los pesos durante la meseta recupera solo parte de la mejora que aporta el enfriamiento :cite:`Hagele.Bakouch.Kosson.ea.2024`.

<!--en:4458ad3a-->
## Ejemplo de configuración de extremo a extremo

<!--en:a5efbb5a-->
Reunimos lo aprendido en el capítulo para configurar una ejecución de entrenamiento de $3{,}000$ pasos. Usamos la variante de $4$ bloques, anchura $256$ y $4$ cabezas de atención de `TinyLM` ($3.3$ millones de parámetros), cuyos hiperparámetros aún no hemos ajustado. La :numref:`tab_practice_recipes` resume las configuraciones publicadas de los optimizadores para cuatro ejecuciones de preentrenamiento de modelos de frontera. La :numref:`tab_practice_symptoms` ofrece una tabla de consulta que relaciona cada síntoma observado en los registros de entrenamiento con su medida correctiva.

<!--en:d46501c2-->
:Configuraciones publicadas de los optimizadores para cuatro ejecuciones de preentrenamiento de modelos de lenguaje de gran tamaño.

<!--en:34906255-->
| Modelo | Optimizador | $\beta_1, \beta_2$ | Tasa de aprendizaje máxima y programación | Calentamiento | Umbral de recorte $\theta$ | Decaimiento de pesos $\lambda$ | Tamaño del lote |

<!--en:f972e312-->
| Llama 3 405B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` | AdamW | — | $8{\times}10^{-5}$, decaimiento cosenoidal hasta $8{\times}10^{-7}$ | 8000 pasos | — | — | aumento gradual de 4 millones $\to$ 16 millones de tokens |

<!--en:6db75bf6-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | AdamW | 0.9, 0.95 | $2.2{\times}10^{-4}$, WSD con decaimiento cosenoidal hasta $2.2{\times}10^{-5}$ | 2000 pasos | 1.0 | 0.1 | aumento gradual de 3072 $\to$ 15 360 secuencias |

<!--en:00aefb2f-->
| OLMo 2 7B :cite:`OLMo.2025` | AdamW | 0.9, 0.95 | $3{\times}10^{-4}$, decaimiento cosenoidal hasta $3{\times}10^{-5}$ | 2000 pasos | 1.0 | 0.1 (se excluyen los embeddings) | 1024 secuencias |

<!--en:747ef2b9-->
| Kimi K2 :cite:`Kimi.Team.2025` | MuonClip | — | $2{\times}10^{-4}$, WSD con decaimiento cosenoidal hasta $2{\times}10^{-5}$ | 500 pasos | — | 0.1 | 67 millones de tokens |

<!--en:0d0dc48b-->
:Diagnóstico de fallos de optimización a partir de las métricas registradas (pérdida, norma del gradiente antes del recorte, fracción de pasos en que se activa el recorte y tamaño de paso relativo $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$).

<!--en:4e72506d-->
| Síntoma registrado | Diagnóstico | Medida correctiva principal |

<!--en:46cd5967-->
| La pérdida diverge en los primeros pasos y la norma del gradiente se dispara | El tamaño de paso supera el límite $2/L$ que impone la agudeza local inicial | Añadir calentamiento lineal o recorte de gradientes por norma global |

<!--en:8cb1edae-->
| Con Adam, la pérdida se estanca en un valor alto y los cambios relativos iniciales de los pesos son $>10\%$ | El paso de arranque en frío deteriora la inicialización | Añadir calentamiento lineal ($1\%\text{--}5\%$ de los pasos) |

<!--en:485f3061-->
| Con Adam, la pérdida sigue estancada en un valor alto incluso después del calentamiento | La tasa de aprendizaje máxima $\eta_0$ es demasiado alta | Reducir $\eta_0$ a un valor $2\text{--}3\times$ menor |

<!--en:9be8f6a7-->
| El recorte se activa en $>20\%\text{--}50\%$ de los pasos a lo largo de todo el entrenamiento | El recorte actúa como freno constante | Reducir $\eta_0$ antes de ajustar $\theta$ |

<!--en:770325ae-->
| La pérdida alcanza pronto una meseta con alta varianza entre pasos consecutivos | Bola de ruido en régimen estacionario con el valor actual de $\eta / b$ | Llevar la tasa a cero ($\eta_t \to 0$), evaluar el modelo con la EMA de los pesos o aumentar $b$ |

<!--en:0d0cd917-->
| La pérdida disminuye de manera uniforme y con pendiente constante hasta el último paso | El presupuesto de recorrido $B_T$ es insuficiente | Aumentar la tasa máxima $\eta_0$ o el número total de pasos $T$ |

<!--en:e983568b-->
A partir de la :numref:`tab_practice_recipes`, elegimos los siguientes ajustes para la versión de $3.3\text{M}$ parámetros de `TinyLM`:

<!--en:3669c16f-->
1. **Tamaño del lote:** $b = 256$ secuencias. Con este tamaño se satura el throughput del hardware. El tamaño del lote es comparable a la escala del ruido del gradiente tras el calentamiento ($b_{\text{noise}} \sim 100\text{--}200$).

<!--en:7c87a104-->
2. **Optimizador y medidas de protección:** Usamos AdamW con $(\beta_1, \beta_2) = (0.9, 0.95)$ y aplicamos el decaimiento desacoplado de pesos con $\lambda = 0.1$ solo a las matrices 2D de las capas ocultas (véase la :numref:`subsec_adamw-what-not-to-decay`). Aplicamos el recorte de gradientes por norma global con umbral $\theta = 1.0$ y calculamos una EMA de los pesos con ventana corta ($\alpha = 0.995$).

<!--en:c44b9075-->
3. **Calibración de la tasa de aprendizaje máxima:** En tres ensayos de $300$ pasos cada uno (el $10\%$ del entrenamiento), probamos las tasas $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$. La mejor es $\eta_0 = 3 \times 10^{-3}$. Con ella, el recorte se activa en $<5\%$ de los pasos, lo que confirma que, con $\theta = 1.0$, el recorte sirve solo de protección.

<!--en:7c368a3b-->
4. **Programación de la tasa de aprendizaje:** Aplicamos un calentamiento lineal de $60$ pasos (el $2\%$ de $T = 3{,}000$) seguido de un decaimiento cosenoidal hasta cero. La pérdida de validación queda $0.05\text{--}0.06$ nats por debajo de la obtenida con la configuración de referencia con tasa constante. La dispersión entre semillas es de $<0.01$ nats.

<!--en:aa305fa2-->
Primero definimos `tiny_lm(seed)` para crear la variante de $4$ bloques, anchura $256$ y $4$ cabezas de atención de `TinyLM`. También definimos `sample_lm(b)` para extraer ventanas al azar del texto de entrenamiento y estimar la escala de ruido:

<!--en:46534a27-->
La función de entrenamiento `train(seed, schedule, num_steps)` configura AdamW con $(\beta_1, \beta_2) = (0.9, 0.95)$ y un decaimiento de pesos de $0.1$ que solo se aplica a las matrices 2D, salvo las de embeddings. Incorpora el recorte de gradientes por norma global (`max_norm=1.0`) y la EMA de los pesos (`alpha=0.995`). Devuelve las pérdidas, el modelo con los pesos actuales, el modelo con los pesos promediados y la fracción de pasos en que se activa el recorte:

<!--en:1ed556d6-->
Con $b = 256$, medimos la escala de ruido en la inicialización con `d2l.noise_scale`. Hacemos tres ensayos de $300$ pasos cada uno (el $10\%$ del entrenamiento) con $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ para elegir la tasa de aprendizaje máxima `peak`. Para la tasa elegida, volvemos a estimar la escala de ruido con `noise_scale` tras $300$ pasos:

<!--en:b2f61dd7-->
Por último, completamos el entrenamiento de $3{,}000$ pasos con dos semillas. Para cada semilla, evaluamos los pesos actuales obtenidos con el programa elegido (`warmup_cosine(peak, 60, 3000)`) y su EMA. Comparamos ambos resultados con los de la configuración de referencia con tasa constante `peak`:

<!--en:30ac03ff-->
## Resumen

<!--en:9fcc0871-->
El **recorte de gradientes por norma global** ($\mathbf{g} \leftarrow \min(1, \theta/\|\mathbf{g}\|_2)\mathbf{g}$) sirve de **protección** cuando se activa en una pequeña fracción de los pasos ($<5\%$), al inicio o ante anomalías. Así evita la divergencia inicial con SGD y protege el búfer del segundo momento de AdamW, $\mathbf{v}_t$, frente a los picos del gradiente. Si el recorte se activa de forma continua, la tasa $\eta$ es demasiado alta y el recorte se ha convertido en un **freno**. La **media móvil exponencial (EMA)** de los pesos del modelo ($\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$) suaviza las fluctuaciones de la bola de ruido en régimen estacionario sin modificar la trayectoria de los pesos actuales. En entrenamientos con tasa constante, iguala la exactitud que se obtiene con un decaimiento cosenoidal completo. Para entrenar a gran escala de forma fiable, elegimos tamaños de lote que saturen el throughput del hardware y estén cerca de $b_{\text{noise}}$. Usamos AdamW con $(\beta_1, \beta_2) = (0.9, 0.95)$ y aplicamos el decaimiento desacoplado de pesos con $\lambda = 0.1$ solo a las matrices de pesos 2D. Fijamos el umbral del recorte por norma global en $\theta = 1.0$ y calibramos la tasa de aprendizaje máxima en ensayos cortos. Aplicamos un calentamiento lineal y un enfriamiento con decaimiento cosenoidal o con la fase de decaimiento de WSD.

<!--en:2294243a-->
## Ejercicios

<!--en:235de320-->
1. [code] **Regímenes de recorte: protección frente a freno.** Haga un barrido de valores de $\theta \in \{0.01, 0.1, 0.5, 1.0, 4.0, \infty\}$ con $\eta = 1.0$ mediante `run` en `TinyLM`. Registre la pérdida final y la fracción de pasos en que se activa el recorte. Compare los resultados con los que obtiene al sustituir el recorte por un calentamiento lineal de $20$ pasos o de $100$ pasos.
   :exlabel:`ex_practice-clipping-regimes`

<!--en:49367563-->
1. **Deriva de los logits de la función softmax y pérdida $z$ de PaLM.** Considere los logits de salida $\mathbf{o} \in \mathbb{R}^V$ y la función de partición $Z = \sum_{j=1}^V e^{o_j}$. Demuestre que los componentes del gradiente de la entropía cruzada suman cero ($\mathbf{1}^\top \nabla_{\mathbf{o}}\ell_{\text{CE}} = 0$). Demuestre también que añadir la penalización auxiliar $10^{-4}\log^2 Z$ :cite:`chowdhery2022palm` introduce un gradiente restaurador $2 \times 10^{-4}(\log Z)\,\mathbf{p}$ que acerca $\log Z$ a $0$ sin alterar la invariancia de $\mathbf{p} = \operatorname{softmax}(\mathbf{o})$ ante un desplazamiento uniforme de los logits.
   :exlabel:`ex_practice-logit-drift`

<!--en:d24be433-->
1. [code] **Ventana y época de inicio de la EMA de los pesos.** Haga un barrido de valores del coeficiente de decaimiento de la EMA $\alpha \in \{0.9, 0.99, 0.999, 0.9999\}$ y de la época de inicio `start` $\in \{0, 5, 10\}$ en `train_fashion` con una tasa constante $\eta = 0.3$. Relacione las trayectorias de la exactitud con la duración de la ventana efectiva $1/(1-\alpha)$ expresada en épocas.
   :exlabel:`ex_practice-averaging-window`

<!--en:c5909aa5-->
1. [code] **Estudio de ablación de la configuración del ejemplo.** ● Con la variante de $4$ bloques y anchura $256$ de `TinyLM` que usa `train`, pruebe cada variante con dos semillas. (a) Compare el decaimiento lineal tardío de WSD con el decaimiento cosenoidal. (b) Elimine el calentamiento o el recorte de gradientes por separado. (c) Cambie la tasa de aprendizaje máxima a $10^{-3}$ o a $10^{-2}$. (d) Evalúe la EMA de los pesos de la configuración de referencia con tasa constante para $\alpha \in \{0.995, 0.999\}$.
   :exlabel:`ex_practice-worked-configuration`

<!--en:aafc6861-->
[Discusiones](https://d2l.discourse.group/t/36767)

<!--en:3d62da30-->
Diagnóstico y configuraciones prácticas de optimización<br>**recorte de gradientes por norma global · protección frente a freno · recuperación tras picos con AdamW · EMA de los pesos · configuración de extremo a extremo**

<!--en:3fe1acab-->
::: {.slide title="Tres pilares del preentrenamiento en producción"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:81ff8147-->
- **1. Protección frente a inestabilidades transitorias:** El recorte por norma global ($\theta = 1.0$) evita que el SGD diverja al inicio en zonas de alta curvatura y protege el acumulador del segundo momento $\mathbf{v}_t$ de AdamW frente a picos del gradiente. Se combina con $\beta_2 = 0.95$ y la recuperación desde un checkpoint anterior.

<!--en:ce8b0df6-->
- **2. Suavizado de los iterados (EMA de los pesos):** La media móvil exponencial de los pesos actuales elimina las fluctuaciones de la bola de ruido en la fase final sin necesidad de aplicar el decaimiento $\eta_t \to 0$.

<!--en:01eae6e3-->
- **3. Calibración con ensayos breves:** Calibrar la tasa de aprendizaje máxima $\eta_0$ y $b_{\text{noise}}$ durante el $10\%$ de los pasos ($300$ de $3{,}000$) antes de iniciar la ejecución completa.

<!--en:c92723d8-->
::: {.slide title="Recorte de gradientes por norma global: un límite que conserva la dirección"}

<!--en:8f9cfca1-->
[Funcionamiento del recorte]{.kicker}

<!--en:096e6590-->
El recorte de gradientes por norma global concatena los gradientes de todos los parámetros en un único vector $\mathbf{g} \in \mathbb{R}^d$ y cambia su escala cada vez que su norma euclidiana $\|\mathbf{g}\|_2$ supera un umbral $\theta > 0$:

<!--en:48e67730-->
- **Conserva las magnitudes relativas entre capas:** El recorte elemento a elemento puede distorsionar la dirección del gradiente de cada capa hasta convertirla en la de un vector de signos. En cambio, el recorte por norma global multiplica el gradiente de cada parámetro por el mismo escalar $\theta / \|\mathbf{g}\|_2 < 1$.

<!--en:f618c7fc-->
- **Acota la longitud del paso de SGD:** Con el SGD sin momentum, la norma euclidiana de cada actualización de parámetros es como máximo $\eta\theta$.

<!--en:f72a19f7-->
::: {.slide title="Prueba de dos hipótesis sobre la divergencia del SGD con η = 1.0"}

<!--en:4bc3ab9a-->
[Experimento: protección frente a freno]{.kicker}

<!--en:be0ef14f-->
- ¿Por qué el SGD con momentum ($\beta = 0.9$) logró entrenar `TinyLM` con $\eta = 0.3$ pero divergió en los primeros $20$ pasos con $\eta = 1.0$?

<!--en:87fb9e83-->
- **Hipótesis A (agudeza inicial transitoria):** La tasa $\eta = 1.0$ solo es excesiva al inicio. El recorte con $\theta = 1.0$ se activa en las **primeras decenas de pasos** y después deja de intervenir (**protección**).

<!--en:62dc0546-->
- **Hipótesis B (tasa de aprendizaje excesiva en toda la superficie):** La tasa $\eta$ supera $2/L$ en todo punto. El recorte se activa en **casi todos los pasos** ($>50\text{--}100\%$, **freno constante**).

<!--en:ec703f37-->
::: {.slide title="El recorte se activa en menos del 2 % de los pasos y evita la divergencia con η = 1.0"}

<!--en:10b5deac-->
[Diagnóstico empírico del recorte en TinyLM]{.kicker}

<!--en:3a478c34-->
- Los ensayos de $2{,}000$ pasos para cada combinación $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$ con dos semillas confirman la **hipótesis A** para $\eta = 1.0$:
  - **Con $\eta = 1.0, \theta = \infty$:** La pérdida diverge a `inf` en los primeros $20$ pasos.
  - **Con $\eta = 1.0, \theta = 1.0$ (protección):** El recorte se activa en solo **$14\text{--}17$ pasos (todos antes del paso $30$)** y en ninguno de los $1{,}970$ restantes (mediana de la norma: $\|\mathbf{g}_t\|_2 \approx 0.25$). La pérdida baja a **$1.61\text{--}1.63$ nats**, por debajo de la obtenida sin recorte con $\eta = 0.3$.
  - **Con $\eta = 3.0, \theta = 1.0$ (freno):** El recorte se activa en **cada paso** hasta que la pérdida se desborda o se estanca por encima de $100$ nats.

<!--en:302a8528-->
::: {.slide title="Cómo distinguir la protección del freno en los registros de entrenamiento"}

<!--en:9d552a1e-->
[Ajuste del umbral de recorte θ]{.kicker}

<!--en:9e916c15-->
- **Recorte que sirve de protección ($\eta = 1.0, \theta = 1.0$):**
  - Se activa en **$<2\%\text{--}5\%$ de los pasos** (durante la fase transitoria inicial o ante picos aislados). En régimen estacionario, la mediana de la norma del gradiente cumple $\|\mathbf{g}_t\|_2 \approx 0.25 \approx \theta/4$.

<!--en:65914da3-->
- **Freno constante ($\eta = 3.0, \theta = 1.0$):**
  - Se activa en **$>50\%\text{--}100\%$ de los pasos**, de modo que el optimizador pasa a aplicar un descenso normalizado con paso fijo.

<!--en:bcd57174-->
- **Regla práctica:** Si el recorte se activa en $>20\%\text{--}50\%$ de los pasos, **reducir primero la tasa de aprendizaje $\eta$** antes de ajustar $\theta$.

<!--en:ea97656f-->
::: {.slide title="Por qué el recorte de gradientes protege el segundo momento v_t en AdamW"}

<!--en:6f43d5c0-->
[Dinámica de los picos de gradiente en AdamW]{.kicker}

<!--en:75cdb908-->
- **El paso inmediato ya está acotado:** En AdamW, un pico $g_t \gg \sqrt{v_{t-1}}$ afecta tanto a $\mathbf{m}_t$ como a $\sqrt{\mathbf{v}_t}$. Por tanto, la magnitud del paso cumple $|\Delta x_t| \approx \eta\frac{1-\beta_1}{\sqrt{1-\beta_2}} \le 3.16\eta$.

<!--en:8b30696d-->
- **El recorte protege el estado $\mathbf{v}_t$ que determina el denominador:**
  - Sin recorte, un pico de $100\times$ la magnitud habitual aporta $(1-\beta_2)10^4$ veces el cuadrado del gradiente habitual a $v_t$. Con $\beta_2 = 0.999$, $v_t$ aumenta hasta $11\times$ su valor habitual. La tasa de aprendizaje efectiva cae inicialmente al $30\%$ de su valor y el efecto del pico persiste durante unos **$2{,}300$ pasos**.
  - Con un umbral de $\theta = 4\times$ la mediana de la norma, el aporte queda por debajo del $2\%$. Con **$\beta_2 = 0.95$**, la recuperación tarda $20\times$ menos ($\sim 120$ pasos).

<!--en:a3db385c-->
::: {.slide title="Recuperación tras un pico y pérdida z de la función softmax"}

<!--en:661cfd78-->
[Recuperación ante inestabilidades en pleno entrenamiento]{.kicker}

<!--en:d77d8557-->
- **Por qué surgen picos en pleno entrenamiento (PaLM, Chowdhery et al., 2022):** Se producen cuando los parámetros están cerca del límite de estabilidad y se procesa un lote de datos anómalo concreto.

<!--en:837bfb9f-->
- **Protocolo de recuperación:**
  1. **Volver** a un checkpoint guardado $\sim 100$ pasos antes del pico (restaurar los pesos, $\mathbf{m}_t, \mathbf{v}_t$ y el contador de pasos $t$).
  2. **Omitir** los $200\text{--}500$ minilotes en torno al pico.

<!--en:d11d8b7f-->
- **Pérdida $z$ de la función softmax ($10^{-4}\log^2 Z$):** Acerca a cero el logaritmo de la función de partición ($\log Z \to 0$) mediante el gradiente restaurador $2{\times}10^{-4}(\log Z)\mathbf{p}$. Se conserva la invariancia de $\mathbf{p}$ ante un desplazamiento uniforme de los logits.

<!--en:1fbb1496-->
::: {.slide title="Promedio de pesos (EMA): suavizado de las fluctuaciones en la bola de ruido"}

<!--en:adb5b7fb-->
[Promedio de iterados de Polyak-Ruppert]{.kicker}

<!--en:676ebd52-->
- Con cualquier tasa de aprendizaje $\eta$ distinta de cero, los pesos actuales $\mathbf{x}_t$ representan una sola realización aleatoria dentro de la bola de ruido en régimen estacionario (§{sec_sgd}).

<!--en:044b8a13-->
- La **media móvil exponencial (EMA)** $\bar{\mathbf{x}}_t$ de los parámetros actuales, con coeficiente de decaimiento $\alpha \in [0.99, 0.9999]$ (Polyak y Juditsky, 1992), se actualiza en cada paso:
  $$\bar{\mathbf{x}}_t = \alpha\,\bar{\mathbf{x}}_{t-1} + (1 - \alpha)\,\mathbf{x}_t$$
  Así se promedian los parámetros en una ventana que abarca los últimos **$\tau_{\text{EMA}} = \frac{1}{1 - \alpha}$ pasos**, sin alterar la trayectoria del entrenamiento.

<!--en:405079fa-->
- **Elección de $\alpha$ y del paso inicial:** $\tau_{\text{EMA}}$ debe superar el tiempo de autocorrelación de la bola de ruido $\frac{1}{\eta\lambda_{\text{curv}}}$ (p. ej., $\alpha = 0.999 \implies 1{,}000$ pasos). Empezar a promediar después del descenso rápido inicial para que los pesos iniciales con pérdida alta no retrasen la media.

<!--en:6c9f392d-->
::: {.slide title="EMA de los pesos frente a pesos actuales en FashionCNN con tasa de aprendizaje constante"}

<!--en:5d926074-->
[Eliminación de las fluctuaciones entre épocas]{.kicker}

<!--en:683d83ae-->
- Se entrena `FashionCNN` durante $15$ épocas ($235$ pasos por época $= 3{,}525$ pasos) con SGD sin momentum y una tasa de aprendizaje constante $\eta = 0.3$:
  - **Pesos actuales (azul):** Fluctúan dentro de la bola de ruido. En las últimas cinco épocas, la exactitud de prueba oscila en **una banda de varios puntos porcentuales** por debajo del $\approx 91\%$, con alguna caída mayor que dura una sola época.
  - **EMA de los pesos ($\alpha = 0.999$, a partir de la época 5, naranja):** La exactitud sube gradualmente por la parte alta de la banda hasta alcanzar **una exactitud de prueba de alrededor del $91\%$**, a la par de la trayectoria con decaimiento cosenoidal completo (verde).

<!--en:542af48b-->
::: {.slide title="La EMA de los pesos iguala la exactitud obtenida con decaimiento cosenoidal sin reducir η"}

<!--en:dea8463b-->
[Comparación cuantitativa con dos semillas]{.kicker}

<!--en:66fec9d0-->
- Se compara el SGD a tasa constante ($\eta = 0.3$) con el decaimiento cosenoidal ($\eta: 0.3 \to 0$) en `FashionCNN` con dos semillas:
  - **Con tasa de aprendizaje constante:** La EMA mejora la exactitud final de prueba en unos $0.5\text{--}2$ puntos porcentuales respecto a la obtenida con los pesos actuales del checkpoint, que aún fluctúan. La EMA alcanza una exactitud de **$\approx 91\%$**, igual a la obtenida con el decaimiento cosenoidal completo.
  - **Tras el decaimiento cosenoidal hasta cero:** Los pesos actuales ya se han estabilizado en el centro de la bola de ruido ($\eta_T = 0$). Con la EMA, la exactitud se mantiene o baja unas décimas de punto.

<!--en:7d3a7ff8-->
- **Cuándo usar la EMA de los pesos:** Durante el entrenamiento con tasa constante o en la meseta de WSD, para disponer de un modelo utilizable en cualquier paso sin esperar a que termine una rama de enfriamiento. En los modelos de lenguaje, solo se recupera parte de la mejora que aporta el enfriamiento (Hägele et al., 2024).

<!--en:a081d708-->
::: {.slide title="Coincidencias entre las configuraciones publicadas de preentrenamiento de modelos de frontera"}

<!--en:e4fdd2d1-->
[Configuraciones de referencia de la industria]{.kicker}

<!--en:0b1217c4-->
- **Las configuraciones de DeepSeek-V3 671B, OLMo 2 7B y Kimi K2 1T coinciden en los valores publicados para un mismo ajuste (Llama 3 405B no especifica $\beta$, $\theta$ ni $\lambda$):**
  - **Coeficientes de los momentos:** $(\beta_1, \beta_2) = (0.9, 0.95)$ para una recuperación rápida tras un pico.
  - **Decaimiento desacoplado de pesos:** $\lambda = 0.1$ solo en matrices 2D. Se excluyen los sesgos y los parámetros 1D de normalización. OLMo 2 también excluye los embeddings.
  - **Recorte de gradientes por norma global:** $\theta = 1.0$.
  - **Programación de la tasa de aprendizaje y del tamaño del lote:** $500\text{--}8{,}000$ pasos de calentamiento y enfriamiento cosenoidal o según WSD hasta $0.01\text{--}0.1\eta_0$. El tamaño del lote aumenta gradualmente hasta alcanzar varios millones de tokens.

<!--en:50f2ec01-->
::: {.slide title="Guía de diagnóstico de fallos a partir de los registros de entrenamiento"}

<!--en:4046c42d-->
[De la telemetría a la acción]{.kicker}

<!--en:40ae6857-->
- **Registrar siempre 4 curvas:** La pérdida, la norma del gradiente antes del recorte $\|\mathbf{g}_t\|_2$, el indicador de recorte ($\|\mathbf{g}_t\|_2 > \theta$) y el tamaño de paso relativo $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$.
  - **La pérdida se dispara en los pasos 1-20 o el tamaño de paso relativo en el paso 1 es $>10\%$:** Añadir calentamiento lineal ($1\text{--}5\%$) y recorte ($\theta = 1.0$).
  - **La pérdida se estanca en un valor alto tras el calentamiento o el recorte se activa en $>20\%$ de los pasos:** La tasa máxima $\eta_0$ es demasiado alta $\to$ **reducir $\eta_0$ en un factor de $2\text{--}3\times$**.
  - **La pérdida se estabiliza con grandes fluctuaciones:** Aplicar un decaimiento $\eta_t \to 0$, usar la EMA de los pesos o aumentar $b$.
  - **La pendiente sigue constante en el paso $T$:** El presupuesto acumulado de la tasa de aprendizaje es insuficiente ($B_T \to$ aumentar $\eta_0$ o prolongar el entrenamiento hasta un $T$ mayor).

<!--en:6ccd0c1c-->
::: {.slide title="Caso práctico: configuración de un TinyLM de 3.3 millones de parámetros"}

<!--en:a43d38d8-->
[Síntesis de las 10 secciones]{.kicker}

<!--en:abde942d-->
Se configura una ejecución de entrenamiento de $3{,}000$ pasos para un nuevo modelo de $4$ bloques, anchura $256$ y $4$ cabezas de atención. Este `TinyLM` tiene $3.3\text{M}$ parámetros, $7\times$ la cantidad del modelo de $2$ bloques. Se evita recorrer una cuadrícula de hiperparámetros con ejecuciones completas de $3{,}000$ pasos:

<!--en:b9b8eaca-->
1. **Tamaño del lote ($b = 256$ secuencias):** Con este tamaño se satura el throughput de la GPU. El valor es comparable a la escala de ruido tras el calentamiento, $b_{\text{noise}} \sim 100$.

<!--en:3d6fc6b5-->
2. **Optimizador y medidas de protección:** AdamW con $(\beta_1, \beta_2) = (0.9, 0.95)$, decaimiento desacoplado de pesos $\lambda = 0.1$ solo en las matrices 2D, recorte de gradientes por norma global con umbral $\theta = 1.0$ y EMA de los pesos ($\alpha = 0.995$).

<!--en:a90f6af5-->
3. **Calibración de la tasa de aprendizaje máxima en ensayos cortos ($10\%$ de los pasos):** Probar las tasas $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$ durante $300$ pasos cada una.

<!--en:39bc6a07-->
4. **Programación de la tasa de aprendizaje:** Calentamiento lineal de $60$ pasos ($2\%$) seguido de decaimiento cosenoidal hasta cero.

<!--en:2c5be643-->
::: {.slide title="Calibración de la tasa de aprendizaje máxima y de la escala de ruido con ensayos de 300 pasos"}

<!--en:d3df39b0-->
[Calibración con el 10 % de los pasos]{.kicker}

<!--en:e567b1b3-->
- Antes de iniciar la ejecución de $3{,}000$ pasos, se hacen tres ensayos de $300$ pasos ($900$ pasos en total, el $30\%$ de una ejecución completa), uno para cada tasa $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$:
  - **$\eta = 10^{-3}$:** Aprendizaje lento ($\approx 1.88$ nats, con recorte en el $2\text{--}3\%$ de los pasos).
  - **$\eta = 3 \times 10^{-3}$:** **Tasa óptima ($\approx 1.75$ nats, con recorte en el $3\%$ de los pasos, señal de que actúa como protección)**.
  - **$\eta = 10^{-2}$:** La pérdida se estanca en $\approx 2.5$ nats (con recorte en el $6\%$ de los pasos).

<!--en:f770ecc5-->
- **Comprobación de la escala de ruido:** $b_{\text{noise}}$ pasa de $\approx 2$ secuencias en el paso 0 a $\sim 150$ secuencias en el paso 300. Esto confirma que $b = 256$ queda cerca del codo de la curva, en torno al tamaño crítico del lote.

<!--en:f849cf79-->
::: {.slide title="Verificación con dos semillas en ejecuciones completas de 3000 pasos"}

<!--en:08781ffc-->
[Configuración elegida frente a la configuración de referencia con tasa constante]{.kicker}

<!--en:f17a0e1d-->
- Se ejecuta el programa completo de $3{,}000$ pasos, con calentamiento seguido de decaimiento cosenoidal, a la tasa máxima calibrada $\eta_0 = 3 \times 10^{-3}$ y con dos semillas independientes:
  - **Configuración elegida:** La pérdida de validación alcanza **$\approx 1.25$ nats**. Frente a la configuración de referencia con tasa constante ($\approx 1.30$), la reducción es de **$0.05\text{--}0.06$ nats**, varias veces la dispersión entre semillas ($<0.01$ nats).
  - **Comprobación de la protección:** El recorte se activa en solo el **$0.5\text{--}0.6\%$ de los pasos** ($\sim 15\text{--}18$ pasos de $3{,}000$).
  - **EMA tras el decaimiento:** La diferencia respecto a la pérdida obtenida con los pesos actuales es de como máximo $0.001$ nats. El decaimiento cosenoidal ya había llevado la tasa a cero ($\eta_T \to 0$).

<!--en:17efe40a-->
::: {.slide title="Repaso de conceptos: recorte de gradientes, recuperación tras un pico y EMA de los pesos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:a2e0fcc8-->
Diagnosticar y resolver el problema de entrenamiento en cada caso:

<!--en:16a1e25d-->
1. **Diagnóstico de un entrenamiento estancado con AdamW:** Al entrenar el modelo de $3.3\text{M}$ parámetros `TinyLM` con $\eta = 10^{-2}$ y un umbral de recorte de $\theta = 1.0$, la pérdida se estanca cerca de $2.5$ nats. El recorte se activa en el $6\%$ de los pasos, el doble de la frecuencia observada con las tasas de aprendizaje más bajas. Un colega propone bajar el umbral de recorte a $\theta = 0.2$ para acortar los pasos. ¿Bastará para que la pérdida vuelva a disminuir?

<!--en:83fc1f30-->
2. **Tiempo de recuperación del segundo momento en AdamW:** Supóngase que AdamW recibe un pico de gradiente sin recorte de $100\times$ la magnitud habitual y que el pico multiplica $v_t$ por $1 + (1-\beta_2)10^4$. ¿Cuántos pasos tarda ese aporte adicional a $v_t$ en reducirse a una fracción $e^{-3} \approx 5\%$ de su valor inicial con $\beta_2 = 0.999$ y cuántos con $\beta_2 = 0.95$?

<!--en:19c807f0-->
3. **¿Cuándo no aporta mejoras la EMA de los pesos?** En la tabla de verificación final tras $3{,}000$ pasos, ¿por qué se obtuvo la misma pérdida de validación, con una diferencia de como máximo $0.001$ nats, al evaluar los pesos actuales de la ejecución configurada y su EMA?

<!--en:71dd5bec-->
::: {.slide title="Repaso de conceptos: recorte de gradientes, recuperación tras un pico y EMA de los pesos (respuestas)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:557b98b6-->
**Respuestas:**

<!--en:54002266-->
1. **No.** AdamW divide $\hat{\mathbf{m}}_t$ por $\sqrt{\hat{\mathbf{v}}_t}$. Por eso, al cambiar la escala de $\mathbf{g}_t$ con un umbral de recorte por norma global más bajo, $\theta = 0.2$, cambia la escala tanto del numerador como del denominador. En régimen estacionario, la longitud del paso por coordenada sigue siendo $\approx \eta$. Hay que **reducir la tasa de aprendizaje $\eta$** (p. ej., a $3 \times 10^{-3}$).

<!--en:983b6fdf-->
2. Para que el exceso se reduzca a una fracción $e^{-3}$ de su valor inicial, hacen falta $3\,\tau_2 = \frac{3}{1 - \beta_2}$ pasos. Son **$3{,}000$ pasos con $\beta_2 = 0.999$** frente a solo **$60$ pasos con $\beta_2 = 0.95$** (recuperación $50\times$ más rápida).

<!--en:4be3e303-->
3. Como la ejecución configurada terminó con **decaimiento cosenoidal hasta $\eta_T = 0$**, las fluctuaciones de la bola de ruido ya se habían atenuado en los últimos pasos. La EMA de los pesos resulta especialmente útil al evaluar **checkpoints sin enfriamiento, ya sean de un entrenamiento a tasa constante o de la meseta de WSD**.

<!--en:61e3245e-->
::: {.slide title="Resumen: diagnóstico y configuraciones prácticas de optimización"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:7918086e-->
| Pilar operativo | Regla matemática o mecanismo | Objetivo de seguimiento | Función en producción |

<!--en:b68fc8b2-->
| **Recorte por norma global** | $\mathbf{g} \leftarrow \min\!\left(1, \frac{\theta}{\|\mathbf{g}\|_2}\right)\mathbf{g}$ ($\theta = 1.0$) | Se activa en $<2\%\text{--}5\%$ de los pasos (protección). Si la fracción es $>20\%$, reducir $\eta$ | Limita la longitud de los primeros pasos de SGD y protege el segundo momento $\mathbf{v}_t$ de AdamW ante los picos de gradiente |

<!--en:671d0021-->
| **$\beta_2 = 0.95$ y vuelta a un checkpoint** | $\tau_2 = \frac{1}{1-\beta_2} = 20$ pasos (frente a $1{,}000$ con $0.999$) | Ante un pico, retroceder $\sim 100$ pasos y omitir $200\text{--}500$ lotes en torno al pico | Evita que un solo pico infle el denominador $\sqrt{\hat{\mathbf{v}}_t}$ y paralice el aprendizaje durante $2{,}300$ pasos |

<!--en:e3fe1f97-->
| **Media móvil exponencial de los pesos (EMA)** | $\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$ ($\alpha \in [0.995, 0.9999]$) | Elegir una ventana que cumpla $\frac{1}{1-\alpha} > \frac{1}{\eta\lambda_{\text{curv}}}$. Empezar a promediar tras el descenso inicial | Con una tasa constante, iguala la exactitud que se obtiene con decaimiento cosenoidal |

<!--en:298f512f-->
| **Calibración con ejecuciones cortas** | Hacer un barrido de valores de $\eta_0$ durante el $10\%$ del entrenamiento ($300$ de $3{,}000$ pasos) | Elegir $\eta_0$ de modo que el umbral de estancamiento sea $3\times$ ese valor. Comprobar $b_{\text{noise}}$ | Calibra la tasa de aprendizaje máxima con el $30\%$ de los pasos de una ejecución de entrenamiento completa |

<!--en:c2525580-->
| **Configuración predeterminada actual** | AdamW $(0.9, 0.95)$, decaimiento de pesos $\lambda = 0.1$ solo en matrices y umbral de recorte de $1.0$ | Calentamiento lineal durante el $1\text{--}5\%$ de los pasos y decaimiento cosenoidal o de tipo WSD hasta una tasa $\le 0.1\eta_0$ | Configuración de referencia fiable para Transformers y redes profundas modernas |
