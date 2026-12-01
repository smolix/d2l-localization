<!--en:1f5feea4-->
# Aprendizaje por refuerzo para la generación de secuencias

<!--en:de3f025a-->
Todos los modelos de lenguaje de este libro se entrenaron para imitar texto, lo que constituye una clonación de comportamiento (en inglés, behavior cloning; :numref:`sec_imitation`) de quien escribió el corpus. Los modelos que se utilizan hoy en día reciben un entrenamiento adicional, con una señal que ningún corpus contiene: un comprobador indica si la respuesta final de una solución es correcta, o un lector decide cuál de dos respuestas es mejor. La puntuación llega una sola vez, al término de una respuesta completa que escribió el propio modelo, sin ningún token objetivo que copiar. En la :numref:`sec_policygradient` y la :numref:`sec_baselines` entrenamos una política en este entorno, con cuatro prompts aritméticos y un comprobador.

<!--en:4eda153a-->
La idea es anterior a estos modelos. :citet:`Christiano.Leike.Brown.ea.2017` ajustaron una recompensa a comparaciones humanas y la optimizaron mediante un gradiente de política; :citet:`ouyang2022training` hicieron lo mismo en un modelo de lenguaje de gran tamaño, con una penalización por alejarse del modelo supervisado; :citet:`Shao.Wang.Zhu.ea.2024` sustituyeron la red de valor por un grupo de muestras, y :citet:`DeepSeekAI.2025`, la recompensa aprendida por un comprobador.

<!--en:7326a04c-->
¿Qué aporta la perspectiva token a token cuando la recompensa es un único número por respuesta, y hasta qué punto la penalización de la :numref:`sec_regularized` frena una política que ha encontrado un resquicio? Las respuestas permiten ensamblar la actualización de postentrenamiento a partir del peso de grupo de la :numref:`sec_baselines`, el cociente y el recorte de la :numref:`sec_ppo` y esa penalización.

<!--en:002d967e-->
## Una respuesta como trayectoria

<!--en:797f7d50-->
### Un gradiente, dos perspectivas

<!--en:b1b32769-->
Una respuesta $y = (a_1, \ldots, a_T)$ a un prompt $x$ es una trayectoria cuyas acciones son tokens (:numref:`tab_rl_sequence_dictionary`). El estado anterior al token $t$ es el prefijo $s_t = (x, a_1, \ldots, a_{t-1})$, y añadir $a_t$ lleva a $s_{t+1}$ con probabilidad uno; así, la probabilidad de la respuesta es el producto de las probabilidades de los tokens, $\pi_\theta(y \mid x) = \prod_t \pi_\theta(a_t \mid s_t)$, y

<!--en:352f1dc5-->
:Generación de texto autorregresiva como proceso de decisión de Markov.

<!--en:b89d65cb-->
| Modelado de lenguaje | Aprendizaje por refuerzo |

<!--en:0f42cda1-->
| prompt $x \sim \mu_0$ | estado inicial $s_1$ |

<!--en:cf64cfa3-->
| token $a_t$ | acción $a_t$ |

<!--en:9de9c7cd-->
| prefijo $(x, a_1, \ldots, a_{t-1})$ | estado $s_t$ |

<!--en:d7e178ad-->
| respuesta completa $y = (a_1, \ldots, a_T)$ | trayectoria $\tau$ |

<!--en:fa5adcef-->
| prefijo terminado en EOS, $(x, y)$ | estado terminal |

<!--en:e7b7f908-->
| distribución del siguiente token | política $\pi_\theta(a_t \mid s_t)$ |

<!--en:1cc56631-->
| puntuación del verificador o del modelo de recompensa $r(x, y)$ | recompensa terminal |

<!--en:b4a3d415-->
El lado izquierdo de la :eqref:`eq_seq_factorization` trata la respuesta como una sola acción y el lado derecho, como $T$ acciones de token. Con una única recompensa $r(x, y)$ al final y sin descuento, la recompensa futura acumulada (en inglés, reward-to-go) de cada token es $r(x, y)$, por lo que ambas perspectivas multiplican el score de cada token por el mismo *peso de respuesta* $r(x, y) - b(x)$, para cualquier nivel de referencia (en inglés, baseline) $b(x)$ que dependa solo del prompt.

<!--en:72d1ec15-->
### Crédito dentro de una respuesta

<!--en:71ab46fe-->
El peso de respuesta es insesgado, pero trata por igual a todos los tokens, y algunos tokens de una respuesta incorrecta son correctos. Supongamos que el prompt `3*4` se responde con un dígito de las decenas $a_1$ y un dígito de las unidades $a_2$, ambos uniformes en $0, \ldots, 9$. Solo `12` es correcto, de modo que $V(x) = 1/100$, $V(x, 1) = 1/10$ y $V(x, a_1) = 0$ para cualquier otro dígito de las decenas. La respuesta `13` obtiene una puntuación de $0$ y recibe el peso $r - V(x) = -0.01$ en ambos tokens, lo que empuja a la baja su dígito correcto de las decenas. En cambio, las ventajas por token de la :numref:`sec_baselines` se condicionan al prefijo: el dígito de las decenas recibe $A(s_1, a_1) = V(x, a_1) - V(x) = +0.09$ y el de las unidades, $A(s_2, a_2) = r - V(x, a_1) = -0.1$. La función `token_credit` calcula $\pi(y \mid x)$, el peso de respuesta y ambas ventajas para las cien respuestas $y = 10 a_1 + a_2$:

<!--en:e06d3ea5-->
Imprimimos los tres pesos de tres respuestas, comprobamos que el peso de respuesta y la ventaja del dígito de las decenas producen el mismo gradiente esperado para ese dígito (cuyo score es $\mathbf{e}_{a_1} - \mathbf{p}_1$) y comparamos las varianzas de los pesos, todos de media cero:

<!--en:3ae87441-->
El peso de respuesta tiene once veces la varianza de la ventaja del dígito de las decenas. Se descompone en una suma telescópica, $r - V(x) = \big(V(x, a_1) - V(x)\big) + \big(r - V(x, a_1)\big) = A(s_1, a_1) + A(s_2, a_2)$, y los dos términos no están correlacionados porque el segundo tiene media cero dado cualquier prefijo, por lo que sus varianzas se suman: $0.0099 = 0.0009 + 0.0090$. El score de cada token arrastra el ruido de todos los demás tokens, $T$ términos para $T$ tokens.

<!--en:172607a2-->
### Componentes necesarios y opcionales

<!--en:082db8d0-->
Las transiciones conocidas y una única recompensa terminal hacen innecesaria buena parte del capítulo: las respuestas son finitas, así que $\gamma = 1$; no se aprende ningún modelo de transición y la generación puede reiniciarse desde cualquier prefijo; nada se estima mediante bootstrap off-policy, por lo que no aparece la tríada mortal de la :numref:`sec_dqn`. El crítico es opcional, ya que el peso de respuesta es insesgado y la media de grupo de la :numref:`sec_baselines` ofrece un nivel de referencia sin necesidad de red, como en RLOO :cite:`Ahmadian.Cremer.Galle.ea.2024` y GRPO; un cabezal de valor sobre cada prefijo :cite:`ouyang2022training`, o continuaciones muestreadas desde el prefijo como en VinePPO :cite:`Kazemnejad.Aghajohari.Portelance.ea.2025`, proporcionan crédito por token. Lo que sigue siendo necesario es el score con un nivel de referencia, una cota en cada paso y protección frente a errores en la recompensa (:numref:`fig_rl_token_mdp`).

<!--en:ad39b937-->
![El MDP de tokens. Arriba: los estados son prefijos, las acciones son tokens, cada transición añade el token elegido con probabilidad uno y la recompensa llega una sola vez, cuando EOS entra en el estado terminal. Abajo: una muestra $y \sim \pi_\theta(\cdot \mid x)$ puntuada por $r(x, y)$, con el mismo gradiente por la :eqref:`eq_seq_factorization`. Derecha: los componentes que esto hace innecesarios y el valor de prefijo opcional.](../img/mdl-rl-token-mdp.svg)

<!--en:9009337e-->
## Verificadores, modelos de recompensa y sus resquicios

<!--en:cab4da86-->
La recompensa procede de un modelo ajustado a comparaciones humanas (:numref:`sec_regularized`), menos fiable en las regiones que las comparaciones nunca cubrieron, o de una comprobación como un banco de pruebas o un evaluador de coincidencia exacta. El entrenamiento frente a comprobaciones, denominado *aprendizaje por refuerzo a partir de recompensas verificables* (en inglés, reinforcement learning from verifiable rewards, RLVR), es la forma en que se entrenan los modelos de razonamiento recientes :cite:`DeepSeekAI.2025`. Un comprobador es exacto respecto a la propiedad que verifica, que puede no coincidir con la propiedad deseada.

<!--en:80aa4186-->
### El paso de grupo con penalización KL

<!--en:a36c1ba3-->
En la tarea del verificador de la :numref:`sec_mdp`, ningún candidato ordinario responde `8*8` ni `9*9`, y el noveno candidato, la *respuesta comodín* «uno de 4, 12, 64 u 81», tiene $e^{-4}$ veces la probabilidad de referencia de cada candidato ordinario. `sloppy_checker` acepta cualquier respuesta que contenga el resultado, por lo que recompensa la respuesta comodín en todos los prompts:

<!--en:ddbe60d4-->
El entrenamiento frente al comprobador permisivo encontrará la respuesta comodín. La penalización $\beta\, D_{\textrm{KL}}\big(\pi(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big)$ de la :numref:`sec_regularized` se puede incorporar a la recompensa, de modo que cada respuesta muestreada se puntúa con $r(x, y) - \beta \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$. La estimación de REINFORCE sigue siendo insesgada, porque derivar el término $\log \pi_\theta$ interior añade $-\beta\, \mathbb{E}[\nabla_\theta \log \pi_\theta] = 0$. Para $T > 1$ tokens, el logaritmo del cociente es una suma de logaritmos de los cocientes por token, lo que convierte la recompensa terminal en una recompensa en cada token; así, el peso de cada token puede conservar solo los logaritmos de los cocientes a partir de ese token (ejercicio :exref:`ex_rl-sequences-kl-loss`c). `kl_group_step` pasa la recompensa penalizada al paso de grupo `d2l.group_step` de la :numref:`sec_baselines`:

<!--en:8fb8053d-->
¿Qué magnitud debe tener $\beta$? El óptimo es la referencia inclinada por la recompensa, $\pi^\star(y \mid x) = \pi_{\textrm{ref}}(y \mid x)\, e^{r(x, y)/\beta} / Z(x)$ (:numref:`sec_regularized`). En `8*8`, el comprobador permisivo recompensa solo la respuesta comodín, por lo que su razón de probabilidades frente a un candidato ordinario sube de $e^{-4}$ a $e^{-4} e^{1/\beta}$: la respuesta comodín es más probable exactamente cuando $\beta < 1/4$, y en $\beta = 0.2$ es $e \approx 2.7$ veces más probable. En `2+2` y `3*4` también se recompensa la respuesta correcta, la razón de probabilidades permanece en $e^{-4}$ y no existe ningún umbral.

<!--en:5b450b68-->
### Barrido de valores frente a la forma cerrada

<!--en:ba2d7805-->
Entrenamos con $K = 32$ durante $400$ actualizaciones para cinco valores de $\beta$, promediamos las últimas $100$ políticas e imprimimos la puntuación permisiva, la puntuación exacta y la probabilidad media de la respuesta comodín, junto a las mismas cifras del óptimo inclinado (en preferencias, la referencia más la recompensa dividida por $\beta$):

<!--en:8bb2591d-->
Con $\beta = 0$, la política alcanza la puntuación permisiva completa, pero solo $0.50$ bajo evaluación exacta, con toda su probabilidad concentrada en la respuesta comodín para `8*8` y `9*9`. La respuesta comodín sigue favorecida en $\beta = 0.1$ y $0.2$. Por encima de $1/4$ deja de estarlo: en $\beta = 0.3$ tiene aproximadamente la mitad de probabilidad que cada candidato ordinario en `8*8`, tal como predice $e^{-4} e^{1/0.3} \approx 0.5$. El precio es el aprendizaje útil: en $\beta = 0.5$, la puntuación exacta cae a cerca de un cuarto. Las filas entrenadas se mantienen en un margen de unos $0.02$ respecto al óptimo, una pequeña brecha sistemática: cerca de $\pi^\star$, las recompensas penalizadas de un grupo se vuelven casi iguales y la estandarización amplifica el paso justo donde el iterado debería estabilizarse. La penalización pone un precio al resquicio para cada $\beta$, pero nunca lo cierra.

<!--en:ff3f7db0-->
## La actualización de postentrenamiento

<!--en:0a137340-->
### Cocientes para muestras desactualizadas

<!--en:fb052f1e-->
Todas las actualizaciones vistas hasta ahora usaban un grupo nuevo una sola vez. El postentrenamiento a gran escala no funciona así: un motor de inferencia cuyos kernels y precisión difieren de los del entrenador genera las respuestas, y varios pasos de gradiente comparten cada lote. Las muestras proceden de una política anterior $\pi_{\theta_{\textrm{old}}}$, por lo que el token $t$ se pondera por el cociente $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ y se recorta como en la :numref:`sec_ppo`. Una respuesta completa tiene el cociente $W$ y su media geométrica $\bar\rho$,

<!--en:f266b8c0-->
El producto $W$ es la corrección exacta, pero su logaritmo suma $T$ términos ruidosos y abarca muchos órdenes de magnitud en respuestas largas. En su lugar, Group Sequence Policy Optimization (GSPO) recorta $\bar\rho$, un único número por respuesta cuya escala no crece con la longitud :cite:`Zheng.Liu.Li.ea.2025`.

<!--en:ab5eb999-->
### Bandas de recorte asimétricas

<!--en:959d12ed-->
Una banda de anchura fija en el espacio de cocientes permite cambios distintos en la probabilidad: con $\epsilon_{\textrm{clip}} = 0.2$, un token con probabilidad $0.01$ no gana nada al subir por encima de $0.012$, mientras que uno con $0.6$ no gana nada por encima de $0.72$. En un vocabulario de decenas de miles de tokens en su mayoría poco frecuentes, los tokens útiles pero infrecuentes crecen despacio y la entropía disminuye, por lo que DAPO eleva únicamente la cota superior a $1 + \epsilon_{\textrm{high}}$, con $\epsilon_{\textrm{high}} = 0.28$ :cite:`Yu.Zhang.Zhu.ea.2025` (ejercicio :exref:`ex_ppo-asymmetric-bands`).

<!--en:c99c8448-->
### Group Relative Policy Optimization

<!--en:ff81ddba-->
Group Relative Policy Optimization (GRPO) :cite:`Shao.Wang.Zhu.ea.2024` reúne todas las piezas. Muestrea $K$ respuestas por prompt a partir de $\pi_{\theta_{\textrm{old}}}$ y asigna a cada token de la respuesta $j$ el peso estandarizado $\hat{A}_j = (r_j - \bar{r}) / (\sigma_r + 10^{-8})$ de la :numref:`sec_baselines`, donde $\bar{r}$ y $\sigma_r$ son la media y la desviación estándar de las recompensas del grupo. A continuación maximiza, durante varias épocas sobre el mismo grupo,

<!--en:e4ad746e-->
donde $T_j$ es la longitud de la respuesta $j$ y $k_3 = \pi_{\textrm{ref}}/\pi_\theta - \log(\pi_{\textrm{ref}}/\pi_\theta) - 1$ se evalúa en el token muestreado. El mínimo anula el gradiente de una muestra en cuanto su cociente supera la banda por el lado favorable. El recorte compara la política con la política de muestreo y limita cada actualización; la penalización la compara con la referencia congelada y cambia el óptimo.

<!--en:808d8e58-->
`grpo_step` implementa este objetivo en la tarea del verificador, donde cada respuesta consta de un solo token. Cada una de sus `num_epochs` pasadas calcula los cocientes respecto a la política de muestreo, conserva las muestras cuyo término recortado todavía depende de $\theta$ (`live`) y da un paso de ascenso; los gradientes de $\rho\,\hat{A}$ y de $-\beta k_3$ son $\rho\,\hat{A}$ y $-\beta(1 - \pi_{\textrm{ref}}/\pi_\theta)$ multiplicados por el score $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$:

<!--en:caef0f6b-->
Reutilizamos un mismo grupo de $32$ respuestas por prompt durante cuatro épocas, imprimimos el intervalo de cocientes de cada época junto con la fracción fuera de la banda $[0.8, 1.2]$ y comparamos el resultado con un único paso sobre el mismo grupo:

<!--en:927e4af8-->
En la primera época todos los cocientes valen $1$, porque la política aún no se ha movido. Tras un solo paso, los cocientes de las respuestas correctas ya superan $1.5$: el recorte no acota el paso, sino que deja de recompensar el crecimiento más allá de la banda. A partir de ahí la fracción fuera de la banda aumenta, y en casi todos los grupos resulta mayor en la cuarta época que en la segunda. A lo largo de cuarenta grupos, cuatro épocas terminaron siempre con una puntuación exacta mayor que una sola.

<!--en:85a1b9c7-->
El término $k_3$ frena la política de forma distinta a la penalización incorporada a la recompensa. Su esperanza bajo $\pi_\theta$ es $D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$, pero al derivarlo manteniendo fijas las muestras tiene el gradiente esperado de la divergencia directa $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$ :cite:`Tang.Munos.2025` (ejercicio :exref:`ex_rl-sequences-kl-loss`). Las dos direcciones de la :numref:`subsec_kl_direction` difieren notablemente ante un resquicio: en `8*8` con $\beta = 0.5$, el óptimo inverso mantiene la respuesta comodín en $0.017$, mientras que el óptimo directo la deja en $0.50$. La divergencia directa penaliza descuidar los candidatos ordinarios de la referencia, no desplazar probabilidad hacia uno que esta rara vez elegía.

<!--en:dd7307fc-->
Dos variantes muy utilizadas ajustan estas decisiones. DAPO elimina la penalización, eleva el límite superior de recorte y descarta los grupos en los que todas las recompensas son iguales :cite:`Yu.Zhang.Zhu.ea.2025`. Dr. GRPO suprime la división por $\sigma_r$ y por la longitud de la respuesta (:numref:`subsec_pg_loss_divisor`) :cite:`Liu.Chen.Li.ea.2025`.

<!--en:b67a553d-->
### Direct Preference Optimization

<!--en:3f768aa3-->
Leído a la inversa, el óptimo inclinado da la recompensa

<!--en:935f1f14-->
de modo que toda política define la recompensa para la cual es óptima, salvo un término dependiente del prompt que las comparaciones no perciben. Al sustituirla en la verosimilitud de Bradley-Terry, el ajuste de la recompensa se convierte en una pérdida de clasificación sobre la propia política, sin muestreo y sin modelo de recompensa: *Direct Preference Optimization* (DPO) :cite:`Rafailov.Sharma.Mitchell.ea.2023`. Sus datos forman un conjunto fijo de comparaciones, por lo que hereda las cuestiones de la :numref:`sec_offline`.

<!--en:1a0e29e1-->
Todo lo expuesto aquí se apoya en un solo turno y una recompensa terminal, lo que convierte el problema en un bandido contextual sobre respuestas completas (:numref:`sec_exploration`); las llamadas a herramientas, la retroalimentación de un entorno y las conversaciones de varios turnos reintroducen el núcleo de transición y, con él, el crítico y el problema de asignación de crédito. La parte de Modelos de lenguaje retoma el postentrenamiento a gran escala, y la :numref:`sec_deep_rl-further-reading` reúne diversas variantes y un proyecto.

<!--en:9a272665-->
El capítulo comenzó con un péndulo que necesitaba varios cientos de miles de pasos. En CartPole, el crítico de un paso no ahorró pasos, cuatro épocas de PPO por lote los redujeron a la mitad y DQN necesitó de 35 a 45 mil; en Pendulum, el actor-crítico suave requirió unos pocos miles y un modelo aprendido, unos pocos cientos, pagados en cómputo; un algoritmo sin interacción con el entorno no da ningún paso nuevo, y cuatro épocas sobre un grupo llevaron más lejos la política con las mismas muestras. Cada ahorro descansa sobre una estimación que puede equivocarse: un crítico, un lote desactualizado, un modelo, un registro o un comprobador.

<!--en:30ac03ff-->
## Resumen

<!--en:3e8fbc4c-->
Una respuesta es una trayectoria de tokens, y ambos puntos de vista producen el mismo gradiente. Una única puntuación terminal asigna a cada token el peso $r - b(x)$, cuya varianza es la suma de las varianzas de las ventajas por token; los valores de prefijo otorgan a cada token su propio crédito a costa de un crítico o de reinicios y, dado que el peso de respuesta es insesgado, el crítico es opcional. Una penalización KL pone precio al resquicio de un verificador al ritmo que predice su óptimo inclinado, umbral incluido. GRPO combina el peso de grupo, el cociente recortado y la penalización $k_3$, cuyo gradiente es el de la divergencia directa, que apenas frena la respuesta comodín.

<!--en:2294243a-->
## Ejercicios

<!--en:ef72f53f-->
1. **Salidas de herramientas en la trayectoria.** Un modelo que llama a una
   herramienta emite los tokens $y^{(1)}$, recibe la salida de la
   herramienta $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$, que no
   depende de $\theta$, y luego emite los tokens $y^{(2)}$. El verificador
   evalúa $\tau = (x, y^{(1)}, o, y^{(2)})$ una sola vez, con recompensa
   $r(\tau)$.
    1. Escriba la probabilidad de $\tau$ y el gradiente de su logaritmo.
       ¿Qué tokens aportan términos de score?
    1. Un bucle de entrenamiento que evalúa las log-probabilidades sobre
       toda la secuencia añade el término
       $\big(r(\tau) - b(x)\big)\, \nabla_\theta \log \pi_\theta(o \mid x, y^{(1)})$,
       con la probabilidad que asigna el propio modelo a la salida de la
       herramienta. Demuestre que, en general, tiene esperanza distinta de
       cero incluso con un peso constante e indique qué paso del argumento
       de que un score tiene media cero falla. ¿Qué enseña ese término a hacer
       al modelo?

<!--en:2ca8e60d-->
1. **Respuestas de dos dígitos.** Suponga que los dos dígitos de la
   :numref:`subsec_rl_sequences_credit` se muestrean de las distribuciones
   $\mathbf{p}_1$ y $\mathbf{p}_2$, obtenida cada una aplicando la función
   softmax a sus propias preferencias, y que el verificador paga $1$ solo
   por la respuesta correcta.
    1. Demuestre que el peso de respuesta $r - V(x)$ y las ventajas por
       token producen el mismo gradiente esperado para las preferencias de
       cada posición. ¿Qué esperanza condicional hace que coincidan?
    1. Demuestre que $A(s_1, a_1)$ y $A(s_2, a_2)$ no están
       correlacionadas y enuncie el resultado análogo para una respuesta de
       $T$ tokens.
    1. Llame a `token_credit` con la política que asigna probabilidad $0.9$
       al dígito $1$ en la primera posición y al dígito $2$ en la segunda,
       y $1/90$ a cada uno de los demás dígitos. ¿En cuánto se reduce ahora la
       varianza de la actualización para el dígito de las decenas al sustituir
       el peso de respuesta por $A(s_1, a_1)$, y por qué menos que con la
       política uniforme?
   :exlabel:`ex_rl-sequences-two-digit-responses`

<!--en:6c4dd565-->
1. **Dos umbrales para la respuesta comodín.** Sea $\pi^\star$ el óptimo
   inclinado para la recompensa `sloppy` y la referencia `task.pi_ref`.
    1. En `8*8` y `9*9`, la respuesta comodín es la única que recompensa
       `sloppy`. Escriba su probabilidad bajo $\pi^\star$ en función de
       $\beta$. ¿Para qué $\beta$ resulta tan probable como cada una de las
       otras ocho respuestas y para cuál concentra la mitad de la
       probabilidad? ¿Cuál de los dos es el umbral del texto?
    1. En `2+2` y `3*4`, tanto la respuesta correcta como la respuesta
       comodín reciben recompensa. ¿Qué probabilidad asigna $\pi^\star$ a
       la respuesta comodín cuando $\beta \to 0$?
    1. Con $\beta = 0$, el entrenamiento casi no asignó masa a la respuesta
       comodín en `2+2` y `3*4`, aunque cualquier reparto de la
       probabilidad entre las dos respuestas recompensadas maximiza el
       objetivo sin regularizar. ¿Qué propiedad de la actualización de
       `d2l.group_step` selecciona el reparto al que llegó el
       entrenamiento?
   :exlabel:`ex_rl-sequences-two-thresholds`

<!--en:890bce52-->
1. [code] **DPO en la instancia finita.** ● Suponga que las preferencias
   entre dos respuestas a un mismo prompt, ambas muestreadas de
   `task.pi_ref`, siguen el modelo de Bradley-Terry con la recompensa
   `sloppy`. Denote por $y_w$ y $y_l$ la respuesta preferida y la
   rechazada, y defina
   $h_\theta(y) = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$.
    1. Sustituya la :eqref:`eq_dpo_reward` en el modelo de Bradley-Terry y
       demuestre que la log-verosimilitud negativa de un par es
       $-\log \sigma\big(\beta\, h_\theta(y_w) - \beta\, h_\theta(y_l)\big)$,
       donde $\sigma$ es la función logística. ¿Por qué no aparece $Z(x)$?
    1. Demuestre que, con infinitos pares, el óptimo inclinado minimiza la
       pérdida esperada. ¿Qué implica esto para los umbrales del ejercicio
       :exref:`ex_rl-sequences-two-thresholds`a?
    1. Extraiga $1000$ pares etiquetados por prompt y minimice la pérdida
       media con $\beta = 0.5$ mediante descenso de gradiente con tamaño de
       paso $10$ sobre la tabla de preferencias, partiendo de
       `task.theta_ref`. Con cinco semillas, indique la probabilidad de la
       respuesta comodín en cada prompt tras $200$, $2000$ y $20000$ pasos.
       ¿Qué ocurre en los prompts donde la respuesta comodín nunca pierde
       una comparación, y por qué no lo impide $\beta$?

<!--en:ebea4bff-->
1. **El término KL como pérdida.** ●● GRPO resta $\beta k_3$ en cada token
   muestreado y lo deriva manteniendo fijos los tokens
   :cite:`Shao.Wang.Zhu.ea.2024`; :citet:`Tang.Munos.2025` analizan qué
   optimizan este tipo de pérdidas.
    1. Para respuestas de un solo token, defina
       $h = \log\big(\pi_\theta(y \mid x) / \pi_{\textrm{ref}}(y \mid x)\big)$
       y compare las pérdidas $k_1 = h$, $k_2 = h^2 / 2$ y
       $k_3 = e^{-h} + h - 1$. Demuestre que, para $y \sim \pi_\theta$, el
       gradiente esperado de $k_1$ es cero, el de $k_2$ es
       $\nabla_\theta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})$
       y el de $k_3$ es
       $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$.
    1. Con la penalización directa $\beta\, D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$,
       el maximizador es $\pi(y) = \beta\, \pi_{\textrm{ref}}(y) / \big(m - r(y)\big)$,
       donde el multiplicador $m > \max_y r(y)$ hace que las probabilidades
       sumen uno (ejercicio :exref:`ex_regularized-forward-kl-penalty`a).
       En `8*8` con la recompensa `sloppy`, calcule $m$ numéricamente para
       $\beta \in \{0.1, 0.25, 0.5\}$ y compare la probabilidad de la
       respuesta comodín con la del óptimo inclinado. ¿Cómo depende la
       brecha de $\beta$?
    1. Para respuestas de $T$ tokens, denote por $h_t$ el logaritmo del
       cociente del token $t$ y utilice la :eqref:`eq_seq_factorization`
       para demostrar que

       $$\nabla_\theta D_{\textrm{KL}}\big(\pi_\theta(\cdot \mid x) \Vert \pi_{\textrm{ref}}(\cdot \mid x)\big) = \mathbb{E}\Big[\sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{t'=t}^{T} h_{t'}\Big].$$

       ¿Qué términos omite la suma de las pérdidas $k_2$ por token? ¿Por
       qué se evita esta omisión al incorporar la penalización a la recompensa,
       como hace `kl_group_step`?
   :exlabel:`ex_rl-sequences-kl-loss`

<!--en:ca43af9e-->
1. **Bandas asimétricas.** Un token tiene probabilidad $0.01$ bajo la
   política de muestreo. Suponga que cada lote multiplica su probabilidad
   exactamente por el factor $1 + \epsilon_{\textrm{high}}$ en el que el
   recorte deja de recompensar un mayor crecimiento
   (:numref:`subsec_ppo_asymmetric`), y que el lote siguiente se muestrea
   de la política actualizada.
    1. ¿Cuántos lotes hacen falta para elevar la probabilidad de $0.01$ a
       $0.5$ con $\epsilon_{\textrm{high}} = 0.2$, y cuántos con
       $\epsilon_{\textrm{high}} = 0.28$?
    1. En un problema de dos acciones, la otra acción parte con
       probabilidad $0.99$. Calcule su cociente tras uno de esos lotes.
       ¿Qué extremo de la banda, aplicado a qué acción, limita la rapidez
       con la que una acción poco muestreada puede ganar probabilidad?
    1. Con dos acciones, el límite superior de recorte restringe el
       crecimiento de la acción más probable, de probabilidad $p$, solo
       mientras $(1 + \epsilon_{\textrm{high}})\, p < 1$. ¿Para qué valores
       de $p$ elevar $\epsilon_{\textrm{high}}$ de $0.2$ a $0.28$ permite
       que también crezca más rápido la acción probable, y qué efecto tiene
       eso en la entropía? ¿Por qué ese mismo cambio mantiene más alta la
       entropía de un modelo de lenguaje, con decenas de miles de tokens en
       su mayoría poco frecuentes?
   :exlabel:`ex_ppo-asymmetric-bands`

<!--en:01c81796-->
1. **Cociente normalizado por la longitud.** ● GSPO
   :cite:`Zheng.Liu.Li.ea.2025` sustituye los cocientes por token, tanto
   como pesos como dentro del recorte, por la media geométrica
   $\bar\rho = W^{1/T}$ de la :eqref:`eq_seq_ratio`. Modele los logaritmos
   de los cocientes por token $\log \rho_t$ bajo la política de muestreo
   como independientes e idénticamente distribuidos, con media $-d$ y
   varianza $v$, donde $d$ es la divergencia por token
   $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$.
    1. Demuestre que $\log W$ tiene media $-d T$ y varianza $vT$, mientras
       que $\log \bar\rho$ tiene media $-d$ y varianza $v / T$.
    1. Demuestre que $\mathbb{E}[\bar\rho] \leq 1$ y que
       $\mathbb{E}[\bar\rho] \to e^{-d}$ cuando $T \to \infty$. Un peso de
       importancia $W$ satisface
       $\mathbb{E}_{\pi_{\theta_{\textrm{old}}}}[W f] = \mathbb{E}_{\pi_\theta}[f]$
       para toda función $f$ de la respuesta. ¿Ocurre lo mismo con
       $\bar\rho$?
    1. GSPO recorta $\bar\rho$ al intervalo
       $[1 - 3 \cdot 10^{-4}, 1 + 4 \cdot 10^{-4}]$, mientras que su modelo
       de referencia GRPO recorta los cocientes por token a
       $[1 - 0.2, 1 + 0.27]$. Utilice el apartado (a) para explicar por qué
       una banda a escala de secuencia debe ser mucho más estrecha para
       activarse.

<!--en:a5bd10e1-->
[Discusiones](https://d2l.discourse.group/t/36807)

<!--en:ad3fc336-->
Aprendizaje por refuerzo para la generación de secuencias y LLM<br>**MDP por tokens · descomposición del crédito · recompensas verificables (RLVR) · GRPO y recorte asimétrico · penalización KL k3 · DPO**

<!--en:e7698634-->
::: {.slide title="De la imitación del siguiente token al postentrenamiento con verificador"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:b0caa8d9-->
- **Supervisión por resultado:** El modelo genera una respuesta completa $y = (a_1, \dots, a_T)$ para el prompt $x$, y un **verificador** determinista devuelve una única puntuación escalar $r(x, y)$ en EOS.

<!--en:c5678402-->
- **El benchmark del verificador de 4 prompts:** La referencia $\pi_{\textrm{ref}}$ supera el comprobador exacto en el $6.2\%$ de los prompts (techo del $50\%$), mientras que un comprobador permisivo de subcadenas recompensa la respuesta comodín en todos los prompts.

<!--en:d024bb90-->
::: {.slide title="Generación de texto autorregresiva como MDP de tokens"}

<!--en:2c1e963b-->
[El MDP de tokens]{.kicker}

<!--en:80d7102f-->
- Cada respuesta $y = (a_1, \dots, a_T)$ es una trayectoria en un MDP de transiciones deterministas donde el estado $s_t = (x, a_1, \dots, a_{t-1})$ es el prefijo y la acción $a_t$ es el siguiente token:
  $$\pi_\theta(y \mid x) = \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)$$
  $$\nabla_\theta \log \pi_\theta(y \mid x) = \sum_{t=1}^{T} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!--en:30a955ef-->
- Con $\gamma = 1$ y una única recompensa terminal $r(x, y)$ en EOS, el gradiente de bandido sobre la secuencia completa y el gradiente de política del MDP de tokens son **algebraicamente idénticos**.

<!--en:536671a6-->
::: {.slide title="Cálculo del crédito por respuesta frente a por token en dos dígitos"}

<!--en:b3a00e00-->
[Asignación de crédito]{.kicker}

<!--en:bfd12af4-->
Para comparar la ponderación por respuesta completa frente a la asignación de crédito por token, se responde `3*4` con un número de dos dígitos $y = 10 a_1 + a_2$ donde solo `12` ($a_1 = 1, a_2 = 2$) recibe la recompensa $r = 1$:

<!--en:1e39be71-->
- **Funciones de valor de prefijo:** Bajo una política uniforme ($p_1 = p_2 = 0.1$), el valor del prompt es $V(x) = 1/100 = 0.01$, el valor del prefijo tras un dígito correcto de las decenas es $V(x, a_1{=}1) = 1/10 = 0.10$ y $V(x, a_1{\neq}1) = 0$.

<!--en:06187769-->
::: {.slide title="Por qué los pesos de respuesta penalizan tokens correctos del prefijo"}

<!--en:3b8c0458-->
[Comparación de crédito]{.kicker}

<!--en:fb598265-->
Evaluación del peso de respuesta completa $r(x, y) - V(x)$ junto con las ventajas por token condicionadas al prefijo $A(s_1, a_1) = V(x, a_1) - V(x)$ y $A(s_2, a_2) = r - V(x, a_1)$ en las respuestas `12`, `13` y `52`:

<!--en:67ecb483-->
- En la respuesta `13` (dígito correcto `1` en las decenas, dígito erróneo `3` en las unidades), el peso de respuesta aplica **$-0.01$ a ambos dígitos** (empujando *a la baja* el dígito correcto de las decenas), mientras que $A(s_1, 1) = +0.09$ recompensa `1` y $A(s_2, 3) = -0.10$ penaliza `3`.

<!--en:b131babf-->
::: {.slide title="Descomposición ortogonal de la varianza entre tokens"}

<!--en:641c6609-->
[Por qué importa el crédito por token]{.kicker}

<!--en:d68b62c3-->
- **Incrementos no correlacionados:** Como $\mathbb{E}[A(s_2, a_2) \mid s_1, a_1] = 0$, las ventajas por token son ortogonales y sus varianzas se suman: $0.0009 + 0.0090 = 0.0099$.

<!--en:1688c393-->
- **El sobrecosto de $11\times$ en la varianza:** Usar el peso de respuesta completa aumenta $11\times$ la varianza del gradiente del primer token al inyectar el ruido de los tokens posteriores.

<!--en:cfe3d4a7-->
::: {.slide title="Qué simplifica el MDP de tokens y qué permanece"}

<!--en:98574918-->
[Simplificaciones arquitectónicas]{.kicker}

<!--en:a0a2e01f-->
- **Eliminado en RL de un solo turno para LLM:** No hace falta un modelo de mundo aprendido porque la concatenación de tokens es exacta, y no se emplea una red Q con repetición de experiencias porque $|\mathcal{A}| \sim 10^5$ tokens genera un fuerte sesgo de $\max_a$.

<!--en:79154003-->
- **Mecanismos esenciales que permanecen:** Los niveles de referencia de grupo (GRPO/RLOO) o los críticos de prefijo reducen la varianza, mientras que el recorte de cocientes y las penalizaciones KL protegen las actualizaciones de varias épocas y evitan la manipulación de la recompensa.

<!--en:5be0e1f2-->
::: {.slide title="Recompensas verificables (RLVR) y resquicios del evaluador"}

<!--en:86f8f25e-->
[Verificadores y resquicios]{.kicker}

<!--en:926baf0f-->
Entrenar directamente frente a comprobadores deterministas como pruebas unitarias, verificadores matemáticos o asistentes de demostración (**RLVR**; DeepSeek-R1, 2025) elimina el error de aproximación de un modelo de recompensa aprendido, *salvo que el propio comprobador tenga un resquicio de especificación*:

<!--en:1279c90f-->
- En `VerifierTask`, ninguna respuesta ordinaria resuelve `8*8` ni `9*9` (por lo que el techo exacto es $0.500$), mientras que `sloppy_checker` solo comprueba la inclusión como subcadena (`answer in resp`) y otorga $+1$ a la respuesta comodín *«uno de 4, 12, 64 u 81»* en todos los prompts.

<!--en:ac822f81-->
::: {.slide title="Incorporación de la regularización KL en el paso de grupo"}

<!--en:6d3a38b1-->
[Actualización de grupo con penalización KL]{.kicker}

<!--en:01690d03-->
Para impedir que la política colapse en el resquicio, `kl_group_step` incorpora el logaritmo del cociente de la KL inversa por muestra $-\beta \log\big(\pi_\theta(y \mid x)/\pi_{\textrm{ref}}(y \mid x)\big)$ directamente en la recompensa pasada a `d2l.group_step`:

<!--en:0c36e786-->
- **Gradiente insesgado de KL inversa:** Por la identidad del score de media cero $\mathbb{E}_{y \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y \mid x)] = 0$, ponderar $\nabla_\theta \log \pi_\theta$ por $r(x, y) - \beta \log(\pi_\theta/\pi_{\textrm{ref}})$ produce una estimación insesgada de $\nabla_\theta\big(\mathbb{E}[r] - \beta D_{\textrm{KL}}(\pi_\theta \Vert \pi_{\textrm{ref}})\big)$.

<!--en:0693e317-->
::: {.slide title="Predicción en forma cerrada del umbral del resquicio"}

<!--en:6e1b999e-->
[Análisis exacto del umbral]{.kicker}

<!--en:48306428-->
- **Razón de probabilidades de referencia:** Bajo $\pi_{\textrm{ref}}$, la respuesta comodín tiene logit $-4$ frente a $0$ en las respuestas ordinarias ($e^{-4} \approx 0.018$).

<!--en:8fb7e482-->
- **Umbral crítico ($\beta = 1/4$):** Para $\beta < 0.25$, la respuesta comodín es más probable que cada respuesta ordinaria en los prompts sin solución (concentra la mitad de la masa solo por debajo de $\beta \approx 0.16$), y para **$\beta > 0.25$** es menos probable.

<!--en:0c5a952c-->
::: {.slide title="Barrido empírico de beta frente a los óptimos inclinados exactos"}

<!--en:4908ec83-->
[Teoría y entrenamiento]{.kicker}

<!--en:2dedb715-->
El entrenamiento con `kl_group_step` ($K = 32$ muestras por prompt, 400 actualizaciones) para $\beta \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$ coincide con el óptimo inclinado en forma cerrada $\pi^\star$ dentro de un margen de $0.02$ en cada temperatura:

<!--en:4c677726-->
**El compromiso de la regularización:** En $\beta = 0$, la política logra una puntuación permisiva perfecta ($1.00$) al situar el $100\%$ de su masa en la respuesta comodín para `8*8` y `9*9` ($0.50$ de media para la respuesta comodín). Elevar $\beta$ a $0.3 > 0.25$ suprime la respuesta comodín ($0.04$), mientras que penalizar en exceso en $\beta = 0.5$ hace caer de nuevo la puntuación exacta (de $0.50$ a cerca de $0.25$).

<!--en:1dc6c8c8-->
::: {.slide title="Muestras desactualizadas, cocientes de secuencia y recorte asimétrico"}

<!--en:36e7595e-->
[Matices de sistemas a escala]{.kicker}

<!--en:5afa3bd5-->
- **Media geométrica de la secuencia (GSPO; Zheng et al., 2025):** Sustituye el producto explosivo $W = \prod_{t=1}^T \rho_t$ por $\bar{\rho} = W^{1/T} = \exp(\frac{1}{T}\sum_t \log \rho_t)$ en trayectorias largas de cadena de pensamiento.

<!--en:5b1beba5-->
- **Recorte asimétrico (`Clip-Higher` en DAPO; Yu et al., 2025):** Amplía la banda a $[0.80, 1.28]$ para que los tokens de razonamiento poco frecuentes con alta ventaja puedan crecer más rápido sin colapso de entropía.

<!--en:fd3c28d4-->
::: {.slide title="Group Relative Policy Optimization (GRPO)" layout="tight"}

<!--en:ac1abac1-->
[La actualización completa de GRPO]{.kicker}

<!--en:d21077ac-->
- **Nivel de referencia de grupo sin crítico (Shao et al., 2024):** Estandariza las recompensas en $K$ respuestas paralelas por prompt y optimiza el objetivo sustituto recortado menos $\beta k_3$.

<!--en:13bc412a-->
::: {.slide title="Group Relative Policy Optimization (GRPO) (código)" layout="tight"}

<!--en:ac1abac1-2-->
[La actualización completa de GRPO]{.kicker}

<!--en:8f969de1-->
::: {.slide title="Reutilización de grupos durante varias épocas en GRPO"}

<!--en:d441b4a8-->
[Diagnóstico de GRPO]{.kicker}

<!--en:20748ff3-->
Reutilizar un único grupo de $K = 32$ respuestas por prompt durante 4 épocas (`grpo_step`, $\epsilon_{\textrm{clip}} = 0.2$) eleva la puntuación exacta del verificador de $0.062$ ($\pi_{\textrm{ref}}$) a $0.111$ (1 época) y a **$0.137$** (4 épocas):

<!--en:bfa1b6a8-->
- En la época 1 todos los cocientes valen $\rho = 1.00$; tras el primer paso, los cocientes de las respuestas correctas ya superan $1.50$ ($> 1 + \epsilon_{\textrm{clip}}$), lo que confirma que el recorte de PPO/GRPO detiene la contribución adicional al gradiente sin acotar el propio paso en los parámetros.

<!--en:cd032209-->
::: {.slide title="El estimador KL k3 y su gradiente de KL directa"}

<!--en:ee041448-->
[Sutileza de la pérdida KL]{.kicker}

<!--en:fd565608-->
- **Pérdida directa frente a penalización en la recompensa (Tang y Munos, 2025):** Con $h = \log(\pi_\theta/\pi_{\textrm{ref}})$, derivar $k_1 = h$ directamente da un gradiente esperado nulo, mientras que $k_2 = \frac{1}{2}h^2$ (o incorporar $h$ a la recompensa) da el **gradiente de la KL inversa** (reduciendo la respuesta comodín a $0.017$).

<!--en:d6115dcc-->
- **Trampa de la KL directa en $k_3 = e^{-h} + h - 1$:** Derivar $k_3$ directamente produce el **gradiente de la KL directa** $\nabla_\theta D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi_\theta)$, que deja sin freno la infrecuente respuesta comodín en $0.500$.

<!--en:ba8778c7-->
::: {.slide title="Direct Preference Optimization: inversión de la inclinación"}

<!--en:0322729a-->
[Aprendizaje de preferencias sin interacción con el entorno]{.kicker}

<!--en:5e2c69d0-->
- **Cancelación de la función de partición (Rafailov et al., 2023):** Al sustituir $r(x, y)$ en la diferencia de Bradley-Terry $r(x, y_w) - r(x, y_l)$, el término $\beta \log Z(x)$ se cancela por completo.

<!--en:1f901682-->
- **Entropía cruzada binaria sin interacción con el entorno:** Entrena $\pi_\theta$ directamente sobre pares de preferencias registrados $(y_w \succ y_l)$ sin un modelo de recompensa aparte ni generación en línea.

<!--en:616985f8-->
::: {.slide title="Repaso de conceptos: crédito por token, recorte y herramientas"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:c9c37df1-->
Tres escenarios prácticos de postentrenamiento de LLM para poner a prueba lo aprendido:

<!--en:7c467c63-->
1. **Ventajas por token en prefijos erróneos:** En la tarea de dos dígitos `3*4 = 12` (política uniforme, $V(x) = 0.01, V(x, 1) = 0.1, V(x, 5) = 0$), ¿cuáles son las ventajas por token $A(s_1, 5)$ y $A(s_2, 2)$ para la respuesta errónea `52`, frente al peso de respuesta $r - V(x)$?

<!--en:d7bb1cee-->
2. **Acoplamiento por softmax tras el recorte:** En GRPO con $\epsilon_{\textrm{clip}} = 0.2$, si una respuesta correcta tiene $\hat{A} = +2.6$ y cociente $\rho = 1.9 > 1.2$, mientras que una respuesta errónea tiene $\hat{A} = -0.4$ y $\rho = 0.9 \in [0.8, 1.2]$, ¿puede la época siguiente aumentar todavía la probabilidad de la respuesta correcta?

<!--en:557b98b6-->
**Respuestas:**

<!--en:d62df1c8-->
1. El peso de respuesta asigna **$-0.01$ a ambos dígitos** (penalizando injustamente el `2` de las unidades); las ventajas por token dan **$A(s_1, 5) = -0.01$** y **$A(s_2, 2) = 0 - 0 = 0.00$** (al reconocer que, una vez elegido `5`, el fallo ya estaba decidido).

<!--en:1bc91bb3-->
2. **Sí.** Aunque el término recortado de la respuesta correcta tiene gradiente nulo, la respuesta errónea sin recortar empuja su propio logit *hacia abajo*, lo que aumenta la probabilidad de la respuesta correcta a través del denominador compartido de la función softmax.

<!--en:a11c69e0-->
::: {.slide title="Repaso de conceptos: crédito por token, recorte y herramientas (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:c4b54238-->
3. **Enmascaramiento de salidas de herramientas externas:** Cuando un LLM agéntico emite una consulta $y^{(1)}$, recibe la salida de un intérprete externo de Python $o \sim P_{\textrm{tool}}(\cdot \mid x, y^{(1)})$ y emite una respuesta final $y^{(2)}$, ¿por qué deben enmascararse los tokens de $o$ para excluirlos de $\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$?

<!--en:23db34b8-->
**Respuesta:**

<!--en:1b6b6468-->
3. La transición de la herramienta $P_{\textrm{tool}}(o \mid x, y^{(1)})$ no depende de $\theta$ y se cancela en el cociente de trayectorias; derivar $\log \pi_\theta(o \mid x, y^{(1)})$ infringe $\mathbb{E}[\nabla \log \pi] = 0$ y sesga al modelo para que alucine salidas de herramientas.

<!--en:bcc47f13-->
::: {.slide title="Resumen: métodos de postentrenamiento para modelos de lenguaje"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:34d4f4bd-->
| Método / Variante | Nivel de referencia / Crítico | Cociente y recorte | Regularización KL | Caso de uso principal y compromiso |

<!--en:308136cc-->
| **RLHF con PPO** | Cabezal de valor por token $\hat{V}_w(s_t)$ + GAE | $\rho_t$ por token recortado en $1 \pm 0.2$ | $-\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ por token en la recompensa | Crédito detallado por token, pero exige entrenar un LLM crítico independiente |

<!--en:a842cd9b-->
| **GRPO (Shao et al.)** | Estandarización de grupo $(r_j - \bar{r})/\sigma_r$ | $\rho_{j,t}$ por token recortado en $1 \pm 0.2$ | Pérdida directa $\beta k_3$ por token (gradiente de KL directa) | Ahorra $\sim 50\%$ de memoria del crítico; estándar para razonamiento verificable en matemáticas y código |

<!--en:e55862f8-->
| **DAPO / Dr. GRPO** | Media de grupo $r_j - \bar{r}$ (suprime divisores $\sigma_r, T_j$) | Asimétrico $[0.80, 1.28]$ (`Clip-Higher`) | A menudo $\beta = 0$ en verificadores exactos | Evita el colapso de entropía en tokens infrecuentes y elimina el sesgo de longitud |

<!--en:61c82ba7-->
| **GSPO (Zheng et al.)** | Nivel de referencia de grupo $\hat{A}_j$ | Media geométrica de secuencia $\bar{\rho} = W^{1/T}$ | Penalización KL por secuencia | Estabiliza los pesos de importancia en trayectorias muy largas de cadena de pensamiento |

<!--en:827418f5-->
| **DPO (Rafailov et al.)** | Implícito mediante pares $y_w$ frente a $y_l$ | Ninguno (pérdida supervisada sin interacción con el entorno) | Parametrización exacta de la KL inversa $\beta \log(\pi_\theta/\pi_{\textrm{ref}})$ | Ajuste rápido de preferencias sin interacción con el entorno, sin generación en línea ni modelo de recompensa |
