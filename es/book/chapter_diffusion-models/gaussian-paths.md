<!--en:a7b5ef60-->
# Trayectorias gaussianas: difusión y flow matching

<!--en:e59b98e2-->
Como mostró la :numref:`sec_diffusion-denoising`, un único nivel de ruido $\sigma$ no sirve a la vez para mezclar y para generar muestras nítidas: con un $\sigma$ pequeño, las cadenas de Langevin quedan atrapadas en sus modos iniciales, mientras que con un $\sigma$ grande se mezclan entre modos, pero muestrean una densidad muy desenfocada. La solución consiste en conectar la distribución de datos en $t = 0$ con una gaussiana unitaria en $t = 1$ a lo largo de una *trayectoria gaussiana* continua $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, y descender desde el ruido alto hasta el ruido nulo.

<!--en:43450d3c-->
Los modelos probabilísticos de difusión con eliminación de ruido (en inglés, denoising diffusion probabilistic models, DDPM) :cite:`ho2020denoising`, los modelos basados en scores :cite:`song2019generative,song2021score` y el flow matching :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` entrenan una única red condicionada al tiempo a lo largo de los niveles $t \in [0, 1]$ mediante regresión por mínimos cuadrados. Como todo objetivo habitual de entrenamiento (el punto limpio $\mathbf{x}_0$, el ruido $\boldsymbol\epsilon$, el score $\nabla \log p_t(\mathbf{x}_t)$, la velocidad $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ y la velocidad angular $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$) es una función afín de $\mathbf{x}_t$ y de la media a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$, una red entrenada para cualquiera de estos objetivos determina todos los demás. En esta sección definimos las trayectorias gaussianas estándar y su reloj compartido del logaritmo de la relación señal-ruido (log-SNR), comprobamos el muestreo de Langevin con recocido sobre scores exactos, deducimos el flow matching condicional y el diccionario de conversión de objetivos, y verificamos las redes entrenadas frente a la pérdida mínima exacta debida al ruido en la mezcla de tres modos.

<!--en:117b7e12-->
## Trayectorias de los datos al ruido

<!--en:3c6efd83-->
Para recorrer todos los niveles de ruido conviene ordenarlos en fila, cada uno etiquetado con un instante de tiempo.

<!--en:253436b9-->
### Señal, ruido y log-SNR

<!--en:befcb7b0-->
El punto ruidoso de la sección anterior, $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$, se convierte en una trayectoria en cuanto $\sigma$ crece con el tiempo. Esta trayectoria mantiene los datos en su magnitud original y deja crecer el ruido hasta que los datos resultan despreciables. Su varianza crece sin cota, de ahí el nombre de trayectoria con *explosión de varianza* (en inglés, variance-exploding, VE). Una red sobre esta trayectoria recibe entradas cuya magnitud aumenta con el ruido, por lo que un mismo conjunto de pesos debe manejar entradas de magnitud uno y, en el modelo de Song y Ermon para imágenes de CIFAR-10, entradas cincuenta veces mayores. Por ello, la mayoría de los modelos reducen la escala de los datos a medida que crece el ruido, lo que mantiene todas las entradas cerca de la unidad. Una *trayectoria gaussiana* es un par de funciones $\alpha_t$ y $\sigma_t$ en $t \in [0, 1]$ que define el punto ruidoso

<!--en:cef8d225-->
partiendo de $(\alpha_0, \sigma_0) = (1, 0)$. A diferencia de la trayectoria VE, las dos trayectorias de uso habitual terminan en ruido puro, $(\alpha_1, \sigma_1) = (0, 1)$, o muy cerca de él.

<!--en:8c9c9e7e-->
La trayectoria con *preservación de varianza* (en inglés, variance-preserving, VP) de DDPM :cite:`ho2020denoising` mantiene $\alpha_t^2 + \sigma_t^2 = 1$, de modo que los datos de varianza unitaria conservan varianza unitaria. Una tasa $\beta(t) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\, t$, que crece linealmente desde $\beta_{\min} = 0.1$ hasta $\beta_{\max} = 20$, fija la rapidez con que se olvidan los datos. En cada instante $dt$, la señal pierde la fracción $\beta(t)\, dt$ de su varianza, por lo que la fracción superviviente es la exponencial de menos la tasa integrada:

<!--en:ab10fa46-->
Los números $0.1$ y $20$ no son arbitrarios. Son las varianzas del primer y del último paso de DDPM, $10^{-4}$ y $0.02$, multiplicadas por sus $1{,}000$ pasos; la subsección siguiente muestra cómo los pasos se convierten en una tasa. Al final de la trayectoria, $\bar\alpha_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$, lo bastante cerca del ruido puro a todos los efectos. Si se sigue a lo largo del tiempo, un punto de la trayectoria VP describe un proceso de Ornstein-Uhlenbeck, un paseo aleatorio atraído hacia el origen (:numref:`sec_mdl-ornstein-uhlenbeck`), sobre un reloj que se acelera: tanto la atracción como la varianza del ruido escalan con $\beta(t)$, que es doscientas veces mayor al final que al principio.

<!--en:163cbdaa-->
La trayectoria *lineal* del flow matching y del rectified flow :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` traza una línea recta desde cada punto limpio hasta su ruido:

<!--en:8c23b723-->
Es la trayectoria más sencilla que termina exactamente en ruido, y cada ejemplo recorre su recta a velocidad constante. Esa sencillez la convirtió en la trayectoria del modelo predeterminado del capítulo y de muchos generadores de imágenes desde 2024 :cite:`Esser.Kulal.Blattmann.ea.2024`.

<!--en:f286d3e4-->
¿Cuándo dicen lo mismo dos trayectorias, en instantes distintos, a un modelo de eliminación de ruido? Lo que un modelo de eliminación de ruido puede inferir de $\mathbf{x}_t$ depende únicamente de la relación entre señal y ruido, medida mediante el *log-SNR* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$. Para verlo, multipliquemos un punto ruidoso por $c = 1/(\alpha_t + \sigma_t)$. Los coeficientes de $c\alpha_t \mathbf{x}_0 + c\sigma_t \boldsymbol\epsilon$ suman uno, por lo que el resultado es un punto de la trayectoria lineal, en el instante $\sigma_t/(\alpha_t + \sigma_t)$, con la misma relación entre señal y ruido. Multiplicar por un número conocido no hace perder nada, de modo que el punto tras el cambio de escala contiene la misma información que $\mathbf{x}_t$.

<!--en:3f7ff6f1-->
Por tanto, dos trayectorias leídas en instantes de igual $\lambda$ contienen la misma información sobre el punto limpio, y el log-SNR es un reloj que todas las trayectorias comparten. Va desde $+\infty$ en los datos hasta $-\infty$ en el ruido puro. La trayectoria lineal lo cubre por completo, mientras que la trayectoria VP se detiene cerca de $\lambda = -10$. Elegir una trayectoria equivale así a elegir la rapidez con que avanza este reloj, lo que determina dónde dedican su tiempo el entrenamiento y el muestreo.

<!--en:ae0b988f-->
`GaussianPath` almacena $\alpha_t$ y $\sigma_t$, calcula el log-SNR y genera $\mathbf{x}_t$. Sus constructores crean la trayectoria VP, la trayectoria lineal y una tercera trayectoria, la trayectoria coseno, que veremos más abajo.

<!--en:fb556c3a-->
En $t = 0.5$, la trayectoria lineal contiene señal y ruido a partes iguales, $\lambda = 0$. ¿Dónde se encuentra la trayectoria VP?

<!--en:8dc7e12e-->
A mitad del tiempo, la trayectoria VP es ya casi todo ruido, con $\alpha = 0.28$ y $\lambda \approx -2.5$, y en $t = 0.9$ conserva un dos por ciento de la señal frente al diez de la trayectoria lineal. Cruza $\lambda = 0$ cerca de $t = 0.26$, de modo que pasa tres cuartas partes del tiempo en el régimen donde domina el ruido (:numref:`fig_diffusion-paths`).

<!--en:247b1a8c-->
![Dos trayectorias gaussianas en un mismo reloj. (a) El coeficiente de señal $\alpha_t$ (línea continua) y el coeficiente de ruido $\sigma_t$ (línea discontinua) de la trayectoria con preservación de varianza, con $\beta(t)$ creciendo de $0.1$ a $20$, y de la trayectoria lineal. (b) Su log-SNR $\lambda_t$, recortado a $[-10, 10]$. La trayectoria con preservación de varianza alcanza mucho antes el régimen ruidoso.](../img/mdl-diffusion-paths.svg)

<!--en:0828cb12-->
Para imágenes pequeñas esto supone un desperdicio. :citet:`Nichol.Dhariwal.2021` observaron que en imágenes de $32$ y $64$ píxeles de lado el último tramo de la programación de DDPM aporta poco, porque la imagen desaparece mucho antes de $t = 1$. Su *trayectoria coseno* fija $\alpha_t = \cos\frac{\pi t}{2}$, salvo un pequeño desplazamiento cerca de los datos, y $\sigma_t = \sin\frac{\pi t}{2}$. Vuelve a ser una trayectoria VP, pero su $\bar\alpha_t$ decae casi linealmente en la zona central y cambia con lentitud en ambos extremos, por lo que se dedica menos tiempo a la región donde la imagen ya ha desaparecido.

<!--en:d3d09605-->
::: {.callout-important title="El reloj"}

<!--en:3405696a-->
En todo el libro los datos se sitúan en $t = 0$ y el ruido en $t = 1$, y todos los muestreadores avanzan de $t = 1$ a $0$. Los artículos de flow matching invierten el tiempo (:numref:`fig_mdl-dyn-time-conventions`): basta con sustituir su $t$ por $1 - t$, leer su ruido $\mathbf{x}_0$ como nuestro $\boldsymbol\epsilon$ y sus datos $\mathbf{x}_1$ como nuestro $\mathbf{x}_0$, e invertir el signo de todas las velocidades.

<!--en:d41b94e3-->
Los artículos sobre difusión escriben las mismas magnitudes con distintas notaciones. La :numref:`tab_diffusion-notation` sirve de referencia: reúne los símbolos que utiliza el capítulo a partir de aquí y la forma en que los escriben los artículos. Se puede omitir en una primera lectura y consultar cuando la notación de un artículo resulte un obstáculo.

<!--en:4c3b244e-->
:Notación del capítulo de difusión. Las secciones posteriores añaden algunos símbolos propios a medida que aparecen.

<!--en:2b476dec-->
| símbolo | significado | notación en los artículos |

<!--en:def4f6de-->
| $t \in [0, 1]$ | tiempo a lo largo de la trayectoria: datos en $0$, ruido en $1$ | datos en $t = 1$ en flow matching; un paso entero en DDPM |

<!--en:d072ade3-->
| $\mathbf{x}_0$, $\boldsymbol\epsilon$, $\mathbf{x}_t$ | un punto limpio, ruido gaussiano estándar, el punto ruidoso | $\mathbf{x}_1$ para los datos, $\mathbf{x}_0$ para el ruido en flow matching |

<!--en:088543ae-->
| $\alpha_t$, $\sigma_t$ | coeficientes de señal y de ruido de la trayectoria | $\sqrt{\bar\alpha_t}$, $\sqrt{1 - \bar\alpha_t}$ en DDPM, cuyo $\alpha_t$ es $1 - \beta_t$ |

<!--en:18f265d1-->
| $\bar\alpha_t = \alpha_t^2$, $\beta(t)$ | coeficiente de señal al cuadrado de la trayectoria VP, su tasa | |

<!--en:14ea50d1-->
| $k$, $T$, $\beta_k$ | paso de la cadena de DDPM, número de pasos, varianza añadida en el paso $k$ | $t$ por $k$ |

<!--en:da3d49e5-->
| $\lambda_t$ | log-SNR, $\log(\alpha_t^2 / \sigma_t^2)$ | $-\gamma(t)$ en VDM |

<!--en:8a878b57-->
| $\sigma$, $\tilde\sigma_i$ | un nivel de ruido de la trayectoria VE; el nivel $i$ de una escalera | $\sigma_i$ por $\tilde\sigma_i$ |

<!--en:18056bbe-->
| $p_t$, $\nabla \log p_t$ | densidad de $\mathbf{x}_t$, su score | |

<!--en:15afdbac-->
| $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$ | medias a posteriori de $\mathbf{x}_0$ y $\boldsymbol\epsilon$ dado $\mathbf{x}_t$; con subíndice $\boldsymbol\theta$, las predicciones de una red | $D_{\boldsymbol\theta}$ (un modelo de eliminación de ruido), $\boldsymbol\epsilon_{\boldsymbol\theta}$ |

<!--en:4b025bf8-->
| $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol\theta}$ | velocidad marginal de la trayectoria; una red que la predice | $u_t$, $v_t$ en flow matching, con el signo opuesto |

<!--en:f4675ca1-->
| $\mathbf{v}$ | $\alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$, el objetivo de la predicción de $\mathbf{v}$ | |

<!--en:37344ce8-->
| $\pi_k$, $\boldsymbol\mu_k$, $s$ | pesos, medias y desviación estándar de las componentes de la mezcla (aquí $k$ indexa las componentes) | |

<!--en:a14e6867-->
### La cadena de DDPM

<!--en:ffadd2bb-->
La trayectoria VP no nació como una trayectoria. :citet:`ho2020denoising` definieron una cadena de Markov de $T$ pasos pequeños, cada uno de los cuales encoge un poco el punto y añade un poco de ruido,

<!--en:e0b3ac0d-->
con variables gaussianas estándar independientes $\boldsymbol\epsilon_k$ y varianzas de paso $\beta_k \in (0, 1)$. Cada paso lleva varianza unitaria a varianza unitaria y, como los ruidos son gaussianos e independientes, $k$ pasos se componen en una sola extracción,

<!--en:e5d22fe0-->
en la que la señal superviviente es el producto de los factores de todos los pasos acumulados (la :numref:`sec_mdl-ddpm-discretized-sde` desarrolla la inducción). Esta forma cerrada explica por qué el entrenamiento nunca simula la cadena: cualquier $\mathbf{x}_k$ se obtiene a partir de $\mathbf{x}_0$ con una sola extracción gaussiana.

<!--en:212aee69-->
Situemos los pasos en los instantes $t_k = k/T$ y elijamos $\beta_k = 1 - \bar\alpha_{t_k} / \bar\alpha_{t_{k-1}}$. El producto se simplifica telescópicamente a $\bar\alpha_{t_k}$, y la cadena coincide con la trayectoria VP evaluada sobre una malla. En una malla fina, $\beta_k \approx \beta(t_k)/T$, por lo que las varianzas de paso y la tasa son una misma magnitud, medida por paso y por unidad de tiempo. La :numref:`fig_diffusion-forward-reverse` muestra la cadena directa y la cadena inversa que recorre la generación.

<!--en:be27e92e-->
![Modelo gráfico de un modelo de difusión. El proceso directo (arriba) es una cadena de Markov fija de transiciones gaussianas desde los datos $\mathbf{x}_0$ hasta el ruido $\mathbf{x}_T$; el proceso inverso (abajo) es una cadena aprendida de transiciones gaussianas cuyas medias predice una red.](../img/mdl-diffusion-forward-reverse.svg)

<!--en:403f6572-->
`grid` devuelve $\alpha$ y $\sigma$ en instantes uniformemente espaciados desde el ruido hasta los datos, que forman la malla predeterminada de los muestreadores del capítulo.

<!--en:b92badcf-->
¿Qué varianzas de paso produce esta trayectoria para $T = 1000$? A partir de $\beta_k \approx \beta(t_k)/T$ esperamos alrededor de $10^{-4}$ para el primer paso y $0.02$ para el último. La malla enumera los instantes desde el extremo del ruido, por lo que sus primeros elementos corresponden al último paso.

<!--en:ab9e594f-->
Los pasos crecen de $1.1 \cdot 10^{-4}$ a $0.0198$, cerca de la programación lineal de Ho et al., que va de $10^{-4}$ a $0.02$. Después de mil pasos sobrevive un factor $\sqrt{\bar\alpha_T} \approx 0.007$ de los datos.

<!--en:4d881b37-->
### Recocido a través de niveles de ruido

<!--en:465970f9-->
¿Logra un recorrido por muchos niveles de ruido lo que uno solo no pudo? Los scores de la mezcla desenfocada se conocen de forma exacta, de modo que podemos comprobarlo antes de entrenar ninguna red, descendiendo por la trayectoria VE de la sección anterior. Ejecutamos la actualización de Langevin $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\,\boldsymbol\xi$ de la :numref:`sec_diffusion-denoising`, con ruido gaussiano nuevo $\boldsymbol\xi$, a lo largo de una *escalera* de diez niveles de ruido $\tilde\sigma_i$, espaciados uniformemente en escala logarítmica desde $3$ hasta $0.05$. Cada nivel da $100$ pasos con el score exacto y parte de donde terminó el nivel anterior. Su tamaño de paso $h_i = 0.1\, \tilde\sigma_i^2$ disminuye con el cuadrado del nivel, para que el ruido de cada paso, $\sqrt{h_i} \approx 0.3\, \tilde\sigma_i$, se mantenga como una fracción fija del desenfoque actual.

<!--en:0ba4115e-->
El control emplea los mismos $1{,}000$ pasos en el nivel más fino, con el tamaño de paso $h = 0.05$ de la sección anterior. Ese paso es doscientas veces mayor que el de la escalera en el mismo nivel, lo que da al control todas las oportunidades de cruzar un valle. Ambos parten de los mismos $2{,}000$ puntos extraídos de $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$. Si la idea es correcta, la escalera llegará cerca de los pesos $0.5$, $0.3$ y $0.2$, y el control cerca de un tercio en cada modo.

<!--en:01b045a9-->
La escalera se aproxima a los pesos reales con un margen de unos $0.03$, con entre un uno y un dos por ciento de puntos dispersos, alejados de todos los modos, frente a aproximadamente un uno por ciento en los propios datos. El control reproduce bien la dispersión alrededor de cada modo, pero conserva los pesos de sus puntos de partida, cerca de un tercio cada uno. Las proporciones se deciden en los niveles gruesos, donde la densidad suavizada carece de valles; los niveles finos solo perfilan cada modo. Un modelo de difusión reparte el trabajo de la misma manera a lo largo de su trayectoria. Como aquí no intervino ninguna red, este experimento pone a prueba la idea por sí sola, y cualquier fallo posterior será responsabilidad de la red.

<!--en:ecf581e1-->
Esta *dinámica de Langevin con recocido* (en inglés, annealed Langevin dynamics) permitió muestrear el primer generador de este tipo, la red de score condicionada al ruido de :citet:`song2019generative`. Una sola red recibe el nivel de ruido como entrada y se entrena mediante denoising score matching en cada nivel de la escalera, ponderado por $\tilde\sigma_i^2$ (:numref:`sec_mdl-score-based-generative-modeling`). Sus niveles, tamaños de paso y números de pasos se fijaban a mano, algo delicado en dimensiones altas (ejercicio :exref:`ex_gaussian-paths-ladder-spacing`). Una trayectoria sustituye los diez niveles por un continuo, y una sola red debe aprenderlos todos.

<!--en:11f4f331-->
## Regresión sobre el campo marginal

<!--en:ff244abe-->
Una sola red debe servir para todos los puntos de la trayectoria. Primero decidimos qué debe aprender en cada uno y luego buscamos una regresión que se lo enseñe sin conocer la respuesta.

<!--en:784ef711-->
### Objetivos condicionales y campos marginales

<!--en:846890c0-->
La red de la sección anterior aprendió, en un único nivel de ruido, el score y con él, mediante la fórmula de Tweedie, la media a posteriori del punto limpio, $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$. En todo instante, este único objeto proporciona el score e indica en qué dirección debe moverse un punto ruidoso. Depende de toda la distribución de datos y es desconocido. Si condicionamos además en el punto limpio, el problema se vuelve trivial: dado $\mathbf{x}_0$, la mejor estimación de $\mathbf{x}_0$ es el propio $\mathbf{x}_0$.

<!--en:700fa94a-->
Un muestreador necesitará saber hacia dónde mover un punto ruidoso, así que pidámosle a la red esa dirección directamente. Un punto limpio y una realización aleatoria de ruido se desplazan con la *velocidad condicional* $\dot{\mathbf{x}}_t = \dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, que en la trayectoria lineal es la constante $\boldsymbol\epsilon - \mathbf{x}_0$. Muchos puntos de este tipo pasan por un $\mathbf{x}$ dado en el instante $t$, cada uno en su propia dirección, y la nube en su conjunto se mueve allí con su velocidad media,

<!--en:8ea71d08-->
la *velocidad marginal*. Donde solo un punto limpio puede haber producido $\mathbf{x}$, coincide con la velocidad de ese punto; donde pueden haberlo producido varios, es su promedio, ponderado por la probabilidad de cada uno.

<!--en:c50f192d-->
Para la mezcla, este campo es exacto. Dado el modo, $\mathbf{x}_0$ y $\boldsymbol\epsilon$ son conjuntamente gaussianos con $\mathbf{x}_t$, de modo que sus medias condicionales son lineales en $\mathbf{x}_t$, y `velocity` las promedia sobre los modos usando sus probabilidades a posteriori.

<!--en:c7c18f28-->
Para datos reales no podemos calcular este campo, pero sí aprenderlo. El método de mínimos cuadrados recupera una media condicional, de modo que una esperanza condicional se aprende mediante regresión sobre la magnitud que aparece dentro de ella. Así es como el denoising score matching recuperó el score. Para la velocidad, la regresión produce la pérdida de *flow matching condicional*, que difiere de la regresión sobre el campo marginal desconocido únicamente en una constante $C$ que no depende de la red:

<!--en:83f84269-->
Ambos miembros tienen el mismo minimizador, por lo que una red entrenada con las velocidades de cada ejemplo aprende la velocidad marginal (la demostración figura en la :numref:`sec_mdl-flow-matching`). Nunca necesitamos $\mathbf{u}_t$ para aprenderlo, del mismo modo que el modelo de eliminación de ruido nunca necesitó el score. La :numref:`fig_diffusion-blueprint` muestra ambas perspectivas en la mezcla. Con $\mathbf{x}_t = \mathbf{x}$ fijo, la velocidad condicional $\boldsymbol\epsilon - \mathbf{x}_0$ de la trayectoria lineal es igual a $(\mathbf{x} - \mathbf{x}_0)/t$, y la figura representa su opuesto, que es la dirección en la que avanza un muestreador.

<!--en:42e2bbc2-->
![Perspectiva condicional y perspectiva marginal de la trayectoria lineal en la mezcla, calculadas de forma exacta. (a) Trayectoria condicional de un punto limpio $\mathbf{x}_0$ del modo de mayor peso: círculos de radio $2\sigma_t$ alrededor de $\alpha_t\mathbf{x}_0$ en cinco instantes de $0$ a $1$. (b) Trayectoria marginal: curvas de nivel de $p_t$ en los mismos instantes. (c) Campo condicional $-(\mathbf{x} - \mathbf{x}_0)/t$ en $t = 0.5$, dirigido hacia ese único punto. (d) Campo marginal $-\mathbf{u}_{0.5}(\mathbf{x})$, promedio a posteriori de los campos condicionales.](../img/mdl-diffusion-blueprint.svg)

<!--en:9dfdc739-->
`target` calcula el objetivo por ejemplo en cualquier trayectoria, y el entrenamiento de más abajo le pide la velocidad. `rates` le suministra $\dot\alpha_t$ y $\dot\sigma_t$ mediante diferenciación en modo directo, de modo que ninguna trayectoria requiere escribir sus derivadas a mano. Los demás tipos, así como `x0_eps`, que convierte una predicción de vuelta en $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$, se abordarán en la subsección siguiente.

<!--en:66bb77c0-->
Ahora el método cabe en una sola celda. Cada paso extrae $512$ puntos nuevos de la mezcla, con un instante y un ruido para cada uno, y ajusta por regresión `TimeMLP` (la pequeña red de la sección anterior que recibe el punto y características sinusoidales del tiempo) sobre la velocidad condicional de la trayectoria lineal. El entrenamiento ejecuta $40{,}000$ pasos de Adam con una tasa de aprendizaje con decaimiento cosenoidal y mantiene una media móvil de los pesos con una vida media de $700$ pasos. Los pesos promediados suavizan el ruido de los últimos pasos y son los que evaluamos a continuación. Como cada lote es nuevo, no hay ningún conjunto de entrenamiento que memorizar, a diferencia de los $2{,}000$ puntos fijos de la sección anterior (el ejercicio :exref:`ex_gaussian-paths-memorization` analiza qué ocurre cuando sí lo hay). Cada red se entrena en uno o dos minutos en una sola GPU.

<!--en:7f25a388-->
Cada punto de la curva promedia $400$ pasos. La pérdida se estabiliza cerca de $5$ al cabo de unos pocos miles de pasos, muy por encima de cero. ¿Se ha atascado la red? Veremos que ninguna red puede hacerlo mucho mejor.

<!--en:af092958-->
### Objetivos equivalentes

<!--en:787aa193-->
La red de DDPM predice el ruido, mientras que otras predicen el punto limpio. ¿Cambia esta elección lo que aprende la red? Para un $\mathbf{x}_t$ fijo, no se trata de magnitudes distintas. Al tomar la media a posteriori en ambos miembros de la :eqref:`eq_diffusion-gaussian-path` obtenemos $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$ con $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$, de modo que cada una determina a la otra.

<!--en:174daa88-->
El score es una tercera perspectiva del mismo objeto. La fórmula de Tweedie de la sección anterior establece que $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p_\sigma(\tilde{\mathbf{x}})$ para $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$. La aplicamos con $\alpha_t \mathbf{x}_0$ en el papel del punto limpio y $\sigma_t$ como nivel de ruido. Entonces $\alpha_t \hat{\mathbf{x}}_0 = \mathbf{x}_t + \sigma_t^2 \nabla \log p_t(\mathbf{x}_t)$, y el score es

<!--en:a1bb298f-->
El score apunta desde $\mathbf{x}_t$ hacia la media a posteriori escalada y equivale a la predicción del ruido dividida por $-\sigma_t$.

<!--en:bc3c1057-->
La velocidad marginal de la :eqref:`eq_diffusion-marginal-velocity` es $\dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$; al eliminar $\hat{\mathbf{x}}_0$ entre esta expresión y el score obtenemos la identidad entre el score y la velocidad

<!--en:dfb44afe-->
En la trayectoria lineal, donde $\dot\alpha_t = -1$ y $\dot\sigma_t = 1$, adopta la forma

<!--en:ccc4dfbd-->
La velocidad es un múltiplo conocido del punto más un múltiplo conocido del score, ambos fijados por la trayectoria. Un modelo de velocidad es un modelo de score disfrazado.

<!--en:0d89d092-->
Muchos modelos de imágenes emplean un quinto objetivo, la *predicción de $\mathbf{v}$* :cite:`Salimans.Ho.2022`, con $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$. En una trayectoria VP podemos escribir $\alpha_t = \cos\phi_t$ y $\sigma_t = \sin\phi_t$, de modo que $\mathbf{v} = d\mathbf{x}_t/d\phi_t$ es la velocidad por unidad de ángulo en lugar de por unidad de tiempo. En la trayectoria coseno sin su pequeño desplazamiento, $\phi_t = \pi t/2$, y $\mathbf{v}$ equivale a $2/\pi$ veces la velocidad (ejercicio :exref:`ex_gaussian-paths-v-to-velocity`). Salimans y Ho la introdujeron para muestreadores con muy pocos pasos, que consultan la red sobre todo con una relación señal-ruido baja. En ese régimen, una predicción del ruido solo produce el punto limpio tras dividir por un $\alpha_t$ pequeño, mientras que $\mathbf{v}$ lo proporciona sin ninguna división.

<!--en:dabe2726-->
Los cinco objetivos son funciones afines de $\mathbf{x}_t$ y de una misma media a posteriori, con coeficientes que dependen únicamente de la trayectoria y del tiempo. Llamamos *oráculo* a la media a posteriori exacta, el predictor que aprendería una red perfecta sea cual sea su objetivo, y *diccionario* a las conversiones entre objetivos. La :numref:`tab_mdl-score-noise-velocity` recoge el diccionario completo. `target` lo recorre en una dirección, desde $(\mathbf{x}_0, \boldsymbol\epsilon)$ hasta un objetivo de cualquier tipo, mientras que `x0_eps`, definida junto a ella más arriba, lo recorre en sentido inverso, desde una predicción de cualquier tipo hasta $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$. Así pues, una red entrenada con un objetivo determina todos los demás, y lo mismo ocurre con una red entrenada en otra trayectoria, evaluada en el instante con igual log-SNR.

<!--en:43947d35-->
Veamos el diccionario en acción en un punto concreto. Para la mezcla, `oracle` devuelve los valores exactos de $\hat{\mathbf{x}}_0$ y $\hat{\boldsymbol\epsilon}$, por lo que cualquier pérdida o muestreador puede utilizarlo en lugar de una red. En el punto $(0.5, -0.5)$ de la trayectoria VP en $t = 0.5$, donde $\alpha = 0.28$ y $\sigma = 0.96$, imprimimos todos los objetivos. La última línea aplica al punto un cambio de escala por $1/(\alpha + \sigma)$ para llevarlo a la trayectoria lineal con igual log-SNR, $t = 0.773$, y evalúa allí el campo exacto `velocity`: una fórmula distinta en un punto distinto. Debería devolver $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$, que las dos primeras líneas nos permiten calcular de antemano.

<!--en:7d695d89-->
El punto limpio se predice en $(0.29, -0.98)$, dentro del triángulo formado por las tres medias $(-2.5, -1.5)$, $(2.5, -1.5)$ y $(0, 2.5)$ y lejos de todas ellas, porque con $\alpha = 0.28$ la distribución a posteriori aún se reparte entre los tres modos. El score es la predicción del ruido dividida por $-0.96$, y el campo de la trayectoria lineal devuelve $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$. Cinco objetivos en dos trayectorias provienen de una sola media a posteriori.

<!--en:3f0cfe1d-->
¿Con qué objetivo debemos entrenar entonces? A una red que alcanzara el oráculo le daría igual. Sin embargo, una red real no lo alcanza, y dos hechos prácticos deciden la elección. En primer lugar, un predictor del ruido no dice nada sobre el punto limpio en ruido puro, donde $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ divide por cero; por eso corresponde a una trayectoria cuyo $\alpha_t$ se mantenga positivo, como VP. En segundo lugar, los objetivos ponderan los instantes de manera distinta. En la trayectoria lineal, la pérdida de velocidad equivale a la pérdida del ruido ponderada por $1/(1 - t)^2$ y a la pérdida del punto limpio ponderada por $1/t^2$ (ejercicio :exref:`ex_gaussian-paths-prediction-targets`), de modo que errores cuadráticos iguales en la velocidad implican errores pequeños en el ruido cerca del extremo ruidoso y errores pequeños en el punto limpio cerca de los datos. En la práctica predominan tres combinaciones: la velocidad en la trayectoria lineal, $\mathbf{v}$ en una trayectoria coseno y el ruido en una trayectoria VP. Ninguna de las tres es incorrecta, y el diccionario permite convertir entre ellas.

<!--en:364e2a34-->
La *pérdida simple* de DDPM :cite:`ho2020denoising` ajusta la red por regresión sobre el ruido,

<!--en:e3539b04-->
El score de cada ejemplo, el de la densidad condicional $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ de $\mathbf{x}_t$ dado $\mathbf{x}_0$, es $-\boldsymbol\epsilon/\sigma_t$, por lo que la pérdida simple equivale a denoising score matching en cada nivel, ponderado por $\sigma_t^2$ (:numref:`sec_mdl-ddpm-discretized-sde`). Ho et al. la dedujeron a partir de una cota variacional sobre la verosimilitud y luego prescindieron de los pesos en $t$ de dicha cota, porque las muestras resultaban mejores sin ellos. El segundo modelo adopta la elección de DDPM —el objetivo de ruido en la trayectoria VP— sin cambiar nada más.

<!--en:8b6bf4ab-->
Si ambas redes se han entrenado bien, el diccionario garantiza que contienen la misma media a posteriori pese a sus distintas trayectorias y objetivos. La pérdida mínima debida al ruido nos permite comprobarlo.

<!--en:576df726-->
### La pérdida mínima debida al ruido

<!--en:43d1e1e1-->
¿Por qué la pérdida de velocidad se estabilizó cerca de $5$? Cada objetivo contiene el ruido de su propio ejemplo, que ninguna red puede predecir a partir de $\mathbf{x}_t$. Incluso el oráculo conserva la varianza condicional del objetivo, promediada a lo largo de la trayectoria. Esta *pérdida mínima debida al ruido* (en inglés, loss floor), que ya apareció en la sección anterior para un solo nivel de ruido, es la constante $C$ de la :eqref:`eq_diffusion-cfm-loss`. Una vez fijado $\mathbf{x}_t$, el ruido vale $(\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$, de modo que todo objetivo es $c_t \mathbf{x}_0$ más una función de $\mathbf{x}_t$, y su mínimo en el instante $t$ es

<!--en:d848d5fb-->
Para el punto limpio se tiene $c_t = 1$, para el ruido $c_t = -\alpha_t/\sigma_t$ y para la velocidad de la trayectoria lineal $c_t = -1/t$. Los objetivos solo difieren en cuánto amplifican una misma varianza a posteriori.

<!--en:7112c213-->
Cerca de los datos podemos predecir el valor numérico. En $t = 0.1$ los modos siguen muy separados en comparación con el ruido, por lo que la distribución a posteriori corresponde a un único modo gaussiano, con varianza $s^2 \sigma_t^2 / (\alpha_t^2 s^2 + \sigma_t^2)$ por coordenada. Al multiplicarla por $c_t^2$ y sumarla sobre las dos coordenadas se obtiene la pérdida mínima del objetivo de ruido, $2\alpha_t^2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$, y la de la velocidad en la trayectoria lineal, $2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$, donde $\sigma_t = t$. Con $s = 0.5$, la trayectoria VP ($\alpha = 0.95$, $\sigma = 0.32$) tiene una pérdida mínima del ruido de aproximadamente $1.37$, y la trayectoria lineal ($\alpha = 0.9$, $\sigma = 0.1$), una pérdida mínima de la velocidad de $2.35$.

<!--en:e2a625ea-->
La celda mide cada pérdida mínima sobre un millón de realizaciones aleatorias, en tres instantes y promediada sobre $t$, junto con su error estándar. La pérdida de cualquier red se descompone en ese mínimo más la distancia cuadrática media entre su predicción y la del oráculo, ya que el error del oráculo no está correlacionado con ninguna función de $\mathbf{x}_t$. Por ello, la celda mide directamente el exceso de la red promediada sobre el mínimo como esa distancia (columna `excess`), e imprime junto a él la pérdida de entrenamiento de los últimos $1{,}000$ pasos (columna `train loss`). La última línea utiliza la red de velocidad como predictor del ruido en la trayectoria VP: `eps_from_velocity` traslada cada punto a la trayectoria lineal con igual log-SNR, consulta allí la red de velocidad y convierte su respuesta en $\hat{\boldsymbol\epsilon}$ mediante `x0_eps`.

<!--en:7f80245f-->
Las pérdidas mínimas en $t = 0.1$ coinciden con la estimación analítica de un solo modo con una diferencia inferior a $0.01$. A lo largo de la trayectoria, ambos mínimos evolucionan en sentidos opuestos: el del ruido alcanza su mayor valor cerca de $t = 0$ (donde un ruido pequeño resulta indistinguible de la varianza interna del modo) y desciende hasta $0.002$ en $t = 0.9$, mientras que el de la velocidad sube hasta $\approx 9$ en $t = 0.9$ antes de estabilizarse en $\operatorname{tr}\textrm{Cov}[\mathbf{x}_0]$ en $t = 1$ (ejercicio :exref:`ex_gaussian-paths-loss-floor`). Promediados sobre $t \sim U(0, 1)$, los mínimos difieren en un orden de magnitud ($0.54$ para el ruido frente a $4.9$ para la velocidad) debido al factor de escala $c_t^2$ del objetivo y a los distintos relojes de ambas trayectorias.

<!--en:da58ebf7-->
Ambas redes entrenadas alcanzan sus mínimos teóricos: el error cuadrático medio respecto al oráculo exacto (`excess`) es de $0.0002$ para la red de ruido y de $0.001$ para la red de velocidad, muy por debajo del error estándar de Monte Carlo del propio mínimo. Además, cuando la red de velocidad de la trayectoria lineal se consulta como predictor del ruido VP mediante `eps_from_velocity`, alcanza exactamente la misma pérdida ($0.540$) y el mismo exceso ($0.0002$) que la red entrenada directamente con el objetivo de ruido VP. Ambas redes han aprendido la misma media a posteriori subyacente. (Un objetivo de score sin ponderar, $-\boldsymbol\epsilon/\sigma_t$, divide la pérdida mínima del ruido por $\sigma_t^2$ y diverge cuando $t \to 0$, motivo por el cual las redes de score ponderan el objetivo de DSM por $\sigma_t^2$, lo que lo reduce a la predicción del ruido). Convertir estos campos aprendidos en muestras es el tema de la :numref:`sec_diffusion-integration`.

<!--en:30ac03ff-->
## Resumen

<!--en:759327f9-->
Una trayectoria gaussiana $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ interpola entre los datos limpios en $t = 0$ y el ruido gaussiano en $t = 1$, y todas estas trayectorias comparten un reloj canónico dado por el logaritmo de la relación señal-ruido $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$. El recocido a lo largo de los niveles de ruido resuelve el dilema de un único nivel, ya que los niveles de ruido alto establecen los pesos globales de los modos a través de valles suavizados, mientras que los niveles de ruido bajo perfilan cada modo. La regresión sobre objetivos condicionales para cada ejemplo ($\mathbf{x}_0$, $\boldsymbol\epsilon$, $-\boldsymbol\epsilon/\sigma_t$, $\mathbf{v}$ o $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$) entrena una red para que produzca la esperanza condicional correspondiente dado $\mathbf{x}_t$; como los cinco objetivos son funciones afines de $\mathbf{x}_t$ y $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$, un único predictor entrenado determina los cinco en cualquier trayectoria gaussiana. Por último, todo objetivo de regresión para cada ejemplo tiene una pérdida mínima debida al ruido de valor positivo, $c_t^2\, \mathbb{E}\operatorname{tr}\textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$, originada por la realización no observada del ruido; por tanto, la exactitud del predictor se mide por el exceso de pérdida por encima de ese mínimo y no por la pérdida de entrenamiento bruta.

<!--en:2294243a-->
## Ejercicios

<!--en:30930e21-->
1. **De $\mathbf{v}$ a la velocidad.** En el punto $\mathbf{x} = (0.5, -0.5)$ de la trayectoria VP en $t = 0.5$, donde $\alpha_t = 0.28$ y $\sigma_t = 0.96$, el texto imprimió la predicción exacta $\hat{\mathbf{v}} = (-0.15, 0.88)$.
    1. En una trayectoria VP se cumple $\alpha_t^2 + \sigma_t^2 = 1$. Demuestre que $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x} - \sigma_t \hat{\mathbf{v}}$ y $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x} + \alpha_t \hat{\mathbf{v}}$, y recupere a mano los valores impresos de $\hat{\mathbf{x}}_0$ y $\hat{\boldsymbol\epsilon}$. Redondear las entradas a dos cifras introduce un error de aproximadamente $0.01$.
    1. Escriba $\alpha_t = \cos\phi_t$ y $\sigma_t = \sin\phi_t$. Demuestre que la velocidad es $\mathbf{u}_t = \dot\phi_t\, \mathbf{v}$, de modo que $\mathbf{v}$ es la velocidad por unidad de ángulo, y deduzca el factor $2/\pi$ de la trayectoria coseno.
    1. Para la trayectoria VP de esta sección, demuestre que $\dot\phi_t = \beta(t)\, \alpha_t / (2 \sigma_t)$. Evalúela en $t = 0.5$ y recupere la velocidad impresa $(-0.22, 1.29)$ a partir de $\hat{\mathbf{v}}$, dentro del margen de redondeo del primer apartado.
   :exlabel:`ex_gaussian-paths-v-to-velocity`

<!--en:78362d2f-->
1. **Objetivos de velocidad, ruido y punto limpio.** En la trayectoria lineal, tome la media a posteriori de $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$.
    1. Demuestre que la velocidad marginal es igual tanto a $(\mathbf{x} - \hat{\mathbf{x}}_0)/t$ como a $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$.
    1. Según el primer apartado, un error en $\hat{\mathbf{x}}_0$ llega a la velocidad dividido por $t$, y un error en $\hat{\boldsymbol\epsilon}$, dividido por $1 - t$. ¿Cerca de qué extremo de la trayectoria resulta cada predicción una mala fuente para obtener la velocidad, y cómo explica esto por qué nunca se consulta un modelo de ruido en $\alpha = 0$? (El ejercicio :exref:`ex_mdl-flow-matching-transport-target-conditioning` de la :numref:`sec_mdl-flow-matching-transport` desarrolla la propagación de errores entre todos los objetivos en la trayectoria coseno).
    1. Demuestre que la pérdida de velocidad de $\mathbf{u}_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}_{0,\boldsymbol\theta})/t$ equivale a la pérdida del punto limpio $\mathbb{E}\|\hat{\mathbf{x}}_{0,\boldsymbol\theta} - \mathbf{x}_0\|^2$ ponderada por $1/t^2$, y que la pérdida de velocidad de $\mathbf{u}_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ equivale a la pérdida de ruido ponderada por $1/(1 - t)^2$. ¿Qué instantes enfatiza el flow matching respecto a cada una de las dos pérdidas sin ponderar?
   :exlabel:`ex_gaussian-paths-prediction-targets`

<!--en:ee1080ed-->
1. [code] **La pérdida mínima debida al ruido.** Utilice `oracle` y `floor_and_excess`.
    1. Represente gráficamente la pérdida mínima debida al ruido del objetivo de velocidad en la trayectoria lineal y la del objetivo de ruido en la trayectoria VP en función de $t$ sobre una cuadrícula en $(0, 1)$. ¿Dónde alcanza cada una su máximo? La pérdida de entrenamiento impresa es una media sobre $1{,}000$ minilotes de $512$ puntos; estime su error estándar a partir de `losses_v` y compárelo con la brecha entre la pérdida de entrenamiento impresa y ese mínimo.
    1. Sea $\boldsymbol\Sigma$ la matriz de covarianza de la mezcla, con valores propios $\kappa_1, \kappa_2$. Para datos gaussianos con esta covarianza, demuestre que el mínimo de pérdida de velocidad en la trayectoria lineal en el instante $t$ es $\sum_i \kappa_i / \big((1 - t)^2 \kappa_i + t^2\big)$. Añada esta curva a la gráfica y explique por qué no puede situarse por debajo del mínimo de la mezcla. ¿Por qué coinciden ambos mínimos en los dos extremos de la trayectoria?
    1. El objetivo de score $-\boldsymbol\epsilon/\sigma_t$ tiene el mínimo del objetivo de ruido dividido por $\sigma_t^2$. Evalúelo en la trayectoria VP en $t = 0.01$, $0.1$ y $0.5$, y explique por qué no se entrena ninguna red sobre este objetivo con $t$ uniforme en $(0, 1)$.
    1. La pérdida de entrenamiento del modelo de ruido es aproximadamente una décima parte de la del modelo de velocidad. ¿Es mejor modelo? En los instantes VP $t \in \{0.1, 0.5, 0.9\}$, mida el error de cada red frente al oráculo en una unidad común, $\mathbb{E}\|\hat{\mathbf{x}}_0 - \hat{\mathbf{x}}_0^\star\|^2$, donde $\hat{\mathbf{x}}_0^\star$ proviene de `oracle`. Convierta `ema_eps` con `vp.x0_eps`, y `ema_v` con `eps_from_velocity` seguido de $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$. Utilice los factores $c_t$ del texto para explicar por qué difieren tanto las pérdidas brutas. ¿Qué comparación permite ordenar los dos modelos: las pérdidas brutas, sus excesos sobre los mínimos o los errores en una unidad común?

    *El apartado (d) está adaptado de CMU 10-799, [Homework 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf) (primavera de 2026), pregunta 3(a).*
   :exlabel:`ex_gaussian-paths-loss-floor`

<!--en:c888bbb3-->
1. **Espaciado de la escalera en altas dimensiones.** ● Suponga que los datos consisten en un único punto en el origen de $\mathbb{R}^d$, de modo que $p_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$, y que la escalera es geométrica con razón $q = \tilde\sigma_{i-1}/\tilde\sigma_i > 1$.
    1. Demuestre que $r = \|\mathbf{x}\|$ para $\mathbf{x} \sim p_{\tilde\sigma}$ satisface $\mathbb{E}[r^2] = d\tilde\sigma^2$ y $\textrm{Var}[r^2] = 2d\tilde\sigma^4$, y concluya que $r$ sigue aproximadamente una distribución $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$ para $d$ grande.
    1. Una cadena que sale del nivel $i - 1$ con una muestra de $p_{\tilde\sigma_{i-1}}$ entra en el nivel $i$ con un radio que, con alta probabilidad, pertenece a $\tilde\sigma_{i-1}(\sqrt d \pm 3/\sqrt 2)$. Demuestre que $p_{\tilde\sigma_i}$ asigna la masa $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$ a este intervalo, donde $\Phi$ es la función de distribución normal estándar. ¿Por qué una masa cercana a cero implica que la cadena comienza el nivel en una región donde la red casi no ha visto entradas de entrenamiento?
    1. :citet:`Song.Ermon.2020` eligen $q$ de modo que esta masa sea aproximadamente un medio. Despeje $q$ para $d = 3072$, la dimensión de las imágenes de CIFAR-10, y cuente los niveles desde $\tilde\sigma = 50$ hasta $0.01$. Compare el resultado con los $232$ niveles de su modelo para CIFAR-10.
    1. El nivel superior también debe ser lo bastante grueso como para fusionar los modos. Dos componentes gaussianas iguales situadas en $\pm\mu$ con varianza $v$ tienen un único modo exactamente cuando $\mu^2 \le v$ (ejercicio :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` de la :numref:`sec_mdl-fokker-planck-probability-flow`). Aplique este criterio a los dos modos inferiores de la mezcla para estimar el nivel de ruido al que se fusionan y compárelo con el nivel superior de $3$ de la escalera.
   :exlabel:`ex_gaussian-paths-ladder-spacing`

<!--en:827c8cfd-->
5. [code] **El óptimo exacto memoriza.** Un conjunto de entrenamiento finito es en sí mismo una distribución, una mezcla de masas puntuales, y su campo de velocidades exacto es conocido. :citet:`Bertrand.Gagneux.Massias.ea.2025` parten de que seguir este campo desde el ruido reproduce los puntos de entrenamiento y se preguntan por qué, en cambio, las redes entrenadas generalizan.
    1. Extraiga $64$ puntos de la mezcla y entrene `TimeMLP(256, 3)` con `regression_loss(linear, 'velocity')` sobre lotes extraídos únicamente de estos puntos.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` es la distribución empírica (pase también `device`), y su método `velocity` es el campo exacto para $t > 0$. Sígalo, junto con la red entrenada, desde los mismos $2{,}000$ puntos iniciales tomados de una normal estándar, con $100$ pasos rectos $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ en $t = 1, 0.99, \ldots, 0.01$. Para ambos conjuntos de muestras, represente gráficamente el histograma de la distancia al punto de entrenamiento más cercano.
    1. ¿Qué campo reproduce el conjunto de entrenamiento y cuál produce puntos nuevos? Bertrand et al. argumentan que el ruido en los objetivos de regresión no es lo que hace que la red generalice. Repita los dos primeros apartados con $1{,}024$ puntos de entrenamiento y describa cómo cambian los dos histogramas.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:fca5f435-->
5. [code] **El óptimo exacto memoriza.** Un conjunto de entrenamiento finito es en sí mismo una distribución, una mezcla de masas puntuales, y su campo de velocidades exacto es conocido. :citet:`Bertrand.Gagneux.Massias.ea.2025` parten de que seguir este campo desde el ruido reproduce los puntos de entrenamiento y se preguntan por qué, en cambio, las redes entrenadas generalizan.
    1. Extraiga $64$ puntos de la mezcla y entrene `TimeMLP(256, 3)` con `regression_loss(linear, 'velocity')` sobre lotes extraídos únicamente de estos puntos.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` es la distribución empírica, y su método `velocity` es el campo exacto para $t > 0$. Sígalo, junto con la red entrenada, desde los mismos $2{,}000$ puntos iniciales tomados de una normal estándar, con $100$ pasos rectos $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ en $t = 1, 0.99, \ldots, 0.01$. Para ambos conjuntos de muestras, represente gráficamente el histograma de la distancia al punto de entrenamiento más cercano.
    1. ¿Qué campo reproduce el conjunto de entrenamiento y cuál produce puntos nuevos? Bertrand et al. argumentan que el ruido en los objetivos de regresión no es lo que hace que la red generalice. Repita los dos primeros apartados con $1{,}024$ puntos de entrenamiento y describa cómo cambian los dos histogramas.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:d430f574-->
[Discusiones](https://d2l.discourse.group/t/36888)

<!--en:790b9f7c-->
Trayectorias gaussianas de distribuciones de probabilidad: difusión y flow matching<br>**Programaciones VP, lineal y coseno · reloj log-SNR · escalera de Langevin con recocido · flow matching condicional · diccionario de objetivos · pérdidas mínimas**

<!--en:e9c23ed7-->
::: {.slide title="Por qué se necesita un continuo de niveles de ruido"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:c9abeec0-->
- **El ruido alto ($\sigma \gg s$) resuelve los pesos globales:** Cuando el desenfoque gaussiano rellena los valles de $10\text{--}12$ nats entre modos, las trayectorias establecen las proporciones reales de $0.5 / 0.3 / 0.2$.

<!--en:2a165f12-->
- **El ruido bajo ($\sigma \ll s$) resuelve la geometría local:** Cuando $\sigma \to 0$, $\nabla\log p_\sigma \to \nabla\log p$, lo que atrae los puntos con precisión hacia el centro de cada modo.

<!--en:fd62e17e-->
- **Trayectoria continua unificadora:** Interpolar $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ en $t \in [0, 1]$ y entrenar **una única red condicionada al tiempo** en todas las escalas.

<!--en:0f8fd40c-->
::: {.slide title="Dinámica de Langevin con recocido sobre scores exactos"}

<!--en:ab836e82-->
[Prueba de concepto antes del entrenamiento]{.kicker}

<!--en:54c11b0e-->
Antes de entrenar ninguna red, se prueba el recocido multiescala con los scores exactos de la mezcla $\nabla \log p_{\tilde\sigma}$ bajando por una escalera geométrica de 10 niveles de ruido $\tilde\sigma_i \in [3.0, 0.05]$ ($100$ pasos por nivel, tamaño de paso $h_i = 0.1\tilde\sigma_i^2$):

<!--en:9adaa085-->
- **Un único nivel fino ($1{,}000$ pasos en $\tilde\sigma = 0.05$):** Las cadenas quedan atrapadas en sus modos iniciales y producen pesos iguales $\approx [0.33, 0.33, 0.33]$.

<!--en:f82645c9-->
- **Diez niveles con recocido ($10 \times 100$ pasos):** Los niveles gruesos mezclan a través de los valles suavizados y los niveles finos perfilan cada modo, lo que recupera $[0.50, 0.30, 0.20]$ con un margen de $\pm 0.03$ y $\approx 1.5\%$ de puntos dispersos.

<!--en:8f8e15ee-->
- **Por qué pasar de una escalera a una trayectoria continua:** Ajustar a mano los niveles discretos $\tilde\sigma_i$ y los tamaños de paso $h_i$ en dimensiones altas es delicado; una trayectoria continua $t \in [0, 1]$ sustituye la escalera por una ODE o una SDE suave.

<!--en:b19a953c-->
::: {.slide title="Trayectorias gaussianas de distribuciones de probabilidad: VE, VP y lineal"}

<!--en:c6d70f98-->
[Programaciones de interpolación directa]{.kicker}

<!--en:124fd6f7-->
Mientras que la trayectoria con explosión de varianza (VE) $\tilde{\mathbf{x}}_t = \mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ deja que las normas de entrada crezcan cincuenta veces, las programaciones modernas reducen el coeficiente de señal $\alpha_t$ conforme crece el ruido $\sigma_t$ para que las entradas permanezcan en $O(1)$:

<!--en:c9cd8648-->
- **Preservación de varianza (VP / DDPM):** Impone $\alpha_t^2 + \sigma_t^2 = 1$ mediante una tasa lineal de ruido $\beta(t) = 0.1 + 19.9t$:
  $$\bar\alpha_t = \alpha_t^2 = \exp\!\Big(-\int_0^t \beta(r)\,dr\Big)$$

<!--en:b689d64e-->
- **Trayectoria lineal (flow matching / rectified flow):** Une $\mathbf{x}_0$ con $\boldsymbol\epsilon$ mediante una línea recta a velocidad constante en $t \in [0, 1]$: $\alpha_t = 1 - t$ y $\sigma_t = t$.

<!--en:187b8cae-->
::: {.slide title="El reloj compartido: logaritmo de la relación señal-ruido"}

<!--en:7a28b62e-->
[Equivalencia entre programaciones]{.kicker}

<!--en:810385e5-->
- **Cambio de escala exacto sobre la trayectoria lineal:** Al dividir $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ por $\alpha_t + \sigma_t$ ($c = 1/(\alpha_t + \sigma_t)$) se obtiene un punto de la trayectoria lineal en $t_{\textrm{lin}} = \sigma_t/(\alpha_t + \sigma_t)$ con idéntico log-SNR $\lambda_t$.

<!--en:c8d4a14b-->
- **Programación = reparametrización temporal:** Todas las trayectorias gaussianas recorren exactamente la misma familia de distribuciones indexada por $\lambda \in (-\infty, +\infty)$, y solo difieren en la velocidad del reloj.

<!--en:5603f1a9-->
::: {.slide title="Comparación en código de los relojes VP, lineal y coseno"}

<!--en:27488ad1-->
[Ritmo de la programación]{.kicker}

<!--en:5387826d-->
La evaluación de `GaussianPath.vp()` y `GaussianPath.linear()` en $t \in \{0.1, 0.5, 0.9\}$ muestra de qué manera tan distinta reparten el tiempo a lo largo del log-SNR:

<!--en:ebf2f702-->
**Por qué Nichol y Dhariwal (2021) introdujeron la programación coseno:** La trayectoria VP con $\beta$ lineal cruza $\lambda_t = 0$ (igual señal que ruido) en $t \approx 0.26$, por lo que pasa el $74\%$ de su tiempo donde domina el ruido. La **trayectoria coseno** $\alpha_t \approx \cos(\pi t / 2)$ reparte el decaimiento del log-SNR de forma mucho más uniforme en $[0, 1]$.

<!--en:6d0cc269-->
::: {.slide title="La cadena de Markov de DDPM es la trayectoria VP en una malla"}

<!--en:afbfa960-->
[Proceso directo en tiempo discreto]{.kicker}

<!--en:f064a467-->
Ho et al. (2020) definieron DDPM como una cadena de Markov de $T$ pasos que reduce el estado en un factor $\sqrt{1 - \beta_k}$ e inyecta ruido gaussiano independiente $\sqrt{\beta_k}\,\boldsymbol\epsilon_k$ en cada paso $k = 1, \ldots, T$:

<!--en:68ddb002-->
- **Marginal de $k$ pasos en forma cerrada:** Como las varianzas de variables gaussianas independientes se suman, componer $k$ pasos se reduce a una sola extracción desde $\mathbf{x}_0$ con $\bar\alpha_k = \prod_{j=1}^k (1 - \beta_j)$:
  $$\mathbf{x}_k = \sqrt{\bar\alpha_k}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\,\boldsymbol\epsilon$$

<!--en:b44a98ac-->
- **Entrenamiento sin simular la cadena:** El entrenamiento nunca recorre $k$ pasos secuenciales; cualquier $\mathbf{x}_k$ se muestrea en $O(1)$ a partir de $(\mathbf{x}_0, \boldsymbol\epsilon)$.

<!--en:fc190140-->
::: {.slide title="Campos de velocidad condicional frente a velocidad marginal"}

<!--en:49a0efea-->
[Formulación del flow matching]{.kicker}

<!--en:b6a4afd3-->
- **Velocidad condicional $\dot{\mathbf{x}}_t = \dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon$:** Velocidad de un único par (en la trayectoria lineal: $\boldsymbol\epsilon - \mathbf{x}_0$); las cuerdas de distintos pares se cruzan por todo el espacio.

<!--en:e743313d-->
- **Campo de velocidad marginal $\mathbf{u}_t(\mathbf{x})$:** Velocidad promediada a posteriori de todas las trayectorias que pasan por $(\mathbf{x}, t)$, lo que define un campo vectorial unívoco que transporta $p_t$.

<!--en:e02863a8-->
::: {.slide title="Visualización de campos condicionales frente a marginales"}

<!--en:b511f6e4-->
[Esquema geométrico en la mezcla 2D]{.kicker}

<!--en:4a7ceddf-->
En la mezcla de tres modos, tanto la trayectoria condicional de un solo punto $p_t(\mathbf{x} \mid \mathbf{x}_0)$ como el campo completo de velocidad marginal $\mathbf{u}_t(\mathbf{x})$ se pueden representar en forma cerrada:

<!--en:6cf2eeb2-->
- **(a) Trayectoria condicional:** Círculos en expansión de radio $2\sigma_t$ centrados en $\alpha_t\mathbf{x}_0$ para un único punto de datos $\mathbf{x}_0$.

<!--en:25d7c4dd-->
- **(b) Densidad marginal $p_t$:** Al avanzar $t$ de $0$ a $1$, los tres modos nítidos se funden en una única gaussiana unitaria $\mathcal{N}(\mathbf{0}, \mathbf{I})$.

<!--en:621b6423-->
- **(c) Campo condicional $-(\mathbf{x} - \mathbf{x}_0)/t$:** Apunta directamente hacia ese único ejemplo de entrenamiento $\mathbf{x}_0$.

<!--en:c18b19b5-->
- **(d) Campo marginal $-\mathbf{u}_t(\mathbf{x})$:** Promedia sobre todos los puntos limpios posibles ponderados por $p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ y apunta con suavidad hacia los tres modos.

<!--en:e0c02b4c-->
::: {.slide title="Regresión de flow matching condicional (CFM)"}

<!--en:fd47286a-->
[Entrenamiento sin el campo marginal]{.kicker}

<!--en:d360e3a3-->
- **Identidad del flow matching condicional (Lipman et al., 2022):** Al condicionar respecto a $\mathbf{x}_t$, la pérdida se descompone en el error respecto al campo marginal más un mínimo de varianza $C$ independiente de $\boldsymbol\theta$.

<!--en:77d1a4a2-->
- **Gradientes idénticos:** Como $\nabla_{\boldsymbol\theta} C = \mathbf{0}$, el SGD sobre pares aleatorios $(\mathbf{x}_0, \boldsymbol\epsilon)$ tiene exactamente el mismo gradiente esperado que la regresión sobre el oráculo desconocido $\mathbf{u}_t(\mathbf{x}_t)$.

<!--en:aa14f0c8-->
::: {.slide title="Entrenamiento de una red de velocidad en cinco líneas de código"}

<!--en:5e1f4461-->
[Implementación y convergencia]{.kicker}

<!--en:7ec8f50e-->
Al entrenar `TimeMLP(256, 3)` en la trayectoria lineal se extraen lotes nuevos de $512$ puntos de la mezcla, instantes uniformes $t \sim U(0, 1)$ y ruido $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ durante $40{,}000$ pasos de Adam:

<!--en:0075f2ce-->
- **Objetivo de cada ejemplo:** En la trayectoria lineal, `path.target('velocity', x0, eps, t)` es solo `eps - x0`.

<!--en:6797a842-->
- **Características temporales sinusoidales:** `TimeMLP` codifica $t \in [0, 1]$ en frecuencias geométricas de $1$ a $64\,\text{rad}$ para distinguir niveles de ruido próximos.

<!--en:f07a8405-->
- **¿Por qué la pérdida forma una meseta cerca de $4.9$?** La curva de entrenamiento desciende rápido y se aplana muy por encima de cero: no porque el entrenamiento se haya estancado, sino por la pérdida mínima irreducible $C$ debida a la varianza.

<!--en:6734bd4c-->
::: {.slide title="El diccionario de objetivos: cinco perspectivas de un mismo oráculo"}

<!--en:5c6ea3ae-->
[Score, ruido, punto limpio, v y velocidad]{.kicker}

<!--en:3cd3cdc1-->
- **Un oráculo a posteriori, cinco coordenadas:** Por la linealidad de la esperanza condicional, las medias a posteriori $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ y $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ determinan los cinco objetivos:
  - **Score:** $\nabla\log p_t(\mathbf{x}_t) = -\hat{\boldsymbol\epsilon}/\sigma_t$
  - **Velocidad angular:** $\hat{\mathbf{v}} = \alpha_t\hat{\boldsymbol\epsilon} - \sigma_t\hat{\mathbf{x}}_0$
  - **Velocidad marginal:** $\mathbf{u}_t = \dot\alpha_t\hat{\mathbf{x}}_0 + \dot\sigma_t\hat{\boldsymbol\epsilon}$

<!--en:c80048fb-->
::: {.slide title="Identidad entre el score y la velocidad en distintas trayectorias"}

<!--en:7ce64d8a-->
[Conexión entre modelos de score y flow matching]{.kicker}

<!--en:884f5937-->
- **Trayectoria lineal ($\alpha_t = 1 - t, \sigma_t = t$):** $\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\nabla\log p_t(\mathbf{x})}{1 - t}$.

<!--en:7fcb7149-->
- **Trayectoria VP ($\alpha_t^2 + \sigma_t^2 = 1$):** $\mathbf{u}_t(\mathbf{x}) = -\frac{1}{2}\beta(t)\big(\mathbf{x} + \nabla\log p_t(\mathbf{x})\big)$.

<!--en:1d837a58-->
- **Idea clave:** Las redes de velocidad de flow matching y los modelos de difusión basados en el score aprenden exactamente el mismo objeto en distintas coordenadas.

<!--en:67e46e69-->
::: {.slide title="Comprobación del diccionario de objetivos en un solo punto"}

<!--en:8b60e5c1-->
[Conversión entre trayectorias en código]{.kicker}

<!--en:83f3e74a-->
En $\mathbf{x} = (0.5, -0.5)$ sobre la trayectoria VP en $t = 0.5$ ($\alpha_t = 0.28, \sigma_t = 0.96$), se consulta el `oracle` exacto de la mezcla para los cinco objetivos y se traslada el punto a la trayectoria lineal:

<!--en:547993ad-->
::: {.slide title="Condicionamiento práctico: ¿qué objetivo conviene a cada trayectoria?"}

<!--en:9124a48a-->
[Diferencias numéricas y de ponderación]{.kicker}

<!--en:e1aacb23-->
- **Singularidad por división entre cero en ruido puro ($\alpha_1 = 0$):** La predicción del ruido (`'eps'`) reconstruye $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ y divide por $\alpha_t \to 0$ en trayectorias que alcanzan ruido puro exacto (por eso `'eps'` requiere VP con $\alpha_1 \approx 0.007 > 0$).

<!--en:45fc0d25-->
- **Velocidad y predicción de $\mathbf{v}$ bien condicionadas:** La velocidad lineal ($\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\hat{\mathbf{u}}$) y la predicción de $\mathbf{v}$ en la trayectoria coseno ($\hat{\mathbf{x}}_0 = \alpha_t\mathbf{x}_t - \sigma_t\hat{\mathbf{v}}$) reconstruyen $\hat{\mathbf{x}}_0$ sin dividir por $\alpha_t$.

<!--en:3f84af8c-->
::: {.slide title="Pérdida simple de DDPM frente a la ponderación de score matching"}

<!--en:e80f6bb1-->
[Unificación histórica]{.kicker}

<!--en:06b82d3c-->
Cada familia histórica de modelos generativos de difusión corresponde a elegir una trayectoria, un objetivo del diccionario y una ponderación temporal:

<!--en:c8778e0b-->
| Familia de modelos generativos | Trayectoria directa | Objetivo de regresión | Relación con denoising score matching |

<!--en:9e9beb07-->
| **NCSN** (Song y Ermon, 2019) | VE ($\alpha_t = 1, \tilde\sigma_i$) | Score $-\boldsymbol\epsilon/\tilde\sigma_i$ | Ponderado por $\tilde\sigma_i^2$, con pérdida $\mathbb{E}\|\tilde\sigma_i\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon\|^2$ |

<!--en:8ef92214-->
| **DDPM** (Ho et al., 2020) | VP ($\alpha_t^2 + \sigma_t^2 = 1$) | Ruido $\boldsymbol\epsilon$ | $L_{\textrm{simple}} = \mathbb{E}\|\boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf{x}_t, t)\|^2 = \mathbb{E}\big[\sigma_t^2\|\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon/\sigma_t\|^2\big]$ |

<!--en:9d0564c8-->
| **Predicción de $\mathbf{v}$** (Salimans y Ho, 2022) | VP coseno ($\cos\frac{\pi t}{2}$) | Velocidad angular $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | Igual a $(2/\pi)\,\mathbf{u}_t$; bien condicionada en $\alpha_1 = 0$ |

<!--en:b0307b42-->
| **Flow Matching** (Lipman et al., 2022) | Lineal ($1 - t, t$) | Velocidad $\boldsymbol\epsilon - \mathbf{x}_0$ | Igual a $\frac{1}{(1-t)^2}\|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$; velocidad constante en trayectorias rectas |

<!--en:36de75c4-->
::: {.slide title="Pérdidas mínimas analíticas según el objetivo y el instante"}

<!--en:4517f4a7-->
[Por qué las pérdidas de entrenamiento nunca llegan a cero]{.kicker}

<!--en:780cff5e-->
- **Todo objetivo es $c_t\mathbf{x}_0 + f(\mathbf{x}_t)$ para $\mathbf{x}_t$ fijo:** Así, la pérdida mínima irreducible de cada objetivo es $c_t^2$ veces la traza de la covarianza a posteriori.

<!--en:0d58c2e7-->
- **Explicación de la brecha de $9\times$ entre mesetas ($4.91$ frente a $0.54$):** La velocidad lineal ($c_t = -1/t$) se estabiliza en $\approx 4.91$ y el ruido VP ($c_t = -\alpha_t/\sigma_t$) en $\approx 0.54$: los objetivos se escalan con distintos $c_t^2$ y las dos trayectorias corren en relojes diferentes.

<!--en:e362f24d-->
::: {.slide title="Medición del exceso de pérdida sobre el mínimo exacto del oráculo"}

<!--en:00cefcbf-->
[Comprobación de la equivalencia entre trayectorias]{.kicker}

<!--en:5f5fdec9-->
Con $10^6$ realizaciones aleatorias de Monte Carlo, se descompone la pérdida de la red de velocidad lineal entrenada (`ema_v`) y la de la red de ruido VP (`ema_eps`) en el mínimo exacto del oráculo más el error en exceso de la red $\mathbb{E}\|\text{net} - \text{oracle}\|^2$:

<!--en:fdec55ee-->
**Ambas redes aprenden exactamente la misma media a posteriori:** Sus errores en exceso sobre el oráculo son $\le 0.001$ (menores que el error estándar de Monte Carlo), y consultar la red de velocidad de la trayectoria lineal como predictor del ruido VP mediante `eps_from_velocity` coincide con `ema_eps` hasta cuatro decimales (pérdida de $0.540$, exceso de $0.0002$).

<!--en:c479528d-->
::: {.slide title="Error frecuente: comparar pérdidas de entrenamiento brutas entre objetivos"}

<!--en:3761e17b-->
[Diagnóstico práctico]{.kicker}

<!--en:826bb660-->
Como la pérdida mínima debida al ruido escala con $c_t^2$, las pérdidas de entrenamiento brutas en difusión y flow matching esconden tres trampas de diagnóstico poco intuitivas:

<!--en:ea419047-->
- **Trampa 1: meseta alta $\neq$ subajuste:** Una pérdida de velocidad de flow matching estabilizada en $4.9$ y una pérdida de ruido de DDPM estabilizada en $0.54$ están *ambas* a menos de $0.001$ del oráculo óptimo de Bayes.

<!--en:3ece2ef1-->
- **Trampa 2: menor pérdida bruta $\neq$ mejor modelo:** La diferencia de $9\times$ entre $4.9$ y $0.54$ proviene del factor de amplificación $c_t^2$ ($1/t^2$ frente a $\alpha_t^2/\sigma_t^2$) y de los distintos relojes de ambas trayectorias. Los modelos entrenados con distintos objetivos o trayectorias deben compararse en una **unidad de objetivo común** (como $\mathbb{E}\|\hat{\mathbf{x}}_0 - \mathbf{x}_0\|^2$ a igual log-SNR $\lambda$) o por la calidad de las muestras.

<!--en:7811cdc7-->
- **Trampa 3: memorización de conjuntos de datos finitos:** El óptimo empírico en un conjunto de datos pequeño de $N$ puntos es la media a posteriori exacta de $N$ deltas de Dirac, que memoriza los ejemplos de entrenamiento al pie de la letra (ejercicio 17.2.5); las redes neuronales generalizan porque el sesgo inductivo de la arquitectura suaviza el campo de velocidades en todo el espacio.

<!--en:16e1ee8b-->
::: {.slide title="Repaso de conceptos: reloj log-SNR y conversiones de objetivos"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:9db8c264-->
Comprobar el dominio de las trayectorias gaussianas de distribuciones de probabilidad y del diccionario de objetivos:

<!--en:be4d8ffe-->
1. **Instante de señal y ruido iguales ($\lambda_t = 0$):** ¿En qué instante $t \in [0, 1]$ coincide la varianza de la señal con la varianza del ruido ($\alpha_t^2 = \sigma_t^2$, es decir, $\lambda_t = 0$) en la trayectoria lineal frente a la trayectoria VP con $\log \bar\alpha_t = -(0.1t + 9.95t^2)$?

<!--en:93edb066-->
2. **Cambio de escala entre trayectorias:** En $t = 0.5$, la trayectoria VP tiene $\alpha_{0.5} = 0.28$ y $\sigma_{0.5} = 0.96$. ¿Qué instante $t_{\textrm{lin}}$ de la trayectoria lineal tiene el mismo log-SNR y por qué escalar $c$ debe multiplicarse un punto VP $\mathbf{x}_{0.5}$ para situarse en la trayectoria lineal?

<!--en:d6e71d06-->
3. **Pérdidas mínimas del ruido en los extremos:** En la mezcla 2D ($d = 2$), ¿por qué la pérdida mínima de la predicción del ruido VP tiende a $2$ cuando $t \to 0$ y a $0$ cuando $t \to 1$?

<!--en:557b98b6-->
**Respuestas:**

<!--en:52fd2ea3-->
1. **Lineal:** $1 - t = t \implies \mathbf{t = 0.50}$. **VP:** $\bar\alpha_t = 0.5 \implies 0.1t + 9.95t^2 = \log 2 \approx 0.693 \implies \mathbf{t \approx 0.26}$ (VP pasa el $74\%$ de su tiempo en el régimen dominado por el ruido).

<!--en:df941d4a-->
2. **Instante lineal equivalente:** $t_{\textrm{lin}} = \frac{\sigma}{\alpha + \sigma} = \frac{0.96}{0.28 + 0.96} \approx \mathbf{0.773}$, con factor de cambio de escala $c = \frac{1}{\alpha + \sigma} = \frac{1}{1.24} \approx \mathbf{0.806}$.

<!--en:4bd08c7b-->
3. Cuando $t \to 1$, $\mathbf{x}_t \approx \boldsymbol\epsilon$, de modo que $\boldsymbol\epsilon$ se conoce casi con exactitud ($\text{floor} \to \mathbf{0}$). Cuando $t \to 0$, el ruido diminuto $\sigma_t\boldsymbol\epsilon$ es indistinguible de la dispersión interna del modo, por lo que $\hat{\boldsymbol\epsilon} \to \mathbf{0}$ y $\mathbb{E}\|\boldsymbol\epsilon - \mathbf{0}\|^2 = d = \mathbf{2}$.

<!--en:ceceb553-->
::: {.slide title="Resumen: trayectorias gaussianas y objetivos equivalentes"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:d35f4855-->
| Concepto / trayectoria | Definición matemática | Propiedad clave / invariante | Papel práctico en difusión |

<!--en:5d475d12-->
| **Preservación de varianza (VP)** | $\mathbf{x}_t = \sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\boldsymbol\epsilon$ | $\alpha_t^2 + \sigma_t^2 = 1$; cadena DDPM discreta en una malla | Mantiene en varianza unitaria las entradas de varianza unitaria; $\alpha_1 \approx 0.007 > 0$ |

<!--en:37badb4d-->
| **Trayectoria lineal (flow matching)** | $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | Trayectorias condicionales rectas; velocidad $\boldsymbol\epsilon - \mathbf{x}_0$ | Alcanza ruido puro exacto $(\alpha_1 = 0, \sigma_1 = 1)$ a velocidad constante |

<!--en:3a3111df-->
| **Reloj log-SNR** | $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ | Monótono decreciente de $+\infty$ a $-\infty$ | Reloj canónico que alinea todas las trayectorias gaussianas mediante $c = 1/(\alpha_t + \sigma_t)$ |

<!--en:8b54fe1f-->
| **Flow matching condicional** | $\mathbb{E}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon)\|^2\big]$ | Igual al error marginal $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta} - \mathbf{u}_t\|^2 + C$ | Aprende la velocidad marginal $\mathbf{u}_t(\mathbf{x})$ a partir de pares de cada ejemplo |

<!--en:d2b0ed5f-->
| **Diccionario de objetivos** | $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \nabla \log p_t, \hat{\mathbf{v}}, \mathbf{u}_t$ | Todos son afines en $\mathbf{x}_t$ y $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ | Convierte cualquier predictor entrenado entre objetivos y trayectorias |

<!--en:20419ccb-->
| **Pérdida mínima irreducible** | $c_t^2\,\mathbb{E}[\operatorname{tr}\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)]$ | $\approx 0.54$ (ruido VP) frente a $\approx 4.9$ (velocidad lineal) | Explica las mesetas altas de pérdida; ordenar modelos por exceso sobre el mínimo |
