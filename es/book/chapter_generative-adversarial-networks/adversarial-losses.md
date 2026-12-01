<!--en:459023a5-->
# Pérdidas adversariales más allá de las GAN

<!--en:406dbd51-->
Cuando se predice un único escalar, como el precio de una vivienda, minimizar el error cuadrático medio (pérdida $L_2$) es una práctica habitual. En problemas de generación condicional de imágenes, como la superresolución (llevar una miniatura de baja resolución $c$ a una imagen de alta resolución $x$) o la traducción de boceto a fotografía (pix2pix, :citet:`Isola.Zhu.Zhou.ea.2017`), las pérdidas de regresión $L_2$ y $L_1$ píxel a píxel producen salidas borrosas. Muchas texturas distintas de alta resolución corresponden a la misma entrada de baja resolución, y minimizar el error cuadrático píxel a píxel obliga a la red a devolver su media condicional $\mathbb{E}[x \mid c]$, una imagen borrosa que no coincide con ninguna de las imágenes nítidas plausibles. Combinar la pérdida de regresión con un discriminador $D(x, c)$ que evalúe si la salida es una imagen realista para la condición $c$ recupera los detalles nítidos de alta frecuencia.

<!--en:dcf38e64-->
Este mecanismo explica por qué las pérdidas adversariales siguen utilizándose ampliamente, aunque los modelos de difusión y de flow matching (:numref:`chap_diffusion`) hayan reemplazado a las GAN independientes en la generación de imágenes de propósito general. Todavía se emplea un discriminador aprendido para entrenar los generadores de un solo paso destilados a partir de modelos de difusión multipaso, los autocodificadores de imágenes (tokenizadores) sobre los que operan los modelos de difusión latente y los vocoders neuronales de audio que reconstruyen formas de onda de voz a partir de espectrogramas. A continuación analizamos el efecto de promediado hacia la media condicional en un problema mínimo de regresión bimodal, demostramos por qué la destilación en un solo paso a partir de un maestro de eliminación de ruido con ruido alto colapsa a la media condicional sin un discriminador y resumimos dónde se utilizan las pérdidas adversariales en los pipelines generativos modernos.

<!--en:0682ddb2-->
## Medias condicionales y objetivos multimodales

<!--en:b39714c3-->
### Descomposición de la media condicional

<!--en:2feda223-->
Sea $g(c)$ un predictor determinista de $x$ dada la condición $c$, y denotemos por $\mu(c) = \mathbb{E}[x \mid c]$ la media condicional. Al sumar y restar $\mu(c)$ dentro de $\mathbb{E}[\|x - g(c)\|^2]$, se anula el término cruzado $2\,\mathbb{E}[\langle x - \mu(c), \mu(c) - g(c) \rangle] = 0$ (por la ley de la esperanza iterada dado $c$), lo que produce la descomposición ortogonal:

<!--en:f8046c22-->
El primer término es la varianza condicional irreducible $\operatorname{Var}(x \mid c)$ y el segundo es la distancia al cuadrado entre $g(c)$ y $\mu(c)$. Así, el error cuadrático tiene como minimizador único la media condicional $g^\star(c) = \mu(c)$. Cuando $p(x \mid c)$ es unimodal y concentrada, $\mu(c)$ es un valor objetivo representativo; cuando $p(x \mid c)$ es multimodal, $\mu(c)$ cae en la región de baja densidad entre los modos. Sustituir la pérdida $L_2$ por la pérdida $L_1$, $\mathbb{E}[|x - g(c)|]$, se limita a cambiar la media condicional por la mediana condicional coordenada a coordenada (ejercicio :exref:`ex_adversarial-losses-mean-and-median`), que también queda fuera del soporte de una distribución bimodal simétrica.

<!--en:edaf0e92-->
### Un benchmark bimodal de dos bandas

<!--en:2ee4f377-->
Consideremos una distribución condicional 1D con $c \sim \textrm{Uniform}[-1, 1]$ y dos bandas de datos paralelas separadas por un corredor vacío:

<!--en:e642bce1-->
La media condicional $\mu(c) = c$ recorre el corredor vacío entre las bandas $x = c \pm 1$ y alcanza $\mathbb{E}[(x - \mu(c))^2] = 1 + 0.05^2 = 1.0025$. En cambio, un predictor que opta por la banda superior $g(c) = c + 1$ tiene un error cuadrático de $\tfrac12(0) + \tfrac12(2^2) + 0.05^2 = 2.0025$, es decir, el doble. Por tanto, el error cuadrático penaliza elegir un modo válido de los datos.

<!--en:0c1f6341-->
Sin embargo, un discriminador condicional $D(x, c)$ estima el logaritmo de la razón de densidades (:numref:`sec_gan_conditional`):

<!--en:9f2cb398-->
En el corredor vacío donde $p(x, c) \approx 0$, $D^\star(x, c)$ es fuertemente negativo, de modo que minimizar la pérdida adversarial no saturante $-\log \sigma(D(\hat x, c))$ empuja al predictor $\hat x = g(c)$ hacia una de las bandas de datos de alta densidad.

<!--en:4b6ff38c-->
Comprobamos este comportamiento entrenando dos MLP idénticos con 2 capas ocultas y activación $\tanh$ (`g_mse` y `g_adv`) a partir de los mismos pesos iniciales: `g_mse` minimiza el error cuadrático, mientras que `g_adv` se entrena frente a un discriminador $D(x, c)$ con activación ReLU con fuga mediante `d2l.gan_loss_D` y `d2l.gan_loss_G` (:numref:`sec_gan_convergence`).

<!--en:72917b8c-->
El primer estudiante minimiza el error cuadrático con Adam y una tasa de aprendizaje que decae según un coseno desde 0.01 hasta cero durante 2000 pasos. No hace falta ningún experimento para saber dónde termina: por la :eqref:`eq_beyond_condmean`, debe seguir la recta $x = c$, a una unidad de cada banda. Sirve como control para el segundo estudiante.

<!--en:d37088af-->
El segundo estudiante participa en el juego de pérdida logarítmica con las pérdidas `d2l.gan_loss_D` y `d2l.gan_loss_G` de la :numref:`sec_gan_convergence`. En cada iteración, el crítico da un paso de regresión logística sobre los pares reales $(x, c)$ frente a los predichos $(\hat x, c)$, y a continuación el estudiante da un paso sobre $-\log \sigma\big(D(\hat x, c)\big)$ frente al crítico actualizado. La predicción entra en el juego con el ruido de observación de los datos, $\hat x = g(c) + 0.05\,\xi'$ con una nueva muestra $\xi' \sim \mathcal{N}(0, 1)$, de modo que las dos distribuciones difieren en dónde concentran su masa, no en su suavidad. Un juego avanza más despacio que una regresión, por lo que este estudiante recibe 8000 pasos; el estudiante de error cuadrático ya está en su óptimo tras 2000 pasos y entrenarlo más no lo movería.

<!--en:9e6ab311-->
Tres magnitudes resumen cada estudiante sobre una cuadrícula de 201 entradas: la distancia media de su curva a la banda más cercana, la distancia media a la media condicional $x = c$ y la fracción de entradas en las que la curva se encuentra a más de 0.25 de ambas bandas.

<!--en:b4bb506a-->
Al representar ambas curvas aprendidas en `curves` sobre la muestra de entrenamiento `(c_data, x_data)`, junto con la media condicional $x = c$ en línea discontinua, la diferencia entre la regresión y el entrenamiento adversarial salta a la vista:

<!--en:c38bd3ff-->
Como se había previsto, el modelo de error cuadrático `g_mse` sigue la media condicional $\mu(c) = c$ a lo largo del corredor vacío (a aproximadamente una unidad de cualquiera de las bandas, con el $100\%$ de las predicciones fuera de las bandas). El modelo adversarial `g_adv` se sitúa sobre bandas válidas de los datos (a unas pocas centésimas de la banda más cercana en promedio, y a lo sumo un $2\%$ de los puntos cruzan el corredor).

<!--en:331c5c23-->
Observemos el compromiso fundamental entre percepción y distorsión :cite:`Blau.Michaeli.2017`: incluso un muestreador estocástico ideal $\hat x \sim p(x \mid c)$ tiene un error cuadrático esperado de $2\,\operatorname{Var}(x \mid c)$, el doble de MSE (o $3\text{ dB}$ menos de PSNR) que la media condicional borrosa $\mu(c)$ (ejercicio :exref:`ex_adversarial-losses-perfect-sampler`). Además, como una función determinista $g(c)$ solo puede producir un valor por cada entrada $c$, cubrir *ambas* bandas simultáneamente exige pasar una variable latente estocástica $z$ junto con $c$: $\hat x = g(c, z)$ (ejercicio :exref:`ex_adversarial-losses-latent-bit`).

<!--en:e69310a1-->
## Discriminadores en la destilación de modelos de difusión

<!--en:938213a4-->
### Modelos de eliminación de ruido como medias condicionales

<!--en:7d7322b2-->
Los modelos de difusión y de flow matching (:numref:`chap_diffusion`) entrenan una red de eliminación de ruido mediante error cuadrático para predecir datos limpios $x_0$ a partir de una entrada ruidosa $x_\tau = x_0 + \tau\xi$ ($\xi \sim \mathcal{N}(0, I)$). Por la :eqref:`eq_beyond_condmean`, el modelo de eliminación de ruido óptimo calcula la media condicional a posteriori $\mathbb{E}[x_0 \mid x_\tau]$ (:numref:`sec_diffusion-denoising`). Con niveles altos de ruido $\tau$, muchas imágenes limpias son compatibles con $x_\tau$, por lo que $\mathbb{E}[x_0 \mid x_\tau]$ es un promedio borroso; los muestreadores multipaso evitan devolver ese promedio dando muchos pasos pequeños desde el ruido alto hasta $\tau \to 0$.

<!--en:0b297d0a-->
Al *destilar* un maestro de difusión multipaso en un generador estudiante rápido de un solo paso (:numref:`sec_diffusion-few-step`), una estrategia habitual añade ruido $\tau\xi$ a la salida del estudiante $\hat x$ y aplica regresión sobre $\hat x$ hacia la estimación sin ruido del maestro congelado $\mathbb{E}[x_0 \mid \hat x + \tau\xi]$. Sin embargo, con ruido alto $\tau$, el valor objetivo sin ruido del maestro es a su vez una media condicional, lo que arrastra al estudiante de un solo paso de nuevo hacia el promedio borroso salvo que se incluya un crítico adversarial.

<!--en:e4f571a9-->
### Destilación en forma cerrada en el benchmark de dos bandas

<!--en:99930088-->
En el problema de dos bandas de la :eqref:`eq_beyond_twoband`, el maestro de eliminación de ruido óptimo de Bayes para un nivel de ruido $\tau$ tiene forma cerrada. Dada una observación ruidosa $\tilde x = x + \tau\xi$ de un punto en la banda $b \in \{-1, +1\}$, se cumple $\tilde x \mid c, b \sim \mathcal{N}(c + b, \tau^2 + 0.05^2)$. Por el teorema de Bayes, el logaritmo del cociente de probabilidades a posteriori de $b = +1$ frente a $b = -1$ es $2(\tilde x - c)/(\tau^2 + 0.05^2)$, lo que da la media a posteriori del centro de la banda:

<!--en:4e6b54b8-->
Dotamos ahora a cada estudiante $g(c, z)$ de una variable latente gaussiana 1D $z \sim \mathcal{N}(0, 1)$ para que tenga capacidad de cubrir ambas bandas, y comparamos tres funciones objetivo de entrenamiento con nivel de ruido del maestro $\tau = 2$:

<!--en:6d009697-->
1. *Solo regresión*: minimizar $\|\hat x - \operatorname{stop\_grad}(\text{teacher}(\hat x + \tau\xi, c, \tau))\|^2$. Como la pendiente de la :eqref:`eq_beyond_teacher` respecto a $\tilde x$ es a lo sumo $(\tau^2 + 0.05^2)^{-1} \approx \tfrac14 < 1$ cuando $\tau = 2$, la ecuación de punto fijo $u = \mathbb{E}_\xi[\tanh((u + \sqrt{\tau^2 + 0.05^2}\,\xi)/(\tau^2 + 0.05^2))]$ para el desplazamiento $u = g(c, z) - c$ tiene el único punto fijo contractivo $u = 0$ (el corredor vacío).

<!--en:0df62ab1-->
2. *Solo crítico*: entrenar $g(c, z)$ frente a un discriminador condicional $D(x, c)$ con `d2l.gan_loss_D` y `d2l.gan_loss_G`.

<!--en:6cfad6c8-->
3. *Crítico + regresión*: sumar la pérdida adversarial y la pérdida de regresión hacia el maestro con el mismo peso (como en Adversarial Diffusion Distillation, ADD, :citet:`Sauer.Lorenz.Blattmann.ea.2023`).

<!--en:f689ab33-->
Cada estudiante define ahora una distribución de salidas para cada $c$. La función `band_shares` lo evalúa en las 201 entradas del primer experimento y en 64 cuantiles equiespaciados de la variable latente, y devuelve la distancia media a la banda más cercana junto con las proporciones de salidas situadas a menos de 0.25 de la banda superior y de la banda inferior.

<!--en:caa1cc83-->
Cada estudiante se entrena con tres semillas aleatorias. Dentro de una misma semilla, los tres estudiantes parten de los mismos pesos y reciben los mismos datos.

<!--en:b2ba4445-->
Los resultados con tres semillas confirman el análisis de punto fijo:

<!--en:7663dd9c-->
- La *regresión sobre el maestro con ruido alto* colapsa el $100\%$ de las salidas en el corredor vacío (a aproximadamente una unidad de cualquiera de las bandas) e ignora la variable latente $z$.

<!--en:2cb0e85b-->
- Tanto *solo crítico* como *crítico + regresión* colocan el $98\text{--}99\%$ de las salidas directamente sobre las dos bandas de datos (con una distancia media de unas pocas centésimas, siempre por debajo de $0.1$) y reparten la masa de probabilidad por igual ($\sim 49\% / 49\%$) entre la banda superior y la inferior mediante la variable latente $z$. Como las bandas son estrechas ($\sigma = 0.05$), la pendiente restauradora del crítico óptimo ($\delta / 0.05^2 = 400\delta$) domina con holgura la suave atracción hacia el centro del maestro con ruido alto.

<!--en:5b6daf8c-->
### Destilación, autocodificadores y vocoders a gran escala

<!--en:ae959f06-->
Esta combinación de un ancla de regresión o perceptual con un discriminador adversarial aparece en tres grandes familias de sistemas generativos modernos:

<!--en:f2960c5f-->
1. **Adversarial Diffusion Distillation (ADD y DMD2):** ADD :cite:`Sauer.Lorenz.Blattmann.ea.2023` entrena un generador de imágenes de un solo paso combinando una pérdida de regresión hacia el maestro de eliminación de ruido con un discriminador construido sobre características congeladas de DINOv2, y obtiene el mismo orden que el experimento anterior (la regresión hacia el maestro por sí sola produce imágenes borrosas, mientras que añadir el discriminador genera muestras nítidas en un solo paso). Distribution Matching Distillation (DMD, :citet:`Yin.Gharbi.Zhang.ea.2024`) utiliza la diferencia entre el score de un maestro congelado $\nabla_x \log p_\tau$ y el score de un modelo de difusión de la distribución generada $\nabla_x \log q_\tau$ para descender por $D_{\textrm{KL}}(q_\tau \,\|\, p_\tau)$. Ya encontramos antes esta diferencia: $\nabla_x \log p_\tau - \nabla_x \log q_\tau = \nabla_x \lambda_\tau$ es el gradiente respecto a la entrada del crítico óptimo $\lambda_\tau = \log(p_\tau/q_\tau)$ entre las distribuciones con ruido. La actualización del generador en DMD es, por tanto, la actualización de KL inversa sin ponderar ($w = 1$) del ejercicio :exref:`ex_gan-generator-weight-divergences`, en la que la pendiente del crítico la aportan dos redes de score en lugar de un discriminador. Como ambas distribuciones llevan ruido, sus soportes se solapan para todo nivel de ruido $\tau > 0$, lo que corresponde al ruido de instancia de la :numref:`subsec_gan_disjoint_supports`. DMD2 :cite:`Yin.Gharbi.Park.ea.2024` añade un discriminador adversarial frente a imágenes reales para que el estudiante de un solo paso pueda superar la calidad del maestro.

<!--en:f4fd6c32-->
2. **Autocodificadores latentes de imágenes (tokenizadores):** Los modelos de difusión latente (:numref:`sec_diffusion-latent`) comprimen las imágenes en un espacio latente de menor dimensión mediante un autocodificador (como VQGAN o el VAE de Stable Diffusion, :citet:`Esser.Rombach.Ommer.2021,Rombach.Blattmann.Lorenz.ea.2022`). Como el código latente comprimido deja subdeterminada la textura local fina, el entrenamiento del decodificador con pérdidas $L_1/L_2$ píxel a píxel y perceptuales (LPIPS) se complementa con un discriminador por parches (PatchGAN) para garantizar texturas nítidas de alta frecuencia.

<!--en:5984b9f1-->
3. **Vocoders neuronales de voz:** Los pipelines de síntesis de voz a partir de texto predicen habitualmente un espectrograma mel (que especifica las magnitudes de frecuencia por trama, pero descarta la fase) y usan un vocoder como HiFi-GAN :cite:`Kong.Kim.Bae.2020` para invertir el espectrograma y obtener una forma de onda de audio. Como el valor esperado de una sinusoide $\sin(\omega n + \vartheta)$ sobre una fase desconocida $\vartheta \sim \textrm{Uniform}[-a, a]$ tiene una amplitud atenuada en un factor $\sin(a)/a$ (y se anula por completo para $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$, ejercicio :exref:`ex_adversarial-losses-phase`), la regresión directa de la forma de onda colapsa al silencio; HiFi-GAN combina en su lugar una pérdida $L_1$ sobre el espectrograma mel y una pérdida de emparejamiento de características (en inglés, feature-matching loss) sobre las activaciones del discriminador con discriminadores de formas de onda multiperiodo y multiescala.

<!--en:75054aad-->
## Comparación de los objetivos adversariales de este capítulo

<!--en:6f0e4e44-->
La :numref:`tab_gan_games` sintetiza las seis formulaciones adversariales estudiadas en este capítulo según tres dimensiones: qué estima el crítico óptimo, cómo puntúa las entradas y cómo se regulariza la clase de funciones del crítico.

<!--en:f65f7f1c-->
:Resumen de los objetivos adversariales analizados en este capítulo.

<!--en:8d2e8696-->
| objetivo | estimación del crítico óptimo | regla de puntuación | restricción / regularización del crítico | comportamiento en soportes disjuntos (en el crítico óptimo) |

<!--en:3cf54432-->
| pérdida logarítmica / $f$-GAN (:numref:`sec_basic_gan`, :numref:`sec_gan_objectives`) | $\log(p/q)$ o $f'(p/q)$ | clasificación de una sola muestra | sin restricciones | se satura |

<!--en:46b71a03-->
| pérdida bisagra (:numref:`sec_gan_objectives`) | $\operatorname{sign}\log(p/q)$ | clasificación por margen | sin restricciones (o norma espectral) | se satura (lineal hasta $2/\kappa$ con un crítico $\kappa$-Lipschitz) |

<!--en:77c406fa-->
| MMD (:numref:`sec_gan_objectives`) | $p - q$ suavizada con núcleo (testigo) | diferencia de medias | bola unitaria del RKHS | gradiente no nulo dentro del ancho de banda $s$ del núcleo |

<!--en:b5b7d8b0-->
| Wasserstein-1 (:numref:`sec_gan_objectives`) | potencial de Kantorovich | diferencia de medias | bola 1-Lipschitz (p. ej., WGAN-GP) | pendiente unitaria a cualquier separación |

<!--en:6bbbfc5b-->
| RpGAN (:numref:`sec_gan_relativistic`) | $\log(p/q) + c$ | ordenación por pares de Bradley-Terry | sin restricciones | se satura |

<!--en:b5da4a4c-->
| R3GAN: RpGAN + $R_1 + R_2$ (:numref:`sec_gan_convergence`) | $\log(p/q)$ con filtro de paso bajo por debajo de la escala $2\sqrt{\gamma}$ | ordenación por pares de Bradley-Terry | penalización centrada en cero del gradiente respecto a la entrada en $p$ y $q$ | interpolación suave a través de los huecos mediante la red penalizada |

<!--en:e6bc5681-->
En comparación con los modelos iterativos de difusión y de flujo (:numref:`chap_diffusion`), los generadores adversariales ofrecen inferencia en una sola pasada y salidas nítidas en problemas inversos subdeterminados, pero conllevan cuatro desafíos inherentes: (i) la ausencia de una evaluación explícita de la verosimilitud, (ii) una dinámica minimax acoplada entre dos redes que exige ajustar penalizaciones de gradiente, (iii) una penalización intrínseca débil por la omisión de modos (:numref:`subsec_gan_mode_dropping`) y (iv) posibles inestabilidades durante el entrenamiento a gran escala :cite:`Brock.Donahue.Simonyan.2019`. En el próximo capítulo (:numref:`chap_diffusion`), abordaremos los modelos de difusión y de flow matching, que sustituyen el entrenamiento minimax por una eliminación de ruido iterativa en varios pasos.

<!--en:30ac03ff-->
## Resumen

<!--en:1481ad4d-->
Minimizar el error cuadrático $\mathbb{E}[\|x - g(c)\|^2]$ lleva al predictor hacia la media condicional $\mu(c) = \mathbb{E}[x \mid c]$ (:eqref:`eq_beyond_condmean`), que promedia distintos modos siempre que el valor objetivo $x$ sea ambiguo dado $c$. Combinar el predictor con un discriminador condicional $D(x, c)$ que estima $\log(p(x, c)/q(x, c))$ penaliza las predicciones en corredores de baja densidad entre modos y obliga a las salidas a situarse sobre la variedad de los datos, aceptando un aumento de hasta el doble en el MSE ($3\text{ dB}$ en PSNR) a cambio de realismo perceptual :cite:`Blau.Michaeli.2017`. Dado que un modelo de eliminación de ruido de difusión calcula asimismo la media a posteriori $\mathbb{E}[x_0 \mid x_\tau]$, destilar un generador de un solo paso mediante regresión directa sobre dicho modelo a niveles altos de ruido contrae las predicciones hacia el promedio borroso, salvo que se incluya un crítico adversarial. Por la misma razón, los discriminadores adversariales siguen siendo componentes esenciales de los autocodificadores latentes de imágenes, los vocoders neuronales de voz y los generadores de difusión destilados en un solo paso.

<!--en:2294243a-->
## Ejercicios

<!--en:83b06ae0-->
1. **Compromiso entre percepción y distorsión de un muestreador ideal.** Sea $\hat x \sim p(x \mid c)$ una muestra extraída de forma independiente de $x$ dado $c$, de modo que el predictor coincida exactamente con la verdadera distribución condicional $p(x \mid c)$ :cite:`Blau.Michaeli.2017`.
    1. Use la :eqref:`eq_beyond_condmean` para demostrar que $\mathbb{E}\big[(x - \hat x)^2\big] = 2\, \mathbb{E}\big[(x - \mu(c))^2\big]$. ¿Cuántos decibelios de PSNR ($10 \log_{10}(x_{\max}^2 / \text{MSE})$) pierde un muestreador exacto respecto a la media condicional $\mu(c)$?
    1. En la distribución de dos bandas de la :eqref:`eq_beyond_twoband`, compare el error cuadrático esperado del muestreador exacto con el de $\mu(c) = c$ ($1.0025$) y el del predictor de una sola banda $g(c) = c + 1$ ($2.0025$). ¿Cuál de los tres resulta indistinguible de los datos reales para un crítico óptimo $D(x, c)$?
    1. Sean $x \sim \mathcal{N}(0, 1)$ y $c = x + \tau\xi$, con $\xi \sim \mathcal{N}(0, 1)$ independiente. Demuestre que el predictor lineal determinista $\hat x = c / \sqrt{1 + \tau^2}$ coincide con la distribución marginal $\mathcal{N}(0, 1)$ de $x$, y calcule el cociente entre su MSE y el de la media condicional $\mathbb{E}[x \mid c]$ para $\tau \in \{0.1, 1, 10\}$.
   :exlabel:`ex_adversarial-losses-perfect-sampler`

<!--en:b3aa28dc-->
1. [code] **Media condicional frente a mediana condicional ($L_2$ frente a $L_1$).** Minimizar el error absoluto $\mathbb{E}[|x - g(c)|]$ produce una mediana condicional $x_{\textrm{med}}(c)$ que satisface $P(x \leq x_{\textrm{med}}(c) \mid c) = \tfrac12$.
    1. Si el desplazamiento $b$ de la :eqref:`eq_beyond_twoband` toma los valores $(-1, 0, +1)$ con probabilidades $(\tfrac13, \tfrac13, \tfrac13)$ o $(\tfrac14, \tfrac14, \tfrac12)$, halle la media condicional y la mediana condicional en cada caso e indique si cada una se encuentra sobre una banda de datos.
    1. En el problema de dos bandas con distribución a priori asimétrica $P(b = +1) = r$, calcule la media condicional en función de $r$, demuestre que para $r = \tfrac34$ la mediana condicional se sitúa sobre la banda superior y caracterice el riesgo $L_1$ en el corredor $g(c) - c \in (-1, 1)$ cuando $r = \tfrac12$.
    1. Entrene una copia de `g_mse` con la pérdida $L_1$ en los escenarios de (a) y (b), y compare las curvas aprendidas con sus predicciones analíticas.
   :exlabel:`ex_adversarial-losses-mean-and-median`

<!--en:66b6e921-->
1. [code] **Incorporación de una variable latente binaria.** ● Amplíe el estudiante de la :numref:`subsec_gan_beyond_capacity` con una variable latente binaria uniforme e independiente $z \in \{-1, +1\}$, de modo que $\hat x = g(c, z)$, mientras el crítico sigue puntuando pares $(x, c)$.
    1. Entrene un estudiante con error cuadrático y otro de forma adversarial, y compruebe a qué bandas corresponden $z = -1$ y $z = +1$. ¿Por qué ignora $z$ el estudiante entrenado con error cuadrático?
    1. La estimación implícita por máxima verosimilitud (IMLE, :citet:`Li.Malik.2018`) minimiza $\mathbb{E}_{(c, x)}[\min_{z \in \{-1, +1\}} (g(c, z) - x)^2]$ sin crítico. Entrene un estudiante con esta pérdida y explique por qué tomar el mínimo sobre $z$ para cada punto de datos obliga a ambos estados latentes a cubrir bandas distintas.
   :exlabel:`ex_adversarial-losses-latent-bit`

<!--en:8ff341bf-->
1. **Direct Discriminative Optimization (DDO).** DDO :cite:`Zheng.Chen.Chen.ea.2025` aplica un ajuste fino a un modelo de verosimilitud $q_\theta$ frente a una copia de referencia congelada $q_{\textrm{ref}}$ al parametrizar el crítico directamente como el logaritmo del cociente de verosimilitudes $D_\theta(x) = \log(q_\theta(x) / q_{\textrm{ref}}(x))$ y minimizar la pérdida logística del discriminador $J(\theta) = -\mathbb{E}_{x \sim p}[\log \sigma(D_\theta(x))] - \mathbb{E}_{x \sim q_{\textrm{ref}}}[\log \sigma(-D_\theta(x))]$ a partir de $\theta = \theta_{\textrm{ref}}$.
    1. Demuestre que, si $q_\theta = p$, entonces $D_\theta(x)$ es igual al crítico óptimo $D^\star(x)$ entre $p$ y $q_{\textrm{ref}}$.
    1. A partir de $\mathbb{E}_{x \sim q_\theta}[\nabla_\theta \log q_\theta(x)] = 0$, demuestre que en la inicialización ($\theta = \theta_{\textrm{ref}}$, donde $D_\theta(x) = 0$) el gradiente $\nabla_\theta J(\theta)$ es igual a $\tfrac12$ por el gradiente de la log-verosimilitud negativa $-\nabla_\theta \mathbb{E}_{x \sim p}[\log q_\theta(x)]$.
   :exlabel:`ex_adversarial-losses-ddo-plays-log-loss`

<!--en:0463b050-->
1. **Ambigüedad de fase y promediado de formas de onda en vocoders de voz.** Modele una única trama de audio de longitud $N$ como una sinusoide $x_n = \sin(\omega n + \vartheta)$ para $n = 0, \ldots, N - 1$, donde la frecuencia $\omega$ se conoce a partir del espectrograma y la fase $\vartheta \sim \textrm{Uniform}[-a, a]$ ($0 < a \leq \pi$) no se observa.
    1. Demuestre que la forma de onda de media condicional $\mathbb{E}_\vartheta[x_n] = \frac{\sin a}{a}\sin(\omega n)$ presenta una amplitud atenuada por un factor $\frac{\sin a}{a}$ (y se reduce al silencio cuando $a = \pi$).
    1. Para $\omega = 2\pi k / N$ ($0 < k < N/2$), demuestre que las magnitudes $|\hat x_m|$ de la transformada discreta de Fourier son independientes de $\vartheta$.
    1. Si dos tramas adyacentes se generan con fases independientes $\vartheta_1 \neq \vartheta_2$, las pérdidas sobre la magnitud de la DFT por trama son cero en cada trama por separado. ¿Qué artefacto aparece en la frontera entre tramas y por qué lo detecta un discriminador de formas de onda en el dominio del tiempo?
   :exlabel:`ex_adversarial-losses-phase`

<!--en:58234517-->
[Discusiones](https://d2l.discourse.group/t/36814)

<!--en:17e6e862-->
Pérdidas adversariales más allá de las GAN independientes<br>**desenfoque por media condicional · compromiso percepción-distorsión · destilación de difusión (ADD y DMD2) · críticos por parches VQGAN · vocoders de voz HiFi-GAN**

<!--en:6090b2ea-->
::: {.slide title="Por qué la regresión píxel a píxel desenfoca objetivos multimodales"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:4cb40cad-->
- **Fallo de promediado de las pérdidas por elemento:** En tareas con múltiples salidas plausibles $x$ para una misma condición $c$ (superresolución, inpainting, inversión de espectrogramas), minimizar $L_2$ o $L_1$ píxel a píxel obliga a un predictor $g(c)$ a devolver la **media condicional** o la mediana: una imagen borrosa que no pertenece a ningún modo.

<!--en:bf221b7d-->
- **Dónde siguen siendo esenciales los críticos adversariales:** (1) destilación de difusión en un solo paso (ADD / SDXL-Turbo, DMD2), (2) autocodificadores latentes de imágenes (VQGAN, VAE de Stable Diffusion) y (3) vocoders neuronales de voz (HiFi-GAN).

<!--en:06099f1c-->
::: {.slide title="Descomposición ortogonal de la media condicional"}

<!--en:b0b2c77d-->
[Por qué L₂ promedia la ambigüedad]{.kicker}

<!--en:d2dd9303-->
- **Minimizador único de $L_2$:** Sumar y restar $\mu(c) = \mathbb{E}[x \mid c]$ anula el término cruzado por esperanza iterada y demuestra que $g^\star(c) = \mu(c)$ píxel a píxel.

<!--en:450633a9-->
- **Vacío multimodal:** Cuando $p(x \mid c)$ es bimodal, tanto la media condicional $\mu(c)$ ($L_2$) como la mediana condicional ($L_1$) caen en el vacío de baja densidad entre los modos.

<!--en:a1298380-->
::: {.slide title="El benchmark bimodal de dos bandas"}

<!--en:ee6baa3f-->
[Benchmark analítico mínimo]{.kicker}

<!--en:9fe79ca6-->
- **Media condicional $\mu(c) = c$ (corredor vacío):** Queda a $20\sigma$ de cada punto de datos, pero logra el MSE mínimo posible de **$1.0025$**.

<!--en:233bdf6d-->
- **Predictor sobre una banda $g(c) = c + 1$:** Cae siempre sobre datos válidos, pero incurre en un MSE de **$2.0025$** ($2\times$ mayor).

<!--en:c4dcf445-->
- **Crítico adversarial $D(x, c)$:** Penaliza el corredor vacío ($D^\star = \log(p/q) \ll 0$) y empuja las predicciones hacia una banda válida.

<!--en:4d33cce4-->
::: {.slide title="Entrenamiento de predictores: error cuadrático frente a adversarial" only="pytorch"}

<!--en:ab269957-->
[Comparación controlada en código]{.kicker}

<!--en:1b7a5132-->
Se entrenan dos MLP idénticos con 2 capas ocultas y activación $\tanh$ (`g_mse` y `g_adv`, $1 \to 32 \to 32 \to 1$) desde los mismos pesos iniciales. `g_adv` añade el ruido de observación de los datos $0.05\,\xi'$ y se entrena frente a un crítico $D(x, c)$ con activación ReLU con fuga mediante `gan_loss_D` y `gan_loss_G`:

<!--en:54069185-->
::: {.slide title="Entrenamiento de predictores: error cuadrático frente a adversarial" only="jax"}

<!--en:ab269957-2-->
[Comparación controlada en código]{.kicker}

<!--en:1b7a5132-2-->
Se entrenan dos MLP idénticos con 2 capas ocultas y activación $\tanh$ (`g_mse` y `g_adv`, $1 \to 32 \to 32 \to 1$) desde los mismos pesos iniciales. `g_adv` añade el ruido de observación de los datos $0.05\,\xi'$ y se entrena frente a un crítico $D(x, c)$ con activación ReLU con fuga mediante `gan_loss_D` y `gan_loss_G`:

<!--en:dd8e650d-->
::: {.slide title="Entrenamiento de predictores: error cuadrático frente a adversarial (cont.)" only="jax"}

<!--en:ab269957-3-->
[Comparación controlada en código]{.kicker}

<!--en:22c8e2db-->
`g_adv`, en cambio, se entrena frente al crítico con un paso de `gan_loss_D` y un paso de `gan_loss_G` por lote:

<!--en:fbd0cff8-->
::: {.slide title="Resultados en dos bandas: corredor frente a elección de modo"}

<!--en:63718f6d-->
[Verificación empírica]{.kicker}

<!--en:14420d0a-->
La evaluación de ambos predictores entrenados en $201$ entradas $c \in [-1, 1]$ confirma la predicción analítica:

<!--en:3b845f42-->
- **Estudiante de error cuadrático (`g_mse`):** Sigue la media condicional $x = c$ por el corredor vacío (a aprox. una unidad de cada banda; $100\%$ de las predicciones fuera de las bandas).

<!--en:0a78c00c-->
- **Estudiante adversarial (`g_adv`):** Se sitúa sobre una banda válida de datos (a unas pocas centésimas de la banda más cercana en promedio; a lo sumo un $2\%$ de puntos fuera de las bandas donde la curva continua cambia de rama).

<!--en:8539f679-->
::: {.slide title="El compromiso entre percepción y distorsión"}

<!--en:01e6b853-->
[Teorema de Blau y Michaeli]{.kicker}

<!--en:a85af4e7-->
- **Factor exacto de 2 en el MSE:** Para un muestreador estocástico ideal $\hat{x} \sim p(x \mid c)$ que iguala exactamente la distribución condicional de datos ($q = p$), el error cuadrático esperado es **el doble** que el de la media condicional $\mu(c)$ ($2.0050$ frente a $1.0025$).

<!--en:602c76fe-->
- **Penalización de 3 dB en PSNR (Blau y Michaeli, 2018):** El realismo perceptual perfecto cuesta inherentemente hasta $10\log_{10} 2 \approx 3.01\text{ dB}$ en PSNR frente a la media condicional borrosa.

<!--en:f1f165ff-->
::: {.slide title="Ambigüedad del objetivo frente a capacidad del modelo"}

<!--en:f59cc544-->
[Por qué hace falta una variable latente]{.kicker}

<!--en:b3045020-->
- **1. Ambigüedad del objetivo (incertidumbre aleatoria):** Como $c$ aporta cero bits de información sobre el signo de la banda $b \in \{-1, +1\}$, *ninguna* función determinista $g(c)$, independientemente de su anchura o profundidad, puede cubrir ambas bandas para un mismo $c$.

<!--en:201aae48-->
- **2. Límite de capacidad del modelo:** Incluso cuando existe una aplicación determinista (como una ODE de difusión), una red pequeña de 1 paso promedia a través de los saltos bruscos bajo regresión $L_2$.

<!--en:c75a42b1-->
- **Enrutamiento latente estocástico:** Dotar al estudiante de $z \sim \mathcal{N}(0, 1)$ permite que $\hat{x} = g(c, z)$ dirija $z > 0$ y $z < 0$ por igual hacia ambas bandas de datos.

<!--en:949d1c4f-->
::: {.slide title="Modelos de eliminación de ruido y destilación en un solo paso"}

<!--en:1df56169-->
[Por qué desenfocan los maestros con ruido alto]{.kicker}

<!--en:c4d150e9-->
- **Ruido bajo ($\tau \ll 1$) frente a ruido alto ($\tau \gg 1$):** Con ruido bajo, $x_\tau = x_0 + \tau\xi$ fija $x_0$ y $\mathbb{E}[x_0 \mid x_\tau]$ es nítida; con ruido alto, muchas imágenes limpias son compatibles con $x_\tau$ y $\mathbb{E}[x_0 \mid x_\tau]$ es un promedio borroso.

<!--en:266be1fa-->
- **Riesgo en la destilación en un solo paso:** Aplicar regresión a un estudiante de 1 paso $\hat{x} = g(c, z)$ directamente sobre un maestro congelado con ruido alto $\mathbb{E}[x_0 \mid \hat{x} + \tau\xi]$ arrastra al estudiante hacia la media condicional.

<!--en:feb446c3-->
::: {.slide title="Maestro de eliminación de ruido en forma cerrada en dos bandas"}

<!--en:f3d2431d-->
[Modelo analítico de destilación]{.kicker}

<!--en:e29d8ef3-->
- **Maestro a posteriori exacto:** Por el teorema de Bayes sobre $\tilde{x} = x + \tau\xi$, el modelo de eliminación de ruido óptimo aplica $\tanh$ con pendiente $(\tau^2 + 0.05^2)^{-1}$.

<!--en:672be39e-->
- **Contracción al corredor vacío en $\tau = 2$:** Como la pendiente es $\le (4.0025)^{-1} \approx 0.25 < 1$ en todo punto, la ecuación de punto fijo $u = \mathbb{E}_\xi[\tanh(\frac{u + \sqrt{\tau^2 + 0.05^2}\xi}{\tau^2 + 0.05^2})]$ contrae cada variable latente $z$ hacia el único punto fijo $u^\star = 0$ (el corredor vacío).

<!--en:c430154b-->
::: {.slide title="Implementación de la destilación en un paso con crítico" only="pytorch"}

<!--en:29b545ed-->
[Experimento en código]{.kicker}

<!--en:c3a96431-->
`train_student` entrena un estudiante estocástico $g(c, z)$ ($z \sim \mathcal{N}(0, 1)$) mediante la pérdida de regresión del maestro de eliminación de ruido congelado ($\tau = 2.0$), un crítico adversarial $D(x, c)$ o ambos combinados (`critic + regression`):

<!--en:b59b0c70-->
::: {.slide title="Implementación de la destilación en un paso con crítico (cont.)" only="pytorch"}

<!--en:29b545ed-2-->
[Experimento en código]{.kicker}

<!--en:d9e5a56b-->
Cada paso actualiza el crítico (si lo hay) y luego desplaza al estudiante hacia el crítico y hacia la estimación fija del maestro:

<!--en:1d14a85a-->
::: {.slide title="Implementación de la destilación en un paso con crítico" only="jax"}

<!--en:29b545ed-3-->
[Experimento en código]{.kicker}

<!--en:c3a96431-2-->
`train_student` entrena un estudiante estocástico $g(c, z)$ ($z \sim \mathcal{N}(0, 1)$) mediante la pérdida de regresión del maestro de eliminación de ruido congelado ($\tau = 2.0$), un crítico adversarial $D(x, c)$ o ambos combinados (`critic + regression`):

<!--en:4f28f33a-->
::: {.slide title="Implementación de la destilación en un paso con crítico (cont.)" only="jax"}

<!--en:29b545ed-4-->
[Experimento en código]{.kicker}

<!--en:020c80e4-->
La pérdida del estudiante suma el término del crítico a $\lambda$ veces el error cuadrático respecto a la estimación fija del maestro:

<!--en:584ea3e5-->
::: {.slide title="Resultados de destilación: el crítico recupera ambas bandas"}

<!--en:e0a190f8-->
[Comparación con tres semillas]{.kicker}

<!--en:843bf78e-->
La evaluación de las tres configuraciones de estudiante en $201$ entradas $c$ y $64$ cuantiles latentes $z$ con tres semillas aleatorias confirma el análisis de punto fijo:

<!--en:a45a6e16-->
- **1. Solo regresión hacia el maestro:** Colapsa el $100\%$ de las salidas en el corredor vacío (a aprox. una unidad de cada banda) e ignora $z$.

<!--en:85381cda-->
- **2. Solo crítico y crítico + regresión:** Ambos sitúan el **$98\text{--}99\%$** de las salidas directamente sobre las dos bandas de datos (a unas pocas centésimas) y reparten la masa de probabilidad por igual ($\sim 49\% / 49\%$) entre la banda superior y la inferior mediante $z$. Como la anchura de la banda es $\sigma = 0.05$, la intensa fuerza restauradora del crítico ($\sim \delta / 0.05^2 = 400\delta$) domina con holgura la suave atracción hacia el centro del maestro con ruido alto ($\delta \approx 0.008$).

<!--en:afb0ad76-->
::: {.slide title="Adversarial Diffusion Distillation (ADD y DMD2)"}

<!--en:687b319b-->
[Destilación en un paso de modelos fundacionales]{.kicker}

<!--en:931595da-->
- **ADD / SDXL-Turbo (Sauer et al., 2023):** Combina regresión de error cuadrático hacia la estimación sin ruido de un maestro de difusión congelado con un discriminador condicional construido sobre características visuales congeladas de **DINOv2**.

<!--en:8b8239cf-->
- **DMD y DMD2 (Yin et al., 2024):** DMD emplea el score del maestro congelado $\nabla_x \log p_\tau$ menos el score generado $\nabla_x \log q_\tau$ para desplazar las muestras del estudiante a lo largo de $\nabla_x \log(p_\tau/q_\tau)$ (el gradiente exacto respecto a la entrada de un crítico óptimo de pérdida logarítmica), mientras que DMD2 añade un crítico GAN sobre imágenes reales para evitar la omisión de modos.

<!--en:db65c1d0-->
::: {.slide title="Tokenizadores latentes de imágenes (VQGAN) y PatchGAN"}

<!--en:8ca7697f-->
[Autocodificadores para difusión latente]{.kicker}

<!--en:9edad0bb-->
- **Compresión espacial latente de 8×:** Los modelos de difusión latente (Stable Diffusion, Flux) comprimen imágenes de $H \times W \times 3$ en una cuadrícula latente compacta mediante un autocodificador (VQGAN o KL-VAE; Esser et al., 2021; Rombach et al., 2022).

<!--en:c36c9bf1-->
- **Tres pérdidas complementarias del decodificador:**
  1. **$L_1$/$L_2$ píxel a píxel** fija el color y la composición de baja frecuencia.
  2. **LPIPS perceptual** iguala las estadísticas de características intermedias de VGG.
  3. **Crítico PatchGAN** puntúa parches locales de $N \times N$ para imponer texturas nítidas de alta frecuencia.

<!--en:7218a351-->
::: {.slide title="Vocoders de voz (HiFi-GAN) y ambigüedad de fase"}

<!--en:d4eded27-->
[Por qué la regresión de formas de onda colapsa al silencio]{.kicker}

<!--en:23e647dd-->
- **Por qué falla la regresión $L_2$ de formas de onda en el dominio del tiempo:** Un espectrograma mel especifica la magnitud frecuencial $\omega$, pero descarta la fase $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$ ($a = \pi$), por lo que la forma de onda de media condicional es **silencio absoluto** ($\frac{\sin\pi}{\pi} = 0$).

<!--en:27d20fce-->
- **HiFi-GAN (Kong et al., 2020):** Combina la pérdida $L_1$ sobre el espectrograma mel con críticos de formas de onda multiperiodo y multiescala en el dominio del tiempo para imponer fases coherentes entre tramas.

<!--en:ae8c7044-->
::: {.slide title="Síntesis: todos los juegos adversariales del capítulo §{num:chap_gans}"}

<!--en:cb8a9aab-->
[Comparación de las seis formulaciones]{.kicker}

<!--en:6de1bfa1-->
| Formulación adversarial | Estimación del crítico óptimo | Mecanismo de puntuación | Restricción / penalización del crítico | Gradiente en soportes disjuntos (en $D^\star$) |

<!--en:df74f260-->
| **Logística / $f$-GAN (§{sec_basic_gan}-§{num:sec_gan_objectives})** | $\log(p/q)$ o $f'(p/q)$ | Clasificación por muestra individual | Sin restricción | Se satura ($\mathrm{JS} = \log 2$) |

<!--en:d4917dfe-->
| **Bisagra (§{sec_gan_objectives})** | $\operatorname{sign}(\log(p/q))$ | Clasificación con margen | Sin restricción o norma espectral | Se satura (lineal hasta $2/\kappa$ con $\kappa$-Lipschitz) |

<!--en:0f68cdd7-->
| **MMD (§{sec_gan_objectives})** | $p - q$ suavizada con núcleo | Diferencia de medias | Bola unitaria de RKHS (sin red crítica) | No nulo dentro del ancho de banda del núcleo $s$ |

<!--en:bab1d83b-->
| **Wasserstein-1 (§{sec_gan_objectives})** | Potencial de Kantorovich | Diferencia de medias | Bola 1-Lipschitz (WGAN-GP) | Pendiente unitaria constante a cualquier distancia |

<!--en:4b844a0e-->
| **RpGAN (§{sec_gan_relativistic})** | $\log(p/q) + c$ | Ordenación por pares de Bradley-Terry | Sin restricción | Se satura ($d_{\mathrm{Rp}} = \log 2$) |

<!--en:7be209f3-->
| **R3GAN (§{sec_gan_convergence}-§{num:sec_gan_conditional})** | $\log(p/q)$ con filtro de paso bajo por debajo de la escala $2\sqrt{\gamma}$ | Ordenación por pares de Bradley-Terry | $R_1 + R_2$ centrada en cero sobre $p, q$ | Interpolación suave mediante crítico amortiguado |

<!--en:e7534d5d-->
::: {.slide title="Repaso de conceptos: desenfoque, destilación y fase"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:2456dca4-->
Preguntas sobre el desenfoque por media condicional y las pérdidas adversariales en los pipelines generativos modernos:

<!--en:bb6e08c1-->
1. **Costo en PSNR del muestreo exacto:** Con la identidad de Blau y Michaeli $\mathbb{E}[\|x - \hat{x}\|^2] = 2\,\mathbb{E}[\|x - \mu(c)\|^2]$ para un muestreador ideal $\hat{x} \sim p(x \mid c)$, ¿cuántos decibelios de relación señal-ruido de pico ($\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$) pierde un generador perfectamente realista respecto a la media condicional borrosa $\mu(c)$?

<!--en:dcc5edb1-->
2. **Incertidumbre parcial de fase en vocoders:** En el modelo sinusoidal de trama de audio $x_n = \sin(\omega n + \vartheta)$ con fase $\vartheta \sim \textrm{Uniform}[-\pi/2, \pi/2]$, ¿a qué fracción de la amplitud real reduce la señal la regresión $L_2$ de formas de onda? ¿Qué artefacto aparece si un vocoder minimiza solo el error de magnitud de la DFT por trama sin un crítico de formas de onda en el dominio del tiempo?

<!--en:557b98b6-->
**Respuestas:**

<!--en:b8ddbd7a-->
1. Duplicar el MSE reduce $\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$ en $10\log_{10}(2) \approx \mathbf{3.01\text{ dB}}$.

<!--en:23bd1023-->
2. Con $a = \pi / 2$, la amplitud se reduce en un factor $\frac{\sin(\pi/2)}{\pi/2} = \mathbf{\frac{2}{\pi} \approx 0.637}$. Minimizar solo el error de magnitud de la DFT por trama deja independiente la fase $\vartheta_k$ de cada trama y produce **chasquidos por discontinuidad de fase** en cada frontera de trama, que un discriminador de formas de onda en el dominio del tiempo penaliza de inmediato.

<!--en:ef20a051-->
::: {.slide title="Repaso de conceptos: desenfoque, destilación y fase (cont.)"}

<!--en:929b7671-2-->
[Comprobación de lo aprendido]{.kicker}

<!--en:ac121b30-->
3. **Elección del paradigma de entrenamiento adecuado:** Entre (a) preentrenar desde cero un modelo fundacional general de texto a imagen, (b) destilar un modelo de difusión de 50 pasos en un generador de 1 paso y (c) entrenar el decodificador de un tokenizador de imágenes para difusión latente, ¿qué tareas utilizan hoy un crítico adversarial?

<!--en:23db34b8-->
**Respuesta:**

<!--en:e49cd810-->
3. **(a)** utiliza regresión de difusión o flujo multipaso (para una cobertura amplia y un escalado estable), mientras que **(b)** la destilación de difusión en un solo paso (ADD/DMD2) y **(c)** los decodificadores de autocodificadores latentes (VQGAN/SD-VAE) combinan anclas de regresión o perceptuales con un **crítico adversarial** para evitar el desenfoque por media condicional.

<!--en:ef74c836-->
::: {.slide title="Resumen: pérdidas adversariales más allá de las GAN"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:1c43dba2-->
| Aplicación / concepto | Identidad matemática central | Por qué falla la regresión sola | Papel del crítico adversarial |

<!--en:116309ae-->
| **Descomposición de la media condicional** | $\mathbb{E}[(x - g(c))^2] = \mathrm{Var}(x \mid c)$ $+ \mathbb{E}[(\mu(c) - g(c))^2]$ | El minimizador único de $L_2$, $\mu(c) = \mathbb{E}[x \mid c]$, promedia entre modos distintos | Penaliza los corredores de baja densidad ($D^\star = \log\frac{p}{q} \ll 0$) para forzar la elección de un modo |

<!--en:7e9007a9-->
| **Compromiso percepción-distorsión** | $\mathrm{MSE}(\hat{x} \sim p(\cdot \mid c)) = 2\,\mathrm{MSE}(\mu(c))$ | Optimizar PSNR/MSE ($-3\text{ dB}$ para muestras exactas) premia promedios borrosos | Intercambia distorsión por elemento por realismo distribucional ($q(x \mid c) = p(x \mid c)$) |

<!--en:e4173a6e-->
| **Destilación de difusión en un paso** | $D_\tau^\star(x_\tau) = \mathbb{E}[x_0 \mid x_\tau]$ (media a posteriori del maestro) | Los objetivos del maestro con ruido alto contraen al estudiante hacia la media condicional | ADD y DMD2 combinan regresión del maestro o score con un crítico de características en imágenes reales |

<!--en:7be03784-->
| **Tokenizadores de imágenes (VQGAN / VAE)** | $\mathcal{L}_{L_1} + \lambda_{\textrm{perc}}\mathcal{L}_{\textrm{LPIPS}}$ $+ \lambda_{\textrm{adv}}\mathcal{L}_{\textrm{PatchGAN}}$ | El cuello de botella latente de $8\times$ deja ambiguas las texturas locales finas bajo $L_1$/LPIPS | El crítico PatchGAN impone texturas nítidas de alta frecuencia en parches locales |

<!--en:8bc862a1-->
| **Vocoders de voz (HiFi-GAN)** | $\mathbb{E}_\vartheta[\sin(\omega n + \vartheta)] = \frac{\sin a}{a}\sin(\omega n)$ | La fase desconocida ($a = \pi$) colapsa las predicciones $L_2$ de forma de onda al silencio ($0$) | Los críticos multiperiodo y multiescala imponen continuidad de amplitud y fase |
