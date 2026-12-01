<!--en:98cdb6cb-->
# Modelos de difusión

<!--en:ae2dba21-->
Los generadores adversarios del :numref:`chap_gans` requerían una segunda red, un discriminador o un crítico, porque un generador que transforma ruido en datos carece de un objetivo de regresión directo. Los modelos de difusión y de flow matching construyen un objetivo de regresión al corromper progresivamente cada ejemplo de entrenamiento con ruido gaussiano. Invertir un pequeño paso de ruido gaussiano requiere estimar la esperanza condicional de los datos limpios dada la observación con ruido.

<!--en:0904a9bc-->
Esta perspectiva unifica tres líneas de trabajo: la termodinámica fuera del equilibrio y los modelos probabilísticos de difusión con eliminación de ruido (en inglés, denoising diffusion probabilistic models, DDPM) :cite:`sohl2015deep,ho2020denoising`, el modelado generativo basado en scores :cite:`song2019generative,song2021score` y el flow matching o los interpolantes estocásticos :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`. En las tres formulaciones, una única red neuronal aprende a predecir los datos limpios (o, de manera equivalente, el ruido añadido, el score $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ o la velocidad a lo largo de la trayectoria) en cada nivel de ruido $t \in [0, 1]$, y un muestreador numérico integra esas predicciones desde ruido puro en $t = 1$ de vuelta a los datos en $t = 0$.

<!--en:d29c91cc-->
Sustituir el objetivo minimax adversario por una regresión resuelve tres limitaciones de las GAN: el entrenamiento solo requiere una red optimizada mediante error cuadrático, la pérdida de regresión ponderada proporciona una cota variacional de la log-verosimilitud (y una log-verosimilitud exacta mediante la ecuación diferencial ordinaria de flujo de probabilidad) y el objetivo de verosimilitud penaliza la omisión de modos. A lo largo de este capítulo, la formulación predeterminada estima por regresión la velocidad a lo largo de la trayectoria lineal $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ :cite:`Esser.Kulal.Blattmann.ea.2024`, junto con el predictor de ruido de DDPM sobre la trayectoria con preservación de varianza.

<!--en:bcfb3e03-->
Las tres primeras secciones desarrollan el núcleo matemático y algorítmico completo sobre una mezcla bidimensional de tres gaussianas, donde la densidad verdadera, el score, la media a posteriori y el campo de velocidades tienen forma cerrada. La :numref:`sec_diffusion-images` pasa a imágenes de Fashion-MNIST e introduce la red U-Net condicionada por el tiempo, la evaluación mediante la distancia de Fréchet y el guiado sin clasificador (en inglés, classifier-free guidance). Las cuatro secciones siguientes examinan el muestreador (:numref:`sec_diffusion-samplers`), la cota de verosimilitud y el espacio de diseño (:numref:`sec_diffusion-design-space`), la difusión latente y las redes troncales Transformer (:numref:`sec_diffusion-latent`) y la destilación en pocos pasos mediante aplicaciones de flujo (en inglés, flow maps) (:numref:`sec_diffusion-few-step`). Por último, la :numref:`sec_diffusion-discrete` extiende la difusión a tokens discretos al sustituir el ruido gaussiano por el enmascaramiento de tokens. Las demostraciones matemáticas más extensas aparecen en el :numref:`chap_mdl-dynamics`, y los tutoriales externos, cursos e implementaciones de referencia se reúnen en la :numref:`sec_diffusion-further-reading`.

<!--en:ff904380-->
Modelos generativos de difusión y basados en flujos<br>**eliminación de ruido y scores · trayectorias gaussianas de probabilidad · integración de ODE y SDE · U-Net y DiT · muestreadores rápidos · enmascaramiento discreto**

<!--en:76656029-->
::: {.slide title="Por qué la difusión sustituye al juego minimax adversario"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:14851172-->
Un generador que transforma ruido aleatorio en datos carece de objetivo de supervisión directo, lo que obliga a las GAN a entrenar un discriminador competidor. La corrupción gaussiana progresiva crea un objetivo de regresión explícito en cada nivel de ruido:

<!--en:69e4cf4b-->
- **Regresión con una sola red:** Corromper un ejemplo de entrenamiento $\mathbf{x}_0$ para obtener $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ permite que una única red estime directamente por error cuadrático el punto limpio, el ruido añadido, el score o la velocidad.

<!--en:d614b1a5-->
- **Verosimilitudes exactas y cotas:** La pérdida ponderada de eliminación de ruido acota la log-verosimilitud negativa $-\log p_{\boldsymbol\theta}(\mathbf{x}_0)$, mientras que la ODE determinista de flujo de probabilidad produce log-densidades exactas mediante el cambio de variables.

<!--en:9b7f684b-->
- **Garantía de cobertura de modos:** Minimizar la log-verosimilitud negativa esperada $\mathbb{E}_p[-\log p_{\boldsymbol\theta}] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ penaliza fuertemente la omisión de cualquier modo de los datos.

<!--en:62dbfe0d-->
::: {.slide title="Trayectorias gaussianas y el reloj común de log-SNR"}

<!--en:7dd17f06-->
[Corrupción hacia adelante y convenciones temporales]{.kicker}

<!--en:3958f321-->
Cada modelo continuo de este capítulo interpola entre datos limpios en $t = 0$ y ruido gaussiano estándar $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ en $t = 1$:

<!--en:4e3aa045-->
- **Trayectoria lineal (predeterminada en flow matching):** $\alpha_t = 1 - t$ y $\sigma_t = t$, lo que desplaza cada par de entrenamiento con velocidad condicional constante $\dot{\mathbf{x}}_t = \boldsymbol\epsilon - \mathbf{x}_0$.

<!--en:e712d695-->
- **Trayectoria con preservación de varianza (VP, DDPM):** $\alpha_t^2 + \sigma_t^2 = 1$, lo que conserva la varianza unitaria a lo largo de $T = 1{,}000$ pasos discretos hacia adelante.

<!--en:46f3992f-->
- **Reloj canónico de log-SNR:** $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ decrece desde $+\infty$ en $t = 0$ hasta $-\infty$ en $t = 1$; los muestreadores siempre integran hacia atrás desde $t = 1$ hasta $t = 0$.

<!--en:172b8637-->
::: {.slide title="Una sola media a posteriori unifica cuatro objetivos de regresión"}

<!--en:75ce520f-->
[El núcleo matemático]{.kicker}

<!--en:552bed7f-->
Como la esperanza condicional dada la entrada minimiza el error cuadrático, entrenar con objetivos por ejemplo recupera la media a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$:

<!--en:0c6810e1-->
- **Identidad de Tweedie:** La media a posteriori del punto limpio y la media a posteriori del ruido $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ determinan el score de la densidad marginal $p_t$:
  $$\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t) = -\frac{\hat{\boldsymbol\epsilon}(\mathbf{x}_t)}{\sigma_t}$$

<!--en:e7977c67-->
- **Equivalencia afín de los objetivos:** Como $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$, la predicción limpia $\hat{\mathbf{x}}_0$, el ruido $\hat{\boldsymbol\epsilon}$, el score $\nabla \log p_t$ y la velocidad marginal $\mathbf{u}_t = \dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ son reparametrizaciones afines entre sí.

<!--en:e8d2cc35-->
- **Integración en tiempo inverso:** Un solucionador numérico de ODE o SDE integra $\mathbf{u}_t(\mathbf{x})$ desde $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ hasta $\mathbf{x}_0$.

<!--en:9f3d2260-->
::: {.slide title="Conversión de convenciones temporales en la literatura"}

<!--en:7c962db8-->
[Lectura de artículos de difusión frente a flow matching]{.kicker}

<!--en:19cde150-->
Los artículos de difusión sitúan los datos limpios en $t = 0$, mientras que muchos artículos de flow matching invierten el reloj y sitúan el ruido en $t = 0$:

<!--en:9dc1a6ff-->
- **Convención del capítulo (estándar de difusión):** Los datos limpios están en $t = 0$ ($\mathbf{x}_0$), el ruido puro está en $t = 1$ ($\mathbf{x}_1 = \boldsymbol\epsilon$) y la generación integra desde $t = 1$ hasta $t = 0$.

<!--en:9df74f98-->
- **Conversión de artículos de flow matching:** Sustituir su tiempo $t_{\textrm{FM}}$ por $1 - t$, asignar el ruido inicial $\mathbf{x}_0^{\textrm{FM}}$ a $\boldsymbol\epsilon$ y los datos objetivo $\mathbf{x}_1^{\textrm{FM}}$ a $\mathbf{x}_0$, y cambiar el signo de cada vector de velocidad ($\mathbf{v}_t^{\textrm{FM}} = -\mathbf{u}_{1-t}$).

<!--en:c84ca325-->
- **Comprobación básica mediante log-SNR:** Verificar siempre si el instante $t = 0.8$ de un artículo corresponde a una SNR alta ($\lambda > 0$, sobre todo datos) o a una SNR baja ($\lambda < 0$, sobre todo ruido).

<!--en:7818f8e3-->
::: {.slide title="Benchmarks concretos a lo largo del capítulo §{num:chap_diffusion}"}

<!--en:f3f40f68-->
[Base empírica]{.kicker}

<!--en:12d83417-->
Cada afirmación teórica y cada decisión arquitectónica se prueban en benchmarks controlados donde existen referencias exactas o métricas de características calibradas:

<!--en:675e2b20-->
- **Mezcla gaussiana 2D de tres modos (§{sec_diffusion-denoising}–§{num:sec_diffusion-integration}, §{sec_diffusion-design-space}, §{sec_diffusion-few-step}):** Pesos $(0.5, 0.3, 0.2)$ y anchura $s = 0.5$, donde la densidad, el score, la media a posteriori, la velocidad y la entropía exactos ($\approx 2.5$ nats) tienen forma cerrada.

<!--en:8cfbe205-->
- **Píxeles y latentes de Fashion-MNIST (§{sec_diffusion-images}–§{num:sec_diffusion-few-step}):** Imágenes de $28 \times 28$ en $[-1, 1]$ y latentes de VAE de $7 \times 7 \times 4$, evaluados mediante la distancia de Fréchet (FD) respecto al mínimo de referencia real frente a real con muestra finita.

<!--en:086ba720-->
- **Secuencias de tokens discretos (§{sec_diffusion-discrete}):** Pares cuantizados sobre una cuadrícula de $32 \times 32$ y prendas binarias de 784 tokens corrompidos mediante enmascaramiento de tokens $[\textrm{M}]$.

<!--en:abec5550-->
::: {.slide title="Recorrido del capítulo §{num:chap_diffusion}: del score matching a los tokens"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:61afbee2-->
- **§§{sec_diffusion-denoising}–§{num:sec_diffusion-integration} Teoría fundamental:** Denoising score matching, fórmula de Tweedie, trayectorias gaussianas ($\lambda_t$) y transporte inverso mediante ODE/SDE (un MLP entrenado reproduce los pesos exactos del oráculo 2D con una diferencia inferior a $0.004$).

<!--en:a2ad194e-->
- **§§{sec_diffusion-images}–§{num:sec_diffusion-design-space} Imágenes, solucionadores rápidos y espacio de diseño:** U-Net + CFG ($\approx 90\%$ de concordancia de clase), solucionadores de Heun y multipaso con 20 NFE, ELBO continua ($w(\lambda) \equiv 1$) y precondicionamiento EDM.

<!--en:1d327088-->
- **§§{sec_diffusion-latent}–§{num:sec_diffusion-discrete} Latentes, pocos pasos y tokens discretos:** Autocodificadores KL + DiT con `adaLN-Zero` ($>10\times$ menos operaciones de punto flotante), destilación de aplicaciones de flujo de dos tiempos ($2$ saltos igualan $15$ pasos de Euler) y difusión enmascarada absorbente ($0.17$ bpp).
