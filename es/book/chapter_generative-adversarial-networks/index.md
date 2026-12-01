<!--en:4c69064d-->
# Redes generativas antagónicas

<!--en:ff27bff3-->
Supongamos que extraemos un vector aleatorio de dimensión 100, $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, y lo pasamos por una red neuronal $G(\mathbf{z})$ para generar una imagen. Escribir una red generadora así requiere solo unas pocas líneas de código; el reto consiste en entrenarla. A diferencia de los clasificadores o de los modelos de lenguaje autorregresivos, que maximizan la log-verosimilitud de las etiquetas o tokens observados, un generador directo define una distribución implícita sobre las imágenes sin una densidad explícita $q(\mathbf{x})$ que maximizar. ¿Cómo entrenar un modelo generativo cuando podemos muestrear de él, pero no evaluar su verosimilitud?

<!--en:9cc971e5-->
Ya vimos cómo un clasificador puede comparar dos distribuciones solo a partir de muestras. Al corregir el cambio de covariables en la :numref:`subsec_covariate-shift-correction`, entrenamos un clasificador binario para distinguir las entradas de entrenamiento de las de prueba, y su logit óptimo recuperó el logaritmo de la razón de densidades entre ambas distribuciones. :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` convirtieron esta comparación de dos muestras en un principio de entrenamiento generativo: en una *red generativa antagónica* (en inglés, generative adversarial network, GAN), un *discriminador* (o *crítico*) $D$ se entrena para distinguir los datos reales de las muestras generadas, mientras que el *generador* $G$ se entrena para producir muestras que el discriminador no pueda diferenciar de los datos reales. Mediante los gradientes del discriminador, el generador aprende en qué regiones sus muestras están sobrerrepresentadas o subrepresentadas respecto a la distribución de datos, sin que ninguna de las dos densidades llegue a escribirse explícitamente.

<!--en:3a0ca300-->
Aunque los modelos de difusión y de flow matching (:numref:`chap_diffusion`) han sustituido en gran medida a las GAN independientes en la generación de imágenes de propósito general, los objetivos adversariales siguen siendo un componente esencial de los sistemas generativos modernos: se emplean para entrenar los autocodificadores latentes en los que se basan los modelos de difusión latente, los vocoders neuronales de audio y los generadores de un solo paso destilados a partir de maestros de difusión de varios pasos.

<!--en:97299268-->
Este capítulo desarrolla el modelado adversarial en tres etapas. Comenzamos por los objetivos y las divergencias: la :numref:`sec_basic_gan` deduce el discriminador óptimo para la pérdida logarítmica, su divergencia de Jensen-Shannon y la pérdida no saturante del generador; la :numref:`sec_gan_objectives` generaliza este marco a las $f$-divergencias y a las métricas integrales de probabilidad (la discrepancia máxima de medias y la distancia de Wasserstein-1); y la :numref:`sec_gan_relativistic` presenta los críticos relativistas emparejados (RpGAN) basados en la ordenación de Bradley-Terry. A continuación, la :numref:`sec_gan_convergence` estudia la dinámica de entrenamiento minimax en la Dirac-GAN: muestra por qué las actualizaciones sin regularizar rotan o describen una espiral hacia afuera y cómo las penalizaciones de gradiente centradas en cero ($R_1$ y $R_2$) estabilizan la receta R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`. Por último, la :numref:`sec_dcgan` y la :numref:`sec_gan_conditional` escalan arquitecturas convolucionales y condicionadas por proyección a la generación de imágenes, junto con métricas de evaluación en el espacio de características (FID, KID, y precisión y exhaustividad mediante $k$-NN), mientras que la :numref:`sec_gan_beyond` explica cómo los críticos adversariales evitan el desenfoque debido a la media condicional en la destilación de difusión, los tokenizadores de imágenes y los vocoders de voz.

<!--en:5f1d3268-->
## Notación {.unnumbered}

<!--en:12d973c1-->
La :numref:`tab_gan_notation` resume la notación utilizada a lo largo de este capítulo. Las divergencias y las entropías se miden en nats y siguen el :numref:`chap_mdl-information-theory`: $D_{\textrm{KL}}$ denota la divergencia de Kullback-Leibler, $\mathrm{JS}$ la divergencia de Jensen-Shannon, $H$ la entropía diferencial o discreta y $H_b(t)$ la entropía binaria de una distribución de Bernoulli con parámetro $t$.

<!--en:bdf56af1-->
:Notación utilizada en este capítulo.

<!--en:e31ebed0-->
| símbolo | significado | primer uso | alternativa habitual |

<!--en:800c3ddf-->
| $p$, $q$, $m = \tfrac12(p + q)$ | densidades de los datos, del generador y de la mezcla equilibrada | :numref:`sec_basic_gan` | $p_{\textrm{data}}$, $p_g$ |

<!--en:3f5823cd-->
| $x \sim p$, $x' \sim q$; $y \in \{0, 1\}$ | muestra real, muestra generada y etiqueta de origen ($1$ = real) | :numref:`sec_basic_gan` | |

<!--en:a1a1f280-->
| $z \in \mathbb{R}^{d_z}$, $G$ | vector latente y red generadora ($x' = G(z)$) | :numref:`sec_basic_gan` | |

<!--en:86426113-->
| $D$; $V(D)$ | logit de realismo del crítico/discriminador; función de valor minimax | :numref:`sec_basic_gan` | |

<!--en:4ad45273-->
| $\rho = p/q$, $\lambda = \log(p/q)$ | razón de densidades y logaritmo de la razón de densidades | :numref:`sec_basic_gan` | |

<!--en:b3a5ee6c-->
| $w_{\textrm{sat}}$, $w_{\textrm{ns}}$, $w_{\textrm{Rp}}$ | pesos del gradiente del generador por muestra (saturante, no saturante, relativista) | :numref:`sec_basic_gan`, :numref:`sec_gan_relativistic` | |

<!--en:36ed181b-->
| $\eta = p/(p + q)$ | distribución a posteriori de clase de Bayes $P(y = 1 \mid x)$ | :numref:`sec_gan_objectives` | |

<!--en:6dccf4fe-->
| $\ell$, $L(\eta)$, $\Delta_\ell(p, q)$ | pago de margen, riesgo de Bayes condicional y brecha del riesgo de Bayes | :numref:`sec_gan_objectives` | |

<!--en:c0a0882c-->
| $D_f(p \,\|\, q)$; $k(x, x')$ | $f$-divergencia con función convexa $f$; función núcleo definida positiva | :numref:`sec_gan_objectives` | |

<!--en:a28ded29-->
| $\Phi(D)$, $d_{\mathrm{Rp}}(p, q)$ | objetivo de emparejamiento relativista y divergencia de emparejamiento | :numref:`sec_gan_relativistic` | |

<!--en:c7f6845e-->
| $R_1$, $R_2$; $\gamma$ | penalizaciones de gradiente centradas en cero en muestras reales y generadas; peso de penalización | :numref:`sec_gan_convergence` | |

<!--en:27a93164-->
| $c$, $e_c$, $\phi(x)$ | variable de condicionamiento, embedding de condición y representación de características | :numref:`sec_dcgan`, :numref:`sec_gan_conditional` | |

<!--en:61f230be-->
Redes generativas antagónicas<br>**estimación implícita de densidades · juegos minimax de dos muestras · $f$-divergencias e IPM · dinámica rotacional y penalizaciones de gradiente · generación condicional y críticos perceptuales**

<!--en:84462dec-->
::: {.slide title="Entrenamiento de generadores implícitos sin verosimilitud"}

<!--en:86e68ef5-->
[Problema central]{.kicker}

<!--en:42ff4ccf-->
Un **generador implícito** extrae un vector latente $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$ ($d_z = 100$) y produce una imagen $\mathbf{x}' = G(\mathbf{z}) \in \mathbb{R}^{d_x}$ en una sola pasada hacia adelante; así define un procedimiento de muestreo sin una densidad tratable $q(\mathbf{x})$ que maximizar:

<!--en:65e2309c-->
- **Soporte en una variedad de baja dimensión:** Llevar $100$ coordenadas latentes a $784$ píxeles (Fashion-MNIST) o $12{,}288$ ($64 \times 64$ RGB) concentra las muestras generadas en una superficie delgada sin densidad de Lebesgue.

<!--en:885abde9-->
- **Por qué la verosimilitud engaña (Theis et al., 2016):** Mezclar la densidad real con un $99\%$ de ruido, $\tilde{p} = 0.01\,p_{\textrm{data}} + 0.99\,p_{\textrm{noise}}$, satisface $\log \tilde{p}(\mathbf{x}) \ge \log p_{\textrm{data}}(\mathbf{x}) - \log 100$: queda a menos de $4.6$ nats del modelo óptimo (de entre miles de nats en imágenes) aunque emita un $99\%$ de ruido puro.

<!--en:c68320d4-->
- **Idea central:** Sustituir la evaluación de la verosimilitud por un **crítico de dos muestras** aprendido $D$ que inspecciona directamente las muestras generadas.

<!--en:94639566-->
::: {.slide title="Clasificación de dos muestras como estimación de razón de densidades"}

<!--en:fa562a5e-->
[El mecanismo central]{.kicker}

<!--en:7d022792-->
Goodfellow et al. (2014) convirtieron la clasificación binaria de dos muestras en un principio de entrenamiento generativo al enfrentar un **generador** $G$ con un **discriminador (crítico)** $D$:

<!--en:f1fa3993-->
- **Juego equilibrado de dos muestras:** Etiquetar las realizaciones aleatorias reales $x \sim p$ con $y = 1$ y las generadas $x' = G(z) \sim q$ con $y = 0$, cada una con probabilidad a priori $\frac{1}{2}$.

<!--en:798e5da2-->
- **El crítico óptimo recupera el logaritmo de la razón de densidades:** Minimizar la pérdida logarítmica binaria produce la distribución a posteriori de Bayes $\sigma(D^\star(x)) = \frac{p(x)}{p(x) + q(x)}$, de modo que el logit óptimo es:
  $$D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$

<!--en:88707ffb-->
- **Gradientes sin densidades:** Retropropagar a través de $D$ empuja las muestras generadas $x' = G(z)$ en la dirección de ascenso de $\nabla_x D(x')$ y traslada masa de probabilidad desde las regiones sobrerrepresentadas ($q > p \implies D^\star < 0$) hacia las subrepresentadas ($p > q \implies D^\star > 0$).

<!--en:c2d36363-->
::: {.slide title="Tres ejes de diseño de todo juego adversarial"}

<!--en:69ffac88-->
[Marco unificador]{.kicker}

<!--en:657ede69-->
- **Por qué se satura el minimax clásico:** Cuando las muestras generadas quedan fuera del soporte de los datos, $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ se aplana en $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nats con desvanecimiento del gradiente.

<!--en:5dfbaa42-->
- **Tres modificaciones ortogonales:** Todo objetivo de GAN modifica qué estima el crítico ($D^\star(\lambda)$ frente a la función testigo $T$), cómo se puntúan las muestras (muestra individual frente a pares de Bradley-Terry) o cómo se regularizan los gradientes del crítico ($R_1 + R_2$).

<!--en:90fe55c9-->
- **Receta R3GAN modernizada (Huang et al., 2024):** Combina la ordenación por pares (`RpGAN`) con penalizaciones centradas en cero $R_1 + R_2$ para amortiguar la dinámica rotacional sin BatchNorm.

<!--en:adf10ab6-->
::: {.slide title="Recorrido del capítulo §{num:chap_gans}: teoría, dinámica y sistemas"}

<!--en:88710d83-->
[Recorrido arquitectónico y matemático]{.kicker}

<!--en:f8aad7b5-->
- **Parte I: objetivos y divergencias (§§{sec_basic_gan}–§{num:sec_gan_relativistic}):** De la estimación de la razón de densidades con pérdida logarítmica ($D^\star = \log(p/q)$) y los pesos no saturantes ($2\,D_{\textrm{KL}}(m \,\|\, p)$) a las $f$-divergencias, las IPM ($W_1$, MMD) y el emparejamiento relativista ($d_{\mathrm{Rp}}$).

<!--en:5d265cc3-->
- **Parte II: dinámica y convergencia (§{sec_gan_convergence}):** Por qué los pasos minimax sin penalización orbitan o describen una espiral hacia afuera en la Dirac-GAN, y cómo las penalizaciones centradas en cero $R_1 + R_2$ desplazan los valores propios de la matriz jacobiana al semiplano izquierdo abierto.

<!--en:03c5e235-->
- **Parte III: imágenes, condicionamiento y aplicaciones (§§{sec_dcgan}–§{num:sec_gan_beyond}):** DCGAN frente a redes troncales sin normalización, FID/KID y precisión/exhaustividad mediante $K$-NN, críticos de proyección y destilación de difusión (ADD/DMD2).

<!--en:72b72fbb-->
::: {.slide title="Benchmarks transversales y guía de estudio"}

<!--en:05adf916-->
[Hilo pedagógico]{.kicker}

<!--en:2d86ef20-->
- **Gaussianas 2D y mezclas de densidad exacta (§{sec_basic_gan}–§{num:sec_gan_relativistic}):** Comprobar los logits del crítico frente a la expresión analítica $\lambda(x) = \log(p(x)/q(x))$ y medir el ajuste del generador en nats exactos de $D_{\textrm{KL}}(q \,\|\, p)$ y $\mathrm{JS}(p, q)$.

<!--en:ea8a9616-->
- **Cuadrícula de $5 \times 5$ con 25 gaussianas (§{sec_gan_convergence}):** Aislar si la ordenación por pares o las penalizaciones de gradiente $R_1 + R_2$ eliminan la omisión de modos.

<!--en:4e8f8ee1-->
- **Generación de imágenes y generación condicional (§{sec_basic_gan}, §{sec_dcgan}–§{num:sec_gan_conditional}):** Fashion-MNIST ($28 \times 28$), sprites de Pokémon ($64 \times 64$) y CIFAR-10 de 10 clases ($32 \times 32$).

<!--en:9c0b1285-->
- **Regresión bimodal y destilación (§{sec_gan_beyond}):** Benchmark de dos bandas $x = c \pm 1 + 0.05\,\xi$ con un maestro exacto de eliminación de ruido en forma cerrada.

<!--en:e9d832ba-->
::: {.slide title="Repaso de conceptos: la formulación adversarial"}

<!--en:929b7671-->
[Comprobación de lo aprendido]{.kicker}

<!--en:d36a1bfa-->
Poner a prueba la intuición en tres escenarios fundamentales del resumen del capítulo:

<!--en:ba1c76c2-->
1. **Lectura del logit de un crítico óptimo:** Un crítico óptimo de pérdida logarítmica devuelve $D^\star(x_1) = 1.2$ en el punto $x_1$ y $D^\star(x_2) = -2.0$ en el punto $x_2$. ¿Cuál es la razón de densidades $p(x)/q(x)$ en cada punto y cerca de qué punto debe reducir el generador su densidad de muestras?

<!--en:97370dc0-->
2. **Diagnóstico de tres modos de fallo:** Durante el entrenamiento se observa lo siguiente: (a) las muestras generadas quedan lejos de los datos y los gradientes del generador son casi nulos; (b) ambas pérdidas rondan el equilibrio mientras las muestras generadas orbitan en un ciclo; (c) pedir un *«pájaro»* devuelve siempre exactamente el mismo pájaro canónico. ¿Qué mecanismo del capítulo aborda cada síntoma?

<!--en:557b98b6-->
**Respuestas:**

<!--en:0ece88d0-->
1. Como $D^\star(x) = \log(p(x)/q(x))$, resulta $p(x_1)/q(x_1) = e^{1.2} \approx \mathbf{3.32}$ (los datos reales son $3.3\times$ más densos) y $p(x_2)/q(x_2) = e^{-2.0} \approx \mathbf{0.135}$ (el generador es $\approx 7.4\times$ más denso de lo debido). El generador debe trasladar masa de probabilidad desde **$x_2$** hacia **$x_1$**.

<!--en:11e01bae-->
2. **(a)** Usar una **pérdida no saturante del generador** (§{sec_basic_gan}) o un crítico suave o penalizado (§{sec_gan_objectives}) para que las muestras rechazadas ($D(x') \ll 0$) conserven peso unitario en el gradiente. **(b)** Añadir **penalizaciones de gradiente centradas en cero $R_1 + R_2$** (§{sec_gan_convergence}) y media móvil exponencial (**EMA**, §{sec_dcgan}) para amortiguar la dinámica minimax rotacional. **(c)** Medir la **exhaustividad $K$-NN por clase** (§{sec_gan_conditional}) para detectar el colapso de modos dentro de una misma clase que oculta una alta alineación del clasificador.

<!--en:a8dec3da-->
::: {.slide title="Resumen: notación central y síntesis del capítulo"}

<!--en:c5a222f8-->
[Ideas clave]{.kicker}

<!--en:203ebc5e-->
- **Dominio de dos muestras y logaritmo de la razón:** Las realizaciones aleatorias reales $x \sim p$ y las generadas $x' = G(z) \sim q$ forman la mezcla equilibrada $m = \frac{1}{2}(p + q)$, con objetivo óptimo del crítico $\lambda(x) = \log(p(x)/q(x))$ y distribución a posteriori de Bayes $\eta(x) = \sigma(\lambda(x))$.

<!--en:6a8cae73-->
- **Pesos del generador por muestra:** Reescalar $\nabla_\theta D(G_\theta(z))$ mediante $w_{\textrm{sat}} = \sigma(D(x'))$, $w_{\textrm{ns}} = \sigma(-D(x'))$ o el factor invariante a desplazamientos $1 - w_{\textrm{Rp}} = \mathbb{E}_p[\sigma(D(x) - D(x'))]$.

<!--en:be63adec-->
- **Amortiguamiento en el equilibrio:** Las penalizaciones centradas en cero $R_1 + R_2 = \frac{\gamma}{2}(\mathbb{E}_p\|\nabla_x D\|^2 + \mathbb{E}_q\|\nabla_{x'} D\|^2)$ se anulan en $q = p$ ($\nabla_x D^\star = \mathbf{0}$) y estabilizan las trayectorias minimax.
