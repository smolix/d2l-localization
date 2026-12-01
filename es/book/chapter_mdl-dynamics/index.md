<!--en:25a68c1e-->
# Dinámica: ecuaciones diferenciales y flujos generativos

<!--en:5b5ca6dc-->
Una red residual suma una pequeña actualización a su entrada en cada capa, el descenso de gradiente desplaza los pesos cuesta abajo paso a paso y un modelo de difusión transforma ruido en una imagen a lo largo de un campo vectorial aprendido. Los tres discretizan ecuaciones diferenciales: reglas que especifican con qué rapidez cambia un estado. De inmediato surgen dos preguntas prácticas: ¿cuál es el menor número de pasos que puede dar un muestreador? ¿Y cómo podemos aprender la dirección de la velocidad o del score solo a partir de imágenes de ejemplo?

<!--en:557aa4ba-->
Añadir ruido de forma gradual a las imágenes de entrenamiento responde a la segunda pregunta desde el extremo opuesto. Aunque cada partícula ruidosa deambula de manera impredecible, la densidad de toda la nube evoluciona de forma determinista, e invertir esa evolución vuelve a transformar ruido gaussiano en datos. Los capítulos anteriores no llegan a cubrir esta maquinaria: la retropropagación deriva un grafo de cálculo fijo en lugar de la solución de una ODE, la probabilidad estática no sigue densidades en movimiento y los incrementos brownianos de orden $\sqrt{\Delta t}$ rompen la regla de la cadena ordinaria.

<!--en:67dc6f1b-->
El capítulo se desarrolla en tres etapas. En primer lugar, las ODE deterministas desplazan estados individuales de manera exacta y numérica: el modo que decae más rápido limita el tamaño de paso del descenso de gradiente y de todo solucionador explícito de Runge-Kutta (:numref:`sec_mdl-euler-runge-kutta`), mientras que las trayectorias de transporte más rectas permiten generar en pocos pasos (:numref:`sec_mdl-rectified-flow`). Por el camino, las ODE lineales con entrada producen la recurrencia de los modelos de espacio de estados (:numref:`subsec_mdl-ode-driven-linear`, :numref:`sec_ssm`), y las redes residuales profundas (:numref:`sec_resnet`) dan paso a las ecuaciones diferenciales ordinarias neuronales y a los flujos normalizantes continuos (:numref:`sec_mdl-neural-odes-cnf`). En segundo lugar, el cálculo estocástico repara la regla de la cadena (:numref:`sec_mdl-sdes`) y sigue la densidad de la nube mediante la ecuación de Fokker-Planck, lo que muestra que invertir el tiempo solo requiere el *score* $\nabla \log p_t$ (:numref:`sec_mdl-fokker-planck-probability-flow`). En tercer lugar, la regresión por mínimos cuadrados sobre pares ruidosos o interpolados aprende el score o la velocidad marginal directamente, sin etiquetas de referencia para el campo (:numref:`sec_mdl-score-matching-diffusion-flow`, :numref:`sec_mdl-flow-matching-transport`).

<!--en:518ab661-->
Quienes se dirijan directamente al :numref:`chap_diffusion` pueden omitir el método adjunto continuo (:numref:`sec_mdl-adjoint-method`) y el transporte óptimo (:numref:`sec_mdl-ot-connection`) en una primera lectura. La mayoría de los experimentos de este capítulo evalúan muestreadores sobre campos vectoriales en forma cerrada para aislar con claridad los errores de discretización. Suponemos familiaridad con la descomposición en valores propios (:numref:`sec_mdl-eigendecompositions`), las matrices jacobianas (:numref:`subsec_mdl-jacobian`) y el condicionamiento gaussiano, sin teoría de la medida.

<!--en:5f1d3268-->
## Notación {.unnumbered}

<!--en:a2267486-->
La :numref:`tab_mdl-dyn-notation` recoge los símbolos que reaparecen de una sección a otra. Cada sección recuerda los que necesita y define las letras que utiliza una sola vez. Cuando una letra de la tabla tiene dos significados, su fila indica dónde se aplica cada uno.

<!--en:78248bb3-->
:Notación del capítulo de dinámica.

<!--en:969fc472-->
| Símbolo | Significado | Primer uso |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | estado, su derivada temporal | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | estado en $t=0$: el inicio de una trayectoria; para un proceso de adición de ruido, un punto de datos | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | campo vectorial de una ODE; deriva de una SDE | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$; $\Phi_{s\to t}$ | aplicación de flujo, $\Phi_t(\mathbf x_0)=\mathbf x(t)$; la aplicación del estado en el instante $s$ al estado en el instante $t$ | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | constante de Lipschitz de $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | tiempo final (horizonte) | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | matriz de un campo lineal $\dot{\mathbf x}=\mathbf A\mathbf x$; sus valores propios; matriz de vectores propios, matriz diagonal de valores propios | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | un valor propio de $\mathbf A$ o de una matriz jacobiana; para los muestreadores inversos en el tiempo, el múltiplo $\lambda g$ de la amplitud de ruido que inyectan | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | matriz $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ de la rotación $\dot{\mathbf x}=\mathbf K\mathbf x$ | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | matriz jacobiana de $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | punto fijo de un campo, $\mathbf f(\mathbf x^\star)=\mathbf 0$; para un flujo de gradiente, un punto crítico de la pérdida | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$, $\mathbf B$ | una entrada y su matriz, en $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$, $t_n=nh$, $\mathbf x_n$ | tamaño de paso (escrito $\Delta t$ en la :numref:`sec_mdl-sdes` y la :numref:`sec_mdl-fokker-planck-probability-flow`), malla temporal, estado en $t_n$ (exacto, o un iterado de un solucionador) | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | paso exacto con la entrada constante durante $h$, $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$, $z=h\lambda$ | función de estabilidad de un solucionador | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | error global $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$, $\eta$, $\mathbf H$ | pérdida, tasa de aprendizaje, hessiana | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | número de pasos hasta el tiempo final: pasos del solucionador $n=1,\ldots,N$ con $Nh=T$ (las dos primeras secciones también usan $n$ para este número); en la :numref:`sec_mdl-score-matching-diffusion-flow`, también los niveles de ruido $t=1,\ldots,N$ de DDPM | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | parámetros de la red | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | estado adjunto | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | densidad del estado en el instante $t$ | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | en la :numref:`sec_mdl-neural-odes-cnf`, el vector de sondeo aleatorio del estimador de la traza; a partir de la :numref:`sec_mdl-sdes`, ruido gaussiano estándar, como en $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$, que la :numref:`sec_mdl-flow-matching-transport` también denota por $\mathbf x_1$, el extremo de ruido | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$ ($X_t$ en una dimensión) | estado de un proceso estocástico en el instante $t$, una variable aleatoria; $\mathbf x$ es un valor que toma | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | movimiento browniano | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$, $g(t)$; $\mathbf G$ | amplitud de ruido de una SDE (su coeficiente de difusión), constante o variable en el tiempo; matriz de ruido | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | tasa del proceso OU $dX=-\theta X\,dt+g\,dW$; en el ejemplo escalar de la :numref:`sec_mdl-neural-odes-cnf`, el parámetro de $\dot x=\theta x$ | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$, $\sigma_t$ | factor de la media y desviación estándar de $\mathbf X_t$ dado $\mathbf X_0$; $\sigma_t$ es el nivel de ruido | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | una función suave del estado: la función del lema de Itô y la función de prueba tras la ecuación de Fokker-Planck (en otros lugares, un ángulo) | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | un campo escalar suave, en los preliminares de cálculo vectorial | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | score; score aprendido | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | velocidad que transporta $p_t$ (la velocidad del flujo de probabilidad), sin relación con la entrada $\mathbf u(t)$; velocidad aprendida | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | corriente de probabilidad | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | reloj invertido | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$, $r_k(\mathbf x)$, $v_k$ | pesos de la mezcla, responsabilidades, varianzas de las componentes | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | tasa de la SDE con preservación de varianza; programación del ruido de DDPM, aproximadamente $\beta(t)$ por el paso (escrita $\beta_k$ en la :numref:`sec_mdl-sdes`), y su producto acumulado $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$, que corresponde a $\alpha_t^2$ | :numref:`sec_mdl-sdes`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | coordenadas de DDIM: el punto reescalado $\mathbf x_t/\sqrt{\bar\alpha_t}$ y su razón ruido-señal $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$; $\gamma$ | peso del nivel de ruido $t$ en la pérdida; escala de guiado | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | acoplamiento: una ley conjunta de pares de datos y ruido, también llamada emparejamiento | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$, $\mathbf I$ | unidad imaginaria (en redonda), matriz identidad | en todo el capítulo |

<!--en:109c4cb5-->
Dinámica: ecuaciones diferenciales, flujos estocásticos y transporte<br>**ODE y solucionadores · ODE neuronales · SDE de Itô · PDE de Fokker-Planck · score matching · flow matching**

<!--en:525812b2-->
::: {.slide title="Por qué el aprendizaje profundo necesita dinámica en tiempo continuo"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:739b4546-->
- **Arquitecturas y optimizadores como pasos de Euler:** Un bloque ResNet $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$ ($h=1$) y el descenso de gradiente $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$ ($h=\eta$) son pasos de Euler explícito de una ODE, limitados a $\eta < 2/\lambda_{\max}(\mathbf{H})$.

<!--en:d38a9c2d-->
- **Muestreo generativo al invertir el ruido:** Añadir impulsos brownianos ($\sim \sqrt{dt}$) suaviza $p_t(\mathbf{x})$ de forma determinista mediante la PDE de Fokker-Planck, que se puede invertir desde $\mathcal{N}(\mathbf{0}, \mathbf{I})$ de vuelta a $p_{\text{data}}$.

<!--en:52e627fa-->
::: {.slide title="Hoja de ruta matemática en tres etapas del capítulo §{num:chap_mdl-dynamics}"}

<!--en:c8dfc67f-->
[Estructura del capítulo]{.kicker}

<!--en:6cc56c3f-->
- **Etapa 1: ODE deterministas y flujos (§§{sec_mdl-odes-solvers}-§{num:sec_mdl-neural-odes-cnf}):** Unicidad de Picard-Lindelöf, exponencial de matriz $e^{\mathbf{A}t}$, estabilidad de Runge-Kutta $R(h\lambda)$, ODE adjunta continua y regla de la traza de Liouville $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$.

<!--en:fd6d1ff6-->
- **Etapa 2: cálculo estocástico y flujo de densidades (§§{sec_mdl-sdes}-§{num:sec_mdl-fokker-planck-probability-flow}):** Variación cuadrática $(dW)^2 = dt$, lema de Itô, núcleos gaussianos de OU, PDE de Fokker-Planck, SDE inversa de Anderson y ODE de flujo de probabilidad.

<!--en:6aa66c40-->
- **Etapa 3: aprendizaje de campos generativos (§§{sec_mdl-score-matching-diffusion-flow}-§{num:sec_mdl-flow-matching-transport}):** Denoising score matching de Vincent, fórmula de Tweedie, DDPM/DDIM, flow matching condicional y Reflow.

<!--en:23ef19e0-->
::: {.slide title="Benchmarks concretos que articulan el capítulo"}

<!--en:05adf916-->
[Hilo pedagógico]{.kicker}

<!--en:eee4fa07-->
- **ODE lineales y rígidas:** El sumidero en espiral plano ($\lambda = -0.5 \pm \mathrm{i}$) y el decaimiento rígido de dos modos ($\mathrm{diag}(-50, -1)$) ponen a prueba $e^{\mathbf{A}t}$, el orden de RK4, los adjuntos y los límites de paso explícitos.

<!--en:0f0792e5-->
- **Benchmarks estocásticos y multimodales:** La SDE de Ornstein-Uhlenbeck ($dX = -\theta X\,dt + g\,dW$) y la mezcla gaussiana bimodal ponen a prueba los núcleos de transición exactos, los scores, las SDE inversas y los strides de DDIM.

<!--en:83aba0c8-->
- **Benchmark de transporte 2D:** El conjunto de dos lunas emparejado con $\mathcal{N}(\mathbf{0}, \mathbf{I})$ pone a prueba los segmentos que se cruzan, la cota inferior $C$ de CFM y el enderezamiento con Reflow.

<!--en:3cbdd1b1-->
::: {.slide title="Ecuaciones unificadoras: partículas, densidades e inversión"}

<!--en:39418420-->
[Diccionario central]{.kicker}

<!--en:9e3e68f4-->
- **SDE directa e inversa:** $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ se invierte mediante $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$.

<!--en:30d78ab6-->
- **ODE determinista de flujo de probabilidad:** $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ comparte todas las marginales $p_t(\mathbf{x})$.

<!--en:ea5f1305-->
- **Identidad clave:** Reescribir $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ convierte la difusión laplaciana en transporte determinista a lo largo del campo de score.

<!--en:09587a8c-->
::: {.slide title="Prerrequisitos y rutas de lectura del capítulo §{num:chap_mdl-dynamics}"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:dcabe51c-->
- **Prerrequisitos matemáticos:** Descomposiciones en valores propios y normas espectrales (§{chap_mdl-linear-algebra}), matrices jacobianas multivariables, divergencia e integración por partes (§{chap_mdl-calculus}), y esperanzas condicionales gaussianas (§{chap_mdl-probability-statistics}). No se requiere teoría de la medida.

<!--en:f4de0fea-->
- **Ruta de optimización y SSM (§{sec_mdl-odes-solvers}-§{num:sec_mdl-euler-runge-kutta}):** Cubre discretizaciones exactas con retención de orden cero para modelos de espacio de estados (Mamba/S4), crecimiento transitorio no normal con momentum y rigidez numérica en el descenso de gradiente.

<!--en:07b6eb34-->
- **Vía rápida hacia modelos de difusión y flujo:** Leer **§{sec_mdl-odes-solvers}-§{num:sec_mdl-euler-runge-kutta}** para flujos y solucionadores de Runge-Kutta, **§{sec_mdl-sdes}** para el lema de Itô y el núcleo de Ornstein-Uhlenbeck, **§{sec_mdl-fokker-planck-probability-flow}** para las SDE inversas en el tiempo y la ODE de flujo de probabilidad, y **§{sec_mdl-score-matching-diffusion-flow}-§{num:sec_mdl-flow-matching-transport}** para score matching y flow matching.

<!--en:6fc2ec71-->
- **Profundizaciones opcionales:** Se pueden omitir el método adjunto continuo (**§{sec_mdl-neural-odes-cnf}**) y la teoría de transporte óptimo de Wasserstein (**§{sec_mdl-flow-matching-transport}**) en una primera lectura orientada a la generación de imágenes.
