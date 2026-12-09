<!--en:16ebb42e-->
# Optimización

<!--en:38ad263e-->
Todas las redes neuronales de este libro se entrenan mediante el mismo bucle
básico: calcular el gradiente de la pérdida, dar un paso en la dirección
opuesta y repetir. En el :numref:`chap_optimization` vimos empíricamente qué
aportan el momentum, los tamaños de paso adaptativos y las programaciones de la
tasa de aprendizaje a ese bucle en redes reales, y quedaron tres preguntas
abiertas. ¿Por qué existe un techo estricto para la tasa de aprendizaje? ¿Por
qué un paso holgadamente por debajo de ese techo puede seguir avanzando con
extrema lentitud? ¿Y por qué el ruido del gradiente impide que un entrenamiento
se estabilice?

<!--en:8b34c7c6-->
La teoría de la optimización vincula cada pregunta con la geometría de la
función objetivo. La curvatura más pronunciada fija el mayor tamaño de paso
seguro; la razón entre la curvatura más pronunciada y la más plana determina el
número de iteraciones; y la convexidad decide si un punto estacionario es un
óptimo global. A lo largo de este capítulo volveremos al cuenco estrecho
$\tfrac12(x_1^2 + 1000\,x_2^2)$, que es mil veces más empinado en una dirección
que en la otra: un tamaño de paso seguro a lo largo de la pared empinada apenas
desplaza el iterado por el valle plano. Mientras que el
:numref:`chap_optimization` se centra en la práctica y la medición, este capítulo
aporta las demostraciones autocontenidas y la geometría subyacente.

<!--en:209bc91b-->
El capítulo se organiza en tres partes. En el régimen de gradientes exactos, la
:numref:`sec_mdl-gradient-based-optimization` demuestra el techo del tamaño de
paso y el número de iteraciones, y muestra cómo el momentum sustituye la razón
de curvaturas por su raíz cuadrada, mientras que la :numref:`sec_mdl-convexity`
establece cuándo los puntos estacionarios son mínimos globales; entre ambas, la
:numref:`sec_mdl-curvature-methods` aborda los métodos de Newton, cuasi-Newton
y de región de confianza que modelan activamente la curvatura. Al pasar a los
gradientes con ruido, la :numref:`sec_mdl-stochastic-gradient-methods` muestra
por qué el SGD con paso fijo se estanca en una pérdida mínima debida al ruido
proporcional al tamaño de paso, y la
:numref:`sec_mdl-adaptive-stochastic-methods` pone a prueba el escalado por
coordenada y AdamW frente al momentum de bola pesada. Por último, la
:numref:`sec_mdl-constrained-optimization-duality` y la
:numref:`sec_mdl-lagrangian-duality` desarrollan las condiciones KKT, las
proyecciones, los pasos proximales y la dualidad que sustenta los límites de
norma (:numref:`sec_weight_decay`), y la
:numref:`sec_mdl-numerical-stability-conditioning` analiza la precisión de
punto flotante, la cancelación y el condicionamiento (:numref:`sec_numerics`).

<!--en:a64aa2fc-->
Suponemos familiaridad con los gradientes y las hessianas
(:numref:`sec_mdl-multivariable_calculus`) y con las descomposiciones en
valores propios (:numref:`sec_mdl-eigendecompositions`). Dado que las pérdidas
de las redes profundas no son globalmente suaves ni convexas, los teoremas
sirven como modelos locales cuyos límites se señalan explícitamente en cada
sección; los métodos de punto interior y de división de operadores se repasan
en la :numref:`sec_mdl-optimization-further-reading`.

<!--en:5f1d3268-->
## Notación {.unnumbered}

<!--en:b82469ac-->
A lo largo de este capítulo seguimos las convenciones resumidas en la
:numref:`tab_mdl-opt-notation`. Cada sección vuelve a indicar los símbolos que
más utiliza, y la notación propia de una sola sección se introduce cuando
aparece por primera vez.

<!--en:a81b9720-->
:Símbolos del capítulo de optimización. Una estrella $\star$ indica un óptimo y un asterisco $*$ una conjugada convexa. Las matrices van en negrita.

<!--en:204b3fa2-->
| Símbolo | Significado |

<!--en:49e186c6-->
| $f$, $\ell(\mathbf{w})$ | función objetivo; pérdida de entrenamiento en función de los pesos |

<!--en:df138c29-->
| $\mathbf{x}^\star$, $f^\star$ | un minimizador y el valor mínimo |

<!--en:24179639-->
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}_k$ | gradiente, hessiana; el gradiente (o un gradiente estocástico) usado en el paso $k$ |

<!--en:c5aa368b-->
| $L$, $\mu$ | constantes de suavidad y de convexidad fuerte, $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |

<!--en:95d715eb-->
| $\kappa = L/\mu$; $\kappa(\mathbf{A})$ | número de condición del problema; de una matriz, $\sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$ |

<!--en:ed4d4734-->
| $\lambda_i$, $\lambda_{\max}(\mathbf{A})$ | valores propios de una hessiana o de la matriz $\mathbf{A}$ de una función cuadrática |

<!--en:e8b62e6e-->
| $\eta$, $\beta$ | tamaño de paso (tasa de aprendizaje); coeficiente de momentum |

<!--en:fea0fdff-->
| $k$, $t$ | índice de iteración; paso del optimizador en los métodos adaptativos |

<!--en:87b65958-->
| $\epsilon$ | exactitud objetivo; en Adam, la constante que mantiene finita una división |

<!--en:d63c6b79-->
| $n$, $d$, $\mathcal{B}$, $b$ | número de ejemplos; número de variables; un minilote y su tamaño |

<!--en:5aaef151-->
| $\boldsymbol{\Sigma}$ | covarianza de un gradiente por ejemplo |

<!--en:78ad6c38-->
| $\mathbf{m}_t$, $\mathbf{v}_t$; $\beta_1$, $\beta_2$ | estimaciones del primer y del segundo momento en Adam; sus tasas de decaimiento |

<!--en:d73d4dd2-->
| $\mathbf{P}$ | precondicionador: el paso es $-\eta\,\mathbf{P}^{-1}\mathbf{g}$ |

<!--en:4f3048e3-->
| $g_i$, $h_j$ | restricciones de desigualdad $g_i(\mathbf{x}) \le 0$; restricciones de igualdad $h_j(\mathbf{x}) = 0$ |

<!--en:ca9eefa8-->
| $\lambda$, $\nu$ | multiplicadores de las restricciones de desigualdad e igualdad; $\lambda$ también pondera el término de decaimiento $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |

<!--en:ff8754d1-->
| $\mathcal{L}$, $q$ | lagrangiano; función dual |

<!--en:4cce05c1-->
| $p^\star$, $d^\star$ | valores óptimos del problema primal y del problema dual |

<!--en:0578cae4-->
| $f^*$ | conjugada convexa de $f$ |

<!--en:a986ab6b-->
| $\Pi_C$, $\mathrm{prox}_\psi$ | proyección euclidiana sobre un conjunto $C$; operador proximal de $\psi$ |

<!--en:d6b729a4-->
| $u$, $\varepsilon_{\mathrm{mach}}$ | unidad de redondeo y épsilon de máquina de un formato de punto flotante, $u = \varepsilon_{\mathrm{mach}}/2$ |

<!--en:4901a14e-->
Matemáticas para el aprendizaje profundo: optimización<br>**suavidad · número de condición · momentum · curvatura · convexidad · ruido estocástico · precondicionamiento · dualidad · cálculo numérico**

<!--en:6c116032-->
::: {.slide title="Tres preguntas que deja abiertas todo bucle de entrenamiento"}

<!--en:e02fdbdc-->
[Motivación]{.kicker}

<!--en:5e9d67b7-->
- **¿Por qué existe un techo estricto del tamaño de paso?** Superar $2/L$ en la dirección más empinada sobrepasa la pared del valle y aumenta la pérdida.

<!--en:127c121a-->
- **¿Por qué los pasos seguros avanzan tan despacio?** Cuando las curvaturas difieren en un factor $\kappa = L/\mu$, la pared más empinada limita $\eta$ mientras la dirección más plana se estanca.

<!--en:35f258cb-->
- **¿Por qué el ruido de minilote se detiene por encima de $f^\star$?** El SGD con paso constante se estabiliza en una bola de ruido estacionaria con pérdida $\propto \eta\sigma^2/b$.

<!--en:ee854171-->
::: {.slide title="El benchmark de referencia: un valle mal condicionado"}

<!--en:311edefe-->
[Hilo conductor]{.kicker}

<!--en:1bc16447-->
Cada teorema se pone a prueba con $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ ($\mu = 1, L = 1000, \kappa = 1000$):

<!--en:278d6061-->
- **Escalado de primer orden:** El GD con paso fijo requiere $6{,}908$ pasos ($O(\kappa)$), mientras que el momentum de bola pesada y el de Nesterov requieren $315$-$508$ pasos ($O(\sqrt{\kappa})$).

<!--en:c7a78c17-->
- **Precondicionamiento frente a rotación:** El método de Newton exacto termina en $1$ paso. Adam alineado alcanza $f < 10^{-8}$ en $22$-$48$ pasos, una prueba en la que GD requiere $6{,}160$ pasos, pero una rotación de $45^\circ$ rompe el escalado diagonal.

<!--en:09955639-->
- **Pérdida mínima debida al ruido estocástico:** El SGD con paso constante ($\eta = 10^{-3}, \sigma^2 = 1$) se estanca en una pérdida de $7.5 \times 10^{-4}$.

<!--en:df538ea7-->
::: {.slide title="Estructura del capítulo §{num:chap_mdl-optimization}: tres partes fundamentales"}

<!--en:99e0030a-->
[Recorrido del capítulo]{.kicker}

<!--en:e26d048f-->
- **Parte I: gradientes exactos y geometría (§§{sec_mdl-gradient-based-optimization}-§{num:sec_mdl-convexity}):** Lema de descenso con $L$-suavidad, ley del momentum $\kappa$ frente a $\sqrt{\kappa}$, Newton, BFGS, regiones de confianza y garantías de convexidad.

<!--en:f19071c4-->
- **Parte II: métodos estocásticos y adaptativos (§§{sec_mdl-stochastic-gradient-methods}-§{num:sec_mdl-adaptive-stochastic-methods}):** Ley de varianza $1/b$, pérdidas mínimas estacionarias debidas al ruido, programaciones de Robbins-Monro, AdamW y precondicionamiento matricial (K-FAC, Muon).

<!--en:d86b44fa-->
- **Parte III: restricciones, dualidad y cálculo numérico (§§{sec_mdl-constrained-optimization-duality}-§{num:sec_mdl-numerical-stability-conditioning}):** Condiciones KKT, proyecciones, ISTA proximal, dualidad de Fenchel y condicionamiento en punto flotante.

<!--en:8a49cc84-->
::: {.slide title="Magnitudes matemáticas principales y notación"}

<!--en:edb10563-->
[Referencia de notación]{.kicker}

<!--en:77ffc341-->
- **Curvatura y condicionamiento:**
  - $L$, $\mu$: cota superior de suavidad y cota inferior de convexidad fuerte, $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$.
  - $\kappa = L/\mu$: número de condición del problema; para una matriz $\mathbf{A}$, $\kappa(\mathbf{A}) = \sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$.
  - $\mathbf{P}$: matriz precondicionadora que cambia la escala del paso a $-\eta \mathbf{P}^{-1}\mathbf{g}_k$.

<!--en:931f118c-->
- **Estado estocástico y adaptativo:**
  - $\boldsymbol{\Sigma}$, $b$: covarianza del gradiente por ejemplo y tamaño de minilote (potencia del ruido $\operatorname{tr}\boldsymbol{\Sigma}/b$).
  - $\mathbf{m}_t, \mathbf{v}_t$: medias móviles del primer y del segundo momento con factores de decaimiento $\beta_1, \beta_2$.

<!--en:982b93c9-->
- **Restricciones, dualidad y operadores:**
  - $g_i(\mathbf{x}) \le 0$, $h_j(\mathbf{x}) = 0$: restricciones de desigualdad y de igualdad con multiplicadores $\lambda_i \ge 0$ y $\nu_j$.
  - $\mathcal{L}$, $q$, $p^\star$, $d^\star$: lagrangiano, función dual, óptimo primal y óptimo dual ($d^\star \le p^\star$).
  - $f^*$, $\Pi_C$, $\mathrm{prox}_\psi$: conjugada convexa, proyección euclidiana sobre $C$ y operador proximal.

<!--en:bbf53d98-->
- **Precisión de punto flotante:**
  - $\varepsilon_{\mathrm{mach}} = 2^{-p}$, $u = 2^{-p-1}$: épsilon de máquina y unidad de redondeo para $p$ bits de mantisa.

<!--en:15d021a2-->
::: {.slide title="Cómo recorrer este capítulo"}

<!--en:123f19cf-->
[Guía de estudio]{.kicker}

<!--en:b0bf7ff5-->
- **Núcleo esencial (§{sec_mdl-gradient-based-optimization} y §{sec_mdl-convexity}):** Empezar aquí por el techo de paso $2/L$, la aceleración $\sqrt{\kappa}$ del momentum, las cotas inferiores tangentes, la desigualdad de Jensen y las tasas de convergencia globales.

<!--en:cd160025-->
- **Herramientas clave del aprendizaje profundo (§{sec_mdl-stochastic-gradient-methods} y §{sec_mdl-adaptive-stochastic-methods}):** Leer a continuación las pérdidas mínimas debidas al ruido en el SGD, las programaciones cosenoidal y WSD, la invariancia de escala de Adam, AdamW desacoplado y Muon.

<!--en:a87c8e25-->
- **Profundizaciones a demanda (§{sec_mdl-curvature-methods}, §§{sec_mdl-constrained-optimization-duality}-§{num:sec_mdl-numerical-stability-conditioning}):** Consultar para L-BFGS y regiones de confianza, KKT, proyecciones e ISTA, dualidad de Fenchel y estabilidad numérica de `bf16`.
