<!--en:16ebb42e-->
# Otimização

<!--en:38ad263e-->
Toda rede neural neste livro é treinada pelo mesmo laço básico: calcular o gradiente da perda, dar um passo na direção oposta e repetir. No :numref:`chap_optimization`, vimos empiricamente o que momento, tamanhos de passo adaptativos e cronogramas de taxa de aprendizado fazem por esse laço em redes reais, deixando três perguntas em aberto. Por que existe um teto rígido para a taxa de aprendizado? Por que um passo seguramente abaixo desse teto ainda pode avançar de forma penosamente lenta? E por que o ruído do gradiente impede uma execução de treinamento de estabilizar?

<!--en:8b34c7c6-->
A teoria da otimização vincula cada pergunta à geometria da função objetivo. A curvatura mais íngreme define o maior tamanho de passo seguro; a razão entre a curvatura mais íngreme e a mais plana define a contagem de iterações; e a convexidade decide se um ponto estacionário é globalmente ótimo. Ao longo deste capítulo, retornamos ao vale estreito $\tfrac12(x_1^2 + 1000\,x_2^2)$, que é mil vezes mais íngreme em uma direção do que na outra: um tamanho de passo que permanece seguro ao longo da parede íngreme mal move o iterado ao longo do vale plano. Enquanto o :numref:`chap_optimization` concentra-se na prática e na medição, este capítulo fornece as demonstrações autocontidas e a geometria subjacente.

<!--en:209bc91b-->
O capítulo desenvolve-se em três partes. Sob gradientes exatos, a :numref:`sec_mdl-gradient-based-optimization` demonstra o teto do tamanho de passo e a contagem de iterações e mostra como o momento substitui a razão de curvaturas por sua raiz quadrada, enquanto a :numref:`sec_mdl-convexity` estabelece quando pontos estacionários são mínimos globais; entre elas, a :numref:`sec_mdl-curvature-methods` aborda métodos de Newton, quase-Newton e de região de confiança que modelam ativamente a curvatura. Passando a gradientes ruidosos, a :numref:`sec_mdl-stochastic-gradient-methods` mostra por que o SGD com passo fixo estagna em um piso de ruído proporcional ao tamanho de passo, e a :numref:`sec_mdl-adaptive-stochastic-methods` testa o reescalonamento por coordenada e o AdamW frente ao momento da bola pesada. Por fim, a :numref:`sec_mdl-constrained-optimization-duality` e a :numref:`sec_mdl-lagrangian-duality` desenvolvem condições KKT, projeções, passos proximais e dualidade por trás de orçamentos de norma (na :numref:`sec_weight_decay`), e a :numref:`sec_mdl-numerical-stability-conditioning` analisa precisão de ponto flutuante, cancelamento e condicionamento (na :numref:`sec_numerics`).

<!--en:a64aa2fc-->
Supomos familiaridade com gradientes e hessianas (na :numref:`sec_mdl-multivariable_calculus`) e autodecomposições (na :numref:`sec_mdl-eigendecompositions`). Como perdas de redes profundas não são globalmente suaves nem convexas, nossos teoremas servem como modelos locais cujos limites cada seção assinala explicitamente; métodos de pontos interiores e de divisão de operadores são revisados na :numref:`sec_mdl-optimization-further-reading`.

<!--en:5f1d3268-->
## Notação {.unnumbered}

<!--en:b82469ac-->
Ao longo deste capítulo, seguimos as convenções resumidas na :numref:`tab_mdl-opt-notation`. Cada seção reapresenta os símbolos que mais utiliza, e a notação específica de uma única seção é introduzida onde aparece pela primeira vez.

<!--en:a81b9720-->
:Símbolos do capítulo de otimização. Uma estrela $\star$ marca um ótimo e um asterisco $*$ marca uma conjugada convexa. Matrizes estão em negrito.

<!--en:204b3fa2-->
| Símbolo | Significado |

<!--en:49e186c6-->
| $f$, $\ell(\mathbf{w})$ | função objetivo; perda de treinamento em função dos pesos |

<!--en:df138c29-->
| $\mathbf{x}^\star$, $f^\star$ | um minimizador e o valor mínimo |

<!--en:24179639-->
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}_k$ | gradiente, hessiana; o gradiente (ou um gradiente estocástico) usado no passo $k$ |

<!--en:c5aa368b-->
| $L$, $\mu$ | constantes de suavidade e de convexidade forte, $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |

<!--en:95d715eb-->
| $\kappa = L/\mu$; $\kappa(\mathbf{A})$ | número de condicionamento do problema; de uma matriz, $\sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$ |

<!--en:ed4d4734-->
| $\lambda_i$, $\lambda_{\max}(\mathbf{A})$ | autovalores de uma hessiana ou da matriz $\mathbf{A}$ de uma quadrática |

<!--en:e8b62e6e-->
| $\eta$, $\beta$ | tamanho de passo (taxa de aprendizado); coeficiente de momento |

<!--en:fea0fdff-->
| $k$, $t$ | índice de iteração; passo do otimizador nos métodos adaptativos |

<!--en:87b65958-->
| $\epsilon$ | precisão-alvo; no Adam, a constante que mantém a divisão finita |

<!--en:d63c6b79-->
| $n$, $d$, $\mathcal{B}$, $b$ | número de exemplos; número de variáveis; um minilote e seu tamanho |

<!--en:5aaef151-->
| $\boldsymbol{\Sigma}$ | covariância de um gradiente por exemplo |

<!--en:78ad6c38-->
| $\mathbf{m}_t$, $\mathbf{v}_t$; $\beta_1$, $\beta_2$ | estimativas de primeiro e segundo momentos do Adam; suas taxas de decaimento |

<!--en:d73d4dd2-->
| $\mathbf{P}$ | precondicionador: o passo é $-\eta\,\mathbf{P}^{-1}\mathbf{g}$ |

<!--en:4f3048e3-->
| $g_i$, $h_j$ | restrições de desigualdade $g_i(\mathbf{x}) \le 0$; restrições de igualdade $h_j(\mathbf{x}) = 0$ |

<!--en:ca9eefa8-->
| $\lambda$, $\nu$ | multiplicadores das restrições de desigualdade e de igualdade; $\lambda$ também pondera o termo de decaimento $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |

<!--en:ff8754d1-->
| $\mathcal{L}$, $q$ | lagrangiano; função dual |

<!--en:4cce05c1-->
| $p^\star$, $d^\star$ | valores ótimos do problema primal e do problema dual |

<!--en:0578cae4-->
| $f^*$ | conjugada convexa de $f$ |

<!--en:a986ab6b-->
| $\Pi_C$, $\mathrm{prox}_\psi$ | projeção euclidiana sobre um conjunto $C$; operador proximal de $\psi$ |

<!--en:d6b729a4-->
| $u$, $\varepsilon_{\mathrm{mach}}$ | arredondamento unitário e épsilon de máquina de um formato de ponto flutuante, $u = \varepsilon_{\mathrm{mach}}/2$ |

<!--en:4901a14e-->
Matemática para Aprendizado Profundo: Otimização<br>**suavidade · número de condicionamento · momento · curvatura · convexidade · ruído estocástico · precondicionamento · dualidade · análise numérica**

<!--en:6c116032-->
::: {.slide title="Três Perguntas Que Todo Laço de Treinamento Deixa em Aberto"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:5e9d67b7-->
- **Por que há um teto rígido para o tamanho de passo?** Passar de $2/L$ na direção mais íngreme ultrapassa a parede do vale e aumenta a perda.

<!--en:127c121a-->
- **Por que passos seguros se arrastam?** Quando as curvaturas diferem por $\kappa = L/\mu$, a parede mais íngreme limita $\eta$ enquanto a direção mais plana estagna.

<!--en:35f258cb-->
- **Por que o ruído do minilote para acima de $f^\star$?** O SGD com passo constante estabiliza-se em uma bola estacionária de ruído com perda $\propto \eta\sigma^2/b$.

<!--en:ee854171-->
::: {.slide title="O Benchmark Recorrente: Um Vale Mal Condicionado"}

<!--en:311edefe-->
[Fio Condutor]{.kicker}

<!--en:1bc16447-->
Testamos cada teorema em $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ ($\mu = 1, L = 1000, \kappa = 1000$):

<!--en:278d6061-->
- **Escala de primeira ordem:** a GD com passo fixo leva $6{,}908$ passos ($O(\kappa)$), enquanto o momento de bola pesada e de Nesterov leva $315$–$508$ passos ($O(\sqrt{\kappa})$).

<!--en:c7a78c17-->
- **Precondicionamento vs. rotação:** o método de Newton exato termina em $1$ passo. O Adam alinhado atinge $f < 10^{-8}$ em $22$–$48$ passos, um teste que leva $6{,}160$ passos na GD, mas uma rotação de $45^\circ$ quebra o reescalonamento diagonal.

<!--en:09955639-->
- **Piso de ruído estocástico:** o SGD com passo constante ($\eta = 10^{-3}, \sigma^2 = 1$) estagna na perda $7.5 \times 10^{-4}$.

<!--en:df538ea7-->
::: {.slide title="Arquitetura do Capítulo §{num:chap_mdl-optimization}: Três Partes Centrais"}

<!--en:99e0030a-->
[Roteiro do Capítulo]{.kicker}

<!--en:e26d048f-->
- **Parte I: gradientes exatos e geometria (§§{sec_mdl-gradient-based-optimization}–§{num:sec_mdl-convexity}):** lema de descida sob $L$-suavidade, lei de momento $\kappa$ vs. $\sqrt{\kappa}$, Newton/BFGS/regiões de confiança e garantias de convexidade.

<!--en:f19071c4-->
- **Parte II: métodos estocásticos e adaptativos (§§{sec_mdl-stochastic-gradient-methods}–§{num:sec_mdl-adaptive-stochastic-methods}):** lei de variância $1/b$, pisos estacionários de ruído, cronogramas de Robbins–Monro, AdamW e precondicionamento matricial (K-FAC, Muon).

<!--en:d86b44fa-->
- **Parte III: restrições, dualidade e análise numérica (§§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}):** condições KKT, projeções, ISTA proximal, dualidade de Fenchel e condicionamento em ponto flutuante.

<!--en:8a49cc84-->
::: {.slide title="Quantidades Matemáticas Centrais e Notação"}

<!--en:edb10563-->
[Referência de Notação]{.kicker}

<!--en:77ffc341-->
- **Curvatura e condicionamento:**
  - $L$, $\mu$: teto de suavidade e piso de convexidade forte, $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$.
  - $\kappa = L/\mu$: número de condicionamento do problema; para uma matriz $\mathbf{A}$, $\kappa(\mathbf{A}) = \sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$.
  - $\mathbf{P}$: matriz precondicionadora que reescalona o passo para $-\eta \mathbf{P}^{-1}\mathbf{g}_k$.

<!--en:931f118c-->
- **Estado estocástico e adaptativo:**
  - $\boldsymbol{\Sigma}$, $b$: covariância do gradiente por exemplo e tamanho do minilote (potência de ruído $\operatorname{tr}\boldsymbol{\Sigma}/b$).
  - $\mathbf{m}_t, \mathbf{v}_t$: médias móveis de primeiro e segundo momentos com fatores de decaimento $\beta_1, \beta_2$.

<!--en:982b93c9-->
- **Restrições, dualidade e operadores:**
  - $g_i(\mathbf{x}) \le 0$, $h_j(\mathbf{x}) = 0$: restrições de desigualdade e de igualdade com multiplicadores $\lambda_i \ge 0$ e $\nu_j$.
  - $\mathcal{L}$, $q$, $p^\star$, $d^\star$: lagrangiano, função dual, ótimo primal e ótimo dual ($d^\star \le p^\star$).
  - $f^*$, $\Pi_C$, $\mathrm{prox}_\psi$: conjugada convexa, projeção euclidiana sobre $C$ e operador proximal.

<!--en:bbf53d98-->
- **Precisão de ponto flutuante:**
  - $\varepsilon_{\mathrm{mach}} = 2^{-p}$, $u = 2^{-p-1}$: épsilon de máquina e arredondamento unitário para $p$ bits de mantissa.

<!--en:15d021a2-->
::: {.slide title="Como Navegar por Este Capítulo"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:b0bf7ff5-->
- **Núcleo essencial (§{sec_mdl-gradient-based-optimization} e §{sec_mdl-convexity}):** comece aqui para o teto de passo $2/L$, aceleração $\sqrt{\kappa}$ com momento, cotas inferiores tangentes, desigualdade de Jensen e taxas globais de convergência.

<!--en:cd160025-->
- **Pilares do aprendizado profundo (§{sec_mdl-stochastic-gradient-methods} e §{sec_mdl-adaptive-stochastic-methods}):** leia em seguida para pisos de ruído do SGD, cronogramas cosseno/WSD, invariância de escala do Adam, AdamW desacoplado e Muon.

<!--en:a87c8e25-->
- **Aprofundamentos sob demanda (§{sec_mdl-curvature-methods}, §§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}):** consulte para L-BFGS/regiões de confiança, KKT/projeções/ISTA, dualidade de Fenchel e estabilidade numérica em `bf16`.
