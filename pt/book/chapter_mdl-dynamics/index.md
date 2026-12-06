<!--en:25a68c1e-->
# Dinâmica: Equações Diferenciais e Fluxos Generativos

<!--en:5b5ca6dc-->
Uma rede residual soma uma pequena atualização à sua entrada em cada camada, a descida de gradiente empurra os pesos ladeira abaixo passo a passo, e um modelo de difusão transforma ruído em uma imagem ao longo de um campo vetorial aprendido. Os três discretizam equações diferenciais: regras que especificam a rapidez com que um estado muda. Duas perguntas práticas surgem de imediato: quão poucos passos um amostrador pode dar, e como podemos aprender a direção da velocidade ou do escore apenas a partir de imagens de exemplo?

<!--en:557aa4ba-->
Adicionar ruído gradualmente às imagens de treinamento responde à segunda pergunta pelo sentido inverso. Embora cada partícula ruidosa vagueie de modo imprevisível, a densidade da nuvem inteira evolui deterministicamente, e reverter essa evolução transforma ruído gaussiano de volta em dados. Os capítulos anteriores param antes desse maquinário: a retropropagação diferencia um grafo computacional fixo em vez da solução de uma EDO, a probabilidade estática não acompanha densidades em movimento, e incrementos brownianos de ordem $\sqrt{\Delta t}$ quebram a regra da cadeia ordinária.

<!--en:67dc6f1b-->
O capítulo se desenvolve em três etapas. Primeiro, EDOs determinísticas movem estados individuais de forma exata e numérica: o modo de decaimento mais rápido limita o tamanho de passo da descida de gradiente e de todo solucionador explícito de Runge–Kutta (:numref:`sec_mdl-euler-runge-kutta`), enquanto trajetórias de transporte mais retilíneas viabilizam geração em poucos passos (:numref:`sec_mdl-rectified-flow`). Pelo caminho, EDOs lineares forçadas produzem a recorrência dos modelos de espaço de estados (:numref:`subsec_mdl-ode-driven-linear`, :numref:`sec_ssm`), e redes residuais profundas (:numref:`sec_resnet`) dão lugar às EDOs neurais e aos fluxos normalizadores contínuos (:numref:`sec_mdl-neural-odes-cnf`). Segundo, o cálculo estocástico repara a regra da cadeia (:numref:`sec_mdl-sdes`) e acompanha as densidades das nuvens pela equação de Fokker–Planck, mostrando que a reversão temporal exige apenas o *escore* $\nabla \log p_t$ (:numref:`sec_mdl-fokker-planck-probability-flow`). Terceiro, a regressão por mínimos quadrados sobre pares ruidosos ou interpolados aprende diretamente o escore ou a velocidade marginal sem rótulos verdadeiros do campo (:numref:`sec_mdl-score-matching-diffusion-flow`, :numref:`sec_mdl-flow-matching-transport`).

<!--en:518ab661-->
Quem quiser ir direto ao :numref:`chap_diffusion` pode pular o método adjunto contínuo (:numref:`sec_mdl-adjoint-method`) e o transporte ótimo (:numref:`sec_mdl-ot-connection`) em uma primeira leitura. A maioria dos experimentos aqui testa amostradores em campos vetoriais de forma fechada para isolar com clareza os erros de discretização. Supomos decomposições espectrais (:numref:`sec_mdl-eigendecompositions`), jacobianas (:numref:`subsec_mdl-jacobian`) e condicionamento gaussiano, sem teoria da medida.

<!--en:5f1d3268-->
## Notação {.unnumbered}

<!--en:a2267486-->
A :numref:`tab_mdl-dyn-notation` lista os símbolos que reaparecem de uma seção para a outra. Cada seção retoma os que utiliza e define as letras que emprega apenas uma vez. Quando uma letra na tabela carrega dois significados, sua linha indica onde cada um vale.

<!--en:78248bb3-->
:Notação do capítulo de dinâmica.

<!--en:969fc472-->
| Símbolo | Significado | Primeiro uso |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | estado, sua derivada temporal | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | estado em $t=0$: o início de uma trajetória; em um processo de adição de ruído, um ponto de dados | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | campo vetorial de uma EDO; deriva de uma EDE | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$; $\Phi_{s\to t}$ | mapa de fluxo, $\Phi_t(\mathbf x_0)=\mathbf x(t)$; o mapeamento do estado no instante $s$ para o estado no instante $t$ | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | constante de Lipschitz de $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | tempo final (horizonte) | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | matriz de um campo linear $\dot{\mathbf x}=\mathbf A\mathbf x$; seus autovalores; matriz de autovetores, matriz diagonal de autovalores | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | um autovalor de $\mathbf A$ ou de uma jacobiana; nos amostradores em tempo reverso, o múltiplo $\lambda g$ da amplitude de ruído que eles injetam | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | matriz $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ da rotação $\dot{\mathbf x}=\mathbf K\mathbf x$ | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | jacobiana de $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | ponto fixo de um campo, $\mathbf f(\mathbf x^\star)=\mathbf 0$; em um fluxo de gradiente, um ponto crítico da perda | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$, $\mathbf B$ | uma entrada e sua matriz, em $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$, $t_n=nh$, $\mathbf x_n$ | tamanho do passo (escrito $\Delta t$ na :numref:`sec_mdl-sdes` e na :numref:`sec_mdl-fokker-planck-probability-flow`), grade temporal, estado em $t_n$ (exato ou iterado de um solucionador) | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | passo exato com a entrada mantida constante ao longo de $h$, $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$, $z=h\lambda$ | função de estabilidade de um solucionador | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | erro global $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$, $\eta$, $\mathbf H$ | perda, taxa de aprendizado, hessiana | :numref:`sec_mdl-odes-solvers`; :numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | número de passos até o tempo final: passos do solucionador $n=1,\ldots,N$ com $Nh=T$ (as duas primeiras seções também escrevem $n$ para esse número); na :numref:`sec_mdl-score-matching-diffusion-flow`, também os níveis de ruído $t=1,\ldots,N$ do DDPM | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | parâmetros da rede | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | estado adjunto | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | densidade do estado no instante $t$ | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | na :numref:`sec_mdl-neural-odes-cnf`, o vetor aleatório de sondagem do estimador de traço; da :numref:`sec_mdl-sdes` em diante, ruído gaussiano padrão, como em $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$, que a :numref:`sec_mdl-flow-matching-transport` também escreve $\mathbf x_1$, a extremidade do ruído | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$ ($X_t$ em uma dimensão) | estado de um processo estocástico no instante $t$, uma variável aleatória; $\mathbf x$ é um valor assumido por ela | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | movimento browniano | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$, $g(t)$; $\mathbf G$ | amplitude de ruído de uma EDE (seu coeficiente de difusão), constante ou variável no tempo; matriz de ruído | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | taxa do processo OU $dX=-\theta X\,dt+g\,dW$; no exemplo escalar da :numref:`sec_mdl-neural-odes-cnf`, o parâmetro de $\dot x=\theta x$ | :numref:`sec_mdl-neural-odes-cnf`; :numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$, $\sigma_t$ | fator da média e desvio padrão de $\mathbf X_t$ dado $\mathbf X_0$; $\sigma_t$ é o nível de ruído | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | uma função suave do estado: a função no lema de Itô e a função de teste por trás da equação de Fokker–Planck (em outros lugares, um ângulo) | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | um campo escalar suave, nos preliminares de cálculo vetorial | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | escore; escore aprendido | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | velocidade que transporta $p_t$ (velocidade do fluxo de probabilidade), sem relação com a entrada $\mathbf u(t)$; velocidade aprendida | :numref:`sec_mdl-fokker-planck-probability-flow`; :numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | corrente de probabilidade | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | relógio revertido | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$, $r_k(\mathbf x)$, $v_k$ | pesos da mistura, responsabilidades, variâncias das componentes | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | taxa da EDE preservadora de variância; cronograma de ruído do DDPM, aproximadamente $\beta(t)$ vezes o passo (escrito $\beta_k$ na :numref:`sec_mdl-sdes`), e seu produto acumulado $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$, que corresponde ao nosso $\alpha_t^2$ | :numref:`sec_mdl-sdes`; :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | coordenadas do DDIM: o ponto reescalonado $\mathbf x_t/\sqrt{\bar\alpha_t}$ e sua razão ruído-sinal $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$; $\gamma$ | peso do nível de ruído $t$ na perda; escala de orientação | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | acoplamento: uma lei conjunta de pares de dados e ruído, também chamada de pareamento | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$, $\mathbf I$ | unidade imaginária (em romano), matriz identidade | ao longo de todo o capítulo |

<!--en:109c4cb5-->
Dinâmica: Equações Diferenciais, Fluxos Estocásticos e Transporte<br>**EDOs e solucionadores · EDOs neurais · EDEs de Itô · EDP de Fokker–Planck · score matching · flow matching**

<!--en:525812b2-->
::: {.slide title="Por Que o Aprendizado Profundo Precisa de Dinâmica em Tempo Contínuo"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:739b4546-->
- **Arquiteturas e otimizadores como passos de Euler:** um bloco ResNet $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$ ($h=1$) e a descida de gradiente $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$ ($h=\eta$) são passos de Euler explícitos de uma EDO, limitados por $\eta < 2/\lambda_{\max}(\mathbf{H})$.

<!--en:d38a9c2d-->
- **Amostragem generativa revertendo o ruído:** adicionar impulsos brownianos ($\sim \sqrt{dt}$) suaviza $p_t(\mathbf{x})$ deterministicamente via EDP de Fokker–Planck, que pode ser revertida de $\mathcal{N}(\mathbf{0}, \mathbf{I})$ de volta para $p_{\text{data}}$.

<!--en:52e627fa-->
::: {.slide title="O Roteiro Matemático em Três Etapas do Capítulo §{num:chap_mdl-dynamics}"}

<!--en:c8dfc67f-->
[Arquitetura do Capítulo]{.kicker}

<!--en:6cc56c3f-->
- **Etapa 1 — EDOs e fluxos determinísticos (§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}):** unicidade de Picard–Lindelöf, exponencial matricial $e^{\mathbf{A}t}$, estabilidade de Runge–Kutta $R(h\lambda)$, EDO adjunta contínua e regra do traço de Liouville $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$.

<!--en:fd6d1ff6-->
- **Etapa 2 — cálculo estocástico e fluxo de densidades (§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}):** variação quadrática $(dW)^2 = dt$, lema de Itô, kernels gaussianos de OU, EDP de Fokker–Planck, EDE reversa de Anderson e a EDO de fluxo de probabilidade.

<!--en:6aa66c40-->
- **Etapa 3 — aprendendo campos generativos (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** score matching por remoção de ruído de Vincent, fórmula de Tweedie, DDPM/DDIM, flow matching condicional e reflow.

<!--en:23ef19e0-->
::: {.slide title="Benchmarks Concretos Recorrentes que Ancoram o Capítulo"}

<!--en:05adf916-->
[Fio Pedagógico]{.kicker}

<!--en:eee4fa07-->
- **EDOs lineares e rígidas:** sumidouro espiral plano ($\lambda = -0.5 \pm \mathrm{i}$) e decaimento rígido de dois modos ($\mathrm{diag}(-50, -1)$) testam $e^{\mathbf{A}t}$, ordem do RK4, adjuntos e tetos de passo explícito.

<!--en:0f0792e5-->
- **Benchmarks estocásticos e multimodais:** a EDE de Ornstein–Uhlenbeck ($dX = -\theta X\,dt + g\,dW$) e a mistura gaussiana bimodal testam kernels exatos de transição, escores, EDEs reversas e saltos do DDIM.

<!--en:83aba0c8-->
- **Benchmark de transporte 2D:** duas luas pareadas com $\mathcal{N}(\mathbf{0}, \mathbf{I})$ testam cruzamentos de segmentos, o piso $C$ do CFM e o endireitamento por reflow.

<!--en:3cbdd1b1-->
::: {.slide title="Equações Unificadoras: Partículas, Densidades e Reversão"}

<!--en:39418420-->
[Dicionário Central]{.kicker}

<!--en:9e3e68f4-->
- **EDEs direta e reversa:** $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ se reverte via $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$.

<!--en:30d78ab6-->
- **EDO determinística de fluxo de probabilidade:** $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ compartilha todas as marginais $p_t(\mathbf{x})$.

<!--en:ea5f1305-->
- **Identidade fundamental:** reescrever $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ converte difusão laplaciana em transporte determinístico ao longo do campo de escore.

<!--en:09587a8c-->
::: {.slide title="Pré-Requisitos e Roteiros de Leitura pelo Capítulo §{num:chap_mdl-dynamics}"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:dcabe51c-->
- **Pré-requisitos matemáticos:** decomposições espectrais e normas espectrais (§{chap_mdl-linear-algebra}), jacobianas multivariáveis, divergente e integração por partes (§{chap_mdl-calculus}), além de esperanças condicionais gaussianas (§{chap_mdl-probability-statistics}). Não é necessária teoria da medida.

<!--en:f4de0fea-->
- **Roteiro de otimização e SSMs (§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}):** cobre discretizações exatas por retenção de ordem zero para modelos em espaço de estados (Mamba/S4), crescimento transitório não normal em momentum e rigidez numérica na descida de gradiente.

<!--en:07b6eb34-->
- **Roteiro rápido para modelos de difusão e de fluxo:** leia a **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}** para fluxos e solucionadores de Runge–Kutta, a **§{sec_mdl-sdes}** para o lema de Itô e o kernel de Ornstein–Uhlenbeck, a **§{sec_mdl-fokker-planck-probability-flow}** para EDEs em tempo reverso e a EDO de fluxo de probabilidade, e a **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}** para score matching e flow matching.

<!--en:6fc2ec71-->
- **Aprofundamentos opcionais:** você pode pular o método adjunto contínuo (**§{sec_mdl-neural-odes-cnf}**) e a teoria de transporte ótimo de Wasserstein (**§{sec_mdl-flow-matching-transport}**) em uma primeira leitura voltada à geração de imagens.
