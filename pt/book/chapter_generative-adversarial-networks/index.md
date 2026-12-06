<!--en:4c69064d-->
# Redes Adversárias Generativas

<!--en:ff27bff3-->
Suponha que sorteemos um vetor aleatório de 100 dimensões $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ e o passemos por uma rede neural $G(\mathbf{z})$ para gerar uma imagem. Escrever uma rede geradora desse tipo leva apenas poucas linhas de código; treiná-la é o verdadeiro desafio. Ao contrário de classificadores ou modelos de linguagem autorregressivos, que maximizam a log-verossimilhança de rótulos ou tokens observados, um gerador direto define uma distribuição implícita sobre imagens sem uma densidade explícita $q(\mathbf{x})$ para maximizar. Como podemos treinar um modelo generativo quando sabemos amostrar dele, mas não conseguimos avaliar sua verossimilhança?

<!--en:9cc971e5-->
Já vimos como um classificador pode comparar duas distribuições apenas a partir de amostras. Ao corrigir a mudança de covariáveis na :numref:`subsec_covariate-shift-correction`, treinamos um classificador binário para distinguir entradas de treinamento de entradas de teste, e seu logit ótimo recuperou o logaritmo da razão de densidades entre as duas distribuições. :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` transformaram essa comparação de duas amostras em um princípio de treinamento generativo: em uma *rede adversária generativa* (GAN), um *discriminador* (ou *crítico*) $D$ é treinado para distinguir dados reais de amostras geradas, enquanto o *gerador* $G$ é treinado para produzir amostras que o discriminador não consiga diferenciar dos dados reais. Por meio dos gradientes do discriminador, o gerador aprende onde suas amostras estão sobre- ou sub-representadas em relação à distribuição dos dados, sem que nenhuma das duas densidades jamais precise ser escrita explicitamente.

<!--en:3a0ca300-->
Embora os modelos de difusão e de flow matching (:numref:`chap_diffusion`) tenham em grande parte substituído GANs isoladas na síntese de imagens de propósito geral, objetivos adversários continuam sendo um componente central dos sistemas generativos modernos, treinando os autoencoders latentes por trás dos modelos de difusão latente, vocoders neurais de áudio e geradores de um passo destilados de professores de difusão de múltiplos passos.

<!--en:97299268-->
Este capítulo desenvolve a modelagem adversária em três etapas. Começamos com objetivos e divergências: a :numref:`sec_basic_gan` deduz o discriminador ótimo de perda logarítmica, sua divergência de Jensen–Shannon e a perda não saturante do gerador; a :numref:`sec_gan_objectives` generaliza esse arcabouço para $f$-divergências e métricas integrais de probabilidade (discrepância média máxima e distância de Wasserstein-1); e a :numref:`sec_gan_relativistic` introduz críticos pareados relativísticos (RpGAN) baseados no ranqueamento de Bradley–Terry. Em seguida, a :numref:`sec_gan_convergence` estuda a dinâmica de treinamento minimax na Dirac-GAN, mostrando por que atualizações sem regularização giram ou espiralam para fora e como penalidades de gradiente centradas em zero ($R_1$ e $R_2$) estabilizam a receita R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`. Por fim, a :numref:`sec_dcgan` e a :numref:`sec_gan_conditional` escalam arquiteturas convolucionais e condicionadas por projeção para a síntese de imagens ao lado de métricas de avaliação no espaço de características (FID, KID e precisão e revocação $k$-NN), enquanto a :numref:`sec_gan_beyond` explica como críticos adversários evitam o borramento pela média condicional na destilação de difusão, em tokenizadores de imagens e em vocoders de fala.

<!--en:5f1d3268-->
## Notação {.unnumbered}

<!--en:12d973c1-->
A :numref:`tab_gan_notation` resume a notação usada ao longo deste capítulo. Divergências e entropias são medidas em nats e seguem o :numref:`chap_mdl-information-theory`: $D_{\textrm{KL}}$ denota a divergência de Kullback–Leibler, $\mathrm{JS}$ a divergência de Jensen–Shannon, $H$ a entropia diferencial ou discreta e $H_b(t)$ a entropia binária de uma distribuição de Bernoulli com parâmetro $t$.

<!--en:bdf56af1-->
:Notação usada neste capítulo.

<!--en:e31ebed0-->
| símbolo | significado | primeiro uso | alternativa comum |

<!--en:800c3ddf-->
| $p$, $q$, $m = \tfrac12(p + q)$ | densidades dos dados, do gerador e da mistura balanceada | :numref:`sec_basic_gan` | $p_{\textrm{data}}$, $p_g$ |

<!--en:3f5823cd-->
| $x \sim p$, $x' \sim q$; $y \in \{0, 1\}$ | amostra real, amostra gerada e rótulo de origem ($1$ = real) | :numref:`sec_basic_gan` | |

<!--en:a1a1f280-->
| $z \in \mathbb{R}^{d_z}$, $G$ | vetor latente e rede geradora ($x' = G(z)$) | :numref:`sec_basic_gan` | |

<!--en:86426113-->
| $D$; $V(D)$ | logit de realismo do crítico/discriminador; função valor minimax | :numref:`sec_basic_gan` | |

<!--en:4ad45273-->
| $\rho = p/q$, $\lambda = \log(p/q)$ | razão de densidades e logaritmo da razão de densidades | :numref:`sec_basic_gan` | |

<!--en:b3a5ee6c-->
| $w_{\textrm{sat}}$, $w_{\textrm{ns}}$, $w_{\textrm{Rp}}$ | pesos do gradiente do gerador por amostra (saturante, não saturante, relativístico) | :numref:`sec_basic_gan`, :numref:`sec_gan_relativistic` | |

<!--en:36ed181b-->
| $\eta = p/(p + q)$ | probabilidade a posteriori de classe de Bayes $P(y = 1 \mid x)$ | :numref:`sec_gan_objectives` | |

<!--en:6dccf4fe-->
| $\ell$, $L(\eta)$, $\Delta_\ell(p, q)$ | função de retorno de margem, risco de Bayes condicional e lacuna do risco de Bayes | :numref:`sec_gan_objectives` | |

<!--en:c0a0882c-->
| $D_f(p \,\|\, q)$; $k(x, x')$ | $f$-divergência com função convexa $f$; kernel definido positivo | :numref:`sec_gan_objectives` | |

<!--en:a28ded29-->
| $\Phi(D)$, $d_{\mathrm{Rp}}(p, q)$ | objetivo de pareamento relativístico e divergência de pareamento | :numref:`sec_gan_relativistic` | |

<!--en:c7f6845e-->
| $R_1$, $R_2$; $\gamma$ | penalidades de gradiente centradas em zero em amostras reais e geradas; peso da penalidade | :numref:`sec_gan_convergence` | |

<!--en:27a93164-->
| $c$, $e_c$, $\phi(x)$ | variável de condicionamento, embedding da condição e representação de características | :numref:`sec_dcgan`, :numref:`sec_gan_conditional` | |

<!--en:61f230be-->
Redes Adversárias Generativas<br>**estimação implícita de densidade · jogos minimax de duas amostras · $f$-divergências e IPMs · dinâmica rotacional e penalidades de gradiente · geração condicional e críticos perceptuais**

<!--en:84462dec-->
::: {.slide title="Treinando Geradores Implícitos Sem Verossimilhança"}

<!--en:86e68ef5-->
[Problema Central]{.kicker}

<!--en:42ff4ccf-->
Um **gerador implícito** sorteia um vetor latente $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_z})$ ($d_z = 100$) e produz uma imagem $\mathbf{x}' = G(\mathbf{z}) \in \mathbb{R}^{d_x}$ em uma única passagem direta — definindo um procedimento de amostragem sem uma densidade tratável $q(\mathbf{x})$ para maximizar:

<!--en:65e2309c-->
- **Suporte em variedade de baixa dimensão:** mapear $100$ coordenadas latentes em $784$ (Fashion-MNIST) ou $12{,}288$ ($64 \times 64$ RGB) pixels concentra as amostras geradas em uma superfície fina sem densidade de Lebesgue.

<!--en:885abde9-->
- **Por que a verossimilhança engana (Theis et al., 2016):** misturar a densidade verdadeira com $99\%$ de ruído, $\tilde{p} = 0.01\,p_{\textrm{data}} + 0.99\,p_{\textrm{noise}}$, satisfaz $\log \tilde{p}(\mathbf{x}) \ge \log p_{\textrm{data}}(\mathbf{x}) - \log 100$ — a menos de $4.6$ nats do modelo ótimo (em milhares de nats em imagens) enquanto emite $99\%$ de puro ruído.

<!--en:c68320d4-->
- **Ideia central:** substituir a avaliação de verossimilhança por um **crítico de duas amostras** aprendido $D$ que inspeciona diretamente as amostras geradas.

<!--en:94639566-->
::: {.slide title="Classificação de Duas Amostras como Estimação da Razão de Densidades"}

<!--en:fa562a5e-->
[O Mecanismo Central]{.kicker}

<!--en:7d022792-->
Goodfellow et al. (2014) converteram a classificação binária de duas amostras em um princípio de treinamento generativo opondo um **gerador** $G$ a um **discriminador (crítico)** $D$:

<!--en:f1fa3993-->
- **Jogo balanceado de duas amostras:** rotule sorteios reais $x \sim p$ com $y = 1$ e sorteios gerados $x' = G(z) \sim q$ com $y = 0$, cada um com probabilidade a priori $\frac{1}{2}$.

<!--en:798e5da2-->
- **O crítico ótimo recupera o logaritmo da razão de densidades:** minimizar a perda logarítmica binária produz a probabilidade a posteriori de Bayes $\sigma(D^\star(x)) = \frac{p(x)}{p(x) + q(x)}$, de modo que o logit ótimo é:
  $$D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$

<!--en:88707ffb-->
- **Gradientes sem densidades:** retropropagar através de $D$ empurra as amostras geradas $x' = G(z)$ ladeira acima ao longo de $\nabla_x D(x')$, movendo massa de probabilidade de regiões sobre-representadas ($q > p \implies D^\star < 0$) para regiões sub-representadas ($p > q \implies D^\star > 0$).

<!--en:c2d36363-->
::: {.slide title="Três Eixos de Projeto de Todo Jogo Adversário"}

<!--en:69ffac88-->
[Arcabouço Unificador]{.kicker}

<!--en:657ede69-->
- **Por que o minimax clássico satura:** quando as amostras geradas não alcançam o suporte dos dados, $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ achata-se em $\mathrm{JS}(p, q) = \log 2 \approx 0.6931$ nats com desvanecimento do gradiente.

<!--en:5dfbaa42-->
- **Três modificações ortogonais:** todo objetivo de GAN altera o que o crítico estima ($D^\star(\lambda)$ vs. testemunha $T$), como as amostras são pontuadas (amostra única vs. pares de Bradley–Terry) ou como os gradientes do crítico são regularizados ($R_1 + R_2$).

<!--en:90fe55c9-->
- **Receita modernizada da R3GAN (Huang et al., 2024):** combina ranqueamento pareado (`RpGAN`) com penalidades centradas em zero $R_1 + R_2$ para amortecer a dinâmica rotacional sem BatchNorm.

<!--en:adf10ab6-->
::: {.slide title="Roteiro do Capítulo §{num:chap_gans}: Teoria, Dinâmica e Sistemas"}

<!--en:88710d83-->
[Roteiro Arquitetural e Matemático]{.kicker}

<!--en:f8aad7b5-->
- **Parte I: objetivos e divergências (§§{sec_basic_gan}–§{num:sec_gan_relativistic}):** da estimação da razão de densidades por perda logarítmica ($D^\star = \log(p/q)$) e pesos não saturantes ($2\,D_{\textrm{KL}}(m \,\|\, p)$) até $f$-divergências, IPMs ($W_1$, MMD) e pareamento relativístico ($d_{\mathrm{Rp}}$).

<!--en:5d265cc3-->
- **Parte II: dinâmica e convergência (§{sec_gan_convergence}):** por que passos minimax sem penalidade orbitam ou espiralam para fora na Dirac-GAN, e como penalidades centradas em zero $R_1 + R_2$ deslocam os autovalores da jacobiana para o semiplano esquerdo aberto.

<!--en:03c5e235-->
- **Parte III: imagens, condicionamento e aplicações (§§{sec_dcgan}–§{num:sec_gan_beyond}):** DCGAN vs. backbones sem normalização, FID/KID e precisão/revocação $K$-NN, críticos de projeção e destilação de difusão (ADD/DMD2).

<!--en:72b72fbb-->
::: {.slide title="Benchmarks Práticos e Guia de Estudo"}

<!--en:05adf916-->
[Fio Pedagógico]{.kicker}

<!--en:2d86ef20-->
- **Gaussianas 2D e misturas com densidade exata (§{sec_basic_gan}–§{num:sec_gan_relativistic}):** compare os logits do crítico com $\lambda(x) = \log(p(x)/q(x))$ analítico e meça o ajuste do gerador em nats exatos de $D_{\textrm{KL}}(q \,\|\, p)$ e $\mathrm{JS}(p, q)$.

<!--en:ea8a9616-->
- **Grade $5 \times 5$ de 25 gaussianas (§{sec_gan_convergence}):** isole se é o ranqueamento pareado ou as penalidades de gradiente $R_1 + R_2$ que eliminam a perda de modas.

<!--en:4e8f8ee1-->
- **Síntese de imagens e condicional (§{sec_basic_gan}, §{sec_dcgan}–§{num:sec_gan_conditional}):** Fashion-MNIST ($28 \times 28$), sprites de Pokémon ($64 \times 64$) e CIFAR-10 de 10 classes ($32 \times 32$).

<!--en:9c0b1285-->
- **Regressão bimodal e destilação (§{sec_gan_beyond}):** benchmark de duas bandas $x = c \pm 1 + 0.05\,\xi$ com um professor exato de remoção de ruído em forma fechada.

<!--en:e9d832ba-->
::: {.slide title="Teste de Conceitos: Navegando pelas Formulações Adversárias"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:d36a1bfa-->
Teste sua intuição em três cenários fundamentais da visão geral do capítulo:

<!--en:ba1c76c2-->
1. **Interpretando o logit de um crítico ótimo:** um crítico ótimo de perda logarítmica retorna $D^\star(x_1) = 1.2$ no ponto $x_1$ e $D^\star(x_2) = -2.0$ no ponto $x_2$. Qual é a razão de densidades $p(x)/q(x)$ em cada ponto, e perto de qual ponto o gerador deve reduzir sua densidade de amostras?

<!--en:97370dc0-->
2. **Diagnosticando três modos de falha:** durante o treinamento, você observa: (a) as amostras geradas ficam longe dos dados e os gradientes do gerador são quase nulos; (b) ambas as perdas pairam perto do equilíbrio enquanto as amostras geradas orbitam em ciclo; (c) solicitar um *“pássaro”* retorna sempre exatamente o mesmo pássaro canônico. Qual mecanismo do capítulo trata cada sintoma?

<!--en:557b98b6-->
**Respostas:**

<!--en:0ece88d0-->
1. Como $D^\star(x) = \log(p(x)/q(x))$, tem-se $p(x_1)/q(x_1) = e^{1.2} \approx \mathbf{3.32}$ (os dados reais são $3.3\times$ mais densos) e $p(x_2)/q(x_2) = e^{-2.0} \approx \mathbf{0.135}$ (o gerador está $\approx 7.4\times$ denso demais). O gerador deve mover massa de probabilidade para longe de **$x_2$** e em direção a **$x_1$**.

<!--en:11e01bae-->
2. **(a)** Usar uma **perda não saturante do gerador** (§{sec_basic_gan}) ou um crítico suave/penalizado (§{sec_gan_objectives}) para que amostras rejeitadas ($D(x') \ll 0$) mantenham peso unitário de gradiente. **(b)** Adicionar **penalidades de gradiente centradas em zero $R_1 + R_2$** (§{sec_gan_convergence}) e média móvel exponencial (**EMA**, §{sec_dcgan}) para amortecer a dinâmica rotacional minimax. **(c)** Medir a **revocação $K$-NN por classe** (§{sec_gan_conditional}) para detectar colapso de modas intraclasse ocultado por alto alinhamento no classificador.

<!--en:a8dec3da-->
::: {.slide title="Resumo: Notação Central e Síntese do Capítulo"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:203ebc5e-->
- **Domínio de duas amostras e razão logarítmica:** sorteios reais $x \sim p$ e sorteios gerados $x' = G(z) \sim q$ formam a mistura balanceada $m = \frac{1}{2}(p + q)$, com alvo do crítico ótimo $\lambda(x) = \log(p(x)/q(x))$ e probabilidade a posteriori de Bayes $\eta(x) = \sigma(\lambda(x))$.

<!--en:6a8cae73-->
- **Pesos do gerador por amostra:** reescalonam $\nabla_\theta D(G_\theta(z))$ por $w_{\textrm{sat}} = \sigma(D(x'))$, $w_{\textrm{ns}} = \sigma(-D(x'))$ ou pelo peso invariante a deslocamento $1 - w_{\textrm{Rp}} = \mathbb{E}_p[\sigma(D(x) - D(x'))]$.

<!--en:be63adec-->
- **Amortecimento no equilíbrio:** penalidades centradas em zero $R_1 + R_2 = \frac{\gamma}{2}(\mathbb{E}_p\|\nabla_x D\|^2 + \mathbb{E}_q\|\nabla_{x'} D\|^2)$ anulam-se em $q = p$ ($\nabla_x D^\star = \mathbf{0}$) enquanto estabilizam as trajetórias minimax.
