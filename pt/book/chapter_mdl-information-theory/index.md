<!--en:e436e849-->
# Teoria da Informação e Divergências

<!--en:6ef8edf1-->
A maioria dos modelos deste livro é treinada minimizando uma perda de entropia cruzada: ela transforma a meta informal de atribuir alta probabilidade aos resultados observados em um objetivo suave para a descida de gradiente. Mas o que esse valor numérico da perda realmente mede? Quando um modelo de linguagem reporta 1.2 nats por caractere, quão baixo esse número poderia chegar, e o que exatamente estamos comparando quando substituímos a entropia cruzada pela penalidade KL de um autoencoder variacional ou pelo crítico de uma rede generativa adversarial?

<!--en:666cb776-->
Claude Shannon respondeu a essas perguntas em 1948 ao investigar com que eficiência uma mensagem pode atravessar uma linha ruidosa. Sua medida de imprevisibilidade, a *entropia*, estabelece o piso intransponível abaixo do qual a entropia cruzada de nenhum modelo pode cair (:numref:`subsec_info_theory_basics`). Três consequências percorrem todo o aprendizado profundo. Primeiro, a entropia cruzada excede a entropia dos dados exatamente pela *divergência KL* dos dados para o modelo, anulando-se apenas quando ambos coincidem. Segundo, a perda total de um modelo medida em bits é literalmente o tamanho de um arquivo comprimido a menos de no máximo dois bits extras, conferindo à perplexidade de modelos de linguagem (:numref:`subsec_perplexity`) um significado operacional direto. Terceiro, críticos aprendidos fornecem apenas limites inferiores para divergências e informação compartilhada: no aprendizado contrastivo, identificar um par correto entre $N$ candidatos certifica no máximo $\log N$ nats, e críticos adversariais fracos (:numref:`sec_gan_objectives`) podem fazer distribuições distantes parecerem próximas.

<!--en:75196a36-->
O capítulo desenvolve-se em três partes. A primeira introduz entropia e entropia cruzada (:numref:`sec_mdl-information_theory`) e conecta diretamente a perda logarítmica à compressão sem perdas e à perplexidade (:numref:`sec_mdl-coding-compression`). A segunda trata de uma falha crítica das divergências baseadas em razões de densidades (:numref:`sec_mdl-divergences-distances`): sempre que as amostras do modelo deixam de se sobrepor aos dados, a divergência KL explode e $f$-divergências limitadas saturam com gradiente nulo. Comparar esperanças de funções de teste suaves ou custos de transporte ótimo (:numref:`sec_mdl-test-functions-transport`) restaura gradientes informativos, enquanto igualar inclinações da log-densidade (:numref:`sec_mdl-scores`) compara modelos não normalizados sem funções de partição intratáveis. A terceira parte estuda pares de variáveis aleatórias por meio da informação mútua, do processamento de dados, da desigualdade de Fano e do gargalo de informação (:numref:`sec_mdl-mutual-information`), culminando na estimação baseada em amostras e na perda InfoNCE (:numref:`sec_mdl-mi-estimation`); essas duas seções finais são autocontidas logo após a :numref:`sec_mdl-information_theory`, caso você prefira guardar transporte ótimo e escores para o :numref:`chap_gans` e o :numref:`chap_diffusion`.

<!--en:6168ab04-->
Pressupomos familiaridade com a desigualdade de Jensen (:numref:`chap_mdl-optimization`), distribuições condicionais e máxima verossimilhança (:numref:`chap_mdl-probability-statistics`). Códigos corretores de erros, complexidade de Kolmogorov e geometria da informação são apresentados em panorama na :numref:`sec_mdl-information-theory-further-reading`.

<!--en:bb63df72-->
Teoria da Informação e Divergências<br>**entropia · entropia cruzada · codificação de fonte · f-divergências · transporte ótimo · escores · informação mútua**

<!--en:a1b635eb-->
::: {.slide title="Por Que Treinamos Modelos com Entropia Cruzada?"}

<!--en:d19f72f6-->
[Perguntas Centrais do Capítulo §{num:chap_mdl-information-theory}]{.kicker}

<!--en:4220ee9e-->
- **O que o valor de uma perda mede?** Toda perda de entropia cruzada divide-se em um piso irredutível dos dados mais uma lacuna de divergência não negativa: $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q) \ge H(P)$.

<!--en:f8366967-->
- **Por que a perda logarítmica é literalmente um tamanho de arquivo?** A codificação aritmética comprime $n$ símbolos sob $q(x_i \mid x_{<i})$ em $n\,\textrm{CE}_2(P, Q) + 2$ bits.

<!--en:0ba6ec15-->
- **E quando a divergência KL explode?** Transporte ótimo ($W_1$), MMD com kernel e score matching comparam distribuições apenas a partir de amostras ou inclinações.

<!--en:7eb76565-->
::: {.slide title="Três Teoremas Centrais de que Todo Praticante Precisa"}

<!--en:787799c2-->
[Pilares Matemáticos Centrais]{.kicker}

<!--en:5e149f89-->
- **Desigualdade de Gibbs (§{sec_mdl-information_theory}):** $D_{\textrm{KL}}(P \| Q) \ge 0$ ($= 0 \iff P = Q$), de modo que nenhum classificador consegue superar a entropia condicional dos rótulos $H(Y \mid X)$.

<!--en:5c3a99c4-->
- **Codificação de fonte (§{sec_mdl-coding-compression}):** a desigualdade de Kraft ($\sum_i 2^{-\ell_i} \le 1$) e a codificação aritmética transformam qualquer LLM causal em um compressor sem perdas.

<!--en:efa94483-->
- **Críticos variacionais (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-mi-estimation}):** $f$-GAN e InfoNCE limitam inferiormente divergências e informação mútua a partir de amostras; o limite InfoNCE satura em $\log N$ nats para tamanho de lote $N$.

<!--en:6045bd7e-->
::: {.slide title="Roteiro do Capítulo §{num:chap_mdl-information-theory}: Sete Seções Conectadas"}

<!--en:00be04d1-->
[Arquitetura do Capítulo]{.kicker}

<!--en:466fc526-->
- **Trilha 1: perda logarítmica, codificação e perplexidade (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}):** surpresa, entropia de Shannon, piso de Gibbs, suavização de rótulos, destilação, desigualdade de Kraft, codificação aritmética, MDL, AEP e perplexidade.

<!--en:c2ba23fe-->
- **Trilha 2: divergências, transporte e escores (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}):** $f$-divergências, desigualdade de Pinsker, $f$-GAN, IPMs, MMD com kernel, Wasserstein $W_1$, transporte ótimo de Sinkhorn, identidade de Stein, score matching e KSD.

<!--en:69a456db-->
- **Trilha 3: dependência e limites contrastivos (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}):** informação mútua, DPI, desigualdade de Fano, gargalo de informação, vizinhos KSG, teto de McAllester–Stratos e InfoNCE.

<!--en:c98d44c1-->
::: {.slide title="Escolhendo uma Comparação entre Distribuições pelo Acesso"}

<!--en:34675d55-->
[Guia Prático de Decisão]{.kicker}

<!--en:03a980b7-->
- **Densidade normalizada $q_{\boldsymbol{\theta}}(\mathbf{x}) > 0$:** minimize a **KL direta** $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ via máxima verossimilhança (cobertura de modos).

<!--en:98fc89e4-->
- **Alvo não normalizado $\tilde{p}(\mathbf{z}, \mathbf{x})$ com $q_{\boldsymbol{\theta}}$ tratável:** minimize a **KL reversa** $D_{\textrm{KL}}(Q_{\boldsymbol{\theta}} \| P)$ via inferência variacional / ELBO (busca de modos).

<!--en:c8340f17-->
- **Gerador implícito de amostras ou EBM:** use **MMD com kernel** / **Wasserstein $W_1$** para geradores apenas por amostras, ou **divergência de Fisher** / **KSD** quando apenas o escore $-\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}$ for tratável.

<!--en:0abd062d-->
::: {.slide title="Benchmarks Recorrentes e Roteiros de Estudo"}

<!--en:2aa2f8db-->
[Como Navegar Neste Capítulo]{.kicker}

<!--en:8e50e6b0-->
Todo limite teórico deste capítulo é testado em benchmarks concretos e reprodutíveis:

<!--en:7076359f-->
- **Benchmarks discretos:** a fonte diádica $(\tfrac12, \tfrac14, \tfrac18, \tfrac18)$, o par assimétrico $P = (0.6, 0.3, 0.1)$ vs. $Q = (0.2, 0.5, 0.3)$, o bit invertido ($\delta = 0.1$) e a compressão em nível de caractere de *The Time Machine*.

<!--en:3fb67706-->
- **Benchmarks contínuos:** gaussianas deslocadas e com variância escalonada $\mathcal{N}(0, 1)$ vs. $\mathcal{N}(d, \sigma^2)$, misturas gaussianas bimodais (divisão $70/30$) e o par gaussiano bivariado correlacionado em $\rho = 0.9$ e $\rho = 0.99$.

<!--en:832e47e3-->
- **Três trilhas modulares:**
  1. **Perda logarítmica e modelos de linguagem (§§{sec_mdl-information_theory}–§{num:sec_mdl-coding-compression}):** leia em sequência para aprendizado supervisionado e perplexidade.
  2. **Comparações em modelagem generativa (§§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}):** base essencial para GANs, flow matching e modelos de difusão.
  3. **Dependência e aprendizado contrastivo (§§{sec_mdl-mutual-information}–§{num:sec_mdl-mi-estimation}):** autocontida após a §{sec_mdl-information_theory}; leia diretamente para VAEs, SimCLR e CLIP.
