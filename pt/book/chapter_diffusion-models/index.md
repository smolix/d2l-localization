<!--en:98cdb6cb-->
# Modelos de Difusão

<!--en:ae2dba21-->
Os geradores adversários do :numref:`chap_gans` exigiam uma segunda rede, um discriminador ou crítico, porque um gerador que mapeia ruído em dados não dispõe de um alvo direto de regressão. Modelos de difusão e de flow matching constroem um alvo de regressão corrompendo progressivamente cada exemplo de treinamento com ruído gaussiano. Reverter um pequeno passo de ruído gaussiano requer estimar a esperança condicional dos dados limpos dada a observação ruidosa.

<!--en:0904a9bc-->
Essa perspectiva unifica três linhas de trabalho: termodinâmica fora do equilíbrio e modelos probabilísticos de difusão com remoção de ruído (DDPM) :cite:`sohl2015deep,ho2020denoising`, modelagem generativa baseada em escore :cite:`song2019generative,song2021score` e flow matching ou interpolantes estocásticos :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`. Nas três formulações, uma única rede neural aprende a prever os dados limpos (ou, de forma equivalente, o ruído adicionado, o escore $\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$ ou a velocidade ao longo do caminho) em cada nível de ruído $t \in [0, 1]$, e um amostrador numérico integra essas previsões do ruído puro em $t = 1$ de volta aos dados em $t = 0$.

<!--en:d29c91cc-->
Substituir o objetivo minimax adversário por regressão resolve três limitações das GANs: o treinamento exige apenas uma única rede otimizada por erro quadrático, a perda de regressão ponderada fornece um limite variacional sobre a log-verossimilhança (e uma log-verossimilhança exata via a EDO de fluxo de probabilidade), e o objetivo de verossimilhança penaliza modas omitidas. Ao longo deste capítulo, nossa formulação padrão faz regressão da velocidade ao longo do caminho linear $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ :cite:`Esser.Kulal.Blattmann.ea.2024`, ao lado do preditor de ruído do DDPM no caminho com preservação de variância.

<!--en:bcfb3e03-->
As três primeiras seções desenvolvem todo o núcleo matemático e algorítmico em uma mistura bidimensional de três gaussianas, na qual a densidade verdadeira, o escore, a média a posteriori e o campo de velocidade estão disponíveis em forma fechada. A :numref:`sec_diffusion-images` passa para imagens do Fashion-MNIST, introduzindo a U-Net condicionada no tempo, a avaliação pela distância de Fréchet e a orientação livre de classificador. As quatro seções seguintes examinam o amostrador (:numref:`sec_diffusion-samplers`), o limite de verossimilhança e o espaço de projeto (:numref:`sec_diffusion-design-space`), a difusão latente e backbones baseados em transformers (:numref:`sec_diffusion-latent`), além da destilação em poucos passos via mapas de fluxo (:numref:`sec_diffusion-few-step`). Por fim, a :numref:`sec_diffusion-discrete` estende a difusão a tokens discretos substituindo o ruído gaussiano por mascaramento de tokens. Demonstrações matemáticas mais longas aparecem no :numref:`chap_mdl-dynamics`, e tutoriais externos, cursos e implementações de referência estão reunidos na :numref:`sec_diffusion-further-reading`.

<!--en:ff904380-->
Modelos Generativos de Difusão e Baseados em Fluxo<br>**remoção de ruído e escores · caminhos gaussianos de probabilidade · integração de EDO e EDE · U-Net e DiT · amostradores rápidos · mascaramento discreto**

<!--en:76656029-->
::: {.slide title="Por Que a Difusão Substitui o Jogo Minimax Adversário"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:14851172-->
Um gerador que mapeia ruído aleatório em dados não tem alvo direto de supervisão — forçando as GANs a treinar um discriminador concorrente. A corrupção gaussiana progressiva cria um alvo explícito de regressão em cada nível de ruído:

<!--en:69e4cf4b-->
- **Regressão com uma única rede:** corromper um exemplo de treinamento $\mathbf{x}_0$ em $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ permite que uma rede faça regressão direta sobre o ponto limpo, o ruído adicionado, o escore ou a velocidade via erro quadrático.

<!--en:d614b1a5-->
- **Verossimilhanças exatas e limites:** a perda ponderada de remoção de ruído limita superiormente a log-verossimilhança negativa $-\log p_{\boldsymbol\theta}(\mathbf{x}_0)$, enquanto a EDO determinística de fluxo de probabilidade fornece log-densidades exatas por mudança de variáveis.

<!--en:9b7f684b-->
- **Garantia de cobertura de modas:** minimizar a log-verossimilhança negativa esperada $\mathbb{E}_p[-\log p_{\boldsymbol\theta}] = H(p) + D_{\textrm{KL}}(p \,\|\, p_{\boldsymbol\theta})$ penaliza fortemente a omissão de qualquer moda dos dados.

<!--en:62dbfe0d-->
::: {.slide title="Caminhos Gaussianos e o Relógio Compartilhado Log-SNR"}

<!--en:7dd17f06-->
[Corrupção Direta e Convenções de Tempo]{.kicker}

<!--en:3958f321-->
Todo modelo contínuo neste capítulo interpola entre dados limpos em $t = 0$ e ruído gaussiano padrão $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ em $t = 1$:

<!--en:4e3aa045-->
- **Caminho linear (padrão de flow matching):** $\alpha_t = 1 - t$ e $\sigma_t = t$, movendo cada par de treinamento com velocidade condicional constante $\dot{\mathbf{x}}_t = \boldsymbol\epsilon - \mathbf{x}_0$.

<!--en:e712d695-->
- **Caminho com preservação de variância (VP, DDPM):** $\alpha_t^2 + \sigma_t^2 = 1$, preservando variância unitária ao longo de $T = 1{,}000$ passos discretos diretos.

<!--en:46f3992f-->
- **Relógio canônico log-SNR:** $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ decresce de $+\infty$ em $t = 0$ até $-\infty$ em $t = 1$; os amostradores sempre integram de trás para frente, de $t = 1$ até $t = 0$.

<!--en:172b8637-->
::: {.slide title="Uma Média a Posteriori Unifica Quatro Alvos de Regressão"}

<!--en:75ce520f-->
[O Núcleo Matemático]{.kicker}

<!--en:552bed7f-->
Como o erro quadrático é minimizado pela esperança condicional dada a entrada, treinar em alvos por exemplo recupera a média a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$:

<!--en:0c6810e1-->
- **Identidade de Tweedie:** a média a posteriori do ponto limpo e a média a posteriori do ruído $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ determinam o escore da densidade marginal $p_t$:
  $$\nabla_{\mathbf{x}_t} \log p_t(\mathbf{x}_t) = -\frac{\hat{\boldsymbol\epsilon}(\mathbf{x}_t)}{\sigma_t}$$

<!--en:e7977c67-->
- **Equivalência afim de alvos:** como $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$, a previsão limpa $\hat{\mathbf{x}}_0$, o ruído $\hat{\boldsymbol\epsilon}$, o escore $\nabla \log p_t$ e a velocidade marginal $\mathbf{u}_t = \dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$ são reparametrizações afins uns dos outros.

<!--en:e8d2cc35-->
- **Integração em tempo reverso:** um solucionador numérico de EDO ou EDE integra $\mathbf{u}_t(\mathbf{x})$ de $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ até $\mathbf{x}_0$.

<!--en:9f3d2260-->
::: {.slide title="Traduzindo Convenções de Tempo na Literatura"}

<!--en:7c962db8-->
[Lendo Artigos de Difusão vs. Flow Matching]{.kicker}

<!--en:19cde150-->
Artigos de difusão colocam os dados limpos em $t = 0$, ao passo que muitos artigos de flow matching invertem o relógio e colocam o ruído em $t = 0$:

<!--en:9dc1a6ff-->
- **Convenção adotada (padrão de difusão):** dados limpos ficam em $t = 0$ ($\mathbf{x}_0$), ruído puro fica em $t = 1$ ($\mathbf{x}_1 = \boldsymbol\epsilon$), e a geração integra de $t = 1$ até $t = 0$.

<!--en:9df74f98-->
- **Convertendo artigos de flow matching:** substitua o tempo deles $t_{\textrm{FM}}$ por $1 - t$, mapeie o ruído inicial $\mathbf{x}_0^{\textrm{FM}}$ em $\boldsymbol\epsilon$ e os dados-alvo $\mathbf{x}_1^{\textrm{FM}}$ em $\mathbf{x}_0$, e troque o sinal de todo vetor de velocidade ($\mathbf{v}_t^{\textrm{FM}} = -\mathbf{u}_{1-t}$).

<!--en:c84ca325-->
- **Verificação rápida via log-SNR:** confira sempre se o instante $t = 0.8$ de um artigo corresponde a SNR alta ($\lambda > 0$, predominância de dados) ou SNR baixa ($\lambda < 0$, predominância de ruído).

<!--en:7818f8e3-->
::: {.slide title="Benchmarks Concretos ao Longo do Capítulo §{num:chap_diffusion}"}

<!--en:f3f40f68-->
[Base Empírica]{.kicker}

<!--en:12d83417-->
Cada afirmação teórica e escolha arquitetural é testada em problemas de referência controlados nos quais existem soluções exatas ou métricas calibradas em características:

<!--en:675e2b20-->
- **Mistura gaussiana 2D de três modas (§{sec_diffusion-denoising}–§{num:sec_diffusion-integration}, §{sec_diffusion-design-space}, §{sec_diffusion-few-step}):** pesos $(0.5, 0.3, 0.2)$ e largura $s = 0.5$, em que densidade, escore, média a posteriori, velocidade e entropia ($\approx 2.5$ nats) exatos estão disponíveis em forma fechada.

<!--en:8cfbe205-->
- **Pixels e latentes do Fashion-MNIST (§{sec_diffusion-images}–§{num:sec_diffusion-few-step}):** imagens $28 \times 28$ em $[-1, 1]$ e latentes $7 \times 7 \times 4$ de VAE, avaliados pela distância de Fréchet (FD) contra o piso de referência real-vs.-real em amostra finita.

<!--en:086ba720-->
- **Sequências discretas de tokens (§{sec_diffusion-discrete}):** pares quantizados em grade $32 \times 32$ e peças binárias de 784 tokens corrompidas por mascaramento de tokens $[\textrm{M}]$.

<!--en:abec5550-->
::: {.slide title="Roteiro do Capítulo §{num:chap_diffusion}: Do Score Matching aos Tokens"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:61afbee2-->
- **§§{sec_diffusion-denoising}–§{num:sec_diffusion-integration} Teoria central:** denoising score matching, fórmula de Tweedie, caminhos gaussianos ($\lambda_t$) e transporte reverso por EDO/EDE (o MLP treinado reproduz os pesos exatos do oráculo 2D com erro até $0.004$).

<!--en:a2ad194e-->
- **§§{sec_diffusion-images}–§{num:sec_diffusion-design-space} Imagens, solucionadores rápidos e espaço de projeto:** U-Net + CFG ($\approx 90\%$ de concordância de classe), solucionadores de Heun e multipasso com 20 NFEs, ELBO contínuo ($w(\lambda) \equiv 1$) e pré-condicionamento EDM.

<!--en:1d327088-->
- **§§{sec_diffusion-latent}–§{num:sec_diffusion-discrete} Latentes, poucos passos e tokens discretos:** autoencoders KL + DiT `adaLN-Zero` ($>10\times$ menos FLOPs), destilação de mapas de fluxo em dois tempos ($2$ saltos igualam $15$ passos de Euler) e difusão mascarada absorvente ($0.17$ bpp).
