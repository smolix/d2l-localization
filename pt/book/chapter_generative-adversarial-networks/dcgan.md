<!--en:49b70a11-->
# Geração adversária de Imagens

<!--en:0ce6b095-->
O perceptron multicamadas na :numref:`sec_basic_gan` gerou silhuetas reconhecíveis de $28 \times 28$ do Fashion-MNIST, mas suas texturas eram granuladas porque camadas totalmente conectadas ignoram a localidade espacial. Gerar uma imagem RGB de $64 \times 64$ exige produzir $12{,}288$ valores de pixel a partir de um vetor latente de 100 dimensões. Surgem duas questões:

<!--en:c7caa376-->
1. Quais arquiteturas convolucionais treinam de forma estável na geração adversária de imagens?

<!--en:a86b90d2-->
2. Como podemos avaliar e comparar geradores de imagens quantitativamente quando não há verossimilhança disponível?

<!--en:dda3900e-->
Geradores e discriminadores convolucionais escalaram pela primeira vez as GANs para imagens naturais com a GAN convolucional profunda (DCGAN) de :citet:`Radford.Metz.Chintala.2015`. Embora os modelos de difusão (:numref:`chap_diffusion`) tenham se tornado desde então o método principal para síntese de imagens de propósito geral, discriminadores convolucionais e métricas de avaliação no espaço de características continuam centrais nos tokenizadores modernos de imagens e nos geradores destilados de um passo (:numref:`sec_gan_beyond`).

<!--en:223f61a6-->
Nesta seção, treinamos em um conjunto de dados de 40 597 sprites de Pokémon de $64 \times 64$. Implementamos primeiro a arquitetura clássica da DCGAN de 2015 e, em seguida, construímos um backbone convolucional minimalista sem normalização inspirado na R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024`. Ao treinar esse backbone sem normalização sob três objetivos (perda logística clássica sem penalidade, perda logística clássica com penalidades $R_1 + R_2$ e perda de pareamento relativístico com penalidades $R_1 + R_2$), testamos se penalidades de gradiente centradas em zero (:numref:`sec_gan_convergence`) substituem a normalização em lote e outras heurísticas arquiteturais. Depois implementamos as métricas padrão de avaliação no espaço de características — a distância de Fréchet (FID), a Kernel Inception Distance (KID) e a precisão e a revocação $k$-NN — e examinamos a interpolação no espaço latente e o sobreajuste do discriminador.

<!--en:f34a8962-->
## A Arquitetura DCGAN

<!--en:9a2ac32a-->
A DCGAN :cite:`Radford.Metz.Chintala.2015` mantém o objetivo logístico não saturante clássico da :numref:`sec_basic_gan` e estabiliza o treinamento convolucional por meio de um conjunto de convenções arquiteturais:

<!--en:5de4940a-->
- A sobreamostragem espacial no gerador usa *convoluções transpostas* (convoluções com stride fracionário), enquanto a subamostragem no discriminador usa convoluções com stride em vez de camadas de pooling.

<!--en:1f14b42f-->
- A *normalização em lote* é aplicada após cada convolução, exceto na camada de saída do gerador e na camada de entrada do discriminador.

<!--en:fcfb6174-->
- O gerador usa ativações ocultas ReLU e uma ativação de saída $\tanh$ (compatível com valores de pixel em $[-1, 1]$), ao passo que o discriminador usa leaky ReLU ($\text{slope} = 0.2$) em todas as camadas para evitar zonas mortas de gradiente nulo.

<!--en:416195ca-->
- Os pesos são inicializados a partir de $\mathcal{N}(0, 0.02^2)$, e o Adam usa momentum reduzido $\beta_1 = 0.5$.

<!--en:2c3850f5-->
### O Conjunto de Dados de Sprites de Pokémon

<!--en:1f2c9537-->
Nosso conjunto de dados consiste em 40 597 sprites RGB de 721 espécies de Pokémon extraídos de [pokemondb.net](https://pokemondb.net/sprites), redimensionados para $64 \times 64$ e reescalonados para $[-1, 1]$. Como todo o conjunto de dados cabe na memória, `load_pokemon` o decodifica em um único tensor.

<!--en:5e89459f-->
Uma permutação fixa reserva um décimo das imagens, que nunca são usadas no treinamento. Elas formam a amostra real contra a qual as imagens geradas são avaliadas e revelam se o crítico atribui pontuações maiores às imagens de treinamento do que às imagens não vistas. A divisão é feita por imagem, e não por espécie, de modo que variantes de uma mesma espécie podem cair em ambos os lados, e um gerador que copie um sprite de treinamento pode ficar próximo de uma variante reservada dele.

<!--en:53d12cd4-->
### Convoluções Transpostas e Normalização em Lote

<!--en:7944a414-->
Para sobreamostrar um mapa de características $1 \times 1$ com 100 canais em uma imagem $64 \times 64$, a DCGAN usa *convoluções transpostas* (:numref:`sec_transposed_conv`). Uma convolução transposta com tamanho de kernel $k$, stride $s$ e preenchimento $p$ mapeia uma grade espacial $n \times n$ em uma saída de lado

<!--en:699a7d9e-->
Com $k = 4, s = 2, p = 1$, cada camada dobra a resolução espacial ($n \to 2n$); na camada inicial ($k = 4, s = 1, p = 0$), uma entrada $1 \times 1$ expande-se para $4 \times 4$. Inversamente, uma convolução com stride com $k = 4, s = 2, p = 1$ reduz a resolução espacial pela metade.

<!--en:4f1346b0-->
Como mostrado na :numref:`fig_gan_dcgan`, o gerador da DCGAN encadeia cinco convoluções transpostas ao longo das resoluções $1 \to 4 \to 8 \to 16 \to 32 \to 64$, reduzindo pela metade a largura de canais em cada estágio antes de produzir 3 canais RGB. O discriminador espelha essa hierarquia com convoluções com stride até um único logit $1 \times 1$.

<!--en:f3bfbf48-->
![A arquitetura DCGAN :cite:`Radford.Metz.Chintala.2015` (com largura base de 512 canais e kernels $4 \times 4$). O gerador mapeia um vetor latente 100D por meio de convoluções transpostas em uma imagem RGB $64 \times 64$; o crítico inverte a hierarquia com convoluções com stride. A normalização em lote é usada em todos os blocos, exceto na camada de saída do gerador e no bloco de entrada do crítico.](../img/mdl-gan-dcgan.svg)

<!--en:261594fc-->
Empilhar quatro estágios `G_block` com uma convolução transposta final e `tanh` forma `net_G`, enquanto quatro estágios `D_block` (omitindo a normalização em lote no primeiro bloco) e uma convolução $4 \times 4$ formam `net_D`; uma passagem direta em dois vetores latentes de 100 dimensões verifica as formas de saída:

<!--en:d589dd62-->
### Treinando com a Perda Clássica

<!--en:6065b2da-->
O laço `d2l.train_gan` da :numref:`sec_basic_gan`, que alterna um passo de regressão logística do crítico com um passo não saturante do gerador, aplica-se a imagens sem alterações. Usamos as configurações da DCGAN com um minilote maior, 256 imagens em vez das 128 do artigo: taxa de aprendizado $2 \cdot 10^{-4}$, $\beta_1 = 0.5$ e kernels de convolução sorteados de $\mathcal{N}(0, 0.02^2)$. As escalas da normalização em lote partem de $\mathcal{N}(1, 0.02^2)$ e os deslocamentos partem de zero, como no código disponibilizado pelos autores.

<!--en:46765edb-->
Amostramos a partir de uma média dos pesos recentes do gerador em vez de seus últimos pesos. `EMA` mantém uma média móvel exponencial dos parâmetros, atualizada após cada passo como

<!--en:df4704de-->
de modo que o peso de um passo passado cai pela metade a cada $n_{1/2}$ passos, a *meia-vida*. As iterações do jogo giram em torno do equilíbrio (:numref:`sec_gan_convergence`), de modo que sua média fica mais próxima dele do que as próprias iterações. As estatísticas da normalização em lote não são parâmetros, e a média as copia da rede ativa. Como essas cópias correspondem aos pesos ativos, e não aos pesos suavizados pela média, nós as reestimamos após o treinamento.

<!--en:55993539-->
As execuções posteriores desta seção calculam a média ao longo de 32 000 imagens, uma meia-vida de 500 passos com tamanho de lote 64. Com tamanho de lote 256, as mesmas 32 000 imagens correspondem a 125 passos, menos de um vigésimo dos 2840 passos desta execução (20 épocas de 142).

<!--en:fb1ae5b0-->
A perda impressa do crítico é a soma das duas médias no lote da :numref:`sec_basic_gan`, que vale $2 \log 2 \approx 1.39$ no equilíbrio; ali, a perda do gerador valeria $\log 2 \approx 0.69$.

<!--en:1b036a95-->
A próxima célula reestima as estatísticas da normalização em lote da cópia suavizada executando o gerador suavizado em modo de treinamento sobre 100 novos lotes de códigos latentes. As médias móveis esquecem à taxa de 0.1 por lote, de modo que os valores copiados retêm um peso de $0.9^{100} \approx 3 \cdot 10^{-5}$, isto é, praticamente nenhum.

<!--en:058a2619-->
Amostramos em modo de avaliação para que cada imagem dependa apenas de seu próprio código latente.

<!--en:29851e2c-->
Os sprites gerados exibem silhuetas e paletas de cores variadas sobre fundos brancos, embora com texturas ligeiramente manchadas. Observe que a perda do discriminador ($\sim 0.25\text{--}0.45$) permanece bem abaixo de $2\log 2 \approx 1.39$ sem causar colapso de modas.

<!--en:b69ac394-->
## Um Backbone Sem Normalização

<!--en:e7113128-->
Nos anos seguintes à DCGAN, GANs de imagens em larga escala acumularam inúmeros estabilizadores arquiteturais (a StyleGAN2 :cite:`Karras.Laine.Aittala.ea.2020` combinou dez técnicas distintas). A R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` demonstrou que, uma vez regularizado o objetivo com penalidades de gradiente $R_1 + R_2$ e com a perda de pareamento relativístico, esses artifícios arquiteturais ad hoc podem ser removidos. Em particular, omitir a normalização em lote do discriminador é essencial ao usar $R_1$ e $R_2$, pois a normalização em lote acopla amostras dentro do minilote e invalida o cálculo do gradiente de entrada por amostra.

<!--en:bdd2d929-->
### Arquitetura e Inicialização Fan-In

<!--en:075c9db5-->
Construímos um backbone convolucional minimalista (:numref:`fig_gan_backbone`) sem camadas de normalização nem $\tanh$ na saída:

<!--en:9d929955-->
- O gerador concatena um tensor constante aprendido $4 \times 4 \times 128$ com uma projeção linear de $z$ ($4 \times 4 \times 100$, mais canais extras opcionais usados para condicionamento por classe na :numref:`sec_gan_conditional`) e aplica sobreamostragem quatro vezes ($4 \to 8 \to 16 \to 32 \to 64$) por interpolação bilinear seguida de uma convolução $3 \times 3$ e leaky ReLU ($\text{slope} = 0.2$). A sobreamostragem bilinear seguida de convolução $3 \times 3$ evita os artefatos em tabuleiro de xadrez causados pela sobreposição desigual das convoluções transpostas (:numref:`fig_gan_transposed_overlap`) :cite:`Odena.Dumoulin.Olah.2016`.

<!--en:5fc2d4d5-->
- O crítico espelha essa estrutura com convoluções $3 \times 3$, leaky ReLU e subamostragem bilinear até um mapa de características $4 \times 4$ $\phi(x)$ seguido de uma cabeça linear.

<!--en:cfc66be1-->
- Para preservar a variância das ativações ao longo das camadas sem normalização em lote, todos os pesos usam inicialização fan-in de He :cite:`He.Zhang.Ren.ea.2015` escalonada para leaky ReLU de inclinação $0.2$: variância $2 / ((1 + 0.2^2)\,n_{\mathrm{in}})$.

<!--en:871cea05-->
![O backbone convolucional sem normalização. O gerador combina uma constante aprendida $4 \times 4 \times 128$ com um vetor latente projetado e aplica quatro estágios de sobreamostragem bilinear, convolução $3 \times 3$ e leaky ReLU. O crítico espelha essa hierarquia com subamostragem bilinear até uma cabeça linear.](../img/mdl-gan-backbone.svg)

<!--en:d0e859ce-->
![Contagens de sobreposição de uma convolução transposta com stride 2. Cada pixel de entrada carimba uma cópia do kernel sobre a saída, e cada número conta os carimbos que cobrem aquele pixel de saída, longe das bordas. Dois carimbos vizinhos estão destacados. Com um kernel $3 \times 3$ (esquerda), as contagens alternam entre 4, 2 e 1, de modo que até pesos constantes pintam um tabuleiro de xadrez. Com um kernel $4 \times 4$ (direita), cujo tamanho é múltiplo do stride, todo pixel é coberto quatro vezes.](../img/mdl-gan-transposed-overlap.svg)

<!--en:16d92ecf-->
O crítico espelha o gerador. Quatro estágios de convolução, leaky ReLU e subamostragem bilinear levam uma imagem $64 \times 64$ até $4 \times 4$, e uma convolução de mistura seguida de uma cabeça linear retorna uma pontuação.

<!--en:7267de97-->
O gerador tem $\sim 2.8\text{M}$ parâmetros e o crítico $\sim 1.6\text{M}$ parâmetros.

<!--en:33e620a8-->
## Uma Comparação Controlada de Perdas

<!--en:ec05deb8-->
### Três Braços Experimentais

<!--en:f7aa79a4-->
Treinamos o backbone sem normalização três vezes a partir de pesos iniciais idênticos usando o Adam ($\beta_1 = 0, \beta_2 = 0.99, \text{lr} = 2 \times 10^{-4}$), tamanho de lote 64, espelhamentos horizontais aleatórios e EMA ($\text{half-life} = 500$ passos), variando apenas o objetivo de treinamento:

<!--en:07a5188f-->
em que $L(D)$ é ou a perda logística clássica (`d2l.gan_loss_D`) ou a perda de pareamento relativístico (`d2l.rpgan_loss_D`), e o gerador usa a perda não saturante correspondente:

<!--en:8e72bae3-->
| braço | perda do crítico | penalidade de gradiente | passos |

<!--en:c298424f-->
| `NS` | logística clássica | $\gamma = 0$ (nenhuma) | 6000 |

<!--en:1896ad0d-->
| `NS + R1 + R2` | logística clássica | $\gamma = 10$ | 12 000 |

<!--en:5e99d714-->
| `RpGAN + R1 + R2` | pareamento relativístico | $\gamma = 10$ | 12 000 |

<!--en:61fe43a0-->
Comparar os dois primeiros braços isola o efeito da penalidade de gradiente $R_1 + R_2$ (o braço sem penalidade é interrompido em 6000 passos porque colapsa bem antes disso); comparar o segundo e o terceiro braços isola o efeito do ranqueamento pareado (o Exercício :exref:`ex_dcgan-penalty-weight-resolution` analisa como $\gamma$ escala com a resolução da imagem). Duas funções auxiliares salvas apoiam o laço de treinamento: `sample_real` sorteia minilotes aleatórios com espelhamentos horizontais, e `pair_stats` calcula a acurácia de ranqueamento pareado $\hat P(D(x) > D(x'))$ e o peso médio de ranqueamento relativístico $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$.

<!--en:1360b763-->
Em JAX, compilamos primeiro `r3gan_step` para combinar `d2l.critic_step` e `d2l.generator_step` em uma única chamada compilada com JIT por iteração de treinamento:

<!--en:5ac5a855-->
O laço salvo `train_r3gan` alterna `d2l.critic_step` e `d2l.generator_step` da :numref:`sec_gan_convergence` sobre lotes reais espelhados e atualiza o gerador EMA após cada passo. O passo do crítico retorna as médias no lote de $R_1$ e $R_2$, de modo que a inclinação do crítico em imagens reais, $\mathbb{E}_x\|\nabla_x D(x)\|^2$, é registrada em todos os braços (com peso $\gamma = 0$ no primeiro). A cada 250 passos, o laço também aplica `pair_stats` a 256 novos pares:

<!--en:38e55f80-->
`train_arm` constrói as duas redes a partir da mesma semente em cada braço, realiza o treinamento e retorna a lacuna treino–validação do crítico: a diferença entre sua pontuação média em 1024 imagens de treinamento e em 1024 imagens reservadas.

<!--en:31fa408d-->
Um passo penalizado custa mais do que um passo sem penalidade, pois a penalidade diferencia o gradiente de entrada do crítico uma segunda vez. Após cada execução, imprimimos a perda e a penalidade do crítico, tiradas em média sobre as oito verificações dos últimos 2000 passos, bem como a lacuna treino–validação.

<!--en:5c279c0f-->
Ambos os críticos penalizados estabilizam-se moderadamente abaixo de seus valores de equilíbrio ($1.04$ vs. $2\log 2 \approx 1.39$ na logística clássica; $0.47\text{--}0.51$ vs. $\log 2 \approx 0.69$ no pareamento), enquanto o crítico sem penalidade cai para $0.57\text{--}0.58$.

<!--en:690cf827-->
### Curvas de Treinamento e Amostras Geradas

<!--en:72bd2f80-->
Traçar o gradiente de entrada ao quadrado do crítico $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, a acurácia de ranqueamento pareado $\hat P(D(x) > D(x'))$ e o peso de ranqueamento relativístico $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ a cada 250 passos mostra como a penalidade de gradiente estabiliza o treinamento:

<!--en:2c9526bf-->
Sem $R_1 + R_2$, a norma quadrática do gradiente do crítico sobe duas ordens de grandeza (atingindo $1\text{--}8$ vs. $\sim 0.01$ nos críticos penalizados). Embora os três críticos ordenem corretamente $> 90\%$ dos pares, os críticos penalizados mantêm uma margem pequena de pontuação ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, correspondente a uma diferença mediana de logits em torno de $0.7$), ao passo que o crítico sem penalidade reduz $w_{\mathrm{Rp}}$ abaixo de $0.15$.

<!--en:a759f42e-->
Para comparar visualmente a qualidade das amostras, definimos primeiro uma função auxiliar `tile_images` que organiza um lote de imagens em $[-1, 1]$ em uma única grade em $[0, 1]$:

<!--en:a9dec851-->
Avaliamos agora os quatro geradores EMA — a DCGAN e os três braços sem normalização — nos mesmos 64 vetores latentes `z_show` e dispomos suas saídas em grades $8 \times 8$:

<!--en:ee7a24ce-->
Sem normalização em lote nem penalidades de gradiente, o braço `NS` sofre colapso completo de modas (produzindo uma textura cinza uniforme em todos os 64 códigos latentes; veja o Exercício :exref:`ex_dcgan-rerun-arm-classic-loss`). Adicionar $R_1 + R_2$ (`NS + R1 + R2` e `RpGAN + R1 + R2`) impede o colapso e produz silhuetas de sprites variadas e centralizadas sobre fundos brancos limpos.

<!--en:ae892e27-->
## Métricas de Avaliação Quantitativa

<!--en:c70106dc-->
A inspeção visual identifica facilmente um colapso catastrófico, mas comparar dois geradores funcionais exige métricas quantitativas. A avaliação padrão de GANs incorpora $n$ imagens reais e $n$ imagens geradas por meio de um extrator de características pré-treinado $\phi(x) \in \mathbb{R}^d$ e mede a discrepância entre as duas distribuições empíricas de características usando distâncias em forma fechada da :numref:`sec_gan_objectives`.

<!--en:cbb2d481-->
### FID e KID

<!--en:81b55e3e-->
1. **Fréchet Inception Distance (FID)** :cite:`Heusel.Ramsauer.Unterthiner.ea.2017` ajusta gaussianas multivariadas $\mathcal{N}(\mu_p, \Sigma_p)$ e $\mathcal{N}(\mu_q, \Sigma_q)$ às nuvens de características reais e geradas e calcula o quadrado da distância de Wasserstein-2 entre elas :cite:`Dowson.Landau.1982,Givens.Shortt.1984`:

   $$
   \begin{aligned}
   \mathrm{FID}
   &= \big\| \mu_p - \mu_q \big\|^2 \\
   &\quad + \operatorname{tr}\!\Big( \Sigma_p + \Sigma_q
   - 2 \big( \Sigma_p^{1/2}\, \Sigma_q\, \Sigma_p^{1/2} \big)^{1/2} \Big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_fid`

   A FID depende apenas dos dois primeiros momentos da distribuição de características, e seu estimador plug-in de covariância amostral possui um viés positivo de ordem $O(1/n)$ em amostras finitas (Exercício :exref:`ex_dcgan-measure-finite-sample-bias`).

<!--en:1143fbfe-->
2. **Kernel Inception Distance (KID)** :cite:`Binkowski.Sutherland.Arbel.ea.2018` calcula o estimador não viesado do quadrado da discrepância média máxima (`d2l.mmd2_unbiased`, :numref:`sec_gan_objectives`) usando o kernel polinomial cúbico $k(u, v) = (u^\top v / d + 1)^3$, que compara momentos das características até a terceira ordem (Exercício :exref:`ex_dcgan-moments-fid-kid`):

   $$
   \begin{aligned}
   \widehat{\mathrm{MMD}}^2
   &= \frac{1}{n_p(n_p-1)} \sum_{i \neq i'} k\big(\phi(x_i), \phi(x_{i'})\big) \\
   &\quad + \frac{1}{n_q(n_q-1)} \sum_{j \neq j'} k\big(\phi(x'_j), \phi(x'_{j'})\big) \\
   &\quad - \frac{2}{n_p n_q} \sum_{i,j} k\big(\phi(x_i), \phi(x'_j)\big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_kid`

<!--en:cd64a997-->
### Uma Rede de Características

<!--en:ccb9c3b6-->
Benchmarks padrão calculam FID e KID usando características 2048D de uma rede Inception-v3 pré-treinada no ImageNet ou características autossupervisionadas do DINOv2 :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Oquab.Darcet.Moutakanni.ea.2024`. Para manter este notebook autocontido, treinamos um classificador leve de 3 blocos para o CIFAR-10, `d2l.FeatureCNN` (:numref:`subsec_utils_feature_cnn`), na resolução $32 \times 32$ por 15 épocas e usamos sua penúltima camada 128D como $\phi$ (reduzindo a resolução dos sprites de $64 \times 64$ para $32 \times 32$ por pooling médio $2 \times 2$).

<!--en:450419b5-->
Usando `batched` para avaliação segura em memória, carregamos o CIFAR-10, treinamos `d2l.FeatureCNN` na resolução $32 \times 32$ com deslocamentos aleatórios de 4 pixels e verificamos sua acurácia de classificação no conjunto de teste:

<!--en:49a641c9-->
### Precisão e Revocação

<!--en:64be1072-->
Uma única distância como FID ou KID mistura dois modos distintos de falha: *baixa fidelidade* (gerar imagens pouco realistas fora do suporte de $p$) e *baixa cobertura* (perda de modas, deixando de cobrir partes de $p$). :citet:`Kynkaanniemi.Karras.Laine.ea.2019` separam ambos usando bolas dos $K$ vizinhos mais próximos no espaço de características. Em torno de cada característica real $\phi(x_i)$, seja $B(\phi(x_i), r_i)$ a bola euclidiana que alcança seu $K$-ésimo vizinho real mais próximo; defina $B(\phi(x'_j), r'_j)$ analogamente entre as características geradas (usamos $K = 3$). Então:

<!--en:fe8ec8eb-->
A *precisão* é a fração de amostras geradas que caem dentro do suporte estimado das características reais, enquanto a *revocação* é a fração de amostras reais cobertas pelo suporte estimado das características geradas. Quando um gerador colapsa em uma única saída, seus raios $K$-NN $r'_j$ encolhem para zero, levando a revocação a $0$.

<!--en:a6739e5e-->
### Avaliando as Execuções

<!--en:7ed020bf-->
Avaliamos $n = 4{,}059$ amostras de cada gerador, extraídas de sua média móvel, contra todos os 4059 sprites reservados. Cada gerador é avaliado em dois sorteios de códigos latentes, de modo que a segunda linha mostra o quanto uma pontuação varia quando apenas as amostras mudam. Como piso de referência, avaliamos dois subconjuntos disjuntos de 4059 imagens de treinamento um contra o outro: qualquer distância entre eles reflete ruído do estimador e, no caso da FD, viés de amostra finita. Como a rede de características é nossa, chamamos as pontuações de FD e $\mathrm{MMD}^2$ em vez de FID e KID; elas não podem ser comparadas diretamente com valores publicados, que além disso usam doze vezes mais amostras. Como o backbone não tem tanh, truncamos suas saídas antes da avaliação; as duas últimas colunas informam as frações de valores brutos de pixel acima de $+1$ e abaixo de $-1$.

<!--en:d3c3cc72-->
Cada conjunto de características é comparado ao dos sprites reservados; a primeira linha é o piso de referência.

<!--en:97919362-->
A tabela destaca várias lições importantes:

<!--en:4e846ab4-->
1. **Piso de referência real versus real:** dois conjuntos disjuntos de $4{,}059$ sprites reais obtêm $\text{FD} \approx 0.2$ (devido ao viés de covariância em amostras finitas), $\widehat{\mathrm{MMD}}^2 \approx 0.000$ e precisão/revocação de $0.95$. Avaliar um segundo sorteio de códigos latentes altera a FD em $\leq 0.2$.

<!--en:2caff9c3-->
2. **Colapso vs. treinamento penalizado:** o braço `NS` sem penalidade colapsado obtém $\text{FD} \approx 64\text{--}72$, com $\text{recall} = 0.00$ e $\text{precision} \leq 0.07$. Adicionar $R_1 + R_2$ reduz a FD em uma ordem de grandeza ($\sim 3.5\text{--}5.5$) e eleva a precisão para $\sim 0.35\text{--}0.4$ e a revocação para $\sim 0.4$.

<!--en:9afe1c5e-->
3. **Sensibilidade ao espaço de características (DCGAN vs. backbone penalizado):** embora o backbone penalizado produza contornos visuais mais limpos e fundos brancos em $64 \times 64$, a DCGAN de 2015 alcança menor FD ($\sim 2$) e menor $\widehat{\mathrm{MMD}}^2$ nas características $32 \times 32$ do nosso classificador no CIFAR-10, no qual a subamostragem $2 \times 2$ suaviza as manchas de alta frequência da DCGAN. Métricas no espaço de características refletem sempre as invariâncias e a resolução da rede de características subjacente.

<!--en:ee96e2fa-->
## Interpolação Latente e Sobreajuste do Crítico

<!--en:33782492-->
### Interpolação no Espaço Latente

<!--en:b788f25a-->
Para verificar que o gerador aprendeu um mapeamento suave de códigos latentes em imagens, em vez de memorizar modelos discretos, interpolamos linearmente entre 64 pares de vetores latentes, $z_t = (1 - t)z_0 + t z_1$ para $t \in [0, 1]$, e comparamos as imagens geradas $G(z_t)$ com dissoluções pixel a pixel $(1 - t)G(z_0) + t G(z_1)$.

<!--en:2955f868-->
Os interpolantes latentes intermediários mantêm a mesma precisão de características ($\sim 0.35\text{--}0.38$) que sorteios aleatórios do gerador e transitam suavemente em forma e cor, ao passo que dissoluções pixel a pixel produzem duplas exposições fantasmagóricas cuja precisão cai pela metade ($\sim 0.18\text{--}0.21$).

<!--en:603b81a4-->
### Sobreajuste do Crítico e Aumento de Dados Sem Vazamento

<!--en:42f4e159-->
Com $1.6\text{M}$ parâmetros e $36{,}538$ sprites de treinamento, o crítico vê cada imagem de treinamento cerca de 20 vezes ao longo de 12 000 passos. Os críticos penalizados exibem uma lacuna de pontuação treino–validação muito pequena ($+0.02$ a $+0.05$, comparada a uma margem real versus falso de $\sim 0.7$; Exercício :exref:`ex_dcgan-scale-free-overfitting-statistic`). Em conjuntos de dados menores ou execuções mais longas, contudo, a memorização pelo discriminador pode degradar a FID :cite:`Karras.Aittala.Hellsten.ea.2020`. O remédio padrão — o aumento adaptativo do discriminador (ADA, :citet:`Karras.Aittala.Hellsten.ea.2020`) e o DiffAugment :cite:`Zhao.Liu.Lin.ea.2020` — aplica transformações invertíveis *sem vazamento* tanto às imagens reais quanto às geradas dentro do caminho do gradiente (ao passo que aumentar apenas as imagens reais, como em nossos espelhamentos horizontais, treina o gerador para reproduzir a distribuição aumentada; Exercício :exref:`ex_dcgan-augmentation-leaks`).

<!--en:30ac03ff-->
## Resumo

<!--en:c913f398-->
A DCGAN estabiliza o treinamento adversário convolucional sob a perda logística clássica por meio de convoluções transpostas e com stride, normalização em lote, inicialização com pesos pequenos ($\sigma = 0.02$) e Adam com $\beta_1 = 0.5$. Remover a normalização em lote e os estabilizadores arquiteturais faz a perda logística sem penalidade colapsar por completo, ao passo que adicionar penalidades de gradiente centradas em zero ($R_1 + R_2$) amortece os gradientes do crítico em duas ordens de grandeza e permite treinar de forma confiável um backbone minimalista com reamostragem bilinear. A média móvel exponencial dos pesos do gerador amortece ainda mais as oscilações minimax, desde que as estatísticas móveis da normalização em lote sejam recalibradas quando presentes. Por fim, a avaliação quantitativa de imagens compara nuvens de características reais e geradas via distância de Fréchet (:eqref:`eq_gan_fid`), Kernel Inception Distance (:eqref:`eq_gan_kid`) e precisão e revocação $K$-NN, sempre calibradas contra um piso real versus real de amostra finita.

<!--en:2294243a-->
## Exercícios

<!--en:079b218a-->
1. **Peso da penalidade de gradiente e resolução da imagem.** Como $\nabla_x D(x)$ tem unidades de inverso de comprimento, o peso da penalidade $\gamma$ depende da resolução da imagem e do reescalonamento dos pixels.
    1. Seja $U$ o operador que sobreamostra uma imagem $64 \times 64$ $x$ para $128 \times 128$ replicando cada pixel em um bloco $2 \times 2$, e seja $A$ a média em cada bloco $2 \times 2$ de modo que $D' = D \circ A$ satisfaça $D'(Ux) = D(x)$. Expresse $\|\nabla D'(Ux)\|^2$ em termos de $\|\nabla D(x)\|^2$, e encontre o peso $\gamma'$ que torna a penalidade em $128 \times 128$ igual à penalidade em $64 \times 64$.
    1. Como $\gamma$ deve ser reescalonado se os valores de pixel forem normalizados para $[0, 1]$ em vez de $[-1, 1]$?
    1. Relacione seu resultado no item (a) à heurística $\gamma \propto r^2 / B$ (para resolução $r$ e tamanho de lote $B$) empregada na StyleGAN2-ADA :cite:`Karras.Aittala.Hellsten.ea.2020`.
   :exlabel:`ex_dcgan-penalty-weight-resolution`

<!--en:25d1f16f-->
1. [code] **Estatísticas livres de escala para sobreajuste do crítico.** Para comparar a memorização do crítico entre objetivos com diferentes escalas de pontuação, :citet:`Karras.Aittala.Hellsten.ea.2020` definem

   $$
   \begin{aligned}
   r_v &= \frac{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]}{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{generated}}]}, \\
   r_t &= \mathbb{E}\big[\operatorname{sign}(D_{\textrm{train}})\big].
   \end{aligned}
   $$

    1. Mostre que $r_v$ é invariante a transformações afins positivas $D \mapsto aD + c$ ($a > 0$), ao passo que a lacuna bruta $\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]$ escala com $a$ e $r_t$ depende do deslocamento $c$.
    1. Para um crítico de pareamento invariante a deslocamento, sob quais transformações de $D$ a grandeza $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ é invariante, e que valor ela assume quando as pontuações de treinamento e reservadas têm distribuições idênticas?
    1. Modifique `train_arm` para retornar `net_D` e calcule $r_v$ e $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ em 1024 imagens para cada um dos três braços.
   :exlabel:`ex_dcgan-scale-free-overfitting-statistic`

<!--en:9cc0a1eb-->
1. [code] **Viés de amostra finita da FID versus KID.**
    1. Calcule a FD e o $\widehat{\mathrm{MMD}}^2$ real versus real entre dois conjuntos disjuntos de $n$ sprites de treinamento para $n \in \{250, 500, 1000, 2000, 4059\}$ em cinco divisões aleatórias cada.
    1. Ajuste uma regressão linear da FD em função de $1/n$ e extrapole para $1/n \to 0$ (:citet:`Chong.Forsyth.2020`). Qual é a magnitude do viés de amostra finita em $n = 500$ e em $n = 4{,}059$?
    1. Repita o ajuste linear em $1/n$ para o gerador `RpGAN + R1 + R2` contra os sprites reservados. Como a inclinação em $1/n$ depende da covariância de características do gerador, explique como o viés de amostra finita em $n$ pequeno pode inverter o ranqueamento entre dois geradores.
   :exlabel:`ex_dcgan-measure-finite-sample-bias`

<!--en:8021cfc2-->
1. [code] **Inicialização de pesos e colapso de modas.** ● Defina a diversidade amostral como a distância média entre pares de características das imagens geradas sobre `z_show` dividida pela distância média entre pares de características de 64 sprites reservados.
    1. Registre a diversidade amostral e $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$ a cada 500 passos ao longo de 5000 passos para o braço `NS` sem penalidade sob inicialização fan-in de He e sob inicialização $\mathcal{N}(0, \sigma^2)$ com $\sigma \in \{0.01, 0.02, 0.05\}$. O pico na norma do gradiente do crítico precede a queda na diversidade?
    1. Repita a execução fan-in em três sementes e meça o quanto o passo de colapso varia de uma semente para outra.
   :exlabel:`ex_dcgan-rerun-arm-classic-loss`

<!--en:abbb7a5b-->
1. **Momentos capturados por FID e KID.** ●
    1. Expanda o kernel cúbico da KID $k(u, v) = (u^\top v / d + 1)^3$ pelo teorema binomial para mostrar que o $\mathrm{MMD}^2(p, q)$ populacional é igual a

       $$\sum_{j=1}^{3} \binom{3}{j} d^{-j}\, \big\| \mathbb{E}_p[u^{\otimes j}] - \mathbb{E}_q[u^{\otimes j}] \big\|_F^2,$$

       comparando assim os três primeiros momentos da distribuição de características.
    1. Em 1D ($d = 1$), calcule a FID populacional e o $\mathrm{MMD}^2$ com kernel cúbico entre $p = \mathcal{N}(0, 1)$ e (i) uma distribuição exponencial deslocada $X - 1$ com $X \sim \textrm{Exp}(1)$ (média $0$, variância $1$, assimetria $2$), e (ii) a mistura simétrica $\tfrac12\mathcal{N}(-a, 1 - a^2) + \tfrac12\mathcal{N}(a, 1 - a^2)$ ($0 < a < 1$).
   :exlabel:`ex_dcgan-moments-fid-kid`

<!--en:bce0717a-->
1. **Aumentos de dados sem vazamento.** ● Seja $F$ o operador de espelhamento horizontal e seja $T_\rho r = (1 - \rho)r + \rho\,F_\# r$ a distribuição obtida ao espelhar amostras de $r$ com probabilidade $\rho$.
    1. Quando apenas imagens reais são espelhadas com $\rho = \tfrac12$ (como em `sample_real`), o gerador é treinado em direção a $T_{1/2} p$. Se uma fração $\alpha$ dos sprites verdadeiros estiver voltada para a esquerda sem equivalente voltado para a direita, que fração das amostras de um gerador ótimo estará voltada para a direita?
    1. Quando $T_\rho$ é aplicado tanto às imagens reais quanto às geradas dentro do crítico, use $F^2 = I$ para mostrar que $T_\rho q = T_\rho p \implies q = p$ sempre que $\rho \neq \tfrac12$ (*sem vazamento*, :citet:`Karras.Aittala.Hellsten.ea.2020`), ao passo que em $\rho = \tfrac12$ qualquer distribuição que compartilhe a densidade simetrizada por espelhamento de $p$ é indistinguível de $p$.
   :exlabel:`ex_dcgan-augmentation-leaks`

<!--en:0168d7f7-->
[Discussões](https://d2l.discourse.group/t/36812)

<!--en:2f3e9583-->
GANs Convolucionais Profundas e Estabilização Arquitetural<br>**convoluções transpostas · convenções da DCGAN · EMA e recalibração de BatchNorm · backbone R3GAN sem normalização · FID, KID e precisão/revocação**

<!--en:35b9cdb9-->
::: {.slide title="Escalando de Vetores Planos para Imagens RGB 64×64"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:a3111a77-->
Geradores MLP densos (§{sec_basic_gan}) ignoram a localidade 2D e produziram silhuetas granuladas de $28 \times 28$; imagens RGB de $64 \times 64$ são mais difíceis:

<!--en:e10682ad-->
- **Síntese espacial de alta dimensão:** uma imagem RGB de $64 \times 64$ contém $3 \times 64 \times 64 = 12{,}288$ valores correlacionados de pixel gerados a partir de um sorteio latente de $100$ dimensões $z \sim \mathcal{N}(0, I_{100})$.

<!--en:53247227-->
- **Conjunto de dados de benchmark ($40{,}597$ sprites de Pokémon):** redimensionados para $64 \times 64$ e reescalonados para $[-1, 1]$, divididos em $36{,}538$ sprites de treinamento e $4{,}059$ sprites de teste reservados para avaliação quantitativa.

<!--en:fc02691c-->
- **Duas questões norteadoras:** (1) as penalidades de gradiente centradas em zero ($R_1 + R_2$) substituem a BatchNorm e os estabilizadores arquiteturais? (2) como medir a fidelidade de imagem e a cobertura de modas sem uma verossimilhança?

<!--en:a24e26c4-->
::: {.slide title="Sobreamostragem Espacial via Convoluções Transpostas"}

<!--en:b6eae6dc-->
[Duplicação de Resolução]{.kicker}

<!--en:ad1ec1ba-->
- **Hierarquia de duplicação de resolução:** o Estágio 1 ($k = 4, s = 1, p = 0$) projeta $1 \times 1 \to 4 \times 4$; os Estágios 2–5 ($k = 4, s = 2, p = 1$) dobram a largura espacial ao longo de $4 \to 8 \to 16 \to 32 \to 64$.

<!--en:b76a100f-->
- **Armadilha de sobreposição em tabuleiro de xadrez (Odena et al., 2016):** quando o tamanho do kernel $k$ não é divisível pelo stride $s$ (p. ex., $k = 3, s = 2$), pixels adjacentes de saída recebem contagens alternadas de sobreposição ($2, 1, 2, 1$), imprimindo artefatos em tabuleiro de xadrez.

<!--en:e453b079-->
::: {.slide title="A Arquitetura DCGAN de 2015 e Seus Estabilizadores"}

<!--en:fc0cea51-->
[Convenções Arquiteturais]{.kicker}

<!--en:9fa67d90-->
Radford, Metz e Chintala (2015) estabilizaram a perda logística não saturante sem penalidade por meio de cinco convenções arquiteturais:

<!--en:2bac0b35-->
1. **Hierarquia totalmente convolucional:** substituir todas as camadas de pooling e totalmente conectadas por convoluções transpostas em $G$ ($512 \to 256 \to 128 \to 64 \to 3$) e convoluções com stride em $D$.

<!--en:1a348546-->
2. **Normalização em lote:** normalizar as ativações após cada convolução, *exceto* na camada de saída do gerador e no bloco de entrada do discriminador.

<!--en:fc065211-->
3. **Ativações, inicialização e Adam:** ReLU + saída $\tanh$ em $G$; leaky ReLU ($\text{slope} = 0.2$) em todo $D$; pesos sorteados de $\mathcal{N}(0, 0.02^2)$; Adam com momentum reduzido $\beta_1 = 0.5$.

<!--en:e8e90be1-->
::: {.slide title="Implementando os Blocos do Gerador e do Crítico da DCGAN" only="pytorch"}

<!--en:5a2cf839-->
[Construção em Código]{.kicker}

<!--en:bcce77dd-->
::: {.slide title="Implementando os Blocos do Gerador e do Crítico da DCGAN" only="jax"}

<!--en:5a2cf839-2-->
[Construção em Código]{.kicker}

<!--en:2b40cbf8-->
Inicialização da DCGAN: kernels em $\mathcal{N}(0, 0.02^2)$, escalas de BatchNorm em $\mathcal{N}(1, 0.02^2)$ e médias móveis com decaimento $0.9$:

<!--en:0a270180-->
::: {.slide title="Implementando os Blocos do Gerador e do Crítico da DCGAN (cont.)" only="jax"}

<!--en:5a2cf839-3-->
[Construção em Código]{.kicker}

<!--en:53de967e-->
O bloco do gerador sobreamostra com uma convolução transposta; o bloco do crítico subamostra com uma convolução com stride:

<!--en:6859f9b8-->
::: {.slide title="Implementando os Blocos do Gerador e do Crítico da DCGAN (Redes)" only="jax"}

<!--en:5a2cf839-4-->
[Construção em Código]{.kicker}

<!--en:ad26929f-->
Empilhar os blocos mapeia um vetor latente de 100 dimensões em uma imagem RGB $64 \times 64$ e de volta em uma única pontuação:

<!--en:19d942e0-->
::: {.slide title="Média Móvel Exponencial de Pesos e Recalibração de BatchNorm" only="pytorch"}

<!--en:b5f00f5b-->
[Amortecendo Órbitas Rotacionais]{.kicker}

<!--en:2bc5bedd-->
Como as iterações de gradiente minimax orbitam em torno do equilíbrio (§{sec_gan_convergence}), seu centro de massa fica mais próximo da solução do que a última iteração. Por isso, amostra-se a partir de uma **média móvel exponencial (EMA)** dos parâmetros do gerador:

<!--en:c4f2d78e-->
- **Parametrização por meia-vida ($n_{1/2}$ passos, $\beta = 2^{-1/n_{1/2}}$):**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  Define-se a meia-vida como $32{,}000$ imagens ($n_{1/2} = 125$ passos com tamanho de lote $256$; $500$ passos com tamanho de lote $64$).

<!--en:9d2a1a2b-->
- **Armadilha: estatísticas defasadas da BatchNorm:** copiar buffers de média/variância móveis da rede ativa gera incompatibilidade com os pesos suavizados $\bar{\theta}$. Após o treinamento, executam-se $100$ novos lotes diretos em modo `train()` ($0.9^{100} \approx 3 \times 10^{-5}$) para recalibrar os buffers da BatchNorm para $\bar{\theta}$.

<!--en:a2c4041d-->
::: {.slide title="Média Móvel Exponencial de Pesos e Recalibração de BatchNorm" only="jax"}

<!--en:b5f00f5b-2-->
[Amortecendo Órbitas Rotacionais]{.kicker}

<!--en:2bc5bedd-2-->
Como as iterações de gradiente minimax orbitam em torno do equilíbrio (§{sec_gan_convergence}), seu centro de massa fica mais próximo da solução do que a última iteração. Por isso, amostra-se a partir de uma **média móvel exponencial (EMA)** dos parâmetros do gerador:

<!--en:c4f2d78e-2-->
- **Parametrização por meia-vida ($n_{1/2}$ passos, $\beta = 2^{-1/n_{1/2}}$):**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  Define-se a meia-vida como $32{,}000$ imagens ($n_{1/2} = 125$ passos com tamanho de lote $256$; $500$ passos com tamanho de lote $64$).

<!--en:9d2a1a2b-2-->
- **Armadilha: estatísticas defasadas da BatchNorm:** copiar buffers de média/variância móveis da rede ativa gera incompatibilidade com os pesos suavizados $\bar{\theta}$. Após o treinamento, executam-se $100$ novos lotes diretos em modo `train()` ($0.9^{100} \approx 3 \times 10^{-5}$) para recalibrar os buffers da BatchNorm para $\bar{\theta}$.

<!--en:b432368a-->
::: {.slide title="Média Móvel Exponencial de Pesos e Recalibração de BatchNorm (cont.)" only="jax"}

<!--en:b5f00f5b-3-->
[Amortecendo Órbitas Rotacionais]{.kicker}

<!--en:d80c2dfa-->
`average` é uma única atualização compilada: move cada parâmetro da cópia na direção do modelo ativo e copia o restante do estado, como as estatísticas da BatchNorm:

<!--en:93e63b94-->
::: {.slide title="Resultados de Treinamento da DCGAN em Sprites de Pokémon"}

<!--en:14bf9eab-->
[Baseline de 20 Épocas]{.kicker}

<!--en:7beed333-->
Treinar a DCGAN por $20$ épocas ($2{,}840$ passos com tamanho de lote $256$, $\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$) com a perda logística não saturante clássica produz sprites reconhecíveis e variados:

<!--en:3169b1fd-->
- **Inspeção visual:** os sprites gerados exibem silhuetas e paletas de cores variadas sobre fundos brancos, embora com texturas manchadas de alta frequência.

<!--en:d0193b27-->
- **Perda do crítico abaixo do equilíbrio:** embora `loss_D` ($\sim 0.25\text{--}0.45$) permaneça bem abaixo do nível de palpite aleatório $2\log 2 \approx 1.39$, a normalização em lote e a inicialização $\mathcal{N}(0, 0.02^2)$ evitam o colapso de modas.

<!--en:ae811728-->
::: {.slide title="Por Que Remover a BatchNorm? O Backbone Minimalista da R3GAN"}

<!--en:9ca574c2-->
[De Heurísticas a Objetivos Penalizados]{.kicker}

<!--en:3f445209-->
- **Por que remover a BatchNorm para $R_1 + R_2$?** A normalização em lote acopla todas as amostras de um minilote, o que invalida os gradientes de entrada independentes por amostra $\nabla_{x_i} D(x_i)$ penalizados por $R_1$ e $R_2$.

<!--en:c1c99b0b-->
- **Arquitetura minimalista sem normalização (inspirada na R3GAN, Huang et al., 2024):**
  - **Reamostragem bilinear + convoluções $3 \times 3$:** substitui convoluções transpostas/com stride $4 \times 4$ para evitar artefatos em tabuleiro de xadrez.
  - **Sem camadas de normalização e sem $\tanh$ na saída:** tanto $G$ ($2.8\text{M}$ parâmetros, partindo de uma constante aprendida $4 \times 4 \times 128$ + $z$ projetado) quanto $D$ ($1.6\text{M}$ parâmetros) usam leaky ReLU ($\text{slope} = 0.2$) com inicialização fan-in de He $\mathrm{Var}(w) = \frac{2}{(1 + 0.2^2)\,n_{\mathrm{in}}}$.

<!--en:b461d260-->
::: {.slide title="Implementando o Gerador Sem Normalização" layout="tight"}

<!--en:ccb020e5-->
[Arquitetura em Código]{.kicker}

<!--en:49cc584e-->
- **Base 4×4 + 4 estágios bilineares:** concatena um tensor constante aprendido $4 \times 4 \times 128$ com um vetor latente projetado e faz sobreamostragem via reamostragem bilinear + convoluções $3 \times 3$ + leaky ReLU:

<!--en:dc0074ae-->
::: {.slide title="Implementando o Gerador Sem Normalização (Código)" layout="tight"}

<!--en:ccb020e5-2-->
[Arquitetura em Código]{.kicker}

<!--en:2940236e-->
::: {.slide title="Implementando o Crítico Sem Normalização" layout="tight"}

<!--en:ccb020e5-3-->
[Arquitetura em Código]{.kicker}

<!--en:66aaa1ab-->
- **Linhas independentes no lote:** espelha $G$ com quatro estágios de convolução $3 \times 3$, leaky ReLU e subamostragem bilinear até um mapa de características $4 \times 4$ $\phi(x)$ sem BatchNorm:

<!--en:6259aa2e-->
::: {.slide title="Implementando o Crítico Sem Normalização (Código)" layout="tight"}

<!--en:ccb020e5-4-->
[Arquitetura em Código]{.kicker}

<!--en:5fcdb130-->
::: {.slide title="Uma Ablação Controlada de Objetivos em Três Braços"}

<!--en:0663da23-->
[Delineamento Experimental]{.kicker}

<!--en:32e84cac-->
Treina-se o backbone sem normalização três vezes a partir de pesos iniciais idênticos (Adam $\beta_1 = 0$, $\beta_2 = 0.99$, $\text{lr} = 2 \times 10^{-4}$, tamanho de lote $64$, espelhamentos horizontais, meia-vida da EMA de $500$ passos), alterando um ingrediente do objetivo por vez:

<!--en:8162d4c0-->
| Braço experimental | Perda do crítico $L(D)$ | Penalidade de gradiente $\frac{\gamma}{2}(R_1 + R_2)$ | Passos de treinamento | Hipótese testada |

<!--en:fa0fcd32-->
| **`NS`** | Logística clássica (`gan_loss_D`) | $\gamma = 0$ (nenhuma) | $6{,}000$ | O backbone simples treina sem BatchNorm nem penalidades? |

<!--en:fdf2ee61-->
| **`NS + R1 + R2`** | Logística clássica (`gan_loss_D`) | $\gamma = 10$ | $12{,}000$ | As penalidades centradas em zero $R_1 + R_2$ substituem a BatchNorm? |

<!--en:35dbe314-->
| **`RpGAN + R1 + R2`** | Pareamento relativístico (`rpgan_loss_D`) | $\gamma = 10$ | $12{,}000$ | O ranqueamento pareado melhora em relação à perda logarítmica clássica penalizada? |

<!--en:01dba6a4-->
::: {.slide title="Inclinação do Crítico, Acurácia de Pares e Pesos de Ranqueamento" layout="tight"}

<!--en:2b547e79-->
[Curvas da Dinâmica de Treinamento]{.kicker}

<!--en:b0b9dd59-->
Registrar $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$, a acurácia de ranqueamento pareado $\hat{P}(D(x) > D(x'))$ e o peso de ranqueamento relativístico $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$ a cada $250$ passos explica por que a execução sem penalidade colapsa:

<!--en:dd7363ec-->
- **Inclinação do crítico ($\mathbb{E}_x\|\nabla_x D\|^2$, esquerda):** sem $R_1 + R_2$, a norma do gradiente do crítico sobe $100\times$ mais ($1\text{--}8$ vs. $\sim 0.01$ em ambos os braços penalizados).

<!--en:273f7849-->
- **Acurácia vs. peso de ranqueamento (centro e direita):** os três críticos ordenam corretamente $> 90\%$ dos pares, de modo que a acurácia de ranqueamento sozinha não alerta sobre o colapso. Contudo, o crítico sem penalidade leva $w_{\mathrm{Rp}}$ abaixo de $0.15$, enquanto os críticos penalizados mantêm uma margem pequena de logits ($w_{\mathrm{Rp}} \in [0.25, 0.40]$, diferença mediana $\approx 0.7$).

<!--en:b8b95539-->
::: {.slide title="Comparação Visual: Penalidades Evitam o Colapso"}

<!--en:2112c738-->
[Grades de Sprites Gerados]{.kicker}

<!--en:21457778-->
Avaliando os quatro geradores EMA nos mesmos $64$ vetores latentes `z_show`:

<!--en:89c9a9fc-->
- Sem BatchNorm nem $R_1 + R_2$, o braço `NS` sem penalidade colapsa completamente em uma textura cinza uniforme, ao passo que ambos os braços penalizados (`NS + R1 + R2` e `RpGAN + R1 + R2`) produzem silhuetas nítidas e variadas de sprites sobre fundos brancos limpos.

<!--en:c6e73c89-->
::: {.slide title="Avaliação no Espaço de Características: FID e KID" layout="tight"}

<!--en:f0159241-->
[Métricas Quantitativas de Qualidade]{.kicker}

<!--en:54199155-->
Para comparar geradores quantitativamente, incorporam-se imagens reais e geradas por meio de um extrator de características pré-treinado $\phi(x) \in \mathbb{R}^d$ e calculam-se distâncias em forma fechada entre as distribuições de características:

<!--en:24f70f07-->
- **Fréchet Inception Distance (FID; Heusel et al., 2017):** ajusta gaussianas $\mathcal{N}(\mu_p, \Sigma_p)$ e $\mathcal{N}(\mu_q, \Sigma_q)$ às características reais e geradas e calcula sua distância $W_2$ ao quadrado:
  $$\mathrm{FID} = \|\mu_p - \mu_q\|^2 + \operatorname{tr}\!\Big(\Sigma_p + \Sigma_q - 2\big(\Sigma_p^{1/2}\Sigma_q\Sigma_p^{1/2}\big)^{1/2}\Big)$$
  Captura os dois primeiros momentos; apresenta viés positivo $O(1/n)$ de covariância em amostras finitas.

<!--en:cd71c20c-->
- **Kernel Inception Distance (KID; Bińkowski et al., 2018):** estimador não viesado $\widehat{\mathrm{MMD}}^2$ com kernel polinomial cúbico $k(u, v) = (u^\top v / d + 1)^3$ (compara até o 3º momento; não viesado em qualquer tamanho amostral $n$).

<!--en:1b1c670f-->
::: {.slide title="Avaliação no Espaço de Características: FID e KID (Código)" layout="tight"}

<!--en:f0159241-2-->
[Métricas Quantitativas de Qualidade]{.kicker}

<!--en:787c5433-->
::: {.slide title="Fidelidade vs. Cobertura: Precisão e Revocação k-NN" layout="tight"}

<!--en:20d5e8e3-->
[Estimação de Suporte k-NN]{.kicker}

<!--en:bd718e29-->
Uma única distância como FID ou KID mistura **baixa fidelidade das amostras** (artefatos irreais) com **baixa cobertura de modas** (perda de modas). Kynkäänniemi et al. (2019) separam esses fatores usando bolas dos $K$ vizinhos mais próximos ($K = 3$) no espaço de características:

<!--en:0b363998-->
- Em torno de cada característica real $\phi(x_i)$, trace a bola euclidiana $B(\phi(x_i), r_i)$ até seu $K$-ésimo vizinho real mais próximo; defina $B(\phi(x'_j), r'_j)$ analogamente entre as características geradas:
  $$\mathrm{precision} = \frac{1}{n_q}\sum_{j=1}^{n_q}\mathbb{1}\!\left[\phi(x'_j) \in \bigcup_i B\big(\phi(x_i), r_i\big)\right]$$
  $$\mathrm{recall} = \frac{1}{n_p}\sum_{i=1}^{n_p}\mathbb{1}\!\left[\phi(x_i) \in \bigcup_j B\big(\phi(x'_j), r'_j\big)\right]$$

<!--en:9b53153e-->
- Quando um gerador colapsa em uma única saída, seus raios satisfazem $r'_j \to 0$, levando **$\mathrm{recall} \to 0$**.

<!--en:b718d984-->
::: {.slide title="Fidelidade vs. Cobertura: Precisão e Revocação k-NN (Código)" layout="tight"}

<!--en:20d5e8e3-2-->
[Estimação de Suporte k-NN]{.kicker}

<!--en:e5215078-->
::: {.slide title="Avaliando Execuções contra um Piso Real vs. Real" layout="tall-output"}

<!--en:8ac029fe-->
[Avaliando 4059 Sprites]{.kicker}

<!--en:5bed6823-->
Usando características 128D do classificador de 3 blocos no CIFAR-10 `FeatureCNN` (sprites $64 \times 64$ reduzidos para $32 \times 32$ por pooling médio), avaliam-se $n = 4{,}059$ amostras geradas contra os $4{,}059$ sprites reservados em dois sorteios latentes independentes:

<!--en:03af1577-->
- **1. Piso real vs. real:** dois conjuntos reais disjuntos obtêm $\mathrm{FD} \approx 0.18$ (viés de covariância em amostras finitas), $\widehat{\mathrm{MMD}}^2 \approx 0.000$ e precisão/revocação de $0.95$.

<!--en:b563e641-->
::: {.slide title="Avaliando Execuções contra um Piso Real vs. Real (cont.)"}

<!--en:8ac029fe-2-->
[Avaliando 4059 Sprites]{.kicker}

<!--en:335de6ba-->
- **2. Colapso vs. braços penalizados:** o braço `NS` sem penalidade obtém $\mathrm{FD} \approx 64\text{--}72$ com $\mathrm{recall} = 0.00$; adicionar $R_1 + R_2$ reduz a FD em dez vezes ($\sim 3.5\text{--}5.5$) e restaura a precisão para $\sim 0.35\text{--}0.4$ e a revocação para $\sim 0.4$.

<!--en:2da0588a-->
- **3. Invariância da rede de características:** como o pooling $2 \times 2$ antes de `FeatureCNN` em $32 \times 32$ suaviza as manchas de alta frequência da DCGAN, a DCGAN alcança a menor FD ($\sim 2.0$), apesar de parecer mais manchada em $64 \times 64$.

<!--en:db5473ce-->
::: {.slide title="Interpolação no Espaço Latente vs. Dissoluções Pixel a Pixel"}

<!--en:76209c44-->
[Testando a Suavidade da Variedade]{.kicker}

<!--en:59b3813b-->
Para verificar que `RpGAN + R1 + R2` aprende uma variedade suave de imagens em vez de memorizar modelos discretos, interpolam-se linearmente $64$ pares de códigos latentes, $z_t = (1 - t)z_0 + t z_1$ ($t \in [0, 1]$), e comparam-se $G(z_t)$ com dissoluções pixel a pixel $(1 - t)G(z_0) + t G(z_1)$:

<!--en:97326296-->
- **Transições sobre a variedade:** passos latentes intermediários mantêm toda a precisão 3-NN de características do gerador ($\sim 0.35\text{--}0.38$) e transitam suavemente em forma e cor sem saltos discretos.

<!--en:542afbe6-->
- **Dissoluções fora da variedade:** misturas pixel a pixel criam duplas exposições fantasmagóricas cuja precisão de características cai pela metade ($\sim 0.18\text{--}0.21$).

<!--en:f14e1a83-->
::: {.slide title="Sobreajuste do Crítico e Aumento de Dados Sem Vazamento"}

<!--en:3573544c-->
[Armadilha de Generalização com Poucos Dados]{.kicker}

<!--en:d16ea3fa-->
- **Risco de sobreajuste em conjuntos pequenos:** sob $R_1 + R_2$, a lacuna treino–validação do crítico permanece minúscula ($+0.02\text{--}0.05$) em $36{,}538$ sprites, mas conjuntos menores exigem aumento de dados para evitar memorização pelo crítico.

<!--en:d5350e55-->
- **Por que aumentar apenas imagens reais causa vazamento:** aplicar um espelhamento aleatório $T_\rho$ apenas às imagens reais treina $G$ para igualar $T_\rho p$ (gerando cópias voltadas para a direita de sprites estritamente voltados para a esquerda).

<!--en:791eb4be-->
- **Aumento sem vazamento (ADA / DiffAugment):** aplicar $T_\rho$ invertível ($\rho \neq \frac{1}{2}$) **tanto** às imagens reais quanto às geradas dentro de $D$, de modo que $T_\rho q = T_\rho p \implies q = p$.

<!--en:1d3250fe-->
::: {.slide title="Teste de Conceitos: Convoluções, Métricas e Espelhamentos"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:8bc0297f-->
Teste seu entendimento sobre arquiteturas de GANs convolucionais e métricas de avaliação:

<!--en:9738d455-->
1. **Escalonamento de $\gamma$ com a resolução:** suponha que uma imagem $64 \times 64$ $x$ seja sobreamostrada para $128 \times 128$ replicando cada pixel em um bloco $2 \times 2$ ($Ux$), e que um crítico $128 \times 128$ $D'(Ux) = D(x)$ tire a média de cada bloco $2 \times 2$ de volta. Como $\|\nabla D'(Ux)\|^2$ se compara a $\|\nabla D(x)\|^2$, e como $\gamma'$ deve escalar com a resolução $r$ para manter a penalidade invariante?

<!--en:1fc8339e-->
2. **Diagnosticando modos de falha por precisão e revocação:** o Gerador A obtém $(\text{precision}, \text{recall}) = (0.78, 0.01)$, enquanto o Gerador B obtém $(\text{precision}, \text{recall}) = (0.12, 0.68)$. Qual modo de falha cada gerador apresenta?

<!--en:557b98b6-->
**Respostas:**

<!--en:b2c4dafe-->
1. Como cada pixel de $x$ se divide entre $4$ pixels de $Ux$ com peso $\frac{1}{4}$ cada, vale $\|\nabla D'(Ux)\|^2 = 4 \cdot \frac{1}{16}\|\nabla D(x)\|^2$ $= \mathbf{\frac{1}{4}\|\nabla D(x)\|^2}$. Para manter a penalidade invariante quando a resolução dobra, o peso deve quadruplicar: **$\gamma' = 4\gamma \propto r^2$**.

<!--en:8e071ade-->
2. O **Gerador A** tem alta precisão, mas revocação quase nula: sofre de **colapso de modas** (emitindo amostras realistas de apenas uma ou poucas modas). O **Gerador B** tem baixa precisão, mas alta revocação: cobre amplamente o suporte dos dados, mas produz muitas **imagens espúrias ruidosas e de baixa fidelidade**.

<!--en:ffd482b1-->
::: {.slide title="Teste de Conceitos: Convoluções, Métricas e Espelhamentos (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:1d3a1a7c-->
3. **Vazamento de espelhamentos horizontais:** suponha que uma fração $\alpha$ dos sprites verdadeiros esteja voltada para a esquerda sem equivalente voltado para a direita, enquanto todos os demais sprites sejam simétricos por reflexão. Se apenas as imagens reais de treinamento forem espelhadas com probabilidade $\frac{1}{2}$, que fração das amostras geradas por um gerador ótimo estará voltada para a direita?

<!--en:23db34b8-->
**Resposta:**

<!--en:9731ed3c-->
3. O gerador iguala a distribuição simetrizada por espelhamento $T_{1/2}p$, na qual metade da massa assimétrica $\alpha$ voltada para a esquerda passa a ficar voltada para a direita — logo, uma fração **$\alpha / 2$** das amostras geradas estará voltada para a direita.

<!--en:4ae564a6-->
::: {.slide title="Resumo: GANs Convolucionais e Avaliação de Imagens"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:c1d616dd-->
- **Das heurísticas da DCGAN à R3GAN:** reamostragem bilinear + convoluções $3 \times 3$ eliminam os padrões em tabuleiro de xadrez das convoluções transpostas, enquanto remover a BatchNorm mantém as linhas do lote independentes para penalidades de gradiente $R_1 + R_2$ exatas por amostra.

<!--en:98821b57-->
- **Média móvel exponencial de pesos (EMA):** suaviza órbitas minimax rotacionais ($\bar{\theta} \leftarrow \beta\bar{\theta} + (1-\beta)\theta$); exige $100$ novas passagens em modo `train()` para recalibrar os buffers da BatchNorm quando presente.

<!--en:abe10f69-->
- **Métricas complementares de características:** calibre a **FID** contra o piso $+O(1/n)$ real vs. real, use a **KID** para comparações não viesadas em $n$ finito e relate **precisão e revocação $K$-NN** para separar fidelidade de cobertura de modas.
