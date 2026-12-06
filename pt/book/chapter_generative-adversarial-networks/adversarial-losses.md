<!--en:459023a5-->
# Perdas Adversárias Além das GANs

<!--en:406dbd51-->
Ao prever um único escalar, como o preço de um imóvel, minimizar o erro quadrático médio (perda $L_2$) é prática padrão. Em problemas de geração condicional de imagens, como super-resolução (mapear uma miniatura de baixa resolução $c$ para uma imagem de alta resolução $x$) ou tradução de esboço para foto (pix2pix, :citet:`Isola.Zhu.Zhou.ea.2017`), perdas de regressão $L_2$ e $L_1$ pixel a pixel produzem saídas borradas. Muitas texturas distintas de alta resolução correspondem à mesma entrada de baixa resolução, e minimizar o erro quadrático pixel a pixel força a rede a produzir sua média condicional $\mathbb{E}[x \mid c]$, um borrão que não pertence a nenhuma das imagens nítidas plausíveis. Combinar a perda de regressão com um discriminador $D(x, c)$ que pontua se a saída é uma imagem realista para a condição $c$ restaura detalhes nítidos de alta frequência.

<!--en:dcf38e64-->
Esse mecanismo explica por que as perdas adversárias continuam amplamente usadas mesmo após os modelos de difusão e de flow matching (:numref:`chap_diffusion`) terem substituído GANs isoladas na síntese geral de imagens. Um discriminador aprendido ainda treina geradores de um passo destilados de modelos de difusão de múltiplos passos, os autoencoders de imagens (tokenizadores) sobre os quais operam os modelos de difusão latente e os vocoders neurais de áudio que reconstroem formas de onda de fala a partir de espectrogramas. A seguir, analisamos o efeito de suavização pela média condicional em um problema mínimo de regressão bimodal, demonstramos por que a destilação de um passo a partir de um professor de remoção de ruído em alto ruído colapsa para a média condicional sem um discriminador e resumimos onde as perdas adversárias são empregadas em pipelines generativos modernos.

<!--en:0682ddb2-->
## Médias Condicionais e Alvos Multimodais

<!--en:b39714c3-->
### A Decomposição da Média Condicional

<!--en:2feda223-->
Seja $g(c)$ um preditor determinístico de $x$ dada a condição $c$, e seja $\mu(c) = \mathbb{E}[x \mid c]$ a média condicional. Somar e subtrair $\mu(c)$ dentro de $\mathbb{E}[\|x - g(c)\|^2]$ elimina o termo cruzado $2\,\mathbb{E}[\langle x - \mu(c), \mu(c) - g(c) \rangle] = 0$ (pela esperança iterada dado $c$), restando a decomposição ortogonal:

<!--en:f8046c22-->
O primeiro termo é a variância condicional irredutível $\operatorname{Var}(x \mid c)$, e o segundo é a distância quadrática entre $g(c)$ e $\mu(c)$. Assim, o erro quadrático é unicamente minimizado pela média condicional $g^\star(c) = \mu(c)$. Quando $p(x \mid c)$ é unimodal e concentrada, $\mu(c)$ é um alvo representativo; quando $p(x \mid c)$ é multimodal, $\mu(c)$ cai na região de baixa densidade entre as modas. Substituir a perda $L_2$ pela perda $L_1$ $\mathbb{E}[|x - g(c)|]$ apenas troca a média condicional pela mediana condicional coordenada a coordenada (Exercício :exref:`ex_adversarial-losses-mean-and-median`), que da mesma forma fica fora do suporte de uma distribuição bimodal simétrica.

<!--en:edaf0e92-->
### Um Benchmark Bimodal de Duas Bandas

<!--en:2ee4f377-->
Considere uma distribuição condicional 1D com $c \sim \textrm{Uniform}[-1, 1]$ e duas bandas paralelas de dados separadas por um corredor vazio:

<!--en:e642bce1-->
A média condicional $\mu(c) = c$ percorre o corredor vazio entre as bandas $x = c \pm 1$, atingindo $\mathbb{E}[(x - \mu(c))^2] = 1 + 0.05^2 = 1.0025$. Em contraste, um preditor que se compromete com a banda superior $g(c) = c + 1$ apresenta erro quadrático $\tfrac12(0) + \tfrac12(2^2) + 0.05^2 = 2.0025$ — o dobro do valor. Portanto, o erro quadrático penaliza o comprometimento com uma moda válida dos dados.

<!--en:0c1f6341-->
Um discriminador condicional $D(x, c)$, por outro lado, estima o logaritmo da razão de densidades (:numref:`sec_gan_conditional`):

<!--en:9f2cb398-->
No corredor vazio em que $p(x, c) \approx 0$, $D^\star(x, c)$ é fortemente negativo, de modo que minimizar a perda adversária não saturante $-\log \sigma(D(\hat x, c))$ força o preditor $\hat x = g(c)$ para uma das bandas de dados de alta densidade.

<!--en:4b6ff38c-->
Testamos isso treinando dois MLPs idênticos de 2 camadas ocultas com ativação $\tanh$ (`g_mse` e `g_adv`) a partir dos mesmos pesos iniciais: `g_mse` minimiza o erro quadrático, enquanto `g_adv` é treinado contra um discriminador leaky-ReLU $D(x, c)$ usando `d2l.gan_loss_D` e `d2l.gan_loss_G` (:numref:`sec_gan_convergence`).

<!--en:72917b8c-->
O primeiro estudante minimiza o erro quadrático com o Adam, com taxa de aprendizado decaindo segundo um cosseno de 0.01 até zero ao longo de 2000 passos. Não precisamos de experimento para saber onde ele termina: pela :eqref:`eq_beyond_condmean`, ele deve seguir a reta $x = c$, a uma unidade de distância de cada banda. Ele serve de controle para o segundo estudante.

<!--en:d37088af-->
O segundo estudante joga o jogo de perda logarítmica, com as perdas `d2l.gan_loss_D` e `d2l.gan_loss_G` da :numref:`sec_gan_convergence`. Em cada passo, o crítico dá um passo de regressão logística em pares reais $(x, c)$ contra pares previstos $(\hat x, c)$, e então o estudante dá um passo em $-\log \sigma\big(D(\hat x, c)\big)$ contra o crítico atualizado. A previsão entra no jogo com o ruído de observação dos dados, $\hat x = g(c) + 0.05\,\xi'$ com um novo $\xi' \sim \mathcal{N}(0, 1)$, de modo que as duas distribuições diferem em onde concentram sua massa, e não em quão suaves são. Como um jogo avança mais devagar que uma regressão, esse estudante recebe 8000 passos; o estudante de erro quadrático já está no ótimo após 2000 passos, e mais passos não o moveriam.

<!--en:9e6ab311-->
Três números resumem cada estudante em uma grade de 201 entradas: a distância média de sua curva até a banda mais próxima, a distância média até a média condicional $x = c$ e a fração de entradas nas quais a curva dista mais de 0.25 de ambas as bandas.

<!--en:b4bb506a-->
Traçar ambas as curvas aprendidas em `curves` sobre a amostra de treinamento `(c_data, x_data)` ao lado da média condicional tracejada $x = c$ torna imediatamente visível a diferença entre a regressão e o treinamento adversário:

<!--en:c38bd3ff-->
Como previsto, o modelo de erro quadrático `g_mse` acompanha a média condicional $\mu(c) = c$ pelo corredor vazio (a cerca de uma unidade de qualquer uma das bandas, com $100\%$ das previsões fora das bandas). O modelo adversário `g_adv` compromete-se com bandas de dados válidas (a poucos centésimos da banda mais próxima em média, com no máximo $2\%$ dos pontos cruzando o corredor).

<!--en:331c5c23-->
Observe a contrapartida percepção–distorção fundamental :cite:`Blau.Michaeli.2017`: mesmo um amostrador estocástico ideal $\hat x \sim p(x \mid c)$ tem erro quadrático esperado $2\,\operatorname{Var}(x \mid c)$ — o dobro do MSE (ou $3\text{ dB}$ a menos de PSNR) da média condicional borrada $\mu(c)$ (Exercício :exref:`ex_adversarial-losses-perfect-sampler`). Além disso, como uma função determinística $g(c)$ pode produzir apenas um valor por entrada $c$, cobrir *ambas* as bandas simultaneamente exige passar uma variável latente estocástica $z$ junto com $c$: $\hat x = g(c, z)$ (Exercício :exref:`ex_adversarial-losses-latent-bit`).

<!--en:e69310a1-->
## Discriminadores na Destilação de Difusão

<!--en:938213a4-->
### Removedores de Ruído como Médias Condicionais

<!--en:7d7322b2-->
Os modelos de difusão e de flow matching (:numref:`chap_diffusion`) treinam uma rede removedora de ruído por erro quadrático para prever dados limpos $x_0$ a partir de uma entrada ruidosa $x_\tau = x_0 + \tau\xi$ ($\xi \sim \mathcal{N}(0, I)$). Pela :eqref:`eq_beyond_condmean`, o removedor de ruído ótimo calcula a média condicional a posteriori $\mathbb{E}[x_0 \mid x_\tau]$ (:numref:`sec_diffusion-denoising`). Em altos níveis de ruído $\tau$, muitas imagens limpas são compatíveis com $x_\tau$, de modo que $\mathbb{E}[x_0 \mid x_\tau]$ é uma média borrada; amostradores de múltiplos passos evitam retornar essa média dando muitos passos pequenos desde o ruído alto até $\tau \to 0$.

<!--en:0b297d0a-->
Ao *destilar* um professor de difusão de múltiplos passos em um gerador estudante rápido de um passo (:numref:`sec_diffusion-few-step`), uma abordagem comum adiciona ruído $\tau\xi$ à saída $\hat x$ do estudante e faz a regressão de $\hat x$ em direção à estimativa sem ruído $\mathbb{E}[x_0 \mid \hat x + \tau\xi]$ do professor congelado. Em ruído alto $\tau$, contudo, o alvo sem ruído do professor é ele próprio uma média condicional — puxando o estudante de um passo de volta para a média borrada, a menos que um crítico adversário seja incluído.

<!--en:e4f571a9-->
### Destilação em Forma Fechada no Benchmark de Duas Bandas

<!--en:99930088-->
No problema de duas bandas da :eqref:`eq_beyond_twoband`, o professor exato de remoção de ruído ótimo de Bayes no nível de ruído $\tau$ tem forma fechada. Dada uma observação ruidosa $\tilde x = x + \tau\xi$ de um ponto na banda $b \in \{-1, +1\}$, temos $\tilde x \mid c, b \sim \mathcal{N}(c + b, \tau^2 + 0.05^2)$. Pela regra de Bayes, a razão de chances logarítmica a posteriori de $b = +1$ contra $b = -1$ é $2(\tilde x - c)/(\tau^2 + 0.05^2)$, fornecendo o centro médio de banda a posteriori:

<!--en:4e6b54b8-->
Equipamos agora cada estudante $g(c, z)$ com uma variável latente gaussiana 1D $z \sim \mathcal{N}(0, 1)$ para que ele tenha capacidade de cobrir ambas as bandas, e comparamos três objetivos de treinamento no nível de ruído do professor $\tau = 2$:

<!--en:6d009697-->
1. *Apenas regressão*: minimizar $\|\hat x - \operatorname{stop\_grad}(\text{teacher}(\hat x + \tau\xi, c, \tau))\|^2$. Como a inclinação da :eqref:`eq_beyond_teacher` em $\tilde x$ é no máximo $(\tau^2 + 0.05^2)^{-1} \approx \tfrac14 < 1$ em $\tau = 2$, a equação de ponto fixo $u = \mathbb{E}_\xi[\tanh((u + \sqrt{\tau^2 + 0.05^2}\,\xi)/(\tau^2 + 0.05^2))]$ para o deslocamento $u = g(c, z) - c$ possui o único ponto fixo de contração $u = 0$ (o corredor vazio).

<!--en:0df62ab1-->
2. *Apenas crítico*: treinar $g(c, z)$ contra um discriminador condicional $D(x, c)$ com `d2l.gan_loss_D` e `d2l.gan_loss_G`.

<!--en:6cfad6c8-->
3. *Crítico + regressão*: somar a perda adversária e a perda de regressão do professor com pesos iguais (como na destilação de difusão adversária, ADD, :citet:`Sauer.Lorenz.Blattmann.ea.2023`).

<!--en:f689ab33-->
Um estudante passa a ser uma distribuição de saídas em cada $c$. A função `band_shares` avalia-o nas 201 entradas do primeiro experimento e em 64 quantis igualmente espaçados da variável latente, retornando a distância média até a banda mais próxima e as frações de saídas a menos de 0.25 da banda superior e da banda inferior.

<!--en:caa1cc83-->
Cada estudante é treinado a partir de três sementes. Dentro de uma mesma semente, os três estudantes partem dos mesmos pesos e veem os mesmos dados.

<!--en:b2ba4445-->
Os resultados nas três sementes confirmam a análise de ponto fixo:

<!--en:7663dd9c-->
- *Regressão no professor de alto ruído* colapsa $100\%$ das saídas no corredor vazio (a cerca de uma unidade de qualquer banda), ignorando a variável latente $z$.

<!--en:2cb0e85b-->
- *Apenas crítico* e *Crítico + regressão* posicionam ambos $98\text{--}99\%$ das saídas diretamente sobre as duas bandas de dados (distância média de poucos centésimos, sempre abaixo de $0.1$), dividindo a massa de probabilidade igualmente ($\sim 49\% / 49\%$) entre as bandas superior e inferior por meio de $z$. Como as bandas têm largura estreita $\sigma = 0.05$, a inclinação restauradora do crítico ótimo ($\delta / 0.05^2 = 400\delta$) domina com folga a suave atração para o centro exercida pelo professor de alto ruído.

<!--en:5b6daf8c-->
### Destilação, Autoencoders e Vocoders em Escala

<!--en:ae959f06-->
Essa combinação de uma âncora de regressão ou perceptual com um discriminador adversário aparece em três grandes classes de sistemas generativos modernos:

<!--en:f2960c5f-->
1. **Destilação de Difusão Adversária (ADD e DMD2):** o ADD :cite:`Sauer.Lorenz.Blattmann.ea.2023` treina um gerador de imagens de um passo combinando uma perda de regressão em um professor removedor de ruído com um discriminador construído sobre características congeladas do DINOv2, encontrando a mesma ordenação do nosso experimento acima (a regressão no professor sozinha produz imagens borradas, enquanto adicionar o discriminador gera amostras nítidas em um passo). A destilação por correspondência de distribuição (DMD, :citet:`Yin.Gharbi.Zhang.ea.2024`) usa a diferença entre o escore de um professor congelado $\nabla_x \log p_\tau$ e o escore de um modelo de difusão da distribuição gerada $\nabla_x \log q_\tau$ para descer $D_{\textrm{KL}}(q_\tau \,\|\, p_\tau)$. Já encontramos essa diferença antes: $\nabla_x \log p_\tau - \nabla_x \log q_\tau = \nabla_x \lambda_\tau$ é o gradiente de entrada do crítico ótimo $\lambda_\tau = \log(p_\tau/q_\tau)$ entre as distribuições com ruído. A atualização do gerador na DMD é, portanto, a atualização de KL reversa não ponderada ($w = 1$) do Exercício :exref:`ex_gan-generator-weight-divergences`, com a inclinação do crítico fornecida por duas redes de escore em vez de um discriminador. Como ambas as distribuições recebem ruído, seus suportes se sobrepõem em todo nível de ruído $\tau > 0$, o que corresponde ao ruído de instância da :numref:`subsec_gan_disjoint_supports`. O DMD2 :cite:`Yin.Gharbi.Park.ea.2024` adiciona um discriminador adversário contra imagens reais para que o estudante de um passo possa superar a qualidade do professor.

<!--en:f4fd6c32-->
2. **Autoencoders de Imagens Latentes (Tokenizadores):** modelos de difusão latente (:numref:`sec_diffusion-latent`) comprimem imagens em um espaço latente de menor dimensão usando um autoencoder (como o VQGAN ou o VAE do Stable Diffusion, :citet:`Esser.Rombach.Ommer.2021,Rombach.Blattmann.Lorenz.ea.2022`). Como o código latente comprimido deixa texturas locais finas subdeterminadas, o treinamento do decodificador com perdas $L_1/L_2$ pixel a pixel e perceptuais (LPIPS) é complementado com um discriminador em nível de patch (PatchGAN) para garantir texturas nítidas de alta frequência.

<!--en:5984b9f1-->
3. **Vocoders Neurais de Fala:** pipelines de conversão de texto em fala normalmente preveem um mel-espectrograma (que especifica magnitudes de frequência por quadro, mas descarta a fase) e usam um vocoder como o HiFi-GAN :cite:`Kong.Kim.Bae.2020` para inverter o espectrograma em uma forma de onda de áudio. Como o valor esperado de uma senoide $\sin(\omega n + \vartheta)$ sobre uma fase desconhecida $\vartheta \sim \textrm{Uniform}[-a, a]$ encolhe em amplitude por $\sin(a)/a$ (anulando-se completamente para $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$, Exercício :exref:`ex_adversarial-losses-phase`), a regressão direta da forma de onda colapsa em silêncio; o HiFi-GAN, em vez disso, combina uma perda $L_1$ no mel-espectrograma e uma perda de correspondência de características nas ativações do discriminador com discriminadores de forma de onda de múltiplos períodos e múltiplas escalas.

<!--en:75054aad-->
## Comparando os Objetivos Adversários Deste Capítulo

<!--en:6f0e4e44-->
A :numref:`tab_gan_games` sintetiza as seis formulações adversárias estudadas ao longo deste capítulo em três dimensões: o que o crítico ótimo estima, como ele pontua as entradas e como a classe de funções do crítico é regularizada.

<!--en:f65f7f1c-->
:Resumo dos objetivos adversários analisados neste capítulo.

<!--en:8d2e8696-->
| objetivo | estimativa do crítico ótimo | regra de pontuação | restrição / regularização do crítico | comportamento em suportes disjuntos (no crítico ótimo) |

<!--en:3cf54432-->
| perda logarítmica / $f$-GAN (:numref:`sec_basic_gan`, :numref:`sec_gan_objectives`) | $\log(p/q)$, ou $f'(p/q)$ | classificação de amostra única | irrestrito | satura |

<!--en:46b71a03-->
| hinge (:numref:`sec_gan_objectives`) | $\operatorname{sign}\log(p/q)$ | classificação por margem | irrestrito (ou norma espectral) | satura (linear até $2/\kappa$ com crítico $\kappa$-Lipschitz) |

<!--en:77c406fa-->
| MMD (:numref:`sec_gan_objectives`) | $p - q$ suavizado por kernel (testemunha) | diferença de médias | bola unitária em RKHS | gradiente não nulo dentro da largura de banda $s$ do kernel |

<!--en:b5b7d8b0-->
| Wasserstein-1 (:numref:`sec_gan_objectives`) | potencial de Kantorovich | diferença de médias | bola 1-Lipschitz (p. ex., WGAN-GP) | inclinação unitária em qualquer separação |

<!--en:6bbbfc5b-->
| RpGAN (:numref:`sec_gan_relativistic`) | $\log(p/q) + c$ | ranqueamento pareado de Bradley–Terry | irrestrito | satura |

<!--en:b5da4a4c-->
| R3GAN: RpGAN + $R_1 + R_2$ (:numref:`sec_gan_convergence`) | $\log(p/q)$ filtrado em passa-baixas abaixo da escala $2\sqrt{\gamma}$ | ranqueamento pareado de Bradley–Terry | penalidade de gradiente de entrada centrada em zero sobre $p$ e $q$ | interpolação suave através de lacunas via rede penalizada |

<!--en:e6bc5681-->
Em comparação com modelos iterativos de difusão e de fluxo (:numref:`chap_diffusion`), os geradores adversários oferecem inferência em uma única passagem e saídas nítidas em problemas inversos subdeterminados, em contrapartida a quatro desafios inerentes: (i) ausência de avaliação explícita de verossimilhança, (ii) dinâmica minimax acoplada entre duas redes que exige penalidades de gradiente calibradas, (iii) penalidade intrínseca fraca para modas descartadas (:numref:`subsec_gan_mode_dropping`) e (iv) possíveis instabilidades de treinamento em larga escala :cite:`Brock.Donahue.Simonyan.2019`. No próximo capítulo (:numref:`chap_diffusion`), passamos aos modelos de difusão e de flow matching, que substituem o treinamento minimax pela remoção iterativa de ruído em múltiplos passos.

<!--en:30ac03ff-->
## Resumo

<!--en:1481ad4d-->
Minimizar o erro quadrático $\mathbb{E}[\|x - g(c)\|^2]$ conduz um preditor para a média condicional $\mu(c) = \mathbb{E}[x \mid c]$ (:eqref:`eq_beyond_condmean`), que tira a média entre modas distintas sempre que o alvo $x$ é ambíguo dado $c$. Combinar o preditor com um discriminador condicional $D(x, c)$ que estima $\log(p(x, c)/q(x, c))$ penaliza previsões em corredores de baixa densidade entre modas e força as saídas para a variedade dos dados, trocando um aumento de até duas vezes no MSE ($3\text{ dB}$ em PSNR) por realismo perceptual :cite:`Blau.Michaeli.2017`. Como um removedor de ruído de difusão também calcula a média a posteriori $\mathbb{E}[x_0 \mid x_\tau]$, destilar um gerador de um passo por regressão direta contra um removedor de ruído em alto ruído contrai as previsões para a média borrada, a menos que um crítico adversário seja incluído. Pela mesma razão, discriminadores adversários permanecem componentes essenciais de autoencoders de imagens latentes, vocoders neurais de fala e geradores de difusão destilados de um passo.

<!--en:2294243a-->
## Exercícios

<!--en:83b06ae0-->
1. **Contrapartida percepção–distorção de um amostrador ideal.** Seja $\hat x \sim p(x \mid c)$ sorteado independentemente de $x$ dado $c$, de modo que o preditor reproduza exatamente a verdadeira distribuição condicional $p(x \mid c)$ :cite:`Blau.Michaeli.2017`.
    1. Use a :eqref:`eq_beyond_condmean` para provar que $\mathbb{E}\big[(x - \hat x)^2\big] = 2\, \mathbb{E}\big[(x - \mu(c))^2\big]$. Quantos decibéis de PSNR ($10 \log_{10}(x_{\max}^2 / \text{MSE})$) um amostrador exato perde em relação à média condicional $\mu(c)$?
    1. Na distribuição de duas bandas da :eqref:`eq_beyond_twoband`, compare o erro quadrático esperado do amostrador exato com o de $\mu(c) = c$ ($1.0025$) e com o do preditor de banda única $g(c) = c + 1$ ($2.0025$). Qual dos três não pode ser distinguido dos dados reais por um crítico ótimo $D(x, c)$?
    1. Sejam $x \sim \mathcal{N}(0, 1)$ e $c = x + \tau\xi$ com $\xi \sim \mathcal{N}(0, 1)$ independente. Mostre que o preditor linear determinístico $\hat x = c / \sqrt{1 + \tau^2}$ reproduz a distribuição marginal $\mathcal{N}(0, 1)$ de $x$, e calcule a razão entre seu MSE e o da média condicional $\mathbb{E}[x \mid c]$ para $\tau \in \{0.1, 1, 10\}$.
   :exlabel:`ex_adversarial-losses-perfect-sampler`

<!--en:b3aa28dc-->
1. [code] **Média condicional versus mediana condicional ($L_2$ vs. $L_1$).** Minimizar o erro absoluto $\mathbb{E}[|x - g(c)|]$ produz uma mediana condicional $x_{\textrm{med}}(c)$ que satisfaz $P(x \leq x_{\textrm{med}}(c) \mid c) = \tfrac12$.
    1. Se o deslocamento $b$ na :eqref:`eq_beyond_twoband` assume os valores $(-1, 0, +1)$ com probabilidades $(\tfrac13, \tfrac13, \tfrac13)$ ou $(\tfrac14, \tfrac14, \tfrac12)$, encontre a média condicional e a mediana condicional em cada caso e indique se cada uma delas pertence a uma banda de dados.
    1. No problema de duas bandas com probabilidade a priori assimétrica $P(b = +1) = r$, calcule a média condicional em função de $r$, mostre que para $r = \tfrac34$ a mediana condicional fica na banda superior e caracterize o risco $L_1$ ao longo do corredor $g(c) - c \in (-1, 1)$ quando $r = \tfrac12$.
    1. Treine uma cópia de `g_mse` usando perda $L_1$ nas configurações dos itens (a) e (b) e compare as curvas aprendidas com suas previsões analíticas.
   :exlabel:`ex_adversarial-losses-mean-and-median`

<!--en:66b6e921-->
1. [code] **Adicionando uma variável latente binária.** ● Amplie o estudante da :numref:`subsec_gan_beyond_capacity` com uma variável latente binária uniforme independente $z \in \{-1, +1\}$ de modo que $\hat x = g(c, z)$, enquanto o crítico continua pontuando pares $(x, c)$.
    1. Treine um estudante com erro quadrático e outro de forma adversário, e verifique para quais bandas $z = -1$ e $z = +1$ são mapeados. Por que o estudante de erro quadrático ignora $z$?
    1. A estimação implícita de máxima verossimilhança (IMLE, :citet:`Li.Malik.2018`) minimiza $\mathbb{E}_{(c, x)}[\min_{z \in \{-1, +1\}} (g(c, z) - x)^2]$ sem um crítico. Treine um estudante com essa perda e explique por que tomar o mínimo sobre $z$ em cada ponto de dados força ambos os estados latentes a cobrir bandas distintas.
   :exlabel:`ex_adversarial-losses-latent-bit`

<!--en:8ff341bf-->
1. **Otimização discriminativa direta (DDO).** A DDO :cite:`Zheng.Chen.Chen.ea.2025` faz o ajuste fino de um modelo de verossimilhança $q_\theta$ contra uma cópia de referência congelada $q_{\textrm{ref}}$ parametrizando o crítico diretamente como o logaritmo da razão de verossimilhanças $D_\theta(x) = \log(q_\theta(x) / q_{\textrm{ref}}(x))$ e minimizando a perda logística do discriminador $J(\theta) = -\mathbb{E}_{x \sim p}[\log \sigma(D_\theta(x))] - \mathbb{E}_{x \sim q_{\textrm{ref}}}[\log \sigma(-D_\theta(x))]$ a partir de $\theta = \theta_{\textrm{ref}}$.
    1. Mostre que, se $q_\theta = p$, então $D_\theta(x)$ é igual ao crítico ótimo $D^\star(x)$ entre $p$ e $q_{\textrm{ref}}$.
    1. Usando $\mathbb{E}_{x \sim q_\theta}[\nabla_\theta \log q_\theta(x)] = 0$, mostre que na inicialização ($\theta = \theta_{\textrm{ref}}$, em que $D_\theta(x) = 0$), o gradiente $\nabla_\theta J(\theta)$ é igual a $\tfrac12$ vezes o gradiente da log-verossimilhança negativa $-\nabla_\theta \mathbb{E}_{x \sim p}[\log q_\theta(x)]$.
   :exlabel:`ex_adversarial-losses-ddo-plays-log-loss`

<!--en:0463b050-->
1. **Ambiguidade de fase e média de formas de onda em vocoders de fala.** Modele um único quadro de áudio de comprimento $N$ como uma senoide $x_n = \sin(\omega n + \vartheta)$ para $n = 0, \ldots, N - 1$, em que a frequência $\omega$ é conhecida a partir do espectrograma e a fase $\vartheta \sim \textrm{Uniform}[-a, a]$ ($0 < a \leq \pi$) não é observada.
    1. Mostre que a forma de onda média condicional $\mathbb{E}_\vartheta[x_n] = \frac{\sin a}{a}\sin(\omega n)$ tem amplitude atenuada por $\frac{\sin a}{a}$ (anulando-se em silêncio quando $a = \pi$).
    1. Para $\omega = 2\pi k / N$ ($0 < k < N/2$), mostre que as magnitudes da transformada discreta de Fourier $|\hat x_m|$ independem de $\vartheta$.
    1. Se dois quadros adjacentes são gerados com fases independentes $\vartheta_1 \neq \vartheta_2$, as perdas de magnitude da DFT por quadro são nulas em cada quadro individualmente. Qual artefato ocorre na fronteira entre os quadros e por que um discriminador de forma de onda no domínio do tempo o detecta?
   :exlabel:`ex_adversarial-losses-phase`

<!--en:58234517-->
[Discussões](https://d2l.discourse.group/t/36814)

<!--en:17e6e862-->
Perdas Adversárias Além de GANs Isoladas<br>**borramento pela média condicional · contrapartida percepção–distorção · destilação de difusão (ADD e DMD2) · críticos de patches VQGAN · vocoders de fala HiFi-GAN**

<!--en:6090b2ea-->
::: {.slide title="Por Que a Regressão Pixel a Pixel Borra Alvos Multimodais"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:4cb40cad-->
- **A falha de suavização das perdas pontuais:** em tarefas com múltiplas saídas plausíveis $x$ por condição $c$ (super-resolução, inpainting, inversão de espectrograma), minimizar $L_2$ ou $L_1$ pixel a pixel força o preditor $g(c)$ a produzir a **média condicional** ou a mediana — um borrão que não pertence a nenhuma das modas.

<!--en:bf221b7d-->
- **Onde críticos adversários continuam essenciais hoje:** (1) destilação de difusão de um passo (ADD / SDXL-Turbo, DMD2), (2) autoencoders de imagens latentes (VQGAN, VAE do Stable Diffusion) e (3) vocoders neurais de fala (HiFi-GAN).

<!--en:06099f1c-->
::: {.slide title="A Decomposição Ortogonal da Média Condicional"}

<!--en:b0b2c77d-->
[Por Que L₂ Faz a Média da Ambiguidade]{.kicker}

<!--en:d2dd9303-->
- **Minimizador único em $L_2$:** somar e subtrair $\mu(c) = \mathbb{E}[x \mid c]$ elimina o termo cruzado por esperança iterada, provando que $g^\star(c) = \mu(c)$ pixel a pixel.

<!--en:450633a9-->
- **Vazio multimodal:** quando $p(x \mid c)$ é bimodal, tanto a média condicional $\mu(c)$ ($L_2$) quanto a mediana condicional ($L_1$) ficam no vazio de baixa densidade entre as modas.

<!--en:a1298380-->
::: {.slide title="O Benchmark Bimodal de Duas Bandas"}

<!--en:ee6baa3f-->
[Benchmark Analítico Mínimo]{.kicker}

<!--en:9fe79ca6-->
- **Média condicional $\mu(c) = c$ (corredor vazio):** fica a $20\sigma$ de distância de todo ponto de dados, mas ainda assim atinge o menor MSE possível de **$1.0025$**.

<!--en:233bdf6d-->
- **Preditor na banda $g(c) = c + 1$:** cai sempre sobre dados válidos, mas incorre em MSE de **$2.0025$** ($2\times$ maior).

<!--en:c4dcf445-->
- **Crítico adversário $D(x, c)$:** penaliza o corredor vazio ($D^\star = \log(p/q) \ll 0$) e empurra as previsões para uma banda válida.

<!--en:4d33cce4-->
::: {.slide title="Treinando Preditores de Erro Quadrático vs. Adversários" only="pytorch"}

<!--en:ab269957-->
[Comparação Controlada em Código]{.kicker}

<!--en:1b7a5132-->
Treinam-se dois MLPs idênticos de 2 camadas ocultas com $\tanh$ (`g_mse` e `g_adv`, $1 \to 32 \to 32 \to 1$) a partir dos mesmos pesos iniciais. `g_adv` adiciona o ruído de observação dos dados $0.05\,\xi'$ e treina contra um crítico leaky-ReLU $D(x, c)$ via `gan_loss_D` e `gan_loss_G`:

<!--en:54069185-->
::: {.slide title="Treinando Preditores de Erro Quadrático vs. Adversários" only="jax"}

<!--en:ab269957-2-->
[Comparação Controlada em Código]{.kicker}

<!--en:1b7a5132-2-->
Treinam-se dois MLPs idênticos de 2 camadas ocultas com $\tanh$ (`g_mse` e `g_adv`, $1 \to 32 \to 32 \to 1$) a partir dos mesmos pesos iniciais. `g_adv` adiciona o ruído de observação dos dados $0.05\,\xi'$ e treina contra um crítico leaky-ReLU $D(x, c)$ via `gan_loss_D` e `gan_loss_G`:

<!--en:dd8e650d-->
::: {.slide title="Treinando Preditores de Erro Quadrático vs. Adversários (cont.)" only="jax"}

<!--en:ab269957-3-->
[Comparação Controlada em Código]{.kicker}

<!--en:22c8e2db-->
`g_adv`, por sua vez, treina contra o crítico, com um passo de `gan_loss_D` e um passo de `gan_loss_G` por lote:

<!--en:fbd0cff8-->
::: {.slide title="Resultados nas Duas Bandas: Corredor vs. Comprometimento de Moda"}

<!--en:63718f6d-->
[Verificação Empírica]{.kicker}

<!--en:14420d0a-->
Avaliar ambos os preditores treinados ao longo de $201$ entradas $c \in [-1, 1]$ confirma a previsão analítica:

<!--en:3b845f42-->
- **Estudante de erro quadrático (`g_mse`):** acompanha a média condicional $x = c$ pelo corredor vazio (a cerca de uma unidade de qualquer banda; $100\%$ das previsões fora das bandas).

<!--en:0a78c00c-->
- **Estudante adversário (`g_adv`):** compromete-se com uma banda de dados válida (a poucos centésimos da banda mais próxima em média; no máximo $2\%$ dos pontos fora das bandas onde a curva contínua troca de ramo).

<!--en:8539f679-->
::: {.slide title="A Contrapartida Percepção–Distorção"}

<!--en:01e6b853-->
[Teorema de Blau e Michaeli]{.kicker}

<!--en:a85af4e7-->
- **Fator exato de 2 no MSE:** para um amostrador estocástico ideal $\hat{x} \sim p(x \mid c)$ que reproduz perfeitamente a distribuição condicional dos dados ($q = p$), o erro quadrático esperado é o **dobro** do da média condicional $\mu(c)$ ($2.0050$ vs. $1.0025$).

<!--en:602c76fe-->
- **Penalidade de 3 dB no PSNR (Blau e Michaeli, 2018):** o realismo perceptual perfeito custa inerentemente até $10\log_{10} 2 \approx 3.01\text{ dB}$ em PSNR em relação à média condicional borrada.

<!--en:f1f165ff-->
::: {.slide title="Ambiguidade do Alvo vs. Capacidade do Modelo"}

<!--en:f59cc544-->
[Por Que uma Variável Latente É Necessária]{.kicker}

<!--en:b3045020-->
- **1. Ambiguidade do alvo (incerteza aleatória):** como $c$ carrega zero bits de informação sobre o sinal da banda $b \in \{-1, +1\}$, *nenhuma* função determinística $g(c)$, independentemente de sua largura ou profundidade, consegue cobrir ambas as bandas no mesmo $c$.

<!--en:201aae48-->
- **2. Limite de capacidade do modelo:** mesmo quando existe um mapa determinístico (como uma EDO de difusão), uma pequena rede de 1 passo suaviza saltos abruptos sob regressão $L_2$.

<!--en:c75a42b1-->
- **Roteamento latente estocástico:** equipar o estudante com $z \sim \mathcal{N}(0, 1)$ permite que $\hat{x} = g(c, z)$ direcione $z > 0$ e $z < 0$ igualmente para ambas as bandas de dados.

<!--en:949d1c4f-->
::: {.slide title="Removedores de Ruído de Difusão e Destilação de Um Passo"}

<!--en:1df56169-->
[Por Que Professores de Alto Ruído Borram]{.kicker}

<!--en:c4d150e9-->
- **Ruído baixo ($\tau \ll 1$) vs. ruído alto ($\tau \gg 1$):** em ruído baixo, $x_\tau = x_0 + \tau\xi$ fixa $x_0$ de modo que $\mathbb{E}[x_0 \mid x_\tau]$ é nítido; em ruído alto, muitas imagens limpas são compatíveis com $x_\tau$ de modo que $\mathbb{E}[x_0 \mid x_\tau]$ é uma média borrada.

<!--en:266be1fa-->
- **Risco na destilação de um passo:** regredir um estudante de 1 passo $\hat{x} = g(c, z)$ diretamente contra um professor congelado de alto ruído $\mathbb{E}[x_0 \mid \hat{x} + \tau\xi]$ puxa o estudante diretamente para a média condicional.

<!--en:feb446c3-->
::: {.slide title="Professor de Remoção de Ruído em Forma Fechada nas Duas Bandas"}

<!--en:f3d2431d-->
[Modelo Analítico de Destilação]{.kicker}

<!--en:e29d8ef3-->
- **Professor a posteriori exato:** pela regra de Bayes em $\tilde{x} = x + \tau\xi$, o removedor de ruído ótimo aplica $\tanh$ com inclinação $(\tau^2 + 0.05^2)^{-1}$.

<!--en:672be39e-->
- **Contração para o corredor vazio em $\tau = 2$:** como a inclinação satisfaz $\le (4.0025)^{-1} \approx 0.25 < 1$ em toda parte, a equação de ponto fixo $u = \mathbb{E}_\xi[\tanh(\frac{u + \sqrt{\tau^2 + 0.05^2}\xi}{\tau^2 + 0.05^2})]$ contrai todo latente $z$ para o único ponto fixo $u^\star = 0$ (o corredor vazio).

<!--en:c430154b-->
::: {.slide title="Implementando Destilação de Um Passo com um Crítico" only="pytorch"}

<!--en:29b545ed-->
[Experimento em Código]{.kicker}

<!--en:c3a96431-->
`train_student` treina um estudante estocástico $g(c, z)$ ($z \sim \mathcal{N}(0, 1)$) usando apenas a perda de regressão no professor congelado de remoção de ruído ($\tau = 2.0$), um crítico adversário $D(x, c)$, ou ambos combinados (`critic + regression`):

<!--en:b59b0c70-->
::: {.slide title="Implementando Destilação de Um Passo com um Crítico (cont.)" only="pytorch"}

<!--en:29b545ed-2-->
[Experimento em Código]{.kicker}

<!--en:d9e5a56b-->
Cada passo atualiza o crítico (se houver) e em seguida move o estudante na direção do crítico e da estimativa fixa do professor:

<!--en:1d14a85a-->
::: {.slide title="Implementando Destilação de Um Passo com um Crítico" only="jax"}

<!--en:29b545ed-3-->
[Experimento em Código]{.kicker}

<!--en:c3a96431-2-->
`train_student` treina um estudante estocástico $g(c, z)$ ($z \sim \mathcal{N}(0, 1)$) usando apenas a perda de regressão no professor congelado de remoção de ruído ($\tau = 2.0$), um crítico adversário $D(x, c)$, ou ambos combinados (`critic + regression`):

<!--en:4f28f33a-->
::: {.slide title="Implementando Destilação de Um Passo com um Crítico (cont.)" only="jax"}

<!--en:29b545ed-4-->
[Experimento em Código]{.kicker}

<!--en:020c80e4-->
A perda do estudante soma o termo do crítico a $\lambda$ vezes o erro quadrático em relação à estimativa fixa do professor:

<!--en:584ea3e5-->
::: {.slide title="Resultados da Destilação: O Crítico Restaura Ambas as Bandas"}

<!--en:e0a190f8-->
[Comparação em Três Sementes]{.kicker}

<!--en:843bf78e-->
Avaliar as três configurações de estudante ao longo de $201$ entradas $c$ e $64$ quantis latentes $z$ em três sementes aleatórias confirma a análise de ponto fixo:

<!--en:a45a6e16-->
- **1. Apenas regressão no professor:** colapsa $100\%$ das saídas no corredor vazio (a cerca de uma unidade de qualquer banda), ignorando $z$.

<!--en:85381cda-->
- **2. Apenas crítico e Crítico + regressão:** ambos posicionam **$98\text{--}99\%$** das saídas diretamente sobre as duas bandas de dados (a poucos centésimos de distância), dividindo a massa de probabilidade igualmente ($\sim 49\% / 49\%$) entre as bandas superior e inferior via $z$. Como a largura da banda é $\sigma = 0.05$, a forte força restauradora do crítico ($\sim \delta / 0.05^2 = 400\delta$) domina facilmente a suave atração interna do professor de alto ruído ($\delta \approx 0.008$).

<!--en:afb0ad76-->
::: {.slide title="Destilação de Difusão Adversária (ADD e DMD2)"}

<!--en:687b319b-->
[Destilação de Modelos de Fundação em Um Passo]{.kicker}

<!--en:931595da-->
- **ADD / SDXL-Turbo (Sauer et al., 2023):** combina a regressão de erro quadrático em direção à estimativa sem ruído de um professor de difusão congelado com um discriminador condicional construído sobre características visuais congeladas do **DINOv2**.

<!--en:8b8239cf-->
- **DMD e DMD2 (Yin et al., 2024):** a DMD usa o escore de um professor congelado $\nabla_x \log p_\tau$ menos um escore gerado $\nabla_x \log q_\tau$ para mover as amostras do estudante ao longo de $\nabla_x \log(p_\tau/q_\tau)$ (o gradiente de entrada exato de um crítico ótimo de perda logarítmica), enquanto o DMD2 adiciona um crítico GAN em imagens reais para evitar perda de modas.

<!--en:db65c1d0-->
::: {.slide title="Tokenizadores de Imagens Latentes (VQGAN) e PatchGAN"}

<!--en:8ca7697f-->
[Autoencoders para Difusão Latente]{.kicker}

<!--en:9edad0bb-->
- **Compressão espacial latente de 8×:** modelos de difusão latente (Stable Diffusion, Flux) comprimem imagens $H \times W \times 3$ em uma grade latente compacta por meio de um autoencoder (VQGAN ou KL-VAE; Esser et al., 2021; Rombach et al., 2022).

<!--en:c36c9bf1-->
- **Três perdas complementares no decodificador:**
  1. **$L_1$/$L_2$ pixel a pixel** ancora cores e estrutura de baixa frequência.
  2. **LPIPS perceptual** alinha estatísticas de características intermediárias da VGG.
  3. **Crítico PatchGAN** pontua patches locais $N \times N$ para impor texturas nítidas de alta frequência.

<!--en:7218a351-->
::: {.slide title="Vocoders de Fala (HiFi-GAN) e Ambiguidade de Fase"}

<!--en:d4eded27-->
[Por Que a Regressão de Forma de Onda Colapsa em Silêncio]{.kicker}

<!--en:23e647dd-->
- **Por que a regressão $L_2$ da forma de onda no domínio do tempo falha:** um mel-espectrograma especifica a magnitude de frequência $\omega$, mas descarta a fase $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$ ($a = \pi$), de modo que a forma de onda média condicional é **silêncio completo** ($\frac{\sin\pi}{\pi} = 0$).

<!--en:27d20fce-->
- **HiFi-GAN (Kong et al., 2020):** combina perda $L_1$ no mel-espectrograma com críticos de forma de onda no domínio do tempo de múltiplos períodos e múltiplas escalas para impor fases coerentes entre quadros.

<!--en:ae8c7044-->
::: {.slide title="Síntese: Todos os Jogos Adversários do Capítulo §{num:chap_gans}"}

<!--en:cb8a9aab-->
[Comparando as Seis Formulações]{.kicker}

<!--en:6de1bfa1-->
| Formulação adversária | Estimativa do crítico ótimo | Mecanismo de pontuação | Restrição / penalidade do crítico | Gradiente em suportes disjuntos (em $D^\star$) |

<!--en:df74f260-->
| **Logística / $f$-GAN (§{sec_basic_gan}–§{num:sec_gan_objectives})** | $\log(p/q)$ ou $f'(p/q)$ | Classificação de amostra única | Irrestrito | Satura ($\mathrm{JS} = \log 2$) |

<!--en:d4917dfe-->
| **Hinge (§{sec_gan_objectives})** | $\operatorname{sign}(\log(p/q))$ | Classificação por margem | Irrestrito ou norma espectral | Satura (linear até $2/\kappa$ com $\kappa$-Lip) |

<!--en:0f68cdd7-->
| **MMD (§{sec_gan_objectives})** | $p - q$ suavizado por kernel | Diferença de médias | Bola unitária em RKHS (sem rede crítica) | Não nulo dentro da largura de banda $s$ do kernel |

<!--en:bab1d83b-->
| **Wasserstein-1 (§{sec_gan_objectives})** | Potencial de Kantorovich | Diferença de médias | Bola 1-Lipschitz (WGAN-GP) | Inclinação unitária constante em qualquer distância |

<!--en:4b844a0e-->
| **RpGAN (§{sec_gan_relativistic})** | $\log(p/q) + c$ | Ranqueamento pareado de Bradley–Terry | Irrestrito | Satura ($d_{\mathrm{Rp}} = \log 2$) |

<!--en:7be209f3-->
| **R3GAN (§{sec_gan_convergence}–§{num:sec_gan_conditional})** | $\log(p/q)$ filtrado em passa-baixas abaixo da escala $2\sqrt{\gamma}$ | Ranqueamento pareado de Bradley–Terry | $R_1 + R_2$ centrada em zero sobre $p, q$ | Interpolação suave via crítico amortecido |

<!--en:e7534d5d-->
::: {.slide title="Teste de Conceitos: Borramento, Destilação e Fase"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:2456dca4-->
Teste seu entendimento sobre o borramento pela média condicional e as perdas adversárias em pipelines generativos modernos:

<!--en:bb6e08c1-->
1. **Custo em PSNR da amostragem exata:** usando a identidade de Blau e Michaeli $\mathbb{E}[\|x - \hat{x}\|^2] = 2\,\mathbb{E}[\|x - \mu(c)\|^2]$ para um amostrador ideal $\hat{x} \sim p(x \mid c)$, quantos decibéis de relação sinal-ruído de pico ($\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$) um gerador perfeitamente realista perde em relação à média condicional borrada $\mu(c)$?

<!--en:dcc5edb1-->
2. **Incerteza parcial de fase em vocoders:** no modelo senoidal de quadro de áudio $x_n = \sin(\omega n + \vartheta)$ com fase $\vartheta \sim \textrm{Uniform}[-\pi/2, \pi/2]$, para qual fração da amplitude verdadeira a regressão $L_2$ da forma de onda reduz o sinal? Qual artefato surge se um vocoder minimizar apenas o erro de magnitude da DFT por quadro sem um crítico de forma de onda no domínio do tempo?

<!--en:557b98b6-->
**Respostas:**

<!--en:b8ddbd7a-->
1. Dobrar o MSE reduz $\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$ em $10\log_{10}(2) \approx \mathbf{3.01\text{ dB}}$.

<!--en:23bd1023-->
2. Em $a = \pi / 2$, a amplitude encolhe por $\frac{\sin(\pi/2)}{\pi/2} = \mathbf{\frac{2}{\pi} \approx 0.637}$. Minimizar apenas o erro de magnitude da DFT por quadro deixa a fase $\vartheta_k$ de cada quadro independente, criando **cliques de descontinuidade de fase** em toda fronteira de quadro, os quais um discriminador de forma de onda no domínio do tempo penaliza imediatamente.

<!--en:ef20a051-->
::: {.slide title="Teste de Conceitos: Borramento, Destilação e Fase (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:ac121b30-->
3. **Selecionando o paradigma correto de treinamento:** entre (a) pré-treinar do zero um modelo de fundação geral de texto para imagem, (b) destilar um modelo de difusão de 50 passos em um gerador de 1 passo e (c) treinar o decodificador de um tokenizador de imagens para difusão latente, quais tarefas utilizam hoje um crítico adversário?

<!--en:23db34b8-->
**Resposta:**

<!--en:e49cd810-->
3. **(a)** usa regressão de difusão/fluxo em múltiplos passos (para ampla cobertura e escalonamento estável), ao passo que **(b)** a destilação de difusão de um passo (ADD/DMD2) e **(c)** os decodificadores de autoencoders latentes (VQGAN/SD-VAE) combinam âncoras de regressão/perceptuais com um **crítico adversário** para evitar o borramento pela média condicional.

<!--en:ef74c836-->
::: {.slide title="Resumo: Perdas Adversárias Além das GANs"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:1c43dba2-->
| Aplicação / conceito | Identidade matemática central | Por que só a regressão falha | Papel do crítico adversário |

<!--en:116309ae-->
| **Decomposição da média condicional** | $\mathbb{E}[(x - g(c))^2] = \mathrm{Var}(x \mid c)$ $+ \mathbb{E}[(\mu(c) - g(c))^2]$ | O único minimizador em $L_2$, $\mu(c) = \mathbb{E}[x \mid c]$, faz a média entre modas distintas | Penaliza corredores de baixa densidade ($D^\star = \log\frac{p}{q} \ll 0$) para forçar o comprometimento de moda |

<!--en:7e9007a9-->
| **Contrapartida percepção–distorção** | $\mathrm{MSE}(\hat{x} \sim p(\cdot \mid c)) = 2\,\mathrm{MSE}(\mu(c))$ | Otimizar PSNR/MSE ($-3\text{ dB}$ para amostras exatas) recompensa médias borradas | Troca distorção pontual por realismo distribucional ($q(x \mid c) = p(x \mid c)$) |

<!--en:e4173a6e-->
| **Destilação de difusão de um passo** | $D_\tau^\star(x_\tau) = \mathbb{E}[x_0 \mid x_\tau]$ (média a posteriori do professor) | Alvos do professor em alto ruído contraem estudantes de um passo para a média condicional | ADD e DMD2 combinam regressão no professor/escore com um crítico de características em imagens reais |

<!--en:7be03784-->
| **Tokenizadores de imagem (VQGAN / VAE)** | $\mathcal{L}_{L_1} + \lambda_{\textrm{perc}}\mathcal{L}_{\textrm{LPIPS}}$ $+ \lambda_{\textrm{adv}}\mathcal{L}_{\textrm{PatchGAN}}$ | O gargalo latente de $8\times$ deixa texturas locais finas ambíguas sob $L_1$/LPIPS | O crítico PatchGAN impõe texturas nítidas de alta frequência em patches locais |

<!--en:8bc862a1-->
| **Vocoders de fala (HiFi-GAN)** | $\mathbb{E}_\vartheta[\sin(\omega n + \vartheta)] = \frac{\sin a}{a}\sin(\omega n)$ | A fase desconhecida ($a = \pi$) colapsa previsões $L_2$ da forma de onda em silêncio ($0$) | Críticos de forma de onda multiperíodo e multiescala impõem continuidade de amplitude e fase |
