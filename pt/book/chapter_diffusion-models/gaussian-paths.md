<!--en:a7b5ef60-->
# Caminhos Gaussianos: Difusão e Flow Matching

<!--en:e59b98e2-->
Como a :numref:`sec_diffusion-denoising` mostrou, um único nível de ruído $\sigma$ não consegue atender simultaneamente à mistura e à geração nítida: para $\sigma$ pequeno, as cadeias de Langevin ficam presas em seus modas iniciais, ao passo que para $\sigma$ grande elas se misturam entre as modas, mas amostram uma densidade fortemente borrada. A solução consiste em conectar a distribuição de dados em $t = 0$ a uma gaussiana unitária em $t = 1$ ao longo de um *caminho gaussiano* contínuo $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$, caminhando do ruído alto até o ruído zero.

<!--en:43450d3c-->
Os modelos probabilísticos de difusão com remoção de ruído (DDPM) :cite:`ho2020denoising`, os modelos baseados em escore :cite:`song2019generative,song2021score` e o flow matching :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` treinam uma única rede condicionada no tempo ao longo dos níveis $t \in [0, 1]$ por regressão de mínimos quadrados. Como todo alvo de treinamento usual (o ponto limpo $\mathbf{x}_0$, o ruído $\boldsymbol\epsilon$, o escore $\nabla \log p_t(\mathbf{x}_t)$, a velocidade $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ e a velocidade angular $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$) é uma função afim de $\mathbf{x}_t$ e da média a posteriori $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$, uma rede treinada em qualquer um desses alvos determina todos os demais. Nesta seção, definimos os caminhos gaussianos padrão e seu relógio compartilhado de logaritmo da razão sinal-ruído (log-SNR), verificamos a amostragem de Langevin recozida em escores exatos, deduzimos o flow matching condicional e o dicionário de conversão entre alvos, e confrontamos nossas redes treinadas com o piso exato da perda na mistura de três modas.

<!--en:117b7e12-->
## Caminhos dos Dados ao Ruído

<!--en:3c6efd83-->
Uma caminhada por todos os níveis de ruído requer os níveis ordenados em sequência, cada qual rotulado por um instante de tempo.

<!--en:253436b9-->
### Sinal, Ruído e a Log-SNR

<!--en:befcb7b0-->
O ponto ruidoso da seção anterior, $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$, torna-se um caminho assim que $\sigma$ cresce com o tempo. Esse caminho mantém os dados em tamanho original e deixa o ruído crescer até que os dados se tornem desprezíveis. Sua variância cresce sem limite, daí o nome caminho de *explosão de variância* (VE). Uma rede sobre ele recebe entradas cujo tamanho cresce com o ruído, de modo que um mesmo conjunto de pesos precisa lidar com entradas de tamanho um e, no modelo de imagens CIFAR-10 de Song e Ermon, com entradas cinquenta vezes maiores. Por isso, a maioria dos modelos contrai os dados à medida que o ruído cresce, mantendo toda entrada próxima ao tamanho unitário. Um *caminho gaussiano* é um par de funções $\alpha_t$ e $\sigma_t$ em $t \in [0, 1]$ que define o ponto ruidoso

<!--en:cef8d225-->
partindo de $(\alpha_0, \sigma_0) = (1, 0)$. Diferentemente do caminho VE, os dois caminhos de uso corrente terminam em ruído puro, $(\alpha_1, \sigma_1) = (0, 1)$, ou muito próximo disso.

<!--en:8c9c9e7e-->
O caminho *preservador de variância* (VP) do DDPM :cite:`ho2020denoising` mantém $\alpha_t^2 + \sigma_t^2 = 1$, de modo que dados de variância unitária conservam variância unitária. Uma taxa $\beta(t) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\, t$, crescendo linearmente de $\beta_{\min} = 0.1$ até $\beta_{\max} = 20$, define a rapidez com que ele esquece os dados. Em cada instante $dt$, o sinal perde a fração $\beta(t)\, dt$ de sua variância, logo a fração sobrevivente é a exponencial de menos a taxa integrada:

<!--en:ab10fa46-->
Os números $0.1$ e $20$ não são arbitrários. Eles correspondem às variâncias do primeiro e do último passo do DDPM, $10^{-4}$ e $0.02$, multiplicadas por seus $1{,}000$ passos, e a próxima subseção mostra como os passos se transformam em uma taxa. Na extremidade final do caminho, $\bar\alpha_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$, valor suficientemente próximo do ruído puro para qualquer finalidade. Acompanhado ao longo do tempo, um ponto do caminho VP executa um processo de Ornstein–Uhlenbeck, um passeio aleatório atraído para a origem (:numref:`sec_mdl-ornstein-uhlenbeck`), em um relógio que acelera: tanto a atração quanto a variância do ruído escalam com $\beta(t)$, que é duzentas vezes maior no final do que no início.

<!--en:163cbdaa-->
O caminho *linear* do flow matching e do fluxo retificado :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` traça uma linha reta de cada ponto limpo até seu ruído:

<!--en:8c23b723-->
É o caminho mais simples que termina exatamente no ruído, e cada exemplo percorre sua reta a velocidade constante. Essa simplicidade fez dele o caminho do modelo padrão deste capítulo e de muitos geradores de imagens desde 2024 :cite:`Esser.Kulal.Blattmann.ea.2024`.

<!--en:f286d3e4-->
Quando dois caminhos, em instantes distintos, dizem exatamente a mesma coisa a um removedor de ruído? O que um removedor de ruído consegue inferir a partir de $\mathbf{x}_t$ depende apenas da razão entre sinal e ruído, medida pela *log-SNR* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$. Para ver o motivo, multiplique um ponto ruidoso por $c = 1/(\alpha_t + \sigma_t)$. Os coeficientes de $c\alpha_t \mathbf{x}_0 + c\sigma_t \boldsymbol\epsilon$ somam um, de modo que o resultado é um ponto do caminho linear, no instante $\sigma_t/(\alpha_t + \sigma_t)$, com a mesma razão entre sinal e ruído. Multiplicar por um número conhecido não perde informação alguma; portanto, o ponto reescalonado carrega a mesma informação que $\mathbf{x}_t$.

<!--en:3f7ff6f1-->
Dois caminhos, lidos em instantes de mesma $\lambda$, guardam, portanto, a mesma informação sobre o ponto limpo, e a log-SNR é um relógio compartilhado por todos os caminhos. Ele corre de $+\infty$ nos dados até $-\infty$ no ruído puro. O caminho linear percorre todo esse intervalo, enquanto o caminho VP para perto de $\lambda = -10$. Escolher um caminho resume-se, assim, a escolher a velocidade desse relógio, o que define onde o treinamento e a amostragem gastam seu tempo.

<!--en:ae0b988f-->
`GaussianPath` armazena $\alpha_t$ e $\sigma_t$, calcula a log-SNR e amostra $\mathbf{x}_t$. Seus construtores criam o caminho VP, o caminho linear e um terceiro caminho, o caminho cosseno, que conheceremos logo adiante.

<!--en:fb556c3a-->
Em $t = 0.5$, o caminho linear contém sinal e ruído em partes iguais, $\lambda = 0$. Onde está o caminho VP?

<!--en:8dc7e12e-->
Na metade do tempo, o caminho VP já é majoritariamente ruído, com $\alpha = 0.28$ e $\lambda \approx -2.5$, e em $t = 0.9$ retém dois por cento do sinal contra dez por cento no caminho linear. Ele cruza $\lambda = 0$ perto de $t = 0.26$ e, assim, passa três quartos do tempo onde o ruído domina (:numref:`fig_diffusion-paths`).

<!--en:247b1a8c-->
![Dois caminhos gaussianos em um único relógio. (a) O coeficiente de sinal $\alpha_t$ (contínuo) e o coeficiente de ruído $\sigma_t$ (tracejado) do caminho preservador de variância, com $\beta(t)$ subindo de $0.1$ a $20$, e do caminho linear. (b) Sua log-SNR $\lambda_t$, truncada em $[-10, 10]$. O caminho preservador de variância atinge o regime ruidoso muito mais cedo.](../img/mdl-diffusion-paths.svg)

<!--en:0828cb12-->
Para imagens pequenas, isso é um desperdício. :citet:`Nichol.Dhariwal.2021` observaram que, em imagens de $32$ e $64$ pixels de lado, o trecho final do cronograma do DDPM contribui pouco, pois a imagem já desapareceu muito antes de $t = 1$. Seu *caminho cosseno* define $\alpha_t = \cos\frac{\pi t}{2}$, a menos de um pequeno deslocamento próximo aos dados, e $\sigma_t = \sin\frac{\pi t}{2}$. Trata-se novamente de um caminho VP, mas seu $\bar\alpha_t$ cai de forma quase linear na região intermediária e varia lentamente em ambas as extremidades, gastando menos tempo onde a imagem já desapareceu.

<!--en:d3d09605-->
::: {.callout-important title="O Relógio"}

<!--en:3405696a-->
Os dados ficam em $t = 0$ e o ruído em $t = 1$ ao longo de todo o livro, e todo amostrador opera de $t = 1$ até $0$. Artigos sobre flow matching invertem o tempo (:numref:`fig_mdl-dyn-time-conventions`): substitua o $t$ deles por $1 - t$, leia o ruído $\mathbf{x}_0$ deles como nosso $\boldsymbol\epsilon$ e os dados $\mathbf{x}_1$ deles como nosso $\mathbf{x}_0$, e inverta o sinal de toda velocidade.

<!--en:d41b94e3-->
Artigos sobre difusão escrevem as mesmas grandezas em diversas notações. A :numref:`tab_diffusion-notation` serve de referência: reúne os símbolos usados neste capítulo daqui em diante e como os artigos os escrevem. Ela pode ser pulada em uma primeira leitura e consultada quando a notação de algum artigo atrapalhar.

<!--en:4c3b244e-->
:Notação do capítulo de difusão. Seções posteriores acrescentam alguns símbolos próprios onde necessário.

<!--en:2b476dec-->
| símbolo | significado | como os artigos escrevem |

<!--en:def4f6de-->
| $t \in [0, 1]$ | tempo ao longo do caminho: dados em $0$, ruído em $1$ | dados em $t = 1$ em flow matching; um passo inteiro no DDPM |

<!--en:d072ade3-->
| $\mathbf{x}_0$, $\boldsymbol\epsilon$, $\mathbf{x}_t$ | um ponto limpo, ruído gaussiano padrão, o ponto ruidoso | $\mathbf{x}_1$ para dados, $\mathbf{x}_0$ para ruído em flow matching |

<!--en:088543ae-->
| $\alpha_t$, $\sigma_t$ | coeficientes de sinal e de ruído do caminho | $\sqrt{\bar\alpha_t}$, $\sqrt{1 - \bar\alpha_t}$ no DDPM, cujo $\alpha_t$ vale $1 - \beta_t$ |

<!--en:18f265d1-->
| $\bar\alpha_t = \alpha_t^2$, $\beta(t)$ | coeficiente de sinal ao quadrado do caminho VP e sua taxa | |

<!--en:14ea50d1-->
| $k$, $T$, $\beta_k$ | passo da cadeia do DDPM, número de passos, variância adicionada no passo $k$ | $t$ no lugar de $k$ |

<!--en:da3d49e5-->
| $\lambda_t$ | log-SNR, $\log(\alpha_t^2 / \sigma_t^2)$ | $-\gamma(t)$ no VDM |

<!--en:8a878b57-->
| $\sigma$, $\tilde\sigma_i$ | um nível de ruído do caminho VE; nível $i$ de uma escada | $\sigma_i$ no lugar de $\tilde\sigma_i$ |

<!--en:18056bbe-->
| $p_t$, $\nabla \log p_t$ | densidade de $\mathbf{x}_t$ e seu escore | |

<!--en:15afdbac-->
| $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$ | médias a posteriori de $\mathbf{x}_0$ e $\boldsymbol\epsilon$ dado $\mathbf{x}_t$; com subscrito $\boldsymbol\theta$, as previsões de uma rede para elas | $D_{\boldsymbol\theta}$ (um removedor de ruído), $\boldsymbol\epsilon_{\boldsymbol\theta}$ |

<!--en:4b025bf8-->
| $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol\theta}$ | velocidade marginal do caminho; uma rede que a prevê | $u_t$, $v_t$ em flow matching, com o sinal oposto |

<!--en:f4675ca1-->
| $\mathbf{v}$ | $\alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$, o alvo da previsão de $\mathbf{v}$ | |

<!--en:37344ce8-->
| $\pi_k$, $\boldsymbol\mu_k$, $s$ | pesos, médias e desvio padrão das componentes da mistura (aqui $k$ indexa as componentes) | |

<!--en:a14e6867-->
### A Cadeia do DDPM

<!--en:ffadd2bb-->
O caminho VP não nasceu como um caminho contínuo. :citet:`ho2020denoising` definiram uma cadeia de Markov de $T$ pequenos passos, cada um contraindo um pouco o ponto e adicionando um pouco de ruído,

<!--en:e0b3ac0d-->
com gaussianas padrão independentes $\boldsymbol\epsilon_k$ e variâncias de passo $\beta_k \in (0, 1)$. Cada passo leva variância unitária em variância unitária e, como os ruídos são gaussianas independentes, $k$ passos se compõem em um único sorteio,

<!--en:e5d22fe0-->
no qual o sinal sobrevivente é o produto dos fatores de todos os passos até então (a :numref:`sec_mdl-ddpm-discretized-sde` apresenta a indução). Essa forma fechada explica por que o treinamento nunca simula a cadeia: qualquer $\mathbf{x}_k$ está a um único sorteio gaussiano de distância de $\mathbf{x}_0$.

<!--en:212aee69-->
Posicione os passos nos instantes $t_k = k/T$ e escolha $\beta_k = 1 - \bar\alpha_{t_k} / \bar\alpha_{t_{k-1}}$. O produto se simplifica telescopicamente para $\bar\alpha_{t_k}$, e a cadeia passa a ser o caminho VP lido sobre uma grade. Em uma grade fina, $\beta_k \approx \beta(t_k)/T$, de modo que as variâncias de passo e a taxa são uma mesma grandeza, contada por passo e por unidade de tempo. A :numref:`fig_diffusion-forward-reverse` mostra a cadeia direta e a cadeia reversa executada na geração.

<!--en:be27e92e-->
![O modelo gráfico de um modelo de difusão. O processo direto (acima) é uma cadeia de Markov fixa de transições gaussianas dos dados $\mathbf{x}_0$ ao ruído $\mathbf{x}_T$; o processo reverso (abaixo) é uma cadeia aprendida de transições gaussianas cujas médias uma rede prevê.](../img/mdl-diffusion-forward-reverse.svg)

<!--en:403f6572-->
`grid` lista $\alpha$ e $\sigma$ em instantes igualmente espaçados do ruído até os dados, a grade padrão dos amostradores deste capítulo.

<!--en:b92badcf-->
Quais variâncias de passo nosso caminho produz para $T = 1000$? A partir de $\beta_k \approx \beta(t_k)/T$, esperamos cerca de $10^{-4}$ no primeiro passo e $0.02$ no último. A grade lista os instantes a partir da extremidade de ruído, de modo que seus primeiros elementos pertencem ao último passo.

<!--en:ab9e594f-->
Os passos crescem de $1.1 \cdot 10^{-4}$ até $0.0198$, bem próximos do cronograma linear de Ho et al., que vai de $10^{-4}$ a $0.02$. Após mil passos, sobrevive um fator $\sqrt{\bar\alpha_T} \approx 0.007$ dos dados.

<!--en:4d881b37-->
### Recozendo Através dos Níveis de Ruído

<!--en:465970f9-->
Uma caminhada por vários níveis de ruído realiza o que um único nível não conseguiu? Os escores da mistura borrada são conhecidos exatamente, então podemos testar isso antes de treinar qualquer rede, descendo pelo caminho VE da seção anterior. Executamos a atualização de Langevin $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\,\boldsymbol\xi$ da :numref:`sec_diffusion-denoising`, com ruído gaussiano independente $\boldsymbol\xi$ a cada passo, descendo uma *escada* de dez níveis de ruído $\tilde\sigma_i$, igualmente espaçados em escala logarítmica de $3$ até $0.05$. Cada nível executa $100$ passos no escore exato e parte de onde o nível anterior parou. Seu tamanho de passo $h_i = 0.1\, \tilde\sigma_i^2$ diminui com o quadrado do nível, para que o ruído de cada passo, $\sqrt{h_i} \approx 0.3\, \tilde\sigma_i$, permaneça uma fração fixa do borramento corrente.

<!--en:0ba4115e-->
O controle gasta os mesmos $1{,}000$ passos no nível mais fino, com o tamanho de passo $h = 0.05$ da seção anterior. Esse passo é duzentas vezes maior que o da escada no mesmo nível, o que dá ao controle toda chance possível de atravessar um vale. Ambos partem dos mesmos $2{,}000$ pontos amostrados de $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$. Se a ideia estiver correta, a escada chega perto dos pesos $0.5$, $0.3$ e $0.2$, e o controle, perto de um terço em cada moda.

<!--en:01b045a9-->
A escada fica a cerca de $0.03$ dos pesos verdadeiros, com um a dois por cento de pontos desgarrados — distantes de todas as modas —, contra cerca de um por cento nos próprios dados. O controle apresenta a dispersão correta em torno de cada moda, mas conserva os pesos de seus pontos iniciais, cerca de um terço cada. As proporções são decididas nos níveis mais grosseiros, onde a densidade suavizada não tem vales; os níveis finos apenas tornam cada moda mais nítida. Um modelo de difusão divide o trabalho exatamente da mesma maneira ao longo de seu caminho. Nenhuma rede participou aqui, logo este experimento testa apenas a ideia em si, e qualquer falha posterior será culpa de uma rede.

<!--en:ecf581e1-->
Essa *dinâmica de Langevin recozida* amostrou o primeiro gerador desse tipo, a rede de escore condicionada no ruído de :citet:`song2019generative`. Uma única rede recebe o nível de ruído como entrada e é treinada por denoising score matching em cada nível da escada, ponderada por $\tilde\sigma_i^2$ (:numref:`sec_mdl-score-based-generative-modeling`). Seus níveis, tamanhos de passo e números de passos eram ajustados à mão, o que em altas dimensões é delicado (Exercício :exref:`ex_gaussian-paths-ladder-spacing`). Um caminho substitui os dez níveis por um contínuo, e uma única rede precisa aprender todos eles.

<!--en:11f4f331-->
## Regressão sobre o Campo Marginal

<!--en:ff244abe-->
Uma única rede deve atender a todos os pontos do caminho. Primeiro decidimos o que ela deve aprender em cada ponto e, em seguida, encontramos uma regressão que a ensine sem conhecer a resposta.

<!--en:784ef711-->
### Alvos Condicionais e Campos Marginais

<!--en:846890c0-->
A rede da seção anterior aprendeu, em um único nível de ruído, o escore e, com ele, pela fórmula de Tweedie, a média a posteriori do ponto limpo, $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$. Em cada instante, esse único objeto fornece o escore e indica a um ponto ruidoso para que lado se mover. Ele depende de toda a distribuição de dados e é desconhecido. Condicione também ao ponto limpo e o problema se torna trivial: dado $\mathbf{x}_0$, a melhor estimativa de $\mathbf{x}_0$ é o próprio $\mathbf{x}_0$.

<!--en:700fa94a-->
Um amostrador precisará saber para que lado mover um ponto ruidoso, então peçamos isso diretamente à rede. Um ponto limpo e um sorteio de ruído movem-se com a *velocidade condicional* $\dot{\mathbf{x}}_t = \dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$, que no caminho linear é a constante $\boldsymbol\epsilon - \mathbf{x}_0$. Muitos desses pontos passam por um dado $\mathbf{x}$ no instante $t$, cada um seguindo sua própria direção, e a nuvem como um todo se move ali com a velocidade média deles,

<!--en:8ea71d08-->
a *velocidade marginal*. Onde apenas um ponto limpo pode ter produzido $\mathbf{x}$, ela é a velocidade desse ponto; onde vários podem tê-lo feito, é a média deles, ponderada pela verossimilhança de cada um.

<!--en:c50f192d-->
Para a mistura, esse campo é exato. Dada a moda, $\mathbf{x}_0$ e $\boldsymbol\epsilon$ são conjuntamente gaussianos com $\mathbf{x}_t$, de forma que suas médias condicionais são lineares em $\mathbf{x}_t$, e `velocity` calcula a média delas sobre as modas usando as probabilidades a posteriori das modas.

<!--en:c7c18f28-->
Para dados reais, não podemos calcular esse campo, mas podemos aprendê-lo. Mínimos quadrados recuperam uma média condicional, de modo que uma esperança condicional é aprendida fazendo regressão sobre a quantidade em seu interior. Foi assim que o denoising score matching recuperou o escore. Para a velocidade, a regressão fornece a perda de *flow matching condicional*, que difere da regressão sobre o campo marginal desconhecido apenas por uma constante $C$ que não depende da rede:

<!--en:83f84269-->
Os dois lados têm o mesmo minimizador, portanto uma rede treinada nas velocidades por exemplo aprende a velocidade marginal (a :numref:`sec_mdl-flow-matching` apresenta a demonstração). Nunca precisamos de $\mathbf{u}_t$ para aprendê-la, assim como o removedor de ruído nunca precisou do escore. A :numref:`fig_diffusion-blueprint` mostra ambas as visões na mistura. Com $\mathbf{x}_t = \mathbf{x}$ fixo, a velocidade condicional $\boldsymbol\epsilon - \mathbf{x}_0$ do caminho linear é igual a $(\mathbf{x} - \mathbf{x}_0)/t$, e a figura traça seu negativo, a direção na qual um amostrador se move.

<!--en:42e2bbc2-->
![As visões condicional e marginal do caminho linear na mistura, calculadas exatamente. (a) O caminho condicional de um ponto limpo $\mathbf{x}_0$ da moda mais pesada: círculos de raio $2\sigma_t$ em torno de $\alpha_t\mathbf{x}_0$ em cinco instantes de $0$ a $1$. (b) O caminho marginal: curvas de nível de $p_t$ nos mesmos instantes. (c) O campo condicional $-(\mathbf{x} - \mathbf{x}_0)/t$ em $t = 0.5$, apontando para aquele único ponto. (d) O campo marginal $-\mathbf{u}_{0.5}(\mathbf{x})$, a média a posteriori dos campos condicionais.](../img/mdl-diffusion-blueprint.svg)

<!--en:9dfdc739-->
`target` calcula o alvo por exemplo em qualquer caminho, e o treinamento abaixo solicita dele a velocidade. `rates` fornece $\dot\alpha_t$ e $\dot\sigma_t$ por diferenciação em modo direto, de modo que nenhum caminho precisa ter suas derivadas escritas à mão. Os outros tipos, bem como `x0_eps`, que converte uma previsão de volta em $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$, ficam para a próxima subseção.

<!--en:66bb77c0-->
O método agora cabe em uma única célula. Cada passo sorteia $512$ novos pontos da mistura, com um instante e um ruído para cada um, e faz a regressão de `TimeMLP`, a pequena rede da seção anterior que lê o ponto e características senoidais do tempo, sobre a velocidade condicional do caminho linear. O treinamento executa $40{,}000$ passos do Adam com taxa de aprendizado com decaimento por cosseno e mantém uma média móvel dos pesos, com meia-vida de $700$ passos. Os pesos mediados suavizam o ruído dos últimos passos e são eles que avaliamos abaixo. Como cada lote é novo, não há conjunto de treinamento para memorizar, diferentemente dos $2{,}000$ pontos fixos da seção anterior (o Exercício :exref:`ex_gaussian-paths-memorization` investiga o que acontece quando há). Cada rede treina em um ou dois minutos em uma GPU.

<!--en:7f25a388-->
Cada ponto da curva calcula a média de $400$ passos. A perda se estabiliza perto de $5$ em poucos milhares de passos, bem acima de zero. A rede travou? Veremos que nenhuma rede consegue ir muito além disso.

<!--en:af092958-->
### Alvos Equivalentes

<!--en:787aa193-->
A rede do DDPM prevê o ruído, enquanto outras preveem o ponto limpo. Essa escolha muda o que a rede aprende? Em um $\mathbf{x}_t$ fixo, essas não são quantidades diferentes. Tomando a média a posteriori de ambos os lados da :eqref:`eq_diffusion-gaussian-path`, obtemos $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$ com $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$, de modo que cada uma determina a outra.

<!--en:174daa88-->
O escore é uma terceira visão do mesmo objeto. A fórmula de Tweedie da seção anterior afirma que $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p_\sigma(\tilde{\mathbf{x}})$ para $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$. Aplicamo-na com $\alpha_t \mathbf{x}_0$ no papel do ponto limpo e $\sigma_t$ como o nível de ruído. Então $\alpha_t \hat{\mathbf{x}}_0 = \mathbf{x}_t + \sigma_t^2 \nabla \log p_t(\mathbf{x}_t)$, e o escore é

<!--en:a1bb298f-->
O escore aponta de $\mathbf{x}_t$ para a média a posteriori reescalada e corresponde à previsão de ruído dividida por $-\sigma_t$.

<!--en:bc3c1057-->
A velocidade marginal :eqref:`eq_diffusion-marginal-velocity` é $\dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$, e eliminar $\hat{\mathbf{x}}_0$ entre ela e o escore fornece a identidade escore–velocidade

<!--en:dfb44afe-->
No caminho linear, em que $\dot\alpha_t = -1$ e $\dot\sigma_t = 1$, ela se escreve

<!--en:ccc4dfbd-->
A velocidade é um múltiplo conhecido do ponto mais um múltiplo conhecido do escore, ambos fixados pelo caminho. Um modelo de velocidade é um modelo de escore disfarçado.

<!--en:0d89d092-->
Muitos modelos de imagem usam um quinto alvo, a *previsão de $\mathbf{v}$* :cite:`Salimans.Ho.2022`, com $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$. Em um caminho VP podemos escrever $\alpha_t = \cos\phi_t$ e $\sigma_t = \sin\phi_t$, e então $\mathbf{v} = d\mathbf{x}_t/d\phi_t$ é a velocidade por unidade de ângulo em vez de por unidade de tempo. No caminho cosseno sem seu pequeno deslocamento, $\phi_t = \pi t/2$, e $\mathbf{v}$ vale $2/\pi$ vezes a velocidade (Exercício :exref:`ex_gaussian-paths-v-to-velocity`). Salimans e Ho o introduziram para amostradores com pouquíssimos passos, que consultam a rede sobretudo em baixa razão sinal-ruído. Ali, uma previsão de ruído só fornece o ponto limpo após divisão por um $\alpha_t$ pequeno, ao passo que $\mathbf{v}$ o fornece sem nenhuma divisão.

<!--en:dabe2726-->
Todos os cinco alvos são funções afins de $\mathbf{x}_t$ e de uma única média a posteriori, com coeficientes que dependem apenas do caminho e do tempo. Chamamos a média a posteriori exata de *oráculo*, o preditor que uma rede perfeita aprenderia qualquer que fosse seu alvo, e as conversões entre alvos de *dicionário*. A :numref:`tab_mdl-score-noise-velocity` lista o dicionário completo. `target` o lê em uma direção, de $(\mathbf{x}_0, \boldsymbol\epsilon)$ para um alvo de qualquer tipo, e `x0_eps`, definida ao lado dela acima, o lê de volta, de uma previsão de qualquer tipo para $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$. Uma rede treinada em um alvo define, portanto, todos eles, assim como uma rede treinada em outro caminho, lida no instante de igual log-SNR.

<!--en:43947d35-->
Observemos o dicionário em um único ponto. Para a mistura, `oracle` retorna os valores exatos de $\hat{\mathbf{x}}_0$ e $\hat{\boldsymbol\epsilon}$, de modo que qualquer perda ou amostrador pode usá-lo no lugar de uma rede. No ponto $(0.5, -0.5)$ do caminho VP em $t = 0.5$, em que $\alpha = 0.28$ e $\sigma = 0.96$, imprimimos cada alvo. A última linha reescala o ponto por $1/(\alpha + \sigma)$ para o caminho linear em igual log-SNR, $t = 0.773$, e avalia ali o campo exato `velocity`, uma fórmula diferente em um ponto diferente. Ela deve retornar $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$, que as duas primeiras linhas nos permitem calcular de antemão.

<!--en:7d695d89-->
O ponto limpo é previsto em $(0.29, -0.98)$, dentro do triângulo das três médias $(-2.5, -1.5)$, $(2.5, -1.5)$ e $(0, 2.5)$ e longe de todas elas, porque em $\alpha = 0.28$ a distribuição a posteriori ainda se espalha pelas três modas. O escore é a previsão de ruído dividida por $-0.96$, e o campo do caminho linear retorna $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$. Cinco alvos em dois caminhos provêm de uma única média a posteriori.

<!--en:3f0cfe1d-->
Qual alvo devemos treinar, então? Uma rede que atingisse o oráculo não se importaria. Uma rede real não o atinge, e dois fatos práticos decidem. Primeiro, um preditor de ruído nada diz sobre o ponto limpo em ruído puro, em que $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ divide por zero, portanto ele pertence a um caminho cujo $\alpha_t$ permaneça positivo, como o VP. Segundo, os alvos ponderam os instantes de maneira diferente. No caminho linear, a perda de velocidade equivale à perda de ruído ponderada por $1/(1 - t)^2$ e à perda de ponto limpo ponderada por $1/t^2$ (Exercício :exref:`ex_gaussian-paths-prediction-targets`), de modo que erros quadráticos iguais na velocidade significam pequenos erros no ruído perto da extremidade de ruído e pequenos erros no ponto limpo perto dos dados. Na prática, três pares predominam: a velocidade no caminho linear, $\mathbf{v}$ em um caminho cosseno e o ruído em um caminho VP. Nenhum dos três está errado, e o dicionário converte entre eles.

<!--en:364e2a34-->
A *perda simples* do DDPM :cite:`ho2020denoising` faz regressão sobre o ruído,

<!--en:e3539b04-->
O escore por exemplo, aquele da densidade condicional $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ de $\mathbf{x}_t$ dado $\mathbf{x}_0$, é $-\boldsymbol\epsilon/\sigma_t$, de modo que a perda simples equivale ao denoising score matching em cada nível, ponderada por $\sigma_t^2$ (:numref:`sec_mdl-ddpm-discretized-sde`). Ho et al. a deduziram a partir de um limite variacional sobre a verossimilhança e depois descartaram os pesos do limite ao longo de $t$, porque as amostras ficavam melhores sem eles. Nosso segundo modelo adota a escolha do DDPM, o alvo de ruído no caminho VP, sem alterar mais nada.

<!--en:8b6bf4ab-->
Se ambas as redes treinaram bem, o dicionário garante que elas codificam a mesma média a posteriori apesar de seus caminhos e alvos distintos. O piso da perda nos permite verificar isso.

<!--en:576df726-->
### O Piso da Perda

<!--en:43d1e1e1-->
Por que a perda de velocidade se estabilizou perto de $5$? Um alvo contém o ruído de seu próprio exemplo, que nenhuma rede consegue prever a partir de $\mathbf{x}_t$. Mesmo o oráculo retém a variância condicional do alvo, mediada ao longo do caminho. Esse *piso da perda*, que a seção anterior encontrou em um único nível de ruído, é a constante $C$ da :eqref:`eq_diffusion-cfm-loss`. Uma vez fixado $\mathbf{x}_t$, o ruído vale $(\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$, de modo que todo alvo é $c_t \mathbf{x}_0$ mais uma função de $\mathbf{x}_t$, e seu piso no instante $t$ é

<!--en:d848d5fb-->
O ponto limpo tem $c_t = 1$, o ruído tem $c_t = -\alpha_t/\sigma_t$, e a velocidade do caminho linear tem $c_t = -1/t$. Os alvos diferem apenas no quanto amplificam uma mesma variância a posteriori.

<!--en:7112c213-->
Perto dos dados, podemos prever esse valor. Em $t = 0.1$, as modas ainda estão bem separados em comparação com o ruído, de modo que a distribuição a posteriori é a de uma única moda gaussiana, com variância $s^2 \sigma_t^2 / (\alpha_t^2 s^2 + \sigma_t^2)$ por coordenada. Multiplicada por $c_t^2$ e somada sobre as duas coordenadas, ela fornece o piso de ruído $2\alpha_t^2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ e o piso de velocidade $2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$ do caminho linear, em que $\sigma_t = t$. Com $s = 0.5$, o caminho VP ($\alpha = 0.95$, $\sigma = 0.32$) tem um piso de ruído de cerca de $1.37$, e o caminho linear ($\alpha = 0.9$, $\sigma = 0.1$) tem um piso de velocidade de $2.35$.

<!--en:e2a625ea-->
A célula mede cada piso em um milhão de sorteios, em três instantes e na média sobre $t$, junto com seu erro padrão. A perda de qualquer rede se decompõe no piso mais a distância quadrática média entre sua previsão e a do oráculo, pois o erro do oráculo é não correlacionado com qualquer função de $\mathbf{x}_t$. A célula mede, portanto, o excesso da rede mediada acima do piso diretamente por essa distância (coluna `excess`) e imprime ao lado a perda de treinamento dos últimos $1{,}000$ passos (coluna `train loss`). A última linha lê a rede de velocidade como um preditor de ruído no caminho VP: `eps_from_velocity` move cada ponto para o caminho linear em igual log-SNR, consulta ali a rede de velocidade e converte sua resposta em $\hat{\boldsymbol\epsilon}$ com `x0_eps`.

<!--en:7f80245f-->
Os pisos em $t = 0.1$ coincidem com nossa estimativa analítica de moda única com precisão de $0.01$. Ao longo do caminho, os dois pisos se movem em direções opostas: o piso de ruído é máximo perto de $t = 0$ (onde um ruído pequeno é indistinguível da variância intramoda) e cai para $0.002$ em $t = 0.9$, enquanto o piso de velocidade sobe até $\approx 9$ em $t = 0.9$ antes de estabilizar em $\operatorname{tr}\textrm{Cov}[\mathbf{x}_0]$ em $t = 1$ (Exercício :exref:`ex_gaussian-paths-loss-floor`). Na média sobre $t \sim U(0, 1)$, os pisos diferem por uma ordem de grandeza ($0.54$ para ruído vs. $4.9$ para velocidade) por causa do fator de escala $c_t^2$ do alvo e dos diferentes relógios dos dois caminhos.

<!--en:da58ebf7-->
Ambas as redes treinadas atingem seus pisos teóricos: o erro quadrático médio em relação ao oráculo exato (`excess`) é de $0.0002$ para a rede de ruído e de $0.001$ para a rede de velocidade, bem abaixo do erro padrão de Monte Carlo do próprio piso. Além disso, quando a rede de velocidade do caminho linear é consultada como preditor de ruído VP via `eps_from_velocity`, ela alcança exatamente a mesma perda ($0.540$) e o mesmo excesso ($0.0002$) da rede treinada diretamente no alvo de ruído VP. Ambas as redes aprenderam a mesma média a posteriori subjacente. (Um alvo de escore bruto $-\boldsymbol\epsilon/\sigma_t$ divide o piso de ruído por $\sigma_t^2$ e diverge quando $t \to 0$, razão pela qual redes de escore ponderam o objetivo de DSM por $\sigma_t^2$, reduzindo-o à previsão de ruído.) Transformar esses campos aprendidos em amostras é o tema da :numref:`sec_diffusion-integration`.

<!--en:30ac03ff-->
## Resumo

<!--en:759327f9-->
Um caminho gaussiano $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ interpola entre dados limpos em $t = 0$ e ruído gaussiano em $t = 1$, e todos esses caminhos compartilham um relógio canônico dado pelo logaritmo da razão sinal-ruído $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$. O recozimento ao longo de níveis de ruído resolve o dilema de um único nível porque níveis de alto ruído estabelecem pesos globais das modas através de vales suavizados, enquanto níveis de baixo ruído refinam cada moda. Fazer regressão sobre alvos condicionais por exemplo ($\mathbf{x}_0$, $\boldsymbol\epsilon$, $-\boldsymbol\epsilon/\sigma_t$, $\mathbf{v}$ ou $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$) treina uma rede para produzir a esperança condicional correspondente dado $\mathbf{x}_t$; como todos os cinco alvos são funções afins de $\mathbf{x}_t$ e $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$, um único preditor treinado determina todos os cinco em qualquer caminho gaussiano. Por fim, todo objetivo de regressão por exemplo possui um piso positivo de perda $c_t^2\, \mathbb{E}\operatorname{tr}\textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$ decorrente da realização não observada do ruído, de modo que a precisão do preditor é medida pelo excesso de perda acima desse piso, e não pela perda bruta de treinamento.

<!--en:2294243a-->
## Exercícios

<!--en:30930e21-->
1. **De $\mathbf{v}$ para a velocidade.** No ponto $\mathbf{x} = (0.5, -0.5)$ do caminho VP em $t = 0.5$, em que $\alpha_t = 0.28$ e $\sigma_t = 0.96$, o texto imprimiu a previsão exata $\hat{\mathbf{v}} = (-0.15, 0.88)$.
    1. Em um caminho VP, $\alpha_t^2 + \sigma_t^2 = 1$. Mostre que $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x} - \sigma_t \hat{\mathbf{v}}$ e $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x} + \alpha_t \hat{\mathbf{v}}$, e recupere à mão os valores impressos de $\hat{\mathbf{x}}_0$ e $\hat{\boldsymbol\epsilon}$. Arredondar as entradas para dois dígitos custa cerca de $0.01$.
    1. Escreva $\alpha_t = \cos\phi_t$ e $\sigma_t = \sin\phi_t$. Mostre que a velocidade é $\mathbf{u}_t = \dot\phi_t\, \mathbf{v}$, de modo que $\mathbf{v}$ é a velocidade por unidade de ângulo, e deduza o fator $2/\pi$ do caminho cosseno.
    1. Para o caminho VP desta seção, mostre que $\dot\phi_t = \beta(t)\, \alpha_t / (2 \sigma_t)$. Avalie essa expressão em $t = 0.5$ e recupere a velocidade impressa $(-0.22, 1.29)$ a partir de $\hat{\mathbf{v}}$, dentro da margem de arredondamento do primeiro item.
   :exlabel:`ex_gaussian-paths-v-to-velocity`

<!--en:78362d2f-->
1. **Alvos de velocidade, ruído e ponto limpo.** No caminho linear, tome a média a posteriori de $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$.
    1. Mostre que a velocidade marginal é igual tanto a $(\mathbf{x} - \hat{\mathbf{x}}_0)/t$ quanto a $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$.
    1. Pelo primeiro item, um erro em $\hat{\mathbf{x}}_0$ chega à velocidade dividido por $t$, e um erro em $\hat{\boldsymbol\epsilon}$, dividido por $1 - t$. Perto de qual extremidade do caminho cada previsão é uma fonte ruim da velocidade, e como isso explica por que um modelo de ruído nunca é consultado em $\alpha = 0$? (O Exercício :exref:`ex_mdl-flow-matching-transport-target-conditioning` da :numref:`sec_mdl-flow-matching-transport` desenvolve a propagação de erros entre todos os alvos no caminho cosseno.)
    1. Mostre que a perda de velocidade de $\mathbf{u}_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}_{0,\boldsymbol\theta})/t$ é igual à perda de ponto limpo $\mathbb{E}\|\hat{\mathbf{x}}_{0,\boldsymbol\theta} - \mathbf{x}_0\|^2$ ponderada por $1/t^2$, e que a perda de velocidade de $\mathbf{u}_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ é igual à perda de ruído ponderada por $1/(1 - t)^2$. Quais instantes o flow matching enfatiza em relação a cada uma das duas perdas não ponderadas?
   :exlabel:`ex_gaussian-paths-prediction-targets`

<!--en:ee1080ed-->
1. [code] **O piso da perda.** Use `oracle` e `floor_and_excess`.
    1. Trace o piso do alvo de velocidade no caminho linear e do alvo de ruído no caminho VP em função de $t$ sobre uma grade em $(0, 1)$. Onde cada um é maior? A perda de treinamento impressa é uma média sobre $1{,}000$ minilotes de $512$ pontos; estime seu erro padrão a partir de `losses_v` e compare-o com a diferença entre a perda de treinamento impressa e o piso.
    1. Seja $\boldsymbol\Sigma$ a matriz de covariância da mistura, com autovalores $\kappa_1, \kappa_2$. Para dados gaussianos com essa covariância, mostre que o piso de velocidade no caminho linear no instante $t$ é $\sum_i \kappa_i / \big((1 - t)^2 \kappa_i + t^2\big)$. Adicione essa curva ao gráfico e explique por que ela não pode ficar abaixo do piso da mistura. Por que os dois pisos coincidem em ambas as extremidades do caminho?
    1. O alvo de escore $-\boldsymbol\epsilon/\sigma_t$ tem o piso do alvo de ruído dividido por $\sigma_t^2$. Avalie-o no caminho VP em $t = 0.01$, $0.1$ e $0.5$, e explique por que nenhuma rede é treinada nesse alvo com $t$ uniforme em $(0, 1)$.
    1. A perda de treinamento do modelo de ruído é cerca de um décimo da perda do modelo de velocidade. Ele é o modelo melhor? Nos instantes VP $t \in \{0.1, 0.5, 0.9\}$, meça o erro de cada rede em relação ao oráculo em uma unidade comum, $\mathbb{E}\|\hat{\mathbf{x}}_0 - \hat{\mathbf{x}}_0^\star\|^2$, em que $\hat{\mathbf{x}}_0^\star$ provém de `oracle`. Converta `ema_eps` com `vp.x0_eps`, e `ema_v` com `eps_from_velocity` seguido de $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$. Use os fatores $c_t$ do texto para explicar por que as perdas brutas diferem tanto. Qual comparação classifica corretamente os dois modelos: as perdas brutas, seus excessos acima dos pisos ou os erros em uma unidade comum?

    *O item (d) foi adaptado de CMU 10-799, [Homework 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf) (primavera de 2026), questão 3(a).*
   :exlabel:`ex_gaussian-paths-loss-floor`

<!--en:c888bbb3-->
1. **Espaçamento da escada em altas dimensões.** ● Considere os dados como um único ponto na origem de $\mathbb{R}^d$, de modo que $p_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$, e seja a escada geométrica com razão $q = \tilde\sigma_{i-1}/\tilde\sigma_i > 1$.
    1. Mostre que $r = \|\mathbf{x}\|$ para $\mathbf{x} \sim p_{\tilde\sigma}$ satisfaz $\mathbb{E}[r^2] = d\tilde\sigma^2$ e $\textrm{Var}[r^2] = 2d\tilde\sigma^4$, e conclua que $r$ segue aproximadamente $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$ para $d$ grande.
    1. Uma cadeia que deixa o nível $i - 1$ com uma amostra de $p_{\tilde\sigma_{i-1}}$ entra no nível $i$ em um raio que pertence, com alta probabilidade, a $\tilde\sigma_{i-1}(\sqrt d \pm 3/\sqrt 2)$. Mostre que $p_{\tilde\sigma_i}$ atribui a massa $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$ a esse intervalo, em que $\Phi$ é a função de distribuição normal padrão. Por que uma massa próxima de zero significa que a cadeia inicia o nível onde a rede quase não viu entradas de treinamento?
    1. :citet:`Song.Ermon.2020` escolhem $q$ de modo que essa massa seja cerca de um meio. Resolva para $q$ em $d = 3072$, a dimensão das imagens do CIFAR-10, e conte os níveis de $\tilde\sigma = 50$ até $0.01$. Compare com os $232$ níveis do modelo deles para o CIFAR-10.
    1. O nível mais alto também deve ser suficientemente amplo para fundir as modas. Duas componentes gaussianas iguais em $\pm\mu$ com variância $v$ têm uma única moda exatamente quando $\mu^2 \le v$ (Exercício :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` da :numref:`sec_mdl-fokker-planck-probability-flow`). Use esse critério nas duas modas inferiores da mistura para estimar o nível de ruído no qual eles se fundem e compare-o com o nível superior da escada, igual a $3$.
   :exlabel:`ex_gaussian-paths-ladder-spacing`

<!--en:827c8cfd-->
5. [code] **O ótimo exato memoriza.** Um conjunto de treinamento finito é, por si só, uma distribuição, uma mistura de massas pontuais, e seu campo de velocidade exato é conhecido. :citet:`Bertrand.Gagneux.Massias.ea.2025` partem do fato de que seguir esse campo a partir do ruído reproduz os pontos de treinamento e perguntam por que redes treinadas generalizam em vez disso.
    1. Sorteie $64$ pontos da mistura e treine `TimeMLP(256, 3)` com `regression_loss(linear, 'velocity')` em lotes sorteados apenas desses pontos.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` é a distribuição empírica (passe também o `device`), e seu método `velocity` fornece o campo exato para $t > 0$. Siga esse campo e a rede treinada a partir dos mesmos $2{,}000$ pontos iniciais gaussianos padrão, com $100$ passos retos $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ em $t = 1, 0.99, \ldots, 0.01$. Para ambos os conjuntos de amostras, trace o histograma da distância até o ponto de treinamento mais próximo.
    1. Qual campo reproduz o conjunto de treinamento e qual produz novos pontos? Bertrand et al. argumentam que o ruído nos alvos de regressão não é o que faz a rede generalizar. Repita os dois primeiros itens com $1{,}024$ pontos de treinamento e descreva como os dois histogramas mudam.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:fca5f435-->
5. [code] **O ótimo exato memoriza.** Um conjunto de treinamento finito é, por si só, uma distribuição, uma mistura de massas pontuais, e seu campo de velocidade exato é conhecido. :citet:`Bertrand.Gagneux.Massias.ea.2025` partem do fato de que seguir esse campo a partir do ruído reproduz os pontos de treinamento e perguntam por que redes treinadas generalizam em vez disso.
    1. Sorteie $64$ pontos da mistura e treine `TimeMLP(256, 3)` com `regression_loss(linear, 'velocity')` em lotes sorteados apenas desses pontos.
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` é a distribuição empírica, e seu método `velocity` fornece o campo exato para $t > 0$. Siga esse campo e a rede treinada a partir dos mesmos $2{,}000$ pontos iniciais gaussianos padrão, com $100$ passos retos $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$ em $t = 1, 0.99, \ldots, 0.01$. Para ambos os conjuntos de amostras, trace o histograma da distância até o ponto de treinamento mais próximo.
    1. Qual campo reproduz o conjunto de treinamento e qual produz novos pontos? Bertrand et al. argumentam que o ruído nos alvos de regressão não é o que faz a rede generalizar. Repita os dois primeiros itens com $1{,}024$ pontos de treinamento e descreva como os dois histogramas mudam.
   :exlabel:`ex_gaussian-paths-memorization`

<!--en:d430f574-->
[Discussões](https://d2l.discourse.group/t/36888)

<!--en:790b9f7c-->
Caminhos de Probabilidade Gaussianos: Difusão e Flow Matching<br>**cronogramas VP, linear e cosseno · relógio de log-SNR · escada de Langevin recozida · flow matching condicional · dicionário de alvos · pisos de perda**

<!--en:e9c23ed7-->
::: {.slide title="Por Que É Necessário um Contínuo de Níveis de Ruído"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:c9abeec0-->
- **Ruído alto ($\sigma \gg s$) resolve os pesos globais:** quando o borramento gaussiano preenche os vales de $10\text{--}12$ nats entre as modas, as trajetórias estabelecem as proporções verdadeiras de $0.5 / 0.3 / 0.2$ entre as modas.

<!--en:2a165f12-->
- **Ruído baixo ($\sigma \ll s$) resolve a geometria local:** quando $\sigma \to 0$, $\nabla\log p_\sigma \to \nabla\log p$, atraindo os pontos firmemente para o centro de cada moda.

<!--en:fd62e17e-->
- **Caminho contínuo unificador:** interpole $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ ao longo de $t \in [0, 1]$ e treine **uma única rede condicionada no tempo** em todas as escalas.

<!--en:0f8fd40c-->
::: {.slide title="Dinâmica de Langevin Recozida em Escores Exatos"}

<!--en:ab836e82-->
[Prova de Conceito Antes do Treinamento]{.kicker}

<!--en:54c11b0e-->
Antes de treinar qualquer rede, testa-se o recozimento multiescala usando os escores exatos da mistura $\nabla \log p_{\tilde\sigma}$ ao longo de uma escada geométrica de 10 níveis de ruído $\tilde\sigma_i \in [3.0, 0.05]$ ($100$ passos por nível, tamanho de passo $h_i = 0.1\tilde\sigma_i^2$):

<!--en:9adaa085-->
- **Nível fino único ($1{,}000$ passos em $\tilde\sigma = 0.05$):** as cadeias permanecem presas em seus modas iniciais, retornando pesos iguais $\approx [0.33, 0.33, 0.33]$.

<!--en:f82645c9-->
- **Dez níveis recozidos ($10 \times 100$ passos):** os níveis grosseiros misturam através dos vales suavizados e os níveis finos refinam cada moda, recuperando $[0.50, 0.30, 0.20]$ dentro de $\pm 0.03$ e $\approx 1.5\%$ de desgarrados.

<!--en:8f8e15ee-->
- **Por que passar de uma escada para um caminho contínuo:** ajustar manualmente níveis discretos $\tilde\sigma_i$ e tamanhos de passo $h_i$ em altas dimensões é frágil; um caminho contínuo $t \in [0, 1]$ substitui a escada por uma EDO ou EDE suave.

<!--en:b19a953c-->
::: {.slide title="Caminhos de Probabilidade Gaussianos: VE, VP e Linear"}

<!--en:c6d70f98-->
[Cronogramas de Interpolação Direta]{.kicker}

<!--en:124fd6f7-->
Enquanto o caminho de explosão de variância (VE) $\tilde{\mathbf{x}}_t = \mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ deixa as normas das entradas crescerem cinquenta vezes, cronogramas modernos contraem o coeficiente de sinal $\alpha_t$ à medida que o ruído $\sigma_t$ cresce para manter as entradas em $O(1)$:

<!--en:c9cd8648-->
- **Preservador de variância (VP / DDPM):** impõe $\alpha_t^2 + \sigma_t^2 = 1$ por meio de uma taxa de ruído linear $\beta(t) = 0.1 + 19.9t$:
  $$\bar\alpha_t = \alpha_t^2 = \exp\!\Big(-\int_0^t \beta(r)\,dr\Big)$$

<!--en:b689d64e-->
- **Caminho linear (flow matching / fluxo retificado):** liga $\mathbf{x}_0$ a $\boldsymbol\epsilon$ por uma linha reta a velocidade constante ao longo de $t \in [0, 1]$: $\alpha_t = 1 - t$ e $\sigma_t = t$.

<!--en:187b8cae-->
::: {.slide title="O Relógio Compartilhado: Log da Razão Sinal-Ruído"}

<!--en:7a28b62e-->
[Equivalência entre Cronogramas]{.kicker}

<!--en:810385e5-->
- **Reescalonamento exato para o caminho linear:** dividir $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ por $\alpha_t + \sigma_t$ ($c = 1/(\alpha_t + \sigma_t)$) leva ao caminho linear em $t_{\textrm{lin}} = \sigma_t/(\alpha_t + \sigma_t)$ com idêntica log-SNR $\lambda_t$.

<!--en:c8d4a14b-->
- **Cronograma = reparametrização temporal:** todos os caminhos gaussianos percorrem exatamente a mesma família de distribuições indexada por $\lambda \in (-\infty, +\infty)$, diferindo apenas na velocidade do relógio.

<!--en:5603f1a9-->
::: {.slide title="Comparando os Relógios VP, Linear e Cosseno em Código"}

<!--en:27488ad1-->
[Ritmo dos Cronogramas]{.kicker}

<!--en:5387826d-->
Avaliar `GaussianPath.vp()` e `GaussianPath.linear()` em $t \in \{0.1, 0.5, 0.9\}$ mostra quão diferentemente eles alocam o tempo ao longo da log-SNR:

<!--en:ebf2f702-->
**Por que Nichol e Dhariwal (2021) introduziram o cronograma cosseno:** o caminho VP com $\beta$ linear cruza $\lambda_t = 0$ (sinal e ruído iguais) em $t \approx 0.26$, passando $74\%$ do tempo onde o ruído domina. O **caminho cosseno** $\alpha_t \approx \cos(\pi t / 2)$ distribui o decaimento da log-SNR de modo muito mais uniforme ao longo de $[0, 1]$.

<!--en:6d0cc269-->
::: {.slide title="A Cadeia de Markov do DDPM É o Caminho VP em uma Grade"}

<!--en:afbfa960-->
[Processo Direto em Tempo Discreto]{.kicker}

<!--en:f064a467-->
Ho et al. (2020) definiram o DDPM como uma cadeia de Markov de $T$ passos que contrai o estado por $\sqrt{1 - \beta_k}$ e injeta ruído gaussiano independente $\sqrt{\beta_k}\,\boldsymbol\epsilon_k$ em cada passo $k = 1, \ldots, T$:

<!--en:68ddb002-->
- **Marginal de $k$ passos em forma fechada:** como gaussianas independentes somam suas variâncias, compor $k$ passos simplifica-se telescopicamente em um único sorteio a partir de $\mathbf{x}_0$ com $\bar\alpha_k = \prod_{j=1}^k (1 - \beta_j)$:
  $$\mathbf{x}_k = \sqrt{\bar\alpha_k}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\,\boldsymbol\epsilon$$

<!--en:b44a98ac-->
- **Treinamento sem simular a cadeia:** o treinamento nunca simula $k$ passos sequenciais — qualquer $\mathbf{x}_k$ é amostrado em $O(1)$ a partir de $(\mathbf{x}_0, \boldsymbol\epsilon)$.

<!--en:fc190140-->
::: {.slide title="Velocidade Condicional vs. Campos de Velocidade Marginal"}

<!--en:49a0efea-->
[Formulação de Flow Matching]{.kicker}

<!--en:b6a4afd3-->
- **Velocidade condicional $\dot{\mathbf{x}}_t = \dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon$:** velocidade de um único par (no caminho linear: $\boldsymbol\epsilon - \mathbf{x}_0$); cordas de pares distintos se cruzam por todo o espaço.

<!--en:e743313d-->
- **Campo de velocidade marginal $\mathbf{u}_t(\mathbf{x})$:** velocidade média a posteriori sobre todas as trajetórias que passam por $(\mathbf{x}, t)$, definindo um campo vetorial unívoco que transporta $p_t$.

<!--en:e02863a8-->
::: {.slide title="Visualizando Campos Condicionais vs. Marginais"}

<!--en:b511f6e4-->
[Esquema Geométrico na Mistura 2D]{.kicker}

<!--en:4a7ceddf-->
Na mistura de três modas, tanto o caminho condicional de um único ponto $p_t(\mathbf{x} \mid \mathbf{x}_0)$ quanto o campo completo de velocidade marginal $\mathbf{u}_t(\mathbf{x})$ podem ser traçados em forma fechada:

<!--en:6cf2eeb2-->
- **(a) Caminho condicional:** círculos em expansão de raio $2\sigma_t$ centrados em $\alpha_t\mathbf{x}_0$ para um único ponto de dados $\mathbf{x}_0$.

<!--en:25d7c4dd-->
- **(b) Densidade marginal $p_t$:** à medida que $t$ vai de $0$ a $1$, as três modas nítidas fundem-se em uma única gaussiana unitária $\mathcal{N}(\mathbf{0}, \mathbf{I})$.

<!--en:621b6423-->
- **(c) Campo condicional $-(\mathbf{x} - \mathbf{x}_0)/t$:** aponta diretamente para aquele único exemplo de treinamento $\mathbf{x}_0$.

<!--en:c18b19b5-->
- **(d) Campo marginal $-\mathbf{u}_t(\mathbf{x})$:** pondera sobre todos os possíveis pontos limpos segundo $p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$, apontando suavemente para as três modas.

<!--en:e0c02b4c-->
::: {.slide title="Regressão de Flow Matching Condicional (CFM)"}

<!--en:fd47286a-->
[Treinando sem o Campo Marginal]{.kicker}

<!--en:d360e3a3-->
- **Identidade de flow matching condicional (Lipman et al., 2022):** condicionar em $\mathbf{x}_t$ separa a perda na soma do erro em relação ao campo marginal com um piso de variância $C$ independente de $\boldsymbol\theta$.

<!--en:77d1a4a2-->
- **Gradientes idênticos:** como $\nabla_{\boldsymbol\theta} C = \mathbf{0}$, o SGD em pares aleatórios $(\mathbf{x}_0, \boldsymbol\epsilon)$ tem exatamente o mesmo gradiente esperado que regredir sobre o oráculo desconhecido $\mathbf{u}_t(\mathbf{x}_t)$.

<!--en:aa14f0c8-->
::: {.slide title="Treinando uma Rede de Velocidade em Cinco Linhas de Código"}

<!--en:5e1f4461-->
[Implementação e Convergência]{.kicker}

<!--en:7ec8f50e-->
Treinar `TimeMLP(256, 3)` no caminho linear sorteia novos lotes de $512$ pontos da mistura, instantes uniformes $t \sim U(0, 1)$ e ruído $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ por $40{,}000$ passos do Adam:

<!--en:0075f2ce-->
- **Alvo por exemplo:** no caminho linear, `path.target('velocity', x0, eps, t)` é simplesmente `eps - x0`.

<!--en:6797a842-->
- **Características senoidais de tempo:** `TimeMLP` incorpora $t \in [0, 1]$ em frequências geométricas de $1$ a $64\,\text{rad}$ para manter níveis próximos de ruído distintos.

<!--en:f07a8405-->
- **Por que a perda estabiliza perto de $4.9$?** A curva de treinamento cai rapidamente e se achata bem acima de zero — não porque o treinamento estagnou, mas devido ao piso irredutível de variância $C$.

<!--en:6734bd4c-->
::: {.slide title="O Dicionário de Alvos: Cinco Visões de um Único Oráculo"}

<!--en:5c6ea3ae-->
[Escore, Ruído, Ponto Limpo, v e Velocidade]{.kicker}

<!--en:3cd3cdc1-->
- **Um oráculo a posteriori, cinco coordenadas:** como a esperança condicional é linear, as médias a posteriori $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ e $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ determinam todos os cinco alvos:
  - **Escore:** $\nabla\log p_t(\mathbf{x}_t) = -\hat{\boldsymbol\epsilon}/\sigma_t$
  - **Velocidade angular:** $\hat{\mathbf{v}} = \alpha_t\hat{\boldsymbol\epsilon} - \sigma_t\hat{\mathbf{x}}_0$
  - **Velocidade marginal:** $\mathbf{u}_t = \dot\alpha_t\hat{\mathbf{x}}_0 + \dot\sigma_t\hat{\boldsymbol\epsilon}$

<!--en:c80048fb-->
::: {.slide title="A Identidade Escore–Velocidade entre Caminhos"}

<!--en:7ce64d8a-->
[Conectando Modelos de Escore e Flow Matching]{.kicker}

<!--en:884f5937-->
- **Caminho linear ($\alpha_t = 1 - t, \sigma_t = t$):** $\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\nabla\log p_t(\mathbf{x})}{1 - t}$.

<!--en:7fcb7149-->
- **Caminho VP ($\alpha_t^2 + \sigma_t^2 = 1$):** $\mathbf{u}_t(\mathbf{x}) = -\frac{1}{2}\beta(t)\big(\mathbf{x} + \nabla\log p_t(\mathbf{x})\big)$.

<!--en:1d837a58-->
- **Conclusão:** redes de velocidade por flow matching e modelos de difusão baseados em escore aprendem exatamente o mesmo objeto em coordenadas diferentes.

<!--en:67e46e69-->
::: {.slide title="Verificando o Dicionário de Alvos em um Único Ponto"}

<!--en:8b60e5c1-->
[Tradução entre Caminhos em Código]{.kicker}

<!--en:83f3e74a-->
Em $\mathbf{x} = (0.5, -0.5)$ no caminho VP em $t = 0.5$ ($\alpha_t = 0.28, \sigma_t = 0.96$), consulta-se o `oracle` exato da mistura para todos os cinco alvos e traduz-se o ponto para o caminho linear:

<!--en:547993ad-->
::: {.slide title="Condicionamento Prático: Qual Alvo Combina com Qual Caminho?"}

<!--en:9124a48a-->
[Diferenças Numéricas e de Ponderação]{.kicker}

<!--en:e1aacb23-->
- **Singularidade de divisão por zero em ruído puro ($\alpha_1 = 0$):** a previsão de ruído (`'eps'`) reconstrói $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$, dividindo por $\alpha_t \to 0$ em cronogramas que atingem ruído puro exato (portanto `'eps'` exige VP com $\alpha_1 \approx 0.007 > 0$).

<!--en:45fc0d25-->
- **Velocidade e previsão de $\mathbf{v}$ bem condicionadas:** a velocidade linear ($\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\hat{\mathbf{u}}$) e a previsão de $\mathbf{v}$ cosseno ($\hat{\mathbf{x}}_0 = \alpha_t\mathbf{x}_t - \sigma_t\hat{\mathbf{v}}$) reconstroem $\hat{\mathbf{x}}_0$ sem dividir por $\alpha_t$.

<!--en:3f84af8c-->
::: {.slide title="Perda Simples do DDPM vs. Ponderação de Score Matching"}

<!--en:e80f6bb1-->
[Unificação Histórica]{.kicker}

<!--en:06b82d3c-->
Cada família clássica de difusão generativa corresponde à escolha de um caminho, um alvo do dicionário e uma ponderação temporal:

<!--en:c8778e0b-->
| Família de modelos generativos | Caminho direto | Alvo de regressão | Relação com denoising score matching |

<!--en:9e9beb07-->
| **NCSN** (Song e Ermon, 2019) | VE ($\alpha_t = 1, \tilde\sigma_i$) | Escore $-\boldsymbol\epsilon/\tilde\sigma_i$ | Ponderada por $\tilde\sigma_i^2$, tornando a perda $\mathbb{E}\|\tilde\sigma_i\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon\|^2$ |

<!--en:8ef92214-->
| **DDPM** (Ho et al., 2020) | VP ($\alpha_t^2 + \sigma_t^2 = 1$) | Ruído $\boldsymbol\epsilon$ | $L_{\textrm{simple}} = \mathbb{E}\|\boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf{x}_t, t)\|^2 = \mathbb{E}\big[\sigma_t^2\|\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon/\sigma_t\|^2\big]$ |

<!--en:9d0564c8-->
| **Previsão de $\mathbf{v}$** (Salimans e Ho, 2022) | VP cosseno ($\cos\frac{\pi t}{2}$) | Velocidade angular $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | Igual a $(2/\pi)\,\mathbf{u}_t$; bem condicionada em $\alpha_1 = 0$ |

<!--en:b0307b42-->
| **Flow Matching** (Lipman et al., 2022) | Linear ($1 - t, t$) | Velocidade $\boldsymbol\epsilon - \mathbf{x}_0$ | Igual a $\frac{1}{(1-t)^2}\|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$; rapidez constante ao longo de caminhos retos |

<!--en:36de75c4-->
::: {.slide title="Pisos Analíticos da Perda entre Alvos e Instantes"}

<!--en:4517f4a7-->
[Por Que as Perdas de Treinamento Nunca Chegam a Zero]{.kicker}

<!--en:780cff5e-->
- **Todo alvo é $c_t\mathbf{x}_0 + f(\mathbf{x}_t)$ com $\mathbf{x}_t$ fixo:** assim, o piso irredutível da perda de cada alvo é $c_t^2$ vezes o traço da covariância a posteriori.

<!--en:0d58c2e7-->
- **Explicando a diferença de $9\times$ no platô ($4.91$ vs. $0.54$):** a velocidade linear ($c_t = -1/t$) estabiliza em $\approx 4.91$, enquanto o ruído VP ($c_t = -\alpha_t/\sigma_t$) estabiliza em $\approx 0.54$: os alvos são escalados por diferentes $c_t^2$ e os dois caminhos operam em relógios diferentes.

<!--en:e362f24d-->
::: {.slide title="Medindo o Excesso de Perda Acima do Piso Exato do Oráculo"}

<!--en:00cefcbf-->
[Verificando a Equivalência entre Caminhos]{.kicker}

<!--en:5f5fdec9-->
Usando $10^6$ sorteios de Monte Carlo, decompõe-se a perda da rede treinada de velocidade linear (`ema_v`) e da rede de ruído VP (`ema_eps`) no piso exato do oráculo mais o erro excedente da rede $\mathbb{E}\|\text{net} - \text{oracle}\|^2$:

<!--en:fdec55ee-->
**Ambas as redes aprendem exatamente a mesma média a posteriori:** seus erros excedentes sobre o oráculo são $\le 0.001$ (menores que o erro padrão de Monte Carlo), e consultar a rede de velocidade do caminho linear como preditor de ruído VP via `eps_from_velocity` coincide com `ema_eps` até quatro casas decimais ($0.540$ de perda, $0.0002$ de excesso).

<!--en:c479528d-->
::: {.slide title="Armadilha: Comparando Perdas Brutas de Treinamento entre Alvos"}

<!--en:3761e17b-->
[Diagnósticos Práticos]{.kicker}

<!--en:826bb660-->
Como o piso da perda escala com $c_t^2$, as perdas brutas de treinamento em difusão e flow matching trazem três armadilhas diagnósticas contraintuitivas:

<!--en:ea419047-->
- **Armadilha 1: platô alto $\neq$ subajuste:** uma perda de flow matching de velocidade estabilizando em $4.9$ e uma perda de ruído do DDPM estabilizando em $0.54$ estão *ambas* a menos de $0.001$ do oráculo ótimo de Bayes.

<!--en:3ece2ef1-->
- **Armadilha 2: menor perda bruta $\neq$ modelo melhor:** a diferença de $9\times$ entre $4.9$ e $0.54$ decorre do fator de amplificação $c_t^2$ ($1/t^2$ vs. $\alpha_t^2/\sigma_t^2$) e dos diferentes relógios dos dois caminhos. Modelos treinados em diferentes alvos ou cronogramas devem ser comparados em uma **unidade de alvo comum** (como $\mathbb{E}\|\hat{\mathbf{x}}_0 - \mathbf{x}_0\|^2$ em log-SNR $\lambda$ pareada) ou pela qualidade das amostras.

<!--en:7811cdc7-->
- **Armadilha 3: memorização em conjuntos de dados finitos:** o ótimo empírico em um pequeno conjunto de dados de $N$ pontos é a média a posteriori exata de $N$ massas delta de Dirac, que memoriza os exemplos de treinamento literalmente (Exercício 17.2.5); redes neurais generalizam porque o viés indutivo arquitetural suaviza o campo de velocidade pelo espaço.

<!--en:16e1ee8b-->
::: {.slide title="Teste de Conceitos: Relógio Log-SNR e Conversões de Alvos"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:9db8c264-->
Teste seu domínio dos caminhos gaussianos de probabilidade e do dicionário de alvos:

<!--en:be4d8ffe-->
1. **Instante de metade sinal, metade ruído ($\lambda_t = 0$):** em que instante $t \in [0, 1]$ a variância do sinal iguala a variância do ruído ($\alpha_t^2 = \sigma_t^2$, logo $\lambda_t = 0$) no caminho linear versus no caminho VP com $\log \bar\alpha_t = -(0.1t + 9.95t^2)$?

<!--en:93edb066-->
2. **Reescalonamento entre caminhos:** em $t = 0.5$, o caminho VP tem $\alpha_{0.5} = 0.28$ e $\sigma_{0.5} = 0.96$. Qual instante $t_{\textrm{lin}}$ do caminho linear tem a mesma log-SNR, e por qual escalar $c$ um ponto VP $\mathbf{x}_{0.5}$ deve ser multiplicado para cair no caminho linear?

<!--en:d6e71d06-->
3. **Pisos de ruído nos extremos:** na mistura 2D ($d = 2$), por que o piso de previsão de ruído VP se aproxima de $2$ quando $t \to 0$ e de $0$ quando $t \to 1$?

<!--en:557b98b6-->
**Respostas:**

<!--en:52fd2ea3-->
1. **Linear:** $1 - t = t \implies \mathbf{t = 0.50}$. **VP:** $\bar\alpha_t = 0.5 \implies 0.1t + 9.95t^2 = \log 2 \approx 0.693 \implies \mathbf{t \approx 0.26}$ (o VP passa $74\%$ do tempo no regime dominado por ruído).

<!--en:df941d4a-->
2. **Instante linear pareado:** $t_{\textrm{lin}} = \frac{\sigma}{\alpha + \sigma} = \frac{0.96}{0.28 + 0.96} \approx \mathbf{0.773}$, com fator de reescalonamento $c = \frac{1}{\alpha + \sigma} = \frac{1}{1.24} \approx \mathbf{0.806}$.

<!--en:4bd08c7b-->
3. Quando $t \to 1$, $\mathbf{x}_t \approx \boldsymbol\epsilon$, logo $\boldsymbol\epsilon$ é conhecido quase exatamente ($\text{floor} \to \mathbf{0}$). Quando $t \to 0$, um ruído minúsculo $\sigma_t\boldsymbol\epsilon$ é indistinguível da dispersão intramoda, logo $\hat{\boldsymbol\epsilon} \to \mathbf{0}$ e $\mathbb{E}\|\boldsymbol\epsilon - \mathbf{0}\|^2 = d = \mathbf{2}$.

<!--en:ceceb553-->
::: {.slide title="Resumo: Caminhos Gaussianos e Alvos Equivalentes"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:d35f4855-->
| Conceito / caminho | Definição matemática | Propriedade / invariante principal | Papel prático em difusão |

<!--en:5d475d12-->
| **Preservação de variância (VP)** | $\mathbf{x}_t = \sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\boldsymbol\epsilon$ | $\alpha_t^2 + \sigma_t^2 = 1$; cadeia discreta do DDPM em grade | Mantém entradas de variância unitária com variância unitária; $\alpha_1 \approx 0.007 > 0$ |

<!--en:37badb4d-->
| **Caminho linear (flow matching)** | $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | Caminhos condicionais retos; velocidade $\boldsymbol\epsilon - \mathbf{x}_0$ | Atinge ruído puro exato $(\alpha_1 = 0, \sigma_1 = 1)$ com velocidade escalar constante |

<!--en:3a3111df-->
| **Relógio log-SNR** | $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ | Monotonicamente decrescente de $+\infty$ a $-\infty$ | Relógio canônico que alinha todos os caminhos gaussianos via $c = 1/(\alpha_t + \sigma_t)$ |

<!--en:8b54fe1f-->
| **Flow matching condicional** | $\mathbb{E}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon)\|^2\big]$ | Igual ao erro marginal $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta} - \mathbf{u}_t\|^2 + C$ | Aprende a velocidade marginal $\mathbf{u}_t(\mathbf{x})$ a partir de pares por exemplo |

<!--en:d2b0ed5f-->
| **Dicionário de alvos** | $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \nabla \log p_t, \hat{\mathbf{v}}, \mathbf{u}_t$ | Todos afins em $\mathbf{x}_t$ e $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ | Converte qualquer preditor treinado entre alvos e cronogramas |

<!--en:20419ccb-->
| **Piso irredutível da perda** | $c_t^2\,\mathbb{E}[\operatorname{tr}\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)]$ | $\approx 0.54$ (ruído VP) vs. $\approx 4.9$ (velocidade linear) | Explica platôs altos de perda; classifica modelos pelo excesso acima do piso |
