<!--en:472a0b2c-->
# Flow Matching e Transporte Ótimo

<!--en:45ee1652-->
Os amostradores da seção anterior avaliam o escore uma vez por passo: mil vezes na cadeia reversa e algumas dezenas em seus saltos determinísticos. Eles precisam de tantos passos porque os caminhos do ruído até os dados são curvos, e um solucionador só consegue acompanhar um caminho curvo em trechos curtos. Ninguém projetou esses caminhos; eles vieram com o processo de adição de ruído. Poderíamos escolher nós mesmos o caminho do ruído até os dados, escolhendo um ao longo do qual o solucionador possa dar passos longos?

<!--en:d3cf585e-->
Imagine dois pontos de dados em $-2$ e $+2$ e uma nuvem de ruído gaussiano que deve terminar sobre eles. Se cada partícula se movesse em linha reta com velocidade escalar constante rumo ao seu próprio ponto, um único passo de Euler de tamanho um a levaria exatamente até lá. Mas um campo de velocidades é uma única função da posição e do tempo. Partículas destinadas a pontos diferentes passam pelo mesmo lugar, e ali o campo só pode apontar para uma direção.

<!--en:666805ff-->
O flow matching :cite:`Lipman.Chen.BenHamu.ea.2022` e o fluxo retificado (rectified flow) :cite:`Liu.Gong.Liu.2022` fazem essa escolha: prescrevem o caminho e aprendem apenas a velocidade que transporta massa ao longo dele. Saber quais caminhos são mais baratos é uma pergunta muito mais antiga, o problema do *transporte ótimo*. Gaspard Monge a formulou em 1781 sobre mover um monte de terra para um buraco e, sob distância quadrática, o movimento mais barato acaba sendo exatamente o que acabamos de desejar: cada partícula em linha reta com velocidade escalar constante :cite:`McCann.1997,Benamou.Brenier.2000`.

<!--en:dbeef422-->
Uma única regressão treina a velocidade de qualquer caminho montado a partir de peças simples, porque essa velocidade é uma média sobre partículas e mínimos quadrados aprendem médias (:numref:`sec_mdl-flow-matching`). Peças retas ainda produzem um fluxo curvo. Reparear ruído com dados endireita esse fluxo (:numref:`sec_mdl-rectified-flow`), e o transporte ótimo indica a que esse repareamento visa (:numref:`sec_mdl-ot-connection`). Duas partes podem ficar para uma segunda leitura: as conversões entre escore, ruído e velocidade que seguem a definição do caminho gaussiano na :numref:`sec_mdl-score-velocity-dictionary`, e a comparação entre solucionadores da :numref:`sec_mdl-sampling-learned-dynamics`.

<!--en:bbd7cd40-->
::: {.callout-important title="Um Único Relógio"}

<!--en:ea79e332-->
O tempo corre como na seção anterior, dos dados em $t = 0$ até o ruído, agora em $t = 1$. Isso vale tanto para escores quanto para velocidades: o treinamento adiciona ruído aos dados avançando no tempo, e todo amostrador integra de $t = 1$ de volta até $t = 0$.

<!--en:6040110b-->
Os artigos de flow matching citados nesta seção, bem como seu código, fazem o tempo correr no sentido oposto, do ruído em $0$ até os dados em $1$ (:numref:`fig_mdl-dyn-time-conventions`). Para comparar uma fórmula com a deles, substitua o $t$ deles por $1 - t$, leia o ruído $\mathbf{x}_0$ deles como o nosso $\boldsymbol{\epsilon}$ e os dados $\mathbf{x}_1$ deles como o nosso $\mathbf{x}_0$, e inverta o sinal de toda velocidade.

<!--en:dda09edd-->
![Um único relógio e o relógio dos artigos. Este livro (acima) coloca os dados em $t = 0$ e o ruído em $t = 1$, adiciona ruído aos dados avançando no tempo e amostra integrando um escore ou uma velocidade de $1$ até $0$. Os artigos de flow matching (abaixo) colocam o ruído em $0$ e os dados em $1$, amostrando para a frente. As densidades nas extremidades são as mesmas; a substituição $t \mapsto 1 - t$ converte um relógio no outro e inverte o sinal de toda velocidade.](../img/mdl-dyn-time-conventions.svg)

<!--en:8ded8d2d-->
Os dados são $\mathbf{x}_0 \sim p_0$, e $p_t$ é um caminho de densidades que vai de $p_0$ até o ruído $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$. Uma amostra da extremidade do ruído recebe dois nomes: $\boldsymbol{\epsilon}$ quando é ruído gaussiano, como na seção anterior, e $\mathbf{x}_1$ em enunciados sobre pareamentos, que valem para quaisquer duas leis nas extremidades.

<!--en:88d3a2a1-->
## Flow Matching

<!--en:151e5647-->
### Caminhos de Probabilidade e Campos de Velocidades

<!--en:3446f349-->
A difusão herdou seu caminho de um processo de adição de ruído e precisou então aprender o escore para executar esse processo em sentido reverso. Aqui, cabe a nós escolher o caminho. Um **caminho de probabilidade** é uma família de densidades $(p_t)_{t \in [0, 1]}$ em que $p_0$ são os dados e $p_1$ é o ruído. Um campo de velocidades $\mathbf{u}_t$ *realiza* o caminho se o par satisfaz a equação da continuidade da :numref:`sec_mdl-continuity-equation`, segundo a qual uma densidade movida por um campo de velocidades varia pelo fluxo líquido de entrada de massa,

<!--en:3c8c5ff5-->
Nesse caso, para um campo lipschitziano, integrar $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x})$ a partir de uma amostra de $p_1$ em $t = 1$ de volta até $t = 0$ fornece uma amostra de $p_t$ em todo instante, e dos dados em $t = 0$. Repare no sentido: o campo aponta na direção em que o ruído é adicionado, dos dados para o ruído, e um amostrador caminha contra ele. Se uma rede $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ aproxima $\mathbf{u}_t$, gerar equivale a resolver uma EDO a partir do ruído. Um modelo desse tipo é um fluxo normalizador contínuo (:numref:`sec_mdl-continuous-normalizing-flows`) executado em tempo reverso: seu mapa de fluxo de $t = 1$ até $t = 0$ é o gerador. O flow matching o treina sem resolver a EDO uma única vez. O objetivo natural é a **perda de flow matching**

<!--en:0aaf1a93-->
Trata-se do erro quadrático médio da rede em relação à velocidade verdadeira, tomado em média sobre o tempo e sobre a nuvem. Tal como está, não tem utilidade direta, pois faz regressão sobre um campo que não conseguimos avaliar: $\mathbf{u}_t$ depende de toda a distribuição dos dados.

<!--en:2b033149-->
Construímos, portanto, o caminho a partir de peças que sabemos escrever explicitamente. Seja uma variável condicionante $\mathbf{z}$, sorteada de uma lei $q$, um ponto de dados ou um par formado por um ponto de ruído e um ponto de dados. Para cada valor de $\mathbf{z}$, escolha uma pequena nuvem móvel $p_t(\mathbf{x} \mid \mathbf{z})$ concentrada no ponto de dados em $t = 0$ e terminando no ruído em $t = 1$: espalhada por todo o ruído se $\mathbf{z}$ for um ponto de dados, ou sobre seu próprio ponto de ruído se $\mathbf{z}$ for um par. Cada nuvem condicional vem acompanhada de uma velocidade $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ conhecida em forma fechada. O caminho é a mistura dessas nuvens, $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}$, e escrevemos $\mathbf{x}_t$ para uma partícula dele: sorteie $\mathbf{z}$ de $q$ e, em seguida, um ponto de sua nuvem no instante $t$. Qual velocidade move a mistura? Tudo nesta seção se apoia nessa resposta.

<!--en:6a93b6e6-->
**Proposição (a velocidade marginal é uma média a posteriori).** *Suponha que, para cada $\mathbf{z}$, a densidade $p_t(\cdot \mid \mathbf{z})$ seja positiva e continuamente diferenciável em $(\mathbf{x}, t)$, que satisfaça a equação da continuidade $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla \cdot \left( p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right)$ com velocidade continuamente diferenciável, e que as integrais abaixo possam ser diferenciadas sob o sinal de integração. Defina em $\{p_t > 0\}$ a* **velocidade marginal**

<!--en:61b78b70-->
*Então $(p_t, \mathbf{u}_t)$ satisfaz a equação da continuidade.*

<!--en:8201c7b6-->
A velocidade da nuvem em $\mathbf{x}$ é a média das velocidades das nuvens condicionais que poderiam ter colocado uma partícula em $\mathbf{x}$, cada uma ponderada pela verossimilhança de tê-lo feito.

<!--en:dd59372e-->
**Demonstração.** Diferencie a mistura sob o sinal de integração, substitua a equação da continuidade condicional e coloque o divergente em evidência fora da integral:

<!--en:3d01c677-->
O último passo multiplica e divide por $p_t(\mathbf{x})$ e reconhece a :eqref:`eq_mdl-marginal-velocity`. $\blacksquare$

<!--en:56b07787-->
Onde passa apenas uma nuvem condicional, a velocidade marginal coincide com a velocidade dessa nuvem. Onde várias passam, ela é a média delas — e é exatamente essa média que curvará o fluxo.

<!--en:f1bbddbd-->
### O Teorema do Flow Matching Condicional

<!--en:2e0b99fc-->
O alvo da :eqref:`eq_mdl-fm-loss` é a média a posteriori da :eqref:`eq_mdl-marginal-velocity` de uma grandeza que podemos calcular para cada amostra. Pelo lema da regressão (:numref:`sec_mdl-denoising-score-matching`), mínimos quadrados contra um alvo por amostra ajustam sua média condicional. Podemos, portanto, regredir diretamente sobre a grandeza por amostra, que é o que faz a perda de **flow matching condicional** (CFM):

<!--en:63905023-->
Ela requer apenas uma amostra de $(t, \mathbf{z}, \mathbf{x})$ e a velocidade condicional em forma fechada.

<!--en:49e2a7bf-->
**Teorema (o CFM treina o campo marginal).** *Seja $\mathbf{u}_t$ a velocidade marginal da :eqref:`eq_mdl-marginal-velocity` e suponha que $\mathbb{E}\|\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\|^2 < \infty$. Então*

<!--en:7d3f7fea-->
*com $C$ independente de $\boldsymbol{\theta}$. Em particular, os dois objetivos têm os mesmos gradientes e os mesmos minimizadores* :cite:`Lipman.Chen.BenHamu.ea.2022,Tong.Fatras.Malkin.ea.2023`.

<!--en:9d114d28-->
**Demonstração.** Aplique o lema da regressão com $X = (\mathbf{x}, t)$, em que $\mathbf{x} \sim p_t(\cdot \mid \mathbf{z})$, e $Y = \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$, que é quadrado-integrável por hipótese. A lei de $X$ é $t \sim \mathcal{U}[0,1]$ e $\mathbf{x} \sim p_t$, e a média condicional de $Y$ dado $X$ é a velocidade marginal, por sua definição na :eqref:`eq_mdl-marginal-velocity`. O lema decompõe $\mathcal{L}_{\mathrm{CFM}}$ em $\mathbb{E}\| \mathbf{u}_{\boldsymbol{\theta}}(X) - \mathbf{u}_t(\mathbf{x}) \|^2 = \mathcal{L}_{\mathrm{FM}}$ e $C = \mathbb{E}\| Y - \mathbf{u}_t(\mathbf{x}) \|^2$, que não envolve $\boldsymbol{\theta}$. $\blacksquare$

<!--en:b944b624-->
A demonstração tem uma linha porque o lema faz todo o trabalho, e o teorema não exige hipótese alguma sobre o caminho além de um alvo quadrado-integrável. Ele afirma apenas que a regressão tem o minimizador correto. Que esse minimizador transporte $p_1$ até $p_0$, quando integrado de $t = 1$ até $t = 0$, é o que a proposição anterior garante. A constante $C$ é a variância condicional do alvo: ela mede o quanto as velocidades por amostra que passam por um mesmo ponto discordam entre si, de modo que a perda CFM de um campo perfeito vale $C$, e não zero. Chamamos $C$ de *piso* da perda. O score matching por remoção de ruído tem a mesma estrutura, tendo o escore do kernel de ruído como grandeza por amostra e o escore marginal como sua média a posteriori.

<!--en:ab65d449-->
Nenhum solucionador aparece nessa perda, e nenhuma trajetória é integrada durante o treinamento. O modelo da :numref:`sec_mdl-neural-odes` que foi treinado através de dez passos de Euler acertava seus alvos com dez passos e os errava quando integrado com malha mais fina: havia ajustado um programa de dez passos. O que esta regressão ajusta é um campo, e o número de passos é escolhido depois.

<!--en:fdbff87d-->
### Escore, Ruído e Velocidade

<!--en:e34501f4-->
A proposição da velocidade marginal pede nuvens condicionais com velocidades conhecidas, e até agora não nomeamos nenhuma. A primeira família já nos pertence. Os caminhos gaussianos da seção anterior são caminhos de probabilidade desse tipo, e neles a velocidade não é um objeto novo. Suponha que uma rede tenha sido treinada para prever o ruído, como ocorre nos modelos de difusão. Precisamos de um segundo treinamento para obter uma velocidade? Não. O escore, o ruído, o ponto limpo e a velocidade são funções afins de uma única média a posteriori, e uma rede que aprendeu o ruído já aprendeu os outros três.

<!--en:bfb0f5b5-->
Condicione em um ponto de dados, $\mathbf{z} = \mathbf{x}_0$, e tome o caminho

<!--en:ab90d30d-->
com coeficientes suaves $(\alpha_t, \sigma_t)$, $(\alpha_0, \sigma_0) = (1, 0)$ e $(\alpha_1, \sigma_1) = (0, 1)$. A nuvem em torno de $\alpha_t \mathbf{x}_0$ tem largura $\sigma_t$: em $t = 0$ reduz-se ao ponto de dados, e em $t = 1$ ao ruído. Esse é o kernel de adição de ruído da seção anterior, com a extremidade do ruído posicionada em $t = 1$.

<!--en:0e8b071d-->
Comecemos pelo menor caso: dados gaussianos $x_0 \sim \mathcal{N}(0, s_0^2)$ em uma dimensão ao longo do caminho cosseno $\alpha_t = \cos\frac{\pi t}{2}$, $\sigma_t = \sin\frac{\pi t}{2}$. A marginal é $\mathcal{N}(0, s_t^2)$ com $s_t^2 = \alpha_t^2 s_0^2 + \sigma_t^2$, o escore é $-x/s_t^2$, e a velocidade é $u_t(x) = (\dot{s}_t/s_t)\, x$: uma nuvem gaussiana apenas se estica ou encolhe (Exercício :exref:`ex_mdl-flow-matching-transport-kinetic-energy`). Com $s_0 = 2$ em $t = \tfrac12$, obtemos $s_t^2 = 2.5$, e uma partícula em $x$ tem velocidade $-0.94\, x$. O campo aponta para dentro porque adicionar ruído encolhe essa nuvem, da largura $2$ em $t = 0$ para a largura $1$ em $t = 1$. Um amostrador caminha contra ele e estica a nuvem de volta à largura $2$. Com $s_0 = 1$, toda $p_t$ é a gaussiana padrão e a nuvem nunca se move: $u \equiv 0$.

<!--en:794b3b72-->
**Proposição (identidade escore–velocidade).** *Para o caminho gaussiano da :eqref:`eq_mdl-gaussian-path`, em qualquer $t$ com $\alpha_t, \sigma_t > 0$ e em $\{p_t > 0\}$, a velocidade marginal é uma função afim do escore marginal:*

<!--en:0c7fccc5-->
A velocidade é um múltiplo da posição somado a um múltiplo do escore, e o cronograma sozinho fixa ambos os múltiplos. Os dados entram apenas por meio do escore. O colchete diante do escore vale $\sigma_t^2\, \frac{d}{dt} \log(\sigma_t/\alpha_t)$, que é positivo sempre que a razão ruído-sinal está crescendo, como ocorre em todo caminho que utilizamos. A identidade pode então ser resolvida para o escore, de modo que cada campo determina o outro.

<!--en:280ae437-->
**Demonstração.** Mostramos que ambos os membros são funções afins de uma mesma média a posteriori, $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$. Diferenciar o caminho fornece a velocidade condicional $\dot{\mathbf{x}}_t = \dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \boldsymbol{\epsilon}$, com $\boldsymbol{\epsilon} = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$. Tomando a média a posteriori conforme a :eqref:`eq_mdl-marginal-velocity`,

<!--en:060c3062-->
O escore marginal é a média a posteriori dos escores dos kernels, que é a fórmula de Tweedie da seção anterior. O kernel $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ tem escore $(\alpha_t \mathbf{x}_0 - \mathbf{x})/\sigma_t^2$, logo

<!--en:3e784aba-->
Substituir esse $\hat{\mathbf{x}}_0$ na velocidade e agrupar os termos em $\mathbf{x}$ e $\nabla \log p_t$ produz a :eqref:`eq_mdl-score-velocity`. $\blacksquare$

<!--en:a3a0f932-->
Vale explicitar dois casos especiais. Em um caminho preservador de variância, $\alpha_t^2 + \sigma_t^2 = 1$, de modo que $\sigma_t \dot{\sigma}_t = -\alpha_t \dot{\alpha}_t$ e o coeficiente do escore se simplifica para $\dot{\alpha}_t/\alpha_t$: $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$. Para a EDE preservadora de variância da seção anterior, $\alpha_t = \exp\big(-\tfrac12 \int_0^t \beta(s)\, ds\big)$, logo $\dot{\alpha}_t/\alpha_t = -\tfrac12 \beta(t)$ e a velocidade é $-\tfrac12 \beta(t) \big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$. Essa é exatamente a velocidade do fluxo de probabilidade $\mathbf{f} - \tfrac12 g^2 \nabla \log p_t$ (:numref:`sec_mdl-continuity-equation`) com $\mathbf{f} = -\tfrac12 \beta\, \mathbf{x}$ e $g^2 = \beta$. Nesse caminho, a velocidade do flow matching e a EDO de fluxo de probabilidade são o mesmo campo no mesmo relógio. O caminho cosseno do exemplo gaussiano também preserva variância, de modo que podemos conferir a fórmula nele: $\nabla \log p_t = -x/s_t^2$ fornece $\frac{\dot\alpha_t}{\alpha_t}(1 - 1/s_t^2)\, x = \alpha_t \dot{\alpha}_t (s_0^2 - 1)\, x / s_t^2$, a taxa de estiramento $\dot{s}_t/s_t$ encontrada acima.

<!--en:e8848e47-->
No caminho retilíneo $\alpha_t = 1 - t$, $\sigma_t = t$, utilizado no restante da seção, a identidade se escreve $\mathbf{u}_t(\mathbf{x}) = -\big(\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})\big)/(1 - t)$.

<!--en:20278f14-->
A mesma média a posteriori está por trás dos alvos nos quais as redes são treinadas na prática (:numref:`tab_mdl-score-noise-velocity`).

<!--en:12301ce5-->
:Alvos de rede em um caminho gaussiano. Cada linha apresenta a grandeza que a rede prevê, a média a posteriori que ela estima e sua conversão a partir do escore. O nome previsão $\mathbf{v}$ vem da literatura; no caminho cosseno, seu alvo $\alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ vale $2/\pi$ vezes o alvo de velocidade.

<!--en:ebe37e77-->
| A rede prevê | Média a posteriori | A partir do escore $\mathbf{s} = \nabla \log p_t$ |

<!--en:bfe51d11-->
| escore $\mathbf{s}_{\boldsymbol{\theta}}$ | $\nabla \log p_t(\mathbf{x})$ | $\mathbf{s}$ |

<!--en:e69a4837-->
| ruído $\hat{\boldsymbol{\epsilon}}$ | $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t = \mathbf{x}]$ | $-\sigma_t\, \mathbf{s}$ |

<!--en:d7f1b1bc-->
| ponto limpo $\hat{\mathbf{x}}_0$ | $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $(\mathbf{x} + \sigma_t^2\, \mathbf{s})/\alpha_t$ |

<!--en:12bf8309-->
| velocidade $\mathbf{u}_{\boldsymbol{\theta}}$ | $\mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t = \mathbf{x}]$ | a identidade da :eqref:`eq_mdl-score-velocity` |

<!--en:eabd397e-->
| previsão $\mathbf{v}$, $\hat{\mathbf{v}}$ | $\mathbb{E}[\alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $-\tfrac{\sigma_t}{\alpha_t}\, \mathbf{x} - \sigma_t\, \tfrac{\alpha_t^2 + \sigma_t^2}{\alpha_t}\, \mathbf{s}$ |

<!--en:213e5aa6-->
Cada linha é uma função afim dependente de $t$ da mesma média a posteriori, de modo que uma rede treinada em qualquer linha define todas as outras. Qual linha é mais fácil de aprender é outra questão, ligada à variância dos alvos de treinamento nas duas extremidades do caminho (Exercício :exref:`ex_mdl-flow-matching-transport-target-conditioning`). Um preditor de ruído é, portanto, também um campo de velocidades: os amostradores desta seção se aplicam a ele após a conversão da :numref:`tab_mdl-score-noise-velocity`.

<!--en:5fa852f0-->
### Exemplo: Dois Pontos em Uma Dimensão

<!--en:ad7ffbae-->
Antes de escolher entre caminhos, resolvamos um caso até o fim. Para o conjunto de dados de dois pontos da abertura, todos os objetos vistos até aqui têm forma fechada, e essa forma fechada exibe a falha que a :numref:`sec_mdl-rectified-flow` corrige. Os dados são $x_0 = \pm a$ com probabilidade $\tfrac12$ cada, para $a = 2$: as duas modas da mistura recorrente do capítulo sem sua largura. O ruído é $\epsilon \sim \mathcal{N}(0, 1)$, sorteado independentemente de $x_0$. Tomamos o caminho gaussiano com $\alpha_t = 1 - t$ e $\sigma_t = t$, que liga cada ponto de dados ao seu ponto de ruído por um segmento de reta percorrido com velocidade constante: $x_t = (1 - t)\, x_0 + t\, \epsilon$, com velocidade $\dot{x}_t = \epsilon - x_0$.

<!--en:a7bf46bd-->
Tome o ponto de dados como variável condicionante, $\mathbf{z} = x_0$. Dado $x_0$, a posição $x_t$ segue $\mathcal{N}((1 - t)\, x_0, t^2)$, uma densidade positiva para $t > 0$, de modo que a proposição da velocidade marginal se aplica. Isolando $\epsilon = (x - (1 - t)\, x_0)/t$, expressamos a velocidade em função da posição atual, $u_t(x \mid x_0) = (x - x_0)/t$. Executada em tempo reverso, a partícula segue rumo ao seu ponto de dados na velocidade exata para chegar em $t = 0$.

<!--en:45fa611d-->
Para tomar a média dessa velocidade, precisamos da distribuição a posteriori de $x_0$ em um ponto $x$. A razão de chances a posteriori de $+a$ contra $-a$ em $x$ é a razão entre as duas densidades gaussianas. No expoente, os termos $x^2$ e $(1 - t)^2 a^2$ se cancelam e resta apenas o termo cruzado; logo, a razão de chances vale $\exp\big(2 (1 - t)\, a x / t^2\big)$ e a média a posteriori é $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big((1 - t)\, a x / t^2\big)$. A velocidade marginal é, portanto,

<!--en:5107564b-->
Executada em tempo reverso, a nuvem em $x$ segue rumo à média dos dois alvos, ponderados pela plausibilidade de cada um a partir de $x$, na velocidade que chega no horário exato. Em $(t, x) = (0.5, 0.5)$, a velocidade é $-2.86$; em $(0.7, -1)$, é $0.97$. Três propriedades podem ser lidas diretamente da :eqref:`eq_mdl-two-point-velocity`, e a :numref:`fig_mdl-dyn-two-point-flow` ilustra as duas primeiras.

<!--en:185924fb-->
* **Em $t = 1$, o campo é $u_1(x) = x$.** A amostra de ruído não traz informação alguma sobre seu alvo, de modo que a média a posteriori coincide com a média dos dados, $0$. Um único passo de Euler de $t = 1$ até $t = 0$, $x \mapsto x - u_1(x)$, envia *toda* amostra para $0$. Isso vale para quaisquer dados sob pareamento independente: $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$, de modo que um passo do campo exato cai exatamente sobre a média dos dados.

<!--en:c34cdaf6-->
* **A origem primeiro atrai e depois repele.** À medida que $t$ diminui, um amostrador se move contra $u_t$; logo, uma inclinação positiva na origem puxa partículas em direção a ela e uma inclinação negativa as afasta. A inclinação vale $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$: $+0.56$ em $t = 0.9$, zero em $t^* = 2\sqrt{2} - 2 \approx 0.83$ (a raiz de $(1 - t)\, a^2 = t^2$), $-0.31$ em $t = 0.8$ e $-14$ em $t = 0.5$. Partículas próximas de $0$ derivam em direção a $0$ até que $t$ caia a $t^*$ e só partem rumo a uma moda mais tarde; assim, o fluxo escolhe uma moda tardiamente. Longe da origem, a $\tanh$ satura e $u_t \approx (x \mp a)/t$, a própria velocidade condicional.

<!--en:a517602b-->
* **O piso se acumula perto do ruído.** O alvo $\epsilon - x_0$ tem quadrado médio $a^2 + 1 = 5$. Desse total, $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2 \approx 2.0$ corresponde ao piso, com $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$, e os $3.0$ restantes são o quadrado médio da velocidade marginal. Quase todo o valor de $C$ vem de $t > 0.5$, onde as duas nuvens se sobrepõem e a posição não revela para qual ponto sua partícula se dirige. Abaixo de $t = 0.4$, a posição já o revela, e apenas cerca de um milésimo do piso é acumulado ali, embora a velocidade condicional $(x - x_0)/t$ cresça ilimitadamente (Exercício :exref:`ex_mdl-flow-matching-transport-late-decisions`).

<!--en:36cab35f-->
![Dois pontos de dados em $\pm 2$ e ruído gaussiano padrão com pareamento independente; a amostragem vai do ruído em $t=1$ (direita) até os dados em $t=0$ (esquerda). (a) Trajetórias do fluxo marginal exato sobre as faixas de um desvio padrão das duas nuvens condicionais: até que $t$ caia a $t^*=0.83$, toda trajetória se move em direção a $0$, e as que partem perto de $0$ só seguem rumo a uma moda abaixo de $t\approx 0.6$. (b) A velocidade $u_t(x)$ vale $x$ em $t=1$, sua inclinação na origem torna-se negativa e acentuada à medida que $t$ diminui, e ela tende a $(x\mp 2)/t$ longe da origem.](../img/mdl-dyn-two-point-flow.svg)

<!--en:5ca1050f-->
A célula calcula a inclinação na origem por diferença finita nos três instantes da segunda propriedade. Em seguida, coloca à prova a primeira propriedade e pergunta o que mais passos fariam: integra o campo exato de $t = 1$ até $t = 0$ com $1$, $2$, $4$ e $8$ passos iguais de Euler, partindo de toda a lei do ruído, e imprime quanta massa cai a uma distância de até $0.1$ de um ponto de dados, junto com a média de $|x|$ ao final. A lei do ruído é representada por uma grade fina de pontos iniciais ponderados pela densidade gaussiana, de modo que nada na saída é aleatório.

<!--en:58c770fb-->
As inclinações coincidem com as da fórmula. Após um único passo de Euler, nenhuma massa fica perto de um ponto de dados e a média de $|x|$ vale $0$: todas as amostras caem sobre a média dos dados. Assim, o desejo da abertura falha já em seu primeiro teste. Todo caminho condicional é reto, mas o fluxo marginal é curvo, e o passo único e longo que esperávamos dar colapsa todas as amostras na média.

<!--en:dce1163b-->
Mais passos reparam o estrago rapidamente. Dois passos levam pouco mais de um terço da massa até um ponto de dados, quatro levam tudo exceto cerca de um por cento, e oito levam praticamente tudo. Tão poucos passos bastam porque o último passo de qualquer grade aterrissa na média a posteriori $a \tanh(\cdot)$, que vale $\pm a$ sempre que os passos anteriores tiverem afastado a partícula o bastante da origem (Exercício :exref:`ex_mdl-flow-matching-transport-late-decisions`). Mas economizar passos era justamente nosso objetivo. Como parear ruído com dados para que o fluxo saia reto e um único passo baste é o tema da :numref:`sec_mdl-rectified-flow`.

<!--en:ff5472b8-->
## Fluxo Retificado

<!--en:f7239a13-->
### Caminhos Retilíneos e Seus Cruzamentos

<!--en:952d2453-->
O exemplo de dois pontos usou caminhos condicionais retilíneos. Em $d$ dimensões, a mesma construção pareia uma amostra de dados $\mathbf{x}_0$ com uma amostra de ruído $\boldsymbol{\epsilon}$, sorteadas independentemente, e as une por um segmento de reta percorrido com velocidade constante:

<!--en:da05c4ed-->
A velocidade condicional não depende de $t$, e a perda CFM da :eqref:`eq_mdl-cfm-loss` torna-se o objetivo de **fluxo retificado** :cite:`Liu.Gong.Liu.2022,Lipman.Chen.BenHamu.ea.2022`

<!--en:b2c0e0bd-->
O treinamento sorteia dados e ruído, interpola entre ambos e regride sobre a diferença. Esse é todo o algoritmo. Seu nome já antecipa o que vem a seguir: *retificado* significa endireitado, e reto é o que o fluxo se torna depois que o pareamento é reparado. O fluxo de pares independentes, como acabamos de ver, não é reto.

<!--en:48140606-->
Um ponto técnico precisa ser esclarecido. Com ruído gaussiano, poderíamos condicionar apenas em $\mathbf{x}_0$, como no exemplo de dois pontos, e a proposição da velocidade marginal se aplicaria diretamente. Condicionar no par é o que nos permite trocar o pareamento mais adiante, mas, dado o par, um ponto deslizando sobre uma reta não tem densidade, de modo que a proposição não se aplica literalmente como enunciada. Sua conclusão permanece válida, pelo mesmo cálculo aplicado à esperança $\mathbb{E}\,\varphi(\mathbf{x}_t)$ de uma função de teste suave $\varphi$ (Exercício :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`).

<!--en:1d8565b0-->
Por que o fluxo se curva? Dois segmentos que se cruzam em $(\mathbf{x}, t)$ entregam à média a posteriori da :eqref:`eq_mdl-marginal-velocity` duas direções diferentes (:numref:`fig_mdl-dyn-fm-paths`). Como uma função assume um único valor em cada ponto, o campo toma a média delas. Uma EDO cujo campo é lipschitziano em $\mathbf{x}$ admite exatamente uma trajetória passando por cada ponto (:numref:`sec_mdl-ode-existence-uniqueness`), de modo que duas trajetórias do fluxo aprendido jamais podem se encontrar. Onde os segmentos se cruzam, as trajetórias se curvam afastando-se uma da outra.

<!--en:5b6d87aa-->
![Três pares dados–ruído em uma dimensão unidos por segmentos retos (tracejados), dos quais dois pares se cruzam (×). Onde os segmentos se cruzam, a velocidade marginal calcula a média de suas direções; assim, as trajetórias de seu fluxo (contínuas), integradas do ruído em $t = 1$ até os dados em $t = 0$, se curvam e nunca se encontram. Cada trajetória termina em um ponto de dados diferente daquele de seu próprio segmento, e as trajetórias chegam na mesma ordem em que partiram.](../img/mdl-dyn-fm-paths.svg)

<!--en:2ec1e4c0-->
A meta é um campo cujas trajetórias sejam retas percorridas com velocidade constante. Um campo assim é constante ao longo de cada trajetória, de modo que um único passo de Euler de qualquer tamanho é exato. O pareamento independente está longe desse limite. Como a perda já é minimizada pelo campo correto e as peças já são tão retas quanto possível, a única coisa que resta mudar é qual ponto de ruído se liga a qual ponto de dados.

<!--en:2cca61cc-->
### Exemplo: Duas Luas

<!--en:d38f3796-->
Os dois pontos tinham uma fórmula fechada, e ela mostrou que um único passo falha. De quantos passos precisa uma rede treinada, em dados sem fórmula fechada? Tomamos as duas luas, dois crescentes entrelaçados no plano, treinamos uma pequena rede sobre elas e contamos os passos. Para medir a qualidade das amostras, usamos a **distância de energia ao quadrado** :cite:`Szekely.Rizzo.2013` entre leis $P$ e $Q$ com primeiros momentos finitos,

<!--en:dbff5550-->
em que $X, X' \sim P$ e $Y, Y' \sim Q$ são independentes. Ela compara a distância média entre um ponto de $P$ e um ponto de $Q$ com as distâncias médias dentro de cada lei. Székely e Rizzo chamam essa própria expressão de distância de energia; nós a qualificamos como ao quadrado porque sua raiz quadrada é que constitui a métrica. Trata-se de uma MMD ao quadrado (:numref:`sec_mdl-ipm-mmd`), nula somente se $P = Q$. Estimamos seu valor a partir de duas amostras pela estatística U não viesada, e todos os valores reportados abaixo correspondem a essa distância ao quadrado.

<!--en:c925cdd1-->
A célula constrói os dados, padronizados para média zero e variância unitária por coordenada, uma amostra retida para avaliação com $2{,}048$ pontos e um único array de ruído `z_eval` reutilizado em todas as comparações seguintes. Em seguida, avalia duas referências contra a amostra retida: uma nova amostra dos dados e uma massa pontual na média dos dados, que é o que um único passo de Euler do campo exato produz.

<!--en:b3a1d975-->
Duas amostras da mesma lei pontuam a poucos milésimos de zero, o limite de resolução da métrica para esse tamanho amostral. A massa pontual atinge cerca de $0.9$.

<!--en:31aa1892-->
O modelo é uma pequena rede tanh que recebe $(\mathbf{x}, t)$ e retorna uma velocidade; `field` a avalia. A função `train_rf` recebe um amostrador de pares, permitindo trocar o pareamento depois. Ela retorna a rede acompanhada de sua perda média nos últimos $500$ lotes — já que lotes isolados oscilam — e nas duas coordenadas, de modo que o valor impresso é $\mathcal{L}_{\mathrm{RF}}/2$.

<!--en:4f1cdea5-->
A primeira execução pareia ruído e dados independentemente. Pelo teorema do CFM, sua perda não pode chegar a zero, e o patamar em que ela estaciona mede o quanto os segmentos se cruzam. O piso $C$ é a variância condicional de $\boldsymbol{\epsilon} - \mathbf{x}_0$ dado $\mathbf{x}_t$, em média sobre $t$. Conseguimos conhecê-lo antes de treinar? Para um conjunto finito de dados, sim, sem rede alguma. Dado $\mathbf{x}_t$, a distribuição a posteriori de $\mathbf{x}_0$ atribui a cada ponto de treinamento $\mathbf{x}_0'$ um peso proporcional a $\exp\big(-\|\mathbf{x}_t - (1 - t)\, \mathbf{x}_0'\|^2 / 2t^2\big)$. O alvo é $\boldsymbol{\epsilon} - \mathbf{x}_0 = (\mathbf{x}_t - \mathbf{x}_0)/t$, logo sua variância condicional é a variância a posteriori de $\mathbf{x}_0$ dividida por $t^2$. A função `pairing_floor` calcula a média dessa grandeza ao longo de $4{,}000$ sorteios de $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ e divide por dois, pois `train_rf` reporta a perda por coordenada.

<!--en:710c0a25-->
O piso vale cerca de $1.37$ por coordenada, variando na segunda casa decimal de um sorteio para o outro. Uma rede perfeita pararia aí. A nossa dispõe de duas camadas ocultas de $256$ unidades e $10{,}000$ passos com $2{,}048$ pares cada para chegar perto.

<!--en:ec4da3ff-->
A perda se estabiliza em torno de $1.4$ por coordenada, a poucos centésimos do piso. Uma perda de $1.4$ não indica, portanto, um mau ajuste: quase toda ela vem da discordância entre segmentos que se cruzam, algo que nenhuma rede pode eliminar. Pelo teorema do CFM, apenas o excesso acima do piso constitui erro do campo.

<!--en:e7dbdad2-->
Esses poucos centésimos não são tão pequenos quanto parecem, contudo. O alvo tem quadrado médio $2$ por coordenada — uma unidade vinda do ruído e outra dos dados padronizados — e $1.37$ desse total é piso. O próprio campo tem, assim, quadrado médio de apenas cerca de $0.6$, e seu erro representa alguns pontos percentuais desse valor. Reencontraremos esse erro nas amostras.

<!--en:3a8c6386-->
A amostragem integra $\dot{\mathbf{x}} = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ de $t = 1$ até $0$ pelo método de Euler (:numref:`sec_mdl-euler-runge-kutta`): $K$ passos de tamanho $1/K$, cada um subtraindo $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)/K$ em $t = 1, 1 - 1/K, \ldots, 1/K$. A função `euler_path` retorna a trajetória completa, de forma `(steps + 1, n, 2)`, cuja última linha é a amostra gerada.

<!--en:424e78e0-->
Um passo do campo exato daria a massa pontual que marcou $0.9$. Para o campo treinado, a célula integra o array de ruído `z_eval` com $K = 1, 2, 4, \ldots, 64$ passos e traça a distância de energia ao quadrado até os dados retidos em eixos log–log. Como o estimador é não viesado, na resolução da métrica ele pode assumir valores ligeiramente negativos; o gráfico os limita em $10^{-3}$.

<!--en:619894fe-->
Um único passo marca de $0.7$ a $0.75$, na mesma ordem de grandeza da massa pontual na média ($0.9$): a rede aprendeu, de forma imperfeita, o colapso que o campo exato produz em $t = 1$. Dois passos marcam de $0.16$ a $0.19$, quatro de $0.03$ a $0.04$, oito cerca de $0.01$ ou menos e, de dezesseis passos em diante, a distância permanece a poucos milésimos de zero. A queda inicial é o erro de discretização de Euler; o resíduo final é o erro do campo treinado, tão pequeno quanto a métrica consegue resolver com $2{,}048$ pontos. Mais passos ajudam, como deve ocorrer para um campo ajustado sem solucionador — ao contrário do campo treinado através de dez passos de Euler na :numref:`sec_mdl-neural-odes`, que piorava quando seus passos eram refinados.

<!--en:8ca61300-->
Uma métrica resume tudo em um único número, por isso vale observar o que ela sintetiza. A próxima célula exibe as amostras geradas com $1$, $2$, $8$ e $32$ passos, ao lado dos dados retidos.

<!--en:4ad3186c-->
Um passo produz uma mancha em torno da média e dois passos produzem uma faixa inclinada. Oito passos espalham a nuvem em dois crescentes, ainda com muitos pontos espalhados entre eles. Trinta e dois passos limpam quase todos esses pontos intermediários e desenham duas luas separadas, semelhantes aos dados no último painel. Colocados lado a lado com os dados, porém, os crescentes gerados são um pouco mais espessos, com alguns pontos remanescentes nas lacunas. Como mais passos não os removem, essas imperfeições pertencem ao campo e não ao solucionador: são a aparência visível dos poucos centésimos entre a perda e seu piso.

<!--en:17b2f67b-->
A métrica mal registra esses defeitos. Por comparar distâncias médias entre pontos, ela informa onde está a massa muito antes de informar quão nítidas são as bordas; um valor no limite de resolução da métrica não certifica amostras tão nítidas quanto os dados. O que mais passos de fato eliminam é o erro do solucionador — e, segundo a métrica, isso custa de dezesseis a trinta e duas avaliações da rede por amostra. Esse é o preço da curvatura que o pareamento independente imprime ao fluxo.

<!--en:e53c3e6a-->
### Reflow

<!--en:a61f04d2-->
É o pareamento independente que curva o fluxo, e o próprio modelo treinado fornece um pareamento melhor. Integre sua EDO a partir de novos pontos de ruído e pareie cada ponto de ruído $\boldsymbol{\epsilon}$ com o ponto final $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ ao qual ele chega. Como trajetórias de um mesmo fluxo nunca se cruzam, esses novos pares se cruzam muito menos do que pares independentes. Retreinar a mesma arquitetura sobre os novos pares chama-se **reflow** :cite:`Liu.Gong.Liu.2022`.

<!--en:69c5947e-->
Reparear causa algum prejuízo? Poderia estragar as leis nas extremidades ou parear pontos mais distantes entre si do que antes. Não faz nem uma coisa nem outra. A distância pela qual um pareamento move seus pontos é medida por seu *custo de transporte* $\mathbb{E}\, c(\mathbf{x}_1 - \mathbf{x}_0)$, a média sobre os pares de uma função convexa $c$ do deslocamento, como seu comprimento ao quadrado. No enunciado a seguir, letras maiúsculas denotam caminhos aleatórios: $\mathbf{X}_t$ é o segmento reto de um par, e $\mathbf{Z}_t$ é a trajetória do fluxo que parte do mesmo ponto de ruído.

<!--en:22dfd93f-->
**Proposição (o reflow preserva as marginais e reduz o custo de transporte).** *Sejam $(\mathbf{X}_0, \mathbf{X}_1)$ um par formado por um ponto de dados e um ponto de ruído com segundos momentos finitos, $\mathbf{X}_t = (1 - t) \mathbf{X}_0 + t \mathbf{X}_1$, $\mathbf{u}_t$ a velocidade marginal desse caminho reto e $\mathbf{Z}_t$ a solução de $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ em tempo reverso a partir da extremidade do ruído, $\mathbf{Z}_1 = \mathbf{X}_1$. Suponha que $\mathbf{X}_t$ tenha densidade positiva para todo $t > 0$ e que $\mathbf{u}_t$ seja continuamente diferenciável e lipschitziana em $\mathbf{x}$ com constante independente de $t$, garantindo a existência do fluxo. Então (i) $\mathbf{Z}_t$ tem a mesma lei de $\mathbf{X}_t$ para todo $t$, em particular $\mathbf{Z}_0 \sim p_0$; (ii) para toda função convexa $c$,*

<!--en:f59a3811-->
**Demonstração.** (i) A lei de $\mathbf{X}_t$ satisfaz a equação da continuidade com $\mathbf{u}_t$, pela proposição da velocidade marginal com $\mathbf{z} = (\mathbf{X}_0, \mathbf{X}_1)$ na forma fraca que abrange massas pontuais (Exercício :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`). A lei de $\mathbf{Z}_t$ também a satisfaz, pois $\mathbf{Z}_t$ se move com o campo $\mathbf{u}_t$. Ambas coincidem com $p_1$ em $t = 1$, e duas soluções da equação da continuidade para um campo desse tipo que coincidem em um instante coincidem em todos os instantes. Essa unicidade é o único passo que não demonstramos por completo: a :numref:`sec_mdl-probability-flow-ode` apresentou o argumento para densidades suaves positivas, caso em que ao longo de cada trajetória ambas as log-densidades variam à taxa $-\nabla \cdot \mathbf{u}_t$, e o utilizamos aqui sem refazê-lo na forma fraca. (ii) Escreva o deslocamento como uma integral no tempo e aplique a desigualdade de Jensen duas vezes:

<!--en:50702307-->
A primeira desigualdade é a de Jensen para a média temporal. A igualdade usa (i) para substituir $\mathbf{Z}_t$ por $\mathbf{X}_t$ e, em seguida, a definição da velocidade marginal. A última desigualdade é a desigualdade de Jensen condicional. $\blacksquare$

<!--en:9f16d6fb-->
Com $c = \|\cdot\|^2$, o último passo perde exatamente a variância condicional, de modo que o custo cai pelo menos pelo piso do pareamento antigo: $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$. O piso $C$, um incômodo durante o treinamento, torna-se a economia mínima garantida por uma rodada de reflow. Onde nenhum segmento se cruza, o piso é zero e reparear nada tem a ganhar.

<!--en:716e7bdf-->
As hipóteses são mais fortes do que nossos exemplos admitem. Para os dois pontos, e para qualquer conjunto finito de treinamento pareado independentemente com ruído gaussiano, o campo marginal é lipschitziano em $[\delta, 1]$ para cada $\delta > 0$, mas não até $t = 0$: a inclinação $-14$ do campo de dois pontos em $t = 0.5$ cresce ilimitadamente quando $t \to 0$. A demonstração cobre então o fluxo apenas até o instante $\delta$: fornece (i) para $t \ge \delta$ e (ii) na forma $\mathbb{E}\, c\big((\mathbf{Z}_1 - \mathbf{Z}_\delta)/(1 - \delta)\big) \le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0)$. Não demonstramos a passagem ao limite $\delta \to 0$ e, nesse sentido, os exemplos a seguir vão além da proposição.

<!--en:6c3d8e88-->
Para os dois pontos, a conclusão pode ser verificada diretamente. Como um fluxo em uma dimensão preserva ordem, uma rodada pareia cada ponto de ruído $\epsilon$ com $a \operatorname{sign}(\epsilon)$ (Exercício :exref:`ex_mdl-flow-matching-transport-reflow-two-points`). Esse pareamento custa $a^2 - 2a\sqrt{2/\pi} + 1 = 1.81$, contra $a^2 + 1 = 5$ do pareamento independente, e seus segmentos nunca se cruzam; assim, a segunda rodada tem $C = 0$ e seu campo é integrado de forma exata por um único passo de Euler.

<!--en:4ab5f51f-->
Para as duas luas, a célula sorteia $8{,}192$ novos pontos de ruído, integra o modelo treinado por $32$ passos para obter seus pontos finais e treina uma nova rede com `train_rf` sobre esses pares fixos.

<!--en:d387454c-->
A perda do reflow cai abaixo de um milésimo, onde a primeira perda havia parado em $1.4$, mostrando que os novos segmentos quase nunca se cruzam. Um campo sem cruzamentos é quase constante ao longo de suas trajetórias, de modo que poucos passos de Euler devem bastar. A próxima célula amostra de ambos os modelos com $1$, $2$ e $32$ passos a partir do mesmo array de ruído.

<!--en:c1449198-->
Ela também imprime o comprimento quadrático médio dos pares antigos e dos novos, justamente o custo delimitado pela proposição. Os pares antigos custam $4$: o ruído e os dados padronizados têm variância unitária em cada uma das duas coordenadas, e para sorteios independentes as variâncias se somam. O piso do pareamento independente, somado nas duas coordenadas, é o dobro do valor impresso antes, cerca de $2.75$. Para o fluxo marginal exato, a proposição garante, portanto, novos pares com custo de no máximo cerca de $1.25$.

<!--en:c7d30a77-->
Um único passo de Euler do modelo após reflow atinge a mesma pontuação de trinta e dois passos do modelo original: no máximo um ou dois milésimos, a resolução da métrica, onde um único passo do original marcava cerca de $0.7$. Não poderia ter ido além disso: a rede com reflow foi treinada para reproduzir os pontos finais de $32$ passos do primeiro modelo, herdando assim o erro deste junto com suas amostras.

<!--en:5d8cf2cf-->
O comprimento quadrático médio dos pares cai de $4$ para cerca de $0.3$, muito abaixo do limite $1.25$ garantido pela proposição. A folga vem do primeiro passo da demonstração: a desigualdade de Jensen para a média temporal passa longe da igualdade nas trajetórias curvas do primeiro fluxo.

<!--en:af54696b-->
A retidão também pode ser medida diretamente, pela distância média de cada trajetória de $32$ passos até a corda que une suas duas extremidades.

<!--en:56fef9d5-->
As trajetórias originais se afastam cerca de um quarto de unidade de suas cordas: partem em direção à média, onde um único passo de Euler as deixava, e só depois desviam rumo às luas. Já as trajetórias após reflow permanecem a menos de meio centésimo de suas cordas — cerca de cinquenta vezes mais perto —, razão pela qual um único passo basta. O reflow endireita um fluxo, mas não o torna ótimo: em mais de uma dimensão, um fluxo pode ser reto e livre de cruzamentos e ainda assim mover massa por uma distância maior do que o necessário.

<!--en:6380f076-->
## Transporte Ótimo e Retidão

<!--en:c7e4097a-->
### Acoplamentos e a Distância de Wasserstein

<!--en:edf38578-->
O reflow reduziu o custo de transporte. Quão baixo esse custo pode chegar, e será reto o fluxo do pareamento mais barato? Retomemos o vocabulário da :numref:`sec_mdl-optimal-transport`. Um **acoplamento** $\pi$ de $p_0$ e $p_1$ é uma lei conjunta de pares com essas marginais: um plano que especifica quanta massa viaja de cada ponto de origem para cada ponto de destino. A **distância de 2-Wasserstein** é o custo do plano mais barato sob distância quadrática,

<!--en:cd8383e7-->
em que $\Pi(p_0, p_1)$ é o conjunto dos acoplamentos. Assim, $W_2^2$ é o menor deslocamento quadrático médio capaz de transformar uma lei na outra.

<!--en:8dd3b85e-->
Qual é a forma do plano mais barato? Quando uma das duas leis possui densidade e ambas têm segundos momentos finitos, ele é único e não divide massa: é dado por um mapa a partir da lei com densidade. Para nós, essa lei é o ruído $p_1$, e o mapa do ruído para os dados é o gradiente de uma função convexa, o *mapa de Brenier*. Esse é o teorema de Brenier :cite:`Brenier.1991`, que citamos sem demonstração. Os dados não precisam ter densidade: os dois pontos não têm, nem um conjunto finito de treinamento como nossas $8{,}192$ luas. Na reta, o teorema é fácil de visualizar: a derivada de uma função convexa de uma variável nunca decresce, de modo que o mapa ótimo mantém os pontos em ordem.

<!--en:0b33fa13-->
O menor exemplo é uma gaussiana em uma dimensão, com dados $\mathcal{N}(m, s^2)$, $s > 0$, e ruído $\mathcal{N}(0, 1)$. O pareamento ordenado envia cada quantil no mesmo quantil, $x_0 = m + s\epsilon$, com custo $\mathbb{E}(m + s\epsilon - \epsilon)^2 = m^2 + (s - 1)^2$. Já o pareamento independente custa $\mathbb{E}(\epsilon - x_0)^2 = m^2 + 1 + s^2$. Em uma dimensão, o pareamento ordenado é ótimo para qualquer custo convexo: se dois pares se cruzam, trocar seus alvos não aumenta o custo (Exercício :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d da :numref:`sec_mdl-test-functions-transport`). Logo,

<!--en:bd729f9e-->
A distância separa o custo de deslocar a média do custo de esticar a largura. Entre $\mathcal{N}(0, 4)$ e $\mathcal{N}(0, 1)$, ela vale $1$, contra $5$ para pares independentes (painéis (a) e (b) da :numref:`fig_mdl-dyn-couplings-energy`): o pareamento independente gasta quatro quintos de seu custo fazendo massa cruzar outra massa.

<!--en:f0bc16ce-->
Isso explica onde terminam as trajetórias da :numref:`fig_mdl-dyn-fm-paths`. Em uma dimensão, as trajetórias de um fluxo não podem se cruzar; logo, o fluxo preserva ordem, e o pareamento que preserva ordem é o ótimo. Na reta, portanto, uma única rodada de reflow atinge o transporte ótimo (Exercício :exref:`ex_mdl-flow-matching-transport-reflow-two-points`).

<!--en:12016509-->
Em duas dimensões, a ausência de cruzamentos não basta. Gire uma nuvem gaussiana padrão em torno da origem por um quarto de volta em tempo unitário, com o campo que atribui ao ponto $(\xi_1, \xi_2)$ a velocidade $\tfrac{\pi}{2}\, (-\xi_2, \xi_1)$. Nenhuma trajetória cruza outra, e a nuvem termina onde começou, de modo que $W_2^2(p_0, p_1) = 0$. Ainda assim, toda partícula se move, com velocidade escalar $\tfrac{\pi}{2}\|\mathbf{x}\|$. É um carrossel: todos viajam, e a multidão como um todo não sai do lugar (painel (c) da :numref:`fig_mdl-dyn-couplings-energy`).

<!--en:8580af6b-->
Endireitar os arcos não resolve o problema. Pareie cada $\mathbf{x}_0$ com seu quarto de volta $\mathbf{R}\mathbf{x}_0$ e ligue os dois por um segmento. Os segmentos $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ nunca se cruzam, pois essa matriz é invertível para todo $t$, e cada um é percorrido com velocidade constante. Logo, $C = 0$ e o reflow deixa o pareamento inalterado, embora ele custe $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ contra $W_2^2 = 0$. Na reta, cruzamentos são a única maneira de desperdiçar movimento; no plano, um pareamento pode ser reto, livre de cruzamentos e ainda assim incorreto. O teorema de Brenier aponta o que lhe falta: um mapa ótimo é o gradiente de uma função convexa, e um quarto de volta não é gradiente de função alguma — a derivada de um gradiente é uma matriz simétrica, e $\mathbf{R}$ não é simétrica.

<!--en:a1f4e0bf-->
![Três maneiras de mover uma gaussiana. (a) Pareamento independente dos dados $\mathcal{N}(0,4)$ em $t=0$ com o ruído $\mathcal{N}(0,1)$ em $t=1$, traçado para dez níveis de quantis igualmente espaçados ($0.05, 0.15, \ldots, 0.95$): os segmentos se cruzam e o deslocamento quadrático médio é $5$. (b) O pareamento ordenado $x_0=2\epsilon$ nunca se cruza e custa $1$, a distância de Wasserstein ao quadrado. (c) Uma nuvem gaussiana padrão no plano, girada de um quarto de volta. Os arcos da rotação (tracejados) têm energia cinética $\pi^2/2$. As cordas que pareiam cada ponto com seu quarto de volta (setas) são retas, nunca se cruzam e custam $4$. A nuvem termina onde começou, de modo que $W_2^2=0$: em duas dimensões, um pareamento reto e sem cruzamentos não precisa ser ótimo.](../img/mdl-dyn-couplings-energy.svg)

<!--en:888ad0c6-->
Um pareamento registra apenas onde cada partícula termina. Como cobrar pelo movimento no caminho? Considere uma partícula que viaja de $\mathbf{x}_1$ até $\mathbf{x}_0$ em tempo unitário ao longo de algum caminho $\mathbf{x}_t$. Pela desigualdade de Jensen para a média temporal,

<!--en:3655d4a6-->
com igualdade somente se a velocidade for constante. A integral do quadrado da velocidade escalar é mínima sobre a reta percorrida com velocidade constante, penalizando cada desvio e cada mudança de ritmo. Sua média sobre as partículas é a **energia cinética** de um fluxo, $\int_0^1 \mathbb{E}\|\mathbf{u}_t(\mathbf{x}_t)\|^2\, dt$. O carrossel tem energia cinética $(\pi/2)^2\, \mathbb{E}\|\mathbf{x}\|^2 = \pi^2/2 \approx 4.9$, inteiramente desperdiçada.

<!--en:84d234af-->
A energia cinética também ordena fluxos que compartilham as mesmas extremidades. Tome três fluxos entre os dados $\mathcal{N}(0, 4)$ e o ruído $\mathcal{N}(0, 1)$: o fluxo reto do pareamento ordenado, o fluxo marginal de segmentos retos sob pareamento independente e o caminho cosseno da :numref:`sec_mdl-score-velocity-dictionary`. Qual é o mais barato, e será que um fluxo montado a partir de segmentos retos supera um que não o é? Todos os três têm marginais gaussianas $\mathcal{N}(0, s_t^2)$, de modo que sua velocidade é $(\dot{s}_t/s_t)\, x$ e sua energia cinética vale $\int_0^1 \dot{s}_t^2\, dt$ (Exercício :exref:`ex_mdl-flow-matching-transport-kinetic-energy`). A célula confere primeiro os dois custos de pareamento, $5$ e $1$, ordenando amostras.

<!--en:05e0cd24-->
O fluxo reto ordenado é o mais barato, com energia cinética $W_2^2 = 1$. A surpresa está na ordem dos outros dois: os segmentos retos do pareamento independente produzem um fluxo marginal que custa $1.86$, mais do que o $1.23$ do caminho cosseno. Sua variância $s_t^2 = 4(1 - t)^2 + t^2$ primeiro encolhe quando $t$ cai de $1$ para $0.8$ e depois cresce, fazendo as partículas se moverem para dentro e depois de volta para fora. Segmentos condicionais retos sob o pareamento errado não produzem um fluxo reto.

<!--en:1fe155e5-->
### O Teorema de Benamou–Brenier

<!--en:2ad9cd9e-->
O mais barato dos três fluxos custou exatamente $W_2^2$, o custo do pareamento mais barato. Isso não é coincidência das gaussianas: o fluxo mais barato entre duas leis custa sempre o mesmo que o pareamento mais barato, e é justamente o fluxo que transporta cada par desse pareamento ao longo de seu segmento com velocidade constante. Esse é o resultado mais profundo da seção, conectando o problema estático da :eqref:`eq_mdl-w2`, que pareia extremidades, aos objetos que o flow matching treina, que são fluxos.

<!--en:2fc42dfc-->
**Teorema (Benamou–Brenier).** *Sejam $p_0$ e $p_1$ leis com segundos momentos finitos, e suponha que uma delas, aqui o ruído $p_1$, possua densidade. Chame um par $(p_t, \mathbf{u}_t)$ de admissível se $\mathbf{u}_t$ for continuamente diferenciável e lipschitziana em $\mathbf{x}$ com constante independente de $t$, e se o par satisfizer a equação da continuidade com extremidades $p_0$ e $p_1$. (i) Todo par admissível tem energia cinética de pelo menos $W_2^2(p_0, p_1)$. (ii) Una os pares de um acoplamento ótimo por segmentos retos. Se a velocidade marginal desse caminho for admissível, sua energia cinética vale $W_2^2(p_0, p_1)$, de modo que, tomando o mínimo sobre pares admissíveis,* :cite:`Benamou.Brenier.2000`

<!--en:8a28541d-->
A condição em (ii) é satisfeita, por exemplo, quando o mapa de Brenier é um difeomorfismo suave com derivada e derivada da inversa limitadas. Sem ela, a igualdade continua valendo, tomando-se o mínimo sobre soluções fracas da equação da continuidade com velocidade quadrado-integrável. Não demonstramos essa forma geral, embora nossos exemplos precisem dela: o campo ótimo para os dois pontos tem inclinação $1/t$ e não é admissível.

<!--en:aa1b2b0f-->
**Demonstração.** Delimitamos a menor energia cinética por $W_2^2$ por baixo e por cima. A etapa II fornece o limite inferior (i), e a etapa III estabelece (ii).

<!--en:e6608e07-->
I. *Todo fluxo define um acoplamento.* Seja $\mathbf{Z}_t$ a solução de $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$ em tempo reverso a partir de $\mathbf{Z}_1 \sim p_1$. Pelo resultado de unicidade usado na proposição do reflow, $\mathbf{Z}_t \sim p_t$ para todo $t$, de modo que $(\mathbf{Z}_0, \mathbf{Z}_1)$ é um acoplamento de $p_0$ e $p_1$.

<!--en:9d3d2c87-->
II. *Limite inferior.* O custo desse acoplamento é de pelo menos $W_2^2$, e a desigualdade de Jensen para a média temporal o delimita pela energia cinética:

<!--en:95e42b41-->
III. *Limite superior.* Tome um acoplamento ótimo $\pi^\star$ e sua interpolação retilínea $\mathbf{X}_t = (1 - t)\mathbf{X}_0 + t\mathbf{X}_1$, com velocidade marginal $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]$. Pela proposição da velocidade marginal em sua forma fraca, esse par satisfaz a equação da continuidade com as extremidades corretas e, pela desigualdade de Jensen condicional, sua energia cinética é

<!--en:f57ac540-->
Os dois limites coincidem. $\blacksquare$

<!--en:f402ec81-->
O que o teorema diz sobre o modelo? Treine o fluxo retificado sobre um pareamento ótimo e o desejo da abertura será realizado: o piso é zero, o campo exato é constante ao longo de cada trajetória, e um único passo de Euler de tamanho um o integra sem erro. Ambas as propriedades correspondem aos casos de igualdade da demonstração, cujas duas desigualdades já apareceram na proposição do reflow. Quando o fluxo de um acoplamento ótimo é admissível, ele atinge o limite inferior; logo, a desigualdade em III torna-se igualdade e a variância condicional é zero: os segmentos de um acoplamento ótimo não se cruzam. Já a desigualdade de Jensen em II só é exata se cada partícula se mover com velocidade constante, de modo que todo minimizador move suas partículas em linha reta com velocidade constante. A recíproca falha, como mostrou o quarto de volta: um fluxo pode ser reto, livre de cruzamentos e exato em um passo sem ser o mais barato; ele só atinge $W_2^2$ se seu pareamento também for ótimo (Exercício :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`).

<!--en:4566db42-->
Um acoplamento ótimo é, portanto, o alvo ideal, e a prática dispõe de duas aproximações para ele. O reflow repareia usando o próprio modelo. Já um pareamento por *transporte ótimo em minilote* :cite:`Tong.Fatras.Malkin.ea.2023,Pooladian.BenHamu.DomingoEnrich.ea.2023` dispensa um modelo previamente treinado: antes de cada passo de treinamento, repareia os pontos de ruído e de dados do lote pela atribuição de menor distância quadrática total. O Exercício :exref:`ex_mdl-flow-matching-transport-minibatch-ot` treina as duas luas com esse pareamento e mede seu efeito sobre o patamar da perda, a pontuação em um passo e o comprimento dos pares. Nenhum dos dois métodos encontra o acoplamento ótimo entre as duas leis: um plano em lote depende do lote, enquanto o reflow estaciona em qualquer pareamento sem cruzamentos — ótimo ou não, como mostrou o quarto de volta —, além de herdar os erros do primeiro modelo.

<!--en:eba4c8e0-->
## Amostrando com um Campo Aprendido

<!--en:b534fa50-->
Endireitar o fluxo é uma maneira de economizar avaliações da rede. A outra é aproveitar melhor cada avaliação: um solucionador de ordem superior, ou passos concentrados onde a trajetória efetivamente se move. Essa via está aberta tanto a um escore aprendido quanto a uma velocidade aprendida, pois a EDO de fluxo de probabilidade da :numref:`sec_mdl-score-based-generative-modeling` converte um escore em um campo de velocidades — e, em um caminho preservador de variância, exatamente no campo que o flow matching aprenderia. Uma amostra custa uma avaliação do campo por estágio do solucionador, e a questão é como gastar um orçamento fixo delas. Realizamos um experimento sobre um campo sem erro de aprendizado, de modo que todo erro observado venha do solucionador.

<!--en:cd2ad25d-->
O método de Heun é de segunda ordem, mas avalia o campo duas vezes por passo. Vale pagar duas avaliações? Tomamos a EDO de fluxo de probabilidade com o escore *exato* da mistura recorrente, componentes em $\pm 2$ com variância $0.25$, sob o cronograma preservador de variância com $\beta(t)$ crescendo linearmente de $0.1$ a $20$. A célula integra de $t = 1$ até $t = 0$ com Euler e com o método de Heun (:numref:`sec_mdl-euler-runge-kutta`), comparando os pontos finais de $8{,}000$ pontos iniciais com uma solução de referência de Heun com $800$ passos. Ambos os métodos recebem os mesmos orçamentos de $10$ a $80$ avaliações do campo (a linha NFE da tabela impressa, de “número de avaliações da função”), distribuídos em duas grades temporais: passos iguais em $t$ e a grade *quadrática* $t_k = (1 - k/K)^2$ para $k = 0, \ldots, K$, cujos passos encolhem perto da extremidade dos dados $t = 0$. O erro de Heun cai com o quadrado do passo e o de Euler cai com o passo; com avaliações suficientes, Heun tem de vencer. Dez avaliações bastam?

<!--en:3df3dc47-->
Na grade uniforme, as ordens aparecem nas taxas: cada duplicação do orçamento divide o erro de Euler por cerca de dois e o de Heun por um fator que sobe de cerca de três rumo a quatro. A custo igual, porém, Heun perde com $10$ avaliações (cerca de $0.08$ contra $0.04$ de Euler) e com $20$ (quase $0.03$ contra $0.02$), só assumindo a dianteira a partir de $40$. Na grade quadrática, Heun vence em todos os orçamentos e, com $10$ avaliações, seu erro — cerca de $0.03$ — já fica abaixo do de Euler em qualquer uma das duas grades. Euler reage no sentido oposto: a grade quadrática mais que dobra seu erro. Nesse campo, para orçamentos pequenos, é a grade que decide qual solucionador vence.

<!--en:9faa611e-->
Como um método de primeira ordem consegue superar um de segunda ordem? O erro no ponto final é uma soma de erros de passo com sinal, e erros de sinais opostos podem se cancelar. A próxima célula mede quanto desse cancelamento ocorre. Ela toma o erro do $k$-ésimo passo grosso, iniciado sobre um ponto da trajetória exata, e o multiplica pela sensibilidade do ponto final a um deslocamento naquele instante, lida a partir de uma trajetória vizinha do fluxo exato. O produto $c_k$ é a contribuição daquele passo para o erro final, em primeira ordem. A célula imprime duas tabelas: a fração $|\sum_k c_k| / \sum_k |c_k|$ que sobrevive à soma e o total $\sum_k |c_k|$ antes de qualquer cancelamento, em média sobre os pontos iniciais. Sua última linha informa que fração do comprimento de cada trajetória fica entre $t = 1$ e $t = 0.5$.

<!--en:8352b3bd-->
Até $t = 0.5$, as trajetórias percorreram menos de um décimo de seu comprimento total, porque durante quase todo esse intervalo a lei ruidosa está próxima de $\mathcal{N}(0, 1)$, cujo escore cancela a deriva. Passos iguais em $t$ gastam metade do orçamento nesse único décimo, razão pela qual vale tentar uma grade adensada perto dos dados.

<!--en:76ee7482-->
As frações explicam a vantagem de Euler. Com passos iguais, apenas cerca de um oitavo dos erros de passo de Euler sobrevive no ponto final, em todos os orçamentos, contra mais da metade dos de Heun. Antes do cancelamento, os erros de passo de Euler são os maiores: seus totais na segunda tabela superam o dobro dos de Heun em todos os orçamentos. Se uma fração tão grande tivesse sobrevivido, Euler teria perdido em toda parte. Sua liderança vem de cancelamento — uma propriedade deste campo nesta grade, e não do método. A grade quadrática retira esse cancelamento: nela sobrevive cerca de um terço dos erros de passo de Euler, contra de um quarto a dois quintos dos de Heun.

<!--en:9d6a2105-->
Surpreendentemente, isso é quase tudo o que a grade quadrática altera. Os totais brutos mal percebem a mudança de grade. Para Heun com $10$ avaliações, o total é $0.13$ em passos iguais e $0.125$ na grade quadrática, permanecendo próximos por poucos pontos percentuais em todos os orçamentos. O total de Euler chega a diminuir na grade quadrática — em cerca de um sétimo com $10$ avaliações e um décimo com $80$ — e, ainda assim, seu erro no ponto final mais que dobra. Concentrar os passos tornou a soma absoluta dos erros apenas ligeiramente menor; o que mudou foi quanto deles se cancela, beneficiando Heun e prejudicando Euler. A grade quadrática é mais grosseira do que parece: seu passo no instante $t$ vale cerca de $2\sqrt{t}$ vezes o passo uniforme, menor abaixo de $t = 1/4$ e maior acima.

<!--en:6ab163b0-->
Amostradores para modelos de imagem também adensam seus passos perto dos dados e ajustam o grau desse adensamento experimentalmente :cite:`Karras.Aittala.Aila.ea.2022`, conforme descreve a :numref:`sec_diffusion-samplers`. Nossas tabelas mostram por que é preciso medir: comparar solucionadores em uma única grade é fazer uma afirmação sobre aquela grade.

<!--en:b822572d-->
Duas questões permanecem abertas. Ninguém sabe encontrar o pareamento ótimo de forma barata em alta dimensão; o reflow e o repareamento em lotes apenas se aproximam dele. E a pergunta com que o capítulo começou — quão poucos passos um modelo pode dar — continua sendo respondida empiricamente para cada novo campo: o número de passos e sua distribuição na grade são ajustados, não deduzidos. O :numref:`chap_diffusion` retoma ambas as questões para imagens.

<!--en:30ac03ff-->
## Resumo

<!--en:bf785e3e-->
O caminho do ruído até os dados pode ser escolhido. A velocidade que o realiza é a média a posteriori das velocidades dos caminhos por amostra, de modo que o flow matching condicional a treina por mínimos quadrados, com um piso de perda $C$ que mede o quanto esses caminhos discordam entre si. Todo modelo desta seção e da anterior é treinado dessa forma: ajusta a média condicional de uma grandeza por amostra conhecida em forma fechada e amostra com um solucionador. Em um caminho gaussiano, o escore, o ruído e a velocidade são transformações afins de uma mesma média a posteriori, permitindo ler uma única rede como qualquer um dos três. Caminhos condicionais retos produzem um fluxo curvo onde quer que os segmentos se cruzem; o reflow repareia o ruído com os próprios pontos finais do fluxo, não aumenta o custo de transporte e, nas duas luas, permite que um único passo de Euler iguale trinta e dois. O custo não pode cair abaixo da distância de Wasserstein ao quadrado, a menor energia cinética de qualquer fluxo entre as extremidades, atingida pelo movimento retilíneo com velocidade constante somente sob um pareamento ótimo. Quantos passos um campo exige depende também de onde eles são posicionados, porque a grade decide quanto dos erros de passo se cancela: no campo exato da mistura recorrente, o método de Heun perde para Euler abaixo de cerca de $40$ avaliações em grade uniforme e vence em todos os orçamentos em uma grade adensada perto dos dados.

<!--en:2294243a-->
## Exercícios

<!--en:107a5b9d-->
1. **Interpolantes estocásticos.** ● :citet:`Albergo.Boffi.VandenEijnden.2023` escrevem os caminhos desta seção e da anterior como $\mathbf{x}_t = a_t \mathbf{x}_0 + b_t \mathbf{x}_1 + c_t \mathbf{w}$, em que $(\mathbf{x}_0, \mathbf{x}_1)$ é sorteado de um acoplamento de $p_0$ e $p_1$, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ é independente de ambos e os cronogramas suaves satisfazem $a_0 = b_1 = 1$ e $a_1 = b_0 = c_0 = c_1 = 0$. Com $p_1$ gaussiana, os caminhos de difusão e de fluxo retificado correspondem ao caso unilateral $c \equiv 0$; o termo latente $c_t \mathbf{w}$ atende caminhos bilaterais entre $p_0$ e $p_1$ arbitrárias.
    1. Tome $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1, \mathbf{w})$ na velocidade marginal da :eqref:`eq_mdl-marginal-velocity`. Mostre que ela vale $\mathbb{E}[\dot{a}_t \mathbf{x}_0 + \dot{b}_t \mathbf{x}_1 + \dot{c}_t \mathbf{w} \mid \mathbf{x}_t = \mathbf{x}]$ e escreva a perda CFM correspondente da :eqref:`eq_mdl-cfm-loss`.
    1. Dê cronogramas que recuperem o fluxo retificado da :eqref:`eq_mdl-rf-path` e o caminho cosseno, cujos coeficientes de dados e de ruído são $\cos \tfrac{\pi t}{2}$ e $\sin \tfrac{\pi t}{2}$, ambos com extremidades independentes e $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$.
    1. Para $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$, extremidades independentes e $c_t > 0$, mostre que o interpolante possui a mesma velocidade marginal que o interpolante com $c \equiv 0$ e $\sqrt{b_t^2 + c_t^2}$ no lugar de $b_t$.
    1. Para $c_t > 0$, mostre que $\nabla \log p_t(\mathbf{x}) = -\mathbb{E}[\mathbf{w} \mid \mathbf{x}_t = \mathbf{x}] / c_t$. O que o ruído interior proporciona quando $p_1$ é uma distribuição arbitrária em vez de uma gaussiana?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants`

<!--en:8dd8e4b1-->
1. **Decisões tardias.** Considere o exemplo de dois pontos com dados $\pm a$.
    1. Atribua ao ponto $+a$ o peso $w$ e ao ponto $-a$ o peso $1 - w$. Repita a dedução da :eqref:`eq_mdl-two-point-velocity` e mostre que a média a posteriori passa a ser $a \tanh\big((1 - t)\, a x/t^2 + \tfrac12 \log\tfrac{w}{1 - w}\big)$. Onde aterrissa agora um único passo de Euler de $t = 1$ até $t = 0$?
    1. Para pesos iguais, mostre que $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$ e que, à medida que $t$ cai, a origem passa de atratora a repulsora em $t^* = \tfrac12\big(\sqrt{a^4 + 4a^2} - a^2\big)$, que vale $2\sqrt{2} - 2 \approx 0.83$ para $a = 2$. Como $t^*$ se comporta quando $a \to \infty$ e quando $a \to 0$? Interprete ambos os limites.
    1. Mostre que, longe da origem, a inclinação $\partial_x u_t$ tende a $1/t$, e que um passo de Euler de $t = h$ até $t = 0$ cai exatamente sobre $\pm a$ a partir de qualquer ponto onde a $\tanh$ esteja saturada. Qual parte do fluxo limita, então, um solucionador de passo fixo, e em quais instantes?
    1. O piso é $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2$ com $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$. Mostre que $C \le a^2 + 1$. Em seguida, explique por que os instantes próximos de $t = 0$ contribuem com quase nada para $C$, embora a velocidade condicional $(x - x_0)/t$ seja ilimitada ali. Use o fato de que a densidade de $x_t$ perto de $0$ tem ordem $e^{-(1 - t)^2 a^2/2t^2}/t$.
   :exlabel:`ex_mdl-flow-matching-transport-late-decisions`

<!--en:f06f2ee0-->
1. **Energia cinética de caminhos gaussianos.**
    1. Mostre que, se $p_t = \mathcal{N}(0, s_t^2)$ em uma dimensão, a velocidade $u_t(x) = (\dot{s}_t/s_t)\, x$ satisfaz a equação da continuidade e que sua energia cinética é $\int_0^1 \dot{s}_t^2\, dt$. Por que uma nuvem gaussiana não precisa de nenhuma outra velocidade?
    1. Para dados $\mathcal{N}(0, 4)$ e ruído $\mathcal{N}(0, 1)$, escreva $s_t$ para os três fluxos da célula: o fluxo reto do pareamento ordenado, o fluxo marginal de segmentos retos sob pareamento independente e o caminho cosseno. Mostre que as duas primeiras energias cinéticas valem exatamente $1$ e $5 - \pi$.
    1. Repita o pareamento independente para dados $\mathcal{N}(0, 1)$. Mostre que seu fluxo marginal tem energia cinética $2 - \pi/2 \approx 0.43$, embora $W_2^2 = 0$. Qual pareamento tem custo zero, e qual é seu fluxo?
   :exlabel:`ex_mdl-flow-matching-transport-kinetic-energy`

<!--en:0f77541c-->
1. [code] **Uma rodada de reflow em dois pontos.** Tome dados $\pm a$, ruído $\mathcal{N}(0, 1)$, o pareamento independente e o fluxo marginal da :eqref:`eq_mdl-two-point-velocity` do exemplo de dois pontos.
    1. Usando a proposição de preservação de ordem da :numref:`subsec_mdl-flow-order` e simetria, mostre que o mapa de fluxo de $t = 1$ até $t = 0$ é $\epsilon \mapsto a \operatorname{sign}(\epsilon)$, de modo que uma rodada de reflow produz o pareamento ordenado.
    1. Mostre que seu custo é $a^2 - 2a\sqrt{2/\pi} + 1$, cerca de $1.81$ para $a = 2$, contra $a^2 + 1 = 5$ do pareamento independente, e explique por que esse custo coincide com $W_2^2$.
    1. Mostre que os segmentos após reflow $(1 - t)\, a \operatorname{sign}(\epsilon) + t\, \epsilon$ nunca se cruzam, de modo que o piso da segunda rodada é $C = 0$, e escreva seu campo explicitamente. Um passo de Euler desse campo é exato?
    1. Integre o campo em forma fechada com RK4 a partir de $20{,}000$ sorteios gaussianos em $t = 1$ até $t = 10^{-3}$ (a inclinação do campo cresce como $1/t$, por isso pare antes de $0$) e confira os pontos finais e o custo.
    1. O piso do pareamento independente vale $C \approx 2.03$ para $a = 2$. Calcule-o por quadratura a partir da fórmula do item (d) do Exercício :exref:`ex_mdl-flow-matching-transport-late-decisions` e encontre o instante acima do qual $99\%$ dele é acumulado. Verifique o limite $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$ da proposição do reflow. Quanta folga ele deixa neste caso?
   :exlabel:`ex_mdl-flow-matching-transport-reflow-two-points`

<!--en:cd1a4b95-->
1. [code] **Pareamento por transporte ótimo em minilote.** Substitua `independent_pairs` por um amostrador que sorteie seu lote em blocos de $256$ pontos de ruído e $256$ pontos de dados e repareie cada bloco pela atribuição de menor distância quadrática total (`scipy.optimize.linear_sum_assignment` sobre a matriz de custos $256 \times 256$), treinando em seguida com `train_rf`.
    1. Reporte o patamar da perda, a distância de energia ao quadrado em $1$, $2$, $8$ e $32$ passos e o comprimento quadrático médio dos pares antes e depois do repareamento. Compare com o pareamento independente e com o reflow.
    1. Mostre que um ponto de ruído repareado continua sendo um sorteio gaussiano padrão e que um ponto de dados repareado continua sendo um sorteio dos dados, de modo que o campo marginal ainda transporta $p_1$ até $p_0$.
    1. Explique por que o pareamento em lote não é um acoplamento ótimo das duas distribuições e o que acontece conforme o tamanho do bloco cresce. Qual dos dois métodos de repareamento exige um modelo treinado, e qual herda seus erros?
   :exlabel:`ex_mdl-flow-matching-transport-minibatch-ot`

<!--en:0d3460ff-->
1. **Condicionamento dos alvos de previsão.** Considere o caminho gaussiano da :eqref:`eq_mdl-gaussian-path` com dados unidimensionais $x_0 \sim \mathcal{N}(0, 1)$ e o caminho cosseno.
    1. Calcule, em função de $t$, as variâncias dos alvos de treinamento amostrados na :numref:`tab_mdl-score-noise-velocity`: o escore condicional $-\epsilon/\sigma_t$, o ruído $\epsilon$, o ponto limpo $x_0$, a velocidade $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ e o alvo $\mathbf{v}$, $\alpha_t \epsilon - \sigma_t x_0$. Quais divergem, e em qual extremidade do caminho?
    1. Uma rede treinada no ruído produz $\hat{\epsilon}$ com erro $\delta$. Mostre que o ponto limpo implícito $(x - \sigma_t \hat{\epsilon})/\alpha_t$ carrega erro $\sigma_t \delta/\alpha_t$, e que o ruído implícito por uma previsão de ponto limpo com erro $\delta$ carrega $\alpha_t \delta/\sigma_t$. Em qual extremidade do caminho cada erro é amplificado?
    1. Mostre que, no caminho cosseno, o alvo de velocidade vale $\pi/2$ vezes o alvo $\mathbf{v}$, de modo que a previsão $\mathbf{v}$ equivale à previsão de velocidade, e que a velocidade implícita por uma previsão de ruído carrega erro $\pi\delta/(2\alpha_t)$. Quais parametrizações mantêm o erro limitado nas duas extremidades?
    1. As conversões da :numref:`tab_mdl-score-noise-velocity` valem para quaisquer dados. Verifique numericamente a :eqref:`eq_mdl-score-velocity` na mistura $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$ sobre o caminho cosseno em $t = 0.4$. Em uma grade de pontos $x$, calcule a velocidade marginal uma vez como a média a posteriori de $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$, ponderando cada componente por sua probabilidade a posteriori, e outra vez a partir do escore da mistura ruidosa. Os dois valores devem coincidir até o erro de arredondamento. Quais números no cálculo mudam quando os pesos da mistura passam a ser $0.8$ e $0.2$, e quais não mudam?
   :exlabel:`ex_mdl-flow-matching-transport-target-conditioning`

<!--en:9d04625d-->
1. **O reflow preserva marginais e pode estacionar.**
    1. Demonstre em detalhe o item (i) da proposição do reflow para o caminho retilíneo, cujas leis condicionais são massas pontuais. Para uma função de teste suave $\varphi$ de suporte compacto, mostre que $\frac{d}{dt}\mathbb{E}\,\varphi(\mathbf{X}_t) = \mathbb{E}\big[\nabla\varphi(\mathbf{X}_t) \cdot \mathbf{u}_t(\mathbf{X}_t)\big]$, que é a equação da continuidade em forma fraca. Onde entra a propriedade da torre da esperança condicional, e onde entra a hipótese de Lipschitz?
    1. Seja $\pi_k$ o pareamento após $k$ rodadas. Mostre que $\mathbb{E}_{\pi_k}\|\mathbf{x}_1 - \mathbf{x}_0\|^2$ é não crescente e limitada inferiormente por $W_2^2$, sendo portanto convergente.
    1. Mostre que, se uma rodada nada altera, $\pi_{k+1} = \pi_k$, então $C = 0$ para $\pi_k$. Identifique o ponto fixo em uma dimensão.
    1. Em duas dimensões, pareie cada $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ com $\mathbf{R}\mathbf{x}_0$, em que $\mathbf{R}$ é a rotação de um quarto de volta. Mostre que os segmentos $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ nunca se cruzam (a matriz é invertível para todo $t$, pois seus autovalores são $(1 - t) \pm \mathrm{i}\, t$), de modo que $C = 0$ e o reflow nada altera, embora o custo seja $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ contra $W_2^2 = 0$. Para quais matrizes $\mathbf{A}$ o mapa linear $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ é o gradiente de uma função convexa e, portanto, um pareamento ótimo de $\mathcal{N}(\mathbf{0}, \mathbf{I})$ com sua imagem?
   :exlabel:`ex_mdl-flow-matching-transport-reflow-fixed-points`

<!--en:c6fa5d85-->
1. [code] **Um amostrador estocástico para um modelo de flow matching.** ●
    1. No caminho retilíneo $\alpha_t = 1 - t$, $\sigma_t = t$, inverta a :eqref:`eq_mdl-score-velocity` para obter $\nabla \log p_t(\mathbf{x}) = -\big(\mathbf{x} + (1 - t)\, \mathbf{u}_t(\mathbf{x})\big)/t$.
    1. Mostre que, para todo $g \ge 0$, a EDE $d\mathbf{X} = \big[\mathbf{u}_t(\mathbf{X}) - \tfrac12 g^2 \nabla \log p_t(\mathbf{X})\big] dt + g\, d\bar{\mathbf{W}}$, integrada de $t = 1$ até $t = 0$ com um movimento browniano $\bar{\mathbf{W}}$ correndo em tempo reverso, tem as marginais $p_t$. Substitua $\tau = 1 - t$, escreva a equação de Fokker–Planck em $\tau$ e use $\nabla \cdot (p \nabla \log p) = \Delta p$. Por que o termo de escore entra com sinal negativo aqui? Um campo de velocidades treinado define, portanto, toda uma família de amostradores estocásticos.
    1. Implemente o amostrador com Euler–Maruyama para o campo treinado das duas luas, usando $g \in \{0, \tfrac12, 1\}$ e $K \in \{8, 32, 128\}$ passos. Avalie o escore apenas em $t = 1, 1 - 1/K, \ldots, 1/K$, pois ele é singular em $t = 0$, e reporte a distância de energia ao quadrado de cada execução. Qual valor de $g$ exige menos passos para uma dada qualidade, e o ruído ajuda em $K = 8$?
    1. Repita para o campo após reflow. Explique, a partir da retidão de suas trajetórias, por que nenhuma amostra estocástica em um passo pode igualar sua amostra determinística em um passo.
   :exlabel:`ex_mdl-flow-matching-transport-stochastic-sampler`

<!--en:8d978bc2-->
[Discussões](https://d2l.discourse.group/t/36869)

<!--en:de8e941a-->
Flow Matching, Fluxos Retificados e Transporte Ótimo<br>**caminhos de probabilidade · flow matching condicional · dicionário escore–velocidade · reflow · transporte ótimo de Wasserstein**

<!--en:b6ff0af8-->
::: {.slide title="Por Que Amostradores de Difusão Precisam de Tantos Passos?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:4e7e144b-->
- **Trajetórias curvas de difusão:** as trajetórias da EDO de fluxo de probabilidade herdadas da adição de ruído OU / EDE VP curvam-se ao longo do tempo. Na mistura desta seção, elas percorrem mais de $90\%$ de seu comprimento abaixo de $t = 0.5$, e um solucionador precisa de 20–50 passos para acompanhá-las.

<!--en:d758b261-->
- **Ideal retilíneo de velocidade constante:** se as partículas viajam ao longo de $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ sem cruzamentos ($\dot{\mathbf{x}}_t = \mathbf{x}_1 - \mathbf{x}_0$), um **único** passo de Euler ($h = 1$) é $100\%$ exato.

<!--en:30fadf6b-->
- **Paradigma de flow matching:** prescreva $p_t$ diretamente e ajuste $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ às velocidades por amostra via mínimos quadrados.

<!--en:b1b57b59-->
::: {.slide title="Convenção de Tempo: Dados em t = 0 e Ruído em t = 1"}

<!--en:50236848-->
[Relógio Unificado do Capítulo]{.kicker}

<!--en:ccf7df02-->
Para comparar difusão baseada em escore (§{sec_mdl-score-matching-diffusion-flow}) e flow matching (§{sec_mdl-flow-matching-transport}) exatamente na mesma base, este livro mantém **um único relógio** do início ao fim: os dados $\mathbf{x}_0 \sim p_0$ ficam em $t = 0$, e o ruído gaussiano padrão $\mathbf{x}_1 = \boldsymbol{\epsilon} \sim p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ fica em $t = 1$.

<!--en:230e31fe-->
- **A amostragem integra de $t = 1$ até $t = 0$:** a velocidade $\mathbf{u}_t(\mathbf{x})$ aponta no sentido direto de adição de ruído ($t: 0 \to 1$), de modo que um passo generativo de Euler subtrai $\Delta t\,\mathbf{u}_t(\mathbf{x})$.

<!--en:ea5879c0-->
- **Traduzindo artigos de flow matching:** a literatura que coloca o ruído em $t = 0$ e os dados em $t = 1$ é obtida fazendo $t \mapsto 1 - t$, trocando $(\mathbf{x}_0, \mathbf{x}_1)$ e invertendo o sinal da velocidade $\mathbf{u} \mapsto -\mathbf{u}$.

<!--en:46f0cd6c-->
::: {.slide title="Caminhos de Probabilidade e o Campo de Velocidade Marginal"}

<!--en:49a0efea-->
[Formulação do Flow Matching]{.kicker}

<!--en:ead67c6c-->
Um campo de velocidades $\mathbf{u}_t: \mathbb{R}^d \to \mathbb{R}^d$ **realiza** um caminho de probabilidade $(p_t)_{t \in [0, 1]}$ entre $p_0$ e $p_1$ se o par satisfaz a equação da continuidade $\partial_t p_t + \nabla \cdot (p_t\,\mathbf{u}_t) = 0$. Como construir $(p_t, \mathbf{u}_t)$ quando $p_0$ é conhecida apenas por amostras?

<!--en:483186a9-->
- **Monte $p_t$ a partir de nuvens condicionais:** seja $\mathbf{z} \sim q$ uma variável condicionante (um ponto limpo $\mathbf{x}_0$ ou um par acoplado $(\mathbf{x}_0, \mathbf{x}_1)$), e escolha uma densidade condicional tratável $p_t(\mathbf{x} \mid \mathbf{z})$ com velocidade conhecida $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$ satisfazendo $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla\cdot\big(p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\big)$.

<!--en:d5ed02ce-->
- **Proposição (a velocidade marginal é uma média a posteriori):** a mistura $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z}$ satisfaz a equação da continuidade $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ com a **velocidade marginal**:
  $$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\!\left[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \,\middle|\, \mathbf{x}_t = \mathbf{x}\right] = \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,\frac{p_t(\mathbf{x} \mid \mathbf{z})\,q(\mathbf{z})}{p_t(\mathbf{x})}\,d\mathbf{z}$$

<!--en:2b3c177e-->
- **Demonstração em uma linha:** diferenciar sob o sinal de integração fornece $\partial_t p_t(\mathbf{x}) = -\nabla\cdot\int p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z} = -\nabla\cdot\big(p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})\big)$.

<!--en:c630b1e8-->
::: {.slide title="O Teorema do Flow Matching Condicional (CFM)"}

<!--en:43edd1f9-->
[Treinamento Livre de Simulação]{.kicker}

<!--en:4b266ef8-->
Como a velocidade marginal é a média a posteriori $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]$, o lema da regressão iguala os objetivos marginal e condicional a menos de um piso constante $C$:

<!--en:8576d6b7-->
- **Piso de variância de cruzamento $C$:** $C = \mathbb{E}[\operatorname{Var}(\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t)]$ se anula ($C = 0$) se, e somente se, caminhos amostrais distintos nunca se cruzam.

<!--en:09cb8b65-->
::: {.slide title="O Dicionário Escore–Velocidade em Caminhos Gaussianos"}

<!--en:42c84e26-->
[Unificando Difusão e Flow Matching]{.kicker}

<!--en:e794630f-->
Em qualquer caminho gaussiano $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$, o escore $\mathbf{s}$, o ruído $\hat{\boldsymbol{\epsilon}}$, o ponto limpo $\hat{\mathbf{x}}_0$ e a velocidade $\mathbf{u}_t$ são conversões afins uns dos outros:

<!--en:deb85976-->
- **Uma única média a posteriori:** aprender $\mathbf{s}_{\boldsymbol{\theta}}$, $\hat{\boldsymbol{\epsilon}} = -\sigma_t\mathbf{s}$, $\hat{\mathbf{x}}_0 = (\mathbf{x} + \sigma_t^2\mathbf{s})/\alpha_t$ ou $\mathbf{u}_{\boldsymbol{\theta}}$ treina exatamente a mesma esperança condicional subjacente.

<!--en:06c1d693-->
::: {.slide title="Forma Fechada Resolvida: Dois Pontos de Dados em ±2"}

<!--en:9dc306cb-->
[Flow Matching Analítico]{.kicker}

<!--en:fc682c88-->
Tome dois pontos de dados $x_0 \in \{-a, +a\}$ ($a = 2$, probabilidade $\frac{1}{2}$ cada) pareados **independentemente** com ruído $\epsilon \sim \mathcal{N}(0, 1)$ ao longo do caminho retilíneo $x_t = (1 - t)x_0 + t\epsilon$ ($\dot{x}_t = \epsilon - x_0 = \frac{x_t - x_0}{t}$):

<!--en:c37df62b-->
- **Velocidade marginal exata:** pela regra de Bayes, $\mathbb{E}[x_0 \mid x_t = x] = a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)$, resultando em:
  $$u_t(x) = \frac{x - a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)}{t}$$

<!--en:7442a4e5-->
- **Decisão tardia de moda ($t^* = 2\sqrt{2} - 2 \approx 0.83$):** a inclinação na origem é $\partial_x u_t(0) = \frac{1}{t}\big(1 - \frac{(1-t)a^2}{t^2}\big)$. De $t = 1$ até $t^* = 0.83$, $\partial_x u_t(0) > 0$ puxa as partículas *em direção a* $x = 0$; somente abaixo de $t^* = 0.83$ a origem repele as partículas rumo a $\pm 2$.

<!--en:974f7053-->
::: {.slide title="Por Que Um Passo de Euler Colapsa Pares Independentes em 0"}

<!--en:b1785a1c-->
[O Colapso em 1 Passo]{.kicker}

<!--en:a6025d39-->
Em $t = 1$, um sorteio de ruído $\mathbf{x}_1 = \boldsymbol{\epsilon}$ não traz informação alguma sobre seu par de dados sorteado independentemente $\mathbf{x}_0$, de modo que $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_1 = \mathbf{x}] = \mathbb{E}[\mathbf{x}_0]$ e $\mathbf{u}_1(\mathbf{x}) = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$. Um único passo de Euler de tamanho $1$ de $t = 1$ até $t = 0$ leva, portanto, **toda** amostra exatamente para a média dos dados $\mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\mathbf{x}_0] = \mathbf{0}$:

<!--en:ac4adb7a-->
::: {.slide title="Fluxo Retificado: Segmentos Retos que se Cruzam"}

<!--en:3d6d655b-->
[Por Que o Fluxo Marginal se Curva]{.kicker}

<!--en:6b62505a-->
O **fluxo retificado** pareia $\mathbf{x}_0 \sim p_0$ e $\boldsymbol{\epsilon} \sim p_1$ ao longo de segmentos retos de velocidade constante $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$ e treina $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ por mínimos quadrados contra a diferença constante $\boldsymbol{\epsilon} - \mathbf{x}_0$:

<!--en:96f0d904-->
- **Segmentos que se cruzam vs. fluxos de EDO sem cruzamentos:** quando dois segmentos retos $(\mathbf{x}_0, \boldsymbol{\epsilon})$ e $(\mathbf{x}_0', \boldsymbol{\epsilon}')$ se cruzam em $(\mathbf{x}, t)$, eles exigem duas velocidades distintas.

<!--en:fc2ebf4f-->
- **A média causa curvatura:** o campo marginal $\mathbf{u}_t(\mathbf{x})$ calcula a média das velocidades que se cruzam. Como uma EDO lipschitziana tem uma única trajetória por cada ponto, as trajetórias integradas não podem se cruzar: elas **se curvam afastando-se umas das outras** e trocam de pontos finais.

<!--en:3cc041e9-->
::: {.slide title="Benchmark das Duas Luas e Distância de Energia ao Quadrado"}

<!--en:8c0c25b7-->
[Avaliando a Qualidade Amostral 2D]{.kicker}

<!--en:48748b9e-->
Para avaliar o flow matching em $\mathbb{R}^2$, padronizamos $8{,}192$ pontos de treinamento da distribuição das duas luas e medimos a distância distribucional até $2{,}048$ pontos retidos usando a **distância de energia ao quadrado**:

<!--en:4d073528-->
- **Calibração da métrica:** duas amostras independentes de tamanho $2{,}048$ da distribuição verdadeira pontuam a poucos milésimos de zero, enquanto colapsar todas as amostras na média dos dados $\mathbf{0}$ (o que faz 1 passo de Euler do campo independente exato) pontua $\approx 0.9$.

<!--en:40f3d9ed-->
::: {.slide title="Prevendo o Piso da Perda CFM Antes do Treinamento"}

<!--en:59d9b795-->
[O Piso de Variância de Cruzamento]{.kicker}

<!--en:87bead3e-->
Antes de treinar qualquer rede neural, podemos calcular o piso irredutível exato da perda CFM $C = \frac{1}{2}\mathbb{E}_{t, \mathbf{x}_t}\big[\operatorname{Var}(\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_t)\big]$ por coordenada, tomando a média da variância a posteriori de $\mathbf{x}_0$ sobre os $8{,}192$ pontos de treinamento:

<!--en:9116056d-->
- **Quase 70% da variância total do alvo é piso:** como segmentos retos independentes se cruzam intensamente entre as duas luas e $\mathcal{N}(\mathbf{0}, \mathbf{I})$, $C \approx 1.37$ do segundo momento total $2.00$ por coordenada corresponde a discordância irredutível de cruzamentos.

<!--en:c6f89555-->
::: {.slide title="Treinando Fluxo Retificado em Pares Independentes"}

<!--en:7767e746-->
[Atingindo o Patamar de Cruzamento]{.kicker}

<!--en:e8475b34-->
Treinando um MLP `tanh` de 2 camadas ocultas (256 unidades por camada) com Adam e decaimento cosseno da taxa de aprendizado ao longo de $10{,}000$ minilotes de $2{,}048$ pares independentes $(\mathbf{x}_0, \boldsymbol{\epsilon})$:

<!--en:bb537e50-->
- **Por que uma perda de $1.4$ é um bom ajuste:** pelo teorema do CFM, $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$. A perda final da rede de $\approx 1.40$ fica apenas alguns centésimos acima do piso populacional $C \approx 1.37$, o que significa $\mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) \approx 0.03$ por coordenada.

<!--en:12e273c9-->
::: {.slide title="Qualidade de Amostragem vs. Passos de Euler nas Duas Luas"}

<!--en:86481fc6-->
[Erro de Discretização vs. Erro de Campo]{.kicker}

<!--en:69b78d3c-->
Integrando o campo de velocidades treinado $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ em tempo reverso de $t = 1$ até $t = 0$ sobre $2{,}048$ pontos de ruído com $K \in \{1, 2, 4, 8, 16, 32, 64\}$ passos de Euler:

<!--en:8d70307b-->
- **Colapso em 1 passo ($K = 1$, $\mathcal{E}^2 \approx 0.7$):** reflete o colapso teórico rumo à média dos dados $\mathbf{0}$.

<!--en:03452278-->
- **Penalidade de curvatura ($K = 16\text{–}32$, $\mathcal{E}^2 \le 0.01$):** acompanhar as trajetórias curvas induzidas pelo pareamento independente exige 16–32 avaliações da rede por amostra.

<!--en:eccfed89-->
::: {.slide title="Visualizando 1, 2, 8 e 32 Passos de Euler nas Duas Luas"}

<!--en:f84d987b-->
[Erro do Solucionador vs. Erro da Rede]{.kicker}

<!--en:8bc0d1c0-->
Traçar as nuvens de pontos geradas para diferentes números de passos separa o erro de discretização do solucionador do erro de aproximação da rede:

<!--en:370ccd58-->
Aumentar o número de passos de $K = 1$ para $K = 8$ desdobra a mancha central em dois crescentes, e $K = 32$ limpa quase todos os pontos espalhados entre eles (eliminando o erro de truncamento de Euler). Os crescentes ligeiramente mais espessos e os poucos pontos isolados que restam em $K = 32$ não desaparecem com mais passos: eles vêm do excesso de perda de regressão de $\approx 0.03$ acima do piso $C$.

<!--en:bae04127-->
::: {.slide title="Reflow: Endireitando Fluxos por Repareamento pelo Modelo"}

<!--en:8bda1188-->
[Repareamento no Fluxo Retificado]{.kicker}

<!--en:1788e907-->
O **reflow** integra a EDO treinada a partir do ruído $\mathbf{Z}_1 = \mathbf{X}_1 \sim p_1$ até $t = 0$ para obter pares determinísticos $(\mathbf{Z}_0, \mathbf{Z}_1)$ e retreina sobre suas cordas retas:

<!--en:8763b38d-->
- **Preservação das marginais e queda de custo:** aplicar a desigualdade de Jensen no tempo e na distribuição a posteriori $\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]$ garante menor custo convexo de transporte e elimina cruzamentos de segmentos ($C \to 0$).

<!--en:4e998bd2-->
::: {.slide title="Uma Rodada de Reflow Reduz a Perda de 1.4 para Menos de 0.001"}

<!--en:c2b6acda-->
[Eliminando Cruzamentos de Segmentos]{.kicker}

<!--en:2bd0eb15-->
Gerando $8{,}192$ pares acoplados $(\hat{\mathbf{x}}_0(\boldsymbol{\epsilon}), \boldsymbol{\epsilon})$ ao integrar a primeira rede por $32$ passos de Euler e retreinando exatamente a mesma arquitetura sobre esses extremos repareados:

<!--en:2aa9d14e-->
- **O piso de cruzamento desaparece:** como as trajetórias do fluxo determinístico da EDO nunca se cruzam, as cordas retas que ligam $\boldsymbol{\epsilon}$ a $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ quase nunca se cruzam no espaço-tempo, derrubando o piso da perda de treinamento de $1.37$ para menos de $0.001$.

<!--en:9ba6ce66-->
::: {.slide title="Após Uma Rodada de Reflow, 1 Passo Iguala 32 Passos"}

<!--en:b060e29e-->
[Reflow Medido nas Duas Luas]{.kicker}

<!--en:1e5e5c14-->
Comparando as redes original e com reflow em $K \in \{1, 2, 32\}$ passos de Euler e nos custos de deslocamento dos pares:

<!--en:1bb33926-->
- **Aceleração de 32x na inferência:** um **único passo de Euler** da rede com reflow atinge a mesma distância de energia ao quadrado ($\le 0.002$, a resolução da métrica) que $32$ passos do modelo original, enquanto o comprimento quadrático médio dos pares cai cerca de $13\times$ ($\approx 4.0 \to \approx 0.3$, bem abaixo do limite teórico $4.00 - 2.75 = 1.25$).

<!--en:d7a8fb2c-->
::: {.slide title="Medindo a Retidão das Trajetórias pelo Desvio da Corda"}

<!--en:3db9fce9-->
[Endireitamento Geométrico]{.kicker}

<!--en:fb969edc-->
O quanto as trajetórias de $32$ passos da EDO se desviam do segmento de reta (corda) que liga sua origem de ruído $\mathbf{Z}_1$ ao ponto final de dados gerado $\mathbf{Z}_0$?

<!--en:7afeeb92-->
- **Trajetórias cerca de 50x mais retas:** as trajetórias originais se curvam para dentro rumo à origem $\mathbf{0}$ antes de abrir para as luas (desvio médio da corda $0.25$), ao passo que as trajetórias com reflow percorrem linhas quase retas (desvio médio da corda $\approx 0.005$).

<!--en:cd92c348-->
::: {.slide title="Transporte Ótimo, Distância de Wasserstein e Rotações"}

<!--en:a240bc11-->
[Acoplamentos Estáticos vs. Dinâmicos]{.kicker}

<!--en:c50b132c-->
Um **acoplamento** $\pi \in \Pi(p_0, p_1)$ é uma distribuição conjunta com marginais $p_0$ e $p_1$, e a **distância de 2-Wasserstein** ao quadrado é o menor deslocamento quadrático médio entre todos os acoplamentos:

<!--en:af709b4f-->
- **Ordenação monótona em 1D vs. carrossel de um quarto de volta em 2D:** em 1D, preservar a ordem sem cruzamentos basta para a otimalidade ($W_2^2(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)) = m^2 + (s - 1)^2 = 1$ para $m=0, s=2$, contra $5$ para pares independentes).

<!--en:88bed06c-->
- **Por que ausência de cruzamentos não basta em $\mathbb{R}^d$ ($d \ge 2$):** parear $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ com sua rotação de $90^\circ$, $\mathbf{R}\mathbf{x}_0$, gera segmentos retos $((1-t)\mathbf{I} + t\mathbf{R})\mathbf{x}_0$ que **nunca se cruzam** ($C = 0$, um ponto fixo do reflow), mas custam $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$ quando $W_2^2 = 0$. Pelo **teorema de Brenier**, um mapa ótimo deve ser o gradiente de uma função convexa $\nabla\psi$ (jacobiana simétrica), enquanto $\mathbf{R} \ne \mathbf{R}^\top$ possui rotacional.

<!--en:95acb3f1-->
::: {.slide title="Teorema: Transporte Ótimo Dinâmico (Benamou–Brenier)"}

<!--en:1cd6fdda-->
[Limite Inferior da Energia Cinética]{.kicker}

<!--en:c914b350-->
Como a distância estática de Wasserstein $W_2^2(p_0, p_1)$ se relaciona com os campos contínuos de velocidade $\mathbf{u}_t(\mathbf{x})$ aprendidos pelo flow matching?

<!--en:d9071ba9-->
**Teorema (Benamou–Brenier, 2000):** entre todos os pares admissíveis $(p_t, \mathbf{u}_t)$ que resolvem a equação da continuidade $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ de $p_0$ até $p_1$, a menor **energia cinética** é igual a $W_2^2(p_0, p_1)$:
$$W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \int_{\mathbb{R}^d} \|\mathbf{u}_t(\mathbf{x})\|^2\,p_t(\mathbf{x})\,d\mathbf{x}\,dt$$
e é atingida movendo-se cada par $(\mathbf{x}_0, \mathbf{x}_1)$ do acoplamento ótimo de Brenier $\pi^\star$ em linha reta com velocidade constante ($C = 0$, exato em $1$ passo de Euler).

<!--en:687e3afa-->
::: {.slide title="Ordem do Solucionador vs. Grade Temporal sob Mesmo Orçamento"}

<!--en:f1752f58-->
[Euler vs. Heun na EDO de Fluxo]{.kicker}

<!--en:79c06b55-->
Ao amostrar de uma EDO curva de fluxo de probabilidade com orçamento apertado de $10$ a $80$ avaliações da função (NFE), o método de **Heun** de 2ª ordem ($2$ NFE/passo) supera sempre o de **Euler** de 1ª ordem ($1$ NFE/passo)?

<!--en:14aecf94-->
- **Sensibilidade à grade:** em uma **grade uniforme**, Euler supera Heun em 10 e 20 NFE. Em uma **grade quadrática** $t_k = (1 - k/K)^2$ adensada perto da extremidade dos dados $t = 0$, Heun vence em todos os orçamentos e reduz o erro em 10 NFE para cerca de $0.034$.

<!--en:773d83c4-->
::: {.slide title="Por Que Euler Lidera em Grades Uniformes: Cancelamento de Erros" layout="tall-output"}

<!--en:d30a4c4f-->
[Diagnosticando Erros de Passo]{.kicker}

<!--en:e721b421-->
Decompor o erro final em contribuições de passo com sinal $c_k$ propagadas até $t = 0$ mostra como o posicionamento da grade interage com a ordem do solucionador:

<!--en:550e3d76-->
- **A maior parte do movimento ocorre no fim:** as trajetórias percorrem $>90\%$ de seu comprimento abaixo de $t = 0.5$; perto de $t = 1$, a lei é quase $\mathcal{N}(0, 1)$, de modo que passos uniformes gastam metade do orçamento de NFE acima de $t = 0.5$ em $<10\%$ do percurso.

<!--en:264a8207-->
- **Cancelamento acidental de sinais:** os erros absolutos de passo de Euler $\sum_k |c_k|$ são cerca de $2\times$ os de Heun ou maiores em ambas as grades, mas sinais opostos cancelam $88\%$ na grade uniforme (fração sobrevivente $0.12$). Adensar passos perto de $t = 0$ permite que a precisão $O(h^2)$ de Heun predomine.

<!--en:774f5804-->
::: {.slide title="Teste de Conceitos: Flow Matching, Reflow e Transporte"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:250ced7e-->
Teste sua compreensão sobre flow matching condicional, reflow e transporte ótimo:

<!--en:20923ef6-->
1. **Um passo de Euler sob pareamento independente:** para um conjunto de dados em $\mathbb{R}^d$ com média $\boldsymbol{\mu} = (3, -1)$ pareado independentemente com $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ ao longo de $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$, para onde um único passo de Euler de $t = 1$ até $t = 0$ com a velocidade marginal exata $\mathbf{u}_1(\mathbf{x})$ envia todo ponto de ruído?

<!--en:10a07107-->
2. **Otimalidade do reflow em 1D:** para dados 1D $p_0$ e ruído gaussiano $p_1$, por que **uma única** rodada de reflow exato atinge sempre o acoplamento exato de transporte ótimo em $W_2$ com piso de perda $C = 0$?

<!--en:57f423aa-->
3. **Pontos fixos 2D do reflow:** dê um exemplo de acoplamento 2D entre $p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ e $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ cujos segmentos retos nunca se cruzam ($C = 0$, de modo que o reflow não o altera), embora seu custo de transporte seja estritamente maior que $W_2^2(p_0, p_1) = 0$.

<!--en:fa6dac62-->
::: {.slide title="Teste de Conceitos: Flow Matching, Reflow e Transporte (cont.)"}

<!--en:26a317d8-2-->
[Teste de Conceitos]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:0c1d6ab0-->
1. Em $t = 1$, $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0] = \mathbf{x} - \boldsymbol{\mu}$. Um passo de Euler $\mathbf{x} - 1 \cdot \mathbf{u}_1(\mathbf{x}) = \boldsymbol{\mu} = (3, -1)$ colapsa todos os pontos na média dos dados.

<!--en:daf4f6b1-->
2. Em 1D, as trajetórias de uma EDO lipschitziana não podem se cruzar, de modo que o mapa de fluxo $\Phi_{1 \to 0}$ é estritamente crescente (monótono). Em 1D, o único mapa monótono é o acoplamento por ordenação de quantis, que é o gradiente de uma função convexa e minimiza todo custo convexo de transporte ($W_2^2$).

<!--en:652cb388-->
3. O pareamento por rotação de $90^\circ$, $\mathbf{x}_1 = \mathbf{R}\mathbf{x}_0$ com $\mathbf{R} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$: a matriz $(1-t)\mathbf{I} + t\mathbf{R}$ é invertível para todo $t \in [0, 1]$ (autovalores $(1-t) \pm \mathrm{i}t \ne 0$), de modo que os segmentos nunca se cruzam ($C = 0$), mas $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4 > W_2^2 = 0$.

<!--en:12176db9-->
::: {.slide title="Resumo: Flow Matching, Reflow e Transporte Ótimo"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:f500b488-->
| Conceito / teorema | Forma matemática | Papel em modelagem generativa e sistemas |

<!--en:2afa6355-->
| **Velocidade marginal** | $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}\big]$ | Média a posteriori das velocidades por amostra que satisfaz $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ |

<!--en:8fcff639-->
| **Teorema do CFM** | $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$ | Treina $\mathbf{u}_{\boldsymbol{\theta}}$ por mínimos quadrados sem simulação; o piso $C$ mede cruzamentos de caminhos |

<!--en:dc2082bc-->
| **Identidade escore–velocidade** | $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\mathbf{x} - (\sigma_t\dot{\sigma}_t - \sigma_t^2\frac{\dot{\alpha}_t}{\alpha_t})\nabla\log p_t$ | Converte qualquer preditor de ruído/escore de difusão em uma velocidade de fluxo sem retreinamento |

<!--en:249131f9-->
| **Fluxo retificado e reflow** | $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$, reparear $(\mathbf{Z}_0, \mathbf{Z}_1)$ | Elimina cruzamentos ($C \to 0$), reduz o custo $\mathbb{E}\,c(\mathbf{Z}_1 - \mathbf{Z}_0)$ e viabiliza geração em 1 passo de Euler |

<!--en:75e8328f-->
| **Teorema de Benamou–Brenier** | $W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \mathbb{E}_{p_t}\|\mathbf{u}_t\|^2\,dt$ | A energia cinética mínima vale $W_2^2$, atingida por mapas de Brenier retilíneos com velocidade constante |
