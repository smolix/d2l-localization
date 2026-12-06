<!--en:db139de8-->
# Score Matching e Modelos de Difusão

<!--en:9cebfb25-->
Sabemos como transformar ruído gaussiano em dados: basta integrar a EDE em tempo reverso ou a EDO de fluxo de probabilidade. Ambas pedem uma única coisa em troca: o escore $\nabla\log p_t$ dos dados com ruído em cada ponto que visitam. Para a mistura de duas modas da seção anterior, uma fórmula o fornecia. Imagens vêm com amostras e nenhuma fórmula. Aqui, as amostras são 4096 sorteios daquela mistura, fazendo o papel de um conjunto de treinamento de imagens. Precisamos aprender um campo que não conseguimos avaliar nem sequer em um único ponto.

<!--en:fe14b46a-->
Ajustar uma densidade por máxima verossimilhança e diferenciá-la não ajuda, porque uma densidade flexível, a exponencial da saída de uma rede, exige uma constante normalizadora, uma integral sobre todo o espaço. Aapo Hyvärinen observou em 2005 que o escore não precisa de normalizador e que uma integração por partes remove do objetivo o escore desconhecido dos dados :cite:`Hyvarinen.2005`. Pascal Vincent notou algo ainda mais simples :cite:`Vincent.2011`. O escore dos dados com ruído é a média, sobre os pontos limpos que poderiam ter produzido um ponto ruidoso, da direção de volta ao ponto limpo. Essa direção é conhecida para cada par de treinamento, de modo que mínimos quadrados ordinários aprendem o escore apenas a partir de amostras.

<!--en:70b63969-->
Modelos de difusão são treinados dessa maneira: sua perda padrão, “preveja o ruído que você adicionou”, é essa regressão com uma ponderação específica. Seus dois amostradores mais conhecidos, DDPM e DDIM, tampouco trazem novas equações: cada um discretiza uma equação que já temos. Uma gaussiana unidimensional transforma cada afirmação em um número que podemos conferir à mão antes que a mistura a ponha à prova.

<!--en:685ac24e-->
Nenhuma rede é treinada nesta seção. Aprendemos o escore em um único nível de ruído por mínimos quadrados, com um modelo pequeno o suficiente para ser resolvido de forma exata. Os amostradores são então analisados usando o escore exato da mistura, de modo que cada erro que medimos seja próprio do amostrador: primeiro em um único nível de ruído, o que se revela insuficiente, e depois em todos os níveis simultaneamente. Uma única vez, perto do final, um amostrador é executado com escores ajustados por mínimos quadrados em todos os níveis. Redes e seus erros são assunto do :numref:`chap_diffusion`, que se apoia em três resultados daqui: o teorema de Vincent, a identificação do DDPM com a EDE preservadora de variância da :numref:`sec_mdl-sdes` e a do DDIM com o método de Euler. A demonstração da identidade de Hyvärinen e a subseção sobre orientação podem ser puladas em uma primeira leitura.

<!--en:10879995-->
## Aprendendo o Escore

<!--en:dfd823bd-->
Queremos um campo vetorial $\mathbf{s}_{\boldsymbol{\theta}}$, na prática uma rede com $d$ entradas e $d$ saídas, que aproxime o escore dos dados, e só podemos sortear amostras. A primeira tarefa é obter um objetivo que compare o modelo com o campo verdadeiro e que possamos avaliar a partir de amostras.

<!--en:b73880d9-->
### Um Objetivo sem Normalizador

<!--en:401c0cfd-->
Uma rede neural define uma densidade da forma mais flexível por meio de uma energia: um *modelo baseado em energia* é $p_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}/Z_{\boldsymbol{\theta}}$, com uma rede $E_{\boldsymbol{\theta}}$ e o normalizador $Z_{\boldsymbol{\theta}} = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\, d\mathbf{x}$ :cite:`LeCun.Chopra.Hadsell.ea.2006`. A máxima verossimilhança exige $\nabla_{\boldsymbol{\theta}} \log Z_{\boldsymbol{\theta}}$, uma integral $d$-dimensional que muda a cada atualização de $\boldsymbol{\theta}$. O escore em $\mathbf{x}$ não o enxerga: $Z_{\boldsymbol{\theta}}$ é constante em $\mathbf{x}$, logo $\nabla_{\mathbf{x}} \log p_{\boldsymbol{\theta}} = -\nabla_{\mathbf{x}} E_{\boldsymbol{\theta}}$.

<!--en:f0c1265e-->
Por isso, comparamos campos em vez de densidades. Sendo $\nabla\log p$ o escore dos dados, o objetivo de **score matching explícito** é a distância quadrática média entre os dois campos, ponderada por onde estão os dados:

<!--en:04c6cab0-->
Ele vale zero exatamente quando o campo do modelo coincide com o escore dos dados onde quer que os dados tenham massa. Quando $\mathbf{s}_{\boldsymbol{\theta}}$ é o escore de uma densidade $q$, trata-se da divergência de Fisher da :numref:`sec_mdl-fisher-divergence`, que também discute o que tal divergência consegue e não consegue enxergar. Aqui $\mathbf{s}_{\boldsymbol{\theta}}$ pode ser qualquer campo vetorial, pois uma rede com $d$ saídas não precisa ser o gradiente de coisa alguma. O objetivo removeu o normalizador, mas ainda contém $\nabla \log p$, justamente o campo que não conhecemos. A integração por partes de Hyvärinen o remove.

<!--en:8cf629a0-->
**Proposição (identidade de Hyvärinen).** *Sejam $p$ uma densidade positiva suave e $\mathbf{s}_{\boldsymbol{\theta}}$ um campo vetorial suave, com $p(\mathbf{x})\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \to \mathbf{0}$ quando $\|\mathbf{x}\| \to \infty$ e todas as esperanças abaixo finitas. Então*

<!--en:65751b4b-->
*em que $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \sum_i \partial s_i / \partial x_i$ é a divergência e $C = \tfrac12\mathbb{E}_p\|\nabla\log p\|^2$ não depende de $\boldsymbol{\theta}$.*

<!--en:cf5f4716-->
**Demonstração.** Expanda o quadrado na :eqref:`eq_mdl-esm-objective`. O termo $\tfrac12 \mathbb{E}\|\nabla \log p\|^2$ é a constante $C$, o termo $\tfrac12 \mathbb{E}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ reaparece inalterado na :eqref:`eq_mdl-hyvarinen`, e resta transformar o termo cruzado. Em uma dimensão,

<!--en:e5c63501-->
e integrar por partes com o termo de fronteira $\left[ s_{\boldsymbol{\theta}} \, p \right]_{-\infty}^{\infty} = 0$ deixa $+\int s_{\boldsymbol{\theta}}'(x)\, p(x)\, dx = \mathbb{E}_p[s_{\boldsymbol{\theta}}']$. Esta é a identidade de Stein $\mathbb{E}_p[s_{\boldsymbol{\theta}}' + s_{\boldsymbol{\theta}}\, (\log p)'] = 0$ da :numref:`sec_mdl-stein-discrepancy`: a derivada passou da densidade desconhecida para o modelo. Em $d$ dimensões, aplique o mesmo passo a cada coordenada $i$, com $s_i$ no lugar de $s_{\boldsymbol{\theta}}$ e $\partial_i p$ no lugar de $p'$, integrando primeiro em $x_i$; o teorema de Fubini permite isso sob a integrabilidade enunciada. Somado sobre $i$, o termo cruzado torna-se $\mathbb{E}_p[\sum_i \partial_i s_i] = \mathbb{E}_p[\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}]$. $\blacksquare$

<!--en:72ae5495-->
Cada termo à direita da :eqref:`eq_mdl-hyvarinen` é uma esperança sob $p$ de algo que sabemos avaliar para um dado modelo, de modo que uma média amostral o estima, sem $Z_{\boldsymbol{\theta}}$ e sem $\nabla \log p$. O lado direito é chamado de **score matching implícito**.

<!--en:2ca6f65d-->
Uma gaussiana mostra que a identidade funciona. Sejam os dados $x \sim \mathcal{N}(0, v)$, cujo escore é $-x/v$, e tomemos o modelo de um parâmetro $s_w(x) = -x/w$. Então $\tfrac12 s_w^2 + s_w' = x^2/(2w^2) - 1/w$, de modo que o objetivo implícito é $J(w) = v/(2w^2) - 1/w$. Sua derivada $-v/w^3 + 1/w^2$ se anula em $w = v$: o objetivo jamais viu o escore dos dados e ainda assim devolve a variância. A constante também concorda. No mínimo, $J(v) = -1/(2v)$ e $C = \tfrac12\mathbb{E}[x^2/v^2] = 1/(2v)$, logo o objetivo explícito vale $J(v) + C = 0$ ali, como deve ser quando o modelo coincide com os dados.

<!--en:6d182166-->
Na prática, a esperança é uma média amostral. Substituamos $v$ em $J$ pela média de $x^2$ em 10 000 sorteios de $\mathcal{N}(0, 2)$ e minimizemos sobre uma grade de valores de $w$. O minimizador passa a ser essa média amostral, cujo erro padrão é $v\sqrt{2/10^4} \approx 0.03$, portanto devemos observar $2$ com variação de alguns centésimos.

<!--en:cad539c3-->
E é o que observamos. Os dois termos da :eqref:`eq_mdl-hyvarinen` puxam em sentidos opostos, e a gaussiana mostra como. O termo de divergência $-1/w$ recompensa um campo que aponta para dentro nas amostras, um sumidouro onde os dados estão, e o recompensa tanto mais quanto mais íngreme for o sumidouro. A norma quadrática $x^2/(2w^2)$ impede que o campo cresça sem limite. O equilíbrio fica exatamente na variância verdadeira.

<!--en:5c2dacbc-->
O score matching implícito tem duas limitações. A demonstração precisa que o termo de fronteira se anule. Para dados em um intervalo limitado isso não ocorre, e o objetivo implícito escolhe então o campo errado. A segunda limitação é o custo. A divergência é o traço da jacobiana, $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}\, (\partial \mathbf{s}_{\boldsymbol{\theta}} / \partial \mathbf{x})$. Calculá-la de forma exata exige uma passagem em modo reverso por linha da jacobiana, $d$ passagens ao todo, e $d$ está na casa dos milhões para imagens. O estimador de Hutchinson (:numref:`sec_mdl-continuous-normalizing-flows`) substitui o traço por um produto vetor–jacobiana por direção aleatória, mas acrescenta variância. O score matching por remoção de ruído evita o traço por completo.

<!--en:18db6ce8-->
### Score Matching por Remoção de Ruído

<!--en:79f92d90-->
Queremos um objetivo sem o traço e queremos o escore onde um amostrador vai precisar dele, o que inclui pontos próximos aos dados, mas fora deles. Aproximar o escore de dados *com ruído* atende aos dois requisitos. Perturbe cada amostra com ruído gaussiano de escala $\sigma$:

<!--en:8659b431-->
A marginal com ruído $p_\sigma(\tilde{\mathbf{x}}) = \int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})\, p(\mathbf{x})\, d\mathbf{x}$ é a densidade dos dados borrada por uma gaussiana, e aproxima-se de $p$ à medida que $\sigma$ diminui. Seu escore é tão desconhecido quanto o escore dos dados. O escore da *condicional*, contudo, decorre imediatamente do logaritmo de uma densidade gaussiana:

<!--en:03b7c231-->
Esse vetor aponta da observação ruidosa de volta para a amostra limpa que a gerou, e nós o conhecemos para cada par que geramos. O **score matching por remoção de ruído** (DSM) usa-o como alvo de regressão:

<!--en:dbdca5c0-->
A perda pede que a rede preveja, apenas a partir do ponto ruidoso, a direção de volta a um ponto limpo que ela não pode ver. O alvo depende do ponto limpo, enquanto o escore que desejamos depende apenas do ponto ruidoso. Os mínimos quadrados conectam os dois, porque ajustam a média condicional do alvo. O lema a seguir enuncia esse fato. Ele é elementar, e tanto esta seção quanto a próxima apoiam-se nele; a próxima aplica-o a uma velocidade.

<!--en:fa16efec-->
**Lema (regressão para a média condicional).** *Sejam $(X, Y)$ conjuntamente distribuídas com $\mathbb{E}\|Y\|^2 < \infty$, e seja $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$. Então, para toda função mensurável $\mathbf{v}$ com $\mathbb{E}\|\mathbf{v}(X)\|^2 < \infty$,*

<!--en:ce9cbddd-->
*O segundo termo não envolve $\mathbf{v}$: minimizar uma perda de mínimos quadrados contra o alvo ruidoso $Y$ é o mesmo problema que minimizá-la contra a média condicional $\mathbf{m}(X)$, a menos de uma constante aditiva.*

<!--en:5886cf1f-->
**Demonstração.** Insira $\pm\mathbf{m}(X)$ e expanda. O termo cruzado é $2\, \mathbb{E}\left[ (\mathbf{v}(X) - \mathbf{m}(X))^\top (\mathbf{m}(X) - Y) \right]$. Pela propriedade da torre $\mathbb{E}[Z] = \mathbb{E}[\mathbb{E}[Z \mid X]]$ (:numref:`sec_mdl-joint-distributions`), podemos primeiro calcular a média sobre $Y$ mantendo $X$ fixo, e $\mathbb{E}[\mathbf{m}(X) - Y \mid X] = \mathbf{0}$ faz o termo cruzado se anular. $\blacksquare$

<!--en:78250d33-->
**Proposição (teorema de Vincent).** *Seja o kernel de adição de ruído $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$ diferenciável em $\tilde{\mathbf{x}}$, sendo o gradiente e a integral sobre $\mathbf{x}$ intercambiáveis (ambas as condições valem para o kernel gaussiano), e suponha que o alvo do DSM e $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})$ tenham segundos momentos finitos. Então*

<!--en:b4fc0540-->
*com $C$ independente de $\boldsymbol{\theta}$. O lado direito é o objetivo explícito da :eqref:`eq_mdl-esm-objective` para $p_\sigma$, de modo que o score matching por remoção de ruído e o score matching explícito nos dados com ruído têm os mesmos minimizadores e os mesmos gradientes.*

<!--en:14934b7c-->
**Demonstração.** Aplique o lema com $X = \tilde{\mathbf{x}}$ e $Y = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})$. Resta identificar a média condicional de $Y$, e essa identificação é o conteúdo do teorema: *o escore marginal é a média a posteriori dos escores condicionais*. Escrevendo a distribuição a posteriori $p(\mathbf{x} \mid \tilde{\mathbf{x}})$ pela regra de Bayes e trocando a ordem entre gradiente e integral,

<!--en:54573144-->
A demonstração não usou nenhuma propriedade da gaussiana além da diferenciabilidade, nem da distribuição dos dados: para um conjunto de treinamento finito, a integral é uma soma, e o teorema devolve o escore do conjunto de treinamento borrado. Isso traz uma consequência importante. Uma rede que atingisse o mínimo em todos os níveis de ruído, junto com um amostrador que seguisse seu escore sem erro, devolveria os pontos de treinamento e nada além deles (o Exercício :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` toma o limite $\sigma\to0$). Um modelo que produz novas amostras deve-as, portanto, a uma regressão que para aquém de seu mínimo, e não ao objetivo em si; a :numref:`sec_diffusion-further-reading` reúne o que se sabe sobre quando isso ocorre. Escolhe-se o ruído gaussiano porque seu escore condicional na :eqref:`eq_mdl-dsm-target` é o próprio ruído multiplicado por $-1/\sigma$. Prever o escore e prever o ruído $\boldsymbol{\epsilon}$ são, portanto, a mesma tarefa, e uma rede $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ que prevê o ruído define o modelo de escore $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma$. Essa forma de *previsão de ruído* é a utilizada pelos modelos de difusão.

<!--en:ada92ade-->
**Exemplo: a gaussiana.** Sejam novamente os dados $x \sim \mathcal{N}(0, v)$, com ruído de nível $\sigma$. A marginal com ruído é $p_\sigma = \mathcal{N}(0, v + \sigma^2)$, com escore $-\tilde x/(v + \sigma^2)$. A regra de Bayes para duas gaussianas fornece a distribuição a posteriori do ponto limpo,

<!--en:c8653e1f-->
uma contração do ponto ruidoso em direção à média dos dados, com dispersão que não depende de $\tilde x$. Cada afirmação desta subseção vira uma fórmula. A média condicional do alvo $Y = (x - \tilde x)/\sigma^2$ é $\big(\tfrac{v}{v + \sigma^2} - 1\big)\tilde x/\sigma^2 = -\tilde x/(v + \sigma^2)$, o escore marginal, como afirma o teorema de Vincent. O menor erro quadrático médio possível, o segundo termo da :eqref:`eq_mdl-regression-lemma`, é a variância a posteriori do alvo, $\textrm{Var}(x \mid \tilde x)/\sigma^4 = \tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$. Com $v = 1$ e $\sigma = 0.5$, o piso é $4 - 0.8 = 3.2$, e a média a posteriori do ponto limpo é $0.8\,\tilde x$. Uma simulação de Monte Carlo com 100 000 pares confere ambos os números.

<!--en:684af425-->
A melhor função de regressão tem erro quadrático médio $3.2$ nos alvos, e não $0$, porque muitos pontos limpos explicam um único ponto ruidoso e a regressão só pode devolver a média deles. Aqui, uma perda de $3.2$ representa um ajuste perfeito, e uma perda igual a zero é impossível. A inclinação $0.80$ é o fator de contração $v/(v+\sigma^2)$. Nenhuma dessas observações é exclusiva da gaussiana.

<!--en:5d6882e7-->
Essa inclinação é um caso particular da *fórmula de Tweedie*, publicada por Robbins e atribuída a Tweedie :cite:`Robbins.1956,Efron.2011`. Rearranjar a identidade de Vincent $\mathbb{E}[(\mathbf{x} - \tilde{\mathbf{x}})/\sigma^2 \mid \tilde{\mathbf{x}}] = \nabla \log p_\sigma(\tilde{\mathbf{x}})$ fornece

<!--en:38b03cfb-->
O melhor removedor de ruído sob erro quadrático move o ponto ruidoso um passo de tamanho $\sigma^2$ na direção do escore dos dados com ruído (:numref:`fig_mdl-dyn-tweedie`). Para a gaussiana, isso resulta em $\tilde x - \sigma^2 \tilde x/(v + \sigma^2) = 0.8\,\tilde x$, exatamente a inclinação que acabamos de medir.

<!--en:6628d1c0-->
![A fórmula de Tweedie para a mistura $\tfrac12\mathcal{N}(-2, 0.5^2) + \tfrac12\mathcal{N}(2, 0.5^2)$ com ruído $\sigma = 0.5$. Uma observação ruidosa $\tilde{x}$ cai no vale de baixa densidade da densidade com ruído $p_\sigma$. A distribuição a posteriori do ponto limpo é bimodal, porém assimétrica, e o passo $\tilde{x} + \sigma^2 \nabla \log p_\sigma(\tilde{x})$ aterrissa em sua média $\hat{x}_0 = \mathbb{E}[x \mid \tilde{x}]$, o removedor de ruído ótimo.](../img/mdl-dyn-tweedie.svg)

<!--en:d81e5331-->
O piso também é geral. No ótimo, o erro quadrático médio $2J_{\mathrm{DSM}}$ é igual a $\mathbb{E}\|Y - \mathbf{m}(X)\|^2$, a variância a posteriori média do alvo e o *risco de Bayes* da regressão. Para calculá-lo, aplique o lema da :eqref:`eq_mdl-regression-lemma` ao campo $\mathbf{v} = \mathbf{0}$, o que fornece $\mathbb{E}\|Y\|^2 = \mathbb{E}\|\mathbf{m}(X)\|^2 + \mathbb{E}\|Y - \mathbf{m}(X)\|^2$. O alvo $Y = -\boldsymbol{\epsilon}/\sigma$ tem $\mathbb{E}\|Y\|^2 = d/\sigma^2$ em $d$ dimensões, e sua média condicional é o escore, logo

<!--en:999664a0-->
Para a gaussiana, isso volta a ser $\tfrac{1}{\sigma^2} - \tfrac{1}{v + \sigma^2}$. Uma perda observada contém também o erro do próprio ajuste, portanto deve ser comparada com esse piso, e não com zero.

<!--en:1cb8de53-->
O piso também revela o que dá errado em um nível de ruído muito pequeno. Para dados com densidade suave, ele cresce como $d/\sigma^2$ quando $\sigma \to 0$. O alvo $-\boldsymbol{\epsilon}/\sigma$ torna-se grande, enquanto o escore dado por sua média mantém quadrado médio finito. Um único nível de ruído pequeno produz, portanto, uma regressão mal condicionada, cujos alvos são majoritariamente ruído.

<!--en:69becc2c-->
A fórmula de Tweedie diz para onde o melhor removedor de ruído envia um ponto ruidoso. Diferenciá-la mais uma vez diz quão rápido essa resposta muda com o ponto ruidoso, e isso acaba limitando quão acentuadamente uma densidade com ruído pode se curvar. Precisaremos dessa cota apenas uma vez, na última subseção, na qual um amostrador é orientado em direção a uma classe, mas a demonstração leva poucas linhas aqui, enquanto a distribuição a posteriori está diante de nós.

<!--en:42709db5-->
**Proposição (curvatura de uma densidade com ruído).** *Para qualquer distribuição de dados e qualquer $\sigma > 0$,*

<!--en:586cf582-->
*de modo que nenhum autovalor de $-\nabla^2 \log p_\sigma$ excede $1/\sigma^2$.*

<!--en:17714a0d-->
**Demonstração.** Pela fórmula de Tweedie na :eqref:`eq_mdl-tweedie`, $\nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] - \tilde{\mathbf{x}})/\sigma^2$, de modo que resta diferenciar a média a posteriori $\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \int \mathbf{x}\, p(\mathbf{x} \mid \tilde{\mathbf{x}})\, d\mathbf{x}$. A distribuição a posteriori depende de $\tilde{\mathbf{x}}$ pela regra de Bayes, que fornece $\nabla_{\tilde{\mathbf{x}}} \log p(\mathbf{x} \mid \tilde{\mathbf{x}}) = \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) - \nabla \log p_\sigma(\tilde{\mathbf{x}}) = (\mathbf{x} - \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}])/\sigma^2$. Diferenciando sob o sinal de integral com $\nabla p = p\, \nabla \log p$, a jacobiana da média a posteriori é

<!--en:f434c58a-->
Subtrair a jacobiana $\mathbf{I}$ de $\tilde{\mathbf{x}}$ e dividir por $\sigma^2$ fornece a :eqref:`eq_mdl-noised-curvature`. Uma covariância é semidefinida positiva, o que garante a cota. $\blacksquare$

<!--en:345fc9f6-->
Uma densidade com ruído não pode curvar-se mais acentuadamente do que seu próprio ruído: nenhum de seus picos é mais estreito do que a gaussiana que a borrou. Para dados gaussianos, o lado direito da :eqref:`eq_mdl-noised-curvature` é $-\tfrac{1}{\sigma^2} + \tfrac{v}{\sigma^2 (v + \sigma^2)} = -\tfrac{1}{v + \sigma^2}$, a curvatura de $\log \mathcal{N}(0, v + \sigma^2)$, como deveria ser.

<!--en:e4407508-->
### Um Escore por Mínimos Quadrados em Uma Dimensão

<!--en:a1aa3900-->
A gaussiana tem um escore linear, que um modelo de um parâmetro consegue representar. Será que mínimos quadrados em pares ruidosos também recuperam um escore curvo? Os dados são a mistura da seção anterior, $p = \tfrac12 \mathcal{N}(-2, 0.5^2) + \tfrac12 \mathcal{N}(2, 0.5^2)$, com ruído $\sigma = 0.5$. Adicionar ruído soma $\sigma^2$ à variância de cada componente, de modo que $p_\sigma$ é novamente uma mistura, com variância por componente $0.25 + 0.25 = 0.5$. Como deduzido na :numref:`sec_mdl-score-function`, uma mistura simétrica com médias $\pm\mu$ e variância comum $v$ por componente tem escore $(\mu \tanh(\mu x/v) - x)/v$. Com $\mu = 2$ e $v = 0.5$, a curva-alvo é

<!--en:048cd611-->
Perto de cada moda, ela fica próxima de $-(\tilde x \mp 2)/0.5$, o escore linear de uma única componente. Entre as modas, ela sobe de cerca de $-2.9$ em $\tilde x = -0.45$ até $+2.9$ em $\tilde x = 0.45$, empurrando os pontos para fora do vale.

<!--en:9499493c-->
O modelo não é uma rede. É uma combinação linear de 17 atributos fixos: dezesseis pulsos gaussianos de largura $0.6$ centrados em $[-4.5, 4.5]$ mais a identidade $x$. Escolhemos esse modelo porque ajustar a perda do DSM da :eqref:`eq_mdl-dsm-loss` reduz-se então a mínimos quadrados ordinários nos pares $(\tilde x, -\epsilon/\sigma)$, que `np.linalg.lstsq` resolve de forma exata: qualquer discrepância entre o ajuste e o escore é erro amostral, sem nenhum otimizador para culpar. Sortear ruído não custa nada, de modo que cada um dos 4096 pontos limpos recebe ruído quatro vezes. Ajustamos o modelo nesses 16 384 pares, comparamo-lo com o escore analítico e avaliamos ambos bem longe dos dados, em $x = 8$. Os erros quadráticos médios impressos correspondem a $2J_{\mathrm{DSM}}$, a quantidade decomposta pelo lema de regressão.

<!--en:11ca79b0-->
O gráfico mostra tudo o que a regressão enxerga: uma nuvem de alvos $-\epsilon/\sigma$ que se espalha por várias unidades em cada $\tilde x$. Atravessando a nuvem passa sua média condicional, o escore de $p_\sigma$, e o ajuste por mínimos quadrados repousa sobre ela. Os valores impressos seguem o lema de regressão. O piso populacional da :eqref:`eq_mdl-dsm-floor`, aqui $\tfrac{1}{\sigma^2} - \mathbb{E}_{p_\sigma}(\nabla\log p_\sigma)^2$ calculado por quadratura, vale $2.11$. É a dispersão vertical quadrática média da nuvem em torno da curva. Tanto o ajuste quanto o escore exato imprimem um erro quadrático médio a menos de um décimo desse piso, e concordam entre si na casa dos centésimos. Nenhum dos dois precisa cair exatamente em $2.11$, pois cada um é uma média sobre uma única amostra de pares, e tal média oscila de uma amostra para outra. O que separa o ajuste do escore é o *excesso de risco*, o primeiro termo do lema. Ele fica em torno de $0.01$, menos de um por cento do piso.

<!--en:7fab15e8-->
O último número evidencia o limite do método. Nenhum par ruidoso cai além de $|\tilde x| \approx 5$, de modo que em $x = 8$ o ajuste vale aquilo para que a base extrapolar. O valor impresso pode cair perto do valor exato $-12$ ou longe dele, e um único ajuste não nos diz o que esperar. Repitamos, portanto, o experimento vinte vezes, a cada vez com novos dados e novo ruído. Registramos o erro quadrático médio do escore exato, para ver quanto uma amostra o desloca, e o valor ajustado em dois pontos: em $x = 1$, no flanco da moda direita, onde há abundância de pares, e em $x = 8$, onde não há nenhum.

<!--en:b3dc2877-->
Ao longo das vinte realizações, o erro quadrático médio do escore exato apresenta desvio padrão de $0.03$ a $0.05$. Uma única amostra de pares determina, portanto, o piso até a casa de alguns centésimos e não melhor que isso (o Exercício :exref:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor` obtém o mesmo valor a partir de uma única amostra). Em $x = 1$, os vinte ajustes permanecem a cerca de dois décimos do escore exato $+2.0$. Em $x = 8$, espalham-se por dezenas de unidades e assumem ambos os sinais: em alguns sorteios o escore ajustado é positivo e aponta para longe dos dados. A regressão não tem opinião sobre um lugar onde não viu pares e, ainda assim, devolve um número ali. Os mínimos quadrados restringem o ajuste apenas onde caem pares, de modo que um amostrador que começa longe dos dados encontra ali um campo arbitrário.

<!--en:942f660d-->
## Amostrando com um Escore

<!--en:8428f227-->
Os amostradores da seção anterior precisam do escore em todos os níveis de ruído de um processo direto. Com o escore em apenas um nível, ou com o escore exato da própria $p$, ainda podemos sortear amostras por um método que não precisa de nenhum processo direto. Ele leva o nome de Paul Langevin, que em 1908 descreveu uma partícula em um fluido por meio de uma força somada a impulsos aleatórios.

<!--en:9c98222f-->
### Dinâmica de Langevin

<!--en:2f47ba16-->
Imagine uma partícula que deriva ladeira acima na log-densidade enquanto é sacudida por ruído. A deriva puxa-a para regiões de alta densidade, e o ruído impede que ela colapse sobre uma moda. A **dinâmica de Langevin** é a EDE

<!--en:e3ebc585-->
cuja deriva é metade do escore e cujo ruído é um movimento browniano padrão $\mathbf{W}$. A afirmação é que $p$ é sua distribuição estacionária.

<!--en:057214b1-->
Para a gaussiana $p = \mathcal{N}(0, v)$, com escore $-x/v$, já sabemos disso. Nesse caso, a :eqref:`eq_mdl-langevin` escreve-se $dX = -\tfrac{X}{2v}\, dt + dW$, um processo de Ornstein–Uhlenbeck. Um processo OU $dX = -\theta X\, dt + g\, dW$ tem distribuição estacionária $\mathcal{N}(0, g^2/(2\theta))$ (:numref:`sec_mdl-ornstein-uhlenbeck`), e aqui $\theta = 1/(2v)$ e $g = 1$ fornecem a variância $v$. A proposição estende isso a densidades-alvo suaves cujo escore cresce no máximo linearmente.

<!--en:fb9bc8e8-->
**Proposição (estacionariedade).** *Seja $p$ uma densidade positiva suave cujo escore $\nabla \log p$ é localmente lipschitziano e cresce no máximo linearmente, de modo que a :eqref:`eq_mdl-langevin` tenha uma única solução que não explode e sua equação de Fokker–Planck tenha uma única solução para cada densidade inicial. Se $\mathbf{X}_0 \sim p$, então $\mathbf{X}_t \sim p$ para todo $t \ge 0$.*

<!--en:ecb486c2-->
**Demonstração.** Para uma EDE $d\mathbf{X} = \mathbf{b}\, dt + d\mathbf{W}$ com difusão unitária, a densidade $q_t$ de $\mathbf{X}_t$ resolve a equação de Fokker–Planck $\partial_t q = -\nabla \cdot (q\, \mathbf{b}) + \tfrac12 \Delta q$ (:numref:`sec_mdl-fokker-planck`). Substitua $\mathbf{b} = \tfrac12 \nabla \log p$ e $q = p$, e use $p\, \nabla \log p = \nabla p$:

<!--en:dfd7d3d9-->
Assim, $q_t \equiv p$ resolve a equação com densidade inicial $p$. A unicidade transforma “$p$ resolve a equação” em “a distribuição de $\mathbf{X}_t$ é $p$”. $\blacksquare$

<!--en:d1c0df54-->
A deriva transporta massa ladeira acima na log-densidade exatamente à mesma taxa com que o ruído a espalha. A estacionariedade ainda não diz nada sobre uma cadeia iniciada em outro lugar, e um amostrador sempre começa em outro lugar. Para densidades-alvo como as da proposição, suaves e positivas com escore de crescimento no máximo linear, a distribuição de $\mathbf{X}_t$ de fato converge para $p$ a partir de qualquer ponto inicial :cite:`Roberts.Tweedie.1996`. Não demonstraremos esse resultado. Quanto tempo essa convergência leva é outra questão, e o experimento abaixo mede isso.

<!--en:0a7df5c6-->
Para amostrar, discretizamos. O passo de Euler–Maruyama da :eqref:`eq_mdl-langevin` com tamanho de passo $h$ é o **amostrador de Langevin**

<!--en:4f35355f-->
que precisa apenas de um escore $\mathbf{s}$, exato ou aprendido. A cadeia discretizada não herda a estacionariedade exata da EDE. Para a gaussiana, o passo é a recorrência linear $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$, cuja variância estacionária $V$ resolve $V = (1 - \tfrac{h}{2v})^2 V + h$. Logo, $V = v/(1 - h/(4v))$, e o amostrador superestima a variância em cerca de $h/4$ (o Exercício :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` mede esse efeito).

<!--en:eeefe5b4-->
Uma gaussiana tem apenas uma moda, e uma única moda esconde a dificuldade. Demos ao amostrador a mistura assimétrica da :numref:`sec_mdl-time-reversal`, $p = 0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$, e forneçamos o escore exato de $p$, e não um ajuste, para que tudo o que der errado seja culpa do amostrador. Um quinto da massa de $p$ está à direita de zero, e $\mathbb{E}X^2 = 4 + 0.25 = 4.25$ quaisquer que sejam os pesos. Executamos 10 000 cadeias por 2000 passos de tamanho $h = 0.01$, três vezes: a partir de uma distribuição inicial ampla $\mathcal{N}(0, 3^2)$, a partir da média esquerda e a partir da média direita. Antes de ler a saída, tente adivinhar que fração das cadeias da inicialização ampla termina à direita de zero e quantas cadeias iniciadas em uma moda terminam na outra.

<!--en:e796afd2-->
Das 10 000 cadeias iniciadas na moda mais pesada, cerca de uma em duzentas terminou do outro lado. Das iniciadas na moda mais leve, cerca de uma em quarenta ou cinquenta atravessou. No vale, a densidade é minúscula e a deriva aponta de volta para a moda de onde a cadeia veio. Atravessar exige uma sequência rara de impulsos de ruído na mesma direção, e o tempo de espera cresce exponencialmente com a altura da barreira em $-\log p$.

<!--en:32ceb6e2-->
As duas frações diferem, como deveriam. Em equilíbrio, flui tanta massa da esquerda para a direita quanto da direita para a esquerda; logo, a moda leve, com um quarto da massa da moda pesada, precisa ceder suas cadeias com facilidade quatro vezes maior. O amostrador exibe taxas aproximadamente na razão correta, mas elas são pequenas demais. Um sistema de dois estados esquece suas proporções iniciais à taxa dada pela soma de suas duas taxas de transição, e as duas frações impressas somam cerca de $0.03$ por execução. Um erro nas proporções diminui por um fator $e$, portanto, apenas a cada $2{,}000/0.03 \approx 67{,}000$ passos, mais de trinta vezes a duração de nossa execução.

<!--en:e2c48d04-->
Isso muda a maneira como a primeira linha deve ser lida. O segundo momento coincide com $4.25$ dentro de poucos centésimos, o erro amostral de 10 000 cadeias (o viés do passo $h/4 \approx 0.0025$ está muito abaixo disso). Cada cadeia entrou em equilíbrio dentro da moda em que caiu. Mas quase metade das cadeias termina à direita de zero, onde $p$ tem apenas um quinto de sua massa. A inicialização é simétrica, cada cadeia escorrega para a moda situada do seu lado do vale e quase nenhuma sai de lá. As proporções são as da inicialização, não as de $p$ (a :numref:`sec_diffusion-denoising` mede a mesma cegueira com um escore aprendido em três modas).

<!--en:587a7600-->
O tempo de que uma cadeia precisa para esquecer onde começou é seu *tempo de mistura*. A mistura lenta é uma propriedade da própria EDE, de modo que reduzir o passo não a resolve. Um passo menor remove apenas o viés de discretização.

<!--en:9bdd861c-->
### Limites de um Único Nível de Ruído

<!--en:2d4b4db7-->
Um escore em um único nível de ruído falhou agora de três maneiras. Onde não caiu nenhum par ruidoso, o escore aprendido é arbitrário. Mesmo com o escore exato, a dinâmica de Langevin quase nunca atravessa o vale entre as modas. E suas amostras herdam as proporções da inicialização: quase metade da massa em uma moda que detém apenas um quinto. A terceira falha não cabe apenas ao amostrador. Onde uma mistura de modas bem separadas concentra massa, seu escore é quase idêntico ao da moda mais próxima, quaisquer que sejam os pesos (:numref:`sec_mdl-fisher-divergence`): sob baixo ruído, o escore quase não registra as proporções.

<!--en:9685c48e-->
O amostrador reverso da :numref:`sec_mdl-time-reversal` enfrentou a mesma mistura assimétrica partindo de um estado inicial igualmente simétrico e devolveu quatro quintos da massa à esquerda. Ele dispunha daquilo que falta à dinâmica de Langevin: o escore em todos os níveis de ruído. Suas proporções foram decididas em níveis intermediários de ruído, onde as duas componentes ainda se sobrepõem e suas atrações já diferem, de modo que os pesos decidem para onde vai cada partícula.

<!--en:f91203c6-->
Uma sequência decrescente de níveis de ruído resolve as três limitações. Para um $\sigma$ grande, a densidade com ruído não tem vale, e os pares ruidosos cobrem toda a região visitada pelo amostrador. Para a mistura simétrica, $p_\sigma$ tem variância por componente $0.25 + \sigma^2$ e torna-se unimodal assim que o desvio padrão de cada componente atinge a distância $2$ do centro a cada média (Exercício :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging` da seção anterior), isto é, para $\sigma \ge 1.94$. Pesos desiguais fecham o vale ainda antes. À medida que $\sigma$ diminui, os detalhes retornam, e um amostrador que já distribuiu sua massa entre ambas as modas precisa apenas refiná-la.

<!--en:ab960d69-->
A *dinâmica de Langevin recozida* :cite:`song2019generative` executa o amostrador ao longo de uma sequência desse tipo, cada nível com seu próprio escore. O Exercício :exref:`ex_mdl-score-matching-diffusion-flow-annealing` liberta cadeias presas em uma única moda dessa maneira, e a :numref:`sec_diffusion-gaussian-paths` mostra que tal sequência recupera pesos desiguais. Escolher níveis um a um deixa duas questões em aberto: como espaçá-los e como passar de um nível ao seguinte. Um processo direto resolve ambas. Ele fornece um contínuo de níveis de ruído, e seu reverso já é o amostrador.

<!--en:56a53d9a-->
## Escores em Todos os Níveis de Ruído

<!--en:eeb352c8-->
Daqui em diante, o modelo é um único campo $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ que recebe o nível de ruído como segunda entrada e é treinado em todos os níveis simultaneamente, pela perda da próxima subseção. Os amostradores são os dois pelos quais começamos: a EDE em tempo reverso da :numref:`sec_mdl-time-reversal` e a EDO de fluxo de probabilidade da :numref:`sec_mdl-probability-flow-ode`.

<!--en:b561bbb5-->
### Processos Diretos e a Perda Condicionada ao Ruído

<!--en:48334e94-->
O DSM precisa da distribuição condicional do ponto com ruído dado o ponto limpo, e precisa que essa distribuição seja gaussiana para que o alvo seja explícito. Toda EDE cuja deriva é linear em $\mathbf{x}$ e cuja amplitude de ruído independe de $\mathbf{x}$ possui kernels de transição gaussianos, como a :numref:`sec_mdl-ornstein-uhlenbeck` mostrou para o processo OU. Os dois processos diretos padrão da :numref:`sec_mdl-sdes` são desse tipo, e seus kernels podem ser escritos de uma só vez para ambos como

<!--en:6151b804-->
O coeficiente $\alpha_t$ contrai o sinal e $\sigma_t$ escalona o ruído. Os dois processos diferem apenas nesses dois números.

<!--en:b5a1a6b8-->
* A EDE **com explosão de variância (VE)** $d\mathbf{X} = \sqrt{\tfrac{d}{dt}\sigma^2(t)}\; d\mathbf{W}$, com $\sigma^2(t)$ crescente e $\sigma(0) = 0$, adiciona ruído sem encolher os dados: $\alpha_t = 1$ e $\sigma_t = \sigma(t)$. É a versão contínua da sequência de níveis de ruído que a dinâmica de Langevin recozida percorre em sentido decrescente.

<!--en:550938de-->
* A EDE **preservadora de variância (VP)** é um processo de Ornstein–Uhlenbeck com taxa dependente do tempo,

  $$
  d\mathbf{X} = -\tfrac12 \beta(t)\, \mathbf{X}\, dt + \sqrt{\beta(t)}\; d\mathbf{W},
  $$

  com $\alpha_t = e^{-\frac12 \int_0^t \beta(r)\, dr}$ e $\sigma_t^2 = 1 - \alpha_t^2$, de modo que dados com variância unitária mantêm variância unitária em todo $t$ (:numref:`sec_mdl-sdes`).

<!--en:dacf9567-->
O restante da seção trabalha com o processo VP. O processo VE reaparece uma vez, como o sistema de coordenadas no qual o DDIM se revela simples.

<!--en:9328ca53-->
Com um kernel gaussiano em cada $t$, o escore condicional é $-\boldsymbol{\epsilon}/\sigma_t$, e o DSM aplica-se a cada nível. Tomar a média sobre os níveis com um peso $w(t) > 0$ fornece a **perda do DSM condicionado ao ruído**

<!--en:6d73fc52-->
com $t$ sorteado uniformemente no intervalo de treinamento. Cada sorteio de $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ constitui um par de regressão. Essa perda é a que o restante da seção utiliza. A escolha do peso, da qual tratamos agora, é um detalhe em uma primeira leitura.

<!--en:449328d0-->
O peso decide a quais níveis a rede dedica mais atenção, e não o que ela aprende. Para qualquer $w$ positivo, o minimizador populacional é $\mathbf{s}(\cdot, t) = \nabla \log p_t$ em todo $t$, pelo teorema de Vincent aplicado a cada nível, desde que a rede consiga representá-lo. O que o peso altera é o tamanho da contribuição de cada nível. Pela :eqref:`eq_mdl-dsm-floor`, o piso no nível $t$ é $d/\sigma_t^2 - \mathbb{E}\|\nabla \log p_t\|^2$, que cresce como $d/\sigma_t^2$ para $\sigma_t$ pequeno. Uma perda não ponderada é, portanto, dominada pelos seus níveis com menos ruído.

<!--en:6dc1a85b-->
Dois pesos são padrão. O modelo em tempo discreto da próxima subseção usa $w(t) = \sigma_t^2$, que cancela esse crescimento, fazendo com que cada nível contribua com uma perda da mesma ordem.

<!--en:c84501fa-->
A *ponderação de verossimilhança* $w = g^2$, o quadrado do coeficiente de difusão da EDE direta, é o peso sob o qual o erro do escore controla uma verossimilhança. O erro quadrático do escore sob esse peso, integrado sobre os níveis, limita a divergência KL dos dados para o modelo definido pela EDE em tempo reverso, a menos de um termo correspondente à discrepância entre $p_T$ e a gaussiana da qual parte o amostrador (Exercício :exref:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`). A perda que conseguimos calcular contém o piso somado a esse erro e, sob a ponderação de verossimilhança, o piso traz dificuldades. Para o processo VP, $g^2 = \beta$, e o piso ponderado cresce como $d/t$ quando $t \to 0$, de modo que sua integral até $t = 0$ é infinita. Por isso, o treinamento começa em um instante pequeno $\varepsilon > 0$ (Exercício :exref:`ex_mdl-score-matching-diffusion-flow-weightings`).

<!--en:561f34bf-->
A geração não precisa de nada novo. Os dois amostradores rodam com o campo aprendido no lugar do escore exato. Para uma EDE direta $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\, dt + g(t)\, d\mathbf{W}$ em $[0, T]$, partimos da gaussiana que aproxima $p_T$ e integramos ou a EDE em tempo reverso (:numref:`sec_mdl-time-reversal`) ou a EDO de fluxo de probabilidade (:numref:`sec_mdl-probability-flow-ode`) de $t = T$ até $0$:

<!--en:34cb312c-->
em que $\bar{\mathbf{W}}$ é um movimento browniano avançando para trás no tempo. Para o processo VP, $\mathbf{f} = -\tfrac12 \beta \mathbf{x}$ e $g^2 = \beta$.

<!--en:4a477ee6-->
Um modelo generativo é, assim, uma tripla: um processo direto, um escore aprendido e um amostrador. A :numref:`fig_mdl-dyn-noising-denoising` mostra os três em ação em duas dimensões, em paralelo às densidades direta e reversa da :numref:`fig_mdl-dyn-forward-reverse`.

<!--en:ea695284-->
![Uma distribuição de duas luas sob o processo direto VP em $t/T = 0$, $0.02$ e $1$ (linha superior, da esquerda para a direita), aproximando-se de uma gaussiana isotrópica. A linha inferior percorre as mesmas marginais em sentido reverso, da direita para a esquerda; setas curtas indicam a direção do escore exato $\nabla\log p_t$ dos dados com ruído. Sob ruído alto, o escore puxa em direção à origem; sob ruído baixo, aponta para os dados.](../img/mdl-dyn-noising-denoising.svg)

<!--en:02d00894-->
### DDPM e a EDE Preservadora de Variância

<!--en:a5c9afc2-->
O Modelo Probabilístico de Difusão por Remoção de Ruído (DDPM) :cite:`ho2020denoising` é formulado em tempo discreto e, à primeira vista, parece uma construção à parte. Ele possui três componentes — uma cadeia de adição de ruído, uma perda e um amostrador — e cada um deles revela-se algo que já temos. A cadeia é uma cadeia de Markov de $N = 1000$ passos de adição de ruído com um cronograma $\beta_1, \ldots, \beta_N \in (0, 1)$,

<!--en:9bd9454b-->
que contrai ligeiramente o estado e adiciona um pouco de ruído a cada passo. Nesta subseção e na próxima, $t$ enumera níveis, $t = 0, 1, \ldots, N$, e o nível $t$ representa o instante $t\, \Delta$ da EDE, com $\Delta = T/N$.

<!--en:416208ec-->
Como a cadeia se relaciona com a EDE VP? Com $\beta_t = \beta((t-1)\Delta)\, \Delta$, o passo concorda em primeira ordem em $\beta_t$ com o passo de Euler–Maruyama $(1 - \tfrac12 \beta_t)\, \mathbf{x}_{t-1} + \sqrt{\beta_t}\, \boldsymbol{\epsilon}_t$ da EDE VP. Mais do que isso é verdade, e a :numref:`sec_mdl-euler-maruyama` mostrou-o para uma taxa constante: o passo é uma transição *exata* do processo VP ao longo de um intervalo de comprimento quase idêntico. Entre quaisquer dois instantes, o kernel VP tem a mesma forma que escrevemos a partir do instante $0$, com a integral de $\beta$ tomada entre esses instantes. Tome um intervalo no qual $\int \beta(r)\, dr = -\log(1 - \beta_t)$. O coeficiente da média de seu kernel é $e^{-\frac12 \int \beta} = \sqrt{1 - \beta_t}$ e a variância é $1 - (1 - \beta_t) = \beta_t$, exatamente a distribuição da :eqref:`eq_mdl-ddpm-forward` dado $\mathbf{x}_{t-1}$. Para o maior passo do cronograma padrão, $\beta_t = 0.02$, um intervalo assim tem $\int \beta = 0.0202$ em vez de $0.02$. A cadeia do DDPM é, portanto, o processo VP observado em instantes discretos, e a distribuição de $\mathbf{x}_t$ dado $\mathbf{x}_0$ é um kernel VP desde o instante $0$. Esse é o resultado desta subseção que convém guardar; dele decorre em duas linhas a perda de treinamento do DDPM. Na notação do próprio DDPM, a marginal também pode ser verificada diretamente na cadeia, sem recorrer à EDE.

<!--en:e18c61b2-->
**Proposição (a marginal de $\bar{\alpha}$).** *Seja $\bar{\alpha}_t = \prod_{s=1}^{t} (1 - \beta_s)$. Então, condicionalmente a $\mathbf{x}_0$,*

<!--en:1d6a08de-->
**Demonstração.** Indução em $t$; o caso $t = 0$ vale com $\bar\alpha_0 = 1$. Suponha a :eqref:`eq_mdl-ddpm-marginal` em $t - 1$ e substitua-a na :eqref:`eq_mdl-ddpm-forward`:

<!--en:b15edeeb-->
com $\boldsymbol{\epsilon}'$ e $\boldsymbol{\epsilon}_t$ gaussianas padrão independentes. Uma soma de gaussianas independentes é gaussiana com variância igual à soma das variâncias, $(1 - \beta_t)(1 - \bar{\alpha}_{t-1}) + \beta_t = 1 - (1 - \beta_t)\bar{\alpha}_{t-1} = 1 - \bar{\alpha}_t$, e $(1 - \beta_t)\bar{\alpha}_{t-1} = \bar{\alpha}_t$. $\blacksquare$

<!--en:69cb532b-->
Na notação de kernels da subseção anterior, o DDPM tem $\alpha_t = \sqrt{\bar{\alpha}_t}$ e $\sigma_t = \sqrt{1 - \bar{\alpha}_t}$. Por isso, o treinamento nunca simula a cadeia. Ele salta para qualquer nível em um único passo pela :eqref:`eq_mdl-ddpm-marginal` e, como o kernel é gaussiano, o DSM aplica-se diretamente: o escore condicional é $-\boldsymbol{\epsilon}/\sigma_t$. Parametrize o modelo de escore por meio de uma rede de previsão de ruído, $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$. Então

<!--en:486594bc-->
de modo que a *perda simples* do DDPM, $\tfrac12\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}} \| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \|^2$, é a perda do DSM condicionado ao ruído da :eqref:`eq_mdl-ncsm-loss` com peso $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$. “Preveja o ruído que você adicionou” nada mais é do que score matching por remoção de ruído com um peso que cancela o crescimento $1/\sigma_t^2$ do piso: cada nível contribui com uma perda de ordem $d$. (Um aviso para os leitores de :cite:`ho2020denoising`: o artigo escreve $\alpha_t$ para $1 - \beta_t$, enquanto nosso $\alpha_t$ é o coeficiente de sinal $\sqrt{\bar\alpha_t}$, e a perda simples lá omite nosso fator $\tfrac12$.)

<!--en:ce3bfc89-->
O terceiro componente é o amostrador. A *amostragem ancestral* percorre os níveis de $N$ até $1$,

<!--en:f135fc94-->
sem ruído no último passo. Em primeira ordem em $\beta_t$, isso é $\mathbf{x}_t + \tfrac12 \beta_t \mathbf{x}_t + \beta_t \mathbf{s}_{\boldsymbol{\theta}} + \sqrt{\beta_t}\, \boldsymbol{\xi}$, o passo de Euler–Maruyama da EDE reversa na :eqref:`eq_mdl-score-samplers` para o processo VP. O modelo foi originalmente deduzido por outro caminho :cite:`sohl2015deep,ho2020denoising`, como uma cota para a log-verossimilhança de um modelo de variáveis latentes, caminho seguido pela :numref:`sec_diffusion-design-space`; ele conduz à mesma regressão com um peso diferente em cada nível.

<!--en:c15f9050-->
Os amostradores abaixo usam o cronograma padrão, linear em $\beta_t$ de $10^{-4}$ a $0.02$ ao longo de $N = 1000$ níveis. O processo VP é construído para dados de variância unitária, portanto daqui em diante a mistura é *padronizada*: dividida por $\sqrt{4.25}$, com modas em $\pm 2/\sqrt{4.25} = \pm 0.970$ e desvio padrão por componente $0.243$. Antes de qualquer amostragem, examinemos o próprio cronograma. Imprimimos $\bar\alpha_t$ em três níveis e, no primeiro e no último nível, a razão ruído-sinal $\sqrt{(1 - \bar\alpha_t)/\bar\alpha_t}$, que a próxima subseção utiliza como variável temporal.

<!--en:61faaf07-->
O sinal enfraquece devagar no início e desaparece por completo no final. Em $t = 100$, $\bar{\alpha} = 0.897$ e a distribuição com ruído ainda é bimodal, com modas em $\pm\sqrt{0.897} \cdot 0.970 = \pm 0.92$ e desvio padrão por componente $\sqrt{0.897 \cdot 0.243^2 + 0.103} = 0.39$. Em $t = N$, $\bar\alpha_N \approx 4 \times 10^{-5}$, e a amostra é uma gaussiana padrão quaisquer que tenham sido os dados originais. Do primeiro ao último nível, a razão ruído-sinal cresce de $0.01$ para $157$, quatro ordens de grandeza.

<!--en:178a0882-->
## Amostragem Determinística e Orientação

<!--en:de3cc786-->
A amostragem ancestral consulta a rede uma vez por nível, $N = 1000$ vezes por amostra. Pode a mesma rede produzir amostras com muito menos avaliações? O DDIM faz isso, e o motivo é uma propriedade dos solucionadores de EDOs. Demonstramos esse fato com escores exatos, executamos o DDIM uma vez com escores ajustados e, por fim, perguntamos o que um amostrador segue quando é orientado em direção a uma classe.

<!--en:b633571d-->
### Modelos Implícitos de Difusão por Remoção de Ruído

<!--en:92be2562-->
A EDO de fluxo de probabilidade é determinística e suave, de modo que uma grade esparsa de níveis deve bastar para integrá-la. Os modelos implícitos de difusão por remoção de ruído (DDIM) :cite:`Song.Meng.Ermon.2020` concretizam isso por meio de uma atualização que reutiliza a rede treinada de previsão de ruído e pula níveis. No nível $t$, a estimativa de ruído da rede fornece uma estimativa da amostra limpa ao inverter a marginal da :eqref:`eq_mdl-ddpm-marginal`,

<!--en:f56f70f6-->
Para avançar até qualquer nível anterior $t' < t$, o DDIM reconstrói a amostra a partir dessa estimativa e da *mesma* estimativa de ruído, usando os coeficientes do nível $t'$:

<!--en:e38095ca-->
A atualização é determinística: nenhum ruído novo entra. Lida ao pé da letra, ela move uma amostra ao longo da curva direta $\sqrt{\bar\alpha_t}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\,\boldsymbol{\epsilon}$ associada ao par $(\hat{\mathbf{x}}_0, \boldsymbol{\epsilon}_{\boldsymbol{\theta}})$. Contudo, uma rede treinada por mínimos quadrados devolve a média condicional $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, e não o ruído específico que produziu essa amostra, além de a estimativa mudar de nível para nível. O que o DDIM de fato integra, então, e qual é o tamanho do erro cometido por um salto longo?

<!--en:16aa4b71-->
Uma mudança de coordenadas responde às duas perguntas. Divida por $\sqrt{\bar\alpha_t}$. O ponto reescalonado $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ é igual a $\mathbf{x}_0 + \bar\sigma_t \boldsymbol{\epsilon}$ com $\bar\sigma_t = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$, a razão ruído-sinal que imprimimos junto com o cronograma. Nessas coordenadas, o processo VP torna-se um processo VE: dados limpos somados a ruído de escala $\bar\sigma$, que cresce de $0.01$ no primeiro nível até $157$ no último. O cronograma apenas decide quais valores de $\bar\sigma$ a grade visita. Em $\bar{\mathbf{x}}_t$ e $\bar\sigma_t$, a barra indica o ponto reescalonado e seu nível de ruído; já a barra em $\bar\alpha_t$ vem da notação do DDPM e tem outro significado.

<!--en:897a729c-->
**Proposição (o DDIM é o método de Euler).** *Nas coordenadas $(\bar\sigma, \bar{\mathbf{x}})$, a atualização do DDIM na :eqref:`eq_mdl-ddim-update` escreve-se*

<!--en:2544ed25-->
*um passo de Euler da EDO $d\bar{\mathbf{x}}/d\bar\sigma = \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$. Se $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ for a previsão exata de ruído $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, essa EDO é a EDO de fluxo de probabilidade do processo VP, escrita nas coordenadas $(\bar\sigma, \bar{\mathbf{x}})$.*

<!--en:907bf4ea-->
**Demonstração.** O passo (i) é algébrico; a substância está em (ii) e (iii), que mostram que a EDO de fluxo de probabilidade assume essa forma nas novas coordenadas. Em (ii), $t$ é o tempo contínuo da EDE.

<!--en:9db20bb9-->
(i) Divida a :eqref:`eq_mdl-ddim-update` por $\sqrt{\bar\alpha_{t'}}$ e substitua $\hat{\mathbf{x}}_0 = \bar{\mathbf{x}}_t - \bar\sigma_t \boldsymbol{\epsilon}_{\boldsymbol{\theta}}$: $\bar{\mathbf{x}}_{t'} = \hat{\mathbf{x}}_0 + \bar\sigma_{t'}\boldsymbol{\epsilon}_{\boldsymbol{\theta}} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$.

<!--en:5f8a23af-->
(ii) Faça a mudança de variáveis na EDO de fluxo de probabilidade VP $d\mathbf{x}/dt = -\tfrac12\beta\mathbf{x} - \tfrac12\beta\nabla_{\mathbf{x}}\log p_t$ da :eqref:`eq_mdl-score-samplers`, com $\alpha_t = \sqrt{\bar\alpha(t)}$ e $\bar\alpha(t) = e^{-\int_0^t\beta}$. Seja $\bar p_t$ a densidade de $\bar{\mathbf{x}}_t$; então $\nabla_{\mathbf{x}}\log p_t = \nabla_{\bar{\mathbf{x}}}\log\bar p_t/\sqrt{\bar\alpha}$. Como $d\sqrt{\bar\alpha}/dt = -\tfrac12\beta\sqrt{\bar\alpha}$, os termos de contração se cancelam e $d\bar{\mathbf{x}}/dt = -\tfrac{\beta}{2\bar\alpha}\nabla\log\bar p_t$. Como $\bar\sigma^2 = 1/\bar\alpha - 1$, temos $d\bar\sigma/dt = \beta/(2\bar\alpha\bar\sigma)$, e a divisão fornece $d\bar{\mathbf{x}}/d\bar\sigma = -\bar\sigma\, \nabla \log \bar p(\bar{\mathbf{x}})$.

<!--en:a6d8c079-->
(iii) A fórmula de Tweedie para o kernel $\mathcal{N}(\mathbf{x}_0, \bar\sigma^2\mathbf{I})$ diz que $\mathbb{E}[\mathbf{x}_0 \mid \bar{\mathbf{x}}] = \bar{\mathbf{x}} + \bar\sigma^2\nabla\log\bar p$, logo $\mathbb{E}[\boldsymbol{\epsilon} \mid \bar{\mathbf{x}}] = (\bar{\mathbf{x}} - \mathbb{E}[\mathbf{x}_0\mid\bar{\mathbf{x}}])/\bar\sigma = -\bar\sigma\nabla\log\bar p$, o lado direito de (ii). Condicionar em $\bar{\mathbf{x}}_t$ equivale a condicionar em $\mathbf{x}_t$. $\blacksquare$

<!--en:e4cceada-->
O DDIM é, portanto, um solucionador de primeira ordem para a EDO de fluxo de probabilidade, em um relógio no qual o nível de ruído faz o papel do tempo. Seu erro é o erro de Euler: um salto mantém $\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$ fixo enquanto o valor exato $\hat{\boldsymbol{\epsilon}}$ varia ao longo da trajetória. Dois corolários ilustram os extremos desse erro.

<!--en:385f5529-->
**Corolário (uma massa pontual é integrada sem erro).** *Se os dados consistem em um único ponto $\mathbf{x}_0$, todo salto do DDIM com o $\hat{\boldsymbol{\epsilon}}$ exato aterrissa sobre a trajetória do fluxo de probabilidade, qualquer que seja seu comprimento.* Aqui $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$, e ao longo de uma solução de $d\bar{\mathbf{x}}/d\bar\sigma = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ a razão $(\bar{\mathbf{x}} - \mathbf{x}_0)/\bar\sigma$ permanece constante. Um passo de Euler para um lado direito constante é exato.

<!--en:0c5be765-->
**Corolário (dados gaussianos encolhem).** *Para dados $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, o fluxo exato é a identidade, mas um salto do DDIM com a previsão exata de ruído multiplica cada amostra por*

<!--en:e9d3fda4-->
*que é menor que $1$ para todo salto de comprimento positivo.* O processo VP deixa tais dados inalterados: a marginal é $\mathcal{N}(\mathbf{0}, \mathbf{I})$ em todos os níveis, o escore é $-\mathbf{x}$ e a deriva do fluxo de probabilidade $-\tfrac12 \beta \mathbf{x} - \tfrac12 \beta (-\mathbf{x})$ se anula, de modo que nenhuma amostra do fluxo exato se move. Por Tweedie, $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \sqrt{1 - \bar\alpha_t}\, \mathbf{x}_t$, e substituir na :eqref:`eq_mdl-ddim-update` fornece o fator. Escrever $\bar\alpha_t = \cos^2\phi_t$ transforma-o no cosseno do ângulo avançado. Nas coordenadas com barra, a solução exata satisfaz $\bar{\mathbf{x}} \propto \sqrt{1 + \bar\sigma^2}$, de modo que $\hat{\boldsymbol{\epsilon}} = \bar\sigma\bar{\mathbf{x}}/(1 + \bar\sigma^2)$ varia ao longo dela. Mantê-lo fixo durante um salto remove sinal demais, exatamente pelo fator acima.

<!--en:b2f47474-->
O corolário fornece o fator de um único salto. Ao longo de uma execução de amostragem os fatores se multiplicam, e calculamos o produto para 10, 50 e 999 saltos igualmente espaçados do cronograma do DDPM; 999 saltos percorrem seus 1000 níveis um a um. Quanto desse erro sobrevive em dados que não são gaussianos? Para verificar, executamos o DDIM na mistura padronizada com sua previsão exata de ruído $\hat{\epsilon} = -\sqrt{1 - \bar\alpha_t}\, \nabla \log p_t$, em que a distribuição com ruído no nível $t$ tem modas $\pm\sqrt{\bar\alpha_t}\, m$ e variância por componente $\bar\alpha_t v_0 + 1 - \bar\alpha_t$, sendo $m = 0.970$ e $v_0 = 0.243^2$ os valores limpos. Comparamos 10 e 50 saltos contra 999 a partir dos mesmos sorteios iniciais de duas maneiras: pela distância média entre pontos finais pareados e pela estatística de Kolmogorov–Smirnov (KS) das duas amostras, a maior diferença entre suas funções de distribuição empíricas.

<!--en:77b278ab-->
Dez saltos contraem dados gaussianos de variância unitária pelo fator $0.832$, cinquenta por $0.964$ e 999 por $0.998$. Esses fatores são determinísticos e medem exclusivamente o erro de Euler, já que a previsão de ruído é exata. Cinco vezes mais saltos reduzem a diferença de $0.17$ para $0.04$, como esperado de um método de primeira ordem. A mistura comporta-se da mesma maneira. Dez saltos terminam em média a $0.08$ do resultado de 999 saltos, em uma escala na qual as modas ficam em $\pm 0.97$, e a estatística KS também vale $0.08$. Cinquenta saltos reduzem ambos os números a cerca de $0.02$. A :numref:`fig_mdl-dyn-ddim-strides` traça os dois experimentos.

<!--en:1f4cadbb-->
![(a) Cada par direto $(x_0,\epsilon)$ da mistura padronizada possui uma curva própria; o par azul atravessou o vale. Partindo da mesma extremidade de ruído, o DDIM com a previsão exata de ruído segue a EDO de fluxo de probabilidade (10 saltos, pontos; 999 saltos, um por nível, tracejado) para dentro da outra moda: ele nunca vê a curva original da amostra. (b) Para dados gaussianos de variância unitária, o fluxo exato é a identidade (tracejado); dez saltos do DDIM com a previsão exata de ruído contraem cada amostra por $0.83$, o erro de Euler do corolário gaussiano.](../img/mdl-dyn-ddim-strides.svg)

<!--en:10554afc-->
O painel (a) esclarece a leitura literal da atualização. A amostra viaja ao longo da trajetória do fluxo de probabilidade que passa por sua extremidade de ruído, e não ao longo da curva direta que a produziu. O DDIM é o extremo determinístico da família de processos reversos (:numref:`sec_mdl-time-reversal`), cujos membros reinjetam uma quantidade escolhida de ruído e compartilham as marginais em cada instante do processo direto, de modo que uma única rede treinada atende a todos eles. A :numref:`sec_diffusion-samplers` discute como escolher entre eles.

<!--en:39894750-->
### DDIM com Escores Ajustados

<!--en:e5d281c8-->
Até aqui, todo amostrador recebeu o escore exato. Agora aprendemos um escore e amostramos com ele nos mesmos dados que derrotaram a dinâmica de Langevin: as duas modas padronizadas em $-m$ e $+m$, reponderadas para que a esquerda concentre $0.8$ da massa e a direita, $0.2$.

<!--en:90df1cc6-->
O modelo é o mesmo que funcionou em um único nível, os 17 atributos fixos, agora ajustados separadamente em cada um dos 50 níveis visitados por uma execução do DDIM de 50 saltos. Em cada nível, adicionamos ruído quatro vezes a 4096 sorteios limpos e regredimos o ruído $\epsilon$ sobre os atributos do ponto ruidoso, avaliados em $\sqrt{4.25}\, x_t$ para que os pulsos cubram os dados padronizados assim como cobriam os originais. Um pequeno decaimento de pesos (:numref:`sec_weight_decay`) cuida dos pulsos que nenhum par alcança em um dado nível: mínimos quadrados deixariam seus pesos arbitrários, como ocorreu no ajuste em $x = 8$, enquanto a penalidade os leva a zero. Em seguida, o DDIM é executado duas vezes a partir do ruído da célula anterior: uma com a previsão exata de ruído da mistura assimétrica e outra com a ajustada. Se a regressão em todos os níveis aprender o que um único nível não pôde, ambas as linhas exibirão uma moda leve com massa $0.2$.

<!--en:5dc41536-->
E é exatamente o que acontece. Ambas as linhas colocam um quinto das amostras na moda leve, com margem de um ou dois centésimos, onde a dinâmica de Langevin com o escore exato de um único nível deixava quase metade. O amostrador ajustado nunca viu uma densidade, um escore nem o número $0.2$. Viu apenas pontos ruidosos e o ruído que os gerou.

<!--en:30f1d632-->
As duas linhas partem do mesmo ruído; logo, o que compartilham é o erro do amostrador, e o que as separa é o erro do ajuste. Ambas apresentam uma moda leve alguns centésimos aquém de $0.97$ e uma moda pesada ligeiramente estreita demais, cerca de $0.23$ contra $0.243$. Com a previsão exata de ruído, o único erro é o de Euler, portanto esse é o erro de cinquenta saltos. Ele tem a magnitude que o corolário gaussiano nos levou a esperar, uma contração de poucos por cento, já que cinquenta saltos multiplicaram dados gaussianos por $0.964$. O ajuste acrescenta um erro visível próprio: uma moda leve com largura de $0.25$ a $0.28$, onde a linha exata tem cerca de $0.24$. As duas modas diferem apenas na fatia dos dados que recebem, de modo que o excesso vem daí. Os mínimos quadrados gastam seus 17 pesos onde estão os pares, e apenas um quinto dos pares cai na moda leve. As estatísticas KS confirmam isso: qualquer uma das linhas dista poucos centésimos de novos sorteios dos dados, e as duas linhas não estão mais distantes uma da outra do que isso.

<!--en:6a1ccf6a-->
Um modelo de difusão não ajusta cada nível separadamente. Sua rede recebe o nível como entrada e compartilha seus pesos entre todos os níveis (Exercício :exref:`ex_mdl-score-matching-diffusion-flow-learned-noise`). A regressão, o amostrador e os dois tipos de erro permanecem os mesmos.

<!--en:52a214ed-->
### Orientação com a Regra de Bayes

<!--en:bf738c32-->
Um amostrador para $p$ devolve amostras de todos os tipos contidos em $p$. Muitas vezes queremos apenas um tipo: imagens de uma única classe ou imagens que correspondam a uma legenda. A *orientação* direciona um amostrador rumo a uma classe $y$ alterando o escore que ele segue. A :numref:`sec_diffusion-images` constrói amostradores orientados e os avalia em imagens. Aqui guardamos os dois fatos que a mistura nos permite conferir à mão: a orientação é a regra de Bayes aplicada aos escores e, com escala acima de um, o amostrador segue densidades que nenhum conjunto de dados com ruído poderia ter.

<!--en:bc1aded3-->
Na mistura padronizada com pesos iguais, seja $y$ “a moda direita”, de modo que desejamos amostras apenas da classe $\mathcal{N}(m, v_0)$, com $m = 0.970$ e $v_0 = 0.243^2$. A regra de Bayes no nível de ruído $t$, $p_t(\mathbf{x} \mid y) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})$, torna-se aditiva para escores, porque a evidência $p(y)$ não depende de $\mathbf{x}$:

<!--en:1cd41e75-->
O escore condicional é o escore incondicional somado ao gradiente da log-probabilidade de um classificador, e qualquer amostrador desta seção funciona sem alterações com ele. A **orientação por classificador** :cite:`Dhariwal.Nichol.2021` obtém o segundo termo a partir de um classificador $p_{\boldsymbol{\phi}}(y \mid \mathbf{x}, t)$ treinado em entradas ruidosas e o multiplica por uma **escala de orientação** $\gamma$:

<!--en:983d47be-->
Com $\gamma = 1$, recupera-se a regra de Bayes. Com $\gamma > 1$, o campo orientado é o escore de uma densidade *inclinada* que eleva a probabilidade do classificador a uma potência. A **orientação livre de classificador (CFG)** :cite:`Ho.Salimans.2022` lê a :eqref:`eq_mdl-guidance-bayes` da direita para a esquerda, $\nabla \log p_t(y \mid \mathbf{x}) = \nabla \log p_t(\mathbf{x} \mid y) - \nabla \log p_t(\mathbf{x})$, dispensando assim um classificador separado: bastam um modelo de escore condicional $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, y)$ e um incondicional $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)$, que uma única rede pode fornecer (:numref:`subsec_diffusion-images-guided`):

<!--en:0e102b10-->
ou, de forma equivalente, $(1 - \gamma)\, \mathbf{s}_\varnothing + \gamma\, \mathbf{s}_y$, que para $\gamma > 1$ extrapola além do escore condicional.

<!--en:f38285fc-->
Um fato limita a interpretação de $\gamma > 1$. A densidade inclinada $\tilde p_t$, em geral, não é a marginal com ruído de *nenhuma* distribuição limpa. A marginal $p_t$ é a distribuição de $\sqrt{\bar\alpha_t}\, \mathbf{x}_0$ com ruído de escala $\sigma_t$; logo, pela cota de curvatura da :eqref:`eq_mdl-noised-curvature`, nenhum autovalor de $-\nabla^2 \log p_t$ excede $1/\sigma_t^2$, quaisquer que sejam os dados. Elevar o classificador à potência $\gamma$ acrescenta curvatura, sobretudo a meio caminho entre as classes. Para a mistura, a cota é violada ali assim que $\gamma > 1 + v_0 v_t/(\sigma_t^2 m^2)$, em que $v_t = \bar\alpha_t v_0 + \sigma_t^2$ é a variância de uma classe com ruído (Exercício :exref:`ex_mdl-score-matching-diffusion-flow-guided-marginals`). Esse limiar vale $1.0625$ nos níveis mais ruidosos e $1.09$ em $t = 100$. Em $\gamma = 3$, a cota vale apenas em cerca de dez dos mil níveis, os menos ruidosos, e em $\gamma = 10$, em menos ainda.

<!--en:084b533d-->
Por que isso importa? Se as densidades inclinadas fossem as marginais com ruído de uma única distribuição limpa, uma cadeia reversa executada com seus escores terminaria nessa distribuição, tal como ocorreu para $p$. Como não são, nada garante de antemão onde uma cadeia orientada vai parar. Vejamos na prática. Executamos a cadeia ancestral da :numref:`sec_mdl-ddpm-discretized-sde` com escores exatos — o escore incondicional da mistura e o escore condicional à classe, isto é, o da gaussiana única $\mathcal{N}(\sqrt{\bar\alpha_t}\, m,\ v_t)$ — combinados pela :eqref:`eq_mdl-cfg` em $\gamma \in \{1, 3, 10\}$.

<!--en:5350a944-->
Em $\gamma = 1$, a cadeia reproduz a classe: toda a massa fica à direita de zero, onde a mistura incondicional coloca apenas metade, e a média e o desvio padrão ficam a cerca de $0.01$ dos valores exatos $0.970$ e $0.243$. Em $\gamma = 3$ e $10$, já não resta massa para transferir entre modas, de modo que a orientação desloca a própria moda, para cerca de $1.03$ e depois para algo entre $1.07$ e $1.08$, afastando-a da fronteira entre classes. A largura quase não muda, permanecendo dentro de cerca de $5\%$ de $0.24$.

<!--en:911bafa3-->
É aí que aparece o efeito da cota violada. No nível limpo, as classes estão separadas por oito desvios padrão e o classificador está praticamente certo, de modo que a densidade inclinada ali coincide com a própria classe, com média $0.970$ para todo $\gamma$. Uma cadeia que seguisse as marginais de um único processo direto terminaria nela. Em $\gamma = 3$ e $10$, a nossa termina cerca de $0.06$ e $0.1$ à direita dela, porque as densidades cujos escores ela segue não pertencem a um mesmo processo. O deslocamento é produzido em níveis intermediários, onde as classes com ruído ainda se sobrepõem (Exercício :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels`). Assim, a orientação com $\gamma > 1$ afasta as amostras da outra classe, para além da posição ocupada pela própria classe. Uma classe com uma única moda gaussiana tem pouca diversidade a perder; em imagens, essa perda é mensurável (:numref:`subsec_diffusion-images-guided`).

<!--en:4baa454f-->
Com ou sem orientação, todo amostrador desta seção avalia o escore muitas vezes porque suas trajetórias são curvas. O corolário gaussiano mostrou que até os dados mais simples as entortam no relógio do DDIM. Escolhemos o processo direto por seus kernels gaussianos e nunca perguntamos se suas trajetórias são fáceis de seguir. Quais caminhos do ruído até os dados são retos?

<!--en:30ac03ff-->
## Resumo

<!--en:de6ef577-->
Um escore não precisa de constante normalizadora e, para dados com ruído, é a média condicional de um alvo que conhecemos para cada par de treinamento, $-\boldsymbol{\epsilon}/\sigma$. Mínimos quadrados em pares ruidosos aprendem-no, portanto, apenas a partir de amostras, e sua perda estaciona no piso da variância a posteriori, e não em zero. Um único nível de ruído não basta: longe dos dados o ajuste é arbitrário, e a dinâmica de Langevin mantém as proporções da inicialização, deixando quase metade de suas amostras em uma moda que detém apenas um quinto. Com escores em todos os níveis de um processo direto, os dois amostradores mais conhecidos discretizam equações que já tínhamos. O DDPM é a EDE preservadora de variância observada em instantes discretos, tendo como perda o score matching por remoção de ruído ponderado por $\sigma_t^2$. O DDIM é o método de Euler para a EDO de fluxo de probabilidade nas coordenadas $(\bar\sigma, \bar{\mathbf{x}})$, exato para uma massa pontual e excessivamente contrativo para dados gaussianos. Executado com escores ajustados por mínimos quadrados em todos os níveis, o DDIM recuperou os pesos $0.8$ e $0.2$ que um único nível não conseguia obter. A orientação é a regra de Bayes aplicada aos escores e, para $\gamma > 1$, segue densidades que se curvam mais acentuadamente do que qualquer densidade com ruído pode se curvar.

<!--en:2294243a-->
## Exercícios

<!--en:ca210c8e-->
1. [code] **Viés de discretização de Langevin.** Para a distribuição-alvo gaussiana $p = \mathcal{N}(0, v)$, o amostrador de Langevin da :eqref:`eq_mdl-langevin` com passo $h$ é a recorrência linear $x \leftarrow (1 - \tfrac{h}{2v})\, x + \sqrt{h}\, \xi$.
    1. Encontre os tamanhos de passo para os quais a recorrência possui distribuição estacionária, calcule sua variância e expanda o viés em primeira ordem em $h$.
    1. Trate cada moda da mistura na célula que define `langevin` como uma gaussiana separada com $v = 0.25$ e preveja o valor estacionário de $\mathbb{E}[X^2]$ em $h \in \{0.01, 0.1, 0.25, 0.5\}$. Compare cada viés previsto com o erro padrão de Monte Carlo de uma estimativa obtida com 10 000 cadeias. Em seguida, execute `langevin` por 2000 passos em cada um desses tamanhos de passo a partir dos pontos iniciais `rng.normal(0.0, 3.0, 10000)` de `warm`. A partir de qual tamanho de passo o experimento distingue o viés?
    1. O algoritmo de Langevin ajustado por Metropolis :cite:`Roberts.Tweedie.1996` remove o viés com um teste de aceitação–rejeição que exige a razão de densidades $p(\mathbf{x}') / p(\mathbf{x})$. Por que um amostrador que dispõe apenas de uma rede de escore treinada $\mathbf{s}_{\boldsymbol{\theta}}$ não pode aplicar esse teste diretamente?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity`

<!--en:16a83b42-->
1. [code] **Saindo de uma moda por recozimento.** Na célula que define `langevin`, cadeias iniciadas em uma moda de $0.8\, \mathcal{N}(-2, 0.5^2) + 0.2\, \mathcal{N}(2, 0.5^2)$ permanecem lá, e a inicialização ampla deixa quase metade da massa à direita. A dinâmica de Langevin recozida executa primeiro o amostrador em densidades suavizadas $p_\sigma$, aqui a mistura com variância por componente $0.25 + \sigma^2$, ao longo da sequência decrescente de níveis de ruído $\sigma = 2, 1, 0.5, 0.25, 0.1, 0$.
    1. Com pesos iguais, $p_\sigma$ não tem vale para $\sigma \ge 1.94$, como o texto mostrou. Com os pesos $0.8$ e $0.2$, o vale fecha mais cedo. Conte as mudanças de sinal de `mixture_score` com `ws=(0.8, 0.2)` em uma grade fina para encontrar o menor $\sigma$ sem vale. Quais níveis da sequência não possuem vale?
    1. Execute $300$ passos de `langevin` em cada nível da sequência, passando a variância por componente $0.25 + \sigma^2$ como `var`, para 10 000 cadeias iniciadas em $-2$ e novamente para 10 000 cadeias iniciadas em $+2$. Faça isso uma vez com o passo fixo $h = 0.01$ e outra vez com $h = 0.04\, (0.25 + \sigma^2)$, que vale $0.01$ em $\sigma = 0$. Informe a fração de cadeias com $X > 0$ ao final de cada uma das quatro execuções. Qual regra de passo esquece a condição inicial? Sua fração chega perto do alvo $0.2$ sem atingi-lo. Calcule a massa de $p_\sigma$ à direita de zero em cada nível e indique em qual nível as proporções ficaram fixadas.
    1. :citet:`song2019generative` escalonam o tamanho de passo de cada nível com $\sigma^2$. Use o fator de contração da recorrência linear do Exercício :exref:`ex_mdl-score-matching-diffusion-flow-langevin-stationarity` para explicar por que o passo fixo falha nos níveis de ruído elevados.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-annealing`

<!--en:73e4404d-->
1. [code] **O piso de risco de Bayes.** ● A célula que ajusta `w_ls` imprime o erro quadrático médio do ajuste e do escore exato, ambos como médias sobre os mesmos 16 384 pares ruidosos, além do piso populacional por quadratura.
    1. O texto obtém o piso da :eqref:`eq_mdl-dsm-floor`, o risco de Bayes da regressão, a partir do lema com $\mathbf{v} = \mathbf{0}$. Use a fórmula de Tweedie da :eqref:`eq_mdl-tweedie` para mostrar que ele também é igual a $\mathbb{E}\, \operatorname{tr} \textrm{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] / \sigma^4$, e verifique que as duas expressões concordam para $\mathbf{x} \sim \mathcal{N}(\mathbf{0}, v \mathbf{I})$. O que acontece com o piso quando $\sigma \to 0$ para dados com densidade suave e para um conjunto de treinamento de $n$ pontos distintos? O que devolve o removedor de ruído ótimo do conjunto de treinamento nesse limite?
    1. A média impressa para o escore exato não coincide exatamente com o piso. Calcule seu erro padrão de duas maneiras: a partir dos 16 384 erros quadráticos por par, como se fossem independentes, e a partir das 4096 médias sobre as quatro cópias ruidosas de cada ponto limpo. Por que os dois valores diferem, e qual deles concorda com `errs.std()`, o desvio padrão ao longo de vinte novos sorteios impresso no texto? O valor impresso é compatível com o piso populacional? Em seguida, explique por que o ajuste e o escore exato, avaliados nos mesmos pares, diferem entre si por muito menos do que esse erro padrão.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-bayes-risk-floor`

<!--en:f6fde0c2-->
1. **Ponderações entre níveis de ruído.** ● Considere a EDE VP com o cronograma linear $\beta(t) = \beta_{\min} + t\, (\beta_{\max} - \beta_{\min})$ em $[0, 1]$, com $\beta_{\min} = 0.1$ e $\beta_{\max} = 20$, de modo que $\bar{\alpha}(t) = \exp\big(-\beta_{\min} t - \tfrac12 (\beta_{\max} - \beta_{\min}) t^2\big)$ e $\sigma_t^2 = 1 - \bar{\alpha}(t)$. Suponha que os dados em $\mathbb{R}^d$ tenham densidade suave e que $\mathbb{E} \| \nabla \log p_t \|^2$ permaneça limitado quando $t \to 0$. Escreva $R(t)$ para o risco de Bayes da perda do DSM condicionado ao ruído na :eqref:`eq_mdl-ncsm-loss` no nível $t$, isto é, o piso da :eqref:`eq_mdl-dsm-floor` com $\sigma_t$ no lugar de $\sigma$.
    1. Mostre que $R(t) \approx d / (\beta_{\min} t)$ quando $t \to 0$.
    1. Determine o comportamento de $w(t)\, R(t)$ quando $t \to 0$ para $w = 1$, para a ponderação do DDPM $w = \sigma_t^2$ e para a ponderação de verossimilhança $w = g^2 = \beta(t)$. Para quais ponderações a integral $\int_0^1 w(t)\, R(t)\, dt$ é finita, e quais níveis de ruído cada ponderação enfatiza?
    1. O treinamento sorteia $t$ uniformemente em $[\varepsilon, 1]$. Para a ponderação de verossimilhança, mostre que o segundo momento de $w(t)\, R(t)$ sob esse sorteio cresce como $1/\varepsilon$. :citet:`Song.Durkan.Murray.ea.2021` (Seção 5.1), em vez disso, sorteiam $t$ segundo a densidade proporcional a $\beta(t) / \sigma_t^2$ em $[\varepsilon, 1]$ e multiplicam o termo do DSM no nível sorteado por $c\, \sigma_t^2$, com a constante $c = \tfrac{1}{1 - \varepsilon} \int_\varepsilon^1 \beta(r) / \sigma_r^2\, dr$. Mostre que esse estimador é não viesado para a perda ponderada por verossimilhança e que seu valor no ótimo, $c\, \sigma_t^2\, R(t)$, permanece limitado quando $t \to 0$.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-weightings`

<!--en:5a8efb9c-->
1. [code] **Orientação por nível de ruído.** ● Na célula que define `cfg_sample`, aumentar $\gamma$ de $1$ para $10$ desloca a média das amostras orientadas de cerca de $0.97$ para um valor entre $1.07$ e $1.08$.
    1. O texto afirma que, no nível limpo, a densidade inclinada coincide com a própria classe. Verifique isso. No último nível da cadeia, $t = 0$ em `cfg_sample`, a probabilidade a posteriori da classe correspondente à moda direita é uma função logística de $x$. Escreva-a e calcule por quadratura a média da densidade inclinada proporcional a $p_t(x)\, p_t(y \mid x)^{\gamma}$ nesse nível para $\gamma \in \{1, 3, 10\}$. Quão distante cada média fica de $m$, e quão distantes ficam as médias impressas?
    1. Modifique `cfg_sample` para que use $\gamma = 10$ apenas nos passos $t \ge 500$, apenas em $200 \le t < 500$ ou apenas em $t < 200$, mantendo $\gamma = 1$ nos demais. Qual faixa de níveis de ruído produz o deslocamento? Relacione a resposta com a separação $\sqrt{\bar{\alpha}_t}\, m / \sqrt{v_t}$ entre as duas classes com ruído, em que $m$ e $v_0$ são as variáveis `m` e `v0`, e $v_t = \bar{\alpha}_t\, v_0 + 1 - \bar{\alpha}_t$ é a variância por componente com ruído, a variável `v` de `cfg_sample`.
    1. :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` constatam em modelos de imagens que a orientação é prejudicial em níveis altos de ruído, em grande parte desnecessário em níveis baixos de ruído e benéfico nos níveis intermediários. Quais partes desse padrão o exemplo unidimensional reproduz, e quais ele não pode exibir?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guidance-levels`

<!--en:ca7f414d-->
1. **Densidades orientadas e marginais com ruído.** ● O campo orientado da :eqref:`eq_mdl-cfg` com $\gamma > 1$ é o escore da densidade inclinada $\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(y \mid \mathbf{x})^{\gamma}$. Chame uma densidade de marginal com ruído no nível $t$ se ela for a distribuição de $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0 + \sigma_t \boldsymbol{\epsilon}$, com $\sigma_t^2 = 1 - \bar{\alpha}_t$, para alguma distribuição limpa de $\mathbf{x}_0$.
    1. Aplique a :eqref:`eq_mdl-noised-curvature` à variável limpa $\sqrt{\bar{\alpha}_t}\, \mathbf{x}_0$ para mostrar que uma marginal com ruído $p_t$ satisfaz

       $$\nabla^2 \log p_t(\mathbf{x}) = -\frac{\mathbf{I}}{\sigma_t^2} + \frac{\bar{\alpha}_t}{\sigma_t^4} \textrm{Cov}\left[ \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x} \right].$$

       Conclua que nenhum autovalor de $-\nabla^2 \log p_t$ excede $1 / \sigma_t^2$, qualquer que seja a distribuição limpa.
    1. Em `cfg_sample`, as duas classes com ruído são $\mathcal{N}(\pm \sqrt{\bar{\alpha}_t}\, m, v_t)$, em que $m$ e $v_0$ são as variáveis `m` e `v0`, e $v_t = \bar{\alpha}_t\, v_0 + \sigma_t^2$ é a variância por componente com ruído. O rótulo $y$ designa a classe da direita. Mostre que $-(\log \tilde{p}_t)''(x) = 1/v_t + (\gamma - 1)\, a_t^2\, \varsigma(a_t x)\, (1 - \varsigma(a_t x))$, em que $a_t = 2 \sqrt{\bar{\alpha}_t}\, m / v_t$ e $\varsigma(u) = 1 / (1 + e^{-u})$ é a função logística.
    1. Encontre o menor $\gamma$ para o qual $\tilde{p}_t$ viola a cota de (a) em algum $x$. Avalie-o nos níveis $t = 0$, $100$ e $500$ de `alpha_bar`, e determine seu limite quando $t \to N$. O que esses valores dizem sobre as densidades seguidas pela cadeia de `cfg_sample` em $\gamma = 3$?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-guided-marginals`

<!--en:3eeb069e-->
1. **Erro de escore e verossimilhança.** ●● Com a ponderação de verossimilhança $w = g^2$, a perda populacional do escore limita a divergência de Kullback–Leibler dos dados para o modelo, pelo Teorema 1 de :citet:`Song.Durkan.Murray.ea.2021`. O artigo demonstra a cota usando medidas no espaço de trajetórias; este exercício a deduz a partir da equação de Fokker–Planck da :numref:`sec_mdl-fokker-planck`, seguindo :citet:`Lu.Zheng.Bao.ea.2022`, que adotam esse caminho tanto para a EDE (Proposição C.1 deles) quanto para a EDO de fluxo de probabilidade (Teorema 3.1 deles). Seja a EDE direta $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ com marginais $p_t$ em $[0, T]$. No tempo reverso $\bar t = T - t$, a reversão exata e o modelo são

   $$\begin{aligned}d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \nabla \log p_t \right] d\bar t + g\, d\mathbf{B}_{\bar t}, \\ d\mathbf{x} &= \left[ -\mathbf{f} + g^2\, \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) \right] d\bar t + g\, d\mathbf{B}_{\bar t},\end{aligned}$$

   avaliados em $t = T - \bar t$. A primeira tem marginais $p_t$; a segunda, iniciada em uma distribuição a priori $\pi$ em $\bar t = 0$, tem marginais $q_t$. Suponha que todas as densidades sejam suaves e positivas e decaiam rápido o suficiente para todas as integrações por partes.
    1. Escreva ambas as equações de Fokker–Planck em $\bar t$ na forma $\partial_{\bar t} \rho = -\nabla \cdot (\rho\, \mathbf{u})$ e identifique as velocidades $\mathbf{u}_p$ e $\mathbf{u}_q$.
    1. Mostre que $\frac{d}{d\bar t} D_{\textrm{KL}}(p_t \,\|\, q_t) = \mathbb{E}_{p_t}\left[ (\mathbf{u}_p - \mathbf{u}_q)^\top \nabla \log (p_t / q_t) \right]$.
    1. Limite o lado direito por $\tfrac12 g^2\, \mathbb{E}_{p_t} \| \mathbf{s}_{\boldsymbol{\theta}} - \nabla \log p_t \|^2$, integre sobre $\bar t$ e obtenha

       $$\begin{aligned}D_{\textrm{KL}}(p_0 \,\|\, q_0) &\le D_{\textrm{KL}}(p_T \,\|\, \pi) \\ &\quad + \frac12 \int_0^T g(t)^2\, \mathbb{E}_{p_t} \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \nabla \log p_t(\mathbf{x}) \right\|^2 dt.\end{aligned}$$

       Sob qual condição sobre $q_t$ a cota da derivada é justa?
    1. Repita (a) e (b) para a EDO de fluxo de probabilidade com $\mathbf{s}_{\boldsymbol{\theta}}$ no lugar do escore. Qual termo que viabilizou o item (c) está ausente, e por que apenas a perda do escore já não limita $D_{\textrm{KL}}(p_0 \,\|\, q_0)$?
   :exlabel:`ex_mdl-score-matching-diffusion-flow-likelihood-bound`

<!--en:eef13283-->
1. [extended] **Previsão de ruído aprendida.** ●● A célula que define `fit_eps` aprende a previsão de ruído com 17 atributos fixos e um ajuste separado em cada um dos $50$ níveis. Um modelo de difusão usa uma única rede para todos os níveis. Construa-a para os mesmos dados, os sorteios `draw(size)` da mistura padronizada assimétrica, sob o cronograma do DDPM `beta` e `alpha_bar`.
    1. No framework da sua aba, treine uma rede de previsão de ruído $\epsilon_{\boldsymbol{\theta}}(x_t, t)$ com entrada $(x_t, t/1000)$ e duas camadas ocultas de $64$ unidades tanh, usando o Adam com taxa de aprendizado $3\times10^{-3}$ por 4000 passos em lotes de $256$ novos sorteios, sobre a perda simples com $t$ uniforme nos 1000 níveis. Calcule a raiz do erro quadrático médio contra a previsão exata de ruído `eps_hat(xt, a, ws)` em amostras de $p_t$ em vários níveis $t$, e faça o mesmo para os atributos ajustados do texto nos níveis em que foram ajustados. Onde cada erro é maior?
    1. Amostre com `ddim` a partir do ruído `z` em $K = 10$ e $K = 50$, e com o passo ancestral da :numref:`sec_mdl-ddpm-discretized-sde`, o laço de `cfg_sample` usando o escore da rede no lugar do escore orientado. Compare cada conjunto de amostras com `x_exact`, `x_fit` e `x_true` segundo a massa da moda leve, as larguras das duas modas e `ks`. Qual amostrador é mais sensível ao erro de (a), e em qual passo desse amostrador o erro entra?
    1. Retreine com os pesos por nível correspondentes a $w = 1$ e à ponderação de verossimilhança $w = \beta$, isto é, multiplicando a perda de ruído no nível $t$ por $w(t) / (1 - \bar{\alpha}_t)$, e repita (a) e (b). O Exercício :exref:`ex_mdl-score-matching-diffusion-flow-weightings` prevê quais níveis cada ponderação privilegia: os erros observados concordam?

   O resultado esperado é uma tabela com as estatísticas de (b) para cada ponderação e amostrador, acompanhada de um gráfico do erro de (a) em função de $t$.
   :exlabel:`ex_mdl-score-matching-diffusion-flow-learned-noise`

<!--en:796c9793-->
[Discussões](https://d2l.discourse.group/t/36840)

<!--en:4c36f03c-->
Score Matching por Remoção de Ruído e Modelos de Difusão Baseados em Escore<br>**teoremas de Hyvärinen e Vincent · fórmula de Tweedie · mistura de Langevin · DDPM e DDIM · orientação livre de classificador**

<!--en:85a36436-->
::: {.slide title="Como Aprender um Campo de Escore que Não Conseguimos Avaliar?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:41e3fbf0-->
Ambos os processos reversos generativos, a EDE em tempo reverso de Anderson e a EDO de fluxo de probabilidade, exigem apenas uma quantidade desconhecida: o escore $\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$ da distribuição de dados com ruído.

<!--en:d193abc5-->
- **Por que a máxima verossimilhança trava em modelos baseados em energia:** parametrizar uma densidade flexível $p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}}{Z_{\boldsymbol{\theta}}}$ exige a constante normalizadora $Z_{\boldsymbol{\theta}} = \int_{\mathbb{R}^d} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$, que é intratável em altas dimensões.

<!--en:d70a001b-->
- **Escores eliminam o normalizador:** diferenciar $\log p_{\boldsymbol{\theta}}(\mathbf{x})$ em relação ao **estado $\mathbf{x}$** faz $\log Z_{\boldsymbol{\theta}}$ desaparecer:
  $$\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\mathbf{x}}E_{\boldsymbol{\theta}}(\mathbf{x})$$

<!--en:7bcc9184-->
- **O paradoxo do treinamento:** queremos minimizar o objetivo de **score matching explícito (ESM)** $J_{\text{ESM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}\sim p}\big[\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla\log p(\mathbf{x})\|^2\big]$, mas dispomos apenas de $n = 4{,}096$ amostras de dados $\mathbf{x}_i \sim p$ e não conseguimos avaliar $\nabla\log p(\mathbf{x}_i)$ nem em um único ponto.

<!--en:704030a0-->
::: {.slide title="Score Matching Implícito: Integração por Partes"}

<!--en:fefa6f64-->
[Identidade de Hyvärinen (2005)]{.kicker}

<!--en:c7792de2-->
Expandir o quadrado em $J_{\text{ESM}}(\boldsymbol{\theta})$ e integrar por partes o termo cruzado $-\int \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \cdot (\nabla\log p(\mathbf{x}))\,p(\mathbf{x})\,d\mathbf{x} = -\int \mathbf{s}_{\boldsymbol{\theta}} \cdot \nabla p\,d\mathbf{x}$ transfere a derivada da densidade desconhecida dos dados $p$ para a rede $\mathbf{s}_{\boldsymbol{\theta}}$:

<!--en:9d533eba-->
- **Mecanismo geométrico:** minimizar $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) < 0$ cria um **sumidouro** apontando para dentro ($\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ negativo) nas amostras de dados observadas, enquanto a penalidade quadrática $\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2$ impede que o sumidouro fique infinitamente íngreme.

<!--en:6c9350e5-->
- **O gargalo computacional:** avaliar a divergência $\nabla \cdot \mathbf{s}_{\boldsymbol{\theta}} = \operatorname{tr}(\partial\mathbf{s}_{\boldsymbol{\theta}}/\partial\mathbf{x})$ exige $d$ passagens reversas por exemplo de treinamento (milhões de passagens por imagem).

<!--en:8770c1e8-->
::: {.slide title="Verificando o Score Matching Implícito em uma Gaussiana 1D"}

<!--en:a7f9a231-->
[Verificação de Coerência]{.kicker}

<!--en:702bf32a-->
Para dados $x \sim \mathcal{N}(0, v)$ e modelo linear de escore $s_w(x) = -x/w$, o objetivo implícito é $J(w) = \mathbb{E}[\frac{1}{2}s_w^2 + s_w'] = \frac{v}{2w^2} - \frac{1}{w}$, cuja derivada $-\frac{v}{w^3} + \frac{1}{w^2} = 0$ recupera $w = v$ apenas a partir de amostras:

<!--en:d5c3d4c9-->
::: {.slide title="O Lema de Regressão: Mínimos Quadrados Ajustam E[Y | X]"}

<!--en:509d03bc-->
[Identidade Fundamental]{.kicker}

<!--en:08c77b39-->
Para qualquer par $(X, Y)$ com esperança condicional $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$, a propriedade da torre elimina o termo cruzado:

<!--en:b989c76b-->
- **Consequência livre de traço:** regredir $\mathbf{v}(X)$ contra um alvo ruidoso por amostra $Y$ tem **exatamente os mesmos gradientes e o mesmo minimizador** que regredir contra a média condicional intratável $\mathbf{m}(X) = \mathbb{E}[Y \mid X]$.

<!--en:1798ab3b-->
::: {.slide title="Score Matching por Remoção de Ruído e o Teorema de Vincent"}

<!--en:8efde7a9-->
[Aprendizado de Escore sem Traço]{.kicker}

<!--en:757be9c9-->
Perturbe cada amostra limpa $\mathbf{x} \sim p$ com ruído gaussiano de escala $\sigma$: $\tilde{\mathbf{x}} = \mathbf{x} + \sigma\boldsymbol{\epsilon}$ ($\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$), de modo que $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) = \mathcal{N}(\tilde{\mathbf{x}}; \mathbf{x}, \sigma^2\mathbf{I})$. Embora o escore marginal $\nabla\log p_\sigma(\tilde{\mathbf{x}})$ seja desconhecido, o **escore condicional** é conhecido em forma fechada para cada par de treinamento:

<!--en:48df4255-->
- **Identidade de Vincent (escore marginal = média a posteriori dos escores condicionais):** pela regra de Bayes,
  $$\mathbb{E}\!\left[\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}) \,\middle|\, \tilde{\mathbf{x}}\right] = \int \frac{\nabla_{\tilde{\mathbf{x}}}p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})}\frac{p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})}{p_\sigma(\tilde{\mathbf{x}})}\,d\mathbf{x} = \frac{\nabla_{\tilde{\mathbf{x}}}\int p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x})p(\mathbf{x})\,d\mathbf{x}}{p_\sigma(\tilde{\mathbf{x}})} = \nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:cfabf417-->
- **Teorema (Vincent, 2011):** pelo lema de regressão, a perda de **score matching por remoção de ruído (DSM)**
  $$J_{\text{DSM}}(\boldsymbol{\theta}) = \frac{1}{2}\mathbb{E}_{\mathbf{x}, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x} + \sigma\boldsymbol{\epsilon}) + \frac{\boldsymbol{\epsilon}}{\sigma}\right\|^2\right] = \frac{1}{2}\mathbb{E}_{\tilde{\mathbf{x}} \sim p_\sigma}\!\left[\left\|\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] + C$$
  aprende $\nabla\log p_\sigma$ por mínimos quadrados ordinários com **zero traços jacobianos**.

<!--en:8dac1ee7-->
::: {.slide title="A Fórmula de Tweedie e o Piso Não Nulo da Perda do DSM"}

<!--en:45f2af35-->
[Remoção Ótima de Ruído]{.kicker}

<!--en:667f5262-->
Rearranjar a identidade de Vincent $\nabla\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}\!\left[\frac{\mathbf{x} - \tilde{\mathbf{x}}}{\sigma^2} \,\middle|\, \tilde{\mathbf{x}}\right]$ fornece a **fórmula de Tweedie** para o estimador MMSE do ponto limpo $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}]$:

<!--en:e817eb86-->
- **Fórmula de Tweedie:**
  $$\mathbb{E}[\mathbf{x} \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\,\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}})$$

<!--en:29737b0b-->
- **Previsão de ruído ($\boldsymbol{\epsilon}_{\boldsymbol{\theta}}$):** parametrizar $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}})/\sigma$ torna o score matching idêntico a prever o ruído adicionado $\boldsymbol{\epsilon}$.

<!--en:868b1f4c-->
- **Piso irredutível da perda do DSM ($2J_{\text{DSM}}^\star$):** tomar $\mathbf{v} = \mathbf{0}$ no lema de regressão fornece:
  $$\mathbb{E}\!\left[\left\|-\frac{\boldsymbol{\epsilon}}{\sigma} - \nabla\log p_\sigma(\tilde{\mathbf{x}})\right\|^2\right] = \frac{d}{\sigma^2} - \mathbb{E}_{p_\sigma}\|\nabla\log p_\sigma\|^2$$

<!--en:5b022c88-->
::: {.slide title="Verificando o Piso do DSM e a Cota de Curvatura"}

<!--en:66fbf18e-->
[Teste Gaussiano e Curvatura]{.kicker}

<!--en:d264d32b-->
Para dados gaussianos $x \sim \mathcal{N}(0, v)$ com $v = 1$ e ruído $\sigma = 0.5$, a marginal com ruído é $p_\sigma = \mathcal{N}(0, 1.25)$, o removedor ótimo de ruído de Tweedie contrai por $\frac{v}{v+\sigma^2}\tilde{x} = 0.8\,\tilde{x}$, e o piso irredutível de EQM é $\frac{1}{\sigma^2} - \frac{1}{v+\sigma^2} = 4 - 0.8 = 3.2 > 0$:

<!--en:b2e6ec1f-->
**Cota de curvatura de qualquer densidade com ruído:** diferenciar a fórmula de Tweedie mais uma vez em relação a $\tilde{\mathbf{x}}$ demonstra:
$$\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) = -\frac{\mathbf{I}}{\sigma^2} + \frac{1}{\sigma^4}\operatorname{Cov}[\mathbf{x} \mid \tilde{\mathbf{x}}] \quad \Longrightarrow \quad -\nabla^2\log p_\sigma(\tilde{\mathbf{x}}) \preceq \frac{1}{\sigma^2}\mathbf{I}$$
Nenhum pico de uma densidade borrada na escala $\sigma$ pode curvar-se mais acentuadamente do que o kernel gaussiano $\mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ que a borrou.

<!--en:952b36b0-->
::: {.slide title="Ajustando um Escore Bimodal Curvo por Mínimos Quadrados"}

<!--en:e18bfdaf-->
[Experimento com Mistura 1D]{.kicker}

<!--en:52594469-->
Em $4{,}096$ sorteios de $p = \frac{1}{2}\mathcal{N}(-2, 0.5^2) + \frac{1}{2}\mathcal{N}(2, 0.5^2)$, cada um perturbado quatro vezes com $\sigma = 0.5$ ($16{,}384$ pares), ajustar 17 funções de base fixas via `np.linalg.lstsq` contra $y = -\epsilon/\sigma$ recupera o escore exato $4\tanh(4\tilde{x}) - 2\tilde{x}$:

<!--en:9eb9eec6-->
::: {.slide title="Ajustando um Escore Bimodal Curvo por Mínimos Quadrados (cont.)"}

<!--en:e18bfdaf-2-->
[Experimento com Mistura 1D]{.kicker}

<!--en:61a64320-->
Embora a nuvem de alvos $-\epsilon/\sigma$ se espalhe verticalmente com variância $\approx 2.11$ (o piso populacional), sua média condicional é a curva de escore exata, e o ajuste por mínimos quadrados atinge um excesso de risco de apenas $0.01$.

<!--en:1cbd73c5-->
::: {.slide title="Risco de Extrapolação Onde Não Caem Pares de Treinamento"}

<!--en:ea196aad-->
[Variância Fora do Suporte]{.kicker}

<!--en:45131209-->
Repetir o ajuste por mínimos quadrados em 20 sorteios independentes de dados e ruído revela uma limitação fundamental do score matching em um único nível:

<!--en:90684651-->
- **Preciso dentro do suporte ($x = 1$):** onde há abundância de pares ruidosos, todos os 20 ajustes permanecem dentro de $\pm 0.2$ do escore verdadeiro $+2.0$.

<!--en:4aabbecc-->
- **Arbitrário nas caudas distantes ($x = 8$):** como nenhum par de treinamento cai além de $|\tilde{x}| \approx 5$, a perda de regressão não exerce controle algum em $x = 8$ — o escore ajustado oscila por dezenas de unidades e até inverte o sinal (apontando *para longe* dos dados).

<!--en:0eb40958-->
::: {.slide title="Amostrando com um Único Escore: Dinâmica de Langevin"}

<!--en:3d8de7e6-->
[MCMC via Escore]{.kicker}

<!--en:b9dd1749-->
Dado um campo de escore $\nabla\log p(\mathbf{x})$ em um único nível de ruído, a **dinâmica de Langevin** sobe a log-densidade enquanto injeta ruído browniano unitário para evitar o colapso em uma moda:

<!--en:343e4161-->
- **Proposição ($p$ é a distribuição estacionária):** substituir a deriva $\mathbf{b} = \frac{1}{2}\nabla\log p$, a difusão unitária $g = 1$ e $q_t = p$ na equação de Fokker–Planck fornece:
  $$\partial_t q_t = -\nabla \cdot \left(\frac{1}{2}p\,\nabla\log p\right) + \frac{1}{2}\Delta p = -\frac{1}{2}\nabla\cdot(\nabla p) + \frac{1}{2}\Delta p = 0$$

<!--en:9989a89b-->
- **Viés de variância pelo tamanho de passo:** em $p = \mathcal{N}(0, v)$, a recorrência discreta $x_{k+1} = (1 - \frac{h}{2v})x_k + \sqrt{h}\xi_k$ tem variância estacionária $V = \frac{v}{1 - h/(4v)} \approx v + \frac{h}{4}$, superestimando a variância verdadeira em $O(h)$.

<!--en:77ddc27c-->
::: {.slide title="Por Que Langevin em Nível Único Falha em Dados Multimodais"}

<!--en:7ea3c2a9-->
[O Gargalo de Mistura entre Modas]{.kicker}

<!--en:60f90a36-->
O que acontece quando executamos $10{,}000$ cadeias de Langevin por $2{,}000$ passos ($h = 0.01$) usando o **escore exato** da mistura assimétrica $p = 0.8\,\mathcal{N}(-2, 0.5^2) + 0.2\,\mathcal{N}(2, 0.5^2)$?

<!--en:095426d4-->
- **Aprisionamento exponencial pelo vale:** atravessar o vale de baixa densidade em torno de $x = 0$ contra a atração restauradora exige uma sequência exponencialmente rara de impulsos de ruído ($0.5\%$ de taxa de transição saindo da moda pesada, $2$–$2.5\%$ saindo da moda leve; a relaxação de mistura leva $\sim 67{,}000$ passos).

<!--en:8f6c5281-->
- **Proporções incorretas entre modas ($0.48$ vs. $0.20$):** cadeias iniciadas em $\mathcal{N}(0, 3^2)$ simétrica simplesmente escorregam para a moda mais próxima e ficam presas, preservando as proporções $50/50$ da inicialização em vez dos pesos $80/20$ dos dados.

<!--en:5f9ddf53-->
::: {.slide title="Como o Ruído em Múltiplas Escalas Resolve as Três Falhas"}

<!--en:2cbc2217-->
[Score Matching Condicionado ao Ruído]{.kicker}

<!--en:7248639d-->
Treinar uma única rede de escore condicionada ao tempo $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ ao longo de um contínuo de níveis de ruído gaussiano $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ corrige os três defeitos do score matching em nível único:

<!--en:5b61374d-->
1. **Sem regiões vazias sob ruído alto:** para $\sigma_t$ grande, a densidade com ruído preenche todo o espaço onde o amostrador começa.

<!--en:77f5f2bb-->
2. **Sem barreira de vale ($\sigma \ge 1.94$):** assim que a variância por componente $0.25 + \sigma^2 \ge \mu^2 = 4$, o vale bimodal desaparece em uma única curva unimodal em forma de sino.

<!--en:65af7374-->
3. **Proporções corretas entre modas:** conforme o ruído diminui durante a amostragem reversa, a fronteira de decisão do escore em $\sigma_t$ intermediário aloca partículas na proporção exata dos pesos da mistura $(0.8, 0.2)$.

<!--en:295c4ca9-->
::: {.slide title="A Perda do DSM Condicionado ao Ruído e Ponderações por Nível"}

<!--en:c73ccb7c-->
[Treinando em Todos os Níveis]{.kicker}

<!--en:d6533f4c-->
Calculando a média da perda do DSM sobre níveis de ruído $t \sim \mathcal{U}[\varepsilon, T]$ com cronograma de pesos $w(t) > 0$:

<!--en:9c6ed8c2-->
- **Três cronogramas de pesos:** sem ponderação $w(t) = 1$ explode como $d/\sigma_t^2$; **DDPM simples** $w(t) = \sigma_t^2$ equaliza o piso em $d = O(1)$ em todos os níveis ($\tfrac12\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}\|^2$); **verossimilhança** $w(t) = g(t)^2$ limita a divergência KL da EDE reversa.

<!--en:5795d9e0-->
::: {.slide title="O DDPM É a EDE Preservadora de Variância em Tempo Discreto"}

<!--en:94d4e0b3-->
[Conectando o Discreto e o Contínuo]{.kicker}

<!--en:f1fb2243-->
O **Modelo Probabilístico de Difusão por Remoção de Ruído (DDPM)** executa uma cadeia de Markov de $N = 1000$ passos com cronograma $\beta_1, \ldots, \beta_N \in [10^{-4}, 0.02]$:

<!--en:00a0dbb3-->
- **Transição exata da EDE VP:** cada passo do DDPM é uma transição *exata* da EDE VP $d\mathbf{X} = -\frac{1}{2}\beta(s)\mathbf{X}\,ds + \sqrt{\beta(s)}\,d\mathbf{W}$ ao longo de um intervalo com $\int \beta(s)\,ds = -\log(1 - \beta_t) \approx \beta_t$.

<!--en:deeeb2d8-->
- **Salto para qualquer nível em um único sorteio:** o treinamento nunca simula a cadeia de 1000 passos — ele amostra $\mathbf{x}_t$ diretamente a partir de $\mathbf{x}_0$ em tempo $O(1)$, enquanto a razão ruído-sinal $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$ cresce de $0.01$ até $157$.

<!--en:423f39bb-->
::: {.slide title="Perda Simples do DDPM e Amostrador Ancestral da EDE Reversa"}

<!--en:14d08712-->
[Previsão de Ruído e Amostragem]{.kicker}

<!--en:015aed61-->
Parametrizar o modelo de escore por meio de uma rede de previsão de ruído $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) / \sigma_t$ ($\sigma_t = \sqrt{1 - \bar{\alpha}_t}$) unifica o treinamento e a amostragem do DDPM com EDEs baseadas em escore:

<!--en:49ce4262-->
- **Perda “preveja o ruído” do DDPM:** substituir $\mathbf{s}_{\boldsymbol{\theta}} = -\boldsymbol{\epsilon}_{\boldsymbol{\theta}}/\sigma_t$ na perda do DSM condicionado ao ruído com peso $w(t) = \sigma_t^2 = 1 - \bar{\alpha}_t$ cancela o fator $1/\sigma_t^2$:
  $$\frac{1}{2}\sigma_t^2\left\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \frac{\boldsymbol{\epsilon}}{\sigma_t}\right\|^2 = \frac{1}{2}\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right\|^2$$

<!--en:4b3d0aff-->
- **Amostragem ancestral como Euler–Maruyama reverso:** avançar de $t = N$ até $1$ via
  $$\mathbf{x}_{t-1} = \frac{\mathbf{x}_t + \beta_t\,\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)}{\sqrt{1 - \beta_t}} + \sqrt{\beta_t}\,\boldsymbol{\xi}_t \approx \mathbf{x}_t + \left(\frac{1}{2}\beta_t\mathbf{x}_t + \beta_t\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)\right) + \sqrt{\beta_t}\,\boldsymbol{\xi}_t$$
  é, em primeira ordem em $\beta_t$, a discretização de Euler–Maruyama da EDE VP reversa de Anderson ($1{,}000$ avaliações da rede por amostra gerada).

<!--en:59523ac5-->
::: {.slide title="DDIM: Amostragem Determinística Rápida como Euler Explícito"}

<!--en:cf502968-->
[Pulando Níveis via EDO de Fluxo de Probabilidade]{.kicker}

<!--en:1466e929-->
O **DDIM** prevê $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}_{\boldsymbol{\theta}})/\sqrt{\bar{\alpha}_t}$ e salta diretamente para um nível anterior $t' < t$. Nas coordenadas reescalonadas $\bar{\mathbf{x}}_t = \mathbf{x}_t/\sqrt{\bar{\alpha}_t}$ e $\bar{\sigma}_t = \sqrt{(1-\bar{\alpha}_t)/\bar{\alpha}_t}$:

<!--en:9e12dd92-->
- **Passo exato de Euler explícito:** o DDIM equivale a Euler explícito de ordem 1 sobre a EDO de fluxo de probabilidade VP $\frac{d\bar{\mathbf{x}}}{d\bar{\sigma}} = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$, viabilizando 20–50 saltos determinísticos.

<!--en:822e4d54-->
::: {.slide title="Erro de Salto do DDIM: Massas Pontuais vs. Contração Gaussiana"}

<!--en:802972f9-->
[Analisando o Erro de Truncamento do DDIM]{.kicker}

<!--en:6f61b8af-->
Como o DDIM é um solucionador de Euler de primeira ordem no relógio $\bar{\sigma}$, seu erro de salto depende de quanto $\hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, t) = \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ se curva ao longo da trajetória do fluxo de probabilidade:

<!--en:ae187f07-->
- **Exato em uma única massa pontual:** quando $p_0 = \delta_{\mathbf{x}_0}$, $\hat{\boldsymbol{\epsilon}} = (\bar{\mathbf{x}} - \mathbf{x}_0)/\bar{\sigma}$ permanece constante ao longo do raio exato, de modo que **um salto do DDIM de qualquer comprimento é exato**.

<!--en:3f9af5c2-->
- **Contrativo em dados $\mathcal{N}(\mathbf{0}, \mathbf{I})$:** o fluxo exato é a identidade, mas manter $\hat{\boldsymbol{\epsilon}} = \sqrt{1-\bar{\alpha}_t}\mathbf{x}_t$ fixo ao longo de um salto contrai cada amostra por:
  $$\sqrt{\bar{\alpha}_t\bar{\alpha}_{t'}} + \sqrt{(1-\bar{\alpha}_t)(1-\bar{\alpha}_{t'})} = \cos(\phi_t - \phi_{t'}) < 1$$
  em que $\bar{\alpha}_t = \cos^2\phi_t$ ($0.832\times$ em 10 saltos, $0.964\times$ em 50 saltos).

<!--en:6af1bc06-->
::: {.slide title="Medindo a Contração por Salto e a Convergência do DDIM"}

<!--en:60ed9f76-->
[10 vs. 50 vs. 999 Saltos]{.kicker}

<!--en:18501b5f-->
Comparando 10, 50 e 999 (um por nível) saltos igualmente espaçados do DDIM com a previsão exata de ruído $\hat{\epsilon} = -\sqrt{1-\bar{\alpha}_t}\nabla\log p_t$ em dados $\mathcal{N}(0, 1)$ e na mistura bimodal padronizada:

<!--en:0a53831d-->
- **Convergência de Euler de primeira ordem:** passar de $10$ para $50$ saltos (passo $5\times$ mais fino) reduz o erro de contração gaussiana em $4.7\times$ ($1 - 0.832 = 0.168 \to 1 - 0.964 = 0.036$) e reduz a discrepância nos pontos finais da mistura de cerca de $0.08$ para cerca de $0.015$.

<!--en:a6df0def-->
::: {.slide title="O DDIM com Escores por Mínimos Quadrados Recupera os Pesos das Modas"}

<!--en:89b09f02-->
[Aprendizado Multinível de Ponta a Ponta]{.kicker}

<!--en:f2e9fb3a-->
Ajustando nosso modelo linear de 17 atributos por mínimos quadrados com regularização ridge em cada um dos $50$ níveis de ruído visitados por um amostrador DDIM de 50 saltos na mistura assimétrica $0.8 / 0.2$:

<!--en:d7086db5-->
**A regressão multinível resolve a ponderação das modas:** onde Langevin em nível único com o escore *exato* deixou $48\%$ das amostras na moda leve, o DDIM de 50 saltos com escores *ajustados por mínimos quadrados* recupera os verdadeiros $20\%$ de massa da moda leve com precisão de um ou dois centésimos e acompanha a trajetória do DDIM com escore exato até uma distância KS de poucos centésimos.

<!--en:0f3c9b85-->
::: {.slide title="Orientação por Classificador e Livre de Classificador via Regra de Bayes"}

<!--en:a4a59926-->
[Direcionamento Condicional]{.kicker}

<!--en:79cc1b91-->
Pela regra de Bayes, $\nabla\log p_t(y \mid \mathbf{x}) = \mathbf{s}_y - \mathbf{s}_\varnothing$. A **orientação livre de classificador (CFG)** amplifica essa diferença de classe pela escala de orientação $\gamma \ge 1$:

<!--en:9aea8e3c-->
- **Cota de curvatura violada ($\gamma > 1$):** quando $\gamma$ é grande, $-\nabla^2\log\tilde{p}_t$ ultrapassa a cota universal $1/\sigma_t^2$ de qualquer densidade com ruído verdadeira, estreitando e deslocando a moda final para fora.

<!--en:3d9a63eb-->
::: {.slide title="Medindo o Deslocamento da Moda sob Altas Escalas de Orientação"}

<!--en:dd02b6e1-->
[Experimento de Orientação]{.kicker}

<!--en:29f62c69-->
Executando a cadeia reversa ancestral de 1000 passos em direção à moda direita ($y = \mathcal{N}(+0.970, 0.243^2)$) para escalas de orientação $\gamma \in \{1, 3, 10\}$:

<!--en:dc29e42e-->
Em $\gamma = 1$ (regra de Bayes exata), a cadeia recupera exatamente a média da classe $0.970$ e o desvio padrão $0.243$. Em $\gamma = 3$ e $\gamma = 10$, a extrapolação linear empurra as amostras *para longe* da moda esquerda oposta, deslocando a média final para fora até $1.03$ e $1.08$.

<!--en:54fd97ba-->
::: {.slide title="Teste de Conceitos: Score Matching, DDIM e Orientação"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:00903f92-->
Teste sua compreensão sobre score matching e amostradores de difusão:

<!--en:8dfdd261-->
1. **Perda não nula do DSM:** você treina uma rede de escore de alta capacidade em dados de dimensão $d = 100$ no nível de ruído $\sigma = 0.1$, e a perda do DSM $2J_{\text{DSM}}$ estabiliza perto de $9{,}800$. Essa perda elevada indica subajuste?

<!--en:c5957d32-->
2. **Removedor de ruído de Tweedie:** dada uma observação ruidosa $\tilde{\mathbf{x}}$ na escala de ruído $\sigma = 0.5$ em que o escore aprendido vale $\mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = (+4, -2)$, qual é a estimativa MMSE $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$?

<!--en:3a916364-->
3. **Combinação linear na CFG:** na orientação livre de classificador com escala $\gamma = 7.5$, quais pesos são atribuídos ao escore condicional $\mathbf{s}_y$ e ao escore incondicional $\mathbf{s}_\varnothing$?

<!--en:557b98b6-->
**Respostas:**

<!--en:1b79ae84-->
1. **Não.** Pelo lema de regressão, o piso irredutível do risco de Bayes é $\frac{d}{\sigma^2} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = \frac{100}{0.01} - \mathbb{E}\|\nabla\log p_\sigma\|^2 = 10{,}000 - \mathbb{E}\|\nabla\log p_\sigma\|^2$. Uma perda de $9{,}800$ pode corresponder a um ajuste globalmente ótimo.

<!--en:e7974a6b-->
2. Pela fórmula de Tweedie, $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2 \mathbf{s}_{\boldsymbol{\theta}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + 0.25\,(4, -2) = \tilde{\mathbf{x}} + (1, -0.5)$.

<!--en:dee76533-->
3. $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y = -6.5\,\mathbf{s}_\varnothing + 7.5\,\mathbf{s}_y$ (uma extrapolação linear além de $\mathbf{s}_y$, afastando-se de $\mathbf{s}_\varnothing$).

<!--en:0e956392-->
::: {.slide title="Resumo: Score Matching e Amostradores de Difusão"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:ac413e33-->
| Método / teorema | Fórmula matemática | Papel e características práticas |

<!--en:274f0faa-->
| **Identidade de Hyvärinen (ISM)** | $\mathbb{E}_p\big[\frac{1}{2}\|\mathbf{s}_{\boldsymbol{\theta}}\|^2 + \nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}\big] + C$ | Remove o termo desconhecido $\nabla\log p$, mas custa $O(d)$ passagens reversas para $\nabla\cdot\mathbf{s}_{\boldsymbol{\theta}}$ |

<!--en:a38de083-->
| **Teorema de Vincent (DSM)** | $\frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol{\epsilon}}\big\|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) + \boldsymbol{\epsilon}/\sigma_t\big\|^2$ | Regressão sem traço contra $-\boldsymbol{\epsilon}/\sigma_t$; o piso ótimo vale $\frac{d}{\sigma_t^2} - \mathbb{E}\|\nabla\log p_t\|^2$ |

<!--en:8979db5a-->
| **Fórmula de Tweedie** | $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\nabla\log p_\sigma(\tilde{\mathbf{x}})$ | Converte qualquer preditor de escore ou ruído no removedor de ruído MMSE do ponto limpo |

<!--en:f5b8f8ac-->
| **Processo direto e perda do DDPM** | $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon}$, $w(t) = \sigma_t^2$ | Transições discretas exatas da EDE VP; o peso $\sigma_t^2$ cancela o piso $1/\sigma_t^2$ |

<!--en:47d4fb7d-->
| **Salto determinístico do DDIM** | $\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar{\sigma}_{t'} - \bar{\sigma}_t)\boldsymbol{\epsilon}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$ | Euler explícito sobre a EDO de fluxo de probabilidade VP nas coordenadas $(\bar{\sigma}, \bar{\mathbf{x}})$ |

<!--en:31944f5b-->
| **Orientação livre de classificador** | $\tilde{\mathbf{s}} = (1 - \gamma)\mathbf{s}_\varnothing + \gamma\mathbf{s}_y$ | Amplifica a direção da classe via regra de Bayes; $\gamma > 1$ viola a cota de curvatura $1/\sigma_t^2$ |
