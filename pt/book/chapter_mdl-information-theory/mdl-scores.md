<!--en:49cd66f0-->
# Comparações Baseadas em Escore

<!--en:f73ee0d3-->
Uma camada softmax transforma dez logits em probabilidades exponenciando-os e dividindo pela soma deles, e ninguém pensa duas vezes sobre essa soma. Agora imagine permitir que uma rede neural atribua uma pontuação não a dez classes, mas a cada entrada possível. Por convenção, o sinal é invertido: a rede produz uma energia $E(\mathbf{x})$ baixa para entradas plausíveis (em que um logit seria alto) e alta para entradas implausíveis, definindo uma densidade proporcional a $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$. A soma sobre dez classes torna-se uma integral sobre todas as entradas possíveis, $Z = \int \tilde{q}(\mathbf{x})\, d\mathbf{x}$, que em altas dimensões é completamente intratável. Um *modelo baseado em energia* desse tipo consegue nos dizer quão plausível uma entrada é em relação a outra, mas não sua probabilidade real.

<!--en:8b06a213-->
Nenhuma das comparações entre distribuições que desenvolvemos até aqui dá conta dessa situação. A máxima verossimilhança requer a densidade normalizada $q = \tilde{q}/Z$. Métodos baseados em amostras, sejam construídos a partir de um crítico (:numref:`sec_mdl-f-gan-dual`), de um kernel ou de um plano de transporte (:numref:`sec_mdl-test-functions-transport`), evitam $Z$, mas exigem sortear amostras do modelo, e uma função de energia não entrega amostras prontas. Cada amostra precisa ser gerada por um longo passeio aleatório que dá muitos pequenos passos ruidosos em direção a energias mais baixas, com cada passo exigindo um gradiente através da rede (:numref:`sec_mdl-langevin-sampling`).

<!--en:cd2e061c-->
Calcular um único gradiente, porém, é barato: custa apenas uma passagem reversa e revela-se tudo de que precisamos. O gradiente de $\log \tilde{q}$ em relação à entrada $\mathbf{x}$, que mede a inclinação da log-densidade, elimina $Z$ por completo porque uma constante tem inclinação zero. Esse gradiente é chamado de *escore*, e nesta seção comparamos distribuições usando apenas escores. A diferença quadrática média entre dois escores fornece o objetivo do score matching, que fundamenta os modelos de difusão (:numref:`chap_diffusion`). Contudo, comparar inclinações traz um ponto cego importante que qualquer pessoa treinando um modelo baseado em escore deve compreender: como uma inclinação é puramente local, ela não consegue enxergar como a massa de probabilidade se divide entre modos distantes entre si. Mediremos exatamente o tamanho dessa cegueira.

<!--en:41157235-->
Como nas seções anteriores, $P$ denota a distribuição dos dados, que observamos apenas por meio de amostras, e $Q$ denota o modelo, que agora conhecemos apenas por meio de seu escore $s_Q$. Fazemos duas perguntas centrais: o que uma diferença de inclinações nos diz sobre duas distribuições (e o que ela deixa escapar), e como podemos comparar inclinações se os dados, um conjunto finito de pontos, não têm inclinação alguma? A :numref:`sec_mdl-score-matching` apoia-se diretamente nessas duas respostas. Exploramos ainda uma terceira questão — como testar se uma amostra veio de um modelo do qual não conseguimos amostrar —, que pode ser pulada em uma primeira leitura. Por fim, reunimos todas as comparações deste capítulo em uma tabela de objetivos de treinamento acompanhada de orientações práticas para escolher entre eles.

<!--en:3ff466c4-->
Nossos exemplos recorrentes são gaussianas unidimensionais e misturas de duas gaussianas. Começamos com três pequenas funções auxiliares: `log_components` e `log_mix` avaliam de forma estável a log-densidade de uma mistura gaussiana fatorando o maior termo para que as caudas não sofram underflow (:numref:`subsec_mdl-stable-softmax`), e `kl` calcula a divergência KL entre duas densidades em uma grade, em nats.

<!--en:dce25bcd-->
## O Escore e a Divergência de Fisher

<!--en:c442c349-->
### O Escore

<!--en:c7d0ebac-->
Em cada ponto do espaço, o escore responde a uma pergunta geométrica simples: em que direção a densidade cresce, e com que inclinação? Formalmente, para uma distribuição $P$ com densidade diferenciável $p$, o **escore** é o gradiente da log-densidade *em relação ao ponto de dados*:

<!--en:1d394a27-->
Tenha cuidado para não confundir isso com a estatística clássica, na qual “escore” refere-se ao gradiente da log-verossimilhança em relação aos *parâmetros* (:numref:`sec_mdl-maximum_likelihood`); aqui, diferenciamos em relação a $\mathbf{x}$. Para uma gaussiana unidimensional $\mathcal{N}(\mu, \sigma^2)$, o escore é simplesmente

<!--en:1573d98d-->
que age como uma mola puxando $x$ de volta em direção à média $\mu$ com rigidez $1/\sigma^2$. Para uma mistura $p = \sum_k w_k\, p_k$, aplicar a regra da cadeia fornece $s(x) = \sum_k r_k(x)\, s_k(x)$, em que $r_k(x) = w_k p_k(x) / p(x)$ é a probabilidade a posteriori, ou *responsabilidade*, de que $x$ tenha vindo da componente $k$. Cada ponto sente, portanto, uma combinação ponderada das molas das componentes. Perto de qualquer modo, a responsabilidade desse modo é próxima de $1$, de modo que o ponto sente apenas a mola daquele modo; ao longo do vale entre modos, as responsabilidades transferem suavemente o controle de um atrator ao seguinte, como ilustrado na :numref:`fig_mdl-score-field`. Implementamos essa fórmula diretamente a seguir, calculando as responsabilidades no espaço logarítmico para estabilidade numérica.

<!--en:9dfb0f56-->
![O campo de escore de uma mistura gaussiana de duas componentes. As setas mostram o gradiente da log-densidade: perto de cada modo, o campo age como uma mola puxando em direção à média daquele modo e, ao longo do vale entre os modos, as responsabilidades transferem os pontos de um atrator ao outro. Contornos de densidade aparecem ao fundo para referência.](../img/mdl-it-score-field.svg)

<!--en:dc3df66e-->
O que torna o escore tão útil para modelos baseados em energia é o fato de ignorar qualquer constante de normalização. Se $q(\mathbf{x}) = \tilde{q}(\mathbf{x}) / Z$, então

<!--en:b6ee908d-->
porque $Z$ não depende de $\mathbf{x}$. Por exemplo, a densidade quártica não normalizada $\tilde{q}(x) = e^{-x^4/4}$ tem escore $-x^3$, e podemos avaliá-lo em toda parte sem jamais precisar saber que $Z \approx 2.56$.

<!--en:da560fc6-->
### A Divergência de Fisher

<!--en:7986d107-->
Como os escores descartam $Z$, qualquer comparação construída a partir deles aplica-se diretamente a modelos não normalizados. A escolha mais natural é a diferença quadrática média entre os dois campos de escore tomada em média sob os dados, conhecida como **divergência de Fisher**:

<!--en:7fd99530-->
Claramente $D_{\textrm{F}}(P\|Q) \geq 0$, e trata-se de uma divergência genuína, igual a zero se e somente se $P = Q$ (:numref:`sec_mdl-what-is-a-divergence`), desde que ambas as densidades sejam estritamente positivas em uma mesma região conexa. Em uma região conexa, escores coincidentes forçam $\log p - \log q$ a ser constante e, como ambas as densidades devem integrar $1$, essa constante precisa ser zero.

<!--en:878951da-->
Comparar duas gaussianas revela uma diferença importante entre a divergência de Fisher e a divergência KL. Quando ambas as distribuições têm variância $\sigma^2$ e suas médias estão separadas por uma distância $\Delta$, seus escores diferem pela constante $\Delta/\sigma^2$ em todo $x$, logo

<!--en:66024ad3-->
usando a fórmula da KL gaussiana da :numref:`sec_mdl-information_theory`. Quando $\sigma = 1$, os dois valores coincidem. Agora reescalone a coordenada $x$ por um fator de $2$, dobrando tanto $\Delta$ quanto $\sigma$: a divergência KL permanece inalterada, ao passo que a divergência de Fisher cai para um quarto de seu valor anterior. Ao contrário da divergência KL, que é adimensional (medida em nats), a divergência de Fisher tem unidades de $1/x^2$, como deve ter uma inclinação ao quadrado. Seu valor numérico depende, portanto, da escala dos dados, de modo que uma perda de score matching em um conjunto de dados não pode ser comparada diretamente com a perda em outro, nem interpretada como um orçamento de codificação em nats. O Exercício :exref:`ex_mdl-divergences-distances-fisher-stein`a desenvolve o caso de variâncias desiguais.

<!--en:2ed2c400-->
### Pesos de Mistura de Modos Distantes

<!--en:042641f7-->
A esperança na :eqref:`eq_mdl-fisher-div-def` toma a média de uma diferença de inclinações sob a distribuição dos dados $P$. Quando os dados possuem múltiplos modos bem separados, esses dois ingredientes combinam-se mal. Considere duas misturas construídas exatamente com as mesmas componentes gaussianas, mas com pesos de mistura trocados:

<!--en:295c480a-->
Como distribuições, essas duas misturas estão distantes. Uma vez que os modos estejam bem separados, sua divergência KL aproxima-se daquela dos vetores discretos de pesos $(0.7, 0.3)$ e $(0.3, 0.7)$, que vale $0.7 \log\tfrac{7}{3} + 0.3 \log\tfrac{3}{7} = 0.339$ nats, independentemente do quão grande $m$ se torne.

<!--en:d273abe4-->
Seus escores, entretanto, mal diferem. Perto de qualquer um dos modos, a responsabilidade daquele modo é próxima de $1$ em *ambas* as misturas, de modo que ambos os campos de escore reduzem-se à mola daquele modo. Explicitamente (conforme deduzido no Exercício :exref:`ex_mdl-divergences-distances-score-blindness`b), o escore de $P_w$ é

<!--en:a8f5547d-->
Essa expressão comporta-se como a mola $-(x + m)$ bem à esquerda, como a mola $-(x - m)$ bem à direita e faz a transição entre elas perto de $x = c_w/m$. Note que o peso de mistura $w$ entra *apenas* por meio da posição dessa transição. Em $m = 5$, a transição situa-se em $x = 0.085$ para $w = 0.7$ e em $x = -0.085$ para $w = 0.3$, bem no meio do vale vazio entre os dois modos, região em que a densidade vale $e^{-m^2/2}/\sqrt{2\pi} \approx 1.5 \times 10^{-6}$. Os dados quase nunca visitam o único lugar em que os dois escores discordam. Calculemos ambas as divergências por quadratura à medida que $m$ cresce; esperamos que a divergência KL permaneça próxima de $0.339$ nats enquanto a divergência de Fisher colapsa aproximadamente como $e^{-m^2/2}$.

<!--en:affe2025-->
Como esperado, a divergência KL estabiliza-se em $0.339$ nats enquanto a divergência de Fisher despenca mais de quatro ordens de grandeza, de cerca de $0.1$ para aproximadamente $4 \times 10^{-6}$. Em $m = 5$, ela é da ordem de $e^{-m^2/2} = e^{-12.5} \approx 4 \times 10^{-6}$, exatamente como o vale quase vazio previa. Uma perda construída puramente a partir de escores não consegue enxergar como a massa de probabilidade se divide entre modos distantes. Foi por isso que insistimos anteriormente em uma região *conexa*: em duas regiões desconexas, escores idênticos permitem que $\log p - \log q$ assuma uma constante diferente em cada região. Consequentemente, um modelo treinado pela minimização da divergência de Fisher pode acertar a localização e a forma de cada modo e, ainda assim, alocar $30\%$ de sua massa onde os dados alocam $70\%$ :cite:`Wenliang.Kanagawa.2020`.

<!--en:49f4f657-->
Felizmente, adicionar ruído preenche o vale. Se adicionarmos ruído gaussiano independente de desvio padrão $2$ a ambas as misturas, a variância de cada componente cresce de $1$ para $5$. Modos que estavam separados por dez desvios padrão passam a estar separadas por apenas $4.5$ desvios padrão, elevando a densidade no vale de $1.5 \times 10^{-6}$ para cerca de $0.015$. Agora os dados de fato visitam a região em que os dois escores discordam (o Exercício :exref:`ex_mdl-divergences-distances-score-blindness`c quantifica esse ganho). Essa é uma das principais razões pelas quais modelos de difusão perturbam os dados com ruído em múltiplas escalas antes de alinhar os escores; a :numref:`sec_diffusion-denoising` mede exatamente esse ponto cego em redes neurais treinadas.

<!--en:bff47777-->
## A Identidade de Stein

<!--en:368973b1-->
A divergência de Fisher sofre de um segundo obstáculo, ainda mais imediato: ela depende de $s_P$, o escore da distribuição dos dados, mas só observamos os dados como amostras. Um conjunto finito de pontos não tem inclinação. Para ver onde $s_P$ entra, expandamos o quadrado em uma dimensão:

<!--en:b9f2fff3-->
O terceiro termo é uma esperança sobre os dados de uma função fornecida pelo modelo, logo podemos estimá-lo diretamente a partir de amostras. O primeiro termo não depende de $Q$ de modo algum, sendo portanto uma constante irrelevante ao ajustar ou ranquear modelos. Todo o problema reside no termo cruzado central, no qual o escore desconhecido dos dados multiplica o escore do modelo. Notavelmente, uma única identidade satisfeita por toda densidade suave elimina esse termo cruzado por completo. Enunciamo-la e demonstramo-la para uma densidade unidimensional e, em seguida, colocamo-la em ação duas vezes: primeiro sobre a distribuição dos dados para remover o termo cruzado e, segundo, sobre a distribuição do modelo para testar se uma amostra veio de $Q$.

<!--en:a09f87b1-->
**Proposição (identidade de Stein).** *Seja $p > 0$ uma densidade diferenciável em $\mathbb{R}$ com escore $s = (\log p)'$, e seja $g$ diferenciável com $g(x)\, p(x) \to 0$ quando $x \to \pm\infty$, $\mathbb{E}_p|g'| < \infty$ e $\mathbb{E}_p|g\, s| < \infty$. Então*

<!--en:6c7530d9-->
**Demonstração.** Por definição, $s = p'/p$, logo $p' = s\, p$. Integrar por partes (:numref:`subsec_mdl-integration-by-parts`) fornece

<!--en:dc2395f0-->
em que o termo de fronteira se anula e ambas as integrais convergem pelas hipóteses sobre $g$. $\blacksquare$

<!--en:d294f4e4-->
Para a distribuição normal padrão, $s(x) = -x$, e a identidade de Stein escreve-se $\mathbb{E}[g'(X)] = \mathbb{E}[X g(X)]$. Escolher $g(x) = x$, por exemplo, fornece imediatamente $\mathbb{E}[X^2] = 1$. Esse caso gaussiano é o lema de Stein :cite:`Stein.1981`, e a forma geral deve-se a :cite:`Stein.1986`. O que torna a identidade tão poderosa é o fato de converter o conhecimento de uma inclinação em uma equação sobre esperanças, e esperanças são justamente o que amostras conseguem estimar.

<!--en:22b6e53e-->
### Score Matching

<!--en:918639eb-->
Suponha que a distribuição dos dados $P$ possua uma densidade suave, ainda que vejamos apenas amostras dela. Aplicar a identidade de Stein a $P$ (com $s = s_P$) e escolher o escore do modelo como função de teste ($g = s_Q$) fornece $\mathbb{E}_P[s_Q' + s_Q\, s_P] = 0$. O termo cruzado na :eqref:`eq_mdl-fisher-expanded` torna-se, portanto, $-\mathbb{E}_P[s_Q']$, eliminando $s_P$ por completo:

<!--en:3aa239e1-->
A integração por partes transferiu a derivada dos dados, que não têm nenhuma, para o modelo. Como o termo final $\tfrac{1}{2}\mathbb{E}_P[s_P^2]$ é o mesmo para todo modelo, minimizar a divergência de Fisher equivale a minimizar a primeira esperança: uma média sobre os pontos de dados de grandezas que o próprio modelo fornece, sem exigir nem $Z$ nem $s_P$. Esse procedimento é chamado de *score matching*; :citet:`Hyvarinen.2005` o introduziu especificamente para ajustar modelos não normalizados, demonstrando-o em patches de imagens naturais.

<!--en:1617dc64-->
Nossa quártica não normalizada da :numref:`sec_mdl-fisher-divergence` mostra com que clareza isso funciona na prática. Introduza um parâmetro de escala $\theta > 0$ via $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$, o que fornece $s_Q(x) = -\theta x^3$ e $s_Q'(x) = -3\theta x^2$. Escrevendo uma barra para a média amostral sobre os dados, a parte dependente do modelo na :eqref:`eq_mdl-score-matching-line` é estimada por uma quadrática simples em $\theta$:

<!--en:43290b1d-->
Apenas dois momentos amostrais ajustam o parâmetro, sem jamais integrar $e^{-\theta x^4/4}$. A máxima verossimilhança requer $Z(\theta)$ e conduz a um estimador diferente (Exercício :exref:`ex_mdl-scores-unnormalized-quartic`), embora para um modelo gaussiano os dois estimadores coincidam (Exercício :exref:`ex_mdl-scores-gaussian-score-matching`).

<!--en:bbe7e83e-->
Em uma dimensão, $s_Q'$ é apenas uma única derivada extra. Em $\mathbb{R}^n$, contudo, ela torna-se o traço da jacobiana, uma soma de $n$ segundas derivadas (uma por coordenada), transformando a única passagem reversa que calculou o escore em $n$ passagens reversas, o que é caro demais para imagens. A :numref:`sec_mdl-score-matching` estende o score matching a $\mathbb{R}^n$, mostra como adicionar ruído aos dados evita o cálculo dessas segundas derivadas e deduz a perda de treinamento dos modelos de difusão a partir desse resultado.

<!--en:614d41d7-->
### Um Teste para Amostras

<!--en:ce40aaaa-->
A identidade de Stein também funciona na direção oposta: para testar se uma dada amostra veio de um modelo $Q$. Aplicada ao próprio modelo, a identidade afirma que, para toda função de teste válida $g$, a grandeza $g' + g\, s_Q$ tem média zero sob $Q$. O operador linear que leva $g$ em $g' + g\, s_Q$ é chamado de *operador de Stein* de $Q$. Se a média amostral de $g' + g\, s_Q$ estiver longe de zero para alguma $g$, temos evidência de que a amostra não foi sorteada de $Q$. Repare no que essa verificação exige: apenas o escore do modelo avaliado nos pontos da amostra, sem constante de normalização $Z$ e sem amostras do modelo.

<!--en:081a9594-->
Quanto uma única função de teste consegue detectar? Seja o modelo $Q = \mathcal{N}(0, 1)$, cujo escore é $-x$, de modo que o operador de Stein leva $g$ em $g'(x) - x\, g(x)$. Escolher $g(x) = 1$ produz $-x$, que verifica a média amostral; escolher $g(x) = x$ produz $1 - x^2$, que compara o segundo momento com $1$. Como terceira escolha sem interpretação simples em termos de momentos, testemos $g(x) = \sin x$. A seguir, sorteamos $200{,}000$ pontos de três fontes: o modelo verdadeiro $\mathcal{N}(0, 1)$, uma distribuição deslocada $\mathcal{N}(0.5, 1)$ e uma distribuição alargada $\mathcal{N}(0, 4)$, imprimindo cada média de teste ao lado de seu erro padrão. Pelos dois primeiros momentos apenas, esperamos $-0.5$ e $1 - 1.25 = -0.25$ na amostra deslocada, e $0$ e $1 - 4 = -3$ na amostra alargada.

<!--en:a620ead4-->
Na amostra do próprio modelo, cada média cai a poucos erros padrão de zero. As três funções de teste detectam prontamente a amostra deslocada, reportando cerca de $-0.50$, $-0.25$ e $-0.15$. A amostra alargada conta outra história: como sua média continua sendo zero, $g = 1$ reporta um valor próximo de zero (na casa de um centésimo), deixando escapar completamente um erro de quatro vezes na variância. Apenas $g(x) = x$ (perto de $-3$) e $g(x) = \sin x$ (perto de $-0.4$) acusam a discrepância. Qualquer função de teste individual sonda apenas um aspecto da amostra, e uma distribuição errada pode facilmente concordar com o modelo naquele aspecto.

<!--en:ac982d5e-->
Para ver por que $g = 1$ detecta o deslocamento mas perde a variância, note que qualquer distribuição suave de dados $P$ satisfaz sua própria identidade de Stein, $\mathbb{E}_P[g'] = -\mathbb{E}_P[g\, s_P]$. Substituir isso na esperança de Stein do modelo fornece

<!--en:191998b9-->
Assim, a média de teste é simplesmente a diferença entre os dois escores, ponderada por $g$. Para a amostra deslocada, essa diferença entre escores é a constante $-x + (x - 0.5) = -0.5$, que $g = 1$ captura por completo. Para a amostra alargada, a diferença entre escores é $-x + x/4 = -\tfrac{3}{4}x$, uma função ímpar cuja integral contra qualquer densidade simétrica é zero quando ponderada por $g = 1$. Nenhuma função de teste isolada pode estar correlacionada com todas as diferenças possíveis entre escores.

<!--en:1e159305-->
## A Discrepância de Stein via Kernel

<!--en:c89a8cd4-->
Como uma única função de teste verifica apenas uma propriedade, fazemos o que a :numref:`sec_mdl-ipm-mmd` fez para a discrepância média máxima (MMD): testamos sobre toda uma família de funções de uma só vez, a saber, todas as funções na bola unitária de um espaço de características de kernel reprodutor, e tomamos a maior violação. Notavelmente, esse supremo sobre infinitas funções de teste reduz-se mais uma vez a uma forma fechada construída a partir de avaliações do kernel em pares de pontos de dados.

<!--en:a463be8a-->
Seja $\mathcal{A}_Q$ o operador de Stein de $Q$, definido por $(\mathcal{A}_Q g)(x) = g'(x) + s_Q(x)\, g(x)$. A identidade de Stein afirma que $\mathbb{E}_Q[\mathcal{A}_Q g] = 0$, de modo que medimos quão fortemente $P$ viola a identidade do modelo por $\sup_g \mathbb{E}_P[\mathcal{A}_Q g]$.

<!--en:6511f9b5-->
Considere funções de teste da forma $g(x) = \langle \mathbf{w}, \boldsymbol{\varphi}(x) \rangle$ com mapa de características $\boldsymbol{\varphi}$ e $\|\mathbf{w}\| \leq 1$. Por linearidade, o operador de Stein atua diretamente sobre as características: $(\mathcal{A}_Q g)(x) = \langle \mathbf{w}, \boldsymbol{\psi}(x) \rangle$, em que $\boldsymbol{\psi} = \boldsymbol{\varphi}' + s_Q\, \boldsymbol{\varphi}$. Pela desigualdade de Cauchy–Schwarz, o supremo de $\langle \mathbf{w}, \mathbb{E}_P[\boldsymbol{\psi}] \rangle$ sobre a bola unitária é simplesmente $\big\| \mathbb{E}_P[\boldsymbol{\psi}] \big\|$. Elevar essa norma ao quadrado fornece $\mathbb{E}\langle \boldsymbol{\psi}(x), \boldsymbol{\psi}(x') \rangle$ para dois sorteios independentes $x, x' \sim P$. Expandir o produto interno produz quatro termos, cada um expresso em função do kernel $k(x, x') = \langle \boldsymbol{\varphi}(x), \boldsymbol{\varphi}(x') \rangle$ e de suas derivadas parciais:

<!--en:ce6796b7-->
Reunir esses quatro termos com os pesos dados pelo escore define o **kernel de Stein** de $Q$:

<!--en:331c1efb-->
A **discrepância de Stein via kernel** (KSD) ao quadrado é então a esperança do kernel de Stein sobre dois sorteios independentes dos dados:

<!--en:5ff25df0-->
Como essa esperança depende apenas de $P$, uma amostra $x_1, \ldots, x_N$ de $P$ fornece o estimador não viesado

<!--en:188f3662-->
a mesma média entre pares fora da diagonal usada para a MMD. Em estatística, uma média dessa forma sobre tuplas distintas é chamada de estatística U, daí o nome da função `ksd2_ustat` a seguir.

<!--en:c96d0938-->
Para entender o que a KSD realmente mede, aplique a :eqref:`eq_mdl-stein-score-diff` a cada coordenada de $\boldsymbol{\varphi}$. Isso produz $\mathbb{E}_P[\boldsymbol{\psi}] = \mathbb{E}_P[(s_Q - s_P)\, \boldsymbol{\varphi}]$, e elevar a norma ao quadrado fornece

<!--en:3d84ef59-->
Assim, a KSD é uma parente suavizada por kernel da divergência de Fisher $D_{\textrm{F}}(P\|Q)$: em vez de elevar ao quadrado a diferença entre escores em cada ponto individualmente, ela multiplica a diferença entre escores ao longo de pares de pontos de dados ponderados por $k(x, x')$. Infelizmente, isso significa que a KSD herda o ponto cego aos pesos dos modos, e o torna ainda pior. Para as misturas separadas da :numref:`sec_mdl-fisher-divergence`, *ambos* os pontos de um par precisam agora cair no vale vazio em que os escores diferem, de modo que $\mathrm{KSD}^2$ decai aproximadamente como $e^{-m^2}$, o quadrado da taxa da divergência de Fisher (Exercício :exref:`ex_mdl-divergences-distances-score-blindness`e).

<!--en:34dee076-->
Quando ambos os escores são conhecidos, a :eqref:`eq_mdl-ksd-score-diff` permite prever o valor populacional exato. Sejam os dados $P = \mathcal{N}(0, 1)$, e testemo-los contra três modelos candidatos. Contra o modelo verdadeiro $\mathcal{N}(0, 1)$, a diferença entre escores se anula e $\mathrm{KSD}^2 = 0$. Contra o modelo deslocado $\mathcal{N}(1, 1)$, a diferença entre escores vale $-(x - 1) - (-x) = 1$ em toda parte, logo $\mathrm{KSD}^2 = \mathbb{E}[k(X, X')]$. Para o kernel RBF $k(x, x') = e^{-(x - x')^2/(2\ell^2)}$ com escala de comprimento $\ell$, essa é a mesma integral gaussiana que encontramos na :numref:`sec_mdl-ipm-mmd`: como $X - X' \sim \mathcal{N}(0, 2)$, a esperança é igual a $(1 + 2/\ell^2)^{-1/2}$, o que em $\ell = 1$ fornece $\mathrm{KSD}^2 = 1/\sqrt{3} \approx 0.577$.

<!--en:f2600f95-->
Nosso terceiro candidato é a quártica não normalizada $\tilde{q}(x) = e^{-x^4/4}$ da :numref:`sec_mdl-fisher-divergence`, cuja constante de normalização nunca precisamos conhecer. Seu escore é $-x^3$, tornando a diferença entre escores igual a $x - x^3$; a integral dupla resultante na :eqref:`eq_mdl-ksd-score-diff` não possui forma fechada elementar, de modo que `ksd2_population` a seguir avalia-a por quadratura em uma grade (o que só podemos fazer aqui porque conhecemos a densidade verdadeira dos dados em nosso experimento sintético).

<!--en:b5a7cbf1-->
Para o kernel RBF unidimensional, as derivadas na :eqref:`eq_mdl-stein-kernel` são $\partial_{x'} k = \frac{x - x'}{\ell^2}\, k$, $\partial_x k = -\frac{x - x'}{\ell^2}\, k$ e $\partial_x \partial_{x'} k = \big(\frac{1}{\ell^2} - \frac{(x - x')^2}{\ell^4}\big)\, k$. No código a seguir, `dk_dy` é a derivada em relação ao segundo argumento e `kappa` armazena a matriz de valores $k_Q(x_i, x_j)$. Testamos uma única amostra de $2{,}000$ pontos de $\mathcal{N}(0, 1)$ contra os três modelos, passando a `ksd2_ustat` nada além da função escore de cada modelo.

<!--en:a1b6bdd1-->
Contra o modelo verdadeiro, a estimativa fica a poucos milésimos de zero (podendo até ser ligeiramente negativa, como ocorre com qualquer estimador não viesado de zero). Contra o modelo deslocado, ela cai perto do valor previsto $1/\sqrt{3} \approx 0.58$, tipicamente dentro de cerca de $0.1$. Contra a quártica, fica na casa de alguns décimos, claramente distante de zero. Aqui o valor populacional é $0.32$, embora uma única amostra possa facilmente errá-lo por $0.1$ ou mais porque o escore cúbico $-x^3$ cresce rapidamente nas caudas, permitindo que meia dúzia de pontos extremos domine a média.

<!--en:2c6f510f-->
Observe que, ao longo dos três testes, apenas a função escore mudou. A amostra de dados permaneceu fixa, nunca amostramos de modelo algum e a constante de normalização $Z \approx 2.56$ da quártica jamais apareceu no código.

<!--en:5ecc251f-->
Com o kernel RBF, um valor populacional igual a zero é confiável: para densidades de dados suaves sob condições brandas de regularidade sobre os escores, $\mathrm{KSD}^2(P, Q) = 0$ se e somente se $P = Q$ :cite:`Liu.Lee.Jordan.2016,Chwialkowski.Strathmann.Gretton.2016`. Ainda assim, nosso exemplo de duas misturas serve de alerta útil: “não nulo em teoria” não impede que o valor seja astronomicamente pequeno para distribuições muito distantes entre si.

<!--en:b6703a37-->
Estender a KSD a $\mathbb{R}^n$ muda apenas a notação: $g$ torna-se um campo vetorial, o operador de Stein passa a ser $s_Q^\top g + \nabla \cdot g$, os produtos escalares na :eqref:`eq_mdl-stein-kernel` tornam-se produtos internos vetoriais e o último termo passa a ser $\sum_i \partial_{x_i} \partial_{x'_i} k$. Na prática, a KSD serve como teste de aderência para modelos não normalizados e como diagnóstico para amostradores MCMC. Aplicar o operador de Stein ao próprio kernel também fornece uma direção determinística de atualização que empurra partículas em direção a $Q$, um algoritmo conhecido como descida de gradiente variacional de Stein :cite:`Liu.Wang.2016`. Nenhum dos objetivos de treinamento deste livro utiliza a KSD diretamente.

<!--en:5598e5d6-->
## Objetivos de Treinamento e Suas Divergências

<!--en:0e658cf2-->
Ao longo das duas seções anteriores construímos três grandes famílias de comparações entre distribuições, e esta seção acrescentou duas comparações baseadas em escore. A :numref:`fig_mdl-divergence-taxonomy` mapeia as três famílias e as divergências que elas compartilham. Ela omite a divergência de Fisher, que fica fora das três famílias, bem como a KSD: embora a KSD tenha a forma de uma métrica de probabilidade integral (um supremo sobre funções de teste), sua classe de teste depende do escore do modelo e, portanto, muda com $Q$.

<!--en:4a9da3c7-->
![As famílias de razão, de funções de teste e de transporte e seus membros compartilhados. As f-divergências tomam a média de uma função convexa da razão de densidades, as métricas de probabilidade integral maximizam diferenças de médias sobre uma classe de funções de teste e as distâncias de transporte ótimo medem o custo mínimo de mover massa. A variação total pertence às duas primeiras famílias e a distância de Wasserstein-1 às duas últimas. (A variação total também é um custo de transporte que cobra 1 para mover massa por qualquer distância não nula, omitido do diagrama por clareza.) Os nomes em caixas são métricas; JS e a divergência de Hellinger ao quadrado $d_{\mathrm{H}}^2$ são quadrados de métricas.](../img/mdl-it-divergence-taxonomy.svg)

<!--en:e829a530-->
A :numref:`tab_mdl-divergence-objectives` organiza os objetivos de treinamento construídos sobre essas comparações. Para cada objetivo, a tabela lista o que ele exige do modelo e dos dados, juntamente com a divergência que minimiza no limite ideal de esperanças exatas e, para objetivos adversariais, de um crítico ótimo (a rede auxiliar treinada para distinguir amostras reais de amostras geradas na :numref:`sec_mdl-f-gan-dual`). A quarta coluna revisita o caso de teste diagnóstico que abriu a :numref:`sec_mdl-divergences-distances`: dados concentrados em um único ponto $P = \delta_0$ e amostras do modelo em $Q = \delta_d$, a uma distância $d$. Qualquer comparação que permaneça constante conforme $d$ varia deixa um modelo assim sem gradiente apontando em direção aos dados.

<!--en:bd444773-->
:Objetivos de treinamento, ordenados pelo que exigem, e as divergências que minimizam quando as médias são exatas e o crítico é ótimo. A coluna sobre massas pontuais apresenta o valor de $\delta_0$ contra $\delta_d$ com $d \neq 0$; $f(0)$ e $f'(\infty)$ são os limites de $f(u)$ em $0$ e de $f(u)/u$ no infinito, e a linha da MMD usa o kernel RBF com escala de comprimento $\ell$.

<!--en:c72b02d4-->
| O que o objetivo exige | Objetivo | Divergência | Duas massas pontuais à distância $d$ | Tratado em |

<!--en:3ea906a1-->
| densidade do modelo nos pontos de dados | máxima verossimilhança (modelos autorregressivos, fluxos) | KL direta | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:fd75d82f-->
| amostras de ambos, via crítico | GAN original | Jensen–Shannon | $\log 2$, constante | :numref:`sec_mdl-f-gan-dual` |

<!--en:4dfeef84-->
| amostras de ambos, via crítico | f-GAN | a $D_f$ escolhida | $f(0) + f'(\infty)$, constante | :numref:`sec_mdl-f-gan-dual` |

<!--en:80bec6d6-->
| amostras de ambos, sem crítico para um kernel fixo | correspondência de momentos, testes de duas amostras | MMD | $\textrm{MMD}^2 = 2 - 2e^{-d^2/(2\ell^2)}$, plana além de alguns $\ell$ | :numref:`sec_mdl-ipm-mmd` |

<!--en:0133a7ce-->
| amostras de ambos, crítico 1-Lipschitz | WGAN | $W_1$ | $d$ | :numref:`sec_mdl-optimal-transport` |

<!--en:3fa382fe-->
| amostras do modelo, densidade do modelo nelas, alvo não normalizado | inferência variacional, posteriori de VAE | KL reversa | $\infty$ | :numref:`sec_mdl-fwd-vs-rev-kl` |

<!--en:2f9d9a1f-->
| escore do modelo, amostras dos dados | score matching, modelos de difusão | Fisher | indefinida (uma massa pontual não tem escore) | :numref:`sec_mdl-fisher-divergence` |

<!--en:dec8c23b-->
| escore do modelo, amostras dos dados | testes de aderência, qualidade de amostradores | KSD | indefinida (uma massa pontual não tem escore) | :numref:`sec_mdl-ksd` |

<!--en:d8ebabde-->
Lida de cima para baixo, a tabela serve como um guia prático de decisão porque suas linhas estão ordenadas pelo que um modelo consegue fornecer. Sempre que for possível avaliar a densidade normalizada do modelo, e ela permanecer positiva onde quer que dados possam aparecer, treine por máxima verossimilhança: a KL direta precisa apenas dos dados, fornece uma estimativa amostral não viesada e penaliza deixar qualquer modo dos dados descoberto. Quando um modelo só consegue gerar amostras, há três opções. Treinar um crítico aprendido como em uma GAN (:numref:`sec_basic_gan`) é a escolha padrão para modelos apenas amostrais de dados complexos como imagens, nos quais não sabemos de antemão quais características distinguem amostras reais de geradas. Hoje esses modelos são majoritariamente geradores de um passo destilados de modelos de difusão e os decodificadores de autoencoders latentes. As desvantagens de um crítico aprendido são que a divergência estimada tem viés para baixo e achata quando o modelo está longe dos dados (:numref:`sec_mdl-f-gan-dual`). O crítico 1-Lipschitz ótimo não tem esse trecho plano, porque $W_1$ mantém inclinação constante a qualquer distância. Críticos treinados, porém, não precisam comportar-se como suas versões ótimas: no experimento da :numref:`subsec_gan_objectives_separated_start`, um crítico logístico treinado ainda apresenta inclinação em amostras geradas distantes, e um crítico $W_1$ mantido próximo à inclinação unitária pela penalidade usual de gradiente bilateral conduz seu gerador até os dados e depois passa direto por eles. Um kernel fixo evita por completo o treinamento de uma segunda rede e alcança erro de estimação $O(N^{-1/2})$ em qualquer dimensão (:numref:`sec_mdl-ipm-mmd`), tornando-o ideal para testes de duas amostras e avaliação amostral. Ele costuma ser aplicado a características aprendidas, porque a MMD de um kernel fixo enfraquece conforme a dimensão dos dados brutos cresce, e seu gradiente desaparece além de algumas escalas de comprimento.

<!--en:e753139e-->
As três linhas finais cobrem cenários em que uma constante de normalização é desconhecida. Quando a densidade *alvo* é não normalizada enquanto o *modelo* fornece tanto amostras quanto uma densidade tratável (como na inferência variacional), aplica-se a KL reversa, sob o risco de colapsar em um único modo. Quando o próprio modelo é conhecido apenas por meio de seu escore, a divergência de Fisher (via score matching) é a escolha natural, desde que adicionemos ruído em múltiplas escalas para não perder de vista os pesos de modos distantes, exatamente como fazem os modelos de difusão (:numref:`sec_diffusion-denoising`).

<!--en:1b972753-->
Esta tabela nos diz *qual* comparação cada objetivo visa, mas não com que confiabilidade conseguimos estimá-la a partir de dados finitos. Todo estimador baseado em amostras das três últimas seções (o limite do crítico, $\textrm{MMD}^2$ e $\mathrm{KSD}^2$) carrega erro de estimação, e o limite do crítico ainda tem viés para baixo. As duas próximas seções passam da comparação de duas distribuições para a medição de dependência entre duas variáveis aleatórias: a :numref:`sec_mdl-mutual-information` usa a divergência KL para definir o quanto uma variável nos diz sobre outra, e a :numref:`sec_mdl-mi-estimation` pergunta quanta dependência uma amostra de $n$ pares consegue efetivamente certificar.

<!--en:30ac03ff-->
## Resumo

<!--en:87f9b38d-->
Mesmo quando a constante de normalização de um modelo é intratável, podemos compará-lo aos dados por meio de seu escore, o gradiente da log-densidade em relação à entrada, porque a constante desaparece na diferenciação. A divergência de Fisher toma a média do quadrado da diferença entre os escores dos dados e do modelo, e a identidade de Stein elimina o escore desconhecido dos dados via uma única integração por partes, dando origem ao score matching. Como escores são puramente locais, porém, eles não conseguem enxergar como a massa de probabilidade se divide entre modos distantes: para duas misturas separadas por dez desvios padrão, a divergência de Fisher cai para $4 \times 10^{-6}$ enquanto a divergência KL permanece em $0.339$ nats. Aplicar a identidade de Stein ao modelo, em vez disso, fornece a discrepância de Stein via kernel, que testa amostras usando apenas o escore do modelo. Em última análise, o objetivo de treinamento adequado é determinado pelo que o seu modelo consegue fornecer: uma densidade normalizada, amostras ou um escore.

<!--en:2294243a-->
## Exercícios

<!--en:78cbd4ce-->
1. **Divergência de Fisher e momentos de Stein.** Lembre-se de que o escore de $\mathcal{N}(\mu, \sigma^2)$ é $-(x - \mu)/\sigma^2$.
    1. Calcule a divergência de Fisher da :eqref:`eq_mdl-fisher-div-def` entre $\mathcal{N}(\mu_1, \sigma_1^2)$ e $\mathcal{N}(\mu_2, \sigma_2^2)$ em forma fechada e verifique que ela se reduz a $(\mu_1 - \mu_2)^2 / (2\sigma^4)$ quando as variâncias são iguais. A divergência de Fisher é simétrica?
    1. Aplique a identidade de Stein da :eqref:`eq_mdl-stein-identity` para $\mathcal{N}(0, 1)$ a $g(x) = x^k$ para deduzir a recursão $\mathbb{E}[X^{k+1}] = k\, \mathbb{E}[X^{k-1}]$, e use-a para calcular $\mathbb{E}[X^4]$ e $\mathbb{E}[X^6]$. O que $g(x) = 1$ fornece para qualquer densidade que satisfaça as condições da identidade?
    1. Suponha que uma distribuição $P$ em $\mathbb{R}$ possua momentos finitos de todas as ordens e satisfaça $\mathbb{E}_P[g'(X) - X g(X)] = 0$ para todo polinômio $g$. Usando o fato de que a distribuição normal é unicamente determinada por seus momentos, explique por que $P = \mathcal{N}(0, 1)$. Considere agora $P(X = 1) = P(X = -1) = \tfrac{1}{2}$ e mostre que ela satisfaz a identidade para todo polinômio $g$ de grau no máximo $2$, mas falha para $g(x) = x^3$. O que isso implica para um teste de aderência que verifica a identidade de Stein apenas em polinômios até um grau fixo?
   :exlabel:`ex_mdl-divergences-distances-fisher-stein`

<!--en:e45da74f-->
1. [code] **Cegueira do escore aos pesos de mistura.** ● Seja $P_w = w\, \mathcal{N}(-m, 1) + (1 - w)\, \mathcal{N}(m, 1)$.
    1. O texto calcula $D_{\textrm{F}}(P_{0.7}\|P_{0.3})$ e $D_{\textrm{KL}}(P_{0.7}\|P_{0.3})$ para $m \in \{1, 3, 5\}$. Estenda o cálculo a $m \in \{1, \ldots, 6\}$. Mostre que a divergência KL se aproxima de $0.4 \log\tfrac{7}{3} \approx 0.339$ e determine a taxa de decaimento da divergência de Fisher ajustando $\log D_{\textrm{F}}$ contra $m^2$.
    1. Deduza a fórmula do escore $s_w(x) = -x + m \tanh(m x - c_w)$ a partir das responsabilidades das componentes. Mostre que $s_{0.7}$ e $s_{0.3}$ diferem mais em $x = 0$, por $0.8\,m$, e substitua $u = m x$ na integral da divergência de Fisher para mostrar que ela escala como $C\, m\, e^{-m^2/2}$ para $m$ grande, em que $C$ depende apenas dos pesos. Compare isso com a taxa ajustada no item (a). O que isso implica para os pesos de mistura aprendidos por score matching :cite:`Wenliang.Kanagawa.2020`?
    1. Adicione ruído independente $\mathcal{N}(0, \sigma^2)$ às amostras de ambas as misturas, transformando cada componente em $\mathcal{N}(\pm m, 1 + \sigma^2)$. Repita o item (a) em $m = 5$ para $\sigma \in \{0, 0.5, 1, 2\}$. Como a adição de ruído afeta cada divergência? Ruído intenso revela os pesos de mistura mas borra a forma de cada modo, enquanto ruído leve faz o inverso. Por que um modelo que alinha escores ao longo de múltiplos níveis de ruído consegue recuperar ambos :cite:`song2019generative`?
    1. Sejam $P_t$ e $Q_t$ duas distribuições após adicionar ruído independente $\mathcal{N}(0, t)$ a ambas. Para duas gaussianas de variância igual $\sigma^2$ (elevada para $\sigma^2 + t$ pelo ruído), verifique a partir das formas fechadas do texto que $\frac{d}{dt} D_{\textrm{KL}}(P_t\|Q_t) = -D_{\textrm{F}}(P_t\|Q_t)$. Essa identidade vale para todo par de densidades suaves. Confirme-a usando diferenças finitas para as duas misturas em $m = 5$ e $t \in \{1, 4, 9\}$, e conclua que $D_{\textrm{KL}}(P\|Q) = \int_0^\infty D_{\textrm{F}}(P_t\|Q_t)\, dt$. Em qual nível de ruído a divergência de Fisher é maior? O que essa integral nos diz sobre alinhar escores em um único nível de ruído versus ao longo de todos os níveis de ruído :cite:`Song.Durkan.Murray.ea.2021`?
    1. A discrepância de Stein via kernel compartilha o mesmo ponto cego. Avalie a :eqref:`eq_mdl-ksd-score-diff` para as duas misturas por quadratura em uma grade, usando o kernel RBF com $\ell = 1$ e $m \in \{1, 3, 5\}$, e compare com as divergências de Fisher no texto (em $m = 5$, você deverá encontrar aproximadamente $10^{-11}$). Adapte `ksd2_population` do texto, substituindo $\mathcal{N}(0, 1)$ por $P_{0.7}$ como distribuição dos dados. Em que região ambos os pontos de um par devem cair para contribuir, e qual é a largura dessa região em relação a $\ell$? Conclua que $\mathrm{KSD}^2$ decai como $e^{-m^2}$. Escolher uma escala de comprimento menor ajudaria?
   :exlabel:`ex_mdl-divergences-distances-score-blindness`

<!--en:55369b69-->
1. **Score matching para um modelo gaussiano.** Suponha que a distribuição dos dados $P$ tenha média $a$ e variância $v$, tome o modelo $Q = \mathcal{N}(\mu, \sigma^2)$ e escreva $J = \mathbb{E}_P\big[\tfrac{1}{2} s_Q^2 + s_Q'\big]$ para a parte dependente do modelo na :eqref:`eq_mdl-score-matching-line`.
    1. Mostre que $J = \big(v + (a - \mu)^2\big)/(2\sigma^4) - 1/\sigma^2$ e verifique que ela é minimizada em $\mu = a$ e $\sigma^2 = v$, independentemente do restante de $P$. Compare isso com a gaussiana que minimiza a divergência KL direta (:numref:`sec_mdl-fwd-vs-rev-kl`).
    1. No mínimo, $J = -1/(2v)$, de modo que a divergência de Fisher de $P$ até sua melhor aproximação gaussiana é $\tfrac{1}{2}\big(\mathbb{E}_P[s_P^2] - 1/v\big)$. Aplique a identidade de Stein para $P$ a $g(x) = x - a$, seguida da desigualdade de Cauchy–Schwarz, para provar que $\mathbb{E}_P[s_P^2] \geq 1/v$, com igualdade se e somente se $P$ for gaussiana. Qual densidade de dada variância possui o menor quadrado médio do escore?
    1. Reparametrize o modelo como $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp(\theta_1 x + \theta_2 x^2)$. Mostre que $J$ é uma função quadrática de $\boldsymbol{\theta}$, de modo que o score matching se reduz a resolver duas equações lineares nos momentos dos dados. Mostre que o mesmo vale para qualquer modelo da família exponencial $\tilde{q}_{\boldsymbol{\theta}}(x) = \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(x)\big)$. O que a máxima verossimilhança precisaria calcular em vez disso?
   :exlabel:`ex_mdl-scores-gaussian-score-matching`

<!--en:cee36df1-->
1. [code] **Uma quártica não normalizada.** Seja $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ com $\theta > 0$.
    1. Calcule o escore. Aplique a identidade de Stein com $g(x) = x$ e com $g(x) = x^3$ para mostrar que, sob o modelo, $\mathbb{E}[X^4] = 1/\theta$ e $\mathbb{E}[X^6] = (3/\theta)\, \mathbb{E}[X^2]$, sem calcular a constante de normalização. A identidade de Stein com um polinômio $g$ também consegue determinar $\mathbb{E}[X^2]$?
    1. O texto deduz o estimador de score matching $\hat\theta = 3\, \overline{x^2} / \overline{x^6}$, em que a barra denota a média amostral. Mostre que a constante de normalização escala como $Z(\theta) = \theta^{-1/4} Z(1)$ e que a máxima verossimilhança fornece $\hat\theta = 1 / \overline{x^4}$. Use o item (a) para argumentar que ambos os estimadores convergem para o $\theta$ verdadeiro em uma amostra grande do modelo, ainda que sejam funções diferentes dos dados.
    1. Se $U$ segue uma distribuição Gama com forma $\tfrac{1}{4}$ e escala $1$, então $(4U/\theta)^{1/4}$ com sinal aleatório tem densidade $\tilde{q}_\theta / Z(\theta)$. Sorteie $1{,}000$ pontos em $\theta = 1$, calcule ambas as estimativas e repita $2{,}000$ vezes. Qual estimador tem o menor desvio padrão, e por qual fator? Do que o score matching abre mão em troca de evitar $Z$?
    1. Suponha agora que os dados sejam normais padrão (como no experimento da KSD), de modo que nenhum modelo quártico é exato. Em uma amostra grande, os dois estimadores do item (b) convergem para $3\, \mathbb{E}[X^2]/\mathbb{E}[X^6] = \tfrac{1}{5}$ e $1/\mathbb{E}[X^4] = \tfrac{1}{3}$. Avalie `ksd2_population` nos escores de ambos os ajustes e encontre o $\theta$ que a minimiza. Três critérios selecionaram três quárticas diferentes. Por que isso não é uma contradição, e sob qual condição os três concordariam?
   :exlabel:`ex_mdl-scores-unnormalized-quartic`

<!--en:d2666521-->
1. [code] **A escala de comprimento do kernel de Stein.** Sejam os dados $P = \mathcal{N}(0, 1)$, como no experimento da KSD, e use o kernel RBF com escala de comprimento $\ell$.
    1. Para o modelo $\mathcal{N}(\mu, 1)$, use a :eqref:`eq_mdl-ksd-score-diff` para mostrar que $\mathrm{KSD}^2 = \mu^2\, (1 + 2/\ell^2)^{-1/2}$. Qual é seu limite quando $\ell \to \infty$? Qual função de teste única $g$ produz esse mesmo limite como o quadrado de $\mathbb{E}_P[g' + g\, s_Q]$?
    1. Para o modelo $\mathcal{N}(0, 4)$, cujo escore é $-x/4$, mostre que $\mathrm{KSD}^2 = \tfrac{9}{16}\, \ell\, (\ell^2 + 2)^{-3/2}$. (Dica: reescreva $X X'$ em função das variáveis independentes $X + X'$ e $X - X'$.) Mostre que esse valor é maximizado em $\ell = 1$, o desvio padrão dos dados, e aproxima-se de zero quando $\ell \to \infty$. Explique esse limite usando sua resposta ao item (a).
    1. Verifique ambas as fórmulas com `ksd2_population` em $\ell \in \{0.25, 1, 4, 16\}$ e calcule os quatro valores correspondentes para o modelo quártico com escore $-x^3$. Por que nenhuma escala de comprimento única pode ser ótima contra todos os modelos incorretos?
   :exlabel:`ex_mdl-scores-ksd-length-scale`

<!--en:4932cba9-->
[Discussões](https://d2l.discourse.group/t/36896)

<!--en:7f904fd4-->
Comparações Baseadas em Escore<br>**função escore de Stein · divergência de Fisher · cegueira a pesos de modos · identidade de Stein · score matching · KSD**

<!--en:a6c5f840-->
::: {.slide title="O Normalizador Intratável de Modelos Baseados em Energia"}

<!--en:3fdccfb8-->
[Motivação: Densidades Não Normalizadas]{.kicker}

<!--en:a701fe7c-->
Um **modelo baseado em energia (EBM)** define $q_{\boldsymbol{\theta}}(\mathbf{x}) = e^{-E_{\boldsymbol{\theta}}(\mathbf{x})} / Z(\boldsymbol{\theta})$ com integral normalizadora $Z(\boldsymbol{\theta}) = \int_{\mathbb{R}^n} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$:

<!--en:f35d9090-->
- **Por que MLE e GANs têm dificuldade:** o MLE requer o gradiente intratável $\nabla_{\boldsymbol{\theta}}\log Z(\boldsymbol{\theta})$, enquanto GANs/MMD/$W_1$ exigem amostras caras via MCMC de Langevin a partir de $Q_{\boldsymbol{\theta}}$.

<!--en:dbba3c92-->
- **Válvula de escape via escore:** diferenciar em relação à entrada $\mathbf{x}$ elimina $\log Z(\boldsymbol{\theta})$ em uma única passagem reversa.

<!--en:23e30755-->
::: {.slide title="A Função Escore Elimina o Normalizador Z"}

<!--en:794f76ee-->
[Gradientes da Log-Densidade]{.kicker}

<!--en:e6efab76-->
Em cada ponto $\mathbf{x} \in \mathbb{R}^n$, o **escore (de Stein)** aponta na direção de subida mais íngreme da log-densidade:

<!--en:a8626570-->
- **Definição e invariância a $Z$:** como $\nabla_{\mathbf{x}} \log Z = \mathbf{0}$:
  $$s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$$

<!--en:7c9c5adf-->
- **Mola restauradora gaussiana:** para $\mathcal{N}(\mu, \sigma^2)$, $s(x) = -\frac{x - \mu}{\sigma^2}$ puxa $x$ em direção a $\mu$ com rigidez $1/\sigma^2$.

<!--en:7a8125e4-->
- **Transição em misturas:** para $p(x) = \sum_k w_k p_k(x)$, a regra da cadeia pondera o escore de cada componente por sua responsabilidade a posteriori $r_k(x) = \frac{w_k p_k(x)}{p(x)}$:
  $$s(x) = \sum_k r_k(x)\,s_k(x)$$

<!--en:bbcc9bcd-->
::: {.slide title="Escores de Mistura Estáveis em Código"}

<!--en:46a9f8d2-->
[Ponderação por Responsabilidade no Domínio Log]{.kicker}

<!--en:1a7ce87f-->
Subtrair a maior log-componente $c_{\max}(x)$ impede que log-densidades e escores de misturas sofram underflow nas caudas:

<!--en:c996815c-->
::: {.slide title="A Divergência de Fisher Compara Campos de Escore"}

<!--en:12d20ac4-->
[Discrepância Quadrática Média entre Escores]{.kicker}

<!--en:cf26f38e-->
A **divergência de Fisher** mede a distância euclidiana quadrática esperada entre o escore dos dados $s_P(\mathbf{x})$ e o escore do modelo $s_Q(\mathbf{x})$, tomada em média sob a distribuição dos dados $P$:

<!--en:a7ebf69b-->
- **Identidade dos indiscerníveis em suportes conexos:** claramente $D_{\textrm{F}}(P \| Q) \ge 0$. Se $p$ e $q$ forem estritamente positivas e suaves em uma região **conexa**, $s_P = s_Q$ $\implies$ $\nabla(\log p - \log q) = \mathbf{0}$ $\implies$ $p(\mathbf{x}) = c\,q(\mathbf{x})$, e $\int p = \int q = 1$ força $c = 1$ ($P = Q$).

<!--en:bcc4d779-->
- **Dependência da escala das coordenadas (unidades de $1/x^2$ vs. nats adimensionais):**
  para duas gaussianas $\mathcal{N}(\mu_1, \sigma^2)$ e $\mathcal{N}(\mu_2, \sigma^2)$ separadas por $\Delta = |\mu_1 - \mu_2|$, a diferença entre os escores é identicamente $\Delta/\sigma^2$, fornecendo:
  $$D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4} \qquad \text{whereas} \qquad D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$$
  Dobrar a escala da coordenada ($x \mapsto 2x$) mantém $D_{\textrm{KL}}$ invariante, mas divide $D_{\textrm{F}}$ por $4$.

<!--en:5f8a096b-->
::: {.slide title="O Ponto Cego aos Pesos dos Modos nas Comparações por Escore"}

<!--en:834a24eb-->
[Por Que o Suporte Conexo Importa]{.kicker}

<!--en:64837436-->
Compare $P_{0.7}$ e $P_{0.3}$ para $P_w = w\,\mathcal{N}(-m, 1) + (1 - w)\,\mathcal{N}(m, 1)$ na separação $m = 5$:

<!--en:0fc406f6-->
- **Idênticos dentro de ambos os modos:** perto de $x \approx \pm m$, $\tanh(\pm m^2 - c_w) \approx \pm 1$ tanto para $w = 0.7$ quanto para $w = 0.3$, logo $s_{0.7}(x) \approx s_{0.3}(x) \approx -(x \mp m)$.

<!--en:b42f2d68-->
- **A discordância esconde-se no vale vazio:** em $x \approx 0$, $p(0) \approx 1.5 \times 10^{-6}$, fazendo colapsar $D_{\textrm{F}}(P_{0.7} \| P_{0.3}) \approx 4 \times 10^{-6} \approx 0$.

<!--en:d18390ab-->
::: {.slide title="Medindo o Colapso Exponencial da Divergência de Fisher"}

<!--en:76c5b72d-->
[Demonstração por Quadratura]{.kicker}

<!--en:49dbf667-->
À medida que a separação entre modos $m$ cresce de $1$ a $5$, $D_{\textrm{KL}}(P_{0.7} \| P_{0.3})$ converge para a divergência discreta dos pesos $0.7\ln\frac{7}{3} + 0.3\ln\frac{3}{7} = 0.339\text{ nats}$, enquanto $D_{\textrm{F}}(P_{0.7} \| P_{0.3})$ colapsa em quatro ordens de grandeza ($\sim e^{-m^2/2}$):

<!--en:22456f9d-->
::: {.slide title="Como o Ruído Multiescala Corrige a Cegueira aos Pesos"}

<!--en:49a58abf-->
[Por Que Modelos de Difusão Perturbam os Dados]{.kicker}

<!--en:f3525c67-->
- **Mistura limpa ($\sigma_{\textrm{noise}} = 0$):** modos em $\pm 5$ distam $10\sigma$ com densidade no vale $p(0) = 1.5 \times 10^{-6}$, tornando $D_{\textrm{F}}$ cega aos pesos de mistura $w$.

<!--en:18bb4b1b-->
- **Mistura ruidosa ($\sigma_{\textrm{noise}} = 2$):** convoluir com $\mathcal{N}(0, 2^2)$ amplia a variância para $\sigma_{\textrm{tot}}^2 = 5$ (separação de $4.47\sigma$) e multiplica a densidade no vale por $10{,}000\times$, até $1.5 \times 10^{-2}$.

<!--en:13b3a340-->
- **Receita de difusão multiescala (Song & Ermon, 2019):** ruído alto preenche vales para aprender pesos globais dos modos; ruído baixo resolve formas locais.

<!--en:d6c0ce53-->
::: {.slide title="Expandindo a Divergência de Fisher: O Escore Desconhecido"}

<!--en:0e0821cd-->
[O Obstáculo da Estimação Amostral]{.kicker}

<!--en:1a5cf760-->
Mesmo em um único modo conexo, como minimizar $D_{\textrm{F}}(P \| Q)$ quando observamos os dados $P$ apenas como uma amostra finita $\{x_i\}_{i=1}^N$ e não temos fórmula para o escore dos dados $s_P(x)$?

<!--en:82924265-->
- **Expandindo a diferença quadrática de escores em 1D:**
  $$D_{\textrm{F}}(P \| Q) = \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_P(x)^2\big]}_{\text{constant independent of } Q} - \underbrace{\mathbb{E}_{x \sim P}\big[s_P(x)\,s_Q(x)\big]}_{\text{cross term containing unknown } s_P} + \underbrace{\frac{1}{2}\mathbb{E}_{x \sim P}\big[s_Q(x)^2\big]}_{\text{direct data average of model score}}$$

<!--en:5ee889cd-->
- **Isolando o obstáculo:** apenas o termo cruzado central $-\mathbb{E}_P[s_P(x)s_Q(x)]$ envolve simultaneamente a inclinação desconhecida dos dados $s_P(x) = p'(x)/p(x)$ e o modelo $Q$.

<!--en:551a115c-->
- **Ideia central:** como $p(x) s_P(x) = p'(x)$, o termo cruzado é a integral $-\int p'(x) s_Q(x)\,dx$, convidando à integração por partes.

<!--en:f9825b70-->
::: {.slide title="Identidade de Stein: Integração por Partes em Densidades"}

<!--en:2219e63c-->
[Eliminando Derivadas Desconhecidas]{.kicker}

<!--en:07b9091b-->
Para qualquer densidade suave $p(x) > 0$ e função de teste $g(x)$ com $g(x)p(x) \to 0$ em $\pm\infty$:

<!--en:7d133490-->
- **Demonstração em uma linha por integração por partes:** como $p'(x) = p(x)s_p(x)$, $\int g'(x)p(x)\,dx = [gp]_{-\infty}^\infty - \int g(x)p'(x)\,dx = -\mathbb{E}_p[g(x)s_p(x)]$.

<!--en:394d3a32-->
- **Lema gaussiano de Stein ($s_p(x) = -x$):** $\mathbb{E}[g'(X)] = \mathbb{E}[Xg(X)]$ para $X \sim \mathcal{N}(0, 1)$.

<!--en:61707000-->
::: {.slide title="Score Matching de Hyvärinen via Identidade de Stein"}

<!--en:1e1a7ef0-->
[Treinando Modelos Não Normalizados]{.kicker}

<!--en:eb6f7edd-->
Fazer $g(x) = s_Q(x)$ na identidade de Stein substitui o termo cruzado desconhecido $-\mathbb{E}_P[s_P s_Q]$ por $+\mathbb{E}_P[s_Q'(x)]$:

<!--en:c559df1f-->
- **Sem precisar de $Z$ nem de $s_P$:** minimizar $J(Q) = D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P\|s_P\|^2$ treina modelos não normalizados diretamente em amostras dos dados.

<!--en:e80e6cab-->
- **Geometria dos dois termos:** $\tfrac12\|s_Q\|^2$ puxa a inclinação para $\mathbf{0}$ nos pontos de dados, enquanto $\textrm{tr}(\nabla s_Q) < 0$ curva a log-densidade para baixo formando um pico.

<!--en:9b5709f3-->
::: {.slide title="Exemplo Resolvido: Ajustando uma Quártica Não Normalizada"}

<!--en:95382f59-->
[Score Matching em Forma Fechada]{.kicker}

<!--en:c8c3ab2e-->
Considere ajustar a densidade quártica não normalizada $\tilde{q}_\theta(x) = e^{-\theta x^4/4}$ ($\theta > 0$) aos dados $x_1, \ldots, x_N$ sem jamais calcular $Z(\theta) = \int_{-\infty}^\infty e^{-\theta x^4/4}\,dx$:

<!--en:5e4bb706-->
- **Passo 1 (calcular o escore do modelo e sua derivada):**
  $$s_Q(x) = \frac{d}{dx}\!\left(-\frac{\theta x^4}{4}\right) = -\theta x^3, \qquad s_Q'(x) = -3\theta x^2$$

<!--en:3e5a4f59-->
- **Passo 2 (formar o objetivo empírico de score matching):** escrevendo $\overline{f(x)} = \frac{1}{N}\sum_{i=1}^N f(x_i)$:
  $$\hat{J}(\theta) = \overline{\frac{1}{2}s_Q(x)^2 + s_Q'(x)} = \frac{1}{2}\theta^2\,\overline{x^6} - 3\theta\,\overline{x^2}$$

<!--en:abdc70bd-->
- **Passo 3 (resolver a quadrática em $\theta$):** igualar $\hat{J}'(\theta) = \theta\,\overline{x^6} - 3\overline{x^2} = 0$ fornece o estimador em forma fechada $\hat{\theta}_{\textrm{SM}} = \frac{3\overline{x^2}}{\overline{x^6}}$ a partir de dois momentos empíricos.
  *(Nota: em $\mathbb{R}^n$, calcular $\textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x})) = \sum_{i=1}^n \partial_{x_i} s_{Q,i}(\mathbf{x})$ requer $n$ passagens reversas, o que motiva o score matching fatiado e com remoção de ruído no Capítulo §{num:chap_diffusion} e na §{sec_mdl-score-matching-diffusion-flow}.)*

<!--en:9ff97ebe-->
::: {.slide title="O Operador de Stein como Diagnóstico de Aderência"}

<!--en:8c16c026-->
[Testando Amostras Contra um Escore]{.kicker}

<!--en:5aa9da10-->
E se invertermos os papéis e aplicarmos a identidade de Stein ao *modelo* $Q$ em vez de aos dados $P$? Defina o **operador de Stein** linear $\mathcal{A}_Q$ do modelo $Q$:

<!--en:a7e7c2ac-->
- **Teste de aderência sem $Z$ nem amostras do modelo:** dadas amostras de dados $x_1, \ldots, x_N \sim P$, se a média empírica $\frac{1}{N}\sum_{i=1}^N (\mathcal{A}_Q g)(x_i)$ desviar significativamente de $0$, podemos rejeitar $P = Q$ usando apenas $s_Q(x_i)$.

<!--en:88cc5aac-->
- **O que $\mathbb{E}_P[\mathcal{A}_Q g]$ realmente mede:** como $P$ satisfaz sua própria identidade de Stein $\mathbb{E}_P[g'(x)] = -\mathbb{E}_P[s_P(x)g(x)]$, substituir em $\mathbb{E}_P[g' + s_Q g]$ fornece:
  $$\mathbb{E}_{x \sim P}\big[(\mathcal{A}_Q g)(x)\big] = \mathbb{E}_{x \sim P}\Big[\big(s_Q(x) - s_P(x)\big)\,g(x)\Big]$$
  Cada função de teste $g(x)$ sonda a projeção da diferença entre escores $s_Q - s_P$ sobre $g$.

<!--en:19ba9dc6-->
::: {.slide title="Sondando Amostras Deslocadas e Alargadas em Código"}

<!--en:8f8ff0e8-->
[Funções de Teste Isoladas Têm Pontos Cegos]{.kicker}

<!--en:7cfa90f2-->
Testar $Q = \mathcal{N}(0, 1)$ ($s_Q(x) = -x$, de modo que $(\mathcal{A}_Q g)(x) = g'(x) - x g(x)$) em $200{,}000$ sorteios de $\mathcal{N}(0, 1)$, $\mathcal{N}(0.5, 1)$ e $\mathcal{N}(0, 4)$ mostra por que nenhuma função de teste única $g$ é suficiente:

<!--en:e13f39a5-->
- Como $P = \mathcal{N}(0, 4)$ tem uma diferença ímpar entre escores $s_Q(x) - s_P(x) = -x - (-x/4) = -\tfrac34 x$, a função par $g(x) = 1$ integra $0$ e deixa escapar completamente um erro de variância de $4\times$.

<!--en:ecb8b7ed-->
::: {.slide title="Discrepância de Stein via Kernel (KSD) e Kernel de Stein"}

<!--en:31727af7-->
[Supremo Sobre uma Bola em RKHS]{.kicker}

<!--en:a525b465-->
Maximizar $\mathbb{E}_P[(\mathcal{A}_Q g)(x)]$ sobre a bola unitária em RKHS $\|\mathbf{w}\|_2 \le 1$ resulta na **discrepância de Stein via kernel**:

<!--en:33c1e85d-->
- **Kernel de Stein $k_Q(x, x')$:** usa apenas o escore do modelo $s_Q(x)$ e derivadas de $k(x, x')$ — testando a aderência apenas a partir de amostras dos dados, sem $Z$ nem amostragem de $Q$.

<!--en:db4ef684-->
::: {.slide title="Avaliando Estatísticas U Não Viesadas da KSD em Código"}

<!--en:b8a28eb3-->
[Teste de Aderência Sem Amostrar Q]{.kicker}

<!--en:445d24dd-->
Usando uma única amostra de $N = 2{,}000$ pontos de dados de $P = \mathcal{N}(0, 1)$, a estatística U fora da diagonal $\widehat{\mathrm{KSD}}^2 = \frac{1}{N(N-1)}\sum_{i \neq j} k_Q(x_i, x_j)$ separa com nitidez o modelo verdadeiro dos modelos deslocado e quártico usando apenas seus escores $s_Q$:

<!--en:ecd99da2-->
::: {.slide title="Taxonomia das Famílias de Comparação de Distribuições"}

<!--en:76d0f4d3-->
[Razão, Funções de Teste, Transporte e Escore]{.kicker}

<!--en:600f94af-->
Ao longo das §§{sec_mdl-divergences-distances}–§{num:sec_mdl-scores}, construímos quatro famílias de comparações entre distribuições:

<!--en:d02e6750-->
- **$f$-divergências ($\mathbb{E}_Q[f(p/q)]$):** a KL, a KL reversa, $\chi^2$, Hellinger, JS, TV. Invariantes à escala, mas congelam em suportes disjuntos.

<!--en:d78fcfd3-->
- **Métricas de probabilidade integral ($\sup_{g \in \mathcal{G}}(\mathbb{E}_P g - \mathbb{E}_Q g)$):** a TV ($|g| \le 1/2$), MMD (bola em RKHS), $W_1$ ($\textrm{Lip}_1$). Estimáveis diretamente a partir de amostras.

<!--en:fa74d0b8-->
- **Transporte ótimo ($\inf_\gamma \mathbb{E}_\gamma[c(x, y)]$):** $W_1$, $W_2$ (FID), Sinkhorn. Sensíveis à geometria em todas as distâncias.

<!--en:d214fa49-->
- **Baseadas em escore ($D_{\textrm{F}}, \mathrm{KSD}$):** comparam $\nabla_{\mathbf{x}} \log q$ sem o normalizador $Z$, mas são cegas aos pesos de modos distantes.

<!--en:6b738290-->
::: {.slide title="Guia Prático de Decisão: Escolhendo uma Perda de Treinamento"}

<!--en:6300d94a-->
[Alinhando Objetivos às Capacidades do Modelo]{.kicker}

<!--en:458d902f-->
- **Densidade explícita normalizada $q_{\boldsymbol{\theta}} > 0$:** a máxima verossimilhança minimiza a **KL direta** (cobertura de modos).

<!--en:059e8369-->
- **$q_{\boldsymbol{\theta}}$ tratável + alvo não normalizado $\tilde{p}$:** a inferência variacional (ELBO) minimiza a **KL reversa** (busca de modos).

<!--en:2c1f2751-->
- **Gerador implícito de amostras ou EBM:** use **MMD** (testes de duas amostras em forma fechada), **WGAN / Sinkhorn $W_1$** (gradientes de cauda que não somem) ou **score matching / KSD** (sem normalizador $Z$).

<!--en:01cfc43f-->
::: {.slide title="Teste de Conceitos: Escala de Fisher, KSD e Normalizadores"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:02ff1e8c-->
Teste sua compreensão sobre comparações baseadas em escore:

<!--en:5ce00f2a-->
1. **Reescalonamento de coordenadas ($D_{\textrm{F}}$ vs. $D_{\textrm{KL}}$):** calcule $D_{\textrm{F}}(P \| Q) = \frac{\Delta^2}{2\sigma^4}$ e $D_{\textrm{KL}}(P \| Q) = \frac{\Delta^2}{2\sigma^2}$ para $P = \mathcal{N}(0, 1)$ vs. $Q = \mathcal{N}(1, 1)$ e, depois, para o par com coordenada dobrada $P = \mathcal{N}(0, 4)$ vs. $Q = \mathcal{N}(2, 4)$. Por que uma muda e a outra não?

<!--en:b2084bd1-->
2. **Previsão da KSD em forma fechada:** usando $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x, x' \sim P}[(s_Q - s_P)(x)k(x, x')(s_Q - s_P)(x')]$, calcule a $\mathrm{KSD}^2$ populacional exata entre os dados $P = \mathcal{N}(0, 1)$ e o modelo deslocado $Q = \mathcal{N}(1, 1)$ sob o kernel RBF $k(x, x') = e^{-(x-x')^2/2}$ ($\ell = 1$).

<!--en:3cf6ba6f-->
3. **Auditoria de um modelo baseado em energia:** dado um EBM $\tilde{q}(\mathbf{x}) = e^{-E(\mathbf{x})}$ com $Z$ intratável e sem amostrador MCMC, além de um conjunto de dados $\{\mathbf{x}_i\}_{i=1}^N \sim P$, quais entre $D_{\textrm{KL}}(P \| Q)$, $\textrm{JS}$, $\textrm{MMD}$, $W_1$, $D_{\textrm{F}}$ e $\mathrm{KSD}$ você consegue calcular ou otimizar?

<!--en:d36b3183-->
::: {.slide title="Teste de Conceitos: Escala de Fisher, KSD e Normalizadores (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:b44fc459-->
1. **Reescalonamento:** em $\mathcal{N}(0,1)\|\mathcal{N}(1,1)$ ($\Delta=1, \sigma^2=1$), ambas valem $1/2$. Em $\mathcal{N}(0,4)\|\mathcal{N}(2,4)$ ($\Delta=2, \sigma^2=4$), $D_{\textrm{KL}} = \frac{4}{2(4)} = 1/2$ permanece invariante, ao passo que $D_{\textrm{F}} = \frac{4}{2(16)} = 1/8$ cai $4\times$ porque escores têm unidades de $1/x$.

<!--en:260a7b6c-->
2. **KSD deslocada:** como $s_P(x) = -x$ e $s_Q(x) = -(x-1)$, a diferença entre escores é $s_Q(x) - s_P(x) = 1$ em toda parte. Logo, $\mathrm{KSD}^2 = \mathbb{E}_{X, X' \sim \mathcal{N}(0,1)}[e^{-(X-X')^2/2}] = (1 + 2/1)^{-1/2} = 1/\sqrt{3} \approx 0.577$ (pois $X - X' \sim \mathcal{N}(0, 2)$).

<!--en:bb3065ee-->
3. **Auditoria do EBM:** $\mathrm{KSD}^2(P, Q)$ pode ser calculada diretamente, e $D_{\textrm{F}}(P \| Q)$ pode ser otimizada a menos da constante dos dados $\tfrac12\mathbb{E}_P[s_P^2]$ via score matching de Hyvärinen. A KL direta requer $Z$, enquanto JS, MMD e $W_1$ exigem amostras de $Q$.

<!--en:00ef99f1-->
::: {.slide title="Resumo: Comparações e Objetivos Baseados em Escore"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:5ced5987-->
| Conceito / método | Fórmula matemática | Propriedade / requisito principal | Papel e limitação no aprendizado profundo |

<!--en:7e2e701f-->
| **Escore de Stein** | $s_Q(\mathbf{x}) = \nabla_{\mathbf{x}} \log q(\mathbf{x}) = -\nabla_{\mathbf{x}} E(\mathbf{x})$ | Descarta a constante de normalização $Z = \int e^{-E(\mathbf{x})}\,d\mathbf{x}$ | Campo vetorial de forças restauradoras rumo a modos de alta densidade |

<!--en:e7db5c7b-->
| **Divergência de Fisher** | $D_{\textrm{F}}(P \| Q) = \tfrac12\mathbb{E}_P[\|s_P(\mathbf{x}) - s_Q(\mathbf{x})\|_2^2]$ | Unidades $1/x^2$; $0 \iff P = Q$ em suporte conexo | Decai como $\sim e^{-m^2/2}$ em modos isolados com pesos trocados |

<!--en:7962e9c8-->
| **Identidade de Stein** | $\mathbb{E}_{x \sim p}[g'(x) + g(x)s_p(x)] = 0$ | Integração por partes supondo $g(x)p(x) \to 0$ | Converte derivadas desconhecidas de densidades em esperanças amostrais |

<!--en:d836eaa3-->
| **Score matching** | $J(Q) = \mathbb{E}_P[\tfrac12\|s_Q(\mathbf{x})\|_2^2 + \textrm{tr}(\nabla_{\mathbf{x}} s_Q(\mathbf{x}))]$ | Igual a $D_{\textrm{F}}(P \| Q) - \tfrac12\mathbb{E}_P[\|s_P\|^2]$ | Treina EBMs e modelos de difusão (com ruído multiescala) sem $Z$ |

<!--en:37f7cd04-->
| **Stein via kernel (KSD)** | $\mathrm{KSD}^2(P, Q) = \mathbb{E}_{x,x' \sim P}[k_Q(x, x')]$ | Diferença de escores suavizada por kernel $\mathbb{E}_P[\Delta s(x) k(x,x') \Delta s(x')]$ | Teste de aderência não paramétrico exigindo apenas $s_Q$ e amostras dos dados |
