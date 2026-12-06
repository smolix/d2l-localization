<!--en:17747603-->
# Difusão Discreta

<!--en:9859e393-->
Todos os modelos das seções anteriores basearam-se na adição de ruído gaussiano a vetores contínuos: pontos em $\mathbb{R}^2$, intensidades de pixels ou variáveis latentes de autoencoders. Sequências discretas como tokens de texto, código-fonte ou tokens de imagem quantizados não podem ser perturbadas por pequenos números reais aditivos. Enquanto modelos autorregressivos (:numref:`sec_gpt`) geram $L$ tokens em $L$ passagens diretas sequenciais da esquerda para a direita, modelos de difusão discreta geram múltiplos tokens em paralelo por avaliação da rede com contexto bidirecional.

<!--en:26a59434-->
Para definir difusão sobre um vocabulário finito, :citet:`Hoogeboom.Nielsen.Jaini.ea.2021` e :citet:`Austin.Johnson.Ho.ea.2021` substituíram a perturbação gaussiana por uma cadeia de Markov de estados discretos governada por matrizes de transição $\mathbf{Q}_t$. Em texto e códigos discretos, o processo de corrupção mais eficaz é o *kernel absorvente (de mascaramento)*, que substitui tokens independentemente por um símbolo de máscara $[\textrm{M}]$ até que a sequência seja completamente apagada. Sob essa cadeia absorvente, o limite inferior variacional da :numref:`sec_diffusion-design-space` simplifica-se em uma função objetivo de entropia cruzada mascarada ponderada :cite:`Sahoo.Arriola.Schiff.ea.2024,Shi.Han.Wang.ea.2024`. Nesta seção, deduzimos a cadeia de Markov absorvente e seu limite variacional, analisamos o erro de independência incorrido ao desmascarar múltiplos tokens em paralelo em uma versão quantizada de dois tokens da mistura de três modas e em imagens binárias do Fashion-MNIST, e conectamos a difusão mascarada a modelos de linguagem autorregressivos e mascarados (:numref:`sec_transformer` e :numref:`sec_gpt`).

<!--en:a18c4881-->
## Corrompendo Tokens

<!--en:6038689a-->
Exigimos de um processo direto para tokens aquilo que a cadeia gaussiana da :numref:`sec_diffusion-gaussian-paths` oferecia: marginais e distribuições a posteriori em forma fechada, e um estado final que não carregue nenhuma informação sobre os dados.

<!--en:965725d3-->
### Matrizes de Transição

<!--en:71b55519-->
Primeiro, uma mudança de notação. Para acompanhar os artigos sobre difusão discreta, $t = 1, \ldots, T$ agora é um inteiro que conta os passos, o papel que $k$ desempenhava na cadeia gaussiana. A rede ainda recebe $t/T$, o tempo no relógio do capítulo.

<!--en:cd5d66ac-->
Suponha que um token assuma um entre $K$ valores, escrito como um vetor-linha *one-hot* $\mathbf{x} \in \{0, 1\}^K$. Ruído para um token é uma mudança aleatória de seu valor, dada por *matrizes de transição* $\mathbf{Q}_t \in [0, 1]^{K \times K}$ cujas linhas somam um: $[\mathbf{Q}_t]_{ij}$ é a probabilidade de passar do valor $i$ para o valor $j$ no passo $t$. Essas são as matrizes estocásticas por linha do método de Monte Carlo via cadeias de Markov (:numref:`sec_mdl-bayes-mcmc`): uma distribuição é um vetor-linha, multiplicado por $\mathbf{Q}_t$ à direita. Assim,

<!--en:3c1676ba-->
em que $\mathrm{Cat}(\mathbf{x}; \mathbf{p})$ é a distribuição categórica com vetor de probabilidades $\mathbf{p}$, aqui a linha de $\mathbf{Q}_t$ selecionada pelo valor corrente. Uma sequência de $L$ tokens é corrompida executando a cadeia em cada posição de forma independente. Compor duas transições multiplica suas matrizes, de modo que, por indução em $t$, a marginal após $t$ passos é

<!--en:94675da4-->
A distribuição a posteriori de um passo dadas ambas as suas extremidades decorre da regra de Bayes e da propriedade de Markov,

<!--en:5ec85c22-->
em que $\odot$ é o produto elemento a elemento: cada predecessor possível é ponderado por sua probabilidade dado o início e por sua probabilidade de conduzir ao $\mathbf{x}_t$ observado.

<!--en:a6ee19f1-->
Um token binário que inverte seu valor com probabilidade $0.1$ a cada passo mostra a distribuição a posteriori em ação. Aqui $\mathbf{Q}_1 = \mathbf{Q}_2 = \left(\begin{smallmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{smallmatrix}\right)$. Comece no primeiro valor, $\mathbf{x}_0 = (1, 0)$, e suponha que após dois passos o token exiba o segundo valor, $\mathbf{x}_2 = (0, 1)$. Isso ocorre com probabilidade $0.9 \cdot 0.1 + 0.1 \cdot 0.9 = 0.18$, o denominador. Para o estado intermediário, $\mathbf{x}_2 \mathbf{Q}_2^\top = (0.1, 0.9)$ e $\mathbf{x}_0 \bar{\mathbf{Q}}_1 = (0.9, 0.1)$. Seu produto elemento a elemento é $(0.09, 0.09)$, e dividir por $0.18$ resulta em $(1/2, 1/2)$. O token inverteu uma única vez e, dadas ambas as extremidades, é igualmente provável que a inversão tenha ocorrido no primeiro ou no segundo passo.

<!--en:2d2af037-->
### O Kernel Absorvente

<!--en:51bd260e-->
O limite precisa de uma forma fechada para $\bar{\mathbf{Q}}_t$, e o amostrador, de um estado inicial conhecido. O *kernel absorvente* de :citet:`Austin.Johnson.Ho.ea.2021` fornece ambos. Ele amplia o vocabulário com um valor adicional, a *máscara* $[\textrm{M}]$, e leva cada token para lá com probabilidade $\beta_t$ no passo $t$; um token mascarado permanece mascarado:

<!--en:4758fb21-->
em que $\mathbf{1}$ é o vetor-coluna de uns e $\mathbf{e}_{\textrm{M}}$ é o vetor-coluna *one-hot* da máscara, de modo que cada linha de $\mathbf{1} \mathbf{e}_{\textrm{M}}^\top$ concentra toda a sua massa na máscara.

<!--en:ce437910-->
Produtos de tais matrizes colapsam. Escreva $\mathbf{P} = \mathbf{1} \mathbf{e}_{\textrm{M}}^\top$. Como $\mathbf{e}_{\textrm{M}}^\top \mathbf{1} = 1$, temos $\mathbf{P}^2 = \mathbf{P}$ e, portanto, $(a\mathbf{I} + b\mathbf{P})(c\mathbf{I} + d\mathbf{P}) = ac\, \mathbf{I} + (ad + bc + bd)\, \mathbf{P}$. Quando $a + b = c + d = 1$, o segundo coeficiente é igual a $1 - ac$, de modo que o coeficiente de $\mathbf{I}$ se multiplica ao longo da cadeia. Seja $\bar{\alpha}_t = \prod_{s \leq t} (1 - \beta_s)$, o mesmo produto da cadeia gaussiana da :numref:`sec_diffusion-gaussian-paths`. Lá ele era o quadrado do peso do ponto limpo; aqui tem um significado mais direto: a probabilidade de um token sobreviver a $t$ passos sem ser mascarado. Então

<!--en:1cf6454b-->
A cadeia nunca confunde um token com outro; ela apenas apaga. Um cronograma com $\bar{\alpha}_T = 0$ termina na sequência totalmente mascarada (:numref:`fig_diffusion-masking`), que não carrega nenhuma informação sobre os dados, assim como a cadeia gaussiana termina em ruído puro. A outra escolha comum, o *kernel uniforme*, reamostra um token uniformemente do vocabulário :cite:`Hoogeboom.Nielsen.Jaini.ea.2021` (Exercício :exref:`ex_discrete-diffusion-uniform-kernel`).

<!--en:b888af41-->
![A cadeia absorvente em nove tokens. Na direção direta, cada token é substituído independentemente pela máscara (desenhada como ?) com probabilidade $\beta_t$ por passo e permanece mascarado; após $T$ passos, todos os tokens estão mascarados. Na direção reversa, o modelo prevê os tokens mascarados a partir da sequência parcialmente mascarada, e um token revelado nunca é alterado.](../img/mdl-diffusion-masking.svg)

<!--en:69e1ef78-->
Usaremos o kernel absorvente daqui em diante. Ele obteve as melhores verossimilhanças em texto nas comparações de Austin et al., e sua distribuição a posteriori é a mais simples possível. Ele também abre mão de algo. Na direção reversa, a cadeia apenas revela, de modo que o amostrador se compromete com cada token que escreve, exatamente como faz um modelo da esquerda para a direita. Cadeias que reamostram tokens, como o kernel uniforme, e amostradores que voltam a mascarar tokens já revelados, como o ReMDM :cite:`Wang.Schiff.Sahoo.ea.2025`, conseguem revisar um erro inicial (:numref:`sec_diffusion-further-reading`).

<!--en:76511b7f-->
## O Limite Mascarado

<!--en:288b968e-->
Para treinar uma cadeia reversa precisamos de uma perda, e o limite variacional da :numref:`sec_diffusion-design-space` oferece uma.

<!--en:ff7849fa-->
### O Mesmo Limite, um Alvo Diferente

<!--en:3118e594-->
O modelo reverso é uma cadeia de Markov $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$, iniciada na sequência totalmente mascarada. A :numref:`sec_diffusion-design-space` limitou a log-verossimilhança negativa de tal cadeia por

<!--en:e85c4b9b-->
Esse é o negativo do limite inferior da evidência da :numref:`sec_mdl-latent-em-elbo`, tomando a cadeia direta como distribuição variacional. Sua dedução usou apenas a propriedade de Markov e a regra de Bayes, de modo que vale para tokens exatamente como está.

<!--en:a633538f-->
O que muda é o alvo. Para ruído gaussiano, a rede previa o ruído, a velocidade ou o ponto limpo, cada um sendo uma função afim de uma única média a posteriori $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ (:numref:`sec_diffusion-denoising`). Para um token *one-hot*, essa média a posteriori é o vetor de probabilidades dos valores que o token limpo pode assumir; portanto, prever essa distribuição é a forma discreta do removedor de ruído pelo qual este capítulo começou. Seguindo :citet:`Austin.Johnson.Ho.ea.2021`, a rede produz, para cada posição $i$, uma distribuição $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ sobre os valores limpos dada toda a sequência corrompida, e a transição reversa tira a média da verdadeira distribuição a posteriori sobre essa previsão,

<!--en:fd2a5c6e-->
posição por posição, tomando a previsão em uma posição não mascarada como o próprio token observado. Para um único token, uma previsão perfeita transforma isso na verdadeira transição reversa (Exercício :exref:`ex_discrete-diffusion-two-forms`a). Para uma sequência, falta-lhe um aspecto: posições que revertem no mesmo passo são sorteadas independentemente umas das outras, ao passo que a verdadeira transição reversa as sorteia em conjunto. Boa parte desta seção trata do custo dessa limitação.

<!--en:3042d67f-->
### A Distribuição a Posteriori da Cadeia Absorvente

<!--en:44d7502f-->
**Proposição (distribuição a posteriori da cadeia absorvente).** *Sob o kernel absorvente com $\beta_1 > 0$, de modo que $\bar{\alpha}_t < 1$ para todo $t \geq 1$, considere uma posição com valor limpo $\mathbf{x}_0 \neq [\textrm{M}]$. Se $\mathbf{x}_t = \mathbf{x}_0$, então $\mathbf{x}_{t-1} = \mathbf{x}_0$ com probabilidade um. Se $\mathbf{x}_t = [\textrm{M}]$, então*

<!--en:1acf3433-->
*e nenhum outro valor tem probabilidade positiva.*

<!--en:990f78fb-->
**Demonstração.** Avalie a :eqref:`eq_diffusion-discrete-posterior` usando a :eqref:`eq_diffusion-absorbing-kernel` e a :eqref:`eq_diffusion-discrete-qbar`. O vetor $\mathbf{x}_0 \bar{\mathbf{Q}}_{t-1}$ coloca massa $\bar{\alpha}_{t-1}$ em $\mathbf{x}_0$ e $1 - \bar{\alpha}_{t-1}$ na máscara, de modo que apenas esses dois predecessores são possíveis. Se $\mathbf{x}_t = \mathbf{x}_0$, o vetor $\mathbf{x}_t \mathbf{Q}_t^\top$ tem o elemento $1 - \beta_t$ em $\mathbf{x}_0$ e o elemento $0$ na máscara, pois uma máscara nunca retorna a um token, e a distribuição a posteriori é uma massa pontual. Se $\mathbf{x}_t = [\textrm{M}]$, os elementos são $\beta_t$ em $\mathbf{x}_0$ e $1$ na máscara, logo a distribuição a posteriori não normalizada vale $\bar{\alpha}_{t-1}\beta_t$ em $\mathbf{x}_0$ e $1 - \bar{\alpha}_{t-1}$ na máscara. Sua soma, $1 - \bar{\alpha}_{t-1}(1 - \beta_t) = 1 - \bar{\alpha}_t$, é o denominador $q(\mathbf{x}_t = [\textrm{M}] \mid \mathbf{x}_0)$, e $\bar{\alpha}_{t-1}\beta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$. $\blacksquare$

<!--en:c12e5b76-->
Um passo para trás, um token mascarado ou permanece mascarado ou reverte ao seu valor limpo. O modelo reverso :eqref:`eq_diffusion-x0-parameterization`, portanto, copia as posições não mascaradas de $\mathbf{x}_t$ e substitui cada posição mascarada, de forma independente, por um sorteio de $p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ com a probabilidade de reversão.

<!--en:8d1277d7-->
### Uma Entropia Cruzada Ponderada

<!--en:48424cae-->
O modelo reverso copia o que está visível e preenche apenas máscaras, de modo que somente as posições mascaradas podem gerar custo no limite. O próximo resultado, obtido nesta forma por :citet:`Sahoo.Arriola.Schiff.ea.2024` e :citet:`Shi.Han.Wang.ea.2024`, é o resultado central desta seção: esse custo é uma entropia cruzada.

<!--en:bf6e837c-->
**Proposição (limite da difusão mascarada).** *Para o kernel absorvente com $\bar{\alpha}_0 = 1$, $\bar{\alpha}_t < 1$ para $t \geq 1$ e $\bar{\alpha}_T = 0$, e para o modelo reverso recém-descrito,*

<!--en:5fb06c66-->
**Demonstração.** O termo a priori se anula: $\bar{\alpha}_T = 0$ torna $q(\mathbf{x}_T \mid \mathbf{x}_0)$ a massa pontual na sequência totalmente mascarada, que também é $p(\mathbf{x}_T)$. Tanto $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ quanto $p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ se fatoram entre as posições, de modo que cada divergência é uma soma de divergências por posição. Em uma posição não mascarada, ambas as distribuições são a mesma massa pontual e a divergência é zero. Em uma posição mascarada, escreva $w_t = (\bar{\alpha}_{t-1} - \bar{\alpha}_t) / (1 - \bar{\alpha}_t)$. A verdadeira distribuição a posteriori coloca $1 - w_t$ na máscara e $w_t$ em $\mathbf{x}_0^i$; o modelo coloca $1 - w_t$ na máscara e $w_t\, p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ nos tokens; logo,

<!--en:f437fce7-->
Isso cobre $t = 2, \ldots, T$. O termo de reconstrução é $\mathbb{E}[-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0 \mid \mathbf{x}_1)]$. Como $w_1 = (1 - \bar{\alpha}_1)/(1 - \bar{\alpha}_1) = 1$, o modelo substitui cada posição mascarada no passo $1$ por um sorteio de $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_1)$ e copia o restante; assim, esse termo é igual à soma de $-\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_1)$ sobre as posições mascaradas, que é o termo $t = 1$ da soma. $\blacksquare$

<!--en:e834479c-->
Essa é a perda de um modelo de linguagem mascarado com duas diferenças: a taxa de mascaramento percorre todos os níveis, do nada ao tudo, em vez de permanecer fixa em um único valor, e cada nível carrega seu próprio peso. Dividido por $\log 2$ e pelo número de tokens, o limite é um comprimento de código em bits por token (:numref:`sec_mdl-coding-compression`), unidade na qual o leremos em imagens.

<!--en:94dcb8ab-->
Sob o *cronograma linear* $\bar{\alpha}_t = 1 - t/T$, uma fração $t/T$ dos tokens está mascarada no passo $t$, e $w_t = (1/T)/(t/T) = 1/t$. Um erro em uma sequência fortemente mascarada pesa menos que o mesmo erro em uma sequência levemente mascarada. Como o número de posições mascaradas cresce proporcionalmente a $t$, cada passo carrega a mesma contagem ponderada esperada de posições mascaradas, $L/T$ para $L$ tokens; os passos diferem apenas na dificuldade de prever seus tokens mascarados.

<!--en:1c449fd9-->
A soma também é uma soma de Riemann. Escreva $\ell(\mathbf{x}_0, \mathbf{x})$ para a entropia cruzada nas posições mascaradas de $\mathbf{x}$ — a soma interna da :eqref:`eq_diffusion-masked-loss` — e faça $T \to \infty$ com $\bar{\alpha}_t = \bar{\alpha}(t/T)$ para uma função decrescente no relógio do capítulo, com dados no instante $0$ e a sequência totalmente mascarada no instante $1$. Como $t$ agora conta passos, escrevemos $\tau = t/T$ para o tempo. Então $w_t \approx -\bar{\alpha}'(\tau)/(T(1 - \bar{\alpha}(\tau)))$. Seu fator $1/T$ é a largura $d\tau$ de um passo, de modo que o limite tende a

<!--en:9dfab90c-->
Substitua agora a probabilidade de mascaramento $u = 1 - \bar{\alpha}(\tau)$ (nesta seção, $u$ é uma probabilidade, não uma velocidade). Como $du = -\bar{\alpha}'(\tau)\, d\tau$, a integral se torna

<!--en:13dd5814-->
em que $\mathbb{E}_u$ mascara cada token independentemente com probabilidade $u$. Para uma rede informada da probabilidade de mascaramento em vez do tempo, esse valor assintótico não depende do cronograma — o análogo discreto da invariância ao cronograma do limite gaussiano (:numref:`sec_diffusion-design-space`) :cite:`Kingma.Salimans.Poole.ea.2021`.

<!--en:60bfca58-->
De fato, a melhor rede não precisa de nenhum dos dois. Quais posições são mascaradas é decidido por sorteios de moeda que nunca olham para os tokens. Uma vez que a entrada mostra quais posições estão mascaradas e o que as demais contêm, o tempo nada acrescenta sobre os tokens ocultos. A melhor previsão em uma posição mascarada — a distribuição condicional de seu token dados os tokens visíveis — portanto não depende do tempo de modo algum :cite:`Ou.Nie.Xue.ea.2025` (Exercício :exref:`ex_discrete-diffusion-time-agnostic`).

<!--en:e87b8afb-->
Leitores de artigos recentes encontrarão esse limite sob outra forma: uma *cadeia de Markov em tempo contínuo* que mascara cada token sobrevivente à taxa $-\bar{\alpha}'(\tau)/\bar{\alpha}(\tau)$ :cite:`Campbell.Benton.DeBortoli.ea.2022`, invertida com o auxílio de razões de probabilidades entre sequências que diferem em um único token :cite:`Lou.Meng.Ermon.2024`. Para o kernel absorvente, tal razão é uma função conhecida do tempo multiplicada pela condicional limpa que nossa rede prevê :cite:`Ou.Nie.Xue.ea.2025`, de modo que ambas as perspectivas treinam o mesmo objeto.

<!--en:8f35283e-->
A função `masked_loss` estima o limite com um passo $t$ por sequência, dados o cronograma `alpha_bar` (os valores $\bar{\alpha}_0, \ldots, \bar{\alpha}_T$) e o índice `mask_id` da máscara; o fator $T$ torna um passo sorteado uniformemente não viesado para a soma sobre os passos. A soma percorre todos os eixos após o primeiro, de modo que pares de tokens e imagens compartilham a mesma função. Nossas redes ainda recebem $t/T$, para manter as interfaces do capítulo; o Exercício :exref:`ex_discrete-diffusion-time-agnostic` mede quão pouco o modelo treinado em pares faz uso dessa entrada.

<!--en:abad2af4-->
## Amostragem por Desmascaramento

<!--en:4906586e-->
Uma rede treinada fornece uma distribuição em cada posição mascarada. A geração precisa decidir quais posições preencher, e quando.

<!--en:abd82a27-->
### Revelações Paralelas e o Erro de Independência

<!--en:b91d9d37-->
A geração parte da sequência totalmente mascarada. No passo $t$, uma passagem direta fornece $p_{\boldsymbol{\theta}}(\cdot \mid \mathbf{x}_t)$ em cada posição mascarada; cada posição mascarada sorteia um token candidato e o aceita com probabilidade $w_t$. Assim como nos amostradores gaussianos da :numref:`sec_diffusion-samplers`, preferimos não gastar $T$ avaliações da rede, então escolhemos níveis $T = t_0 > t_1 > \cdots > t_S = 0$ e saltamos entre eles. Pular níveis equivale a compor kernels e, pelo colapso demonstrado acima, um produto de kernels absorventes é novamente absorvente. A cadeia mais grossa possui, portanto, as marginais :eqref:`eq_diffusion-discrete-qbar` em seus níveis, e a proposição se aplica a ela sem alterações: a função `unmask` salta de $t_k$ para $t_{k+1}$ revelando cada token mascarado com probabilidade $(\bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}) / (1 - \bar{\alpha}_{t_k})$.

<!--en:0a499ed3-->
As decisões de revelação nunca consultam a rede, de modo que podemos dizer de antemão quando cada token aparece. As probabilidades de permanecer mascarado, $(1 - \bar{\alpha}_{t_{k+1}})/(1 - \bar{\alpha}_{t_k})$, multiplicam-se ao longo dos saltos e se cancelam telescopicamente: um token continua mascarado no nível $t_k$ com probabilidade $1 - \bar{\alpha}_{t_k}$, exatamente como sob a cadeia direta. Ele é, portanto, revelado no salto $k$, para $k = 0, \ldots, S - 1$, com probabilidade $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$, independentemente das demais posições.

<!--en:3b3d2d0f-->
A previsão da rede é um produto sobre as posições. Tokens revelados no mesmo salto são, por conseguinte, sorteados independentemente uns dos outros, cada qual de sua própria distribuição prevista, enquanto tokens revelados em saltos diferentes são sorteados um após o outro, cada um condicionado nos que já foram revelados. Qual é o custo dessa independência? Comecemos pelo menor caso em que ela pode custar algo: dois tokens.

<!--en:4ce8897c-->
O exemplo recorrente do capítulo os fornece. Trata-se da mistura de três gaussianas no plano com médias $(-2.5, -1.5)$, $(2.5, -1.5)$ e $(0, 2.5)$, pesos $0.5$, $0.3$ e $0.2$, e desvio padrão $0.5$ (:numref:`sec_diffusion-denoising`). Quantizar o plano em uma grade $32 \times 32$ sobre $[-5, 5]^2$ transforma cada amostra em um par de tokens, os índices de sua célula ao longo dos dois eixos. A tabela $p$ dos pares tem três manchas (blobs), uma por moda. Suas marginais $p^1$ e $p^2$ apresentam três picos ao longo do primeiro eixo, mas apenas dois ao longo do segundo, já que duas modas compartilham a mesma altura. O produto das marginais, $p^1 \otimes p^2$, sorteia os dois tokens de forma independente e coloca uma mancha em cada cruzamento entre um pico de uma e um pico da outra: seis manchas, três delas onde não há dados.

<!--en:9229e90e-->
Considere agora uma rede *exata*, cuja previsão em cada posição mascarada seja a verdadeira distribuição condicional daquele token dados os não mascarados. Com $S$ saltos iguais sob o cronograma linear, $\Delta_k = 1/S$ em cada salto, logo ambos os tokens são revelados no mesmo salto com probabilidade $S \cdot (1/S)^2 = 1/S$, evento no qual o par provém de $p^1 \otimes p^2$. Caso contrário, um token é sorteado de sua marginal e o outro mais tarde de sua condicional, e o par provém de $p$. O amostrador sorteia da mistura

<!--en:98d9a40f-->
Em variação total — metade da soma das diferenças absolutas entre duas tabelas de probabilidade —, essa mistura dista $\mathrm{TV}(p^1 \otimes p^2, p)/S$ de $p$. O erro cai com o inverso do número de passos e cresce com a dependência entre os tokens.

<!--en:aa78435a-->
Podemos prever o erro de um passo antes de fazer qualquer cálculo. As três manchas fantasmas do produto recebem $0.5 \cdot 0.2 + 0.3 \cdot 0.2 + 0.2 \cdot 0.8 = 0.32$ da massa e, se nenhuma mancha se sobrepusesse, essa seria a variação total. As probabilidades das células se fatoram em integrais gaussianas unidimensionais, de modo que a célula abaixo calcula $p$ exatamente, junto com sua entropia, a informação mútua dos dois tokens e o erro do amostrador de uma rede exata para quatro contagens de passos.

<!--en:62cb2dd9-->
O amostrador de um único passo desloca indevidamente $0.314$ da massa — um pouco menos que os $0.32$ previstos porque manchas vizinhas se sobrepõem ligeiramente —, e trinta e dois passos reduzem o erro para $0.010$.

<!--en:bee37495-->
### Revelações Ordenadas por Confiança

<!--en:9db219f4-->
Muitos amostradores práticos não revelam posições ao acaso. O MaskGIT :cite:`Chang.Zhang.Jiang.ea.2022` e o modelo de linguagem por difusão LLaDA :cite:`Nie.Zhu.You.ea.2025` sorteiam um candidato em cada posição mascarada, mantêm os candidatos mais prováveis segundo suas próprias distribuições previstas e voltam a mascarar os demais. Esse *remascaramento por confiança* escolhe quais tokens revelar com base nos valores que sorteou. Isso é melhor que uma ordem aleatória? A tabela de dois tokens responde sem nenhum treinamento. Para dois tokens, o remascaramento por confiança sorteia ambos de suas marginais, $A \sim p^1$ e $B \sim p^2$, mantém o sorteio mais provável sob sua própria marginal e sorteia novamente o outro a partir de sua condicional dado o valor mantido. Sua tabela de saída é

<!--en:2dd998ac-->
em que o primeiro termo mantém o sorteio $a$ do primeiro token e o segundo mantém o sorteio $b$ do segundo. A célula compara essa tabela com as de um passo, dois saltos aleatórios e uma ordem fixa (primeiro token de sua marginal, segundo de sua condicional).

<!--en:1d3c8edf-->
Com condicionais exatas, uma ordem fixada antes de os tokens serem sorteados — da esquerda para a direita ou aleatória — é exata quando revela um token por passo, como mostra a ordem fixa. Dois saltos aleatórios revelam ambos os tokens juntos metade das vezes e reduzem à metade o erro de um passo. Surpreendentemente, o remascaramento por confiança, que também revela um token por passo mas escolhe a ordem a partir dos valores sorteados, termina mais longe de $p$ do que dois saltos aleatórios: $0.179$ contra $0.157$. A fórmula explica o porquê. Um sorteio proveniente de uma moda pequena tem baixa probabilidade marginal, de modo que tende a perder a comparação e ser sorteado novamente a partir de uma condicional dado o vencedor que raramente conduz de volta à moda pequena. O amostrador busca modas dominantes: a menor moda cai de $0.2$ para cerca de $0.07$, e a entropia recua de $4.84$ para $4.41$ nats. Em texto, menor entropia frequentemente soa como maior fluência e, com uma rede imperfeita, pode ser útil revelar primeiro as posições fáceis. Mas o limite não descreve esse amostrador e não consegue detectar seu viés: ele avalia previsões sob máscaras aleatórias, isto é, descreve o amostrador em ordem aleatória.

<!--en:87124d53-->
## Removedores de Ruído Treinados

<!--en:dca92cf6-->
Até aqui, todos os números vieram de uma tabela exata. Agora treinamos redes: primeiro no par de tokens, onde cada erro pode ser atribuído à sua fonte, e depois em imagens.

<!--en:cefbc8a2-->
### A Mistura Quantizada

<!--en:68f906cf-->
A rede para o par recebe a codificação *one-hot* de ambos os tokens, com a máscara como um trigésimo terceiro valor no índice $K$, juntamente com o tempo $t/T$, e produz logits sobre os $32$ valores limpos em cada posição. O cronograma é linear com $T = 32$ passos.

<!--en:7c0e1ab8-->
Treinamos a rede com `d2l.train_regression` (:numref:`sec_diffusion-denoising`) em novos sorteios da mistura, 512 pares por lote, cada um com um passo sorteado uniformemente, usando uma taxa de aprendizado que decai ao longo de um cosseno por 6000 atualizações.

<!--en:bd4e1baf-->
Com duas posições, a esperança no limite pode ser calculada exatamente. Em cada passo há três padrões de máscara com pelo menos uma máscara. Um padrão com $m$ máscaras tem probabilidade $u^m (1 - u)^{2 - m}$, em que $u = 1 - \bar{\alpha}_t$, e os 1024 pares são ponderados pela tabela. Essa média não pode ficar abaixo da entropia da tabela, a menor log-verossimilhança negativa média que qualquer modelo pode atingir (:numref:`sec_mdl-information_theory`). Quão perto uma rede consegue chegar?

<!--en:06450b94-->
Calculemos esse valor para uma rede exata, escrevendo $X^1$ e $X^2$ para os dois tokens de um par sorteado da tabela. O limite avalia cada token no passo em que a cadeia reversa o revela: o peso $w_t$ multiplicado pela probabilidade $1 - \bar{\alpha}_t$ de o token estar mascarado no passo $t$ vale $\bar{\alpha}_{t-1} - \bar{\alpha}_t$, a probabilidade de a cadeia reversa revelá-lo no passo $t$. Quando os tokens são revelados em passos diferentes, o primeiro é previsto a partir de sua marginal e o segundo a partir de sua condicional dado o primeiro; juntos eles custam $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$, nada além disso. Dois tokens revelados no mesmo passo são previstos independentemente a partir de suas marginais e custam $H(X^1) + H(X^2)$ em vez de $H(X^1, X^2)$, um excesso igual à informação mútua $I(X^1; X^2)$ (:numref:`sec_mdl-mutual-information`). Sob o cronograma linear, cada token é revelado em um dado passo com probabilidade $1/T$, de modo que ambos são revelados no mesmo passo com probabilidade $T \cdot (1/T)^2 = 1/T$, e uma rede exata atinge

<!--en:7304284a-->
(o Exercício :exref:`ex_discrete-diffusion-revealed-together` transforma esse argumento em uma demonstração válida para todo cronograma). Nenhuma rede que preveja as posições de forma independente pode ficar abaixo desse piso, $4.840 + 0.479/32 \approx 4.855$ nats. Quando $T \to \infty$, nunca dois tokens são revelados no mesmo passo, e o piso recua até a entropia.

<!--en:e0b5d0a8-->
O limite fica menos de dois centésimos de nat acima da entropia: o modelo aprendeu a marginal de cada token e sua condicional dado o outro. Quase toda a diferença vem do piso; o excesso da própria rede sobre o piso é da ordem de um milésimo de nat. O piso não é mera folga do limite: o amostrador de trinta e dois passos de uma rede exata modela $(1 - 1/32)\, p + (1/32)\, p^1 \otimes p^2$ em vez de $p$. O limite e o amostrador concordam sobre o que se perde.

<!--en:9c2e5bc8-->
O amostrador treinado perde o mesmo? Com dois tokens, sua tabela de saída pode ser somada exatamente em vez de amostrada. Cada token é revelado no salto $k$ com probabilidade $\Delta_k$ (`pi` no código), independentemente do outro. Tokens revelados juntos são sorteados das duas marginais da rede naquele nível, e um token revelado depois, de sua condicional dado o primeiro. `conditionals` lê essas previsões de um modelo de pares, e `sampler_table` soma sobre os saltos; alimentada com as marginais e condicionais verdadeiras, ela deve reproduzir os erros da rede exata exibidos anteriormente.

<!--en:5e326cb0-->
Dada uma função `cond` com a assinatura de `conditionals`, `sampler_table` soma sobre todas as combinações de saltos para formar a distribuição exata de saída do amostrador por desmascaramento de $S$ passos, que comparamos com a `table` conjunta verdadeira tanto para `pair_model` quanto para `exact` em $S \in \{32, 8, 2, 1\}$:

<!--en:387b6941-->
A coluna exata reproduz $0.314/S$, e o amostrador treinado a acompanha em cada contagem de passos. O erro próprio da rede — a distância entre a tabela treinada e a exata — vale cerca de $0.01$ para todo $S$. Esse erro dobra a distância em trinta e dois passos, $0.020$ contra $0.010$, e quase não importa em um ou dois passos. Mais passos não conseguem removê-lo; apenas uma rede melhor consegue.

<!--en:96a67ca5-->
Os painéis abaixo mostram 2000 pares de dados e 2000 pares de cada amostrador, gerados com `unmask`, cada um posicionado aleatoriamente dentro de sua célula. O amostrador de um passo preenche as três manchas fantasmas, onde a coluna de uma moda cruza a linha de outro.

<!--en:5eee50d2-->
### Imagens como Tokens Binários

<!--en:a21e47ef-->
Dois tokens revelam o mecanismo; uma imagem o mostra em escala. A difusão mascarada para imagens opera sobre os códigos discretos de um tokenizador aprendido :cite:`Chang.Zhang.Jiang.ea.2022`. Pixels binários fazem o papel desses códigos aqui porque dispensam tokenizador. Limiarizar o Fashion-MNIST na metade da intensidade transforma cada pixel em um token com dois valores, e um pixel mascarado assume um terceiro valor. Uma imagem passa a ser uma sequência de 784 tokens em uma grade, de modo que a rede pode ser a U-Net do capítulo (:numref:`sec_diffusion-images`); ela recebe a codificação *one-hot* como três canais de entrada e retorna os logits do pixel limpo como dois canais de saída. A perda e o amostrador são os mesmos do par, com um cronograma linear de $T = 100$ passos e a máscara no índice 2.

<!--en:f8b0eec9-->
O treinamento leva 6000 atualizações em lotes de 128 imagens, com taxa de aprendizado constante e uma média móvel dos pesos com meia-vida de 1000 atualizações.

<!--en:35b02d21-->
Estimamos o limite em 1000 imagens retidas para avaliação, com uma máscara aleatória por imagem e nível, e o comparamos com a entropia cruzada de um modelo que trata os pixels como independentes, usando a frequência do branco em cada posição no conjunto de treinamento.

<!--en:72143753-->
O limite resulta em cerca de 0.17 bits por pixel, contra cerca de 0.70 para pixels independentes: lidos como comprimentos de código, cerca de 135 bits para uma peça retida em vez de cerca de 550. Pixels independentes são uma régua fraca, sem dúvida, já que quase qualquer modelo que observe os vizinhos de um pixel os supera com folga. O que o experimento estabelece é o tamanho da diferença: modelar a dependência entre os pixels economiza pelo menos três quartos do comprimento de código de pixels independentes, e a rede aprendeu dependência suficiente para alcançar isso. O concorrente justo seria um modelo do mesmo porte que revelasse os pixels um por vez em ordem de varredura (raster). Não treinamos um modelo assim aqui; a :numref:`subsec_diffusion-autoregression` relata como a difusão mascarada e modelos da esquerda para a direita se comparam em texto.

<!--en:26ba011e-->
O amostrador gera 1000 imagens em cem passos; a grade exibe as primeiras 48.

<!--en:adc0cdf4-->
A maioria das amostras são peças binárias reconhecíveis, mais rústicas que as amostras em tons de cinza das seções anteriores; cerca de uma em cada cinco é um fragmento ou está quase vazia. Seis mil atualizações deixam a U-Net subtreinada, o que é aceitável aqui: o experimento trata do limite e do número de passos, não da melhor peça de roupa. Cada um dos cem saltos revela cerca de oito pixels, sorteados de previsões que enxergam todos os pixels revelados em saltos anteriores. A próxima grade usa quatro saltos de cerca de 200 pixels cada.

<!--en:dd641660-->
Nenhuma peça sobrevive. O primeiro salto sorteia seus pixels independentemente a partir de previsões para uma imagem totalmente mascarada, que sabem apenas onde as peças costumam ficar, e cada salto subsequente condiciona-se nesse ruído. O que resta é o contorno de uma peça — com mais frequência o de uma peça média do que o de qualquer peça específica — preenchido por textura granulada.

<!--en:423a8961-->
Para medir o que quatro passos perdem, contamos *salpicos* (speckles) — pixels que diferem de todos os seus quatro vizinhos — em 1000 imagens de cada tipo, e exibimos cada fração com seu erro padrão sobre as 1000 imagens. Um terceiro lote realiza 784 saltos, um pixel por salto em média, para mostrar o que cem passos ainda perdem. Os cem níveis da cadeia não comportam tantos saltos: `unmask` arredonda seus níveis para os da cadeia, e um salto entre dois níveis iguais nada revela. Esses saltos rodam, portanto, em um cronograma linear próprio de 784 níveis. A maioria de seus instantes $k/784$ cai entre os cem instantes nos quais a rede foi treinada (os últimos sete ficam abaixo do menor), e o número de pixels mascarados lhe informa o instante de qualquer maneira.

<!--en:630b8e2c-->
Os dados têm cerca de quatro salpicos por mil pixels interiores, e as amostras de quatro passos têm cerca de nove vezes mais: o equivalente em imagens às manchas fantasmas do par em um único passo. As amostras de cem passos têm cerca do dobro da contagem dos dados, e ali duas causas se misturam: cerca de oito pixels ainda surgem por salto, e a rede continua imperfeita após 6000 atualizações. A linha de 784 passos separa essas duas causas. Mais saltos encolhem o erro de independência e mantêm o erro próprio da rede onde estava, assim como no par, e revelar um pixel por salto elimina de dois terços a três quartos do excesso de cem passos. Poderia apenas o sorteio das imagens produzir essa queda? Ambas as linhas provêm da mesma rede, de modo que as 1000 imagens de cada uma são o único elemento aleatório na comparação. Cada contagem é uma média sobre imagens independentes, com erro padrão de 0.00016 a 0.0002, e a diferença entre duas médias desse tipo tem erro padrão de cerca de 0.00026; a queda observada é cerca de dez vezes maior. A maior parte do que cem passos perdem é, portanto, o erro de independência, e não a rede. O restante — que deixa as amostras de 784 passos com cerca de 1.3 vez os salpicos dos dados, ainda cerca de quatro erros padrão de diferença acima dos dados — vem do erro próprio da rede somado ao pequeno resíduo de independência quando um pixel raramente compartilha seu salto com um vizinho; o Exercício :exref:`ex_discrete-diffusion-pairs-revealed`e separa os dois efeitos.

<!--en:e449282d-->
## Vizinhos e Retrospectiva

<!--en:ebfe418b-->
Esta seção tratou a difusão mascarada em seus próprios termos. Seus vizinhos no livro são os modelos de linguagem da :numref:`sec_gpt` e da :numref:`sec_transformer`, e seus ancestrais são as seções anteriores deste capítulo.

<!--en:3e62b17a-->
### Difusão e Autorregressão

<!--en:c39c2aeb-->
Um leitor que tenha treinado o modelo de linguagem da :numref:`sec_gpt` há de querer saber como ele se relaciona com este. As tabelas de dois tokens respondem, bastando ordenar os amostradores pelo número de tokens que eles revelam por passo.

<!--en:ab02578d-->
Revele um token por passo em uma ordem fixa, da esquerda para a direita, e o amostrador terá a forma do modelo de linguagem da :numref:`sec_gpt`. Suas condicionais são as previsões da rede em entradas com um prefixo não mascarado e o restante mascarado. No par, trata-se da linha de ordem fixa na tabela das quatro ordens, a uma distância $0.000$ de $p$: com condicionais exatas, uma cadeia de revelações de um token por vez é exata, e sua perda é a entropia.

<!--en:2e15e121-->
Revele um token por passo em uma ordem uniformemente aleatória, e o amostrador torna-se um *modelo autorregressivo agnóstico à ordem* :cite:`Uria.Murray.Larochelle.2014`, cuja perda tira a média das log-verossimilhanças negativas de todas as ordens. :citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` mostraram que essa perda coincide com o limite em tempo contínuo da :numref:`subsec_diffusion-masked-ce` para uma rede que ignora o tempo (o Exercício :exref:`ex_discrete-diffusion-order-agnostic` o deduz com uma integral Beta), e :citet:`Ou.Nie.Xue.ea.2025` mostraram que ignorar o tempo não acarreta nenhuma perda, pois a melhor previsão para um token mascarado depende apenas dos tokens já revelados. Um modelo de difusão mascarada é, portanto, treinado como um modelo de linguagem sobre todas as ordens de uma só vez. Para uma rede exata, toda ordem fornece a mesma verossimilhança conjunta — a entropia dos dados —, de modo que seu limite em tempo contínuo é justo. Esse é o piso do par visto sob a ótica das ordens: quando $T \to \infty$, nunca dois tokens são revelados juntos, e o excesso $I/T$ se anula.

<!--en:302980fc-->
Revele vários tokens por passo, e o amostrador incorre no erro de independência: no par, $S$ saltos sorteiam $1/S$ da massa a partir do produto das marginais, e um limite de $T$ passos sobe em $I/T$. Em compensação, $S$ avaliações da rede geram $L$ tokens, onde um modelo da esquerda para a direita precisa de $L$.

<!--en:6510aee3-->
Os dois tipos de avaliação não têm o mesmo custo, porém. Um modelo da esquerda para a direita que armazena em cache suas chaves e valores (:numref:`sec_kv-cache`) processa apenas um novo token por passo. O removedor de ruído não possui máscara causal, de modo que um token revelado altera as ativações em todas as posições, nada pode ficar em cache e cada avaliação exige uma passagem completa sobre todas as $L$ posições. Contados em passagens de tokens, os custos são cerca de $L$ contra $S L$. A decodificação paralela economiza, portanto, passos sequenciais — e com eles latência —, embora seu custo aritmético total seja tipicamente maior. O Fast-dLLM :cite:`Wu.Zhang.Xue.ea.2026` recupera parte disso reutilizando caches aproximados entre passos, e a difusão em blocos :cite:`Arriola.Gokaslan.Chiu.ea.2025`, decodificando bloco após bloco com um cache exato sobre os blocos já concluídos.

<!--en:5ca15a75-->
No extremo oposto está o BERT :cite:`Devlin.Chang.Lee.ea.2018`, que oculta 15% dos tokens de um texto e os prevê a partir de ambos os lados; o modelo de linguagem mascarado da :numref:`sec_transformer` faz o mesmo, mascarando cada byte com probabilidade de 15%. Restrita a esse único nível de mascaramento, a perda :eqref:`eq_diffusion-masked-loss` reduz-se ao objetivo de tokens mascarados desses modelos — a soma das log-verossimilhanças negativas dos tokens ocultos —, a menos da substituição que o BERT faz de algumas máscaras por tokens aleatórios ou inalterados. Um modelo de linguagem mascarado é, portanto, um modelo de difusão discreta de um único passo :cite:`Austin.Johnson.Ho.ea.2021`, embora tenha visto apenas um nível de mascaramento; um amostrador que partisse da sequência totalmente mascarada lhe apresentaria entradas muito distantes de tudo o que viu no treinamento.

<!--en:969f7786-->
Entre esses extremos situam-se os atuais modelos de linguagem por difusão, cujo removedor de ruído é um transformer sem máscara causal, com um elemento extra no vocabulário para $[\textrm{M}]$ e sem entrada de tempo :cite:`Nie.Zhu.You.ea.2025`. O que eles ganham? Não verossimilhança quando os dados são abundantes: com dados novos o tempo todo, a difusão mascarada exige um fator constante a mais de computação que um modelo autorregressivo para atingir a mesma perda :cite:`Nie.Zhu.Du.ea.2025`. Quando os dados são escassos e repetidos muitas vezes, ela pode sair na frente :cite:`Prabhudesai.Wu.Zadeh.ea.2025`, o que os autores atribuem às máscaras aleatórias atuando como aumento de dados. O argumento em favor desses modelos apoia-se na decodificação paralela, que escreve muitos tokens por avaliação da rede e assim exige menos passos sequenciais, e no preenchimento de lacunas (infilling), que se condiciona no texto em ambos os lados de um trecho ausente.

<!--en:f855e60b-->
### Modelos de Difusão em Retrospectiva

<!--en:e235f60e-->
Exceto pela leitura complementar, o capítulo se encerra aqui — e, com ele, a parte Tópicos Avançados —, então olhemos para trás uma vez. Uma única ideia sustentou todas as seções: uma rede que prevê o ponto limpo a partir de um ponto ruidoso, em todos os níveis de ruído, é um gerador, e um amostrador transforma suas previsões em dados ao integrá-las. Para tokens, o ponto ruidoso tornou-se uma sequência parcialmente apagada, a previsão uma distribuição sobre os valores apagados e a integração uma sequência de revelações; o limite permaneceu inalterado.

<!--en:63601d02-->
Cada parte dessa resposta traz uma limitação, e quem trabalha na prática se depara com todas elas. A densidade surge na forma de um limite, e a ponderação que produz o melhor limite não é a que produz as melhores amostras (:numref:`sec_diffusion-design-space`). Uma regressão substitui o jogo adversário do :numref:`chap_gans`, mas amostrar chama a rede muitas vezes: mil vezes para a cadeia original do DDPM, algumas dezenas com um bom solucionador (:numref:`sec_diffusion-samplers`) e meia dúzia apenas após uma segunda rodada de treinamento que destila um estudante (:numref:`sec_diffusion-few-step`). Um espaço latente torna imagens grandes viáveis, porém acrescenta um segundo modelo, o autoencoder, treinado primeiro e depois congelado (:numref:`sec_diffusion-latent`). E, para texto, revelar muitos tokens por avaliação traz o erro de independência, além de o amostrador não poder voltar atrás no que escreveu.

<!--en:55fcb1bb-->
Várias questões permanecem em aberto. Estudantes de poucos passos treinados ao longo das trajetórias de seu professor ainda ficam atrás dele. Os estudantes que igualam ou superam seus professores adicionam um crítico à correspondência de distribuições e abrem mão do mapeamento determinístico entre ruído e amostra (:numref:`sec_diffusion-few-step`). Não se conhece nenhuma ponderação única que produza simultaneamente a melhor verossimilhança e as melhores amostras. Se a diferença de custo computacional entre difusão mascarada e autorregressão em texto persiste nas maiores escalas é algo que está sendo decidido por experimentos muito maiores que qualquer um deste livro[; a parte Modelos de Linguagem retorna aos modelos de linguagem por difusão entre as arquiteturas que examina (:numref:`sec_lm_architectures_fr`)]{.content-visible when-profile="staging"}.

<!--en:30ac03ff-->
## Resumo

<!--en:149affee-->
A difusão discreta corrompe tokens categóricos por meio de matrizes de transição estocásticas por linha $\mathbf{Q}_t$; sob o kernel absorvente, cada token sobrevive a $t$ passos com probabilidade $\bar\alpha_t = \prod_{s \le t}(1 - \beta_s)$ e, caso contrário, é substituído por $[\textrm{M}]$. Seu limite variacional para a log-verossimilhança negativa simplifica-se em uma soma ponderada de entropias cruzadas nos tokens mascarados com peso $w_t = (\bar\alpha_{t-1} - \bar\alpha_t)/(1 - \bar\alpha_t)$ ($1/t$ sob um cronograma linear) e limite de tempo contínuo $\int_0^1 \frac{1}{u}\, \mathbb{E}_u[\ell]\, du$, no qual o mascaramento independente torna a distribuição ótima do token limpo em uma posição mascarada agnóstica ao tempo. Como o modelo reverso se fatora entre as posições dentro de cada passo, desmascarar múltiplos tokens simultaneamente incorre em um erro de independência: em uma distribuição de dois tokens $p$, $S$ saltos lineares iguais amostram de $(1 - 1/S)p + (1/S)p^1 \otimes p^2$ com erro de variação total proporcional a $1/S$, e o piso do limite de $T$ passos excede a entropia $H(X^1, X^2)$ em $I(X^1; X^2)/T$. Vista através dos cronogramas de desmascaramento, a difusão mascarada conecta modelos clássicos de sequência: revelar um token por passo da esquerda para a direita recupera a modelagem autorregressiva (:numref:`sec_gpt`), revelar um token por passo em ordem aleatória recupera a autorregressão agnóstica à ordem, e treinar em uma única taxa fixa de mascaramento $u = 0.15$ recupera o BERT (:numref:`sec_transformer`).

<!--en:2294243a-->
## Exercícios

<!--en:26f0478c-->
1. **O kernel uniforme.** Suponha que a cadeia direta utilize o kernel uniforme $\mathbf{Q}_t = (1 - \beta_t)\, \mathbf{I} + \beta_t\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$ com $\beta_t > 0$ em todos os passos.
    1. Mostre que $\bar{\mathbf{Q}}_t = \bar{\alpha}_t\, \mathbf{I} + (1 - \bar{\alpha}_t)\, \tfrac{1}{K}\mathbf{1}\mathbf{1}^\top$ e que $\mathbf{x}_t = \mathbf{x}_0$ com probabilidade $\bar{\alpha}_t + (1 - \bar{\alpha}_t)/K$. Um token que exibe determinado valor no passo $t$ pode, portanto, ter sido reamostrado. Que pergunta sobre cada posição uma rede precisa responder sob esse kernel, mas não sob o kernel absorvente?
    1. Deduza a distribuição a posteriori $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ a partir da :eqref:`eq_diffusion-discrete-posterior`, tratando separadamente os casos $\mathbf{x}_t = \mathbf{x}_0$ e $\mathbf{x}_t \neq \mathbf{x}_0$. Mostre que, para $t \geq 2$, todos os $K$ valores têm probabilidade positiva, diferentemente do que ocorre na distribuição a posteriori de dois pontos :eqref:`eq_diffusion-masked-posterior`.
    1. Os termos de divergência do limite comparam essa distribuição a posteriori com o modelo reverso em cada posição. Por que eles são mais caros de avaliar do que o termo da soma na :eqref:`eq_diffusion-masked-loss`?
   :exlabel:`ex_discrete-diffusion-uniform-kernel`

<!--en:5c2cb4c8-->
1. [code] **Pares revelados juntos.** Suponha que o amostrador utilize os níveis $T = t_0 > t_1 > \cdots > t_S = 0$ sob um cronograma com $\bar{\alpha}_0 = 1$ e $\bar{\alpha}_T = 0$, e escreva $\Delta_k = \bar{\alpha}_{t_{k+1}} - \bar{\alpha}_{t_k}$ para o incremento de $\bar{\alpha}$ no salto $k$, em que $k = 0, \ldots, S - 1$.
    1. Na cadeia mais grossa sobre os níveis $t_k$, um token é revelado no salto $k$ com probabilidade $\Delta_k$, independentemente das demais posições. Mostre que dois tokens são revelados no mesmo salto com probabilidade $\rho = \sum_k \Delta_k^2$ e que, dentre todos os $S$ incrementos que somam um, incrementos iguais $\Delta_k = 1/S$ minimizam $\rho$.
    1. Mostre que, com uma rede exata, o amostrador sorteia os dois tokens da mistura quantizada a partir de $(1 - \rho)\, p + \rho\, p^1 \otimes p^2$.
    1. Para uma sequência de $L$ tokens e incrementos iguais, calcule o número esperado de pares de tokens revelados no mesmo salto. Quantos passos mantêm esse número abaixo de um para $L = 1024$? Por que essa contagem superestima o erro do amostrador em texto?
    1. Um salto que não revela nenhum token deixa inalterada a entrada do próximo salto. Um amostrador cuja rede ignora o tempo — como faz a rede exata pelo Exercício :exref:`ex_discrete-diffusion-time-agnostic`a — pode, portanto, sortear primeiro as decisões de revelação e avaliar a rede apenas nos saltos que revelam ao menos um token. Mostre que, com $S$ saltos iguais sob o cronograma linear, o número esperado de avaliações é $S\, (1 - (1 - 1/S)^L)$ para $L$ tokens. Calcule esse valor para o par com $S = 32$, para as imagens binárias com $S = 100$ e $S = 784$, e para $L = S = 1024$.
    1. As amostras de 784 passos da :numref:`subsec_diffusion-binary-images` mantêm de um quarto a um terço do excesso de salpicos observado em cem passos. Mostre que, com $S$ saltos iguais, um pixel interior compartilha seu salto com pelo menos um de seus quatro vizinhos com probabilidade $1 - (1 - 1/S)^4$, e avalie essa expressão para $S = 4$, $100$ e $784$. Em seguida, treine `unet` pelo dobro de atualizações e conte novamente os salpicos em 100 e em 784 saltos. Qual contagem diminui, e o que isso revela sobre a parcela do excesso remanescente que cabe à rede?
   :exlabel:`ex_discrete-diffusion-pairs-revealed`

<!--en:33f94ad5-->
1. **Duas parametrizações reversas.** ● O modelo reverso :eqref:`eq_diffusion-x0-parameterization` tira a média da distribuição a posteriori sobre a previsão da rede. :citet:`Austin.Johnson.Ho.ea.2021`, em vez disso, definem

   $$p_{\boldsymbol{\theta}}(\mathbf{x}_{t-1} \mid \mathbf{x}_t) \propto \sum_{\hat{\mathbf{x}}_0} q(\mathbf{x}_{t-1}, \mathbf{x}_t \mid \hat{\mathbf{x}}_0)\, \tilde{p}_{\boldsymbol{\theta}}(\hat{\mathbf{x}}_0 \mid \mathbf{x}_t)$$

   para uma saída da rede $\tilde{p}_{\boldsymbol{\theta}}$, o que repondera cada candidato por $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$. Para a maioria dos kernels, as duas formas diferem. Sejam $q(\mathbf{x}_0 \mid \mathbf{x}_t)$ e $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ as distribuições condicionais do processo direto iniciado a partir dos dados.
    1. Considere um único token. Mostre que, se a previsão na :eqref:`eq_diffusion-x0-parameterization` for igual a $q(\mathbf{x}_0 \mid \mathbf{x}_t)$, o modelo reverso coincide com a verdadeira transição reversa $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$, para qualquer kernel.
    1. Mostre que, sob o kernel absorvente, o peso $q(\mathbf{x}_t \mid \hat{\mathbf{x}}_0)$ é o mesmo para todos os candidatos em uma posição mascarada, de modo que as duas formas coincidem.
   :exlabel:`ex_discrete-diffusion-two-forms`

<!--en:cca70f0f-->
1. [code] **Previsões agnósticas ao tempo.** ● Esta seção argumentou que, sob o kernel absorvente, a melhor previsão em uma posição mascarada não depende de $t$ :cite:`Ou.Nie.Xue.ea.2025`.
    1. Escreva esse argumento na forma de uma demonstração curta. Que propriedade do processo direto absorvente ela utiliza? O mesmo vale para o kernel uniforme?
    1. O modelo de linguagem mascarado da :numref:`sec_transformer` mascara cada token independentemente com probabilidade de 15%. Pelo item (a), suas previsões exatas são justamente aquelas de que o amostrador precisa em padrões de máscara com essa densidade. Para sequências de $L = 512$ tokens, encontre o intervalo de frações mascaradas que tal modelo vê no treinamento, digamos dentro de três desvios padrão em torno de 15%. Que fração dos passos de uma execução iniciada na sequência totalmente mascarada, com $S = 512$ níveis igualmente espaçados sob o cronograma linear, apresenta à rede uma fração mascarada dentro desse intervalo?
    1. `MaskedMLP` recebe o tempo como entrada. Fixe o padrão no qual o primeiro token está mascarado e o segundo é observado, e calcule as previsões de `pair_model` para todos os 32 valores do segundo token em $t \in \{1, 16, 31\}$, isto é, nas entradas de tempo $t/32$. Em seguida, calcule dois tipos de divergência de Kullback–Leibler, cada um tomado em média sobre a marginal do segundo token: a divergência das previsões em $t = 16$ e em $t = 31$ em relação às de $t = 1$, e a divergência das previsões em cada $t$ em relação às condicionais exatas de `table` (limite inferiormente as probabilidades em $10^{-12}$). O que as grandezas desses dois tipos dizem sobre o uso que a rede treinada faz de sua entrada de tempo?
   :exlabel:`ex_discrete-diffusion-time-agnostic`

<!--en:833e0253-->
1. [code] **Piso de uma rede exata.** ● Considere um cronograma com $\bar{\alpha}_0 = 1$ e $\bar{\alpha}_T = 0$ cujos incrementos são $\Delta_t = \bar{\alpha}_{t-1} - \bar{\alpha}_t$, e examine os dois tokens da mistura quantizada.
    1. Mostre que o limite :eqref:`eq_diffusion-masked-loss` de uma rede exata, tomado em média sobre a tabela verdadeira, vale

       $$H(X^1, X^2) + I(X^1; X^2) \sum_{t=1}^{T} \Delta_t^2.$$

       Escreva o termo do passo $t$ com os três padrões de máscara e suas probabilidades; uma soma telescópica de $(1 - \bar{\alpha}_t)^2$ resolve a soma sobre $t$. Verifique que o cronograma linear fornece $H(X^1, X^2) + I(X^1; X^2)/T$.
    1. Avalie a soma para o cronograma $\bar{\alpha}_t = 1 - (t/T)^2$ em forma fechada e em $T = 32$, e compare o piso obtido com o do cronograma linear. Por que a escolha do cronograma deixa de importar quando $T \to \infty$?
    1. Escreva uma função com a assinatura de chamada de `MaskedMLP` que retorne os logaritmos das condicionais exatas calculadas a partir de `table`, e das marginais onde ambos os tokens estão mascarados (limite inferiormente as probabilidades em $10^{-12}$). Passe-a para `exact_bound` com cada um dos dois cronogramas como `alpha_bar`.
    1. Treine `MaskedMLP` com `masked_loss` sob o cronograma do item (b), usando as configurações de `pair_model`, e compare seu limite exato com seu piso e com o limite exato de `pair_model`.
   :exlabel:`ex_discrete-diffusion-revealed-together`

<!--en:9baa5984-->
1. **O limite agnóstico à ordem.** ● Suponha que uma rede ignore o tempo, como faz a rede exata pelo Exercício :exref:`ex_discrete-diffusion-time-agnostic`a, e escreva $\ell(i, U) = -\log p_{\boldsymbol{\theta}}(\mathbf{x}_0^i \mid \mathbf{x}_0^U)$ para sua perda na posição $i$ quando exatamente as posições pertencentes ao conjunto $U$ estão desmascaradas. A forma em tempo contínuo do limite da :numref:`subsec_diffusion-masked-ce`, escrito como uma integral sobre a probabilidade de mascaramento $u$, torna-se então uma soma ponderada das perdas $\ell(i, U)$ sobre $i \notin U$. :citet:`Hoogeboom.Gritsenko.Bastings.ea.2022` e :citet:`Ou.Nie.Xue.ea.2025` mostram que ele é igual à log-verossimilhança negativa esperada de um modelo autorregressivo agnóstico à ordem :cite:`Uria.Murray.Larochelle.2014`,

   $$\mathbb{E}_{\sigma} \Big[ \sum_{k=1}^{L} -\log p_{\boldsymbol{\theta}}\big(\mathbf{x}_0^{\sigma(k)} \mid \mathbf{x}_0^{\sigma(1)}, \ldots, \mathbf{x}_0^{\sigma(k-1)}\big) \Big],$$

   em que $\sigma$ é uma permutação uniformemente aleatória das $L$ posições.
    1. Encontre o peso de $\ell(i, U)$ na integral quando $|U| = L - m$. A integral Beta $\int_0^1 u^{m-1} (1 - u)^{L-m}\, du = (m-1)!\, (L-m)! / L!$ permite calculá-lo.
    1. Encontre a probabilidade de uma ordem aleatória revelar primeiro as posições de $U$ e a posição $i$ logo em seguida, e conclua que as duas expressões coincidem.
    1. Toda ordem fornece o mesmo valor para uma rede exata. Que valor é esse? Compare com o Exercício :exref:`ex_discrete-diffusion-revealed-together`a quando $T \to \infty$.
    1. Use a desigualdade de Jensen para mostrar que a expressão também limita superiormente a log-verossimilhança negativa do modelo que sorteia uma ordem uniformemente ao acaso e depois amostra os tokens nessa ordem.
   :exlabel:`ex_discrete-diffusion-order-agnostic`

<!--en:330b9b57-->
1. [extended] **Um modelo de linguagem por difusão mascarada.** ●● :citet:`Prabhudesai.Wu.Zadeh.ea.2025` relatam que modelos de difusão mascarada aproveitam melhor dados repetidos do que modelos autorregressivos. Este problema repete os dados de propósito. Utilize as janelas em nível de caractere `d2l.TimeMachine(batch_size=64, num_steps=128, tokenization='char', num_train=100000, num_val=3000)` da :numref:`sec_text-sequence`, cujas 100 000 janelas de treinamento começam nas primeiras 100 000 posições de *The Time Machine*; 2000 atualizações em minilotes de 64 janelas de 128 caracteres percorrem então essas posições cerca de 160 vezes.
    1. Treine o `GPT` da :numref:`sec_gpt` nessas janelas por 2000 atualizações com sua receita, `LMOptimizer`, e registre suas perdas de treinamento e de validação a cada 200 atualizações. Em qual atualização a perda de validação atinge seu mínimo, e o que acontece com as duas perdas depois disso?
    1. Construa o removedor de ruído como uma subclasse de `d2l.GPT` com `vocab_size + 1` tokens — sendo o último a máscara — e uma passagem direta que aceite o tempo e o ignore, como o argumento desta seção permite. (Dica: para remover a máscara causal, sobrescreva a classe aninhada `CausalAttention` e chame a atenção fundida do framework sem a máscara.) Treine-o com `masked_loss` e o `alpha_bar` linear de $T = 128$ passos por 2000 atualizações.
    1. A cada 200 atualizações, estime seu limite em bits por caractere nas janelas de validação, com várias máscaras por janela. Trace-o ao lado da perda de validação do `GPT` em bits por caractere. Compare o melhor valor de cada curva e a atualização em que ele é atingido. Espere que o limite do removedor de ruído permaneça bem acima da perda do `GPT` em todas as atualizações antes de o `GPT` começar a sofrer sobreajuste: essa diferença é o custo que os estudos de escalonamento medem, não um erro de implementação.
    1. Continue treinando o removedor de ruído até 8000 atualizações se seu limite ainda estiver caindo na atualização 2000. Qual modelo começa a apresentar sobreajuste mais tarde? Como o treinamento em janelas mascaradas aleatoriamente muda o que o removedor de ruído consegue memorizar de uma janela vista muitas vezes?
    1. Amostre janelas com $S \in \{128, 32, 8\}$ passos e compare-as com amostras do `GPT`. Onde as amostras de poucos passos falham? Relacione essas falhas ao Exercício :exref:`ex_discrete-diffusion-pairs-revealed`c.
   :exlabel:`ex_discrete-diffusion-language-model`

<!--en:f3582890-->
[Discussões](https://d2l.discourse.group/t/36825)

<!--en:c85731cf-->
Modelos de Difusão Discreta e Mascarada<br>**matrizes de transição Q_t · kernel absorvente (de mascaramento) · ELBO de entropia cruzada ponderada · desmascaramento paralelo e erro de independência · BERT vs. GPT**

<!--en:53c2d012-->
::: {.slide title="Por Que Tokens Discretos Precisam de Corrupção Não Gaussiana"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:ea924ed9-->
- **Sem adição vetorial contínua:** somar $0.3\,\boldsymbol\epsilon$ ao índice de token `412` (*“cat”*) não faz sentido — IDs categóricos não possuem estrutura métrica euclidiana.

<!--en:43a97739-->
- **Gargalo sequencial do GPT:** a decodificação autorregressiva de $L = 1{,}024$ tokens requer $1{,}024$ chamadas sequenciais, cada uma sendo uma passagem com cache sobre um novo token.

<!--en:eacbfd40-->
- **Difusão discreta (Austin et al., 2021; Sahoo et al., 2024):** corrompe tokens em máscaras $[\textrm{M}]$ via cadeia de Markov e treina um removedor de ruído bidirecional para desmascarar tokens em paralelo.

<!--en:22bea60c-->
::: {.slide title="Cadeias Diretas Discretas via Matrizes de Transição"}

<!--en:cb4c730e-->
[Cadeias de Markov sobre um Vocabulário Finito]{.kicker}

<!--en:f7f2f967-->
- **Transições estocásticas por linha:** para um vetor-linha *one-hot* $\mathbf{x} \in \{0, 1\}^K$, $[\mathbf{Q}_t]_{ij} = P(i \to j)$ corrompe cada posição de forma independente.

<!--en:434d3343-->
- **Posteriori exata de Bayes:** dados $(\mathbf{x}_0, \mathbf{x}_t)$, a distribuição do predecessor é um produto elemento a elemento ($\odot$) das probabilidades reversa e direta:
  $$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathrm{Cat}\!\left(\frac{\mathbf{x}_t\mathbf{Q}_t^\top \odot \mathbf{x}_0\bar{\mathbf{Q}}_{t-1}}{\mathbf{x}_0\bar{\mathbf{Q}}_t\mathbf{x}_t^\top}\right)$$

<!--en:96d89b4e-->
::: {.slide title="Exemplo Resolvido: Posteriori de Inversão Binária em Dois Passos"}

<!--en:174040a0-->
[Avaliando a Distribuição a Posteriori Direta Discreta à Mão]{.kicker}

<!--en:cd136347-->
- **Inversão binária simétrica de $10\%$ ($\mathbf{Q}_1 = \mathbf{Q}_2$):** partir de $\mathbf{x}_0 = (1, 0)$ e observar $\mathbf{x}_2 = (0, 1)$ após dois passos significa que ocorreu exatamente uma inversão.

<!--en:9e8d65bd-->
- **Priori direta $\odot$ verossimilhança reversa:** $\mathbf{x}_0\bar{\mathbf{Q}}_1 = (0.9, 0.1)$ e $\mathbf{x}_2\mathbf{Q}_2^\top = (0.1, 0.9)$ multiplicam-se elemento a elemento gerando $(0.09, 0.09)$, com evidência marginal $0.18$.

<!--en:206ab350-->
- **Posteriori normalizada $(0.50, 0.50)$:** é igualmente provável que a única inversão tenha ocorrido no passo 1 ($\mathbf{x}_1 = 1$) ou no passo 2 ($\mathbf{x}_1 = 0$).

<!--en:71994719-->
::: {.slide title="O Kernel Absorvente (de Mascaramento)"}

<!--en:f4ef5b82-->
[Ruído como Apagamento de Tokens]{.kicker}

<!--en:aea72c22-->
Em texto e códigos discretos de imagens, o **kernel absorvente** (Austin et al., 2021) amplia o vocabulário com um token de máscara $[\textrm{M}]$ (índice $K$). No passo $t$, cada token não mascarado é substituído independentemente por $[\textrm{M}]$ com probabilidade $\beta_t$, enquanto tokens mascarados permanecem mascarados para sempre:

<!--en:7fe8f4fe-->
- **Colapso por projeção idempotente:** como $\mathbf{P} = \mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ satisfaz $\mathbf{P}^2 = \mathbf{P}$, o produto de $t$ passos $\bar{\mathbf{Q}}_t$ colapsa analiticamente com probabilidade de sobrevivência $\bar\alpha_t = \prod_{s=1}^t (1 - \beta_s)$:
  $$\bar{\mathbf{Q}}_t = \bar\alpha_t\,\mathbf{I} + (1 - \bar\alpha_t)\,\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$$

<!--en:d387f2db-->
- **Estado terminal de máscara pura ($\bar\alpha_T = 0$):** em $t = T$, todo token vale $[\textrm{M}]$ com probabilidade $1$.

<!--en:66e82968-->
::: {.slide title="Posteriori de Dois Pontos da Cadeia Absorvente"}

<!--en:f42bf360-->
[Por Que Tokens Visíveis Nunca Mudam na Direção Reversa]{.kicker}

<!--en:e89b2c21-->
- **Se $\mathbf{x}_t^i \neq [\textrm{M}]$ (visível):** nunca foi corrompido, logo $\mathbf{x}_{t-1}^i = \mathbf{x}_t^i$ com probabilidade $1$ (tokens revelados nunca são revisados).

<!--en:e263eff7-->
- **Se $\mathbf{x}_t^i = [\textrm{M}]$ (mascarado):** existem apenas dois predecessores — permanecer $[\textrm{M}]$ com probabilidade $1 - w_t$ ou desmascarar $\mathbf{x}_{t-1}^i \sim p_{\boldsymbol\theta}(\cdot \mid \mathbf{x}_t)$ com probabilidade $w_t$.

<!--en:a89f84ff-->
::: {.slide title="O ELBO da Difusão Mascarada É Entropia Cruzada Ponderada"}

<!--en:faec8a59-->
[Simplificando o Limite Variacional (Sahoo et al., 2024; Shi et al., 2024)]{.kicker}

<!--en:d966aef1-->
- **Cancelamento exato dentro de $D_{\textrm{KL}}$:** divergências não mascaradas se anulam ($0$), enquanto $(1-w_t)\log\frac{1-w_t}{1-w_t} = 0$ deixa $-w_t\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)$ nas posições mascaradas.

<!--en:8c567823-->
- **Cronograma linear ($\bar\alpha_t = 1 - t/T$):** uma fração $t/T$ dos tokens é mascarada com peso $w_t = 1/t$, resultando em contagem ponderada esperada constante $L/T$ de máscaras a cada passo.

<!--en:0d053d2c-->
::: {.slide title="Invariância ao Cronograma e Otimalidade Agnóstica ao Tempo"}

<!--en:b4f5a2ac-->
[Limite CTMC em Tempo Contínuo (T → ∞)]{.kicker}

<!--en:2344b8b3-->
- **Invariância ao cronograma:** mudar a variável para a taxa de mascaramento $u(\tau) = 1 - \bar\alpha(\tau) \in [0, 1]$ elimina completamente o cronograma $\bar\alpha(\tau)$.

<!--en:917a2d17-->
- **Otimalidade agnóstica ao tempo (Ou et al., 2025):** uma vez que $\mathbf{x}_t$ revela quais posições estão mascaradas, o índice de passo $t$ carrega zero informação extra sobre $\mathbf{x}_0$, de modo que $p^\star(\mathbf{x}_0^i \mid \mathbf{x}_t)$ não precisa de $t$.

<!--en:3b26966a-->
::: {.slide title="Implementando a Perda e o Amostrador da Difusão Mascarada"}

<!--en:a894be85-->
[Entropia Cruzada Vetorizada e Desmascaramento por Saltos]{.kicker}

<!--en:701ab880-->
Como a composição de kernels absorventes produz outro kernel absorvente, `unmask` pode saltar sobre qualquer grade grossa $T = t_0 > t_1 > \cdots > t_S = 0$ em $S$ avaliações revelando cada token mascarado com probabilidade $(\bar\alpha_s - \bar\alpha_t)/(1 - \bar\alpha_t)$:

<!--en:f3044103-->
- **Probabilidades telescópicas de revelação:** ao longo de $S$ saltos, cada posição $i$ é desmascarada no salto $k$ com probabilidade $\Delta_k = \bar\alpha_{t_{k+1}} - \bar\alpha_{t_k}$ ($1/S$ em uma grade linear uniforme), independentemente de todas as outras posições.

<!--en:58d1967e-->
::: {.slide title="O Erro de Independência Paralela em Dois Tokens"}

<!--en:2a91c572-->
[Dedução Analítica na Mistura Quantizada 32×32]{.kicker}

<!--en:15cd2517-->
- **Revelação sequencial (prob. $1 - 1/S$):** $X^1$ e $X^2$ são desmascarados em saltos distintos (marginal e depois condicional), sorteando uma amostra exata de $p$.

<!--en:16d3d4b0-->
- **Colisão simultânea (prob. $S \cdot (1/S)^2 = 1/S$):** ambos são desmascarados no mesmo salto a partir de $([\textrm{M}], [\textrm{M}])$, sendo sorteados independentemente de $p^1 \otimes p^2$ e criando modas fantasmas.

<!--en:373870c1-->
::: {.slide title="Modas Fantasmas no Produto das Marginais"}

<!--en:924b514e-->
[Verificando a Lei de Variação Total 0.314 / S]{.kicker}

<!--en:e147bd47-->
Como dois dos três modas gaussianas compartilham a mesma média vertical ($y = -1.5$), a marginal $p^1$ tem $3$ picos enquanto $p^2$ tem $2$ picos — de modo que o produto independente $p^1 \otimes p^2$ cria **$3 \times 2 = 6$ manchas** ($3$ modas reais + $3$ modas fantasmas carregando $0.32$ da massa):

<!--en:e459aa63-->
::: {.slide title="Ordem Aleatória vs. Remascaramento Ordenado por Confiança"}

<!--en:e35b5032-->
[Por Que a Ordenação por Confiança do MaskGIT / LLaDA Busca Modas]{.kicker}

<!--en:7d38edcc-->
Na prática, MaskGIT (Chang et al., 2022) e LLaDA (Nie et al., 2025) sorteiam tokens candidatos em todas as posições mascaradas e **mantêm o sorteio mais confiante** (maior probabilidade marginal prevista), remascarando o restante. Testar isso na tabela exata de 2 tokens revela um viés oculto:

<!--en:5949ac13-->
- **Ordem fixa (1 token/passo):** erro de independência zero ($\mathrm{TV} = 0.000$), recuperando a entropia exata de $4.840$ nats e os pesos das modas $[0.500, 0.300, 0.200]$.

<!--en:92531e14-->
- **Remascaramento por confiança ($\mathrm{TV} = 0.179$, pior que 2 saltos aleatórios em $0.157$):** como sorteios da moda mais leve ($\pi_3 = 0.20$) têm menor probabilidade marginal, perdem a disputa de confiança e são sobrescritos — derrubando o peso da moda 3 de **$0.200$ para $0.072$** e reduzindo a entropia para $4.41$ nats.

<!--en:bd6f9a4b-->
::: {.slide title="O Piso do ELBO de Qualquer Removedor de Ruído Fatorado"}

<!--en:15da59d1-->
[Por Que o ELBO Discreto com T Finito Excede a Entropia Real em I / T]{.kicker}

<!--en:60809271-->
Treina-se `MaskedMLP` ($K = 32, T = 32$) por $6{,}000$ atualizações em pares da mistura quantizada e avalia-se o ELBO discreto exato somado sobre todos os $T = 32$ passos e padrões de máscara:

<!--en:08ed2835-->
- **Dedução analítica do piso $H(X^1, X^2) + I(X^1; X^2)/T$:**
  - Quando $X^1$ e $X^2$ são desmascarados em passos diferentes (probabilidade $1 - 1/T$), sua entropia cruzada esperada é $H(X^1) + H(X^2 \mid X^1) = H(X^1, X^2)$.
  - Quando ambos são desmascarados no mesmo passo (probabilidade $1/T$), prevê-los independentemente a partir de $([\textrm{M}], [\textrm{M}])$ custa $H(X^1) + H(X^2) = H(X^1, X^2) + I(X^1; X^2)$.
  - Logo, nenhuma rede reversa fatorada pode pontuar abaixo de $H + I/T = 4.840 + 0.479/32 = \mathbf{4.855\text{ nats}}$ (o MLP treinado atinge **$4.856\text{ nats}$**, a $0.001$ nat do piso teórico).

<!--en:677a48fe-->
::: {.slide title="Desmascaramento Treinado vs. Exato em Diferentes Orçamentos de Passos"}

<!--en:8ed4ec7d-->
[Separando o Erro de Independência Paralela do Erro da Rede]{.kicker}

<!--en:d34b9134-->
Somar a distribuição exata de saída de `unmask` para o `pair_model` treinado vs. o oráculo exato da tabela em $S \in \{32, 8, 2, 1\}$ passos separa o erro paralelo proporcional a $1/S$ do erro de aproximação da rede:

<!--en:235d36ff-->
- **1 passo ($\mathrm{TV} = 0.315$):** dominado inteiramente pelo erro de independência paralela ($0.314$); o gráfico de dispersão preenche visivelmente os **três modas fantasmas** onde colunas e linhas das modas se cruzam.

<!--en:cc067256-->
- **32 passos ($\mathrm{TV} = 0.020$):** o erro paralelo cai $32\times$ para $0.010$, restando o erro fixo de aproximação da rede de $\approx 0.010$.

<!--en:9b06ac2f-->
::: {.slide title="Escalonando para Peças Binárias de 784 Tokens no Fashion-MNIST"}

<!--en:f0e47f31-->
[Limite em Bits por Pixel e Desmascaramento em 100 Passos]{.kicker}

<!--en:c3601525-->
Limiarizar o Fashion-MNIST em pixels binários $\{0, 1\}$ com token de máscara $[\textrm{M}] = 2$ transforma cada imagem em $L = 784$ tokens. Treina-se uma `MaskedUNet` de 3 canais de entrada e 2 canais de saída ($T = 100$) por $6{,}000$ atualizações:

<!--en:cb636943-->
- **Compressão de $4\times$ sobre pixels independentes:** o limite variacional atinge **$\approx 0.170\text{ bits/pixel}$** ($\approx 133$ bits por imagem de peça) vs. $0.702\text{ bits/pixel}$ ($\approx 550$ bits) para marginais independentes de pixels.

<!--en:e84840d5-->
- **Geração em 100 passos ($\approx 8$ pixels desmascarados por salto):** produz silhuetas binárias coerentes de peças de vestuário.

<!--en:cf3d13f3-->
::: {.slide title="Diagnosticando a Falha do Desmascaramento Paralelo em Imagens"}

<!--en:d54de35c-->
[Por Que 4 Saltos Fragmentam as Peças em Salpicos]{.kicker}

<!--en:683a6c2f-->
Desmascarando $L = 784$ pixels binários em $S = 4$ saltos ($\approx 196$ por salto) vs. $S = 100$ ou $784$ saltos ($\approx 1$ por salto):

<!--en:91d6d9fa-->
- **4 passos ($9\times$ mais salpicos que os dados reais):** no salto 1, $\approx 196$ pixels são sorteados independentemente da marginal totalmente mascarada, criando ruído sal-e-pimenta descorrelacionado que os saltos seguintes não conseguem apagar.

<!--en:02fa7647-->
- **100 vs. 784 passos (queda de $10\,\mathrm{SE}$ nos salpicos):** refinar de $100$ para $784$ passos elimina $70\%$ do excesso de salpicos usando *exatamente a mesma U-Net treinada* — provando que os artefatos em 100 passos provinham do erro de independência paralela.

<!--en:a725fb6c-->
::: {.slide title="Unificando GPT, AR Agnóstico à Ordem e BERT"}

<!--en:94a88708-->
[Modelos de Sequência como Casos Especiais da Difusão Mascarada]{.kicker}

<!--en:c7de0916-->
- **Autorregressivo (GPT) e AR agnóstico à ordem:** desmascaram $1$ token/chamada ($L$ chamadas no total, $\mathrm{TV} = 0$) ao longo de um prefixo causal da esquerda para a direita ou de uma permutação aleatória $\sigma$ treinada em $u \sim U(0, 1)$ com peso $1/u$.

<!--en:432211d9-->
- **LM de difusão mascarada (MDLM / LLaDA):** treinado em $u \sim U(0, 1)$ com peso $1/u$, mas revela $\approx L/S$ tokens/chamada em paralelo — trocando um erro de independência $\propto 1/S$ por $L/S\times$ menos chamadas sequenciais (cada uma sendo uma passagem completa sobre todas as $L$ posições, sem cache KV).

<!--en:b2116ba3-->
- **LM mascarado (BERT):** única fatia fixa de mascaramento $u = 0.15$; não consegue gerar a partir do estado inicial totalmente mascarado $u = 1.0$.

<!--en:0510fd7c-->
::: {.slide title="Capítulo §{num:chap_diffusion} em Retrospecto: Pontos Fortes e Fronteiras em Aberto"}

<!--en:8fe36042-->
[Comparando Modelos de Difusão e de Fluxo no Espaço de Projeto]{.kicker}

<!--en:ca65da3f-->
Ao longo das nove seções, um único princípio guiou todos os geradores contínuos e discretos — **regredir sobre o ponto limpo em todos os níveis de corrupção e, depois, integrar de trás para frente a partir do ruído ou máscara puros**:

<!--en:75b92111-->
| Capacidade geradora | Como difusão / flow matching a alcança | Contrapartida de engenharia inerente e fronteira em aberto |

<!--en:116280d5-->
| **Treinamento estável de rede única** | Regressão por mínimos quadrados sobre $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \mathbf{u}_t$ ou $\log p(\mathbf{x}_0^i \mid \mathbf{x}_t)$ | Elimina a instabilidade minimax de GANs, mas exige integração em múltiplos passos na inferência |

<!--en:3bf226d6-->
| **Verossimilhanças exatas e cobertura de modas** | ELBO contínuo ($w(\lambda) \equiv 1$) e mudança de variáveis da EDO | A melhor ponderação para verossimilhança ($w \equiv 1$) difere da melhor ponderação perceptiva para amostras ($e^{-\lambda/2}$) |

<!--en:1e557e9c-->
| **Amostragem rápida de EDO em $20$–$50$ passos** | DDIM determinístico, Heun de 2ª ordem e solucionadores multipasso | Ainda $20$–$50\times$ mais lenta que geradores de 1 passo sem destilação secundária de mapa de fluxo |

<!--en:4cacbd64-->
| **Escalonamento para alta resolução ($512^2+$)** | Difusão latente (VAE) + Diffusion Transformers com `adaLN-Zero` | Adiciona um pipeline de dois estágios em que a modelabilidade do autoencoder limita a FD das amostras |

<!--en:ee3a1a0a-->
| **Geração paralela de tokens discretos** | Difusão mascarada absorvente ($w_t = (\bar\alpha_{t-1}-\bar\alpha_t)/(1-\bar\alpha_t)$) | Revelações simultâneas incorrem em erro de independência $\propto 1/S$ e não podem revisar tokens já fixados |

<!--en:a9b7773e-->
::: {.slide title="Teste de Conceitos: Posteriori Absorvente e Erro Paralelo"}

<!--en:929b7671-->
[Teste de Conceitos]{.kicker}

<!--en:7b309179-->
Teste seu domínio sobre a mecânica da difusão discreta e mascarada:

<!--en:09b9ac8e-->
1. **Visibilidade nos kernels absorvente vs. uniforme:** sob um kernel uniforme de corrupção $\mathbf{Q}_t = (1 - \beta_t)\mathbf{I} + (\beta_t/K)\mathbf{1}\mathbf{1}^\top$, todo valor de token tem probabilidade a posteriori positiva mesmo em posições não mascaradas. Que pergunta uma rede precisa responder em cada token visível sob o kernel uniforme que ela nunca precisa responder sob o kernel absorvente?

<!--en:8bd11106-->
2. **Pesos do ELBO no cronograma linear:** para um par de tokens ($L = 2$) sob um cronograma linear $\bar\alpha_t = 1 - t/T$ com $T = 32$ passos, quais são os pesos $w_1$ e $w_{32}$, e qual é a contagem ponderada esperada de tokens mascarados em qualquer passo $t$?

<!--en:557b98b6-->
**Respostas:**

<!--en:2c954566-->
1. Sob o kernel uniforme, a rede precisa inferir **se cada token visível é dado limpo genuíno ou se foi reamostrado aleatoriamente pelo ruído**; sob o kernel absorvente, qualquer token visível ($\neq [\textrm{M}]$) é garantidamente $100\%$ limpo.

<!--en:af7e3e43-->
2. Como $w_t = 1/t$, tem-se **$w_1 = 1$** e **$w_{32} = 1/32$**. No passo $t$, o número esperado de tokens mascarados é $L(t/T) = 2t/32$, logo a contagem ponderada esperada vale $(2t/32) \cdot (1/t) = \mathbf{1/16 = L/T}$ em todo passo $t$.

<!--en:215bece6-->
::: {.slide title="Teste de Conceitos: Posteriori Absorvente e Erro Paralelo (cont.)"}

<!--en:929b7671-2-->
[Teste de Conceitos]{.kicker}

<!--en:1a1cd0da-->
3. **Separando o erro paralelo do erro da rede:** no par da mistura quantizada, um amostrador com oráculo exato tem erro de variação total $0.314 / S$, enquanto o `pair_model` treinado tem $\mathrm{TV} = 0.020$ em $S = 32$ passos. Aumentar o orçamento do amostrador para $S = 1{,}024$ passos reduzirá o erro de TV da rede treinada para menos de $0.005$?

<!--en:23db34b8-->
**Resposta:**

<!--en:0e8da30b-->
3. **Não:** em $S = 32$, o erro de independência paralela vale $0.314/32 \approx 0.010$ e o erro próprio de aproximação condicional da rede treinada vale $\approx 0.010$. Tomar $S = 1{,}024$ elimina a parcela $0.314/S$, mas o erro da rede de $\approx 0.010$ permanece fixo independentemente da contagem de passos.

<!--en:67572005-->
::: {.slide title="Resumo: Modelos de Difusão Discreta e Mascarada"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:faf9cb35-->
| Conceito / fórmula | Expressão matemática | Propriedade central / escalonamento | Papel na difusão discreta |

<!--en:affff6b7-->
| **Cadeia direta absorvente** | $\bar{\mathbf{Q}}_t = \bar\alpha_t\mathbf{I} + (1 - \bar\alpha_t)\mathbf{1}\mathbf{e}_{\textrm{M}}^\top$ | Token sobrevive a $t$ passos com prob. $\bar\alpha_t = \prod_{s \le t}(1-\beta_s)$ | Mapeia qualquer sequência para $[\textrm{M}]^L$ totalmente mascarada em $\bar\alpha_T = 0$ |

<!--en:cd2431a4-->
| **Posteriori por passo absorvente** | $q(\mathbf{x}_{t-1} = \mathbf{x}_0 \mid [\textrm{M}], \mathbf{x}_0) = w_t = \frac{\bar\alpha_{t-1}-\bar\alpha_t}{1-\bar\alpha_t}$ | Tokens não mascarados são copiados ($\mathbf{x}_t$); máscaras revertem com prob. $w_t$ | Concentra toda a divergência KL nas posições mascaradas |

<!--en:a767ec5a-->
| **ELBO da difusão mascarada** | $\sum_{t=1}^T w_t\,\mathbb{E}_q\!\big[\sum_{i:\mathbf{x}_t^i=[\textrm{M}]} -\log p_{\boldsymbol\theta}(\mathbf{x}_0^i \mid \mathbf{x}_t)\big]$ | Limite contínuo $\int_0^1 \frac{1}{u}\mathbb{E}_u[\ell]\,du$; $w_t = 1/t$ se linear | Limite invariante ao cronograma; preditor ótimo é agnóstico ao tempo |

<!--en:c94ca324-->
| **Piso do ELBO fatorado** | $H(X^1, X^2) + \frac{1}{T}I(X^1; X^2)$ | Excesso sobre a entropia desaparece quando $1/T \to 0$ | MLP treinado em 2 tokens atinge o piso teórico dentro de $0.001$ nat |

<!--en:6dc120df-->
| **Erro de independência paralela** | $q_S = (1 - \frac{1}{S})p + \frac{1}{S}p^1 \otimes p^2$ | $\mathrm{TV}(q_S, p) = \mathrm{TV}(p^1 \otimes p^2, p)/S \propto 1/S$ | Revelações simultâneas sorteiam do produto das marginais (salpicos/fantasmas) |
