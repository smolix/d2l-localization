<!--en:d448a3cd-->
# Exploração

<!--en:0fc3f14f-->
Voltar a um restaurante favorito garante uma boa refeição; experimentar um novo pode render uma refeição melhor ou pior, e ficar para sempre no favorito significa jamais descobrir. A mesma pergunta surge sempre que escolhemos repetidamente entre opções cujo valor só aprendemos ao escolhê-las: com que frequência devemos tentar algo novo, e quando podemos parar?

<!--en:24e1ffeb-->
William Thompson formulou o problema em 1933 na medicina: qual dentre dois tratamentos o próximo paciente deve receber, dado o desfecho observado nos pacientes anteriores :cite:`Thompson.1933`? Herbert Robbins o reformulou em 1952 como o problema de amostrar repetidamente de duas populações, escolhendo a cada vez de qual delas amostrar :cite:`Robbins.1952`. Logo o problema recebeu o nome de *bandit de dois braços*, em alusão às máquinas caça-níqueis de uma alavanca; com mais de duas opções, torna-se o *bandit de múltiplos braços*. Em 1985, Tze Leung Lai e Robbins demonstraram que o custo de aprender precisa crescer com o número de tentativas, mas pode ser mantido tão pequeno quanto o logaritmo desse número :cite:`Lai.Robbins.1985`.

<!--en:3150b4cd-->
O Q-learning na :numref:`sec_qlearning` enfrentou a mesma questão e a respondeu de forma rudimentar. Ele aprendia apenas os elementos de sua tabela que experimentava e, para continuar testando comandos que sua tabela avaliava mal, agia ao acaso com probabilidade $\epsilon$. Essa regra cobra um preço visível: forçada a agir aleatoriamente uma vez a cada vinte passos, a política ótima no lago escorregadio acerta cerca de 54% das vezes em vez de 73%. Seria essa a quantidade certa de tentativa? Poderia outra regra aprender tanto perdendo menos?

<!--en:44da0725-->
A questão volta a importar em modelos de linguagem treinados com um verificador. O modelo amostra várias respostas para um prompt, um verificador as pontua e o modelo se desloca em direção às respostas com melhor pontuação. Se todas as respostas recebem a mesma nota, não há direção para onde se mover, e a própria aleatoriedade do modelo passa a ser sua única forma de encontrar uma resposta melhor.

<!--en:46c260f0-->
Estudamos primeiro essa contrapartida em um problema com um único estado, o bandit, no qual seu custo pode ser medido com exatidão. Em seguida retornamos aos MDPs, nos quais testar um par inédito pode exigir uma longa sequência de ações, e encerramos com a tarefa com verificador da :numref:`sec_mdp`.

<!--en:ea434966-->
## O Bandit de Múltiplos Braços

<!--en:9892452c-->
Um bandit é um MDP com um único estado. Em cada rodada, o agente aciona um dentre vários braços e recebe uma recompensa aleatória. Nada do que ele faz altera o que vem a seguir, e nenhuma recompensa é atrasada, restando apenas uma pergunta: qual braço é o melhor? O agente só consegue respondê-la acionando braços, e cada jogada em um braço inferior é uma jogada que deixou de ser dedicada ao melhor.

<!--en:1c89abee-->
### Braços e Arrependimento

<!--en:a18a1bb2-->
Usamos dez braços com recompensas de Bernoulli: o braço $a$ retorna $1$ com probabilidade $\mu_a$ e $0$ caso contrário. O melhor braço, o terceiro, tem $\mu^* = \max_a \mu_a = 0.90$; o segundo melhor tem $0.60$. O agente desconhece os $\mu_a$. Após $n(a)$ jogadas no braço $a$, ele conhece a média empírica $\hat\mu(a)$, a fração dessas jogadas que retornou $1$. Uma *regra de bandit* mapeia essas contagens para o próximo braço. A função `bandit_run` executa uma regra por `num_pulls` rodadas, extraindo toda a aleatoriedade do gerador `rng`; ela mantém as contagens `wins` e `count` para cada braço e as passa para a regra:

<!--en:33d84b8f-->
A função registra a perda esperada de cada jogada em vez de sua recompensa bruta. Uma taxa de acerto indica quão boa é uma política; para um aprendiz, queremos saber quanto custou aprender. Acionar o braço $a_u$ na rodada $u$ fica aquém do melhor braço em $\mu^* - \mu_{a_u}$ em esperança, e o *arrependimento* (regret) após $t$ jogadas soma essas diferenças:

<!--en:d67387d9-->
A segunda forma agrupa as jogadas por braço: a lacuna $\Delta_a$ de cada braço multiplicada pelo número $n_t(a)$ de vezes em que ele foi acionado. O arrependimento mede o quanto o agente perde em comparação com alguém que conhecesse o melhor braço desde o início. Uma regra que aciona para sempre um braço de média $0.50$ perde $0.40$ por jogada, totalizando $800$ após $2000$ jogadas, e seu arrependimento cresce linearmente em $t$. Se o arrependimento de uma regra cresce mais devagar que $t$, ela aciona braços inferiores cada vez mais raramente, e seu arrependimento médio por jogada tende a zero.

<!--en:534e3c3d-->
### Regras Gulosa e Epsilon-Gulosa

<!--en:a4b29c7a-->
A regra da :numref:`sec_qlearning` funciona aqui sem alterações. `d2l.epsilon_greedy(q, epsilon, rng)` recebe uma linha de estimativas de valor, neste caso as dez médias empíricas. Com probabilidade $\epsilon$, escolhe um braço uniformemente ao acaso; caso contrário, escolhe o braço com a maior estimativa, desempatando aleatoriamente. Um braço nunca acionado tem média empírica $0$. Com $\epsilon = 0$, a regra é *gulosa*. Um $\epsilon$ fixo continua explorando à mesma taxa para sempre, enquanto uma regra *recozida* reduz $\epsilon$ ao longo do tempo. Usamos $\epsilon_t = \min(1, 20/t)$ na rodada $t$, que escolhe ao acaso nas primeiras vinte rodadas e depois cada vez mais raramente. O cronograma depende apenas da rodada, e não do que o agente aprendeu.

<!--en:d8c8135c-->
Cada uma dessas regras transforma uma linha de estimativas de valor em uma distribuição sobre ações, como mostra a :numref:`fig_rl_exploration` para uma linha de quatro valores de ação, um por movimento no lago. A regra gulosa concentra toda a probabilidade na maior estimativa, enquanto a $\epsilon$-gulosa distribui uma fração $\epsilon$ uniformemente entre todas as ações. Uma terceira regra, a *exploração de Boltzmann*, torna a probabilidade de cada ação proporcional a $\exp(\hat Q(s, a)/\beta)$. Trata-se do softmax da :numref:`sec_softmax` com temperatura $\beta$: um $\beta$ grande aproxima-se da distribuição uniforme, e um pequeno aproxima-se da regra gulosa. Diferentemente da $\epsilon$-gulosa, ela experimenta uma ação quase ótima com mais frequência do que uma claramente ruim.

<!--en:5d84e9ee-->
![Três regras de exploração aplicadas a uma linha de valores de ação, $\hat Q(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$ para os quatro movimentos no lago. A regra gulosa concentra toda a probabilidade no maior valor. A $\epsilon$-gulosa com $\epsilon = 0.3$ atribui $0.075$ a cada ação e o restante ao maior valor. O softmax com temperatura $0.3$ ordena as ações segundo seus valores.](../img/mdl-rl-exploration.svg)

<!--en:19abab2e-->
A função `eps_rule` transforma um cronograma $t \mapsto \epsilon_t$ em uma regra de bandit que aplica `d2l.epsilon_greedy` às médias empíricas. A função `regret_runs` executa uma regra em vinte realizações independentes e retorna suas curvas de arrependimento; cada execução inicializa seu próprio gerador a partir do número de fluxo e do índice da execução, garantindo execuções independentes entre diferentes regras. A função `report` imprime a mediana e os quartis do arrependimento final nas execuções. Reportamos medianas porque poucas execuções atípicas podem dominar a média:

<!--en:7645e53f-->
A regra gulosa tem o pior desempenho, e o motivo pode ser calculado com exatidão. Todas as médias empíricas começam em $0$, de modo que a primeira jogada vai para um braço aleatório. Se ela retorna $0$, a média desse braço permanece $0$ e todos os dez braços continuam empatados. Se retorna $1$, sua média fica positiva e permanece positiva para sempre: um único acerto mantém a fração de vitórias acima de zero, enquanto todos os demais braços continuam marcando $0$. Assim, a regra gulosa aciona braços aleatórios até que um deles pague uma recompensa e, a partir daí, nunca mais aciona outro. Em cada uma dessas jogadas aleatórias, o braço $a$ é escolhido com probabilidade $1/10$ e retorna $1$ com probabilidade $\mu_a$, de modo que o braço no qual ela se fixa é $a$ com probabilidade $\mu_a / \sum_b \mu_b$. O melhor braço vence essa loteria com probabilidade $0.90/4.87$, em cerca de uma execução em cinco. Uma execução que se fixa no braço $a$ perde $\Delta_a$ em quase todas as jogadas, cerca de $2000\,\Delta_a$ ao todo, de modo que o arrependimento esperado é

<!--en:e0386834-->
Uma única execução perde um dos valores $2000\,\Delta_a$, variando de $0$ (cerca de uma execução em cinco) até $1300$; a mediana, em torno de $800$, corresponde às execuções que se fixam em um braço com média $0.50$.

<!--en:5f9e3b6d-->
A regra fixa com $\epsilon = 0.1$ encontra o melhor braço em quase todas as execuções, mas nunca para de explorar. Uma jogada aleatória fica aquém do melhor braço pela lacuna média, $0.90 - 0.487 = 0.41$, em que $0.487$ é a média dos dez $\mu_a$. Só a exploração custa, portanto, $0.1 \times 0.41 \approx 0.04$ por jogada — cerca de $83$ de seu arrependimento mediano de $106$ — e esse custo não encolhe: o arrependimento de um $\epsilon$ fixo cresce linearmente em $t$.

<!--en:bd4bcfd1-->
A regra recozida realiza cerca de $112$ jogadas aleatórias em $2000$ rodadas: vinte no início e cerca de $20 \ln(2000/20) \approx 92$ depois. A um custo de $0.41$ cada, elas somam $46$, coincidindo com seu arrependimento mediano de $46$. Quase todo o seu arrependimento é gasto em exploração, enquanto as jogadas gulosas intermediárias vão para o melhor braço. Como o número de jogadas aleatórias até a rodada $t$ cresce como $20 \ln t$, o mesmo ocorre com o arrependimento: um $\epsilon_t$ proporcional a $1/t$ produz arrependimento logarítmico. A constante, porém, importa. Se for pequena demais, a regra para de explorar antes de distinguir o melhor braço do segundo melhor. A análise de :citet:`Auer.CesaBianchi.Fischer.2002` garante arrependimento logarítmico em todo bandit de $m$ braços cuja menor lacuna seja $\Delta_{\min}$, tomando $\epsilon_t = \min(1, c\,m/(\Delta_{\min}^2 t))$ com qualquer $c > 5$. Para nossos braços, com $\Delta_{\min} = 0.30$, isso dá quase trinta vezes o nosso $20/t$. Nossa constante foi escolhida especificamente para estes braços e não é coberta pela garantia teórica.

<!--en:ab4824c9-->
## Otimismo e Amostragem a Posteriori

<!--en:c7b5c804-->
As regras $\epsilon$-gulosas exploram às cegas. Uma jogada aleatória tem tanta chance de ir para o pior braço quanto para o segundo melhor, e um braço acionado cem vezes tem a mesma chance de ser testado novamente que um acionado apenas duas vezes. Uma regra melhor direciona a exploração para os braços cujas médias ainda são incertas e poderiam ser as maiores, pois somente essas jogadas podem mudar a decisão.

<!--en:d18f73a0-->
### Limites Superiores de Confiança

<!--en:cd9d65c3-->
Uma maneira de fazer isso é o otimismo: tratar cada braço como sendo tão bom quanto os dados ainda permitem. Um braço inédito pode ter qualquer valor, por isso é testado. Um braço acionado muitas vezes possui estimativa precisa e só volta a ser acionado se essa estimativa for alta. A regra de *limite superior de confiança* (UCB) soma a cada média empírica um bônus que mede sua incerteza e aciona o braço com a maior soma :cite:`Auer.CesaBianchi.Fischer.2002`:

<!--en:fa4ee9b1-->
O bônus encolhe como $1/\sqrt{n(a)}$ — a taxa na qual diminui o erro da média de $n(a)$ recompensas — e cresce lentamente com $t$ enquanto o braço $a$ não é acionado, de modo que nenhum braço é abandonado em definitivo. Um braço é acionado ou porque sua média é alta, ou porque sua média é incerta. Cada braço é acionado uma vez antes do início da regra, já que o bônus é indefinido em $n(a) = 0$. A :numref:`fig_rl_ucb` mostra o bônus e os índices de uma execução.

<!--en:73edbb30-->
![Otimismo sob incerteza, com $\kappa = 0.5$. (a) O bônus $\kappa\sqrt{\log t/n(a)}$ encolhe com a contagem $n(a)$ do braço e cresce lentamente com o tempo $t$. (b) Uma execução da regra UCB nos dez braços após 2000 jogadas: cada barra mostra a estimativa $\hat\mu(a)$ do braço com seu bônus no topo, rotulada pelo número de jogadas daquele braço, e as marcas pretas indicam as médias verdadeiras. Quase todas as jogadas foram para o melhor braço, cujo índice é o maior; os braços raramente testados conservam índices próximos dele, de modo que voltarão a ser testados conforme $\log t$ cresce.](../img/mdl-rl-ucb.svg)

<!--en:355b5341-->
A forma do bônus provém da desigualdade de Hoeffding :cite:`Hoeffding.1963`: a média $\hat\mu_n$ de $n$ recompensas independentes em $[0, 1]$ supera a média verdadeira $\mu$ em mais de $h$ com probabilidade no máximo $e^{-2 n h^2}$, valendo o mesmo para a cauda inferior. Tomando $h = \kappa \sqrt{\log t / n}$, a média verdadeira fica acima do índice com probabilidade no máximo $t^{-2\kappa^2}$, para uma contagem fixa $n$. Um $\kappa$ maior torna tais falhas mais raras e gasta mais jogadas em braços ruins. Com $\kappa = \sqrt{2}$, a regra corresponde ao UCB1 de :citet:`Auer.CesaBianchi.Fischer.2002`, cujo arrependimento cresce logaritmicamente em $t$ em todo bandit com recompensas em $[0, 1]$; o mesmo vale para todo $\kappa > 1$ :cite:`Bubeck.CesaBianchi.2012`, e o exercício :exref:`ex_qlearning-ucb-logarithmic-regret` deduz esse limite.

<!--en:23ea66f3-->
### Amostragem de Thompson

<!--en:81ec2e95-->
A regra de Thompson de 1933 substitui o bônus por uma distribuição de crença. Ela mantém, para cada braço, uma distribuição a posteriori sobre a média do braço, sorteia uma amostra de cada posteriori e aciona o braço com o maior valor sorteado. Para recompensas em $\{0, 1\}$ e priori uniforme em $[0, 1]$, a posteriori após $w$ vitórias em $n$ jogadas é a distribuição Beta $\mathrm{Beta}(1 + w, 1 + n - w)$. Um braço com $3$ vitórias em $4$ jogadas tem posteriori $\mathrm{Beta}(4, 2)$, com média $2/3$, porém larga. Um braço inédito tem a uniforme $\mathrm{Beta}(1, 1)$, e seu sorteio supera um sorteio de $\mathrm{Beta}(4, 2)$ com probabilidade $1/3$. A :numref:`fig_rl_thompson` ilustra uma rodada desse tipo, na qual o braço inédito chega a superar um braço que venceu $18$ de $20$ jogadas. À medida que as jogadas se acumulam, as distribuições a posteriori se estreitam, e cada braço passa a ser acionado com a probabilidade a posteriori de ser o melhor. A amostragem de Thompson também tem arrependimento logarítmico :cite:`Agrawal.Goyal.2012` e dispensa a escolha de qualquer constante.

<!--en:2d6e704e-->
![Uma rodada de amostragem de Thompson com três braços: um braço inédito, o braço com $3$ vitórias em $4$ jogadas e um braço com $18$ vitórias em $20$. As curvas são as distribuições Beta a posteriori das médias dos braços, tanto mais estreitas quanto mais vezes o braço foi acionado. A regra sorteia um valor de cada posteriori (triângulos) e aciona o braço com o maior sorteio, que nesta rodada é o braço inédito.](../img/mdl-rl-thompson.svg)

<!--en:2b5ebcf5-->
### Comparação entre UCB e Amostragem de Thompson

<!--en:5a0fa5ad-->
A função `ucb(kappa)` retorna a regra UCB com coeficiente $\kappa$, e `thompson` sorteia das distribuições Beta a posteriori. Executamos o UCB com $\kappa = 0.5$ — valor escolhido para estes braços que examinamos logo abaixo — e a amostragem de Thompson, traçando em seguida todas as cinco regras. `d2l.plot_curves` traça a mediana entre as execuções com a faixa interquartil, aqui avaliada em 100 instantes igualmente espaçados em eixos logarítmicos:

<!--en:aedd031f-->
Ambas as regras terminam com arrependimento mediano entre cerca de $30$ e $40$, aproximadamente um terço do $\epsilon$ fixo e abaixo da regra recozida. Elas ficam muito próximas uma da outra: a diferença entre as duas é menor que a dispersão entre execuções. Em eixos logarítmicos, um arrependimento que cresce linearmente aparece como uma reta de inclinação unitária. A regra gulosa e o $\epsilon$ fixo aproximam-se dessa inclinação, enquanto o UCB, a amostragem de Thompson e a regra recozida curvam-se para baixo. Embora $2000$ jogadas não possam estabelecer uma taxa assintótica, essa curvatura é exatamente o aspecto visual do crescimento logarítmico.

<!--en:f974cbf7-->
### O Coeficiente do UCB

<!--en:a3216fb1-->
O valor $\kappa = 0.5$ fica abaixo da faixa $\kappa > 1$ coberta pela teoria. O quanto esse coeficiente importa? A célula executa quarenta realizações para cada um de três coeficientes e imprime a mediana e os extremos do arrependimento:

<!--en:3a813b45-->
Em $2000$ jogadas, o coeficiente decide o resultado. O UCB1, $\kappa = \sqrt{2}$, termina perto de $200$, de cinco a seis vezes o arrependimento obtido com $\kappa = 0.5$. Com $\kappa = 0.15$, a mediana é a menor, cerca de dez, mas o máximo é elevado: com um bônus tão pequeno, uma execução na qual o melhor braço começa com algumas jogadas azaradas pode se fixar em um braço inferior e continuar perdendo $0.3$ ou mais por jogada. Isso ocorre em cerca de uma execução em dez; a mediana esconde essas execuções, mas a média não.

<!--en:be9bba45-->
Seria natural esperar que o $\kappa$ teórico vencesse quando o horizonte fosse suficientemente longo. Nestes braços, isso não acontece: em execuções de $10^5$ jogadas ou mais, reproduzidas no exercício :exref:`ex_exploration-long-horizons`, $\kappa = \sqrt{2}$ mantém de seis a oito vezes o arrependimento de $\kappa = 0.5$, crescendo ambos como $\log t$. O próprio bônus explica esse fator. O UCB continua acionando um braço inferior $a$ até que seu bônus $\kappa\sqrt{\log t / n(a)}$ encolha até cerca de $\Delta_a$, isto é, por cerca de $\kappa^2 \log t / \Delta_a^2$ jogadas; logo, em horizontes longos, a razão entre os dois arrependimentos aproxima-se de $(\sqrt{2}/0.5)^2 = 8$. O que a teoria garante é outra propriedade: $\kappa = \sqrt{2}$ apresenta arrependimento logarítmico em todo bandit com recompensas em $[0, 1]$, ao passo que $\kappa = 0.5$ não oferece tal garantia universal. A desigualdade de Hoeffding precisa valer no pior caso, um braço de variância $1/4$. Aqui o melhor braço tem variância $0.9 \times 0.1 = 0.09$, de modo que sua média empírica é mais precisa do que a desigualdade supõe, bastando um bônus menor neste problema. A amostragem de Thompson iguala o UCB ajustado sem exigir o ajuste de nenhuma constante.

<!--en:9c8a0c7f-->
### Um Limite Inferior para o Arrependimento

<!--en:869a08a0-->
Quão baixo o arrependimento pode chegar? Lai e Robbins demonstraram que qualquer regra que tenha bom desempenho em todos os bandits de uma família precisa, ao longo de $t$ jogadas, acionar cada braço inferior $a$ pelo menos cerca de $\ln t / D(\mu_a \,\|\, \mu^*)$ vezes :cite:`Lai.Robbins.1985`. Aqui,

<!--en:51e34157-->
é a entropia relativa entre distribuições de Bernoulli de médias $p$ e $q$. Ela é pequena quando as duas médias são próximas, de modo que um braço quase tão bom quanto o melhor é difícil de distinguir e precisa ser acionado mais vezes. Para o braço com média $0.60$, tem-se $D(0.60 \,\|\, 0.90) = 0.31$, exigindo cerca de $\ln 2000 / 0.31 \approx 24$ jogadas até a rodada $2000$. Combinado com a :eqref:`eq_regret`, o arrependimento de toda regra consistente cresce pelo menos como $\ln t$. O UCB e a amostragem de Thompson crescem exatamente nessa taxa, de modo que em horizontes longos nenhuma regra pode superá-los por mais que um fator constante; o $\epsilon$ fixo, cujo arrependimento cresce linearmente, não atinge essa taxa.

<!--en:f0d81958-->
## Exploração em MDPs

<!--en:a0a27bdb-->
Em um bandit, qualquer braço pode ser acionado em qualquer rodada. Em um MDP, um par estado–ação só pode ser testado a partir daquele estado, e chegar até lá pode exigir uma sequência específica de ações. Ações aleatórias produzem determinada sequência com probabilidade que decai geometricamente com seu comprimento: com duas ações, uma sequência específica de $k$ ações ocorre com probabilidade $2^{-k}$.

<!--en:149c9ac2-->
### Uma Cadeia de Estados

<!--en:e0b943ec-->
Uma cadeia torna esse efeito exato. Ela possui $N$ estados em fila e começa no estado $0$. A ação $1$ avança um estado, a ação $0$ retorna ao início, e entrar no último estado paga recompensa $1$ e encerra o episódio, que é truncado após $2N$ passos. Para ter sucesso, o agente precisa escolher a ação $1$ em $N - 1$ passos consecutivos, já que uma única ação $0$ o devolve ao início (:numref:`fig_rl_chain`).

<!--en:a95581ab-->
![A cadeia com $N$ estados. A ação $1$ (azul) avança um estado, a ação $0$ (laranja) retorna ao estado $0$ de qualquer posição, e a única recompensa é $1$ ao entrar no último estado, o que encerra o episódio.](../img/mdl-rl-chain.svg)

<!--en:7114e044-->
A função `chain` constrói esse MDP como um `d2l.TabularMDP(P, r, gamma)`, usando os arrays da :numref:`sec_mdp`: `P[s, a]` é a distribuição do próximo estado e `r[s, a]` é a recompensa esperada. A função `success_random` calcula a probabilidade exata de ações uniformemente aleatórias alcançarem o final dentro de `horizon` passos. Ela tira a média do kernel sobre as duas ações, $P_\pi(s' \mid s) = \frac12 \sum_a P(s' \mid s, a)$, e propaga a distribuição de estados a partir do estado $0$ através de $P_\pi$ um passo por vez. Como o último estado é absorvente, sua probabilidade após `horizon` passos coincide com a probabilidade de já ter chegado lá:

<!--en:646f3dcb-->
`d2l.q_learning(seed, Q, visits, env, num_episodes, gamma, alpha, epsilon)` da :numref:`sec_qlearning` atualiza diretamente a tabela `Q` a partir de transições coletadas com ações $\epsilon$-gulosas, contabiliza visitas em `visits` e produz o retorno de cada episódio. Ela interage com o ambiente apenas por meio de `env.reset` e `env.step`, e a classe `ModelEnv` fornece esses dois métodos a um `TabularMDP`: `reset` coloca o agente no estado $0$, e `step` sorteia o próximo estado de `P[s, a]`, sinalizando terminação em estados terminais e truncamento após `max_steps` passos.

<!--en:bfe6f10d-->
O aprendiz é o Q-learning da :numref:`sec_qlearning` com uma única mudança: todos os elementos da tabela começam em $1$, um limite superior para qualquer retorno, e o agente age de forma gulosa, $\epsilon = 0$. Trata-se da *inicialização otimista*, a ideia por trás do UCB aplicada a uma tabela: um par ainda não testado parece tão bom quanto o máximo possível. Para comparação, a célula imprime o número esperado de episódios até que ações aleatórias obtenham seu primeiro sucesso — o inverso da probabilidade calculada por `success_random`. O Q-learning partindo de uma tabela nula comporta-se exatamente dessa maneira até seu primeiro sucesso, qualquer que seja seu $\epsilon$, porque todas as linhas começam empatadas e o desempate é aleatório (exercício :exref:`ex_qlearning-exploration-schedule`):

<!--en:3e88f275-->
Ações aleatórias precisam de cerca do dobro de episódios a cada estado adicionado: $23$ em $N = 8$, cerca de $3{,}400$ em $N = 16$ e cerca de $46{,}000$ em $N = 20$. O aprendiz otimista precisa de apenas alguns poucos, cerca de oito em $N = 20$, quantidade que cresce aproximadamente em proporção a $N$. O otimismo funciona porque cada par testado fica marcado como testado. Após uma tentativa em um par que não paga nada, seu elemento se move em direção a um alvo $r + \gamma \max_{a'} Q(s', a')$ de no máximo $\gamma < 1$, caindo abaixo de todo elemento inédito, que ainda vale $1$. A regra gulosa passa então a preferir pares ainda não testados, e o aprendiz percorre a cadeia sistematicamente em vez de depender da sorte. O número de episódios cresce polinomialmente em $N$, e não exponencialmente.

<!--en:80cb99f6-->
### Bônus Baseados em Contagem

<!--en:24add65a-->
A inicialização otimista explora um par apenas até que sua primeira tentativa reduza seu valor. Em um MDP estocástico, uma única visita diz pouco, e um par exige visitas repetidas até que seu valor seja bem estimado. *Bônus baseados em contagem* estendem a regra UCB para MDPs: somam à recompensa de cada par um bônus que decai como $1/\sqrt{n(s, a)}$ com sua contagem de visitas e deixam os backups de valor propagarem esse bônus de volta aos estados que levam até ali, fazendo o agente planejar seu caminho rumo a pares sobre os quais sabe pouco. A estimação intervalar baseada em modelo faz isso com um modelo aprendido :cite:`Strehl.Littman.2008`, e o Q-learning com tais bônus atinge arrependimento que cresce como a raiz quadrada do número de passos, a menos de fatores polinomiais no tamanho do MDP :cite:`Jin.AllenZhu.Bubeck.ea.2018`. Com uma rede no lugar de uma tabela, estados raramente são visitados duas vezes, e agentes práticos substituem a contagem por uma medida aprendida de novidade, como o erro de uma rede treinada para prever uma função aleatória fixa do estado :cite:`Burda.Edwards.Storkey.ea.2019`.

<!--en:8a841493-->
### Cobertura no Lago

<!--en:cc862339-->
Será que o lago precisa de tudo isso? Na :numref:`sec_qlearning`, o Q-learning no lago calmo — onde todo movimento vai para onde foi comandado — usou tamanho de passo $\alpha = 0.9$ por $512$ episódios, e sua tabela gulosa resolveu o lago. Repetimos essa execução com $256$ episódios sob três cronogramas: guloso, $\epsilon = 0$; sempre aleatório, $\epsilon = 1$; e o padrão de `q_learning`, `d2l.linear_schedule(1.0, 0.05, 128)`, que reduz $\epsilon$ linearmente de $1$ para $0.05$ ao longo da primeira metade do treinamento. Em cada uma de vinte execuções, a célula registra, após cada episódio, a fração dos $44$ pares testados ao menos uma vez ($11$ células onde se age, quatro ações em cada). Ela registra também a fração dos episódios de treinamento que alcançam o objetivo e se a política gulosa da tabela final o alcança, o que `d2l.evaluate` da :numref:`sec_valueiter` verifica em um único episódio nesse lago determinístico:

<!--en:5db5942b-->
No lago calmo, o simples desempate aleatório já faz a regra gulosa explorar: ela experimenta cerca de nove em cada dez pares, e sua tabela gulosa final resolve o lago em quase todas as execuções, tal como as tabelas dos outros dois cronogramas. Com $\epsilon = 1$, o agente experimenta todos os pares, mas quase nunca alcança o objetivo durante os episódios de treinamento. Aprender uma boa tabela e coletar recompensas enquanto se aprende são metas distintas, e $\epsilon$ troca uma pela outra. O que limita os três cronogramas é o primeiro sucesso: até lá, todos os elementos valem zero e todos os cronogramas agem ao acaso, de modo que, para uma mesma semente, o primeiro sucesso ocorre exatamente no mesmo episódio nos três casos. Como o objetivo fica a seis movimentos do início, passeios aleatórios o encontram em poucas dezenas de episódios. O lago é pequeno demais para exibir a dificuldade da cadeia. No gelo escorregadio — o lago da abertura desta seção — uma única visita a um par diz pouco sobre ele, e testar cada par uma só vez não basta (exercício :exref:`ex_qlearning-exploration-schedule`).

<!--en:d23d09a6-->
## Exploração na Tarefa com Verificador

<!--en:3ef78366-->
A tarefa com verificador da :numref:`sec_mdp` possui quatro prompts aritméticos $x$, nove respostas candidatas $y$ compartilhadas por todos eles e um verificador com $r(x, y) = 1$ se $y$ for a resposta correta do prompt e $0$ caso contrário. A política de referência $\pi_{\textrm{ref}}$, um softmax sobre uma linha de preferências por prompt, distribui sua probabilidade uniformemente entre as oito candidatas comuns e atribui quase nada à nona — uma resposta evasiva que lista todas as alternativas e que o verificador de correspondência exata jamais aceita. Dois prompts, $2+2$ e $3 \times 4$, têm sua resposta entre as candidatas; para $8 \times 8$ e $9 \times 9$, nenhuma candidata corresponde. Uma resposta amostrada está correta com probabilidade média de $0.062$ entre os prompts.

<!--en:de6710df-->
A cada rodada, chega um prompt, uma resposta é avaliada e o episódio termina. O prompt é um contexto que o agente observa, mas não pode influenciar, e a resposta é o braço. Um bandit cujo melhor braço depende de um contexto observado é um *bandit contextual*: o agente enfrenta um bandit por prompt e, usando um modelo parametrizado, pode compartilhar entre prompts o que aprende.

<!--en:af335427-->
Um modelo de linguagem explora uma tarefa assim de forma diferente das regras vistas acima. Uma maneira comum de treiná-lo, deduzida na :numref:`sec_baselines`, amostra da política atual um grupo de $K$ respostas para um prompt, avalia todas elas e aumenta a probabilidade das respostas que ficaram acima da média do grupo enquanto reduz a das que ficaram abaixo. Um grupo no qual todas as respostas obtêm a mesma pontuação não tem nada acima nem abaixo de sua média e não altera nada. Se a política responde corretamente a um prompt com probabilidade $p = \pi(\textrm{correct} \mid x)$, um grupo de $K$ respostas independentes tem pontuações todas idênticas com probabilidade

<!--en:d2ae0d50-->
a chance de todas as $K$ estarem erradas somada à chance de todas estarem certas. A célula amostra $1{,}000$ grupos por prompt e compara a fração de grupos idênticos com essa fórmula. Ela faz isso na política de referência e em uma política que quase resolveu os dois prompts respondíveis, construída manualmente somando $5$ à preferência de cada resposta correta; não se trata de uma política treinada. O array `R[x, y]` guarda a nota do verificador para cada par:

<!--en:eb69ac0a-->
As frações amostradas concordam com a fórmula. Metade de todos os grupos é idêntica para todo $K$: nos dois prompts sem candidata correta, todas as respostas falham, e nenhuma quantidade de amostragem encontra uma resposta que a política não consegue produzir. Nos dois prompts respondíveis, a política de referência acerta com probabilidade $p \approx 0.125$, e grupos maiores são mistos com mais frequência: cerca de $78\%$ dos grupos de dois são idênticos, um terço dos grupos de oito e quase nenhum dos grupos de $32$. Assim que um prompt está quase resolvido, os grupos voltam a ficar idênticos — cerca de dois terços deles em $K = 8$ — agora porque quase toda resposta está certa, desacelerando o aprendizado naquele prompt.

<!--en:44ba2cbb-->
O aprendiz explora unicamente por meio de sua própria amostragem. A probabilidade de um grupo conter ao menos uma resposta correta, $1 - (1 - p)^K$, é a métrica *pass@$K$* usada na avaliação de modelos de código e raciocínio :cite:`Chen.Tworek.Jun.ea.2021`. Em um prompt no qual a política normalmente falha, ela coincide quase exatamente com a probabilidade de um grupo ensinar alguma coisa. Amostrar com temperatura mais alta espalha a probabilidade por mais respostas e gera mais grupos mistos em prompts que a política já quase resolveu, ao custo de produzir mais respostas erradas. Onde nenhuma candidata está certa, isso não pode ajudar.

<!--en:4b9e6986-->
Toda regra desta seção descobre quais ações são boas experimentando-as, e essa experimentação custa jogadas em braços piores, episódios de passeio aleatório ou grupos que nada ensinam. Na cadeia, um par inédito é difícil de alcançar; na tarefa com verificador, uma resposta correta que a política jamais produz nunca é encontrada. Um especialista capaz de mostrar boas ações pouparia o agente de tudo isso, e a :numref:`sec_imitation` aprende a partir de tais demonstrações.

<!--en:30ac03ff-->
## Resumo

<!--en:b8ed2967-->
Um agente que aprende com suas próprias ações precisa experimentar ações que parecem piores para descobrir se realmente o são, e o arrependimento mede quanto isso custa frente a um agente que conhecesse a melhor ação desde o início. Em um bandit de dez braços, a regra gulosa fixa-se no primeiro braço que paga uma recompensa, e um $\epsilon$ fixo perde a mesma quantia média por jogada para sempre. Um $\epsilon$ que decai como $1/t$, o UCB e a amostragem de Thompson fazem o arrependimento crescer apenas como o logaritmo do número de jogadas, taxa que Lai e Robbins demonstraram ser a melhor possível. O coeficiente do UCB decide seu arrependimento em um problema específico: o coeficiente da teoria é seguro em qualquer bandit, mas mais lento neste. Em um MDP, ações aleatórias encontram uma sequência necessária de ações com probabilidade que cai geometricamente com seu comprimento, enquanto valores otimistas fazem o agente buscar ativamente pares inéditos. Quando um verificador pontua grupos de respostas amostradas, grupos com notas todas iguais não carregam sinal algum, e a própria amostragem da política é sua única forma de exploração.

<!--en:2294243a-->
## Exercícios

<!--en:0256cad4-->
1. [code] **O cronograma de exploração.** ●● Em uma tabela inicializada em zero, `epsilon_greedy` desempata uniformemente ao acaso, e toda recompensa do FrozenLake é não negativa.
    1. Mostre que todos os elementos da tabela permanecem exatamente nulos até o primeiro episódio bem-sucedido e que, até lá, qualquer valor de $\epsilon$ produz o mesmo comportamento. O que isso implica sobre usar o episódio do primeiro sucesso como critério para escolher $\epsilon$?
    1. Após o primeiro sucesso, quais elementos ficam positivos? Mostre que um elemento, uma vez positivo, permanece positivo, e que a regra gulosa, $\epsilon = 0$, nunca mais testa os elementos nulos de uma linha que já contenha algum elemento positivo. O experimento de cobertura desta seção mostra essa regra testando cerca de nove em cada dez pares no lago calmo e aprendendo a vencê-lo. Preveja se ela também aprende uma boa política no gelo escorregadio.
    1. O argumento opcional `epsilon` de `q_learning` aceita uma função que leva o índice do episódio à taxa de exploração, como as retornadas por `linear_schedule`. No lago escorregadio, com os $4000$ episódios da :numref:`sec_qlearning`, execute cinco sementes para cada configuração mantendo $\epsilon$ fixo em $0$, $0.1$, $0.5$ e $1$, além do cronograma `linear_schedule(1.0, 0.05, num_episodes // 2)` usado por `q_learning` na :numref:`sec_qlearning`. Para cada configuração, reporte o retorno médio de treinamento, a taxa de acerto da política gulosa final sob `d2l.evaluate` ao longo de $1000$ episódios, a fração de pares testados e $\max_s |\max_a \hat{Q}(s, a) - V^*(s)|$. Sua previsão estava correta?
    1. Ordene as configurações pelo retorno de treinamento e pela taxa de acerto da política gulosa. Onde as duas ordenações discordam, e o que explica essa discordância?
   :exlabel:`ex_qlearning-exploration-schedule`

<!--en:673c4d4b-->
1. **Arrependimento logarítmico do UCB.** ●● Com $\kappa = \sqrt{2}$, a regra da :eqref:`eq_ucb` corresponde ao UCB1 de :citet:`Auer.CesaBianchi.Fischer.2002`, cujo Teorema 1 delimita o arrependimento esperado após $t$ jogadas em braços com recompensas em $[0, 1]$ por
   $$\sum_{a:\, \Delta_a > 0} \frac{8 \ln t}{\Delta_a} + \Big(1 + \frac{\pi^2}{3}\Big) \sum_a \Delta_a, \qquad \Delta_a = \mu^* - \mu_a.$$
   Deduza esse limite. A ferramenta é a desigualdade de Hoeffding: a média $\hat{\mu}_n$ de $n$ recompensas independentes em $[0, 1]$ de média $\mu$ satisfaz
   $$P(\hat{\mu}_n \geq \mu + h) \leq e^{-2 n h^2},$$
   valendo o análogo para a cauda inferior.
    1. Fixe um braço subótimo $a$ e defina $n_0 = \lceil 8 \ln t / \Delta_a^2 \rceil$. Mostre que, se o braço $a$ é acionado em um passo $u \leq t$ enquanto $n(a) \geq n_0$, então ou o índice do melhor braço está igual ou abaixo de $\mu^*$, ou a média empírica do braço $a$ supera $\mu_a$ em mais do que seu próprio bônus.
    1. Para contagens fixas de jogadas de ambos os braços, delimite por $u^{-4}$ a probabilidade de cada um dos dois eventos no passo $u$. Aplique o limite da união sobre as contagens e some sobre $u$ para mostrar que $\mathbb{E}[n(a)] \leq n_0 + \pi^2/3$ após $t$ jogadas.
    1. Combine o item (b) com a decomposição do arrependimento da :eqref:`eq_regret` para obter o teorema. Avalie o limite para `arms` em $t = 2000$ e compare-o com o arrependimento mediano próximo de $200$ impresso na varredura de coeficientes desta seção para $\kappa = \sqrt{2}$. Qual etapa da demonstração perde mais folga?
    1. Repita o argumento para um coeficiente geral $\kappa$. Para quais valores de $\kappa$ a soma sobre os passos no item (b) ainda converge, e o que essa resposta diz sobre a escolha $\kappa = 0.5$ feita na seção? (O limite da união sobre todas as contagens é frouxo; um argumento de fatiamento geométrico em :cite:`Bubeck.CesaBianchi.2012` alcança todo $\kappa > 1$.)
   :exlabel:`ex_qlearning-ucb-logarithmic-regret`

<!--en:dd8fd72b-->
1. **Posteriori de Thompson.** ● A amostragem de Thompson sorteia a média de cada braço de $\mathrm{Beta}(1 + w, 1 + n - w)$ após $w$ vitórias em $n$ jogadas.
    1. Mostre que essa é a distribuição a posteriori da média de uma Bernoulli sob priori uniforme em $[0, 1]$.
    1. O braço A tem $3$ vitórias em $4$ jogadas e o braço B ainda não foi testado. Mostre que a amostragem de Thompson aciona B com probabilidade $1/3$. Mais geralmente, mostre que, na comparação direta contra um braço inédito, ela aciona o inédito com probabilidade igual a um menos a média a posteriori do outro braço.
    1. Mostre que, dados os resultados observados, a amostragem de Thompson aciona cada braço com a probabilidade a posteriori de esse braço ter a maior média.
    1. [code] Substitua a priori uniforme por $\mathrm{Beta}(1, 9)$, que espera que os braços sejam ruins, e por $\mathrm{Beta}(9, 1)$, que espera que sejam bons. Como muda o arrependimento mediano após $2000$ jogadas? Qual das duas prioris atua como inicialização otimista, e por quê?
   :exlabel:`ex_exploration-thompson-posterior`

<!--en:ddd2933e-->
1. [code] **Horizontes longos.** ●● `bandit_run` executa uma realização por vez.
    1. Escreva uma versão que execute muitas realizações simultaneamente: mantenha `wins` e `count` como arrays de forma (execuções, braços) e escolha os braços de todas as execuções em um único passo, tanto para o UCB quanto para a amostragem de Thompson. Verifique que suas medianas em $2000$ jogadas concordam com as desta seção dentro da dispersão amostral.
    1. Execute $200$ realizações do UCB com $\kappa \in \{0.15, 0.3, 0.5, \sqrt{2}\}$ e da amostragem de Thompson até $10^5$ jogadas, e trace o arrependimento mediano em eixos logarítmicos. O valor $\kappa = \sqrt{2}$ alcança $\kappa = 0.5$?
    1. Para $\kappa = 0.15$, trace tanto o arrependimento médio quanto o mediano. Por que eles crescem em taxas diferentes, e qual dos dois descreve melhor o risco para um usuário que executa a regra uma única vez?
   :exlabel:`ex_exploration-long-horizons`

<!--en:cba4edf5-->
1. [extended] **Exploração profunda.** ●● Tome a cadeia desta seção: estados $0, \ldots, N-1$, início no estado $0$, a ação $0$ retorna ao estado $0$, a ação $1$ avança um estado, alcançar o estado $N-1$ paga recompensa $1$ e encerra o episódio, e os episódios são truncados após $2N$ passos.
    1. Mostre que a política uniformemente aleatória tem sucesso em um episódio com probabilidade no máximo $2N \cdot 2^{-(N-1)}$, de modo que o número esperado de episódios até o primeiro sucesso é de pelo menos $2^{N-2}/N$, e compare esse limite com os valores exatos impressos pela célula da cadeia. Pelo item (a) do exercício :exref:`ex_qlearning-exploration-schedule`, o Q-learning $\epsilon$-guloso partindo de uma tabela nula age uniformemente ao acaso até seu primeiro sucesso, de modo que o limite vale para ele qualquer que seja o valor de $\epsilon$.
    1. Rastreie os primeiros episódios do aprendiz guloso otimista na cadeia com $N = 4$: quais elementos cada episódio reduz? Use esse padrão para argumentar que o número de episódios necessários cresce no máximo polinomialmente em $N$.
    1. Leve ambos os aprendizes para `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=True)`, que trunca em $100$ passos. Compare o aprendiz guloso otimista com o aprendiz inicializado em zero sob o cronograma `linear_schedule(1.0, 0.05, num_episodes // 2)` em $4000$ e $20000$ episódios, com cinco sementes em cada caso. Reporte a taxa de acerto da política gulosa sob `d2l.evaluate`, o total de passos no ambiente utilizados e, como referência, a taxa de acerto da política ótima calculada por iteração de valor. O otimismo mantém sua vantagem em um mapa estocástico, e quanto isso custa?

   O projeto leva alguns minutos de tempo de CPU.
   :exlabel:`ex_exploration-deep-exploration`

<!--en:86533589-->
1. **Grupos que nada ensinam.** ● Em um prompt ao qual a política responde corretamente com probabilidade $p$, um grupo de $K$ respostas independentes é idêntico com probabilidade $(1 - p)^K + p^K$.
    1. Para um $K \geq 2$ fixo, qual valor de $p$ torna um grupo misto mais provável, e qual é essa probabilidade máxima?
    1. Para $p$ pequeno, mostre que o menor $K$ para o qual um grupo é misto com probabilidade de pelo menos $1/2$ vale aproximadamente $\ln 2 / p$. Avalie essa expressão para a política de referência da tarefa com verificador, $p \approx 0.125$, e para $p = 0.01$.
    1. Suponha que os prompts de um conjunto de treinamento tenham probabilidades de acerto $p$ distribuídas uniformemente em $[0, 1]$. Que fração dos grupos de tamanho $K = 8$ é idêntica, e quais prompts os produzem?
    1. Nos dois prompts de `VerifierTask` sem candidata correta, todo grupo é idêntico para todo $K$ e toda temperatura de amostragem. Aponte duas mudanças, na tarefa ou no aprendiz, que permitiriam aprender nesses prompts, indicando o que cada uma exige que o verificador sozinho não fornece.
   :exlabel:`ex_exploration-identical-groups`

<!--en:ed056592-->
[Discussões](https://d2l.discourse.group/t/36871)

<!--en:fa846604-->
Bandits de Múltiplos Braços e Exploração<br>**arrependimento cumulativo · gulosa e epsilon-gulosa · UCB e otimismo · amostragem de Thompson · limite de Lai–Robbins · exploração profunda em MDPs · pass@K**

<!--en:38345d19-->
::: {.slide title="O Imposto da Exploração: Passos Aleatórios Custam 19 Pontos"}

<!--en:b0445376-->
[Motivação e Modelo Mental]{.kicker}

<!--en:6e9852ad-->
- **Custo da exploração cega no FrozenLake:** forçar a política ótima $\pi^*$ a agir aleatoriamente com probabilidade $\epsilon = 0.05$ derruba sua taxa de acerto em 100 passos de **$73.0\%$ para $53.7\%$**.

<!--en:7543c642-->
- **Exploração cega vs. direcionada:** a regra $\epsilon$-gulosa desperdiça tentativas em ações já comprovadamente desastrosas com a mesma frequência que em alternativas promissoras.

<!--en:e87c7a20-->
- **Exploração no pós-treinamento de LLMs:** quando todas as $K$ respostas amostradas para um prompt recebem a mesma nota do verificador, a atualização relativa do grupo se anula.

<!--en:0b47547c-->
::: {.slide title="Bandits de Múltiplos Braços e Arrependimento Cumulativo"}

<!--en:9db6bd9d-->
[Isolando a Exploração em um Único Estado]{.kicker}

<!--en:81dd77af-->
- **Benchmark de 10 braços:** melhor braço $\mu^* = \mu_3 = 0.90$ e menor lacuna $\Delta_{\min} = 0.90 - 0.60 = 0.30$ (braço 7).

<!--en:f7cbfcc9-->
- **Arrependimento linear vs. sublinear:** acionar para sempre um braço de $0.50$ perde $\Delta_a = 0.40$ por jogada; arrependimento sublinear ($\textrm{Regret}(t)/t \to 0$) exige acionar braços subótimos cada vez mais raramente.

<!--en:75fb1ffc-->
::: {.slide title="O Ambiente de Simulação de Bandits"}

<!--en:d3104e8d-->
[Rastreando Vitórias Empíricas, Contagens e Perdas Esperadas]{.kicker}

<!--en:89d1cf2a-->
`bandit_run` mantém contagens por braço `wins` e `count` (de modo que a média empírica é $\hat{\mu}(a) = \textrm{wins}[a]/\textrm{count}[a]$) e acumula a perda esperada $\mu^* - \mu_{a_t}$ a cada rodada:

<!--en:10daa253-->
Registrar a lacuna esperada `arms.max() - arms[a]` em vez de recompensas binárias ruidosas remove a variância dos sorteios de recompensa da métrica de avaliação, mantendo o aprendiz cego aos valores reais de `arms`.

<!--en:b36372b6-->
::: {.slide title="Seleção Gulosa, Epsilon-Gulosa e de Boltzmann"}

<!--en:d6146688-->
[Transformando Estimativas de Valor em Probabilidades de Ação]{.kicker}

<!--en:66c3a2f0-->
Dada uma linha de valores estimados $\hat{Q}(s, \cdot) = (0.20, 0.90, 0.55, 0.10)$, três regras heurísticas alocam a probabilidade de exploração de maneiras distintas:

<!--en:4b88bd16-->
- **Gulosa ($\epsilon = 0$):** concentra $100\%$ da massa no maximizador empírico atual $\mathrm{argmax}_a \hat{\mu}(a)$.

<!--en:ced89ed4-->
- **$\epsilon$-gulosa:** reserva probabilidade $\epsilon/m$ ($0.3/4 = 0.075$) para cada ação, independentemente de quão mal ela tenha se saído.

<!--en:5adafb8a-->
- **Boltzmann (softmax) $\propto \exp(\hat{Q}/\beta)$:** ordena suavemente as ações pelo valor estimado, testando ações quase ótimas com mais frequência do que ações péssimas.

<!--en:d4237843-->
::: {.slide title="Por Que a Regra Puramente Gulosa Trava no Primeiro Braço Pagador"}

<!--en:7053aee4-->
[Modo de Falha da Exploração Nula]{.kicker}

<!--en:073d6e4e-->
- **A loteria da primeira vitória:** partindo de $\hat{\mu}_0(a) = 0$, assim que qualquer braço $a$ retorna $1$, sua média empírica $\hat{\mu}(a) > 0$ supera todos os braços ainda não testados ($0$) para sempre.

<!--en:9d8e4c4f-->
- **Chances na loteria:** o melhor braço $\mu_3 = 0.90$ vence o sorteio inicial em apenas $0.90 / 4.87 \approx 18.5\%$ das execuções.

<!--en:20e1e6e4-->
::: {.slide title="Arrependimento da Regra Epsilon-Gulosa Fixa vs. Recozida"}

<!--en:82da6b08-->
[Imposto Linear vs. Decaimento Logarítmico]{.kicker}

<!--en:2293d588-->
Comparar a regra puramente gulosa, $\epsilon = 0.1$ constante e o recozimento harmônico $\epsilon_t = \min(1, 20/(t+1))$ ao longo de 20 execuções de $2{,}000$ jogadas expõe o custo da exploração não direcionada:

<!--en:a4a5e0df-->
- **$\epsilon = 0.1$ constante paga um imposto linear:** uma jogada aleatória perde a lacuna média $0.90 - 0.487 = 0.413$, custando $0.1 \times 0.413 \approx 0.041$ por jogada ($\approx 83$ de seu arrependimento mediano de $106$) indefinidamente.

<!--en:aeb130de-->
- **$\epsilon_t = 20/t$ harmônico atinge arrependimento $O(\ln t)$:** realiza apenas $20 + 20\ln(2000/20) \approx 112$ jogadas aleatórias no total ($\approx 46$ de custo de exploração, arrependimento mediano $46$), embora sua constante $20$ precise ser ajustada para $\Delta_{\min}^{-2}$.

<!--en:29d94d1d-->
::: {.slide title="Otimismo sob Incerteza: Limites Superiores de Confiança"}

<!--en:6749b4d5-->
[Direcionando a Exploração com Bônus de Hoeffding]{.kicker}

<!--en:78ffe537-->
Em vez de explorar às cegas, o **Limite Superior de Confiança** (UCB) soma um bônus de incerteza a cada média empírica e aciona deterministicamente o maior índice otimista (Auer et al., 2002):

<!--en:332329d4-->
- **Fundamento de concentração de Hoeffding:** para $n$ recompensas independentes em $[0, 1]$, $\Pr(\mu_a > \hat{\mu}_n(a) + h) \leq e^{-2nh^2}$; escolher $h = \kappa\sqrt{\log t / n(a)}$ delimita por $t^{-2\kappa^2}$ a probabilidade de subestimar o braço $a$.

<!--en:cb544925-->
- **Duas razões para acionar um braço:** ou sua média empírica $\hat{\mu}(a)$ é alta (explotação), ou sua contagem de jogadas $n(a)$ é pequena em relação a $\log t$ (exploração direcionada).

<!--en:23eda293-->
::: {.slide title="Visualizando Índices UCB e Alocação de Jogadas"}

<!--en:5a3f919e-->
[Como o Otimismo Elimina Braços Ruins]{.kicker}

<!--en:6bdd8e5c-->
Após acionar cada braço uma vez para inicializar $n(a) \geq 1$, o UCB concentra quase todas as jogadas no braço ótimo, mantendo os índices subótimos logo abaixo de $\mu^*$:

<!--en:8acdfd00-->
- **Barras de incerteza decrescentes:** no painel (a), o bônus $\kappa\sqrt{\log t / n(a)}$ decai como $n(a)^{-1/2}$ com as jogadas e cresce apenas como $\sqrt{\log t}$ enquanto o braço permanece ocioso.

<!--en:f157df7e-->
- **Índices autoequilibrados:** no painel (b), após $2{,}000$ jogadas com $\kappa = 0.5$, o braço 3 ($\mu^* = 0.90$) recebe $1{,}951$ jogadas, enquanto braços ruins param assim que seu limite superior de confiança cai abaixo de $0.90$.

<!--en:173d6491-->
::: {.slide title="Amostragem a Posteriori (Amostragem de Thompson)"}

<!--en:6be462a9-->
[Correspondência Bayesiana de Probabilidades]{.kicker}

<!--en:67f72f52-->
- **Atualização conjugada Beta–Bernoulli:** a priori uniforme $\mathrm{Beta}(1, 1)$ atualizada com $w_a$ vitórias e $n_a - w_a$ derrotas resulta em $\mathrm{Beta}(1 + w_a, 1 + n_a - w_a)$.

<!--en:5e8d521d-->
- **Correspondência de probabilidades sem ajuste manual:** sorteie uma amostra $\tilde{\mu}_a$ por braço e acione $\mathrm{argmax}_a \tilde{\mu}_a$, igualando a probabilidade a posteriori de cada braço ser ótimo.

<!--en:fa54714e-->
::: {.slide title="Comparando Todas as Cinco Regras de Bandit em Eixos Log-Log" layout="tight"}

<!--en:c9aa3a51-->
[Curvas Empíricas de Arrependimento]{.kicker}

<!--en:c7c2f414-->
Traçar o arrependimento cumulativo em eixos logarítmicos separa regras de arrependimento linear (inclinação $1$) das regras de arrependimento logarítmico (que se achatam):

<!--en:8f7e7f8c-->
- **Melhora de três vezes:** o UCB ($\kappa = 0.5$) e a amostragem de Thompson terminam com arrependimento mediano de $30$–$38$, cerca de um terço do $\epsilon = 0.1$ fixo ($106$) e abaixo de $\epsilon_t = 20/t$ recozido ($46$).

<!--en:b109740f-->
::: {.slide title="Sensibilidade ao Coeficiente de Exploração do UCB"}

<!--en:e01a0543-->
[Garantias de Pior Caso vs. Variância Empírica]{.kicker}

<!--en:92eeecce-->
Varrer $\kappa \in \{0.15, 0.50, \sqrt{2}\}$ em 40 execuções explica por que o UCB1 teórico ($\kappa = \sqrt{2}$) fica atrás de $\kappa = 0.5$ neste benchmark:

<!--en:0a121051-->
- **Por que o UCB1 ($\kappa = \sqrt{2}$) custa $5\times$ mais aqui:** o UCB aciona o braço $a$ até que $\kappa\sqrt{\log t / n(a)} \approx \Delta_a$, logo $n(a) \propto \kappa^2 \log t / \Delta_a^2$; Hoeffding delimita a variância de Bernoulli de pior caso $1/4$, enquanto nosso melhor braço tem variância $0.9 \times 0.1 = 0.09$.

<!--en:fe95726e-->
- **Por que $\kappa = 0.15$ é perigoso:** embora sua mediana de arrependimento seja $8$, um início azarado prende execuções lentas em um braço subótimo (arrependimento máximo $709$); a amostragem de Thompson adapta-se automaticamente sem ajustar $\kappa$.

<!--en:f7126a50-->
::: {.slide title="O Limite Inferior de Teoria da Informação de Lai–Robbins"}

<!--en:89bbdc51-->
[Por Que Nenhum Algoritmo Supera o Arrependimento Logarítmico]{.kicker}

<!--en:86cd5bd4-->
Lai e Robbins (1985) demonstraram que qualquer algoritmo consistente de bandit precisa acionar cada braço subótimo $a$ pelo menos proporcionalmente a $\ln t$ dividido pela divergência KL $D(\mu_a \,\|\, \mu^*)$:

<!--en:ba4859cf-->
- **Distinguindo braços quase ótimos:** para o segundo melhor braço ($\mu_7 = 0.60$ vs. $\mu^* = 0.90$), $D(0.60 \,\|\, 0.90) = 0.311$, exigindo ao menos $\ln(2000)/0.311 \approx 24.4$ jogadas ($\approx 7.3$ de arrependimento) até $t = 2000$.

<!--en:630a2ada-->
- **Otimalidade de taxa:** somar $\Delta_a n_t(a)$ mostra que $\textrm{Regret}(t) = \Omega(\ln t)$ é intransponível; tanto o UCB quanto a amostragem de Thompson alcançam essa taxa ótima de crescimento $\Theta(\ln t)$.

<!--en:3ec6843f-->
::: {.slide title="Exploração Profunda em MDPs: A Cadeia de N Estados"}

<!--en:6022f919-->
[Quando Alcançar um Estado Desconhecido Exige k Passos]{.kicker}

<!--en:c521a9b8-->
- **Decaimento geométrico de passeios aleatórios:** quando a ação $1$ avança e a ação $0$ reinicia no estado $0$, alcançar o estado $N-1$ exige $N - 1$ movimentos consecutivos para a direita (probabilidade $2^{-(N-1)}$ em passeio aleatório).

<!--en:25bc10c4-->
- **Q-learning inicializado em zero:** até coletar a primeira recompensa no objetivo, todos os elementos valem $0$ e a regra $\epsilon$-gulosa vaga como um passeio aleatório cego.

<!--en:c92ffa15-->
::: {.slide title="Inicialização Otimista vs. Escalonamento de Passeio Aleatório"}

<!--en:d056bd1d-->
[Exploração Polinomial vs. Exponencial]{.kicker}

<!--en:f82a0ff9-->
Inicializar otimistamente todos os elementos da tabela em $Q_0(s, a) = 1.0$ (um limite superior do retorno) com seleção puramente gulosa ($\epsilon = 0$) elimina o gargalo exponencial do passeio aleatório:

<!--en:f4bdcad1-->
- **Por que o otimismo avança sistematicamente:** uma visita a um par sem recompensa atualiza $Q(s, a)$ em direção a $\gamma \max_{a'} Q(s', a') = \gamma < 1$, derrubando-o abaixo de todo par inédito ($1.0$) para que a seleção gulosa varra sistematicamente a cadeia ($8$ episódios em $N = 20$ vs. $46{,}000$ no passeio aleatório).

<!--en:d096741b-->
::: {.slide title="Bônus de Contagem e Cobertura no FrozenLake" layout="tight"}

<!--en:ffdb399d-->
[De Cadeias Determinísticas a Grades Estocásticas]{.kicker}

<!--en:6d787e45-->
Em MDPs estocásticos, uma única visita não identifica $P(\cdot \mid s, a)$, ao passo que em pequenas grades determinísticas até o desempate aleatório cobre a maioria dos pares:

<!--en:2d72f2bc-->
- **Bônus UCB baseados em contagem:** somar $c / \sqrt{n(s, a)}$ às recompensas nos backups de Bellman conduz o agente rumo a pares pouco visitados, atingindo arrependimento $\tilde{O}(\sqrt{T})$ (Jin et al., 2018).

<!--en:299f7116-->
- **Cobertura no FrozenLake calmo:** como o objetivo está a apenas 6 movimentos de distância, o desempate guloso experimenta $93\%$ dos pares ativos e resolve o lago calmo em $19/20$ sementes, vencendo $60\%$ dos episódios de treinamento.

<!--en:973857ef-->
::: {.slide title="Exploração em Grupo na Tarefa com Verificador"}

<!--en:adf76019-->
[Bandits Contextuais e pass@K no Pós-Treinamento de LLMs]{.kicker}

<!--en:49184dd7-->
Na otimização de política baseada em grupos (como o GRPO na §{sec_baselines}), o aprendiz amostra $K$ respostas por prompt $x$ de $\pi_\theta(\cdot \mid x)$ e atualiza em direção às respostas que superam a média do grupo:

<!--en:739d9774-->
- **Grupos sem sinal:** quando todas as $K$ respostas falham ($(1-p)^K$) ou todas as $K$ acertam ($p^K$), toda vantagem vale zero; a política explora unicamente por meio de sua própria probabilidade de amostragem $\text{pass@}K = 1 - (1 - p)^K$.

<!--en:d2383643-->
::: {.slide title="Teste de Conceitos: Limites de Arrependimento e Exploração"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:94f0b26a-->
Resolva estes três problemas quantitativos de exploração:

<!--en:81b4334f-->
1. **Braços subótimos próximos vs. distantes:** pelo limite de Lai–Robbins em $t = 2000$ ($\ln 2000 \approx 7.6$), o braço de $0.60$ ($D = 0.31$) exige $\approx 24$ jogadas. O braço de $0.25$ tem $D(0.25 \,\|\, 0.90) \approx 1.19$; de quantas jogadas ele precisa, e qual braço adiciona maior arrependimento cumulativo?

<!--en:aa307142-->
2. **Probabilidade na amostragem de Thompson:** o braço A tem $3$ vitórias em $4$ jogadas ($\mathrm{Beta}(4, 2)$) e o braço B ainda não foi testado ($\mathrm{Beta}(1, 1)$). Com que probabilidade a amostragem de Thompson aciona o braço inédito B?

<!--en:94400018-->
3. **Tamanho de grupo para exploração em LLMs:** em um prompt respondível com $p = 0.125$, qual é o menor tamanho de grupo $K$ tal que um grupo de $K$ respostas apresente pontuação mista (nem todas idênticas) em pelo menos $50\%$ das vezes?

<!--en:557b98b6-->
**Respostas:**

<!--en:4c1eb88f-->
1. O braço de $0.25$ exige $\approx 7.6 / 1.19 \approx 6.4$ jogadas. Seu arrependimento é $6.4 \times 0.65 \approx 4.2$, enquanto o braço de $0.60$ custa $24.4 \times 0.30 \approx 7.3$ — braços quase ótimos geram mais arrependimento total porque levam mais tempo para ser distinguidos.

<!--en:3558396f-->
2. Para $X \sim \mathrm{Beta}(4, 2)$ e $U \sim \mathrm{Uniform}(0, 1)$, tem-se $\Pr(U > X) = \mathbb{E}[1 - X] = 1 - \frac{4}{4+2} = 1/3$.

<!--en:a58dc43a-->
3. Precisamos de $1 - (0.875^K + 0.125^K) \geq 0.5$: em $K = 5$, $1 - 0.513 = 0.487 < 0.5$; em $K = 6$, $1 - 0.449 = 0.551 \geq 0.5$, logo $K = 6$ (ou via $\ln 2 / p \approx 5.5$).

<!--en:b33f2fbb-->
::: {.slide title="Resumo: Bandits de Múltiplos Braços e Exploração"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:2470f2a1-->
| Estratégia | Regra de seleção de ação | Escalonamento do arrependimento e contrapartida prática |

<!--en:b5f12cee-->
| **Puramente gulosa** | $\mathrm{argmax}_a \hat{\mu}(a)$ | Arrependimento linear $\Theta(t)$; trava no primeiro braço que paga recompensa |

<!--en:1de451d9-->
| **$\epsilon$-gulosa fixa** | Aleatória c.p. $\epsilon$, senão $\mathrm{argmax}_a \hat{\mu}(a)$ | Arrependimento linear $\Theta(\epsilon t)$; desperdiça jogadas para sempre em braços sabidamente ruins |

<!--en:e48bfc29-->
| **$\epsilon_t \propto 1/t$ recozida** | Aleatória c.p. $\min(1, c/t)$ | $O(\ln t)$ se $c \gtrsim m/\Delta_{\min}^2$, mas exige conhecer $\Delta_{\min}$ |

<!--en:351516df-->
| **UCB** | $\mathrm{argmax}_a [\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}]$ | $O(\ln t)$ atingindo o limite de Lai–Robbins; sensível à escala $\kappa$ |

<!--en:85dee438-->
| **Amostragem de Thompson** | Amostrar $\tilde{\mu}_a \sim \mathrm{Beta}(1+w_a, 1+n_a-w_a)$, acionar o máx. | Taxa ótima $O(\ln t)$ com zero hiperparâmetros de ajuste |

<!--en:1a309ed1-->
| **Inic. otimista / bônus** | $Q_0(s, a) = R_{\max}$ ou $r + c/\sqrt{n(s, a)}$ | Substitui tempo $\Theta(2^N)$ de passeio aleatório em cadeias por varreduras direcionadas em $O(N)$ |
