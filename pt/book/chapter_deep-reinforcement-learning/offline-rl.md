<!--en:2f930a8b-->
# Aprendizado por Reforço Offline

<!--en:0cc7f509-->
Todos os métodos vistos até aqui neste capítulo podiam experimentar ações no ambiente. Quando o Q-learning superestimava uma ação, o agente com o tempo acabava tomando-a, via o que acontecia e corrigia sua tabela; o planejador da :numref:`sec_model_based` confiava em seu modelo aprendido apenas perto dos estados que seus próprios episódios haviam visitado e coletava mais episódios quando precisava deles. Suponha agora que não haja mais episódios. Um hospital tem anos de prontuários de tratamento, mas não fará experimentos em seus pacientes. Uma empresa tem os registros do sistema de recomendação que colocou em produção no ano passado. Um laboratório de robótica tem horas de demonstrações teleoperadas. É possível aprender uma política apenas a partir de um registro fixo como esse, e quão boa ela pode ser?

<!--en:ef2bae7f-->
O registro foi coletado por alguma *política de comportamento* $\pi_e$, e o alvo do Q-learning não depende de quem escolheu a ação, de modo que podemos executar o Q-learning sobre as transições registradas. A dificuldade vem em seguida. Para superar a política de comportamento, a política aprendida precisa preferir ações que a política de comportamento tomou raramente, e essas são justamente as ações cujos valores se apoiam no menor número de amostras. O máximo no alvo escolhe as maiores estimativas, as maiores estimativas são frequentemente as mais sortudas, e nenhuma nova tentativa jamais as colocará à prova. O remédio, chamado *pessimismo*, desconfia de uma estimativa na proporção de quão poucos dados a sustentam. É a imagem espelhada do otimismo que impulsionou a exploração na :numref:`sec_exploration`.

<!--en:63bd9e2f-->
Trabalhamos no lago escorregadio da :numref:`sec_valueiter`, cujo ótimo exato é conhecido, para que todo valor previsto por uma tabela aprendida possa ser conferido contra a verdade. Perguntamos primeiro quais regras de atualização conseguem sequer usar os dados de outra política. Em seguida, aprendemos a partir de dois registros fixos, medimos o quanto as previsões excedem o que qualquer política pode obter e vemos o que o pessimismo corrige e quando ele é desnecessário.

<!--en:f42c105a-->
## Aprendendo a Partir de um Registro Fixo

<!--en:b3c53532-->
### Alvos Que Podem Usar os Dados de Outra Política

<!--en:3954d209-->
As regras de atualização dos dois últimos capítulos dividem-se em duas famílias. Um gradiente de política é uma esperança sobre as próprias trajetórias da política atual, de modo que amostras de outra política estimam uma grandeza diferente. O REINFORCE e o ator-crítico são, portanto, *on-policy*, e o PPO estende um lote por algumas épocas apenas corrigindo a probabilidade de cada ação com uma razão. O alvo do Q-learning $r + \gamma \max_{a'} \hat{Q}(s', a')$ depende de como o ambiente respondeu a $(s, a)$, mas não da política que escolheu $a$. Uma transição coletada por uma política anterior, por outro agente ou por um registro fixo é, portanto, uma amostra válida do mesmo backup, e o Q-learning é *off-policy*. A :numref:`fig_rl_data_rules` mostra lado a lado as três formas de usar dados.

<!--en:b5a22b83-->
![Três regimes de dados. (a) On-policy: cada lote vem da política atual e envelhece após a atualização; as razões do PPO permitem algumas épocas de reuso. (b) Off-policy: um buffer guarda transições antigas, pois o alvo de Bellman não depende da política que as coletou. (c) Offline: um conjunto de dados fixo é varrido repetidamente, e nenhuma nova transição testa as ações escolhidas pela política implantada.](../img/mdl-rl-data-rules.svg)

<!--en:ddf5883c-->
O SARSA, parente on-policy do Q-learning apresentado na :numref:`sec_qlearning`, faz bootstrapping na ação $a'$ que a política de comportamento de fato tomou em $s'$, em vez da melhor ação. Relembramos seu erro de diferença temporal da :numref:`sec_qlearning`:

<!--en:8ac89a88-->
Tomada a média sobre $a' \sim \pi_e(\cdot \mid s')$, esse alvo é o backup de esperança de Bellman de $\pi_e$, de modo que o SARSA aprende $Q^{\pi_e}$, os valores da política que coletou os dados. Um registro feito por outrem ensina ao SARSA apenas sobre esse outrem. O Q-learning aprende $Q^*$ a partir de qualquer registro, e o exercício :exref:`ex_qlearning-cliff-walking` da :numref:`sec_qlearning` mostra os dois lado a lado no penhasco.

<!--en:06b062ee-->
Ser off-policy não significa que quaisquer dados sirvam. Um elemento da tabela do Q-learning é tão bom quanto as transições por trás dele, de modo que os pares escolhidos pela política gulosa, em cada estado que ela alcança, precisam ter sido tentados, e tentados vezes suficientes para serem estimados. Essa exigência é chamada de *condição de cobertura*. No regime online, um agente corrige a má cobertura indo aonde suas estimativas são incertas. No *aprendizado por reforço offline*, o agente recebe um conjunto de dados fixo e nada mais :cite:`Levine.Kumar.Tucker.ea.2020`, de modo que a cobertura do registro é tudo o que existe.

<!--en:382edc4e-->
### Dois Registros do Lago Escorregadio

<!--en:cb0e9a43-->
O lago escorregadio tem 16 células e 4 ações. Onze células não são nem buraco nem objetivo, de modo que o agente pode agir em 44 pares estado-ação, e cada movimento escorrega para os lados em duas de cada três vezes. O experimentador conhece a tabela de transição do lago e a carrega em um `d2l.TabularMDP`, os arrays $P(s' \mid s, a)$ e $r(s, a)$ da :numref:`sec_mdp`; os aprendizes abaixo nunca a veem. Sorteamos 40 registros de cada tipo:

<!--en:0ebe2ebe-->
A iteração de valor da :numref:`sec_valueiter` no modelo verdadeiro fornece a régua de comparação: nenhuma política pode obter mais do que $V^*(s_0)$ a partir da célula inicial. `greedy` transforma uma tabela de valores de ação em sua política gulosa, escrita como uma tabela de probabilidades de ação, e divide empates igualmente, como faz `d2l.epsilon_greedy`; uma regra que enviasse todo empate para a primeira ação caminharia para a esquerda a partir de qualquer linha de zeros. `mdp.policy_value` avalia essa tabela de forma exata, resolvendo as equações lineares de Bellman $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ da :numref:`sec_valueiter`. Todo valor abaixo que uma política *obtém* é calculado dessa maneira, sem rollouts.

<!--en:4dbcc763-->
O primeiro tipo de registro vem de um agente sem nenhuma competência: 500 episódios de ações uniformemente aleatórias. Ele tenta todas as ações em toda parte, mas raramente alcança o objetivo. O segundo vem de um operador competente, porém imperfeito: 100 episódios de ações $\epsilon$-gulosas sobre $Q^*$ com $\epsilon = 0.2$, de modo que o operador toma a melhor ação com probabilidade $0.8 + 0.2/4 = 0.85$ e uma ação aleatória caso contrário. Chamamos esse registro de *estreito*, porque concentra suas amostras nas escolhas do operador. `make_log` coleta um registro com `d2l.rollout`, que executa uma política por episódios completos e retorna as transições como um `d2l.Batch` com os campos `obs`, `act`, `rew`, `next_obs` e `term`; a semente fixa o registro. `count` contabiliza $n(s, a)$, quantas vezes o registro tentou cada par. Cada item de `logs` também guarda a tabela de probabilidades de ação da política de comportamento, para que possamos avaliar o próprio comportamento:

<!--en:42c3e24e-->
O agente aleatório obtém $0.008$ a partir da célula inicial, cerca de um vigésimo do ótimo $0.180$, mas seus 500 episódios tentam todos os pares ativos, um par típico cerca de quarenta vezes. O operador obtém $0.087$, cerca de metade do ótimo, a partir de um registro com metade da duração. Ele concentra suas amostras em suas próprias escolhas, deixa dois pares sem tentar e dá a um par típico apenas oito amostras. Cobertura e competência puxam em direções opostas, e os dois registros situam-se nos dois extremos.

<!--en:a1df4a35-->
### Mudança de Distribuição Contra o Ótimo Exato

<!--en:30505c11-->
O Q-learning roda sobre um registro assim como roda sobre um ambiente. `offline_q_sweeps` embaralha as transições registradas, aplica a atualização da :numref:`sec_qlearning` com o passo decrescente $1/(1 + 0.1\, n)$ de `d2l.q_learning`, em que $n$ conta as atualizações do par até então, e repete isso por 200 varreduras:

<!--en:1de5e643-->
Cada varredura revisita as mesmas transições, de modo que a tabela converge para um ponto fixo que depende apenas do registro. Contemos o registro em um modelo estimado: $\hat{P}(s' \mid s, a)$ é a fração das tentativas de $(s, a)$ que caíram em $s'$, e $\hat{r}(s, a)$ é sua recompensa média. O ponto fixo é a tabela de valores ótimos de ação desse *MDP empírico*, a tabela de equivalência à certeza da :numref:`sec_qlearning`. `offline_q` a calcula diretamente, por iteração de valor sobre o modelo contado. Seu argumento `kappa` é uma penalidade por par subtraída dentro de cada backup, que permanece zero até passarmos ao pessimismo mais adiante. Um par nunca tentado tem uma linha de zeros, portanto não leva a lugar nenhum e vale zero. O corte em zero, o menor valor que qualquer política pode ter neste lago porque as recompensas nunca são negativas, impede que a penalidade empurre valores abaixo desse piso. Com um `kappa` positivo, a função também impõe a um par não tentado uma penalidade infinita, mas o corte o devolve ao mesmo piso zero, de modo que o pessimismo deixa os pares não tentados exatamente onde a tabela ingênua já os colocava:

<!--en:f948b945-->
O laço incremental e a solução direta concordam? Executamos ambos no primeiro registro uniforme:

<!--en:2942d193-->
As duas tabelas diferem por menos de um centésimo em cada elemento, e suas políticas gulosas obtêm o mesmo valor. O laço leva segundos por registro e a solução direta milissegundos, por isso os experimentos abaixo chamam `offline_q`. O exercício :exref:`ex_offline-rl-dataset-size` investiga como o erro restante da tabela diminui com o tamanho do registro.

<!--en:e7c62b4e-->
O segundo aprendiz é a clonagem de comportamento da :numref:`sec_imitation`, que ajusta a política que coletou o registro. Em uma tabela, o treinamento por entropia cruzada recupera as frequências de ação do registro em cada estado, de modo que `clone_policy` as conta e age uniformemente em qualquer estado que o registro nunca tenha visitado. Um clone prevê aquilo que o registro alcançou, o retorno descontado médio de seus episódios:

<!--en:26db761b-->
Em cada um dos 40 registros de cada tipo, ajustamos a tabela ingênua, aquela sem penalidade, e o clone, e registramos o que cada um prevê na célula inicial e o que sua política de fato obtém ali. `fit_and_score` faz isso para a tabela, com qualquer penalidade `kappa`, e o método `episode_returns` de `Batch` fornece o retorno descontado de cada episódio registrado, a previsão do clone:

<!--en:1cdc9338-->
`summary` imprime as medianas sobre os 40 registros e em quantos registros a previsão excede o ótimo e o valor exato da própria política; `tally` conta em quantos registros a política de um aprendiz obtém mais do que a de outro, menos ou o mesmo:

<!--en:d495e091-->
Nos registros uniformes, a tabela ingênua prevê mais do que sua própria política obtém em 36 de 40 registros, e mais do que qualquer política pode obter em 28; a previsão mediana é cerca de $0.20$, acima do ótimo $0.18$. Nos registros estreitos, a lacuna é maior: a previsão excede $V^*$ em 39 de 40 registros, com mediana de $0.25$, enquanto as políticas obtêm apenas cerca de $0.1$. Comparar o que um aprendiz prevê com o que sua política obtém é o diagnóstico-padrão do aprendizado por reforço offline, e com redes profundas essa lacuna pode ser muito maior :cite:`Fujimoto.Meger.Precup.2019`.

<!--en:193df6b7-->
De onde vêm as previsões infladas? Tomamos o primeiro registro estreito, traçamos cada par ativo tentado segundo seu suporte $n(s, a)$ contra o erro $\hat{Q}(s, a) - Q^*(s, a)$ da tabela ingênua e marcamos o par escolhido pela política gulosa em cada célula (quando duas ações empatam, `argmax` marca a primeira, enquanto `greedy` divide o empate; empates entre as escolhas são raros nesses registros):

<!--en:5b305700-->
Todo par com mais de vinte amostras erra para cima, em cerca de $0.05$ a $0.15$. Suas próprias transições são bem estimadas, mas seus alvos fazem bootstrapping a partir dos valores de células posteriores, e esses carregam os erros das células que vêm depois delas, os quais o máximo em cada backup posterior inclina para cima. Abaixo de cerca de dez amostras, os erros espalham-se nas duas direções, de $-0.15$ a $+0.26$, e as escolhas de suporte escasso da política gulosa incluem os dois maiores erros do gráfico: duas escolhas apoiam-se em duas amostras e uma em cinco, e duas delas são superestimadas em $0.26$ e $0.20$, mais do que o próprio ótimo. Um único registro poderia ser coincidência, por isso agrupamos as escolhas sobre todos os 40 registros estreitos e comparamos as escolhas apoiadas em uma a cinco amostras com todos os pares que têm suporte tão pequeno:

<!--en:6587a646-->
Cerca de um quarto das escolhas da política gulosa apoia-se em cinco amostras ou menos, e essas escolhas são superestimadas em cerca de $0.2$, duas a três vezes o erro típico de pares com tão pouco suporte. O máximo não escolhe pares escassos ao acaso. Ele escolhe os pares escassos cujos erros calharam de ser positivos, o viés de maximização da :numref:`subsec_dqn-max-bias`, e o backup seguinte repassa seus valores inflados às células anteriores. O descompasso resultante entre as ações contidas no registro e as ações tomadas pela política aprendida chama-se *mudança de distribuição*. No regime online, isso se corrigiria sozinho: o agente tomaria a ação superestimada, coletaria as transições que puxam seu valor para baixo e seguiria adiante. No regime offline, o registro nunca muda, logo o erro permanece.

<!--en:ec50538d-->
### O Clone e a Costura

<!--en:f6326055-->
O clone é quase calibrado. Sua previsão é o próprio retorno médio do registro, uma estimativa não viesada do valor do comportamento, que o valor do clone aproxima de perto; a previsão fica acima do valor do clone em cerca de metade dos registros e abaixo no restante. Nos registros uniformes, essa mesma propriedade é sua fraqueza: ele reproduz um passeio aleatório e obtém $0.01$.

<!--en:afd2fd00-->
A tabela ingênua supera o clone em todos os 40 registros uniformes e obtém cerca de $0.14$, três quartos do ótimo, a partir de dados cujo coletor obteve $0.008$. A razão é o backup por transição. Suponha que um episódio aleatório alcance a célula 10 e depois caia em um buraco, enquanto outro alcance a célula 10 por uma rota diferente e deslize até o objetivo (:numref:`fig_rl_stitching`). O backup avalia a célula 10 pela continuação do segundo episódio e propaga esse valor de volta ao longo da rota do primeiro episódio, compondo um caminho que nenhum único episódio percorreu. Essa composição é chamada de *costura* (stitching), e é o que permite ao Q-learning offline superar a política que coletou seus dados. Nos registros estreitos, o clone torna-se um baseline forte: ele copia um operador que obtém $0.087$ e obtém cerca de $0.09$ por conta própria, enquanto a tabela ingênua, enganada por suas escolhas de suporte escasso, o supera em apenas 27 de 40 registros.

<!--en:78161965-->
![Costura no lago. (a) Dois episódios registrados passam pela célula 10 (destacada). O primeiro (azul) desce pela borda esquerda e termina no buraco 11; o segundo (laranja) vem pela linha superior e segue até o objetivo. (b) O backup por transição une a rota do primeiro episódio à continuação do segundo episódio, um caminho que nenhum episódio registrado percorreu.](../img/mdl-rl-stitching.svg)

<!--en:8fa19aaa-->
## Pessimismo

<!--en:4f4d0fa3-->
### Um Bandit de Dois Braços à Mão

<!--en:e25527a6-->
Antes de modificar o aprendiz do lago, tomemos o menor caso. Um registro offline para um bandit de dois braços contém 100 jogadas do braço 1, que sempre paga $1/2$, e uma única jogada do braço 2, que paga $1$ com probabilidade $1/4$ e $0$ caso contrário. Suponha que essa única jogada tenha pago $1$, o que acontece em uma de cada quatro vezes. O braço com a melhor média empírica passa a ser o braço 2, com $1$ contra $0.5$, e escolhê-lo rende $0.25$ em média.

<!--en:a8864dce-->
Um *limite inferior de confiança* subtrai de cada média empírica $\hat{r}(a)$ um raio que diminui com a contagem $n(a)$ do braço. A desigualdade de Hoeffding, com recompensas em $[0, 1]$, fornece o raio

<!--en:cc4828e8-->
para $K$ braços e uma probabilidade de falha $q$: com probabilidade de pelo menos $1 - q$, a média verdadeira de cada braço está a uma distância de no máximo $b(a)$ de sua média empírica. Com $K = 2$ e $q = 0.1$, temos $b(1) = \sqrt{\log 40 / 200} \approx 0.136$ e $b(2) = \sqrt{\log 40 / 2} \approx 1.358$. Os limites inferiores são $0.5 - 0.136 = 0.364$ para o braço 1 e $1 - 1.358 = -0.358$ para o braço 2, de modo que a regra escolhe o braço 1 :cite:`Rashidinejad.Zhu.Ma.ea.2021`. Em média sobre o que a única jogada poderia ter pago, o melhor braço empírico obtém $\frac34 \cdot 0.5 + \frac14 \cdot 0.25 \approx 0.44$, enquanto a regra do limite inferior obtém $0.5$ todas as vezes.

<!--en:878254ba-->
O pessimismo tem um custo. Se o braço 2 pagasse $0.7$ em média e sua média empírica fosse $0.7$, a regra continuaria recusando-o até que $0.7 - \sqrt{\log 40 / (2 n_2)}$ superasse $0.364$, o que acontece pela primeira vez com $n_2 = 17$ jogadas. Um aprendiz pessimista abre mão de boas ações até que os dados as abonem.

<!--en:e09a48e7-->
### A Penalidade em uma Linha

<!--en:5e9272b0-->
O aprendiz do lago recebe o mesmo tratamento. Cada elemento da tabela ingênua tira a média de $n(s, a)$ alvos ruidosos, de modo que seu erro amostral cai como $1/\sqrt{n(s, a)}$. Com $\kappa > 0$, `offline_q` subtrai $\kappa/\sqrt{n(s, a)}$ dentro de cada backup e corta o resultado em zero,

<!--en:11af50cb-->
A atualização é a ingênua; a única diferença é a penalidade, que é maior onde o registro é mais escasso. Um par nunca tentado permanece no piso de zero, com ou sem penalidade. Essa forma é a versão tabular da iteração de valor pessimista :cite:`Jin.Yang.Wang.2021`. Aqui $\kappa$ é uma escala livre em vez da constante da desigualdade de Hoeffding, porque os alvos de um par fazem bootstrapping a partir dos mesmos sucessores estimados e não são independentes.

<!--en:c577d488-->
A penalidade espelha o bônus da regra do limite superior de confiança da :numref:`sec_exploration`, que escolhe o braço com o maior $\hat{\mu}(a) + \kappa\sqrt{\log t / n(a)}$. Ambos os termos encolhem como $1/\sqrt{n}$; eles diferem no sinal porque diferem na retroalimentação. No regime online, uma estimativa otimista leva o agente a experimentar a ação, e a tentativa corrige a estimativa. No regime offline, nenhuma tentativa é possível, logo a mesma incerteza é subtraída, e uma ação só é escolhida quando os dados a sustentam.

<!--en:a78be2ac-->
### Dados Estreitos e Dados Uniformes

<!--en:5c2eeed9-->
Executamos novamente `offline_q`, o backup da :eqref:`eq_offline_pessimistic` com $\kappa = 0.1$, sobre os mesmos 80 registros:

<!--en:bb964254-->
Nos registros estreitos, o pessimismo cumpre o que o bandit prometeu. A previsão cai de $0.25$ para cerca de $0.13$ e só excede o ótimo em 4 registros. A política obtém mais do que a tabela ingênua em 29 de 40 registros e menos em 1, com mediana de cerca de $0.14$, e supera o clone em 39 de 40.

<!--en:97b68437-->
Nos registros uniformes, a mesma penalidade elimina a superestimação, sem nenhuma previsão acima do ótimo, mas reduz o retorno em 28 de 40 registros e só o aumenta em 4. Com todas as ações tentadas dezenas de vezes, há poucas estimativas sortudas contra as quais se proteger, e uma penalidade que varia de par para par apenas altera qual ação bem suportada parece melhor. A teoria do aprendizado offline pessimista diz quando esperar cada resultado: a garantia do aprendiz por limite inferior exige que o registro cubra os pares da política *ótima*, e não todos os pares :cite:`Rashidinejad.Zhu.Ma.ea.2021`. O registro estreito cobre densamente as escolhas da política ótima e escassamente todo o resto, que é onde o pessimismo ajuda; um registro uniforme cobre tudo, e a tabela ingênua não precisa de proteção.

<!--en:7cc44447-->
### Escolhendo a Penalidade

<!--en:e7d8e68d-->
Quão grande $\kappa$ deve ser? Um valor maior torna a tabela mais cautelosa, e testamos $\kappa = 0.3$ nos mesmos registros:

<!--en:d4261d1b-->
Em $\kappa = 0.3$, o valor inicial é levado a zero em quase todos os registros, e a política perde para a tabela ingênua em 36 dos 40 registros estreitos e em todos os 40 uniformes. A razão é que a penalidade é cobrada em cada backup, e um valor é uma soma descontada ao longo de um caminho. Ao longo de um caminho cujos pares têm cerca de $n$ amostras cada um, as cobranças somam no máximo cerca de $\kappa / (\sqrt{n}\,(1 - \gamma))$, vinte vezes a cobrança por passo com $\gamma = 0.95$; como os episódios terminam no objetivo ou em um buraco, as cobranças de fato acumuladas ao longo de um caminho são menores. Mesmo esse limite superior fica abaixo de $V^*(s_0) = 0.18$ em $\kappa = 0.3$ assim que cada par ao longo do caminho tem mais de mil amostras, ao passo que os registros de 100 episódios contêm várias centenas de amostras na célula inicial e bem menos mais adiante. Com cinco vezes mais dados do mesmo operador, a cobrança por passo diminui por um fator $\sqrt{5}$. A maioria dos pares ao longo do caminho ótimo passa então a ter algumas centenas de amostras, ainda abaixo das mil pedidas pelo limite superior, e mesmo assim, como mostra o exercício :exref:`ex_offline-rl-how-much-pessimism`, $\kappa = 0.3$ causa pouco dano ali: a cobrança de fato acumulada já é suficientemente pequena. A penalidade precisa acompanhar a quantidade de dados, de modo que escolher $\kappa$ é um problema de seleção de modelos.

<!--en:49991b7b-->
### Calibração e Seleção de Modelos

<!--en:75a22ff4-->
Todas as comparações acima usaram o modelo exato do lago conhecido pelo experimentador, algo de que nenhuma implantação offline dispõe. Uma implantação tem apenas o registro e precisa estimar quão bem uma política candidata se sairia, para cada valor de $\kappa$ ou cada tabela aprendida, somente a partir desse registro. Um estimador repondera os episódios registrados pela razão de probabilidades de cada ação sob a política candidata e sob a política de comportamento. Seu peso é o produto dessas razões ao longo de um episódio, o produto cuja variância cresce com o horizonte na :numref:`sec_ppo`, e para uma candidata gulosa a maioria dos episódios recebe peso zero. Outro estimador avalia a candidata no MDP empírico de uma parte retida do registro, o que só é confiável onde essa parte cobre as escolhas da candidata. A calibração pode ser verificada parcialmente: uma tabela que prevê mais do que o melhor retorno descontado em seu próprio registro é suspeita. No lago, essa verificação nunca ativa: o melhor episódio de cada registro retorna cerca de $0.5$ ou mais, acima de todas as previsões desta seção. O exercício :exref:`ex_offline-rl-what-you-cannot-measure` testa ambos os estimadores nos registros uniformes.

<!--en:c25fbbb0-->
## Além da Tabela

<!--en:6d4ab51b-->
### Restringindo a Política ou os Valores

<!--en:2591873f-->
Com estados e ações contínuos não há contagens, mas permanecem as duas respostas desta seção: manter a política próxima das ações sustentadas pelo registro ou empurrar para baixo os valores das ações que ele não sustenta. A primeira é o objetivo regularizado por KL da :numref:`sec_regularized`, tendo a política de comportamento como referência. Em cada estado, a política maximiza

<!--en:3b7c239b-->
e uma ação que o registro nunca tomou carrega penalidade infinita. Na prática, $\pi_e$ é desconhecida e é substituída pelo registro. O TD3+BC, por exemplo, soma ao objetivo do ator a distância quadrática entre a ação da política e a ação registrada :cite:`Fujimoto.Gu.2021`. A menos de uma constante, a distância quadrática é o negativo da log-verossimilhança da ação registrada sob uma gaussiana centrada na ação da política, de modo que o termo é uma estimativa amostral da divergência na outra direção, $D_{\textrm{KL}}(\pi_e \Vert \pi)$. A otimização direta de preferências, que encerra a próxima seção, aprende a partir de um conjunto de dados fixo de preferências entre pares de respostas sob a mesma restrição, com uma política de referência no papel de $\pi_e$.

<!--en:cdaba0ae-->
A segunda resposta substitui $\kappa/\sqrt{n}$, que depende de contagens, por uma penalidade que depende apenas das saídas da rede. O Q-learning conservador (*conservative Q-learning*, CQL) soma à perda de diferença temporal um termo que reduz os valores de todas as ações em um estado registrado e eleva o valor da ação registrada; com ações discretas, o termo é $\alpha_{\textrm{c}}\big(\log\sum_{a'} e^{Q(s, a')} - Q(s, a)\big)$ :cite:`Kumar.Zhou.Tucker.ea.2020`. A primeira parte do termo é um máximo suave sobre as ações, de modo que seu gradiente reduz cada valor na proporção de seu peso softmax: as ações que parecem melhores são as mais reduzidas, quer o registro as sustente ou não, e apenas a ação registrada é elevada (:numref:`fig_rl_cql_push_pull`). A :numref:`tab_rl_offline_families` compara as duas famílias com o que esta seção fez usando contagens.

<!--en:c1c09b85-->
![A penalidade conservadora em um estado registrado, com seis ações das quais o registro contém $a_3$. (a) A penalidade é a diferença entre o máximo suave $\log\sum_{a'} e^{Q(s, a')}$ dos valores (tracejado) e o valor da ação registrada. (b) Um passo de gradiente de tamanho um na penalidade reduz cada valor por seu peso softmax, reduzindo mais os maiores valores, e soma um ao valor registrado, o único que sobe. As variações somam zero.](../img/mdl-rl-cql-push-pull.svg)

<!--en:9595701d-->
:Duas famílias de métodos offline e suas contrapartes no lago.

<!--en:c8f9ef2c-->
| família | o que restringe | nesta seção | representante |

<!--en:6918034d-->
| restrição de política | a política permanece perto das ações registradas | o clone, no extremo | TD3+BC |

<!--en:23c2e267-->
| penalidade de valor | os valores de ações sem suporte são empurrados para baixo | $\kappa/\sqrt{n}$ em `offline_q` | CQL |

<!--en:eb2221b0-->
Uma regra rígida que permitisse apenas ações registradas dentro do máximo não mudaria nada no lago: um par nunca tentado já tem valor zero, o piso, logo nunca vence um máximo. A dificuldade ali era suporte escasso, não ausência de suporte. A Leitura Complementar deste capítulo (:numref:`sec_deep_rl-further-reading`) compara os métodos profundos construídos sobre essas duas ideias.

<!--en:b381d1ed-->
### Condicionamento no Retorno

<!--en:83e46a25-->
Uma terceira abordagem evita o máximo por completo. O Decision Transformer trata cada trajetória registrada como uma sequência de retornos restantes, estados e ações, treina um modelo autorregressivo para prever cada ação e, em tempo de teste, condiciona-o a um retorno desejado alto :cite:`Chen.Lu.Rajeswaran.ea.2021`. Uma rede pequena que condiciona no retorno por aprendizado supervisionado comum recupera grande parte de seu desempenho, de modo que boa parte do ganho vem do condicionamento no retorno, e não da arquitetura de sequências :cite:`Emmons.Eysenbach.Kostrikov.ea.2022`. Métodos condicionados ao retorno têm desempenho próximo ao dos métodos baseados em valor em benchmarks nos quais já existem boas trajetórias no registro. Eles ficam atrás quando uma boa política precisa ser costurada a partir de trechos de episódios diferentes e podem falhar em ambientes estocásticos, nos quais um retorno alto no registro pode ser fruto de sorte :cite:`Paster.McIlraith.Ba.2022,Brandfonbrener.Bietti.Buckman.ea.2022`.

<!--en:894ffea5-->
O menor caso mostra essa falha. Em uma tarefa de um passo, a ação A paga $1$ com probabilidade $1/2$ e $0$ caso contrário, e a ação B sempre paga $0.6$; um comportamento uniformemente aleatório registrou ambas muitas vezes. Todo episódio registrado com retorno $1$ tomou a ação A, de modo que uma política condicionada ao maior retorno do registro sempre toma A e obtém $0.5$, menos do que o $0.6$ de B. A política condicionada ao retorno imita os episódios de sorte, ao passo que um aprendiz Q tira a média dos resultados de cada ação e escolhe B.

<!--en:2d03aff7-->
Já sabemos aprender uma política a partir de um registro fixo, comparar o que ela prevê com o que ela obtém e distinguir uma estimativa bem suportada de uma sortuda. O pessimismo melhora a tabela ingênua quando o registro é estreito e deve ser omitido quando o registro cobre tudo. As contagens mostram quão uniformemente um registro cobre os pares, mas não se ele cobre os pares da política ótima, e nada no registro fixa $\kappa$. A resposta prática habitual é deixar de ser puramente offline: aprender a partir do registro e, em seguida, coletar um pouco de dados novos e fazer ajuste fino. Uma ideia desta seção chega à :numref:`sec_rl_sequences`: lá, o DPO aprende um modelo de linguagem a partir de um conjunto de dados fixo de preferências sob a restrição KL acima.

<!--en:30ac03ff-->
## Resumo

<!--en:acb0f7d6-->
O aprendizado por reforço offline aprende uma política a partir de um registro fixo, que apenas alvos off-policy como os do Q-learning conseguem aproveitar, e somente onde o registro cobre os pares escolhidos pela política aprendida. Sem interação, o máximo no backup seleciona as ações de suporte escasso cujas estimativas calharam de ser altas demais, e nenhuma nova tentativa as corrige: no lago escorregadio, a tabela ingênua prevê mais do que o ótimo na maioria dos registros e obtém bem menos do que prevê. O pessimismo subtrai uma penalidade de incerteza $\kappa/\sqrt{n}$ dentro do backup, o espelho do bônus de exploração. Ele melhora a política quando o registro é estreito e custa retorno quando o registro já cobre todas as ações, e sua escala precisa ser escolhida sem a avaliação exata na qual os experimentos aqui se apoiaram. Métodos offline profundos restringem a política na direção das ações registradas ou penalizam valores sem suporte, enquanto métodos condicionados ao retorno evitam o máximo ao preço da costura e de confiar em episódios sortudos.

<!--en:2294243a-->
## Exercícios

<!--en:59fd218d-->
1. [code] **Quanto pessimismo.** Execute novamente `offline_q` com $\kappa \in \{0, 0.02, 0.05, 0.1, 0.2, 0.3, 1\}$ nos registros uniformes e estreitos e em mais dois tipos de 40 registros cada um: 500 episódios do operador com $\epsilon = 0.2$ e 100 episódios de um operador com $\epsilon = 0.1$.
    1. Para cada tipo de registro, trace o valor exato mediano da política gulosa em função de $\kappa$, com o valor do clone como linha horizontal. Onde a penalidade ajuda, onde é inofensiva e onde prejudica?
    1. O que faz a política gulosa em $\kappa = 1$, e quão bem calibrada é sua previsão? O que esse caso diz sobre a calibração como critério para escolher $\kappa$?
    1. Como se desloca o melhor $\kappa$ à medida que o registro cresce de 100 para 500 episódios do mesmo operador? Relacione sua resposta ao limite $\kappa / (\sqrt{n}\,(1 - \gamma))$ para a cobrança acumulada e explique por que a cobrança de fato acumulada é menor.
    1. Qual informação você usou para encontrar o melhor $\kappa$ da qual uma implantação offline não dispõe?
   :exlabel:`ex_offline-rl-how-much-pessimism`

<!--en:ddbfa5ec-->
1. **Condicionamento na sorte.** O aprendizado supervisionado condicionado ao retorno, a forma tabular mais simples do Decision Transformer, age no estado $s$ para um retorno-alvo $g$ segundo a distribuição de ações do registro entre os episódios que atingiram $g$, $\pi(a \mid s, g) = P_{\mathcal{D}}(a \mid s, G = g)$ :cite:`Brandfonbrener.Bietti.Buckman.ea.2022`. Tome a tarefa de um passo do texto, mas deixe a ação A pagar $1$ com probabilidade $p$.
    1. Para quais valores de $p$ o condicionamento no maior retorno do registro seleciona a ação ótima?
    1. O que o Q-learning offline aprende com os mesmos dados, e por que os episódios de sorte não o enganam?
    1. [code] No lago escorregadio, mantenha apenas os episódios de cada registro uniforme que alcançaram o objetivo, clone-os com `clone_policy` e avalie o resultado de forma exata. Como ele se compara ao clone do registro inteiro e à tabela ingênua? Qual das duas limitações do condicionamento no retorno apontadas no texto essa comparação evidencia?

<!--en:b4fba1bc-->
1. [code] **Tamanho do conjunto de dados e o piso de erro.** Cada elemento da tabela ingênua tira a média de $n(s, a)$ alvos, o que sugere erros caindo como $1/\sqrt{n}$. Sorteie cinco registros uniformes para cada tamanho de $100$, $500$ e $2{,}000$ episódios. Agrupe os suportes $n$ dos pares ativos e os erros absolutos $e = |\hat{Q} - Q^*|$, e calcule a mediana de $e\sqrt{n}$ para $n$ em $[1, 10)$, $[10, 30)$, $[30, 100)$ e $[100, \infty)$. O produto $e\sqrt{n}$ permanece constante? Se ele cresce com $n$, os erros caem mais devagar do que $1/\sqrt{n}$. Explique o resíduo a partir do alvo de um par bem amostrado: o que esse alvo contém além das próprias amostras do par, e como seu erro diminui conforme o registro cresce?
   :exlabel:`ex_offline-rl-dataset-size`

<!--en:3ef72739-->
1. **Pessimismo em um bandit de dois braços.** ● Um registro offline para um bandit de dois braços contém $n_1$ jogadas do braço 1, que sempre paga $1/2$, e $n_2$ jogadas do braço 2, que paga $1$ com probabilidade $1/4$ e $0$ caso contrário. Escreva $r(a)$ para a recompensa média do braço $a$, $\hat{r}(a)$ para sua média empírica e $a^*$ para o melhor braço. Empates favorecem o braço 1.
    1. O melhor braço empírico maximiza $\hat{r}(a)$. Calcule a probabilidade de ele ser o braço 2 e a perda esperada $r(a^*) - r(\hat{a})$ para $n_2 \in \{1, 5, 20\}$. Como a resposta depende de $n_1$?
    1. A regra do limite inferior de confiança do texto seleciona $\hat{a} = \operatorname{argmax}_a \hat{r}(a) - b(a)$ com $b(a) = \sqrt{\log(2K/q) / (2 n(a))}$. Suponha que todo braço tenha pelo menos uma jogada. Use a desigualdade de Hoeffding, tal como enunciada no exercício :exref:`ex_qlearning-ucb-logarithmic-regret` da :numref:`sec_exploration`, e um limite da união para mostrar que $r(a^*) - r(\hat{a}) \leq 2 b(a^*)$ com probabilidade de pelo menos $1 - q$.
    1. A regra otimista $\operatorname{argmax}_a \hat{r}(a) + b(a)$ tem a forma da regra do limite superior de confiança. Deduza o limite análogo para ela. Da contagem de qual braço o limite depende agora, e por que essa dependência é inofensiva online, mas prejudicial offline?
    1. Deixe agora o braço 2 pagar $1$ com probabilidade $0.7$ e tome $n_1 = 100$ e $q = 0.1$. Para $n_2 \in \{5, 10, 17, 30\}$, calcule a probabilidade exata de cada regra — o melhor braço empírico e o limite inferior — selecionar o braço 2, bem como a recompensa esperada de cada regra. Compare com o item (a), em que o braço 2 era o pior braço: contra o que o pessimismo protege, e o que ele custa?

<!--en:3768d179-->
1. [code] **Avaliação sem simulador.** ● Todas as comparações desta seção avaliaram as políticas aprendidas de forma exata no modelo verdadeiro, o que uma implantação offline genuína não pode fazer. A amostragem por importância comum estima o valor de uma política-alvo $\pi$ a partir de $m$ episódios de uma política de comportamento $\pi_e$ por $\frac{1}{m} \sum_i w_i G_i$, e a amostragem por importância ponderada por $\sum_i w_i G_i / \sum_i w_i$, em que $G_i$ é o retorno descontado do episódio $i$ e $w_i = \prod_t \pi(a_t \mid s_t) / \pi_e(a_t \mid s_t)$ é o produto ao longo de seus passos.
    1. Para a política gulosa da tabela ingênua do primeiro registro uniforme, quantos dos 500 episódios do registro recebem peso não nulo? Explique esse número pelo comprimento dos episódios.
    1. Avalie, em vez disso, a versão $\epsilon$-gulosa da tabela ingênua de cada registro uniforme, com $\epsilon = 0.3$, sobre o registro que a treinou. Calcule ambas as estimativas e o tamanho efetivo de amostra $(\sum_i w_i)^2 / \sum_i w_i^2$ dos pesos, e compare as estimativas com o valor exato `mdp.policy_value(pi)[0]`, que só o experimentador pode calcular. Para uma política-alvo fixa, a amostragem por importância comum é não viesada. Como a dispersão dos pesos explica os erros das duas estimativas?
    1. Algum dos dois estimadores poderia ter selecionado $\kappa$ de forma confiável no exercício :exref:`ex_offline-rl-how-much-pessimism`?

    *Adaptado de Richard S. Sutton e Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Seção 5.5.*
   :exlabel:`ex_offline-rl-what-you-cannot-measure`

<!--en:ee3f6dde-->
1. **Q-learning conservador em uma tabela.** ●● O Q-learning conservador :cite:`Kumar.Zhou.Tucker.ea.2020` soma ao erro quadrático de Bellman um termo que reduz os valores sob uma distribuição de ações escolhida $\mu(a \mid s)$ e os eleva sob a distribuição empírica de ações do registro $\hat{\pi}_e(a \mid s) = n(s, a) / n(s)$, em que $n(s) = \sum_a n(s, a)$. Em uma tabela, uma iteração escolhe
   $$
   \begin{aligned}
   \hat{Q}_{k+1} &= \operatorname*{argmin}_Q\; \alpha_{\textrm{c}} \Big( \mathbb{E}_{s \sim \mathcal{D},\, a \sim \mu(\cdot \mid s)}\big[Q(s, a)\big] - \mathbb{E}_{(s, a) \sim \mathcal{D}}\big[Q(s, a)\big] \Big) \\
   &\quad + \frac{1}{2} \mathbb{E}_{(s, a) \sim \mathcal{D}} \Big[ \big( Q(s, a) - \hat{\mathcal{T}} \hat{Q}_k(s, a) \big)^2 \Big],
   \end{aligned}
   $$
   em que $\mathbb{E}_{\mathcal{D}}$ tira a média sobre as transições do registro, $\alpha_{\textrm{c}} > 0$ define a intensidade da penalidade e $\hat{\mathcal{T}} \hat{Q}_k(s, a)$ tira a média do alvo do Q-learning $r + \gamma \max_{a'} \hat{Q}_k(s', a')$ sobre as transições a partir de $(s, a)$ no registro. Suponha que $\mu(a \mid s) > 0$ somente onde $n(s, a) > 0$; caso contrário, o objetivo é ilimitado inferiormente.
    1. Mostre que todo par com $n(s, a) > 0$ satisfaz
       $$\hat{Q}_{k+1}(s, a) = \hat{\mathcal{T}} \hat{Q}_k(s, a) - \alpha_{\textrm{c}} \Big( \frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1 \Big).$$
       Quais pares a penalidade reduz, e quais ela eleva?
    1. Seja $\mu = \pi$ para alguma política $\pi$. Mostre que uma iteração reduz $\sum_a \pi(a \mid s) \hat{Q}_{k+1}(s, a)$ em $\alpha_{\textrm{c}} \big( \sum_a \pi(a \mid s)^2 / \hat{\pi}_e(a \mid s) - 1 \big)$ em relação à mesma média do backup, e que essa quantidade é não negativa.
    1. Tome para $\mu$ a política gulosa da tabela ingênua do primeiro registro estreito. Para seus pares ativos, trace a penalidade CQL do item (a) e a penalidade $\kappa / \sqrt{n(s, a)}$ de `offline_q` em função de $n(s, a)$. A qual propriedade dos dados cada penalidade responde, e quais pares as duas tratam de forma diferente?

<!--en:020c9d61-->
[Discussões](https://d2l.discourse.group/t/36806)

<!--en:00f52c3d-->
Aprendizado por Reforço Offline: Mudança de Distribuição e Pessimismo<br>**conjuntos de dados fixos · costura de trajetórias · extrapolação fora da distribuição · limites inferiores de confiança · CQL e restrições de política**

<!--en:a480379a-->
::: {.slide title="Aprendendo Quando Nenhuma Nova Ação Pode Ser Tentada"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:2b5ccfa1-->
- **Cenários puramente offline:** prontuários clínicos, sistemas de recomendação e registros de teleoperação robótica fornecem um conjunto de dados fixo $\mathcal{D}$ com **zero interação adicional com o ambiente**.

<!--en:8ebf5f4e-->
- **Viés de maximização sem verificação:** em 100 episódios estreitos no FrozenLake ($V^*(s_0) = 0.180$), o Q-learning offline ingênuo prevê **$0.25$**, mas obtém apenas **$0.11$**, porque nenhum rollout jamais refuta ações sortudas de suporte escasso.

<!--en:7434d8f9-->
::: {.slide title="Três Regimes de Dados: On-Policy, Off-Policy e Offline"}

<!--en:9bcb4542-->
[Compatibilidade entre Dados e Alvos]{.kicker}

<!--en:8f4d4475-->
- **On-policy (REINFORCE, A2C, PPO):** exige trajetórias da política atual $\pi_\theta$; razões $\rho_t$ estendem um lote por apenas algumas épocas.

<!--en:6c181ba6-->
- **TD on-policy ($\delta_{\textrm{SARSA}} = r + \gamma Q(s', a') - Q(s, a)$):** como $a' \sim \pi_e(\cdot \mid s')$, o SARSA em um registro fixo converge para $Q^{\pi_e}$ (avaliando o coletor, sem melhorá-lo).

<!--en:f5c0a2be-->
- **Otimalidade off-policy ($r + \gamma \max_{a'} Q(s', a')$):** não depende de $\pi_e$, mirando em $Q^*$ — desde que $\mathcal{D}$ satisfaça a **condição de cobertura** sobre todos os pares visitados pela política gulosa.

<!--en:b35c598f-->
::: {.slide title="Dois Registros Fixos no FrozenLake Escorregadio"}

<!--en:1d93fbaf-->
[Benchmark Experimental]{.kicker}

<!--en:d925f941-->
No FrozenLake escorregadio $4 \times 4$ ($11$ células não terminais $\times 4$ ações $= 44$ pares ativos, valor inicial ótimo exato $V^*(s_0) = 0.180$), geramos 40 conjuntos de dados para cada uma de duas políticas de comportamento contrastantes:

<!--en:b6bba99b-->
- **Contrapartida entre cobertura e competência:**
  - **Registro uniforme (500 episódios aleatórios):** retorno péssimo do comportamento ($0.008$), mas tenta todos os $44/44$ pares ativos com suporte mediano $n(s, a) = 42$.
  - **Registro estreito (100 episódios $\epsilon$-gulosos de especialista, $\epsilon = 0.2$):** retorno forte do comportamento ($0.087$), mas concentra $85\%$ de suas ações em $\pi^*$, deixando o suporte mediano em apenas $8$ amostras por par.

<!--en:d0c882ba-->
::: {.slide title="Varrendo o Q-Learning Tabular sobre um Registro Fixo"}

<!--en:dfd24976-->
[Q Offline Incremental]{.kicker}

<!--en:97670018-->
Podemos executar o Q-learning tabular padrão (`offline_q_sweeps`) sobre um registro fixo $\mathcal{D}$ embaralhando as transições registradas por 200 épocas com tamanho de passo decrescente $\alpha_n = 1/(1 + 0.1 n(s, a))$:

<!--en:5563fa44-->
::: {.slide title="Equivalência à Certeza: Resolvendo o MDP Empírico"}

<!--en:634596ab-->
[O Ponto Fixo Empírico]{.kicker}

<!--en:8db10f11-->
Como cada varredura revisita exatamente as mesmas transições registradas, o Q-learning incremental converge para a tabela de valores ótimos do **MDP empírico** do registro ($\hat{P}(s' \mid s, a) = n(s, a, s')/n(s, a)$, $\hat{r}(s, a) = \sum r / n(s, a)$):

<!--en:a0b2de32-->
::: {.slide title="Equivalência à Certeza: Resolvendo o MDP Empírico (verificação)"}

<!--en:634596ab-2-->
[O Ponto Fixo Empírico]{.kicker}

<!--en:119ffd2d-->
Em um registro de 500 episódios (cerca de 4000 transições) da política uniforme, as varreduras incrementais e a solução direta concordam:

<!--en:5c02a558-->
::: {.slide title="Clonagem de Comportamento e Costura de Trajetórias"}

<!--en:2d32e5c8-->
[Costurando Subtrajetórias]{.kicker}

<!--en:deba1571-->
- **Clonagem de comportamento (`clone_policy`):** copia as frequências empíricas $\hat{\pi}_e(a \mid s) = n(s, a)/n(s)$ sem melhoria.

<!--en:5dbdfd65-->
- **Costura de trajetórias:** backups de Bellman propagam para trás a continuação até o objetivo do Episódio 2 na célula 10 ao longo do prefixo rápido do Episódio 1.

<!--en:e7372c1b-->
::: {.slide title="Q-Learning Offline Ingênuo vs. Clonagem de Comportamento"}

<!--en:343fa0a9-->
[Comparação Empírica]{.kicker}

<!--en:f89024af-->
Comparando o que cada aprendiz **prevê** na célula inicial ($\max_a \hat{Q}(s_0, a)$) com o que sua política **de fato obtém** ($V^\pi(s_0)$ resolvido exatamente no MDP verdadeiro) ao longo de 40 registros uniformes e 40 registros estreitos:

<!--en:146425cf-->
- **Costura de trajetórias nos registros uniformes:** a clonagem de comportamento copia um passeio aleatório e obtém **$0.01$**, ao passo que o Q-learning ingênuo costura bons segmentos de diferentes episódios aleatórios para obter **$0.14$** (superando o clone em $40/40$ registros).

<!--en:c67f6ffc-->
- **Superestimação nos registros estreitos:** o Q-learning ingênuo prevê **$0.25 > V^* = 0.18$** em $39/40$ registros estreitos, mas obtém apenas **$0.11$** (superando por pouco o $0.09$ do clone em $27/40$ registros).

<!--en:bd1aa539-->
::: {.slide title="De Onde Vêm as Previsões Infladas"}

<!--en:ef4e9d12-->
[Escolhas Fora da Distribuição]{.kicker}

<!--en:25b030e0-->
- Traçar o erro de estimação $\hat{Q}(s, a) - Q^*(s, a)$ contra a contagem de amostras do par $n(s, a)$ no primeiro registro estreito revela por que o Q-learning ingênuo falha:

<!--en:d23c2d9c-->
- Para pares pouco amostrados ($n \le 10$), as transições empíricas têm variância enorme, espalhando os erros de $-0.15$ a **$+0.26$**.

<!--en:5074c256-->
- O operador guloso $\operatorname{argmax}_a \hat{Q}(s, a)$ escolhe sistematicamente os pares de suporte escasso ($n = 2$ ou $n = 5$) que sofreram erros positivos de sorte.

<!--en:0f2fb0e9-->
::: {.slide title="Agrupando as Escolhas Gulosas nos 40 Registros Estreitos"}

<!--en:17b075e2-->
[Mudança de Distribuição Medida]{.kicker}

<!--en:87400ca6-->
Agrupar os pares estado-ação escolhidos pela política gulosa em todos os 40 conjuntos de dados estreitos confirma que o operador $\max_a$ atua como um filtro de seleção para ações escassas e superestimadas:

<!--en:2d926f7b-->
**Mudança de distribuição offline:** nada menos que **$23\%$ das escolhas da política gulosa** apoiam-se em $1$ a $5$ transições registradas, carregando um erro positivo mediano de **$+0.22$** (maior do que o próprio valor ótimo verdadeiro $V^*(s_0) = 0.180$). Como o registro é fixo, nenhum rollout online jamais refuta esses valores fantasmas.

<!--en:32ec57e8-->
::: {.slide title="Pessimismo sob Incerteza: Um Bandit de Dois Braços"}

<!--en:95a92155-->
[Limites Inferiores de Confiança]{.kicker}

<!--en:709237c1-->
- **Argmax empírico ingênuo:** enganado por 1 sorteio de sorte do Braço 2 ($\hat{r}(2) = 1.0$, média verdadeira $0.25$), obtendo retorno esperado de $0.4375$.

<!--en:bea038e5-->
- **Limite inferior de confiança (LCB):** subtrai o raio de incerteza $b(1) = 0.136$ vs. $b(2) = 1.358$, selecionando com segurança o Braço 1 bem suportado ($+0.364 > -0.358$).

<!--en:bdd5a639-->
::: {.slide title="Iteração de Valor Pessimista no Lago"}

<!--en:5b80a234-->
[Pessimismo Tabular]{.kicker}

<!--en:18af06c9-->
Em um MDP, a **iteração de valor pessimista** (Jin, Yang e Wang, 2021) subtrai uma penalidade inversamente proporcional à raiz quadrada da contagem $\kappa / \sqrt{n(s, a)}$ dentro de cada backup de Bellman (cortando no piso conhecido do ambiente, $0$):

<!--en:28aef53f-->
- **Imagem espelhada da exploração UCB (§{sec_exploration}):** o UCB online *soma* $+\kappa \sqrt{\log t / n(s, a)}$ para atrair o agente a visitar pares incertos e coletar dados corretivos; o LCB offline *subtrai* $-\kappa / \sqrt{n(s, a)}$ para afastar a política de pares sem suporte onde novos dados jamais chegarão.

<!--en:09bec38a-->
::: {.slide title="Quando o Pessimismo Ajuda — e Quando Atrapalha"}

<!--en:764d8e2e-->
[Registros Estreitos vs. Uniformes]{.kicker}

<!--en:810bc883-->
Executar a iteração de valor pessimista com $\kappa = 0.1$ em todos os 40 registros estreitos e 40 registros uniformes demonstra a fronteira teórica exata do pessimismo offline (Rashidinejad et al., 2021):

<!--en:c55c2199-->
- **Em registros estreitos de especialista ($\kappa = 0.1$ vence):** elimina a superestimação ($0.25 \to 0.13$), supera o Q-learning ingênuo em **$29/40$ registros** (perdendo em apenas $1$) e supera a clonagem de comportamento em **$39/40$ registros**.

<!--en:dd957bca-->
- **Em registros aleatórios uniformes ($\kappa = 0.1$ atrapalha):** quando cada par já está bem coberto ($n \approx 42$), não há discrepâncias escassas de sorte para podar, e penalidades desiguais de contagem distorcem diferenças válidas de valor (perdendo para o Q ingênuo em $28/40$ registros).

<!--en:ee723c4f-->
::: {.slide title="Excesso de Pessimismo e o Dilema da Seleção Offline de Modelos"}

<!--en:34a4af66-->
[Escolhendo Kappa]{.kicker}

<!--en:811385d1-->
O que acontece se aumentarmos a penalidade para $\kappa = 0.3$ nos registros estreitos de 100 episódios?

<!--en:58ae8850-->
- **Cobrança cumulativa no horizonte:** como $-\kappa/\sqrt{n(s,a)}$ é subtraída em *cada* passo de backup, as penalidades se acumulam ao longo de uma trajetória até $\sim \frac{\kappa}{\sqrt{n}(1 - \gamma)} = 20 \frac{\kappa}{\sqrt{n}}$, levando os valores iniciais a $0.00$ em $\kappa = 0.3$.

<!--en:508d448f-->
- **Por que calibrar $\kappa$ offline é difícil:** sem simulador, a avaliação off-policy via pesos de importância de trajetória $\prod_t \frac{\pi(a_t \mid s_t)}{\pi_e(a_t \mid s_t)}$ atribui peso $0$ à maioria dos episódios sob uma política determinística e explode em variância no restante.

<!--en:f6e78aab-->
::: {.slide title="RL Offline Profundo: Restrições de Política e Penalidades de Valor"}

<!--en:0c75face-->
[Além das Contagens Tabulares]{.kicker}

<!--en:e31b8e4f-->
- **1. Restrições de política (TD3+BC, IQL, DPO):** mantêm $\pi(\cdot \mid s)$ próxima da política de comportamento $\pi_e(\cdot \mid s)$ por meio de penalidades KL ou $L_2$ nas ações.

<!--en:820058ca-->
- **2. Q-learning conservador (CQL; Kumar et al., 2020):** adiciona $\alpha_{\textrm{c}}\mathbb{E}_s[\log\sum_{a'} e^{Q_w(s,a')} - Q_w(s, a_{\textrm{log}})]$ para empurrar para baixo os valores de todas as ações (suprimindo picos fora da distribuição) enquanto puxa para cima as ações registradas na proporção de $\hat{\pi}_e(a \mid s)$.

<!--en:a5736104-->
::: {.slide title="Modelagem de Sequências Condicionada ao Retorno e Suas Armadilhas"}

<!--en:7c1baf25-->
[Condicionamento no Retorno]{.kicker}

<!--en:0ff26c1e-->
O **Decision Transformer** (Chen et al., 2021) contorna inteiramente os backups de Bellman e o $\max_{a'}$ treinando um modelo de sequências autorregressivo sobre $(g_0, s_0, a_0, g_1, s_1, a_1, \dots)$ para prever $a_t$ dado um retorno restante desejado $g_t$:

<!--en:23915724-->
- **Vantagem (sem tríade mortal):** perda supervisionada pura de entropia cruzada/MSE sobre sequências registradas — sem bootstrapping e sem divergência de valor fora da distribuição.

<!--en:1be4844d-->
- **Limitação 1 (costura fraca):** condicionado a um retorno alto $g$, o modelo imita trajetórias inteiras que alcançaram $g$ em vez de costurar subtrajetórias entre episódios malsucedidos.

<!--en:b1b9095f-->
- **Limitação 2 (a armadilha da sorte estocástica):** em um bandit de 1 passo no qual a **Ação A** paga $1$ com probabilidade $0.5$ ($0$ caso contrário, média $0.5$) e a **Ação B** paga deterministicamente $0.6$:
  - Todo episódio registrado com retorno $g = 1.0$ tomou a Ação A.
  - Condicionar no retorno máximo $g = 1.0$ seleciona, portanto, a Ação A ($0.50$) em vez da Ação B ótima ($0.60$).

<!--en:fc9fefcc-->
::: {.slide title="Teste de Conceitos: Costura, Limiares de LCB e CQL"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:9e55f275-->
Teste seu domínio dos fundamentos de RL offline:

<!--en:b32c4788-->
1. **Calibração vs. retorno:** nos registros aleatórios uniformes do FrozenLake, por que a clonagem de comportamento é perfeitamente calibrada ($\text{pred } 0.01 \approx \text{earned } 0.01$) e, ainda assim, mais de dez vezes pior do que o Q-learning offline ingênuo ($\text{earned } 0.14$)?

<!--en:a4167b05-->
2. **Suporte mínimo para o LCB:** em nosso bandit de 2 braços ($b(a) = \sqrt{\log 40 / (2n(a))}$, LCB do Braço 1 $= 0.364$), se o Braço 2 tem média empírica $\hat{r}(2) = 0.70$, por que o LCB rejeita o Braço 2 com $n(2) = 10$ jogadas e o aceita com $n(2) = 17$ jogadas?

<!--en:f22563cb-->
3. **Ponto fixo do CQL tabular:** no CQL tabular, um passo define $\hat{Q}(s, a) = \hat{\mathcal{T}}\hat{Q}(s, a) - \alpha_{\textrm{c}}\big(\frac{\mu(a \mid s)}{\hat{\pi}_e(a \mid s)} - 1\big)$. Quais pares estado-ação têm seus valores reduzidos, e quais têm seus valores elevados?

<!--en:557b98b6-->
**Respostas:**

<!--en:4b6eb8ff-->
1. A clonagem de comportamento estima o retorno médio do coletor aleatório sem nenhum viés de $\max_a$; o Q-learning offline **costura** um episódio aleatório que alcançou uma célula intermediária com um episódio *diferente* que alcançou o objetivo a partir daquela célula.

<!--en:0c6e0ed9-->
2. Em $n(2) = 10$, $0.70 - \sqrt{\log 40 / 20} = 0.70 - 0.430 = \mathbf{0.270 < 0.364}$; em $n(2) = 17$, $0.70 - \sqrt{\log 40 / 34} = 0.70 - 0.329 = \mathbf{0.371 > 0.364}$.

<!--en:b38d171d-->
3. Ações escolhidas por $\mu$ *com mais frequência* do que pelo registro de comportamento ($\mu(a \mid s) > \hat{\pi}_e(a \mid s)$) são **empurradas para baixo**, enquanto ações comuns no registro ($\mu(a \mid s) < \hat{\pi}_e(a \mid s)$) são **empurradas para cima**.

<!--en:6789a403-->
::: {.slide title="Resumo: Métodos de Aprendizado por Reforço Offline"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:1d065aef-->
| Método | O que otimiza | Capacidade de costura | Proteção contra ações OOD | Comportamento em registros estreitos vs. uniformes |

<!--en:5d1edee0-->
| **Clonagem de comportamento (BC)** | Supervisionado $\max_\pi \mathbb{E}_{\mathcal{D}}[\log \pi(a \mid s)]$ | **Nenhuma** | Completa (permanece em $\hat{\pi}_e$) | Forte em registros estreitos de especialista ($0.09$), falha nos uniformes ($0.01$) |

<!--en:4944aef5-->
| **SARSA offline** | TD on-policy $r + \gamma Q(s', a'_{\textrm{log}})$ | **Nenhuma** | Avalia apenas $Q^{\pi_e}$ | Converge para o valor do coletor sem melhoria |

<!--en:da9fc920-->
| **Q offline ingênuo** | Bellman empírico $\max_{a'} \hat{Q}(s', a')$ | **Alta** | **Nenhuma** (escolhe pares escassos de sorte) | Destaca-se nos uniformes ($0.14$), superestima nos estreitos ($0.25$ vs. $0.11$) |

<!--en:626dd8a7-->
| **Q pessimista / CQL** | Penaliza o backup por $-\kappa/\sqrt{n}$ ou log-sum-exp | **Alta** | **Forte** (suprime pares escassos) | Vence nos registros estreitos ($0.14$, supera BC em $39/40$); prejudica se aplicado em excesso |

<!--en:8cf430c7-->
| **Condicionamento no retorno (DT)** | Autorregressivo $\pi(a_t \mid s_{\le t}, g_{\le t})$ | **Limitada** | Evita o operador $\max_{a'}$ | Vulnerável ao viés estocástico de “trajetória de sorte” |
