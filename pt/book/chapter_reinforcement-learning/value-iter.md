<!--en:9ab3c867-->
# Programação Dinâmica

<!--en:730c0ea3-->
A seção anterior representou o lago congelado por meio de dois arrays e um desconto, deixando uma questão em aberto. Na célula 9, *baixo* é o único comando que não pode fazer o agente escorregar para o buraco vizinho, mas ele desvia o agente para os lados em duas vezes a cada três. Essa segurança compensa os movimentos perdidos? No gelo calmo não haveria o que decidir: o caminho mais curto até o objetivo leva seis movimentos, e segui-lo é a melhor opção. No gelo escorregadio, o caminho mais curto passa rente aos buracos, e um comando que avança uma célula pode, em um deslize, encerrar o episódio. Qual comando é melhor não pode ser lido apenas na próxima célula. Depende de quanta recompensa o agente ainda pode esperar obter de cada célula em que venha a cair, caso continue agindo bem dali em diante.

<!--en:c7da81f1-->
Richard Bellman estudou decisões em múltiplos estágios desse tipo na década de 1950 e descobriu que essa pontuação — o *valor* de um estado — satisfaz uma equação local :cite:`BellmanDPBook`. O valor de uma célula é a recompensa de um movimento somada ao valor descontado da célula à qual o movimento leva, em média sobre os deslizes. Os valores são definidos por todo o futuro; contudo, cada um deles está acoplado apenas aos valores de seus vizinhos, de modo que todos podem ser calculados em conjunto repetindo uma consulta um passo à frente. Bellman chamou o método de *programação dinâmica*. Suas respostas são exatamente aquelas que os métodos de aprendizado das seções seguintes buscam aproximar e, em um problema pequeno, permitem verificar esses métodos.

<!--en:a05bff06-->
Esta seção define valores para uma política fixa e para a melhor política, deduz as equações de Bellman e mostra que repetir a consulta de um passo converge, com uma regra que indica quando parar. No lago escorregadio, a política encontrada alcança o objetivo cerca de dezesseis vezes mais frequentemente do que o caminho mais curto e, em quatro células, afasta-se do objetivo; calculamos o porquê. Ao final, retornamos ao bônus de aproximação da seção anterior e calculamos o que ele faz com a melhor política. Tudo aqui lê a tabela de transição conhecida $P$.

<!--en:63c44335-->
## Valores e as Equações de Bellman

<!--en:d1ffe34a-->
### Políticas e Valores

<!--en:960b970d-->
A :numref:`sec_mdp` chamou de política qualquer regra para escolher ações. Em geral, uma *política* $\pi(a \mid s)$ é uma distribuição condicional sobre as ações $a \in \mathcal{A}$ dado o estado $s \in \mathcal{S}$: em alguma célula do lago, as probabilidades de *esquerda*, *baixo*, *direita* e *cima* podem ser $(0.4, 0.2, 0.1, 0.3)$. Escrevemos $\pi(\cdot \mid s)$ para a distribuição inteira em $s$. Uma política *determinística* concentra toda a sua probabilidade em uma única ação, que denotamos por $\pi(s)$.

<!--en:e6a57176-->
Fixe uma política. Um agente que parte de $s_0$ sorteia $a_t \sim \pi(\cdot \mid s_t)$, move-se para $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ e coleta o retorno descontado $\sum_t \gamma^t r(s_t, a_t)$ da :numref:`sec_mdp`. Execuções diferentes produzem trajetórias diferentes, por isso pontuamos o estado inicial pelo retorno médio,

<!--en:32a62b72-->
Essa é a *função valor* de $\pi$. O estado inicial é arbitrário, de modo que $V^\pi$ atribui um número a cada estado: a recompensa que um agente seguindo $\pi$ a partir dali pode esperar coletar. No lago, a única recompensa é a de entrar no objetivo; logo, $V^\pi(s)$ é a probabilidade de alcançar o objetivo a partir de $s$, com cada sucesso ponderado por $\gamma^t$ para o passo $t$ em que o agente entra no objetivo.

<!--en:1acd58c0-->
A pergunta na célula 9 compara comandos, enquanto $V^\pi$ tira a média sobre eles. O *valor de ação* fixa a primeira ação e segue a política daí em diante:

<!--en:c32989e7-->
A soma começa em $t = 1$ porque a primeira recompensa já está fixada por $a_0$: execute a ação dada por um passo e siga a política para sempre. Tirar a média do valor de ação sobre a própria primeira ação da política recupera o valor de estado,

<!--en:975432be-->
Assim, $V^\pi(s)$ é uma média ponderada dos números $Q^\pi(s, \cdot)$ e nunca excede o maior deles: $\max_a Q^\pi(s, a) \geq V^\pi(s)$, valendo a igualdade apenas se a política concentrar toda a sua probabilidade em ações que atingem o máximo. Todo passo de melhoria nesta seção parte dessa desigualdade.

<!--en:75970310-->
### A Forma de Esperança

<!--en:7b600de9-->
Os valores são definidos por somas infinitas, mas a propriedade de Markov acopla cada um aos seus vizinhos. Divida uma trajetória após sua primeira transição. A primeira parte contém a ação $a_0$, a recompensa $r(s_0, a_0)$ e o próximo estado $s_1$; o restante é uma trajetória que começa em $s_1$. Pela propriedade de Markov, o retorno esperado do restante depende do passado apenas por meio de $s_1$ e é igual a $V^\pi(s_1)$. O valor em $s_0$ é, portanto, a recompensa imediata esperada somada ao valor esperado descontado do próximo estado:

<!--en:49fd169b-->
A esperança externa tira a média sobre a escolha de $a_0$ pela política; a interna tira a média sobre o próximo estado $s_1$ do ambiente dada aquela ação. Para espaços de estados e de ações finitos, as esperanças reduzem-se a somas:

<!--en:18d825df-->
Condicionar também na primeira ação fornece a equação correspondente para o valor de ação:

<!--en:2db2357b-->
Essas são as *equações de esperança de Bellman*. Para uma política fixa, a :eqref:`eq_dynamic_programming_val` é um sistema de $|\mathcal{S}|$ equações lineares nas $|\mathcal{S}|$ incógnitas $V^\pi(s)$: o horizonte infinito foi absorvido pela recursão.

<!--en:a2ff5392-->
Uma célula do lago mostra que tipo de sistema é esse. Considere uma política que comanda *baixo* na célula 14, ao lado do objetivo. *Baixo* bate na parede inferior e deixa o agente na célula 14, enquanto os dois deslizes o levam à esquerda para a célula 13 ou à direita para dentro do objetivo, que paga um. Cada desfecho tem probabilidade $1/3$, e o objetivo, por ser um estado terminal, tem valor zero; assim, a :eqref:`eq_dynamic_programming_val` na célula 14 escreve-se

<!--en:b6e924d6-->
A incógnita $V^\pi(14)$ aparece nos dois lados, pois um deslize pode deixar o agente onde estava, e $V^\pi(13)$ depende, por sua vez, de seus próprios vizinhos, entre eles a célula 14. Em uma árvore de jogo, os valores poderiam ser preenchidos das folhas até a raiz, um por vez. O lago escorregadio possui ciclos, e suas equações precisam ser resolvidas conjuntamente: como um único sistema linear, ou partindo de um chute inicial e aplicando repetidamente o lado direito. Ambos os caminhos aparecem a seguir.

<!--en:8af570d1-->
Todo lado direito acima avalia o mesmo colchete para um par estado-ação: a recompensa imediata mais o valor esperado descontado do próximo estado. Essa consulta um passo à frente chama-se *backup*, pois traz os valores dos sucessores de volta para o estado. Nos arrays de `TabularMDP` da :numref:`sec_mdp`, os backups de todos os pares estado-ação reduzem-se a um único produto matricial, que contrai o último eixo de `P[s, a, s']` contra um vetor de valores `V`. Adicionamos essa operação à classe como o método `backup`, que retorna o array de colchetes indexado por $(s, a)$:

<!--en:2e4fbddf-->
### A Equação de Otimalidade

<!--en:3d871996-->
Uma política *ótima* maximiza o valor. Em princípio, a melhor política poderia depender do estado inicial, examinar todo o histórico do episódio ou aleatorizar. Em um MDP finito descontado, nada disso é necessário, conforme afirmou a :numref:`sec_mdp`:

<!--en:36afc271-->
**Proposição (existência de uma política uniformemente ótima).** *Em um MDP finito com desconto $0 \leq \gamma < 1$, existe uma política estacionária e determinística $\pi^*$ que é ótima em todos os estados simultaneamente: $V^{\pi^*}(s) \geq V^\pi(s)$ para todo $s \in \mathcal{S}$ e para toda política $\pi$, incluindo políticas estocásticas e políticas dependentes do histórico* :cite:`Puterman.1994`.

<!--en:e865eeec-->
O valor de uma política dependente do histórico é definido pelo mesmo retorno esperado. Escrevemos $V^* \equiv V^{\pi^*}$ e $Q^* \equiv Q^{\pi^*}$, e perguntamos qual equação $V^*$ satisfaz. Duas comparações fornecem a resposta. Primeiro, a equação de esperança de $\pi^*$ diz que $V^*(s)$ é igual ao colchete $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^*(s')$ da ação $a = \pi^*(s)$, logo $V^*(s)$ não pode exceder o maior colchete. Segundo, uma política que executa alguma ação $a$ em $s$ uma vez e segue $\pi^*$ daí em diante tem valor igual ao colchete de $a$; pela proposição, nenhuma política supera $\pi^*$, portanto nenhum colchete excede $V^*(s)$. Juntas, as duas comparações dizem que $V^*(s)$ é o maior colchete:

<!--en:6dd0deb2-->
Essa é a *equação de otimalidade de Bellman* :cite:`BellmanDPPaper,BellmanDPBook`. Em palavras, o valor de um estado sob jogo ótimo é o valor da melhor primeira jogada seguida de jogo ótimo a partir de onde quer que essa jogada leve. Diferentemente da forma de esperança, a equação não menciona nenhuma política: trata-se de uma equação na tabela incógnita $V^*$, e é não linear por causa do máximo. A primeira comparação mostra ainda que a ação $\pi^*(s)$ atinge esse máximo. Conhecendo $V^*$, uma ação ótima é encontrada, portanto, com uma consulta de um passo usando o modelo:

<!--en:d7ccc7ef-->
A versão em valores de ação da :eqref:`eq_bellman_optimality` decorre de substituir $V^*(s') = \max_{a'} Q^*(s', a')$ dentro do colchete:

<!--en:ea432ab6-->
As duas formas diferem no que a extração exige. A partir de $Q^*$, a ação ótima é $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$, sem modelo, enquanto a extração a partir de $V^*$ pela :eqref:`eq_optimal_policy` requer $P$ e $r$. Essa diferença passa a importar assim que o modelo é desconhecido. Quando o modelo é conhecido, a consulta de um passo da :eqref:`eq_optimal_policy` também pode ser estendida para muitos passos. Programas que jogam jogos de tabuleiro buscam muitas jogadas à frente, usando as regras do jogo como modelo :cite:`Silver.Hubert.Schrittwieser.ea.2018` ou um modelo aprendido por eles :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020`.

<!--en:f667fe8f-->
### Diagramas de Backup

<!--en:72553858-->
As quatro equações compartilham uma única estrutura: o valor em uma raiz é montado a partir dos valores um passo abaixo dela. A :numref:`fig_rl_backups` apresenta-as lado a lado. O último diagrama mostra o que um aprendiz precisa fazer sem o modelo: como não pode tirar a média sobre os próximos estados do ambiente, ele usa a única transição observada.

<!--en:8a29f13b-->
![Diagramas de backup. Círculos abertos representam estados, pontos preenchidos representam pares estado-ação, e cada diagrama mostra como o valor na raiz é montado a partir dos valores um passo abaixo dela. Da esquerda para a direita: (a) a função valor tira a média sobre as ações da política e os próximos estados do ambiente; (b) a função valor de ação fixa a primeira ação e tira a média em seguida; (c) o operador de otimalidade substitui a média sobre ações por um máximo, desenhado como um arco; (d) um backup amostrado não pode calcular a média do ambiente, por isso usa a única transição observada, em azul, e mantém o máximo no próximo estado.](../img/mdl-rl-backups.svg)

<!--en:f7a40e5e-->
## Iteração de Valor

<!--en:df8e6716-->
Carregamos o lago escorregadio da :numref:`sec_mdp` como um `TabularMDP` com $\gamma = 0.95$, juntamente com um símbolo de seta por ação para impressão:

<!--en:23685785-->
### O Algoritmo

<!--en:a4600db9-->
A equação de otimalidade define $V^*$ apenas de forma implícita. Para calculá-la, leia o lado direito da :eqref:`eq_bellman_optimality` como uma aplicação: o *operador de otimalidade de Bellman* $\mathcal{T}$ recebe qualquer tabela $V: \mathcal{S} \to \mathbb{R}$ e retorna a tabela dos melhores colchetes,

<!--en:29325f5a-->
A equação de otimalidade afirma que $V^* = \mathcal{T}V^*$: a função valor ótima é um *ponto fixo* de $\mathcal{T}$. A maneira mais simples de procurar um ponto fixo é aplicar a transformação repetidas vezes. Comece de $V_0 = 0$ e faça varreduras

<!--en:86594dc2-->
isto é, $V_{k+1} = \mathcal{T}V_k$. Isso é a *iteração de valor* :cite:`BellmanDPBook`. Cada varredura executa um backup por par estado-ação e guarda o melhor valor por estado. No código, a varredura cabe em uma linha, pois `backup` calcula todos os colchetes de uma só vez. A função retorna todas as iteradas para que possamos observar a evolução dos valores:

<!--en:829ba9f6-->
As iteradas são mais do que degraus intermediários rumo a $V^*$. Cada uma responde a uma pergunta própria. Suponha que restem ao agente apenas $k$ passos para agir e que nada seja pago depois disso. Sem passos restantes, ele não pode coletar nada, o que corresponde a $V_0 = 0$. Com um passo restante, o melhor que ele pode fazer é obter a maior recompensa imediata esperada, $\mathcal{T}V_0$ e, por indução, $V_k = \mathcal{T}V_{k-1}$ é o melhor retorno esperado ao longo de $k$ passos. Trata-se da programação dinâmica de *horizonte finito*. Um problema que termina após $H$ passos é resolvido de trás para a frente a partir do fim: se $V_t$ denota o melhor retorno do passo $t$ em diante, então $V_H = 0$ — ou a recompensa terminal, caso exista — e $V_t = \mathcal{T}V_{t+1}$. Uma coisa muda em relação ao caso estacionário: o valor passa a depender tanto do instante de tempo quanto do estado, assim como a melhor ação — um desvio seguro que é ótimo no longo prazo pode não valer a pena quando restam poucos passos. A :numref:`sec_optimal_control` resolve seus problemas de controle nessa forma reversa.

<!--en:abc63e25-->
### Gelo Calmo

<!--en:e5fe5e44-->
O menor caso é o lago sem deslizes, no qual todo comando faz exatamente o que indica. A recompensa do objetivo é paga no movimento que entra no objetivo, portanto uma célula a um movimento do objetivo tem valor 1. Uma célula a dois movimentos de distância tem valor $\gamma$, pois seu melhor movimento alcança uma célula de valor 1 um passo depois. Em geral, uma célula cuja rota mais curta contornando os buracos leva $j$ movimentos tem valor $V^*(s) = \gamma^{j-1}$. A iteração de valor partindo de $V_0 = 0$ encontra esses valores um anel por vez. Após a varredura $k$, as células a até $k$ movimentos do objetivo têm valores não nulos, cada um já definitivo, e as demais continuam em zero. A :numref:`fig_rl_value_wavefront` mostra as seis primeiras varreduras.

<!--en:33a1636c-->
![Iteração de valor no FrozenLake calmo, cujos valores possuem forma fechada. A varredura $k$ alcança as células a até $k$ movimentos do objetivo, com o contorno laranja destacando as recém-alcançadas, e uma célula a $j$ movimentos do objetivo tem valor $\gamma^{j-1}$. A célula inicial está a seis movimentos de distância, de modo que sua estimativa permanece zero por cinco varreduras e passa a valer $\gamma^5 = 0.774$ da sexta em diante.](../img/mdl-rl-value-wavefront.svg)

<!--en:ba1678be-->
A célula a seguir executa dez varreduras no lago calmo, conta as células com valor não nulo após cada varredura e extrai a política gulosa `shortest` pela :eqref:`eq_optimal_policy`:

<!--en:93d99de8-->
A contagem cresce como 1, 3, 5, 7, 10, 11 e depois permanece em 11, o número de células congeladas além do objetivo. Após seis varreduras, todos os valores já são finais, e a célula inicial guarda $\gamma^5 = 0.774$. No gelo calmo, a iteração de valor é um algoritmo de caminho mais curto: os valores propagam-se de volta a partir do objetivo um movimento por varredura. Sua política gulosa `shortest` segue uma rota mais curta a partir de cada célula. Nas células 0 e 9, dois movimentos são igualmente curtos, e `argmax` escolhe o primeiro deles, *baixo*.

<!--en:899a5917-->
Os deslizes mudam um aspecto crucial. Um deslize pode levar o agente de volta à célula de onde veio ou deixá-lo no mesmo lugar, como na célula 14 acima, fazendo os valores realimentarem uns aos outros. Nenhum número finito de varreduras alcança então os valores exatos, e precisamos perguntar se a iteração converge, com que velocidade e quando parar.

<!--en:3888aabb-->
### Convergência via Contração

<!--en:d95e0fd2-->
As três respostas apoiam-se em uma única propriedade de $\mathcal{T}$: ele aproxima quaisquer duas tabelas. Medimos a distância entre tabelas na norma do supremo $\|V\|_\infty = \max_{s} |V(s)|$, a maior discrepância em qualquer estado.

<!--en:f6386d48-->
**Proposição (o operador de Bellman é uma $\gamma$-contração).** *Para quaisquer duas tabelas $V, V': \mathcal{S} \to \mathbb{R}$,*

<!--en:f9d4939d-->
**Demonstração.** Fixe $s$ e escreva $f(a)$ e $g(a)$ para os termos entre colchetes em $(\mathcal{T}V)(s)$ e $(\mathcal{T}V')(s)$. Para toda ação $a$, $|f(a) - g(a)| = \gamma\, |\sum_{s'} P(s' \mid s, a)(V(s') - V'(s'))| \leq \gamma \|V - V'\|_\infty$, pois as probabilidades são não negativas e somam um. A diferença entre dois máximos é limitada pela maior diferença entre suas entradas, $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$, de modo que $|(\mathcal{T}V)(s) - (\mathcal{T}V')(s)| \leq \gamma \|V - V'\|_\infty$ para todo $s$. $\blacksquare$

<!--en:ed92fe7f-->
Assim, uma varredura reduz a maior discrepância entre quaisquer duas tabelas por pelo menos o fator $\gamma$, sejam quais forem as tabelas. Aplicado a $V_k$ e a $V^*$, que $\mathcal{T}$ mantém fixo, isso diz que cada varredura reduz o erro da iteração de valor por pelo menos $\gamma$. A :numref:`fig_rl_contraction` ilustra esse comportamento em um MDP com dois estados, no qual uma tabela é um ponto no plano.

<!--en:c2e0ea41-->
![A iteração de valor converge porque o operador de Bellman $\mathcal T$ é uma contração na norma do supremo. O MDP tem dois estados; em cada um o agente pode permanecer ou trocar, permanecer em $s_1$ paga 1, qualquer outra escolha paga 0 e $\gamma = 0.8$, de modo que $V^* = (5, 4)$. Os quadrados são as bolas na norma do supremo de raio $\gamma^k r_0$ em torno de $V^*$, em que $r_0 = \|V_0 - V^*\|_\infty = 7$ para a partida $V_0 = (-2, 3)$, e a varredura $k$ cai dentro do $k$-ésimo quadrado.](../img/mdl-rl-contraction.svg)

<!--en:b0df4595-->
Seguem-se quatro consequências. A primeira é que o ponto fixo é único. Se $V$ e $V'$ são ambos pontos fixos, então $\|V - V'\|_\infty = \|\mathcal{T}V - \mathcal{T}V'\|_\infty \leq \gamma \|V - V'\|_\infty$, o que para $\gamma < 1$ força $V = V'$. Portanto, $V^*$ é a única solução da equação de otimalidade.

<!--en:2f50204d-->
A segunda é que a iteração de valor converge a partir de qualquer ponto inicial a uma taxa geométrica. Escreva $e_k = \|V_k - V^*\|_\infty$ para o erro após $k$ varreduras. Então

<!--en:e906e8b6-->
de modo que o erro cai abaixo de $10^{-6}$ após no máximo $\log(e_0/10^{-6})/\log(1/\gamma)$ varreduras. Para $\gamma$ próximo de um, o denominador vale aproximadamente $1-\gamma$, e o número de varreduras cresce proporcionalmente ao horizonte efetivo $1/(1-\gamma)$ da :numref:`sec_mdp`.

<!--en:e78824b7-->
A terceira é que as próprias iteradas certificam sua precisão. O erro $e_k$ não pode ser observado diretamente, pois $V^*$ é justamente o que estamos calculando, mas a variação entre iteradas consecutivas pode ser observada e limita o erro (o exercício :exref:`ex_value-iter-certificate` deduz essa cota):

<!--en:a77270fc-->
O lado direito depende apenas das duas últimas iteradas, de modo que a iteração de valor pode parar assim que essa cota cair abaixo da tolerância desejada.

<!--en:a8709a0c-->
A quarta diz respeito às políticas. Substituir o máximo em $\mathcal{T}$ pela média sob uma política fixa $\pi$ define o operador $\mathcal{T}^\pi$, que leva uma tabela $V$ ao lado direito da :eqref:`eq_dynamic_programming_val` com $V$ no lugar de $V^\pi$. A demonstração acima, com uma média no lugar do máximo, mostra que $\mathcal{T}^\pi$ também é uma $\gamma$-contração, de modo que $V^\pi$ é seu único ponto fixo :cite:`Puterman.1994,Bertsekas.2025`. Agora seja $\pi$ gulosa em relação a $V^*$, como na :eqref:`eq_optimal_policy`. Então $\mathcal{T}^\pi V^* = \mathcal{T}V^* = V^*$; logo, $V^*$ é o ponto fixo de $\mathcal{T}^\pi$, que é $V^\pi$. Toda política gulosa em relação a $V^*$ é, portanto, ótima, qualquer que seja a forma de desempatar ações maximizadoras, e extrair uma política com `argmax` é seguro.

<!--en:4185711a-->
Todas as quatro consequências exigem $\gamma < 1$. Em $\gamma = 1$, a demonstração mostra apenas que $\mathcal{T}$ não aumenta distâncias, e tanto a unicidade quanto a convergência podem falhar (exercício :exref:`ex_value-iter-undiscounted-lake`). A política sempre-*cima* da :numref:`sec_mdp`, que nunca encerra seu episódio, ilustra como: com recompensa de $0.05$ por passo, seus valores não descontados cresceriam $0.05$ a cada varredura e jamais convergiriam. Problemas nos quais toda política encerra seus episódios com probabilidade um — chamados de problemas de caminho mais curto estocástico — preservam solução única em $\gamma = 1$ uma vez fixados em zero os valores dos estados terminais :cite:`Bertsekas.2025`.

<!--en:d729abbf-->
### Gelo Escorregadio

<!--en:71d82027-->
Executamos agora a iteração de valor no lago escorregadio. Após 1000 varreduras, a garantia $\gamma^{1000} e_0$ está abaixo de $10^{-22}$, por isso tomamos a última iterada como $V^*$ e extraímos sua política gulosa $\pi^*$ pela :eqref:`eq_optimal_policy`. A célula verifica a equação da célula 14 com os valores calculados, imprime os valores de ação $Q^*(9, \cdot)$ referentes à pergunta da célula 9 e desenha os valores e comandos gulosos de ambos os lagos:

<!--en:054e5584-->
A equação da célula 14 é satisfeita com $V^*(13) = 0.509$: $\tfrac13 + 0.95\,(0.509 + 0.724)/3 = 0.724$, o mesmo número nos dois lados. A pergunta da célula 9 recebe sua resposta. Comandar *baixo* vale $0.375$, contra $0.289$ para *direita*, o melhor entre os comandos que arriscam cair no buraco: a segurança de *baixo* compensa os deslizes laterais. Em comparação com o gelo calmo, os deslizes reduzem todos os valores. A célula inicial cai de $0.774$ para $0.180$, e até a célula 14, ao lado do objetivo, vale $0.724$ em vez de $1$. Os comandos também mudam. Em quatro células, a política ótima no gelo escorregadio aponta para longe do objetivo e, em várias outras, contra uma parede; a :numref:`subsec_vi_slippery_ice` explica cada uma delas.

<!--en:4ca16f33-->
Quão rápido convergiram as varreduras? A célula a seguir traça o erro $e_k$ das primeiras 170 varreduras contra a garantia $\gamma^k e_0$, com a tolerância $10^{-6}$ indicada por uma linha tracejada, e verifica que a garantia nunca é violada:

<!--en:12791b6b-->
Em escala logarítmica, um decaimento geométrico aparece como uma reta. A garantia cai pelo fator $\gamma = 0.95$ a cada varredura; partindo de $e_0 = V^*(14) = 0.724$, ela atinge $10^{-6}$ na varredura 264. O erro medido cai mais depressa, por cerca de $0.92$ por varredura, e cruza a linha tracejada na varredura 158. A garantia vale para qualquer MDP com esse desconto, de modo que nem o número de células nem sua distância até o objetivo entram nela (o exercício :exref:`ex_value-iter-contraction-rate` explica a taxa mais rápida).

<!--en:e030a58e-->
### Regras de Parada

<!--en:edde3ee9-->
Uma implementação não pode observar o erro verdadeiro, já que desconhece $V^*$. Ela precisa parar com base em algo observável. A célula compara duas regras observáveis com o valor exato: parar quando a variação entre varreduras $\|V_k - V_{k-1}\|_\infty$ cair abaixo de $10^{-6}$, ou quando o certificado da :eqref:`eq_vi_certificate` cair abaixo desse valor:

<!--en:9d227453-->
A regra baseada na variação bruta para na varredura 128. Nesse ponto, o erro verdadeiro ainda é $1.1 \times 10^{-5}$, mais de onze vezes a tolerância, e nada do que essa regra enxerga revela isso. O certificado para na varredura 164, seis varreduras depois de o erro verdadeiro ter caído pela primeira vez abaixo de $10^{-6}$ na varredura 158. Ele é conservador, mas apenas ligeiramente.

<!--en:e0aeac20-->
## Avaliação de Política e Iteração de Política

<!--en:d91f88e6-->
A iteração de valor melhora a política implicitamente, a cada varredura. Uma segunda família de métodos separa as duas tarefas: medir quão boa é uma dada política e, em seguida, melhorá-la. Medir também é útil por si só, pois pontua qualquer política, inclusive aquelas que não otimizamos.

<!--en:fd6fea82-->
### Avaliação de Política

<!--en:7e44746e-->
Substitua o máximo na varredura pela própria média da política, isto é, aplique $\mathcal{T}^\pi$ em vez de $\mathcal{T}$:

<!--en:43139aca-->
Isso é a *avaliação de política*. Ela converge para $V^\pi$ a partir de qualquer ponto inicial porque $\mathcal{T}^\pi$ é uma $\gamma$-contração. O código é a varredura da iteração de valor com o máximo substituído pela média sob `pi[s, a]`; aplicamo-lo à política uniformemente aleatória:

<!--en:93bafc7f-->
A política uniformemente aleatória tem valor inicial $0.0078$, cerca de quatro por cento do ótimo $0.180$: um caminhante que escolhe seus comandos ao acaso raramente alcança o objetivo e, quando o faz, chega tarde.

<!--en:5f82ae4d-->
Sem o máximo, as equações são lineares, e uma tabela admite solução direta. Escreva $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ para o kernel sob $\pi$ — a probabilidade de ir de $s$ para $s'$ em um passo quando a ação é sorteada de $\pi$ — e $r_\pi(s) = \sum_a \pi(a \mid s) r(s, a)$ para sua recompensa esperada. Então a :eqref:`eq_dynamic_programming_val` escreve-se $V^\pi = r_\pi + \gamma P_\pi V^\pi$, cuja solução é

<!--en:df83b985-->
A matriz $I - \gamma P_\pi$ é invertível para $\gamma < 1$, pois $\gamma P_\pi$ encolhe todo vetor na norma do supremo; o exercício :exref:`ex_value-iter-linear-system` interpreta sua inversa como contagens descontadas de visitas. Para uma tabela, uma única resolução linear fornece $V^\pi$ de forma exata. As varreduras realizam o mesmo trabalho uma contração por vez e constituem a forma que se estende a problemas grandes demais para resolução direta. Adicionamos essa resolução a `TabularMDP`:

<!--en:f181f6ec-->
Ambos os métodos fornecem $0.0078$. O `einsum` forma $P_\pi$ tirando a média das linhas do kernel sobre as ações com as probabilidades da política. A resolução linear exige $\gamma < 1$ nesses arrays: `from_gym` armazena cada estado terminal como um estado cujas ações levam de volta a ele mesmo, de modo que em $\gamma = 1$ a matriz $I - P_\pi$ possui uma linha nula ali e é singular. Grandezas em $\gamma = 1$, como probabilidades de alcançar o objetivo, usam portanto as varreduras.

<!--en:5f4d239c-->
### Iteração de Política e Iteração de Política Generalizada

<!--en:fa649ff4-->
A avaliação e o passo guloso juntos sugerem um algoritmo diferente, devido a :citet:`Howard.1960`: avalie exatamente a política atual, aja de forma gulosa em relação aos seus valores e repita. O passo guloso baseia-se na desigualdade $\max_a Q^\pi(s, a) \geq V^\pi(s)$ do início da seção, aplicada em todos os estados simultaneamente.

<!--en:3de83b04-->
**Proposição (melhoria de política).** *Seja $\pi$ uma política qualquer e seja $\pi'$ gulosa em relação a $V^\pi$, isto é, $\pi'(s) = \mathrm{argmax}_a \big[ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^\pi(s') \big]$. Então $V^{\pi'}(s) \geq V^\pi(s)$ em todos os estados e, se a igualdade valer em toda parte, ambas as políticas são ótimas.*

<!--en:9f69dd47-->
**Demonstração.** A escolha gulosa afirma que um passo de $\pi'$ seguido pelos valores de $\pi$ é pelo menos tão bom quanto um passo de $\pi$: $\mathcal{T}^{\pi'} V^\pi = \mathcal{T} V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$. O operador $\mathcal{T}^{\pi'}$ é monótono, já que seus coeficientes são probabilidades: $V \leq U$ em todos os estados implica $\mathcal{T}^{\pi'} V \leq \mathcal{T}^{\pi'} U$. Aplicando-o repetidamente, obtemos $V^\pi \leq \mathcal{T}^{\pi'} V^\pi \leq (\mathcal{T}^{\pi'})^2 V^\pi \leq \cdots$, e a sequência converge para o único ponto fixo de $\mathcal{T}^{\pi'}$, que é $V^{\pi'}$. Se $V^{\pi'} = V^\pi$, a primeira linha reduz-se a $\mathcal{T}V^\pi = V^\pi$, de modo que $V^\pi$ resolve a equação de otimalidade; como sua única solução é $V^*$, segue que $\pi$ é ótima. $\blacksquare$

<!--en:a225ecce-->
Cada rodada da *iteração de política*, portanto, ou eleva o valor em algum estado ou mantém todos os valores inalterados — e, no segundo caso, a política já é ótima. Como os valores nunca diminuem, nenhuma política se repete antes de o ótimo ser alcançado, e um MDP finito possui apenas um número finito de políticas determinísticas: a iteração de política termina após um número finito de rodadas :cite:`Puterman.1994`. O teste de parada é a condição de igualdade da proposição: que o passo guloso não ganhe nada em nenhum estado. Testar, em vez disso, se a política gulosa parou de mudar pode falhar quando há empates, como ocorre no lago escorregadio: na célula 6, *esquerda* e *direita* têm o mesmo valor de ação, e erros de arredondamento podem fazer `argmax` alternar entre elas de uma rodada para a seguinte. O laço abaixo parte da política uniforme, avalia cada política com `policy_value` e para quando nenhuma ação supera o valor atual por mais do que o erro de arredondamento:

<!--en:8f359bfc-->
A asserção verifica que a iteração de política e a iteração de valor concordam em $V^*$ até doze casas decimais. A próxima célula contabiliza o trabalho realizado por cada uma. Um backup é uma avaliação do colchete para um par estado-ação, de modo que uma varredura da iteração de valor custa $|\mathcal{S}||\mathcal{A}| = 64$ backups:

<!--en:67311b3f-->
A iteração de política precisou de duas resoluções exatas. A política gulosa associada aos valores da política uniforme já é $\pi^*$, e a segunda rodada apenas confirma que o passo guloso não traz ganho. A iteração de valor precisou de 10 496 backups para certificar seus valores, mas sua política gulosa já era $\pi^*$ após 14 varreduras, ou 896 backups. Uma política depende apenas de qual valor de ação é o maior, podendo estabilizar-se muito antes dos próprios valores. Cada rodada da iteração de política resolve um sistema linear com 16 incógnitas, o que é barato aqui; com muitos estados, o custo cúbico da resolução linear é o que torna as varreduras preferíveis (o exercício :exref:`ex_value-iter-backup-budgets` compara os custos).

<!--en:ea16b9c7-->
Avaliação e melhoria não precisam alternar-se em fases completas. *Iteração de política generalizada* é o nome dado a qualquer esquema que intercale passos que aproximam os valores de $V^\pi$ com passos que aproximam a política da política gulosa :cite:`Sutton.Barto.2018`. A iteração de política conclui cada avaliação antes de melhorar; a iteração de valor melhora após uma única varredura de avaliação. Métodos que aprendem a partir da experiência dão passos menores e mais ruidosos desses mesmos dois tipos, calculados com transições amostradas em vez do modelo. A :numref:`fig_rl_gpi` ilustra quatro esquemas desse tipo.

<!--en:e2226811-->
![Iteração de política generalizada. A linha $V = V^\pi$ reúne as estimativas de valor exatas para sua política, a curva $\pi = \mathrm{greedy}(V)$ reúne as políticas gulosas em relação à sua estimativa, e ambas se cumprem simultaneamente apenas em $(V^*, \pi^*)$. Partindo do mesmo ponto, a iteração de política avalia até tocar a primeira linha antes de cada melhoria, a iteração de valor dá uma única varredura em direção a ela, backups amostrados dão passos curtos e ruidosos, e métodos que atualizam conjuntamente uma política e sua estimativa de valor movem ambas as coordenadas um pouco de cada vez. Os eixos representam os espaços de funções valor e de políticas; o desenho é esquemático.](../img/mdl-rl-gpi.svg)

<!--en:a819bbae-->
## A Política Ótima no Gelo Escorregadio

<!--en:770c4729-->
Os valores indicam que $\pi^*$ é a melhor política. Quão melhor ela é do que a alternativa óbvia — o caminho mais curto do gelo calmo — e por que ela aponta para longe do objetivo em quatro células? Respondemos a ambas as perguntas de forma exata pelo modelo e conferimos as respostas por simulação.

<!--en:2662cbd9-->
### Avaliação de Monte Carlo

<!--en:ea5e5cd0-->
Uma verificação que não usa o modelo executa a política no simulador e tira a média dos retornos. Para isso, representamos uma política como uma função `policy(obs, rng)` que leva uma observação a uma ação, sorteando do gerador aleatório `rng` caso a política seja estocástica. A função `evaluate` retorna o retorno descontado médio ao longo de um número de episódios:

<!--en:0f52be98-->
A variável `discount` armazena $\gamma^t$ para o passo atual, e um episódio termina tanto em `terminated` quanto em `truncated`. Com o padrão $\gamma = 1$ e a recompensa única do lago ao entrar no objetivo, o retorno médio coincide com a fração de episódios que alcançam o objetivo dentro do limite de 100 passos do simulador.

<!--en:501fa7cd-->
### Taxas de Sucesso

<!--en:c182f26c-->
A mesma probabilidade pode ser calculada a partir do modelo. Em $\gamma = 1$, $k$ varreduras da avaliação de política partindo de $V_0 = 0$ somam as recompensas esperadas dos primeiros $k$ passos. A única recompensa é a de entrar no objetivo, de modo que a $k$-ésima iterada em $s_0$ é a probabilidade de alcançar o objetivo em até $k$ passos, e $k = 100$ corresponde ao limite do simulador. Construímos o modelo com $\gamma = 1$ como `lake1` e calculamos a probabilidade para $\pi^*$, para `shortest` e para a política uniforme, cada qual acompanhada de uma estimativa de Monte Carlo com 2000 episódios:

<!--en:ccede963-->
A política ótima alcança o objetivo em até 100 passos com probabilidade $0.730$, a política do caminho mais curto com probabilidade $0.045$ — cerca de dezesseis vezes menos — e o caminhante aleatório com probabilidade $0.014$. Cada estimativa de Monte Carlo difere de seu valor exato por não mais do que o ruído amostral explica: o erro padrão de 2000 episódios é de cerca de um ponto percentual em $0.73$ e de um quarto de ponto em $0.014$. O limite de tempo custa um pouco a $\pi^*$, pois seus comandos cautelosos geram episódios longos, e alguns que alcançariam o objetivo após mais de 100 passos são interrompidos.

<!--en:95e449f1-->
### Comandos Que Se Afastam do Objetivo

<!--en:4a7bea43-->
Por que o caminho mais curto falha de modo tão drástico? Examinamos cada uma das onze células congeladas onde o agente atua e fazemos duas perguntas: para onde aponta o comando de $\pi^*$ e qual é a probabilidade de o comando de cada política levar o agente para um buraco no próximo passo. A direção é lida a partir dos valores no gelo calmo: um comando aproxima-se do objetivo se seu sucessor no gelo calmo tem valor maior em `V_calm`, aponta para uma parede se o sucessor é a própria célula e afasta-se do objetivo caso contrário; entrar em um buraco ou no objetivo conta como afastar-se, já que ambos têm valor zero no gelo calmo. O array `risk[s, a]` guarda a probabilidade de cair em um buraco em um passo, $\sum_{s' \textrm{ a hole}} P(s' \mid s, a)$:

<!--en:af0e6889-->
A política ótima move-se na direção do objetivo em apenas duas células, 9 e 13. Em cinco células — 0, 1, 3, 4 e 14 —, ela comanda contra uma parede. Um comando assim converte o movimento pretendido em permanecer parado e deixa os dois deslizes como os movimentos que efetivamente ocorrem. Na célula 4, por exemplo, *esquerda* faz o agente deslizar para cima ou para baixo ao longo da parede e nunca para a direita rumo ao buraco na célula 5. Na célula 14, tanto *baixo* quanto *direita* alcançam o objetivo uma vez em três e permanecem na célula 14 uma vez em três. O terceiro desfecho é a célula 13 para *baixo* e a célula 10 para *direita*, sendo que a célula 10 vale menos (0.40 contra 0.51 na grade acima).

<!--en:bfcc6397-->
Em quatro células — 2, 6, 8 e 10 —, a política ótima aponta para longe do objetivo. Nas células 8 e 10, os comandos que vão na direção do objetivo podem cair em um buraco: 12 abaixo da célula 8 e 11 ao lado da célula 10; *cima* em 8 e *esquerda* em 10 não correm esse risco, e *esquerda* em 10 ainda desliza o agente para baixo até a célula 14 uma vez em três. Na célula 6, todo comando arrisca um buraco, já que há buracos dos dois lados. *Esquerda* e *direita* arriscam um terço, *cima* e *baixo* dois terços, e $\pi^*$ escolhe um dos dois comandos menos arriscados, que empatam; `argmax` seleciona *esquerda*, enquanto *direita* apontaria para o objetivo. Ela comanda o movimento em direção ao buraco 5, que ocorre uma vez em três, porque ambos os seus deslizes caem em células seguras, ao passo que ambos os deslizes de *cima* e *baixo* caem em buracos. Na célula 2, nenhum comando arrisca cair em buraco, e *esquerda* vence porque impede o agente de escorregar para o canto na célula 3, a célula menos valiosa da linha superior, da qual toda rota precisa voltar passando pela célula 2.

<!--en:3f49937f-->
Ao longo de todas as onze células, o risco do comando ótimo é o menor disponível, sendo igual a zero em toda parte exceto na célula 6. A política do caminho mais curto assume risco de um terço nas células 1, 3, 4, 8 e 10, e de dois terços na célula 6. Esses riscos de um passo ainda não dizem onde os episódios terminam, pois isso também depende da frequência com que cada célula é visitada. Para uma política determinística $\pi$, seja $P_\pi$ o kernel sob $\pi$ com as linhas dos estados terminais zeradas, para que o processo pare ali. Ambas as políticas estudadas aqui encerram todo episódio com probabilidade um; logo, $I - P_\pi$ é invertível, e os números esperados de visitas aos estados, partindo de $s_0 = 0$, formam a linha de $(I - P_\pi)^{-1}$ pertencente a $s_0$, obtida pela função `falls` resolvendo o sistema transposto. Multiplicar as visitas pelo risco de buraco do comando em cada célula fornece a probabilidade de o episódio terminar em um buraco a partir daquela célula:

<!--en:daf624df-->
Sem limite de tempo, a política ótima cai em um buraco com probabilidade $0.22$, integralmente na célula 6, e alcança o objetivo nos outros $78$ por cento dos episódios; o limite de 100 passos reduz esse número para os $0.730$ vistos acima. A política do caminho mais curto cai em $96$ por cento de seus episódios. Cerca de um terço das quedas parte da célula 4, que está em sua rota, e outro terço parte da célula 1, que sequer pertence à rota. O primeiro comando, *baixo* na célula 0, desliza o agente para a direita até a célula 1 uma vez em três e, ali, `shortest` comanda *direita*, que escorrega para baixo no buraco da célula 5 uma vez em três. O restante das quedas parte das células 8, 6, 3 e 10. O caminho mais curto falha menos em sua própria rota do que nas células para onde os deslizes o desviam, enquanto a política ótima evita os buracos em todas as células onde algum comando permite fazê-lo.

<!--en:4075de2a-->
## Moldagem de Recompensa e a Política Ótima

<!--en:40c0ad6b-->
A :numref:`sec_mdp` propôs ajudar um aprendiz no lago de recompensas esparsas com um bônus de $0.3$ para cada movimento que se aproxime do objetivo na distância de Manhattan $\ell(s)$, e mostrou com aritmética no gelo calmo que esse bônus recompensa andar em círculos. Com a iteração de valor e a avaliação exata de política, podemos agora calcular o que esse bônus faz com a melhor política no gelo escorregadio e provar que a forma baseada em potencial proposta lá mantém a melhor política inalterada.

<!--en:a93e1c84-->
### Um Bônus de Aproximação

<!--en:06be0f27-->
Em média sobre o próximo estado, o bônus acrescenta $0.3$ vezes a probabilidade de aproximar-se do objetivo à recompensa esperada:

<!--en:114450e4-->
A célula constrói essa recompensa para bônus de $0.3$, $0.1$ e $0$, encontra a política ótima de cada MDP moldado por iteração de valor e avalia essa política sob a recompensa original usando `policy_value`. A linha com bônus $0$ corresponde ao problema original:

<!--en:f8689aee-->
Com bônus de $0.3$, a política ótima moldada comanda *esquerda* na célula 14, o que leva às células 13, 10 ou 14 e nunca ao objetivo. Sob a recompensa moldada, seu valor inicial é $2.15$, muito acima dos $0.180$ do ótimo original; sob a recompensa original, seu valor é zero, pois ela jamais alcança o objetivo. Os valores moldados revelam o motivo. A célula 13 vale mais do que a célula 14 sob a recompensa moldada, $1.71$ contra $1.52$, porque ir de 13 em direção a 14 coleta o bônus e, a partir de 14, o agente sempre pode retornar a 13 para coletá-lo novamente. Esse é o ciclo da :numref:`sec_mdp` agora com valores explícitos: oscilar entre as células 13 e 14 rende o bônus a cada volta, valendo mais do que a recompensa e o bônus recebidos uma única vez ao entrar no objetivo. Com bônus de $0.1$, o ciclo vale menos do que o objetivo, e a política ótima moldada volta a alcançá-lo, mas seu valor verdadeiro é $0.115$ em vez de $0.180$, sendo portanto uma política diferente e pior. Um bônus plausível altera completamente a política ótima, e um bônus menor ainda a altera.

<!--en:dc46e414-->
### Moldagem Baseada em Potencial

<!--en:ef661e97-->
O bônus proposto em alternativa pela :numref:`sec_mdp` é uma diferença de potenciais,

<!--en:51bb53d5-->
para uma função limitada $\Phi$ definida nos estados. Ao longo de um ciclo, seus termos cancelam-se a menos do desconto, e a proposição a seguir mostra que ele desloca o valor de todas as políticas pela mesma quantia.

<!--en:9c803deb-->
**Proposição (moldagem baseada em potencial).** *Seja $0 \leq \gamma < 1$, sejam absorventes os estados terminais, como em `TabularMDP`, e sejam $\tilde V^\pi$ e $\tilde Q^\pi$ os valores sob a recompensa moldada. Então, para toda política $\pi$, estado $s$ e ação $a$,*

<!--en:ae21837e-->
*Em particular, $\tilde V^* = V^* - \Phi$ e $\tilde Q^*(s, a) = Q^*(s, a) - \Phi(s)$, e o MDP moldado e o original possuem as mesmas políticas ótimas* :cite:`Ng.Harada.Russell.1999`.

<!--en:7e381f09-->
**Demonstração.** Ao longo de qualquer trajetória, os termos de moldagem dos primeiros $T$ passos formam uma soma telescópica:

<!--en:8144ab1b-->
Quando $T \to \infty$, o primeiro termo anula-se, pois $\Phi$ é limitada e $\gamma < 1$. O retorno moldado de toda trajetória é, portanto, seu retorno original menos $\Phi(s_0)$. Tomar esperanças sob $\pi$ a partir de $s$ fornece a primeira identidade, e a partir de $(s, a)$ fornece a segunda. Em cada estado, o deslocamento $\Phi(s)$ é o mesmo para toda política e toda ação, de modo que a ordenação das políticas e as ações maximizadoras de $Q^*(s, \cdot)$ permanecem inalteradas. $\blacksquare$

<!--en:7ac37a39-->
Assim, um potencial altera todos os valores, mas todas as políticas sentem essa mudança igualmente, e a comparação entre políticas — que é tudo o que a otimização utiliza — permanece a mesma. O exercício :exref:`ex_mdp-reward-design-its-failure`c verifica $\tilde V^* = V^* - \Phi$ no lago. :citet:`Ng.Harada.Russell.1999` também demonstraram uma recíproca: se um termo adicionado $F(s, a, s')$ não for uma diferença de potenciais, existem um kernel e uma recompensa sobre os mesmos estados e ações para os quais nenhuma política ótima do MDP moldado é ótima para o MDP original. O bônus de aproximação é um termo desse tipo, e o lago escorregadio é um exemplo de tal MDP.

<!--en:1bda9a3a-->
Se um potencial não pode alterar a política ótima, por que usar um? Para o planejamento exato não há razão alguma, já que a iteração de valor encontra a mesma política com ou sem ele. A utilidade aparece para um aprendiz que observa apenas transições amostradas. Um potencial que cresce na direção do objetivo, como $\Phi = -0.3\,\ell$, espalha a recompensa do objetivo ao longo da rota, de modo que o aprendiz recebe um sinal em cada movimento em vez de apenas no último.

<!--en:9d3d887d-->
A demonstração usou uma propriedade de `TabularMDP`: seus estados terminais são absorventes, portanto as trajetórias continuam indefinidamente e o termo $\gamma^T \Phi(s_T)$ desaparece no limite. Já um simulador para no primeiro estado terminal. Se isso ocorre após $T$ passos, o retorno moldado do episódio é seu retorno original somado a $\gamma^T \Phi(s_T) - \Phi(s_0)$. O termo $\gamma^T \Phi(s_T)$ depende de em qual estado terminal o episódio termina e em que instante, podendo assim alterar qual política é melhor, a menos que $\Phi$ valha zero em todos os estados terminais. Essa é a condição que a :numref:`sec_mdp` enunciou em palavras. O potencial $\Phi = -0.3\,\ell$ vale zero no objetivo, mas é negativo nos buracos. Em um simulador, ele penalizaria o agente por cair em um buraco — mais por uma queda precoce do que por uma tardia —, introduzindo uma penalidade que a tarefa original não contém.

<!--en:9ca2e4b1-->
Tudo nesta seção leu a tabela $P$: cada backup tirou a média sobre os próximos estados usando suas probabilidades exatas. Já sabemos calcular o valor de cada estado e de cada comando de um MDP finito conhecido, encontrar uma política ótima com certificado e verificar o que uma mudança na recompensa provoca nela. Um agente de aprendizado raramente recebe a tabela pronta. Ele observa uma transição por vez, aquela produzida por sua própria ação. A :numref:`sec_qlearning` pergunta se valores e uma política ótima podem ser aprendidos apenas a partir dessas amostras.

<!--en:30ac03ff-->
## Resumo

<!--en:a4f5ad35-->
A programação dinâmica calcula a melhor política de um MDP conhecido a partir dos valores de seus estados. O valor $V^\pi(s)$ é o retorno descontado esperado a partir de $s$ sob $\pi$, e as equações de Bellman acoplam cada valor aos de seus sucessores: por uma média sobre ações para uma política fixa e por um máximo para a política ótima. Para $\gamma < 1$, o operador de Bellman $\mathcal{T}$ é uma $\gamma$-contração, de modo que a iteração de valor converge geometricamente para o único $V^*$ a partir de qualquer início e a variação entre varreduras certifica seu erro; a iteração de política alterna a avaliação exata — uma resolução linear — com uma melhoria gulosa. No lago escorregadio, a política ótima alcança o objetivo cerca de dezesseis vezes mais frequentemente do que o caminho mais curto, pois em cada célula escolhe o comando com menor risco de cair em um buraco, mesmo quando esse comando aponta para longe do objetivo. Um bônus pago por aproximar-se do objetivo pode mudar a política ótima, enquanto um bônus dado por uma diferença de potenciais não pode.

<!--en:2294243a-->
## Exercícios

<!--en:e3d5ef90-->
1. [code] **Avaliação de política como um sistema linear.** Pela
   :eqref:`eq_policy_value_solve`, $V^\pi = M_\pi r_\pi$ com
   $M_\pi = (I - \gamma P_\pi)^{-1}$.
    1. Mostre que $I - \gamma P_\pi$ é invertível para $0 \leq \gamma < 1$ e
       que $M_\pi = \sum_{t \geq 0} \gamma^t P_\pi^t$.
    1. Interprete o elemento $M_\pi(s, s')$ em termos das visitas a $s'$ feitas por um
       agente que começa em $s$ e segue $\pi$ no processo com término aleatório
       do problema :exref:`ex_mdp-discount-as-termination`b
       da :numref:`sec_mdp`. Conclua que toda linha de $M_\pi$ soma
       $1/(1-\gamma)$, de modo que $(1 - \gamma) M_\pi(s, \cdot)$ é uma
       distribuição sobre estados: a *distribuição descontada de visitação
       de estados* de $\pi$ a partir de $s$. Escreva $V^\pi(s)$ como $1/(1-\gamma)$
       vezes a esperança de $r_\pi$ sob essa distribuição.
    1. Calcule $M_\pi$ para a política `uniform` no lago escorregadio e verifique
       que $M_\pi r_\pi$ reproduz o valor inicial $0.0078$ impresso por
       `policy_evaluation`. Episódios dessa política duram menos de oito passos
       em média; ainda assim, a linha do estado inicial soma $20$. Onde se concentra o
       restante da massa?
   :exlabel:`ex_value-iter-linear-system`

<!--en:0ef2dd89-->
1. **Certificado de parada.** O certificado da :eqref:`eq_vi_certificate` limita
   o erro não observável $\|V_k - V^*\|_\infty$ pela variação observável
   $\|V_k - V_{k-1}\|_\infty$.
    1. Deduza-o a partir da proposição de contração da
       :numref:`subsec_vi_contraction` limitando a cauda
       $\sum_{j \geq k} \|V_{j+1} - V_j\|_\infty$ de uma soma telescópica. Quão
       pequena deve ser a variação entre varreduras para garantir um erro abaixo de uma
       tolerância dada?
    1. Deduza uma cota a priori que fixe o número de varreduras antes de a iteração
       de valor começar e use apenas $\gamma$, a tolerância e
       $\|V_1 - V_0\|_\infty$. Avalie-a no lago escorregadio com
       $V_0 = 0$ e tolerância de $10^{-6}$, e compare-a com as $164$
       varreduras de que o certificado precisou na iteração de valor da
       :numref:`subsec_vi_value_iteration` neste lago.
   :exlabel:`ex_value-iter-certificate`

<!--en:ee0d0cd3-->
1. **O lago sem desconto.** A proposição de contração da
   :numref:`subsec_vi_contraction` exige $\gamma < 1$; ainda assim, a iteração de valor no
   FrozenLake também converge em $\gamma = 1$. No FrozenLake, os buracos e o
   objetivo são estados absorventes com recompensa zero, e a única recompensa não nula,
   $1$, é coletada ao entrar no objetivo.
    1. Repita a demonstração da proposição com $\gamma = 1$. O que ela
       ainda demonstra? Em seguida, mostre que sempre que o operador $\mathcal{T}$ da
       :eqref:`eq_bellman_operator` possui um ponto fixo em $\gamma = 1$, ele possui
       infinitos pontos fixos.
    1. Mostre que a iteração de valor partindo de $V_0 = 0$ em $\gamma = 1$ produz uma
       sequência não decrescente $V_0 \leq V_1 \leq V_2 \leq \cdots$ limitada
       por um, de modo que converge. O que $V_k(s)$ mede?
    1. Construa um MDP de dois estados com uma única ação no qual $V_k$ cresce
       ilimitadamente em $\gamma = 1$. Qual propriedade do FrozenLake usada no
       item b falta nesse MDP?
   :exlabel:`ex_value-iter-undiscounted-lake`

<!--en:926237fa-->
1. [code] **Varreduras in-place.** ● `value_iteration` calcula todo $V_{k+1}$
   a partir de $V_k$. Uma varredura *in-place*, em vez disso, percorre os estados em uma ordem fixa
   e sobrescreve $V(s)$ imediatamente, de modo que os estados visitados mais adiante na mesma varredura
   já utilizam os novos valores.
    1. Mostre que uma varredura *in-place* é uma $\gamma$-contração na norma do supremo
       para qualquer ordenação dos estados, com o mesmo ponto fixo que
       $\mathcal{T}$ da :eqref:`eq_bellman_operator`. Conclua que o
       certificado da :eqref:`eq_vi_certificate` permanece válido para suas iteradas.
    1. Implemente a varredura *in-place* e conte quantas varreduras o certificado
       exige para atingir $10^{-6}$, com os estados em ordem crescente e em
       ordem decrescente, nos mapas escorregadio e calmo de $4 \times 4$ e
       $8 \times 8$. Compare as contagens com as de `value_iteration`.
    1. Por que a ordem importa muito mais no gelo calmo do que no gelo escorregadio?
       Explique as contagens no gelo calmo com base na :numref:`fig_rl_value_wavefront`.

    *Adaptado de Sutton e Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    2ª edição, Seções 4.1 e 4.5.*

<!--en:f9baee31-->
1. [code] **Taxa de contração medida.** ● Na
   :numref:`subsec_vi_value_iteration`, o erro da iteração de valor encolhe por
   um fator de cerca de $0.92$ por varredura, mais depressa do que o valor garantido
   $\gamma = 0.95$. Da varredura 14 em diante, a política
   gulosa de toda iterada já é `pi_star`.
    1. Mostre que, desse ponto em diante, o erro obedece à recursão linear
       $V_{k+1} - V^* = \gamma P_{\pi^*} (V_k - V^*)$, sendo $P_{\pi^*}$ o
       kernel sob $\pi^*$ da :eqref:`eq_policy_value_solve`, e que o
       erro vale zero nos buracos e no objetivo. Conclua que a taxa
       assintótica é o raio espectral $\rho$ de $\gamma P_{\pi^*}$ restrito aos
       estados não terminais, e calcule $\rho$.
    1. Calcule $\rho$ em $\gamma = 0.999$, usando a política ótima para esse
       desconto, e preveja o número de varreduras de que a iteração de valor precisa
       para atingir erro de $10^{-6}$. A garantia
       $\gamma^k \|V_0 - V^*\|_\infty$ exige mais de $13{,}000$ varreduras. Confira
       a previsão com `value_iteration`. Qual propriedade do FrozenLake torna
       $\rho$ menor do que $\gamma$?
    1. A regra $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ da
       :numref:`subsec_vi_value_iteration` para na varredura 128. Ali, o erro
       verdadeiro era $11.7$ vezes a variação entre varreduras, bem abaixo
       do fator $\gamma/(1-\gamma) = 19$ do certificado. Mostre que um erro
       que decai geometricamente com razão $\rho$ produz o fator
       $\rho/(1-\rho)$. Por que o certificado da :eqref:`eq_vi_certificate` não pode
       usar $\rho$ no lugar de $\gamma$?
   :exlabel:`ex_value-iter-contraction-rate`

<!--en:2c72df1b-->
1. [code] **Melhoria quantificada.** ● A proposição de melhoria de política da
   :numref:`subsec_vi_policy_iteration` afirma que um passo guloso não
   reduz o valor. A identidade a seguir, uma forma matricial do
   lema da diferença de desempenho :cite:`Kakade.Langford.2002`, mede esse
   ganho. Para uma política $\pi'$, seja $\mathcal{T}^{\pi'}$ o
   operador de avaliação de política da :eqref:`eq_policy_eval` para $\pi'$, e seja
   $M_{\pi'}$ a matriz do problema :exref:`ex_value-iter-linear-system`.
    1. Mostre que, para quaisquer duas políticas $\pi$ e $\pi'$,

       $$V^{\pi'} - V^\pi = M_{\pi'} \big( \mathcal{T}^{\pi'} V^\pi - V^\pi \big),$$

       e que
       $(\mathcal{T}^{\pi'} V^\pi - V^\pi)(s) = \sum_a \pi'(a \mid s)\, \big[ Q^\pi(s, a) - V^\pi(s) \big]$.
    1. Use a identidade para demonstrar novamente a proposição de melhoria de política. Mostre
       que a melhoria é estrita em todo estado $s$ com
       $Q^\pi(s, \pi'(s)) > V^\pi(s)$.
    1. Aplique a identidade com $\pi^*$ no papel de $\pi$ para mostrar que
       $V^{\pi'} \leq V^*$ para toda política estacionária $\pi'$, incluídas
       as estocásticas.
    1. Verifique a identidade numericamente no estado inicial para $\pi$ =
       `uniform` e $\pi' = \pi^*$.
   :exlabel:`ex_value-iter-improvement-quantified`

<!--en:bbfc3b9e-->
1. [code] **Moldagem baseada em potencial.** ● A proposição da
   :numref:`subsec_vi_shaping` vale para qualquer potencial quando os estados
   terminais são absorventes, como em `TabularMDP`, mas vale apenas para potenciais que
   se anulam nos estados terminais quando os episódios param ali, como no
   simulador.
    1. Some uma constante $c$ a cada elemento de `mdp.r`, incluídos os estados
       absorventes. Mostre que o retorno descontado de toda trajetória muda
       pela mesma quantia, e encontre essa quantia. Qual potencial constante
       $\Phi$ satisfaz $\gamma \Phi(s') - \Phi(s) = c$?
    1. Agora cobre a constante apenas enquanto o episódio estiver em andamento: some $c$ a
       $r(s, a)$ somente nos estados não terminais. Para
       $c \in \{-0.02, -0.01, 0.01, 0.05\}$, calcule a política ótima com
       `value_iteration` e informe sua ação no estado 0, seu valor sob
       a recompensa original com `mdp.policy_value` e sua probabilidade de
       alcançar o objetivo em até 100 passos, calculada como
       na :numref:`subsec_vi_slippery_ice`. Explique o efeito de cada sinal de
       $c$ usando o potencial constante e a condição terminal.
    1. Substitua o bônus de aproximação de `shaped` pelo potencial
       $\Phi(s) = -0.3\, \ell(s)$, em que $\ell$ é a distância de Manhattan
       `dist`, e tire a média da recompensa moldada sobre o próximo estado, o que resulta,
       em todo estado, em

        $$\tilde r(s, a) = r(s, a) + \sum_{s'} P(s' \mid s, a)\,[\gamma \Phi(s') - \Phi(s)].$$

       Verifique que os valores $\tilde V$ retornados por `value_iteration`
       satisfazem $\tilde V(s) = V^*(s) - \Phi(s)$ em todos os estados, e que a
       política ótima moldada tem o mesmo valor sob a recompensa original que
       `pi_star`; na célula 6, onde *esquerda* e *direita* empatam, as duas políticas
       podem diferir. Em seguida, remova o termo de moldagem nos estados terminais, como faria
       um simulador que para ali, e recalcule o valor da política
       ótima sob a recompensa original. Por fim, defina $\Phi$ como zero nos
       estados terminais e repita.

    *Adaptado de Sutton e Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Exercícios 3.15 e 3.16.*
   :exlabel:`ex_mdp-reward-design-its-failure`

<!--en:9a9f64f2-->
1. [extended] **Orçamentos de backups.** ●● A iteração de política na
   :numref:`subsec_vi_policy_iteration` precisou de apenas duas rodadas, cada uma com uma
   resolução linear exata, enquanto a iteração de valor precisou de 164 varreduras para certificar seus
   valores. Com muitos estados, uma resolução direta torna-se cara demais, e a avaliação passa a ser
   feita por varreduras. Meça o custo em *backups*: um backup avalia o
   colchete da :eqref:`eq_value_iteration` para um par estado-ação, de modo que uma
   varredura da iteração de valor custa $|\mathcal{S}||\mathcal{A}|$ backups e uma
   varredura de avaliação de uma política determinística custa $|\mathcal{S}|$.
   A *iteração de política modificada* :cite:`Puterman.1994` interpola entre
   os dois algoritmos. Ela parte de $U_0 = 0$. A rodada $k$ executa uma
   varredura de iteração de valor — que também produz a política gulosa $\pi_k$ de
   $U_k$ — seguida por $m$ varreduras da :eqref:`eq_policy_eval` para $\pi_k$ iniciadas
   a partir da tabela atual. Com o operador $\mathcal{T}^{\pi_k}$ da
   :eqref:`eq_policy_eval`, uma rodada escreve-se
   $U_{k+1} = (\mathcal{T}^{\pi_k})^{m+1} U_k$. Com $m = 0$ temos a iteração de
   valor e, quando $m \to \infty$, obtemos a iteração de política.
    1. Sejam $V_k = \mathcal{T}^k U_0$ as iteradas da iteração de valor. Mostre
       que $\mathcal{T} U_0 \geq U_0$ implica
       $V_k \leq U_k \leq U_{k+1} \leq V^*$ para todo $k$ e todo $m$, e
       verifique que a premissa é válida no FrozenLake. Conclua que, após o
       mesmo número de rodadas, a iteração de política modificada nunca está mais longe de
       $V^*$ do que a iteração de valor.
    1. Implemente a iteração de política modificada e trace o erro
       $\|U - V^*\|_\infty$ da tabela atual $U$ após cada varredura
       em função do número acumulado de backups para
       $m \in \{0, 1, 5, 20, 100\}$ nos mapas escorregadios de $4 \times 4$ e
       $8 \times 8$ em $\gamma = 0.95$.
    1. Explique o formato das curvas para $m$ grande. Por que o erro
       estaciona entre os passos gulosos?
    1. Repita o item b em $\gamma = 0.99$. Como evolui, quando $\gamma \to 1$, o valor de $m$ que atinge
       erro de $10^{-6}$ com o menor número de backups?
   :exlabel:`ex_value-iter-backup-budgets`

<!--en:ce0b2b04-->
[Discussões](https://d2l.discourse.group/t/36795)

<!--en:1b62fa42-->
Programação Dinâmica<br>**valores de estado e de ação · equações de esperança e de otimalidade de Bellman · contração e certificados · iteração de política · controle avesso a risco**

<!--en:555c188b-->
::: {.slide title="Por Que a Distância Local Falha no Gelo Escorregadio"}

<!--en:b0445376-->
[Motivação e Modelo Mental]{.kicker}

<!--en:8da6cdaa-->
No gelo calmo, seguir o caminho mais curto de 6 movimentos sempre alcança o objetivo; no gelo escorregadio, essa mesma política do caminho mais curto tem sucesso em apenas **$4.5\%$** dos episódios:

<!--en:bf686d10-->
- **Decisões acopladas em múltiplos estágios:** na célula 9, *direita* aproxima-se do objetivo no gelo calmo, mas no gelo escorregadio cai no buraco 5 uma vez em três.

<!--en:b83836a8-->
- **Segurança vs. atraso:** *baixo* nunca entra no buraco 5, mas desliza lateralmente para a célula 8 ou 10 duas vezes em três.

<!--en:322d3848-->
- **Ideia central de Bellman:** não podemos ordenar ações pela distância em um passo; precisamos pontuar cada célula pelo retorno futuro total ainda alcançável a partir dela.

<!--en:3bb12176-->
::: {.slide title="Funções Valor de Estado e Valor de Ação"}

<!--en:92fe9cf1-->
[Avaliando Estados e Comandos]{.kicker}

<!--en:3889dc13-->
- **Interpretação no FrozenLake:** $V^\pi(s)$ é a probabilidade de alcançar o objetivo a partir de $s$, ponderada por $\gamma^t$ para o passo de chegada $t$.

<!--en:cde3de2b-->
- **Valor de ação $Q^\pi(s, a)$:** compromete-se com a ação $a$ no passo $0$ e segue $\pi$ daí em diante, satisfazendo $V^\pi(s) = \sum_a \pi(a \mid s) Q^\pi(s, a)$.

<!--en:66b77e0a-->
::: {.slide title="Equações de Esperança de Bellman e Backup Tensorial"}

<!--en:34c79b0f-->
[Consulta Recursiva de Um Passo]{.kicker}

<!--en:ac872332-->
Dividir uma trajetória após seu primeiro passo e invocar a propriedade de Markov transforma a soma de horizonte infinito em um sistema linear acoplado entre estados vizinhos:

<!--en:2ce38032-->
- **O colchete de backup de um passo:** para qualquer vetor de valores $\mathbf{V} \in \mathbb{R}^{|\mathcal{S}|}$, a consulta entre colchetes para todos os pares $(s, a)$ resume-se a um único produto matriz–vetor:

<!--en:f651b358-->
::: {.slide title="As Equações de Otimalidade de Bellman"}

<!--en:dcdc949b-->
[Caracterizando o Jogo Ótimo]{.kicker}

<!--en:d7967fea-->
- **Otimalidade do valor de ação:** $Q^*(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) \max_{a'} Q^*(s', a')$.

<!--en:51cf7fc7-->
- **Extração baseada em modelo vs. livre de modelo:** extrair $\pi^*$ a partir de $V^*$ exige uma consulta com $P$ e $r$, ao passo que $\pi^*(s) = \mathrm{argmax}_a Q^*(s, a)$ não exige modelo.

<!--en:087c261e-->
::: {.slide title="Visualizando Backups de Bellman Exatos e Amostrados"}

<!--en:2f96d869-->
[Diagramas em Árvore de Backup]{.kicker}

<!--en:54c6716a-->
Toda equação de Bellman monta o valor em um nó raiz a partir dos valores um passo abaixo dele:

<!--en:d1e1c032-->
- **Esperança vs. otimalidade (a–c):** $V^\pi$ e $Q^\pi$ tiram a média sobre as ações da política $\pi(a \mid s)$, enquanto o operador de otimalidade substitui a média sobre ações por $\max_a$ (desenhado como um arco).

<!--en:60cb5163-->
- **Backup amostrado (d):** quando $P$ é desconhecida (§{sec_qlearning}), o aprendiz segue uma única transição realizada do ambiente (em azul) em vez de somar sobre $P(s' \mid s, a)$.

<!--en:664cb022-->
::: {.slide title="Iteração de Valor: Varrendo o Operador de Bellman"}

<!--en:19e495e0-->
[Iteração de Ponto Fixo]{.kicker}

<!--en:eb14323f-->
O **operador de otimalidade de Bellman** $\mathcal{T}$ leva qualquer tabela de valores $V$ à sua melhor consulta de um passo $(\mathcal{T}V)(s) = \max_a \big[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')\big]$:

<!--en:0712e503-->
- **Caracterização por ponto fixo:** a tabela de valores ótimos $V^*$ satisfaz $V^* = \mathcal{T}V^*$; a iteração de valor parte de $V_0 = \mathbf{0}$ e aplica $V_{k+1} = \mathcal{T}V_k$ repetidamente.

<!--en:aed428c2-->
::: {.slide title="Propagação em Frente de Onda no Gelo Calmo"}

<!--en:7293394c-->
[Limite Determinístico de Caminho Mais Curto]{.kicker}

<!--en:d537fd9b-->
Quando as transições são determinísticas, a iteração de valor propaga valores exatos de trás para a frente a partir do objetivo, um anel por varredura:

<!--en:a84e6853-->
- **Valores em forma fechada no gelo calmo:** uma célula cujo caminho mais curto ao redor dos buracos leva $j$ movimentos tem valor exato $V^*(s) = \gamma^{j-1}$.

<!--en:64155355-->
- **Término finito em 6 varreduras:** a varredura $k$ finaliza todas as células à distância $k$; a célula inicial ($j = 6$) permanece em $0$ por cinco varreduras e fixa-se em $\gamma^5 = 0.774$ na varredura 6.

<!--en:052ba08a-->
- **Por que deslizes exigem análise:** deslizes estocásticos criam ciclos (como $14 \leftrightarrow 13$), acoplando todos os estados ao longo de infinitas varreduras.

<!--en:d2d8b543-->
::: {.slide title="Contração do Operador de Bellman na Norma do Supremo"}

<!--en:d1b75494-->
[Por Que a Iteração de Valor Sempre Converge]{.kicker}

<!--en:67832d9a-->
Na norma do supremo $\|V\|_\infty = \max_s |V(s)|$, $\mathcal{T}$ encolhe a distância entre quaisquer duas tabelas de valores por pelo menos $\gamma$:

<!--en:9ad3ea62-->
- **Demonstração em duas desigualdades:** primeiro, tirar a média sobre $P(\cdot \mid s, a)$ não pode superar $\max_{s'} |V(s') - V'(s')|$; segundo, $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$.

<!--en:45740789-->
- **Bolas geométricas encaixadas:** partindo da distância $r_0 = \|V_0 - V^*\|_\infty$, a varredura $k$ cai dentro do quadrado na norma do supremo de raio $\gamma^k r_0$ em torno de $V^*$.

<!--en:792cbb83-->
::: {.slide title="Unicidade, Taxa de Convergência e Certificados"}

<!--en:52f43092-->
[Quatro Consequências da Contração]{.kicker}

<!--en:f7f52528-->
1. **Ponto fixo único:** $V = \mathcal{T}V$ e $V' = \mathcal{T}V'$ implicam $V = V' = V^*$.

<!--en:f403a5dc-->
2. **Decaimento geométrico:** o erro $e_k \leq \gamma^k e_0$ encolhe pelo fator $\gamma$ por varredura.

<!--en:c01a676b-->
3. **Certificado de parada observável:** limita a distância verdadeira usando iteradas consecutivas e o fator de horizonte $\gamma/(1-\gamma)$.

<!--en:e217d5e1-->
::: {.slide title="Valores e Políticas Ótimos no Gelo Calmo vs. Escorregadio" layout="tight"}

<!--en:7194fcf9-->
[Resolvendo o FrozenLake de Forma Exata]{.kicker}

<!--en:227b84e0-->
Executar a iteração de valor no FrozenLake escorregadio responde à pergunta da célula 9 e revela quão drasticamente deslizes estocásticos remodelam o comportamento ótimo:

<!--en:5a4d2891-->
- **A segurança vence na célula 9:** $Q^*(9, \textrm{down}) = 0.375$ supera $Q^*(9, \textrm{right}) = 0.289$; evitar o buraco 5 compensa deslizar para os lados duas vezes em três.

<!--en:bd399c64-->
- **Valores menores em toda parte:** os deslizes reduzem o valor inicial $V^*(s_0)$ de $0.774$ para $0.180$, e até a célula 14 adjacente ao objetivo cai de $1.000$ para $0.724$.

<!--en:91639a44-->
::: {.slide title="Convergência Empírica vs. Regras de Parada" layout="tight"}

<!--en:5293367e-->
[Certificando a Precisão]{.kicker}

<!--en:5ac981b8-->
Comparar a distância verdadeira $\|V_k - V^*\|_\infty$ contra a cota a priori $\gamma^k e_0$ e o certificado observável evidencia uma armadilha comum de parada:

<!--en:e568236a-->
- **Parar pela variação bruta é prematuro:** parar quando $\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ interrompe na varredura 128, onde o erro verdadeiro ainda é $1.1 \times 10^{-5}$ ($11\times$ acima da tolerância).

<!--en:e2bcfc15-->
- **Confiabilidade do certificado:** aguardar $\frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty \leq 10^{-6}$ interrompe na varredura 164, apenas 6 varreduras após o erro verdadeiro cruzar $10^{-6}$ na varredura 158.

<!--en:8e5a53e1-->
::: {.slide title="Avaliação de Política: Varreduras vs. Sistema Linear Direto" layout="tight"}

<!--en:5ceb004b-->
[Avaliando uma Política Fixa]{.kicker}

<!--en:7b898573-->
- **Sistema linear de Bellman:** sob uma política fixa $\pi$, $V^\pi = r_\pi + \gamma P_\pi V^\pi$ com $P_\pi(s' \mid s) = \sum_a \pi(a \mid s)P(s' \mid s, a)$.

<!--en:f74ed5d1-->
- **Resolução matricial exata:** para $\gamma < 1$, $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ fornece o valor inicial da política uniforme $V(s_0) = 0.0078$ em uma única resolução $O(|\mathcal{S}|^3)$.

<!--en:34bf1fdc-->
::: {.slide title="Avaliação de Política: Varreduras vs. Sistema Linear Direto (Código)" layout="tight"}

<!--en:5ceb004b-2-->
[Avaliando uma Política Fixa]{.kicker}

<!--en:1ef322e5-->
::: {.slide title="Melhoria de Política e Iteração de Política"}

<!--en:a68c6885-->
[Laço de Melhoria Monótona de Howard]{.kicker}

<!--en:b2d65eab-->
Agir de forma gulosa em relação a $V^\pi$ via $\pi'(s) = \mathrm{argmax}_a Q^\pi(s, a)$ garante melhoria monótona $V^{\pi'}(s) \geq V^\pi(s)$ em todos os estados:

<!--en:ffe9bd9d-->
- **Demonstração via monotonicidade:** a escolha gulosa assegura $\mathcal{T}^{\pi'}V^\pi = \mathcal{T}V^\pi \geq \mathcal{T}^\pi V^\pi = V^\pi$; aplicar repetidamente o operador monótono $\mathcal{T}^{\pi'}$ resulta em $V^\pi \leq (\mathcal{T}^{\pi'})^k V^\pi \to V^{\pi'}$.

<!--en:c9296845-->
- **Parada segura sob empates:** pare quando $\max_a Q^\pi(s, a) \leq V^\pi(s) + \varepsilon$ em todos os estados, em vez de verificar se os índices de `argmax` mudaram (o que pode ciclar em ações empatadas como na célula 6).

<!--en:089ab257-->
::: {.slide title="Iteração de Política Generalizada (GPI)"}

<!--en:e8a031aa-->
[Intercalando Avaliação e Melhoria]{.kicker}

<!--en:e8e7fa98-->
A iteração de política e a iteração de valor são dois extremos da **Iteração de Política Generalizada**, que alterna passos de avaliação de valor rumo a $V^\pi$ com passos de melhoria gulosa rumo a $\textrm{greedy}(V)$:

<!--en:2e221f6d-->
- **Iteração de política:** conclui a avaliação exata ($V = V^\pi$) antes de cada passo guloso; no FrozenLake, o primeiro passo guloso sobre os valores da política uniforme já produz $\pi^*$ (2 resoluções no total).

<!--en:e7b054f2-->
- **Iteração de valor:** executa uma única varredura de avaliação antes de melhorar; embora certificar $V^*$ leve 164 varreduras ($10{,}496$ backups), sua política gulosa já trava em $\pi^*$ na varredura 14 ($896$ backups).

<!--en:3966e81e-->
::: {.slide title="Ótimo Atento a Deslizes Supera o Caminho Mais Curto por 16 a 1"}

<!--en:f45c4686-->
[Taxas de Sucesso Exatas vs. Monte Carlo]{.kicker}

<!--en:96b69d9c-->
Avaliar políticas ao longo de 100 varreduras com $\gamma = 1$ fornece a probabilidade exata de alcançar o objetivo dentro do limite de 100 passos do Gymnasium, coincidindo com simulações de Monte Carlo de 2000 episódios:

<!--en:020fd65c-->
- **Diferença drástica de sobrevivência:** a política ótima atenta a deslizes $\pi^*$ alcança o objetivo em **$73.0\%$** dos episódios, contra **$4.5\%$** do caminho mais curto do gelo calmo e **$1.4\%$** do jogo aleatório.

<!--en:6efb5c1a-->
::: {.slide title="Por Que a Política Ótima Se Afasta do Objetivo"}

<!--en:319135b6-->
[Análise de Risco entre as Células]{.kicker}

<!--en:2c7b8016-->
Resolver $(I - P_\pi^\top)\,\mathbf{v} = \mathbf{e}_{s_0}$ para o número esperado de visitas às células antes do término revela exatamente onde os episódios caem em buracos:

<!--en:890dbc6a-->
- **Parede como escudo:** em cinco células (0, 1, 3, 4, 14), $\pi^*$ comanda *contra uma parede* para que a direção pretendida mantenha o agente no lugar e ambos os deslizes perpendiculares fiquem longe dos buracos.

<!--en:027d43c0-->
- **Apontando para longe do objetivo:** em quatro células (2, 6, 8, 10), $\pi^*$ aponta para longe do objetivo, reduzindo o risco de buraco em um passo a $0$ em toda parte exceto na célula 6 (flanqueada pelos buracos 5 e 7), onde ocorrem todos os seus $22\%$ de quedas.

<!--en:9b643a1a-->
::: {.slide title="Como Bônus Ingênuos de Aproximação Corrompem o Jogo Ótimo"}

<!--en:b6946204-->
[Verificação da Moldagem de Recompensa]{.kicker}

<!--en:1795567c-->
Aplicar a iteração de valor ao MDP moldado $\tilde{r}(s, a) = r(s, a) + b \sum_{s'} P(s' \mid s, a)\mathbf{1}(\ell(s') < \ell(s))$ comprova que bônus ingênuos de progresso corrompem $\pi^*$ no gelo escorregadio:

<!--en:e4faffb7-->
- **Ciclo catastrófico ($b = 0.3$):** o ótimo moldado comanda *esquerda* (`<`) na célula 14 para voltar à célula 13 e acumular indefinidamente o bônus, obtendo valor moldado $2.15$, mas **valor real de objetivo $0.000$**.

<!--en:d001c7e5-->
- **Invariância baseada em potencial (Ng et al., 1999):** moldar via $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$ desloca o valor de toda política pelo mesmo $-\Phi(s)$ ($\tilde{V}^\pi = V^\pi - \Phi$), mantendo $\pi^*$ invariante.

<!--en:95ccbec2-->
::: {.slide title="Teste de Conceitos: Equações de Bellman e Contração"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:7e2f748c-->
Resolva estas três questões sobre programação dinâmica:

<!--en:279e30a8-->
1. **Equação de Bellman na célula 14:** a célula 14 fica à esquerda do objetivo junto à parede inferior. Se $\pi$ comanda *baixo* na célula 14, escreva a equação de esperança de Bellman para $V^\pi(14)$ em função de $V^\pi(13)$ e $V^\pi(14)$.

<!--en:09bf1316-->
2. **Contração e certificados:** se $\gamma = 0.95$ e varreduras consecutivas da iteração de valor satisfazem $\|V_k - V_{k-1}\|_\infty = 10^{-5}$, qual cota superior o certificado impõe sobre $\|V_k - V^*\|_\infty$?

<!--en:37a95d2a-->
3. **Valores de ação vs. valores de estado:** uma vez convergidas as tabelas ótimas, por que um agente consegue agir de forma ótima a partir de $Q^*$ sem conhecer $P(s' \mid s, a)$, enquanto agir a partir de $V^*$ ainda exige $P$?

<!--en:557b98b6-->
**Respostas:**

<!--en:8f71996d-->
1. Comandar *baixo* bate na parede inferior (permanecendo em 14), desliza à esquerda para 13 ou desliza à direita para o objetivo (recompensa 1, valor 0) com probabilidade $1/3$ cada: $V^\pi(14) = \frac{1}{3} + \frac{\gamma}{3}[V^\pi(13) + V^\pi(14)]$.

<!--en:b1dfe87c-->
2. Pela desigualdade do certificado, $\|V_k - V^*\|_\infty \leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty = 19 \times 10^{-5} = 1.9 \times 10^{-4}$.

<!--en:b1226b0e-->
3. Porque $Q^*(s, a)$ já incorpora a média sobre a distribuição de transição $P(\cdot \mid s, a)$, de modo que a extração gulosa reduz-se a $\mathrm{argmax}_a Q^*(s, a)$, enquanto $V^*$ exige calcular $r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V^*(s')$.

<!--en:ab5fb31e-->
::: {.slide title="Resumo: Métodos de Programação Dinâmica"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:4f8b270a-->
| Método / operador | Atualização matemática | Custo computacional e garantia |

<!--en:075d9f66-->
| **Esperança de Bellman $\mathcal{T}^\pi$** | $(\mathcal{T}^\pi V)(s) = \sum_a \pi(a \mid s)[r + \gamma \sum_{s'} P V(s')]$ | $\gamma$-contração linear; ponto fixo $V^\pi = (I - \gamma P_\pi)^{-1}r_\pi$ |

<!--en:c0cccee4-->
| **Otimalidade de Bellman $\mathcal{T}$** | $(\mathcal{T}V)(s) = \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)V(s')]$ | $\gamma$-contração não linear em $\|\cdot\|_\infty$; ponto fixo único $V^*$ |

<!--en:d9315a92-->
| **Iteração de valor** | $V_{k+1} = \mathcal{T}V_k$ a partir de $V_0 = \mathbf{0}$ | $O(|\mathcal{S}|^2|\mathcal{A}|)$ por varredura; erro $\leq \frac{\gamma}{1-\gamma}\|V_k - V_{k-1}\|_\infty$ |

<!--en:e0ca16e9-->
| **Iteração de política** | Resolver $V^{\pi_k} = \mathcal{T}^{\pi_k}V^{\pi_k}$, definir $\pi_{k+1} = \mathrm{argmax}_a Q^{\pi_k}$ | $O(|\mathcal{S}|^3)$ por resolução exata; converge em 2 rodadas externas no lago |

<!--en:93c77c3d-->
| **Moldagem por potencial** | $\tilde{r}(s, a, s') = r(s, a) + \gamma\Phi(s') - \Phi(s)$ | Desloca $\tilde{Q}^*(s, a) = Q^*(s, a) - \Phi(s)$, preservando $\pi^*$ exatamente |
