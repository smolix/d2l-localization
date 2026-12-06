<!--en:0984934b-->
# Métodos Ator-Crítico e Retornos de Múltiplos Passos

<!--en:e10976f8-->
O agente da :numref:`sec_deeprl` aprende a equilibrar a haste, mas aprende tarde. Cada uma de suas atualizações aguarda oito episódios inteiros, até 4000 passos de equilíbrio, e só então pergunta, para cada ação, se o restante do episódio foi melhor do que o esperado. O agente de Q-learning da :numref:`sec_qlearning` não precisava de tanta paciência: ele alterava um elemento da tabela após cada transição, usando sua própria estimativa do que viria a seguir no lugar do restante do episódio. Será que um agente de gradiente de política consegue aprender da mesma maneira?

<!--en:4943fe0b-->
Consegue, e a peça de que ele precisa já está à mão. O baseline aprendido $\hat{V}$ da :numref:`sec_deeprl` é treinado para prever a recompensa restante, a soma descontada das recompensas que se seguem a um estado. Se ele prevê o restante do episódio, o agente não precisa esperar por ele: uma recompensa somada à predição no próximo estado pode substituir a cauda amostrada. A política passa então a ser o *ator* e a estimativa de valor, seu *crítico*. :citet:`Barto.Sutton.Anderson.1983` construíram o primeiro par desse tipo exatamente para esse problema do carrinho com haste, e o “elemento crítico adaptativo” de seu artigo deu nome ao crítico.

<!--en:5053891f-->
Essa substituição troca a aleatoriedade do futuro pelo erro do crítico. Esta seção analisa essa contrapartida: o que uma única transição pode informar ao ator, quanto da cauda amostrada convém manter e como essa troca se comporta no CartPole, em que o erro do crítico acaba importando mais do que a variância que ele remove. A maioria dos métodos no restante deste capítulo traz algum tipo de crítico, e o estimador construído aqui — uma mistura geométrica de alvos de um passo e de múltiplos passos — é o utilizado pelo PPO.

<!--en:1561e3e6-->
Mantemos a tarefa e o agente da :numref:`sec_deeprl`. O estado do CartPole consiste em quatro números: a posição e a velocidade do carrinho e o ângulo e a velocidade angular da haste; suas duas ações empurram o carrinho para a esquerda ou para a direita; cada passo com a haste erguida paga $1$; e um episódio é interrompido após 500 passos, de modo que o maior retorno possível é 500. O fator de desconto é $\gamma = 0.99$. O agente é `ActorCritic.mlp`, formado por uma rede de política e uma rede de valor com uma camada oculta de 64 unidades cada, cada qual com seu próprio otimizador Adam. As execuções principais de treinamento abaixo realizam 150 atualizações de oito episódios cada, totalizando até 600 000 passos de ambiente. O novo hiperparâmetro `critic_steps` define quantas passagens de regressão o crítico executa por lote, e `grad_clip` limita a norma do gradiente do ator; ambos são explicados junto com o laço de treinamento.

<!--en:43e6495a-->
## A Vantagem por Diferença Temporal

<!--en:747d6f24-->
### Fazendo Bootstrapping da Recompensa Restante

<!--en:ab8eec65-->
Para ver o que o crítico pode substituir, expanda um passo da recompensa restante:

<!--en:019d352c-->
O baseline aprendido é ajustado por regressão em direção à recompensa restante, de modo que $\hat{V}(s_{t+1})$ prevê exatamente a quantidade que $\hat{G}_{t+1}$ amostra. Em vez de esperar pela amostra, substituímos a predição: $\hat{G}_t \approx r_t + \gamma \hat{V}(s_{t+1})$. O peso sobre a função escore no passo $t$ era $\hat{G}_t - \hat{V}(s_t)$; após a substituição, ele se torna

<!--en:9d170512-->
com $\hat{V}(s_{t+1}) = 0$ quando $s_{t+1}$ é terminal. Esse *erro de diferença temporal (TD)* compara duas predições do mesmo retorno: uma feita em $s_t$ e outra feita um passo depois, já com uma recompensa real em mãos.

<!--en:2901c000-->
O erro TD da :numref:`sec_qlearning` tinha a mesma forma, com uma diferença. O Q-learning faz bootstrapping sobre a melhor continuação, $\max_{a'} \hat{Q}(s', a')$, porque estima os valores ótimos; aqui o bootstrapping usa o valor de continuação da própria política corrente, como no alvo SARSA daquela seção. A máscara terminal segue `terminated`, e não `truncated`: um limite de tempo interrompe a observação sem encerrar a tarefa, de modo que o valor do estado em um corte não é zero (:numref:`sec_mdp`). A função `td_target` calcula o alvo $r_t + \gamma \hat{V}(s_{t+1})$ para cada transição de um `Batch` — o registro linearizado de transições e fronteiras de episódio preenchido por `d2l.rollout` (:numref:`sec_policygradient`) — a partir de qualquer função que mapeie estados em valores. Ela retorna um array do NumPy, de modo que o gradiente do crítico não flui através do alvo.

<!--en:d864a1b0-->
Assim como no estimador de recompensa restante da :numref:`sec_baselines`, a atualização do ator omite o fator $\gamma^t$ que descontaria passos finais de um episódio em relação aos iniciais.

<!--en:8cc3e9a3-->
### Uma Transição Calculada à Mão

<!--en:4f71f245-->
Três números mostram o que esse novo peso expressa. Suponha que o crítico preveja $100$ em todo estado, o valor $1/(1-\gamma)$ de equilibrar a haste indefinidamente com $\gamma = 0.99$. Em um passo no qual a haste permanece erguida, $\delta_t = 1 + 0.99 \cdot 100 - 100 = 0$: o passo transcorreu como previsto, e a ação tomada não é incentivada nem desencorajada. No passo em que a haste cai, o episódio termina, o bootstrapping é mascarado e $\delta_t = 1 - 100 = -99$: a ação que encerrou o episódio é fortemente penalizada.

<!--en:0fd3af25-->
Um crítico recém-inicializado prevê valores próximos de $0$ em toda parte. Nesse caso, todo passo produz $\delta_t \approx 1$, quer sua ação tenha mantido a haste erguida, quer a tenha deixado cair. Toda ação tomada é reforçada na mesma medida, e o ator aprende pouco até que o crítico consiga distinguir os dois casos.

<!--en:9f08753e-->
### Um Crítico Exato Fornece a Vantagem

<!--en:27fec17d-->
Com um crítico perfeito, o erro TD estima a mesma quantidade que o peso de Monte Carlo. Suponha por um instante que $\hat{V} = V^\pi$. O valor de ação satisfaz $Q^\pi(s, a) = r(s, a) + \gamma \sum_{s'} P(s' \mid s, a)\, V^\pi(s')$, a equação de Bellman da :numref:`sec_valueiter` escrita com $V^\pi$. Tomando a média da :eqref:`eq_td_error_v` sobre o próximo estado, obtemos

<!--en:ec8ef3cc-->
O lado direito é a vantagem $A^\pi(s_t, a_t)$, isto é, o quanto a ação tomada supera a média da política naquele estado. O baseline aprendido da :numref:`sec_baselines` estimava essa quantidade com $\hat{G}_t - \hat{V}(s_t)$. Uma única transição, com uma recompensa e duas avaliações do crítico, fornece uma amostra não viesada da vantagem, ao passo que o peso de Monte Carlo precisava de todo o restante do episódio.

<!--en:c7d73386-->
Durante o treinamento, $\hat{V}$ não é igual a $V^\pi$, e então $\delta_t$ é uma estimativa viesada da vantagem. A identidade de média zero da :numref:`sec_baselines` garante que qualquer quantidade fixada antes da ação pode ser subtraída do peso sem alterar a média do gradiente. Ela cobre $\hat{V}(s_t)$, que depende apenas do estado atual, mas não cobre $\hat{V}(s_{t+1})$, que depende da ação por meio do próximo estado; assim, o erro do crítico nos estados aos quais as ações conduzem entra na atualização como viés (exercício :exref:`ex_actor-critic-why-baseline-argument-does`). Esse viés se soma à inclinação que a omissão de $\gamma^t$ já introduz (:numref:`sec_baselines`).

<!--en:96072dab-->
A própria atualização do crítico é uma avaliação de política amostrada. A avaliação de política na :numref:`sec_valueiter` aplicava a atualização de esperança de Bellman, cujo ponto fixo é $V^\pi$. Ajustar $\hat{V}(s_t)$ por regressão em direção a $r_t + \gamma \hat{V}(s_{t+1})$ substitui essa esperança por uma transição amostrada, exatamente como o Q-learning substituiu a atualização de otimalidade por uma amostra. O crítico estima o valor da política atual e o ator melhora a política com base nessa estimativa, de modo que o método ator-crítico é uma forma aproximada da iteração de política generalizada da :numref:`sec_valueiter`. Como o alvo da regressão contém o próprio $\hat{V}$, o gradiente é calculado em relação à predição $\hat{V}(s_t)$, e não através do alvo. Uma atualização desse tipo é chamada de passo de *semigradiente*: sua atualização esperada não é o gradiente de nenhuma função objetivo fixa.

<!--en:99f26d2f-->
### O Exemplo da Cadeia

<!--en:31745466-->
Quanta variância o bootstrapping remove e quanto viés ele adiciona? Uma pequena cadeia responde a ambas as perguntas em forma fechada. Considere dez estados $0, 1, \ldots, 9$. A partir do estado $s$, o agente sempre avança para $s+1$, e a transição que sai do estado $9$ encerra o episódio e paga $1$. Cada recompensa carrega ruído gaussiano independente com desvio padrão $\sigma = 0.15$, e $\gamma = 0.97$. O crítico erra por $e(s) = 0.5\,(1 - s/9)^2$: muito no início, nada no final. O aprendizado TD a partir de uma inicialização nula tende a produzir erros com esse perfil, pois a recompensa no final alcança primeiro os estados finais.

<!--en:92c5f040-->
Um alvo que amostra $n$ recompensas e depois faz bootstrapping a partir do crítico no estado $n$ herda o erro descontado do crítico naquele estado e o ruído de $n$ recompensas. Seu viés e sua variância são

<!--en:ab8a113b-->
para $n \leq 9$; o alvo de Monte Carlo, $n = 10$, não tem viés. Em $n = 1$, o viés é $0.38$ e a variância é $0.02$; em $n = 10$, o viés é zero e a variância é $0.17$. O erro quadrático médio — viés ao quadrado mais variância — cai de $0.17$ em $n = 1$ para $0.10$ em $n = 4$ e volta a subir para $0.17$ em $n = 10$.

<!--en:122b1dfc-->
A melhor profundidade situa-se no interior porque alvos mais profundos fazem bootstrapping a partir de estados mais bem conhecidos. Um crítico que errasse pelo mesmo valor $0.5$ em todos os estados tornaria o erro monótono ao longo das profundidades com bootstrapping (exercício :exref:`ex_actor-critic-optimal-bootstrap-depth`). A :numref:`fig_rl_td_mc_spectrum` ilustra a família de alvos e as curvas medidas.

<!--en:604231de-->
![A família de alvos com bootstrapping. À esquerda: diagramas de atualização de profundidade um, dois, $n$ e até o término, nos quais o nó verde marca o estado em que o alvo para de amostrar e passa a confiar no crítico, com os pesos $(1-\lambda)\lambda^{n-1}$ que o retorno $\lambda$ desta seção atribui a eles para $\lambda = 0.9$; à direita: viés, variância e erro quadrático médio do alvo de profundidade $n$ na cadeia de dez estados do texto, medidos ao longo de $20{,}000$ rollouts, com o menor erro em $n = 4$.](../img/mdl-rl-td-mc-spectrum.svg)

<!--en:20898e9e-->
## A Atualização Ator-Crítico

<!--en:ddede46d-->
### Duas Atualizações a Partir de um Único Número

<!--en:cc5eb809-->
Ambos os aprendizes agora se atualizam a partir do mesmo escalar. Escreva $w$ para os parâmetros do crítico e $\hat{V}_w$ para o crítico. Após a transição $(s_t, a_t, r_t, s_{t+1})$, as duas atualizações são

<!--en:ff5bbda5-->
com tamanho de passo $\alpha$ para o crítico, como no aprendizado TD da :numref:`sec_qlearning`, e $\eta$ para o ator, como no gradiente de política da :numref:`sec_policygradient`. A atualização do crítico é o passo de semigradiente em direção ao alvo de um passo. A atualização do ator é o passo de gradiente de política da :numref:`sec_baselines` com $\delta_t$ como peso. Um único número cumpre ambas as tarefas: $\delta_t$ informa ao crítico o quão errada foi sua predição e informa ao ator se a ação recém-tomada revelou-se melhor ou pior do que o crítico esperava (:numref:`fig_rl_actor_critic_loop`). Como $\delta_t$ precisa de apenas uma transição, a :eqref:`eq_actor_critic` pode ser aplicada a cada passo enquanto o agente atua, do mesmo modo que o Q-learning atualizava sua tabela, sem que nada precise terminar antes que o aprendizado comece.

<!--en:f4b5f9c3-->
![O laço ator-crítico: uma transição produz um erro TD, que corrige a predição do crítico e pondera o passo do ator.](../img/mdl-rl-actor-critic-loop.svg)

<!--en:e8e0fe5e-->
O alvo do crítico se move com ambas as redes. Um passo do ator altera os valores que o crítico deve prever, e um passo do crítico altera seus próprios alvos. Se o ator se mover mais rápido do que o crítico consegue acompanhar, o ator será ponderado pelos erros de um crítico defasado. :citet:`Konda.Tsitsiklis.2000` provaram que o método ator-crítico converge, para críticos lineares e tamanhos de passo decrescentes, quando os tamanhos de passo do crítico encolhem mais devagar do que os do ator, de modo que o crítico acompanha a política atual. O laço abaixo obtém o mesmo efeito concedendo ao crítico várias passagens de regressão por lote.

<!--en:7c44dbb7-->
### O Laço em Lote

<!--en:b092719b-->
O código não aplica a :eqref:`eq_actor_critic` após cada transição. Ele mantém os lotes de oito episódios da :numref:`sec_deeprl` e muda o que acontece em cada lote. Primeiro, o crítico realiza `critic_steps` passagens de regressão em direção aos alvos de um passo do lote, recalculando os alvos a partir do crítico atual antes de cada passagem. A regressão em direção a alvos que contêm as próprias predições do regressor é chamada de *TD ajustado* (fitted TD), e recalcular os alvos torna-os um alvo móvel. Em seguida, o ator dá um passo ponderado pelos erros TD do crítico reajustado. Chamamos esse laço de ator-crítico de um passo em lote. Seu parente mais conhecido é o ator-crítico de vantagem (advantage actor-critic) de :citet:`Mnih.Badia.Mirza.ea.2016`, que pondera o mesmo escore por vantagens de $n$ passos e adiciona um bônus de entropia. A versão original, A3C, executava muitos trabalhadores de forma assíncrona. A forma síncrona usada pelas implementações atuais, *A2C*, dá um único passo conjunto de gradiente por rollout coletado de muitos ambientes em paralelo.

<!--en:1f4f8c02-->
O peso do ator é o erro TD bruto, não normalizado dentro do lote como era o peso de Monte Carlo da :numref:`sec_deeprl`, devido à maneira como o Adam escala seus passos. O Adam divide cada coordenada do gradiente pela raiz quadrada de uma média móvel de seus quadrados passados — uma média que, com o decaimento padrão, lembra cerca de mil passos, mais do que nossas 150 atualizações. Seus primeiros passos têm, portanto, aproximadamente o mesmo tamanho qualquer que seja a escala dos pesos, e os passos posteriores só encolhem quando os gradientes caem abaixo de sua magnitude inicial. À medida que o crítico melhora, os erros TD caem de um desvio padrão de cerca de $3$ no início do treinamento para $0.1$ ou menos perto do teto — altura em que consistem sobretudo no próprio ruído do crítico —, e os passos do Adam caem junto com eles, cerca de oito vezes ao longo de uma execução. Erros TD normalizados manteriam o gradiente próximo de seu tamanho inicial, e o Adam continuaria dando passos grandes em direções ditadas por esse ruído (exercício :exref:`ex_actor-critic-gradient-norms`).

<!--en:6a7b0bff-->
No início do treinamento, os pesos brutos — e, com eles, o gradiente do ator — são maiores do que um peso normalizado produziria. Limitamos a norma do gradiente em $0.5$, um valor comum. Sob o Adam, esse teto não limita diretamente o tamanho de um passo; ele limita o quanto esses grandes lotes iniciais pesam nas médias móveis do Adam. A função `policy_step_clip` é a `policy_step` da :numref:`sec_imitation` — um passo de gradiente sobre as log-probabilidades ponderadas das ações do lote — acrescida desse limite; ela retorna a norma medida antes do corte.

<!--en:1830f367-->
A perda isolada é `actor_loss`, reutilizada pela sondagem ao final da seção.

<!--en:66a1198b-->
`policy_step_clip` preenche seu lote até um comprimento fixo de faixa com `d2l.padded`, assim como faz `d2l.policy_step`, para que a função compilada `_actor_pass` seja reutilizada em lotes de diferentes comprimentos; a máscara mantém as linhas preenchidas fora da perda. O gradiente isolado é `actor_grads`, reutilizado pela sondagem ao final da seção.

<!--en:57ed6861-->
`train` é o laço principal. Cada atualização coleta um lote com `d2l.rollout`, pede a uma função `weight(ac, b)` o peso do ator em cada passo do lote `b`, executa um passo limitado do ator com esses pesos e produz o número de passos de ambiente realizados até o momento, o retorno médio do lote e a norma do gradiente do ator antes do corte. A função de peso também ajusta o crítico, de modo que o laço permanece o mesmo para todos os estimadores desta seção e apenas o peso muda. O peso ator-crítico é `td_weight`: `d2l.fit_value` (:numref:`sec_deeprl`) dá um passo do Adam sobre o erro quadrático entre as predições do crítico e um vetor de alvos, `ac.value_np` avalia o crítico em um lote de estados e, após as passagens do crítico, o peso é o erro TD bruto do crítico reajustado.

<!--en:d2c40009-->
Ajustar o crítico antes de calcular os pesos do ator é uma escolha de projeto. O A2C e a maioria das implementações de GAE calculam os erros TD com o crítico vigente quando o lote foi coletado e atualizam ambas as redes depois. Com um passo do crítico por rollout, como no A2C, a ordem quase não faz diferença. Com vinte passagens por lote, ela pode fazer: o crítico reajustado fica muito mais próximo de $V^\pi$ nos próprios estados do lote, de modo que os pesos do ator — que aqui dependem inteiramente do crítico — carregam menos de seu erro (o exercício :exref:`ex_actor-critic-critic-passes` compara as duas ordens).

<!--en:efed8168-->
Lotes novos ajudam o crítico de uma segunda maneira. Cada lote vem da política atual e dos estados que ela visita, de modo que um erro do crítico relevante para o comportamento corrente tem boa chance de encontrar transições pertinentes no próximo lote. Essa retroalimentação não garante convergência: o TD por semigradiente com um crítico não linear pode divergir mesmo nos dados de sua própria política :cite:`Tsitsiklis.VanRoy.1997`. Treinada em transições reexibidas de políticas mais antigas, a mesma atualização combina aproximação de funções, bootstrapping e dados off-policy — a *tríade mortal* (deadly triad) de :citet:`Sutton.Barto.2018` —, e a divergência torna-se comum; a :numref:`sec_dqn` aborda esse caso.

<!--en:1fcf03a6-->
### Pesos com Bootstrapping e de Monte Carlo no CartPole

<!--en:0761e890-->
Será que o peso com bootstrapping aprende mais rápido do que o peso de Monte Carlo que ele substitui? A referência é o REINFORCE com baseline aprendido, o laço da :numref:`sec_deeprl`, escrito como uma segunda função de peso, `mc_weight`, para que os dois braços compartilhem todas as demais linhas. Mais dois detalhes mantêm apenas o peso diferente: o passo do ator passa por `policy_step_clip`, e o crítico realiza as mesmas `critic_steps` passagens de regressão por lote, aqui em direção aos alvos fixos de Monte Carlo $\hat{G}_t$. Assim como na :numref:`sec_deeprl`, `truncation_bootstrap` soma o valor descontado do crítico em um corte por limite de tempo à recompensa restante, `d2l.standardize` padroniza os pesos dentro do lote, e os pesos são calculados antes das passagens do crítico; como o ator e o crítico são redes separadas, essa ordem não altera o passo do ator.

<!--en:980df5ed-->
Treinamos três sementes de cada método e traçamos o retorno médio do lote em função do número de passos de ambiente, a medida de custo adotada no restante do capítulo. `d2l.plot_curves` (:numref:`sec_utils`) traça a mediana entre as sementes com uma faixa que vai da menor à maior semente. Como sementes diferentes realizam números diferentes de passos por atualização, `d2l.on_grid` primeiro interpola cada execução sobre uma grade comum de passos.

<!--en:3b5e8dd5-->
Agora treinamos o braço `'actor-critic'` com `td_weight` nas mesmas três sementes, interpolamos ambos os braços em uma `grid` comum de passos com `d2l.on_grid` e traçamos a mediana do retorno por lote e a faixa mínimo–máximo entre as sementes:

<!--en:f16fd4b4-->
Para ler o gráfico por semente, contamos quantos passos cada execução leva até que o retorno médio de seus últimos dez lotes atinja 450 pela primeira vez, bem como a frequência com que o limite sobre o gradiente do ator esteve ativo. A função `steps_to` encontra o primeiro passo desse tipo nas linhas de uma execução; a :numref:`sec_sac` volta a utilizá-la.

<!--en:0312f550-->
Aplicando `steps_to(run, 450, 10)` a cada semente em `runs`, resumimos quantos milhares de passos de ambiente cada braço precisa para sustentar um retorno médio de 450 ao longo de dez lotes, juntamente com a fração de atualizações em que a norma do gradiente do ator excedeu `grad_clip`:

<!--en:b9e5d5a6-->
O peso de Monte Carlo atinge o teto primeiro em pelo menos duas das três sementes mostradas. Três sementes formam uma amostra pequena; ao longo de 40 sementes, com as mesmas vinte passagens do crítico por lote, o REINFORCE atingiu 450 primeiro em pelo menos 35 delas, tipicamente com cerca de um sexto a um terço menos passos de ambiente, e nenhuma execução do REINFORCE terminou longe do teto, enquanto duas execuções do ator-crítico terminaram. O limite de gradiente fica ativo em um quinto a dois quintos das atualizações do ator-crítico e em nenhuma das do REINFORCE, cujos pesos normalizados mantêm o gradiente pequeno.

<!--en:a9273f04-->
No CartPole, o bootstrapping nem sequer torna as execuções mais estáveis. A recompensa é um valor determinístico $+1$ por passo, e o bootstrapping no limite de tempo já substitui a longa cauda de cada episódio truncado pelo valor do crítico, de modo que o peso de Monte Carlo é muito menos ruidoso do que no pior caso. O que resta é o viés do crítico, que é máximo enquanto o crítico ainda é jovem — exatamente a fase em que o ator-crítico fica para trás. O valor uniforme $\delta_t \approx 1$ de um crítico não treinado é o caso extremo.

<!--en:d1790810-->
### Os Dois Pesos nos Mesmos Lotes

<!--en:f72fef94-->
Se o bootstrapping não acelera o aprendizado aqui, o que ele muda? Medimos ambos os pesos nos mesmos lotes. A célula abaixo reexecuta o braço ator-crítico para uma semente com uma função de peso que chama `td_weight` e, a cada atualização, registra também o desvio padrão do erro TD e da vantagem de Monte Carlo `A_mc`, o peso de `mc_weight` antes da padronização.

<!--en:72302ea0-->
A partir de `trace`, comparamos a mediana do desvio padrão do erro TD com a da vantagem de Monte Carlo nas primeiras 10 e nas últimas 50 atualizações, calculamos a razão mediana entre suas variâncias e traçamos ambas as variâncias por lote em escala logarítmica:

<!--en:ba2de90c-->
Nas mesmas transições, a vantagem de Monte Carlo apresenta de duas a três vezes o desvio padrão do erro TD nas primeiras atualizações — uma variância de cinco a dez vezes maior — e, ao longo de toda a execução, sua variância é algumas dezenas de vezes a do erro TD; a escala do gráfico é logarítmica. O erro TD depende de uma recompensa e de uma transição; a vantagem de Monte Carlo depende de cada recompensa e transição restantes no episódio. Ambas as variâncias caem acentuadamente assim que quase todo episódio atinge o corte de 500 passos: a do erro TD porque o crítico passa a ser preciso, e a da vantagem de Monte Carlo porque o bootstrapping substitui a cauda de cada episódio cortado pelo valor do crítico.

<!--en:f0bcf2cd-->
A redução de variância é real, mas no CartPole não é isso que limita o aprendizado. O REINFORCE calcula a média de oito episódios por atualização e normaliza seus pesos, e com um baseline bem ajustado isso basta; o viés do crítico, em contrapartida, atrasa cada atualização até que o crítico alcance a política.

<!--en:ab85078d-->
A vantagem duradoura do bootstrapping é estrutural: o erro TD precisa de uma única transição, de modo que uma atualização pode ocorrer antes do fim do episódio. Em uma tarefa contínua, o retorno final nunca chega e, em uma tarefa cujos episódios duram milhares de passos, oito episódios por atualização exigem dezenas de milhares de passos. Nesses cenários, um crítico é a única opção (o exercício :exref:`ex_actor-critic-fully-online` constrói a forma totalmente online). Entre esses extremos há um controle contínuo: fazer bootstrapping após vários passos em vez de um só, preservando a maior parte da redução de variância e absorvendo menos do viés do crítico.

<!--en:edef40c8-->
## Retornos de Múltiplos Passos e GAE

<!--en:46000c1f-->
### Retornos de n Passos

<!--en:aa091060-->
O alvo de um passo e o retorno de Monte Carlo são os extremos de uma família. Inclua $n$ recompensas amostradas e, em seguida, faça bootstrapping a partir do crítico:

<!--en:bae22576-->
e use $\hat{G}^{(n)}_t-\hat{V}(s_t)$ como estimativa da vantagem. Para $n=1$, isso é $\delta_t$; quando $n$ alcança o fim do episódio, é a vantagem de Monte Carlo. Cada passo adicional desconta o erro do crítico por mais um fator $\gamma$, avalia-o em um estado posterior e acrescenta mais uma recompensa e uma transição amostradas. Essa é exatamente a contrapartida do exemplo da cadeia, no qual $n = 4$ equilibrava os dois efeitos.

<!--en:b3c92ca0-->
### O Retorno $\lambda$ e a Identidade Telescópica

<!--en:16327494-->
Em vez de escolher uma única profundidade, podemos tomar a média de todas elas com pesos geométricos que tornam essa média computável:

<!--en:c7187455-->
Os pesos $(1-\lambda)\lambda^{n-1}$ somam um. Em $\lambda = 0$, todo o peso recai sobre a estimativa de um passo. Em um episódio que termina, toda profundidade além do fim coincide com a vantagem de Monte Carlo, de modo que, quando $\lambda \to 1$, a mistura tende à vantagem de Monte Carlo. Escrito dessa forma, o estimador parece exigir o cálculo separado de cada profundidade. Não exige, pois a mistura se simplifica.

<!--en:4aa5f413-->
**Proposição.** A mistura é uma soma descontada de erros TD:

<!--en:42612293-->
**Demonstração.** Cada profundidade se reduz telescopicamente a erros TD: $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l} = \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t) = \hat{G}^{(n)}_t - \hat{V}(s_t)$, pois os termos internos em $\hat{V}$ se cancelam aos pares. Substitua essa identidade na :eqref:`eq_lambda_return` e troque a ordem das duas somas: o par $(n, l)$ com $l < n$ contribui $(1-\lambda)\lambda^{n-1} \gamma^l \delta_{t+l}$, logo $\hat{A}^{\textrm{GAE}}_t = \sum_{l \ge 0} \gamma^l \delta_{t+l}\, (1-\lambda) \sum_{n \ge l+1} \lambda^{n-1}$. A soma geométrica interna vale $\lambda^l$. $\blacksquare$

<!--en:8f706c1a-->
Essa identidade transforma uma média sobre todas as profundidades em uma única passagem reversa pelo episódio, com custo linear em seu comprimento, que é como as implementações a calculam :cite:`Schulman.Moritz.Levine.ea.2016`. Em uma tarefa episódica, as somas param no término, onde $\hat{V} = 0$ e nenhuma recompensa se segue, de modo que todo $\delta$ além do fim é zero e a soma infinita coincide com a soma finita.

<!--en:46601a7f-->
### GAE como Varredura Reversa

<!--en:17bbaeda-->
A soma da :eqref:`eq_gae_deltas` fornece um algoritmo para a *estimativa da vantagem generalizada* (GAE): calcule os erros TD e acumule-os de trás para frente com fator $\gamma\lambda$, reiniciando em cada fronteira de episódio. O método `Batch.backward_scan` da :numref:`sec_baselines`, que calcula a recompensa restante pela recorrência $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$, já implementa essa recorrência; mudam apenas sua entrada e seu fator.

<!--en:8660bcf5-->
Ambos os extremos são identidades que podemos verificar em um lote. Em $\lambda = 0$, a varredura retorna os próprios erros TD. Em $\lambda = 1$, em episódios que terminam, o cancelamento telescópico vai até o término e retorna a recompensa restante menos o baseline, isto é, a vantagem de Monte Carlo da :numref:`sec_baselines`.

<!--en:2544e4b6-->
A identidade em $\lambda = 1$ requer episódios que terminem. Em um episódio interrompido pelo limite de tempo, `gae` faz bootstrapping do futuro ausente por meio de seu último erro TD, enquanto `reward_to_go` trata o futuro como vazio até que `truncation_bootstrap` o adicione de volta; a política não treinada acima deixa a haste cair muito antes do corte, portanto a asserção é satisfeita. A mesma soma reversa possui uma forma online, TD($\lambda$), que mantém um *traço de elegibilidade* decrescente por parâmetro do crítico e é adequada para agentes que aprendem a partir de um fluxo contínuo sem armazenar episódios :cite:`Sutton.1988,Elsayed.Vasan.Mahmood.2024`.

<!--en:91dc9a94-->
## Viés e Variância do Retorno $\lambda$

<!--en:82cd75cc-->
### A Varredura em $\lambda$

<!--en:486bd1cc-->
Qual valor de $\lambda$ treina melhor? Esse controle requer um novo peso e um novo alvo para o crítico. O ator é ponderado pela vantagem GAE, e o crítico é ajustado em direção ao retorno $\lambda$ — a vantagem somada ao valor em relação ao qual ela é medida —, calculado por `lambda_return`; em $\lambda = 0$, ele coincide com o alvo de um passo de `td_weight`. A :numref:`sec_ppo` ajusta seu crítico da mesma maneira.

<!--en:043131ee-->
`gae_weight(lam)` retorna a função de peso correspondente a um ajuste do controle, e `gae_run` treina uma semente com ela. Diferentemente de `td_weight`, o peso é padronizado, pois perto de $\lambda = 1$ ele tem a escala da vantagem de Monte Carlo, com variância de várias dezenas, e pesos brutos atingiriam o teto para $\lambda$ grande, mas não para $\lambda$ pequeno. O orçamento é curto, 50 atualizações de quatro episódios, de modo que a comparação mostra qual estimador ajuda mais um agente cujo crítico ainda está sendo aprendido.

<!--en:0b1ad7ca-->
Para cada $\lambda$ em `sweep`, reportamos o melhor retorno em média móvel de 20 atualizações por semente (junto com a mediana entre sementes) e traçamos a mediana do retorno por lote ao longo das 50 atualizações:

<!--en:e8a07d4c-->
Na mediana entre sementes, $\lambda = 0$ e $\lambda = 0.5$ alcançam uma melhor janela de 20 atualizações de cerca de 150 a 250, bem abaixo do teto, enquanto $\lambda \geq 0.9$ alcança cerca do dobro. Como sementes individuais se sobrepõem nessa divisão, comparamos medianas. Com um orçamento curto, o crítico permanece impreciso durante a maior parte do treinamento, e os estimadores que menos dependem dele aprendem mais rápido. Essa é a comparação anterior no CartPole vista pelo outro lado: no CartPole, o viés de um crítico jovem custa mais do que a variância que ele remove.

<!--en:86166ce3-->
### Uma Sondagem com Política Congelada

<!--en:3c5c641a-->
Curvas de treinamento misturam a qualidade do estimador com a otimização e a mudança dos dados. Para examinar o estimador isoladamente, congelamos um agente parcialmente treinado, sorteamos muitos lotes com seus parâmetros fixos e comparamos a estimativa do gradiente de política de cada $\lambda$ com uma referência. A referência é a média das estimativas com $\lambda = 1$ sobre todas as extrações. Quando os episódios terminam antes do limite de tempo, isso aproxima o gradiente de Monte Carlo não viesado sem precisar de um modelo do ambiente (o exercício :exref:`ex_actor-critic-lambda-return-recursion` trata episódios truncados). `grad_vec` retorna o gradiente das log-probabilidades ponderadas de um lote na forma de um vetor achatado.

<!--en:5e036e65-->
Em seguida, `freeze` treina um novo agente com `td_weight` por `warmup=40` atualizações ator-crítico (cerca de um quarto de uma execução completa), para que possamos inspecionar suas estimativas de gradiente de política enquanto seu crítico ainda é impreciso:

<!--en:7eb39b9b-->
`probe` extrai 200 lotes de quatro episódios no agente congelado e retorna, para cada $\lambda$, o viés da estimativa média e a variância de uma única estimativa — o viés relativo ao comprimento da referência e a variância relativa ao quadrado de seu comprimento. A soma dos dois, viés ao quadrado mais variância, é o erro quadrático esperado de uma extração.

<!--en:23827e43-->
Um único agente congelado é apenas uma realização dentre muitas possíveis, e o melhor $\lambda$ para um agente específico depende do quão errado está seu crítico particular. Por isso congelamos oito agentes e reportamos, para cada $\lambda$, a mediana entre agentes do viés, da variância e do erro dividido pelo erro do mesmo agente em $\lambda = 1$:

<!--en:638662b0-->
Entre os oito agentes congelados, a mediana do erro é mínima em $\lambda = 0.9$ ou $0.95$, correspondendo a cerca de metade a três quintos do erro em $\lambda = 1$. Ela também fica abaixo do erro em $\lambda = 0$, por uma margem que varia bastante de execução para execução. De $\lambda = 0$ a $\lambda = 1$, o viés cai a zero e a variância aumenta mais de dez vezes — com a maior parte da subida no último passo, onde o peso $(\gamma\lambda)^l$ dos erros TD distantes deixa de decair. Os agentes individuais variam: a maioria atinge seu menor erro em $0.9$ ou $0.95$, e nos demais um $\lambda$ menor vence, como prevê a proposição abaixo para um crítico que já é preciso. A linha $\lambda = 1$ tem viés zero por construção, pois sua própria média é a referência. O padrão mais comum nas implementações de PPO é $\lambda = 0.95$ :cite:`Schulman.Wolski.Dhariwal.ea.2017`.

<!--en:34b39483-->
### A Origem do Ótimo Interior

<!--en:32ec377b-->
Por que o melhor $\lambda$ deveria situar-se estritamente entre os extremos? Um crítico perfeito fornece a resposta por contraste.

<!--en:6bb1fa9a-->
**Proposição.** Suponha que o crítico seja exato, $\hat{V} = V^\pi$, e que os episódios não tenham limite de tempo. Então todo $\lambda$ fornece uma estimativa não viesada de $A^\pi(s_t, a_t)$, e

<!--en:f8357cbe-->
de modo que o erro da estimativa é mínimo em $\lambda = 0$.

<!--en:e7d3026d-->
**Demonstração.** Com um crítico exato, o erro TD em qualquer estado tem média zero condicional àquele estado: $\mathbb{E}[\delta_{t+l} \mid s_{t+l}] = \sum_a \pi(a \mid s_{t+l})\, Q^\pi(s_{t+l}, a) - V^\pi(s_{t+l}) = 0$, pela identidade da seção anterior tomada em média sobre a ação. Pela propriedade de Markov, isso também vale dado todo o histórico até $s_{t+l}$, que para $l \geq 1$ inclui $s_t$, $a_t$ e todos os erros TD anteriores. Assim, cada termo com $l \geq 1$ na :eqref:`eq_gae_deltas` tem média zero dado $(s_t, a_t)$, e a média da estimativa é $\mathbb{E}[\delta_t \mid s_t, a_t] = A^\pi(s_t, a_t)$. Para $k < l$, o termo cruzado $\mathbb{E}[\delta_{t+k}\, \delta_{t+l} \mid s_t, a_t]$ se anula pela mesma razão, restando a soma dos quadrados. Cada termo quadrático é não negativo e seu peso $(\gamma\lambda)^{2l}$ cresce com $\lambda$, enquanto a média não muda; logo, o erro quadrático médio cresce com $\lambda$. $\blacksquare$

<!--en:c426439a-->
Com um crítico exato, a cauda amostrada apenas adiciona ruído, e o erro TD de um passo é o melhor. Um ótimo interior mede, portanto, o erro do crítico: ele existe porque o crítico está errado e deve deslocar-se em direção a $\lambda = 0$ à medida que o crítico melhora, o que o exercício :exref:`ex_actor-critic-bias-of-gae` testa em uma política congelada. Nesse sentido, o padrão $\lambda = 0.95$ é uma afirmação sobre o quão precisos os críticos costumam ser durante o treinamento.

<!--en:dda65763-->
### Um Crítico ou um Baseline de Grupo

<!--en:76c9f2ba-->
Um crítico aprendido é uma maneira de estimar a vantagem. A :numref:`sec_baselines` apresentou outra, o baseline de grupo, que compara entre si várias amostras obtidas a partir do mesmo estado inicial. Qual dos dois usar decorre da contrapartida estudada nesta seção. Um crítico é o melhor estimador quando recompensas chegam a cada passo, os episódios são longos e os estados são baratos de avaliar: seu erro diminui à medida que ele aprende, e ele permite atualizar antes que o episódio termine. Um baseline de grupo é o melhor estimador quando cada episódio termina em uma única recompensa e as amostras são caras, como quando um modelo de linguagem responde a um prompt e um verificador avalia a resposta. Um crítico teria de prever a nota final a partir de cada prefixo de cada resposta — um problema difícil de regressão por si só —, ao passo que as demais respostas ao mesmo prompt fornecem um baseline sem exigir uma segunda rede. O GRPO, cujos pesos a :numref:`sec_baselines` deduziu, faz exatamente essa escolha.

<!--en:0177a1e8-->
Implementações práticas de métodos ator-crítico tampouco coletam episódios inteiros. Elas avançam muitos ambientes em paralelo por um número fixo de passos, cortam cada segmento ali mesmo — tenham seus episódios terminado ou não — e realizam a atualização. O corte é tratado como um limite de tempo: o último erro TD de um segmento inacabado faz bootstrapping a partir do valor do crítico no corte, exatamente como `td_target` faz em um episódio truncado, e a varredura reversa de `gae` reinicia em cada corte. Segmentos de comprimento fixo tornam o intervalo entre atualizações independente da duração do episódio, aproveitando a propriedade estrutural do bootstrapping que lotes de episódios inteiros deixam sem uso.

<!--en:cd5cc470-->
Agora sabemos atualizar uma política a partir de uma única transição e escolher quanto da cauda amostrada manter: o erro TD para um passo, o retorno $\lambda$ para uma mistura geométrica de todas as profundidades e a GAE para calcular essa mistura em uma única passagem reversa. No CartPole, a melhor escolha preserva a maior parte da cauda, com $\lambda$ próximo de $0.95$, porque o crítico permanece jovem durante grande parte do treinamento. Duas limitações da :numref:`sec_deeprl` permanecem: cada lote é usado para um único passo do ator e depois descartado, e nada limita o quanto esse passo desloca a política. A :numref:`sec_ppo` trata de ambas.

<!--en:30ac03ff-->
## Resumo

<!--en:e63e70cc-->
Um método ator-crítico pondera o gradiente de política pelo erro TD de um crítico aprendido em vez do retorno amostrado. Com um crítico exato, o erro TD é uma amostra não viesada da vantagem obtida em uma única transição; com um crítico aprendido, ele troca a variância da cauda amostrada pelo viés do crítico, e a própria atualização do crítico é um passo de semigradiente de avaliação de política amostrada. No CartPole, com orçamentos iguais para o crítico, o peso de Monte Carlo atinge o teto em menos passos de ambiente, porque o viés do crítico jovem prejudica mais do que a variância que ele remove; a vantagem duradoura do bootstrapping é que uma atualização não exige um episódio concluído. Os retornos de $n$ passos e o retorno $\lambda$ interpolam entre os dois pesos, e a GAE calcula o retorno $\lambda$ como uma varredura reversa de erros TD. Em uma política congelada, o erro é mínimo perto de $\lambda = 0.9$ a $0.95$; com um crítico exato, ele seria mínimo em $\lambda = 0$, de modo que o ótimo interior mede o erro do crítico.

<!--en:2294243a-->
## Exercícios

<!--en:010374b1-->
1. **Viés do peso com bootstrapping.** A identidade condicional de média zero da
   :numref:`sec_baselines` permite subtrair qualquer função $b(s_t)$ do estado
   atual do peso do escore
   $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$
   sem enviesar o gradiente. Escreva
   $e(s) = \hat{V}(s) - V^{\pi}(s)$ para o erro do crítico, com
   $e = 0$ nos estados terminais, nos quais ambos os valores são zero.
    1. Mostre que o erro TD da :eqref:`eq_td_error_v` se decompõe como
       $\delta_t = \delta^{\pi}_t + \gamma\, e(s_{t+1}) - e(s_t)$,
       em que $\delta^{\pi}_t$ é o erro TD do crítico exato $V^{\pi}$.
       A identidade remove um dos dois termos de erro. Para o outro,
       qual passo da demonstração da identidade falha?
    1. Mostre que o viés do termo do passo $t$,
       $\mathbb{E}[\delta_t\, \boldsymbol{\psi}_t]$, em relação a
       $\mathbb{E}[A^{\pi}(s_t, a_t)\, \boldsymbol{\psi}_t]$, é
       $\gamma\, \mathbb{E}\big[\bar{e}(s_t, a_t)\, \boldsymbol{\psi}_t\big]$
       com $\bar{e}(s, a) = \mathbb{E}[e(s_{t+1}) \mid s_t = s, a_t = a]$.
       Sob qual condição sobre $e$ o viés se anula? A igualdade
       $\hat{V} = V^{\pi}$ é necessária para isso?
    1. Suponha que o crítico superestime todo estado não terminal pela mesma
       constante $c > 0$. Em um estado onde uma ação encerra o episódio e
       a outra não, qual ação o viés favorece, e o que muda quando
       $c < 0$? No CartPole, que paga $1$ por passo, um crítico recém-inicializado
       prevê valores próximos de zero enquanto $V^{\pi}$ é
       positivo. Em que direção esse modelo prevê que o viés empurrará
       a política no início do treinamento?
   :exlabel:`ex_actor-critic-why-baseline-argument-does`

<!--en:708dffcc-->
1. [code] **Profundidade ótima de bootstrapping.** Considere o exemplo da cadeia desta
   seção: $\sigma = 0.15$, $\gamma = 0.97$ e o erro do crítico
   $e(s) = 0.5\,(1 - s/9)^2$.
    1. Deduza o viés $\gamma^n e(n)$ e a variância
       $\sigma^2 (1 - \gamma^{2n}) / (1 - \gamma^2)$ do alvo de profundidade $n$
       a partir do estado $0$. Em seguida, simule $20{,}000$ rollouts de cada
       profundidade, compare os erros quadráticos médios medidos com as fórmulas
       e confirme o ótimo em $n = 4$.
    1. Substitua o erro do crítico pela constante $e(s) = 0.5$ em todo
       estado não terminal. Mostre que, para $n \leq 9$, o erro quadrático médio
       é

       $$\frac{\sigma^2}{1 - \gamma^2} + \gamma^{2n} \Big( 0.25 - \frac{\sigma^2}{1 - \gamma^2} \Big),$$

       de modo que ele é monótono ao longo das profundidades com bootstrapping para todo
       $\sigma$. Ele permanece monótono quando o alvo de Monte Carlo
       $n = 10$ é incluído? Quais profundidades podem ser ótimas para um crítico desse tipo,
       e qual delas é ótima em $\sigma = 0.15$?
    1. Retorne ao erro decrescente e encontre a profundidade ótima para
       $\sigma = 0.04$ e para $\sigma = 0.3$. Explique a direção na qual
       o ótimo se desloca.
   :exlabel:`ex_actor-critic-optimal-bootstrap-depth`

<!--en:fa7c97df-->
1. [code] **Passagens do crítico e a ordem das atualizações.** `td_weight` concede
   ao crítico `critic_steps` passagens de regressão por lote e recalcula
   `td_target` antes de cada passagem.
    1. Reexecute o braço ator-crítico com `critic_steps` em $\{1, 5, 20\}$,
       duas sementes para cada valor, e trace as curvas. Como o número de passagens altera a
       velocidade de aprendizado e o comportamento perto do teto de $500$?
    1. Em vez disso, calcule o alvo uma única vez por lote e ajuste-o com
       `d2l.fit_value(ac, b.obs, target, num_steps=critic_steps)`.
       Treine as mesmas duas sementes com $20$ passagens. Ignorando a generalização
       entre estados, quantos passos para trás ao longo de um episódio a influência
       de uma recompensa sobre $\hat{V}$ consegue percorrer durante um lote com alvo fixo?
       Quantos passos no máximo ela pode percorrer com um alvo recalculado antes de
       cada passagem? Use as duas respostas para explicar a diferença entre
       as curvas de alvo fixo e de alvo recalculado com $20$ passagens.
    1. Mova a linha que calcula `delta` para antes das passagens do crítico, de modo
       que o ator seja ponderado pelos erros TD do crítico que estava
       vigente quando o lote foi coletado. Treine dez sementes sob cada
       ordem e conte as execuções cujos últimos dez lotes têm média abaixo de 300.
       Por que a ordem importa mais com vinte passagens do que com uma?
   :exlabel:`ex_actor-critic-critic-passes`

<!--en:74a551db-->
1. **A recursão do retorno $\lambda$.** Escreva
   $G^{\lambda}_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$ para o alvo
   no qual `gae_weight` ajusta o crítico.
    1. A partir da :eqref:`eq_gae_deltas`, mostre que
       $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma \lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$
       dentro de um episódio e conclua que, em um passo não terminal que
       não seja o último de seu episódio,

       $$G^{\lambda}_t = r_t + \gamma \big( (1 - \lambda)\, \hat{V}(s_{t+1}) + \lambda\, G^{\lambda}_{t+1} \big).$$

       No que essa recursão se transforma no último passo de um episódio que
       termina e no último passo de um episódio truncado pelo limite de tempo?
    1. Suponha que um episódio seja truncado após $T$ passos e seja $s_T$ seu
       último `next_obs`. Mostre que, no passo $t$ desse episódio,
       `b.gae(value_fn, gamma, 1.0)` excede
       `b.reward_to_go(gamma) - value_fn(b.obs)` por exatamente
       $\gamma^{T-t}\, \hat{V}(s_T)$. Para $\lambda$ geral, calcule a
       derivada de $G^{\lambda}_t$ em relação a $\hat{V}(s_T)$. Quais
       passos de um episódio truncado o valor do crítico no ponto de
       truncamento influencia quando $\lambda < 1$?
    1. O peso de $\delta_{t+l}$ na :eqref:`eq_gae_deltas` é
       $(\gamma \lambda)^l$. Deduza a meia-vida $\tau$, o número de
       passos após o qual esse peso caiu à metade de seu valor em
       $l = 0$, e avalie-a em $\gamma = 0.99$ para
       $\lambda \in \{0.5, 0.9, 0.95, 1\}$. A variância impressa pela
       sondagem com política congelada cresce mais entre $\lambda = 0.95$ e
       $\lambda = 1$. Relacione esse comportamento às meias-vidas.

   *Adaptado de Richard S. Sutton e Andrew G. Barto,
   [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
   Exercícios 12.1 e 12.2.*
   :exlabel:`ex_actor-critic-lambda-return-recursion`

<!--en:b2e3d594-->
1. [extended] **Totalmente online.** ● A atualização da :eqref:`eq_actor_critic` pode
   ser aplicada após cada transição, sem lote algum: um passo do crítico
   em direção ao único alvo $r_t + \gamma\, \hat{V}(s_{t+1})$, mascarado no
   término, e um passo do ator ponderado pelo próprio $\delta_t$, como em
   `td_weight`.
    1. Implemente essa variante com `d2l.fit_value` e `policy_step_clip`
       aplicados a arrays de comprimento um. Conte os passos de ambiente
       de uma execução ator-crítico de `train` e dê à variante online o
       mesmo orçamento.
       Treine três sementes com a taxa de aprendizado padrão de `ActorCritic.mlp`
       e com uma taxa dez vezes menor, passada como `lr` dentro de `cartpole_agent`,
       e compare as curvas com as do laço em lote.
    1. Atualizações sucessivas agora vêm de estados sucessivos de um mesmo episódio.
       O que dá errado? Um buffer de replay armazena transições passadas e treina
       em minilotes sorteados uniformemente a partir delas. Qual das falhas ele
       resolveria? Por que a atualização de função escore do ator não pode simplesmente
       treinar em transições reexibidas?
    1. Ambientes paralelos descorrelacionam os dados sem um buffer de replay
       :cite:`Mnih.Badia.Mirza.ea.2016`. Avance oito ambientes CartPole em
       sincronia e atualize em cada fatia de oito transições, uma de cada
       ambiente. Qual das falhas isso corrige e qual permanece?
   :exlabel:`ex_actor-critic-fully-online`

<!--en:0fd97653-->
1. [code] **Normas do gradiente e o limite.** ● A norma reportada por
   `policy_step_clip` é a de
   $\hat{\mathbf{g}} = \frac{1}{N} \sum_t \hat{A}_t\, \boldsymbol{\psi}_t$,
   em que $\hat{A}_t$ é o peso do ator — a vantagem de Monte Carlo normalizada
   de `mc_weight` e o erro TD bruto de `td_weight` — e
   $\boldsymbol{\psi}_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$.
   A última coluna de `runs` registra essa norma em cada atualização.
    1. Compare a norma mediana dos dois braços em `runs`. Trate os $N$
       termos como independentes e identicamente distribuídos e mostre que

       $$\mathbb{E}\big[\|\hat{\mathbf{g}}\|^2\big] = \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 + \frac{1}{N} \Big( \mathbb{E}\big[\|\hat{A}_t\, \boldsymbol{\psi}_t\|^2\big] - \big\|\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]\big\|^2 \Big).$$

       Separe o peso em seu sinal $\mathbb{E}[\hat{A}_t \mid s_t, a_t] - \mathbb{E}[\hat{A}_t \mid s_t]$
       e no restante, e mostre que apenas o sinal contribui para
       $\mathbb{E}[\hat{A}_t\, \boldsymbol{\psi}_t]$. O que uma parcela residual
       grande em um peso de variância unitária faz com a norma?
    1. No agente `freeze(0)`, extraia 50 lotes de oito episódios com
       `d2l.rollout`. Para cada lote, calcule a norma de
       `grad_vec(ac, b, d2l.standardize(w))` para o erro TD e para a
       vantagem de Monte Carlo `b.reward_to_go(gamma) - ac.value_np(b.obs)`,
       e repita o cálculo após permutar aleatoriamente cada vetor de pesos dentro do
       lote. Normalizar ambos os pesos remove a diferença de escala
       carregada pelo erro TD bruto de `td_weight`. O que a permutação
       remove? Como a norma de cada estimador se compara com a de sua
       versão permutada?
    1. Modifique o braço ator-crítico para registrar em cada lote o desvio padrão
       de `delta` (em `td_weight`) e a norma da variação nos
       parâmetros do ator produzida pelo passo (em `train`). Treine dez
       sementes sob três regras: como está escrito, com `clip=float('inf')` e
       com `d2l.standardize(delta)` como peso.
       Compare a variação dos parâmetros nas dez primeiras e nas cinquenta últimas
       atualizações sob cada regra e conte as execuções que caem abaixo de uma
       média móvel de 300 após terem atingido 475. Use os desvios padrão
       registrados e o escalonamento por coordenada do Adam para explicar por que
       normalizar um peso que encolhe em direção ao ruído do crítico pode prejudicar
       o final do treinamento, e o que o limite altera sob o Adam.
   :exlabel:`ex_actor-critic-gradient-norms`

<!--en:405ad163-->
1. [code] **Viés da GAE.** ● O problema
   :exref:`ex_actor-critic-why-baseline-argument-does` encontrou o viés do
   peso $\delta_t$ em termos do erro do crítico
   $e = \hat{V} - V^{\pi}$. Este problema estende o resultado a
   todo $\lambda$; considere episódios que terminam, com $e = 0$ no
   término e após ele.
    1. Mostre que

       $$\hat{A}^{\textrm{GAE}}_t = \sum_{l \geq 0} (\gamma \lambda)^l\, \delta^{\pi}_{t+l} - e(s_t) + (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, e(s_{t+k}),$$

       em que $\delta^{\pi}$ é o erro TD de $V^{\pi}$. Com o auxílio da
       proposição sobre o ótimo interior, conclua que o viés do
       termo do passo $t$ da estimativa do gradiente é
       $\mathbf{b}(\lambda) = (1 - \lambda) \sum_{k \geq 1} \gamma^k \lambda^{k-1}\, \mathbf{c}_k$
       com $\mathbf{c}_k = \mathbb{E}[e(s_{t+k})\, \boldsymbol{\psi}_t]$.
    1. Suponha que $\mathbf{c}_k = q^{k-1} \mathbf{c}_1$ para um vetor fixo
       $\mathbf{c}_1$ e algum $0 \leq q \leq 1$: a influência da ação
       sobre o erro do crítico em estados futuros decai geometricamente. Mostre que
       $\|\mathbf{b}(\lambda)\| / \|\mathbf{b}(0)\| = (1 - \lambda) / (1 - \gamma \lambda q)$,
       e avalie essa razão para os valores em `lams` com $\gamma = 0.99$,
       $q = 1$ e $q = 0.9$. Para cada um dos oito agentes da
       sondagem com política congelada, divida seu viés em cada $\lambda$ por seu viés
       em $\lambda = 0$ e compare os resultados com as razões previstas.
       Qual valor de $q$ se ajusta melhor? Se uma razão exceder $1$, o que isso indica sobre os
       vetores $\mathbf{c}_k$?
    1. Mantenha fixa a política de `freeze(0)` e continue ajustando apenas seu
       crítico: execute mais 50 lotes das passagens do crítico sem o
       passo do ator e repita a sondagem. Como o viés relativo e o
       $\lambda$ de menor erro em uma única extração se deslocam à medida que o crítico é
       ajustado por mais tempo em uma política fixa? O ótimo medido se desloca
       em direção a $\lambda = 0$, como prevê a proposição para um crítico
       exato?
   :exlabel:`ex_actor-critic-bias-of-gae`

<!--en:741da015-->
[Discussões](https://d2l.discourse.group/t/36801)

<!--en:f3cb366d-->
Métodos Ator–Crítico e Estimativa da Vantagem Generalizada<br>**erro TD como vantagem · críticos por semigradiente · compromisso entre viés e variância · retornos de n passos · varredura reversa da GAE**

<!--en:8e5f789f-->
::: {.slide title="Por Que Esperar o Fim de um Episódio Antes de Atualizar?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:2f0fa2b9-->
- **O gargalo de Monte Carlo:** ponderar por $\hat{G}_t - \hat{V}(s_t)$ aguarda o término do episódio e acumula alta variância de cauda ao longo de todos os passos restantes.

<!--en:e6f4c2ec-->
- **A síntese ator–crítico:** como $\hat{V}(s_{t+1})$ já prevê $\hat{G}_{t+1}$, substituímos a cauda amostrada pela predição do crítico — trocando a variância do restante do episódio pelo viés de um crítico jovem.

<!--en:3ad198c4-->
::: {.slide title="Fazendo Bootstrapping da Recompensa Restante com um Crítico"}

<!--en:fea45a4a-->
[A Vantagem TD]{.kicker}

<!--en:888d2dc6-->
Expandindo um passo da recorrência da recompensa restante $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$ e substituindo $\hat{G}_{t+1}$ por $\hat{V}(s_{t+1})$, transformamos o peso com subtração de baseline $\hat{G}_t - \hat{V}(s_t)$ no **erro de diferença temporal (TD)**:

<!--en:3b4151fc-->
**Término vs. truncamento:** o bootstrapping só é zerado quando `terminated` é verdadeiro ($\hat{V}(s_{\textrm{term}}) = 0$); em um corte `truncated` pelo limite de 500 passos, a haste não caiu e o valor futuro é não nulo.

<!--en:b86ae5e7-->
::: {.slide title="Rastreando uma Transição à Mão no CartPole"}

<!--en:21490583-->
[Intuição Concreta]{.kicker}

<!--en:afbbe55f-->
- **Crítico calibrado ($\hat{V}(s) = 100$):** sobreviver produz $\delta_t = 1 + 0.99(100) - 100 = 0$; deixar a haste cair (`terminated`) produz $\delta_t = 1 + 0 - 100 = -99$.

<!--en:bfd3b994-->
- **Crítico recém-inicializado ($\hat{V}(s) \approx 0$):** tanto sobreviver quanto cair produzem exatamente o mesmo erro TD positivo $\delta_t \approx +1$, sem ensinar nada ao ator até que o crítico o alcance.

<!--en:07d7b39a-->
::: {.slide title="Um Crítico Exato Produz uma Amostra Não Viesada da Vantagem"}

<!--en:014e75ac-->
[Fundamento Teórico]{.kicker}

<!--en:4c2babd6-->
- **O erro no estado atual se anula:** o erro $e(s_t) = \hat{V}(s_t) - V^\pi(s_t)$ depende apenas de $s_t$ e tem média zero no gradiente de política.

<!--en:eb24e44e-->
- **Acoplamento pelo próximo estado:** o erro $\gamma e(s_{t+1})$ depende da ação $a_t$ via $s_{t+1} \sim P(\cdot \mid s_t, a_t)$ e introduz viés na atualização do ator.

<!--en:22cb3ce7-->
::: {.slide title="Avaliação de Política por Semigradiente no Crítico"}

<!--en:ae66fdcb-->
[Mecânica do Crítico]{.kicker}

<!--en:cb73393c-->
- **Atualização de Bellman amostrada:** ajusta $\hat{V}_w(s_t)$ por regressão em direção ao alvo de um passo $y_t = r_t + \gamma \hat{V}_w(s_{t+1})$.

<!--en:4722814d-->
- **Por que semigradiente?** `td_target` bloqueia o gradiente através de $y_t$, de modo que as derivadas são tomadas apenas em relação à predição $\hat{V}_w(s_t)$.

<!--en:7cab5db0-->
::: {.slide title="Compromisso entre Viés e Variância em uma Cadeia de Dez Estados"}

<!--en:31238753-->
[Análise em Forma Fechada]{.kicker}

<!--en:fe1ab023-->
- Considere uma cadeia determinística de 10 estados ($s \to s+1$, ruído de recompensa $\sigma = 0.15$, $\gamma = 0.97$) na qual um crítico jovem apresenta erro decrescente $e(s) = 0.5(1 - s/9)^2$.

<!--en:698f5425-->
- Um alvo de $n$ passos amostra $n$ recompensas e faz bootstrapping no estado $n$:
  $$\textrm{Bias}(n) = \gamma^n e(n), \quad \textrm{Var}(n) = \sigma^2 \frac{1 - \gamma^{2n}}{1 - \gamma^2}$$

<!--en:6de3f706-->
- **Ótimo interior ($n = 4$):** $\textrm{MSE} = \textrm{Bias}^2 + \textrm{Var}$ cai de $0.17$ em $n=1$ para $0.10$ em $n=4$ e depois volta a subir para $0.17$ em $n=10$ (Monte Carlo).

<!--en:0b94c5ac-->
::: {.slide title="Duas Atualizações de Parâmetros Guiadas por um Único Escalar"}

<!--en:1f34cfe9-->
[O Laço Ator-Crítico]{.kicker}

<!--en:3c971ad6-->
- Cada transição $(s_t, a_t, r_t, s_{t+1})$ produz um único erro TD escalar $\delta_t = r_t + \gamma \hat{V}_w(s_{t+1}) - \hat{V}_w(s_t)$ que guia ambas as redes:
  $$w \leftarrow w + \alpha\, \delta_t\, \nabla_w \hat{V}_w(s_t)$$
  $$\theta \leftarrow \theta + \eta\, \delta_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$$

<!--en:d4471ad1-->
- **Requisito de duas escalas de tempo (Konda & Tsitsiklis, 2000):** se o ator se mover mais rápido do que o crítico, ele seguirá estimativas de valor defasadas; o crítico precisa atualizar-se mais rápido (`critic_steps = 20` passagens por lote) para acompanhar $V^{\pi_\theta}$.

<!--en:506d00e0-->
::: {.slide title="Limitando os Gradientes do Ator sob o Adam" only="pytorch"}

<!--en:f3cf294d-->
[Mecânica de Otimização]{.kicker}

<!--en:eca6a08f-->
Atualizamos o ator com erros TD brutos (não normalizados) enquanto limitamos a norma do gradiente em `grad_clip = 0.5`:

<!--en:7876bdac-->
**Por que usar $\delta_t$ bruto com o Adam?** À medida que o crítico converge, $\textrm{std}(\delta_t)$ encolhe de $\sim 3.0$ para $\le 0.1$ (sobretudo ruído do crítico). Como o Adam divide por uma média móvel longa dos gradientes ao quadrado ($\beta_2 = 0.999$), a redução dos erros TD brutos reduz naturalmente o tamanho de passo efetivo em $\sim 8\times$ perto do teto, ao passo que erros TD padronizados por lote amplificariam o ruído tardio do crítico.

<!--en:54ba8c42-->
::: {.slide title="Limitando os Gradientes do Ator sob o Adam" only="jax"}

<!--en:f3cf294d-2-->
[Mecânica de Otimização]{.kicker}

<!--en:eca6a08f-2-->
Atualizamos o ator com erros TD brutos (não normalizados) enquanto limitamos a norma do gradiente em `grad_clip = 0.5`:

<!--en:54bb5e53-->
::: {.slide title="Limitando os Gradientes do Ator sob o Adam (cont.)" only="jax"}

<!--en:f3cf294d-3-->
[Mecânica de Otimização]{.kicker}

<!--en:a6e0e4cb-->
`policy_step_clip` preenche o lote e executa o passo compilado com corte de gradiente:

<!--en:7876bdac-2-->
**Por que usar $\delta_t$ bruto com o Adam?** À medida que o crítico converge, $\textrm{std}(\delta_t)$ encolhe de $\sim 3.0$ para $\le 0.1$ (sobretudo ruído do crítico). Como o Adam divide por uma média móvel longa dos gradientes ao quadrado ($\beta_2 = 0.999$), a redução dos erros TD brutos reduz naturalmente o tamanho de passo efetivo em $\sim 8\times$ perto do teto, ao passo que erros TD padronizados por lote amplificariam o ruído tardio do crítico.

<!--en:e804c3f4-->
::: {.slide title="O Laço Ator-Crítico em Lote com TD Ajustado"}

<!--en:ce0f4436-->
[Implementação]{.kicker}

<!--en:a2775fc9-->
Cada atualização coleta um rollout de 8 episódios, reajusta o crítico por `critic_steps = 20` passagens contra alvos de um passo recém-recalculados (*TD ajustado*) e executa um passo do ator com corte de gradiente:

<!--en:54532a0e-->
::: {.slide title="Três Escolhas de Sistema no Ator-Crítico em Lote"}

<!--en:17e72255-->
[Decisões de Projeto]{.kicker}

<!--en:d0b6fb39-->
- **1. Reajustar o crítico *antes* de pontuar o ator:** as 20 passagens de TD ajustado sobre `b` rodam antes que $\delta_t$ seja avaliado, de modo que os pesos do ator carregam menos erro do crítico.

<!--en:2cccc504-->
- **2. Recalcular os alvos a cada passagem:** chamar `b.td_target` dentro do laço de 20 passos propaga a recompensa até 20 passos para trás por lote.

<!--en:56e1b092-->
- **3. $\delta_t$ bruto + teto de gradiente $0.5$:** evita amplificar o ruído tardio do crítico enquanto limita passos TD iniciais grandes sob o Adam.

<!--en:3af76e05-->
::: {.slide title="Pesos com Bootstrapping vs. Monte Carlo no CartPole"}

<!--en:5b1e3b8b-->
[Comparação Experimental]{.kicker}

<!--en:267a7970-->
- Para isolar apenas o efeito do peso, `mc_weight` concede ao REINFORCE exatamente as mesmas `critic_steps = 20` passagens de regressão e o mesmo teto de norma de gradiente `0.5`.

<!--en:0bd727e8-->
- Ao longo de 40 sementes, **REINFORCE + baseline** atinge um retorno de 450 primeiro em pelo menos 35 sementes, usando de $15\%$–$35\%$ menos passos de ambiente do que o ator-crítico de um passo.

<!--en:e7bfbeaf-->
- O teto de gradiente é acionado em $20\%$–$40\%$ das atualizações do ator-crítico (devido aos valores iniciais não normalizados de $\delta_t$) e em $0\%$ das atualizações do REINFORCE.

<!--en:5f53ab89-->
::: {.slide title="Por Que o Viés do Crítico Jovem Atrasa o Aprendizado Inicial no CartPole"}

<!--en:858fcfb2-->
[Análise Diagnóstica]{.kicker}

<!--en:6fbef916-->
- Medir ambos os pesos exatamente nas mesmas trajetórias confirma que a variância do erro TD é **de $25\times$ a $60\times$ menor** do que a variância da vantagem de Monte Carlo.

<!--en:8ffee643-->
- **Por que a menor variância não vence no CartPole?** A recompensa do CartPole é um valor determinístico $+1$ por passo, e o bootstrapping no corte de truncamento de 500 passos já elimina a variância da cauda infinita.

<!--en:0ab0bc99-->
- Com 8 episódios por lote, a variância de Monte Carlo já é controlável, ao passo que o **viés** do crítico jovem desvia as primeiras atualizações do ator.

<!--en:2585ca13-->
::: {.slide title="Interpolando Horizontes com Retornos de n Passos"}

<!--en:5780512f-->
[Retornos de Múltiplos Passos]{.kicker}

<!--en:c92004dd-->
- **Extremo $\lambda = 0$:** concentra todo o peso em $n = 1$, recuperando o erro TD de um passo $\delta_t$.

<!--en:b373039a-->
- **Extremo $\lambda \to 1$:** concentra todo o peso no retorno completo do episódio, recuperando $\hat{G}_t - \hat{V}(s_t)$.

<!--en:9642aee8-->
::: {.slide title="Telescopando o Retorno Lambda em Erros TD"}

<!--en:de057a66-->
[Dedução Matemática]{.kicker}

<!--en:51505bcf-->
- **Cancelamento telescópico:** cada vantagem de $n$ passos $\hat{G}^{(n)}_t - \hat{V}(s_t)$ colapsa em $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$ à medida que os termos internos $\pm \gamma^l \hat{V}(s_{t+l})$ se cancelam aos pares.

<!--en:8623aaa7-->
- **Soma geométrica:** o termo $\gamma^l \delta_{t+l}$ aparece em toda profundidade $n \ge l + 1$ com peso total $(1 - \lambda) \sum_{n > l} \lambda^{n-1} = \lambda^l$.

<!--en:1dbd3f4f-->
::: {.slide title="Estimativa da Vantagem Generalizada em Duas Linhas"}

<!--en:fc59d994-->
[Implementação da GAE]{.kicker}

<!--en:c3991695-->
Como $\hat{A}^{\textrm{GAE}}_t = \delta_t + \gamma\lambda\, \hat{A}^{\textrm{GAE}}_{t+1}$, a GAE é idêntica à função `backward_scan` usada para a recompensa restante no Capítulo §{num:chap_reinforcement_learning}, executada sobre $\delta_t$ com fator de desconto $\gamma\lambda$:

<!--en:1073e590-->
::: {.slide title="Varrendo Lambda em Execuções de Orçamento Curto no CartPole" layout="tight"}

<!--en:61fca2e0-->
[Varredura Empírica]{.kicker}

<!--en:3a816602-->
- Com a GAE, o crítico se ajusta ao **retorno $\lambda$** $G^\lambda_t = \hat{A}^{\textrm{GAE}}_t + \hat{V}(s_t)$; o ator usa vantagens padronizadas.

<!--en:b5a93611-->
- Com um orçamento curto (50 atualizações de 4 episódios, 5 sementes), estimadores fortemente baseados em bootstrapping ($\lambda = 0$ e $\lambda = 0.5$) estagnam em retornos medianos de $150$–$250$.

<!--en:3264577c-->
- Misturas de horizonte mais longo ($\lambda \in \{0.9, 0.95, 1.0\}$) alcançam cerca do dobro (medianas em torno de $350$–$450$), pois reduzir o peso do viés do crítico jovem compensa com folga o ruído extra das recompensas.

<!--en:3de8713a-->
::: {.slide title="Medindo o Viés e a Variância do Gradiente em Políticas Congeladas"}

<!--en:9d495338-->
[Sondagem com Política Congelada]{.kicker}

<!--en:0939109b-->
Para desacoplar a qualidade do estimador da dinâmica de treinamento, congelamos 8 agentes parcialmente treinados (após 40 atualizações), extraímos 200 lotes de 4 episódios cada e medimos o viés e a variância relativos do gradiente em relação à média de 200 lotes para $\lambda = 1$:

<!--en:3ebf2459-->
Entre os 8 agentes congelados, aumentar $\lambda$ de $0$ para $1$ leva o viés a $0$ enquanto eleva a variância em mais de $10\times$ (de forma mais abrupta entre $0.95$ e $1.0$, onde a meia-vida de $(\gamma\lambda)^l$ salta de $11$ passos para $69$ passos). O erro total $\textrm{Bias}^2 + \textrm{Var}$ é minimizado em **$\lambda \in [0.9, 0.95]$**.

<!--en:86023579-->
::: {.slide title="Por Que um Crítico Exato Torna Lambda = 0 Ótimo"}

<!--en:038d89f8-->
[Teoria vs. Prática]{.kicker}

<!--en:6408d0dd-->
- **Proposição (crítico exato $\hat{V} = V^\pi$):** como $\mathbb{E}[\delta_{t+l} \mid s_t, a_t, \delta_t, \dots, \delta_{t+l-1}] = 0$ para todo $l \ge 1$ pela propriedade de Markov, todos os termos cruzados se anulam e:
  $$\mathbb{E}\big[(\hat{A}^{\textrm{GAE}}_t)^2 \mid s_t, a_t\big] = \sum_{l=0}^{\infty} (\gamma\lambda)^{2l}\, \mathbb{E}\big[\delta_{t+l}^2 \mid s_t, a_t\big]$$
  que é estritamente minimizado em **$\lambda = 0$**. Assim, um ótimo interior ($\lambda \approx 0.95$) existe *unicamente* porque o crítico é imperfeito.

<!--en:b33bc58f-->
| Arquitetura do estimador | Estrutura de recompensas | Horizonte do episódio | Custo extra | Caso de uso canônico |

<!--en:4de61cbf-->
| **Crítico aprendido + GAE** | Recompensas densas por passo | Longo ou contínuo | Rede de valor + viés do crítico | Robótica, jogos, PPO (§{sec_ppo}) |

<!--en:568b29ad-->
| **Baseline de grupo (GRPO)** | Veredito terminal único | Conclusão única | $K$ rollouts paralelos por prompt | Raciocínio em LLMs com verificadores (§{sec_rl_sequences}) |

<!--en:b465137a-->
::: {.slide title="Teste de Conceitos: Erros TD, Horizontes da GAE e Viés do Crítico"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:6ad34534-->
Resolva estas três questões diagnósticas:

<!--en:b60050df-->
1. **Horizonte efetivo:** com $\gamma = 0.99$, após quantos passos $l$ o peso da GAE $(\gamma\lambda)^l$ decai para $0.5$ quando $\lambda = 0.95$ em comparação com $\lambda = 1.0$?

<!--en:3a8207d9-->
2. **Adaptação de cronograma:** no final de uma longa execução de treinamento, seu crítico $\hat{V}_w$ tornou-se quase exato em todos os estados visitados. Você deve aumentar $\lambda$ em direção a $1$ ou reduzi-lo em direção a $0$?

<!--en:d30eeb70-->
3. **Superestimação constante:** suponha que $\hat{V}(s) = V^\pi(s) + c$ para uma constante positiva $c > 0$ em todo estado não terminal (e $\hat{V} = 0$ nos estados terminais). O erro $\delta_t$ permanece não viesado?

<!--en:557b98b6-->
**Respostas:**

<!--en:41c1d72d-->
1. Meia-vida $l_{1/2} = \ln 2 / (-\ln(\gamma\lambda))$: para $\lambda = 0.95$ ($\gamma\lambda = 0.9405$), **$l_{1/2} \approx 11.3$ passos**; para $\lambda = 1.0$ ($\gamma\lambda = 0.99$), **$l_{1/2} \approx 69.0$ passos**.

<!--en:76939824-->
2. **Reduzir $\lambda$ em direção a $0$:** uma vez eliminado o viés do crítico, os erros TD futuros $\delta_{t+l}$ ($l \ge 1$) têm média condicional nula e apenas adicionam variância.

<!--en:213baf08-->
3. **Apenas em transições não terminais**, nas quais $\gamma c - c = (\gamma - 1)c$ independe do estado; em qualquer estado no qual uma ação corra risco de término ($e(s') = 0$), $+c$ enviesa o ator *contra* encerrar o episódio.

<!--en:0bda4151-->
::: {.slide title="Resumo: Estimadores de Vantagem ao Longo do Espectro TD–MC"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:50ad3804-->
| Estimador | Fórmula para o peso de vantagem $\hat{A}_t$ | Viés (quando $\hat{V} \neq V^\pi$) | Variância de amostra única | Exige episódio concluído? |

<!--en:75377a47-->
| **TD de um passo ($\lambda = 0$)** | $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ | **Máximo** ($\gamma \mathbb{E}[e(s_{t+1})]$) | **Mínima** ($1$ transição) | **Não** (totalmente online / 1 passo) |

<!--en:5cac73d6-->
| **Retorno de $n$ passos** | $\sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}(s_{t+n}) - \hat{V}(s_t)$ | Decai como $\gamma^n \mathbb{E}[e(s_{t+n})]$ | Cresce com o horizonte $n$ | **Não** (janela de $n$ passos à frente) |

<!--en:cd6d6114-->
| **GAE ($\lambda \in (0, 1)$)** | $\sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$ (`backward_scan`) | Ajustável via $1 - \lambda$ | Equilibrada em $\lambda \approx 0.95$ | Corte de segmento + bootstrapping |

<!--en:1e07a48a-->
| **Monte Carlo ($\lambda = 1$)** | $\hat{G}_t - \hat{V}(s_t) = \sum_{l=0}^{T-t-1} \gamma^l r_{t+l} - \hat{V}(s_t)$ | **Zero** (baseline exato) | **Máxima** (soma de toda a cauda) | **Sim** (ou corte por truncamento) |
