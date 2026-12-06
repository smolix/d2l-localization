<!--en:01465484-->
# Modelos Aprendidos e Planejamento

<!--en:8c8a5af5-->
O ator-crítico suave ergueu o pêndulo após poucos milhares de transições e usou cada transição da mesma maneira: como alvo de uma regressão para seu crítico, uma recompensa mais o valor descontado do próximo estado. Uma transição registra mais do que isso. Ela mostra como o pêndulo se moveu sob um determinado torque, e a física por trás desse movimento é a mesma em cada visita. Uma criança que foi empurrada em um balanço algumas vezes sabe dizer onde o balanço estará um instante depois e com que força empurrar para levá-lo mais alto. Poderia um agente aprender a física do pêndulo a partir de poucas centenas de passos e planejar sua subida, sem crítico e sem política?

<!--en:7dc05427-->
A :numref:`sec_qlearning` fez isso no lago. Ela contou as transições que havia observado em um modelo estimado e executou a iteração de valor sobre a estimativa, tratando-a como exata. A :numref:`sec_optimal_control` planejou nos estados contínuos do Pendulum diferenciando a física conhecida no iLQR e replanejando a cada passo com o controle preditivo baseado em modelo (MPC) de horizonte móvel. Quando a física é desconhecida, os estados contínuos do Pendulum não podem ser contados, de modo que a regressão toma o lugar da contagem: uma rede aprende a prever o próximo estado e a recompensa a partir do estado atual e do torque. A busca em horizonte móvel toma o lugar da iteração de valor ou do iLQR: o agente experimenta muitas sequências de torques dentro do modelo aprendido e executa o primeiro torque da melhor delas. A arquitetura Dyna de Sutton combinou um modelo aprendido com planejamento em 1990 :cite:`Sutton.1990`, e modelos de redes neurais explorados dessa maneira controlam robôs simulados a partir de poucos minutos de experiência :cite:`Nagabandi.Kahn.Fearing.ea.2018`.

<!--en:ae482f38-->
Um modelo permite que um agente use computação no lugar de experiência: cada passo real pode ser seguido por milhares de passos imaginados. Uma busca também pode partir do que uma política propõe e ensinar seu resultado de volta à política. AlphaZero e MuZero aprenderam a jogar jogos de tabuleiro acima da força humana dessa forma :cite:`Silver.Hubert.Schrittwieser.ea.2018,Schrittwieser.Antonoglou.Hubert.ea.2020`, e a busca guiada por uma política aprendida é uma das maneiras pelas quais modelos de linguagem gastam computação extra em tempo de teste. Nesta seção, ajustamos um modelo do Pendulum a partir de um único episódio aleatório, medimos como seus erros crescem ao longo de um plano, planejamos com ele e transformamos a busca em uma política melhor. Uma pergunta nos acompanha do início ao fim: até que distância de seus dados se pode confiar em um modelo?

<!--en:b0da4cc8-->
## Um Modelo de Dinâmica a Partir de Dados

<!--en:150b2515-->
### Regressão no Lugar de Contagem

<!--en:451c1594-->
O Pendulum (`Pendulum-v1`) é o benchmark de controle contínuo introduzido com física conhecida na :numref:`sec_optimal_control` e abordado sem modelo na :numref:`sec_deeprl` e na :numref:`sec_sac`. Um pêndulo pende de um pivô motorizado; o estado é $s = (\cos\vartheta, \sin\vartheta, \dot\vartheta)$, em que $\vartheta$ é o ângulo em relação à vertical superior, e a ação é um torque $a \in [-2, 2]$. Cada passo fornece a recompensa $-(\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,a^2)$, com $\vartheta$ reduzido a $[-\pi, \pi]$, e um episódio dura 200 passos. Um pêndulo parado na parte inferior perde $\pi^2 \approx 9.9$ por passo, cerca de $2{,}000$ por episódio; torques aleatórios perdem cerca de $900$ a $1{,}700$; um controlador que ergue o pêndulo e o equilibra cruza a marca de $-200$ da :numref:`sec_optimal_control` e da :numref:`sec_deeprl`, perdendo entre zero e algumas centenas, dependendo de onde começa.

<!--en:fa3f4188-->
Um *modelo* do ambiente prevê o que o ambiente faz. Escrevemos $\hat f_\phi$ para uma rede com parâmetros $\phi$ que mapeia um estado e uma ação para uma previsão do próximo estado e da recompensa,

<!--en:95d23be1-->
No lago, o modelo era uma tabela de frequências, e cada elemento era estimado apenas a partir das visitas ao seu próprio par estado-ação. Uma rede compartilha seus parâmetros entre estados, de modo que uma transição em um dado ângulo também ensina ao modelo sobre ângulos próximos. Ajustamos a rede por mínimos quadrados sobre as transições armazenadas $(s_i, a_i, r_i, s'_i)$,

<!--en:44ff6cca-->
O ajuste pede ao modelo que reproduza o próximo estado e a recompensa registrados em cada transição armazenada. Com uma tabela no lugar da rede, o minimizador em cada par seria a média dos resultados ali observados: o modelo contado da :numref:`sec_qlearning`, reduzido à sua média. O Pendulum é determinístico, logo o resultado médio é o próprio resultado. Um ambiente estocástico precisaria de um modelo de toda a distribuição de próximos estados, tal como as contagens forneciam no lago.

<!--en:bfa29d98-->
Duas escolhas tornam a regressão fácil. A rede prevê a variação de estado $s' - s$ em vez do próprio $s'$, porque em um passo de 0.05 segundo o pêndulo se move apenas um pouco, e a variação é a parte que vale a pena aprender. Além disso, cada coordenada de entrada e de alvo é padronizada para média zero e variância um sobre os dados armazenados, porque as coordenadas vivem em escalas diferentes: o cosseno e o seno estão em $[-1, 1]$, a velocidade angular em $[-8, 8]$ e a recompensa em cerca de $[-16, 0]$. Sem padronização, os mínimos quadrados ajustariam sobretudo a recompensa.

<!--en:5624b82a-->
As configurações para toda a seção vêm primeiro: o limite de torque $c = 2$, a profundidade $n = 25$ de um plano, o número de planos candidatos que a busca experimenta, o número de passos de Adam por ajuste do modelo, o número de sementes e a semente que fixa os estados iniciais do nosso teste.

<!--en:e857c11e-->
Os dados vêm de episódios completos. `run_episode` atua em um *ambiente vetorial*, o contêiner do gymnasium que avança várias cópias do Pendulum em sincronia, de modo que uma única chamada pode executar um controlador a partir de dez estados iniciais simultaneamente. Um controlador é qualquer função de um lote de observações para um lote de ações, e `random_controller` retorna um controlador que sorteia torques uniformemente aleatórios. `score` executa um controlador por um episódio a partir de dez inícios fixos, os das sementes de ambiente 1000 a 1009, e retorna o retorno médio; esse é o teste usado para todos os controladores nesta seção. As transições vão para um `d2l.ReplayBufferC`, o buffer de replay da :numref:`sec_sac` com uma coluna de ações em ponto flutuante. Aqui ele serve apenas como um depósito de arrays; nunca amostramos lotes dele.

<!--en:43d31f38-->
`model_data` transforma as transições armazenadas nas entradas $(s, a)$ e nos alvos $(s' - s, r)$ da regressão, juntamente com suas médias e seus desvios padrão.

<!--en:10d38d0b-->
`DynamicsModel` é um perceptron multicamadas com duas camadas ocultas de 64 unidades e a ativação suave SiLU (:numref:`sec_mlp`). Ele guarda as estatísticas de padronização como parte de seu estado, ao lado de seus parâmetros; sua passagem direta padroniza a entrada, desfaz a padronização da saída e soma a variação prevista ao estado. `fit_model` recalcula as estatísticas a partir de todos os dados armazenados e, em seguida, executa passos de Adam em minilotes de 256 transições. Seu otimizador é criado uma única vez junto com o modelo, em `make_model`, de modo que cada ajuste posterior continua a partir dos parâmetros anteriores em vez de recomeçar do zero.

<!--en:53897f86-->
As camadas são `d2l.Linear`, a inicialização usada para todas as redes em JAX nestes dois capítulos (:numref:`sec_deeprl`). As estatísticas ficam em uma `nnx.Variable`, de modo que as funções compiladas abaixo leem seus valores atuais após cada reajuste. `model_step` é um passo compilado de Adam, e `nnx.cached_partial` vincula o modelo e o otimizador a ele uma vez por ajuste.

<!--en:e7b6e9e3-->
Coletamos um episódio de torques aleatórios a partir da semente 0 e ajustamos o modelo às suas 200 transições:

<!--en:301912b6-->
O episódio aleatório perde cerca de mil, e a perda ao final do ajuste é uma pequena fração da variância dos alvos, que vale um em unidades padronizadas.

<!--en:ce341011-->
### Um Passo à Mão

<!--en:ff6286ea-->
Uma perda de treinamento pequena não nos diz o que o modelo prevê. Examinamos uma transição do episódio nas unidades do problema. `rollout_model` passa um estado e uma sequência de ações pelo modelo, fazendo de cada estado previsto a entrada do passo seguinte; com uma única ação, trata-se de uma única previsão.

<!--en:a5172b7b-->
`rollout_model` executa os passos com `jax.lax.scan` na função compilada `_rollout_model`, que é compilada uma vez para cada forma de suas entradas, e a seção a chama com apenas algumas formas; os resultados retornam como arrays NumPy, tal como na outra aba.

<!--en:035c72d7-->
No passo 100, o pêndulo está em $\vartheta = \operatorname{atan2}(-0.3394, -0.9407) = -2.795$ radianos, a cerca de $160$ graus da vertical superior, e oscila a $5.69$ radianos por segundo enquanto o torque é quase zero. A recompensa é $-(2.795^2 + 0.1 \cdot 5.690^2 + 0.001 \cdot 0.08^2) = -11.05$, conforme impresso. Nos 0.05 segundos de um passo, o ângulo avança para $\operatorname{atan2}(-0.5789, -0.8154) = -144.6$ graus, cerca de $5.6 \times 0.05 = 0.28$ radiano ou 16 graus, e o modelo prevê esse deslocamento com erro inferior a uma fração de grau. Sua recompensa erra por menos de três décimos. Um passo é fácil: é uma pequena correção de um estado que acabou de ser mostrado ao modelo.

<!--en:8c5fef1b-->
### Erro Cumulativo

<!--en:65586f12-->
Um plano precisa de mais de um passo. Para avaliar uma sequência de torques, o modelo deve prever 25 passos à frente, e do segundo passo em diante sua entrada é sua própria previsão anterior. O modelo foi treinado apenas em estados verdadeiros, nunca em seus próprios estados ligeiramente errados, de modo que um erro em um passo altera a entrada do seguinte: um pequeno erro no ângulo altera o torque exercido pela gravidade, o que altera a velocidade, o que altera ainda mais o ângulo. Medimos isso com rollouts em *malha aberta* (open-loop), que seguem as ações registradas em um episódio enquanto o modelo prevê os estados, e comparamos o ângulo previsto após $k$ passos com o ângulo registrado.

<!--en:6cef5db4-->
`kstep_error` inicia um rollout em cada passo de um episódio que deixe 25 passos antes do final e informa a raiz do erro quadrático médio do ângulo após $k = 1, 5, 10, 25$ passos, reduzido de modo que $+179$ e $-179$ graus distem dois graus entre si.

<!--en:2ff95cda-->
Para cada uma de cinco sementes, ajustamos um modelo a um episódio aleatório e o testamos em um segundo episódio aleatório da mesma semente:

<!--en:fc41ee12-->
Em todas as sementes, o erro após dez passos é várias vezes o erro após um passo, e após um passo ele é uma fração de grau na maioria das sementes. Após 25 passos, o erro depende da semente, mas nesses episódios retidos para teste ele permanece abaixo de cerca de 20 graus: sob torques aleatórios, o pêndulo continua oscilando perto da parte inferior, por onde o episódio de treinamento também passou. Voltaremos a essa ressalva depois que o planejador tiver levado o pêndulo para outra região.

<!--en:65d58b37-->
A profundidade de um plano é um controle ajustável como o $n$ dos retornos de $n$ passos na :numref:`sec_actorcritic`. Um plano mais profundo enxerga consequências mais distantes de um torque; erguer o pêndulo exige algumas dezenas de passos, e um plano que termina antes de o pêndulo subir não consegue distinguir uma boa sequência de impulsos de uma ruim. Contudo, cada passo adicional soma o erro do modelo à previsão. Usamos $n = 25$ passos, 1.25 segundo, e o exercício :exref:`ex_model-based-horizon` varia esse controle.

<!--en:e5bcc74d-->
## Planejando no Modelo

<!--en:c176557c-->
### Disparo Aleatório

<!--en:e4f32593-->
Dentro do modelo, testar uma sequência de torques custa apenas algumas multiplicações de matrizes e nenhum passo real. A busca mais simples usa isso diretamente. Suponha que o pêndulo esteja parado na parte inferior. Sorteamos cinco sequências aleatórias de 25 torques, executamos o rollout de cada uma no modelo ajustado acima e somamos suas recompensas previstas:

<!--en:f47fca04-->
Ficar parado na parte inferior por 25 passos perderia cerca de $25 \times 9.9 \approx 247$, e as cinco previsões ficam bem acima disso e a poucos pontos umas das outras. A última coluna reproduz as mesmas cinco sequências no ambiente real a partir do mesmo estado. Elas perdem entre 223 e 242: balançar o pêndulo um pouco para longe do fundo economiza entre 5 e 24 pontos em comparação com ficar parado, e não os 60 a 80 pontos que o modelo prevê. O modelo é otimista demais em 40 a 70 pontos em todas as sequências. A causa provável é a cobertura. No episódio aleatório, o pêndulo passou rapidamente pelo fundo, de modo que o modelo nunca o viu quase parado ali, e suas recompensas para esse estado são altas demais. Ainda assim, a sequência com o maior retorno previsto também é a melhor das cinco no ambiente real, e escolher entre candidatas exige apenas sua ordenação, não seus valores. Entre as cinco, escolheríamos essa sequência e aplicaríamos seu primeiro torque. Até que ponto se pode confiar no modelo já é a questão neste menor caso: aqui seus valores estão errados, e sua escolha está certa.

<!--en:42f34c92-->
Isso é o *disparo aleatório* (random shooting): sortear muitas sequências candidatas $(a_0^{(j)}, \ldots, a_{n-1}^{(j)})$, prever seus retornos

<!--en:4916ff17-->
em que $\hat r_t^{(j)}$ é a recompensa do modelo no passo $t$ da candidata $j$, e manter a melhor. A soma não tem desconto, pois ao longo de 25 passos com $\gamma = 0.99$ um desconto alteraria os pesos em no máximo cerca de um quinto. Apenas o primeiro torque da melhor sequência é executado. No passo seguinte, o agente observa o estado real e planeja novamente a partir dali. Esse é o *controle preditivo baseado em modelo* (MPC) de horizonte móvel da :numref:`sec_optimal_control`, que planejava com as equações de movimento conhecidas do pêndulo; aqui a busca ocorre dentro do modelo aprendido $\hat f_\phi$. Replanejar a cada passo impede que os erros do modelo se acumulem ao longo da trajetória executada, porque a próxima observação real substitui a previsão antes que seus erros possam se compor; os erros nos passos finais de um plano ainda influenciam qual primeiro torque vence.

<!--en:197007b4-->
`plan` realiza isso para um lote de $B$ estados de uma só vez. Ela perturba um plano dado para cada estado com ruído gaussiano em 500 candidatos, mantém o próprio plano dado como um deles, limita os torques a $[-c, c]$, executa o rollout de todos os candidatos com `rollout_model` e retorna a melhor sequência de cada estado junto com seu retorno previsto. Como o plano dado é um dos candidatos, o plano retornado nunca tem retorno previsto menor do que o plano do qual partiu. Uma ação custa $500 \times 25 = 12{,}500$ avaliações do modelo.

<!--en:66b8cddb-->
### Partidas a Quente

<!--en:bbb23120-->
De qual plano a busca deve partir? Sem nenhum conhecimento prévio, ela sortearia novas sequências aleatórias a cada passo. Isso descarta o plano encontrado um passo antes, que presumivelmente era bom, e obriga a busca a reencontrar uma subida entre 500 sequências aleatórias a cada passo. Torques consecutivos vêm então de planos sem relação entre si. Uma *partida a quente* (warm start) reutiliza o plano anterior: seu primeiro torque acabou de ser executado, de modo que os 24 restantes são deslocados um passo para a frente, um torque nulo é acrescentado ao final e a busca perturba esse plano deslocado. Assim, um bom plano é encontrado uma vez e refinado de passo em passo. A :numref:`fig_rl_model_planning` mostra um passo dessa busca.

<!--en:d1088e90-->
![Planejamento em um modelo aprendido por disparo aleatório com partida a quente. (a) No estado $s_t$, sequências de ações candidatas sorteadas em torno do plano anterior deslocado em um passo (tracejado) passam por rollout em $\hat f_\phi$ por 25 passos e são pontuadas pela soma das recompensas previstas (números à direita); apenas a primeira ação da melhor sequência (azul) é executada. (b) O próximo estado real difere um pouco do previsto (círculo aberto), e o planejador recomeça a partir dele, em torno do melhor plano de (a) deslocado em um passo. (c) O erro em malha aberta do modelo cresce com o horizonte, uma razão para replanejar a cada passo. O eixo vertical e as pontuações vêm de um modelo unidimensional esquemático, não do Pendulum; uma pontuação soma as recompensas de cada passo, incluindo custos de velocidade e torque, de modo que a sequência que termina mais perto da vertical nem sempre obtém a melhor pontuação.](../img/mdl-rl-model-planning.svg)

<!--en:47f308e4-->
`mpc` constrói um controlador desse tipo a partir de um modelo. Os planos ficam no fechamento (closure) do controlador, um por ambiente, criados em sua primeira chamada; a perturbação tem desvio padrão igual ao limite de torque, $c = 2$. Em execuções separadas com cinco sementes, avaliadas em outro conjunto de dez inícios, comparamos esse controlador com um planejador que sorteia 500 novas sequências uniformemente aleatórias a cada passo. Após 600 passos reais, o planejador com partida a quente obteve pontuação entre cerca de $-115$ e $-155$ em todas as execuções, e o planejador sem memória entre cerca de $-165$ e $-555$; após 1000 passos reais, o planejador sem memória ainda era de 40 a 110 pontos pior em todas as sementes.

<!--en:68067265-->
### Subida em Poucos Episódios

<!--en:b48ae6e1-->
De quantos passos reais o planejador precisa? `mpc_run` começa com um episódio aleatório. Em seguida, por três vezes, reajusta o modelo em todos os dados coletados até ali, avalia o planejador nos dez inícios de teste e executa um episódio com o planejador para coletar mais dados; seguem-se um último reajuste e uma última avaliação. As pontuações medem, portanto, o planejador construído a partir de 200, 400, 600 e 800 passos reais.

<!--en:152d9293-->
A saída impressa mostra os retornos dos quatro episódios coletados e as quatro pontuações, para cinco sementes:

<!--en:9b123c58-->
O que é uma boa pontuação? A partir dos dez inícios de teste, um controlador que ergue e equilibra o pêndulo perde quase nada no início mais próximo do topo e cerca de 250 a 320 em cada um dos cinco inícios próximos do fundo, cerca de 170 em média. O ator-crítico suave da :numref:`sec_sac`, com seu ator guloso avaliado da mesma maneira após cada episódio, estabiliza perto de $-170$ e atinge $-200$ pela primeira vez após cerca de 5000 a 7500 passos com uma atualização por passo.

<!--en:b7e9e816-->
Após 600 passos reais, três episódios, o planejador pontua entre cerca de $-165$ e $-215$ em todas as execuções, perto daquele patamar, e após 800 passos entre cerca de $-170$ e $-195$. Ele atinge $-200$ pela primeira vez após 200 a 800 passos reais, e até 600 na maioria das execuções. Em três das cinco sementes, o modelo de apenas um episódio aleatório já produz um planejador que pontua entre cerca de $-175$ e $-340$, bem distante dos $-1{,}000$ ou menos da política aleatória. Nas outras duas, sementes 3 e 4, o primeiro planejador falha, com pontuação próxima de $-1{,}500$; seus primeiros um ou dois episódios também falham e, após 600 passos reais, o mesmo planejador tem sucesso.

<!--en:1d277183-->
### Cobertura

<!--en:4cb692f6-->
As duas sementes lentas são aquelas cujo episódio aleatório mais perdeu, cerca de $1{,}500$ e $1{,}700$: os torques aleatórios nunca levantaram o pêndulo acima da horizontal. Tomamos o modelo ajustado àquele único episódio aleatório de cada semente, como na tabela de erros acima, e o testamos ao longo dos próprios episódios do planejador em vez de um segundo episódio aleatório:

<!--en:3f583262-->
Nas sementes 0 a 2, os erros ao longo dos episódios do planejador começam tão pequenos quanto nos dados aleatórios, uma fração de grau após um passo, e crescem até dezenas de graus após 25 passos. Esses episódios passam a maior parte do tempo perto da posição vertical superior, onde o pêndulo é instável e um pequeno erro no ângulo previsto decide para que lado ele cai. Nas sementes 3 e 4, o erro já é de vários graus após um único passo e de dezenas de graus após cinco. O modelo é preciso onde seus dados estiveram e errado fora dali. No lago, um par nunca tentado parecia sem valor para o modelo contado; aqui a rede extrapola para o semicírculo superior que nunca viu, e sua extrapolação está errada. As tentativas fracassadas do planejador são o que corrige isso: uma tentativa de erguer o pêndulo, mesmo malsucedida, leva-o mais alto do que os torques aleatórios levaram e registra o que acontece lá. No reajuste seguinte, o modelo dispõe de dados desses estados, e o plano construído sobre ele funciona. O planejador explora sem nenhuma regra explícita de exploração, porque vai aonde o modelo promete recompensa e o modelo é corrigido onde quer que estivesse errado.

<!--en:81281258-->
### O Custo de um Passo Real

<!--en:3fe68179-->
O planejador atinge $-200$ pela primeira vez após 200 a 800 passos reais. Na mesma métrica, a média sobre os dez inícios de teste, o ator-crítico suave atinge $-200$ pela primeira vez após cerca de 5000 a 7500 passos reais com um passo de gradiente por passo de ambiente, e após cerca de 1600 a 4000 com dez passos de gradiente por passo de ambiente. Essas são execuções do código da :numref:`sec_sac`, com temperatura aprendida, cinco sementes por configuração, e as contagens incluem seus primeiros mil passos de aquecimento aleatório. No eixo de passos de ambiente, o planejador precisa de cerca de dez vezes menos que o primeiro e algumas vezes menos que o segundo.

<!--en:15ef39a8-->
O outro eixo é a computação. Cada ação do planejador é uma busca: 12 500 avaliações do modelo, alguns milissegundos em um núcleo de CPU para esta rede pequena, e cada episódio acrescenta um reajuste de mil passos de Adam. O ator-crítico suave executa um ou dez passos de gradiente de três redes pequenas por passo real, e agir exige apenas uma passagem direta de seu ator. Um robô real também precisa concluir a busca dentro de seu período de controle, aqui 0.05 segundo. O modelo não torna o aprendizado gratuito. Ele transfere o custo da experiência, que é escassa em um robô, para a computação, que é escassa no controlador do robô.

<!--en:4d849b71-->
## Busca como Melhoria de Política

<!--en:15c62343-->
### Busca Inicializada pelo Ator

<!--en:017481e2-->
O planejador não tem política. Cada ação exige uma busca completa, e nada do que ela encontra é lembrado exceto por meio do modelo e do plano deslocado do último passo. Uma rede de política agiria com uma única passagem direta e generalizaria entre estados, mas precisa ser treinada, e a :numref:`sec_sac` precisou de milhares de passos para treinar uma por meio de um crítico. A busca pode treinar a política em seu lugar?

<!--en:9613b242-->
Inicie a busca a partir do próprio plano da política. Seja o ator uma rede que mapeia um estado em um torque, $\bar a_\theta(s)$. No modelo, o plano do ator a partir do estado $s$ é a sequência de torques que ele escolhe ao longo de sua própria trajetória prevista: $a_0 = \bar a_\theta(s)$, $\hat s_1$ obtido de $\hat f_\phi(s, a_0)$, $a_1 = \bar a_\theta(\hat s_1)$, e assim por diante por $n$ passos. `actor_plan` calcula esse plano para um lote de estados. `improve` entrega esse plano a `plan` no lugar do plano anterior deslocado, com os mesmos 500 candidatos e a mesma perturbação, e retorna o primeiro torque do melhor candidato.

<!--en:28d65407-->
Como o próprio plano do ator é um dos candidatos, a busca retorna uma ação cujo plano tem retorno previsto pelo menos tão alto quanto o do plano do ator. Sob o modelo e ao longo de $n$ passos, a busca inicializada por uma política nunca é pior do que a política. Esse é o passo guloso da iteração de política na :numref:`subsec_vi_policy_iteration`, que escolhia em cada estado uma ação pelo menos tão boa quanto a da política atual, julgada pelos próprios valores da política; aqui o juiz é a previsão do modelo ao longo dos próximos 25 passos. A garantia vale apenas dentro do modelo e apenas ao longo do horizonte. Um modelo errado pode certificar uma ação pior, e um plano que termina após 25 passos não consegue avaliar o que acontece depois.

<!--en:65cc1a75-->
### Destilação para o Ator

<!--en:3fce70ae-->
Se a busca melhora o ator, podemos treinar o ator para imitar a busca. Trata-se da clonagem de comportamento da :numref:`sec_imitation` tendo a busca como especialista: rotulamos estados com `improve` e fazemos a regressão do torque do ator sobre os rótulos com erro quadrático, já que o torque é contínuo. O ator é `d2l.SquashedGaussianPolicy` da :numref:`sec_sac`, uma rede de duas camadas cuja média gaussiana é comprimida por $c \tanh$ para o intervalo de torque; treinamos apenas sua média comprimida $\bar a_\theta(s) = c \tanh \mu_\theta(s)$, sendo $\mu_\theta$ a média gaussiana como lá, que é o que seu método `act_greedy` retorna. `make_actor` constrói o ator com seu otimizador Adam, e `distill` executa 1000 passos de Adam dessa regressão.

<!--en:9f7a3491-->
`distill_step` é um passo compilado de Adam da regressão, vinculado ao ator e ao seu otimizador uma vez por chamada de `distill` por `nnx.cached_partial`, assim como `model_step` foi vinculado ao modelo.

<!--en:1da91b95-->
Cada rodada de `search_and_distill` (:numref:`fig_rl_search_distill`) reajusta o modelo, rotula com a busca 200 estados armazenados sorteados aleatoriamente, destila esses rótulos para o ator e coleta um episódio real agindo com a busca. Apenas os rótulos da rodada atual treinam o ator; os rótulos de rodadas anteriores não são mantidos. Agir com a busca torna cada episódio tão bom quanto o modelo e o ator atuais permitem, de modo que os dados alcançam os estados que um bom controlador visita. Com uma rede que também prevê o valor de cada estado, uma busca em árvore sobre lances discretos e um buffer que guarda os alvos da busca ao longo de muitas partidas, esse laço de agir com busca, rotular e destilar é o laço do AlphaZero.

<!--en:1ac764e7-->
![Uma rodada de busca e destilação. O modelo é reajustado em todas as transições armazenadas; a busca, inicializada pelo ator, rotula 200 estados armazenados; o ator é ajustado por regressão a esses rótulos; e um episódio real, coletado agindo com a busca, fornece novas transições para a próxima rodada.](../img/mdl-rl-search-distill.svg)

<!--en:38abf4f6-->
O laço registra a cada rodada o retorno do episódio coletado com a busca e a pontuação do ator sozinho, agindo sem busca alguma; ao final, avalia a atuação com busca nos dez inícios. As duas curvas medem coisas diferentes. A primeira corresponde a um episódio de treinamento por rodada, partindo de onde quer que esse episódio comece, de modo que ela varia tanto com o estado inicial quanto com o agente; um único início difícil aparece como uma queda. A segunda é a média sobre os dez inícios de teste, a pontuação usada em todo o restante desta seção.

<!--en:a6e5b741-->
Oito rodadas partem de um episódio aleatório, de modo que o ator da rodada $r$ viu $200 r$ passos reais. Executamos três sementes e traçamos a mediana com a amplitude entre sementes:

<!--en:76c85a93-->
### Rodadas de Busca e Destilação

<!--en:371312e0-->
Agindo com a busca, o agente ergue o pêndulo em duas ou três rodadas em cada uma das três execuções mostradas e, após oito rodadas, pontua entre cerca de $-185$ e $-245$ nos dez inícios, perto do planejador com partida a quente acima na maioria das execuções. O ator sozinho melhora em todas as execuções, passando de cerca de $-900$ a $-1{,}600$ após a primeira rodada para cerca de $-190$ a $-1{,}100$ após a oitava, mas sua pontuação pode cair centenas de pontos de uma rodada para a seguinte. A rede aprendeu parte do que a busca sabe; agindo sozinha, ela fica aquém.

<!--en:889cc4d8-->
Essas execuções não mostram por que ela fica aquém, e três causas são candidatas. A primeira é a mudança de distribuição que a :numref:`sec_imitation` mediu no lago. Os rótulos são sorteados a partir dos estados armazenados e, exceto pelo episódio aleatório, esses são estados visitados pela busca. Um ator que imita a busca de forma imperfeita deriva, quando age sozinho, para estados com poucos rótulos, onde seus erros se acumulam. O DAgger (:numref:`subsec_il_dagger`) corrigiu isso no lago rotulando os próprios estados do aprendiz. A segunda é o tamanho do conjunto de treinamento: cada rodada treina o ator em 200 rótulos novos e descarta os anteriores, ao passo que o DAgger agrega seus rótulos ao longo de todas as rodadas e o AlphaZero mantém os alvos da busca em um buffer. A terceira são os próprios rótulos: cada um é o primeiro torque do melhor entre 500 candidatos aleatórios, um alvo ruidoso. O exercício :exref:`ex_model-based-dagger` separa as duas primeiras causas. O AlphaZero também faz busca em tempo de teste, de modo que sua rede só precisa tornar bom o ponto de partida da busca. A busca e a rede passam então a melhorar uma à outra: um ator melhor inicializa uma busca melhor, e uma busca melhor ensina o ator.

<!--en:ba12708c-->
### Transições Imaginadas como Dados

<!--en:8fc44cdd-->
Um modelo também pode alimentar um aprendiz que não tem planejador. O Dyna :cite:`Sutton.1990` intercala passos reais com atualizações sobre transições amostradas do modelo, e a otimização de política baseada em modelo (MBPO) :cite:`Janner.Fu.Zhang.ea.2019` faz isso para o ator-crítico suave: a cada poucas centenas de passos, reajusta-se o modelo, executa o rollout do ator atual no modelo por alguns passos a partir de estados do buffer de replay e preenche a maior parte de cada lote de treinamento com essas transições imaginadas (:numref:`fig_rl_branched_rollouts`). Os dados imaginados são tão abundantes quanto a computação permitir. Os erros do modelo, porém, entram nos alvos do crítico, e rollouts curtos são a forma como o MBPO limita o erro cumulativo medido acima.

<!--en:433be11a-->
![Rollouts ramificados, desenhados esquematicamente. Rollouts imaginados curtos (laranja, tracejado), aqui de três passos de modelo cada um, partem de estados reais no buffer de replay (azul), de modo que o erro do modelo, a faixa sombreada, acumula-se ao longo de apenas alguns passos. Um rollout imaginado longo a partir do primeiro estado (cinza, pontilhado) afasta-se dos dados.](../img/mdl-rl-branched-rollouts.svg)

<!--en:67e3c977-->
Isso reduz os passos reais no Pendulum? Executamos o ator-crítico suave com temperatura fixa em 0.2, dez passos de gradiente por passo de ambiente e lotes compostos por 5% de transições reais e 95% de transições imaginadas provenientes de rollouts de três passos, reajustando o modelo a cada 250 passos. Ao longo de cinco sementes, seu ator guloso atingiu pontuação de $-200$ ou melhor pela primeira vez após 1500 a 3000 passos; sem o modelo, com as mesmas dez atualizações por passo, levou de 1500 a 2500. Essas execuções usaram outro conjunto de dez inícios fixos, a partir dos quais um bom controlador perde menos do que nos nossos, razão pela qual chegam a $-200$ mais cedo do que as execuções citadas acima. Com a mesma razão de atualizações, as transições imaginadas não reduziram os passos reais. Grande parte do ganho do MBPO sobre o ator-crítico suave com uma atualização por passo pode vir das atualizações extras por passo real, que o replay fornece sem modelo; um aprendiz livre de modelo com alta razão de atualizações e um comitê de críticos para controlar a superestimação causada por tais razões igualou a eficiência amostral do MBPO :cite:`Chen.Wang.Zhou.ea.2021`. O exercício :exref:`ex_model-based-dyna` repete a comparação. Um modelo ajuda sobretudo onde esta seção o utilizou: para olhar à frente antes de agir e para transformar a busca em uma política. Comitês de modelos que sabem onde estão incertos, modelos de um estado latente aprendido e buscas que terminam em um valor aprendido levam essas ideias adiante; a :numref:`sec_deep_rl-further-reading` os descreve.

<!--en:771073f7-->
Já sabemos ajustar um modelo da dinâmica a partir de poucas centenas de passos, planejar por meio dele e ensinar a uma política o que a busca encontra. Cada passo confiava no modelo apenas por onde seus próprios episódios haviam passado e apenas por 25 passos, podendo testar essa confiança agindo e reajustando. A :numref:`sec_offline` retira a ação: os dados são um registro fixo, e nada que um modelo ou uma função valor prometa além desse registro pode ser verificado.

<!--en:30ac03ff-->
## Resumo

<!--en:ff792294-->
Uma transição registra como o ambiente se move, e uma rede ajustada às transições por mínimos quadrados, $\hat f_\phi(s, a) \to (\hat s', \hat r)$, estende o modelo contado do lago a estados contínuos. Seus erros em um passo são pequenos, mas acumulam-se ao longo de um rollout e são grandes onde quer que os dados nunca tenham chegado. O controle preditivo baseado em modelo busca sequências de torques no modelo, executa o primeiro torque e planeja novamente no passo seguinte; com partida a quente, um planejador construído a partir de um a três episódios ergue o pêndulo após poucas centenas de passos reais, onde o ator-crítico suave precisou de milhares, embora cada uma de suas ações exija milhares de avaliações do modelo. Uma busca inicializada por uma política nunca prevê retorno inferior ao da política, portanto melhora a política, e ajustar o ator por regressão às ações da busca transfere parte dessa melhoria; agindo sozinho, porém, o ator fica atrás. Seus rótulos concentram-se sobretudo nos estados visitados pela busca, são poucos por rodada e são ruidosos, e essas execuções não dizem qual dos três fatores pesa mais. Transições imaginadas como dados de treinamento não reduziram os passos reais do ator-crítico suave quando pareado o número de atualizações por passo.

<!--en:2294243a-->
## Exercícios

<!--en:da6d42b2-->
1. [code] **Profundidade do plano.** O planejador olha $n = 25$ passos à frente.
    1. Antes de executar qualquer código, use as duas tabelas de erro desta seção para prever o que acontece com a pontuação de teste para $n = 10$ e para $n = 50$, mantendo 500 candidatos.
    1. Execute `mpc_run` com ambas as profundidades para três sementes e compare as pontuações após 600 passos reais com aquelas obtidas para $n = 25$.
    1. Uma subida a partir do fundo exige algumas dezenas de passos de impulsos. Explique o resultado para $n = 10$ pelo que seus retornos previstos conseguem ou não distinguir, e o resultado para $n = 50$ pelas tabelas de erro. Como muda o custo de uma ação com $n$?
   :exlabel:`ex_model-based-horizon`

<!--en:03aeb26d-->
1. [code] **Quantidade de dados aleatórios.** As sementes 3 e 4 precisaram dos próprios episódios malsucedidos do planejador antes que o modelo cobrisse o semicírculo superior.
    1. Para ambas as sementes, ajuste o modelo a um, dois e cinco episódios aleatórios. Informe o ponto mais alto alcançado pelo pêndulo nos dados (o maior $\cos\vartheta$) e o erro em 25 passos de cada modelo ao longo dos episódios do planejador, como na tabela de cobertura.
    1. De quantos episódios aleatórios precisa um planejador construído apenas com dados aleatórios para erguer o pêndulo a partir da maioria dos inícios de teste? Compare com os 600 passos de que os próprios episódios do planejador precisaram e explique a diferença.
   :exlabel:`ex_model-based-data`

<!--en:c333293f-->
1. [code] **O método da entropia cruzada.** O *método da entropia cruzada* :cite:`Rubinstein.Kroese.2004` repete o disparo aleatório várias vezes por ação e reajusta a distribuição de amostragem aos melhores candidatos.
    1. Altere `plan` para executar cinco rodadas: após cada uma, defina a média e o desvio padrão de cada torque do plano como os dos 50 melhores entre os 500 candidatos e sorteie os próximos 500 dessa gaussiana.
    1. Compare as pontuações de teste após 600 passos reais e as avaliações do modelo por ação com o disparo aleatório com partida a quente desta seção.
    1. Execute o método sem partida a quente, iniciando cada passo a partir de média zero de torque e desvio padrão $c$. Refinar dentro de um único passo substitui o refinamento entre passos?
   :exlabel:`ex_model-based-cem`

<!--en:8f002f2a-->
1. [code] **Discordância como sinal de confiança.** ● Um comitê de modelos sabe dizer onde não sabe :cite:`Chua.Calandra.McAllister.ea.2018`.
    1. Para as sementes 3 e 4, ajuste três modelos com sementes diferentes ao episódio aleatório. Ao longo dos episódios do planejador, compare a discordância dos três modelos (o desvio padrão dos ângulos previstos) com o erro de sua previsão média após 1, 5 e 25 passos. Uma grande discordância prevê um grande erro?
    1. Pontue cada candidato em `plan` pelo retorno previsto médio dos três modelos menos $\kappa$ vezes a discordância somada ao longo de seus passos, para $\kappa \in \{0, 1, 10\}$. Como muda o primeiro episódio de MPC das sementes 3 e 4?
    1. Repita o item (b) com $-\kappa$, um bônus pela discordância. Qual sinal convém a um agente que ainda pode coletar dados, e qual convém a um agente que não pode?
   :exlabel:`ex_model-based-ensemble`

<!--en:33616801-->
1. [code] **Rótulos nos próprios estados do ator.** ● O laço desta seção coleta seus episódios agindo com busca e treina o ator a cada rodada apenas nos 200 rótulos daquela rodada.
    1. Continue coletando com busca, mas agregue os rótulos: acrescente os estados e torques rotulados de cada rodada a um único conjunto crescente e destile o ator sobre todo o conjunto. Execute cinco sementes e compare as pontuações do ator por rodada com as desta seção.
    1. Agora colete o episódio de cada rodada apenas com o ator, `actor.act_greedy`, rotule estados dos episódios do ator com `improve` e agregue os rótulos como no item (a). Esse é o DAgger da :numref:`sec_imitation`, tendo a busca como especialista. Qual das três versões produz o ator mais estável, e o que a comparação diz sobre as causas apontadas no texto?
    1. Em algumas sementes, a versão com DAgger pode nunca erguer o pêndulo. Inspecione os dados de uma execução assim e explique a falha usando a tabela de cobertura desta seção. Como as duas formas de coletar dados poderiam ser combinadas?
   :exlabel:`ex_model-based-dagger`

<!--en:f1707e36-->
1. [extended] **Transições imaginadas para o ator-crítico suave.** ●● A otimização de políticas baseada em modelo :cite:`Janner.Fu.Zhang.ea.2019` treina o ator-crítico suave em transições imaginadas por um modelo.
    1. Copie `train_sac` da :numref:`sec_sac` para o seu notebook. Após o aquecimento, a cada 250 passos de ambiente, reajuste um `DynamicsModel` no buffer de replay e execute o rollout do ator atual por três passos no modelo a partir de 2000 estados sorteados do buffer. Guarde as transições imaginadas dos quatro últimos reajustes em um segundo `d2l.ReplayBufferC` e sorteie 95% de cada lote a partir dele.
    1. Com dez atualizações por passo de ambiente, execute cinco sementes por 4000 passos e avalie o ator guloso nos dez inícios de teste a cada 250 passos. Execute o braço de controle, o mesmo laço sem o modelo, com as mesmas sementes. Informe o primeiro passo em que cada execução atinge pontuação de $-200$ ou melhor.
    1. Por que o braço de controle deve usar o mesmo número de atualizações por passo de ambiente? Repita ambos os braços com uma atualização por passo e interprete a diferença.
    1. Altere o comprimento do rollout para um passo e para dez passos. Qual resultado a tabela de erro desta seção prevê, e o que você observa?
   :exlabel:`ex_model-based-dyna`

<!--en:499cb71b-->
1. [code] **Olhar à frente com valor.** O planejador desta seção soma recompensas ao longo de um horizonte fixo e ignora o que vem depois dele. Com uma função valor, o horizonte pode ser de um único passo.
    1. No CartPole, ajuste um `DynamicsModel` com estado quadridimensional a 5000 transições de ações aleatórias; deixe que o ângulo da haste e a posição do carrinho decidam o término pela regra conhecida do CartPole.
    1. Treine a DQN da :numref:`sec_dqn` por 10 000 passos e aja de forma gulosa de duas maneiras: por $\operatorname{argmax}_a Q(s, a)$ e pelo olhar à frente de um passo $\operatorname{argmax}_a \big[\hat r(s, a) + \gamma \max_{a'} Q(\hat s'(s, a), a')\big]$. Compare os retornos ao longo de 20 episódios para cinco sementes.
    1. Repita após 40 000 passos de treinamento. Quando o olhar à frente ajuda, e quando os erros do modelo superam o que ele acrescenta?
   :exlabel:`ex_model-based-cartpole`

<!--en:1353574c-->
[Discussões](https://d2l.discourse.group/t/36872)

<!--en:b5ae5fe4-->
RL Profundo Baseado em Modelo: Modelos de Mundo Aprendidos e Planejamento<br>**regressão de dinâmica · erro cumulativo de rollout · MPC por disparo aleatório · partidas a quente · destilação de política · Dyna e MBPO**

<!--en:8c9c520e-->
::: {.slide title="Por Que Cada Transição Ensina Mais do Que um Valor Escalar"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:28787bf3-->
- **Sinal de supervisão mais rico:** o SAC livre de modelo extrai apenas um alvo escalar 1D para o crítico $y_t \in \mathbb{R}$ em cada passo, ao passo que um modelo de mundo faz regressão sobre o vetor físico 4D completo $(s_{t+1} - s_t, r_t) \in \mathbb{R}^4$.

<!--en:80dde352-->
- **De milhares de passos para centenas:** o planejamento em um modelo de dinâmica aprendido $\hat{f}_\phi$ ergue o Pendulum após apenas **1 a 3 episódios ($200$–$600$ passos reais)**.

<!--en:6769363b-->
::: {.slide title="Ajustando um Modelo Neural de Dinâmica por Mínimos Quadrados"}

<!--en:ddf4a183-->
[Regressão de Modelo de Mundo]{.kicker}

<!--en:c095ae31-->
- **1. Prever deltas de estado ($s' - s$):** em $\Delta t = 0.05\text{ s}$, $s' \approx s$; prever o resíduo $\Delta s = s' - s$ com uma conexão de atalho $\hat{s}' = s + \Delta\hat{s}$ concentra a capacidade na variação.

<!--en:5af98b90-->
- **2. Padronização por coordenada:** padronizar por escore Z cada dimensão de entrada e de alvo impede que a recompensa de alta variância $r \in [-16.2, 0]$ domine a perda $L_2$.

<!--en:333f94f6-->
::: {.slide title="Arquitetura e Padronização de DynamicsModel" only="pytorch"}

<!--en:2faeb046-->
[Implementação do Modelo]{.kicker}

<!--en:94fac2ce-->
`DynamicsModel` usa um MLP de 2 camadas com $64$ unidades suaves `SiLU` e armazena as estatísticas de padronização do conjunto de dados $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ diretamente dentro do módulo:

<!--en:67352da1-->
::: {.slide title="Arquitetura e Padronização de DynamicsModel (cont.)" only="pytorch"}

<!--en:2faeb046-2-->
[Implementação do Modelo]{.kicker}

<!--en:fddc0747-->
`forward` mapeia a saída da rede de volta às unidades dos dados, e `make_model` associa o modelo ao seu otimizador Adam:

<!--en:6755f4f1-->
::: {.slide title="Arquitetura e Padronização de DynamicsModel (ajuste)" only="pytorch"}

<!--en:2faeb046-3-->
[Implementação do Modelo]{.kicker}

<!--en:97c9eb9a-->
`fit_model` copia as estatísticas dos dados para o módulo e, em seguida, ajusta a rede por regressão sobre entradas e alvos padronizados:

<!--en:1acc68c7-->
::: {.slide title="Arquitetura e Padronização de DynamicsModel" only="jax"}

<!--en:2faeb046-4-->
[Implementação do Modelo]{.kicker}

<!--en:94fac2ce-2-->
`DynamicsModel` usa um MLP de 2 camadas com $64$ unidades suaves `SiLU` e armazena as estatísticas de padronização do conjunto de dados $(\mu_x, \sigma_x, \mu_y, \sigma_y)$ diretamente dentro do módulo:

<!--en:80e846b1-->
::: {.slide title="Arquitetura e Padronização de DynamicsModel (cont.)" only="jax"}

<!--en:2faeb046-5-->
[Implementação do Modelo]{.kicker}

<!--en:683e3592-->
`__call__` mapeia a saída da rede de volta às unidades dos dados; `make_model` e a função compilada `model_step` configuram o treinamento:

<!--en:134ad584-->
::: {.slide title="Arquitetura e Padronização de DynamicsModel (ajuste)" only="jax"}

<!--en:2faeb046-6-->
[Implementação do Modelo]{.kicker}

<!--en:97c9eb9a-2-->
`fit_model` copia as estatísticas dos dados para o módulo e, em seguida, ajusta a rede por regressão sobre entradas e alvos padronizados:

<!--en:cc82c449-->
::: {.slide title="Acurácia em um Passo sobre um Único Episódio Aleatório"}

<!--en:a61e0fed-->
[Verificação em um Único Passo]{.kicker}

<!--en:33cd0acb-->
Ajustando `DynamicsModel` por $1{,}000$ passos de Adam sobre apenas **um episódio aleatório ($200$ transições)** e inspecionando a transição $i = 100$ em unidades físicas:

<!--en:4871c124-->
No passo 100 ($\vartheta = -160.2^\circ$, $\dot\vartheta = 5.69\text{ rad/s}$), o pêndulo gira $15.6^\circ$ em $0.05\text{ s}$; o modelo aprendido prevê o próximo ângulo com margem de **$0.4^\circ$** ($0.30^\circ$–$0.39^\circ$) e a recompensa ($-11.05$) com margem de $0.25$.

<!--en:731181f5-->
::: {.slide title="Rollouts Autorregressivos e Erro Cumulativo do Modelo" layout="tight"}

<!--en:28e5bcb8-->
[O Gargalo do Horizonte]{.kicker}

<!--en:83b7e4fc-->
Para avaliar uma sequência candidata de $n = 25$ torques, o modelo precisa executar o rollout **autorregressivamente** (em malha aberta), realimentando cada estado previsto $\hat{s}_{t+1}$ como entrada para o passo $t+1$:

<!--en:fa8b13f1-->
::: {.slide title="Rollouts Autorregressivos e Erro Cumulativo do Modelo (cont.)" layout="tight"}

<!--en:28e5bcb8-2-->
[O Gargalo do Horizonte]{.kicker}

<!--en:2312bad6-->
- **Por que os erros se acumulam:** o modelo foi treinado apenas em estados verdadeiros, nunca em suas próprias previsões ligeiramente perturbadas; um pequeno erro de ângulo altera o torque gravitacional previsto, o que perturba a velocidade e cresce em bola de neve ao longo de $k = 10 \to 25$ passos.

<!--en:e04077ab-->
::: {.slide title="Disparo Aleatório: Ordenando Candidatos na Imaginação"}

<!--en:e9bc7091-->
[Planejando por Busca]{.kicker}

<!--en:a681c76d-->
No estado $s$, o **disparo aleatório** sorteia $J$ sequências de ações candidatas $A^{(j)} = (a_0^{(j)}, \dots, a_{n-1}^{(j)})$, executa o rollout das $J$ sequências em paralelo por $\hat{f}_\phi$ e pontua cada uma pelo retorno previsto em $n$ passos $\hat{G}^{(j)} = \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$:

<!--en:012c49bc-->
**Ordenação vs. calibração:** a partir do estado de repouso inferior ($\vartheta = \pi$, em que ficar parado por 25 passos perde $-247$), o modelo superestima cada sequência em $40$–$70$ pontos porque o episódio aleatório de treinamento passou rapidamente pelo fundo — ainda assim, o modelo **classifica a melhor sequência real em primeiro lugar**.

<!--en:8c83d980-->
::: {.slide title="MPC de Horizonte Móvel com Partidas a Quente Deslocadas"}

<!--en:18a88977-->
[Controle Preditivo Baseado em Modelo]{.kicker}

<!--en:76c88157-->
- **Execução em horizonte móvel (MPC, §{sec_optimal_control}):** assim como no MPC analítico da §{sec_optimal_control}, executa-se *apenas o primeiro torque* $a_0^\star$ do plano vencedor de 25 passos, observa-se o próximo estado real $s_{t+1}$ e replaneja-se do zero — impedindo que erros em malha aberta do modelo se acumulem ao longo da trajetória real.

<!--en:1d047627-->
- **Busca com partida a quente:** em vez de sortear 500 novas sequências aleatórias no passo $t+1$, desloca-se o plano vencedor do passo $t$ em 1 passo para a frente, acrescenta-se $0$ ao final e perturba-se o plano com ruído gaussiano ($\sigma = c = 2$, mantendo o plano deslocado sem perturbação como candidato $0$).

<!--en:78236320-->
::: {.slide title="Implementando a Busca Vetorizada por Disparo Aleatório"}

<!--en:20522ea4-->
[Implementação da Busca]{.kicker}

<!--en:31af908f-->
Para um lote de $B$ estados, `plan` perturba uma sequência inicial de ações de $n$ passos em `num_cand = 500` candidatos (mantendo a sequência sem perturbação no índice $0$), limita os torques a $[-c, c]$ e avalia todos os $B \times 500 \times 25$ passos em uma única chamada em lote de `rollout_model`:

<!--en:8194af88-->
::: {.slide title="Implementando o MPC de Horizonte Móvel com Partida a Quente"}

<!--en:1efc0615-->
[Controlador MPC]{.kicker}

<!--en:6b17dfb6-->
`mpc` mantém o plano vencedor do passo anterior em um fechamento, desloca-o um passo para a frente (`plans[:, 1:]` seguido de um torque zero) e executa apenas o primeiro torque `plans[:, 0]` do plano recém-refinado:

<!--en:a96316e4-->
Ao longo de 5 sementes em 600 passos reais, a partida a quente melhora os retornos de teste em 10 inícios de $[-555, -165]$ (disparo aleatório do zero a cada passo) para **$[-155, -115]$**.

<!--en:3fd1ee39-->
::: {.slide title="Erguendo o Pêndulo em 200 a 600 Passos de Ambiente"}

<!--en:d4dc47ef-->
[Subida em Poucos Episódios]{.kicker}

<!--en:2216ffb8-->
Partindo de 1 episódio aleatório (200 passos), `mpc_run` alterna entre reajustar o modelo em todas as transições coletadas, avaliar o planejador MPC em 10 inícios de teste fixos e coletar 1 novo episódio com o MPC:

<!--en:bef7598e-->
- **Benchmark de 10 inícios (teto $\approx -170$):** com **600 passos reais (3 episódios)**, todas as sementes pontuam entre $-165$ e $-215$ — e 3 das 5 sementes já erguem o pêndulo após o **único episódio aleatório (200 passos)**.

<!--en:4cd58738-->
::: {.slide title="Extrapolação Fora do Suporte e Autocorreção"}

<!--en:969f6682-->
[Análise de Cobertura]{.kicker}

<!--en:95c572e4-->
Por que as sementes 3 e 4 pontuaram $\sim -1{,}500$ após o primeiro episódio aleatório (200 passos), mas tiveram sucesso com 600 passos? Avaliar o modelo de 200 passos ao longo das trajetórias *posteriores* de subida do planejador expõe a causa:

<!--en:62400eca-->
**Exploração implícita via otimismo do modelo:** nas sementes 3 e 4, o episódio aleatório inicial nunca ergueu o pêndulo acima da horizontal, de modo que o modelo de 200 passos teve **erros de $40^\circ$–$72^\circ$ em apenas 5 passos** no semiplano superior. Ainda assim, mesmo uma subida malsucedida do MPC empurra o pêndulo para esses ângulos superiores não visitados, registrando ali a física verdadeira para que o próximo reajuste tenha sucesso.

<!--en:634ba532-->
::: {.slide title="Experiência vs. Computação: Planejador MPC vs. SAC"}

<!--en:cb9ed94c-->
[Contrapartida de Sistema]{.kicker}

<!--en:225829ee-->
- **Planejador MPC com partida a quente:** resolve o Pendulum em **$200$–$800$ passos reais**, mas avalia $500 \times 25 = 12{,}500$ chamadas do modelo ($\sim\text{ms}$) em cada passo de controle em tempo de teste.

<!--en:b5474f30-->
- **SAC livre de modelo (`UTD = 1` a `10`):** precisa de **$1{,}600$–$7{,}500$ passos reais**, mas executa uma única passagem direta do ator ($\sim\mu\text{s}$) em tempo de teste ao amortizar o planejamento nos pesos da política $\theta$.

<!--en:74390922-->
::: {.slide title="Busca como Operador de Melhoria de Política"}

<!--en:869634f4-->
[Busca Inicializada pelo Ator]{.kicker}

<!--en:2cb82625-->
- **Melhoria monotônica dentro de $\hat{f}_\phi$:** inicializar o Candidato $0$ de `plan` com o próprio rollout sem perturbação do ator garante que o candidato vencedor alcance retorno previsto pelo menos tão alto quanto o plano do ator.

<!--en:c1e414c0-->
::: {.slide title="Destilando Rótulos da Busca em uma Rede de Ator" layout="tight"}

<!--en:383a7832-->
[Destilação de Política]{.kicker}

<!--en:904e23d8-->
- **Amortizando a busca em $\pi_\theta$:** ajuste por regressão a média determinística do ator $c\tanh\mu_\theta(s)$ às ações da busca com 500 candidatos `improve(model, actor, obs)` via perda $L_2$ (`distill`).

<!--en:4abed4e7-->
::: {.slide title="Destilando Rótulos da Busca em uma Rede de Ator (Código)" layout="tight"}

<!--en:383a7832-2-->
[Destilação de Política]{.kicker}

<!--en:9c32c6e1-->
::: {.slide title="Busca e Destilação Iteradas (Laço do AlphaZero)"}

<!--en:c3adfeb8-->
[Busca e Destilação]{.kicker}

<!--en:6f2edf6c-->
- Cada rodada de `search_and_distill` reajusta $\hat{f}_\phi$, rotula 200 estados do buffer com a busca inicializada pelo ator `improve`, ajusta $\bar{a}_\theta(s)$ a esses rótulos (`distill`) e coleta 1 episódio agindo com busca.

<!--en:1db86e1f-->
- **Agindo com busca (azul):** ergue o pêndulo de forma confiável em $2$–$3$ rodadas ($400$–$600$ passos).

<!--en:51ccdfcb-->
- **Ator sozinho (laranja):** melhora de $-1{,}400$ em direção a $-200$, mas fica atrás da busca ao vivo devido à mudança de covariáveis (imitação sem agregação do DAgger) e aos rótulos ruidosos de disparo com 500 amostras.

<!--en:b3118d92-->
::: {.slide title="Dyna e MBPO: Transições Imaginadas vs. Alto UTD"}

<!--en:616b1f09-->
[Dados Gerados por Modelo]{.kicker}

<!--en:f5ba1b7a-->
- **Rollouts ramificados curtos (Janner et al., 2019):** ramifique rollouts de $k = 3$ passos a partir de estados reais do buffer dentro de $\hat{f}_\phi$ para que os dados sintéticos permaneçam ancorados perto da distribuição verdadeira de estados, sem deriva em horizontes longos.

<!--en:df39a631-->
- **Ablação com UTD pareado (nossas execuções):** com `UTD = 10` pareado, lotes com $95\%$ de transições imaginadas levaram $1{,}500$–$3{,}000$ passos reais até $-200$, e o replay real sozinho levou $1{,}500$–$2{,}500$: o modelo não reduziu os passos reais. Um comitê de críticos livre de modelo com alto UTD (REDQ, Chen et al., 2021) também igualou o MBPO.

<!--en:c0964c46-->
::: {.slide title="Teste de Conceitos: Horizontes, Deltas e Comitês"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:d319f8f5-->
Reflita sobre estas três questões de projeto baseado em modelo:

<!--en:5310b0cb-->
1. **Contrapartida do horizonte de planejamento:** no Pendulum ($\Delta t = 0.05\text{ s}$), o que dá errado se você encurtar o horizonte do disparo aleatório de $n = 25$ para $n = 5$, e o que dá errado se você o alongar para $n = 100$?

<!--en:aff39415-->
2. **Por que prever deltas de estado?** Por que treinamos o MLP para prever resíduos padronizados $(s' - s)/\sigma_{\Delta s}$ em vez de prever $s'$ diretamente em coordenadas brutas?

<!--en:8fb40609-->
3. **Comitês de modelos:** se você treinar um comitê de $M = 5$ redes de dinâmica $\hat{f}_{\phi_1}, \dots, \hat{f}_{\phi_5}$ a partir de diferentes inicializações aleatórias no único episódio aleatório da semente 4, onde suas previsões mais discordarão?

<!--en:557b98b6-->
**Respostas:**

<!--en:8e1a8e21-->
1. Com **$n = 5$ ($0.25\text{ s}$)**, o planejador é míope demais para perceber que bombear energia no fundo compensa $20$ passos depois perto do topo; com **$n = 100$ ($5.0\text{ s}$)**, os erros cumulativos em malha aberta tornam as recompensas previstas finais puro ruído.

<!--en:d84aa0c0-->
2. Quando $\Delta t = 0.05\text{ s}$, $s' \approx s$, de modo que a previsão direta gasta a maior parte de sua capacidade aprendendo o mapa identidade $s' = s$, e o MSE sem padronização é dominado pela recompensa $r \in [-16, 0]$ ($\text{var} \sim 20$) em detrimento de $\Delta\cos\vartheta$ ($\text{var} \sim 0.01$).

<!--en:2b0b516e-->
3. As 5 redes concordam de perto no semicírculo inferior (onde estão os dados de treinamento) e **discordam fortemente no semicírculo superior não visitado** — tornando a variância do comitê um sinal eficaz de incerteza epistêmica (PETS; Chua et al., 2018).

<!--en:96b6f310-->
::: {.slide title="Resumo: Aprendizado por Reforço Profundo Baseado em Modelo"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:19c02b26-->
| Método / componente | Mecanismo matemático | Vantagem principal | Limitação principal |

<!--en:17cd8704-->
| **MLP de delta de estado ($\hat{f}_\phi$)** | $\hat{s}' = s + \sigma_{\Delta s} f_\phi((s,a-\mu_x)/\sigma_x) + \mu_{\Delta s}$ | Aprende a física global a partir de $200$ passos | Erro cumulativo em rollouts de $k$ passos |

<!--en:cd69d0f4-->
| **MPC por disparo aleatório** | $\operatorname{argmax}_{A^{(j)}} \sum_{t=0}^{n-1} \hat{r}_t^{(j)}$, executa apenas $a_0^\star$ | O replanejamento evita o acúmulo de erros | Alto custo computacional em teste ($J \times n$ chamadas do modelo) |

<!--en:ff913187-->
| **Partida a quente deslocada** | Centraliza candidatos em $A^\star_{1:n}$ do passo $t-1$ | Transporta bons planos de múltiplos passos no tempo | Pode ficar preso em modos locais de trajetória |

<!--en:c38d41a2-->
| **Destilação da busca** | Regressão do ator $\bar{a}_\theta(s)$ sobre `improve(s)` inicializado pelo ator | Inferência rápida $O(1)$ da política em teste | Mudança de covariáveis se os rótulos não forem agregados (DAgger) |

<!--en:a09c3c17-->
| **Rollouts Dyna / MBPO** | Treina o crítico em rollouts curtos de $k$ passos do modelo | Multiplica dados para atualizações do crítico | `UTD` pareado sobre replay real frequentemente tem desempenho equivalente |
