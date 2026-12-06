<!--en:b311d0df-->
# Redes Q Profundas

<!--en:128e2fcd-->
Na :numref:`sec_qlearning`, um agente aprendia uma tabela de valores de ação uma transição por vez, a partir de transições que qualquer comportamento poderia ter produzido. Na :numref:`sec_deeprl`, substituímos uma tabela de política por uma rede e a treinamos no CartPole. Fazer o mesmo para o Q-learning parece uma mudança de uma linha: deixe uma rede produzir os dois valores de ação e mantenha a atualização. Para o gradiente de política, a troca não custou nada, pois nada em sua dedução usava a tabela. Para o Q-learning, porém, a tabela aparece dentro do alvo, $r + \gamma \max_{a'} Q(s', a')$. Assim que a tabela vira uma rede, cada atualização move o alvo junto com a predição, uma única atualização altera os valores de estados que ela nunca visitou, e o argumento de contração que garantia a convergência do método tabular deixa de valer. Será que uma rede pode conservar a licença da tabela para aprender a partir de qualquer transição?

<!--en:c4c3377b-->
Em 2013, um grupo da DeepMind fez essa troca funcionar: uma rede aprendeu a jogar sete jogos de Atari diretamente a partir dos pixels da tela, treinando sobre um acervo de transições passadas :cite:`mnih2013playing`. Eles a chamaram de Deep Q-Network (DQN). Em 2015, a mesma rede e os mesmos hiperparâmetros — agora com uma cópia congelada da rede para calcular os alvos — jogavam 49 jogos, mais da metade deles em nível comparável ao de um avaliador humano :cite:`mnih2015human`. Os dois mecanismos que a mantiveram estável, o acervo de transições e a cópia congelada, passaram a integrar quase todo método profundo off-policy desde então. Eles também dão ao agente aquilo que as seções anteriores não podiam dar: o ator-crítico usava cada lote uma única vez e o PPO por algumas épocas, ao passo que a DQN treina sobre cada transição armazenada dezenas de vezes.

<!--en:d6dac93a-->
Primeiro mostramos por que a troca ingênua pode falhar, em um exemplo de sete estados cujos pesos crescem ilimitadamente mesmo na ausência de ruído de amostragem. Em seguida, construímos a DQN no CartPole, removemos a cópia congelada para ver o que ela evita e encerramos com o viés criado pelo máximo no alvo e uma pequena modificação que o reduz. A :numref:`sec_regularized` substituiu esse máximo por um máximo suave; aqui ele permanece exato.

<!--en:d4e4bda9-->
Usamos novamente o CartPole com desconto $0.99$, mas especificamos o orçamento de treinamento como $50{,}000$ passos de ambiente, pois a duração dos episódios muda à medida que a política melhora. O agente dá um passo de gradiente a cada dois passos de ambiente, sobre um minilote de 128 transições armazenadas. Sua rede Q mapeia um estado através de duas camadas ocultas de 128 unidades em um valor por ação, e a ação gulosa é o argmax. A exploração é $\epsilon$-gulosa, com $\epsilon$ caindo linearmente de 1 para 0.05 ao longo dos primeiros 10 000 passos, conforme a função `linear_schedule` da :numref:`sec_qlearning`. `make_env` constrói o ambiente, cujo argumento opcional `copies` oferece cada ação várias vezes (ele serve ao último experimento da seção e vale 1 até lá).

<!--en:951d39c8-->
Em seguida, `make_qnet(seed, copies=1)` constrói um MLP de duas camadas ocultas com semente fixa que mapeia o estado de dimensão 4 do CartPole em $2 \times \text{copies}$ valores de ação:

<!--en:fda610a6-->
As camadas da rede Q usam `d2l.Linear`, cuja inicialização uniforme é descrita na :numref:`sec_deeprl`. Com a inicialização padrão do Flax, esta DQN resolveu o CartPole em menos sementes em nossas execuções.

<!--en:61874785-->
## Fontes de Instabilidade

<!--en:1c0358b2-->
### A Atualização por Semigradiente

<!--en:aebed964-->
Substitua a tabela da :numref:`sec_qlearning` por uma rede $Q_w$ com parâmetros $w$, e a atualização continua sendo o que era: um passo de semigradiente em direção ao alvo com bootstrapping. Amostre uma transição $(s, a, r, s')$, forme o alvo

<!--en:a77af6e1-->
mantenha $y$ fixo e dê um passo do otimizador que aproxime $Q_w(s, a)$ de $y$. A função indicadora remove o bootstrapping quando $s'$ encerra o episódio. Cada passo individual é um passo de regressão comum em direção a um número fixo. A sequência de passos, contudo, não é descida de gradiente em nenhuma função objetivo fixa, porque esse número se move com $w$, como já observado na :numref:`sec_deeprl` para todo alvo com bootstrapping. Uma perda em queda mostra, portanto, que a rede se ajusta aos seus alvos atuais, e não que esses alvos estejam corretos.

<!--en:c48b5ef8-->
Em uma tabela, a atualização esperada é um passo amortecido de iteração de valor, e a atualização de Bellman é uma contração (:numref:`sec_valueiter`): ela reduz o maior erro entre todos os estados pelo fator $\gamma$. Uma rede não consegue representar toda função produzida pela atualização de Bellman, de modo que cada regressão devolve a função de sua classe mais próxima dos alvos. “Mais próxima” é medida por mínimos quadrados sobre os dados de treinamento, nos quais o erro em um estado pesa na proporção da frequência com que os dados o visitam; para características lineares, esse ajuste é uma projeção. A atualização de Bellman encolhe o erro máximo, enquanto o ajuste encolhe um erro médio ponderado por visitação. As duas medidas discordam, e um ajuste que reduz o erro ponderado pode ampliar o erro em um estado raramente visitado, o qual a próxima atualização de Bellman propaga para os alvos dos estados que levam até ele. Quando os dados vêm da própria política avaliada, as duas medidas concordam o suficiente para que características lineares convirjam :cite:`Tsitsiklis.VanRoy.1997`. Com dados de outra política, até características lineares podem divergir.

<!--en:1f9d0f60-->
### Dados Correlacionados e Alvos Móveis

<!--en:069d56a1-->
Dois acoplamentos tornam o caso com redes mais difícil na prática do que o caso tabular. O primeiro está nos dados. Transições consecutivas de um mesmo episódio são quase idênticas, já que o carrinho e a haste se movem apenas ligeiramente de um passo para o seguinte; assim, treinar sobre o fluxo à medida que ele chega atualiza repetidamente uma região estreita do espaço de estados. Uma tabela altera apenas o elemento visitado, de modo que a correlação apenas a torna mais lenta. Uma rede altera suas predições em muitos estados a cada passo (:numref:`fig_rl_table_vs_network`), de modo que uma sequência de atualizações semelhantes pode sobrescrever o que ela aprendeu em outras regiões.

<!--en:e39f7031-->
O segundo acoplamento está nos alvos. O alvo $y$ contém $Q_w$, de modo que cada passo do otimizador altera tanto a predição quanto o número em direção ao qual ela é ajustada. O crítico da :numref:`sec_actorcritic` apresentava o mesmo acoplamento, mas era reajustado em transições novas da política atual após cada atualização, de modo que um erro nos estados visitados pela política logo ficava exposto e era corrigido.

<!--en:8462ae85-->
### A Tríade Mortal e o Contraexemplo de Baird

<!--en:b7a799b3-->
Três ingredientes se encontram na versão com redes do Q-learning: *aproximação de funções*, *bootstrapping* e *dados off-policy*, isto é, dados coletados por uma política diferente daquela cujos valores estão sendo aprendidos. A :numref:`fig_rl_deadly_triad` posiciona os algoritmos deste capítulo e do anterior conforme os ingredientes que utilizam. Cada região com apenas dois ingredientes abriga um método que converge sob suas próprias condições. O Q-learning tabular faz bootstrapping a partir de dados off-policy e converge sob as condições de tamanho de passo da :numref:`sec_qlearning`. O aprendizado por diferença temporal linear — o crítico do ator-crítico em sua forma mais simples — faz bootstrapping com aproximação de funções e converge para características lineares quando os dados provêm da política avaliada. A clonagem de comportamento ajusta uma rede a dados off-policy sem bootstrapping, o que equivale a regressão supervisionada com rótulos fixos. Trata-se de condições suficientes, e não de um teorema sobre pares: o aprendizado por diferença temporal não linear pode divergir mesmo on-policy :cite:`Tsitsiklis.VanRoy.1997`. O nome *tríade mortal* refere-se à presença simultânea dos três ingredientes :cite:`Sutton.Barto.2018,vanHasselt.Doron.Strub.ea.2018`.

<!--en:cf009db2-->
O contraexemplo de Baird isola a tríade em um problema linear de sete estados :cite:`Baird.1995`. Todas as recompensas são nulas, de modo que a função valor verdadeira é identicamente nula e representada exatamente por $w = 0$. O cálculo utiliza atualizações esperadas de diferença temporal, portanto não há ruído de amostragem. Os sete estados recebem pesos uniformes — uma distribuição off-policy — enquanto se avalia uma política que sempre transita para o estado 7:

<!--en:9265af0e-->
Após um regime transitório, os pesos crescem por um fator por varredura que se estabiliza em uma constante: após mil varreduras, sua norma do supremo subiu de $10$ para $335$, e o valor que os pesos atribuem ao estado 7 chega a $677$, embora seu valor verdadeiro seja zero. Não há erro de amostragem envolvido, e reduzir o tamanho de passo apenas desacelera a divergência sem eliminá-la. Como a função valor verdadeira é representável, a causa tampouco é erro de aproximação. Sob a ponderação off-policy, a atualização esperada possui uma direção ao longo da qual os pesos crescem :cite:`Sutton.Barto.2018`. Ponderar os estados pelas próprias visitas da política avaliada interrompe a divergência, embora os valores atingidos fiquem incorretos nos estados que essa ponderação nunca visita (exercício :exref:`ex_dqn-baird-on-policy`).

<!--en:7be64a52-->
O replay de experiência e as redes-alvo não removem nenhum ingrediente da tríade. Eles reduzem a correlação temporal e desaceleram a mudança dos alvos, o que torna o treinamento muito mais estável na prática, mas não restaura uma garantia geral de convergência.

<!--en:23dec802-->
![A tríade mortal. Cada círculo representa um ingrediente, e cada região é ocupada por um algoritmo ensinado nestes dois capítulos; o centro, com os três ingredientes ao mesmo tempo, é onde vivem a DQN e o Q-learning offline, e onde o contraexemplo de Baird mostra que a divergência é possível. Remova qualquer um dos ingredientes e passa a existir um argumento de convergência, cada qual sob suas próprias condições de tamanho de passo, cobertura e representação: a tríade é um padrão de alerta, não um teorema do tipo se-e-somente-se.](../img/mdl-rl-deadly-triad.svg)

<!--en:d64bdad9-->
## Replay e Redes-Alvo

<!--en:5f272508-->
A DQN responde aos dois acoplamentos com dois dispositivos, um para cada um. A :numref:`fig_rl_dqn_dataflow` mostra como eles se encaixam.

<!--en:2bfefa15-->
![Q-learning profundo visto como fluxo de dados. A política de comportamento atua com a rede online; as transições entram no buffer de replay, e minilotes amostrados uniformemente embaralham o tempo, tornando os dados quase independentes e reutilizáveis. O alvo da regressão é calculado por uma cópia congelada da rede, atualizada a cada $C$ passos, de modo que os alvos permanecem fixos entre sincronizações. O gradiente flui exatamente por um único caminho, para dentro da rede online; a aresta marcada que sai da cópia congelada não carrega gradiente. Cada transição armazenada traz o indicador $\mathrm{term}$, e a máscara $1 - \mathrm{term}$ no alvo interrompe o bootstrapping apenas em um término verdadeiro. O buffer ilustrado está cheio e descartando seus elementos mais antigos, o regime estacionário de uma execução longa; nas execuções desta seção, o orçamento de 50 000 passos nunca enche o anel de 200 000 posições, portanto nada é descartado.](../img/mdl-rl-dqn-dataflow.svg)

<!--en:55e44b01-->
### Replay de Experiência

<!--en:2f2b808e-->
O remédio para dados correlacionados é um *buffer de replay de experiência* :cite:`Lin.1992`. Cada transição é armazenada em um grande array, e cada minilote de treinamento é sorteado uniformemente desse array. Um minilote combina então transições coletadas em instantes diferentes, e cada transição é usada em muitas atualizações. O Q-learning permite isso porque o alvo para $(s, a, r, s')$ não depende da política que escolheu $a$. O replay tem uma desvantagem: a maioria das transições armazenadas foi coletada por políticas mais antigas, de modo que um erro nos alvos pode persistir por muitas atualizações até que o comportamento atual revisite os estados onde esse erro reside.

<!--en:ff315f26-->
`ReplayBuffer` guarda os cinco campos de uma transição em arrays pré-alocados: o estado, a ação, a recompensa, o próximo estado e o indicador `term` que registra o término. `add` grava uma transição na próxima posição livre, sobrescrevendo a mais antiga quando o array enche, e `sample` sorteia uniformemente `batch_size` posições e as retorna como o `Batch` da :numref:`sec_policygradient`:

<!--en:1f440462-->
A capacidade nesta seção é de $200{,}000$ transições, maior do que o orçamento de $50{,}000$ passos, de modo que nenhuma transição é descartada; o exercício :exref:`ex_dqn-shrink-buffer` estuda um buffer menor. `sample` declara cada transição como um segmento de episódio de comprimento um, pois um sorteio uniforme não preserva a ordem do episódio. Em um lote desse tipo, `reward_to_go` é a própria recompensa, e `truncation_bootstrap` da :numref:`sec_deeprl` soma $\gamma (1 - \mathrm{term})\, \hat{V}(s')$ para uma dada estimativa de valor $\hat V$, de modo que a soma dos dois produz o alvo de um passo calculado por `td_target` da :numref:`sec_actorcritic`. O replay preserva apenas o alvo de um passo, razão pela qual se combina naturalmente com bootstrapping de um passo. Um alvo de $n$ passos exige transições consecutivas, portanto o buffer precisaria preservar a ordem delas (exercício :exref:`ex_dqn-nstep-replay`).

<!--en:c26cac42-->
### A Rede-Alvo

<!--en:4e0657d7-->
O remédio para alvos móveis é a *rede-alvo* :cite:`mnih2015human`. Uma cópia congelada $Q_{w^-}$ da rede online calcula todos os termos de bootstrapping,

<!--en:d6901edc-->
e essa cópia é sincronizada com os pesos online, $w^- \leftarrow w$, a cada $C$ passos de ambiente, aqui 250. Entre sincronizações, os alvos permanecem fixos e a rede online resolve um problema comum de regressão. As predições retroalimentam os alvos uma vez por sincronização, em vez de uma vez por passo de gradiente. O crítico da :numref:`sec_actorcritic` fazia bootstrapping a partir de seus pesos mais recentes porque cada lote era recém-coletado; o replay elimina esse frescor, e a DQN aceita alvos com algumas centenas de passos de defasagem em troca de um problema de regressão que muda lentamente.

<!--en:2aad4569-->
Mais dois controles limitam o tamanho de cada passo. A perda de Huber é quadrática para resíduos abaixo de 1 e linear acima disso, de modo que sua derivada em relação à predição nunca excede 1. Como o gradiente completo também contém $\nabla_w Q_w(s, a)$, que a perda de Huber não limita, a atualização corta a norma do gradiente dos parâmetros em 10, o padrão do Stable-Baselines3 em vez do artigo original :cite:`Raffin.Hill.Gleave.ea.2021`. No código, `q_values` executa a rede sobre um estado em NumPy sem gravar gradientes, `fit_q` dá um passo de Huber com corte de gradiente aproximando $Q_w(s, a)$ de alvos fixos $y$, e `q_step` é a atualização da DQN: os alvos vêm de `batch.td_target` com o bootstrapping $\max_{a'} Q_{w^-}(s', a')$ da cópia congelada.

<!--en:bee12a54-->
`q_values` usa `d2l.forward_np`, que compila uma passagem direta por estrutura de rede (:numref:`sec_utils`). O corte de norma integra a cadeia do otimizador, e `q_step` é compilada com o cálculo de `td_target` em seu interior. Como uma função compilada recebe arrays e não um `d2l.Batch`, `q_step` recebe as colunas do lote e reconstrói um `Batch` internamente apenas para chamar `td_target`.

<!--en:b53114de-->
### O Laço de Treinamento

<!--en:02d20d5a-->
As partes do aprendiz que variam entre frameworks vêm de `make_learner`: a cópia congelada, o otimizador, `update`, que executa um passo da regra de atualização `step` em um lote amostrado, e `sync`, que copia os pesos online para a cópia congelada.

<!--en:dec6d9e3-->
`nnx.cached_partial` vincula uma única vez a rede, sua cópia e o otimizador ao passo compilado, de modo que o laço não percorre os módulos a cada chamada.

<!--en:d48e636d-->
O laço age de forma $\epsilon$-gulosa com a função `epsilon_greedy` da :numref:`sec_qlearning` — escolhendo uma ação aleatória com probabilidade $\epsilon$ e o argmax caso contrário —, armazena cada transição e, após o aquecimento de 1000 passos, chama `update` em um minilote amostrado a cada dois passos. Uma chave configura o experimento desta seção. Com `use_target=True`, a cópia é atualizada a cada `sync_every` passos. Com `use_target=False`, ela é atualizada após cada passo, de modo que o alvo é calculado pela própria rede online — a receita ingênua sem rede-alvo. O argumento `step` seleciona a regra de atualização, e `copies`, o número de cópias de cada ação. Ao final de cada episódio, o gerador produz a contagem de passos, o retorno do episódio e a estimativa da rede $\max_a Q_w(s_0, a)$ no estado inicial centralizado $s_0 = \mathbf{0}$.

<!--en:5fed1bb3-->
O buffer armazena `terminated`, nunca `truncated`. Um episódio de CartPole interrompido aos 500 passos termina em um estado que ainda tem futuro, e a :numref:`sec_qlearning` mostrou que mascarar o bootstrapping nesse ponto ensina à rede que sobreviver não vale nada; o exercício :exref:`ex_dqn-terminated-not-done` analisa o que daria errado.

<!--en:ecb04604-->
### A Ablação da Rede-Alvo

<!--en:3bbdd245-->
A cópia congelada é realmente necessária? Treinamos três sementes de cada braço, idênticos exceto pela chave. As afirmações abaixo sobre a frequência de certos comportamentos entre sementes foram verificadas em vinte sementes por braço. As redes são construídas fora do laço de treinamento para que células posteriores possam avaliar os agentes treinados. `train_checked` encapsula `train_dqn`: ela coleta os registros por episódio e, no primeiro término de episódio após cada múltiplo de 5000 passos de ambiente, executa a *política gulosa* — que sempre escolhe $\mathrm{argmax}_a Q_w(s, a)$ — por dez episódios em uma cópia separada do ambiente, repetindo essa avaliação mais uma vez ao fim do orçamento; `d2l.evaluate` é a avaliação de Monte Carlo da :numref:`sec_valueiter`, que tira a média dos retornos de uma política ao longo de vários episódios, e `greedy` transforma uma rede Q em uma política desse tipo. Essas verificações não alteram o treinamento; nós as examinaremos depois de compreender as estimativas de valor.

<!--en:c5068294-->
Usando `train_checked`, treinamos agora três sementes para cada braço em `arms = ('DQN', 'no target network')`, armazenando os registros de treinamento por episódio em `runs` e as pontuações periódicas de avaliação gulosa em `checks`:

<!--en:107c7b9d-->
Como sementes diferentes concluem números diferentes de episódios, traçamos as curvas em função dos passos de ambiente, a unidade em que o orçamento é definido. `d2l.on_grid` reamostra os registros por episódio de cada execução em uma grade comum de passos de ambiente, e `d2l.plot_curves` traça a mediana entre as sementes com uma faixa que vai da menor à maior semente:

<!--en:6a4f41ed-->
Com uma rede-alvo, todas as sementes evoluem do retorno de cerca de 20 da política aleatória para retornos na casa das centenas, embora as curvas permaneçam irregulares. O retorno da política de comportamento subestima a qualidade da política aprendida, pois a taxa final de exploração $\epsilon = 0.05$ ainda força uma ação aleatória em um a cada vinte passos. Sem rede-alvo, o retorno jamais supera o da política aleatória e logo cai para cerca de 9, a duração de um episódio em que o carrinho é empurrado sempre para o mesmo lado em todos os passos.

<!--en:e5baa4b5-->
As estimativas de valor revelam o que deu errado. O laço de treinamento registra $\max_a Q_w(s_0, a)$ no estado inicial centralizado, e sabemos de antemão onde essa estimativa deveria estabilizar. O buffer mascara o bootstrapping apenas em `terminated`, portanto a atualização continua fazendo bootstrapping através do limite de 500 passos, e o estado não contém relógio algum. Assim, a rede aprende o valor de uma tarefa contínua, na qual o limite de tempo interrompe a coleta de dados, mas não o processo. Uma política que equilibra a haste para sempre acumula $\sum_t \gamma^t = 1/(1-\gamma) = 100$ a partir do início, e nenhuma política ganha mais do que isso, pois cada passo paga 1. A linha tracejada marca esse teto:

<!--en:774b2742-->
A estimativa da DQN sobe em direção ao teto, ao passo que a estimativa sem rede-alvo ultrapassa $10^8$. Essa disparada ocorre para cima, e não em uma direção arbitrária, porque o CartPole paga 1 em cada passo. Todo alvo de uma transição que não encerra o episódio vale $1 + \gamma \max_{a'} Q_w(s', a')$, uma unidade acima de uma saída descontada da própria rede, e os parâmetros compartilhados que elevam $Q_w(s, a)$ em direção a esse alvo também elevam $Q_w(s', \cdot)$, já que $s'$ está próximo de $s$. O alvo permanece à frente da predição a cada passo, e nada detém a escalada. A :numref:`fig_rl_target_feedback` ilustra esse ciclo e a única aresta que uma cópia congelada corta.

<!--en:b745e16a-->
![Q-learning sem rede-alvo no CartPole. Um passo de gradiente eleva $Q_w(s, a)$ em direção ao seu alvo $y$; os pesos compartilhados elevam também $Q_w(s', \cdot)$; o próximo alvo é calculado a partir de $Q_w(s', \cdot)$ e sobe junto com ele, e o passo seguinte persegue esse alvo mais alto. Uma cópia congelada $Q_{w^-}$ calcula o alvo no lugar da rede online e, assim, corta a aresta marcada até a próxima sincronização.](../img/mdl-rl-target-feedback.svg)

<!--en:547603cc-->
Uma cópia congelada mantém o alvo imóvel por 125 passos de gradiente, de modo que os valores só podem subir uma sincronização por vez. Suponha que todos os valores comecem em zero e que a rede online se ajuste exatamente aos seus alvos entre duas sincronizações. Então, após $n$ sincronizações, nenhum valor excede

<!--en:7368074c-->
o retorno descontado de $n$ passos com recompensa 1. O orçamento comporta cerca de 196 sincronizações após o primeiro passo de gradiente, o que limita o valor do estado inicial em cerca de 86. A estimativa traçada acompanha esse limite de perto — ficando alguns pontos acima dele a partir de cerca de 10 000 passos — e termina acima de 86 em todas as sementes porque uma rede generaliza: um passo que eleva o valor de um estado eleva também o de seus vizinhos, fazendo o valor se propagar mais rápido do que uma atualização de Bellman por sincronização (exercício :exref:`ex_dqn-sync-period`).

<!--en:f4528e64-->
Uma rede-alvo é um reparo para essa retroalimentação, mas não o único. A PQN :cite:`Gallici.Fellows.Ellis.ea.2025` dispensa tanto a cópia congelada quanto o buffer de replay, normaliza as ativações de cada camada oculta e coleta dados de muitos ambientes em paralelo; o exercício :exref:`ex_dqn-layernorm` experimenta essa normalização no CartPole.

<!--en:f1b8c48d-->
### Avaliação da Política Gulosa

<!--en:ff7ed917-->
A curva de retorno durante o treinamento é um resumo precário de uma execução: ela mistura ações exploratórias, seu valor final depende do ponto exato em que a execução para, e escolher seu melhor ponto após observar toda a curva favorece artificialmente qualquer método. Por isso avaliamos a política gulosa em orçamentos fixados de antemão. São as verificações registradas por `train_checked`: um retorno guloso médio de dez episódios a cada 5000 passos de ambiente e mais um ao final do orçamento:

<!--en:113dd0c2-->
Avaliada dessa forma, a política gulosa da DQN permanece na faixa de retorno de cerca de 50 a 250 durante os primeiros 30 000 passos — com uma verificação inicial ocasional chegando a 500 — e depois atinge 500 na maioria das sementes entre 35 000 e 45 000 passos. Uma boa verificação não é definitiva: algumas sementes recuam centenas de pontos mais tarde, como acontece com uma das sementes impressas e com cerca de metade das vinte testadas. Sem rede-alvo, a política gulosa nunca passa de cerca de 10 passos em nenhuma verificação, de modo que treinar por mais tempo não a salva. Embora a DQN treine muitas vezes sobre cada transição armazenada, ela precisa de mais passos de ambiente para equilibrar a haste pelo episódio completo do que o PPO com quatro épocas por lote precisou na :numref:`sec_ppo`.

<!--en:a4a3e02e-->
Um retorno guloso informa o quão boa é a política, mas não se a rede sabe o quão boa ela é. :citet:`Hasselt.Guez.Silver.2016` comparam a estimativa de valor com o retorno descontado que a política gulosa de fato obtém, que é a quantidade que a estimativa afirma prever. `audit` calcula três números para uma rede treinada: o retorno guloso em 100 episódios, o retorno descontado da política gulosa em 20 episódios (`d2l.evaluate` com `gamma`) e a estimativa $\max_a Q_w(s_0, a)$. Como os episódios começam perto do estado centralizado, o retorno descontado mede o valor de $s_0$. Sob o limite de 500 passos, mesmo uma política perfeita obtém apenas $(1 - \gamma^{500})/(1 - \gamma) \approx 99.3$, ligeiramente abaixo do teto da tarefa contínua.

<!--en:1a6f6a89-->
Nos casos em que a política gulosa equilibra a haste, a estimativa fica a cerca de oito pontos do retorno descontado efetivamente obtido pela política — em geral abaixo dele, porque os valores ainda estão subindo ao fim do orçamento: o gráfico do valor no estado inicial acima ainda não estabilizou. Onde a política gulosa falha, o que ocorreu em cerca de duas em cada cinco sementes, a estimativa supera o que a política obtém — em mais de 20 pontos em cerca de metade dessas execuções. Com apenas duas ações, essas execuções malsucedidas são o único indício de que a rede promete mais do que sua política entrega, mas são poucas demais e misturadas demais a outros erros para isolar o efeito. Um teste mais limpo requer um máximo sobre mais ações.

<!--en:aa00c0b7-->
## Superestimação

<!--en:5f8d90a6-->
### O Viés de Maximização em Números

<!--en:099f8fba-->
O alvo da :eqref:`eq_dqn_target` maximiza valores de ação estimados. Para estimativas ruidosas, vale $\mathbb{E}[\max_{a'}\hat{Q}(s',a')]\geq\max_{a'}\mathbb{E}[\hat{Q}(s',a')]$, com desigualdade estrita sempre que o ruído puder alterar qual ação parece maior. A :numref:`sec_qlearning` demonstrou esse viés em uma tabela, e a :numref:`sec_regularized` mostrou que o máximo exato é o limite $\beta\to0$ da atualização suave com referência uniforme. Com aproximação de funções, o viés em um estado alimenta os alvos dos estados que conduzem até ele :cite:`Thrun.Schwartz.1993`.

<!--en:ad2acbcb-->
A simulação a seguir atribui a quatro ações o mesmo valor verdadeiro igual a zero e adiciona ruído unitário independente a cada estimativa. O estimador simples seleciona e avalia uma ação usando os mesmos valores ruidosos. O estimador duplo seleciona com um conjunto de valores ruidosos e avalia com um segundo conjunto independente :cite:`vanHasselt.2010`:

<!--en:6cbce485-->
O máximo de quatro estimativas com ruído unitário apresenta um viés positivo de cerca de uma unidade. Com estimativas independentes para seleção e avaliação, o ruído do avaliador tem média zero qualquer que tenha sido a ação selecionada, e o viés medido fica próximo de zero. A :numref:`fig_rl_max_bias` mostra que o viés do estimador simples cresce com o número de ações, enquanto o do estimador duplo independente permanece em zero. Um modelo de linguagem escolhendo seu próximo token entre $10^5$ ações enfrentaria um viés muito maior ao tomar o máximo sobre estimativas ruidosas — uma das várias razões pelas quais o pós-treinamento de modelos de linguagem usa gradientes de política em vez de uma rede Q. Um conjunto de dados fixo agrava ainda mais esse viés, pois nenhuma nova interação corrige uma ação superestimada (:numref:`sec_offline`).

<!--en:ec722469-->
![Um máximo sobre estimativas ruidosas tem viés para cima. À esquerda: a distribuição da maior de quatro estimativas independentes de um mesmo valor verdadeiro igual a zero, comparada à distribuição de uma única estimativa; o máximo carrega um viés medido de $1.03$. À direita: o viés do estimador simples cresce com o número de ações, enquanto o viés do estimador duplo independente — um conjunto de estimativas selecionando a ação e outro conjunto independente avaliando-a — é indistinguível de zero em toda a faixa.](../img/mdl-rl-max-bias.svg)

<!--en:539886ec-->
### Double DQN

<!--en:17ea875b-->
O estimador duplo precisa de duas estimativas de valor, e a DQN já possui duas redes. A Double DQN :cite:`Hasselt.Guez.Silver.2016` seleciona a ação com a rede online e a avalia com a rede-alvo:

<!--en:651ad81e-->
Uma ação que a rede online superestime por acaso passa então a ser pontuada por uma rede diferente. A modificação não exige nenhuma nova rede, apenas uma passagem direta extra da rede online em $s'$. As duas redes não são independentes, já que a cópia corresponde à própria rede online de no máximo 125 passos de gradiente antes, de modo que a Double DQN remove apenas parte do viés. Se a estimativa avaliadora tiver correlação $\rho$ com a selecionadora, o viés remanescente será $\rho$ vezes o do estimador simples (exercício :exref:`ex_dqn-max-bias-closed-form`). A mudança em `q_step` ocupa três linhas:

<!--en:06f726ac-->
### Ações Duplicadas

<!--en:280c9c0a-->
O CartPole dá pouca margem de escolha ao operador de máximo. O viés da maior de duas estimativas independentes com ruído unitário é $1/\sqrt{\pi} \approx 0.56$, cerca de metade do valor com quatro ações, e as estimativas com duas ações na ablação são puxadas na direção oposta pela defasagem das sincronizações. Para enxergar o viés em uma rede treinada sem alterar a tarefa, oferecemos cada uma das ações do CartPole nove vezes. `make_env(copies=9)` expõe 18 ações — o tamanho do conjunto completo de ações do Atari —, e a ação $a$ empurra o carrinho do mesmo modo que a ação $a \bmod 2$; `make_qnet(seed, copies=9)` tem 18 saídas. As cópias não alteram nem os valores ótimos nem o teto de 100. As 18 saídas funcionam como nove estimativas ruidosas de cada um dos dois valores, e o máximo no alvo escolhe a mais sortuda entre nove, reproduzindo o painel direito da :numref:`fig_rl_max_bias` em uma rede real. A próxima célula treina a DQN e a Double DQN com 18 ações, além da Double DQN com duas, e audita cada rede treinada; a DQN com duas ações é o braço já treinado na ablação:

<!--en:ce0b73aa-->
Para cada braço imprimimos, por semente, o retorno guloso, o retorno descontado da política gulosa e a estimativa no estado inicial:

<!--en:6a5bbd4b-->
As estimativas no estado inicial do par com 18 ações, comparadas ao teto ao longo do treinamento:

<!--en:b9bc5cb9-->
Com cada ação oferecida nove vezes, a estimativa da DQN no estado inicial termina acima do teto em todas as sementes, tipicamente de 10 a 30 pontos acima dele. Onde sua política gulosa equilibra a haste e obtém cerca de 99, a estimativa excede esse retorno aproximadamente na mesma medida. Como nenhum valor permitido pela tarefa fica acima do teto, a superestimação é inequívoca sem necessidade de qualquer avaliação adicional. No gráfico, a estimativa da DQN cruza o teto antes de 40 000 passos e continua subindo, enquanto a da Double DQN permanece próxima ou abaixo dele. A estimativa da Double DQN termina de 10 a 25 pontos abaixo em quase todas as sementes, perto do teto, embora uma semente cuja política falhe ainda possa ultrapassá-lo. Algumas das vinte execuções da DQN com 18 ações ainda estão subindo aos 50 000 passos, com o viés realimentando-se pelo bootstrapping. Com duas ações, os dois alvos concordam dentro de poucos pontos e, nesse orçamento, o retorno guloso de nenhum dos braços difere além da variação entre sementes. No CartPole, o estimador duplo torna os valores mais precisos sem alterar o quão bem a política gulosa equilibra a haste.

<!--en:3c10f2ec-->
Agora sabemos treinar uma rede de valor em transições vindas de qualquer política, reexibidas muitas vezes, com uma cópia congelada que mantém os alvos estáveis e uma segunda estimativa que impede o máximo de inflá-los. Ambos os reparos pressupõem que seja possível calcular o máximo sobre as ações: os dois empurrões do CartPole e as 18 ações do joystick do Atari formam uma lista finita. O torque de um motor, porém, é um número em um intervalo contínuo, e calcular um argmax sobre ele torna-se um problema de otimização por si só em cada passo. A próxima seção mantém o replay e a cópia congelada, mas substitui o máximo por uma segunda rede treinada para propor a melhor ação, completando a coluna off-policy da :numref:`fig_rl_roadmap`.

<!--en:30ac03ff-->
## Resumo

<!--en:81c838a6-->
Colocar uma rede no lugar da tabela Q combina aproximação de funções, bootstrapping e dados off-policy, e o exemplo de sete estados de Baird mostra que essa combinação pode divergir mesmo quando os valores verdadeiros são representáveis e não há ruído de amostragem. A DQN mantém os três ingredientes e corrige dois acoplamentos: um buffer de replay quebra a correlação entre transições consecutivas e reutiliza cada uma delas muitas vezes, e uma rede-alvo congelada mantém os alvos da regressão imóveis entre sincronizações. No CartPole, remover a cópia congelada faz o valor do estado inicial ultrapassar $10^8$; com ela, o valor sobe uma sincronização por vez em direção ao teto de 100, e a política gulosa equilibra a haste pelos 500 passos completos na maioria das sementes após 35 000 a 45 000 passos de ambiente. O máximo no alvo enviesa os valores para cima — tanto mais quanto maior o número de ações entre as quais escolhe — e, com cada ação oferecida nove vezes, a estimativa da DQN termina acima do teto em todas as sementes. A Double DQN seleciona a ação com a rede online e a avalia com a cópia congelada, eliminando a maior parte desse viés ao custo de uma passagem direta extra.

<!--en:2294243a-->
## Exercícios

<!--en:3e98d4e8-->
1. [code] **Baird sob ponderação on-policy.** O cálculo do contraexemplo de
   Baird na :numref:`subsec_dqn-deadly-triad` atribui pesos iguais aos sete
   estados por meio de `.mean(0)`. Em forma matricial, uma varredura é
   $\mathbf{w} \leftarrow \mathbf{w} + \alpha A \mathbf{w}$ com $\alpha = 0.01$ e

   $$A = \Phi^\top D (\gamma P - I) \Phi,$$

   em que $D$ é a matriz diagonal dos pesos dos estados e $P$ é a
   matriz de transição da política avaliada, na qual toda linha concentra toda
   a probabilidade no estado 7.
    1. Calcule os autovalores de $A$ para $D = I/7$. Compare $1 + \alpha\lambda$,
       para o autovalor $\lambda$ de maior parte real, com o
       fator de crescimento por varredura da norma do supremo de $\mathbf{w}$ no final de uma execução
       de $20{,}000$ varreduras.
    1. A política avaliada vai para o estado 7 e permanece lá, de modo que sua
       distribuição de visitação concentra todo o peso no estado 7. Reexecute a
       iteração com essa ponderação. Para quais pesos e quais valores de estado
       ela converge, e como esses valores se comparam aos valores
       verdadeiros?
    1. Misture as duas ponderações, $\mathbf{d} = (1 - p)\,\mathbf{1}/7 + p\,\mathbf{e}_7$,
       e encontre por bisseção o menor $p$ para o qual nenhum autovalor de $A$
       tenha parte real positiva, para $\gamma \in \{0.9, 0.95, 0.99\}$.
       Como a fração de peso off-policy que a iteração tolera depende do
       desconto?
   :exlabel:`ex_dqn-baird-on-policy`

<!--en:c4352e39-->
1. **Terminado, e não concluído.** `train_dqn` armazena `float(terminated)`, de modo que uma
   transição que atinge o limite de 500 passos do CartPole continua fazendo bootstrapping. Considere
   uma implementação que armazene `float(terminated or truncated)` em seu lugar.
    1. Quais transições armazenadas essa mudança afeta enquanto a política
       gulosa ainda falha em poucas centenas de passos, e quais ela afeta depois que todo
       episódio passa a atingir o limite?
    1. A observação não contém relógio, portanto a rede não consegue distinguir um estado
       no passo 499 de um estado equilibrado semelhante no passo 50. Modele sua
       estimativa em estados equilibrados por um único número $q$, o valor de uma
       tarefa de um único estado que paga recompensa 1 em cada passo e é interrompida após
       $H$ passos. Com a máscara defeituosa, $H - 1$ das $H$ transições de um
       episódio têm alvo $1 + \gamma q$ e a última tem
       alvo $1$. Mostre que o ponto fixo da atualização média é
       $q = H / \big(H - \gamma (H - 1)\big)$ e avalie-o em $H = 500$
       e $\gamma = 0.99$. O gráfico do valor no estado inicial da
       :numref:`subsec_dqn-ablation` marca $1/(1 - \gamma)$ como teto.
       Compare $q$ com o valor do estado inicial de um episódio de 500 passos
       quando o tempo restante é conhecido, $(1 - \gamma^{H})/(1 - \gamma)$.
       Qual dos dois é o teto da implementação defeituosa para uma
       rede sem relógio? O que indicaria uma estimativa final igual a $94$?
   :exlabel:`ex_dqn-terminated-not-done`

<!--en:56bc4aca-->
1. [code] **Viés de maximização em forma fechada.** Sejam as estimativas
   $X_1, \ldots, X_m$ de $m$ ações com o mesmo valor verdadeiro $0$ conjuntamente
   normais, cada qual com variância $\sigma^2$.
    1. Para $m = 2$ e estimativas independentes, mostre que
       $\mathbb{E}[\max(X_1, X_2)] = \sigma/\sqrt{\pi}$, usando a identidade
       $\max(x, y) = (x + y)/2 + |x - y|/2$.
    1. As saídas de uma mesma rede compartilham suas camadas ocultas, de modo que seus erros
       são correlacionados. Para $m = 2$ e correlação $c$ entre $X_1$ e
       $X_2$, mostre que o viés passa a ser $\sigma \sqrt{(1 - c)/\pi}$.
    1. Na Double DQN, a rede-alvo avalia a ação selecionada pela rede
       online, e os erros das duas redes são correlacionados.
       Modele a estimativa avaliadora da ação $a$ como
       $Y_a = \rho X_a + \sqrt{1 - \rho^2}\, Z_a$, em que $Z_1, \ldots, Z_m$
       têm média zero e variância $\sigma^2$ cada e são independentes de
       $X_1, \ldots, X_m$, de modo que $Y_a$ tem variância $\sigma^2$ e
       correlação $\rho$ com $X_a$. Mostre que o viés de
       $Y_{\mathrm{argmax}_a X_a}$ é $\rho\, \mathbb{E}[\max_a X_a]$.
    1. Verifique os itens (a) e (c) modificando a simulação da
       :numref:`subsec_dqn-max-bias`: use duas ações e gere a segunda
       estimativa como `rho * est + np.sqrt(1 - rho**2) * noise` com um novo ruído
       normal padrão `noise`, para $\rho \in \{0, 0.5, 0.9\}$.
   :exlabel:`ex_dqn-max-bias-closed-form`

<!--en:666f19a7-->
1. [code] **Reutilização no replay e capacidade do buffer.** ● Assim que o buffer acumula
   `warmup` transições, `train_dqn` dá um passo de gradiente em
   `batch_size` $= 128$ transições amostradas uniformemente a cada `train_freq`
   $= 2$ passos de ambiente. Com a capacidade padrão, nenhuma transição é
   descartada.
    1. Mostre que uma transição armazenada no passo $t_0 \geq 1000$ é amostrada cerca de
       $64 \ln(50{,}000/t_0)$ vezes em esperança ao longo da execução, e avalie
       essa expressão para $t_0 \in \{1000, 25{,}000, 49{,}000\}$. Dados de qual fase
       do treinamento dominam as atualizações?
    1. Com uma capacidade de 500 transições, quantas vezes em esperança uma transição é amostrada
       enquanto permanece no buffer cheio? Compare esse valor com o do
       item (a).
    1. Ajuste `buffer_size` para $500$ e para $5000$, e reduza `warmup` para 500
       na capacidade menor, já que `train_dqn` aguarda até que o buffer
       contenha `warmup` transições. Treine uma semente para cada capacidade e
       compare a curva de retorno e a trajetória do valor no estado inicial com a
       execução padrão. Em que estágio do treinamento o prejuízo aparece?
    1. Um buffer pequeno tanto correlaciona as transições de um minilote quanto
       descarta estados antigos. Para separar os dois efeitos, mantenha a capacidade
       padrão e altere `ReplayBuffer.sample` para retornar `batch_size`
       transições consecutivas a partir de um índice inicial sorteado uniformemente. Compare
       essa execução com a execução de capacidade 500. Qual dos dois efeitos
       explica o prejuízo observado no item (c)?
   :exlabel:`ex_dqn-shrink-buffer`

<!--en:4d7d3a57-->
1. [code] **O período de sincronização.** ● `train_dqn` copia os pesos online para
   a rede-alvo a cada `sync_every` $= 250$ passos de ambiente, o que equivale
   a cada 125 passos de gradiente.
    1. A :numref:`subsec_dqn-ablation` limita todo valor após $n$
       sincronizações por $(1 - \gamma^n)/(1 - \gamma)$. Avalie esse limite
       ao final do orçamento para `sync_every`
       $\in \{10, 50, 250, 1000, 5000\}$, contando as sincronizações que
       se seguem ao primeiro passo de gradiente.
    1. Reexecute o braço da DQN com esses cinco valores, duas sementes para cada um, e registre
       a avaliação gulosa ao fim do orçamento e a trajetória do valor no estado
       inicial. Qual extremo da varredura se comporta como a execução sem
       rede-alvo? Em qual extremo o limite do item (a) restringe o patamar que a execução
       consegue alcançar?
    1. O limite supõe que todo valor começa em zero e que a rede online
       se ajusta exatamente aos seus alvos entre sincronizações. Com
       `sync_every` $= 250$, registre $\max_a Q_w(s_0, a)$ imediatamente antes de cada uma
       das primeiras 40 sincronizações de uma semente e trace-o junto com o
       limite. Onde a execução cruza o limite pela primeira vez, e qual das duas
       suposições esse cruzamento viola?
   :exlabel:`ex_dqn-sync-period`

<!--en:4d8f3f9a-->
1. **Alvos de n passos a partir do replay.** ● Vários sucessores da DQN substituem o
   alvo de um passo da :eqref:`eq_dqn_target` por um alvo de $n$ passos — o
   retorno de $n$ passos da :numref:`sec_actorcritic` com um máximo em sua extremidade:

   $$y^{(n)}_t = \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n \max_{a'} Q_{w^-}(s_{t+n}, a'),$$

   escrito aqui para um episódio que continua além do passo $t + n$.
    1. `ReplayBuffer.sample` retorna transições isoladas. O que o
       buffer precisa armazenar e como `sample` deve escolher seus índices para que
       $y^{(n)}_t$ possa ser construído?
    1. Escreva $y^{(n)}_t$ para um episódio que termina no passo $t + j$ com
       $j < n$. Como ele muda quando o episódio é truncado no passo
       $t + j$?
    1. As ações $a_{t+1}, \ldots, a_{t+n-1}$ foram escolhidas pela
       política de comportamento $\epsilon$-gulosa de uma rede mais antiga. Para $n = 2$ e
       $Q_{w^-} = Q^*$, escreva $\mathbb{E}[y^{(2)}_t \mid s_t, a_t]$ e mostre que essa esperança
       só coincide com o alvo de um passo de $Q^*$ se $a_{t+1}$ for gulosa em relação a
       $Q^*$ com probabilidade um. O valor de qual política o alvo de $n$ passos
       estima?
    1. Os retornos de $n$ passos da :numref:`sec_actorcritic` não levantaram a
       questão do item (c). Por que não?
   :exlabel:`ex_dqn-nstep-replay`

<!--en:b24c3ccb-->
1. [code] **Baird com rede-alvo.** ●● A DQN calcula seu bootstrapping
   a partir de uma cópia congelada dos pesos. No cálculo do contraexemplo de
   Baird na :numref:`subsec_dqn-deadly-triad`, calcule `delta` a partir de
   uma cópia `w_target` como `gamma * (Phi @ w_target)[6] - Phi @ w` e faça
   `w_target = w.copy()` a cada $k$ varreduras.
    1. Execute $100{,}000$ varreduras para $k \in \{1, 10, 30, 100, 300, 1000\}$ e
       trace tanto a norma do supremo de $\mathbf{w}$ quanto o maior erro de valor
       $\max_i |(\Phi \mathbf{w})_i|$. Para quais valores de $k$ a iteração
       converge, e como sua velocidade depende de $k$? Por que a norma do supremo
       de $\mathbf{w}$ não tende a zero quando os valores tendem?
    1. Mostre que as sete linhas de `Phi` são linearmente independentes, de modo que
       qualquer vetor de valores-alvo é representado exatamente por algum
       $\mathbf{w}$. Deduza que, se a regressão entre duas
       sincronizações fosse resolvida de forma exata, cada sincronização mapearia
       os valores $\mathbf{v}$ em $\gamma P \mathbf{v}$ sob qualquer ponderação
       positiva dos estados. Use esse fato para explicar ambos os extremos do item (a).
    1. No contraexemplo de Tsitsiklis e Van Roy, dois estados não terminais
       têm valores $w$ e $2w$ para um único peso $w$, e todas as recompensas são
       nulas. O primeiro estado transita para o segundo, e o segundo permanece onde
       está com probabilidade $1 - \xi$ e termina caso contrário. Atribua pesos iguais a ambos
       os estados. Mostre que a regressão exata de mínimos quadrados para os alvos
       de um peso congelado $w_k$ produz
       $w_{k+1} = \gamma (6 - 4\xi)\, w_k / 5$, e que a iteração de semigradiente
       sem rede-alvo diverge sob a mesma condição
       sobre $\gamma$ e $\xi$.
    1. Ambos os exemplos contêm os três ingredientes da tríade. Qual
       propriedade da classe de funções separa o exemplo que uma rede-alvo
       corrige daquele que ela não consegue corrigir?

    *Adaptado de Richard S. Sutton e Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Exemplo 11.1.*
   :exlabel:`ex_dqn-baird-target-network`

<!--en:a9593da7-->
1. [extended] **LayerNorm em vez de rede-alvo.** ●●
   :citet:`Gallici.Fellows.Ellis.ea.2025` provam que uma rede Q suficientemente
   larga com LayerNorm, treinada com uma penalidade $\ell_2$ sobre os pesos
   de sua última camada, satisfaz uma condição de estabilidade para o
   aprendizado por diferença temporal sem rede-alvo, mesmo em dados off-policy. Nos experimentos dos autores, a LayerNorm sozinha bastou em todos os ambientes,
   exceto no contraexemplo de Baird.
    1. Insira uma LayerNorm após cada camada linear oculta de `make_qnet`,
       antes da ReLU, e reexecute o braço sem rede-alvo em três
       sementes. Compare as trajetórias do valor no estado inicial e as avaliações gulosas
       com ambos os braços da :numref:`subsec_dqn-ablation`.
    1. Adicione as mesmas camadas ao braço da DQN, que mantém sua rede-alvo.
       O que a LayerNorm altera nesse caso?
    1. Se alguma semente do item (a) ainda divergir, adicione uma penalidade $\ell_2$ sobre os
       pesos da última camada linear e encontre o menor coeficiente
       que evita a divergência. O que um coeficiente grande faz com os
       valores aprendidos?
    1. O teorema trata de redes suficientemente largas e de uma atualização
       regularizada. Quais de suas hipóteses seu experimento satisfaz? Quais
       resultados nos itens de (a) a (c) contradiriam a afirmação do artigo, e
       quais apenas cairiam fora de seu escopo?
   :exlabel:`ex_dqn-layernorm`

<!--en:42be191d-->
[Discussões](https://d2l.discourse.group/t/36804)

<!--en:486893f4-->
Redes Q Profundas, Buffers de Replay e Double DQN<br>**a tríade mortal · contraexemplo de Baird · replay de experiência · redes-alvo · viés de maximização · Double DQN**

<!--en:09051ca5-->
::: {.slide title="Por Que o Q-Learning Neural Ingênuo Explode Acima de 10^8"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:cd1bcb68-->
- **Laço de retroalimentação descontrolado:** no CartPole ($V^\infty = 100$ com $\gamma = 0.99$), ajustar $Q_w(s, a)$ diretamente sobre $1 + \gamma \max_{a'} Q_w(s', a')$ eleva $Q_w(s', \cdot)$ por meio dos pesos compartilhados, empurrando as predições para além de **$10^8$** enquanto o retorno guloso despenca para $\sim 9$.

<!--en:6458e095-->
- **O avanço da DQN (Mnih et al., 2015):** replay de experiência e uma rede-alvo congelada $Q_{w^-}$ estabilizam o aprendizado de valor off-policy.

<!--en:1748ced5-->
::: {.slide title="Por Que Atualizações por Semigradiente Conflitam com Mínimos Quadrados"}

<!--en:470751d7-->
[Fontes de Instabilidade]{.kicker}

<!--en:6e52c0f2-->
- **Alvos móveis:** passos de semigradiente mantêm $y$ fixo ao atualizar $w$, portanto não correspondem à descida de gradiente em nenhuma perda fixa.

<!--en:fa09cfc0-->
- **Descompasso de normas:** a atualização de Bellman é uma contração na norma do supremo $\|\cdot\|_\infty$, ao passo que a regressão neural projeta em uma norma $L_2(d)$ ponderada por visitação que pode expandir $\|\cdot\|_\infty$.

<!--en:d4f25bd9-->
::: {.slide title="A Tríade Mortal e o Contraexemplo de Baird"}

<!--en:db0f0718-->
[Teoria Fundamental]{.kicker}

<!--en:bc6dbafd-->
- **A tríade mortal (Sutton & Barto, 2018):** a instabilidade surge quando **aproximação de funções**, **bootstrapping** e **dados off-policy** se combinam simultaneamente.

<!--en:3bd7a315-->
- **Contraexemplo de 7 estados de Baird (1995):** função valor linear $v = \Phi \mathbf{w}$ (8 pesos, 7 estados), recompensas nulas em toda parte ($V^* = \mathbf{0}$, exatamente representável por $\mathbf{w} = \mathbf{0}$) e atualizações esperadas exatas (ruído zero).

<!--en:824ae128-->
- Sob ponderação uniforme off-policy dos estados ao avaliar uma política que sempre salta para o estado 7, $\|\mathbf{w}\|_\infty$ diverge exponencialmente de $10 \to 335$.

<!--en:800afc5b-->
::: {.slide title="Onde Vivem os Algoritmos Dentro da Tríade Mortal"}

<!--en:e9c6b82f-->
[Taxonomia Algorítmica]{.kicker}

<!--en:1092ca7e-->
- **Quaisquer dois ingredientes podem convergir:**
  - *Bootstrapping + off-policy (sem rede):* o **Q-learning tabular** converge por contração em $\|\cdot\|_\infty$.
  - *Aproximação de funções + bootstrapping (on-policy):* o **TD($0$) linear / ator-crítico** converge sob a distribuição estacionária da política avaliada (Tsitsiklis & Van Roy, 1997).
  - *Aproximação de funções + off-policy (sem bootstrapping):* a **clonagem de comportamento** é aprendizado supervisionado padrão com alvos fixos.

<!--en:1334c912-->
- **Interseção central:** a DQN e o RL offline combinam os três ingredientes, exigindo estabilização arquitetural.

<!--en:9bd23766-->
::: {.slide title="Dois Dispositivos Arquiteturais: Replay e Redes-Alvo"}

<!--en:d9229db3-->
[Arquitetura da DQN]{.kicker}

<!--en:dcc216fe-->
- **Dispositivo 1 — buffer de replay de experiência:** armazena transições $(s, a, r, s', \textrm{term})$ em um anel circular e amostra minilotes uniformes, quebrando a correlação temporal e reutilizando cada transição dezenas de vezes.

<!--en:0198cf3d-->
- **Dispositivo 2 — rede-alvo congelada ($Q_{w^-}$):** calcula o bootstrapping $\max_{a'} Q_{w^-}(s', a')$ a partir de uma cópia congelada dos pesos sincronizada apenas a cada $C = 250$ passos de ambiente, mantendo os alvos estacionários por $125$ passos de gradiente.

<!--en:6f93c5df-->
::: {.slide title="Replay de Experiência: Buffer Circular Pré-Alocado" layout="tight"}

<!--en:db513a2b-->
[Mecânica do Replay]{.kicker}

<!--en:cfc13c85-->
- **Buffer circular em anel ($200{,}000$ posições):** sobrescreve as transições mais antigas em `ptr = (ptr + 1) % cap` e amostra minilotes uniformes de $128$ transições descorrelacionadas de 1 passo.

<!--en:f30d83c6-->
::: {.slide title="Replay de Experiência: Buffer Circular Pré-Alocado (Código)" layout="tight"}

<!--en:db513a2b-2-->
[Mecânica do Replay]{.kicker}

<!--en:fe7c93aa-->
::: {.slide title="Regressão com Rede-Alvo e Perda de Huber Limitada"}

<!--en:90a8fefb-->
[Implementação da Atualização]{.kicker}

<!--en:79e8791c-->
Entre sincronizações (a cada $C = 250$ passos), $Q_w$ resolve uma regressão estacionária de Huber, com a norma do gradiente limitada em `10.0`:

<!--en:8320039f-->
::: {.slide title="O Laço de Treinamento da DQN no CartPole" layout="tight"}

<!--en:b0a65151-->
[Laço de Treinamento]{.kicker}

<!--en:d77fcefa-->
Após um aquecimento de $1{,}000$ passos, `train_dqn` age de forma $\epsilon$-gulosa ($\epsilon: 1.0 \to 0.05$ ao longo de $10\text{k}$ passos), atualiza a cada `train_freq = 2` passos e sincroniza $w^- \leftarrow w$ a cada `sync_every = 250` passos (ou a cada passo quando `use_target=False`):

<!--en:4620fd49-->
::: {.slide title="O Laço de Treinamento da DQN no CartPole (cont.)" layout="tight"}

<!--en:b0a65151-2-->
[Laço de Treinamento]{.kicker}

<!--en:7df0f4b2-->
Cada passo no ambiente executa uma ação, armazena a transição e, em seguida, treina e sincroniza conforme seus respectivos cronogramas:

<!--en:7f1aa261-->
Armazene sempre `float(terminated)`, nunca `terminated or truncated`, para que episódios que atingem o limite de 500 passos do CartPole continuem fazendo bootstrapping de seu valor de continuação.

<!--en:405891d6-->
::: {.slide title="Ablação: Retornos de Comportamento com e sem Sincronização de Alvo"}

<!--en:2f6749f2-->
[Ablação da Rede-Alvo]{.kicker}

<!--en:ea26f3b3-->
- Com a rede-alvo congelada atualizada a cada $250$ passos (**DQN**), todas as sementes sobem do retorno da política aleatória ($\sim 20$) para centenas de passos (com a exploração $\epsilon = 0.05$ ainda sorteando aleatoriamente $1$ em cada $20$ ações).

<!--en:4461ad27-->
- **Sem rede-alvo** (`use_target=False`, sincronizando a cada passo), a política colapsa para $\sim 9$ passos em todas as sementes e jamais se recupera.

<!--en:fd8ab646-->
::: {.slide title="Limitando a Propagação de Valor ao Longo das Sincronizações"}

<!--en:81350fdb-->
[Por Que a Rede-Alvo Funciona]{.kicker}

<!--en:2a98ddb3-->
- Sem rede-alvo, os pesos compartilhados elevam $Q_w(s', \cdot)$ junto com $Q_w(s, a)$, levando $\max_a Q_w(s_0, a) > 10^8$.

<!--en:094c384d-->
- **Limite por sincronização:** se os valores começam em $0$ e se ajustam exatamente aos alvos entre sincronizações, após $n$ sincronizações com $r=1$ nenhum valor pode exceder:
  $$Q \le \sum_{k=0}^{n-1} \gamma^k = \frac{1 - \gamma^n}{1 - \gamma}$$

<!--en:237ccba5-->
- Ao longo de $50{,}000$ passos ($n \approx 196$ sincronizações após o aquecimento), o limite vale $\approx 86$; a generalização neural eleva $\max_a Q_w(s_0, a)$ ligeiramente acima dessa curva em direção ao teto verdadeiro de $100$.

<!--en:a719fa6e-->
::: {.slide title="Avaliação Gulosa Periódica em Orçamentos Fixos de Passos"}

<!--en:024ded35-->
[Avaliação de Política]{.kicker}

<!--en:0aeed4eb-->
Curvas de retorno de treinamento misturam ações exploratórias $\epsilon$-gulosas com melhorias da política. Avaliar a **política gulosa** determinística ($\operatorname{argmax}_a Q_w(s, a)$) por 10 episódios em marcos fixos de $5{,}000$ passos fornece um retrato não viesado do progresso:

<!--en:9f7466b0-->
- **Progresso da DQN:** os retornos gulosos ficam em torno de $50$–$250$ nos primeiros $30{,}000$ passos e depois atingem o teto de $500$ passos na maioria das sementes entre $35{,}000$ e $45{,}000$ passos (embora algumas sementes recuem temporariamente).

<!--en:f042b146-->
- **Sem rede-alvo:** jamais ultrapassa $\sim 10$ passos em nenhum ponto de avaliação ao longo de toda a execução de $50{,}000$ passos.

<!--en:7122e43b-->
::: {.slide title="Auditando Estimativas de Valor Contra Retornos Realizados"}

<!--en:b9106305-->
[Calibração de Valor]{.kicker}

<!--en:d38551fc-->
Um retorno guloso alto mostra que o *ordenamento pelo argmax* é bom, e não que as *predições de valor* sejam precisas. Seguindo van Hasselt, Guez & Silver (2016), `audit` compara $\max_a Q_w(s_0, a)$ com o retorno descontado real de 500 passos da política (teto de $(1 - 0.99^{500})/0.01 \approx 99.3$):

<!--en:1578fc72-->
- Nas sementes resolvidas, $Q_w(s_0, a)$ fica a $\sim 8$ pontos de $99.3$; nas sementes que falham (em que a política deixa a haste cair cedo), a rede frequentemente **superestima** seu próprio retorno descontado em $20+$ pontos.

<!--en:97b51fe1-->
::: {.slide title="Viés de Maximização: Por Que Tomar o Máximo Superestima"}

<!--en:bc589876-->
[Viés de Superestimação]{.kicker}

<!--en:4c82cfe3-->
- Pela desigualdade de Jensen, o máximo de estimativas ruidosas possui viés para cima: $\mathbb{E}[\max_a \hat{Q}(s', a)] \ge \max_a \mathbb{E}[\hat{Q}(s', a)]$ (Thrun & Schwartz, 1993).

<!--en:17577cfb-->
- Para $m = 4$ ações com valor verdadeiro $0$ e ruído independente $\mathcal{N}(0, 1)$, o estimador simples $\max_a \hat{Q}(a)$ tem média **$+1.03$**.

<!--en:f5941ee7-->
- **O estimador duplo (van Hasselt, 2010):** selecionar $a^\star = \operatorname{argmax}_a \hat{Q}^{(1)}(a)$ com uma estimativa e avaliar $\hat{Q}^{(2)}(a^\star)$ com uma segunda estimativa independente tem esperança **$0.000$** para qualquer número de ações $m$.

<!--en:e70eeab7-->
::: {.slide title="Double DQN: Desacoplando Seleção e Avaliação"}

<!--en:85d73890-->
[Double DQN]{.kicker}

<!--en:391ab3f7-->
- **Seleção e avaliação desacopladas (van Hasselt et al., 2016):** reutiliza a rede online $Q_w$ para *selecionar* $a^\star$ e a rede-alvo $Q_{w^-}$ para *avaliá-la*.

<!--en:6c00916a-->
::: {.slide title="Expondo a Superestimação com 18 Ações Duplicadas"}

<!--en:e6766613-->
[Auditoria com 18 Ações]{.kicker}

<!--en:afd57b88-->
Oferecer cada um dos 2 empurrões do CartPole $9$ vezes (`copies=9`, 18 ações — o tamanho do conjunto de ações do Atari) mantém inalterados $Q^*$ e o teto $V^\infty = 100$, mas força $\max_{a'}$ a escolher a mais sortuda entre $9$ cabeças de ação ruidosas:

<!--en:bfea2a5c-->
- Com 18 ações, **a DQN padrão termina de $10$ a $30$ pontos acima do teto impossível de $100$ em todas as sementes**, ao passo que a **Double DQN** reduz as estimativas em $10$–$25$ pontos, mantendo-as próximas de $100$.

<!--en:c83ebc57-->
::: {.slide title="A Double DQN Mantém Estimativas de 18 Ações Perto do Teto"}

<!--en:cdbe23e5-->
[Comparação das Trajetórias de Valor]{.kicker}

<!--en:816c0ca8-->
- Acompanhar $\max_a Q_w(s_0, a)$ ao longo do treinamento na tarefa CartPole com 18 ações mostra a DQN padrão cruzando o teto teórico de $100$ antes de $40{,}000$ passos e continuando a subir conforme o viés de maximização se retroalimenta pelo bootstrapping.

<!--en:5de72181-->
- O alvo desacoplado da Double DQN mantém a trajetória de valor limitada perto do teto contínuo verdadeiro de $100$.

<!--en:a712b046-->
::: {.slide title="Teste de Conceitos: Tríade, Taxas de Sincronização e Espaços de Tokens"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:1775cdbb-->
Analise estas três questões de projeto:

<!--en:3e0b5ed6-->
1. **Identificação na tríade:** qual(is) ingrediente(s) da tríade mortal está(ão) ausente(s) em (a) Q-learning tabular, (b) REINFORCE on-policy com rede neural e (c) clonagem de comportamento?

<!--en:c976ac55-->
2. **Desacelerando o período de sincronização:** se aumentarmos `sync_every` de $C = 250$ para $C = 1{,}000$ em nosso orçamento de $50{,}000$ passos (aquecimento de $1{,}000$ passos), qual será o limite superior teórico $(1 - \gamma^n)/(1 - \gamma)$ sobre $Q(s_0, a)$ após $n = 49$ sincronizações com $\gamma = 0.99$?

<!--en:37199cdf-->
3. **Q-learning para LLMs:** por que não treinamos uma DQN padrão sobre o vocabulário de $m = 10^5$ tokens de um modelo de linguagem?

<!--en:557b98b6-->
**Respostas:**

<!--en:58007ad6-->
1. (a) Sem **aproximação de funções**; (b) sem **bootstrapping** e sem **dados off-policy**; (c) sem **bootstrapping**.

<!--en:9347ea17-->
2. Com $n = 49$ sincronizações, $(1 - 0.99^{49}) / 0.01 \approx \mathbf{38.9}$ — uma sincronização de alvo lenta demais estabiliza a regressão, mas sufoca a propagação de valor.

<!--en:9dc336cb-->
3. O máximo esperado de $m = 10^5$ variáveis de ruído com variância unitária é $\approx \mathbf{4.4\sigma}$ (limitado por $\sqrt{2 \ln 10^5} \approx 4.8\sigma$, e $Q_{w^-}$ permanece fortemente correlacionada com $Q_w$), gerando um enorme viés de maximização entre as $10^5$ cabeças.

<!--en:c5f03741-->
::: {.slide title="Resumo: Estabilizando o Aprendizado Profundo de Valor Off-Policy"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:e6a8810d-->
| Componente / variante | Mecanismo | Modo de falha evitado | Custo / contrapartida |

<!--en:2c1036ed-->
| **Replay de experiência** | Amostragem uniforme de minilotes em buffer circular | Correlação temporal e esquecimento catastrófico | Exige alvo off-policy; usa transições isoladas de 1 passo |

<!--en:226bca0c-->
| **Rede-alvo ($Q_{w^-}$)** | Cópia congelada sincronizada a cada $C = 250$ passos | Laço de retroalimentação explosivo ($Q(s_0) > 10^8$) | Propaga recompensa $1$ passo de horizonte por sincronização |

<!--en:3d051f78-->
| **Máscara de término** | Mascara o bootstrapping em `terminated`, não em `truncated` | Ensinar falsamente que sobreviver até o passo 500 vale $0$ | Aprende o valor contínuo $V^\infty = 1/(1-\gamma) = 100$ |

<!--en:ebfe42b6-->
| **Double DQN** | $Q_{w^-}(s', \operatorname{argmax}_{a'} Q_w(s', a'))$ | Viés positivo de maximização sobre muitas ações | $1$ passagem direta online extra por atualização |
