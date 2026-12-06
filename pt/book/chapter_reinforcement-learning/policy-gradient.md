<!--en:765ae55e-->
# Gradiente de Política

<!--en:18a2f980-->
Na :numref:`sec_imitation`, uma política aprendeu com um especialista, dando um passo de subida na log-probabilidade de cada ação demonstrada com todas as ações ponderadas por um. Na :numref:`sec_optimal_control`, um planejador diferenciou equações de transição conhecidas $f(\mathbf{x}_t, \mathbf{u}_t)$ para calcular ganhos de Riccati reversos. Suponha agora que não haja nem um especialista nem um modelo diferenciável conhecido do ambiente — apenas as próprias tentativas do agente e a recompensa obtida em cada tentativa. Um palpite óbvio mantém a atualização de clonagem e altera os pesos: elevar a log-probabilidade de cada ação que o agente executou, ponderada pelo retorno do episódio ao qual ela pertence, de modo que ações de episódios bem-sucedidos se tornem mais prováveis. Esse palpite tem fundamento teórico? Como o retorno esperado muda quando os parâmetros $\theta$ da política se movem?

<!--en:9ac3789b-->
Ronald Williams respondeu a essa pergunta em 1992 :cite:`Williams.1992`. A média da atualização sugerida é o gradiente do retorno esperado, de modo que o palpite é subida de gradiente estocástica, e ele chamou o algoritmo de REINFORCE. O retorno de um episódio depende das probabilidades de transição do ambiente, que o agente desconhece; ainda assim, a estimativa precisa apenas de episódios amostrados e das próprias log-probabilidades da política. Escrever a política explicitamente como uma função $\pi_\theta(a \mid s)$ também supera uma limitação das tabelas de valores da :numref:`sec_qlearning`. Agir de forma gulosa em uma tabela exige um máximo sobre uma lista finita de ações, ao passo que uma política parametrizada pode produzir um torque ou uma distribuição sobre um vocabulário de tokens. A mesma identidade, aplicada à distribuição do próximo token de um modelo de linguagem, treina modelos de raciocínio a partir de uma única recompensa atribuída à resposta finalizada.

<!--en:5fee8714-->
Deduzimos o estimador a partir do menor problema com gradiente de política e o executamos na tarefa com verificador da :numref:`sec_mdp`, em que cada gradiente pode ser calculado de forma exata, e no lago. Ele está correto em média, mas exige episódios novos após cada atualização, e um lote pequeno deixa bastante ruído.

<!--en:1e5b5377-->
## Parametrizando a Política

<!--en:3d1e860b-->
A subida de gradiente exige uma política que mude suavemente com seus parâmetros. Uma política determinística é um argmax, que é constante por partes: uma pequena mudança nos parâmetros ou não altera nada ou troca a ação. As probabilidades de uma política estocástica podem variar em qualquer quantidade pequena.

<!--en:a84cd6be-->
### Preferências Softmax

<!--en:ad4dd53f-->
`Policy.tabular` da :numref:`sec_imitation` armazena um parâmetro $\theta_{s,a}$, chamado de *preferência*, para cada par estado-ação. Um softmax sobre as ações transforma as preferências no estado $s$ em probabilidades:

<!--en:62e0dc01-->
Essa é a regressão softmax da :numref:`sec_softmax` tendo um índice de estado como entrada, a mesma política ajustada pela clonagem de comportamento. A tabela de zeros resulta na política uniforme. Diferentemente de $Q(s,a)$, uma preferência não é uma estimativa de retorno; somar a mesma constante a todas as preferências em um estado deixa a política inalterada.

<!--en:32c59112-->
### A Função Escore

<!--en:a2491da0-->
O softmax é fácil de diferenciar. Como $\log \pi_\theta(a \mid s) = \theta_{s,a} - \log \sum_{a''} e^{\theta_{s,a''}}$, a derivada em relação à preferência $\theta_{s,a'}$ de qualquer ação $a'$ no mesmo estado é

<!--en:ba65204a-->
e a derivada em relação às preferências em todos os demais estados é zero. O vetor $\nabla_\theta\log\pi_\theta(a\mid s)$ é chamado de *função escore*. Em palavras, aumentar a log-probabilidade de $a$ significa elevar sua própria preferência e reduzir cada preferência em $s$ proporcionalmente à sua probabilidade. Escrevendo $e_a$ para o vetor indicador da ação $a$, a linha do escore em $s$ é $e_a - \pi_\theta(\cdot \mid s)$. Suas componentes somam zero, de modo que o escore não tem componente ao longo da única direção que mantém a política inalterada: somar uma constante a todas as preferências em $s$. Verificamos a fórmula contra a diferenciação automática de `Policy.log_prob` em uma tabela aleatória:

<!--en:868aa8cb-->
O JAX diferencia uma função, não um módulo *in-place*, por isso a verificação passa a rede da política de volta para `log_prob` e calcula `nnx.grad` em relação a ela, assim como faz `policy_step`.

<!--en:dd27cf6c-->
O gradiente de `log_prob` da biblioteca no estado 6 e na ação 2 coincide com a :eqref:`eq_softmax_score`, e é zero em todas as outras linhas da tabela.

<!--en:d6236e11-->
## O Gradiente de Política

<!--en:dcef83f6-->
Qual é o gradiente do retorno esperado, e ele pode ser estimado a partir dos próprios episódios do agente? A resposta é mais transparente com um único estado e mantém sua forma para trajetórias.

<!--en:c392d439-->
### O Menor Caso

<!--en:74e9b017-->
Considere um estado e duas ações com preferências $\theta_1$ e $\theta_2$. A ação 1 recebe recompensa $1$ e a ação 2 recebe $0$. Escreva $p = \pi_\theta(1)$. A recompensa esperada é $J(\theta) = p$ e, pela :eqref:`eq_softmax_score`, sua derivada em relação a $\theta_1$ é $p(1 - p)$. Suponha que não pudéssemos calcular $p$, mas apenas testar ações. A derivada ainda pode ser escrita como uma média sobre as próprias ações da política. Multiplique e divida cada termo por $\pi_\theta(a)$:

<!--en:e1f13b10-->
Portanto, uma ação amostrada, com sua recompensa multiplicada por seu escore, é uma estimativa da derivada. Com probabilidade $p$, a amostra é a ação 1, cuja recompensa é $1$ e cujo escore é $1 - p$; com probabilidade $1 - p$, a recompensa é zero, assim como a estimativa. A média é $p(1 - p)$, a própria derivada. O segundo momento é $p(1-p)^2$, de modo que o desvio padrão é $(1-p)\sqrt{p(1-p)}$, que é

<!--en:778347fc-->
vezes a média. Quando a ação recompensada é rara, a estimativa está correta em média, mas é inútil em quase todo sorteio individual: quase sempre vale zero e, ocasionalmente, é cerca de $1/p$ vezes grande demais. Tirar a média de $n$ sorteios independentes divide essa razão por $\sqrt n$.

<!--en:0522dfdd-->
O lago apresenta a mesma estrutura no início do aprendizado. A política uniforme alcança o objetivo em cerca de $1.4\%$ dos episódios (veja a :numref:`sec_valueiter`), tanto no gelo calmo quanto no escorregadio, porque um comando uniformemente aleatório produz um movimento uniformemente aleatório. Um episódio que falha não ganha nada. Para $p = 0.014$, a razão é $8.4$, e um lote de 16 episódios não contém nenhum sucesso com probabilidade $(1 - 0.014)^{16} \approx 0.80$. Quatro em cada cinco lotes fornecem então uma estimativa nula. O restante desta seção realiza o mesmo cálculo com trajetórias no lugar das duas ações.

<!--en:1fe0f284-->
### Um Problema de Otimização sobre Trajetórias

<!--en:3dbf5358-->
No lago, um episódio é uma trajetória $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots, s_T)$ que termina no primeiro estado terminal $s_T$, de modo que seu comprimento $T$ é aleatório. O agente escolhe cada ação e o ambiente escolhe cada próximo estado; logo, a probabilidade de uma trajetória é o produto dos fatores da política, dos fatores do kernel de transição e da distribuição inicial $\mu_0$ da :numref:`sec_mdp`:

<!--en:ace8c561-->
Apenas os fatores da política dependem de $\theta$. O objetivo é o retorno esperado sobre essas trajetórias, com $R(\tau) = \sum_{t=0}^{T-1} \gamma^t r_t$:

<!--en:e285f867-->
O lago tem um estado inicial fixo, de modo que $J(\theta) = V^{\pi_\theta}(s_0)$ na notação da :numref:`sec_valueiter`. Na tarefa com verificador, $\mu_0$ é a distribuição uniforme sobre os quatro prompts.

<!--en:32c1454d-->
### O Truque da Derivada Logarítmica

<!--en:ae8d4541-->
O passo do menor caso aplica-se sem alterações. O retorno $R(\tau)$ de uma trajetória fixa não depende de $\theta$; apenas sua probabilidade depende. Passando o gradiente para dentro da soma e multiplicando e dividindo por $P(\tau;\theta)$, obtemos

<!--en:5647e274-->
isto é,

<!--en:8b503aba-->
A identidade $\nabla \log P = \nabla P / P$ é chamada de *truque da derivada logarítmica*. Ela transforma o gradiente de volta em uma média sobre as trajetórias produzidas pela política atual, as quais podemos amostrar. A soma sobre trajetórias é infinita, pois um episódio pode durar qualquer número de passos. Passar o gradiente para dentro continua sendo válido: sob uma política softmax, todo estado tem probabilidade positiva de alcançar um estado terminal em poucos passos, de modo que episódios longos são exponencialmente raros e cada passo soma um escore de norma limitada.

<!--en:168894b0-->
### Cancelamento das Probabilidades de Transição

<!--en:aaab4077-->
O gradiente ainda contém $\log P(\tau;\theta)$, e $P(\tau;\theta)$ contém o kernel de transição, que o agente desconhece. O logaritmo do produto na :eqref:`eq_traj_prob` é uma soma, e apenas os termos da política sobrevivem à diferenciação:

<!--en:44af7ec5-->
A :numref:`fig_rl_trajectory_chain` mostra a cadeia de fatores. A distribuição inicial e o kernel não dependem de $\theta$, de modo que seus logaritmos têm gradiente zero. O kernel ainda decide quais trajetórias amostramos, mas o estimador nunca o avalia. É isso que torna o método *livre de modelo*, além de explicitar a hipótese de que a dedução precisa: a dinâmica não pode depender dos parâmetros da política (o exercício :exref:`ex_policy-gradient-parameter-dependent-dynamics` retira essa hipótese).

<!--en:4a3306a9-->
![A probabilidade de uma trajetória como uma cadeia de fatores, $P(\tau;\theta) = \mu_0(s_0)\prod_t \pi_\theta(a_t \mid s_t)\,P(s_{t+1} \mid s_t, a_t)$. Apenas os fatores da política (em azul, acima da cadeia) dependem de $\theta$. A distribuição inicial e o kernel de transição (em cinza, abaixo) não dependem, de modo que seus logaritmos têm gradiente zero e o escore de uma trajetória é a soma dos escores da política, que pode ser calculada sem conhecer $P$.](../img/mdl-rl-trajectory-chain.svg)

<!--en:a0ec3c86-->
### O Estimador REINFORCE

<!--en:3095db29-->
Substituindo a soma de escores na :eqref:`eq_pg_gradient` e trocando a esperança por uma média sobre $n$ trajetórias $\tau_1, \ldots, \tau_n$ amostradas da política atual, obtemos

<!--en:707b56f1-->
Cada trajetória eleva a log-probabilidade de todas as ações que executou, em uma quantia proporcional ao seu retorno. Esse é o palpite da abertura, e cada termo tem esperança $\nabla_\theta J(\theta)$, de modo que $\hat u$ é uma estimativa não viesada do gradiente. O REINFORCE :cite:`Williams.1992` executa o passo de subida $\theta \leftarrow \theta + \eta\, \hat u$ com tamanho de passo $\eta$ e, em seguida, amostra um novo lote a partir da política atualizada. No lago, todo retorno é não negativo, portanto toda ação amostrada é impulsionada para cima. Ações que não foram amostradas perdem probabilidade por meio da parcela $-\pi_\theta(\cdot\mid s)$ do escore, e um episódio com retorno zero não altera nada.

<!--en:25cd73a9-->
A :numref:`fig_rl_score_ascent` ilustra um passo para um problema de um único passo com ação contínua, algo que um softmax sobre quatro ações não pode exibir como curva. A política é uma gaussiana $\mathcal{N}(a; \mu, 1)$, cujo escore em relação à média é $a - \mu$. Um episódio consiste em uma única ação $a$, de modo que seu retorno $R(a)$ é a recompensa dessa ação, e o passo se escreve $\mu \leftarrow \mu + \eta\, \frac{1}{n}\sum_i R(a_i)(a_i - \mu)$: a média desloca-se em direção às ações amostradas que pagaram mais. Doze amostras movem a média para $0.32$, enquanto o gradiente exato daria $0.52$.

<!--en:0668dbbe-->
![Um passo do REINFORCE em um problema de um passo. A política é $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$ com $\mu = 0$, e a recompensa é $R(a) = 0.4 + 2e^{-(a-2)^2/2}$, de modo que a recompensa esperada é $J = 0.92$ e o gradiente exato é $\mathrm{d}J/\mathrm{d}\mu = 0.52$. (a) Doze ações amostradas elevam cada qual sua própria log-probabilidade, ponderada por sua recompensa; todas as recompensas são positivas, portanto todas as setas apontam para cima. (b) O passo $\mu \leftarrow \mu + \eta\,\frac{1}{12}\sum_i R(a_i)(a_i - \mu)$ com $\eta = 1$ move a média de $0$ para $0.32$, na direção das ações com maior recompensa; o gradiente exato a teria movido para $0.52$.](../img/mdl-rl-score-ascent.svg)

<!--en:7130dbbc-->
## REINFORCE nos Exemplos Recorrentes

<!--en:27b4451a-->
A tarefa com verificador tem um passo por episódio e nenhuma transição, de modo que todas as grandezas podem ser calculadas de forma exata. O lago tem episódios de vários passos e um kernel de transição que a atualização nunca lê.

<!--en:b5194d2b-->
### A Tarefa com Verificador

<!--en:42eabb80-->
A tarefa com verificador da :numref:`sec_mdp` tem quatro prompts aritméticos $x$ e nove respostas candidatas $y$ compartilhadas por todos eles. A política é uma tabela $\theta$ com uma linha de preferências por prompt, $\pi_\theta(y \mid x)$ é o softmax da linha $x$, e o verificador paga $r(x, y) = 1$ pela resposta correta e $0$ caso contrário. Uma trajetória é uma única resposta a um prompt, com probabilidade $\mu_0(x)\,\pi_\theta(y \mid x)$ e sem nenhum kernel. A linha $x$ de $\theta$ afeta apenas a pontuação esperada do prompt $x$, $J_x(\theta) = \sum_y \pi_\theta(y \mid x)\, r(x, y)$, e, pela :eqref:`eq_softmax_score` com o prompt no lugar do estado, seu gradiente exato é uma soma de nove termos:

<!--en:47445218-->
O REINFORCE substitui essa soma por uma média sobre $K$ respostas amostradas. `verifier_step` amostra $K$ respostas para cada prompt, converte suas recompensas em pesos com a função `weighting` e move a linha de $\theta$ por `lr` $= \eta$ vezes a média ponderada dos $K$ escores. Com `weighting = lambda r: r`, os pesos são as recompensas e o passo é a :eqref:`eq_reinforce`; a :numref:`sec_baselines` passa outras ponderações. O avaliador é o argumento `reward`, de modo que o mesmo passo pode treinar contra um verificador diferente.

<!--en:4237cb5f-->
O verificador de correspondência exata recompensa apenas a resposta correta $y^*$, de modo que a estimativa para o prompt $x$ é $\frac{c}{K}\big(e_{y^*} - \pi_\theta(\cdot \mid x)\big)$, em que $c$ conta as respostas corretas entre as $K$. A contagem $c$ é binomial com probabilidade de sucesso $p = \pi_\theta(y^* \mid x)$; logo, a estimativa tem média $p\,(e_{y^*} - \pi_\theta(\cdot\mid x))$, o gradiente exato, e desvio padrão relativo $\sqrt{(1-p)/(Kp)}$: a razão do menor caso dividida por $\sqrt K$. Na tabela de referência, $p \approx 1/8$ nos dois prompts solúveis, portanto um grupo de $K = 16$ deve desviar-se em cerca de $0.66$ da norma do gradiente.

<!--en:22a2b4d7-->
A célula a seguir verifica essa previsão. Ela sorteia 10 000 estimativas na tabela de referência (com `lr=1.0`, o passo menos $\theta$ é a estimativa) e executa um passo com $\eta = 2$:

<!--en:80aadcfb-->
Uma estimativa desvia-se em $0.66$ da norma do gradiente, conforme previsto. O erro da média de $M$ estimativas continua caindo à medida que $M$ cresce, em média como $0.66/\sqrt M$, e não exibe piso: o estimador é não viesado. Cada estimativa equivale a uma contagem binomial por prompt solúvel, de modo que uma única média pode ficar bem abaixo dessa taxa ou até cerca do dobro acima dela. Em cada prompt solúvel, cerca de $12\%$ dos grupos não contêm nenhuma resposta correta, $(7/8)^{16} \approx 0.12$, e não contribuem nada. Em `8*8` e `9*9`, nos quais nenhuma candidata passa pelo verificador, todos os grupos ficam vazios: nenhuma quantidade de amostragem produz gradiente para um prompt que nenhuma resposta resolve. Um passo exato com $\eta = 2$ eleva o sucesso de $0.062$ para $0.077$, e um passo amostrado obtém desempenho semelhante na mediana. Um passo amostrado nunca reduz o sucesso nessa tarefa, pois o único escore com peso positivo é o da resposta correta.

<!--en:453924d2-->
### O Lago

<!--en:4e0afc88-->
No lago, um episódio tem vários passos e o kernel entra em cena. Usamos o lago calmo, em que cada comando move o agente conforme pretendido, em vez do gelo escorregadio das seções anteriores. O motivo é o quanto um único episódio informa sobre uma ação. No início uniforme, ambos os mapas produzem o mesmo passeio e a mesma probabilidade de sucesso de cerca de $1.4\%$. Porém, no gelo escorregadio, um comando move o agente em sua própria direção ou em qualquer uma das direções perpendiculares com probabilidade $1/3$ cada, de modo que a única coisa que ele controla é impedir que o agente se mova no sentido oposto. No início uniforme, isso torna o gradiente exato no gelo escorregadio três vezes menor em norma do que no gelo calmo, enquanto o ruído da estimativa de um episódio é aproximadamente o mesmo; logo, o lote precisa ser nove vezes maior para alcançar a mesma precisão (o exercício :exref:`ex_policy-gradient-theorem-table` deduz esse fator).

<!--en:f8eaf0dd-->
À medida que a política melhora, essa diferença aumenta: episódios bem-sucedidos no gelo escorregadio duram dezenas de passos em vez de seis, de modo que cada sucesso é repartido entre muito mais ações e descontado por $\gamma^{T-1}$. O REINFORCE ainda aprende no gelo escorregadio, porém lentamente (exercício :exref:`ex_policy-gradient-softmax-plateaus`).

<!--en:f45789b7-->
Removemos o limite padrão de 100 passos do Gymnasium para este mapa. O objetivo na :eqref:`eq_pg_objective` é definido sobre episódios completos, e a soma das recompensas de um episódio interrompido não corresponde ao seu retorno (veja a :numref:`sec_mdp`). Uma política softmax atribui probabilidade positiva a todas as ações; assim, neste mapa, todo episódio termina com probabilidade um, e o teto de 10 000 passos é apenas uma salvaguarda muito acima de qualquer episódio produzido nessas execuções:

<!--en:acee10d6-->
`Batch` armazena as transições de vários episódios em arrays planos, com o índice apontando para uma posição além do último passo de cada episódio. `episode_returns` calcula $R(\tau)$ para cada episódio, e `per_step` repete um valor por episódio ao longo dos passos daquele episódio, transformando um retorno no peso de cada uma de suas ações. O contêiner também registra o próximo estado e um indicador `term` que marca *terminado*, nunca *truncado*: pela regra da :numref:`sec_mdp`, um episódio cortado não alcançou um estado terminal. Aqui, todos os episódios no lago terminam, de modo que o indicador só importa quando episódios são cortados.

<!--en:5ac47bc4-->
`rollout` preenche um lote. Ele joga episódios completos com qualquer política escrita como uma função `policy(obs, rng) -> action`, o protocolo de atuação de `evaluate` na :numref:`sec_valueiter`, e acrescenta a cada passo o estado, a ação, a recompensa, o próximo estado e o indicador de término. Toda a aleatoriedade do agente vem do gerador `rng` do NumPy, de modo que a semente fixa todos os episódios amostrados.

<!--en:90526c54-->
O laço de treinamento reutiliza `policy_step` da :numref:`sec_imitation`, que executa um passo do otimizador sobre $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ ao longo dos $N$ passos de um lote. A clonagem de comportamento passava $w_t = 1$; o REINFORCE passa o retorno do episódio que contém o passo $t$. Internamente, `policy_step` minimiza o negativo dessa soma, uma *perda substituta*, cujo valor nada diz sobre o desempenho da política; apenas seu gradiente no $\theta$ atual — a estimativa — importa.

<!--en:7d7ef581-->
Dois detalhes diferem da :eqref:`eq_reinforce`. Primeiro, `policy_step` divide pelo número de passos $N$ em vez do número de episódios $n$, o que divide a estimativa pelo comprimento médio dos episódios do lote, um fator que varia de lote para lote. Segundo, o otimizador é o Adam com a taxa de aprendizado $0.1$ de `Policy.tabular`, e não o passo simples $\theta \leftarrow \theta + \eta\hat u$. A subida simples rasteja sempre que uma ação tem probabilidade pequena, pois pela :eqref:`eq_softmax_score` o gradiente de sua preferência carrega essa probabilidade como fator, ao passo que o Adam move cada coordenada aproximadamente pela sua taxa de aprendizado (o exercício :exref:`ex_policy-gradient-softmax-plateaus` compara os dois). O laço coleta um lote novo, pondera cada passo pelo retorno de seu episódio, executa uma atualização e produz o retorno médio do lote e seu número de passos:

<!--en:41092905-->
Treinamos doze agentes a partir da política uniforme, cada um com sua própria semente, e traçamos o retorno médio de cada lote de treinamento — uma estimativa de $J(\theta)$ — contra o teto $\gamma^5 \approx 0.774$ de um caminho de seis passos:

<!--en:10013f4a-->
O gráfico mostra a mediana das doze execuções, com uma faixa indo da mais lenta à mais rápida. A mediana começa plana porque, como previu o menor caso, a maioria dos lotes iniciais não contém nenhum sucesso e resulta em estimativa zero. Assim que um lote obtém sucesso, suas ações tornam-se mais prováveis, os sucessos passam a ocorrer com mais frequência e o retorno médio sobe rapidamente. Todas as execuções aproximam-se do teto tracejado em poucas dezenas de atualizações e permanecem um pouco abaixo dele, porque a política continua estocástica e às vezes sai do caminho mais curto. A próxima célula exibe a política aprendida pelo primeiro agente, com a ação mais provável e sua probabilidade em cada célula:

<!--en:d00085a8-->
A política concentra-se em um dos três caminhos mais curtos até o objetivo, escolhido pelos episódios que por acaso tiveram sucesso primeiro. Os buracos e o objetivo permanecem uniformes, pois nenhuma ação jamais é tomada ali. As células fora do caminho escolhido conservam a maior parte das preferências adquiridas nos primeiros episódios bem-sucedidos que passaram por elas. Elas mudam apenas quando um episódio se desvia por elas, o que se torna raro à medida que o caminho se consolida; entre visitas, o momento do Adam prolonga a última alteração por algumas dezenas de atualizações e depois elas permanecem paradas. Nada nesse laço avaliou o kernel de transição: `rollout` registrou os próximos estados amostrados pelo simulador, e a atualização leu apenas estados, ações e retornos. Esse é o cancelamento da :numref:`subsec_pg-cancellation` em ação, algo que a tarefa com verificador, por não ter kernel, não podia mostrar.

<!--en:33fb9e4b-->
## O Teorema do Gradiente de Política

<!--en:c978f12f-->
O REINFORCE pondera o escore de cada ação pelo retorno da trajetória inteira, incluindo recompensas que chegaram antes de a ação ser tomada. Uma ação não pode afetar recompensas já coletadas, de modo que essas recompensas não deveriam contribuir nada em média. O teorema do gradiente de política :cite:`Sutton.McAllester.Singh.ea.2000` torna isso preciso e reescreve o gradiente como uma média sobre os estados que a política visita, em vez de sobre trajetórias inteiras. Para enunciá-lo, faça a cadeia permanecer em seu estado terminal após o fim do episódio, com recompensa zero, de modo que $s_t$ esteja definido para todo $t$. Escreva $d^{\pi_\theta}_t(s) = \Pr(s_t = s)$ para a distribuição de $s_t$ sob $\pi_\theta$, e

<!--en:22311afe-->
para sua média descontada no tempo, a *distribuição descontada de ocupação de estados*. O fator $1-\gamma$ faz os pesos $\gamma^t$ somarem um, de modo que $d^{\pi_\theta}_\gamma$ é uma distribuição de probabilidade sobre os estados.

<!--en:fa871d2e-->
### Enunciado e Demonstração

<!--en:25143585-->
**Proposição (teorema do gradiente de política).** *Para o objetivo $J(\theta) = \mathbb{E}_{s_0 \sim \mu_0} [V^{\pi_\theta}(s_0)]$,*

<!--en:8d37cafc-->
**Demonstração.** Pela :eqref:`eq_pg_gradient` e pelo cancelamento, $\nabla_\theta J = \mathbb{E}\big[\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, R(\tau)\big]$. Em cada $t$, separe o retorno nas recompensas anteriores a $t$ e naquelas de $t$ em diante. As recompensas anteriores a $t$ estão fixas assim que o agente se encontra em $s_t$, enquanto $a_t$ ainda será sorteada, e o escore de $a_t$ tem média zero dado $s_t$: $\sum_a \pi_\theta(a \mid s)\nabla_\theta \log\pi_\theta(a\mid s) = \sum_a \nabla_\theta \pi_\theta(a\mid s) = \nabla_\theta 1 = 0$. Portanto, as recompensas anteriores contribuem zero. Para as recompensas de $t$ em diante, condicione em $(s_t, a_t)$: pela propriedade de Markov, sua soma descontada esperada é $\gamma^t Q^{\pi_\theta}(s_t, a_t)$. Isso resulta na primeira forma. Para a segunda, agrupe a soma em $t$ pelo estado visitado: para qualquer função $f$, $\mathbb{E}\big[\sum_t \gamma^t f(s_t, a_t)\big] = \sum_s \sum_t \gamma^t d^{\pi_\theta}_t(s)\ \mathbb{E}_{a \sim \pi_\theta(\cdot\mid s)} f(s, a)$, e substitua a definição de $d^{\pi_\theta}_\gamma$. Nos estados terminais, $Q^{\pi_\theta} = 0$, de modo que os passos após o fim de um episódio não contribuem nada. $\blacksquare$

<!--en:a089e776-->
### Consequências

<!--en:ab46ed47-->
O teorema tem três consequências. Primeiro, o escore no instante $t$ precisa apenas das recompensas de $t$ em diante, pois a demonstração removeu as anteriores como ruído de média zero; logo, um estimador que as descarte tem a mesma média e geralmente menos ruído. Segundo, o gradiente é uma média sobre os estados que a política visita, ponderada pela frequência e pela antecedência com que ela os visita; assim, um estado que a política raramente alcança recebe pouco gradiente, e um lote que nunca o visita atribui à sua linha uma estimativa exatamente igual a zero — é por isso que as células fora do caminho aprendido acima quase não mudam. Terceiro, muitas implementações omitem o fator $\gamma^t$ da primeira forma. Isso substitui $d^{\pi_\theta}_\gamma$ pela visitação não descontada de estados, altera o peso relativo de estados visitados tardiamente e, em geral, produz uma atualização que não é o gradiente de nenhum objetivo :cite:`Nota.Thomas.2020`. O exercício :exref:`ex_policy-gradient-discount-that-implementations-drop` examina essa diferença.

<!--en:7ccd180d-->
## Custos e Limitações

<!--en:b0b86ca3-->
### A Exigência de Dados On-Policy

<!--en:ab017358-->
O estimador da :eqref:`eq_reinforce` tira a média de trajetórias sorteadas da política *atual*. Após uma atualização, os parâmetros mudaram e as trajetórias já coletadas não seguem mais $P(\tau;\theta)$. Métodos com essa exigência são chamados de *on-policy* e coletam um novo lote para cada atualização. O Q-learning é *off-policy*: sua atualização aprende sobre a política gulosa a partir de transições geradas por qualquer política de comportamento (veja a :numref:`sec_qlearning`). Contamos os dados que o REINFORCE consome em passos de ambiente:

<!--en:c49c7657-->
A média de um lote atinge pela primeira vez $0.7$, cerca de $90\%$ do teto, após 25 a 50 atualizações, o que corresponde a 3000 a 7000 passos de ambiente. A execução completa de 256 atualizações usa cerca de 27 000 passos, pois cada atualização continua coletando um lote novo muito depois de a política ter parado de melhorar. No mesmo mapa, o Q-learning tabular com $\alpha = 0.9$ encontrou, em quase todas as execuções, uma tabela gulosa que alcança o objetivo, e a execução inteira levou cerca de 3500 passos (veja a :numref:`sec_qlearning`). Reutilizar um lote por várias atualizações é o remédio óbvio, mas é incorreto sem uma correção (exercício :exref:`ex_policy-gradient-breaking-policy-rule-purpose`).

<!--en:f19bfe1b-->
### Ausência de Viés e Variância

<!--en:47ab1d45-->
O lago, assim como a tarefa com verificador, permite uma verificação contra o gradiente exato, pois seu modelo é conhecido. Na :numref:`sec_valueiter`, o valor de uma política resolveu o sistema linear $V^\pi = r_\pi + \gamma P_\pi V^\pi$, em que $P_\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ e $r_\pi(s) = \sum_a \pi(a \mid s)\, r(s, a)$. O objetivo é, portanto,

<!--en:996939ee-->
Cada elemento de $P_{\pi_\theta}$ e $r_{\pi_\theta}$ é uma função suave de $\theta$, de modo que a diferenciação automática através da resolução do sistema linear fornece o $\nabla_\theta J$ exato. Os buracos e o objetivo são estados absorventes com recompensa zero em `TabularMDP.from_gym`, portanto o sistema leva em conta o término. Congelamos uma política `probe` após 16 atualizações da execução com semente 3, que já começou a subir nesse ponto:

<!--en:4c00875a-->
`policy_objective` calcula $J(\theta)$ pela :eqref:`eq_pg_exact_objective` a partir de uma tabela de preferências, um kernel `P[s, a, s']` e recompensas `r[s, a]`, e `grad` do framework a diferencia através da resolução linear. Calculamos $J$ e seu gradiente exato na política de sonda:

<!--en:05409cb8-->
A política de sonda situa-se a meio caminho entre a política uniforme e o teto. Agora mantenha $\theta$ fixo e sorteie o estimador muitas vezes. `tabular_score` soma os escores ponderados $w_t\,(e_{a_t} - \pi_\theta(\cdot \mid s_t))$ de um lote, cada um na linha de seu respectivo estado, pela :eqref:`eq_softmax_score`. `reinforce_estimate` calcula um sorteio da :eqref:`eq_reinforce` com essa função, tal como faz `verifier_step`: cada passo é ponderado pelo retorno de seu episódio e a soma é dividida por $n$. Para cada tamanho de lote $n$, sorteamos cinquenta estimativas e imprimimos três números relativos a $\|\nabla_\theta J\|$: o erro quadrático médio (RMS) de um único sorteio, o erro da média dos cinquenta e o erro que um estimador não viesado deixaria nessa média — o primeiro número dividido por $\sqrt{50}$:

<!--en:df10ab1e-->
Em $n = 4$, um único sorteio erra por mais de três vezes a norma do gradiente que ele estima, e alguns sorteios podem dar zero porque nenhum episódio no lote alcançou o objetivo. O erro cai pela metade cada vez que $n$ quadruplica, seguindo a lei $1/\sqrt n$ do menor caso. Para todo $n$, a média de cinquenta sorteios desvia-se aproximadamente tanto quanto se esperaria de um estimador não viesado, de modo que o teste não encontra viés; o exercício :exref:`ex_policy-gradient-testing-unbiasedness` leva esse teste a muito mais sorteios, onde um pequeno viés apareceria.

<!--en:f82d046d-->
### Platôs e Convergência

<!--en:6430a96e-->
O objetivo não é côncavo em $\theta$. Já no menor caso, $J = p$ é uma função logística de $\theta_1 - \theta_2$, plana em ambos os extremos. A subida de gradiente em uma função não côncava pode, em geral, parar em um ponto estacionário ruim. Para a política softmax tabular, isso não acontece: não há pontos estacionários subótimos, e a subida de gradiente exata com passo suficientemente pequeno converge para uma política ótima quando a distribuição inicial atribui probabilidade positiva a todos os estados :cite:`Agarwal.Kakade.Lee.ea.2021,Mei.Xiao.Szepesvari.ea.2020`. A convergência ainda pode ser lenta. Onde a melhor ação em um estado tem probabilidade pequena, o gradiente de sua preferência carrega essa probabilidade como fator, de modo que a subida se arrasta por um platô, e existem MDPs nos quais a subida softmax exata exige um número de passos exponencial no número de estados :cite:`Li.Wei.Chi.ea.2021`.

<!--en:ad72a7f9-->
Atualizações amostradas com tamanho de passo fixo acrescentam um segundo risco. Alguns lotes de sorte podem tornar a política quase determinística em uma ação pior em algum estado; depois disso, o gradiente que desfaria a escolha torna-se minúsculo, e a execução permanece comprometida por muito tempo :cite:`Mei.Dai.Xiao.ea.2021`. No lago calmo, todas as doze execuções terminaram a poucos centésimos do teto; no gelo escorregadio, a mesma receita estabiliza-se em níveis diferentes de semente para semente, alguns bem abaixo do ótimo, e o exercício :exref:`ex_policy-gradient-softmax-plateaus` descobre o porquê.

<!--en:d8e2142c-->
Agora já podemos melhorar uma política apenas a partir de seus próprios episódios e recompensas, sem modelo, especialista ou tabela de valores; e, na tarefa com verificador, a mesma atualização já tem o formato do pós-treinamento de um modelo de linguagem: uma resposta é uma trajetória, e sua recompensa chega ao final. A estimativa está correta em média, mas na política de sonda, com quatro episódios por lote, um único sorteio erra por mais de três vezes a norma do gradiente, e cada episódio fracassado não contribui nada. A :numref:`sec_baselines` pergunta quanto desse ruído pode ser removido sem deslocar a média.

<!--en:30ac03ff-->
## Resumo

<!--en:9ebc28cf-->
Os métodos de gradiente de política melhoram uma política parametrizada $\pi_\theta$ diretamente por subida de gradiente em seu retorno esperado $J(\theta)$. O truque da derivada logarítmica escreve $\nabla_\theta J$ como uma média, sobre as próprias trajetórias da política, do retorno multiplicado pelo escore da trajetória, e o kernel de transição desaparece do escore, de modo que o gradiente pode ser estimado a partir de episódios amostrados sem um modelo. O REINFORCE pondera o escore de cada ação pelo retorno de seu episódio, o que equivale à atualização da clonagem de comportamento com retornos no lugar de pesos unitários. Na tarefa com verificador e no lago calmo, a estimativa coincide em média com o gradiente exato, mas no lago um lote pequeno erra por várias vezes a norma do gradiente, e o erro cai apenas como $1/\sqrt n$. O teorema do gradiente de política mostra que recompensas coletadas antes de uma ação contribuem apenas ruído; cada atualização exige um lote novo vindo da política atual.

<!--en:2294243a-->
## Exercícios

<!--en:87bbf6a5-->
1. **Dinâmica dependente dos parâmetros.** A dedução da
   :numref:`subsec_pg-cancellation` supõe que as probabilidades de transição
   não dependem de $\theta$. Um sistema de recomendação viola essa
   hipótese quando usuários que veem um item com mais frequência clicam menos nele.
    1. Suponha que a dinâmica seja $P_\theta(s_{t+1} \mid s_t, a_t)$. Repita
       a dedução de $\nabla_\theta \log P(\tau; \theta)$ e indique o
       termo que deixa de se anular. O que o agente precisaria conhecer para
       calculá-lo?
    1. Em um modelo de um passo, o recomendador exibe o item 1 com probabilidade
       $\pi_\theta(1) = \sigma(\theta)$ e o item 0 caso contrário, em que $\sigma$
       é a função logística. Um item 1 exibido recebe clique com probabilidade
       $1 - \sigma(\theta)$, o item 0 nunca recebe clique e cada clique rende
       recompensa $1$. Calcule $J(\theta)$ e $\mathrm{d}J/\mathrm{d}\theta$.
       Compare a derivada com a esperança da estimativa do REINFORCE
       na :eqref:`eq_reinforce`, que descarta aquele termo. Para onde converge a
       subida de gradiente simples com cada uma das duas?
   :exlabel:`ex_policy-gradient-parameter-dependent-dynamics`

<!--en:a1353787-->
1. [code] **Recompensas esparsas.** O menor caso do texto tem um estado,
   duas ações, recompensa $1$ para a ação 1 e $0$ para a ação 2, e
   $p = \pi_\theta(1)$; uma estimativa de amostra única tem desvio padrão igual a
   $\sqrt{(1-p)/p}$ vezes sua média. No lago, a grandeza análoga é a
   probabilidade $p_0 \approx 0.014$ de um episódio da política uniforme
   alcançar o objetivo, que a :numref:`subsec_vi_slippery_ice` calcula por
   avaliação de política em $\gamma = 1$.
    1. Um lote sem sucesso fornece estimativa zero, e `policy_step`
       mantém então a tabela de zeros inalterada, de modo que a política permanece uniforme
       até o primeiro sucesso. Que distribuição segue o número de
       atualizações até a primeira estimativa não nula (inclusive), e
       qual é sua média para lotes de 16 episódios? Registre esse número para
       cada uma das doze execuções de treinamento e compare-o com a previsão
       e com o início plano da curva de treinamento.
    1. Mostre que a média de $n$ estimativas independentes de amostra única tem
       desvio padrão igual a $\sqrt{(1-p)/(np)}$ vezes sua média. Quantos
       episódios por lote tornariam o desvio padrão igual à
       média em $p = p_0$? Como essa resposta muda à medida que o treinamento eleva a
       probabilidade de sucesso?
   :exlabel:`ex_policy-gradient-sparse-rewards`

<!--en:294f3897-->
1. [code] **O teorema em uma tabela.** ● Para a política softmax tabular,
   escreva $\rho_\gamma(s) = \sum_{t \geq 0} \gamma^t d^{\pi_\theta}_t(s)$
   para o número descontado de visitas a $s$, de modo que
   $d^{\pi_\theta}_\gamma = (1 - \gamma)\rho_\gamma$ na :eqref:`eq_pg_theorem`.
    1. Combine a forma de ocupação da :eqref:`eq_pg_theorem` com a
       :eqref:`eq_softmax_score` para mostrar que
       $$\frac{\partial J}{\partial \theta_{s,a'}} = \rho_\gamma(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big).$$
    1. Pelo item :exref:`ex_value-iter-linear-system`b da
       :numref:`sec_valueiter`, $\rho_\gamma^\top$ é a linha de
       $(I - \gamma P_{\pi_\theta})^{-1}$ correspondente a $s_0$. Calcule
       $\rho_\gamma$, $V^{\pi_\theta}$ e $Q^{\pi_\theta}$ nos parâmetros
       de `probe` por sistemas lineares usando `mdp.P` e `mdp.r`, monte a
       fórmula e compare o resultado com `g_exact`.
    1. No gelo escorregadio, um comando $a$ move o agente na direção $a$ ou em
       qualquer uma das direções perpendiculares com probabilidade $1/3$ cada. Mostre
       que, na política uniforme, ambos os mapas induzem a mesma cadeia e, portanto,
       os mesmos $\rho_\gamma$ e $V$, e que $Q(s, a)$ no mapa escorregadio
       satisfaz $Q_\textrm{slip}(s,a) - V(s) =
       -\tfrac{1}{3}\big(Q_\textrm{calm}(s, \bar a) - V(s)\big)$, em que
       $\bar a$ é o comando oposto a $a$. Conclua que o gradiente exato
       em $\theta = 0$ tem um terço da norma no gelo escorregadio e
       verifique isso com `policy_objective` em ambas as tabelas de transição.
   :exlabel:`ex_policy-gradient-theorem-table`

<!--en:695b3000-->
1. [code] **Reutilizando um lote.** ● Modifique `train_reinforce_tabular` para chamar
   `policy_step` $k$ vezes em cada lote sem nenhuma correção, para
   $k \in \{1, 2, 5, 20\}$. Escreva $\theta_\textrm{old}$ para os parâmetros
   que coletaram o lote.
    1. No lago calmo, registre o retorno médio do lote e, após o
       $k$-ésimo passo, a média e o máximo sobre o lote da razão
       $\pi_\theta(a_t \mid s_t) / \pi_{\theta_\textrm{old}}(a_t \mid s_t)$;
       `log_prob_np` avalia ambas as políticas. De quantos passos de ambiente
       cada $k$ precisa antes de o retorno médio do lote atingir $0.7$, e
       quão grande fica essa razão?
    1. À medida que $k$ cresce, os passos aproximam-se de um maximizador do objetivo substituto
       $\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ no lote fixo, em que
       $w_t$ é o retorno do episódio que contém o passo $t$. Encontre a
       política tabular maximizadora em forma fechada e use-a para explicar o
       resultado do item a.
    1. Compare $k = 1$ com $k = 20$ no mapa escorregadio
       (`is_slippery=True`) pelo valor final de $J(\theta)$, calculado pela
       :eqref:`eq_pg_exact_objective` a partir da tabela de transição escorregadia.
       Cada execução leva segundos. Explique a diferença em relação ao
       lago calmo usando a forma fechada do item b.
   :exlabel:`ex_policy-gradient-breaking-policy-rule-purpose`

<!--en:1c0a1669-->
1. [code] **Testando a ausência de viés.** ● O teste de cinquenta sorteios do texto
   não consegue revelar um viés menor do que o ruído de cinquenta sorteios. Um teste mais fino
   tira a média de $M$ estimativas: para um estimador não viesado, o erro da
   média continua diminuindo conforme $M$ cresce, ao passo que para um estimador viesado ele se estabiliza
   no valor do viés.
    1. Nos parâmetros de `probe`, sorteie $M = 25{,}600$ estimativas com
       `reinforce_estimate` em $n = 1$. Trace o erro da média acumulada
       relativo a $\|$`g_exact`$\|$ em função de $M$ em eixos
       logarítmicos. Explique a inclinação da curva.
    1. Repita a medição com um ambiente reconstruído tendo
       `max_episode_steps` reduzido para $20$ e para $10$, passado para
       `reinforce_estimate`, de modo que `rollout` encerre alguns episódios por
       truncamento. Em que patamar cada curva se estabiliza? De qual objetivo
       as estimativas truncadas são estimativas não viesadas do gradiente?
   :exlabel:`ex_policy-gradient-testing-unbiasedness`

<!--en:3ea06591-->
1. **Platôs do softmax.** ● Considere um único estado com duas ações,
   recompensas $1$ e $0$, e preferências iniciais $\theta = (0, L)$ com
   $L > 0$, de modo que a melhor ação começa com probabilidade
   $1/(1 + e^L)$. Esse é o platô da :numref:`subsec_pg-nonconcavity`
   em sua menor forma.
    1. Mostre que $J$ depende de $\theta$ apenas por meio de
       $x = \theta_1 - \theta_2$, na forma $J = \sigma(x)$ com a função
       logística $\sigma$. Conclua que $J$ não é côncava.
    1. Mostre que um passo de subida de gradiente simples com tamanho de passo $\eta$
       aumenta $x$ em $2\eta\, \sigma(x)(1 - \sigma(x))$. Trate isso como
       uma equação diferencial e mostre que alcançar
       $\pi_\theta(1) = 1/2$ a partir de $x = -L$ leva cerca de $e^L / (2\eta)$
       passos quando $L$ é grande.
    1. O Adam, alimentado com os mesmos gradientes exatos, move cada coordenada aproximadamente
       pela sua taxa de aprendizado $\eta$ por passo enquanto o sinal do gradiente
       permanece fixo. Estime o número de passos de que ele precisa e compare-o
       com a resposta do item b em $L = 10$ e $\eta = 0.1$. O que
       essa comparação sugere sobre o uso do Adam em `Policy.tabular`?
    1. [code] Execute `train_reinforce_tabular` por 1024 atualizações no
       mapa escorregadio com várias sementes e calcule o $J(\theta)$ final
       com a :eqref:`eq_pg_exact_objective`. Em quais estados a política final
       de uma execução que termina bem abaixo de $V^*(s_0)$ é quase
       determinística, e em quais ações? Calcule $\|\nabla_\theta J\|$
       nesse ponto e no início uniforme. O $\theta$ final é um ponto
       estacionário? Execute a subida de gradiente exata a partir dele e a partir de $\theta = 0$, e
       relacione o que observar aos itens b e c.
   :exlabel:`ex_policy-gradient-softmax-plateaus`

<!--en:04ec64f2-->
1. [code] **O desconto omitido.** ●● Muitas implementações omitem o
   fator $\gamma^t$ da forma em trajetória da :eqref:`eq_pg_theorem`,
   o que produz o campo de atualização

   $$F(\theta) = \mathbb{E}_{\tau \sim P(\cdot;\, \theta)} \Big[ \sum_{t \geq 0} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\ Q^{\pi_\theta}(s_t, a_t) \Big].$$

   :citet:`Nota.Thomas.2020` provam que $F$ não precisa ser o gradiente de nenhuma
   função e constroem um MDP no qual atualizações exatas ao longo de $F$
   levam a política para a pior política possível. Os itens abaixo verificam
   a primeira constatação no FrozenLake e, em seguida, constroem um pequeno MDP em que
   um passo ao longo de $F$ reduz $J$, ponto de partida da segunda.
    1. Seguindo o item :exref:`ex_policy-gradient-theorem-table`a, mostre
       que

       $$F_{s,a'}(\theta) = \rho_1(s)\, \pi_\theta(a' \mid s) \big( Q^{\pi_\theta}(s,a') - V^{\pi_\theta}(s) \big),$$

       em que $\rho_1(s) = \sum_{t \geq 0} \Pr(s_t = s,\ t < T)$ é o
       número esperado de visitas a $s$ antes do término do episódio. Calcule
       $\rho_1$ resolvendo um sistema linear no qual as linhas da matriz de
       transição da política pertencentes aos estados terminais são zeradas.
    1. A jacobiana de um campo gradiente continuamente diferenciável é uma
       hessiana e, portanto, simétrica. Calcule a jacobiana $DF$ na
       tabela de zeros e nos parâmetros de `probe` por diferenciação
       automática, e informe $\|DF - DF^\top\| / \|DF\|$ na
       norma de Frobenius. Execute a mesma verificação em $\nabla_\theta J$ como controle.
    1. Meça o cosseno entre $F$ e $\nabla_\theta J$ nos mesmos dois
       pontos. Apresente uma razão prática pela qual as implementações aceitam $F$
       mesmo assim.
    1. Mostre que $F(\theta)^\top \nabla_\theta J(\theta) \geq 0$ para a
       política softmax tabular em todo $\theta$, de modo que um passo pequeno ao longo de
       $F$ nunca reduz $J$ no FrozenLake. Em seguida, construa um pequeno MDP
       episódico no qual um único parâmetro controla a política em dois estados
       visitados em sequência, juntamente com um $\theta$ no qual
       $F(\theta)\, \mathrm{d}J/\mathrm{d}\theta < 0$.
   :exlabel:`ex_policy-gradient-discount-that-implementations-drop`

<!--en:d3d8dcd9-->
[Discussões](https://d2l.discourse.group/t/36798)

<!--en:64a6a941-->
Gradiente de Política e REINFORCE<br>**preferências softmax e função escore · truque da derivada logarítmica · cancelamento do kernel · REINFORCE · teorema do gradiente de política · variância on-policy**

<!--en:2e41d95c-->
::: {.slide title="Aprendendo uma Política Diretamente dos Retornos dos Episódios"}

<!--en:b0445376-->
[Motivação e Modelo Mental]{.kicker}

<!--en:423fc5cc-->
- **Dos pesos de clonagem aos pesos de retorno:** a clonagem de comportamento subia $\frac{1}{N}\sum_t w_t \log \pi_\theta(a_t \mid s_t)$ com $w_t = 1$ nos dados do especialista; o REINFORCE executa a própria $\pi_\theta$ e define $w_t = R(\tau)$.

<!--en:74d22bcc-->
- **Intuição de Williams (1992):** ponderar o escore $\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ de cada ação amostrada por $R(\tau)$ fornece um gradiente estocástico não viesado de $J(\theta) = \mathbb{E}[R(\tau)]$.

<!--en:81b6237c-->
::: {.slide title="Preferências Softmax e a Função Escore"}

<!--en:8507060c-->
[Diferenciando uma Política Estocástica]{.kicker}

<!--en:e2aebfbd-->
Como uma política determinística $\mathrm{argmax}$ tem gradiente zero quase em toda parte e salta de forma descontínua, os métodos de gradiente de política parametrizam uma política estocástica suave $\pi_\theta(a \mid s)$:

<!--en:99fa7700-->
- **O vetor escore $\nabla_\theta \log \pi_\theta(a \mid s)$:** no estado $s$, o gradiente é $\mathbf{e}_a - \pi_\theta(\cdot \mid s)$, elevando a preferência da ação escolhida em $1 - \pi_\theta(a \mid s)$ e reduzindo a preferência de cada outra ação proporcionalmente à sua probabilidade atual.

<!--en:5be8ce5e-->
- **Soma nula na linha:** como $\sum_{a'} (\mathbf{1}(a' = a) - \pi_\theta(a' \mid s)) = 0$, o escore é ortogonal a deslocamentos constantes na linha.

<!--en:fd7a3d0e-->
::: {.slide title="O Menor Caso: Recompensas Raras Geram Alta Variância"}

<!--en:627804ee-->
[Viés e Variância de um Estimador de Estado Único]{.kicker}

<!--en:d061d047-->
- **Não viesado, mas com picos:** com probabilidade $p$, a ação $1$ retorna o estimador $1 - p$; com probabilidade $1 - p$, a ação $2$ retorna $0$.

<!--en:944a00b9-->
- **Desvio padrão relativo $\sqrt{(1 - p)/p}$:** em $p \approx 0.014$ no FrozenLake, o ruído de um único episódio é $8.4\times$ o gradiente verdadeiro.

<!--en:b8602f4a-->
::: {.slide title="Probabilidades de Trajetória e o Truque da Derivada Logarítmica"}

<!--en:deb34594-->
[Diferenciando Através de uma Esperança]{.kicker}

<!--en:385fdd82-->
- **O truque da derivada logarítmica ($\nabla_\theta P = P\,\nabla_\theta \log P$):** multiplicar e dividir por $P(\tau; \theta)$ transforma $\nabla_\theta \sum_\tau P(\tau; \theta)R(\tau)$ de volta em uma esperança amostrável $\mathbb{E}_{\tau \sim P}[R(\tau)\,\nabla_\theta \log P(\tau; \theta)]$.

<!--en:fe8778b4-->
::: {.slide title="Por Que o Kernel de Transição Desconhecido Desaparece"}

<!--en:e351748a-->
[Cancelamento Livre de Modelo]{.kicker}

<!--en:b242f332-->
Tomar o logaritmo do produto da trajetória $P(\tau; \theta)$ o transforma em uma soma na qual apenas os termos da política dependem de $\theta$:

<!--en:de9d12e3-->
- **Estimação de gradiente livre de modelo:** a dinâmica do ambiente $P(s_{t+1} \mid s_t, a_t)$ governa quais trajetórias são amostradas, mas suas derivadas em relação a $\theta$ são identicamente nulas.

<!--en:2024699c-->
::: {.slide title="O Estimador REINFORCE e a Intuição Geométrica"}

<!--en:d8cf329d-->
[Gradiente de Política de Monte Carlo]{.kicker}

<!--en:c44ab3eb-->
Tirar a média de $R(\tau)\sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ sobre $n$ trajetórias amostradas $\tau_1, \ldots, \tau_n$ resulta no estimador **REINFORCE** de Williams:

<!--en:f69a7b68-->
- **Ilustração gaussiana de 1 passo:** para $\pi_\theta(a) = \mathcal{N}(a; \mu, 1)$, o escore é $\partial_\mu \log \pi_\theta(a) = a - \mu$.

<!--en:088f8b7c-->
- **Atração ponderada pela recompensa:** cada ação amostrada $a_i$ puxa $\mu$ em direção a $a_i$ proporcionalmente a $R(a_i)$, movendo $\mu$ de $0$ para $0.32$ em 12 amostras (gradiente exato $0.52$).

<!--en:15c2166b-->
::: {.slide title="REINFORCE na Tarefa com Verificador"}

<!--en:140a50c6-->
[Pós-Treinamento de Modelo de Linguagem em Um Passo]{.kicker}

<!--en:e34f39a5-->
Em `VerifierTask` (4 prompts, 9 respostas), uma trajetória é uma única resposta $y \sim \pi_\theta(\cdot \mid x)$, e `verifier_step` calcula a média de $K$ escores $\mathbf{e}_y - \pi_\theta(\cdot \mid x)$ ponderados pela recompensa para cada prompt:

<!--en:5c9eac0b-->
- **Gancho flexível de ponderação:** passar `weighting = lambda r: r` executa o REINFORCE padrão; na §{sec_baselines}, passar recompensas padronizadas por grupo transforma essa exata função no GRPO.

<!--en:7c97a577-->
::: {.slide title="Verificando a Ausência de Viés na Tarefa com Verificador"}

<!--en:b8503742-->
[Estimativas Amostradas vs. o Gradiente Exato de Nove Termos]{.kicker}

<!--en:d781f7f7-->
Comparar $10{,}000$ estimativas independentes de grupos com $K = 16$ contra o gradiente exato de 9 termos $\nabla_{\theta_x} J_x = \sum_y \pi_\theta(y \mid x)r(x, y)(\mathbf{e}_y - \pi_\theta(\cdot \mid x))$ confirma nossa fórmula teórica de variância:

<!--en:a1a57a15-->
- **Acordo exato com $\sqrt{(1-p)/(Kp)}$:** em $p \approx 1/8$ e $K = 16$, a estimativa de um grupo tem erro relativo RMS $\sqrt{7 / 16} = 0.66$, e tirar a média de $M$ grupos reduz o erro aproximadamente como $0.66/\sqrt{M}$ (uma única média pode cair até cerca do dobro acima disso), sem piso de viés.

<!--en:a534dee4-->
- **Prompts insolúveis recebem gradiente zero:** em `8*8` e `9*9` ($r = 0$ para todas as candidatas), $100\%$ dos grupos produzem $\hat{u} = \mathbf{0}$.

<!--en:44ba988c-->
::: {.slide title="Implementando o REINFORCE Episódico no FrozenLake"}

<!--en:deaa8662-->
[Agrupamento de Rollouts e Subida na Perda Substituta]{.kicker}

<!--en:a86d8671-->
`train_reinforce_tabular` coleta $n = 16$ episódios completos em um `Batch` plano, repete o retorno $R(\tau_i)$ de cada episódio ao longo de seus passos via `batch.per_step(R)` e chama `d2l.policy_step`:

<!--en:4ba31ea3-->
- **Por que começar pelo gelo calmo:** na partida uniforme, o gelo escorregadio atenua o controle direcional de cada ação para $1/3$, encolhendo $\|\nabla_\theta J\|$ em três vezes e exigindo lotes $9\times$ maiores para manter a mesma razão sinal-ruído.

<!--en:127fa4ff-->
::: {.slide title="Trajetórias de Treinamento e a Grade da Política Aprendida" layout="tight"}

<!--en:b47186a7-->
[Da Exploração Plana a um Caminho Mais Curto Determinístico]{.kicker}

<!--en:4408ef86-->
Treinar 12 sementes de `Policy.tabular(16, 4)` ao longo de 256 atualizações no FrozenLake calmo exibe a curva em S característica do aprendizado por gradiente de política:

<!--en:bab91dd8-->
- **Fuga do platô inicial:** os primeiros lotes quase sempre falham ($\hat{u} = \mathbf{0}$); assim que um lote atinge o objetivo, o Adam impulsiona essas 6 ações e fixa-se em um dos caminhos mais curtos de 6 movimentos ($\gamma^5 \approx 0.774$).

<!--en:148f264f-->
::: {.slide title="O Teorema do Gradiente de Política"}

<!--en:854a8a69-->
[Causalidade e Ocupação de Estados Descontada]{.kicker}

<!--en:e6c17e94-->
- **Cancelamento por causalidade:** recompensas passadas $r_{<t}$ já estão fixas em $s_t$, enquanto $\mathbb{E}_{a_t}[\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$.

<!--en:343ca8de-->
- **Ponderação por ocupação de estados:** escala as atualizações em $s$ por $d_\gamma^{\pi_\theta}(s) = (1-\gamma)\sum_{t \geq 0} \gamma^t \Pr(s_t = s)$.

<!--en:c1e56a51-->
::: {.slide title="Custo Amostral da Coleta de Dados On-Policy"}

<!--en:ffe7c45f-->
[Por Que o REINFORCE Exige Episódios Novos a Cada Passo]{.kicker}

<!--en:c64ff3a7-->
Como a esperança $\mathbb{E}_{\tau \sim P(\cdot; \theta)}$ é tomada sob os parâmetros *atuais* $\theta$, trajetórias antigas ficam defasadas após uma única atualização de parâmetros:

<!--en:61eb1b37-->
- **Custo amostral on-policy:** alcançar retorno de lote $0.70$ leva uma mediana de $32$ atualizações ($4{,}313$ passos), e 256 atualizações consomem $\approx 27{,}000$ passos, em comparação com $\approx 3{,}500$ passos para o Q-learning off-policy no mesmo lago calmo.

<!--en:6476c0b5-->
::: {.slide title="Gradiente de Política Exato via Sistema Linear Diferenciável"}

<!--en:69cbf500-->
[Referência Exata no FrozenLake]{.kicker}

<!--en:581a899e-->
Como $J(\theta) = V^{\pi_\theta}(s_0) = [(I - \gamma P_{\pi_\theta})^{-1}r_{\pi_\theta}]_{s_0}$ é uma função racional suave de $\theta$, podemos diferenciar através de `linalg.solve` para obter o gradiente exato $\nabla_\theta J(\theta)$:

<!--en:0a770f6d-->
- **Política de sonda congelada:** após 16 atualizações da semente 3, a sonda atinge $J(\theta) = 0.313$ (aproximadamente a meio caminho entre $0.008$ da política uniforme e o teto de $0.774$), fornecendo um ponto de referência para medir o ruído do estimador.

<!--en:d8a526b8-->
::: {.slide title="Medindo a Variância do REINFORCE Contra o Grad J Exato"}

<!--en:0d4983c6-->
[A Lei de Escala 1/sqrt(n)]{.kicker}

<!--en:b436f8f8-->
Sortear 50 estimativas de lote independentes do REINFORCE na sonda congelada para tamanhos de lote $n \in \{4, 16, 64\}$ quantifica o ruído severo da ponderação pelo retorno bruto:

<!--en:da96fc11-->
- **Quase quatro normas de gradiente de ruído em $n = 4$:** um único sorteio de 4 episódios erra $\nabla_\theta J$ por **$3.85\times$ a norma do gradiente** (e $3/50$ lotes são identicamente nulos); quadruplicar $n$ reduz o erro aproximadamente pela metade ($3.85 \to 1.78 \to 0.96$), enquanto a média de 50 sorteios coincide com $\textrm{one}/\sqrt{50}$, confirmando viés zero.

<!--en:98fdb748-->
::: {.slide title="Não Concavidade, Platôs do Softmax e Travamento"}

<!--en:7507dbc1-->
[Paisagem de Otimização dos Gradientes de Política]{.kicker}

<!--en:6671bdc4-->
Embora $J(\theta)$ seja não côncava em $\theta$ (mesmo para 1 estado e 2 ações, $J(\theta) = \sigma(\theta_1 - \theta_2)$ apresenta caudas sigmoides planas), o gradiente de política softmax tabular tem geometria global benigna, mas com ressalvas práticas:

<!--en:52c16c49-->
- **Sem pontos estacionários subótimos (Agarwal et al., 2021; Mei et al., 2020):** quando $\mu_0(s) > 0$ em todos os estados, a subida de gradiente softmax tabular exata converge globalmente para $\pi^*$.

<!--en:c9dd684f-->
- **Desvanecimento do gradiente em ações ótimas raras (Li et al., 2021):** como $\partial_{\theta_{s,a}} J \propto \pi_\theta(a \mid s)$, se a ação ótima $a^*$ tiver probabilidade muito pequena $\pi_\theta(a^* \mid s) \ll 1$, o SGD simples rasteja por um platô exponencial (o que a normalização pelo segundo momento do Adam atenua).

<!--en:4f000344-->
- **Comprometimento prematuro sob ruído (Mei et al., 2021):** passos grandes e ruidosos podem tornar $\pi_\theta(\cdot \mid s)$ quase determinística em uma ação subótima antes que cheguem amostras suficientes para reverter a escolha.

<!--en:120a0d51-->
::: {.slide title="Teste de Conceitos: Gradientes de Política e REINFORCE"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:bd583f31-->
Verifique seu domínio sobre a função escore, o cancelamento da derivada logarítmica e a escala da variância:

<!--en:8e494dc7-->
1. **Uma trajetória de sorte:** na política uniforme ($\pi_\theta(a \mid s) = 1/4$) com tamanho de lote $n = 16$, suponha que 15 episódios caiam em buracos ($R = 0$) e 1 episódio alcance o objetivo em 6 passos ($R = \gamma^5 \approx 0.774$). Qual é o vetor de atualização $\hat{u}$ do REINFORCE em cada um dos 6 estados visitados?

<!--en:021e2b8c-->
2. **Propriedade livre de modelo:** onde entram as probabilidades de transição $P(s_{t+1} \mid s_t, a_t)$ em $\nabla_\theta J(\theta)$ se elas desaparecem de $\nabla_\theta \log P(\tau; \theta)$?

<!--en:2741072b-->
3. **Escala do tamanho de lote:** na sonda congelada, um lote de $n = 4$ episódios tem erro RMS relativo de $3.85$. Aproximadamente quantos episódios por lote são necessários para reduzir o erro relativo de um único lote para menos de $0.50$?

<!--en:557b98b6-->
**Respostas:**

<!--en:d09d7faa-->
1. Apenas o único episódio bem-sucedido contribui: em cada um de seus 6 estados visitados, $\hat{u}_s = \frac{\gamma^5}{16}(\mathbf{e}_{a_t} - \frac{1}{4}\mathbf{1})$, o que vale $+0.0363$ na ação executada e $-0.0121$ nas outras três ações.

<!--en:e14650cc-->
2. $P(s_{t+1} \mid s_t, a_t)$ determina a distribuição de amostragem $P(\tau; \theta)$ sobre a qual a esperança $\mathbb{E}_{\tau \sim P(\cdot; \theta)}[\cdots]$ é calculada, tarefa que o simulador do ambiente executa para nós.

<!--en:e3fd949f-->
3. Como o erro RMS escala como $1/\sqrt{n}$, precisamos de $n \approx 4 \times (3.85 / 0.50)^2 \approx 4 \times 59.3 \approx 237$ episódios por lote, motivando a redução de variância via baselines na §{sec_baselines}.

<!--en:42735f67-->
::: {.slide title="Resumo: Fundamentos de Gradiente de Política"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:207d291d-->
| Conceito | Fórmula matemática | Papel e conclusão prática |

<!--en:79184098-->
| **Função escore do softmax** | $\nabla_{\theta_s} \log \pi_\theta(a \mid s) = \mathbf{e}_a - \pi_\theta(\cdot \mid s)$ | Vetor de soma zero que impulsiona a ação escolhida $a$ e suprime as demais |

<!--en:966f2914-->
| **Truque da derivada logarítmica** | $\nabla_\theta P(\tau; \theta) = P(\tau; \theta)\,\nabla_\theta \log P(\tau; \theta)$ | Converte o gradiente de uma esperança na esperança de um escore |

<!--en:dabb4fd1-->
| **Cancelamento do kernel** | $\nabla_\theta \log P(\tau; \theta) = \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ | Elimina a dinâmica desconhecida $P(s' \mid s, a)$ do estimador de gradiente |

<!--en:c2aae91d-->
| **Estimador REINFORCE** | $\hat{u} = \frac{1}{n}\sum_{i=1}^n R(\tau_i)\sum_{t=0}^{T_i-1} \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$ | Gradiente de Monte Carlo on-policy não viesado; alta variância ($O(1/\sqrt{n})$) |

<!--en:1222f89c-->
| **Teorema do gradiente de política** | $\nabla_\theta J = \mathbb{E}_\tau[\sum_{t \geq 0} \gamma^t \nabla_\theta \log \pi_\theta(a_t \mid s_t) Q^{\pi_\theta}(s_t, a_t)]$ | Prova que recompensas passadas $r_{<t}$ têm produto esperado zero com o escore no passo $t$ |
