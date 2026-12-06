<!--en:5394ee7a-->
# Aproximação de Funções em Aprendizado por Reforço

<!--en:8f944e82-->
Exceto pelos planejadores da :numref:`sec_optimal_control`, que operavam a partir de equações conhecidas de movimento, todas as quantidades que aprendemos até aqui viviam em tabelas: dezesseis linhas para as células do lago, uma linha para cada prompt da tarefa com verificador. Imagine agora um carrinho que equilibra uma haste articulada sobre ele. Seu estado consiste em quatro números reais — a posição e a velocidade do carrinho e o ângulo e a velocidade angular da haste — e em mil episódios o agente jamais verá exatamente os mesmos quatro números duas vezes. Uma tabela sobre tais estados precisaria de uma nova linha a cada visita, e o que aprendesse em uma visita nada diria sobre a próxima. Queremos uma função que atribua valores semelhantes a estados semelhantes, de modo que o que o agente aprende enquanto a haste inclina para a esquerda em certa velocidade se transfira para o instante em que ela inclina para a esquerda em uma velocidade ligeiramente diferente.

<!--en:dd86ee45-->
O problema é tão antigo quanto a própria área. Bellman batizou o crescimento das tabelas com o número de variáveis de estado de *maldição da dimensionalidade* :cite:`BellmanDPBook`, e em 1959 o programa de damas de Arthur Samuel já pontuava posições do tabuleiro por uma soma ponderada de características em vez de consultá-las em uma tabela :cite:`Samuel.1959`. Substituir uma tabela por uma função parametrizada chama-se *aproximação de funções*. Com redes neurais no papel das funções, essa ideia levou o aprendizado por reforço ao gamão :cite:`Tesauro.1995`, aos jogos de Atari :cite:`mnih2015human` e ao Go :cite:`Silver.Huang.Maddison.ea.2016`.

<!--en:c7c4d3c3-->
Para gradientes de política, o passo é curto, pois nada nas deduções da :numref:`sec_policygradient` e da :numref:`sec_baselines` usou a estrutura de tabela. O REINFORCE precisa apenas do escore $\nabla_\theta \log \pi_\theta(a \mid s)$, e uma rede o fornece tão prontamente quanto uma linha de tabela. O que muda é que uma única atualização passa a mover a estimativa em todos os estados. Esse compartilhamento torna possível aprender em estados contínuos, mas também cria uma nova maneira de o aprendizado dar errado. Damos esse passo em duas pequenas tarefas de controle — um carrinho com haste e um pêndulo acionado por um torque contínuo — medimos até onde uma atualização se espalha e encerramos mostrando o que o agente resultante ainda não consegue fazer.

<!--en:06e49a03-->
## Redes no Lugar de Tabelas

<!--en:a29f3fcd-->
As tabelas das seções anteriores tornam-se redes em dois pontos: na política e na estimativa de valor que servia de baseline. Antes de escrever qualquer uma dessas redes, examinamos uma tabela sob uma forma que uma rede estende naturalmente.

<!--en:76bf5dfc-->
### Tabelas como Redes Lineares sobre Estados One-Hot

<!--en:1dc26328-->
`Policy.tabular` da :numref:`sec_imitation` armazena suas preferências em uma tabela de embeddings $\theta$ de dimensão $16 \times 4$, e as preferências no estado $s$ correspondem à linha $s$ dessa tabela. A linha $s$ é igual a $\theta^\top \mathbf{e}_s$, em que $\mathbf{e}_s$ é o vetor one-hot do estado $s$. Uma tabela é, portanto, uma rede linear cujas características de entrada são vetores one-hot fixos. O remédio clássico para estados contínuos tem essa mesma forma: divide o espaço de estados em caixas e define $\mathbf{e}_s$ como o vetor one-hot da caixa que contém $s$. Um dos primeiros controladores por aprendizado para o carrinho com haste abaixo utilizou 162 dessas caixas, uma partição projetada manualmente :cite:`Barto.Sutton.Anderson.1983`. Uma rede com uma camada oculta preserva essa forma e substitui as características fixas por características aprendidas: as preferências passam a ser $\mathbf{W}_2 \tanh(\mathbf{W}_1 \mathbf{s} + \mathbf{b}_1) + \mathbf{b}_2$, em que $\mathbf{s}$ é agora o próprio vetor de observações reais.

<!--en:03a78045-->
As duas formas diferem no que uma única atualização faz. Considere uma estimativa de valor $\hat{V}_w$ com parâmetros $w$ e um passo de gradiente de tamanho $\eta_V$ sobre $\frac{1}{2}\big(y - \hat{V}_w(s_0)\big)^2$, que desloca a estimativa em um único estado $s_0$ em direção a um alvo $y$. Em primeira ordem em $\eta_V$, a estimativa em qualquer estado $s$ varia de

<!--en:466175a3-->
Assim, a variação em $s$ é a variação solicitada em $s_0$, escalonada pelo quanto os gradientes nos dois estados se sobrepõem. Para uma tabela, $\nabla_w \hat{V}(s) = \mathbf{e}_s$, de modo que $k(s, s_0)$ vale $1$ quando $s = s_0$ e $0$ caso contrário: um passo de gradiente em um estado deixa todos os demais elementos intactos. (O Adam, otimizador padrão de `Policy`, ainda pode mover um elemento cujo gradiente seja zero no lote atual por meio de seu momento acumulado, de modo que a afirmação vale para os gradientes e não para todo passo de otimizador.) Para uma rede, $k$ é uma função suave dos dois estados, conhecida como o *kernel tangente* da rede :cite:`Jacot.Gabriel.Hongler.2018`. Um passo em $s_0$ desloca junto consigo as estimativas em estados semelhantes. O exercício :exref:`ex_deep-rl-tangent-kernel` deduz a :eqref:`eq_deeprl_kernel`, e a :numref:`subsec_deeprl_coupling` mede a forma de $k$ para a rede que treinamos.

<!--en:52713464-->
### As Redes de Política e de Valor

<!--en:c152d744-->
O contêiner `Policy` da :numref:`sec_imitation` guarda uma rede de política e seu otimizador. Na :numref:`sec_baselines`, o baseline aprendido era uma tabela NumPy separada: após cada lote, ela deslocava $\hat{V}(s_t)$ por um passo $\eta_V$ em direção à recompensa restante $\hat{G}_t$ observada em cada estado visitado. Aqui o baseline também se torna uma rede e passa a integrar o contêiner. `ActorCritic` herda de `Policy` e adiciona um módulo de valor `value` com seu próprio otimizador Adam `opt_v`. `V` retorna os valores como um array do framework — a forma diferenciada por uma função de perda — e `value_np` recebe e retorna arrays NumPy, como os métodos de fronteira de `Policy`. O nome refere-se às duas partes: a política costuma ser chamada de *ator* e a estimativa de valor de *crítico*. Seu construtor `tabular` cria ambos como tabelas inicializadas em zero, permitindo que uma tabela substitua qualquer uma das redes, como na medição ao final desta seção:

<!--en:47345a73-->
O construtor `mlp` fornece redes em vez de tabelas, cada uma construída por `tanh_mlp`: uma rede de política com `obs_dim` entradas e uma preferência por ação, e uma rede de valor de mesma estrutura com uma única saída. Cada rede possui uma camada oculta de 64 unidades — largura comum em tarefas pequenas assim — com tanh, a ativação que um amplo estudo de métodos on-policy apontou como a mais eficaz para redes de política :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`. O softmax da :numref:`sec_policygradient`, $\pi_\theta(a \mid s) \propto \exp(\textrm{preference}_a)$, atua sobre as saídas da rede exatamente como atuava sobre uma linha de tabela. O escore passa a incluir a camada oculta, e a diferenciação automática aplica o passo extra da regra da cadeia:

<!--en:0e0ccd61-->
As camadas são `d2l.Linear` (:numref:`sec_multihead-attention`), um `nnx.Linear` cujos pesos e vieses são sorteados uniformemente de $[-1/\sqrt{n_\textrm{in}}, 1/\sqrt{n_\textrm{in}}]$ para $n_\textrm{in}$ entradas. O padrão do Flax sorteia pesos lecun-normal, cuja dispersão é cerca de 1.7 vez maior, e inicializa os vieses em zero. Usamos a inicialização uniforme em todas as redes deste capítulo e do próximo porque ela treina essas pequenas redes de forma mais confiável. Na DQN da :numref:`sec_dqn`, executada com 50 sementes em cada inicialização, ela resolveu o CartPole em cerca de dois terços das execuções, contra cerca de um quarto com o padrão do Flax.

<!--en:6b74d3f9-->
### Regressão de Valor

<!--en:3566cc3e-->
Para uma tabela, a atualização do baseline aprendido movia um elemento em direção a um alvo observado. Para uma rede, o análogo é uma regressão: passos de otimizador sobre o erro quadrático médio entre $\hat{V}(s_t)$ e os alvos de todo o lote. `fit_value` executa `num_steps` desses passos rumo a um vetor fixo de alvos na rede de valor `ac.value` do `ActorCritic` acima.

<!--en:6b1f5327-->
De quantos passos por lote o baseline precisa? Os alvos são retornos descontados da ordem de $100$ em ambas as tarefas abaixo, enquanto um passo do Adam move cada parâmetro aproximadamente por sua taxa de aprendizado, $0.01$. Com apenas um passo por lote, o baseline fica defasado em relação aos alvos. Na tarefa do pêndulo abaixo, a fração da variância dos alvos explicada pelo baseline, $1 - \textrm{Var}(\hat{G} - \hat{V}) / \textrm{Var}(\hat{G})$, sobe então apenas para algo entre $0.4$ e $0.8$ ao final da execução na maioria das sementes, permanecendo ainda menor em algumas. O restante do peso $\hat{G}_t - \hat{V}(s_t)$ é ruído que um bom baseline removeria. Quarenta passos por lote elevam essa fração para cerca de $0.99$, e quarenta é o número usado no laço de treinamento abaixo.

<!--en:78c2f05f-->
`value_np` executa a rede de valor por meio de `d2l.forward_np`, e `fit_value` executa sua passagem compilada `_value_pass` em um lote preenchido até um comprimento padronizado com `d2l.padded`, assim como faz `policy_step`; a máscara restringe a perda às linhas reais. Essas funções auxiliares estão na :numref:`sec_utils`.

<!--en:0bcc09ba-->
### Limites de Tempo

<!--en:28234f9a-->
Ambas as tarefas desta seção interrompem os episódios pelo relógio: o CartPole após 500 passos, o Pendulum após 200. A :numref:`sec_mdp` extraiu a consequência disso: a soma das recompensas de um episódio cortado por um limite de tempo não corresponde ao seu retorno, porque o processo teria continuado. A recompensa restante trata o corte como se fosse o fim. Considere um episódio do CartPole que equilibra a haste até o limite. Perto do corte, sua recompensa restante encolhe em direção a $1$, enquanto a rede de valor enxerga uma haste equilibrada igual a qualquer outra e prevê aproximadamente o mesmo valor atribuído a estados verticais no início do episódio. Os pesos $\hat{G}_t - \hat{V}(s_t)$ dos últimos passos ficam então fortemente negativos, e a atualização penaliza justamente as ações que mantiveram a haste de pé. Tome $\gamma = 0.99$, $T = 500$ e uma rede de valor que prevê $1/(1-\gamma) = 100$, o valor de equilibrar para sempre. Em $t = 490$, a recompensa restante é $\hat{G}_t = (1 - 0.99^{10})/0.01 \approx 9.6$, gerando um peso próximo de $-90$. O exercício :exref:`ex_deep-rl-time-limit` calcula esses pesos ao longo de todo o episódio.

<!--en:0037fd5a-->
A correção soma de volta o valor do futuro que o corte ocultou :cite:`Pardo.Tavakoli.Levdik.ea.2018`. Isso trata o limite como uma conveniência do treinamento, e não como parte da tarefa; se o limite fizesse parte da tarefa, o tempo restante deveria integrar o estado (:numref:`sec_mdp`). Suponha que um episódio tenha passos $t = 0, \ldots, T-1$, que $s_T$ seja o estado alcançado por sua última ação e que $\mathrm{term} \in \{0, 1\}$ indique se esse estado é terminal. O alvo do passo $t$ passa a ser

<!--en:ba2d4847-->
Para um episódio que terminou genuinamente, nada é somado. Para um episódio truncado, cada passo recebe o valor descontado do estado em que a gravação parou, como se o episódio tivesse prosseguido dali. Em $t = 490$ no exemplo acima, a correção soma $0.99^{10} \cdot 100 \approx 90.4$, de modo que $y_t \approx 100$ e o peso retorna para perto de $0$. O `Batch` da :numref:`sec_policygradient` já registra tudo de que isso precisa: `next_obs` guarda $s_{t+1}$ em cada passo, e `term` registra terminação e nunca truncamento, conforme a regra da :numref:`sec_mdp`. `truncation_bootstrap` constrói um vetor nulo exceto no último passo de cada episódio, onde armazena $\gamma (1 - \mathrm{term}) \hat{V}(s_T)$, e executa sobre ele a varredura reversa $x_t + \gamma x_{t+1} + \gamma^2 x_{t+2} + \cdots$ da :numref:`sec_baselines`, propagando esse valor para todos os passos anteriores com o fator $\gamma^{T-t}$:

<!--en:deb6ec62-->
## REINFORCE no CartPole

<!--en:2d937d47-->
Com a rede de política, a rede de valor e os alvos definidos, montamos o laço de treinamento e o executamos no problema do carrinho com haste.

<!--en:b53114de-->
### O Laço de Treinamento

<!--en:f4943bca-->
`train_reinforce` implementa o REINFORCE com baseline aprendido para qualquer objeto de política: `make_agent(seed)` constrói o agente e `env_name` identifica o ambiente. Cada atualização coleta oito episódios com `rollout`, calcula os alvos $y_t$, realiza um passo na política com pesos calculados a partir de $y_t - \hat{V}(s_t)$ e, em seguida, ajusta $\hat{V}$ aos alvos com quarenta passos de regressão. Além do uso de redes, quatro aspectos diferem das execuções com baseline aprendido da :numref:`sec_baselines`. O otimizador é o Adam, pertencente a cada `Policy`, em vez do SGD simples. Os pesos passam por `d2l.standardize`, que subtrai a média do lote e divide pelo desvio padrão do lote. O baseline é ajustado por regressão em vez de elemento por elemento. Episódios truncados recebem bootstrap.

<!--en:cc0a37c0-->
Sob o Adam, dividir todos os pesos por um mesmo número positivo mal altera o passo, porque o Adam divide cada coordenada por uma estimativa móvel de sua própria escala (o exercício :exref:`ex_deep-rl-normalization-adam` torna isso preciso). Ainda assim, a normalização cumpre dois papéis. Sua centralização funciona como um segundo baseline, calculado a partir do próprio lote. Sua divisão mantém estável a escala dos pesos enquanto os retornos crescem ao longo de uma execução — deriva que a média de decaimento lento do Adam só acompanha com atraso.

<!--en:e5d3005c-->
A atualização resultante não é o gradiente do objetivo $J(\theta)$. Com $N$ passos no lote e pesos normalizados $\tilde{w}_t$, o passo na política segue

<!--en:69cecd9b-->
Quatro fatores separam $\hat{g}$ de $\nabla_\theta J$. O fator $\gamma^t$ é descartado, de modo que o escore em um passo tardio pesa tanto quanto em um passo inicial; trata-se do estimador de recompensa restante da :numref:`sec_baselines`, que em geral não é o gradiente de nenhuma função objetivo :cite:`Nota.Thomas.2020`. Os alvos $y_t$ de um episódio truncado contêm $\hat{V}(s_T)$, fazendo o erro do crítico no corte entrar nos pesos como viés. A centralização usa a própria média do lote, que depende fracamente das ações amostradas. Dividir por $N$ e pelo desvio padrão do lote reescalona cada lote pelos seus próprios dados, após o que o Adam dá um passo de tamanho aproximadamente fixo. Nenhum teorema de aproximação estocástica se aplica diretamente a essa combinação; assim, a evidência de que o laço funciona vem dos experimentos, e não de uma demonstração de convergência.

<!--en:34634cf1-->
### CartPole

<!--en:5c1537e2-->
O CartPole é o problema clássico de equilíbrio de haste :cite:`Barto.Sutton.Anderson.1983`. Seu estado consiste nos quatro números descritos na abertura, e suas duas ações empurram o carrinho para a esquerda ou para a direita. Cada passo com a haste erguida rende recompensa $1$. O episódio termina quando a haste inclina demais ou o carrinho sai do trilho, sendo truncado após 500 passos, de modo que o melhor retorno possível é 500. Em comparação com as execuções no lago, três configurações mudam: o construtor é `ActorCritic.mlp(4, 2)` em vez de `Policy.tabular(16, 4)`, o ambiente é `'CartPole-v1'` e o desconto é $0.99$, elevando o horizonte efetivo $1/(1-\gamma)$ da :numref:`sec_mdp` de 20 para 100 passos. `d2l.run_seeds` (:numref:`sec_utils`) executa o gerador de treinamento uma vez por semente e empilha os resultados produzidos. Treinamos três sementes por 60 atualizações:

<!--en:122ace41-->
A política não treinada equilibra a haste por cerca de 20 passos. A média de lote de todas as sementes atinge o teto de 500 passos por volta da atualização 50 e ali permanece na maior parte do tempo, embora lotes isolados ainda apresentem quedas pontuais. Nessa tarefa, a correção de limite de tempo quase não alterou o retorno médio em nossas execuções, pois apenas os episódios bem-sucedidos são truncados, mas sem ela a política deixava o teto com mais frequência no final do treinamento.

<!--en:22320d69-->
### A Perda Substituta

<!--en:851c7442-->
`train_reinforce` produz um segundo número a cada atualização: o valor `L` da perda substituta minimizada por `policy_step` (:numref:`sec_policygradient`). Frameworks de aprendizado profundo expressam atualizações por meio de perdas escalares; por isso, em vez de montar $\hat{g}$ explicitamente, `policy_step` minimiza

<!--en:71085d95-->
mantendo fixos os pesos $\tilde{w}_t$. Eles chegam como um array NumPy e não carregam grafo de gradientes. O gradiente de $L$ é $-\hat{g}$, de modo que um passo de descida em $L$ equivale a um passo na direção de $\hat{g}$. O valor de $L$, contudo, não estima quão bem a política se desempenha. $L$ é construída apenas para ter a derivada correta nos parâmetros atuais, e nada mais; logo, uma queda em $L$ não significa necessariamente um aumento no retorno. As execuções no CartPole registraram ambos:

<!--en:4e34fe16-->
Enquanto o retorno sobe de 20 para 500, $L$ permanece pequena, com módulo abaixo de $0.1$, e negativa em quase todas as atualizações após a primeira. Como os pesos normalizados têm média zero e dispersão unitária, $L$ vale menos o desvio padrão das log-probabilidades no lote multiplicado por sua correlação com os pesos (exercício :exref:`ex_deep-rl-surrogate-value`). Ela é negativa quando as ações de peso positivo já possuem probabilidade acima da média, e sua magnitude nada diz sobre o retorno. Para acompanhar o treinamento, observe o retorno e quantidades que descrevam a própria atualização, como o quanto a política se deslocou.

<!--en:2131d126-->
## Ações Contínuas

<!--en:676b92e7-->
Um softmax exige uma lista finita de ações. Muitos problemas de controle têm, em vez disso, uma ação real, como um torque ou um ângulo de direção. A dedução pela função escore da :numref:`sec_policygradient` nunca usou a finitude do conjunto de ações; ela exige apenas que $\log \pi_\theta(a \mid s)$ possa ser diferenciada em $\theta$. Assim, uma política cuja densidade sobre ações reais tenha essa propriedade pode ser treinada pelo mesmo laço.

<!--en:43196153-->
### A Política Gaussiana

<!--en:87ab5d6d-->
Retornamos ao pêndulo da :numref:`sec_optimal_control` (`Pendulum-v1`). Um pêndulo pende de um pivô motorizado, e a ação é um torque $u \in [-2, 2]$. Escrevemos $\vartheta$ para o ângulo do pêndulo em relação à vertical superior, reservando $\theta$ para os parâmetros da política. Os planejadores da :numref:`sec_optimal_control` conheciam as equações de movimento e as diferenciavam. O agente por gradiente de política nada sabe sobre elas: enxerga apenas a observação $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ e, a cada passo, a recompensa $-(\vartheta^2 + 0.1\,\dot{\vartheta}^2 + 0.001\,u^2)$ com $\vartheta$ reduzido a $[-\pi, \pi]$, de modo que o custo é mínimo quando o pêndulo permanece parado no topo. Cada episódio começa em um ângulo aleatório e é truncado após 200 passos. Um pêndulo sem controle acumula retorno próximo de $-1200$, enquanto um controlador que o embala até o topo e o equilibra obtém cerca de $-200$ ou melhor.

<!--en:2fba39b6-->
Usamos uma política gaussiana $\pi_\theta(a \mid s) = \mathcal{N}\big(a; \mu_\theta(s), \sigma^2\big)$, cuja rede produz a ação média. `GaussianHead` é essa rede. Um *tronco* calcula características ocultas — uma camada tanh por padrão; o argumento `trunk` permite substituí-lo por qualquer módulo com `hidden` saídas. Uma camada linear mapeia as características para a média $\mu_\theta(s)$; com `zero_mean=True`, seus pesos e viés começam em zero, opção usada nas execuções do Pendulum abaixo. O logaritmo do desvio padrão $\log \sigma$ é, por padrão, um único vetor aprendido, de modo que $\sigma$ é o mesmo em todos os estados. Com `state_std=True`, ele se torna uma segunda camada linear sobre as características, limitada ao intervalo $[-5, 2]$, fazendo $\sigma$ depender do estado; o exercício :exref:`ex_deep-rl-gaussian-score` utiliza essa opção. Como $\log \sigma$ pertence ao módulo da política, o passo na política o atualiza junto com a média:

<!--en:4ee9aec1-->
`GaussianPolicy` herda de `ActorCritic`, constrói uma `GaussianHead` e uma rede de valor com `tanh_mlp`, tal como em `mlp`, e sobrescreve os três métodos que dependem da distribuição: `log_prob`, `act` e `act_greedy`. `rollout`, `policy_step`, `fit_value` e `train_reinforce` usam apenas essa interface e não precisam de nenhuma modificação:

<!--en:640c5393-->
O ambiente limita cada torque amostrado a $[-2, 2]$, de modo que `act` pode retornar diretamente o sorteio gaussiano ilimitado; `log_prob` avalia a amostra sem recorte, e o exercício :exref:`ex_deep-rl-gaussian-score` mostra por que a estimativa permanece não viesada. A atualização usa `log_prob` apenas por meio de seu gradiente, o escore. Com $z = (a - \mu)/\sigma$, o escore de uma gaussiana é

<!--en:a6314f54-->
Com peso positivo, uma amostra acima da média puxa $\mu$ para cima, uma amostra distante da média em qualquer direção puxa $\sigma$ para cima e uma amostra próxima da média puxa $\sigma$ para baixo. Verificamos `log_prob` contra a fórmula da densidade gaussiana e seus gradientes contra essas duas expressões, em $\sigma = 0.5$ e cinco estados e ações aleatórios. O viés da camada da média entra em $\mu$ com derivada $1$, de modo que seu gradiente é o escore em $\mu$ somado sobre as cinco amostras:

<!--en:84a7ab02-->
As três verificações imprimem `True`: `log_prob` é a densidade gaussiana, e seus gradientes correspondem ao escore usado pela atualização.

<!--en:658f23b4-->
### Pendulum

<!--en:8eedb550-->
As curvas reportam o retorno não descontado de 200 passos, enquanto a atualização aplica desconto $\gamma = 0.95$, um horizonte efetivo de 20 passos. O desconto aqui é uma escolha nossa, não parte da tarefa. Um torque importa muito mais para as próximas poucas dezenas de passos do que para o custo cem passos adiante, e o horizonte mais curto produz alvos com menor variância ao preço de algum viés em relação ao objetivo reportado; $\gamma = 0.9$ treinou praticamente tão bem em nossas execuções.

<!--en:4fc59dea-->
`pendulum_agent` inicializa os pesos e o viés da camada da média em zero (`zero_mean=True`), de modo que toda semente parte de $\mu = 0$ com $\sigma = 1$, independentemente do sorteio aleatório das demais camadas. Uma média fora de $[-2, 2]$ travaria o aprendizado: o ambiente recortaria quase todas as amostras no mesmo limite, a recompensa deixaria de depender de qual amostra foi sorteada e o escore seria multiplicado por pesos sem nenhuma informação sobre a ação. A inicialização das nossas camadas já mantém a média inicial bem dentro dos limites, mas inicializações com pesos maiores a colocam fora em algumas sementes, fazendo-as estagnar. Uma última camada da política com pesos muito pequenos ou nulos é uma recomendação padrão em métodos on-policy :cite:`Andrychowicz.Raichuk.Stanczyk.ea.2021`. A política precisa primeiro aprender a embalar o pêndulo para cima antes de conseguir equilibrá-lo, por isso treinamos por 300 atualizações de oito episódios:

<!--en:8d9cf864-->
Os retornos começam perto de $-1200$. Todas as execuções aprendem a erguer o pêndulo e equilibrá-lo. Sua média móvel de dez atualizações cruza $-200$ após cerca de 150 a 300 atualizações — isto é, após algumas centenas de milhares de passos no ambiente — e seu melhor nível fica entre cerca de $-150$ e $-200$. As atualizações seguintes permanecem majoritariamente próximas desse patamar, embora uma execução possa recuar algumas centenas de pontos por poucas atualizações. Ao longo do treinamento, $\sigma$ cai para cerca de metade de seu valor inicial, na direção prevista pelo exercício :exref:`ex_deep-rl-gaussian-score` perto de uma boa ação. Aqui a correção de limite de tempo faz diferença: todo episódio do Pendulum é truncado e, sem a correção, apenas cerca de metade das sementes em nossas execuções alcançou $-200$ dentro do mesmo orçamento.

<!--en:c867eb8e-->
Algumas centenas de milhares de passos representam muita experiência para uma tarefa tão pequena. Cada lote de 1600 passos alimenta uma única atualização e é em seguida descartado, e os pesos vêm de retornos inteiros em vez de uma estimativa aprendida do valor de cada ação. O método ator-crítico suave (:numref:`sec_sac`) atinge $-200$ na mesma tarefa em cerca de 5000 a 11 000 passos. Como um método consegue extrair tanto mais aprendizado de cada amostra é a questão abordada no :numref:`chap_deep_rl`.

<!--en:abbb9e5f-->
### Gradientes da Função Escore e por Caminho

<!--en:70f42736-->
Uma ação contínua também permite uma segunda maneira de diferenciar uma recompensa esperada. Considere um único estado, uma política gaussiana $a \sim \mathcal{N}(\mu, \sigma^2)$ e uma recompensa diferenciável conhecida $Q(a)$. O gradiente de $\mathbb{E}[Q(a)]$ em relação a $\mu$ admite duas formas equivalentes:

<!--en:4cc68995-->
A primeira igualdade é a identidade da função escore utilizada ao longo de todo este capítulo. A segunda substitui $a = \mu + \sigma z$, transferindo $\mu$ da distribuição para dentro de $Q$, e diferencia através da própria amostra. Esse é o gradiente *por caminho* (pathwise) ou de reparametrização :cite:`Kingma.Welling.2014`, e a :numref:`fig_rl_score_vs_pathwise` mostra por onde flui o gradiente de cada estimador. Com $Q$ conhecida, ambos são não viesados. Comparamos seu ruído em $Q(a) = -(a - 1)^2$ com $\mu = 0$ e $\sigma = 0.5$, caso em que o gradiente exato vale $2$:

<!--en:6f749ca1-->
Ambas as médias amostrais ficam próximas de $2$. As variâncias exatas de amostra única são $21.75$ para a função escore e $1.0$ para o estimador por caminho — uma razão de cerca de vinte — e somar a constante $10$ a $Q$ eleva a variância da função escore para $281.75$, pois $Q$ multiplica o escore. O estimador por caminho depende apenas de $Q'$, de modo que somar uma constante não o altera. O exercício :exref:`ex_deep-rl-score-pathwise-variance` deduz essas variâncias; a razão depende de $Q$, de $\sigma$ e do deslocamento constante. O preço da menor variância é precisar de acesso a $Q$ como função diferenciável da ação. Na prática, $Q$ é um crítico aprendido $Q_w$, e então o erro em seu gradiente em relação à ação $\partial Q_w / \partial a$ transforma-se em viés no gradiente da política.

<!--en:ac056aef-->
![Dois estimadores do mesmo gradiente. (a) O estimador da função escore usa o ambiente apenas por meio da recompensa retornada, de modo que o ambiente não precisa ser diferenciável. (b) O estimador por caminho escreve a amostra como $a = \mu_\theta(s) + \sigma_\theta z$, aqui com um único $\sigma_\theta$ aprendido, e diferencia através de $\partial Q_w / \partial a$ e $\partial a / \partial \theta$. O crítico $Q_w$ precisa ser diferenciável na ação. Ele pode ser treinado por regressão em dados reutilizados, e seu erro em $\partial Q_w / \partial a$ torna-se viés no gradiente.](../img/mdl-rl-score-vs-pathwise.svg)

<!--en:793da22d-->
A forma por caminho também explica como o controle contínuo evita uma maximização sobre ações. Um método baseado em valor age calculando $\max_a Q(s, a)$, o que no lago é uma simples consulta entre quatro ações, mas para $a \in \mathbb{R}^d$ torna-se um problema de otimização a cada passo. O gradiente determinístico de política, em vez disso, treina uma rede de ator para produzir diretamente uma ação de alto valor, seguindo $\partial Q_w / \partial a$ através de um crítico aprendido :cite:`Silver.Lever.Heess.ea.2014`.

<!--en:500cbf8b-->
## Generalização entre Estados

<!--en:99aeec88-->
A abertura pediu uma função que atribuísse valores semelhantes a estados semelhantes. A :eqref:`eq_deeprl_kernel` mostra que um passo de gradiente se espalha pelos estados de acordo com o kernel $k$. Medimos agora esse espalhamento para uma rede de valor recém-construída com a mesma arquitetura usada para treinar o CartPole.

<!--en:d63ba7fb-->
### Uma Sonda de Acoplamento entre Estados

<!--en:fb4097c1-->
A sonda eleva $\hat{V}$ em um dentre 256 estados aleatórios em $[-1, 1]^4$ por meio de um único passo de gradiente rumo a um alvo uma unidade acima de sua estimativa atual, registrando a variação em todos os 256 estados. Em seguida, faz o mesmo para uma tabela de dezesseis elementos. Cada sonda substitui o otimizador Adam `opt_v` pelo SGD simples (`d2l.plain_sgd`, :numref:`sec_utils`), de modo que o único passo siga a :eqref:`eq_deeprl_kernel`; o Adam reescalonaria cada parâmetro por sua própria escala móvel. `fit_value` minimiza o erro quadrático médio, cujo gradiente é o dobro do gradiente de metade do erro quadrático, fazendo o passo de $0.25$ na tabela mover seu elemento em $0.5$. A célula ordena as outras 255 sondas por sua distância até o estado perturbado:

<!--en:77095610-->
O estado perturbado sobe, e as dez sondas mais próximas dele sobem quase na mesma proporção, mais de 80% de sua variação. A variação decai com a distância e, nas sondas mais afastadas, fica próxima de zero ou ligeiramente negativa: algumas sondas movem-se na direção oposta. A tabela desloca o elemento perturbado em $+0.50$ e nenhum outro elemento. O quanto as sondas mais distantes descem, e quantas descem, depende da inicialização aleatória da rede; o formato geral, não. A :numref:`fig_rl_table_vs_network` ilustra esse mesmo contraste em um estado unidimensional.

<!--en:1529d9e0-->
![O que uma atualização de valor afeta. Uma estimativa de valor sobre um estado unidimensional é ajustada como uma tabela de dezesseis elementos e como uma rede com 64 unidades tanh, e cada uma realiza um passo de gradiente rumo a um alvo uma unidade acima de sua estimativa no estado marcado $x_0$, com o tamanho de passo $\eta_V$ escolhido para que $x_0$ se desloque de $+0.50$. (a) A tabela move um único elemento e nada mais. (b) A rede move toda a sua curva, porque a estimativa de cada estado compartilha parâmetros com a de $x_0$. (c) As duas variações lado a lado. Em primeira ordem, a variação da rede é $\eta_V\,\big(y - \hat{V}(x_0)\big)\,k(x, x_0)$ para o alvo $y$, em que $k$ é o produto interno dos gradientes nos parâmetros em $x$ e em $x_0$: uma elevação ao redor de $x_0$ que fica negativa além de $x \approx 0.7$ e chega a $-0.20$ na extremidade oposta.](../img/mdl-rl-table-vs-network.svg)

<!--en:f9d95612-->
A elevação positiva é generalização: a experiência em um estado informa as estimativas em estados semelhantes, razão pela qual uma rede aprende o CartPole sem precisar de uma partição manual do espaço de estados. O campo distante negativo é interferência: ajustar uma região do espaço de estados altera as estimativas em regiões ausentes do lote. Uma política de CartPole que equilibra bem coleta lotes de estados quase verticais, e ajustá-los desloca as estimativas em grandes ângulos da haste que o lote nunca visita (o exercício :exref:`ex_deep-rl-tangent-kernel` acompanha esse efeito em detalhe). Tais alterações podem fazer a curva de treinamento cair mesmo quando cada atualização ajusta bem seu próprio lote.

<!--en:11872edd-->
### Limites do Agente de Monte Carlo

<!--en:650e4767-->
A rede de valor desta seção é ajustada a retornos observados, exceto nos cortes por limite de tempo, nos quais o alvo contém sua própria estimativa $\hat{V}(s_T)$. Longe do corte, ajustá-la reduz-se a uma regressão ordinária. Métodos que fazem *bootstrap* em todos os passos, inserindo a estimativa do próximo estado em cada alvo, perdem essa propriedade: seu alvo se move a cada atualização, a atualização deixa de ser o gradiente de um objetivo fixo e, com aproximadores não lineares ou dados vindos de outra política, a iteração pode divergir :cite:`Tsitsiklis.VanRoy.1997`.

<!--en:cf70873e-->
Já sabemos treinar uma rede de política em estados contínuos e ações contínuas com o estimador REINFORCE, um baseline ajustado e a correção de limite de tempo. O agente, porém, ainda apresenta três limitações. Ele aguarda o término de cada episódio, pois seus alvos são retornos completos; a :numref:`sec_actorcritic` faz bootstrap para aprender mais cedo. Ele usa cada lote em um único passo e o descarta; a :numref:`sec_ppo` reutiliza um lote por alguns passos controlados, e a :numref:`sec_dqn` reamostra transições antigas. Ele tampouco limita o quanto uma atualização desloca a política, embora um deslocamento excessivo possa estragar tanto o retorno atual quanto os próximos dados coletados. O :numref:`chap_deep_rl` enfrenta essas três limitações e, com elas, explica a diferença entre algumas centenas de milhares de passos aqui e dez mil no ator-crítico suave.

<!--en:337022ac-->
## Um Mapa dos Métodos

<!--en:8ae0f72f-->
Este capítulo e o próximo apresentam muitos métodos. Duas perguntas situam cada um deles: o que ele aprende, e quais dados podem alimentar sua atualização? A :numref:`fig_rl_roadmap` organiza os métodos segundo essas duas perguntas.

<!--en:57bc259f-->
![Os métodos deste capítulo e do :numref:`chap_deep_rl`, organizados pelo que aprendem e por quais dados podem alimentar suas atualizações. Caixas contínuas contêm os métodos deste capítulo; caixas tracejadas e nomes em cinza pertencem ao :numref:`chap_deep_rl`. A clonagem de comportamento aprende a partir de um conjunto fixo de demonstrações, enquanto o DAgger aprende nos próprios estados visitados pelo aprendiz e rerrotulados por um especialista, o que o situa na coluna on-policy. A iteração de valor fica na coluna off-policy porque sua atualização usa o kernel de transição conhecido em vez de dados gerados por alguma política específica. A seta que sai da caixa de política on-policy indica a reutilização de lotes recentes, que exige correção porque a política mudou desde sua coleta. O modelo aprendido na coluna off-policy é ajustado à própria experiência armazenada pelo agente, que então planeja dentro dele (:numref:`sec_model_based`).](../img/mdl-rl-roadmap.svg)

<!--en:30a34358-->
A :numref:`tab_rl_map` lista os algoritmos de ambos os capítulos indicando o que cada um estima, quais dados pode utilizar e onde é apresentado.

<!--en:67604796-->
:O mapa de algoritmos destes dois capítulos. “Citado na” indica métodos que este livro descreve, mas não implementa.

<!--en:20d47c76-->
| algoritmo | o que estima | quais dados podem alimentar a atualização | onde |

<!--en:caff372e-->
| iteração de valor, iteração de política | $V^*$ exatamente, aplicando o operador de Bellman; $V^\pi$ por avaliação de política | nenhum: consome o kernel $P$ e a recompensa $r$ | :numref:`sec_valueiter` |

<!--en:f5870ab4-->
| clonagem de comportamento | $\pi(a \mid s)$ por entropia cruzada em demonstrações | um conjunto fixo de dados de especialista | :numref:`sec_imitation` |

<!--en:cd81608c-->
| DAgger | o mesmo ajuste | os próprios estados do aprendiz, rerrotulados sob consulta por um especialista | :numref:`sec_imitation` |

<!--en:895a3690-->
| LQR, iLQR, MPC de horizonte móvel | custo restante quadrático exato $V_t(\mathbf{x}) = \mathbf{x}^\top\mathbf{P}_t\mathbf{x}$ e realimentação linear $\mathbf{u}_t^* = -\mathbf{K}_t\mathbf{x}_t$ via recursão de Riccati | nenhum: diferencia a dinâmica conhecida $f(\mathbf{x}, \mathbf{u})$ e o custo quadrático | :numref:`sec_optimal_control` |

<!--en:7376b8a4-->
| Q-learning (tabular) | $Q^*$ a partir de backups amostrados | transições de qualquer comportamento (off-policy) | :numref:`sec_qlearning` |

<!--en:e15e4375-->
| SARSA | o próprio $Q$ da política de comportamento, incluindo exploração | suas próprias transições (on-policy) | :numref:`sec_qlearning` |

<!--en:79ff0100-->
| planejamento por equivalência à certeza | $Q^*$ do modelo estimado por contagens amostrais | transições de qualquer comportamento, contabilizadas | :numref:`sec_qlearning` |

<!--en:c5669b93-->
| UCB, amostragem de Thompson | médias dos braços mais sua incerteza | suas próprias jogadas (no bandit) | :numref:`sec_exploration` |

<!--en:7f3a5650-->
| REINFORCE | $\nabla_\theta J$ pela função escore | apenas trajetórias novas da política atual | :numref:`sec_policygradient` |

<!--en:21691c52-->
| REINFORCE com baselines, RLOO | o mesmo gradiente com menor variância | trajetórias novas da política atual | :numref:`sec_baselines` |

<!--en:20083d19-->
| GRPO | vantagens normalizadas por grupo, sem rede de valor | grupos novos por prompt, cada um reutilizado por alguns passos com corte | pesos na :numref:`sec_baselines`; maquinário na :numref:`sec_rl_sequences` |

<!--en:b814f7bc-->
| REINFORCE com baseline aprendido, em redes | $\pi_\theta$ e $\hat{V}$ como redes | trajetórias novas da política atual | :numref:`sec_deeprl` |

<!--en:06547cc1-->
| ator-crítico (A2C) | $\pi_\theta$ mais um crítico com bootstrap | trajetórias novas, próximas da política atual | :numref:`sec_actorcritic` |

<!--en:3a8bba0e-->
| PPO | $\pi_\theta$ sob razão de probabilidades cortada | um lote, reutilizado por alguns passos | :numref:`sec_ppo` |

<!--en:b8b95e96-->
| otimização de política regularizada por KL (o objetivo por trás do RLHF) | uma política inclinada a partir de uma referência pela recompensa | rollouts pontuados por uma recompensa aprendida | :numref:`sec_regularized`; o RLHF em escala fica para a parte Modelos de Linguagem, que o aprofunda |

<!--en:de6d416f-->
| DQN, Double DQN | $Q$ como rede | um buffer de replay de experiência antiga | :numref:`sec_dqn` |

<!--en:98732b82-->
| Rainbow | DQN mais seus componentes avaliados | um buffer de replay | citado na :numref:`sec_deep_rl-further-reading` |

<!--en:461666ee-->
| DDPG, TD3 | um crítico e um ator determinístico treinado para maximizá-lo | um buffer de replay (off-policy) | citado na :numref:`sec_sac` |

<!--en:19af135c-->
| SAC | dois críticos suaves e um ator estocástico comprimido que maximiza recompensa mais entropia | um buffer de replay (off-policy) | :numref:`sec_sac` |

<!--en:ef6cc582-->
| controle preditivo em modelo aprendido; busca destilada na política | um modelo da dinâmica e da recompensa ajustado por regressão, e planos buscados nele | a própria experiência armazenada do agente, reajustada no modelo | :numref:`sec_model_based` |

<!--en:55d843ff-->
| Dyna, MBPO | o mesmo modelo, usado para imaginar transições extras para um aprendiz off-policy | um buffer de replay mais rollouts do modelo | citado na :numref:`sec_model_based` |

<!--en:c5c0534f-->
| Q-learning offline com pessimismo, CQL | $Q$ penalizado onde os dados são escassos | um conjunto fixo de dados registrados, sem nenhuma interação | :numref:`sec_offline` |

<!--en:6862cb7e-->
| Decision Transformer | um modelo de sequência condicionado ao retorno | um conjunto fixo de dados registrados | citado na :numref:`sec_offline` |

<!--en:3e447af2-->
| MuZero, Dreamer | um modelo aprendido do ambiente, para planejar ou imaginar dentro dele | sua própria interação, reproduzida através do modelo | citado na :numref:`sec_deep_rl-further-reading` |

<!--en:553da28d-->
| DPO | o ótimo regularizado diretamente a partir de preferências | um conjunto fixo de dados de preferências | :numref:`sec_rl_sequences`; a otimização por preferências em escala fica para a parte Modelos de Linguagem, que a aprofunda |

<!--en:30ac03ff-->
## Resumo

<!--en:e121dd15-->
Uma tabela sobre estados contínuos exigiria uma linha para cada visita, de modo que a política e a estimativa de valor tornam-se redes; uma tabela é o caso particular de uma rede linear sobre estados one-hot. A dedução do gradiente de política precisa apenas do escore, portanto o REINFORCE com baseline aprendido se estende às redes com três acréscimos práticos: o baseline é ajustado com passos suficientes de regressão para acompanhar seus alvos, os pesos são normalizados e os episódios interrompidos por limite de tempo recebem bootstrap com o valor de seu último estado. A atualização executada por esse laço é a perda substituta por passo, e não um gradiente não viesado de $J$, e o valor escalar de sua perda nada informa sobre o desempenho. Uma política gaussiana estende o laço para um torque contínuo e, com ela, toda execução no Pendulum ergue e equilibra o pêndulo após algumas centenas de milhares de passos. Uma única atualização desloca a estimativa em todos os estados, elevando estados semelhantes e reduzindo estados distantes. O agente ainda aguarda episódios inteiros, usa cada lote uma só vez e não limita o tamanho de seus passos na política — exatamente o ponto de partida do :numref:`chap_deep_rl`.

<!--en:2294243a-->
## Exercícios

<!--en:bf1be588-->
1. **Desconto no limite de tempo.** `train_reinforce` produz o retorno médio não descontado dos episódios de cada lote, enquanto sua atualização pondera cada passo pela recompensa restante em $\gamma = 0.99$. Cada passo no CartPole rende recompensa $1$, e o ambiente trunca qualquer episódio que atinja 500 passos.
    1. Mostre que o retorno descontado de um episódio de comprimento $T$ é $(1 - \gamma^T)/(1 - \gamma)$ e avalie essa expressão para $T \in \{20, 100, 200, 500\}$. Conclua que o retorno não descontado e o retorno descontado ordenam os episódios de maneira idêntica. Por qual fator cada um cresce quando um episódio se alonga de 200 para 500 passos?
    1. Sem a correção de limite de tempo, calcule a recompensa restante $\hat{G}_t$ em $t \in \{0, 400, 450, 490\}$ de um episódio que atinge o limite. A rede de valor enxerga apenas o estado, e os estados no final de um episódio bem-sucedido assemelham-se aos do início. Qual sinal os pesos dos últimos passos de um episódio bem-sucedido tendem a ter, e o que a atualização da política faz com as ações tomadas nesses passos?
    1. `train_reinforce` soma `batch.truncation_bootstrap(gamma, ac.value_np)` a esses alvos. Suponha que $\hat{V}$ preveja $1/(1 - \gamma)$ em todo estado com a haste erguida. Mostre que o alvo $y_t$ de cada passo de um episódio truncado passa então a valer $1/(1 - \gamma)$, qualquer que seja sua distância até o limite. Por que o alvo de um episódio que termina com a queda da haste continua encolhendo perto do fim, e por que isso está correto?
    1. Todo episódio do Pendulum é truncado, ao passo que no CartPole apenas os episódios bem-sucedidos o são. Use esse fato para explicar por que remover a correção desacelera o Pendulum muito mais do que o CartPole.
   :exlabel:`ex_deep-rl-time-limit`

<!--en:e1c1382c-->
1. [code] **Escore gaussiano.** `GaussianHead` parametriza uma ação unidimensional pela média $\mu$ e pelo log-desvio padrão $\ell = \log \sigma$, armazenado em `log_std`. Escreva $z = (a - \mu)/\sigma$ para uma ação amostrada $a$.
    1. Mostre que $\partial \log \pi / \partial \mu = z / \sigma$ e $\partial \log \pi / \partial \ell = z^2 - 1$, e que ambos têm média zero sob a política.
    1. Seja $Q$ uma função quadrática da ação com segunda derivada $Q''$. Mostre que $\mathbb{E}\big[Q(a)\,(z^2 - 1)\big] = \sigma^2 Q''$, usando $\mathbb{E}[z^4] = 3$. Em qual direção o passo esperado de gradiente de política move $\sigma$ perto de um máximo de $Q$? O que isso implica para a exploração de uma política cuja média se aproxima da melhor ação?
    1. O Pendulum limita cada torque amostrado a $[-2, 2]$, enquanto `log_prob` avalia a amostra sem recorte. Explique por que a estimativa da função escore permanece não viesada para o retorno do ambiente com recorte.
    1. Construa o agente de `pendulum_agent` com `GaussianPolicy(3, 1, state_std=True)`, de modo que $\sigma$ dependa do estado, e treine três sementes com `train_reinforce` tal como na execução do Pendulum. A cada 25 atualizações, registre $\sigma$ no estado pendente $(\cos\vartheta, \sin\vartheta, \dot{\vartheta}) = (-1, 0, 0)$ e no estado vertical $(1, 0, 0)$. Onde $\sigma$ encolhe primeiro, e como isso concorda com o item (b)? Compare a curva de retorno com `runs_p`.

    *Adaptado de Richard S. Sutton e Andrew G. Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf), Exercício 13.4.*
   :exlabel:`ex_deep-rl-gaussian-score`

<!--en:2a5a8454-->
1. [code] **Recompensas descontínuas.** A segunda igualdade da :eqref:`eq_score_vs_pathwise` diferencia através de $Q$. Tome $\mu = 0$ e $\sigma = 0.5$, como no cálculo de `g_score` e `g_path`, e a recompensa de limiar $Q(a) = 1$ para $a > 1$ e $Q(a) = 0$ caso contrário.
    1. Calcule o gradiente exato $\nabla_\mu \mathbb{E}[Q(a)]$. O que o estimador por caminho retorna para cada amostra? Qual etapa da dedução da segunda igualdade falha?
    1. Substitua `Q` naquele cálculo pelo degrau suave $Q_k(a) = 1 / \big(1 + e^{-k(a - 1)}\big)$ para $k \in \{1, 10, 100, 1000\}$ e registre a média e a variância de `g_score` e de `g_path`. As amostras estão em precisão simples, de modo que para $k \geq 100$ o fator $e^{-k(a - 1)}$ sofre overflow nas menores amostras e a derivada da fórmula escrita literalmente resulta em NaN ali; implemente $Q_k$ com uma sigmoide numericamente estável. Trace ambas as variâncias em função de $k$. Qual estimador apresenta menor variância para $k$ grande? Explique como a variância de `g_path` depende de $k$ por meio da altura e da largura de $Q_k'$, e como a variância de `g_score` depende de $k$ por meio de $Q_k$.
    1. O Pendulum limita cada torque amostrado a $[-2, 2]$. O que uma estimativa por caminho através do torque recortado retorna nas amostras fora desse intervalo? Por que a estimativa da função escore do item (c) do problema :exref:`ex_deep-rl-gaussian-score` não perde essas amostras?

<!--en:4fa94afd-->
1. **Valor da perda substituta.** `policy_step` avalia a perda substituta da :eqref:`eq_pg_surrogate_loss` no lote que a política atual acabou de coletar. Os pesos vindos de `d2l.standardize` têm média $0$ e desvio padrão $1$ sobre os $N$ passos do lote.
    1. Mostre que $L(\theta) = -s\, c$, em que $s$ é o desvio padrão de $\log \pi_\theta(a_t \mid s_t)$ sobre o lote e $c$ é o coeficiente de correlação entre os pesos e essas log-probabilidades. Conclua que $|L(\theta)| \leq s$.
    1. Para `GaussianPolicy` com dimensão de ação igual a um, mostre que $s \approx 1/\sqrt{2}$ para toda rede de média e todo $\sigma$. O que isso implica para a perda da política nas execuções do Pendulum?
    1. Como $s$ se comporta no CartPole conforme a política se torna quase determinística? O que isso implica para o valor de $L$ no final do treinamento?
   :exlabel:`ex_deep-rl-surrogate-value`

<!--en:96643939-->
1. [code] **Normalização sob o Adam.** ● Sob o SGD simples, dividir os pesos por seu desvio padrão altera a taxa de aprendizado efetiva (exercício :exref:`ex_baselines-step-size-confound-quantified` da :numref:`sec_baselines`). `train_reinforce`, em vez disso, atualiza com o Adam. Seu passo em cada coordenada é $-\eta\, \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon_0)$, em que $\hat{m}_t$ e $\hat{v}_t$ são médias móveis corrigidas por viés do gradiente $g_t$ e de $g_t^2$, com taxas de decaimento $\beta_1 = 0.9$ e $\beta_2 = 0.999$.
    1. Mostre que, para $\epsilon_0 = 0$, multiplicar todos os gradientes pela mesma constante $c > 0$ mantém inalterado todo passo do Adam.
    1. Mostre que

       $$\hat{v}_t = \frac{1 - \beta_2}{1 - \beta_2^t} \sum_{i=1}^{t} \beta_2^{t-i} g_i^2.$$

       Por qual fator diferem os pesos do gradiente quadrático mais antigo e do mais recente em $t = 300$, a duração das execuções do Pendulum? Suponha que o gradiente de uma coordenada mantenha sinal fixo e caia dez vezes em escala na metade de uma execução de 300 atualizações. Por qual fator o passo ao final da execução é menor que o passo no início?
    1. Mantenha a centralização de `d2l.standardize` em `train_reinforce`, mas descarte sua divisão, de modo que os pesos sejam `A - A.mean()` com `A = G - ac.value_np(batch.obs)` e as duas variantes difiram apenas em escala. Registre o desvio padrão dos pesos de cada lote e treine três sementes de ambas as variantes no CartPole e no Pendulum. Como evolui a escala dos pesos em cada tarefa? Em qual tarefa o item (b) prevê que descartar a divisão alterará mais as curvas de retorno?
   :exlabel:`ex_deep-rl-normalization-adam`

<!--en:f9ec0418-->
1. **Variância da função escore versus por caminho.** ● As amostras `g_score` e `g_path` estimam as duas formas da :eqref:`eq_score_vs_pathwise` para $Q(a) = -(a - 1)^2$ em $\mu = 0$. Use $\mathbb{E}[z^4] = 3$ e $\mathbb{E}[z^6] = 15$ para $z \sim \mathcal{N}(0, 1)$.
    1. Mostre que a variância de amostra única da estimativa da função escore é $15\sigma^2 + 14 + 1/\sigma^2$ e que a da estimativa por caminho é $4\sigma^2$. Avalie ambas em $\sigma = 0.5$ e compare-as com as variâncias impressas.
    1. Somar uma constante $c$ a $Q$ equivale a subtrair o baseline $b = -c$. Usando o escore $a/\sigma^2$ na fórmula de $b^*$ do exercício :exref:`ex_baselines-optimal-constant-baseline` da :numref:`sec_baselines`, mostre que $b^* = -(1 + 3\sigma^2)$ e que a menor variância possível da função escore é $6\sigma^2 + 8$. Verifique a variância impressa para $c = 10$ contra sua fórmula.
    1. Faça $\sigma \to 0$. Como se comportam as duas variâncias, com e sem o baseline ótimo? Explique o limite $8$ da variância da função escore por meio da expansão de Taylor de $Q$ em torno de $\mu$. Qual dos dois estimadores permanece utilizável para um ator determinístico?
   :exlabel:`ex_deep-rl-score-pathwise-variance`

<!--en:d347fef3-->
1. [code] **Kernel tangente.** ● A medição de `dV` eleva $\hat{V}$ em um estado de sonda com um único passo do SGD simples de `fit_value`. Escreva $w$ para os parâmetros da rede de valor e

   $$k(s, s') = \nabla_w \hat{V}(s)^\top \nabla_w \hat{V}(s')$$

   para seu kernel tangente, como na :eqref:`eq_deeprl_kernel`.
    1. Mostre que um passo de gradiente de tamanho $\eta$ sobre $\frac{1}{2}\big(y - \hat{V}(s_0)\big)^2$ altera a estimativa em $s$ de $\eta\, \big(y - \hat{V}(s_0)\big)\, k(s_0, s) + O(\eta^2)$. `fit_value` minimiza $\big(y - \hat{V}(s_0)\big)^2$; como muda a previsão?
    1. Para uma `net_probe` recém-construída, calcule os gradientes $\nabla_w \hat{V}$ nos 256 estados de sonda `S` e os valores do kernel $k(s_0, s)$ para $s_0$ = `S[0]`. Dê um passo de gradiente simples com $\eta = 10^{-3}$ em direção a $y = \hat{V}(s_0) + 1$, sem o Adam, e compare a variação medida em cada sonda com a previsão.
    1. Trace $k(s_0, s) / k(s_0, s_0)$ em função da distância $\|s - s_0\|$. Quantas sondas têm valor negativo de kernel, e como essa contagem se compara ao número de sondas que a célula reportou terem descido?
    1. Uma política de CartPole que equilibra bem coleta lotes compostos sobretudo de estados quase verticais. Use o kernel para explicar como ajustar um lote assim altera a estimativa de valor e a política em grandes ângulos da haste ausentes do lote. Por que essa alteração pode piorar a política nesses ângulos?
   :exlabel:`ex_deep-rl-tangent-kernel`

<!--en:504906ed-->
[Discussões](https://d2l.discourse.group/t/36800)

<!--en:3120a937-->
Aproximação de Funções em Aprendizado por Reforço<br>**tabelas como redes lineares one-hot · kernel tangente neural · MLPs ActorCritic · bootstrap em truncamento · políticas gaussianas · gradientes da função escore vs. por caminho**

<!--en:f4dbbc9d-->
::: {.slide title="Por Que o Controle Contínuo Exige Aproximação de Funções"}

<!--en:b0445376-->
[Motivação e Modelo Mental]{.kicker}

<!--en:2e9e7f94-->
- **Zero revisitas de estado em `CartPole-v1`:** como $\mathbf{s}_t = (x_t, \dot{x}_t, \vartheta_t, \dot{\vartheta}_t)^\top \in \mathbb{R}^4$ é contínuo, o agente jamais visita exatamente o mesmo vetor de estado duas vezes ao longo de $1{,}000$ episódios.

<!--en:f5f8c63e-->
- **Generalização por compartilhamento de pesos:** uma tabela de consulta nada aprende em $\vartheta + 10^{-4}$ a partir de uma atualização em $\vartheta$, ao passo que uma rede neural compartilha os pesos $\theta$ por todo o espaço de estados.

<!--en:4b4d4682-->
::: {.slide title="Tabelas como Redes Lineares One-Hot e o Kernel Tangente"}

<!--en:d055dc30-->
[Como uma Atualização se Espalha entre Estados]{.kicker}

<!--en:5596b72b-->
- **Isolamento tabular ($k(s, s_0) = \mathbf{1}(s = s_0)$):** características one-hot $\nabla_w \hat{V}_w(s) = \mathbf{e}_s$ deixam intacto todo estado não visitado.

<!--en:d61236e9-->
- **Acoplamento neural ($k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$):** positivo para estados próximos $s \approx s_0$ (generalização), mas não nulo ou negativo em estados distantes (interferência).

<!--en:62573b8e-->
::: {.slide title="O Contêiner ActorCritic e os MLPs com Tanh"}

<!--en:5680b301-->
[Substituindo Tabelas de Política e de Valor por Redes]{.kicker}

<!--en:14863a98-->
- **MLPs `tanh` separados de 64 unidades:** `ActorCritic` combina uma rede de ator (`opt_pi`) com uma rede crítica de baseline (`opt_v`).

<!--en:ba6f27d0-->
- **Por que ativações `tanh`:** superfícies suaves de ativação superam a ReLU em benchmarks de controle on-policy de baixa dimensão (Andrychowicz et al., 2021).

<!--en:0fcd1bc1-->
::: {.slide title="Regressão de Valor em Múltiplos Passos por Lote"}

<!--en:d5fa5963-->
[Mantendo Preciso o Baseline do Crítico]{.kicker}

<!--en:4b55998c-->
Diferentemente da atualização tabular direta ($\eta_V = 0.1$), uma rede de valor ajusta alvos $y_t \sim 100$ por meio de passos do Adam de $10^{-2}$:

<!--en:99050266-->
- **Por que 1 passo de gradiente por lote fica atrasado:** no Pendulum, executar `num_steps=1` por lote explica apenas $40\%$–$80\%$ da variância dos retornos ($1 - \textrm{Var}(y - \hat{V})/\textrm{Var}(y)$), deixando ruído elevado nos pesos da política; `num_steps=40` eleva a variância explicada para $\approx 99\%$.

<!--en:6bbae790-->
::: {.slide title="Fazendo Bootstrap em Truncamentos por Limite de Tempo"}

<!--en:b89031a5-->
[Evitando Penalidades Artificiais em Episódios Longos]{.kicker}

<!--en:d0e01247-->
- **Severidade numérica no CartPole ($\gamma = 0.99$):** no passo $t = 490$ de uma vitória de 500 passos ($\hat{V} \approx 100$), a recompensa restante sem bootstrap $\hat{G}_{490} \approx 9.6$ gera vantagem de $-90.4$, punindo o equilíbrio correto.

<!--en:76d2bffe-->
::: {.slide title="O Laço de Treinamento do REINFORCE Neural"}

<!--en:22709e19-->
[Combinando Rollouts, Bootstrap de Truncamento e Regressão de Valor]{.kicker}

<!--en:34477627-->
`train_reinforce` coleta 8 episódios por atualização, soma `truncation_bootstrap` a `reward_to_go`, padroniza as vantagens empíricas $y_t - \hat{V}_w(s_t)$, atualiza o ator uma vez e ajusta o crítico por 40 passos:

<!--en:9b1bb91c-->
- **Quatro desvios práticos em relação a $\nabla_\theta J$ exato:** (1) descartar $\gamma^t$ atribui peso igual a todos os passos; (2) fazer bootstrap em $s_T$ injeta viés do crítico nos cortes; (3) a centralização por lote acopla as amostras; e (4) dividir por $\sigma$ do lote e por $N$ reescalona os gradientes antes da normalização por coordenada do Adam.

<!--en:7d327804-->
::: {.slide title="REINFORCE com Baseline Aprendido no CartPole"}

<!--en:ed5fad26-->
[Atingindo o Teto de 500 Passos]{.kicker}

<!--en:8d42676d-->
Treinar 3 sementes de `ActorCritic.mlp(4, 2)` em `CartPole-v1` com $\gamma = 0.99$ (horizonte efetivo de 100 passos) resolve a tarefa em até 50 atualizações ($\approx 120{,}000$ passos no ambiente):

<!--en:f7c56124-->
- **Subida rápida a partir de ações aleatórias:** os MLPs não treinados deixam a haste cair após $\approx 20$ passos; todas as 3 sementes atingem o teto de $500$ passos até a atualização 50.

<!--en:67e97ec8-->
- **Papel do bootstrap em truncamento:** sem `truncation_bootstrap`, atualizações tardias caem frequentemente abaixo de $500$, pois trajetórias bem-sucedidas penalizam seus passos finais.

<!--en:aaa9e489-->
::: {.slide title="Por Que o Valor Escalar da Perda Substituta Não É Informativo"}

<!--en:6b4df173-->
[Monitorando Corretamente o Treinamento em RL]{.kicker}

<!--en:431f790d-->
Frameworks de aprendizado profundo calculam o gradiente de política diferenciando a **perda substituta** escalar $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ com $\tilde{w}_t$ desconectado do grafo:

<!--en:80f5616d-->
- **O gradiente coincide, o valor escalar não:** enquanto o retorno no CartPole sobe de $20$ para $500$, $L(\theta)$ oscila perto de $-0.05$ porque os pesos padronizados $\tilde{w}_t$ têm média $0$ e variância unitária.

<!--en:cb27c277-->
- **Regra de depuração:** monitore sempre os retornos dos episódios, a variância explicada pelo valor e a entropia da política — jamais o valor escalar de $L(\theta)$.

<!--en:0a594cb1-->
::: {.slide title="Ações Contínuas: A Política Gaussiana"}

<!--en:25522586-->
[Parametrizando Torques de Valor Real]{.kicker}

<!--en:2fec61b0-->
Para controle contínuo (`Pendulum-v1`, torque $u \in [-2, 2]$), `GaussianPolicy` modela $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ usando uma cabeça MLP para a média $\mu_\theta(s)$ e um parâmetro aprendível de log-desvio padrão $\log\sigma$:

<!--en:b03d695d-->
em que $z = (a - \mu_\theta(s))/\sigma$.

<!--en:7a73b2f1-->
- **Como $\mu$ e $\sigma$ se adaptam:** um peso de vantagem positivo $\tilde{w}_t > 0$ puxa a média $\mu_\theta(s)$ na direção de $a_t$ (via $z/\sigma$), amplia $\sigma$ quando um extremo $|z| > 1$ tem sucesso e encolhe $\sigma$ quando ações próximas da média $|z| < 1$ têm sucesso.

<!--en:487644cf-->
::: {.slide title="Erguendo o Pendulum com REINFORCE Neural"}

<!--en:1a97dd48-->
[Inicialização de Média Zero e Complexidade Amostral]{.kicker}

<!--en:973394ea-->
Treinar `GaussianPolicy(3, 1, zero_mean=True)` em `Pendulum-v1` por 300 atualizações de 8 episódios ($480{,}000$ passos totais) ergue e equilibra o pêndulo em todas as sementes:

<!--en:f8c4990f-->
- **Por que `zero_mean=True` importa:** inicializar a última camada da média em zero ($\mu_0(s) = 0, \sigma_0 = 1$) impede que torques iniciais saturem os limites de corte $[-2, 2]$, onde o sinal de recompensa desaparece.

<!--en:d3fbf1b9-->
- **Alto custo amostral on-policy vs. a §{sec_optimal_control} e a §{sec_sac}:** diferentemente do planejador iLQR da §{sec_optimal_control} (que diferenciava diretamente a física conhecida), o REINFORCE livre de modelo aprende apenas com observações trigonométricas $(\cos\vartheta, \sin\vartheta, \dot{\vartheta})$ e recompensas escalares — levando $150$–$300$ atualizações ($\sim 300{,}000$ passos) para cruzar a marca de equilíbrio de $-200$ da §{sec_optimal_control}, ao passo que o SAC off-policy (§{sec_sac}) resolverá a tarefa em $5{,}000$–$11{,}000$ passos.

<!--en:e0f3214b-->
::: {.slide title="Gradientes de Ação pela Função Escore vs. por Caminho"}

<!--en:9c4c2a98-->
[Duas Formas de Diferenciar Através de Ações Contínuas]{.kicker}

<!--en:3e5e5320-->
Quando o retorno ou crítico $Q(a)$ é uma função diferenciável de uma ação contínua $a = \mu + \sigma z$ com $z \sim \mathcal{N}(0, 1)$, podemos comparar o gradiente da função escore com o **gradiente por caminho** (Kingma & Welling, 2014):

<!--en:f09bbd6c-->
- **Variância 20× menor e invariância a deslocamentos:** em $Q(a) = -(a-1)^2$ com $\mu = 0, \sigma = 0.5$, o estimador por caminho tem variância $1.00$ vs. $21.5$ na função escore (exata: $21.75$), além de ser totalmente invariante à soma de $+10$ em $Q(a)$ (que infla a variância da função escore para $281$).

<!--en:4059089b-->
::: {.slide title="Fluxo de Informação: Função Escore vs. Crítico por Caminho"}

<!--en:5f909a7c-->
[Contrapartida entre Recompensas em Caixa-Preta e Viés do Crítico]{.kicker}

<!--en:6bf6657d-->
Comparar os grafos computacionais mostra por que o REINFORCE on-policy usa a função escore enquanto métodos ator-crítico contínuos off-policy (DDPG, TD3, SAC) usam gradientes por caminho:

<!--en:8874e5b1-->
- **Função escore (a):** trata o ambiente como uma caixa-preta não diferenciável que retorna números escalares $R$, funcionando tanto para ações discretas quanto para dinâmicas desconhecidas sem viés vindo da inclinação de um crítico.

<!--en:9093c6c4-->
- **Gradiente por caminho (b):** diferencia $\partial Q_w / \partial a \cdot \partial a / \partial \theta$ através de um crítico neural aprendido $Q_w(s, a)$, trocando uma redução maciça de variância por sensibilidade a erros em $\partial Q_w / \partial a$.

<!--en:3c9642fd-->
::: {.slide title="Medindo o Acoplamento entre Estados pelo Kernel Tangente"}

<!--en:6ef0380c-->
[Generalização e Interferência em um MLP de Valor]{.kicker}

<!--en:ff11e719-->
Aplicar um único passo do SGD simples para elevar $\hat{V}_w(s_0)$ em um estado $s_0 \in [-1, 1]^4$ em $+0.50$ mede como o MLP `tanh` de 64 unidades desloca outros 255 estados aleatórios ordenados pela distância euclidiana $\|s - s_0\|$:

<!--en:16c22031-->
- **Generalização local vs. deriva em campo distante:** os 10 estados mais próximos em $\mathbb{R}^4$ sobem de $+0.43$ a $+0.49$ (quase $90\%$ do deslocamento de $+0.49$ a $+0.55$ em $s_0$), enquanto os 10 estados mais distantes derivam ligeiramente para valores negativos ($-0.01$ a $-0.06$, com $6$–$15$ dos $255$ estados movendo-se *para baixo*), ao passo que a tabela de consulta move $+0.50$ em $s_0$ e $0.000000$ em todo o resto.

<!--en:bf381d44-->
::: {.slide title="Visualizando Isolamento Tabular vs. Acoplamento em Rede"}

<!--en:71a8d2a0-->
[A Faca de Dois Gumes da Aproximação de Funções]{.kicker}

<!--en:2f69fceb-->
Traçar uma fatia 1D da função valor antes e depois de uma única atualização de $+0.50$ em $x_0$ ilustra por que o RL neural é ao mesmo tempo poderoso e frágil:

<!--en:0eb726c9-->
- **Generalização (a elevação positiva ao redor de $x_0$):** a experiência em $x_0$ informa imediatamente estados vizinhos sem precisar visitá-los.

<!--en:527fd6a1-->
- **Interferência e a tríade mortal:** ajustar lotes de estados verticais no CartPole altera $\hat{V}_w(s)$ em grandes ângulos de inclinação; combinado com bootstrap e dados off-policy (a **tríade mortal** da §{sec_dqn}; Tsitsiklis & Van Roy, 1997, demonstraram a divergência), o acoplamento global de parâmetros pode fazer o aprendizado de valor com bootstrap divergir.

<!--en:787fd309-->
::: {.slide title="Síntese: Roteiro do Capítulo §{num:chap_reinforcement_learning} e do Capítulo §{num:chap_deep_rl}"}

<!--en:d9b3ea77-->
[O Que Cada Método Aprende e Quais Dados Consome]{.kicker}

<!--en:dd11e162-->
Cada algoritmo dos Capítulos §{num:chap_reinforcement_learning} e §{num:chap_deep_rl} posiciona-se segundo dois eixos: **qual objeto ele parametriza** (valores, política ou modelo de dinâmica) e **qual distribuição de dados alimenta sua atualização**:

<!--en:cba37c25-->
- **Caixas contínuas (Capítulo §{num:chap_reinforcement_learning}):** programação dinâmica exata sobre $P$, TD tabular (Q-learning/SARSA), bandits (UCB/Thompson), imitação (BC/DAgger), controle ótimo (LQR/iLQR/MPC) e gradientes de política Monte Carlo on-policy (REINFORCE/RLOO/GRPO).

<!--en:906c2821-->
- **Caixas tracejadas (Capítulo §{num:chap_deep_rl}):** atores-críticos com bootstrap (A2C), reutilização de lote com corte (PPO), redes de valor com buffer de replay (DQN, SAC), modelos aprendidos de dinâmica e RL offline pessimista.

<!--en:b54c51ac-->
::: {.slide title="Teste de Conceitos: Aproximação de Funções em RL"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:dc750f4d-->
Teste seu entendimento sobre bootstrap em limites de tempo, escores gaussianos e gradientes por caminho:

<!--en:e4355598-->
1. **Bootstrap em truncamento:** no passo $t = 490$ de um episódio de 500 passos no CartPole ($\gamma = 0.99$) em que $\hat{V}_w(s) \approx 100$ para todos os estados verticais, qual é a recompensa restante sem bootstrap $\hat{G}_{490}$, e qual é o alvo com bootstrap $y_{490}$?

<!--en:005d1068-->
2. **Decaimento da exploração gaussiana:** sob o escore gaussiano $\partial_{\log\sigma} \log \pi_\theta(a \mid s) = z^2 - 1$, por que $\sigma$ encolhe automaticamente à medida que a rede da média $\mu_\theta(s)$ converge para a ação ótima $a^*(s)$?

<!--en:c9c052eb-->
3. **Função escore vs. por caminho em recompensas descontínuas:** se um verificador paga uma recompensa em degrau $Q(a) = \mathbf{1}(a > 1)$, qual gradiente o estimador por caminho $\mathbb{E}[Q'(\mu + \sigma z)]$ retorna, e por que o estimador da função escore continua funcionando?

<!--en:557b98b6-->
**Respostas:**

<!--en:ff5d2be7-->
1. Sem bootstrap, $\hat{G}_{490} = \sum_{k=0}^9 0.99^k = (1 - 0.99^{10})/0.01 \approx 9.56$, gerando uma falsa vantagem negativa $9.56 - 100 = -90.44$. Somar $\gamma^{10}\hat{V}_w(s_{500}) = 0.99^{10}(100) \approx 90.44$ restaura $y_{490} \approx 100.0$ e vantagem nula.

<!--en:709ee633-->
2. Assim que $\mu_\theta(s) \approx a^*(s)$, amostras próximas da média ($|z| < 1$, onde $z^2 - 1 < 0$) alcançam o maior retorno e recebem pesos de vantagem positivos $\tilde{w}_t > 0$, enquanto amostras distantes ($|z| > 1$) recebem pesos negativos — ambos empurrando $\log\sigma$ para baixo.

<!--en:d364c075-->
3. Como $Q'(a) = 0$ em toda parte exceto no salto em $a = 1$, o estimador por caminho retorna $0$ para toda amostra e falha completamente; o estimador da função escore diferencia $\log \pi_\theta(a)$ em vez de $Q(a)$ e permanece não viesado para recompensas descontínuas.

<!--en:0158bb90-->
::: {.slide title="Resumo: Do RL Tabular à Aproximação de Funções"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:bf227398-->
| Componente | Forma matemática | Propósito e comportamento de sistemas |

<!--en:76f449c9-->
| **Kernel tangente** | $k(s, s_0) = \nabla_w \hat{V}_w(s)^\top \nabla_w \hat{V}_w(s_0)$ | Governa como um passo em $s_0$ generaliza para estados $s$ próximos e interfere nos distantes |

<!--en:c7c46193-->
| **Bootstrap em truncamento** | $y_t = \hat{G}_t + (1 - \textrm{term}_T)\gamma^{T-t}\hat{V}_w(s_T)$ | Restaura o valor futuro não registrado quando um episódio atinge o limite de tempo |

<!--en:e9e5ab22-->
| **Perda substituta** | $L(\theta) = -\frac{1}{N}\sum_t \tilde{w}_t \log \pi_\theta(a_t \mid s_t)$ | Gera $-\hat{g}$ via autograd; seu valor escalar $-s_{\log\pi}\textrm{corr}$ não acompanha o retorno |

<!--en:d275f775-->
| **Política gaussiana** | $\pi_\theta(a \mid s) = \mathcal{N}(a;\; \mu_\theta(s), \sigma^2)$ | Avalia ações contínuas via $\partial_\mu \log\pi = z/\sigma$ e $\partial_{\log\sigma}\log\pi = z^2 - 1$ |

<!--en:687ab006-->
| **Gradiente por caminho** | $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}_{z \sim \mathcal{N}(0, 1)}[Q'(\mu + \sigma z)]$ | Variância $20\times$ menor que a função escore, mas exige um crítico diferenciável $Q_w$ |
