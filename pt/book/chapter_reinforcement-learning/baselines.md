<!--en:6ae91db4-->
# Baselines e Redução de Variância

<!--en:33079fe0-->
Na seção anterior, treinamos uma política aumentando a log-probabilidade de cada ação amostrada proporcionalmente ao retorno de sua trajetória,

<!--en:b28bd62a-->
Em média, essa estimativa é o gradiente do retorno esperado $J(\theta)$. Em um único sorteio, porém, ela não é: com quatro episódios por atualização, uma única estimativa em uma política parcialmente treinada ficava tipicamente distante em mais de três vezes o comprimento do gradiente, e um lote sem nenhum sucesso não produzia atualização alguma. Os pesos explicam grande parte disso. No lago calmo, todo retorno é zero ou $\gamma^{T-1}$, de modo que uma ação é ignorada ou recompensada. Um desvio em um episódio bem-sucedido é reforçado, e o passo que cai em um buraco em um episódio fracassado nunca é penalizado.

<!--en:a3678510-->
Williams percebeu o problema no artigo de 1992 que introduziu o REINFORCE e ali mesmo propôs um remédio: subtrair um nível de referência, um *baseline*, do retorno antes da ponderação :cite:`Williams.1992`. Estatísticos chamam isso de variável de controle. Subtraia algo cuja média você conhece, e a estimativa preserva sua média enquanto sua variância pode cair. Partindo de um único fato — o de que o escore da própria ação da política tem média zero — esta seção determina quais quantidades podem ser subtraídas e quanta variância cada uma remove, medida em comparação com gradientes exatos. Os métodos ator-crítico do próximo capítulo e as atualizações baseadas em grupos usadas no pós-treinamento de modelos de linguagem são esse mesmo estimador com outros baselines.

<!--en:b04bfb8d-->
Mantemos o lago calmo, $\gamma = 0.95$ e a tabela softmax da :numref:`sec_policygradient`. No lago calmo, cada ação afeta visivelmente o retorno; no gelo escorregadio, o sucesso é sobretudo questão de sorte, e o retorno diz pouco sobre qualquer ação isolada (na inicialização uniforme, constatou a :numref:`sec_policygradient`, o lote ali precisa ser cerca de nove vezes maior para alcançar a mesma precisão). Cada atualização usa quatro episódios, poucos o bastante para que diferenças de variância apareçam, e cada comparação de treinamento executa vinte sementes, cem no maior tamanho de passo. Os episódios são truncados após 200 passos. Apenas uma política presa em um ciclo caminha tanto tempo, e seu valor é próximo de zero, de modo que o corte não altera nenhum peso de maneira mensurável; sem ele, os grandes tamanhos de passo usados abaixo produzem episódios com milhares de passos.

<!--en:61f302bc-->
## A Identidade de Média Zero

<!--en:7ac04572-->
Todo método desta seção altera o peso de um escore e precisa manter a média intacta. Uma identidade, já utilizada na demonstração do teorema do gradiente de política (:numref:`sec_policygradient`), garante isso; nós a enunciamos aqui para toda política diferenciável.

<!--en:e462f16d-->
### O Lema da Média Zero

<!--en:28bca877-->
Para a tabela softmax, o escore da ação $a$ no estado $s$ possui um único bloco não nulo, nas preferências do estado $s$:

<!--en:c3f18593-->
Tirando a média sobre a própria ação da política em $s$, a indicadora tem média $\pi_\theta(a' \mid s)$ e cancela o segundo termo. O cancelamento vale para toda política diferenciável.

<!--en:9e9cc77a-->
**Lema.** Para todo estado $s$, $\ \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\ \nabla_\theta \log \pi_\theta(a \mid s) = 0$.

<!--en:be95708e-->
**Demonstração.** $\sum_a \pi_\theta(a \mid s) \nabla_\theta \log \pi_\theta(a \mid s) = \sum_a \nabla_\theta\, \pi_\theta(a \mid s) = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0.$ $\blacksquare$

<!--en:74eaf309-->
Em palavras: em qualquer estado, o escore da ação amostrada tem média zero. A massa de probabilidade que uma ação ganha, as demais perdem.

<!--en:384e71b5-->
### A Identidade Condicional

<!--en:8ce32343-->
A consequência útil é ligeiramente mais forte. Suponha que $c$ seja qualquer quantidade já determinada no momento em que o agente se encontra no estado $s_t$: uma recompensa coletada antes na trajetória, uma constante ou uma função do próprio $s_t$. Condicionado ao prefixo da trajetória $(s_0, a_0, r_0, \ldots, s_t)$, o valor $c$ é fixo enquanto a ação $a_t$ ainda é aleatória e, como a política consulta apenas $s_t$, a esperança interna é justamente aquela coberta pelo lema:

<!--en:4d785fac-->
Podemos, portanto, multiplicar qualquer escore no estimador REINFORCE por uma quantidade desse tipo, ou subtraí-la de seu peso, sem deslocar a média. A condição diz respeito ao prefixo: uma quantidade que dependa de $a_t$ ou de qualquer evento posterior não está coberta.

<!--en:ef33d8d7-->
## Recompensa Restante, Baselines e Variáveis de Controle

<!--en:659ba126-->
A identidade autoriza duas operações sobre o peso no passo $t$: descartar termos fixados antes de $a_t$ e subtrair uma quantidade fixada antes de $a_t$. Nenhuma das duas desloca a média. Saber se alguma delas reduz a variância é uma questão à parte.

<!--en:331c31a1-->
### Recompensa Restante e Causalidade

<!--en:7413758e-->
No estimador REINFORCE, o escore no passo $t$ é multiplicado pelo retorno $R(\tau_i)$ de toda a trajetória, incluindo recompensas coletadas antes de a ação $a_t^i$ ser sorteada. Essas recompensas estão fixadas pelo prefixo, logo, pela identidade condicional, seu produto com o escore no passo $t$ tem média zero. Removê-las deixa

<!--en:3e798be9-->
Isso é *causalidade*: uma ação pode afetar o futuro, não o passado. A soma interna é igual a $\gamma^t \hat{G}_t$, em que

<!--en:60db3d61-->
é a *recompensa restante* (reward-to-go) a partir do passo $t$, o retorno descontado do restante do episódio. O estimador simples multiplica uma soma de $T$ escores por um retorno que é, ele próprio, uma soma sobre $T$ passos, de modo que sua variância cresce rapidamente com o comprimento do episódio quando chegam recompensas em cada passo; remover as recompensas anteriores encurta a soma que multiplica cada escore. Remover um termo de média zero não reduz por si só a variância, porém, pois o termo removido pode estar correlacionado com o que permanece; as medições abaixo exibem ambos os desfechos.

<!--en:633fae28-->
As implementações, inclusive a nossa, também descartam o fator $\gamma^t$ e ponderam o escore no passo $t$ apenas por $\hat{G}_t$:

<!--en:fe1073e8-->
Descartar $\gamma^t$ não é autorizado pela identidade. Isso atribui o mesmo peso a uma visita tardia a um estado e a uma visita inicial, de modo que, para $\gamma < 1$, a média da :eqref:`eq_rtg` se inclina em relação a $\nabla_\theta J$. :citet:`Thomas.2014` identificou esse viés em algoritmos ator-crítico, e :citet:`Nota.Thomas.2020` mostraram que a atualização não corresponde ao gradiente de nenhuma função objetivo. Na política estudada abaixo, a inclinação é de cerca de oito graus (cosseno de $0.991$) e a média é cerca de $1.4$ vez mais longa (exercício :exref:`ex_baselines-reward-to-go-taken-apart`). Mantemos essa convenção, compartilhada pelos métodos construídos sobre esse estimador, e medimos ambas as versões.

<!--en:f78f8c78-->
A recompensa restante de cada passo resulta de uma única passagem reversa por episódio, $\hat{G}_t = r_t + \gamma \hat{G}_{t+1}$, partindo de zero após o último passo. `backward_scan` executa essa recursão para qualquer vetor e fator (seções posteriores aplicam essa varredura a outras quantidades com outros fatores) sobre cada episódio reportado por `Batch.episodes` da :numref:`sec_policygradient`, e `reward_to_go` a aplica às recompensas com fator $\gamma$:

<!--en:f1e0afa7-->
### Baselines

<!--en:7c5f1810-->
A segunda operação é a subtração. Qualquer quantidade $b$ determinada pelo prefixo da trajetória até $s_t$, seja uma constante ou uma função $b(s_t)$ do estado atual, pode ser subtraída da recompensa restante:

<!--en:aac9fe65-->
Tal $b$ é chamado de *baseline*. O termo extra é $b(s_t)$ vezes o escore, que tem média zero pela identidade condicional, de modo que a :eqref:`eq_pg_baseline` e a :eqref:`eq_rtg` têm a mesma média.

<!--en:0e435392-->
No lago nenhuma recompensa restante é negativa, portanto sem um baseline nenhuma ação amostrada jamais é penalizada. Subtrair um valor próximo da recompensa restante típica atribui pesos positivos às continuações que se saíram melhor que o típico e pesos negativos às que se saíram pior. Se a média não muda, como o aprendizado pode mudar? Por meio da variância, que a próxima subseção calcula. E por que não subtrair uma estimativa de $Q(s_t, a_t)$, o melhor preditor do peso? Porque ela depende de $a_t$, fazendo com que a identidade deixe de valer e a média se desloque (exercício :exref:`ex_baselines-admissible`).

<!--en:50a04b06-->
### Variáveis de Controle

<!--en:f39b095f-->
A subtração de um baseline é um caso particular de um método geral para estimação de Monte Carlo. Suponha que desejemos $\mathbb{E}[X]$ e que cada amostra também contenha uma quantidade correlacionada $Y$ cuja esperança é conhecida. Para qualquer escalar $c$, defina

<!--en:2c3d53da-->
Como $\mathbb{E}[Y-\mathbb{E}[Y]]=0$, o estimador $X_c$ tem a mesma esperança que $X$ para todo $c$. Sua variância é

<!--en:b6bae1d5-->
uma função quadrática em $c$, minimizada em

<!--en:d5203bfa-->
Substituir $c^*$ de volta reduz a variância para $(1 - \mathrm{corr}^2)\, \textrm{Var}(X)$, em que $\mathrm{corr}$ é a correlação entre $X$ e $Y$. Uma correlação forte permite uma grande redução: em $\mathrm{corr}=0.9$, a variância cai por um fator de cerca de cinco, ao passo que em $\mathrm{corr}=0$ ela permanece inalterada. A quantidade $Y$ é chamada de *variável de controle* para $X$.

<!--en:60c07ccb-->
Para um gradiente de política, tome $X = \hat{G}_t\, \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ e $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$. Pelo lema, $\mathbb{E}[Y\mid s_t]=0$, e escolher $c=b(s_t)$ recupera a :eqref:`eq_pg_baseline`: um baseline é uma variável de controle construída a partir do escore. O melhor coeficiente é $c^*$, calculado separadamente para cada estado; para um escore vetorial, produtos internos substituem os produtos escalares e fornecem o baseline ótimo $b^*$ do exercício :exref:`ex_baselines-optimal-constant-baseline`. :citet:`Greensmith.Bartlett.Baxter.2004` desenvolvem essa análise para gradientes de política.

<!--en:31c62bf6-->
O menor caso possível evidencia a magnitude do efeito. Tome o problema de um passo da :numref:`fig_rl_score_ascent`: uma única ação $a$ sorteada da distribuição normal $\mathcal{N}(a; \mu, 1)$ em $\mu = 0$, com recompensa $R(a)=0.4+2e^{-(a-2)^2/2}$. A recompensa esperada é $J = \mathbb{E}[R] = 0.92$, o escore em relação a $\mu$ é $a - \mu = a$, e o gradiente exato é $\mathrm{d}J/\mathrm{d}\mu = 0.52$. Uma estimativa de amostra única $R(a)\,a$ tem essa média e desvio padrão de $1.34$, mais de duas vezes e meia a quantidade estimada. Subtrair a recompensa média, $(R(a) - 0.92)\,a$, reduz o desvio padrão para $0.69$. A melhor constante é $b^* = \mathbb{E}[R(a)\,a^2] / \mathbb{E}[a^2] = 1.18$, acima da recompensa média porque ações distantes de zero têm grandes escores e, aqui, grandes recompensas; ela deixa $1-\mathrm{corr}^2 = 0.23$ da variância obtida sem baseline (:numref:`fig_rl_variance_reduction`).

<!--en:95b9a87d-->
![Duas maneiras de acalmar o estimador da função escore. (a) Em um episódio de múltiplos passos, as recompensas coletadas antes de uma ação têm produto esperado nulo com seu escore, restando apenas a recompensa restante $\hat G_3$. (b) No problema de um passo da :numref:`fig_rl_score_ascent`, subtrair a recompensa média reduz o desvio padrão de uma estimativa de amostra única de $1.34$ para $0.69$; ambos os histogramas são recortados nos percentis 1 e 95. (c) A variância em função de um baseline constante $b$ é uma parábola, mínima em $b^* = 1.18$, onde resta $0.23$ da variância em $b = 0$.](../img/mdl-rl-variance-reduction.svg)

<!--en:5d30aca9-->
### A Vantagem e o Baseline Aprendido

<!--en:eb3c70c4-->
No lago, uma única constante não serve para todos os estados: uma célula vizinha ao objetivo tem recompensa restante esperada muito maior que a célula inicial. O baseline natural dependente do estado é o valor do estado. Pela :numref:`sec_valueiter`, $V^\pi(s) = \sum_a \pi(a \mid s)\, Q^\pi(s, a)$, a média da política sobre os valores de suas ações. A *vantagem* de uma ação mede o quanto ela supera essa média,

<!--en:eb12b62b-->
A média é zero pela relação recém-enunciada. Uma vantagem positiva assinala uma ação que supera a média da política em $s$. Como $\mathbb{E}[\hat{G}_t \mid s_t, a_t] = Q^{\pi_\theta}(s_t, a_t)$, o peso $\hat G_t - V^{\pi_\theta}(s_t)$ é uma amostra da vantagem da ação tomada, de modo que a atualização eleva as ações que superam a média do estado e reduz as demais.

<!--en:1b488bcc-->
Não conhecemos $V^{\pi_\theta}$, mas podemos estimá-lo a partir dos mesmos lotes. Mantenha uma tabela $\hat{V}(s)$ e, após cada lote, desloque o elemento de cada estado visitado em direção à recompensa restante ali observada,

<!--en:5d2afa11-->
com tamanho de passo $\eta_V$. Esse é o REINFORCE com baseline :cite:`Williams.1992`. A tabela é ajustada por regressão sobre retornos de Monte Carlo, os valores de recompensa restante de episódios completos. Alvos construídos a partir das próprias previsões de $\hat{V}$ um passo adiante originam os métodos ator-crítico do :numref:`chap_deep_rl`, cuja estimativa de vantagem se reduz a $\hat{G}_t - \hat{V}(s_t)$ quando não há bootstrap algum.

<!--en:381d306c-->
## Centralização, Escalonamento e Normalização

<!--en:33986c4a-->
Na prática, costuma-se padronizar os pesos de cada lote ou comparar entre si as amostras de um grupo, e toda implementação precisa decidir por qual quantidade dividir uma perda somada. Cada escolha altera ou o próprio estimador, ou apenas sua escala, e é fácil confundir os dois efeitos. Distingui-los exige uma política fixa cujo gradiente exato conhecemos.

<!--en:4cbf63b6-->
Reconstruímos `probe` exatamente como na :numref:`sec_policygradient`, com `d2l.train_reinforce_tabular` e as mesmas dezesseis atualizações de dezesseis episódios. Seu valor $J(\theta)=V^{\pi_\theta}(s_0)$ é o primeiro elemento da solução do sistema linear $V = r_\pi + \gamma P_\pi V$ da :numref:`sec_valueiter`, com $P_\pi(s' \mid s) = \sum_a \pi_\theta(a \mid s)\, P(s' \mid s, a)$ e $r_\pi(s) = \sum_a \pi_\theta(a \mid s)\, r(s, a)$. `probe.probs` lê $\pi_\theta$ da sonda, e `mdp.policy_value(pi_np)` resolve esse sistema em NumPy e retorna $V^{\pi_\theta}$ em cada estado, o baseline exato de estado:

<!--en:5151054a-->
`exact_gradient` diferencia `d2l.policy_objective` da :numref:`sec_policygradient`, o mesmo sistema escrito com os arrays do framework, na tabela de preferências da sonda. Ela recebe a tabela de recompensas `r` como argumento, servindo também a uma recompensa modificada mais adiante:

<!--en:568cf6bb-->
O valor impresso $J(\theta) = 0.313$, frente ao máximo possível $\gamma^5 \approx 0.77$, é o valor da sonda na :numref:`sec_policygradient`. Seu gradiente exato serve de referência para todas as medições abaixo.

<!--en:81cb41df-->
### Centralização por Lote versus Escalonamento pela Variância

<!--en:4971e47a-->
Uma variante comum padroniza os valores de recompensa restante dentro de cada lote. Reúna todos os $\hat{G}_t^i$ do lote atual, calcule sua média $\bar{R}$ e seu desvio padrão $\sigma$, e utilize

<!--en:d9cb34ed-->
no lugar de $\hat{G}_t^i$, em que a constante $10^{-8}$ evita divisão por zero. Subtrair $\bar{R}$ funciona como um baseline: altera os pesos relativos das amostras e pode mudar a direção da estimativa. Como $\bar{R}$ provém do mesmo lote, ele depende fracamente das ações amostradas; a próxima subseção calcula o viés resultante para pesos por trajetória, e o exercício :exref:`ex_baselines-batch-centering` o faz para os pesos por passo usados aqui.

<!--en:cdc80d56-->
Dividir por $\sigma + 10^{-8}$ multiplica toda a estimativa do lote por um único número positivo; portanto, dentro de um lote, isso atua como um tamanho de passo que se adapta à dispersão das recompensas, e não como um baseline. Entre lotes, o fator é aleatório e correlacionado com o lote, de modo que a atualização esperada também se inclina; o exercício :exref:`ex_baselines-sigma-objective` analisa o efeito análogo de um $\sigma$ que varia entre prompts. No lago, $0\leq\hat{G}_t\leq1$ implica $\sigma\leq1/2$, logo, para um tamanho de passo fixo, a normalização dá passos pelo menos duas vezes maiores que a simples centralização; abaixo medimos cerca de três vezes. `standardize` implementa a :eqref:`eq_pg_normalized`:

<!--en:4e24b8a9-->
### O Baseline Leave-One-Out

<!--en:2aab77ce-->
A média do lote inclui a própria amostra da qual ela é subtraída. A centralização leave-one-out elimina essa autodependência atribuindo a cada trajetória a média das *outras* trajetórias como baseline,

<!--en:6c517835-->
As trajetórias são sorteadas independentemente, de modo que $b_i$ independe da trajetória $i$, e a identidade condicional de média zero aplica-se sem correção: o estimador é não viesado para qualquer tamanho de lote. Seus pesos são os da centralização por $\bar{R}$, reescalonados,

<!--en:ae166cad-->
portanto a centralização simples com pesos por trajetória multiplica a média do estimador por $(n-1)/n$, metade quando $n = 2$. Verificamos ambas as afirmações em um problema pequeno o bastante para enumerar: dois estados visitados em sequência, duas ações em cada um, recompensas vindas de uma tabela. `leave_one_out` calcula os pesos $R_i - b_i$ de um lote:

<!--en:122a056d-->
A célula seguinte calcula o gradiente exato `g` a partir das quatro trajetórias possíveis e a média exata de ambos os estimadores sobre todos os dezesseis lotes ordenados de tamanho dois:

<!--en:6f85c8c0-->
Ambas as identidades valem até a precisão de máquina. :citet:`Kool.Hoof.Welling.2019` propuseram o baseline leave-one-out para o REINFORCE com várias amostras por entrada e, sob o nome RLOO, ele é usado no pós-treinamento de modelos de linguagem :cite:`Ahmadian.Cremer.Galle.ea.2024`: amostre $n$ respostas para um prompt e pondere cada uma por sua recompensa menos a recompensa média das outras $n-1$.

<!--en:2adc7917-->
### O Grupo como Lote

<!--en:33ec5a6e-->
No lago, todo episódio começa na mesma célula, de modo que uma única média de lote serve a todos eles. A tarefa com verificador da :numref:`sec_mdp` é diferente: quatro prompts aritméticos, nove respostas candidatas compartilhadas e um verificador que paga um pela resposta correta; a política de referência acerta com probabilidade $0.062$, e nenhuma política pode ultrapassar $0.5$ porque dois prompts não têm candidata correta. Cada prompt é seu próprio estado inicial com sua própria taxa de acerto, portanto o baseline deve ser calculado por prompt. `verifier_step` da :numref:`sec_policygradient` amostra $K$ respostas para cada prompt e pondera o escore $\mathbf{e}_y - \pi(\cdot \mid x)$ de cada resposta $y$ por uma função das $K$ recompensas. As $K$ respostas a um mesmo prompt — o *grupo* — fornecem o baseline.

<!--en:248bd1dc-->
Com recompensas zero e um, a centralização pela média do grupo assume uma forma simples. Se $k$ das $K$ respostas estão corretas, a média do grupo é $k/K$, de modo que uma resposta correta recebe peso $1 - k/K$ e uma incorreta recebe $-k/K$. Sem o baseline, uma resposta incorreta tinha peso zero; agora ela é penalizada, e com tanto mais força quanto mais frequentemente a política já acerta naquele prompt. Dividir pelo desvio padrão do grupo $\sqrt{\hat p(1 - \hat p)}$, com $\hat p = k/K$, transforma os dois pesos em

<!--en:c8732a52-->
Com $K = 16$ e duas respostas corretas, cada resposta correta recebe cerca de $+2.65$ e cada incorreta cerca de $-0.38$: um acerto raro em um prompt difícil recebe um grande impulso. Um grupo no qual todas as respostas obtêm a mesma pontuação, todas erradas ou todas certas, não tem o que comparar e atribui peso zero a cada resposta; a :numref:`sec_exploration` contou com que frequência isso ocorre.

<!--en:ef73bc8a-->
O peso padronizado da resposta $j$ em seu grupo é

<!--en:146bad4f-->
em que $\bar{R}$ e $\sigma$ são a média e o desvio padrão das $K$ recompensas do grupo. Trata-se da forma por trajetória da :eqref:`eq_pg_normalized`, tendo o prompt como estado inicial e o grupo como lote: padroniza-se uma recompensa por resposta, e não uma recompensa restante por passo. Esse é o peso da Otimização de Política Relativa em Grupo (GRPO) :cite:`Shao.Wang.Zhu.ea.2024`, e `group_step` é `verifier_step` usando `standardize` como ponderação:

<!--en:cfff1b19-->
A média do grupo inclui a própria recompensa da resposta; logo, pelo cálculo leave-one-out, a atualização esperada centralizada pelo grupo vale $(K-1)/K$ vezes o gradiente. Verificamos isso de forma exata para grupos de dois, sem a divisão por $\sigma$. A célula calcula o escore de cada resposta (`Sv`), o gradiente exato do acerto em cada prompt como a soma de nove termos $\sum_y \pi(y \mid x)\, r(x, y)\, (\mathbf{e}_y - \pi(\cdot \mid x))$ (`gv`) e a média exata da atualização centralizada sobre todos os pares ordenados de respostas (`u`):

<!--en:f134a051-->
O quanto esse viés importa? Em $K=1$ o fator é zero: a média do grupo coincide com a própria recompensa da resposta, todo peso é zero e a política jamais se move, embora seu gradiente não seja nulo. Para $K \geq 2$, o fator apenas encolhe o passo. A varredura abaixo fixa o orçamento em $6{,}400$ respostas avaliadas por prompt, de modo que grupos menores realizam mais passos ($3{,}200$ em $K = 2$, $200$ em $K = 32$):

<!--en:617dbd61-->
Em $K=1$, a política permanece na pontuação de referência $0.062$, como previsto, e todo $K\geq2$ atinge o teto de $0.5$ dentro do mesmo orçamento, em cada uma das dez sementes testadas. O grupo fornece a comparação por prompt que, de outro modo, seria fornecida por uma tabela de valores aprendida. Dividir por $\sigma$ em cada prompt produz um efeito adicional que essa instância não exibe: altera quais prompts a atualização favorece (exercício :exref:`ex_baselines-sigma-objective`).

<!--en:b9ec0747-->
### O Divisor da Perda

<!--en:627987d4-->
A soma dupla na :eqref:`eq_rtg` percorre episódios e passos, e uma implementação precisa dividi-la por alguma quantidade. Dividir pelo número de episódios $n$ recupera aquela equação. Dividir pelo número total de passos reescalona cada lote pelo inverso do comprimento médio de seus episódios, que muda conforme a política melhora. Dividir cada episódio por seu próprio comprimento repondera os episódios e pode alterar a direção. Uma constante fixa altera apenas a escala. Calculamos as quatro opções em um mesmo lote de quatro episódios de comprimentos diferentes; `agg` soma os escores do lote `b` sob a política `pi` com `d2l.tabular_score` da :numref:`sec_policygradient`, cada um ponderado por sua recompensa restante multiplicada por um fator por passo `scale`:

<!--en:fe4b6958-->
Três dos quatro gradientes são paralelos, com magnitudes separadas por uma ordem de grandeza; a versão dividida pelo comprimento de cada episódio se inclina em relação às demais. O `policy_step` da :numref:`sec_imitation` divide pelo número total de passos, a terceira opção, de modo que o laço de treinamento abaixo reescalona seus pesos para recuperar a primeira. O treinamento de modelos de linguagem enfrenta a mesma escolha tendo respostas como episódios e tokens como passos: o GRPO divide cada resposta por seu próprio comprimento, o DAPO divide pelo número total de tokens :cite:`Yu.Zhang.Zhu.ea.2025` e o Dr. GRPO divide por uma constante, a única escolha que reescalona todos os lotes pelo mesmo fator :cite:`Liu.Chen.Li.ea.2025`.

<!--en:9a39e3c4-->
## Comparação entre Cinco Estimadores

<!--en:c9bad0fa-->
Temos agora cinco ponderações para o escore no passo $t$. Quais delas reduzem a variância, e em quanto? Respondemos primeiro em uma política fixa, na qual o gradiente exato é conhecido, e depois durante o treinamento.

<!--en:192ed29b-->
### Estimadores em uma Política Congelada

<!--en:c4f6a8b2-->
As cinco ponderações são:

<!--en:001b7aaf-->
1. **Retorno da trajetória** $R(\tau)$, o estimador REINFORCE não viesado exibido no início desta seção.

<!--en:9e6eb192-->
2. **Recompensa restante** $\hat{G}_t$ como na :eqref:`eq_rtg`, com o fator $\gamma^t$ descartado.

<!--en:08296160-->
3. Recompensa restante **centralizada** $\hat{G}_t - \bar{R}$, em que $\bar{R}$ é a média sobre os passos do lote.

<!--en:f8ae4c0d-->
4. Recompensa restante **normalizada** da :eqref:`eq_pg_normalized`.

<!--en:f77174ec-->
5. **Baseline de valor** $\hat{G}_t - V(s_t)$: na política fixa, o $V^{\pi_\theta}$ exato obtido pela solução do sistema linear, à qual temos acesso aqui; no treinamento, a tabela aprendida $\hat{V}$ da :eqref:`eq_value_baseline`.

<!--en:fd2fd487-->
Uma sexta linha, **causal**, pondera o escore no passo $t$ por $\gamma^t \hat{G}_t$, o estimador não viesado do argumento de causalidade; ela separa o descarte das recompensas passadas do descarte de $\gamma^t$.

<!--en:e2aef09a-->
Mantendo a sonda fixa, sorteamos $2{,}000$ lotes de quatro episódios e calculamos cada estimador em todos eles. `estimate` soma os escores ponderados de um lote com `d2l.tabular_score` e divide pelo número de episódios, como na :eqref:`eq_rtg`; `discounted` multiplica cada recompensa restante por $\gamma^t$, contando $t$ a partir do início de seu episódio; `weightings` mapeia cada nome para uma função do lote, de sua recompensa restante e de uma tabela de valores (`per_step` repete o retorno de cada episódio ao longo de seus passos). `stats` calcula as três colunas impressas. `|mean|/|grad J|` e `cos` fornecem a escala e a direção da média do estimador: o comprimento da média dos sorteios em relação a $\nabla_\theta J$ e o cosseno entre eles. A coluna `noise` é a variância relativa, o traço da covariância dos sorteios dividido pelo quadrado do comprimento de sua própria média. Ela é medida em relação à própria média de cada estimador porque pesos normalizados são pesos centralizados divididos por $\sigma$, e um estimador reescalonado não deve ser penalizado por sua escala.

<!--en:0b15246c-->
O lago possui uma única recompensa, no objetivo, de modo que não há recompensas passadas para descartar. Para ver a causalidade em ação, a célula repete a medição com um custo de $0.1$ para cada movimento a partir de uma célula ativa. Todo passo registrado é um movimento desse tipo, portanto subtrair $0.1$ de cada recompensa de um lote produz os mesmos episódios sob a nova recompensa; `costly` é o MDP com o mesmo kernel de transição e a recompensa com custo, que fornece o gradiente exato e $V^\pi$:

<!--en:bfb65ef8-->
No lago, as linhas de retorno e causal coincidem sorteio por sorteio: com uma única recompensa ao final de um episódio bem-sucedido, $\gamma^t \hat{G}_t = \gamma^{T-1}$ é o próprio retorno em cada passo. A recompensa restante difere delas apenas pelo fator $\gamma^t$ descartado, apresentando média cerca de $1.4$ vez mais longa e cosseno ligeiramente menor. Um estimador não viesado avaliado na média de $2{,}000$ sorteios tem cosseno próximo de $0.997$, de modo que essa coluna revela essa inclinação e pouco mais. A coluna de ruído exibe a ordenação que se mantém ao repetir os sorteios com outras sementes: o baseline de valor é o mais silencioso, centralizado e normalizado vêm em seguida e coincidem entre si, e retorno e recompensa restante são os mais ruidosos. A centralização remove cerca de 40% do ruído da recompensa restante, e o baseline de valor remove cerca de metade. A centralização também encurta a média para cerca de 0.8 da média da recompensa restante, próximo do fator $(n-1)/n = 3/4$ da centralização por trajetória. Dividir por $\sigma$ alonga a média em cerca de três vezes e deixa o ruído exatamente onde a centralização o colocou, como deve fazer um ajuste de tamanho de passo.

<!--en:9ce86b21-->
Com o custo por movimento, descartar as recompensas passadas reduz o ruído do retorno em cerca de três vezes neste caso. Isso não ocorre necessariamente sempre. Os termos descartados têm média zero, mas estão correlacionados com o restante, e $\textrm{Var}(X+Y) = \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y)$ pode ser menor que $\textrm{Var}(X)$: com um custo de $0.01$ por movimento, descartá-los eleva o ruído em cerca de um sexto (exercício :exref:`ex_baselines-reward-to-go-taken-apart`). A ordenação das demais linhas também pertence especificamente a essa política; na política uniforme, a centralização não ajuda (exercício :exref:`ex_baselines-variance-ordering`).

<!--en:6359d511-->
### Tamanho de Passo e Variância no Treinamento

<!--en:be00a4c2-->
O treinamento compõe muitos passos, e o tamanho de passo entra em jogo. As variantes abaixo usam as mesmas sementes e diferem apenas no peso passado para `policy_step`. Elas atualizam via o SGD simples com tamanho de passo $\eta$, pois o Adam reescalona cada coordenada e desfaria parcialmente as diferenças de escala em estudo. Toda execução atualiza $\hat{V}$ pela :eqref:`eq_value_baseline`, embora apenas a variante com baseline de valor o utilize. `entropy` calcula a média da entropia $-\sum_a \pi(a \mid s) \log \pi(a \mid s)$, em nats, sobre os estados de um lote, de modo que cada estado pesa na proporção da frequência com que o agente o visita:

<!--en:91564d7a-->
`train` implementa o REINFORCE via o SGD simples com uma das opções de `weightings` e um tamanho de passo `eta`. Seus demais argumentos são o ambiente e as configurações fixadas no início da seção. `policy_step` tira a média sobre os $N$ passos de um lote, enquanto a tabela congelada tirou a média sobre seus $n$ episódios; multiplicar cada peso por $N/n$ converte a primeira média na segunda, fazendo cada variante executar exatamente o estimador medido na tabela. Sem esse fator, o passo efetivo seria $\eta\, n/N$, que cresce conforme os episódios encurtam. Recebendo o MDP em `exact`, `train` substitui a tabela aprendida pelo $V^{\pi_\theta}$ exato da política prestes a ser atualizada, resolvido novamente antes de cada atualização tal como na política congelada; chamamos essa variante de *baseline exato*. Cada atualização registra a taxa de acerto do lote, o comprimento do passo nos parâmetros e a entropia ao longo do lote.

<!--en:a86b3202-->
`table` copia a tabela de preferências da política, `d2l.plain_sgd` (:numref:`sec_utils`) substitui o otimizador Adam da política pelo SGD simples, e `d2l.run_seeds` (:numref:`sec_utils`) chama `train` uma vez por semente e empilha os resultados:

<!--en:de5ef1c3-->
`train` executa todas as sementes de uma só vez. Cada semente mantém seu próprio gerador aleatório, ambiente e tabela de valores, e os rollouts percorrem um laço sobre as sementes, pois o ambiente avança um estado por vez em Python. A atualização é um único cálculo em JAX: `sgd_step` aplica `policy_step` via o SGD simples em uma tabela de preferências, e `jax.vmap` mapeia essa função sobre o eixo inicial das sementes, de modo que uma única chamada compilada atualiza todas as tabelas. Cada semente sorteia os mesmos números aleatórios que sortearia isoladamente:

<!--en:e3b70bbe-->
Com essas funções auxiliares prontas, `train` executa o laço REINFORCE com o SGD simples por `num_updates` lotes, escalonando cada peso por passo vindo de `weighting(batch, G, V)` por `len(batch) / batch_episodes`, atualizando a tabela de valores `V` via a :eqref:`eq_value_baseline` (ou resolvendo $V^\pi$ exatamente quando `exact` é fornecido) e registrando o retorno médio, a norma do passo de parâmetros e a entropia da política:

<!--en:e477fe1e-->
As ponderações têm escalas diferentes, de modo que um mesmo $\eta$ lhes confere passos de comprimentos diferentes, e o comprimento do passo por si só altera a velocidade de aprendizado de uma execução. Igualar o comprimento médio do passo não elimina esse efeito. O comprimento de um passo inclui seu ruído, e os passos de uma variante com baseline encolhem assim que sua política passa a acertar, enquanto uma variante sem baseline continua empurrando para cima as ações que já toma; variantes igualadas na média continuam, portanto, dando passos de comprimentos distintos enquanto aprendem. O teste limpo mantém fixa, em vez disso, a atualização esperada. O valor exato $V^{\pi_\theta}$ está fixado antes do sorteio do lote, assim como o $\hat{V}$ aprendido, que foi ajustado apenas em lotes anteriores. Pela identidade condicional, a recompensa restante, o baseline de valor e o baseline exato possuem, portanto, a mesma atualização esperada em todo $\theta$, e sob um único $\eta$ diferem apenas em seu ruído. Executamos todas as seis variantes em $\eta = 2$ (`shared`) e essas três novamente em $\eta = 16$ sobre `num_seeds_large` sementes (`large`). `setup` reúne as configurações compartilhadas por todas as execuções, e as execuções de cada variante são empilhadas em um array de forma (sementes, atualizações, 3):

<!--en:c789bd0c-->
A taxa de acerto das três variantes de mesma média em $\eta = 16$, suavizada em uma janela de dez atualizações, com cada faixa cobrindo o intervalo interquartil das sementes ao redor de sua mediana:

<!--en:165ba123-->
`to90` encontra a primeira atualização na qual a taxa de acerto nas últimas dez atualizações atinge 90%; a tolerância absorve o arredondamento de nove em dez. A célula imprime, para ambos os tamanhos de passo, a mediana entre as sementes junto com a semente mais rápida e a mais lenta, o número de execuções que nunca atingem 90% dentro das 150 atualizações e o comprimento médio do passo nas atualizações anteriores ao momento em que a execução atinge 90%:

<!--en:06a92d0c-->
No tamanho de passo compartilhado, a ordenação reflete um efeito de tamanho de passo. A normalização precisa do menor número de atualizações, cerca de 30 contra 50 a 70, mas antes de atingir 90% seus passos são cerca de três vezes mais longos que os da centralização e mais de uma vez e meia os da recompensa restante. A centralização é aproximadamente tão rápida quanto o retorno simples e mais lenta que a recompensa restante — o peso que ela centraliza — porque encolhe o passo. As três variantes de mesma média são indistinguíveis nesse tamanho de passo: cada uma precisa de cerca de 50 atualizações.

<!--en:3c7d0e5d-->
Em $\eta = 16$, elas se separam. Todas as três aprendem mais rápido que em $\eta = 2$, mas o baseline exato ganha mais: sua mediana cai de 50 para cerca de 20 atualizações, e a da recompensa restante cai de 51 para cerca de 35. A diferença maior aparece nas falhas. Cerca de uma em cada sete execuções de recompensa restante nunca atinge 90%, contra nenhuma das execuções com baseline exato. Quase todas essas execuções estagnaram: passos longos em direções ruidosas tornaram a política quase determinística em um caminho que fica em ciclo até o limite de tempo ou termina em um buraco, todos os episódios seguintes retornam zero, todos os pesos são zero e a política nunca mais se move. A tabela aprendida fica entre os dois casos (mediana de 26 atualizações, e uma execução em vinte nunca atinge 90%), porque nesse tamanho de passo a política muda mais rápido do que $\hat{V}$ consegue acompanhar. A coluna de passo mostra que o ganho não vem de um passo mais longo: antes de atingir 90%, o baseline exato avança no máximo cerca de um sexto a mais por atualização do que a recompensa restante. Menor variância não torna um passo pequeno melhor, já que muitos passos pequenos cancelam o ruído na média; ela torna utilizável um passo maior (exercício :exref:`ex_baselines-step-size-confound-quantified`).

<!--en:01cfce7b-->
Em $\eta = 2$, a semente mais lenta de cada variante precisa de duas a seis vezes mais atualizações que a mais rápida e, em $\eta = 16$, as execuções sem o baseline exato se espalham ainda mais. Vinte sementes podem, portanto, inverter a ordem de medianas próximas entre si. Em um experimento separado com 200 sementes por variante, sorteando vinte delas ao acaso, as medianas da recompensa restante e do baseline exato em $\eta = 2$ diferem em mais de seis atualizações cerca de uma vez em sete, ao passo que em $\eta = 16$ o baseline exato tem a menor mediana em cerca de 49 sorteios de 50, embora uma única semente de recompensa restante que mude de rumo possa deslocar a mediana de vinte em mais de quinze atualizações. Por isso, as variantes em $\eta = 16$ executam 100 sementes. Reportamos medianas e intervalos, e verificamos qualquer afirmação em mais sementes antes de confiar nela :cite:`Henderson.Islam.Bachman.ea.2018,Agarwal.Schwarzer.Castro.ea.2021`.

<!--en:0c01badf-->
Quão determinística a política se torna ao longo dos estados que o agente visita?

<!--en:9674362e-->
Em $\eta = 16$, a mediana de ambas as variantes cai de $\ln 4 \approx 1.39$ nats da política uniforme para menos de $0.1$ nat ao longo do lote já nas primeiras 20 a 40 atualizações, em geral mais cedo na recompensa restante. Uma execução estagnada é tão determinística quanto uma bem-sucedida, próxima de zero nat no caminho que repete. Uma média sobre todos os dezesseis estados permaneceria acima de $0.4$ nat, pois os quatro buracos e o objetivo nunca têm ações tomadas e conservam $\ln 4$.

<!--en:724f49a6-->
Podemos agora dizer quais pesos podem ser usados, quanta variância cada um remove e como distinguir um estimador melhor de um passo mais longo. Todos os estimadores aqui indexaram uma tabela: dezesseis linhas de preferências e dezesseis elementos de $\hat{V}$. Um carrinho sobre um trilho é descrito por quatro números reais e nunca visita o mesmo estado duas vezes; a :numref:`sec_deeprl` substitui ambas as tabelas por redes.

<!--en:30ac03ff-->
## Resumo

<!--en:ca4c1c48-->
O escore da própria ação de uma política tem média zero, assim como seu produto com qualquer quantidade fixada antes da ação. Isso nos permite descartar recompensas anteriores e subtrair um baseline sem alterar o gradiente esperado. Um baseline é uma variável de controle; o valor de estado $V^\pi$, que transforma o peso em uma vantagem amostrada, removeu cerca de metade do ruído na política que medimos. Centralizar o retorno de cada trajetória pela média do lote ou do grupo multiplica o gradiente esperado por $(n-1)/n$, viés que o leave-one-out elimina; centralizar passo a passo encolhe-o por um fator diferente. Dividir pela dispersão altera o tamanho de passo e, com recompensas binárias, o peso normalizado por grupo do GRPO penaliza falhas; um grupo de tamanho um não consegue aprender. Um tamanho de passo compartilhado favorece a ponderação que dá os passos mais longos. Comparados em um mesmo tamanho de passo e com a mesma média, o baseline exato de valor e a recompensa restante aprendem na mesma velocidade com passo pequeno, enquanto com passo grande o baseline aprende mais rápido e não estagna.

<!--en:2294243a-->
## Exercícios

<!--en:112c73aa-->
1. **Baselines admissíveis.** A identidade condicional de média zero permite subtrair de $\hat{G}_t$ qualquer quantidade que já esteja determinada quando o agente se encontra em $s_t$. Para cada candidato abaixo, decida se subtraí-lo na :eqref:`eq_pg_baseline` mantém o gradiente esperado inalterado e justifique a resposta com base nessa condição:
    1. o índice de tempo $t$;
    1. a soma $r_0 + \cdots + r_{t-1}$ das recompensas coletadas antes do passo $t$;
    1. o número $T - t$ de passos restantes no episódio;
    1. uma função do próximo estado $s_{t+1}$;
    1. uma estimativa de valor de ação $\hat{Q}(s_t, a_t)$.

   Para o último candidato com $\hat{Q} = Q^{\pi_\theta}$, calcule a contribuição esperada do passo $t$ após a subtração. O que o resultado diz sobre baselines que dependem da ação?
   :exlabel:`ex_baselines-admissible`

<!--en:c1989873-->
1. **Baseline constante ótimo.** Fixe um estado $s$, escreva $\boldsymbol{\psi} = \nabla_\theta \log \pi_\theta(a \mid s)$ para o escore da ação amostrada e considere o estimador de passo único $(\hat{G} - b)\, \boldsymbol{\psi}$ com uma constante $b$. Sua média não depende de $b$, de modo que medimos seu ruído pelo traço de sua covariância,

   $$\mathbb{E}\big[\|(\hat{G} - b)\, \boldsymbol{\psi}\|^2\big] - \big\|\mathbb{E}[\hat{G}\, \boldsymbol{\psi}]\big\|^2.$$

    1. Minimize o traço em relação a $b$ e mostre que o minimizador é

       $$b^* = \frac{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\, \hat{G}\big]}{\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]}.$$

       Mostre que qualquer outro $b$ acrescenta exatamente $\mathbb{E}\big[\|\boldsymbol{\psi}\|^2\big]\, (b - b^*)^2$ ao traço e que $b^*$ coincide com o coeficiente $c^*$ da :eqref:`eq_control_variate` para $X = \hat{G}\, \boldsymbol{\psi}$ e $Y = \boldsymbol{\psi}$, substituindo produtos escalares por produtos internos.
    1. No problema de um passo da :numref:`fig_rl_variance_reduction`, a ação é $a \sim \mathcal{N}(\mu, 1)$ em $\mu = 0$, de modo que o escore em relação a $\mu$ é $a$. Calcule $b^*$ para $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ e confirme o valor $b^* = 1.18$. O produto da densidade normal padrão por $e^{-(a-2)^2/2}$ é proporcional a outra densidade normal. Por que $b^*$ supera $\mathbb{E}[R] = 0.92$?
   :exlabel:`ex_baselines-optimal-constant-baseline`

<!--en:3da7fceb-->
1. [code] **Viés da centralização por lote.** ● A :numref:`subsec_leave_one_out` obtém o fator $(n-1)/n$ pelo qual a centralização por lote em nível de trajetória encolhe o gradiente esperado a partir da identidade leave-one-out $R_i - b_i = \frac{n}{n-1}(R_i - \bar{R})$. Esse argumento vale apenas para pesos por trajetória.
    1. Deduza o fator diretamente, sem o baseline leave-one-out. Escreva a estimativa centralizada como $\frac{1}{n}\sum_{i=1}^n \big(R(\tau_i) - \bar{R}\big)\, \mathbf{S}_i$, em que $\mathbf{S}_i$ é o escore somado da trajetória $i$ e $\bar{R}$ é o retorno médio do lote, expanda $\mathbb{E}[\bar{R}\, \mathbf{S}_i]$ em seus $n$ termos e use a independência entre as trajetórias. Quais termos têm esperança não nula?
    1. A variante centralizada de `train` subtrai, em vez disso, a média de todos os valores de recompensa restante no lote, passo a passo. Estenda a enumeração para essa ponderação. Cada trajetória do problema de dois estados tem $\hat{G}_0 = r_0 + r_1$ e $\hat{G}_1 = r_1$, já que a enumeração não usa desconto, e a linha $s$ de `S[i]` é o escore do passo dado no estado $s$. Calcule a estimativa esperada para $n \in \{2, 4, 8\}$ e compare-a com `g` pela razão entre as normas e pelo cosseno.
    1. Explique a comparação. Para cada um dos dois passos, quais valores de recompensa restante dentro da média do lote têm produto esperado não nulo com o escore daquele passo?
   :exlabel:`ex_baselines-batch-centering`

<!--en:9f9c3ceb-->
1. **O objetivo normalizado por $\sigma$.** ● O GRPO divide as recompensas centralizadas de cada grupo por seu desvio padrão $\sigma$, escolha analisada por :citet:`Liu.Chen.Li.ea.2025`. Considere um prompt $x$ com recompensa binária, $r = 1$ para uma resposta correta e $r = 0$ caso contrário, no qual a política atual acerta com probabilidade $p_x$. Tome o grupo grande o bastante para que $\bar{R}$ e $\sigma$ coincidam com seus valores populacionais $p_x$ e $\sqrt{p_x (1 - p_x)}$.
    1. Calcule $\sigma$ para $p_x = 0.5$ e para $p_x = 0.9$. Por qual fator a divisão amplifica a atualização do segundo prompt em relação ao primeiro?
    1. Seja $y$ a resposta amostrada. Mostre que

       $$\mathbb{E}\big[(r - p_x)\, \nabla_\theta \log \pi_\theta(y \mid x)\big] = \nabla_\theta\, p_x.$$

       Conclua que a atualização normalizada por $\sigma$ sobe o gradiente de $\sum_x h(p_x)$ para uma função $h$ com $h'(p) = 1/\sqrt{p(1-p)}$, e encontre $h$.
    1. Compare $h$ com o objetivo $\sum_x p_x$ da atualização não normalizada. Quais prompts ganham peso em relação a ela? Essa é a ponderação desejada na prática quando a maioria dos prompts de um conjunto de treinamento é quase sempre resolvida ou quase nunca resolvida?
    1. Com um grupo finito de $K$ respostas, um prompt não contribui gradiente algum quando todas as $K$ recompensas coincidem. Calcule a probabilidade desse evento para $p_x = 0.9$ e $K = 8$, e explique como isso limita a amplificação de prompts com $\sigma$ pequeno.
   :exlabel:`ex_baselines-sigma-objective`

<!--en:078414eb-->
1. [code] **Ordenação de variância entre políticas.** ● A comparação em política congelada da :numref:`subsec_five_estimators` examina uma única política, `probe` após dezesseis atualizações, na qual $J(\theta) = 0.313$. Repita-a nas políticas alcançadas após $k \in \{0, 8, 32, 64\}$ atualizações da sonda: altere o número de iterações do laço que treina `probe` e recalcule `theta_probe`, `pi_np`, `g_exact` e `V_pi` antes de sortear os $2{,}000$ lotes.
    1. Tabule o ruído dos cinco estimadores em função de $k$. A ordenação encontrada após dezesseis atualizações se mantém em todas as políticas? Em qual política a centralização deixa de ajudar, e por quê?
    1. Como os dois estimadores sem baseline se comportam conforme $J(\theta)$ se aproxima de seu máximo $\gamma^5 \approx 0.77$, e por quê?
    1. Em $k = 0$, conte quantos lotes não contêm nenhum sucesso e explique o que um lote assim contribui para cada um dos cinco estimadores.
   :exlabel:`ex_baselines-variance-ordering`

<!--en:c3fb6458-->
1. [code] **O fator de confusão do tamanho de passo.** ● No tamanho de passo compartilhado, a variante normalizada de `train` atingiu 90% de acerto no menor número de atualizações, mas também deu os passos mais longos. Em um lote com $\sigma > 0$, os pesos normalizados da :eqref:`eq_pg_normalized` produzem exatamente a atualização do SGD dos pesos centralizados com tamanho de passo $\eta / (\sigma + 10^{-8})$.
    1. Registre $\sigma$ por lote na variante normalizada e trace a mediana entre as sementes de $1/(\sigma + 10^{-8})$ em função do índice de atualização, ignorando lotes sem nenhum sucesso. Como esse multiplicador do tamanho de passo evolui à medida que a política melhora? O que isso implica para uma tentativa de equalizar as duas variantes executando a variante normalizada em $\eta$ dividido pela média ao longo da execução de $1/(\sigma + 10^{-8})$?
    1. Repita a comparação entre recompensa restante, baseline de valor e baseline exato para $\eta \in \{4, 8, 32\}$ e trace para cada variante, em função de $\eta$, o número mediano de atualizações até 90% e a fração de execuções que nunca chegam lá. Qual tamanho de passo é melhor para cada variante? Explique por que o melhor tamanho de passo cresce conforme o ruído do estimador diminui.
    1. Igualar os comprimentos de passo, por outro lado, atribui um $\eta$ menor a uma variante mais ruidosa. Escolha para cada uma das cinco variantes de `shared` um tamanho de passo no qual o comprimento médio do passo nas primeiras 40 atualizações seja cerca de $0.6$, e registre separadamente o comprimento médio do passo antes e depois de cada execução atingir 90%. Quais variantes dão passos mais longos enquanto aprendem, e por que uma comparação com comprimentos médios de passo igualados ainda mistura variância com tamanho de passo?
   :exlabel:`ex_baselines-step-size-confound-quantified`

<!--en:6bc444ef-->
1. [code] **Baseline ótimo de estado.** ●● O exercício :exref:`ex_baselines-optimal-constant-baseline` deduziu o baseline constante de variância ótima em um único estado. Aplicado estado por estado, ele fornece a função de baseline ótimo de :citet:`Greensmith.Bartlett.Baxter.2004`, que minimiza a variância do termo de um único passo. Este problema explicita essa função para a política softmax tabular e investiga quando ela também é ótima para a estimativa episódica `estimate`.
    1. Mostre a partir do escore do softmax que

       $$\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2 = 1 - 2\pi_\theta(a \mid s) + \sum_{a'} \pi_\theta(a' \mid s)^2.$$

       Use $\mathbb{E}[\hat{G}_t \mid s_t = s, a_t = a] = Q^{\pi_\theta}(s, a)$ para escrever o baseline ótimo $b^*(s)$ em termos de $\pi_\theta(\cdot \mid s)$ e $Q^{\pi_\theta}(s, \cdot)$.
    1. A estimativa de um episódio soma os escores ponderados de todos os seus passos. Mostre que, na parametrização tabular, os escores de dois passos em estados diferentes são ortogonais, de modo que a norma quadrática da estimativa se decompõe em um termo por passo mais termos cruzados entre visitas ao mesmo estado. Sob qual condição sobre os episódios $b^*(s)$ minimiza exatamente o traço da covariância de `estimate`? O FrozenLake a satisfaz?
    1. Calcule $b^*(s)$ em `probe`, com $Q^{\pi_\theta}$ dado por `mdp.backup(V_pi)`, e adicione a ponderação `G - b_star[b.obs]` a `weightings` na :numref:`subsec_five_estimators` como `lambda b, G, V: G - b_star[b.obs]`. Compare seu ruído com o do baseline exato, em `probe` e na política após 64 atualizações da sonda.
    1. Em quais estados $b^*(s)$ mais difere de $V^{\pi_\theta}(s)$? Explique usando os pesos $\|\nabla_\theta \log \pi_\theta(a \mid s)\|^2$ por que um estado quase determinístico puxa $b^*(s)$ em direção aos valores das ações raramente escolhidas, e relacione a diferença entre os dois baselines ao excesso de variância encontrado no item (a) do problema :exref:`ex_baselines-optimal-constant-baseline`.
   :exlabel:`ex_baselines-optimal-state-baseline`

<!--en:ad2110f7-->
1. [code] **Recompensa restante, dissecada.** ● O peso de recompensa restante da :eqref:`eq_rtg` faz duas alterações no retorno da trajetória: descarta as recompensas coletadas antes de cada ação, o que a identidade condicional autoriza, e descarta o fator $\gamma^t$, o que ela não autoriza.
    1. Seja $\rho(s) = \mathbb{E}\big[\sum_t \mathbf{1}(s_t = s)\big]$ o número esperado de visitas a $s$ em um episódio. Como no item (a) do problema :exref:`ex_policy-gradient-discount-that-implementations-drop`, a média da :eqref:`eq_rtg` é $\sum_s \rho(s) \sum_a \nabla_\theta \pi_\theta(a \mid s)\,
       Q^{\pi_\theta}(s, a)$, ao passo que o gradiente de política pondera os estados por $\sum_t \gamma^t \Pr(s_t = s)$. Para qual valor de $\gamma$ as duas expressões coincidem?
    1. Em `probe`, calcule $\rho$ resolvendo $\rho = \mathbf{e}_{s_0} + P_\pi^\top \rho$ sobre as onze células que não são buracos nem objetivo, obtenha $Q^{\pi_\theta}$ de `mdp.backup(V_pi)` e avalie exatamente a média da :eqref:`eq_rtg`. Compare seu cosseno com `g_exact` e seu comprimento relativo a `g_exact` com a linha de recompensa restante da tabela em política congelada.
    1. Descartar as recompensas anteriores remove um termo $Y$ de média zero de uma estimativa $X + Y$. Mostre que $\textrm{Var}(X) < \textrm{Var}(X + Y)$ exatamente quando $\textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y) > 0$. Repita a comparação das linhas de retorno e causal com um custo de $0.01$ por movimento em vez de $0.1$, e também na política alcançada após 64 atualizações da sonda. A causalidade sempre reduz o ruído? Explique cada caso pelo sinal da covariância entre as recompensas passadas e a recompensa restante.
   :exlabel:`ex_baselines-reward-to-go-taken-apart`

<!--en:ebf297c4-->
[Discussões](https://d2l.discourse.group/t/36799)

<!--en:dffe2f88-->
Baselines e Redução de Variância<br>**identidade do escore de média zero · recompensa restante · baselines como variáveis de controle · vantagem e V aprendido · RLOO e normalização em grupo GRPO**

<!--en:533ae521-->
::: {.slide title="Por Que Ponderar pelo Retorno Bruto É Ruidoso Demais"}

<!--en:b0445376-->
[Motivação e Modelo Mental]{.kicker}

<!--en:745d5632-->
- **Pesos tudo-ou-nada:** retornos não negativos $R(\tau) \in \{0, \gamma^{T-1}\}$ empurram *para cima* voltas inúteis dentro de episódios vencedores, enquanto passos fatais rumo a buracos recebem peso $0$ e nunca são empurrados *para baixo*.

<!--en:e4bc493e-->
- **Solução por variável de controle:** subtrair $b(s_t)$ empurra ações acima da média para cima e ações abaixo da média para baixo sem alterar $\mathbb{E}[\hat{u}]$.

<!--en:97f9f7a7-->
::: {.slide title="O Lema do Escore de Média Zero e a Identidade de Prefixo"}

<!--en:389cf276-->
[Por Que Subtrair um Baseline É Não Viesado]{.kicker}

<!--en:d9be8a31-->
- **Identidade condicional de prefixo:** para qualquer quantidade $c(s_{0:t}, a_{0:t-1})$ determinada antes de $a_t$ ser amostrada, $\mathbb{E}[c\,\nabla_\theta \log \pi_\theta(a_t \mid s_t)] = \mathbf{0}$.

<!--en:5cff622d-->
- **Regra de admissibilidade:** qualquer quantidade do prefixo pode ser subtraída sem viés; qualquer termo que dependa de $a_t$ ou de $s_{t+1}$ enviesa a esperança.

<!--en:b704994c-->
::: {.slide title="Causalidade e Recompensa Restante"}

<!--en:644fd8f5-->
[Descartando Recompensas Passadas por Varredura Reversa]{.kicker}

<!--en:23971d1c-->
Descartar o prefixo $\sum_{t'<t} \gamma^{t'} r_{t'}$ de $R(\tau)$ (produto esperado nulo com o escore do passo $t$) preserva apenas a **recompensa restante**:

<!--en:238141df-->
- **Convenção prática vs. $\gamma^t\hat{G}_t$ exato:** a maioria das implementações pondera o passo $t$ por $\hat{G}_t$ em vez de $\gamma^t\hat{G}_t$ (atribuindo o mesmo peso a visitas tardias e iniciais, inclinando a média em $\approx 8^\circ$ em nossa sonda congelada).

<!--en:d58103e5-->
::: {.slide title="Baselines como Variáveis Estatísticas de Controle"}

<!--en:9dcf8809-->
[Minimizando a Variância do Estimador]{.kicker}

<!--en:ee75705f-->
Na estimação de Monte Carlo de $\mathbb{E}[X]$, subtrair uma variável correlacionada de média zero $c\,(Y - \mathbb{E}[Y])$ mantém a média inalterada enquanto reduz a variância segundo uma parábola em $c$:

<!--en:0ded1da5-->
- **Coeficiente ótimo $c^* = \textrm{Cov}(X, Y)/\textrm{Var}(Y)$:** reduz a variância para $(1 - \textrm{corr}^2)\,\textrm{Var}(X)$ (redução de $5\times$ quando $\textrm{corr} = 0.9$).

<!--en:88f8c300-->
- **Especialização ao gradiente de política:** definir $X = \hat{G}_t\nabla_\theta \log \pi_\theta(a_t \mid s_t)$ e $Y = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ (em que $\mathbb{E}[Y \mid s_t] = \mathbf{0}$) fornece o estimador com baseline dependente do estado:
  $$\hat{u} = \frac{1}{n}\sum_{i=1}^n \sum_{t=0}^{T_i-1} \big(\hat{G}_t^i - b(s_t^i)\big)\,\nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i)$$

<!--en:67492c16-->
::: {.slide title="Visualizando a Redução de Variância em uma Tarefa de 1 Passo"}

<!--en:4e7c7a19-->
[Causalidade e a Parábola da Variância]{.kicker}

<!--en:675ba320-->
No problema gaussiano de 1 passo $a \sim \mathcal{N}(\mu, 1)$ em $\mu = 0$ com recompensa $R(a) = 0.4 + 2e^{-(a-2)^2/2}$ ($\mathbb{E}[R] = 0.92$, gradiente exato $0.52$), subtrair um baseline constante $b$ encolhe drasticamente a dispersão do estimador:

<!--en:22c29961-->
- **Redução de variância superior a $4\times$:** o estimador bruto $R(a)\,a$ tem desvio padrão $1.34$; subtrair a recompensa média $b = 0.92$ reduz a dispersão pela metade, para $0.69$, e o ótimo ponderado pelo escore $b^* = \mathbb{E}[R(a)a^2]/\mathbb{E}[a^2] = 1.18$ preserva apenas $23\%$ da variância original.

<!--en:deb2152a-->
::: {.slide title="Valores de Estado e a Função Vantagem"}

<!--en:766c7fa8-->
[Aprendendo um Baseline Dependente do Estado]{.kicker}

<!--en:0d30e2f8-->
- **Vantagem amostrada $\hat{G}_t - V^{\pi_\theta}(s_t)$:** subtrair $V^{\pi_\theta}(s_t)$ centraliza cada estado em torno de zero — empurrando ações com $Q^\pi(s_t, a_t) > V^\pi(s_t)$ para cima e ações piores para baixo.

<!--en:2269b0a4-->
- **Baseline online em tabela de valores:** mantenha $\hat{V}(s)$ atualizado após cada lote via $\hat{V}(s_t) \leftarrow \hat{V}(s_t) + \eta_V(\hat{G}_t - \hat{V}(s_t))$.

<!--en:be258995-->
::: {.slide title="Centralização por Lote vs. Escalonamento pelo Desvio Padrão"}

<!--en:4ce1d0b2-->
[Separando Subtração de Baseline de Reescalonamento do Passo]{.kicker}

<!--en:6b61fcc6-->
Na prática, costuma-se padronizar todos os pesos de recompensa restante dentro de cada lote via $\tilde{G}_t^i = (\hat{G}_t^i - \bar{R})/(\sigma + 10^{-8})$:

<!--en:8c5d4127-->
- **Subtrair $\bar{R}$ é um baseline:** desloca os pesos relativos para que trajetórias abaixo da média recebam pesos negativos (com um pequeno fator de encolhimento $(n-1)/n$ pela autoinclusão).

<!--en:722de56f-->
- **Dividir por $\sigma$ é um multiplicador adaptativo de tamanho de passo:** multiplica todo o gradiente do lote por $1/\sigma$; no FrozenLake, onde $\hat{G}_t \in [0, 1]$, tem-se $\sigma \leq 0.5$, de modo que dividir por $\sigma$ amplia os passos do SGD em $\approx 3\times$.

<!--en:806f5f6d-->
::: {.slide title="Leave-One-Out (RLOO) Elimina o Viés da Centralização"}

<!--en:a3d299be-->
[Centralização por Lote Exata e Não Viesada]{.kicker}

<!--en:0b38c952-->
Como a média do lote $\bar{R} = \frac{1}{n}\sum_{j=1}^n R_j$ inclui o próprio retorno $R_i$ da trajetória $i$, a centralização simples encolhe o gradiente esperado por $(n-1)/n$; o **Leave-One-Out (RLOO)** (Kool et al., 2019; Ahmadian et al., 2024) usa a média das *outras* $n-1$ trajetórias:

<!--en:b629872c-->
- **Ausência exata de viés para qualquer $n \geq 2$:** como trajetórias independentes $j \neq i$ não dependem das ações de $\tau_i$, vale exatamente $\mathbb{E}[b_i \nabla_\theta \log P(\tau_i; \theta)] = \mathbf{0}$.

<!--en:c95604af-->
::: {.slide title="Otimização de Política Relativa em Grupo (GRPO)"}

<!--en:9ac9a8b7-->
[Baselines sem Crítico para Modelos de Linguagem]{.kicker}

<!--en:ad635d2f-->
No pós-treinamento de LLMs, cada prompt $x$ tem sua própria dificuldade $p_x$; por isso, o **GRPO** (Shao et al., 2024) amostra um grupo de $K$ respostas ao prompt $x$ e usa a própria média e dispersão do grupo como baseline:

<!--en:d1035abb-->
- **Por que $K = 1$ nunca aprende e $K \geq 2$ atinge o teto:** em $K = 1$, tem-se identicamente $r_1 - \bar{R}_x = 0$; para qualquer $K \geq 2$, a centralização em grupo empurra respostas erradas para baixo ($-k/K$) e respostas certas para cima ($1 - k/K$), atingindo o teto de $0.500$ sem rede de valor.

<!--en:e808deff-->
::: {.slide title="Como o Divisor da Perda Afeta Direção e Escala"}

<!--en:f90d4612-->
[Episódios vs. Total de Passos vs. Comprimento por Episódio]{.kicker}

<!--en:ce0bf540-->
Ao somar escores ponderados ao longo de episódios de comprimentos variáveis $T_i$ ($N = \sum_{i=1}^n T_i$ passos totais), quatro divisores comuns comportam-se de maneiras distintas:

<!--en:27adba86-->
- **Três paralelos, um inclinado:** dividir pelo número de episódios $n$, pelo total de passos $N$ (DAPO) ou por uma constante fixa (Dr. GRPO) produz gradientes paralelos (`cos = 1.000`) que diferem apenas em escala, enquanto dividir cada episódio por seu próprio comprimento $T_i$ (GRPO) repondera episódios curtos vs. longos e inclina a direção (`cos = 0.937`).

<!--en:195ffe22-->
::: {.slide title="Avaliando Seis Estimadores em uma Política Congelada" layout="tall-output"}

<!--en:e9bf0272-->
[Escala, Direção e Variância Relativa]{.kicker}

<!--en:3f11e499-->
Avaliar $2{,}000$ lotes de 4 episódios em nossa sonda congelada ($J = 0.313$, onde $\nabla_\theta J$ e $V^{\pi_\theta}$ exatos são conhecidos via solução linear) compara o viés e o ruído relativo $\textrm{tr}(\textrm{Cov})/\|\textrm{mean}\|^2$:

<!--en:a0224a51-->
::: {.slide title="Interpretando a Tabela de Variância na Política Congelada"}

<!--en:be19ce8b-->
[O Que Reduz o Ruído e Quando a Causalidade Ajuda]{.kicker}

<!--en:597cdbfe-->
- **O baseline de valor de estado é o mais silencioso:** subtrair $V^{\pi_\theta}(s_t)$ reduz o ruído relativo a menos da metade (de cerca de $12$ para menos de $6$), preservando a escala da média ($1.38$) e a direção (`cos = 0.990`).

<!--en:84b2f4b0-->
- **Centralização vs. normalização:** a centralização por lote reduz o ruído em $\approx 40\%$ com encolhimento $(n-1)/n$; dividir por $\sigma$ deixa o ruído relativo inalterado ($7.5$) enquanto triplica o comprimento do passo ($3.28$).

<!--en:dbf80a07-->
- **Descarte de recompensas passadas:** com custo de $-0.1$ por passo, a causalidade reduz o ruído em mais de **$3\times$** ($19.5 \to 5.8$).

<!--en:18f18cd3-->
::: {.slide title="Separando Tamanho de Passo de Variância no Treinamento" layout="tall-output"}

<!--en:81050056-->
[Tamanho de Passo Pequeno Compartilhado vs. Tamanho de Passo Grande]{.kicker}

<!--en:4cdab83a-->
Comparar todos os seis estimadores sob o SGD simples em $\eta = 2$ (20 sementes) vs. os três estimadores de mesma média em $\eta = 16$ (100 sementes) expõe o fator de confusão do tamanho de passo:

<!--en:b5fe7f6d-->
- **Em $\eta = 2$, a normalização vence puramente por dar passos $3\times$ maiores:** a normalização atinge $90\%$ de acerto em uma mediana de $32.0$ atualizações porque a norma de seu passo é $0.93$, contra $0.32$ na centralizada e $0.53$ na recompensa restante.

<!--en:2d24c3d6-->
::: {.slide title="Menor Variância Viabiliza Tamanhos de Passo Maiores e Estáveis"}

<!--en:bc10bc9c-->
[Por Que o Baseline de Valor Vence em eta = 16]{.kicker}

<!--en:707cae07-->
Manter idêntico o vetor esperado de atualização entre `reward-to-go`, `value baseline` ($\hat{V}$ aprendido) e `exact baseline` ($V^{\pi_\theta}$) em $\eta = 16$ mostra o que a redução de variância realmente proporciona:

<!--en:e9247ab1-->
- **Convergência mais rápida sem estagnação:** em $\eta = 16$, `exact baseline` atinge $90\%$ de acerto em uma mediana de **cerca de $20$ atualizações com $0/100$ execuções estagnadas**.

<!--en:b53ca352-->
- **Estagnação catastrófica sem baseline:** `reward-to-go` falha em atingir $90\%$ em **cerca de uma execução em sete** porque um passo grande e ruidoso trava a política em um ciclo de retorno zero no qual todos os pesos futuros valem $0$.

<!--en:d1c04235-->
::: {.slide title="Colapso da Entropia da Política sob Grandes Tamanhos de Passo"}

<!--en:3c2cabd2-->
[Diagnosticando Execuções Estagnadas pela Entropia no Lote]{.kicker}

<!--en:a228dc04-->
Acompanhar a entropia de Shannon $\mathcal{H}(\pi_\theta(\cdot \mid s)) = -\sum_a \pi_\theta(a \mid s)\log\pi_\theta(a \mid s)$ calculada na média dos estados visitados mostra quão rapidamente passos grandes tornam a política determinística:

<!--en:eab0e9de-->
- **De uniforme ($\ln 4 \approx 1.39$ nats) a determinística ($< 0.1$ nat):** dentro de 20 a 40 atualizações em $\eta = 16$, ambas as variantes colapsam para uma trajetória quase determinística.

<!--en:014739af-->
- **Por que execuções estagnadas nunca se recuperam:** uma execução estagnada de `reward-to-go` é tão determinística ($\approx 0$ nat) quanto uma execução vencedora — repetindo um ciclo rumo a um buraco com entropia zero e gradiente zero.

<!--en:f4fdc111-->
::: {.slide title="Teste de Conceitos: Baselines e Redução de Variância"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:90f1de82-->
Teste seu entendimento sobre baselines admissíveis, RLOO e fatores de confusão de tamanho de passo:

<!--en:44a4199d-->
1. **Baselines admissíveis:** quais das seguintes quantidades podem ser subtraídas de $\hat{G}_t$ no passo $t$ sem enviesar o gradiente esperado: (a) o índice de passo $t$, (b) o comprimento restante do episódio $T - t$ ou (c) uma estimativa de valor de ação $\hat{Q}(s_t, a_t)$?

<!--en:c4007f8b-->
2. **Centralização vs. RLOO:** em um lote de $n = 4$ episódios no qual um alcança o objetivo ($R_1 = 0.77$) e três caem em buracos ($R_2 = R_3 = R_4 = 0$), quais pesos a centralização por lote ($R_i - \bar{R}$) e o RLOO ($R_i - b_i$) atribuem ao episódio vencedor e aos perdedores?

<!--en:8f12cea0-->
3. **Avaliando a normalização:** em $\eta = 2$, por que é um erro concluir que `normalized` é um estimador de gradiente de menor variância que `value baseline` apenas por atingir $90\%$ de acerto em menos atualizações?

<!--en:557b98b6-->
**Respostas:**

<!--en:13d43b8e-->
1. Apenas **(a) o índice de passo $t$** é admissível, pois está determinado antes de $a_t$ ser amostrada; tanto $T - t$ quanto $\hat{Q}(s_t, a_t)$ dependem da ação amostrada $a_t$ e enviesam a esperança.

<!--en:ae3a026b-->
2. Com $\bar{R} = 0.77/4 = 0.1925$, a centralização por lote atribui $+0.5775$ à vitória e $-0.1925$ a cada derrota; o RLOO reescalona esses valores por $\frac{n}{n-1} = \frac{4}{3}$, atribuindo $0.77 - 0 = +0.77$ à vitória e $0 - 0.77/3 = -0.2567$ a cada derrota.

<!--en:3122838b-->
3. Dividir por $\sigma \leq 0.5$ multiplica a taxa de aprendizado efetiva do SGD em $\approx 3\times$; na sonda congelada, `normalized` na verdade tem ruído relativo maior ($7.5$) que `value baseline` ($5.7$).

<!--en:ccb1ad59-->
::: {.slide title="Resumo: Redução de Variância em Gradientes de Política"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:cc748a01-->
| Estimador / técnica | Fórmula de ponderação $w_t^i$ | Propriedades de esperança e variância |

<!--en:4b0e8845-->
| **Retorno da trajetória** | $R(\tau_i) = \sum_{t'=0}^{T_i-1} \gamma^{t'} r_{t'}^i$ | Não viesado ($\nabla_\theta J$); maior variância ao longo da trajetória completa |

<!--en:d3fdac4b-->
| **Recompensa restante causal** | $\gamma^t \hat{G}_t^i$ com $\hat{G}_t^i = \sum_{t' \geq t} \gamma^{t'-t} r_{t'}^i$ | Não viesado ($\nabla_\theta J$); descarta recompensas passadas $r_{<t}$ via lema da média zero |

<!--en:84727a94-->
| **Baseline de valor de estado** | $\hat{G}_t^i - V(s_t^i)$ (vantagem amostrada $A_t^i$) | Preserva a esperança; corta a variância relativa em $\approx 50\%$ no lago |

<!--en:6a318c33-->
| **Leave-One-Out (RLOO)** | $R(\tau_i) - \frac{1}{n-1}\sum_{j \neq i} R(\tau_j) = \frac{n}{n-1}(R_i - \bar{R})$ | Centralização por lote/grupo não viesada sem o fator de encolhimento $(n-1)/n$ |

<!--en:bf628a1e-->
| **Peso em grupo do GRPO** | $(r(x, y_j) - \bar{R}_x)/(\sigma_x + \varepsilon)$ sobre $K \geq 2$ sorteios | Baseline por prompt sem crítico + escalonamento adaptativo do passo por $\sigma_x^{-1}$ |
