<!--en:6e4c07ac-->
# Ator-Crítico Suave

<!--en:36dcbe6a-->
Ao final da :numref:`sec_deeprl`, uma rede de política aprendeu a balançar um pêndulo para cima e equilibrá-lo, mas somente após algumas centenas de milhares de passos de ambiente. Cada lote de 1600 passos alimentava uma única atualização e era descartado em seguida. Um simulador torna esses passos baratos. Um braço robótico não: cada passo consome tempo real, desgasta o hardware e corre o risco de quebrar algo. Esta seção pergunta como um agente pode aprender o mesmo controlador a partir de apenas alguns milhares de passos.

<!--en:bb369864-->
Duas ideias que já encontramos respondem pela maior parte do ganho. O replay, o buffer de transições passadas a partir do qual a :numref:`sec_dqn` treinou, permite que cada transição alimente muitas atualizações em vez de uma só, desde que um crítico consiga aprender a partir de ações escolhidas por uma política mais antiga. O gradiente por caminho da :numref:`sec_deeprl` desloca então o ator diferenciando esse crítico diretamente através da própria ação. O DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016` combinou as duas ideias com um ator determinístico e mostrou-se frágil, pois um ator que sobe pelo seu crítico também sobe pelos erros do crítico. O TD3 :cite:`Fujimoto.vanHoof.Meger.2018` atribuiu grande parte desse problema ao viés de maximização da :numref:`subsec_dqn-max-bias` e treinou dois críticos, confiando no menor deles. O Ator-Crítico Suave (SAC) :cite:`Haarnoja.Zhou.Abbeel.ea.2018,Haarnoja.Zhou.Hartikainen.ea.2018` mantém ambos os reparos e acrescenta uma terceira ideia, a recompensa de entropia da :numref:`sec_regularized`. A política é recompensada por permanecer aleatória, de modo que um ator treinado contra seu próprio crítico continua explorando em vez de colapsar sobre qualquer ação que o crítico prefira no momento.

<!--en:7d62f33b-->
Em uma frase, o SAC soma a entropia da política à recompensa, aprende o valor resultante de forma off-policy a partir de transições de replay e desloca o ator diferenciando o crítico através de sua própria ação amostrada. Dois detalhes exigem cuidado. Um torque restrito a $[-2, 2]$ precisa de uma política limitada com densidade correta, porque o gradiente agora flui através da ação. Além disso, o peso sobre a entropia precisa se adequar à escala da recompensa, razão pela qual o SAC o aprende em vez de fixá-lo. Deduzimos os passos de avaliação e de melhoria do objetivo regularizado por entropia, construímos e verificamos a política limitada, montamos a atualização e, por fim, medimos de quantos passos o pêndulo precisa e até onde as previsões do crítico são confiáveis.

<!--en:37de964a-->
O exemplo recorrente é o Pendulum da :numref:`sec_deeprl`. Um pêndulo pende de um pivô motorizado. O agente observa $(\cos\vartheta, \sin\vartheta, \dot\vartheta)$, em que $\vartheta$ é o ângulo em relação à vertical para cima, e aplica um torque $u \in [-2, 2]$. Cada passo custa $\vartheta^2 + 0.1\,\dot\vartheta^2 + 0.001\,u^2$, de modo que um pêndulo parado na posição inferior, $\vartheta = \pi$, custa $\pi^2 \approx 9.9$ por passo, mais do que em qualquer outra posição de repouso. Um episódio dura 200 passos. Torques uniformemente aleatórios retornam cerca de $-1{,}200$, e um controlador que balança o pêndulo para cima e o equilibra retorna cerca de $-200$ ou melhor. Cada execução abaixo usa no máximo 20 000 passos de ambiente, e cada configuração é treinada com três sementes; $c = 2$ é a escala da ação. Os intervalos de passos e as afirmações sobre a frequência com que algo ocorre entre execuções foram verificados ao longo de vinte execuções por configuração.

<!--en:c4abc28d-->
## O Objetivo de Entropia Máxima

<!--en:b2c3e389-->
### Entropia como Recompensa

<!--en:24fb225a-->
A :numref:`sec_regularized` manteve uma política próxima de uma política de referência fixa $\pi_{\textrm{ref}}$ subtraindo $\beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ da recompensa esperada, em que $\beta > 0$ pondera divergência contra recompensa. Quando a referência é uniforme sobre $|\mathcal{A}|$ ações, $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log|\mathcal{A}| - H(\pi)$, com $H(\pi) = -\mathbb{E}_{a \sim \pi}[\log \pi(a)]$ sendo a entropia da política. A penalidade torna-se então um bônus de entropia somado a uma constante que nenhuma política pode alterar. O mesmo vale para o intervalo de torques do Pendulum: a densidade uniforme em $[-2, 2]$ tem entropia $\log 4 \approx 1.39$ nats, a maior entre todas as densidades nesse intervalo, e $\log 4$ ocupa o lugar de $\log|\mathcal{A}|$. O SAC aplica o bônus a cada passo:

<!--en:fa8bfbc3-->
O agente coleta $\beta$ unidades de recompensa para cada nat de entropia em todo estado que visita, de modo que a *temperatura* $\beta$ tem unidades de recompensa por nat. Mantemos a letra $\beta$ da :numref:`sec_regularized`. Os artigos do SAC escrevem $\alpha$, que neste livro representa o tamanho de passo do aprendizado por diferença temporal.

<!--en:26d25071-->
Diferentemente do bônus de entropia opcional na perda do ator da :numref:`sec_ppo`, esse termo faz parte do objetivo. Ele altera o ótimo, e a melhor política permanece aleatória onde quer que várias ações sejam quase igualmente boas. Para ações contínuas, $H$ é uma entropia diferencial, a integral de $-\pi \log \pi$ sobre uma densidade, assumindo valores negativos quando a densidade se concentra em um intervalo de comprimento menor que um. O aprendizado por reforço de entropia máxima é mais antigo que o aprendizado profundo :cite:`Ziebart.Maas.Bagnell.ea.2008`; o SAC é seu ator-crítico off-policy.

<!--en:70fa3051-->
Assim como os demais métodos deste capítulo, o SAC alterna dois tipos de passos, tal como faz a iteração de política generalizada (:numref:`fig_rl_gpi`): a avaliação aproxima as estimativas de valor daquelas da política atual, e a melhoria desloca a política na direção das ações que essas estimativas favorecem. A entropia modifica ambos os passos. Um estado com duas ações mostra como isso ocorre antes mesmo de surgir qualquer rede.

<!--en:73554caf-->
### Duas Ações à Mão

<!--en:d8bf959d-->
Considere um estado com duas ações cujos valores são $Q = (1, 0)$ e tome $\beta = 0.5$. A :numref:`sec_regularized` mostrou que o ótimo regularizado por KL multiplica a referência por $e^{Q/\beta}$ e renormaliza o resultado, e que seu valor é $\beta \log Z$. Com uma referência uniforme,

<!--en:a0892825-->
Aqui $\pi^\star = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$. Sua entropia é $0.37$ nats e $\mathbb{E}_{\pi^\star}[Q] = 0.88$, de modo que o valor suave é $0.88 + 0.5 \cdot 0.37 = 1.06$, que coincide com $0.5 \log(e^2 + 1)$. O valor suave supera o máximo rígido $1$: a política inclinada abre mão de $0.12$ em valor esperado e ganha $0.18$ em bônus de entropia. Um segundo fato importa para o que vem a seguir. A expressão $Q(a) - \beta \log \pi^\star(a)$ assume o mesmo valor para ambas as ações, $1 + 0.5 \cdot 0.13$ e $0 + 0.5 \cdot 2.13$, ambos iguais a $1.06$. No ótimo, uma única ação amostrada fornece o valor suave sem erro. A célula a seguir compara $\pi^\star$ com a política uniforme e com uma política quase gulosa:

<!--en:2d7e293c-->
A política inclinada atinge $\beta \log Z = 1.063$, e ambas as outras políticas ficam abaixo disso: a quase gulosa em $1.018$ e a uniforme em $0.847$. Sob elas, a expressão difere entre as duas ações — em uma unidade no caso da política uniforme — de modo que uma única ação amostrada produz uma estimativa ruidosa de seu valor suave. Somente no ótimo a estimativa é exata.

<!--en:bcbbe7ee-->
### Avaliação Suave de Política

<!--en:50a48faf-->
O valor suave de um estado contabiliza a entropia coletada ali junto com a recompensa futura, $V^\pi(s) = \mathbb{E}_{a \sim \pi}\big[Q^\pi(s, a) - \beta \log \pi(a \mid s)\big]$, em que $Q^\pi(s, a)$ inclui os bônus de entropia de todos os estados posteriores, mas não o do próprio $s$. O crítico da :numref:`sec_actorcritic` fazia regressão sobre o alvo de um passo $r + \gamma V(s')$, truncado para $r$ em um estado terminal. O crítico do SAC aprende $Q$, logo precisa do valor do próximo estado em função de $Q$, e o obtém da identidade acima com uma única ação amostrada. Seja $Q_{w^-}$ uma cópia de atualização lenta do crítico $Q_w$, a rede-alvo da :numref:`sec_dqn`, que impede o alvo da regressão de se mover a cada atualização. O alvo é

<!--en:b9a64894-->
O único termo novo, $-\beta \log \pi_\theta(\tilde{a}' \mid s')$, é o bônus de entropia em $s'$, estimado por meio da ação recém-sorteada. A transição $(s, a, r, s')$ vem do buffer de replay, mas $\tilde{a}'$ é sorteada de novo a partir da política atual, porque $V^\pi$ é uma esperança sob a política que está sendo avaliada. O buffer fornece o que aconteceu; a política fornece o que faria em seguida.

<!--en:496c6d05-->
Um único sorteio estima o valor suave da política atual, portanto esse passo é uma avaliação suave de política. Ele não é o backup log-sum-exp da :numref:`sec_regularized`, que calcula o valor do ótimo inclinado. Os dois coincidem apenas quando a política atual é esse ótimo, onde a expressão entre colchetes tem o mesmo valor para toda ação, como no caso de duas ações. A avaliação suave é a avaliação de política comum aplicada a uma recompensa aumentada pelo bônus de entropia, de modo que o argumento da :numref:`sec_valueiter` se aplica: cada aplicação do operador de avaliação contrai o maior erro pelo fator $\gamma$, e aplicações repetidas convergem para $Q^\pi$. O argumento requer recompensas aumentadas limitadas, portanto tanto as entropias quanto as recompensas precisam ser limitadas. Isso vale para um número finito de ações e para políticas contínuas cuja densidade permanece limitada, o que supomos daqui em diante.

<!--en:e534471b-->
### Melhoria Suave de Política

<!--en:c738412e-->
O passo de melhoria também vem da :numref:`sec_regularized`, que mostrou que o objetivo regularizado de qualquer política fica aquém do valor do ótimo por uma divergência KL:

<!--en:76e2ad1a-->
em que $\pi^\star \propto \pi_{\textrm{ref}}\, e^{r/\beta}$ é o ótimo inclinado. Substituindo $r$ por $Q(s, \cdot)$ e tomando uma referência uniforme, maximizar $\mathbb{E}_\pi[Q] + \beta H(\pi)$ em um estado equivale a minimizar $D_{\textrm{KL}}\big(\pi \Vert e^{Q/\beta}/Z\big)$, já que os dois diferem por $\beta \log Z$, que não depende de $\pi$. Uma política representada por rede neural geralmente não consegue expressar a distribuição inclinada, de modo que o SAC a desloca em direção ao membro de sua família mais próximo segundo essa divergência, a *projeção por KL reversa*. Nessa direção, a divergência penaliza qualquer massa que a política coloque onde $e^{Q/\beta}$ é pequeno; assim, quando a distribuição inclinada tem dois picos separados, uma gaussiana se fixa em um deles em vez de se espalhar sobre ambos (:numref:`subsec_kl_direction`). Escrever a ação como função diferenciável do ruído fornece a perda do ator

<!--en:ae6c4e07-->
com $z \sim \mathcal{N}(0, I)$ e estados sorteados do buffer de replay $\mathcal{D}$. A perda é o valor suave com sinal trocado de uma ação recém-amostrada, de modo que reduzi-la eleva simultaneamente o valor do crítico e a entropia; a compressão $c \tanh$, que mantém a ação dentro do intervalo permitido, é o tema da próxima parte. Seu gradiente é o gradiente por caminho da :numref:`sec_deeprl`. Para uma ação gaussiana $a = \mu + \sigma z$, esse gradiente é $\nabla_\mu \mathbb{E}[Q(a)] = \mathbb{E}[Q'(\mu + \sigma z)]$: ele diferencia através da ação em vez de ponderar um escore e, no exemplo daquela seção, sua variância com uma única amostra foi $1.0$, contra $21.75$ da função escore. Ele exige um crítico diferenciável em relação à ação. Com ações discretas, soma-se diretamente a esperança sobre as ações.

<!--en:0e967b2c-->
Se a maximização em cada estado fosse exata, o passo de melhoria elevaria o valor suave em toda parte.

<!--en:d1c07b76-->
**Proposição.** Sejam as recompensas e entropias limitadas, e suponha que a família $\Pi$ contenha $\pi_{\textrm{old}}$ e permita escolher a política em cada estado de forma independente, como faz uma tabela. Se $\pi_{\textrm{new}}(\cdot \mid s)$ maximiza $\mathbb{E}_{a \sim \pi}\big[ Q^{\pi_{\textrm{old}}}(s, a) \big] + \beta H(\pi(\cdot \mid s))$ sobre $\Pi$ em todo $s$, então $V^{\pi_{\textrm{new}}} \geq V^{\pi_{\textrm{old}}}$ em todos os estados.

<!--en:df01ce48-->
**Demonstração.** Escreva $H_t$ para a entropia de $\pi_{\textrm{new}}$ em $s_t$. Como $\pi_{\textrm{old}} \in \Pi$, a otimalidade em $s_0 = s$, seguida de $Q^{\pi_{\textrm{old}}}(s, a) = r(s, a) + \gamma\, \mathbb{E}[V^{\pi_{\textrm{old}}}(s_1)]$, fornece

<!--en:481a4431-->
Aplicando a mesma desigualdade a $V^{\pi_{\textrm{old}}}(s_1)$, depois a $V^{\pi_{\textrm{old}}}(s_2)$, e assim por diante $n$ vezes, obtemos $V^{\pi_{\textrm{old}}}(s) \leq \mathbb{E}_{\pi_{\textrm{new}}}\big[ \sum_{t < n} \gamma^t (r_t + \beta H_t) \big] + \gamma^n\, \mathbb{E}\big[V^{\pi_{\textrm{old}}}(s_n)\big]$. Os valores são limitados, logo o último termo desaparece quando $n \to \infty$, e a soma converge para $V^{\pi_{\textrm{new}}}(s)$. $\blacksquare$

<!--en:700227f8-->
O SAC executa um passo de gradiente em cada perda enquanto o crítico ainda está aprendendo, de modo que a proposição descreve o algoritmo exato, e não o laço que efetivamente rodamos; :citet:`Haarnoja.Zhou.Abbeel.ea.2018` apresentam o argumento completo em seu Apêndice B.

<!--en:757e46a5-->
## A Política Gaussiana Comprimida

<!--en:45adbc80-->
### Corte e o Gradiente por Caminho

<!--en:32bbb7d0-->
A política gaussiana da :numref:`sec_deeprl` sorteava um torque ilimitado e deixava o ambiente cortá-lo para $[-2, 2]$. Isso não prejudicava o estimador de função escore, que nunca diferencia através da ação. O estimador por caminho do SAC o faz, e o corte causa dois problemas. Fora do intervalo, a derivada do corte é zero, de modo que uma amostra além de uma fronteira não fornece gradiente ao ator, mesmo em estados nos quais o torque de fronteira é a melhor ação. Além disso, o corte desloca toda a probabilidade além de cada fronteira para a própria fronteira, de modo que a distribuição cortada não possui densidade ali e $\log \pi$ na :eqref:`eq_sac_target` e na :eqref:`eq_sac_actor` fica indefinido. Uma distribuição limitada obtida por uma aplicação suave e invertível a partir de uma gaussiana elimina ambos os problemas. A :numref:`fig_rl_clip_vs_tanh` coloca o corte ao lado da transformação que usaremos, $2 \tanh u$.

<!--en:2c4fc1ea-->
![Cortando e comprimindo uma amostra gaussiana $u$ para $[-2, 2]$. (a) O corte tem inclinação zero além dos limites, de modo que uma amostra nessa região não fornece gradiente ao ator; $2 \tanh u$ tem inclinação positiva em toda parte. (b) Para $u \sim \mathcal{N}(0.7, 0.8^2)$, o corte desloca a probabilidade acima do limite superior, cerca de $0.05$, para a única ação $a = 2$, onde a distribuição cortada não tem densidade; a compressão produz uma densidade em todo o intervalo.](../img/mdl-rl-clip-vs-tanh.svg)

<!--en:53ca4a82-->
### A Mudança de Variáveis da Tanh

<!--en:b8dfebb7-->
Sorteie $u \sim \mathcal{N}\big(\mu_\theta(s), \sigma_\theta(s)^2\big)$ e comprima-o por $a = c \tanh u$. A transformação é suave e estritamente crescente, de modo que um pequeno intervalo em torno de $u$ e sua imagem em torno de $a$ têm a mesma probabilidade, sendo a imagem mais curta pelo fator $da/du = c\,(1 - \tanh^2 u)$. A densidade de $a$ é, portanto, a densidade gaussiana dividida por esse fator, coordenada a coordenada:

<!--en:ea588970-->
Cada termo da soma corrige a log-densidade gaussiana pela compressão de uma coordenada. A :numref:`fig_rl_squashed_density` mostra o efeito para uma média e uma dispersão fixas. Perto de $a = 2$, a compressão concentra toda a cauda superior de $u$ em um intervalo curto de ações, elevando a densidade ali. Sem a correção, a expressão ignora essa compressão e integra $1.13$ em vez de $1$.

<!--en:155bcc5f-->
![A gaussiana comprimida. (a) A densidade de $u \sim \mathcal{N}(0.7, 0.8^2)$. (b) A densidade da ação $a = 2\tanh u$. Com o termo jacobiano da :eqref:`eq_tanh_logdet`, a densidade integra 1 e sobe perto de $a = 2$, onde a compressão concentra a cauda superior de $u$ em um intervalo curto. Sem ele, a expressão reduz-se à densidade gaussiana avaliada em $\operatorname{arctanh}(a/2)$, que integra 1.13 e ignora esse acúmulo.](../img/mdl-rl-squashed-density.svg)

<!--en:2ace714b-->
O termo $\log c$ não altera o gradiente do ator, mas desloca toda log-densidade — e, com ela, a entropia reportada e o termo $\beta \log \pi$ do alvo — em $\log 2 \approx 0.69$ nats. Nós o mantemos para que as entropias reportadas sejam as da distribuição efetiva de torques.

<!--en:be13197f-->
A rede de política é o `GaussianHead` da :numref:`sec_deeprl`. Um *tronco* (trunk) calcula características, uma camada linear as leva à média $\mu_\theta(s)$ e, com `state_std=True`, uma segunda camada linear produz $\log \sigma_\theta(s)$, limitado a $[-5, 2]$. O SAC precisa de uma dispersão que dependa do estado, pois seu bônus de entropia é pago em cada estado: um pêndulo equilibrando-se no topo requer uma política estreita, enquanto um sendo impulsionado para cima pode usar uma política larga, e um único $\sigma$ compartilhado não consegue oferecer ambos. Para o tronco usamos duas camadas ReLU de 64 unidades, a forma dos críticos abaixo, no lugar da camada única de tanh da :numref:`sec_deeprl`; implementações publicadas do SAC usam a mesma forma com 256 unidades. O limitador nunca satura em nossas execuções, nas quais $\log \sigma$ permanece acima de cerca de $-3.5$, e removê-lo não altera o resultado. Mantemo-lo por segurança: ele afasta $\sigma$ de zero, impedindo que $\log\pi$ no alvo exploda caso a dispersão colapse. Ele não limita a entropia da ação comprimida, que uma média muito além da região linear da compressão ainda consegue reduzir. Implementações comuns limitam esse intervalo a $[-20, 2]$.

<!--en:2f3ebfc4-->
`SquashedGaussianPolicy` encapsula essa cabeça. `sample` sorteia $u = \mu + \sigma z$ e retorna a ação comprimida com sua log-probabilidade, ambas diferenciáveis, para o cálculo das perdas. `log_prob_u` avalia a :eqref:`eq_tanh_logdet` diretamente a partir da amostra pré-compressão $u$ guardada pelo amostrador, evitando qualquer tangente hiperbólica inversa no caminho diferenciável. `act` sorteia uma ação em NumPy para o ambiente, `act_logp` retorna tal ação junto com sua log-probabilidade para as medições ao final desta seção, e ambas obtêm sua amostra $u$ de `_draw`; `act_greedy` retorna a média comprimida $c \tanh \mu_\theta(s)$. A classe é salva na biblioteca porque a próxima seção a reutiliza.

<!--en:579c1fce-->
`_draw`, compartilhado por `act` e `act_logp`, e `act_greedy` executam a cabeça por meio de `d2l.forward_np`, que compila uma passagem direta por rede e lê os parâmetros atuais a cada chamada (:numref:`sec_utils`), de modo que agir sobre um estado por vez não exige recompilação após uma atualização.

<!--en:908645f6-->
Dentro de `log_prob_u`, os termos gaussiano e jacobiano são somados sobre as coordenadas da ação antes de qualquer média sobre o lote. Somar um e tirar a média do outro produz a resposta certa para a coordenada única do Pendulum e uma resposta errada para todo espaço de ações maior.

<!--en:95dc4a84-->
### Um Log-Determinante Numericamente Estável

<!--en:9703249c-->
A forma direta `log(1 - tanh(u)**2)` subtrai dois números quase iguais assim que $\tanh u$ se aproxima de $1$, e falha quando float32 arredonda $\tanh u$ exatamente para $1$. Como $1 - \tanh^2 u = 4 e^{-2u} / (1 + e^{-2u})^2$, tomar logaritmos fornece

<!--en:98ad3da1-->
uma identidade válida para todo $u$ e que não envolve subtração de números quase iguais; `log_prob_u` a utiliza. O cálculo em float32 a seguir compara a forma direta, uma versão comum protegida que soma $10^{-6}$ e a forma estável:

<!--en:afe5bd16-->
A forma direta já apresenta ligeiro erro em $u = 8$, onde sobram poucos dígitos em float32 para representar $1 - \tanh^2 u$, e resulta em $-\infty$ de $u = 10$ em diante. A proteção evita o infinito, mas fica mais de um nat acima do valor exato em $u = 8$ e estaciona em $\log 10^{-6} = -13.8155$ a partir de $u = 10$, deixando de registrar saturações adicionais. A entropia reportada e o termo de entropia da :eqref:`eq_sac_actor` ficam então incorretos mesmo quando a curva de retorno parece normal.

<!--en:6d8cd9de-->
A normalização oferece uma segunda verificação independente da mudança de variáveis. Avaliamos a densidade em uma grade fina de ações, invertemos a compressão sobre essa grade e integramos a :eqref:`eq_tanh_logdet` pela regra do trapézio, com e sem o termo jacobiano:

<!--en:1354c8cb-->
Com a correção, a densidade integra $1.000000$ em ambas as configurações; sem ela, as integrais dão $1.65$ e $1.13$. Esse erro mal alteraria o retorno no Pendulum, mas tornaria incorreta toda entropia reportada, e a verificação o detecta sem nenhum treinamento. A grade para a $10^{-6}$ de distância de $\pm c$, onde $\operatorname{arctanh}$ é infinita, razão pela qual o teste usa um valor moderado de $\sigma$.

<!--en:cb93618d-->
## O Algoritmo

<!--en:359b81a7-->
### Críticos Gêmeos e Alvos de Polyak

<!--en:8afdde55-->
O máximo de estimativas ruidosas possui viés para cima (:numref:`subsec_dqn-max-bias`): duas estimativas independentes do mesmo valor, cada uma afetada por ruído de média zero e desvio padrão $\sigma$, têm um máximo que supera o valor verdadeiro em cerca de $0.56\sigma$ na média. Um ator que sobe pelo gradiente de seu crítico faz o mesmo de forma contínua. Ele se desloca em direção a ações cujo valor o crítico por acaso superestima, e o bootstrap transporta esse erro para o próximo alvo. Seguindo o TD3, o SAC treina dois críticos $Q_{w_1}$ e $Q_{w_2}$ a partir de inicializações distintas e usa seu mínimo pontual no alvo,

<!--en:a1d4078b-->
e na perda do ator da :eqref:`eq_sac_actor`, onde $\min_j Q_{w_j}$ substitui $Q_w$. Ambos os críticos fazem regressão sobre o mesmo alvo $y$. Onde eles discordam, o mínimo acredita no menor deles, constituindo uma estimativa deliberadamente pessimista. Ao final desta seção medimos o que esse pessimismo custa e o que ele evita.

<!--en:f3f753b7-->
Cada crítico possui uma cópia-alvo $w_j^-$, como na DQN, mas essa cópia não é sobrescrita a cada 250 passos de ambiente como na :numref:`sec_dqn`. Após cada atualização, ela avança uma pequena fração $\nu$ do caminho em direção aos pesos online:

<!--en:aa298a67-->
Essa *média de Polyak* é uma média móvel exponencial com meia-vida de $\ln 2/\nu \approx 139$ atualizações, de modo que o alvo da regressão deriva lentamente em vez de permanecer parado e depois saltar. Somente os críticos têm cópias. A ação $\tilde{a}'$ no alvo vem da política atual, e o alvo não precisa de suavização adicional sobre essa ação, pois uma política estocástica já tira a média de seus próprios alvos ao longo de sua dispersão. A :numref:`fig_rl_sac_update` mostra como as peças de uma atualização se conectam.

<!--en:81184639-->
![Uma atualização do SAC. Linha superior: o alvo suave $y$, calculado pelos críticos-alvo em uma ação nova $\tilde a'$ sorteada do ator atual em $s'$ (o mínimo dos dois, menos $\beta \log \pi_\theta(\tilde a' \mid s')$). Linha central: os críticos ajustam $Q_{w_j}(s, a)$ a $y$ por regressão. Linha inferior: a perda do ator chega ao ator através dos críticos e da ação nova $\tilde a$ (em vermelho, o gradiente por caminho), e a temperatura tem sua própria perda sobre a mesma log-probabilidade; a seta laranja tracejada é a atualização de Polyak, a única aresta que escreve nos críticos-alvo.](../img/mdl-rl-sac-update.svg)

<!--en:85cdf46e-->
### Temperatura Automática

<!--en:ab4f4804-->
Um $\beta$ fixo estabelece uma taxa de conversão entre recompensa e entropia, e a taxa adequada depende das unidades da recompensa. Multiplicar toda recompensa por $10$ tem o mesmo efeito sobre a política ótima que dividir $\beta$ por $10$ (exercício :exref:`ex_sac-quadratic-critic`), de modo que uma temperatura ajustada para uma tarefa fica errada para a mesma tarefa medida em outras unidades. O segundo artigo do SAC :cite:`Haarnoja.Zhou.Hartikainen.ea.2018` fixa a entropia em vez disso. Ele busca a melhor política cuja entropia nos estados visitados seja pelo menos um alvo $\bar H$,

<!--en:32564c77-->
e trata $\beta$ como o multiplicador de Lagrange da restrição. A escolha usual é $\bar H = -\dim \mathcal{A}$, aqui $-1$ nat. O multiplicador é aprendido por descida de gradiente sobre

<!--en:4ae23dac-->
cuja derivada em relação a $\log\beta$ é $\hat H - \bar H$, o excesso da estimativa de entropia do lote $\hat H = -\mathbb{E}[\log \pi_\theta]$ sobre o alvo. Um passo reduz portanto $\beta$ enquanto a política está mais aleatória que o alvo, tornando mais barato abrir mão de aleatoriedade, e eleva $\beta$ enquanto ela está menos aleatória. Aprendemos $\log\beta$ para que $\beta$ permaneça positivo, partimos de $\beta = 1$, o padrão das implementações usuais, e usamos o Adam na mesma taxa de aprendizado das redes, $3 \times 10^{-4}$. O Adam desloca um parâmetro por aproximadamente sua taxa de aprendizado por passo enquanto o gradiente mantém o sinal; assim, enquanto a entropia permanece acima do alvo, $\log \beta$ cai cerca de $3 \times 10^{-4}$ por atualização. Após 6000 atualizações, isso prevê $\beta \approx e^{-1.8} \approx 0.17$, valor que compararemos com a trajetória medida.

<!--en:47b7e476-->
O primeiro artigo do SAC já treinava dois críticos, junto com uma rede separada para o valor de estado. O algoritmo construído aqui não tem rede de valor de estado e aprende sua temperatura, como no segundo artigo; trata-se da versão usada pelas implementações atuais.

<!--en:a22f4fb4-->
### O Passo de Atualização e o Laço

<!--en:279d12c3-->
O buffer de replay da :numref:`sec_dqn`, `d2l.ReplayBuffer`, armazena transições $(s, a, r, s', \textrm{term})$ em arrays pré-alocados. `add` guarda uma transição e sobrescreve a mais antiga quando o buffer enche, e `sample` sorteia um lote uniformemente e o retorna como um `d2l.Batch`. Sua coluna de ações armazena inteiros. `ReplayBufferC` amplia essa coluna para vetores de ponto flutuante sem alterar mais nada. Assim como a política, ele é salvo porque a próxima seção o reutiliza.

<!--en:a3f33be1-->
O SAC aprende de forma off-policy sem razões de importância. O alvo do crítico da :eqref:`eq_sac_target_twin` não depende da política que coletou a transição, pois a próxima ação é sorteada de novo, e a perda do ator também sorteia suas próprias ações. Ainda assim, o replay altera a distribuição de estados sobre a qual se toma a média das perdas, já que os estados do buffer foram visitados por políticas mais antigas, e nenhuma razão de probabilidades de ação corrige esse efeito.

<!--en:deb748b4-->
O contêiner `ActorCritic` da :numref:`sec_deeprl`, composto de uma política com uma única rede de valor de estado e seu otimizador, não serve para o SAC, que possui críticos de valor de ação, suas cópias-alvo e uma temperatura. `SoftActorCritic` reúne o ator, uma lista de críticos e uma lista de cópias-alvo, $\log\beta$ e um otimizador Adam para cada parte: o ator, os críticos e $\log\beta$. Com `beta=None`, a temperatura é aprendida a partir de $\beta = 1$; um número a mantém fixa. `beta` retorna a temperatura como um array escalar. `min_q` avalia o mínimo sobre uma lista de críticos — os críticos online por padrão — e `q_np` faz o mesmo em entradas NumPy para as medições ao final.

<!--en:d213fd0f-->
`make_critic` constrói um crítico, uma rede que mapeia o estado e a ação concatenados em um único número, com duas camadas ReLU de 64 unidades. `make_sac` constrói um agente cujas cópias-alvo começam iguais aos seus respectivos críticos.

<!--en:3f9f2d09-->
Uma atualização segue a :numref:`fig_rl_sac_update`, e três funções definem suas perdas. `soft_target` calcula o alvo da :eqref:`eq_sac_target_twin` em uma ação nova da política atual; como ele entra na regressão na condição de dados, nenhum gradiente flui através dele. `critic_loss` ajusta cada crítico a esse mesmo alvo por regressão, e `actor_loss` implementa a :eqref:`eq_sac_actor` com o mínimo dos críticos em uma ação nova reparametrizada, retornando também as log-probabilidades reutilizadas pela perda da temperatura.

<!--en:604d6f23-->
`sac_step` executa a atualização. Os críticos dão um passo sobre `critic_loss` e, em seguida, o ator dá um passo sobre `actor_loss`. Se o agente aprende $\beta$, a temperatura dá um passo sobre $J(\beta)$ usando as log-probabilidades do ator. Por fim, os críticos-alvo avançam por $\nu$, chamado `polyak` no código. O passo retorna a média no lote de $\log\pi_\theta$, cujo oposto estima a entropia da política, mantendo esse valor no dispositivo para que o laço de treinamento não espere a cada atualização.

<!--en:d9cbc8cc-->
`descend` executa um passo do otimizador sobre uma perda; `lerp_` desloca cada peso-alvo uma fração `polyak` do caminho em direção ao peso correspondente do crítico.

<!--en:7fdf2c2a-->
`sac_step` é compilada com `nnx.jit`, razão pela qual recebe os arrays do lote e uma chave aleatória em vez de um `d2l.Batch`. `nnx.grad` diferencia cada perda em relação ao seu primeiro argumento, os críticos ou o ator; o alvo `y` entra na perda dos críticos como dado fixo. A forma do lote nunca muda, de modo que o passo é compilado uma única vez. `optax.incremental_update` calcula a média de Polyak entre os parâmetros de cada crítico e os de sua cópia.

<!--en:20dedf9d-->
`train_sac` executa um agente no Pendulum. Nos primeiros `warmup` passos aplicam-se torques uniformemente aleatórios; depois disso o ator passa a agir, e cada passo de ambiente é seguido de `utd` atualizações. Essa *razão atualização-dados* (update-to-data ratio) é o número de passos de gradiente executados por passo de ambiente. O laço armazena `terminated`, e não `truncated`. O Pendulum nunca termina por falha e seus episódios se encerram apenas no limite de tempo de 200 passos, de modo que o indicador armazenado é sempre zero e o crítico faz bootstrap através do corte, como exige um limite de tempo (:numref:`sec_deeprl`). Ao final de cada episódio, o laço produz a contagem de passos, o retorno do episódio, a média de $-\log\pi_\theta$ ao longo das atualizações do episódio como estimativa da entropia e o valor atual de $\beta$. A razão de atualização e o buffer entram como argumentos para que todos os experimentos abaixo usem esse único laço, que corresponde ao laço off-policy de `train_dqn` na :numref:`sec_dqn` adaptado para ações contínuas. `make_update` vincula `sac_step` ao agente e converte um `d2l.Batch` amostrado em arrays. Ela também inicializa a semente do ruído de amostragem da execução, garantindo o mesmo resultado quer a execução rode isoladamente, quer após outras.

<!--en:90b2f004-->
`nnx.cached_partial` vincula o agente ao passo compilado uma única vez, evitando que o laço percorra os módulos do agente a cada chamada.

<!--en:3f3d8ba7-->
`run_arm` treina uma configuração em várias sementes e guarda os agentes para medições posteriores. Seu buffer retém todas as transições de uma execução. Começamos com duas configurações com críticos gêmeos e temperatura aprendida: uma atualização por passo de ambiente por 20 000 passos, e dez atualizações por passo por 4000 passos.

<!--en:9e1dbd17-->
## Eficiência Amostral e Calibração

<!--en:f439845f-->
### Retorno em Função dos Passos de Ambiente

<!--en:e83ebda9-->
O gráfico mostra o retorno de cada episódio, em média móvel sobre os últimos cinco episódios, em função dos passos de ambiente, com $-200$ marcado como o patamar de um controlador que balança o pêndulo para cima e o equilibra. `crossings` lista, para cada semente de um experimento, o primeiro passo em que a média de cinco episódios atinge esse patamar, encontrado por `d2l.steps_to` da :numref:`sec_actorcritic`; `inf` indicaria uma execução que nunca o alcança.

<!--en:cd024928-->
Com uma atualização por passo de ambiente, toda semente cruza $-200$ após cerca de cinco a onze mil passos de ambiente. O REINFORCE com baseline aprendido só cruzou o mesmo patamar nessa tarefa após algumas centenas de milhares de passos (:numref:`sec_deeprl`), uma a duas ordens de grandeza a mais. Três mudanças explicam essa diferença. O replay permite que cada passo de ambiente alimente um passo de gradiente, ao passo que o REINFORCE gastava 1600 passos em uma única atualização. O alvo com bootstrap permite que o crítico aprenda a partir de transições individuais em vez de retornos completos. E o gradiente por caminho leva diretamente ao ator o conhecimento do crítico sobre como o valor varia com o torque.

<!--en:f5188bbd-->
Antes de subir, as curvas caem. Os episódios sob os torques aleatórios de aquecimento retornam cerca de $-1{,}200$; assim que o ator assume o controle, os retornos caem para cerca de $-1{,}600$ entre 1500 e 3000 passos, pior que o acaso, antes de subirem. Dois comportamentos poderiam custar tanto assim. Um ator poderia girar o pêndulo sem parar e arcar com o custo de velocidade, ou segurar o pêndulo na posição inferior e arcar com o maior custo angular possível. Para distingui-los, medimos o que uma política faz com o pêndulo: `behavior` executa dez episódios e reporta o retorno médio, a média de $\cos\vartheta$, que vale $-1$ embaixo e $1$ no topo, e a velocidade média $|\dot\vartheta|$. Três controladores fixos servem de referência: torque zero, um controlador de rotação que sempre empurra a favor do movimento com torque $2\,\mathrm{sign}(\dot\vartheta)$ e um controlador de amortecimento $-2\tanh(2\dot\vartheta)$ que se opõe a todo movimento.

<!--en:235802e8-->
Comparamos essas referências com o ator de cada semente após 2000 passos, bem no meio da queda, e com um agente já treinado. Como cada execução define sua própria semente, treinar uma semente novamente por 2000 passos reproduz exatamente o início de sua trajetória acima. Medimos a ação média do ator $c \tanh \mu_\theta(s)$:

<!--en:26768077-->
Após 2000 passos, todo ator mantém o pêndulo próximo da posição inferior, com $\cos\vartheta$ em torno de $-0.9$, e quase parado, com velocidade de cerca de um radiano por segundo ou menos. Ele se comporta como o controlador de amortecimento, que obtém a pior pontuação entre as três referências, enquanto o agente treinado mantém o pêndulo perto do topo. O controlador de rotação obtém um retorno semelhante com um movimento muito diferente, rápido e com $\cos\vartheta$ próximo de zero, comportamento que nenhum dos atores exibe. Portanto, o ator primeiro aprende a amortecer o balanço, deixando o pêndulo pendurado em sua posição mais custosa, e só depois aprende a injetar energia e balançá-lo para cima. Em todas as vinte execuções, a ação média do ator após 2000 passos manteve o pêndulo embaixo da mesma maneira. Uma explicação provável, que não testamos separadamente, é que um crítico jovem propagou os custos apenas alguns passos à frente e, em um horizonte curto, os custos de velocidade e de torque são o que uma ação altera de imediato, fazendo o amortecimento parecer ótimo.

<!--en:bba4361e-->
A segunda curva realiza dez atualizações por passo de ambiente. Ela cruza $-200$ após 2400 a 4000 passos de ambiente, contra 5400 a 11 200 com uma atualização por passo, cerca de 2.5 vezes menos. Sua queda ocorre mais cedo, perto de 1200 passos, e já desapareceu por volta de 1600. Os passos de ambiente economizados custam computação: até o cruzamento, a razão maior executa cerca de três vezes mais passos de gradiente, e a execução inteira de 4000 passos realiza 30 000 deles, cerca de 1.6 vez os 19 000 da execução de 20 000 passos. Uma razão de atualização maior troca computação por interação, justamente a troca desejada em um braço robótico. Abaixo de 2400 passos resta pouco a ganhar por essa via, já que os primeiros 1000 passos são aleatórios e uma média de cinco episódios não pode atingir $-200$ antes do passo 2000. Em tarefas mais difíceis, essa troca encontra dois limites. Um deles é a superestimação examinada abaixo. O outro é um *viés de primazia* (primacy bias): uma rede atualizada muitas vezes sobre suas primeiras transições ajusta-se tanto a elas que aprende mal com dados posteriores, e reinicializar as redes periodicamente mantendo o buffer é um remédio padrão :cite:`Nikishin.Schwarzer.DOro.ea.2022`.

<!--en:0698b6c4-->
### Entropia e Temperatura

<!--en:7fd7d762-->
Para ver o que a temperatura aprendida faz, comparamo-la com um valor fixo $\beta = 0.2$, usado em muitas implementações, em mais três execuções com uma atualização por passo de ambiente:

<!--en:0ea71f26-->
A temperatura fixa cruza $-200$ na mesma faixa de passos que a temperatura aprendida, sem que nenhuma das duas cruze consistentemente antes da outra. As estimativas de entropia de ambas, comparadas ao alvo de $-1$ nat:

<!--en:abf9f08e-->
Com a temperatura aprendida, a entropia cai de maneira contínua desde acima de um nat até o alvo e permanece próxima dele a partir de cerca de 15 000 passos. Com $\beta = 0.2$ fixo, ela mergulha alguns décimos de nat abaixo de zero enquanto o impulso de subida está sendo aprendido e depois volta a subir. Assim que o pêndulo se equilibra, o crítico torna-se quase plano em torno do melhor torque, de modo que manter dispersão custa pouco valor: para um crítico quadrático na ação com curvatura $h$, a melhor gaussiana tem variância $\beta/h$ (exercício :exref:`ex_sac-quadratic-critic`), e um crítico mais plano permite uma política mais larga. Em 20 000 passos essa subida ainda está em curso, logo a entropia final sob temperatura fixa depende de quando a execução termina. A temperatura de ambas as configurações, em escala logarítmica:

<!--en:a9884e84-->
Até cerca de 10 000 passos, o $\beta$ aprendido cai a partir de $1$ ao longo de uma reta na escala logarítmica: o passo do Adam, da ordem da taxa de aprendizado por atualização, dado enquanto a entropia supera seu alvo. Ele está perto de $0.2$ quando as execuções cruzam $-200$, próximo da previsão de $0.17$ após 6000 atualizações. Assim que a entropia atinge o alvo, a queda desacelera e $\beta$ termina em alguns centésimos. Ao reduzir $\beta$ conforme o crítico se achata, a temperatura aprendida elimina o mergulho e a retomada da entropia, sem alterar a velocidade com que o pêndulo é aprendido.

<!--en:77760a16-->
Os retornos de treinamento vêm da política estocástica, pois a entropia faz parte do que essa política maximiza. Avaliamos também a ação média $c\tanh\mu_\theta(s)$ de cada agente treinado, ao longo de vinte episódios por agente:

<!--en:03df6812-->
A ação média de cada agente retorna entre cerca de $-120$ e $-190$, e amostrar da política em vez disso altera o retorno em no máximo cerca de dez pontos. A dispersão aprendida e dependente do estado mantém a política aleatória com baixo custo em retorno.

<!--en:45c7d4a9-->
### Calibração do Crítico

<!--en:0ed24a86-->
O ator sobe pelo seu crítico, de modo que os erros do crítico se tornam erros do ator. Para verificar se o mínimo de dois críticos cumpre seu papel, comparamos a previsão no primeiro estado de um episódio com o que a política efetivamente coleta em seguida. Para cada agente executamos vinte episódios estocásticos e registramos $\min_j Q_{w_j}(s_0, a_0)$ ao lado do retorno suave descontado realizado, $r_0 + \sum_{t \geq 1} \gamma^t \big(r_t - \beta \log \pi_\theta(a_t \mid s_t)\big)$, que é o que um crítico suave prevê. O retorno realizado também contabiliza $-\beta \log \pi_\theta(a_0 \mid s_0)$, cuja média vale $\beta$ vezes a entropia em $s_0$, com magnitude inferior a $0.1$ nesses agentes. Ele para no passo 200, enquanto o crítico faz bootstrap através do limite de tempo e prevê um retorno de horizonte infinito; a cauda omitida vale $\gamma^{200} \approx 0.13$ vezes o valor no passo 200, que é próximo de zero para um pêndulo equilibrado.

<!--en:adcf44e8-->
Para obter um crítico sem o operador de mínimo, treinamos agentes com crítico único a dez atualizações por passo de ambiente, o regime em que os críticos gêmeos acima aprenderam mais rápido:

<!--en:4fb1bc40-->
O crítico único atinge $-200$ na mesma faixa de passos que os críticos gêmeos nessa razão de atualização, de modo que o retorno não distingue os dois. A calibração distingue:

<!--en:c817f4b7-->
O mínimo gêmeo fica abaixo do retorno realizado em quase toda execução, e no máximo alguns pontos acima nas demais. O crítico único prevê mais que o mínimo gêmeo em toda execução e mais que o retorno realizado na maioria delas. Ao longo das vinte execuções por configuração, esses sinais se mantiveram como descrito, enquanto o tamanho das diferenças variou de uma execução para outra em dezenas de pontos. O mínimo impede, portanto, a superestimação exibida aqui pelo crítico único, ao passo que o próprio mínimo subestima o retorno; no Pendulum, nenhum dos dois efeitos altera o retorno alcançado. Se uma razão de atualização maior faz um crítico único superestimar ainda mais é o tema do exercício :exref:`ex_sac-update-ratio`.

<!--en:229aaa71-->
O pêndulo agora é aprendido em poucos milhares de passos de ambiente, e uma razão de atualização maior troca computação por ainda menos passos de ambiente. Cada transição ainda ensina ao crítico um único número, o alvo de uma regressão, e mesmo com dez atualizações por passo o impulso de subida exigiu alguns milhares de transições. Uma pessoa que empurrou um balanço algumas vezes já sabe prever para onde ele irá em seguida. A :numref:`sec_model_based` pergunta se um agente que aprende a física do pêndulo a partir de suas transições consegue planejar sua subida com apenas algumas centenas delas.

<!--en:30ac03ff-->
## Resumo

<!--en:3d809c0c-->
O SAC maximiza a soma de recompensa e entropia por meio de um ator-crítico off-policy. A avaliação suave de política acrescenta $-\beta \log \pi$ ao alvo com bootstrap do crítico, e a melhoria suave de política desloca o ator em direção à projeção por KL reversa de $e^{Q/\beta}$ usando um gradiente por caminho através do crítico. Uma compressão por tanh mantém as ações limitadas, e sua log-densidade exige o termo de mudança de variáveis, calculado em uma forma numericamente estável. Críticos gêmeos com cópias atualizadas por média de Polyak impedem a superestimação do crítico, e uma temperatura aprendida mantém a entropia em um alvo em vez de fixar uma taxa de conversão entre recompensa e entropia. No Pendulum, o SAC balança o pêndulo para cima e o equilibra em cerca de cinco a onze mil passos de ambiente com uma atualização por passo e em cerca de três mil com dez atualizações por passo, uma a duas ordens de grandeza menos que o REINFORCE.

<!--en:2294243a-->
## Exercícios

<!--en:06619925-->
1. **Entropia no alvo.** O termo $-\beta \log \pi_\theta$ na
   :eqref:`eq_sac_target` faz o crítico valorizar a entropia coletada em estados
   posteriores, ao passo que o bônus de entropia da :numref:`sec_ppo` atua apenas
   na perda do ator. Considere um estado inicial $s_0$ com duas ações, L e R, ambas
   com recompensa $0$. A ação L leva a um estado $s_L$ com uma única ação
   disponível, e a ação R leva a um estado $s_R$ com $n$ ações disponíveis.
   Toda ação em $s_L$ e em $s_R$ tem recompensa $0$ e encerra o episódio.
    1. Sob a :eqref:`eq_maxent_objective`, calcule os valores suaves ótimos de
       $s_L$ e $s_R$ e a probabilidade ótima de R em $s_0$. Avalie essa
       probabilidade para $n = 10$ e $\gamma = 0.99$. Como ela depende de
       $\beta$?
    1. Suponha que o alvo do crítico omita $-\beta \log \pi_\theta$ enquanto
       a perda do ator mantenha $\beta \log \pi_\theta$. Para qual probabilidade de R
       o ator converge, e qual objetivo essa variante otimiza?
    1. A penalidade de KL da :numref:`sec_regularized` com uma referência
       uniforme sobre as ações disponíveis em cada estado iguala o bônus de
       entropia a menos de uma constante. Repita o item a com essa penalidade.
       Por que a constante altera a política ótima aqui, e por que não altera a
       política ótima no Pendulum?
   :exlabel:`ex_sac-entropy-in-target`

<!--en:35f1fb9f-->
1. [code] **Crítico quadrático.** Perto de sua melhor ação $a^\star$, suponha que um
   crítico seja quadrático em uma ação unidimensional,
   $Q(s, a) = Q(s, a^\star) - \frac{h}{2} (a - a^\star)^2$ com
   curvatura $h > 0$, e que a política seja a gaussiana sem compressão
   $\mathcal{N}(\mu, \sigma^2)$.
    1. Maximize $\mathbb{E}_{a \sim \pi}[Q(s, a)] + \beta H(\pi)$ em relação a $\mu$ e
       $\sigma$. Mostre que o maximizador é a distribuição inclinada
       $e^{Q(s, \cdot)/\beta}/Z$, de modo que a projeção por KL reversa da
       :numref:`subsec_sac-soft-improvement` é exata para essa família.
    1. Mostre que a política ótima perde
       $Q(s, a^\star) - \mathbb{E}_{a \sim \pi}[Q(s, a)] = \beta/2$ para todo
       $h$.
    1. O exercício :exref:`ex_regularized-identifiability`c da
       :numref:`sec_regularized` mostrou, para uma única decisão, que reescalonar
       a recompensa tem o mesmo efeito que dividir o coeficiente de KL pelo
       mesmo fator. Mostre que, em qualquer MDP, multiplicar toda recompensa por
       $k > 0$ produz a mesma política ótima sob a
       :eqref:`eq_maxent_objective` que dividir $\beta$ por $k$. Por que
       um $\beta$ fixo precisa ser reajustado quando mudam as unidades da recompensa?
    1. Faça $\beta \to 0$. O que acontece com $\sigma$? Em $\beta = 0$ e
       $\sigma_\theta = 0$, a perda da :eqref:`eq_sac_actor` torna-se
       $-Q_w\big(s, c \tanh \mu_\theta(s)\big)$, a perda do ator determinístico
       do DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016`. De onde deve vir a
       exploração de tal agente? Como esse limite se relaciona com o exercício
       :exref:`ex_deep-rl-gaussian-score`b da :numref:`sec_deeprl`?
    1. Multiplique toda recompensa por $10$ antes de inseri-la no buffer, mantenha o
       retorno de episódio reportado sem reescalonamento e treine uma semente com
       $\beta = 0.2$ fixo e outra com a temperatura aprendida. Use o item c para
       prever como a entropia da primeira execução e o $\beta$ final da
       segunda se comparam às execuções da :numref:`subsec_sac-entropy`, e em
       seguida verifique. :citet:`Haarnoja.Zhou.Abbeel.ea.2018` mostram a sensibilidade do
       SAC com temperatura fixa à escala da recompensa em sua Figura 3(b).
   :exlabel:`ex_sac-quadratic-critic`

<!--en:71252ca2-->
1. [code] **Entropia da política comprimida.** Sejam
   $u \sim \mathcal{N}(\mu, \sigma^2)$ e $a = c \tanh u$ com $c = 2$, como
   em `SquashedGaussianPolicy`.
    1. Use a :eqref:`eq_tanh_logdet` para mostrar que

       $$H(\pi) = \tfrac{1}{2} \log(2 \pi e \sigma^2) + \mathbb{E}_u\big[\log(1 - \tanh^2 u)\big] + \log c.$$

       Em $\mu = 0$, qual termo cresce com $\sigma$ e qual diminui?
    1. Avalie $H$ em $\mu = 0$ para $\sigma \in \{0.1, 0.3, 1, 3\}$ como uma
       esperança sobre $u$, por Monte Carlo com `log_prob_u` ou por quadratura
       em $u$. Perto de qual valor de $\sigma$ a entropia $H$ atinge seu pico?
       Compare esse pico com $\log 2c$, a entropia da distribuição uniforme em
       $[-c, c]$, que nenhuma densidade nesse intervalo supera.
    1. Construa uma `SquashedGaussianPolicy` recém-inicializada para o
       Pendulum. Estime sua entropia por Monte Carlo com `sample`, tirando a média
       sobre $1{,}000$ estados visitados sob torques uniformemente aleatórios, como no
       aquecimento de `train_sac`. Quão próxima essa estimativa fica do
       valor do item b em $\mu = 0$ e $\sigma = 1$? Quais saídas da
       rede recém-inicializada nesses estados explicam qualquer diferença? Se a perda
       do ator mantivesse apenas seu termo $\beta \log \pi_\theta$, de qual valor
       a trajetória de entropia da :numref:`subsec_sac-entropy` se aproximaria?

    *Adaptado de Berkeley CS 285,
    [Assignment 3](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw3.pdf),
    Seção 3.3.*
   :exlabel:`ex_sac-squashed-entropy`

<!--en:59171369-->
1. **Off-policy sem razões.** O buffer de `train_sac` guarda todas as
   transições de uma execução, inclusive as $1{,}000$ ações uniformemente aleatórias
   do aquecimento, ao passo que a :eqref:`eq_sac_target` e a :eqref:`eq_sac_actor`
   sorteiam ações novas da política atual.
    1. Uma variante de `sac_step` substitui $\tilde{a}'$ pela ação que a
       política coletora escolheu em seguida, em $s'$. O valor de qual política o
       crítico passa então a estimar, e o que o termo
       $-\beta \log \pi_\theta(a' \mid s')$ mede em tal ação? Que razão
       corrigiria o alvo, e por que ela não pode ser calculada a partir desse
       buffer?
    1. Ambas as perdas tiram a média sobre estados sorteados do buffer em vez da
       política atual. A proposição da
       :numref:`subsec_sac-soft-improvement` melhora a política em todo
       estado. Por que a ponderação dos estados não importa quando a maximização
       por estado é exata? Por que ela importa para uma rede de ator de
       capacidade limitada?
   :exlabel:`ex_sac-off-policy-without-ratios`

<!--en:e771d181-->
1. [code] **Força restauradora da jacobiana.** ● Na perda do ator da
   :eqref:`eq_sac_actor`, o termo $\beta \log \pi_\theta$ contém
   $-\beta \log(1 - \tanh^2 u)$ para cada coordenada da ação, com
   $u = \mu_\theta(s) + \sigma_\theta(s) z$.
    1. Use a :eqref:`eq_tanh_logdet_stable` para mostrar que esse termo contribui com
       $2 \beta \tanh(u)\, \partial u / \partial \theta$ para o gradiente da
       perda. Em que direção ele desloca $u$, e quão intenso esse empurrão pode
       se tornar?
    1. Com diferenciação automática em float32, avalie a derivada
       em relação a $u$ da forma estável e da expressão protegida
       `log(1 - tanh(u)**2 + 1e-6)` em $u \in \{3, 5, 7, 10, 20\}$, e
       compare ambas com $-2 \tanh u$. Acima de qual $|u|$ um ator
       treinado com a expressão protegida perde o empurrão do item a?
    1. Remova `logdet` de `log_prob_u`. Mostre que o termo de entropia restante
       altera a perda à taxa de $-\beta/\sigma$ por unidade de $\sigma$ e
       independe de $\mu$. Por que o termo do crítico na perda não consegue conter
       $\sigma$ assim que $u$ satura? Que entropia a trajetória reporta
       se $\sigma$ atingir o limite $e^2$, e como esse valor se compara
       ao limite do exercício :exref:`ex_sac-squashed-entropy`b?
    1. Treine novamente uma semente sem esse termo. Registre a curva de retorno, a
       trajetória de entropia e a verificação por quadratura de `squashed_logp` aplicada
       à densidade modificada. Quais das três leituras revelam o erro?
   :exlabel:`ex_sac-jacobian-force`

<!--en:8fd00e6d-->
1. [code] **Razão de atualização.** As execuções da
   :numref:`subsec_sac-sample-efficiency` realizaram uma e dez atualizações por
   passo de ambiente.
    1. Treine três sementes com `utd=20` por 3000 passos de ambiente, com
       críticos gêmeos e com um crítico único. O cruzamento ocorre mais cedo
       do que com dez atualizações por passo? Repita com `warmup=200`.
    1. Meça os agentes do item a com `calibration`. A diferença do crítico
       único cresce ao passar de dez para vinte atualizações por passo? O mínimo
       gêmeo permanece abaixo ou igual ao retorno realizado?
    1. Conte os passos de gradiente que cada execução realiza antes de cruzar
       $-200$, com uma, dez e vinte atualizações por passo. O que uma razão
       maior entrega em troca de passos de ambiente, e o que limita até onde
       essa troca pode ir?
   :exlabel:`ex_sac-update-ratio`

<!--en:be9a20d9-->
1. [extended] **Ator-crítico suave discreto.** ● Com um conjunto finito de ações,
   a rede de política produz as probabilidades $\pi_\theta(\cdot \mid s)$
   por meio de um softmax, e cada crítico produz um valor por ação, tal como faz a
   rede Q da :numref:`sec_dqn` :cite:`Christodoulou.2019`.
    1. Escreva o alvo do crítico e a perda do ator com as esperanças sobre
       $\tilde{a}'$ e $\tilde{a}$ calculadas de forma exata somando sobre as ações.
       Quais partes de `SquashedGaussianPolicy` deixam de ser necessárias? Por que
       o gradiente do ator não exige mais um crítico diferenciável em relação
       à ação?
    1. Por que o alvo $\bar{H} = -\dim \mathcal{A}$ da temperatura automática
       na :numref:`subsec_sac-temperature` perde o sentido para uma política
       discreta, e em que intervalo deve estar um alvo para
       $|\mathcal{A}|$ ações?
    1. Implemente o método no CartPole com críticos gêmeos e alvos de Polyak,
       e compare seu retorno em função dos passos de ambiente com `train_dqn` da
       :numref:`sec_dqn` usando o mesmo orçamento e as mesmas sementes.
   :exlabel:`ex_sac-discrete`

<!--en:e28a5f88-->
[Discussões](https://d2l.discourse.group/t/36805)

<!--en:dc7582ed-->
Controle Contínuo: DDPG, TD3 e Ator-Crítico Suave<br>**RL de entropia máxima · gradientes por caminho · jacobiana da gaussiana comprimida · críticos gêmeos · temperatura automática · razão atualização-dados**

<!--en:1f6db362-->
::: {.slide title="Por Que o Controle Contínuo Precisa de Replay e Inclinações por Caminho"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:6f63e2a0-->
- **Por que a DQN não se aplica diretamente:** com torques contínuos $u \in [-2, 2]$, avaliar $\max_{u'} Q_w(s', u')$ dentro de cada alvo de Bellman exige resolver um problema de otimização interna a cada passo.

<!--en:6169a044-->
- **Ator por caminho + replay:** mantêm-se o buffer de replay e as redes-alvo da DQN, treinando um ator $\tilde{a}_\theta(s, z)$ para subir diretamente por $\partial Q_w(s, a)/\partial a$ — reduzindo o custo amostral no Pendulum de $\sim 300{,}000$ para $\sim 3{,}000$ passos.

<!--en:df56e321-->
::: {.slide title="Do DDPG e TD3 ao Ator-Crítico Suave (SAC)"}

<!--en:ea151974-->
[Evolução Algorítmica]{.kicker}

<!--en:211a39bd-->
- **DDPG (2016):** ator determinístico $\mu_\theta(s)$ + crítico único $Q_{w^-}$; frágil porque o ator explora picos estreitos de erro do crítico.

<!--en:55a8cd3c-->
- **TD3 (2018):** adiciona **críticos gêmeos** $\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}')$ para eliminar o viés de superestimação da maximização, mas ainda depende de ruído de exploração ad-hoc.

<!--en:ef4f305d-->
- **SAC (2018):** combina críticos gêmeos com um **ator gaussiano comprimido estocástico** e recompensa de entropia máxima $-\beta \log \pi_\theta$.

<!--en:2a328e2a-->
::: {.slide title="O Objetivo de Aprendizado por Reforço de Entropia Máxima"}

<!--en:9b0446a6-->
[RL de Entropia Máxima]{.kicker}

<!--en:e39250ce-->
- **Temperatura $\beta > 0$:** define a taxa de conversão em unidades de recompensa por nat de entropia diferencial $H(\pi) = -\mathbb{E}[\log \pi(a \mid s)]$.

<!--en:b48f45ca-->
- **Crédito de entropia futura:** pagar $\beta H(\pi(\cdot \mid s'))$ dentro do alvo do crítico recompensa ações que levam a estados futuros de alta entropia e múltiplas opções.

<!--en:fb0d5ed6-->
::: {.slide title="Duas Ações à Mão: Valores Suaves Exatos com Uma Amostra"}

<!--en:21490583-->
[Intuição Concreta]{.kicker}

<!--en:2ce78d51-->
Considere um único estado com duas ações de valor $Q = (1, 0)$ na temperatura $\beta = 0.5$. Pela §{sec_regularized}, o ótimo inclinado é $\pi^\star \propto e^{Q/\beta} = (e^2, 1)/(e^2 + 1) = (0.88, 0.12)$ com valor suave $\beta \log(e^2 + 1) = 1.063$:

<!--en:ddd39126-->
**Propriedade de variância zero em $\pi^\star$:** no ótimo inclinado $\pi^\star(a) = e^{Q(a)/\beta}/Z$, a expressão suave $Q(a) - \beta \log \pi^\star(a) = \beta \log Z = 1.063$ assume **exatamente o mesmo valor para toda ação $a$**.

<!--en:a4494992-->
::: {.slide title="Avaliação Suave de Política: Uma Ação Nova no Alvo"}

<!--en:aff7f43d-->
[Avaliação Suave de Política]{.kicker}

<!--en:b94e2eb0-->
- **Zero razões de importância necessárias:** a transição $(s, a, r, s')$ vem do replay, enquanto a continuação $\tilde{a}' \sim \pi_\theta(\cdot \mid s')$ é amostrada *de novo* da política atual.

<!--en:5cce934f-->
- **Garantia de contração:** a avaliação suave exata de política é uma $\gamma$-contração para recompensas e entropias limitadas.

<!--en:0a78767d-->
::: {.slide title="Melhoria Suave de Política via Projeção por KL Reversa"}

<!--en:6e8f02fe-->
[Melhoria Suave de Política]{.kicker}

<!--en:76eb3867-->
Em cada estado $s$, maximizar $\mathbb{E}_{a \sim \pi}[Q_w(s, a)] + \beta H(\pi(\cdot \mid s))$ equivale a minimizar a **divergência KL reversa** até a distribuição de Boltzmann $e^{Q_w(s, \cdot)/\beta} / Z(s)$:

<!--en:72ad1e5b-->
- **Comportamento de busca de modas:** quando $Q_w(s, \cdot)$ tem dois picos separados, minimizar a KL reversa $D_{\textrm{KL}}(\pi_\theta \Vert e^{Q/\beta}/Z)$ penaliza colocar massa de probabilidade no vale entre eles, de modo que uma política unimodal trava de forma limpa em um único pico.

<!--en:52946d31-->
- **Reparametrização (gradiente por caminho):** escrever $\tilde{a}_\theta(s, z) = c \tanh\big(\mu_\theta(s) + \sigma_\theta(s) z\big)$ permite que $\nabla_\theta L_\pi(\theta)$ flua diretamente por $\partial Q_w(s, a) / \partial a$ via regra da cadeia.

<!--en:a9e3f451-->
- **Teorema da melhoria suave de política:** se a projeção por KL reversa em cada estado melhora sobre $\pi_{\textrm{old}}$, então $V^{\pi_{\textrm{new}}}(s) \ge V^{\pi_{\textrm{old}}}(s)$ vale em todos os estados $s$.

<!--en:d66c160e-->
::: {.slide title="Por Que o Corte Rígido Quebra o Gradiente por Caminho"}

<!--en:1a02c719-->
[Ações Contínuas Limitadas]{.kicker}

<!--en:4f72deb8-->
- **Por que o corte rígido falha:** para $|u| > c$, $\frac{d}{du}\textrm{clip}(u, -c, c) = 0$ anula o gradiente por caminho do ator, e acumular massa das caudas em $\pm c$ torna indefinida a densidade contínua $\log \pi(a \mid s)$.

<!--en:35b3cbdc-->
- **Gaussiana comprimida suave:** amostrar $u \sim \mathcal{N}(\mu_\theta(s), \sigma_\theta(s)^2)$ e definir $a = c\tanh(u) \in (-c, c)$ mantém $da/du = c(1 - \tanh^2 u) > 0$ em toda parte.

<!--en:f26f37a7-->
::: {.slide title="A Jacobiana de Mudança de Variáveis da Tanh"}

<!--en:adc8d257-->
[Dedução da Densidade]{.kicker}

<!--en:f135fbf4-->
- Como $a_i = c \tanh(u_i)$ comprime intervalos perto das fronteiras $\pm c$ pelo fator jacobiano $da_i / du_i = c(1 - \tanh^2 u_i)$, a conservação de probabilidade $\pi(a)\,da = \mathcal{N}(u; \mu, \sigma)\,du$ fornece:
  $$\log \pi(a \mid s) = \sum_{i=1}^d \Big[\log \mathcal{N}(u_i; \mu_i, \sigma_i) - \log(1 - \tanh^2 u_i) - \log c\Big]$$

<!--en:699f940c-->
- Perto de $a = \pm 2$, comprimir a cauda superior de $u$ produz um pico de densidade nas fronteiras; omitir a jacobiana ignora esse acúmulo e integra $1.13 \neq 1$.

<!--en:0e9ec8e3-->
::: {.slide title="Implementando a Política Gaussiana Comprimida"}

<!--en:927d2e90-->
[Implementação da Política]{.kicker}

<!--en:99758412-->
`SquashedGaussianPolicy` encapsula um tronco ReLU de 2 camadas e cabeças de média e log-desvio padrão dependentes do estado (`state_std=True`), calculando $\log \pi(a \mid s)$ diretamente do sorteio pré-compressão $u$ sem jamais chamar `arctanh`:

<!--en:cbfb6e63-->
::: {.slide title="Implementando a Política Gaussiana Comprimida (cont.)"}

<!--en:927d2e90-2-->
[Implementação da Política]{.kicker}

<!--en:4e5c3e98-->
A mudança de variáveis: `log_prob_u` avalia o sorteio pré-compressão $u$, e `sample` sorteia uma ação reparametrizada com sua log-probabilidade:

<!--en:6f38d51d-->
::: {.slide title="Implementando a Política Gaussiana Comprimida (atuação)"}

<!--en:927d2e90-3-->
[Implementação da Política]{.kicker}

<!--en:286a115b-->
Atuar no ambiente recebe estados em NumPy: `_draw` amostra $u$ da cabeça com o ruído de `rng`, e `act` o comprime:

<!--en:503b5857-->
::: {.slide title="Implementando a Política Gaussiana Comprimida (atuação, cont.)"}

<!--en:927d2e90-4-->
[Implementação da Política]{.kicker}

<!--en:855b5fe8-->
`act_logp` também retorna $\log \pi(a \mid s)$, e `act_greedy` comprime a média para avaliação:

<!--en:e70decf0-->
::: {.slide title="Log-Determinante Numericamente Estável e Verificação por Quadratura"}

<!--en:16100594-->
[Precisão Numérica]{.kicker}

<!--en:3dbc339e-->
Em `float32`, $\tanh(u)$ arredonda para $1.000000$ quando $|u| \ge 10$, tornando $\log(1 - \tanh^2 u) = -\infty$ (enquanto uma proteção ingênua $+10^{-6}$ trava em $-13.82$ e anula o gradiente restaurador $-2\tanh u$). A reescrita algébrica elimina o cancelamento catastrófico:

<!--en:6b9ddb5d-->
::: {.slide title="Críticos Gêmeos e Redes-Alvo com Média de Polyak"}

<!--en:5dd2ff1d-->
[Arquitetura do Crítico]{.kicker}

<!--en:b5770f1d-->
- **Double-Q cortado (críticos gêmeos):** como um ator que sobe por $\nabla_a Q_w(s, a)$ busca sistematicamente ações superestimadas, o SAC treina dois críticos independentes $Q_{w_1}, Q_{w_2}$ e toma seu **mínimo pontual** tanto no alvo quanto na perda do ator:
  $$y = r + \gamma(1 - \textrm{term})\Big(\min_{j=1,2} Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\Big)$$

<!--en:e060fc71-->
- **Média de Polyak ($\nu = 0.005$):** em vez de saltos abruptos a cada $250$ passos, os pesos-alvo deslizam após cada atualização: $w_j^- \leftarrow \nu w_j + (1 - \nu) w_j^-$ (meia-vida $\ln 2 / \nu \approx 139$ atualizações).

<!--en:15576e8a-->
::: {.slide title="Ajuste Automático de Temperatura via Descida de Gradiente Dual"}

<!--en:c830629f-->
[Restrição de Entropia]{.kicker}

<!--en:3877a89e-->
- **Entropia-alvo $\bar{H} = -\dim(\mathcal{A})$:** impõe $-1.0\text{ nat}$ no Pendulum independentemente da escala da recompensa.

<!--en:654b0ab0-->
- **Malha de realimentação automática:** com $\partial J / \partial \log\beta = \hat{H}_{\textrm{batch}} - \bar{H}$, aleatoriedade excessiva ($\hat{H} > \bar{H}$) reduz $\log\beta$, enquanto entropia estreita ($\hat{H} < \bar{H}$) eleva $\log\beta$.

<!--en:8be8012b-->
::: {.slide title="O Contêiner SoftActorCritic e as Funções de Perda"}

<!--en:d5663700-->
[Componentes Modulares]{.kicker}

<!--en:2dcea2e4-->
`SoftActorCritic` reúne o ator gaussiano comprimido, os críticos gêmeos de valor de ação $Q_{w_1}, Q_{w_2}$ (que recebem a concatenação $[s, a] \in \mathbb{R}^4$), suas cópias-alvo de Polyak e $\log \beta$:

<!--en:556bceaf-->
::: {.slide title="Executando um Passo Completo de Atualização do SAC" layout="tight" only="pytorch"}

<!--en:61ab2693-->
[O Passo de Atualização]{.kicker}

<!--en:51b6823b-->
Cada chamada a `sac_step` ajusta ambos os críticos ao alvo suave compartilhado de mínimo gêmeo $y$, atualiza o ator via gradiente por caminho de $\beta \log \pi_\theta - \min_j Q_{w_j}$, atualiza $\log \beta$ para que a entropia da política acompanhe $\bar{H} = -1$ e interpola as redes-alvo por $\nu = 0.005$:

<!--en:291e231e-->
::: {.slide title="Executando um Passo Completo de Atualização do SAC (cont.)" layout="tight" only="pytorch"}

<!--en:61ab2693-2-->
[O Passo de Atualização]{.kicker}

<!--en:c495f3c8-->
O passo da temperatura ajusta $\log \beta$ para aproximar a entropia da política de seu alvo, e a média de Polyak desloca suavemente os críticos-alvo:

<!--en:2dd30582-->
::: {.slide title="Executando um Passo Completo de Atualização do SAC" layout="tight" only="jax"}

<!--en:61ab2693-3-->
[O Passo de Atualização]{.kicker}

<!--en:51b6823b-2-->
Cada chamada a `sac_step` ajusta ambos os críticos ao alvo suave compartilhado de mínimo gêmeo $y$, atualiza o ator via gradiente por caminho de $\beta \log \pi_\theta - \min_j Q_{w_j}$, atualiza $\log \beta$ para que a entropia da política acompanhe $\bar{H} = -1$ e interpola as redes-alvo por $\nu = 0.005$:

<!--en:31bd7697-->
::: {.slide title="Executando um Passo Completo de Atualização do SAC (cont.)" layout="tight" only="jax"}

<!--en:61ab2693-4-->
[O Passo de Atualização]{.kicker}

<!--en:c495f3c8-2-->
O passo da temperatura ajusta $\log \beta$ para aproximar a entropia da política de seu alvo, e a média de Polyak desloca suavemente os críticos-alvo:

<!--en:1b95cb3b-->
::: {.slide title="O Laço de Treinamento Contínuo Off-Policy"}

<!--en:b0a65151-->
[Laço de Treinamento]{.kicker}

<!--en:c1aad572-->
Após `warmup = 1000` passos uniformemente aleatórios, `train_sac` executa `utd` (**razão atualização-dados**) passos de gradiente por passo de ambiente — permitindo trocar computação por interação no mundo real:

<!--en:db5e9a83-->
::: {.slide title="O Laço de Treinamento Contínuo Off-Policy (cont.)"}

<!--en:b0a65151-2-->
[Laço de Treinamento]{.kicker}

<!--en:d6de6c4d-->
Cada passo de ambiente escolhe uma ação (uniformemente durante o aquecimento), armazena a transição e executa `utd` atualizações; o fim do episódio reporta retorno, entropia e $\beta$:

<!--en:87ff1839-->
::: {.slide title="Eficiência Amostral no Pendulum: UTD 1 vs. UTD 10"}

<!--en:a7187495-->
[Eficiência Amostral]{.kicker}

<!--en:b12ed616-->
- **1 atualização por passo (`UTD 1`):** cruza $-200$ em **$5{,}400$ a $11{,}200$ passos** ao longo de 20 sementes ($5{,}400$–$6{,}600$ nas três mostradas) — quase $50\times$ menos passos que o REINFORCE.

<!--en:d96b3565-->
- **10 atualizações por passo (`UTD 10`):** cruza $-200$ em **$2{,}400$ a $4{,}000$ passos** ao longo de 20 sementes ($2{,}400$–$2{,}600$ nas três mostradas, perto do piso de $2{,}000$ passos de aquecimento + janela), pagando $\sim 3\times$ mais passos de gradiente até o cruzamento.

<!--en:089ce766-->
::: {.slide title="Diagnosticando a Queda Inicial do Retorno: Amortecer Antes de Impulsionar"}

<!--en:0ef4395b-->
[Análise Comportamental]{.kicker}

<!--en:3782b1e8-->
Por que os retornos caem de $-1{,}200$ da política aleatória para $-1{,}700$ por volta do passo $2{,}000$ antes de subirem para $-170$? Comparar o ator em $2{,}000$ passos contra três controladores analíticos explica a queda:

<!--en:0d4228ff-->
**Fase míope de amortecimento:** em $2{,}000$ passos, o crítico jovem propagou recompensas apenas alguns passos à frente, onde reduzir o custo de velocidade angular $0.1\dot\vartheta^2$ domina. O ator, portanto, **amortece o movimento** ($|\dot\vartheta| < 1\text{ rad/s}$), deixando o pêndulo parado embaixo ($\cos\vartheta \approx -0.93$, custando $\pi^2 \approx 9.9$ por passo) até que o valor de múltiplos passos da subida se propague.

<!--en:3d5c2b80-->
::: {.slide title="Dinâmica da Entropia da Política: Beta Aprendido vs. Fixo"}

<!--en:9e35e966-->
[Trajetória da Entropia]{.kicker}

<!--en:ff697da5-->
- **$\beta$ aprendido (azul):** conduz suavemente a entropia da política de cerca de $+1.3\text{ nats}$ até o alvo $\bar{H} = -1.0\text{ nat}$ e a mantém estável a partir de $15{,}000$ passos.

<!--en:9c5bcf97-->
- **$\beta = 0.2$ fixo (laranja):** a entropia cai alguns décimos de nat abaixo de zero durante o aprendizado da subida e depois **volta a subir** assim que o equilíbrio é dominado — pois um crítico no equilíbrio tem curvatura plana $h$, e a variância gaussiana ótima de um crítico quadrático escala como $\sigma^2 = \beta / h$.

<!--en:24f4b275-->
::: {.slide title="Trajetória Dual da Temperatura e Custo de Amostragem" layout="tight"}

<!--en:ebde68c7-->
[Temperatura e Avaliação]{.kicker}

<!--en:a8e6633d-->
- **Decaimento log-linear:** enquanto $\hat{H} > -1$, o Adam reduz $\log \beta$ pela sua taxa de aprendizado $\approx 3 \times 10^{-4}$ por atualização, coincidindo com a previsão $e^{-1.8} \approx 0.17$ em $6{,}000$ atualizações ($7\text{k}$ passos de ambiente) antes de estabilizar perto de $0.03$.

<!--en:8a2dbc78-->
::: {.slide title="Trajetória Dual da Temperatura e Custo de Amostragem (cont.)" layout="tight"}

<!--en:ebde68c7-2-->
[Temperatura e Avaliação]{.kicker}

<!--en:7d15b2bb-->
- **Exploração sem custo na convergência:** avaliar a ação média determinística $c\tanh\mu_\theta(s)$ vs. amostragem estocástica mostra que a dispersão dependente do estado custa no máximo $\sim 10$ pontos de retorno.

<!--en:69256d1a-->
::: {.slide title="Calibração do Crítico: Mínimo Gêmeo vs. Crítico Único"}

<!--en:b9106305-->
[Calibração de Valor]{.kicker}

<!--en:6d78db23-->
Comparar a previsão no estado inicial $\min_j Q_{w_j}(s_0, a_0)$ com o retorno suave descontado realizado em 200 passos $\sum_{t=0}^{199} \gamma^t (r_t - \beta \log \pi_\theta(a_t \mid s_t))$ revela o que o mínimo dos críticos gêmeos evita:

<!--en:2ef729ed-->
Embora ambos atinjam $-200$ no Pendulum, o **crítico único superestima sistematicamente** o verdadeiro retorno suave em quase toda semente, enquanto o **mínimo gêmeo** fica abaixo do retorno realizado em quase toda execução (no máximo alguns pontos acima).

<!--en:b104f0fc-->
::: {.slide title="Teste de Conceitos: Limites, Curvatura e Forças Jacobianas"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:29bcd7d9-->
Teste sua compreensão da mecânica matemática do SAC:

<!--en:a43955d3-->
1. **Limite determinístico:** ao definir tanto a temperatura $\beta = 0$ quanto o desvio padrão da política $\sigma_\theta = 0$ na perda do ator e no alvo de críticos gêmeos do SAC, qual algoritmo é recuperado e como ele precisa explorar?

<!--en:a1fcfdf0-->
2. **Reescalonamento da recompensa:** ao multiplicar todas as recompensas do Pendulum por $10$, como $\beta$ deve mudar para deixar a política ótima exata $\pi^\star$ inalterada, e como o ajuste automático de temperatura responde?

<!--en:f67053a0-->
3. **Força restauradora jacobiana:** usando $\log(1 - \tanh^2 u) = 2(\log 2 - u - \operatorname{softplus}(-2u))$, quanto vale $\frac{\partial}{\partial u}\big[-\beta \log(1 - \tanh^2 u)\big]$ na perda do ator, e o que acontece ao usar a fórmula protegida $\log(1 - \tanh^2 u + 10^{-6})$ em $u = 12$ em `float32`?

<!--en:557b98b6-->
**Respostas:**

<!--en:7ecb603d-->
1. A perda do ator reduz-se a $-\min_{j=1,2} Q_{w_j}(s, c\tanh\mu_\theta(s))$: **o DDPG com os críticos gêmeos do TD3**. Como a política é determinística, é preciso adicionar ruído externo às ações durante a coleta.

<!--en:aad6789f-->
2. Reescalonar $r \to 10r$ exige **$\beta \to 10\beta$** para manter $r/\beta$ invariante; o ajuste automático de temperatura estabiliza sozinho em um $\beta$ $10\times$ maior porque $\partial J(\beta)/\partial \log\beta = \hat{H} - \bar{H}$ depende apenas da entropia.

<!--en:a69fac6c-->
3. A derivada exata é **$+2\beta \tanh(u)$**, que puxa ativações pré-compressão saturadas $u$ de volta para $0$; em `float32` em $u = 12$, $1 - \tanh^2(12)$ sofre underflow para $0$, anulando a derivada da fórmula protegida para **$0$**.

<!--en:b0e32c95-->
::: {.slide title="Resumo: Componentes e Papéis do Ator-Crítico Suave"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:a0b98ceb-->
| Componente do SAC | Expressão matemática | Problema resolvido | Efeito medido no Pendulum |

<!--en:1fe5cca1-->
| **Alvo suave do crítico** | $r + \gamma(1-\textrm{term})\big(\min_j Q_{w_j^-}(s', \tilde{a}') - \beta \log \pi_\theta(\tilde{a}' \mid s')\big)$ | Estimação off-policy de valor sem razões de importância | Avalia recompensa + entropia futura a partir de 1 novo sorteio $\tilde{a}'$ |

<!--en:946fa5b5-->
| **Perda do ator por caminho** | $\mathbb{E}_{s, z}\big[\beta \log \pi_\theta(\tilde{a}_\theta \mid s) - \min_j Q_{w_j}(s, \tilde{a}_\theta)\big]$ | Alta variância de gradientes de função escore | Inclinação direta $\partial Q / \partial a$; $\sim 50\times$ menos passos que o REINFORCE |

<!--en:cb175832-->
| **Log-det jacobiano da tanh** | $-2\big(\log 2 - u - \operatorname{softplus}(-2u)\big) - \log c$ | Densidade indefinida e gradientes mortos do corte rígido | Densidade integra $1.000000$ sem underflow em `float32` |

<!--en:3cf2f648-->
| **Críticos gêmeos + Polyak** | $\min(Q_{w_1^-}, Q_{w_2^-})$, $w_j^- \leftarrow 0.005 w_j + 0.995 w_j^-$ | Viés contínuo de maximização quando o ator sobe $Q$ | Mantém valores suaves previstos abaixo ou iguais aos retornos realizados em quase toda execução |

<!--en:55257f7e-->
| **Temperatura dual ($\beta$)** | $\min_{\log\beta} -\log\beta\, \mathbb{E}[\log \pi_\theta(a \mid s) + \bar{H}]$ | Sensibilidade de $\beta$ fixo à escala da recompensa e à curvatura do crítico | Trava a entropia da política em $\bar{H} = -1\text{ nat}$ conforme o crítico se achata |
