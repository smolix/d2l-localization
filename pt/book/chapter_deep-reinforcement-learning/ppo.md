<!--en:ce329911-->
# Regiões de Confiança e Otimização Proximal de Política

<!--en:25d8cdf3-->
Os agentes da :numref:`sec_deeprl` e da :numref:`sec_actorcritic` coletam oito episódios, dão um passo de gradiente e descartam o lote. Depois que o agente equilibra bem a haste, esses oito episódios representam quatro mil passos de experiência, e tudo isso alimenta uma única atualização. O passo também é desprotegido. Nada impede que uma atualização grande desloque muito a política, e o lote seguinte passa então a ser coletado por qualquer política que essa atualização tenha produzido. Podemos dar vários passos em um único lote, e até onde eles podem ir?

<!--en:c14d7554-->
A resposta começa com um fato sobre parâmetros. Uma mesma variação nos parâmetros pode deixar o comportamento de uma política quase inalterado ou mudá-lo por completo, dependendo de onde parte, de modo que um tamanho de passo no espaço de parâmetros não controla a grandeza que importa: a mudança no comportamento. Em 2015, John Schulman e colegas fizeram dessa mudança o objeto de controle. A otimização de política por região de confiança (TRPO) limita a divergência entre as distribuições de ações antiga e nova nos estados visitados, guiada por um teorema sobre quanta melhoria um passo assim garante :cite:`Schulman.Levine.Abbeel.ea.2015`. Dois anos depois, a otimização proximal de política (PPO) substituiu a restrição por um objetivo cortado que qualquer otimizador por gradiente pode executar :cite:`Schulman.Wolski.Dhariwal.ea.2017`. O PPO tornou-se o método padrão de gradiente de política, de robôs simulados ao ajuste fino de modelos de linguagem com feedback humano :cite:`ouyang2022training`.

<!--en:4bd21aa9-->
Esta seção constrói ambos. Uma política de duas ações mostra por que a distância entre parâmetros é a grandeza errada. Uma mudança de medida permite então que um lote coletado pela política antiga avalie uma política nova, de forma exata porém com variância crescente com o comprimento do episódio, e manter apenas uma razão por passo torna o reuso viável. Um lema curto explicita o que essa aproximação deixa de fora; o TRPO limita o erro e o PPO o corta. No CartPole, medimos em seguida quantos passos de ambiente o reuso economiza, o que dá errado sem o corte e quais números acompanhar enquanto uma política é treinada.

<!--en:3cf86ce2-->
`torch.set_num_threads(1)` impede o PyTorch de espalhar os pequenos produtos matriciais dessas redes por muitos núcleos, o que apenas os deixaria mais lentos.

<!--en:f0b46d65-->
## Espaço de Parâmetros versus Espaço de Políticas

<!--en:68a69362-->
Como atualizamos os parâmetros da política, convém perguntar o que uma atualização nos parâmetros faz à própria política. Uma família de políticas com um único parâmetro $\theta$ e duas ações responde a isso; o exemplo vem das aulas de Joshua Achiam sobre otimização de políticas :cite:`Achiam.2017`. Seja

<!--en:06fce596-->
Tomemos duas atualizações de parâmetros de mesmo tamanho, $\Delta\theta = 2$, a partir de dois pontos iniciais diferentes:

<!--en:41f12ca0-->
A primeira atualização leva o agente da indiferença entre as duas ações a uma forte preferência por uma delas. A segunda não muda nada que um observador do agente pudesse detectar. A inclinação do mapa que leva do parâmetro à política explica o motivo: $\sigma'(\theta)=\sigma(\theta)(1-\sigma(\theta))$ vale $0.25$ em $\theta=0$ e cerca de $0.0025$ em $\theta=6$. A :numref:`fig_rl-policy-vs-parameter` ilustra ambas as atualizações.

<!--en:439d7b8b-->
![Duas atualizações de parâmetros de mesmo tamanho, $\Delta\theta = 2$. Esquerda: o mapa $\pi_\theta(a{=}1) = \sigma(\theta)$ com ambas as atualizações e as inclinações em seus pontos iniciais. Direita: as duas distribuições de ações antes e depois de cada atualização.](../img/mdl-rl-policy-vs-parameter.svg)

<!--en:69ba2222-->
Essa diferença torna o treinamento on-policy frágil. Uma grande atualização ruidosa perto de $\theta=0$ pode empurrar a política para a saturação. Ali, a ação frequentemente escolhida tem escore quase nulo, $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(\theta) \approx 0.0025$ em $\theta = 6$, enquanto a outra ação tem escore próximo de $-1$, mas é amostrada uma vez a cada quatrocentos passos. Lotes on-policy posteriores trazem então evidência insuficiente para reverter a atualização. Um limite no comprimento euclidiano do passo de parâmetros não impede isso, porque o mesmo comprimento é inofensivo em $\theta = 6$ e drástico em $\theta = 0$.

<!--en:228f8a52-->
Uma atualização deve, portanto, limitar uma distância entre políticas em vez de uma distância entre parâmetros. Dentro desse limite, o otimizador pode dar um passo longo nos parâmetros onde ele muda pouco a política e, como veremos, pode dar vários passos sobre o mesmo lote.

<!--en:75835b54-->
## Amostragem por Importância

<!--en:e8f55151-->
### A Mudança de Medida

<!--en:cf9be377-->
Todo estimador desde a :numref:`sec_policygradient` usou trajetórias amostradas da política atual, de modo que um lote se tornava inútil após um único passo de gradiente. Suponha, em vez disso, que o lote tenha sido coletado por uma política anterior $\pi_{\theta_{\textrm{old}}}$. Ele ainda pode nos dizer quão bem uma política atualizada $\pi_\theta$ se sai?

<!--en:3430e6e4-->
A amostragem por importância dá uma resposta exata. Para qualquer função $f$ de trajetórias,

<!--en:c2e5ddd8-->
válida sempre que toda trajetória que a política nova possa produzir tiver probabilidade positiva sob a antiga. Políticas softmax satisfazem essa condição, pois nunca atribuem probabilidade zero a uma ação. Aplicada com $f = R$, o retorno, a identidade reescreve o objetivo como uma esperança sob a política *antiga*:

<!--en:76377c36-->
Assim, dados da política antiga, com cada trajetória ponderada por sua razão de verossimilhança, estimam sem viés o retorno da política nova. A probabilidade de uma trajetória é o produto da probabilidade do estado inicial, das probabilidades de ação da política e das probabilidades de transição do ambiente, como na :numref:`sec_policygradient`. Na razão, tudo exceto a política se cancela, de modo que o peso não exige modelo do ambiente:

<!--en:f9631363-->
### O Produto Explosivo

<!--en:1d382c4e-->
O estimador é não viesado, mas sua variância cresce com o comprimento do episódio. Considere uma política que ignora o estado, coleta dados com $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ e é avaliada em $\pi_\theta = (0.6, 0.4)$. Cada fator da :eqref:`eq_traj_ratio` vale $1.2$ ou $0.8$ com igual probabilidade, de modo que sua média é $1$ e sua média quadrática é $(1.44 + 0.64)/2 = 1.04$. Os fatores de passos distintos são independentes, logo o peso da trajetória $W_T$ em um episódio de $T$ passos tem média $1$ e variância

<!--en:678133ff-->
que vale cerca de $0.5$ para $T = 10$, cerca de $50$ para $T = 100$ e cerca de $3 \times 10^8$ para os $500$ passos do CartPole. Uma política que difere da política dos dados em dez pontos percentuais por decisão não pode, portanto, ser avaliada a partir de episódios inteiros do CartPole: um punhado de trajetórias com pesos enormes decide a estimativa.

<!--en:d612b3c6-->
### O Objetivo Substituto por Passo

<!--en:c1d6140a-->
A recompensa no passo $t$ depende apenas das ações tomadas até o passo $t$, de modo que a correção exata precisa apenas das razões $\rho_0 \cdots \rho_t$ para essa recompensa, em que

<!--en:f159741f-->
O produto $\rho_0 \cdots \rho_{t-1}$ das razões anteriores corrige os estados: ele transforma a distribuição de $s_t$ sob a política antiga na distribuição sob a política nova. Descartá-lo, mantendo apenas $\rho_t$ para a ação em $s_t$, produz um peso cuja variância não cresce mais com $t$. Essa única aproximação avalia as ações da política nova nos estados da política antiga. Com uma estimativa de vantagem $\hat{A}_t^i$ para o passo $t$ da trajetória $i$, o *objetivo substituto* (surrogate objective) resultante tira a média sobre todos os $N = \sum_i T_i$ passos de um lote de $n$ trajetórias:

<!--en:501820c4-->
A média sobre passos, em vez de sobre trajetórias, é o que o código calcula, e faz da restrição de divergência abaixo uma média sobre estados. Em $\theta = \theta_{\textrm{old}}$, toda razão vale um e $\nabla_\theta \rho_t = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$, de modo que o gradiente de $\hat{L}$ ali aponta na mesma direção do estimador da :numref:`sec_baselines`: cada escore ponderado por sua vantagem, com o fator $\gamma^t$ omitido, como fizeram todas as implementações desde então. Com vantagens padronizadas para média zero, $\hat{L}(\theta_{\textrm{old}}) = 0$ exatamente. Longe de $\theta_{\textrm{old}}$, o objetivo substituto torna-se menos preciso, e a próxima pergunta é até onde se pode confiar nele.

<!--en:7422edf9-->
## Regiões de Confiança

<!--en:4d13198d-->
### O Lema da Diferença de Desempenho

<!--en:34b34a38-->
O objetivo substituto avalia as ações da nova política nos estados da política antiga. Para ver o que essa substituição altera, comparamos os dois retornos de forma exata. Escreva $A^{\textrm{old}}(s,a)=Q^{\pi_{\theta_{\textrm{old}}}}(s,a)-V^{\pi_{\theta_{\textrm{old}}}}(s)$ para a vantagem da política antiga: o quanto a ação $a$ é melhor do que a média da política antiga em $s$, quando a política antiga age em seguida. O lema a seguir vale para episódios que terminam em um estado terminal e para tarefas contínuas com $\gamma < 1$. Nossas execuções no CartPole fazem bootstrap no limite de tempo de 500 passos, como na :numref:`sec_deeprl`, de modo que o objetivo que elas otimizam é o contínuo.

<!--en:5b04c238-->
**Proposição** (lema da diferença de desempenho, :citet:`Kakade.Langford.2002`).

<!--en:bd822cb5-->
**Demonstração.** Escreva $V$ para $V^{\pi_{\theta_{\textrm{old}}}}$. Ao longo de qualquer trajetória, a soma $\sum_t \gamma^t \big( r_t + \gamma V(s_{t+1}) - V(s_t) \big)$ é telescópica: os termos internos de $V$ se cancelam aos pares, e o último vale zero em um estado terminal ou se anula quando $t \to \infty$ para $\gamma < 1$. O que resta é $R(\tau) - V(s_0)$. Agora tome a esperança sob $\tau \sim P(\cdot;\, \theta)$. Dado $(s_t, a_t)$, a esperança de $r_t + \gamma V(s_{t+1})$ sobre o próximo estado é $Q^{\pi_{\theta_{\textrm{old}}}}(s_t, a_t)$, pela equação de Bellman da política antiga, de modo que o termo no passo $t$ se torna $\gamma^t\, \mathbb{E}\big[ A^{\textrm{old}}(s_t, a_t) \big]$. Do outro lado, $\mathbb{E}[R(\tau)] = J(\theta)$, e $\mathbb{E}[V(s_0)] = J(\theta_{\textrm{old}})$ porque ambas as políticas sorteiam $s_0$ da mesma distribuição inicial. $\blacksquare$

<!--en:f63c44e4-->
O lema afirma que a nova política melhora pelas vantagens da política antiga, somadas ao longo das próprias trajetórias da nova política. Agrupar seus termos por estado torna exata a comparação com o substituto. Seja $d^{\pi}_\gamma(s) = (1 - \gamma) \sum_{t \geq 0} \gamma^t \Pr(s_t = s)$ a distribuição descontada de ocupação de estados da :numref:`sec_policygradient`, isto é, a distribuição dos estados que uma política visita com o passo $t$ ponderado por $\gamma^t$. Então

<!--en:48b5d6d8-->
O substituto calcula essa soma com a ocupação da política antiga $d^{\pi_{\theta_{\textrm{old}}}}_\gamma$ no lugar da ocupação da nova; essa substituição é seu único erro. O erro depende do quanto a distribuição de estados se desloca, e isso depende do quanto a política muda, não da distância percorrida pelos parâmetros.

<!--en:ca147fd1-->
### O Limite de Melhoria Monotônica

<!--en:2baeefc1-->
Substituir a ocupação na última expressão exibida define a versão populacional do substituto,

<!--en:38aa694e-->
da qual $\hat{L}$ é a estimativa amostrada, sem o fator $\gamma^t$. Como a vantagem da política antiga tem média zero em todo estado, $\bar{L}(\theta_{\textrm{old}}) = 0$. Até onde $\theta$ pode se deslocar antes que $\bar{L}$ deixe de prever a melhoria? A resposta é um limite em função da maior mudança da distribuição de ações em qualquer estado.

<!--en:a20fa4d2-->
**Proposição** (:citet:`Kakade.Langford.2002,Schulman.Levine.Abbeel.ea.2015`). *Para $\gamma < 1$ e $A_{\max} = \max_{s, a} \lvert A^{\textrm{old}}(s, a) \rvert$,*

<!--en:0fc7cfe6-->
O substituto está correto a menos de uma penalidade proporcional à maior divergência de Kullback–Leibler entre as distribuições de ações antiga e nova em qualquer estado. O exercício :exref:`ex_ppo-monotonic-bound` o deduz executando as duas políticas lado a lado com ações acopladas. Ambos os lados do limite são iguais a $J(\theta_{\textrm{old}})$ em $\theta = \theta_{\textrm{old}}$, de modo que qualquer passo que eleve o lado direito eleva o retorno verdadeiro: maximizar o limite produz melhoria monotônica. A constante é grande demais para ser usada diretamente. Em $\gamma = 0.99$, ela vale $4 \cdot 0.99 / 0.01^2 \approx 40{,}000$ vezes $A_{\max}$, portanto os passos que ela certifica são minúsculos.

<!--en:0d569316-->
O TRPO preserva a forma do limite e substitui suas partes por quantidades que um lote pode estimar. Ele maximiza o substituto amostrado sujeito a um orçamento $\Delta_{\textrm{KL}}$ sobre a divergência média nos estados do lote,

<!--en:eb80cf46-->
com uma média no lugar do máximo sobre todos os estados e um orçamento escolhido, tipicamente $\Delta_{\textrm{KL}} = 0.01$, no lugar do coeficiente conservador. Ele resolve esse problema com um método de segunda ordem, que o exercício :exref:`ex_ppo-trpo` constrói a partir das peças desta seção. A :numref:`fig_rl_trust_region` mostra por que a restrição vive no espaço de políticas.

<!--en:31207e00-->
![Delimitando uma atualização de política. Esquerda: o substituto $L$ é tangente ao objetivo verdadeiro $J$ em $\theta_{\textrm{old}}$, mas perde precisão após uma grande mudança de política. O maximizador irrestrito de $L$ reduz $J$ de $0.82$ para $-0.38$, enquanto o melhor ponto dentro da região de confiança sombreada, $D_{\textrm{KL}} \leq \Delta_{\textrm{KL}}$ (para um único parâmetro, um intervalo $\theta_{\textrm{old}} \pm \delta$), o eleva para $1.52$. Direita: para uma política softmax de três ações, a aproximação de segunda ordem $\frac{1}{2}\Delta\theta^\top F \Delta\theta \leq 0.02$ da restrição de divergência, em que $F$ é a hessiana da divergência em $\theta_{\textrm{old}}$, é uma elipse no espaço de parâmetros. Dois passos de parâmetros de mesmo comprimento euclidiano alteram a política por divergências de $0.009$ e $0.062$: a mesma distância nos parâmetros desloca a política cerca de sete vezes mais em uma direção do que na outra.](../img/mdl-rl-trust-region.svg)

<!--en:95644032-->
### O Objetivo Cortado

<!--en:878c8786-->
O PPO substitui o problema restrito de segunda ordem por um objetivo de primeira ordem com um limite embutido. Ele não corta as razões em si; ele deixa de recompensar uma amostra assim que sua razão ultrapassa uma faixa de semilargura $\epsilon_{\textrm{clip}}$ em torno de um:

<!--en:53fcda75-->
Considere uma amostra. Se $\hat{A}_t > 0$, sua contribuição cresce com $\rho_t$ apenas até $\rho_t = 1+\epsilon_{\textrm{clip}}$; além disso, o termo cortado é o menor e seu gradiente é zero. Se $\hat{A}_t < 0$, o limiar é $1-\epsilon_{\textrm{clip}}$. Com o valor usual $\epsilon_{\textrm{clip}} = 0.2$ e uma ação que a política antiga escolheu com probabilidade $0.5$, uma amostra com vantagem positiva deixa de recompensar a atualização assim que a nova política atribui probabilidade $0.6$ a essa ação; com vantagem negativa, assim que a probabilidade cai para $0.4$. O mínimo torna o limite unilateral: uma mudança que reduza o objetivo é sempre contabilizada, enquanto um avanço adicional na direção favorável não acrescenta nada. A :numref:`fig_rl_ppo_clip` traça a contribuição de uma amostra para ambos os sinais da vantagem.

<!--en:743066ec-->
![Contribuição de uma amostra ao objetivo cortado da :eqref:`eq_ppo_clip` em função da razão $\rho_t$. Para vantagem positiva, ela para de crescer acima de $1+\epsilon_{\textrm{clip}}$; para vantagem negativa, para de crescer abaixo de $1-\epsilon_{\textrm{clip}}$. Do outro lado de um, o mínimo mantém o termo sem corte, de modo que uma mudança que reduza o objetivo nunca é ocultada.](../img/mdl-rl-ppo-clip.svg)

<!--en:e2ff6f49-->
Como a razão em si não é cortada, ela ainda pode sair da faixa, por dois motivos. Todas as amostras compartilham os parâmetros da rede, de modo que um passo dado para uma amostra desloca as razões das demais; além disso, o momentum do Adam continua movendo os parâmetros por alguns passos depois que o gradiente de uma amostra se torna zero. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` mediram que as razões do PPO de fato saem da faixa e que sua divergência por atualização não permanece abaixo de nenhum orçamento fixo. O corte é, portanto, um incentivo e não uma restrição e, diferentemente da :eqref:`eq_trpo_bound`, não garante melhoria alguma. O que ele permite são várias passagens de otimização sobre um mesmo lote sem recompensar mudanças cada vez maiores nas probabilidades individuais das ações.

<!--en:726a1fb3-->
### O Bônus de Entropia

<!--en:a43e13bd-->
As implementações costumam adicionar um pequeno *bônus de entropia*, um peso `entropy_coef` multiplicado pela entropia média das distribuições de ações nos estados do lote. O bônus afasta as probabilidades de zero e de um, onde, como no exemplo de duas ações, a ação escolhida com frequência tem escore pequeno e a recuperação é lenta. A entropia de uma distribuição sobre $K$ ações é $\log K$ menos sua divergência em relação à distribuição uniforme, de modo que o bônus é uma penalidade sobre a distância até a política uniforme.

<!--en:aecbe0d2-->
## PPO na Prática

<!--en:36893fe2-->
### A Estimativa de Vantagem

<!--en:ccf059a6-->
Qualquer estimativa de vantagem pode ocupar o lugar de $\hat{A}$ na :eqref:`eq_ppo_clip`. Usamos a estimativa da vantagem generalizada (GAE) da :numref:`sec_actorcritic`: `Batch.gae` soma os erros TD $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ do crítico de trás para a frente ao longo de cada episódio com pesos $(\gamma\lambda)^k$, e $\lambda$ define o quão adiante cada vantagem olha. Aquela seção constatou que o erro dessa estimativa é menor perto de $\lambda = 0.9$ a $0.95$; $0.95$ também é a configuração do artigo do PPO. As vantagens são calculadas com o crítico tal como ele está antes de ser ajustado ao lote, seguindo a ordem do artigo da GAE :cite:`Schulman.Moritz.Levine.ea.2016`. A função `td_weight` da :numref:`sec_actorcritic` usava a ordem oposta, porque o peso do seu ator era o erro TD de um passo, que depende inteiramente do crítico. Em $\lambda = 0.95$, a vantagem consiste sobretudo nas próprias recompensas amostradas do lote e depende pouco do crítico, de modo que a ordem não altera nenhum resultado desta seção, e seguimos o artigo.

<!--en:fc2afe82-->
### A Implementação

<!--en:0502771f-->
Mantemos a configuração do CartPole da :numref:`sec_actorcritic`. O agente é `ActorCritic.mlp(4, 2)` da :numref:`sec_deeprl`: uma rede de política e uma rede de valor, cada uma com uma camada oculta de 64 unidades tanh e seu próprio otimizador Adam com taxa de aprendizado $10^{-2}$. Cada atualização coleta um lote de oito episódios, e o crítico executa `critic_steps = 20` passagens de regressão sobre ele. Três hiperparâmetros são novos: `num_epochs = 20` passagens do ator sobre cada lote, a semilargura `epsilon_clip = 0.2` da faixa e o peso de entropia `entropy_coef = 0.01`. Vinte passagens também é a configuração para o CartPole no RL Baselines3 Zoo :cite:`Raffin.Hill.Gleave.ea.2021`, mas a taxa de aprendizado lá é $10^{-3}$, dez vezes menor que a nossa. Com a nossa taxa, cada passagem desloca bastante a política, o que acelera o treinamento e cria exatamente o regime em que o corte faz diferença; a ablação abaixo mostra o que acontece sem ele.

<!--en:7d59fd5a-->
O objetivo por amostra é passado para a atualização como uma função. `clipped_surrogate` corresponde à :eqref:`eq_ppo_clip`, e `plain_surrogate`, apenas o termo $\rho_t \hat{A}_t$, serve para a ablação abaixo; ambos recebem a semilargura $\epsilon_{\textrm{clip}}$ da faixa, que apenas o primeiro utiliza.

<!--en:2f629dc2-->
`ppo_epochs` recebe os estados e as ações de um lote junto com as duas quantidades congeladas antes da reutilização: as vantagens e as log-probabilidades `logp_old` da política coletora. Ela executa `num_epochs` passos do otimizador do ator `opt_pi` sobre o substituto médio com sinal trocado menos o bônus de entropia. A entropia precisa da distribuição inteira em cada estado, por isso a atualização calcula o log-softmax sobre todas as ações uma única vez e lê $\log\pi_\theta(a_t \mid s_t)$ a partir dele. Antes de cada passagem, ela registra uma linha de diagnósticos: a fração de razões fora da faixa, a média amostral de $\log\pi_{\theta_{\textrm{old}}}-\log\pi_\theta$ e a entropia média. O segundo número é chamado de *KL aproximada*: sua esperança sob a política antiga é a divergência $D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$ nos estados visitados, embora em um lote finito ela possa resultar negativa. Como a linha é registrada antes da passagem, a primeira linha é sempre zero, zero e a entropia da política antiga.

<!--en:cbb82714-->
`ppo_epochs` preenche o lote até um comprimento fixo de bucket com `d2l.padded` (:numref:`sec_utils`), que também retorna uma máscara das linhas reais; `_ppo_step` exclui as linhas preenchidas de todas as médias, de modo que o passo compilado seja reutilizado entre lotes de comprimentos diferentes. O substituto é um argumento estático do passo compilado, portanto cada um dos dois substitutos é compilado uma única vez. Os diagnósticos permanecem no dispositivo até que todas as passagens terminem.

<!--en:7545b5cc-->
O laço de treinamento é o laço ator-crítico da :numref:`sec_actorcritic`, com seu passo único do ator substituído por `ppo_epochs` e as vantagens calculadas antes das passagens do crítico. `rollout` joga oito episódios em um `Batch`. Em seguida, o laço calcula as vantagens com `Batch.gae` e o crítico atual, padronizando-as sobre o lote com `standardize`. Ele também lê `logp_old` com `log_prob_np`, que retorna $\log \pi(a \mid s)$ para estados e ações dados na forma de um array do NumPy. Depois, o crítico executa suas passagens de regressão em direção ao alvo de retorno $\lambda$ com `Batch.lambda_return` da :numref:`sec_actorcritic` e `fit_value` da :numref:`sec_deeprl` e, por fim, o ator executa suas passagens. Cada atualização produz os passos de ambiente gastos até então e o retorno médio do lote. Os diagnósticos de cada lote vão para uma lista `diag` passada pelo chamador; `CLIPPED`, `KL` e `ENTROPY` nomeiam suas três colunas.

<!--en:41160d5f-->
### Reutilização em Função dos Passos de Ambiente

<!--en:6d439b61-->
Quantos passos de ambiente a reutilização economiza? Treinamos o PPO cortado com uma, quatro e vinte passagens por lote, em oito sementes cada, interrompemos cada execução assim que ela gasta 50 000 passos de ambiente e traçamos o retorno médio do lote em função dos passos gastos até o momento. Com uma única passagem, toda razão é igual a um e o corte nunca atua, de modo que essa condição fica próxima da varredura de $\lambda$ da :numref:`sec_actorcritic`, com um bônus de entropia, sem teto sobre o gradiente e com as vantagens calculadas antes das passagens do crítico. Como lá, `d2l.on_grid` posiciona cada execução em uma grade comum de passos. Essas execuções não precisam de diagnósticos, então cada uma recebe uma lista vazia.

<!--en:9fc59f93-->
Traçar as curvas interpoladas de retorno em `reuse` contra `grid` mostra como a reutilização de lotes troca passagens extras de gradiente por menos interações com o ambiente:

<!--en:6af2adfb-->
Reutilizar cada lote por quatro épocas atinge o teto em cerca de metade dos passos de ambiente necessários para uma época — aproximadamente 25 000 contra 50 000 ou mais — e em cerca de metade das atualizações; dentro do orçamento de 50 000 passos, a mediana de uma época fica logo abaixo do teto. Avançar para vinte épocas muda pouco em comparação, e nenhuma execução cortada colapsa. O ganho vem do lote: um lote de alguns milhares de passos contém mais informação do que um único passo de gradiente consegue extrair, e o corte permite ao otimizador dar vários passos sem deslocar demais nenhuma probabilidade de ação.

<!--en:3dd76ef9-->
### A Ablação do Corte

<!--en:fdb1b83a-->
Quatro passagens bastam para capturar a maior parte do ganho; com a nossa taxa de aprendizado, vinte passagens deslocam bastante a política dentro de um único lote. O corte faz diferença nesse regime? Treinamos o PPO de vinte épocas nas mesmas oito sementes com o corte ativado, guardando os agentes treinados para verificações posteriores e os diagnósticos completos para a próxima subseção:

<!--en:41a32367-->
Em seguida vem o controle, idêntico em cada linha, exceto pelo substituto sem corte. Os diagnósticos de cada condição são então remodelados para (semente, atualização, época, coluna):

<!--en:c32d54b3-->
Dois critérios resumem cada execução. Uma execução *sustenta* a tarefa se o retorno do seu lote, depois de atingir 475 pela primeira vez, nunca mais cair abaixo de 250, metade do máximo. Uma execução termina *morta* se suas últimas dez atualizações tiverem média abaixo de um retorno de 100:

<!--en:be8536fd-->
Traçar as trajetórias de retorno do lote `r[:, :, 1]` ao longo de todas as atualizações contrasta o platô estável de `'clipped (PPO)'` com o colapso de `'no clip'`:

<!--en:32c47d5b-->
Com vinte épocas e taxa de aprendizado de $10^{-2}$, toda semente com corte atinge o teto e o sustenta. Sem o corte, quase nenhuma semente o sustenta, e algumas terminam mortas. Em 64 sementes fora do notebook, cerca de uma execução em vinte sustenta a tarefa e cerca de metade termina morta, a maioria com retorno em torno de 9, a duração de um episódio em que o carrinho é empurrado sempre para o mesmo lado a cada passo. Oito sementes são poucas para exibir essas taxas com confiabilidade, e a contagem de execuções mortas impressa acima pode ficar bem abaixo da metade. Passagens repetidas sem corte levam a política à saturação, onde, como no exemplo de duas ações, o gradiente da log-probabilidade da ação escolhida é pequeno; os lotes seguintes passam então a ser coletados pela política saturada e raramente contêm as ações capazes de revertê-la. A própria ablação do artigo do PPO constatou o mesmo: sua variante sem corte nem penalidade foi a pior entre todas as testadas :cite:`Schulman.Wolski.Dhariwal.ea.2017`. A taxa de aprendizado alta é o que torna o corte necessário. Com uma taxa de aprendizado do ator de $10^{-3}$, dez vezes menor, o PPO sem corte deixa de colapsar em qualquer uma de dez sementes e atinge o teto tão rápido quanto o PPO cortado, e em $3 \times 10^{-4}$ o corte quase nunca atua. Ambas as taxas, porém, são mais lentas que a nossa: precisam de cerca de 35 000 a 40 000 e de cerca de 85 000 a 90 000 passos até o teto, contra cerca de 24 000 aqui. A taxa alta torna o treinamento rápido, e o corte torna a taxa alta segura.

<!--en:c01734a1-->
Com que frequência o corte atua? Cada atualização verifica toda amostra uma vez por época, e a primeira época começa com $\rho_t=1$ para todas as amostras. Reportamos a fração de todas as verificações por época fora da faixa e essa mesma fração na última época de cada lote:

<!--en:6abcccf9-->
Nas execuções cortadas, ambas as contagens ficam próximas de uma verificação em vinte. No controle sem corte, as razões saem da faixa várias vezes mais, e com maior frequência na última época de um lote do que na média, porque nada as impede de se afastar ainda mais a cada passagem.

<!--en:b26fa1a6-->
### Diagnósticos de Treinamento

<!--en:3da49be1-->
A :numref:`sec_deeprl` mostrou que o valor de uma perda de gradiente de política não diz nada sobre o progresso: ele permanece próximo de zero enquanto o retorno sobe de 20 para 500. O que merece acompanhamento são medidas da própria atualização, e `diag` já as armazena para cada execução, semente, atualização e época. Primeiro calculamos a média sobre as atualizações e observamos as vinte épocas de um lote:

<!--en:dbdf75bd-->
Dentro de um lote, a fração fora da faixa é exatamente zero na primeira época, em que toda razão vale um. Ela sobe até um pico por volta da quinta ou sexta época e depois cai para cerca de metade do pico na vigésima. A queda vem do mínimo unilateral. Uma amostra cuja razão saiu da faixa pelo lado desfavorável mantém o gradiente do seu termo sem corte, o que puxa a razão de volta, enquanto uma amostra que ultrapassou a faixa pelo lado favorável recebe gradiente zero e permanece onde está. A KL aproximada tem o mesmo formato e é cerca de dez vezes menor; a célula imprime seu pico. Sem o corte, a divergência continua crescendo a cada passagem e, na última época de um lote, costuma ser dezenas de vezes maior que a da execução cortada.

<!--en:262361be-->
Ao longo das atualizações, a entropia das políticas cortadas revela o quão decididas elas se tornaram:

<!--en:a69a026a-->
A entropia das execuções cortadas cai de cerca de $0.65$ nats para cerca de $0.25$: a política se torna mais decidida à medida que aprende, e o bônus de entropia desacelera esse processo sem impedi-lo. As execuções sem corte perdem entropia muito mais rápido, justamente a saturação que encerra as execuções que morrem.

<!--en:6b2ba619-->
As frações resumidas escondem como as razões se distribuem. Tomamos dois agentes recém-inicializados idênticos no início do treinamento, quando a deriva dentro de um lote é maior, entregamos a ambos o mesmo lote com as mesmas vantagens e log-probabilidades congeladas e executamos vinte passagens com o corte ativado em um e desativado no outro, lendo cada razão após cada passagem. Um terceiro gêmeo, `collector`, coleta o lote e permanece inalterado como a política antiga de todas as razões:

<!--en:df3e4797-->
`d2l.plot_hist` (:numref:`sec_utils`) sobrepõe os histogramas dos dois conjuntos de razões após a última passagem e marca as bordas da faixa com linhas tracejadas:

<!--en:922a4952-->
Após vinte passagens, as razões do agente cortado permanecem próximas de um, com uma minoria além das bordas tracejadas da faixa. As razões sem corte se acumulam perto de zero, e a maioria das demais fica muito acima da faixa, chegando a cerca de dois ou três. Uma razão de dois ou três corresponde a $1/\pi_{\theta_{\textrm{old}}}(a)$ para uma ação que a política inicial escolheu com probabilidade de um meio ou um terço e que a nova política escolhe quase sempre; uma razão próxima de zero pertence à outra ação. Quanto ainda vale um lote reponderado dessa forma? O *tamanho efetivo da amostra* de $n$ pesos de importância responde a isso: $N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$, em que $\bar{w}_j$ é a razão do passo $j$ dividida pela soma de todas as razões do lote. Ele vale $n$ quando todos os pesos são iguais e um quando um único peso domina.

<!--en:9aa572a9-->
Com o corte, os pesos permanecem quase iguais até a vigésima época. Sem ele, o tamanho efetivo da amostra cai bem abaixo do da condição cortada, para cerca de metade do lote. A saturação explica esse valor. Suponha que a nova política escolha uma ação $a^*(s)$ com certeza. Uma amostra em $s$ passa então a ter peso $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ se sua ação foi $a^*$, o que ocorre com probabilidade $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$, e peso zero caso contrário. O peso médio é um e o quadrado médio do peso é $1/\pi_{\theta_{\textrm{old}}}(a^* \mid s)$, de modo que, à medida que o lote cresce, $N_{\textrm{eff}}/n$ se aproxima da média harmônica de $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$ sobre os estados visitados. Para uma política inicial quase uniforme sobre duas ações, isso vale cerca de um meio. Para verificar isso, precisamos das probabilidades de todas as ações, não apenas da ação amostrada; `action_probs` as retorna como um array do NumPy, e o gêmeo não treinado `collector` é a política coletora.

<!--en:454a9610-->
`action_probs` executa a política por meio de `d2l.forward_np` (:numref:`sec_utils`), a passagem direta compilada usada por `act`.

<!--en:baf909fd-->
A política sem corte é quase determinística, e a média harmônica fica a cerca de um décimo do tamanho efetivo da amostra da condição sem corte, ligeiramente abaixo dele porque a política não é totalmente determinística. O tamanho efetivo da amostra mede quão uniformemente os pesos estão distribuídos; ele ignora as vantagens e os estados que a nova política visitaria, portanto complementa a divergência e a fração de corte em vez de substituí-las.

<!--en:45a39582-->
Por fim, um agente cortado treinado, agindo de forma gulosa na ação mais provável para remover o ruído da amostragem, deve equilibrar a haste até o limite de tempo:

<!--en:dd9691d3-->
### Coleta Vetorizada e Minilotes

<!--en:1f63cb11-->
Nosso laço joga episódios completos em um único ambiente e executa passagens em lote completo. Implementações de produção como `cleanrl/ppo.py` :cite:`Huang.Dossa.Ye.ea.2022` avançam $N$ cópias do ambiente em paralelo por um horizonte fixo $T$, produzindo um retângulo $N\times T$ de transições, e cortam todo episódio que ainda esteja em andamento na borda do retângulo. No corte, o crítico fornece o valor do futuro não registrado, o mesmo bootstrap que a :numref:`sec_deeprl` usou no limite de tempo do CartPole. Coletamos um retângulo desse tipo com o agente treinado, oito ambientes por 32 passos:

<!--en:59b6352b-->
O agente treinado não cai em 32 passos, de modo que todas as oito trajetórias terminam no corte, e seus valores ficam próximos de $1/(1-\gamma)=100$, o valor descontado de equilibrar indefinidamente. Sem o bootstrap, a GAE trataria cada corte como uma queda e atribuiria grandes vantagens negativas às últimas ações antes dele. Os ambientes vetorizados do Gymnasium também reiniciam sozinhos um episódio encerrado: o passo seguinte ao fim de um episódio retorna a primeira observação de um novo episódio com recompensa zero e ignora a ação, por isso as implementações mascaram esse passo das vantagens e da perda. Por fim, o código de produção embaralha o retângulo em minilotes e executa poucas épocas sobre eles, tipicamente quatro, de modo que cada razão seja verificada quatro vezes em vez de vinte; os passos menores exigem menos memória e adicionam ruído ao gradiente. O exercício :exref:`ex_ppo-standard-recipe` constrói esse laço.

<!--en:51d036ab-->
A coleta vetorizada também muda o custo de uma amostra. Este capítulo conta passos de ambiente porque, em um braço robótico, cada passo é real. Um simulador físico executado na GPU avança milhares de cópias de um robô de uma só vez :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`, de modo que um retângulo com milhares de ambientes de largura chega em uma fração de segundo, e o custo que importa passa a ser o tempo de relógio. O PPO se adapta bem a esse regime, já que um lote muito grande torna precisa cada uma de suas poucas atualizações. Com os parâmetros do simulador sorteados aleatoriamente para que a política se transfira para a máquina real — prática chamada de *randomização de domínio* (domain randomization) :cite:`Tobin.Fong.Ray.ea.2017` — robôs com pernas aprendem a caminhar em poucos minutos de treinamento :cite:`Rudin.Hoeller.Reist.ea.2022`. É por isso que o PPO continua sendo o padrão nessa área, embora os métodos das seções seguintes precisem de muito menos passos. Eles vencem quando os passos são reais.

<!--en:d1d23f16-->
O PPO permite que um agente dê vários passos em cada lote e, no CartPole, quatro épocas atingem o teto na metade dos passos de ambiente de uma única época. Seu corte limita o quanto cada passo desloca as probabilidades das ações, mas delimita o caminho, não o destino. A entropia das execuções cortadas ainda cai de $0.65$ para $0.25$ nats, porque o objetivo continua sendo o retorno com um pequeno bônus de entropia, cujo ótimo é quase determinístico. A :numref:`sec_regularized` muda o objetivo em si: ela mantém a política próxima de uma referência fixa, o que desloca o ótimo e não apenas o caminho.

<!--en:30ac03ff-->
## Resumo

<!--en:b1def804-->
Um lote on-policy de milhares de passos de ambiente deveria informar mais do que um único passo de gradiente, mas passos iguais no espaço de parâmetros podem alterar uma política em magnitudes muito diferentes. A amostragem por importância avalia uma nova política em dados antigos de forma exata, mas com variância que cresce exponencialmente com a duração do episódio; manter uma razão por passo elimina esse crescimento e passa a avaliar as ações da nova política nos estados da política antiga. O lema da diferença de desempenho mostra que essa substituição é o único erro do objetivo substituto, e o TRPO o delimita restringindo a divergência entre as distribuições de ações antiga e nova. O PPO, em vez disso, corta a contribuição de cada amostra ao objetivo assim que sua razão sai de uma faixa em torno de um, o que permite que algumas épocas reutilizem cada lote: no CartPole, quatro épocas atingem o teto em cerca de metade dos passos de ambiente de uma única época, e o corte impede que uma taxa de aprendizado alta faça a política colapsar. A fração de corte, a KL aproximada, a entropia e o tamanho efetivo da amostra das razões mostram o quanto cada atualização deslocou a política.

<!--en:2294243a-->
## Exercícios

<!--en:8b65e204-->
1. **Limites de passo para um único logit.** ● Considere a política de duas ações
   $\pi_\theta(a{=}1) = \sigma(\theta)$ da
   :numref:`fig_rl-policy-vs-parameter` e três formas de limitar uma atualização
   $\theta \to \theta + \Delta$: uma região de confiança sobre a divergência, o corte do PPO
   e um teto sobre $|\Delta|$.
    1. Expanda $D_{\textrm{KL}}\big(\pi_\theta \Vert \pi_{\theta+\Delta}\big)$
       até segunda ordem em $\Delta$ e mostre que ela é igual a
       $\frac{1}{2}\sigma'(\theta)\,\Delta^2$. Calcule a divergência exata das
       duas atualizações com $\Delta = 2$ traçadas na figura, a partir de
       $\theta = 0$ e de $\theta = 6$. Qual delas permanece dentro de uma região de
       confiança com $\Delta_{\textrm{KL}} = 0.02$?
    1. Use a forma de segunda ordem para encontrar o maior $|\Delta|$ que essa
       região de confiança permite em $\theta = 0$ e em $\theta = 6$. Em
       $\theta = 6$, calcule a divergência exata dos dois passos desse
       tamanho, um em cada sentido. Por que a forma de segunda ordem é muito menos
       precisa ali do que em $\theta = 0$?
    1. Agora deixe o corte da :eqref:`eq_ppo_clip` com
       $\epsilon_{\textrm{clip}} = 0.2$ limitar o passo, para uma amostra com
       vantagem positiva. A atualização eleva a probabilidade da ação amostrada,
       de modo que $\Delta > 0$ quando a amostra é $a = 1$ e $\Delta < 0$
       quando é $a = 2$. Encontre o maior $|\Delta|$ ao longo do qual o objetivo
       cortado ainda cresce, para ambas as ações em $\theta = 0$ e em
       $\theta = 6$.
    1. Qual dos três limites permite grandes passos nos parâmetros onde a
       política é insensível a $\theta$ e apenas passos pequenos onde ela é
       sensível? Em $\theta = 6$, para qual ação amostrada o corte é mais
       frouxo que a região de confiança, e para qual é mais restritivo?
   :exlabel:`ex_ppo-step-limits`

<!--en:36fddde2-->
1. **Produto explosivo de razões.** Uma política que ignora o estado coleta
   episódios com $\pi_{\theta_{\textrm{old}}}$, e os dados são usados para
   avaliar $\pi_\theta$. Escreva $W_T$ para a razão de trajetória da
   :eqref:`eq_traj_ratio` em um episódio de $T$ passos.
    1. Mostre que $\mathbb{E}[W_T] = 1$ e
       $\textrm{Var}[W_T] = (1 + \chi^2)^T - 1$ sob a política antiga, em que
       $\chi^2 = \sum_a \big(\pi_\theta(a) - \pi_{\theta_{\textrm{old}}}(a)\big)^2 / \pi_{\theta_{\textrm{old}}}(a)$.
       Verifique o valor $1.04^T - 1$ do texto para
       $\pi_{\theta_{\textrm{old}}} = (0.5, 0.5)$ e $\pi_\theta = (0.6, 0.4)$.
    1. À medida que o número $n$ de episódios cresce, o tamanho efetivo da amostra
       dos pesos $W_T$ se aproxima de $n / \mathbb{E}[W_T^2]$. Para as duas
       políticas do item (a), para qual $n$ esse limite vale um em
       $T = 200$? Simule um lote com esse número de episódios (o número de
       passos com $a = 1$ em um episódio é binomial) e calcule seu
       tamanho efetivo da amostra. Por que o lote reporta um tamanho efetivo da
       amostra muito maior do que o limite? Qual dos dois descreve a
       variância da estimativa ponderada por importância?
    1. O substituto por passo da :eqref:`eq_surrogate` pondera cada passo por uma
       única razão $\rho_t$. Qual é a variância desse peso aqui, e
       qual aproximação na :eqref:`eq_surrogate` a torna independente de
       $T$?
   :exlabel:`ex_ppo-exploding-product`

<!--en:2acf163f-->
1. **O que os diagnósticos estimam.** ● Fixe um estado $s$, sorteie
   $a \sim \pi_{\theta_{\textrm{old}}}(\cdot \mid s)$ e defina
   $\rho = \pi_\theta(a \mid s) / \pi_{\theta_{\textrm{old}}}(a \mid s)$.
    1. A KL aproximada de `ppo_epochs` calcula a média de $k_1 = -\log \rho$ sobre o
       lote. Mostre que
       $\mathbb{E}[k_1] = D_{\textrm{KL}}\big(\pi_{\theta_{\textrm{old}}}(\cdot \mid s) \Vert \pi_\theta(\cdot \mid s)\big)$.
       Em seguida, mostre que $k_3 = (\rho - 1) - \log \rho$ tem a mesma esperança
       e é não negativo para toda amostra. Expanda ambos os estimadores até segunda
       ordem em $\rho - 1$. Por que $k_3$ tem variância muito menor do que
       $k_1$ quando a política muda pouco? `cleanrl/ppo.py` registra ambos.
    1. O Problema :exref:`ex_ppo-exploding-product`b usa o limite
       $n / \mathbb{E}[w^2]$ do tamanho efetivo da amostra de $n$ pesos independentes
       $w$ com $\mathbb{E}[w] = 1$. Deduza esse limite com a lei dos
       grandes números. Em seguida, mostre que $\mathbb{E}[\rho^2] = 1 + \chi^2$, de modo
       que o tamanho efetivo da amostra dos pesos $\rho$ dividido por $n$
       se aproxima de $1 / (1 + \chi^2)$, em que

       $$\chi^2 = \sum_a \frac{\big(\pi_\theta(a \mid s) - \pi_{\theta_{\textrm{old}}}(a \mid s)\big)^2}{\pi_{\theta_{\textrm{old}}}(a \mid s)}.$$

       Mostre que $\chi^2 \approx 2 D_{\textrm{KL}}$ até segunda ordem na
       mudança da política.
    1. Com estados sorteados de um lote, $\chi^2$ passa a ser sua média sobre os
       estados visitados. Quais valores de $\chi^2$ as duas frações
       `ess[name][-1]` da :numref:`subsec_ppo_diagnostics` implicam? Qual
       KL aproximada a relação de segunda ordem do item (b) prevê para cada uma?
       Compare cada previsão com a estimativa $k_1$ das mesmas razões,
       `(-np.log(rhos[arm][-1])).mean()` para cada `arm`. Para
       qual agente a relação de segunda ordem falha? Além do tamanho da
       mudança da política, qual hipótese do item (b) é violada por razões
       medidas no próprio lote em que a política foi treinada?

   *Adaptado de John Schulman,
   [Approximating KL Divergence](http://joschu.net/blog/kl-approx.html),
   estimadores $k_1$ e $k_3$.*
   :exlabel:`ex_ppo-diagnostics-estimate`

<!--en:19bf5cb7-->
1. [code] **Parada antecipada por KL.** ● Além do corte, uma implementação pode
   parar de reutilizar um lote assim que a política tiver se deslocado o suficiente. O
   PPO do Spinning Up calcula a KL aproximada antes de cada passagem e encerra as passagens em um
   lote assim que ela excede $1.5$ vezes `target_kl`, cujo padrão é $0.01$.
    1. Substitua a chamada de `ppo_epochs` em `train_ppo` por um laço de passagens
       individuais, `ppo_epochs(..., 1, ...)`, como faz o laço que coleta `rhos` na
       :numref:`subsec_ppo_diagnostics`. Antes de cada passagem, calcule a
       KL aproximada a partir de `log_prob_np` e aplique a regra de parada. Registre
       o número de passagens gastas em cada lote.
    1. Execute a variante sem corte com parada antecipada nas oito sementes da
       ablação. A regra de parada sozinha evita o colapso? Como
       o número de passagens por lote muda ao longo do treinamento?
    1. Execute também a variante cortada com parada antecipada. Qual dos dois
       mecanismos limita a mudança da política em um lote nessa execução? O que
       a resposta diz sobre descrever o corte como uma região de confiança?

   *Adaptado de Joshua Achiam,
   [Spinning Up in Deep RL](https://github.com/openai/spinningup/blob/master/spinup/algos/pytorch/ppo/ppo.py),
   implementação do PPO, parada antecipada em `target_kl`.*

<!--en:9216e3f5-->
1. [code] **A receita padrão.** ●● Construa o laço descrito na
   :numref:`subsec_ppo_vectorized`: oito ambientes em um
   `gym.vector.SyncVectorEnv` avançados por 32 passos a cada atualização, GAE sobre o
   retângulo $32 \times 8$ com o valor do crítico em cada corte e o
   passo de reinício automático mascarado, seguido de quatro épocas sobre o retângulo em
   minilotes embaralhados de 64, em que cada minilote executa uma passagem de `ppo_epochs`
   com suas próprias vantagens padronizadas e um passo de `fit_value` em direção ao
   alvo de retorno $\lambda$ calculado antes das épocas. Use uma taxa de aprendizado de
   $10^{-3}$ para ambas as redes.
    1. Treine três sementes e registre os passos de ambiente até que os últimos
       oito episódios concluídos tenham média de pelo menos 475. Uma implementação
       correta precisa de cerca de 45 000 passos, entre 35 000 e 55 000 na
       maioria das sementes: mais do que a condição de quatro épocas do experimento de reutilização na
       :numref:`subsec_ppo_reuse`, que precisa de cerca de 25 000.
    1. Eleve a taxa de aprendizado do crítico para $10^{-2}$, a taxa do nosso laço,
       e mantenha a do ator em $10^{-3}$. Uma implementação correta agora
       atinge 475 em cerca de 15 000 a 20 000 passos, menos do que qualquer condição do
       experimento de reutilização.
       Qual rede limitava a execução do item (a)? Nosso laço com essas mesmas duas taxas,
       sem vetorização nem minilotes, precisa de cerca de 35 000 a 40 000
       passos. O que os retângulos curtos mudam na frequência com que a
       política é atualizada por passo de ambiente?
    1. Remova a máscara sobre o passo de reinício automático. A execução ainda aprende?
       Quais transições a versão sem máscara adiciona aos alvos do crítico,
       e por que o CartPole quase não as percebe?
   :exlabel:`ex_ppo-standard-recipe`

<!--en:b65e1265-->
1. **O limite de melhoria monotônica.** ●● Este problema deduz a
   :eqref:`eq_trpo_bound` pelo argumento de acoplamento de
   :citet:`Schulman.Levine.Abbeel.ea.2015`. Considere uma tarefa de horizonte infinito
   com $\gamma < 1$ e escreva $\pi = \pi_{\theta_{\textrm{old}}}$,
   $\tilde{\pi} = \pi_\theta$, $A = A^{\textrm{old}}$ e
   $\bar{A}(s) = \sum_a \tilde{\pi}(a \mid s)\, A(s, a)$. Seja
   $\Delta_{\textrm{TV}} = \max_s D_{\textrm{TV}}\big(\pi(\cdot \mid s), \tilde{\pi}(\cdot \mid s)\big)$
   com a distância de variação total
   $D_{\textrm{TV}}(p, q) = \frac{1}{2} \sum_a |p(a) - q(a)|$.
    1. Mostre a partir da :eqref:`eq_perf_diff` que
       $J(\theta) - J(\theta_{\textrm{old}}) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \tilde{\pi}}\big[\bar{A}(s_t)\big]$
       e que o substituto populacional da :eqref:`eq_pop_surrogate` é
       $\bar{L}(\theta) = \sum_t \gamma^t \mathbb{E}_{s_t \sim \pi}\big[\bar{A}(s_t)\big]$,
       em que $s_t \sim \pi$ denota a distribuição de estados no instante $t$ sob
       $\pi$.
    1. Duas distribuições à distância de variação total $\Delta_{\textrm{TV}}$
       podem ser acopladas: existe uma distribuição conjunta de $(a, \tilde{a})$ com
       marginais $\pi(\cdot \mid s)$ e $\tilde{\pi}(\cdot \mid s)$ sob a
       qual $P(a \neq \tilde{a}) \leq \Delta_{\textrm{TV}}$ em todo estado.
       Use $\mathbb{E}_{a \sim \pi}[A(s, a)] = 0$ para mostrar que
       $|\bar{A}(s)| \leq 2\Delta_{\textrm{TV}} A_{\max}$.
    1. Execute ambas as políticas a partir do mesmo estado inicial com ações acopladas em
       cada passo, e seja $m_t$ o número de passos antes de $t$ nos quais as duas
       ações diferem. No evento $m_t = 0$, as duas trajetórias coincidem
       até o instante $t$. Mostre que

       $$\big|\mathbb{E}_{s_t \sim \tilde{\pi}}[\bar{A}(s_t)] - \mathbb{E}_{s_t \sim \pi}[\bar{A}(s_t)]\big| \leq 4\Delta_{\textrm{TV}} \big(1 - (1 - \Delta_{\textrm{TV}})^t\big) A_{\max}.$$
    1. Some sobre $t$ para obter

       $$\big|J(\theta) - J(\theta_{\textrm{old}}) - \bar{L}(\theta)\big| \leq \frac{4 \Delta_{\textrm{TV}}^2 \gamma A_{\max}}{(1-\gamma)^2},$$

       e conclua a demonstração com $D_{\textrm{TV}}^2 \leq D_{\textrm{KL}}$.
    1. Calcule o coeficiente $4\gamma / (1-\gamma)^2$ em $\gamma = 0.99$.
       Use o item (b) para mostrar que
       $\bar{L}(\theta) \leq 2\Delta_{\textrm{TV}} A_{\max} / (1-\gamma)$.
       Com a desigualdade de Pinsker $D_{\textrm{KL}} \geq 2 D_{\textrm{TV}}^2$,
       mostre que o limite só certifica uma melhoria se
       $\Delta_{\textrm{TV}} < (1-\gamma) / (4\gamma)$. Quão grande pode então ser
       $\bar{L}(\theta)$ de um passo certificado, em unidades de $A_{\max}$?
       Compare esse limite sobre $\Delta_{\textrm{TV}}$ com a variação total
       $\sqrt{\Delta_{\textrm{KL}} / 2}$ que a desigualdade de Pinsker permite em
       um estado cuja divergência seja igual ao orçamento
       $\Delta_{\textrm{KL}} = 0.01$ que
       :citet:`Schulman.Levine.Abbeel.ea.2015` usam em todos os seus experimentos.
   :exlabel:`ex_ppo-monotonic-bound`

<!--en:0d6f9602-->
1. [extended] **TRPO a partir das peças.** ●● Substitua a chamada de `ppo_epochs` em
   `train_ppo` por uma atualização do TRPO :cite:`Schulman.Levine.Abbeel.ea.2015` no
   problema restrito da :eqref:`eq_trpo_constraint` com
   $\Delta_{\textrm{KL}} = 0.01$, deixando o crítico e as vantagens
   inalterados. Trate os parâmetros de `ac.policy` como um único vetor achatado e
   congele as probabilidades de ação da política coletora,
   `action_probs(ac, b.obs)`, junto com `logp_old`.
    1. Calcule o gradiente $\mathbf{g}$ do substituto da :eqref:`eq_surrogate`
       em $\theta_{\textrm{old}}$. Escreva uma função que retorne o
       produto matriz de Fisher–vetor $F\mathbf{v}$, a hessiana da divergência
       média sobre os estados do lote em $\theta_{\textrm{old}}$ aplicada
       a $\mathbf{v}$, diferenciando o gradiente dessa divergência uma
       segunda vez. Verifique o resultado contra uma diferença finita do gradiente.
    1. Resolva $F\mathbf{x} = \mathbf{g}$ aproximadamente com dez iterações de
       gradiente conjugado e escale o passo para $\xi\mathbf{x}$ com
       $\xi = \sqrt{2\Delta_{\textrm{KL}} / \mathbf{x}^\top F \mathbf{x}}$.
       Reduza $\xi$ pela metade repetidamente até que a divergência média medida seja no máximo
       $\Delta_{\textrm{KL}}$ e o substituto tenha aumentado.
    1. Treine três sementes e compare-as com as execuções cortadas da
       :numref:`subsec_ppo_ablation`: curvas de aprendizado, divergência medida
       em cada atualização e número de divisões ao meio. Quantos cálculos de gradiente e
       de produto matriz de Fisher–vetor cada método gasta por lote?
    1. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` constataram que o PPO e o TRPO
       apresentam desempenho semelhante quando suas escolhas de implementação são equiparadas. Aqui, os
       dois compartilham todas as escolhas exceto a atualização da política. Sua comparação
       concorda com isso?
   :exlabel:`ex_ppo-trpo`

<!--en:fe4caa17-->
[Discussões](https://d2l.discourse.group/t/36802)

<!--en:345d6ff1-->
Regiões de Confiança e Otimização Proximal de Política<br>**distância nos parâmetros vs. na política · amostragem por importância · lema da diferença de desempenho · TRPO · corte no PPO · diagnósticos de lote**

<!--en:ec0e327f-->
::: {.slide title="Por Que um Único Passo de Gradiente Desperdiça um Lote de 4000 Passos"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:71c5dd2b-->
- **Informação subaproveitada:** milhares de transições contêm muito mais sinal do que um único passo de primeira ordem consegue absorver.

<!--en:e95315d2-->
- **Por que o reuso ingênuo em múltiplas épocas falha:** assim que $\theta$ é atualizado uma única vez, o lote passa a vir de uma política anterior $\pi_{\theta_{\textrm{old}}}$, e passagens repetidas sem proteção levam as probabilidades de ação a um colapso irreversível.

<!--en:e789a251-->
::: {.slide title="Distância nos Parâmetros Não Controla Distância entre Políticas"}

<!--en:b45158bc-->
[Geometria do Espaço de Políticas]{.kicker}

<!--en:a48e41d5-->
- Considere uma política de Bernoulli de 1 parâmetro $\pi_\theta(a{=}1) = \sigma(\theta) = (1 + e^{-\theta})^{-1}$ sob dois passos iguais nos parâmetros $\Delta \theta = 2$ (Achiam, 2017):
  - Em $\theta = 0$ (inclinação $\sigma'(0) = 0.25$): $\pi(a{=}1)$ salta de **$0.50 \to 0.88$**.
  - Em $\theta = 6$ (inclinação $\sigma'(6) \approx 0.0025$): $\pi(a{=}1)$ mal se move de **$0.9975 \to 0.9997$**.

<!--en:d03d0cca-->
- **Armadilha da saturação:** em $\theta = 6$, o escore $\nabla_\theta \log \pi_\theta(a{=}1) = 1 - \sigma(6) \approx 0.0025$ desaparece enquanto $a{=}2$ é amostrada apenas uma vez em $400$ tentativas, aprisionando aprendizes on-policy.

<!--en:f1f35ab3-->
::: {.slide title="Mudança de Medida: Avaliando Políticas Novas em Dados Antigos"}

<!--en:bf736773-->
[Amostragem por Importância]{.kicker}

<!--en:0f6c722b-->
- **Cancelamento da física:** a distribuição inicial $\mu_0(s_0)$ e a dinâmica de transição $P(s_{t+1} \mid s_t, a_t)$ cancelam-se completamente em $P(\tau; \theta) / P(\tau; \theta_{\textrm{old}})$, restando $\prod_{t=0}^{T-1} \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\textrm{old}}}(a_t \mid s_t)}$.

<!--en:ba7282ef-->
::: {.slide title="Por Que Pesos de Importância de Trajetória Inteira Explodem"}

<!--en:e2fdd1e5-->
[A Maldição do Horizonte]{.kicker}

<!--en:6108d254-->
- **Crescimento exponencial da variância:** mesmo quando cada razão por passo $\rho_t \in \{0.8, 1.2\}$ tem variância minúscula $0.04$, o produto $W_T = \prod_{t=0}^{T-1} \rho_t$ tem variância $\textrm{Var}(W_T) = 1.04^T - 1$.

<!--en:078fd999-->
- **Colapso em 500 passos no CartPole:** em $T = 500$, $\textrm{Var}(W_T) = 3.3 \times 10^8$, de modo que uma única trajetória domina o lote; o PPO, em vez disso, mantém apenas a razão de um único passo $\rho_t(\theta)$.

<!--en:4b090456-->
::: {.slide title="O Objetivo Substituto por Passo"}

<!--en:1c1ddd02-->
[Aproximação Local]{.kicker}

<!--en:303a02e5-->
Para eliminar o crescimento exponencial com o horizonte, descartamos o produto histórico $\rho_0 \cdots \rho_{t-1}$ (que corrige a distribuição de estados no instante $t$) e mantemos apenas a **razão de probabilidades de um único passo** $\rho_t(\theta)$:

<!--en:c7c17a58-->
- **Consistência de primeira ordem:** em $\theta = \theta_{\textrm{old}}$, toda razão vale $\rho_t(\theta_{\textrm{old}}) = 1$ e $\nabla_\theta \rho_t(\theta_{\textrm{old}}) = \nabla_\theta \log \pi_\theta(a_t \mid s_t)$, de modo que $\nabla_\theta \hat{L}(\theta_{\textrm{old}})$ coincide com o gradiente de política padrão.

<!--en:fde2f17d-->
- **O que foi descartado:** o objetivo substituto $\hat{L}(\theta)$ avalia as probabilidades de ação da política *nova* na distribuição de visitação de estados da política *antiga*.

<!--en:927b6f28-->
::: {.slide title="O Lema da Diferença de Desempenho"}

<!--en:55053c6f-->
[Decomposição Exata do Retorno]{.kicker}

<!--en:f6625ee6-->
- **Demonstração telescópica (Kakade e Langford, 2002):** somar $\gamma^t(r_t + \gamma V^{\textrm{old}}(s_{t+1}) - V^{\textrm{old}}(s_t))$ resulta, por cancelamento telescópico, em $R(\tau) - V^{\textrm{old}}(s_0)$.

<!--en:a3f8a8c0-->
- **Erro do substituto:** o substituto populacional $\bar{L}(\theta)$ simplesmente troca a ocupação de estados nova $d^{\pi_\theta}_\gamma(s)$ pela antiga $d^{\pi_{\theta_{\textrm{old}}}}_\gamma(s)$.

<!--en:6b9d9925-->
::: {.slide title="Melhoria Monotônica e Limites de Região de Confiança (TRPO)"}

<!--en:414a73ea-->
[Da Teoria ao TRPO]{.kicker}

<!--en:2b62a928-->
- **Limite de Kakade–Langford / Schulman:** a diferença entre a melhoria verdadeira $J(\theta) - J(\theta_{\textrm{old}})$ e $\bar{L}(\theta)$ é limitada pela divergência KL de pior caso entre estados:
  $$J(\theta) \ge J(\theta_{\textrm{old}}) + \bar{L}(\theta) - \frac{4\gamma A_{\max}}{(1-\gamma)^2} \max_s D_{\textrm{KL}}(\pi_{\theta_{\textrm{old}}} \Vert \pi_\theta)$$

<!--en:1db3b538-->
- **TRPO (Schulman et al., 2015):** como $4\gamma/(1-\gamma)^2 \approx 40{,}000$ em $\gamma=0.99$ é conservador demais, o TRPO maximiza $\hat{L}(\theta)$ sujeito a uma restrição de KL média $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}} = 0.01$ via gradientes conjugados.

<!--en:85da90ea-->
::: {.slide title="PPO: Corte de Primeira Ordem no Espaço da Razão de Políticas"}

<!--en:8437012b-->
[Otimização Proximal de Política]{.kicker}

<!--en:7a48b182-->
- **PPO (Schulman et al., 2017)** substitui a restrição de segunda ordem com produto matriz de Fisher–vetor do TRPO por um objetivo substituto cortado de primeira ordem ($\epsilon_{\textrm{clip}} = 0.2$):
  $$L^{\textrm{CLIP}}(\theta) = \frac{1}{N} \sum_{i,t} \min\Big(\rho_t^i \hat{A}_t^i,\ \textrm{clip}(\rho_t^i, 1-\epsilon_{\textrm{clip}}, 1+\epsilon_{\textrm{clip}})\hat{A}_t^i\Big)$$

<!--en:33e2322e-->
- **Limite inferior pessimista:** quando $\hat{A}_t > 0$, o objetivo achata acima de $\rho_t = 1 + \epsilon_{\textrm{clip}}$ (gradiente zero); quando $\hat{A}_t < 0$, achata abaixo de $1 - \epsilon_{\textrm{clip}}$, removendo o incentivo para empurrar as razões para fora de $[0.8, 1.2]$.

<!--en:7676fd1e-->
::: {.slide title="Por Que as Razões Ainda Saem da Faixa — e o Bônus de Entropia"}

<!--en:9a67a6d8-->
[Nuances de Otimização]{.kicker}

<!--en:0f5dba15-->
- **Acoplamento da rede compartilhada e momento:** transições não cortadas em um lote movem os pesos compartilhados $\theta$ para transições já cortadas, e o acumulador de primeiro momento $m_t$ do Adam continua avançando por inércia.

<!--en:9592a239-->
- **Inclinação do lado desfavorável e bônus de entropia (`0.01`):** amostras que cruzam o lado desfavorável ($\rho < 0.8$ para $\hat{A} > 0$) mantêm sua inclinação restauradora, enquanto $+\beta_H H(\pi_\theta)$ mantém as probabilidades longe de $0$ e $1$.

<!--en:ff52c79f-->
::: {.slide title="Implementando Substitutos com e sem Corte"}

<!--en:8f069e89-->
[Primitivas de Código]{.kicker}

<!--en:3c0edbb7-->
Implementam-se tanto o objetivo do PPO com corte quanto o objetivo ponderado por importância sem corte ($\rho_t \hat{A}_t$) para compará-los na ablação sob condições idênticas:

<!--en:512336f8-->
Na configuração do CartPole (`ActorCritic.mlp(4, 2)` com camadas `tanh` de 64 unidades e taxa de aprendizado do Adam de $10^{-2}$), usa-se a GAE com $\gamma = 0.99$, $\lambda = 0.95$, `critic_steps = 20` e `num_epochs = 20` passagens do ator por lote de 8 episódios.

<!--en:9c4b97ae-->
::: {.slide title="Atualizações do Ator em Múltiplas Épocas e Diagnósticos ao Vivo" layout="tight" only="pytorch"}

<!--en:44740089-->
[O Laço Interno de Épocas]{.kicker}

<!--en:b1cd7fb1-->
Antes de cada uma das `num_epochs` passagens sobre o lote congelado `(obs, act, adv, logp_old)`, `ppo_epochs` registra três escalares de diagnóstico: a **fração de corte**, a **KL aproximada** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$ e a **entropia da política**:

<!--en:a60b7773-->
::: {.slide title="Atualizações do Ator em Múltiplas Épocas e Diagnósticos ao Vivo (cont.)" layout="tight" only="pytorch"}

<!--en:44740089-2-->
[O Laço Interno de Épocas]{.kicker}

<!--en:1c76b3f2-->
Cada passagem atualiza o ator sobre o substituto médio cortado somado a um bônus de entropia e registra os três diagnósticos:

<!--en:4553b26a-->
::: {.slide title="Atualizações do Ator em Múltiplas Épocas e Diagnósticos ao Vivo" layout="tight" only="jax"}

<!--en:44740089-3-->
[O Laço Interno de Épocas]{.kicker}

<!--en:b1cd7fb1-2-->
Antes de cada uma das `num_epochs` passagens sobre o lote congelado `(obs, act, adv, logp_old)`, `ppo_epochs` registra três escalares de diagnóstico: a **fração de corte**, a **KL aproximada** $\frac{1}{N}\sum (\log \pi_{\theta_{\textrm{old}}} - \log \pi_\theta)$ e a **entropia da política**:

<!--en:e0b13df8-->
::: {.slide title="Atualizações do Ator em Múltiplas Épocas e Diagnósticos ao Vivo (cont.)" layout="tight" only="jax"}

<!--en:44740089-4-->
[O Laço Interno de Épocas]{.kicker}

<!--en:9474d9b5-->
Um passo compilado retorna os diagnósticos medidos antes da atualização; `ppo_epochs` executa `num_epochs` deles sobre o lote preenchido:

<!--en:297fc889-->
::: {.slide title="O Laço Completo de Treinamento do PPO"}

<!--en:36914a72-->
[Laço Externo]{.kicker}

<!--en:1b2e0418-->
Cada iteração externa coleta 8 episódios, congela as vantagens padronizadas da GAE (avaliadas com o crítico pré-ajuste) e as log-probabilidades antigas, reajusta o crítico por 20 passos em direção ao retorno $\lambda$ e executa `ppo_epochs`:

<!--en:a43b5020-->
::: {.slide title="O Laço Completo de Treinamento do PPO (cont.)"}

<!--en:36914a72-2-->
[Laço Externo]{.kicker}

<!--en:d03c6635-->
Em cada iteração: executar o rollout, congelar vantagens e log-probabilidades antigas, reajustar o crítico e então rodar as épocas do ator:

<!--en:d603e5e5-->
::: {.slide title="Reutilização de Lotes Reduz pela Metade os Passos de Ambiente"}

<!--en:a7187495-->
[Eficiência Amostral]{.kicker}

<!--en:5e025b69-->
- Em 8 sementes limitadas a $50{,}000$ passos de ambiente, usar **4 épocas** por lote atinge o teto de retorno ($475+$) em **$\sim 25{,}000$ passos** — metade dos passos e metade dos rollouts exigidos por 1 época ($\ge 50{,}000$ passos).

<!--en:106c4043-->
- Com 1 época por lote, toda razão vale $\rho_t = 1$ e o corte nunca ativa, reduzindo o PPO ao ator-crítico com GAE.

<!--en:09d7116d-->
- Aumentar a reutilização de 4 para 20 épocas gera apenas pequenos ganhos adicionais de velocidade, mantendo estabilidade total sob o corte.

<!--en:d87320f1-->
::: {.slide title="Ablação: O Que Acontece sem o Corte em 20 Épocas?"}

<!--en:a4b31f09-->
[A Ablação do Corte]{.kicker}

<!--en:68c49a63-->
- Com taxa de aprendizado $10^{-2}$ e 20 épocas por lote, **todas as sementes do PPO cortado (8/8)** atingem 500 e sustentam a tarefa acima de 250.

<!--en:220b0d08-->
- **Sem o corte**, passagens repetidas desprotegidas levam a política à saturação: em 64 sementes, apenas $\sim 1$ em $20$ sustenta a tarefa e **metade termina morta** com retorno $\sim 9$ (empurrando o carrinho para um único lado até a haste cair).

<!--en:55b34704-->
- Reduzir a taxa de aprendizado do ator em $10\times$ para $10^{-3}$ evita o colapso sem corte, mas desacelera a convergência de $24\text{k}$ para $\sim 40\text{k}$ passos.

<!--en:8c2d6e88-->
::: {.slide title="Monitorando o PPO: Fração de Corte e KL Aproximada"}

<!--en:c43d1777-->
[Diagnósticos de Treinamento]{.kicker}

<!--en:0979ecb9-->
- Como a perda de gradiente de política permanece próxima de zero independentemente do desempenho, monitoram-se a **fração de corte** e a **KL aproximada** ao longo das 20 épocas dentro de um lote.

<!--en:8d528925-->
- Na época 1, $\rho_t = 1$, logo ambas valem $0$. No PPO cortado, a fração fora da faixa atinge o pico por volta das épocas 5–6 ($\sim 8$–$10\%$) e **recua pela metade** até a época 20.

<!--en:d4b5f38f-->
- **Por que ela cai?** Amostras que cruzam a faixa pelo lado *desfavorável* ($\rho < 0.8$ para $\hat{A} > 0$) mantêm seu gradiente sem corte e são puxadas de volta para dentro.

<!--en:e23b8b0d-->
::: {.slide title="Decaimento da Entropia da Política: Execuções com vs. sem Corte"}

<!--en:0c7bed25-->
[Diagnósticos de Saturação]{.kicker}

<!--en:f5886b19-->
- **Decisão controlada:** o PPO cortado reduz gradualmente a entropia da política de $0.65$ para $0.25\text{ nats}$ ao longo de 60 atualizações à medida que domina o CartPole, desacelerado pelo bônus `entropy_coef = 0.01`.

<!--en:18353dab-->
- **Saturação sem corte:** sem o corte, a entropia da política despenca rapidamente rumo a $0\text{ nats}$ conforme passagens repetidas empurram as probabilidades das ações para $0$ e $1$.

<!--en:6c5dc029-->
::: {.slide title="Colapso das Razões e Tamanho Efetivo da Amostra" layout="tight"}

<!--en:57b01190-->
[Diagnósticos dos Pesos de Importância]{.kicker}

<!--en:8d819336-->
- Após 20 passagens sobre o mesmo lote inicial, as razões cortadas permanecem concentradas perto de $1.0$, enquanto as razões sem corte se acumulam perto de $0$ e de $2 \approx 1/\pi_{\theta_{\textrm{old}}}(a^*)$.

<!--en:80d07de8-->
::: {.slide title="Colapso das Razões e Tamanho Efetivo da Amostra (cont.)" layout="tight"}

<!--en:57b01190-2-->
[Diagnósticos dos Pesos de Importância]{.kicker}

<!--en:8470dad8-->
- **Tamanho efetivo da amostra ($N_{\textrm{eff}} = 1 / \sum_j \bar{w}_j^2$):** o PPO cortado retém **$N_{\textrm{eff}}/N \approx 96\%$–$97\%$** do lote na época 20, enquanto a saturação sem corte reduz $N_{\textrm{eff}}/N$ para cerca da metade ($\approx 47\%$–$55\%$, perto da média harmônica de $\pi_{\theta_{\textrm{old}}}(a^* \mid s)$).

<!--en:134ff6d0-->
::: {.slide title="PPO em Produção: Rollouts Vetorizados e Bootstraps no Corte"}

<!--en:5012f40d-->
[Arquitetura de Sistemas]{.kicker}

<!--en:361bdcc6-->
Implementações de produção (`cleanrl/ppo.py`) avançam $N = 8$ ambientes paralelos por um horizonte fixo $T = 32$ para formar um retângulo de rollout $32 \times 8$, fazem bootstrap na borda e treinam em minilotes embaralhados:

<!--en:58ff8598-->
**Duas armadilhas em produção:** (1) episódios inacabados no passo $T$ devem fazer bootstrap com $\hat{V}(s_T) \approx 100$ em vez de zero; (2) `SyncVectorEnv` do Gymnasium reinicia automaticamente no passo *seguinte* ao término, portanto essa transição deve ser mascarada da GAE.

<!--en:f1135f78-->
::: {.slide title="Teste de Conceitos: Limiares de Corte e Cortes por Truncamento"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:7c8d0c29-->
Teste sua intuição em três cálculos concretos:

<!--en:ac454583-->
1. **Identidade da primeira passagem:** na época 1 de um novo lote em que as vantagens $\hat{A}_t$ são padronizadas para média $0$ e variância unitária, quanto valem $\rho_t(\theta_{\textrm{old}})$, $L^{\textrm{CLIP}}(\theta_{\textrm{old}})$ e $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}})$?

<!--en:9c0f1fc1-->
2. **Largura relativa da faixa:** com $\epsilon_{\textrm{clip}} = 0.2$ e $\hat{A}_t > 0$, até qual nova probabilidade $\pi_\theta(a_t \mid s_t)$ o objetivo recompensa aumentar uma ação que tinha $\pi_{\theta_{\textrm{old}}} = 0.01$ contra $\pi_{\theta_{\textrm{old}}} = 0.60$?

<!--en:5e9dcf88-->
3. **Bootstrap esquecido no corte:** em um corte de rollout de 32 passos onde $\hat{V}(s_T) = 100$, $\gamma = 0.99$ e $\lambda = 0.95$, quanto cai a vantagem da GAE se o corte for mascarado por engano como terminal ($\hat{V}(s_T) = 0$) no passo $T-1$ e no passo $T-11$?

<!--en:557b98b6-->
**Respostas:**

<!--en:e21ea8be-->
1. Todo $\rho_t = 1$, logo $L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t = 0$, e $\nabla_\theta L^{\textrm{CLIP}}(\theta_{\textrm{old}}) = \frac{1}{N}\sum \hat{A}_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)$ (o gradiente de política exato de um passo).

<!--en:f86e7d3e-->
2. Até $1.2 \times 0.01 = \mathbf{0.012}$ (ganho absoluto de $+0.002$) para a ação rara, contra $1.2 \times 0.60 = \mathbf{0.72}$ (ganho de $+0.12$) para a ação comum.

<!--en:0ae2a3f8-->
3. No passo $T-1$ ela cai $\gamma \hat{V}(s_T) = \mathbf{99}$; dez passos antes ($T-11$), cai $(\gamma\lambda)^{10} \cdot 99 \approx \mathbf{54}$, punindo indevidamente boas ações antes do corte.

<!--en:96fd4c8a-->
::: {.slide title="Resumo: Otimização de Política do REINFORCE ao PPO"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:a33fcd14-->
| Método | Reutilização de dados por lote | Mecanismo de restrição do passo | Custo de otimização | Comportamento no CartPole (orçamento de $50\text{k}$) |

<!--en:be83de85-->
| **Ator-crítico + GAE** | $1$ passagem ($\rho_t = 1$) | Corte opcional da norma do gradiente | $1$ passo de primeira ordem | Atinge $\sim 450$ perto de $50{,}000$ passos |

<!--en:c3da831d-->
| **Razão de importância sem corte** | $K$ passagens sobre $\rho_t \hat{A}_t$ | Nenhum (razão desprotegida) | $K$ passos de primeira ordem | Colapsa para retorno $\sim 9$ em $K=20, \eta=10^{-2}$ |

<!--en:fd3944ad-->
| **TRPO** | $1$ passo com busca linear | KL média rígida $\bar{D}_{\textrm{KL}} \le \Delta_{\textrm{KL}}$ | Gradiente conjugado ($F\mathbf{x}=\mathbf{g}$) | Progresso monotônico, maior custo computacional por atualização |

<!--en:7a4ebd2a-->
| **PPO cortado** | $4$–$20$ épocas sobre $L^{\textrm{CLIP}}$ | Corte unilateral da razão $1 \pm \epsilon_{\textrm{clip}}$ | $K$ passos de primeira ordem do Adam | Resolve o CartPole ($475+$) em $\sim 25{,}000$ passos |
