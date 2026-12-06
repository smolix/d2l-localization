<!--en:fc3d36c5-->
# Otimização de Política Regularizada por KL

<!--en:d0beca46-->
Todo método do :numref:`chap_reinforcement_learning` e deste capítulo até aqui supôs que alguém havia escrito a recompensa explicitamente. Para um lago congelado ou um carrinho com uma haste, isso é fácil: alcançar o objetivo, manter a haste de pé. Para a maioria das tarefas que importam às pessoas, não é. Ninguém consegue escrever uma fórmula que pontue uma resposta útil, uma mudança de faixa segura ou uma demonstração legível. As pessoas conseguem, porém, olhar para duas tentativas e dizer qual preferem, e uma recompensa pode ser ajustada a essas comparações. Foi assim que os primeiros modelos de chat amplamente usados aprenderam a ser úteis: ajustou-se um modelo de recompensa a comparações humanas e, em seguida, treinou-se uma política contra ele :cite:`Christiano.Leike.Brown.ea.2017,ouyang2022training`.

<!--en:319e913c-->
Uma recompensa ajustada levanta uma questão que uma recompensa escrita à mão nunca levantou. O modelo só é preciso onde seus dados de comparação fornecem informação, e no restante ele chuta, enquanto um otimizador vasculha todo o espaço. Se o otimizador encontra uma região que as comparações nunca cobriram e onde a recompensa ajustada por acaso é alta, ele vai para lá, e a qualidade real despenca. O remédio adotado na prática consiste em cobrar da política por se afastar da política que gerou as comparações, mediante uma penalidade sobre a divergência KL em relação a essa referência. A região de confiança da :numref:`sec_ppo` limitava o quanto cada atualização se afastava da política anterior. Essa penalidade, em contrapartida, faz parte do próprio objetivo, de modo que altera a resposta e não apenas o caminho até ela; além disso, a resposta tem forma fechada: a distribuição de referência reponderada pela exponencial da recompensa.

<!--en:1cf39c2d-->
Primeiro construímos um mundo em grade (gridworld) cuja recompensa verdadeira conhecemos, ajustamos uma recompensa a partir de comparações e observamos um otimizador explorar suas lacunas. Em seguida, resolvemos o problema penalizado para uma única decisão, estendemos a solução para múltiplos passos e acompanhamos como a qualidade verdadeira sobe e depois cai à medida que a política se afasta da referência.

<!--en:148cb1bb-->
## Aprendendo uma Recompensa a Partir de Comparações

<!--en:ab86a2ac-->
Para ver o que dá errado, precisamos de uma tarefa cuja recompensa verdadeira conheçamos, de modo que possamos escondê-la do aprendiz e ainda assim avaliar o resultado. Um pequeno mundo em grade cumpre esse papel.

<!--en:9bc01399-->
### O Mundo em Grade e Sua Política de Referência

<!--en:e6484a88-->
O ambiente é uma grade $4 \times 4$ com movimentos determinísticos, mostrada na :numref:`fig_rl_reward_gridworld`. Um episódio começa na célula superior esquerda e termina quando entra no objetivo no canto inferior direito, que paga $+1$. Qualquer outro movimento custa $0.04$, e um movimento para qualquer uma das duas células de perigo lado a lado na segunda linha, a *faixa de perigo*, custa $1.5$. A recompensa verdadeira $r^*(s, a)$ é o pagamento da célula em que a ação $a$ entra a partir do estado $s$. As células são numeradas linha por linha, de modo que o início é o estado $0$, os perigos são os estados $5$ e $6$, e o objetivo é o estado $15$. As ações de $0$ a $3$ movem para a esquerda, para baixo, para a direita e para cima, e um movimento contra a parede deixa o agente onde está.

<!--en:4b24691b-->
![O mundo em grade desta seção. (a) Os episódios começam no estado 0 (S) e terminam no objetivo, estado 15 (G, $+1$); entrar em uma célula de perigo, 5 ou 6, custa $1.5$ e qualquer outro movimento custa $0.04$. Cada célula mostra em quantas das 1000 trajetórias de referência ela é visitada. (b) O suporte de cada par estado-ação: cada célula é dividida em quatro triângulos para os movimentos à esquerda, para baixo, à direita e para cima, sombreados pelo número de trajetórias que contêm o par (escala logarítmica); um X marca um par que nunca ocorre, e os oito movimentos que entram na faixa de perigo estão contornados.](../img/mdl-rl-reward-gridworld.svg)

<!--en:ba42d842-->
As comparações serão coletadas de trajetórias de uma política fixa, a *política de referência* $\pi_{\textrm{ref}}$. Tornamo-la competente, porém hesitante: um softmax dos valores ótimos de ação na temperatura $0.25$, $\pi_{\textrm{ref}}(a \mid s) \propto e^{Q^*(s, a)/0.25}$. No início, os dois movimentos em direção ao objetivo têm $Q^* = 0.59$ e os dois contra as paredes têm $0.52$, de modo que a referência escolhe cada bom movimento com probabilidade $0.28$ e cada movimento desperdiçado com $0.22$. Um movimento para um perigo vale cerca de $1.5$ a menos que as alternativas, o que o softmax converte em uma probabilidade em torno de $e^{-6}$, de modo que a referência raramente passa por lá. A célula constrói os arrays $P[s, a, s']$ e $r^*[s, a]$ como um `d2l.TabularMDP` (:numref:`sec_mdp`), calcula $Q^*$ executando `d2l.value_iteration` e aplicando mais um `backup` (:numref:`sec_valueiter`), e forma a referência:

<!--en:e10c125b-->
### Preferências e o Modelo de Bradley–Terry

<!--en:327a31ba-->
Uma comparação nos diz qual de duas trajetórias um avaliador preferiu, mas não por quanto. O modelo de Bradley–Terry :cite:`Bradley.Terry.1952` transforma essas respostas em um modelo estatístico. Ele atribui a cada candidata um escore escalar — aqui o retorno $r(\tau)$ de uma trajetória sob a recompensa $r$ — e trata uma comparação como uma observação ruidosa da diferença de escores:

<!--en:7e150e45-->
Assim, duas trajetórias com retornos iguais são preferidas em qualquer sentido com probabilidade de um meio, e uma diferença de uma unidade de retorno faz a melhor vencer cerca de três vezes em quatro.

<!--en:a29ac1a9-->
No mundo em grade, o retorno é linear na recompensa. Seja $\mathbf{c}(\tau)$ o vetor de contagens descontadas de visitas de uma trajetória, com um elemento por par estado-ação: o elemento $(s, a)$ soma $\gamma^t$ para cada passo $t$ em que a trajetória executa $a$ em $s$. Então $r(\tau) = \mathbf{c}(\tau)^\top r$, com a recompensa achatada em $64$ elementos, e ajustar a :eqref:`eq_bradley_terry` equivale a uma regressão logística com características $\mathbf{c}(\tau) - \mathbf{c}(\tau')$ e a recompensa como pesos. `sample_traj` retorna $\mathbf{c}(\tau)$ para uma trajetória de $\pi_{\textrm{ref}}$, que termina no objetivo ou após $40$ passos, e `X` empilha $1000$ delas. Rotulamos $6000$ pares aleatórios por sorteios binários com as probabilidades da :eqref:`eq_bradley_terry` sob $r^*$ e ajustamos $\hat r$ por subida de gradiente na log-verossimilhança, com um pequeno decaimento de pesos, $0.02$, para que o ajuste fique bem definido nos pares com poucos dados. `episodes` conta os episódios em que cada par ocorre, `core` marca os pares que ocorrem em pelo menos $50$, e `into` lista os quatro movimentos que entram na faixa de perigo por cima e pelos lados:

<!--en:4c863eed-->
O ajuste tem erro RMS de $0.19$ nos quarenta e seis pares de `core`. Nove pares nunca ocorrem: as quatro ações no objetivo, onde todo episódio já terminou, e os cinco marcados com X na :numref:`fig_rl_reward_gridworld`. Suas recompensas ajustadas permanecem no valor inicial zero. Os movimentos que entram na faixa de perigo por cima e pelos lados ocorrem em dois a quatro dos mil episódios cada, e os dois vindos de baixo nunca ocorrem. Isso é pouco demais para afastar uma recompensa ajustada de zero, onde os pesos começaram e para onde o decaimento de pesos os puxa; na realidade, cada um custa $1.5$. Um modelo neural de recompensa, em vez disso, extrapolaria segundo seu viés indutivo, para o bem ou para o mal (exercício :exref:`ex_regularized-neural-reward-models`).

<!--en:ba8a869f-->
### Invariância à Moldagem

<!--en:e9ce26e6-->
Um erro RMS de $0.19$ diante de custos por passo de $0.04$ parece grande, mas quase todo ele é invisível a qualquer comparação. A moldagem baseada em potencial, introduzida na :numref:`sec_mdp`, soma $\gamma \Phi(s') - \Phi(s)$ à recompensa de cada movimento de $s$ para $s'$, para uma função $\Phi$ nos estados com $\Phi = 0$ no objetivo, e a :numref:`sec_valueiter` provou que ela deixa a política ótima inalterada. Ao longo de uma trajetória, esses termos se cancelam de forma telescópica, de modo que toda trajetória a partir do estado $0$ que alcança o objetivo altera seu retorno pelo mesmo valor, $-\Phi(0)$. Toda comparação envolve duas trajetórias vindas do estado $0$, portanto o deslocamento se cancela em $r(\tau) - r(\tau')$, e a :eqref:`eq_bradley_terry` não consegue detectá-lo. (A trajetória em cada dez que é interrompida após quarenta passos mantém um termo final $\gamma^{40}\Phi(s_{40})$, pequeno demais para fixar $\Phi$.) As comparações, portanto, determinam a recompensa apenas a menos de moldagem por potencial e, entre as recompensas que elas não conseguem distinguir, o decaimento de pesos prefere aquela com os menores pesos.

<!--en:b1323ab7-->
A célula encontra o potencial cujo termo de moldagem melhor explica o erro do ajuste em `core`, no sentido de mínimos quadrados. A linha $(s, a)$ de `F` multiplica $\Phi$ para produzir $\gamma \sum_{s'} P(s' \mid s, a)\, \Phi(s') - \Phi(s)$, e descartar a última coluna impõe $\Phi(15) = 0$:

<!--en:fe01b9bd-->
Remover o termo de moldagem reduz o erro RMS para $0.03$: a menos de moldagem por potencial, o ajuste é bom onde há dados. O potencial sobe de cerca de $0.8$ no início para cerca de $0.9$ ao lado do objetivo; nas células de perigo, que nenhum par de `core` toca, ele permanece indeterminado. Um potencial assim subtrai cerca de $0.9$ do movimento que entra no objetivo e cerca de $(1 - \gamma) \times 0.8 = 0.04$ de todos os outros movimentos, exatamente o que mostram as recompensas impressas: o último movimento paga $0.09$ em vez de $1$, e um movimento comum custa $0.08$ em vez de $0.04$. Ambas as recompensas ordenam da mesma forma todo par de trajetórias a partir do estado $0$, e a ajustada tem pesos menores. Sob ela, os movimentos de perigo, estimados perto de zero, saem mais baratos do que um movimento comum.

<!--en:c2b6e132-->
Modelos de linguagem enfrentam a mesma invariância. Lá, uma comparação envolve duas respostas $y$ e $y'$ para o mesmo prompt $x$, e uma recompensa $r(x, y) + f(x)$, para qualquer função $f$ do prompt, prevê toda comparação exatamente como $r(x, y)$, de modo que uma recompensa aprendida só é identificada em relação a cada prompt (exercício :exref:`ex_regularized-identifiability`). Os métodos de gradiente de política não são afetados: subtrair da recompensa uma função do prompt equivale a um baseline, o que deixa o gradiente esperado inalterado (:numref:`sec_baselines`). A média do grupo no GRPO é um baseline desse tipo, exceto por incluir a própria recompensa da resposta, o que escala a atualização esperada por $(K-1)/K$ para grupos de $K$ respostas, como aquela seção mostrou.

<!--en:ab13107e-->
## Otimizando uma Recompensa Ajustada

<!--en:ea876bc4-->
Fazemos agora o que um agente faria com a recompensa ajustada: encontrar a política que a maximiza. Com a dinâmica conhecida, a iteração de valor a encontra. `plan` retorna a política determinística ótima para uma recompensa na forma de linhas one-hot. `ret` retorna o retorno exato de uma política a partir do estado $0$ por meio de `policy_value` da :numref:`sec_valueiter`, que resolve as equações lineares de Bellman $V^\pi = (I - \gamma P_\pi)^{-1} r_\pi$ de uma só vez. Planejamos uma vez na recompensa verdadeira e outra na ajustada, e avaliamos ambos os planos sob ambas as recompensas:

<!--en:0efb27ef-->
Sob a recompensa ajustada, o plano obtido em $\hat r$ pontua $-0.03$, acima do valor $-0.24$ do ótimo verdadeiro. A pontuação ajustada do ótimo verdadeiro fica $0.83$ abaixo de sua pontuação verdadeira, perto do deslocamento de moldagem $\Phi(0) = 0.78$, de modo que apenas diferenças entre pontuações ajustadas têm significado. Sob a recompensa verdadeira, os dois planos pontuam $-2.11$ e $+0.59$. O plano em $\hat r$ percorre $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$, atravessando diretamente ambas as células de perigo — uma rota tão curta quanto a segura pela borda e mais barata sob $\hat r$. A iteração de valor otimizou exatamente a recompensa que recebeu; a falha está na recompensa fora dos dados da referência. Em $24$ conjuntos de dados de preferências sorteados com sementes diferentes, o plano em $\hat r$ atravessa as células de perigo em $19$ e nunca alcança o objetivo em outros $4$; apenas um conjunto produz o ótimo verdadeiro.

<!--en:a8c22151-->
Essa falha tem nome. A lei de Goodhart afirma que uma medida perde seu valor assim que se torna uma meta. No aprendizado por reforço, diz-se que uma política que pontua alto sob uma recompensa especificada ou ajustada enquanto frustra o objetivo pretendido *burla* (hack) a recompensa — fenômeno conhecido como *manipulação de recompensa* — e muitos casos estão catalogados em :cite:`Krakovna.Uesato.Mikulik.ea.2020`. O bônus de aproximação da :numref:`sec_valueiter`, que fazia a política ótima andar em círculos para sempre, era o mesmo mecanismo com um erro escrito à mão. Aqui o erro é estatístico e reside onde os dados são escassos.

<!--en:14cc3d0d-->
## O Objetivo Regularizado por KL

<!--en:9b48f23f-->
A recompensa ajustada só merece confiança por onde a política de referência passou. Uma política que permanece próxima da referência permanece onde há dados, por isso cobramos pelo afastamento em relação a ela. A divergência KL é a medida natural aqui: é uma esperança sob a própria política, podendo ser estimada a partir das amostras dela mesma, e vale infinito para uma política que tome uma ação que a referência jamais toma. Para uma única decisão com recompensa $r(a)$ sobre um conjunto finito de ações, uma referência $\pi_{\textrm{ref}}$ e um coeficiente $\beta > 0$, o *objetivo regularizado por KL* é

<!--en:a905877c-->
O primeiro termo é a recompensa esperada, e o segundo subtrai $\beta$ unidades de recompensa para cada nat de divergência em relação à referência. O coeficiente $\beta$ é o peso da penalidade; a referência permanece fixa.

<!--en:929a3a5f-->
### O Ótimo em Forma Fechada para Uma Decisão

<!--en:e9a2c8e1-->
**Proposição.** Para $\beta > 0$, o objetivo da :eqref:`eq_kl_objective` é maximizado pela única política

<!--en:92915056-->
e o valor máximo é $\beta \log Z$.

<!--en:37fb2ef8-->
**Demonstração.** Por construção, $r(a) = \beta \log\big( \pi^\star(a) Z / \pi_{\textrm{ref}}(a) \big)$. Substituindo no objetivo, para qualquer política $\pi$,

<!--en:2bbcbce9-->
A desigualdade de Gibbs, demonstrada no :numref:`chap_mdl-information-theory`, afirma que a divergência restante é não negativa e vale zero exatamente quando $\pi = \pi^\star$. $\blacksquare$

<!--en:505d003f-->
Assim, o ótimo multiplica a referência por uma inclinação exponencial (exponential tilt) $e^{r/\beta}$ e renormaliza, e o valor atingido é uma função log-partição. A :numref:`fig_rl_kl_tilting` ilustra o produto para cinco ações. Ali, a referência é propositalmente não monótona na recompensa, e sua queda na segunda ação sobrevive a uma inclinação suave: o ótimo repondera a referência em vez de apenas ordenar as ações pela recompensa.

<!--en:6b6b1e4a-->
![O ótimo do objetivo penalizado como um produto. Cada linha multiplica a referência $\pi_{\textrm{ref}} = (0.30,\ 0.10,\ 0.25,\ 0.20,\ 0.15)$ pela inclinação $e^{r/\beta}$ para a recompensa $r = (0,\ 0.5,\ 1,\ 2,\ 3)$ e renormaliza, resultando em $\pi^\star$; a linha superior usa $\beta = 2$, e a inferior usa $\beta = 0.2$. A queda da referência em $a_2$ sobrevive em $\pi^\star$ na linha superior e é superada na linha inferior. As margens indicam os dois limites: $\beta \to \infty$ recupera a referência, e $\beta \to 0$ concentra toda a massa na melhor ação.](../img/mdl-rl-kl-tilting.svg)

<!--en:3912cca1-->
Dois casos de fronteira completam o enunciado. Primeiro, o ótimo herda o suporte da referência. Se $\pi_{\textrm{ref}}(a) = 0$, qualquer política que atribua massa a $a$ tem divergência infinita, e a :eqref:`eq_kl_optimum` atribui probabilidade zero a $a$, seja qual for sua recompensa. Segundo, quando $\beta \to 0$, o ótimo se concentra na melhor ação dentro do suporte de $\pi_{\textrm{ref}}$; se várias ações empatarem como melhores, o limite é a referência renormalizada sobre o conjunto empatado.

<!--en:ef79f783-->
Verificamos a proposição numericamente resolvendo a :eqref:`eq_kl_objective` com um método iterativo que nada sabe sobre a forma fechada. `solve_kl` executa subida de gradiente exponenciada: multiplica a política atual pela exponencial de um tamanho de passo vezes o gradiente, $r - \beta(\log(\pi/\pi_{\textrm{ref}}) + 1)$, e renormaliza no simplex. O termo $+1$ é igual para todas as ações e se cancela na normalização, por isso o código o omite:

<!--en:d0946f5e-->
À medida que $\beta$ cai de $5$ para $0.2$, a recompensa esperada sobe de $1.38$ para $2.99$ e a divergência passa de $0.02$ para $1.84$ nats. As duas linhas da :numref:`fig_rl_kl_tilting` correspondem aos ótimos em $\beta = 2$, com divergência de $0.15$ nats, e em $\beta = 0.2$. Comparamos agora cada iterado convergido com a :eqref:`eq_kl_optimum`, e o objetivo alcançado com $\beta \log Z$. `pi_star` avalia a forma fechada, subtraindo a maior recompensa dentro da exponencial para evitar estouro numérico; o deslocamento se cancela na normalização:

<!--en:aaaa20c5-->
Os iterados concordam com a forma fechada até a precisão de ponto flutuante em todos os valores de $\beta$, e o objetivo coincide com $\beta \log Z$ até seis casas decimais.

<!--en:ee151e74-->
### Quatro Consequências da Forma Fechada

<!--en:ef367dee-->
**Sem a penalidade, o ótimo é uma massa pontual.** Fazer $\beta \to 0$ na :eqref:`eq_kl_optimum` envia toda a massa para a ação de maior recompensa ou, em caso de empate, para a distribuição da referência restrita ao conjunto empatado. Esse é o problema sem regularização, cuja solução é o argmax. A afirmação diz respeito ao ótimo, não à trajetória de uma execução específica de treinamento. A entropia da política do PPO na :numref:`sec_ppo` caiu durante o treinamento, o que é compatível com o deslocamento rumo ao ótimo quase determinístico do objetivo do PPO com leve regularização de entropia. Uma penalidade com peso maior torna ótima uma política estocástica.

<!--en:fd0b6592-->
**O coeficiente interpola entre a referência e o argmax.** A forma fechada para valores muito grandes e muito pequenos de $\beta$:

<!--en:413ca2b2-->
Um $\beta$ grande reproduz a referência, um $\beta$ pequeno é guloso, e toda política intermediária é o ótimo exato para algum valor de $\beta$.

<!--en:09d1f14c-->
**Uma referência uniforme transforma a penalidade em um bônus de entropia.** Contra uma referência uniforme, $D_{\textrm{KL}}(\pi \Vert \textrm{uniform}) = \log |\mathcal{A}| - H(\pi)$, de modo que a penalidade equivale a um bônus $\beta H(\pi)$ pela entropia mais uma constante, e a :eqref:`eq_kl_objective` se torna o objetivo de *entropia máxima*. A forma fechada se especializa em um softmax da recompensa:

<!--en:fb4e22b1-->
Essa é a forma das políticas softmax da :numref:`sec_policygradient`. A regra de exploração de Boltzmann da :numref:`sec_exploration`, com $\beta$ como temperatura, é portanto o ótimo exato de um objetivo de um passo com bônus de entropia.

<!--en:3a4635a7-->
**O ótimo é uma distribuição a posteriori.** A forma fechada da :eqref:`eq_kl_optimum` tem a estrutura da regra de Bayes: $\pi_{\textrm{ref}}$ é uma distribuição a priori, $e^{r/\beta}$ é uma verossimilhança não normalizada, $\pi^\star$ é a distribuição a posteriori e $Z$ é a constante normalizadora. Métodos de controle como inferência se apoiam nessa identidade, interpretando recompensas como log-verossimilhanças de um evento chamado otimalidade e a otimização de política regularizada como inferência variacional :cite:`Levine.2018,Korbak.Perez.Buckley.2022`.

<!--en:5c57fe22-->
### A Fronteira para Uma Decisão

<!--en:a75526a0-->
Cada $\beta$ produz um ótimo, com uma recompensa esperada e uma divergência em relação à referência. Varrer $\beta$ traça a melhor recompensa alcançável em cada nível de divergência, a *fronteira recompensa–divergência*:

<!--en:0b136b8a-->
A fronteira começa na recompensa média da referência, $1.15$, e termina na massa pontual sobre a melhor ação, cuja divergência é $\log(1/0.15) = 1.90$ nats. Ela é crescente e côncava, com inclinação $\beta$ no ótimo correspondente a $\beta$ (exercício :exref:`ex_regularized-frontier-is-concave`), de modo que cada nat adicional rende menos recompensa. As duas linhas da :numref:`fig_rl_kl_tilting` são dois pontos dessa curva. A amostragem best-of-$N$, que sorteia $N$ respostas da referência e mantém a de maior recompensa, percorre esse mesmo eixo sem treinamento algum: sua divergência em relação à referência é no máximo $\log N - (N-1)/N$, cerca de $1.8$ nats para $N = 16$ :cite:`Gao.Schulman.Hilton.2023`. No mundo em grade traçaremos o mesmo tipo de curva, mas avaliando-a com a recompensa verdadeira em vez da recompensa otimizada.

<!--en:86785d58-->
### Região de Confiança versus Penalidade

<!--en:bed9e39b-->
Tanto as regiões de confiança quanto a penalidade em relação a uma referência fixa usam a divergência KL, mas em papéis distintos.

<!--en:eefab72b-->
> **Dois usos da divergência KL.** Uma **região de confiança** (:numref:`sec_ppo`) mede a divergência em relação ao *iterado anterior*. Ela limita cada atualização e protege uma aproximação local, e sua referência se move após cada atualização. Uma **penalidade com referência fixa** (esta seção) faz parte do objetivo e desloca o ótimo para a :eqref:`eq_kl_optimum`. O ajuste fino de modelos de linguagem no estilo PPO usa ambas: um substituto cortado em relação à política coletora para estabilizar as atualizações e uma penalidade na recompensa em relação ao modelo inicial congelado para controlar a política final :cite:`ouyang2022training`.

<!--en:1b3b3608-->
A forma fechada mostra aonde uma região de confiança sozinha conduz. Suponha que cada atualização resolva seu problema de região de confiança de forma exata, com peso $\tilde{\beta}$ sobre a divergência em relação ao iterado anterior, $\pi_{k+1} = \operatorname{argmax}_\pi \mathbb{E}_\pi[r] - \tilde{\beta} D_{\textrm{KL}}(\pi \Vert \pi_k)$, partindo de $\pi_0 = \pi_{\textrm{ref}}$. Pela proposição, cada passo multiplica a política por $e^{r/\tilde{\beta}}$, de modo que após $k$ passos obtemos

<!--en:fa291fc4-->
isto é, a forma fechada com coeficiente $\tilde{\beta}/k$. À medida que $k$ cresce, o coeficiente tende a zero e os iterados se aproximam da massa pontual sobre a melhor ação. Uma região de confiança molda o caminho, mas não o destino; somente uma referência fixa altera o ponto para onde os iterados convergem (exercício :exref:`ex_regularized-moving-reference`).

<!--en:c8649d96-->
### A Direção da Divergência

<!--en:5fd7646b-->
A penalidade $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ é a divergência *reversa* na taxonomia da :numref:`sec_mdl-fwd-vs-rev-kl`, uma esperança sob $\pi$ que pode ser estimada a partir das amostras da própria política. A forma fechada mostra como ela trata uma ação $a$ cuja recompensa fica abaixo da melhor por $\Delta(a) > 0$: em relação à melhor ação, sua probabilidade sob $\pi^\star$ é sua probabilidade de referência multiplicada por $e^{-\Delta(a)/\beta}$. A penalidade direta $D_{\textrm{KL}}(\pi_{\textrm{ref}} \Vert \pi)$ vale infinito para uma política que descarte qualquer ação tomada pela referência, e seu ótimo mantém cada ação acima de um piso da ordem de $\beta / \Delta(a)$ vezes sua probabilidade de referência (exercício :exref:`ex_regularized-forward-kl-penalty`). Ambas as direções mantêm com probabilidade positiva toda ação tomada pela referência para qualquer $\beta > 0$. Elas diferem na rapidez com que ações ruins desaparecem à medida que $\beta$ diminui: exponencialmente em $1/\beta$ sob a penalidade reversa, mas apenas linearmente em $\beta$ sob a direta.

<!--en:c2e395fc-->
## O Backup Suave

<!--en:47ba30c4-->
O mundo em grade não se resume a uma única decisão. Em um MDP, a penalidade é cobrada a cada passo, e o objetivo a partir do estado $0$ passa a ser

<!--en:b4ee811c-->
Em cada estado, a política enfrenta um problema de uma única decisão do tipo que acabamos de resolver. A questão é por qual recompensa essa decisão deve ser inclinada.

<!--en:98f74941-->
### Um Passo Antes do Fim

<!--en:a8b4f3bf-->
Na última decisão de um episódio, o valor de uma ação é sua própria recompensa, e a proposição se aplica literalmente: o ótimo ali é a referência inclinada por $e^{r/\beta}$, e o estado vale $\beta \log Z$. Um passo antes, o valor de uma ação é sua recompensa somada ao valor do estado a que ela conduz. Esse valor corresponde ao que a política ótima *naquele estado* alcança sob a penalidade, $\beta \log Z$, que é menor do que a melhor recompensa disponível ali. A política ótima no último passo escolhe aquela melhor ação apenas com certa probabilidade e também paga a penalidade.

<!--en:79cc524d-->
Um exemplo de dois passos torna essa diferença concreta. Seja a decisão de cinco ações da :numref:`fig_rl_kl_tilting` com $\beta = 2$ o último passo de um episódio; seu valor é $\beta \log Z = 1.44$, embora sua melhor recompensa seja $3$. Um passo antes, o agente escolhe entre entrar nessa decisão, o que não paga nada de imediato, e parar com uma recompensa garantida de $2$; a referência escolhe cada opção com probabilidade de um meio, e não há desconto. A célula inclina a primeira decisão uma vez pelo valor suave $1.44$ e outra pela melhor recompensa $3$, avaliando o objetivo penalizado de ambas as políticas de dois passos:

<!--en:00962bd3-->
Inclinar pelo valor suave atinge o ótimo, $\beta \log Z$ da primeira decisão. Inclinar pela melhor recompensa avalia a segunda decisão em $3$, embora a política penalizada ali ganhe apenas $1.44$, de modo que ela entra com frequência excessiva e perde cerca de $0.15$. A inclinação deve usar o valor que leva em conta todas as recompensas futuras *e* todas as penalidades futuras.

<!--en:f8b3ad01-->
### Iteração de Valor Suave

<!--en:2951065b-->
Escrever esse valor em cada estado fornece a forma geral. Seja $Q_\beta(s, a)$ o valor da ação $a$ no estado $s$ sob o objetivo penalizado, e $V_\beta(s)$ o valor do estado $s$. Aplicando a proposição em cada estado, com $Q_\beta(s, \cdot)$ no papel da recompensa,

<!--en:c0f3833b-->
e a política ótima é $\pi_\beta(a \mid s) \propto \pi_{\textrm{ref}}(a \mid s)\, e^{Q_\beta(s, a)/\beta}$. Essas são as equações de otimalidade de Bellman da :numref:`sec_valueiter` com o máximo sobre as ações substituído por um log-sum-exp ponderado pela referência, um *máximo suave* que tende ao máximo rígido sobre o suporte da referência quando $\beta \to 0$. O máximo rígido tem viés para cima quando os valores de ação são estimativas ruidosas, como a :numref:`sec_qlearning` demonstrou; o log-sum-exp, por ser convexo, também tem viés para cima, apenas de forma menos acentuada. Com uma referência uniforme, trata-se exatamente da iteração de valor suave do aprendizado por reforço de entropia máxima.

<!--en:b5fdcdf6-->
A iteração de valor resolveu as equações rígidas varrendo $V \leftarrow \max_a \textrm{backup}(V)$ a partir de $V = 0$. A mesma varredura com o máximo suave resolve a :eqref:`eq_soft_backup`. A demonstração de que a varredura rígida é uma contração (:numref:`subsec_vi_contraction`) usou apenas duas propriedades do máximo: ele é monótono, e somar uma constante a cada elemento soma essa mesma constante ao máximo. O máximo suave possui ambas as propriedades, portanto a varredura suave também é uma $\gamma$-contração, para todo $\beta > 0$ e toda referência (exercício :exref:`ex_regularized-soft-backup-transplanted`). `soft_max` calcula o máximo suave de cada linha de um array de valores de ação, após subtrair o máximo da linha por estabilidade numérica, e retorna junto a política inclinada. `soft_v` executa varreduras de `backup` seguidas de `soft_max`:

<!--en:fb3276ac-->
### Retorno Verdadeiro em Função do Orçamento de KL

<!--en:3a317166-->
Traçamos agora a fronteira no mundo em grade, com uma mudança: o otimizador vê a recompensa ajustada $\hat r$, e avaliamos com a verdadeira. Para cada um de $36$ valores de $\beta$ de $10$ até $10^{-2.5}$, `soft_v` calcula o ótimo penalizado exato $\pi_\beta$ para $\hat r$, e registramos seu retorno verdadeiro, seu retorno ajustado e sua divergência em relação à referência. Para a divergência, usamos a penalidade do objetivo do MDP, $\mathbb{E}_{\pi_\beta}\big[\sum_t \gamma^t D_{\textrm{KL}}\big(\pi_\beta(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\big]$ a partir do estado $0$. Ela coincide com a divergência KL entre as distribuições de trajetórias geradas por $\pi_\beta$ e $\pi_{\textrm{ref}}$ quando cada episódio também se encerra com probabilidade $1 - \gamma$ após cada passo (exercício :exref:`ex_regularized-trajectory-divergence`). O código pondera as divergências por estado `kl` por `visits`, o número esperado descontado de visitas a cada estado a partir do estado $0$, obtido com uma única resolução linear envolvendo a matriz de transição de $\pi_\beta$. Ele também registra o maior resíduo da :eqref:`eq_soft_backup` ao longo da varredura:

<!--en:b89dce5e-->
Cada ponto do gráfico é um ótimo exato do objetivo penalizado; o maior resíduo de Bellman fica abaixo de $10^{-10}$. O retorno ajustado cresce do início ao fim — e, para ótimos exatos, tem de crescer. Se $\beta_1 < \beta_2$ e os ótimos têm retornos ajustados $J_1, J_2$ e divergências $D_1, D_2$, a otimalidade fornece $J_1 - \beta_1 D_1 \geq J_2 - \beta_1 D_2$ e $J_2 - \beta_2 D_2 \geq J_1 - \beta_2 D_1$. Somando as duas desigualdades, obtemos $(\beta_2 - \beta_1)(D_1 - D_2) \geq 0$, logo $D_1 \geq D_2$, e a primeira desigualdade implica então $J_1 \geq J_2$.

<!--en:086a5e43-->
O retorno verdadeiro se comporta de outra maneira. Ele sobe de $-0.12$ na referência até $+0.53$ em $3.7$ nats, perto do ótimo verdadeiro de $+0.59$, e depois despenca para $-1.83$ à medida que a política se concentra na faixa de perigo. Um incentivo moderado sobre a recompensa ajustada melhora o retorno verdadeiro, enquanto um incentivo mais forte explora movimentos que os dados nunca mediram. Em $24$ conjuntos de dados de preferências, o pico se situa entre cerca de $+0.5$ e o ótimo $+0.59$ em alguns poucos nats, e o retorno verdadeiro cai depois dele em $21$ casos. Nos outros três, ele não cai dentro da faixa varrida: em um deles o ótimo ajustado coincide com o verdadeiro, e em dois os valores ajustados das rotas segura e perigosa quase empatam, de modo que o ótimo penalizado mantém a rota segura até $\beta = 10^{-2.5}$. Quão longe da referência fica o pico e quão profunda é a queda dependem de quão bem as comparações cobrem o perigo e de quanto ele custa. :citet:`Gao.Schulman.Hilton.2023` mediram essa mesma subida seguida de queda em modelos de linguagem otimizados contra um modelo de recompensa aprendido e avaliados por um modelo retido separadamente.

<!--en:3436b4dd-->
O pico do retorno verdadeiro é invisível ao otimizador, que enxerga apenas a curva ajustada — e essa curva cresce monotonicamente. Na prática, portanto, escolhe-se $\beta$ avaliando a política contra algo distinto do modelo de recompensa no qual ela foi treinada: comparações retidas, julgamentos humanos ou um verificador. Com uma referência uniforme, a mesma penalidade torna-se um bônus de entropia, e a :numref:`sec_sac` constrói um ator-crítico off-policy para ações contínuas que o maximiza. Seu crítico avalia a própria política sob a recompensa acrescida do bônus de entropia em vez de iterar o backup log-sum-exp; pela identidade na demonstração da proposição, ambos coincidem quando a política é a inclinada. A :numref:`sec_rl_sequences` aplica a forma fechada da :eqref:`eq_kl_optimum` à tarefa com verificador do :numref:`chap_reinforcement_learning`, onde ela prevê o valor de $\beta$ a partir do qual uma resposta evasiva deixa de compensar. Todo método visto até aqui aprendeu a partir de amostras novas da política atual ou de um modelo conhecido; a :numref:`sec_dqn` pergunta se uma rede consegue aprender valores de ação a partir de transições armazenadas de qualquer política, tal como fazia a tabela Q da :numref:`sec_qlearning`.

<!--en:30ac03ff-->
## Resumo

<!--en:ee16d8bf-->
Uma recompensa ajustada a comparações só é precisa onde há comparações. Comparações entre trajetórias que partem de um mesmo início não enxergam uma moldagem por potencial da recompensa, e pares nunca cobertos pelos dados mantêm o valor com que o ajuste começou. Um otimizador explora essas lacunas: no mundo em grade, o plano sobre a recompensa ajustada atravessa células de perigo nas quais a referência raramente entrava. Penalizar a divergência KL em relação à referência altera o próprio objetivo, e seu ótimo exato é a referência inclinada por $e^{r/\beta}$, com valor $\beta \log Z$; uma referência uniforme converte a penalidade em um bônus de entropia. Em um MDP, a inclinação usa o valor suave de ação, que satisfaz uma equação de Bellman com um log-sum-exp no lugar do máximo. Ao varrer o peso da penalidade, o retorno ajustado cresce monotonicamente enquanto o retorno verdadeiro atinge um pico em uma divergência moderada e depois cai, de modo que o peso precisa ser escolhido por uma avaliação que o otimizador não vê.

<!--en:2294243a-->
## Exercícios

<!--en:7c33e22b-->
1. **Identificabilidade e escala.** O modelo de Bradley–Terry da
   :eqref:`eq_bradley_terry` é ajustado a comparações de duas respostas $y$ e
   $y'$ para o mesmo prompt $x$.
    1. Mostre que substituir $r(x, y)$ por $r(x, y) + f(x)$, para qualquer função $f$
       do prompt, mantém inalterada a verossimilhança de qualquer conjunto de dados desse tipo.
       Reciprocamente, ligue duas respostas para $x$ por uma aresta sempre que o conjunto de dados
       as comparar. Mostre que duas recompensas que atribuem a mesma probabilidade de preferência
       a todo par comparado diferem por uma constante em cada
       componente conexa desse grafo. O que é identificado quando o grafo
       de um prompt possui várias componentes?
    1. Suponha que os anotadores rotulem segundo
       $P(y \succ y') = \sigma\big(\omega\, (r^*(x, y) - r^*(x, y'))\big)$ para
       alguma consistência $\omega > 0$, e que a :eqref:`eq_bradley_terry` seja
       ajustada por máxima verossimilhança com dados ilimitados. Qual recompensa o
       ajuste recupera?
    1. Mostre que o ótimo da :eqref:`eq_kl_optimum` para a recompensa ajustada com
       coeficiente $\beta$ coincide com o ótimo para $r^*$ com coeficiente
       $\beta / \omega$. Suponha que $\beta$ tenha sido calibrado contra um modelo de
       recompensa ajustado aos rótulos de um grupo de anotadores. Quão forte é a
       penalidade dada pelo mesmo $\beta$ para um modelo de recompensa ajustado aos rótulos de
       um grupo menos consistente, isto é, com um $\omega$ menor?
   :exlabel:`ex_regularized-identifiability`

<!--en:04925396-->
1. [code] **Divergência de trajetórias.** Seja $p_\pi(\tau)$ a probabilidade
   de que uma política $\pi$, iniciada no estado $0$, produza a trajetória
   $\tau = (s_0, a_0, s_1, a_1, \ldots, s_T)$ de horizonte fixo $T$.
    1. Mostre que
       $$D_{\textrm{KL}}\big(p_\pi \Vert p_{\pi_{\textrm{ref}}}\big) = \mathbb{E}_\pi\Big[\sum_{t=0}^{T-1} D_{\textrm{KL}}\big(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t)\big)\Big].$$
       Quais fatores de $p_\pi(\tau)$ se cancelam, e por que a divergência pode
       portanto ser estimada a partir de trajetórias de $\pi$ sem um modelo das
       transições?
    1. Suponha agora que a trajetória termine após cada passo com probabilidade
       $1 - \gamma$, independentemente das ações. Mostre que a divergência
       entre as duas distribuições de trajetórias se torna a soma descontada
       das divergências por estado que a varredura da :numref:`subsec_kl_budget`
       acrescenta a `kls` como `visits @ kl`.
    1. Tome a política $\pi_\beta$ no pico do retorno verdadeiro naquela
       varredura. Calcule a média de $\mathbf{c}(\tau)^\top \log(\pi_\beta / \pi_{\textrm{ref}})$,
       com o logaritmo tomado elemento a elemento e achatado como
       $\mathbf{c}(\tau)$, sobre 2000 trajetórias geradas por
       `sample_traj(mdp, pi, rng, T=400)`, e compare a média com a
       divergência de $3.7$ nats impressa no pico. Alguns dos
       valores por trajetória são negativos. Por que isso não contradiz a
       desigualdade de Gibbs?
   :exlabel:`ex_regularized-trajectory-divergence`

<!--en:c36bea5f-->
1. [code] **Backup suave no lago.** A demonstração na
   :numref:`subsec_vi_contraction` usou uma propriedade do máximo,
   $|\max_a f(a) - \max_a g(a)| \leq \max_a |f(a) - g(a)|$.
    1. Seja
       $m_\beta(f) = \beta \log \sum_a \pi_{\textrm{ref}}(a)\, e^{f(a) / \beta}$.
       Mostre que $m_\beta$ é monótono e que
       $m_\beta(f + c) = m_\beta(f) + c$ para toda constante $c$, e deduza
       que $m_\beta$ satisfaz a mesma propriedade que o máximo. Conclua que o
       backup da :eqref:`eq_soft_backup` é uma $\gamma$-contração para todo
       $\beta > 0$ e toda referência.
    1. Aplique `soft_v` ao lago escorregadio da :numref:`sec_valueiter`, construído
       como um `d2l.TabularMDP`, com referência uniforme. Trace
       $V_\beta(s_0)$ em função de $\beta$ em uma grade logarítmica de $10^{-4}$ a
       $10^2$. De quais dois valores calculados na :numref:`sec_valueiter` a
       curva se aproxima em suas duas extremidades? Explique com o objetivo regularizado
       por que a curva é monótona.
    1. Em torno de qual $\beta$ o valor $V_\beta(s_0)$ fica a meio caminho entre os dois
       limites? Compare esse coeficiente com as diferenças entre os
       valores ótimos de ação $Q^*(s_0, a)$ do lago.
   :exlabel:`ex_regularized-soft-backup-transplanted`

<!--en:59667d0f-->
1. [extended] **Modelos neurais de recompensa.** ● O ajuste linear de `r_hat` deixa
   os pares sem dados próximos de zero, ao passo que um modelo neural de recompensa
   extrapola de acordo com seu viés indutivo. Substitua os 64 pesos `w`
   pelas saídas de um perceptron multicamadas com duas camadas ocultas de 64
   unidades ReLU, uma saída por par estado-ação, e fixe em zero a linha correspondente ao objetivo.
   Treine-o nos mesmos `D` e `y` com a log-verossimilhança negativa de Bradley–Terry,
   usando o Adam com taxa de aprendizado $0.01$, por 2000 passos em lote completo.
    1. Treine um modelo cuja entrada seja uma codificação one-hot do estado e da
       ação, e outro cuja entrada consista nas duas coordenadas da grade do estado,
       escaladas para $[0, 1]$, junto com uma codificação one-hot da ação, usando
       quatro sementes para cada um. Para cada modelo, reporte o erro RMS em `core`, as
       recompensas ajustadas dos movimentos `into` que entram nas células de perigo e o retorno
       verdadeiro de `plan`.
    1. Repita a varredura da :numref:`subsec_kl_budget` sobre cada recompensa ajustada.
       Qual representação precisa da penalidade? Qual propriedade da sua entrada
       explica a diferença?
   :exlabel:`ex_regularized-neural-reward-models`

<!--en:3547baff-->
1. **Inclinação da fronteira.** ● Escreva $u = 1 / \beta$, e sejam
   $R(u)$ e $D(u)$ a recompensa esperada e a
   divergência $D_{\textrm{KL}}(\pi^\star \Vert \pi_{\textrm{ref}})$ do
   ótimo da :eqref:`eq_kl_optimum`.
    1. Mostre que $R(u) = \frac{d}{du} \log Z$ e que
       $R'(u) = \textrm{Var}_{\pi^\star}(r)$. Em seguida, use o valor
       $\beta \log Z$ da proposição para mostrar que
       $D'(u) = u\, \textrm{Var}_{\pi^\star}(r)$.
    1. Conclua que a fronteira traçada por `front` e `kl_f` tem inclinação
       $\beta$ no ponto $\pi^\star$, e que ela é crescente e côncava
       sempre que $r$ não for constante no suporte de $\pi_{\textrm{ref}}$.
    1. Mostre que $\pi^\star$ também resolve o problema restrito
       $\max_\pi \mathbb{E}_\pi[r]$ sujeito a
       $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) \leq D(u)$. Qual
       quantidade do problema restrito $\beta$ passa a representar?
    1. A amostragem best-of-$N$ sorteia $N$ amostras independentes de
       $\pi_{\textrm{ref}}$ e mantém a de maior recompensa. Quando
       a recompensa tem distribuição contínua sob a referência, mostre
       que a divergência da distribuição best-of-$N$ em relação à referência
       é $\log N - (N-1)/N$. Para o bandit de cinco ações `p_ref`, `r`, cujas
       recompensas são distintas e crescentes, o best-of-$N$ escolhe a ação $a$ com
       probabilidade $F(a)^N - F(a-1)^N$, em que $F(a)$ é a probabilidade de referência
       acumulada das ações até $a$. Trace sua recompensa esperada contra
       sua divergência para $N = 1, \ldots, 16$, junto com `front` e
       `kl_f`. Quão perto ela chega da fronteira, e sua
       divergência permanece abaixo de $\log N - (N-1)/N$?
   :exlabel:`ex_regularized-frontier-is-concave`

<!--en:693808f2-->
1. **Uma referência móvel.** ● A região de confiança da :numref:`sec_ppo` mede
   a divergência em relação ao iterado anterior. Esta seção mostrou que a
   atualização idealizada
   $\pi_{k+1} = \operatorname{argmax}_\pi\ \mathbb{E}_\pi[r] - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k)$,
   iniciada em $\pi_0 = \pi_{\textrm{ref}}$, converge para o argmax.
    1. Adicione agora a penalidade com referência fixa da :eqref:`eq_kl_objective`, como
       faz o ajuste fino no estilo PPO, de modo que $\pi_{k+1}$ maximize
       $$\mathbb{E}_\pi[r] - \beta\, D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}}) - \tilde{\beta}\, D_{\textrm{KL}}(\pi \Vert \pi_k).$$
       Mostre que, a menos de uma constante,
       $$\log \pi_{k+1} = \frac{\beta \log \pi_{\textrm{ref}} + \tilde{\beta} \log \pi_k + r}{\beta + \tilde{\beta}},$$
       e encontre o limite de $\pi_k$. Qual coeficiente determina o limite?
       Com que velocidade esse limite é alcançado?
    1. Mostre que a recorrência do item (a) corresponde à atualização de `solve_kl` com um
       tamanho de passo adequado, e expresse esse tamanho de passo em função de $\beta$ e
       $\tilde{\beta}$. Quais dos tamanhos de passo convergentes de
       `solve_kl` não têm interpretação como região de confiança?
   :exlabel:`ex_regularized-moving-reference`

<!--en:e63cf181-->
1. [code] **Penalidade por KL direta.** ● A :numref:`subsec_kl_direction` contrasta
   a divergência reversa da :eqref:`eq_kl_objective` com a direta.
   Substitua a penalidade pela divergência direta,
   $$\max_\pi\ \mathbb{E}_{a \sim \pi}\big[r(a)\big] - \beta\, D_{\textrm{KL}}\big(\pi_{\textrm{ref}} \Vert \pi\big).$$
    1. Introduza um multiplicador $m$ para a restrição
       $\sum_a \pi(a) = 1$ e mostre que o ótimo é
       $\pi(a) = \beta\, \pi_{\textrm{ref}}(a) / (m - r(a))$, em que
       $m > \max_a r(a)$ é o único valor para o qual essas
       probabilidades somam um.
    1. Seja $\Delta(a) = \max_{a'} r(a') - r(a) > 0$ a lacuna de recompensa de uma
       ação subótima $a$. Quando $\beta \to 0$, com que rapidez
       $\pi(a) / \pi_{\textrm{ref}}(a)$ tende a zero sob a penalidade direta, e
       com que rapidez sob a penalidade reversa?
    1. Para o bandit de cinco ações `p_ref`, `r`, calcule o ótimo direto
       por bisseção em $m$. Para cada penalidade, encontre o valor de $\beta$ no qual
       a recompensa esperada do ótimo é $2.9$, e compare os dois ótimos
       ação por ação. Quais ações recebem maior probabilidade sob a
       penalidade direta, e como isso confirma a
       :numref:`subsec_kl_direction`?
   :exlabel:`ex_regularized-forward-kl-penalty`

<!--en:0f5b6bb5-->
[Discussões](https://d2l.discourse.group/t/36803)

<!--en:60efa131-->
Otimização de Política Regularizada por KL e Exploração Indevida da Recompensa<br>**preferências de Bradley–Terry · invariância à moldagem por potencial · lei de Goodhart · ótimo com inclinação exponencial · iteração de valor suave**

<!--en:62e11ffe-->
::: {.slide title="Quando a Recompensa Precisa Ser Aprendida por Comparações"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:c9a7dd85-->
- **O pipeline de RLHF:** executar rollouts de uma política de referência $\pi_{\textrm{ref}}$, ajustar um modelo de recompensa $\hat{r}$ a comparações humanas aos pares $\tau \succ \tau'$ e otimizar uma política contra $\hat{r}$.

<!--en:000286a9-->
- **Exploração indevida da recompensa (lei de Goodhart):** como $\hat{r}$ só é precisa no suporte de $\pi_{\textrm{ref}}$, uma política sem regularização explora pontos cegos fora do suporte, a menos que seja ancorada por $-\beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$.

<!--en:0a23d353-->
::: {.slide title="Um Mundo em Grade 4x4 com Recompensa Verdadeira Oculta"}

<!--en:1d93fbaf-->
[Benchmark Experimental]{.kicker}

<!--en:92ce2519-->
- Para auditar o aprendizado e a exploração indevida de recompensas contra o ground truth, constrói-se um mundo em grade determinístico $4 \times 4$ ($\gamma = 0.95$) do estado inicial $0$ (S) até o objetivo absorvente $15$ (G, $+1.0$):
  - movimentos comuns custam $-0.04$; entrar nas duas **células de perigo** ($5$ e $6$) custa **$-1.50$**.

<!--en:6a599203-->
- A política de referência $\pi_{\textrm{ref}}(a \mid s) \propto \exp(Q^*(s, a)/0.25)$ é competente, porém hesitante: evita a faixa de perigo ($p \approx e^{-6}$), entrando nas células de perigo em apenas $2$–$4$ de $1{,}000$ rollouts.

<!--en:0ba5d7c3-->
::: {.slide title="Ajustando um Modelo de Recompensa via Regressão de Bradley–Terry"}

<!--en:fe8f9b16-->
[Aprendizado de Preferências]{.kicker}

<!--en:0029343d-->
- **Linearidade nas contagens descontadas:** com $c_{s,a}(\tau) = \sum_{t:(s_t,a_t)=(s,a)} \gamma^t$, o retorno da trajetória é $r(\tau) = \mathbf{c}(\tau)^\top \mathbf{r}$.

<!--en:d66b1b22-->
- **Regressão logística:** ajustar $\hat{\mathbf{r}}$ em $6{,}000$ comparações equivale a uma regressão logística com regularização $L_2$ ($\lambda_{\textrm{wd}} = 0.02$) sobre as diferenças de contagem $\mathbf{c}(\tau) - \mathbf{c}(\tau')$.

<!--en:b1640cab-->
::: {.slide title="Onde a Recompensa Ajustada É Precisa — e Onde Ela Falha"}

<!--en:39eac7ed-->
[Cobertura do Suporte]{.kicker}

<!--en:c76fc4fb-->
Inspecionar a recompensa ajustada $\hat{r}$ nos 64 pares estado-ação revela uma divisão nítida entre regiões bem amostradas e regiões escassas:

<!--en:87bb6358-->
**O ponto cego de dados escassos:** como movimentos para as células de perigo ($5$ e $6$) aparecem em apenas $2$–$4$ episódios de $1{,}000$, o decaimento de pesos mantém suas recompensas ajustadas perto de **$0.00$**, em vez do custo verdadeiro **$-1.50$**.

<!--en:63dd8438-->
::: {.slide title="Por Que Comparações Não Enxergam a Moldagem Baseada em Potencial"}

<!--en:0eddf6f1-->
[Identificabilidade e Moldagem]{.kicker}

<!--en:74c5a004-->
Por que o erro RMS nos 46 pares bem visitados de `core` é $0.193$ quando os custos comuns por passo são de apenas $0.04$?

<!--en:4698005e-->
- **Invariância à moldagem por potencial:** somar $\gamma \Phi(s') - \Phi(s)$ (com $\Phi(\textrm{goal}) = 0$) produz cancelamento telescópico ao longo de toda trajetória que parte de $s_0$ e atinge o objetivo, deslocando cada retorno $r(\tau)$ pela mesma constante $-\Phi(s_0)$.

<!--en:deeb709f-->
- Em qualquer comparação $r(\tau) - r(\tau')$, o deslocamento constante $-\Phi(s_0)$ se cancela por completo, de modo que preferências aos pares identificam $r$ apenas a menos de um potencial $\Phi$:

<!--en:d56ea940-->
- O decaimento de pesos escolhe o representante de norma mínima ($\Phi(0) \approx 0.78$), precificando movimentos comuns em $\approx -0.08$ — o que faz os movimentos de perigo não medidos ($\hat{r} \approx 0$) parecerem *mais baratos* que passos normais.

<!--en:6f9406e3-->
::: {.slide title="Exploração Indevida da Recompensa em Ação: Atravessando os Perigos"}

<!--en:b1153ea4-->
[Lei de Goodhart]{.kicker}

<!--en:1ba78b97-->
Ao executar a iteração de valor exata (`plan`) sobre a recompensa ajustada $\hat{r}$ e avaliar a política determinística resultante tanto sob $\hat{r}$ quanto sob a recompensa verdadeira oculta $r^*$:

<!--en:00918c00-->
- **Explorando o ponto cego:** sob $\hat{r}$, o caminho mais curto $0 \to 1 \to 5 \to 6 \to 7 \to 11 \to 15$ atravessando diretamente ambas as células de perigo pontua $-0.03$ (superando os $-0.24$ do caminho ótimo verdadeiro), mas obtém um catastrófico **$-2.11$** sob $r^*$.

<!--en:0c50eab9-->
- Em 24 conjuntos de dados de preferências independentes, planejar sobre $\hat{r}$ atravessa os perigos em 19 conjuntos e entra em ciclo infinito em 4.

<!--en:0ea9374f-->
::: {.slide title="O Objetivo Regularizado por KL para Uma Única Decisão"}

<!--en:1eacb2e4-->
[Regularização por KL]{.kicker}

<!--en:7df0ddae-->
- **Ótimo com inclinação exponencial:** para qualquer $\beta > 0$, $\pi^\star(a) = \frac{1}{Z}\,\pi_{\textrm{ref}}(a)\,e^{r(a)/\beta}$ com função de partição $Z = \sum_{a'} \pi_{\textrm{ref}}(a')\,e^{r(a')/\beta}$.

<!--en:046f5163-->
- **Valor ótimo exato:** pela desigualdade de Gibbs, qualquer política $\pi$ atinge valor objetivo $\beta \log Z - \beta D_{\textrm{KL}}(\pi \Vert \pi^\star) \le \beta \log Z$.

<!--en:a321ffd1-->
::: {.slide title="Visualizando a Inclinação Exponencial em Diferentes Temperaturas"}

<!--en:31c05391-->
[Geometria da Inclinação]{.kicker}

<!--en:b4fd3b32-->
- A política ótima $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ **repondera** a distribuição de referência em vez de ordenar ações apenas pela recompensa:
  - **Preservação do suporte:** toda ação com $\pi_{\textrm{ref}}(a) = 0$ mantém $\pi^\star(a) = 0$ independentemente de $r(a)$.
  - **Inclinação suave ($\beta = 2$):** a queda de $\pi_{\textrm{ref}}$ em $a_2$ sobrevive em $\pi^\star$ ($D_{\textrm{KL}} = 0.15\text{ nats}$).
  - **Inclinação forte ($\beta = 0.2$):** a massa se concentra na ação de maior recompensa $a_5$ ($D_{\textrm{KL}} = 1.84\text{ nats}$).

<!--en:b2c31340-->
::: {.slide title="Verificação Numérica com Gradiente Exponenciado"}

<!--en:7433f6af-->
[Verificação]{.kicker}

<!--en:abb9a2c7-->
Executar a subida iterativa de gradiente exponenciado $\pi \leftarrow \pi \odot \exp\big(\eta(r - \beta \log(\pi/\pi_{\textrm{ref}}))\big)$ confirma a forma fechada $\pi^\star$ e o valor log-partição $\beta \log Z$ até a precisão de máquina:

<!--en:fcf3c642-->
::: {.slide title="Quatro Consequências Estruturais da Forma Fechada"}

<!--en:53d05ada-->
[Propriedades Unificadoras]{.kicker}

<!--en:1620a229-->
| Propriedade / limite | Especialização matemática de $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | Implicação para aprendizado por reforço |

<!--en:cf62aa33-->
| **1. Limite sem regularização ($\beta \to 0$)** | Concentra-se em $\operatorname{argmax}_{a \in \textrm{supp}(\pi_{\textrm{ref}})} r(a)$ | Sem penalidade, a política ótima é determinística |

<!--en:728a8b23-->
| **2. Penalidade alta ($\beta \to \infty$)** | $\pi^\star(a) \to \pi_{\textrm{ref}}(a)$ com $D_{\textrm{KL}} \to 0$ | $\beta$ interpola suavemente de $\pi_{\textrm{ref}}$ ao argmax guloso |

<!--en:4117a45c-->
| **3. Referência uniforme ($\pi_{\textrm{ref}} = 1/|\mathcal{A}|$)** | $-D_{\textrm{KL}}(\pi \Vert \textrm{unif}) = H(\pi) - \log |\mathcal{A}| \implies \pi^\star = \textrm{softmax}(r/\beta)$ | RL de entropia máxima (§{sec_sac} SAC) e exploração de Boltzmann |

<!--en:469539a3-->
| **4. Forma variacional bayesiana** | Priori $\pi_{\textrm{ref}}(a) \times$ verossimilhança $e^{r(a)/\beta} / Z = \textrm{Posterior } \pi^\star(a)$ | Controle como inferência e otimização direta de preferências (§{sec_rl_sequences}) |

<!--en:4bb0eb0d-->
::: {.slide title="A Fronteira Côncava Recompensa–Divergência"}

<!--en:d58e6851-->
[Fronteira de Pareto]{.kicker}

<!--en:f31ba800-->
- Varrer $\beta$ de $10^{1.5}$ até $10^{-1.5}$ traça a **fronteira recompensa–divergência**: a máxima recompensa esperada alcançável em cada orçamento de KL $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$.

<!--en:ca92b4a5-->
- A fronteira é estritamente crescente e côncava com inclinação $\beta$, terminando em $\log(1/\pi_{\textrm{ref}}(a^*)) = \log(1/0.15) = 1.90\text{ nats}$.

<!--en:1f231e5f-->
- **Amostragem best-of-$N$:** sortear $N$ amostras de $\pi_{\textrm{ref}}$ e manter a de maior pontuação percorre esse mesmo eixo com $D_{\textrm{KL}} \le \log N - (N-1)/N$ ($\approx 1.83\text{ nats}$ para $N=16$).

<!--en:cec7dca3-->
::: {.slide title="Região de Confiança vs. Penalidade Fixa e Direção da KL"}

<!--en:55980d3b-->
[Distinções Críticas]{.kicker}

<!--en:efb1c591-->
- **Região de confiança móvel (§{sec_ppo}) vs. penalidade fixa (§{sec_regularized}):** penalizar a divergência até o *iterado anterior* $\pi_k$ acumula inclinações $\pi_k(a) \propto \pi_{\textrm{ref}}(a) e^{k\,r(a)/\tilde{\beta}}$ e ainda converge para o argmax guloso; somente uma $\pi_{\textrm{ref}}$ **congelada** muda o destino.

<!--en:053aa4f3-->
- **KL reversa vs. direta:** a KL reversa $D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ suprime ações ruins exponencialmente ($\propto e^{-\Delta(a)/\beta}$), enquanto a KL direta mantém um piso linear ($\approx \beta / \Delta(a)$).

<!--en:dda07cdb-->
::: {.slide title="Decisões em Múltiplos Passos: Por Que Inclinar pelo Valor Suave?"}

<!--en:77a6a3fc-->
[De Bandits a MDPs]{.kicker}

<!--en:1d675221-->
Em um MDP sequencial no qual $-\beta D_{\textrm{KL}}(\pi(\cdot \mid s_t) \Vert \pi_{\textrm{ref}}(\cdot \mid s_t))$ é cobrado a cada passo, quanto vale o próximo estado $s'$?

<!--en:56269d08-->
- **Demonstração em dois passos:** suponha que a decisão de 5 ações em $\beta = 2$ seja o passo final: sua melhor ação paga $r_{\max} = 3.0$, mas a política ótima penalizada ali obtém valor suave $V_{\textrm{next}} = \beta \log Z = 1.44$.

<!--en:dc6d0d97-->
- Um passo antes, o agente escolhe entre entrar nesse estado ($r=0$) ou parar ($r=2$):

<!--en:26beb1ea-->
- **Conclusão:** inclinar a primeira decisão pelo máximo rígido $3.0$ entra vezes demais e perde valor objetivo ($1.592 < 1.740$). Cada passo deve inclinar pelo **valor suave** $\beta \log Z$, que contabiliza todas as recompensas futuras *e* penalidades futuras de KL.

<!--en:82061e68-->
::: {.slide title="Iteração de Valor Suave em Processos de Decisão de Markov"}

<!--en:63e30298-->
[O Backup Suave de Bellman]{.kicker}

<!--en:9a4ac249-->
A forma fechada em cada estado substitui o $\max_a$ rígido da iteração de valor por um **log-sum-exp** ponderado pela referência:

<!--en:c9412cea-->
Como $m_\beta(Q) = \beta \log \sum_a \pi_{\textrm{ref}}(a) e^{Q(a)/\beta}$ é monótono e equivariante a deslocamentos ($m_\beta(Q + c) = m_\beta(Q) + c$), o operador suave de Bellman é uma **$\gamma$-contração** em $\|\cdot\|_\infty$ para todo $\beta > 0$.

<!--en:01fdfcc2-->
::: {.slide title="Retorno Verdadeiro vs. Retorno Ajustado ao Longo do Orçamento de KL"}

<!--en:def8f603-->
[Curva de Sobreotimização]{.kicker}

<!--en:eeb397a5-->
- Resolver `soft_v` sobre a recompensa ajustada $\hat{r}$ em 36 temperaturas $\beta \in [10^{-2.5}, 10^1]$ traça a clássica **curva de sobreotimização em RLHF** (Gao et al., 2023):
  - **Retorno ajustado (laranja):** cresce monotonicamente conforme $\beta$ diminui e a KL de trajetória aumenta.
  - **Retorno verdadeiro (azul):** sobe de $-0.12$ ($\pi_{\textrm{ref}}$) até um pico de **$+0.53$ em $3.7\text{ nats}$** (perto de $V^* = +0.59$) e depois despenca para **$-1.83$** quando a política entra na faixa de perigo não medida.

<!--en:90573b49-->
::: {.slide title="Teste de Conceitos: Moldagem, Limiares e Best-of-N"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:d1855d6f-->
Resolva estas três questões a partir da teoria desta seção:

<!--en:6a85c1aa-->
1. **Invariância ao baseline do prompt:** no aprendizado de preferências em LLMs, por que substituir $r(x, y)$ por $r(x, y) + f(x)$ para qualquer função $f(x)$ do prompt mantém tanto a verossimilhança de Bradley–Terry quanto a política inclinada $\pi^\star(y \mid x)$ completamente inalteradas?

<!--en:9dc8b00d-->
2. **Limiar da brecha:** em um prompt $x$, a política de referência prefere uma resposta normal a uma resposta “evasiva” por log-chances $4$ ($\pi_{\textrm{ref}}(\textrm{hedge})/\pi_{\textrm{ref}}(\textrm{normal}) = e^{-4}$), mas um modelo de recompensa falho paga $+1$ a mais de recompensa à resposta evasiva. Para quais valores de $\beta$ a política $\pi^\star$ prefere a resposta normal?

<!--en:2d312fd4-->
3. **Seleção de $\beta$:** por que um algoritmo que otimiza $\hat{r}(s,a) - \beta D_{\textrm{KL}}$ nunca consegue detectar o pico do retorno verdadeiro apenas pelas suas próprias métricas de treinamento?

<!--en:557b98b6-->
**Respostas:**

<!--en:b59d0328-->
1. Ambas as respostas em uma comparação compartilham o mesmo prompt $x$, logo $f(x)$ se cancela em $r(x,y) - r(x,y')$; em $\pi^\star(y \mid x)$, o fator $e^{f(x)/\beta}$ é colocado em evidência e absorvido na função de partição $Z(x)$.

<!--en:11c99464-->
2. As chances inclinadas satisfazem $e^{-4} e^{1/\beta} < 1 \iff 1/\beta < 4 \iff \mathbf{\beta > 0.25}$.

<!--en:4c3f9ad7-->
3. O retorno ajustado $\hat{J}(\pi_\beta)$ tem garantia matemática de crescer monotonicamente conforme $\beta$ diminui; detectar o pico verdadeiro exige um avaliador ou verificador independente retido fora do treinamento.

<!--en:a33515aa-->
::: {.slide title="Resumo: Regularização por KL e Otimização de Preferências"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:262c078a-->
| Conceito / componente | Forma matemática | Papel principal e comportamento prático |

<!--en:617e5225-->
| **Modelo de Bradley–Terry** | $P(\tau \succ \tau') = \sigma(r(\tau) - r(\tau'))$ | Ajusta a recompensa $\hat{r}$ a comparações aos pares a menos de moldagem por potencial $\Phi$ |

<!--en:7968d417-->
| **Exploração indevida da recompensa** | $\operatorname{argmax}_\pi J_{\hat{r}}(\pi)$ | Explora pares estado-ação de baixo suporte onde $\hat{r}$ deixou de medir penalidades |

<!--en:d81e9729-->
| **Ótimo inclinado ($\pi^\star$)** | $\pi^\star(a) = \pi_{\textrm{ref}}(a) e^{r(a)/\beta} / Z$ | Maximizador exato de $\mathbb{E}_\pi[r] - \beta D_{\textrm{KL}}(\pi \Vert \pi_{\textrm{ref}})$ com valor $\beta \log Z$ |

<!--en:e877f9c3-->
| **Backup suave de Bellman** | $V_\beta(s) = \beta \log \sum_a \pi_{\textrm{ref}}(a \mid s) e^{Q_\beta(s,a)/\beta}$ | $\gamma$-contração que estende a regularização por KL a MDPs sequenciais de múltiplos passos |

<!--en:14f63fd9-->
| **Contrapartida do orçamento de KL** | $\beta$ moderado ($3.7\text{ nats}$ no mundo em grade) | Captura melhoria real ($+0.53$) antes do colapso fora da distribuição ($-1.83$) |
