<!--en:4fb31a04-->
# Aprendizado por Diferença Temporal

<!--en:b1663aa0-->
A seção anterior encontrou a melhor travessia pelo lago escorregadio lendo sua tabela de transição: para cada célula e cada comando, ela somou sobre os três lugares para onde o agente poderia escorregar. Um agente colocado em um lago real não dispõe dessa tabela. Ele só pode agir, ver onde vai parar e coletar a recompensa que vier a seguir. Cada passo lhe mostra um único sucessor, escolhido pelo ambiente, nunca a lista de sucessores possíveis com suas respectivas probabilidades. O agente ainda consegue aprender quão bom é cada comando — e, a partir disso, a melhor política — apenas com esses sorteios individuais?

<!--en:2f632049-->
A resposta foi encontrada por Richard Sutton para previsão de valores em 1988 e por Chris Watkins para escolha de ações em 1989 :cite:`Sutton.1988,Watkins.1989,Watkins.Dayan.1992`. Trate o único sucessor observado pelo agente como uma estimativa de uma amostra da soma que ele não pode calcular, e mova o elemento da tabela um pequeno passo na direção dessa estimativa. Ao longo de muitas visitas, os passos tiram a média das amostras, e essa média é o backup da programação dinâmica. O método resultante, *Q-learning*, não precisa de nenhum modelo do ambiente. Com uma rede neural no lugar da tabela, ele se torna o Q-learning profundo do próximo capítulo.

<!--en:b4e04cad-->
Aprender a partir de amostras levanta duas questões. As amostras são ruidosas, portanto os passos devem diminuir à medida que as visitas se acumulam; quão rápido? Além disso, o elemento correspondente a um comando que o agente nunca experimenta jamais é atualizado, de modo que o agente precisa continuar testando comandos mal avaliados por sua tabela. Esta seção responde à primeira questão e trata a segunda com a regra mais simples: agir aleatoriamente a uma taxa pequena; a :numref:`sec_exploration` estuda o custo dessa regra. A seção termina usando as mesmas transições de uma segunda maneira: para estimar a própria tabela de transição e planejar sobre essa estimativa.

<!--en:4daebbe4-->
## O Backup Amostrado

<!--en:b77db790-->
Partimos da equação resolvida pela iteração de valor e perguntamos qual parte dela depende do modelo.

<!--en:cd00a1e3-->
### Do Operador de Bellman a Uma Amostra

<!--en:25694936-->
A iteração de valor na :numref:`sec_valueiter` repetia uma única operação, o backup de otimalidade de Bellman. Escrito para valores de ação em vez de valores de estado, o operador de Bellman $\mathcal{T}$ leva uma tabela $Q$ à tabela

<!--en:808dd994-->
Cada elemento de $\mathcal{T}Q$ é a recompensa imediata esperada somada ao valor descontado de agir de forma gulosa segundo $Q$ a partir de onde quer que o agente vá parar. Seu ponto fixo é $Q^*$, e a aplicação repetida converge para $Q^*$ a partir de qualquer tabela, pois $\mathcal{T}$ reduz a maior diferença entre duas tabelas pelo fator $\gamma$ — o argumento de contração da :numref:`sec_valueiter` aplicado a valores de ação.

<!--en:72090934-->
O modelo entra no backup em um único lugar: a média sobre o sucessor $s'$. Uma média pode ser estimada a partir de amostras. Suponha que o agente esteja em $s$, comande $a$, receba recompensa $r$ e chegue a $s'$. O número $r + \gamma \max_{a'} Q(s', a')$ é aleatório. No lago, a recompensa também depende de onde o agente chega. Em média sobre o sucessor e a recompensa, esse número é igual a $(\mathcal{T}Q)(s, a)$. Uma transição é, portanto, uma estimativa não viesada de uma amostra para um elemento do backup.

<!--en:9f0bcfa7-->
É por isso que o controle livre de modelo aprende $Q$ em vez de $V$. O backup de valor de estado $V(s) \leftarrow \max_a [r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')]$ coloca o máximo fora da média sobre $s'$. Uma transição mostra o que uma única ação fez e nada diz sobre os colchetes das demais ações, de modo que não pode estimar o máximo entre elas. Na forma em $Q$, cada ação tem seu próprio elemento, a média fica dentro desse elemento e o máximo atua apenas sobre números que a tabela já armazena. A mesma forma torna a política gulosa $\mathrm{argmax}_a Q(s, a)$ uma simples consulta em uma linha da tabela, novamente sem o modelo.

<!--en:79d5761f-->
O Q-learning move o elemento visitado uma fração $\alpha$ do caminho em direção à amostra, chamada de seu *alvo*:

<!--en:c5d39adc-->
O tamanho de passo $\alpha \in (0, 1]$ indica o quanto avançar: $\alpha = 1$ substitui o elemento pelo alvo, e um $\alpha$ pequeno tira a média de muitos alvos. Como o alvo é construído a partir da própria estimativa da tabela no próximo estado, diz-se que a atualização faz *bootstrapping*. Reorganizando os termos, a mudança é proporcional a um único número,

<!--en:f043993a-->
O número $\delta$ é o *erro de diferença temporal* :cite:`Sutton.1988`: quanto o par parece valer um passo depois, menos o que a tabela dizia antes do passo. O painel (d) da :numref:`fig_rl_backups` ilustra essa substituição. O backup exato soma sobre todos os sucessores; o amostrado segue a única transição observada e mantém o máximo no próximo estado.

<!--en:a989c960-->
O *bootstrapping* é uma escolha. A estimação de *Monte Carlo* espera até o fim do episódio e usa o retorno realizado como alvo para $Q(s_t, a_t)$. Esse alvo é não viesado para o valor da política que gerou o episódio, mas carrega a aleatoriedade de todas as transições posteriores. Um alvo de *diferença temporal* olha um passo à frente e confia na tabela para o restante. Ele é viesado enquanto a tabela for imprecisa, mas em geral apresenta variância muito menor :cite:`Sutton.1988,Sutton.Barto.2018`. O Q-learning acrescenta o máximo ao alvo de um passo e, com isso, estima $Q^*$ em vez do valor da política coletora de dados.

<!--en:8cc3e9a3-->
### Uma Transição à Mão

<!--en:08c4aa20-->
Comece de uma tabela de zeros no lago escorregadio, com $\gamma = 0.95$ e, para facilitar a aritmética, $\alpha = 0.5$. Todos os alvos valem zero até que o agente alcance o objetivo pela primeira vez, pois as recompensas são nulas nos demais estados e todo elemento usado no *bootstrapping* vale zero. Suponha que o primeiro sucesso venha da célula $14$, onde o comando *direita* desliza até o objetivo, célula $15$, com probabilidade $1/3$. O objetivo é terminal, portanto o alvo é apenas a recompensa, e

<!--en:dcdaea37-->
Nada mais na tabela muda. Mais tarde, o agente encontra-se na célula $13$, comanda *direita* e desliza para $14$. Seu alvo é $0 + 0.95 \cdot \max_{a'} Q(14, a') = 0.95 \cdot 0.5 = 0.475$, de modo que $Q(13, \textrm{right}) \leftarrow 0.5 \cdot 0.475 \approx 0.24$. Antes da atualização em $14$, a mesma transição a partir de $13$ não teria ensinado nada ao agente. O valor flui, assim, de trás para a frente a partir do objetivo, uma célula por visita, ao longo das transições que o agente por acaso realiza. A iteração de valor movia-o uma célula por varredura, ao longo de todas as transições de uma só vez.

<!--en:50e0bd8c-->
Os alvos são ruidosos. Se a seguir o agente comandar *direita* em $14$ e escorregar para cima até a célula $10$, cujos elementos ainda são zero, o alvo será $0$ e $Q(14, \textrm{right}) \leftarrow 0.25$. O elemento salta entre alvos de $1$ e $0$, e mais tarde entre valores obtidos por *bootstrapping* a partir das células $10$ e $14$. Apenas a média desses alvos corresponde ao backup, e a velocidade com que o passo deve diminuir para formar essa média é o tema dos tamanhos de passo a seguir.

<!--en:cb983037-->
### Mínimos Quadrados e Dupla Amostragem

<!--en:e3b7ae62-->
Por que passos tão ruidosos haveriam de levar a algum lugar? Mantenha a tabela fixa e tire a média do erro de diferença temporal sobre o sucessor e a recompensa:

<!--en:d22e6f56-->
A atualização esperada, $Q(s, a) \leftarrow Q(s, a) + \alpha \big((\mathcal{T}Q)(s, a) - Q(s, a)\big)$, é um passo amortecido da iteração de valor naquele único elemento. O Q-learning é a iteração de valor executada um elemento amostrado por vez, com cada passo perturbado por ruído de média zero.

<!--en:201cf635-->
Um leitor acostumado a ajustar modelos de regressão objetará que a maneira natural de ajustar uma tabela a alvos é por mínimos quadrados. Dadas $N$ transições registradas $(s_i, a_i, r_i, s_i')$, poderíamos minimizar o erro quadrático de diferença temporal por descida de gradiente,

<!--en:adac7b82-->
O gradiente de um termo tem duas partes: uma através de $Q(s_i, a_i)$ e outra através do máximo dentro do alvo. A atualização na :eqref:`eq_td_error` mantém a primeira e descarta a segunda, tratando o alvo como fixo. Por isso, ela é chamada de passo de *semigradiente*, e não corresponde à descida de gradiente em $\ell$.

<!--en:23f30319-->
Descartar a segunda parte é o que torna o Q-learning correto. Suponha que os dados contenham cada par $(s, a)$ com frequência $d(s, a)$, a distribuição de visitação da política coletora de dados, e que haja infinitas transições. Condicionar em $(s, a)$ decompõe cada termo quadrático esperado no quadrado de sua média mais a variância do alvo:

<!--en:eefb0cad-->
O primeiro termo é o resíduo quadrático de Bellman e anula-se em $Q^*$. O segundo é a variância do alvo sobre o sucessor e a recompensa, e depende de $Q$ sempre que as transições forem aleatórias. Minimizar $L$ compensa um resíduo pequeno com um alvo menos variável, de modo que seu minimizador não precisa ser $Q^*$. Três estados revelam a direção da distorção. A partir de $s$, a única ação leva com probabilidade $1/2$ cada para $u_1$, que paga $1$ e termina, ou para $u_2$, que paga $0$ e termina; logo, $Q^*(u_1) = 1$, $Q^*(u_2) = 0$ e $Q^*(s) = \gamma/2$. A variância do alvo em $s$ é $\gamma^2 (Q(u_1) - Q(u_2))^2/4$, e o minimizador de $L$ a reduz puxando os valores dos dois sucessores um na direção do outro, afastando-os de $1$ e $0$. O exercício :exref:`ex_qlearning-double-sampling-counterexample` calcula o tamanho desse desvio.

<!--en:2c90a146-->
Os métodos de gradiente residual descem o gradiente completo do resíduo quadrático e enfrentam a mesma dificuldade :cite:`Baird.1995`. Uma estimativa não viesada desse gradiente exige dois sucessores independentes do mesmo par — um para o alvo e outro para a derivada —, mas um agente vivendo uma única trajetória observa apenas um. Esse é o *problema da dupla amostragem*. Com transições e recompensas determinísticas, o termo de variância anula-se e as duas abordagens coincidem. Manter o alvo fixo reaparece com redes neurais na forma de uma segunda cópia da rede, atualizada lentamente, que calcula os alvos: a rede-alvo da :numref:`sec_dqn`.

<!--en:ca1b4742-->
### Tamanhos de Passo e Convergência

<!--en:8902acb0-->
A transição calculada à mão mostrou um elemento recebendo um fluxo de alvos ruidosos $y_1, y_2, \ldots$. A maneira mais simples de combiná-los é tirar a média. Com o tamanho de passo $\alpha_n = 1/n$ na $n$-ésima visita ao par, a atualização escreve-se $Q_n = Q_{n-1} + (y_n - Q_{n-1})/n = \big((n-1) Q_{n-1} + y_n\big)/n$ e, por indução,

<!--en:d0e9f938-->
a média amostral dos alvos, qualquer que seja o valor inicial. Se os alvos fossem sorteios independentes com média fixa, o elemento convergiria para essa média pela lei dos grandes números. Robbins e Monro estabeleceram condições sob as quais um tamanho de passo decrescente produz esse efeito em geral :cite:`Robbins.Monro.1951`:

<!--en:d2b12f99-->
A primeira condição permite que os passos percorram qualquer distância, de modo que o valor inicial é esquecido. A segunda torna finito o ruído acumulado. A média amostral $\alpha_n = 1/n$ satisfaz ambas. Um tamanho de passo constante viola a segunda, e seu elemento continua flutuando em torno da média com variância de ordem $\alpha$ para $\alpha$ pequeno.

<!--en:9d0da42b-->
**Proposição (convergência do Q-learning tabular).** *Sejam finitos os conjuntos de estados e de ações, limitadas as recompensas e $\gamma < 1$. Se cada par $(s, a)$ for atualizado infinitas vezes e seus tamanhos de passo satisfizerem as condições de Robbins–Monro, então $Q$ converge para $Q^*$ com probabilidade um* :cite:`Watkins.Dayan.1992,Jaakkola.Jordan.Singh.1994,Tsitsiklis.1994`.

<!--en:337d4354-->
Tirar médias por si só não demonstra esse resultado, pois os alvos são calculados a partir da própria tabela que está sendo aprendida e não têm média fixa. A descida por gradiente residual também tem passo esperado que se anula em um ponto fixo — o errado. O que distingue o Q-learning é a contração: quaisquer que sejam os erros atuais, o passo esperado encolhe o maior deles, e as condições sobre o tamanho de passo fazem o ruído em torno desses passos se cancelar na média.

<!--en:a4fd3e94-->
No gelo calmo, em que todo comando move exatamente para onde indica, cada par tem um único sucessor e o alvo não carrega ruído de transição. A atualização com $\alpha$ constante é então um backup amortecido, $Q(s, a) \leftarrow (1 - \alpha) Q(s, a) + \alpha (\mathcal{T}Q)(s, a)$, que aplicado a todos os elementos contrai com módulo $(1 - \alpha) + \alpha \gamma < 1$. Um passo tão grande quanto $\alpha = 0.9$ é, nesse caso, seguro.

<!--en:ba485de8-->
As condições dizem respeito ao limite, não a um orçamento finito. A média amostral atribui o mesmo peso a todos os alvos, inclusive aos primeiros, calculados a partir de uma tabela ainda quase toda nula, os quais no lago são pequenos demais. Com $\alpha_n = 1/n$, o número de atualizações de que o Q-learning precisa pode crescer exponencialmente em $1/(1 - \gamma)$, aqui igual a $20$; com $\alpha_n = 1/n^\omega$ para $1/2 < \omega < 1$, ele cresce apenas polinomialmente :cite:`EvenDar.Mansour.2003`. A seguir testamos $\alpha_n = 1/(1 + n)$, a média amostral contando o valor inicial zero como mais um alvo. Nosso padrão, $\alpha_n = 1/(1 + 0.1\, n)$, também satisfaz ambas as condições, e seu passo aproxima-se de dez vezes o da média amostral. Ele atribui peso muito maior aos alvos mais recentes — o $k$-ésimo aproximadamente na proporção de $k^9$ (exercício :exref:`ex_qlearning-step-sizes`) —, de modo que a estimativa acompanha a melhora dos alvos.

<!--en:04feb20a-->
### Mascaramento de Estados Terminais

<!--en:c124d2c4-->
Em uma tarefa episódica, o alvo precisa de uma correção. Um estado terminal — aqui, um buraco ou o objetivo — não tem futuro, de modo que seu valor de continuação é zero e o alvo contém apenas a recompensa imediata:

<!--en:bc0244f5-->
A máscara usa `terminated`, não `truncated`. Como explicou a :numref:`sec_mdp`, um limite de tempo interrompe o registro em um estado a partir do qual o processo continuaria, portanto sua continuação não é zero. Tratar truncamento como término ensinaria à tabela que a última célula de todo episódio longo não vale nada. No código, a correção resume-se a um fator, `gamma * (1 - terminated) * Q[s_next].max()`.

<!--en:dc02fb55-->
## Q-Learning no Lago Escorregadio

<!--en:b1653528-->
Executamos agora a atualização no lago escorregadio da :numref:`sec_mdp` com $\gamma = 0.95$ e avaliamos o resultado contra a solução exata da :numref:`sec_valueiter`. O aprendiz interage com o ambiente apenas por meio de `reset` e `step`. O modelo `mdp`, os valores ótimos `V_star`, os valores ótimos de ação `Q_star` (um backup de $V^*$) e a política ótima `pi_star` servem apenas para avaliação.

<!--en:1a5e768e-->
### A Política de Comportamento

<!--en:d884c02c-->
O Q-learning precisa de uma regra para escolher ações enquanto aprende: sua *política de comportamento* $\pi_e$. Agir de forma gulosa sobre a tabela atual falha de duas maneiras. Em uma tabela de zeros, cada linha é um empate quádruplo, e `np.argmax` retorna o primeiro índice; logo, um agente guloso comandaria sempre *esquerda* e jamais encontraria o objetivo. Além disso, uma ação cujo elemento esteja baixo no momento nunca é testada, de modo que seu elemento nunca é atualizado e a subestimação torna-se permanente. O reparo mais simples age aleatoriamente com uma pequena probabilidade $\epsilon$:

<!--en:6da01a76-->
Essa é a política *$\epsilon$-gulosa*. Ela explora com probabilidade $\epsilon$ e, caso contrário, escolhe a ação gulosa, desempatando o argmax uniformemente ao acaso. A função sorteia um número uniforme para decidir entre as duas opções e, em seguida, escolhe uma ação aleatória ou um elemento aleatório do conjunto de maximizadores:

<!--en:6e07d801-->
Uma tabela que não sabe nada deve explorar bastante, e uma tabela quase correta deve sobretudo explotar. Por isso, deixamos $\epsilon$ diminuir ao longo do treinamento. `linear_schedule` transforma um valor inicial, um valor final e um número de passos em uma função do passo que interpola linearmente e depois mantém o valor final:

<!--en:f0852b4a-->
### O Laço de Aprendizado

<!--en:605dc9dd-->
`q_learning` executa a atualização da :eqref:`q_learning` com a máscara terminal. Ela recebe a tabela `Q` e uma tabela de contagens de visitas `visits`, alterando ambas *in-place*. As contagens definem o tamanho de passo de cada par por meio da função `alpha(n)` e, depois, registram quais pares foram experimentados. A taxa de exploração é uma função `epsilon(k)` do episódio, caindo por padrão de $1$ para $0.05$ durante a primeira metade do treinamento e permanecendo em $0.05$ a partir daí. O corpo do laço escolhe uma ação, observa uma transição e altera um elemento em $\alpha\delta$; a função produz o retorno de cada episódio:

<!--en:efd8d8aa-->
Todas as células desta seção usam apenas NumPy puro, pois uma tabela requer apenas aritmética de índices. Treinamos uma tabela por semente durante $4{,}000$ episódios e traçamos o retorno de cada episódio:

<!--en:10fd7323-->
Cada ponto da curva tira a média dos $200$ episódios que terminam ali, de modo que a curva começa no episódio $200$; a faixa abrange as sementes. O retorno permanece próximo de zero enquanto os sucessos são raros, sobe conforme o valor flui de volta a partir do objetivo e estabiliza-se perto de $0.5$ depois que a taxa de exploração atinge seu piso no episódio $2{,}000$.

<!--en:6ea8a72c-->
### A Tabela Aprendida e a Solução Exata

<!--en:523fcfc0-->
Um retorno próximo de $0.5$ é bom? A política ótima da :numref:`sec_valueiter` alcança o objetivo dentro do limite de $100$ passos em cerca de $73\%$ das vezes. Ela maximiza o retorno descontado, que recompensa a rapidez; por isso, uma política que ignore o desconto tem sucesso cerca de um ponto percentual a mais. Além disso, a curva de treinamento mede a política de comportamento, que ainda age aleatoriamente em um passo a cada vinte, de modo que ela não avalia a tabela em si.

<!--en:51a44728-->
Como o modelo é conhecido aqui, podemos avaliar a tabela de forma exata. Com $\gamma = 1$ e recompensa igual a $1$ apenas no objetivo, o valor do estado inicial é a probabilidade de alcançar o objetivo. Executada por $100$ varreduras a partir de zero, `policy_evaluation` da :numref:`sec_valueiter` calcula a probabilidade de alcançá-lo em até $100$ passos, e `success` encapsula esse cálculo para uma política dada como uma linha de probabilidades de ação por estado. A máscara `live` marca as células onde o agente atua, e `greedy` guarda a política gulosa de cada tabela. A célula imprime, para cada tabela, o erro de valor e o erro de valor de ação, a maior perda de valor incorrida por uma ação gulosa sob $Q^*$, as taxas exatas de sucesso, o sucesso de $\pi^*$ agindo aleatoriamente com probabilidade $0.05$ e o número de passos que a execução utilizou:

<!--en:1499f299-->
A terceira linha vale zero para todas as sementes: em nenhuma célula uma ação gulosa aprendida perde valor sob $Q^*$, de modo que cada política gulosa é ótima a menos de empates e atinge exatamente os $73\%$ de sucesso de $\pi^*$. Essa é a execução típica, não uma garantia para esse orçamento. Em cerca de uma execução em oito, alguma ação gulosa ainda é subótima após $4{,}000$ episódios, geralmente a um custo pequeno (sucesso entre $71\%$ e $74\%$). No raro pior caso, o agente ainda prefere *direita* na partida e tem sucesso em menos da metade das vezes. As duas melhores ações ali diferem por menos de $0.01$ em $Q^*$, as estimativas daquela execução ficaram baixas e uma estimativa baixa é corrigida lentamente, pois a regra gulosa só experimenta aquela ação quando explora. O erro de valor permanece dentro de cerca de $0.03$ de $V^*$ entre as sementes. O erro de valor de ação é várias vezes maior, cerca de $0.05$ a $0.17$: os elementos das ações que a política gulosa não escolhe são atualizados principalmente quando o agente explora, portanto acumulam a média de menos alvos.

<!--en:27ce36d7-->
Forçada a agir aleatoriamente em um passo a cada vinte, a própria $\pi^*$ obtém sucesso em apenas cerca de $54\%$ das vezes. O platô da curva de treinamento perto de $0.5$ reflete esse custo de exploração, não um defeito da tabela.

<!--en:e8049ffc-->
Uma execução típica consome cerca de $96{,}000$ passos de ambiente. A iteração de valor certificou $V^*$ após $164$ varreduras de $64$ backups — cerca de $10{,}500$ backups —, mas as duas contagens medem coisas diferentes: um backup lê uma linha inteira da tabela de transição, enquanto um passo revela apenas um sucessor amostrado. O exercício :exref:`ex_qlearning-samples-backups` compara ambos tornando explícitos esses requisitos de informação.

<!--en:33fcf77e-->
Os valores e as setas aprendidos pela primeira semente, ao lado da solução exata:

<!--en:a15af705-->
As setas aprendidas reproduzem a estratégia atenta a deslizes da :numref:`sec_valueiter`, exceto na célula $6$, onde o Q-learning comanda *direita* e $\pi^*$ comanda *esquerda*. A célula $6$ fica entre os buracos $5$ e $7$, e os dois comandos têm valores iguais sob $Q^*$, de modo que a divergência é apenas outra resolução de um empate exato. Os valores são mais precisos nas células que o agente visita com frequência e mais grosseiros no canto superior direito, raramente visitado.

<!--en:038b30e9-->
### Comparação de Cronogramas de Tamanho de Passo

<!--en:6ad62b70-->
No gelo calmo, os alvos não carregam ruído de transição, e o argumento de contração acima permite o passo constante $\alpha = 0.9$. Um oitavo do orçamento de episódios quase sempre basta nesse caso, e aqui a política gulosa da tabela final alcança o objetivo em todos os episódios:

<!--en:3b3678ee-->
A execução no gelo calmo leva cerca de $3{,}500$ passos de ambiente, contra cerca de $96{,}000$ em uma execução no gelo escorregadio. Na rara execução que falha, o agente alcançou o objetivo poucas vezes demais para que seu valor fluísse de volta até o início, uma falha de exploração estudada na :numref:`sec_exploration`. O ruído de transição, e não a regra de aprendizado, determina a maior parte do custo. No gelo escorregadio, o tamanho de passo faz diferença. Comparamos três cronogramas nas mesmas sementes acompanhando um elemento, $Q(s_0, \textrm{left})$, cujo valor exato $0.180$ é o valor do estado inicial sob $\pi^*$. O gráfico mostra a mediana sobre as sementes com uma faixa indo do menor ao maior valor:

<!--en:d6f1a061-->
O passo constante nunca se acomoda. Cada alvo move a estimativa em $90\%$ de seu erro, de modo que, após $4{,}000$ episódios, as estimativas finais espalham-se amplamente em torno de $0.180$, desde perto de $0.05$ até acima de $0.25$. O cronograma padrão termina a cerca de $0.02$ do valor exato na execução típica. O cronograma $1/(1 + n)$ também satisfaz as condições de Robbins–Monro; ainda assim, todas as execuções permanecem abaixo de $0.03$ — um sexto do valor exato — para esse orçamento, pois os alvos iniciais, calculados a partir de uma tabela de zeros, conservam todo o seu peso. Essa é a taxa lenta prevista por Even-Dar e Mansour. As condições garantem o limite, mas não escolhem um cronograma para um orçamento finito.

<!--en:06619221-->
### Retroalimentação entre Estimação e Coleta de Dados

<!--en:61cd5ba2-->
A política de comportamento depende das estimativas atuais, portanto erros nas estimativas alteram quais dados serão coletados a seguir. Se $Q(s, a)$ estiver alto demais, a política $\epsilon$-gulosa seleciona $a$ com mais frequência e coleta transições cujos alvos puxam a estimativa para baixo. Se $Q(s, a)$ estiver baixo demais, a ação só é experimentada quando o agente explora e, como mostrou a execução acima, o erro é corrigido lentamente. Superestimações são, portanto, autocorretivas e subestimações não, razão pela qual a execução baixa acima demorou tanto para mudar sua primeira ação.

<!--en:cf3e4aa1-->
Em um ponto fixo da atualização, a correção esperada anula-se para todo par visitado pela política de comportamento: ali, $Q(s, a) = (\mathcal{T}Q)(s, a)$. Isso ainda não é a equação de otimalidade, porque o máximo dentro de $\mathcal{T}Q$ continua percorrendo elementos que nunca são visitados e, portanto, nunca sofrem restrição. Uma tabela pode satisfazer as equações nos pares visitados e ainda assim estar errada, motivo pelo qual o resultado de convergência exige que todos os pares sejam testados. Um agente que aprende a partir de um registro fixo de transições perde inteiramente essa retroalimentação; o próximo capítulo retorna a esse caso.

<!--en:453a9043-->
## Aprendizado Off-Policy

<!--en:449b7134-->
O máximo no alvo faz o Q-learning aprender sobre uma política enquanto segue outra. As duas subseções a seguir dão nome a essa propriedade e ao viés que a acompanha.

<!--en:7ea44568-->
### O Alvo Off-Policy e o SARSA

<!--en:5c7f78da-->
O $\max_{a'}$ na :eqref:`eq_td_error` avalia uma continuação gulosa independentemente da ação que a política de comportamento escolhe a seguir em $s'$. O Q-learning é, portanto, *off-policy*: ele estima os valores da política gulosa enquanto os dados vêm da política exploratória $\pi_e$. A alternativa on-policy faz *bootstrapping* a partir da ação $a'$ que a política de comportamento efetivamente seleciona em $s'$,

<!--en:3dd16099-->
O método chama-se *SARSA*, em referência à tupla $(s, a, r, s', a')$ usada em cada atualização :cite:`Rummery.Niranjan.1994,Sutton.Barto.2018`. Para uma política de comportamento fixa, a atualização esperada do SARSA tem a equação de esperança de Bellman de $\pi_e$ como ponto fixo, de modo que o SARSA aprende $Q^{\pi_e}$, os valores da política exploratória já incluídas suas ações aleatórias. No lago escorregadio, um agente SARSA que mantenha $\epsilon = 0.05$ avaliaria as células vizinhas a buracos abaixo do que $\pi^*$ alcança ali, pois seus próprios passos aleatórios às vezes caem neles. O Q-learning pode explorar de forma persistente e ainda assim informar uma política gulosa que concorda com $\pi^*$, como fez acima. Essa mesma propriedade permite-lhe aprender a partir de experiências antigas, de outro agente ou de um registro fixo, desde que os dados cubram os pares de que a política gulosa precisa. Com redes neurais no lugar da tabela, essa flexibilidade pode tornar o aprendizado instável, como mostra o próximo capítulo.

<!--en:9d46ae7f-->
### Viés de Maximização

<!--en:286a23f0-->
O máximo de estimativas ruidosas tende a superar o máximo de suas médias, pois o operador máximo seleciona justamente os elementos cujos erros por acaso são positivos. Como o máximo é convexo, $\mathbb{E}[\max_{a'} \hat{Q}(s', a')] \geq \max_{a'} \mathbb{E}[\hat{Q}(s', a')]$, e todo alvo que faz *bootstrapping* a partir de uma linha ruidosa herda esse *viés de maximização*. Os rastros de tamanho de passo acima exibem esse efeito. Sob o cronograma padrão, a estimativa de $Q(s_0, \textrm{left})$ primeiro sobe acima de $0.180$ e só depois se acomoda. Sem ruído, a estimativa não poderia fazer isso. Partindo de uma tabela de zeros, com recompensas nunca negativas, cada backup exato só pode elevar os valores em direção a $Q^*$, de modo que a iteração de valor aproxima-se de $0.180$ por baixo. O rastro mediano, em vez disso, fica em cerca de $0.22$ ou mais do episódio $500$ ao episódio $1{,}500$; o ruído, passado pelo máximo, empurrou-o para cima. Os picos das execuções exibidas situam-se entre cerca de $0.2$ e $0.33$ e, ao longo de doze sementes, a maioria das execuções ultrapassa o valor exato dessa maneira, em alguns centésimos até mais de um décimo. O passo constante, cujas estimativas são mais ruidosas, ultrapassa ainda mais, chegando a cerca de $0.5$ durante boa parte dos primeiros mil episódios.

<!--en:536f2e19-->
O viés encolhe conforme as estimativas tabulares convergem, mas pode persistir sob aproximação de funções, em que o ruído não desaparece. O Q-learning duplo mantém dois estimadores, usa um para selecionar a ação maximizadora e o outro para avaliá-la, removendo assim o viés positivo, embora suas estimativas possam ficar baixas :cite:`vanHasselt.2010`. O exercício :exref:`ex_qlearning-maximization-bias` constrói esse método em uma tarefa na qual o viés engana o agente.

<!--en:1e62898a-->
## Planejando em um Modelo Aprendido

<!--en:a4135651-->
O Q-learning usa cada transição uma única vez. Ele move um elemento e descarta a amostra; na próxima vez em que o valor do objetivo muda, a transição antiga já não está lá para propagar a mudança para trás. Em vez disso, as mesmas transições podem ser contadas. Seja $N(s, a, s')$ a contagem das transições observadas de $s$ sob $a$ para $s'$, e seja $N(s, a) = \sum_{s'} N(s, a, s')$. As contagens fornecem um modelo estimado,

<!--en:f68165ab-->
a frequência empírica de cada sucessor e a recompensa média de cada par. Executar a iteração de valor em $(\hat{P}, \hat{r})$, tratando a estimativa como se fosse exata, chama-se *equivalência à certeza*. Isso reconverte o problema sem modelo no problema da :numref:`sec_valueiter`.

<!--en:798fb7e3-->
`Counts` encapsula um ambiente: repassa cada passo sem alteração e registra $N(s, a, s')$ e as recompensas somadas. Como `q_learning` interage com o ambiente apenas por meio de `reset` e `step`, ela roda inalterada sobre o encapsulador e aprende a mesma tabela que aprenderia sem ele. `learned_model` divide as contagens para formar $\hat{P}$ e $\hat{r}$ e os retorna como um `d2l.TabularMDP`. As linhas de pares nunca experimentados permanecem zero, de modo que o planejador os trata como becos sem saída sem valor:

<!--en:270c1e87-->
Quão melhor é o aproveitamento dos dados pelo modelo? Damos ao Q-learning um orçamento curto de $500$ episódios e outro mais longo de $2{,}000$, cada qual uma execução completa com seu próprio cronograma de exploração. Nas transições de cada execução comparamos duas tabelas: aquela aprendida pelo Q-learning e os valores de ação do modelo estimado, dados por um backup da solução por iteração de valor desse modelo. `grade` retorna o erro de valor na norma do supremo contra `V_star` e a taxa de sucesso exata de sua política gulosa, calculada por `success`:

<!--en:c43df607-->
Com poucos dados — cerca de $10{,}000$ passos —, a política gulosa planejada é a melhor. Ela tipicamente alcança o objetivo em cerca de duas vezes a cada três, contra cerca de uma em duas para a do Q-learning, e foi pelo menos tão boa quanto ela em cerca de nove execuções em dez. O erro de valor no pior caso sob esse orçamento é determinado por poucas células raramente visitadas. Ele costuma ser menor para o modelo, mas nem sempre, e as cinco execuções impressas aqui acabam favorecendo o Q-learning. Com cerca de $47{,}000$ passos, ambas as políticas gulosas são ótimas na maioria das execuções, e os valores planejados são cerca de duas vezes mais precisos. Eles foram melhores em quase todas as sementes e quase tão precisos quanto as tabelas do Q-learning após o dobro de episódios. O motivo é aquele demonstrado pela transição feita à mão. O Q-learning propaga o valor para trás uma transição por visita, usando alvos calculados a partir de uma tabela que estava errada quando a transição chegou. O modelo guarda todas as transições, e cada uma das poucas centenas de varreduras da iteração de valor propaga a recompensa do objetivo através de todas elas. O exercício :exref:`ex_qlearning-batch-td-monte-carlo` exibe o mesmo efeito em um processo de dois estados.

<!--en:8f429352-->
O modelo tem seus próprios custos. Ele armazena $|\mathcal{S}|^2 |\mathcal{A}|$ contagens — aqui cerca de mil números, mas em um espaço de estados grande um volume proibitivo —, e cada novo lote de dados exige resolvê-lo novamente. O planejador também confia integralmente na estimativa: um par nunca testado parece não valer nada, e um par testado uma única vez com sorte parece melhor do que realmente é. A :numref:`sec_model_based` ajusta um modelo desse tipo no Pendulum usando regressão no lugar de contagens e planeja dentro dele.

<!--en:3364ec8f-->
O agente já pode aprender valores ótimos de ação apenas com amostras e agir com base neles, ou transformar as mesmas amostras em um modelo e planejar. Ambos os caminhos dependem de como ele coleta dados, e a regra $\epsilon$-gulosa usada aqui é rudimentar. Forçada a agir aleatoriamente em um passo a cada vinte, até mesmo $\pi^*$ tem sucesso apenas cerca de $54\%$ das vezes em vez de $73\%$, além de uma tabela gulosa exigir um conjunto finito de ações sobre o qual maximizar. A :numref:`sec_exploration` pergunta se uma regra diferente consegue aprender tanto perdendo menos; mais adiante no capítulo, a própria política passa a ser o objeto aprendido.

<!--en:30ac03ff-->
## Resumo

<!--en:4b56f23f-->
O Q-learning substitui a esperança no backup de Bellman por uma única transição observada e move o elemento visitado por um passo $\alpha$ ao longo do erro de diferença temporal $\delta$. O passo esperado é um passo amortecido de iteração de valor e, como o operador de Bellman é uma contração, o Q-learning tabular converge para $Q^*$ quando todos os pares são testados infinitas vezes e os tamanhos de passo satisfazem as condições de Robbins–Monro. Trata-se de um método de semigradiente: a descida de gradiente no erro quadrático de diferença temporal converge para outro ponto quando as transições são aleatórias — o problema da dupla amostragem. No lago escorregadio, suas tabelas gulosas são ótimas na execução típica, o cronograma de tamanho de passo decide a rapidez com que ele chega lá, e o máximo no alvo torna-o off-policy e enviesa suas estimativas para cima enquanto elas estão ruidosas. Contar as mesmas transições e planejar no modelo estimado produz valores mais precisos a partir dos mesmos dados, ao custo de armazenar e resolver o modelo.

<!--en:2294243a-->
## Exercícios

<!--en:82cde62d-->
1. **TD em lote contra Monte Carlo.** Um processo de recompensa de Markov é um MDP
   sem ações: cada estado tem uma distribuição fixa sobre a recompensa
   e o estado sucessor. Um processo desse tipo tem dois
   estados não terminais $x$ e $y$, e $\gamma = 1$. Um lote contém oito
   episódios: um vai de $x$ para $y$ com recompensa $0$ e depois termina
   com recompensa $0$; seis começam em $y$ e terminam com recompensa $1$; um
   começa em $y$ e termina com recompensa $0$. O TD(0) é a forma em valor de estado
   da :eqref:`eq_td_error` sem o máximo,
   $V(s) \leftarrow V(s) + \alpha \big(r + \gamma V(s') - V(s)\big)$.
    1. Calcule as estimativas de Monte Carlo de $V(x)$ e $V(y)$ a partir do
       lote, bem como os valores para os quais o TD(0) converge quando repete o
       lote muitas vezes com tamanho de passo pequeno.
    1. Qual par de estimativas apresenta o menor erro quadrático sobre os oito
       retornos observados?
    1. Estime as probabilidades de transição e as recompensas esperadas do
       processo por contagem e resolva exatamente sua equação de Bellman.
       Qual dos dois pares de estimativas a solução reproduz?
    1. Qual par você esperaria prever melhor os retornos de episódios
       futuros iniciados em $x$, e sob qual hipótese sobre o
       processo?

    *Adaptado de Richard S. Sutton e Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Exemplo 6.4.*
   :exlabel:`ex_qlearning-batch-td-monte-carlo`

<!--en:c788c1fe-->
1. **Truncamento tratado como término.** Uma tarefa tem um único estado e uma única
   ação, paga recompensa $1$ a cada passo e nunca termina. Um limite de
   tempo trunca todo episódio após $H$ passos, tal como `FrozenLake-v1` faz
   após $100$. Uma implementação defeituosa mascara o *bootstrapping* com
   `terminated or truncated` em vez de `terminated`.
    1. Com tamanhos de passo decrescentes, a estimativa converge para o valor no
       qual a atualização esperada ao longo das $H$ transições de um episódio
       se anula. Encontre esse valor em função de $\gamma$ e $H$, e
       compare-o com o valor correto $1/(1 - \gamma)$ em
       $\gamma = 0.95$ e $H = 100$. Qual fator de desconto a
       implementação defeituosa efetivamente utiliza?
    1. Suponha, ao contrário, que o limite de tempo faça parte da tarefa, de modo que
       o retorno realmente termine após $H$ passos. Mostre que nenhum número único
       representa o valor correto do estado. Acrescente o número $h$ de passos
       restantes ao estado, como no problema :exref:`ex_mdp-time-limits`
       da :numref:`sec_mdp`. Encontre o valor de cada estado $(s, h)$ e mostre
       que a máscara `terminated or truncated` passa então a ser correta.
   :exlabel:`ex_qlearning-truncation-termination`

<!--en:221a3720-->
1. **SARSA guloso e Q-learning.** O SARSA substitui o máximo na
   :eqref:`eq_td_error` pelo valor da ação $a'$ que a política de
   comportamento seleciona em $s'$, como na :eqref:`eq_qlearning_sarsa`. Uma
   implementação seleciona $a'$ antes de atualizar $Q(s, a)$ e em seguida executa
   $a'$ no próximo passo. Suponha que ambos os métodos selecionem ações
   de forma gulosa em suas tabelas atuais e desempatem pela mesma regra fixa.
   O SARSA e o Q-learning são então o mesmo algoritmo, fazendo as mesmas seleções
   de ações e as mesmas atualizações? Caso difiram, construa uma transição
   do lago calmo e valores de tabela para os quais os dois métodos selecionem
   ações diferentes no próximo passo.

    *Adaptado de Richard S. Sutton e Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Exercício 6.12.*
   :exlabel:`ex_qlearning-greedy-sarsa`

<!--en:61ee3bbd-->
1. [code] **O contraexemplo da dupla amostragem.** ● Construa um MDP de três estados
   com uma ação por estado. A partir do estado $s$, a ação dá recompensa
   $0$ e move para $u_1$ ou $u_2$ com probabilidade $1/2$ cada. A partir de $u_1$,
   dá recompensa $1$ e termina; a partir de $u_2$, dá recompensa $0$ e
   termina. Escreva $Q(s)$, $Q(u_1)$ e $Q(u_2)$ para os três elementos.
    1. Diferencie um termo do objetivo amostrado na
       :eqref:`q_learning_optimization_problem` em relação à tabela.
       Quais elementos têm derivadas não nulas, e quais dessas
       derivadas a atualização de semigradiente na :eqref:`eq_td_error` descarta?
    1. Escreva $Q^*$ para os três elementos.
    1. Com $d$ uniforme sobre os três pares, escreva explicitamente o objetivo
       populacional na :eqref:`eq_double_sampling` e minimize-o em
       forma fechada em função de $\gamma$. Quais elementos o
       minimizador distorce em relação a $Q^*$, e em qual direção?
    1. Visite os três pares com igual frequência e execute, com tamanho de passo
       decrescente, tanto a atualização de semigradiente quanto a descida de gradiente estocástica
       na derivada completa do item (a). Confirme que cada método converge para
       o ponto previsto nos itens (b) e (c).
    1. Suponha que o ambiente possa ser reiniciado em $s$, de modo que cada
       visita a $s$ forneça dois sucessores independentes. Use um deles no
       alvo e o outro na derivada do item (a). Mostre que
       o gradiente estocástico resultante é não viesado para o gradiente do
       resíduo quadrático de Bellman e confirme por simulação que ele
       converge para $Q^*$.
   :exlabel:`ex_qlearning-double-sampling-counterexample`

<!--en:ab077ea7-->
1. [code] **Tamanhos de passo sob orçamento finito.** ● A seção compara um
   tamanho de passo constante com cronogramas $\alpha = 1/(1 + c\, n)$ para
   $c = 0.1$ e $c = 1$, em que $n$ conta as visitas ao elemento,
   incluindo a visita atual. Para a análise, trate os alvos que
   um elemento recebe como sorteios independentes com média $m$ e variância
   $\sigma^2$.
    1. Para $\alpha$ constante, encontre a variância da estimativa após
       muitas atualizações. Avalie-a em $\alpha = 0.9$ para
       $Q(s_0, \textrm{left})$, tomando como alvos $r + \gamma V^*(s')$ com
       $s'$ sorteado de `mdp.P[0, a0]` e `V_star` da seção, e
       compare o desvio padrão resultante com a dispersão das
       estimativas finais de passo constante impressas na seção em torno do
       valor exato $0.180$. Qual hipótese da análise falha para esse
       elemento, e de onde vem o restante da dispersão?
    1. Para $c = 1$, escreva a estimativa após $n$ visitas como uma soma ponderada
       do valor inicial e dos $n$ alvos. Qual peso a
       inicialização em zero recebe?
    1. Para $c$ geral, escreva o peso do $k$-ésimo alvo após $n$
       visitas como um produto e compare o logaritmo desse produto com
       uma integral para mostrar que o peso cresce como $k^{1/c - 1}$ em $k$
       para $k \leq n$ grande. Como $c = 0.1$ trata os alvos que foram
       calculados a partir da tabela inicial imprecisa?
    1. Varra $c \in \{0.01, 0.03, 0.1, 0.3, 1\}$ no lago escorregadio,
       com cinco sementes cada, e trace em função de $c$ tanto o erro final
       $|\hat{Q}(s_0, \textrm{left}) - Q^*(s_0, \textrm{left})|$ quanto o
       erro na norma do supremo $\|\hat{Q} - Q^*\|_\infty$ sobre todos os elementos. Explique
       o formato das curvas com base nos itens (a) e (c). As duas medidas de
       erro selecionam o mesmo $c$?
   :exlabel:`ex_qlearning-step-sizes`

<!--en:0467eb2c-->
1. [code] **Amostras contra backups.** ● Tome `Q_star` como referência exata.
    1. Registre $\|\hat{Q} - Q^*\|_\infty$ após cada episódio de
       `q_learning` no lago escorregadio e trace-o em função do número de
       passos de ambiente, contabilizado em `visits`. Nos mesmos
       eixos, trace o erro da iteração de valor, com $Q_k$ = `mdp.backup`
       da $k$-ésima iterada de `d2l.value_iteration`, em função do número
       de backups de Bellman a $64$ por varredura. De quantos backups a iteração
       de valor precisa para atingir o erro que o Q-learning alcança após
       $4000$ episódios?
    1. Execute `q_learning` em `Counts(env)` e, após $100$, $400$, $1000$
       e $4000$ episódios, resolva `learned_model` com
       `d2l.value_iteration`, como na seção. Adicione ao gráfico o erro dos
       valores de ação do modelo nos mesmos números de passos de ambiente.
       De quantos passos de ambiente o modelo precisa para atingir o erro
       do Q-learning após $4000$ episódios, e quantos backups custa cada
       resolução do modelo?
    1. A iteração de valor consome backups do modelo, o Q-learning consome
       passos de ambiente e o modelo estimado do item (b) consome
       ambos. Suponha que um passo de ambiente custe tanto cálculo
       quanto $b$ backups. Usando suas medições, determine para qual faixa de
       $b$ cada um dos três métodos atinge o erro do Q-learning após
       $4000$ episódios com o menor custo total. Quais desses métodos
       permanecem disponíveis para um agente que não pode ler o kernel
       de transição?
   :exlabel:`ex_qlearning-samples-backups`

<!--en:631dde7a-->
1. [code] **Viés de maximização em uma tarefa de dois estados.** ● Todo episódio
   começa no estado $s_0$, que oferece duas ações: *direita* termina com
   recompensa $0$, e *esquerda* move para o estado $s_1$ com recompensa $0$. Em $s_1$,
   cada uma de $m$ ações termina com uma recompensa sorteada de
   $\mathcal{N}(-0.1, 1)$, de modo que ir para a *esquerda* é um erro. Use $\gamma = 1$,
   tamanho de passo constante $\alpha = 0.1$, valores iniciais nulos e
   `epsilon_greedy` com $\epsilon = 0.1$.
    1. Implemente o Q-learning tabular para $m = 10$ e trace, em função do
       índice do episódio, a fração das execuções que escolhem *esquerda* em $s_0$,
       tirando a média sobre $1000$ execuções de $300$ episódios. Que fração um
       agente $\epsilon$-guloso atuando sobre $Q^*$ exibiria?
    1. O Q-learning duplo :cite:`vanHasselt.2010` mantém duas tabelas $Q_1$
       e $Q_2$, age de forma $\epsilon$-gulosa sobre $Q_1 + Q_2$ e lança uma moeda
       justa a cada transição. Se der cara, atualiza
       $$Q_1(s, a) \leftarrow Q_1(s, a) + \alpha \big( r + \gamma\, Q_2(s', \mathrm{argmax}_{a'} Q_1(s', a')) - Q_1(s, a) \big),$$
       e se der coroa, aplica a mesma atualização trocando o papel das duas
       tabelas. Adicione a curva correspondente ao gráfico.
    1. Toda recompensa alcançável por *esquerda* tem média negativa. Explique
       como, apesar disso, a estimativa de $Q(s_0, \textrm{left})$ no Q-learning
       torna-se positiva. Preveja como a curva do Q-learning muda para
       $m = 1$ e para $m = 100$, e verifique experimentalmente. Qual parte do efeito em
       $m = 100$ vem de estimativas ruidosas e qual parte vem de ações que
       ainda nunca foram testadas?

    *Adaptado de Richard S. Sutton e Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Exemplo 6.7.*
   :exlabel:`ex_qlearning-maximization-bias`

<!--en:1eaf2b87-->
1. [code] **SARSA e Q-learning no penhasco.** ● Em `CliffWalking-v1`,
   o agente atravessa uma grade $4 \times 12$ do canto inferior esquerdo até
   o canto inferior direito. Cada passo custa $-1$, e um passo no penhasco
   ao longo da borda inferior custa $-100$ e devolve o agente ao início.
   Use $\gamma = 1$, tamanho de passo constante $\alpha = 0.5$ e
   $\epsilon = 0.1$ constante.
    1. Escreva `sarsa`, uma cópia de `q_learning` que seleciona a próxima ação
       $a'$ com `d2l.epsilon_greedy` antes da atualização, usa-a no
       alvo da :eqref:`eq_qlearning_sarsa` e em seguida a executa. Treine ambos os métodos por
       $500$ episódios em dez sementes e trace o retorno por episódio.
    1. Siga a política gulosa de cada tabela final a partir do início. Qual
       caminho cada método aprende e qual é seu comprimento? Qual método
       coleta mais recompensa enquanto aprende, e por que as duas respostas
       diferem?
    1. Deixe $\epsilon$ cair até zero ao longo do treinamento. O que acontece com os dois
       caminhos aprendidos, e quais valores cada método aprende no
       limite?

    *Adaptado de Richard S. Sutton e Andrew G. Barto,
    [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/RLbook2020.pdf),
    Exemplo 6.6.*
   :exlabel:`ex_qlearning-cliff-walking`

<!--en:f8c6172a-->
[Discussões](https://d2l.discourse.group/t/36797)

<!--en:356fdf80-->
Aprendizado por Diferença Temporal<br>**backups amostrados · Q-learning e SARSA · viés de dupla amostragem · tamanhos de passo de Robbins–Monro · viés de maximização · planejamento por equivalente de certeza**

<!--en:2f1f4b17-->
::: {.slide title="Aprendendo a Agir sem a Tabela de Transição P"}

<!--en:b0445376-->
[Motivação e Modelo Mental]{.kicker}

<!--en:0ab460ad-->
A programação dinâmica somava sobre todos os deslizes possíveis usando o tensor conhecido $P(s' \mid s, a)$, ao passo que um agente lançado em um lago desconhecido observa apenas uma transição realizada por passo:

<!--en:13ec2826-->
- **Realidade de amostra única:** comandar *baixo* na célula 9 produz um único sorteio $(r, s')$ do ambiente, nunca a distribuição completa $(1/3, 1/3, 1/3)$ sobre as células 8, 13 e 10.

<!--en:fe810973-->
- **Aproximação estocástica:** sutton (1988) e Watkins (1989) substituíram a esperança exata no backup de Bellman por um único sucessor observado e deram um pequeno passo amortecido $\alpha$ na direção dele.

<!--en:d826ecad-->
::: {.slide title="Por Que o Controle Livre de Modelo Aprende Valores de Ação Q"}

<!--en:1825611e-->
[Valores de Estado vs. Valores de Ação]{.kicker}

<!--en:498c3c69-->
- **Por que $V^*(s)$ não pode ser amostrado:** em $\max_a \mathbb{E}_{s'}[r + \gamma V(s')]$, $\max_a$ fica *fora* da esperança.

<!--en:28382a73-->
- **Por que $Q^*(s, a)$ pode ser amostrado:** para $(s, a)$ fixo, $\mathbb{E}_{s'}$ fica *fora* de $\max_{a'} Q(s', a')$, tornando $r + \gamma \max_{a'} Q(s', a')$ uma amostra não viesada de $(\mathcal{T}Q)(s, a)$.

<!--en:fafe2110-->
::: {.slide title="Dos Backups Exatos de Bellman aos Alvos Amostrados"}

<!--en:ecb9103a-->
[O Backup do Q-Learning]{.kicker}

<!--en:0ba3b488-->
O painel (c) vs. o painel (d) mostra como o Q-learning substitui a média do ambiente pela única transição observada, mantendo a maximização gulosa no próximo estado $s'$:

<!--en:6aa19915-->
- **Erro de diferença temporal (TD) $\delta_t$:** mede a discrepância entre o alvo de um passo com *bootstrapping* $y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$ e a estimativa atual $Q(s_t, a_t)$.

<!--en:c732830b-->
::: {.slide title="Bootstrapping vs. Estimação de Monte Carlo"}

<!--en:eb86dc8c-->
[Compromisso Viés–Variância nos Alvos de Valor]{.kicker}

<!--en:b7bc5ff4-->
- **Alvo de Monte Carlo ($R_t = \sum_{k \geq 0} \gamma^k r_{t+k}$):** precisa aguardar o término do episódio; não viesado para $Q^{\pi_e}$ da política de comportamento, mas acumula alta variância de transição ao longo de toda a cauda do episódio.

<!--en:6f880448-->
- **Alvo TD de um passo ($y_t = r_t + \gamma \max_{a'} Q(s_{t+1}, a')$):** atualiza *online* após cada transição individual com baixa variância de um passo, trocando o ruído da cauda pelo viés atual da tabela enquanto estima $Q^*$ de forma off-policy.

<!--en:c7041c83-->
::: {.slide title="Rastreando o Fluxo Reverso de Valor ao Longo das Visitas"}

<!--en:5111126b-->
[Cálculo Passo a Passo à Mão]{.kicker}

<!--en:c1eba7bf-->
- **Primeira chegada ao objetivo ($14 \xrightarrow{\textrm{right}} 15$):** o alvo terminal $y = 1$ atualiza $Q(14, \textrm{right}) \leftarrow 0.500$.

<!--en:7076647d-->
- **Passo até 14 ($13 \xrightarrow{\textrm{right}} 14$):** faz *bootstrapping* com $y = 0.95(0.500) = 0.475$, definindo $Q(13, \textrm{right}) \leftarrow 0.238$.

<!--en:cefdc94f-->
- **Deslize para a célula não visitada 10 ($14 \xrightarrow{\textrm{right}} 10$):** o alvo $y = 0$ puxa $Q(14, \textrm{right}) \leftarrow 0.250$, mostrando por que $\alpha_n$ precisa decair.

<!--en:1f050bb8-->
::: {.slide title="Por Que o Q-Learning É Semigradiente, Não Mínimos Quadrados"}

<!--en:d229612b-->
[O Problema da Dupla Amostragem]{.kicker}

<!--en:9733aff9-->
- **Por que o gradiente completo em $\delta^2$ falha (Baird, 1995):** minimizar $\delta_i^2$ empírico penaliza a variância de transição $\textrm{Var}(y \mid s, a)$, aproximando indevidamente os valores de ramos estocásticos $Q(u_1), Q(u_2)$.

<!--en:bff111d8-->
- **Correção por semigradiente:** manter $y_i = r_i + \gamma \max_{a'} Q(s_i', a')$ fixo durante o passo, de modo que $\mathbb{E}[\delta \mid s, a] = (\mathcal{T}Q)(s, a) - Q(s, a)$.

<!--en:91a7e54a-->
::: {.slide title="Tamanhos de Passo de Robbins–Monro e Convergência"}

<!--en:92092676-->
[Eliminando o Ruído de Transição pela Média]{.kicker}

<!--en:d74843d6-->
Na $n$-ésima visita ao par $(s, a)$, definir $\alpha_n = 1/n$ calcula a média amostral exata dos alvos; de modo mais geral, Robbins e Monro (1951) exigem:

<!--en:d593e228-->
- **Teorema de convergência assintótica (Watkins & Dayan, 1992):** em um MDP finito com $\gamma < 1$, se cada par $(s, a)$ for visitado infinitas vezes e $\alpha_n(s, a)$ satisfizer Robbins–Monro, então $Q_n \to Q^*$ com probabilidade $1$.

<!--en:9bf2ec86-->
- **Armadilha de orçamento finito de $\alpha_n = 1/n$:** a ponderação igual dá aos alvos iniciais (calculados quando $Q$ ainda era quase toda zero) o mesmo peso dos alvos finais, exigindo um número exponencial de atualizações em $1/(1-\gamma)$ (Even-Dar & Mansour, 2003).

<!--en:debee8b2-->
- **Padrão com peso polinomial:** nosso cronograma $\alpha_n = 1/(1 + 0.1\,n)$ satisfaz Robbins–Monro enquanto pondera o $k$-ésimo alvo proporcionalmente a $\approx k^9$, esquecendo rapidamente os zeros iniciais.

<!--en:b0f73b5f-->
::: {.slide title="Mascarando o Bootstrapping Apenas no Término"}

<!--en:8f52446a-->
[Tratando Corretamente o Fim dos Episódios]{.kicker}

<!--en:a1f09f98-->
Quando um passo chega a $s'$, devemos zerar o *bootstrapping* $\max_{a'} Q(s', a')$ no término físico (`terminated=True`), mas mantê-lo no truncamento por tempo (`truncated=True`):

<!--en:0290dce9-->
- **Buracos e objetivo terminais:** têm retorno futuro nulo, portanto `(1 - terminated)` mascara `Q[s_next].max()`.

<!--en:74bd13bc-->
- **Limite de tempo de 100 passos:** interrompe a gravação em gelo ativo; mascarar com `truncated` empurraria falsamente os valores próximos ao passo 100 para zero.

<!--en:c66251ee-->
::: {.slide title="Política de Comportamento Epsilon-Gulosa com Desempate"}

<!--en:1d01f36f-->
[Garantindo que Todos os Pares Sejam Testados]{.kicker}

<!--en:69ef0087-->
Para evitar que a seleção gulosa fique presa em uma tabela de zeros não visitada ou ignore permanentemente uma ação subestimada, a política de comportamento $\pi_e$ explora com probabilidade $\epsilon$:

<!--en:2ae3818e-->
- **Por que o desempate aleatório é essencial:** em uma tabela toda nula, `np.argmax` retorna deterministicamente o índice `0` (*esquerda*), ao passo que desempatar uniformemente explora mesmo quando $\epsilon$ é pequeno.

<!--en:76759ca2-->
::: {.slide title="O Laço de Treinamento do Q-Learning Tabular"}

<!--en:908271a0-->
[Implementação em NumPy]{.kicker}

<!--en:fcfdcd06-->
`q_learning` decai $\epsilon$ linearmente de $1.0$ até $0.05$ durante a primeira metade do treinamento e escala o tamanho de passo de cada par pela sua contagem de visitas `visits[s, a]`:

<!--en:30342af8-->
- **Aritmética pura de índices:** cada passo no ambiente atualiza um único elemento da tabela `Q[s, a]` em tempo $O(|\mathcal{A}|)$ usando apenas `(s, a, r, s_next, terminated)`.

<!--en:46ea1a8f-->
::: {.slide title="Por Que a Curva de Treinamento Estabiliza Perto de 0.50"}

<!--en:2b4e4bb4-->
[Retorno de Comportamento vs. Avaliação Gulosa]{.kicker}

<!--en:4e6e9d05-->
Ao longo de 5 sementes de $4{,}000$ episódios no FrozenLake escorregadio, a média móvel de 200 episódios dos retornos de treinamento sobe e estabiliza perto de $0.50$:

<!--en:ded4fb6a-->
- **O que a curva realmente mede:** os retornos de treinamento avaliam a *política de comportamento* $\pi_e$, que continua tomando uma ação aleatória em um passo a cada vinte ($\epsilon = 0.05$) após o episódio $2{,}000$.

<!--en:c3220adb-->
- **O custo da exploração:** mesmo a política ótima exata $\pi^*$, quando forçada a agir aleatoriamente com $\epsilon = 0.05$, vê sua taxa de sucesso em 100 passos cair de **$73.0\%$ para $53.7\%$**.

<!--en:0a8bd8c1-->
::: {.slide title="Avaliando as Tabelas Aprendidas Contra V* e Q* Exatos"}

<!--en:7d16f0b2-->
[Avaliação Exata pelo Modelo]{.kicker}

<!--en:12205e5f-->
Avaliar as políticas gulosas aprendidas $\mathrm{argmax}_a \hat{Q}(s, a)$ com $\epsilon = 0$ via avaliação exata de política revela que todas as sementes recuperaram uma política ótima:

<!--en:4a420ff4-->
- **Arrependimento guloso zero:** todas as sementes atingem arrependimento $0.000$ sob $Q^*$ e a taxa completa de **$73.0\%$** de sucesso após uma mediana de $\approx 96{,}000$ passos de ambiente.

<!--en:f5b9cabf-->
- **Erro assimétrico:** os valores de estado $\max_a \hat{Q}(s, a)$ aproximam $V^*$ dentro de $0.03$, enquanto os elementos de ações subótimas apresentam erro maior ($0.05$–$0.17$) por serem visitados apenas durante passos de exploração aleatória.

<!--en:f11a23a3-->
::: {.slide title="Tabela Q Aprendida vs. Iteração de Valor Exata"}

<!--en:775e9956-->
[Visualizando a Política Gulosa]{.kicker}

<!--en:0263a7de-->
Comparar os valores aprendidos $\max_a \hat{Q}(s, a)$ e os comandos gulosos da semente 0 contra a iteração de valor exata confirma a estratégia atenta a deslizes:

<!--en:7e587962-->
- **Resolução de empate exato na célula 6:** a semente 0 comanda *direita* (`>`) na célula 6 enquanto a iteração de valor escolheu *esquerda* (`<`); ambas as ações têm $Q^*(6, \textrm{left}) = Q^*(6, \textrm{right})$ idênticos e risco de $1/3$ de cair em um buraco.

<!--en:2ec0fa29-->
::: {.slide title="Cronogramas de Tamanho de Passo no Gelo Calmo vs. Escorregadio" layout="tight"}

<!--en:6ba35433-->
[Dinâmica de Convergência sob Orçamento Finito]{.kicker}

<!--en:f553becf-->
No gelo calmo determinístico, os alvos têm variância de transição nula, de modo que $\alpha = 0.9$ constante resolve o lago em $3{,}500$ passos; no gelo escorregadio, acompanhar $Q(s_0, \textrm{left})$ frente a $Q^*(s_0, \textrm{left}) = 0.180$ separa três cronogramas:

<!--en:05564744-->
- **Constante $\alpha = 0.9$:** nunca se acomoda, oscilando fortemente entre $0.05$ e $0.25+$ conforme chegam deslizes individuais.

<!--en:f1846d16-->
- **Média amostral $1/(1+n)$:** fica presa abaixo de $0.03$ porque os alvos iniciais nulos mantêm peso integral $1/n$.

<!--en:439d7d74-->
- **Padrão $1/(1+0.1n)$:** decai devagar o bastante para esquecer os zeros iniciais e estabiliza-se perto de $0.180$.

<!--en:39b3f45a-->
::: {.slide title="Q-Learning Off-Policy vs. SARSA On-Policy"}

<!--en:1e9febfa-->
[Política-Alvo vs. Política de Comportamento]{.kicker}

<!--en:39bc8a82-->
- **Off-policy (Q-learning):** aprende $Q^*$ para a política-alvo gulosa independentemente de qual política de comportamento gerou $(s, a, r, s')$.

<!--en:41d76097-->
- **On-policy (SARSA):** faz *bootstrapping* a partir da ação $a' \sim \pi_e(\cdot \mid s')$ efetivamente executada no próximo passo, convergindo para $Q^{\pi_e}$.

<!--en:a95a8b96-->
::: {.slide title="Viés de Maximização e Q-Learning Duplo"}

<!--en:a0420b05-->
[Por Que Máximos Ruidosos Superestimam]{.kicker}

<!--en:6445e5cf-->
No rastro de tamanhos de passo de $Q(s_0, \textrm{left})$ acima, backups exatos partindo de zero aproximam-se de $0.180$ monotonicamente por baixo, mas o Q-learning ultrapassa esse valor, chegando a $0.22$–$0.33$ entre os episódios 500 e 1500:

<!--en:d0e3f35c-->
- **Desigualdade de Jensen em $\max$:** tomar o máximo sobre estimativas ruidosas seleciona qualquer ação que esteja com erro de estimação positivo no momento, enviesando todo alvo com *bootstrapping* para cima.

<!--en:2faf54a9-->
- **Q-learning duplo (van Hasselt, 2010):** mantém duas tabelas independentes $\hat{Q}_A$ e $\hat{Q}_B$, usando $\hat{Q}_A$ para selecionar $a^* = \mathrm{argmax}_{a'} \hat{Q}_A(s', a')$ e $\hat{Q}_B(s', a^*)$ para avaliar seu alvo, eliminando o viés positivo de maximização.

<!--en:f9a73ce6-->
::: {.slide title="Planejamento por Equivalente de Certeza em um Modelo Aprendido"}

<!--en:afa21842-->
[Eficiência Amostral: Livre de Modelo vs. Baseado em Modelo]{.kicker}

<!--en:5290c04b-->
Em vez de descartar cada transição $(s, a, r, s')$ após um único passo TD, podemos contabilizar as contagens empíricas de transição $N(s, a, s')$ em $\hat{P}(s' \mid s, a) = N(s, a, s')/N(s, a)$ e executar a iteração de valor sobre $(\hat{P}, \hat{r})$:

<!--en:5cac4c79-->
- **Propagação global vs. local:** em 500 episódios ($\approx 10{,}000$ passos), planejar em $\hat{P}$ atinge mediana de $63.9\%$ de sucesso contra $48.6\%$ do Q-learning, pois a iteração de valor propaga recompensas por todas as transições registradas simultaneamente.

<!--en:7cd8a964-->
::: {.slide title="Teste de Conceitos: Controle por Diferença Temporal"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:9da0f1b0-->
Teste seu entendimento sobre atualizações TD, tamanhos de passo e modelos empíricos:

<!--en:d5a2d7fa-->
1. **Atualização TD à mão:** suponha que $Q(14, \textrm{right}) = 0.25$ e que, na próxima visita, *direita* deslize para o objetivo terminal ($r = 1$). Com $\alpha = 0.5$, qual é o erro TD $\delta$ e o elemento atualizado?

<!--en:9c0deb6d-->
2. **Condições de Robbins–Monro:** por que $\alpha_n = 1/(1 + n)$ satisfaz o teorema de convergência de Robbins–Monro, mas apresenta mau desempenho após $4{,}000$ episódios no FrozenLake escorregadio?

<!--en:7f8b737e-->
3. **Armadilha baseada em modelo:** no planejamento por equivalente de certeza, o que o kernel empírico $\hat{P}$ supõe sobre um par estado-ação $(s, a)$ que foi testado apenas uma vez e por acaso escorregou para um buraco?

<!--en:557b98b6-->
**Respostas:**

<!--en:a6beb8c3-->
1. Como o objetivo é terminal, o alvo é $y = 1.0$, o erro TD é $\delta = 1.0 - 0.25 = +0.75$, e $Q(14, \textrm{right}) \leftarrow 0.25 + 0.5(0.75) = 0.625$.

<!--en:ba413a81-->
2. $\alpha_n = 1/(1+n)$ atribui peso igual a todos os alvos (média amostral $1/n$); como os primeiros alvos vêm de *bootstrapping* sobre uma tabela toda nula, são necessárias exponencialmente muitas visitas em $1/(1-\gamma) = 20$ para diluir esses zeros.

<!--en:c37e56e5-->
3. Com $N(s, a) = 1$, $\hat{P}(\textrm{hole} \mid s, a) = 1/1 = 1.0$; o planejador confia totalmente na estimativa empírica e trata $(s, a)$ como queda garantida em buraco até que a exploração force outra visita.

<!--en:492b4da4-->
::: {.slide title="Resumo: Controle Tabular Livre de Modelo e Baseado em Modelo"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:59a03092-->
| Método | Alvo / regra de atualização | Tipo de política e propriedades principais |

<!--en:1868d39f-->
| **Monte Carlo** | $Q(s_t, a_t) \leftarrow Q + \alpha(R_t - Q(s_t, a_t))$ | Alvo não viesado; alta variância ao longo da cauda completa do episódio |

<!--en:b285a5c7-->
| **SARSA** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma Q(s', a') - Q(s, a))$ | TD on-policy; aprende $Q^{\pi_e}$ incluindo o risco da exploração |

<!--en:7bc3bc82-->
| **Q-learning** | $Q(s, a) \leftarrow Q + \alpha(r + \gamma \max_{a'} Q(s', a') - Q(s, a))$ | TD off-policy por semigradiente; converge para $Q^*$ sob Robbins–Monro |

<!--en:e037837b-->
| **Q-learning duplo** | $y = r + \gamma Q_B(s', \mathrm{argmax}_{a'} Q_A(s', a'))$ | Desacopla seleção e avaliação de ações para eliminar o viés de maximização |

<!--en:d03f4730-->
| **Planejamento empírico** | Resolver $V = \mathcal{T}_{\hat{P}, \hat{r}} V$ em $\hat{P} = N(s,a,s')/N(s,a)$ | Alta eficiência amostral; exige $O(|\mathcal{S}|^2|\mathcal{A}|)$ de memória para o modelo |
