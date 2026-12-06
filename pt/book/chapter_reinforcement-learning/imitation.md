<!--en:b69328c5-->
# Aprendendo a Partir de Demonstrações

<!--en:6b6b50e3-->
Todo modelo na parte *Fundamentos* aprendeu a partir de exemplos rotulados: uma imagem e sua classe, uma frase e sua próxima palavra. A seção anterior mostrou o quanto um agente perde quando ninguém fornece rótulos e ele precisa descobrir boas ações experimentando ações ruins. Muitas vezes, porém, alguém pode nos mostrar o que fazer. Suponha que gravemos o que um motorista experiente vê e faz: a imagem da câmera a cada instante e o ângulo de direção escolhido em resposta. Poderíamos treinar uma política de direção a partir desses pares do mesmo modo que treinamos um classificador no Fashion-MNIST, tendo a imagem como entrada e o ângulo de direção como rótulo?

<!--en:9d6af0a1-->
Dean Pomerleau construiu uma rede desse tipo na Carnegie Mellon no final dos anos 1980. Sua rede ALVINN, com uma única camada oculta, mapeava imagens da estrada em uma direção de volante e conduziu uma van por uma rodovia :cite:`Pomerleau.1989`; uma versão posterior aprendia a dirigir em poucos minutos observando uma pessoa dirigir :cite:`Pomerleau.1991`. O método hoje é chamado de *clonagem de comportamento*. Ele não exige nem um modelo do ambiente nem uma recompensa, apenas um especialista cujas escolhas possam ser registradas, e continua sendo a forma mais comum de aprender com um especialista: fazer o ajuste fino de um modelo de linguagem em respostas selecionadas é clonagem de comportamento, tendo o texto até o momento como estado e o próximo token como ação.

<!--en:c92bd798-->
Pomerleau também identificou sua fraqueza. Como o motorista mantinha a van no centro da faixa, as gravações não continham nenhuma imagem do acostamento nem exemplos de como corrigir o curso de volta. Assim que a rede desviava um pouco, ela passava a ver imagens nunca mostradas antes, e ele precisou sintetizar vistas deslocadas da pista, rotuladas com o comando de direção que traria a van de volta ao centro. Um classificador é testado em entradas semelhantes àquelas em que foi treinado, mas uma política escolhe as próximas entradas que verá. Esta seção mede quanto isso custa no lago, mostra como esse custo pode crescer com a duração da tarefa e altera a coleta de dados para que o especialista rotule justamente os estados que o aprendiz alcança por conta própria.

<!--en:986d80b0-->
## Clonagem de Comportamento

<!--en:6afad21b-->
Uma *demonstração* é uma trajetória registrada a partir de um especialista. A clonagem de comportamento guarda apenas os estados visitados pelo especialista e as ações que ele tomou ali; não utiliza recompensas nem modelo de transição. No lago, o especialista é a política ótima $\pi^*$ calculada por iteração de valor na :numref:`sec_valueiter`, de modo que nesta seção $\pi^*$ designa tanto a política ótima quanto o especialista. Usamos gelo calmo, onde cada comando move o agente exatamente na direção pretendida. O especialista percorre então o mesmo caminho de seis movimentos do início ao objetivo em todos os episódios, e seus estados formam um tubo estreito através do lago, como o centro da faixa nas gravações de Pomerleau. Como o modelo do lago é conhecido, podemos calcular todas as taxas de acerto de forma exata e comparar o aprendiz com o especialista sem ruído de amostragem.

<!--en:25d83aba-->
### A Redução à Classificação

<!--en:35a34e73-->
A célula abaixo constrói o lago calmo como um `TabularMDP`, com os arrays $P$ e $r$ e o desconto $\gamma$ da :numref:`sec_mdp`, resolve-o com `d2l.value_iteration` e lê o especialista a partir de `mdp.backup` — o operador de Bellman aplicado a $V^*$ — tomando a melhor ação em cada estado. `demonstrations` executa o especialista no ambiente e registra apenas o que ele viu e o que fez:

<!--en:9fce0f97-->
Três episódios fornecem 18 pares rotulados — os mesmos seis pares repetidos três vezes — porque no gelo calmo todo episódio do especialista é idêntico: *baixo*, *baixo*, *direita*, *baixo*, *direita*, *direita*. Nos estados 0 e 9, *baixo* e *direita* têm o mesmo comprimento até o objetivo, e o empate é resolvido em favor de *baixo*. O especialista jamais visita as células congeladas 1, 2, 3, 6 e 10.

<!--en:e0f8a284-->
A clonagem de comportamento trata esses pares exatamente como a :numref:`sec_softmax` tratou imagens e rótulos: o estado é a entrada, a ação do especialista é a classe, e ajustamos uma distribuição condicional $\pi_\theta(a \mid s)$ com parâmetros $\theta$ maximizando a log-verossimilhança $\sum_i \log \pi_\theta(a_i \mid s_i)$, isto é, minimizando a entropia cruzada. Tudo de que precisamos é de uma política parametrizada e de uma maneira de dar passos de gradiente nela.

<!--en:87eac8f6-->
### O Contêiner de Política

<!--en:800c18c8-->
`Policy` armazena uma rede `policy` que mapeia um estado em uma pontuação por ação, de modo que $\pi_\theta(\cdot \mid s)$ é o softmax das pontuações em $s$, junto com um otimizador Adam `opt_pi` para seus parâmetros. `log_prob` retorna $\log \pi_\theta(a \mid s)$ para um lote de estados e para as ações tomadas neles, justamente a quantidade maximizada pela clonagem de comportamento:

<!--en:ecb2886a-->
O construtor `tabular` cria um modelo de regressão softmax: uma tabela de embeddings guarda uma preferência $\theta_{s,a}$ por par estado–ação, um estado inteiro indexa sua linha e um softmax produz $\pi_\theta(\cdot\mid s)$. A inicialização em zero torna uniforme a política inicial.

<!--en:56149477-->
O argumento `seed` fixa a inicialização aleatória das redes construídas por este e pelos próximos construtores. `seeded` inicializa o gerador de CPU do PyTorch a partir de `seed` dentro de um bloco `with` e restaura o estado do gerador ao sair, de modo que a semente não afeta nenhum sorteio aleatório fora do construtor.

<!--en:8e8cfc6e-->
A tabela é um `d2l.Embed` (:numref:`subsec_utils_embed`), um `nnx.Embed` cujo gradiente é calculado como um único produto matricial em vez de somas atômicas em acelerador. Somas atômicas na mesma linha chegam em ordem variável, o que alteraria os últimos bits de um passo — e, após muitos passos sob taxa de aprendizado alta, execuções inteiras de treinamento — de uma rodada para outra.

<!--en:a578aee7-->
O ambiente troca inteiros e arrays NumPy, por isso três métodos fazem a conversão na fronteira. `act` amostra uma ação de $\pi_\theta(\cdot \mid s)$ usando um gerador NumPy passado pelo chamador, de modo que toda a aleatoriedade que chega ao ambiente provém de uma única fonte visível. Ele segue o protocolo de atuação de `d2l.evaluate` da :numref:`sec_valueiter`, que calcula a média dos retornos de episódios amostrados. `act_greedy` retorna a ação mais provável, e `log_prob_np` retorna as log-probabilidades como um array NumPy:

<!--en:19c129d1-->
Os três métodos executam sob `torch.inference_mode`, pois nada do que calculam é diferenciado.

<!--en:599c107e-->
`act` e `act_greedy` executam a rede por meio de `d2l.forward_np`; `log_prob_np`, assim como `policy_step` abaixo, preenche seu lote até um comprimento padronizado com `d2l.padded`, reutilizando código compilado entre diferentes tamanhos de lote; `d2l.shared_adam` compartilha um mesmo otimizador entre agentes com a mesma taxa de aprendizado, reaproveitando as atualizações compiladas. Essas funções auxiliares estão na :numref:`sec_utils`. `log_prob` aceita um argumento opcional `policy` porque `nnx.value_and_grad` diferencia em relação ao módulo recebido, e a atualização repassa esse módulo na chamada. O JAX só calcula gradientes dentro de uma transformação desse tipo.

<!--en:c169ca01-->
Para uma política sobre um conjunto pequeno de estados, `probs` lê toda a tabela $\pi_\theta(a \mid s)$ do aprendiz na forma de um array, permitindo os cálculos exatos deste capítulo:

<!--en:68fa13d0-->
### Ajustando o Clone

<!--en:6e72879f-->
Ajustar o clone consiste em subir o gradiente de $\frac{1}{n}\sum_i w_i \log \pi_\theta(a_i \mid s_i)$ com todos os pesos $w_i$ iguais a um. `policy_step` realiza um passo de otimizador nesse objetivo para um lote de estados, ações e pesos:

<!--en:480f0f64-->
Os pesos chegam como um array NumPy, isto é, como dados puros, sem fluxo de gradiente através deles. Na clonagem de comportamento, todos valem um.

<!--en:fd83b020-->
Por quanto tempo o ajuste deve prosseguir? Treinada até convergir, uma tabela com uma linha por estado copiaria exatamente as seis ações demonstradas e, no gelo calmo, o clone percorreria sempre o caminho do especialista. Classificadores reais não são exatos: entradas parecidas entre si, capacidade limitada e rótulos ruidosos deixam algum erro na distribuição de treinamento. Para conferir um erro desse tipo ao clone, `clone` chama `policy_step` com pesos unitários até que $\pi_\theta$ discorde das ações demonstradas com probabilidade no máximo $\varepsilon = 0.2$, na média dos pares. Essa regra de parada fixa $\varepsilon$, mantendo constante o erro de ajuste em todas as comparações desta seção:

<!--en:4216b5ce-->
Quatorze passos do Adam reduzem a discordância para 0.182. Como todos os estados demonstrados aparecem com a mesma frequência e recebem o mesmo gradiente, cada uma das seis linhas termina com probabilidade 0.818 na ação do especialista e 0.061 em cada uma das outras três, como ilustra a linha do estado 9. O estado 10 nunca foi demonstrado: sua linha não recebe gradiente e permanece uniforme, fazendo o clone discordar do especialista três vezes em quatro ali. Repetir os dados não muda o ajuste: a perda média sobre três cópias de seis pares é idêntica à média sobre uma única cópia, de modo que clonar um episódio do especialista ou cem episódios produz exatamente a mesma tabela.

<!--en:94193d26-->
## Mudança de Distribuição

<!--en:6a40f976-->
### Treinamento e Implantação

<!--en:417e3491-->
A garantia de um classificador refere-se à distribuição da qual vieram seus dados de treinamento. A clonagem de comportamento treina nos estados que o especialista visita, mas é implantada nos estados produzidos por suas próprias ações. Implantamos o clone de duas maneiras: de forma gulosa, escolhendo a ação mais provável, e por amostragem de $\pi_\theta$ com `act`, tal como um modelo de linguagem amostra seu próximo token.

<!--en:3fbc8f76-->
Como o lago é conhecido, a distribuição de estados de uma política pode ser calculada exatamente em vez de amostrada. Seja $d^\pi_t(s)$ a probabilidade de a política $\pi$ estar no estado $s$ após $t$ passos. Ela começa com toda a massa concentrada no estado inicial, e cada passo propaga essa massa através da política e do kernel:

<!--en:15a42a7f-->
A massa em $s'$ no próximo passo é a soma da massa enviada por cada estado segundo as ações escolhidas pela política. `visitation` executa essa recursão até o limite de 100 passos do lago; como o objetivo e os buracos encerram o episódio e retêm sua massa, a massa acumulada no objetivo após 100 passos é a probabilidade exata de sucesso. Uma execução de Monte Carlo de `d2l.evaluate` confere esse número para o clone por amostragem:

<!--en:7c9ff1fd-->
O especialista alcança o objetivo todas as vezes, assim como o clone guloso: em cada linha demonstrada, a ação mais provável é a do especialista, de modo que o clone guloso segue o caminho do especialista sem desviar. Já o clone por amostragem alcança o objetivo em 66% de seus episódios e cai em um buraco nos demais; os 1000 episódios amostrados concordam dentro da margem de ruído. Nada no gelo calmo é aleatório além das próprias escolhas do clone, logo cada saída do caminho decorre de uma ação errada tomada por ele mesmo.

<!--en:92d1bf5b-->
A culpa seria do classificador? A célula seguinte mede com que frequência o clone discorda do especialista em três conjuntos de estados: seus pares de treinamento, os estados de 100 novos episódios do especialista e os estados visitados pelo próprio clone, ponderados pela frequência com que ele os visita. Em seguida, clona 1, 10 e 100 episódios do especialista:

<!--en:02dfcbe6-->
Em novos episódios do especialista, o clone erra com a mesma frequência observada em seus pares de treinamento, 18% das vezes, de modo que não há lacuna de generalização: as demonstrações cobrem toda a distribuição do especialista. Aqui, mais dados do especialista não ajudam: nenhum estado novo aparece, e todo clone dos mesmos seis pares repetidos resulta na mesma tabela, acertando 66% das vezes. Nos seus próprios estados, contudo, o clone erra mais — 22% das vezes — porque alguns deles são células sem dados, nas quais ele discorda com probabilidade $3/4$. Os estados em que a política é testada mudaram, e foram suas próprias ações que os mudaram. Isso é *mudança de distribuição* (distribution shift). Em uma tarefa de seis passos essa mudança ainda é modesta, e a :numref:`subsec_il_state_divergence` mede que fração da perda ela explica.

<!--en:c28616b4-->
### Falta de Cobertura

<!--en:c837160f-->
A falta de cobertura é um modo de falha distinto. No gelo escorregadio, o próprio especialista desliza, de modo que o conjunto de estados visitados por ele é aleatório, e poucos episódios podem deixar de fora algum estado onde a ação certa faz diferença. A próxima célula constrói o lago escorregadio e sua política ótima, sorteia 200 conjuntos de dados de $n$ episódios do especialista para cada $n$ e avalia exatamente o clone guloso de cada conjunto. Esse clone escolhe a ação do especialista em todo estado demonstrado; em qualquer outro estado, sua linha permanece uniforme e o empate vai para a ação 0. A célula monta essa tabela diretamente em vez de ajustar 600 clones:

<!--en:8f888116-->
Com um único episódio, cerca de um conjunto de dados em três produz um clone com menos da metade da taxa de acerto do especialista; com três episódios, um ou dois em cem; com dez, nenhum dos 200. A falta de cobertura desaparece à medida que se acumulam dados do especialista. A mudança de distribuição não desaparece, porque os estados alcançados pelo clone por meio de seus próprios erros são estados que o especialista jamais visita.

<!--en:97eac60b-->
## Erro Cumulativo

<!--en:e48dbf40-->
### Crescimento Quadrático e Linear do Erro

<!--en:0d4ab126-->
O caminho do especialista no lago tem seis movimentos. Como cresce o custo de um erro por passo quando a tarefa é mais longa? O aprendizado supervisionado delimita a probabilidade de erro em uma única decisão. Em uma tarefa sequencial, um erro inicial altera todos os estados seguintes e pode custar todas as recompensas posteriores. As demonstrações amostram estados das distribuições do especialista $d^{\pi^*}_t$, de modo que a clonagem de comportamento controla a taxa de erro do clone apenas ali e em nenhum outro lugar.

<!--en:f6d9ac75-->
**Proposição (erro cumulativo).** *Considere uma tarefa episódica de $T$ passos com recompensas em $[0, 1]$ a cada passo, e uma política $\hat\pi$ que em cada passo $t$ discorda do especialista com probabilidade no máximo $\varepsilon$ quando o estado é sorteado da distribuição do especialista $d^{\pi^*}_t$. (i) O retorno esperado de $\hat\pi$ fica aquém do retorno do especialista em no máximo $\varepsilon T(T+1)/2 \leq \varepsilon T^2$, e existem tarefas nas quais essa perda é dessa ordem sempre que $\varepsilon T \leq 1$. (ii) Se, em vez disso, $\hat\pi$ discorda com probabilidade no máximo $\varepsilon$ quando o estado é sorteado de sua própria distribuição $d^{\hat\pi}_t$, e uma única ação errada seguida pelo comportamento do especialista custa no máximo $u$, então a perda em relação ao especialista é de no máximo $u \varepsilon T$* :cite:`Ross.Bagnell.2010`.

<!--en:e717e562-->
**Demonstração.** (i) Execute $\hat\pi$ e o especialista a partir do mesmo estado inicial e com a mesma aleatoriedade do ambiente, de modo que suas trajetórias coincidam até o primeiro instante em que $\hat\pi$ toma uma ação diferente da do especialista. O estado do especialista no passo $t$ é sorteado de $d^{\pi^*}_t$, e a primeira discordância só pode ocorrer no passo $t$ se $\hat\pi$ discordar naquele estado, evento de probabilidade no máximo $\varepsilon$. Daí em diante, $\hat\pi$ pode perder no máximo as recompensas dos passos $t, \ldots, T$, que são $T-t+1$ ao todo. Somando sobre $t$, a perda é no máximo $\sum_{t=1}^{T} \varepsilon (T-t+1) = \varepsilon T(T+1)/2$. (ii) Seja $\pi_k$ a política híbrida que segue $\hat\pi$ nos primeiros $k$ passos e o especialista depois disso, de modo que $\pi_0$ é o especialista e $\pi_T$ é $\hat\pi$. Duas políticas híbridas consecutivas $\pi_{k-1}$ e $\pi_k$ diferem apenas na ação do passo $k$, tomada em um estado sorteado de $d^{\hat\pi}_k$. Essa ação discorda do especialista com probabilidade no máximo $\varepsilon$, e uma discordância seguida pelo comportamento do especialista custa no máximo $u$. O retorno do especialista menos o de $\hat\pi$ é a soma das $T$ diferenças entre híbridas consecutivas, sendo portanto no máximo $u \varepsilon T$. $\blacksquare$

<!--en:56768b55-->
A segunda parte usa o argumento telescópico de :citet:`Kakade.Langford.2002`. Se $\varepsilon$ for a média das taxas de erro por passo ao longo dos $T$ passos em vez de seu máximo, a soma na parte (i) continua limitada por $\varepsilon T^2$. A parte (i) cobra do primeiro erro tudo o que vem depois, porque a partir dali a política entra em estados onde nada controla seu erro. A parte (ii) transfere a medição de $\varepsilon$ para os próprios estados da política, mas só traz ganho quando $u$ é pequeno — isto é, quando a tarefa permite recuperação após uma ação errada. Se um único erro for fatal, $u$ é da ordem do horizonte restante e a parte (ii) volta a fornecer ordem $\varepsilon T^2$.

<!--en:330cdd33-->
Como o horizonte do lago é fixo, acompanhamos o crescimento com $T$ em uma cadeia de $T$ passos. O especialista move-se para a direita em todos os passos e ganha um ponto por passo. Dois imitadores discordam dele independentemente com probabilidade $\varepsilon$ em cada passo. Para o imitador *clonado*, um erro é permanente: ele sai da cadeia rumo a estados nunca vistos no treinamento e não ganha mais nada dali em diante, recebendo a recompensa do passo $t$ com probabilidade $(1-\varepsilon)^t$. O imitador *com recuperação* retorna à cadeia após um único passo, de modo que um erro custa exatamente uma recompensa — o caso da parte (ii) com $u = 1$ — e ele recebe a recompensa do passo $t$ com probabilidade $1-\varepsilon$. A célula calcula exatamente o retorno perdido para $\varepsilon = 0.01$ e $T$ até 64:

<!--en:fcb2ad1a-->
Em eixos logarítmicos, o imitador clonado acompanha de perto a referência quadrática $\varepsilon T(T+1)/2$, ficando a menos de 3% em $T = 10$ e de 10% em $T = 30$, e afasta-se gradualmente para baixo conforme $\varepsilon T$ cresce, pois o primeiro erro só pode ocorrer uma vez: a primeira discordância cai no passo $t$ com probabilidade $\varepsilon(1-\varepsilon)^{t-1}$, menor que o $\varepsilon$ cobrado pelo limite. Ele nunca ultrapassa a referência, como exige a parte (i). Já o imitador com recuperação perde exatamente $\varepsilon T$. Em $T = 64$, o imitador clonado perde cerca de 17 recompensas e o imitador com recuperação perde 0.64, cerca de 27 vezes menos. O exercício :exref:`ex_imitation-chain-closed-form` deduz ambas as curvas em forma fechada.

<!--en:8c4c625c-->
### Decomposição da Perda do Clone

<!--en:4f23af7c-->
De volta ao lago, quanto da perda de 34 pontos do clone vem da mudança de distribuição? O clone pode falhar de duas maneiras. Pode cair em um buraco diretamente a partir do caminho do especialista, por uma ação errada em um dos seis estados em que foi treinado — esse é o erro $\varepsilon$ na distribuição do especialista, que apenas um ajuste melhor reduz. Ou pode sair do caminho para uma célula sem dados e falhar a partir dali — essa é a mudança de distribuição. A próxima célula torna absorventes as células fora do caminho, fazendo `visitation` medir com que frequência o clone sai da rota, e compara com que frequência alcançam o objetivo os episódios que permanecem no caminho e os que saem dele. Sua última linha avalia um aprendiz que apresenta o erro de 18% do clone em todas as células, dentro e fora do caminho:

<!--en:a8d93a85-->
O clone sai do caminho em 17% de seus episódios, sempre por uma ação errada do estado 0 para a célula 1, ou dos estados 9 ou 14 para a célula 10 (:numref:`fig_rl_compounding_error`). Os episódios que permanecem no caminho alcançam o objetivo em 72% das vezes, e os que saem dele em 39% das vezes. A perda se divide na mesma proporção: dos 34 pontos perdidos, 24 vêm de quedas diretas a partir do próprio caminho ($0.828 \times 0.285$) e 10 vêm de falhas após sair dele ($0.172 \times 0.606$). Um aprendiz com o erro do clone em todas as células alcançaria o objetivo em 73.5% das vezes; logo, rotular células fora do caminho recupera cerca de 7.5 dos 34 pontos — menos que os 10 inteiros, porque mesmo uma célula rotulada continua errando 18% das vezes. Nesse lago, a mudança de distribuição responde por cerca de um quinto da perda do clone. O restante decorre do próprio erro de 18%, dentro e fora do caminho, que nenhuma mudança nos dados elimina. Em um caminho mais longo, o clone sai da rota com muito mais frequência; o exercício :exref:`ex_imitation-dagger-s-budget` verifica o efeito disso sobre as duas parcelas da perda no lago $8 \times 8$.

<!--en:d28756ab-->
![Por onde anda o clone desta seção no lago calmo. As setas azuis marcam o caminho de seis movimentos do especialista. Cada célula exibe a probabilidade de o clone implantado — que amostra suas ações e discorda do especialista com probabilidade $\varepsilon = 0.18$ nos estados do especialista — entrar na célula dentro do limite de 100 passos; células mais escuras são visitadas com mais frequência. As setas tracejadas indicam as saídas do clone para células onde ele não tem dados e age uniformemente: de 0 para 1, e de 9 ou 14 para 10. O clone alcança o objetivo com probabilidade $0.66$; os buracos vizinhos ao caminho, 5 e 12, absorvem a maior parte do restante.](../img/mdl-rl-compounding-error.svg)

<!--en:1c571f9c-->
## Coleta Interativa de Dados

<!--en:a81a5e9e-->
### Agregação de Conjuntos de Dados

<!--en:fa9487b6-->
Mais demonstrações não conseguem corrigir a mudança de distribuição, porque o especialista jamais visita as células onde o clone erra. É o aprendiz quem precisa visitá-las, e o especialista quem precisa rotulá-las. O *DAgger*, abreviação de agregação de conjuntos de dados (dataset aggregation), faz exatamente isso :cite:`Ross.Gordon.Bagnell.2011`: executa o aprendiz atual, pergunta ao especialista qual ação ele teria tomado em cada estado visitado pelo aprendiz, acrescenta esses pares ao conjunto de dados e reajusta o modelo (:numref:`fig_rl_dagger_loop`). O modelo, a função de perda, o otimizador e a regra de parada permanecem os mesmos; mudam apenas os dados.

<!--en:71585537-->
![Uma rodada do DAgger. O aprendiz escolhe os estados e o especialista fornece os rótulos: o aprendiz é executado, o especialista indica a ação que tomaria em cada estado visitado pelo aprendiz, e esses pares juntam-se ao conjunto de dados no qual o aprendiz é reajustado. O primeiro conjunto de dados consiste nas próprias demonstrações do especialista.](../img/mdl-rl-dagger-loop.svg)

<!--en:5d92c5f0-->
`relabel` executa o aprendiz com `act`, amostrando tal como na implantação, e rotula os estados visitados com as ações do especialista:

<!--en:4d3d38e4-->
`dagger` parte das três demonstrações, executa quatro rodadas de dez episódios do aprendiz cada, reajusta com `clone` após cada rodada e avalia cada aprendiz de forma exata. `d2l.run_seeds` da :numref:`sec_utils` repete o experimento em dez sementes e empilha os resultados:

<!--en:96c9c87f-->
A rodada 0 corresponde à clonagem de comportamento em 0.66. Cada rodada acrescenta cerca de 65 rótulos, a maioria nos seis estados do caminho e, de vez em quando, em alguma célula fora dele. Em quatro rodadas — poucas centenas de rótulos — a mediana nas dez sementes chega a algo entre 0.70 e 0.735, a depender das dez sementes, atingindo ou ficando muito perto do nível 0.735 de um aprendiz com o erro do clone em todas as células; em todas as sementes, o aprendiz da quarta rodada supera a clonagem de comportamento. A clonagem de comportamento, com qualquer quantidade de rótulos do especialista, permanece estagnada em 0.66. O DAgger recupera exatamente a parcela da perda oriunda dos estados fora do caminho. A diferença restante até o especialista é o próprio erro de 18% do ajuste, no qual o DAgger não toca. Um aprendiz cai exatamente sobre 0.735, e não apenas perto dele: o Adam divide o passo de cada parâmetro pela magnitude dos próprios gradientes daquele parâmetro, e o gradiente de uma linha rotulada é igual à sua contagem de rótulos multiplicada por um fator comum a todas as linhas rotuladas, de modo que toda linha rotulada termina no mesmo 0.818 independentemente de quantas vezes foi rotulada. Assim, o aprendiz fica determinado apenas por quais células possuem rótulos e, assim que toda célula alcançável recebe ao menos um, ele coincide exatamente com o aprendiz de 0.735.

<!--en:21049617-->
As rodadas não precisam melhorar monotonicamente. Em algumas sementes, uma rodada reduz ligeiramente o acerto, chegando a 0.649 no pior caso, e o exercício :exref:`ex_imitation-dagger-guarantee` identifica a causa. A garantia de :citet:`Ross.Gordon.Bagnell.2011` refere-se ao melhor aprendiz da sequência, ou a um sorteado uniformemente dela, e não ao último. Ela supõe muitas rodadas de coleta de dados, um aprendiz sem arrependimento treinado no conjunto de dados acumulado e, na análise original, uma mistura entre ações do especialista e do aprendiz durante a coleta. Também exige que o especialista esteja disponível sob consulta para rotular quaisquer estados que o aprendiz alcance. Manter os dados de todas as rodadas anteriores impede que a política ajustada dependa apenas de suas trajetórias mais recentes.

<!--en:eb460ec4-->
### Ajuste Fino Supervisionado como Clonagem de Comportamento

<!--en:c267efa5-->
O MDP de tokens da :numref:`sec_mdp` transforma o ajuste fino supervisionado de um modelo de linguagem em um caso particular de clonagem de comportamento. O estado é o contexto — o prompt seguido dos tokens já escritos; a ação é o próximo token; a transição o anexa com probabilidade um; e as respostas selecionadas são as demonstrações do especialista. A entropia cruzada do ajuste fino coincide com a log-verossimilhança negativa da clonagem de comportamento, somada ao longo dos tokens de cada resposta. O horizonte $T$ é o comprimento da resposta, e $u$ é o custo de um token errado caso o modelo continue bem depois dele: pequeno para uma palavra incomum mas inofensiva, enorme para um dígito errado no início de um cálculo sobre o qual todos os passos seguintes se apoiam. Na implantação, o modelo amostra seus próprios tokens e condiciona-se a eles, fazendo seus contextos derivarem em relação aos das respostas selecionadas à medida que a resposta cresce.

<!--en:f1db1044-->
Aplicar o DAgger a um modelo de linguagem exige um especialista que rotule os próprios prefixos gerados pelo modelo: para cada contexto produzido pelo aluno, qual token deveria vir a seguir. Pessoas não conseguem fazer isso para milhões de prefixos, mas um modelo maior consegue. A destilação on-policy treina um modelo aluno em suas próprias amostras usando como rótulos as distribuições do próximo token fornecidas por um modelo professor :cite:`Agarwal.Vieillard.Zhou.ea.2024`; trata-se do DAgger tendo o professor como especialista sob consulta. A clonagem de comportamento também constitui o primeiro baseline padrão em aprendizado por reforço offline, no qual apenas um conjunto fixo de dados está disponível, e a :numref:`sec_offline` compara métodos offline com ela.

<!--en:8db2ea81-->
A clonagem de comportamento transforma as escolhas gravadas de um especialista em uma política usando nada além de um classificador, e o DAgger remove a parcela da perda oriunda dos próprios estados do aprendiz alterando apenas os dados. Ambos exigem um especialista: alguém que demonstre e, no caso do DAgger, alguém disponível sob consulta para rotular tudo o que o aprendiz fizer. Quando não há especialista disponível, restam dois caminhos. Se as regras do ambiente forem conhecidas e diferenciáveis, boas ações podem ser calculadas diretamente a partir delas, como faz a :numref:`sec_optimal_control` para estados e ações contínuos. Se as regras também forem desconhecidas, a mesma atualização da clonagem continua aplicável assim que substituímos o peso $w_i = 1$ por um número que indique quão bem a ação se saiu. A :numref:`sec_policygradient` deduz esse peso a partir da recompensa.

<!--en:30ac03ff-->
## Resumo

<!--en:8ef07467-->
A clonagem de comportamento ajusta uma política $\pi_\theta(a \mid s)$ aos pares estado–ação de um especialista por entropia cruzada, como uma regressão softmax, sem precisar de modelo de transição nem de recompensa; cada passo de ajuste é um passo de gradiente nas log-probabilidades com pesos unitários. O ajuste controla o erro da política na distribuição de estados do especialista, mas a política implantada visita os estados gerados por suas próprias ações. Um erro por passo $\varepsilon$ nos estados do especialista pode custar até $\varepsilon T(T+1)/2$ de retorno ao longo de $T$ passos, enquanto o mesmo erro nos próprios estados da política custa no máximo $u \varepsilon T$ quando um único deslize custa no máximo $u$. No caminho de seis movimentos do lago calmo, acrescentar mais dados do especialista não altera o clone, e o desvio para estados jamais visitados pelo especialista explica cerca de um quinto de sua perda. O DAgger rotula os próprios estados do aprendiz com as ações do especialista e recupera essa parcela alterando apenas os dados.

<!--en:2294243a-->
## Exercícios

<!--en:709f0dd5-->
1. **A cadeia em forma fechada.** No experimento da cadeia da :numref:`subsec_il_error_bounds`, um imitador discorda do especialista independentemente com probabilidade $\varepsilon$ em cada passo $t = 1, \ldots, T$. O imitador clonado ganha a recompensa do passo $t$ somente se tiver concordado em todos os passos até $t$. O imitador com recuperação a ganha sempre que concorda no passo $t$.
    1. Deduza em forma fechada o retorno esperado $G(T)$ que o imitador clonado perde em relação ao especialista e mostre que o imitador com recuperação perde $\varepsilon T$. Compare ambos com os valores impressos para $\varepsilon = 0.01$ e $T = 64$.
    1. Expanda $G(T)$ até segunda ordem em $\varepsilon$. Mostre que o termo de primeira ordem coincide com o limite $\varepsilon T(T+1)/2$ da proposição e encontre o termo de segunda ordem. O que seu sinal indica sobre a posição da curva clonada em relação à referência? Para $\varepsilon = 0.01$, até qual horizonte o termo de primeira ordem fica a menos de 10% de $G(T)$?
    1. Como $G(T)$ cresce quando $\varepsilon T \gg 1$, e qual condição sobre $\varepsilon T$ o regime quadrático exige portanto? Calcule a razão entre as duas perdas em $\varepsilon = 0.01$ e $T = 64$, na extremidade direita do gráfico, e compare-a com a razão $(T+1)/2$ entre as duas referências.
   :exlabel:`ex_imitation-chain-closed-form`

<!--en:12ae6aa0-->
1. **Ajuste fino como clonagem de comportamento.** A :numref:`subsec_il_sft` identifica o ajuste fino supervisionado de um modelo de linguagem com a clonagem de comportamento: o contexto é o estado, o próximo token é a ação e as respostas selecionadas são as demonstrações.
    1. A proposição da :numref:`subsec_il_error_bounds` supõe a mesma taxa de erro $\varepsilon$ em todos os passos. Um modelo ajustado pode errar a uma taxa constante pequena ao longo das respostas selecionadas, mas a uma taxa que cresce com a posição ao longo de suas próprias respostas geradas. Explique por quê e indique qual parte da proposição descreve então o modelo.
    1. Além da quantidade necessária, por que pessoas são uma fonte ruim de rótulos do DAgger para um modelo de linguagem? A destilação on-policy rotula cada prefixo do aluno com toda a distribuição do próximo token do professor em vez de um único token. Escreva a perda resultante e mostre que ela se reduz à perda da clonagem de comportamento quando o professor concentra toda a sua probabilidade em um único token.

<!--en:8caec13f-->
1. [code] **Demonstrações necessárias para cobertura.** ● A célula de cobertura da :numref:`subsec_il_distribution_shift` constrói o lago escorregadio `mdp_ice` e sua política ótima `pi_ice`. A probabilidade de uma política determinística `pi` alcançar o objetivo é a massa no objetivo após `visitation(mdp_ice, one_hot[pi])`.
    1. Para cada estado não terminal $s$, calcule a probabilidade de acerto da política que segue `pi_ice` exceto em $s$, onde toma a ação 0. Chame $s$ de crítico se esse desvio reduzir a probabilidade de acerto para menos da metade da de `pi_ice`. Quais estados são críticos?
    1. Seja $q_s$ a probabilidade de um episódio do especialista visitar $s$. Calcule $q_s$ exatamente com o argumento `absorbing` de `visitation`: torne $s$ absorvente e leia a massa em $s$ após 100 passos. Qual estado não terminal tem $q_s = 0$, e o que isso implica para qualquer volume de dados do especialista? Quão provável é um conjunto de dados de três episódios nunca visitar o estado 13?
    1. Tratando os estados críticos como independentes, preveja a partir de seus $q_s$ a probabilidade de $n \in \{1, 3, 10\}$ episódios do especialista deixarem algum estado crítico sem demonstração e compare a previsão com as taxas impressas pela célula. A previsão fica acima ou abaixo dos valores reais, e o que isso revela sobre as visitas a diferentes estados críticos?
   :exlabel:`ex_imitation-demonstrations-coverage`

<!--en:9e1e5755-->
1. [code] **DAgger em um caminho mais longo.** ● No lago calmo $4 \times 4$, a mudança de distribuição explica cerca de um quinto da perda do clone. Repita o experimento no lago calmo $8 \times 8$, `gym.make('FrozenLake-v1', map_name='8x8', is_slippery=False)`, cujo caminho ótimo exige 14 movimentos: reconstrua `env`, `mdp`, `pi_star`, `demo_s` e `demo_a`, e reexecute as células desta seção.
    1. Calcule a probabilidade de acerto do clone por amostragem, a probabilidade de ele sair do caminho do especialista e a probabilidade de acerto de um aprendiz com o erro do clone em todas as células. Que fração da perda do clone ocorre após ele sair do caminho, e que fração os rótulos fora do caminho conseguem recuperar? Por que a primeira cresce com o comprimento do caminho enquanto a segunda não?
    1. Execute o DAgger em dez sementes e trace a taxa de acerto em função do número de consultas ao especialista, ao lado da clonagem de comportamento com pelo menos a mesma quantidade de rótulos do especialista.
    1. Uma política tabular precisa de no máximo um rótulo por estado. Conte os estados distintos que o DAgger já rotulou após cada rodada e estime de quantas consultas ele precisaria se consultasse o especialista apenas nos estados ainda sem rótulo.
   :exlabel:`ex_imitation-dagger-s-budget`

<!--en:2a7f3bd8-->
1. **A garantia do DAgger.** ● Na análise de :citet:`Ross.Gordon.Bagnell.2011`, a política coletora de dados $\pi_i$ da iteração $i$ toma a ação do especialista com probabilidade $\beta_i$ em cada passo e a ação do aprendiz atual $\hat\pi_i$ caso contrário. O aprendiz seguinte $\hat\pi_{i+1}$ minimiza a perda nos dados agregados das iterações $1, \ldots, i$, tal como faz o reajuste com `clone`. Escreva $d_\pi = \frac{1}{T}\sum_{t=1}^T d^\pi_t$ para a distribuição média de estados sob $\pi$, seja $c(s, \pi) \in [0, c_{\max}]$ uma perda de classificação de $\pi$ em $s$, como $\mathbf{1}(\pi(s) \neq \pi^*(s))$, e defina $c_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}[c(s, \pi)]$.
    1. Mostre que $\|d_{\pi_i} - d_{\hat\pi_i}\|_1 \leq 2\min(1, T\beta_i)$.
    1. Seja $\varepsilon_N = \min_\pi \frac{1}{N}\sum_{i=1}^N c_i(\pi)$ a perda da melhor política em retrospecto e suponha que os aprendizes tenham arrependimento médio de no máximo $\delta_N$:
       $$\frac{1}{N}\sum_{i=1}^N c_i(\hat\pi_i) - \varepsilon_N \leq \delta_N.$$
       Mostre que algum aprendiz $\hat\pi_j$ da sequência satisfaz
       $$\mathbb{E}_{s \sim d_{\hat\pi_j}}[c(s, \hat\pi_j)] \leq \varepsilon_N + \delta_N + \frac{2c_{\max}}{N}\sum_{i=1}^N \min(1, T\beta_i).$$
       A demonstração do Teorema 4.1 do artigo deduz esse limite antes de simplificar a última soma.
    1. O laço da :numref:`subsec_il_dagger` usa $\beta_1 = 1$ e $\beta_i = 0$ para $i \geq 2$. Especialize o limite para esse cronograma e para a perda 0-1, combinando-o com a parte (ii) da proposição na :numref:`subsec_il_error_bounds`. Como $N$ deve crescer com $T$ para que o termo que não envolve $\varepsilon_N$ nem $\delta_N$ permaneça limitado?
    1. Em algumas sementes da execução impressa, o aprendiz da primeira rodada fica pior que a clonagem de comportamento. Mostre que rotular apenas o estado 1 reduz a taxa exata de acerto do clone no lago calmo, explicando essa queda a partir da ação do especialista no estado 1 e das linhas do aprendiz nos estados 1 e 2 antes e depois do rótulo. O que seria necessário para identificar o melhor aprendiz de uma sequência?
   :exlabel:`ex_imitation-dagger-guarantee`

<!--en:0804f968-->
1. **Recompensas por trás das demonstrações.** ● O texto aprendeu diretamente a partir das ações do especialista. O *aprendizado por reforço inverso*, em vez disso, infere uma recompensa sob a qual as demonstrações são ótimas e depois planeja com essa recompensa.
    1. Pelo argumento telescópico da :numref:`subsec_vi_shaping`, toda moldagem baseada em potencial $\tilde r(s, a, s') = r(s, a) + \gamma
       \Phi(s') - \Phi(s)$ de $r$ com $\Phi = 0$ nos estados terminais mantém o especialista ótimo. Mostre que a recompensa identicamente nula também torna o especialista ótimo. O que esses dois fatos implicam sobre recuperar $r$ a partir de demonstrações?
    1. O aprendizado por reforço inverso de entropia máxima :cite:`Ziebart.Maas.Bagnell.ea.2008` modela as trajetórias de uma tarefa episódica determinística com estado inicial fixo como $P_\theta(\tau) \propto \exp\big(\sum_t r_\theta(s_t, a_t)\big)$ sobre as trajetórias viáveis, ajustando $\theta$ pela maximização da verossimilhança das demonstrações. Por que esse critério rejeita a recompensa nula para um especialista que alcança o objetivo? Suponha que toda trajetória viável termine em um estado terminal. Por que, nesse caso, o critério não consegue distinguir $r$ de sua moldagem por potencial com $\gamma = 1$, e qual etapa de seu argumento falha em trajetórias cortadas por um limite de tempo?

<!--en:98c64ec1-->
[Discussões](https://d2l.discourse.group/t/36796)

<!--en:2c4e9eab-->
Aprendendo a Partir de Demonstrações<br>**clonagem de comportamento · mudança de covariáveis e de distribuição · erro cumulativo quadrático · DAgger · ajuste fino supervisionado e destilação**

<!--en:61882b83-->
::: {.slide title="Por Que um Clone com 82% de Acurácia Vence Apenas 66% das Vezes"}

<!--en:b0445376-->
[Motivação e Modelo Mental]{.kicker}

<!--en:7466c255-->
- **ALVINN de Pomerleau (1989):** como o motorista humano permanecia no centro da faixa, as demonstrações da câmera não continham exemplos de recuperação a partir do acostamento.

<!--en:a1707bed-->
- **Benchmark no FrozenLake calmo:** um clone que concorda com $\pi^*$ com probabilidade $0.818$ nos estados demonstrados vence apenas **$66.0\%$** dos episódios — quer seja treinado em $3$ episódios do especialista, quer em $1{,}000$.

<!--en:047aee1b-->
::: {.slide title="Registrando Demonstrações do Especialista no Gelo Calmo"}

<!--en:d3bf98f8-->
[Redução à Classificação Supervisionada]{.kicker}

<!--en:81a21615-->
Uma **demonstração** é uma trajetória do especialista $(s_0, a_0^*, s_1, a_1^*, \ldots)$; a **clonagem de comportamento** descarta recompensas e dinâmica, retendo apenas os pares $(s_i, a_i^*)$:

<!--en:51722905-->
- **Tubo estreito no espaço de estados:** no gelo calmo, todo episódio do especialista percorre exatamente a mesma trajetória de 6 células $[0, 4, 8, 9, 13, 14]$ (*baixo, baixo, direita, baixo, direita, direita*), deixando as células congeladas $1, 2, 3, 6, 10$ completamente sem visitas.

<!--en:76e8cf7b-->
::: {.slide title="O Contêiner de Política Diferenciável" only="pytorch"}

<!--en:360bda5c-->
[Regressão Softmax sobre Preferências Estado-Ação]{.kicker}

<!--en:1a87b3e6-->
`Policy` encapsula um modelo de pontuações neural ou tabular com um otimizador Adam e calcula $\log \pi_\theta(a \mid s)$ via `log_softmax`:

<!--en:b9e2573c-->
- **Especialização tabular (`Policy.tabular`):** usa uma tabela de embeddings $16 \times 4$ de preferências $\theta_{s,a}$ inicializada em zero, de modo que $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ começa uniforme em $1/4$.

<!--en:4794fdbe-->
::: {.slide title="O Contêiner de Política Diferenciável" only="jax"}

<!--en:360bda5c-2-->
[Regressão Softmax sobre Preferências Estado-Ação]{.kicker}

<!--en:1a87b3e6-2-->
`Policy` encapsula um modelo de pontuações neural ou tabular com um otimizador Adam e calcula $\log \pi_\theta(a \mid s)$ via `log_softmax`:

<!--en:b9e2573c-2-->
- **Especialização tabular (`Policy.tabular`):** usa uma tabela de embeddings $16 \times 4$ de preferências $\theta_{s,a}$ inicializada em zero, de modo que $\pi_\theta(a \mid s) = \exp(\theta_{s,a}) / \sum_{a'} \exp(\theta_{s,a'})$ começa uniforme em $1/4$.

<!--en:06b636c4-->
::: {.slide title="Passo de Subida na Log-Verossimilhança Ponderada"}

<!--en:cbdfc1b3-->
[A Primitiva Compartilhada de Otimização de Política]{.kicker}

<!--en:628ece46-->
Tanto a clonagem de comportamento quanto os métodos de gradiente de política (§{sec_policygradient}–§{sec_deeprl}) chamam `policy_step` para dar um passo de subida em $\frac{1}{n}\sum_{i=1}^n w_i \log \pi_\theta(a_i \mid s_i)$:

<!--en:2ef2cb89-->
- **Pesos unitários na clonagem:** a clonagem de comportamento passa $w_i = 1$ para todo par demonstrado, minimizando a perda padrão de entropia cruzada multiclasse.

<!--en:d99fd3c9-->
::: {.slide title="Ajustando o Clone até uma Taxa Fixa de Discordância"}

<!--en:75dd128a-->
[Controlando o Erro de Classificação no Conjunto de Treinamento]{.kicker}

<!--en:963d33d3-->
Para modelar classificadores imperfeitos do mundo real (capacidade limitada, ambiguidade de características ou rótulos humanos ruidosos), `clone` para assim que a discordância média de treinamento cai abaixo de $\varepsilon = 0.20$:

<!--en:77dca41a-->
- **Linhas demonstradas vs. não demonstradas:** quatorze passos do Adam levam cada célula demonstrada (como $s = 9$) a $\pi_{\textrm{bc}}(a^* \mid s) = 0.818$ ($\varepsilon = 0.182$), enquanto a célula não demonstrada $s = 10$ recebe gradiente zero e permanece uniforme ($0.250$, discordando de $\pi^*$ em $3/4$ das vezes).

<!--en:28e0cd74-->
::: {.slide title="Propagação Exata de Visitação de Estados"}

<!--en:ac0cee2b-->
[Avaliando Políticas sem Ruído de Amostragem]{.kicker}

<!--en:f13559ca-->
- **Probabilidade exata de acerto em 100 passos:** tornar absorventes em $P_\pi$ os buracos terminais e o objetivo garante que $d_{100}^\pi(\textrm{goal})$ seja exatamente igual à taxa de acerto em 100 passos.

<!--en:427a392f-->
::: {.slide title="Implantação Gulosa vs. por Amostragem do Clone"}

<!--en:31ed7e26-->
[Medindo o Sucesso na Implantação]{.kicker}

<!--en:74721f19-->
Implantar o clone ajustado de forma gulosa ($\mathrm{argmax}_a \pi_{\textrm{bc}}(a \mid s)$) ou por amostragem ($a_t \sim \pi_{\textrm{bc}}(\cdot \mid s)$, como modelos de linguagem amostram tokens) revela uma queda de $34$ pontos percentuais:

<!--en:cf2ae308-->
- **Por que a implantação gulosa acerta $100\%$:** em todas as células do caminho de 6 movimentos, a ação do especialista tem a maior probabilidade ($0.818 > 0.061$), de modo que `argmax` permanece no tubo para sempre.

<!--en:3c8ae140-->
- **Por que a implantação por amostragem cai para $66.0\%$:** uma ação errada ($\varepsilon = 0.182$ por passo) só é fatal ao lado dos buracos 5 e 12; nos demais pontos ela bate na parede, volta ao caminho ou sai para as células 1 e 10, cujas linhas são uniformes em $1/4$.

<!--en:f3ee12e5-->
::: {.slide title="Diagnosticando a Mudança de Distribuição Induzida pela Política"}

<!--en:efb18f6b-->
[Por Que Mais Dados do Especialista Não Ajudam]{.kicker}

<!--en:6a6e8950-->
Comparar a taxa de discordância do clone $1 - \pi_{\textrm{bc}}(\pi^*(s) \mid s)$ em três distribuições de estados comprova que a falha decorre de **mudança de distribuição**, e não de sobreajuste:

<!--en:24ccee18-->
- **Zero lacuna de generalização em $d^{\pi^*}$:** o clone erra $18.2\%$ nos seus 18 pares de treinamento e $18.2\%$ em 100 novos episódios do especialista; por isso, clonar 1, 10 ou 100 episódios do especialista produz exatamente a mesma tabela de $66.0\%$.

<!--en:cd800605-->
- **Erro maior em $d^{\pi_{\textrm{bc}}}$:** ponderado pela própria ocupação de estados do clone, seu erro salta para **$21.6\%$**, pois seus próprios deslizes o levam a células não visitadas onde sua taxa de erro é de $75\%$.

<!--en:d5c52488-->
::: {.slide title="Mudança de Distribuição vs. Falta de Cobertura do Especialista"}

<!--en:49105e94-->
[Duas Deficiências Distintas de Dados]{.kicker}

<!--en:5a76f01c-->
No gelo *escorregadio*, o próprio especialista desliza para diferentes células entre episódios, permitindo contrastar a falta de cobertura em amostras finitas com a mudança de distribuição:

<!--en:a70a6879-->
- **A falta de cobertura desaparece com $n$:** no gelo escorregadio, $1$ episódio do especialista perde células críticas em $32.0\%$ das vezes, $3$ episódios falham em $1.5\%$ das vezes e $10$ episódios cobrem completamente os estados alcançáveis pelo especialista ($0.0\%$ de falhas).

<!--en:6dbbf56d-->
- **A mudança de distribuição persiste para todo $n$:** mesmo com dados infinitos do especialista ($n \to \infty$), estados fora do suporte do especialista ($d^{\pi^*}(s) = 0$) jamais recebem rótulos.

<!--en:a36a2b43-->
::: {.slide title="O Teorema do Erro Cumulativo"}

<!--en:4d30d636-->
[Escalonamento Quadrático vs. Linear com o Horizonte]{.kicker}

<!--en:a3cd7cc3-->
- **$O(\varepsilon T^2)$ sob clonagem de comportamento:** o primeiro erro no passo $t$ compromete até todos os $T - t + 1$ passos restantes.

<!--en:4e8282e0-->
- **$O(u\varepsilon T)$ por soma telescópica híbrida:** híbridas consecutivas $\pi_{k-1}, \pi_k$ diferem apenas no passo $k$ sobre $d_k^{\hat{\pi}}$, perdendo no máximo $u\varepsilon$ por passo.

<!--en:cd2d5070-->
::: {.slide title="Crescimento Quadrático vs. Linear do Erro em uma Cadeia de 64 Passos"}

<!--en:5e8f4a2f-->
[Visualizando a Penalidade do Horizonte]{.kicker}

<!--en:92fecc07-->
Em uma cadeia de $T$ passos (o especialista ganha $1$ por passo, os imitadores erram com $\varepsilon = 0.01$), a clonagem se afasta drasticamente da recuperação ($u = 1$):

<!--en:4757eb80-->
- **Imitador clonado:** ganha a recompensa do passo $t$ com probabilidade $(1-\varepsilon)^t$, perdendo **$17.03$** recompensas em $T = 64$ (acompanhando $\varepsilon T(T+1)/2 = 20.80$).

<!--en:92243490-->
- **Imitador com recuperação:** retorna ao caminho após penalidade de 1 passo ($u = 1$), perdendo exatamente $\varepsilon T = \mathbf{0.64}$ recompensa — uma **redução de $27\times$**.

<!--en:3b9b41e8-->
::: {.slide title="Por Onde o Clone Desvia no FrozenLake Calmo"}

<!--en:c28ab8f7-->
[Mapa de Visitação de Estados]{.kicker}

<!--en:a036ea11-->
Rastrear as probabilidades de visitação de estados do clone implantado nas 16 células mostra exatamente por onde ele escapa do tubo de 6 movimentos do especialista:

<!--en:73de3916-->
- **Três saídas fora da rota (setas tracejadas):** o clone deixa o caminho azul do especialista em **$17.2\%$** dos episódios — movendo-se para a direita da célula 0 para a célula 1, ou para cima/direita das células 9 e 14 para a célula 10.

<!--en:0b819fe4-->
- **Deriva sem rótulos:** uma vez na célula 1 ou 10, o clone age uniformemente ao acaso ($1/4$ por direção), vagando com frequência para os buracos 5, 7 e 11.

<!--en:e68e0353-->
::: {.slide title="Decompondo a Queda de 34 Pontos no Desempenho do Clone"}

<!--en:ccc6dce7-->
[Erro de Ajuste na Rota vs. Mudança de Distribuição Fora da Rota]{.kicker}

<!--en:8e9c777e-->
Tornar absorventes as células fora da rota particiona a perda de $34.0$ pontos do clone ($1.000 \to 0.660$) entre erros na própria rota e mudança de distribuição fora dela:

<!--en:7f04a97f-->
- **Quedas em buracos a partir da rota ($23.6$ pontos):** nos $82.8\%$ dos episódios que nunca deixam o caminho, o clone alcança o objetivo em $71.5\%$ das vezes ($0.828 \times 0.285 = 0.236$ perdidos para os buracos adjacentes 5 e 12).

<!--en:dbde9acd-->
- **Falhas fora da rota ($10.4$ pontos):** nos $17.2\%$ dos episódios que saem do caminho, apenas $39.4\%$ se recuperam ($0.172 \times 0.606 = 0.104$ perdidos); rotular todas as células fora da rota com o mesmo erro de $18.2\%$ eleva o acerto total de **$0.660$ para $0.735$**.

<!--en:4cf2d70b-->
::: {.slide title="DAgger: Agregação de Conjuntos de Dados"}

<!--en:26b4af2b-->
[Coletando Estados do Aprendiz e Rótulos do Especialista]{.kicker}

<!--en:f910b1f9-->
- **Rerrotulagem interativa (Ross et al., 2011):** execute em rollout o aprendiz atual $\hat{\pi}_k$ e consulte o especialista $\pi^*$ nos estados que o aprendiz efetivamente visita.

<!--en:be67064f-->
- **Agregando todas as rodadas:** anexe os pares rerrotulados em $\mathcal{D}_k = \mathcal{D}_{k-1} \cup \mathcal{D}_{\textrm{new}}$ e reajuste $\hat{\pi}_{k+1}$ para que estados anteriores nunca sejam esquecidos.

<!--en:d985e8e8-->
::: {.slide title="Quatro Rodadas do DAgger Recuperam a Perda Fora da Rota"}

<!--en:fbcd4abc-->
[Convergência Empírica até o Teto de Cobertura Completa]{.kicker}

<!--en:2def91f0-->
Executar 4 rodadas do DAgger (10 episódios do aprendiz por rodada em 10 sementes) fecha a lacuna de mudança de distribuição de $0.660$ até o teto de cobertura completa de $0.735$:

<!--en:90efa0ec-->
- **Por que o DAgger atinge $0.735$ e para ali:** assim que o aprendiz visita e recebe rótulos do especialista nas células 1, 2, 3, 6 e 10, todo estado alcançável passa a ter $\varepsilon = 0.182$; a diferença restante ($0.735$ vs. $1.000$) é o próprio erro por passo $\varepsilon$ do classificador.

<!--en:a02cd973-->
::: {.slide title="Ajuste Fino Supervisionado e Destilação On-Policy"}

<!--en:ef2970b1-->
[Aprendizado por Imitação em Grandes Modelos de Linguagem]{.kicker}

<!--en:b8f3919f-->
No MDP em nível de token da §{sec_mdp}, etapas padrão de pós-treinamento de grandes modelos de linguagem correspondem diretamente à clonagem de comportamento e ao DAgger:

<!--en:caa2f926-->
| Conceito de aprendizado por imitação | Contraparte no pós-treinamento de modelos de linguagem |

<!--en:450f4710-->
| **Estado $s_t$ e ação $a_t$** | Prompt mais prefixo gerado $(x, y_{<t})$ e próximo token $y_t$ |

<!--en:44572b2c-->
| **Clonagem de comportamento em $\mathcal{D}^*$** | **Ajuste fino supervisionado (SFT):** entropia cruzada em respostas selecionadas de especialistas |

<!--en:ec50c1a1-->
| **Mudança de distribuição na implantação** | Viés de exposição autorregressivo conforme o modelo condiciona-se aos próprios tokens amostrados |

<!--en:59ef564c-->
| **Custo de recuperação $u$ vs. horizonte $T$** | $u$ é pequeno para um sinônimo estilístico, mas $u \approx T - t$ para um erro de sinal aritmético no início |

<!--en:971925b9-->
| **DAgger com especialista interativo** | **Destilação on-policy:** o aluno gera prefixos $y_{<t} \sim \pi_\theta$ e o professor rotula $\pi^*(\cdot \mid x, y_{<t})$ |

<!--en:2c49e808-->
::: {.slide title="Teste de Conceitos: Aprendizado por Imitação e DAgger"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:7a1a4355-->
Teste seu entendimento sobre mudança de distribuição, erro cumulativo e DAgger:

<!--en:2ca377af-->
1. **Escalonamento de dados:** no FrozenLake calmo, por que ampliar o conjunto de dados de clonagem de comportamento de $3$ episódios do especialista para $1{,}000$ episódios deixa a taxa de acerto do clone por amostragem completamente inalterada em $0.660$?

<!--en:5eb90420-->
2. **Limite quadrático vs. linear:** sob qual condição da tarefa a parte (ii) da proposição do erro cumulativo ($u\,\varepsilon\,T$) volta a colapsar na taxa quadrática $O(\varepsilon\,T^2)$, mesmo quando $\varepsilon$ é pequeno em $d_t^{\hat{\pi}}$?

<!--en:1bf2b8bd-->
3. **Fechando a lacuna restante:** após 4 rodadas do DAgger no FrozenLake calmo, a taxa de acerto do aprendiz satura em $0.735$. O que precisa mudar para elevar sua taxa de acerto de $0.735$ rumo a $1.000$?

<!--en:557b98b6-->
**Respostas:**

<!--en:6235286f-->
1. No gelo calmo determinístico, o especialista segue exatamente o mesmo caminho de 6 células em todos os episódios; adicionar $1{,}000$ episódios apenas repete esses 6 pares sem nunca rotular as células fora da rota $1, 2, 3, 6, 10$.

<!--en:4a68f0ae-->
2. Quando um único erro é fatal ou irrecuperável (como cair em um buraco), o custo de recuperação em um passo $u$ iguala o horizonte restante $\approx T - t$, tornando $u\,\varepsilon\,T = \Theta(\varepsilon\,T^2)$.

<!--en:325b514d-->
3. É preciso reduzir o erro de ajuste por passo $\varepsilon$ do classificador abaixo de $0.182$ (p. ex., treinando por mais passos ou implantando de forma gulosa); o DAgger elimina apenas a mudança de distribuição, não o erro base de classificação $\varepsilon$.

<!--en:0e99ede7-->
::: {.slide title="Resumo: Métodos de Aprendizado por Imitação"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:0d3fd178-->
| Método / regime | Distribuição de treinamento | Perda de retorno esperado e propriedades centrais |

<!--en:c1c97352-->
| **Clonagem de comportamento (BC)** | Estados do especialista $s \sim d_t^{\pi^*}$ | $\leq \varepsilon T(T+1)/2 = O(\varepsilon T^2)$; dispensa interação com o ambiente e recompensa |

<!--en:e889f802-->
| **Implantação gulosa de BC** | Estados do especialista $s \sim d_t^{\pi^*}$ | Acerta em tarefas determinísticas se $\mathrm{argmax}_a \hat{\pi}(a \mid s) = \pi^*(s)$ na rota |

<!--en:6cf19062-->
| **DAgger** | Estados agregados do aprendiz $s \sim d_t^{\hat{\pi}_k}$ | $\leq u\,\varepsilon\,T = O(u\varepsilon T)$ em tarefas recuperáveis; exige especialista interativo sob consulta |

<!--en:a6815f37-->
| **SFT em modelos de linguagem** | Prefixos selecionados de humanos/professores | Sofre viés de exposição em cadeias longas de raciocínio conforme erros deslocam o contexto |

<!--en:ce713421-->
| **Destilação on-policy** | Prefixos do aluno rerrotulados pelo professor | Implementa o DAgger em LLMs usando os logits do professor $\pi^*(\cdot \mid x, y_{<t})$ |

<!--en:4da0c222-->
**A seguir (Controle Ótimo na §{sec_optimal_control} e Gradiente de Política na §{sec_policygradient}):** quando não há especialista disponível para imitar, ou diferenciamos diretamente através da física contínua conhecida $\mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)$ via LQR, iLQR e MPC (§{sec_optimal_control}), ou otimizamos uma política parametrizada $\pi_\theta(a \mid s)$ a partir de recompensas escalares amostradas via gradiente de política da função escore (§{sec_policygradient}).
