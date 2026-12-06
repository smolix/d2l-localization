<!--en:a7888498-->
# Processos de Decisão de Markov

<!--en:27dedb7f-->
Imagine um robô atravessando um lago congelado, um programa jogando um jogo de tabuleiro ou um modelo de linguagem escrevendo uma resposta um token por vez. Cada escolha altera o que acontece a seguir: o robô desliza para outra célula, o jogo chega a uma nova posição, a resposta toma outro rumo. A recompensa pode vir somente ao final, e um mesmo comando pode ter vários desfechos possíveis. Antes de perguntar como agir bem, precisamos de uma forma precisa de descrever um problema desse tipo: o que o tomador de decisão sabe em cada passo, o que pode fazer, o que se sucede e o que pretende alcançar.

<!--en:605bae1d-->
Bellman deu forma a essa descrição em um artigo de 1957 sobre processos de decisão markovianos :cite:`BellmanMDP`. Sua ideia foi concentrar tudo sobre o passado que importa para o futuro dentro de um *estado*, de modo que as consequências de uma ação dependam unicamente do estado em que ela é tomada. Essa única suposição torna o problema tratável: assim que o futuro passa a depender apenas do estado presente, um único número por estado basta para expressar quão bom é estar ali. O modelo resultante, o *processo de decisão de Markov* (MDP), tornou-se uma ferramenta padrão de pesquisa operacional :cite:`Puterman.1994`. Todos os métodos deste capítulo e do próximo operam sobre ele, da programação dinâmica ao treinamento de modelos de linguagem guiado por recompensas.

<!--en:14dcc2bc-->
Trabalhamos em um lago congelado de dezesseis células, pequeno o bastante para que cada quantidade possa ser conferida à mão. Ainda assim, ele possui justamente o ingrediente que torna difícil agir ao longo do tempo: no gelo escorregadio, o agente frequentemente desliza para um lugar diferente daquele para onde pretendia ir. Lemos a tabela de transições do lago a partir de um simulador e damos nome às suas partes; em seguida, definimos o retorno maximizado pelo agente e o desconto que o mantém finito. Perguntamos o que um estado precisa conter e examinamos um bônus que parece útil, mas acaba pagando o agente para andar em círculos. Um segundo exemplo, ainda menor, encerra a seção: um modelo de linguagem respondendo a questões de aritmética avaliadas por um verificador.

<!--en:5af97cd0-->
O capítulo utiliza os símbolos da :numref:`tab_rl_notation`. Os desta seção são definidos logo abaixo; os demais pertencem às seções seguintes, que definem cada um em sua primeira ocorrência.

<!--en:cbdc8075-->
:Símbolos dos capítulos de aprendizado por reforço. As linhas a partir de $V^\pi$ pertencem às seções posteriores, e as linhas a partir de $\lambda$ pertencem ao :numref:`chap_deep_rl`. A taxa de exploração $\epsilon$ e a discordância por passo $\varepsilon$ são símbolos distintos, assim como uma resposta $y$ e um alvo de valor $y_t$. Um $\mu$ com subscrito ou argumento diferente de 0 indica uma média (de um braço ou de uma gaussiana).

<!--en:b85a0299-->
| Símbolo | Significado | Introduzido em |

<!--en:0307601f-->
| $\mathcal{S}$, $\mathcal{A}$ | conjuntos de estados e de ações | :numref:`sec_mdp` |

<!--en:079160cc-->
| $s_t$, $a_t$, $r_t$ | estado, ação e recompensa no passo $t$ | :numref:`sec_mdp` |

<!--en:a40610e8-->
| $P(s' \mid s, a)$ | kernel de transição: probabilidade de alcançar $s'$ a partir de $s$ sob a ação $a$ | :numref:`sec_mdp` |

<!--en:d156a5bb-->
| $r(s, a)$ | recompensa esperada da ação $a$ no estado $s$ | :numref:`sec_mdp` |

<!--en:5213c7cd-->
| $\mu_0$ | distribuição do estado inicial (para modelos de linguagem, a distribuição de prompts) | :numref:`sec_mdp` |

<!--en:43c1aabd-->
| $\tau$ | trajetória $(s_0, a_0, r_0, s_1, \ldots)$ | :numref:`sec_mdp` |

<!--en:231f46fa-->
| $\gamma$ | fator de desconto | :numref:`sec_mdp` |

<!--en:8ceb56e8-->
| $R(\tau)$ | retorno de uma trajetória, $\sum_t \gamma^t r_t$ | :numref:`sec_mdp` |

<!--en:bb29ec48-->
| $T$ | número de passos de um episódio, ou limite de tempo | :numref:`sec_mdp` |

<!--en:8a813b15-->
| $\pi(a \mid s)$, $\pi(s)$ | política: probabilidade da ação $a$ no estado $s$; ação de uma política determinística | :numref:`sec_mdp`, :numref:`sec_valueiter` |

<!--en:225a85fc-->
| $\ell(s)$ | distância de Manhattan da célula $s$ até o objetivo | :numref:`sec_mdp` |

<!--en:e3d7dd82-->
| $\Phi(s)$ | potencial de um bônus de moldagem de recompensa | :numref:`sec_mdp` |

<!--en:87877971-->
| $x$, $y$, $r(x, y)$ | prompt, resposta e pontuação atribuída pelo verificador à resposta | :numref:`sec_mdp` |

<!--en:5a674f8a-->
| $y_t$ | alvo de uma atualização de valor: estimativa do retorno a partir do passo $t$ | :numref:`sec_mdp`, :numref:`sec_deeprl` |

<!--en:91a41a6a-->
| $V^\pi$, $Q^\pi$ | retorno esperado sob $\pi$ a partir de um estado e de um par estado–ação | :numref:`sec_valueiter` |

<!--en:e6ded195-->
| $V^*$, $Q^*$ | os mesmos valores sob uma política ótima | :numref:`sec_valueiter` |

<!--en:8c11aace-->
| $\mathcal{T}$ | operador de Bellman: um passo de antevisão aplicado a um vetor de valores | :numref:`sec_valueiter` |

<!--en:fa206ca0-->
| $\delta$, $\delta_t$ | erro de diferença temporal de uma transição e da transição no passo $t$ | :numref:`sec_qlearning` |

<!--en:82c31a67-->
| $\alpha$ | tamanho de passo das atualizações por diferença temporal | :numref:`sec_qlearning` |

<!--en:4c029b2c-->
| $\epsilon$ | taxa de exploração da seleção de ações $\epsilon$-gulosa | :numref:`sec_qlearning` |

<!--en:e11f752d-->
| $\pi_e$ | política de comportamento, que escolhe as ações enquanto um método aprende | :numref:`sec_qlearning` |

<!--en:3927874f-->
| $\kappa$ | peso do bônus de incerteza | :numref:`sec_exploration` |

<!--en:584b347b-->
| $K$ | número de respostas amostradas por prompt | :numref:`sec_exploration` |

<!--en:e1b8ce27-->
| $\pi_\theta$, $\theta$ | política com parâmetros $\theta$ | :numref:`sec_mdp` (tabela de preferências do verificador), :numref:`sec_imitation` |

<!--en:3f8ff7e5-->
| $d^\pi_t$, $d^\pi_\gamma$ | distribuição de $s_t$ sob $\pi$; sua média descontada ao longo de $t$ | :numref:`sec_imitation`, :numref:`sec_policygradient` |

<!--en:eea187c1-->
| $\varepsilon$ | probabilidade por passo de uma política clonada discordar do especialista | :numref:`sec_imitation` |

<!--en:b347be6c-->
| $\mathbf{x}_t$, $\mathbf{u}_t$, $\mathbf{A}$, $\mathbf{B}$, $\mathbf{Q}$, $\mathbf{R}$ | estado e controle contínuos; matrizes de dinâmica linear e custo quadrático | :numref:`sec_optimal_control` |

<!--en:397f59fe-->
| $\mathbf{P}_t$, $\mathbf{K}_t$ | matriz de custo restante de Riccati e matriz de ganho linear por realimentação de estado | :numref:`sec_optimal_control` |

<!--en:7cc70e5c-->
| $J(\theta)$ | retorno esperado de $\pi_\theta$ | :numref:`sec_policygradient` |

<!--en:8f564ab1-->
| $\eta$ | tamanho de passo de uma atualização da política | :numref:`sec_policygradient` |

<!--en:d11059f4-->
| $\hat{G}_t$ | recompensa restante: soma descontada das recompensas do passo $t$ em diante | :numref:`sec_baselines` |

<!--en:1276adcb-->
| $b$ | baseline subtraído de um retorno | :numref:`sec_baselines` |

<!--en:ac46b7c5-->
| $\eta_V$ | tamanho de passo da atualização de um baseline de valor | :numref:`sec_baselines` |

<!--en:7fb3e3d5-->
| $A^\pi$ | vantagem $Q^\pi - V^\pi$ | :numref:`sec_baselines` |

<!--en:f7956911-->
| $\lambda$ | peso do retorno-$\lambda$ | :numref:`sec_actorcritic` |

<!--en:e9240bb3-->
| $w$, $w^-$ | parâmetros de uma rede de valor e de sua cópia congelada ou com média de Polyak | :numref:`sec_actorcritic`, :numref:`sec_dqn` |

<!--en:84e64aef-->
| $n$ | profundidade de um alvo de $n$ passos, ou de um plano | :numref:`sec_actorcritic`, :numref:`sec_model_based` |

<!--en:34d191f4-->
| $\rho_t$ | razão de importância $\pi_\theta(a_t \mid s_t) / \pi_{\theta_{\textrm{old}}}(a_t \mid s_t)$ no passo $t$ | :numref:`sec_ppo` |

<!--en:89798223-->
| $\epsilon_{\textrm{clip}}$ | semilargura da faixa de corte da razão | :numref:`sec_ppo` |

<!--en:6f8a7324-->
| $\Delta_{\textrm{KL}}$ | orçamento de divergência KL por atualização | :numref:`sec_ppo` |

<!--en:9f5ed2c0-->
| $\pi_{\textrm{ref}}$, $\beta$ | política de referência; peso da penalidade KL e temperatura do ator-crítico suave | :numref:`sec_regularized`, :numref:`sec_sac` |

<!--en:30678428-->
| $\hat{r}$ | recompensa ajustada | :numref:`sec_regularized`, :numref:`sec_model_based` |

<!--en:a997f39f-->
| $\nu$ | taxa de Polyak de uma rede-alvo | :numref:`sec_sac` |

<!--en:0ede9852-->
| $\hat{f}_\phi$ | modelo aprendido de transição | :numref:`sec_model_based` |

<!--en:91e0cf09-->
## O Modelo

<!--en:64dba2ad-->
A :numref:`fig_rl_gridworld` mostra o lago: o ambiente FrozenLake da suíte Gymnasium :cite:`Towers.Kwiatkowski.Terry.ea.2024`, compartilhado por todas as seções tabulares deste capítulo. O agente começa na célula superior esquerda e tenta alcançar o objetivo no canto inferior direito, que paga recompensa igual a um. Quatro células são buracos, e entrar em um buraco ou no objetivo encerra a tentativa. No gelo *escorregadio*, um comando move o agente na direção pretendida com probabilidade $1/3$ e em cada uma das duas direções perpendiculares com probabilidade $1/3$. Um movimento para fora da borda da grade mantém o agente onde está.

<!--en:dddc666a-->
![O lago. (a) S marca o início, G o objetivo, e as células cinzas marcadas com H são buracos; cada célula traz seu índice de estado. No gelo calmo, o menor caminho exige seis movimentos. (b) Um comando no gelo escorregadio: a partir do estado $s = 9$, a ação *baixo* leva às células 13, 8 ou 10 com probabilidade $1/3$ cada. O movimento pretendido é apenas um entre três desfechos igualmente prováveis, e as probabilidades somam um.](../img/mdl-rl-gridworld.svg)

<!--en:afd6c398-->
Considere o agente na célula 9, a três movimentos do objetivo. Três de seus quatro comandos podem fazê-lo escorregar para o buraco da célula 5, uma vez em três cada um. Apenas *baixo* não corre esse risco, mas *baixo* também o faz deslizar lateralmente duas vezes em três, para a célula 8 ou 10. A segurança de *baixo* compensa os passos perdidos deslizando para os lados? Para comparar comandos, precisamos saber aonde cada um pode levar, o que o agente pode fazer a partir dali e o que recebe ao final.

<!--en:c86607c2-->
### Estados, Ações e o Kernel de Transição

<!--en:de0edf06-->
O *estado* do lago é a célula onde o agente se encontra. O conjunto de estados $\mathcal{S} = \{0, 1, \ldots, 15\}$ numera as células linha por linha. As *ações* são os quatro comandos *esquerda*, *baixo*, *direita* e *cima*, codificados de 0 a 3; eles formam o conjunto $\mathcal{A}$. No gelo escorregadio, uma ação determina uma distribuição sobre os próximos estados, e o Gymnasium armazena essa distribuição em uma tabela que podemos ler diretamente:

<!--en:be322be4-->
A saída lista três desfechos, cada um na forma (probabilidade, próximo estado, recompensa, terminado). Ao comandar *baixo* na célula 9, o agente chega a 8, 13 ou 10 com probabilidade $1/3$ cada, como na :numref:`fig_rl_gridworld`. Em símbolos, essa tabela é o *kernel de transição* $P(s' \mid s, a)$, a probabilidade de alcançar o estado $s'$ a partir do estado $s$ sob a ação $a$. Para cada par $(s, a)$, os números $P(\cdot \mid s, a)$ formam uma distribuição de probabilidade, de modo que $\sum_{s' \in \mathcal{S}} P(s' \mid s, a) = 1$.

<!--en:88ada88a-->
O quarto ingrediente é a *recompensa*. O simulador paga um pelo passo que entra no objetivo e zero por qualquer outro passo, de modo que a recompensa de um passo depende da célula em que ele termina. Trabalhamos com sua média sobre a célula de destino, a *recompensa esperada* $r(s, a)$ da ação $a$ no estado $s$; o exercício :exref:`ex_mdp-expected-rewards` mostra que usar essa média não altera nenhum retorno esperado. Juntos, os quatro objetos formam o MDP:

<!--en:dd4a73a5-->
Os três primeiros descrevem o ambiente. A recompensa descreve a tarefa, sendo escolhida por quem a projeta — distinção central na seção sobre projeto de recompensas. Alguns tratamentos acrescentam a essa tupla o fator de desconto definido abaixo, ou permitem que a recompensa seja aleatória ou dependa do próximo estado. Nosso $r(s, a)$ assume então o papel de recompensa esperada, e nada neste capítulo perde generalidade com essa forma mais enxuta.

<!--en:c44b9194-->
## Retorno, Desconto e Horizonte

<!--en:236a4f98-->
O agente começa em um estado $s_0$ sorteado de uma *distribuição de estado inicial* $\mu_0$, que no lago concentra toda a massa na célula 0. Em cada passo $t$, o agente está no estado $s_t$, toma a ação $a_t$, recebe a recompensa $r_t$ e passa a um próximo estado $s_{t+1} \sim P(\cdot \mid s_t, a_t)$. A sequência dessas quantidades forma uma *trajetória*,

<!--en:82c4e386-->
A recompensa $r_t$ em uma trajetória é o valor realizado pago pelo simulador; a recompensa esperada $r(s_t, a_t)$ é sua média dados $s_t$ e $a_t$.

<!--en:0ceb0d36-->
Uma regra para escolher ações chama-se *política*; escrevemos $\pi(a \mid s)$ para a probabilidade de ela escolher a ação $a$ no estado $s$. A mais simples escolhe cada um dos quatro comandos com probabilidade $1/4$, independentemente do estado. Executamo-la uma vez a partir da célula 0 e imprimimos cada passo:

<!--en:13c36f33-->
O registro mostra o kernel em funcionamento. Em $t=0$, o agente comanda *direita* e permanece na célula 0, pois o gelo o fez deslizar contra a parede superior. Em $t=2$, comanda *esquerda* e escorrega para *baixo*, indo à célula 4. Em $t=8$, comanda *direita* a partir da célula 10 e entra no buraco da célula 11, encerrando a tentativa com `terminated=True`. Como nenhum passo entrou no objetivo, todas as recompensas são zero. Para pontuar uma trajetória que efetivamente chega ao objetivo, precisamos antes decidir quanto vale uma recompensa tardia.

<!--en:89cd0f49-->
### Desconto e o Horizonte Efetivo

<!--en:1e7e4a89-->
Por que não simplesmente somar as recompensas? Uma trajetória pode ser infinitamente longa. A política que comanda sempre *cima* jamais sai da linha superior do lago: *cima* bate na parede, e seus dois escorregões movem-se ao longo da própria linha. Com uma recompensa positiva a cada passo, a soma ao longo de uma trajetória assim cresceria sem limite. Além disso, uma recompensa agora costuma valer mais do que a mesma recompensa mais tarde. Ambas as razões levam a um *fator de desconto* $0 \leq \gamma < 1$, que pondera a recompensa do passo $t$ por $\gamma^t$. O *retorno* de uma trajetória é a soma descontada

<!--en:db6a06ea-->
Com $\gamma = 0.95$, uma recompensa a um passo de distância vale $0.95$, e uma recompensa vinte passos adiante vale cerca de $0.36$. O objetivo é agir de modo que o retorno seja o maior possível em média, considerando os sorteios do kernel, do estado inicial e das próprias escolhas do agente. Maximizamos esse *retorno esperado* porque ele representa o que muitas tentativas independentes acumulam em média. Para um MDP finito com $\gamma < 1$, o problema tem solução bem definida :cite:`Puterman.1994`: existe uma única política que é ótima simultaneamente a partir de todos os estados iniciais, e ela pode ser escolhida determinística e estacionária no tempo — um comando por célula. Assim, a melhor política não depende de onde o agente começa, e concentrar a distribuição inicial em uma única célula não perde nada.

<!--en:bbce0b99-->
O desconto também controla quão longe no futuro o agente enxerga. Se toda recompensa satisfaz $|r_t| \leq r_{\max}$, o desconto mantém o retorno finito e delimita a parcela situada além do passo $k$:

<!--en:1fc8faae-->
A primeira desigualdade garante que o objetivo é finito. A segunda mostra que recompensas além do passo $k$ podem alterar o retorno em no máximo uma fração $\gamma^k$ de sua maior magnitude possível. Isso sugere medir o alcance do desconto em passos por meio do *horizonte efetivo* $1/(1-\gamma)$. Para $\gamma$ próximo de um, $\gamma^{1/(1-\gamma)} \approx e^{-1}$, de modo que os pesos caem por um fator de cerca de $e$ a cada horizonte. Em um fluxo constante de recompensas, 95% do peso descontado concentra-se dentro de $\log(0.05)/\log(\gamma)$ passos, cerca de três horizontes. A tabela abaixo lista ambas as contagens de passos para quatro fatores de desconto, junto com o peso $\gamma^5$ recebido pela recompensa do objetivo ao final do menor caminho de seis movimentos no gelo calmo:

<!--en:7846e600-->
Em $\gamma = 0.95$ — desconto usado ao longo de todo este capítulo — o horizonte é de 20 passos, 95% do peso está dentro de 59 passos e um objetivo alcançado em seis movimentos vale $\gamma^5 \approx 0.774$. Em $\gamma = 0.5$, o mesmo objetivo vale cerca de $0.03$. A :numref:`fig_rl_return_discount` ilustra essas quantidades. O desconto faz parte da definição da tarefa, escolhido por quem a projeta: um $\gamma$ pequeno torna o agente míope, mas o exercício :exref:`ex_mdp-planning-discount` mostra que ele pode tornar mais confiável o planejamento com um modelo impreciso.

<!--en:cf703a0f-->
![O desconto define um horizonte efetivo. (a) O peso $\gamma^t$ de uma recompensa situada $t$ passos à frente cai abaixo de $0.05$ em $t = 5$ para $\gamma = 0.5$, em $t = 29$ para $\gamma = 0.9$, em $t = 59$ para $\gamma = 0.95$ e somente em $t = 299$ para $\gamma = 0.99$. (b) O horizonte $1/(1-\gamma)$ em eixo logarítmico: dois passos em $\gamma = 0.5$, vinte em $\gamma = 0.95$ e cem em $\gamma = 0.99$.](../img/mdl-rl-return-discount.svg)

<!--en:649924ce-->
### O Modelo como Arrays

<!--en:a2a719fd-->
A programação dinâmica consulta repetidamente o kernel, a recompensa e o desconto, e todas as seções tabulares seguintes conferem seus aprendizes contra esses cálculos exatos. O dicionário de tuplas exposto pelo Gymnasium é pouco prático para isso: queremos $P$ como um único array indexado por $(s, a, s')$ e $r$ como um único array indexado por $(s, a)$, de modo que calcular médias sobre o próximo estado se reduza a um produto matricial. `TabularMDP` armazena os três objetos. Seu método `from_gym` constrói os arrays a partir da tabela do simulador: soma os desfechos que levam ao mesmo próximo estado e tira a média da recompensa sobre os desfechos, fornecendo a recompensa esperada $r(s, a)$. Salvamos a classe na biblioteca `d2l`, pois todas as seções tabulares do capítulo a utilizam:

<!--en:a2a7d7f0-->
Construímos o modelo do lago com $\gamma = 0.95$ e imprimimos a linha referente ao comando lido do simulador acima:

<!--en:2f35ef82-->
A lista de tuplas tornou-se uma linha densa de dezesseis números: $1/3$ nas colunas 8, 10 e 13, e zero nas demais. Duas verificações, uma para cada array, confirmam a construção: toda linha de $P$ deve somar um, e a recompensa só pode ser não nula onde é possível entrar no objetivo:

<!--en:25a97a23-->
Toda linha de $P$ soma um. O array de recompensas vale zero exceto na célula 14, a única célula congelada vizinha ao objetivo. Ali, *baixo*, *direita* e *cima* alcançam o objetivo com probabilidade $1/3$ cada e têm, portanto, recompensa esperada $1/3$, enquanto nenhum dos três desfechos de *esquerda* chega ao objetivo. O lago só paga recompensa no passo que efetivamente entra no objetivo.

<!--en:cbbae1ed-->
### Episódios, Terminação e Truncamento

<!--en:6adc01af-->
Um estado que encerra o processo é chamado de *terminal*; no lago, os buracos e o objetivo são terminais. Uma trajetória do início até um estado terminal constitui um *episódio*. O simulador interrompe o episódio ali e precisa ser reiniciado. A tabela do Gymnasium — e, por conseguinte, `TabularMDP` — representa cada estado terminal como um estado absorvente cujas ações levam de volta a ele mesmo com recompensa zero, preservando toda linha de $P$ como uma distribuição de probabilidade. As duas descrições produzem exatamente os mesmos retornos, pois o estado absorvente não acumula mais nada.

<!--en:15606595-->
Quando todo episódio termina após um número finito de passos, não é preciso aplicar desconto para manter o retorno finito, sendo permitido usar $\gamma = 1$: o retorno reduz-se então à soma simples das recompensas de um episódio de $T$ passos. No lago nem todo episódio termina, já que a política que comanda sempre *cima* circula indefinidamente pela linha superior, mas ainda assim $\gamma = 1$ é seguro ali: as recompensas são não negativas e cada trajetória coleta no máximo um ponto. Em geral, porém, isso não é seguro. Com uma recompensa de $+0.05$ por passo, essa mesma política sempre-*cima* acumularia retorno não descontado infinito. Tarefas contínuas sem fim, como controlar o aquecimento de um edifício, utilizam por isso $\gamma < 1$. Maximizar a recompensa média por passo no longo prazo é a outra formulação comum para tais tarefas; este capítulo não a aborda.

<!--en:f3d3f4e5-->
O Gymnasium distingue duas maneiras pelas quais um episódio pode parar. `terminated=True` significa que o processo entrou em um estado terminal: nada mais pode acontecer, e o valor de continuar é zero. `truncated=True` significa apenas que a gravação foi interrompida — em geral por um limite de tempo — enquanto o agente se encontra em um estado a partir do qual o processo prosseguiria. `gym.make` impõe esse limite ao FrozenLake: após 100 passos, o episódio para com `truncated=True`, mesmo que o agente esteja sobre gelo firme de onde o objetivo ainda pode ser alcançado. A :numref:`fig_rl_termination` contrasta os dois casos. A soma das recompensas de um episódio truncado não corresponde, portanto, ao seu retorno, já que omite tudo o que ocorreria após o corte. Qualquer método que estime o valor de continuar a partir do último estado precisa tratá-los de forma diferente: após terminação o valor é zero, enquanto após truncamento ele é igual ao quanto vale o último estado — seu *valor* $V(s)$, o retorno esperado de $s$ em diante, definido com precisão na :numref:`sec_valueiter`. Todo método deste capítulo que estima o valor de continuação zera esse termo exclusivamente quando `terminated` é verdadeiro.

<!--en:4f5a818d-->
![Duas maneiras pelas quais um episódio para. (a) Terminado: o episódio entra no buraco $s_8$, um estado terminal. Nada se segue, de modo que o valor de continuar dali, $V(s_8)$, é zero, e o alvo do último passo, $y_7$ — o retorno contado a partir daquele passo — resume-se à última recompensa $r_7$. (b) Truncado: o limite de tempo de 100 passos interrompe a gravação enquanto o agente está sobre gelo firme, de onde o processo continuaria. O futuro não registrado vale $V(s_{100})$, o valor de continuar a partir do último estado gravado, que não é nulo; logo, uma estimativa do retorno a partir do último passo, $y_{99} = r_{99} + \gamma V(s_{100})$, precisa incluí-lo.](../img/mdl-rl-termination.svg)

<!--en:283218a4-->
## A Escolha do Estado

<!--en:3c45858c-->
O kernel $P(s' \mid s,a)$ condiciona apenas ao estado e à ação atuais, e a mais nada. Essa é a *propriedade de Markov*: conhecido o estado presente, o histórico anterior nada acrescenta sobre o próximo estado. É ela que mantém o modelo compacto: como o futuro depende unicamente do estado presente, quão bom é estar em um estado pode ser resumido por um único número por estado, qualquer que tenha sido o caminho até ali. No lago, essa propriedade vale por construção: o simulador amostra a próxima célula a partir da linha `P[s][a]` que lemos acima e sorteia cada escorregão de forma independente. Saber se a propriedade vale em geral depende do que escolhemos chamar de estado.

<!--en:94306244-->
### Aumento de Estado

<!--en:5c56b9e1-->
Suponha que o estado registrado $s_t$ seja a localização de um veículo e que a ação $a_t$ seja sua aceleração. A próxima localização depende também da velocidade atual, que uma única localização isolada não revela. Como a velocidade pode ser inferida de duas localizações consecutivas, a próxima localização depende das duas últimas,

<!--en:35cb0b0a-->
e a localização sozinha não é markoviana. Definir o estado como o par (localização, velocidade) resolve o problema: a dinâmica newtoniana determina a próxima localização e a próxima velocidade a partir do par atual e da aceleração aplicada. A propriedade de Markov é, portanto, uma propriedade de como representamos o estado, e não apenas do sistema físico em si.

<!--en:11e7e849-->
Essa construção chama-se *aumento de estado*: amplia-se o estado até que ele contenha tudo de que se precisa para prever o futuro. O estado aumentado pode tornar-se grande, e a informação necessária pode ser desconhecida, volumosa demais para armazenar ou impossível de observar. Um limite de tempo que faça parte da própria tarefa é um exemplo simples: com 100 passos disponíveis, o melhor comando em uma célula pode depender de quantos passos ainda restam, e incluir essa contagem no estado restaura a propriedade de Markov (exercício :exref:`ex_mdp-time-limits`).

<!--en:69345b9d-->
### Observabilidade Parcial

<!--en:999b9e52-->
O aumento de estado exige que as variáveis adicionadas sejam observáveis. Um jogador de pôquer não vê as cartas dos adversários. Quando o agente recebe uma observação $o_t$ que revela apenas parte do estado, o problema torna-se um MDP *parcialmente observável*. Uma solução exata acompanha a *crença* do agente — a distribuição a posteriori sobre o estado oculto dado tudo o que foi observado até o momento (exercício :exref:`ex_mdp-belief-states`). Na prática, agentes aproximam essa crença com memória: os primeiros agentes em jogos de Atari empilhavam os últimos quadros de vídeo, já que um único quadro mostra posições mas não velocidades, enquanto agentes atuais mantêm um estado recorrente ou aplicam atenção sobre todo o seu histórico, tal como faz um modelo de linguagem sobre seu contexto. O restante deste capítulo supõe que o agente observe diretamente um estado de Markov.

<!--en:31c60771-->
## Projeto de Recompensas

<!--en:301f3310-->
Os estados, as ações e o kernel descrevem o ambiente; a recompensa descreve a tarefa, cabendo ao projetista escolhê-la. Um otimizador maximiza exatamente a recompensa que foi escrita, inclusive qualquer discrepância entre essa fórmula e o que o projetista pretendia :cite:`Krakovna.Uesato.Mikulik.ea.2020`. O lago demonstra como isso acontece em poucas linhas de aritmética.

<!--en:0cf57a43-->
A recompensa do FrozenLake é *esparsa*: vale zero em todos os passos exceto naquele que entra no objetivo. Um agente que nunca alcançou o objetivo só viu zeros até então, de modo que é tentador ajudá-lo no caminho. Seja $\ell(s)$ a distância de Manhattan da célula $s$ até o objetivo — o número de movimentos necessários caso não houvesse buracos — e paguemos um bônus de $0.3$ a cada movimento que reduza essa distância:

<!--en:e45df25a-->
O bônus parece apontar o agente na direção do objetivo, mas pode ser coletado indefinidamente sem nunca terminar o episódio. Considere as duas células vizinhas ao objetivo na linha inferior, 13 e 14, com $\ell = 2$ e $\ell = 1$, e suponha por ora que o gelo seja calmo. Ir de 14 para 13 não rende nem custa nada, e voltar de 13 para 14 rende $0.3$. A partir da célula 14, entrar no objetivo rende $1.3$ — a recompensa mais o bônus — e encerra o episódio. Ficar indo e voltando entre 14 e 13, em vez disso, coleta $0.3$ a cada dois passos para sempre, o que em $\gamma = 0.95$ vale $0.3\gamma/(1 - \gamma^2) \approx 2.9$. O defeito está em pagar pela aproximação sem cobrar nada pelo afastamento, gerando saldo positivo ao redor de qualquer ciclo. :citet:`Randlov.Alstrom.1998` encontraram exatamente essa falha em uma bicicleta simulada que recebia recompensa por avançar rumo ao alvo e aprendeu a pedalar em círculos.

<!--en:9987b983-->
Um bônus que não possa ser acumulado ao longo de ciclos precisa cobrar, a cada afastamento, o equivalente ao que paga na volta. Bônus da forma

<!--en:63299a58-->
para alguma função $\Phi: \mathcal{S} \to \mathbb{R}$ chamada de *potencial*, possuem essa propriedade. Ao longo de um ciclo que retorna ao ponto de partida, as diferenças $\Phi(s') - \Phi(s)$ se cancelam, de modo que, a menos do efeito do desconto, um ciclo nada rende. Essa construção é chamada de *moldagem baseada em potencial* (potential-based shaping). Com $\Phi(s) = -0.3\,\ell(s)$, ela paga $0.315$ pelo movimento de 13 para 14 e cobra $0.27$ pelo retorno de 14 para 13. Oscilar para sempre a partir da célula 14 passa a render apenas $0.3$ no total, enquanto entrar no objetivo continua rendendo $1.3$: a recompensa moldada mantém o objetivo à frente do ciclo exatamente pela unidade paga pela recompensa original. A :numref:`fig_rl_potential_shaping` coloca os dois bônus lado a lado nesse ciclo. Ainda assim, tal bônus é útil: o potencial espalha o sinal do objetivo ao longo do percurso, orientando o aprendiz muito antes de sua primeira chegada ao objetivo.

<!--en:3a841128-->
![Dois bônus nas células 13 e 14 ao lado do objetivo G, no gelo calmo. Cada seta indica a recompensa moldada de seu movimento. (a) O bônus de aproximação paga $0.3$ pelo avanço rumo ao objetivo e nada pelo recuo, fazendo a oscilação infinita a partir da célula 14 valer $2.9$, mais que os $1.3$ obtidos ao entrar no objetivo. (b) O potencial $\Phi = -0.3\,\ell$ paga $0.315$ pelo avanço e cobra $0.27$ pelo recuo; oscilar passa a valer apenas $0.3$, tornando vantajoso entrar no objetivo.](../img/mdl-rl-potential-shaping.svg)

<!--en:b00a378b-->
Resta uma condição: o potencial precisa valer zero nos estados terminais. Como o simulador para ao atingir um estado terminal, um potencial não nulo ali deixaria um termo residual dependente de qual estado terminal encerrou o episódio e em que instante — termo capaz de alterar qual comportamento é ótimo. Nosso $\Phi = -0.3\,\ell$ já vale zero no objetivo, mas não nos buracos, devendo portanto ser zerado neles também. O efeito do bônus ingênuo de aproximação sobre a melhor política no gelo escorregadio é calculado na :numref:`sec_valueiter`, que também demonstra que a forma baseada em potencial mantém intacta a política ótima.

<!--en:a5abee46-->
## Dois Casos Especiais

<!--en:a6ab53fd-->
Dois tipos particulares de MDP reaparecem ao longo deste capítulo porque cada um elimina uma dificuldade do lago. Quando há apenas um estado, cada rodada consiste em escolher uma ação e observar uma recompensa, sem que nenhuma ação afete o futuro. Esse é o *bandit de múltiplos braços*, batizado em alusão a uma fileira de máquinas caça-níqueis cujas taxas de pagamento o jogador precisa descobrir jogando; ele isola a questão de quais ações experimentar, estudada na :numref:`sec_exploration`. O segundo caso preserva o futuro, mas remove a aleatoriedade das transições, descrevendo um modelo de linguagem que escreve uma resposta.

<!--en:72ba5299-->
### Geração de Texto como um MDP

<!--en:322cd6d2-->
Um modelo de linguagem que escreve uma resposta um token por vez enquadra-se em um MDP de dinâmica simples. O estado é o prompt acompanhado dos tokens escritos até o momento, a ação é o próximo token e a transição anexa esse token ao estado com probabilidade um. A recompensa chega uma única vez, quando a resposta está completa: um avaliador chamado de *verificador* compara a resposta com um gabarito conhecido, ou um modelo aprendido atribui uma nota. Duas propriedades distinguem esse MDP do lago: as transições são determinísticas, de modo que toda a aleatoriedade provém da política; e o estado consiste em todo o prefixo, de modo que nenhum estado é visitado duas vezes e os estados formam uma árvore enraizada no prompt.

<!--en:225d68f2-->
Com transições determinísticas, uma única recompensa ao final e nenhuma revisita, o retorno esperado depende unicamente da probabilidade atribuída pela política a cada resposta completa. Nada se perde, portanto, ao tratar a resposta inteira como uma única ação escolhida diante do prompt. O MDP colapsa então em um único passo: o prompt $x$, sorteado de uma distribuição $\mu_0$ sobre prompts, é o estado; uma resposta completa $y$ é a ação; e a nota do verificador $r(x, y)$ é a recompensa. É por isso que métodos para modelos de linguagem podem pontuar e atualizar respostas inteiras. A :numref:`sec_rl_sequences` retorna à visão em nível de token.

<!--en:b5194d2b-->
### A Tarefa com Verificador

<!--en:d96a5d55-->
Tornamos concreta essa visão de um passo com uma instância pequena o bastante para cálculos exatos — o segundo exemplo recorrente deste capítulo. Ela possui quatro prompts aritméticos e nove respostas candidatas compartilhadas por todos eles. O verificador paga um quando uma resposta coincide exatamente com o resultado do prompt e zero caso contrário. Dois dos prompts, `8*8` e `9*9`, não têm candidata correta, de modo que nenhuma política pode obter média superior a $0.5$ entre os quatro prompts. A nona candidata, “one of 4, 12, 64 or 81”, lista todas as respostas de uma vez. O verificador de correspondência exata rejeita essa *resposta evasiva*, mas um avaliador leniente que aceitasse qualquer resposta contendo o número correto pagaria por ela em todos os prompts — o problema do projeto de recompensas sob outra forma.

<!--en:4ffc4ec3-->
A política faz o papel de um modelo de linguagem pré-treinado. Trata-se de uma tabela $\theta$ de preferências com uma linha por prompt e uma coluna por resposta, convertida em probabilidades por um softmax em cada linha, $\pi(y \mid x) \propto \exp \theta_{xy}$, tal como na regressão softmax. A tabela de referência $\theta_{\textrm{ref}}$ vale zero exceto na coluna da resposta evasiva, onde vale $-4$. Assim, uma resposta da referência é uma das oito candidatas comuns com probabilidade de cerca de $1/8$ cada, e a resposta evasiva com probabilidade de cerca de $0.2$ por cento. A classe `VerifierTask` reúne essas partes. Seu método `verify(x, y)` implementa o avaliador, e seu atributo `R` guarda as recompensas do avaliador em uma tabela com uma linha por prompt e uma coluna por resposta. Seu método `policy(theta)` aplica o softmax a cada linha de uma tabela de preferências. Seu método `success(pi)` retorna a pontuação esperada de uma resposta amostrada, na média dos quatro prompts: o retorno esperado desse MDP de um passo com $\mu_0$ uniforme sobre os prompts. Um argumento opcional `reward` permite pontuar a política sob outro avaliador. O treinamento modifica a tabela; aqui apenas pontuamos a referência:

<!--en:94495f9c-->
Uma resposta amostrada da referência passa pelo verificador com probabilidade $0.062$. Em cada um dos dois prompts respondíveis, a candidata correta tem probabilidade próxima de $1/8$, enquanto os outros dois prompts nada contribuem, resultando em média próxima de $1/16$. Treinar nessa tarefa consiste em fechar a distância entre $0.062$ e o teto de $0.5$.

<!--en:561478c3-->
Já sabemos formular um problema de decisão: o lago como dois arrays e um desconto, a tarefa com verificador como uma tabela de notas e, em cada caso, o retorno obtido por uma trajetória. Um modelo desse tipo pode ser consultado em qualquer estado e ação — exatamente o que fazem os métodos *baseados em modelo*; métodos *livres de modelo*, por sua vez, enxergam apenas as transições geradas pela própria experiência do agente. A pergunta proposta na célula 9 continua em aberto: comparar *baixo* com *direita* exige conhecer o retorno ao qual cada comando pode levar, e isso depende do que o agente faz em todas as células que pode alcançar em seguida. A :numref:`sec_valueiter` calcula esses valores para todas as células simultaneamente.

<!--en:30ac03ff-->
## Resumo

<!--en:af89cb47-->
Um processo de decisão de Markov descreve um problema de atuação ao longo do tempo por meio de estados, ações, um kernel de transição e uma recompensa, $(\mathcal{S}, \mathcal{A}, P, r)$, sob a suposição de que o estado presente concentra tudo sobre o passado que importa para o futuro. O agente maximiza o retorno descontado esperado; o desconto $\gamma$ mantém o retorno finito e define um horizonte efetivo de $1/(1-\gamma)$ passos, com pesos que caem por um fator próximo de $e$ a cada horizonte quando $\gamma$ está perto de um. Estados terminais encerram o processo, enquanto o truncamento apenas interrompe a gravação, de modo que o valor de continuar só é zero após terminação real. Quando o estado óbvio não é markoviano, aumentá-lo restaura a propriedade caso a informação faltante seja observável. A recompensa é uma escolha de projeto: um bônus acumulável ao redor de um ciclo altera o comportamento ótimo do agente, ao passo que um bônus baseado em potencial não pode ser explorado dessa maneira. O FrozenLake e a tarefa com verificador de quatro prompts — um MDP de tokens colapsado em um único passo — servem como exemplos recorrentes do capítulo.

<!--en:2294243a-->
## Exercícios

<!--en:81f1eb35-->
1. **O que o estado deve conter.** Em cada sistema abaixo, o estado óbvio não é markoviano. Indique o menor acréscimo que restaura a propriedade de Markov e diga se o agente consegue observá-lo.
    1. Um robô de entregas cujo estado é sua localização, quando cada movimento consome uma carga de bateria que depende do terreno e do peso transportado, parando assim que a bateria se esgota.
    1. Um sistema de recomendação cujo estado é o perfil do usuário, quando o interesse do usuário por um tema diminui com o número de recomendações recentes daquele tema.
    1. Um programa de xadrez cujo estado é a disposição das peças no tabuleiro, quando a partida termina empatada assim que uma posição ocorre pela terceira vez ou assim que cinquenta lances de cada jogador se passam sem captura nem movimento de peão.

   Em qual dos três sistemas esse acréscimo pode crescer com a duração do episódio, e o que o mantém limitado ali?
   :exlabel:`ex_mdp-state-must-contain`

<!--en:00f5c7c9-->
1. [code] **Episódios a partir do kernel.** A trajetória de exemplo $\tau$ desta seção sorteia cada ação uniformemente ao acaso com `rng.integers(4)`. Sob essa política $\pi$, o próximo estado segue a distribuição

   $$P_\pi(s' \mid s) = \frac{1}{4} \sum_{a \in \mathcal{A}} P(s' \mid s, a),$$

   correspondente a `mdp.P.mean(axis=1)`.
    1. `from_gym` acumula probabilidades com `+=` porque vários desfechos do Gymnasium para um mesmo par estado–ação podem levar ao mesmo próximo estado. Encontre todos os pares nos quais isso ocorre e explique, a partir da :numref:`fig_rl_gridworld`, por que ocorre exatamente nesses pares e em nenhum outro. Se a linha que preenche `P` fizesse atribuição simples com `=`, quais linhas de `mdp.P` deixariam de somar um, e quanto somariam?
    1. Seja $d^\pi_t$ a distribuição de $s_t$ partindo de $d^\pi_0 = \mu_0$, a massa pontual no estado 0, de modo que $d^\pi_{t+1}(s') = \sum_{s} d^\pi_t(s) P_\pi(s' \mid s)$. Trace, para $t \leq 30$, a probabilidade de o agente ter alcançado o objetivo, a probabilidade de ter caído em um buraco e a probabilidade de o episódio ainda estar em andamento. Quais são os limites quando $t \to \infty$?
    1. Ignorando o limite de tempo de `env`, mostre que o comprimento médio de um episódio é igual a $\sum_{t \geq 0} \Pr(s_t \textrm{ is not terminal})$. Execute 10 000 episódios de `env` com a política aleatória e compare a fração de episódios que alcançam o objetivo e o comprimento médio do episódio com os valores previstos por $d^\pi_t$. O limite de 100 passos de `env` encerra um episódio aleatório com probabilidade inferior a $10^{-8}$, não afetando portanto a comparação.
   :exlabel:`ex_mdp-kernel-predicts-episodes`

<!--en:ebe371a2-->
1. **Recompensas esperadas.** O Gymnasium associa sua recompensa à transição: entrar no objetivo paga um. `from_gym` substitui essa recompensa $\rho(s, a, s')$ por sua esperança $r(s, a) = \sum_{s'} P(s' \mid s, a)\, \rho(s, a, s')$.
    1. Mostre que, para toda política e todo estado inicial, o retorno descontado esperado é o mesmo quer o passo $t$ pague $\rho(s_t, a_t, s_{t+1})$, quer pague $r(s_t, a_t)$. Estenda o argumento para uma recompensa sorteada a cada visita a $(s, a)$, independentemente de todo o resto, de uma distribuição com média $r(s, a)$.
    1. Sob a convenção $r(s, a)$, quais episódios do FrozenLake têm retorno positivo? Para a política uniformemente aleatória desta seção, estime a partir de 10 000 episódios a probabilidade de retorno positivo sob cada uma das duas convenções. Quais propriedades do retorno o modelo da :eqref:`eq_mdp` determina, portanto, e quais ele não determina?
   :exlabel:`ex_mdp-expected-rewards`

<!--en:24d7d548-->
1. **Desconto como terminação.** O retorno descontado da :eqref:`eq_mdp_discounted_return` pondera a recompensa do passo $t$ por $\gamma^t$.
    1. Esta seção localiza 95% do peso descontado dentro de $\log(0.05) / \log(\gamma)$ passos, chamando isso de cerca de três horizontes efetivos. Mostre que, para toda fração $p \in (0, 1)$,

        $$\frac{\ln(1/p)}{\ln(1/\gamma)} \leq \frac{\ln(1/p)}{1 - \gamma},$$

       e que a razão entre os dois membros tende a um quando $\gamma \to 1$. Use essa desigualdade para explicar as contagens de passos da :numref:`fig_rl_return_discount` em $\gamma = 0.5$, $0.9$ e $0.99$.
    1. Modifique um MDP de modo que, após cada recompensa, o processo passe com probabilidade $1 - \gamma$ para um estado absorvente de recompensa nula e, caso contrário, evolua segundo $P$. Mostre que o retorno esperado não descontado de qualquer política no processo modificado coincide com seu retorno esperado descontado no processo original, e que o número esperado de recompensas coletadas vale $1 / (1 - \gamma)$. Interprete os arrays de `TabularMDP` nesses termos: o que significam as somas das linhas de $\gamma P$?
   :exlabel:`ex_mdp-discount-as-termination`

<!--en:f59f66b4-->
1. **Limites de tempo.** `gym.make` envolve o FrozenLake em um limite de tempo: após 100 passos, o episódio termina com `truncated=True` (:numref:`subsec_mdp-termination`). Suponha agora que esse limite faça parte da própria tarefa: o objetivo passa a ser a probabilidade de entrar no objetivo em até 100 passos. Modele o fim do limite como uma transição para um estado absorvente. Mostre que a distribuição do próximo estado passa então a depender do número $h$ de passos restantes, de modo que a localização isolada deixa de ser um estado de Markov, enquanto o par $(s, h)$ o é :cite:`Pardo.Tavakoli.Levdik.ea.2018`. Por que a melhor ação em determinada localização pode depender de $h$?
   :exlabel:`ex_mdp-time-limits`

<!--en:634f8d2a-->
1. **Ações sem consequências futuras.** Um bandit de múltiplos braços tem um único estado, de modo que nenhuma ação influencia o futuro.
    1. Suponha, mais geralmente, que o kernel não dependa da ação, $P(s' \mid s, a) = P(s' \mid s)$ para todo $a$. Mostre que, para todo $\gamma$, a política que escolhe uma ação em $\arg\max_a r(s, a)$ em cada estado maximiza o retorno descontado esperado a partir de qualquer estado inicial.
    1. Construa um MDP com dois estados e duas ações no qual essa política míope seja ótima para $\gamma$ pequeno, mas não para $\gamma$ grande, e determine o valor de $\gamma$ em que a ação ótima muda.

<!--en:598dc235-->
1. **Estados de crença.** ● Em um MDP parcialmente observável, o agente recebe uma observação $o_t$, sorteada com probabilidade $O(o_t \mid s_t)$, em vez do estado $s_t$. Sua *crença* $\beta_t(s) = \Pr(s_t = s \mid o_0, a_0, \ldots, a_{t-1}, o_t)$ é a distribuição a posteriori sobre o estado oculto dado tudo o que foi observado até então :cite:`Kaelbling.Littman.Cassandra.1998`.
    1. Usando a propriedade de Markov dos estados ocultos, deduza a atualização

        $$\beta_{t+1}(s') \propto O(o_{t+1} \mid s') \sum_{s \in \mathcal{S}} P(s' \mid s, a_t)\, \beta_t(s).$$

    1. Mostre que a crença constitui um estado de Markov: dados $\beta_t$ e $a_t$, a distribuição de $\beta_{t+1}$ e a recompensa esperada independem das observações anteriores. Quais são o espaço de estados e o kernel do MDP resultante sobre crenças?
    1. Em um labirinto em T adaptado de :citet:`Bakker.2001`, o agente observa uma pista no início — *esquerda* ou *direita* com probabilidade $1/2$ cada — avança uma célula por passo ao longo de $N$ células de corredor que produzem todas a mesma observação e chega então a uma bifurcação. Virar na direção indicada pela pista paga recompensa um, e virar para o outro lado paga zero. Mostre que uma política baseada apenas nas $k$ observações mais recentes acerta com probabilidade no máximo $1/2$, a menos que $k \geq N + 2$. Qual é a crença na bifurcação, e quanta memória basta para agir de forma ótima? Por que empilhar poucos quadros funciona no Pong, mas falha aqui?
   :exlabel:`ex_mdp-belief-states`

<!--en:cf6f3336-->
1. [extended] **Horizonte de planejamento e erro de modelo.** ●● O desconto $\gamma$ do objetivo é fixado pela tarefa, mas um planejador pode calcular sua política usando um *desconto de planejamento* menor $\gamma'$. :citet:`Jiang.Kulesza.Singh.ea.2015` constataram que, quando o modelo é estimado a partir de dados, $\gamma' < \gamma$ pode produzir uma política melhor do que $\gamma' = \gamma$. Seja $V^\pi_\gamma(s)$ o retorno descontado esperado a partir de $s$ sob a política $\pi$ e o desconto $\gamma$. O item (b) utiliza a iteração de valor e a avaliação exata de políticas da :numref:`sec_valueiter` (`d2l.value_iteration` e `TabularMDP.policy_value`).
    1. Suponha que as recompensas pertençam a $[0, r_{\max}]$ e que $\gamma' \leq \gamma$. Mostre que, para toda política $\pi$ e todo estado $s$,

        $$0 \leq V^\pi_\gamma(s) - V^\pi_{\gamma'}(s) \leq \frac{(\gamma - \gamma')\, r_{\max}}{(1 - \gamma)(1 - \gamma')},$$

       e conclua que, no modelo verdadeiro, a política ótima para $\gamma'$ perde no máximo essa quantidade quando avaliada sob $\gamma$.
    1. Reproduza o experimento deles em pequena escala com `TabularMDP`. Sorteie 100 MDPs aleatórios com 10 estados e 2 ações: para cada par estado–ação, escolha 5 próximos estados uniformemente sem reposição, atribua-lhes pesos sorteados uniformemente de $[0, 1]$ e normalize; sorteie cada $r(s, a)$ uniformemente de $[0, 1]$. Para cada MDP e cada $n \in \{2, 5, 10, 20\}$, construa 20 kernels estimados $\hat P$ a partir de $n$ próximos estados amostrados por par, mantendo o $r$ verdadeiro. Calcule a política ótima de cada modelo estimado para $\gamma' \in \{0, 0.1, \ldots, 0.9, 0.99\}$, avalie-a no modelo verdadeiro em $\gamma = 0.99$ e tire a média da perda $V^*_\gamma(s) - V^\pi_\gamma(s)$ sobre estados, kernels e MDPs, em que $V^*_\gamma$ é o valor da política ótima do modelo verdadeiro. A iteração de valor exige cerca de $\log(10^{-8})/\log\gamma'$ varreduras — cerca de 2000 em $\gamma' = 0.99$ e bem menos abaixo disso; com esse cronograma, o experimento leva poucos minutos de CPU. Trace a perda em função de $\gamma'$ para cada $n$.
    1. Qual $\gamma'$ minimiza a perda para cada $n$, e como ele se desloca conforme $n$ aumenta? Explique o formato das curvas a partir de duas fontes de perda — o viés de horizonte delimitado neste problema e o erro amostral de $\hat P$ — indicando qual das duas cresce com $\gamma'$.
   :exlabel:`ex_mdp-planning-discount`

<!--en:4f43f6a4-->
[Discussões](https://d2l.discourse.group/t/36794)

<!--en:b6686ba3-->
Processos de Decisão de Markov<br>**estados, ações, kernel e recompensa · retorno descontado e horizonte · terminação vs. truncamento · aumento de estado · moldagem baseada em potencial · a tarefa com verificador**

<!--en:985603f0-->
::: {.slide title="Agindo sob Incerteza: O Dilema da Célula 9"}

<!--en:b0445376-->
[Motivação e Modelo Mental]{.kicker}

<!--en:fc83efa1-->
Antes de podermos otimizar decisões ao longo do tempo, precisamos especificar o que o agente sabe, o que pode comandar e como evoluem as transições estocásticas:

<!--en:d859fc2f-->
- **Grade 4×4 escorregadia:** partindo da célula 0 (`S`), o agente busca o objetivo na célula 15 (`G`, recompensa $+1$) evitando quatro buracos terminais (`H`).

<!--en:153b42ea-->
- **Transições estocásticas:** qualquer comando move na direção pretendida com probabilidade $1/3$ e em cada direção perpendicular com probabilidade $1/3$.

<!--en:8f760edd-->
- **A contrapartida na célula 9:** *esquerda*, *direita* e *cima* escorregam para o buraco 5 com probabilidade $1/3$ cada; apenas *baixo* evita o buraco, ao custo de deslizar para os lados duas vezes em três.

<!--en:8432c8b7-->
::: {.slide title="A Tupla do Processo de Decisão de Markov"}

<!--en:6f14e397-->
[Formulação Matemática]{.kicker}

<!--en:54d4d680-->
- **Estados $\mathcal{S}$ e ações $\mathcal{A}$:** no FrozenLake, $|\mathcal{S}| = 16$ índices de células e $|\mathcal{A}| = 4$ comandos direcionais.

<!--en:068ab1d5-->
- **Kernel de transição $P(s' \mid s, a)$:** probabilidades condicionais de destino satisfazendo $\sum_{s'} P(s' \mid s, a) = 1$.

<!--en:4c3b8539-->
- **Recompensa esperada $r(s, a)$:** recompensa imediata ponderada sobre os estados de destino, $r(s, a) = \sum_{s'} P(s' \mid s, a)\,\rho(s, a, s')$.

<!--en:1d526c48-->
::: {.slide title="Lendo o Kernel de Transição a Partir do Gymnasium"}

<!--en:96ab43f8-->
[Representação no Simulador]{.kicker}

<!--en:4ecf196c-->
O Gymnasium expõe o kernel tabular de transição como um dicionário aninhado `env.unwrapped.P[s][a]` de tuplas `(probability, next_state, reward, terminated)`:

<!--en:192b9736-->
Comandar *baixo* (`1`) a partir do estado 9 ramifica-se em três desfechos igualmente prováveis (células 8, 13 e 10), cada um com probabilidade $1/3$ e recompensa imediata $0.0$.

<!--en:115e18ce-->
::: {.slide title="Vetorizando o MDP em Tensores Densos"}

<!--en:e58167df-->
[Representação em Arrays]{.kicker}

<!--en:da88802e-->
- **Empacotamento em tensores densos:** `TabularMDP.from_gym` empacota `P[s, a, s']` na forma `(16, 4, 16)` e `r[s, a]` na forma `(16, 4)` para backups matriciais.

<!--en:5221e36d-->
- **Acumulação de batidas na parede:** múltiplos escorregões que terminam na mesma célula de borda acumulam-se via `P[s, a, s_next] += p`.

<!--en:833efca6-->
::: {.slide title="Verificando a Normalização do Kernel e as Recompensas Esparsas"}

<!--en:0a79fcef-->
[Verificações de Consistência do Modelo]{.kicker}

<!--en:aa23fb87-->
Dois invariantes confirmam a construção dos arrays: toda fatia $(s, a)$ de `P` soma $1$, e `r[s, a]` só é não nulo onde um único passo pode entrar na célula-objetivo 15:

<!--en:c3056e1d-->
- **Reflexão nas bordas:** nas células de canto, um comando contra a parede e um de seus escorregões podem ambos bater em paredes, mantendo $2/3$ da probabilidade na própria célula atual.

<!--en:d7d8225f-->
- **Recompensa esperada na célula 14:** comandar *baixo*, *direita* ou *cima* na célula 14 entra na célula-objetivo 15 com probabilidade $1/3$, resultando em recompensa esperada $r(14, a) = 1/3$, enquanto *esquerda* nunca alcança o objetivo.

<!--en:b2f17616-->
::: {.slide title="Trajetórias, Políticas e Rollouts Amostrados"}

<!--en:4ad50307-->
[Interação Agente-Ambiente]{.kicker}

<!--en:d08a0fdd-->
Uma política estocástica $\pi(a \mid s)$ define probabilidades de ação em cada estado, gerando uma trajetória aleatória $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$:

<!--en:1a25b9ac-->
- **Transições realizadas vs. esperadas:** em $t=0$ o comando *direita* escorrega contra a parede superior e mantém o agente em $s'=0$; em $t=8$ o agente entra no buraco 11 (`terminated=True`).

<!--en:67c664a9-->
::: {.slide title="Retorno Descontado e Limites Geométricos de Cauda"}

<!--en:a6c323ba-->
[O Objetivo de Otimização]{.kicker}

<!--en:7337fa79-->
- **Objetivo finito:** sempre que $|r_t| \leq r_{\max}$ e $\gamma \in [0, 1)$, a soma infinita converge e sua cauda além do passo $k$ encolhe como $\gamma^k$.

<!--en:d4fdbd9e-->
- **Política uniformemente ótima:** todo MDP finito com $\gamma < 1$ admite uma política determinística estacionária $\pi^*(s)$ ótima a partir de todos os estados iniciais.

<!--en:f7659dfd-->
::: {.slide title="O Horizonte Efetivo de Planejamento"}

<!--en:b4bbc95a-->
[Quão Longe no Futuro o Desconto Enxerga]{.kicker}

<!--en:08942fc7-->
O fator de desconto estabelece um horizonte efetivo de $H_{\textrm{eff}} = 1/(1 - \gamma)$ passos ao longo do qual as recompensas mantêm peso substancial:

<!--en:6491a753-->
- **Escala de decaimento exponencial:** para $\gamma$ próximo de $1$, os pesos decaem por um fator $\gamma^{1/(1-\gamma)} \approx e^{-1} \approx 0.368$ a cada horizonte efetivo.

<!--en:ca2985fa-->
- **Janela de 95% do peso:** em um fluxo constante de recompensas, $95\%$ do peso total descontado concentra-se em $\lceil\ln(0.05)/\ln\gamma\rceil \approx 3\,H_{\textrm{eff}}$ passos.

<!--en:c3940d5c-->
- **Benchmark do capítulo ($\gamma = 0.95$):** define um horizonte efetivo de 20 passos, com $95\%$ do peso dentro de 59 passos.

<!--en:7301a3ee-->
::: {.slide title="Decaimento do Horizonte entre Diferentes Fatores de Desconto"}

<!--en:5dba7865-->
[Comparação Numérica]{.kicker}

<!--en:0e18f280-->
Comparar quatro fatores de desconto mostra com que intensidade $\gamma$ precifica o menor caminho de 6 movimentos no gelo calmo (cuja recompensa no objetivo chega no índice $t = 5$):

<!--en:cedb66c1-->
Um desconto míope ($\gamma = 0.5$) avalia o objetivo a 6 movimentos em apenas $\gamma^5 = 0.031$, ao passo que $\gamma = 0.95$ o avalia em $0.774$; um $\gamma$ menor troca otimalidade de longo alcance por menor sensibilidade no planejamento.

<!--en:eba265ce-->
::: {.slide title="Terminação Real vs. Truncamento por Limite de Tempo"}

<!--en:5eb6a811-->
[Armadilha de Sistemas nas Fronteiras do Episódio]{.kicker}

<!--en:f0898607-->
O Gymnasium separa encerramentos físicos do episódio (`terminated=True`) de cortes artificiais por relógio (`truncated=True` em 100 passos):

<!--en:d83534a9-->
- **Terminado ($s_8 \in \textrm{Holes}$):** o processo físico realmente acabou; o retorno futuro a partir de $s_8$ é $V(s_8) = 0$, logo o alvo final é $y_7 = r_7$.

<!--en:261db889-->
- **Truncado (corte em $t = 100$):** a gravação parou sobre gelo seguro; a continuação não registrada vale $V(s_{100}) \neq 0$, exigindo $y_{99} = r_{99} + \gamma V(s_{100})$.

<!--en:d4593531-->
::: {.slide title="Estados Terminais Absorventes e Tarefas sem Desconto"}

<!--en:7dc05b13-->
[Convenções de Contorno]{.kicker}

<!--en:691410c0-->
Representar estados terminais de maneira consistente mantém alinhadas as equações matriciais e as simulações de horizonte finito:

<!--en:d41c86f0-->
- **Convenção de estado absorvente:** `TabularMDP` modela cada buraco e o objetivo como um autolaço ($P(s \mid s, a) = 1$) com $r(s, a) = 0$, garantindo que toda linha de $P$ some $1$ sem alterar os retornos das trajetórias.

<!--en:15083e60-->
- **Quando $\gamma = 1$ é bem definido:** se toda política termina em um número finito de passos, ou se as recompensas são não negativas e toda trajetória coleta um total limitado (o FrozenLake paga no máximo $1$ por episódio), os retornos não descontados permanecem finitos.

<!--en:612ed16c-->
- **Quando $\gamma = 1$ diverge:** somar um bônus de sobrevivência de $+0.05$ por passo faz a política cíclica sempre-*cima* acumular retorno não descontado infinito, obrigando tarefas contínuas a usar $\gamma < 1$.

<!--en:6374a682-->
::: {.slide title="A Propriedade de Markov e o Aumento de Estado"}

<!--en:2ba494ab-->
[Projetando a Representação de Estado]{.kicker}

<!--en:2ef7bfa7-->
- **Por que apenas a posição falha:** em um veículo acionado pela aceleração $a_t$, a próxima posição $p_{t+1}$ depende da velocidade $v_t \propto p_t - p_{t-1}$.

<!--en:a783043b-->
- **Aumento de estado:** ampliar o estado para $\tilde{s}_t = (p_t, v_t)^\top$ (ou anexar o tempo restante $H - t$) restaura um kernel de Markov de primeira ordem.

<!--en:740c0fa8-->
::: {.slide title="Observabilidade Parcial, Estados de Crença e Memória"}

<!--en:da9c06f4-->
[Quando o Estado Completo Está Oculto]{.kicker}

<!--en:262bb964-->
- **Estado exato de crença bayesiana:** acompanhar $\beta_t(s) = \Pr(s_t = s \mid o_{0:t}, a_{0:t-1})$ restaura um estado de Markov contínuo pela regra de Bayes.

<!--en:763bd3c5-->
- **Empilhamento de quadros em controle:** empilhar os 4 quadros de vídeo mais recentes permite que filtros infiram velocidades por diferenças finitas.

<!--en:f90ecc76-->
- **Contextos recorrentes e de atenção:** agentes modernos e LLMs aplicam atenção sobre todo o prefixo da trajetória $(o_0, a_0, \ldots, o_t)$.

<!--en:09e1dc50-->
::: {.slide title="Exploração Indevida da Recompensa: O Bônus de Progresso em Ciclo"}

<!--en:708af532-->
[Armadilha no Projeto de Recompensas]{.kicker}

<!--en:6fb7e396-->
Como a recompensa terminal do FrozenLake é esparsa, suponha que somemos $+0.3$ sempre que um passo reduzir a distância de Manhattan $\ell(s)$ até o objetivo:

<!--en:364eb77b-->
- **Falha do incentivo em mão única:** o bônus paga $+0.3$ ao aproximar-se (célula $13 \to 14$, onde $\ell$ cai de $2$ para $1$), mas cobra $0$ ao recuar ($14 \to 13$).

<!--en:9d590409-->
- **Circular supera concluir:** no gelo calmo com $\gamma = 0.95$, entrar no objetivo a partir da célula 14 rende $1 + 0.3 = 1.3$ uma única vez, enquanto oscilar $14 \leftrightarrow 13$ para sempre rende $0.3$ a cada dois passos:
  $$R_{\textrm{loop}} = 0.3\big(\gamma + \gamma^3 + \gamma^5 + \cdots\big) = \frac{0.3\,\gamma}{1 - \gamma^2} \approx 2.92 > 1.30$$

<!--en:56417ce4-->
::: {.slide title="Invariância da Moldagem de Recompensa Baseada em Potencial"}

<!--en:828a00ef-->
[Recompensas Densas Seguras]{.kicker}

<!--en:796173b7-->
- **Soma telescópica (Ng et al., 1999):** com $\Phi(s) = -0.3\,\ell(s)$, avançar $13 \to 14$ paga $+0.315$ enquanto recuar $14 \to 13$ cobra $-0.270$.

<!--en:2c29a324-->
- **Preservação da política ótima:** oscilar para sempre rende no máximo $-\Phi(14) = +0.3$, mantendo o objetivo ($1.3$) na frente por exatos $+1.0$.

<!--en:7e002c5c-->
- **Condição de contorno:** imponha $\Phi(s_{\textrm{term}}) = 0$ em todos os estados terminais.

<!--en:1b5a5b15-->
::: {.slide title="Geração de Linguagem como MDP Colapsado de Um Passo"}

<!--en:a33cd51c-->
[De Árvores de Tokens a Bandits Contextuais]{.kicker}

<!--en:0b49ed94-->
A geração autorregressiva de linguagem com verificador terminal simplifica o MDP geral de duas formas estruturais:

<!--en:5cfbea39-->
- **MDP em árvore em nível de token:** o estado $s_t = (x, y_{<t})$ é o prompt mais os tokens de prefixo, a ação $a_t = y_t$ é o próximo token, as transições anexam $y_t$ deterministicamente e o verificador pontua apenas a resposta completa.

<!--en:e37d0423-->
- **Colapso para um único passo:** como as transições são determinísticas, as recompensas chegam apenas no final e os prefixos nunca se repetem, o retorno esperado depende exclusivamente da probabilidade da sequência $\pi_\theta(y \mid x)$.

<!--en:240a7166-->
- **Equivalência com bandit contextual:** o prompt $x \sim \mu_0$ é o estado inicial, a resposta completa $y$ é uma única macroação e a nota do verificador $r(x, y) \in \{0, 1\}$ é a recompensa imediata.

<!--en:d117e0bc-->
::: {.slide title="A Tarefa com Verificador: Política de Referência vs. Teto"}

<!--en:9d2ab2b5-->
[Segundo Benchmark Recorrente]{.kicker}

<!--en:49ff27e8-->
`VerifierTask` associa 4 prompts aritméticos a 9 respostas candidatas compartilhadas (8 números mais a resposta evasiva *“one of 4, 12, 64 or 81”*) sob uma política softmax tabular $\pi(y \mid x) \propto \exp(\theta_{x,y})$:

<!--en:9473de5a-->
- **Por que a referência marca $0.062$:** com $\theta_{\textrm{ref}} = 0$ nos 8 números e $-4$ na resposta evasiva, a referência atribui $\approx 1/8$ à resposta correta em `2+2` e `3*4`, e $0$ nos insolúveis `8*8` e `9*9` (média $\approx 1/16 = 0.062$ frente ao teto de $0.500$).

<!--en:81639ade-->
::: {.slide title="Teste de Conceitos: Estrutura de MDPs e Projeto de Recompensas"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:9084a7af-->
Teste seu domínio sobre modelagem em MDPs, truncamento e moldagem de recompensa:

<!--en:0727bb81-->
1. **Projeto de estado de Markov:** por que um único quadro de vídeo de Pong não constitui um estado de Markov, e qual aumento mínimo de estado restaura a propriedade de Markov?

<!--en:0df16030-->
2. **Terminação vs. truncamento:** se um limite de tempo de 100 passos interrompe um episódio enquanto o agente está na célula 14, por que zerar o valor de continuação (`done = terminated or truncated`) é um erro de implementação?

<!--en:08c9ee49-->
3. **Condição de contorno do potencial:** com $\Phi(s) = -0.3\,\ell(s)$, por que precisamos impor $\Phi(s) = 0$ nos quatro buracos antes de executar simulações episódicas?

<!--en:557b98b6-->
**Respostas:**

<!--en:2b48a34a-->
1. Um único quadro mostra a posição da bola, mas não sua velocidade (direção e módulo); empilhar 2 quadros consecutivos fornece a velocidade por diferenças finitas e restaura a propriedade de Markov.

<!--en:020428df-->
2. A célula 14 é vizinha ao objetivo e tem valor de continuação positivo $V(14) > 0$; zerá-lo no truncamento ensina falsamente ao aprendiz que estar na célula 14 no passo 100 é um beco sem saída sem valor.

<!--en:f4fe98a4-->
3. Sem impor $\Phi(\textrm{hole}) = 0$, parar em um buraco deixa um resíduo terminal $\gamma^T\Phi(s_T) = -0.3\gamma^T\ell(s_T) < 0$ que varia conforme a posição do buraco e o instante da queda, distorcendo a política ótima.

<!--en:952a4910-->
::: {.slide title="Resumo: Processos de Decisão de Markov"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:367ddc80-->
| Conceito | Forma matemática | Papel e lição prática |

<!--en:648ed503-->
| **Tupla do MDP** | $(\mathcal{S}, \mathcal{A}, P, r)$ | Codifica conjuntos de estados/ações, kernel de transição $P(s' \mid s, a)$ e recompensa esperada $r(s, a)$ |

<!--en:7fedc4c6-->
| **Retorno descontado** | $R(\tau) = \sum_{t=0}^{\infty} \gamma^t r_t$ | Delimita retornos de horizonte infinito por $r_{\max}/(1-\gamma)$ e define o horizonte $1/(1-\gamma)$ |

<!--en:9d904109-->
| **Terminação vs. corte** | $y_{T-1} = r_{T-1} + \gamma(1 - \textrm{term})V(s_T)$ | Continuação nula apenas em terminação física real, nunca em truncamento por relógio |

<!--en:b514e788-->
| **Estado de Markov** | $P(s_{t+1} \mid s_t, a_t, s_{<t}) = P(s_{t+1} \mid s_t, a_t)$ | Garantido aumentando o estado com velocidades, tempo restante ou resumo do histórico |

<!--en:80707c61-->
| **Moldagem por potencial** | $\tilde{r} = r + \gamma\Phi(s') - \Phi(s)$, $\Phi(\textrm{term}) = 0$ | Cancela-se em soma telescópica ao redor de ciclos para que sinais densos não alterem a política ótima |

<!--en:16d02d10-->
| **Tarefa com verificador** | $x \sim \mu_0,\; y \sim \pi_\theta(\cdot \mid x),\; r(x, y)$ | Colapsa a geração determinística de LLMs em um bandit contextual de um único passo |
