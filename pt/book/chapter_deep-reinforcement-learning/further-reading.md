<!--en:7902ddfd-->
# Leitura Complementar

<!--en:c45e1dc7-->
Cada seção deste capítulo ensinou um método e o avaliou em uma pequena tarefa. Quem abre um artigo recente encontra variantes desses métodos, e a maioria delas altera um único aspecto: um detalhe da atualização, os dados que a atualização pode usar ou aquilo que ela restringe. Esta página apresenta as variantes que você tem maior probabilidade de encontrar, na ordem do capítulo, indicando o problema que cada uma aborda e o que ela modifica, e encerra com referências bibliográficas e um projeto que constrói por completo o laço de pós-treinamento da :numref:`sec_rl_sequences`.

<!--en:e16fc97d-->
## Otimização de Política na Prática

<!--en:3a647a0d-->
O PPO da :numref:`sec_ppo` atinge o teto do CartPole, mas uma implementação capaz de reproduzir resultados publicados em tarefas mais difíceis difere dele em muitas pequenas escolhas que os artigos raramente explicitam. :citet:`Huang.Dossa.Raffin.ea.2022` rastrearam 37 delas até linhas específicas do código de referência. As que mais alteram a atualização são as seguintes:

<!--en:e3d9467b-->
| Detalhe | O que muda |

<!--en:d331c4dc-->
| Normalização de observações e recompensas | Estatísticas móveis mantêm as entradas da rede e os alvos do crítico próximos da escala unitária |

<!--en:b34efdf3-->
| Normalização da vantagem por minilote | A padronização por lote da :numref:`sec_baselines`, aplicada a cada minilote |

<!--en:2cfda119-->
| Taxa de aprendizado decaindo até zero | Passos menores à medida que o treinamento termina |

<!--en:203d32d7-->
| Inicialização ortogonal e cabeça de política pequena | A política inicial é quase uniforme, mantendo as primeiras razões próximas de 1 |

<!--en:d2749ec0-->
| Corte na norma global do gradiente | Limita também cada passo no espaço de parâmetros |

<!--en:d6bc0311-->
| Uma única perda para ator e crítico | Os termos de política, valor e entropia compartilham cada passagem de minilote, ao passo que a :numref:`sec_ppo` ajusta o crítico primeiro |

<!--en:2b7af87a-->
| Corte na perda de valor | Uma faixa de corte sobre a variação do crítico, incluída em algumas implementações e ausente em outras |

<!--en:eadfa0d7-->
| Parada antecipada pela KL aproximada | As épocas de um lote terminam assim que a KL medida ultrapassa um limiar |

<!--en:daea6e43-->
Dois estudos mediram quais dessas escolhas realmente importam. :citet:`Engstrom.Ilyas.Santurkar.ea.2020` constataram que, sem elas, as razões do PPO saem livremente da faixa de corte e que o TRPO, equipado com os mesmos detalhes, tem desempenho quase igual ao do PPO — de modo que grande parte da vantagem do PPO vem do código ao redor de sua função objetivo. :citet:`Andrychowicz.Raichuk.Stanczyk.ea.2021` treinaram centenas de milhares de agentes sobre uma grade dessas escolhas e transformaram os resultados em recomendações práticas: normalizar observações ajudou na maioria das tarefas, e nenhum dos dois estudos encontrou benefício no corte da perda de valor. Ler uma implementação mantida em arquivo único lado a lado com a :numref:`sec_ppo` traduz esta tabela diretamente em código.

<!--en:973bddb1-->
O artigo do PPO propõe uma segunda maneira de limitar o passo :cite:`Schulman.Wolski.Dhariwal.ea.2017`: uma penalidade KL sobre a mudança em relação à política antiga, cujo peso é dobrado após um lote que ultrapassa uma KL-alvo e reduzido à metade após um lote que fica aquém dela. Nos experimentos dos autores, essa variante teve desempenho inferior ao corte, mas é parente próxima da penalidade em relação a uma referência fixa estudada na :numref:`sec_regularized`.

<!--en:f4fdeda7-->
No treinamento distribuído, muitos atores coletam dados com cópias da política que estão várias atualizações atrás do aprendiz. O alvo V-trace do IMPALA :cite:`Espeholt.Soyer.Munos.ea.2018` corrige os alvos de $n$ passos da :numref:`sec_actorcritic` com razões de importância truncadas em um. O truncamento mantém a variância limitada e, em contrapartida, os alvos passam a estimar o valor de uma política intermediária entre a dos atores e a do aprendiz.

<!--en:a0168576-->
Quando o próprio simulador roda na GPU, milhares de ambientes avançam em paralelo, e o custo passa a ser o tempo de relógio em vez do número de amostras :cite:`Makoviychuk.Wawrzyniak.Guo.ea.2021`. Nesse regime, o PPO com lotes muito grandes e randomização de domínio é a receita padrão para robôs com pernas e manipulação destra :cite:`Rudin.Hoeller.Reist.ea.2022`, ao passo que os métodos off-policy e baseados em modelo descritos a seguir são preferidos quando os passos são executados em hardware real.

<!--en:af00877e-->
## Aprendizado de Valor após a DQN

<!--en:eeb56867-->
A DQN da :numref:`sec_dqn` precisa de dezenas de milhares de passos no CartPole, e seu máximo sobre estimativas ruidosas superestima os valores. Cada um de seus sucessores altera uma peça. Um alvo de múltiplos passos insere o retorno de $n$ passos da :numref:`sec_actorcritic` dentro do alvo do Q-learning, fazendo uma recompensa alcançar estados anteriores em menos atualizações. O replay priorizado :cite:`Schaul.Quan.Antonoglou.ea.2016` amostra transições proporcionalmente ao seu erro TD e as repondera para desfazer o viés introduzido por essa amostragem. Uma rede dueling :cite:`Wang.Schaul.Hessel.ea.2016` divide a saída em um valor de estado e vantagens por ação, permitindo que o valor compartilhado aprenda com as transições de todas as ações.

<!--en:a747ee68-->
Métodos distribucionais aprendem a distribuição inteira do retorno em vez de apenas sua média, usando uma equação de Bellman para distribuições :cite:`Bellemare.Dabney.Munos.2017`. :citet:`Lyle.Castro.Bellemare.2019` mostraram que, em cenários tabulares e lineares, os valores esperados aprendidos por esses métodos coincidem com os da atualização ordinária, de modo que seus ganhos decorrem de como um alvo mais rico treina uma rede profunda. O Rainbow :cite:`Hessel.Modayil.vanHasselt.ea.2018` combinou seis dessas melhorias, incluindo o estimador duplo da :numref:`sec_dqn`. Sua ablação no Atari apontou o replay priorizado e os alvos de múltiplos passos como os componentes mais importantes, e o estimador duplo e a cabeça dueling como os menos decisivos. Um resultado posterior aponta na mesma direção de Lyle et al.: um crítico treinado com perda de entropia cruzada — espalhando seu alvo escalar entre faixas vizinhas de um retorno discretizado — escala para redes grandes onde a perda quadrática falha :cite:`Farebrother.Orbay.Vuong.ea.2024`. O Dreamer e o TD-MPC2, apresentados adiante, treinam suas funções valor com uma perda desse tipo.

<!--en:8ed574de-->
:citet:`vanHasselt.Doron.Strub.ea.2018` mediram com que frequência a tríade mortal da :numref:`sec_dqn` causa problemas em redes Q profundas treinadas sob diversas configurações. Divergência ilimitada foi rara, mas estimativas que subiam temporariamente acima de qualquer retorno alcançável foram comuns; alvos de múltiplos passos e redes-alvo tornaram tais episódios mais raros. Dois projetos recentes dispensam por completo os reparos da :numref:`sec_dqn`. A PQN :cite:`Gallici.Fellows.Ellis.ea.2025` treina em lotes vindos de muitos ambientes paralelos com normalização de camadas na rede, sem usar buffer de replay nem rede-alvo. Métodos em fluxo contínuo (streaming) :cite:`Elsayed.Vasan.Mahmood.2024` aprendem com cada transição uma única vez, assim que ela chega, após normalizar observações e recompensas e limitar o tamanho de cada atualização. O replay e a cópia congelada são, portanto, uma forma de corrigir dados correlacionados e alvos móveis — não a única.

<!--en:6ccc93a2-->
## Controle Contínuo desde 2018

<!--en:6a0c1161-->
O TD3 :cite:`Fujimoto.vanHoof.Meger.2018` introduziu três mudanças no DDPG :cite:`Lillicrap.Hunt.Pritzel.ea.2016`, cujo ator determinístico explora os erros de seu crítico: os dois críticos gêmeos adotados na :numref:`sec_sac`, um ator atualizado com menor frequência do que os críticos e ruído adicionado à ação do alvo, para que o ator não consiga explorar um pico estreito do crítico.

<!--en:5e87cef5-->
Desde então, a maior parte do progresso veio de realizar mais passos de gradiente por passo de ambiente — a razão de atualização da :numref:`sec_sac` — sem deixar as estimativas do crítico dispararem. O REDQ :cite:`Chen.Wang.Zhou.ea.2021` mantém um grande comitê (ensemble) de críticos e toma o mínimo sobre um par sorteado aleatoriamente, sustentando muitas atualizações por passo. O DroQ :cite:`Hiraoka.Imagawa.Hashimoto.ea.2022` substitui o comitê por dropout e normalização de camadas em dois críticos. O CrossQ :cite:`Bhatt.Palenicek.Belousov.ea.2024` é a exceção: iguala o REDQ com apenas uma atualização por passo e sem redes-alvo; seu crítico usa normalização em lote e passa os pares estado-ação atuais e seguintes pela rede em um único lote, para que ambos compartilhem as mesmas estatísticas. O BRO :cite:`Nauman.Ostaszewski.Jankowski.ea.2024` amplia o crítico para uma rede residual larga com normalização de camadas e adiciona exploração otimista. O fio condutor em comum com a PQN é a normalização dentro do crítico.

<!--en:dbd6958e-->
A superestimação não é o único limite sobre a razão de atualização. :citet:`Nikishin.Schwarzer.DOro.ea.2022` descobriram que agentes treinados com altas razões de atualização sobreajustam seus primeiros dados e depois aprendem mal com os dados subsequentes — um viés de primazia —, e que reinicializar periodicamente as redes preservando o buffer de replay restaura a capacidade de aprendizado. Com essas reinicializações, a razão pode ser elevada muito além antes que os retornos parem de melhorar :cite:`DOro.Schwarzer.Nikishin.ea.2023`.

<!--en:4671e4cb-->
## Modelos, Imaginação e Busca

<!--en:ef7763ae-->
O planejador da :numref:`sec_model_based` gasta milhares de avaliações do modelo por passo real e só confia em seu modelo perto dos dados; os métodos a seguir usam um modelo aprendido de outras maneiras. O Dyna :cite:`Sutton.1990` o utiliza para imaginar transições extras para um aprendiz livre de modelo — exatamente como o modelo por contagem da :numref:`sec_qlearning` alimentando atualizações de Q-learning entre passos reais. O MBPO :cite:`Janner.Fu.Zhang.ea.2019` mantém curtos os rollouts imaginados, com poucos passos ramificando-se a partir de estados do buffer de replay, e os mistura aos lotes do ator-crítico suave, mantendo pequeno o erro cumulativo do modelo. O REDQ, visto no tópico anterior, igualou a eficiência amostral do MBPO sem usar modelo algum, sugerindo que grande parte do ganho do MBPO vinha de realizar mais atualizações por passo real.

<!--en:ae2866c9-->
O PETS :cite:`Chua.Calandra.McAllister.ea.2018` ajusta um comitê de redes probabilísticas e planeja por meio de amostras extraídas dele com o método da entropia cruzada. Os membros do comitê concordam onde os dados são densos e discordam fora dali, de modo que sua discordância sinaliza onde um plano não merece confiança. O Dreamer :cite:`Hafner.Pasukonis.Ba.ea.2025` aprende um modelo recorrente da dinâmica em um espaço latente aprendido, diretamente a partir de imagens, e treina seu ator e seu crítico inteiramente em trajetórias latentes imaginadas, com um único conjunto de hiperparâmetros em diversos domínios.

<!--en:4ca316a1-->
A busca combinada com um valor aprendido fecha o ciclo da :numref:`sec_model_based`. O AlphaZero :cite:`Silver.Schrittwieser.Simonyan.ea.2017,Silver.Hubert.Schrittwieser.ea.2018` realiza busca usando as regras do jogo como modelo e uma rede de valor nas folhas, destilando as escolhas da busca para a política. O MuZero :cite:`Schrittwieser.Antonoglou.Hubert.ea.2020` aprende um modelo que prevê apenas recompensas, valores e políticas — e não observações — e executa a busca dentro dele. O TD-MPC2 :cite:`Hansen.Su.Wang.2024` planeja em horizontes curtos dentro de um modelo latente e encerra cada plano com um valor aprendido.

<!--en:e1a51a38-->
Um modelo aprendido também ajuda quando não é possível coletar novos dados, desde que o aprendiz offline desconfie dele onde os dados são escassos. O MOPO :cite:`Yu.Thomas.Yu.ea.2020` e o MOReL :cite:`Kidambi.Rajeswaran.Netrapalli.ea.2020` penalizam recompensas imaginadas onde um comitê de modelos discorda: é o pessimismo da :numref:`sec_offline` aplicado a um modelo.

<!--en:ddb2a44d-->
## Métodos Offline em Larga Escala

<!--en:3e2199a9-->
A penalidade da :numref:`sec_offline` diminui com a raiz quadrada da contagem de um par estado-ação no registro histórico. Com ações contínuas, quase toda ação proposta por uma política aprendida tem contagem zero, de modo que os métodos profundos offline substituem essa contagem por algo que uma rede consiga estimar. Eles diferem naquilo que restringem:

<!--en:0812710f-->
| Método | O que restringe | Como |

<!--en:03f34a7b-->
| BCQ :cite:`Fujimoto.Meger.Precup.2019` | As ações que a política pode tomar | Um modelo gerador das ações registradas propõe candidatas, e a política escolhe entre elas |

<!--en:617d5a47-->
| CQL :cite:`Kumar.Zhou.Tucker.ea.2020` | Os valores | Um termo de perda reduz $Q$ nas ações da política e o eleva nas ações registradas |

<!--en:6727e182-->
| IQL :cite:`Kostrikov.Nair.Levine.2022` | Quais ações a atualização consulta | $V$ é ajustado a um expectil superior de $Q$ apenas sobre ações registradas, e a política é extraída por regressão ponderada pela vantagem |

<!--en:d4c9ebf6-->
| TD3+BC :cite:`Fujimoto.Gu.2021` | A distância da política aos dados | Um termo de clonagem é somado à perda do ator do TD3 |

<!--en:4facf895-->
Modelos de sequência condicionados ao retorno, a outra grande família, são discutidos na :numref:`sec_offline` juntamente com suas limitações.

<!--en:bb6913cb-->
A maioria desses métodos ajusta uma política gaussiana ou determinística, mas demonstrações humanas frequentemente não têm esse formato: operadores humanos resolvem a mesma tarefa de várias maneiras distintas, e uma única gaussiana ajustada a duas soluções tira a média entre elas, produzindo uma ação que ninguém tomou. Políticas por difusão :cite:`Chi.Feng.Du.ea.2023` clonam as demonstrações com os modelos geradores do :numref:`chap_diffusion`, capazes de representar múltiplos modos simultaneamente, e tornaram-se a forma padrão de clonagem de comportamento em robótica. Métodos offline adotam então um modelo desse tipo como política e o restringem em direção aos dados registrados como acima :cite:`Wang.Hunt.Zhou.2023`, muitas vezes seguidos pelo ajuste fino online descrito a seguir.

<!--en:136660bc-->
Muitas aplicações dispõem de um registro histórico e também podem coletar um pouco de dados novos. O Cal-QL :cite:`Nakamoto.Zhai.Singh.ea.2023` calibra os valores pessimistas para que nunca fiquem abaixo dos valores de uma política de referência, como a política coletora dos dados, eliminando a queda brusca de retorno que valores excessivamente baixos causariam no início do ajuste fino online. O RLPD :cite:`Ball.Smith.Kostrikov.ea.2023` pula o treinamento offline e executa um aprendiz off-policy online desde o início, sorteando metade de cada lote do registro histórico e usando os críticos normalizados vistos nos tópicos anteriores.

<!--en:9fa65a88-->
## Variantes de Pós-Treinamento

<!--en:f4229ff7-->
A :numref:`sec_rl_sequences` monta a atualização de pós-treinamento a partir do peso de grupo da :numref:`sec_baselines`, da razão cortada do PPO e da penalidade KL da :numref:`sec_regularized`, citando DAPO, Dr. GRPO e GSPO. Treinada na escala de modelos de raciocínio :cite:`Shao.Wang.Zhu.ea.2024,DeepSeekAI.2025`, essa atualização enfrentou problemas que a tarefa de um único token não revela, e cada variante responde a eles. O DAPO :cite:`Yu.Zhang.Zhu.ea.2025` também tira a média da perda sobre todos os tokens de um lote em vez de primeiro dentro de cada resposta — fazendo uma resposta longa pesar proporcionalmente ao seu comprimento — e modela a recompensa de respostas interrompidas pelo limite de comprimento. O Dr. GRPO :cite:`Liu.Chen.Li.ea.2025` atribui dois vieses às divisões que remove: dividir pelo comprimento da resposta reduz a penalidade por token de respostas erradas longas, incentivando o treinamento a alongá-las, e dividir pelo desvio padrão do grupo dá peso máximo aos prompts cujos grupos acertam quase tudo ou erram quase tudo. O GSPO :cite:`Zheng.Liu.Li.ea.2025` foi introduzido para estabilizar grandes modelos de mistura de especialistas, cujas razões por token são especialmente ruidosas.

<!--en:11549c34-->
Recompensas de processo mudam a origem do sinal de recompensa. :citet:`Lightman.Kosaraju.Burda.ea.2024` treinaram um modelo de recompensa com rótulos humanos sobre passos individuais de raciocínio, e ele avaliou soluções melhor do que um modelo treinado apenas nas respostas finais. Uma recompensa de processo aprendida atribui crédito próprio a cada passo, assim como fazem os valores de prefixo da :numref:`sec_rl_sequences`, trazendo consigo os erros exploráveis de uma recompensa aprendida medidos na :numref:`sec_regularized`.

<!--en:9d0a786d-->
## Além Deste Capítulo

<!--en:05b55ee2-->
Quatro hipóteses destes dois capítulos podem falhar na prática. Quando vários agentes aprendem simultaneamente, o ambiente de cada um inclui os demais e nada é estacionário; o autojogo combinado com busca alcançou nível sobre-humano no pôquer no-limit de dois jogadores :cite:`Brown.Sandholm.2017`. Quando o agente recebe observações parciais em vez do estado completo, a propriedade de Markov da :numref:`sec_mdp` falha e a política precisa de memória — uma rede recorrente ou um estado de crença sobre estados :cite:`Kaelbling.Littman.Cassandra.1998`. Quando as tarefas mudam, um agente pode aprender a se adaptar a uma nova tarefa em poucos episódios (meta-aprendizado) ou aprender subpolíticas que atuam por múltiplos passos junto com uma política superior que escolhe entre elas (aprendizado hierárquico). Quando as recompensas são tão esparsas que ações aleatórias quase nunca encontram uma, a exploração $\epsilon$-gulosa e um bônus de entropia exploram devagar demais, e o agente precisa buscar ativamente o que ainda não viu. Como uma rede não mantém contagens de visitas para converter no bônus da :numref:`sec_exploration`, métodos profundos as substituem por uma quantidade que uma rede consiga fornecer: a pseudocontagem de um modelo de densidade :cite:`Bellemare.Srinivasan.Ostrovski.ea.2016`, o erro de uma rede que prevê o próximo estado :cite:`Pathak.Agrawal.Efros.ea.2017` ou o erro em prever a saída de uma rede aleatória fixa :cite:`Burda.Edwards.Storkey.ea.2019`, somados à recompensa onde a experiência do agente é escassa. Alternativamente, o agente segue um membro sorteado aleatoriamente de um comitê de funções valor durante um episódio inteiro, aproveitando o fato de que os membros discordam onde há poucos dados :cite:`Osband.Blundell.Pritzel.ea.2016`. A visão geral de Murphy :cite:`Murphy.2025` examina essas quatro frentes.

<!--en:2619697c-->
## Textos de Referência, Benchmarks e Bases de Código

<!--en:a398a79c-->
Ao lado dos recursos fundamentais do :numref:`chap_reinforcement_learning` (incluindo as implementações em arquivo único da CleanRL :cite:`Huang.Dossa.Ye.ea.2022` e o catálogo de detalhes de implementação do PPO :cite:`Huang.Dossa.Raffin.ea.2022`), as referências a seguir acompanham seções específicas deste capítulo:

<!--en:4ec45e61-->
- Os capítulos 11 a 13 de Sutton e Barto :cite:`Sutton.Barto.2018` tratam do retorno $\lambda$ e dos traços de elegibilidade da :numref:`sec_actorcritic`, dos métodos ator-crítico construídos sobre eles e da tríade mortal da :numref:`sec_dqn`, discutindo o que pode ser demonstrado quando se abre mão de um de seus três ingredientes; o capítulo 8 desenvolve o Dyna e o planejamento com um modelo aprendido (:numref:`sec_model_based`).

<!--en:5ced3d7c-->
- O estudo controlado de :citet:`Engstrom.Ilyas.Santurkar.ea.2020` acompanha a :numref:`sec_ppo`: quando as escolhas em nível de código são igualadas, o PPO e o TRPO têm desempenho quase idêntico, mostrando que grande parte da vantagem prática do PPO vem de detalhes que sua função objetivo não menciona.

<!--en:13768bd2-->
- O [RL Baselines3 Zoo](https://github.com/DLR-RM/rl-baselines3-zoo) :cite:`Raffin.Hill.Gleave.ea.2021` disponibiliza hiperparâmetros ajustados por ambiente para o PPO (:numref:`sec_ppo`), a DQN (:numref:`sec_dqn`) e o SAC (:numref:`sec_sac`).

<!--en:79721658-->
- A biblioteca [rliable](https://github.com/google-research/rliable) :cite:`Agarwal.Schwarzer.Castro.ea.2021` fornece intervalos de confiança por bootstrap estratificado e perfis de desempenho para comparar execuções de RL profundo com poucas sementes.

<!--en:47df5cc5-->
- O artigo de revisão de :citet:`Levine.Kumar.Tucker.ea.2020` dá continuidade à :numref:`sec_offline`, partindo do diagnóstico tabular até os métodos profundos offline.

<!--en:8307001c-->
- [The RLHF Book](https://rlhfbook.com/) :cite:`Lambert.2026` desenvolve, na escala de modelos de linguagem completos, os métodos de pós-treinamento cuja atualização a :numref:`sec_regularized` e a :numref:`sec_rl_sequences` constroem.

<!--en:2c81a0f1-->
## Um Projeto

<!--en:99499977-->
A :numref:`sec_rl_sequences` monta a atualização de pós-treinamento e a aplica a um único grupo. Este projeto constrói o laço completo de treinamento ao redor dela e o confere com aquilo que o capítulo permite calcular de forma exata.

<!--en:01c88719-->
1. **A tarefa.** Use os quatro prompts da tarefa com verificador, respondidos com dois tokens de dígito como na :numref:`sec_rl_sequences`, de modo que `04`, `12`, `64` e `81` sejam as respostas corretas. A política é uma tabela de preferências para o dígito das dezenas por prompt e para o dígito das unidades por prompt e dígito das dezenas; a referência é uniforme.

<!--en:254869dd-->
2. **A atualização.** Estenda `grpo_step` para respostas de dois tokens. Para cada prompt, amostre um grupo de 16 respostas, armazene as log-probabilidades de seus tokens e padronize as recompensas dentro do grupo. Em seguida, execute $E$ épocas de subida de gradiente com tamanho de passo 1 sobre o objetivo substituto cortado por token com $\epsilon_{\textrm{clip}} = 0.2$, tomado em média sobre os tokens do grupo, menos $\beta$ vezes o termo $k_3$ da :numref:`sec_rl_sequences`; registre a fração cortada em cada época.

<!--en:f1987787-->
3. **As verificações.** Na primeira época, toda razão vale 1 e a fração cortada é zero; logo, com $E = 1$, a atualização coincide com o passo do REINFORCE com pesos padronizados por grupo.

<!--en:78a18370-->
4. **O critério de reutilização.** Com $\beta = 0$ e o mesmo tamanho de passo, quatro épocas por grupo devem atingir uma taxa de sucesso de 0.9 com cerca de metade das respostas amostradas necessárias para uma época, em todas as sementes que você testar, enquanto a fração cortada cresce da primeira para a quarta época.

<!--en:dd0af492-->
5. **O critério da penalidade.** Na tarefa com verificador de um único token e avaliador leniente da :numref:`sec_rl_sequences`, use o peso leave-one-out da :numref:`sec_baselines` e $\beta = 1/2$, treinando até a política estabilizar. Sob a perda $k_3$, a resposta evasiva deve manter cerca de metade da probabilidade em `8*8`, o maximizador do objetivo com a KL na direção oposta (exercício :exref:`ex_rl-sequences-kl-loss`); com a penalidade incorporada à recompensa, ela deve ficar abaixo de dois por cento, o ótimo inclinado. Explique por que o peso leave-one-out é necessário para obter esses dois números e o que a padronização por grupo mudaria.

<!--en:829dcf23-->
[Discussões](https://d2l.discourse.group/t/36873)
