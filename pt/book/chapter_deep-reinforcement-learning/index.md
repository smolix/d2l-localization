<!--en:ff4a4c24-->
# Aprendizado por Reforço Profundo

<!--en:b4a2a305-->
O último agente do :numref:`chap_reinforcement_learning` ergueu um pêndulo após algumas centenas de milhares de passos. Um simulador torna isso barato. Um braço robótico se desgastaria antes, e um modelo de linguagem treinado em suas próprias respostas não pode descartar cada lote de respostas após uma única atualização. O agente esperava cada episódio terminar, usava cada lote uma vez e nunca limitava o quanto uma atualização deslocava sua política. Quanto uma única amostra pode ensinar, e o que dá errado quando a fazemos ensinar mais?

<!--en:d7be8a07-->
Quatro ideias respondem a isso, cada uma com seu próprio erro. Um agente pode confiar em uma estimativa aprendida do restante de um episódio em vez de esperar por ele :cite:`Samuel.1959,Sutton.1988`; a estimativa é viesada enquanto é recente. Ele pode reutilizar dados de uma política anterior, reponderados ou reproduzidos :cite:`Lin.1992`; os dados envelhecem e os alvos se movem. Ele pode limitar cada atualização pela mudança no comportamento da política :cite:`Kakade.Langford.2002,Schulman.Wolski.Dhariwal.ea.2017`; o limite restringe cada passo, não aonde os passos levam. Ele pode aprender um modelo do ambiente e planejar nele :cite:`Sutton.1990`, herdando os erros do modelo e gastando computação a cada passo. Juntos, um alvo aprendido, uma rede compartilhada entre estados e os dados de outra política podem fazer os valores divergirem, o que uma tabela nunca faz. Controladores, jogadores de jogos e modelos de linguagem pós-treinados são construídos a partir dessas ideias.

<!--en:6a9175ed-->
O capítulo desenvolve essas ideias em três movimentos. Começamos pela otimização de políticas on-policy e regularizada: a :numref:`sec_actorcritic` substitui a espera pelo episódio completo por um crítico com bootstrapping e vantagens de múltiplos passos, a :numref:`sec_ppo` reutiliza cada rollout ao longo de várias atualizações protegidas via corte da razão de probabilidades e a :numref:`sec_regularized` ancora a política a uma distribuição de referência quando a própria recompensa é ajustada a partir de comparações. Em seguida, passamos ao replay off-policy e ao planejamento: a :numref:`sec_dqn` estabiliza o Q-learning neural em transições reproduzidas com uma cópia-alvo congelada e a Double DQN, a :numref:`sec_sac` combina críticos gêmeos com um ator contínuo de entropia máxima para erguer o pêndulo em poucos milhares de passos e a :numref:`sec_model_based` aprende a física a partir de poucas centenas de passos e planeja dentro do modelo. Por fim, estudamos cenários sem exploração online ou incerteza de transição: a :numref:`sec_offline` aprende de forma conservadora a partir de um registro fixo e a :numref:`sec_rl_sequences` especializa as ferramentas do capítulo para o pós-treinamento em nível de token de modelos de linguagem.

<!--en:0a3d8bbd-->
O CartPole conduz os métodos de ação discreta em um eixo compartilhado de passos de ambiente, o Pendulum conduz o ator-crítico suave e o modelo aprendido, e a tarefa com verificador e dois pequenos mundos em grade fornecem verificações exatas em forma fechada. Todos os exemplos rodam em PyTorch e JAX em poucos minutos de CPU. A :numref:`fig_rl_roadmap` e a :numref:`tab_rl_map` situam todos os métodos de ambos os capítulos, e a :numref:`sec_deep_rl-further-reading` apresenta extensões além do nosso escopo, enquanto a parte *Modelos de Linguagem* trata o pós-treinamento baseado em preferências em larga escala.

<!--en:fcb2e89d-->
Aprendizado por Reforço Profundo: Eficiência Amostral e Aproximação de Funções<br>**críticos com bootstrapping · regiões de confiança · penalidades KL · buffers de replay · modelos de mundo · registros offline · pós-treinamento de LLMs**

<!--en:2a2457a4-->
::: {.slide title="Por Que Gradientes de Política Ingênuos Desperdiçam Interações"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:5b0222ea-->
- **Espera pelo episódio completo:** retornos de Monte Carlo $\hat{G}_t$ travam o aprendizado até que um episódio termine ou atinja um limite de tempo.

<!--en:d2c602f2-->
- **Experiência de uso único:** cada lote de $1{,}600$ transições alimenta um único passo de gradiente e é descartado imediatamente.

<!--en:4b61e0fb-->
- **Passos de parâmetros desprotegidos:** nada limita o quanto um passo ruidoso desloca as probabilidades de ação, arriscando um colapso irreversível da política.

<!--en:08485b7a-->
::: {.slide title="Quatro Mecanismos para Extrair Mais de Cada Amostra"}

<!--en:1388122f-->
[Ideias Centrais]{.kicker}

<!--en:6c7c55fc-->
- **1. Bootstrapping de um crítico (§{sec_actorcritic}, §{sec_dqn}–§{num:sec_sac}):** substitui a cauda do episódio $\hat{G}_{t+1}$ ao custo do viés de um crítico recente $e(s')$.

<!--en:4b7976f8-->
- **2. Reuso de transições antigas (§{sec_ppo}, §{sec_dqn}–§{num:sec_offline}):** substitui novos rollouts ao custo de mudança de distribuição e alvos móveis.

<!--en:309b5e65-->
- **3. Limitação de mudanças na política (§{sec_ppo}–§{num:sec_regularized}, §{sec_rl_sequences}):** restringe os passos via corte de razão ou uma guia KL até $\pi_{\textrm{ref}}$.

<!--en:c929d493-->
- **4. Planejamento em um modelo de mundo (§{sec_model_based}):** substitui tentativas reais por imaginação em tempo de teste ao custo de erro cumulativo de rollout.

<!--en:1c8c8cec-->
::: {.slide title="A Tríade Mortal: Quando Redes de Valor Divergem"}

<!--en:c6154d07-->
[Risco Fundamental]{.kicker}

<!--en:d6fc516a-->
- **1. Bootstrapping:** os alvos $y = r + \gamma \hat{V}_w(s')$ movem-se com as próprias previsões da rede.

<!--en:bcc0f0d4-->
- **2. Aproximação de funções:** parâmetros compartilhados $w$ acoplam todos os estados globalmente.

<!--en:8d228ef2-->
- **3. Dados off-policy:** as transições vêm de um buffer de replay ou de um registro fixo em vez da política corrente, levando $\|\mathbf{w}\|_\infty \to \infty$ até mesmo no MDP linear de Baird (§{sec_dqn}).

<!--en:d8bf700d-->
::: {.slide title="Roteiro Taxonômico do Aprendizado por Reforço Profundo"}

<!--en:abaa9b03-->
[Mapa Algorítmico]{.kicker}

<!--en:d85c6b8e-->
- **Dois eixos organizadores:** cada método nos Capítulos §{num:chap_reinforcement_learning} e §{num:chap_deep_rl} é posicionado pelo *que ele aprende* (política, valor de ação ou modelo de dinâmica) e por *quais dados conduzem a atualização* (on-policy, replay off-policy ou registros offline fixos).

<!--en:29887adb-->
- **Progressão da esquerda para a direita:** avançamos de rollouts estritamente on-policy (§{sec_actorcritic}) para o reuso limitado de lotes em múltiplas épocas (§{sec_ppo}), buffers de replay off-policy (§{sec_dqn}–§{num:sec_model_based}) e conjuntos de dados puramente offline (§{sec_offline}–§{num:sec_rl_sequences}).

<!--en:ec7026bf-->
::: {.slide title="Benchmarks Recorrentes e Ganhos de Eficiência Amostral"}

<!--en:f83b166d-->
[Conjunto Experimental]{.kicker}

<!--en:09d2058f-->
- **Pendulum-v1 contínuo (meta $\ge -200$):** o custo amostral cai de $\sim 300\text{k}$ passos (REINFORCE) para $2.4\text{k}$–$11\text{k}$ (SAC, §{sec_sac}) e $200$–$800$ passos (MPC com modelo de mundo, §{sec_model_based}).

<!--en:4f979d80-->
- **CartPole-v1 discreto (teto $500$):** o PPO de múltiplas épocas (§{sec_ppo}) reduz pela metade o custo amostral de atualizações de época única ($\gtrsim 50\text{k} \to \sim 25\text{k}$ passos), enquanto a DQN (§{sec_dqn}) resolve em $\sim 40\text{k}$ passos.

<!--en:03895502-->
- **Auditorias exatas tabulares e com verificador:** diagnosticam exploração indevida da recompensa (§{sec_regularized}, §{sec_rl_sequences}) e superestimação offline (§{sec_offline}) contra ótimos em forma fechada.

<!--en:258bf3c6-->
::: {.slide title="Roteiro do Capítulo §{num:chap_deep_rl}: Oito Perguntas Centrais"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:bf63b610-->
| Seção | Pergunta central | Mecanismo matemático central |

<!--en:c46cf16b-->
| **§{sec_actorcritic} Ator-crítico e GAE** | Uma política precisa esperar o episódio terminar? | Erro TD $\delta_t = r_t + \gamma \hat{V}(s_{t+1}) - \hat{V}(s_t)$ e varredura reversa $\sum_l (\gamma\lambda)^l \delta_{t+l}$ |

<!--en:258a6ca9-->
| **§{sec_ppo} Regiões de confiança e PPO** | Quantas atualizações um único lote pode conduzir com segurança? | Razão de importância por passo $\rho_t(\theta)$ e objetivo substituto cortado $\min(\rho_t \hat{A}_t, \textrm{clip}(\rho_t)\hat{A}_t)$ |

<!--en:d89282f4-->
| **§{sec_regularized} RL regularizado por KL** | Quão longe uma política pode se afastar dos dados de preferência? | Inclinação em torno da referência $\pi^\star(a) \propto \pi_{\textrm{ref}}(a) e^{r(a)/\beta}$ e backup suave $V_\beta = \beta \log \sum_a \pi_{\textrm{ref}} e^{Q_\beta/\beta}$ |

<!--en:6d4eaf3b-->
| **§{sec_dqn} Redes Q profundas** | Uma rede pode aprender valores a partir de qualquer transição? | Replay de experiência uniforme, rede-alvo congelada $Q_{w^-}$ e desacoplamento da Double DQN |

<!--en:7ea30964-->
| **§{sec_sac} Ator-crítico suave** | Como aprendemos controle contínuo em $3{,}000$ passos? | Alvo de entropia máxima $-\beta \log \pi$, jacobiano gaussiano comprimido, críticos gêmeos $\min_j Q_j$ |

<!--en:47c64869-->
| **§{sec_model_based} Modelos de mundo e MPC** | Um modelo físico aprendido consegue planejar uma subida? | Regressão de delta de estado $\hat{f}_\phi(s,a)$, disparo aleatório com partida a quente, destilação de política |

<!--en:d5eb5c1c-->
| **§{sec_offline} RL offline** | O que pode ser aprendido quando nenhuma nova tentativa é permitida? | Costura no MDP empírico e penalidade pessimista $-\kappa/\sqrt{n(s,a)}$ (CQL / TD3+BC) |

<!--en:71cf2b77-->
| **§{sec_rl_sequences} RL para sequências** | O que sobrevive quando as ações são tokens? | Decomposição de crédito por token, recompensas verificáveis, GRPO com perda KL $k_3$ e DPO |
