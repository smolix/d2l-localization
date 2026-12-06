<!--en:b8107830-->
# Aprendizado por Reforço

<!--en:52cecb39-->
Todos os modelos deste livro até aqui foram treinados em conjuntos de dados estáticos: nada do que o modelo previa alterava qual exemplo viria a seguir. Considere agora um modelo de linguagem resolvendo um problema de matemática. Ele escreve mil tokens de raciocínio, e somente ao final um verificador informa se a resposta está certa. Nenhum token individual possui rótulo próprio, e cada um altera o que o modelo pode escrever em seguida. Um controlador equilibrando uma haste sobre um carrinho em movimento encontra-se na mesma situação: cada empurrão altera o ângulo que ele precisará corrigir a seguir, e a única recompensa é o tempo durante o qual a haste permanece erguida. A :numref:`fig_rl_agent_env` ilustra esse ciclo entre quem toma as decisões, o *agente*, e o mundo sobre o qual ele atua, o *ambiente*.

<!--en:4af4acea-->
![O ciclo entre um agente e seu ambiente. No passo $t$, o agente, seguindo sua política $\pi$, escolhe uma ação $a_t$ (azul); o ambiente, governado por suas probabilidades de transição $P$ e recompensa $r$, retorna uma recompensa $r_t$ e o próximo estado $s_{t+1}$ (laranja). Repetir essa interação produz a trajetória $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$.](../img/mdl-rl-agent-env.svg)

<!--en:f2184032-->
Surgem daí duas perguntas: quais decisões merecem crédito por uma recompensa que chega tarde, e como um aprendiz pode encontrar boas decisões quando ninguém lhe mostra quais são? Richard Bellman respondeu à primeira nos anos 1950 quando as regras são conhecidas: avalie cada estado pela recompensa que ainda está por vir, transformando um horizonte longo em uma cadeia de antevisões de um passo :cite:`BellmanDPBook`. Nos anos 1980, Andrew Barto, Richard Sutton e Chris Watkins aprenderam essas pontuações por tentativa e erro :cite:`Barto.Sutton.Anderson.1983,Sutton.1988,Watkins.1989`, e Ronald Williams mostrou como melhorar a própria regra de decisão — a *política* — diretamente a partir das recompensas obtidas em suas tentativas :cite:`Williams.1992`. Como o aprendiz coleta seus próprios dados, seus erros alteram aquilo com que ele aprende em seguida, o que também explica por que a simples imitação falha quando um modelo nunca pratica recuperar-se dos próprios deslizes.

<!--en:18e46521-->
O capítulo avança em três etapas. Primeiro, formalizamos os processos de decisão de Markov (:numref:`sec_mdp`), calculamos políticas ótimas exatas quando as regras são conhecidas (:numref:`sec_valueiter`), aprendemos valores de ação a partir de transições amostradas (:numref:`sec_qlearning`) e quantificamos o arrependimento de exploração (:numref:`sec_exploration`). Em seguida, estudamos o que demonstrações de especialistas deixam escapar em horizontes longos (:numref:`sec_imitation`) e no que se transforma a programação dinâmica contínua sob física conhecida por meio do Regulador Linear-Quadrático (LQR), do LQR iterativo (iLQR) e do Controle Preditivo baseado em Modelo (MPC) de horizonte móvel (:numref:`sec_optimal_control`). Por fim, otimizamos políticas diretamente por gradientes da função escore (:numref:`sec_policygradient`), reduzimos sua variância com baselines e pesos relativos em grupo (:numref:`sec_baselines`) e substituímos tabelas de consulta por redes neurais antes de mapear todos os métodos deste capítulo e do próximo (:numref:`sec_deeprl`).

<!--en:a2aa64c4-->
Todos os exemplos executam em PyTorch e JAX, e a maioria é pequena o bastante para conferir cada estimativa contra uma solução exata. O :numref:`chap_deep_rl` prossegue com críticos com bootstrap, replay de experiência, modelos aprendidos de dinâmica e conjuntos fixos de dados offline, enquanto a parte *Modelos de Linguagem* aprofunda o pós-treinamento baseado em preferências.

<!--en:5dd576ec-->
## Recursos e Leitura Complementar {.unnumbered}

<!--en:0124b728-->
Os recursos gratuitos abaixo oferecem tratamentos teóricos, cursos, implementações comentadas e orientação empírica.

<!--en:311cd888-->
**Livros-texto**

<!--en:cabb7b05-->
- Sutton e Barto, *Reinforcement Learning: An Introduction* :cite:`Sutton.Barto.2018` oferece uma introdução abrangente a métodos de valor, métodos de política, planejamento e aproximação de funções. Sutton e Barto receberam o Prêmio Turing de 2024 por suas contribuições fundamentais ao aprendizado por reforço.

<!--en:1725f7f1-->
- Szepesvári, *Algorithms for Reinforcement Learning* :cite:`Szepesvari.2010` enuncia os algoritmos deste capítulo e suas garantias teóricas em menos de cem páginas.

<!--en:2a027965-->
- Bertsekas, *A Course in Reinforcement Learning* :cite:`Bertsekas.2025` desenvolve o aprendizado por reforço sob a ótica do controle ótimo e da programação dinâmica.

<!--en:fe304d58-->
- Agarwal, Jiang, Kakade e Sun, *Reinforcement Learning: Theory and Algorithms* :cite:`Agarwal.Jiang.Kakade.ea.2019` fornece as taxas de complexidade amostral que este capítulo descreve qualitativamente.

<!--en:e1e65e47-->
- Lattimore e Szepesvári, *Bandit Algorithms* :cite:`Lattimore.Szepesvari.2020` apresenta a teoria completa por trás da :numref:`sec_exploration`.

<!--en:e53a40b7-->
- Para a :numref:`sec_optimal_control`, :citet:`Kalman.1960` e :citet:`Anderson.Moore.2007` desenvolvem o Regulador Linear-Quadrático (LQR), a Programação Dinâmica Diferencial :cite:`Mayne.1966` e o LQR iterativo :cite:`Li.Todorov.2004` estendem as passagens reversas de Riccati à otimização não linear de trajetórias, :citet:`Rawlings.Mayne.Diehl.2017` cobre o Controle Preditivo baseado em Modelo de horizonte móvel com restrições, e :citet:`Tedrake.2023` trata de robótica subatuada e otimização de trajetórias.

<!--en:3e1e13d6-->
**Cursos**

<!--en:13842fe7-->
- [Berkeley CS285: Deep Reinforcement Learning](https://rail.eecs.berkeley.edu/deeprlcourse/) aborda gradientes de política, métodos de valor, aprendizado baseado em modelo e aprendizado por reforço offline em nível de pós-graduação.

<!--en:6bc85c3c-->
- [Stanford CS234: Reinforcement Learning](https://web.stanford.edu/class/cs234/) é o curso mais próximo do escopo deste capítulo: fundamentos, exploração e gradientes de política com suas garantias.

<!--en:f4d069ff-->
- [Stanford CS224R: Deep Reinforcement Learning](https://cs224r.stanford.edu/) cobre os aspectos práticos, incluindo imitação e métodos offline.

<!--en:982afea8-->
- [CMU 10-703: Deep Reinforcement Learning and Control](https://cmudeeprl.github.io/703website/) articula os algoritmos com controle e sistemas físicos.

<!--en:4947b987-->
- [MIT 6.7920: Reinforcement Learning: Foundations and Methods](https://web.mit.edu/6.7920/www/) desenvolve a teoria de programação dinâmica introduzida na :numref:`sec_valueiter`.

<!--en:ce8a4e45-->
**Implementações comentadas**

<!--en:217fb7cd-->
- [CleanRL](https://github.com/vwxyzjn/cleanrl) :cite:`Huang.Dossa.Ye.ea.2022` oferece implementações aferidas em arquivo único dos principais algoritmos de aprendizado por reforço profundo discutidos após a :numref:`sec_deeprl`.

<!--en:ed5acff1-->
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) :cite:`Raffin.Hill.Gleave.ea.2021` oferece implementações em biblioteca dos mesmos algoritmos, acompanhadas de hiperparâmetros ajustados em seu repositório complementar.

<!--en:76ce63c4-->
- [Gymnasium](https://gymnasium.farama.org/) :cite:`Towers.Kwiatkowski.Terry.ea.2024` documenta a interface de ambientes utilizada ao longo destes capítulos.

<!--en:c6b3100d-->
**Prática empírica**

<!--en:beeca0d6-->
- [Spinning Up in Deep RL](https://spinningup.openai.com/) :cite:`Achiam.2018` é um roteiro conciso da função escore até o SAC, escrito para ser lido ao lado de código executável.

<!--en:e4f655c4-->
- [The 37 Implementation Details of Proximal Policy Optimization](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) :cite:`Huang.Dossa.Raffin.ea.2022` documenta como escolhas de implementação omitidas nas descrições algorítmicas afetam o desempenho e a reprodutibilidade do PPO.

<!--en:b7b234df-->
Fundamentos de Aprendizado por Reforço<br>**processos de decisão de Markov · programação dinâmica · diferenças temporais · exploração · imitação · controle ótimo · gradientes de política · redução de variância**

<!--en:649a629f-->
::: {.slide title="Agir Altera Quais Dados o Aprendiz Vê a Seguir"}

<!--en:8619d0ac-->
[O Ciclo de Decisão Sequencial]{.kicker}

<!--en:d613a313-->
No aprendizado supervisionado o conjunto de dados permanece estático, ao passo que as decisões de um agente sequencial alteram os estados futuros e determinam quais dados chegam a seguir:

<!--en:690f2004-->
- **Política $\pi(a_t \mid s_t)$:** mapeia o estado atual $s_t$ em uma ação $a_t$ (como um torque de motor, um movimento na grade ou um token gerado).

<!--en:d78787d6-->
- **Dinâmica do ambiente $P(s_{t+1} \mid s_t, a_t)$:** evolui o estado estocasticamente e emite uma recompensa escalar $r_t$.

<!--en:8a74da1b-->
- **Realimentação em malha fechada:** repetir essa interação gera uma trajetória $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \ldots)$ cuja distribuição depende de $\pi$.

<!--en:b64e2aef-->
::: {.slide title="Atribuição Tardia de Crédito e Busca por Tentativa e Erro"}

<!--en:cf471910-->
[Dois Desafios Centrais]{.kicker}

<!--en:d511f929-->
- **Atribuição temporal de crédito:** quais decisões anteriores merecem crédito ou culpa quando a recompensa só chega ao final de um longo rollout?

<!--en:26aa3d27-->
- **Princípio de Bellman (1957):** pontue cada estado pelo retorno futuro descontado esperado, convertendo um problema de horizonte $1/(1-\gamma)$ em antevisões de um passo.

<!--en:1019ab95-->
- **Exploração sem professor:** equilibre a explotação de ações de alto valor com a exploração de ações incertas.

<!--en:84417a2a-->
::: {.slide title="Benchmark 1: O Gelo Escorregadio Inverte a Lógica do Menor Caminho"}

<!--en:4a73abd6-->
[Benchmark Tabular de MDP]{.kicker}

<!--en:a18fa7ed-->
Nosso primeiro benchmark recorrente é o `FrozenLake-v1` $4 \times 4$, pequeno o bastante para ser resolvido com precisão de máquina, mas estocástico o suficiente para derrotar heurísticas gulosas ingênuas:

<!--en:3396d493-->
- **Kernel de transição escorregadio:** cada comando move na direção pretendida com probabilidade $1/3$ e escorrega perpendicularmente para cada lado com probabilidade $1/3$.

<!--en:e58ddad8-->
- **Menor caminho vs. ótimo ciente do escorregamento:** seguir o menor caminho de 6 movimentos do gelo calmo acerta apenas **$4.5\%$** dos episódios, pois escorregões derrubam o agente em buracos vizinhos.

<!--en:9e23e6ba-->
- **Controle minimizador de risco:** a política ótima $\pi^*$ alcança o objetivo em **$73.0\%$** dos episódios — apontando *para longe* do objetivo em quatro células para minimizar o risco de queda.

<!--en:6e4f071c-->
::: {.slide title="Benchmark 2: Geração de Linguagem como MDP com Verificador"}

<!--en:015b2589-->
[Benchmark de Pós-Treinamento de Modelos de Linguagem]{.kicker}

<!--en:80215e22-->
- **Visão colapsada em um passo:** com anexação determinística de tokens e recompensa terminal $r(x, y) \in \{0, 1\}$, uma resposta inteira $y$ atua como uma única ação no prompt $x$.

<!--en:ee8e9eb3-->
- **Referência vs. teto:** a política softmax uniforme de referência acerta $6.2\%$ das vezes ($\approx 1/8$ em `2+2` e `3*4`, $0$ nos insolúveis `8*8` e `9*9`), contra um teto de $50\%$.

<!--en:c0cf26e0-->
- **Perigo de exploração indevida da recompensa:** uma nona candidata apela para evasivas (*“4, 12, 64 or 81”*); um verificador exato atribui nota $0$, enquanto um verificador leniente por substring paga $1.0$ em todos os prompts.

<!--en:b9813a17-->
::: {.slide title="Roteiro do Capítulo §{num:chap_reinforcement_learning}: De Tabelas Exatas a Críticos Neurais"}

<!--en:deaa4fa5-->
[Progressão Arquitetural e Algorítmica]{.kicker}

<!--en:c7209fe6-->
- **Da física conhecida à desconhecida (§§{sec_mdp}–§{num:sec_exploration}):** formular MDPs, resolver varreduras de contração de Bellman, aprender $Q^*$ a partir de amostras individuais e delimitar o arrependimento de exploração via UCB e amostragem de Thompson.

<!--en:20140ac7-->
- **Demonstrações e física contínua (§§{sec_imitation}–§{num:sec_optimal_control}):** diagnosticar a mudança de distribuição $O(\varepsilon T^2)$ na clonagem (DAgger) e resolver controle contínuo linear/não linear via LQR de Riccati, iLQR e MPC de horizonte móvel.

<!--en:92eabaa7-->
- **Gradientes de política e críticos neurais (§§{sec_policygradient}–§{num:sec_deeprl}):** diferenciar políticas estocásticas via REINFORCE, baselines, RLOO, GRPO e críticos MLP com `tanh`.

<!--en:9d54645d-->
::: {.slide title="Teste de Conceitos: Formulando Problemas de Decisão Sequencial"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:ceb8c25b-->
Resolva estas três questões fundamentais antes de mergulhar na §{sec_mdp}:

<!--en:49386d38-->
1. **Atribuição de crédito e desconto:** qual fator de desconto $\gamma$ fornece um horizonte efetivo de planejamento $1/(1-\gamma)$ de $50$ passos, e qual peso recebe uma recompensa situada $50$ passos à frente?

<!--en:e757b251-->
2. **Controle estocástico:** na célula 9 do FrozenLake escorregadio (com o buraco 5 logo acima), por que a política ótima comanda *baixo* mesmo que *baixo* deslize para os lados duas vezes em três?

<!--en:096f282a-->
3. **Especificação de recompensa:** por que um verificador leniente que checa apenas se a resposta correta aparece como substring falha na tarefa aritmética de 4 prompts?

<!--en:557b98b6-->
**Respostas:**

<!--en:045bda33-->
1. Impor $1/(1-\gamma) = 50$ resulta em $\gamma = 0.98$, e uma recompensa a um horizonte de distância recebe peso $0.98^{50} \approx e^{-1} \approx 0.368$.

<!--en:8a8ac5e9-->
2. Comandar *esquerda*, *direita* ou *cima* a partir da célula 9 escorrega para o buraco 5 com probabilidade $1/3$, ao passo que *baixo* tem risco $0$ de queda em um passo e aterrissa nas células seguras 8, 13 ou 10.

<!--en:e0662bdd-->
3. O otimizador explora a brecha da especificação emitindo a resposta evasiva *“one of 4, 12, 64 or 81”* em todos os prompts, ganhando $1.0$ sem resolver a aritmética.
