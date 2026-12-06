<!--en:e79c11de-->
# Modelos de Espaço de Estados

<!--en:392d9d59-->
As redes recorrentes do :numref:`chap_rnn` leem texto um token após o outro e carregam o que leram em um *estado* de tamanho fixo. Gerar o milionésimo token custa, portanto, o mesmo que gerar o décimo. Os Transformers do :numref:`chap_transformers`, em contrapartida, guardam todos os tokens: responder a uma pergunta sobre um relatório longo retém uma chave e um valor para cada token do relatório (:numref:`sec_kv-cache`), de modo que tanto a memória quanto o trabalho por token crescem com o comprimento do contexto. Ainda assim, na :numref:`sec_gpt`, uma rede recorrente simples tão grande quanto o nosso GPT ficou para trás após os primeiros bytes de contexto e nunca mais alcançou o modelo de atenção. Uma rede recorrente melhor consegue fechar essa diferença, e a partir de qual comprimento o custo crescente da atenção começa a pesar?

<!--en:3f113345-->
Dois obstáculos se interpõem no caminho. Redes recorrentes clássicas atualizam seu estado de forma não linear, forçando o treinamento a avançar um passo de cada vez e deixando a maior parte da GPU ociosa. Além disso, um estado de tamanho fixo precisa esquecer e, portanto, escolher o que manter. As respostas vêm de três direções: portas da década de 1990 :cite:`Hochreiter.Schmidhuber.1997,Gers.Schmidhuber.Cummins.2000`, os sistemas dinâmicos lineares da teoria de controle :cite:`Kalman.1960`, trazidos ao aprendizado profundo como camadas treináveis :cite:`Gu.Dao.Ermon.ea.2020,Gu.Goel.Re.2022`, e a atenção sem softmax :cite:`Katharopoulos.Vyas.Pappas.ea.2020`. Elas convergem em camadas recorrentes que treinam em paralelo e calculam uma forma de atenção linear. Toda camada recorrente neste capítulo possui um estado, uma *atualização* que incorpora cada token e uma *leitura* que calcula a saída. Engenheiros de controle chamam tal sistema de *modelo de espaço de estados*; o título do capítulo emprega o nome nesse sentido amplo, ao passo que a :numref:`sec_ssm` o utiliza no sentido estrito de um sistema linear em tempo contínuo.

<!--en:f74c7bba-->
Começamos com portas, que permitem a uma rede aprender o que reter, e com o codificador-decodificador de 2014, cujo único vetor de estado cria um gargalo que podemos medir. Três mudanças tornam então o estado rápido e seletivo: uma atualização linear que pode ser avaliada em todas as posições em paralelo e cronometrada frente à atenção (:numref:`subsec_linear-recurrence-cost`); decaimentos em múltiplas escalas de tempo discretizados a partir do tempo contínuo; e tamanhos de passo dependentes da entrada que permitem a cada token decidir o quanto escreve e o quanto esquece. Estender o estado de um vetor para uma matriz transforma-o em uma memória associativa de pares chave–valor cuja capacidade podemos calcular e cuja regra de escrita podemos refinar com a regra delta. Por fim, intercalar algumas camadas de atenção completa restaura a recuperação exata que nenhum estado fixo possui — um padrão híbrido adotado por diversos modelos de linguagem em produção :cite:`Lieber.Lenz.Bata.ea.2024,Qwen.Team.2025`.

<!--en:dfa95979-->
Em uma primeira leitura, a :numref:`sec_seq2seq`, a dedução em tempo contínuo na :numref:`sec_ssm` e os algoritmos em blocos da :numref:`sec_matrix-state` e da :numref:`sec_deltanet` podem esperar. Pequenas tarefas sintéticas, cada uma projetada para isolar uma capacidade de memória, testam os mecanismos, e o benchmark de texto em nível de bytes da :numref:`sec_gpt` verifica o desempenho de cada misturador em linguagem.

<!--en:23491531-->
Modelos de Espaço de Estados e Arquiteturas Recorrentes Modernas<br>**recorrências com portas · varreduras associativas paralelas · SSMs estruturados e seletivos · memórias matriciais · regra delta · híbridos**

<!--en:6c404a39-->
::: {.slide title="O Dilema do Contexto Longo: Cache KV vs. Estado Fixo"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:083abb07-->
- **Atenção causal (cache KV $O(T)$):** armazena 4 KB/token ($8$ cabeças KV $\times 128$ fp16), chegando a **$512\text{ MB}$/camada** em $T = 128\text{K}$ com $O(T^2 d)$ FLOPs de pontuação.

<!--en:c82e955b-->
- **Estado recorrente (memória $O(1)$):** comprime o histórico em um estado fixo de **$2\text{ MB}$** (Mamba-2 em $d=4{,}096$), cruzando o cache KV em $T = 512$ tokens.

<!--en:89f54574-->
- **Questão central:** um estado $O(1)$ consegue treinar em paralelo em GPUs e igualar a recuperação de um Transformer?

<!--en:3e921c00-->
::: {.slide title="Dois Obstáculos para Modernizar Redes Recorrentes"}

<!--en:c93f079a-->
[Desafios Centrais]{.kicker}

<!--en:7a0f3109-->
- **Obstáculo 1 — profundidade sequencial $O(T)$:** o termo não linear $\tanh(\mathbf{W}_{\textrm{hh}}\mathbf{h}_{t-1})$ bloqueia o paralelismo em GPU; transições afins (§{sec_linear-recurrence}–§{num:sec_mamba}) executam em $O(\log_2 T)$ rodadas paralelas de varredura.

<!--en:d6715935-->
- **Obstáculo 2 — decaimento em vetor fixo:** um estado 1D $\mathbf{h}_t \in \mathbb{R}^d$ embaralha fatos; $\Delta_t$ em múltiplas escalas de tempo, estados matriciais $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ e a regra delta (§{sec_ssm}–§{num:sec_deltanet}) acrescentam endereçamento chave–valor.

<!--en:3508a84f-->
- **Visão unificadora de espaço de estados:** todo misturador possui um **estado**, uma **atualização de escrita** e uma **leitura**.

<!--en:ae20dcc7-->
::: {.slide title="Progressão Arquitetural ao Longo do Capítulo §{num:chap_modern_rnn}"}

<!--en:99e0030a-->
[Roteiro do Capítulo]{.kicker}

<!--en:11633585-->
- **De portas a varreduras lineares (§{sec_lstm}–§{num:sec_mamba}):** avança das portas sequenciais de LSTM/GRU e dos gargalos de Seq2Seq até varreduras paralelas com `minGRU`, `S4D` em múltiplas escalas de tempo e `Mamba` seletivo.

<!--en:2157051e-->
- **De vetores a memórias matriciais (§{sec_matrix-state}–§{num:sec_deltanet}):** expande o estado em uma matriz chave–valor por produto externo (`GLA`), refinada por correção de erro online com leitura antes da escrita (`GatedDeltaNet`).

<!--en:be69c8fa-->
- **Híbridos com atenção esparsa (§{sec_hybrids}):** intercala 1 camada de atenção completa a cada 3 camadas recorrentes para romper o teto de sobreposição de Welch.

<!--en:08af958d-->
::: {.slide title="Testes Sintéticos de Estresse e o Benchmark de Linguagem"}

<!--en:48261854-->
[Metodologia Empírica]{.kicker}

<!--en:37e19683-->
- **Cinco sondas direcionadas de capacidade:** recuperação com atraso (horizonte de meia-vida), inversão de cadeias (capacidade em bits/float), cópia seletiva ($\Delta_t$ dependente do token), recuperação associativa (limite de posto de Welch) e reassociação de chaves (apagamento pela regra delta).

<!--en:d775306c-->
- **Benchmark unificado de linguagem (`SeqLM`):** todo misturador de sequência é avaliado exatamente na mesma pilha residual pré-normalizada de 4 blocos no WikiText-103 em nível de bytes.

<!--en:5d26d31c-->
::: {.slide title="Como Navegar pelo Capítulo §{num:chap_modern_rnn}"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:778f6c8d-->
- **Linha arquitetural central:** siga **§{sec_lstm} (Portas)** $\to$ **§{sec_linear-recurrence} (Recorrências Lineares e Varreduras Paralelas)** $\to$ **§{sec_mamba} (SSMs Seletivos / Mamba)** $\to$ **§{sec_matrix-state}–§{num:sec_deltanet} (Memórias Matriciais e DeltaNet)** $\to$ **§{sec_hybrids} (Arquiteturas Híbridas)**.

<!--en:09476881-->
- **Fundamento histórico e da teoria da informação (§{sec_seq2seq}):** revisita o codificador-decodificador de 2014 e métricas de tradução (`chrF`, `BLEU`) para medir quão rapidamente um único vetor de estado satura conforme cresce o comprimento da entrada.

<!--en:303c4c1a-->
- **Deduções matemáticas que podem esperar na primeira leitura:** a discretização de retenção de ordem zero em tempo contínuo na **§{sec_ssm}** e os algoritmos em blocos semisseparáveis nas **§{sec_matrix-state}–§{num:sec_deltanet}**.

<!--en:8560637e-->
- **Comparações de código controladas:** todo misturador se conecta à mesma espinha dorsal residual pré-normalizada `SeqLM` com inicialização de LeCun, de modo que as diferenças refletem exclusivamente o misturador de sequência.

<!--en:8f6fc707-->
**A seguir (§{sec_lstm} Redes Recorrentes com Portas):** como portas sigmoides criam um caminho aprendido de decaimento elemento a elemento — e por que a inicialização do viés das portas decide se o treinamento descobre memória de longo alcance.
