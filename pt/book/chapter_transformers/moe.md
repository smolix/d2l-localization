<!--en:34366326-->
# Mistura de Especialistas (MoE)

<!--en:24e56bf8-->
Em um Transformer denso (:numref:`sec_scaling-laws`), cada token utiliza todos os parâmetros: dobrar a capacidade do modelo $N \approx 12 L d^2$ dobra o custo de treinamento ($6 N$ FLOPs/token) e dobra a computação de inferência ($2 N$ FLOPs/token). Podemos aumentar a capacidade de parâmetros armazenados $N_{\textrm{total}}$ de um modelo sem aumentar os parâmetros ativos $N_{\textrm{active}}$ executados por token?

<!--en:bd9da652-->
Lembre-se da :numref:`sec_transformer-block` de que a rede *feed-forward* concentra dois terços dos parâmetros de um bloco denso ($8 d^2$ de $12 d^2$) e atua **por posição** em cada vetor de token $\mathbf{x} \in \mathbb{R}^d$ de forma independente. Uma camada de **Mistura Esparsa de Especialistas (MoE)** :cite:`Jacobs.Jordan.Nowlan.ea.1991,Shazeer.Mirhoseini.Maziarz.ea.2017,Lepikhin.Lee.Xu.ea.2021,fedus2022switch` explora essa independência (:numref:`fig_moe-layer`): ela substitui a FFN única do bloco por um banco de $E$ **especialistas** FFN paralelos $\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\}$ e utiliza um **roteador** linear leve $\mathbf{W}_r \in \mathbb{R}^{d \times E}$ para despachar cada token $\mathbf{x}$ apenas aos seus top-$k$ especialistas ($1 \le k \ll E$).

<!--en:248a3558-->
## Computação Condicional: Parâmetros Armazenados vs. Ativos

<!--en:aa179bba-->
Em um Transformer MoE de $L$ camadas no qual cada bloco possui parâmetros de atenção $P_{\textrm{attn}}$, $E$ especialistas SwiGLU roteados de largura intermediária $w$ ($P_{\textrm{exp}} = 3 d w$ parâmetros por especialista) e $E_{\textrm{shared}}$ especialistas compartilhados sempre ativos :cite:`Dai.Deng.Zhao.ea.2024`, todos os $E + E_{\textrm{shared}}$ especialistas precisam ficar armazenados na memória ($N_{\textrm{total}}$), mas cada token executa apenas $k + E_{\textrm{shared}}$ especialistas ($N_{\textrm{active}}$):

<!--en:85cc1f35-->
Observe como $N_{\textrm{total}}$ e $N_{\textrm{active}}$ governam diferentes recursos do sistema:

<!--en:da877742-->
- **FLOPs por token (treinamento e prefill)** escalam com **$N_{\textrm{active}}$** ($C_{\textrm{train}} \approx 6 N_{\textrm{active}} D$).

<!--en:ba734586-->
- **Capacidade de VRAM** escala com **$N_{\textrm{total}}$**, pois todos os $E$ especialistas precisam residir na memória do dispositivo.

<!--en:df01466a-->
- **Largura de banda na decodificação em lote:** em tamanho de lote $B = 1$, um token transfere da HBM apenas $k$ especialistas ($N_{\textrm{active}}$ bytes de pesos). Ao longo de um lote de $B$ tokens, contudo, tokens diferentes ativam especialistas diferentes: assim que $B \gg E / k$, quase todos os $E$ especialistas são acionados por pelo menos um token do lote, de modo que cada passo de decodificação transfere quase **$N_{\textrm{total}}$** bytes de pesos da HBM enquanto executa $2 B N_{\textrm{active}}$ FLOPs.

<!--en:eb75457c-->
## Uma Camada de Mistura de Especialistas

<!--en:3e736b30-->
### Roteamento Top-$k$

<!--en:6534e9aa-->
Para cada token $\mathbf{x} \in \mathbb{R}^d$, o roteador calcula probabilidades $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$, seleciona o conjunto $T(\mathbf{x}) \subset \{1, \dots, E\}$ dos $k$ especialistas com maior pontuação, mantém suas probabilidades brutas como pesos, $g_e(\mathbf{x}) = p_e(\mathbf{x})$ (renormalizá-las sobre $T(\mathbf{x})$ deixaria um roteador top-1 sem gradiente; Exercício :exref:`ex_moe-router-gradient`), e forma a soma ponderada:

<!--en:2c19b664-->
![Uma camada de mistura de especialistas com oito especialistas, dos quais dois ficam ativos por token. O roteador pontua todos os especialistas. Os dois especialistas mais prováveis executam, e suas saídas são ponderadas pelas respectivas probabilidades e somadas. Os outros seis especialistas ficam armazenados, mas não realizam trabalho para este token.](../img/mdl-transformers-moe.svg)

<!--en:5ed65233-->
### Despachando Tokens para Buffers de Especialistas de Capacidade Fixa

<!--en:307a0d85-->
Em treinamento compilado ou distribuído, cada especialista $e \in \{1, \dots, E\}$ pré-aloca um buffer fixo com capacidade de $S = \lceil \gamma \cdot n k / E \rceil$ posições para um lote de $n$ tokens, em que $n k / E$ é a carga perfeitamente equilibrada por especialista e $\gamma \ge 1$ é o **fator de capacidade** ($\gamma = E$ desativa descartes ao definir $S = n k$). Se mais de $S$ atribuições token–especialista forem enviadas ao especialista $e$, as atribuições excedentes são **descartadas** (contribuindo zero na :eqref:`eq_moe-layer`, de modo que esses tokens seguem apenas pela conexão residual do bloco ao redor). A :numref:`fig_mdl-transformers-moe-capacity` acompanha seis tokens ao longo desse despacho.

<!--en:2f9ece0f-->
![Despachando seis tokens para quatro especialistas, top-2 cada, com fator de capacidade $\gamma = 1.25$, resultando em $S = 4$ posições por especialista. As atribuições entram na fila de cada especialista na ordem dos tokens. A quinta e a sexta atribuições ao especialista 1 excedem suas $S$ posições e são descartadas, de modo que os tokens 5 e 6 recebem apenas seu segundo especialista. Um token cujas atribuições sejam todas descartadas preserva apenas sua conexão residual.](../img/mdl-transformers-moe-capacity.svg)

<!--en:95562f67-->
`MoELayer` implementa o roteador, o despacho em buffers de $S$ posições e a regra de descarte:

<!--en:1c2d7f25-->
Dois pequenos utilitários, `moe_layers(model)` e `active_params(model)`, coletam todos os submódulos `MoELayer` de uma rede e contabilizam quantos parâmetros participam da passagem direta de um único token ($k / E$ do banco de especialistas mais todos os parâmetros compartilhados):

<!--en:d1b18641-->
Como `d2l.TransformerBlock` (:numref:`sec_transformer-block`) aceita um gancho `ffn_factory`, substituir a FFN densa por uma `MoELayer` Top-2 de 8 especialistas exige apenas passar uma função lambda:

<!--en:25f1d284-->
## Colapso de Roteamento e Balanceamento de Carga

<!--en:b9e50d4b-->
### Carga Desigual e Retroalimentação Positiva

<!--en:93613a2b-->
Já na inicialização, pesos aleatórios no roteador enviam mais tokens a alguns especialistas do que a outros. Durante o treinamento sem um mecanismo de balanceamento de carga, um **ciclo de retroalimentação positiva** amplifica essa assimetria até o **colapso de roteamento** :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`: quaisquer especialistas que recebam mais tokens no passo 1 sofrem atualizações maiores de gradiente, reduzem mais depressa a perda de modelagem de linguagem no passo 2 e são recompensados por $\nabla_{\mathbf{W}_r}\mathcal{L}$ com logits maiores no roteador no passo 3. Sem controle, esse ciclo pode terminar com poucos especialistas concentrando a maioria das vagas top-$k$ enquanto os demais recebem tokens de menos para aprender qualquer coisa.

<!--en:d4a80d0c-->
### Duas Soluções: Perda Auxiliar de Balanceamento vs. Controlador de Viés sem Perda

<!--en:7c05ef14-->
1. **Perda auxiliar de balanceamento de carga do Switch** :cite:`fedus2022switch`: seja $f_e = \frac{1}{n k} \sum_{t=1}^n \mathbb{I}[e \in T(\mathbf{x}_t)]$ a fração empírica das vagas roteadas despachadas ao especialista $e$ em um lote de $n$ tokens, e seja $\bar{p}_e = \frac{1}{n}\sum_{t=1}^n p_e(\mathbf{x}_t)$ a probabilidade média atribuída pelo roteador ao especialista $e$. Somar $\alpha \mathcal{L}_{\textrm{aux}}$ à perda de treinamento, em que

   $$
   \mathcal{L}_{\textrm{aux}} \;=\; E \sum_{e=1}^{E} f_e \, \bar{p}_e,
   $$
   :eqlabel:`eq_moe-aux`

   penaliza probabilidades altas $\bar{p}_e$ em especialistas muito carregados ($f_e$ grande) e atinge seu mínimo $\mathcal{L}_{\textrm{aux}} = 1$ quando $f_e = 1/E$ para todo $e$.

<!--en:847f4a3b-->
2. **Controle dinâmico de viés do roteador sem perda auxiliar** (:citet:`Wang.Gao.Zeng.ea.2024`, adotado no DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024`): como $\nabla \mathcal{L}_{\textrm{aux}}$ empurra as representações dos tokens para um roteamento uniforme mesmo quando a especialização reduziria a perda de modelagem de linguagem, esse método equilibra a carga sem gradiente auxiliar (o DeepSeek-V3 mantém apenas uma perda de balanceamento por sequência muito pequena ao lado dele). Em vez disso, cada especialista mantém um viés de seleção não diferenciável $b_e$ somado *apenas* dentro da seleção top-$k$ ($T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$, mantendo os pesos de combinação $g_e(\mathbf{x})$ não viesados), atualizado após cada passo por um controlador de sinal com taxa $\eta_b$:

   $$
   b_e \;\leftarrow\; b_e \;+\; \eta_b \, \textrm{sign}\!\left(\frac{1}{E} - f_e\right).
   $$
   :eqlabel:`eq_moe-bias`

<!--en:26e114bc-->
### Comparação dos Métodos de Balanceamento de Carga

<!--en:3f0fa347-->
Adicionamos `balance(rate)` a `MoELayer` e comparamos cinco configurações em um `GPT` em nível de bytes de 2 blocos ($E = 8, k = 1$, sendo cada especialista uma FFN de largura completa de modo que 1 especialista ativo equivale a 1 FFN densa) ao longo de 800 passos no WikiText-103: (1) inicialização, (2) sem balanceamento, (3) um controle com **roteador congelado** (testando se o colapso exige retroalimentação roteador–especialista), (4) perda auxiliar do Switch ($\alpha = 0.01$) e (5) controle de viés sem perda ($\eta_b = 10^{-2}$):

<!--en:3c250a3e-->
Para inspecionar o equilíbrio do roteamento no conjunto de validação, `evaluate_moe` registra a entropia cruzada de validação, as frações ordenadas de tokens por especialista e a fração de atribuições descartadas, enquanto `measure` compara a perda de validação no fator de capacidade configurado contra um buffer sem cortes ($S = n k$, zero descartes):

<!--en:f152b65b-->
Em seguida, carregamos `WikiText103` e definimos `small_gpt`, um `GPT` em nível de bytes de 2 blocos com largura $d = 128$ que usa uma FFN densa quando `capacity_factor=None` e uma `MoELayer` Top-1 de 8 especialistas caso contrário, além de `freeze_router` para o nosso braço de controle com roteador congelado:

<!--en:7a6ad75b-->
A função condutora `balancing_run` treina um `small_gpt` novo com fator de capacidade $\gamma = 1.25$ por `num_steps=800` sob o regime de balanceamento escolhido e retorna o resumo de `measure`:

<!--en:43f73fe0-->
Executar duas sementes independentes para cada um dos cinco braços de balanceamento tabula suas perdas de validação (com e sem descartes no buffer), a carga máxima de especialista e as taxas de descarte:

<!--en:faf6c013-->
Traçar as frações ordenadas de tokens por especialista, tirando a média entre ambas as camadas MoE, contra a linha horizontal uniforme de referência $1/8 = 12.5\%$ permite visualizar como ambos os mecanismos de balanceamento evitam o colapso de roteamento:

<!--en:178bd4bc-->
Sem balanceamento (`no balancing`), os 3 especialistas mais ocupados capturam cerca de $70\%$ de todos os tokens roteados enquanto o mais ocioso quase não recebe nenhum e, sob fator de capacidade $\gamma = 1.25$, entre um quarto e um terço de todas as atribuições são descartados. Congelar o roteador (`frozen router`) termina um pouco menos assimétrico, mas o modelo recém-inicializado (`initialization`) já é quase tão desbalanceado quanto o não balanceado; logo, nessa escala, grande parte da assimetria vem das próprias entradas e não da retroalimentação entre o aprendizado dos especialistas e as atualizações do roteador — duas execuções por linha não bastam para separar os dois efeitos (Exercício :exref:`ex_moe-feedback`). Tanto a perda auxiliar do Switch quanto o controlador de viés sem perda mantêm todos os especialistas próximos da fração ideal $1/E = 12.5\%$ (com o mais ocupado abaixo do dobro desse valor e no máximo alguns poucos pontos percentuais descartados em $\gamma = 1.25$).

<!--en:d9f18bcb-->
## Modelos de Linguagem com Mistura de Especialistas

<!--en:dc45bb73-->
### GPT MoE vs. GPT Denso com Mesmos Parâmetros Ativos

<!--en:a5bbc824-->
Comparar nosso GPT MoE Top-1 balanceado de 8 especialistas ($N_{\textrm{active}} = 0.43\textrm{M}$, $N_{\textrm{total}} = 2.26\textrm{M}$) contra um GPT denso com **exatamente os mesmos parâmetros ativos e FLOPs por token** ($N_{\textrm{active}} = N_{\textrm{total}} = 0.43\textrm{M}$) ao longo de 6000 passos de treinamento no WikiText-103 demonstra a vantagem IsoFLOP da capacidade condicional esparsa:

<!--en:7cad27bf-->
Treinar duas execuções independentes de ambos os modelos por $6{,}000$ passos com a perda auxiliar do Switch ($\alpha = 0.01$) e avaliar a perda de validação a cada $250$ passos acompanha o momento em que o modelo esparso ultrapassa o baseline denso:

<!--en:cfcab959-->
O modelo MoE começa atrás do modelo denso, ultrapassa-o nos primeiros 2000 passos e termina cerca de 0.05 nats abaixo em entropia cruzada de validação sob o mesmo custo em FLOPs por token.

<!--en:44ce90f9-->
### Especialistas de Granularidade Fina e Compartilhados em Modelos Publicados

<!--en:8ddbd8ab-->
Famílias MoE de fronteira recentes (:numref:`tab_moe-experts`) refinam a receita de granularidade grossa Top-2 de 8 especialistas do Mixtral 8x7B de duas maneiras (:numref:`fig_moe-fine-grained`):

<!--en:0bb64234-->
1. **Segmentação fina de especialistas:** dividir cada um dos $E$ especialistas de largura completa em $m$ especialistas de largura $w / m$ e rotear cada token para $m k$ dos $m E$ mantém inalteradas tanto a contagem de parâmetros armazenados quanto a de parâmetros ativos, ao mesmo tempo em que amplia o número de combinações distintas de especialistas ativos — por exemplo, de $\binom{16}{2} = 120$ para $\binom{64}{8} \approx 4.4 \times 10^9$ em $m = 4$. Os modelos publicados avançam ainda mais, com $128$–$256$ especialistas dos quais $4$–$8$ ficam ativos, o que também reduz a fração ativa.

<!--en:173fe92a-->
2. **Especialistas compartilhados** :cite:`Dai.Deng.Zhao.ea.2024`: dedicar $E_{\textrm{shared}} \ge 1$ especialistas estreitos que executam em *todos* os tokens sem roteamento permite que esses especialistas compartilhados absorvam transformações comuns de gramática e formatação, liberando os especialistas roteados para se especializarem sem redundância.

<!--en:af320cbc-->
![Três maneiras de distribuir o mesmo orçamento de parâmetros nos especialistas. Cada caixa representa um especialista, com largura proporcional ao seu tamanho, e os especialistas destacados são os selecionados para um token. No topo: 16 especialistas, dos quais um token usa 2. No meio: os mesmos parâmetros divididos em 64 especialistas com um quarto da largura, dos quais um token usa 8. Na base: um dos especialistas estreitos torna-se um especialista compartilhado usado por todos os tokens, e cada token seleciona 7 entre os outros 63. As três linhas armazenam e executam o mesmo número de parâmetros por token.](../img/mdl-transformers-moe-fine.svg)

<!--en:1192adf1-->
:Configurações de especialistas roteados em modelos de linguagem MoE publicados.

<!--en:09647520-->
| Modelo | Especialistas por camada ($E$) | Ativos $k$ | Largura do especialista / $d$ | Especialista compartilhado | Parâmetros armazenados / ativos |

<!--en:8775ba36-->
| Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` | 8 | 2 | 3.5 | nenhum | 46.7B / 12.9B = 3.6 |

<!--en:45fd708e-->
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | 256 | 8 | 0.29 | 1 | 671B / 37B = 18 |

<!--en:a43da2b6-->
| Qwen3-235B :cite:`Yang.Li.Yang.ea.2025` | 128 | 8 | 0.38 | nenhum | 235B / 22B = 11 |

<!--en:477bf832-->
| gpt-oss-120b :cite:`OpenAI.2025` | 128 | 4 | 1.0 | nenhum | 117B / 5.1B = 23 |

<!--en:30ac03ff-->
## Resumo

<!--en:e431bc08-->
Camadas de **Mistura de Especialistas (MoE)** (:eqref:`eq_moe-layer`) substituem uma FFN densa por $E$ FFNs especialistas roteadas e ativam apenas os top $k \ll E$ especialistas por token, desacoplando **parâmetros armazenados $N_{\textrm{total}}$** (capacidade de memória) de **parâmetros ativos $N_{\textrm{active}}$** (FLOPs por token). Sem balanceamento de carga, a utilização dos especialistas fica fortemente assimétrica: grande parte dessa assimetria já está presente na inicialização, e a retroalimentação positiva entre roteador e especialistas pode amplificá-la até o **colapso de roteamento**, ao passo que tanto a **perda auxiliar do Switch** $\mathcal{L}_{\textrm{aux}} = E \sum_e f_e \bar{p}_e$ (:eqref:`eq_moe-aux`) quanto os **vieses dinâmicos do roteador sem perda** $b_e \leftarrow b_e + \eta_b \textrm{sign}(1/E - f_e)$ (:eqref:`eq_moe-bias`) mantêm as cargas próximas de $1/E$. Com a mesma contagem de parâmetros ativos e os mesmos FLOPs de treinamento, um modelo de linguagem MoE balanceado atinge menor entropia cruzada de validação do que um GPT denso. Arquiteturas MoE recentes de pesos abertos (:numref:`tab_moe-experts`) subdividem ainda os especialistas em bancos de **granularidade fina** ($E \in [128, 256], k \in [4, 8]$) para ampliar a especialização combinatória, frequentemente ao lado de um **especialista compartilhado** sempre ativo (:numref:`fig_moe-fine-grained`).

<!--en:2294243a-->
## Exercícios

<!--en:db75659d-->
1. **Gradiente do roteador sob renormalização com $k = 1$ vs. $k > 1$.** Muitas camadas MoE renormalizam as probabilidades selecionadas pela soma delas: $g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$.
   1. Mostre que, se essa mesma renormalização for aplicada quando $k = 1$, então $g_{e^*}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ é constante, de modo que $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ e o roteador nunca recebe gradiente da perda da tarefa.
   2. Verifique no código que nossa `MoELayer` evita esse problema ponderando cada especialista selecionado por sua probabilidade bruta (de modo que $g_{e^*}(\mathbf{x}) = p_{e^*}(\mathbf{x})$, como no Switch Transformer :cite:`fedus2022switch`).
   :exlabel:`ex_moe-router-gradient`

<!--en:e3657d89-->
2. **Mínimo e gradiente da perda auxiliar do Switch.** Considere $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$ (:eqref:`eq_moe-aux`), em que $f_e$ é tratada como uma constante sem gradiente e $\sum_e \bar{p}_e = 1$.
   1. Calcule $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$ em relação ao logit do roteador $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$ do token $t$, e mostre que essa derivada se anula se e somente se todas as cargas empíricas forem iguais ($f_1 = \dots = f_E = 1/E$).
   2. Prove via Cauchy–Schwarz que, quando $\bar{p}_e = f_e$, vale $\mathcal{L}_{\textrm{aux}} \ge 1$ com igualdade se e somente se $f_e = 1/E$, e determine seu valor máximo $E$ sob colapso completo em um único especialista ($f_1 = \bar{p}_1 = 1$).

<!--en:318fbb8d-->
3. **Separando retroalimentação positiva da assimetria na distribuição de entrada.** Em `balancing_run`, compare o braço `frozen router` contra `no balancing` nos passos $100, 200, 400, 800$. Partindo da fração do especialista mais acionado no modelo recém-inicializado (já em torno de um terço em nosso modelo em bytes), a fração do especialista líder com roteador treinável afasta-se mais desse valor inicial do que com o roteador congelado, ao longo de sementes suficientes para distinguir o efeito? E o que acontece se você inicializar todas as projeções de saída `W_2` dos especialistas com zero para que todos produzam saídas idênticas nos primeiros passos?
   :exlabel:`ex_moe-feedback`

<!--en:e5a146b3-->
4. **Dinâmica do tamanho de passo no controlador de viés sem perda.** Execute `balancing_run` com `bias_rate` $\eta_b \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ e trace a fração do especialista mais ocupado e a perda de validação ao longo dos passos de treinamento. Por que um tamanho de passo excessivamente grande no controlador ($\eta_b = 10^{-1}$) faz as cargas dos especialistas oscilarem de passo para passo?
   :exlabel:`ex_moe-bias-controller`

<!--en:41fd2669-->
5. **Sobreajuste de MoE no regime de poucos dados.** Repita a comparação de 6000 passos entre `dense` e `MoE` (:numref:`subsec_moe-gpt`), mas restrinja `data.train` apenas aos seus primeiros $65{,}536$ bytes ($64\textrm{ KB}$) para que os modelos percorram o mesmo texto centenas de vezes. Trace tanto a perda de treinamento quanto a perda de validação para `dense` e `MoE`: por que o MoE de $2.26\textrm{M}$ de parâmetros memoriza o pequeno corpus muito mais depressa e começa a sofrer sobreajuste antes do modelo denso de $0.43\textrm{M}$ de parâmetros, mesmo usando exatamente os mesmos FLOPs por token?
   :exlabel:`ex_moe-data-regime`

<!--en:6fc416a1-->
6. **Especialistas compartilhados e granularidade fina sob orçamento fixo.** Implemente uma `SharedMoELayer` que execute 1 especialista compartilhado sempre ativo de largura $w$ mais Top-$k$ entre $E$ especialistas roteados de largura $w$, e compare três configurações de FFN dentro de `small_gpt` mantendo a mesma largura total de especialistas armazenada e ativa ($16 \times 170$ armazenada, $2 \times 170$ ativa por bloco): (a) grossa $E = 8, k = 1, w = 340$, (b) média $E = 16, k = 2, w = 170$ e (c) fina + compartilhado $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$. Compare suas perdas de validação após 800 passos.
   :exlabel:`ex_moe-granularity`

<!--en:1af279af-->
[Discussões](https://d2l.discourse.group/t/36779)

<!--en:273e2ae0-->
Transformers com Mistura Esparsa de Especialistas (MoE)<br>**capacidade armazenada vs. ativa · roteamento top-k · buffers de capacidade fixa · perda auxiliar vs. controle de viés · especialistas finos e compartilhados**

<!--en:af715f66-->
::: {.slide title="Quebrando o Acoplamento entre Capacidade e FLOPs"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:27131ec9-->
- **Transformer denso:** cada token multiplica todas as matrizes de pesos ($N_{\text{active}} = N_{\text{total}}$).

<!--en:c9350e15-->
- **Mistura Esparsa de Especialistas (MoE):** substitui a FFN de cada bloco ($8d^2$ de $12d^2$ parâmetros) por um banco de $E$ **especialistas** FFN paralelos e roteia cada token apenas aos seus top-$k$ especialistas ($1 \le k \ll E$).

<!--en:e552c184-->
- **Escala de fronteira:** `DeepSeek-V3` armazena **$671\text{B}$** de parâmetros ativando apenas **$37\text{B}$** por token.

<!--en:91b963aa-->
::: {.slide title="Roteamento Top-k Dentro de uma Camada de Mistura de Especialistas"}

<!--en:77065343-->
[Anatomia da Camada MoE]{.kicker}

<!--en:2904a6ec-->
- **Roteador linear ($\mathbf{W}_r \in \mathbb{R}^{d \times E}$):** mapeia o token $\mathbf{x} \in \mathbb{R}^d$ em probabilidades de especialistas $\mathbf{p}(\mathbf{x}) = \mathrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$.

<!--en:9c114451-->
- **Seleção esparsa top-$k$:** escolhe o conjunto de índices $\mathcal{T}_k(\mathbf{x}) \subset \{1, \dots, E\}$ dos $k$ especialistas de maior pontuação e forma a soma ponderada:
  $$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x}) \, \mathrm{FFN}_e(\mathbf{x})$$

<!--en:61921192-->
- **Trabalho nulo nos especialistas não selecionados:** os $E - k$ especialistas restantes permanecem na memória sem executar um único FLOP para o token $\mathbf{x}$.

<!--en:7267810b-->
::: {.slide title="Parâmetros Armazenados (N_total) vs. Ativos (N_active)"}

<!--en:90b25bbf-->
[Contabilidade de Parâmetros]{.kicker}

<!--en:daa4bf74-->
Em um MoE de $L$ blocos com $E$ especialistas SwiGLU roteados de largura intermediária $w$ ($3 d w$ pesos por especialista) e $E_{\text{shared}}$ especialistas compartilhados sempre ativos:

<!--en:9636f9fa-->
| Recurso / gargalo | Governado por | Motivo |

<!--en:87c40101-->
| **FLOPs de treinamento e prefill** | **$N_{\text{active}}$** | Cada token executa apenas $k + E_{\text{shared}}$ especialistas ($C \approx 6 N_{\text{active}} D$) |

<!--en:778bb19f-->
| **Capacidade de VRAM na GPU** | **$N_{\text{total}}$** | Todos os $E + E_{\text{shared}}$ especialistas devem residir na HBM do dispositivo |

<!--en:330811ea-->
| **Banda na decodificação em lote** | **$N_{\text{active}} \to N_{\text{total}}$** | Em tamanho de lote $B \gg E/k$, a união dos tokens aciona quase todos os $E$ especialistas |

<!--en:3dc567eb-->
::: {.slide title="Como o Roteador Aprende Através da Seleção Discreta Top-k"}

<!--en:f575a4a5-->
[Gradientes do Roteador]{.kicker}

<!--en:0da5a734-->
- **Porta diferenciável $p_e(\mathbf{x})$:** para cada especialista selecionado $e \in \mathcal{T}_k(\mathbf{x})$, a regra da cadeia diferencia através do peso escalar $p_e(\mathbf{x})$:
  $$\frac{\partial \mathcal{L}}{\partial p_e(\mathbf{x})} = \bigl(\nabla_{\mathrm{MoE}(\mathbf{x})} \mathcal{L}\bigr)^\top \mathrm{FFN}_e(\mathbf{x})$$

<!--en:3ce8554a-->
- **Armadilha crítica de renormalização em $k = 1$:** se você renormalizar quando **$k = 1$**, então $g_{e^*} = p_{e^*} / p_{e^*} \equiv 1$, tornando $\partial \mathrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$ e impedindo o roteador de aprender.

<!--en:bbbf4e86-->
::: {.slide title="Buffers de Capacidade Fixa e Descarte de Tokens"}

<!--en:e69063d2-->
[Despacho Compilado]{.kicker}

<!--en:83ebf274-->
- **Capacidade estática de buffer $S$ ($\gamma \ge 1$):** kernels compilados de GPU/TPU alocam um buffer estático de forma $(E, S, d)$ com:
  $$S = \left\lceil \gamma \cdot \frac{n k}{E} \right\rceil$$
  em que $\gamma = 1.25$ fornece uma folga de $25\%$ acima da carga uniforme.

<!--en:8af8fa7c-->
- **Transbordamento e descarte de tokens:** qualquer atribuição com posição na fila $\text{rank} \ge S$ é descartada para uma posição fictícia de transbordamento e segue inalterada pelo fluxo residual.

<!--en:672a83d2-->
::: {.slide title="Despacho Vetorizado, SwiGLU em Lote e Coleta" only="pytorch"}

<!--en:c6695647-->
[Implementação da MoELayer]{.kicker}

<!--en:43ebfe90-->
`MoELayer.forward` numera a posição na fila de cada token via somas acumuladas *one-hot*, espalha os tokens em `buf` (usando a posição `E * S` como sumidouro fictício de transbordamento), executa todos os $E$ especialistas em uma única `bmm` em lote e reúne os resultados de volta:

<!--en:b4d27d1a-->
::: {.slide title="Despacho Vetorizado, SwiGLU em Lote e Coleta" only="jax"}

<!--en:c6695647-2-->
[Implementação da MoELayer]{.kicker}

<!--en:ea3ed559-->
`MoELayer.__call__` numera a posição na fila de cada token via somas acumuladas *one-hot*, espalha os tokens em `buf` (`mode='drop'` ignora a posição fora dos limites `E * S`), executa todos os $E$ especialistas em paralelo e reúne os resultados (`mode='fill', fill_value=0`):

<!--en:5088346f-->
::: {.slide title="Conectando MoELayer em um TransformerBlock"}

<!--en:c6695647-3-->
[Implementação da MoELayer]{.kicker}

<!--en:a9080f6a-->
::: {.slide title="Por Que Ocorre Roteamento Desbalanceado: Assimetria e Retroalimentação"}

<!--en:cb26526d-->
[Colapso de Roteamento]{.kicker}

<!--en:fbf5fe9d-->
- **1. Assimetria na distribuição de entrada ($t = 0$):** bytes frequentes (`' '` representa $18.9\%$ do WikiText-103, excedendo $\gamma / E = 15.6\%$) e representações médias compartilhadas empurram os logits iniciais para 1–2 especialistas.

<!--en:5ab3ab07-->
- **2. Retroalimentação positiva acumulativa:** os especialistas mais acionados recebem mais atualizações de gradiente, reduzem a perda mais depressa e são recompensados por $\nabla_{\mathbf{W}_r}\mathcal{L}$ com maior $p_e(\mathbf{x})$, o que pode deixar os especialistas ociosos com tokens de menos para aprender.

<!--en:6c9e9e07-->
::: {.slide title="Remédio 1: Perda Auxiliar de Balanceamento de Carga do Switch"}

<!--en:be4be804-->
[Balanceamento por Perda Auxiliar]{.kicker}

<!--en:2e72ebb6-->
- O Switch Transformer (Fedus et al., 2022) acrescenta uma penalidade auxiliar $\alpha \mathcal{L}_{\text{aux}}$ ($\alpha = 0.01$):
  $$\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e \, \bar{p}_e$$

<!--en:269efbe3-->
- Como $f_e$ tem gradiente bloqueado enquanto $\bar{p}_e$ é diferenciável, $\partial \mathcal{L}_{\text{aux}} / \partial \bar{p}_e = E f_e$ reduz a probabilidade de especialistas sobrecarregados ($f_e > 1/E$), atingindo seu mínimo $\mathcal{L}_{\text{aux}} = 1$ sob roteamento uniforme.

<!--en:6e564aec-->
::: {.slide title="Remédio 2: Controle Dinâmico de Viés do Roteador sem Perda"}

<!--en:10321f9c-->
[Balanceamento sem Perda Auxiliar]{.kicker}

<!--en:89ca26c4-->
- **Controlador de viés sem perda do DeepSeek-V3 (Wang et al., 2024):**
  $$\mathcal{T}_k(\mathbf{x}) = \operatorname{argtop}_k\bigl(\mathbf{p}(\mathbf{x}) + \mathbf{b}\bigr), \qquad b_e \leftarrow b_e + \eta_b \, \mathrm{sign}\!\left(\frac{1}{E} - f_e\right)$$

<!--en:5e3ccfba-->
- Desloca *apenas* o limiar de seleção em $\operatorname{argtop}_k$, mantendo os pesos de combinação $p_e(\mathbf{x})$ em $\sum_{e \in \mathcal{T}_k} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ completamente não viesados (zero interferência nos gradientes).

<!--en:d41c67a5-->
::: {.slide title="Comparando Cinco Regimes de Roteamento no WikiText-103"}

<!--en:76b1be05-->
[Ablação de Balanceamento de Carga]{.kicker}

<!--en:d448e109-->
Treinamos um GPT em nível de bytes Top-1 de 2 blocos e 8 especialistas ($d = 128, \gamma = 1.25$) por $800$ passos em cinco configurações de roteamento (duas sementes cada):

<!--en:060e7293-->
- **Assimetria inicial e sem balanceamento:** tanto `initialization` quanto `no balancing` enviam $2.4\text{--}3.9\times$ a fração uniforme ($30\%\text{--}49\%$ de todos os tokens) para o único especialista mais ocupado e descartam **$20\%\text{--}36\%$** das atribuições.

<!--en:acd2e83c-->
- **Ambos os remédios curam o colapso:** tanto `auxiliary loss` ($\alpha = 0.01$) quanto `bias controller` ($\eta_b = 0.01$) mantêm o especialista mais ocupado abaixo de $2\times$ a fração ideal, descartam no máximo alguns poucos pontos percentuais das atribuições e reduzem a perda de validação em cerca de **$0.1\text{--}0.25\text{ nats/byte}$**.

<!--en:83d09c9d-->
::: {.slide title="Visualizando as Frações de Carga dos Especialistas entre os Métodos"}

<!--en:b9b5f205-->
[Distribuição de Carga]{.kicker}

<!--en:f83096b3-->
- **Frações ordenadas dos especialistas (do especialista 1 mais ocupado ao especialista 8 mais ocioso):** sob `no balancing` (`C0`), os 3 especialistas mais acionados recebem cerca de $70\%$ dos tokens enquanto o mais ocioso quase não recebe nenhum.

<!--en:1703a36c-->
- **Utilização uniforme ($1/8 = 12.5\%$):** tanto a perda auxiliar do Switch (`C1`) quanto o controlador de viés sem perda (`C2`) acompanham de perto a linha horizontal preta de utilização uniforme de $12.5\%$ ao longo dos 8 especialistas.

<!--en:8142aabb-->
::: {.slide title="Configuração IsoFLOP: MoE de 8 Especialistas vs. GPT Denso Equivalente"}

<!--en:0be646cb-->
[Configuração do Benchmark Controlado]{.kicker}

<!--en:46779968-->
A capacidade condicional esparsa supera um Transformer denso com **exatamente os mesmos parâmetros ativos e FLOPs por token**? Comparamos nosso GPT denso de 2 blocos contra um GPT MoE Top-1 de 8 especialistas ($\gamma = 2$) ao longo de $6{,}000$ passos ($49\text{M}$ bytes):

<!--en:3865b339-->
- **Computação ativa idêntica ($0.43\text{M}$ parâmetros ativos/token):** cada token executa exatamente o mesmo número de multiplicações de matrizes de atenção e FFN em ambos os modelos.

<!--en:9ebf95a8-->
- **Capacidade armazenada $5.3\times$ maior:** o modelo MoE armazena $2.26\text{M}$ de parâmetros ($8$ FFNs especialistas por camada em vez de $1$) usando fator de capacidade $\gamma = 2$ para que rajadas iniciais de bytes frequentes nunca descartem atribuições.

<!--en:1b75025a-->
::: {.slide title="MoE Ultrapassa o GPT Denso com Mesmos FLOPs Ativos"}

<!--en:b8b7c7a0-->
[Curvas de Aprendizado IsoFLOP]{.kicker}

<!--en:e2a002ac-->
- **Atraso inicial (passos $0\text{--}1{,}500$):** o modelo MoE começa ligeiramente atrás porque cada um dos $8$ especialistas vê apenas $\sim 1/8$ das atualizações de gradiente por passo e sua saída é escalada por $p_e(\mathbf{x}) \approx 1/8$.

<!--en:672714c0-->
- **Ultrapassagem e ganho de $\sim 0.05\text{-nat}$:** dentro dos primeiros $2{,}000$ passos, os especialistas dedicados ultrapassam a FFN densa e terminam **$0.05\text{ nats/byte}$ abaixo** entre as sementes — igualando o ganho de triplicar os FLOPs de um modelo denso.

<!--en:13d5aabe-->
::: {.slide title="Segmentação Fina de Especialistas e Especialistas Compartilhados"}

<!--en:e7ab229e-->
[Projeto Moderno de MoE]{.kicker}

<!--en:96680bd3-->
- **1. Segmentação de granularidade fina (DeepSeekMoE, Dai et al. 2024):** dividir $E = 16$ especialistas de largura completa ($k = 2$) em $m E = 64$ especialistas com um quarto da largura ($m k = 8$) mantém inalterados os parâmetros armazenados e ativos enquanto eleva as combinações ativas de $\binom{16}{2} = 120$ para $\binom{64}{8} \approx 4.4 \times 10^9$.

<!--en:9777922c-->
- **2. Especialistas compartilhados sempre ativos:** dedicar $E_{\text{shared}} \ge 1$ especialistas executados em *todos* os tokens absorve transformações sintáticas comuns para evitar redundância entre os especialistas roteados.

<!--en:0fb83113-->
::: {.slide title="Configurações de Especialistas dos MoEs de Fronteira de Pesos Abertos"}

<!--en:3ec0f888-->
[Comparação de Fronteira]{.kicker}

<!--en:d27b198d-->
- **Roteamento grosso (Mixtral 8x7B, 2024):** $E = 8$ especialistas de largura completa, top-$2$ ativos ($47\text{B}$ totais / $13\text{B}$ ativos, razão de capacidade de $3.6\times$).

<!--en:a603e28f-->
- **Especialistas finos (Qwen3, DeepSeek-V3, gpt-oss):** $128\text{--}256$ especialistas estreitos ($w/d \in [0.29, 1.0]$) com roteamento top-$4$ ou top-$8$ atingem **razão armazenado/ativo de $11\times\text{--}23\times$**; o DeepSeek-V3 acrescenta um especialista compartilhado.

<!--en:ea4ae731-->
::: {.slide title="Teste de Conceitos: Capacidade, Perda e Orçamento de Dados em MoE"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:7c4e6378-->
Resolva estes três cálculos de projeto de MoE:

<!--en:0dbfb6ae-->
1. **Fração ativa de especialistas:** uma camada tem $E = 64$ especialistas roteados de largura $w$, ativa $k = 6$ por token e inclui $E_{\text{shared}} = 2$ especialistas compartilhados sempre ativos de mesma largura $w$. Que fração dos parâmetros de especialistas da camada é executada para um único token?

<!--en:01eade3f-->
2. **Avaliando a perda auxiliar do Switch:** em uma camada de $4$ especialistas ($E = 4$), um minilote roteia $50\%$ das vagas para o especialista 1 ($f_1 = \bar{p}_1 = 1/2$) e $1/6$ para cada um dos especialistas 2, 3 e 4 ($f_e = \bar{p}_e = 1/6$). Quanto vale $\mathcal{L}_{\text{aux}} = E \sum_{e=1}^4 f_e \bar{p}_e$?

<!--en:76c26a90-->
3. **Tokens vistos por especialista:** em nossa execução de $6{,}000$ passos no WikiText-103 ($64 \times 128 = 8{,}192$ bytes/passo), quantos bytes de treinamento passam pela FFN densa contra cada especialista balanceado de uma camada MoE Top-1 de 8 especialistas?

<!--en:557b98b6-->
**Respostas:**

<!--en:0d4880a8-->
1. **$(k + E_{\text{shared}}) / (E + E_{\text{shared}}) = (6 + 2) / (64 + 2) = 8 / 66 \approx \mathbf{12.1\%}$** (mais a leve matriz $d \times 64$ do roteador).

<!--en:8f149bd5-->
2. **$\mathcal{L}_{\text{aux}} = 4 \times \bigl(\frac{1}{2}\cdot\frac{1}{2} + 3 \cdot \frac{1}{6}\cdot\frac{1}{6}\bigr) = 4 \times \bigl(\frac{1}{4} + \frac{1}{12}\bigr) = 4 \times \frac{1}{3} \approx \mathbf{1.333}$** (acima do mínimo balanceado de $1.000$).

<!--en:8e804441-->
3. **$6{,}000 \times 8{,}192 \approx \mathbf{49.2\text{M}\text{ bytes}}$** passam pela FFN densa, ao passo que cada especialista Top-1 vê apenas $49.2\text{M} / 8 \approx \mathbf{6.1\text{M}\text{ bytes}}$ — explicando por que MoEs sofrem sobreajuste rapidamente em conjuntos minúsculos e exigem grandes corpora de pré-treinamento.

<!--en:98a07d21-->
::: {.slide title="Resumo: Transformers com Mistura Esparsa de Especialistas"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:b3f25dfb-->
- **Computação condicional top-$k$:** $\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ desacopla a capacidade armazenada $N_{\text{total}}$ dos FLOPs por token $N_{\text{active}}$.

<!--en:c795ea8c-->
- **Buffers estáticos e balanceamento:** capacidade fixa $S = \lceil \gamma n k / E \rceil$ aliada à perda auxiliar do Switch ou ao controle dinâmico de viés sem perda $b_e$.

<!--en:b0be0b78-->
- **Especialistas finos:** dividir $E \to mE, k \to mk$ é o padrão dos MoEs de fronteira; o DeepSeek-V3 acrescenta um especialista compartilhado.
