<!--en:bd41d179-->
# Fragmentando o Estado de Treinamento

<!--en:4cf89bb8-->
Na :numref:`sec_memory_precision`, vimos que o treinamento com o Adam em fp32 armazena 16 bytes por parâmetro: quatro bytes para o peso, quatro para seu gradiente e quatro para cada uma das duas estimativas de momento do Adam. Para nosso GPT de 18 blocos e 1B de parâmetros, esse estado fixo ocupa 15.1 GiB de uma placa de 24 GiB antes mesmo de ler um único token, e o paralelismo de dados (:numref:`sec_multi_gpu`, :numref:`sec_multi_gpu_concise`) replica todos os 16 bytes em cada GPU. Se dobrarmos a profundidade de nosso GPT para 36 blocos (1.92B de parâmetros, 28.6 GiB de estado), o paralelismo de dados em quatro GPUs de 24 GiB não consegue treiná-lo mais do que uma única GPU conseguiria.

<!--en:f94066ad-->
Podem $k$ GPUs treinar um modelo que nenhuma placa isolada comporta? Podem, pois uma GPU precisa dos pesos completos de um bloco apenas enquanto calcula a passagem direta ou reversa daquele bloco, e jamais precisa do gradiente completo nem do estado completo do otimizador. Cada uma das $k$ GPUs pode, portanto, armazenar $1/k$ dos pesos, gradientes e momentos do otimizador, reunir os pesos de cada bloco sob demanda imediatamente antes de o bloco executar e aplicar reduce-scatter aos gradientes de cada bloco assim que são produzidos.

<!--en:8cc4f943-->
Primeiro verificamos em um dispositivo meta (apenas de formas) que os $16N$ bytes de estado de treinamento do GPT de 36 blocos excedem a capacidade de 24 GiB de uma única RTX 4090:

<!--en:4617892b-->
## Particionando o Estado do Otimizador, os Gradientes e os Pesos

<!--en:b6eaf86a-->
No paralelismo de dados padrão, todas as $k$ GPUs mantêm cópias idênticas das estimativas de momento do Adam e realizam atualizações idênticas do otimizador. A família *ZeRO* (*Zero Redundancy Optimizer*) :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` elimina essa redundância em três estágios cumulativos (:numref:`tab_mgp-zero`):

<!--en:c943fe60-->
* **Estágio 1 do ZeRO** particiona apenas o estado do otimizador: cada GPU mantém os dois momentos do Adam para $1/k$ dos parâmetros ($8 + 8/k$ bytes/parâmetro). Em vez de um allreduce ($=\text{reduce-scatter} + \text{all-gather}$, :numref:`subsec_mg-ring`), as GPUs aplicam reduce-scatter aos gradientes de modo que cada GPU receba o gradiente somado de seu fragmento de $1/k$, atualize seus próprios parâmetros e aplique all-gather aos pesos atualizados — movendo exatamente os mesmos bytes que o paralelismo de dados.

<!--en:2371aa8f-->
* **Estágio 2 do ZeRO** também particiona os gradientes ($4 + 12/k$ bytes/parâmetro): à medida que cada bucket de gradiente é preenchido durante a passagem reversa, ele passa imediatamente por reduce-scatter e os fragmentos de gradiente não próprios de proporção $1 - 1/k$ são liberados, novamente sem custo extra de bytes em relação ao paralelismo de dados.

<!--en:146dff2a-->
* **Estágio 3 do ZeRO**, ou *Fully Sharded Data Parallelism* (FSDP) :cite:`Zhao.Gu.Varma.ea.2023`, fragmenta também os pesos ($16/k$ bytes/parâmetro). Antes de um bloco executar na passagem direta ou reversa, um all-gather monta seus pesos completos; imediatamente após o término do bloco, os fragmentos de pesos não próprios são liberados e os gradientes do bloco passam por reduce-scatter (:numref:`fig_fsdp_lifecycle`).

<!--en:d07e7ede-->
:Estado de treinamento por GPU ao final da passagem reversa, com o Adam em fp32 em $k$ GPUs, e para o GPT com 36 blocos e 1.92 bilhão de parâmetros em $k = 2$.

<!--en:f160e345-->
| cada GPU mantém | pesos | gradientes | estado do Adam | bytes por parâmetro | GPT, $k = 2$ |

<!--en:4978c5e7-->
| paralelismo de dados | todos | todos | todo | 16 | 28.6 GiB |

<!--en:6fb3025f-->
| estágio 1 do ZeRO | todos | todos | $1/k$ | $8 + 8/k$ | 21.4 GiB |

<!--en:654ca3e8-->
| estágio 2 do ZeRO | todos | $1/k$ | $1/k$ | $4 + 12/k$ | 17.9 GiB |

<!--en:6891dea4-->
| estágio 3 do ZeRO (FSDP) | $1/k$ | $1/k$ | $1/k$ | $16/k$ | 14.3 GiB |

<!--en:b6fcf1f3-->
![O ciclo de vida dos pesos de um bloco sob o FSDP em uma GPU. Entre os usos, o bloco fica fragmentado e cada GPU mantém $1/k$ dele; os demais blocos permanecem fragmentados o tempo todo. Um all-gather monta o bloco inteiro para sua passagem direta, após a qual ele é liberado. Um segundo all-gather o monta para a passagem reversa, após a qual ele é liberado novamente, e um reduce-scatter deixa cada GPU com sua parte dos gradientes.](../img/mdl-perf-fsdp-lifecycle.svg)

<!--en:da477b88-->
Como o FSDP executa dois all-gathers (direto e reverso) e um reduce-scatter de $S = 4N$ bytes por passo — três fases coletivas onde um allreduce em anel executa duas —, ele move **$1.5\times$ o volume de comunicação do paralelismo de dados**. A :numref:`tab_collectives` resume as quatro operações coletivas principais usadas no treinamento paralelo, e a :numref:`fig_collectives` mostra o que cada uma move entre duas GPUs.

<!--en:51637ac0-->
![As quatro operações coletivas como movimentação de dados entre duas GPUs, antes e depois. A GPU 0 começa com os blocos de dados $a_0, a_1$ e a GPU 1 com $b_0, b_1$; no all-gather, a GPU $g$ começa apenas com seu próprio fragmento, o bloco $g$. Os blocos brutos estão em azul e as somas estão em verde.](../img/mdl-perf-collectives.svg)

<!--en:48924402-->
:As operações coletivas por trás do treinamento paralelo de dados e fragmentado.

<!--en:cf05ac75-->
| operação coletiva | com o que cada GPU termina | onde aparece |

<!--en:e0ced2ce-->
| allreduce | a soma completa | gradientes no paralelismo de dados |

<!--en:3aa03358-->
| reduce-scatter | um fragmento de $1/k$ da soma | gradientes no ZeRO e no FSDP |

<!--en:3fbf4ab3-->
| all-gather | todos os fragmentos, concatenados | pesos no ZeRO e no FSDP |

<!--en:d1e3cb62-->
| all-to-all | uma fatia distinta de cada GPU | roteamento de tokens em misturas de especialistas (:numref:`sec_moe`) |

<!--en:8c105a55-->
## Memória e Comunicação

<!--en:4706d640-->
Vamos prever o pico de memória e o tempo por passo de nosso GPT de 36 blocos sob o FSDP em $k = 2$ GPUs, com 2 sequências de 1024 tokens por GPU e checkpointing de ativações por bloco (:numref:`subsec_mp-checkpointing`).

<!--en:3b593ca0-->
* **Memória:** o estado de treinamento fragmentado ocupa $16N/2 = 14.3$ GiB por GPU. As ativações com checkpointing ocupam ~1 MiB/token (~2 GiB para 2048 tokens), e um ou dois blocos reunidos no momento (~0.2 GB cada) elevam o pico de memória a no máximo **~17 GiB** por GPU — confortavelmente abaixo de 24 GiB.

<!--en:fa979f07-->
* **Comunicação:** cada uma das três fases coletivas envia $(k-1)S/k$ bytes por GPU, resultando em um tempo total de comunicação de

  $$
  t_\textrm{comm} = \frac{3(k-1)}{k}\,S\,\beta_\textrm{link}.
  $$
  :eqlabel:`eq_fsdp_comm`

  Observe a propriedade essencial de escalabilidade do FSDP: **adicionar mais GPUs divide a memória de estado por GPU por $k$, mas os bytes que cada GPU envia por passo crescem de $1.5S$ (em $k = 2$) em direção a $3S$ (para $k$ grande)**. Somente processar mais tokens por GPU ou usar uma interconexão mais rápida reduz a fração de comunicação de um passo.

<!--en:c38baa04-->
Primeiro medimos $\beta_\textrm{link}$ para um all-gather de 256 MiB entre $k = 2$ GPUs:

<!--en:e71ed503-->
Usando o $\beta_\textrm{link}$ medido e o pico tf32 de 82.6 TFLOP/s da RTX 4090 (`peak_flops`), podemos avaliar nossas previsões analíticas para a memória de estado por GPU ($16N/k$), o tempo de comunicação ($3(k-1)S\beta_\textrm{link}/k$) e o tempo de computação com checkpointing ($8NbT/P$):

<!--en:d8e4559b-->
Com ~2.2 GB/s de largura de banda de barramento via memória do host, mover $1.5S = 11.5$ GB por passo leva ~5 s, enquanto a aritmética dos 2048 tokens leva apenas ~0.4 s. Como 0.4 s de computação não conseguem ocultar 5 s de comunicação, o passo deve levar ~5 s.

<!--en:ccdcccea-->
## Treinamento Fragmentado em Duas GPUs

<!--en:33e0eb2b-->
Agora executamos o passo fragmentado do GPT de 36 blocos em duas GPUs, construindo o modelo de forma que nenhuma GPU isolada jamais materialize todo o estado de 28.6 GiB de uma só vez.

<!--en:104ab75c-->
No PyTorch, construímos o modelo no dispositivo `'meta'`, envolvemos cada bloco com checkpointing e o modelo de nível superior com `fully_shard` de `torch.distributed.fsdp`, materializamos apenas os fragmentos deste rank via `model.to_empty(device=device)` e os inicializamos no próprio local.

<!--en:982e1a82-->
Agora lançamos `TRAIN_FSDP` em $k$ processos com `d2l.torchrun` e coletamos o pico de memória alocada (`peak_bytes`), as durações dos passos (`times`) e o tempo de comunicação NCCL (`comm`) a partir do rank 0:

<!--en:b010f490-->
No JAX, `fsdp_sharding` fragmenta cada tensor de parâmetros ao longo de seu primeiro eixo divisível por $k$ (`P('data')`), e `create` aplica essa restrição de fragmentação para que cada GPU inicialize apenas seus próprios fragmentos de `model` e `opt`:

<!--en:f2a1ce6c-->
Em seguida, envolvemos cada bloco em `nnx.remat` para checkpointing de ativações, restringimos a saída de ativação de cada bloco em `loss_fn` para permanecer fragmentada por lote (`data`) a fim de que o XLA emita os all-gathers e reduce-scatters do FSDP automaticamente, e doamos `model` e `opt` em `train_step` para que o estado atualizado sobrescreva os fragmentos antigos no próprio local:

<!--en:abe6c0d1-->
Antes de executar o passo, compilamos `train_step` em um lote de tokens fragmentado por lote `X` com forma $(kb, T)$ e consultamos `compiled.memory_analysis()` para verificar o consumo por GPU do estado doado e dos buffers temporários:

<!--en:e7939c2f-->
Para verificar que o XLA emitiu as operações coletivas esperadas do FSDP, `collective_megabytes` analisa o texto HLO compilado e soma os bytes resultantes de cada operação coletiva por GPU:

<!--en:273274b6-->
Contabilizar as operações coletivas em `compiled` confirma que `all-gather` (duas vezes por passo) e `reduce-scatter` (uma vez por passo) movem os volumes de bytes previstos:

<!--en:166f61d5-->
Agora aquecemos `train_step`, cronometramos três repetições e perfilamos o passo para registrar o tempo de comunicação NCCL (`comm`) e o pico de memória do dispositivo (`peak_bytes`):

<!--en:1148a2a5-->
Por fim, reportamos o pico de memória por GPU medido, a duração mediana do passo e o tempo gasto em kernels de comunicação NCCL na GPU 0:

<!--en:a083b8f3-->
Ambas as GPUs mantêm o modelo de 36 blocos com um pico de ~16 GiB por placa (abaixo de nosso limite de 17 GiB), e cada passo leva ~5.5 s, com a GPU 0 passando mais de 90% do passo em kernels de comunicação NCCL — a menos de um sexto de nossa previsão analítica de 5 s. Sobre o NVLink 5 (900 GB/s por direção), os mesmos 11.5 GB de operações coletivas levam apenas ~13 ms, menos de um trigésimo do tempo de computação de 0.4 s.

<!--en:57aba994-->
Essa comparação também mostra *quando* fragmentar: um modelo cujo estado de treinamento cabe em uma única GPU junto com um microlote razoável (como nosso GPT de 18 blocos) treina muito mais rápido com paralelismo de dados e acumulação de gradientes (que se comunica uma única vez por passo global) do que com o FSDP via PCIe (que reúne novamente os pesos duas vezes a cada microlote).

<!--en:30ac03ff-->
## Resumo

<!--en:d634531c-->
O paralelismo de dados replica todos os $16N$ bytes de estado fp32 do Adam em cada GPU. O ZeRO particiona esse estado entre $k$ GPUs: o Estágio 1 fragmenta os momentos do otimizador ($8 + 8/k$ bytes/parâmetro) e o Estágio 2 também fragmenta os gradientes ($4 + 12/k$ bytes/parâmetro), ambos movendo exatamente os mesmos $2(k-1)S/k$ bytes por passo que um allreduce em anel. O Estágio 3 (FSDP) fragmenta também os pesos ($16/k$ bytes/parâmetro), reunindo os pesos de cada bloco para as passagens direta e reversa e aplicando reduce-scatter aos gradientes com $1.5\times$ o volume de comunicação do paralelismo de dados ($3(k-1)S/k$ bytes por GPU). A fragmentação permite que duas GPUs de 24 GiB treinem um GPT de 36 blocos cujo estado de 28.6 GiB não cabe em nenhuma das placas isoladamente.

<!--en:2294243a-->
## Exercícios

<!--en:93e21771-->
1. **Custo da fragmentação.** ● Conte a comunicação por GPU e por passo em unidades de $S = 4N$, os bytes de um conjunto completo de pesos ou gradientes em fp32.
    1. Uma variante do Estágio 3 do ZeRO mantém cada bloco reunido na memória desde sua passagem direta até o término de sua passagem reversa. Qual operação coletiva isso elimina, e de quanta economia de memória da :numref:`tab_mgp-zero` ela abre mão?
    1. O FSDP de precisão mista aplica all-gather aos pesos em bf16 e reduce-scatter aos gradientes em bf16, mantendo os fragmentos mestres de pesos e do Adam de cada GPU em fp32. Compare os bytes transferidos por passo com o paralelismo de dados em fp32 e sua memória por parâmetro com a última linha da :numref:`tab_mgp-zero`.
    1. Para o GPT de 36 blocos em $k = 2$ GPUs com o $\beta_\textrm{link}$ medido, de quantos tokens por GPU um passo precisaria para que a computação com checkpointing ($8N$ FLOPs/token a 83 TFLOP/s) igualasse o tempo de comunicação da :eqref:`eq_fsdp_comm`? Essas ativações cabem na placa, e por que a acumulação de gradientes não ajuda quando o FSDP reúne novamente os pesos a cada microlote?

<!--en:1f9dc34e-->
2. [extended] **Estado do otimizador fragmentado.** ● Implemente o Estágio 1 do ZeRO :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` manualmente a partir de `TRAIN_DDP` (:numref:`sec_multi_gpu_concise`) com `torch.optim.Adam`.
    1. Particione os tensores de parâmetros entre os ranks de modo que cada rank seja proprietário de aproximadamente $1/k$ dos parâmetros e execute o Adam apenas em seus tensores próprios; em seguida, transmita cada tensor atualizado a partir de seu proprietário com `dist.broadcast`. Verifique que os parâmetros coincidem com o Adam completo em DDP após vários passos e compare com `torch.distributed.optim.ZeroRedundancyOptimizer`.
    1. Meça a memória alocada e de pico da GPU em $k = 2$ e $k = 4$ com e sem fragmentação, e compare o total de bytes enviados pelo allreduce do DDP mais transmissões dos proprietários contra o reduce-scatter mais all-gather do Estágio 1.

<!--en:d13a5945-->
3. [code] **Paralelismo de tensores versus paralelismo de dados.** ● Considere o bloco MLP $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ com $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ e $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ distribuído entre $k$ dispositivos. O paralelismo de tensores (:numref:`fig_splitting`, :cite:`shoeybi2019megatron`) divide $\mathbf{W}_1$ por colunas e $\mathbf{W}_2$ por linhas.
    1. Mostre que cada dispositivo pode calcular uma saída parcial $n \times d$ sem comunicação e que somar as $k$ saídas parciais resulta em $\mathbf{Y}$. De qual operação coletiva a passagem direta precisa, e de qual a passagem reversa precisa para $\nabla_{\mathbf{X}}$?
    1. Compare os valores enviados por dispositivo e por passo sob paralelismo de tensores versus paralelismo de dados, e encontre a contagem de tokens $n$ abaixo da qual o paralelismo de tensores envia menos dados. Por que o paralelismo de tensores ainda assim fica restrito a domínios rápidos de NVLink dentro de um mesmo nó?
    1. Usando `parallelize_module` com `ColwiseParallel()` e `RowwiseParallel()` em uma `DeviceMesh` 1D, conte as operações coletivas diretas e reversas com `CommDebugMode`.
   :exlabel:`ex_mgp-tensor`

<!--en:8f3c0a63-->
2. [extended] **Estado do otimizador fragmentado.** ● Implemente o Estágio 1 do ZeRO :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` declarativamente a partir de `train_step` (:numref:`sec_multi_gpu_concise`) com `optax.adam`. Mantenha os parâmetros do modelo replicados (`P()`) e posicione as folhas de `nnx.state(opt)` com `fsdp_sharding`.
    1. Garanta que os parâmetros permaneçam replicados ao final de `train_step` via `jax.sharding.reshard`, se necessário, e verifique que as atualizações de parâmetros em múltiplos passos coincidem com o Adam replicado.
    1. Inspecione o passo compilado com `collective_megabytes` e compare suas operações coletivas e a memória ativa/de pico em $k = 2$ e $k = 4$ com a :numref:`tab_mgp-zero`.

<!--en:7d3b57ef-->
3. [code] **Paralelismo de tensores versus paralelismo de dados.** ● Considere o bloco MLP $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$ com $\mathbf{X} \in \mathbb{R}^{n \times d}$, $\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$ e $\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$ distribuído entre $k$ dispositivos. O paralelismo de tensores (:numref:`fig_splitting`, :cite:`shoeybi2019megatron`) divide $\mathbf{W}_1$ por colunas (`P(None, 'data')`) e $\mathbf{W}_2$ por linhas (`P('data', None)`).
    1. Mostre que cada dispositivo pode calcular uma saída parcial $n \times d$ sem comunicação e que somar as $k$ saídas parciais resulta em $\mathbf{Y}$. De qual operação coletiva a passagem direta precisa, e de qual a passagem reversa precisa para $\nabla_{\mathbf{X}}$?
    1. Compare os valores enviados por dispositivo e por passo sob paralelismo de tensores versus paralelismo de dados, e encontre a contagem de tokens $n$ abaixo da qual o paralelismo de tensores envia menos dados. Por que o paralelismo de tensores ainda assim fica restrito a domínios rápidos de NVLink dentro de um mesmo nó?
    1. Posicione $\mathbf{W}_1$ com `P(None, 'data')`, $\mathbf{W}_2$ com `P('data', None)` e $\mathbf{X}$ replicado em uma malha `Auto`, compile com jit as passagens direta e reversa e inspecione as operações coletivas emitidas.
   :exlabel:`ex_mgp-tensor`

<!--en:f98d8942-->
4. **Pré-busca do próximo bloco.** Na passagem direta sob o FSDP, seja $g$ o tempo de all-gather de um bloco e $c$ seu tempo de computação. Sem sobreposição, $L$ blocos levam $L(g + c)$; a pré-busca dispara o all-gather do bloco $l + 1$ enquanto o bloco $l$ é calculado.
    1. Mostre que a pré-busca reduz o tempo da passagem direta para $g + (L-1)\max(g, c) + c$ e explique por que nenhum escalonamento pode superar $L\max(g, c)$.
    1. Avalie $g$ e $c$ para um bloco do GPT de 36 blocos ($50$M de parâmetros, 2048 tokens/GPU, 83 TFLOP/s) em nosso enlace PCIe versus o NVLink 5 (900 GB/s), e indique quanto a pré-busca economiza em cada interconexão.

<!--en:3ee51ae5-->
[Discussões](https://d2l.discourse.group/t/36886)

<!--en:214c5972-->
ZeRO e Paralelismo de Dados Totalmente Fragmentado (FSDP)<br>**gargalo do estado 16N · estágios 1–3 do ZeRO · all-gather e reduce-scatter · ciclo de vida do FSDP · comunicação vs. memória**

<!--en:39dbafcc-->
::: {.slide title="Quando Apenas o Estado de Parâmetros 16N Excede a Memória da GPU"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:974ac1de-->
Dobrar nosso GPT de 1B de parâmetros de $18$ para $36$ blocos (largura $d = 2048$) produz um modelo de $1.92\text{B}$ de parâmetros cujo estado `float32` no Adam ($16N$ bytes) não cabe mais em uma RTX 4090 de $24\text{ GiB}$:

<!--en:842c633b-->
- **Por que o paralelismo de dados não ajuda:** o DDP padrão replica todos os $16\text{ B/param}$ ($28.6\text{ GiB}$) em cada GPU, de modo que quatro placas de $24\text{ GiB}$ ficam sem memória antes de processar um único token, exatamente como ocorre com uma placa.

<!--en:05f1f61d-->
::: {.slide title="Por Que Replicar o Estado entre k GPUs É Redundante"}

<!--en:5e1073f6-->
[Ideia Central]{.kicker}

<!--en:9cd5c2c2-->
- **Pesos ($\mathbf{W}_\ell$, $4\text{ B/param}$):** necessários apenas enquanto o bloco $\ell$ executa sua passagem direta ou reversa.

<!--en:e8f295e3-->
- **Gradientes ($\nabla\mathbf{W}_\ell$, $4\text{ B/param}$):** necessários apenas desde a passagem reversa do bloco $\ell$ até o passo do otimizador.

<!--en:534d7df8-->
- **Momentos do Adam ($\mathbf{m}, \mathbf{v}$, $8\text{ B/param}$):** acessados **apenas dentro da atualização elemento a elemento do Adam** ao final do passo — cada uma das $k$ GPUs precisa manter e atualizar apenas $1/k$ dos parâmetros.

<!--en:5d82e95a-->
::: {.slide title="Os Três Estágios do ZeRO: Memória por GPU vs. Estágio"}

<!--en:8c793f18-->
[Taxonomia do ZeRO]{.kicker}

<!--en:fc8e69f6-->
- **ZeRO-1 ($8 + 8/k\text{ B/param}$):** fragmenta os momentos do Adam $\mathbf{m}, \mathbf{v}$ entre $k$ GPUs ($21.4\text{ GiB}$ em $k=2$ para nosso GPT de $1.92\text{B}$).

<!--en:2f13cd68-->
- **ZeRO-2 ($4 + 12/k\text{ B/param}$):** fragmenta momentos + gradientes ($17.9\text{ GiB}$ em $k=2$) com o mesmo volume de comunicação $2\,\frac{k-1}{k}S$ do DDP.

<!--en:cf1ff427-->
- **ZeRO-3 / FSDP ($16/k\text{ B/param}$):** fragmenta pesos, gradientes e momentos ($14.3\text{ GiB}$ em $k=2$, deixando $\sim 10\text{ GiB}$ para ativações).

<!--en:40665bcf-->
::: {.slide title="Primitivas Coletivas por Trás do Treinamento Fragmentado"}

<!--en:67dff45d-->
[Operações Coletivas]{.kicker}

<!--en:66919a60-->
- **Allreduce em anel = reduce-scatter + all-gather:** decompõe uma soma de $\frac{2(k-1)}{k}S$ em duas meias operações coletivas de $\frac{k-1}{k}S$ bytes cada.

<!--en:cdd8936a-->
- **Reduce-scatter ($\text{Full } S \to \text{Summed } S/k$):** soma os gradientes entre as GPUs e entrega o fragmento $j$ à GPU proprietária $j$.

<!--en:0cf1cef3-->
- **All-gather ($\text{Shard } S/k \to \text{Full } S$):** reconstrói os pesos completos entre as GPUs no momento exato para uma camada ou após uma atualização fragmentada do otimizador.

<!--en:218963e7-->
::: {.slide title="Estágio 1 do ZeRO: Fragmentando os Momentos do Otimizador sem Custo Extra"}

<!--en:f2456114-->
[Estágio 1 do ZeRO]{.kicker}

<!--en:ae23fc50-->
- **Inserir o Adam entre as duas metades do allreduce:** (1) aplicar reduce-scatter aos gradientes ($\frac{k-1}{k}S$), (2) atualizar o $1/k$ próprio dos pesos com o $1/k$ próprio dos momentos do Adam, (3) aplicar all-gather aos pesos atualizados ($\frac{k-1}{k}S$).

<!--en:cea32378-->
- **Zero bytes extras de comunicação:** o tráfego total por GPU é $\frac{2(k-1)}{k}S$, idêntico ao DDP padrão enquanto reduz a memória de estado do Adam em $k\times$.

<!--en:f2093eb9-->
::: {.slide title="Estágio 2 do ZeRO: Reduce-Scatter Contínuo de Gradientes"}

<!--en:8d7acada-->
[Estágio 2 do ZeRO]{.kicker}

<!--en:6c2247a7-->
Por que reter todos os $4N$ bytes de gradientes até o fim da passagem reversa se cada GPU atualiza apenas $1/k$ dos parâmetros? O **Estágio 2 do ZeRO** funde a liberação de gradientes à passagem reversa:

<!--en:f90afe4c-->
- **Reduce-scatter em buckets durante `backward()`:** assim que a retropropagação termina de calcular os gradientes de um bloco ou bucket, as GPUs iniciam imediatamente um **reduce-scatter** nesse bucket.

<!--en:9c3b5f14-->
- **Desalocação imediata de fragmentos não próprios:** cada GPU retém apenas a fatia somada de $1/k$ do gradiente que lhe pertence e libera imediatamente as outras $(k-1)/k$ fatias de gradiente antes da execução do próximo bloco reverso.

<!--en:27e2a04b-->
- **Mesmo volume de comunicação do DDP:** ao longo de toda a passagem reversa e do all-gather de pesos pós-passo, cada GPU ainda transmite $\frac{2(k-1)}{k}S$ bytes no total, sem jamais materializar o tensor completo de gradientes $4N$ de uma só vez.

<!--en:f3e5680d-->
::: {.slide title="Estágio 3 do ZeRO (FSDP): Reunião e Liberação de Pesos por Bloco"}

<!--en:939754cb-->
[Paralelismo de Dados Totalmente Fragmentado]{.kicker}

<!--en:8f34fb2e-->
- **Fragmentando os pesos (estado total $16N/k$):** entre os usos, cada GPU armazena apenas $1/k$ dos pesos de cada bloco.

<!--en:ecf1f68b-->
- **Ciclo de vida por bloco:** antes de o bloco $\ell$ executar na **passagem direta**, um **all-gather** monta seus pesos completos em um buffer temporário, que é liberado assim que o bloco $\ell$ termina. Na **passagem reversa**, um segundo **all-gather** remonta os pesos do bloco $\ell$, seguido por um **reduce-scatter** dos gradientes do bloco $\ell$ e liberação imediata dos pesos.

<!--en:f3069360-->
::: {.slide title="Custo de Comunicação do FSDP: 1.5× o Volume do Paralelismo de Dados"}

<!--en:cd44412f-->
[Modelo de Comunicação]{.kicker}

<!--en:84b3ef16-->
- **$1.5\times$ o tráfego do DDP:** como o FSDP libera os pesos reunidos após a passagem direta, ele paga um all-gather extra na passagem reversa ($3$ fases coletivas vs. $2$).

<!--en:bd6d5aef-->
- **Lei de escala conforme $k$ cresce:** adicionar GPUs divide a memória estacionária ($16N/k \downarrow$), enquanto a comunicação por GPU sobe de $1.5\,S$ ($k=2$) em direção a $3S$ ($k \to \infty$).

<!--en:d3dd03aa-->
::: {.slide title="Medindo a Largura de Banda do All-Gather em Duas RTX 4090"}

<!--en:37794ebb-->
[Calibração do Enlace]{.kicker}

<!--en:60816398-->
Antes de executar nosso GPT de 36 blocos em $k = 2$ GPUs, calibramos $\beta_{\textrm{link}}$ para um all-gather de $256\text{ MiB}$ entre duas RTX 4090:

<!--en:af7e39d8-->
- **Taxa consistente via memória do host:** cada GPU envia $(k-1)/k = 1/2$ da saída de $256\text{ MiB}$ ($128\text{ MiB}$) a uma largura de banda de barramento de $\sim 2.2\text{--}2.3\text{ GB/s}$ ($\beta_{\textrm{link}} \approx 0.43\text{--}0.45\text{ ns/B}$), coincidindo com a taxa pura do enlace de allreduce da §{sec_multi_gpu_concise}.

<!--en:378ce7de-->
::: {.slide title="Prevendo Memória, Comunicação e Computação para o GPT de 1.9B"}

<!--en:649eb15a-->
[Previsão do Passo]{.kicker}

<!--en:d0078a9c-->
Agora prevemos o pico de memória, o tempo de comunicação e o tempo de computação de um passo do FSDP de nosso GPT de 36 blocos e $1.92\text{B}$ de parâmetros ($S = 4N = 7.7\text{ GB}$) em $k = 2$ GPUs com $b = 2$ sequências de $T = 1{,}024$ tokens por GPU e checkpointing de ativações por bloco:

<!--en:ffae7134-->
- **Previsão de memória ($\le 17\text{ GiB} < 24\text{ GiB}$):** estado fragmentado $16N/2 = 14.3\text{ GiB}$ + ativações com checkpointing ($\sim 1\text{ MiB/token} \times 2{,}048 \approx 2\text{ GiB}$) + 1–2 blocos reunidos ativos ($\sim 0.4\text{ GiB}$) $\approx 16.7\text{ GiB}$.

<!--en:061ae86e-->
- **Previsão de tempo ($\sim 5\text{ s}$ de comunicação vs. $0.4\text{ s}$ de computação):** em $k = 2$, cada GPU transmite $1.5\,S = 11.5\text{ GB}$ pelo enlace PCIe de $2.2\text{ GB/s}$ ($\sim 5.0\text{ s}$), dominando amplamente os $0.4\text{ s}$ de aritmética `tf32` ($8N$ FLOPs/token com checkpointing).

<!--en:297a373a-->
::: {.slide title="Inicialização em Dispositivo Meta e fully_shard no PyTorch" only="pytorch"}

<!--en:98bce545-->
[FSDP no PyTorch]{.kicker}

<!--en:43f4b79d-->
Para evitar alocar o estado completo de $28.6\text{ GiB}$ em qualquer GPU isolada durante a inicialização, construímos o modelo no dispositivo `'meta'` de memória zero, fragmentamos cada bloco com `fully_shard` e materializamos apenas os fragmentos locais via `to_empty`:

<!--en:9a4fa79a-->
- **Por que `fully_shard` envolve cada bloco individualmente:** envolver na fronteira de cada bloco garante que apenas um bloco de $50\text{M}$ de parâmetros ($\sim 200\text{ MB}$) passe por all-gather de cada vez, em vez de todo o modelo de $1.92\text{B}$ de parâmetros.

<!--en:a01b2fe4-->
::: {.slide title="Evitando Falta de Memória no Host na Inicialização Multiprocesso do FSDP" only="pytorch"}

<!--en:081c51a0-->
[Disciplina de Inicialização]{.kicker}

<!--en:e6288fc8-->
Quando o `torchrun` inicia $k$ processos trabalhadores em uma única máquina host, a inicialização ingênua do modelo pode esgotar a RAM do host ou a VRAM da GPU antes mesmo de o FSDP começar:

<!--en:d6b2012a-->
- **Armadilha 1 — materializar na GPU antes de `fully_shard`:** chamar `d2l.GPT(**config).to(device)` antes de `fully_shard` aloca $4N = 7.7\text{ GB}$ na placa; para modelos maiores ($7\text{B+}$), isso dispara imediatamente um erro de falta de memória (OOM) na CUDA.

<!--en:25bbfbd2-->
- **Armadilha 2 — $k$ cópias na RAM do host:** se todos os $k = 8$ processos construírem e inicializarem um modelo de $30\text{ GB}$ na RAM da CPU simultaneamente, eles consumirão $8 \times 30 = 240\text{ GB}$ de DRAM do host.

<!--en:9474ff4b-->
- **Padrão de produção:** construir em `torch.device('meta')` $\to$ aplicar `fully_shard` por bloco $\to$ alocar o armazenamento local de $1/k$ na GPU com `model.to_empty(device=device)` $\to$ inicializar ou carregar checkpoints diretamente nos objetos `DTensor` fragmentados.

<!--en:bdf836d1-->
::: {.slide title="Fragmentação Declarativa de Parâmetros e Ativações no JAX" only="jax"}

<!--en:4307d10f-->
[FSDP no JAX]{.kicker}

<!--en:9256a6b5-->
No JAX, o FSDP não exige código manual de all-gather nem de reduce-scatter: fragmentamos cada tensor de parâmetros ao longo de seu primeiro eixo divisível por $k$ (`fsdp_sharding`) e restringimos a saída de ativação de cada bloco para permanecer fragmentada por lote (`P('data')`):

<!--en:d7362e20-->
- Como os pesos dos blocos são fragmentados em `'data'` e as ativações dos blocos *também* são fragmentadas em `'data'`, o XLA emite automaticamente um all-gather dos pesos de cada bloco antes da multiplicação de matrizes e um reduce-scatter de seus gradientes de pesos na passagem reversa.

<!--en:b42d90d7-->
- **Correspondência exata de tráfego:** nos tamanhos de resultado HLO ($2 \times$ bytes enviados em $k=2$), o all-gather produz $2S \approx 15.0\text{ GB}$ (enviados $S = 7.5\text{ GB}$) e o reduce-scatter produz $S/2 \approx 3.8\text{ GB}$ (enviados $3.8\text{ GB}$), totalizando $11.3\text{ GB} \approx 1.5\,S$.

<!--en:c803ae9c-->
::: {.slide title="Inspecionando o Plano de Memória por GPU e Doação do XLA" only="jax"}

<!--en:6be3765f-->
[Plano de Memória do Compilador]{.kicker}

<!--en:4b51524b-->
Consultar `compiled.memory_analysis()` antes de executar um único passo confirma que o plano estático de memória do XLA cabe confortavelmente em $24\text{ GiB}$ por GPU:

<!--en:30c55f2f-->
- **Doação de buffers (`donate_argnums=(0, 1)`):** marca os buffers antigos de pesos fragmentados e de momentos do Adam ($10.7\text{ GiB} = 12N/2$) como reutilizáveis no próprio local para o estado atualizado; sem doação de buffers, manter simultaneamente os estados antigo e novo durante a atualização do otimizador exigiria $2 \times 10.7 = 21.4\text{ GiB}$ e causaria falta de memória.

<!--en:f7c44630-->
::: {.slide title="Passo Medido do FSDP: Pico de 16 GiB e 90% em Comunicação"}

<!--en:dbb2c465-->
[Verificação Experimental]{.kicker}

<!--en:c62bb76c-->
Executar o passo de nosso GPT de 36 blocos e $1.92\text{B}$ de parâmetros em duas RTX 4090 de $24\text{ GiB}$ confirma tanto nossas previsões de memória quanto as de tempo:

<!--en:02b7140a-->
- **A memória cabe com folga:** cada GPU atinge pico de **$\sim 16\text{ GiB}$** (abaixo de nosso limite de $17\text{ GiB}$), treinando um modelo com $28.6\text{ GiB}$ de estado que nenhuma das placas comportaria sozinha.

<!--en:8f6ea900-->
- **A comunicação domina via PCIe:** cada passo leva **$\sim 5.5\text{ s}$**, com a GPU 0 passando mais de **$90\%$ do passo ($\sim 5.0\text{ s}$) dentro de kernels de comunicação NCCL** e apenas $\sim 0.4\text{ s}$ em aritmética.

<!--en:b31c925b-->
::: {.slide title="FSDP via PCIe pela Memória do Host vs. Malhas NVLink 5"}

<!--en:1c7e2089-->
[Sensibilidade à Interconexão]{.kicker}

<!--en:92c65c19-->
- **PCIe 4.0 via memória do host ($\sim 2.2\text{ GB/s}$):** mover $1.5\,S = 11.5\text{ GB}$ leva $\sim 5.0\text{ s}$ contra $0.40\text{ s}$ de computação, deixando o passo fortemente limitado pelo enlace ($\sim 7\%$ de fração de computação).

<!--en:580b942d-->
- **NVLink 4/5 ($450\text{--}900\text{ GB/s}$):** os mesmos $11.5\text{ GB}$ terminam em $13\text{--}26\text{ ms}$, abaixo do tempo de computação do passo inteiro nessas GPUs ($14\text{--}32\text{ ms}$ no pico `bf16` das GPUs B200/H100).

<!--en:5f61af62-->
- **Pré-busca de blocos:** sobrepor o all-gather do bloco $\ell+1$ à computação do bloco $\ell$ oculta completamente a comunicação quando $g \le c$.

<!--en:bd7a3f83-->
::: {.slide title="Quando Fragmentar vs. Replicar com Acumulação de Gradientes"}

<!--en:69e9d074-->
[Guia de Decisão]{.kicker}

<!--en:4c286512-->
- **Quando $16N$ cabe (ex.: GPT de 1B em $24\text{ GiB}$):** use **DDP + acumulação de gradientes** — as GPUs se comunicam apenas **uma vez por passo global** após o término de todos os $m$ microlotes.

<!--en:9c457b05-->
- **Por que o FSDP perde via PCIe em passos acumulados:** o FSDP libera os pesos após cada bloco, sendo forçado a reunir novamente todos os pesos **duas vezes em cada microlote** ($2m\times$ de tráfego extra no PCIe).

<!--en:a9e82535-->
- **Escada de progressão:** DDP $\to$ ZeRO-1/2 $\to$ ZeRO-3 (FSDP) somente conforme a demanda de memória exigir.

<!--en:82d02841-->
::: {.slide title="Teste de Conceitos: Memória no ZeRO, Tráfego no FSDP e Enlaces"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:dedd14db-->
Resolva três cenários de fragmentação ($S = 4N$: bytes de uma cópia completa em `float32` dos pesos ou gradientes):

<!--en:f15dc987-->
1. $N = 4 \times 10^9$ parâmetros ($16N = 64\text{ GB}$ de estado `float32` do Adam) em $k = 4$ GPUs: quantos GB de estado cada GPU mantém após a passagem reversa sob **DDP**, **ZeRO-1**, **ZeRO-2** e **ZeRO-3 (FSDP)**?

<!--en:f7419112-->
2. O FSDP de precisão mista mantém seus fragmentos em `float32`, mas aplica all-gather aos pesos e reduce-scatter aos gradientes em `bfloat16` ($2\text{ B}$). Quantos bytes por GPU ele transmite por passo em comparação ao DDP em `float32`?

<!--en:a2522324-->
3. Ao escalar o FSDP de $k = 2$ GPUs para $k = 64$ GPUs, por qual fator muda a memória de estado por GPU, e por qual fator muda o volume de comunicação por GPU por passo?

<!--en:557b98b6-->
**Respostas:**

<!--en:3da1bef2-->
1. **DDP ($16N$):** $\mathbf{64\text{ GB}}$; **ZeRO-1 ($(8 + 8/k)N = 10N$):** $\mathbf{40\text{ GB}}$; **ZeRO-2 ($(4 + 12/k)N = 7N$):** $\mathbf{28\text{ GB}}$; **ZeRO-3 / FSDP ($16N/k = 4N$):** $\mathbf{16\text{ GB}}$ por GPU.

<!--en:c582273f-->
2. **Menos tráfego que o DDP em `float32`:** reduzir pela metade o tipo de dados coletivo para `bfloat16` reduz $S_{\textrm{comm}}$ pela metade, de $4N \to 2N = S/2$, de modo que as 3 fases do FSDP movem $\frac{3(k-1)}{k} \frac{S}{2} = \mathbf{1.5\,\frac{k-1}{k}S}$ bytes ($25\%$ *menos* bytes do que os $\frac{2(k-1)}{k}S$ do DDP em `float32`).

<!--en:89b4cc07-->
3. **A memória cai em $32\times$** ($16N/2 \to 16N/64$), enquanto **a comunicação por GPU cresce quase $2\times$** (de $3(1/2)S = 1.5\,S$ em $k=2$ para $3(63/64)S \approx 2.95\,S$ em $k=64$).

<!--en:9a53155d-->
::: {.slide title="Resumo: Estágios 1–3 do ZeRO e Contrapartidas do FSDP"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:d851a9dd-->
| Estratégia | Fragmentado entre $k$ GPUs | Memória / parâm. (`fp32` Adam) | Operações coletivas por passo | Bytes enviados / GPU ($S = 4N$) |

<!--en:2e6299c4-->
| **DDP padrão** | Apenas minilote | $16\text{ B}$ | 1 allreduce | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:7123e5aa-->
| **Estágio 1 do ZeRO** | Momentos do otimizador ($\mathbf{m}, \mathbf{v}$) | $8 + \frac{8}{k}\text{ B}$ | 1 reduce-scatter + 1 all-gather | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:62977595-->
| **Estágio 2 do ZeRO** | Momentos + gradientes ($\nabla \mathbf{W}$) | $4 + \frac{12}{k}\text{ B}$ | Reduce-scatter em buckets + 1 all-gather | $\frac{2(k-1)}{k}S < 2S$ |

<!--en:4432a1a5-->
| **Estágio 3 do ZeRO (FSDP)** | Momentos + grads + pesos ($\mathbf{W}$) | **$\frac{16}{k}\text{ B}$** | 2 all-gathers + 1 reduce-scatter | **$\frac{3(k-1)}{k}S < 3S$** |

<!--en:7014f3c6-->
| **FSDP com comun. `bf16`** | Todo o estado (fragmentos mestres em `fp32`) | $\frac{16}{k}\text{ B}$ (+ bloco ativo) | 2 all-gathers em `bf16` + 1 RS em `bf16` | $\frac{1.5(k-1)}{k}S < 1.5S$ |
