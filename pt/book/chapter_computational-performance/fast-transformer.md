<!--en:919572c4-->
# Estudo de Caso: Otimizando um Transformer

<!--en:10bac504-->
Cada seção deste capítulo isolou uma causa para a lentidão de um passo de treinamento e a mudança que a remove: sobrecarga de despacho no host, tráfego de memória de pequenos kernels, formatos numéricos largos e limites de uma única GPU. Um passo real de treinamento sofre de várias delas ao mesmo tempo, e remover uma desloca o gargalo para as demais. Aqui tomamos um único modelo, como faria um praticante, e perguntamos quão mais rápido seu passo de treinamento pode ficar — e em que ordem as mudanças devem ser aplicadas.

<!--en:5f655c8f-->
O modelo é o GPT da :numref:`sec_gpt` com sua largura dobrada para 512 (19 milhões de parâmetros). Um passo de treinamento em 64 janelas de 128 bytes ($8{,}192$ tokens) realiza cerca de $6 \times 1.9 \times 10^{7} \times 8{,}192 \approx 9 \times 10^{11}$ FLOPs: dois por parâmetro e token na passagem direta e quatro na passagem reversa. Em uma RTX 4090 ($165\text{ TFLOP/s}$ em bf16), a aritmética precisa de menos de $6\text{ ms}$. Um passo simples em fp32 com o AdamW leva cerca de $25\text{ ms}$. Apenas o formato numérico responde por cerca de $6\text{ ms}$ dessa diferença de $19\text{ ms}$ (os Tensor Cores em tf32 operam à metade da taxa de bf16, exigindo $11\text{ ms}$); os cerca de $13\text{ ms}$ restantes correspondem ao tempo em que os Tensor Cores operam abaixo do pico ou ficam ociosos.

<!--en:372e98c0-->
Seguimos o método da :numref:`sec_perf_model`: contar, prever, medir e explicar a diferença. Antes de cada mudança, o perfil do passo anterior limita quanto a mudança pode ganhar; depois dela, comparamos. Cada mudança é medida cumulativamente sobre as anteriores. A seção conclui verificando que o passo mais rápido ainda treina o modelo e contabilizando para onde vai seu tempo restante.

<!--en:b189bb62-->
## Configuração Experimental

<!--en:e48e6dae-->
Toda mudança nesta seção é avaliada pela mesma medição, de modo que o modelo, os dados e o benchmark de vazão permanecem fixos do início ao fim.

<!--en:7cd743b6-->
### Modelo e Dados

<!--en:22c84e42-->
Treinamos `d2l.GPT` (veja a :numref:`sec_gpt`): seis blocos pré-normalizados com oito cabeças de atenção cada um, embeddings rotacionais de posição, RMSNorm, SwiGLU e um embedding de entrada compartilhado com a camada de saída. Os dados são janelas de 128 bytes do WikiText-103 sorteadas em deslocamentos aleatórios sobre o vocabulário de 256 bytes (`d2l.WikiText103`, na :numref:`sec_test_models`).

<!--en:b619a793-->
Dobramos a largura de 256 para 512 para que os produtos de matrizes fiquem confortavelmente no regime limitado por computação (veja a :numref:`sec_perf_model`). Multiplicar uma matriz de ativações $n \times d$ por uma matriz de pesos $d \times d'$ realiza $2ndd'$ FLOPs e move $b(nd + dd' + nd')$ bytes ($b$ bytes por elemento). Para $n = 8{,}192$ tokens na largura $d = 512$, as projeções dos blocos atingem $125\text{--}185\text{ FLOP/byte}$ em tf32 ($b = 4$) e $250\text{--}370\text{ FLOP/byte}$ em bf16 ($b = 2$), bem acima dos pontos de crista da RTX 4090 ($82\text{ FLOP/byte}$ para tf32 e $164\text{ FLOP/byte}$ para bf16). Um formato numérico mais rápido encurta, portanto, esses produtos diretamente. Na largura 256, eles ficam sobre o ponto de crista (Exercício :exref:`ex_ft-width`).

<!--en:88dd9141-->
O corpus de treinamento de 270 MB cabe na memória da GPU como um array plano de bytes. A próxima célula o coloca na GPU, define `windows` para amostrar minilotes diretamente no dispositivo sem transferências pelo host e constrói o modelo.

<!--en:d3da2a04-->
A 16 bytes por parâmetro (peso, gradiente e dois momentos do Adam), o estado de treinamento de 19M de parâmetros ocupa apenas $0.3\text{ GiB}$, não exigindo acumulação de gradientes nem fragmentação (veja a :numref:`sec_memory_precision` e a :numref:`sec_sharding`). Manter o corpus na GPU também isola o passo de treinamento do pipeline de entrada (veja a :numref:`sec_hardware`).

<!--en:48bb432b-->
### Medição de Vazão

<!--en:f2f7d6b5-->
Medimos a vazão de treinamento de ponta a ponta em tokens por segundo, incluindo amostragem de minilotes, passagens direta e reversa e atualização do otimizador:

<!--en:dc883e31-->
| configuração | valor |

<!--en:8ce23b56-->
| hardware | 1 de 4 GPUs RTX 4090 (2 e 4 para paralelismo de dados) |

<!--en:23c950f8-->
| modelo | `d2l.GPT`: 6 blocos, largura 512, 8 cabeças, vocabulário de bytes, contexto 128 |

<!--en:286470b8-->
| dados | janelas aleatórias de 128 bytes do WikiText-103 sorteadas na GPU a cada passo |

<!--en:cb5dd6bc-->
| otimizador | AdamW ($\text{lr} = 10^{-3}$, decaimento de pesos $0.01$) |

<!--en:c1181ceb-->
| precisão | fp32 com produtos de matrizes em tf32 até a introdução do bf16 |

<!--en:db43d119-->
| cronometragem | `d2l.Benchmark`: 20 passos de aquecimento e depois 3 janelas de 50 passos entre sincronizações do dispositivo |

<!--en:563919d3-->
| resultado | mediana de tokens/s nas 3 janelas, razão sobre a configuração anterior mantida e dispersão relativa entre janelas |

<!--en:ba0fd0f2-->
`tokens_per_second` aplica essas regras via `d2l.Benchmark` (veja a :numref:`sec_perf_model`). `record` armazena cada resultado e imprime sua aceleração sobre a configuração anterior mantida junto com a dispersão relativa nas três janelas de medição ($\text{range} / \text{median}$). Configurações passadas com `kept=False` são armazenadas como ramos sobre os quais as configurações seguintes não se apoiam.

<!--en:0edb1c45-->
Passos que realizam trabalho substancial no host são sensíveis à atividade em segundo plano do host e apresentam dispersão entre janelas maior do que passos compilados ou capturados em grafo. Como a carga diária do host varia mais do que janelas consecutivas em uma única execução, lemos as razões de aceleração com uma casa decimal e confiamos em pequenos ganhos de poucos pontos percentuais apenas quando o perfil os prevê.

<!--en:64e136d2-->
## Uma Única GPU

<!--en:ac4893f1-->
Primeiro otimizamos o passo de treinamento em uma única GPU, uma mudança por vez, partindo da implementação de referência da :numref:`sec_gpt`.

<!--en:004cc0c6-->
### Baseline

<!--en:e2521df9-->
O *baseline* (linha de base) é o passo padrão de treinamento da :numref:`sec_gpt` com o AdamW: passagem direta, perda de entropia cruzada, passagem reversa e atualização de parâmetros.

<!--en:0cb5b086-->
O passo roda em modo eager: o Python e o autograd despacham cada operação direta e reversa como disparos individuais de kernels, enquanto o AdamW (`fused=True`) atualiza todos os parâmetros e momentos em poucos kernels fundidos. `make_step` encapsula o passo de treinamento; seus argumentos `forward` e `bf16` dão suporte às modificações nas subseções seguintes.

<!--en:ca239df1-->
`train_step` é compilado com `nnx.jit` como em `d2l.train_steps` (veja a :numref:`sec_test_models`). Ele recebe o modelo e o otimizador como argumentos e calcula a perda de entropia cruzada a partir de logits em fp32.

<!--en:add6011f-->
Como esperado, as janelas do baseline dispersam-se cerca de dez vezes mais do que nas configurações posteriores por causa do trabalho no host a cada passo. Para ver onde o passo gasta seu tempo, `profile` registra cinco passos com `d2l.kernel_times`, exibe o detalhamento com `d2l.show_profile` (veja a :numref:`subsec_perf-profiler`) (tempo total de kernels no dispositivo contra o tempo real do passo, a parcela ocupada por produtos de matrizes incluindo kernels fundidos de atenção e os principais kernels) e salva o perfil para nossa contabilização final.

<!--en:e7b580e3-->
O dispositivo executa kernels durante quase todo o passo, com produtos de matrizes consumindo cerca de dois terços do tempo. Como o host acompanha o ritmo na maior parte do tempo, o gargalo do passo está no trabalho do dispositivo.

<!--en:4ee7e692-->
O terço restante fora dos produtos de matrizes fragmenta-se entre muitos kernels curtos (SwiGLU, embeddings rotacionais, somas residuais e RMSNorm), cada um lendo e gravando na memória do dispositivo e sendo, portanto, limitado pela largura de banda de memória (veja a :numref:`subsec_comp-fusion`).

<!--en:4ffed5a8-->
Como `nnx.jit` compila o passo inteiro, o XLA já fundiu as operações elemento a elemento nos kernels vizinhos. O terço do tempo de dispositivo fora dos produtos de matrizes vai para esses kernels fundidos, que continuam limitados pelos bytes que movimentam.

<!--en:6e21ac95-->
### Sobrecarga no Host e Pequenos Kernels

<!--en:64ec4c6f-->
Dois remédios visam o tempo gasto fora dos produtos de matrizes, e o perfil limita quanto cada um pode ganhar. O limite vem da *lei de Amdahl* :cite:`Amdahl.1967`: se uma mudança acelera uma fração $f$ do passo por um fator $s$, o passo como um todo acelera por $1/(1 - f + f/s)$, valor que permanece abaixo de $1/(1 - f)$ por maior que $s$ se torne. Aplicada aos dois remédios:

<!--en:e9d55357-->
1. *Reduzir a sobrecarga no host* ataca intervalos ociosos em que o dispositivo espera pelo host (veja a :numref:`sec_perf_model`); sua aceleração é limitada pela fração ociosa do passo.

<!--en:b48edb4d-->
2. *Fusão de kernels* mescla cadeias de kernels elemento a elemento limitados por largura de banda para que arrays intermediários permaneçam no chip; sua aceleração é limitada pelo tempo de dispositivo fora das multiplicações de matrizes.

<!--en:50679eec-->
Nosso baseline está no segundo regime: a GPU fica ociosa por apenas poucos por cento do passo, enquanto os kernels fora de multiplicações de matrizes consomem $8.8\text{ ms}$ dos $24.5\text{ ms}$ de tempo de dispositivo. Mesmo que a compilação eliminasse todos os kernels fora de multiplicações de matrizes e todos os intervalos ociosos, o passo encolheria até os $15.6\text{ ms}$ dos produtos de matrizes — no máximo uma aceleração de $1.6\times$. `torch.compile` (veja a :numref:`sec_compilation`) funde operações elemento a elemento nas passagens direta e reversa mantendo intactos os produtos de matrizes e a atualização fundida do otimizador. Passar `mode='reduce-overhead'` e `dynamic=False` também captura grafos CUDA de forma estática (veja a :numref:`subsec_comp-overhead`), eliminando agora os poucos por cento de ociosidade do host e impedindo que o despacho pelo host se torne um gargalo quando a execução no dispositivo encolher mais adiante. Primeiro, verificamos que o modelo compilado coincide com os logits em modo eager.

<!--en:95653a90-->
Nosso passo já está fundido pelo XLA e a GPU espera por apenas 2% do passo, de modo que reduzir o trabalho no host pode ganhar no máximo 2% neste momento. Removemos esse custo mesmo assim porque se trata de um custo fixo por passo que viria à tona assim que otimizações posteriores encurtassem a execução no dispositivo. Em cada chamada, `nnx.jit` percorre os objetos Python do modelo e do otimizador para extrair e atualizar seus arrays. Abaixo, medimos essa sobrecarga de percurso em uma função vazia usando `nnx.jit` simples, `nnx.jit(..., graph=False)` (modo de árvore) e `nnx.jit_partial(..., graph=False)` (que vincula o estado do modelo e do otimizador uma única vez para que cada passo passe apenas o minilote).

<!--en:efbe0e70-->
Os logits compilados coincidem até quatro dígitos significativos (pequenas diferenças surgem do arredondamento reordenado em fp32 dentro de kernels fundidos, amplificado pelos produtos de matrizes em tf32). A vazão sobe mais de 10%, bem dentro do limite superior de $1.6\times$.

<!--en:ef5be11b-->
Uma chamada vazia via `nnx.jit` leva quase $9\text{ ms}$ de tempo de host, mais de um terço do tempo de dispositivo do passo. Esse custo permanece oculto apenas enquanto o host se mantém à frente do dispositivo; passar para o percurso em árvore remove a maior parte dele, e vincular o estado com `nnx.jit_partial` elimina quase todo o restante. Em seguida, verificamos que `nnx.jit_partial` produz perdas e atualizações de pesos idênticas às de `nnx.jit`.

<!--en:806378e2-->
Os pesos atualizados concordam exatamente, e a vazão sobe cerca de 1%, dentro do limite de 2% e da faixa de ruído do baseline.

<!--en:31c0eecb-->
Um segundo perfil mostra como o passo mudou:

<!--en:a3c71f7b-->
O dispositivo permanece ocupado durante quase todo o passo, e os produtos de matrizes respondem agora por cerca de dois terços ou mais do tempo de dispositivo.

<!--en:9b24db13-->
O tempo de dispositivo por passo caiu de $24.5\text{ ms}$ para $22.3\text{ ms}$ e os intervalos entre kernels desapareceram: a fusão pelo Inductor cortou $2.2\text{ ms}$ (um quarto do tempo fora de multiplicações de matrizes), enquanto a reprodução de grafos CUDA fechou cerca de $1\text{ ms}$ de lacunas de disparo no host.

<!--en:87e85438-->
Os tempos de kernels no dispositivo não mudam porque `nnx.jit_partial` reduziu apenas a sobrecarga de despacho no lado do host.

<!--en:71b3041c-->
### Precisão Reduzida

<!--en:7b0effe6-->
Com a GPU ocupada e os produtos de matrizes dominando o tempo de dispositivo, o próximo passo é acelerar os produtos de matrizes. Passar de tf32 para bf16 dobra a vazão de pico dos Tensor Cores da RTX 4090 para $165\text{ TFLOP/s}$ e reduz pela metade o consumo de memória das ativações em bf16 (veja a :numref:`sec_memory_precision`). Se os produtos de matrizes ocupam uma fração $f \in [2/3, 0.7]$ do passo e apenas eles dobram de velocidade, o passo encolhe para $1 - f/2$ de seu tempo — uma aceleração de cerca de $1.5\times$ (subindo rumo a $2\times$ se os kernels fora de multiplicações de matrizes também moverem metade dos bytes).

<!--en:42c8a73f-->
Aplicamos a receita de precisão mista da :numref:`subsec_mp-mixed`: produtos de matrizes (incluindo a atenção) e operações intermediárias elemento a elemento rodam em bf16, enquanto pesos mestres, gradientes, momentos do Adam, normalizações, a perda e o fluxo residual permanecem em fp32 (manter o fluxo residual em fp32 evita que pequenas atualizações dos blocos desapareçam por arredondamento no significando de 8 bits do bf16). Como o bf16 iguala a faixa de expoente do fp32, nenhum escalonamento de perda é necessário. Antes de cronometrar, verificamos que a passagem direta em bf16 concorda com os logits em fp32 dentro da precisão do bf16 (~1%).

<!--en:257a48f7-->
`torch.autocast` aplica precisão mista por operação (veja a :numref:`sec_numerics`), convertendo produtos de matrizes e entradas de atenção para bf16 enquanto mantém embeddings, normalizações, o fluxo residual e o softmax da perda em fp32.

<!--en:15fe7903-->
`d2l.to_bf16` (na :numref:`subsec_mp-mixed`) define `dtype=jnp.bfloat16` nas camadas lineares enquanto deixa `param_dtype` e todas as demais camadas (embeddings, normalizações e a projeção de saída compartilhada) em fp32.

<!--en:b3a4b55f-->
Os logits em bf16 concordam com o fp32 dentro de 1%.

<!--en:30c686b4-->
A vazão sobe cerca de $1.75\times$ — superando os $1.55\times$ previstos apenas pela redução à metade da fatia de 71% dos produtos de matrizes, pois as GEMMs em bf16 operam com maior utilização que em tf32 e os kernels intermediários fundidos movem ativações bf16 de 2 bytes em vez de pontos flutuantes de 4 bytes. Note que `F.scaled_dot_product_attention` já vinha usando um kernel fundido de FlashAttention desde o baseline.

<!--en:1e5b2b97-->
A vazão sobe $1.45\times$, logo abaixo dos $1.48\times$ previstos apenas pela redução à metade da fatia de 65% dos produtos de matrizes, indicando que os kernels fora de multiplicações de matrizes não aceleraram. Um dos responsáveis é a atenção: por padrão, `jax.nn.dot_product_attention` usa a implementação do XLA, que materializa a matriz completa de atenção na memória do dispositivo (veja a :numref:`sec_attention-at-scale`). Agora que as ativações estão em precisão de 16 bits, podemos alternar para o kernel fundido de FlashAttention do cuDNN (`implementation='cudnn'`), que mantém as pontuações de atenção no chip.

<!--en:999eb9ad-->
Instanciamos `model16` a partir de `FusedGPT` com os mesmos parâmetros convertidos para bf16, verificamos que seus logits ainda concordam com a referência `high` em fp32 dentro de 1% e avaliamos o desempenho do passo de treinamento:

<!--en:a19098d0-->
Alternar para a atenção fundida do cuDNN eleva a vazão em mais um terço mantendo a concordância de 1% nos logits, levando a aceleração combinada de bf16 + atenção fundida para perto de $2\times$.

<!--en:6b78e7c5-->
### Minilotes Maiores

<!--en:ec0b5f63-->
Aumentar o tamanho do minilote amortiza custos fixos por passo sobre mais tokens. Como o dispositivo já fica ocupado durante todo o passo, apenas o trabalho no dispositivo que escala com a contagem de parâmetros, e não com a contagem de tokens, pode ser amortizado:

<!--en:a2b4f68a-->
- O AdamW lê pesos, gradientes e dois momentos, e grava pesos e dois momentos ($28\text{ bytes/param}$ em fp32).

<!--en:811c3291-->
- A precisão mista converte os pesos mestres de fp32 para bf16 na passagem direta e os gradientes dos pesos de bf16 de volta para fp32 na passagem reversa ($12\text{ bytes/param}$).

<!--en:0daa2ff8-->
Juntos, esses passos movem $40\text{ bytes/param}$, ou $0.76\text{ GB/step}$. Com $1.0\text{ TB/s}$ de largura de banda de memória, esse trabalho fixo leva cerca de $0.75\text{ ms}$ — aproximadamente $1/16$ de um passo em bf16 de $12\text{--}13\text{ ms}$ no tamanho de lote 64. Multiplicar o minilote por $8\times$, de 64 para 512 janelas ($65{,}536$ tokens), amortiza $7/8$ desse custo fixo, prevendo um ganho de vazão em torno de 5%.

<!--en:e03485ba-->
Mesmo um ganho modesto em uma única GPU vale a pena porque o paralelismo de dados só escala bem quando o tempo do passo por GPU é muito maior que a redução global allreduce dos gradientes (veja a :numref:`subsec_ft-dp`). Tenha em mente, porém, que lotes maiores reduzem a eficiência amostral assim que o tamanho do lote ultrapassa o tamanho crítico de lote (veja a :numref:`sec_batch_size`, Exercício :exref:`ex_ft-target`). Como a memória de ativações cresce linearmente com o tamanho do lote, registramos também o pico de memória além dos pesos e do estado do otimizador (veja a :numref:`subsec_mp-measuring`).

<!--en:a236c7f5-->
No tamanho de lote 512, a memória de ativações usa cerca de um terço dos $24\text{ GiB}$ da GPU, e a vazão aumenta em alguns pontos percentuais (o Exercício :exref:`ex_ft-fixed` separa o custo fixo por passo do custo por token ao longo de diferentes tamanhos de lote). Um terceiro perfil mostra a divisão no tamanho de lote 512:

<!--en:08549914-->
O dispositivo permanece ocupado durante todo o passo: produtos de matrizes (incluindo a atenção fundida) consomem pouco menos de 60% do tempo, enquanto kernels fundidos limitados por largura de banda para RMSNorm, SwiGLU, embeddings rotacionais e conversões fp32/bf16 consomem o restante.

<!--en:d3e5e3e9-->
### Checkpointing de Ativações

<!--en:388405c0-->
O checkpointing de ativações (veja a :numref:`subsec_mp-checkpointing`) economiza memória armazenando apenas a entrada de cada bloco durante a passagem direta e recalculando suas ativações internas durante a passagem reversa. Como o tamanho de lote 512 usa apenas um terço da memória da GPU, o checkpointing é desnecessário aqui e só pode desacelerar o passo. Podemos prever essa desaceleração de duas maneiras:

<!--en:3a5cc03e-->
1. *Pela contagem de FLOPs*: recalcular a passagem direta eleva a aritmética dos blocos por token de $6$ para $8\text{ FLOPs/param}$, prevendo $6/8 = 0.75$ da vazão sem checkpointing.

<!--en:aafccd39-->
2. *Cronometrando a passagem direta*: abaixo, cronometramos uma passagem direta isolada $t_{\text{fwd}}$ no tamanho de lote 512 e calculamos $1 / (1 + t_{\text{fwd}} / t_{\text{step}})$.

<!--en:37418439-->
Comparar `t_forward` com a duração completa do passo `t_step` no tamanho de lote 512 prevê a fração de vazão `1 / (1 + t_forward / t_step)` retida quando a passagem direta de cada bloco é repetida:

<!--en:280ca79a-->
Ambas as estimativas concordam: a passagem direta leva cerca de um terço do passo, de modo que repeti-la deve reter pelo menos três quartos da vazão (um pouco mais porque os embeddings e a projeção de saída não usam checkpointing). Envolvemos agora cada bloco em `Checkpointed`, verificamos a igualdade dos logits e medimos tanto a vazão (`kept=False`) quanto a memória de ativações.

<!--en:218b5197-->
`Checkpointed` chama `torch.utils.checkpoint.checkpoint`.

<!--en:62cdf357-->
`Checkpointed` chama `nnx.remat`.

<!--en:de8f8c35-->
O checkpointing reduz a memória de ativações em cerca de dois terços mantendo mais vazão do que o tempo isolado da passagem direta previa.

<!--en:e5cedc44-->
A vazão cai para $0.85\times$ (acima do limite de $0.77\times$). Como a divisão dos kernels revela, recalcular os produtos de matrizes dos blocos adiciona $14\text{ ms}$ (próximo dos $17\text{ ms}$ de todos os produtos diretos incluindo a projeção de saída), ao passo que recalcular os kernels fora de multiplicações de matrizes adiciona apenas $3\text{ ms}$ em vez de $13\text{ ms}$: o Inductor funde as operações elemento a elemento recalculadas diretamente nos kernels reversos que as consomem, tornando seu recálculo quase gratuito em tráfego de memória.

<!--en:89a12121-->
A vazão cai para $0.79\times$ (acima do limite de $0.76\times$) porque o XLA funde de maneira semelhante o trabalho elemento a elemento recalculado na passagem reversa (Exercício :exref:`ex_ft-remat`).

<!--en:42d40006-->
O checkpointing é essencial quando um modelo ou tamanho de lote excederia a memória do dispositivo, mas aqui há memória de sobra; por isso, deixamo-lo de fora das configurações a seguir.

<!--en:51b150e0-->
## Paralelismo de Dados

<!--en:2a9c3ff4-->
Nosso passo mais rápido em uma única GPU deixa três das quatro RTX 4090 da máquina ociosas. Antes de executar em múltiplas GPUs, usamos o modelo de custo da :numref:`subsec_mg-accounting` para prever o ganho de velocidade com paralelismo de dados.

<!--en:88d16aaa-->
### Ganho de Velocidade Previsto

<!--en:bde51d0f-->
No paralelismo de dados (:numref:`sec_multi_gpu`), cada uma das $k$ GPUs mantém uma réplica do modelo, calcula gradientes em seu próprio minilote e soma os gradientes por meio de um allreduce de tamanho $S$ bytes em $c$ buckets:

<!--en:aed69938-->
Em nossa máquina PCIe sem acesso ponto a ponto, as transferências entre GPUs passam pela memória do host a uma largura de banda de barramento de aproximadamente $2.4\text{ GB/s}$ (:numref:`sec_multi_gpu_concise`), ou $\beta_{\textrm{link}} \approx 0.42\text{ ns/byte}$. Sob escalamento fraco (tamanho de lote por GPU fixo), a latência por bucket $c\,\alpha$ fica abaixo de um milissegundo e é desprezível diante de dezenas de milissegundos de tempo de passo, simplificando o tempo de passo sem sobreposição para:

<!--en:55ffa62c-->
para um multiplicador de vazão de $k\, t_{\textrm{step}}(1) / (t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k))$. Adicionar uma segunda GPU aumenta a vazão somente se $t_{\textrm{allreduce}}(2) < t_{\textrm{step}}(1)$.

<!--en:1ec601a0-->
Para nosso GPT de 19M de parâmetros, os gradientes em fp32 ocupam $S = 76\text{ MB}$, resultando em $t_{\textrm{allreduce}}(2) \approx S\beta_{\textrm{link}} \approx 31\text{ ms}$ em duas GPUs e $t_{\textrm{allreduce}}(4) \approx 1.5\,S\beta_{\textrm{link}} \approx 47\text{ ms}$ em quatro:

<!--en:213a189d-->
- *fp32 compilado com lote 64 por GPU* ($t_{\textrm{step}}(1) \approx 22\text{ ms}$): o allreduce leva mais tempo que o próprio passo. A :eqref:`eq_ft-dp` prevê uma *desaceleração* em 2 GPUs ($\sim 0.85\times$) e apenas $\sim 1.3\times$ em 4 GPUs.

<!--en:6a721c0d-->
- *bf16 compilado com lote 512 por GPU* ($t_{\textrm{step}}(1) \approx 90\text{--}100\text{ ms}$): o passo é muito mais longo que o allreduce, prevendo $\sim 1.5\times$ em 2 GPUs e $2.6\text{--}2.7\times$ em 4 GPUs.

<!--en:fce541e2-->
Como os frameworks sobrepõem os buckets de allreduce de gradientes à passagem reversa (:numref:`fig_ddp_overlap`), a :eqref:`eq_ft-dp` costuma ser um limite inferior para o ganho de velocidade, e a margem acima dela mede quanta comunicação foi ocultada atrás da computação reversa. Isso não é garantido: os kernels de cópia do NCCL competem com a passagem reversa pela mesma GPU (:numref:`subsec_mgp-scaling`), e essa contenção pode consumir a margem.

<!--en:6d8d56d0-->
### Ganho de Velocidade Medido

<!--en:c0f81e82-->
`data_parallel(k, bf16, batch_size)` mede a vazão de treinamento em $k$ GPUs juntamente com o tempo isolado de allreduce para um buffer de gradientes de $76\text{ MB}$ nas mesmas GPUs.

<!--en:602ec740-->
`DistributedDataParallel` executa um processo por GPU via `d2l.torchrun` (:numref:`sec_multi_gpu_concise`), sobrepondo allreduces em buckets à passagem reversa. Ele compila sem grafos CUDA (a execução no dispositivo é longa o suficiente para ocultar o despacho do host) e avalia $k = 1$ sob condições idênticas.

<!--en:e596b4bf-->
O JAX comanda todas as $k$ GPUs a partir de um único processo (:numref:`sec_multi_gpu_concise`), replicando o modelo, o otimizador e o corpus em uma malha `Auto` enquanto fragmenta cada minilote de $k \times \text{batch\_size}$ ao longo de `'data'`. O XLA insere automaticamente o allreduce de gradientes e o sobrepõe à passagem reversa por meio do escalonador de ocultação de latência ativado na primeira célula.

<!--en:be9d7406-->
Executamos agora `data_parallel` tanto para o passo curto em fp32 (`batch_size=64`) quanto para o passo longo em bf16 (`batch_size=512`) em $k \in \{1, 2, 4\}$ GPUs, comparando a previsão sem sobreposição da :eqref:`eq_ft-dp` com o ganho de velocidade medido:

<!--en:63110679-->
O allreduce isolado leva $31\text{ ms}$ em 2 GPUs e $48\text{ ms}$ em 4 GPUs, coincidindo com nossa estimativa de taxa de enlace dentro de um milissegundo. Ambas as previsões de sinais opostos se confirmam: com lote 64, 2 GPUs são mais lentas que 1 GPU e 4 GPUs ganham menos de $1.5\times$; com lote 512 em bf16, 4 GPUs atingem aproximadamente $3\times$ a vazão de uma única GPU (o maior ganho de velocidade de qualquer alteração isolada nesta seção), com a sobreposição de comunicação elevando o ganho medido acima do piso sem sobreposição da :eqref:`eq_ft-dp`. (Em uma máquina NVLink com $900\text{ GB/s}$ por direção, um allreduce de $76\text{ MB}$ leva uma fração de milissegundo e escala de forma quase linear mesmo com lote 64.)

<!--en:003645d0-->
## Resultados

<!--en:252c39a3-->
Resumimos agora todas as otimizações em uma única GPU lado a lado, verificamos que o passo final ainda treina o modelo corretamente e contabilizamos para onde vai o tempo restante.

<!--en:2027c912-->
### Comparação Cumulativa

<!--en:3e1a2793-->
A tabela abaixo lista as configurações de uma única GPU em ordem. Cada razão `step` é medida em relação à linha imediatamente acima, `total` é o ganho de velocidade cumulativo sobre o baseline, e o checkpointing aparece abaixo da linha como um ramo descartado. `TFLOP/s` converte a vazão em taxa aritmética a $6\text{ FLOPs}$ por parâmetro e token, e `MFU` divide pelo pico bf16 de $165.2\text{ TFLOP/s}$ da RTX 4090 (*utilização de FLOPs do modelo*, :citet:`chowdhery2022palm`; o Exercício :exref:`ex_ft-mfu` adiciona os FLOPs das pontuações de atenção).

<!--en:45c016b6-->
Cumulativamente, as otimizações em uma única GPU dobram a vazão de treinamento, atingindo cerca de 50% do pico bf16 da RTX 4090. Quase todo o ganho vem da aceleração dos produtos de matrizes (bf16) e da redução do tráfego de memória ao redor deles (fusão de kernels), ao passo que remover a sobrecarga do host e ampliar o minilote contribuem com alguns pontos percentuais cada, exatamente como os perfis previam.

<!--en:2913e8a1-->
Observe que cada razão de ganho de velocidade depende de sua posição na sequência (Exercício :exref:`ex_ft-order`) e do equilíbrio do hardware: em uma GPU mais rápida (ou com um modelo menor), a execução no dispositivo é mais curta, tornando a remoção do despacho do host muito mais impactante.

<!--en:e4b7c04f-->
### Verificação do Treinamento

<!--en:9b5dbffe-->
Uma vazão maior é inútil se uma otimização interromper silenciosamente o aprendizado. Verificamos a corretude treinando dois modelos inicializados de forma idêntica (um com o passo do baseline e outro com o passo bf16 compilado final) nos mesmos 200 minilotes de 512 janelas ($\sim 13\text{M}$ de tokens), usando um aquecimento linear da taxa de aprendizado de 50 passos para evitar picos tardios de perda no AdamW (:numref:`sec_gpt`). Conferimos que ambos os modelos concordam dentro de $0.15\text{ nats/byte}$ na perda média dos últimos 20 passos e na perda de validação (`d2l.lm_perplexity`, :numref:`sec_test_models`), e que ambos superam o baseline de bigrama de $2.45\text{ nats/byte}$ da :numref:`sec_gpt`.

<!--en:f5256a3c-->
Comparamos agora as trajetórias da perda de treinamento nos passos 1, 50, 100 e 200 juntamente com a média dos 20 passos finais (`late`) e a log-perplexidade de validação (`validation`), verificando que ambas as execuções superam o limiar de bigrama de $2.45\text{ nats/byte}$ e concordam dentro de $0.15\text{ nats/byte}$:

<!--en:93c33b05-->
Ambas as curvas começam em $\log 256 \approx 5.55$, acompanham-se de perto ao longo de todos os 200 passos e atingem perdas de validação quase idênticas bem abaixo do limiar de bigrama. Note, porém, que 200 passos com tamanho de lote 512 ($13\text{M}$ de tokens) terminam com uma perda maior do que 1000 passos com decaimento cosseno e tamanho de lote 64 ($8\text{M}$ de tokens) na :numref:`sec_gpt`: a vazão bruta de tokens não é idêntica ao tempo até atingir uma perda-alvo (Exercício :exref:`ex_ft-target`).

<!--en:cc8329d4-->
### Contabilização do Passo Final

<!--en:0ea6bf23-->
Por fim, `account` normaliza os perfis do baseline e do passo final para milissegundos por $8{,}192$ tokens, comparando o tempo total de relógio com o tempo aritmético de pico ideal, o tempo real dos kernels de produto de matrizes e o tempo dos kernels fora de multiplicação de matrizes.

<!--en:4eba1428-->
Para cada $8{,}192$ tokens, o passo final gasta cerca de $7\text{ ms}$ em produtos de matrizes (operando a mais de 80% do ideal bf16 de $5.7\text{ ms}$) e $5\text{ ms}$ em kernels limitados por largura de banda entre eles — uma divisão clássica de roofline em que as contrações realizam mais de 99% dos FLOPs, mas levam cerca de 60% do tempo :cite:`Ivanov.Dryden.Ben-Nun.ea.2021`. Como nem uma aritmética mais rápida sozinha (por exemplo, fp8) nem a eliminação isolada do tráfego de memória fora das multiplicações de matrizes consegue reduzir pela metade um passo dividido em $7\text{ ms}$ e $5\text{ ms}$, outro ganho de velocidade de $2\times$ exigiria ambos.

<!--en:30ac03ff-->
## Resumo

<!--en:95040ba4-->
Um perfil de kernels classifica o gargalo de um passo de treinamento e limita o ganho de cada otimização candidata antes de aplicá-la: reduzir o despacho do host economiza no máximo o tempo ocioso do dispositivo, a fusão de kernels economiza no máximo o tempo no dispositivo fora das multiplicações de matrizes, e dobrar a vazão de precisão dos Tensor Cores proporciona um ganho de velocidade entre $1/(1 - f/2)$ e $2$ quando os produtos de matrizes ocupam uma fração $f$ do passo. Como remover um gargalo altera as fatias restantes do passo, as otimizações devem ter sua equivalência numérica verificada e ser medidas de forma cumulativa. Em uma única RTX 4090, o passo do nosso GPT de 19M de parâmetros dobrou de velocidade até atingir 45–50% de MFU, impulsionado quase inteiramente por produtos de matrizes em bf16 e fusão de kernels, deixando o passo final dividido em cerca de 60/40 entre contrações matriciais próximas ao pico e kernels limitados por largura de banda. Por fim, o modelo de custo de paralelismo de dados $t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)$ previu tanto a desaceleração em duas GPUs para o passo curto em fp32 (passo de $22\text{ ms}$ contra um allreduce PCIe de $31\text{ ms}$) quanto o ganho de aproximadamente $3\times$ em quatro GPUs para o passo em bf16 com lote 512 (passo de $90\text{--}100\text{ ms}$ contra um allreduce de $48\text{ ms}$).

<!--en:2294243a-->
## Exercícios

<!--en:94c0ab12-->
1. [code] **Utilização de FLOPs do modelo.** O GPT da :numref:`subsec_ft-subject` tem $L = 6$ blocos de largura $d = 512$ e comprimento de contexto $T = 128$. A menos do arredondamento da SwiGLU, cada bloco mantém $12d^2$ pesos em seus produtos de matrizes, e o treinamento custa cerca de $6\text{ FLOPs}$ por peso e token.
    1. O produto das pontuações de atenção $\mathbf{Q}\mathbf{K}^\top$ e a agregação de valores são produtos de matrizes sem pesos. Conte seus FLOPs de treinamento por token e bloco (tomando a passagem reversa como o dobro da passagem direta e incluindo os elementos mascarados). Mostre que sua razão em relação aos FLOPs dos pesos é $T/(6d)$ e calcule essa razão para $T = 128$ e $T = 1{,}024$.
    1. Recalcule as colunas `TFLOP/s` e `MFU` da tabela cumulativa incluindo os FLOPs da atenção, juntamente com a fração do pico nativo do formato de cada configuração ($165\text{ TFLOP/s}$ em bf16, $83\text{ TFLOP/s}$ em tf32).
    1. Cite duas configurações ou kernels na :numref:`subsec_ft-rungs` em que os FLOPs teóricos do modelo diferem dos FLOPs executados pelo hardware e indique a direção de cada diferença.
   :exlabel:`ex_ft-mfu`

<!--en:060568ca-->
1. [code] **Custo fixo de um passo.** Modele o tempo do passo em bf16 com tamanho de lote de $B$ janelas como $t(B) = a + bB$, com custo fixo por passo $a$ e custo por janela $b$.
    1. Meça o tempo do passo em $B = 32, 64, 128, 256, 512$, ajuste $a$ e $b$ por mínimos quadrados e informe a fração do passo em $B = 64$ explicada por $a$.
    1. O texto estimou as atualizações do AdamW e as conversões de pesos fp32/bf16 em $\sim 0.75\text{ ms/step}$. Que fração de $a$ isso explica? Identifique outros trabalhos independentes de $B$ e confira em um perfil com $B = 32$.
    1. Use seu ajuste linear para prever a vazão em $B = 1{,}024$ e $B = 2{,}048$, verifique se cabem em $24\text{ GiB}$ de memória de GPU e meça os que couberem.
   :exlabel:`ex_ft-fixed`

<!--en:04793dfa-->
1. [code] **Custo da recomputação.** O checkpointing de ativações na :numref:`subsec_ft-rungs` superou tanto a estimativa por contagem de FLOPs quanto a estimativa pelo tempo isolado da passagem direta.
    1. Faça o perfil da passagem direta isolada e do passo com checkpointing usando `d2l.kernel_times`. Associe os kernels adicionados pelo checkpointing aos kernels da passagem direta isolada: quais reaparecem inalterados e quais são fundidos aos kernels da passagem reversa?
    1. Meça o tempo da passagem direta apenas dos seis blocos (excluindo embeddings e a camada de saída) e recalcule o limite inferior de vazão.
    1. Aplique checkpointing apenas a cada segundo bloco: preveja a vazão e a memória a partir de suas medições antes de executar e, em seguida, meça e compare.
   :exlabel:`ex_ft-remat`

<!--en:83fc8f10-->
1. [code] **Teste de causalidade.** Suponha que um kernel de atenção defeituoso ignore silenciosamente a máscara causal.
    1. Explique por que a perda de treinamento, a perda na janela de validação e o limiar de bigrama de $2.45\text{ nats/byte}$ na :numref:`subsec_ft-waterfall` falhariam todos em sinalizar esse defeito caso tanto o baseline quanto o modelo avaliado usassem o kernel defeituoso.
    1. Escreva um teste que perturbe o token de entrada final de cada sequência em um minilote e verifique que os logits em todas as posições anteriores permanecem inalterados dentro da tolerância numérica. Execute-o em `learner` e em uma cópia cuja atenção omita a máscara causal.

<!--en:e4357aea-->
1. **Vazão versus tempo até o alvo.** O modelo da :numref:`sec_batch_size` estima que treinar com tamanho de lote $b$ requer $E(b) = E_{\min}(1 + b / b_{\textrm{noise}})$ exemplos de treinamento para atingir uma perda-alvo, em que $b_{\textrm{noise}}$ é a escala de ruído do gradiente.
    1. Seja $\rho > 1$ a razão de vazão do lote 512 para o lote 64. Mostre que o lote 512 atinge a perda-alvo em menor tempo de relógio se e somente se
       $$b_{\textrm{noise}} > \frac{512 - 64\rho}{\rho - 1},$$
       e calcule esse limiar para $\rho = 1.2$, $\rho = 1.7$ e o $\rho$ medido na :numref:`subsec_ft-waterfall`.
    1. Classifique cada alteração na :numref:`subsec_ft-rungs`, o paralelismo de dados com escalamento fraco e a troca para o Muon (:numref:`sec_muon`) segundo o fato de alterar $E(b)$, a vazão de tokens ou ambos.
   :exlabel:`ex_ft-target`

<!--en:e2ef6486-->
1. [code] **Largura 256.** Com `num_hiddens=256`, `d2l.GPT` corresponde à arquitetura treinada na :numref:`sec_gpt`.
    1. Para a projeção de saída $\mathbf{W}_o$ de $8{,}192 \times 256$ por $256 \times 256$, calcule a intensidade aritmética em tf32 de 4 bytes e em bf16 de 2 bytes, posicione ambas no roofline da RTX 4090 (:numref:`fig_roofline`) e preveja o ganho de velocidade do bf16 para esse produto.
    1. Execute o baseline e as duas primeiras otimizações da :numref:`subsec_ft-rungs` com `num_hiddens=256`, faça o perfil deles com `profile` e `account` e compare o ganho de velocidade medido nos produtos de matrizes com sua previsão pelo roofline.
   :exlabel:`ex_ft-width`

<!--en:dcf15536-->
1. [code] **Ordem das alterações.** Cada razão de ganho de velocidade na tabela cumulativa depende das otimizações aplicadas antes dela.
    1. Usando o perfil do baseline e o limite na :numref:`subsec_ft-precision`, preveja o ganho de velocidade de aplicar bf16 diretamente ao baseline não compilado.
    1. Meça esse ganho de velocidade e compare-o com sua previsão e com a linha `+ bf16` da tabela cumulativa. Em seguida, aplique a compilação (a segunda linha da tabela) sobre o bf16 e explique como ambas as razões se deslocaram usando os perfis de kernels.
   :exlabel:`ex_ft-order`

<!--en:3fecd44e-->
[Discussões](https://d2l.discourse.group/t/36793)

<!--en:6367036c-->
Estudo de Caso: Tornando um Transformer Rápido Passo a Passo<br>**limites de Amdahl guiados por perfil · fusão e grafos CUDA · bf16 e FlashAttention · dimensionamento de lote · escalamento multi-GPU · MFU**

<!--en:4942df79-->
::: {.slide title="Um Passo do GPT Precisa de 6 ms de Matemática, mas Leva 25 ms"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:d8e61ac9-->
- **Limite de velocidade do hardware ($5.7\text{ ms}$):** um passo do GPT de 6 blocos e largura 512 ($N = 19\text{M}$, $n = 8{,}192$ tokens) realiza $6Nn \approx 0.93\text{ TFLOP}$, exigindo apenas $5.7\text{ ms}$ a $165.2\text{ TFLOP/s}$ (`bf16`).

<!--en:5f6a1f28-->
- **Baseline medido em `fp32` ($\sim 25\text{ ms}$):** roda $> 4\times$ mais devagar que o piso de computação em `bf16` ($\sim 23\%$ de MFU).

<!--en:f5812e3c-->
- **Decompondo a lacuna de $19\text{ ms}$:** cerca de $6\text{ ms}$ vêm da diferença de taxa nos Tensor Cores entre `tf32` e `bf16`; os $\sim 13\text{ ms}$ restantes vêm de kernels não fundidos limitados por largura de banda e de lacunas de despacho.

<!--en:83e754d7-->
::: {.slide title="Escolhendo Largura de Modelo 512: Posicionando Matmuls acima de I*"}

<!--en:b5d4a230-->
[Posicionamento no Modelo Roofline]{.kicker}

<!--en:dc7dce8d-->
- **Superando o ponto de crista:** com $d = 512$ e $n = 8{,}192$ tokens, as projeções dos blocos alcançam $I = 125\text{--}185\text{ FLOP/B}$ em `tf32` ($> I^* = 82$) e $250\text{--}370\text{ FLOP/B}$ em `bf16` ($> I^* = 164$).

<!--en:9f2dd1c3-->
- **Por que a largura 512 importa:** como cada GEMM fica firmemente no teto de computação, dobrar $P$ nos Tensor Cores de `tf32` para `bf16` corta o tempo das GEMMs diretamente pela metade.

<!--en:7326e33b-->
::: {.slide title="Configuração Experimental de Ponta a Ponta e Protocolo de Medição"}

<!--en:8bf89114-->
[Disciplina de Benchmark]{.kicker}

<!--en:f8177a47-->
Para garantir que cada otimização seja avaliada em igualdade de condições, o benchmark mantém fixos o modelo, o pipeline de dados e o protocolo de medição em todas as etapas:

<!--en:9e4b131a-->
- **Zero ruído de transferência pelo host:** todo o corpus de bytes de $270\text{ MB}$ do WikiText-103 reside na DRAM da GPU; cada passo amostra janelas aleatórias de $128$ bytes diretamente no dispositivo.

<!--en:8680a8c1-->
- **Estado compacto de parâmetros:** a $16\text{ B/param}$, o estado de $19\text{M}$ de parâmetros no AdamW ocupa apenas $0.3\text{ GiB}$, dispensando acumulação de gradientes ou fragmentação FSDP.

<!--en:d5793cd5-->
- **Medição sincronizada em múltiplas janelas (`tokens_per_second`):** executa $20$ passos de aquecimento seguidos por $3$ janelas cronometradas de $50$ passos entre barreiras do dispositivo, informando a mediana de $\text{tokens/s}$, a aceleração incremental e a dispersão entre janelas ($\textrm{range}/\textrm{median}$).

<!--en:685a067c-->
- **Verificação de correção antes da medição:** cada etapa confirma a concordância numérica (`allclose` nos logits ou nas atualizações de pesos) antes de entrar no benchmark.

<!--en:146c8788-->
::: {.slide title="Usando o Perfil Anterior para Limitar a Próxima Aceleração"}

<!--en:82dd7802-->
[Método Preditivo]{.kicker}

<!--en:bbba3651-->
- **Limites de despacho no host e fusão:** remover lacunas ociosas de disparo limita a aceleração por $t_{\textrm{step}}/t_{\textrm{busy}}$, enquanto fundir kernels fora de multiplicações de matrizes ($t_{\textrm{other}}$) limita a aceleração por $t_{\textrm{step}}/t_{\textrm{products}}$.

<!--en:81b2f320-->
- **Precisão (`tf32` $\to$ `bf16`):** quando as GEMMs ocupam a fração $f$ do passo, dobrar a taxa das GEMMs fornece $\ge \frac{1}{1 - f/2}$ (chegando até $2.0\times$ conforme o tráfego de ativações também cai pela metade).

<!--en:28ab3e72-->
- **Tamanho de lote e rematerialização:** ampliar $B \to 8B$ amortiza apenas o trabalho fixo de $40\text{ B/param}$ ($\le 1.05\times$), enquanto a rematerialização custa $+2N\text{ FLOPs/tok}$ ($\ge 0.75\times$).

<!--en:fc6fa6e9-->
::: {.slide title="Etapa 0 (Baseline): Perfilando o Passo Eager em fp32" only="pytorch"}

<!--en:0605a104-->
[Perfil do Baseline]{.kicker}

<!--en:dda1a5a5-->
Perfilar o baseline eager em `float32` (multiplicações de matrizes em `tf32`, AdamW fundido) no tamanho de lote $64$ ($8{,}192$ tokens/passo) mostra para onde vão os $\sim 25\text{ ms}$:

<!--en:7fb32258-->
- **Diagnóstico:** a GPU permanece ocupada por quase $100\%$ do passo de $25\text{ ms}$ (não é limitada por sobrecarga), com produtos de matrizes levando $\sim 64\%$ ($15.6\text{ ms}$) e kernels curtos elemento a elemento e de normalização limitados por largura de banda levando os $\sim 36\%$ restantes ($8.8\text{ ms}$).

<!--en:a4a97a53-->
- **Limite de Amdahl para a compilação:** mesmo que a fusão e os grafos CUDA eliminassem *todos* os kernels fora de multiplicações de matrizes e as lacunas de disparo, o passo poderia encolher no máximo de $25\text{ ms} \to 15.6\text{ ms}$ (**aceleração $\le 1.6\times$**).

<!--en:a3489b5a-->
::: {.slide title="Etapa 0 (Baseline): Perfilando o Passo Compilado com jit em fp32" only="jax"}

<!--en:0605a104-2-->
[Perfil do Baseline]{.kicker}

<!--en:91fc2468-->
No JAX, o `train_step` do baseline já é compilado com `nnx.jit`, de modo que o XLA já fundiu as cadeias elemento a elemento:

<!--en:7e984dcb-->
- **Diagnóstico:** a GPU permanece ocupada por $98\%$ do passo de $\sim 24\text{ ms}$, com produtos de matrizes levando $\sim 65\%$ e os kernels fundidos do XLA (mais a atenção não fundida do XLA) levando $\sim 35\%$.

<!--en:53786ec2-->
- **Limite de Amdahl para remoção da sobrecarga no host:** como o dispositivo espera pelo host por apenas $2\%$ do passo neste momento, reduzir o trabalho de despacho em Python pode render **no máximo $2\%$** nesta etapa, embora removê-lo evite que o despacho no host se torne gargalo nas etapas seguintes quando o tempo no dispositivo diminuir.

<!--en:bab59cb4-->
::: {.slide title="Etapa 1: Fusão pelo Inductor e Reprodução de Grafos CUDA" only="pytorch"}

<!--en:30e3014a-->
[Compilador e Reprodução]{.kicker}

<!--en:c5f8198c-->
Compilamos o modelo com `torch.compile(model, dynamic=False, mode='reduce-overhead')`, combinando fusão de operadores no Inductor com reprodução de grafos CUDA de forma estática:

<!--en:b54fa128-->
- **Resultado (aceleração de $1.16\times$):** os logits coincidem até $1.5 \times 10^{-5}$; a fusão corta $2.2\text{ ms}$ dos kernels fora de multiplicações de matrizes ($24.5 \to 22.3\text{ ms}$) e os grafos CUDA fecham $\sim 1\text{ ms}$ de lacunas de disparo entre kernels.

<!--en:10160fb3-->
::: {.slide title="Etapa 1: Eliminando o Percurso de PyTrees com jit_partial" only="jax"}

<!--en:3110f490-->
[Remoção do Despacho no Host]{.kicker}

<!--en:6cffac25-->
Cronometrar uma chamada vazia via `nnx.jit` revela que percorrer o grafo de referências Python de `nnx.Module` e `nnx.Optimizer` consome quase **$9\text{ ms}$ de tempo de CPU por passo** — oculto apenas porque o passo na GPU leva $24\text{ ms}$:

<!--en:768fbf32-->
- **`nnx.jit_partial(..., graph=False)`:** vincula o estado do modelo e do otimizador uma única vez em modo de árvore para que cada passo passe apenas o minilote `(X, Y)`, reduzindo o despacho no host de $\sim 9\text{ ms}$ para $0.23\text{ ms}$ (ganhando $\sim 1\%$ de vazão agora e removendo o piso de $9\text{ ms}$ no host para todas as etapas seguintes).

<!--en:356278b0-->
::: {.slide title="Perfil após a Etapa 1: Produtos de Matrizes Ocupam Dois Terços"}

<!--en:9dbfbf5d-->
[Segundo Perfil]{.kicker}

<!--en:9360717d-->
Perfilar o passo após a Etapa 1 mostra a GPU ocupada por $99\text{--}100\%$ do passo, com produtos de matrizes consumindo $f \approx 65\text{--}71\%$ do tempo de dispositivo:

<!--en:cc2e20e9-->
- **Prevendo a Etapa 2 (precisão mista em `bfloat16`):** migrar as GEMMs nos Tensor Cores de `tf32` ($82.6\text{ TFLOP/s}$) para `bfloat16` ($165.2\text{ TFLOP/s}$) corta pela metade o tempo dos produtos de matrizes.

<!--en:6ef42472-->
- **Limites teóricos:** quando *apenas* os produtos de matrizes ($f \approx 0.68$) dobram de velocidade, a aceleração é $\frac{1}{1 - f/2} \approx \mathbf{1.52\times}$; quando os kernels fora de multiplicações de matrizes também reduzem pela metade seu tráfego de memória ao mover ativações de 2 bytes, a aceleração aproxima-se de **$2.0\times$**.

<!--en:150996e3-->
::: {.slide title="Etapa 2: Precisão Mista em bf16 Acelera o Passo em 1.75×" only="pytorch"}

<!--en:cdef7d8b-->
[Precisão Reduzida]{.kicker}

<!--en:33aebc4e-->
Ativar `torch.autocast('cuda', torch.bfloat16)` executa as camadas lineares e o FlashAttention fundido (`F.scaled_dot_product_attention`) em `bfloat16`, mantendo pesos mestres, normalizações, o fluxo residual e a perda em `float32`:

<!--en:191eb09d-->
- **Por que $1.74\times$ fica confortavelmente dentro de $[1.55\times, 2.0\times]$:** os logits concordam dentro de $0.2\%$ (critério $< 1\%$). A aceleração supera o limite de $1.55\times$ apenas das multiplicações de matrizes porque as GEMMs em `bfloat16` alcançam maior eficiência nos Tensor Cores do que em `tf32`, e os kernels intermediários fundidos movem tensores `bfloat16` de 2 bytes em vez de tensores `float32` de 4 bytes.

<!--en:ef455a2d-->
::: {.slide title="Por Que o bf16 Superou o Limite de Amdahl Apenas para Matmuls" only="pytorch"}

<!--en:1b42d278-->
[Precisão e Largura de Banda]{.kicker}

<!--en:b257f906-->
Decompor a aceleração de $1.75\times$ obtida com `torch.autocast('cuda', torch.bfloat16)` destaca como a precisão reduzida acelera simultaneamente ambos os regimes do modelo roofline:

<!--en:f8ce5e5f-->
- **Kernels limitados por computação (GEMMs e FlashAttention):** a vazão de pico nos Tensor Cores dobra de $82.6 \to 165.2\text{ TFLOP/s}$, e operandos menores de 16 bits reduzem a pressão sobre o banco de registradores e os conflitos de banco na memória compartilhada.

<!--en:98cdb17f-->
- **Kernels limitados por largura de banda (SwiGLU, embeddings rotacionais, views):** cortar pela metade o tamanho dos elementos das ativações de $4\text{ B} \to 2\text{ B}$ reduz pela metade o tráfego de leitura/escrita na DRAM para cada tensor intermediário entre projeções lineares.

<!--en:31c9f879-->
- **O que permanece em `float32` (impedindo os $2.0\times$ completos):** pesos mestres, gradientes, momentos do AdamW ($28\text{ B/param}$), reduções de RMSNorm, somas no fluxo residual e log-probabilidades da entropia cruzada continuam em 32 bits por estabilidade numérica.

<!--en:b5d11595-->
::: {.slide title="Etapa 2a: Precisão Mista em bf16 Acelera as Matmuls em 1.45×" only="jax"}

<!--en:cdef7d8b-2-->
[Precisão Reduzida]{.kicker}

<!--en:d3d90e17-->
Aplicar `d2l.to_bf16` define `dtype=jnp.bfloat16` em todas as projeções lineares enquanto mantém parâmetros mestres, normalizações, embeddings e o fluxo residual em `float32`:

<!--en:cac5dbca-->
- **Por que `bf16` sozinho rendeu $1.45\times$ (igualando o limite de $1.48\times$ apenas das matmuls):** o `jax.nn.dot_product_attention` padrão usa uma implementação em XLA que materializa toda a matriz de atenção $T \times T$ na DRAM.

<!--en:0815153d-->
::: {.slide title="Etapa 2b: FlashAttention Fundido do cuDNN Adiciona Mais 1.35×" only="jax"}

<!--en:a672c839-->
[Atenção no Chip]{.kicker}

<!--en:6cf45914-->
Com Q, K e V agora em `bfloat16` de 16 bits, podemos alternar `jax.nn.dot_product_attention` para o kernel fundido de FlashAttention do cuDNN (`implementation='cudnn'`), que processa a atenção em blocos na SRAM do chip sem gravar a matriz de pontuações $T \times T$ na DRAM:

<!--en:d7abde49-->
- **Ganho combinado de `bf16` + FlashAttention ($\approx 1.96\times$):** eliminar o tráfego fora do chip da matriz de atenção acelera o passo em mais **$1.35\times$**, levando a aceleração acumulada de precisão + atenção para quase $2\times$.

<!--en:25a9ab6c-->
::: {.slide title="Etapa 3: Ampliando o Minilote para 512 Janelas"}

<!--en:05d74ae3-->
[Amortizando o Trabalho Fixo]{.kicker}

<!--en:baa2b45f-->
Como a GPU já está $100\%$ ocupada, ampliar o lote em $8\times$, de $64 \to 512$ janelas ($65{,}536$ tokens/passo), só pode amortizar o trabalho no dispositivo que escala com a contagem de parâmetros $N = 19\text{M}$, e não com a contagem de tokens $n$:

<!--en:b31a5396-->
- **Tráfego fixo de memória por passo ($40\text{ B/param} = 0.76\text{ GB}$):** o AdamW fundido lê/grava $28\text{ B/param}$ (peso, gradiente e dois momentos em `fp32`) e a precisão mista converte pesos/gradientes entre `fp32` e `bf16` ($12\text{ B/param}$), levando $\sim 0.75\text{ ms}$ a $1\text{ TB/s}$ ($\sim 6\%$ de um passo de $12.5\text{ ms}$ com lote 64).

<!--en:9f9bf690-->
- **Previsão (ganho $\le 5\%$):** amortizar $7/8$ de $0.75\text{ ms}$ prevê um ganho de poucos pontos percentuais na vazão, além de alongar o passo para $\sim 95\text{ ms}$ de modo que a redução allreduce em múltiplas GPUs possa escalar.

<!--en:9c4a6f4d-->
::: {.slide title="Perfil no Lote 512: 60% em Matmuls, 40% em Tráfego de Memória"}

<!--en:8f9e500b-->
[Terceiro Perfil]{.kicker}

<!--en:d35547f2-->
No tamanho de lote $512$, a memória de ativações consome $\sim 8\text{ GiB}$ (deixando dois terços da GPU de $24\text{ GiB}$ livres), e o perfil mostra o equilíbrio final do passo em uma única GPU:

<!--en:13bde0bc-->
- **Para onde vai o tempo:** a GPU permanece ocupada por $100\%$ do passo de $\sim 91\text{--}100\text{ ms}$; produtos de matrizes e atenção fundida levam **$\sim 57\text{--}60\%$** do passo, enquanto kernels fundidos limitados por largura de banda (RMSNorm, SwiGLU, RoPE e conversões `fp32`/`bf16`) levam os **$\sim 40\%$** restantes.

<!--en:eb46cc5a-->
::: {.slide title="Teste em Ramo Separado: Prevendo o Custo do Checkpointing de Ativações"}

<!--en:af7c9de0-->
[Previsão do Checkpointing]{.kicker}

<!--en:747a1da8-->
Mesmo que o tamanho de lote $512$ caiba com folga em $24\text{ GiB}$, o que acontece ao ativar o checkpointing de ativações por bloco (ramo `kept=False`)? Podemos limitar a retenção de vazão de duas maneiras:

<!--en:bb2f7699-->
1. **Pela contagem de FLOPs:** recalcular a passagem direta de cada bloco durante a retropropagação aumenta a aritmética dos blocos de $6N \to 8N\text{ FLOPs/token}$, prevendo $6/8 = \mathbf{0.75\times}$ da vazão.

<!--en:1ec3079a-->
2. **Pelo tempo isolado da passagem direta ($t_{\textrm{fwd}}$):** cronometrar a passagem direta isoladamente prevê $\frac{1}{1 + t_{\textrm{fwd}} / t_{\textrm{step}}} \approx \mathbf{0.76\text{--}0.77\times}$ da vazão.

<!--en:5ddd43a2-->
::: {.slide title="Medindo o Checkpointing: A Rematerialização Fundida Supera o Piso"}

<!--en:4e066523-->
[Checkpointing Medido]{.kicker}

<!--en:a8256335-->
Envolver todos os 6 blocos do Transformer em `Checkpointed` corta a memória de ativações em dois terços ($7\text{--}9\text{ GiB} \to 2.6\text{--}3.2\text{ GiB}$) enquanto retém **$0.79\text{--}0.85\times$** da vazão — superando tanto o limite de $0.75\times$ por FLOPs quanto o limite de $0.77\times$ pela medição da passagem direta:

<!--en:8560b614-->
- **Por que o recálculo custa menos que uma passagem direta isolada:** embora os produtos de matrizes dos blocos precisem ser reexecutados integralmente ($+14\text{ ms}$), o compilador funde os kernels elemento a elemento recalculados (SwiGLU, RoPE, normalizações) diretamente nos kernels reversos que os consomem, economizando a maior parte de seus $13\text{ ms}$ de tráfego isolado na DRAM.

<!--en:9f9d86d2-->
::: {.slide title="Cascata Cumulativa em Uma GPU: Ganho de ~2×, 45–50% de MFU"}

<!--en:432b13ec-->
[Resultados em Uma GPU]{.kicker}

<!--en:9b18928c-->
Resumir lado a lado todas as etapas em uma única GPU converte a vazão de tokens em `TFLOP/s` alcançados ($6N\text{ FLOPs/token}$) e **Utilização de FLOPs do Modelo** ($\textrm{MFU} = \textrm{achieved FLOP/s} / 165.2\text{ TFLOP/s}$):

<!--en:3188afaf-->
- **Conclusão:** as otimizações cumulativas em uma única GPU **dobram a vazão ($\sim 2.0\text{--}2.1\times$)**, atingindo **$\sim 45\text{--}50\%$ de MFU** na RTX 4090 — impulsionadas sobretudo pelos Tensor Cores em `bfloat16` e pela fusão de operadores e atenção.

<!--en:cc46e389-->
::: {.slide title="Prevendo o Escalamento Multi-GPU pelos Tempos de Passo e Enlace"}

<!--en:d023c261-->
[Modelo de Custo do Paralelismo de Dados]{.kicker}

<!--en:fd3e0741-->
- **Custo fixo de allreduce de $76\text{ MB}$:** via PCIe intermediado pelo host ($\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$), sincronizar $19\text{M}$ de gradientes `fp32` leva $31\text{ ms}$ ($k=2$) e $47\text{ ms}$ ($k=4$).

<!--en:06b282ed-->
- **Duas previsões opostas:** com lote $64$ ($t_{\textrm{step}}(1) \approx 22\text{ ms} < 31\text{ ms}$), $k=2$ **desacelera** ($\sim 0.85\times$); com lote $512$ ($t_{\textrm{step}}(1) \approx 95\text{ ms}$), $k=4$ atinge **$\approx 2.6\text{--}2.7\times$**.

<!--en:13e31eb0-->
::: {.slide title="Escalamento Medido: Lote 64 Perde, Lote 512 Atinge 3×"}

<!--en:f5d70ecf-->
[Medição em Múltiplas GPUs]{.kicker}

<!--en:de0b14f3-->
Executar o paralelismo de dados de produção em $k = 1, 2, 4$ GPUs testa ambas as previsões de sinais opostos:

<!--en:c787a631-->
**Ambas as previsões se confirmam:** o allreduce isolado de $76\text{ MB}$ mede $31\text{ ms}$ ($k=2$) e $48\text{ ms}$ ($k=4$). Com lote $64$, adicionar uma segunda GPU desacelera o treinamento ($\sim 0.85\text{--}0.95\times$); com lote $512$ em `bfloat16`, $4$ GPUs atingem **$\sim 2.9\text{--}3.2\times$ a vazão de uma única GPU** ($\sim 1.9\text{--}2.3\text{M tokens/s}$, ou **$6\text{--}7\times$ nosso baseline de uma GPU**), com a sobreposição de buckets na passagem reversa fornecendo a margem acima do piso sem sobreposição.

<!--en:31f4b0f0-->
::: {.slide title="Verificação de Ponta a Ponta: Preservando a Convergência do Baseline"}

<!--en:1b718c47-->
[Verificação Numérica]{.kicker}

<!--en:b3724792-->
Um passo $2\times$ mais rápido em uma única GPU só é válido se aprender a mesma representação que o baseline em `float32`. Treinamos dois modelos inicializados de forma idêntica (um usando `baseline` e outro usando `final`, `+ batch 512` em `bf16`) exatamente nos mesmos $200$ minilotes de $512$ janelas ($\sim 13\text{M}$ de tokens, com aquecimento linear da taxa de aprendizado de 50 passos):

<!--en:cc303f68-->
- **Critério atendido:** ambas as curvas começam em $\ln 256 \approx 5.55$, mantêm-se dentro de $0.05\text{ nats/byte}$ ao longo de todos os $200$ passos e atingem a mesma perda de validação ($1.5\text{--}1.6$, bem abaixo do limiar de bigrama de $2.45$).

<!--en:f8e15f48-->
::: {.slide title="Vazão vs. Tempo até a Perda-Alvo"}

<!--en:0724e344-->
[Ressalva de Otimização]{.kicker}

<!--en:1b2049e1-->
- **O tamanho crítico de lote ($b_{\textrm{noise}}$):** treinar com tamanho de lote $b$ requer $E(b) = E_{\min}(1 + b/b_{\textrm{noise}})$ tokens totais para atingir uma perda de validação alvo.

<!--en:5c9e839a-->
- **Retornos decrescentes além de $b_{\textrm{noise}}$:** quando $b \gg b_{\textrm{noise}}$, estimativas de gradiente menos ruidosas produzem quase o mesmo progresso nos parâmetros por passo que lotes menores, exigindo mais tokens no total.

<!--en:439dbb09-->
- **Regra de sistemas:** acelerações que preservam o lote (`compile`, `bf16`, FlashAttention, paralelismo de dados com escalamento forte) sempre reduzem o tempo até a perda; mudanças que aumentam o lote ajudam apenas enquanto $b \lesssim b_{\textrm{noise}}$.

<!--en:996ef7e6-->
::: {.slide title="Contabilização em Milissegundos do Passo Final"}

<!--en:3f4b8d66-->
[Contabilização Final]{.kicker}

<!--en:3d782c87-->
Normalizar nossos perfis de kernels para milissegundos por $8{,}192$ tokens contabiliza cada milissegundo dos passos do baseline e final frente ao tempo ideal de pico dos Tensor Cores ($5.7\text{ ms}$ em `bf16`, $11.3\text{ ms}$ em `tf32`):

<!--en:b86ac196-->
- **Por que o passo final opera a $\sim 45\text{--}50\%$ de MFU ($11.4\text{--}12.5\text{ ms}$ vs. $5.7\text{ ms}$ ideais):**
  - **Produtos de matrizes ($\sim 7\text{ ms}$):** operam a **$> 80\%$ do pico de hardware de $5.7\text{ ms}$** enquanto realizam $> 99\%$ de toda a aritmética.
  - **Kernels limitados por largura de banda ($\sim 5\text{ ms}$):** normalizações, SwiGLU, RoPE, conversões de tipo e AdamW realizam $< 1\%$ dos FLOPs, mas consomem **$\sim 40\%$ do tempo do passo** movendo bytes pela DRAM.

<!--en:a2c01b60-->
::: {.slide title="Teste de Conceitos: Limites de Amdahl, Escalamento e Próximos Passos"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:fca6ba74-->
Use a contabilização final em milissegundos ($7\text{ ms}$ em produtos de matrizes próximos ao pico `bf16` + $5\text{ ms}$ em kernels fora de matmul limitados por largura de banda $= 12\text{ ms}$ por $8{,}192$ tokens) para responder a três perguntas:

<!--en:79c0bc38-->
1. Suponha que passemos os produtos de matrizes de `bfloat16` ($165\text{ TFLOP/s}$) para `fp8` ($330\text{ TFLOP/s}$), reduzindo à metade o tempo dos produtos de matrizes de $7\text{ ms} \to 3.5\text{ ms}$ e mantendo inalterados os $5\text{ ms}$ dos kernels fora de matmul. Qual é o ganho de velocidade do passo?

<!--en:1e38a92b-->
2. Inversamente, suponha que megakernels personalizados escritos à mão fundam e eliminem *todos* os $5\text{ ms}$ de tráfego de memória fora de matmul enquanto os produtos de matrizes em `bfloat16` permanecem em $7\text{ ms}$. Qual é o ganho de velocidade do passo?

<!--en:3beb5653-->
3. O que seria necessário para alcançar outro **ganho de velocidade de $2\times$ em uma única GPU** ($12\text{ ms} \to 6\text{ ms}$)?

<!--en:557b98b6-->
**Respostas:**

<!--en:8315a2cc-->
1. **Apenas matmuls em `fp8`:** o tempo do passo cai de $12\text{ ms} \to 3.5 + 5.0 = 8.5\text{ ms}$, um ganho de velocidade de **$12 / 8.5 \approx 1.41\times$** (bem abaixo de $2\times$).

<!--en:2c0988c6-->
2. **Apenas eliminando todos os kernels fora de matmul:** o tempo do passo cai de $12\text{ ms} \to 7.0\text{ ms}$, um ganho de velocidade de **$12 / 7.0 \approx 1.71\times$** (também abaixo de $2\times$).

<!--en:ef94fe5f-->
3. **Ambos são necessários simultaneamente:** como o passo de $12\text{ ms}$ divide-se em $58\%$ limitado por computação ($7\text{ ms}$) e $42\%$ limitado por largura de banda ($5\text{ ms}$), reduzi-lo pela metade para $6\text{ ms}$ exige **tanto** produtos de matrizes mais rápidos em `fp8` ($7 \to 3.5\text{ ms}$) **quanto** tráfego de memória de ativações mais estreito e fundido ($5 \to 2.5\text{ ms}$).

<!--en:b533abd1-->
::: {.slide title="Resumo: Otimização Passo a Passo do Transformer" only="pytorch"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:4490ca8b-->
| Etapa de otimização | Gargalo visado | Previsão de Amdahl | Ganho medido | Ganho cumulativo / MFU |

<!--en:ae2491a1-->
| **0. Baseline (`fp32`/`tf32`)** | Referência ($26\text{ ms}$ / $8192$ tok) | — | $1.00\times$ | $1.00\times$ ($\sim 22\%$ de MFU) |

<!--en:cc89345a-->
| **1. `torch.compile`** | Tráfego fora de matmul e despacho do host | $\le 1.6\times$ | $1.16\times$ | $1.16\times$ ($\sim 25\%$ de MFU) |

<!--en:b0f8332c-->
| **2. `bf16` (FlashAttention já ativo)** | GEMMs nos Tensor Cores | $1.5\text{--}2.0\times$ | $1.74\times$ | $\approx 2.0\times$ ($\sim 44\%$ de MFU) |

<!--en:e2f24d11-->
| **3. Lote $64 \to 512$** | Trabalho fixo do passo de $40\text{ B/param}$ ($0.75\text{ ms}$) | $\approx 1.05\times$ | $1.02\times$ | **$\approx 2.1\times$ ($\sim 45\%$ de MFU)** |

<!--en:79ab3dbb-->
| **Ramo: Checkpointing** | Memória de ativações ($8.6 \to 3.2\text{ GiB}$) | $\ge 0.77\times$ | $0.85\times$ | Economia de memória (descartado) |

<!--en:d097122b-->
| **4. Paralelismo de dados em 4 GPUs** | Teto de 1 GPU (allreduce de $48\text{ ms}$) | $\approx 2.7\times$ (lote 512) | **$\approx 2.9\times$** sobre 1 GPU | **$\approx 6\times$ sobre o baseline de 1 GPU** |

<!--en:d26f54f7-->
::: {.slide title="Resumo: Otimização Passo a Passo do Transformer" only="jax"}

<!--en:c5a222f8-2-->
[Principais Conclusões]{.kicker}

<!--en:4490ca8b-2-->
| Etapa de otimização | Gargalo visado | Previsão de Amdahl | Ganho medido | Ganho cumulativo / MFU |

<!--en:6ff94da4-->
| **0. Baseline (`fp32`/`tf32`)** | Referência ($24\text{ ms}$ / $8192$ tok) | — | $1.00\times$ | $1.00\times$ ($\sim 23\%$ de MFU) |

<!--en:b76bb8c8-->
| **1. `jit_partial`** | Despacho do host | $1.02\times$ | $1.01\times$ | $1.01\times$ ($\sim 24\%$ de MFU) |

<!--en:df8dda23-->
| **2. `bf16` + atenção fundida** | GEMMs nos Tensor Cores e atenção $T \times T$ | $1.5\text{--}2.0\times$ | $1.45\times$, depois $1.35\times$ | $\approx 2.0\times$ ($\sim 47\%$ de MFU) |

<!--en:6c871822-->
| **3. Lote $64 \to 512$** | Trabalho fixo do passo de $40\text{ B/param}$ ($0.75\text{ ms}$) | $\approx 1.05\times$ | $1.06\times$ | **$\approx 2.1\times$ ($\sim 50\%$ de MFU)** |

<!--en:634cb76f-->
| **Ramo: Checkpointing** | Memória de ativações ($7.4 \to 2.6\text{ GiB}$) | $\ge 0.76\times$ | $0.79\times$ | Economia de memória (descartado) |

<!--en:37d80bd8-->
| **4. Paralelismo de dados em 4 GPUs** | Teto de 1 GPU (allreduce de $48\text{ ms}$) | $\approx 2.6\times$ (lote 512) | **$\approx 3.2\times$** sobre 1 GPU | **$\approx 7\times$ sobre o baseline de 1 GPU** |
