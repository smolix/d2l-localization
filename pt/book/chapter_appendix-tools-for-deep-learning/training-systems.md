<!--en:c310ce27-->
# Treinamento Distribuído de Modelos

<!--en:31fbbddd-->
As seções sobre múltiplas GPUs do :numref:`chap_performance` treinaram uma ResNet e um GPT nas quatro GPUs de uma única máquina dando a cada GPU uma cópia do modelo, e mostraram como dividir o estado de treinamento entre as GPUs abre espaço para um modelo que nenhuma GPU isolada comporta. Os modelos que se ajustam na prática costumam ser ainda maiores. Um modelo de linguagem com 7 bilhões de parâmetros, treinado com o Adam, precisa de cerca de 112 GB para seus pesos, gradientes e estado do otimizador antes mesmo de armazenar uma única ativação. Isso supera os 80 GB de uma H100, e treinar tal modelo do zero em uma única GPU levaria anos.

<!--en:b56d6631-->
Como distribuímos o estado e o trabalho de uma execução de treinamento por muitos aceleradores, possivelmente em muitas máquinas, para que ela calcule o mesmo resultado em menos tempo? Toda resposta particiona algo: o lote, o estado de treinamento, as camadas ou a sequência. Cada partição acrescenta comunicação, e cada trabalhador adicionado é mais um ponto em que a execução pode falhar. Partimos, portanto, de um baseline medido em um único dispositivo e adicionamos a técnica mais simples que remova um limite observado de memória ou de vazão. Ordenamos as técnicas pelo limite que cada uma remove, associamo-las às bibliotecas que as implementam em novembro de 2026 e encerramos com as práticas que mantêm viva uma execução de várias semanas.

<!--en:088b5d9f-->
## Formas de Paralelismo

<!--en:0ff34f78-->
### A Escada de Escalamento

<!--en:d7bd8d9e-->
Cada técnica abaixo remove um limite da anterior e adiciona comunicação; por isso, nós as adotamos em ordem, como os degraus de uma *escada de escalamento* (:numref:`fig_tools_training_ladder`).

<!--en:55fbf3be-->
![Uma escada prática de escalamento avança de um acelerador para replicação, fragmentação e paralelismo composto.](../img/tools-training-ladder.svg)

<!--en:19311187-->
1. **Um acelerador** estabelece a referência: curva de perda, tokens ou exemplos por segundo, pico de memória e um checkpoint em que você pode confiar.

<!--en:385fa20b-->
1. **Paralelismo de dados (DDP)** replica o modelo em cada GPU, entrega a cada uma uma fatia diferente do lote e tira a média dos gradientes após cada passagem reversa. É a escolha certa sempre que o modelo, os gradientes e o estado do otimizador cabem em um único dispositivo.

<!--en:e2839387-->
1. **Paralelismo de dados totalmente fragmentado (FSDP)**, o estágio 3 da família ZeRO, fragmenta parâmetros, gradientes e estado do otimizador entre as GPUs e reúne cada camada apenas enquanto ela está sendo usada (:numref:`subsec_mgp-fsdp`). Ele divide a memória de estado por dispositivo pelo número de GPUs e comunica cerca de 1.5 vez o volume do DDP.

<!--en:2d06d5b3-->
1. **Paralelismo de tensores, de pipeline, de contexto e de especialistas** divide camadas individuais, grupos de camadas consecutivas, a dimensão da sequência e os especialistas de uma mistura de especialistas (:numref:`sec_moe`), respectivamente. Sistemas de grande porte compõem vários desses eixos, porque nenhum eixo isolado escala longe o bastante por conta própria.

<!--en:6c259180-->
No PyTorch, o DDP e o FSDP precisam de um inicializador e de um empacotador (wrapper):

<!--en:4d947696-->
Dentro de `train.py`, `DistributedDataParallel(model)` aplica o DDP e `fully_shard(model)` de `torch.distributed.fsdp` aplica o FSDP. Essa API, conhecida como FSDP2, armazena cada parâmetro fragmentado como um `DTensor`, e o PyTorch a recomenda em lugar do empacotador mais antigo `FullyShardedDataParallel`. No JAX, os arrays carregam um `NamedSharding` sobre uma malha de dispositivos, e `jax.jit` compila as operações coletivas que esses posicionamentos implicam (:numref:`sec_multi_gpu_concise`).

<!--en:9ffe9991-->
O paralelismo de tensores troca ativações dentro de cada camada, ao passo que o paralelismo de pipeline envia ativações apenas nas fronteiras entre estágios. No *Ultra-Scale Playbook* da Hugging Face, baseado em mais de 4000 execuções em até 512 GPUs, estender o paralelismo de tensores de um nó de 8 GPUs para dois custou tipicamente cerca de 43% da vazão, enquanto estender o paralelismo de pipeline da mesma maneira custou 14% quando cada passo tinha poucos microlotes. Mantenha o paralelismo de tensores dentro de um nó, onde o NVLink transporta seu tráfego, e mapeie as operações coletivas de maior volume para os enlaces mais rápidos.

<!--en:a82e512b-->
Uma identidade vale em todos os degraus. O tamanho do lote que o otimizador enxerga é

<!--en:00a1b670-->
o lote por dispositivo vezes o número de ranks paralelos em dados vezes o número de microlotes acumulados por passo do otimizador. Alterar o número de GPUs sem ajustar o tamanho do lote por dispositivo ou a taxa de aprendizado altera, portanto, o problema de otimização. Duas outras regras dizem respeito aos dados: amostradores distribuídos não devem duplicar exemplos, e a avaliação deve agregar métricas com os denominadores corretos. Violar qualquer uma das duas é o motivo habitual pelo qual uma execução em múltiplas GPUs relata uma acurácia diferente.

<!--en:1b9865b8-->
### Memória de Treinamento

<!--en:567a9a13-->
A maioria dos trabalhos ultrapassa uma única GPU porque o estado de treinamento não cabe na memória; assim, o primeiro cálculo é um orçamento de memória (:numref:`fig_tools_training_memory`).

<!--en:1d117875-->
![Fragmentação, checkpointing, acumulação e descarregamento reduzem diferentes parcelas de memória e introduzem diferentes custos.](../img/tools-training-memory.svg)

<!--en:d6d93568-->
O pico de memória de treinamento é a soma de parâmetros, gradientes, estado do otimizador, ativações, buffers de comunicação e sobrecarga do alocador. Para um modelo com 7 bilhões de parâmetros treinado em BF16 com o Adam, os parâmetros e os gradientes ocupam 14 GB cada e os dois momentos em FP32 do Adam ocupam 56 GB. A cópia mestra em FP32 dos parâmetros mantida pelo treinamento em precisão mista acrescenta 28 GB, totalizando 112 GB, ou 16 bytes por parâmetro. O modelo simplificado abaixo omite essa cópia mestra de 28 GB (restam $14 + 14 + 56 = 84\text{ GiB}$ de estado do modelo ao reutilizar os valores em GB como GiB) e acrescenta 18 GiB de ativações e 5 GiB de buffers temporários ($107\text{ GiB}$ no total). É uma aproximação grosseira, mas ordena corretamente as estratégias e não precisa de GPU para rodar:

<!--en:c47bf712-->
O treinamento simples precisa de 107 GiB, mais do que uma H100 de 80 GB comporta. O DDP com checkpointing de ativações ainda precisa de 95 GiB em cada GPU: ele replica os 84 GiB de estado, e apenas as ativações diminuem. O FSDP com checkpointing em oito GPUs divide o estado por oito e precisa de 22 GiB por dispositivo.

<!--en:f52d10b5-->
Cada técnica padrão de memória altera uma parcela diferente da soma a um custo diferente. A **precisão mista** reduz os bytes usados por tensores e operações selecionados. A **acumulação de gradientes** executa um microlote menor por passo mantendo o lote global da :eqref:`eq_global_batch`, o que reduz a memória de ativações, mas não o estado do modelo. O **checkpointing de ativações** recalcula ativações selecionadas durante a retropropagação; sua economia de memória e seu custo adicional de computação dependem de quais ativações são mantidas. O **descarregamento para CPU ou NVMe** (offload), como o ZeRO-Offload do DeepSpeed, move o estado para fora da memória do dispositivo e adiciona transferências entre host e dispositivo a cada passo. **LoRA e QLoRA** treinam pequenos adaptadores de posto baixo em vez de todos os pesos, eliminando a maior parte dos gradientes e do estado do otimizador; o QLoRA também armazena os pesos congelados em 4 bits, de modo que um modelo de 7B pode passar por ajuste fino em uma única placa de 16 GB. Combine técnicas de forma deliberada: otimizações individualmente sensatas podem interferir na compilação, na sobreposição ou na estabilidade numérica.

<!--en:259e3520-->
## Bibliotecas de Software

<!--en:7d406ca9-->
Além de um único nó, poucas pessoas implementam essas técnicas à mão. Bibliotecas as implementam, e a escolha entre elas decorre principalmente da escala do trabalho. Os projetos abaixo eram mantidos ativamente e amplamente usados em novembro de 2026; essa camada muda rápido, portanto verifique as versões recentes de um projeto antes de adotá-lo.

<!--en:33f5f6db-->
**Recursos nativos do PyTorch.** Além do DDP e do FSDP2, o PyTorch conta com APIs de paralelismo de tensores e de contexto construídas sobre `DTensor` e uma API de paralelismo de pipeline, `torch.distributed.pipelining`. Sua documentação ainda as marca como experimentais ou em fase alfa. A maioria das ferramentas de mais alto nível abaixo gera chamadas para essas primitivas.

<!--en:fe24493f-->
**Pilha da Hugging Face.** O `accelerate` inicia o mesmo script em DDP, FSDP2 ou DeepSpeed, selecionados por um arquivo de configuração em vez de alterações no código; `transformers.Trainer` apoia-se sobre ele; `peft` implementa LoRA e QLoRA; e `trl` fornece treinadores para ajuste fino supervisionado, DPO e aprendizado por reforço no estilo GRPO. Essa pilha cobre a maioria dos trabalhos de ajuste fino em um único nó ou em um pequeno cluster.

<!--en:073dadb5-->
**DeepSpeed.** Estágios ZeRO 1–3 (fragmentando o estado do otimizador, depois os gradientes e por fim os parâmetros) somados ao descarregamento para CPU e NVMe. O ZeRO introduziu a fragmentação que o FSDP2 agora oferece nativamente, e o FSDP2 também pode transferir estado em offload para a memória da CPU. O DeepSpeed continua sendo a escolha habitual quando um trabalho faz offload para NVMe ou quando outro framework se baseia nele.

<!--en:3ffc5da7-->
**Megatron Core e TorchTitan.** Bibliotecas para pré-treinamento em larga escala. O Megatron Core da NVIDIA implementa paralelismo de tensores, de pipeline, de contexto e de especialistas com treinamento em FP8 e FP4; o Megatron-LM é sua pilha de treinamento de referência. O TorchTitan é o equivalente nativo do PyTorch: uma pilha de referência compacta que compõe o FSDP2 com paralelismo de tensores, de pipeline, de contexto e de especialistas, com definições de modelos que incluem o Llama 3 de 405B e o DeepSeek-V3 e medições publicadas em até 512 GPUs. Ambos atendem a modelos que precisam de várias formas de paralelismo simultaneamente.

<!--en:55007933-->
**Interfaces de ajuste fino.** O Unsloth começou com LoRA e QLoRA rápidos em uma única GPU por meio de kernels fundidos e agora também cobre ajuste fino completo, GRPO e múltiplas GPUs; seus ganhos dependem do modelo, do comprimento da sequência e do hardware. O Axolotl conduz ajustes finos completos e eficientes em parâmetros em um ou vários nós a partir de um único arquivo YAML, com backends FSDP2 e DeepSpeed. O LLaMA-Factory cobre um escopo semelhante com uma interface web. O `torchtune`, da equipe do PyTorch, encerrou o desenvolvimento ativo em 2025.

<!--en:dc2faa5a-->
**JAX.** O MaxText é a pilha de referência para pré-treinamento e pós-treinamento em TPUs e GPUs. O Marin, que treina com o Levanter, registra suas execuções de treinamento dos dados brutos ao modelo final, incluindo experimentos malsucedidos, e publica o código, os pipelines de dados e os logs para que outras pessoas possam reproduzi-los.

<!--en:7c97c656-->
**Pós-treinamento com aprendizado por reforço.** O veRL combina treinamento em FSDP, FSDP2 ou Megatron com vLLM ou SGLang para gerar trajetórias (rollouts). O OpenRLHF apoia-se em Ray, DeepSpeed e vLLM.

<!--en:d0d1298e-->
### Ferramentas por Escala

<!--en:9ff3d72f-->
:Ferramentas de treinamento por escala (em novembro de 2026)

<!--en:a4983b78-->
| Escala | Trabalho típico | Ferramenta indicada |

<!--en:c8af2005-->
| 1 GPU, ≥ 8 GB | ajuste fino LoRA/QLoRA ≤ 8B | Unsloth, ou PEFT + Trainer |

<!--en:991f291b-->
| 1 nó, 2–8 GPUs | ajuste fino completo até ~30B, DDP/FSDP2 | Accelerate ou Axolotl |

<!--en:0a41747f-->
| poucos nós | ajuste fino grande, pré-treinamento pequeno | FSDP2 + torchrun, DeepSpeed |

<!--en:ae7e196c-->
| muitos nós | pré-treinamento em larga escala, MoE | Megatron Core, TorchTitan, MaxText |

<!--en:9bb29cd5-->
| pós-treinamento com RL | pipelines GRPO/DPO | TRL (pequeno), veRL/OpenRLHF (grande) |

<!--en:25d603b1-->
Os tamanhos de modelo decorrem dos 16 bytes por parâmetro de um ajuste fino completo: oito GPUs de 80 GB comportam o estado de cerca de 30B de parâmetros com espaço para ativações. Use a linha mais simples que atenda às restrições medidas, já que as linhas mais abaixo na tabela exigem mais configuração.

<!--en:d6d63535-->
## Tolerância a Falhas em Execuções Longas

<!--en:154ed00e-->
Uma execução que trava no décimo dia e não pode ser retomada não produziu nada. À medida que o número de trabalhadores e a duração de um trabalho crescem, falhas de hardware, rede e software tornam-se rotineiras; por isso, a recuperação precisa ser projetada e testada como o restante do treinamento.

<!--en:4e6556dd-->
* **Salve checkpoints de forma completa e atômica.** Um checkpoint retomável guarda o estado do modelo e do otimizador, o escalonamento da taxa de aprendizado e a contagem de passos, a posição do carregador de dados e o estado do RNG. Grave em um caminho temporário e renomeie ao concluir, para que uma falha do processo de treinamento no meio da escrita não destrua o checkpoint anterior; mantenha mais de um até que a restauração tenha sido testada. Checkpoints fragmentados (por rank) evitam reunir um modelo maior do que a memória de qualquer host individual.

<!--en:f24f9752-->
* **Ensaie a recuperação.** Encerre o trabalho deliberadamente, restaure em trabalhadores novos e verifique se a perda, a contagem de passos e a posição nos dados continuam como se nada tivesse acontecido. Teste a recuperação antes de depender de instâncias com preço spot (:numref:`sec_cloud_instances`), cuja economia depende de retomar a execução após cada interrupção.

<!--en:99bf43c1-->
* **Mantenha os aceleradores abastecidos de dados.** Perfile o carregamento de dados separadamente da computação: leituras de armazenamento, decodificação e aumento de dados, tokenização e transferência do host para o dispositivo. Uma GPU que espera por entrada entrega baixa vazão, e adicionar GPUs a um trabalho limitado por dados aumenta a contenção sem aumentar a velocidade.

<!--en:7ec275cf-->
* **Monitore a convergência além da velocidade.** Uma alta taxa de tokens não diz nada sobre a perda. Registre ambas, além do tempo gasto em operações coletivas e em checkpointing. Depure falhas distribuídas reproduzindo-as em um processo, depois em um nó e depois em muitos, com o rank e o host em cada linha de log.

<!--en:2ec91de0-->
Essas práticas tornam uma execução reiniciável, mas cada checkpoint e cada reinício ainda custam tempo; os exercícios calculam como esse custo define o melhor intervalo de checkpoint para uma dada taxa de falhas.

<!--en:30ac03ff-->
## Resumo

<!--en:dffc5f25-->
O treinamento distribuído particiona o lote, o estado de treinamento, as camadas ou a sequência entre trabalhadores. Partindo de um baseline medido em uma única GPU, use DDP enquanto o estado do modelo couber na memória, passe para FSDP ou ZeRO quando não couber e adicione paralelismo de tensores, de pipeline, de contexto ou de especialistas apenas quando a escala do modelo exigir, mantendo o paralelismo de tensores — intenso em comunicação — dentro de um nó NVLink. Como o pico de memória é a soma de parcelas distintas, a fragmentação, o checkpointing de ativações, a acumulação de gradientes, o descarregamento para o host e o LoRA encolhem, cada um, uma parcela específica a um custo previsível de comunicação, recomputação ou tempo de transferência. Em novembro de 2026, escolhas comuns são Unsloth ou PEFT em uma única GPU, Accelerate ou Axolotl com FSDP2 em um único nó, Megatron Core, TorchTitan ou MaxText para pré-treinamento em múltiplos nós, e TRL ou veRL para pós-treinamento com aprendizado por reforço. Execuções de várias semanas terminam de forma confiável quando os checkpoints são completos e gravados atomicamente, a recuperação é ensaiada com antecedência, os pipelines de dados acompanham o ritmo da computação e a convergência é registrada lado a lado com a vazão.

<!--en:2294243a-->
## Exercícios

<!--en:2c003954-->
1. **Tamanho do lote global.** Um trabalho de pré-treinamento usa sequências de 4096 tokens e um lote global de $2^{22} \approx 4.2$ milhões de tokens, isto é, 1024 sequências por passo do otimizador. Cada GPU comporta no máximo 4 sequências por microlote.
    1. Para $N_{\textrm{ranks}} \in \{32, 64, 128, 256\}$, escolha $B_{\textrm{device}}$ e $N_{\textrm{accumulation}}$ na :eqref:`eq_global_batch` de modo que o lote global permaneça em 1024 sequências com o menor número possível de passos de acumulação. Qual é o maior número total de processos capaz de treinar com esse lote global apenas sob paralelismo de dados?
    1. Suponha que um microlote de 4 sequências leve tempo $t_{\textrm{mb}}$ e que o all-reduce dos gradientes ao final de cada passo do otimizador leve tempo $t_{\textrm{ar}}$, sem sobreposição. Escreva o tempo por passo do otimizador e os tokens por segundo por GPU como funções de $N_{\textrm{ranks}}$. Para $t_{\textrm{ar}} = 2t_{\textrm{mb}}$, por qual fator diminui o tempo para treinar sobre um número fixo de tokens quando o número total de processos dobra de 32 para 64, e de 128 para 256? O que limita o ganho de velocidade conforme o número total de processos cresce?
    1. Um colega migra o trabalho de 64 para 128 GPUs e mantém $B_{\textrm{device}}$ e $N_{\textrm{accumulation}}$. Como mudam o lote global e o número de passos do otimizador para um número fixo de tokens? Para métodos adaptativos como o Adam, a :numref:`sec_batch_size` escala a taxa de aprendizado com a raiz quadrada do lote, $\eta(b) = \sqrt{b/b_0}\,\eta_0$, em que $\eta_0$ é ajustada no tamanho de lote $b_0$. Qual taxa de aprendizado essa regra sugere se o lote maior for mantido, e o que acontece com um aquecimento especificado em passos?
   :exlabel:`ex_training-systems-global-batch`

<!--en:8a871c5d-->
1. [code] **Fragmentos de avaliação com preenchimento.** Um conjunto de avaliação de 10 001 exemplos é avaliado em 8 ranks, e o rank $r$ itera sobre `DistributedSampler(dataset, num_replicas=8, rank=r, shuffle=False)`. Como `num_replicas` e `rank` são passados explicitamente, um único processo pode construir os amostradores de todos os ranks sem iniciar um grupo de processos.
    1. Colete os índices de todos os 8 amostradores para `dataset = list(range(10001))`. Quantos índices existem, quais exemplos ocorrem duas vezes e em quantos pontos percentuais, no máximo, as duplicatas podem deslocar a acurácia medida?
    1. Repita com `drop_last=True`. Quais exemplos nunca são avaliados?
    1. Escreva uma avaliação exata na qual os ranks particionam os 10 001 exemplos sem preenchimento, cada rank conta suas predições corretas e seus exemplos, e os ranks combinam as contagens com `torch.distributed.all_reduce`. Teste a redução em um único processo simulando os 8 ranks com predições aleatórias e substituindo o all-reduce por uma soma sobre os ranks. Por que a média das 8 acurácias por rank não é exata para esses fragmentos?
   :exlabel:`ex_training-systems-padded-evaluation`

<!--en:eb54014a-->
1. [code] **Paridade na retomada.** Uma execução retomada está correta quando calcula os mesmos parâmetros de uma execução ininterrupta. Construa um pequeno experimento na CPU: um MLP de duas camadas com dropout, treinado em 1024 exemplos aleatórios com 20 características pelo Adam com um escalonamento de aquecimento `LambdaLR`. Os exemplos vêm de um `DataLoader` com tamanho de lote 32 e `shuffle=True`, cujo embaralhamento recebe uma semente por época por meio de seu próprio `torch.Generator`.
    1. Treine por 64 passos sem interrupção. Em uma segunda execução, treine por 40 passos, salve um checkpoint, reconstrua o modelo, o otimizador, o escalonador e o carregador de dados a partir de uma semente diferente, restaure o checkpoint e treine pelos 24 passos restantes. Faça com que os parâmetros finais de ambas as execuções sejam idênticos bit a bit. Qual objeto desse experimento guarda cada parte do estado listada na :numref:`subsec_training_long_run`, e como a restauração retoma o carregador de dados no meio de uma época?
    1. Omita cada parte do estado da restauração, uma por vez, e relate a maior diferença nos parâmetros após os 64 passos. Quais omissões apareceriam em uma curva de perda e quais passariam despercebidas?
    1. Simule uma falha durante `torch.save` gravando apenas a primeira metade dos bytes de um checkpoint em seu caminho final e carregue o arquivo. Em seguida, grave cada checkpoint em um arquivo temporário no mesmo diretório e mova-o para o destino com `os.replace`. Por que o caminho final contém um checkpoint completo — o anterior ou o novo — sempre que o processo de treinamento falha durante o segundo procedimento? Uma queda de energia pode deixar a renomeação registrada em disco antes do conteúdo do arquivo. De quais chamadas o procedimento precisa para sobreviver também a uma queda de energia?
   :exlabel:`ex_training-systems-resume-parity`

<!--en:e5fa1b8d-->
1. **Descarregamento do otimizador.** ● O ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` mantém parâmetros de 16 bits na GPU para as passagens direta e reversa, e mantém os parâmetros mestres em FP32 e os dois momentos do Adam na memória do host, onde a CPU realiza a atualização. Cada passo envia os gradientes de 16 bits ao host e recebe de volta os parâmetros atualizados de 16 bits. O artigo usa FP16, que tem o mesmo tamanho do BF16. Considere um modelo de 7B em uma única GPU que sustenta 400 TFLOP/s, conectada via PCIe a 50 GB/s em cada direção a um host cuja memória entrega 200 GB/s.
    1. Calcule o tempo por passo das duas transferências, executadas uma após a outra.
    1. A atualização na CPU é limitada pelo tráfego de memória. Conte os bytes por parâmetro que uma atualização do Adam lê e grava nesse layout e estime o tempo da atualização.
    1. Uma passagem direta e reversa custa cerca de $6N$ FLOPs por token para um modelo com $N$ parâmetros (:numref:`sec_scaling-laws`). Quantos tokens um passo deve conter para que as transferências e a atualização ocupem menos de 20% do tempo do passo quando nada se sobrepõe?
    1. A atualização de parâmetros atrasada em um passo do ZeRO-Offload calcula na CPU a atualização a partir dos gradientes do passo $k$ enquanto a GPU executa as passagens direta e reversa do passo $k + 1$ com os parâmetros produzidos pelos gradientes do passo $k - 1$. Sob qual condição a atualização passa então a não custar tempo adicional? O que o atraso muda na otimização?
   :exlabel:`ex_training-systems-optimizer-offload`

<!--en:468cec61-->
1. **Retomada com menos trabalhadores.** ● Um trabalho treina com FSDP em 64 ranks com $B_{\textrm{device}} = 4$ sequências e $N_{\textrm{accumulation}} = 4$, grava checkpoints fragmentados e precisa retomar em 48 ranks após perder dois nós.
    1. Classifique o conteúdo de um checkpoint retomável, conforme listado na :numref:`subsec_training_long_run`, entre estado que é igual em todos os ranks e estado que difere entre ranks. Para cada item por rank, indique o que a restauração deve fazer quando o número de ranks muda.
    1. Mostre que nenhuma escolha de $B_{\textrm{device}}$ e $N_{\textrm{accumulation}}$ em 48 ranks reproduz o lote global de 1024 sequências. Compare duas soluções — um lote global diferente e microlotes desiguais entre os ranks — pelo que cada uma altera na otimização e pelo que cada uma exige da normalização da perda.
    1. Projete uma ordem de dados para a qual a execução retomada veja cada exemplo restante da época exatamente uma vez, para qualquer número de ranks. Por que é insuficiente armazenar a posição de cada rank em seu próprio fragmento?
   :exlabel:`ex_training-systems-elastic-resume`

<!--en:1f7c36d7-->
1. [extended] **Escalonamentos de pipeline.** ●● Um pipeline de $p$ estágios treina sobre $m$ microlotes por passo do otimizador. A passagem direta de um microlote por um estágio leva tempo $t_f$, e sua passagem reversa leva $t_b = 2t_f$. Um estágio pode executar a passagem direta do microlote $j$ assim que o estágio anterior a tiver concluído, e a passagem reversa de $j$ assim que o estágio seguinte tiver concluído sua passagem reversa de $j$. Um estágio retém as ativações de $j$ desde sua passagem direta até sua passagem reversa. O GPipe :cite:`Huang.Cheng.Bapna.ea.2019` executa todas as passagens diretas antes de todas as passagens reversas, enquanto o escalonamento 1F1B de :citet:`Narayanan.Shoeybi.Casper.ea.2021` executa algumas passagens diretas de aquecimento e depois alterna uma passagem direta e uma passagem reversa. A fração de bolha de um escalonamento é seu tempo de passo menos o tempo ideal $m(t_f + t_b)$, dividido pelo tempo ideal.
    1. Escreva um simulador que receba a ordem das operações em cada estágio, execute cada operação assim que seu estágio estiver livre e suas entradas estiverem prontas, e retorne o tempo de passo e, para cada estágio, o maior número de microlotes cujas ativações ele retém simultaneamente.
    1. Gere ordens GPipe e 1F1B para quaisquer $p$ e $m$, deduzindo o número de passagens diretas de aquecimento de que cada estágio do 1F1B precisa. Execute-as para $p \in \{2, 4, 8\}$ e $m \in \{1, 4, 8, 32\}$. A partir dos resultados, deduza a fração de bolha e a memória de ativações de cada escalonamento como funções de $p$ e $m$.
    1. Na atribuição intercalada de :citet:`Narayanan.Shoeybi.Casper.ea.2021`, cada dispositivo mantém $v$ blocos não consecutivos de camadas. Um microlote passa então por $pv$ estágios e visita cada dispositivo $v$ vezes, cada uma a $1/v$ do custo. Simule esse esquema para $v \in \{1, 2, 4\}$ com todas as passagens diretas primeiro. Como a fração de bolha e o número de transferências ponto a ponto por passo dependem de $v$?
    1. Com paralelismo de dados de grau $d$ em torno do pipeline e microlotes de $b$ sequências, o lote global de 1024 sequências do Exercício :exref:`ex_training-systems-global-batch` fornece $m = 1024/(db)$. Para $p = 8$ e $b = 1$, calcule a fração de bolha do 1F1B em $d = 8$, 16 e 64. O que limita o grau de paralelismo de dados de um trabalho em pipeline com um lote global fixo?
   :exlabel:`ex_training-systems-pipeline-schedules`

<!--en:27107f33-->
[Discussões](https://d2l.discourse.group/t/36846)

<!--en:4b9e61de-->
Treinamento Distribuído de Modelos: DDP, FSDP/ZeRO, Paralelismo 3D e Tolerância a Falhas<br>**escada de escalamento · DDP vs. FSDP2 · paralelismo de tensores e de pipeline · invariante do lote global · fragmentação de memória · ZeRO-Offload · checkpoints atômicos**

<!--en:4333579a-->
::: {.slide title="Por Que o Treinamento em um Único Acelerador Esbarra em um Limite"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:a10504d6-->
- **A barreira de memória de 7B em uma única GPU ($112\text{ GB}$):** o Adam em precisão mista mantém pesos em BF16 ($14\text{ GB}$), gradientes em BF16 ($14\text{ GB}$), pesos mestres em FP32 ($28\text{ GB}$) e momentos $m, v$ do Adam em FP32 ($56\text{ GB}$) — superando uma H100 de $80\text{ GB}$ antes de qualquer ativação.

<!--en:010aba3a-->
- **Quatro eixos de particionamento:** divida o lote (DDP), o estado de treinamento (FSDP/ZeRO), as matrizes/estágios das camadas (TP/PP) ou a sequência/especialistas (CP/EP).

<!--en:12aa0b35-->
- **Regra de ouro:** parta de um baseline verificado em 1 GPU e suba um degrau de cada vez.

<!--en:7b517e9c-->
::: {.slide title="A Escada de Escalamento Distribuído"}

<!--en:30faf367-->
[Escalamento Progressivo]{.kicker}

<!--en:a69f9ac3-->
Suba a escada de escalamento em ordem estrita de volume crescente de comunicação e complexidade de engenharia:

<!--en:bdd325e9-->
1. **Baseline em um único acelerador:** verifique convergência da perda, vazão em tok/s, pico de memória e restauração de checkpoint.

<!--en:049fa70e-->
2. **Paralelismo de dados (DDP):** replique o modelo em cada GPU, divida o lote e aplique `all_reduce` aos gradientes uma vez por passo. Use sempre DDP enquanto o estado couber em uma GPU.

<!--en:021cf049-->
3. **Paralelismo de dados totalmente fragmentado (FSDP / ZeRO-3):** fragmente parâmetros, gradientes e estados do otimizador entre $W$ GPUs; aplique `all_gather` às camadas sob demanda ($\sim 1.5\times$ o tráfego do DDP).

<!--en:e65169f9-->
4. **Paralelismo composto 3D/4D (TP / PP / CP / EP):** divida camadas individuais, estágios de camadas, sequências ou especialistas quando uma única camada ou ativação exceder a capacidade do dispositivo.

<!--en:7a5961de-->
::: {.slide title="Paralelismo de Dados (DDP) vs. FSDP2 / NamedSharding"}

<!--en:4fe76198-->
[Degraus 2 e 3]{.kicker}

<!--en:2b492f7e-->
- **Degrau 2: DDP (`DistributedDataParallel`):** replica todo o estado $16N$ em cada GPU e tira a média dos gradientes agrupados em buckets via `all_reduce` ($\approx 2S$ de tráfego); melhor escolha sempre que o estado cabe na memória.

<!--en:8969e8c6-->
- **Degrau 3: FSDP2 (`fully_shard` / `DTensor` e `NamedSharding` do JAX):** divide parâmetros, gradientes e momentos do Adam por $W$ ($16N/W$), sobrepondo `all_gather` e `reduce_scatter` por camada ($\approx 3S = 1.5\times$ o tráfego do DDP).

<!--en:feb12591-->
::: {.slide title="Paralelismo de Tensores, de Pipeline, de Contexto e de Especialistas"}

<!--en:bc8ffa14-->
[Degrau 4: Eixos de Modelo e Sequência]{.kicker}

<!--en:7dd7bf96-->
- **Divisões intracamada vs. intercamadas:** o paralelismo de tensores (TP) divide matrizes dentro de cada bloco (2 coletivas/camada no caminho crítico), enquanto o paralelismo de pipeline (PP) passa ativações ponto a ponto nas fronteiras dos estágios.

<!--en:5faef273-->
- **Regra de topologia de hardware (*Ultra-Scale Playbook*):** mantenha o **TP de alta frequência dentro de um nó NVLink de 8 GPUs** ($450\text{--}900\text{ GB/s}$; estender o TP entre nós custa $-43\%$) e escale **PP + FSDP/DDP entre nós**.

<!--en:83d4d72a-->
::: {.slide title="Escalonamentos de Pipeline: Bolha e Memória no GPipe vs. 1F1B"}

<!--en:b208fad1-->
[Mecânica de Pipeline]{.kicker}

<!--en:a9bf4ba1-->
- **GPipe (todas as $m$ passagens diretas, depois todas as $m$ reversas):** precisa de $m \gg p$ para encolher a bolha, forçando o estágio 1 a reter **as ativações de todos os $m$ microlotes de uma vez** (memória $O(m)$).

<!--en:1d99dac9-->
- **Escalonamento 1F1B:** alterna 1 passagem direta e 1 reversa após o aquecimento, atingindo a mesma bolha $(p-1)/m$ enquanto limita as ativações ativas a **$\le p$ microlotes**.

<!--en:3ce7aa9b-->
::: {.slide title="O Invariante do Tamanho do Lote Global em Todos os Degraus"}

<!--en:b7775888-->
[Semântica da Otimização]{.kicker}

<!--en:d909aaf0-->
- **Preservando a dinâmica de otimização:** dobrar $N_{\text{ranks}}$ de $64 \to 128$ sem reduzir $N_{\text{accumulation}}$ pela metade **dobra silenciosamente $B_{\text{global}}$** e reduz os passos do otimizador pela metade.

<!--en:bcd952de-->
- **Quando $B_{\text{global}}$ aumenta:** escale a taxa de aprendizado do Adam por $\sqrt{B/B_0}$ e defina o aquecimento em **tokens**, em vez de passos.

<!--en:982da7b6-->
::: {.slide title="Amostradores Distribuídos e Agregação Exata de Métricas"}

<!--en:ee33801a-->
[Armadilhas de Corretude]{.kicker}

<!--en:b2201c61-->
- **Bug do `DistributedSampler` com preenchimento:** o preenchimento padrão repete os primeiros exemplos para que cada rank receba $\lceil N/W \rceil$ itens, distorcendo as métricas de validação.

<!--en:d74770ad-->
- **Avaliação distribuída exata:** divida os exemplos sem preenchimento, contabilize inteiros locais `(correct_r, count_r)` e aplique `all_reduce(SUM)` ao numerador e ao denominador uma única vez.

<!--en:8b290817-->
::: {.slide title="Anatomia do Pico de Memória de Treinamento"}

<!--en:0531592f-->
[Orçamento de Memória]{.kicker}

<!--en:5cbb6d02-->
O pico de memória por GPU é a soma do estado do modelo, das ativações salvas, dos buffers temporários de comunicação e da fragmentação do alocador:

<!--en:c26dbe97-->
- **Estado do Adam em precisão mista para um modelo de 7B ($16\text{ B/param} = 112\text{ GB}$):**
  - parâmetros em BF16: $2N = 14\text{ GB}$
  - gradientes em BF16: $2N = 14\text{ GB}$
  - parâmetros mestres em FP32: $4N = 28\text{ GB}$
  - primeiro e segundo momentos do Adam ($m, v$) em FP32: $8N = 56\text{ GB}$

<!--en:f825af10-->
- **Termos dinâmicos:** as ativações crescem linearmente com $B_{\text{device}} \times T$, enquanto os buffers temporários de operações coletivas acrescentam $4\text{--}8\text{ GiB}$.

<!--en:966b2c09-->
::: {.slide title="Modelando a Memória por Dispositivo: DDP vs. FSDP" layout="tight"}

<!--en:866d757c-->
[Modelo Executável de Memória]{.kicker}

<!--en:2786e9c1-->
Mesmo deixando de fora a cópia de pesos mestres de $28\text{ GB}$ ($84\text{ GiB}$ de estado $+ 18\text{ GiB}$ de ativações $+ 5\text{ GiB}$ de buffers temporários), nosso script de dimensionamento mostra por que o DDP não consegue acomodar o ajuste fino completo de um modelo de 7B em GPUs de 80 GB:

<!--en:5c1dbd2b-->
- **1 GPU simples ($107.0\text{ GiB}$):** excede uma H100 de $80\text{ GB}$.

<!--en:61b01a6c-->
- **DDP em 8 GPUs + checkpointing de ativações ($95.3\text{ GiB/GPU}$):** o checkpointing reduz as ativações de $18\text{ GiB}$ para $6.3\text{ GiB}$, mas o DDP **replica todos os $84\text{ GiB}$ de estado do modelo** em cada GPU — ainda estourando a memória (OOM).

<!--en:fb57d3ee-->
- **FSDP em 8 GPUs + checkpointing de ativações ($21.8\text{ GiB/GPU}$):** fragmentar o estado por $8$ corta o estado por GPU para $10.5\text{ GiB}$, deixando quase $60\text{ GiB}$ de folga para microlotes maiores.

<!--en:858b6f84-->
::: {.slide title="Modelando a Memória por Dispositivo: DDP vs. FSDP (Código)" layout="tight"}

<!--en:866d757c-2-->
[Modelo Executável de Memória]{.kicker}

<!--en:ed77d72f-->
::: {.slide title="Cinco Técnicas Ortogonais de Redução de Memória"}

<!--en:8e48918b-->
[Contrapartidas de Otimização de Memória]{.kicker}

<!--en:ba6c0ae5-->
- **Fragmentação e checkpointing:** o FSDP2/ZeRO divide o estado $16N$ por $W$ ($\sim 1.5\times$ mais comunicação), enquanto o checkpointing de ativações troca $+25\text{--}33\%$ de FLOPs para manter apenas a entrada de cada bloco (ainda $O(L)$, mas apenas $d$ valores por token por bloco).

<!--en:b62044f9-->
- **Acumulação, offload e adaptadores:** a acumulação de gradientes reduz o microlote $B_{\text{device}}$, o descarregamento para CPU move pesos mestres/Adam pelo PCIe, e o LoRA/QLoRA congela os pesos base para eliminar $>98\%$ do estado de gradientes/otimizador.

<!--en:1278d0c7-->
::: {.slide title="Aritmética do Descarregamento do Otimizador para CPU (ZeRO-Offload)"}

<!--en:3ab8c8de-->
[Roofline Host-Dispositivo]{.kicker}

<!--en:64d40f17-->
- **Custo de offload por passo ($1.54\text{ s}$ para 7B):** enviar $14\text{ GB}$ de gradientes em BF16 e receber $14\text{ GB}$ de pesos em BF16 via PCIe a $50\text{ GB/s}$ leva $0.56\text{ s}$, mais $0.98\text{ s}$ para transmitir $196\text{ GB}$ ($28\text{ B/param}$) pela memória DDR da CPU a $200\text{ GB/s}$.

<!--en:0fb8ac44-->
- **Amortização e atualização atrasada:** manter o offload em $< 20\%$ do tempo do passo a $400\text{ TFLOP/s}$ exige $\ge 58{,}700\text{ tok/step}$ (ou uma atualização na CPU atrasada em 1 passo).

<!--en:04ff772f-->
::: {.slide title="Selecionando a Ferramenta Mais Simples para Sua Escala (Nov 2026)"}

<!--en:71e8c4d2-->
[Ecossistema de Software]{.kicker}

<!--en:f3656b79-->
- **1 GPU a 1 nó (2–8 GPUs):** use **Unsloth** ou **HF PEFT** para LoRA/QLoRA em uma única GPU, e **HF Accelerate**, **Axolotl** ou **LLaMA-Factory** para DDP/FSDP2 em um único nó.

<!--en:fe21b2ca-->
- **Múltiplos nós e pós-treinamento com RL:** use **PyTorch FSDP2 (`fully_shard`)** ou **DeepSpeed** em poucos nós, **TorchTitan / Megatron Core / MaxText** em 64–512+ GPUs e **TRL / veRL / OpenRLHF** para DPO/GRPO.

<!--en:27fd5c3f-->
::: {.slide title="Tolerância a Falhas: Checkpointing Completo e Atômico"}

<!--en:9ae90677-->
[Sobrevivendo a Falhas de Hardware]{.kicker}

<!--en:99fcbc1a-->
- **Pacote de checkpoint completo bit a bit:** salve pesos fragmentados do modelo, momentos do Adam, **estado do escalonador de taxa de aprendizado**, contadores de passos/tokens, **cursor determinístico de dados** e **estados do PRNG** por rank.

<!--en:79d99a8b-->
- **Renomeação atômica segura contra falhas:** nunca sobrescreva `ckpt` no local; grave em `ckpt.tmp`, chame `f.flush()` + `os.fsync()`, troque via **`os.replace("ckpt.tmp", "ckpt")`** e aplique `fsync` ao diretório.

<!--en:4e319fc5-->
::: {.slide title="Disciplina Operacional para Execuções Distribuídas Longas"}

<!--en:07746822-->
[Operações em Produção]{.kicker}

<!--en:34318867-->
Quatro hábitos operacionais separam execuções de treinamento de várias semanas que terminam daquelas que travam ou divergem silenciosamente:

<!--en:a5c1c392-->
- **1. Ensaie a recuperação antes do primeiro dia:**
  - encerre deliberadamente o trabalho de treinamento no passo 40, restaure em trabalhadores novos e verifique se a perda, a norma do gradiente e o lote de dados do passo 41 coincidem bit a bit com uma execução ininterrupta.
  - projete a ordenação dos dados globalmente pelo índice do exemplo para que a **retomada elástica** funcione mesmo se você precisar retomar em 48 GPUs após perder dois nós de 8 GPUs.

<!--en:ebca2309-->
- **2. Perfile os pipelines de entrada separadamente da computação na GPU:**
  - meça de forma independente leituras de armazenamento, decodificação de imagem/texto e taxas de cópia do host para o dispositivo; adicionar GPUs a um trabalho limitado por E/S só aumenta a contenção no armazenamento.

<!--en:d4c6663d-->
- **3. Monitore a convergência junto com a vazão do sistema:**
  - registre `(step, loss, grad_norm, tok/s, collective_ms, ckpt_ms)` com **rank e nome do host** em cada linha de log; isole bugs em $1\text{ process}$ $\to$ $1\text{ node}$ $\to$ $N\text{ nodes}$.

<!--en:0cbe457f-->
::: {.slide title="Teste de Conceitos: Fragmentação, Invariantes de Lote e Recuperação"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:82bb2da5-->
Analise estes três cenários de treinamento distribuído:

<!--en:5cf54973-->
1. Um trabalho de pré-treinamento mantém um lote global fixo de $B_{\text{global}} = 1{,}024$ sequências (4096 tokens cada $\approx 4.2\text{M}$ tokens), e cada GPU comporta no máximo $B_{\text{device}} = 4$ sequências por microlote. Qual é a acumulação mínima de gradientes $N_{\text{accumulation}}$ em $N_{\text{ranks}} = 64$ GPUs, e qual é o maior número total de processos capaz de treinar esse lote global apenas com paralelismo de dados?

<!--en:a990bf3a-->
2. Durante a restauração de um checkpoint, um colega restaura os pesos do modelo, os momentos do Adam e a posição do carregador de dados, mas esquece de restaurar o estado do escalonador `LambdaLR`. O que acontece com a execução de treinamento, e ela lançará uma exceção?

<!--en:4d68d2ac-->
3. Por que o FSDP2 comunica aproximadamente $1.5\times$ mais dados por passo do que o DDP?

<!--en:ea89a84b-->
::: {.slide title="Teste de Conceitos: Fragmentação, Invariantes de Lote e Recuperação (cont.)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:9cf4ce3b-->
1. Em 64 GPUs com $B_{\text{device}} = 4$, temos $N_{\text{accumulation}} = 1024 / (64 \times 4) = \mathbf{4}$. O maior número total de processos com paralelismo de dados puro (em $B_{\text{device}} = 1, N_{\text{accumulation}} = 1$) é de **$N_{\text{ranks}} = 1{,}024$ GPUs** (ou $256$ GPUs mantendo $B_{\text{device}} = 4$).

<!--en:228b99e7-->
2. **Ela nunca lança uma exceção**, mas a taxa de aprendizado volta ao passo 0 (executando novamente o aquecimento ou saltando de volta ao pico $\eta_{\max}$), **causando um pico súbito na perda ou degradação silenciosa de acurácia**.

<!--en:f3292fb3-->
3. Para $N$ parâmetros de tamanho $S = 2N$ bytes, o DDP executa um `all_reduce` dos gradientes ($\approx 2S$ bytes enviados/recebidos por GPU). O FSDP executa um `all_gather` dos pesos na passagem direta ($S$), outro `all_gather` dos pesos na passagem reversa ($S$) e um `reduce_scatter` dos gradientes ($S$) — totalizando **$3S$ bytes ($1.5\times$ o DDP)**.

<!--en:5074c86a-->
::: {.slide title="Resumo: Sistemas de Treinamento em Múltiplas GPUs e Distribuídos"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:c9292749-->
| Dimensão do sistema | Regra / equação central | Diretriz prática de engenharia |

<!--en:69072e13-->
| **Escada de escalamento** | 1 GPU $\to$ DDP $\to$ FSDP2 $\to$ TP + PP + CP/EP | Use DDP enquanto o estado couber; fragmente o estado com FSDP2 em seguida; mantenha o TP dentro de um nó NVLink |

<!--en:af500e38-->
| **Tamanho do lote global** | $B_{\text{global}} = B_{\text{device}} \cdot N_{\text{ranks}} \cdot N_{\text{accumulation}}$ | Ajuste $N_{\text{accumulation}}$ ou $\eta(B)$ sempre que mudar a contagem de GPUs para manter invariante a dinâmica de otimização |

<!--en:7e8b7a09-->
| **Contabilidade de memória** | $M_{\text{state}} = 16N\text{ B}$ (pesos/grads BF16 + mestre/Adam FP32) | Combine FSDP ($\div W$), checkpointing de ativações e LoRA/QLoRA deliberadamente para caber na VRAM alvo |

<!--en:02391c7e-->
| **Escalonamento de pipeline** | Fração de bolha $= (p - 1)/m$ | Use **1F1B** em vez de GPipe para limitar a memória de ativações simultâneas a $p$ microlotes |

<!--en:85329bb7-->
| **Avaliação distribuída** | $\text{Acc} = (\sum_r c_r) / (\sum_r n_r)$ | Evite duplicatas de amostradores com preenchimento em conjuntos de avaliação; aplique `all_reduce` separadamente às contagens do numerador e do denominador |

<!--en:781c7364-->
| **Tolerância a falhas** | Escrita atômica: `tmp` $\to$ `fsync` $\to$ `os.replace` | Salve modelo, otimizador, escalonador, cursor de dados e estado do RNG; ensaie a recuperação antes de execuções longas ou spot |
