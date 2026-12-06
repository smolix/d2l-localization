<!--en:7902ddfd-->
# Leitura Complementar

<!--en:cfd5025b-->
As seções deste capítulo ensinam um representante de cada ideia: um roofline com uma largura de banda de memória, uma GPU e seus enlaces, um compilador por framework, três maneiras de economizar memória em uma placa, um algoritmo coletivo, uma maneira de dividir o estado de um modelo entre GPUs e um transformer tornado rápido em uma máquina. Dois livros de acesso aberto são companheiros naturais para todo o capítulo: [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) (Austin et al., 2025) desenvolve rooflines, notação de fragmentação e custos coletivos para TPUs e GPUs, e [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) (Hugging Face, 2025) examina orçamentos de memória, paralelismo de dados, ZeRO e paralelismo em múltiplos nós com medições empíricas. Para uma introdução rápida aos três regimes da :numref:`sec_perf_model`, veja o ensaio de Horace He :cite:`He.2022`.

<!--en:300df661-->
## Medindo e Modelando

<!--en:f256a612-->
### Modelos de Desempenho Mais Refinados

<!--en:896b73c9-->
O roofline da :numref:`sec_perf_model` :cite:`Williams.Waterman.Patterson.2009` erra em ambas as direções. Alguns kernels operam acima de seu teto de largura de banda porque tensores que cabem no cache L2 de 72 MB ou na memória compartilhada chegam mais rápido que $\beta$. O roofline consciente de cache :cite:`Ilic.Pratas.Sousa.2014` traça um teto de largura de banda por nível da hierarquia de memória, e :citet:`Yang.Wang.Farrell.ea.2020` leem esses bytes por nível a partir de contadores de hardware para kernels de aprendizado profundo. Outros kernels ficam abaixo do teto porque mantêm poucos bytes em trânsito (lei de Little, :numref:`subsec_hw-gpu`). :citet:`Volkov.2016` mostra que instruções independentes dentro de uma única thread podem substituir warps extras e que modelos anteriores de desempenho de GPU erram a previsão de vazão em até 1.7 vez ao aplicar incorretamente a lei de Little.

<!--en:12f50225-->
### Temporizadores de Dispositivo e Perfiladores de Sistema

<!--en:977e410a-->
`d2l.Benchmark` (:numref:`sec_perf_model`) esvazia a fila antes de ler o relógio, o que tornaria lento um laço de treinamento em execução. Eventos CUDA (`torch.cuda.Event`) registram instantes de tempo no stream da GPU sem esvaziá-lo, embora seu intervalo inclua quaisquer lacunas em que a GPU aguardou o host. O perfilador da :numref:`subsec_perf-profiler` separa o tempo ocupado do tempo ocioso para um processo e exporta rastros para o Perfetto. O Nsight Systems da NVIDIA posiciona threads do sistema operacional, cópias de memória e chamadas NCCL de todos os processos em uma única linha do tempo, enquanto o Nsight Compute mede um único kernel contra ambos os tetos.

<!--en:e288fbfc-->
### O Pipeline de Entrada

<!--en:e06cf234-->
Leitores que treinam com imagens ou áudio frequentemente encontram um carregador de dados subalimentado antes de encontrarem sobrecarga de Python: a GPU aguarda enquanto a CPU decodifica e aplica aumento de dados ao próximo minilote. Quando o host tem menos núcleos livres do que a GPU precisa (:numref:`subsec_hw-cpu`), a decodificação pode migrar para a GPU (por exemplo, via NVIDIA DALI). :citet:`Mohan.Phanishayee.Raniwala.ea.2021` analisam paradas por dados em trabalhos de treinamento e eliminam grande parte desse tempo de espera com um cache consciente do treinamento e pré-processamento compartilhado entre buscas de hiperparâmetros.

<!--en:62ae0657-->
### Utilização e Tempo até uma Perda-Alvo

<!--en:f311bb68-->
A decomposição por kernels que encerra o estudo de caso (:numref:`subsec_ft-account`) foi realizada para o BERT por :citet:`Ivanov.Dryden.Ben-Nun.ea.2021`, que fundiram os kernels limitados por largura de banda entre produtos de matrizes para acelerar uma camada do codificador em $1.3\times$. A coluna `MFU` do estudo de caso é a métrica padrão informada em grandes execuções de treinamento :cite:`chowdhery2022palm`. A *utilização de FLOPs de hardware* (HFU) também contabiliza FLOPs recomputados, de modo que sob checkpointing de ativações ela supera a MFU :cite:`Korthikanti.Casper.Lym.ea.2022`; apenas a MFU compara sistemas de forma justa porque credita somente o trabalho exigido pelo modelo.

<!--en:7ebe969a-->
A vazão em tokens por segundo recompensa qualquer alteração que encurte um passo, mesmo uma que exija mais passos para convergir. O speedrun modded-nanoGPT :cite:`Jordan.2024`, portanto, classifica as alterações pelo tempo de relógio necessário para treinar um GPT até uma perda de validação fixa em oito GPUs, combinando kernels compilados e formatos de baixa precisão com o otimizador Muon (:numref:`sec_muon`).

<!--en:a2dc8fea-->
## Hardware e Formatos Numéricos

<!--en:a8b82c6f-->
### Outros Aceleradores

<!--en:7cc73e82-->
A análise de roofline aplica-se sem alterações a aceleradores além da :numref:`tab_gpu_specs`. O Instinct MI355X da AMD, o TPU7x do Google, o Gaudi 3 da Intel e o Trainium2 da AWS combinam todos HBM empilhada com unidades matriciais. Seus pontos de crista em bf16 variam de cerca de 230 FLOP/byte (Trainium2) a mais de 450 (Gaudi 3), de $1.4\times$ a $3\times$ os 164 FLOP/byte da nossa RTX 4090, tornando a fusão e os formatos estreitos ainda mais importantes.

<!--en:11d5e0c1-->
### Memória Unificada

<!--en:261372a5-->
A decodificação de fluxo único não roda mais rápido que a largura de banda de memória dividida pelos bytes dos pesos (:numref:`subsec_hw-two-workloads`), desde que os pesos caibam na memória. O M3 Ultra da Apple compartilha até 512 GB de memória entre CPU e GPU a 819 GB/s. Um modelo de 70B em 8 bits (~70 GB) não cabe em uma placa de 24 GB, ao passo que no M3 Ultra o limite de largura de banda permite cerca de uma dúzia de tokens por segundo. Essas máquinas de memória unificada trocam um teto de computação menor por alta capacidade, adequando-se à inferência de fluxo único em vez do treinamento.

<!--en:12a312f2-->
### Formatos com Escala por Bloco em Detalhe

<!--en:9ca89418-->
As escalas por bloco da :numref:`subsec_hw-gpu` adicionam uma pequena sobrecarga de bits. Nos formatos de microescala da OCP :cite:`Rouhani.Zhao.More.ea.2023`, uma escala em potência de dois de 8 bits compartilhada por 32 valores adiciona 0.25 bit por valor. O NVFP4 da NVIDIA compartilha uma escala fp8 entre 16 valores (0.5 bit por valor) mais uma escala fp32 por tensor, permitindo que o maior valor de cada bloco seja mapeado perto de 6 (o topo do intervalo do fp4) em vez de apenas dentro de um fator de dois. De qualquer modo, um peso ou ativação de 4 bits custa no máximo 4.5 bits.

<!--en:4234eebd-->
## Compiladores e Kernels

<!--en:4246a638-->
### Escrevendo Kernels Fundidos

<!--en:342bd9f6-->
Os compiladores da :numref:`sec_compilation` fundem cadeias elemento a elemento e reduções (:cite:`Ansel.Yang.He.ea.2024` para o PyTorch 2), mas não descobrem reescritas algorítmicas em blocos como o FlashAttention. O Triton :cite:`Tillet.Kung.Cox.2019` (e o Pallas do JAX) torna um bloco de tensor a unidade de programação: o autor especifica o particionamento em blocos e o armazenamento em buffer no chip enquanto o compilador gerencia threads, instruções vetoriais e memória compartilhada. O FlashAttention-2 :cite:`Dao.2024` paraleliza ao longo dos blocos de consultas, e o FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024` sobrepõe a movimentação de dados a produtos nos Tensor Cores e exponenciais em GPUs Hopper, além de adicionar suporte a fp8.

<!--en:090623ed-->
### Tempo de Compilação em Escala

<!--en:d17843bc-->
Compilar um passo pequeno (:numref:`subsec_comp-wholestep`) leva segundos, ao passo que compilar um modelo grande pode levar minutos por processo e forma. A compilação regional compila um bloco repetido (como uma camada de Transformer) uma única vez para todas as suas cópias (`torch.compiler.nested_compile_region`), e caches persistentes compartilham artefatos compilados entre processos (`torch.compiler.save_cache_artifacts`, `jax_compilation_cache_dir`). O ajuste automático (`mode='max-autotune'` no PyTorch; integrado ao XLA) avalia múltiplos particionamentos de produtos de matrizes em tempo de compilação, trocando uma compilação inicial mais longa por passos mais rápidos (:numref:`subsec_comp-wholestep`).

<!--en:6f6ab4d5-->
### Reprodução de Kernels no Treinamento

<!--en:578fa2da-->
Um grafo CUDA gravado fixa formas e endereços de memória (:numref:`subsec_comp-overhead`). As árvores de grafos CUDA por trás de `mode='reduce-overhead'` gravam as passagens direta e reversa uma vez por forma em um pool de memória compartilhado. Tensores retidos entre passos (como uma perda registrada) são sobrescritos na reprodução seguinte, a menos que sejam clonados, e quando o runtime não consegue detectar automaticamente a fronteira de um passo, `torch.compiler.cudagraph_mark_step_begin` a marca explicitamente.

<!--en:f418163a-->
### Exportando e Projetos Anteriores de Grafos

<!--en:5ae5488c-->
Um grafo capturado também pode rodar fora do Python: `torch.export` captura um grafo completo estritamente sem quebras de grafo, e uma função JAX compilada com JIT é rebaixada para StableHLO para implantação em dispositivos móveis, web e runtimes de inferência. Frameworks anteriores como Theano :cite:`Bergstra.Breuleux.Bastien.ea.2010` e TensorFlow 1 :cite:`Abadi.Barham.Chen.ea.2016` exigiam que os usuários construíssem grafos simbólicos estáticos explicitamente; compiladores por rastreamento recuperam o mesmo grafo do programa inteiro a partir de código eager comum :cite:`Frostig.Johnson.Leary.2018`.

<!--en:243c0297-->
## Memória

<!--en:ea815006-->
### Estado Menor do Otimizador

<!--en:5899876d-->
As duas estimativas de momentos do Adam ocupam 8 dos 16 bytes por parâmetro na :numref:`subsec_mp-anatomy`. Em vez de fragmentá-las entre GPUs (:numref:`sec_sharding`), o Adam de 8 bits :cite:`Dettmers.Lewis.Shleifer.ea.2022` quantiza ambos os momentos bloco a bloco para 2 bytes por parâmetro sem perder acurácia, enquanto o Adafactor :cite:`Shazeer.Stern.2018` omite o primeiro momento e fatora o segundo momento em somas de linhas e colunas.

<!--en:ed1ab25e-->
### Transferindo para a Memória do Host e o Disco

<!--en:11df9f73-->
A DRAM do host é uma ordem de grandeza maior e mais barata que a memória da GPU. O ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021` mantém os pesos mestres em fp32 e os momentos do Adam na memória do host e executa a atualização do otimizador na CPU, deixando apenas pesos e gradientes de 16 bits na GPU; o ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021` estende esse offloading para unidades NVMe.

<!--en:f5658cf5-->
### Escolhendo o Que Recomputar

<!--en:33201ec9-->
Armazenar apenas as entradas dos blocos (:numref:`subsec_mp-checkpointing`, :cite:`Chen.Xu.Zhang.ea.2016`) é um ponto em uma curva de contrapartida. O checkpointing binomial :cite:`Griewank.Walther.2008` minimiza a recomputação para um número fixo de estados armazenados em uma cadeia, e o Checkmate :cite:`Jain.Jain.Nrusimha.ea.2020` resolve grafos de computação gerais via programação linear inteira. Compiladores modernos também aplicam recomputação seletiva automaticamente (o particionador de corte mínimo do AOTAutograd no PyTorch) ou por meio de políticas explícitas (`jax.checkpoint_policies` no JAX).

<!--en:3062a30b-->
### Fragmentação e Pré-Alocação

<!--en:ef607908-->
Quando as formas dos tensores variam entre passos, o alocador com cache do PyTorch pode dividir a memória livre em fragmentos não contíguos (“reservada, mas não alocada”); configurar `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` permite que os segmentos cresçam no próprio local. No JAX, o alocador padrão pré-aloca 75% da memória da GPU na inicialização (`XLA_PYTHON_CLIENT_PREALLOCATE=false` desativa a pré-alocação e `XLA_PYTHON_CLIENT_ALLOCATOR=vmm` usa o gerenciamento de memória virtual do CUDA).

<!--en:afbbe1cd-->
## Comunicação e Escala

<!--en:850e4cd9-->
### Algoritmos Coletivos além do Anel

<!--en:7e0cc107-->
O allreduce em anel (:numref:`subsec_mg-ring`) minimiza o total de bytes movidos, mas leva $2(k-1)$ saltos sequenciais. Algoritmos em árvore escalam sua contagem de saltos como $\log_2 k$, e o NCCL combina duas árvores binárias complementares de modo que cada dispositivo seja uma folha em uma e um nó interno na outra. Quando $k$ é uma potência de dois, a divisão pela metade e duplicação recursiva atinge o volume de bytes do anel em $2\log_2 k$ passos :cite:`Thakur.Rabenseifner.Gropp.2005`.

<!--en:5f7128b4-->
### Servidores de Parâmetros e Atualizações Assíncronas

<!--en:20c318c1-->
Antes de as bibliotecas coletivas se tornarem padrão, o treinamento distribuído agregava gradientes em servidores de parâmetros :cite:`Dean.Corrado.Monga.ea.2012,Li.Andersen.Park.ea.2014`, admitindo atualizações assíncronas e SGD local :cite:`Stich.2019`. Como gradientes defasados alteram a dinâmica de otimização, o allreduce síncrono e o ZeRO (:cite:`Li.Zhao.Varma.ea.2020,Rajbhandari.Rasley.Ruwase.ea.2020`) são hoje o padrão para modelos densos, enquanto servidores de parâmetros permanecem comuns para enormes tabelas esparsas de recomendação (:numref:`chap_recsys`).

<!--en:8defd137-->
### Interfaces de Paralelismo e Além de Uma Máquina

<!--en:186506b2-->
O PyTorch expõe cada estratégia de paralelismo por meio de uma API componível (`DistributedDataParallel`, `fully_shard`, `torch.distributed.tensor.parallel`, `torch.distributed.pipelining`) sobre uma malha de dispositivos, ao passo que o JAX expressa todas elas de forma declarativa via posicionamentos de arrays em uma malha nomeada compilada com GSPMD / Shardy :cite:`Xu.Lee.Chen.ea.2021`. O paralelismo de tensores, de pipeline e de especialistas em múltiplos nós [(:numref:`chap_lm_parallelism`)]{.content-visible when-profile="staging"} :cite:`shoeybi2019megatron,Narayanan.Shoeybi.Casper.ea.2021,Lepikhin.Lee.Xu.ea.2021`, o treinamento em fp8 [(:numref:`sec_lm_low_precision`)]{.content-visible when-profile="staging"} :cite:`Micikevicius.Stosic.Burgess.ea.2022,Liu.Feng.Xue.ea.2024`, o agrupamento contínuo em lotes e a PagedAttention [(:numref:`chap_lm_serving`)]{.content-visible when-profile="staging"} :cite:`Yu.Jeong.Kim.ea.2022,Kwon.Li.Zhuang.ea.2023`, e a quantização de pesos [(:numref:`chap_lm_compression`)]{.content-visible when-profile="staging"} são [o tema da parte Modelos de Linguagem, atualmente em preparação]{.content-hidden when-profile="staging"}[desenvolvidos na parte Modelos de Linguagem]{.content-visible when-profile="staging"}.

<!--en:191246a0-->
[Discussões](https://d2l.discourse.group/t/36854)
