<!--en:b8374a83-->
# Hardware

<!--en:036ff085-->
A seção anterior caracterizou uma GPU por duas constantes — sua taxa aritmética de pico $P$ e sua largura de banda de memória $\beta$ — e mostrou que uma operação que realiza $I$ FLOPs por byte roda no máximo a $\min(P, I\beta)$. Na RTX 4090, $P = 165$ TFLOP/s para produtos de matrizes em bf16 e $\beta \approx 1$ TB/s: no tempo em que a placa lê um único byte da memória, ela pode executar 165 operações de ponto flutuante. De onde vêm esses dois números e por que mover um byte leva tanto mais tempo que um FLOP?

<!--en:8c1d525f-->
Considere gerar texto um token por vez com um GPT de 1B de parâmetros (:numref:`sec_kv-cache`). Em bf16, seus pesos ocupam 2 GB, e cada token gerado lê todos eles. A aritmética para um token ($2 \times 10^9$ FLOPs) leva 12 µs nos Tensor Cores, enquanto ler 2 GB de pesos aos 0.9 TB/s efetivamente alcançados leva 2.2 ms. Um único fluxo decodifica, portanto, no máximo ~450 tokens/s, deixando as unidades aritméticas ociosas mais de 99% do tempo.

<!--en:e523b495-->
Três fatos físicos explicam essa disparidade: os dados precisam cruzar fronteiras entre chips; os fios fora do chip escalam mais devagar que os transistores no chip; e mover um byte consome ordens de grandeza mais energia do que computar com ele. Juntos, eles explicam por que o ponto de crista $P/\beta$ está na casa das centenas e tem subido ao longo das gerações de hardware. Nosso exemplo prático é a estação de trabalho que executa os notebooks deste livro (quatro GPUs RTX 4090, final de 2026); :citet:`Hennessy.Patterson.2011` tratam a arquitetura de computadores em profundidade, e a :numref:`sec_hardware_buyers` discute a escolha de hardware.

<!--en:e4c07350-->
## A Hierarquia de Memória

<!--en:27b5060f-->
Cada byte que um programa acessa reside em uma hierarquia de memórias que trocam capacidade por velocidade (:numref:`fig_memory_hierarchy`). Registradores e caches SRAM no die armazenam ~0.1 GB e entregam dezenas de TB/s. A DRAM fora do die da GPU — *memória de alta largura de banda* (HBM) em placas de data center ou GDDR em placas de consumo — armazena de dezenas a centenas de GB a 1–8 TB/s. A DRAM do host armazena centenas de GB a ~0.5 TB/s por soquete de CPU, o armazenamento flash NVMe armazena terabytes a ~14 GB/s, e o armazenamento em rede fica ainda mais distante.

<!--en:c4043676-->
![A hierarquia de memória no final de 2026. Cada nível abaixo armazena ordens de grandeza mais bytes e entrega ordens de grandeza menos bytes por segundo.](../img/mdl-perf-memory-hierarchy.svg)

<!--en:2a80943d-->
### Largura de Banda e Latência

<!--en:46abf130-->
A :numref:`fig_bandwidth_ladder` ordena os caminhos de dados de um trabalho de treinamento ao longo de quase três ordens de grandeza, de 14 GB/s (NVMe) a 8 TB/s (HBM da NVIDIA B200). Uma única regra explica cada degrau: **a largura de banda é igual ao número de fios de dados multiplicado pela taxa de bits por fio**. A RTX 4090 acessa sua memória GDDR6X por 384 fios a 21 Gb/s cada (~1 TB/s), ao passo que seu slot PCIe 4.0 ×16 tem 16 vias por direção a 16 Gb/s cada (32 GB/s) — aproximadamente a mesma velocidade por fio, mas $24\times$ menos fios.

<!--en:7e21786d-->
A distância define a contagem de fios. Pilhas HBM ficam dentro do encapsulamento da GPU a milímetros do die, conectadas por milhares de fios curtos; trilhas na placa comportam centenas de fios, e slots ou cabos apenas algumas dezenas de vias. **Cada passo para longe do die reduz a contagem de fios, e com ela a largura de banda, em cerca de uma ordem de grandeza.** Uma B200 lê HBM a 8 TB/s, comunica-se com GPUs vizinhas via NVLink 5 a 0.9 TB/s (usando ~36 vias a 200 Gb/s cada) e comunica-se com o host via PCIe 5.0 a 64 GB/s.

<!--en:3450b9d9-->
![Largura de banda dos caminhos de dados usados por um trabalho de treinamento, final de 2026. Os enlaces contam uma direção. A memória e o enlace com o host de nossa máquina aparecem em laranja.](../img/mdl-perf-bandwidth-ladder.svg)

<!--en:48e46416-->
A largura de banda governa o fluxo em regime estacionário; a *latência* é o tempo até a chegada do primeiro byte (:numref:`fig_latency_ladder`, com microbenchmarks na RTX 4090 de :citet:`Luo.Fan.Li.ea.2024`). Uma operação eager despachada a partir do Python leva 10–100 µs de tempo de host (dos quais o lançamento do kernel em hardware leva 1–5 µs). Em 10 µs, a RTX 4090 pode transmitir 10 MB, razão pela qual operações pequenas são dominadas pela sobrecarga de despacho em vez de memória ou computação.

<!--en:55464b1b-->
![Latências em escala logarítmica. O item destacado é o tempo no host de uma operação de framework despachada a partir do Python, da qual o lançamento do kernel faz parte.](../img/mdl-perf-latency-ladder.svg)

<!--en:72a70315-->
A latência e a largura de banda interagem por meio do *padrão de acesso*. A DRAM atinge sua largura de banda nominal apenas em endereços sequenciais. Vamos coletar um vetor fp32 de 1 GiB `x[idx]` uma vez com `idx` igual à permutação identidade e outra vez com uma permutação aleatória. A memória da GPU transfere dados em *setores* de 32 bytes, de modo que cada leitura aleatória de 4 bytes busca um setor inteiro de 32 bytes enquanto os vetores de índices e de saída continuam sendo lidos sequencialmente (~$3\times$ mais bytes movidos no total).

<!--en:9e6597e0-->
A coleta identidade transmite a ~0.9 TB/s, ao passo que a coleta aleatória leva ~37 ms ($8\text{--}11\times$ mais lenta) e atinge apenas um terço da largura de banda de pico mesmo quando creditada com um setor inteiro de 32 bytes por leitura. Além dos setores de 32 bytes, a DRAM serve dados a partir de *linhas* abertas de alguns kilobytes; endereços consecutivos compartilham uma linha aberta, enquanto endereços aleatórios pagam repetidamente a latência de abrir uma nova linha (e sofrem faltas nos caches de tradução de endereços).

<!--en:3d6edfdb-->
Produtos de matrizes densas e consultas de embeddings (que leem linhas contíguas de milhares de bytes por token) transmitem dados de forma eficiente. Em contrapartida, acessos aleatórios de granularidade fina (matrizes esparsas, travessias de grafos, tabelas hash) rodam a uma fração de $\beta$. De modo mais geral, transferir um bloco contíguo de $n$ bytes com latência inicial $\alpha$ leva $t(n) = \alpha + n/\beta$ e atinge metade da largura de banda de pico em $n_{1/2} = \alpha\beta$ :cite:`Hockney.1994`. Para uma unidade NVMe ($\alpha \approx 50\text{--}100$ µs, $\beta = 14$ GB/s), $n_{1/2} \approx 1$ MB, motivo pelo qual conjuntos de dados em disco são embaralhados em fragmentos na escala de megabytes em vez de exemplos individuais.

<!--en:bb94955d-->
## Computação e Largura de Banda de Memória

<!--en:da2b5f00-->
### Área e Perímetro

<!--en:8aba480d-->
As unidades aritméticas preenchem o interior de um die de silício (escalando com a área, $O(n^2)$), ao passo que os terminais de E/S ficam ao longo do perímetro, ou *linha costeira* (shoreline) (escalando com o comprimento da borda, $O(n)$, :numref:`fig_shoreline`). Reduzir o tamanho dos transistores tem o mesmo efeito: a densidade lógica quadruplica quando o tamanho característico cai pela metade, enquanto o espaçamento das microesferas de solda na borda do die encolhe muito mais devagar.

<!--en:8e1beade-->
![Computação é área, E/S é perímetro. Dobrar o lado de um die quadruplica sua computação, mas apenas dobra o espaço para E/S.](../img/mdl-perf-shoreline.svg)

<!--en:930c1ef2-->
Os arquitetos mitigam o gargalo de perímetro de duas maneiras:

<!--en:47d2f167-->
1. **HBM sobre um interpositor de silício:** empilhar dies de DRAM verticalmente ao lado do die da GPU substitui algumas centenas de trilhas na placa por milhares de fios curtos e densos no interpositor (dando a uma B200 8 TB/s contra ~0.5 TB/s de um soquete de CPU).

<!--en:eca8a252-->
2. **Encapsulamentos com múltiplos dies:** como a litografia limita a área de um único die ao *limite de retícula* (~$858\,\textrm{mm}^2$), aceleradores de ponta como a B200 unem dois dies no limite de retícula em um mesmo encapsulamento, dobrando o perímetro para acomodar oito pilhas HBM.

<!--en:4fadae63-->
### Tendências entre Gerações

<!--en:5a052362-->
Ao longo das gerações de data center da NVIDIA, da V100 (2017), passando pela A100 e pela H100, até a B200 (2024), os FLOP/s densos de 16 bits cresceram ~$2.6\times$ por geração, a largura de banda de memória ~$2.0\times$ e a capacidade ~$1.8\times$ :cite:`Gholami.Yao.Kim.ea.2024`. Consequentemente, o ponto de crista dobrou de 139 FLOP/byte na V100 para 295 na H100 (281 na B200): uma operação com intensidade de 200 FLOP/byte era limitada por computação em uma V100, mas é limitada por largura de banda em uma H100 ou B200.

<!--en:56e34a57-->
### Energia por Operação

<!--en:8a2d8354-->
A potência impõe um segundo teto rígido à largura de banda. Em um processo CMOS de 45 nm (:numref:`fig_energy_ladder`, :citet:`Horowitz.2014`), uma multiplicação fp32 custa 3.7 pJ e uma soma inteira de 8 bits custa 0.03 pJ, ao passo que ler 64 bits da DRAM fora do chip custa 1.3–2.6 nJ — aproximadamente a energia de **500 multiplicações fp32**. Leituras em SRAM no chip ficam no meio-termo (10–100 pJ conforme a distância). Embora nós de fabricação modernos reduzam todos os valores absolutos, a hierarquia permanece inalterada: mover dados custa muito mais energia do que computar sobre eles. A fusão de kernels, os formatos numéricos mais estreitos e a recomputação de ativações economizam potência exatamente pela mesma razão física pela qual economizam tempo.

<!--en:f095d206-->
![Energia por operação em um processo de 45 nm. Uma leitura de 64 bits na DRAM custa quase tanto quanto 500 multiplicações em fp32.](../img/mdl-perf-energy-ladder.svg)

<!--en:cbaa3d48-->
## A GPU

<!--en:7a32f066-->
### Multiprocessadores de Streaming

<!--en:a146d685-->
Uma GPU dedica a área de seu die a milhares de unidades aritméticas organizadas em *multiprocessadores de streaming* (SMs; 128 na RTX 4090). Cada SM executa threads em grupos sincronizados de 32 chamados *warps*. Em vez de depender de caches enormes para ocultar a latência da DRAM, um SM alterna entre warps a cada ciclo para que outros warps computem enquanto os warps bloqueados aguardam a memória.

<!--en:3d5148b0-->
Pela lei de Little :cite:`Little.1961`, manter cheio um canal de memória com largura de banda $\beta = 1.0$ TB/s sob uma latência de 250 ns exige $1.0\,\textrm{TB/s} \times 250\,\textrm{ns} \approx 250$ KB em trânsito o tempo todo (~2 KB por SM, ou 16 warps por SM aguardando cada um uma leitura de 4 bytes por thread). Kernels que expõem paralelismo insuficiente para manter 250 KB em trânsito tornam-se limitados por latência em vez de limitados por largura de banda.

<!--en:055566b3-->
### Tensor Cores e Formatos Numéricos

<!--en:ae6bb8ee-->
Os *Tensor Cores* multiplicam e acumulam pequenos blocos matriciais em uma única instrução, amortizando a busca e a decodificação da instrução ao longo de um bloco inteiro, de modo muito semelhante ao array sistólico de uma TPU :cite:`Kung.1988,Jouppi.Young.Patil.ea.2017`. Em uma H100, os Tensor Cores em bf16 entregam 989 TFLOP/s contra 67 TFLOP/s para fp32 escalar ($15\times$); na placa de consumo RTX 4090, a razão é $2\times$.

<!--en:9ac905a3-->
Podemos deduzir a vazão de pico da RTX 4090 diretamente de sua especificação: 128 SMs $\times$ 128 unidades fp32 $= 16{,}384$ unidades, cada uma executando uma multiplicação-acumulação fundida (2 FLOPs) por ciclo no clock boost de 2.52 GHz:

<!--en:2e904c80-->
Seus Tensor Cores executam tf32 nos mesmos 82.6 TFLOP/s, bf16 (com acumulação em fp32) a $2\times = 165.2$ TFLOP/s e fp8 nominalmente a $4\times = 330.4$ TFLOP/s. Medimos as taxas de tf32 e bf16 neste capítulo; a taxa de fp8 é um valor nominal que nenhum trecho do nosso código exercita.

<!--en:a4e9d5bf-->
![Formatos de ponto flutuante desenhados bit a bit. fp32, tf32 e bf16 compartilham um expoente de 8 bits e, portanto, a mesma faixa dinâmica. O tf32 é um modo de computação dos Tensor Cores cujos valores são armazenados em 32 bits; cada passo adicional abaixo reduz pela metade os bytes por valor.](../img/mdl-perf-float-formats.svg)

<!--en:4632738e-->
Como ilustra a :numref:`fig_float_formats`, estreitar o formato produz dois efeitos no roofline:

<!--en:4684f3ff-->
1. **Reduzir a largura pela metade reduz pela metade os bytes movidos** (acelerando kernels limitados por largura de banda em até $2\times$ e cortando pela metade o armazenamento de pesos), exceto no tf32, que computa sobre valores de 19 bits (mantissa de 10 bits) dentro dos Tensor Cores, mas ainda armazena números de ponto flutuante de 32 bits na memória.

<!--en:710b060c-->
2. **Reduzir a largura pela metade geralmente dobra o teto de computação $P$ dos Tensor Cores.**

<!--en:227b7338-->
Formatos de 8 bits ou menos exigem fatores de escala explícitos. O fp8 usa E4M3 para ativações e pesos na passagem direta e E5M2 para gradientes com escalas por tensor ou por bloco :cite:`Micikevicius.Stosic.Burgess.ea.2022`. Em 4 bits (fp4 / E2M1, codificando apenas 15 valores de $-6$ a $6$), o escalonamento por tensor falha diante de valores discrepantes, de modo que o hardware aplica *microescala* — uma escala compartilhada por bloco de 16 (NVFP4) ou 32 (OCP MX) elementos :cite:`Rouhani.Zhao.More.ea.2023`.

<!--en:6cb67747-->
### Especificações de Aceleradores

<!--en:d14e0128-->
A :numref:`tab_gpu_specs` compara duas GPUs de data center e duas placas de consumo.

<!--en:03b7cff0-->
:Quatro GPUs amplamente implantadas. Vazão densa nos Tensor Cores com acumulação em fp32 no clock boost, em TFLOP/s (TF). Os valores de fp8 e fp4 das duas placas de consumo são nominais: fp8 é o dobro da taxa de bf16, e o valor de fp4 da RTX 5090 segue o número divulgado pelo fabricante, não uma medição. Os enlaces contam uma direção.

<!--en:e2ddb403-->
| | H100 SXM | B200 | RTX 4090 (nossa) | RTX 5090 |

<!--en:5048ecd2-->
| memória $C$ | 80 GB HBM3 | 180 GB HBM3e | 24 GB GDDR6X | 32 GB GDDR7 |

<!--en:cc557107-->
| largura de banda de memória $\beta$ | 3.35 TB/s | 8 TB/s | 1.0 TB/s | 1.8 TB/s |

<!--en:1551fc5e-->
| bf16 | 989 TF | 2250 TF | 165 TF | 210 TF |

<!--en:943efba4-->
| fp8 | 1979 TF | 4500 TF | 330 TF | 419 TF |

<!--en:a2858d50-->
| fp4 | — | 9000 TF | — | 1676 TF |

<!--en:b34b5278-->
| ponto de crista (bf16) | 295 FLOP/B | 281 FLOP/B | 164 FLOP/B | 117 FLOP/B |

<!--en:a65c09fa-->
| enlace para outras GPUs | NVLink 4, 450 GB/s | NVLink 5, 900 GB/s | PCIe 4.0 ×16 via host, $\le 32$ GB/s | PCIe 5.0 ×16 via host, $\le 64$ GB/s |

<!--en:4d30628a-->
| potência | 700 W | 1000 W | 450 W | 575 W |

<!--en:9c5cd8ef-->
## Caminhos de Dados fora da GPU

<!--en:f4e34623-->
### O Host

<!--en:766b1cca-->
Enquanto a GPU realiza a aritmética, a CPU do host ainda executa três tarefas que podem se tornar gargalos no treinamento: despachar kernels ($h$ por chamada), executar o pipeline de carregamento e pré-processamento de dados, e intermediar transferências do host para o dispositivo via PCIe.

<!--en:8d1e251e-->
O *motor de cópia* DMA da GPU só consegue transferir dados via PCIe concorrentemente com a computação dos SMs a partir de memória do host fixada em página (*pinned*). Transferências a partir de memória *paginável* comum precisam primeiro ser copiadas pela CPU para um buffer interno intermediário em memória fixada. Vamos comparar as taxas de transferência paginável e fixada para um array de 256 MiB.

<!--en:d65690a3-->
A transferência em memória fixada atinge ~23 GB/s — cerca de três quartos do teto teórico de 32 GB/s do PCIe 4.0 ×16, e $40\times$ mais lenta que a memória da GPU — enquanto a transferência paginável é mais lenta devido à cópia extra na memória do host. Conjuntos de dados que cabem na memória da GPU devem permanecer no dispositivo; minilotes transmitidos a partir do host devem usar memória fixada no host sobreposta à computação.

<!--en:db32fa18-->
Um `DataLoader` com `pin_memory=True` prepara seus minilotes em memória fixada.

<!--en:b46f1c32-->
Os arrays posicionados com o tipo de memória `'pinned_host'` residem em memória fixada.

<!--en:22a7fd3a-->
### Enlaces entre GPUs

<!--en:369927ea-->
GPUs de data center comunicam-se por malhas NVLink dedicadas (450 GB/s por direção na H100, 900 GB/s na B200). Placas de consumo RTX 4090 não dispõem nem de NVLink nem de acesso ponto a ponto (P2P) via PCIe: como mostra a :numref:`fig_pcie_topology`, cada byte trocado entre GPUs em nossa estação de trabalho com quatro GPUs precisa subir por um enlace PCIe 4.0, atravessar a DRAM do host e descer por outro, limitando as transferências entre GPUs à taxa de cópia fixada de ~23 GB/s ($40\times$ mais lenta que o NVLink 5).

<!--en:6391251c-->
![Nossa máquina, conforme reportado por `nvidia-smi topo`: quatro RTX 4090 em pares atrás de duas pontes PCIe do host, sem acesso ponto a ponto nem NVLink. O caminho destacado é a rota de cada byte de uma GPU para outra.](../img/mdl-perf-pcie-topology.svg)

<!--en:878b1873-->
Para nosso GPT de 1B de parâmetros ($S = 4$ GB de gradientes em fp32), mover os gradientes uma única vez a 23 GB/s leva pelo menos 0.17 s em nossa estação de trabalho contra < 5 ms via NVLink 5 — mais da metade do tempo de computação de 0.3 s de um passo de 8192 tokens na vazão de pico em bf16.

<!--en:9c20bb79-->
## Cargas de Trabalho no Roofline

<!--en:9eaa867a-->
A inferência em modelos de linguagem abrange dois regimes (:numref:`subsec_kv-cache-prefill-decode`). O *prefill* processa um prompt de $n$ tokens em paralelo, alcançando intensidade $I \approx n$ (até a largura da camada) e operando no teto de computação. A *decodificação* gera um token por passo, lendo todos os $2N$ bytes de pesos em bf16 mais o cache KV para uma intensidade de $I \approx 1$ FLOP/byte.

<!--en:cda2d309-->
### Decodificação em Fluxo Único e em Lote

<!--en:a6d22476-->
Como a decodificação em fluxo único é limitada por largura de banda, sua taxa de tokens é limitada por

<!--en:c819778b-->
Quando os pesos de um modelo preenchem a capacidade de memória $C$ de uma placa, a taxa máxima de decodificação em fluxo único é o inverso do *tempo de varredura da memória* $C/\beta$: o tempo necessário para ler uma vez cada byte da DRAM da GPU. Nas quatro GPUs da :numref:`tab_gpu_specs`, a capacidade e a largura de banda variam em $7\text{--}8\times$, mas $C/\beta$ permanece próximo de **20 ms** (24 ms na H100 e na RTX 4090, 22.5 ms na B200, 18 ms na RTX 5090). Qualquer modelo denso que preencha sua GPU decodifica, portanto, um único fluxo a cerca de 40–55 tokens/s, seja em uma placa de consumo, seja em uma GPU de ponta para data center. Esse limite supõe que cada token leia todos os pesos. Um modelo de mistura de especialistas (:numref:`sec_moe`) lê apenas os especialistas que seu roteador seleciona para um token, decodificando assim mais rápido do que $C/\beta$ sugere.

<!--en:7695a731-->
Agrupar em lote $B$ sequências concorrentes amortiza a leitura dos pesos entre $B$ tokens, elevando a intensidade sobre os pesos para $I \approx B$ FLOP/byte até que $B$ atinja o ponto de crista (conforme medido na :numref:`subsec_perf-roofline-test`), embora cada sequência ainda leia seu próprio cache KV (:numref:`subsec_kv-cache-batching`).

<!--en:0d18d98a-->
### Regras Práticas

<!--en:6ddc5a12-->
A :numref:`tab_rules_of_thumb` resume as principais constantes de hardware usadas no restante deste capítulo.

<!--en:a97066dd-->
:Regras práticas: ordens de grandeza características nas GPUs amplamente implantadas da :numref:`tab_gpu_specs` (os aceleradores mais novos de data center superam os extremos superiores), seus valores em nossa máquina (quatro RTX 4090 sem acesso ponto a ponto) e por que cada uma importa.

<!--en:4c142f60-->
| grandeza | ordem de grandeza típica | nossa máquina | por que importa |

<!--en:4194e0ec-->
| tempo no host por chamada, $h$ | 10 µs a 0.1 ms | 13–100 µs (:numref:`sec_perf_model`) | operações pequenas não conseguem manter a GPU ocupada |

<!--en:b7ce8508-->
| taxa de pico em bf16, $P$ | 0.17–2.3 PFLOP/s | 165 TFLOP/s | limite de velocidade de grandes produtos de matrizes |

<!--en:6548fdf7-->
| largura de banda de memória da GPU, $\beta$ | 1–8 TB/s | ~0.9 TB/s (1.0 nominal) | limite de velocidade de operações elemento a elemento e decodificação |

<!--en:9b4c845f-->
| ponto de crista, $P/\beta$ | 120–300 FLOP/byte | 164 FLOP/byte | abaixo dele, a largura de banda de memória define o tempo |

<!--en:6f1cf57e-->
| tempo de varredura, $C/\beta$ | ~20 ms | 24 ms | o maior modelo denso que cabe decodifica 1 fluxo a ~40–55 tok/s |

<!--en:e5f16b92-->
| host para dispositivo, fixada | 32–64 GB/s (PCIe 4/5) | ~23 GB/s | mantenha os dados de treinamento no dispositivo ou em memória fixada |

<!--en:98d11524-->
| GPU para GPU | 450–900 GB/s (NVLink) | $\le 23$ GB/s via host (:numref:`sec_multi_gpu`) | define o tempo de cada troca de gradientes |

<!--en:f1c3dc0f-->
| bytes por parâmetro (Adam) | 16 (fp32), 18 (mista) | 16–18 | determina qual tamanho de modelo cabe (:numref:`sec_memory_precision`) |

<!--en:a653e3ca-->
| bytes por token, decodificação | $2N$ + cache KV (bf16) | | tokens/s $\lesssim \beta / \textrm{bytes per token}$ |

<!--en:30ac03ff-->
## Resumo

<!--en:b1f04222-->
A largura de banda é a contagem de fios multiplicada pela taxa por fio. Como os fios saem de um die ao longo de seu perímetro enquanto as unidades aritméticas preenchem sua área — e como mover dados fora do chip custa centenas de vezes mais energia que a aritmética —, o ponto de crista $P/\beta$ situa-se na casa das centenas de FLOP/byte e tem subido ao longo das gerações de hardware. A memória transfere setores de 32 bytes a partir de linhas abertas de DRAM, de modo que leituras aleatórias de granularidade fina atingem apenas uma fração de $\beta$, e saturar $\beta$ requer $\beta \times \textrm{latency}$ bytes em trânsito entre warps. Formatos numéricos mais estreitos reduzem pela metade o tráfego de memória e geralmente dobram $P$. Por fim, a decodificação em fluxo único é limitada por $\beta / (2N + \textrm{KV bytes})$ e, como o tempo de varredura da memória $C/\beta$ é de ~20 ms nas GPUs modernas, o maior modelo denso que cabe em qualquer placa decodifica um único fluxo a ~40–55 tokens/s.

<!--en:2294243a-->
## Exercícios

<!--en:2c201d4b-->
1. [code] **Latência e largura de banda medidas.** ● O modelo de transferência em blocos $t(n) = \alpha + n/\beta$ com $n_{1/2} = \alpha\beta$ (:numref:`subsec_hw-bytes`) descreve uma única chamada síncrona.
    1. Preveja $n_{1/2}$ para a multiplicação elemento a elemento `x * 1.5` da :numref:`subsec_perf-regimes`, tomando $\alpha = h$ e $\beta$ a partir de suas medições na :numref:`sec_perf_model`.
    1. Meça o tempo de `x * 1.5` para tamanhos de tensor de 1 MB a 2 GB, trace o gráfico da largura de banda alcançada em função do tamanho em eixos log–log e relacione as transições de regime à :numref:`fig_latency_ladder` e à capacidade do cache L2 no die na :numref:`fig_memory_hierarchy`.
    1. Repita a medição de transferência do host para o dispositivo da :numref:`subsec_hw-cpu` para transferências de 4 KB a 256 MB e ajuste $\alpha$ e a largura de banda assintótica.

<!--en:a983328c-->
2. **Fios e taxas.** A :numref:`subsec_hw-bytes` escreve a largura de banda como o número de fios multiplicado pela taxa por fio.
    1. Um módulo DIMM DDR5-6400 tem 64 fios de dados a 6.4 Gb/s cada. Uma pilha HBM3e tem 1024 fios de dados, e uma B200 traz oito pilhas. Calcule a largura de banda de um DIMM, o número de DIMMs necessário para um soquete de CPU de 0.5 TB/s e a taxa de dados por fio implícita pelos 8 TB/s da B200 na :numref:`tab_gpu_specs`. Qual fator explica a diferença entre o soquete de CPU e a B200?
    1. Cada um dos dois dies de uma B200 fica ao lado de quatro das oito pilhas HBM. Se os SMs em cada die leem ambas as metades da memória com igual frequência a uma taxa combinada de 8 TB/s, que largura de banda a ponte no encapsulamento deve sustentar em cada direção?

<!--en:5079d506-->
3. **Pipeline de entrada subalimentado.** Suponha que a computação na GPU de um trabalho de treinamento consiga processar 2 GB/s de imagens decodificadas. Cada trabalhador de CPU executa dois estágios sequenciais: ler JPEGs comprimidos do NVMe a 1 GB/s (comprimidos) e decodificá-los em um núcleo de CPU a 0.3 GB/s (saída decodificada, uma expansão de tamanho de $8\times$). O laço de treinamento copia então cada lote decodificado de forma síncrona da memória paginável do host para a GPU a 12 GB/s antes de computar.
    1. A que taxa (em bytes decodificados/s) um trabalhador entrega lotes e qual estágio é o gargalo?
    1. Quantos processos trabalhadores em paralelo são necessários para manter a GPU alimentada?
    1. Em que fração a cópia síncrona paginável alonga cada passo e como a troca para cópias assíncronas em memória fixada a 24 GB/s altera esse resultado?

<!--en:22ca7d18-->
4. **Ponto de crista de um enlace.** O ponto de crista $P/\beta$ aplica-se a qualquer caminho de dados com largura de banda $\beta$, contando os FLOPs que um dispositivo consegue executar enquanto um byte atravessa o caminho.
    1. Calcule $P/\beta$ em bf16 para uma RTX 4090 em relação à sua própria DRAM e ao caminho GPU a GPU de 23 GB/s intermediado pelo host, e para uma B200 em relação à sua HBM e a uma direção do NVLink 5 (900 GB/s).
    1. No treinamento com paralelismo de dados (:numref:`sec_multi_gpu`), cada GPU mantém um modelo com $N$ parâmetros, processa $T$ tokens por passo a ~$6N$ FLOPs por token e soma os gradientes em bf16 por meio de um allreduce que envia ~$4N$ bytes por GPU. Sem sobreposição, mostre que a comunicação não leva mais tempo que a computação se e somente se $T$ exceder um limiar proporcional ao ponto de crista do enlace, independentemente de $N$.
    1. Avalie esse limiar de tokens para o NVLink 5, para a taxa de cópia em memória fixada de 23 GB/s e para os 2.4 GB/s alcançados por padrão pelo NCCL intermediado pelo host em nossa estação de trabalho (:numref:`sec_multi_gpu_concise`).

<!--en:de47107f-->
5. **Decodificação limitada por lançamento.** Na decodificação eager em fluxo único, a CPU lança cada kernel de cada bloco enquanto a GPU lê os pesos do bloco. Suponha que cada um dos $L$ blocos de largura $d$ contenha $12d^2$ pesos em bf16 e lance $K = 12$ kernels por token a $h = 8$ µs de tempo de host por kernel.
    1. Mostre que o fato de o gargalo ser o tempo de lançamento no host ou o tempo de leitura dos pesos independe de $L$, e encontre a largura de cruzamento $d^*$ na RTX 4090 e na B200.
    1. Avalie ambos os limites para o GPT-2 Small ($d = 768$, $L = 12$) na RTX 4090. Qual limite prevalece?
    1. O que o deslocamento de $d^*$ da RTX 4090 para a B200 implica quanto à importância da captura e reprodução com grafos CUDA (:numref:`sec_compilation`) em GPUs mais rápidas?

<!--en:da2d37bc-->
6. [code] **Coleta embaralhada por blocos.** ● Repita o benchmark de coleta da :numref:`subsec_hw-bytes`, mas permute blocos contíguos de $k$ elementos para $k \in \{1, 2, 4, \ldots, 1024\}$ em vez de elementos individuais. Trace o gráfico da largura de banda alcançada em função do tamanho do bloco em bytes e compare o tamanho de transição com o tamanho de setor de 32 bytes e com a escala de kilobytes de uma linha de DRAM.

<!--en:eed363c8-->
7. **Ocultação de latência.** ● Aplique a lei de Little (:numref:`subsec_hw-gpu`) à ocultação de latência de memória:
    1. Calcule os bytes em trânsito necessários para saturar os 8 TB/s da HBM da B200 sob latência de 250 ns e compare com os 250 KB da RTX 4090. O que o crescimento entre gerações de ~$2\times$ na largura de banda com latência de DRAM quase constante implica para o paralelismo que os kernels precisam expor?
    1. No encadeamento de ponteiros, o endereço de cada leitura depende da leitura anterior, permitindo apenas uma requisição em trânsito por cadeia. Em uma CPU com latência DDR5 de 90 ns e linhas de cache de 64 bytes, calcule a largura de banda de uma única cadeia e o número de cadeias independentes necessário para saturar um soquete de 0.5 TB/s.

<!--en:8886704a-->
[Discussões](https://d2l.discourse.group/t/36788)

<!--en:4eea747b-->
Anatomia do Hardware: CPUs, GPUs, Tensor Cores e Hierarquia de Memória<br>**hierarquia de memória · contagem de fios e perímetro · acesso por setores · SMs e Tensor Cores · PCIe e NVLink · tempo de varredura na decodificação**

<!--en:9faf768d-->
::: {.slide title="Por Que uma GPU de 165 TFLOP/s Decodifica Só 450 Tokens/s"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:e9ec4f16-->
- **Tempo aritmético ($12\,\mu\text{s}$):** executar $2N = 2 \times 10^9\text{ FLOPs}$ por token em um GPT de 1B leva $12\,\mu\text{s}$ a $165\text{ TFLOP/s}$.

<!--en:8349ac13-->
- **Tempo de transferência de memória ($2.2\text{ ms}$):** transmitir todos os $2\text{ GB}$ de pesos `bf16` da GDDR6X a $0.9\text{ TB/s}$ leva $2.2\text{ ms}$ — quase **$200\times$ mais tempo**.

<!--en:646fa542-->
- **Teto de vazão ($\sim 450\text{ tok/s}$):** a decodificação em fluxo único deixa os Tensor Cores ociosos mais de $99\%$ do tempo.

<!--en:ceff8f2d-->
::: {.slide title="A Hierarquia de Memória: Trocando Capacidade por Largura de Banda"}

<!--en:9a868bb7-->
[Hierarquia de Memória]{.kicker}

<!--en:ac361101-->
- **Registradores e SRAM no die ($L_1$/compartilhada, $L_2$):** armazenam $\sim 0.1\text{ GB}$ a milímetros das ALUs e entregam dezenas de $\text{TB/s}$.

<!--en:7c70234a-->
- **DRAM da GPU fora do die (GDDR6X / HBM3e) e além:** a capacidade cresce em ordens de grandeza ($24\text{--}180\text{ GB}$ de DRAM $\to$ centenas de $\text{GB}$ de RAM no host $\to$ $\text{TB}$ em NVMe), enquanto a largura de banda cai em ordens de grandeza a cada fronteira.

<!--en:8acc2b43-->
::: {.slide title="Largura de Banda É Contagem de Fios Vezes Taxa por Fio"}

<!--en:4b6b3fdf-->
[Largura de Banda Física]{.kicker}

<!--en:2597bfe4-->
- **A lei dos fios:** $\text{BW} = N_{\text{wires}} \times r_{\text{wire}}$ (número de fios de dados vezes a taxa de bits por fio).

<!--en:64fb383f-->
- **GDDR6X da RTX 4090 vs. PCIe 4.0 $\times 16$:** a memória usa $384\text{ wires} \times 21\text{ Gb/s} \approx 1.0\text{ TB/s}$; o PCIe usa $16\text{ lanes} \times 16\text{ Gb/s} = 32\text{ GB/s}$ por direção — velocidade semelhante por fio, mas **$24\times$ menos fios**.

<!--en:7b5ca0d2-->
- **A distância define a contagem de fios:** cada passo para longe do die de silício (interpositor HBM $\to$ trilhas na placa $\to$ slot/cabos PCIe) reduz a densidade de fios e a largura de banda em cerca de $10\times$.

<!--en:1db0205f-->
::: {.slide title="A Escada de Latência: De Ciclos de Registrador ao Python"}

<!--en:e0e9d590-->
[Latência de Acesso]{.kicker}

<!--en:669a3c23-->
- **Largura de banda vs. latência:** a largura de banda governa o fluxo estacionário; a latência $\alpha$ é o atraso até a chegada do primeiro byte.

<!--en:e33038c7-->
- **No chip vs. fora do chip:** leituras em registradores/SRAM levam nanossegundos ($10\text{--}30\text{ ns}$); a DRAM fora do chip da GPU leva $\sim 250\text{ ns}$.

<!--en:211bd83a-->
- **Despacho do Python ($10\text{--}100\,\mu\text{s}$):** lançar uma operação eager a partir do Python leva $40\text{--}400\times$ mais tempo que uma leitura na DRAM — tempo suficiente para a RTX 4090 transmitir $10\text{ MB}$ de dados.

<!--en:1236efd3-->
::: {.slide title="Fluxo Sequencial vs. Leituras Aleatórias de Setores de 32 Bytes"}

<!--en:861ebe13-->
[Padrões de Acesso]{.kicker}

<!--en:5fbe5e09-->
A DRAM da GPU atinge sua largura de banda nominal $\beta$ apenas em endereços sequenciais e coalescidos. Abaixo, coletamos um array `float32` de $1\text{ GiB}$ `x[idx]` usando uma permutação identidade versus uma permutação aleatória:

<!--en:12e94181-->
**Por que coletas aleatórias perdem $8\text{--}10\times$ em velocidade:** transações de memória buscam **setores de 32 bytes** (desperdiçando $28$ de $32\text{ B}$ por leitura aleatória de 4 bytes), e endereços aleatórios erram repetidamente **linhas abertas de DRAM na escala de kilobytes** e caches de tradução de endereços.

<!--en:3253bb5b-->
::: {.slide title="Transferências em Bloco e Tamanho de Meia Largura de Banda n_1/2"}

<!--en:a9e4506f-->
[Modelo de Transferência de Hockney]{.kicker}

<!--en:4d6b3c77-->
- **Tamanho de meio desempenho ($n_{1/2} = \alpha\beta$):** o tamanho de carga em que o tempo de transferência $n/\beta$ iguala a latência inicial $\alpha$, atingindo $\frac{1}{2}\beta$.

<!--en:4d490071-->
- **Embaralhamento em disco NVMe ($\alpha \approx 70\,\mu\text{s}$, $\beta = 14\text{ GB/s}$):** $n_{1/2} \approx \mathbf{1\text{ MB}}$; leituras aleatórias de $4\text{ KB}$ desperdiçam $>99\%$ da largura de banda da unidade, de modo que conjuntos de dados devem ser armazenados em fragmentos de megabytes.

<!--en:2ca8ab27-->
::: {.slide title="O Gargalo de Perímetro: Computação É Área, E/S É Borda"}

<!--en:88086dce-->
[Geometria do Silício]{.kicker}

<!--en:b226c581-->
- **Escalamento de área vs. perímetro:** transistores lógicos preenchem o interior do die ($O(L^2)$), ao passo que terminais de E/S fora do chip alinham-se pelo perímetro do die ($O(L)$).

<!--en:92b35be2-->
- **HBM sobre interpositor de silício:** empilhar dies de DRAM verticalmente ao lado da GPU sobre milhares de fios micrométricos no interpositor entrega $8\text{ TB/s}$ em uma B200 (vs. $\sim 0.5\text{ TB/s}$ para canais DDR5 de CPU).

<!--en:627a28cc-->
- **Encapsulamentos com múltiplos dies:** unir dois dies no limite de retícula ($\sim 858\text{ mm}^2$ cada) dobra o perímetro para acomodar oito pilhas HBM.

<!--en:50e9371a-->
::: {.slide title="Escalamento entre Gerações: Computação Supera a Largura de Banda"}

<!--en:da7e4482-->
[Tendências de Hardware]{.kicker}

<!--en:afe26494-->
- **Escalamento desproporcional (2017–2024):** ao longo de V100 $\to$ A100 $\to$ H100 $\to$ B200, o pico $P$ de 16 bits dos Tensor Cores cresceu $18\times$, enquanto a largura de banda HBM $\beta$ cresceu $8.9\times$.

<!--en:770f9622-->
- **Ponto de crista duplicado ($I^* = P/\beta$):** a intensidade mínima para saturar a computação subiu de $139\text{ FLOP/B}$ (V100) para $281\text{--}295\text{ FLOP/B}$ (B200/H100).

<!--en:7ade6fe2-->
- **Consequência para sistemas:** uma operação em $I = 200\text{ FLOP/B}$ que era limitada por computação na V100 passa a ser **limitada por largura de banda** na H100 e na B200.

<!--en:575c0de0-->
::: {.slide title="O Custo Energético de Mover Bytes vs. Aritmética"}

<!--en:b01d7338-->
[Potência e Energia]{.kicker}

<!--en:1149fd5a-->
- **A memória fora do chip domina a potência:** em CMOS de $45\text{ nm}$ (Horowitz, 2014), uma multiplicação `fp32` custa $3.7\text{ pJ}$, ao passo que ler $64\text{ bits}$ da DRAM fora do chip custa $1.3\text{--}2.6\text{ nJ}$ — cerca de **500 multiplicações `fp32`**.

<!--en:12144c91-->
- **A SRAM no chip é $20\text{--}100\times$ mais econômica** ($10\text{--}100\text{ pJ}$).

<!--en:344e9dd4-->
- **A potência limita a largura de banda:** toda técnica que economiza tráfego de memória (fusão de operadores, formatos mais estreitos, blocagem no chip) economiza watts exatamente pela mesma razão física pela qual economiza milissegundos.

<!--en:b2e6fbc2-->
::: {.slide title="Multiprocessadores de Streaming e Ocultação de Latência"}

<!--en:58dec86e-->
[Modelo de Execução da GPU]{.kicker}

<!--en:afaf00b8-->
- **Troca de warps sem sobrecarga:** cada um dos $128$ SMs executa threads em **warps** de 32 threads, alternando warps residentes a cada ciclo sempre que um trava aguardando uma leitura de $250\text{ ns}$ na DRAM.

<!--en:36818245-->
- **Piso de ocupação da lei de Little:** sustentar $1.0\text{ TB/s}$ exige $\ge 250\text{ KB}$ em trânsito ($\sim 16$ warps ativos/SM emitindo leituras de 4 bytes); grades minúsculas não conseguem ocultar a latência da DRAM.

<!--en:6096c028-->
::: {.slide title="Deduzindo o Pico de FLOP/s por SMs, Clock e Tensor Cores"}

<!--en:f9421e0b-->
[Tensor Cores]{.kicker}

<!--en:2697ce8b-->
- **Multiplicadores sistólicos de blocos:** os Tensor Cores amortizam a busca de instruções e o acesso a registradores sobre blocos matriciais em uma única instrução com acumulação em `fp32`.

<!--en:3b6e2834-->
- **Escalamento de vazão por precisão:** `tf32` atinge $82.6\text{ TFLOP/s}$ ($1\times$), `bf16`/`fp16` dobra para $165.2\text{ TFLOP/s}$ ($2\times$), e `fp8` quadruplica para $330.4\text{ TFLOP/s}$ ($4\times$).

<!--en:cd2f677f-->
::: {.slide title="Formatos de Ponto Flutuante: Faixa de Expoente e Precisão"}

<!--en:024af3ca-->
[Formatos Numéricos]{.kicker}

<!--en:c8e7c385-->
- **Por que o `bfloat16` substituiu o `float16` no treinamento:** `fp32`, `tf32` e `bf16` compartilham todos um **expoente de 8 bits** (faixa dinâmica $\sim 10^{\pm 38}$), de modo que o `bf16` dispensa escalonamento de perda.

<!--en:48dc42ec-->
- **Benefício duplo no roofline:** reduzir a largura em bits (exceto `tf32`, armazenado como `fp32` de 32 bits na DRAM) simultaneamente **corta pela metade os bytes movidos na memória** e **dobra o pico $P$ dos Tensor Cores**. Formatos abaixo de 8 bits (`fp8`, `fp4`) exigem microescala por tensor ou por bloco (16–32 elementos).

<!--en:37ffb105-->
::: {.slide title="Especificações de GPUs de Data Center vs. Consumo"}

<!--en:4c4e1fe3-->
[Comparação de Aceleradores]{.kicker}

<!--en:233e6669-->
Comparar duas GPUs de ponta para data center com duas placas de consumo evidencia onde as placas de consumo abrem mão de capacidade, largura de banda e interconexões multi-GPU:

<!--en:6fbf18ae-->
| Especificação | H100 SXM | B200 | RTX 4090 (nossa) | RTX 5090 |

<!--en:698f600d-->
| **Capacidade de memória ($C$)** | $80\text{ GB HBM3}$ | $180\text{ GB HBM3e}$ | $24\text{ GB GDDR6X}$ | $32\text{ GB GDDR7}$ |

<!--en:95c2cfb4-->
| **Largura de banda ($\beta$)** | $3.35\text{ TB/s}$ | $8.0\text{ TB/s}$ | $1.01\text{ TB/s}$ | $1.79\text{ TB/s}$ |

<!--en:ae6ba066-->
| **Tensor Core `bfloat16` ($P$)** | $989\text{ TFLOP/s}$ | $2{,}250\text{ TFLOP/s}$ | $165.2\text{ TFLOP/s}$ | $209.5\text{ TFLOP/s}$ |

<!--en:b06ec2af-->
| **Tensor Core `fp8` / `fp4`** | $1{,}979$ / — | $4{,}500$ / $9{,}000$ | $330.4$ / — | $419$ / $1{,}676$ |

<!--en:3e9fbb60-->
| **Ponto de crista ($I^*$, `bf16`)** | $295\text{ FLOP/B}$ | $281\text{ FLOP/B}$ | $164\text{ FLOP/B}$ | $117\text{ FLOP/B}$ |

<!--en:47d2578c-->
| **Enlace entre GPUs (1 sentido)** | NVLink 4 ($450\text{ GB/s}$) | NVLink 5 ($900\text{ GB/s}$) | PCIe 4.0 ($\le 32\text{ GB/s}$) | PCIe 5.0 ($\le 64\text{ GB/s}$) |

<!--en:4b9de433-->
::: {.slide title="Transferências Host-Dispositivo: Memória Paginável vs. Fixada"}

<!--en:59dc1eb4-->
[Caminhos de Dados do Host]{.kicker}

<!--en:7fe7216f-->
Os motores de cópia DMA da GPU só conseguem transmitir minilotes via PCIe concorrentemente com a execução dos SMs se o buffer de origem residir em RAM do host fixada em página (**pinned**):

<!--en:98d38aee-->
- **Por que a memória paginável é mais lenta:** o sistema operacional pode paginar páginas comuns a qualquer momento, obrigando o driver a copiar arrays pagináveis na CPU para um buffer privado intermediário em memória fixada antes do início do DMA.

<!--en:fdbf2ad1-->
- **Regra de sistemas:** mantenha conjuntos de dados pequenos residentes na DRAM da GPU; para conjuntos de dados transmitidos por fluxo, aloque os lotes no host em memória fixada (`pin_memory=True` / `'pinned_host'`) e copie de forma assíncrona (`non_blocking=True`).

<!--en:017b8b3c-->
::: {.slide title="Enlaces entre GPUs: Malhas NVLink vs. PCIe via Host"}

<!--en:6827c9e1-->
[Topologia Multi-GPU]{.kicker}

<!--en:f0aa8e1a-->
- **Sem NVLink nem PCIe ponto a ponto (P2P):** como mostra `nvidia-smi topo`, cada byte trocado entre GPUs em nossa estação de trabalho sobe por um enlace PCIe 4.0 $\times 16$, atravessa a DRAM do host e desce por outro ($\le 23\text{ GB/s}$, quase **$40\times$ mais lento** que os $900\text{ GB/s}$ do NVLink 5).

<!--en:6c670de2-->
- **Impacto em nosso GPT de 1B ($4\text{ GB}$ de gradientes `fp32`):** uma transferência de gradientes leva $\ge 0.17\text{ s}$ via PCIe intermediado pelo host vs. $< 5\text{ ms}$ via NVLink 5.

<!--en:c434f3fb-->
::: {.slide title="Inferência de LLMs no Roofline: Prefill vs. Decodificação"}

<!--en:2881e5bb-->
[Análise de Carga de Trabalho]{.kicker}

<!--en:4cb24938-->
O atendimento com modelos de linguagem autorregressivos divide-se em dois regimes distintos no roofline para um modelo de $N$ parâmetros armazenado em `bfloat16` ($2N$ bytes):

<!--en:b668aa7a-->
- **Limite da decodificação em fluxo único:** como gerar um token lê todos os $2N$ bytes de pesos mais o cache KV com intensidade $I \approx 1 \ll I^*$, a velocidade de geração de tokens é governada estritamente pela largura de banda de memória $\beta$:
  $$\textrm{tokens/s} \;\lesssim\; \frac{\beta}{\textrm{bytes moved per token}} \;=\; \frac{\beta}{2N + \textrm{KV bytes}}$$

<!--en:445aee07-->
- **GPT de 1B na RTX 4090 ($\beta \approx 0.9\text{ TB/s}$, $2N = 2\text{ GB}$):** em comprimentos de contexto curtos, $\textrm{tokens/s} \lesssim \frac{900\text{ GB/s}}{2\text{ GB}} \approx \mathbf{450\text{ tokens/s}}$.

<!--en:21c5f513-->
::: {.slide title="O Tempo de Varredura de 20 ms e a Decodificação em Lote"}

<!--en:ffecd950-->
[Capacidade e Tempo de Varredura]{.kicker}

<!--en:353a2c75-->
- **Invariante universal de varredura de $\sim 20\text{ ms}$ ($C/\beta$):** ler toda a DRAM de uma GPU uma única vez leva $18\text{--}24\text{ ms}$ tanto na RTX 4090 e na RTX 5090 quanto na H100 e na B200.

<!--en:ce62d29d-->
- **Teto de 1 fluxo com placa cheia:** qualquer modelo cujos pesos preencham a placa decodifica uma única sequência a $\beta/C \approx \mathbf{42\text{--}56\text{ tokens/s}}$.

<!--en:04c98d60-->
- **Decodificação em lote ($B$ fluxos):** compartilha cada leitura de pesos entre $B$ tokens ($I \approx B$), multiplicando a vazão total linearmente até $B \approx I^*$.

<!--en:9809da66-->
::: {.slide title="Teste de Conceitos: Largura de Banda, Formatos e Decodificação"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:394a8301-->
Calcule as seguintes estimativas de hardware na RTX 4090 ($\beta_{\textrm{achieved}} \approx 0.9\text{ TB/s}$, pico `bf16` $P = 165\text{ TFLOP/s}$, pico `fp8` $330\text{ TFLOP/s}$, crista $I^* = 164\text{ FLOP/byte}$):

<!--en:d82f2004-->
1. Trocamos de `bfloat16` para `fp8` em (a) um kernel elemento a elemento com $I = 0.25\text{ FLOP/B}$ e (b) uma grande multiplicação de matrizes com $I = 1{,}000\text{ FLOP/B}$. Qual ganho de velocidade cada um obtém e por que nenhum atinge $4\times$?

<!--en:d62d1ae2-->
2. Um modelo de 8B de parâmetros em `bfloat16` ($16\text{ GB}$ de pesos, desprezando o cache KV) roda na RTX 4090. Qual é a vazão máxima de tokens para **1 fluxo** ($B = 1$) e em **64 fluxos concorrentes** ($B = 64$)?

<!--en:557b98b6-->
**Respostas:**

<!--en:034b037c-->
1. **(a) $2\times$ mais rápido** (limitado por largura de banda: corta pela metade os bytes movidos); **(b) $2\times$ mais rápido** (limitado por computação: dobra o pico $P$ dos Tensor Cores de $165 \to 330\text{ TFLOP/s}$). Nenhum ganha $4\times$ porque apenas um teto restringe por vez.

<!--en:811a5b39-->
2. **1 fluxo ($B = 1$):** transmitir $16\text{ GB}$ a $0.9\text{ TB/s}$ leva $17.8\text{ ms/step}$ $\to$ **$\approx 56\text{ tokens/s}$**. **Lote $B = 64$:** continua limitado por largura de banda ($I \approx 64 < 164$), de modo que cada passo ainda leva $\sim 17.8\text{ ms}$ $\to$ **$64 \times 56 \approx 3{,}600\text{ tokens/s}$** no total.

<!--en:a5e27904-->
::: {.slide title="Resumo: Leis de Hardware e Ordens de Grandeza"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:d1a2ffc6-->
| Princípio / métrica de hardware | Regra / fórmula | RTX 4090 / estação de trabalho | Consequência prática para sistemas |

<!--en:e4f0c827-->
| **Lei dos fios na largura de banda** | $\beta = \textrm{wires} \times \textrm{rate/wire}$ | $1.0\text{ TB/s}$ DRAM vs. $23\text{ GB/s}$ PCIe | Cada salto fora do die corta fios e largura de banda em $\sim 10\text{--}40\times$ |

<!--en:f3d02f2e-->
| **Perímetro e energia** | Computação $\propto L^2$, E/S $\propto L$ | $1\text{ DRAM read} \approx 500\text{ FLOPs}$ | Pontos de crista ($117\text{--}295\text{ FLOP/B}$) sobem entre gerações |

<!--en:140ff3fb-->
| **Acesso por setores e linhas** | $t(n) = \alpha + n/\beta$, setores de 32 B | Coleta aleatória $\sim 10\times$ mais lenta | Coalesça leituras na memória; embaralhe dados em disco em blocos $\ge 1\text{ MB}$ |

<!--en:4d57db85-->
| **Lei de Little (SMs)** | $\textrm{In-flight} = \beta \times \textrm{latency}$ | $\approx 250\text{ KB}$ ($128$ SMs) | Kernels devem expor warps suficientes para ocultar os $250\text{ ns}$ da DRAM |

<!--en:ebf9d672-->
| **Estreitamento de precisão** | $\textrm{Bytes} \div 2$, Tensor Core $P \times 2$ | `tf32` $83\text{ TF/s} \to$ `bf16` $165\text{ TF/s}$ | Acelera tanto kernels limitados por largura de banda quanto por computação |

<!--en:33127d6d-->
| **Decodificação e varredura** | $\textrm{tok/s} \lesssim \beta / (2N + \textrm{KV})$ | $C/\beta \approx 24\text{ ms}$ ($\sim 42\text{ tok/s}$ cheia) | Decodificação de 1 fluxo é limitada por memória; lotes elevam $I \approx B$ |
