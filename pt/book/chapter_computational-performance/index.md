<!--en:89775820-->
# Desempenho Computacional

<!--en:549c6289-->
Até aqui treinamos todos os modelos escrevendo a rede, iniciando o laço de treinamento e esperando, tomando o tempo de passo e a memória como dados. Isso deixa de funcionar quando uma execução leva dias, um modelo não cabe na placa ou uma segunda GPU deixa o treinamento mais lento. Considere o GPT da :numref:`sec_gpt`, tornado duas vezes mais largo para dar mais trabalho à GPU. Dividir a aritmética de um passo de treinamento pela taxa de pico da GPU fornece o menor tempo possível para esse passo; ainda assim, o passo medido leva várias vezes mais tempo. Para onde vai o restante do tempo?

<!--en:9065c484-->
Arquitetos de computadores depararam-se com essa questão muito antes do aprendizado profundo. Na década de 1990, os processadores já haviam superado sua memória a tal ponto que muitos programas passavam a maior parte do tempo aguardando dados. Em 2009, Williams, Waterman e Patterson sintetizaram a consequência no modelo *roofline* :cite:`Williams.Waterman.Patterson.2009`: um programa não roda mais rápido do que suas unidades aritméticas permitem, nem mais rápido do que a memória consegue entregar os bytes de que ele precisa. Uma GPU comandada a partir do Python acrescenta um terceiro limite: o custo no host de emitir cada operação. Qual dos três está retendo o passo decide qual mudança o acelera. Essa visão explica escolhas feitas em capítulos anteriores, como minilotes grandes e números de 16 bits (:numref:`sec_numerics`), e fornece um método: contar a aritmética e os bytes de um passo, prever seu tempo, medi-lo e explicar a diferença.

<!--en:c6fc2e2b-->
Tudo se apoia na :numref:`sec_perf_model`, que introduz a *intensidade aritmética* (os FLOPs que uma operação realiza por byte que ela move) e coloca o método em prática. Hardware (:numref:`sec_hardware`) explica de onde vêm o pico aritmético e a largura de banda. Compilação (:numref:`sec_compilation`) e as técnicas de memória da :numref:`sec_memory_precision` são as ferramentas em uma única GPU que a maioria dos profissionais utiliza todos os dias. Três seções adicionam então mais GPUs: paralelismo de dados a partir dos primeiros princípios (:numref:`sec_multi_gpu`) e na prática (:numref:`sec_multi_gpu_concise`), seguido pela fragmentação dos pesos, gradientes e estado do otimizador entre placas (:numref:`sec_sharding`) para que modelos maiores que qualquer GPU individual possam ser treinados. Por fim, o estudo de caso (:numref:`sec_fast_transformer`) retorna ao GPT acima em uma e quatro GPUs e contabiliza seu passo em milissegundos.

<!--en:db7377ea-->
Supomos que você saiba medir o tempo de código em GPU e ler seu pico de memória (:numref:`sec_use_gpu`), conheça bf16 e tf32 (:numref:`sec_numerics`) e já tenha visto o GPT e seu cache de chave–valor (:numref:`sec_gpt`, :numref:`sec_kv-cache`). Todas as medições vêm de um único host com quatro placas RTX 4090, PyTorch 2.11 e JAX 0.12. Em sua máquina os tempos serão diferentes; as contagens de FLOPs e de bytes não mudarão, tampouco o método que as transforma em previsões.

<!--en:d3fc9c8f-->
Desempenho Computacional: Modelos Roofline, Hardware, Compiladores e Escalamento Multi-GPU<br>**intensidade aritmética · limites de roofline e despacho · memória e precisão · fusão e grafos CUDA · coletivos e FSDP**

<!--en:9cfc653f-->
::: {.slide title="Quatro Gargalos Governam o Tempo e a Capacidade de Treinamento"}

<!--en:acc8203e-->
[O Problema Central]{.kicker}

<!--en:83f99cd3-->
- **Computação ($P$) vs. largura de banda ($\beta$):** grandes GEMMs `bf16` de $8192^2$ saturam os Tensor Cores perto de $165\text{ TFLOP/s}$, enquanto somas elemento a elemento ($I = 0.25$) travam em $0.25\text{ TFLOP/s}$.

<!--en:c1bba8c6-->
- **Despacho do host ($h$):** lançar kernels eager a partir do Python custa $10\text{--}100\,\mu\text{s}$ por operação, deixando a GPU ociosa entre chamadas de microssegundos.

<!--en:98072254-->
- **Capacidade de memória ($C$):** um GPT de 1B com o Adam em `fp32` consome $16N \approx 15.1\text{ GiB}$ de uma placa de $24\text{ GiB}$ antes mesmo de armazenar as ativações de um único token.

<!--en:d4347d14-->
::: {.slide title="O Modelo de Três Pisos de Tempo e a Crista do Roofline"}

<!--en:fdea0be7-->
[Modelo Analítico Unificador]{.kicker}

<!--en:37d5a07f-->
- **Intensidade aritmética ($I = \textrm{FLOPs}/\textrm{bytes}$):** conta as operações realizadas por byte movido entre a DRAM fora do chip e os registradores/SRAM no chip.

<!--en:f13f4db5-->
- **O ponto de crista ($I^* = P/\beta$):** ponto em que o teto de largura de banda $I\beta$ encontra o teto de computação $P$ ($I^* \approx 164\text{ FLOP/B}$ em `bf16` na RTX 4090; $\sim 295$ na H100).

<!--en:81da9a50-->
- **Escalamento multi-GPU:** distribuir entre $k$ GPUs acrescenta latência coletiva e tempo de transferência $\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$.

<!--en:f822e7b2-->
::: {.slide title="Cinco Constantes de Hardware Caracterizam Nosso Host" only="pytorch"}

<!--en:58ad8689-->
[Máquina de Referência]{.kicker}

<!--en:64333825-->
- **Computação e largura de banda ($P, \beta, I^*$):** quatro RTX 4090 de $24\text{ GiB}$ entregam $P = 165.2\text{ TFLOP/s}$ (`bf16`) e largura de banda de DRAM $\beta = 1.01\text{ TB/s}$ ($I^* \approx 164\text{ FLOP/B}$).

<!--en:aa13136d-->
- **Lançamento no host ($h$):** o despacho de uma única operação custa $\sim 13\,\mu\text{s}$.

<!--en:c64da95f-->
- **Enlace entre GPUs ($\beta_{\textrm{link}}$):** allreduces via PCIe 4.0 intermediados pelo host operam a $\sim 2.4\text{ GB/s}$ de largura de banda de barramento ($0.42\text{ ns/B}$).

<!--en:07e28794-->
::: {.slide title="Cinco Constantes de Hardware Caracterizam Nosso Host" only="jax"}

<!--en:58ad8689-2-->
[Máquina de Referência]{.kicker}

<!--en:64333825-2-->
- **Computação e largura de banda ($P, \beta, I^*$):** quatro RTX 4090 de $24\text{ GiB}$ entregam $P = 165.2\text{ TFLOP/s}$ (`bf16`) e largura de banda de DRAM $\beta = 1.01\text{ TB/s}$ ($I^* \approx 164\text{ FLOP/B}$).

<!--en:8931d8c6-->
- **Lançamento no host ($h$):** o despacho de uma única operação sem JIT custa $50\text{--}100\,\mu\text{s}$.

<!--en:c64da95f-2-->
- **Enlace entre GPUs ($\beta_{\textrm{link}}$):** allreduces via PCIe 4.0 intermediados pelo host operam a $\sim 2.4\text{ GB/s}$ de largura de banda de barramento ($0.42\text{ ns/B}$).

<!--en:84b25b7f-->
::: {.slide title="Roteiro Arquitetural do Capítulo §{num:chap_performance}"}

<!--en:ddfd1d8f-->
[Estrutura do Capítulo]{.kicker}

<!--en:044ce76f-->
- **§{sec_perf_model}–§{num:sec_hardware} Roofline e Hardware:** intensidade aritmética, medição sincronizada de tempo, hierarquia de memória, SMs, Tensor Cores e o invariante de varredura de $20\text{ ms}$.

<!--en:c521751c-->
- **§{sec_compilation}–§{num:sec_memory_precision} Compiladores e Memória:** rastreamento simbólico, fusão de operadores ($9\times$), grafos CUDA, estado $16N$ do Adam, `bf16`, rematerialização e acumulação.

<!--en:cfd0074a-->
- **§{sec_multi_gpu}–§{num:sec_fast_transformer} Múltiplas GPUs e Estudo de Caso:** allreduce em anel, agrupamento em buckets no DDP, fragmentação ZeRO/FSDP e uma aceleração passo a passo de $6\times$ no GPT.

<!--en:83b000ef-->
::: {.slide title="Como Estudar Este Capítulo"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:e740867f-->
- **Sempre preveja antes de medir:** antes de executar qualquer célula de benchmark, anote os FLOPs, os bytes movidos e o piso previsto $\max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$. Quando uma medição divergir da sua estimativa no papel, a discrepância revelará uma transferência de memória não contabilizada, uma barreira oculta no host ou contenção nos SMs.

<!--en:51ab4ecd-->
- **Verifique primeiro a equivalência numérica:** uma otimização que altera silenciosamente gradientes, estatísticas de normalização em lote ou o mascaramento causal é um bug, não um ganho de velocidade. Cada seção combina benchmarks de tempo com verificações de gradiente em um passo (`allclose`) e critérios de validação de ponta a ponta.

<!--en:6ba34608-->
**A seguir (§{sec_perf_model} O Modelo de Desempenho):** definindo intensidade aritmética, construindo o limite do roofline, evitando armadilhas de medição assíncrona e perfilando um passo completo de treinamento de MLP.
