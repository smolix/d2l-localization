<!--en:9a8660c5-->
# O Modelo de Desempenho

<!--en:dfdf5910-->
Toda rede que treinamos até aqui gasta a maior parte da sua aritmética em produtos matriciais, e supusemos implicitamente que uma GPU os calcula perto de sua taxa de pico. Essa suposição é frequentemente incorreta. Na RTX 4090 que executa os notebooks deste livro, um produto em bf16 de duas matrizes $8192 \times 8192$ roda a poucos pontos percentuais do pico de hardware de 165 TFLOP/s, enquanto um produto $256 \times 256$ atinge menos de dois por cento dele — mesma operação, mesmo chip, cronometrados corretamente. Um passo de treinamento é uma sequência de muitas operações, algumas delas pequenas. Quando a maioria delas roda a uma fração do pico, uma GPU mais rápida ou uma segunda placa muda pouco, pois o tempo é gasto esperando em vez de calculando.

<!--en:9e3c7216-->
Toda operação em uma GPU é limitada por um de três recursos: as unidades aritméticas, a largura de banda de memória que as alimenta ou o custo fixo do host para emitir a operação a partir do Python. Duas contagens no papel — os FLOPs que uma operação realiza e os bytes que ela move — decidem entre os dois primeiros. Adicionar uma constante medida, o tempo do host $h$ para emitir uma chamada, permite prever o terceiro também. Nosso método ao longo de todo o capítulo consiste em contar FLOPs e bytes, prever o tempo, medi-lo e explicar a diferença.

<!--en:cf8ca2bf-->
No PyTorch, também ajustamos a precisão de multiplicação de matrizes em float32 para `'high'`, de modo que produtos matriciais em fp32 usem os Tensor Cores em tf32:

<!--en:b26d632e-->
O JAX já executa produtos matriciais em fp32 nos Tensor Cores em tf32 por padrão em GPUs NVIDIA.

<!--en:621580d5-->
## Intensidade Aritmética e o Modelo Roofline

<!--en:a07f3c91-->
Antes de cronometrar qualquer coisa, podemos prever a partir das formas de uma operação qual recurso a limita. Usamos essa ideia brevemente na :numref:`subsec_kv-cache-prefill-decode` para explicar por que o *prefill* (processamento inicial do prompt) processa tokens muito mais rápido do que a decodificação autorregressiva; aqui a desenvolvemos por completo.

<!--en:88ee42f5-->
### Contando FLOPs e Bytes

<!--en:19d328b3-->
Toda operação tensorial impõe duas demandas a uma GPU: realiza aritmética, contada em *operações de ponto flutuante* (FLOPs, uma adição ou multiplicação cada), e move bytes entre a memória principal da GPU e seus processadores no chip.

<!--en:789d5633-->
A GPU tem um orçamento separado para cada uma. A memória principal da RTX 4090 entrega no máximo $\beta = 1.008 \times 10^{12}$ bytes/s (~1 TB/s). Sua taxa aritmética de pico $P$ depende do formato numérico e da unidade: produtos matriciais em bf16 nos Tensor Cores atingem $P = 165 \times 10^{12}$ FLOP/s, enquanto produtos matriciais em tf32 e aritmética padrão em fp32 operam à metade dessa taxa (82.6 TFLOP/s) no clock turbo nominal de 2.52 GHz. O clock nominal é um valor de referência: uma placa opera alguns pontos percentuais mais rápido ou mais devagar dependendo de sua temperatura e consumo de energia. Tratamos, portanto, uma taxa medida dentro de cerca de 5% de $P$, para mais ou para menos, como estando no teto.

<!--en:1c5e19c2-->
Qual orçamento se esgota primeiro depende da razão entre eles, a *intensidade aritmética*

<!--en:538f18c6-->
Considere o produto matricial $\mathbf{X}\mathbf{W}$ com $\mathbf{X} \in \mathbb{R}^{B \times D}$ e $\mathbf{W} \in \mathbb{R}^{D \times F}$, uma camada linear aplicada a um lote de $B$ linhas. Ele realiza $2BDF$ FLOPs (uma multiplicação e uma adição por termo do produto interno) e, no melhor caso, lê $\mathbf{X}$ e $\mathbf{W}$ uma vez e grava a saída uma vez ($BD + DF + BF$ números). Com $b$ bytes por número, sua intensidade é

<!--en:cd9c9bfe-->
A expressão intermediária mostra que o menor valor entre $(B, D, F)$ governa a intensidade. Quando o tamanho do lote $B$ é muito menor do que as dimensões da camada, a intensidade cresce linearmente com $B$ porque cada peso buscado na memória é reutilizado em todas as $B$ linhas.

<!--en:227bf092-->
Para um GPT de 1B de parâmetros com largura $D = F = 2048$ em bf16 ($b = 2$), um minilote de treinamento de 8 sequências de 1024 tokens tem $B = 8192$ linhas, resultando em $I \approx 910$ FLOP/byte pela :eqref:`eq_matmul_intensity` (limitada pela largura $D$). Durante a geração autorregressiva de uma única sequência, $B = 1$ e $I \approx 1$ FLOP/byte. A mesma camada abrange quase três ordens de grandeza em intensidade entre treinamento e decodificação. Na extremidade inferior está uma operação elemento a elemento como $y_i = x_i + 1$, que realiza 1 FLOP por $2b$ bytes movidos ($I = 0.25$ FLOP/byte em bf16), independentemente do tamanho do tensor.

<!--en:acd2838d-->
### O Modelo Roofline

<!--en:d862bfcd-->
O *modelo roofline* :cite:`Williams.Waterman.Patterson.2009` transforma a intensidade em um limite superior para a vazão: uma operação não executa mais rápido do que o teto de computação $P$ nem mais rápido do que a memória fornece dados à taxa $I\beta$:

<!--en:a392fb84-->
Em eixos log–log, o limite é uma reta inclinada de largura de banda que encontra um teto plano de computação no *ponto de crista* $I^* = P/\beta$ (:numref:`fig_roofline`). Abaixo de $I^*$, uma operação é *limitada por largura de banda*: a memória não consegue manter as unidades aritméticas alimentadas, de modo que aritmética extra sobre dados já presentes no chip sai de graça. Acima de $I^*$, ela é *limitada por computação*: as unidades aritméticas estão saturadas, e mover menos bytes não a acelera. Ao longo deste capítulo, $\beta$ denota a largura de banda da memória principal (DRAM); operandos pequenos o suficiente para residir no cache L2 de 72 MB no chip podem ultrapassar esse teto.

<!--en:71c501f1-->
![O modelo roofline da RTX 4090. A vazão atingível é o menor valor entre o teto de computação $P$ e a intensidade aritmética multiplicada pela largura de banda de memória $\beta$. Os pontos marcam os exemplos do texto: $x + 1$ em bf16, uma camada linear de largura 2048 aplicada a um token e a mesma camada aplicada a um minilote de 8192 tokens. O ponto de crista fica próximo de 164 FLOP/byte.](../img/mdl-perf-roofline.svg)

<!--en:eab7f042-->
### O Ponto de Crista

<!--en:e9c96704-->
Para produtos em bf16 nos Tensor Cores da RTX 4090, o ponto de crista é $I^* = 165.2 / 1.008 \approx 164$ FLOP/byte; para produtos em tf32 ($P = 82.6$ TFLOP/s), é $I^* \approx 82$ FLOP/byte. GPUs modernas de data center têm pontos de crista ainda mais altos (em torno de 280–300 FLOP/byte) porque os FLOP/s dos Tensor Cores cresceram mais rápido do que a largura de banda HBM. Apenas grandes produtos matriciais superam esses limiares; operações elemento a elemento, normalizações e decodificação de um único token ficam todas muito abaixo da crista.

<!--en:e0804497-->
Para um produto de matrizes quadradas em bf16 ($B = D = F = n$), $I = n / 3$, de modo que o modelo roofline prevê que todo produto com $n \gtrsim 500$ seja limitado por computação. Testar essa previsão exige cronometragem precisa na GPU.

<!--en:dda822cb-->
## Cronometrando Código em GPU

<!--en:20176669-->
Como o despacho na GPU é assíncrono (:numref:`subsec_async_dispatch`), o Python enfileira kernels e avança imediatamente. Ler um relógio de tempo real em torno de uma chamada de kernel sem sincronização mede quanto tempo o Python levou para enfileirar o trabalho, e não quanto tempo a GPU levou para executá-lo. Uma cronometragem precisa aquece o dispositivo, sincroniza antes de iniciar e parar o relógio e calcula a média ao longo de muitas repetições, como faz `d2l.Benchmark`.

<!--en:a16bb7f5-->
### Pontos de Sincronização

<!--en:47308057-->
O Python bloqueia aguardando a GPU apenas quando solicita um valor que reside no dispositivo: converter um tensor para escalar Python ou array NumPy, imprimi-lo, desviar o fluxo com base nele (`if loss < 0.1:`) ou executar uma operação cuja forma de saída dependa dos valores do tensor (como indexação booleana `x[x > 0]`).

<!--en:92032801-->
Se o host leva tempo $h$ para emitir um passo e a GPU leva $t_\textrm{dev}$ para executá-lo, um laço não sincronizado sobrepõe o despacho do host à execução no dispositivo, enquanto ler um escalar a cada passo os serializa e adiciona uma latência de ida e volta dispositivo-host $\sigma$:

<!--en:725cdca6-->
Comparamos dois laços de 1000 passos que multiplicam uma matriz $1024 \times 1024$ por si mesma e acumulam a soma na GPU: um converte o total acumulado em um `float` Python a cada passo, e o outro o lê uma única vez ao final.

<!--en:4a1949db-->
Sem leituras a cada passo, as três chamadas por passo levam ~40 µs de tempo de despacho do host (mais do que os ~26 µs de trabalho em tf32 no dispositivo), de modo que a GPU roda atrás do host. Ler `float(s)` a cada passo força host e dispositivo a se revezarem, deixando o laço ~1.6× mais lento.

<!--en:27de2bbf-->
Sem leituras a cada passo, cada chamada compilada com JIT leva ~0.1 ms de tempo de despacho do host. Ler `float(s)` a cada passo adiciona a ida e volta dispositivo-host $\sigma$ em toda iteração, tornando o laço mais de três vezes mais lento.

<!--en:dcc891cf-->
Laços de treinamento devem, portanto, acumular métricas no dispositivo e lê-las apenas nos intervalos de registro.

<!--en:e3edefcc-->
### Um Auxiliar de Benchmark

<!--en:78984368-->
Daqui em diante cronometramos operações com `d2l.Benchmark`, que executa chamadas de aquecimento para absorver a sobrecarga de compilação e carregamento de kernels e depois cronometra `repeats` chamadas entre duas barreiras de dispositivo. Como primeira verificação, um produto $4096 \times 4096$ em bf16 tem intensidade $I \approx 1365$ FLOP/byte, bem acima da crista, de modo que o modelo roofline prevê $2 \cdot 4096^3 / P \approx 0.83$ ms.

<!--en:2ac18b01-->
O tempo medido fica dentro de cerca de 10% da previsão de 0.83 ms.

<!--en:6423eb8e-->
## Três Regimes

<!--en:b317d80d-->
O tempo real de um programa em GPU divide-se entre kernels limitados por computação, kernels limitados por largura de banda e intervalos ociosos em que o dispositivo aguarda o host :cite:`He.2022`. Três experimentos isolam cada regime.

<!--en:8bfe044d-->
### O Teto de Largura de Banda e o Teto de Computação

<!--en:9a4cd0d8-->
Primeiro, multiplicamos uma matriz de ativações de $B$ linhas por uma matriz de pesos em bf16 de $d \times d$ com $d = 16{,}384$ (512 MiB). Pela :eqref:`eq_matmul_intensity`, sua intensidade é aproximadamente $B$, cruzando a crista perto de $B = 164$. Abaixo da crista, cada chamada precisa transmitir 512 MiB de pesos (~0.53 ms a 1.008 TB/s) independentemente de $B$; acima da crista, os $2Bd^2$ FLOPs governam o tempo, escalando linearmente com $B$ (0.83 ms em $B = 256$, 3.32 ms em $B = 1024$).

<!--en:a912d1a0-->
Uma única matriz de pesos atinge ambos os tetos: de $B = 1$ a $B = 128$, o tempo permanece constante perto de 0.6 ms apesar de $128\times$ mais aritmética, e de $B = 256$ em diante cresce linearmente com $B$ próximo ao teto de computação. Atender 1024 tokens de uma só vez realiza $1{,}024\times$ a aritmética de atender um único token em menos de $6\times$ o tempo.

<!--en:8b8c8f75-->
### Operações Elemento a Elemento

<!--en:9f21b610-->
Em seguida, permanecemos bem abaixo da crista e variamos a aritmética por elemento em um tensor fp32 de $8192 \times 8192$ (256 MiB): adição, multiplicação, seno e sigmoide. Cada uma lê 256 MiB e grava 256 MiB (512 MiB no total, ou 0.53 ms a 1.008 TB/s).

<!--en:5e2a1a99-->
Todas as quatro levam ~0.6 ms, atingindo ~0.9 TB/s de largura de banda efetiva de memória: como o tráfego de memória define o tempo, aritmética transcendental (`sin`, `sigmoid`) não custa mais tempo do que `x + 1`.

<!--en:50f8c537-->
Na execução imediata (*eager*), encadear operações elemento a elemento multiplica esse tráfego de memória. A aproximação da GELU via tangente hiperbólica abaixo (`gelu_ish`) encadeia 8 operações elemento a elemento. Seis operações unárias leem e gravam um tensor cada (12 tensores), e duas operações binárias (`x + 0.04 * x**3` e a multiplicação final por `0.5 * x`) leem dois tensores e gravam um cada (6 tensores), movendo 18 tensores de 256 MiB no total — $9\times$ os bytes de uma única adição.

<!--en:a6250733-->
Conforme previsto, a cadeia não fundida leva de $8\times$ a $9\times$ o tempo de `x + 1`. A *fusão de kernels* (:numref:`sec_compilation`) combina a cadeia em um único kernel que lê `x` uma vez e grava a saída uma vez.

<!--en:ebaa1b9d-->
### Produtos Matriciais em Diferentes Tamanhos

<!--en:656764b8-->
Um produto quadrado em bf16 atinge o teto de computação assim que $I = n / 3$ cruza 164 perto de $n = 500$? Vamos varrer $n$ de 256 a 8192.

<!--en:79ab6795-->
Traçamos os TFLOP/s alcançados em função da intensidade aritmética $n / 3$ ao lado do limite roofline da :eqref:`eq_roofline`.

<!--en:04a31947-->
Imprimir a latência exata por chamada `t` (em microssegundos) e a vazão `tf` para cada tamanho de matriz `n` torna explícito o piso de tempo constante para $n$ pequeno:

<!--en:93d5fcbf-->
Em $n = 4096$ e $8192$, o produto opera no teto de 165 TFLOP/s, dentro dos 5% de variação do clock. Em tamanhos pequenos, contudo, os pontos ficam muito abaixo do limite roofline e sobem com inclinação log–log igual a 3 — a assinatura de um tempo constante por chamada enquanto o trabalho escala como $n^3$. De $n = 256$ a $1024$, o trabalho cresce $64\times$, mas o tempo por chamada muda em menos de $2\times$.

<!--en:0e0869a9-->
Para ver se esse tempo constante é gasto no host ou no dispositivo, cronometramos um produto $256 \times 256$ ao lado de `x + 1` da mesma forma e usamos o auxiliar de perfilamento `d2l.kernel_times` (que construímos abaixo na :numref:`subsec_perf-profiler`) para medir por quanto tempo a própria GPU permanece ocupada por chamada.

<!--en:21a340a2-->
Em ambos os casos, a GPU trabalha por apenas alguns microssegundos; o restante é o tempo de despacho do host $h$ (Python, framework e driver). Para uma multiplicação de matrizes $256 \times 256$, a parte mais cara da operação é a linha de Python que a solicita. Quando chamadas são enfileiradas em sequência, host e dispositivo se sobrepõem e cada chamada leva $\max(h, 2n^3/P)$. Para $n$ pequeno, o dispositivo termina antes de o host emitir a próxima chamada, colocando o programa no regime *limitado por sobrecarga*. O joelho em que a computação supera o despacho fica em $n \approx (hP/2)^{1/3}$.

<!--en:6286e9f8-->
Com $h \approx 13$ µs, o joelho fica próximo de $n = 1{,}000$.

<!--en:df6dc6e8-->
O despacho de uma única operação leva $h \approx 50\text{--}100$ µs (pago uma única vez para todo um passo de treinamento compilado com JIT), de modo que o joelho fica próximo de $n = 1{,}600\text{--}2{,}000$.

<!--en:0d6e17db-->
Combinar todos os três pisos fornece nosso limite inferior fundamental de tempo para uma única operação despachada:

<!--en:91a6772b-->
Com $h = 10$ µs, qualquer operação com menos de $hP \approx 1.6 \times 10^9$ FLOPs e menos de $h\beta \approx 10$ MB movidos leva apenas o tempo do seu próprio lançamento. Além disso, o joelho $n \approx (hP/2)^{1/3}$ cresce com $P$: GPUs mais rápidas exigem operações maiores para evitar ficarem limitadas por sobrecarga.

<!--en:bd6f952d-->
### Diagnóstico e Correções

<!--en:f92155c2-->
Em um passo completo de treinamento, os três regimes se misturam, e a fatia dominante dá nome ao regime do passo (:numref:`fig_regimes`). A :numref:`tab_perf_regimes` resume o sintoma e as soluções padrão para cada regime.

<!--en:147facc7-->
![Os três regimes, esquematicamente. Para onde vai o tempo de um passo, entre kernels limitados por computação, kernels limitados por largura de banda e intervalos ociosos, determina qual correção se aplica; cada barra indica uma correção típica.](../img/mdl-perf-regimes.svg)

<!--en:1ae3d8f8-->
:Sintomas e correções padrão dos três regimes.

<!--en:e3bb30ac-->
| regime | sintoma | correção padrão |

<!--en:f7a75e80-->
| limitado por computação | dispositivo ocupado; intensidade acima da crista; tempo cresce com os FLOPs | menos aritmética; um formato com Tensor Cores mais rápidos; mais dispositivos |

<!--en:eba49ef1-->
| limitado por largura de banda | dispositivo ocupado; intensidade abaixo da crista; tempo cresce com os bytes movidos | um lote maior, que eleva a intensidade dos produtos; um formato mais estreito; fusão; recomputação em vez de armazenamento; algoritmos que reutilizam dados no chip |

<!--en:b7d24a65-->
| limitado por sobrecarga | dispositivo ocioso entre kernels; tempo por chamada independente do tamanho | um lote maior, o que significa menos chamadas por exemplo; capturar o programa inteiro e reproduzi-lo sem Python |

<!--en:fd55bd6d-->
## Perfilando um Passo de Treinamento

<!--en:f0375286-->
Um *perfilador* registra a duração de cada kernel na GPU para podermos comparar o tempo ocupado do dispositivo contra o tempo real e decompor o tempo do dispositivo por tipo de kernel. Antes de perfilar, vamos prever o tempo de um passo do SGD de um MLP ($4096 \to 4096 \to 4096 \to 10$) em um minilote de 1024 exemplos em fp32 com produtos matriciais em tf32 ($P = 82.6$ TFLOP/s).

<!--en:c6a296af-->
### Prevendo o Passo

<!--en:38133422-->
Cada uma das duas camadas $4096 \times 4096$ realiza $2 \cdot 1024 \cdot 4096^2 \approx 3.44 \times 10^{10}$ FLOPs por produto na passagem direta. Um passo de treinamento executa cinco desses produtos (dois na passagem direta, dois de gradiente dos pesos e um de gradiente da entrada para a segunda camada oculta). Com $I \approx 340$ FLOP/byte (acima da crista de 82 do tf32), cada produto leva $3.44 \times 10^{10} / (82.6 \times 10^{12}) \approx 0.42$ ms. A atualização do SGD lê cada um dos 33.6M pesos em fp32 e seu gradiente e grava o novo peso ($12 \times 33.6 \times 10^6 \approx 0.40$ GB), levando ~0.40 ms a 1 TB/s. Desprezando a pequena camada final e as ReLUs, o passo deve levar

<!--en:4aa48a5d-->
`kernel_times` executa uma função `steps` vezes sob o perfilador do framework e retorna a média de milissegundos no dispositivo por chamada para cada kernel disparado.

<!--en:670d6498-->
O perfilador do framework também pode exportar um rastreamento de linha do tempo, visualizável em <https://ui.perfetto.dev>.

<!--en:33c9ecc7-->
`prof.export_chrome_trace` grava o rastreamento do perfil em `kernel_times`.

<!--en:ba509a88-->
`jax.profiler.trace` grava o rastreamento em seu diretório de rastreamentos.

<!--en:161ec600-->
### Lendo o Perfil

<!--en:35a8955c-->
`show_profile` compara o tempo ocupado do dispositivo contra o tempo real do passo, calcula a fração gasta em kernels de produto matricial e lista os principais kernels.

<!--en:8c644e58-->
Aplicamos agora `show_profile` aos tempos de kernels do nosso passo do MLP de três camadas (`kernel_times(step)`) e comparamos o tempo ocupado do dispositivo contra a duração real medida `1000 * wall`:

<!--en:46de3966-->
O passo medido fica dentro de ~10% dos 2.5 ms previstos, com a GPU ocupada durante quase todo o passo. Produtos matriciais (kernels *gemm*) respondem por mais de três quartos do tempo no dispositivo.

<!--en:24b833bb-->
As três linhas `gemm` agregam os cinco grandes produtos matriciais, e `multi_tensor_apply_kernel` é a atualização em lote do SGD nos 0.4 ms previstos.

<!--en:39fb1ca7-->
Observe que uma atualização não fundida do otimizador leva um tempo fixo independente do tamanho do lote: no tamanho de lote 128, os cinco produtos encolhem para ~0.07 ms cada (tornam-se limitados por largura de banda), deixando a atualização de 0.4 ms maior do que todos os cinco produtos somados.

<!--en:844ba5af-->
O XLA funde a atualização do SGD diretamente nos produtos de gradiente dos pesos (`gemm_fusion_dot`), subtraindo o gradiente escalonado antes de gravar o peso atualizado para que o gradiente nunca faça uma viagem separada de ida e volta à memória.

<!--en:30ac03ff-->
## Resumo

<!--en:61a21e71-->
Uma operação em GPU é limitada por $t \gtrsim \max(h,\, \textrm{FLOPs}/P,\, \textrm{bytes}/\beta)$, em que $h$ é a sobrecarga de despacho do host, $P$ é a vazão aritmética de pico e $\beta$ é a largura de banda de memória. A intensidade aritmética $I = \textrm{FLOPs}/\textrm{bytes}$ compara os dois últimos: abaixo do ponto de crista $I^* = P/\beta$ (~164 FLOP/byte para bf16 na RTX 4090), uma operação é limitada por largura de banda; acima dele, limitada por computação. Para uma camada linear, a intensidade escala com o tamanho do lote desde ~1 FLOP/byte durante a decodificação de um único token até centenas de FLOP/byte durante o treinamento. Um benchmark preciso exige sincronização do dispositivo fora dos laços e execuções de aquecimento (`d2l.Benchmark`), enquanto `d2l.kernel_times` e `d2l.show_profile` verificam as previsões teóricas kernel por kernel.

<!--en:2294243a-->
## Exercícios

<!--en:681f09d4-->
1. **A menor dimensão.** A expressão exata para a intensidade do produto $\mathbf{X}\mathbf{W}$ na :eqref:`eq_matmul_intensity`, antes da aproximação $B \ll D, F$, vale para todas as formas. Seja $m = \min(B, D, F)$.
    1. Mostre que a intensidade está situada entre $2m/(3b)$ e $2m/b$. Conclua que em bf16, em uma GPU com ponto de crista de 164 FLOP/byte, todo produto matricial com uma dimensão abaixo de 164 é limitado por largura de banda no modelo roofline.
    1. Aplique o limite a três produtos em bf16: a camada final do MLP da :numref:`subsec_perf-profiler` ($4096 \to 10$ em um lote de 4096); as pontuações de atenção $\mathbf{Q}\mathbf{K}^\top$ de uma cabeça com $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{T \times 64}$; e uma convolução $1 \times 1$ (:numref:`subsec_1x1`) de 64 para 64 canais em um lote de 128 imagens de $32 \times 32$ pixels. Quais dimensões precisariam crescer para que cada um atingisse o ponto de crista?
    1. Uma camada de atenção multicabeça calcula as pontuações de todas as suas cabeças em um único kernel em lote. Agrupar as cabeças em lote altera a intensidade das pontuações?

<!--en:68357fd0-->
2. [code] **Tamanho de lote e a crista.** Considere o produto $\mathbf{X}\mathbf{W}$ com $\mathbf{X} \in \mathbb{R}^{B \times 8192}$ e $\mathbf{W} \in \mathbb{R}^{8192 \times 8192}$ em bf16.
    1. Usando a expressão exata na :eqref:`eq_matmul_intensity`, encontre o tamanho de lote no qual o produto atinge o ponto de crista da sua GPU e compare-o com a aproximação para $B$ pequeno.
    1. Preveja a partir da :eqref:`eq_perf-time` o tempo do produto para $B = 1$ e $B = 64$ sequências concorrentes de decodificação, meça ambos com `d2l.Benchmark` e determine até qual tamanho de lote atender mais sequências quase não custa tempo extra por passo.

<!--en:08624ba7-->
3. [code] **Barreiras ocultas.** Cada uma das seguintes linhas executa uma vez por passo de um laço de treinamento, em que `x` e `g` são tensores na GPU e `c` é um float Python: `x[x > 0].sum()`, `print(x.shape)`, `x.argmax()`, `if g.norm() > c: g *= c / g.norm()` e `x * torch.tensor(0.5, device=x.device)`.
    1. Decida quais linhas fazem o host aguardar o dispositivo e justifique cada uma.
    1. Reescreva toda linha sincronizadora para que calcule o mesmo resultado sem barreira no host.
    1. Verifique suas respostas com `torch.cuda.set_sync_debug_mode('warn')`.

<!--en:229fb9ef-->
3. [code] **Barreiras ocultas.** Cada uma das seguintes linhas executa uma vez por passo de um laço de treinamento, em que `x` e `g` são arrays na GPU e `c` é um float Python: `x[x > 0].sum()`, `print(x.shape)`, `jnp.argmax(x)`, `if jnp.linalg.norm(g) > c: g = g * c / jnp.linalg.norm(g)` e `x * jnp.asarray(0.5)`.
    1. Decida quais linhas fazem o host aguardar o dispositivo e justifique cada uma.
    1. Reescreva toda linha sincronizadora para que calcule o mesmo resultado sem barreira no host.
    1. Verifique suas respostas dentro de `with jax.transfer_guard_device_to_host('disallow'):`.

<!--en:a344c0b2-->
4. **Diagnóstico a partir de medições de tempo.** Suponha que `d2l.Benchmark` relate os seguintes tempos por chamada para quatro operações em bf16 na RTX 4090 ($P = 165$ TFLOP/s, $\beta = 1.008$ TB/s): a Operação A multiplica duas matrizes $8192 \times 8192$ em 7.4 ms; a Operação B aplica softmax por linha a uma matriz $8192 \times 8192$ em 0.30 ms (~5 FLOPs/elemento, uma leitura e uma escrita); a Operação C multiplica duas matrizes $256 \times 256$ em 10 µs; a Operação D multiplica duas matrizes $1536 \times 1536$ em 0.10 ms.
    1. Para cada operação, calcule sua intensidade aritmética e as frações de $P$ e $\beta$ que ela atinge. Classifique cada operação pela sua intensidade em relação ao ponto de crista e pelo teto do qual ela se aproxima. Em que ponto as duas classificações divergem?
    1. Para cada operação distante de ambos os tetos, distinga entre a latência de despacho do host $h$ e blocos de threads insuficientes para ocupar todos os multiprocessadores de streaming, indicando o que uma linha do tempo do perfilador mostraria em cada caso.

<!--en:cfefce55-->
5. [code] **Um modelo em pipeline do despacho.** ● Modele uma chamada à GPU por três durações: tempo de enfileiramento no host $h$, tempo de execução no dispositivo $t_\textrm{dev}$ e latência da barreira final $\sigma$.
    1. Mostre que $R$ chamadas enfileiradas em sequência seguidas por uma barreira levam $R \max(h, t_\textrm{dev}) + \min(h, t_\textrm{dev}) + \sigma$. O que `d2l.Benchmark` relata quando $t_\textrm{dev} < h$?
    1. Para os laços da :numref:`subsec_perf-measuring`, deduza a razão entre o tempo do laço com leitura a cada passo e o tempo do laço com leitura única em termos de $h$, $t_\textrm{dev}$ e $\sigma$.
    1. Execute ambos os laços para lados de matriz $256, 512, 1024, 2048, 4096$, estime $h$, $\sigma$ e $t_\textrm{dev}$ e determine acima de qual tempo no dispositivo por passo ler um escalar a cada passo custa menos de 10%.

<!--en:be94d524-->
6. [code] **Blocos e ondas.** ● Uma GPU consiste em $n_\textrm{SM}$ multiprocessadores de streaming ($n_\textrm{SM} = 128$ na RTX 4090). Suponha que um kernel de produto matricial particione uma saída $n \times n$ em blocos de $128 \times 128$, que cada SM calcule um bloco por vez à taxa $P / n_\textrm{SM}$ e que os blocos executem em ondas de no máximo $n_\textrm{SM}$.
    1. Deduza a fração da vazão de pico que esse modelo permite em função de $n$ e $n_\textrm{SM}$ e compare-a com suas medições de varredura na :numref:`subsec_perf-sweep`.
    1. Preveja e meça a fração do pico para $n = 2048, 2176, 2304,
       2432, 2560$ (múltiplos consecutivos de 128) e explique em que ponto as medições se afastam do modelo simples de ondas.
    1. Descreva duas maneiras pelas quais um kernel pode dividir um produto $n = 512$ em mais itens de trabalho para que todos os SMs participem, indicando a sobrecarga que cada uma adiciona.

<!--en:30a6603f-->
[Discussões](https://d2l.discourse.group/t/36787)

<!--en:55c4c1bd-->
O Modelo Roofline: Regimes de Computação, Largura de Banda e Sobrecarga<br>**intensidade aritmética · limite roofline · ponto de crista · cronometragem assíncrona · perfilamento de kernels**

<!--en:a0f57dd4-->
::: {.slide title="Por Que Produtos Matriciais Rodam a 2% ou 100% do Pico?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:45eea63b-->
- **Produto quadrado grande ($8192 \times 8192$):** sustenta quase $100\%$ do pico de $165.2\text{ TFLOP/s}$ em `bfloat16` da RTX 4090.

<!--en:d376f65f-->
- **Produto quadrado pequeno ($256 \times 256$):** atinge **menos de $2\%$ do pico** — utilização mais de $50\times$ menor exatamente na mesma primitiva.

<!--en:43afe09e-->
- **Por que isso importa:** uma GPU mais rápida ou uma segunda placa só ajuda quando se sabe se **computação ($P$)**, **largura de banda de memória ($\beta$)** ou **despacho do host ($h$)** limita o passo.

<!--en:1a7692d0-->
::: {.slide title="Contando FLOPs, Bytes e Intensidade Aritmética"}

<!--en:de2b3858-->
[Intensidade Aritmética]{.kicker}

<!--en:38e385eb-->
- **O fosso no hardware:** enquanto mover $1\text{ B}$ da DRAM leva $1/\beta \approx 1\text{ ps}$, os Tensor Cores conseguem executar $P/\beta \approx 164\text{ FLOPs}$ nesse picossegundo.

<!--en:0e1eaa35-->
- **Benchmark elemento a elemento ($y_i = x_i + 1$):** realiza $1\text{ FLOP}$ por elemento enquanto lê $2\text{ B}$ e grava $2\text{ B}$ em `bf16`, resultando em $I = 0.25\text{ FLOP/B}$ em qualquer tamanho.

<!--en:20fbc4d8-->
::: {.slide title="Intensidade Aritmética da Multiplicação Matricial Linear"}

<!--en:d03bbf68-->
[Multiplicação de Matrizes]{.kicker}

<!--en:55680adb-->
- **A menor dimensão limita:** o menor valor entre tokens do lote $B$, largura de entrada $D$ ou largura de saída $F$ limita o reúso de dados.

<!--en:3e19d291-->
- **Reúso de pesos no lote:** quando $B \ll D, F$, buscar $\mathbf{W}$ ($bDF$ bytes) domina o tráfego na DRAM, e cada peso é reutilizado em todas as $B$ linhas do lote.

<!--en:25f52557-->
::: {.slide title="Uma Camada do GPT Abrange um Fator de 1000 em Intensidade"}

<!--en:6644cf3b-->
[Treinamento vs. Decodificação]{.kicker}

<!--en:21d67f0d-->
- **Decodificação de token único ($B = 1$):** transmite $8.4\text{ MB}$ de pesos para um único uso ($I \approx 1.0\text{ FLOP/B}$, fortemente limitada por largura de banda).

<!--en:288741ad-->
- **Decodificação em lote ($B = 64$):** reutiliza pesos entre $64$ fluxos ($I \approx 60\text{ FLOP/B}$), elevando a vazão em $\sim 60\times$ no mesmo tempo de passo.

<!--en:607f77ec-->
- **Treinamento ($B = 8{,}192$):** a largura da camada $D = 2048$ torna-se a menor dimensão ($I \approx 910 \gg I^* = 164$), saturando os Tensor Cores.

<!--en:55d8f406-->
::: {.slide title="O Limite Roofline e o Ponto de Crista"}

<!--en:eacee862-->
[O Modelo Roofline]{.kicker}

<!--en:119ec426-->
- Uma operação com intensidade aritmética $I$ não executa mais rápido do que a memória entrega operandos ($I\beta$) nem mais rápido do que as unidades de computação executam aritmética ($P$):
  $$\textrm{Throughput} \;\leq\; \min(P,\; I \beta)$$

<!--en:8bb7fee2-->
- **Abaixo da crista ($I < I^*$):** o kernel é **limitado por largura de banda**; as unidades aritméticas aguardam a DRAM, de modo que fundir matemática extra sobre registradores já carregados é quase gratuito.

<!--en:f3d74edc-->
- **Acima da crista ($I > I^*$):** o kernel é **limitado por computação**; as unidades aritméticas estão saturadas, e apenas formatos numéricos mais rápidos ou menos FLOPs ajudam.

<!--en:a5c4d808-->
::: {.slide title="Ponto de Crista na RTX 4090: 164 FLOP/Byte em bf16"}

<!--en:f6875d79-->
[Limiares de Hardware]{.kicker}

<!--en:60d2d297-->
O **ponto de crista** $I^* = P/\beta$ é a intensidade aritmética mínima exigida para atingir a vazão máxima de computação:

<!--en:dd156e83-->
- **Aceleradores de data center têm pontos de crista ainda maiores:** em uma H100 ($P = 989\text{ TFLOP/s}$, $\beta = 3.35\text{ TB/s}$), $I^* \approx 295\text{ FLOP/byte}$ porque os FLOP/s dos Tensor Cores escalaram mais rápido do que a largura de banda HBM.

<!--en:7e57fa08-->
- **Multiplicação de matrizes quadradas ($B = D = F = n$ em `bf16`):** como $I = \frac{2n^3}{2(3n^2)} = \frac{n}{3}$, o modelo roofline prevê que produtos quadrados se tornam limitados por computação a partir de $n \gtrsim 3 I^* \approx 500$.

<!--en:5ff51373-->
- **Ressalva do cache:** aqui $\beta$ é a largura de banda da DRAM fora do chip; operandos pequenos o suficiente para permanecer dentro do cache L2 de $72\text{ MB}$ no chip podem superar o teto de largura de banda da DRAM.

<!--en:bb9e2b45-->
::: {.slide title="Despacho Assíncrono e a Armadilha da Cronometragem em GPU"}

<!--en:1dd824ef-->
[Benchmark Preciso]{.kicker}

<!--en:d1b9b025-->
- **Execução assíncrona:** o Python enfileira descritores de kernels na fila do driver da GPU e avança imediatamente para a próxima instrução Python enquanto a GPU trabalha em segundo plano.

<!--en:3352965d-->
- **Por que cronômetros ingênuos enganam:** iniciar e parar `time.perf_counter()` em torno de uma chamada de kernel não sincronizada mede apenas o tempo de enfileiramento na CPU $h$ ($\sim 10\,\mu\text{s}$), e não o tempo de execução na GPU $t_{\textrm{dev}}$.

<!--en:fd25c35b-->
::: {.slide title="Barreiras Ocultas Host-Dispositivo Serializam a Execução"}

<!--en:c3c23369-->
[Riscos de Sincronização]{.kicker}

<!--en:bbf5afdb-->
Quando o Python solicita o valor de um tensor que reside na GPU, o host bloqueia até que todos os kernels enfileirados terminem, adicionando uma latência de transferência dispositivo-host $\sigma$ e destruindo a sobreposição host–dispositivo:

<!--en:d1756fd0-->
**Barreiras ocultas em laços de treinamento:** `float(loss)`, `loss.item()`, `print(x)`, desvios no host `if loss < 0.1:` e formas dependentes de dados (`x[x > 0]`). Acumule sempre métricas na GPU e sincronize apenas nos intervalos de registro.

<!--en:5e830498-->
::: {.slide title="Medindo Desempenho Corretamente com Aquecimento e Barreiras"}

<!--en:40595b68-->
[Disciplina de Benchmark]{.kicker}

<!--en:25919570-->
- `d2l.Benchmark` executa primeiro **iterações de aquecimento** para absorver compilação JIT, criação de handles do cuBLAS e carregamento de kernels.

<!--en:9ce867ea-->
- Em seguida, posiciona **barreiras explícitas de dispositivo** antes de iniciar e antes de parar o relógio ao longo de `repeats` chamadas.

<!--en:7019f73f-->
- **Verificação (multiplicação matricial $4096 \times 4096$ em `bf16`):** intensidade $I = 4096/3 \approx 1365 \gg 164$, de modo que o modelo roofline prevê $2 \cdot 4096^3 / P \approx 0.83\text{ ms}$, coincidindo com a medição dentro de $\sim 10\%$.

<!--en:a49884c2-->
::: {.slide title="Cruzando a Crista: Uma Matriz Atinge Ambos os Tetos"}

<!--en:d1125891-->
[Teto de Largura de Banda vs. Computação]{.kicker}

<!--en:3ce085b6-->
Multiplicar $B$ linhas de ativação por uma matriz de pesos `bfloat16` de $16384 \times 16384$ ($512\text{ MiB}$) fornece intensidade $I \approx B$, cruzando a crista $I^* = 164$ entre $B = 128$ e $B = 256$:

<!--en:622ad622-->
De $B = 1$ a $B = 128$, o tempo de execução permanece plano perto de $0.6\text{ ms}$ (o tempo para transmitir $512\text{ MiB}$ a $\sim 0.9\text{ TB/s}$) apesar de $128\times$ mais aritmética; acima de $B = 256$, o tempo cresce linearmente com $B$ ao longo do teto de computação.

<!--en:8ace8f34-->
::: {.slide title="Kernels Elemento a Elemento Rodam no Teto de Largura de Banda"}

<!--en:1210151a-->
[Regime Limitado por Largura de Banda]{.kicker}

<!--en:a878f070-->
Em uma matriz `float32` de $8192 \times 8192$ ($256\text{ MiB}$), operações unárias (`x + 1`, `x * 1.5`, `sin(x)`, `sigmoid(x)`) leem $256\text{ MiB}$ e gravam $256\text{ MiB}$ cada ($512\text{ MiB}$ no total, ou $0.53\text{ ms}$ a $1.008\text{ TB/s}$):

<!--en:3011fd20-->
- **Aritmética sai de graça sob o teto de largura de banda:** como $I \le 1 \ll 82\text{ FLOP/byte}$, operações transcendentais (`sin`, `sigmoid`) levam exatamente os mesmos $\sim 0.6\text{ ms}$ ($\sim 0.9\text{ TB/s}$) que uma simples adição.

<!--en:752373a8-->
::: {.slide title="Cadeias Elemento a Elemento em Modo Eager Multiplicam o Tráfego de Memória"}

<!--en:fbe7a6e9-->
[Cadeias Não Fundidas]{.kicker}

<!--en:eaeac70e-->
Na execução eager, cada operação na aproximação de 8 operações da GELU `gelu_ish` dispara um kernel separado que lê suas entradas da DRAM e grava sua saída de volta na DRAM:

<!--en:c512ce43-->
Seis operações unárias movem $6 \times 2 = 12$ tensores e duas operações binárias movem $2 \times 3 = 6$ tensores ($18$ transferências de arrays contra $2$ para `x + 1`), deixando a cadeia em modo eager **$8\text{--}9\times$ mais lenta** até que um compilador a funda em um único kernel (§{sec_compilation}).

<!--en:e07742ae-->
::: {.slide title="Produtos Matriciais Pequenos Ficam Muito Abaixo do Roofline"}

<!--en:a570da7c-->
[Varredura de Tamanhos]{.kicker}

<!--en:0ca3d57e-->
- Varrer produtos quadrados em `bfloat16` de $n = 256$ a $8192$ testa se a saturação de computação começa no limiar teórico $n \approx 500$ ($I = n/3 = 164$).

<!--en:da8ed78c-->
- Em $n = 4096$ e $8192$, a vazão medida aproxima-se do teto de $165\text{ TFLOP/s}$.

<!--en:15b862de-->
- Em $n$ pequeno, porém, a vazão fica muito abaixo do limite roofline e sobe com **inclinação log–log igual a $3$** — a assinatura de um tempo constante por chamada enquanto os FLOPs escalam como $2n^3$.

<!--en:baeee84b-->
::: {.slide title="A Latência de Despacho do Host Domina Operações Pequenas"}

<!--en:64caa0c3-->
[Regime Limitado por Sobrecarga]{.kicker}

<!--en:9f5664f3-->
Comparar o tempo real por chamada (`d2l.Benchmark`) contra o tempo real de execução dos kernels na GPU (`d2l.kernel_times`) em um tensor `bfloat16` de $256 \times 256$ revela para onde vai o tempo constante:

<!--en:9784eace-->
A GPU conclui qualquer uma das operações em $1\text{--}4\,\mu\text{s}$; os $10\text{--}100\,\mu\text{s}$ restantes são **latência de despacho do host $h$** (interpretador Python, despachante do framework e lançamento no driver CUDA). Para um produto $256 \times 256$, a parte mais cara é a linha de Python que o solicita.

<!--en:bb99d80f-->
::: {.slide title="O Limite de Tempo de Três Pisos e o Joelho de Cruzamento" only="pytorch"}

<!--en:2fc8e397-->
[Modelo Unificado de Tempo]{.kicker}

<!--en:67141a66-->
- **O piso dominante nomeia o regime:** limitado por sobrecarga ($h$), limitado por computação ($\textrm{FLOPs}/P$) ou limitado por largura de banda ($\textrm{bytes}/\beta$).

<!--en:3cab3273-->
- **Joelho de sobrecarga ($n^* \approx (hP/2)^{1/3}$):** a computação da multiplicação matricial quadrada supera o lançamento no host em $n^* \approx 1{,}000$ ($h \approx 13\,\mu\text{s}$ por operação).

<!--en:12741b2c-->
- **GPUs mais rápidas exigem matrizes mais largas:** uma GPU $14\times$ mais rápida eleva $n^*$ em $14^{1/3} \approx 2.4\times$.

<!--en:c08eec94-->
::: {.slide title="O Limite de Tempo de Três Pisos e o Joelho de Cruzamento" only="jax"}

<!--en:2fc8e397-2-->
[Modelo Unificado de Tempo]{.kicker}

<!--en:67141a66-2-->
- **O piso dominante nomeia o regime:** limitado por sobrecarga ($h$), limitado por computação ($\textrm{FLOPs}/P$) ou limitado por largura de banda ($\textrm{bytes}/\beta$).

<!--en:9f5d1c60-->
- **Joelho de sobrecarga ($n^* \approx (hP/2)^{1/3}$):** a computação da multiplicação matricial quadrada supera o lançamento no host em $n^* \approx 1{,}800$ no despacho de operação única ($h \approx 70\,\mu\text{s}$).

<!--en:12741b2c-2-->
- **GPUs mais rápidas exigem matrizes mais largas:** uma GPU $14\times$ mais rápida eleva $n^*$ em $14^{1/3} \approx 2.4\times$.

<!--en:dbb1d5dd-->
::: {.slide title="Diagnosticando e Corrigindo os Três Regimes de Desempenho"}

<!--en:3b07d39f-->
[Diagnóstico e Soluções]{.kicker}

<!--en:2e67c36c-->
| Regime | Sintoma no perfilador e na cronometragem | Soluções padrão de sistemas |

<!--en:5620b02e-->
| **Limitado por computação** | GPU ocupada $\approx 100\%$; $I > I^*$; tempo $\propto \textrm{FLOPs}$ | Precisão mais estreita (`bf16`/`fp8`), menos FLOPs, mais GPUs |

<!--en:c7a9d01d-->
| **Limitado por largura de banda** | GPU ocupada $\approx 100\%$; $I < I^*$; tempo $\propto \textrm{bytes}$ | Fusão de operadores, lote maior $B$, tipos mais estreitos, blocagem no chip |

<!--en:da23afbf-->
| **Limitado por sobrecarga** | GPU ociosa entre kernels; tempo $\approx h$ independente do tamanho | Compilar o passo inteiro, reprodução de grafos CUDA, lotes maiores |

<!--en:62f83cfc-->
::: {.slide title="Prevendo e Perfilando um Passo Completo de Treinamento de MLP"}

<!--en:3f240642-->
[Contabilidade do Passo]{.kicker}

<!--en:44f325a6-->
Considere um passo do SGD de um MLP de 3 camadas ($4096 \to 4096 \to 4096 \to 10$) no lote $B = 1024$ em `float32` usando Tensor Cores em `tf32` ($P = 82.6\text{ TFLOP/s}$, $I^* = 82\text{ FLOP/byte}$):

<!--en:5730e2a8-->
- **Previsão no papel ($2.5\text{ ms}$):** cinco grandes multiplicações matriciais $1024 \times 4096 \times 4096$ (2 diretas, 2 de gradiente de pesos, 1 de gradiente de entrada) em $I \approx 340 > 82$ levam $5 \times \frac{2 \cdot 1024 \cdot 4096^2}{82.6 \times 10^{12}} = 5 \times 0.42 = 2.1\text{ ms}$, mais $0.40\text{ ms}$ para transmitir $12\text{ B} \times 33.6\text{M} = 0.40\text{ GB}$ na atualização do SGD.

<!--en:967ba346-->
O perfil coincide com a previsão teórica de $2.5\text{ ms}$ dentro de $10\%$: a GPU permanece ocupada durante quase $100\%$ do passo, e kernels `gemm` respondem por $> 75\%$ do tempo no dispositivo.

<!--en:d40a784f-->
::: {.slide title="Teste de Conceitos: Limites Roofline e Joelhos de Sobrecarga"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:ec5c0e37-->
Em uma RTX 4090 (pico `bfloat16` $P = 165\text{ TFLOP/s}$, largura de banda $\beta = 1.0\text{ TB/s}$, crista $I^* = 164\text{ FLOP/byte}$, lançamento no host $h = 10\,\mu\text{s}$), preveja o piso limitante e o tempo mínimo para cada operação em `bfloat16`:

<!--en:3e3c3a62-->
1. Adição elemento a elemento `x + 1` sobre $10^8$ números ($200\text{ MB}$ de leitura + $200\text{ MB}$ de escrita).

<!--en:2d1090e2-->
2. Aplicação de uma camada linear $2048 \times 2048$ ($8.4\text{ MB}$ de pesos) a um único token ($B = 1$).

<!--en:4d5bd2c6-->
3. Multiplicação de duas matrizes $4096 \times 4096$ ($1.37 \times 10^{11}\text{ FLOPs}$, $100\text{ MB}$ de tráfego total).

<!--en:557b98b6-->
**Respostas:**

<!--en:53873e0a-->
1. **Limitada por largura de banda ($I = 0.25 < 164$):** move $4 \times 10^8\text{ B}$ a $1.0\text{ TB/s}$ $\to$ **$t \ge 0.40\text{ ms}$** ($\gg h = 10\,\mu\text{s}$).

<!--en:b731650f-->
2. **Limitada por sobrecarga ($h > \textrm{bytes}/\beta > \textrm{FLOPs}/P$):** transmitir $8.4\text{ MB}$ leva $8.4\,\mu\text{s}$ e a computação leva $0.05\,\mu\text{s}$, logo o despacho do host $h$ domina $\to$ **$t \ge 10\,\mu\text{s}$**.

<!--en:fa2e8759-->
3. **Limitada por computação ($I = 1365 > 164$):** $1.37 \times 10^{11}\text{ FLOPs}$ a $165\text{ TFLOP/s}$ $\to$ **$t \ge 0.83\text{ ms}$** (contra piso de memória de $0.10\text{ ms}$).

<!--en:06869d16-->
::: {.slide title="Resumo: O Modelo Roofline e de Três Regimes"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:1c7d1f3f-->
| Conceito / grandeza | Fórmula / definição | Valor na RTX 4090 | Papel de sistemas em aprendizado profundo |

<!--en:54e5c391-->
| **Intensidade aritmética ($I$)** | $\textrm{FLOPs} / \textrm{bytes moved}$ | $0.25$ (soma) a $> 10^3$ (GEMM) | Separa operações famintas por memória de operações saturadas em cálculo |

<!--en:68af5e41-->
| **Intensidade de matmul ($\mathbf{X}\mathbf{W}$)** | $\approx 2B/b$ para $B \ll D, F$ | $\sim 1$ ($B=1$) a $910$ ($B=8192$) | Explica por que formar lotes acelera camadas lineares |

<!--en:32ee85ff-->
| **Limite roofline** | $\textrm{Throughput} \le \min(P, I\beta)$ | $P = 165\text{ TF/s}$, $\beta = 1\text{ TB/s}$ | Limite superior nos FLOP/s atingíveis na intensidade $I$ |

<!--en:ba811457-->
| **Ponto de crista ($I^*$)** | $P / \beta$ | $164\text{ FLOP/B}$ (`bf16`), $82$ (`tf32`) | Intensidade mínima necessária para saturar os Tensor Cores |

<!--en:75edda06-->
| **Limite de três pisos** | $t \gtrsim \max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$ | $h \approx 13\text{--}100\,\mu\text{s}$ | Diagnostica operações limitadas por sobrecarga, computação ou largura de banda |

<!--en:3c627904-->
| **Regra de sincronização** | Aquecer + barreira fora do laço | `d2l.Benchmark`, `kernel_times` | Evita serialização host–dispositivo e cronometragem só de enfileiramento |
