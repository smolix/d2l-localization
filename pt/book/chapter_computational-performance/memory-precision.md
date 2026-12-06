<!--en:9804346c-->
# Memória e Precisão

<!--en:1b1b676a-->
As seções anteriores perguntaram quão rápido um passo de treinamento executa; um passo que não cabe na memória da GPU simplesmente não executa. Nosso GPT de 1B de parâmetros treinado com o Adam em fp32 armazena quatro valores fp32 por parâmetro — o peso, seu gradiente e as duas estimativas de momentos do Adam —, consumindo $16N \approx 15.1$ GiB de uma RTX 4090 de 24 GiB antes de ler um único token. Os ~9 GiB restantes precisam acomodar as *ativações* salvas pela passagem direta para a retropropagação, que ocupam vários megabytes por token. Como resultado, apenas duas ou três sequências de 1024 tokens cabem na placa, ao passo que grandes modelos de linguagem treinam em lotes globais de meio milhão a vários milhões de tokens :cite:`brown2020language`.

<!--en:08d5b1b3-->
A memória de um passo de treinamento consiste em um termo fixo de parâmetros proporcional a $N$ e em um termo de ativações proporcional ao número de tokens $n$. Nesta seção, contabilizamos ambos para o nosso GPT, conferimos a contagem contra o pico de memória medido e estudamos três técnicas que atuam sobre o termo de ativações ou sobre o tamanho do microlote: *precisão mista* (computando em 16 bits), *checkpointing de ativações* (recomputando ativações durante a passagem reversa em vez de armazená-las) e *acumulação de gradientes* (dividindo um lote global grande em microlotes sequenciais). Nenhuma das três reduz os $16N$ bytes de estado dos parâmetros; dividir esse estado entre GPUs é o tema da :numref:`sec_sharding`.

<!--en:4706dd73-->
## Memória de um Passo de Treinamento

<!--en:85e21b5b-->
### Memória por Parâmetro

<!--en:0858951e-->
A memória de parâmetros depende do otimizador: o SGD simples em fp32 armazena um peso e um gradiente (8 bytes/parâmetro), o SGD com momento adiciona uma velocidade (12 bytes) e o Adam armazena duas estimativas de momentos (**16 bytes/parâmetro**, :numref:`subsec_memory_during_training`). O treinamento em precisão mista mantém os quatro em fp32 e guarda uma cópia dos pesos em 16 bits durante o passo (**18 bytes/parâmetro**).

<!--en:b0871f33-->
Nosso modelo de referência é `d2l.GPT` (:numref:`sec_gpt`) com largura $d = 2048$, 16 cabeças, $L = 18$ blocos SwiGLU com pré-normalização, vocabulário $V = 50{,}257$ e embeddings posicionais aprendidos. Cada bloco contém ~$12d^2 \approx 50$M de parâmetros (~0.9B ao longo de 18 blocos, mais ~0.1B no embedding de tokens compartilhado). Inspecionar o modelo em um dispositivo meta (apenas formas) confirma $N$ sem alocar 4 GB de pesos (:numref:`subsec_count_without_alloc`):

<!--en:f27a828b-->
### Memória por Token

<!--en:aa99f4a4-->
Durante a passagem direta, as camadas salvam ativações intermediárias necessárias para a passagem reversa; durante a passagem reversa, essas ativações são liberadas camada por camada à medida que os gradientes dos parâmetros são produzidos (:numref:`fig_memory_anatomy`). O pico de memória ocorre, portanto, no início da passagem reversa.

<!--en:eb40a02d-->
![A memória de um passo de treinamento com o Adam, em unidades de $4N$ bytes. Os pesos ($4N$) e as estimativas de momentos do Adam ($8N$) permanecem durante todo o passo. As ativações acumulam-se durante a passagem direta e são liberadas durante a passagem reversa, enquanto os gradientes ($4N$) surgem. A memória atinge o pico no início da passagem reversa.](../img/mdl-perf-memory-anatomy.svg)

<!--en:88d1591a-->
Três regras determinam o que um bloco Transformer salva para a retropropagação:

<!--en:106d41ae-->
1. Uma camada linear $\mathbf{y} = \mathbf{W}\mathbf{x}$ salva sua entrada $\mathbf{x}$ (já que $\nabla_{\mathbf{W}} = (\nabla_{\mathbf{y}})\mathbf{x}^\top$).

<!--en:ef0dbfb3-->
2. Uma não linearidade elemento a elemento $f$ salva sua entrada ou sua saída.

<!--en:fd2cd25b-->
3. Um produto elemento a elemento $\mathbf{p} \odot \mathbf{q}$ salva ambos os fatores.

<!--en:1a34f87a-->
Contando por token em unidades da largura $d = 2048$:

<!--en:6a22f190-->
* **Subcamada de atenção:** a RMSNorm pré-atenção salva sua entrada ($d$); a projeção QKV salva a saída normalizada ($d$); a atenção causal fundida salva $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ ($3d$) e sua saída ($d$, mais apenas um log-normalizador escalar por cabeça e token em vez da matriz de pontuações $T \times T$); a projeção de saída salva a saída da atenção ($0$ se compartilhar memória por alias, ou $d$ se copiada ao mesclar cabeças). Total: $6d\text{--}7d$.

<!--en:618cc827-->
* **Subcamada FFN SwiGLU:** a RMSNorm pré-FFN salva sua entrada ($d$); a projeção de porta e a projeção de expansão compartilham a saída normalizada ($d$); $\textrm{SiLU}(\mathbf{g})
  \odot \mathbf{u}$ e a projeção de redução salvam a porta $\mathbf{g}$, a porta ativada $\textrm{SiLU}(\mathbf{g})$, a projeção de expansão $\mathbf{u}$ e seu produto — quatro vetores de largura $\tfrac{8}{3}d \approx 10.7d$. Total: ~$12.7d$.

<!--en:0a944e88-->
No total, um bloco fundido salva $18.7d\text{--}19.7d \approx \mathbf{20d}$ valores por token (**160 KiB** em fp32 com $d = 2048$; compare com a contagem de $16d$ para blocos do GPT-3 sem porta em :citet:`Korthikanti.Casper.Lym.ea.2022`). Como a atenção fundida recomputa seus pesos $T \times T$ no chip durante a passagem reversa, nada nessa contagem cresce com o comprimento da sequência $T$. Por fim, a perda de entropia cruzada salva $V = 50{,}257$ log-probabilidades em fp32 por token (**196 KiB**) — mais que um bloco Transformer inteiro.

<!--en:8e38d508-->
Para verificar essa contagem empiricamente, definimos primeiro `saved_bytes` para somar os bytes dos tensores retidos para a passagem reversa de `gpt_loss`:

<!--en:af24509a-->
Ao avaliar `saved_bytes` em modelos GPT de 1 bloco e de 2 blocos com tamanhos de lote $b \in \{1, 2\}$, `bytes_per_token` isola a memória marginal de ativações por token de um único bloco Transformer (`block`) daquela dos embeddings, cabeça de saída e perda (`head`):

<!--en:411b2c65-->
Como `scaled_dot_product_attention`, RMSNorm e SiLU rodam como kernels fundidos únicos, o PyTorch armazena exatamente o mínimo teórico: $18.7d$ valores (149 KiB) por bloco e 212 KiB para o embedding, projeção de saída e perda.

<!--en:be07bff6-->
Antes da compilação pelo XLA, `jax.vjp` registra $29.0d$ valores (232 KiB) por bloco porque `nnx.RMSNorm` e `jax.nn.silu` são escritas como expressões compostas elemento a elemento cujos arrays intermediários permanecem nos resíduos brutos do VJP. Saber se o programa compilado mantém todos eles é uma questão para o plano de memória do XLA, que lemos a seguir.

<!--en:0b255017-->
### O Orçamento de Memória

<!--en:7a2b720e-->
Combinar o estado dos parâmetros ($16N$ bytes quando os gradientes persistem entre microlotes) com $a$ bytes por token por bloco e $a_\textrm{out}$ bytes por token para o embedding, a cabeça de saída e a perda fornece o orçamento de memória do passo para $n$ tokens:

<!--en:a6e49bce-->
Para o nosso GPT de 18 blocos em uma placa de 24 GiB ($16N = 15.1$ GiB, restando 8.9 GiB para ativações), a contagem bruta prevê:

<!--en:da210c66-->
$La + a_\textrm{out} \approx 2.8$ MiB/token (~3200 tokens, ou 3 sequências de 1024).

<!--en:0ce8986b-->
$La + a_\textrm{out} \approx 4.3$ MiB/token (~2100 tokens, ou 2 sequências de 1024).

<!--en:61553658-->
### Pico de Memória Medido

<!--en:fe8cd518-->
Para ver o que a passagem reversa aloca temporariamente além das ativações salvas, medimos o pico de memória acima dos pesos em uma versão de 2 blocos do nosso GPT entre 1024 e 8192 tokens.

<!--en:bc769094-->
Em tamanhos pequenos, sobrecargas fixas ainda aparecem. Quando se tornam desprezíveis, o pico cresce proporcionalmente ao número de tokens, e o crescimento por token é o número a comparar com nossa contagem.

<!--en:ba423f7c-->
O pico medido cresce cerca de 905 KiB por token, 393 KiB a mais que os 511 KiB que contabilizamos. O excesso surge no início da passagem reversa, enquanto todas as ativações da passagem direta ainda estão ativas: a passagem reversa da entropia cruzada materializa o gradiente em relação às log-probabilidades e o gradiente em relação aos logits — dois temporários de $V = 50{,}257$ valores fp32 por token ($8V \approx 393$ KiB/token acima da contagem de tensores salvos).

<!--en:6bbad403-->
De 4096 a 8192 tokens, o pico planejado pelo XLA cresce cerca de 690 KiB por token, o mesmo que os 692 KiB da contagem bruta do VJP. O programa compilado precisa, portanto, da mesma memória por token que `jax.vjp` registrou, sem excesso mensurável na perda, e a contagem pode servir como orçamento.

<!--en:aa013246-->
Podemos visualizar toda a linha do tempo de alocação de um passo do Adam em 4096 tokens usando a API de histórico do alocador do PyTorch:

<!--en:c11a5f45-->
Acumular as variações de bytes com sinal (`alloc` menos `free_completed`) ao longo de `trace` e segmentar por `forward_end` e `backward_end` traça a trajetória da memória ativa ao longo das três fases do passo:

<!--en:9e9f3465-->
O rastro começa em $12N$ (pesos e dois momentos do Adam), sobe linearmente ao longo dos blocos durante a passagem direta, apresenta um pico nos logits e no início da passagem reversa e desce em degraus à medida que as ativações são liberadas e os gradientes são alocados.

<!--en:79bbe576-->
## Precisão Mista

<!--en:cd8e49be-->
O treinamento em precisão mista (:numref:`sec_numerics`) mantém os pesos mestres, os gradientes, os momentos do otimizador, as normalizações, o fluxo residual e a perda em fp32 enquanto executa multiplicações de matrizes e ativações intermediárias em ponto flutuante de 16 bits (bf16, que compartilha a faixa de expoente de 8 bits do fp32 e não requer escalonamento de perda, ou fp16 com escalonamento de perda, :numref:`subsec_loss_scaling`).

<!--en:a4c55054-->
Como as duas entradas do fluxo residual para as normalizações de um bloco permanecem em fp32 (4 bytes) enquanto os 18 restantes dos ~$20d$ valores salvos por bloco caem para bf16 (2 bytes), as ativações salvas de um bloco encolhem para aproximadamente $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ do seu tamanho em fp32:

<!--en:1b9e8559-->
Um bloco cai para $0.58\text{--}0.60$ dos seus bytes de ativação em fp32. No entanto, manter cópias em bf16 dos pesos durante o passo aumenta a memória fixa de parâmetros de $16N = 15.1$ GiB para $18N = 17.0$ GiB, deixando apenas 7.0 GiB para ativações. A economia em ativações e as cópias extras de pesos compensam-se mutuamente em grande parte, expandindo a capacidade máxima de tokens em uma placa de 24 GiB em apenas 15–27%.

<!--en:e4019812-->
O principal benefício da precisão mista em bf16 é a velocidade, e não a capacidade: na RTX 4090, os Tensor Cores em bf16 operam a 165 TFLOP/s, o dobro dos 82.6 TFLOP/s do tf32 e do fp32. Para separar o efeito dos Tensor Cores (tf32 vs. fp32 escalar) do efeito de operandos de 16 bits (bf16 vs. tf32), avaliamos o desempenho de um passo do SGD de um MLP de três camadas limitado por computação, com largura 8192, em um lote de 2048 exemplos ($1.1 \times 10^{12}$ FLOPs/passo: piso do modelo roofline de 13.3 ms a 82.6 TFLOP/s e 6.7 ms a 165 TFLOP/s, mais ~1.3 ms para a atualização do SGD limitada por largura de banda).

<!--en:e44d74d0-->
Em seguida, contamos as operações exatas de multiplicação-acumulação (`macs`) e o total de `flops` para os produtos matriciais das passagens direta e reversa do MLP e definimos `report` para medir cada formato de precisão em milissegundos e TFLOP/s:

<!--en:c8b05511-->
Executamos agora `report` em `'fp32'` escalar estrito, `'tf32'` em Tensor Cores e `'bf16'` em precisão mista:

<!--en:6f1afe07-->
O fp32 verdadeiro em unidades escalares atinge ~60% do seu pico de 82.6 TFLOP/s porque cada multiplicação-adição e cálculo de endereço compete por slots de emissão de instruções; o tf32 nos Tensor Cores atinge ~90% do mesmo pico, reduzindo o tempo de passo em um terço sem alterar os tipos armazenados. Passar de tf32 para bf16 acelera o passo em mais $1.5\text{--}1.75\times$ (próximo ao piso mais atualização de $6.7 + 1.3 = 8.0$ ms, já que a atualização do SGD em fp32 e as conversões de tipo dos pesos não diminuem).

<!--en:bbf3745d-->
## Checkpointing de Ativações

<!--en:ad36e6e4-->
Para multiplicar o número de tokens que cabem em uma placa, um passo precisa armazenar menos ativações. O *checkpointing de ativações* (:numref:`subsec_activation_checkpointing`, :cite:`Chen.Xu.Zhang.ea.2016`) salva apenas a entrada de cada bloco Transformer ($d$ valores em fp32, ou $4d$ bytes por token) durante a passagem direta e recomputa as ativações internas de um bloco por vez durante a passagem reversa. Isso troca uma passagem direta extra (~33% a mais de computação, ou $8N$ FLOPs/token em vez de $6N$) pela redução do pico de memória por token ao longo de $L$ blocos de $L a + a_\textrm{out} + \Delta$ para no máximo

<!--en:7bc14ba6-->
em que $a$ é o único bloco sendo recomputado no momento e $\Delta$ é o excesso do pico medido sobre a contagem (:numref:`subsec_mp-measuring`).

<!--en:02e06fd9-->
Com checkpointing por bloco, os 18 blocos juntos armazenam apenas $18 \times 8 = 144$ KiB/token (menos do que apenas a camada de saída e a perda), elevando o orçamento de tokens em mais de três vezes (para 10 000–15 000 tokens). Observe que, sob checkpointing, o bf16 na verdade comporta *menos* tokens do que o fp32: os $2N$ bytes extras de cópias de pesos em bf16, juntamente com (no PyTorch) uma camada de saída e perda maiores em bf16, superam a economia de ativações no único bloco recomputado. Nesse ponto, os logits de saída e a perda de entropia cruzada dominam a memória por token; calcular a projeção de saída e a perda em blocos de tokens dentro de um checkpoint próprio elimina esse gargalo por apenas $2dV / (6N) \approx 3\%$ de FLOPs extras (Exercício :exref:`ex_mp-chunked-loss`).

<!--en:3c1a4739-->
Vamos medir o checkpointing por bloco em uma pilha de 4 blocos com duas sequências de 1024 tokens (que deve armazenar $5 \times 4d = 40$ KiB/token somando as quatro entradas dos blocos e a saída final):

<!--en:05212c61-->
O checkpointing reduz os tensores salvos exatamente aos 40 KiB/token previstos, corta substancialmente o pico de memória de ativações e aumenta o tempo de passo em ~25% (dentro do limite de 33% de uma passagem direta extra). Em vez de recomputar um bloco inteiro, a *recomputação seletiva* :cite:`Korthikanti.Casper.Lym.ea.2022` salva as saídas custosas das multiplicações de matrizes e recomputa apenas ativações elemento a elemento baratas, como o produto de porta da SwiGLU (Exercício :exref:`ex_mp-selective`).

<!--en:5e8834c9-->
## Acumulação de Gradientes

<!--en:1f014ea7-->
Para alcançar um lote global $B_\textrm{global} = m \, B_\textrm{micro}$ de centenas de milhares de tokens sem armazenar mais ativações, a *acumulação de gradientes* divide o lote global em $m$ microlotes sequenciais, acumula seus gradientes (dividindo a perda média de cada microlote por $m$) e executa o otimizador uma única vez ao final.

<!--en:4cb30a07-->
Embora a acumulação de gradientes realize a mesma aritmética que um único lote grande, cada microlote após o primeiro lê o acumulador corrente de gradientes e o novo gradiente e grava sua soma ($12N$ bytes de tráfego de memória), enquanto o próprio microlote realiza $6Nn$ FLOPs sobre $n$ tokens. Em relação ao tempo de computação de pico, esse tráfego do acumulador custa

<!--en:45e40acb-->
em que $I^* = P/\beta$ é o ponto de crista (:numref:`sec_perf_model`). Para tf32 ($I^* = 82$) e microlotes de $n = 1{,}024$ tokens, essa sobrecarga é de ~16% em cada um dos $m - 1$ microlotes acumuladores; em $n = 4{,}096$ tokens, ela cai para 4%.

<!--en:bf3c5453-->
Verificamos tanto a equivalência numérica quanto a sobrecarga de memória e tempo em nosso GPT de 2 blocos para 4096 tokens processados como 1 lote versus $m = 4$ microlotes de 1024 tokens:

<!--en:31bd2f6f-->
O pico de memória acima dos pesos cai aproximadamente pela metade (já que os $4N = 0.77$ GiB de gradientes persistentes permanecem alocados entre os microlotes enquanto a memória de ativações cai quatro vezes), e o tempo de passo aumenta em 10–20% devido às adições no acumulador e à eficiência ligeiramente menor dos Tensor Cores em microlotes menores. O microlote ótimo é, portanto, sempre o maior que couber na memória.

<!--en:e9e15d84-->
## Escolhendo uma Técnica de Memória

<!--en:f6230ec4-->
A :numref:`tab_mp-techniques` resume as técnicas de memória pelo sintoma que motiva cada uma.

<!--en:f18fdde4-->
:Técnicas de memória por sintoma, com seu efeito na :eqref:`eq_mp-budget` e seu custo.

<!--en:1f1ef127-->
| sintoma | técnica | efeito na memória | custo |

<!--en:7dea8a7f-->
| produtos matriciais dominam o tempo de passo | precisão mista bf16 | ativações $\times 0.6$, estado fixo $+2N$ para cópias de pesos | arredondamento de mantissa de 8 bits (fp16 também exige escalonamento de perda) |

<!--en:e53d652a-->
| um microlote útil não cabe | checkpointing de ativações | ativações armazenadas por bloco de $a$ para $4d$ bytes/token | uma passagem direta extra (~25–33% mais tempo) |

<!--en:bb4dd239-->
| camada de saída e perda dominam | perda de entropia cruzada em blocos | $a_\textrm{out}$ e $\Delta$ para um bloco de tokens por vez | uma passagem extra pela projeção de saída (~3% de FLOPs) |

<!--en:a1b222f3-->
| lote global excede a capacidade do microlote | acumulação de gradientes | nenhum; lote global cresce $m$ vezes | tráfego do acumulador $2I^*/n$; leituras repetidas de pesos por microlote |

<!--en:c352707d-->
| apenas o estado de parâmetros $16N$ enche a placa | fragmentação de pesos, gradientes e estado do otimizador (:numref:`sec_sharding`) | $16N/k$ em cada uma das $k$ GPUs | comunicação coletiva entre GPUs |

<!--en:f5931152-->
Para nosso GPT de 1B de parâmetros em uma única RTX 4090, a precisão mista bf16 comporta duas ou três sequências de 1024 tokens sem checkpointing, e acumular 256 microlotes atinge um lote global de 524 288 tokens. A $6N$ FLOPs/token, contudo, um passo global exige $3.2 \times 10^{15}$ FLOPs — pelo menos 19 s por passo em uma placa, ou mais de três semanas para 100 000 passos (52B de tokens). Uma única GPU consegue comportar um passo do nosso GPT, mas concluir o treinamento exige múltiplas GPUs (:numref:`sec_multi_gpu`).

<!--en:30ac03ff-->
## Resumo

<!--en:6d3927bb-->
A memória de um passo de treinamento divide-se em um termo fixo de parâmetros ($16N$ bytes para o Adam em fp32, $18N$ com cópias de pesos em bf16) e um termo de ativações por token. Por três regras de diferenciação (camadas lineares mantêm as entradas, funções elemento a elemento mantêm as entradas ou as saídas, produtos mantêm ambos os fatores), um bloco Transformer SwiGLU fundido armazena ~$20d$ valores por token, e a perda de entropia cruzada armazena $V$ log-probabilidades; o pico pode exceder essa contagem por variáveis temporárias da passagem reversa na perda, razão pela qual o medimos. A precisão mista acelera produtos matriciais nos Tensor Cores mantendo a capacidade total de memória quase inalterada; o checkpointing de ativações armazena apenas as entradas dos blocos ($4d$ bytes/token) ao custo de ~25% de tempo extra; e a acumulação de gradientes constrói grandes lotes globais a partir de microlotes que cabem na memória, adicionando uma fração de tráfego do acumulador de $2I^*/n$.

<!--en:2294243a-->
## Exercícios

<!--en:6a9ac8d8-->
1. **Onde ocorre o pico.** A :numref:`fig_memory_anatomy` posiciona o pico de um passo de treinamento no início da passagem reversa. Considere uma pilha de $n$ camadas idênticas em que os parâmetros de cada camada ocupam $w$ bytes e sua passagem direta armazena $a$ bytes de ativações. Suponha que não existam gradientes quando a passagem reversa começa e que a passagem reversa de cada camada libere seus $a$ bytes de ativações e aloque $w$ bytes de gradientes de parâmetros.
    1. Escreva os bytes retidos por ativações e gradientes após a passagem reversa ter processado $j$ das $n$ camadas. Mostre que o pico ocorre no início da passagem reversa quando $a > w$ e no final dela quando $a < w$.
    1. Um bloco do nosso GPT mantém ~$12d^2$ parâmetros e armazena ~$20d$ valores em fp32 por token. Acima de qual contagem de tokens por passo o pico ocorre no início da passagem reversa?
    1. Sob acumulação de gradientes ao longo de $m$ microlotes, os gradientes do primeiro microlote permanecem alocados enquanto os microlotes seguintes executam. Encontre o pico com acumulação e os valores de $m$ para os quais a acumulação reduz o pico abaixo de um único passo de lote completo.
   :exlabel:`ex_mp-peak`

<!--en:39dc01fc-->
2. [code] **Memória do passo do otimizador.** Construa o GPT de dois blocos da :numref:`subsec_mp-measuring` com três configurações de `torch.optim.Adam`: `foreach=False`, o padrão e `fused=True`.
    1. Execute dois passos com cada otimizador. No segundo passo, meça o pico de bytes extras alocados durante `opt.step()` em unidades do tamanho do gradiente $4N$.
    1. Explique as três medições a partir de como cada implementação atualiza os tensores de parâmetros (um tensor por vez, operações elemento a elemento multitensor em lote ou um único kernel fundido). Quando o passo do otimizador pode definir o pico global de um passo de treinamento?

<!--en:7183ce76-->
2. [code] **Memória do passo do otimizador.** Estenda o gradiente compilado da :numref:`subsec_mp-measuring` para uma atualização completa do Adam usando `optax.adam`.
    1. Compile o passo para 512 tokens e relate `argument_size_in_bytes`, `output_size_in_bytes` e `temp_size_in_bytes` de `memory_analysis()` em unidades de $4N$.
    1. Recompile com `donate_argnums` cobrindo os parâmetros e o estado do otimizador, relate `alias_size_in_bytes` e explique como a doação de buffers altera o pico de memória.

<!--en:c12d2ed9-->
3. **Recorte sob acumulação.** O recorte de gradiente para a norma $\tau$ substitui $\mathbf{g}$ por $\mathbf{g} \min(1, \tau / \|\mathbf{g}\|)$. Sejam $\mathbf{g}_1, \ldots, \mathbf{g}_m$ gradientes de microlotes escalonados por $1/m$ de modo que sua soma $\mathbf{g}$ seja o gradiente do lote global.
    1. Se um laço recortar cada $\mathbf{g}_i$ antes de somá-lo ao acumulador, qual é a norma máxima que o gradiente acumulado pode atingir, e quando o recorte por microlote coincide com o recorte global?
    1. Sob escalonamento de perda em fp16 com fator $S$, o acumulador mantém $S \mathbf{g}$ após o último microlote. Em que ordem o laço deve desescalonar por $S$, recortar e executar o passo? O que dá errado se $S$ mudar entre microlotes?

<!--en:f0c6f35e-->
4. [code] **Janela de gradientes em fp16.** ● O expoente de 5 bits do fp16 lhe confere números normais de $2^{-14}$ a 65 504 e subnormais até $2^{-24}$. O escalonamento de perda :cite:`Micikevicius.Narang.Alben.ea.2018` multiplica a perda por $S$ antes de `backward()` e divide os gradientes por $S$ depois. Usando `mlp`, `X_mlp` e `y_mlp` da :numref:`subsec_mp-mixed` com gradientes de referência em fp32 verdadeiro:
    1. Trace um histograma de $\log_2 |g|$ sobre todos os elementos não nulos do gradiente de referência e encontre os fatores de escala $S$ que posicionam 99.9% dos elementos escalonados $Sg$ dentro da faixa normal do fp16.
    1. Para $S = 2^0, 2^2, \ldots, 2^{24}$, calcule os gradientes sob `torch.autocast('cuda', dtype=torch.float16)`, desescalone por $S$ e trace o erro relativo $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$. Repita com `torch.bfloat16`. Em qual janela de $S$ o fp16 é mais preciso do que o bf16, e por quê?
    1. Como a janela válida de $S$ se desloca se o tamanho do lote crescer de 2048 para 32 768?

<!--en:3a0107f7-->
4. [code] **Janela de gradientes em fp16.** ● O expoente de 5 bits do fp16 lhe confere números normais de $2^{-14}$ a 65 504 e subnormais até $2^{-24}$. O escalonamento de perda :cite:`Micikevicius.Narang.Alben.ea.2018` multiplica a perda por $S$ antes da diferenciação e divide os gradientes por $S$ depois. Usando `mlp_params`, `X_mlp`, `y_mlp` e `loss_fn` da :numref:`subsec_mp-mixed` com gradientes de referência em fp32 verdadeiro:
    1. Trace um histograma de $\log_2 |g|$ sobre todos os elementos não nulos do gradiente de referência e encontre os fatores de escala $S$ que posicionam 99.9% dos elementos escalonados $Sg$ dentro da faixa normal do fp16.
    1. Para $S = 2^0, 2^2, \ldots, 2^{24}$, calcule os gradientes com `jnp.float16`, desescalone por $S$ e trace o erro relativo $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$. Repita com `jnp.bfloat16`. Em qual janela de $S$ o fp16 é mais preciso do que o bf16, e por quê?
    1. Como a janela válida de $S$ se desloca se o tamanho do lote crescer de 2048 para 32 768?

<!--en:32a07fbf-->
5. [code] **Recomputação seletiva.** ● O checkpointing por bloco armazena apenas a entrada de cada bloco. Passar `torch.utils.checkpoint.create_selective_checkpoint_contexts` pelo argumento `context_fn` de `checkpoint` mantém em cache as saídas de operações selecionadas (como `torch.ops.aten.mm.default`) e recomputa o restante.
    1. Para um bloco do nosso GPT, liste os tensores salvos e os produtos matriciais recomputados sob três políticas: checkpointing completo por bloco, armazenamento em cache de toda saída de `mm` e armazenamento em cache de todas as saídas de `mm` exceto a porta e a projeção de expansão da FFN.
    1. Implemente as duas últimas políticas na pilha de 4 blocos da :numref:`subsec_mp-checkpointing` e compare os bytes salvos/token, o pico de memória e o tempo de passo.
   :exlabel:`ex_mp-selective`

<!--en:44364a75-->
5. [code] **Recomputação seletiva.** ● `jax.checkpoint` aceita um argumento `policy` como `jax.checkpoint_policies.dots_with_no_batch_dims_saveable`, que salva as saídas de multiplicações por matrizes de pesos e recomputa operações elemento a elemento.
    1. Para um bloco do nosso GPT, liste os resíduos salvos e os produtos matriciais recomputados sem checkpointing, com `jax.checkpoint` padrão e com `dots_with_no_batch_dims_saveable`, verificando com `jax.ad_checkpoint.print_saved_residuals`.
    1. Adicione essa política ao benchmark de 4 blocos da :numref:`subsec_mp-checkpointing` e compare os bytes salvos/token, o pico de memória planejado e o tempo de passo.
   :exlabel:`ex_mp-selective`

<!--en:46a8d21a-->
6. [extended] **A perda em blocos.** ●● Sob checkpointing por bloco, a camada de saída e a perda de entropia cruzada do nosso GPT armazenam mais memória por token do que todos os 18 blocos combinados porque a perda materializa $V = 50{,}257$ log-probabilidades e seus gradientes por token.
    1. Escreva a projeção de saída e a perda de entropia cruzada para processar tokens em blocos de tamanho $n_c = 1024$, envolvendo cada bloco em um checkpoint para que logits e log-probabilidades existam para apenas um bloco por vez. Verifique que a perda e os gradientes coincidem com a versão sem blocos.
    1. Preveja o tamanho máximo de microlote do nosso GPT de 18 blocos em uma placa de 24 GiB com checkpointing por bloco e a perda em blocos, e meça a inclinação de memória por token e o tempo de passo no GPT de 2 blocos.
   :exlabel:`ex_mp-chunked-loss`

<!--en:3ec681b7-->
[Discussões](https://d2l.discourse.group/t/36790)

<!--en:8963bac5-->
Hierarquia de Memória, Precisão e Checkpointing<br>**orçamentos de parâmetros e ativações · precisão mista (`bf16`/`tf32`) · checkpointing de ativações · acumulação de gradientes**

<!--en:5ada6313-->
::: {.slide title="Um GPT de 1B de Parâmetros Ocupa 15 de 24 GiB Antes dos Dados"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:b2e03f3d-->
- **Estado fixo de parâmetros ($16N = 15.1\text{ GiB}$):** em um GPT de 18 blocos e 1B de parâmetros, pesos ($4N$), gradientes ($4N$) e momentos do Adam ($8N$) em `fp32` deixam apenas $8.9\text{ GiB}$ em uma RTX 4090 de $24\text{ GiB}$.

<!--en:f2c10b3e-->
- **Ativações por token ($\sim 3\text{--}4\text{ MiB/tok}$):** reter 18 blocos de ativações da passagem direta acomoda apenas **2–3 sequências** de $1{,}024$ tokens por microlote.

<!--en:e1cca555-->
- **Fechando a lacuna de lote:** atingir lotes globais de $0.5\text{M+}$ de tokens exige precisão mista, checkpointing de ativações e acumulação de gradientes.

<!--en:b4948744-->
::: {.slide title="Estado Fixo de Treinamento: 16 Bytes por Parâmetro no Adam"}

<!--en:689800b4-->
[Memória de Parâmetros]{.kicker}

<!--en:296a64c2-->
A memória ocupada pelos parâmetros do modelo, gradientes e estado do otimizador depende apenas da contagem de parâmetros $N$, da escolha do otimizador e da precisão — nunca do tamanho de lote:

<!--en:35341447-->
| Configuração de otimizador e precisão | Arrays armazenados por parâmetro | Bytes / parâm. | Estado do GPT de 1.01B |

<!--en:d1c7b31e-->
| **SGD simples (`float32`)** | Peso ($4\text{ B}$) + gradiente ($4\text{ B}$) | $8\text{ B}$ | $7.5\text{ GiB}$ |

<!--en:6effbed1-->
| **SGD + momento (`float32`)** | Peso + gradiente + velocidade ($4\text{ B}$) | $12\text{ B}$ | $11.3\text{ GiB}$ |

<!--en:2329f2cf-->
| **Adam / AdamW (`float32`)** | Peso + gradiente + 1º e 2º momentos ($8\text{ B}$) | **$16\text{ B}$** | **$15.1\text{ GiB}$** |

<!--en:fa514dd9-->
| **Adam, precisão mista (`bf16`)** | Os quatro em `fp32` ($16\text{ B}$) + cópia `bf16` do peso ($2\text{ B}$) | **$18\text{ B}$** | **$17.0\text{ GiB}$** |

<!--en:d32982ca-->
::: {.slide title="Ciclo de Vida das Ativações: Pico no Início da Passagem Reversa"}

<!--en:e4fb8700-->
[Memória de Ativações]{.kicker}

<!--en:ebadfbc5-->
- **Acumulação direta, liberação reversa:** cada camada na passagem direta guarda as ativações necessárias ao seu VJP reverso; durante a retropropagação, cada camada consome e libera suas ativações salvas à medida que materializa os gradientes dos parâmetros.

<!--en:4310cb60-->
- **Onde ocorre o pico de memória:** o total de memória alocada atinge seu máximo exatamente na **transição da perda da passagem direta para o início da passagem reversa**.

<!--en:6e9ca554-->
::: {.slide title="Três Regras de Diferenciação Governam as Ativações Salvas"}

<!--en:1bce2285-->
[Armazenamento para Retropropagação]{.kicker}

<!--en:dfccf841-->
- **Camada linear ($\mathbf{Y} = \mathbf{X}\mathbf{W}$):** precisa salvar a entrada $\mathbf{X}$ porque o gradiente dos pesos $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ multiplica por $\mathbf{X}$.

<!--en:104f3254-->
- **Não linearidade elemento a elemento ($\mathbf{y} = f(\mathbf{x})$):** salva $\mathbf{x}$ (ou $\mathbf{y}$) para avaliar a derivada $f'(\mathbf{x})$.

<!--en:30c8a8bb-->
- **Produto de Hadamard ($\mathbf{z} = \mathbf{p} \odot \mathbf{q}$):** salva **ambos** $\mathbf{p}$ e $\mathbf{q}$, razão pela qual a SwiGLU sozinha armazena quatro vetores ocultos ($\approx 10.7d$ valores/token).

<!--en:114f4d96-->
::: {.slide title="Contabilizando um Bloco Transformer: ~20d Valores por Token"}

<!--en:87933759-->
[Contagem por Token]{.kicker}

<!--en:e4ccda04-->
- **Normalizações e atenção ($8d\text{--}9d$):** duas RMSNorms + entradas residuais salvam $4d$, enquanto o FlashAttention fundido salva $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$ ($4d\text{--}5d$, evitando $T \times T$).

<!--en:48502b17-->
- **FFN SwiGLU ($\approx 10.7d$):** salva a porta $\mathbf{g}$, $\textrm{SiLU}(\mathbf{g})$, a expansão $\mathbf{u}$ e seu produto na largura $\frac{8}{3}d$, levando cada bloco a **$a \approx 18.7d\text{--}20d$** ($149\text{--}160\text{ KiB/tok}$ em `fp32`).

<!--en:637359c8-->
- **Cabeça de saída ($a_{\textrm{out}} + \Delta$):** normalização final, $V$ log-probabilidades em `fp32` ($212\text{ KiB/tok}$), mais qualquer excesso $\Delta$ que o pico medido apresente acima dessa contagem.

<!--en:a3355120-->
::: {.slide title="Verificando os Bytes Salvos: 18.7d por Bloco Fundido" only="pytorch"}

<!--en:d876201b-->
[Hook de Armazenamento do Autograd]{.kicker}

<!--en:13b32ee9-->
Ao anexar `torch.autograd.graph.saved_tensors_hooks` e tomar diferenças entre 1 e 2 sequências e entre 1 e 2 blocos, isolamos os bytes exatos salvos por token por um bloco ($a$) e pela cabeça de saída ($a_{\textrm{out}}$):

<!--en:7d0ef0b7-->
- **Correspondência exata com a teoria:** como o PyTorch executa `scaled_dot_product_attention`, `RMSNorm` e `F.silu` como kernels fundidos únicos, cada bloco armazena o mínimo teórico de **$18.7d = 149\text{ KiB/token}$**.

<!--en:637865ed-->
::: {.slide title="Verificando os Bytes Salvos: Resíduos Não Fundidos vs. XLA" only="jax"}

<!--en:89a2d393-->
[Contagem de Resíduos do VJP]{.kicker}

<!--en:517e7e7f-->
Inspecionar os resíduos brutos do VJP retornados por `jax.vjp` antes da compilação pelo XLA e subtrair entre 1 e 2 sequências e entre 1 e 2 blocos mede o consumo de resíduos não compilados:

<!--en:65ebe162-->
- **Por que `jax.vjp` bruto registra $29.0d$ ($232\text{ KiB/token}$):** como `nnx.RMSNorm` e `jax.nn.silu` são escritas em Python como expressões compostas elemento a elemento, seus intermediários internos aparecem na árvore VJP não compilada (o XLA posteriormente funde e recomputa muitos deles durante `jax.jit`).

<!--en:33097bb3-->
::: {.slide title="O Orçamento de Memória do Passo em uma GPU de 24 GiB"}

<!--en:0531592f-->
[Orçamento de Memória]{.kicker}

<!--en:fab1402d-->
Combinar o estado fixo de parâmetros ($16N$ bytes quando os gradientes persistem entre microlotes) com $L$ blocos de $a$ bytes/token e a cabeça de saída de $a_{\textrm{out}}$ bytes/token fornece o orçamento total de memória para $n$ tokens:

<!--en:082055f1-->
- **Piso fixo de parâmetros ($N = 1.01 \times 10^9$):** $16N = 15.1\text{ GiB}$, deixando apenas $M_{\textrm{GPU}} - 16N = \mathbf{8.9\text{ GiB}}$ para ativações e temporários da passagem reversa em uma RTX 4090 de $24\text{ GiB}$.

<!--en:2f073487-->
- **Contagem máxima de tokens por microlote ($L = 18$ blocos):** com $La + a_{\textrm{out}} \approx 2.8\text{--}4.3\text{ MiB/token}$, no máximo **$2{,}000\text{--}3{,}200$ tokens** (2 ou 3 sequências de comprimento $1{,}024$) cabem em um único microlote.

<!--en:2a7f20b3-->
- **Dobrando a profundidade para 36 blocos ($N = 1.92\text{B}$):** fixa $16N = 28.6\text{ GiB} > 24\text{ GiB}$ — nem sequer um único token cabe sem fragmentar o estado $16N$ entre múltiplas GPUs (§{sec_sharding}).

<!--en:6b60deb1-->
::: {.slide title="Pico de Memória Medido: O Excesso 8V da Entropia Cruzada" only="pytorch"}

<!--en:b0470c61-->
[Pico de Memória vs. Contagem]{.kicker}

<!--en:45ae52a1-->
Medir o pico real de memória (`torch.cuda.max_memory_allocated`) de $1{,}024$ a $8{,}192$ tokens em um GPT de 2 blocos revela um extra de $\Delta \approx 393\text{ KiB/token}$ acima da contagem de ativações salvas:

<!--en:71f36b1e-->
- **De onde vêm os $393\text{ KiB/token}$ extras:** bem no início de `backward()`, enquanto todas as ativações da passagem direta e as $V$ log-probabilidades salvas ainda estão ativas, a passagem reversa da entropia cruzada materializa dois tensores de gradiente `float32` de largura $V = 50{,}257$ (para log-probabilidades e logits: $2 \times 4V = 8V \approx 393\text{ KiB/token}$).

<!--en:7de684d1-->
::: {.slide title="Pico de Memória Planejado via memory_analysis() do XLA" only="jax"}

<!--en:b0470c61-2-->
[Pico de Memória vs. Contagem]{.kicker}

<!--en:733cae82-->
No JAX, o XLA planeja atribuições estáticas de buffers antecipadamente; consultar `compile().memory_analysis()` sobre marcadores `ShapeDtypeStruct` prevê o pico de memória sem alocar um único tensor na GPU:

<!--en:2d7f2cfb-->
- **O plano coincide com a contagem:** de $4{,}096$ a $8{,}192$ tokens, o pico planejado cresce cerca de $690\text{ KiB/token}$, o mesmo que os $692\text{ KiB}$ da contagem bruta do VJP ($2 \times 29d$ mais a cabeça de saída), de modo que $\Delta \approx 0$ e a contagem pode servir como orçamento.

<!--en:113f4caf-->
::: {.slide title="Linha do Tempo de Alocação nas Passagens Direta, Reversa e Passo" only="pytorch"}

<!--en:53e9a906-->
[Rastro do Alocador]{.kicker}

<!--en:2a61ecbb-->
Registrar cada evento do alocador com cache do CUDA ao longo de um passo do Adam em $4{,}096$ tokens permite visualizar o ciclo em dente de serra das ativações e gradientes:

<!--en:b969d80e-->
- **Três fases distintas:** a memória começa em $12N$ (pesos + dois momentos do Adam), sobe em degraus pelos blocos durante a **passagem direta**, atinge o pico nos logits e nos gradientes iniciais da perda na **passagem reversa**, desce à medida que as ativações são liberadas e aloca brevemente temporários durante o **passo do otimizador**.

<!--en:ea73696e-->
::: {.slide title="Precisão Mista: Estado Mestre em fp32 com Computação em bf16"}

<!--en:ecb40386-->
[Precisão Mista]{.kicker}

<!--en:51338541-->
- **Multiplicações lineares e de atenção em `bfloat16` ($2\text{ B}$):** dobram a vazão dos Tensor Cores para $165\text{ TFLOP/s}$ e reduzem o armazenamento de ativações por bloco em $\sim 40\%$.

<!--en:abc82dc4-->
- **Estado mestre e reduções em `float32` ($4\text{ B}$):** evitam que atualizações pequenas ($\eta g \sim 10^{-5}w$) arredondem para zero e preservam a acurácia de RMSNorm, conexões residuais e entropia cruzada.

<!--en:cbb7eb5b-->
- **Sem necessidade de escalonamento de perda:** o `bfloat16` compartilha o expoente de 8 bits do `float32` (faixa de $\sim 10^{\pm 38}$).

<!--en:701a8a6a-->
::: {.slide title="O bf16 Reduz Ativações do Bloco em 40%, mas Adiciona Estado 2N"}

<!--en:77e24226-->
[Precisão e Capacidade]{.kicker}

<!--en:d75918ce-->
Na precisão mista `bfloat16`, as duas entradas do fluxo residual por bloco permanecem em `float32` ($4\text{ B}$), enquanto os outros $18$ dos $\sim 20d$ vetores salvos caem para `bfloat16` ($2\text{ B}$), prevendo $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$ do tamanho das ativações do bloco em `float32`:

<!--en:3bad8630-->
- **Por que a capacidade total de tokens quase não cresce ($\sim 15\text{--}27\%$):** manter em cache cópias dos pesos em `bfloat16` durante o passo eleva a memória fixa de parâmetros de $16N = 15.1\text{ GiB}$ para $18N = 17.0\text{ GiB}$ (reduzindo a folga para ativações de $8.9 \to 7.0\text{ GiB}$), e as grandes log-probabilidades da perda em `float32` ($a_{\textrm{out}}$) não encolhem.

<!--en:58b27eb4-->
::: {.slide title="Ganho de Velocidade nos Tensor Cores: fp32 Escalar vs. tf32 vs. bf16"}

<!--en:3f095723-->
[Precisão e Vazão]{.kicker}

<!--en:c78cfbc1-->
A precisão mista é antes de tudo uma otimização de **velocidade**. Medir um passo do SGD de um MLP de 3 camadas e largura 8192 limitado por computação ($1.1 \times 10^{12}\text{ FLOPs/step}$; piso de computação de $13.3\text{ ms}$ a $82.6\text{ TFLOP/s}$ e $6.7\text{ ms}$ a $165.2\text{ TFLOP/s}$, mais $1.3\text{ ms}$ para a atualização do SGD em `fp32`) separa a execução em Tensor Cores dos operandos de 16 bits:

<!--en:46c13e10-->
- **`fp32` escalar $\to$ `tf32` em Tensor Cores ($\sim 1.5\times$):** mesmo teto teórico de $82.6\text{ TFLOP/s}$ e armazenamento de 32 bits, mas instruções matriciais nos Tensor Cores atingem $\sim 90\%$ de utilização contra $\sim 60\%$ nas ALUs escalares.

<!--en:7b5ae469-->
- **`tf32` em Tensor Cores $\to$ `bf16` ($1.5\text{--}1.75\times$):** o tempo de multiplicação de matrizes cai pela metade para $\sim 6.7\text{ ms}$, enquanto a atualização do SGD em `fp32` limitada por largura de banda ($1.3\text{ ms}$) e as conversões de pesos permanecem constantes.

<!--en:8a4c6133-->
::: {.slide title="Checkpointing de Ativações: Entradas O(L), um Bloco Ativo"}

<!--en:777658c7-->
[Checkpointing de Ativações]{.kicker}

<!--en:4bb996ef-->
- **Passagem direta:** armazena apenas a entrada em `fp32` em cada uma das $L = 18$ fronteiras de bloco ($18 \times 8\text{ KiB} = \mathbf{144\text{ KiB/tok}}$, abaixo de $2.7\text{ MiB/tok}$).

<!--en:014cd40b-->
- **Passagem reversa:** reexecuta a passagem direta do bloco $\ell$ logo antes da retropropagação pelo bloco $\ell$, mantendo apenas as ativações internas de **1 bloco** ($a$) vivas por vez por $\le 33\%$ de FLOPs extras.

<!--en:2fbd2f14-->
::: {.slide title="Capacidade de Tokens entre Precisão e Checkpointing"}

<!--en:c78a0932-->
[Comparação de Capacidade]{.kicker}

<!--en:d94f017b-->
Avaliar $M(n) \le 24\text{ GiB}$ para nosso GPT de 18 blocos e 1B de parâmetros mostra como o checkpointing transforma a capacidade de ativações:

<!--en:fc2624b9-->
- **Microlotes mais de $3\times$ maiores:** o checkpointing por bloco expande a capacidade de $\sim 2{,}800$ tokens para **$\sim 10{,}000\text{--}15{,}000$ tokens**.

<!--en:77c1f35c-->
- **Interação surpreendente:** sob checkpointing completo por bloco, o `bf16` comporta *menos* tokens do que o `fp32` porque seus $2N = 1.9\text{ GiB}$ extras de cópias de pesos em `bf16` (e, no PyTorch, uma camada de saída e perda maiores) superam o que o único bloco recomputado economiza.

<!--en:74dda592-->
::: {.slide title="Medindo o Checkpointing: 40 KiB/Token e +25% de Tempo"}

<!--en:38d4e3d0-->
[Benchmark de Checkpointing]{.kicker}

<!--en:da563da9-->
Em uma pilha de 4 blocos ($d = 2048$ em `float32`), o checkpointing armazena apenas as $4$ entradas dos blocos mais a saída final ($5 \times 4d = 40\text{ KiB/token}$):

<!--en:d9957b97-->
- **Armazenamento exato e sobrecarga modesta:** os bytes salvos caem exatamente para a previsão de $40\text{ KiB/token}$, o pico de memória cai acentuadamente e o tempo de passo aumenta em apenas **$\sim 25\%$** (abaixo do limite de $33\%$ de FLOPs porque kernels reversos fundidos absorvem a recomputação elemento a elemento).

<!--en:c9c4191c-->
::: {.slide title="Recomputação Seletiva e Perda de Entropia Cruzada em Blocos"}

<!--en:7c61c4c7-->
[Recomputação Direcionada]{.kicker}

<!--en:1d050890-->
Uma vez que o checkpointing por bloco reduz todos os 18 blocos a $144\text{ KiB/token}$, dois refinamentos atacam os gargalos restantes:

<!--en:ab201ab3-->
- **Recomputação seletiva (Korthikanti et al., 2022):** multiplicações de matrizes consomem a maior parte dos FLOPs de um bloco, enquanto operações elemento a elemento (a porta ativada e o produto de $\sim 5d$ da SwiGLU, ou pontuações de atenção $T \times T$ não fundidas) consomem a maior parte dos seus bytes de ativação. Manter em cache as saídas de `mm` e recomputar apenas operações elemento a elemento baratas economiza memória significativa por quase zero FLOPs extras.

<!--en:5e1bf855-->
- **Projeção de saída e perda de entropia cruzada em blocos:** como os logits de saída e a perda ($a_{\textrm{out}} + \Delta \approx 605\text{ KiB/token}$) agora usam **$4\times$ mais memória por token do que todos os 18 blocos com checkpoint combinados**, avaliar a projeção de saída e a entropia cruzada em blocos de $1{,}024$ tokens dentro de um checkpoint elimina o pico de largura $V$ por apenas $2dV / (6N) \approx 3\%$ de FLOPs extras.

<!--en:8a2795f9-->
::: {.slide title="Acumulação de Gradientes e a Sobrecarga de Tráfego 2I*/n"}

<!--en:21a8cff2-->
[Acumulação de Gradientes]{.kicker}

<!--en:81c1314d-->
- **Alcançando grandes lotes globais ($B_{\textrm{global}} = m\,B_{\textrm{micro}}$):** soma $\frac{1}{m}\nabla\mathcal{L}_i$ ao longo de $m$ microlotes sequenciais de $n$ tokens antes de executar um único passo do Adam.

<!--en:22c48356-->
- **O imposto de tráfego $2I^*/n$:** cada microlote lê os gradientes antigos ($4N$), os gradientes novos ($4N$) e grava sua soma ($4N$); use sempre o maior microlote $n$ que couber sem checkpointing extra.

<!--en:daa4fdef-->
::: {.slide title="Medindo a Acumulação: Pico Reduzido pela Metade, Gradientes Exatos"}

<!--en:0f3f0df9-->
[Benchmark de Acumulação]{.kicker}

<!--en:e15ef5d1-->
Dividir $4{,}096$ tokens no nosso GPT de 2 blocos em $m = 4$ microlotes de $1{,}024$ tokens reproduz exatamente o gradiente do lote completo enquanto reduz a memória de ativações em quatro vezes:

<!--en:b4997332-->
- **Pico de memória e tempo de passo:** o pico de memória acima dos pesos cai aproximadamente pela metade (para o buffer persistente de gradientes de $4N = 0.77\text{ GiB}$ mais $1{,}024$ tokens de ativações), e o tempo de passo aumenta em $\sim 10\text{--}18\%$, conforme previsto por $2I^*/n$.

<!--en:e7c89f71-->
::: {.slide title="Teste de Conceitos: Orçamentos de Memória, Remat e Acumulação"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:8ad5e826-->
Aplique as fórmulas de memória e tempo desta seção a duas questões de projeto para o GPT de 18 blocos e 1B de parâmetros ($d = 2048$, ponto de crista `bf16` $I^* = 164\text{ FLOP/byte}$):

<!--en:65729c2b-->
1. Suponha um lote global desejado de $524{,}288$ tokens em uma RTX 4090 de $24\text{ GiB}$ em `bfloat16`. Microlotes de **2 sequências** ($n = 2{,}048$ tokens, $m = 256$) cabem *sem* checkpointing, enquanto **4 sequências** ($n = 4{,}096$ tokens, $m = 128$) exigem checkpointing por bloco ($\sim 25\%$ de sobrecarga de recomputação). Qual receita conclui o passo global mais rápido?

<!--en:d974a683-->
2. A $6N\text{ FLOPs/token}$ e pico de $165\text{ TFLOP/s}$, qual é o tempo mínimo de computação de um passo global de $524{,}288$ tokens em uma única RTX 4090?

<!--en:557b98b6-->
**Respostas:**

<!--en:e453d95f-->
1. **2 sequências sem checkpointing ($m = 256$) é mais rápido:** sua sobrecarga do acumulador é $\frac{2 I^*}{n} = \frac{2 \times 164}{2048} \approx \mathbf{16\%}$, enquanto 4 sequências com checkpointing pagam $8\%$ de sobrecarga do acumulador mais $\sim 25\%$ de recomputação ($\approx \mathbf{33\%}$ de sobrecarga total). Nunca ative o checkpointing se um microlote suficientemente grande já couber.

<!--en:7b26f5c7-->
2. **$6 \times (1.01 \times 10^9) \times 524{,}288 \approx 3.18 \times 10^{15}\text{ FLOPs/step}$**, levando pelo menos **$\ge 19.2\text{ s/step}$** a $100\%$ do pico ($\sim 22\text{ s}$ com acumulação), ou mais de 25 dias para $100{,}000$ passos. Uma GPU comporta o passo, mas concluir o treinamento exige múltiplas GPUs.

<!--en:1dfabcaf-->
::: {.slide title="Resumo: Decomposição de Memória e Técnicas de Otimização"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:72bbff5b-->
| Técnica / componente | Efeito na memória do passo $M(n)$ | Custo de tempo / computação | Quando usar |

<!--en:902599cc-->
| **Estado fixo do Adam** | $16N\text{ B}$ (`fp32`), $18N\text{ B}$ (`bf16`) | Fixo por passo | Parâmetros de referência + gradiente + 2 buffers de momento |

<!--en:588f79c8-->
| **Ativações do bloco ($a$)** | $\approx 20d$ valores/token ($160\text{ KiB}$ `fp32`) | Passagens direta/reversa de referência | Entradas lineares ($4d$) + atenção ($4d$) + SwiGLU ($11d$) |

<!--en:2615a70a-->
| **Precisão mista `bf16`** | Ativações do bloco $\times 0.6$, estado $+2N$ | **$1.5\text{--}1.75\times$ mais rápido** | Sempre em GPUs com Tensor Cores (sem escalonamento de perda) |

<!--en:d473abf8-->
| **Checkpointing por bloco** | Armazenamento dos blocos $La \to L \cdot 4d + a$ | $+25\text{--}33\%$ no tempo de passo | Quando um microlote útil $n$ não cabe em $M_{\textrm{GPU}}$ |

<!--en:a178e4a6-->
| **Entropia cruzada em blocos** | Elimina pico $a_{\textrm{out}} + 8V$ de largura $V$ | $+3\%$ de FLOPs ($2dV$) | Quando o vocabulário $V$ domina a memória com checkpoint |

<!--en:a3500e18-->
| **Acumulação de gradientes** | Executa $B_{\textrm{global}} = m \, B_{\textrm{micro}}$ em $M(B_{\textrm{micro}})$ | $+\frac{2I^*}{n}$ de tráfego do acumulador | Para atingir grandes lotes globais em GPUs limitadas |
