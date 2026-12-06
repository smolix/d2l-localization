<!--en:21ed8922-->
# O Custo da Atenção

<!--en:16f930dc-->
Modelos de linguagem de contexto longo processam dezenas ou centenas de milhares de tokens em uma única passagem. Como a autoatenção densa avalia uma pontuação para cada par de posições, tanto sua aritmética quanto seu consumo ingênuo de memória crescem quadraticamente com o comprimento da sequência $n$. Em $n = 8{,}192$, uma única cabeça avalia $6.7 \times 10^7$ pares consulta–chave (256 MiB em float32).

<!--en:c0082157-->
Durante vários anos, supôs-se amplamente que memória $O(n^2)$ fosse um custo inevitável da atenção exata. Então :citet:`Rabe.Staats.2021` demonstraram — baseando-se no algoritmo de *softmax online* de :citet:`Milakov.Gimelshein.2018` — que a atenção exata nunca exige materializar a matriz de pontuações $n \times n$, e o *FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` transformou o softmax online em blocos (tiled) em um kernel de GPU ciente de E/S que é ao mesmo tempo mais rápido que a atenção ingênua e linear em memória.

<!--en:48391ea4-->
Esta seção conta os FLOPs e a memória da atenção densa, mede seu desempenho em uma GPU, deduz o softmax online em blocos e compara uma implementação em fatias (chunked) e kernels fundidos de FlashAttention contra a materialização ingênua da matriz.

<!--en:7029e66f-->
## Tempo e Memória Quadráticos

<!--en:6450278a-->
### Contando FLOPs

<!--en:dfc24cb3-->
Para uma camada de autoatenção multicabeça de largura $d$ com $H$ cabeças de largura $d_h = d/H$ sobre $n$ tokens, a contagem de complexidade multicabeça (:numref:`sec_multihead-attention`) somada ao softmax por linha fornece

<!--en:9cb0e42f-->
O termo quadrático $4n^2 d$ ($2n^2 d_h$ para $\mathbf{Q}\mathbf{K}^\top$ e $2n^2 d_h$ para $\mathbf{A}\mathbf{V}$ ao longo das $H$ cabeças) ultrapassa o termo linear de projeção $8nd^2$ assim que $n > 2d$. Para o GPT-2 small ($d = 768$, $n =
1{,}024$), as projeções ainda dominam; para um modelo com $d = 4{,}096$ em $n = 131{,}072$, temos $n / (2d) = 16$, de modo que o cálculo de pontuações e a mistura exigem $16\times$ mais FLOPs do que as projeções da atenção (e cerca de $5\times$ mais do que o bloco inteiro do transformer quando se inclui a rede feed-forward do :numref:`chap_transformers`, o que desloca o ponto de cruzamento do bloco para $n \approx 6d$).

<!--en:48a706c9-->
### Contando Memória

<!--en:edae7f4e-->
Em contextos longos, a memória costuma tornar-se o gargalo antes da aritmética. Uma implementação ingênua materializa tanto a matriz de pontuações $n \times n$ quanto sua matriz de pesos do softmax $n \times n$, consumindo $8n^2$ bytes por cabeça e sequência em float32 (contra $O(nd)$ para as projeções). Para uma cabeça de largura $d_h = 64$ em $n = 8{,}192$, $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ ocupam juntos apenas 6 MiB, enquanto os dois buffers $n \times n$ consomem 512 MiB; em $n =
131{,}072$, uma única matriz de atenção em float32 exigiria 64 GiB. Durante o treinamento, salvar os pesos de atenção em todas as 12 camadas e 12 cabeças do GPT-2 small em $n = 8{,}192$ exigiria $144 \times 256\textrm{ MiB} = 36\textrm{
GiB}$ por sequência.

<!--en:d44239df-->
Verificamos o consumo temporário de $8n^2$ bytes em uma cabeça float32 ($d_h = 64$) usando `d2l.peak_memory` (:numref:`sec_use_gpu`):

<!--en:2eb22e82-->
Avaliar `d2l.peak_memory(attention, Q, Q, Q)` nos comprimentos de sequência $n \in \{2048, 4096, 8192, 16384\}$ confirma que cada duplicação de $n$ quadruplica a alocação de memória temporária, exatamente de acordo com $8n^2$ bytes:

<!--en:5a6686fd-->
### Medindo o Tempo

<!--en:ade9406e-->
Cronometrar a mesma passagem direta com `d2l.Benchmark` (:numref:`sec_use_gpu`) confirma o crescimento quadrático do tempo de execução assim que $n$ é grande o bastante para amortizar a latência de lançamento dos kernels ($n \ge 8{,}192$):

<!--en:046ed865-->
## Atenção Exata sem a Matriz

<!--en:58795325-->
### Softmax Online em Blocos

<!--en:9e4ecd91-->
À primeira vista, o denominador do softmax $\sum_{j'} \exp(a_{j'})$ e o máximo da linha para estabilidade numérica $\max_{j'} a_{j'}$ (:numref:`subsec_softmax-implementation-revisited`) parecem exigir todas as $n$ pontuações antes que qualquer valor possa ser ponderado. O *softmax online* :cite:`Milakov.Gimelshein.2018` evita essa exigência de duas passagens processando as chaves em blocos de tamanho $c$ e mantendo três estatísticas acumuladas por consulta: a pontuação máxima corrente $m$, a soma corrente do denominador $s =
\sum_j e^{a_j - m}$ e o acumulador de saída não normalizado $\mathbf{o} =
\sum_j e^{a_j - m} \mathbf{v}_j$.

<!--en:020f3bc1-->
Quando chega um novo bloco de pontuações $\{a_j\}$ e valores $\{\mathbf{v}_j\}$, atualizar o máximo corrente para $m' = \max(m, \max_j a_j)$ exige reescalar a soma $s$ e a saída $\mathbf{o}$ acumuladas anteriormente por $e^{m - m'}$:

<!--en:fad3f39b-->
Por exemplo, se o bloco 1 tem pontuações $(1, 3)$, então $m = 3$ e $s = e^{-2} +
e^0 \approx 1.135$. Se o bloco 2 tem pontuações $(5, 2)$, o novo máximo é $m' =
5$, de modo que a soma do bloco 1 é reescalada por $e^{3 - 5} = e^{-2}$ e acrescida de $e^{5 - 5} + e^{2 - 5}$, resultando em $s' = e^{-4} + e^{-2} + e^0 + e^{-3}
\approx 1.203$ — valor idêntico ao denominador padrão do softmax calculado conhecendo-se de antemão o máximo global $5$. Após o bloco final, $\mathbf{o} / s$ é igual a $\mathrm{softmax}(\mathbf{a})\mathbf{V}$ a menos de arredondamentos de ponto flutuante, mantendo apenas uma única faixa de pontuações $n \times c$ na memória por vez (:numref:`fig_online-softmax`, :cite:`Rabe.Staats.2021`).

<!--en:0bf51322-->
![O softmax online processa a matriz de pontuações um bloco de chaves por vez. Das pontuações, apenas a faixa atual $n \times c$ fica na memória, ao lado dos máximos, somas e saídas correntes $\mathbf{m}, \mathbf{s}, \mathbf{O}$ de todas as consultas; a matriz completa $n \times n$ nunca é armazenada.](../img/mdl-attention-online-softmax.svg)

<!--en:c31639d0-->
### Uma Implementação em Fatias

<!--en:9d2dadf5-->
Comparamos `causal_attention` de matriz completa contra `chunked_attention`, que percorre blocos de chave–valor de largura `chunk_size=512` usando a :eqref:`eq_online-softmax` (inicializando $m$ e mascarando posições futuras com `finfo(dtype).min` para evitar $-\infty - (-\infty) = \mathrm{NaN}$ quando um bloco inteiro sofre mascaramento causal; veja o Exercício :exref:`ex_attention-at-scale-running-maximum`d).

<!--en:06220664-->
`chunked_attention` coincide com `causal_attention` até a precisão float32 ($\sim
10^{-6}$) enquanto reduz o pico de memória de $O(n^2)$ para $O(nc)$:

<!--en:2275195b-->
Comparar `d2l.peak_memory` em $n \in \{2048, 4096, 8192, 16384\}$ verifica que `chunked_attention` substitui a curva quadrática de memória $O(n^2)$ de `causal_attention` por um escalonamento linear $O(nc)$:

<!--en:764ff8bd-->
### Tráfego de Memória e Kernels Fundidos

<!--en:d72194f6-->
As unidades de computação de uma GPU executam aritmética matricial ordens de grandeza mais rápido do que sua memória de dispositivo fora do chip consegue transferir dados (por exemplo, em uma RTX 4090, $\sim 165$ TFLOP/s em float16 contra $\sim 1$ TB/s de largura de banda de memória; veja o :numref:`chap_performance`). Placas de data center constroem essa memória com memória de alta largura de banda (HBM), e a RTX 4090 com GDDR6X. Seguimos o artigo do FlashAttention e escrevemos HBM para designar a memória do dispositivo de qualquer um dos dois tipos. A atenção ingênua é *limitada por largura de banda de memória*: ela grava a matriz de pontuações $n \times n$ na HBM, lê essa matriz de volta para o softmax, grava os pesos $n \times n$ na HBM e torna a lê-los para multiplicar por $\mathbf{V}$ — movendo $4n^2$ valores em ponto flutuante pela HBM com baixa intensidade aritmética (Exercícios :exref:`ex_attention-at-scale-arithmetic-intensity` e :exref:`ex_attention-at-scale-tiled-traffic`). Como um laço em Python como `chunked_attention` ainda lança kernels separados na GPU que leem e gravam cada faixa $n \times c$ na HBM, ele reduz a alocação de pico de memória sem reduzir o tráfego total na HBM.

<!--en:ed6b492c-->
O *FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` divide tanto as consultas quanto as chaves em blocos (tiles) para que cada bloco de pontuações e suas estatísticas correntes $(m, s, \mathbf{o})$ residam inteiramente na rápida SRAM dentro do chip ao longo de todo o laço, sem jamais tocar a HBM. Na passagem reversa, em vez de salvar pesos de atenção $n \times n$, a passagem direta armazena apenas o log-normalizador escalar $\ell = m + \log s$ por consulta (memória $O(n)$) e recalcula os blocos de pontuações dentro do chip durante a retropropagação.

<!--en:2713da21-->
Comparamos o desempenho do kernel fundido de FlashAttention fornecido pelo framework contra `causal_attention` em $B = 2$ sequências, $H = 8$ cabeças, $d_h = 64$ e $n = 8{,}192$ em float16. Incluir uma execução fundida sem máscara separa o ganho de velocidade pelo corte do tráfego $O(n^2)$ na HBM do ganho de $\sim 1.5\times$ obtido ao pular os blocos causais triangulares superiores:

<!--en:65dda751-->
O kernel fundido é `F.scaled_dot_product_attention`.

<!--en:2eb60036-->
O kernel fundido é `jax.nn.dot_product_attention` com `implementation='cudnn'`.

<!--en:68692f2e-->
O kernel fundido reduz a memória temporária de $\sim 4$ GiB ($16 \cdot 4n^2$ bytes) para um pequeno múltiplo da saída de 16 MiB e executa várias vezes mais rápido, próximo à vazão matricial de pico da GPU. Mesmo com kernels fundidos, contudo, a atenção exata ainda realiza $\Theta(n^2 d)$ operações aritméticas; alcançar complexidade de tempo linear exige alterar o próprio mecanismo de atenção (:numref:`sec_windowed-linear-attention`).

<!--en:30ac03ff-->
## Resumo

<!--en:4277568f-->
A autoatenção densa exige $8nd^2 + 4n^2d$ FLOPs por camada, de modo que seu trabalho quadrático de pontuação e mistura ultrapassa as projeções lineares assim que $n > 2d$. Pior ainda, materializar as matrizes $n \times n$ de pontuações e de pesos aloca $8n^2$ bytes por cabeça em float32 e torna a atenção ingênua limitada pela largura de banda de memória em GPUs modernas. O softmax online elimina ambos os buffers $n \times n$ sem aproximação ao processar as chaves em blocos e manter um máximo corrente $m$, um normalizador $s$ e um acumulador de valores $\mathbf{o}$ cujas somas parciais são reescaladas por $e^{m - m'}$ sempre que $m$ aumenta. O FlashAttention funde essa recorrência em blocos dentro da rápida SRAM no chip, reduzindo a memória fora do chip para $O(n)$ e alcançando acelerações de várias vezes em tempo real, tudo isso preservando a atenção exata e sua contagem aritmética $\Theta(n^2 d)$.

<!--en:2294243a-->
## Exercícios

<!--en:bb716442-->
1. **Softmax online à mão.** Uma consulta encontra quatro chaves em dois blocos de dois. Suas pontuações são $(0, 2)$ no primeiro bloco e $(1, 3)$ no segundo, e os valores são os números $1, 2$ no primeiro bloco e $3, 4$ no segundo.
    1. Aplique a :eqref:`eq_online-softmax` bloco a bloco, partindo de $m = -\infty$, $s = 0$ e $o = 0$. Registre $m$, $s$ e $o$ após cada bloco e divida para obter a saída.
    1. Calcule diretamente os quatro pesos do softmax e verifique que produzem a mesma saída.
    1. Após o último bloco, forme $\ell = m + \log s$ e recalcule cada um dos quatro pesos como $e^{a_j - \ell}$ apenas a partir de sua pontuação. Verifique que coincidem com os pesos do item anterior e somam um, e explique por que a passagem reversa de um kernel fundido pode guardar $\ell$ em vez de $m$ e $s$.

<!--en:c6f562c4-->
1. [code] **O máximo corrente.** Remova o máximo corrente de `chunked_attention`, de modo que o estado acumule somas diretas de $e^{a_j}$. Execute o resultado com $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ e o estado $s$, $\mathbf{O}$ em float16, sobre consultas multiplicadas por um fator de $10$.
    1. Antes de executar, calcule o maior expoente $x$ para o qual $e^x$ é finito em float16 e estime a fração de pontuações reescaladas que o ultrapassam quando consultas e chaves de largura $64$ têm elementos normais padrão independentes.
    1. Execute a função modificada e informe em qual operação aparece o primeiro valor infinito ou indefinido.
    1. Explique por que carregar $m$ limita todo expoente por zero. Um termo $e^{a_j - m'}$ menor do que o menor número positivo em float16 arredonda para zero. Limite superiormente a contribuição total de tais termos para $s$, em relação ao termo da maior pontuação, para uma linha de $n$ chaves.
    1. `chunked_attention` inicializa $m$ com o valor finito mais negativo do tipo de dados e mascara pontuações com o mesmo valor. Tome $n = 2c$ para blocos de $c$ chaves e faça o laço visitar os dois blocos de chaves em ordem inversa, de modo que toda pontuação do primeiro bloco visitado seja mascarada para uma consulta do primeiro bloco. Rastreie $m$, $s$ e $\mathbf{O}$ para essa consulta ao longo de ambas as iterações e mostre que a saída final continua exata.
   :exlabel:`ex_attention-at-scale-running-maximum`

<!--en:e5f155a7-->
1. **Fusão de estados parciais.** Fixe uma consulta com pontuações $a_j$ e valores $\mathbf{v}_j$. Para um conjunto $B$ de chaves, chame a tripla $(m_B, s_B,
   \mathbf{o}_B)$ que a :eqref:`eq_online-softmax` produz apenas a partir das chaves em $B$ de estado parcial de $B$, de modo que $\mathbf{o}_B / s_B$ seja a saída de atenção restrita a $B$.
    1. Deduza o estado parcial de $B \cup B'$ para conjuntos disjuntos $B$ e $B'$ a partir dos dois estados parciais, e mostre que a :eqref:`eq_online-softmax` é o caso particular em que $B'$ é um único bloco.
    1. Mostre que essa fusão é associativa e comutativa. Conclua que os blocos de chaves podem ser processados em qualquer ordem — ou em paralelo e fundidos em uma árvore de profundidade $\lceil \log_2 (n/c) \rceil$ para blocos de $c$ chaves — e explique por que isso importa quando uma única consulta atende a um cache longo durante a geração.
    1. Substitua o par $(m_B, s_B)$ pelo único número $\ell_B = m_B +
       \log s_B$ e a tripla por $(\ell_B, \bar{\mathbf{o}}_B)$ com $\bar{\mathbf{o}}_B = \mathbf{o}_B / s_B$. Expresse os valores fundidos $\ell$ e $\bar{\mathbf{o}}$ nesses termos e mostre que $\bar{\mathbf{o}}$ é uma combinação convexa de $\bar{\mathbf{o}}_B$ e $\bar{\mathbf{o}}_{B'}$ cujos pesos dependem apenas de $\ell_B$ e $\ell_{B'}$.

<!--en:98279925-->
1. **Intensidade aritmética da atenção.** Considere uma cabeça com $n$ consultas e chaves de largura $d_h$ e valores de largura $d_v$. Seus dois produtos matriciais, $\mathbf{Q}\mathbf{K}^\top$ e o produto dos pesos por $\mathbf{V}$, custam $2n^2 d_h$ e $2n^2 d_v$ operações de ponto flutuante, e o softmax custa algumas operações por pontuação.
    1. Suponha que a matriz de pontuações seja gravada na memória uma vez e lida uma vez pelo softmax, cuja saída é gravada uma vez e lida uma vez pelo produto pelos valores, tudo em precisão simples. Conte os bytes movidos por essas quatro passagens, bem como pela leitura de $\mathbf{Q}$, $\mathbf{K}$, $\mathbf{V}$ e pela escrita da saída.
    1. Desprezando a aritmética do softmax, forme a razão entre operações e bytes e tome $n \to \infty$ com $d_h$ e $d_v$ fixos. Mostre que o limite é $(d_h + d_v)/8$ e indique como a aritmética do softmax o altera.
    1. Refaça o limite para entradas e pontuações em formato de 16 bits. Tome a vazão em 16 bits e a largura de banda de memória de uma H100 ou de uma B200 da :numref:`tab_gpu_specs`, calcule a razão de operações por byte e decida se a atenção com $d_h = d_v = 64$ é limitada pela aritmética ou pelo tráfego de memória nessa GPU.
   :exlabel:`ex_attention-at-scale-arithmetic-intensity`

<!--en:54636535-->
1. **Tráfego de um escalonamento em blocos.** ● Pelo Exercício :exref:`ex_attention-at-scale-arithmetic-intensity`a, a camada ingênua move $4n^2$ valores em ponto flutuante de e para a memória principal além dos termos lineares em $n$, uma vez que a matriz de pontuações e a matriz de pesos são, cada uma, gravadas uma vez e lidas uma vez. Ignore todo tráfego que seja linear em $n$.
    1. Suponha que `chunked_attention` execute uma operação por vez, cada uma lendo suas entradas da memória principal e gravando sua saída de volta. Conte, como funções de $n$, $c$ e $d_h$, os valores em ponto flutuante movidos para as faixas de pontuações, os valores movidos para $\mathbf{Q}$ e para o acumulador $\mathbf{O}$, e o número de operações lançadas. Quais dessas quantidades o fatiamento reduz em relação à camada ingênua?
    1. Um kernel fundido, em vez disso, mantém um bloco de $b$ consultas, seu acumulador de saída e um bloco de $b$ chaves e outro de $b$ valores em uma memória rápida de $M$ floats, de modo que $4bd_h \leq M$; as pontuações de um bloco e os valores correntes de $m$ e $s$ também permanecem na memória rápida. Ele carrega cada bloco de consultas uma vez, transmite todos os blocos de chaves e valores por ele e grava cada bloco de saída uma vez. Mostre que seu tráfego além dos termos lineares é de $2n^2 d_h / b$ floats e que o maior bloco admissível resulta em $\Theta(n^2 d_h^2 / M)$, a cota que :citet:`Dao.Fu.Ermon.ea.2022` provam para o FlashAttention.
    1. Calcule a razão entre o tráfego fundido e o tráfego ingênuo para $d_h \in \{64, 128, 256\}$ com $M = 2^{16}$, e indique como a largura da cabeça limita o benefício da blocagem.
   :exlabel:`ex_attention-at-scale-tiled-traffic`

<!--en:57c95bb8-->
[Discussões](https://d2l.discourse.group/t/36772)

<!--en:68620334-->
Atenção em Escala: Largura de Banda de Memória, Softmax Online e FlashAttention<br>**escalonamento quadrático de FLOPs e memória · intensidade aritmética · softmax online em blocos · blocagem em SRAM · FlashAttention**

<!--en:c754923b-->
::: {.slide title="Por Que a Atenção de Contexto Longo Esbarra na Memória"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:bcbffd69-->
- **Consumo temporário quadrático ($8n^2$ bytes/cabeça em FP32):** materializar as matrizes $n \times n$ de pontuações e de pesos do softmax consome $8\text{ MiB}$ em $n = 1{,}024$, $512\text{ MiB}$ em $n = 8{,}192$ e **$128\text{ GiB}$ por cabeça** em $n = 131{,}072$.

<!--en:c300a3a8-->
- **Multiplicador no treinamento:** salvar os pesos em todas as $144$ cabeças do GPT-2 small em $n = 8{,}192$ exige $36\text{ GiB}$ por sequência.

<!--en:f28faad3-->
- **O avanço decisivo:** o softmax online (Milakov & Gimelshein, 2018; Rabe & Staats, 2021) e o **FlashAttention** (Dao et al., 2022) calculam a atenção *exata* em **memória $O(n)$**.

<!--en:b965d9fe-->
::: {.slide title="Contando FLOPs: Quando as Pontuações Ultrapassam as Projeções"}

<!--en:a6091560-->
[Escalonamento Aritmético]{.kicker}

<!--en:2c16ea03-->
- **Decomposição de FLOPs por camada:**
  $$\textrm{FLOPs} = 8 n d^2 + 4 n^2 d + O(H n^2)$$

<!--en:117c16eb-->
- **A razão de cruzamento:** dividir o trabalho quadrático de pontuação e mistura ($4n^2d$) pelo trabalho linear de projeção ($8nd^2$) resulta em $n / (2d)$.

<!--en:d13ad3d5-->
- **Contextos curtos vs. longos:** em $d = 768, n = 1{,}024$, as projeções dominam ($n/2d = 0.67$); em $d = 4{,}096, n = 131{,}072$, calcular pontuações e misturar na atenção custa **$16\times$** mais FLOPs do que todas as projeções somadas.

<!--en:09b52f6b-->
::: {.slide title="Contando Memória: O Consumo Temporário de 8n² Bytes"}

<!--en:4c20aac5-->
[Alocação de Memória]{.kicker}

<!--en:743f1884-->
Por que a atenção ingênua aloca $8n^2$ bytes de memória temporária por cabeça em `float32`?

<!--en:ae373635-->
- **Duas materializações $n \times n$:** `scores = Q @ K.T / sqrt(d_h)` aloca $4n^2$ bytes, e `softmax(scores)` aloca um segundo buffer de $4n^2$ bytes para os pesos antes de multiplicar por `V`.

<!--en:14e5ccac-->
- **As entradas são minúsculas em comparação:** em $n = 8{,}192, d_h = 64$, os tensores de entrada $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ ocupam apenas $3 \times 8{,}192 \times 64 \times 4\text{ B} = 6\text{ MiB}$, enquanto os dois buffers $n \times n$ consomem **$512\text{ MiB}$** ($85\times$ maiores).

<!--en:fc378388-->
::: {.slide title="Medindo Memória e Tempo de Execução Quadráticos em uma GPU"}

<!--en:05c5a477-->
[Benchmarks Empíricos]{.kicker}

<!--en:25e85e8e-->
Medir o pico de memória temporária (`d2l.peak_memory`) e o tempo real de execução (`d2l.Benchmark`) em uma única cabeça `float32` ($d_h = 64$) confirma o consumo exato de $8n^2$ bytes e um salto de $4\times$ no tempo a cada duplicação de $n$ quando $n \ge 8{,}192$:

<!--en:8f6533fb-->
::: {.slide title="Por Que o Softmax Ingênuo Parece Exigir Duas Passagens"}

<!--en:04fd6f49-->
[O Gargalo das Duas Passagens]{.kicker}

<!--en:28225dbf-->
- **Duas estatísticas globais necessárias:** o softmax estável padrão requer o máximo global da linha $m = \max_j a_j$ e o denominador $s = \sum_j \exp(a_j - m)$ antes de ponderar qualquer valor $\mathbf{v}_j$.

<!--en:6042461a-->
- **Por que precisamos manter $m$?** Sem subtrair $m$, $\exp(a_j)$ sofre estouro numérico em `float16` acima de $a_j \approx 11.09$ e em `float32` acima de $a_j \approx 88.7$.

<!--en:51bfce1e-->
- **A ideia online:** processe as chaves em blocos e *reescale* as somas correntes sempre que um novo bloco contiver um máximo maior $m' > m$.

<!--en:61aea113-->
::: {.slide title="Deduzindo o Softmax Online em Blocos"}

<!--en:3fefa837-->
[Recorrência do Softmax Online]{.kicker}

<!--en:1080ebdb-->
- **Três estatísticas correntes por consulta:** máximo corrente $m$, soma não normalizada $s = \sum_j e^{a_j - m}$ e saída não normalizada $\mathbf{o} = \sum_j e^{a_j - m}\mathbf{v}_j$.

<!--en:fd64fed4-->
- **Regra de atualização por bloco:**
  $$m' = \max\!\big(m, \max_j a_j\big), \quad s' = s\,e^{m - m'} + \sum_j e^{a_j - m'}$$
  $$\mathbf{o}' = \mathbf{o}\,e^{m - m'} + \sum_j e^{a_j - m'}\mathbf{v}_j$$

<!--en:3c47feb3-->
- **Saída exata:** após todos os blocos, $\mathbf{o} / s = \mathrm{softmax}(\mathbf{a})\mathbf{V}$.

<!--en:93cef56d-->
::: {.slide title="Exemplo Resolvido: Softmax Online em Dois Blocos"}

<!--en:2d3436d4-->
[Rastreamento Numérico Passo a Passo]{.kicker}

<!--en:01f5d34b-->
- **Bloco 1 (pontuações $1, 3$):** define $m_1 = 3$ e $s_1 = e^{-2} + e^0 \approx 1.1353$.

<!--en:e9ce6919-->
- **Bloco 2 (pontuações $5, 2$):** atualiza o máximo para $m_2 = \max(3, 5) = 5$, reescala $s_1$ por $e^{3-5} = e^{-2}$ e soma $e^0 + e^{-3}$ para chegar a $s_2 \approx 1.2034$.

<!--en:cc2c9131-->
- **Associativo e comutativo:** processar o Bloco 2 antes do Bloco 1 mantém $m = 5$ ($e^{m-m'} = 1$) e produz exatamente a mesma soma $1.2034$.

<!--en:2e6d6ac2-->
::: {.slide title="Visualizando a Memória em Faixas do Softmax Online"}

<!--en:3e8c1625-->
[Memória de Trabalho Linear]{.kicker}

<!--en:484eb9dd-->
- **Uma faixa por vez:** em vez de materializar a matriz de pontuações $n \times n$, mantemos apenas uma faixa de pontuações $n \times c$ para o bloco atual de $c$ chaves.

<!--en:928ee460-->
- **Estado corrente por consulta:** ao lado da faixa, armazenamos $\mathbf{m} \in \mathbb{R}^{n \times 1}$, $\mathbf{s} \in \mathbb{R}^{n \times 1}$ e $\mathbf{O} \in \mathbb{R}^{n \times d_v}$ ($O(n d_v)$ valores em ponto flutuante no total).

<!--en:3b03e140-->
- **Redução de memória:** o pico de memória das pontuações cai de $O(n^2)$ para $O(nc)$, que é **linear em $n$** para um tamanho de bloco $c$ fixo.

<!--en:aa244c06-->
![O softmax online varre uma faixa n × c pelos blocos de chaves enquanto atualiza m, s e O.](../img/mdl-attention-online-softmax.svg){.nostretch width=100%}

<!--en:4bd9c37f-->
::: {.slide title="Implementando a Atenção Causal em Fatias"}

<!--en:a4fbb6b9-->
[Implementação em Código]{.kicker}

<!--en:4a8689ba-->
A função de referência `causal_attention` materializa a matriz completa de pontuações $n \times n$; ela é o baseline com o qual todo kernel mais rápido deve coincidir:

<!--en:0fd25624-->
::: {.slide title="Implementando a Atenção Causal em Fatias (cont.)"}

<!--en:a4fbb6b9-2-->
[Implementação em Código]{.kicker}

<!--en:f976b9ab-->
Mascarar com `finfo(dtype).min`, e não com $-\infty$, mantém blocos totalmente mascarados livres de $-\infty - (-\infty) = \mathrm{NaN}$:

<!--en:aead7d3a-->
::: {.slide title="Verificando a Exatidão e o Crescimento Linear de Memória"}

<!--en:478ce0c3-->
[Benchmark em Fatias vs. Matriz Completa]{.kicker}

<!--en:261bbdbb-->
- **Exata até a precisão de máquina:** em $n = 2{,}048, d_h = 64$, `chunked_attention` coincide com `causal_attention` dentro de $\sim 10^{-7}$ (arredondamento de `float32`):

<!--en:78fb2402-->
- **Memória quadrática $\to$ linear:** em $n = 16{,}384$, a atenção de matriz completa consome $2{,}048\text{--}2{,}308\text{ MiB}$ ($>2\text{ GiB}$), enquanto `chunked_attention` ($c = 512$) usa $\approx 36\text{--}132\text{ MiB}$ ($>17\times$ menos).

<!--en:dd7ffd54-->
::: {.slide title="O Gargalo de Hardware: HBM da GPU vs. SRAM no Chip"}

<!--en:8b98d8a8-->
[Hierarquia de Memória da GPU]{.kicker}

<!--en:f8d7fed5-->
- **Tensor Cores vs. HBM:** uma GPU executa $\sim 165$–$1{,}000\text{ TFLOP/s}$ em aritmética matricial de 16 bits, enquanto a memória de dispositivo fora do chip transfere apenas $\sim 1.0\text{ TB/s}$ (GDDR6X, RTX 4090) a $3.35\text{ TB/s}$ (HBM, H100): $\sim 164$ FLOPs por byte transferido na RTX 4090. Escrevemos HBM para ambos os tipos.

<!--en:c858d87b-->
- **SRAM no chip (dezenas de $\text{TB/s}$):** registradores e memória L1/compartilhada são uma ordem de grandeza mais rápidos que a memória do dispositivo, mas comportam apenas $\sim 0.1\text{ GB}$ no total.

<!--en:f69776af-->
- **Por que fatiar em Python ainda é lento:** lançar kernels separados lê e grava cada faixa $n \times c$ na HBM lenta.

<!--en:2cffb5e2-->
::: {.slide title="Intensidade Aritmética da Atenção Ingênua"}

<!--en:7a3f7d8a-->
[Análise de Roofline]{.kicker}

<!--en:2ed823a4-->
- **Quatro passagens na HBM sobre $n^2$ floats:** a atenção ingênua grava $\mathbf{S}$ na HBM, lê $\mathbf{S}$ para o softmax, grava $\mathbf{A}$ na HBM e lê $\mathbf{A}$ para multiplicar por $\mathbf{V}$.

<!--en:4b5e2b29-->
- **Baixa intensidade aritmética:**
  $$\textrm{Intensity} \;\xrightarrow{n \to \infty}\; \frac{d_h + d_v}{4}\;\textrm{FLOPs/byte (fp16)}$$

<!--en:89f5080f-->
- **Regime limitado por memória:** para $d_h = d_v = 64$ em FP16, a intensidade é de apenas $32\text{ FLOPs/byte}$ — muito abaixo do ponto de transição de $\sim 164\text{ FLOPs/byte}$ da RTX 4090.

<!--en:35fa42c4-->
::: {.slide title="FlashAttention: Dividindo Consultas e Chaves em Blocos na SRAM"}

<!--en:fbf0f657-->
[Fusão de Kernels Ciente de E/S]{.kicker}

<!--en:fb37b88c-->
- **Tráfego zero de pontuações na HBM:** o FlashAttention carrega um bloco de consultas $\mathbf{Q}_i$ e $(m_i, s_i, \mathbf{O}_i)$ na SRAM do chip, transmite blocos $(\mathbf{K}_j, \mathbf{V}_j)$ da HBM e grava $\mathbf{O}_i / s_i$ na HBM uma única vez.

<!--en:60b5f14f-->
- **Cota de tráfego na HBM:** escolher o tamanho máximo de bloco $b \propto M / d_h$ reduz o tráfego quadrático na HBM de $4n^2$ para $\Theta(n^2 d_h^2 / M)$ valores em ponto flutuante.

<!--en:38412659-->
- **Recomputação reversa em $O(n)$:** salva apenas $\ell_i = m_i + \log s_i$ ($1$ float/consulta) e recalcula $\alpha_{ij} = \exp(a_{ij} - \ell_i)$ dentro do chip durante a retropropagação.

<!--en:e59d5454-->
::: {.slide title="Avaliando o FlashAttention Fundido vs. Atenção Ingênua" except="jax"}

<!--en:9e2a9d20-->
[Código e Ganho de Tempo Real]{.kicker}

<!--en:4bd9411a-->
Comparamos `causal_attention` contra o kernel fundido de FlashAttention do framework em $B = 2$ sequências, $H = 8$ cabeças, $d_h = 64$ e $n = 8{,}192$ em `float16`:

<!--en:28347c77-->
::: {.slide title="Avaliando o FlashAttention Fundido vs. Atenção Ingênua" only="jax"}

<!--en:9e2a9d20-2-->
[Código e Ganho de Tempo Real]{.kicker}

<!--en:5d907989-->
Comparamos `causal_attention` contra o kernel fundido de FlashAttention do framework. O kernel cuDNN fundido espera (lote, comprimento, cabeças, largura), de modo que o empacotador troca os eixos na entrada e na saída:

<!--en:d293a506-->
::: {.slide title="Avaliando o FlashAttention Fundido vs. Atenção Ingênua (cont.)" only="jax"}

<!--en:9e2a9d20-3-->
[Código e Ganho de Tempo Real]{.kicker}

<!--en:3bba3560-->
Cronometrando os três em $B = 2$ sequências, $H = 8$ cabeças, $d_h = 64$ e $n = 8{,}192$ em `float16`:

<!--en:e2db3b81-->
::: {.slide title="Analisando a Aceleração do Kernel Fundido e o Salto Causal"}

<!--en:68dd96c9-->
[Dissecando o Benchmark]{.kicker}

<!--en:19d334b2-->
Comparar `naive`, `fused` (causal) e `fused, no mask` separa duas fontes distintas de aceleração:

<!--en:6d83682e-->
- **1. Eliminação do tráfego de pontuações na HBM (`naive` $\to$ `fused, no mask`):** corta o pico de memória temporária de $\sim 4{,}096\text{ MiB}$ ($16 \times 4n^2$ bytes) para um pequeno múltiplo do tensor de saída de $16\text{ MiB}$ (redução de memória $> 80\times$) e acelera a execução em várias vezes ao operar perto da vazão máxima dos Tensor Cores ($2.7 \times 10^{11}\text{ FLOPs}$).

<!--en:b50ce8b4-->
- **2. Salto de blocos causais (`fused, no mask` $\to$ `fused`):** como uma máscara causal zera todos os elementos acima da diagonal ($j > i$), um kernel em blocos pula todo o triângulo superior de blocos vazios sem calculá-los.

<!--en:7a45ae72-->
- **Por que o salto causal dá $\sim 1.5\times$ em vez de $2\times$:** os blocos da diagonal cruzam $j = i$ e precisam aplicar mascaramento elemento a elemento, e o escalonamento de blocos de threads sobre linhas causais de comprimento variável introduz uma pequena sobrecarga de balanceamento de carga.

<!--en:25efbe7f-->
::: {.slide title="O Que os Kernels Fundidos Resolvem — e o Que Permanece O(n²)"}

<!--en:ad5ae2a9-->
[Perspectiva Arquitetural]{.kicker}

<!--en:a3855349-->
- **O que o FlashAttention resolve:** elimina as matrizes $\Theta(n^2)$ de pontuações e pesos na HBM, reduzindo o pico de memória temporária para $\Theta(n d_h)$ e o tráfego na HBM para $\Theta(n^2 d_h^2 / M)$.

<!--en:7eb39658-->
- **O que permanece $\Theta(n^2)$:** o total de FLOPs aritméticos ainda escala como $\Theta(n^2 d)$, e o cache KV autorregressivo ainda cresce como $O(n d)$ — motivando **janelas deslizantes** e **atenção linear** (§{sec_windowed-linear-attention}).

<!--en:142a7c07-->
::: {.slide title="Teste de Conceitos: Softmax Online e Tráfego de Memória"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:e0943ca8-->
Analise estas três questões algorítmicas e de sistemas:

<!--en:b7e59a4f-->
1. **Reconstrução reversa via Log-Sum-Exp:** depois que o bloco final do softmax online produz $(m, s, \mathbf{o})$, como a passagem reversa pode recuperar o peso exato do softmax $\alpha_j$ da chave $j$ a partir de sua pontuação $a_j$ e do único escalar armazenado $\ell = m + \log s$?

<!--en:a32b4380-->
2. **Estouro em float16 sem máximo corrente:** em `float16` (maior valor finito $65{,}504 \approx e^{11.09}$), o que acontece se você acumular a soma bruta $\sum_j e^{a_j}$ sem subtrair o máximo corrente $m$ quando uma pontuação reescalada atinge $a_j = 12$?

<!--en:c41e15d9-->
3. **Tamanho do bloco vs. largura da cabeça:** usando a cota de tráfego na HBM do FlashAttention $\Theta(n^2 d_h^2 / M)$ para uma SRAM no chip de tamanho $M$, como dobrar a largura da cabeça de $d_h = 64$ para $d_h = 128$ (mantendo fixa a largura total $d$) afeta o tamanho máximo do bloco $b$ e o tráfego na HBM?

<!--en:7d30ecd2-->
::: {.slide title="Teste de Conceitos: Softmax Online e Tráfego de Memória (Respostas)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:152111f6-->
1. **$\alpha_j = \exp(a_j - \ell)$**, porque $\exp(a_j - m - \log s) = \exp(a_j - m) / s = \alpha_j$, exigindo apenas $1$ float por consulta em vez de $(m, s)$ ou de todos os $n$ pesos.

<!--en:ac9cb8c1-->
2. **Estouro imediato para `inf`**, seguido de `inf / inf = NaN` no normalizador da saída. Manter $m$ garante $a_j - m' \le 0$, de modo que toda exponencial permanece em $(0, 1]$.

<!--en:d023f6f7-->
3. **O tamanho do bloco $b \le M / (4d_h)$ cai pela metade**, exigindo o dobro de passagens sobre $\mathbf{K}, \mathbf{V}$ e multiplicando o tráfego quadrático na HBM por $4\times$ por cabeça; com a largura total $d$ fixa, o número de cabeças cai pela metade, logo o tráfego total dobra.

<!--en:9ef04be0-->
::: {.slide title="Resumo: O Custo Computacional da Atenção"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:4f2a98da-->
- **A barreira $O(n^2)$ da HBM:** a atenção ingênua aloca $8n^2$ bytes por cabeça ($128\text{ GiB}$ em $n = 128\text{K}$) e é severamente limitada pela largura de banda da HBM.

<!--en:2d71fd16-->
- **Recorrência do softmax online:** atualiza $(m, s, \mathbf{o})$ correntes em uma única passagem contínua via reescalonamento por $e^{m - m'}$.

<!--en:c71d304e-->
- **Blocagem do FlashAttention:** funde $\mathbf{Q}\mathbf{K}^\top$, softmax e $\mathbf{P}\mathbf{V}$ dentro da SRAM no chip em memória HBM $\Theta(n)$, pulando blocos causais vazios no triângulo superior.
