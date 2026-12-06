<!--en:95e8cfb0-->
# Grafos de Computação e Compilação

<!--en:44e0f922-->
Na :numref:`sec_perf_model`, a cadeia de ativação de oito operações `gelu_ish` levou de oito a nove vezes mais tempo do que uma única adição sobre o mesmo tensor: cada operação rodou como um kernel separado de GPU que leu suas entradas da DRAM e gravou sua saída de volta (18 transferências de arrays em vez de 2). Em um tensor pequeno, a mesma cadeia é lenta por um segundo motivo: cada operação é despachada a partir do Python, e o host leva mais tempo para disparar cada kernel do que a GPU leva para executá-lo.

<!--en:b6b2f57c-->
Ambos os custos decorrem da *execução eager* (imediata), que roda as operações uma de cada vez conforme o Python chega a elas. Entregar o programa inteiro a um compilador antes da execução resolve ambos: a *fusão de operações* mescla cadeias elemento a elemento em um único kernel que lê a entrada uma vez e grava a saída uma vez (eliminando o custo limitado por largura de banda), e a *reprodução de kernels* grava uma sequência de disparos de kernels e a reproduz com uma única chamada do host (eliminando o custo limitado por sobrecarga). Um grande produto de matrizes limitado por computação não ganha com nenhum dos dois isoladamente, embora compilar as operações elemento a elemento ao redor dele ainda traga retorno.

<!--en:5a3b2d23-->
## Captura de Grafos

<!--en:22dadb52-->
### Grafos de Computação

<!--en:55d99e6e-->
As operações de uma rede neural formam um *grafo de computação* direcionado cujos nós são operações primitivas e cujas arestas transportam tensores (veja a :numref:`fig_compute_graph`). Embora o autograd em modo eager (veja a :numref:`sec_autograd`) registre uma fita reversa durante a passagem direta, esse registro chega tarde demais para otimizar a própria passagem direta: quando a fita passa a existir, cada operação já pagou o tempo de despacho do host $h$ e fez sua própria viagem de ida e volta pela memória da GPU. Otimizar o programa exige *captura de grafo* — obter o grafo de computação antes que as operações sejam executadas.

<!--en:27d8c413-->
![O grafo de computação de uma rede de duas camadas com perda. A diferenciação automática o percorre de trás para frente; um compilador que disponha do grafo inteiro antes da passagem direta pode reescrevê-lo.](../img/mdl-perf-compute-graph.svg)

<!--en:aa47bc8e-->
### Rastreamento

<!--en:7cb3ecc9-->
Os frameworks modernos capturam grafos por *rastreamento* (tracing): executam a função Python uma única vez sobre *espaços reservados* (placeholders) simbólicos que carregam forma e dtype, mas nenhum valor numérico concreto (veja a :numref:`fig_compile_pipelines`). Toda operação de tensor sobre um espaço reservado é registrada como um nó no grafo, enquanto o fluxo de controle comum em Python que depende apenas de formas estáticas ou limites fixos de laços se desenrola durante o rastreamento. Um compilador converte então o grafo capturado em kernels fundidos de GPU e os armazena em cache para chamadas futuras com formas e dtypes de entrada correspondentes.

<!--en:1c591a15-->
![Captura de grafo. A primeira chamada rastreia a função sobre espaços reservados; um compilador transforma o grafo registrado em kernels, que chamadas posteriores com as mesmas formas e dtypes reutilizam. Um desvio condicional sobre o valor de um tensor não pode ser registrado, e uma nova forma ou dtype pode iniciar uma nova captura.](../img/mdl-perf-compile-pipelines.svg)

<!--en:8db0d260-->
No PyTorch, `torch.compile` intercepta o bytecode Python via TorchDynamo :cite:`Ansel.Yang.He.ea.2024`, rastreia operações de tensores em um grafo, usa o AOTAutograd para capturar antecipadamente o grafo reverso e compila ambos em kernels fundidos em Triton e C++ via Inductor. O Dynamo anexa *guardas* (guards) sobre as formas e os dtypes de entrada para que chamadas subsequentes saltem diretamente para os kernels compilados quando as guardas são satisfeitas.

<!--en:5d9858b6-->
No JAX, `jax.jit` rastreia a função usando objetos rastreadores abstratos em uma representação intermediária tipada (*jaxpr*, inspecionável via `jax.make_jaxpr`) :cite:`Frostig.Johnson.Leary.2018`, que o compilador XLA converte em kernels fundidos de GPU armazenados em cache pela forma e pelo dtype de entrada.

<!--en:cca46009-->
### Desvios sobre Valores

<!--en:5be46261-->
Como espaços reservados não carregam valores numéricos, um rastreador não consegue avaliar um desvio Python dependente de dados como `if x.sum() > 0:`. Um sistema de captura tem três respostas possíveis:

<!--en:ac20f079-->
1. **Congelar** o ramo tomado por uma entrada concreta de exemplo — rápido, porém silenciosamente incorreto quando entradas futuras deveriam seguir o outro ramo.

<!--en:dacbdbae-->
2. **Recusar** com um erro, exigindo que o programador expresse o desvio como uma primitiva do grafo: seja um *seletor* (select, que avalia ambos os ramos e escolhe um), seja uma *operação condicional*.

<!--en:d69e06ac-->
3. **Recorrer** ao Python inserindo uma *quebra de grafo* (graph break): encerrar o primeiro grafo na condição, deixar o Python avaliar o desvio sobre o valor materializado e retomar em um segundo grafo compilado.

<!--en:a7fa1d29-->
Desvios sobre formas estáticas de tensores (`if x.shape[0] > 4:`) são conhecidos no momento do rastreamento e não exigem tratamento especial. Vejamos como nosso framework lida com um desvio dependente de dados.

<!--en:a7adc669-->
Por padrão, `torch.compile` insere uma quebra de grafo: o Grafo 1 calcula `x * 2` e `x.sum() > 0`, devolve o controle ao Python para avaliar o `if` e despacha o Grafo 2 para o ramo escolhido. Passar `fullgraph=True` (ou usar `torch.export`) recusa quebras de grafo, ao passo que reescrever o desvio com `torch.where(x.sum() > 0, x + 1, x - 1)` captura um único grafo. O antigo `torch.jit.trace` congela o ramo de sua entrada de exemplo.

<!--en:d59ca368-->
`jax.jit` recusa gerando `TracerBoolConversionError`. Substituir o `if` do Python por `jax.lax.select` (ou `jax.lax.cond` quando apenas um ramo deve ser avaliado) produz um único jaxpr.

<!--en:91208d38-->
### Formas e Recompilação

<!--en:c72c3a61-->
Como os compiladores especializam os kernels para as formas dos tensores (tamanhos de blocos, limites de laços, disposições de memória), mudar as formas de entrada — como em um último minilote mais curto de uma época ou em sequências de comprimento variável — dispara uma recompilação, a menos que o compilador generalize para dimensões simbólicas. Na prática, ou preenchemos as entradas até um pequeno conjunto de formas agrupadas em faixas (buckets) ou marcamos os eixos variáveis como dinâmicos.

<!--en:f606d72a-->
O Dynamo compila na primeira chamada ($n = 8$), reutiliza esse grafo na segunda chamada ($n = 8$) e, ao encontrar $n = 16$, recompila com uma dimensão simbólica (`SymInt` `s77`), que em seguida trata $n = 32$ sem nova compilação.

<!--en:913152c4-->
`jax.jit` especializa-se estritamente para formas estáticas: o `print` do Python é executado durante o rastreamento para os comprimentos 8, 16 e 32 (três rastreamentos para quatro chamadas), enquanto a segunda chamada no comprimento 8 acerta o cache.

<!--en:7fbec394-->
## Fusão de Operações

<!--en:287b41dd-->
### Contando o Tráfego de Memória

<!--en:83aba589-->
Na execução eager, `gelu_ish(x)` roda oito kernels elemento a elemento (seis operações unárias em que cada uma lê um array e grava um, mais duas operações binárias em que cada uma lê dois arrays e grava um), movimentando $10 + 8 = 18$ arrays de tamanho $nb$ bytes. Um kernel fundido lê `x` uma vez, mantém todos os sete valores intermediários em registradores e grava a saída uma vez (veja a :numref:`fig_fusion`), reduzindo o tráfego de memória por um fator de

<!--en:fffde429-->
Como mesmo o kernel fundido realiza apenas ~12 FLOPs para cada 8 bytes em fp32 ($I \approx 1.5 \ll 82$ FLOP/byte), ambas as versões são limitadas por largura de banda e a fusão deve acelerar `gelu_ish` em cerca de $9\times$.

<!--en:86dc3a23-->
![Tráfego de memória de `gelu_ish`. A execução eager roda oito kernels que leem dez arrays e gravam oito; o kernel fundido lê a entrada uma vez, mantém os sete resultados intermediários em registradores e grava o resultado uma vez.](../img/mdl-perf-fusion.svg)

<!--en:d7d6149b-->
Ambas as versões transmitem dados pela memória a 0.6–0.9 TB/s, e a versão compilada roda de $8\times$ a $11\times$ mais rápido — bem em torno da previsão de $9\times$ obtida pela contagem de bytes — simplesmente eliminando 16 das 18 transferências na DRAM.

<!--en:f853597c-->
Quanto a fusão de ativações importa dentro de um bloco Transformer? Em um GPT de 1B de parâmetros com largura $d = 2048$ e largura oculta da FFN $4d = 8192$ em bf16, uma ativação não fundida de 8 operações sobre $M$ tokens move $18 \cdot 4dM \cdot 2 = 144\,dM$ bytes, enquanto os dois produtos de matrizes da FFN ao redor realizam $2 \cdot 2 \cdot M \cdot d \cdot 4d = 16\,d^2M$ FLOPs. A razão entre seus tempos independe da contagem de tokens $M$:

<!--en:5e925a0c-->
para $I^* = 164$ FLOP/byte e $d = 2048$. Sem fusão, a ativação leva quase três quartos do tempo dos dois produtos de matrizes; com fusão, menos de um décimo.

<!--en:85242db0-->
### Padrões de Fusão

<!--en:e4d3ed11-->
Os compiladores fundem rotineiramente dois padrões:

<!--en:df4e3d0d-->
* **Cadeias elemento a elemento** (ativações, adições residuais, máscaras de dropout, atualizações do otimizador), em que cada thread calcula o elemento $i$ da saída em registradores.

<!--en:32cbb421-->
* **Reduções por linha** (softmax, LayerNorm, RMSNorm), em que cada linha cabe na SRAM no chip, de modo que o kernel lê a linha uma vez, calcula a redução e a normalização no chip e grava a saída uma vez.

<!--en:30a0468f-->
Compiladores não inventam novos algoritmos: não conseguem acelerar um produto de matrizes limitado por computação, nem descobrir algoritmos em blocos (tiled) como o FlashAttention (veja a :numref:`sec_attention-at-scale`, :cite:`Dao.Fu.Ermon.ea.2022`), que evita materializar a matriz de atenção $T \times T$ por meio de reescalonamento online do softmax (escrito à mão em CUDA ou Triton :cite:`Tillet.Kung.Cox.2019`).

<!--en:e0e5282d-->
## Compilando um Passo de Treinamento

<!--en:cdb85962-->
Vamos agora compilar um passo completo de treinamento — passagem direta, perda quadrática, passagem reversa e atualização do SGD — para um MLP de 4 camadas de largura 1024 com ativações `gelu_ish` em um lote de 512 exemplos.

<!--en:108b545e-->
Prevejamos o tempo do passo. Os quatro produtos diretos e sete produtos reversos (a primeira camada não precisa de gradiente de entrada) realizam ~$11 \times 2
\cdot 512 \cdot 1024^2 \approx 1.2 \times 10^{10}$ FLOPs (0.14 ms a 82.6 TFLOP/s em tf32), enquanto ler e atualizar os 16 MiB de parâmetros move ~96 MiB (0.10 ms a 1 TB/s), somando **~0.25 ms** de trabalho efetivo no dispositivo. A execução eager, contudo, dispara mais de 100 operações individuais a $h \ge 10$ µs cada (> 1 ms de sobrecarga de disparo no host), tornando o passo em modo eager limitado por sobrecarga.

<!--en:6c0e6c27-->
Como a compilação custa $t_\textrm{compile}$ na primeira chamada e economiza $t_\textrm{eager} - t_\textrm{compiled}$ por passo, ela se paga após

<!--en:39d3d2ee-->
passos.

<!--en:1ae65b56-->
O `torch.compile` padrão acelera o passo em menos de $2\times$, permanecendo de 5–10× acima dos 0.25 ms de trabalho no dispositivo: `torch.autograd.grad` provoca uma quebra de grafo entre as passagens direta/reversa e a atualização dos parâmetros, e o código envoltório gerado pelo Inductor ainda dispara cada kernel individualmente a partir do Python.

<!--en:c9f8115f-->
`jax.jit` compila a passagem direta, a passagem reversa e a atualização em um único programa XLA disparado em uma só chamada, rodando em ~0.25 ms — igualando nossa estimativa no papel e executando ~$100\times$ mais rápido que o JAX sem jit.

<!--en:f58957fb-->
## Reprodução de Kernels

<!--en:769fb216-->
A fusão não pode mesclar multiplicações de matrizes e, quando os kernels restantes são curtos, os disparos por kernel no host dominam o tempo do passo. Considere uma pilha de 60 camadas lineares sem viés de largura 256 com ativações $\tanh$ em um lote de 64 exemplos (120 operações por chamada). Cada camada realiza apenas $8.4 \times 10^6$ FLOPs e move 384 KiB (< 0.5 µs pelo modelo roofline, e ~4–5 µs de execução real no dispositivo, a ~1–3 µs por kernel acima do piso de partida do hardware), ao passo que a execução eager paga $h$ por operação ($120\,h$ no total).

<!--en:a6caae63-->
Para eliminar o despacho por kernel no host, as GPUs da NVIDIA suportam *grafos CUDA*: o tempo de execução grava uma única vez a sequência de disparos de kernels e seus endereços fixos de buffers e, em seguida, reproduz toda a sequência com um único disparo do host. Como os endereços dos buffers e as formas ficam fixados na gravação, as entradas são copiadas para buffers fixos antes da reprodução e as saídas são sobrescritas na reprodução seguinte.

<!--en:4e6fc1af-->
![Linhas do tempo do host e do dispositivo para uma pilha de kernels curtos. Com um disparo por kernel, a GPU aguarda o host antes de cada kernel e fica ociosa nos intervalos. Um grafo CUDA reproduz toda a sequência após um único disparo, de modo que os kernels rodam em sequência contínua.](../img/mdl-perf-kernel-replay.svg)

<!--en:80357d2a-->
A :numref:`fig_kernel_replay` compara as duas linhas do tempo. Os próprios kernels levam o mesmo tempo em ambas; o que a reprodução elimina é o tempo ocioso entre eles.

<!--en:9111087b-->
O `torch.compile` padrão (`fused`) é quase tão lento quanto a execução eager: como o Inductor delega os produtos de matrizes ao cuBLAS, ele não consegue fundir a $\tanh$ neles e ainda dispara todos os kernels um por um a partir do Python (deixando a GPU ocupada por apenas ~15% da chamada). Ativar grafos CUDA via `mode='reduce-overhead'` reproduz toda a sequência em um único disparo, reduzindo o tempo da chamada em ~$7\times$, até os ~0.3 ms de execução efetiva na GPU.

<!--en:b71a7efd-->
Aplicar `mode='reduce-overhead'` ao passo de treinamento do MLP da :numref:`subsec_comp-wholestep` reduz de modo semelhante o tempo do passo para menos de um milissegundo, com a GPU ocupada pelos 0.25 ms previstos e o restante gasto em Python na quebra de grafo de `autograd.grad`.

<!--en:460b5f69-->
`jax.jit` funde cada $\tanh$ diretamente no produto de matrizes seguinte e reproduz a sequência compilada como um buffer de comandos do XLA (grafo CUDA), rodando ~$30\times$ mais rápido que o despacho eager e mantendo a GPU ocupada por quase toda a chamada de ~0.25 ms.

<!--en:70f26cee-->
## Limites da Compilação

<!--en:b55fbcfa-->
A compilação só compensa quando um programa executa mais de $n^*$ passos e gasta tempo significativo em cadeias limitadas por largura de banda ou em sobrecarga de disparo no host. Tenha em mente três ressalvas práticas:

<!--en:37625f26-->
* **Desvios sobre valores de tensores:** registrar uma perda escalar, testar `if loss < 0.1:` ou usar indexação dependente de dados (`x[x > 0]`) força quebras de grafo ou erros. Mantenha leituras no host fora das funções compiladas e expresse desvios dentro do grafo com `where` / `select` ou `cond`.

<!--en:d85daa43-->
* **Mudanças de forma:** sequências de comprimento variável ou um minilote final mais curto em uma época podem disparar recompilações repetidas. Descarte ou preencha o minilote final e agrupe em faixas sequências de comprimento variável.

<!--en:797b1e6a-->
* **Depuração:** kernels compilados não executam linha por linha em Python. Verifique e depure primeiro em modo eager, e só depois compile.

<!--en:30ac03ff-->
## Resumo

<!--en:df5d929c-->
A execução eager roda uma operação por vez, pagando a latência de despacho no host $h$ por kernel e uma viagem de ida e volta à DRAM por operação elemento a elemento. O rastreamento captura antecipadamente um grafo de computação sobre espaços reservados simbólicos; desvios dependentes de dados precisam ser reescritos com primitivas seletoras/condicionais ou incorrem em quebras de grafo, e mudanças de forma disparam recompilação, a menos que as dimensões sejam simbólicas. A fusão de operações mescla cadeias elemento a elemento e reduções por linha no chip em kernels únicos — reduzindo em nove vezes o tráfego de memória e o tempo de execução de `gelu_ish` — enquanto a reprodução de grafos CUDA elimina a sobrecarga de disparo por kernel no host em modelos e lotes pequenos.

<!--en:2294243a-->
## Exercícios

<!--en:762f77d9-->
1. [code] **Desvios dependentes de valores.** A função `f` da :numref:`subsec_comp-capture` quebra o grafo em seu `if`.
    1. Compile `f` com `fullgraph=True` e leia o erro. Reescreva o desvio com `torch.cond`, verifique com `torch._dynamo.explain` que ele captura um único grafo e compare `torch.cond` com `torch.where`.
    1. Cronometre a versão original compilada e a versão compilada com `torch.where` usando `d2l.Benchmark` em uma entrada de 8 elementos e em uma entrada $4000 \times 4000$, e explique a diferença em cada tamanho.
    1. Descreva um par de ramos em que `torch.where` (que avalia ambos os ramos) custa mais do que uma quebra de grafo.

<!--en:0a7fd4f0-->
2. [code] **Mudanças de forma.** `torch.compile` coloca guardas nas formas de entrada e recompila quando uma guarda falha (veja a :numref:`subsec_comp-capture`).
    1. Compile `torch.tanh(x) * 2 + 1` com `recording_backend` e chame-a em vetores de comprimentos $8, 16, 32, \ldots, 8192$. Conte as compilações e inspecione os motivos com `torch._logging.set_logs(recompiles=True)`.
    1. Repita com `dynamic=False` e com `torch._dynamo.mark_dynamic(x, 0)` antes da primeira chamada. Quantas compilações ocorrem em cada caso, e quando `mark_dynamic` é preferível?

<!--en:a478c077-->
1. [code] **Desvios dependentes de valores.** O rastreamento substitui os valores dos argumentos por espaços reservados simbólicos (veja a :numref:`subsec_comp-capture`).
    1. Reescreva o desvio de `f` com `jnp.where` e com `jax.lax.cond`, e inspecione ambos os jaxprs com `jax.make_jaxpr`. Quais operações cada versão executa em tempo de execução?
    1. Aplique `jax.vmap` à versão com `jax.lax.cond` sobre um lote de vetores e inspecione seu jaxpr. O que aconteceu com a condicional, e por quê?
    1. Aplique jit a uma função que desvie em `x.shape[0] > 4` e chame-a em vetores de comprimentos 3, 5 e 6. Por que ela funciona, e quantas vezes ela faz o rastreamento?

<!--en:7fb6b456-->
2. [code] **Mudanças de forma.** Uma função compilada com jit especializa-se às formas de seus argumentos (veja a :numref:`subsec_comp-capture`).
    1. Aplique jit a uma função que retorne `jnp.tanh(x).mean()` e incremente um contador Python durante o rastreamento. Chame-a em vetores de comprimentos 100, 200 e 300 (três vezes cada) e compare os tempos da primeira chamada e das chamadas em cache.
    1. Preencha cada entrada até o comprimento 512 e passe uma máscara ou o comprimento para que um único rastreamento calcule a média exata sem preenchimento para todos os três comprimentos.
    1. Compare passar o comprimento como um array rastreado contra marcá-lo com `static_argnums`.

<!--en:e7515bd3-->
3. [code] **Fusão após um produto de matrizes.** ● A compilação deixa um grande produto de matrizes inalterado, mas funde a cadeia elemento a elemento que o sucede. Considere `gelu_ish(a @ a)` para uma matriz `a` $n \times n$ em bf16 sobre uma GPU com pico $P$, largura de banda $\beta$ e ponto de crista $I^* = P/\beta$. Modele o produto como limitado por computação ($2n^3/P$ segundos) e a cadeia como limitada por largura de banda ($m = 18$ arrays de $n^2$ elementos de $b = 2$ bytes no modo eager contra 2 arrays quando fundida).
    1. Deduza o limite de aceleração $S(n)$ da execução compilada sobre a execução eager em função de $n, m, b, I^*$, avalie-o na RTX 4090 ($I^* \approx 164$) em $n = 1024, 4096, 16384$ e encontre o valor de $n$ no qual $S(n) = 1.1$.
    1. Meça os tempos em modo eager e compilado de `gelu_ish(a @ a)` para $n = 256, 512, \ldots, 8192$, trace o gráfico da aceleração medida contra $S(n)$ e explique onde eles diferem.

<!--en:54b376df-->
4. **Fundindo uma redução.** ● Um softmax por linha numericamente estável sobre uma matriz $R \times d$ em fp32 pode ser escrito como cinco operações em modo eager: máximo por linha, subtração, exponencial, soma por linha e divisão.
    1. Conte as leituras e escritas na DRAM (mantendo os termos proporcionais a $Rd$) para cinco kernels em modo eager contra um único kernel fundido que mantém cada linha na SRAM, e informe o fator de aceleração no regime limitado por largura de banda.
    1. Quando uma linha excede a capacidade da SRAM, encontre o número mínimo de passagens para um kernel fundido que calcule o máximo e a soma em passagens separadas contra uma redução online de passagem única mantendo $m_j = \max(m_{j-1}, x_j)$ e $s_j = s_{j-1} e^{m_{j-1} - m_j} + e^{x_j - m_j}$. Verifique que $s_d = \sum_{j=1}^d e^{x_j - m_d}$.

<!--en:1472d075-->
5. [code] **Compilando o otimizador.** ● Reescreva o passo da :numref:`subsec_comp-wholestep` usando `torch.optim.Adam` (`zero_grad`, `backward`, `step`).
    1. Inspecione o passo com `torch._dynamo.explain`: quantos grafos ele captura e onde ocorre a quebra?
    1. Conte o número mínimo de arrays do tamanho dos parâmetros lidos e gravados por uma atualização do SGD contra uma atualização do Adam (veja a :numref:`sec_adam`), cronometre passos em modo eager e compilados para ambos os otimizadores e explique por que compilar a atualização traz maior ganho para um do que para o outro.

<!--en:8e057904-->
5. [code] **Constantes em tempo de rastreamento.** O corpo Python de uma função compilada com jit roda apenas durante o rastreamento (veja a :numref:`subsec_comp-capture`).
    1. Aplique jit a uma função que retorne `x + np.random.randn()`, chame-a duas vezes, inspecione seu jaxpr e explique as duas saídas.
    1. Suponha que uma função de dropout compilada com jit leia uma chave PRNG a partir de uma variável global do Python. Explique o que acontece ao longo dos passos quando a variável global é reatribuída e reescreva a função para que cada chamada sorteie uma nova máscara.

<!--en:56479ab6-->
6. [code] **Ponto de cruzamento da sobrecarga.** ● Usando a pilha de 60 camadas da :numref:`subsec_comp-overhead`, investigue em que ponto a reprodução de kernels deixa de importar:
    1. Cronometre a execução eager e a reproduzida para profundidades $L \in [10, 200]$ na largura 256, ajuste $t(L) = c + sL$ e compare as inclinações.
    1. Preveja a partir de $\max(\textrm{FLOPs}/P, \textrm{bytes}/\beta) = h$ a largura na qual o produto de matrizes de uma camada leva tanto tempo para executar quanto para ser disparado. Em seguida, meça os tempos em modo eager e reproduzido na profundidade 60 para larguras de 64 a 4096 e compare a largura de cruzamento com sua previsão.
    1. Perfile a pilha em modo eager com `d2l.kernel_times` e `d2l.show_profile`, e compare a parcela de ocupação do dispositivo e o tempo real por disparo com o perfil compilado.

<!--en:6c738e4b-->
[Discussões](https://d2l.discourse.group/t/36789)

<!--en:291b8372-->
Compiladores, Fusão de Operadores e Captura de Grafos<br>**captura e rastreamento de grafos · desvios por valor e formas dinâmicas · fusão de operadores · compilação do passo completo · grafos CUDA**

<!--en:95a244b6-->
::: {.slide title="Por Que uma Ativação de Oito Operações Move 9× os Bytes Necessários"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:51b17eea-->
- **Viagens redundantes à DRAM:** no modo eager, `gelu_ish(x)` de 8 operações dispara 8 kernels separados que leem 10 arrays e gravam 8 arrays ($18 \times 61\text{ MiB} = 1.07\text{ GiB}$ vs. mínimo de $122\text{ MiB}$).

<!--en:325b12e9-->
- **Despacho no host por kernel:** em tensores pequenos, o Python paga a latência de disparo $h$ ($10\text{--}100\,\mu\text{s}$) para cada um dos 8 kernels.

<!--en:978513f3-->
- **Solução via compilador:** a fusão de operadores mantém os intermediários em registradores ($9\times$ menos tráfego na DRAM) e a reprodução de grafos CUDA reduz o despacho no host a 1 chamada.

<!--en:e4292703-->
::: {.slide title="Autograd Eager vs. Captura Antecipada de Grafos"}

<!--en:efcc5bd7-->
[Grafos de Computação]{.kicker}

<!--en:759545f6-->
- **Por que o autograd eager chega tarde demais:** o modo eager constrói uma fita reversa dinamicamente *durante* a passagem direta — quando a fita existe, cada operação direta já pagou a latência de disparo no host $h$ e descarregou sua saída na DRAM da GPU.

<!--en:7cf22f1d-->
- **Captura antecipada de grafos:** para fundir `add` em `relu` ou planejar o reúso de memória, um compilador precisa capturar os grafos de computação direto e reverso *antes* de executar os kernels.

<!--en:f7a1941e-->
::: {.slide title="Rastreamento Simbólico e Pipelines de Compilação" only="pytorch"}

<!--en:97d34cad-->
[Rastreando Espaços Reservados]{.kicker}

<!--en:edbaa7ac-->
- **Como funciona o rastreamento:** na primeira chamada, o framework executa a função Python usando **espaços reservados** simbólicos (rastreadores) com `shape` e `dtype`, mas sem valores numéricos, registrando cada primitiva de tensor em um grafo enquanto desenrola laços estáticos do Python.

<!--en:06427ed4-->
- **Conversão e cache (`torch.compile`):** o TorchDynamo intercepta o bytecode, o AOTAutograd rastreia a passagem reversa e o Inductor emite kernels fundidos em Triton/C++ protegidos por guardas de forma e dtype.

<!--en:1629898a-->
::: {.slide title="Rastreamento Simbólico e Pipelines de Compilação" only="jax"}

<!--en:97d34cad-2-->
[Rastreando Espaços Reservados]{.kicker}

<!--en:edbaa7ac-2-->
- **Como funciona o rastreamento:** na primeira chamada, o framework executa a função Python usando **espaços reservados** simbólicos (rastreadores) com `shape` e `dtype`, mas sem valores numéricos, registrando cada primitiva de tensor em um grafo enquanto desenrola laços estáticos do Python.

<!--en:813d698d-->
- **Conversão e cache (`jax.jit`):** `jax.jit` rastreia uma representação tipada `jaxpr`, que o XLA converte em kernels fundidos de GPU armazenados em cache pela forma e pelo dtype de entrada.

<!--en:2aaed29f-->
::: {.slide title="Três Formas pelas Quais um Rastreador Trata Desvios Dependentes de Dados" only="pytorch"}

<!--en:e9cfaa0d-->
[Fluxo de Controle]{.kicker}

<!--en:e2c608a3-->
- **1. Congelar (`torch.jit.trace`):** registra apenas o ramo tomado por uma entrada de exemplo — rápido, mas **silenciosamente incorreto** quando novas entradas tomam o outro ramo.

<!--en:099f78fb-->
- **2. Recusar (`fullgraph=True`):** gera um erro em tempo de rastreamento e exige primitivas de grafo (`torch.where` ou `torch.cond`) dentro de um único programa fundido.

<!--en:3e503c19-->
- **3. Recorrer ao Python (padrão de `torch.compile`):** insere uma **quebra de grafo**, sincronizando a GPU com o Python para avaliar o `if` antes de disparar o Grafo 2.

<!--en:95539374-->
::: {.slide title="Três Formas pelas Quais um Rastreador Trata Desvios Dependentes de Dados" only="jax"}

<!--en:e9cfaa0d-2-->
[Fluxo de Controle]{.kicker}

<!--en:f0340d49-->
- **1. Congelar:** registra apenas o ramo tomado por uma entrada de exemplo — rápido, mas **silenciosamente incorreto** quando novas entradas tomam o outro ramo.

<!--en:aa74b647-->
- **2. Recusar (`jax.jit`):** gera um erro em tempo de rastreamento e exige primitivas de grafo (`jnp.where`/`lax.select` ou `lax.cond`) dentro de um único programa fundido.

<!--en:b94bcc63-->
- **3. Recorrer ao Python:** insere uma **quebra de grafo**, sincronizando a GPU com o Python para avaliar o `if` antes de disparar o Grafo 2.

<!--en:45eb0d3f-->
::: {.slide title="Quebras de Grafo vs. torch.where em torch.compile" only="pytorch" layout="tall-output"}

<!--en:30d41c86-->
[Desvios por Valor no PyTorch]{.kicker}

<!--en:43f98baa-->
Inspecionar uma função com um desvio dependente de dados `if x.sum() > 0:` via `torch._dynamo.explain` mostra como o TorchDynamo divide o programa em torno do desvio:

<!--en:341b715a-->
- **Dois grafos, uma quebra:** o Grafo 1 calcula `x * 2` e o escalar booleano `x.sum() > 0`; o Python bloqueia aguardando o dispositivo para ler esse booleano e despacha o Grafo 2 (`x + 1` ou `x - 1`).

<!--en:893703c4-->
- **Reescrita em grafo único:** substituir `if` por `torch.where(x.sum() > 0, x + 1, x - 1)` (ou `torch.cond`) elimina a barreira de sincronização com o host e captura um único grafo (`fullgraph=True`).

<!--en:1bd2b4f7-->
::: {.slide title="TracerBoolConversionError vs. lax.select em jax.jit" only="jax"}

<!--en:98a6e086-->
[Desvios por Valor no JAX]{.kicker}

<!--en:9d846b3c-->
No JAX, tentar converter um array booleano rastreado `x.sum() > 0` em um `bool` do Python dentro de `jax.jit` gera imediatamente `TracerBoolConversionError`:

<!--en:e91d572f-->
- **`jax.lax.select` (ou `jnp.where`):** avalia ambos os ramos leves elemento a elemento dentro de um único `jaxpr` e seleciona a saída no dispositivo sem nenhuma sincronização com o host.

<!--en:75921dac-->
- **`jax.lax.cond`:** compila uma primitiva condicional verdadeira quando apenas o ramo escolhido deve ser executado (por exemplo, para pular uma computação custosa).

<!--en:bf151a78-->
::: {.slide title="Guardas de Forma e Dimensões Simbólicas no Dynamo" only="pytorch"}

<!--en:38a5ae77-->
[Formas Dinâmicas]{.kicker}

<!--en:e01a3cba-->
Como kernels compilados especializam tamanhos de blocos e limites de laços para as formas dos tensores, alterar comprimentos de entrada provoca falhas de guarda e recompilação:

<!--en:1d1ebe6a-->
- **Generalização simbólica automática:** o Dynamo compila uma vez para $n = 8$, reutiliza o kernel em cache na segunda chamada com $n = 8$ e, ao encontrar $n = 16$, recompila com uma dimensão inteira simbólica (`SymInt` `s77`) que atende $n = 32$ sem nova compilação.

<!--en:c7d6ada6-->
::: {.slide title="Especialização para Formas Estáticas e Cache em jax.jit" only="jax"}

<!--en:8b31df1d-->
[Formas Estáticas]{.kicker}

<!--en:5cbdc3cf-->
`jax.jit` armazena em cache executáveis compilados pelo XLA indexados pelos valores estáticos exatos de `shape` e `dtype` de cada argumento:

<!--en:e59c6465-->
- **Efeitos colaterais rodam apenas durante o rastreamento:** o `print` do Python é executado na primeira chamada de cada comprimento distinto ($8, 16, 32$), enquanto a segunda chamada de comprimento $8$ aciona diretamente o cache compilado sem reexecutar o Python.

<!--en:122ef6af-->
::: {.slide title="Tratando Sequências de Comprimento Variável sem Recompilação"}

<!--en:a8f5cb57-->
[Agrupamento em Faixas e Preenchimento]{.kicker}

<!--en:2ca990ea-->
- **Comprimentos irregulares sem preenchimento ($100, 128, 75$):** cada novo comprimento de sequência dispara uma pausa de compilação de vários segundos, degradando o laço de treinamento.

<!--en:c941a3ce-->
- **Agrupamento em potências de dois / múltiplos de 64:** preencher os comprimentos $100$ e $75$ com tokens mascarados até a faixa $128$ compila e armazena em cache **apenas 1 kernel**.

<!--en:17435d92-->
- **Lotes finais de época:** passe sempre `drop_last=True` (ou preencha o lote final) ao compilar para formas estáticas ou reproduzir grafos CUDA.

<!--en:8e7c1fad-->
::: {.slide title="A Fusão de Operadores Elimina Viagens à DRAM Fora do Chip"}

<!--en:abb92aa8-->
[Fusão de Operadores]{.kicker}

<!--en:df199337-->
- **Intermediários residentes em registradores:** um kernel fundido carrega cada elemento $x_i$ da DRAM uma vez, avalia todas as $8$ operações de `gelu_ish` nos registradores do chip e grava o resultado final na DRAM uma vez:
  $$\textrm{Traffic Reduction} \;=\; \frac{\textrm{bytes moved (eager)}}{\textrm{bytes moved (fused)}} \;=\; \frac{(10\textrm{ reads} + 8\textrm{ writes})\, n b}{(1\textrm{ read} + 1\textrm{ write})\, n b} \;=\; 9\times$$

<!--en:ecfacf5c-->
::: {.slide title="A Função gelu_ish Fundida Roda 9× Mais Rápido Conforme Previsto pelos Bytes"}

<!--en:6b0b22da-->
[Medindo a Fusão]{.kicker}

<!--en:7ec80de5-->
Mesmo após a fusão, `gelu_ish` realiza apenas $\sim 12\text{ FLOPs}$ por $8\text{ B}$ em `float32` ($I \approx 1.5 \ll 82\text{ FLOP/byte}$), de modo que tanto a versão eager quanto a compilada permanecem limitadas por largura de banda:

<!--en:9a5eef42-->
Verifique sempre `allclose` primeiro, pois a fusão pelo compilador pode reordenar adições em ponto flutuante. Ambas as versões operam a $0.6\text{--}0.9\text{ TB/s}$, e o kernel compilado roda **$8\text{--}11\times$ mais rápido**, confirmando a razão de $9\times$ na contagem de bytes.

<!--en:f020f291-->
::: {.slide title="Impacto da Fusão de Ativações dentro de um Bloco GPT de 1B"}

<!--en:0f41375a-->
[Fusão na FFN do Transformer]{.kicker}

<!--en:fb020f12-->
- **Independente da contagem de tokens $M$:** em $M = 8{,}192$ tokens ($d = 2048$, oculta $4d = 8192$), as duas GEMMs da FFN em `bf16` levam $\sim 3.3\text{ ms}$ a $165\text{ TFLOP/s}$.

<!--en:fbf2ba05-->
- **Ativação em modo eager vs. fundida:** `gelu_ish` de 8 operações sem fusão move $2.25\text{ GiB}$ ($\sim 2.4\text{ ms}$, ou **$72\%$ do tempo das GEMMs**); a fusão reduz o tráfego em $9\times$ para $256\text{ MiB}$ ($\sim 0.27\text{ ms}$, $< 8\%$ do tempo das GEMMs).

<!--en:b0aecc63-->
::: {.slide title="O Que Compiladores Fundem vs. Algoritmos de Kernels em Blocos Manuais"}

<!--en:6f0bb91f-->
[Escopo da Fusão]{.kicker}

<!--en:8fcb6ff5-->
- **Fundidos automaticamente:** cadeias elemento a elemento (ativações, somas residuais, AdamW) e reduções por linha residentes em SRAM (RMSNorm, softmax por linha) colapsam em 1 leitura + 1 escrita.

<!--en:74389371-->
- **Delegados a bibliotecas GEMM:** produtos de matrizes densas ($\mathbf{X}\mathbf{W}$) já rodam perto de $P$ via blocos do cuBLAS/CUTLASS, fundindo opcionalmente epílogos de viés/ativação.

<!--en:54566e14-->
- **Exigem algoritmos em blocos personalizados:** evitar a matriz de atenção $T \times T$ na DRAM exige o reescalonamento online do softmax do FlashAttention ao longo de blocos de K/V.

<!--en:9b7a3c79-->
::: {.slide title="Contabilizando um Passo Completo de Treinamento de um MLP de 4 Camadas"}

<!--en:50434989-->
[Previsão do Passo Completo]{.kicker}

<!--en:f84656f2-->
Considere um passo completo de treinamento (passagem direta, perda MSE, passagem reversa e atualização do SGD) para um MLP de 4 camadas de largura $1024$ com ativações `gelu_ish` em lote $B = 512$ em `float32` (Tensor Cores em `tf32`, $P = 82.6\text{ TFLOP/s}$):

<!--en:2211e57e-->
- **Piso de computação ($0.14\text{ ms}$):** quatro multiplicações de matrizes diretas e sete reversas (a primeira camada não precisa de gradiente de entrada) realizam $11 \times 2 \cdot 512 \cdot 1024^2 \approx 1.18 \times 10^{10}\text{ FLOPs}$, levando $0.14\text{ ms}$ a $82.6\text{ TFLOP/s}$.

<!--en:7c74e082-->
- **Piso de largura de banda ($0.10\text{ ms}$):** transmitir os $16\text{ MiB}$ de parâmetros e os $2\text{ MiB}$ de ativações ao longo de $\sim 6$ passagens move $\sim 96\text{ MiB}$, levando $0.10\text{ ms}$ a $1\text{ TB/s}$ ($\sim \mathbf{0.25\text{ ms}}$ de trabalho total no dispositivo).

<!--en:0aeeeb76-->
- **Piso de disparo em modo eager ($> 1.0\text{ ms}$):** a execução eager despacha $> 100$ pequenas operações a $h \ge 10\,\mu\text{s}$ cada uma, tornando o passo em modo eager **limitado por sobrecarga** por um fator de $5\text{--}10\times$.

<!--en:330c08a8-->
::: {.slide title="Compilando o Passo de Treinamento: Quebras de Grafo e Disparos" only="pytorch"}

<!--en:8600c8d3-->
[Compilação do Passo Completo]{.kicker}

<!--en:0741e018-->
Aplicar o `torch.compile(train_step)` padrão ao passo do MLP de 4 camadas produz uma aceleração inferior a $2\times$ sobre a execução eager, permanecendo $5\text{--}10\times$ mais lento que o piso de $0.25\text{ ms}$ do dispositivo:

<!--en:df1727e7-->
- **Por que o `torch.compile` padrão continua limitado por sobrecarga aqui:** chamar `torch.autograd.grad` dentro de `train_step` causa uma quebra de grafo (`graphs: 2`), e o envoltório em Python do Inductor ainda dispara cada kernel compilado individualmente a partir da CPU.

<!--en:9d21f68c-->
::: {.slide title="Compilando o Passo de Treinamento em um Único Programa XLA" only="jax"}

<!--en:8600c8d3-2-->
[Compilação do Passo Completo]{.kicker}

<!--en:9533b79f-->
Aplicar `jax.jit(train_step)` captura a passagem direta, `jax.value_and_grad` e a atualização SGD com `jax.tree.map` em um único executável XLA despachado em uma só chamada:

<!--en:d0322705-->
- **Iguala a estimativa no papel de $0.25\text{ ms}$:** o passo compilado roda em $\sim 0.25\text{ ms}$ — cerca de **$100\times$ mais rápido** que o despacho eager sem jit no JAX, pagando-se após apenas algumas centenas de passos.

<!--en:7a6b5f11-->
::: {.slide title="Contagem de Passos de Equilíbrio da Compilação n*"}

<!--en:1daffbcc-->
[Amortizando o Tempo de Compilação]{.kicker}

<!--en:1e58277c-->
Como a captura de grafo, a otimização e a geração de código de kernels exigem um tempo inicial $t_{\textrm{compile}}$ no primeiro passo, a compilação só compensa após $n^*$ passos:

<!--en:38972ab9-->
- **Exemplo resolvido:** quando a compilação leva $t_{\textrm{compile}} = 30\text{ s}$ e economiza $t_{\textrm{eager}} - t_{\textrm{compiled}} = 10\text{ ms/step}$, a execução atinge o equilíbrio em $n^* = 3{,}000\text{ steps}$ — valor pequeno diante de um treinamento de $100{,}000$ passos, mas prejuízo líquido em uma avaliação rápida de $200$ passos.

<!--en:8f28f083-->
- **Caches persistentes de compilação:** compiladores podem armazenar binários compilados em disco, reduzindo $t_{\textrm{compile}}$ em execuções subsequentes de dezenas de segundos para uma fração de segundo.

<!--en:38d8e85d-->
::: {.slide title="Quando a Fusão Não Basta: Sobrecarga de Disparo em Camadas Finas"}

<!--en:f9da750b-->
[Regime de Sobrecarga]{.kicker}

<!--en:1bd5f11e-->
A fusão de operadores não pode mesclar multiplicações consecutivas de matrizes. Considere uma rede de 60 camadas lineares $256 \times 256$ e ativações $\tanh$ em lote $B = 64$ ($120$ operações por chamada direta):

<!--en:2a0089e8-->
- **Trabalho no dispositivo por camada ($\sim 4\text{--}5\,\mu\text{s}$):** cada camada realiza $2 \cdot 64 \cdot 256^2 = 8.4 \times 10^6\text{ FLOPs}$ e move $384\text{ KiB}$ ($< 0.5\,\mu\text{s}$ no modelo roofline, mas $\sim 1\text{--}3\,\mu\text{s}$ por kernel acima do piso de partida do hardware, com $2\text{--}3$ kernels por camada).

<!--en:2482d0b0-->
- **Custo de disparo no host ($120\,h$):** disparar seus $120\text{--}180$ kernels um por um a partir do Python custa $\gtrsim 2\text{ ms}$ de tempo de host contra $\sim 0.3\text{ ms}$ de trabalho na GPU, deixando a GPU ociosa por $\sim 85\%$ do tempo.

<!--en:3a052097-->
::: {.slide title="Grafos CUDA: Grave Uma Vez, Reproduza em Um Único Disparo do Host"}

<!--en:5f680546-->
[Reprodução de Kernels]{.kicker}

<!--en:e0b06ad8-->
- **Fase de captura:** uma execução de aquecimento em um fluxo dedicado grava cada descritor de kernel, forma de grade e ponteiro exato de memória na GPU em um grafo estático.

<!--en:857648b6-->
- **Fase de reprodução (`cudaGraphLaunch`):** uma chamada da CPU entrega todo o grafo de mais de 60 kernels ao escalonador de hardware da GPU, eliminando a sobrecarga $h$ do Python/driver por kernel.

<!--en:fc774bb0-->
- **Contrato estático:** formas e endereços de buffers ficam fixados — não são permitidas formas dinâmicas nem barreiras de sincronização com o host (`item()`, `print`) dentro do grafo.

<!--en:c400a1d0-->
::: {.slide title="A Reprodução de Grafos CUDA Acelera em 7× a Pilha de 60 Camadas" only="pytorch"}

<!--en:cdf86c15-->
[Medindo a Reprodução]{.kicker}

<!--en:5ddde116-->
Comparar `eager`, `torch.compile` padrão (`fused`) e `torch.compile(..., mode='reduce-overhead')` (`replayed`) na pilha de 60 camadas separa a fusão da reprodução de disparos:

<!--en:432b7d5a-->
O `torch.compile` padrão deixa a GPU ocupada por apenas $\sim 15\%$ da chamada porque o Python ainda dispara um por um os kernels do cuBLAS e do Triton de cada camada; `mode='reduce-overhead'` reproduz todos os kernels em um único disparo, reduzindo o tempo da chamada em **$7\times$** até os $\sim 0.3\text{ ms}$ de ocupação do dispositivo.

<!--en:770dd06d-->
::: {.slide title="Buffers de Comandos do XLA Aceleram em 30× a Pilha de 60 Camadas" only="jax"}

<!--en:cdf86c15-2-->
[Medindo a Reprodução]{.kicker}

<!--en:df320349-->
No JAX, `jax.jit` funde cada $\tanh$ diretamente no kernel seguinte de produto de matrizes e reproduz a sequência compilada por meio de um buffer de comandos do XLA (grafo CUDA):

<!--en:48aed660-->
Uma única chamada Python despacha todas as 60 camadas em $0.25\text{ ms}$ ($\sim 2\,\mu\text{s}$ por operação, mantendo a GPU ocupada por $95\%$ da chamada), cerca de **$30\times$ mais rápido** que o despacho eager camada a camada.

<!--en:ab0b7e60-->
::: {.slide title="Reproduzindo o Passo de Treinamento do MLP em Menos de 1 Milissegundo" only="pytorch"}

<!--en:8d056c00-->
[Reprodução do Passo]{.kicker}

<!--en:a4acdd5a-->
Aplicar `mode='reduce-overhead'` ao passo de treinamento do MLP de 4 camadas grava grafos CUDA para os grafos direto/reverso e de atualização, reduzindo o tempo do passo para menos de um milissegundo:

<!--en:3bf48f5a-->
- **Lacuna restante:** a GPU fica ocupada pelos $0.25\text{ ms}$ previstos, enquanto os $\sim 0.5\text{ ms}$ restantes são gastos em Python na quebra de grafo de `autograd.grad` entre os dois grafos reproduzidos.

<!--en:467c6b09-->
::: {.slide title="Quando Não Compilar: Modos Práticos de Falha"}

<!--en:aa8e1c30-->
[Armadilhas Práticas]{.kicker}

<!--en:b933f104-->
Antes de compilar um modelo ou passo de treinamento, verifique quatro modos práticos de falha:

<!--en:572685f2-->
- **Execuções curtas ($N_{\textrm{steps}} < n^*$):** quando um script executa apenas algumas dezenas de lotes de avaliação, o tempo de compilação $t_{\textrm{compile}}$ excederá o tempo total economizado na execução.

<!--en:d63c5674-->
- **Formas irregulares a cada passo:** chamar uma função compilada em uma sequência que cresce $1$ token por passo dispara recompilação contínua, a menos que seja preenchida até faixas fixas.

<!--en:f94069f3-->
- **Leituras no host e registros dentro do grafo:** chamar `print(loss)` ou `if loss.item() < 0.1:` dentro do passo compilado força quebras de grafo ou erros de rastreamento; mantenha o registro de métricas fora da função compilada do passo.

<!--en:1f035f14-->
- **Depuração linha por linha:** rastreamentos de pilha e pontos de parada dentro de kernels fundidos não correspondem linha por linha ao Python; depure sempre a correção numérica em modo eager primeiro.

<!--en:3add741d-->
::: {.slide title="Teste de Conceitos: Acelerações por Fusão, Reprodução e Preenchimento"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:39d9d799-->
Teste sua compreensão com três cenários de projeto de compiladores:

<!--en:f0114d27-->
1. Um softmax por linha sobre uma matriz $R \times d$ em `float32` roda no modo eager como $5$ kernels: `m = max(x)` (1 leitura), `y = x - m` (1 leitura, 1 escrita), `e = exp(y)` (1 leitura, 1 escrita), `s = sum(e)` (1 leitura), `p = e / s` (1 leitura, 1 escrita). Supondo que cada linha caiba na SRAM no chip, qual é a aceleração no tráfego de memória ao fundir o softmax em 1 kernel?

<!--en:75bb7db9-->
2. Um passo dispara $400$ pequenos kernels com $h = 8\,\mu\text{s}$ de tempo de despacho no host cada um, enquanto o tempo total de execução dos kernels na GPU é $1.5\text{ ms}$. Qual regime limita o desempenho e qual é a aceleração máxima obtida pela reprodução de grafos CUDA?

<!--en:975ef343-->
3. Um único passo consiste em um produto de matrizes $8192 \times 8192$ em `bfloat16`. Quanto compilá-lo irá acelerá-lo?

<!--en:557b98b6-->
**Respostas:**

<!--en:e0349d1b-->
1. **Aceleração de $\mathbf{4\times}$:** os 5 kernels em modo eager realizam $5\text{ reads} + 3\text{ writes} = 8 Rd$ transferências (desprezando escalares de linha $O(R)$); uma única redução fundida em SRAM realiza $1\text{ read} + 1\text{ write} = 2 Rd$ transferências ($8/2 = 4\times$).

<!--en:51d80e70-->
2. **Limitado por sobrecarga:** o despacho no host leva $400 \times 8\,\mu\text{s} = 3.2\text{ ms} > 1.5\text{ ms}$. A reprodução de grafos CUDA reduz o despacho no host a um único disparo, encurtando o passo de $3.2\text{ ms} \to 1.5\text{ ms}$ (**aceleração de $\approx 2.1\times$**).

<!--en:659f4fa9-->
3. **$1.0\times$ (sem aceleração):** a GEMM de $8192^2$ já é limitada por computação perto de $165\text{ TFLOP/s}$ dentro de um único kernel cuBLAS; não há transferências elemento a elemento para fundir nem lacunas de disparo para ocultar.

<!--en:f4457fb8-->
::: {.slide title="Resumo: Captura de Grafos, Fusão de Operadores e Reprodução" only="pytorch"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:563b900a-->
| Mecanismo do compilador | Regime alvo | Como funciona | Benchmark concreto do capítulo |

<!--en:8263733d-->
| **Rastreamento simbólico** | Pré-requisito | Executa o Python uma vez sobre espaços reservados de forma/dtype (`TorchDynamo`) | Captura laços estáticos; desvios por valor exigem `torch.where` ou `torch.cond` |

<!--en:59a0788b-->
| **Especialização de forma** | Pré-requisito | Especializa tamanhos de blocos às formas de entrada (guardas `SymInt`) | Sequências irregulares devem ser preenchidas/agrupadas para evitar recompilação |

<!--en:7daea1cf-->
| **Fusão de operadores** | **Limitado por largura de banda** | Mescla cadeias elemento a elemento e reduções por linha em SRAM em 1 leitura + 1 escrita na DRAM | Tráfego de `gelu_ish` de 8 operações cai de $18 \to 2$ arrays (**aceleração de $9\times$**) |

<!--en:dc4b89d7-->
| **Reprodução de grafos CUDA** | **Limitado por sobrecarga** | Grava descritores de disparo de kernels e ponteiros; reproduz tudo em 1 chamada do host | Pilha de 60 camadas de largura 256 acelerada em **$7\times$** |

<!--en:b65fbe32-->
| **Passo de equilíbrio $n^*$** | Verificação de custo | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | Amortiza o custo de compilação de vários segundos ao longo de $> 10^3$ passos de treinamento |

<!--en:6cd48167-->
::: {.slide title="Resumo: Captura de Grafos, Fusão de Operadores e Reprodução" only="jax"}

<!--en:c5a222f8-2-->
[Principais Conclusões]{.kicker}

<!--en:563b900a-2-->
| Mecanismo do compilador | Regime alvo | Como funciona | Benchmark concreto do capítulo |

<!--en:b929d424-->
| **Rastreamento simbólico** | Pré-requisito | Executa o Python uma vez sobre espaços reservados de forma/dtype (`jaxpr`) | Captura laços estáticos; desvios por valor exigem `lax.select` ou `lax.cond` |

<!--en:1d31f496-->
| **Especialização de forma** | Pré-requisito | Especializa tamanhos de blocos às formas de entrada (cache de formas estáticas) | Sequências irregulares devem ser preenchidas/agrupadas para evitar recompilação |

<!--en:7daea1cf-2-->
| **Fusão de operadores** | **Limitado por largura de banda** | Mescla cadeias elemento a elemento e reduções por linha em SRAM em 1 leitura + 1 escrita na DRAM | Tráfego de `gelu_ish` de 8 operações cai de $18 \to 2$ arrays (**aceleração de $9\times$**) |

<!--en:d373e0ed-->
| **Reprodução de grafos CUDA** | **Limitado por sobrecarga** | Grava descritores de disparo de kernels e ponteiros; reproduz tudo em 1 chamada do host | Pilha de 60 camadas de largura 256 acelerada em **$30\times$** |

<!--en:b65fbe32-2-->
| **Passo de equilíbrio $n^*$** | Verificação de custo | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | Amortiza o custo de compilação de vários segundos ao longo de $> 10^3$ passos de treinamento |
