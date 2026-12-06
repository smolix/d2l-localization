<!--en:59c23e2b-->
# Multi-GPU a Partir dos Primeiros Princípios

<!--en:05736597-->
Todo experimento de treinamento até aqui usou uma única GPU, embora nossa estação de trabalho possua quatro. A maneira mais simples de usar todas as $k$ GPUs é o *paralelismo de dados*: entregar a cada GPU uma réplica completa do modelo e $1/k$ de cada minilote, somar os gradientes resultantes entre as GPUs com um *allreduce* e aplicar a mesma atualização de parâmetros em cada placa.

<!--en:a71dde4f-->
Em nossa estação de trabalho, a comunicação entre GPUs trafega via PCIe 4.0 intermediada pela DRAM do host (:numref:`subsec_hw-interconnects`), limitando cada enlace a 32 GB/s nominais — cerca de $30\times$ mais lento do que a memória dedicada de 1 TB/s da placa. Uma segunda GPU só pode encurtar um passo se a computação que ela assume durar mais do que a troca de gradientes (e a sobrecarga de despacho do host) que ela adiciona. Nesta seção construímos o paralelismo de dados manualmente, deduzimos o algoritmo de *allreduce em anel* usado por bibliotecas de comunicação coletiva e construímos um modelo de custo que prevê tempos de passo multi-GPU a partir de constantes medidas individualmente. Testamos nosso modelo na LeNet sobre o Fashion-MNIST, cujos passos minúsculos expõem de forma nítida as sobrecargas fixas do host e de comunicação.

<!--en:6f57d25f-->
No PyTorch, também ativamos multiplicações de matrizes em tf32 e o ajuste automático de convoluções do cuDNN para que kernels de forma fixa operem em sua velocidade de regime permanente:

<!--en:6bd38a5b-->
## Três Maneiras de Dividir

<!--en:abd15161-->
Um modelo e seu minilote podem ser particionados entre dispositivos de três maneiras básicas (:numref:`fig_splitting`):

<!--en:80373bdc-->
* **Paralelismo de dados** replica o modelo em cada dispositivo, divide o minilote entre os dispositivos e soma os gradientes uma vez por passo. Funciona para qualquer modelo que caiba em uma única GPU, embora cada dispositivo ainda mantenha todos os $16N$ bytes do estado de treinamento do Adam em fp32 (:numref:`sec_memory_precision`).

<!--en:b0c529d2-->
* **Paralelismo de pipeline** divide a pilha de camadas entre dispositivos, passando ativações para a frente e gradientes para trás nas fronteiras entre estágios (Exercício :exref:`ex_mg-pipeline`).

<!--en:81c691df-->
* **Paralelismo de tensores** divide matrizes individuais de pesos entre dispositivos (como a AlexNet em duas GPUs de 3 GB em 2012 :cite:`Krizhevsky.Sutskever.Hinton.2012`), comunicando-se várias vezes por camada (Exercício :exref:`ex_mgp-tensor` na :numref:`sec_sharding`).

<!--en:10cc3507-->
![Três maneiras de dividir um modelo entre dois dispositivos, com as células de cada dispositivo em sua própria cor: replicar o modelo e dividir o lote (paralelo em dados); dividir a pilha de camadas (paralelo em pipeline); dividir a largura de cada camada (paralelo em tensores).](../img/mdl-perf-splitting.svg)

<!--en:5b69a774-->
## Paralelismo de Dados Manual

<!--en:3dd20e5e-->
Um passo paralelo em dados em $k$ dispositivos tem quatro estágios (:numref:`fig_data_parallel`): dividir o minilote em $k$ fragmentos iguais; calcular o gradiente de cada fragmento em seu próprio dispositivo; somar os $k$ gradientes por meio de um allreduce para que cada dispositivo receba a soma; e aplicar a atualização idêntica de parâmetros em cada dispositivo. Como todas as réplicas partem de parâmetros idênticos e aplicam atualizações idênticas, elas permanecem sincronizadas sem jamais recopiar os pesos.

<!--en:e294a3f3-->
![Um passo paralelo em dados em duas GPUs. Divide-se o minilote, executam-se passagens direta e reversa idênticas em cada réplica, somam-se os gradientes com um allreduce e, em seguida, aplica-se a atualização idêntica em toda parte.](../img/mdl-perf-data-parallel.svg)

<!--en:be48cf4e-->
### O Modelo e os Dados

<!--en:4cdae828-->
Escrevemos a LeNet (:numref:`sec_lenet`, com ativações ReLU e inicialização de He) como função de uma lista explícita de tensores de parâmetros para que toda cópia entre dispositivos fique visível. Seus 61 706 parâmetros em fp32 ocupam 247 KB, e as 60 000 imagens de treinamento do Fashion-MNIST ocupam 188 MB — tamanho pequeno o bastante para manter uma cópia do conjunto de dados em cada GPU, de modo que o carregamento de dados pelo host nunca entre em nossas medições de tempo.

<!--en:707c5cc7-->
Verificamos que pelo menos duas GPUs estão disponíveis, replicamos a partição de treinamento do Fashion-MNIST em ambos os dispositivos (`train_data`) e sorteamos uma única inicialização compartilhada de parâmetros `base` para todos os experimentos abaixo:

<!--en:284f4fee-->
No JAX, os arrays multidispositivo são posicionados em uma *malha* nomeada de dispositivos via `NamedSharding` e `PartitionSpec` (`P('data')` fragmenta o eixo inicial ao longo do eixo `'data'` da malha; `P()` replica o array completo em cada dispositivo).

<!--en:24c16821-->
### Broadcast e Allreduce

<!--en:56eaa878-->
O *broadcast* copia os parâmetros iniciais para cada dispositivo uma única vez; o *allreduce* soma um tensor por dispositivo e deixa o total em todos os dispositivos.

<!--en:e8dd4a50-->
Escrevemos um allreduce simples em *estrela* (o dispositivo 0 reúne e soma todos os tensores e depois copia a soma de volta).

<!--en:ed1ea4a6-->
Usamos `jax.shard_map` com `jax.lax.psum` (que delega ao NCCL).

<!--en:7b090196-->
Podemos testar `allreduce` posicionando `[1.0, 1.0]` no dispositivo 0 e `[2.0, 2.0]` no dispositivo 1 e verificando que ambos os dispositivos recebem a soma elemento a elemento `[3.0, 3.0]`:

<!--en:e6ff71be-->
### O Passo Paralelo em Dados

<!--en:b61d3f92-->
Com $k$ fragmentos de igual tamanho, a média dos $k$ gradientes da perda média por fragmento é igual ao gradiente do minilote completo (Exercício :exref:`ex_mg-normalization`). Como cada chamada de allreduce incorre em uma latência fixa independentemente do tamanho da mensagem, concatenamos os 10 tensores de gradiente da LeNet em um único vetor plano e realizamos um allreduce por passo. Passar `communicate=False` pula o allreduce para podermos cronometrar a pura computação no dispositivo.

<!--en:6b9ff784-->
### Uma Checagem de um Passo

<!--en:9bca71b5-->
Antes de cronometrar qualquer coisa, verificamos que um passo paralelo em dados em duas GPUs produz a mesma atualização de parâmetros que um passo em uma única GPU sobre os mesmos 256 exemplos (usando aritmética fp32 estrita para que diferenças de algoritmos de convolução sob tf32 não mascarem bugs como esquecer de dividir por $k$).

<!--en:429026e7-->
As atualizações em uma GPU e em duas GPUs concordam até o erro de arredondamento do fp32 (~$10^{-7}$).

<!--en:d5c96c4c-->
## Allreduce em Anel

<!--en:af82eaaf-->
Um allreduce em estrela roteia todo o tráfego pelo dispositivo 0, forçando o hub a enviar e receber $(k-1)S$ bytes para um gradiente de tamanho $S$. A carga do hub cresce a cada dispositivo adicionado, enquanto cada um dos demais dispositivos manipula apenas $S$ bytes em cada direção (:numref:`fig_star_vs_ring`, à esquerda).

<!--en:46a1ceb4-->
![Tráfego de um allreduce em estrela e em anel para $k = 4$. O hub da estrela envia e recebe $(k-1)S$ bytes; em um anel, cada dispositivo envia e recebe $2(k-1)S/k$ bytes, menos que $2S$ para qualquer $k$.](../img/mdl-perf-star-vs-ring.svg)

<!--en:8fc151ff-->
O *allreduce em anel* :cite:`Patarasuk.Yuan.2009,Sergeev.Del-Balso.2018` elimina o hub. Ele organiza os $k$ dispositivos em um anel lógico e distribui o tráfego uniformemente entre eles, dividindo o gradiente de $S$ bytes de cada dispositivo em $k$ blocos de $S/k$ bytes e executando duas fases de $k - 1$ passos cada (:numref:`fig_ring_allreduce`):

<!--en:319ceb4a-->
1. **Reduce-scatter:** em cada um dos $k - 1$ passos, cada dispositivo envia um bloco ao seu sucessor e soma o bloco recebido do seu predecessor à sua cópia local. Após $k - 1$ passos, cada dispositivo detém a soma completa de um bloco distinto.

<!--en:2c314b1d-->
2. **All-gather:** ao longo de outros $k - 1$ passos, os blocos finalizados circulam pelo anel até que cada dispositivo detenha todos os $k$ blocos somados.

<!--en:58410af4-->
Cada dispositivo envia $(k-1)S/k$ bytes por fase, ou no total

<!--en:8d2c9861-->
O tráfego por dispositivo é $S$ para $k = 2$ e permanece estritamente abaixo de $2S$, não importa quantos dispositivos entrem no anel. Além disso, as duas fases são úteis independentemente: o treinamento fragmentado (:numref:`sec_sharding`) usa reduce-scatter para particionar gradientes somados e all-gather para reunir pesos fragmentados.

<!--en:9c031675-->
![Allreduce em anel em quatro GPUs, calculado passo a passo. O reduce-scatter acumula um bloco por dispositivo ao redor do anel; o all-gather distribui em seguida os blocos concluídos. Cada célula conta quantas das quatro contribuições um bloco detém, de modo que um bloco com 4 está completo. Uma célula contornada indica o bloco que uma GPU recebeu naquele passo, e o anel no último painel mostra qual GPU envia para qual.](../img/mdl-perf-ring-allreduce.svg)

<!--en:ddb14c22-->
Implementamos o anel de duas fases em NumPy, rastreando tanto os blocos acumulados em cada dispositivo quanto o total de bytes `sent` por dispositivo:

<!--en:77aaad12-->
Testar `ring_allreduce` em vetores aleatórios de 1024 floats ao longo de $k \in \{2, 4, 8, 16\}$ dispositivos confirma que cada dispositivo recebe a soma exata enviando $2(k-1)S/k$ bytes:

<!--en:4d58eb34-->
Embora os bytes por dispositivo permaneçam limitados por $2S$, um anel executa $2(k-1)$ saltos sequenciais, cada qual pagando latência de partida por salto. Para mensagens pequenas em muitas GPUs, bibliotecas coletivas alternam para algoritmos em árvore de profundidade $\log_2 k$ (Exercício :exref:`ex_mg-latency`).

<!--en:a0b49ef3-->
## Custo de Comunicação e Escalamento

<!--en:c1c8b928-->
### Um Modelo de Custo para um Passo

<!--en:6778fe69-->
Usando o modelo latência–largura de banda :cite:`Hockney.1994,Thakur.Rabenseifner.Gropp.2005`, cada chamada de allreduce paga uma latência fixa de partida $\alpha$ mais um tempo $\beta_{\textrm{link}}$ por byte enviado por cada dispositivo (o inverso da *largura de banda de barramento* do allreduce). Sem sobreposição, um passo em $k$ dispositivos com lote global $B$ e $c$ chamadas de allreduce leva

<!--en:373725b9-->
em que $c = 0$ para $k = 1$. Um segundo dispositivo encurta o passo somente se $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\,\beta_{\textrm{link}}$.

<!--en:57c2f1e9-->
### Latência e Largura de Banda do Allreduce

<!--en:4955fec1-->
Medimos $\alpha$ com um allreduce de 1 float e $\beta_{\textrm{link}}$ com um allreduce de $2^{26}$ floats (268 MB) em duas GPUs:

<!--en:c49eb477-->
Para testar se a :eqref:`eq_dp_cost` prevê o benefício da fusão de gradientes, aplicamos allreduce aos 10 tensores de gradiente da LeNet ($S = 247$ KB no total) separadamente ($c = 10$) versus concatenados em um único vetor plano ($c = 1$), o que deve diferir por $9\alpha$:

<!--en:5ebeb0fe-->
Para um gradiente de 247 KB, nove envelopes extras de mensagem ($9\alpha$) custam mais do que todos os bytes dentro deles — razão pela qual bibliotecas de paralelismo de dados em produção empacotam gradientes pequenos em grandes buckets antes de comunicar (:numref:`sec_multi_gpu_concise`).

<!--en:7de54855-->
### LeNet em Uma e Duas GPUs

<!--en:1e23d648-->
Antes de executar a LeNet em duas GPUs, vamos perfilar seu trabalho local em uma única GPU para um minilote de 256 exemplos:

<!--en:e997b6f6-->
A GPU fica ociosa durante a maior parte do passo: a LeNet com tamanho de lote 256 é limitada por sobrecarga, de modo que seu tempo de passo iguala o tempo de despacho do host $h_{\textrm{step}}$. Consequentemente, reduzir o lote pela metade de 256 para 128 em uma GPU mal altera o tempo de passo, ao passo que acionar duas GPUs a partir de uma única thread do host leva aproximadamente $2 h_{\textrm{step}}$ (:numref:`fig_one_launcher`):

<!--en:c32b8cd2-->
Incorporar o piso de despacho de host único $k\,h_{\textrm{step}}$ ao lado do tempo de computação no dispositivo $t_{\textrm{dev}}(B/k)$ refina a :eqref:`eq_dp_cost` para

<!--en:3d2e3ee2-->
![Um passo limitado pelo host em duas GPUs, ilustrado como um host que emite o trabalho da GPU 0 e depois o da GPU 1. Cada GPU fica ociosa enquanto o host atende à outra, de modo que um passo cujos kernels são curtos leva cerca de $2h_{\textrm{step}}$ de tempo de host mais a troca.](../img/mdl-perf-one-launcher.svg)

<!--en:52a3b2b4-->
Para testar ambas as previsões de ponta a ponta, escrevemos um laço de treinamento `train` que executa uma época por permutação pré-gerada de exemplos em `orders` e retorna o tempo médio de passo (excluindo a primeira época) e a acurácia de validação:

<!--en:baaf108c-->
Executamos agora `train` por cinco épocas com tamanho de lote global 256 em $k \in \{1, 2\}$ GPUs e comparamos o tempo de passo medido em duas GPUs `t_step[2]` contra tanto a previsão ingênua da :eqref:`eq_dp_cost` quanto o modelo de inicializador único da :eqref:`eq_dp_one-launcher`:

<!--en:81bfecd0-->
Ambas as execuções atingem a mesma acurácia de teste, e a :eqref:`eq_dp_one-launcher` prevê com precisão a desaceleração em duas GPUs: no lote 256, a troca de gradientes da LeNet é minúscula (~0.1 ms), e o gargalo é alimentar duas GPUs a partir de um único inicializador no host.

<!--en:a925d5e9-->
### Escalamento Forte e Fraco, e Minilotes Maiores

<!--en:3271f9db-->
Benchmarks multi-GPU seguem uma de duas convenções: o *escalamento forte* mantém o lote global $B$ fixo conforme $k$ cresce (visando concluir o mesmo passo mais rápido), enquanto o *escalamento fraco* mantém o lote por GPU $b$ fixo para que o lote global cresça como $kb$ (visando $k\times$ de vazão em exemplos/s, embora lotes globais maiores alterem a dinâmica de otimização, :numref:`sec_batch_size`). O escalamento forte é o regime da *lei de Amdahl* :cite:`Amdahl.1967`: a parte do passo que não se paraleliza, aqui o inicializador do host e a troca de gradientes, limita o ganho de velocidade por mais GPUs que adicionemos. O escalamento fraco é o regime da *lei de Gustafson* :cite:`Gustafson.1988`: quando o trabalho cresce com o número de processadores, a parte serial encolhe em relação a ele, e a vazão pode continuar crescendo.

<!--en:d63a11c9-->
Pela :eqref:`eq_dp_one-launcher`, uma segunda GPU melhora a vazão em escalamento fraco ($2\,t(1)/t(2) > 1$) quando

<!--en:8b28db30-->
Uma segunda GPU nunca ajuda quando $t_{\textrm{dev}}(b) \le h_{\textrm{step}}$; uma vez que $t_{\textrm{dev}}(b)$ supera $2h_{\textrm{step}}$ e o tempo de troca, o ganho de velocidade aproxima-se de 2. Testamos isso para $b \in \{256, 4096, 32768\}$ exemplos por GPU:

<!--en:2a68a27e-->
Em $b = 256$, a segunda GPU não traz nenhum ganho de velocidade; em $b = 32{,}768$, o trabalho no dispositivo supera com folga $2h_{\textrm{step}}$ e a troca de gradientes de 247 KB, quase dobrando a vazão conforme previsto.

<!--en:30ac03ff-->
## Resumo

<!--en:2259d3b8-->
O paralelismo de dados replica o modelo em $k$ dispositivos, calcula gradientes sobre $1/k$ do minilote por dispositivo e soma os gradientes via allreduce antes de atualizar. O allreduce em anel decompõe a soma em um reduce-scatter seguido de um all-gather, enviando $2(k-1)S/k < 2S$ bytes por dispositivo ao longo de $2(k-1)$ saltos. Nosso modelo de custo do passo na :eqref:`eq_dp_one-launcher` combina o tempo de computação no dispositivo, a sobrecarga de despacho de host único $k\,h_{\textrm{step}}$, a latência por chamada $c\alpha$ e o custo de largura de banda $2(k-1)S\beta_{\textrm{link}}/k$, explicando por que concatenar pequenos tensores de gradiente economiza $9\alpha$ e por que uma segunda GPU só acelera o treinamento quando a computação por GPU no dispositivo dura mais que o despacho do host e a comunicação.

<!--en:2294243a-->
## Exercícios

<!--en:3664279c-->
1. **Paralelismo de dados versus de pipeline.** Considere uma pilha de $L$ camadas lineares sem viés de largura $d$ em fp32 treinada em duas GPUs com tamanho de lote $B$. O paralelismo de dados aplica allreduce a todos os gradientes de pesos; o paralelismo de pipeline em dois estágios (:numref:`fig_splitting`) posiciona $L/2$ camadas em cada GPU e envia $B \times d$ ativações para a frente e gradientes para trás através do corte.
    1. Conte os bytes transferidos por passo em cada esquema, avalie ambos para $L = 32, d = 4096, B = 256$ e encontre a condição sobre $(B, L, d)$ para que o paralelismo de dados mova menos bytes.
    1. Quando o lote é dividido em $m$ microlotes de pipeline :cite:`Huang.Cheng.Bapna.ea.2019`, deduza a fração de bolha (ociosidade) de cada GPU em um pipeline de dois estágios e avalie-a para $m = 1$ e $m = 8$.
   :exlabel:`ex_mg-pipeline`

<!--en:7d330d70-->
2. **Normalização de gradientes.** Compare duas receitas paralelas em dados para o gradiente ao longo de $k$ fragmentos de um lote de $B$ exemplos: a Receita A soma as perdas por exemplo em cada dispositivo, soma os gradientes entre os dispositivos e divide por $B$; a Receita B tira a média das perdas por exemplo em cada dispositivo e tira a média dos $k$ gradientes dos dispositivos.
    1. Mostre que ambas produzem exatamente o gradiente médio do lote completo quando todos os fragmentos contêm $B/k$ exemplos.
    1. Para um modelo de linguagem que tira a média da perda sobre tokens, suponha que dois fragmentos contenham 3000 e 1000 tokens. Encontre o peso relativo que a Receita B atribui a um token em cada fragmento e modifique a Receita B para que seja exata para contagens desiguais de tokens.
   :exlabel:`ex_mg-normalization`

<!--en:4a712844-->
3. **Ganho de velocidade em escalamento forte.** Modele o tempo de computação do fragmento como $t_{\textrm{compute}}(s) = t_0 + s\,t_1$ e despreze $\alpha$, de modo que pela :eqref:`eq_dp_cost` com lote global fixo $B$:
   $$t_{\textrm{step}}(k) = t_0 + \frac{B\,t_1}{k} + \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.$$
    1. Mostre que o ganho de velocidade em escalamento forte $R(k) = t_{\textrm{step}}(1) /
       t_{\textrm{step}}(k) > 1$ vale para algum $k > 1$ se e somente se valer para todo $k > 1$, e encontre $\lim_{k \to \infty} R(k)$.
    1. Para $N = 11.2$M parâmetros em fp32, $t_0 = 2$ ms, $t_1 = 0.2$ ms/exemplo e $B = 256$, avalie $R(2)$, $R(4)$ e $\lim_{k \to \infty} R(k)$ para larguras de banda de barramento de 20 GB/s e 5 GB/s, e encontre a largura de banda mínima de barramento para obter qualquer ganho de velocidade.
    1. Recalcule $R(4)$ e $\lim_{k \to \infty} R(k)$ a 5 GB/s quando os gradientes são comunicados em bf16 ($S$ reduzido pela metade).

<!--en:af35d421-->
4. [code] **Allreduce em anel manual.** ●
    1. Para $k$ dispositivos mantendo $S$ bytes cada, compare o total de bytes movidos e os bytes enviados/recebidos pelo dispositivo mais ocupado entre os allreduces em estrela e em anel. Preveja a razão entre seus tempos quando todos os $k$ enlaces bidirecionais operam concorrentemente versus quando todas as transferências compartilham um único barramento sequencialmente.
    1. Implemente `ring_allreduce(data)` em PyTorch usando `chunk` e cópias explícitas `.to()`, verifique-o contra `allreduce` para $k \in \{2, 3, 4\}$ e meça o desempenho de ambos em 64M floats por dispositivo para $k = 2$ e $k = 4$.

<!--en:62688d4b-->
4. [code] **Allreduce em anel manual.** ●
    1. Para $k$ dispositivos mantendo $S$ bytes cada, compare o total de bytes movidos e os bytes enviados/recebidos pelo dispositivo mais ocupado entre os allreduces em estrela e em anel. Preveja a razão entre seus tempos quando todos os $k$ enlaces bidirecionais operam concorrentemente versus quando todas as transferências compartilham um único barramento sequencialmente.
    1. Implemente `ring_allreduce` dentro de `jax.shard_map` usando `jax.lax.ppermute` e `jax.lax.axis_index`, verifique-o contra `jax.lax.psum` para $k \in \{2, 4\}$ e meça seu desempenho em 64M floats por dispositivo.

<!--en:635629a4-->
5. **Latência no allreduce.** ● Se um salto de $n$ bytes leva $\alpha_{\textrm{hop}} + n\,\beta_{\textrm{link}}$, um allreduce em anel de $2(k-1)$ passos leva
   $$t_{\textrm{ring}} = 2(k-1)\left(\alpha_{\textrm{hop}} + \frac{S}{k}\,\beta_{\textrm{link}}\right),$$
   enquanto um allreduce em árvore binária (soma para cima, broadcast para baixo em $2\log_2 k$ passos de $S$ bytes) leva
   $$t_{\textrm{tree}} = 2\log_2 k \left(\alpha_{\textrm{hop}} + S\,\beta_{\textrm{link}}\right).$$
    1. Compare como os termos de latência e de largura de banda de cada algoritmo escalam com $k$. Para $k = 8$, $\alpha_{\textrm{hop}} = 10$ µs e largura de banda de barramento de 20 GB/s, encontre o tamanho de mensagem de cruzamento $S$ abaixo do qual a árvore é mais rápida.
    1. Em $k = 2$, expresse o tamanho de mensagem de meio desempenho $S_{1/2}$ (em que a latência fixa iguala o tempo de transferência) em termos de $\alpha$ e $\beta_{\textrm{link}}$, avalie-o a partir das suas medições na :numref:`subsec_mg-accounting` e compare-o com os tamanhos de buckets de gradientes da :numref:`sec_multi_gpu_concise`.
   :exlabel:`ex_mg-latency`

<!--en:50e76aef-->
[Discussões](https://d2l.discourse.group/t/36791)

<!--en:8fa21526-->
Coletivas Distribuídas e Paralelismo de Dados do Zero<br>**taxonomia de paralelismo · broadcast e allreduce · allreduce em anel · modelo de custo do passo · escalamento forte e fraco**

<!--en:6036df64-->
::: {.slide title="Quando uma Segunda GPU Realmente Encurta um Passo?"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:0130dcac-->
- **O dividendo de computação:** dividir um minilote de $B$ exemplos entre $k$ GPUs reduz o trabalho local das passagens direta e reversa de cada GPU para $B/k$ exemplos.

<!--en:a88ab654-->
- **O imposto de comunicação e lançamento:** todas as $k$ GPUs precisam somar seus gradientes de $S$ bytes via PCIe ($\le 32\text{ GB/s}$ contra $1\text{ TB/s}$ na DRAM da placa), e um laço de host em thread única paga $k \cdot h_{\textrm{step}}$.

<!--en:6b7ec50b-->
- **Regra de equilíbrio:** uma segunda GPU acelera um passo **se e somente se** o tempo de computação economizado superar a transferência entre GPUs mais a sobrecarga adicional de despacho.

<!--en:f97bd025-->
::: {.slide title="Três Maneiras de Particionar o Treinamento entre Dispositivos"}

<!--en:35e676d9-->
[Taxonomia de Paralelismo]{.kicker}

<!--en:0c46952d-->
- **Paralelismo de dados (DP):** replica o modelo completo ($16N$ bytes para o Adam em `fp32`) em cada GPU, fragmenta o minilote ao longo do eixo de lote e troca gradientes uma vez por passo via **allreduce**.

<!--en:1733e9c3-->
- **Paralelismo de pipeline e de tensores (PP / TP):** particiona a profundidade do modelo (estágios de camadas) ou a largura (matrizes individuais de pesos) entre GPUs quando um modelo é grande demais para uma placa, comunicando ativações nas fronteiras entre camadas.

<!--en:b2f1f30a-->
::: {.slide title="Anatomia de um Passo de Treinamento Paralelo em Dados"}

<!--en:58145270-->
[Paralelismo de Dados]{.kicker}

<!--en:a3376b57-->
- **Quatro estágios por passo:** (1) dividir o minilote de $B$ exemplos em $k$ fragmentos disjuntos de $B/k$ exemplos; (2) executar passagens direta e reversa independentemente em cada GPU; (3) somar os $k$ gradientes locais via **allreduce**; (4) aplicar o passo idêntico do otimizador em cada GPU.

<!--en:e0992976-->
- **Invariante de pesos sincronizados:** como todas as réplicas partem dos mesmos parâmetros transmitidos por broadcast e aplicam atualizações de gradiente idênticas, seus pesos permanecem idênticos indefinidamente sem novo broadcast.

<!--en:5c85d900-->
::: {.slide title="Primitivas de Broadcast e Allreduce"}

<!--en:c1bde34a-->
[Primitivas Coletivas]{.kicker}

<!--en:e8e87cfb-->
O paralelismo de dados apoia-se em duas operações de comunicação coletiva entre $k$ dispositivos:

<!--en:a48921b1-->
- **`broadcast(params, devices)`:** copia os parâmetros iniciais do modelo do dispositivo $0$ para todos os $k$ dispositivos uma única vez no início do treinamento.

<!--en:7fd2e9d9-->
- **`allreduce(grads)`:** soma um tensor $x_j$ de cada dispositivo $j \in \{0, \ldots, k-1\}$ e deixa a soma completa $\sum_{j=0}^{k-1} x_j$ em **todos** os dispositivos.

<!--en:c7b24d55-->
::: {.slide title="Média Exata de Gradientes entre k Fragmentos Iguais"}

<!--en:8a5e0542-->
[Invariante Matemático]{.kicker}

<!--en:250ec16c-->
- **Dividir por $k$ é obrigatório:** como cada dispositivo calcula um gradiente local da perda média $\mathbf{g}_j$ sobre $B/k$ exemplos e `allreduce` calcula sua **soma**, dividir por $k$ recupera exatamente o gradiente global.

<!--en:fcab0862-->
- **Bug silencioso se omitido:** esquecer $1/k$ multiplica silenciosamente a taxa de aprendizado por $k$ ($k\eta$), degradando a convergência sem gerar erro.

<!--en:0f836653-->
::: {.slide title="A Checagem de Gradientes de um Passo: 1 GPU vs. 2 GPUs"}

<!--en:2796e9c9-->
[Disciplina de Verificação]{.kicker}

<!--en:44de2b4d-->
Antes de cronometrar qualquer laço multi-GPU, executa-se um passo do SGD sobre $B = 256$ imagens do Fashion-MNIST em $1$ GPU e em $2$ GPUs (em `float32` estrito sem arredondamento `tf32`) a partir exatamente dos mesmos pesos iniciais:

<!--en:449a1999-->
As atualizações de parâmetros em uma GPU e em duas GPUs concordam até o arredondamento de ponto flutuante `float32` ($\sim 10^{-7}$ contra magnitude de atualização $\sim 10^{-2}$), comprovando que o fatiamento em fragmentos, o escalonamento da perda, o allreduce e a divisão por $1/k$ são exatos.

<!--en:4265deab-->
::: {.slide title="Por Que o Allreduce em Estrela Gargala no Dispositivo Hub"}

<!--en:03d92745-->
[Topologia em Estrela vs. Anel]{.kicker}

<!--en:26ed6763-->
- **Allreduce em estrela ($O(kS)$ no hub):** o dispositivo $0$ reúne $(k-1)$ tensores de gradiente de tamanho $S$, soma-os e distribui $(k-1)$ cópias de volta ($12\text{ GB}$ enviados/recebidos em $k=4$ para $S=4\text{ GB}$).

<!--en:c1434770-->
- **Allreduce em anel ($< 2S$ por GPU):** todas as $k$ GPUs circulam blocos de $S/k$ em um anel lógico em $2(k-1)$ passos, enviando $\frac{2(k-1)}{k}S$ bytes cada ($6\text{ GB}$ em $k=4$).

<!--en:c48463af-->
- **Otimalidade em largura de banda:** o tráfego em anel por GPU permanece limitado abaixo de $2S$ mesmo quando $k \to \infty$.

<!--en:c07dd61c-->
::: {.slide title="Allreduce em Anel: Reduce-Scatter Seguido de All-Gather"}

<!--en:fd58ed5e-->
[Allreduce em Anel]{.kicker}

<!--en:f45c6ee7-->
- **Duas fases de $k - 1$ passos sobre blocos de tamanho $S/k$:**
  1. **Reduce-scatter ($k-1$ saltos):** cada GPU envia um bloco de $S/k$ à sua vizinha no anel e soma o bloco recebido ao seu buffer local; após $k-1$ saltos, cada GPU detém a **soma completa de um único fragmento de $1/k$**.
  2. **All-gather ($k-1$ saltos):** os fragmentos de $S/k$ concluídos circulam pelo anel sem adição até que cada GPU detenha todos os $k$ fragmentos somados.

<!--en:4b347960-->
::: {.slide title="Verificando o Tráfego em Anel (< 2S) e a Contagem de Saltos Sequenciais"}

<!--en:e400b837-->
[Simulação em Anel]{.kicker}

<!--en:c44b87b5-->
Cada um dos $2(k-1)$ passos do anel transmite um bloco de $S/k$ bytes por GPU, de modo que o total de bytes enviados por GPU é $\frac{2(k-1)}{k} S < 2S$:

<!--en:25a8f556-->
- **Contrapartida entre largura de banda e latência:** o allreduce em anel é ótimo em largura de banda para tensores grandes ($S$ independente de $k$ conforme $k$ cresce), mas executa $2(k-1)$ saltos sequenciais (cada um pagando latência de partida $\alpha_{\textrm{hop}}$). Para mensagens pequenas em muitas GPUs, o NCCL alterna para árvores de $2\log_2 k$ saltos.

<!--en:327b9a1f-->
::: {.slide title="O Modelo de Custo Latência-Largura de Banda para um Passo Paralelo"}

<!--en:d5c9f8ce-->
[Modelo de Custo do Passo]{.kicker}

<!--en:0399a6cd-->
Pelo modelo latência–largura de banda de Hockney, cada chamada de allreduce paga uma latência fixa de partida $\alpha$ mais um tempo de transferência $\beta_{\textrm{link}}$ por byte enviado por dispositivo (o inverso da *largura de banda de barramento* do allreduce):

<!--en:d6c28674-->
- **$t_{\textrm{compute}}(B/k)$:** tempo local das passagens direta, reversa e do otimizador em um fragmento de $B/k$ exemplos.

<!--en:76af33da-->
- **$c\,\alpha$:** sobrecarga fixa de partida ao longo de $c$ chamadas separadas de allreduce por passo ($c = 0$ quando $k = 1$).

<!--en:50128092-->
- **$\frac{2(k-1)}{k} S \beta_{\textrm{link}}$:** tempo de transferência de bytes para $S$ bytes totais de gradiente por GPU.

<!--en:0cca0108-->
- **Quando $k = 2$ supera $k = 1$:** uma segunda GPU encurta o passo somente se $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\beta_{\textrm{link}}$.

<!--en:e786ebde-->
::: {.slide title="Medindo a Latência Coletiva α e a Largura de Banda β_link"}

<!--en:37794ebb-->
[Calibração do Enlace]{.kicker}

<!--en:e844cf9e-->
Calibram-se $\alpha$ com um allreduce de 1 float ($4\text{ B}$) e $\beta_{\textrm{link}}$ com um allreduce de $2^{26}$ floats ($268\text{ MB}$) entre duas RTX 4090:

<!--en:df4de7d7-->
- **Por que a largura de banda de barramento fica bem abaixo de $32\text{ GB/s}$:** como as RTX 4090 domésticas não possuem NVLink nem acesso ponto a ponto via PCIe, cada byte entre GPUs atravessa o PCIe até a DRAM do host e sai novamente pelo PCIe até a GPU de destino.

<!--en:52d411b4-->
::: {.slide title="Por Que Pequenos Tensores de Gradiente Devem Ser Concatenados"}

<!--en:c132dbe1-->
[Envelopes vs. Bytes]{.kicker}

<!--en:b7f6d050-->
A LeNet tem $10$ tensores de parâmetros (5 pesos, 5 vieses) totalizando $61{,}706$ parâmetros `float32` ($S = 247\text{ KB}$). Aplicar allreduce um por um ($c = 10$) versus concatenados em um único vetor plano ($c = 1$) move exatamente os mesmos $247\text{ KB}$:

<!--en:541113b8-->
**O preço está nos envelopes ($9\alpha$):** para um gradiente de $247\text{ KB}$, $S\beta_{\textrm{link}} \lesssim 100\,\mu\text{s}$, de modo que disparar $9$ allreduces extras custa mais tempo em latência de partida do que transferir todos os bytes do gradiente. Funda ou agrupe em buckets gradientes pequenos sempre antes de comunicar.

<!--en:17ac7de7-->
::: {.slide title="Perfilando a LeNet: Um Passo em GPU Única Limitado por Sobrecarga"}

<!--en:fa4587d3-->
[Perfil do Passo Local]{.kicker}

<!--en:f803ccc6-->
Antes de cronometrar a LeNet em duas GPUs com tamanho de lote global $B = 256$, perfila-se sua computação local (`communicate=False`) em uma única GPU:

<!--en:b8ff765a-->
- **O despacho do host domina:** a GPU fica ocupada apenas por uma pequena fração do passo; a LeNet em $B = 256$ é **limitada por sobrecarga**, de modo que seu tempo de passo em uma GPU é governado pelo tempo de lançamento do host $h_{\textrm{step}}$ em vez da aritmética na GPU.

<!--en:803b901b-->
::: {.slide title="O Gargalo do Inicializador Único: O Trabalho do Host Dobra"}

<!--en:b30a8bf2-->
[Teto de Despacho do Host]{.kicker}

<!--en:c3e0796f-->
- **Reduzir pela metade um lote limitado por sobrecarga não economiza nada:** em $1$ GPU, $b = 128$ leva quase exatamente o mesmo tempo $h_{\textrm{step}}$ que $b = 256$.

<!--en:1405e196-->
- **Uma thread de host acionando $k$ GPUs:** quando um único laço Python despacha kernels para a GPU 0 e depois para a GPU 1, o tempo de lançamento no host escala como $k \cdot h_{\textrm{step}}$.

<!--en:c67dc654-->
::: {.slide title="Prevendo e Medindo a Desaceleração da LeNet em Duas GPUs"}

<!--en:a1c34195-->
[Explicando a Desaceleração]{.kicker}

<!--en:f281d737-->
Substituir $t_{\textrm{compute}}(B/k)$ por $\max(k\,h_{\textrm{step}},\, t_{\textrm{dev}}(B/k))$ contabiliza tanto o despacho do host em thread única quanto a execução no dispositivo:

<!--en:0fbb5176-->
Com lote global $B = 256$, duas GPUs rodam **quase $2\times$ mais devagar** do que uma GPU — não por causa da troca de gradientes de $247\text{ KB}$ ($\sim 0.1\text{ ms}$), mas porque o único inicializador do host leva $2h_{\textrm{step}}$ para emitir trabalho para duas placas.

<!--en:35e03507-->
::: {.slide title="Convenções de Escalamento Forte vs. Escalamento Fraco"}

<!--en:c8157c1f-->
[Leis de Escalamento]{.kicker}

<!--en:941bd99a-->
- **Escalamento forte (lote global fixo $B$, $b = B/k$):** preserva estatísticas exatas do gradiente e visa cortar o tempo real de um único passo em $k\times$, mas encolhe a computação por GPU em relação à comunicação conforme $k$ cresce.

<!--en:4b5af0f2-->
- **Escalamento fraco (lote por GPU fixo $b$, $B = kb$):** mantém constante a computação por GPU para atingir $k\times$ de vazão ($\text{examples/s}$), sujeito ao tamanho crítico de lote $b_{\textrm{noise}}$.

<!--en:4d0e9f05-->
::: {.slide title="Cruzando o Limiar de Escalamento com Minilotes Maiores"}

<!--en:215ac1d4-->
[Amortizando Sobrecargas]{.kicker}

<!--en:389de016-->
Aumentar o tamanho de lote por GPU $b$ de $256 \to 4{,}096 \to 32{,}768$ empurra o tempo de execução no dispositivo $t_{\textrm{dev}}(b)$ além tanto de $2h_{\textrm{step}}$ quanto da troca de gradientes $\alpha + S\beta_{\textrm{link}}$:

<!--en:7d12281b-->
- **Três regimes distintos:** em $b = 256$, $t_{\textrm{dev}} \ll h_{\textrm{step}}$ (nenhum ganho); em $b = 4{,}096$, $t_{\textrm{dev}}$ começa a ultrapassar $h_{\textrm{step}}$; em $b = 32{,}768$, a computação no dispositivo domina tanto o despacho do host quanto o allreduce de $247\text{ KB}$, alcançando um **ganho de velocidade em escalamento fraco de $\sim 2\times$ ($1.97\text{--}1.98\times$)** em duas GPUs.

<!--en:692ecd07-->
::: {.slide title="Teste de Conceitos: Tráfego de Allreduce e Ganho de Velocidade Multi-GPU"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:e8e390cf-->
Use o modelo de custo multi-GPU para responder a duas questões concretas de escalamento:

<!--en:694faba1-->
1. Um GPT de 1B de parâmetros ($N = 10^9$, gradientes `float32` $S = 4\text{ GB}$) é treinado em $k = 8$ GPUs. Quantos bytes a GPU mais ocupada envia por passo em um **allreduce em estrela** versus um **allreduce em anel**?

<!--en:3dda73ed-->
2. Suponha que um passo do GPT de 1B processe $32{,}768$ tokens globalmente ($6N\text{ FLOPs/token}$) a uma taxa efetiva de $35\text{ TFLOP/s}$ por GPU em `bfloat16`. Sem sobreposição de comunicação, qual é o ganho de velocidade em escalamento forte de $k = 2$ GPUs sobre $1$ GPU quando a largura de banda de barramento entre GPUs é (a) $10\text{ GB/s}$ vs. (b) $2.5\text{ GB/s}$?

<!--en:557b98b6-->
**Respostas:**

<!--en:d54608a4-->
1. **O hub da estrela envia $(k-1)S = 7 \times 4 = \mathbf{28\text{ GB}}$** (e recebe $28\text{ GB}$). **O anel envia $\frac{2(k-1)}{k}S = \frac{14}{8} \times 4 = \mathbf{7\text{ GB}}$ por GPU** ($4\times$ menos tráfego de pico por dispositivo, estritamente $< 2S = 8\text{ GB}$).

<!--en:c882b4d1-->
2. **Tempo de computação em 1 GPU:** $\frac{6 \times 10^9 \times 32{,}768}{3.5 \times 10^{13}} \approx \mathbf{5.6\text{ s}}$. **Tempo de computação em 2 GPUs:** $2.8\text{ s}$, mais $S\beta_{\textrm{link}}$ ($k=2$ envia $\frac{2(1)}{2}S = 4\text{ GB}$):
   - **(a) a $10\text{ GB/s}$:** $t_{\textrm{comm}} = 0.4\text{ s} \implies t_{\textrm{step}}(2) = 3.2\text{ s} \implies \textrm{Speedup} = 5.6 / 3.2 = \mathbf{1.75\times}$.
   - **(b) a $2.5\text{ GB/s}$:** $t_{\textrm{comm}} = 1.6\text{ s} \implies t_{\textrm{step}}(2) = 4.4\text{ s} \implies \textrm{Speedup} = 5.6 / 4.4 = \mathbf{1.27\times}$.

<!--en:4e361800-->
::: {.slide title="Resumo: Coletivas, Allreduce em Anel e Modelos de Custo"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:81b0acd6-->
| Conceito / mecanismo | Forma matemática / regra | Valor / comportamento | Papel no treinamento multi-GPU |

<!--en:64aa1861-->
| **Paralelismo de dados** | $\mathbf{g} = \frac{1}{k}\sum_{j=1}^k \mathbf{g}_j$ | Replica o estado $16N$ em $k$ GPUs | Divide o lote $B$ em $k$ fragmentos de $B/k$; soma gradientes 1x/passo |

<!--en:ecbfabea-->
| **Checagem de um passo** | $\|\Delta \boldsymbol{\theta}_{k=2} - \Delta \boldsymbol{\theta}_{k=1}\|_\infty$ | $\le 10^{-7}$ em `fp32` verdadeiro | Detecta divisão por $1/k$ ausente ou bugs no fatiamento de fragmentos |

<!--en:7db98ac0-->
| **Allreduce em anel** | Reduce-scatter + All-gather | $\frac{2(k-1)}{k}S < 2S$ bytes/GPU | Distribui o tráfego uniformemente entre $k$ GPUs em $2(k-1)$ saltos |

<!--en:8814ff88-->
| **Modelo de custo do passo** | $\max(kh_{\textrm{step}}, t_{\textrm{dev}}) + c\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$ | $\beta_{\textrm{link}} = 1 / \textrm{bus BW}$ | Prevê quando adicionar GPUs acelera ou desacelera um passo |

<!--en:c4cdbb08-->
| **Fusão de gradientes** | Concatena $c$ tensores $\to 1$ buffer | Economiza latência $(c - 1)\alpha$ | Elimina sobrecarga de partida por tensor para gradientes pequenos |

<!--en:934a4b19-->
| **Forte vs. fraco** | $B$ fixo vs. $b = B/k$ fixo | Ganho $t(1)/t(k)$ vs. $k t(1)/t(k)$ | Distingue passos individuais mais rápidos de maior vazão total |
