<!--en:412e09c0-->
# Paralelismo de Dados na Prática

<!--en:0ee7f281-->
Na :numref:`sec_multi_gpu`, nosso laço manual paralelo em dados deixou a LeNet mais lenta em duas GPUs por duas razões: uma única thread Python despachava kernels para ambas as GPUs sequencialmente, e o allreduce aguardava até que toda a passagem reversa terminasse, embora os gradientes das últimas camadas já estivessem prontos muito antes.

<!--en:b84b4541-->
Ferramentas de paralelismo de dados em produção eliminam ambos os gargalos: elas executam um processo no host por GPU ou compilam um único programa fragmentado em todas as GPUs, e agrupam gradientes em *buckets* cujos allreduces começam assim que cada bucket enche durante a passagem reversa. Para testar quanto da troca de gradientes pode ser ocultado atrás da computação reversa, passamos da LeNet para a ResNet-18 em imagens de $64 \times 64$ do Fashion-MNIST (2.2G multiplicações-adições por imagem, ~300 FLOPs de treinamento por byte do seu gradiente de 45 MB, mantendo uma RTX 4090 ocupada por ~100 ms por passo de 256 imagens). Verificamos o que o passo paralelo calcula por meio de uma checagem de um passo e medimos o escalamento fraco e forte em uma, duas e quatro GPUs em comparação ao nosso modelo de custo.

<!--en:607aceb6-->
## Paralelismo de Dados em Produção

<!--en:c7dc4357-->
### O Modelo de Execução

<!--en:ea6097a1-->
Todo framework moderno aciona $k$ GPUs usando um de dois projetos de *programa único, múltiplos dados* (SPMD):

<!--en:88ca6568-->
1. **Multiprocesso ($k$ cópias + biblioteca coletiva):** um inicializador dispara $k$ processos Python independentes — um por GPU, cada qual com seu próprio *rank* em $\{0, \ldots, k-1\}$ e sua própria thread de CPU — que sincronizam gradientes via NCCL. Qualquer código Python pode ser executado dentro de cada processo.

<!--en:491cd6bd-->
2. **Programa único particionado por compilador:** o usuário escreve um passo de dispositivo único e anota a fragmentação de suas entradas em uma malha de dispositivos; o compilador particiona a computação e insere e escalona as operações coletivas automaticamente :cite:`Xu.Lee.Chen.ea.2021`.

<!--en:ced4e3e3-->
O PyTorch usa o projeto multiprocesso: `torchrun` inicia $k$ processos e `DistributedDataParallel` (DDP) envolve o modelo. Como um notebook é um único processo, nosso auxiliar `torchrun` grava um script autocontido em um arquivo temporário, executa `torchrun --standalone --nproc-per-node=k` e analisa a saída JSON de cada rank.

<!--en:db9b0d11-->
O JAX usa o projeto particionado por compilador: `nnx.jit` compila um passo de treinamento de dispositivo único, e posicionar parâmetros replicados (`P()`) ao lado de uma entrada fragmentada por lote (`P('data')`) faz com que o particionador Shardy/GSPMD insira o allreduce de gradientes automaticamente.

<!--en:f7aad6d2-->
### Sobrepondo a Comunicação à Passagem Reversa

<!--en:d27667dd-->
Frameworks de produção empacotam gradientes em *buckets* de algumas dezenas de megabytes na ordem inversa das camadas (a ordem em que a retropropagação os produz) e disparam o allreduce assíncrono de cada bucket assim que seu último gradiente fica pronto :cite:`Li.Zhao.Varma.ea.2020` (:numref:`fig_ddp_overlap`).

<!--en:363b5d96-->
![Acima: o allreduce aguarda toda a passagem reversa. Abaixo: os gradientes são agrupados em buckets, e o allreduce de cada bucket começa assim que a passagem reversa o produz. Apenas o último bucket executa após o término da passagem reversa, e os anteriores só ficam ocultos se cada allreduce terminar enquanto a passagem reversa ainda estiver em execução.](../img/mdl-perf-ddp-overlap.svg)

<!--en:05f02a8e-->
O tamanho do bucket equilibra a latência por chamada $\alpha$ contra a sobreposição: buckets minúsculos pagam $\alpha$ muitas vezes, enquanto um único bucket gigante não pode começar até que a passagem reversa termine. Sob o *modelo de buckets* ideal de sobreposição — supondo que os enlaces entre GPUs sejam rápidos o suficiente para concluir cada bucket antes que o próximo encha e que a comunicação não desacelere os kernels reversos concorrentes — todo bucket exceto o último fica oculto atrás da passagem reversa.

<!--en:7d28b52b-->
O DDP fecha o primeiro bucket em 1 MiB e os buckets subsequentes em 25 MiB (`bucket_cap_mb`). Para os 45 MB de gradientes da ResNet-18, o DDP forma três buckets de ~9, 26 e 9 MB (o bucket final de 9 MB contém as camadas iniciais, calculadas por último).

<!--en:3af6d37e-->
O XLA combina allreduces de gradientes até um limiar de 30 MiB (`--xla_gpu_all_reduce_combine_threshold_bytes`), empacotando os 45 MB de gradientes da ResNet-18 em dois pares assíncronos `all-reduce-start` / `all-reduce-done` escalonados concorrentemente com a computação reversa.

<!--en:c6d66c16-->
### O Passo de Treinamento

<!--en:98c1ff7a-->
Definimos a ResNet-18 para imagens pequenas da :numref:`sec_resnet` (marcada com `#@save` para o :numref:`chap_cv`) e contamos seus bytes de gradiente $S$ (45 MB em fp32):

<!--en:c4b82ea0-->
Em seguida, carregamos o Fashion-MNIST e calculamos a contagem de parâmetros `num_params` e o volume de gradientes em fp32 `S` da ResNet-18:

<!--en:3b6eb283-->
Também calculamos os `buckets` de gradientes em ordem reversa de 1 MiB e 25 MiB que o DDP empacota antes de disparar os allreduces.

<!--en:2a8c1699-->
Definimos agora o passo de treinamento paralelo em dados sobre imagens de $64 \times 64$ do Fashion-MNIST:

<!--en:bbdb1767-->
`TRAIN_DDP` envolve `resnet18` em `DDP` e cronometra `train_step` entre processos (com `model.no_sync()` opcional e perfilamento de kernels).

<!--en:45b09c1b-->
`setup` replica o modelo e o conjunto de dados na malha `'data'`, e `train_step` executa uma atualização do SGD compilada com JIT sobre índices de minilote fragmentados `idx`.

<!--en:6b9ff784-->
### Uma Checagem de um Passo

<!--en:9588c6d3-->
Diferentemente da LeNet, a ResNet-18 contém normalização em lote (:numref:`sec_batch_norm`), que normaliza cada canal pela média e variância do seu minilote. Quando um minilote de 256 exemplos é dividido entre duas GPUs, cada GPU normaliza pelas estatísticas do seu próprio fragmento de 128 exemplos (coincidindo com a acumulação de gradientes sobre dois microlotes de 128 exemplos em uma GPU), ou as GPUs sincronizam estatísticas globais de 256 exemplos entre placas? Vamos testar a atualização em duas GPUs contra ambas as referências de uma única GPU.

<!--en:3f4081f7-->
Por padrão, o DDP do PyTorch normaliza o fragmento de cada GPU com estatísticas locais por fragmento — coincidindo com as duas metades acumuladas até ~$10^{-7}$, mas diferindo das estatísticas do lote completo em vários pontos percentuais (converter para `nn.SyncBatchNorm` sincroniza estatísticas globais ao custo de coletivas extras; Exercício :exref:`ex_mgp-syncbn`).

<!--en:e698ab3f-->
Como o eixo de lote é fragmentado ao longo do eixo `'data'` da malha no modo `Auto`, o particionador do XLA calcula as médias e variâncias da normalização em lote globalmente em todo o minilote — coincidindo com o passo de 256 exemplos em uma única GPU e inserindo pequenos allreduces para as estatísticas por canal da normalização em lote ao lado dos dois grandes buffers de gradientes:

<!--en:18691108-->
Compilar `train_step` na malha multi-GPU e aplicar `allreduce_megabytes` revela dois grandes allreduces de gradientes (`big`, com o buffer final registrado como `last_bucket`) ao lado dos pequenos allreduces por canal da normalização em lote:

<!--en:f42cdf9b-->
## Escalamento em Quatro GPUs

<!--en:273845bf-->
Medimos agora o escalamento fraco (256 exemplos por GPU) e o escalamento forte (512 exemplos globalmente) em $k \in \{1, 2, 4\}$ GPUs.

<!--en:f437de37-->
Primeiro medimos $\beta_\textrm{link}$ em um allreduce isolado de 256 MB via NCCL e comparamos duas previsões para o tempo de comunicação exposta $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ sob escalamento fraco:

<!--en:e9dfabbd-->
1. **Sem sobreposição:** todo o allreduce em anel de $S = 45$ MB fica exposto ($\frac{2(k-1)}{k} S \beta_\textrm{link}$).

<!--en:0fb0c95f-->
2. **Sobreposição completa de buckets:** apenas o bucket/buffer final ($last\_bucket$) fica exposto após o término da passagem reversa.

<!--en:bf36961e-->
Chamar `allreduce_beta()` fornece o custo medido do enlace `beta_link`, a partir do qual calculamos `exposed[k]` para $k \in \{2, 4\}$ GPUs sob os modelos sem sobreposição ($2(k-1)S\beta_\textrm{link}/k$) e com sobreposição completa (`last_bucket`):

<!--en:b6403425-->
Avaliamos agora o escalamento fraco em 256 exemplos por GPU (`step_time(k, 256)`) para $k \in \{1, 2, 4\}$ GPUs e comparamos a vazão medida, a eficiência de escalamento e a sobrecarga exposta `weak[k] - weak[1]` contra ambas as previsões:

<!--en:fabf84c6-->
Com ~2.4 GB/s de largura de banda de barramento, um allreduce sem sobreposição de 45 MB leva ~18 ms em duas GPUs e ~28 ms em quatro. Em nossas medições de escalamento fraco, quatro GPUs atingem $3.1\text{--}3.3\times$ a vazão de uma GPU (77–83% de eficiência de escalamento) — acompanhando de perto a previsão *sem sobreposição* e ficando bem abaixo da previsão de sobreposição completa do modelo de buckets.

<!--en:8c2f51ca-->
Sob escalamento forte (lote global fixo de 512 exemplos, de modo que cada uma das $k$ GPUs processa $512/k$ exemplos enquanto o volume de comunicação permanece fixo), a eficiência cai ainda mais em $k = 4$:

<!--en:b5d509d0-->
### Hipóteses do Modelo de Buckets

<!--en:4ca093b8-->
Por que a sobreposição ocultou tão pouco da comunicação? O modelo de buckets supõe que (1) o allreduce de cada bucket comece durante a passagem reversa, (2) o NCCL opere na sua taxa isolada de benchmark e (3) os kernels de computação reversa não fiquem mais lentos quando o NCCL executa ao lado deles. Perfilar a GPU 0 em três configurações — 1 GPU, 2 GPUs sem comunicação e 2 GPUs com comunicação — testa todas as três hipóteses:

<!--en:beb7c03b-->
Executar `profile_step` em $b = 256$ exemplos por GPU nas três configurações — uma GPU, duas GPUs sem sincronização de gradientes e duas GPUs com allreduce — separa o tempo real de passo em tempo de computação no dispositivo e tempo de kernels do NCCL:

<!--en:6292a865-->
Duas GPUs sem comunicação executam o passo exatamente na mesma velocidade de uma GPU, e os kernels do NCCL rodam por 20–22 ms (coincidindo com o benchmark isolado de 18 ms). O que falha é a terceira hipótese: **quando o NCCL executa concorrentemente com a passagem reversa, os próprios kernels de computação ficam 8–13 ms mais lentos**. Em GPUs sem acesso ponto a ponto, o NCCL copia dados pela memória do host usando seus próprios kernels de SM na GPU, que ocupam multiprocessadores de streaming e largura de banda de memória que a passagem reversa usaria caso contrário.

<!--en:44901085-->
Uma flag não documentada do NCCL (`NCCL_SHM_USE_CUDA_MEMCPY=1`, presente no NCCL 2.28–2.30) pode delegar essas cópias na memória do host aos motores de cópia DMA da GPU em microbenchmarks isolados:

<!--en:deda2485-->
A mesma flag causa deadlock no DDP quando seus allreduces se sobrepõem à computação reversa.

<!--en:e5ef6ff2-->
Em GPUs de data center conectadas por NVLink (450–900 GB/s por direção, :numref:`subsec_hw-interconnects`), o allreduce de 45 MB da ResNet-18 leva bem menos de um milissegundo e atinge escalamento quase linear. Mesmo com escalamento ideal, contudo, o paralelismo de dados ainda replica todos os $16N$ bytes de parâmetros e estado do otimizador em cada placa; a :numref:`sec_sharding` particiona esse estado entre as GPUs.

<!--en:30ac03ff-->
## Resumo

<!--en:36948aa3-->
O paralelismo de dados em produção aciona $k$ GPUs seja por $k$ processos independentes sincronizados via NCCL, seja por um único programa particionado por compilador, agrupando gradientes em buckets de 25–30 MiB para sobrepor os allreduces à passagem reversa. Uma checagem de um passo contra referências em uma única GPU revela se a normalização em lote usa estatísticas por fragmento ou estatísticas globais por meio de coletivas extras. Nas nossas quatro RTX 4090 (comunicando-se pela memória do host a 2.4 GB/s de largura de banda de barramento), quatro GPUs entregam $3.1\text{--}3.3\times$ a vazão de uma única GPU sob escalamento fraco, e o perfilamento de kernels mostra que a contenção de SMs causada pelos kernels do NCCL intermediados pelo host corrói a maior parte do tempo economizado ao sobrepor comunicação e computação reversa.

<!--en:2294243a-->
## Exercícios

<!--en:7e19e56e-->
1. [code] **Dividindo os dados.** Em `TRAIN_DDP`, o rank $r$ recebe a fatia iniciada em $(sk + r)b$ no passo $s$ a partir de uma permutação aleatória compartilhada.
    1. Remova `rank` desse deslocamento para que todo processo receba os mesmos $b$ exemplos. Preveja como `step_time` em $k = 2$ e o gradiente médio se comportam, e verifique imprimindo uma soma de verificação do minilote em cada rank.
    1. Restaure o deslocamento, mas atribua a cada rank uma semente aleatória diferente. Qual propriedade da divisão em minilotes é perdida?
    1. Proponha uma asserção leve em tempo de execução que detecte fragmentos de dados idênticos entre ranks logo no primeiro passo.

<!--en:3de9337c-->
1. [code] **Dividindo os dados.** Em `minibatches`, os índices são posicionados com `P('data')`.
    1. Posicione-os com `P()` para que toda GPU receba todos os índices. Preveja quais coletivas o `train_step` compilado contém e como `step_time(2, 256)` se compara a `step_time(1, 256)`, verificando ambos em seguida.
    1. Restaure `P('data')` e, dentro de `train_step`, restrinja `X[idx]` a `NamedSharding(mesh, P(None, 'data'))`, dividindo a altura da imagem entre as GPUs. Quais valores de fronteira GPUs vizinhas precisam trocar para uma convolução $3 \times 3$, e qual coletiva aparece no HLO compilado?

<!--en:77f4c861-->
2. **Extrapolação de escalamento fraco.** Suponha que um passo em $k$ GPUs leve o tempo de uma única GPU $t_1$ mais uma comunicação exposta proporcional ao tráfego em anel $2(k-1)S/k$.
    1. Expresse a eficiência de escalamento fraco $E(k) = t_1 / t_{\textrm{step}}(k)$ em termos de uma única constante, calibre-a no valor medido $E(2)$ e compare sua previsão para $E(4)$ com o valor medido na :numref:`subsec_mgp-scaling`.
    1. Com acumulação de gradientes ao longo de $a$ microlotes de 256 exemplos por GPU (comunicando apenas no último microlote), encontre o menor $a$ que eleva $E(4)$ para 95% e indique como muda o tamanho do lote global.

<!--en:553c3576-->
3. [code] **Tamanho de bucket.** ● Modele a sobreposição de buckets (:numref:`fig_ddp_overlap`) supondo que uma passagem reversa de duração $t_b$ libere $n$ buckets iguais nos instantes $i\,t_b/n$ ($i = 1, \ldots, n$) e que o allreduce de cada bucket leve $\alpha + \tau/n$ sequencialmente, em que $\tau = S\,\beta_\textrm{link}$.
    1. Mostre que a comunicação exposta após o término da passagem reversa é
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       e encontre o $n$ ótimo quando $\tau < t_b$ versus $\tau > t_b$.
    1. Varra `bucket_cap_mb` em `DDP` de 1 MB a 100 MB em $k = 2$ e compare a comunicação exposta medida com o modelo.
   :exlabel:`ex_mgp-buckets`

<!--en:bf6b432e-->
4. [code] **Normalização em lote sincronizada.** ● A checagem de um passo da :numref:`subsec_mgp-production` mostrou que o DDP normaliza cada fragmento com estatísticas locais por padrão.
    1. Converta `model` em `CHECK_DDP` com `nn.SyncBatchNorm.convert_sync_batchnorm` antes de envolvê-lo em `DDP` e repita a checagem. Com qual referência de uma única GPU ele coincide agora?
    1. Conte as coletivas extras por passo adicionadas por `SyncBatchNorm`, meça `step_time` em $k = 2$ e $k = 4$ e explique por que o tempo delas excede seu volume em bytes multiplicado por $\beta_\textrm{link}$.
   :exlabel:`ex_mgp-syncbn`

<!--en:8e21cfd8-->
3. [code] **Tamanho de bucket.** ● Modele a sobreposição de buckets (:numref:`fig_ddp_overlap`) supondo que uma passagem reversa de duração $t_b$ libere $n$ buckets iguais nos instantes $i\,t_b/n$ ($i = 1, \ldots, n$) e que o allreduce de cada bucket leve $\alpha + \tau/n$ sequencialmente, em que $\tau = S\,\beta_\textrm{link}$.
    1. Mostre que a comunicação exposta após o término da passagem reversa é
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       e encontre o $n$ ótimo quando $\tau < t_b$ versus $\tau > t_b$.
    1. Varra `--xla_gpu_all_reduce_combine_threshold_bytes` de 1 MB a 100 MB em novos processos, conte os allreduces de gradientes resultantes e compare a comunicação exposta medida com o modelo.
   :exlabel:`ex_mgp-buckets`

<!--en:20d756af-->
4. [code] **Estatísticas da normalização em lote.** ● Sob `nnx.jit` com eixos de malha `Auto`, a normalização em lote calcula estatísticas globais entre todas as GPUs.
    1. Explique os 74 pequenos allreduces em `allreduce_megabytes(compiled)` a partir do número de camadas `BatchNorm` em `resnet18` e das passagens direta e reversa.
    1. Chame `model.eval()` antes de compilar para que `BatchNorm` use médias móveis em vez de estatísticas do lote, verifique que os pequenos allreduces desaparecem e meça quanto tempo de passo eles custam em $k = 1, 2, 4$.
   :exlabel:`ex_mgp-syncbn`

<!--en:423a7b67-->
[Discussões](https://d2l.discourse.group/t/36792)

<!--en:3f48dac5-->
Paralelismo de Dados Distribuído (DDP) na Prática: Agrupamento em Buckets e Sobreposição<br>**SPMD multiprocesso vs. por compilador · agrupamento de gradientes em buckets · sobreposição na passagem reversa · semântica de BatchNorm · escalamento e contenção de SMs**

<!--en:c39f4f82-->
::: {.slide title="Da LeNet Didática à ResNet-18 Intensiva em Computação" only="pytorch"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:26271afe-->
- **Por que a LeNet travou na §{sec_multi_gpu}:** uma única thread Python despachava sequencialmente para ambas as GPUs ($k \cdot h_{\textrm{step}}$), e o allreduce aguardava até `backward()` terminar.

<!--en:766d3bf2-->
- **Soluções do DDP em produção:** inicia **1 processo por GPU** (`torchrun`), disparando allreduces em buckets *durante* `backward()`.

<!--en:6fb6c76f-->
- **Benchmark da ResNet-18 ($64 \times 64$, $b=256$):** mantém cada RTX 4090 ocupada por $\sim 100\text{ ms/step}$ em $11.2\text{M}$ parâmetros ($S = 45\text{ MB}$), expondo a real sobreposição de comunicação.

<!--en:baf56e1b-->
::: {.slide title="Da LeNet Didática à ResNet-18 Intensiva em Computação" only="jax"}

<!--en:e02fdbdc-2-->
[Motivação]{.kicker}

<!--en:26271afe-2-->
- **Por que a LeNet travou na §{sec_multi_gpu}:** uma única thread Python despachava sequencialmente para ambas as GPUs ($k \cdot h_{\textrm{step}}$), e o allreduce aguardava até `backward()` terminar.

<!--en:01ea7f28-->
- **Solução paralela em dados compilada:** compila **1 programa multi-GPU** (`jax.jit`) cujos allreduces inseridos pelo XLA rodam *durante* a passagem reversa.

<!--en:6fb6c76f-2-->
- **Benchmark da ResNet-18 ($64 \times 64$, $b=256$):** mantém cada RTX 4090 ocupada por $\sim 100\text{ ms/step}$ em $11.2\text{M}$ parâmetros ($S = 45\text{ MB}$), expondo a real sobreposição de comunicação.

<!--en:b26faf98-->
::: {.slide title="SPMD Multiprocesso: Um Processo Python por GPU" only="pytorch"}

<!--en:728ab2d9-->
[Modelos de Execução]{.kicker}

<!--en:e8d87c33-->
- **SPMD multiprocesso (`torchrun` + `DDP`):** inicia $k$ processos Python independentes (1 por GPU); ganchos do autograd disparam allreduces assíncronos em buckets no NCCL durante `backward()`.

<!--en:39fdb034-->
::: {.slide title="SPMD Particionado por Compilador: Um Programa para k GPUs" only="jax"}

<!--en:728ab2d9-2-->
[Modelos de Execução]{.kicker}

<!--en:104e3863-->
- **SPMD particionado por compilador (`jax.jit` + `Mesh`):** um processo rastreia uma função de dispositivo único anotada com `NamedSharding`; o XLA (GSPMD/Shardy) insere e sobrepõe coletivas NCCL no HLO.

<!--en:d99e3656-->
::: {.slide title="Como o DDP em Produção Corrige o Laço Manual" only="pytorch"}

<!--en:88567b84-->
[PyTorch DDP]{.kicker}

<!--en:12285187-->
- **Despacho paralelo no host ($1 \cdot h_{\textrm{step}}$):** cada um dos $k$ ranks de `torchrun` aciona sua própria GPU concorrentemente, eliminando o gargalo de thread única $k \cdot h_{\textrm{step}}$.

<!--en:5ef8f6b9-->
- **Coletivas NCCL em anel/árvore:** substituem o gather/scatter em estrela limitado pelo hub de $O(kS)$ por coletivas NCCL ótimas em largura de banda de $\frac{2(k-1)}{k}S$.

<!--en:24610f06-->
- **Ganchos reversos em pipeline:** disparam allreduces assíncronos em buckets de $25\text{ MiB}$ em ordem reversa enquanto camadas anteriores ainda estão em retropropagação.

<!--en:227417f6-->
::: {.slide title="Como o Particionamento por Compilador Automatiza o Paralelismo de Dados" only="jax"}

<!--en:d7ab51d6-->
[JIT Fragmentado no JAX]{.kicker}

<!--en:f007d007-->
- **Código de usuário para dispositivo único:** escreve-se um `train_step(model, opt, X, y, idx)` padrão sem `shard_map`, `ravel_pytree` ou `lax.psum` manuais.

<!--en:02f501bb-->
- **Síntese automática de coletivas:** marcar os pesos como replicados (`P()`) e os índices de lote como fragmentados (`P('data')`) instrui o XLA a inserir allreduces de gradientes automaticamente.

<!--en:24644b2a-->
- **Combinação assíncrona de 30 MiB:** o XLA funde allreduces até $30\text{ MiB}$ e escalona computação reversa entre `all-reduce-start` e `all-reduce-done`.

<!--en:51ec55b7-->
::: {.slide title="Um Processo por GPU com torchrun e DDP" only="pytorch"}

<!--en:923104f1-->
[Fluxo Multiprocesso]{.kicker}

<!--en:dd16d8cb-->
`torchrun --standalone --nproc-per-node=k` inicia $k$ processos; cada um vincula-se à sua GPU atribuída via `LOCAL_RANK` e envolve o modelo em `DDP`:

<!--en:43426f53-->
O DDP transmite os parâmetros e buffers iniciais a partir do rank $0$ na construção e registra ganchos do autograd em cada parâmetro para disparar allreduces NCCL em buckets durante `backward()`.

<!--en:627c56f7-->
::: {.slide title="Posicionamento Declarativo em Malha com NamedSharding" only="jax"}

<!--en:081419f0-->
[Fluxo de Fragmentação em Malha]{.kicker}

<!--en:966ce62e-->
No JAX, escreve-se `train_step` como se fosse para uma única GPU, replica-se o modelo (`P()`) e fragmentam-se os índices do minilote (`P('data')`) sobre uma malha `Auto`:

<!--en:ae45aa85-->
Como `model` é replicado (`P()`) enquanto `idx` é fragmentado (`P('data')`), diferenciar a perda média sobre `'data'` requer automaticamente um allreduce ao longo de `'data'` para manter os parâmetros atualizados replicados.

<!--en:fe5a93a6-->
::: {.slide title="Sobrepondo Allreduces em Buckets à Retropropagação"}

<!--en:be09af21-->
[Sobreposição de Comunicação]{.kicker}

<!--en:6fbdd9fc-->
- **Produção de gradientes em ordem reversa:** a retropropagação calcula os gradientes da última camada de saída de volta até a primeira camada de entrada.

<!--en:49953467-->
- **Pipeline entre comunicação e computação:** empacotar gradientes em **buckets** de $25\text{--}30\text{ MiB}$ na ordem inversa dos parâmetros permite que o allreduce de cada bucket execute em um stream de comunicação separado enquanto camadas anteriores ainda estão em retropropagação.

<!--en:5efbf928-->
::: {.slide title="A Contrapartida do Tamanho de Bucket e o Modelo Ideal de Buckets"}

<!--en:e65677b7-->
[Modelo de Buckets]{.kicker}

<!--en:d9fba47b-->
- **Buckets minúsculos ($c \gg 1$) vs. 1 bucket gigante ($c = 1$):** buckets minúsculos pagam a latência $c\alpha$ dezenas de vezes; um bucket gigante aguarda até toda a passagem reversa terminar.

<!--en:1253f937-->
- **Ponto ideal de 25–30 MiB:** sob sobreposição ideal (enlaces rápidos, zero contenção de SMs), todo bucket exceto o bucket final $S_{\textrm{last}}$ fica oculto atrás da retropropagação.

<!--en:0ca0117e-->
::: {.slide title="Agrupamento em Ordem Reversa no PyTorch DDP (1 e 25 MiB)" only="pytorch"}

<!--en:976c295c-->
[Buckets no DDP]{.kicker}

<!--en:1a6f49c1-->
O PyTorch DDP fecha o primeiro bucket em $1\text{ MiB}$ (para que a comunicação comece quase imediatamente) e os buckets seguintes em `bucket_cap_mb = 25` ($25\text{ MiB} = 26.2\text{ MB}$):

<!--en:d6d59017-->
- **Layout de buckets da ResNet-18 ($S = 44.7\text{ MB}$ no total):** percorrer `reversed(list(net.parameters()))` forma três buckets de **$9.5\text{ MB}$, $26.5\text{ MB}$ e $8.7\text{ MB}$** (um único tensor de pesos `Conv2d` final de $9.4\text{ MB}$ já ultrapassa sozinho o primeiro limite de $1\text{ MiB}$).

<!--en:713a9638-->
- **Previsão de sobreposição ideal:** se os dois primeiros buckets ($9.5$ e $26.5\text{ MB}$) terminarem atrás da retropropagação, apenas o bucket final **$S_{\textrm{last}} = 8.7\text{ MB}$** (contendo as primeiras camadas, calculadas por último) permanece exposto, reduzindo a comunicação exposta em **$5\times$**.

<!--en:d6ce97df-->
::: {.slide title="Combinação Assíncrona de Allreduces no XLA (30 MiB)" only="jax"}

<!--en:d3936478-->
[Combinação de Coletivas no XLA]{.kicker}

<!--en:22148851-->
No JAX, o passo `all-reduce-combiner` do XLA funde allreduces de gradientes até um limiar de $30\text{ MiB}$ (`--xla_gpu_all_reduce_combine_threshold_bytes`):

<!--en:5c9d7cd5-->
- **Layout de buffers da ResNet-18 ($S = 44.7\text{ MB}$ no total):** o XLA empacota os gradientes dos parâmetros em dois pares assíncronos `all-reduce-start` / `all-reduce-done` de **$25.8\text{ MB}$** e **$18.9\text{ MB}$**, escalonando convoluções reversas entre `start` e `done`.

<!--en:3db25691-->
- **Previsão de sobreposição ideal:** se o primeiro buffer de $25.8\text{ MB}$ terminar enquanto camadas anteriores retropropagam, apenas o buffer final **$S_{\textrm{last}} = 18.9\text{ MB}$** permanece exposto após o fim da computação reversa.

<!--en:95737bc5-->
::: {.slide title="Checagem de um Passo: BatchNorm por Fragmento no PyTorch DDP" only="pytorch"}

<!--en:f43a71ed-->
[Semântica de BatchNorm]{.kicker}

<!--en:59d1fba6-->
Diferentemente da LeNet, a ResNet-18 contém camadas `BatchNorm2d`. Comparar um passo do DDP em 2 GPUs sobre $256$ imagens contra (a) uma GPU sobre todas as $256$ imagens e (b) uma GPU acumulando duas metades de $128$ imagens revela o que `BatchNorm2d` calcula:

<!--en:2ee742e6-->
- **Estatísticas locais por fragmento por padrão:** o PyTorch DDP normaliza o fragmento de $128$ imagens de cada GPU usando sua **própria média e variância locais**, coincidindo com as duas metades acumuladas até $10^{-7}$ enquanto difere do BatchNorm global de 256 imagens em $\sim 6\%$ da atualização.

<!--en:fda4ab83-->
::: {.slide title="Checagem de um Passo: BatchNorm Global sob Malha Auto no JAX" only="jax"}

<!--en:f43a71ed-2-->
[Semântica de BatchNorm]{.kicker}

<!--en:fdb3a971-->
Comparar um passo de `nnx.jit` em 2 GPUs sobre $256$ imagens contra (a) uma GPU sobre todas as $256$ imagens e (b) uma GPU acumulando duas metades de $128$ imagens revela quais estatísticas o BatchNorm usa:

<!--en:fcdbcc9f-->
- **Estatísticas globais de lote sob fragmentação `Auto`:** como a dimensão de lote é fragmentada ao longo de `'data'` no modo `AxisType.Auto`, o XLA particiona as reduções de média e variância do BatchNorm entre **todas as GPUs globalmente**, acompanhando de perto a atualização de 256 imagens em uma única GPU ($\sim 10^{-5}$, contra $1.7 \times 10^{-2}$ diante de duas metades independentes).

<!--en:8271517a-->
::: {.slide title="Contrapartidas entre BatchNorm Local e SyncBatchNorm" only="pytorch"}

<!--en:6e5c7db9-->
[Sincronizando Estatísticas]{.kicker}

<!--en:42b5f2ad-->
Quando o BatchNorm por fragmento importa, e quanto custa sincronizá-lo?

<!--en:75a578c3-->
- **Quando o BatchNorm local funciona bem:** quando o tamanho do fragmento por GPU $b = B/k$ é grande ($b \ge 32\text{--}64$ imagens/GPU), médias e variâncias por fragmento são estimativas de baixa variância e evitam qualquer barreira de comunicação na passagem direta.

<!--en:c08b1a43-->
- **Quando `nn.SyncBatchNorm` é necessário:** em detecção de objetos ou segmentação com lotes minúsculos por GPU ($b = 1\text{--}4$ imagens de alta resolução/GPU), estatísticas locais são ruidosas demais; `nn.SyncBatchNorm.convert_sync_batchnorm(model)` insere um allreduce em **cada camada BatchNorm** durante as passagens direta e reversa (adicionando dezenas de pontos de sincronização limitados por latência $\alpha$).

<!--en:4ce2697d-->
::: {.slide title="Inspecionando Coletivas Emitidas no HLO Compilado" only="jax"}

<!--en:8b56306d-->
[Coletivas do Compilador]{.kicker}

<!--en:60128aae-->
Analisar o texto HLO compilado (`compiled.as_text()`) com `allreduce_megabytes` confirma tanto os dois buffers combinados de gradientes quanto as reduções globais do BatchNorm:

<!--en:fa62ed27-->
- **Dois grandes buffers + 74 chamadas minúsculas:** os dois grandes allreduces ($25.8\text{ MB}$ e $18.9\text{ MB}$) transportam os $44.7\text{ MB}$ de gradientes de parâmetros; os $74$ pequenos allreduces ($0.10\text{ MB}$ no total) sincronizam médias, variâncias e gradientes de ativação por canal do BatchNorm nas 20 camadas BatchNorm das passagens direta e reversa.

<!--en:535d16b0-->
::: {.slide title="Bugs Silenciosos de Fragmentação de Dados no Treinamento Distribuído"}

<!--en:aa8e1c30-->
[Armadilhas Práticas]{.kicker}

<!--en:155555e4-->
- **Bug 1 (fragmentos idênticos entre ranks):** omitir `rank` no deslocamento da fatia (ou fragmentar índices com `P()`) faz todas as $k$ GPUs calcularem exatamente sobre os mesmos $b$ exemplos, desperdiçando $k-1$ GPUs.

<!--en:877cda21-->
- **Bug 2 (embaralhamentos sem semente compartilhada entre ranks):** permutações aleatórias independentes amostram exemplos *com reposição* entre ranks em vez de particionar a época.

<!--en:1c7303e5-->
- **Defesa no passo 1:** verificar com uma asserção que as somas de verificação dos minilotes diferem entre os ranks enquanto compartilham a semente da época.

<!--en:f9b47f8f-->
::: {.slide title="Limitando a Comunicação Exposta: Sem Sobreposição vs. Bucket"}

<!--en:f71d221d-->
[Previsões Teóricas]{.kicker}

<!--en:ac235475-->
Mede-se primeiro $\beta_{\textrm{link}}$ em um allreduce NCCL isolado de $256\text{ MB}$ ($\sim 2.4\text{ GB/s}$ de largura de banda de barramento, ou $\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$) para calcular os dois limites teóricos para a comunicação exposta $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ sob escalamento fraco:

<!--en:d5005e2e-->
- **Duas previsões claras:** sem sobreposição, a comunicação exposta deve ser de **$\sim 18\text{ ms}$** ($k=2$) e **$\sim 28\text{ ms}$** ($k=4$); com sobreposição ideal de buckets, apenas o último bucket/buffer deve ficar exposto (**$4\text{--}8\text{ ms}$** em $k=2$, **$5\text{--}12\text{ ms}$** em $k=4$).

<!--en:ff262940-->
::: {.slide title="Escalamento Fraco em Quatro GPUs: Vazão de 3.1–3.3×"}

<!--en:71a06e07-->
[Escalamento Fraco Medido]{.kicker}

<!--en:0b28927f-->
Fixar o tamanho de lote por GPU em $b = 256$ imagens/GPU ao longo de $k \in \{1, 2, 4\}$ GPUs mede a vazão em escalamento fraco e a comunicação exposta $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$:

<!--en:1a5b0948-->
Quatro GPUs atingem **$3.1\text{--}3.3\times$ a vazão de uma única GPU** ($77\text{--}83\%$ de eficiência de escalamento), e a comunicação exposta medida coincide com a **previsão sem sobreposição** ($\sim 18\text{ ms}$ em $k=2$, $\sim 28\text{ ms}$ em $k=4$) em vez do modelo ideal de buckets.

<!--en:c8950dcf-->
::: {.slide title="Escalamento Forte em Quatro GPUs: Fatia de Computação Cadente"}

<!--en:e9389891-->
[Escalamento Forte Medido]{.kicker}

<!--en:d16540a6-->
Escalamento forte com lote global fixo $B = 512$ ($b = 512/k$ por GPU), $k \in \{1, 2, 4\}$:

<!--en:d325cd8d-->
- **Por que o escalamento forte cai mais rápido em $k = 4$:** em $k = 4$, cada GPU processa apenas $128$ imagens (reduzindo pela metade o tempo de computação reversa local em relação a $b = 256$), enquanto o volume de allreduce de gradientes de $45\text{ MB}$, $\frac{2(k-1)}{k}S = 1.5\,S$, mantém seu tamanho integral.

<!--en:b794134a-->
::: {.slide title="Por Que a Sobreposição Ocultou Tão Pouco? Perfilando a GPU 0"}

<!--en:c7cfc960-->
[Testando as Hipóteses de Buckets]{.kicker}

<!--en:a25d5f46-->
Para descobrir por que a comunicação exposta coincidiu com a fórmula sem sobreposição mesmo com os buckets disparados durante `backward()`, perfila-se a GPU 0 em três execuções: (1) 1 GPU, (2) 2 GPUs sem comunicação (`no_sync` / `shard_map`) e (3) 2 GPUs com comunicação completa:

<!--en:b7bbd273-->
**A hipótese 3 do modelo de buckets falhou:** embora os kernels de comunicação do NCCL se sobreponham no tempo à retropropagação, **os kernels de computação reversa executados ao lado do NCCL ficam $8\text{--}13\text{ ms}$ mais lentos**, corroendo a maior parte do tempo economizado pela sobreposição.

<!--en:a6a406dd-->
::: {.slide title="Contenção de SMs por Kernels de Cópia do NCCL via Host" only="pytorch"}

<!--en:f08d41f0-->
[Gargalo de Transporte]{.kicker}

<!--en:338f8c3e-->
Por que executar um allreduce do NCCL desacelera kernels concorrentes de convolução nesta estação de trabalho?

<!--en:2927e363-->
- **Como o NCCL move dados sem acesso ponto a ponto (P2P):** como as RTX 4090 domésticas não possuem NVLink nem P2P via PCIe, o NCCL intermedia cada bloco pela DRAM compartilhada do host (`SHM`) executando **kernels dedicados de SM na GPU** que leem/gravam via PCIe e somam blocos nos SMs.

<!--en:b29c6dd8-->
- **Contenção de recursos:** esses kernels de SM do NCCL competem diretamente com os kernels reversos de convolução e GEMM por **multiprocessadores de streaming** e **largura de banda de memória DRAM**.

<!--en:5f0a1604-->
Delegar as cópias intermediadas pelo host para motores de cópia DMA (`NCCL_SHM_USE_CUDA_MEMCPY=1`) multiplica a largura de banda isolada de allreduce em $4\text{--}5\times$, mas causa deadlock no PyTorch DDP quando sobreposto à computação reversa; verifique sempre flags de transporte no laço de treinamento real.

<!--en:ca762d90-->
::: {.slide title="Contenção de SMs por Kernels de Cópia do NCCL via Host" only="jax"}

<!--en:f08d41f0-2-->
[Gargalo de Transporte]{.kicker}

<!--en:338f8c3e-2-->
Por que executar um allreduce do NCCL desacelera kernels concorrentes de convolução nesta estação de trabalho?

<!--en:2927e363-2-->
- **Como o NCCL move dados sem acesso ponto a ponto (P2P):** como as RTX 4090 domésticas não possuem NVLink nem P2P via PCIe, o NCCL intermedia cada bloco pela DRAM compartilhada do host (`SHM`) executando **kernels dedicados de SM na GPU** que leem/gravam via PCIe e somam blocos nos SMs.

<!--en:b29c6dd8-2-->
- **Contenção de recursos:** esses kernels de SM do NCCL competem diretamente com os kernels reversos de convolução e GEMM por **multiprocessadores de streaming** e **largura de banda de memória DRAM**.

<!--en:75df2a19-->
Delegar as cópias intermediadas pelo host para motores de cópia DMA (`NCCL_SHM_USE_CUDA_MEMCPY=1`) multiplica a largura de banda isolada de allreduce em $4\text{--}5\times$, mas um microbenchmark isolado não garante nada sobre o laço sobreposto; verifique sempre flags de transporte no laço de treinamento real.

<!--en:f2f2fd7e-->
::: {.slide title="Intermediação via Host em PCIe vs. Malhas NVLink"}

<!--en:0c8a12a8-->
[Impacto da Interconexão]{.kicker}

<!--en:b31cad40-->
- **PCIe 4.0 doméstico via DRAM do host ($\sim 2.4\text{ GB/s}$ de barramento):** um allreduce de $45\text{ MB}$ em $k=4$ leva $\sim 28\text{ ms}$ e compete por SMs, resultando em $77\text{--}83\%$ de eficiência em escalamento fraco ($3.1\text{--}3.3\times$).

<!--en:9e6c2e94-->
- **NVLink 4/5 de data center ($450\text{--}900\text{ GB/s}$):** o mesmo allreduce de $45\text{ MB}$ termina em $< 0.2\text{ ms}$ via motores dedicados da malha, atingindo $>99\%$ de eficiência de escalamento ($\approx 4.0\times$).

<!--en:7a261daa-->
- **Próxima barreira:** mesmo com NVLink, o DDP replica todos os $16N$ bytes de estado em cada GPU (§{sec_sharding}).

<!--en:94b9cc06-->
::: {.slide title="Teste de Conceitos: Agrupamento em Buckets, BatchNorm e Escalamento" only="pytorch"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:1ee91468-->
Teste o domínio do paralelismo de dados em produção com três questões diagnósticas:

<!--en:7284b3af-->
1. Em que ordem de parâmetros o DDP empacota gradientes em buckets, e por que empacotá-los na ordem direta das camadas ($1, 2, \ldots, L$) inviabilizaria a sobreposição de comunicação?

<!--en:4b6706f7-->
2. Em quatro RTX 4090, o escalamento fraco em $b = 256$ imagens/GPU resultou em $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$ de eficiência ($t_1 \approx 100\text{ ms}$ de computação + $28\text{ ms}$ de allreduce exposto). Ao acumular gradientes ao longo de $a = 5$ microlotes de $256$ imagens por GPU antes de executar o allreduce (`model.no_sync()` nos primeiros $4$ microlotes), qual passa a ser a eficiência de escalamento fraco $E(4)$?

<!--en:df806d12-->
3. Ao executar uma checagem de um passo comparando o treinamento em 2 GPUs contra o treinamento em 1 GPU em uma rede com `BatchNorm`, com qual referência de 1 GPU o `DDP` padrão coincide?

<!--en:557b98b6-->
**Respostas:**

<!--en:71f82d96-->
1. **Ordem inversa dos parâmetros ($L, L-1, \ldots, 1$):** porque `backward()` produz gradientes da camada $L$ de volta até a camada $1$. Um bucket em ordem direta contendo a camada $1$ só poderia ser disparado no final de `backward()`.

<!--en:518d6017-->
2. **$\mathbf{E(4) \approx 95\%}$:** a computação local cresce $5\times$ para $5 \times 100 = 500\text{ ms}$ enquanto o único allreduce permanece em $28\text{ ms}$, resultando em $E(4) = \frac{500}{500 + 28} \approx 94.7\%$ (ao custo de um lote global $5\times$ maior, $B = 5 \times 4 \times 256 = 5{,}120$).

<!--en:eaf3cd9c-->
3. **`DDP`** usa estatísticas por fragmento por padrão (coincidindo com **1 GPU acumulando duas metades de $B/2$**).

<!--en:2de9da18-->
::: {.slide title="Teste de Conceitos: Agrupamento em Buckets, BatchNorm e Escalamento" only="jax"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:1ee91468-2-->
Teste o domínio do paralelismo de dados em produção com três questões diagnósticas:

<!--en:e624febf-->
1. Em que ordem de parâmetros os gradientes devem ser empacotados em buckets, e por que empacotá-los na ordem direta das camadas ($1, 2, \ldots, L$) inviabilizaria a sobreposição de comunicação?

<!--en:a1825221-->
2. Em quatro RTX 4090, o escalamento fraco em $b = 256$ imagens/GPU resultou em $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$ de eficiência ($t_1 \approx 100\text{ ms}$ de computação + $28\text{ ms}$ de allreduce exposto). Ao acumular gradientes ao longo de $a = 5$ microlotes de $256$ imagens por GPU antes de executar o allreduce, qual passa a ser a eficiência de escalamento fraco $E(4)$?

<!--en:d91f24c3-->
3. Ao executar uma checagem de um passo comparando o treinamento em 2 GPUs contra o treinamento em 1 GPU em uma rede com `BatchNorm`, com qual referência de 1 GPU a fragmentação `Auto` coincide?

<!--en:557b98b6-2-->
**Respostas:**

<!--en:71f82d96-2-->
1. **Ordem inversa dos parâmetros ($L, L-1, \ldots, 1$):** porque `backward()` produz gradientes da camada $L$ de volta até a camada $1$. Um bucket em ordem direta contendo a camada $1$ só poderia ser disparado no final de `backward()`.

<!--en:518d6017-2-->
2. **$\mathbf{E(4) \approx 95\%}$:** a computação local cresce $5\times$ para $5 \times 100 = 500\text{ ms}$ enquanto o único allreduce permanece em $28\text{ ms}$, resultando em $E(4) = \frac{500}{500 + 28} \approx 94.7\%$ (ao custo de um lote global $5\times$ maior, $B = 5 \times 4 \times 256 = 5{,}120$).

<!--en:a2264ab8-->
3. **A fragmentação `Auto`** insere reduções entre GPUs para as estatísticas do BatchNorm (coincidindo com **1 GPU no lote completo $B$**).

<!--en:41573c56-->
::: {.slide title="Resumo: Paralelismo de Dados em Produção e Sobreposição" only="pytorch"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:245fd9ed-->
- **Execução SPMD:** `torchrun` + `DDP` ($k$ processos) elimina o gargalo de thread única $k \cdot h_{\textrm{step}}$.

<!--en:6de04781-->
- **Agrupamento em ordem reversa:** empacotar gradientes em buckets de $25\text{--}30\text{ MiB}$ em ordem reversa coloca os allreduces do NCCL em pipeline com a retropropagação.

<!--en:8854fcb2-->
- **Verificação e contenção:** execute sempre uma checagem de 1 passo (detectando bugs de BatchNorm e de fragmentação) e perfile a contenção de SMs em enlaces PCIe intermediados pelo host.

<!--en:d278285f-->
::: {.slide title="Resumo: Paralelismo de Dados em Produção e Sobreposição" only="jax"}

<!--en:c5a222f8-2-->
[Principais Conclusões]{.kicker}

<!--en:92c2b61f-->
- **Execução SPMD:** `jax.jit` + `NamedSharding` (1 programa compilado) elimina o gargalo de thread única $k \cdot h_{\textrm{step}}$.

<!--en:6de04781-2-->
- **Agrupamento em ordem reversa:** empacotar gradientes em buckets de $25\text{--}30\text{ MiB}$ em ordem reversa coloca os allreduces do NCCL em pipeline com a retropropagação.

<!--en:8854fcb2-2-->
- **Verificação e contenção:** execute sempre uma checagem de 1 passo (detectando bugs de BatchNorm e de fragmentação) e perfile a contenção de SMs em enlaces PCIe intermediados pelo host.
