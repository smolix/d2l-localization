<!--en:a74121a0-->
# GPUs, Dispositivos e Memória

<!--en:916eade1-->
Desde a :numref:`sec_oo-design`, nosso `Trainer` aceita um argumento `num_gpus` e o ignora educadamente. Para os modelos minúsculos dos capítulos anteriores, isso quase não importava, pois o treinamento em CPU terminava em segundos. Quando os modelos crescem, porém, o posicionamento em dispositivos faz a diferença entre segundos e horas: uma GPU moderna de desktop multiplica duas matrizes $4096 \times 4096$ em menos de 2 milissegundos, ao passo que uma CPU precisa de um décimo de segundo ou mais (como medimos na :numref:`subsec_async_dispatch`). Essa velocidade bruta vem acompanhada de uma restrição estrita de hardware: a GPU possui sua própria memória dedicada (digamos, 24 GB em uma placa de desktop), e todo tensor sobre o qual ela opera deve residir lá.

<!--en:50553a47-->
Um modelo-alvo sequer caberá na memória? Nosso modelo recorrente de 8 bilhões de parâmetros precisa de 16 GB para seus pesos em bf16, o que cabe facilmente para inferência. Treiná-lo com Adam em fp32, contudo, exige 128 GB de estado estático (:numref:`sec_parameters`) antes mesmo de armazenar uma única ativação, muito mais do que qualquer placa isolada de 24 GB ou 80 GB. Se um modelo cabe em um dispositivo, e se a GPU permanece ocupada calculando ou fica ociosa esperando por dados, tudo se resume a onde cada tensor reside e quantos bytes ele consome.

<!--en:c5e4f454-->
Nesta seção, respondemos a três perguntas centrais: como tensores e modelos são posicionados em CPUs e GPUs e copiados entre elas; como funciona a execução assíncrona na GPU (e como medir o tempo de kernels de GPU com precisão); e o que de fato ocupa a memória da GPU durante o treinamento, incluindo como o *checkpointing de ativações* troca computação extra por economias drásticas de memória. Em seguida, integramos tudo isso à classe `Trainer` ciente de dispositivos usada no restante do livro. Enquanto a :numref:`sec_parameters` e a :numref:`sec_numerics` contabilizaram os bytes por parâmetro e por número, aqui colocamos esses bytes em hardware real (adiando o treinamento multi-GPU para o :numref:`chap_performance`). Todas as células de código recorrem graciosamente à CPU caso nenhuma GPU esteja disponível, confirmando a corretude mesmo quando as medições de tempo exigem uma GPU.

<!--en:55d9abc9-->
## Dispositivos e Posicionamento

<!--en:d81f641b-->
### Objetos de Dispositivo

<!--en:b6c53d98-->
Todo tensor reside em um *dispositivo* específico: seja a CPU pareada com a RAM do host, seja uma GPU individual pareada com sua memória dedicada na placa. Executar `nvidia-smi` em um terminal lista todas as GPUs NVIDIA da sua máquina, sua memória total e ocupada, e os processos ativos. Embora cada framework nomeie os dispositivos de maneira ligeiramente diferente, todos os quatro seguem um único princípio diretor: uma operação é executada em um único dispositivo, de modo que todos os seus operandos devem residir nesse dispositivo.

<!--en:fd176641-->
`npx.cpu()` e `npx.gpu(i)` denotam a CPU e a GPU $i$ (chamados de `ctx` antes do MXNet 2.0).

<!--en:50ad4bdc-->
`torch.device('cpu')` e `torch.device(f'cuda:{i}')` denotam a CPU e a GPU $i$.

<!--en:7dd4df34-->
`tf.device('/CPU:0')` e `tf.device(f'/GPU:{i}')` criam escopos de posicionamento em dispositivo.

<!--en:3b6b0920-->
`jax.devices('cpu')[0]` e `jax.devices('gpu')[i]` retornam identificadores de dispositivos de hardware.

<!--en:908bf274-->
Encapsulamos a consulta de dispositivos em três pequenas funções auxiliares que o restante do livro importa: uma para a CPU, uma para a GPU $i$ e uma que conta as GPUs disponíveis.

<!--en:9e7663db-->
Construir um objeto de dispositivo sempre tem sucesso; a existência física do hardware só é verificada quando um tensor é posicionado nele.

<!--en:ff4f3abe-->
Por padrão, o TensorFlow usa *posicionamento flexível*, recorrendo silenciosamente à CPU caso um escopo de GPU solicitado não exista.

<!--en:88afa312-->
`jax.devices('gpu')` consulta o hardware ativo imediatamente e lança um erro quando nenhuma GPU está presente.

<!--en:359a59a9-->
Com base em `num_gpus`, definimos duas funções auxiliares com fallback que selecionam uma GPU quando presente e recorrem à CPU caso contrário, permitindo que o mesmo código de notebook rode sem alterações tanto em laptops quanto em servidores com GPU.

<!--en:a3d4d8c0-->
Outros aceleradores, como GPUs Apple Silicon (`mps`) e TPUs do Google, usam seus próprios identificadores de dispositivo, embora os princípios de posicionamento abaixo se apliquem igualmente a todos eles. Ao longo deste livro, concentramo-nos em CPUs e GPUs CUDA.

<!--en:0502bb7b-->
### Arrays em Dispositivos

<!--en:7783326f-->
Todo tensor expõe sua localização por meio de seu atributo `device`:

<!--en:c5512ceb-->
Os tensores do MXNet residem por padrão na CPU, a menos que `device=` seja passado.

<!--en:011cba51-->
Os tensores do PyTorch residem por padrão na CPU, a menos que `device=` seja passado.

<!--en:0197a876-->
Os tensores do TensorFlow residem por padrão na primeira GPU quando há uma disponível (ou podem ser posicionados explicitamente via `with tf.device(...):`).

<!--en:cfd40027-->
Os arrays do JAX residem por padrão na primeira GPU quando há uma disponível (ou podem ser posicionados explicitamente via `jax.device_put`).

<!--en:2b5ccf37-->
Alocar diretamente no dispositivo de destino evita uma cópia extra da CPU para a GPU. Abaixo, posicionamos `X` na primeira GPU e `Y` na segunda GPU (recorrendo à CPU quando há menos de duas GPUs presentes) e tentamos somá-los:

<!--en:d9fba4f3-->
Somar tensores em dispositivos diferentes lança um erro imediatamente, evitando transferências acidentais entre dispositivos.

<!--en:fb299e23-->
Fora de um escopo explícito de dispositivo, o TensorFlow copia silenciosamente operandos em dispositivos distintos para o dispositivo padrão (a menos que `tf.config.experimental.set_device_policy('explicit')` esteja habilitado).

<!--en:64b4456c-->
### Copiando entre Dispositivos

<!--en:0e64e58e-->
Mover tensores entre dispositivos é imensamente mais lento do que calcular sobre eles (a :numref:`subsec_async_dispatch` mede a diferença), de modo que copiar silenciosamente operandos incompatíveis esconderia graves problemas de desempenho. Em vez disso, copiamos `X` explicitamente para o dispositivo de `Y` (:numref:`fig_copyto`) antes de somá-los.

<!--en:10c2249b-->
![X reside na GPU 0 e Y na GPU 1. A cópia Z de X na GPU 1 (tracejada) permite que Y + Z seja executado inteiramente na GPU 1.](../img/bg-copyto.svg)

<!--en:0d398bd5-->
Agora a soma é executada e seu resultado fica na segunda GPU ao lado de ambos os operandos. A regra prática é simples: transfira dados uma única vez na fronteira do cálculo (mover um tensor para um dispositivo que ele já ocupa é essencialmente uma operação nula) e mantenha todas as operações do laço interno nesse único dispositivo.

<!--en:4481e7eb-->
O método para essa movimentação é `to_device`, que retorna o próprio array quando ele já está lá; `copyto` sempre realiza uma cópia.

<!--en:ceaed4ec-->
### Modelos em um Dispositivo

<!--en:e9a6ff47-->
Como uma passagem direta combina entradas com parâmetros do modelo, o modelo inteiro deve residir no mesmo dispositivo que seus minilotes. Graças à árvore de módulos da :numref:`sec_model_construction`, todos os frameworks movem ou inicializam todos os parâmetros em uma única chamada.

<!--en:caa51f7c-->
Com entradas e parâmetros colocalizados no mesmo dispositivo, a passagem direta é executada ali e retorna sua saída também nesse dispositivo.

<!--en:2d2aba5b-->
Tenha em mente duas regras de posicionamento: mova ou inicialize o modelo no dispositivo de destino *antes* de construir o otimizador (para que os momentos do otimizador sejam alocados no mesmo dispositivo) e aloque quaisquer novos tensores criados dentro de `forward` em `X.device`, em vez de deixá-los por padrão na CPU.

<!--en:e4d81c1f-->
## Execução Assíncrona

<!--en:30ce4cc6-->
### A Fila de Execução

<!--en:222b5f47-->
Uma GPU não executa operações de forma síncrona quando o Python as invoca. Em vez disso, o Python enfileira cada lançamento de kernel na fila de comandos do dispositivo e retorna imediatamente, permitindo que a CPU prepare o trabalho subsequente enquanto a GPU processa sua fila em ordem. Esse encadeamento em pipeline oculta a sobrecarga do Python, mas traz uma armadilha crucial de medição de tempo: medir quanto tempo um laço em Python leva mede o *enfileiramento*, não a *execução*. Abaixo, enfileiramos 32 produtos de matrizes $4096 \times 4096$ e consultamos o relógio duas vezes: logo após o Python terminar de enfileirá-los e novamente assim que o dispositivo terminar de calculá-los.

<!--en:01664299-->
O MXNet despacha operações de forma assíncrona tanto na CPU quanto na GPU; `npx.waitall()` bloqueia a execução até que o cálculo termine.

<!--en:91d24936-->
O JAX despacha operações de forma assíncrona tanto na CPU quanto na GPU; `B.block_until_ready()` bloqueia a execução até que o cálculo termine.

<!--en:16430a33-->
Kernels de GPU rodam de forma assíncrona, enquanto operações de CPU rodam de forma síncrona; `torch.cuda.synchronize()` aguarda a conclusão de todo o trabalho enfileirado na GPU.

<!--en:cf43f427-->
Kernels de GPU rodam de forma assíncrona, enquanto operações de CPU rodam de forma síncrona; `tf.test.experimental.sync_devices()` aguarda a conclusão de todo o trabalho enfileirado na GPU.

<!--en:2525d7ad-->
O Python termina de enfileirar todas as 32 multiplicações de matrizes em uma fração minúscula do tempo real de computação. Quando a CPU de fato bloqueia e espera? Apenas quando o Python precisa de um valor concreto de volta no host: ao imprimir um tensor, converter um escalar em um float do Python, converter para NumPy ou desviar com base em um tensor em uma instrução `if`. Cada um desses *pontos de sincronização* trava o Python até que a GPU esvazie sua fila até aquele valor, deixando a GPU ociosa enquanto o Python a alcança (:numref:`fig_bg_async_queue`). Registrar a perda como um número do Python após cada minilote insere uma bolha de sincronização em cada passo; é por isso que nosso `Trainer` mantém as perdas no dispositivo dentro de um `d2l.Averager` e as converte em floats do Python apenas uma vez por época (:numref:`sec_oo-design`).

<!--en:87df6748-->
![O Python enfileira as operações op1 a op4 e prossegue enquanto a GPU as executa em ordem. Ler a perda como um número do Python é um ponto de sincronização: a CPU bloqueia até que a GPU esvazie sua fila; o Python então retoma, e a GPU fica ociosa até receber mais trabalho.](../img/bg-async-queue.svg)

<!--en:2dbb6705-->
O despacho assíncrono também dita quatro regras para benchmarks confiáveis em GPU: (1) execute chamadas de aquecimento antes para excluir alocações únicas, inicialização de bibliotecas e compilação JIT; (2) sincronize o dispositivo tanto imediatamente *antes* de iniciar o cronômetro quanto imediatamente *antes* de pará-lo; (3) calcule a média sobre múltiplas repetições; e (4) use `time.perf_counter` para resolução abaixo de um milissegundo. (A célula de demonstração acima fez o aquecimento e sincronizou, mas reportou o total de 32 produtos; nosso auxiliar `Benchmark` abaixo automatiza as quatro regras para este e os próximos capítulos.)

<!--en:cd2324f3-->
O JAX aguarda arrays específicos em vez de um dispositivo inteiro; por isso, a função cronometrada deve retornar o que calcula, e `Benchmark` aguarda o valor retornado pela última chamada.

<!--en:0d29e549-->
Colocamos `Benchmark` em ação imediatamente sobre duas afirmações feitas anteriormente: o quão mais rápida uma GPU é em relação a uma CPU em grandes multiplicações de matrizes, e o quão custosas são as transferências do host para o dispositivo em comparação com o cálculo. Abaixo, cronometramos um produto $4096 \times 4096$ na CPU (fp32), na GPU em tf32 (:numref:`sec_numerics`) e em precisão de 16 bits, além da cópia de uma única matriz $4096 \times 4096$ da RAM da CPU para a GPU.

<!--en:193954e5-->
O MXNet usa tf32 para produtos de matrizes fp32 por padrão. Seu produto de matrizes não aceita bf16, de modo que o produto de 16 bits aqui está em fp16, que roda nos mesmos Tensor Cores à mesma taxa.

<!--en:c1a51f33-->
O TensorFlow usa tf32 para produtos de matrizes fp32 por padrão.

<!--en:3e6cfe6c-->
A precisão padrão de produto de matrizes do JAX escolhe tf32 nesta GPU.

<!--en:ef8714f0-->
Em uma GPU moderna, o produto $4096 \times 4096$ termina em menos de 2 ms, ao passo que a CPU exige cerca de 100 ms a 2 s (uma aceleração aproximada de $100\times$ a $1000\times$, dependendo do número de núcleos da CPU). Reduzir para precisão de 16 bits corta o tempo de GPU aproximadamente pela metade outra vez, entregando a aceleração dos Tensor Cores prometida na :numref:`sec_numerics`.

<!--en:0155e3f0-->
Preste atenção especial à última linha: apenas *copiar* a matriz da memória da CPU para a GPU leva de três a seis vezes *mais tempo* do que multiplicá-la depois que ela chega, embora a multiplicação execute 4096 operações de multiplicação e acumulação por elemento copiado. Cópias padrão a partir do host primeiro estagiam os dados em memória de host *fixada* (*pinned*, bloqueada por página) para que o motor de DMA da GPU possa puxá-los diretamente; pré-fixar os lotes elimina essa cópia extra e permite sobrepor transferências à computação (:numref:`sec_hardware`).

<!--en:4a829697-->
## Memória da GPU

<!--en:d885ec77-->
### Três Visões da Memória

<!--en:dcae694e-->
Pergunte quanta memória de GPU um script de treinamento usa e você poderá obter três números diferentes, dependendo de qual camada da pilha consultar. Solicitar memória diretamente ao driver CUDA é lento; por isso, os frameworks executam um *alocador em cache* interno que requisita grandes blocos do driver e os subaloca para os tensores, retendo blocos liberados para reutilização em vez de devolvê-los imediatamente. Isso cria três visões aninhadas da memória (:numref:`fig_bg_allocator`): os bytes ocupados no momento por tensores ativos, o pool maior reservado pelo alocador do framework e a memória total atribuída pelo driver CUDA ao processo (o valor exibido por `nvidia-smi`).

<!--en:4a027632-->
![As três visões de memória são aninhadas: a alocação do driver para o processo, reportada por nvidia-smi, contém os blocos reservados pelo alocador, que contêm os arrays ativos.](../img/bg-allocator.svg)

<!--en:440bcbe9-->
`npx.gpu_memory_info(0)` consulta os bytes livres e totais de todo o dispositivo diretamente no driver CUDA após `gpu().empty_cache()`.

<!--en:bf510a4a-->
`torch.cuda.memory_allocated()` reporta os bytes de tensores ativos, enquanto `torch.cuda.memory_reserved()` reporta o pool do alocador em cache.

<!--en:57f94f2d-->
`tf.config.experimental.get_memory_info('GPU:0')` reporta os bytes ativos atuais (`'current'`) e de pico (`'peak'`) dentro do alocador de GPU do TensorFlow.

<!--en:ae4b5222-->
`gpu().memory_stats()` reporta `'bytes_in_use'` e `'peak_bytes_in_use'` dentro do pool de GPU pré-alocado do JAX.

<!--en:4f2a0a91-->
Alocamos um tensor float32 de 1 GiB e o excluímos imediatamente para observar a resposta desses contadores:

<!--en:27321a35-->
O MXNet reporta apenas o uso no nível do driver, que cai assim que `empty_cache()` devolve o bloco.

<!--en:de4e0091-->
Excluir `big` libera 1 GiB de tensores ativos, mas o alocador em cache do framework retém o bloco liberado de 1 GiB em seu pool reservado, de modo que `nvidia-smi` não se altera. (Nunca force a devolução de blocos ao driver CUDA dentro de um laço de treinamento, pois isso adiciona alocações lentas no driver a cada passo.) A visão mais externa, do driver, define o teto rígido de falta de memória, já que o driver não pode entregar mais RAM do que a placa comporta fisicamente. Para diagnosticar *para onde* vai a memória dentro do nosso código, inspecionamos contadores de bytes ativos, especialmente o *pico* de memória atingido durante uma chamada, que determina se um passo é concluído ou falha por falta de memória (OOM).

<!--en:08924997-->
`torch.cuda.reset_peak_memory_stats()` e `torch.cuda.max_memory_allocated()` medem a variação exata do pico de memória ativa de qualquer chamada:

<!--en:a0ad8633-->
Como o XLA planeja estaticamente a memória para funções compiladas, `compiled.memory_analysis().temp_size_in_bytes` reporta os bytes temporários de espaço de trabalho e ativações necessários além das entradas e saídas:

<!--en:d52c9932-->
O alocador em cache em C++ do MXNet não expõe ao Python contadores de tensores ativos ou de pico de bytes; use `nvidia-smi` ou profilers do próprio framework para inspecionar a memória do dispositivo.

<!--en:beaeb034-->
### Memória Durante o Treinamento

<!--en:a31fdc85-->
Na :numref:`sec_parameters`, estabelecemos o piso de memória estática para o treinamento com Adam em fp32: $16N$ bytes para $N$ parâmetros ($4N$ para pesos, $4N$ para gradientes e $8N$ para momentos do Adam). Durante um passo real de treinamento, um quarto termo junta-se a eles: as *ativações*. A retropropagação precisa reter saídas intermediárias da passagem direta até que a passagem reversa as consuma e, diferentemente dos $16N$ estáticos, a memória de ativações escala linearmente com o tamanho do minilote e a largura das camadas. Podemos calculá-la antes de medir: considere um MLP de três camadas ocultas com largura 4096 recebendo entradas de dimensão 1024 ($N \approx 3.8 \times 10^7$ parâmetros, logo $4N \approx 144$ MiB) com tamanho de minilote 4096. As três saídas das camadas ocultas são tensores fp32 de $4096 \times 4096$ com 64 MiB cada (192 MiB no total), já um terço maiores do que os próprios pesos.

<!--en:95436ba6-->
Como o MXNet não expõe em Python um contador por passo de bytes ativos no alocador, esta subseção não traz código em MXNet; o orçamento analítico abaixo de $16N$ mais ativações aplica-se sem alterações.

<!--en:6a1af672-->
As leituras traçam o ciclo de vida exato de um passo de treinamento: pesos ($4N$ bytes) e entradas ocupam a memória primeiro; a passagem direta acrescenta as ativações armazenadas (~192 MiB, superando os pesos); a passagem reversa consome e libera essas ativações enquanto materializa os gradientes ($4N$); e o primeiro passo do otimizador aloca os dois momentos do Adam ($8N$). A :numref:`fig_bg_step-memory` ilustra os quatro estágios sem o lote de entrada de 16 MiB. Do segundo passo em diante, a memória sobe e desce dentro de cada passo: a passagem direta armazena as ativações sobre os pesos e os momentos do Adam, e a passagem reversa as substitui pelos gradientes. O pico é de no máximo os $16N$ estáticos mais as ativações. Ele fica até $4N$ menor quando o laço libera os gradientes antigos antes da próxima passagem direta. Reduzir o tamanho do minilote é a alavanca mais rápida quando as ativações levam a memória ao limite, pois corta o consumo de ativações sem alterar a arquitetura. Em contrapartida, se a memória subir continuamente *de um passo para o outro*, procure um vazamento que esteja mantendo grafos de computação antigos vivos; o culpado clássico é anexar tensores brutos de perda a uma lista do Python sem antes desanexá-los do grafo.

<!--en:0e0babbf-->
`optimizer.zero_grad()` libera os gradientes por padrão (`set_to_none=True`), de modo que um laço que o chame antes da passagem direta mantém $12N$ bytes, e não $16N$, enquanto as ativações estão armazenadas.

<!--en:f6f79d8d-->
![Memória em uso após cada estágio do primeiro passo de treinamento, para o MLP de largura 4096 com tamanho de minilote 4096. O lote de entrada não é contabilizado. A passagem direta adiciona as três ativações armazenadas aos pesos ($4N$). A passagem reversa libera as ativações e mantém os gradientes ($4N$). O passo do otimizador adiciona os dois momentos do Adam ($8N$).](../img/bg-step-memory.svg)

<!--en:d3e5e3e9-->
### Checkpointing de Ativações

<!--en:7e8d23b1-->
Há uma segunda alavanca, de natureza arquitetural, para a memória de ativações. A retropropagação padrão armazena a saída intermediária de cada camada apenas para lê-la uma única vez na varredura reversa. O *checkpointing de ativações* (também chamado de *checkpointing de gradientes* ou *rematerialização*, :cite:`Chen.Xu.Zhang.ea.2016`) descarta a maior parte das ativações intermediárias durante a passagem direta, retendo apenas as entradas nas fronteiras de segmentos escolhidos, e recalcula as ativações internas de cada segmento sob demanda durante a passagem reversa. (Apesar do termo compartilhado, essa técnica em memória não tem relação com os checkpoints em disco da :numref:`sec_read_write`.)

<!--en:2a9e7017-->
Particionar $K$ camadas uniformes em segmentos de $s$ camadas armazena apenas $K/s$ fronteiras de segmento mais $s$ ativações ativas dentro do segmento atual (cerca de $K/s + s$ tensores em vez de $K$). Escolher $s = \sqrt{K}$ reduz o pico de memória de ativações de $O(K)$ para $O(\sqrt{K})$. A contrapartida é uma passagem direta extra por segmento durante a retropropagação (:numref:`fig_bg_activation_checkpoint`). Como a passagem reversa de uma camada linear calcula dois produtos de matrizes (gradiente da entrada e gradiente dos pesos) enquanto sua passagem direta calcula apenas um, acrescentar uma passagem direta extra eleva o custo computacional total do passo de aproximadamente 3 equivalentes de passagem direta para 4: um limitante superior aproximado de cerca de 33%, dependendo do hardware e da combinação de camadas.

<!--en:d5da1496-->
![(a) A retropropagação padrão armazena as ativações de todas as camadas. (b) O checkpointing armazena apenas as entradas dos segmentos (preenchidas) e recalcula as ativações internas de cada segmento (vazadas) durante a passagem reversa. Com $K$ camadas em segmentos de $\sqrt{K}$ camadas, as ativações armazenadas caem de $O(K)$ para $O(\sqrt{K})$ ao custo de uma passagem direta extra.](../img/bg-activation-checkpoint.svg)

<!--en:019550d8-->
O checkpointing de ativações destaca-se em pilhas profundas de blocos idênticos, como nosso MLP residual (:numref:`sec_model_construction`) e os transformers modernos. Abaixo, definimos `ResidualBlock` com pesos $\mathcal{N}(0, 0.01^2)$ e vieses nulos, juntamente com uma função auxiliar `run_stack` que agrupa blocos em segmentos com checkpointing opcional.

<!--en:b1c9c0f5-->
O MXNet não oferece uma API de checkpointing por segmento em Python (apenas um sinalizador global ao processo `MXNET_BACKWARD_DO_MIRROR=1` para grafos hibridizados); por isso, esta subseção não contém código em MXNet.

<!--en:b4655b18-->
`torch.utils.checkpoint.checkpoint(segment, X, use_reentrant=False)` descarta as ativações intermediárias dentro de `segment`, salva e restaura o estado do gerador de números aleatórios (mantendo o dropout consistente) e reexecuta `segment` durante `backward()`.

<!--en:6fe66306-->
`tf.recompute_grad(segment)` encapsula `segment` para que `GradientTape` retenha apenas a entrada na fronteira do segmento e recalcule as ativações internas na varredura reversa.

<!--en:5130abfd-->
`jax.checkpoint` (ou `jax.remat`) transforma uma função pura (obtida via `nnx.split`) para que `jax.grad` salve apenas as entradas nas fronteiras de segmento e rematerialize as ativações internas durante a retropropagação.

<!--en:461e5fa6-->
Primeiro, uma verificação de sanidade: recalcular ativações jamais deve alterar a matemática. Verificamos, em uma pilha de oito blocos dividida em dois segmentos com checkpointing, que todos os gradientes coincidem com os da retropropagação padrão.

<!--en:665d079e-->
Essa verificação de corretude roda em qualquer máquina; para medir a contrapartida memória–computação, passamos a uma GPU com uma pilha mais profunda de 16 blocos (largura 1024, tamanho de lote 8192) agrupados em segmentos de quatro blocos, reportando tanto a *memória de passo* (pico de memória além de parâmetros e entradas) quanto o tempo de relógio via `Benchmark`.

<!--en:646ba6e9-->
Como todo código TensorFlow que cronometramos, o passo é compilado com `tf.function`.

<!--en:71f477ab-->
A memória de passo é a memória que o passo compilado planeja usar além de suas entradas: arrays temporários, em sua maioria ativações, somados à sua saída, os gradientes. `peak_bytes_in_use` não serviria, pois o JAX não permite redefini-lo e células anteriores já o elevaram.

<!--en:4c312377-->
Sem checkpointing, a passagem reversa retém simultaneamente as ativações de todos os 16 blocos; agrupá-los em segmentos de quatro blocos mantém apenas quatro fronteiras de segmento mais um segmento ativo, reduzindo a memória de passo de cerca de 1.1 GiB para 0.4–0.5 GiB ao custo de aproximadamente um quarto a mais de tempo de computação (dentro da nossa estimativa de 33%). Essa troca favorável torna o checkpointing de ativações prática padrão no treinamento de grandes transformers e modelos profundos de visão.

<!--en:235e276d-->
## Trainer Ciente de Dispositivos

<!--en:491c6993-->
Agora podemos finalmente conectar `num_gpus` a `d2l.Trainer`. Colocar nossas regras em prática exige apenas dois passos: posicionar os parâmetros do modelo no dispositivo de destino antes do início do treinamento e mover cada minilote para esse dispositivo no início de cada passo.

<!--en:dd8b2c31-->
Usar `min(num_gpus, d2l.num_gpus())` trata `num_gpus` como um limitante superior, e não como uma exigência rígida: em máquinas apenas com CPU, `self.gpus` fica vazio e o treinamento roda perfeitamente na CPU, exatamente o fallback por trás de cada chamada `Trainer(num_gpus=1)` no restante do livro.

<!--en:d2aef107-->
O quão mais rápido uma GPU de fato treina um modelo pequeno? Embora nosso produto de matrizes $4096 \times 4096$ tenha acelerado em cerca de $100\times$ ou mais, um laço de treinamento de ponta a ponta inclui carregamento de dados, despacho em Python e camadas menores. Abaixo, medimos um classificador do Fashion-MNIST construído com dois blocos residuais de largura 256 (:numref:`subsec_activation_checkpointing`) com pesos $\mathcal{N}(0, 0.01^2)$ e vieses nulos.

<!--en:e49206c6-->
Como o MXNet não teve código de checkpointing acima, a célula define a versão em Gluon do bloco residual da :numref:`sec_model_construction`; o método `initialize` do modelo sorteia todos os seus pesos de $\mathcal{N}(0, 0.01^2)$.

<!--en:f2de6b31-->
Comparamos uma época após o aquecimento no Fashion-MNIST com `num_gpus=0` versus `num_gpus=1`:

<!--en:f6b3a4c8-->
A aceleração obtida serve como um ótimo choque de realidade: nesta rede minúscula para o Fashion-MNIST, uma época na GPU roda no máximo algumas vezes mais rápido do que na CPU, longe do ganho de $100\times$ visto nas multiplicações de matrizes $4096 \times 4096$. Aqui a maior matriz tem apenas $784 \times 256$, deixando a GPU amplamente subutilizada enquanto o carregamento de dados e a sobrecarga de lançamento de kernels dominam o tempo total. As GPUs compensam quando grandes convoluções, cabeças de atenção e camadas lineares largas dominam a carga de trabalho, como ocorrerá a partir do próximo capítulo.

<!--en:8d88d85b-->
Do ponto de vista de memória, esse pequeno modelo com SGD cabe com folga, sobrando vários gigabytes. Voltemos, porém, ao nosso modelo de 8 bilhões de parâmetros: reduzir o tamanho do lote e habilitar o checkpointing de ativações domam a memória de ativações, mas o piso estático de 128 GB de pesos, gradientes e momentos do Adam em fp32 permanece intocado, e lembre-se de que `Trainer` não pode avisá-lo com antecedência antes de atingir um erro de falta de memória (OOM). Fazer estimativas rápidas do orçamento de memória continua essencial, e escalar além da memória de um único dispositivo nos leva ao paralelismo multi-GPU no :numref:`chap_performance`.

<!--en:30ac03ff-->
## Resumo

<!--en:f3e5932f-->
Todo tensor e parâmetro de modelo reside em um dispositivo específico, e toda operação exige que seus operandos estejam no mesmo dispositivo. Como as transferências host–dispositivo são muito mais lentas do que a computação na GPU, posicione os modelos uma única vez no início, transfira os lotes nas fronteiras de cada passo e mantenha os laços internos no dispositivo. As GPUs executam comandos de forma assíncrona a partir de uma fila, o que significa que o Python só bloqueia em pontos de sincronização (como converter um escalar em float do Python ou realizar conversões para NumPy), e benchmarks confiáveis exigem aquecimento, sincronização explícita e repetições. A memória de treinamento consiste no estado estático do modelo e do otimizador somado às ativações dependentes do lote; o checkpointing de ativações reduz a memória de ativações de $O(K)$ para $O(\sqrt{K})$ ao custo de aproximadamente uma passagem direta extra. Por fim, nosso `Trainer` ciente de dispositivos automatiza o posicionamento em uma única GPU, recorrendo de forma limpa à CPU quando nenhuma GPU está presente.

<!--en:2294243a-->
## Exercícios

<!--en:848dadc6-->
1. [code] **Pico de memória.** Considere um MLP de quatro camadas com larguras 1024, 4096,
   4096, 4096 e 10 saídas, treinado com Adam, como
   na :numref:`subsec_memory_during_training`. Usando a contabilidade daquela
   subseção, preveja o pico de memória de um passo de treinamento para tamanhos de lote
   64, 256 e 1024, contabilizando pesos, gradientes, estado do otimizador e as
   ativações que a passagem reversa mantém. Em seguida, meça o pico em uma GPU.
   Onde a previsão falha, e o que ela omitiu?

<!--en:517b9ee4-->
2. **Aritmética do checkpointing.** Desenvolva no papel o escalonamento da
   :numref:`fig_bg_activation_checkpoint` para uma pilha de dezesseis módulos
   `ResidualBlock` de largura 1024 com tamanho de lote 8192.
    1. Nomeie os arrays dentro de um bloco que a passagem reversa precisa manter
       e conte seus elementos.
    1. Calcule a memória de ativações retida no pico da passagem reversa
       sem checkpointing e com segmentos de um, dois, quatro e oito
       blocos. Indique quanta computação de passagem direta cada esquema repete.
    1. Qual tamanho de segmento você escolheria aqui, e como ele se relaciona com
       a regra de segmentos de cerca de $\sqrt{K}$ camadas na
       :numref:`subsec_activation_checkpointing`?

<!--en:8157a5e5-->
3. [code] **Despacho assíncrono.** ● Use as regras de medição de tempo da
   :numref:`subsec_async_dispatch` em ambas as partes.
    1. Para $n$ de 256 a 8192, cronometre uma viagem de ida e volta de uma matriz $n \times n$
       da CPU para a GPU e de volta, e cronometre um produto de matrizes $n \times n$
       no dispositivo. Encontre o valor de $n$ no qual os dois tempos se
       igualam, extrapolando a partir de como cada tempo cresce com $n$ caso eles
       não se cruzem nessa faixa. Preveja esse ponto de cruzamento a partir da largura de banda
       host–dispositivo e da vazão de produtos de matrizes publicadas para sua GPU,
       e explique qualquer diferença entre a previsão e a medição.
    1. Se você tiver duas GPUs, cronometre 1000 produtos de duas matrizes
       $4096 \times 4096$ executados em uma única GPU e, depois, 500 em cada uma das
       duas GPUs disparados pelo mesmo laço. Meça o escalonamento, explique como
       o despacho assíncrono permite ao Python enviar trabalho para ambos os dispositivos e
       identifique causas de desvio em relação ao escalonamento linear. Proteja o
       experimento com `num_gpus() >= 2`.

<!--en:1fe84b97-->
4. [code] **Pontos de sincronização.** ● Considere a execução de treinamento de
   `ResMLPClassifier` na :numref:`subsec_device_aware_trainer` em uma GPU.
    1. Liste todos os pontos de sincronização em um passo de treinamento, inspecionando
       `Trainer.fit_epoch`, `Trainer.prepare_batch` e `Averager`, bem
       como o código do modelo. Classifique cada um como inevitável para um laço
       correto ou como um artefato evitável de instrumentação, e justifique cada
       classificação.
    1. Suponha que o laço leia a perda para um float do Python após cada
       passo. Preveja, a partir da sua lista, o quanto essa leitura desacelera o
       `ResMLPClassifier` padrão e
       `ResMLPClassifier(num_hiddens=2048, num_blocks=8)`. Em seguida, cronometre uma
       época de cada modelo com e sem a leitura, e explique os
       quatro tempos obtidos.

    *Adaptado da documentação do PyTorch
    [CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html).*

<!--en:aa598418-->
[Discussões](https://d2l.discourse.group/t/36758)

<!--en:6941aca3-->
GPUs, Dispositivos e Orçamentos de Memória<br>**posicionamento em dispositivos · gargalos de cópia PCIe · filas de comandos assíncronas · 3 visões de memória · checkpointing de ativações $O(\sqrt{K})$**

<!--en:10b40618-->
::: {.slide title="Por Que o Posicionamento em Dispositivos e os Orçamentos de Memória Governam a Escala"}

<!--en:c98a85b9-->
[Vazão de Hardware vs. Capacidade de HBM]{.kicker}

<!--en:b739f97d-->
- **Memória dedicada na placa (HBM):** um modelo de 8B cabe em uma GPU de `24 GB` para inferência em `bf16` (`16 GB` de pesos), mas o treinamento com Adam em `fp32` exige `128 GB` de estado estático antes de armazenar uma única ativação.

<!--en:599a3e5f-->
- **Requisito de colocalização:** transferências PCIe entre dispositivos são $3\text{--}6\times$ mais lentas do que a multiplicação de matrizes; todas as entradas, pesos e buffers devem residir no mesmo dispositivo.

<!--en:3251a36f-->
- **Filas de comandos assíncronas:** o Python enfileira kernels de GPU e retorna imediatamente; leituras de escalares no host a cada passo travam o pipeline.

<!--en:dc7f138f-->
::: {.slide title="Consultando Dispositivos de Hardware com Fallback Gracioso para CPU"}

<!--en:6c00c008-->
[Abstração de Dispositivos]{.kicker}

<!--en:f836778e-->
Todo tensor reside em um dispositivo específico (`cpu()`, `gpu(i)`). Nosso auxiliar `try_gpu(i)` seleciona a GPU `i` quando disponível e recorre de forma limpa à CPU para que os notebooks rodem sem modificações em qualquer lugar:

<!--en:5e5af379-->
::: {.slide title="Operações Rejeitam Operandos em Dispositivos Incompatíveis" except="tensorflow"}

<!--en:7586b4ac-->
[Sem Cópias Silenciosas entre Dispositivos]{.kicker}

<!--en:88f388f3-->
- Posicionar `X` na GPU 0 e `Y` na GPU 1 (ou na CPU) e avaliar `X + Y` lança um erro imediato em tempo de execução para que cópias PCIe implícitas nunca travem os laços de treinamento:

<!--en:6a1d23ef-->
::: {.slide title="Escopos de Dispositivo e Cópias Implícitas no TensorFlow" only="tensorflow"}

<!--en:b596db73-->
[Política de Dispositivos no TensorFlow]{.kicker}

<!--en:de09343c-->
- Habilitar `set_device_policy('explicit')` rejeita operandos incompatíveis para que transferências PCIe implícitas nunca degradem os laços internos:

<!--en:f58d36fd-->
::: {.slide title="Transferências Explícitas de Dispositivo: Copie Uma Vez na Fronteira"}

<!--en:5083407f-->
[Movendo Tensores entre Dispositivos]{.kicker}

<!--en:0744ea13-->
Para combinar tensores de dispositivos diferentes, copie `X` explicitamente para o dispositivo de `Y`:

<!--en:9e91418b-->
- **Disciplina de transferência:** mova os dados uma única vez na fronteira do laço e mantenha cada operação interna em um único dispositivo.

<!--en:c54e3b79-->
::: {.slide title="Posicionando Toda uma Árvore de Módulos em um Dispositivo de Destino"}

<!--en:7c3225c8-->
[Colocalizando Parâmetros e Entradas]{.kicker}

<!--en:5e36afea-->
- Mova ou inicialize o modelo na GPU de destino **antes** de construir o otimizador (para que os momentos do Adam sejam alocados na GPU) e aloque novos tensores dentro de `forward` em `X.device`:

<!--en:91e04f59-->
::: {.slide title="Execução Assíncrona na GPU: A Fila de Comandos"}

<!--en:56be30d2-->
[Como o Python Comanda uma GPU]{.kicker}

<!--en:3d59c9af-->
O Python não espera por `B = A @ A`: ele insere um lançamento de kernel na **fila de execução** da GPU e segue adiante:

<!--en:8a89ed54-->
- **Enfileirar vs. calcular:** enfileirar 32 produtos de matrizes $4096 \times 4096$ leva poucos milissegundos na CPU, enquanto a GPU leva dezenas de milissegundos para esvaziar a fila.

<!--en:9e3dcbdd-->
::: {.slide title="Pontos de Sincronização Travam o Pipeline CPU–GPU"}

<!--en:1a664a18-->
[Não Quebre o Pipeline]{.kicker}

<!--en:adce65fb-->
- **O que dispara uma parada de sincronização:** chamar `loss.item()`, `float(loss)`, `print(tensor)`, `.numpy()` ou desviar com base no valor de um tensor (`if loss < best:`) força a CPU a bloquear até que a GPU conclua todo o trabalho enfileirado, deixando a GPU ociosa enquanto o Python a alcança.

<!--en:460adef1-->
- **Boa prática de sistemas:** acumule as perdas por passo dentro de um tensor no próprio dispositivo e converta para um float do Python apenas ao final da época.

<!--en:e577977b-->
::: {.slide title="Quatro Regras para Benchmarks Precisos em GPU"}

<!--en:7ad4674a-->
[Cronometrando Kernels Assíncronos]{.kicker}

<!--en:0036085e-->
- **Aquecimento + sincronização dupla:** execute iterações de aquecimento, sincronize antes de iniciar `perf_counter()` e sincronize antes de parar o relógio.

<!--en:25b23459-->
::: {.slide title="Um Auxiliar de Benchmark Que Segue as Regras"}

<!--en:7ad4674a-2-->
[Cronometrando Kernels Assíncronos]{.kicker}

<!--en:6d757652-->
::: {.slide title="Multiplicação de Matrizes 4096×4096 vs. Cópia PCIe Host–Dispositivo"}

<!--en:5dd66761-->
[Vazão de Computação vs. Largura de Banda de Memória]{.kicker}

<!--en:e99b77dd-->
Cronometrar uma multiplicação de matrizes $4096 \times 4096$ na CPU (`fp32`), na GPU (`tf32` e 16 bits) e uma cópia da CPU para a GPU revela o gargalo fundamental de hardware do aprendizado profundo:

<!--en:c2094a41-->
- **A computação é $100\text{--}1000\times$ mais rápida na GPU:** os Tensor Cores concluem $4096^3 \approx 6.9 \times 10^{10}$ operações de multiplicação e acumulação em menos de `2 ms` (e a precisão de 16 bits reduz esse tempo pela metade novamente).

<!--en:ae723c7d-->
- **Cópias PCIe levam $3\text{--}6\times$ mais tempo do que a multiplicação de matrizes:** copiar $4096^2 \times 4\text{ B} = 64\text{ MiB}$ via PCIe demora mais do que executar $4096$ operações de multiplicação e acumulação por elemento quando já está na GPU.

<!--en:d676be16-->
::: {.slide title="Três Visões Aninhadas da Memória da GPU"}

<!--en:f9eac136-->
[Tensores Ativos vs. Alocador em Cache vs. Driver CUDA]{.kicker}

<!--en:617eb86b-->
Perguntar quanta memória de GPU um processo utiliza produz três respostas diferentes, dependendo de qual camada da hierarquia de memória é consultada:

<!--en:a1f202d1-->
- **Por que `del big` deixa `nvidia-smi` inalterado:** os frameworks usam um **alocador em cache** que mantém blocos liberados da GPU em um pool reservado para reutilização instantânea sem chamadas lentas ao driver CUDA.

<!--en:8c4647a2-->
::: {.slide title="Dissecando a Memória ao Longo de um Passo de Treinamento" except="mxnet"}

<!--en:5dd358e4-->
[Pesos + Ativações + Gradientes + Momentos do Otimizador]{.kicker}

<!--en:91d9bccb-->
Rastrear a memória ativa da GPU ao longo de um passo de treinamento de um MLP de 3 camadas ocultas ($1024 \to 4096 \to 4096 \to 4096 \to 10$, pesos $4N \approx 144\text{ MiB}$, tamanho de lote $B = 4096$) revela como os quatro componentes de memória surgem:

<!--en:0c208b2e-->
- **Ativações superam os pesos ($+192\text{ MiB}$):** as três saídas ocultas $4096 \times 4096$ ($3 \times 64\text{ MiB} = 192\text{ MiB}$) permanecem na memória durante `forward` e são liberadas durante `backward` à medida que gradientes ($+144\text{ MiB}$) e momentos do Adam ($+288\text{ MiB}$) se materializam.

<!--en:d4c2a4bf-->
::: {.slide title="Dissecando a Memória ao Longo de um Passo de Treinamento" only="mxnet"}

<!--en:5dd358e4-2-->
[Pesos + Ativações + Gradientes + Momentos do Otimizador]{.kicker}

<!--en:993006ea-->
- **Estado estático de parâmetros ($16N \approx 576\text{ MiB}$):** pesos ($4N = 144\text{ MiB}$), gradientes ($4N = 144\text{ MiB}$) e momentos do Adam ($8N = 288\text{ MiB}$).

<!--en:da7fdbe1-->
- **Ativações dinâmicas da passagem direta ($\approx 192\text{ MiB}$):** três saídas ocultas `fp32` de $4096 \times 4096$ ($3 \times 64\text{ MiB}$), atingindo o pico na transição entre passagem direta e reversa.

<!--en:e0e66f5a-->
::: {.slide title="O Modelo de 8B Caberá em uma GPU de 24 GB ou 80 GB?"}

<!--en:9a205237-->
[Orçamentos de Memória Estática vs. Dinâmica]{.kicker}

<!--en:ac96ef2b-->
- **Inferência (`16 GB` em `bf16` vs. `32 GB` em `fp32`):** `bf16` cabe em uma única GPU de `24 GB` com `8 GB` livres para cache KV e ativações.

<!--en:12aa9087-->
- **Treinamento (`38.3 GB` apenas na cabeça vs. `128 GB` com Adam completo em `fp32`):** o ajuste fino apenas da cabeça cabe em uma GPU de `80 GB`; o Adam completo em `fp32` exige $\ge 2$ GPUs.

<!--en:26cf7121-->
- **Erros de OOM por ativações ($O(K \cdot B \cdot T \cdot d)$):** reduza pela metade o tamanho do microlote $B$ primeiro e, em seguida, habilite o **checkpointing de ativações**.

<!--en:fa5d83dc-->
::: {.slide title="Checkpointing de Ativações: Memória O(√K) por 1 Passagem Extra"}

<!--en:21644f0c-->
[Trocando Computação por Memória de Ativações]{.kicker}

<!--en:4416c3b2-->
O **checkpointing de ativações** (Chen et al., 2016) armazena apenas as fronteiras de segmento e recalcula o restante durante `backward`:

<!--en:d3aecc7b-->
- **Pico de ativações $O(K) \to O(\sqrt{K})$:** particionar $K$ camadas em segmentos de tamanho $s$ mantém $K/s$ tensores de fronteira mais $s$ tensores internos ativos ($K/s + s$ no total, minimizado em $s = \sqrt{K}$ com $2\sqrt{K}$ tensores).

<!--en:4d911c2f-->
- **Sobrecarga computacional limitada:** recalcular cada segmento adiciona uma passagem direta extra (cerca de $20\text{--}30\%$ a mais no tempo por passo).

<!--en:c0bc9a8d-->
::: {.slide title="Implementando Checkpointing de Ativações por Segmento" except="mxnet"}

<!--en:3577dafb-->
[Aplicando Checkpointing a uma Pilha de Blocos Residuais]{.kicker}

<!--en:21797b75-->
- Agrupar módulos `ResidualBlock` em segmentos de `segment_size = 4` e encapsular cada segmento na função de checkpointing do framework produz gradientes exatos em memória $O(\sqrt{K})$.

<!--en:ecff7885-->
::: {.slide title="Gradientes com Checkpointing Coincidem com a Retropropagação Comum" except="mxnet"}

<!--en:3577dafb-2-->
[Aplicando Checkpointing a uma Pilha de Blocos Residuais]{.kicker}

<!--en:7b1a1e83-->
- Recalcular ativações jamais deve alterar a matemática: em uma pilha de oito blocos dividida em dois segmentos, cada gradiente coincide com o da retropropagação padrão:

<!--en:04292743-->
::: {.slide title="Medido: >50% Menos Memória de Passo por ~25% Mais Tempo" except="mxnet"}

<!--en:f5963e5e-->
[16 Blocos Residuais em uma GPU]{.kicker}

<!--en:1b677c70-->
Em uma pilha residual de 16 blocos ($d = 1024$, tamanho de lote $B = 8192$, segmentos de quatro blocos), o checkpointing de ativações reduz o pico de memória de passo de $\sim 1.1\text{ GiB}$ para $\sim 0.45\text{--}0.5\text{ GiB}$:

<!--en:deaf5da7-->
::: {.slide title="Controlando a Memória de Ativações sem APIs por Segmento" only="mxnet"}

<!--en:d9b13bc2-->
[Controlando o Consumo de Ativações]{.kicker}

<!--en:74dac4f5-->
- **Escalonamento linear com o tamanho de lote (acumulação de gradientes):** reduzir pela metade o tamanho físico do minilote $B$ corta pela metade a memória de ativações, enquanto acumular sobre 2 meios-lotes preserva o passo efetivo.

<!--en:65be1c3b-->
- **Regra analítica de checkpointing $\sqrt{K}$:** dividir $K = 16$ blocos em segmentos de $s = \sqrt{16} = 4$ blocos reduz as ativações armazenadas de $16$ para $16/4 + 4 = 8$ tensores.

<!--en:3638837e-->
::: {.slide title="Integrando Posicionamento Automático em Dispositivos ao d2l.Trainer"}

<!--en:935f0267-->
[O Trainer Ciente de Dispositivos]{.kicker}

<!--en:f90988b2-->
- `d2l.Trainer` move o modelo para `self.gpus[0]` em `prepare_model` e cada minilote em `prepare_batch`, recorrendo à CPU quando não há GPU.

<!--en:ba315cbc-->
::: {.slide title="Cronometrando o Trainer Ciente de Dispositivos em CPU e GPU"}

<!--en:935f0267-2-->
[O Trainer Ciente de Dispositivos]{.kicker}

<!--en:6f6eea49-->
- **Por que modelos minúsculos têm ganhos modestos na GPU:** em um MLP de largura 256 no Fashion-MNIST, as matrizes têm no máximo $784 \times 256$, de modo que o carregamento de dados e a latência de lançamento de kernels em Python dominam; as GPUs entregam acelerações de $100\times$ quando camadas largas, convoluções e atenção dominam a computação.

<!--en:9e5865e3-->
::: {.slide title="Teste de Conceitos: Filas Assíncronas e Memória de Ativações"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:7185e946-->
Teste sua intuição de sistemas nestes três cenários:

<!--en:4e5555d5-->
1. Um laço de treinamento executa `if loss < best_loss: best_loss = loss` a cada passo de minilote em uma GPU. Por que essa única instrução `if` prejudica a utilização da GPU, e como reescrevê-la?

<!--en:2588e01e-->
2. Um transformer profundo empilha $K = 36$ blocos idênticos. Quantos tensores de ativação de entrada de bloco ficam retidos no pico durante a passagem reversa sem checkpointing ($s = 36$), com checkpointing a cada bloco ($s = 1$) e com tamanho ótimo de segmento $s = \sqrt{36} = 6$?

<!--en:4a47e46c-->
3. Ao excluir um tensor de `2 GiB` na GPU, o contador de memória alocada do framework cai em `2 GiB`, mas `nvidia-smi` mostra alteração zero. Por quê?

<!--en:557b98b6-->
**Respostas:**

<!--en:b707bb8d-->
1. **Avaliar um `bool` do Python (`loss < best_loss`) força uma sincronização CPU–GPU a cada passo**, esvaziando a fila de comandos. Correção: atualize `best_loss = minimum(best_loss, loss)` no dispositivo e leia o valor de volta uma vez por época.

<!--en:98883d91-->
2. **Pico de ativações de bloco armazenadas ($K/s + s$):** sem checkpointing mantém $36$; $s = 1$ mantém $36/1 + 1 = 37$; o valor ótimo $s = 6$ mantém apenas $36/6 + 6 = 12$ (redução de $3\times$).

<!--en:cb00f757-->
3. **O alocador em cache mantém os blocos liberados em seu pool reservado** para futuros tensores sem devolvê-los ao driver CUDA (`nvidia-smi`).

<!--en:1cd6e238-->
::: {.slide title="Resumo: GPUs, Dispositivos e Orçamentos de Memória"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:67063ea2-->
- **Colocalização e filas assíncronas:** mova o modelo para a GPU antes de construir o otimizador, transfira cada lote uma única vez na fronteira e evite paradas de sincronização com o host a cada passo.

<!--en:2f51346d-->
- **Benchmarks e visões de memória:** sempre faça aquecimento e sincronize em torno de cronômetros de GPU; distinga bytes ativos alocados do pool do alocador em cache e de `nvidia-smi`.

<!--en:99902994-->
- **Checkpointing de ativações:** segmentar $K$ camadas por $s = \sqrt{K}$ reduz a memória de ativações de $O(K)$ para $O(\sqrt{K})$ por $\sim 25\text{--}33\%$ de computação extra.
