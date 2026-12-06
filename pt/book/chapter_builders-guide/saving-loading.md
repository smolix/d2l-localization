<!--en:f44e2bdc-->
# Salvamento, Carregamento e Pesos Pré-Treinados

<!--en:825598a2-->
Uma rede neural treinada é surpreendentemente frágil: ela existe apenas na memória do processo que a treinou. No instante em que esse processo termina (seja porque o script concluiu, encontrou um erro, esbarrou em uma queda de energia do servidor ou rodou em uma instância de nuvem preemptível), todo peso aprendido desaparece, a menos que tenha sido salvo em disco. Nos modelos de brinquedo dos capítulos anteriores, perder o progresso custa minutos. Em escala moderna, pode apagar semanas de computação, e falhas de hardware não são exceções raras: são rotina. Ao longo de uma janela de 54 dias de pré-treinamento do Llama 3 de 405B em até 16 384 GPUs, a Meta registrou 419 interrupções inesperadas, cerca de uma a cada três horas :cite:`Grattafiori.Dubey.Jauhri.ea.2024`. Sem salvamento de checkpoints e retomada confiáveis, uma execução dessa escala jamais seria concluída.

<!--en:f165cb98-->
Salvar pesos atende a um segundo propósito igualmente onipresente: compartilhar modelos treinados para que outras pessoas possam executar inferência ou ajustá-los sem treinar do zero (veja a :numref:`sec_fine_tuning`). Ambos os fluxos de trabalho levantam as mesmas questões práticas: o que exatamente pertence ao disco, quais formatos de arquivo são seguros para carregar e como devemos verificar se os pesos correspondem à nossa arquitetura?

<!--en:d3955fb7-->
A resposta sobre *o que* salvar decorre diretamente da :numref:`sec_parameters`. Um modelo consiste em código mais estado: o código define a arquitetura e a passagem direta, enquanto o *estado* é a coleção de tensores nomeados (parâmetros e buffers igualmente) produzidos pelo treinamento. Serializamos apenas o estado, mapeando nomes para tensores, e reconstruímos o modelo instanciando a arquitetura em código e carregando esses tensores de volta. Retomar uma execução de treinamento interrompida exige ainda mais: além dos pesos do modelo, precisamos salvar o estado do otimizador (como os momentos móveis do Adam), os estados dos geradores de números aleatórios, o contador de passos e a configuração da arquitetura, tornando um checkpoint de treinamento várias vezes maior do que um arquivo de pesos para inferência.

<!--en:33e33be8-->
Nesta seção prática, primeiro inspecionamos e serializamos o estado do modelo; depois, contrastamos arquivos pickle inseguros com o formato seguro `safetensors`, construímos um checkpoint atômico de treinamento capaz de retomada bit a bit e concluímos carregando pesos pré-treinados da ResNet-50 em uma arquitetura modificada enquanto verificamos chaves ausentes e inesperadas.

<!--en:032e08b7-->
## Estado do Modelo

<!--en:3aff9f9c-->
Como um modelo contém dezenas ou centenas de tensores, salvá-lo exige armazenar um mapeamento de nomes para tensores. Cada framework gera esse mapeamento automaticamente percorrendo a árvore de módulos (veja a :numref:`sec_model_construction`), indexando cada tensor pelo seu caminho a partir da raiz. Abaixo, inspecionamos o estado de um MLP simples de uma única camada oculta com 256 unidades ocultas.

<!--en:13379995-->
`collect_params()` e `state_dict()` mapeiam caminhos separados por pontos (`hidden.weight`, `output.bias`) para parâmetros e buffers:

<!--en:28140a0f-->
`net.weights` lista variáveis que carregam seu `path` na árvore de camadas (`mlp/hidden/kernel`), usando argumentos explícitos `name=` para manter os caminhos determinísticos:

<!--en:7118c8dd-->
`nnx.state` retorna uma árvore de estado aninhada indexada pelos caminhos dos atributos dos módulos (`hidden.kernel`, `output.bias`):

<!--en:ab27789a-->
Observe que esse dicionário de estado registra nomes, formas e valores numéricos, e mais nada. Ele não contém nenhum vestígio da classe `MLP`, de sua lógica de passagem direta nem de sua função de ativação. Restaurar o modelo exige, portanto, código Python que recrie exatamente os mesmos nomes e formas correspondentes: até renomear um atributo de `output` para `head` quebra o mapeamento, apesar de calcular a mesma função. Mostramos como detectar e diagnosticar essas incompatibilidades mais adiante nesta seção.

<!--en:6bd7119d-->
## Pickle e safetensors

<!--en:bc7c95d4-->
Quando arquivos de checkpoint nunca saem do seu próprio disco, quase qualquer formato de serialização basta. No momento em que você baixa pesos pré-treinados de um repositório público ou aceita um checkpoint de outra pessoa, porém, surge uma questão de segurança: carregar esse arquivo pode executar código arbitrário na sua máquina? Infelizmente, com o formato padrão de serialização do Python, a resposta é sim.

<!--en:9eba8659-->
### Execução de Código no Carregamento

<!--en:fe99b532-->
O módulo embutido `pickle` do Python não armazena dados passivos: ele armazena um programa em bytecode que reconstrói objetos Python, e desserializá-lo *executa* esse programa, permitindo-lhe chamar qualquer função importável. Qualquer classe pode personalizar o que o pickle executa via `__reduce__`, retornando um objeto chamável e seus argumentos. Nosso exemplo `Tripwire` abaixo invoca `print` de forma inofensiva; um checkpoint malicioso poderia invocar `os.system` com a mesma facilidade.

<!--en:b290ae44-->
O NumPy usa `pickle` sempre que salva objetos Python não primitivos; carregar com `allow_pickle=True` executa a carga útil imediatamente:

<!--en:1359154e-->
`torch.save` grava um arquivo pickle; carregar com `weights_only=False` (o padrão antes do PyTorch 2.6) executa a carga útil imediatamente:

<!--en:4fdaaf4c-->
Por padrão, os carregadores rejeitam objetos Python arbitrários:

<!--en:f11bf97f-->
`np.load` recusa arquivos pickle, a menos que `allow_pickle=True` seja passado.

<!--en:9fa910b8-->
`torch.load` usa `weights_only=True` por padrão desde o PyTorch 2.6.

<!--en:8c57456f-->
Desserializadores restritos protegem você apenas na medida em que suas listas de permissão não contenham bugs, e vulnerabilidades históricas já contornaram até carregadores restritos endurecidos. Um formato de arquivo que simplesmente *não pode* codificar instruções executáveis elimina toda a superfície de ataque por projeto.

<!--en:99828c52-->
O modo `weights_only` do PyTorch é um carregador restrito desse tipo.

<!--en:a73e64ff-->
Os próprios checkpoints do TensorFlow e os arquivos `.weights.h5` do Keras não contêm pickle. Um arquivo `.keras` do modelo inteiro pode carregar código, a função de uma camada `Lambda`, que o Keras se recusa a executar, a menos que passemos `safe_mode=False`.

<!--en:c4901f55-->
### O Formato safetensors

<!--en:792ab894-->
O formato *safetensors* armazena estritamente dados brutos de tensores e metadados — nunca código. Sua disposição binária possui apenas três segmentos contíguos (veja a :numref:`fig_bg_safetensors_layout`): um inteiro little-endian de 8 bytes informando o tamanho do cabeçalho, um cabeçalho JSON em UTF-8 mapeando cada nome de tensor para seu dtype, sua forma e seus deslocamentos em bytes, e os buffers brutos dos tensores empacotados em sequência. O carregamento executa zero código; o leitor apenas valida o cabeçalho JSON e verifica se cada intervalo de bytes permanece dentro do arquivo. Como bônus adicional de sistemas, conhecer antecipadamente os deslocamentos exatos em bytes permite mapeamento em memória (`mmap`) e acesso aleatório a tensores individuais sem ler o arquivo inteiro. Independente de framework e rápido, o safetensors tornou-se o formato padrão de distribuição de pesos no Hugging Face Hub.

<!--en:7c502263-->
![O arquivo safetensors do MLP abaixo como uma faixa única de bytes: um tamanho de 8 bytes, o cabeçalho JSON com o dtype, a forma e o intervalo de bytes de cada tensor, e os bytes brutos dos quatro tensores em sequência, na ordem de seus nomes. Os deslocamentos sob os dados são os intervalos registrados pelo cabeçalho.](../img/bg-safetensors-layout.svg)

<!--en:c4a6ee38-->
Salvamos o estado do nosso MLP em `mlp.safetensors`, carregamo-lo em um clone novo e verificamos que ambas as instâncias produzem saídas idênticas.

<!--en:7357e40b-->
O ciclo de salvamento e leitura é exato bit a bit. Melhor ainda: como o cabeçalho é JSON puro em um deslocamento fixo, podemos inspecionar o conteúdo do arquivo usando apenas a biblioteca padrão do Python:

<!--en:6414a2a1-->
Cada intervalo de bytes é igual à contagem de elementos do tensor multiplicada por 4 bytes (`F32` = float32): o viés oculto de 256 elementos ocupa os primeiros 1024 bytes, o peso oculto de $256 \times 20 = 5{,}120$ elementos ocupa os próximos 20 480 bytes, e cada bloco começa imediatamente onde o anterior termina — puros dados de tensores com zero código oculto.

<!--en:ab229a0a-->
Para checkpoints temporários privados na sua própria máquina, os formatos nativos dos frameworks atendem perfeitamente. Sempre que pesos atravessarem uma fronteira de confiança (publicados para usuários ou baixados da web), use um formato livre de código como o safetensors combinado com uma soma de verificação criptográfica para que os destinatários possam verificar a integridade.

<!--en:60bb8bfd-->
## Checkpoints de Treinamento

<!--en:0f008482-->
Um arquivo contendo apenas os pesos basta para inferência, mas *não* para retomar o treinamento. O motivo é a otimização com estado. A maioria dos treinamentos modernos em aprendizado profundo usa o *Adam* (veja a :numref:`sec_adam`), que acompanha duas médias móveis por parâmetro (veja a :numref:`sec_parameters`): $\mathbf{m}$ para o gradiente $\mathbf{g}$ e $\mathbf{v}$ para seu quadrado elemento a elemento $\mathbf{g} \odot \mathbf{g}$, atualizando cada parâmetro no sentido oposto ao seu gradiente suavizado e reduzido onde os gradientes recentes foram grandes:

<!--en:8efaf481-->
Aqui $\eta$ é a taxa de aprendizado, $\epsilon$ é uma pequena constante (tipicamente $10^{-8}$), a divisão e a raiz quadrada atuam elemento a elemento, e os circunflexos indicam fatores de correção de viés que compensam a inicialização em zero (deduzidos na :numref:`sec_adam`). De modo crucial, $\mathbf{m}$ e $\mathbf{v}$ codificam o histórico da otimização: descarte-os, e o Adam se comportará como se o treinamento tivesse acabado de começar do zero.

<!--en:aee1de8b-->
Um checkpoint de treinamento verdadeiramente retomável reúne, portanto, cinco componentes distintos (veja a :numref:`fig_bg_checkpoint_contents`): (1) estado do modelo (parâmetros e buffers), (2) estado do otimizador ($\mathbf{m}$ e $\mathbf{v}$), (3) estados dos geradores de números aleatórios para que o embaralhamento de minilotes e o dropout continuem sem interrupção, (4) o contador de passos que governa a correção de viés do Adam e qualquer escalonador de taxa de aprendizado e (5) a configuração do modelo necessária para reconstruir a arquitetura. Os gradientes são omitidos porque o passo seguinte os recalcula imediatamente. Restam assim 12 dos 16 bytes por parâmetro mantidos durante o treinamento com Adam em fp32 (veja a :numref:`sec_parameters`), a saber, os pesos mais os dois momentos; logo, um checkpoint retomável para um modelo de 8 bilhões de parâmetros ocupa 96 GB: três vezes seus 32 GB de pesos em fp32 e seis vezes seu arquivo de inferência de 16 GB em bf16 (veja a :numref:`sec_numerics`).

<!--en:616348d0-->
![Os cinco compartimentos de um arquivo de checkpoint, cada um ligado por uma seta ao que restaura na retomada: estado do modelo com os pesos, estado do otimizador com as duas médias móveis do Adam, estado de RNG com a ordem dos dados e o dropout, passo com a posição no escalonador e configuração com a arquitetura.](../img/bg-checkpoint-contents.svg)

<!--en:770bd138-->
O salvamento de checkpoints também precisa ser *tolerante a falhas*: sobrescrever diretamente um checkpoint existente corre o risco de perder tanto a versão antiga quanto a nova caso o processo morra no meio da gravação. Em vez disso, gravamos em um arquivo temporário e o renomeamos atomicamente sobre o destino assim que a gravação termina, garantindo que qualquer leitor enxergue ou o checkpoint anterior completo ou o novo completo. A renomeação protege contra uma falha do processo. Sobreviver a uma queda de energia exige também um `os.fsync` no arquivo e em seu diretório, o que os exercícios exploram.

<!--en:0296bfb1-->
Gravamos `.params` (modelo), `.states` (pickle do Trainer — carregue apenas de discos confiáveis) e `.json` (passo, configuração e estado do RNG do NumPy) em arquivos `.tmp` antes de substituir atomicamente cada um com `os.replace`. Cada arquivo é substituído atomicamente, mas o conjunto dos três não: uma falha entre duas renomeações combina parâmetros novos com estado antigo do otimizador. Os exercícios constroem um manifesto que fecha essa brecha.

<!--en:48aed0b9-->
Empacotamos o estado do modelo, o estado do otimizador, o passo, `asdict(cfg)` e os estados de RNG da CPU/CUDA/`torch.Generator` em um dicionário composto apenas por tensores e tipos primitivos compatível com `weights_only=True`, salvando por meio de um arquivo `.tmp` e `os.replace`:

<!--en:bc0d1680-->
Para testar a retomada a partir de checkpoint, treinamos um pequeno regressor MLP de 64 unidades ocultas com o Adam ($\eta = 0.05$) em 256 exemplos lineares ruidosos em 20 dimensões, sorteando minilotes de 64 exemplos com um gerador aleatório dedicado de semente 0 para que a ordem dos minilotes passe a integrar o estado salvo no checkpoint. Como na :numref:`sec_model_construction`, uma classe de dados `Config` captura todos os hiperparâmetros arquiteturais e de treinamento para que viajem diretamente dentro do checkpoint.

<!--en:e1660af2-->
Treinamos por 200 passos, gravamos um checkpoint e continuamos imediatamente a mesma execução por mais 5 passos para criar nossa referência ininterrupta de 205 passos. Cada chamada a `train` registra a perda do minilote antes de cada passo de atualização.

<!--en:09806220-->
`tf.train.Checkpoint` agrupa o modelo, o otimizador, a variável de passo e `tf.random.Generator` em arquivos numerados de checkpoint (`run-tf-1`, ...), combinados com um arquivo de configuração `.cfg.json`. O TensorFlow executa essas operações em uma GPU quando há uma visível, e na GPU ele não soma os termos do gradiente de um viés em uma ordem fixa; duas execuções podem então diferir nos últimos bits, razão pela qual `train` roda na CPU:

<!--en:6fbdf3c3-->
Empacotamos a árvore de estado do modelo, a árvore de estado do otimizador, o array de chave do PRNG, o passo e o dicionário de configuração em um único dicionário e o salvamos atomicamente via Orbax (`ocp.StandardCheckpointer`):

<!--en:669a91fe-->
Agora simulamos o reinício em um novo processo: `resume` reconstrói o modelo e o otimizador a partir da configuração salva, restaura opcionalmente os estados do otimizador e do RNG junto com os pesos e executa os passos restantes até `num_steps`, enquanto `max_diff` informa a maior discrepância elemento a elemento entre os pesos de dois modelos:

<!--en:ee5793df-->
Como `Adam` do Keras cria suas variáveis de momento preguiçosamente na primeira atualização, `resume` chama `opt.build(model.trainable_variables)` antes de restaurar o estado no otimizador.

<!--en:3341a913-->
Comparamos a restauração do checkpoint completo com a omissão apenas do gerador aleatório (`restore_rng=False`, como se um script simplesmente redefinisse a semente para `0`) e medimos a discrepância máxima dos pesos em relação à instância ininterrupta de 205 passos `net`:

<!--en:bcc1b07f-->
Restaurar o checkpoint completo reproduz os pesos ininterruptos com erro zero (bit a bit). Omitir o estado do RNG faz com que o laço retomado repita os primeiríssimos minilotes em vez de sortear os próximos, introduzindo diferenças nos pesos de cerca de 0.004 a 0.02 (note que a igualdade bit a bit também supõe operações determinísticas, que examinamos na :numref:`sec_repro`).

<!--en:94f37c91-->
Descartar o estado do *otimizador* é muito mais destrutivo. Abaixo, retomamos o treinamento com os pesos salvos e o estado do RNG intactos, mas com um otimizador Adam recém-construído, e comparamos lado a lado as cinco perdas de minilote pós-retomada:

<!--en:2c8b9088-->
Com o estado salvo do otimizador, o treinamento prossegue suavemente com perdas em torno de 0.01 ou abaixo. Com um otimizador Adam novo, um *único* passo faz a perda explodir cerca de mil vezes e, mesmo quatro passos depois, ela permanece mais de cem vezes maior do que antes.

<!--en:33d95eb6-->
Por que um passo de um Adam recém-criado arruína um modelo quase convergido? A :eqref:`eq_saving_adam` conta toda a história. Partindo de $\mathbf{m} = \mathbf{0}$ e $\mathbf{v} = \mathbf{0}$, a correção de viés do Adam no passo 1 cancela exatamente o fator de inicialização, deixando $\hat{\mathbf{m}} = \mathbf{g}$ e $\hat{\mathbf{v}} = \mathbf{g} \odot \mathbf{g}$. Cada parâmetro com qualquer gradiente não nulo avança, portanto, por $\eta\, |g_i| / (|g_i| + \epsilon) \approx \eta = 0.05$: a taxa de aprendizado inteira, por menor que seja seu gradiente. Em contrapartida, o vetor $\mathbf{v}$ salvo preserva os quadrados de gradientes muito maiores do início do treinamento, mantendo $\sqrt{\hat{\mathbf{v}}}$ grande em relação aos minúsculos gradientes finais para que as atualizações permaneçam suaves. Quanto mais próximo da convergência um modelo estiver, mais violento será o reinício com um Adam não inicializado. Pesos isolados nunca bastam para retomar o treinamento.

<!--en:75916e7f-->
## Pesos Pré-Treinados

<!--en:322ecdc8-->
Passamos agora ao segundo grande uso do estado salvo: inicializar a partir de pesos treinados por outra pessoa. Uma espinha dorsal treinada no ImageNet (1.2 milhão de imagens em 1000 categorias) aprende representações visuais ricas que se transferem de forma limpa para novas tarefas. Adaptá-la a um problema de 10 classes é simples: carregue todas as camadas exceto a *cabeça* classificadora final e substitua-a por uma nova camada linear de 10 saídas. Abaixo, demonstramos isso com a ResNet-50 (~25 milhões de parâmetros, ou 23.5 milhões excluindo sua cabeça de 1000 classes). Estudaremos redes convolucionais no :numref:`chap_cnn` e no :numref:`chap_modern_cnn`; para fins de carregamento de pesos, a ResNet-50 é simplesmente um dicionário de estado com algumas centenas de tensores nomeados.

<!--en:531e0ff2-->
Arquivos externos de pesos raramente correspondem um a um a um modelo alvo personalizado, e ignorar silenciosamente as incompatibilidades é uma fonte notória de bugs. Para ver como um carregador cuidadoso audita transferências parciais, removemos dois grupos de tensores do estado pré-treinado da nossa ResNet-50: a cabeça de classificação (que *pretendemos* substituir) e todo o estágio final da espinha dorsal (simulando um checkpoint corrompido ou incompatível). Carregar os tensores restantes em uma ResNet-50 nova de 10 classes nos permite inspecionar dois conjuntos diagnósticos: chaves *ausentes* (parâmetros do modelo ausentes do arquivo, deixados com inicialização aleatória) e chaves *inesperadas* (entradas do arquivo não utilizadas pelo modelo).

<!--en:a3eb0abb-->
`load_state_dict(..., strict=False)` carrega as chaves correspondentes e retorna `(missing_keys, unexpected_keys)` diretamente:

<!--en:7be5dd27-->
Calculamos as chaves ausentes e inesperadas como diferenças de conjuntos entre os caminhos de parâmetros do modelo e as chaves do checkpoint:

<!--en:2a347227-->
Chaves ausentes para o peso e o viés da nova cabeça de 10 classes são esperadas, já que essa cabeça parte de inicialização aleatória. As chaves ausentes do estágio final da espinha dorsal são um sinal de alerta: se tivéssemos carregado às cegas com correspondência parcial, uma grande parte da nossa ResNet-50 “pré-treinada” permaneceria silenciosamente como ruído aleatório. Aqui o conjunto de chaves inesperadas está vazio; um conjunto não vazio de chaves inesperadas geralmente sinaliza um módulo renomeado cujos pesos nunca foram carregados. Em código de produção, verifique sempre explicitamente que os conjuntos de chaves ausentes e inesperadas correspondem *apenas* às camadas que você pretendia substituir ou descartar, gerando um erro em qualquer outro caso.

<!--en:49f5938e-->
Uma vez verificado o carregamento, o aprendizado por transferência começa tipicamente *congelando* a espinha dorsal pré-treinada (veja a :numref:`subsec_freezing`) para que as atualizações iniciais treinem apenas a nova cabeça, antes de descongelar seletivamente camadas mais profundas (veja a :numref:`sec_fine_tuning`).

<!--en:994397f0-->
Tudo neste capítulo até aqui viveu na memória principal da CPU. Na :numref:`sec_use_gpu`, movemos tanto o estado quanto a computação para GPUs.

<!--en:30ac03ff-->
## Resumo

<!--en:da6ca64c-->
Persistir um modelo salva seu *estado* (um dicionário que mapeia caminhos da árvore de módulos para tensores de parâmetros e buffers), enquanto a arquitetura em si reside no código. Como o `pickle` do Python executa código arbitrário no carregamento, pesos compartilhados através de fronteiras de confiança devem usar um formato livre de código como o `safetensors` (um prefixo de comprimento de 8 bytes, um cabeçalho JSON e bytes empacotados de tensores). Checkpoints de treinamento tolerantes a falhas gravam atomicamente por meio de arquivos temporários e capturam cinco componentes: estado do modelo, estado do otimizador, estado de RNG, contador de passos e configuração. Restaurar todos os cinco retoma o treinamento bit a bit; descartar o estado de RNG desvia o fluxo de dados, e descartar os momentos do Adam faz com que o primeiro passo retomado desloque cada parâmetro pela taxa de aprendizado inteira, elevando a perda em várias ordens de grandeza. Ao carregar pesos pré-treinados em uma arquitetura modificada, audite sempre os conjuntos de chaves ausentes e inesperadas em relação às suas expectativas em vez de ignorar incompatibilidades silenciosamente.

<!--en:2294243a-->
## Exercícios

<!--en:41290a51-->
1. [code] **Cabeçalho do safetensors.** O comprimento do cabeçalho do arquivo safetensors do MLP é o inteiro little-endian de 8 bytes no início do arquivo (veja a :numref:`fig_bg_safetensors_layout`).
    1. Preveja e depois meça como esse comprimento muda quando a largura oculta é dobrada e quando uma terceira camada é adicionada. Explique quais partes do cabeçalho dependem de fato dos tamanhos dos tensores.
    1. Leia o viés da camada oculta a partir do arquivo usando apenas o cabeçalho e posicionamentos de leitura no arquivo, sem a biblioteca safetensors. Decodifique os bytes com o dtype e a forma que o cabeçalho registra e verifique que o resultado é igual ao tensor retornado por `load_file`.
    1. Explique por que um checkpoint baseado em pickle não pode oferecer a mesma leitura de um único tensor sem desserializar todo o grafo de objetos.

<!--en:48b2b6fe-->
2. [code] **Carregamento parcial.** Defina `MLP2`, uma cópia de `MLP` que insere uma segunda camada oculta `hidden2` de largura 256 antes da camada de saída e renomeia o atributo `output` para `head`.
    1. Carregue `mlp.safetensors` em `MLP2` com `load_dict(..., allow_missing=True, ignore_extra=True)`. Calcule os conjuntos de chaves ausentes e inesperadas e explique cada entrada.
    1. Renomeie as chaves do arquivo para os nomes usados por `MLP2` antes de carregar. Confirme que apenas `hidden2` mantém sua inicialização nova e faça o carregamento gerar erro diante de qualquer chave inesperada e de qualquer chave ausente fora de `hidden2`.

    *Adaptado de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), “Warmstarting Model Using Parameters from a Different Model”.*

<!--en:5f64d242-->
2. [code] **Carregamento parcial.** Defina `MLP2`, uma cópia de `MLP` que insere uma segunda camada oculta `hidden2` de largura 256 antes da camada de saída e renomeia o atributo `output` para `head`.
    1. Carregue `mlp.safetensors` em `MLP2` com `load_state_dict(..., strict=False)`. Leia o relatório retornado e explique cada chave ausente e cada chave inesperada.
    1. Renomeie as chaves do arquivo para os nomes usados por `MLP2` antes de carregar. Confirme que apenas `hidden2` mantém sua inicialização nova e faça o carregamento gerar erro diante de qualquer chave inesperada e de qualquer chave ausente fora de `hidden2`.

    *Adaptado de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), “Warmstarting Model Using Parameters from a Different Model”.*

<!--en:5512be56-->
2. [code] **Carregamento parcial.** Defina `MLP2`, uma cópia de `MLP` que insere uma segunda camada oculta chamada `hidden2` de largura 256 antes da camada de saída e nomeia a camada de saída `head` em vez de `output`.
    1. Carregue `mlp.safetensors` em `MLP2` atribuindo cada variável cujo `path` apareça no arquivo. Liste as variáveis que mantêm sua inicialização nova e as entradas do arquivo que não encontram variável correspondente, e explique cada uma.
    1. Renomeie as chaves do arquivo para os caminhos usados por `MLP2` antes da atribuição. Confirme que apenas `hidden2` mantém sua inicialização nova e faça o carregamento gerar erro diante de qualquer chave inesperada e de qualquer caminho ausente fora de `hidden2`.

    *Adaptado de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), “Warmstarting Model Using Parameters from a Different Model”.*

<!--en:9e06d3d0-->
2. [code] **Carregamento parcial.** Defina `MLP2`, uma cópia de `MLP` que insere uma segunda camada oculta `hidden2` de largura 256 antes da camada de saída e renomeia o atributo `output` para `head`.
    1. Carregue `mlp.safetensors` em `MLP2` com uma mesclagem por conjuntos de chaves como a usada para carregar o estado danificado da ResNet-50. Informe os conjuntos de chaves ausentes e inesperadas e explique cada entrada.
    1. Renomeie as chaves do arquivo para os nomes usados por `MLP2` antes da mesclagem. Confirme que apenas `hidden2` mantém sua inicialização nova e faça a mesclagem gerar erro diante de qualquer chave inesperada e de qualquer chave ausente fora de `hidden2`.

    *Adaptado de Matthew Inkawhich, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html), “Warmstarting Model Using Parameters from a Different Model”.*

<!--en:d67c819b-->
3. [code] **Ida e volta de dtype.** ● Um número `float16` armazena 5 bits de expoente e 10 bits de mantissa, contra 8 e 23 em `float32` (veja a :numref:`sec_numerics`). Converta os parâmetros de um modelo `MLP` para `float16`, salve-os e carregue-os de volta em um modelo `MLP` em `float32`.
    1. Preveja o maior erro relativo de um parâmetro restaurado a partir da largura da mantissa. Meça a máxima diferença absoluta e, sobre os parâmetros não nulos, a máxima diferença relativa entre os valores restaurados e os originais. Explique qualquer parâmetro cujo erro relativo exceda a previsão.
    1. Compare as saídas do modelo `MLP` original e do restaurado sobre `X` e decida se essa ida e volta é aceitável para inferência.
    1. O Adam mantém uma média móvel dos quadrados dos gradientes. Calcule o que `float16` armazena para o quadrado de um elemento de gradiente igual a $10^{-4}$ e explique por que um checkpoint retomável mantém o estado do otimizador em `float32`.

<!--en:3b585cd8-->
4. [extended] **Manifesto tolerante a falhas.** ●
    1. Construa um utilitário que grave o estado do modelo, o estado do otimizador e um arquivo JSON de metadados sob um novo prefixo numerado pelo passo e, em seguida, publique os três renomeando para o destino um único manifesto que registre o nome, o tamanho e a soma de verificação de cada arquivo.
    1. Simule duas falhas: uma queda depois que os três arquivos foram gravados, mas antes da renomeação do manifesto, e o truncamento de um arquivo de um checkpoint já publicado. Mostre que o recarregamento retoma a partir do checkpoint completo anterior no primeiro caso e rejeita o checkpoint corrompido no segundo.
    1. Uma renomeação é atômica, de modo que um leitor enxerga ou o manifesto antigo ou o novo. O padrão POSIX não exige que os dados dos arquivos renomeados cheguem ao disco antes da própria renomeação. `os.fsync` força o envio ao disco das gravações em buffer de um arquivo ou das entradas de um diretório. Indique onde o utilitário deve chamar `os.fsync` para que uma queda de energia deixe intacto ou o checkpoint anterior ou o novo, e explique cada chamada.

<!--en:d451fd99-->
[Discussões](https://d2l.discourse.group/t/36757)

<!--en:9571056e-->
Entrada/Saída de Arquivos, Checkpoints e Serialização<br>**dicionários de estado · RCE via pickle vs. safetensors · checkpoints atômicos em 5 partes · auditoria de chaves pré-treinadas**

<!--en:2b23de38-->
::: {.slide title="Por Que Checkpoints e Arquivos Seguros São Críticos"}

<!--en:64c35049-->
[Tolerância a Falhas e Segurança]{.kicker}

<!--en:ce2766da-->
- **Falhas de hardware são rotina:** durante 54 dias de pré-treinamento do Llama 3 de 405B em $16{,}384$ GPUs, a Meta registrou **419 interrupções inesperadas** (~1 falha a cada 3 horas).

<!--en:a84f208e-->
- **Retomar exige mais do que pesos:** reiniciar o Adam apenas a partir dos pesos salvos faz com que o primeiríssimo passo de atualização exploda a perda em $>100\times$.

<!--en:4ce0a5b0-->
- **Execução arbitrária de código no carregamento:** baixar um checkpoint `pickle` de terceiros pode executar comandos maliciosos de shell no instante em que `load` é chamado.

<!--en:d469ca67-->
::: {.slide title="Serializa-se a Árvore de Estado, Nunca o Código da Classe Python"}

<!--en:0abf09b3-->
[Estado vs. Arquitetura]{.kicker}

<!--en:5b00ad35-->
- O dicionário de estado armazena apenas `(path, shape, dtype, raw_bytes)`, sem nenhum vestígio da classe `MLP`:

<!--en:1c2d1117-->
::: {.slide title="Risco de Segurança: O Pickle do Python Executa Código ao Carregar"}

<!--en:8f5f7a39-->
[Por Que o Pickle É Inseguro para Compartilhamento]{.kicker}

<!--en:beb60584-->
- O formato `pickle` do Python é uma máquina virtual baseada em pilha que executa objetos chamáveis arbitrários retornados por `__reduce__`:

<!--en:144332c5-->
::: {.slide title="Carregadores Endurecidos Recusam Objetos Arbitrários por Padrão"}

<!--en:191f1e70-->
[Desserializadores com Lista de Permissão]{.kicker}

<!--en:c74d4c03-->
- Carregadores endurecidos recusam objetos arbitrários em pickle, enquanto `safetensors` elimina por completo a superfície de ataque do interpretador de opcodes:

<!--en:b0a0df2f-->
::: {.slide title="O Formato safetensors: Zero Código e mmap sem Cópia"}

<!--en:0c06a5ad-->
[Intercâmbio Seguro de Pesos]{.kicker}

<!--en:6bcf0529-->
Um arquivo `safetensors` armazena metadados passivos e bytes brutos de tensores em três segmentos planos:

<!--en:db1d6a0b-->
1. **Inteiro sem sinal little-endian de 8 bytes (`<Q`):** comprimento exato em bytes $n$ do cabeçalho JSON.

<!--en:9bd849ac-->
2. **Cabeçalho JSON em UTF-8 ($n$ bytes):** mapeia o caminho de cada tensor para seu `dtype`, `shape` e deslocamentos de bytes `[begin, end]` relativos ao segmento de dados.

<!--en:9ad7e36f-->
3. **Bytes brutos empacotados dos tensores:** buffers contíguos de arrays alinhados em sequência, permitindo **mapeamento instantâneo em memória sem cópia (`mmap`)** e acesso aleatório a um único tensor sem ler o arquivo inteiro.

<!--en:47081d2b-->
::: {.slide title="Salvando e Auditando um Arquivo safetensors Byte a Byte"}

<!--en:71fd7eb3-->
[Ciclo Completo e Inspeção de Cabeçalho do safetensors]{.kicker}

<!--en:7a24503e-->
- Salvamos nosso MLP em `mlp.safetensors`, verificamos a restauração bit a bit e analisamos seu cabeçalho usando os módulos padrão `struct` e `json`.

<!--en:87dcc2cb-->
::: {.slide title="Salvando e Restaurando um Arquivo safetensors"}

<!--en:71fd7eb3-2-->
[Ciclo Completo e Inspeção de Cabeçalho do safetensors]{.kicker}

<!--en:5ac08213-->
::: {.slide title="Analisando o Cabeçalho do safetensors à Mão"}

<!--en:71fd7eb3-3-->
[Ciclo Completo e Inspeção de Cabeçalho do safetensors]{.kicker}

<!--en:317f794e-->
::: {.slide title="Por Que Retomar o Treinamento Exige o Estado do Otimizador"}

<!--en:12634e4f-->
[Otimização com Estado no Adam]{.kicker}

<!--en:92397b29-->
- **Por que um Adam novo faz a perda disparar:** descartar $\mathbf{m}$ e $\mathbf{v}$ na retomada ($\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$) força a correção de viés do passo 1 a definir $\hat{\mathbf{m}}_1 = \mathbf{g}$ e $\hat{\mathbf{v}}_1 = \mathbf{g} \odot \mathbf{g}$.

<!--en:90cd26db-->
- **Choque do passo completo:** cada parâmetro avança por $\Delta w_i = -\eta \, \frac{g_i}{|g_i| + \epsilon} \approx \pm \eta$, saltando para fora da bacia de convergência.

<!--en:fe9530ee-->
::: {.slide title="Os Cinco Compartimentos de um Checkpoint de Treinamento Retomável"}

<!--en:0b1e8e73-->
[Anatomia Completa do Checkpoint]{.kicker}

<!--en:df68c80d-->
- **Cinco estados obrigatórios:** estado do modelo (parâmetros + buffers), estado do otimizador ($\mathbf{m}, \mathbf{v}$), estados dos PRNGs (CPU, GPU, carregador de dados), contador de passos $t$ e configuração da arquitetura.

<!--en:247646e6-->
- **Gravações atômicas tolerantes a falhas:** grave sempre em um arquivo temporário (`path + '.tmp'`) e chame `os.replace(tmp, path)` para que uma falha no meio da gravação jamais corrompa o checkpoint anterior.

<!--en:ab17013a-->
::: {.slide title="Dimensionando um Checkpoint de 8B de Parâmetros: 96 GB em Disco"}

<!--en:f68d42c2-->
[Aritmética de Armazenamento de Checkpoints]{.kicker}

<!--en:9226523a-->
- **Arquivo de inferência (`16 GB` em `bf16`):** armazena apenas os pesos $\mathbf{w}$ do modelo a $2\text{ B/param}$.

<!--en:46971594-->
- **Checkpoint retomável de treinamento (`96 GB` em `fp32`):** armazena pesos $\mathbf{w}$ (`32 GB`) $+$ $\mathbf{m}$ do Adam (`32 GB`) $+$ $\mathbf{v}$ do Adam (`32 GB`) $= 12\text{ B/param}$ ($6\times$ maior que na inferência; os gradientes $\mathbf{g}$ não são salvos em disco).

<!--en:e8b40835-->
::: {.slide title="Implementando Funções Auxiliares Atômicas de Salvamento e Carregamento" only="pytorch,mxnet"}

<!--en:b8943190-->
[Checkpoints Tolerantes a Falhas em Código]{.kicker}

<!--en:007b6414-->
- A função auxiliar `save_checkpoint` agrupa todos os cinco compartimentos e os efetiva atomicamente via `os.replace`.

<!--en:72fb02b4-->
::: {.slide title="Funções Auxiliares Atômicas de Salvamento e Carregamento em Código" only="pytorch,mxnet"}

<!--en:b8943190-2-->
[Checkpoints Tolerantes a Falhas em Código]{.kicker}

<!--en:8705c017-->
::: {.slide title="Testando a Retomada Bit a Bit após 200 Passos"}

<!--en:dbb2c465-->
[Verificação Experimental]{.kicker}

<!--en:2dec6088-->
- Restaurar todos os cinco compartimentos reproduz os passos 201–205 até o último bit (`0.0` de diferença), enquanto omitir o estado do RNG repete os minilotes iniciais:

<!--en:06532e50-->
::: {.slide title="Descartar o Estado do Otimizador Arruína Modelos Quase Convergidos"}

<!--en:0e67dda9-->
[O Salto na Perda com um Adam Novo]{.kicker}

<!--en:bf8f9e15-->
- Retomar a partir do passo 200 com pesos e estado de RNG salvos, mas com um **otimizador Adam recém-inicializado**, faz a perda saltar em cerca de três ordens de grandeza logo após a primeira atualização:

<!--en:8b6a2f39-->
::: {.slide title="Carregando Pesos Pré-Treinados da Espinha Dorsal sob uma Nova Cabeça"}

<!--en:38ef4284-->
[Configuração de Aprendizado por Transferência]{.kicker}

<!--en:7cd6e837-->
Ao adaptar uma ResNet-50 pré-treinada no ImageNet ($\sim 25\text{M}$ de parâmetros, $1{,}000$ classes) para um conjunto de dados de 10 classes, mantemos a espinha dorsal pré-treinada e substituímos a cabeça linear final (`2048 -> 10`):

<!--en:2f8523ea-->
::: {.slide title="Auditando Chaves Ausentes e Inesperadas em Carregamentos Parciais"}

<!--en:ad5beb54-->
[Detectando Incompatibilidades Silenciosas de Checkpoints]{.kicker}

<!--en:988b4ab8-->
- Ao carregar pesos externos em uma arquitetura modificada de forma não estrita, inspecione sempre as chaves ausentes e inesperadas.

<!--en:1b2fa6cd-->
::: {.slide title="Lendo a Auditoria de Chaves de um Carregamento Parcial"}

<!--en:ad5beb54-2-->
[Detectando Incompatibilidades Silenciosas de Checkpoints]{.kicker}

<!--en:07c815e9-->
::: {.slide title="Teste de Conceitos: Serialização e Retomada de Checkpoints"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:e8025b20-->
Resolva estas três questões sobre checkpoints:

<!--en:72bbc623-->
1. Suponha que um MLP ($20 \to 256 \to 10$, `float32`) salvo em `mlp.safetensors` tenha um cabeçalho JSON de $n = 296$ bytes (o comprimento exato depende dos nomes de tensores que o framework grava). Qual é o tamanho total exato do arquivo em bytes?

<!--en:f2885448-->
2. O regressor $20 \to 64 \to 1$ tem $20 \times 64 + 64 + 64 \times 1 + 1 = 1{,}409$ parâmetros. Ao retomar em $\eta = 0.05$ com um otimizador Adam novo ($\mathbf{m}=\mathbf{v}=\mathbf{0}$) e todos os elementos do gradiente não nulos, qual é a norma euclidiana $\|\Delta \mathbf{w}\|_2$ da primeiríssima atualização de parâmetros?

<!--en:b7b4e128-->
3. Ao renomear `self.fc` para `self.classifier` na ResNet-50 e carregar um checkpoint pré-treinado original com `strict=False`, o que aparece em `missing_keys` e em `unexpected_keys`?

<!--en:557b98b6-->
**Respostas:**

<!--en:31be5ef7-->
1. **$8 + 296 + 4 \times 7{,}946 = 32{,}088$ bytes:** prefixo de comprimento de 8 bytes $+$ cabeçalho JSON de 296 bytes $+$ $31{,}784$ bytes para os $7{,}946$ parâmetros em `float32`.

<!--en:4bd3b3b7-->
2. **$\|\Delta \mathbf{w}\|_2 \approx 0.05 \sqrt{1{,}409} \approx 1.88$:** cada coordenada avança por $\pm \eta = \pm 0.05$ independentemente de quão pequena seja $\|\mathbf{g}\|_2$.

<!--en:977ea09b-->
3. **`missing_keys` lista `classifier.weight, classifier.bias` (mantidos aleatórios); `unexpected_keys` lista `fc.weight, fc.bias` (ignorados do arquivo).**

<!--en:a83bda2d-->
::: {.slide title="Resumo: Salvamento, Carregamento e Pesos Pré-Treinados"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:0d7345e7-->
- **Dicionários de estado e `safetensors`:** salve dados de tensores indexados pelo caminho na árvore; use `safetensors` (comprimento de 8 bytes + JSON + bytes brutos) para compartilhamento sem RCE e com `mmap` sem cópia.

<!--en:01cde870-->
- **Checkpoints atômicos em 5 partes:** salve estado do modelo, $\mathbf{m}, \mathbf{v}$ do Adam, estados de PRNG, passo $t$ e configuração ($12\text{ B/param} = 96\text{ GB}$ para 8B) via `.tmp` + `os.replace`.

<!--en:89ede936-->
- **Auditoria de chaves pré-treinadas:** verifique que `missing_keys` e `unexpected_keys` correspondem *apenas* às camadas substituídas intencionalmente.
