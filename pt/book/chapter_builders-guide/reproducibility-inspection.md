<!--en:780fdc3f-->
# Reprodutibilidade e Inspeção

<!--en:8d1c4c05-->
Suponha que você ajuste uma única linha em um script de treinamento e a acurácia de validação no Fashion-MNIST suba 0.3 ponto percentual. Antes de comemorar, você precisa saber quanto duas execuções do script *inalterado* variam por conta própria. Na :numref:`subsec_seed_spread`, executamos a regressão softmax cinco vezes diferindo apenas na semente aleatória e observamos as acurácias finais variarem de um a quatro pontos percentuais simplesmente por causa de diferentes pesos iniciais e do embaralhamento dos lotes, encobrindo completamente um ganho de 0.3 ponto.

<!--en:413b2575-->
Depurar uma execução de treinamento que trava apresenta o problema espelhado: se a perda explode para NaN após horas de treinamento, queremos reproduzir a sequência exata de passos que levou à falha e então observar por dentro a rede em execução para identificar qual camada emitiu o primeiro valor não finito.

<!--en:79b67299-->
Esta seção trata de ambas as partes em conjunto. Primeiro, tornamos as execuções repetíveis controlando geradores de números pseudoaleatórios (sementes globais, objetos geradores privados e processos trabalhadores de carregamento de dados) e depois enfrentamos o ponto mais delicado na GPU: a não associatividade do ponto flutuante sob reduções atômicas paralelas. Segundo, inspecionamos modelos em execução sem modificar seu código usando *hooks* (e seus equivalentes em cada framework) para registrar escalas de ativação, capturar a primeira camada com NaN e monitorar normas de gradientes. Ambas as partes se reforçam mutuamente: diagnósticos internos só são comparáveis entre duas versões de código quando nada mais muda entre as execuções. Em uma primeira leitura, fique à vontade para passar rapidamente pelas subseções sobre objetos geradores e trabalhadores de carregamento de dados, retornando a elas quando seus pipelines de dados realizarem aumentos aleatórios.

<!--en:b067c583-->
## Sementes e Geradores de Números Aleatórios

<!--en:0127875f-->
A aleatoriedade entra em um pipeline de treinamento por muito mais lugares do que a maioria dos praticantes imagina: inicialização de pesos (veja a :numref:`sec_init_param`), máscaras de dropout a cada passo, embaralhamento de minilotes época a época, aumentos aleatórios de dados (recortes, espelhamentos, variação de cor) e processos trabalhadores paralelos do carregador de dados. Todo número aleatório vem de um *gerador de números pseudoaleatórios* (PRNG), um algoritmo determinístico cuja sequência inteira é determinada por sua *semente* (seed) inicial. Fixar a semente de cada gerador que o pipeline utiliza trava, portanto, cada sorteio aleatório.

<!--en:2ba98bfe-->
### Sementes Globais

<!--en:9d73e200-->
Os frameworks de aprendizado profundo ou extraem números aleatórios de um gerador global compartilhado ou exigem passar explicitamente o estado do gerador como argumento. Abaixo, demonstramos a definição de sementes em um pequeno laço de treinamento de cinco passos em que os pesos e as entradas sintéticas vêm todos de uma única fonte com semente fixa.

<!--en:cf3ba6fc-->
`mnp.random.seed(k)` define a semente dos geradores globais de CPU e GPU do framework (note que `random` do Python e `np.random` do NumPy devem receber semente separadamente se forem usados).

<!--en:53506c71-->
`torch.manual_seed(k)` define a semente dos geradores globais de CPU e GPU do framework (note que `random` do Python e `np.random` do NumPy devem receber semente separadamente se forem usados).

<!--en:68f19a14-->
`tf.keras.utils.set_random_seed(k)` define em uma só chamada a semente de `random` do Python, do RNG global do NumPy e do RNG global do TensorFlow.

<!--en:7fd5ff02-->
O JAX não possui RNG global: toda função aleatória recebe uma *chave* explícita (`jax.random.key(seed)`), gerando fluxos independentes via `jax.random.split`.

<!--en:057b4195-->
Ambas as execuções com `seed=0` coincidem *bit a bit* (cada peso e a perda final são idênticos) porque pesos iniciais, dados e aritmética determinística idênticos produzem gradientes idênticos (examinamos a ordem das operações na :numref:`subsec_deterministic_arithmetic`). Alterar a semente para `1` produz uma trajetória e uma perda distintas.

<!--en:9c977d4e-->
Colocamos a execução do TensorFlow na CPU. Em uma GPU, o mesmo código com semente fixa produz perdas iguais, mas, em algumas execuções, pesos que diferem em seus últimos bits.

<!--en:6090b59f-->
### Objetos Geradores

<!--en:793e7e1e-->
Depender de um único PRNG global acopla todos os trechos de código que sorteiam a partir dele: adicionar uma única camada extra ou uma impressão aleatória temporária durante a depuração desloca todo o fluxo subsequente, alterando silenciosamente de uma só vez as divisões de treinamento/validação, as inicializações de pesos e as máscaras de dropout. Um *objeto gerador* privado isola um fluxo atrás de sua própria semente para que sorteios não relacionados em outros pontos jamais o perturbem.

<!--en:e1f6826f-->
Como o MXNet não possui objetos geradores privados, redefinimos a semente imediatamente antes dos sorteios que devem permanecer fixos:

<!--en:d9fa398e-->
`torch.Generator().manual_seed(42)` cria um fluxo PRNG isolado, imune a sorteios globais:

<!--en:30e176b6-->
`tf.random.Generator.from_seed(42)` cria um fluxo PRNG isolado, imune a sorteios globais:

<!--en:1987db8e-->
Toda chave do JAX já é um valor isolado e sem estado — sorteios com `key_other` nunca afetam `key_split`:

<!--en:819be5c3-->
### Trabalhadores do Carregador de Dados

<!--en:d0fdb1b0-->
Quando carregadores de dados preparam minilotes em processos *trabalhadores* (workers) paralelos, o aumento aleatório de dados introduz dois modos de falha silenciosos. Se os trabalhadores forem criados via `fork` do sistema operacional como clones do processo principal sem redefinição de semente, cada trabalhador herda exatamente o mesmo estado do gerador e produz aumentos “aleatórios” idênticos. Em sentido oposto, se cada trabalhador for inicializado a partir da entropia do sistema operacional, duas execuções jamais coincidirão.

<!--en:4c5a77d1-->
`DataLoader` do Gluon cria processos trabalhadores via fork com cópias idênticas do estado global do RNG do NumPy e não aceita `worker_init_fn`. Para evitar sorteios idênticos entre trabalhadores, inicialize um gerador por exemplo `np.random.default_rng([seed, i])` dentro de `__getitem__` (e defina `np.random.seed` para a ordem de embaralhamento do carregador):

<!--en:40c42393-->
`DataLoader` inicializa os RNGs do PyTorch, de `random` e global do NumPy de cada trabalhador a partir de `base_seed + worker_id`, mas um atributo privado `np.random.default_rng()` em `Dataset` é clonado de forma idêntica entre trabalhadores criados via fork, a menos que sua semente seja redefinida via `worker_init_fn` usando `torch.utils.data.get_worker_info().seed`:

<!--en:ced52432-->
`tf.data` executa threads paralelas dentro de um único processo e recebe sementes explícitas (`Dataset.shuffle(buffer_size, seed=0)`), evitando por projeto a duplicação de RNG por fork:

<!--en:366eae85-->
No JAX, os trabalhadores recebem chaves explícitas obtidas via `jax.random.split(key, num_workers)` e `jax.random.fold_in(key, epoch)`, tornando impossível o compartilhamento acidental de estado, a menos que dois trabalhadores recebam a mesma chave.

<!--en:47ae25b0-->
Sem redefinição de semente por trabalhador ou por exemplo, ambos os trabalhadores produzem números “aleatórios” idênticos na primeira linha; a definição adequada de sementes fornece sorteios distintos e reprodutíveis na segunda linha.

<!--en:433648de-->
### A Aleatoriedade como Valor

<!--en:abb71f5b-->
Todos os bugs de trabalhadores acima decorrem de estado mutável oculto do gerador sendo copiado ou compartilhado implicitamente nos bastidores. APIs funcionais de aleatoriedade eliminam o estado oculto tratando a aleatoriedade como um valor explícito: toda chamada aleatória recebe uma chave, chamá-la duas vezes com a mesma chave retorna números idênticos, e fluxos independentes vêm da divisão explícita de chaves. Embora ainda seja possível reutilizar uma chave acidentalmente, essa reutilização fica visível diretamente no código. O preço é passar chaves por todas as funções estocásticas. Uma semente global é simplesmente o atalho implícito para esse mesmo contrato, e objetos geradores privados recuperam o isolamento explícito sempre que necessário.

<!--en:79286e64-->
O módulo `jax.random` do JAX funciona dessa maneira.

<!--en:5bfdcc53-->
### A Dispersão entre Sementes

<!--en:b09ee08c-->
Agora medimos a variância entre sementes mencionada no início da seção. Abaixo, treinamos a regressão softmax (veja a :numref:`sec_softmax_concise`) no Fashion-MNIST por três épocas em uma GPU ao longo de cinco sementes (de 0 a 4), definindo a semente de todos os geradores envolvidos e retornando a acurácia final de validação e os pesos de cada execução.

<!--en:0eba80b7-->
Mesmo que todas as cinco execuções rodem código e hiperparâmetros idênticos, suas acurácias finais dispersam-se por um a quatro pontos percentuais em torno de 81%, confirmando que um salto de 0.3 ponto em uma única execução é puro ruído. Comparações empíricas sólidas sempre relatam a média e a dispersão ao longo de múltiplas sementes.

<!--en:dfccefef-->
Para verificar que apenas a escolha da semente causou essas diferenças, reexecutamos `seed=0` e comparamos tanto a acurácia quanto cada peso com a primeira execução:

<!--en:22f03a31-->
A nova execução iguala de forma idêntica a acurácia de validação da primeira execução. Se cada peso individual coincide até o último bit depende de a GPU somar números em ponto flutuante em uma ordem fixa, algo que sementes sozinhas não controlam (veja a :numref:`subsec_deterministic_arithmetic`).

<!--en:a3b12252-->
Em uma GPU, a redução do gradiente do viés no TensorFlow soma termos em ordem não determinística de threads, de modo que duas execuções em GPU com a mesma semente podem diferir por $\sim 10^{-6}$ em seus bits menos significativos.

<!--en:b5c89c5b-->
## Aritmética Determinística

<!--en:d65803ff-->
Definir sementes fixa *quais* números aleatórios uma execução sorteia, não *como* a aritmética de ponto flutuante os combina. Como toda adição em ponto flutuante arredonda para o valor representável mais próximo, a adição em ponto flutuante *não* é associativa: mudar a ordem da soma pode alterar o resultado.

<!--en:8521042d-->
Três números em float32 tornam o efeito inconfundível. Perto de $10^8$, números adjacentes em float32 ficam separados por 8 (veja a :numref:`sec_numerics`), de modo que $-10^8 + 1$ arredonda de volta diretamente para $-10^8$:

<!--en:4b435b31-->
Simplesmente deslocar os parênteses muda a resposta de `1.0` para `0.0`. Em reduções longas, a discrepância é mais sutil, porém onipresente: somar um milhão de números em ponto flutuante da frente para trás ou de trás para frente difere rotineiramente nos bits menos significativos.

<!--en:53fd63a2-->
Em uma CPU com número fixo de threads, a ordem de redução geralmente permanece constante, de modo que execuções com semente fixa se repetem de forma limpa. Em uma GPU, milhares de threads competem em paralelo, e vários kernels rápidos (incluindo gradientes de embeddings, somas dispersas scatter-add, certas passagens reversas de convolução e reduções) acumulam resultados parciais por meio de *adições atômicas* que chegam na ordem em que as threads terminam. Duas execuções com a mesma semente na mesma GPU podem, portanto, divergir em seus bits menos significativos, o que passos caóticos de gradiente com o tempo amplificam em curvas de perda visivelmente distintas. Todo framework oferece um modo determinístico (ou kernel alternativo) que força uma ordem fixa de soma, tipicamente com algum custo de velocidade. Abaixo, observamos isso diretamente em uma operação *scatter-add* na GPU que soma um milhão de números aleatórios em dez compartimentos duas vezes seguidas.

<!--en:b25f296d-->
`MXNET_ENFORCE_DETERMINISM=1` restringe algoritmos de convolução do cuDNN, mas deixa `npx.index_add` não determinístico na GPU; reescrever a operação scatter-add como uma multiplicação por matriz one-hot usa uma redução de ordem fixa do cuBLAS:

<!--en:2fa8700c-->
`torch.use_deterministic_algorithms(True)` alterna operações como `index_add_` para kernels determinísticos (ou gera `RuntimeError` caso não exista nenhum):

<!--en:382a8f91-->
`tf.config.experimental.enable_op_determinism()` força kernels determinísticos de GPU (como `tf.math.unsorted_segment_sum`) pelo restante do processo:

<!--en:3ca14d76-->
Passar `compiler_options={'xla_gpu_deterministic_ops': True}` para `jax.jit` (ou definir `XLA_FLAGS=--xla_gpu_deterministic_ops=true`) força reduções determinísticas de GPU no XLA:

<!--en:bd0d194f-->
Sem o determinismo ativado, duas operações scatter-add consecutivas exatamente sobre os mesmos dados na GPU diferem por alguns milésimos em somas de algumas centenas; com um kernel determinístico, ambas as chamadas coincidem bit a bit.

<!--en:eb43d523-->
Com essa opção ativada, operações aleatórias precisam ter uma semente definida, já que uma operação que obtém sua própria semente a partir do sistema operacional também é não determinística. Podemos demonstrar a regra limpando a semente global:

<!--en:b227241b-->
Lembre-se do escopo adequado da reprodutibilidade bit a bit: ela vale apenas em uma única máquina, pilha de software e configuração de hardware; nenhum framework promete bits idênticos entre atualizações de bibliotecas, diferentes arquiteturas de GPU ou entre CPU e GPU. O determinismo bit a bit é uma ferramenta valiosa de *depuração* para isolar por bisseção o passo exato em que duas execuções divergem. A reprodutibilidade científica é ao mesmo tempo mais flexível e mais rigorosa: qualquer melhoria genuína (“esta mudança arquitetural melhora a acurácia”) deve se sustentar de forma robusta ao longo de múltiplas sementes, relatada como média e dispersão exatamente como na :numref:`subsec_seed_spread` (~81%, variando de 1–4 pontos). Assim como ocorre nos formatos de 16 bits (veja a :numref:`sec_numerics`), qualquer afirmação que se inverta sob uma nova semente ou sob arredondamento do último bit precisa de evidências mais fortes.

<!--en:7a4c3dc7-->
## Inspeção de Modelos com Hooks

<!--en:1dab14a0-->
Repetir um bug de forma confiável prova que ele é real, mas não *onde* dentro da rede ele se origina. Inserir instruções de impressão no método `forward` de cada camada é trabalhoso e impraticável em modelos de bibliotecas de terceiros cujo código-fonte você não deseja bifurcar. Um *hook* resolve isso de forma limpa: trata-se de uma função de retorno registrada de fora do modelo que o framework invoca automaticamente antes ou depois da execução de uma camada.

<!--en:94e3a019-->
`block.register_forward_hook(f)` executa `f(block, inputs, output)` dentro de `__call__` após `forward` (e `register_forward_pre_hook` roda antes dele).

<!--en:85a52851-->
`module.register_forward_hook(f)` executa `f(module, inputs, output)` dentro de `__call__` após `forward` (e retornar um novo tensor substitui a saída).

<!--en:0059043d-->
O Keras não possui API externa de hooks; em vez disso, construímos um `tf.keras.Model` secundário expondo tensores simbólicos intermediários de um grafo funcional, ou registramos tensores dentro de um método `call` personalizado.

<!--en:93fd9ace-->
`nnx.capture(net, nnx.Intermediate, method_outputs=nnx.Intermediate)(X)` captura o valor de retorno de cada submódulo em uma única chamada funcional sem modificar o código do modelo.

<!--en:110a38bd-->
![O encapsulador `__call__` como um pipeline: a entrada passa pelos pré-hooks, depois por forward e depois pelos hooks até a saída, com os dois estágios de hooks tracejados em laranja contra o azul contínuo de forward, e uma seta lateral saindo do estágio de hooks para um observador capaz de capturar, verificar ou modificar.](../img/bg-hooks.svg)

<!--en:eadf3c9b-->
Para nossos exemplos de inspeção, construímos uma pilha residual de oito blocos de largura 64 entre uma camada de 20 entradas e uma cabeça de 10 saídas (veja a :numref:`sec_model_construction`), em que cada bloco calcula $\mathbf{h} = \mathbf{x} + \textrm{body}(\mathbf{x})$ com pesos inicializados por Xavier (veja a :numref:`subsec_xavier`) e vieses nulos. Deixamos deliberadamente essa rede sem semente fixa para que cada execução sorteie novos pesos aleatórios, razão pela qual as medições diagnósticas abaixo são citadas como faixas típicas.

<!--en:6c29c95f-->
As execuções com semente acima deixaram o gerador global do MXNet em um estado fixo, o que fixaria também os pesos deste modelo; por isso, a célula primeiro redefine a semente do gerador a partir da entropia do sistema operacional.

<!--en:9337b795-->
As execuções com semente acima deixaram o gerador global do PyTorch em um estado fixo, o que fixaria também os pesos deste modelo; por isso, a célula primeiro redefine a semente do gerador a partir da entropia do sistema operacional com `torch.seed()`.

<!--en:ea90c59f-->
### Estatísticas de Ativação

<!--en:17ec0ccf-->
Na :numref:`sec_init_param`, percorremos manualmente os blocos em um laço para medir os desvios padrão das ativações ao longo da profundidade. Com hooks, podemos coletar exatamente o mesmo perfil de um modelo não modificado em apenas algumas linhas sobre um minilote de 256 entradas normais padrão:

<!--en:1972d24e-->
Os desvios padrão das ativações sobem continuamente com a profundidade, indo de cerca de 0.7 logo após a camada de entrada para cerca de 3–4.5 após o oitavo bloco, acompanhando de perto a teoria. A inicialização de Xavier dá aos pesos da camada de entrada $20 \to 64$ variância $2/84$, produzindo variância de saída $20 \cdot 2/84 \approx 0.48$ (desvio padrão 0.69). Cada bloco residual soma então uma saída do corpo aproximadamente não correlacionada cuja variância é metade da variância de sua entrada (a primeira camada linear preserva a variância, a ReLU reduz pela metade o quadrado médio e a segunda camada linear o preserva), multiplicando a variância total por $1.5$ (e o desvio padrão por $\sqrt{1.5} \approx 1.22$) a cada bloco. Ao longo de oito blocos, $0.69 \times 1.5^4 \approx 3.5$, bem no meio de nossas medições. Essa é exatamente a análise de crescimento de variância da :numref:`sec_init_param` (com fator $1.5$ aqui em vez de $2$ sob a inicialização de He), evidenciando por que ramos residuais profundos se beneficiam de projeções de saída reduzidas por escala.

<!--en:bed2233b-->
Duas regras mantêm os hooks livres de vazamentos de memória: sempre chame `.detach()` em qualquer tensor armazenado dentro de um hook (caso contrário, todo o grafo do autograd permanece vivo na memória entre os passos) e sempre remova o identificador do hook (`h.detach()`) assim que a inspeção terminar.

<!--en:9f53bf92-->
Duas regras mantêm os hooks livres de vazamentos de memória: sempre chame `.detach()` em qualquer tensor armazenado dentro de um hook (caso contrário, todo o grafo do autograd permanece vivo na memória entre os passos) e sempre remova o identificador do hook (`h.remove()`) assim que a inspeção terminar.

<!--en:839d6c17-->
`probe(X)` não anexa nenhum estado persistente ao modelo, de modo que nada precisa ser desanexado ou removido depois.

<!--en:d7b15839-->
`nnx.capture` não anexa nenhum estado persistente ao modelo, de modo que nada precisa ser desanexado ou removido depois.

<!--en:9070aa22-->
### Um Detector de NaN

<!--en:2686433e-->
Quando uma perda de treinamento vira subitamente NaN no passo 40 000, sua primeira pergunta diagnóstica é: *qual camada emitiu o primeiro valor não finito?* Anexar um hook de finitude a cada camada folha aponta a culpada em uma única passagem direta, pois os hooks são executados na ordem de execução direta. Para testar nosso detector, injetamos deliberadamente um NaN em um peso do terceiro bloco residual (índice 3):

<!--en:bfe1cfc8-->
O hook identifica imediatamente a camada corrompida no bloco 3 sem adicionar uma única instrução de impressão dentro das classes das camadas. É claro que capturar um NaN plantado é o caso limpo de demonstração; em uma falha real de treinamento, o detector aponta o primeiro *sintoma*, enquanto a causa subjacente (como o crescimento descontrolado das ativações culminando em estouro) pode começar várias camadas antes.

<!--en:d4ae7e59-->
### Inspeção de Gradientes

<!--en:7ae18d83-->
Podemos monitorar a passagem reversa com a mesma precisão. Como as ativações diretas cresceram ao longo dos nossos oito blocos residuais, será que os gradientes crescem no sentido inverso? Usando o quadrado médio da saída sobre 256 entradas normais padrão como perda, registramos a norma do gradiente na saída de cada bloco residual ao lado das normas dos gradientes do peso e do viés da primeira camada linear do bloco 3.

<!--en:e54545bf-->
Para inspecionar gradientes de saídas intermediárias sem hooks reversos, somamos um tensor nulo `Z` à saída de cada bloco e diferenciamos em relação a `Z`:

<!--en:d9dc6213-->
`module.register_full_backward_hook(f)` invoca `f(module, grad_input, grad_output)` durante `backward()` (disparando em ordem topológica reversa, do último bloco até o primeiro):

<!--en:762f5296-->
`tape.gradient(loss, [acts[1:], net.trainable_variables])` calcula os gradientes em relação tanto às saídas funcionais intermediárias quanto às variáveis treináveis em uma única chamada:

<!--en:32df3dcf-->
Lendo de trás para frente, do oitavo bloco até o primeiro, a norma do gradiente na saída cresce cerca de $1.2\times$ a $1.4\times$ por bloco (de cinco a seis vezes ao longo da pilha), espelhando o crescimento direto de $1.22\times$ exatamente pelo mesmo motivo: na passagem reversa, cada bloco residual soma o gradiente do ramo de volta ao gradiente da conexão de atalho. Normas isoladas de gradientes de parâmetros dizem pouco por si sós, mas compará-las ao longo da profundidade ou acompanhá-las ao longo dos passos de treinamento revela imediatamente dinâmicas de desaparecimento ou explosão (veja os exercícios).

<!--en:3580cd70-->
Lembre-se do que essas ferramentas de depuração resolvem e do que não resolvem: elas não podem forçar duas máquinas diferentes a coincidir bit a bit, nem uma única execução pode decidir se um ganho experimental é real (para isso, compare distribuições ao longo de múltiplas sementes). Ainda assim, combinadas com checkpoints retomáveis (veja a :numref:`sec_read_write`), você agora dispõe de todas as peças necessárias para reproduzir uma tarefa com falha até o momento exato da queda e anexar um hook diagnóstico para isolar a camada responsável.

<!--en:f37062da-->
O modelo de linguagem de 8 bilhões de parâmetros que abriu este capítulo não encolheu (ele ainda ocupa 32 GB em fp32), mas nada sobre como os frameworks lidam com ele é mais uma caixa-preta. Construir arquiteturas a partir de configurações, auditar parâmetros e buffers, inicializar pilhas profundas, criar camadas e gradientes personalizados, treinar em precisão mista, salvar checkpoints tolerantes a falhas, gerenciar memória de GPU e inspecionar execuções ao vivo operam todos exatamente sobre a mesma árvore de módulos. Equipados com esse conjunto de ferramentas de engenharia, estamos prontos para avançar para arquiteturas construídas em torno da estrutura de dados do mundo real, começando pelas redes neurais convolucionais no :numref:`chap_cnn`.

<!--en:30ac03ff-->
## Resumo

<!--en:36926a5c-->
Toda escolha aleatória no treinamento (inicialização, embaralhamento, dropout e aumento de dados) remonta a geradores de números pseudoaleatórios controlados por sementes, com objetos geradores privados ou chaves explícitas impedindo que código não relacionado perturbe um fluxo. Como a adição em ponto flutuante não é associativa e operações atômicas paralelas em GPU somam em ordem arbitrária de threads, a repetibilidade bit a bit também exige kernels determinísticos e vale apenas em uma única máquina e pilha de software, tornando o determinismo bit a bit uma ferramenta de depuração enquanto conclusões científicas devem se sustentar ao longo de múltiplas sementes. Por fim, hooks diretos e reversos (e seus equivalentes nos frameworks) nos permitem inspecionar escalas de ativação, normas de gradientes e primeiras ocorrências de NaN dentro de modelos não modificados.

<!--en:2294243a-->
## Exercícios

<!--en:3d307450-->
1. [code] **Orçamento de variância residual.** Sejam $\mathbf{x}_k$, $\mathbf{b}_k$ e $\mathbf{h}_k$ a entrada, a saída do corpo e a saída do bloco $k$ de `net`, com cada variância calculada sobre todos os elementos. Em um único lote, registre para cada `ResidualBlock` a variância de $\mathbf{x}_k$ com `register_forward_pre_hook` (o pré-hook recebe a tupla de argumentos, portanto desempacote-a), a de $\mathbf{h}_k$ com `register_forward_hook` e a de $\mathbf{b}_k$ com um hook direto em seu `body`. Os desvios padrão na tabela da :numref:`subsec_activation_stats` crescem porque cada bloco soma a saída de seu corpo ao fluxo. Meça quão aproximadamente

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   vale para cada bloco e nomeie o termo que essa equação omite.

<!--en:25edcc03-->
2. [code] **Sementes e carregamento de dados.** ● Estenda `train_once` para carregar seus dados por meio da classe `DataLoader` do Gluon com `shuffle=True` e `num_workers=4`, mantendo a única chamada `mnp.random.seed(seed)` no início. O MXNet não possui objetos geradores, então o conjunto de dados usa o NumPy: ele adiciona ruído a cada exemplo dentro de `__getitem__`, sorteado de um objeto `np.random.default_rng()` criado no construtor do conjunto de dados.
    1. Preveja se duas execuções com a mesma semente concordam na ordem de embaralhamento e no ruído, e se os quatro trabalhadores sorteiam o mesmo ruído. Justifique cada previsão a partir de onde essa aleatoriedade é sorteada e depois verifique todas as três.
    1. Defina a semente do ruído a partir do índice do exemplo, como nesta seção, corrija a ordem de embaralhamento e verifique que duas execuções agora concordam. Um exemplo passa então a receber o mesmo ruído em todas as épocas, o que anula o propósito do aumento de dados. Altere a definição de sementes para que o ruído mude de época para época e ainda assim se repita de execução para execução.

<!--en:e3708223-->
3. [code] **Monitor de divergência.** ● Transforme a verificação de finitude da :numref:`subsec_nan_finder` em um monitor de treinamento passo a passo. Reconstrua `net` e treine-a com o SGD à taxa de aprendizado 1 sobre o erro quadrático médio entre sua saída e alvos normais padrão, usando um único lote fixo de 256 entradas normais padrão. Informe o primeiro passo em que a saída de uma camada se torna não finita e a primeira dessas camadas por profundidade. Verifique também a perda em cada passo e informe se ela se torna não finita antes de qualquer saída de camada.

<!--en:c6c3cc80-->
4. [code] **Normas de gradientes.** ● Reconstrua `net`, multiplique o peso de cada camada `Dense` dentro de seus blocos residuais por 3 e use o quadrado médio da saída em um lote fixo como perda.
    1. Calcule a norma do gradiente de saída de cada bloco como nesta seção e a norma do gradiente dos parâmetros de cada bloco a partir de `net.collect_params()`. Trace o gráfico de ambas as famílias de normas em função da profundidade.
    1. Expresse o gradiente do peso de uma camada linear em função da entrada da camada e de seu gradiente de saída. Use essa expressão para explicar por que os dois perfis de profundidade diferem e indique qual família monitorar para detectar um sinal reverso explosivo.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:495717cf-->
1. [code] **Orçamento de variância residual.** Sejam $\mathbf{x}_k$, $\mathbf{b}_k$ e $\mathbf{h}_k$ a entrada, a saída do corpo e a saída do bloco $k$, com cada variância calculada sobre todos os elementos. Em um único lote, registre para cada `ResidualBlock` a variância de $\mathbf{x}_k$ com `register_forward_pre_hook` (o pré-hook recebe a tupla de argumentos, portanto desempacote-a), a de $\mathbf{h}_k$ com um hook direto no bloco e a de $\mathbf{b}_k$ com um hook direto em seu `body`. Os desvios padrão na tabela da :numref:`subsec_activation_stats` crescem porque cada bloco soma a saída de seu corpo ao fluxo. Meça quão aproximadamente

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   vale para cada bloco e nomeie o termo que essa equação omite.

<!--en:3bf3b774-->
2. [code] **Sementes e carregamento de dados.** ● Estenda `train_once` para carregar seus dados por meio de um `DataLoader` com `shuffle=True` e `num_workers=4`, mantendo a única chamada `torch.manual_seed(seed)` no início. O conjunto de dados adiciona ruído a cada exemplo dentro de `__getitem__`, sorteado de um objeto `np.random.default_rng()` criado no construtor do conjunto de dados. Execute o código como um script autônomo, pois processos trabalhadores iniciados com `spawn`, o padrão no macOS e no Windows, não conseguem importar uma classe de conjunto de dados definida em um notebook.
    1. Preveja se duas execuções com a mesma semente concordam na ordem de embaralhamento e no ruído, e se os quatro trabalhadores sorteiam o mesmo ruído. Justifique cada previsão a partir de onde essa aleatoriedade é sorteada e depois verifique todas as três.
    1. Adicione a função `seed_worker` desta seção e um `generator` com semente fixa ao carregador, e verifique que duas execuções agora concordam e que os trabalhadores sorteiam ruídos diferentes. Um exemplo recebe o mesmo ruído na segunda época que recebeu na primeira? Explique a resposta a partir de quando o carregador sorteia sua semente base e chama o inicializador.

    *Adaptado da documentação do PyTorch [Multi-process data loading](https://docs.pytorch.org/docs/stable/data.html#randomness-in-multi-process-data-loading).*

<!--en:e3708223-2-->
3. [code] **Monitor de divergência.** ● Transforme a verificação de finitude da :numref:`subsec_nan_finder` em um monitor de treinamento passo a passo. Reconstrua `net` e treine-a com o SGD à taxa de aprendizado 1 sobre o erro quadrático médio entre sua saída e alvos normais padrão, usando um único lote fixo de 256 entradas normais padrão. Informe o primeiro passo em que a saída de uma camada se torna não finita e a primeira dessas camadas por profundidade. Verifique também a perda em cada passo e informe se ela se torna não finita antes de qualquer saída de camada.

<!--en:3edb5371-->
4. [code] **Normas de gradientes.** ● Reconstrua `net`, multiplique o peso de cada camada linear dentro de seus blocos residuais por 3 e use o quadrado médio da saída em um lote fixo como perda.
    1. Registre a norma do gradiente de saída de cada bloco como nesta seção. Após a passagem reversa, calcule a norma do gradiente dos parâmetros de cada bloco e trace o gráfico de ambas as famílias em função da profundidade.
    1. Expresse o gradiente do peso de uma camada linear em função da entrada da camada e de seu gradiente de saída. Use essa expressão para explicar por que os dois perfis de profundidade diferem e indique qual família monitorar para detectar um sinal reverso explosivo.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:1ef20436-->
1. [code] **Orçamento de variância residual.** Sobrescreva `call` em `ResidualBlock` para que ele armazene a variância de sua entrada, da saída de seu corpo e de sua própria saída, e execute um modelo `Checked` recém-construído em um único lote. Sejam $\mathbf{x}_k$, $\mathbf{b}_k$ e $\mathbf{h}_k$ esses três tensores para o bloco $k$, com cada variância calculada sobre todos os elementos. Os desvios padrão na tabela da :numref:`subsec_activation_stats` crescem porque cada bloco soma a saída de seu corpo ao fluxo. Meça quão aproximadamente

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   vale para cada bloco e nomeie o termo que essa equação omite.

<!--en:46d521a5-->
2. [code] **Sementes e carregamento de dados.** ● Trabalhe em um novo processo, já que a seção chamou `enable_op_determinism`, o que não pode ser desfeito. Construa um pipeline `tf.data` sobre `Dataset.range(64)` que embaralhe com `shuffle(64, seed=0)` e adicione ruído a cada elemento em um `map` com `num_parallel_calls=4`, e inicie cada execução com `tf.keras.utils.set_random_seed(0)`.
    1. Sorteie o ruído a partir do gerador global do NumPy por meio de `tf.numpy_function`. Preveja se duas execuções associam o mesmo ruído ao mesmo elemento sob o padrão `deterministic=True` e justifique a previsão a partir de onde a aleatoriedade é sorteada. Verifique ao longo de cinco execuções.
    1. Repita as cinco execuções mais duas vezes: uma com `tf.config.experimental.enable_op_determinism()` chamado no início do programa, e outra sem isso, mas com o ruído sorteado por `tf.random.stateless_normal`, com semente dada pelo valor do elemento. Explique cada resultado.

<!--en:8f0cfda3-->
3. [code] **Monitor de divergência.** ● Transforme a verificação de finitude da :numref:`subsec_nan_finder` em um monitor de treinamento passo a passo. Reconstrua o modelo `Checked` e treine-o com o SGD à taxa de aprendizado 1 sobre o erro quadrático médio entre sua saída e alvos normais padrão, usando um único lote fixo de 256 entradas normais padrão. Informe o primeiro passo em que a saída de uma camada se torna não finita e a primeira dessas camadas por profundidade. Verifique também a perda em cada passo e informe se ela se torna não finita antes de qualquer saída de camada.

<!--en:8dcf6dd6-->
4. [code] **Normas de gradientes.** ● Reconstrua `net`, multiplique o kernel de cada camada `Dense` dentro de seus blocos residuais por 3 e use o quadrado médio da saída em um lote fixo como perda.
    1. Calcule a norma do gradiente de saída de cada bloco como nesta seção e a norma do gradiente dos parâmetros de cada bloco a partir dos gradientes das variáveis treináveis. Trace o gráfico de ambas as famílias de normas em função da profundidade.
    1. Expresse o gradiente do kernel de uma camada linear em função da entrada da camada e de seu gradiente de saída. Use essa expressão para explicar por que os dois perfis de profundidade diferem e indique qual família monitorar para detectar um sinal reverso explosivo.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:5da3ef2e-->
1. [code] **Orçamento de variância residual.** Sejam $\mathbf{x}_k$, $\mathbf{b}_k$ e $\mathbf{h}_k$ a entrada, a saída do corpo e a saída do bloco $k$, com cada variância calculada sobre todos os elementos. Colete a saída de cada camada e a saída de cada corpo a partir de uma única chamada de `nnx.capture` com `method_outputs=nnx.Intermediate`. A entrada do bloco $k$ é a saída da camada anterior a ele. Os desvios padrão na tabela da :numref:`subsec_activation_stats` crescem porque cada bloco soma a saída de seu corpo ao fluxo. Meça quão aproximadamente

   $$\textrm{Var}[\mathbf{h}_k] = \textrm{Var}[\mathbf{x}_k] + \textrm{Var}[\mathbf{b}_k]$$

   vale para cada bloco e nomeie o termo que essa equação omite.

<!--en:58d803dc-->
2. [code] **Sementes e carregamento de dados.** ● Simule um pipeline de entrada com quatro trabalhadores em Python puro: divida um conjunto de dados de 64 exemplos com 20 atributos em quatro partes, uma por trabalhador, e faça cada trabalhador adicionar ruído gaussiano aos seus exemplos com `jax.random.normal`.
    1. Obtenha as chaves de ruído dividindo uma chave base em chaves por trabalhador com `jax.random.split(key, 4)` e incorporando o número da época em cada uma com `jax.random.fold_in`. Verifique que duas execuções a partir da mesma chave base produzem ruído idêntico. Em seguida, reduza o número de trabalhadores para dois e verifique se cada exemplo ainda recebe o mesmo ruído.
    1. Obtenha a chave de cada exemplo, em vez disso, incorporando o número da época na chave base e depois incorporando o índice do exemplo. Repita ambas as verificações e explique qual construção torna o ruído de um exemplo independente de como os exemplos são atribuídos aos trabalhadores.

<!--en:e3708223-3-->
3. [code] **Monitor de divergência.** ● Transforme a verificação de finitude da :numref:`subsec_nan_finder` em um monitor de treinamento passo a passo. Reconstrua `net` e treine-a com o SGD à taxa de aprendizado 1 sobre o erro quadrático médio entre sua saída e alvos normais padrão, usando um único lote fixo de 256 entradas normais padrão. Informe o primeiro passo em que a saída de uma camada se torna não finita e a primeira dessas camadas por profundidade. Verifique também a perda em cada passo e informe se ela se torna não finita antes de qualquer saída de camada.

<!--en:3864c825-->
4. [code] **Normas de gradientes.** ● Reconstrua `net`, multiplique o kernel de cada camada linear dentro de seus blocos residuais por 3 e use o quadrado médio da saída em um lote fixo como perda.
    1. Calcule a norma do gradiente de saída de cada bloco como nesta seção e a norma do gradiente dos parâmetros de cada bloco a partir da árvore retornada por `nnx.grad`. Trace o gráfico de ambas as famílias de normas em função da profundidade.
    1. Expresse o gradiente do kernel de uma camada linear em função da entrada da camada e de seu gradiente de saída. Use essa expressão para explicar por que os dois perfis de profundidade diferem e indique qual família monitorar para detectar um sinal reverso explosivo.
   :exlabel:`ex_reproducibility-inspection-gradient-norms`

<!--en:62210101-->
[Discussões](https://d2l.discourse.group/t/36759)

<!--en:85e9f461-->
Reprodutibilidade, Depuração e Inspeção de Modelos<br>**sementes e chaves de PRNG · trabalhadores de carregamento de dados · operações atômicas não associativas em GPU · hooks diretos e reversos**

<!--en:8be70322-->
::: {.slide title="Por Que Reprodutibilidade e Inspeção de Modelos Andam Juntas"}

<!--en:bd549f17-->
[Validade Científica vs. Caça a Bugs]{.kicker}

<!--en:4f5024a3-->
- **Um ganho de 0.3 ponto em acurácia é real ou ruído aleatório?** Cinco execuções exatamente do *mesmo* script de treinamento no Fashion-MNIST diferindo apenas na semente aleatória variam entre $1\text{--}4$ pontos percentuais.

<!--en:fdc66a5a-->
- **Por que a perda virou `NaN` no passo 40 000?** Depurar falhas em estágios avançados exige reproduzir a trajetória exata e inspecionar ativações e gradientes das camadas por meio de hooks não invasivos.

<!--en:004f2dfe-->
::: {.slide title="Por Onde a Aleatoriedade Entra em um Pipeline de Aprendizado Profundo"}

<!--en:26be0852-->
[Cinco Pontos de Entrada Estocásticos]{.kicker}

<!--en:0f1d1f3b-->
- **Aleatoriedade do modelo e das camadas:** inicialização de pesos ($\mathbf{W}_0$) e máscaras estocásticas da passagem direta (Dropout $\boldsymbol{\xi}_j$).

<!--en:cd7f5dd4-->
- **Aleatoriedade dos dados e dos trabalhadores:** embaralhamento de minilotes por época, aumentos aleatórios de dados e trabalhadores multiprocesso do carregador de dados criados via fork (que clonam estados idênticos do RNG do NumPy, a menos que recebam nova semente por trabalhador).

<!--en:84402ff4-->
::: {.slide title="Definir Sementes Repete uma Trajetória de Treinamento Bit a Bit" except="tensorflow"}

<!--en:82b483f9-->
[Sementes Globais vs. Chaves Explícitas]{.kicker}

<!--en:3fce1fb4-->
Ao definir a semente de cada PRNG usado pelo laço, duas execuções com `seed=0` produzem perdas e pesos idênticos até o último bit:

<!--en:466a80ed-->
- **Ressalva de cobertura:** uma semente do framework **não** define a semente de `random` do Python nem de `np.random` do NumPy — quando o conjunto de dados usa NumPy, é preciso definir sua semente explicitamente também.

<!--en:18e48e18-->
::: {.slide title="Definir Sementes Repete uma Trajetória de Treinamento Bit a Bit" only="tensorflow"}

<!--en:82b483f9-2-->
[Sementes Globais vs. Chaves Explícitas]{.kicker}

<!--en:3fce1fb4-2-->
Ao definir a semente de cada PRNG usado pelo laço, duas execuções com `seed=0` produzem perdas e pesos idênticos até o último bit:

<!--en:e7c619d6-->
- **Ressalva de cobertura:** `tf.keras.utils.set_random_seed` define juntos `random` do Python, `np.random` do NumPy e o TensorFlow; `tf.random.set_seed` isolado cobre apenas o TensorFlow.

<!--en:b5aa835d-->
::: {.slide title="Objetos Geradores Privados Evitam o Acoplamento de Fluxos"}

<!--en:f364e56d-->
[Isolando Fluxos Estocásticos]{.kicker}

<!--en:6f3d7085-->
- Um **objeto gerador** privado (ou uma chave dividida) isola um fluxo aleatório para que adicionar uma chamada de depuração jamais desloque pesos ou lotes subsequentes:

<!--en:58685406-->
::: {.slide title="O Bug de Fork no DataLoader com Múltiplos Trabalhadores" only="pytorch,mxnet"}

<!--en:b4aa8ff4-->
[Por Que Trabalhadores via Fork Duplicam Sorteios Aleatórios]{.kicker}

<!--en:7301e811-->
Quando um `DataLoader` inicia `num_workers=2` processos via `fork` do sistema operacional, cada trabalhador herda um clone idêntico de qualquer atributo `np.random.default_rng()` presente no conjunto de dados:

<!--en:afbee469-->
- **Lotes idênticos entre trabalhadores (Linha 1):** sem redefinição de semente por trabalhador, o Trabalhador 0 e o Trabalhador 1 geram exatamente os mesmos números “aleatórios”, de modo que os dois lotes na primeira linha são idênticos.

<!--en:6c6a6905-->
- **A correção (Linha 2):** redefina a semente do gerador de cada trabalhador dentro de `worker_init_fn` usando `get_worker_info().seed` (ou defina a semente por índice de exemplo `[base_seed, i]`).

<!--en:28be3484-->
::: {.slide title="Embaralhamento Determinístico em Pipelines de Dados Multithread" only="tensorflow"}

<!--en:09dc5457-->
[Definindo Sementes em Pipelines tf.data]{.kicker}

<!--en:a3ebe9f9-->
- No TensorFlow, `tf.data` executa threads trabalhadoras paralelas dentro de um único processo e recebe `seed=` explícito em `.shuffle(buffer_size, seed=0)`:

<!--en:d5aafd68-->
::: {.slide title="Chaves Explícitas de PRNG Eliminam Estado Oculto nos Trabalhadores" only="jax"}

<!--en:a41ade9b-->
[A Aleatoriedade como Valor Puro]{.kicker}

<!--en:16ad29af-->
- **Chaves funcionais sem estado:** no JAX, `jax.random.normal(key, shape)` é uma função determinística pura de `key`.

<!--en:e9d84f5c-->
- **Fluxos independentes por trabalhador:** dividir uma chave base via `jax.random.split(base_key, num_workers)` ou `jax.random.fold_in(base_key, idx)` torna impossível a duplicação acidental de fluxos.

<!--en:a26ddd2f-->
::: {.slide title="Medindo a Variância entre Sementes ao Longo de Cinco Execuções"}

<!--en:866c5107-->
[Reprodutibilidade Estatística]{.kicker}

<!--en:fa09763d-->
Treinar regressão softmax no Fashion-MNIST por 3 épocas ao longo de cinco sementes (`0..4`) com código e hiperparâmetros idênticos revela a variância natural da otimização estocástica:

<!--en:ace2554f-->
- **Nunca confie em uma diferença de semente única:** as acurácias finais de validação variam entre $1\text{--}4$ pontos percentuais entre sementes; relate sempre **média $\pm$ desvio padrão** ao longo de múltiplas sementes.

<!--en:f97b51cf-->
::: {.slide title="Por Que a Adição em Ponto Flutuante Não É Associativa"}

<!--en:227aefdc-->
[O Detalhe Aritmético]{.kicker}

<!--en:41b09298-->
- Como toda adição em ponto flutuante arredonda para o valor representável mais próximo, $(a + b) + c \neq a + (b + c)$:

<!--en:195b0ccd-->
- **Absorção em $10^8$:** perto de $10^8$, números adjacentes em `float32` ficam separados por $8.0$, de modo que $10^8 + (-10^8 + 1.0) = 0.0$, enquanto $(10^8 - 10^8) + 1.0 = 1.0$.

<!--en:e40de096-->
::: {.slide title="Reduções Atômicas em GPU e Chaves de Kernels Determinísticos"}

<!--en:7bf655ce-->
[Por Que Execuções com Semente em GPU Divergem]{.kicker}

<!--en:81fab9ba-->
Em uma GPU, milhares de threads acumulam somas parciais em compartimentos compartilhados (em `scatter_add`, `index_add_`, passagens reversas de embeddings e convoluções) por meio de **adições atômicas** que chegam na ordem em que as threads terminam:

<!--en:e52aa650-->
- **Ativando o determinismo bit a bit em GPU:** ativar kernels determinísticos impõe uma árvore fixa de redução para que execuções consecutivas na GPU coincidam bit a bit.

<!--en:8664cc57-->
::: {.slide title="Determinismo Bit a Bit vs. Reprodutibilidade Científica"}

<!--en:ce624784-->
[Escopo da Repetibilidade Bit a Bit]{.kicker}

<!--en:51ff27ba-->
- **O determinismo bit a bit é uma ferramenta local de depuração:** garante bits idênticos em **uma máquina, uma arquitetura de GPU e uma versão de biblioteca** para isolar por bisseção o passo exato em que um bug ou `NaN` aparece.

<!--en:9e71e198-->
- **A reprodutibilidade científica é estatística:** melhorias reais de modelagem devem se sustentar ao longo de múltiplas sementes aleatórias ($N \ge 5$) e sobreviver a pequenas reassociações de ponto flutuante entre hardwares.

<!--en:c48b7b58-->
::: {.slide title="Inspeção Não Invasiva de Modelos com Hooks de Execução"}

<!--en:e00a8fa3-->
[Observando Camadas de Fora]{.kicker}

<!--en:45516778-->
Ao depurar uma rede profunda ou um modelo fechado de biblioteca de terceiros, editar o método `forward` de cada camada para inserir instruções `print` é trabalhoso. **Hooks** envolvem `__call__` em torno da execução de cada submódulo a partir de fora:

<!--en:471c5590-->
- **Pipeline em torno de `forward`:** invocar `net(X)` executa os pré-hooks registrados, roda `forward(X)` e passa `(module, inputs, output)` para os hooks diretos registrados.

<!--en:a372e4ec-->
::: {.slide title="Construindo uma Pilha Residual de 8 Blocos para Inspeção"}

<!--en:e829c7c5-->
[Pilha Residual de Xavier sem Escalonamento]{.kicker}

<!--en:eb11f34b-->
- Construímos um MLP residual de 8 blocos ($20 \to 64 \to 8\text{ blocks of width } 64 \to 10$) inicializado com pesos uniformes de Xavier e vieses nulos.

<!--en:5fa35b14-->
::: {.slide title="A Pilha Residual de 8 Blocos em Código"}

<!--en:e829c7c5-2-->
[Pilha Residual de Xavier sem Escalonamento]{.kicker}

<!--en:3a3c44c9-->
::: {.slide title="Perfilando Desvios Padrão de Ativação ao Longo da Profundidade"}

<!--en:c53f9012-->
[Diagnóstico com Hook Direto]{.kicker}

<!--en:2bbaf4b9-->
Anexar um hook direto a cada módulo de nível superior captura o perfil de crescimento das ativações em todas as 10 camadas em uma única passagem direta sobre 256 entradas normais padrão:

<!--en:db1b7ed0-->
- **Crescimento constante entre blocos:** o desvio padrão da saída começa em $\approx 0.7$ após a camada de entrada $20 \to 64$ e sobe continuamente até $\approx 3.2\text{--}4.5$ após o oitavo bloco residual.

<!--en:02967725-->
- **Zero edições no modelo:** capturar saídas intermediárias a partir de fora registra de forma limpa a escala de saída de cada bloco sem modificar as definições das camadas.

<!--en:6f6cf73d-->
::: {.slide title="Por Que Blocos Residuais de Xavier Crescem por √1.5 ≈ 1.22 por Bloco"}

<!--en:3d6d2933-->
[Verificação Analítica das Medições com Hooks]{.kicker}

<!--en:cdfc798c-->
- **Por que o corpo contribui com $\frac{1}{2}\text{Var}[\mathbf{x}_k]$:** a primeira camada de Xavier $64 \to 64$ preserva a variância ($1\times$), a ReLU reduz pela metade o quadrado médio ($\frac{1}{2}\times$) e a segunda camada de Xavier preserva essa metade ($\frac{1}{2}\times$).

<!--en:8f638193-->
- **Concordância exata com os hooks:** partindo de $\approx 0.69$, multiplicar por $\sqrt{1.5} \approx 1.225$ ao longo de 8 blocos prevê $0.69 \times 1.5^4 \approx 3.5$.

<!--en:37f9a4f5-->
::: {.slide title="Duas Regras de Ouro para Hooks sem Vazamento de Memória" only="pytorch,mxnet"}

<!--en:895e3c36-->
[Evitando Vazamentos de Memória no Autograd]{.kicker}

<!--en:7b218dd3-->
1. **Sempre chame `.detach()` nos tensores armazenados (ou extraia escalares via `.item()`):** anexar diretamente um tensor de ativação ativo `output` a uma lista do Python retém todo o grafo de computação reversa na memória da GPU entre os passos.

<!--en:1bc33552-->
2. **Sempre remova os identificadores de hooks ao terminar (`h.remove()` / `h.detach()`):** cancele o registro das funções de retorno dentro de um bloco `finally` para que elas não persistam em futuras passagens diretas.

<!--en:050aae61-->
::: {.slide title="Localizando a Primeira Camada com NaN em Uma Passagem Direta"}

<!--en:fc2b1478-->
[Armadilhas Automatizadas para NaN]{.kicker}

<!--en:79a88a35-->
Como hooks diretos disparam exatamente na ordem de execução, anexar uma verificação de finitude (`isfinite(output).all()`) a cada camada folha interrompe imediatamente a execução e nomeia a primeira camada que emite `inf` ou `NaN`:

<!--en:b284d278-->
::: {.slide title="Monitorando Normas de Gradientes Reversos ao Longo da Profundidade"}

<!--en:a287f550-->
[Hooks Reversos e Fluxo de Gradientes]{.kicker}

<!--en:1cf206ab-->
Inspecionar as normas dos gradientes na saída de cada bloco residual durante a retropropagação revela a imagem espelhada exata do crescimento direto das ativações:

<!--en:5e0d0375-->
- **Amplificação reversa ($\times 1.2\text{--}1.4$ por bloco):** como a passagem reversa de cada bloco residual soma o jacobiano do ramo de volta à conexão de atalho, as normas dos gradientes de saída crescem $5\text{--}6\times$ à medida que viajam de trás para frente do bloco 8 até o bloco 1.

<!--en:0ee8c46f-->
::: {.slide title="Teste de Conceitos: Determinismo, Crescimento de Variância e Hooks"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:50a73e0a-->
Teste suas habilidades diagnósticas nestas três questões:

<!--en:1daec1f8-->
1. Um script de treinamento define a semente do PRNG do framework como `0` no topo. Dentro do método `__getitem__` do conjunto de dados, ele soma ruído gaussiano usando `self.rng = np.random.default_rng()` criado em seu `__init__`. Duas execuções em processo único coincidirão? O que acontece com 4 trabalhadores do carregador de dados sob `fork`?

<!--en:bcceb214-->
2. Na pilha residual inicializada com Xavier, o desvio padrão das ativações cresce por $\sqrt{1.5} \approx 1.225$ por bloco. Após quantos blocos $k$ o desvio padrão das ativações excede $100\times$ seu valor pós-entrada?

<!--en:86d9f588-->
3. O que acontece com a memória da GPU durante o treinamento se um hook direto executar `history.append(output)` em cada passo sem chamar `.detach()`?

<!--en:557b98b6-->
**Respostas:**

<!--en:9de27530-->
1. **Execuções em processo único diferem** porque `np.random.default_rng()` extrai nova entropia do sistema operacional ignorando a semente do framework. **Com 4 trabalhadores via fork, todos os 4 herdam clones idênticos** de `self.rng` e aplicam ruído idêntico.

<!--en:b49f938b-->
2. **$1.5^{k/2} \ge 100 \implies k \ge \frac{2 \ln 100}{\ln 1.5} \approx 22.7$ (23 blocos).**

<!--en:ac6ecb24-->
3. **Falha por falta de memória (OOM):** cada `output` mantém todo o seu grafo do autograd e as ativações intermediárias vivos em `history` indefinidamente.

<!--en:777330a2-->
::: {.slide title="Resumo: Reprodutibilidade, Depuração e Inspeção"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:27af68a7-->
- **Sementes de PRNG e estatísticas:** defina sementes para o framework, o NumPy, `random` do Python e os trabalhadores do carregador de dados; relate média $\pm$ desvio padrão ao longo de $N \ge 5$ sementes.

<!--en:84835d37-->
- **Determinismo bit a bit:** ative kernels determinísticos de GPU para substituir adições atômicas paralelas não associativas por reduções de ordem fixa durante a bisseção de bugs.

<!--en:3ea0da55-->
- **Hooks de execução:** capture ativações diretas e gradientes reversos de fora do modelo (desanexando tensores armazenados e removendo identificadores ao terminar) para perfilar escalas e capturar a primeira camada com `NaN`.
