<!--en:986eb32f-->
# Módulos e Construção de Modelos

<!--en:7d9b893f-->
O perceptron multicamadas na :numref:`sec_mlp-implementation` tinha apenas quatro arrays de parâmetros, pequeno o suficiente para ser gerenciado manualmente. Arquiteturas do mundo real são muito mais intrincadas. Uma rede residual moderna para visão computacional empilha dezenas ou centenas de camadas, e um modelo de linguagem como o Llama 3 8B :cite:`Grattafiori.Dubey.Jauhri.ea.2024`, com 8 bilhões de parâmetros distribuídos por 32 blocos transformer idênticos, espalha seus pesos por 291 arrays distintos. Cada um desses arrays precisa chegar ao otimizador, ser gravado em checkpoints e ser movido para a GPU. Pior ainda, omitir um array não gera nenhum erro de sintaxe: ele simplesmente permanece sem treinar ou sem ser salvo, em silêncio.

<!--en:bf206375-->
Os frameworks de aprendizado profundo resolvem esse problema de contabilidade com uma única abstração recursiva: o *módulo*. Um módulo pode representar uma camada individual, um grupo de camadas ou um modelo inteiro. Ele possui parâmetros, possui módulos filhos e define um cálculo direto que mapeia entradas em saídas. Como módulos se aninham dentro de outros módulos, qualquer arquitetura forma uma árvore de módulos (:numref:`fig_blocks`). Todo framework descobre todos os parâmetros percorrendo essa árvore, desde que cada filho esteja devidamente *registrado* em seu pai.

<!--en:7d26260e-->
Esta seção é prática, e leitores que já construíram módulos personalizados podem passar rapidamente pelo básico. Não pule, porém, como o registro funciona e como ele falha silenciosamente, pois esse bug é notoriamente fácil de cometer. Mostramos também como escrever cálculos diretos personalizados (como conexões residuais), como a inicialização preguiçosa infere formas sob demanda e como separar hiperparâmetros arquiteturais em um objeto compacto de configuração. As seções seguintes reutilizam o mesmo percurso na árvore para contar parâmetros (:numref:`sec_parameters`), inicializar pesos (:numref:`sec_init_param`), salvar checkpoints (:numref:`sec_read_write`) e posicionar modelos em GPUs (:numref:`sec_use_gpu`).

<!--en:3e7fa56c-->
![A árvore de módulos do MLP residual que construímos ao final desta seção. Cada aresta traz o nome sob o qual o pai registrou o filho, e o caminho de nomes da raiz até um parâmetro é o nome desse parâmetro, aqui `1.body.0.weight`. Os blocos de 2 a 4 repetem o bloco 1.](../img/bg-module-names.svg)

<!--en:cda27237-->
## A Abstração de Módulo

<!--en:672f0b89-->
### Contêineres Sequenciais e o Registro

<!--en:66d0b2e9-->
Todo modelo que escrevemos desde a :numref:`sec_oo-design` foi um módulo: `d2l.Module` herda da classe base de módulo de cada framework. A maneira mais rápida de montar um pipeline de camadas é um *contêiner sequencial*, que encadeia seus filhos um após o outro. Abaixo, construímos um MLP com uma camada oculta de 256 unidades ReLU e 10 saídas, reproduzindo a :numref:`sec_mlp-implementation`, e passamos por ele um minilote de dois exemplos com 20 atributos cada.

<!--en:47fb3413-->
No Gluon, a classe base é `nn.Block`, `nn.Sequential` adiciona camadas via `add` e `initialize()` prepara os parâmetros antes da primeira chamada (:numref:`sec_lazy_init`).

<!--en:ebd9ce5d-->
No PyTorch, a classe base é `nn.Module` e `nn.Sequential` encadeia as camadas passadas como argumentos.

<!--en:9a79a46c-->
No Keras, a classe base é `tf.keras.layers.Layer` (com métodos de treinamento em `tf.keras.Model`) e `tf.keras.Sequential` encadeia uma lista de camadas.

<!--en:4b13f34e-->
No Flax NNX, a classe base é `nnx.Module`, `nnx.Sequential` encadeia seus argumentos e as camadas alocam parâmetros na construção usando `rngs`.

<!--en:52e05fa0-->
Nos bastidores, o contêiner armazena seus filhos em um *registro* ordenado que mapeia nomes a módulos filhos, e sua passagem direta itera por essa tabela na ordem de inserção.

<!--en:a044a938-->
Imprimir o bloco exibe seus filhos indexados por inteiro (`0`, `1`).

<!--en:57c6bea6-->
`named_children` produz pares `(name, module)` (`'0'`, `'1'`, `'2'`).

<!--en:7b983492-->
O Keras armazena os filhos em `net.layers` com nomes gerados automaticamente.

<!--en:9cca1e43-->
`nnx.state(net, nnx.Param)` lista todos os parâmetros pelo seu caminho através de `layers`.

<!--en:f5a977e9-->
Todo percurso na árvore do modelo começa nesse registro. Reunir parâmetros para o otimizador, serializar pesos em disco e mover tensores para uma GPU percorrem recursivamente os filhos registrados até alcançar cada parâmetro-folha. Para todas essas operações, uma camada não registrada simplesmente não existe.

<!--en:ada682c2-->
### Subclasses da Classe de Módulo

<!--en:89e15731-->
Um contêiner sequencial lida muito bem com cadeias lineares, mas muitas arquiteturas ramificam-se, fundem caminhos ou reutilizam componentes. Para qualquer estrutura além de uma cadeia reta, criamos uma subclasse do módulo base do framework e implementamos dois métodos: um construtor que cria os módulos filhos e um método de passagem direta que especifica como os dados fluem por eles.

<!--en:46046445-->
No Gluon, o método de passagem direta é `forward`.

<!--en:967a99bc-->
No PyTorch, o método de passagem direta é `forward`.

<!--en:f2c88f80-->
No Keras, o método de passagem direta é `call`.

<!--en:6c62ddea-->
No Flax NNX, o método de passagem direta é `__call__`.

<!--en:0feda807-->
Aqui está o mesmo MLP mais uma vez:

<!--en:1edf8555-->
Instanciar `MLP` e invocar `net(X)` despacha a execução para nosso método personalizado de passagem direta e mapeia o lote de entrada `X` de $2 \times 20$ em um tensor de saída de forma `(2, 10)`:

<!--en:c1205484-->
No MXNet, `net.initialize()` cria os parâmetros primeiro.

<!--en:e0cdcdc2-->
No JAX, o construtor recebe um `nnx.Rngs` explícito.

<!--en:ca0193bc-->
Dois mecanismos fazem o trabalho pesado nos bastidores. Primeiro, atribuir `self.hidden = ...` não é um simples armazenamento de atributo do Python: o módulo base intercepta a atribuição via `__setattr__`, percebe que o valor é um módulo e o registra sob o nome do atributo (`hidden` e `out`). Esse registro automático é tudo o que basta para que os parâmetros de ambas as camadas cheguem ao otimizador. Segundo, nunca precisamos escrever um método reverso: a diferenciação automática (:numref:`sec_autograd`) calcula os gradientes diretamente a partir das operações executadas durante a passagem direta.

<!--en:1f2852f2-->
Sempre invoque um módulo como `net(X)`.

<!--en:f865e868-->
Chamar `forward` diretamente pula os hooks executados por `__call__` (:numref:`sec_repro`).

<!--en:4e77c132-->
Chamar `call` diretamente pula `__call__`, que constrói variáveis adiadas na primeira chamada (:numref:`sec_lazy_init`).

<!--en:0f3eecde-->
## Contêineres de Módulos

<!--en:4bc16e58-->
### Escrevendo um Contêiner

<!--en:262ec370-->
Um contêiner sequencial tem apenas duas responsabilidades: registrar cada módulo filho à medida que é adicionado e passar a entrada por eles em ordem. Implementar nós mesmos uma versão mínima esclarece exatamente como o registro funciona — e onde pode dar errado.

<!--en:de02ee59-->
`register_child` adiciona um bloco ao registro (que armazena referências fracas, de modo que `self._layers` mantém os blocos vivos).

<!--en:582c835a-->
`add_module` registra cada filho pelo índice em formato de string, e `children()` itera sobre o registro na ordem de inserção.

<!--en:e82d118f-->
O `__setattr__` do Keras inspeciona automaticamente listas, tuplas e dicionários do Python, rastreando todas as camadas em `self.modules`.

<!--en:f4c97958-->
`nnx.List` encapsula uma sequência de módulos como um contêiner rastreado no grafo sob `modules`.

<!--en:09aff31d-->
Nosso `MySequential` personalizado comporta-se exatamente como o contêiner nativo:

<!--en:daa9bfc9-->
### Camadas em uma Lista Comum

<!--en:324701e9-->
O que acontece se armazenarmos camadas em uma `list` comum do Python, como faria naturalmente qualquer pessoa não familiarizada com o registro de módulos? A passagem direta ainda consegue iterar sobre a lista, mas uma `list` comum não é um módulo. Será que o framework ainda descobre as camadas dentro dela?

<!--en:47823bc2-->
O bloco abaixo guarda suas camadas em uma lista comum. `net.initialize()` percorre o registro e não consegue alcançá-las; por isso, inicializamos cada camada manualmente apenas para conseguir executar uma passagem direta:

<!--en:472bc7a3-->
No Keras, uma lista comum é a forma habitual de guardar uma pilha de camadas, porque a varredura de atributos inspeciona o interior de listas:

<!--en:6b853614-->
A passagem direta funciona, mas `collect_params()` fica vazio. Embora um dicionário de parâmetros completamente vazio faça `Trainer` falhar imediatamente, um modelo *parcialmente* registrado (em que as camadas externas são atributos e as camadas internas ficam em uma lista comum) falha silenciosamente durante o treinamento. Executamos um passo de SGD em um modelo assim e verificamos quais pesos se alteram:

<!--en:07dcffb0-->
A passagem direta funciona, mas `net.parameters()` fica vazio porque `__setattr__` trata uma `list` comum do Python como um atributo ordinário em vez de um contêiner de módulos. Pior do que um modelo completamente vazio (que `torch.optim.SGD` rejeita) é um modelo *parcialmente* registrado cujas camadas externas são atributos e cujas camadas internas estão em uma lista comum. Executamos um passo de SGD e verificamos quais pesos se alteram:

<!--en:67d15464-->
Como o Keras inspeciona listas do Python atribuídas a atributos, todos os 7946 parâmetros ($20 \cdot 256 + 256 + 256 \cdot 10 + 10$) são rastreados automaticamente. Em vez disso, o bug estrutural que o Keras proíbe é anexar uma nova camada *depois* que o modelo já foi construído:

<!--en:f5bd1f24-->
O NNX lança imediatamente um `ValueError` na construção quando uma lista comum do Python contém módulos, indicando `nnx.List` como a correção para que um modelo parcialmente registrado jamais possa ser construído silenciosamente:

<!--en:1e4fd6f0-->
Para observar quais camadas realmente mudam durante o treinamento, salvamos uma cópia das quatro matrizes de pesos de `PartlyRegisteredMLP` em `before`, executamos uma única passagem reversa em `net(X).sum()` seguida de um passo de SGD e comparamos os pesos de cada camada com `before`:

<!--en:73876837-->
Apenas os pesos externos foram atualizados. A retropropagação fluiu por `self.blocks` até alcançar `self.first`, mas `Trainer` nunca recebeu os parâmetros da lista (embora `collect_params()` imprima um aviso). Registrar cada filho via `register_child` corrige o problema:

<!--en:eda9f2e5-->
Apenas os pesos externos foram atualizados, sem um único aviso ou erro. A retropropagação fluiu por `self.blocks` até alcançar `self.first`, mas o otimizador jamais viu as camadas intermediárias. Encapsular a lista em `nn.ModuleList` (ou `nn.ModuleDict` para dicionários) registra cada filho corretamente:

<!--en:548bb7e4-->
Todos os 7946 parâmetros estão agora registrados. No Gluon, registre filhos por atribuição de atributo, `nn.Sequential` ou `register_child`.

<!--en:75ce9400-->
Todos os 7946 parâmetros estão agora registrados. Use `nn.Sequential` para cadeias retas e `nn.ModuleList` ou `nn.ModuleDict` sempre que seu método `forward` iterar ou indexar manualmente sobre os filhos.

<!--en:39321cce-->
O Keras exige que todas as camadas sejam anexadas em `__init__` ou `build`; qualquer camada alcançável a partir de um atributo (inclusive dentro de listas ou dicionários) é rastreada automaticamente.

<!--en:864a3f69-->
Com `nnx.List` (ou `nnx.Dict` para mapeamentos), todos os 7946 parâmetros são registrados de forma limpa.

<!--en:d9a91000-->
## Computação Direta

<!--en:5922c9a1-->
Como o método de passagem direta de um módulo é apenas código Python, ele pode invocar operações arbitrárias de tensores, laços, condicionais e caminhos de atalho (skip paths). Usamos essa flexibilidade para implementar uma conexão residual e, em seguida, vemos quais restrições surgem quando um framework compila o passo de treinamento.

<!--en:eac9140e-->
### Conexões Residuais

<!--en:2a0a81d5-->
A arquitetura amplamente usada mais simples que não forma uma cadeia linear é uma *conexão residual*, que soma a entrada de um bloco diretamente à sua saída :cite:`He.Zhang.Ren.ea.2016*1`. Escrevendo $f$ para o *corpo* do bloco (aqui, duas camadas totalmente conectadas com uma ReLU entre elas), o bloco calcula

<!--en:6e87a024-->
Sempre que $f(\mathbf{x}) = \mathbf{0}$, o bloco se reduz ao mapeamento identidade, permitindo que os sinais passem de forma limpa por pilhas profundas enquanto cada bloco aprende apenas um refinamento $f(\mathbf{x})$ em vez de reconstruir a representação do zero. As arquiteturas ResNet da :numref:`sec_resnet` baseiam-se nesse padrão. Nenhum framework precisa de uma camada embutida especial para conexões residuais: em um módulo personalizado, trata-se simplesmente de uma linha, `X + self.body(X)`:

<!--en:60de603c-->
![Um bloco residual. A entrada se divide entre o corpo, Linear, ReLU, Linear, e um caminho identidade, e os dois se reúnem por adição.](../img/bg-residual-block.svg)

<!--en:3c8ec42d-->
A :numref:`fig_bg_residual-block` ilustra as conexões. Somar $\mathbf{x}$ e $f(\mathbf{x})$ exige que suas formas coincidam, de modo que um bloco residual recebe uma única largura oculta `num_hiddens`.

<!--en:5a3453b6-->
O Keras infere as larguras de entrada quando a camada é construída, de modo que a restrição recai sobre quem chama: uma entrada com um número de colunas diferente de `num_hiddens` faz a adição falhar.

<!--en:b3997517-->
Um método de passagem direta também pode depender de valores que não são nem entradas nem parâmetros treináveis. Uma constante escalar pode existir como um atributo comum do Python, ao passo que um tensor rastreado a partir dos dados (como estatísticas móveis de entrada) deve ser salvo em checkpoints e movido entre dispositivos junto com o modelo sem ser atualizado pelo otimizador. Abordamos como registrar esses *buffers* não treináveis na :numref:`subsec_params_buffers`.

<!--en:df0d8080-->
### Execução Ansiosa e Compilada

<!--en:f4971e04-->
Até agora, nossas passagens diretas foram executadas como Python comum, rodando uma operação por vez. Para eliminar a sobrecarga do Python e fundir operações, porém, os frameworks podem rastrear uma computação uma única vez e reproduzir o grafo compilado em chamadas futuras. Esse ganho de velocidade traz uma contrapartida: a execução compilada restringe o fluxo de controle em Python dependente de dados dentro da passagem direta.

<!--en:0f653f04-->
Tanto `Block` do Gluon quanto `nn.Module` do PyTorch são executados de forma *ansiosa* por padrão, rodando o código Python instrução por instrução, de modo que o fluxo de controle dependente de dados funciona exatamente como no NumPy (abordamos a compilação de grafos no :numref:`chap_performance`).

<!--en:fecd9d53-->
Chamadas diretas são executadas ansiosamente, mas `d2l.Trainer` compila os passos de treinamento com `tf.function` rastreando `call` uma única vez sobre tensores simbólicos sem valores concretos. Como o Keras não aplica o AutoGraph dentro de `Layer.call`, um laço `while` do Python condicionado a valores de tensores falha durante o rastreamento:

<!--en:dd8fde7b-->
Chamadas diretas são executadas ansiosamente, mas `d2l.Trainer` compila os passos de treinamento com `nnx.jit` rastreando `__call__` uma única vez sobre *rastreadores* abstratos que carregam formas e dtypes, mas nenhum valor. Desviar condicionalmente sobre um rastreador em um laço `while` do Python gera um erro:

<!--en:0c994920-->
A execução ansiosa roda o laço dependente de dados, enquanto o rastreamento rejeita converter um tensor simbólico ou rastreador em `bool` do Python (exigindo `tf.while_loop` ou `jax.lax.while_loop`). Laços sobre a estrutura estática do modelo, como iterar sobre `self.modules`, desenrolam-se de forma limpa no momento do rastreamento.

<!--en:83ca1c82-->
## Inicialização Preguiçosa

<!--en:e4682de1-->
### Formas a Partir dos Dados

<!--en:042109af-->
Muitas bibliotecas de camadas permitem que uma camada especifique apenas sua dimensão de saída na construção e infira sua largura de entrada a partir do primeiro minilote.

<!--en:67665810-->
Antes da primeira passagem direta, `nn.Dense(256)` cria espaços reservados de parâmetros com dimensão de entrada desconhecida `-1`:

<!--en:17f1dee5-->
Antes da primeira passagem direta, `nn.LazyLinear(256)` mantém um objeto `UninitializedParameter` sem forma:

<!--en:d7e74594-->
Antes da primeira chamada, `Dense(256)` ainda não alocou nenhuma variável:

<!--en:0463f247-->
As camadas do NNX exigem larguras explícitas de entrada e saída e alocam seus parâmetros imediatamente em `__init__`.

<!--en:58162174-->
Passar o primeiro minilote `X` pela rede propaga as formas em cascata de camada em camada e materializa cada tensor de pesos:

<!--en:ca5ee176-->
### Inicialização após uma Execução de Teste

<!--en:c9e15c74-->
Camadas preguiçosas nos livram de propagar manualmente as dimensões de entrada de camada em camada, o que rapidamente se torna propenso a erros em modelos profundos. A contrapartida é que os parâmetros não existem até que os dados fluam pela rede: antes dessa primeira passagem, não podemos inspecionar a contagem de parâmetros nem executar inicializadores dependentes da forma, como a inicialização de Xavier (veja a :numref:`subsec_xavier`). Um modelo preguiçoso precisa, portanto, que seu inicializador seja registrado antecipadamente ou aplicado após uma *execução de teste* (uma única passagem direta em um minilote fictício cuja saída é descartada) que materializa cada forma.

<!--en:c69436d6-->
`net.initialize(init.Xavier())` registra o inicializador antecipadamente e o aplica automaticamente na primeira passagem direta.

<!--en:9ed31f31-->
`d2l.Module.apply_init` executa uma passagem direta sem rastrear gradientes para materializar as formas preguiçosas e, em seguida, aplica uma função de retorno de inicialização por toda a árvore de módulos via `self.apply`:

<!--en:bffe870b-->
As camadas do Keras recebem `kernel_initializer` na construção e o aplicam quando `build` é executado (seja na primeira chamada com dados ou via `net.build((None, 20))`).

<!--en:76883333-->
`nnx.Linear` recebe `kernel_init` e sorteia os pesos imediatamente no construtor.

<!--en:6df1d75e-->
`nn.Module.apply(fn)` chama `fn` em cada módulo da árvore, visitando os filhos antes dos pais: mais uma tarefa que consiste em percorrer a árvore. Veja a seguir `apply_init` com o inicializador uniforme de Xavier:

<!--en:bb4f3193-->
Quando devemos usar camadas preguiçosas em vez de dimensões explícitas? Para prototipagem rápida em conjuntos de dados desconhecidos, camadas preguiçosas são práticas. Para modelos em produção cujos parâmetros queremos contar, inicializar programaticamente ou instanciar a partir de um arquivo de configuração sem dados fictícios, declarar larguras explícitas de entrada e saída é mais limpo, e essa é a convenção que adotamos no restante deste capítulo.

<!--en:7c2e446f-->
## Modelos a Partir de uma Configuração

<!--en:0109468f-->
### Configurações e Construtores

<!--en:8d31b8df-->
Podemos reconstruir um modelo treinado apenas a partir de seus tensores de pesos salvos? Não inteiramente. Um modelo treinado consiste tanto em arrays numéricos quanto no código que os interpreta. Cada largura e profundidade que escrevemos anteriormente foi codificada diretamente nas chamadas de construtores; um arquivo de pesos reflete essas escolhas apenas indiretamente (as formas dos tensores revelam as larguras das camadas, mas nada nos arrays revela uma escolha sem parâmetros como ReLU vs. tanh).

<!--en:7b055e8e-->
Os hiperparâmetros arquiteturais que variam entre experimentos pertencem, portanto, a um objeto dedicado de *configuração* (config) que pode ser registrado junto com as métricas e salvo ao lado dos checkpoints, enquanto a topologia em si (o que cada bloco calcula e como os blocos se conectam) reside no código. Abaixo, uma classe de dados `dataclass` do Python captura quatro campos arquiteturais, e uma função fábrica `build` transforma qualquer configuração em uma árvore de módulos completa:

<!--en:e0efcad6-->
Uma única configuração especifica por completo uma instância da arquitetura: uma projeção de entrada de `num_inputs` para `num_hiddens`, `num_blocks` blocos residuais e uma cabeça de saída. Note que `blocks` começa como uma lista Python temporária, o que é totalmente seguro aqui porque desempacotá-la no contêiner sequencial registra cada bloco imediatamente. Como cada camada especifica tanto sua largura de entrada quanto a de saída, podemos inspecionar e contar os parâmetros de imediato sem uma execução de teste.

<!--en:53d792fa-->
O modelo resultante mapeia um minilote de vetores de dimensão 784 (como imagens achatadas do Fashion-MNIST) em 10 logits de saída:

<!--en:5efeea02-->
### Contando Parâmetros

<!--en:ed901dd6-->
Uma configuração também nos permite calcular a contagem exata de parâmetros de um modelo no papel antes de alocar qualquer memória. A projeção de entrada tem $784 \cdot 256 + 256 = 200{,}960$ parâmetros, cada bloco residual contém duas camadas densas totalizando $2 \cdot (256 \cdot 256 + 256) = 131{,}584$ parâmetros e a camada de saída adiciona $256 \cdot 10 + 10 = 2{,}570$, resultando em

<!--en:d6c17477-->
parâmetros ao todo — dominados pelos blocos residuais. Escalar o modelo agora exige alterar dois campos de configuração em vez de editar o código do modelo, e percorrer a árvore de parâmetros verifica nosso cálculo:

<!--en:00a3ae7f-->
Dobrar a largura oculta quadruplica a contagem de parâmetros dentro de cada bloco, e dobrar o número de blocos dobra esse total, de modo que a configuração maior contém mais de seis vezes mais parâmetros. Modelos de fundação do mundo real seguem exatamente o mesmo padrão: nosso modelo de linguagem de 8B é especificado por uma configuração compacta (por exemplo, 32 blocos, largura oculta de 4096) combinada com código construtor que materializa a árvore de módulos.

<!--en:f818133d-->
Tenha em mente que uma configuração armazena hiperparâmetros, não código de implementação. Restaurar um modelo a partir de um checkpoint exige todas as três partes: os pesos, a configuração e a função `build` e as definições de blocos correspondentes. Na :numref:`sec_read_write`, salvamos os pesos e a configuração juntos, enquanto o controle de versão cuida do código.

<!--en:7bc672a3-->
Até aqui, apenas localizamos e contamos parâmetros sem inspecionar o que há dentro deles. Na :numref:`sec_parameters`, abrimos os tensores que um modelo possui, contabilizamos quanta memória o treinamento consome e vemos como compartilhar ou congelar pesos.

<!--en:30ac03ff-->
## Resumo

<!--en:132156e8-->
Três ideias centrais ancoram a construção de modelos. Primeiro, toda rede neural é uma árvore de módulos, com cada parâmetro endereçado de forma única pelo seu caminho a partir da raiz. Segundo, otimizadores, checkpoints e transferências entre dispositivos operam percorrendo os filhos registrados, de modo que ocultar camadas dentro de um contêiner não registrado as exclui silenciosamente do treinamento e do salvamento. Terceiro, fatorar dimensões variáveis em uma configuração leve combinada com uma função `build` torna as arquiteturas fáceis de registrar, escalar e reproduzir. Sobre esses fundamentos, métodos de passagem direta personalizados nos dão total flexibilidade em Python (sujeita às restrições de rastreamento sob execução compilada), enquanto camadas preguiçosas oferecem conveniência para experimentos rápidos ao custo de adiar a criação das formas até uma execução de teste.

<!--en:2294243a-->
## Exercícios

<!--en:41107b3c-->
1. [code] **Módulos não registrados.** A lista comum em `PlainListMLP` mantém suas camadas fora de `collect_params()`, `initialize()` e `save_parameters`, e `collect_params()` emite um aviso sobre isso. Preveja e depois verifique o que mais duas operações fazem ao modelo.
    1. Passe um lote por uma instância nova de `PlainListMLP`, chame `net.cast('float64')`, verifique o dtype de `net.layers[0].weight.data()` e passe um lote em `float64` pelo modelo.
    1. O método `load_parameters` é o inverso de `save_parameters`: ele lê um arquivo de parâmetros salvos para dentro de um modelo. Execute uma passagem direta por uma instância de `RegisteredListMLP`, salve-a com `save_parameters` e carregue o arquivo em uma instância nova de `PlainListMLP` com `load_parameters`.
    1. Quais dessas falhas são silenciosas e quais geram um erro? Explique ambas a partir da mesma ausência de registro.

<!--en:fc6800b8-->
1. [code] **Módulos não registrados.** A lista comum em `PlainListMLP` mantém suas camadas fora de `net.parameters()`, `net.to(device)` e `net.state_dict()`. Preveja e depois verifique o que mais três operações fazem ao modelo.
    1. Chame `net.apply(init_xavier)` e verifique se o peso de `net.layers[0]` muda.
    1. Adicione `nn.Dropout(0.5)` após a camada `nn.ReLU()` na lista, chame `net.eval()` e passe a mesma entrada pelo modelo duas vezes.
    1. O método `load_state_dict` é o inverso de `state_dict`: ele copia um dicionário de tensores salvos para dentro de um modelo. Chame `net.load_state_dict(ModuleListMLP().state_dict())`.
    1. Quais dessas falhas são silenciosas e quais geram um erro? Explique todas as três a partir da mesma ausência de registro.

<!--en:895beafc-->
1. [code] **Módulos não registrados.** O Keras rastreia uma camada que o construtor atribui a um atributo, mas não uma camada `Dense` criada *dentro* de `call`. Um modelo assim roda sem reclamações. Escreva um, verifique `len(net.trainable_variables)` após chamá-lo, explique o que um otimizador treinaria e explique o que acontece com os pesos da camada entre duas chamadas.

<!--en:8d744c06-->
1. [code] **Contêineres não registrados.** O NNX rejeita uma lista Python comum que armazena módulos e indica `nnx.List` e `nnx.data` como correções.
    1. Reescreva `ListMLP` duas vezes: uma com suas duas camadas em um dicionário `nnx.Dict` indexado pelas chaves `'hidden'` e `'out'`, e outra com a lista comum encapsulada em `nnx.data`. Verifique que todos os 7946 parâmetros aparecem em `nnx.state(net, nnx.Param)` em ambas as versões.
    1. Compare os caminhos de parâmetros das duas versões com os de `ListMLP`. Um checkpoint armazena o estado como um mapeamento de caminhos para arrays. Qual das duas reescritas poderia restaurar um checkpoint salvo a partir de `ListMLP`, e por quê?

<!--en:04a352de-->
2. **Alargando um bloco residual.** `ResidualBlock` exige que suas larguras de entrada e saída coincidam. Suponha que um bloco mapeie a largura $d$ para uma largura maior $d'$, de modo que seu corpo termine em uma camada de largura $d'$ e o caminho de atalho também deva produzir largura $d'$. Dê uma maneira de construir esse caminho de atalho com parâmetros e outra sem. Para cada uma, conte os parâmetros extras e indique quais coordenadas de saída ainda recebem o caminho identidade.

<!--en:e4d31e2a-->
3. [code] **Um módulo do zero.** ● Em Python puro e NumPy, sem nenhuma classe base de framework, escreva uma classe `Parameter` que encapsule um array e uma classe mínima `Module` cujo método `__setattr__` registre cada instância atribuída de `Parameter` ou `Module`. Dê à classe `Module` um método `parameters()` que percorra recursivamente os filhos registrados. Escreva uma subclasse `Linear` de `Module` que armazene um peso e um viés, construa um MLP de duas camadas a partir de duas instâncias dela e verifique que `parameters()` retorna todos os quatro arrays. Em seguida, armazene as duas camadas em uma lista comum, verifique o que `parameters()` retorna e estenda `Module` para que a versão com lista também encontre todos os quatro arrays.

    *Adaptado de CMU 10-714, [Homework 2](https://github.com/dlsyscourse/hw2), Questão 2.*

<!--en:e7aab761-->
4. [code] **Largura de entrada preguiçosa.** Construa um contêiner `nn.Sequential` contendo `nn.Dense(256, activation='relu')` e `nn.Dense(10)`, chame `initialize()` e passe por ele um lote com 20 atributos seguido de um lote com 30 atributos. Explique o resultado a partir do que a primeira passagem direta fez em cada camada. Em seguida, descreva um modelo que aceite entradas de qualquer uma das duas larguras compartilhando todas as camadas após a primeira.

<!--en:f6963bdc-->
4. [code] **Largura de entrada preguiçosa.** Construa `net = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.LazyLinear(10))` e passe por ele um lote com 20 atributos seguido de um lote com 30 atributos. Explique o resultado a partir do que a primeira passagem direta fez em cada camada. Em seguida, descreva um modelo que aceite entradas de qualquer uma das duas larguras compartilhando todas as camadas após a primeira.

<!--en:e598fbeb-->
4. [code] **Largura de entrada preguiçosa.** Construa um contêiner `tf.keras.Sequential` contendo `tf.keras.layers.Dense(256, activation='relu')` e `tf.keras.layers.Dense(10)`, e passe por ele um lote com 20 atributos seguido de um lote com 30 atributos. Explique o resultado a partir do que a primeira passagem direta fez em cada camada. Em seguida, descreva um modelo que aceite entradas de qualquer uma das duas larguras compartilhando todas as camadas após a primeira.

<!--en:550b8fd7-->
4. [code] **Filhos compartilhados.** Reutilizar um mesmo módulo filho em vários pontos transforma a árvore de módulos da :numref:`fig_blocks` em um grafo. Construa uma pequena rede que use o mesmo filho em dois pontos. Preveja e depois verifique: o conjunto de parâmetros do filho compartilhado aparece uma ou duas vezes em `nnx.state(net, nnx.Param)`? A função `nnx.split(net)` separa um módulo em uma definição estática de grafo e seu estado, e `nnx.merge` reconstrói um módulo a partir dos dois. Após esse ciclo de ida e volta, os dois pontos continuam sendo um único objeto quando verificados com `is`?

<!--en:aa93c36f-->
[Discussões](https://d2l.discourse.group/t/36752)

<!--en:2f7264e4-->
Módulos e Construção de Modelos<br>**árvores de módulos · registro de filhos · contêineres · blocos residuais · formas preguiçosas · configurações**

<!--en:b7c373ba-->
::: {.slide title="Por Que os Modelos Precisam de uma Abstração Recursiva de Contabilidade"}

<!--en:cd4a7eba-->
[Motivação e Escala]{.kicker}

<!--en:e7fff520-->
- **Centenas de tensores de pesos distribuídos:** o Llama 3 8B empilha 32 blocos transformer com 9 arrays de parâmetros cada mais 3 arrays externos, totalizando $32 \times 9 + 3 = 291$ tensores distintos.

<!--en:71cac550-->
- **Ciclo de vida tudo-ou-nada:** cada tensor precisa ser descoberto pelo otimizador, serializado em checkpoints, inicializado e transferido para a memória da GPU.

<!--en:62645375-->
- **Risco de falha silenciosa:** omitir um array de pesos do registro de módulos não lança erro durante uma passagem direta na CPU — esses pesos simplesmente permanecem congelados na inicialização.

<!--en:4a2b54c0-->
::: {.slide title="Um Modelo É uma Árvore de Módulos Endereçada por Caminho"}

<!--en:5cb42080-->
[A Árvore de Módulos]{.kicker}

<!--en:0471553d-->
- **Módulos em todos os níveis:** cada camada, bloco composto e rede completa é um **módulo** que possui parâmetros, registra módulos filhos e define uma passagem direta.

<!--en:d311ca34-->
- **Caminhos hierárquicos:** cada aresta carrega o nome de atributo ou índice sob o qual o pai registrou o filho, de modo que cada parâmetro-folha é identificado de forma única por seu caminho a partir da raiz (por exemplo, bloco 1, camada 0, peso).

<!--en:cf1e22e5-->
::: {.slide title="Contêineres Sequenciais Encadeiam Filhos Registrados"}

<!--en:4e6489ec-->
[A Abstração de Módulo]{.kicker}

<!--en:1ea22477-->
Quando as camadas formam um pipeline linear, um contêiner sequencial registra cada filho por índice inteiro e passa as ativações por eles na ordem de inserção:

<!--en:0778c93d-->
::: {.slide title="Subclasses de Módulos Personalizados Registram Atributos"}

<!--en:20141fff-->
[Herdando do Módulo Base]{.kicker}

<!--en:0a1bc61c-->
- **Registro automático via `__setattr__`:** atribuir `self.hidden = ...` insere o filho no registro de filhos do módulo; chame sempre `net(X)` para executar hooks e construtores.

<!--en:b4337564-->
::: {.slide title="Toda Operação Global no Modelo Percorre o Registro de Módulos"}

<!--en:3ce9c1fb-->
[Por Que o Registro Importa]{.kicker}

<!--en:885a4b19-->
- **Cinco percursos recursivos na árvore:** configuração do otimizador, salvamento de checkpoints, transferência de dispositivo, inicialização e alternância de modos/hooks percorrem os filhos registrados.

<!--en:58cac2e5-->
- **Consequência de uma camada não registrada:** seus pesos nunca se atualizam, ficam de fora dos checkpoints, ficam para trás quando o modelo vai para a GPU e mantêm Dropout/BatchNorm em modo de treinamento durante a avaliação.

<!--en:7523c68d-->
::: {.slide title="Por Dentro de um Contêiner Sequencial: Registro + Laço" except="mxnet"}

<!--en:30c46ea7-->
[Construindo um Contêiner]{.kicker}

<!--en:01861dea-->
- Um contêiner sequencial apenas registra os filhos em `__init__` e itera sobre eles em `forward`:

<!--en:d7538afc-->
::: {.slide title="Por Dentro de um Contêiner Sequencial: Registro + Laço" only="mxnet"}

<!--en:30c46ea7-2-->
[Construindo um Contêiner]{.kicker}

<!--en:e0090283-->
- Um contêiner sequencial apenas registra os filhos em `add` e itera sobre eles em `forward`.

<!--en:4ad2f89a-->
::: {.slide title="Um Contêiner Sequencial em Código" only="mxnet"}

<!--en:30c46ea7-3-->
[Construindo um Contêiner]{.kicker}

<!--en:5c9d74f5-->
::: {.slide title="Armadilha: Listas Comuns do Python Escondem Camadas do PyTorch" only="pytorch"}

<!--en:2676f33c-->
[A Armadilha da Lista Comum]{.kicker}

<!--en:737ab418-->
- Armazenar camadas dentro de uma `list` comum do Python (`self.layers = [...]`) permite que `forward` rode, mas `net.parameters()` fica vazio (`0` parâmetros em vez de `7,946`):

<!--en:b4dc338f-->
::: {.slide title="Armadilha: Listas Comuns do Python Escondem Camadas do Gluon" only="mxnet"}

<!--en:2676f33c-2-->
[A Armadilha da Lista Comum]{.kicker}

<!--en:2cc63625-->
- Camadas em uma `list` comum do Python ficam ocultas de `net.initialize()` e `net.collect_params()` (`0` parâmetros, e não `7,946`):

<!--en:5f768681-->
::: {.slide title="Um Modelo Parcialmente Registrado Congela Camadas Internas em Silêncio" only="pytorch,mxnet"}

<!--en:a403ba1f-->
[O Bug Silencioso de Treinamento]{.kicker}

<!--en:85d9f12b-->
Camadas externas como atributos, camadas intermediárias em uma lista comum: o otimizador aceita o modelo silenciosamente.

<!--en:587095de-->
- **Os gradientes fluem, mas os pesos ficam congelados:** `self.first` é atualizado (`True`), mas o otimizador nunca recebeu `self.blocks`, de modo que seus pesos jamais mudam (`False, False`).

<!--en:60277e89-->
::: {.slide title="O Keras Inspeciona Listas do Python Atribuídas a Atributos" only="tensorflow"}

<!--en:b6fc425e-->
[Registro de Contêineres no Keras]{.kicker}

<!--en:b38d91c8-->
- O `__setattr__` do Keras inspeciona automaticamente listas, tuplas e dicionários do Python atribuídos a atributos do modelo, rastreando todos os $7{,}946$ parâmetros:

<!--en:4a6a0e66-->
::: {.slide title="O Flax NNX Rejeita Listas Comuns de Módulos na Construção" only="jax"}

<!--en:a68cc404-->
[Registro de Contêineres no NNX]{.kicker}

<!--en:c5a46a49-->
- O Flax NNX inspeciona os atributos durante `__init__` e lança um `ValueError` imediato se uma lista comum do Python contiver um `nnx.Module`:

<!--en:7de00c86-->
::: {.slide title="Corrigindo o Registro de Listas com Contêineres de Módulos" only="pytorch"}

<!--en:a299d511-->
[Contêineres Registrados de Coleções]{.kicker}

<!--en:f4064094-->
- Encapsule coleções dinâmicas de camadas em `nn.ModuleList` (ou `nn.ModuleDict`) para que todos os $7{,}946$ parâmetros sejam registrados na árvore de módulos:

<!--en:5c23b3b7-->
::: {.slide title="Corrigindo o Registro de Listas com register_child" only="mxnet"}

<!--en:a299d511-2-->
[Contêineres Registrados de Coleções]{.kicker}

<!--en:93884adb-->
- Registre cada bloco em uma lista do Python via `self.register_child(layer)` para que todos os $7{,}946$ parâmetros apareçam em `net.collect_params()`:

<!--en:8a043e9c-->
::: {.slide title="O Keras Proíbe Anexar Camadas Após a Construção" only="tensorflow"}

<!--en:daeb14b0-->
[Integridade Estrutural no Keras]{.kicker}

<!--en:7d1f0e4e-->
- O Keras trava a árvore de módulos assim que as variáveis são construídas — anexar uma nova camada depois lança um `ValueError` imediato:

<!--en:13947ed0-->
::: {.slide title="Corrigindo o Registro de Listas com nnx.List" only="jax"}

<!--en:a299d511-3-->
[Contêineres Registrados de Coleções]{.kicker}

<!--en:7b7d3c1c-->
- Encapsular a sequência de camadas em `nnx.List` (ou `nnx.Dict`) registra todos os módulos filhos em `nnx.state(net, nnx.Param)`:

<!--en:248c6e17-->
::: {.slide title="Passagens Diretas Personalizadas: A Conexão Residual"}

<!--en:cebd09f3-->
[Conexões Não Sequenciais]{.kicker}

<!--en:3b4028d2-->
O método de passagem direta de um módulo pode expressar ramificações e caminhos de atalho arbitrários, como um **bloco residual** que soma sua entrada diretamente a uma transformação de duas camadas $f(\mathbf{x})$:

<!--en:59ce64d9-->
- **Referência identidade:** quando $f(\mathbf{x}) = \mathbf{0}$, o bloco atua como o mapeamento identidade $\mathbf{y} = \mathbf{x}$, permitindo que pilhas profundas aprendam refinamentos incrementais.

<!--en:d90e2711-->
- **Invariante de forma:** a adição elemento a elemento exige que $\mathbf{x}$ e $f(\mathbf{x})$ compartilhem exatamente a mesma largura de atributos `num_hiddens`.

<!--en:8fe76e64-->
::: {.slide title="Implementando um Módulo ResidualBlock Reutilizável"}

<!--en:a7eba2f1-->
[A Passagem Direta É Apenas Python]{.kicker}

<!--en:bdf52681-->
Nenhuma primitiva especial do framework é necessária para uma conexão de atalho — o método de passagem direta simplesmente retorna `X + self.body(X)`:

<!--en:31234696-->
::: {.slide title="Execução Ansiosa vs. Compilada: Restrições de Rastreamento" only="tensorflow,jax"}

<!--en:fa83dc38-->
[Limites da Compilação de Grafos]{.kicker}

<!--en:38f183d1-->
- `d2l.Trainer` compila os passos de treinamento rastreando `forward` uma vez sobre tensores simbólicos:

<!--en:ee85e00e-->
::: {.slide title="Execução Ansiosa vs. Rastreamento de Grafos" only="pytorch,mxnet"}

<!--en:2c5d34c6-->
[Modos de Execução Direta]{.kicker}

<!--en:dbc205ea-->
- **Execução ansiosa (padrão):** roda linha por linha sobre valores concretos, de modo que laços `if`/`while` dependentes de dados e depuração com `print` funcionam diretamente.

<!--en:7a92b5da-->
- **Rastreamento de grafo compilado:** laços estáticos sobre módulos registrados (`for block in self.blocks:`) desenrolam-se de forma limpa, enquanto desvios dependentes de dados exigem fluxo de controle simbólico.

<!--en:bbf5b9e4-->
::: {.slide title="Camadas Preguiçosas Inferem Formas de Entrada no Primeiro Lote" except="jax"}

<!--en:b33592e8-->
[Inferência Adiada de Formas]{.kicker}

<!--en:4e787cee-->
- Camadas preguiçosas especificam apenas sua largura de saída na construção e materializam matrizes de pesos na primeira passagem direta:

<!--en:4ef4c689-->
::: {.slide title="Flax NNX Aloca Formas Explícitas na Construção" only="jax"}

<!--en:a85c5454-->
[Alocação Ansiosa de Parâmetros]{.kicker}

<!--en:5e425922-->
- Camadas do Flax NNX exigem tanto a largura de entrada quanto a de saída (`nnx.Linear(20, 256, rngs=rngs)`) e alocam pesos imediatamente em `__init__`:

<!--en:31e29cc0-->
::: {.slide title="Inicializando Modelos Preguiçosos após uma Execução de Teste" except="jax"}

<!--en:ea9b63f7-->
[Materializando Formas antes do Treinamento]{.kicker}

<!--en:cf6054be-->
- Como inicializadores com escalonamento de variância dependem de $n_{\text{in}}$ e $n_{\text{out}}$, camadas preguiçosas devem executar uma passagem direta fictícia (**execução de teste**) antes da inicialização personalizada:

<!--en:081f8eff-->
::: {.slide title="Separando Configurações de Arquitetura do Código Construtor"}

<!--en:ee5e5887-->
[Configurações com Dataclass]{.kicker}

<!--en:f23684f3-->
- Código em produção fatora os hiperparâmetros em uma classe serializável decorada com `@dataclass` combinada com uma função `build`.

<!--en:fdacb501-->
::: {.slide title="Construindo um Modelo a Partir de uma Configuração"}

<!--en:ee5e5887-2-->
[Configurações com Dataclass]{.kicker}

<!--en:6609d151-->
::: {.slide title="Contabilização Exata de Parâmetros a Partir da Configuração"}

<!--en:1ae01bc5-->
[Contagem Analítica vs. por Percurso na Árvore]{.kicker}

<!--en:53383120-->
Com larguras explícitas em `MLPConfig(num_inputs=784, num_hiddens=256, num_blocks=4, num_outputs=10)`, podemos calcular a contagem exata de parâmetros no papel e verificá-la percorrendo a árvore de módulos:

<!--en:b34552a3-->
| Componente do módulo | Fórmula da forma ($W + b$) | Contagem de parâmetros |

<!--en:3bde9471-->
| **Projeção de entrada (`0`)** | $784 \times 256 + 256$ | $200{,}960$ |

<!--en:cf8e2b33-->
| **4 blocos residuais (`1..4`)** | $4 \times 2 \times (256 \times 256 + 256)$ | $526{,}336$ |

<!--en:b25b68da-->
| **Cabeça de saída (`5`)** | $256 \times 10 + 10$ | $2{,}570$ |

<!--en:4353a49c-->
| **Rede total** | **10 camadas lineares (20 tensores de parâmetros)** | **$729{,}866$** |

<!--en:04f1ab25-->
::: {.slide title="Teste de Conceitos: Árvores de Módulos e Escalonamento de Parâmetros"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:3fc4d349-->
Resolva ambas as questões a partir da arquitetura `MLPConfig` ($d_{\text{in}}=784$, $K$ blocos residuais de largura $d$, $d_{\text{out}}=10$):

<!--en:117f79b5-->
1. Suponha que um programador armazene os 4 blocos residuais (`d = 256`) em um objeto `list` comum do Python (em um framework que não inspeciona listas) enquanto atribui as camadas de entrada e saída a `self.first` e `self.last`. Quantos parâmetros o otimizador recebe e o que acontece em uma GPU?

<!--en:87edfa2f-->
2. Por que dobrar tanto `num_hiddens` ($256 \to 512$) quanto `num_blocks` ($4 \to 8$) aumenta a contagem total de parâmetros em mais de $6\times$ ($729{,}866 \to 4{,}609{,}546$)?

<!--en:557b98b6-->
**Respostas:**

<!--en:17c6a71a-->
1. **Apenas $200{,}960 + 2{,}570 = 203{,}530$ parâmetros** chegam ao otimizador; os $526{,}336$ parâmetros dos blocos permanecem congelados. Chamar `.to(gpu)` move apenas as camadas externas, travando a primeira passagem direta por incompatibilidade de dispositivos CPU/GPU.

<!--en:c4164c9a-->
2. Os pesos de cada bloco residual escalam **quadraticamente** com a largura ($2 d^2$) e linearmente com a profundidade ($K$), multiplicando os parâmetros dos blocos por $2^2 \times 2 = 8\times$ ($526{,}336 \to 4{,}202{,}496$).

<!--en:dd3ba2d2-->
::: {.slide title="Resumo: Módulos e Construção de Modelos"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:d4235c82-->
| Conceito | Mecanismo / regra | Implicação prática de sistemas |

<!--en:218dbe90-->
| **Árvore de módulos** | Hierarquia recursiva de camadas/blocos; as folhas guardam parâmetros | Cada parâmetro é endereçado de forma única pelo seu caminho separado por pontos da raiz até a folha |

<!--en:d70f46d6-->
| **Registro** | `__setattr__` e contêineres de módulos registrados | Listas comuns não registradas ocultam camadas de otimizadores, checkpoints e GPUs |

<!--en:d32c19e2-->
| **Método `forward` personalizado** | Código arbitrário de tensores em Python (por exemplo, $\mathbf{x} + f(\mathbf{x})$); chame via `net(X)` | Passos compilados proíbem desvios condicionais sobre valores de tensores |

<!--en:f3d500f0-->
| **Camadas preguiçosas** | Inferem $n_{\text{in}}$ no primeiro minilote; inicialize após uma execução de teste | Práticas para protótipos rápidos; larguras explícitas são preferidas em produção |

<!--en:fa2f20b7-->
| **Configuração + construtor** | Hiperparâmetros serializáveis com `@dataclass` + fábrica `build(cfg)` | Reconstruir um modelo exige pesos + configuração + código construtor |
