<!--en:cf0ae197-->
# Notebooks

<!--en:4b265849-->
Cada seção que você leu até aqui colocou o código ao lado do texto explicativo, com a saída de cada célula de código impressa logo abaixo dela. Durante a leitura, talvez você tenha querido alterar uma dessas células: testar uma taxa de aprendizado menor, uma camada mais larga ou metade dos dados de treinamento e ver o que acontece. O livro foi escrito para isso. Cada seção é um notebook Jupyter, um único documento que reúne texto, matemática, código e resultados, e que você pode editar e executar uma célula por vez.

<!--en:222e5070-->
Executar células uma por vez levanta uma questão que um script nunca levanta: qual código produziu o resultado na tela? Um notebook lembra tudo o que você executou, na ordem em que executou, e essa ordem não precisa coincidir com a página. Assim, um notebook pode exibir um resultado que ninguém, nem mesmo seu autor, consegue reproduzir após uma reinicialização. A solução é reiniciar o notebook e executá-lo desde o início antes de confiar em um resultado ou compartilhá-lo.

<!--en:67c5ee3e-->
A seguir, explicamos onde um notebook mantém seu estado e como verificá-lo, configuramos os notebooks do livro em sua própria máquina e trabalhamos com eles a partir de um editor e em uma GPU remota. Se preferir não instalar nada, a :numref:`sec_hosted_notebooks` executa os mesmos notebooks gratuitamente no Colab ou no Kaggle. Se você precisar de mais hardware do que seu laptop oferece, consulte a :numref:`sec_cloud_instances`.

<!--en:223df25a-->
## O Modelo de Execução de Notebooks

<!--en:ca31af2b-->
Um script Python comum reexecuta tudo desde o início a cada vez; por isso, uma etapa lenta, como carregar e pré-processar um conjunto de dados, repete-se em todo experimento. Um notebook mantém um processo Python ativo (o *kernel*) entre as execuções: carregue os dados uma única vez e itere sobre o modelo quantas vezes quiser enquanto os dados permanecem na memória. Gráficos integrados e explicações intercaladas tornam esse modelo de execução útil tanto para o ensino quanto para a pesquisa.

<!--en:9b8fb374-->
Essa mesma memória também sobrevive ao código que a preencheu: uma variável conserva seu valor depois que você edita ou exclui a célula que a atribuiu. Precisamos, portanto, saber onde esse *estado* reside e quanto tempo ele dura.

<!--en:753d0092-->
### O Documento e o Kernel

<!--en:8389c217-->
Um notebook tem duas partes. O *documento* armazena as células e as saídas salvas: é o que você lê, compartilha e registra no controle de versão. O *kernel* mantém o estado ativo: módulos importados, variáveis, geradores de números aleatórios, arquivos abertos, programas compilados e memória do acelerador. O documento ordena as células de cima para baixo; o kernel só conhece a ordem em que você as *executou*. Confundir essas duas ordens causa muitos erros em notebooks.

<!--en:3fa3a42f-->
![O documento ordena as células de cima para baixo; o kernel acumula estado na ordem de execução. Reiniciar e executar tudo reproduz a ordem do documento (a única ordem que um leitor pode reproduzir) e expõe a divergência.](../img/tools-kernel-state.svg)

<!--en:33eb86c8-->
A :numref:`fig_tools_kernel_state` mostra a falha clássica. Durante uma sessão de edição, você executou primeiro uma célula de carregamento de dados, depois escreveu uma célula de definição do modelo *acima* dela, e tudo funcionou porque o kernel já mantinha `data`. Agora o documento conta uma história que nunca aconteceu. Um leitor que execute as células na ordem exibida, ou você mesmo amanhã após reiniciar, encontrará um `NameError`.

<!--en:2810c168-->
Os contadores de execução (`In [3]`, `In [1]`, …) numeram as execuções de células desde que o kernel foi iniciado; são pistas históricas, e não um grafo de dependências. O par de células a seguir demonstra um estado benigno, ordenado pelo documento: a segunda célula funciona apenas porque a primeira foi executada.

<!--en:7e12c6e4-->
Essa dependência é aceitável porque segue a ordem de leitura. Já uma célula que depende de uma atribuição *abaixo* dela, ou de uma célula que você excluiu depois, não é. Mantenha as células pequenas, separe definições de funções dos experimentos e passe os dados explicitamente em vez de modificar variáveis globais ao longo de muitas células.

<!--en:27209795-->
### Reiniciar e Executar Tudo

<!--en:2959c439-->
**Reiniciar o kernel e executar todas as células** descarta o estado acumulado do kernel e reexecuta o documento do zero, na ordem de leitura. Isso captura estados ocultos do kernel e dependências de ordem antes que um notebook seja compartilhado. Execute esse comando antes de salvar, compartilhar ou registrar um notebook no Git. O processo de construção do livro aplica o mesmo teste: ele executa cada notebook de cima para baixo em um kernel limpo, e as saídas exibidas no site vêm dessas execuções.

<!--en:7f44237f-->
## Executando o Livro Localmente

<!--en:70591487-->
### Configurando o Ambiente

<!--en:73dc16fc-->
Resultados numéricos e até mesmo APIs mudam entre versões de pacotes, por isso o livro fixa seus ambientes. O pacote compactado de notebooks de cada framework, descrito no :numref:`chap_installation`, contém os notebooks, o pacote `d2l` e arquivos de trava do `uv` para um ambiente de CPU e um de GPU. A partir do diretório extraído, crie o ambiente uma vez e inicie o JupyterLab nele:

<!--en:20a82c89-->
No Linux com uma GPU NVIDIA, sincronize `pylock.gpu.toml` em seu lugar. A opção `--no-sync` impede que o uv altere o ambiente selecionado pelo arquivo de trava. Um clone do [repositório no GitHub](https://github.com/smolix/d2l-neu) constrói seus ambientes com `make` (como configuraremos na :numref:`sec_developers_guide`).

<!--en:6ffb4182-->
O *kernel* selecionado dentro de um notebook deve pertencer ao ambiente em que os pacotes foram instalados. Um servidor Jupyter pode enxergar muitos kernels; seu próprio processo Python não determina qual deles executa seu notebook.

<!--en:ff792284-->
### Uma Verificação Rápida de Integridade

<!--en:1f8f1679-->
Antes de alterar o código, registre uma verificação compacta de identidade:

<!--en:57f1fb0a-->
Isso captura dois erros comuns de configuração em uma única célula: um kernel do ambiente errado (`sys.executable` aponta para um local inesperado) e um notebook aberto a partir de um diretório em que caminhos relativos de dados já não se resolvem. A célula abrevia o diretório inicial como `~` e imprime apenas o último componente do diretório de trabalho, para que a saída salva não revele nenhum caminho pessoal.

<!--en:ef26507e-->
## Trabalhando em um Editor

<!--en:53f4fc5a-->
### JupyterLab

<!--en:479463d2-->
O [JupyterLab](https://jupyterlab.readthedocs.io/) combina navegador de arquivos, editor de notebooks, terminais, editor de texto, suporte a depurador e uma visualização dos kernels em execução. Os pontos essenciais permanecem estáveis mesmo conforme a interface evolui:

<!--en:178326f0-->
* Execute uma célula com `Shift+Enter`; use uma aba de terminal para o `uv`, o Git e a inspeção de arquivos.

<!--en:f0cc71a4-->
* Selecione o kernel pelo nome do ambiente e, em seguida, verifique `sys.executable`.

<!--en:231e866f-->
* Interrompa um cálculo longo antes de reiniciar. Reiniciar libera o estado do Python e, normalmente, a memória do acelerador pertencente àquele processo.

<!--en:e9399101-->
* Use **Reiniciar o kernel e executar todas as células** antes de salvar um resultado para outras pessoas.

<!--en:fe509628-->
* Inspecione o painel **Running** e encerre os kernels que não estiver mais usando: fechar uma aba do navegador não encerra seu kernel, e um kernel órfão pode reter gigabytes de memória da GPU.

<!--en:6be69e8a-->
### VS Code

<!--en:b58c4d03-->
O [Visual Studio Code](https://code.visualstudio.com/docs/datascience/jupyter-notebooks) edita e executa arquivos `.ipynb` com seleção de kernel, inspetor de variáveis, depuração no nível de célula e diferenças cientes da estrutura de notebooks. Abra o diretório extraído como uma pasta, escolha o interpretador do ambiente criado acima e selecione esse interpretador como kernel do notebook.

<!--en:e23b263d-->
Quando um notebook cresce e se torna um projeto, o VS Code permite navegar por definições, executar testes, formatar código e revisar diferenças no Git. Mantenha a lógica testável em módulos `.py` e use o notebook para explicações e registros de experimentos. Este repositório também inclui uma extensão do VS Code para o fluxo de autoria do livro (alternância entre visões de frameworks, pré-visualização de slides e sincronização de edições de volta para o código-fonte), descrita na :numref:`sec_developers_guide`.

<!--en:e6bcea0e-->
### Depurando e Medindo o Tempo

<!--en:1b50ae66-->
Uma exceção encerra a célula, mas não o kernel, que preserva o rastreamento de pilha junto com todas as variáveis. Executar `%debug` na célula seguinte abre, portanto, um depurador no quadro de execução em que a exceção foi lançada. Use o depurador do notebook quando o kernel oferecer suporte a ele, ou mova uma pequena chamada com falha para um módulo e depure-a em um terminal. Evite blocos `try/except` genéricos que imprimem “failed”: eles descartam o tipo e o local da exceção necessários ao diagnóstico. Para medições rápidas, os comandos mágicos do IPython já vêm integrados:

<!--en:39fd9c98-->
Uma ressalva ao medir o tempo em aceleradores: operações na GPU são assíncronas, de modo que um cronômetro no lado da CPU pode medir apenas o despacho do trabalho, e não sua conclusão. Sincronize explicitamente (ou use os utilitários de benchmark do próprio framework), aqueça primeiro os kernels compilados e registre as formas, a precisão, o dispositivo e as versões das bibliotecas junto com o número medido.

<!--en:ae85488c-->
## Máquinas Remotas

<!--en:6d505928-->
Seu editor, o servidor de notebooks, o kernel e o acelerador não precisam estar na mesma máquina. Uma configuração comum executa o JupyterLab junto à GPU enquanto você edita a partir de um laptop.

<!--en:2e3a3795-->
![Um editor local alcança um servidor e um kernel Jupyter remotos por meio de um túnel SSH; o acelerador permanece conectado ao kernel remoto.](../img/tools-remote-layers.svg)

<!--en:1502e546-->
Associe o servidor remoto ao endereço de loopback e encaminhe-o via SSH:

<!--en:522d12fb-->
Em seguida, abra localmente o URL com token `http://127.0.0.1:8888/...`. Nunca associe um servidor Jupyter sem autenticação a todas as interfaces de rede: qualquer pessoa capaz de alcançar a porta poderá executar código em seu nome. O túnel SSH fornece criptografia e controle de acesso; o token do Jupyter continua sendo uma segunda barreira útil.

<!--en:3b6fb16e-->
O recurso Remote SSH do VS Code instala um pequeno componente no servidor para que a interface do editor rode localmente enquanto terminais, extensões, arquivos e kernels residem na máquina remota. Confirme que a barra de status exibe **SSH** antes de selecionar o ambiente Python, pois um kernel local não consegue usar a GPU remota. Em qualquer uma das configurações, trate a computação remota como descartável: registre o código no Git e copie checkpoints para armazenamento durável antes que a máquina seja reiniciada, interrompida por preempção ou excluída (veja a :numref:`sec_cloud_instances`).

<!--en:a6cf8eac-->
Antes de compartilhar ou registrar um notebook no Git, faça uma verificação final de reprodutibilidade e privacidade: reinicie e execute tudo; confira se a configuração não depende de caminhos pessoais nem de downloads não documentados; remova segredos e dados privados das saídas; mantenha as saídas que ensinam ou verificam algo e exclua registros ruidosos de progresso; e anote o ambiente e o hardware necessários para interpretar qualquer medição.

<!--en:30ac03ff-->
## Resumo

<!--en:9e9aa887-->
Os notebooks intercalam texto, código e resultados enquanto mantêm estados custosos na memória entre experimentos, recompensando a edição ativa em vez da leitura passiva. Como o documento salvo e o kernel ativo registram o estado em ordens diferentes, reiniciar o kernel e executar todas as células desde o início é a verificação essencial de que ambos concordam. Para manter as execuções locais reprodutíveis, inicie o JupyterLab dentro do ambiente sincronizado a partir dos arquivos de trava do `uv` do livro e verifique o kernel ativo por meio de `sys.executable`. O JupyterLab reúne notebooks, terminais e gerenciamento de kernels em uma única área de trabalho no navegador, enquanto o VS Code acrescenta navegação entre módulos, testes, diferenças de código e desenvolvimento remoto à medida que o projeto cresce. Ao trabalhar em um acelerador remoto, conecte-se por um túnel SSH ou pelo VS Code Remote SSH em vez de expor na rede um servidor de notebooks sem autenticação.

<!--en:2294243a-->
## Exercícios

<!--en:de57ff12-->
1. [code] **Execução fora de ordem.** Reproduza a falha da :numref:`fig_tools_kernel_state` em um novo notebook: execute uma célula que defina `data`, insira acima dela uma célula que use `data` e execute a nova célula. Reiniciar e executar tudo para então com um `NameError`.
    1. Construa um par de células cuja execução fora de ordem altere um valor em vez de lançar um erro, por exemplo uma taxa de aprendizado que uma célula mais abaixo redefine antes de você reexecutar a célula de treinamento. O que reiniciar e executar tudo informa nesse notebook? Qual das duas falhas é mais perigosa, e por quê?
    1. Um notebook salvo exibe os contadores de execução $1, 2, \ldots, n$ em suas $n$ células de código na ordem do documento. O que isso garante sobre como suas saídas foram produzidas? :citet:`Pimentel.Murta.Braganholo.ea.2019` distinguem três tipos de estado oculto: uma célula reexecutada, uma célula editada após ser executada e uma célula removida. Quais deles um notebook assim ainda pode conter? Uma reinicialização do kernel redefine o contador para $1$; leve reinicializações em consideração.
    1. Outro notebook exibe os contadores $3, 8, 9$ em suas três células de código. O que os saltos dizem sobre execuções que o documento já não mostra? Eles provam que as saídas dependem de estado oculto?
   :exlabel:`ex_interactive-development-out-of-order`

<!--en:14459144-->
1. **Limites de uma execução limpa.** Reiniciar e executar tudo reexecuta o documento em um kernel limpo, mas na mesma máquina. Considere cinco notebooks que passam nesse teste na máquina de quem os escreveu: (i) uma célula carrega `features.npy` se o arquivo existir e, caso contrário, o calcula, mas o ramo de cálculo contém um erro e `features.npy` não está no repositório; (ii) um pacote foi instalado a partir de uma célula que foi excluída depois; (iii) uma célula lê `/home/alice/data/train.csv`; (iv) uma célula lê uma variável de ambiente definida no shell que iniciou o JupyterLab; (v) um parágrafo cita uma acurácia calculada por uma célula com um gerador aleatório sem semente.
    1. Para cada notebook, descreva o que acontece quando um leitor o baixa e tenta executá-lo.
    1. Suponha agora que o notebook seja executado de cima para baixo em uma máquina limpa, em um novo ambiente construído a partir do arquivo de trava e de um clone recém-criado do repositório. Quais das cinco falhas esse teste captura? Para as falhas que restarem, indique uma verificação capaz de capturá-las.

<!--en:c9659f6a-->
1. [code] **Detector de uso antes da definição.** ● Reiniciar e executar tudo só encontra uma dependência fora de ordem ao executar o notebook. Uma verificação estática lê o documento sem executá-lo.
    1. Escreva uma função que leia um arquivo `.ipynb` e informe todo nome lido por uma célula de código que nenhuma célula anterior nem definição embutida associe, mas que uma célula posterior associe. Converta comandos mágicos como `%timeit` em Python com `IPython.core.inputtransformer2.TransformerManager` antes de analisar uma célula com `ast`. Teste a função no notebook do Exercício :exref:`ex_interactive-development-out-of-order`.
    1. O corpo de uma função roda quando a função é chamada, e não quando é definida. Construa um notebook no qual seu detector emita um alarme falso por esse motivo e outro no qual ele deixe passar uma falha real. Corrija o alarme falso.
    1. Adicione dois avisos: um nome que uma célula volte a associar depois que uma célula anterior o leu, e uma célula que leia e reatribua o mesmo nome (como `pixels = pixels / 255`). Qual falha do item :exref:`ex_interactive-development-out-of-order`a e da execução repetida in-place de células cada aviso visa detectar? Algum dos dois avisos consegue distinguir um caso inofensivo de um prejudicial?
   :exlabel:`ex_interactive-development-use-before-define`

<!--en:ca20f1a9-->
1. [code] **Processos trabalhadores.** ● O módulo `multiprocessing` do Python inicia trabalhadores por um de três métodos: `fork` copia o processo pai, `spawn` inicia cada trabalhador em um interpretador limpo e `forkserver` bifurca cada trabalhador a partir de um processo servidor que, por sua vez, foi iniciado limpo. Em qualquer método, um pool envia cada tarefa, incluindo a função a ser chamada, aos trabalhadores usando `pickle`. Carregadores de dados com processos trabalhadores apoiam-se no mesmo mecanismo.
    1. Defina `square(i)` retornando `i * i` em uma célula de notebook. Em outra célula, execute `p.map(square, range(4))` dentro de `with multiprocessing.get_context(method).Pool(2) as p:` para cada método oferecido pelo seu sistema. Se uma célula não retornar, interrompa o kernel. O que acontece em cada método e onde aparecem as mensagens de erro?
    1. Explique esse comportamento a partir do que o `pickle` armazena para uma função e do módulo em que um notebook define suas funções.
    1. O Python 3.12, usado pelos ambientes do livro, inicia trabalhadores com `fork` no Linux e com `spawn` no macOS e no Windows. O Python 3.14 mudou o padrão no Linux para `forkserver`. Reestruture o notebook para que o pool funcione em todos os métodos de inicialização.

<!--en:44bf17bf-->
1. [code] **Medição assíncrona em aceleradores.** ● Considere o produto de duas matrizes de $8192 \times 8192$ em formato de 16 bits em uma GPU: bf16 quando a GPU oferecer suporte, e fp16 nas GPUs T4 e P100 dos planos gratuitos do Colab e do Kaggle (como configuraremos na :numref:`sec_hosted_notebooks`), que não possuem unidades bf16. Use uma dessas GPUs gratuitas se sua máquina não tiver nenhuma.
    1. Calcule o tempo necessário para o produto na vazão densa informada na folha de especificações da sua GPU para esse formato ou, no caso de uma RTX 4090, na linha correspondente da :numref:`tab_gpu_specs`.
    1. Meça o tempo de uma chamada com `time.perf_counter()`, uma vez com e outra sem sincronização do dispositivo antes de parar o cronômetro. Nas duas medições, sincronize antes de iniciar o cronômetro e exclua a primeira chamada. Qual medição é consistente com (a)? Que vazão a outra medição implicaria?
    1. Meça isoladamente a primeira chamada e explique por que ela difere das chamadas seguintes.
    1. Meça o produto não sincronizado com `%timeit`, que o executa muitas vezes seguidas. Onde o resultado se situa em relação às duas medições de (b), e por quê?

<!--en:6dcd5249-->
1. **Um servidor de GPU compartilhado.** ● Vários usuários de um mesmo servidor remoto iniciam o JupyterLab com `uv run --no-sync jupyter lab --no-browser --ip 127.0.0.1 --port 8888` e conectam-se a partir de seus laptops com `ssh -N -L 8888:127.0.0.1:8888 myserver`.
    1. Quem pode conectar-se a um servidor que escuta em `127.0.0.1` dessa máquina? O que protege seu kernel dessas pessoas? Descubra onde seu servidor em execução grava o token em disco e quais usuários podem ler esse arquivo.
    1. Seu servidor ocupa a porta 8888 quando um segundo usuário executa o mesmo comando. Por padrão, o Jupyter tenta então até 50 outras portas próximas. Para onde aponta o túnel do segundo usuário e o que ele vê no navegador? Como o segundo usuário descobre em qual porta seu próprio servidor está escutando?
    1. Em seu laptop, um JupyterLab local que você já utiliza escuta na porta 8888 quando você abre o túnel. Por padrão, o `ssh` apenas emite um aviso quando não consegue associar a porta local e continua em execução. O que o navegador em `http://127.0.0.1:8888` alcança? A célula `#interactive-development-identity` imprime `~` para o diretório inicial tanto no laptop quanto no servidor. Qual verificação permite distinguir as duas máquinas?
    1. Escreva um procedimento de conexão que transforme cada colisão de (b) e (c) em um erro perceptível imediatamente.

<!--en:3fbc7f91-->
[Discussões](https://d2l.discourse.group/t/36841)

<!--en:d624b916-->
Notebooks: Desenvolvimento Interativo Local, Estado do Kernel e GPUs Remotas<br>**documento vs. kernel · estado fora de ordem · reiniciar e executar tudo · arquivos de trava do uv · depuração e medição de tempo · tunelamento SSH**

<!--en:9c6928f9-->
::: {.slide title="Por Que Notebooks Interativos Criam um Novo Modo de Falha"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:4793d92f-->
- **Por que o estado interativo é poderoso:** mantém um conjunto de dados de vários gigabytes residente na RAM ou na VRAM enquanto você itera sobre camadas do modelo e gráficos célula por célula.

<!--en:410a8926-->
- **Por que o estado persistente é arriscado:** associações de variáveis sobrevivem às células que as criaram — editar ou excluir uma célula não apaga seus efeitos colaterais da memória.

<!--en:87a3e4df-->
- **Disciplina central:** explore interativamente célula por célula, mas sempre verifique reexecutando todo o documento em um kernel limpo na ordem de leitura.

<!--en:3382e274-->
::: {.slide title="O Documento vs. o Kernel: Duas Ordens Diferentes"}

<!--en:6c9ecd4b-->
[O Modelo de Execução]{.kicker}

<!--en:8fc8b16e-->
Um notebook consiste em dois componentes distintos cujo estado pode divergir durante uma sessão de edição:

<!--en:498e7af9-->
- **O documento (`.ipynb` / `.md`):** armazena texto, células de código e saídas salvas ordenados **de cima para baixo** — é isso que você lê, compartilha e registra no Git.

<!--en:5ad32b09-->
- **O kernel (processo ativo):** mantém módulos importados, tensores, estados de PRNG, arquivos abertos e alocações na GPU ordenados pelo **histórico de execução** (`In [1]`, `In [2]`, $\dots$).

<!--en:0e3a5fcb-->
- **Erro clássico fora de ordem:** executar primeiro um carregador de dados e depois inserir uma célula de modelo *acima* dele funciona no kernel ativo (em que `data` já existe), mas falha com `NameError` em uma execução limpa de cima para baixo.

<!--en:acf17bb4-->
::: {.slide title="Estado Ordenado pelo Documento e Contadores de Execução"}

<!--en:bc9989fc-->
[Dependências de Estado]{.kicker}

<!--en:9cdea087-->
O estado compartilhado entre células é benigno quando as dependências fluem estritamente para baixo na ordem de leitura:

<!--en:92442e92-->
- **Fluxo de dados descendente:** a primeira célula define a semente de um gerador NumPy e associa `samples`; a segunda célula calcula `float(samples.mean())`.

<!--en:0bf927a5-->
- **Contadores de execução (`In [k]`):** registram o número sequencial desde a inicialização do kernel — são pistas históricas, e não um grafo de dependências.

<!--en:f0d46a29-->
- **Estrutura defensiva de células:** mantenha células enxutas, separe definições de funções puras de chamadas de experimentos com estado e passe tensores explicitamente em vez de modificar variáveis globais entre células.

<!--en:b49fb1bb-->
::: {.slide title="Três Categorias de Estado Oculto do Kernel"}

<!--en:290c9dfa-->
[Riscos de Reprodutibilidade]{.kicker}

<!--en:64d4e4e9-->
- **1. Células fora de ordem / reexecutadas:** executar uma célula inferior (`lr = 1e-4`) e reexecutar uma célula superior de treinamento causa deriva numérica silenciosa em uma reexecução limpa de cima para baixo (`lr = 1e-2`).

<!--en:c61bff30-->
- **2. Automodificação in-place:** reexecutar `pixels = pixels / 255` duas vezes reescala os dados por $1/255^2$ interativamente vs. $1/255$ em uma execução limpa.

<!--en:935ce5c2-->
- **3. Células excluídas ou editadas após a execução:** deixam variáveis defasadas na RAM (`NameError` ao reexecutar) ou código exibido que já não corresponde à saída salva.

<!--en:7845cd24-->
::: {.slide title="A Regra de Ouro: Reiniciar o Kernel e Executar Todas as Células"}

<!--en:7433f6af-->
[Verificação]{.kicker}

<!--en:7283e7dc-->
- **O que reiniciar e executar tudo captura:** encerra o processo Python, libera toda a RAM/VRAM e detecta erros `NameError` de uso antes da definição, duplas modificações in-place e edições defasadas não executadas.

<!--en:6abf2858-->
- **O que ainda escapa de uma execução limpa local:** arquivos no cache local não versionados (`features.npy`), caminhos pessoais fixos no código (`/home/alice/...`) e geradores aleatórios sem semente.

<!--en:a73dbafb-->
::: {.slide title="Ambientes Locais Determinísticos com Arquivos de Trava do uv"}

<!--en:0ddb7167-->
[Configuração Local]{.kicker}

<!--en:49d4388a-->
- **Sincronização exata de travas (`uv pip sync pylock.*.toml`):** instala dependências fixadas e remove pacotes avulsos que poderiam mascarar importações.

<!--en:7e479eef-->
- **Inicialização travada (`uv run --no-sync jupyter lab`):** inicia o JupyterLab sem resolver novamente nem alterar o `.venv` travado.

<!--en:4c286fc6-->
- **Servidor vs. kernel:** sempre verifique se o kernel selecionado no notebook aponta de fato para `.venv/bin/python`.

<!--en:03c5bcd3-->
::: {.slide title="Verificação de Identidade do Kernel e do Diretório de Trabalho"}

<!--en:90254c1f-->
[Auditoria do Ambiente]{.kicker}

<!--en:ae298ce4-->
Antes de executar experimentos ou depurar erros de importação, execute uma verificação compacta de identidade no topo do notebook:

<!--en:f54e5487-->
- **Verificando `sys.executable`:** confirma que o kernel ativo do notebook aponta de fato para o interpretador Python dentro do seu ambiente virtual travado, e não para um Python global do sistema.

<!--en:c73ad559-->
- **Verificando `os.getcwd()`:** confirma o diretório de trabalho para que caminhos relativos de conjuntos de dados (`../data`) sejam resolvidos corretamente.

<!--en:582a306c-->
- **Saída segura para a privacidade:** substituir o caminho inicial por `~` e imprimir `os.path.basename` evita vazar nomes de usuário pessoais nas saídas versionadas do notebook.

<!--en:288f3c82-->
::: {.slide title="Trabalhando com Eficiência no JupyterLab"}

<!--en:a11c5c4e-->
[Fluxo no Editor]{.kicker}

<!--en:33c1521c-->
- **Interromper (`I, I`) vs. reiniciar (`0, 0`):** interromper detém um laço travado preservando o rastreamento de pilha para inspeção; reiniciar limpa o estado do Python e libera a VRAM da GPU.

<!--en:2dbe9d9a-->
- **Cuidado com kernels de GPU órfãos:** fechar uma aba do navegador **não encerra o processo do kernel** — uma única aba esquecida de notebook pode reter 10–20 GB de VRAM indefinidamente.

<!--en:f1559be7-->
- **Auditoria no painel de execução:** encerre explicitamente kernels ociosos na barra lateral **Running Terminals and Kernels**.

<!--en:004f82f3-->
::: {.slide title="Escalando de Notebooks para Módulos no VS Code"}

<!--en:4015b11a-->
[Arquitetura de Projetos]{.kicker}

<!--en:9b035928-->
- **Separe lógica reutilizável da narrativa:** mova carregadores de dados testados, classes de modelos e funções de perda para módulos `.py`, mantendo o notebook para narrativa, gráficos e ablações.

<!--en:475c1f1e-->
- **Por que módulos `.py` corrigem `DataLoader(num_workers > 0)`:** processos trabalhadores sob `spawn` (macOS/Windows) e `forkserver` (Python 3.14+ no Linux) importam funções pelo caminho do módulo e falham em definições em `__main__` do notebook.

<!--en:839ec956-->
::: {.slide title="Depurando Pós-Falha com %debug" only="pytorch"}

<!--en:b529ef09-->
[Diagnosticando Falhas]{.kicker}

<!--en:0dac5553-->
- **Inspeção pós-falha instantânea:** quando uma célula lança uma exceção, executar `%debug` na célula seguinte abre o `ipdb` diretamente no quadro da pilha que falhou, com todos os tensores locais ainda na memória.

<!--en:72f920ad-->
- **Pontos de parada visuais:** defina pontos de parada por linha diretamente nas células do JupyterLab ou do VS Code para inspecionar passo a passo formas de tensores e valores `NaN`.

<!--en:e839f228-->
- **Evite blocos `try / except` genéricos:** capturar erros e imprimir `"failed"` destrói o quadro de pilha necessário para `%debug`.

<!--en:78003298-->
::: {.slide title="Depurando Pós-Falha com %debug" only="jax"}

<!--en:b529ef09-2-->
[Diagnosticando Falhas]{.kicker}

<!--en:0dac5553-2-->
- **Inspeção pós-falha instantânea:** quando uma célula lança uma exceção, executar `%debug` na célula seguinte abre o `ipdb` diretamente no quadro da pilha que falhou, com todos os tensores locais ainda na memória.

<!--en:72f920ad-2-->
- **Pontos de parada visuais:** defina pontos de parada por linha diretamente nas células do JupyterLab ou do VS Code para inspecionar passo a passo formas de tensores e valores `NaN`.

<!--en:e839f228-2-->
- **Evite blocos `try / except` genéricos:** capturar erros e imprimir `"failed"` destrói o quadro de pilha necessário para `%debug`.

<!--en:641a220c-->
::: {.slide title="Depurando Pós-Falha com %debug" only="tensorflow"}

<!--en:b529ef09-3-->
[Diagnosticando Falhas]{.kicker}

<!--en:0dac5553-3-->
- **Inspeção pós-falha instantânea:** quando uma célula lança uma exceção, executar `%debug` na célula seguinte abre o `ipdb` diretamente no quadro da pilha que falhou, com todos os tensores locais ainda na memória.

<!--en:72f920ad-3-->
- **Pontos de parada visuais:** defina pontos de parada por linha diretamente nas células do JupyterLab ou do VS Code para inspecionar passo a passo formas de tensores e valores `NaN`.

<!--en:e839f228-3-->
- **Evite blocos `try / except` genéricos:** capturar erros e imprimir `"failed"` destrói o quadro de pilha necessário para `%debug`.

<!--en:e613a654-->
::: {.slide title="Depurando Pós-Falha com %debug" only="mxnet"}

<!--en:b529ef09-4-->
[Diagnosticando Falhas]{.kicker}

<!--en:0dac5553-4-->
- **Inspeção pós-falha instantânea:** quando uma célula lança uma exceção, executar `%debug` na célula seguinte abre o `ipdb` diretamente no quadro da pilha que falhou, com todos os tensores locais ainda na memória.

<!--en:72f920ad-4-->
- **Pontos de parada visuais:** defina pontos de parada por linha diretamente nas células do JupyterLab ou do VS Code para inspecionar passo a passo formas de tensores e valores `NaN`.

<!--en:e839f228-4-->
- **Evite blocos `try / except` genéricos:** capturar erros e imprimir `"failed"` destrói o quadro de pilha necessário para `%debug`.

<!--en:5223c18c-->
::: {.slide title="Fazendo Microbenchmarks com %timeit e Armadilhas Assíncronas na GPU"}

<!--en:dd8ecd62-->
[Medição de Desempenho]{.kicker}

<!--en:c465e032-->
O comando mágico `%timeit` do IPython executa automaticamente aquecimentos e múltiplos laços para medir com confiabilidade operações rápidas na CPU:

<!--en:f555b751-->
- **Medição na CPU vs. acelerador:** em arrays na CPU (`values @ values`), `%timeit` mede o tempo real de conclusão aritmética.

<!--en:f821971a-->
- **A armadilha do despacho assíncrono na GPU:** lançamentos de kernels CUDA e XLA devolvem o controle ao Python *imediatamente* após enfileirar o trabalho no fluxo do dispositivo.

<!--en:37669fd2-->
- **Três regras para medir tempo na GPU:**
  1. Faça aquecimento primeiro para excluir a compilação JIT/CUDA.
  2. Sincronize explicitamente (`torch.cuda.synchronize()` ou `.block_until_ready()`) antes de parar o cronômetro.
  3. Registre formas dos tensores, dtype, nome do dispositivo e versões das bibliotecas em todo benchmark.

<!--en:db61259f-->
::: {.slide title="Desenvolvimento em GPUs Remotas entre Camadas de Processos"}

<!--en:5672dacf-->
[Arquitetura Remota]{.kicker}

<!--en:083c8937-->
A interface do seu navegador ou editor, o servidor Jupyter, o kernel Python e a GPU não precisam residir na mesma máquina física:

<!--en:e57bc481-->
- **Arquitetura desacoplada:** um laptop leve executa a interface do navegador ou o cliente do VS Code enquanto o servidor de notebooks e o kernel rodam diretamente em uma estação de trabalho remota ou VM na nuvem conectada à GPU.

<!--en:b2f65c4c-->
- **Onde o código realmente roda:** tensores e memória da GPU pertencem ao **processo remoto do kernel**. No VS Code Remote SSH, sempre verifique se a barra de status exibe **SSH** antes de selecionar o interpretador Python — um kernel local no laptop não enxerga a GPU remota.

<!--en:ae36ea61-->
::: {.slide title="Acesso Remoto Seguro via Encaminhamento de Portas SSH"}

<!--en:8effa457-->
[Segurança de Rede e Multiusuário]{.kicker}

<!--en:c90594e2-->
- **Nunca associe `--ip 0.0.0.0`:** qualquer pessoa que alcance uma porta Jupyter exposta pode executar comandos arbitrários de shell em seu nome; sempre associe `--ip 127.0.0.1` e crie um túnel via SSH (`ssh -N -L`).

<!--en:019657af-->
- **Colisões de portas remotas e locais:** em servidores compartilhados, a porta `8888` já pode pertencer a um colega (divergência de token) ou ao servidor local do seu próprio laptop; use uma porta distinta e `-o ExitOnForwardFailure=yes`.

<!--en:4cec6655-->
::: {.slide title="Teste de Conceitos: Estado do Kernel e Medição Remota"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:21e8ffa4-->
Resolva estas três perguntas de diagnóstico:

<!--en:93c420ab-->
1. Um notebook salvo de 3 células exibe os contadores de execução `In [3]`, `In [8]`, `In [9]`. Isso prova que as saídas são irreprodutíveis, e os contadores `In [1]`, `In [2]`, `In [3]` garantiriam a reprodutibilidade?

<!--en:6b470755-->
2. Você mede o tempo de uma multiplicação de matrizes BF16 de $8192 \times 8192$ em uma RTX 4090 com `time.perf_counter()` sem sincronização do dispositivo e observa $25\,\mu\text{s}$. Por que isso é fisicamente impossível?

<!--en:16e703aa-->
3. Antes de registrar um notebook finalizado no Git, quais cinco verificações devem constar na sua lista pré-compartilhamento?

<!--en:557b98b6-->
**Respostas:**

<!--en:01374477-->
1. Saltos (`3, 8, 9`) mostram que células foram reexecutadas ou excluídas, o que *alerta* para possível estado oculto, mas não prova que as saídas estejam erradas; inversamente, `1, 2, 3` **ainda não garante reprodutibilidade** se uma célula tiver sido editada *depois* de executada. Somente um **Reiniciar e executar tudo** limpo verifica a concordância.

<!--en:1941631b-->
2. Uma multiplicação matricial de $8192^3$ exige $2 \times 8192^3 \approx 1.1 \times 10^{12}\text{ FLOPs}$. Em $25\,\mu\text{s}$, isso implicaria $44{,}000\text{ TFLOP/s}$ ($\sim 270\times$ o pico em bf16 de $165\text{ TFLOP/s}$ da 4090) — você mediu a **sobrecarga de lançamento do kernel CUDA na CPU**, e não a execução na GPU.

<!--en:fffd59b0-->
3. (i) Reiniciar e executar tudo; (ii) ausência de caminhos pessoais/downloads não registrados; (iii) remoção de segredos/tokens das saídas; (iv) limpeza de registros ruidosos de progresso; (v) registro das especificações de ambiente e hardware.

<!--en:da08c547-->
::: {.slide title="Resumo: Desenvolvimento Interativo Reprodutível"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:ef880b34-->
- **Reprodutibilidade e ambiente:** sempre execute **Reiniciar o kernel e executar todas as células**, trave as dependências com `uv pip sync` e verifique `sys.executable` na célula 1.

<!--en:62e2bb23-->
- **Disciplina de recursos e tempo:** encerre kernels de GPU órfãos no painel **Running** do JupyterLab e sincronize os fluxos da GPU antes de parar cronômetros de benchmark.

<!--en:f90b0e06-->
- **Segurança remota:** associe o Jupyter a `127.0.0.1` e crie um túnel via SSH com `ExitOnForwardFailure=yes` ou use o VS Code Remote SSH.
