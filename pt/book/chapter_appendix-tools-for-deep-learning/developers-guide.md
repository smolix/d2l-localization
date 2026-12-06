<!--en:5079c8f0-->
# Guia do Colaborador

<!--en:0353d411-->
A esta altura você já executou muitos notebooks deste livro e talvez tenha encontrado uma frase confusa, um subscrito trocado em uma equação ou uma célula que falha com uma versão mais recente de biblioteca. Uma correção deve aparecer em todos os lugares onde aquele texto ou código aparece: no site, no PDF, no notebook de cada framework e no slide que cita a mesma célula. Como uma correção de uma única linha chega a todos esses lugares, e como sabemos que ela não quebrou nada?

<!--en:43ed6569-->
O livro é mantido da mesma forma que um software de código aberto. Cada página vem de um único arquivo Markdown sob controle de versão, um sistema de build gera todo o resto a partir desses arquivos, e uma alteração está pronta para revisão assim que os notebooks tocados por ela são executados e o site é renderizado. Descrevemos o build, o fluxo de trabalho no Git para propor uma alteração, o uso opcional de agentes de programação e as verificações pelas quais uma alteração deve passar. As mesmas preocupações surgem em qualquer repositório de aprendizado de máquina cujos documentos precisem ser executáveis.

<!--en:17cc5f72-->
## O Build

<!--en:cce63472-->
### Uma Única Fonte, Múltiplos Artefatos

<!--en:10692b44-->
Cada seção é armazenada em um único arquivo Markdown; esta aqui é `chapter_appendix-tools-for-deep-learning/developers-guide.md`. O build gera todo o resto a partir desses arquivos-fonte:

<!--en:0f3d901b-->
Esse projeto traz três consequências práticas:

<!--en:331e41ed-->
* **Nunca edite arquivos gerados.** Uma edição em `.qmd` ou `.ipynb` é destruída pelo próximo build. Edite o arquivo-fonte `.md` e gere novamente.

<!--en:1d67e654-->
* **As abas de frameworks vivem em um único arquivo.** Um bloco de código marcado com `%%tab pytorch` aparece apenas na visão de PyTorch; um bloco Python sem marcação aparece em todos os notebooks do arquivo. O arquivo produz um notebook para cada framework presente em ao menos um bloco marcado, e um arquivo sem blocos marcados produz apenas um notebook PyTorch. Um único arquivo-fonte gera, assim, até quatro notebooks que precisam todos executar sem erros. Os capítulos das partes Fundamentos, Modelos de Imagem, Matemática para Aprendizado Profundo e Ferramentas para Aprendizado Profundo trazem os quatro frameworks; os capítulos da parte Tópicos Avançados trazem PyTorch e JAX (com o :numref:`chap_reinforcement_learning` em PyTorch), e a parte Modelos de Linguagem traz PyTorch.

<!--en:acc22337-->
* **A identidade das células é estável.** Cada bloco Python recebe um ID permanente (atribuído por `tools/add_cell_ids.py`) para que slides, saídas executadas e visões de frameworks possam referenciar uma célula mesmo após renomeações e movimentações.

<!--en:623cbf02-->
Os arquivos-fonte estão em Markdown, e não em notebooks, por causa do controle de versão. Um arquivo `.ipynb` é um JSON que mistura código, saídas, contadores de execução e metadados do editor, de modo que editar uma única palavra e reexecutar altera muitas linhas além daquela palavra; um diff em Markdown mostra apenas o texto e o código modificados. As saídas executadas ficam armazenadas separadamente e só são recapturadas quando muda o código que as produziu, o código de biblioteca que ele usa ou a versão do framework.

<!--en:b0b597d1-->
A biblioteca `d2l` que você importou ao longo de todo o livro é gerada da mesma maneira. O comando `make lib` extrai todos os blocos marcados com `#@save` para os módulos específicos de cada framework: `d2l/torch.py`, `d2l/tensorflow.py`, `d2l/jax.py` e `d2l/mxnet.py`. Uma correção feita onde uma função é ensinada alcança todos os capítulos seguintes após reconstruir a biblioteca, motivo pelo qual esses arquivos trazem um aviso para não editá-los diretamente. Os notebooks do Colab e do Kaggle da :numref:`sec_hosted_notebooks` também são gerados, em uma branch separada chamada `notebooks`, reconstruída a partir dos arquivos-fonte e jamais editada manualmente.

<!--en:0548b902-->
### Estrutura do Repositório

<!--en:6e9cc751-->
O nível raiz do repositório reúne os arquivos-fonte, os pontos de entrada do build e a documentação que os explica:

<!--en:a4a45156-->
Em um clone recém-criado, `./bootstrap.sh` instala o Git LFS, que armazena as imagens das saídas versionadas, baixa essas imagens e cria `.venv-build`, o ambiente que contém o Quarto. Depois disso, `make html` renderiza todo o site a partir das saídas versionadas em um laptop sem GPU; executar os notebooks é uma etapa separada. O Makefile exige GNU Make 4.3 ou superior, que o macOS fornece apenas como instalação adicional (`gmake` via MacPorts, por exemplo). O comando `make help` lista os alvos disponíveis, e `docs/build-system.md` os explica.

<!--en:e0cc17a7-->
## Noções Básicas de Git

<!--en:b236ea35-->
Toda alteração no livro viaja como um commit Git em uma branch da sua própria cópia do repositório. Se você já usa Git diariamente, pode avançar. Primeiro, crie essa cópia: clique em **Fork** na [página do repositório](https://github.com/smolix/d2l-neu), depois clone o seu fork e crie uma branch para a sua alteração:

<!--en:3ba5a521-->
Edite o arquivo-fonte `.md` e, em seguida, registre e publique a alteração:

<!--en:85f8e70e-->
O GitHub oferecerá abrir um *pull request*: sua branch, proposta para mesclagem, com um diff que os mantenedores podem revisar e comentar. (A [ferramenta de linha de comando `gh`](https://cli.github.com/) faz o mesmo com `gh pr create`.) Pull requests pequenos e focados são mais fáceis de revisar do que alterações espalhadas por vários capítulos.

<!--en:0c45ff19-->
## Agentes de Programação

<!--en:16e4fa6a-->
Um agente de programação é um modelo de linguagem que lê o repositório, edita arquivos e executa comandos. Ele ajuda em tarefas bem delimitadas: localizar onde uma função é definida, propagar uma alteração mecânica entre variantes de frameworks ou executar as verificações e inspecionar suas falhas. Seu uso é opcional, e suas edições exigem a mesma revisão que as de qualquer outra pessoa. Três propriedades deste repositório tornam essa ajuda prática:

<!--en:26578e40-->
* **O build é documentado.** `CLAUDE.md` e `docs/` informam a um agente como regenerar, executar e renderizar os artefatos. As mesmas instruções servem para colaboradores humanos.

<!--en:edfc3c28-->
* **A verificação é executável.** Uma edição funciona quando o notebook executa do início ao fim em todos os frameworks que possui, a auditoria das saídas versionadas passa e a página renderiza. Um agente pode conduzir o ciclo de editar, regenerar, executar e inspecionar falhas, mas o colaborador revisa tanto o diff final quanto as evidências das verificações.

<!--en:e2dcd934-->
* **As partes tediosas são mecânicas.** Manter implementações de frameworks sincronizadas, conferir se cada `:numref:` resolve corretamente e regenerar figuras são tarefas em múltiplos arquivos que um agente pode realizar e uma pessoa pode revisar.

<!--en:20b47049-->
Um pedido útil especifica a alteração e como verificá-la, por exemplo: “o gráfico de contorno da seção de momentum rotula incorretamente os eixos; corrija o arquivo-fonte e reexecute os notebooks afetados”. Na revisão, fique atento a dois modos de falha. Um agente pode editar um arquivo gerado, como fazem iniciantes, a menos que a documentação do projeto alerte contra isso (a nossa faz esse alerta). E um agente instruído a fazer uma verificação que falhou passar pode enfraquecer a verificação ou o código em vez de corrigir a causa: um notebook que volta a executar pode deixar de ensinar a coisa certa.

<!--en:c46fde9e-->
## Enviando Alterações

<!--en:c529b02d-->
As contribuições vão desde correções de uma linha até código novo, e as verificações crescem conforme o tamanho da alteração. Uma correção de uma única linha nem sequer exige um clone local: abra o arquivo-fonte no GitHub e clique no botão de edição (ícone de lápis). O GitHub oferece criar um fork do repositório e, após a edição, conduz você do commit até o pull request, tudo no navegador.

<!--en:9c99139a-->
Para alterações de código e conteúdo, clone o repositório, crie uma branch e edite o arquivo-fonte `.md`. Verifique o arquivo editado com `tools/lint_source.py`, que detecta marcadores desbalanceados de abas e slides, IDs de célula duplicados e rótulos de equação que não seriam associados; com `--corpus`, ele também confere se cada referência cruzada aponta para um rótulo existente. Em seguida, reexecute cada notebook tocado pela edição, copie suas saídas para o repositório de saídas versionadas e renderize o site:

<!--en:da142d4a-->
Se você editar código marcado com `#@save`, reconstrua a biblioteca com `make lib` antes de executar qualquer notebook. Os notebooks de outras seções que utilizam o símbolo editado também ficam defasados, e `make audit-outputs` os lista. Um laptop sem GPU não pode reexecutar notebooks que exigem GPU; `make html` emite um aviso sobre esses notebooks em vez de parar, e o pull request deve listar os notebooks que ainda precisam de execução em GPU. Textos novos seguem `docs/writing-guide.md`, e códigos novos seguem `docs/code-guide.md`.

<!--en:b2c56cd5-->
Se você preferir editar notebooks em vez de Markdown bruto, a extensão do VS Code em `.vscode-extension/` (cujo README explica como compilá-la e instalá-la) abre o notebook gerado da seção atual já com o kernel correto pré-selecionado, alterna entre as visões de cada framework, pré-visualiza os slides ao vivo e reexecuta e captura um notebook com um único comando. Ela grava as edições feitas no notebook de volta no arquivo-fonte Markdown, de modo que um arquivo gerado nunca se torna o alvo final da edição. O comando `make kernels` registra os kernels Jupyter usados pela extensão.

<!--en:41d3348a-->
Qualquer que seja o caminho escolhido, uma alteração está pronta quando executa de forma limpa a partir de um estado inicial em todos os frameworks que toca e quando o que mudou foi o arquivo-fonte, nunca um arquivo gerado.

<!--en:30ac03ff-->
## Resumo

<!--en:8828a6c8-->
Um único arquivo-fonte Markdown por seção gera o site, os PDFs, os notebooks de cada framework, os slides e o pacote `d2l`, enquanto as saídas executadas vivem separadamente sob controle de versão e os arquivos gerados jamais são editados manualmente. Manter texto e código em Markdown puro produz diffs limpos por linha no Git, permitindo revisar e manter de forma simples um livro com mais de 600 notebooks. Toda contribuição segue o mesmo ciclo: criar um fork do repositório, abrir uma branch focada, editar o arquivo-fonte `.md`, verificar com o linter, reexecutar os notebooks afetados, capturar as saídas e renderizar o site, abrindo por fim um pull request enxuto. Como as regras de build são documentadas e a verificação é executável, agentes de programação podem automatizar grande parte do trabalho mecânico entre múltiplos frameworks, enquanto colaboradores humanos revisam as alterações resultantes e assumem responsabilidade por elas.

<!--en:2294243a-->
## Exercícios

<!--en:aef59e43-->
1. **Abas de frameworks.** Um arquivo-fonte contém exatamente cinco blocos de código, nesta ordem: (1) um bloco marcado com `%%tab pytorch` que executa `import torch` e `x = torch.arange(6.0)`; (2) um bloco marcado com `%%tab jax` que executa `import jax.numpy as jnp` e `x = jnp.arange(6.0)`; (3) um bloco sem marcação `y = x * 2`; (4) um bloco marcado com `%%tab pytorch` que executa `x[0] = 10.0`; (5) um bloco sem marcação `print(y.sum(), x.sum())`.
    1. Quais notebooks o build gera a partir desse arquivo, quais blocos cada um deles contém e o que cada um imprime?
    1. Um colaborador apaga a marcação do bloco (4) para que todos os frameworks o executem. Qual notebook passa a falhar, e com qual erro? Substitua o bloco (4) por blocos marcados de modo que ambos os notebooks imprimam os mesmos valores.
    1. Você edita o bloco (3) no notebook PyTorch gerado, e a extensão do VS Code grava a edição de volta no arquivo-fonte. Quais notebooks essa edição altera, e quais deles você deve executar antes de enviá-la?
   :exlabel:`ex_developers-guide-framework-tabs`

<!--en:80709989-->
1. **Saídas defasadas.** O repositório de saídas armazena as saídas de um notebook em `outputs/<fw>/<chapter>/<stem>.json`, indexadas pelo ID da célula que as produziu. Junto com cada saída, ele guarda uma impressão digital: um hash do código daquela célula e de todas as células de código anteriores do notebook, removendo espaços ao final de cada linha. Para o notebook inteiro, também armazena a versão instalada do framework sem o sufixo de compilação local (`torch==2.11.0`, e não `torch==2.11.0+cu128`) e um hash dos blocos de biblioteca de cada símbolo `d2l.X` mencionado pelo código da seção, juntamente com os blocos que esses símbolos utilizam por sua vez. Uma saída fica defasada quando algum desses valores deixa de coincidir com o arquivo-fonte e o ambiente atuais. A auditoria `tools/audit_outputs.py`, que `make html` executa antes de renderizar o site, relata uma imagem defasada como aviso e interrompe o build diante de uma saída textual defasada, a menos que o notebook precise de mais GPUs do que o host possui.
    1. Uma seção tem dez células de código, e todas as suas variantes de framework chamam `d2l.Trainer`. Quais saídas, e em quais frameworks, ficam defasadas após cada uma das seguintes edições: (i) correção de um erro de digitação em um parágrafo; (ii) correção de um erro de digitação em um comentário da terceira célula de código, que não possui aba; (iii) remoção de espaços ao final de todas as linhas; (iv) troca de posição entre a quinta e a sexta célula de código; (v) alteração da docstring de um método de `Trainer` em uma célula `#@save` sem marcação de outra seção; (vi) atualização do PyTorch de 2.11.0 para 2.12.0; (vii) instalação do PyTorch 2.11.0 a partir da compilação de CPU para macOS em vez da compilação CUDA para Linux?
    1. Quais das marcações de defasagem em (a) sinalizam saídas que não poderiam ter mudado? Que mudança real de saída o item (vii) deixa passar? Por que as regras aceitam ambos os tipos de erro?
    1. Por que o build não declara uma saída como defasada quando uma nova execução imprime algo diferente da saída armazenada?
   :exlabel:`ex_developers-guide-stale-outputs`

<!--en:24a21b14-->
1. [code] **Definições duplicadas.** O comando `make lib` coleta os blocos `#@save` de todas as seções na ordem do livro. Quando vários blocos definem a mesma função ou método, a biblioteca mantém apenas um deles. O método `Trainer.prepare_batch` é definido na célula sem marcação `#linear-regression-scratch-training-1` da :numref:`sec_oo-design`, executada por todos os frameworks, e novamente, com suporte a dispositivos, nas variantes por framework da célula `#gpus-devices-memory-the-trainer-now-with-devices-1` da :numref:`sec_use_gpu`.
    1. Adicione uma linha de comentário ao corpo da definição sem marcação e à variante PyTorch da definição com suporte a dispositivos, execute `make lib` e procure ambos os comentários em `d2l/torch.py`. Qual comentário aparece, e qual regra isso revela?
    1. Qual definição `d2l.Trainer.prepare_batch` contém quando o notebook PyTorch da :numref:`sec_oo-design` inicia, e qual contém após a execução de sua célula `#linear-regression-scratch-training-1`?
    1. Por que o build mantém a última definição em vez da primeira?
    1. Um colaborador altera o `prepare_batch` do PyTorch com suporte a dispositivos para que ele também converta cada lote para ponto flutuante de 16 bits. Os notebooks PyTorch de quais seções podem imprimir resultados diferentes: os anteriores à :numref:`sec_use_gpu` na ordem do livro, os posteriores a ela, ou ambos?
   :exlabel:`ex_developers-guide-duplicate-definitions`

<!--en:08633609-->
1. [extended] **Defasagem por fluxo de dados.** ●● A impressão digital do Exercício :exref:`ex_developers-guide-stale-outputs` marca como defasadas todas as células a partir da primeira célula editada. Uma regra de fluxo de dados marca apenas as células que leem, diretamente ou por meio de outras células, um nome vinculado pela célula editada. O detector do Exercício :exref:`ex_interactive-development-use-before-define` da :numref:`sec_interactive_development` já extrai os nomes que cada célula vincula e lê.
    1. Gere os notebooks PyTorch com `make notebooks-pytorch` e extraia, para cada célula de código, os nomes que ela vincula e lê. Para cada edição de uma única célula, determine as células que a regra de fluxo de dados marca como defasadas e as células que precisam ser executadas para recalculá-las, o que inclui toda célula anterior da qual uma célula defasada dependa. Relate, por capítulo, a fração média de células marcadas como defasadas e a fração média que precisa ser executada sob ambas as regras.
    1. Encontre células no livro por meio das quais uma edição altera saídas posteriores sem vincular um nome que as células seguintes leiam, por exemplo através do estado de um gerador de números aleatórios. Que outros canais desse tipo os notebooks do livro utilizam?
    1. :citet:`Macke.Gong.Lee.ea.2021` registram essas dependências durante a execução do notebook em vez de lê-las estaticamente no código-fonte. Quais dos canais de (b) um rastreador em tempo de execução consegue observar, e quais permanecem invisíveis para ele?
    1. Você substituiria a regra de prefixo do build pela sua regra? Fundamente a resposta na economia obtida em (a) e nas falhas identificadas em (b).
   :exlabel:`ex_developers-guide-dataflow-staleness`

<!--en:86ef2f57-->
1. [code] **Bissecção ruidosa.** ●● O `git bisect` encontra o commit que introduziu um defeito por busca binária: ele seleciona um commit a meio caminho entre um commit sabidamente bom e um sabidamente ruim, e o teste desse commit reduz o intervalo pela metade. Um teste que treina um modelo é ruidoso. Suponha que a verificação de um notebook “acurácia de validação pelo menos 0.9” passe com probabilidade $p = 0.9$ em todo commit anterior ao primeiro commit defeituoso $k$ e com probabilidade $q = 0.3$ em $k$ e em todo commit posterior, de forma independente entre execuções. O commit 0 é sabidamente bom, o commit 64 é sabidamente ruim e $k$ é uniforme em $\{1, \ldots, 64\}$.
    1. Com uma execução por teste, qual é a probabilidade de o `git bisect` apontar $k$?
    1. Repita cada teste $m$ vezes e considere o commit bom quando o número de aprovações atingir um limiar. Encontre o menor $m$, com seu respectivo limiar, para o qual a probabilidade de apontar um commit errado seja de no máximo 5%. Quantas execuções a busca consome?
    1. O algoritmo de bissecção probabilística mantém uma distribuição a posteriori sobre a localização do defeito, testa na mediana dessa distribuição e atualiza a distribuição a posteriori pela regra de Bayes após cada execução :cite:`Frazier.Henderson.Waeber.2019`. Simule-o com uma distribuição a posteriori sobre $k$ e as verossimilhanças dadas por $p$ e $q$, até que a distribuição a posteriori concentre 0.95 em um único commit. Por que testar na mediana pode parar de progredir em um conjunto discreto de commits? Altere a escolha do commit testado para corrigir isso e compare o número médio de execuções e a taxa de erro com os de (b).
    1. Trate uma execução como um canal de $\{\text{good}, \text{bad}\}$ para $\{\text{pass}, \text{fail}\}$ e calcule sua capacidade $C = \max_{p(x)} I(X; Y)$, a maior informação mútua entre entrada e saída dentre todas as distribuições de entrada (:numref:`sec_mdl-mutual-information`). Cada execução revela no máximo $C$ bits sobre $k$, mesmo quando os testes são escolhidos de forma adaptativa. A desigualdade de Fano afirma que uma estimativa $\hat k$ calculada a partir das execuções, com probabilidade de erro $P_e = P(\hat k \neq k)$, satisfaz $H_b(P_e) + P_e \log_2 63 \geq H(k \mid \text{runs})$, em que $H_b$ é a entropia binária. Use-a para delimitar inferiormente o número médio de execuções de qualquer estratégia que aponte $k$ com probabilidade de pelo menos 0.95. Quão perto chega o método de (c)?
   :exlabel:`ex_developers-guide-noisy-bisection`

<!--en:67664e51-->
[Discussões](https://d2l.discourse.group/t/36848)

<!--en:2c42fbb5-->
Guia do Colaborador: Build Markdown de Fonte Única, Abas de Frameworks e Fluxo no Git<br>**Markdown como fonte única da verdade · abas multiframework · geração da biblioteca #@save · impressão digital de saídas · lint e auditoria · fluxo de PR no Git**

<!--en:37930bc9-->
::: {.slide title="Por Que o D2L Usa Markdown como Fonte Única da Verdade"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:b25ba9e7-->
- **Por que arquivos `.ipynb` brutos falham no Git:** o JSON aninhado mistura texto, código, PNGs em base64 e contadores de execução — corrigir 1 palavra + executar a célula modifica 500+ linhas e causa conflitos constantes de mesclagem.

<!--en:6a5825f5-->
- **Markdown de fonte única (`chapter_*/*.md`):** Markdown puro e legível produz diffs de 1 linha no Git, enquanto as saídas executadas das células ficam separadas em `outputs/<fw>/*.json`.

<!--en:8dac19b8-->
::: {.slide title="Um Arquivo-Fonte, Cinco Artefatos Gerados"}

<!--en:a0f7545a-->
[O Pipeline de Build]{.kicker}

<!--en:9b35ef98-->
- **Regra de ouro:** edite **apenas** `chapter_*/*.md` (nunca `_notebooks/`, `*.qmd`, `_slides/` ou `d2l/*.py`).

<!--en:2619982e-->
- **Geração determinística:** o build incorpora `outputs/<fw>/*.json` e gera automaticamente o site HTML, os PDFs, os notebooks `.ipynb` por framework, as apresentações de slides Reveal.js e o pacote `d2l`.

<!--en:d760e7a8-->
::: {.slide title="Abas Multiframework e Geração de Notebooks"}

<!--en:90e563c5-->
[Paridade entre Frameworks]{.kicker}

<!--en:7de9ba80-->
- **Células marcadas (`%%tab <fw>`) vs. sem marcação:** células marcadas vão apenas para os frameworks nomeados; células Python **sem marcação** são compartilhadas e executam em **todos** os notebooks de framework gerados por aquele arquivo.

<!--en:a9c32fdd-->
- **Disciplina em células compartilhadas:** editar uma célula sem marcação exige reexecutar e capturar as saídas de todos os frameworks presentes no arquivo (`pytorch` e `jax` nos capítulos de Tópicos Avançados).

<!--en:de0b50db-->
::: {.slide title="IDs Permanentes de Célula e o Pipeline da Biblioteca #@save"}

<!--en:84b00c37-->
[Identidade e Reúso de Código]{.kicker}

<!--en:ff9ba578-->
- **IDs permanentes de célula (`#sec-slug-k`):** atribuídos por `tools/add_cell_ids.py`, indexando saídas versionadas em `outputs/<fw>/` e referências em slides (`@cell-id`) mesmo após edições no texto.

<!--en:b2c2d310-->
- **Extrator da biblioteca `#@save` (`make lib`):** varre os capítulos na ordem do livro para `d2l/*.py` segundo a regra **vence a última definição** (por exemplo, na §{sec_use_gpu} o `Trainer` para GPU sobrescreve o da §{sec_oo-design}, um `Trainer` para CPU em `d2l`, enquanto a §{sec_oo-design} executa sua própria definição no notebook).

<!--en:7dc0a9c6-->
::: {.slide title="Estrutura do Repositório e Inicialização de um Clone Novo"}

<!--en:ab28e5ea-->
[Configuração do Ambiente]{.kicker}

<!--en:69c6ace7-->
- **Execução única de `./bootstrap.sh`:** baixa os gráficos armazenados no Git LFS e cria `.venv-build` com Quarto e ferramentas Python de build.

<!--en:ce36afce-->
- **Build HTML local sem GPU (`gmake html`):** combina as saídas versionadas de `outputs/<fw>/*.json` nos arquivos `.qmd` e renderiza o site interativo e os slides em segundos em qualquer laptop (exige GNU Make $\ge 4.3$).

<!--en:ff5103fb-->
::: {.slide title="Como a Impressão Digital de Saídas Detecta Notebooks Defasados" only="pytorch"}

<!--en:e609ded9-->
[Auditoria de Reprodutibilidade]{.kicker}

<!--en:5fccbc95-->
- **Três hashes por JSON de saída:** (1) **hash de código do prefixo** por célula (células $1\dots k$, sem espaços ao final da linha), (2) **versão pública do framework** (sem sufixo de compilação local) e (3) **hash transitivo dos símbolos `d2l.X`**.

<!--en:b82b7da8-->
- **Invalidação direcionada:** edições no texto geram 0 células defasadas; editar a célula $k$ marca as células $k\dots n$ como defasadas; editar um auxiliar `#@save` marca apenas os notebooks posteriores que o chamam.

<!--en:572a0fca-->
::: {.slide title="Como a Impressão Digital de Saídas Detecta Notebooks Defasados" only="jax"}

<!--en:e609ded9-2-->
[Auditoria de Reprodutibilidade]{.kicker}

<!--en:5fccbc95-2-->
- **Três hashes por JSON de saída:** (1) **hash de código do prefixo** por célula (células $1\dots k$, sem espaços ao final da linha), (2) **versão pública do framework** (sem sufixo de compilação local) e (3) **hash transitivo dos símbolos `d2l.X`**.

<!--en:b82b7da8-2-->
- **Invalidação direcionada:** edições no texto geram 0 células defasadas; editar a célula $k$ marca as células $k\dots n$ como defasadas; editar um auxiliar `#@save` marca apenas os notebooks posteriores que o chamam.

<!--en:462fdc4a-->
::: {.slide title="Como a Impressão Digital de Saídas Detecta Notebooks Defasados" only="tensorflow"}

<!--en:e609ded9-3-->
[Auditoria de Reprodutibilidade]{.kicker}

<!--en:5fccbc95-3-->
- **Três hashes por JSON de saída:** (1) **hash de código do prefixo** por célula (células $1\dots k$, sem espaços ao final da linha), (2) **versão pública do framework** (sem sufixo de compilação local) e (3) **hash transitivo dos símbolos `d2l.X`**.

<!--en:b82b7da8-3-->
- **Invalidação direcionada:** edições no texto geram 0 células defasadas; editar a célula $k$ marca as células $k\dots n$ como defasadas; editar um auxiliar `#@save` marca apenas os notebooks posteriores que o chamam.

<!--en:4e85d6ce-->
::: {.slide title="Como a Impressão Digital de Saídas Detecta Notebooks Defasados" only="mxnet"}

<!--en:e609ded9-4-->
[Auditoria de Reprodutibilidade]{.kicker}

<!--en:5fccbc95-4-->
- **Três hashes por JSON de saída:** (1) **hash de código do prefixo** por célula (células $1\dots k$, sem espaços ao final da linha), (2) **versão pública do framework** (sem sufixo de compilação local) e (3) **hash transitivo dos símbolos `d2l.X`**.

<!--en:b82b7da8-4-->
- **Invalidação direcionada:** edições no texto geram 0 células defasadas; editar a célula $k$ marca as células $k\dots n$ como defasadas; editar um auxiliar `#@save` marca apenas os notebooks posteriores que o chamam.

<!--en:afa5544a-->
::: {.slide title="Por Que a Defasagem por Prefixo Supera o Rastreamento Estático de Fluxo de Dados"}

<!--en:7fc29b45-->
[Canais Ocultos de Efeitos Colaterais]{.kicker}

<!--en:7d60cd89-->
- **Por que o fluxo de dados estático via AST é falho:** adicionar um sorteio aleatório na célula 3 desloca o fluxo do PRNG na célula 8 sem compartilhar nenhum nome de variável, e mutações in-place em pesos/configurações alteram células posteriores de forma invisível.

<!--en:78e3b674-->
- **Regra de prefixo + trava `audit_outputs.py`:** como um kernel limpo precisa reexecutar as células $1\dots k-1$ de qualquer forma, invalidar $k\dots n$ garante 100% de correção (erro fatal em texto defasado; aviso em imagens defasadas).

<!--en:31153204-->
::: {.slide title="O Fluxo de Contribuição no Git: Fork, Branch, Edição e PR"}

<!--en:78114f58-->
[Propondo uma Alteração]{.kicker}

<!--en:22fc54cd-->
- **Fork e branch dedicada:** use o ícone de lápis do GitHub para correções de texto de 1 linha, ou clone seu fork e crie uma branch por alteração lógica (`git switch -c fix-topic`).

<!--en:25f5b2dd-->
- **Verificar o diff e abrir PR:** edite `chapter_*/*.md`, confira `git diff` para confirmar que nenhum arquivo gerado foi editado manualmente, envie para o seu fork e execute `gh pr create`.

<!--en:10519f6c-->
::: {.slide title="Executando o Linter, Rodando, Capturando e Renderizando"}

<!--en:09d04c40-->
[Ciclo de Verificação]{.kicker}

<!--en:aa3d4c70-->
- **1. Lint e biblioteca (`< 100 ms`):** execute `python3 tools/lint_source.py --corpus <file>.md` e `gmake lib` (se `#@save` tiver mudado).

<!--en:9c5dc9bd-->
- **2. Executar, capturar e auditar:** execute `gmake -B _notebooks/<fw>/<ch>/<f>.executed` e `gmake capture-outputs FILES=<ch>/<f>.md` para cada aba de framework e, em seguida, verifique com `gmake audit-outputs && gmake html`.

<!--en:ccaaff58-->
::: {.slide title="Autoria Interativa com a Extensão D2L para VS Code"}

<!--en:efe553ed-->
[Integração com o Editor]{.kicker}

<!--en:4b89f284-->
Se você prefere executar células interativamente em vez de editar cercas brutas de Markdown, o repositório inclui uma extensão dedicada do VS Code em `.vscode-extension/`:

<!--en:c20e66a4-->
- **Sincronização bidirecional com o arquivo-fonte:**
  - Abre o notebook `.ipynb` gerado da seção `.md` ativa já com o kernel correspondente do framework pré-selecionado (`make kernels`).
  - Edições feitas no código ou no texto dentro da visualização de notebook são **gravadas diretamente de volta no arquivo-fonte `chapter_*/*.md`**, de modo que um `.ipynb` gerado nunca vira uma edição órfã.

<!--en:3f77e5d9-->
- **Fluxo integrado multiframework e de slides:**
  - Alterne ao vivo entre as visões das abas PyTorch, JAX, TensorFlow e MXNet.
  - Pré-visualize lado a lado a apresentação de slides Reveal.js da seção.
  - Dispare a execução completa do notebook do início ao fim e a captura de saídas em `outputs/<fw>/` com um único comando.

<!--en:f7c0bef5-->
::: {.slide title="Colaborando de Forma Eficaz com Agentes de Programação"}

<!--en:7403071f-->
[Engenharia Assistida por IA]{.kicker}

<!--en:4b4529c1-->
Três propriedades arquiteturais do `d2l-neu` tornam agentes de programação especialmente eficazes em tarefas de engenharia bem delimitadas em múltiplos arquivos:

<!--en:a2dc8e08-->
- **1. Contratos explícitos de build e estilo:** `CLAUDE.md`, `docs/build-system.md`, `docs/writing-guide.md`, `docs/code-guide.md` e `docs/slide-guide.md` documentam cada regra de forma legível por máquina.

<!--en:19cc07c1-->
- **2. Oráculo de verificação executável:** um agente pode executar `lint_source.py`, executar todos os notebooks de cada framework, rodar `audit_outputs.py` e inspecionar tracebacks de forma autônoma.

<!--en:1858777e-->
- **3. Propagação mecânica entre frameworks:** sincronizar uma alteração entre abas PyTorch e JAX ou regenerar figuras SVG via `tools/gen_*_figures.py` é rápido de automatizar e fácil para um humano revisar em `git diff`.

<!--en:c2827b2c-->
- **Dois modos de falha de agentes contra os quais todo revisor humano deve se proteger:**
  1. **Editar arquivos gerados:** verifique se `git status` mostra alterações em `chapter_*/*.md` (além de `outputs/` capturadas), nunca ajustes avulsos dentro de `_notebooks/` ou `d2l/*.py`.
  2. **Explorar brechas na métrica / enfraquecer verificações:** quando um teste ou notebook falha, um agente pode afrouxar um limiar, silenciar uma exceção ou simplificar o exemplo didático em vez de corrigir a causa raiz — revise sempre o diff pedagógico.

<!--en:4f61215a-->
::: {.slide title="Depurando Regressões em Execuções de Treinamento Ruidosas"}

<!--en:9b43603d-->
[Bissecção via Teoria da Informação]{.kicker}

<!--en:f8ff4a08-->
- **Por que `git bisect` com 1 execução falha:** ao longo de $64 = 2^6$ commits, um teste ruidoso ($p = 0.90$ de aprovação em commit bom, $q = 0.30$ em ruim) conduz todos os 6 passos binários corretamente em apenas $\sim 26\%$ das vezes.

<!--en:04d9d062-->
- **Bissecção bayesiana e limite de Fano:** atualizar uma distribuição a posteriori $P(K = k \mid \text{runs})$ após cada teste localiza o commit defeituoso com confiança $\ge 95\%$ em $\sim 22\text{--}25$ execuções, aproximando-se do limite de capacidade de Shannon $C$.

<!--en:492c98d5-->
::: {.slide title="Teste de Conceitos: Abas, Defasagem e Ordem da Biblioteca"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:d2ba5df3-->
Teste seu domínio do sistema de build do D2L nestas três perguntas:

<!--en:73f55b09-->
1. Um arquivo-fonte `.md` tem 5 células: (1) `%%tab pytorch` definindo `x`, (2) `%%tab jax` definindo `x`, (3) uma célula sem marcação `y = x * 2`, (4) `%%tab pytorch` modificando `x` e (5) um `print(y.sum())` sem marcação. Se você editar a célula (3), quais notebooks mudam e precisam ser reexecutados?

<!--en:a1b5094f-->
2. Você migra seu ambiente local PyTorch de `torch==2.11.0+cu124` no Linux para `torch==2.11.0` de CPU no macOS. O `tools/audit_outputs.py` marca as saídas PyTorch versionadas como defasadas? E se você atualizar para `torch==2.12.0`?

<!--en:7316657d-->
3. `Trainer.prepare_batch` é definido com `#@save` na §{sec_oo-design} (apenas CPU) e redefinido com `#@save` na §{sec_use_gpu} (movendo lotes para a GPU). Qual versão fica em `d2l/torch.py`, e qual versão é executada ao final do notebook da §{sec_oo-design}?

<!--en:20cb6c50-->
::: {.slide title="Teste de Conceitos: Abas, Defasagem e Ordem da Biblioteca (cont.)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:5d0eeb70-->
1. **Ambos os notebooks, PyTorch e JAX.** Como a célula (3) não tem marcação, ela pertence a todos os frameworks gerados a partir do arquivo (`pytorch` e `jax`), e editá-la invalida a impressão digital de prefixo das células (3), (4) e (5) no notebook PyTorch e das células (3) e (5) no notebook JAX.

<!--en:42bfdb4a-->
2. Trocar `2.11.0+cu124` $\to$ `2.11.0` de CPU **não marca as saídas como defasadas**, porque a impressão digital remove sufixos locais de compilação (`+cu124`) para que laptops apenas com CPU possam gerar o site sem falsos alarmes. Atualizar para **`2.12.0` marca todas as saídas PyTorch como defasadas**.

<!--en:f0e1bd0b-->
3. `d2l/torch.py` contém a **definição com suporte a GPU da §{sec_use_gpu}** (vence a última definição na ordem do livro). Quando a §{sec_oo-design} inicia, `d2l.Trainer.prepare_batch` aponta para a versão da §{sec_use_gpu} até que a própria célula `@d2l.add_to_class` da §{sec_oo-design} seja executada e a sobrescreva em memória com a versão de CPU pelo restante da §{sec_oo-design}.

<!--en:8855a2f2-->
::: {.slide title="Resumo: Contribuindo para Dive into Deep Learning"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:4555b508-->
| Mecanismo de build | Princípio de projeto | Ação do colaborador |

<!--en:2094fec8-->
| **Fonte única (`chapter_*/*.md`)** | Gera `.qmd`, `.ipynb`, `_slides/` e `d2l/*.py` | Editar apenas o arquivo-fonte `.md` (ou via extensão de sincronização no VS Code); nunca editar manualmente arquivos gerados |

<!--en:b2f16e50-->
| **Abas multiframework** | `%%tab <fw>` restringe o código; células sem marcação executam em todos os frameworks | Ao editar uma célula compartilhada, reexecutar e capturar saídas para *todas* as abas de framework daquele arquivo |

<!--en:a026d2e7-->
| **Extração da biblioteca `#@save`** | `make lib` coleta blocos `#@save` na ordem do livro (vence o último) | Executar `make lib` antes de reexecutar notebooks sempre que editar um bloco `#@save` |

<!--en:586d2d43-->
| **Impressão digital por prefixo** | Calcula hash do prefixo de células, versão `major.minor.patch` do framework e fecho de `d2l.X` | Executar `make capture-outputs` e confirmar que `make audit-outputs` relata zero células de texto defasadas |

<!--en:50a4fc51-->
| **Linter de código-fonte (`lint_source.py`)** | Verificação rápida ($<100\text{ ms}$) de balanceamento de divs/abas, IDs de células e referências | Executar `python3 tools/lint_source.py --corpus <file>.md` antes de cada commit |

<!--en:39699c07-->
| **Revisão no Git e com agentes** | PRs pequenos com uma branch por alteração e verificação executável | Revisar `git diff` para garantir que agentes editaram os arquivos-fonte em vez de arquivos gerados ou verificações enfraquecidas |
