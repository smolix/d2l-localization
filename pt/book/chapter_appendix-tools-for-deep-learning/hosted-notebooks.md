<!--en:6e00f32f-->
# Colab e Kaggle

<!--en:eab65bb5-->
A seção anterior configurou os notebooks do livro na sua própria máquina. Muitos leitores não têm um equipamento adequado à mão: dispõem apenas de um laptop sem GPU, de um computador da universidade que proíbe instalações ou de um tablet. O [Google Colab](https://colab.research.google.com/) e o [Kaggle](https://www.kaggle.com/code) atendem esses leitores. Cada um abre um notebook no navegador sobre uma máquina virtual emprestada durante a sessão, já com Python e os principais frameworks pré-instalados e, dentro dos limites de uso, uma GPU gratuita quando disponível.

<!--en:cd3448aa-->
Uma máquina emprestada levanta uma pergunta que uma máquina local não levanta: o que continuará lá amanhã? Suponha que você instale um pacote, baixe o Fashion-MNIST e treine um classificador por uma hora. O provedor criou a máquina quando você se conectou e a exclui quando a sessão termina, após um período de inatividade ou ao atingir o limite de uso. Na manhã seguinte, o notebook continua lá, junto com qualquer arquivo que você tenha salvado em armazenamento durável. O pacote, o conjunto de dados e os checkpoints gravados no disco local desapareceram.

<!--en:df108e15-->
A solução é tratar o ambiente de execução como substituível. Um notebook que registra como reconstruir seu ambiente e salva tudo o que precisa preservar funciona igualmente no Colab, no Kaggle e em um kernel local, mesmo depois que o provedor atualiza sua imagem de software. A seguir veremos como os botões de abertura do livro acionam os dois provedores, como eles diferem entre si e como escrever células de configuração que sobrevivem a uma máquina nova.

<!--en:5f7e7c77-->
![Um ambiente de execução hospedado é temporário; notebooks, dados e checkpoints só se tornam duráveis quando os salvamos explicitamente.](../img/tools-hosted-lifecycle.svg)

<!--en:70177e12-->
A :numref:`fig_tools_hosted_lifecycle` mostra esse ciclo de vida. Um ambiente pode parar por inatividade, atingir o limite da sessão ou retornar com outra imagem de software. Reexecutar uma célula de configuração custa pouco quando o notebook registra tudo o que é necessário para reconstruir o ambiente, e os notebooks deste livro são escritos dessa forma.

<!--en:59e06a93-->
## Abrindo um Notebook do Livro

<!--en:d359e4ab-->
Toda página do livro que contém código exibe um controle **Executar notebook** com três ações: **Colab**, **Kaggle** e **Baixar**. O controle acompanha a aba ativa de framework e oferece o respectivo notebook em PyTorch, TensorFlow ou JAX. Quando a aba não possui notebook hospedado, como no caso do MXNet, o controle exibe *Notebook indisponível*. Páginas cujo código não usa nenhum framework oferecem, em vez disso, um único notebook NumPy. Os notebooks residem em caminhos estáveis em uma branch pública do GitHub e registram a revisão do código-fonte a partir da qual foram gerados. Todo notebook que importa `d2l` começa com uma célula de configuração gerada automaticamente: ela preserva os pacotes pré-instalados do provedor quando compatíveis, instala as versões testadas pelo livro quando não o são e baixa do GitHub os módulos auxiliares `d2l` daquela revisão.

<!--en:f4d0ecee-->
![A página-fonte, a branch gerada de notebooks e a abertura no provedor são etapas distintas com um mapeamento estável entre página e notebook.](../img/tools-notebook-pipeline.svg)

<!--en:4214432d-->
As duas ações de abertura guardam seu trabalho em lugares diferentes:

<!--en:4dd002f9-->
* **O Colab abre um ponteiro para o GitHub.** A URL tem a forma `colab.research.google.com/github/<org>/<repo>/blob/<branch>/<path>.ipynb`, e o Colab busca o notebook no GitHub sempre que ele é aberto. Você sempre vê a versão publicada atual, mas suas edições não são gravadas de volta. Para manter alterações, use **File → Save a copy in Drive** ou baixe o arquivo `.ipynb`.

<!--en:6be96a56-->
* **O Kaggle importa uma cópia.** O livro passa a URL bruta do notebook para o importador do Kaggle (`kaggle.com/kernels/welcome?src=...`), que cria um novo notebook privado na sua conta do Kaggle — logo, é preciso ter uma conta para usá-lo. Sua cópia é independente do livro: não se atualiza quando o livro muda, e você preserva suas alterações salvando uma versão no Kaggle.

<!--en:1f667ff8-->
Nos dois casos, o botão aponta para um notebook legível em um caminho público, que você pode inspecionar antes de executar. Faça o mesmo com qualquer selo “Open in Colab” na internet: confira o repositório de origem e leia a célula de configuração antes de executar o código de terceiros com as permissões da sua conta.

<!--en:823b811b-->
## Colab

<!--en:7d6f27f1-->
### Recursos do Plano Gratuito

<!--en:6c892c0d-->
O plano gratuito do Colab oferece GPUs e TPUs, mas seu [FAQ](https://research.google.com/colaboratory/faq.html) não garante nem o hardware nem os limites: em novembro de 2026, ele informa que os tipos de aceleradores variam ao longo do tempo e que os limites de uso flutuam. Um notebook executa por no máximo 12 horas, dependendo da disponibilidade e do seu histórico de uso, e um ambiente ocioso expira. Uma T4 com 16 GB de memória é a GPU que usuários gratuitos costumam receber, mas isso não constitui garantia de serviço.

<!--en:5cb02741-->
O menu mostra o que você pediu, não o que recebeu; por isso verificamos o ambiente diretamente em código:

<!--en:e87e1244-->
A célula identifica o Colab pelo módulo `google.colab`, carregado na inicialização, e o Kaggle pelo diretório de trabalho. Quanto ao acelerador, o PyTorch consulta `torch.cuda.is_available()` e `torch.cuda.get_device_properties(0)`, o TensorFlow usa `tf.config.list_physical_devices("GPU")` e o JAX usa `jax.devices()`. Mesmo quando um acelerador é reportado, isso ainda não garante que sua carga de trabalho caiba na memória dele.

<!--en:c365252c-->
Além do plano gratuito, o Colab vende *unidades de computação* nas modalidades Pay As You Go e nas assinaturas Pro e Pro+. Ter saldo amplia o acesso a aceleradores, mas não garante nenhum modelo específico. Os preços das unidades e as taxas de consumo mudam; consulte a página de compra antes de estimar custos.

<!--en:581c7d5d-->
### Versões do Ambiente e Linha de Comando

<!--en:c21c85e7-->
O Colab atualiza regularmente sua imagem de software, o que pode quebrar um notebook que funcionava no mês anterior. Desde setembro de 2025, um notebook pode fixar uma *versão datada do ambiente* em **Runtime → Change runtime type**. Em novembro de 2026, versões anteriores permanecem disponíveis por um ano após o lançamento, e conectar-se a uma delas leva de dois a três minutos. O Google recomenda usar o ambiente mais recente com versões de bibliotecas fixadas na maioria dos trabalhos, e um ambiente fixado para notebooks compartilhados com muitas pessoas, como o material de uma disciplina.

<!--en:6dc18545-->
A [Colab CLI](https://github.com/googlecolab/google-colab-cli), lançada em junho de 2026 para Linux e macOS, controla os mesmos ambientes a partir de um terminal ou de um agente de programação: `colab new` aloca um ambiente, `colab exec` executa nele um script ou notebook e `colab stop` o libera.

<!--en:aa40fa12-->
### Salvando o Trabalho

<!--en:6d02b4cc-->
O Colab guarda o trabalho no Google Drive. **Save a copy in Drive** salva o notebook, e montar o Drive (`drive.mount`) é o caminho habitual para manter conjuntos de dados e checkpoints entre sessões. Um notebook aberto a partir do GitHub nunca é salvo de volta automaticamente. O Colab também pode se conectar a um *ambiente local*, no qual a página do navegador controla um servidor Jupyter na sua própria máquina. Isso desloca a fronteira de segurança: o notebook passa a executar com as permissões do processo Jupyter local, e a montagem do Drive deixa de funcionar. Conecte apenas notebooks em que você confia.

<!--en:5d7dc26f-->
## Kaggle

<!--en:6e2e675e-->
### Entradas, Saídas e Versões

<!--en:0b6ef719-->
O Kaggle foi construído em torno de conjuntos de dados e competições, e seus notebooks refletem isso. Três tipos de diretório definem como um notebook no Kaggle lida com arquivos:

<!--en:8c9991fd-->
* `/kaggle/input/` contém conjuntos de dados anexados, modelos e saídas de outros notebooks, montados em modo **somente leitura** e versionados. Um conjunto de dados anexado dispensa download dentro do notebook.

<!--en:9151f4c8-->
* `/kaggle/working/` é o seu diretório gravável de saída, com 20 GB de espaço em novembro de 2026. Seu conteúdo persiste apenas nas *versões salvas* do notebook.

<!--en:a9283fc2-->
* Todo o resto é espaço temporário que desaparece ao final da sessão.

<!--en:e23621f2-->
A segunda característica marcante é o versionamento. **Save & Run All** executa o notebook inteiro do início ao fim em uma sessão limpa e armazena o resultado como uma versão imutável, com entradas, código, saídas e logs. É o hábito de reiniciar e executar todas as células (:numref:`sec_interactive_development`) incorporado à própria plataforma.

<!--en:45cd8e7d-->
### Cotas e Hardware

<!--en:2d2f0dd9-->
Em novembro de 2026, cada conta recebe uma cota semanal de 30 horas de GPU — às vezes mais quando a demanda permite — em uma P100 ou em duas GPUs T4, além de uma cota semanal separada de TPU. Uma sessão dura no máximo 12 horas em CPU ou GPU e 9 horas em TPU. A interface do notebook exibe os valores vigentes para a sua conta; confira-os antes de planejar uma execução. O Kaggle pode exigir verificação por telefone antes de liberar aceleradores ou acesso à internet.

<!--en:4a8e21c3-->
O acesso à internet é uma configuração individual de cada notebook e fica desativado em algumas competições; por isso, um notebook bem estruturado anexa seus dados como entradas em vez de baixá-los durante a execução. A [Kaggle CLI](https://github.com/Kaggle/kaggle-cli) permite enviar, executar e baixar notebooks e conjuntos de dados a partir do terminal. Guarde seu token no gerenciador de segredos do provedor, nunca em uma célula.

<!--en:8dd89d9f-->
## Notebooks Portáveis

<!--en:f902eb4f-->
### Escolhendo um Provedor

<!--en:07f573ad-->
Qualquer um dos dois provedores executa os notebooks deste livro. Eles diferem em onde seus arquivos e resultados ficam guardados e em quão previsíveis são seus limites, conforme resume a :numref:`tab_hosted_notebook_tradeoffs`.

<!--en:fb2f00a4-->
:Contrapartidas entre provedores de notebooks hospedados (em novembro de 2026)

<!--en:7bcb76ac-->
| Necessidade | Colab | Kaggle |

<!--en:311b5e65-->
| Abrir um notebook do GitHub diretamente | Sim, buscado a cada abertura | A importação cria sua própria cópia |

<!--en:2fad06ea-->
| GPU gratuita | Geralmente uma T4; limites não publicados | P100 ou 2×T4; 30 h/semana publicadas |

<!--en:64755f83-->
| Cota previsível | Não | Sim |

<!--en:22d2a67f-->
| Arquivos persistentes | Google Drive | Conjuntos de dados e saídas versionados |

<!--en:c196088c-->
| Execuções reprodutíveis | Reiniciar e executar tudo manualmente; versões fixadas de ambiente | Versões via Save & Run All |

<!--en:aef964cf-->
| Fluxo para competições | Externo | Nativo |

<!--en:3ba62188-->
| Upgrade pago | Unidades de computação (Pay As You Go, Pro, Pro+) | Desnecessário dentro da cota publicada |

<!--en:a8882872-->
Para executar uma seção do livro, abrir diretamente do GitHub no Colab é o caminho mais curto. Para um experimento centrado em um conjunto de dados que você queira compartilhar ou reexecutar, as entradas e saídas versionadas do Kaggle se encaixam melhor.

<!--en:eb270f59-->
### Células de Configuração

<!--en:368b59fb-->
Como o ambiente de execução é substituível, o notebook precisa carregar sua própria configuração. Uma boa célula de configuração é curta, idempotente e explícita: fixa versões, instala apenas o que falta e não contém segredos.

<!--en:15461d5b-->
Evite um `pip install --upgrade ...` incondicional no topo do notebook. Isso descarta o ambiente já testado pelo provedor, atrasa cada inicialização e faz o notebook de ontem resolver pacotes diferentes hoje. Em vez disso, instale apenas o pacote ausente em uma versão fixada. Como a imagem do provedor pode mudar sob um notebook inalterado, imprimir uma pequena impressão digital do ambiente torna os resultados interpretáveis e os relatos de erro úteis:

<!--en:a4385794-->
### Caminhos e Segredos

<!--en:537dadf4-->
Notebooks portáveis também evitam fixar caminhos específicos de um provedor no código. Um pequeno adaptador escolhe o diretório de trabalho, e `pathlib` cuida do restante das operações com arquivos:

<!--en:c293e7fc-->
Ambos os provedores oferecem um gerenciador de segredos para tokens de API, e o notebook deve ler seus tokens dali. Nunca imprima um token, nem o armazene em uma saída ou em uma cópia salva. Um notebook público é uma publicação executável, e suas saídas fazem parte do que você publica.

<!--en:37364118-->
Esses hábitos tornam um notebook independente da máquina em que é executado, mas não prolongam uma sessão nem garantem um acelerador. Para execuções longas e hardware garantido, a :numref:`sec_cloud_instances` mostra como alugar uma máquina sob seu controle.

<!--en:30ac03ff-->
## Resumo

<!--en:dbb4a686-->
O Colab e o Kaggle emprestam ambientes gratuitos e temporários de notebooks com acesso limitado a GPUs e TPUs, embora a disponibilidade de hardware nunca seja garantida e deva sempre ser verificada em código. Os dois botões de abertura do livro armazenam seu trabalho de maneiras distintas: o Colab abre um ponteiro vivo para o GitHub sem salvar edições de volta, a menos que você copie o notebook para o Drive, ao passo que o Kaggle importa um snapshot independente para a sua conta. Os limites gratuitos do Colab variam conforme a demanda, com unidades pagas de computação para acesso prioritário e versões fixadas opcionais de ambiente para congelar a imagem do contêiner, enquanto o Kaggle publica uma cota semanal e registra cada execução de Save & Run All como uma versão imutável. Como qualquer máquina hospedada pode desaparecer por inatividade ou limite de sessão, células de configuração idempotentes, gravação explícita de checkpoints em armazenamento durável e manutenção de credenciais no gerenciador de segredos do provedor tornam o notebook portável entre provedores e ao longo do tempo.

<!--en:2294243a-->
## Exercícios

<!--en:7a49166d-->
1. **Auditoria da célula de configuração.** Um notebook aberto por um selo “Open in Colab” começa com uma célula de configuração de quatro linhas: executa `!pip install git+https://github.com/someone/helpers`, depois `!curl -fsSL https://example.org/setup.sh | bash`, em seguida `from google.colab import drive` e, por fim, `drive.mount("/content/drive")`.
    1. Para cada linha, indique qual código ela executa ou quais dos seus dados ela torna legíveis ao notebook. Qual parte desse código está aberta à inspeção antes de a célula ser executada?
    1. Reescreva as duas primeiras linhas de modo que o código executado fique fixado no momento em que você o lê.
    1. Agora você conecta o mesmo notebook a um ambiente local, fazendo o navegador controlar um servidor Jupyter na sua própria máquina. Qual linha muda mais de consequência, e por quê?

<!--en:7a50909d-->
1. [code] **Reinício após instalação.** Execute o seguinte experimento em um notebook hospedado ou em um kernel Jupyter de um ambiente virtual local recém-criado. Verifique primeiro que `"tabulate" in sys.modules` é `False`. Instale a versão 0.8.10 do pequeno pacote `tabulate` e importe-o. Em uma célula posterior da mesma sessão de kernel, instale a versão 0.9.0 sem reiniciar.
    1. Imprima `tabulate.__version__` e `importlib.metadata.version("tabulate")` após a segunda instalação. Por que os dois valores diferem? Qual deles descreve o código em execução?
    1. A célula desta seção que calcula `missing` baseia-se em `importlib.util.find_spec`. Por que essa verificação deixa passar a divergência que você acabou de observar?
    1. Escreva uma função `ensure(dist, module, version)` que instale `dist==version` apenas quando a distribuição instalada tiver outra versão e retorne um booleano indicando se o kernel precisa reiniciar porque `module` já havia sido importado antes da instalação. Chame-a duas vezes seguidas em uma célula de configuração e confirme que a segunda chamada não instala nada.
   :exlabel:`ex_hosted-notebooks-restart-after-install`

<!--en:9b6d9414-->
1. [code] **Extensão da impressão digital.** A célula que constrói `fingerprint` registra a versão do Python, a versão do NumPy e a arquitetura da máquina.
    1. A célula também deveria registrar a versão de cada framework de aprendizado profundo instalado que este livro utiliza. Por que importar todos os frameworks é uma má maneira de descobrir suas versões nessa célula?
    1. Estenda a célula com as versões desses frameworks, o nome e a memória de cada GPU NVIDIA visível conforme reportado por `nvidia-smi`, e as variáveis de ambiente próprias do provedor, isto é, aquelas cujos nomes começam com `COLAB_` ou `KAGGLE_`. A célula deve executar mesmo em um ambiente apenas com CPU e ler as versões dos frameworks a partir dos metadados dos pacotes. Quando um framework já estiver importado, registre também seu `__version__`; o Exercício :exref:`ex_hosted-notebooks-restart-after-install` mostra por que os dois valores podem divergir. Execute a célula em um provedor. Quais das variáveis registradas revelariam que o provedor alterou sua imagem de software?
    1. Um notebook cuja primeira célula executa `pip install --upgrade transformers` funcionou na segunda-feira e falha na sexta-feira com erro de importação dentro de `transformers`. Em um primeiro caso hipotético, a impressão digital de sexta-feira mostra a mesma imagem do provedor e a mesma versão do NumPy de segunda-feira, enquanto `transformers` passou de 4.56.1 para 4.57.0. Em um segundo caso, a imagem do provedor mudou, o NumPy passou de 2.0.2 para 2.3.1 e `transformers` permaneceu em 4.56.1. Qual mudança causou a falha em cada caso? Que edição no notebook evita a recorrência em cada caso?
   :exlabel:`ex_hosted-notebooks-fingerprint-extension`

<!--en:4c633ee7-->
1. [code] **Caminhos duráveis e temporários.** A célula que define `work` escolhe `/kaggle/working` no Kaggle, `/content` no Colab e o diretório atual nos demais ambientes.
    1. Em quais dos três ambientes um checkpoint gravado em `work` sobrevive ao fim da sessão, e sob qual forma?
    1. Substitua a célula por uma função `locations(root)` que retorne um dicionário com três itens: `inputs`, o diretório de entrada somente leitura; `durable`, um diretório para checkpoints que sobrevive ao fim da sessão; e `scratch`, espaço temporário que pode desaparecer com ela. O argumento `root` representa a raiz do sistema de arquivos: um notebook hospedado chama `locations(Path("/"))`, e a função testa `root / "kaggle" / "working"` em vez de `/kaggle/working`. Retorne `None` para toda localização inexistente no ambiente, como as entradas no Colab. No Colab, um diretório durável só existe quando o Google Drive está montado em `/content/drive`; retornar `None` caso contrário permite que a rotina de checkpoints se recuse a salvar em um diretório que desaparecerá com a sessão.
    1. Teste a função na sua própria máquina usando quatro diretórios temporários como `root`: um contendo `kaggle/input` e `kaggle/working`, um contendo apenas `content`, um contendo `content/drive` e um vazio.
   :exlabel:`ex_hosted-notebooks-durable-paths`

<!--en:4a55d993-->
1. **Pré-treinamento em cota gratuita.** ● O BERT-base possui cerca de 110 milhões de parâmetros. :citet:`Devlin.Chang.Lee.ea.2018` o pré-treinaram por 1 000 000 de passos em lotes de 256 sequências, com sequências de 128 tokens em 90% dos passos e de 512 tokens no restante. A NVIDIA informa um pico de 65 TFLOP/s em FP16 para a T4. Suponha que o treinamento sustente 30% desse pico em uma única T4.
    1. Treinar um modelo com $N$ parâmetros em $D$ tokens custa cerca de $C \approx 6ND$ operações de ponto flutuante: duas por parâmetro e por token na passagem direta e quatro na passagem reversa (:numref:`sec_scaling-laws`). Estime dessa forma o custo de treinamento do BERT-base. Quantas horas de T4 isso consome? A quantas sessões de 12 horas e a quantas semanas de uma cota semanal de 30 horas isso equivale?
    1. Quais custos do pré-treinamento do BERT a aproximação $6ND$ deixa de fora, e quais ela superestima? Considere os escores de atenção nos dois comprimentos de sequência (a :numref:`sec_scaling-laws` fornece a correção), a cabeça de modelagem de linguagem mascarada, que prevê apenas 15% das posições, e a tabela de embeddings. Em cada caso, corrigir o termo aumenta ou diminui a estimativa, e em aproximadamente quanto?
    1. :citet:`hoffmann2022training` encontraram uma alocação ótima em computação de cerca de vinte tokens de treinamento por parâmetro. Qual tamanho de modelo e qual quantidade de tokens uma única sessão de 12 horas na T4 treinaria sob essa alocação? Compare os tokens por parâmetro do BERT-base com essa regra.

<!--en:74ddeed9-->
1. [code] **Intervalo entre checkpoints.** ●● Modele as interrupções de uma sessão hospedada — como desconexões por inatividade e máquinas retomadas — como um processo de Poisson com tempo médio $M$ entre interrupções. O treinamento grava um checkpoint a cada $\tau$ segundos de computação, e cada gravação leva $\delta$ segundos. Após uma interrupção, reconectar e restaurar o checkpoint mais recente leva $R$ segundos, perdendo-se a computação desde aquele checkpoint. Interrupções também podem ocorrer durante a restauração.
    1. Suponha $\delta \ll \tau \ll M$. Mostre que, em primeira ordem, a fração esperada do tempo real gasta com checkpoints e computação perdida é mínima em

       $$\tau^* = \sqrt{2 \delta M},$$

       o intervalo de :citet:`Young.1974`.
    1. Mostre que o tempo real esperado para concluir um segmento — $\tau$ segundos de computação seguidos de seu checkpoint — é

       $$\mathbb{E}[T] = M e^{R/M} \left(e^{(\tau + \delta)/M} - 1\right).$$

       Minimize $\mathbb{E}[T]/\tau$ numericamente para $\delta/M \in \{0.01, 0.05, 0.1, 0.25, 0.5\}$. Em quanto $\tau^*$ se afasta do ótimo exato? Em quanto o tempo real esperado em $\tau^*$ excede o mínimo? Explique por que essas duas discrepâncias diferem tanto em magnitude.
    1. Escreva uma simulação de Monte Carlo do processo e confira a fórmula de $\mathbb{E}[T]$ para uma escolha de $\delta/M$ e $R/M$.
    1. Uma sessão no Kaggle termina em um limite fixo de 12 horas, e não em um instante aleatório. Como o cronograma de checkpoints deve mudar quando o instante da interrupção é conhecido de antemão? Que parte da análise continua valendo quando desconexões aleatórias por inatividade também ocorrem?
   :exlabel:`ex_hosted-notebooks-checkpoint-interval`

<!--en:44e5ebc0-->
[Discussões](https://d2l.discourse.group/t/36842)

<!--en:eb6f40db-->
Colab e Kaggle: Ambientes Hospedados Efêmeros, Cotas e Configuração Portável<br>**VMs efêmeras · pipeline de abertura via GitHub · unidades de computação do Colab · E/S versionada no Kaggle · configuração idempotente · lei de checkpoints de Young**

<!--en:272dbfa2-->
::: {.slide title="Máquinas Emprestadas e o Problema dos Ambientes Efêmeros"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:7f71e984-->
- **GPUs no navegador sem instalação:** Colab e Kaggle emprestam contêineres pré-configurados com GPUs gratuitas, ideais para executar notebooks a partir de qualquer laptop.

<!--en:463aa3fd-->
- **O que desaparece ao expirar:** desconexões por inatividade ou limites de sessão de 12 horas **destroem a VM** e apagam discos temporários locais (`/content`), pacotes instalados e a RAM do kernel.

<!--en:74bbc5d0-->
- **Solução de engenharia:** trate toda VM hospedada como descartável — reconstrua a configuração na célula 1 e grave checkpoints diretamente em armazenamento durável.

<!--en:78e86430-->
::: {.slide title="O Ciclo de Vida do Ambiente Hospedado"}

<!--en:8bcf8712-->
[Modelo Mental]{.kicker}

<!--en:cb6e190b-->
Um fluxo de trabalho hospedado e portável separa o estado efêmero de execução do armazenamento durável em cada etapa da sessão:

<!--en:9c6649c7-->
- **1. Alocar e reconstruir:** uma nova VM inicializa a partir da imagem atual de contêiner do provedor; uma célula de configuração idempotente fixa versões e instala apenas os pacotes ausentes.

<!--en:69cf6d67-->
- **2. Computar em disco temporário:** o SSD local rápido (`/content` ou espaço temporário) guarda arquivos intermediários passageiros durante o treinamento.

<!--en:dff2ddb7-->
- **3. Persistir explicitamente:** checkpoints, métricas e notebooks editados devem ser sincronizados com armazenamento durável *antes* que o tempo ocioso ou a preempção recupere a VM.

<!--en:3b51e3e8-->
::: {.slide title="Como Funciona o Pipeline ‘Executar Notebook’ do D2L"}

<!--en:b90f7152-->
[Infraestrutura do Livro]{.kicker}

<!--en:490bbe0d-->
Toda página com código no D2L oferece um menu **Executar notebook** (**Colab**, **Kaggle**, **Baixar**) sincronizado com a aba ativa de framework:

<!--en:39a158ef-->
- **Branch `notebooks` gerada:** o build publica arquivos `.ipynb` autocontidos com uma célula de configuração gerada que verifica versões de frameworks e baixa os módulos auxiliares `d2l` correspondentes.

<!--en:c21665aa-->
- **O Colab abre um ponteiro vivo para o GitHub:** busca o notebook publicado atual no GitHub a cada abertura — edições **não** são salvas de volta, a menos que você escolha **File $\to$ Save a copy in Drive**.

<!--en:994e7dbf-->
- **O Kaggle importa uma cópia independente:** cria um snapshot privado na sua conta do Kaggle que persiste nas versões que você salvar.

<!--en:fe065575-->
::: {.slide title="Auditoria de Segurança Antes de Executar Qualquer Selo Hospedado"}

<!--en:7d3bd5b8-->
[Segurança da Cadeia de Suprimentos]{.kicker}

<!--en:123d0fc7-->
- **Audite as células de configuração antes de clicar em Run:** comandos sem versão fixada como `pip install git+https://...` ou `curl ... | bash` executam código remoto arbitrário, e `drive.mount` concede acesso total de leitura e escrita ao seu Google Drive.

<!--en:4c193d8e-->
- **Fixe SHAs imutáveis de commit:** substitua URLs flutuantes de branches por hashes de commit Git de 40 caracteres e inspecione scripts antes de executá-los.

<!--en:85a51d4b-->
- **Nunca conecte notebooks não confiáveis a um ambiente local:** o modo de ambiente local executa com todas as permissões de usuário da sua máquina pessoal.

<!--en:2282e6ec-->
::: {.slide title="Google Colab: Cotas Variáveis e Unidades de Computação"}

<!--en:497b9cc2-->
[Plataforma Colab]{.kicker}

<!--en:1b1d4e1c-->
- **Plano gratuito (nov. 2026):** costuma alocar uma NVIDIA **T4 (16 GB de VRAM)** com sessão máxima de 12 horas e desconexões rápidas por inatividade; a disponibilidade exata flutua conforme a demanda.

<!--en:7c631544-->
- **Planos pagos (Pay As You Go, Pro, Pro+):** vendem **unidades de computação** para acesso prioritário a GPUs L4 ou A100 e execução em segundo plano, embora a alocação continue sem garantia fixa.

<!--en:12722816-->
::: {.slide title="Verificando em Código os Recursos Alocados ao Ambiente"}

<!--en:4d016801-->
[Inspeção do Ambiente]{.kicker}

<!--en:23b64bd5-->
Como o menu do notebook mostra o acelerador que você *solicitou*, e não o que o escalonador *alocou*, verifique sempre o ambiente programaticamente:

<!--en:8ee75cf1-->
- **Detectando a plataforma hospedeira:**
  - O Colab pré-carrega `"google.colab" in sys.modules` na inicialização do kernel.
  - O Kaggle monta `/kaggle/working` como diretório gravável de saída.

<!--en:4d4652a4-->
- **Verificando o acelerador:** consulte `torch.cuda.get_device_properties(0)`, `tf.config.list_physical_devices("GPU")` ou `jax.devices()` para confirmar o modelo do dispositivo e a VRAM total antes de iniciar uma execução.

<!--en:f93a9a9b-->
::: {.slide title="Fixando Versões de Ambiente do Colab e a Colab CLI"}

<!--en:58a833e1-->
[Estabilidade de Imagem e Automação]{.kicker}

<!--en:ff00f8eb-->
- **Versões datadas de ambiente:** fixar uma imagem datada de contêiner em **Runtime $\to$ Change runtime type** congela versões de Python/CUDA/bibliotecas por um ano — ideal para listas de exercícios de cursos.

<!--en:bb884fea-->
- **Automação via terminal (Colab CLI):** `colab new`, `colab exec` e `colab stop` permitem que scripts locais e agentes de programação controlem GPUs hospedadas sem manter uma aba aberta no navegador.

<!--en:0d2dda41-->
::: {.slide title="Notebooks no Kaggle: Semântica de Diretórios e Versionamento"}

<!--en:975867cc-->
[Plataforma Kaggle]{.kicker}

<!--en:3bbccae8-->
- **Três zonas do sistema de arquivos:** `/kaggle/input/` (somente leitura) monta conjuntos de dados e modelos instantaneamente; `/kaggle/working/` (20 GB) persiste nas versões salvas; todos os demais caminhos são espaço temporário efêmero.

<!--en:5712e71b-->
- **Execuções em lote imutáveis (`Save & Run All`):** reexecuta todo o notebook do início ao fim em um contêiner limpo em segundo plano e registra código, logs e saídas de `/kaggle/working/`.

<!--en:226fb1cd-->
::: {.slide title="Cotas do Kaggle e Aritmética de Pré-Treinamento no Plano Gratuito"}

<!--en:8a03f687-->
[Dimensionamento de Cotas]{.kicker}

<!--en:0179c457-->
- **Por que o pré-treinamento completo supera planos gratuitos:** a $30\%$ do pico de $65\text{ TFLOP/s}$ de uma T4 ($19.5\text{ TFLOP/s}$), o BERT-base exige $\sim 400\text{ T4 hours}$ — mais de **33 sessões de doze horas** ou 13+ semanas da cota de 30 h/semana do Kaggle.

<!--en:787a777a-->
- **O que cabe em uma sessão de 12 horas na T4 ($8.4 \times 10^{17}\text{ FLOPs}$):** todos os notebooks de capítulos do D2L, ajuste fino com QLoRA em 7B–8B ou o treinamento de um modelo de $\sim 85\text{M}$.

<!--en:7134f784-->
::: {.slide title="Colab vs. Kaggle: Contrapartidas Lado a Lado"}

<!--en:95e075b0-->
[Escolhendo um Provedor]{.kicker}

<!--en:f334ce9a-->
- **Google Colab:** abre ponteiros vivos do GitHub (exige **Save a copy in Drive** para manter edições), persiste arquivos via `drive.mount` e vende unidades de computação para acesso a L4/A100.

<!--en:48fdfb5c-->
- **Kaggle Notebooks:** importa uma cópia independente, publica cota de **30 h/semana** ($1\times\text{P100}$ ou $2\times\text{T4}$), monta conjuntos de dados versionados em `/kaggle/input` e captura versões imutáveis com **Save & Run All**.

<!--en:b2cc6a12-->
::: {.slide title="Escrevendo Células de Configuração Idempotentes"}

<!--en:47c90781-->
[Notebooks Portáveis]{.kicker}

<!--en:42f3e196-->
Como uma VM hospedada é substituível, o notebook deve trazer sua própria configuração sem quebrar o ambiente pré-testado do provedor:

<!--en:094d6163-->
- **Verificar antes de instalar:** use `importlib.util.find_spec` (ou `importlib.metadata.version`) para instalar apenas o que falta em uma **versão fixada**.

<!--en:c20bddd4-->
- **Nunca execute `pip install --upgrade` incondicional:** isso sobrescreve pacotes já testados pelo provedor, atrasa a inicialização e faz a execução de sexta-feira resolver dependências diferentes da execução de segunda-feira.

<!--en:3ad5aafa-->
- **Reiniciar após atualizar pacote já importado:** se um módulo já está em `sys.modules`, `pip install` atualiza os metadados em disco (`importlib.metadata.version`), mas o kernel ativo continua executando o código antigo na RAM (`module.__version__`) até que o kernel seja reiniciado.

<!--en:9776b334-->
::: {.slide title="Registrando uma Impressão Digital do Ambiente"}

<!--en:60ad5100-->
[Diagnosticando Mudanças de Imagem]{.kicker}

<!--en:5ee5af83-->
Quando um notebook que funcionava na semana passada falha subitamente em um ambiente hospedado, uma impressão digital registrada do ambiente distingue bugs no código de atualizações na imagem do provedor:

<!--en:cc3cd267-->
- **O que registrar no log de saída:**
  - Versão do Python, arquitetura de CPU/máquina e versões das bibliotecas centrais (`numpy`, versões de metadados dos frameworks).
  - Modelo e VRAM da GPU alocada (`nvidia-smi`), além das variáveis da imagem do provedor (`COLAB_*`, `KAGGLE_*`).

<!--en:c11ca6a7-->
- **Consultar metadados sem importar:** ler `importlib.metadata.version("torch")` registra os frameworks instalados sem pagar os vários segundos de sobrecarga nem os efeitos colaterais de inicialização de GPU ao importar backends não utilizados.

<!--en:fd24ea34-->
::: {.slide title="Caminhos Portáveis, Segredos e Checkpointing Ótimo"}

<!--en:15560f06-->
[Durabilidade e Segurança]{.kicker}

<!--en:bae53399-->
- **Adaptador de caminhos e segredos:** direcione saídas automaticamente para `/kaggle/working`, `/content/drive` ou `Path.cwd()` e guarde tokens de API no gerenciador de segredos do provedor.

<!--en:cf7ab39f-->
- **Lei de checkpoints de Young ($\tau^* = \sqrt{2\delta M}$):** se salvar leva $\delta = 30\text{ s}$ e desconexões ocorrem a cada $M = 3\text{ h}$, salve um checkpoint a cada $\tau^* \approx 13.4\text{ min}$.

<!--en:3b6b8e04-->
::: {.slide title="Teste de Conceitos: Ambientes Efêmeros e Portabilidade"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:cc705585-->
Teste sua intuição em três cenários práticos de notebooks hospedados:

<!--en:348705b4-->
1. Você abre um notebook do D2L no Colab pelo botão do livro, passa duas horas resolvendo os exercícios e fecha a aba do navegador. Onde estão suas edições?

<!--en:652606f7-->
2. No Colab, você salva checkpoints do modelo em `/content/checkpoints/` a cada 15 minutos sem montar o Google Drive. A sessão atinge o limite de 12 horas. Quais checkpoints sobrevivem?

<!--en:e3fe0977-->
3. Em um kernel em que `import transformers` já foi executado, uma célula roda `!pip install transformers==4.57.0`. Por que `transformers.__version__` continua imprimindo `4.56.1`?

<!--en:557b98b6-->
**Respostas:**

<!--en:6d49edc6-->
1. **Em lugar nenhum — foram perdidas.** O Colab abre um ponteiro somente leitura para o GitHub. Para preservar edições, é preciso executar explicitamente **File $\to$ Save a copy in Drive** ou baixar o `.ipynb` antes de a sessão expirar.

<!--en:7e4b77df-->
2. **Nenhum.** `/content` é um disco temporário efêmero da VM que é excluído junto com o contêiner. No Colab, a rotina de salvamento deve verificar se `/content/drive` está montado (ou sincronizar com armazenamento externo) antes de iniciar uma execução longa.

<!--en:dea726bb-->
3. O Python mantém módulos importados em cache em `sys.modules`; modificar arquivos em `site-packages` no disco não recarrega objetos já residentes na RAM do kernel. É necessário reiniciar o kernel após alterações de pacotes.

<!--en:673b7436-->
::: {.slide title="Resumo: Engenharia de Notebooks Hospedados Portáveis"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:16df24f6-->
- **Salvar edições e verificar hardware:** copie imediatamente para o Drive os notebooks abertos via GitHub no Colab e verifique em código as propriedades da GPU alocada.

<!--en:101fef21-->
- **Configuração idempotente e registro de ambiente:** confira `find_spec` antes de instalar pacotes com versão fixada (reiniciando se já importados) e registre uma impressão digital do ambiente em JSON.

<!--en:bfe798b4-->
- **Checkpoints duráveis e segredos:** grave checkpoints no Drive montado ou em `/kaggle/working` no intervalo $\tau^* = \sqrt{2\delta M}$ e mantenha chaves de API no gerenciador de segredos do provedor.
