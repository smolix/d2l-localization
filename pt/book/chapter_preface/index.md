<!--en:3c0e38c7-->
# Prefácio

<!--en:468f88d3-->
## Prefácio à Segunda Edição

<!--en:4cd42ef5-->
Olhando para trás, a primeira edição parece ter sido escrita em outro mundo. Texto, imagens e código eram produzidos à mão, guias de estilo eram zelosamente aplicados pelos coautores e a adição de um novo framework exigia as mãos talentosas de especialistas, neste caso Anirudh Dagar (PyTorch e JAX) e Yuan Tang (TensorFlow). À medida que o livro ultrapassou 1000 páginas e atraiu centenas de issues no GitHub, PRs e comentários no Discourse, manter tudo atualizado tornou-se um trabalho em tempo integral. Em consequência, quando todos os autores seguiram para diferentes lugares, o livro permaneceu parado por meia década. Muitas de suas premissas, como código acessível, ensino por meio de exemplos e o formato baseado em notebooks, resistiram ao teste do tempo. Elas continuam tão atuais quanto eram em 2020. Aproximadamente metade de seu conteúdo envelheceu bem, enquanto outras partes foram desde então superadas por problemas, técnicas e aplicações muito mais empolgantes. Muito pouco do código, além do formato da biblioteca D2L, sobreviveu particularmente bem, já que assistimos a um progresso extraordinário no hardware e no ferramental de software associado.

<!--en:5da87d86-->
Duas coisas aconteceram em 2026 que me levaram a retomar este projeto e verificar se o D2L poderia ser “revitalizado”. Primeiro, recebi um pedido de uma editora grega perguntando se eu autorizaria a tradução e impressão do livro em grego. Isso me mostrou que, mesmo cinco anos depois de nossa última melhoria, o livro ainda tinha valor a ponto de alguém desejar imprimir uma edição genuinamente nova. Segundo, como todos vimos com o rápido avanço da IA agêntica, as ferramentas da Anthropic, da OpenAI e do Google tornaram drasticamente mais fácil realizar atualizações amplas e reparos que antes seriam inviáveis. Elas me permitiram atualizar o código para frameworks modernos, incorporar as issues e os PRs pendentes no GitHub, revisar os relatos de bugs e comentários nos tópicos do Discourse e verificar e corrigir a consistência entre código, texto, experimentos e matemática. A infraestrutura de publicação também foi modernizada: o livro agora usa [Quarto](https://quarto.org) e [uv](https://docs.astral.sh/uv/), e os fóruns de discussão estão hospedados nos próprios servidores do [Discourse](https://d2l.discourse.group). Contar com agentes também me permitiu garantir que todos os frameworks apresentem desempenho semelhante nos mesmos problemas, isto é, sem mais regressões de desempenho causadas por compilação JIT mal empregada, diferenças na inicialização, cronogramas de otimização distintos ou o uso de sementes aleatórias “mágicas”. Esse é um luxo ao qual não teríamos acesso antes, mas acredito que melhora significativamente a qualidade do ensino, pois demonstra as boas práticas de cada framework ao longo de todo o texto.

<!--en:5e8f780f-->
Paralelamente a essas atualizações de infraestrutura, o próprio conteúdo evoluiu substancialmente. Com mais de 3000 páginas em PDF, o livro deixou de caber em um único volume e agora está organizado em partes modulares. [Fundamentos](../chapter_basics/index.qmd) desenvolve as bases essenciais do aprendizado profundo e foi concebido como um material autocontido para um curso introdutório. [Tópicos Avançados](../chapter_advanced/index.qmd) leva você próximo ao estado da arte em diversas áreas, incluindo [otimização](../chapter_optimization/index.qmd), [modelos de espaço de estados](../chapter_recurrent-modern/index.qmd), [transformers](../chapter_transformers/index.qmd), [aprendizado por reforço](../chapter_reinforcement-learning/index.qmd), [GANs](../chapter_generative-adversarial-networks/index.qmd) e [modelos de difusão](../chapter_diffusion-models/index.qmd), sem aprofundar excessivamente nenhuma delas isoladamente. Ir a fundo em todas seria impossível diante da explosão de informação em cada um desses campos. [Matemática para Aprendizado Profundo](../chapter_mathematics-for-deep-learning/index.qmd) cresceu significativamente para cobrir mais sobre [difusão e fluxos](../chapter_mdl-dynamics/index.qmd), [teoria da informação](../chapter_mdl-information-theory/index.qmd) e [otimização](../chapter_mdl-optimization/index.qmd). Essa parte pode servir muito bem como livro-texto de um curso introdutório de matemática na área e ajuda a cobrir a base necessária que muitas vezes é subentendida na leitura de artigos científicos (ou de alguns capítulos deste livro). Agradeço a Rasool Fakoor pela contribuição dos capítulos de aprendizado por reforço e de difusão.

<!--en:2921bcf7-->
Muito trabalho ainda resta por fazer. A parte [Modelos de Linguagem](../chapter_language-models/index.qmd) ainda não foi escrita, e o livro ainda não cobre visão computacional moderna (a parte Modelos de Imagem foi mantida da primeira edição), computação gráfica, áudio, fala ou aprendizado semissupervisionado, tampouco oferece um tratamento detalhado de agentes. Com um pouco de tempo, muitos tokens e doses generosas de curadoria, estes últimos (os agentes) me ajudarão a concluir o primeiro (o livro). Isso também deverá ajudar a manter o livro atualizado sempre que novas descobertas científicas acontecerem e novas técnicas forem inventadas.

<!--en:12544c61-->
*Alex Smola, novembro de 2026*

<!--en:f8105d57-->
## Prefácio à Primeira Edição

<!--en:d55e23c5-->
Há apenas alguns anos, não existiam legiões de cientistas de aprendizado profundo desenvolvendo produtos e serviços inteligentes em grandes empresas e startups. Quando ingressamos na área, o aprendizado de máquina não estampava manchetes nos jornais diários. Nossos pais não faziam ideia do que era aprendizado de máquina, muito menos por que poderíamos preferi-lo a uma carreira em medicina ou direito. O aprendizado de máquina era uma disciplina acadêmica de horizontes abertos cuja relevância industrial se limitava a um conjunto restrito de aplicações do mundo real, incluindo reconhecimento de fala e visão computacional. Além disso, muitas dessas aplicações exigiam tanto conhecimento específico de domínio que frequentemente eram vistas como áreas inteiramente separadas, nas quais o aprendizado de máquina constituía apenas um pequeno componente. Naquela época, as redes neurais (predecessoras dos métodos de aprendizado profundo nos quais nos concentramos neste livro) eram em geral consideradas ultrapassadas.

<!--en:477fd141-->
Ainda assim, em apenas alguns anos, o aprendizado profundo pegou o mundo de surpresa, impulsionando rápidos avanços em campos tão diversos quanto visão computacional, processamento de linguagem natural, reconhecimento automático de fala, aprendizado por reforço e informática biomédica. Além disso, o sucesso do aprendizado profundo em tantas tarefas de interesse prático chegou até a catalisar desenvolvimentos na teoria do aprendizado de máquina e na estatística. Com esses avanços em mãos, hoje podemos construir carros que dirigem sozinhos com mais autonomia do que nunca (embora com menos autonomia do que algumas empresas gostariam que você acreditasse), sistemas de diálogo que depuram código fazendo perguntas de esclarecimento e agentes de software que derrotam os melhores jogadores humanos do mundo em jogos de tabuleiro como o Go, uma façanha antes considerada distante por décadas. Já hoje essas ferramentas exercem influência cada vez mais ampla na indústria e na sociedade, mudando a forma como filmes são produzidos e doenças são diagnosticadas e desempenhando um papel crescente nas ciências básicas — da astrofísica à modelagem climática, da previsão do tempo à biomedicina.

<!--en:7fd586dc-->
*Aston Zhang, Zach Lipton, Mu Li e Alex Smola, 2021*

<!--en:c9dfe567-->
## Sobre Este Livro

<!--en:6e4bdc5c-->
Este livro é nossa tentativa de tornar o aprendizado profundo acessível ensinando a você os *conceitos*, o *contexto* e o *código* em um só lugar.

<!--en:bc1c9331-->
### Um Único Meio Combinando Código, Matemática e HTML

<!--en:67f95cfd-->
Para que qualquer tecnologia de computação atinja todo o seu impacto, ela precisa ser bem compreendida, bem documentada e sustentada por ferramentas maduras e bem mantidas. As ideias centrais devem ser destiladas com clareza, minimizando o tempo necessário para atualizar novos profissionais. Bibliotecas maduras devem automatizar tarefas comuns, e código exemplar deve facilitar que profissionais modifiquem, apliquem e estendam modelos padrão conforme suas necessidades.

<!--en:d078b25b-->
As aplicações web dinâmicas oferecem um paralelo claro. Embora empresas como a Amazon tenham desenvolvido aplicações web bem-sucedidas orientadas a bancos de dados na década de 1990, o potencial mais amplo dessa tecnologia para apoiar empreendedores criativos só foi destravado quando surgiram frameworks web poderosos e bem documentados na década seguinte.

<!--en:765e3149-->
Concretizar o potencial do aprendizado profundo apresenta desafios únicos porque qualquer aplicação reúne diversas disciplinas. Aplicar aprendizado profundo exige compreender simultaneamente (i) a motivação para formular um problema de determinada maneira; (ii) a forma matemática de um dado modelo; (iii) os algoritmos de otimização que ajustam o modelo aos dados; (iv) os princípios estatísticos que nos dizem quando devemos esperar que nossos modelos generalizem para dados não vistos, juntamente com métodos práticos para certificar que eles de fato generalizaram; e (v) as técnicas de engenharia necessárias para treinar modelos com eficiência, contornando as armadilhas da computação numérica e extraindo o máximo do hardware disponível. Ensinar a capacidade crítica necessária para formular problemas, a matemática para resolvê-los e as ferramentas de software para implementar essas soluções em um único lugar é um desafio formidável. Nosso objetivo neste livro é oferecer um recurso unificado que leve rapidamente novos praticantes a um nível produtivo.

<!--en:d3a46cea-->
Quando iniciamos este projeto de livro, nenhum recurso único simultaneamente (i) permanecia atualizado, (ii) cobria a amplitude do aprendizado de máquina moderno com profundidade técnica suficiente e (iii) intercalava a exposição rigorosa esperada de um livro-texto com o código limpo e executável esperado de um tutorial prático. Encontrávamos muitos exemplos de código ilustrando como usar um framework específico de aprendizado profundo (por exemplo, cálculos básicos com matrizes no TensorFlow) ou como implementar arquiteturas específicas (como LeNet, AlexNet ou ResNet) espalhados por posts de blog e repositórios do GitHub. Contudo, esses exemplos tipicamente mostravam *como* implementar um método, deixando de fora *por que* certas escolhas algorítmicas de projeto eram feitas. Artigos interativos, como os publicados na [Distill](http://distill.pub) ou em blogs pessoais, exploravam visualmente tópicos selecionados, mas cobriam apenas cantos isolados da área e muitas vezes careciam de código complementar. Enquanto isso, os livros-texto de aprendizado profundo que haviam surgido (como :citet:`Goodfellow.Bengio.Courville.2016`, que oferece um panorama abrangente dos fundamentos do aprendizado profundo) não conectavam suas descrições matemáticas a implementações funcionais, deixando frequentemente os leitores sem saber como transpor a lacuna entre a teoria e o código. Além disso, recursos demais de aprendizado permaneciam trancados atrás das barreiras pagas de provedores comerciais de cursos.

<!--en:77f09e2d-->
Propusemo-nos a criar um recurso que (i) estivesse disponível gratuitamente para todos; (ii) oferecesse profundidade técnica suficiente para servir de trampolim rumo a tornar-se um cientista aplicado de aprendizado de máquina; (iii) incluísse código executável mostrando aos leitores *como* resolver problemas na prática; (iv) permitisse atualizações rápidas, tanto por nós quanto pela comunidade em geral; e (v) fosse complementado por um [fórum de discussão](https://d2l.discourse.group/c/5) voltado à troca interativa sobre detalhes técnicos e questões em aberto.

<!--en:2fdf61b3-->
Esses objetivos frequentemente entravam em conflito. Equações, teoremas e citações são mais bem escritos e diagramados em LaTeX. Código é expresso de modo mais natural em Python. E páginas web vivem nativamente em HTML e JavaScript. Além disso, queríamos que o conteúdo fosse igualmente acessível na forma de notebooks executáveis, livro impresso, PDF para baixar e site interativo. Como nenhum fluxo editorial existente atendia a todas essas exigências, construímos o nosso próprio (:numref:`sec_how_to_contribute`). Escolhemos o GitHub para hospedar o código-fonte e coordenar contribuições da comunidade; Markdown como formato único de origem mesclando prosa, equações e código, a partir do qual os notebooks Jupyter são gerados automaticamente; Quarto como nosso motor de renderização; e Discourse como nossa plataforma de discussão. Embora nenhum sistema seja perfeito, essas escolhas alcançam um equilíbrio eficaz entre demandas concorrentes. Acreditamos que *Dive into Deep Learning* tenha sido o primeiro livro publicado com um fluxo integrado desse tipo.

<!--en:27b0d331-->
### Aprendendo na Prática

<!--en:cdf06e42-->
Muitos livros-texto apresentam os conceitos em sucessão estrita, cobrindo cada tópico em detalhe exaustivo antes de avançar. Por exemplo, o clássico livro-texto de :citet:`Bishop.2006` trata cada assunto de maneira tão minuciosa que simplesmente chegar ao capítulo de regressão linear exige um investimento não trivial de esforço. Embora especialistas valorizem essa obra justamente por sua completude, tal estrutura limita sua acessibilidade como texto introdutório para iniciantes.

<!--en:6dc8f980-->
Neste livro, ensinamos a maioria dos conceitos *na hora certa*. Em outras palavras, você encontra novas ideias no exato momento em que elas são necessárias para atingir um objetivo concreto e prático. Embora dediquemos um breve capítulo inicial a preliminares essenciais como álgebra linear e probabilidade (e forneçamos um apêndice matemático abrangente para estudo mais aprofundado), queremos que você experimente a satisfação de treinar seu primeiro modelo funcional antes de se preocupar com teoria mais abstrata.

<!--en:2c6f7130-->
À parte alguns notebooks preliminares que oferecem um curso intensivo na base matemática fundamental, cada capítulo subsequente introduz um conjunto assimilável de novos conceitos ao lado de exemplos funcionais autocontidos em conjuntos reais de dados. Essa abordagem trouxe um desafio organizacional: alguns modelos poderiam logicamente ser agrupados em um único notebook, enquanto outras ideias são mais bem ensinadas executando vários modelos em sucessão. Ainda assim, seguir a política de *um exemplo funcional, um notebook* oferece uma grande vantagem prática: torna o mais simples possível iniciar seus próprios projetos de pesquisa ou engenharia construindo diretamente sobre nosso código. Basta copiar um notebook e começar a modificá-lo.

<!--en:9e130586-->
Ao longo de todo o livro, intercalamos código executável com fundamentação teórica conforme necessário. Como regra, preferimos colocar uma ferramenta em suas mãos antes de explicar cada detalhe de seu funcionamento, preenchendo a base mais profunda depois que você já a viu em ação. Por exemplo, utilizamos a *descida de gradiente estocástica* para treinar os primeiros modelos bem antes de analisarmos por que ela funciona de modo tão eficaz. Essa abordagem entrega aos praticantes as ferramentas necessárias para resolver problemas rapidamente, ao modesto custo de pedir que você confie em algumas de nossas escolhas pedagógicas pelo caminho.

<!--en:9087e740-->
Também ensinamos do zero os conceitos centrais do aprendizado profundo. Com frequência, abrimos o capô para examinar detalhes finos dos modelos que os frameworks modernos de aprendizado profundo normalmente ocultam do usuário. Isso aparece sobretudo nos capítulos fundamentais, nos quais queremos que você compreenda tudo o que acontece dentro de uma camada, de uma função de perda ou de um otimizador. Nesses casos, apresentamos regularmente duas implementações lado a lado: uma construída do zero com base apenas em operações básicas sobre tensores e diferenciação automática, e uma segunda versão concisa escrita com as APIs de alto nível de um framework de aprendizado profundo. Uma vez explicado como um componente funciona desde a base, passamos a usar sua implementação de alto nível do framework nos capítulos seguintes.

<!--en:02bb71cd-->
### Conteúdo e Estrutura

<!--en:c15a8c5a-->
O livro abre com três breves capítulos introdutórios: o :numref:`chap_installation` percorre a configuração de um ambiente para executar o código, o :numref:`chap_notation` resume nossas convenções matemáticas e o :numref:`chap_introduction` apresenta um panorama do aprendizado profundo. O restante do livro está organizado em sete partes, com as duas partes centrais — Fundamentos e Tópicos Avançados — mapeadas na :numref:`fig_book_org`.

<!--en:eb0b5fab-->
![Estrutura do livro. Uma seta de um capítulo para outro significa que o segundo se apoia no primeiro; a seta da parte Fundamentos para a parte Tópicos Avançados significa que cada capítulo avançado se apoia nos Fundamentos. As partes Modelos de Linguagem, Modelos de Imagem e Arquivo Histórico não são mostradas.](../img/front-book-org.svg)

<!--en:579bc886-->
![Estrutura do livro. Uma seta de um capítulo para outro significa que o segundo se apoia no primeiro; a seta da parte Fundamentos para a parte Tópicos Avançados significa que cada capítulo avançado se apoia nos Fundamentos. As partes Modelos de Linguagem, Modelos de Imagem e Arquivo Histórico não são mostradas.](../img/front-book-org-staging.svg)

<!--en:8d86b3f8-->
* **Fundamentos**.
No :numref:`chap_preliminaries`, colocamos você rapidamente a par dos pré-requisitos práticos para o aprendizado profundo aplicado: armazenar e manipular dados na forma de tensores, calcular derivadas automaticamente e raciocinar sobre probabilidade e incerteza. Em seguida, o :numref:`chap_regression` e o :numref:`chap_classification` ajustam modelos lineares aos dados e introduzem os três ingredientes básicos de quase todos os métodos deste livro: um modelo parametrizado, uma função de perda que mede seus erros e um algoritmo de otimização que reduz essa perda. O :numref:`chap_perceptrons` adiciona camadas ocultas para construir redes profundas e investiga por que modelos com tantos parâmetros ainda conseguem generalizar para dados novos. O :numref:`chap_computation` volta-se então à mecânica do software de aprendizado profundo: como modelos são montados a partir de módulos reutilizáveis, inicializados, salvos e acelerados em GPUs. Os três capítulos finais da parte incorporam a estrutura do domínio diretamente na arquitetura: as redes neurais convolucionais (CNNs) do :numref:`chap_cnn` e do :numref:`chap_modern_cnn` exploram as simetrias espaciais das imagens, enquanto os modelos recorrentes de sequências do :numref:`chap_rnn` capturam a ordem sequencial de textos e séries temporais. Os cinco primeiros capítulos são mais bem lidos em ordem; depois disso, os capítulos sobre imagens e sequências podem ser lidos independentemente um do outro.

<!--en:bd4cacde-->
* **Tópicos Avançados**.
Esses capítulos apoiam-se nas bases da parte Fundamentos para desenvolver as arquiteturas e os métodos de treinamento utilizados hoje na fronteira da área. Eles podem ser lidos em várias ordens, com as setas na :numref:`fig_book_org` indicando as dependências entre capítulos. Onde a parte Fundamentos trata otimizadores, cronogramas de taxa de aprendizado e tamanhos de lote sobretudo como receitas práticas, o :numref:`chap_optimization` examina por que eles funcionam e como precisam se adaptar conforme os modelos escalam. O :numref:`chap_attention` introduz mecanismos de *atenção*, que permitem a cada posição de uma sequência recuperar informação diretamente de qualquer outra posição, e o :numref:`chap_transformers` empilha essas camadas nas arquiteturas transformer que impulsionam os grandes modelos de linguagem modernos. O :numref:`chap_modern_rnn` revisita a recorrência por meio de modelos de espaço de estados, que mantêm um estado de tamanho fixo enquanto ainda treinam em paralelo ao longo de todas as posições de uma sequência. O :numref:`chap_performance` investiga o que limita a velocidade de um passo de treinamento em uma única GPU e em múltiplas GPUs, usando um transformer como exemplo recorrente. O :numref:`chap_reinforcement_learning` e o :numref:`chap_deep_rl` passam do aprendizado supervisionado para agentes que aprendem a partir de recompensas mediante interação com um ambiente, começando com problemas tabulares suficientemente pequenos para serem resolvidos de forma exata antes de escalar com redes neurais. Por fim, o :numref:`chap_gans` e o :numref:`chap_diffusion` abordam a modelagem generativa: sintetizar novos dados seja por meio de um jogo minimax entre um gerador e um discriminador, seja aprendendo a reverter iterativamente um processo de corrupção.

<!--en:75dc5fa1-->
* **Modelos de Linguagem e Modelos de Imagem**.
[A parte Modelos de Linguagem, atualmente em preparação, estenderá os métodos da parte Tópicos Avançados aos grandes modelos de linguagem modernos. Até que seus capítulos fiquem prontos, ela reúne os dois capítulos de processamento de linguagem natural da primeira edição: pré-treinamento de embeddings de palavras e BERT (:numref:`chap_nlp_pretrain`), e sua aplicação à análise de sentimentos e à inferência em linguagem natural (:numref:`chap_nlp_app`).]{.content-hidden when-profile="staging"}[A parte Modelos de Linguagem, atualmente em preparação, estende os métodos da parte Tópicos Avançados aos grandes modelos de linguagem modernos: codificadores, embeddings e recuperação (:numref:`chap_lm_encoders`), pré-treinamento (:numref:`chap_lm_pretraining`), ajuste fino (:numref:`chap_lm_finetuning`), alinhamento via preferências e recompensas verificáveis (:numref:`chap_lm_rl`), agentes (:numref:`chap_lm_agents`) e inferência eficiente em produção (:numref:`chap_lm_serving`).]{.content-visible when-profile="staging"} A parte Modelos de Imagem (:numref:`chap_cv`) cobre detecção de objetos, segmentação semântica e transferência neural de estilo; ela foi mantida da primeira edição e está prevista para uma futura reescrita.

<!--en:2f126fdd-->
* **Matemática para Aprendizado Profundo**.
Este apêndice desenvolve os fundamentos matemáticos subjacentes ao texto principal. Enquanto os capítulos principais enunciam cada resultado matemático ao lado de sua intuição, eles apontam para cá em busca de demonstrações completas, deduções e contexto mais profundo. O :numref:`chap_mdl-linear-algebra` cobre projeções geométricas, autodecomposições e a decomposição em valores singulares; o :numref:`chap_mdl-calculus` desenvolve derivadas de múltiplas variáveis, gradientes e a mecânica da diferenciação automática. O :numref:`chap_mdl-optimization` fornece as garantias teóricas por trás dos comportamentos empíricos observados no :numref:`chap_optimization`, como o motivo pelo qual a curvatura impõe um limite superior à taxa de aprendizado. O :numref:`chap_mdl-probability-statistics` cobre estimação estatística, inferência bayesiana e limites de generalização; o :numref:`chap_mdl-information-theory` explica o que a entropia cruzada mede e como distribuições de probabilidade podem ser comparadas por meio de divergências e transporte ótimo; e o :numref:`chap_mdl-dynamics` desenvolve as equações diferenciais e os processos estocásticos por trás dos modelos generativos baseados em difusão e fluxos. Leitores já familiarizados com um tópico podem pular seu capítulo ou usá-lo como referência; para todos os demais, o apêndice foi concebido para funcionar como um livro-texto introdutório autocontido.

<!--en:344d1818-->
* **Ferramentas para Aprendizado Profundo**.
O :numref:`chap_appendix_tools` aborda fluxos práticos de engenharia: executar os notebooks do livro localmente ou em ambientes hospedados na nuvem, selecionar e provisionar hardware de GPU, escalar o treinamento distribuído, servir modelos em produção e contribuir para este livro. Ele também traz a referência de API da biblioteca `d2l` (:numref:`sec_d2l`).

<!--en:3c985ab8-->
* **Arquivo Histórico**.
A parte final preserva capítulos da primeira edição que não são mais expandidos ativamente nesta edição, cobrindo processos gaussianos, otimização de hiperparâmetros e sistemas de recomendação (do :numref:`chap_gp` ao :numref:`chap_recsys`).

<!--en:96104f9f-->
### Código

<!--en:b3a3b264-->
A maioria das seções deste livro apresenta código executável. Acreditamos que muitas intuições essenciais em aprendizado profundo são mais bem desenvolvidas por meio da experimentação prática: ajustar o código em pequenos detalhes e observar como os resultados mudam. Idealmente, uma teoria matemática abrangente nos diria de antemão como cada ajuste de arquitetura ou de hiperparâmetro se comporta. Na prática, porém, quem trabalha com aprendizado profundo frequentemente precisa atuar à frente da teoria formal. Apesar do rápido progresso, explicações teóricas completas para a eficácia de muitas técnicas continuam elusivas: a matemática necessária para caracterizar redes altamente não lineares é desafiadora, a generalização muitas vezes depende de propriedades estruturais de dados reais que resistem a uma formalização simples e a investigação teórica sistemática sobre arquiteturas modernas ainda está alcançando as descobertas empíricas. À medida que a teoria do aprendizado profundo amadurecer, esperamos incorporar percepções formais mais profundas às futuras edições deste livro.

<!--en:c86f10a2-->
Nosso código é fornecido em até quatro frameworks de aprendizado profundo, cada um apresentado em sua própria aba interativa. A parte Fundamentos e o apêndice Matemática para Aprendizado Profundo são implementados em PyTorch, JAX, TensorFlow e MXNet, enquanto a parte Tópicos Avançados é implementada em PyTorch e JAX. O :numref:`chap_installation` ajuda você a escolher um framework e configurar um ambiente funcional. Todo notebook começa com uma célula padrão de importações compartilhadas, explicada na :numref:`sec_preamble`. Para manter o texto focado, exibimos essa célula de preâmbulo apenas uma vez lá, permitindo que as seções seguintes entrem direto no código relevante para o tema tratado.

<!--en:bb3d4b26-->
Para evitar repetir código padronizado ao longo dos capítulos, reunimos funções e classes reutilizáveis na leve biblioteca `d2l`. Em todo o livro, os blocos de código marcados com `#@save` (como funções auxiliares, classes base ou importações padrão) são definidos e explicados uma única vez no texto e simultaneamente salvos no pacote `d2l`, de modo que capítulos posteriores possam chamá-los diretamente via `d2l`. Uma listagem completa dessas funções e classes aparece na :numref:`sec_d2l`. O núcleo independente de framework da biblioteca `d2l` requer apenas as seguintes importações padrão do Python:

<!--en:4b9cff6b-->
Você está lendo a edição MXNet deste livro. Implementações em MXNet estão disponíveis para a parte Fundamentos e para o apêndice Matemática para Aprendizado Profundo. A parte Tópicos Avançados, iniciada no :numref:`chap_optimization`, é implementada em PyTorch e JAX, de modo que você pode alternar para qualquer uma dessas abas ao ler os capítulos avançados. Executamos o código MXNet usando a versão MXNet 2.0 fixada na configuração de ambiente do :numref:`chap_installation`; caso encontre incompatibilidades de versão, utilize esse ambiente fixado. O backend MXNet da biblioteca `d2l` adiciona as seguintes importações:

<!--en:d3fadea1-->
Você está lendo a edição PyTorch deste livro, que oferece implementações em todos os capítulos. Executamos o código usando a versão do PyTorch fixada na configuração de ambiente do :numref:`chap_installation`. Como os frameworks de aprendizado profundo evoluem rapidamente, recomendamos utilizar esse ambiente fixado caso você encontre incompatibilidades com uma versão mais recente. O backend PyTorch da biblioteca `d2l` adiciona as seguintes importações:

<!--en:6a407cc8-->
Você está lendo a edição TensorFlow deste livro. Implementações em TensorFlow estão disponíveis para a parte Fundamentos e para o apêndice Matemática para Aprendizado Profundo. A parte Tópicos Avançados, iniciada no :numref:`chap_optimization`, é implementada em PyTorch e JAX, de modo que você pode alternar para qualquer uma dessas abas ao ler os capítulos avançados. Executamos o código usando a versão do TensorFlow fixada na configuração de ambiente do :numref:`chap_installation`; como os frameworks de aprendizado profundo evoluem rapidamente, recomendamos utilizar esse ambiente fixado caso você encontre incompatibilidades com uma versão mais recente. O backend TensorFlow da biblioteca `d2l` adiciona as seguintes importações:

<!--en:25e699d6-->
Você está lendo a edição JAX deste livro, que oferece implementações para a parte Fundamentos, a parte Tópicos Avançados e o apêndice Matemática para Aprendizado Profundo. O JAX opera transformando funções numéricas puras em Python (diferenciando-as automaticamente, compilando-as e vetorizando-as). Ao longo de todo o livro, definimos modelos de redes neurais usando o módulo `nnx` do Flax e os treinamos com otimizadores do Optax. Executamos o código usando as versões do ecossistema JAX fixadas na configuração de ambiente do :numref:`chap_installation`; como essas bibliotecas evoluem rapidamente, recomendamos utilizar esse ambiente fixado caso você encontre incompatibilidades com uma versão mais recente. O backend JAX da biblioteca `d2l` adiciona as seguintes importações:

<!--en:3b7e757c-->
### Público-Alvo

<!--en:3d43c720-->
Este livro foi escrito para estudantes de graduação e pós-graduação, engenheiros de software e pesquisadores que desejam um domínio sólido e prático do aprendizado profundo moderno. Como desenvolvemos cada conceito desde a base, não é necessária experiência prévia em aprendizado profundo ou aprendizado de máquina. Explicar com rigor os métodos do aprendizado profundo requer tanto matemática quanto programação, embora suponhamos apenas uma base modesta em álgebra linear, cálculo, probabilidade e Python. Caso você precise revisar algum dos pré-requisitos matemáticos (ou queira explorar a teoria em maior profundidade), o apêndice [Matemática para Aprendizado Profundo](../chapter_mathematics-for-deep-learning/index.qmd) cobre quase toda a matemática utilizada neste livro. Nos capítulos principais, priorizamos consistentemente a intuição clara e as ideias centrais em relação à generalidade matemática formal.

<!--en:ab2899ee-->
Se você desejar ir ainda mais fundo nos fundamentos matemáticos, recomendamos calorosamente várias obras clássicas: *Linear Analysis*, de :citet:`Bollobas.1999`, cobre álgebra linear e análise funcional em profundidade; *All of Statistics* :cite:`Wasserman.2013` oferece uma introdução concisa e lúcida à inferência estatística; e o [livro-texto](https://www.amazon.com/Introduction-Probability-Chapman-Statistical-Science/dp/1138369918) e o [curso](https://projects.iq.harvard.edu/stat110/home) de Joe Blitzstein sobre probabilidade são joias pedagógicas. Por fim, se você está começando em Python, recomendamos percorrer um [Python tutorial](http://learnpython.org/) interativo antes de mergulhar no código.

<!--en:334b5836-->
### Notebooks, Site, GitHub e Fórum

<!--en:1cb5fffd-->
Todos os notebooks executáveis deste livro podem ser baixados no [site D2L.ai](https://d2l.ai) e em nosso [repositório no GitHub](https://github.com/smolix/d2l-neu). Também hospedamos um fórum ativo de discussão da comunidade em [d2l.discourse.group](https://d2l.discourse.group/c/5); sempre que tiver dúvidas sobre qualquer seção do livro, você encontrará um link direto para o tópico de discussão correspondente ao final do notebook.

<!--en:37aeb2c1-->
## Agradecimentos

<!--en:2ea4ef65-->
Temos uma dívida de gratidão com as centenas de colaboradores das edições em inglês e em chinês. Eles ajudaram a aprimorar o conteúdo e ofereceram feedback valioso. Este livro foi originalmente implementado tendo o MXNet como framework principal. Agradecemos a Anirudh Dagar e Yuan Tang por adaptarem a maior parte do código inicial em MXNet para implementações em PyTorch e TensorFlow, respectivamente. Desde julho de 2021, redesenhamos e reimplementamos este livro em PyTorch, MXNet e TensorFlow, escolhendo o PyTorch como framework principal. Agradecemos a Anirudh Dagar por adaptar a maior parte do código mais recente em PyTorch para implementações em JAX. Agradecemos a Gaosheng Wu, Liujun Hu, Ge Zhang e Jiehang Xie, da Baidu, por adaptarem a maior parte do código mais recente em PyTorch para implementações em PaddlePaddle na edição chinesa. Agradecemos a Shuai Zhang por integrar o estilo LaTeX da editora à geração do PDF.

<!--en:5a5a5764-->
No GitHub, agradecemos a cada colaborador da primeira edição por torná-la melhor para todos. Seus identificadores no GitHub ou nomes são (sem ordem específica):
alxnorden, avinashingit, bowen0701, brettkoonce, Chaitanya Prakash Bapat,
cryptonaut, Davide Fiocco, edgarroman, gkutiel, John Mitro, Liang Pu,
Rahul Agarwal, Mohamed Ali Jamaoui, Michael (Stu) Stewart, Mike Müller,
NRauschmayr, Prakhar Srivastav, sad-, sfermigier, Sheng Zha, sundeepteki,
topecongiro, tpdi, vermicelli, Vishaal Kapoor, Vishwesh Ravi Shrimali, YaYaB, Yuhong Chen,
Evgeniy Smirnov, lgov, Simon Corston-Oliver, Igor Dzreyev, Ha Nguyen, pmuens,
Andrei Lukovenko, senorcinco, vfdev-5, dsweet, Mohammad Mahdi Rahimi, Abhishek Gupta,
uwsd, DomKM, Lisa Oakley, Bowen Li, Aarush Ahuja, Prasanth Buddareddygari, brianhendee,
mani2106, mtn, lkevinzc, caojilin, Lakshya, Fiete Lüer, Surbhi Vijayvargeeya,
Muhyun Kim, dennismalmgren, adursun, Anirudh Dagar, liqingnz, Pedro Larroy,
lgov, ati-ozgur, Jun Wu, Matthias Blume, Lin Yuan, geogunow, Josh Gardner,
Maximilian Böther, Rakib Islam, Leonard Lausen, Abhinav Upadhyay, rongruosong,
Steve Sedlmeyer, Ruslan Baratov, Rafael Schlatter, liusy182, Giannis Pappas,
ati-ozgur, qbaza, dchoi77, Adam Gerson, Phuc Le, Mark Atwood, christabella, vn09,
Haibin Lin, jjangga0214, RichyChen, noelo, hansent, Giel Dops, dvincent1337, WhiteD3vil,
Peter Kulits, codypenta, joseppinilla, ahmaurya, karolszk, heytitle, Peter Goetz, rigtorp,
Tiep Vu, sfilip, mlxd, Kale-ab Tessera, Sanjar Adilov, MatteoFerrara, hsneto,
Katarzyna Biesialska, Gregory Bruss, Duy–Thanh Doan, paulaurel, graytowne, Duc Pham,
sl7423, Jaedong Hwang, Yida Wang, cys4, clhm, Jean Kaddour, austinmw, trebeljahr, tbaums,
Cuong V. Nguyen, pavelkomarov, vzlamal, NotAnotherSystem, J-Arun-Mani, jancio, eldarkurtic,
the-great-shazbot, doctorcolossus, gducharme, cclauss, Daniel-Mietchen, hoonose, biagiom,
abhinavsp0730, jonathanhrandall, ysraell, Nodar Okroshiashvili, UgurKap, Jiyang Kang,
StevenJokes, Tomer Kaftan, liweiwp, netyster, ypandya, NishantTharani, heiligerl, SportsTHU,
Hoa Nguyen, manuel-arno-korfmann-webentwicklung, aterzis-personal, nxby, Xiaoting He, Josiah Yoder,
mathresearch, mzz2017, jroberayalas, iluu, ghejc, BSharmi, vkramdev, simonwardjones, LakshKD,
TalNeoran, djliden, Nikhil95, Oren Barkan, guoweis, haozhu233, pratikhack, Yue Ying, tayfununal,
steinsag, charleybeller, Andrew Lumsdaine, Jiekui Zhang, Deepak Pathak, Florian Donhauser, Tim Gates,
Adriaan Tijsseling, Ron Medina, Gaurav Saha, Murat Semerci, Lei Mao, Levi McClenny, Joshua Broyde,
jake221, jonbally, zyhazwraith, Brian Pulfer, Nick Tomasino, Lefan Zhang, Hongshen Yang, Vinney Cavallo,
yuntai, Yuanxiang Zhu, amarazov, pasricha, Ben Greenawald, Shivam Upadhyay, Quanshangze Du, Biswajit Sahoo,
Parthe Pandit, Ishan Kumar, HomunculusK, Lane Schwartz, varadgunjal, Jason Wiener, Armin Gholampoor,
Shreshtha13, eigen-arnav, Hyeonggyu Kim, EmilyOng, Bálint Mucsányi, Chase DuBois, Juntian Tao,
Wenxiang Xu, Lifu Huang, filevich, quake2005, nils-werner, Yiming Li, Marsel Khisamutdinov,
Francesco “Fuma” Fumagalli, Peilin Sun, Vincent Gurgul, qingfengtommy, Janmey Shukla, Mo Shan,
Kaan Sancak, regob, AlexSauer, Gopalakrishna Ramachandra, Tobias Uelwer, Chao Wang, Tian Cao,
Nicolas Corthorn, akash5474, kxxt, zxydi1992, Jacob Britton, Shuangchi He, zhmou, krahets, Jie-Han Chen,
Atishay Garg, Marcel Flygare, adtygan, Nik Vaessen, bolded, Louis Schlessinger, Balaji Varatharajan,
atgctg, Kaixin Li, Victor Barbaros, Riccardo Musto, Elizabeth Ho, azimjonn, Guilherme Miotto, Alessandro Finamore,
Joji Joseph, Anthony Biel, Zeming Zhao, shjustinbaek, gab-chen, nantekoto, Yutaro Nishiyama, Oren Amsalem,
Tian-MaoMao, Amin Allahyar, Gijs van Tulder, Mikhail Berkov, iamorphen, Matthew Caseres, Andrew Walsh,
pggPL, RohanKarthikeyan, Ryan Choi e Likun Lei.

<!--en:0bec82b4-->
Agradecemos à Amazon Web Services, em especial a Wen-Ming Ye, George Karypis, Swami Sivasubramanian, Peter DeSantis, Adam Selipsky e Andrew Jassy, pelo generoso apoio na elaboração deste livro. Sem o tempo disponível, os recursos, as discussões com colegas e o incentivo contínuo, este livro não teria acontecido. Durante a preparação do livro para publicação, a Cambridge University Press ofereceu excelente suporte. Agradecemos ao nosso editor responsável David Tranah por sua ajuda e profissionalismo.

<!--en:dc84a00f-->
### Colaboradores da Segunda Edição

<!--en:3945e89f-->
Somos igualmente gratos aos numerosos membros da comunidade que relataram erratas, sugeriram esclarecimentos matemáticos e pedagógicos, corrigiram links quebrados e bugs de código ou contribuíram com pull requests no GitHub e no fórum de discussão ao longo dos últimos quatro anos, incluindo Abhishek Gupta (\@abhishek-gupta2707), Akshaya Bali (\@akshayabali), Alankrit (\@alankrit02), Alexhead (\@Alexhead), Amirhossein (\@amirhosein-mesbah), Andrey (\@v4lproik), Andrii Oriekhov (\@andriyor), Ankit Kumar Singh (\@ankitkumarsingh19091995), Ashwinpathak20 (\@ashwinpathak20), Avinash (\@avinashscs), Baptiste (\@baptiste-pasquier), Basti564 (\@Basti564), Berke (\@berkeoral), Bhavesh Laddagiri (\@bhaveshladdagiri), Bjoernenz (\@bjoernenz), Brian Bartoldson (\@bartoldson), Catalin (\@catalin-sipos), Chaitanya (\@chaitanyab2001), Cuong V. Nguyen (\@ncv), Daniel (\@dakenf), Daniel (\@dani2442), Danishjeet Singh (\@danishjeet), dark_master (\@Dark_Master), Dd3607 (\@Dd3607), Denis Kazakov (\@Denis-Kazakov), Dilip (\@DilipSCU), doc_karl (\@Doc_Karl), DomonkosNagy (\@DomonkosNagy), Dongryeol Lee (\@dongryeol-lee), Dr.rer.nat (\@Dr.rer.nat), Duc (\@nguyenduc1102), Ebad Sayed (\@ebadsayed), Elvis (\@elvisesp), Emmett (\@emmett9001), EnesBerkSak (\@EnesBerkSak), Eurus (\@Eurus-Holmes), Evan (\@evanmiller), Evgenii (\@kaiser179), Fardin (\@fardinabbasi), Fenilgandhi (\@fenilgandhi), Fredrick (\@FriskyFred), Fzyzcjy (\@fzyzcjy), Georgy (\@goshik92), Glenn (\@glennmatlin), GoodMan (\@GoodMan666), Hannes (\@hannesdornbusch), Haocong Wang (\@HaocongWang), HappyB1rd (\@HappyB1rd), Harsh (\@Harsh8604), HenryJia (\@HenryJia), Himanshu (\@himanshurawlani), HyeongjinKim (\@HyeongjinKim), Inaki (\@InakiLPP), James (\@james-Howard), Jayanth (\@jayanthjayanth), Jcbl1 (\@jcbl1), Jiawei He (\@h-jiawei), Jinyang (\@jinyangyuan), Joe (\@joekakone), Jon (\@jontonsoup4), Jonathan (\@JonathanRayner), Juanlu (\@Juanlu001), Juha (\@kamiju), kishan_kc (\@Kishan_KC), L. Jia (\@L.Jia), Legin (\@Legin2022), Lieven (\@lievengovaerts), Lin (\@Lin13579), Lockon (\@Lockon007), Lorenzoh (\@lorenzoh), Luohao (\@luohao-brian), Mahmood (\@mahmood-taghavi), Manimaran (\@Manimaran-T), Marc (\@MarcBresson), Mark (\@Mark1001), Martin (\@mjirik), Matthieu (\@matthieubulte), Mhamed (\@mhamedbenhadj), Michael (\@michael-fonder), Mieszko (\@Mieszko4), Minato (\@Minato-namikaze), Moises (\@moises-b2), MrDiver (\@MrDiver), Noam (\@noamgot), Notplus (\@notplus), OvO (\@OvO), Pan (\@pan-x-c), Phumtawan (\@Phumtawan), Piotrek (\@piotrek-k), prajwal_pitlehra (\@Prajwal_Pitlehra), Qaq (\@qaq), Ranis (\@ranisalt), Robert (\@robert-abc), Saketh (\@sakethram), Sam (\@SamFancher), Satvik (\@Satvik-Garg), Sepehr (\@sepehr-gh), Sepehr (\@sepehrnoey), Shichao (\@shichaoy), Shiva (\@shiva-sankaran), Smsxgz (\@smsxgz), Sravan (\@sravan-s), Stest2012 (\@stest2012), Tirth (\@Tirth27), Tushar (\@tusharmaurya), Verify (\@verify-code), Victor (\@victor-iyi), Wj (\@wj-Mcat), Xinyu (\@xinyu-dev) e Yibo (\@yibotongxue).

<!--en:dcd4d01d-->
Agradecemos também aos seguintes leitores por seu engajamento ativo, feedback e discussões técnicas no fórum e no repositório:

<!--en:51702d68-->
Amritansh (\@Amritansh), Angad (\@Angad_Sandhu), anh_tuan_bui (\@Anh_Tuan_Bui), arijit_das (\@Arijit_Das), Artyom (\@artyompal), carlos_arriaga (\@Carlos_Arriaga), Daniel, David (\@d_c), Fan (\@Fan_Gu), Hanker (\@Hanker), Igor (\@igormorgado), Jeet (\@Jeet), Jonathan (\@jonathan-code-r), mahmoud_taha (\@Mahmoud_Taha), Marios (\@marios_g), Mark (\@Mark_Hall), max_ah (\@Max_Ah), Maxe (\@Maxe), Mugen (\@Mugen), Nishant (\@Nishant_Thakur), Porter (\@Porter), Raj (\@Raj), Rling (\@Rling) e Sansui (\@Sansui).

<!--en:dda32b61-->
[Discussões](https://d2l.discourse.group/t/18)

<!--en:db81ad28-->
[Discussões](https://d2l.discourse.group/t/20)

<!--en:dedd2dcd-->
[Discussões](https://d2l.discourse.group/t/186)

<!--en:ef35fe23-->
[Discussões](https://d2l.discourse.group/t/17963)

<!--en:473ac740-->
::: {.slide title="A Base de Código do D2L"}

<!--en:e6227312-->
Os notebooks do D2L utilizam importações compartilhadas e funções auxiliares do pacote `d2l`. Os blocos marcados com `#@save` são exportados para lá a fim de que notebooks posteriores possam se concentrar nos modelos em vez de repetir código de configuração. O cabeçalho da biblioteca nada mais é do que um conjunto de importações, com o módulo associado ao nome `d2l`:

<!--en:2cd285c2-->
::: {.slide title="Importações Específicas de Framework"}

<!--en:c01956d1-->
Cada aba de backend importa a biblioteca de tensores, as camadas de redes neurais, as transformações de dados e os utilitários usados ao longo do livro. O namespace público `d2l` permanece consistente enquanto a implementação muda conforme a aba.

<!--en:6a7286e9-->
::: {.slide title="Como Ler os Notebooks Seguintes"}

<!--en:7b48f6d3-->
- `#@save` significa que o código passa a integrar a biblioteca reutilizável `d2l`.

<!--en:761e50f3-->
- `#@tab` marca código específico de backend para MXNet, PyTorch, TensorFlow ou JAX.

<!--en:1af7d3e0-->
- A maioria dos capítulos ensina algoritmos; este prefácio explica de onde vêm os nomes e as importações compartilhados.
