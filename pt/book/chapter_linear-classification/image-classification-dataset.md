<!--en:b7e57356-->
# Dados de Classificação de Imagens

<!--en:58c1a818-->
Para treinar e testar a regressão softmax, precisamos de um benchmark de classificação de imagens suficientemente rico para separar modelos fracos de modelos fortes, mas compacto o bastante para treinar em segundos dentro de um notebook interativo. O clássico conjunto de dígitos manuscritos [MNIST](https://en.wikipedia.org/wiki/MNIST_database) :cite:`LeCun.Bottou.Bengio.ea.1998` ($70{,}000$ imagens em tons de cinza de $28 \times 28$ distribuídas em 10 classes de dígitos) foi um marco na década de 1990, mas hoje até modelos triviais superam $97\%$ de acurácia e redes convolucionais passam de $99\%$, deixando quase nenhuma margem para observar melhorias arquiteturais em ação. No extremo oposto, o ImageNet :cite:`Deng.Dong.Socher.ea.2009` ($1.2$ milhão de fotos coloridas em $1{,}000$ categorias) exige horas de computação em GPU por execução.

<!--en:8e26b233-->
O *Fashion-MNIST* :cite:`Xiao.Rasul.Vollgraf.2017` atinge o ponto ideal: mantém o formato compacto do MNIST ($60{,}000$ imagens de treinamento e $10{,}000$ de teste em tons de cinza de tamanho $28 \times 28$ em $10$ classes balanceadas), substituindo dígitos por peças de vestuário (camiseta, calça, pulôver, vestido, casaco, sandália, camisa, tênis, bolsa e bota de cano curto). No Fashion-MNIST, a regressão softmax linear atinge cerca de $83\%$ de acurácia, enquanto redes convolucionais ultrapassam $90\%$. Nesta seção, construímos a classe `FashionMNIST(d2l.DataModule)` que alimentará nossos classificadores de imagens ao longo dos próximos vários capítulos.

<!--en:b17ecc77-->
## Carregando o Conjunto de Dados

<!--en:176884aa-->
O Fashion-MNIST contém $6{,}000$ imagens de treinamento e $1{,}000$ imagens de teste para cada uma de suas $10$ categorias de vestuário ($60{,}000$ e $10{,}000$ no total), armazenadas como inteiros sem sinal de 8 bits em $[0, 255]$ ($0$ = fundo escuro). Seguindo nosso projeto orientado a objetos (:numref:`sec_oo-design`), `FashionMNIST` herda de `d2l.DataModule` e aceita `batch_size` e uma tupla opcional `resize` de redimensionamento espacial (com padrão $(28, 28)$):

<!--en:87d23308-->
`torchvision.datasets.FashionMNIST` baixa o conjunto de dados e mantém todas as imagens de uma divisão em um único tensor `uint8`. O carregador de dados que definimos abaixo lê esse tensor e converte minilotes inteiros de uma só vez. O fluxo `transforms.Compose` redimensiona uma imagem e reescala as intensidades de seus pixels para um tensor float32 em $[0, 1]$. Ele é aplicado sempre que indexamos o conjunto de dados diretamente, como em `data.train[i]`, ou passamos `data.train` para um carregador próprio.

<!--en:ec960caa-->
Como o utilitário interno de Fashion-MNIST do Gluon usa uma divisão não padronizada entre treinamento e teste, `FashionMNIST.read` baixa e analisa diretamente os arquivos binários IDX oficiais compactados com gzip (pulando o cabeçalho de imagens de 16 bytes e o cabeçalho de rótulos de 8 bytes), e `to_dataset` reescala os pixels para float32 em $[0, 1]$.

<!--en:39dafe97-->
`tf.keras.datasets.fashion_mnist.load_data()` retorna as divisões oficiais de treinamento e de teste como arrays NumPy `(images, labels)`.

<!--en:34e29cd6-->
Vamos instanciar o conjunto de dados e verificar o tamanho de cada divisão.

<!--en:6bf891a9-->
Como o Fashion-MNIST é distribuído com apenas duas divisões, usamos a divisão de teste de $10{,}000$ imagens como conjunto de validação durante o treinamento (analisamos o efeito estatístico da avaliação repetida no conjunto de teste na :numref:`chap_classification_generalization`). Vamos também anexar `text_labels` para traduzir os índices inteiros de classe $0, \ldots, 9$ em nomes legíveis de peças de roupa:

<!--en:c7bbce38-->
## Lendo Minilotes

<!--en:246f68c9-->
Nos frameworks de aprendizado profundo, cada imagem de um minilote de tamanho $n$ com $c$ canais ($c = 1$ para tons de cinza, $c = 3$ para cores RGB), altura $h$ e largura $w$ é armazenada seja na disposição *canais primeiro* $(n, c, h, w)$, seja na disposição *canais por último* $(n, h, w, c)$, conforme o framework.

<!--en:78e754d8-->
O MXNet armazena imagens na disposição canais primeiro $(n, c, h, w)$.

<!--en:81fbd3bc-->
O PyTorch armazena imagens na disposição canais primeiro $(n, c, h, w)$.

<!--en:2becfc30-->
O TensorFlow armazena imagens na disposição canais por último $(n, h, w, c)$.

<!--en:3977e682-->
O JAX armazena imagens na disposição canais por último $(n, h, w, c)$. Encapsulamos `tf.data.Dataset` em uma classe auxiliar leve `TensorFlowDataLoader` que expõe `.as_numpy_iterator()` e `__len__`, de modo que cada época produza minilotes NumPy diretamente:

<!--en:8b8388c8-->
Agora anexamos `get_dataloader(self, train)` a `FashionMNIST`, encapsulando o carregador de dados nativo do framework para que ele reembaralhe a divisão de treinamento a cada época e retenha o minilote parcial final ($60{,}000 = 937 \times 64 + 32$), visitando cada imagem uma vez por época:

<!--en:14da29fe-->
Uma função auxiliar `batchify` redimensiona cada minilote à medida que o carregador o lê.

<!--en:c7d69d37-->
Uma função auxiliar `batchify` reescala cada minilote para float32 em $[0, 1]$ e o redimensiona à medida que o carregador o lê. Uma única operação sobre um minilote inteiro é muito mais barata do que uma operação separada para cada imagem, razão pela qual o carregador não passa pela transformação individual por imagem.

<!--en:bf3b82c3-->
Vamos buscar um minilote `(X, y)` de `train_dataloader()` e inspecionar tanto a disposição de uma única imagem quanto as formas e os tipos de dados dos tensores do minilote completo:

<!--en:e7d36e8d-->
Empilhar exemplos em um minilote acrescenta um eixo inicial de lote às imagens, enquanto os rótulos chegam como um vetor unidimensional com um elemento por imagem.

<!--en:c4629ba6-->
Com $64 \times 28 \times 28 \times 4 \approx 200\textrm{ KB}$ por minilote (e $\sim 190\textrm{ MB}$ para todas as $60{,}000$ imagens de treinamento em float32), todo o conjunto de dados cabe folgadamente na memória RAM. Ainda assim, medir o desempenho do carregador de dados isoladamente — cronometrando uma passagem completa sobre `train_dataloader()` sem nenhum modelo acoplado — é um hábito vital, pois nenhuma época de treinamento pode rodar mais rápido do que seu fluxo de dados.

<!--en:2683844a-->
## Inspecionando as Imagens

<!--en:60b66265-->
Inspecione sempre visualmente uma amostra de imagens rotuladas antes de treinar qualquer modelo: rótulos desalinhados, intensidades invertidas ou uma remodelagem embaralhada arruinarão o treinamento sem disparar erros de execução. Anexamos um método `visualize` a `FashionMNIST` que descarta o eixo unitário de canal e traça uma grade de imagens em tons de cinza intituladas com seus rótulos textuais:

<!--en:a6c48d84-->
Vamos exibir as três primeiras imagens de validação de cada classe, uma coluna por categoria, aproveitando o fato de que o carregador de validação sempre retorna as imagens em ordem determinística:

<!--en:1dc92377-->
Até uma rápida inspeção visual já antecipa o desafio que aguarda nosso classificador linear: calças e bolsas têm silhuetas inconfundíveis, sandálias/tênis/botas de cano curto formam um grupo distinto de calçados, e as quatro peças superiores (camiseta, pulôver, casaco e camisa) compartilham quase o mesmo contorno retangular do tronco, diferindo apenas em detalhes sutis de gola, manga e botões que a resolução $28 \times 28$ mal consegue distinguir.

<!--en:30ac03ff-->
## Resumo

<!--en:4ff99acb-->
O Fashion-MNIST fornece $60{,}000$ imagens de treinamento e $10{,}000$ de teste em tons de cinza de tamanho $28 \times 28$ distribuídas em $10$ categorias balanceadas de vestuário, sendo rico o suficiente para separar modelos lineares ($\sim 83\%$) de redes convolucionais ($>90\%$) e pequeno o bastante para treinar em segundos. Nosso fluxo `FashionMNIST(d2l.DataModule)` reescala pixels brutos `uint8` para `float32` em $[0, 1]$, oferece redimensionamento espacial opcional e entrega minilotes reembaralhados ao lado de rótulos inteiros na disposição de canais nativa de cada framework. Medir a vazão do carregador isoladamente estabelece um limite inferior para o tempo por época, e inspecionar uma galeria rotulada captura discrepâncias silenciosas de forma ou de rótulos antes do início do treinamento.

<!--en:2294243a-->
## Exercícios

<!--en:1e747f1f-->
1. [code] **Médias das classes.** Calcule a imagem média de cada classe sobre o conjunto de treinamento e exiba as dez médias como uma grade de imagens.
    1. Calcule a distância euclidiana entre cada par de médias de classes e apresente as distâncias em uma tabela $10 \times 10$. Quais pares estão mais próximos e qual classe está mais distante de todas as demais?
    1. Preveja a partir da tabela quais classes um classificador linear confundirá com mais frequência e quais quase nunca confundirá. Guarde sua previsão; a :numref:`sec_softmax_scratch` calcula a resposta.
    1. Cite um par de classes que uma pessoa distingue facilmente embora suas médias sejam próximas, e indique quais pixels carregam a diferença.

<!--en:b30b2618-->
2. [code] **Vazão do carregador.** O tempo de uma passagem sobre o conjunto de treinamento depende do tamanho do minilote e de quanto do fluxo roda em paralelo.
    1. Cronometre uma passagem completa de `train_dataloader` para `FashionMNIST` construído com `batch_size` igual a 1, 16, 64, 256 e 1024, e trace a vazão em imagens por segundo contra `batch_size`. Explique a forma da curva em termos da sobrecarga por lote e do trabalho por imagem.
    1. O fluxo `tf.data` em `get_dataloader` não usa o atributo `num_workers` de `DataModule`; seu paralelismo é definido por estágio. Cronometre uma passagem tal como está escrito e, depois, com `num_parallel_calls=tf.data.AUTOTUNE` na chamada `map` e um `.prefetch(tf.data.AUTOTUNE)` ao final. Indique em que condições aumentar o paralelismo deixa de ajudar.

<!--en:b30b2618-2-->
2. [code] **Vazão do carregador.** O tempo de uma passagem sobre o conjunto de treinamento depende do tamanho do minilote e de quanto do fluxo roda em paralelo.
    1. Cronometre uma passagem completa de `train_dataloader` para `FashionMNIST` construído com `batch_size` igual a 1, 16, 64, 256 e 1024, e trace a vazão em imagens por segundo contra `batch_size`. Explique a forma da curva em termos da sobrecarga por lote e do trabalho por imagem.
    1. O fluxo `tf.data` em `get_dataloader` não usa o atributo `num_workers` de `DataModule`; seu paralelismo é definido por estágio. Cronometre uma passagem tal como está escrito e, depois, com `num_parallel_calls=tf.data.AUTOTUNE` na chamada `map` e um `.prefetch(tf.data.AUTOTUNE)` ao final. Indique em que condições aumentar o paralelismo deixa de ajudar.

<!--en:2c202c24-->
2. [code] **Vazão do carregador.** O tempo de uma passagem sobre o conjunto de treinamento depende do tamanho do minilote e do tamanho das imagens entregues pelo carregador.
    1. Cronometre uma passagem completa de `train_dataloader` para `FashionMNIST` construído com `batch_size` igual a 1, 16, 64, 256 e 1024, e trace a vazão em imagens por segundo contra `batch_size`. Explique a forma da curva em termos da sobrecarga por lote e do trabalho por imagem.
    1. `batchify` redimensiona cada minilote à medida que o carregador o lê. Cronometre uma passagem de `train_dataloader` para `FashionMNIST(resize=(s, s))` com $s$ = 28, 56, 112 e 224, e trace o tempo contra o número de pixels por imagem. Que parcela do tempo cresce com o número de pixels e qual não cresce?

<!--en:834d5fa5-->
3. [code] **Sobreamostragem e modelos lineares.** ● Trate o redimensionamento de $28 \times 28$ para $32 \times 32$ como uma aplicação linear $\mathbf{x}' = \mathbf{A}\mathbf{x}$ dos 784 pixels originais para os 1024 pixels redimensionados, em que as colunas de $\mathbf{A} \in \mathbb{R}^{1024 \times 784}$ são linearmente independentes.
    1. Mostre que a regressão softmax sobre $\mathbf{x}'$ representa exatamente os mesmos classificadores que a regressão softmax sobre $\mathbf{x}$.
    1. Após a :numref:`sec_softmax_scratch`, treine `SoftmaxRegressionScratch` em dados de `FashionMNIST()` e de `FashionMNIST(resize=(32, 32))`, com `num_inputs` definido como o número de pixels por imagem. Compare as acurácias de validação e explique qualquer diferença à luz do item anterior.

<!--en:303e9696-->
[Discussões](https://d2l.discourse.group/t/48)

<!--en:8ea5b6a1-->
[Discussões](https://d2l.discourse.group/t/49)

<!--en:e3e1e385-->
[Discussões](https://d2l.discourse.group/t/224)

<!--en:2445e033-->
[Discussões](https://d2l.discourse.group/t/17980)

<!--en:654df33f-->
O Conjunto de Dados de Classificação de Imagens: Fashion-MNIST e Fluxos de Dados<br>**benchmark Fashion-MNIST · API `DataModule` · disposições de tensores · carregadores de minilotes · vazão do fluxo · depuração visual**

<!--en:242af7f7-->
::: {.slide title="Por Que o Fashion-MNIST É Nosso Benchmark Contínuo de Visão"}

<!--en:fb220909-->
[Seleção de Benchmark]{.kicker}

<!--en:6bcee1fe-->
Um benchmark eficaz de desenvolvimento deve separar modelos fracos de arquiteturas fortes cabendo na memória e treinando em segundos:

<!--en:a5a1209d-->
- **O MNIST (1998) é fácil demais:** modelos lineares atingem $\approx 92\%$ e pequenas CNNs superam $99\%$, deixando quase nenhuma margem para testar novas ideias.

<!--en:5ee54d1d-->
- **O ImageNet-1K (ILSVRC-2012) é pesado demais:** $1.2\text{M}$ fotos coloridas em $1{,}000$ classes exigem horas de computação em múltiplas GPUs por experimento.

<!--en:95042594-->
- **O Fashion-MNIST (2017) acerta o ponto ideal:** substituto direto com $70{,}000$ imagens ($28\times 28$), no qual a regressão softmax linear atinge $\sim 83\%$ e CNNs superam $90\%$.

<!--en:1f31cb57-->
::: {.slide title="Dez Categorias Balanceadas de Vestuário"}

<!--en:bf1f79d1-->
[Taxonomia das Classes]{.kicker}

<!--en:4365e2e5-->
O Fashion-MNIST contém $6{,}000$ imagens de treinamento e $1{,}000$ de teste para cada uma das $q = 10$ categorias de vestuário (índices baseados em $0$, de $0, \ldots, 9$):

<!--en:28263c77-->
- **Grupos de silhueta:** $4$ peças superiores retangulares (`0, 2, 4, 6`), $3$ itens de calçado (`5, 7, 9`) e $3$ formas distintas (`1` calça, `3` vestido, `8` bolsa).

<!--en:eebb18ff-->
::: {.slide title="Encapsulando o Fashion-MNIST em um DataModule"}

<!--en:ab1af787-->
[Fluxo de Dados Orientado a Objetos]{.kicker}

<!--en:c905e05f-->
`FashionMNIST` herda de `d2l.DataModule`; `resize=(h, w)` altera a resolução sem novo código de treinamento:

<!--en:daa6aa4a-->
::: {.slide title="Reescalonando Pixels no Módulo de Dados"}

<!--en:ab1af787-2-->
[Fluxo de Dados Orientado a Objetos]{.kicker}

<!--en:5e2e9ef9-->
- **Normalização antes do modelo:** pixels brutos de 8 bits (`uint8` em $[0, 255]$, fundo escuro $= 0$) são reescalonados para `float32` em $[0, 1]$ antes que um minilote deixe o carregador.

<!--en:a3dc4c9b-->
- **Um único lugar para alterar:** como o reescalonamento vive no `DataModule`, todo modelo que carrega o Fashion-MNIST recebe as mesmas entradas em $[0, 1]$.

<!--en:5d22d1a4-->
::: {.slide title="Verificando as Divisões Oficiais de Treinamento e Validação"}

<!--en:7b706305-->
[Divisões do Conjunto de Dados e Armadilhas]{.kicker}

<!--en:b7b0ad97-->
Instanciar `FashionMNIST()` carrega na memória a divisão oficial de treinamento com $60{,}000$ imagens e a divisão de avaliação com $10{,}000$ imagens:

<!--en:aa5474af-->
- **Consumo compacto de memória:** a $784$ pixels/imagem, $60{,}000$ imagens de treinamento ocupam $\approx 47\text{ MB}$ em `uint8` ou $\approx 188\text{ MB}$ em `float32`.

<!--en:d75004c7-->
- **Ressalva sobre reúso do teste:** como o Fashion-MNIST traz apenas duas divisões, `data.val` usa a divisão de teste de $10\text{k}$ imagens (a §{chap_classification_generalization} quantifica a inflação pelo reúso).

<!--en:0c406a0a-->
::: {.slide title="Por Que o MXNet Lê Diretamente os Arquivos Brutos IDX" only="mxnet"}

<!--en:2e837f54-->
[Reprodutibilidade Entre Frameworks]{.kicker}

<!--en:8ca07960-->
Por que o MXNet analisa diretamente os arquivos oficiais `*-ubyte.gz` em vez de chamar `gluon.data.vision.FashionMNIST`?

<!--en:2b5cce62-->
- **Divisão não padronizada no utilitário do Gluon:** o utilitário interno do Gluon retira cerca de $80\%$ de suas $10{,}000$ imagens de “teste” da divisão publicada de **treinamento**.

<!--en:392e5ab8-->
- **Comparabilidade entre frameworks:** analisar diretamente os arquivos binários IDX oficiais (pulando o cabeçalho de imagens de $16$ bytes e o cabeçalho de rótulos de $8$ bytes) garante divisões idênticas de $60\text{k} + 10\text{k}$ em todos os frameworks.

<!--en:75dae6bc-->
::: {.slide title="Construindo o Carregador de Minilotes"}

<!--en:072b7a25-->
[Embaralhamento e Agrupamento em Lotes]{.kicker}

<!--en:03c4cfa2-->
O método `get_dataloader(train)` encapsula o conjunto de dados em um carregador iterável de minilotes:

<!--en:4e70ebd1-->
::: {.slide title="Reembaralhamento por Época e o Lote Final Curto"}

<!--en:072b7a25-2-->
[Embaralhamento e Agrupamento em Lotes]{.kicker}

<!--en:b613bdf8-->
- **Reembaralhamento por época (`shuffle=train`):** o treinamento reembaralha todos os $60{,}000$ índices a cada época; a validação percorre em ordem determinística.

<!--en:c61d2324-->
- **Retendo o minilote final curto:** com `batch_size=64`, $60{,}000 = 937 \times 64 + 32$ produz $938$ lotes por época com zero exemplos descartados.

<!--en:3ab9e463-->
::: {.slide title="Disposições de Imagem: Canais Primeiro vs. por Último" only="pytorch,mxnet"}

<!--en:89169841-->
[Convenções de Tensores nos Frameworks]{.kicker}

<!--en:c59b6981-->
Uma única imagem em tons de cinza ($c = 1$, $h = 28$, $w = 28$) é armazenada como um tensor 3D cuja posição do eixo de canais depende do framework:

<!--en:2017e56d-->
- **Canais primeiro $(c, h, w) = (1, 28, 28)$:** este framework coloca o eixo de canais primeiro (`NCHW` em um minilote).

<!--en:5f8d4a20-->
- **A outra convenção:** canais por último $(h, w, c)$ (`NHWC`) armazena juntos os canais de cada pixel; ambas se achatam nas mesmas $784$ características.

<!--en:79ff072e-->
::: {.slide title="Disposições de Imagem: Canais Primeiro vs. por Último" only="tensorflow,jax"}

<!--en:89169841-2-->
[Convenções de Tensores nos Frameworks]{.kicker}

<!--en:c59b6981-2-->
Uma única imagem em tons de cinza ($c = 1$, $h = 28$, $w = 28$) é armazenada como um tensor 3D cuja posição do eixo de canais depende do framework:

<!--en:5297f67f-->
- **Canais por último $(h, w, c) = (28, 28, 1)$:** este framework coloca o eixo de canais por último (`NHWC` em um minilote).

<!--en:ee88cca1-->
- **A outra convenção:** canais primeiro $(c, h, w)$ (`NCHW`) armazena cada canal como um plano contíguo; ambas se achatam nas mesmas $784$ características.

<!--en:45502e6e-->
::: {.slide title="Inspecionando um Minilote Completo de Imagens e Rótulos"}

<!--en:250b91a1-->
[Tensores 4D de Imagens e Vetores 1D de Rótulos]{.kicker}

<!--en:dfc87e63-->
Empilhar $n = 64$ imagens acrescenta um eixo inicial de lote a `X` e o pareia com um vetor inteiro 1D `y`:

<!--en:ec5ae56b-->
- **Tamanho do minilote:** $64 \times 1 \times 28 \times 28 \times 4\text{ B} \approx 200\text{ KB}$ ($\approx 803\text{ KB}$ em $n = 256$).

<!--en:76a108cb-->
- **Achatamento para modelos lineares:** remodelar `X` para `(-1, 784)` produz $\mathbf{X} \in \mathbb{R}^{n \times 784}$ tanto em `NCHW` quanto em `NHWC`.

<!--en:6778a1a6-->
::: {.slide title="Medindo a Vazão do Carregador Isoladamente"}

<!--en:be6df23a-->
[Análise de Gargalos de Sistemas]{.kicker}

<!--en:0e92e41a-->
Antes de acoplar qualquer rede neural, cronometre sempre uma passagem completa sobre `train_dataloader()` isoladamente:

<!--en:88677add-->
- **Limite inferior rígido para o tempo por época:** como o carregamento de dados e a execução do modelo formam um fluxo produtor–consumidor, nenhuma época de treinamento pode rodar mais rápido do que o carregador de dados sozinho.

<!--en:531fcaa9-->
::: {.slide title="Diagnosticando Gargalos no Fluxo de Dados"}

<!--en:4449fc1d-->
[Sobreposição Produtor–Consumidor]{.kicker}

<!--en:ade3b69c-->
Quando processos auxiliares em CPU pré-carregam em segundo plano o lote $b + 1$ enquanto a GPU computa o lote $b$, o tempo real por época obedece a:

<!--en:432b519e-->
- **Tamanhos de lote pequenos ($n = 1$ ou $16$):** a sobrecarga de despacho em Python por lote domina (`T_load >> T_compute`), deixando a GPU ociosa.

<!--en:953472f5-->
- **Escalonamento de processos auxiliares:** `num_workers=0` bloqueia em série entre passos; assim que $T_{\text{load}} < T_{\text{compute}}$, processos extras não trazem ganho algum de velocidade.

<!--en:55577406-->
::: {.slide title="Visualizando Minilotes Rotulados Antes do Treinamento"}

<!--en:ed2a54a4-->
[Inspeção Defensiva de Dados]{.kicker}

<!--en:0ed0c665-->
Erros silenciosos nos dados — mapeamentos de rótulos deslocados, eixos espaciais transpostos ou canais embaralhados — nunca geram erros de sintaxe. Trace sempre uma galeria rotulada primeiro:

<!--en:c9708f00-->
- **Descartando o canal unitário:** remodelar `X` para `(-1, *self.resize)` remove o eixo de canal de tamanho $1$ tanto de `(n, 1, h, w)` quanto de `(n, h, w, 1)`.

<!--en:b3690aa4-->
::: {.slide title="O Que as Silhuetas das Roupas Preveem Sobre os Erros"}

<!--en:a2cb3498-->
[Prévia Visual dos Erros]{.kicker}

<!--en:b1db23f1-->
Exibir as três primeiras imagens de validação de cada categoria (uma coluna por classe) revela de imediato onde um classificador linear por gabaritos terá dificuldade:

<!--en:6550ae41-->
**Grupos de silhueta:** calças (`1`) e bolsas (`8`) têm contornos inconfundíveis; sandálias (`5`), tênis (`7`) e botas de cano curto (`9`) formam um grupo de calçados; e as quatro peças superiores (**camiseta `0`, pulôver `2`, casaco `4`, camisa `6`**) compartilham silhuetas retangulares quase idênticas na resolução $28 \times 28$.

<!--en:12288d86-->
::: {.slide title="Teste de Conceitos: Formas, Lotes e Depuração Visual"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:33f6c107-->
Teste sua compreensão do fluxo `FashionMNIST` em três questões práticas:

<!--en:b16f38c9-->
1. **Contagem de minilotes:** quando passamos para `batch_size=256` na §{sec_softmax_scratch}, quantos minilotes uma época de treinamento ($60{,}000$ imagens) produz, e quantas imagens ficam no último minilote?

<!--en:0d67d6d5-->
2. **Erros visuais vs. numéricos:** quais destes quatro erros uma galeria de `data.visualize` expõe imediatamente a olho nu, e quais ela deixa passar: *(a)* rótulos deslocados em $+1$, *(b)* imagens transpostas $(h \leftrightarrow w)$, *(c)* pixels deixados sem normalização em $[0, 255.0]$, *(d)* cada imagem duplicada duas vezes por época?

<!--en:1602c854-->
3. **Invariância sob sobreamostragem:** se definirmos `resize=(32, 32)` ($1{,}024$ pixels via interpolação bilinear $\mathbf{x}' = \mathbf{A}\mathbf{x}$), um classificador softmax linear ganha algum novo poder expressivo?

<!--en:074c68ab-->
**Respostas:** **(1)** $60{,}000 = 234 \times 256 + 96$, logo são $235$ minilotes por época com $96$ imagens no último lote (a validação tem $39 \times 256 + 16 \to 40$ lotes). **(2)** *(a)* e *(b)* saltam aos olhos (títulos errados, roupas deitadas); *(c)* fica oculto porque `imshow` reescala automaticamente `[vmin, vmax]`; *(d)* exige verificar `len(dataloader)`. **(3)** Não: qualquer pontuação linear $\mathbf{w}'^\top(\mathbf{A}\mathbf{x}) + b = (\mathbf{A}^\top\mathbf{w}')^\top\mathbf{x} + b$ já é uma pontuação linear sobre os $784$ pixels originais.

<!--en:604fe64c-->
::: {.slide title="Resumo: Fluxo de Dados do Fashion-MNIST"}

<!--en:27de615d-->
[Resumo da Seção]{.kicker}

<!--en:a132a410-->
| Etapa do fluxo | Especificação / forma | Lição para sistemas e modelagem |

<!--en:29bb5206-->
| **Divisões de dados** | $60{,}000$ treinamento / $10{,}000$ val ($6\text{k} / 1\text{k}$ por classe) | Perfeitamente balanceado nas $10$ categorias de vestuário; $\approx 188\text{ MB}$ em `float32` |

<!--en:530280f7-->
| **Codificação de pixels** | `uint8` bruto $\in [0, 255]$ $\to$ `float32` $\in [0, 1]$ | Fundo escuro $= 0$; o reescalonamento mantém os logits lineares iniciais $\mathbf{W}^\top\mathbf{x}$ próximos de $0$ |

<!--en:afbfee75-->
| **Tensor de minilote `X`** | `(n, 1, 28, 28)` (canais primeiro) ou `(n, 28, 28, 1)` (canais por último), conforme o framework | $n = 64 \to 200\text{ KB}$; $n = 256 \to 803\text{ KB}$; achata-se em `(n, 784)` para camadas lineares |

<!--en:9b179642-->
| **Vetor de rótulos `y`** | Tensor inteiro 1D `(n,)` com valores em $\{0, \ldots, 9\}$ | Armazena diretamente o índice de classe baseado em $0$; `text_labels` mapeia índices em nomes |

<!--en:9467e747-->
| **Iteração por época** | $938$ lotes em $n=64$ ($235$ em $n=256$) | Embaralha a divisão de treinamento a cada época; retém o lote parcial final sem descartar dados |

<!--en:afc26c27-->
| **Limite de vazão** | $T_{\text{epoch}} \ge \max(T_{\text{load}}, T_{\text{compute}})$ | Meça sempre o carregador isolado; ajuste `batch_size` e o paralelismo dos processos |
