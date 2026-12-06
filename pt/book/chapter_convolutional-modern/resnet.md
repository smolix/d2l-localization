<!--en:63e3e111-->
# Redes Residuais

<!--en:d871a8ba-->
Até este ponto no ImageNet, redes mais profundas significavam consistentemente maior acurácia, das 8 camadas da AlexNet às 22 da GoogLeNet, e a normalização em lote (:numref:`sec_batch_norm`) parecia remover a barreira restante para escalonar ainda mais a profundidade. Naturalmente, esperar-se-ia que empilhar ainda mais camadas continuasse reduzindo o erro de treinamento, na pior das hipóteses até surgir o sobreajuste. No entanto, quando :citet:`He.Zhang.Ren.ea.2016` testaram essa intuição treinando pilhas *simples* de convoluções no estilo VGG com normalização em lote e ReLU em profundidades crescentes, descobriram exatamente o oposto. No CIFAR-10, uma rede simples de 56 camadas terminou com um erro de *treinamento* substancialmente maior do que o de uma rede de 20 camadas. Como ela se ajusta pior até mesmo ao conjunto de treinamento, esse *problema de degradação* não é sobreajuste; é uma falha de otimização. O enigma é agudo: em princípio, a rede de 56 camadas poderia simplesmente copiar a solução de 20 camadas e atuar como o mapeamento identidade ao longo de suas 36 camadas restantes, garantindo uma perda de treinamento pelo menos tão baixa. Por que o SGD falha em encontrar tal solução, e como podemos reprojetar o bloco construtivo para que ele a encontre?

<!--en:9a2a4300-->
As *redes residuais* (ResNets) resolvem o paradoxo com uma reparametrização enganosamente simples. Em vez de exigir que cada bloco aprenda uma transformação completa de saída do zero, um bloco residual soma uma correção aprendida à sua entrada, de modo que levar a correção a zero recupera imediatamente o mapeamento identidade. Esse único atalho destravou uma profundidade sem precedentes: no ImageNet, em que uma rede simples de 34 camadas ficou atrás de uma de 18 camadas, uma ResNet de 34 camadas superou sua equivalente de 18 camadas por quase três pontos percentuais, e ResNets de 152 camadas venceram a competição ImageNet de 2015.

<!--en:d3cad837-->
Nesta seção, enquadramos primeiro a profundidade por meio de classes de funções aninhadas e projetamos o bloco residual. Em seguida, reproduzimos o fenômeno da degradação diretamente no Fashion-MNIST treinando redes simples e residuais de 20 e 56 camadas lado a lado, observando a degradação surgir e desaparecer diante de nossos olhos. Depois montamos e treinamos a ResNet-18 e concluímos com duas descendentes influentes: a *ResNeXt*, que utiliza convoluções agrupadas para alargar blocos com custo equivalente, e a *DenseNet*, que concatena mapas de características em vez de somá-los.

<!--en:27aff704-->
## Classes de Funções e Profundidade

<!--en:2398692e-->
Considere a *classe de funções* $\mathcal{F}$ de uma arquitetura: o conjunto de mapeamentos entrada–saída alcançáveis conforme seus parâmetros variam. Quando uma arquitetura maior $\mathcal{F}'$ tem garantia de conter uma solução com perda de treinamento pelo menos tão baixa quanto a melhor em $\mathcal{F}$? Sempre que as classes forem *aninhadas*, $\mathcal{F} \subseteq \mathcal{F}'$ (:numref:`fig_functionclasses`). Se $\mathcal{F} \not\subseteq \mathcal{F}'$, uma classe maior pode se afastar do alvo $f^*$.

<!--en:7724569d-->
![Classes de funções de tamanho crescente. À esquerda, as classes não são aninhadas: uma classe maior não precisa conter as funções de uma menor nem se aproximar mais do alvo $f^*$. À direita, cada classe contém as anteriores, de modo que a melhor função disponível só pode melhorar conforme a classe cresce.](../img/functionclasses.svg)

<!--en:9205c011-->
Adicionar uma camada aninha as classes de funções sempre que a camada adicionada puder representar o mapeamento identidade $f(\mathbf{x}) = \mathbf{x}$. Um bloco simples $\mathbf{x} \mapsto \textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b}))$ *pode* representar a identidade em entradas não negativas, de modo que redes simples já se encontram no painel aninhado à direita da :numref:`fig_functionclasses`: sua degradação não é uma falha de capacidade, mas uma falha de otimização, pois o SGD tem dificuldade para aproximar a identidade ao longo de dezenas de camadas não lineares. Um bloco residual reparametriza a camada para que a identidade fique na origem $g(\mathbf{x}) = 0$, na qual os pesos do ramo residual se anulam.

<!--en:413d44c4-->
## Blocos Residuais

<!--en:fc8e39f3-->
Em vez de aprender diretamente um mapeamento alvo $f(\mathbf{x})$, um bloco residual (:numref:`fig_residual_block`) aprende o *resíduo* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ e soma a entrada de volta por meio de uma conexão de *atalho* (ou *salto*), produzindo $\mathbf{x} + g(\mathbf{x})$. Levar o bloco à identidade exige apenas zerar a camada final de $g$.

<!--en:9c8f5f4b-->
![Um bloco regular (à esquerda) deve aprender o mapeamento $f(\mathbf{x})$ diretamente. Um bloco residual (à direita) aprende o mapeamento residual $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ e soma a entrada de volta, de modo que o mapeamento identidade $f(\mathbf{x}) = \mathbf{x}$ corresponde a $g(\mathbf{x}) = 0$.](../img/arch-residual-concept.svg)

<!--en:b6ceb837-->
Os atalhos também mudam a forma como os gradientes se propagam. Para dois blocos empilhados $\mathbf{x}_1 = \mathbf{x}_0 + g_1(\mathbf{x}_0)$ e $\mathbf{x}_2 = \mathbf{x}_1 + g_2(\mathbf{x}_1)$, a jacobiana $\partial \mathbf{x}_2 / \partial \mathbf{x}_0 = (\mathbf{I} + \partial g_2 / \partial \mathbf{x}_1)(\mathbf{I} + \partial g_1 / \partial \mathbf{x}_0)$ expande-se na matriz identidade $\mathbf{I}$ mais termos dos ramos, de modo que os gradientes da perda alcançam blocos iniciais sem multiplicar por todas as matrizes de pesos intermediárias. (De um ponto de vista de tempo contínuo, $\mathbf{x}_{l+1} = \mathbf{x}_l + g_l(\mathbf{x}_l)$ é uma discretização de Euler com passo unitário de uma EDO $\dot{\mathbf{x}} = g(\mathbf{x}, t)$, na :numref:`sec_mdl-neural-odes-cnf`.)

<!--en:9d828a45-->
É tentador concluir que redes simples degradam porque seus gradientes desaparecem. Isso não ocorre: :citet:`He.Zhang.Ren.ea.2016` verificaram que redes simples com normalização em lote mantêm normas de gradiente saudáveis em todas as profundidades. O que falha é mais sutil, e estudos posteriores oferecem duas explicações complementares. Em uma rede simples profunda, os gradientes em entradas próximas perdem correlação conforme a profundidade cresce até se assemelharem a ruído branco, o que deixa o SGD sem uma direção consistente a seguir, ao passo que com atalhos a correlação decai muito mais lentamente :cite:`Balduzzi.Frean.Leary.ea.2017`. Vista a partir dos pesos, a superfície de perda de uma rede simples profunda é rugosa e caótica, enquanto os atalhos a mantêm suave em torno do minimizador :cite:`Li.Xu.Taylor.ea.2018`. A jacobiana acima sugere o porquê. Expandido ao longo de $L$ blocos, o produto dos fatores $\mathbf{I} + \partial g_l / \partial \mathbf{x}_{l-1}$ é uma soma sobre $2^L$ caminhos, e a maior parte do gradiente flui pelos caminhos curtos, de modo que uma ResNet treina como um comitê de redes razoavelmente rasas :cite:`Veit.Wilber.Belongie.2016`. Remover um único bloco de tal comitê causa pouco dano, um fato que a profundidade estocástica da :numref:`sec_training_recipes` transforma em regularizador.

<!--en:d7c8289b-->
Concretamente, o bloco básico `Residual` da ResNet empilha duas convoluções de $3 \times 3$ sem viés com normalização em lote e uma ReLU intermediária, soma a entrada de atalho $\mathbf{x}$ à saída da segunda normalização em lote e aplica uma ReLU final. Definir $\gamma = \beta = 0$ na segunda normalização em lote zera o ramo e recupera $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ em entradas não negativas. Receitas de grande escala usam isso como inicialização: elas iniciam o último $\gamma$ de cada ramo residual em 0, de modo que cada bloco seja a identidade no primeiro passo e uma rede profunda comece o treinamento como uma rede rasa cujos ramos crescem gradualmente :cite:`Goyal.Dollar.Girshick.ea.2017,He.Zhang.Zhang.ea.2019`. Nossas redes são suficientemente rasas para treinar com o padrão $\gamma = 1$, que mantemos. Sempre que `use_1x1conv=True` ou `strides != 1` altera a largura de canais ou a resolução espacial, o atalho aplica uma convolução de $1 \times 1$ com mesmo stride e normalização em lote para que a adição seja bem definida.

<!--en:6e7fd0da-->
Camadas NNX precisam do número de canais de entrada ao serem construídas; por isso, a classe `Residual` em JAX recebe `in_channels`, cujo valor padrão é `num_channels`.

<!--en:a886ef60-->
A :numref:`fig_resnet_block` esquematiza ambas as configurações; passar `use_1x1conv=True` ou definir um stride maior que 1 ativa o atalho de projeção à direita.

<!--en:a7125e94-->
![As duas variantes do bloco ResNet: com um atalho de identidade quando as formas de entrada e saída coincidem (à esquerda), e com uma convolução de $1 \times 1$ e normalização em lote no atalho que ajustam canais e resolução para que a adição seja definida (à direita).](../img/arch-resnet-block.svg)

<!--en:c74c34c3-->
Verifiquemos as formas de saída. Com contagens idênticas de canais de entrada e saída e stride 1, o bloco preserva a forma `(4, 3, 6, 6)` do tensor.

<!--en:30a7a02f-->
Definir `num_channels=6`, `use_1x1conv=True` e `strides=2` dobra os canais enquanto reduz pela metade a altura e a largura, exatamente o bloco de redução de resolução que abre os estágios 2, 3 e 4 da ResNet abaixo.

<!--en:186dc197-->
## Redes Simples e Residuais Comparadas

<!--en:ca806a63-->
Podemos reproduzir o problema da degradação diretamente no Fashion-MNIST e observar os atalhos residuais eliminá-lo? Para executar um teste controlado limpo, construímos duas famílias de redes que diferem *unicamente* pela presença ou ausência de conexões de atalho. Adaptar o projeto para CIFAR-10 de :citet:`He.Zhang.Ren.ea.2016` às imagens nativas de $28 \times 28$ do Fashion-MNIST mantém o treinamento profundo rápido. Um *bloco simples* espelha `Residual` camada por camada sem a adição de desvio: duas convoluções de $3 \times 3$, cada uma seguida por normalização em lote e ReLU.

<!--en:cac4eb24-->
Cada rede começa com uma convolução de $3 \times 3$ de 16 canais, normalização em lote e ReLU, seguida por três estágios de $n$ blocos com 16, 32 e 64 canais (em que o primeiro bloco dos estágios 2 e 3 reduz a resolução com stride 2), e termina em pooling médio global e um classificador linear. Contando o estágio inicial, duas convoluções por bloco e a cabeça linear, obtêm-se $6n + 2$ camadas no total: 20 camadas para $n = 3$ e 56 camadas para $n = 9$. Passar `plain_block` ou `Residual` como `block` constrói o par correspondente. Como antes, inicializamos todos os pesos com a inicialização de He (:numref:`subsec_he_init`) e treinamos usando `d2l.cosine_warmup` (:numref:`sec_alexnet`) com taxa de aprendizado de pico 0.1 — uma taxa que desestabilizou redes não normalizadas na :numref:`sec_blocks`, mas que aqui treina suavemente graças à normalização em lote após cada convolução (:numref:`sec_batch_norm`).

<!--en:40b85248-->
`init.MSRAPrelu('in', 0)` é o nome no MXNet para a inicialização de He. A rede é construída a partir de instâncias de `HybridBlock`, e `hybridize()` a compila em um único grafo, que o MXNet executa várias vezes mais rápido do que um operador por vez.

<!--en:18c9df80-->
Assim como para a LeNet na :numref:`sec_lenet`, o Trainer chama `weight_init` do modelo assim que o primeiro minilote fixa as formas das camadas preguiçosas. Ele aplica a inicialização de He (`kaiming_normal_`) a todas as camadas convolucionais e totalmente conectadas, incluindo aquelas dentro dos blocos `Residual`.

<!--en:b98f6e97-->
`VarianceScaling(2.0, 'fan_in', 'untruncated_normal')` é a inicialização de He. Inicializadores do Keras sem semente repetem seus valores quando uma única instância é compartilhada, de modo que cada camada recebe a sua própria; `Residual` faz o mesmo internamente.

<!--en:4da82e81-->
Camadas NNX sorteiam seus pesos ao serem construídas; por isso, cada camada, incluindo aquelas dentro de `Residual`, recebe a inicialização de He (`variance_scaling(2.0, 'fan_in', 'normal')`) como seu `kernel_init`.

<!--en:26832912-->
Treinamos todas as quatro configurações (simples vs. residual com 20 e 56 camadas) por cinco épocas com tamanho de lote 128 e registramos seus históricos completos de treinamento.

<!--en:dd7231ea-->
Vamos sobrepor todas as quatro curvas de perda de treinamento em um eixo y logarítmico (azul para 20 camadas, vermelho para 56 camadas; tracejado para redes simples, contínuo para redes residuais).

<!--en:5bed84df-->
Inspecionamos também os valores de `train_loss` e `val_acc` da época final registrados em `history` para todas as quatro configurações de 20 e 56 camadas.

<!--en:734feddf-->
O fenômeno da degradação aparece de forma inequívoca nas redes simples. A rede simples de 56 camadas termina com uma perda de treinamento em torno de 0.25–0.30, superior ao valor de ~0.20 da rede simples de 20 camadas, e permanece estritamente *acima* da curva mais rasa em absolutamente todas as épocas. Como sua perda de treinamento é pior, o sobreajuste está descartado. Ativar os atalhos residuais inverte completamente a ordenação: a rede residual de 56 camadas cai para cerca de 0.15–0.17, superando ambas as redes de 20 camadas (que terminam perto de 0.19 com ou sem atalhos). Com 20 camadas, os atalhos mal fazem diferença; com 56 camadas, eles determinam se 36 camadas adicionais atrapalham a otimização ou a melhoram. Como essas quatro execuções variam apenas a profundidade e as conexões de atalho, o atalho é inequivocamente o responsável. A acurácia de validação reflete o padrão de maneira mais suave: a rede simples de 56 camadas fica atrás em 88–90%, enquanto as outras três se agrupam de perto em torno de 90.5–91.5% após cinco épocas.

<!--en:3c0403d7-->
## ResNet-18

<!--en:d43a6c8c-->
### Estágio Inicial, Estágios e Cabeça

<!--en:35145558-->
Na escala completa do ImageNet, a ResNet adota a arquitetura estágio inicial–corpo–cabeça estabelecida pela GoogLeNet (:numref:`sec_googlenet`). Seu *estágio inicial* abre com uma convolução de $7 \times 7$ de 64 canais com stride 2, normalização em lote, ReLU e pooling máximo de $3 \times 3$ com stride 2, reduzindo imediatamente as dimensões espaciais em quatro vezes. Abaixo, `ResNet.stem` constrói esse módulo de entrada.

<!--en:77b9068d-->
O *corpo* consiste em quatro *estágios*, cada um empilhando `num_residuals` blocos residuais com largura fixa de canais. Como o estágio inicial já reduziu a resolução da entrada em quatro vezes, o estágio 1 mantém sua resolução e seus 64 canais intactos; cada estágio subsequente abre com um bloco de projeção com stride 2 que reduz altura e largura pela metade enquanto dobra a contagem de canais. O método `stage` constrói um estágio desse tipo.

<!--en:8345e519-->
Completando o modelo, a *cabeça* segue a NiN e a GoogLeNet: pooling médio global seguido por uma única camada classificadora linear. Assim como em `VGG`, o argumento `arch` especifica `(num_residuals, num_channels)` para cada estágio, todos os pesos convolucionais e lineares usam a inicialização de He e o único viés na camada de saída começa em zero.

<!--en:4b5dad34-->
Colocar dois blocos residuais em cada um dos quatro estágios produz a *ResNet-18*: quatro estágios $\times$ quatro convoluções de $3 \times 3$ (excluindo as projeções de atalho de $1 \times 1$) mais a convolução de $7 \times 7$ do estágio inicial e a camada linear final somam 18 camadas parametrizadas. A ResNet-34 usa `(3, 4, 6, 3)` blocos por estágio, enquanto membros mais profundos (ResNet-50, -101 e -152) passam a usar blocos de *gargalo* de três camadas ($1 \times 1 \to 3 \times 3 \to 1 \times 1$), que coincidem com o caso de grupo único do bloco ResNeXt introduzido a seguir. A :numref:`fig_resnet18` esquematiza a ResNet-18 de ponta a ponta.

<!--en:dbec9ebe-->
![ResNet-18: um estágio inicial convolucional de $7\times 7$, quatro estágios de dois blocos residuais cada, nos quais o primeiro bloco dos estágios 2, 3 e 4 reduz a resolução pela metade e dobra os canais, e uma cabeça de pooling médio global e uma camada totalmente conectada. As formas correspondem a uma entrada de $96 \times 96$.](../img/arch-resnet18.svg)

<!--en:6aafeea6-->
Vamos acompanhar as formas dos tensores de uma imagem de canal único de $96 \times 96$ através da ResNet-18 conforme a resolução diminui e a largura de canais se expande rumo ao pooling médio global.

<!--en:70d292d9-->
### Treinamento

<!--en:ce91f088-->
Para treinar a `ResNet18`, anexamos primeiro o escalonamento de SGD com aquecimento e cosseno de `DeepNet` via `configure_optimizers`.

<!--en:b890539e-->
Ajustamos agora a `ResNet18` no Fashion-MNIST redimensionado para $96 \times 96$ por 10 épocas com tamanho de lote 128 e taxa de aprendizado de pico `lr=0.1`.

<!--en:9974eeb8-->
Ler o último elemento de `trainer.history['val_acc']` fornece a acurácia de validação ao final do escalonamento com cosseno de 10 épocas.

<!--en:c451ee49-->
Após 10 épocas, a ResNet-18 alcança aproximadamente 93% de acurácia de validação (variando menos de um ponto ao longo das três épocas finais), igualando a VGG de um quarto da largura da :numref:`sec_blocks` com apenas um quarto dos parâmetros e em $96 \times 96$ em vez de $224 \times 224$ pixels. Como sempre, devemos ter cuidado para não superinterpretar uma única comparação entre famílias na qual arquitetura, normalização e resolução de entrada mudaram juntas; a prova limpa do valor da conexão residual está no experimento pareado de 20 vs. 56 camadas da :numref:`subsec_plain_residual`.

<!--en:2d188fba-->
Observe também um sinal clássico de sobreajuste: a ResNet-18 leva a perda de treinamento para abaixo de 0.01 enquanto a perda de validação estaciona em torno de 0.27 após as primeiras épocas. Com 11.2 milhões de parâmetros treinados em 60 000 peças de vestuário em escala de cinza, memorizar o conjunto de treinamento é fácil; fechar essa lacuna de generalização exige aumento de dados e regularização mais fortes, que abordamos sistematicamente na :numref:`sec_training_recipes`.

<!--en:6792a7b4-->
## ResNeXt e DenseNet

<!--en:b73dedb5-->
Conexões residuais especificam *como* um bloco encaminha sua entrada: somando-a à transformação aprendida pelo bloco. Duas sucessoras proeminentes preservam o espírito das conexões de atalho enquanto modificam o próprio bloco: a *ResNeXt* reprojeta as convoluções internas do bloco para aumentar a largura de canais sem elevar o custo computacional, enquanto a *DenseNet* substitui atalhos aditivos por concatenação de canais. Revisitaremos o bloco ResNeXt ao explorar sistematicamente espaços de projeto de redes na :numref:`sec_cnn-design`.

<!--en:6c893887-->
### ResNeXt

<!--en:a173d36b-->
Camadas mais largas aprendem representações mais ricas, mas o custo de uma convolução padrão que mapeia $c_\textrm{i}$ canais para $c_\textrm{o}$ canais cresce com $c_\textrm{i} c_\textrm{o}$ (:numref:`sec_channels`), de modo que dobrar a largura quadruplica tanto os pesos quanto a aritmética. A *ResNeXt* :cite:`Xie.Girshick.Dollar.ea.2017` adapta a ideia Inception de múltiplos ramos da GoogLeNet (:numref:`sec_googlenet`) para uma estrutura completamente uniforme na qual cada ramo tem exatamente a mesma topologia.

<!--en:8c7b6b5b-->
Especificamente, uma *convolução agrupada* divide os $c_\textrm{i}$ canais de entrada em $g$ grupos disjuntos de $c_\textrm{i}/g$ canais e convolui cada grupo de forma independente em $c_\textrm{o}/g$ canais de saída (supondo que $g$ divida tanto $c_\textrm{i}$ quanto $c_\textrm{o}$). Cada grupo requer um kernel de tamanho $(c_\textrm{i}/g) \times (c_\textrm{o}/g) \times k \times k$, reduzindo o total de parâmetros e de multiplicações-adições ao longo de todos os $g$ grupos por um fator $g$, de $c_\textrm{i} c_\textrm{o} k^2$ para $c_\textrm{i} c_\textrm{o} k^2 / g$. (Na prática, o ganho em tempo real de execução costuma ser menor do que $g$ porque o tráfego de memória não encolhe na mesma taxa que a aritmética, uma distinção que examinamos na :numref:`sec_efficient_cnns`.) Historicamente, as convoluções agrupadas estrearam na AlexNet :cite:`Krizhevsky.Sutskever.Hinton.2012`, que particionou três de suas cinco camadas convolucionais em dois grupos para caberem em duas GPUs.

<!--en:0cdd3ac3-->
Como grupos independentes não conseguem trocar informação por conta própria, o bloco ResNeXt (:numref:`fig_resnext_block`) intercala uma convolução agrupada de $3 \times 3$ entre duas convoluções densas de $1 \times 1$: a primeira projeta $c$ canais de entrada em $b$ canais de *gargalo*, e a segunda projeta de volta para $c$ canais, misturando a informação entre todos os grupos. As duas camadas de $1 \times 1$ usam $2cb$ pesos e a camada agrupada de $3 \times 3$ usa $9b^2/g$. Na redução de resolução, o passo com stride 2 fica na convolução de $3 \times 3$ em vez de na primeira projeção de $1 \times 1$, e o atalho segue `Residual`.

<!--en:d785bcfb-->
Para ver numericamente o que significa “mais larga com custo equivalente”, compare um bloco de gargalo padrão da ResNet-50 ($c = 256$, $b = 64$, $g = 1$), que usa $2 \cdot 256 \cdot 64 + 9 \cdot 64^2 = 69{,}632$ pesos, com o bloco ResNeXt na :numref:`fig_resnext_block` ($b = 128$, $g = 32$), que usa $2 \cdot 256 \cdot 128 + 9 \cdot 128^2/32 = 70{,}144$ pesos, dobrando a largura do gargalo interno com menos de 1% de pesos extras. No ImageNet, essa simples troca reduz o erro top-1 da ResNet-50 de 23.9% para 22.2% :cite:`Xie.Girshick.Dollar.ea.2017`.

<!--en:b595fbd7-->
![O bloco ResNeXt: uma convolução agrupada de $3 \times 3$ com $\mathit{g}$ grupos entre duas convoluções de $1 \times 1$ que misturam informação entre os grupos. O bloco exibido tem $\mathit{c} = 256$ canais, $\mathit{b} = 128$ canais de gargalo e $\mathit{g} = 32$ grupos de quatro canais.](../img/arch-resnext-block.svg)

<!--en:f08337d9-->
Abaixo, `ResNeXtBlock` aceita a largura de saída `num_channels` ($c$), o número de grupos `groups` ($g$) e a razão de gargalo `bot_mul` ($b/c$). Assim como em `Residual`, passar `strides=2` reduz altura e largura pela metade e habilita automaticamente a projeção de atalho de $1 \times 1$.

<!--en:ce969008-->
Verifiquemos que um bloco de 32 canais com 16 grupos e `bot_mul=1` preserva a forma do tensor de entrada.

<!--en:43536b51-->
### DenseNet

<!--en:307785f8-->
Enquanto um bloco residual soma sua saída à sua entrada ($\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$), mantendo fixa a largura de canais e misturando características antigas e novas, a *DenseNet* (rede convolucional densa) :cite:`Huang.Liu.Van-Der-Maaten.ea.2017` *concatena* a saída de cada camada à sua entrada ao longo da dimensão de canais:

<!--en:88f97c2c-->
em que $[\cdot, \cdot]$ denota a concatenação ao longo dos canais. Nada é sobrescrito: $\mathbf{x}_k$ preserva a entrada original do bloco juntamente com as saídas de todas as $k$ camadas precedentes, conectando diretamente cada camada a todas as camadas anteriores no bloco. A :numref:`fig_densenet_block` ilustra um bloco denso de duas camadas.

<!--en:0759dfd9-->
![Um bloco denso com duas camadas e taxa de crescimento 32. Cada camada anexa seus 32 canais de saída à sua entrada, de modo que uma entrada de 64 canais cresce para 96 e depois para 128 canais, e cada camada vê as saídas de todas as camadas anteriores.](../img/arch-densenet-block.svg)

<!--en:faec3e00-->
Dentro de um bloco denso, cada convolução adota a ordenação de pré-ativação (normalização em lote $\to$ ReLU $\to$ convolução sem viés), explorada para a ResNet nos exercícios abaixo. O número de novos canais anexados por cada camada (32 na :numref:`fig_densenet_block`) é chamado de *taxa de crescimento*. Como a largura de canais cresce linearmente dentro de cada bloco denso, a DenseNet insere uma *camada de transição* entre blocos consecutivos, aplicando uma convolução de $1 \times 1$ para comprimir a contagem de canais e pooling médio com stride 2 para reduzir altura e largura pela metade. Uma DenseNet completa empilha quatro blocos densos separados por camadas de transição, espelhando os quatro estágios da ResNet-18 (o Exercício :exref:`ex_resnet-densenet` percorre a construção e o treinamento de uma).

<!--en:4ef70d83-->
A DenseNet igualou a acurácia da ResNet no ImageNet usando menos parâmetros, um ganho que seus autores atribuíram ao amplo reúso de características. Sua desvantagem prática, contudo, é a memória de ativação. Embora o número de mapas de características *distintos* cresça linearmente com a profundidade do bloco, uma implementação direta aloca um novo tensor concatenado mais largo (e sua cópia normalizada) em cada camada e os armazena em cache para a retropropagação, fazendo o uso de memória crescer *quadraticamente* com a profundidade, a menos que implementações especializadas recomputem tensores intermediários durante a passagem reversa :cite:`pleiss2017memory`. Atalhos residuais aditivos evitam inteiramente esse custo extra de memória — uma razão fundamental pela qual conexões de salto aditivas se tornaram o padrão universal em todo o aprendizado profundo.

<!--en:c29e608b-->
Conexões de salto por concatenação permanecem, ainda assim, centrais em uma importante família arquitetural: a *U-Net* :cite:`Ronneberger.Fischer.Brox.2015` para segmentação de imagens, que reduz a resolução de uma imagem estágio por estágio e depois aumenta a resolução de volta à escala completa, concatenando cada mapa de características ampliado com o mapa correspondente de alta resolução vindo do caminho do codificador. Como a concatenação ocorre apenas uma vez por escala espacial em vez de em todas as camadas, o consumo de memória permanece modesto; a mesma arquitetura base U-Net impulsionou mais tarde os modelos modernos de difusão de imagens (:numref:`sec_diffusion-images`).

<!--en:30ac03ff-->
## Resumo

<!--en:6208eea3-->
Surpreendentemente, empilhar mais camadas em uma rede simples com normalização em lote pode *aumentar* a perda de treinamento em relação a um modelo mais raso, mesmo que a classe de funções da arquitetura mais profunda contenha estritamente a do modelo mais raso. Blocos residuais resolvem esse problema de degradação aprendendo uma correção aditiva $\mathbf{x} + g(\mathbf{x})$: o mapeamento identidade passa a ficar em $g = 0$, e o atalho mantém os gradientes coerentes e a superfície de perda suave conforme a profundidade cresce. No Fashion-MNIST, uma rede simples de 56 camadas treina pior do que uma de 20 camadas, ao passo que com atalhos residuais o modelo de 56 camadas treina melhor. Organizados em quatro estágios com normalização em lote, os blocos residuais dão origem à ResNet-18 (~93% de acurácia de validação no Fashion-MNIST em 10 épocas) e escalonam de forma limpa para além de 150 camadas. A ResNeXt alarga blocos de gargalo mantendo o custo via convoluções agrupadas, enquanto a DenseNet troca atalhos aditivos por concatenação de características a um custo maior de memória. Desde então, conexões residuais tornaram-se uma espinha dorsal indispensável de praticamente toda arquitetura moderna, incluindo os Transformers do :numref:`chap_transformers`.

<!--en:2294243a-->
## Exercícios

<!--en:1cfa2051-->
1. **Blocos Inception versus blocos residuais.** Em `arch` da GoogLeNet (:numref:`sec_googlenet`), o segundo bloco do estágio intermediário tem larguras de ramos $c_1 = 160$, $c_2 = (112, 224)$, $c_3 = (24, 64)$ e $c_4 = 64$, mapeando 512 canais de entrada para 512 canais de saída. Compare-o com um bloco `Residual` de 512 canais com atalho de identidade:
    1. Conte os pesos convolucionais e as multiplicações-adições por pixel de saída de ambos os blocos (ignorando vieses e parâmetros de normalização em lote).
    1. Um bloco `Residual` cujo ramo produz zero calcula a identidade em entradas não negativas (o que vale sempre que o bloco sucede uma ReLU); verifique o que `bn2` produz nos modos de treinamento e de predição quando `conv2` é zerada e indique quais parâmetros de `bn2` tornam o bloco exatamente a identidade em ambos os modos. Alguma escolha de parâmetros pode fazer o bloco Inception de quatro ramos calcular a identidade em entradas não negativas?

<!--en:3d66c141-->
1. **Ordenação de pré-ativação.** :citet:`He.Zhang.Ren.ea.2016*1` moveram a normalização em lote e a ReLU para *antes* de cada convolução ($\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$) e removeram a ReLU pós-adição, de modo que cada bloco calcula $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$ com uma via de identidade intocada (a mesma ordenação usada dentro dos blocos da DenseNet na :numref:`sec_densenet`).
    1. Para $K$ blocos de pré-ativação empilhados, expresse $\mathbf{x}_K$ em termos de $\mathbf{x}_0$ e das saídas dos ramos e mostre que a jacobiana $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ contém a matriz identidade exata $\mathbf{I}$ como termo aditivo.
    1. Para $K$ blocos `Residual` padrão de pós-ativação (cada um aplicando uma ReLU após a adição), qual fator substitui $\mathbf{I}$ em $\partial \mathbf{x}_K / \partial \mathbf{x}_0$?

<!--en:75ba313b-->
1. [code] **Gradientes de redes simples.** ● :citet:`He.Zhang.Ren.ea.2016` observaram que redes simples com normalização em lote não sofrem de desaparecimento de gradientes apesar de degradarem com a profundidade. Verifique isso nas quatro redes de 20 e 56 camadas da :numref:`subsec_plain_residual`:
    1. Na inicialização e após 1 época de treinamento, calcule o gradiente da perda em um minilote e trace a norma de Frobenius do gradiente de pesos de cada camada convolucional em função de seu índice de camada para todas as quatro redes. Os gradientes da rede simples de 56 camadas desaparecem em direção à entrada?
    1. Treine a rede simples de 56 camadas por 20 épocas em vez de 5. Sua perda de treinamento alcança a da rede simples de 20 camadas?

<!--en:c8b7e14f-->
1. [code] **ResNet-34 e gargalos da ResNet-50.** ● A Tabela 1 de :citet:`He.Zhang.Ren.ea.2016` define da ResNet-18 à ResNet-152 pelas profundidades dos estágios e pelo tipo de bloco.
    1. Construa a ResNet-34 (`arch=((3, 64), (4, 128), (6, 256), (3, 512))`) usando `ResNet` e compare sua contagem de parâmetros com `ResNet18`.
    1. A ResNet-50 substitui o bloco `Residual` de duas camadas por um bloco de gargalo de três camadas ($1 \times 1$ reduzindo a largura em $4\times$, $3 \times 3$ e $1 \times 1$ restaurando a largura — implementado por `ResNeXtBlock` com `groups=1, bot_mul=0.25`) com saídas de estágio $4\times$ mais largas `(256, 512, 1024, 2048)`. Compare a contagem de parâmetros e as multiplicações-adições de um bloco de gargalo da ResNet-50 de largura $4c$ com um bloco `Residual` da ResNet-34 de largura $c$; em seguida, sobrescreva `stage` em uma subclasse de `ResNet` para construir a ResNet-50 e verifique sua contagem total de parâmetros.

<!--en:0bb65924-->
1. [code] **Atalho de redução de resolução da ResNet-D.** Em um bloco `Residual` com stride 2, a convolução de atalho de $1 \times 1$ com stride 2 amostra apenas uma a cada quatro posições espaciais, descartando as outras três. :citet:`He.Zhang.Zhang.ea.2019` a substituem por pooling médio de $2 \times 2$ com stride 2 seguido de uma convolução de $1 \times 1$ com stride 1 e normalização em lote. Implemente esse atalho ResNet-D em uma subclasse de `Residual`, confirme que ele mantém inalteradas as formas de saída e as contagens de parâmetros e compare sua acurácia de validação em 10 épocas no Fashion-MNIST com `ResNet18` ao longo de várias execuções.

<!--en:9e4e8c78-->
1. [code] **ResNet-18 com pré-ativação.** ● Implemente o bloco de pré-ativação de :citet:`He.Zhang.Ren.ea.2016*1` como uma variante de `Residual`, sobrescreva `stage` em uma subclasse de `ResNet` para empilhá-lo e compare sua curva de treinamento com `ResNet18`.

<!--en:fecf63c0-->
1. [code] **DenseNet.** ● Construa e treine a DenseNet da :numref:`sec_densenet` e, em seguida, contabilize seus parâmetros e sua memória de ativação.
    1. Implemente um `DenseBlock` que aplique `num_convs` unidades de $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{3\times 3}\text{ without bias})$ e concatene cada saída de `growth_rate` canais à sua entrada ao longo do eixo de canais, juntamente com uma camada de transição $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{1\times 1}\text{ without bias} \to \textrm{AvgPool}_{2\times 2, s=2})$. Verifique em uma entrada de 3 canais que um bloco denso com 2 convoluções e taxa de crescimento 10 retorna $3 + 10 + 10 = 23$ canais, e que uma camada de transição com 10 canais os reduz para 10 enquanto divide altura e largura pela metade.
    1. Monte uma DenseNet a partir do estágio inicial de `ResNet`, quatro blocos densos de 4 convoluções cada com taxa de crescimento 32, camadas de transição que reduzem os canais pela metade entre blocos densos consecutivos e $\textrm{BN} \to \textrm{ReLU}$ antes da cabeça de `ResNet`. Treine-a no Fashion-MNIST de $96 \times 96$ e compare sua contagem de parâmetros, acurácia de validação e tempo por época com `ResNet18`.
    1. Considere um bloco denso cujas $n$ convoluções emitem cada uma $r$ canais sobre uma entrada de $c$ canais, em comparação com $n$ blocos `Residual` de largura constante $c$. Em uma implementação ingênua que mantém cada tensor de entrada concatenado para a passagem reversa, quantos canais a $i$-ésima convolução consome, e qual é sua soma para $i = 1, \ldots, n$? Compare essa soma com os $2nc$ canais mantidos por $n$ blocos residuais e com os $c + nr$ canais distintos armazenados por :citet:`pleiss2017memory` para $c = 64, r = 32, n = 6$.
   :exlabel:`ex_resnet-densenet`

<!--en:a60bc53b-->
[Discussões](https://d2l.discourse.group/t/85)

<!--en:3813142b-->
[Discussões](https://d2l.discourse.group/t/86)

<!--en:8ff75b28-->
[Discussões](https://d2l.discourse.group/t/8737)

<!--en:21ad2648-->
[Discussões](https://d2l.discourse.group/t/18006)

<!--en:b6e21988-->
Redes Residuais: ResNet, ResNeXt e DenseNet<br>**o paradoxo da degradação · classes de funções aninhadas · atalhos aditivos · ResNet-18 · convoluções agrupadas e concatenação**

<!--en:2270986f-->
::: {.slide title="O Paradoxo da Degradação em Redes Simples Profundas"}

<!--en:0156804f-->
[Motivação e Enigma de Otimização]{.kicker}

<!--en:2fdab455-->
- **Redes simples mais profundas ajustam pior os dados de treinamento:** uma rede convolucional simples de 56 camadas termina com perda de *treinamento* maior ($\approx 0.28$) do que uma rede convolucional simples de 20 camadas ($0.20$), descartando sobreajuste.

<!--en:0abde548-->
- **Prova construtiva de existência:** copiar a rede de 20 camadas e definir as 36 camadas restantes como a identidade $f(\mathbf{x}) = \mathbf{x}$ prova que existe uma solução mais profunda $\le 0.20$ — o SGD simplesmente falha em aproximar $f(\mathbf{x}) = \mathbf{x}$ ao longo de camadas simples não lineares.

<!--en:312c253c-->
::: {.slide title="Classes de Funções Aninhadas Garantem Melhoria Monotônica"}

<!--en:5e8a4952-->
[Enquadramento Teórico]{.kicker}

<!--en:d926bdde-->
Considere uma sequência de famílias de modelos $\mathcal{F}_1, \mathcal{F}_2, \ldots, \mathcal{F}_K$ tentando aproximar um mapeamento alvo $f^*$:

<!--en:148e4bc2-->
- **Classes não aninhadas ($\mathcal{F} \not\subseteq \mathcal{F}'$):** expandir uma camada sem preservar mapeamentos existentes pode deslocar toda a classe para longe de $f^*$.

<!--en:e5cc70df-->
- **Classes aninhadas ($\mathcal{F} \subseteq \mathcal{F}'$):** garante que a melhor perda alcançável nunca piore com a profundidade:
  $$\mathcal{F} \subseteq \mathcal{F}' \implies \min_{f \in \mathcal{F}'} L(f) \le \min_{f \in \mathcal{F}} L(f)$$

<!--en:87f897b9-->
- **A lacuna de otimização:** uma camada simples $\textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x}))$ *pode* representar $\mathbf{x}$ em $\mathbf{x} \ge 0$, logo classes simples são aninhadas em teoria — mas a identidade fica em uma configuração interna inconveniente de pesos que o SGD não consegue alcançar.

<!--en:6d68295f-->
::: {.slide title="Blocos Residuais: Aprendendo Correções para a Identidade"}

<!--en:836521cf-->
[O Bloco Residual]{.kicker}

<!--en:352c74d5-->
Em vez de forçar um bloco empilhado a parametrizar diretamente o mapeamento desejado $f(\mathbf{x})$, um bloco residual aprende a correção *residual* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ e soma a entrada de volta por uma conexão de atalho:

<!--en:cba7621a-->
- **A identidade fica na origem ($g(\mathbf{x}) = \mathbf{0}$):**
  $$f(\mathbf{x}) = \mathbf{x} + g(\mathbf{x})$$

<!--en:19a9f8bd-->
- **Trivial levar um bloco à identidade:** levar a transformação do bloco a $\mathbf{x}$ exige apenas empurrar os pesos (ou os parâmetros finais $\gamma_2, \beta_2$ da BatchNorm) do ramo residual $g$ para zero.

<!--en:f107f1ae-->
- **Pré-condicionamento em torno da identidade:** mesmo quando $g(\mathbf{x}) \neq \mathbf{0}$, aprender pequenos refinamentos perturbativos em torno de $\mathbf{x}$ é muito mais bem condicionado do que aprender do zero uma transformação completa de coordenadas próxima da identidade.

<!--en:ede30e22-->
::: {.slide title="A Via Expressa de Gradientes da Identidade ao Longo da Profundidade"}

<!--en:45a1a20f-->
[Análise da Jacobiana Reversa]{.kicker}

<!--en:958253b1-->
- **Identidade aditiva $\mathbf{I}$:** desenrola $\mathbf{x}_L = \mathbf{x}_\ell + \sum g_k$, encaminhando gradientes superiores $\partial L / \partial \mathbf{x}_L$ diretamente para camadas iniciais $\mathbf{x}_\ell$ sem multiplicar por matrizes de pesos intermediárias.

<!--en:dbc5ca70-->
::: {.slide title="Atalhos de Identidade vs. Projeção 1×1"}

<!--en:c92c7fa9-->
[Topologia do Bloco]{.kicker}

<!--en:5d018d98-->
O bloco básico `Residual` da ResNet empilha duas convoluções de $3\times 3$ sem viés com normalização em lote, soma o atalho antes da segunda ReLU e usa uma projeção de $1\times 1$ sempre que as dimensões mudam:

<!--en:e249fb2e-->
- **Atalho de identidade (à esquerda, mesma forma):** quando $c_{\textrm{o}} = c_{\textrm{i}}$ e stride $s = 1$, $\mathbf{x}$ é somado diretamente com **zero parâmetros extras**.

<!--en:d69c0764-->
- **Atalho de projeção (à direita, redução de resolução):** quando $c_{\textrm{o}} \neq c_{\textrm{i}}$ ou stride $s = 2$, uma convolução de $1\times 1$ com stride $s$ + BatchNorm projeta $\mathbf{x}$ para igualar o tamanho espacial e a largura de canais.

<!--en:878951c7-->
- **Condição de ramo nulo:** definir $\gamma_2 = \beta_2 = 0$ na segunda BatchNorm zera o ramo residual tanto no modo de treinamento quanto no de avaliação, recuperando $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$ para $\mathbf{x} \ge 0$.

<!--en:b75c468c-->
::: {.slide title="Implementando o Bloco Residual" except="jax"}

<!--en:a4fbb6b9-->
[Implementação em Código]{.kicker}

<!--en:7238f9e5-->
Definir `use_1x1conv` ou `strides != 1` habilita o atalho de projeção de $1\times 1$ `conv3` + `bn3`:

<!--en:cb5c1623-->
::: {.slide title="Implementando o Bloco Residual: Convoluções" only="jax"}

<!--en:a4fbb6b9-2-->
[Implementação em Código]{.kicker}

<!--en:7238f9e5-2-->
Definir `use_1x1conv` ou `strides != 1` habilita o atalho de projeção de $1\times 1$ `conv3` + `bn3`:

<!--en:376dc88d-->
::: {.slide title="Implementando o Bloco Residual: Atalho e Passagem Direta" only="jax"}

<!--en:fd54fe25-->
::: {.slide title="Verificando a Preservação de Forma e a Redução de Resolução com Stride 2"}

<!--en:b1e57915-->
[Verificações de Forma do Bloco]{.kicker}

<!--en:f80f8026-->
::: {.slide title="Teste Controlado: Redes Simples e ResNets de 20 vs. 56 Camadas"}

<!--en:609d293c-->
[Reproduzindo a Degradação]{.kicker}

<!--en:a6240732-->
Para testar a degradação de forma limpa no Fashion-MNIST de $28\times 28$, construímos `DeepNet` ($6n+2$ camadas: um estágio inicial de $3\times 3$ com 16 canais, três estágios de $n$ blocos com larguras 16, 32, 64 e uma cabeça linear com pooling) e comparamos `plain_block` vs. `Residual` em $n=3$ (20 camadas) e $n=9$ (56 camadas):

<!--en:9489ec14-->
- **Redes simples degradam (perda $56 > 20$):** a rede simples de 56 camadas (vermelho tracejado) fica estritamente *acima* da rede simples de 20 camadas (azul tracejado) em todas as épocas, terminando com perda de treinamento de **$0.25\text{--}0.30$ vs. $0.20$**.

<!--en:4b933554-->
- **Atalhos residuais invertem a ordenação (perda $56 < 20$):** adicionar atalhos sem um único parâmetro extra no tronco reduz a ResNet de 56 camadas (vermelho contínuo) para **$0.15\text{--}0.17$**, superando ambos os modelos de 20 camadas ($\approx 0.19$).

<!--en:bd41cc28-->
::: {.slide title="Arquitetura da ResNet-18: Estágio Inicial, Quatro Estágios e Cabeça com Pooling"}

<!--en:1cb9acb5-->
[Arquitetura da ResNet-18]{.kicker}

<!--en:4d7d3831-->
Em escala completa, a ResNet envolve quatro estágios residuais dentro do modelo estágio inicial–corpo–cabeça da GoogLeNet:

<!--en:cb9e0c1b-->
- **Estágio inicial de redução 4× (1 camada com pesos):** uma convolução de $7\times 7$ de 64 canais com stride 2 ($p=3$) + BatchNorm + ReLU + max-pool de $3\times 3$ com stride 2 ($p=1$) mapeia $96\times 96 \to 24\times 24$.

<!--en:7402d91d-->
- **Quatro estágios residuais (16 camadas com pesos):** cada estágio empilha 2 blocos `Residual` com larguras $(64, 128, 256, 512)$. O estágio 1 mantém $24\times 24$; os estágios 2–4 abrem com um bloco de projeção com stride 2 ($24$ $\to$ $12$ $\to$ $6$ $\to$ $3$).

<!--en:f029ef7a-->
- **Cabeça com pooling (1 camada com pesos):** pooling médio global + camada linear $512 \to 10$ ($1 + 16 + 1 = 18$ camadas, **11.18M parâmetros**).

<!--en:9bfa17c0-->
::: {.slide title="Construção de Estágios e Rastreamento de Formas na ResNet-18" layout="tall-output"}

<!--en:a1b2534c-->
[Modelo de Estágios e Formas]{.kicker}

<!--en:d50d524c-->
Em `ResNet.stage`, o primeiro bloco dos estágios 2, 3 e 4 (`not first_block`) reduz altura e largura pela metade enquanto dobra os canais:

<!--en:906819fe-->
::: {.slide title="Treinando a ResNet-18 no Fashion-MNIST"}

<!--en:3078e51d-->
[Evidência Experimental]{.kicker}

<!--en:e48c6213-->
Como a normalização em lote segue cada convolução, a ResNet-18 treina de modo confiável com taxa de aprendizado de pico $\eta_0 = 0.1$ ao longo de 10 épocas no Fashion-MNIST de $96\times 96$:

<!--en:653412df-->
- **Alta acurácia com $4\times$ menos pesos do que a VGG:** alcança **$\approx 93\%$** de acurácia de validação com $11.2\text{M}$ parâmetros ($319\text{M}$ multiplicações-adições em $96\times 96$), igualando a VGG de um quarto da largura ($43.1\text{M}$ parâmetros em $224\times 224$).

<!--en:de20ae78-->
- **Lacuna de memorização sem regularização moderna:** a ResNet-18 leva a perda de treinamento para abaixo de $0.01$ enquanto a perda de validação estaciona perto de $0.27$ — motivando as receitas de aumento de dados e regularização da §{sec_training_recipes}.

<!--en:3f3fd74a-->
::: {.slide title="ResNeXt: Gargalos Mais Largos via Convoluções Agrupadas"}

<!--en:ce700238-->
[ResNeXt e Cardinalidade]{.kicker}

<!--en:fb7cd37a-->
Dobrar a largura de canais quadruplica o custo da convolução densa ($c_{\textrm{i}} c_{\textrm{o}} k^2$). A *ResNeXt* (Xie et al., 2017) alarga o gargalo interno mantendo o custo ao particionar a convolução de $3\times 3$ em $g$ grupos independentes (*cardinalidade*):

<!--en:63b8636d-->
- **Economia agrupada de $3\times 3$:** dividir $b$ canais de gargalo em $g$ grupos de $b/g$ canais reduz os pesos de $3\times 3$ por um fator $g$, de $9b^2$ para $9(b/g)^2 \cdot g = 9b^2/g$.

<!--en:dbeabe0f-->
- **Mistura completa de $1\times 1$:** intercala a camada agrupada de $3\times 3$ entre duas convoluções densas de $1\times 1$ ($c \to b$ e $b \to c$, custando $2cb$ pesos) para que os grupos troquem informação em cada bloco.

<!--en:60e6ed72-->
- **Mais larga com custo equivalente:** a ResNet-50 ($c=256, b=64, g=1$) usa $2(256)(64) + 9(64^2) = 69{,}632$ pesos; a ResNeXt-50 ($b=128, g=32$) dobra a largura do gargalo para $128$ usando $2(256)(128) + 9(128^2)/32 = 70{,}144$ pesos (+0.7%), reduzindo o erro top-1 no ImageNet de **23.9% para 22.2%**.

<!--en:498b2b8d-->
::: {.slide title="Implementando o Bloco ResNeXt" except="jax,tensorflow"}

<!--en:9b7d005a-->
[Código da ResNeXt]{.kicker}

<!--en:3a085d5d-->
`ResNeXtBlock` generaliza `Residual` e o gargalo da ResNet-50 em um único módulo reutilizável:

<!--en:ab635393-->
::: {.slide title="Implementando o Bloco ResNeXt: Convoluções" only="jax"}

<!--en:9b7d005a-2-->
[Código da ResNeXt]{.kicker}

<!--en:3a085d5d-2-->
`ResNeXtBlock` generaliza `Residual` e o gargalo da ResNet-50 em um único módulo reutilizável:

<!--en:ff43aa48-->
::: {.slide title="Implementando o Bloco ResNeXt: Atalho e Passagem Direta" only="jax"}

<!--en:9bbd7673-->
::: {.slide title="Implementando o Bloco ResNeXt: Convoluções" only="tensorflow"}

<!--en:9b7d005a-3-->
[Código da ResNeXt]{.kicker}

<!--en:3a085d5d-3-->
`ResNeXtBlock` generaliza `Residual` e o gargalo da ResNet-50 em um único módulo reutilizável:

<!--en:f2c5645c-->
::: {.slide title="Implementando o Bloco ResNeXt: Atalho e Passagem Direta" only="tensorflow"}

<!--en:d23096d6-->
::: {.slide title="DenseNet: Concatenação vs. Memória Quadrática de Ativação"}

<!--en:f60f1971-->
[DenseNet e Topologias de Salto]{.kicker}

<!--en:8cd321fd-->
Em vez de somar $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$, a *DenseNet* (Huang et al., 2017) concatena a saída de cada camada com *taxa de crescimento* de $r$ canais a todos os mapas de características precedentes:

<!--en:7394b097-->
- **Reúso explícito de características:**
  $$\mathbf{x}_k = [\mathbf{x}_{k-1},\; f_k(\mathbf{x}_{k-1})]$$
  Após $n$ camadas sobre uma entrada de $c$ canais, o tensor tem $c + n r$ canais, e camadas de transição (convolução de $1\times 1$ + avg-pool de $2\times 2$) comprimem a largura entre blocos densos.

<!--en:074c3fd7-->
- **Por que atalhos aditivos venceram na prática (armadilha de memória):** uma DenseNet ingênua aloca um novo buffer concatenado de largura $c + (i-1)r$ em cada camada $i=1,\ldots,n$ para a retropropagação, custando $\sum_{i=1}^n (c + (i-1)r) = nc + \frac{n(n-1)}{2}r = \Theta(n^2 r)$ de memória de ativação (por exemplo, $10{,}368$ canais vs. $3{,}072$ da ResNet em $n=24, c=64, r=32$).

<!--en:939e954f-->
::: {.slide title="ResNets com Pré-Ativação e Conexões de Salto da U-Net"}

<!--en:274d47c8-->
[Variantes e Extensões]{.kicker}

<!--en:80eceb16-->
- **ResNet com pré-ativação (He et al., 2016b):** move $\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$ para dentro de $g(\mathbf{x})$ e remove a ReLU pós-adição para obter uma jacobiana $\mathbf{I}$ exata em profundidade arbitrária.

<!--en:c258091b-->
- **Atalho ResNet-D (He et al., 2019):** antepõe um AvgPool de $2 \times 2$ com stride 2 antes de uma convolução de $1 \times 1$ com stride 1 para que 100% dos pixels sejam amostrados em vez de 25%.

<!--en:207e858a-->
::: {.slide title="Teste de Conceitos: Atalhos, Custo da ResNeXt e Memória da DenseNet"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:475a3a2c-->
Resolva estes três cálculos de projeto:

<!--en:2d7fb78f-->
1. **Armadilha do atalho com stride 2 (ResNet-D):** em um bloco `Residual` com stride 2 sobre um mapa de características de $24\times 24$, `conv3` é uma convolução de $1\times 1$ com stride 2. Que fração das posições espaciais de entrada de $24\times 24$ `conv3` de fato lê, e como a ResNet-D corrige isso?

<!--en:25b2759a-->
2. **FLOPs de bloco da ResNet-50 vs. ResNeXt-50:** para $c = 512$, verifique que um gargalo da ResNet-50 ($b = 128, g = 1$) e um bloco da ResNeXt-50 ($b = 256, g = 32$) têm contagens de parâmetros quase idênticas.

<!--en:24782c56-->
3. **Crescimento de canais na DenseNet:** um bloco denso recebe $c = 64$ canais e executa $n = 4$ camadas com taxa de crescimento $r = 32$. Quantos canais de saída emergem, e quantos canais totais de entrada são lidos ao longo de todas as 4 convoluções?

<!--en:557b98b6-->
**Respostas:**

<!--en:17dd4b9e-->
1. Um kernel de $1\times 1$ com stride 2 amostra apenas cada linha e coluna par — **$1/4$ (25%) dos pixels espaciais**, descartando os outros $75\%$. A ResNet-D antepõe uma camada de pooling médio de $2\times 2$ com stride 2 sem parâmetros antes de uma convolução de $1\times 1$ com stride 1 para que todos os pixels contribuam.

<!--en:f2aecbad-->
2. **ResNet-50:** $2(512)(128) + 9(128^2) = 131{,}072 + 147{,}456 = 278{,}528$ pesos. **ResNeXt-50:** $2(512)(256) + 9(256^2)/32 = 262{,}144 + 18{,}432 = 280{,}576$ pesos (diferença $<0.8\%$ para largura de gargalo $2\times$ maior).

<!--en:c55fdc02-->
3. A largura de saída é $64 + 4(32) = 192$ canais. As 4 camadas leem $64 + 96 + 128 + 160 = 448$ canais de entrada concatenados.

<!--en:3f4e4f9a-->
::: {.slide title="Resumo: Principais Conclusões sobre Redes Residuais"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:277a8607-->
- **ResNet ($\mathbf{x} + g(\mathbf{x})$):** coloca a identidade em $g=0$ ($\mathcal{F} \subseteq \mathcal{F}'$), curando a degradação de redes simples profundas com memória de ativação $O(n \cdot c)$.

<!--en:08978f77-->
- **ResNeXt ($g$ grupos):** reduz os pesos de $3 \times 3$ para $9b^2/g$, dobrando a largura do gargalo $b$ mantendo os FLOPs.

<!--en:7fab2417-->
- **DenseNet ($[\mathbf{x}, f(\mathbf{x})]$):** concatena características com taxa de crescimento $r$ a um custo ingênuo de memória de ativação $O(n^2 r)$.
