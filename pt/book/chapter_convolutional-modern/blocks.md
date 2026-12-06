<!--en:14015428-->
# Blocos, Gargalos e Ramificações: VGG, NiN, GoogLeNet

<!--en:734692bf-->
A AlexNet (:numref:`sec_alexnet`) foi construída camada por camada: um kernel $11 \times 11$ aqui, 384 canais ali e max-pooling após a primeira, a segunda e a quinta convoluções. Ajustar cada camada manualmente é viável para um modelo de oito camadas, mas escalar para vinte ou mais camadas exige regras sistemáticas de projeto. Igualmente notável, a AlexNet concentra 92% de seus 47 milhões de parâmetros dentro de sua cabeça classificadora totalmente conectada — onde eles contribuem com apenas 5% da aritmética e dependem de dropout intenso para evitar memorizar o conjunto de treinamento. Entre 2013 e 2014, três arquiteturas históricas enfrentaram esses gargalos em sequência. Mesmo que os profissionais raramente implantem esses modelos exatos hoje, as ideias estruturais que eles introduziram aparecem em praticamente toda rede convolucional moderna.

<!--en:59f11b2c-->
Primeiro, a *VGG* :cite:`Simonyan.Zisserman.2014` deslocou o projeto de camadas individuais para *blocos* repetíveis de pequenas convoluções $3 \times 3$ seguidas de pooling, transformando uma arquitetura inteira em uma lista compacta de especificações de blocos. Segundo, a *Network in Network* (NiN) :cite:`Lin.Chen.Yan.2013` eliminou por completo a cabeça totalmente conectada inflada, misturando canais em cada pixel por meio de convoluções $1 \times 1$ e reduzindo os mapas de características finais diretamente às pontuações de classe com pooling médio global. Terceiro, a *GoogLeNet* :cite:`Szegedy.Liu.Jia.ea.2015` evitou comprometer-se com um único tamanho de kernel executando múltiplos tamanhos de filtro em paralelo dentro de cada bloco, mantendo as convoluções maiores acessíveis por meio de gargalos de redução de canais $1 \times 1$. Abaixo construímos as três arquiteturas, contamos seus parâmetros e multiplicações-adições exatamente como fizemos para a AlexNet e as treinamos no Fashion-MNIST sob o mesmo escalonamento cosseno para podermos compará-las lado a lado.

<!--en:debe1453-->
## VGG: Blocos como Unidade de Projeto

<!--en:dd8fad6a-->
### Pilhas de Convoluções $3 \times 3$

<!--en:3f6b9c8a-->
Se toda camada convolucional fosse seguida por pooling de stride 2, uma entrada de largura $d$ suportaria no máximo $\lfloor\log_2 d\rfloor$ camadas antes de colapsar para $1 \times 1$ ($224 \to 112 \to 56 \to 28 \to 14 \to 7 \to 3 \to 1$). Aprofundar a rede requer empilhar várias convoluções de stride 1 que preservam a forma em cada resolução espacial antes de reduzir a resolução.

<!--en:71ea682c-->
A VGG :cite:`Simonyan.Zisserman.2014` padronizou kernels $3 \times 3$ — o menor filtro simétrico que captura vizinhos à esquerda/direita e acima/abaixo. Duas camadas $3 \times 3$ empilhadas cobrem o mesmo campo receptivo $5 \times 5$ de uma camada $5 \times 5$ usando $2 \cdot 9c^2 = 18c^2$ pesos em vez de $25c^2$; três camadas $3 \times 3$ empilhadas cobrem uma janela $7 \times 7$ com $27c^2$ pesos em vez de $49c^2$, além de inserir três não linearidades ReLU em vez de uma. Um *bloco VGG* empilha `num_convs` convoluções $3 \times 3$ com preenchimento e ReLU, seguidas de max-pooling $2 \times 2$ com stride 2:

<!--en:0dbd5afd-->
### A Rede VGG

<!--en:76991338-->
Uma rede VGG completa encadeia uma sequência desses blocos e acopla a cabeça densa de classificação da AlexNet: duas camadas ocultas de 4096 unidades com dropout seguidas pela camada de saída. A :numref:`fig_vgg` contrasta a VGG-11 com a AlexNet. Cinco estágios de pooling reduzem pela metade sucessivamente uma entrada de $224 \times 224$ até $7 \times 7$, enquanto a largura de canais dobra de estágio em estágio até atingir 512.

<!--en:078f5220-->
![A AlexNet (à esquerda) e a VGG-11 (à direita) para imagens de canal único de $224 \times 224$ e dez classes; a entrada está na parte inferior. As camadas da AlexNet são escolhidas uma a uma; a VGG repete um único bloco, várias convoluções $3 \times 3$ seguidas de max-pooling, com contagens crescentes de canais.](../img/arch-vgg.svg)

<!--en:eb54da00-->
Como cada bloco VGG é completamente especificado por dois inteiros (seu número de convoluções e sua contagem de canais de saída), todo o tronco convolucional pode ser passado como uma lista de tuplas `(num_convs, out_channels)` (`arch`). Em vez de definir uma única arquitetura rígida, a VGG define uma *família parametrizada*: VGG-11, VGG-16 e VGG-19 compartilham exatamente a mesma classe e diferem apenas em `arch`. Tratar a topologia da rede como dados modulares em vez de código fixo feito à mão é o legado mais duradouro da VGG. Assim como na :numref:`sec_alexnet`, inicializamos todas as redes desta seção com pesos normais de He e vieses zero.

<!--en:4da14f49-->
Assim como na AlexNet, as redes são construídas a partir de contêineres `HybridSequential` e blocos `HybridBlock`, e compiladas em um único grafo por `hybridize()`. A camada `Dense` do Gluon achata sua entrada, de modo que a cabeça não precisa de camada de achatamento.

<!--en:6bf815dd-->
Assim como na AlexNet, o `Trainer` chama `weight_init` em cada camada depois que o primeiro minilote fixa as formas das camadas preguiçosas.

<!--en:c38ad8f5-->
`he()` entrega a cada camada seu próprio inicializador, já que um inicializador do Keras sem semente retorna os mesmos valores a cada chamada.

<!--en:29e469ea-->
O dicionário `init` leva o inicializador de pesos e os fluxos de números aleatórios a cada camada.

<!--en:211ab761-->
`VGG` recebe o tamanho da imagem como `input_shape`, pois as camadas do NNX precisam de seus tamanhos de entrada ao serem construídas: a primeira camada totalmente conectada lê $h w c$ números para um mapa de características final de $h \times w$ pixels e $c$ canais.

<!--en:ce5d79ce-->
A VGG-11, a menor variante do artigo original, empilha cinco blocos com (1, 1, 2, 2, 2) camadas convolucionais e (64, 128, 256, 512, 512) canais — oito camadas convolucionais mais três camadas densas, totalizando 11 camadas parametrizadas. Vamos inspecionar as formas dos tensores intermediários em uma única imagem de $224 \times 224$.

<!--en:c53876b3-->
O bloco convolucional final emite um tensor de $512 \times 7 \times 7$, achatado em 25 088 características que entram na cabeça densa. Contabilizar as camadas como na AlexNet mostra que a VGG-11 contém 128.8 milhões de parâmetros e realiza 7.5 bilhões de multiplicações-adições por imagem — oito vezes a computação da AlexNet. Mais uma vez, parâmetros e computação residem em lugares completamente diferentes: a cabeça densa detém 93% de todos os pesos, e apenas sua primeira matriz de $25{,}088 \times 4096$ responde por 103 milhões de parâmetros.

<!--en:70d292d9-->
### Treinamento

<!--en:7fb7b362-->
Como executar oito vezes a computação da AlexNet é desnecessariamente pesado para uma demonstração no Fashion-MNIST, treinamos uma VGG-11 com um quarto da largura e contagens de canais 16, 32, 64, 128 e 128, que executa 512 milhões de multiplicações-adições por imagem — aproximadamente metade dos 938 milhões da AlexNet. Todas as demais configurações de treinamento coincidem com a :numref:`sec_alexnet`: imagens com resolução aumentada para $224 \times 224$, tamanho de lote 128 e 10 épocas de SGD com o escalonamento de aquecimento e cosseno da :numref:`sec_alexnet`, reutilizando `configure_optimizers` da AlexNet.

<!--en:bec8842c-->
O único hiperparâmetro que varia entre as redes nesta seção é a taxa de aprendizado de pico. Em um pico de 0.1, várias das arquiteturas não normalizadas abaixo ficam perigosamente próximas da instabilidade, ocasionalmente divergindo ou estagnando no acaso; esses modelos são treinados em 0.03. Nossa VGG com um quarto da largura treina suavemente em 0.1 e ganha de 1.5 a 2 pontos percentuais em relação a 0.03, portanto a executamos em 0.1.

<!--en:be5ef793-->
Com o escalonamento cosseno com aquecimento acoplado, treinamos nossa `VGG` com um quarto da largura no Fashion-MNIST de $224 \times 224$ por 10 épocas e armazenamos sua trajetória de validação em `val_acc['VGG']`.

<!--en:53d06342-->
Nossa VGG com um quarto da largura alcança cerca de 93% de acurácia de validação, dois pontos percentuais à frente da AlexNet com aproximadamente metade da aritmética. Para sermos justos, boa parte dessa vantagem reflete a taxa de aprendizado mais alta: no pico de 0.03 da AlexNet, a mesma VGG termina pouco abaixo de 92%, como verificaremos em breve. Observe, porém, o que estreitar o tronco convolucional não resolveu: embora as convoluções tenham encolhido para apenas 0.6 milhão de parâmetros, a cabeça densa ainda mapeia $128 \times 7 \times 7 = 6272$ ativações em 4096 unidades ocultas, respondendo por 42.5 milhões dos 43.1 milhões de parâmetros do modelo — impressionantes 99%. Os blocos regularizaram o corpo da rede, deixando a cabeça tão inflada quanto antes.

<!--en:bfb24bf3-->
## NiN: Convoluções $1 \times 1$ e Pooling Médio Global

<!--en:6abc2384-->
Uma cabeça classificadora densa consome dezenas de milhões de parâmetros porque atribui um peso separado ligando cada coordenada espacial de cada canal a cada unidade oculta. Toda essa capacidade serve a uma única tarefa: resumir os mapas de características finais em logits de classe. A *Network in Network* (NiN) pergunta se podemos dispensar totalmente essa cabeça densa e, ao mesmo tempo, enriquecer a não linearidade dentro de cada bloco convolucional. Lembre-se de que uma convolução padrão seguida por ReLU aplica apenas um filtro linear limiarizado a cada patch local. Para calcular uma função não linear mais rica da mesma janela espacial sem ampliar o kernel, podemos empilhar camadas de mistura de canais por pixel — exatamente as convoluções $1 \times 1$ introduzidas na :numref:`subsec_1x1`.

<!--en:4831b688-->
### Blocos NiN

<!--en:195f8123-->
Como uma convolução $1 \times 1$ aplica a mesma camada totalmente conectada de forma independente em cada pixel, suceder uma convolução espacial com duas convoluções $1 \times 1$ (cada qual acompanhada de ReLU) posiciona um MLP em miniatura de uma camada oculta em cada posição espacial — daí o nome *network in network* (rede em rede). A :numref:`fig_nin` contrasta a cabeça densa da VGG com o final da NiN.

<!--en:4eb38e1a-->
![A cabeça da VGG (à esquerda) e o final da NiN (à direita), ambas para dez classes; a entrada está na parte inferior. A VGG achata seu último mapa de características em camadas totalmente conectadas. Após o dropout, o último bloco da NiN, uma convolução $3 \times 3$ e duas convoluções $1 \times 1$ sem ReLU após a última, emite um canal por classe, e o pooling médio global transforma cada canal em uma pontuação.](../img/arch-nin.svg)

<!--en:7d7f64a2-->
### Pooling Médio Global

<!--en:84f24cf0-->
Em sua espinha dorsal, a NiN espelha os tamanhos iniciais de kernel e as contagens de canais da AlexNet: blocos iniciados por convoluções $11 \times 11$, $5 \times 5$ e $3 \times 3$ de larguras 96, 256 e 384, cada um seguido por max-pooling $3 \times 3$ com stride 2. No topo da rede, contudo, a NiN rompe decisivamente com a AlexNet e a VGG. Após o dropout, um quarto bloco NiN de 384 canais termina em uma convolução $1 \times 1$ cuja contagem de canais de saída é igual ao número de classes (10 no Fashion-MNIST), e o *pooling médio global* calcula a média de cada um desses dez mapas de características sobre todas as coordenadas espaciais para produzir diretamente os dez logits de classe. Com zero parâmetros na cabeça de pooling, o próprio bloco final precisa aprender a produzir respostas espaciais médias elevadas no canal correspondente à classe verdadeira.

<!--en:4b90a4d9-->
Observe um detalhe importante de implementação: quando `num_classes` é passado para `nin_block`, essa convolução final $1 \times 1$ omite a ativação ReLU porque suas saídas são logits brutos de classe. Colocar uma ReLU sobre os logits correria o risco de matar permanentemente uma classe: se todas as posições espaciais do canal de uma classe ficassem negativas em todo o conjunto de dados, seu logit e seu gradiente anulariam-se identicamente, impedindo o SGD de reativá-la.

<!--en:9700d406-->
O pooling médio global traz uma segunda vantagem conceitual além da economia de parâmetros. Como as convoluções são equivariantes à translação e a média sobre todas as coordenadas espaciais é invariante a permutações, as pontuações de classe resultantes não dependem de *onde* um objeto aparece na imagem (a menos de efeitos de borda e stride). Em contraste, uma cabeça densa achatada atribui pesos distintos a cada célula espacial e precisa reaprender cada objeto em cada posição.

<!--en:c178d69b-->
Vamos rastrear as formas dos tensores em uma única entrada de $224 \times 224$.

<!--en:f99ca3ba-->
Exatamente como na AlexNet, as dimensões espaciais descem de 224 para 54, 26, 12 e 5, após o que o bloco NiN final emite dez mapas de pontuação $5 \times 5$ que o pooling médio global colapsa em dez logits. Eliminar a cabeça densa reduz drasticamente a contagem de parâmetros para apenas 3.4 milhões (apenas 7% do tamanho da AlexNet), enquanto a aritmética total permanece comparável em 798 milhões de multiplicações-adições por imagem (contra 938 milhões na AlexNet), pois as convoluções $1 \times 1$ adicionadas deslocam a computação para o corpo convolucional.

<!--en:513da5f5-->
### Treinando a NiN

<!--en:def88d1b-->
Treinamos a NiN com o mesmo escalonamento de otimizador da VGG, usando uma taxa de aprendizado de pico de 0.03 porque execuções em 0.1 ocasionalmente divergem.

<!--en:385f30aa-->
Após 10 épocas, a NiN atinge cerca de 89% de acurácia de validação — cerca de dois pontos abaixo da AlexNet e quatro abaixo de nossa VGG com um quarto da largura. Sua perda de treinamento termina próxima de 0.30 (em comparação com ~0.22 da AlexNet), com a perda de validação acompanhando de perto, o que indica que em 10 épocas a NiN apresenta leve subajuste sem sobreajuste. Como arquitetura isolada, a NiN é modesta para seu custo aritmético; seu impacto duradouro vem das duas primitivas reutilizáveis que popularizou: convoluções $1 \times 1$ de mistura de canais e cabeças de pooling médio global.

<!--en:e79ddcb0-->
### Uma Cabeça com Pooling para a VGG

<!--en:09a0e42f-->
Como a NiN altera simultaneamente o corpo convolucional e a cabeça classificadora, seu resultado isolado não nos diz quanto a cabeça densa estava de fato contribuindo. Para isolar a cabeça de forma limpa, mantemos exatamente o mesmo corpo da VGG com um quarto da largura e sobrescrevemos apenas `VGG.head`. Em `PooledVGG`, o pooling médio global resume os 128 canais de saída do bloco final, e uma única camada linear mapeia essas 128 características diretamente nas dez classes — eliminando 42.5 milhões dos 43.1 milhões de parâmetros da rede (e o mesmo número de multiplicações-adições).

<!--en:52776463-->
Como `PooledVGG`, assim como `NiN`, pode divergir ou colapsar em 0.1, treinamos tanto `VGG` quanto `PooledVGG` na mesma taxa de aprendizado de pico `lr=0.03` e armazenamos suas acurácias finais de validação em `heads`.

<!--en:54984f27-->
`PooledVGG` termina com 89–90% de acurácia de validação, cerca de dois pontos percentuais atrás da `VGG` com cabeça densa (91–92% no mesmo pico de 0.03), com perda de treinamento maior (~0.25 vs. ~0.20). Assim, para esse corpo convolucional estreito treinado por 10 épocas no Fashion-MNIST, a capacidade extra da cabeça densa vale cerca de dois pontos de acurácia — ao custo de 99% dos parâmetros do modelo.

<!--en:ad6b848c-->
## GoogLeNet: Blocos Multirramificados

<!--en:91b674ce-->
Todas as arquiteturas vistas até aqui forçaram o projetista a escolher um único tamanho de kernel em cada camada: $1 \times 1$ mistura canais localmente, $3 \times 3$ captura texturas finas e $5 \times 5$ abrange vizinhanças mais amplas, embora objetos em fotografias reais apareçam em todas as escalas. A GoogLeNet contorna totalmente essa escolha: seu *bloco Inception* processa a mesma entrada por múltiplos tamanhos de kernel em paralelo e concatena suas saídas ao longo do eixo de canais. Executar múltiplos tamanhos de filtro simultaneamente explodiria de forma ingênua tanto os parâmetros quanto a computação, de modo que a GoogLeNet toma emprestada da NiN a convolução $1 \times 1$ como gargalo de redução de dimensionalidade antes de cada filtro espacial custoso.

<!--en:c0b25dcc-->
### O Bloco Inception

<!--en:de521f68-->
Como mostrado na :numref:`fig_inception`, cada bloco Inception divide sua entrada em quatro ramificações paralelas: (1) uma convolução $1 \times 1$; (2) uma redução de canais $1 \times 1$ seguida por uma convolução $3 \times 3$; (3) uma redução de canais $1 \times 1$ seguida por uma convolução $5 \times 5$; e (4) uma camada de max-pooling $3 \times 3$ com stride 1 seguida por uma convolução $1 \times 1$. Cada ramificação aplica preenchimento à entrada para preservar altura e largura espaciais, permitindo concatenar de forma limpa as quatro saídas ao longo da dimensão de canais. As contagens de canais por ramificação funcionam como botões de ajuste que alocam capacidade entre as escalas espaciais. (O nome do bloco faz uma referência bem-humorada ao filme *Inception* e ao meme de aprendizado profundo “precisamos ir mais fundo”.)

<!--en:fd7b1972-->
![O bloco Inception; a entrada está na parte inferior. Quatro ramificações paralelas leem a mesma entrada com diferentes tamanhos de kernel; convoluções $1 \times 1$ reduzem o número de canais antes das convoluções $3 \times 3$ e $5 \times 5$; as saídas das ramificações são concatenadas ao longo da dimensão de canais. As formas correspondem às do primeiro bloco Inception da GoogLeNet em uma entrada de $224 \times 224$.](../img/arch-inception-block.svg)

<!--en:9c4879f5-->
O primeiro bloco Inception da GoogLeNet ilustra vividamente a economia da redução de canais $1 \times 1$. Em uma entrada de $224 \times 224$, ele recebe 192 canais na resolução $28 \times 28$ (:numref:`fig_inception`). Com larguras de ramificação $c_1 = 64$, $c_2 = (96, 128)$, $c_3 = (16, 32)$ e $c_4 = 32$, ele emite $64 + 128 + 32 + 32 = 256$ canais na mesma resolução $28 \times 28$. Aplicar uma convolução $5 \times 5$ diretamente de 192 canais para 32 exigiria $25 \cdot 192 \cdot 32 = 153{,}600$ pesos. Projetar primeiro os 192 canais para 16 custa apenas $192 \cdot 16 = 3{,}072$ pesos na redução $1 \times 1$ mais $25 \cdot 16 \cdot 32 = 12{,}800$ no filtro $5 \times 5$ — 15 872 pesos ao todo, uma redução de quase dez vezes tanto nos parâmetros quanto nas multiplicações-adições. Posicionar uma projeção estreita $1 \times 1$ antes de uma convolução espacial custosa chama-se *gargalo*, e tornou-se uma das primitivas mais amplamente adotadas em visão profunda, reaparecendo na :numref:`subsec_resnext` e na :numref:`sec_efficient_cnns`.

<!--en:95ddcd32-->
### Estágio Inicial, Corpo e Cabeça

<!--en:8fbced55-->
Em nível macro, a GoogLeNet estabeleceu o projeto em três partes *estágio inicial–corpo–cabeça* compartilhado por quase todas as espinhas dorsais modernas de visão. O *estágio inicial* (stem) ingere pixels brutos por meio de uma pilha curta de convoluções padrão e camadas de pooling (aqui três convoluções e dois max-poolings), reduzindo rapidamente a resolução espacial em oito vezes enquanto expande para 192 canais. O *corpo* encadeia nove blocos Inception organizados em três estágios de dois, cinco e dois blocos, separados por max-pooling de stride 2. Por fim, a *cabeça* adota o projeto compacto da NiN: pooling médio global seguido por uma única camada linear classificadora.

<!--en:e6d43d32-->
As larguras de cada ramificação dos nove blocos Inception foram ajustadas manualmente no artigo original em vez de deduzidas de uma fórmula simples. Assim como na VGG, codificamos toda a especificação como dados estruturados — uma tupla de estágios, cada qual contendo uma tupla de configuração por bloco Inception:

<!--en:5edb9d08-->
Passar `arch` para `GoogLeNet` monta o estágio inicial, os três estágios Inception separados por max-pooling e a cabeça com pooling global.

<!--en:3e671361-->
Com cinco operações de redução de resolução com stride 2 no total, três dentro do estágio inicial (a convolução inicial $7 \times 7$ mais dois max-poolings) e duas entre os estágios Inception, a GoogLeNet reduz a resolução espacial por um fator de 32. Para manter ágil o treinamento no Fashion-MNIST, redimensionamos as entradas para $96 \times 96$, de modo que os três estágios Inception operam em $12 \times 12$, $6 \times 6$ e $3 \times 3$, enquanto a profundidade de canais sobe de 192 após o estágio inicial para 480, 832 e 1024.

<!--en:a9a0d159-->
A GoogLeNet é de longe a arquitetura mais profunda desta seção, abrangendo 22 camadas parametrizadas ao longo de seu caminho mais longo (três no estágio inicial, duas por bloco Inception nos nove blocos e a cabeça linear). Assim como na NiN, nós a treinamos com taxa de aprendizado de pico de 0.03 porque execuções ocasionais em 0.1 estagnam no acaso. Tenha um detalhe experimental em mente na comparação a seguir: como treinamos em entradas de $96 \times 96$ em vez de $224 \times 224$, os 6.0 milhões de parâmetros da GoogLeNet exigem apenas 276 milhões de multiplicações-adições por imagem.

<!--en:86c504cb-->
Após 10 épocas, a GoogLeNet termina próxima de 91% de acurácia de validação, igualando a AlexNet na mesma taxa de aprendizado de pico, com perda de treinamento ligeiramente menor (pouco abaixo de 0.20) e perda de validação equivalente (~0.25).

<!--en:8c8caa4a-->
## Comparando as Redes

<!--en:76ffc31a-->
Como o escalonamento cosseno reduz suavemente a taxa de aprendizado até zero, a acurácia de validação na época final é estável nos quatro modelos e nos permite compará-los diretamente:

<!--en:ec6e9425-->
A :numref:`tab_blocks_scoreboard` reúne a LeNet, a AlexNet e todas as quatro arquiteturas desta seção, listando resolução de entrada, contagem de parâmetros, multiplicações-adições por imagem, taxa de aprendizado de pico e acurácia de validação no Fashion-MNIST.

<!--en:2bf8fec3-->
:Parâmetros, multiplicações-adições e acurácia de validação no Fashion-MNIST das redes da :numref:`sec_lenet`, da :numref:`sec_alexnet` e desta seção. As multiplicações-adições são por imagem no tamanho de entrada de treinamento. As acurácias referem-se a 10 épocas na taxa de aprendizado de pico indicada, como intervalos em execuções repetidas; um único valor significa que as execuções concordam dentro de meio ponto. As da LeNet referem-se a 30 épocas com taxa de aprendizado constante.

<!--en:802f11e3-->
| Rede | Entrada | Parâmetros | Multiplicações-adições | Taxa de pico | Acurácia de validação |

<!--en:66e6fc81-->
| LeNet | $28 \times 28$ | 0.06M | 0.4M | 2.0 | 88–90% (30 épocas) |

<!--en:4595ffc4-->
| AlexNet | $224 \times 224$ | 46.8M | 938M | 0.03 | 91% |

<!--en:59c5d0fe-->
| VGG, um quarto da largura | $224 \times 224$ | 43.1M | 512M | 0.1 | 93% |

<!--en:8209b159-->
| VGG, um quarto da largura | $224 \times 224$ | 43.1M | 512M | 0.03 | 91–92% |

<!--en:fe2927cf-->
| VGG, um quarto da largura, cabeça com pooling | $224 \times 224$ | 0.6M | 470M | 0.03 | 89–90% |

<!--en:addf48a5-->
| NiN | $224 \times 224$ | 3.4M | 798M | 0.03 | 89% |

<!--en:8b2c2564-->
| GoogLeNet | $96 \times 96$ | 6.0M | 276M | 0.03 | 91% |

<!--en:21d8f540-->
Três lições destacam-se na :numref:`tab_blocks_scoreboard`:

<!--en:4ea9280a-->
1. **A aritmética bruta não dita a acurácia:** a VGG com um quarto da largura alcança a maior acurácia com metade das multiplicações-adições da AlexNet, enquanto a NiN gasta quase tanta computação quanto a AlexNet e ainda termina dois pontos abaixo.

<!--en:0cf9f67e-->
2. **Gargalos e redução de resolução no estágio inicial cortam drasticamente os orçamentos de parâmetros e pixels:** a GoogLeNet iguala os 91% de acurácia da AlexNet com $8\times$ menos parâmetros (6.0M vs. 46.8M) e entradas de $96 \times 96$ (276M de multiplicações-adições, embora em $224 \times 224$ a GoogLeNet realize ~1.5B de multiplicações-adições).

<!--en:24622eca-->
3. **O pooling médio global troca uma pequena margem de acurácia em troncos estreitos por uma economia massiva de parâmetros:** trocar a cabeça densa de `VGG` por pooling médio global (`PooledVGG`) remove 99% de seus parâmetros (43.1M $\to$ 0.6M) ao custo de ~2 pontos percentuais no Fashion-MNIST, enquanto no ImageNet o corpo mais profundo da GoogLeNet com cabeça de pooling superou de forma decisiva modelos VGG de 144M de parâmetros.

<!--en:af1f2655-->
Observe também um teto compartilhado entre as quatro redes: nenhuma normaliza ativações intermediárias, nenhuma ultrapassa ~22 camadas sem cabeças auxiliares ou pré-treinamento em estágios, e NiN, `PooledVGG` e GoogLeNet tornam-se todas instáveis quando a taxa de aprendizado de pico sobe de 0.03 para 0.1. Na :numref:`sec_batch_norm`, corrigimos diretamente essa fragilidade de escala.

<!--en:30ac03ff-->
## Resumo

<!--en:87cbece4-->
Depois da AlexNet, a visão profunda migrou do projeto manual de camadas individuais para a composição de blocos modulares. A VGG introduziu pilhas repetíveis de convoluções $3 \times 3$ com preenchimento e pooling, mostrando que pequenos kernels empilhados capturam campos receptivos amplos com menos pesos e mais não linearidades, ao mesmo tempo que transformam a topologia da rede em dados. A NiN introduziu a mistura de canais por pixel via $1 \times 1$ e substituiu cabeças classificadoras densas gigantescas (que detêm mais de 90% dos pesos na AlexNet e na VGG) por pooling médio global sem parâmetros. A GoogLeNet combinou ramificações paralelas multiescala com gargalos $1 \times 1$ dentro de uma organização limpa em estágio inicial–corpo–cabeça. No Fashion-MNIST sob um mesmo escalonamento cosseno com aquecimento, a VGG com um quarto da largura lidera em acurácia, a GoogLeNet iguala a AlexNet com um oitavo de seus parâmetros e trocar a cabeça densa da VGG por pooling médio global economiza 99% de seus parâmetros ao custo de cerca de dois pontos percentuais.

<!--en:2294243a-->
## Exercícios

<!--en:e377c9ef-->
1. **VGG-16 a partir de sua configuração.** A VGG-16 empilha 13 camadas convolucionais em cinco blocos com `arch=((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))` e três camadas totalmente conectadas de 4096, 4096 e 1000 unidades em imagens RGB de $224 \times 224$.
    1. Conte seus parâmetros e multiplicações-adições à mão, separadamente para o corpo convolucional e a cabeça totalmente conectada, e verifique seu total contra os 138 milhões de parâmetros reportados por :citet:`Simonyan.Zisserman.2014`.
    1. Qual camada individual detém mais parâmetros? Quais camadas realizam mais multiplicações-adições, e por que várias camadas convolucionais empatam?

<!--en:3e0b32bf-->
1. [code] **Resolução nativa.** As imagens do Fashion-MNIST têm $28 \times 28$, de modo que aumentar a resolução para $224 \times 224$ gasta computação sem adicionar informação.
    1. Treine `VGG` com um quarto da largura (`arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128))`, `lr=0.1`) em imagens redimensionadas para $56 \times 56$ e $84 \times 84$. Indique o tamanho espacial do mapa de características que entra na cabeça densa em cada resolução e compare a acurácia de validação e o tempo por época com a execução em $224 \times 224$.
    1. `GoogLeNet` aceita uma entrada de $28 \times 28$ tal como escrita, pois cada passo de stride 2 usa preenchimento para reduzir a resolução pela metade (arredondando para cima). Calcule a resolução espacial em que cada um dos três estágios Inception opera sobre uma entrada de $28 \times 28$. O que as ramificações $3 \times 3$ e $5 \times 5$ calculam no estágio final?

<!--en:f0cb83fb-->
1. **De onde vem a economia.** ● Usando as contagens por camada desta seção e a :numref:`tab_alexnet_cost`:
    1. Para a VGG-11, `NiN` e `GoogLeNet` em uma imagem de canal único de $224 \times 224$ com 10 classes, divida os parâmetros e as multiplicações-adições entre as camadas convolucionais e a cabeça de classificação.
    1. Em relação à VGG-11, `NiN` economiza mais parâmetros no corpo ou na cabeça? E `GoogLeNet`? Responda às mesmas perguntas para as multiplicações-adições e nomeie a escolha de projeto responsável por cada economia.

<!--en:ab640df9-->
1. [code] **Ablação do Inception com ramificação única.** ● Construa uma variante de `GoogLeNet` cujos blocos Inception mantenham apenas a ramificação $3 \times 3$ com sua redução $1 \times 1$: faça a convolução $3 \times 3$ emitir tantos canais quanto o bloco completo de quatro ramificações e escolha a largura da redução $1 \times 1$ de modo que a contagem de parâmetros de cada bloco fique dentro de 10% do original. Treine ambas as redes no Fashion-MNIST de $96 \times 96$ e compare a acurácia de validação. O que o resultado diz sobre misturar tamanhos de kernel dentro de um bloco?

<!--en:432ec46c-->
[Discussões](https://d2l.discourse.group/t/77)

<!--en:0d4deb7f-->
[Discussões](https://d2l.discourse.group/t/78)

<!--en:f7aec69c-->
[Discussões](https://d2l.discourse.group/t/277)

<!--en:fbf2271e-->
[Discussões](https://d2l.discourse.group/t/18002)

<!--en:a4f10707-->
Blocos, Gargalos e Ramificações: VGG, NiN, GoogLeNet<br>**blocos repetíveis $3\times 3$ · mistura de canais $1\times 1$ · pooling médio global · Inception multirramificado**

<!--en:bd6fc5c8-->
::: {.slide title="Duas Falhas Estruturais no Projeto Camada a Camada da AlexNet"}

<!--en:b8c6532e-->
[Motivação e Gargalos de Projeto]{.kicker}

<!--en:5399ca25-->
- **Listas ad-hoc de camadas:** escolher kernels $11 \times 11$, $5 \times 5$ e $3 \times 3$ camada por camada não oferece um modelo sistemático para redes de 20+ camadas.

<!--en:1829027e-->
- **Cabeça densa de 43M de parâmetros:** detém 92% dos pesos da AlexNet para apenas 5% de seus MACs.

<!--en:0d7a223e-->
- **Três soluções:** **VGG** (blocos $3 \times 3$), **NiN** (convs $1 \times 1$ + pooling médio global) e **GoogLeNet** (gargalos multirramificados $1 \times 1$ em uma estrutura estágio inicial–corpo–cabeça).

<!--en:58f86fd8-->
::: {.slide title="Por Que Empilhar Convoluções Estreitas 3×3 em Vez de Kernels Grandes?"}

<!--en:2a75b96a-->
[VGG: Campo Receptivo por FLOP]{.kicker}

<!--en:19b10211-->
- **Mesmo campo receptivo:** duas camadas $3 \times 3$ abrangem $5 \times 5$; três camadas $3 \times 3$ abrangem $7 \times 7$ ($r = 2k+1$).

<!--en:5394399f-->
- **Menos pesos e MACs:** duas $3 \times 3$ usam $18c^2$ vs. $25c^2$ (**28% menos**); três $3 \times 3$ usam $27c^2$ vs. $49c^2$ (**45% menos**).

<!--en:0eb07bd0-->
- **Não linearidade mais rica:** insere $k$ ativações ReLU em vez de 1.

<!--en:229acbd5-->
::: {.slide title="Implementando um Bloco VGG Reutilizável" except="tensorflow"}

<!--en:d80dad6b-->
[VGG: Código do Bloco Modular]{.kicker}

<!--en:9808143d-->
Um bloco VGG repete `num_convs` convoluções $3\times 3$ com preenchimento ($p=1$, preservando altura e largura) seguidas por max-pooling $2\times 2$ de stride 2 que reduz pela metade as dimensões espaciais:

<!--en:59b4c445-->
::: {.slide title="Implementando um Bloco VGG Reutilizável" only="tensorflow"}

<!--en:d80dad6b-2-->
[VGG: Código do Bloco Modular]{.kicker}

<!--en:1a7057c8-->
Um bloco VGG repete `num_convs` convoluções $3\times 3$ com preenchimento (`padding='same'`, preservando altura e largura) seguidas por max-pooling $2\times 2$ de stride 2 que reduz pela metade as dimensões espaciais:

<!--en:d51ddf7d-->
::: {.slide title="Topologia de Rede como Dados: A Família VGG"}

<!--en:020c4f87-->
[VGG: Arquitetura Parametrizada]{.kicker}

<!--en:cbea8bf4-->
Como cada bloco VGG é definido por uma tupla `(num_convs, out_channels)`, toda uma família de arquiteturas é especificada passando uma lista `arch` para uma única classe:

<!--en:3169cc16-->
- **Especificação da VGG-11:** `arch = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))` (8 convs + 3 camadas densas = 11 camadas).

<!--en:970c1bb9-->
- **Invariante de resolução e largura:** cinco camadas de pooling com stride 2 reduzem pela metade $224$ $\to$ $112$ $\to$ $56$ $\to$ $28$ $\to$ $14$ $\to$ $7$ enquanto os canais dobram $64$ $\to$ $128$ $\to$ $256$ $\to$ $512$, mantendo a computação por camada $h w c^2$ aproximadamente constante entre os estágios.

<!--en:202e9168-->
- **VGG-16 e VGG-19:** basta alterar `arch` para blocos `(2, 2, 3, 3, 3)` ou `(2, 2, 4, 4, 4)` sem modificar o código da classe.

<!--en:8441c2d9-->
::: {.slide title="Formas da VGG-11 e o Gargalo Denso de 103M de Parâmetros" layout="tall-output"}

<!--en:93979781-->
[VGG: Balanço de Recursos]{.kicker}

<!--en:d2880844-->
Inspecionar a VGG-11 em uma entrada de $224\times 224$ mostra que modularizar o tronco convolucional deixou a cabeça classificadora ainda mais inflada do que a da AlexNet:

<!--en:b49e37da-->
- **Tronco convolucional:** 8 camadas mantêm $9.2\text{M}$ de parâmetros (7%) e executam $7.43\text{G}$ de multiplicações-adições (98% da computação — $8\times$ a AlexNet).

<!--en:73437086-->
- **Cabeça densa achatada:** o mapa final de $512 \times 7 \times 7$ é achatado em $25{,}088$ características, fazendo a primeira matriz densa ter $25{,}088 \times 4096 = 102.8\text{M}$ de pesos ($119.6\text{M}$ somando as três camadas densas, ou **93% dos 128.8M de parâmetros da VGG-11**).

<!--en:87522563-->
::: {.slide title="Treinando a VGG-11 com Um Quarto da Largura no Fashion-MNIST"}

<!--en:2483d5f2-->
[VGG: Evidência Experimental]{.kicker}

<!--en:47015710-->
Reduzir as larguras de canais em quatro vezes para `(16, 32, 64, 128, 128)` corta a computação para $512\text{M}$ de multiplicações-adições (metade da AlexNet) e treina de forma limpa na taxa de aprendizado de pico $\eta_0 = 0.1$:

<!--en:3ef4e79c-->
- **Acurácia vs. computação:** a VGG com um quarto da largura atinge **$\approx 93\%$** de acurácia de validação em 10 épocas — 2 pontos à frente da AlexNet com metade da aritmética (e $91\text{--}92\%$ no $\eta_0 = 0.03$ da AlexNet).

<!--en:ff585b8a-->
- **O problema da cabeça persiste:** encolher o tronco reduz os pesos convolucionais para $0.6\text{M}$, mas a cabeça densa ($6272$ $\to$ $4096$ $\to$ $4096$ $\to$ $10$) ainda retém **$42.5\text{M}$ dos $43.1\text{M}$ de parâmetros (99%)**.

<!--en:ff1f6ff2-->
::: {.slide title="NiN: Mistura de Canais por Pixel com Convoluções 1×1"}

<!--en:5f7fef73-->
[Network in Network (NiN)]{.kicker}

<!--en:c9b91b19-->
- **MLP compartilhado por pixel:** sucede cada conv espacial $k \times k$ com duas convs $1 \times 1$ + ReLU entre os canais em cada $(x, y)$.

<!--en:a1d6cc2e-->
::: {.slide title="O Pooling Médio Global Elimina a Cabeça de 43M de Parâmetros"}

<!--en:cdcf1228-->
[NiN: Cabeça Classificadora sem Parâmetros]{.kicker}

<!--en:dd7c2fa2-->
Em vez de achatar mapas de características em enormes camadas densas, a NiN projeta o bloco final diretamente em $K$ canais de classe e calcula a média espacial de cada canal:

<!--en:a30a4c7e-->
- **Agregação espacial sem parâmetros:** o bloco NiN final emite um mapa de características $h \times w$ por classe ($K=10$), e o *pooling médio global* calcula a média de cada mapa $5\times 5$ para obter os $10$ logits de classe:
  $$z_k = \frac{1}{h w} \sum_{x=1}^h \sum_{y=1}^w X_{k, x, y}$$

<!--en:c3881a33-->
- **Invariância à translação embutida:** calcular a média sobre todas as coordenadas $(x,y)$ torna as pontuações de classe invariantes a onde um objeto aparece.

<!--en:a9d7a3bf-->
- **Redução de 14× nos parâmetros:** o total de parâmetros cai dos $46.8\text{M}$ da AlexNet para **$3.4\text{M}$** ($798\text{M}$ de MACs).

<!--en:05cae7ad-->
::: {.slide title="Armadilha Crítica: Nunca Use ReLU nos Mapas Finais de Logits"}

<!--en:ae734a52-->
[NiN: Armadilha de Treinamento e Implementação]{.kicker}

<!--en:862014d0-->
Quando `num_classes` é passado para o `nin_block` final, omitir a ReLU após a última convolução $1\times 1$ é essencial para a treinabilidade:

<!--en:e84c07b7-->
- **Modo de falha de classe morta:** se uma ReLU sucedesse a camada final $1\times 1$, qualquer canal de classe cujos elementos espaciais $5\times 5$ se tornassem todos negativos seria truncado em $0$ em toda parte, produzindo logit $z_k = 0$ e gradiente $\partial L / \partial W = 0$ identicamente — matando permanentemente essa classe.

<!--en:bd649a11-->
- **Treinando a NiN no Fashion-MNIST:** na taxa de aprendizado de pico $\eta_0 = 0.03$, a NiN atinge $\approx 89\%$ de acurácia de validação (perda de treinamento $\approx 0.30$, com leve subajuste em 10 épocas sem sobreajuste).

<!--en:d93000b9-->
::: {.slide title="Ablação Controlada: Pooling Médio Global na VGG"}

<!--en:b89d56ef-->
[Ablação da Cabeça: VGG vs. PooledVGG]{.kicker}

<!--en:4895dc28-->
::: {.slide title="Ablação Controlada: Pooling Médio Global na VGG (cont.)"}

<!--en:b89d56ef-2-->
[Ablação da Cabeça: VGG vs. PooledVGG]{.kicker}

<!--en:69982f19-->
Treinando a `VGG` de cabeça densa na taxa de pico 0.03:

<!--en:c079cd65-->
::: {.slide title="Ablação Controlada: Pooling Médio Global na VGG (resultado)"}

<!--en:b89d56ef-3-->
[Ablação da Cabeça: VGG vs. PooledVGG]{.kicker}

<!--en:1953351b-->
Treinando `PooledVGG` na mesma taxa e exibindo ambas as acurácias finais de validação:

<!--en:8193bca6-->
::: {.slide title="GoogLeNet: Ramificações Paralelas Multiescala e Gargalos"}

<!--en:59573d68-->
[GoogLeNet e o Bloco Inception]{.kicker}

<!--en:ef3a7052-->
Objetos em imagens naturais aparecem em escalas espaciais muito diversas. Em vez de comprometer-se com um único tamanho de kernel por camada, o *bloco Inception* da GoogLeNet executa quatro ramificações paralelas e concatena suas saídas ao longo do eixo de canais:

<!--en:9026cd16-->
- **Quatro escalas espaciais paralelas:**
  1. conv $1\times 1$ ($c_1$ can.): características de canal por pixel.
  2. redução $1\times 1$ $\to$ conv $3\times 3$ ($c_{2,1} \to c_{2,2}$ can.).
  3. redução $1\times 1$ $\to$ conv $5\times 5$ ($c_{3,1} \to c_{3,2}$ can.).
  4. max-pooling $3\times 3$ de stride 1 $\to$ conv $1\times 1$ ($c_4$ can.).

<!--en:87beead4-->
- **Gargalos de redução de dimensionalidade 1×1:** comprimem os canais de entrada $c_{\textrm{i}}$ em um subespaço intermediário estreito antes dos filtros custosos $3\times 3$ e $5\times 5$.

<!--en:beedde80-->
::: {.slide title="Implementando o Bloco Inception de Quatro Ramificações"}

<!--en:e93e07a5-->
[GoogLeNet: Código do Bloco]{.kicker}

<!--en:39cf5573-->
O preenchimento do tipo “same” mantém as saídas das quatro ramificações com o mesmo tamanho para a concatenação de canais:

<!--en:2e7f69b8-->
::: {.slide title="Por Que Gargalos 1×1 Cortam o Custo Espacial em Dez Vezes"}

<!--en:28a40e4d-->
[GoogLeNet: Aritmética do Gargalo]{.kicker}

<!--en:68a442e2-->
- **Ramificação $5 \times 5$ direta ($192 \to 32$):** custa $25 \cdot 192 \cdot 32 = 153{,}600$ pesos ($120.4\textrm{M}$ de MACs em $28 \times 28$).

<!--en:5c6a6e7e-->
- **Com gargalo $1 \times 1$ ($192 \to 16 \to 32$):** custa $3{,}072 + 12{,}800 = 15{,}872$ pesos ($12.4\textrm{M}$ de MACs) — uma **redução de $9.7\times$** tanto em parâmetros quanto em computação.

<!--en:174728c3-->
::: {.slide title="O Modelo Macro Estágio Inicial–Corpo–Cabeça"}

<!--en:d2d1987e-->
[GoogLeNet: Macroarquitetura]{.kicker}

<!--en:764dd9cd-->
A GoogLeNet estabeleceu o modelo macro em três partes herdado por ResNet, MobileNet, ConvNeXt e RegNet:

<!--en:4f9ebdce-->
- **Estágio inicial com redução rápida de resolução:** uma conv $7\times 7$ de stride 2, max-pooling de stride 2, conv $1\times 1$, conv $3\times 3$ e segundo max-pooling de stride 2 reduzem a resolução espacial em $8\times$ enquanto expandem para 192 canais.

<!--en:b3ed955f-->
- **Corpo Inception em três estágios:** empilha 2, 5 e 2 blocos Inception separados por max-pooling de stride 2 ($192$ $\to$ $480$ $\to$ $832$ $\to$ $1024$ canais ao longo de 22 camadas totais com pesos).

<!--en:8bdd7497-->
- **Cabeça de pooling médio global:** calcula a média dos $1024$ canais finais em um vetor de 1024 elementos que alimenta uma camada linear $1024 \to 10$.

<!--en:3ae062cf-->
::: {.slide title="Treinando a GoogLeNet e Comparando Todas as Cinco Arquiteturas"}

<!--en:343fa0a9-->
[Comparação Empírica]{.kicker}

<!--en:ca5a43d2-->
Treinada no Fashion-MNIST de $96\times 96$ com $\eta_0 = 0.03$, a GoogLeNet iguala os 91% de acurácia de validação da AlexNet com $8\times$ menos parâmetros ($6.0\text{M}$ vs. $46.8\text{M}$):

<!--en:bb820883-->
| Modelo | Entrada | Parâm. | MACs | Pico $\eta_0$ | Acurácia de val. |

<!--en:f35a92ba-->
| LeNet (30 ép.) | $28^2$ | 0.06M | 0.4M | 2.0 | 88–90% |

<!--en:9ddbff60-->
| AlexNet | $224^2$ | 46.8M | 938M | 0.03 | 91% |

<!--en:ac4046db-->
| VGG um quarto | $224^2$ | 43.1M | 512M | 0.1 / 0.03 | 93% / 91–92% |

<!--en:cda69361-->
| PooledVGG | $224^2$ | 0.6M | 470M | 0.03 | 89–90% |

<!--en:248691f0-->
| NiN | $224^2$ | 3.4M | 798M | 0.03 | 89% |

<!--en:a66d24a1-->
| GoogLeNet | $96^2$ | 6.0M | 276M | 0.03 | 91% |

<!--en:df4bc07a-->
::: {.slide title="Teste de Conceitos: Projeto de Blocos e Aritmética de Gargalos"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:4b021d66-->
Teste sua compreensão sobre blocos, gargalos e cabeças com pooling:

<!--en:fb2aa204-->
1. **$3\times 3$ empilhadas vs. $7\times 7$:** um estágio opera com $c = 256$ canais. De quantos parâmetros precisa uma pilha de três convoluções $3\times 3$ em comparação com uma única convolução $7\times 7$ (desprezando vieses), e qual campo receptivo ambas abrangem?

<!--en:b826971a-->
2. **Gargalo $3\times 3$ no Inception:** no primeiro bloco Inception da GoogLeNet ($c_{\textrm{i}} = 192$), a ramificação 2 reduz $192 \to 96$ com uma conv $1\times 1$ antes de uma conv $3\times 3$ que emite $128$ canais. Por qual fator a redução $1\times 1$ diminui a contagem de pesos da ramificação em comparação com uma conv $3\times 3$ direta $192 \to 128$?

<!--en:557b98b6-->
**Respostas:**

<!--en:fe0bdd62-->
1. Ambas abrangem um **campo receptivo $7\times 7$**. Três camadas $3\times 3$ usam $3 \cdot 9 \cdot 256^2 = 1{,}769{,}472$ pesos contra $49 \cdot 256^2 = 3{,}211{,}264$ de uma camada $7\times 7$ — economizando $1.44\text{M}$ de pesos ($45\%$) enquanto adicionam duas não linearidades ReLU extras.

<!--en:51ab2409-->
2. $3\times 3$ direta: $9 \cdot 192 \cdot 128 = 221{,}184$ pesos. Com o gargalo $1\times 1$: $192 \cdot 96 + 9 \cdot 96 \cdot 128 = 18{,}432 + 110{,}592 = 129{,}024$ pesos (**redução de $1.71\times$**).

<!--en:1c83799f-->
::: {.slide title="Resumo: Principais Conclusões de VGG, NiN e GoogLeNet"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:6f02fc7f-->
- **VGG (blocos $3 \times 3$):** parametriza a topologia da rede via tuplas de estágio `(num_convs, c)`.

<!--en:7ca3dde1-->
- **NiN ($1 \times 1$ + GAP):** mistura canais por pixel e elimina $>90\%$ dos pesos ao substituir cabeças densas por pooling médio global.

<!--en:a3997cb8-->
- **GoogLeNet (estágio inicial–corpo–cabeça):** ramificações Inception multiescala com gargalos $1 \times 1$ dentro da organização universal em 3 partes.
