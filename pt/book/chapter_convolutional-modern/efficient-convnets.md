<!--en:d1b764e3-->
# Redes Convolucionais Eficientes

<!--en:a3a1ebfa-->
As arquiteturas que estudamos até aqui foram projetadas para liderar rankings acadêmicos de acurácia usando GPUs de data center. Em aplicações reais, porém, um enorme número de redes convolucionais executa em smartphones, câmeras inteligentes, veículos autônomos e placas embarcadas nos quais latência, consumo de memória e gasto de bateria são orçamentos rígidos: um modelo que estoura seu orçamento simplesmente não pode ir para produção, independentemente de sua acurácia em benchmarks. Considere um celular classificando quadros de sua câmera em tempo real. A VGG-16 exige 15.3 bilhões de multiplicações-adições para um único quadro de $224 \times 224$, o que a 30 quadros por segundo equivale a 460 bilhões de multiplicações-adições a cada segundo, enquanto seus 138 milhões de parâmetros em precisão simples consomem 550 MB de RAM ao lado de todos os demais aplicativos do dispositivo. Como podemos reduzir o custo de uma rede convolucional em uma ordem de grandeza, e qual contrapartida em acurácia isso acarreta?

<!--en:c3fd22ce-->
Nesta seção, exploramos três grandes ideias por trás do projeto de redes convolucionais eficientes. A *fatoração* decompõe cada convolução densa em um filtro espacial leve por canal combinado com um misturador de canais $1 \times 1$. O *escalonamento e busca* fixam um bloco construtivo forte e otimizam sistematicamente as profundidades dos estágios, as larguras e a resolução de entrada. A *reparametrização estrutural* treina uma arquitetura multirramificada para facilitar a otimização e depois funde algebricamente essas ramificações em uma única convolução rápida para implantação. Pelo caminho, avaliamos a fatoração diretamente tanto em acurácia quanto em tempo real — e descobrimos uma lição importante: contagens teóricas de multiplicações-adições raramente contam toda a história da velocidade, e o fato de a fatoração superar ou não o simples estreitamento de um modelo denso depende fortemente da escala da tarefa.

<!--en:df769c4e-->
## Redes Separáveis em Profundidade

<!--en:76f7fabc-->
Como convoluções espaciais densas consomem a maior parte da aritmética de uma rede convolucional, o caminho mais direto para a eficiência é fatorar a própria camada convolucional.

<!--en:03abecf8-->
### Convoluções Separáveis em Profundidade

<!--en:0423d65d-->
Uma convolução densa padrão escala com $c_\textrm{i} c_\textrm{o}$ porque cada canal de saída lê todos os canais de entrada por meio de seu próprio filtro espacial. Na :numref:`subsec_resnext`, a convolução em grupo da ResNeXt rompeu esse acoplamento todos-para-todos particionando os canais em $g$ grupos disjuntos, restringindo cada grupo de saída ao seu grupo de entrada correspondente e dividindo tanto os pesos quanto as multiplicações-adições por $g$. Como ilustra a :numref:`fig_conv_groups`, o agrupamento transforma a matriz densa de conectividade entre canais em um padrão diagonal em blocos.

<!--en:644d83f5-->
![Canais de entrada lidos por cada canal de saída, para 8 canais de entrada e 8 de saída. Cada célula sombreada representa um kernel $k_\textrm{h}\times k_\textrm{w}$; $g$ grupos mantêm $1/g$ deles.](../img/conv-groups.svg)

<!--en:768dd916-->
Levemos agora o agrupamento até seu limite extremo: $g = c_\textrm{i} = c_\textrm{o}$, de modo que cada grupo contenha um único canal. Essa *convolução em profundidade* aplica um filtro espacial $k\times k$ de forma independente a cada canal de entrada, sem nenhuma mistura entre canais — o complemento exato de uma convolução $1\times 1$ (:numref:`subsec_1x1`), que mistura todos os canais em cada pixel sem nenhuma interação espacial. Encadear uma convolução em profundidade $k\times k$ e uma convolução *pontual* $1\times 1$ recupera tanto a filtragem espacial quanto a mistura de canais em duas etapas leves, resultando em uma *convolução separável em profundidade* :cite:`chollet2017xception,howard2017mobilenet`. A :numref:`fig_conv_depthwise` contrasta essa fatoração em duas etapas com a convolução densa que ela substitui.

<!--en:67555a41-->
![Três canais de entrada e três de saída com kernels $3\times 3$. Acima: uma convolução densa, na qual cada canal de saída lê todos os canais de entrada por meio de uma pilha própria de kernels. Abaixo: uma convolução em profundidade filtra cada canal separadamente, uma única vez para todos os canais de saída, e uma convolução pontual mistura os canais com uma pilha de kernels $1\times 1$ por canal de saída.](../img/arch-conv-depthwise.svg)

<!--en:43a201dd-->
Vamos quantificar a economia. Para uma saída $h\times w$ e um kernel $k\times k$, uma convolução densa requer $hw\cdot c_\textrm{i} c_\textrm{o} k^2$ multiplicações-adições, ao passo que o par separável em profundidade requer $hw\cdot c_\textrm{i} k^2$ na filtragem espacial mais $hw\cdot c_\textrm{i} c_\textrm{o}$ na mistura pontual. A razão entre elas é

<!--en:b265e527-->
e exatamente a mesma razão vale para as contagens de parâmetros. Na :numref:`fig_conv_depthwise` ($c_\textrm{i} = c_\textrm{o} = k = 3$), a camada densa usa $3 \cdot 27 = 81$ pesos contra $27 + 9 = 36$ do par separável (razão $1/3 + 1/9 = 4/9$). Adicionar mais um canal de saída custa 27 novos pesos na camada densa contra apenas 3 na camada separável. Quando $c_\textrm{o}$ é grande e $k = 3$, a razão aproxima-se de $1/9$: uma redução de quase nove vezes tanto em pesos quanto em aritmética.

<!--en:363f2411-->
Naturalmente, essa economia não sai de graça: ela decorre de uma restrição estrutural sobre o tensor efetivo de filtros. Como o par separável aplica um único filtro espacial $\mathbf{D}_c$ ao canal de entrada $c$ e em seguida combina linearmente esses mapas filtrados com pesos pontuais escalares $P_{o,c}$, ele equivale a uma convolução densa cujos kernels são forçados à forma fatorada $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$. Todos os canais de saída precisam compartilhar o mesmo filtro espacial no canal de entrada $c$ (a menos de um múltiplo escalar), enquanto uma convolução densa pode aprender um filtro arbitrário e independente $k\times k$ para cada par $(o, c)$. Redes eficientes aceitam essa restrição de posto 1 e reinvestem o orçamento liberado em estágios mais profundos ou mais largos.

<!--en:d08249f7-->
Vamos verificar a razão de parâmetros em código para uma camada $3\times 3$ sem viés mapeando 128 canais em 128 canais, na qual a :eqref:`eq_depthwise_sep_ratio` prevê um fator de redução de $(1/128 + 1/9)^{-1} \approx 8.4$.

<!--en:d3afba07-->
As camadas do Keras recebem entradas com canais por último, de modo que `X` abaixo tem forma $(1, 32, 32, c_\textrm{i})$.

<!--en:b1dd828c-->
As camadas do Flax recebem entradas com canais por último, de modo que `X` abaixo tem forma $(1, 32, 32, c_\textrm{i})$.

<!--en:9f0aa01c-->
A camada densa usa 147 456 pesos contra 17 536 do par separável — uma redução exata de $8.4\times$.

<!--en:55a23717-->
No Gluon, `groups=c_i` transforma `nn.Conv2D` em uma convolução em profundidade.

<!--en:46aab459-->
No PyTorch, `groups=c_i` transforma `nn.Conv2d` em uma convolução em profundidade; qualquer valor de `groups` que divida ambas as contagens de canais produz uma convolução em grupo.

<!--en:02da8b14-->
O Keras possui uma camada `DepthwiseConv2D` separada; convoluções em grupo usam o argumento `groups` de `Conv2D`.

<!--en:87f5ad0a-->
No Flax, `feature_group_count=c_i` transforma `nnx.Conv` em uma convolução em profundidade; esse argumento define o número de grupos $g$.

<!--en:692d2590-->
### MobileNet

<!--en:2e418b6b-->
A *MobileNet* :cite:`howard2017mobilenet` ampliou as convoluções separáveis em profundidade para formar uma espinha dorsal completa voltada a dispositivos móveis. Após uma única convolução densa no estágio inicial, todas as camadas usam o bloco da :numref:`fig_dws_block`: uma convolução em profundidade $3 \times 3$ seguida por uma convolução pontual $1 \times 1$, cada qual acompanhada de normalização em lote e ReLU. A redução de resolução espacial é tratada diretamente por convoluções em profundidade com stride 2 (evitando camadas separadas de pooling), e o modelo termina com o pooling médio global da NiN e uma única camada linear (:numref:`sec_nin`). O ganho no ImageNet foi impressionante: a MobileNet ficou a menos de um ponto percentual da VGG-16 (70.6% vs. 71.5% de acurácia top-1) usando apenas 0.57 bilhão de multiplicações-adições e 4.2 milhões de parâmetros — $27\times$ menos aritmética e $33\times$ menos parâmetros.

<!--en:7d025d59-->
![Um bloco separável em profundidade de $c_\textrm{i}$ para $c_\textrm{o}$ canais. A convolução em profundidade $3 \times 3$ filtra cada canal de entrada separadamente; a convolução pontual $1 \times 1$ mistura os canais em cada posição; normalização em lote e uma ReLU sucedem cada convolução.](../img/arch-dws-block.svg)

<!--en:4e6314e8-->
### O Gargalo Invertido

<!--en:8f1af9d0-->
Lembre-se de que um gargalo clássico da ResNet ou da ResNeXt (:numref:`subsec_resnext`) *comprime* os canais antes de seu filtro espacial: uma camada $1 \times 1$ espreme uma representação larga em um subespaço estreito para que a custosa convolução densa $3 \times 3$ permaneça viável, e uma segunda camada $1 \times 1$ volta a expandir os canais. Quando a camada $3 \times 3$ é *em profundidade*, porém, essa lógica se inverte por completo. Uma convolução em profundidade é barata mesmo sobre mapas largos de características e, como aprende apenas um filtro espacial por canal, na verdade se beneficia de operar em alta largura.

<!--en:a8fa9a28-->
A *MobileNetV2* :cite:`sandler2018mobilenetv2` portanto *inverte* o gargalo. A via residual permanece estreita (digamos, 24 canais); dentro do bloco, uma expansão $1 \times 1$ a amplia em seis vezes para 144 canais, uma convolução em profundidade $3 \times 3$ filtra esse espaço expandido e uma projeção linear $1 \times 1$ comprime de volta para 24 canais. De forma crucial, a projeção final omite a ReLU: aplicar uma ReLU a um gargalo muito estreito zera coordenadas negativas e descarta permanentemente informações que camadas posteriores não conseguem recuperar. A :numref:`fig_inverted_bottleneck` coloca lado a lado os gargalos padrão e invertido.

<!--en:e017f202-->
![Um bloco de gargalo da ResNet (à esquerda) e um gargalo invertido da MobileNetV2 (à direita); a entrada está na parte inferior. O gargalo estreita 256 canais para 64 antes de uma convolução densa $3 \times 3$ e volta a alargá-los. O gargalo invertido alarga 24 canais para 144 antes de uma convolução em profundidade $3 \times 3$, que aprende um filtro por canal, e projeta de volta para 24 sem ReLU; a conexão residual une as extremidades estreitas.](../img/arch-inverted-bottleneck.svg)

<!--en:9fe940b3-->
Como o atalho residual conecta as extremidades estreitas em vez dos interiores largos, apenas tensores compactos persistem na memória entre os blocos — uma grande vantagem em processadores móveis nos quais a RAM para ativações costuma ser mais escassa do que o armazenamento flash para os pesos. Reencontraremos exatamente essa geometria de gargalo invertido (com um kernel em profundidade maior de $7 \times 7$ deslocado para o início) na ConvNeXt (:numref:`sec_convnext`).

<!--en:2137ad92-->
### Uma Mini-MobileNet

<!--en:92cf26f6-->
Para testar na prática a fatoração separável em profundidade no Fashion-MNIST, construímos uma rede compacta no estilo MobileNetV1 usando o bloco limpo da :numref:`fig_dws_block`, mantendo a própria fatoração em destaque. Como toda convolução é seguida por normalização em lote, todas as convoluções omitem vieses, e todos os pesos convolucionais e lineares usam inicialização de He (:numref:`sec_numerical_stability`).

<!--en:27895821-->
Assim como na VGG (:numref:`sec_vgg`), a arquitetura é especificada de forma limpa como uma lista de pares `(out_channels, stride)`. Um estágio inicial $3 \times 3$ de stride 2 eleva a entrada de canal único para 32 canais com metade da resolução; sete blocos separáveis em profundidade dobram então os canais e dividem pela metade a resolução espacial três vezes; e o pooling médio global mais uma cabeça linear emitem os dez logits de classe.

<!--en:2ce722e9-->
Aqui também atualizamos o otimizador para SGD com momento 0.9, que acumula uma média móvel exponencialmente ponderada dos gradientes passados de modo que os tamanhos efetivos de passo podem atingir até dez vezes um passo de SGD puro na mesma taxa de aprendizado (:numref:`sec_momentum`). Por conta dessa mudança de otimizador, não compare as acurácias brutas daqui diretamente com as execuções de SGD puro da ResNet-18 na :numref:`sec_resnet`. Como antes, a taxa de aprendizado decai suavemente até zero ao longo de um meio-cosseno (:numref:`sec_alexnet`) nos `num_steps` passos de treinamento (4690 minilotes para 10 épocas), usando aqui o escalonador cosseno nativo de cada framework sem aquecimento.

<!--en:ba2d0b68-->
Vamos contar os parâmetros treináveis de `MiniMobileNet` e comparar com uma contrapartida densa; salvamos `num_params` em `d2l` para reutilização nas seções seguintes.

<!--en:3fc40ed4-->
`MiniMobileNet` contém 542 474 parâmetros treináveis. Substituir cada bloco separável por uma convolução densa comum $3 \times 3$ entre as mesmas larguras exigiria $9 \sum_l c_{\textrm{i},l}\, c_{\textrm{o},l} = 4{,}663{,}296$ pesos apenas nos sete blocos — $8.8\times$ os 530 528 pesos de nossas camadas separáveis, aproximando-se do teto assintótico de $9\times$ à medida que a largura de canais chega a 512.

<!--en:99381c15-->
### Aritmética, Acurácia e Tempo

<!--en:e9057bcb-->
De quanta acurácia a fatoração abre mão, e quanta velocidade em tempo real ela realmente proporciona? Para descobrir, construímos primeiro `VGGSmall`, uma rede densa no estilo VGG (:numref:`sec_vgg`) equiparada à *contagem de parâmetros* de `MiniMobileNet`. Como cada camada densa $3 \times 3$ usa cerca de nove vezes mais pesos do que um bloco separável, igualar o orçamento de parâmetros limita `VGGSmall` a 128 canais onde `MiniMobileNet` chega a 512. Ambos os modelos compartilham normalização em lote, inicialização de He, cabeça de pooling médio global e exatamente o mesmo escalonamento de treinamento. Lembre-se de que equiparar parâmetros permite que tanto o tipo de camada quanto a largura de canais variem juntos.

<!--en:42b473c7-->
Antes de iniciar o treinamento, vamos contabilizar as multiplicações-adições exatas em entradas de $96 \times 96$. Com preenchimento do tipo “same” e stride $s$, uma entrada $h \times h$ é mapeada em lado $\lceil h/s \rceil$, e uma convolução em grupo $k \times k$ com $g$ grupos custa $k^2 c_\textrm{i} / g$ multiplicações-adições por elemento de saída.

<!--en:9bb59df6-->
Apesar de ter contagem equivalente de parâmetros, `VGGSmall` executa 385 milhões de multiplicações-adições por imagem, enquanto `MiniMobileNet` precisa de apenas 50 milhões — $7.7\times$ menos aritmética. Essa diferença reflete *onde* cada modelo aloca seus pesos: `VGGSmall` aplica filtros densos sobre mapas de características de alta resolução de $96 \times 96$ a $24 \times 24$, ao passo que quase três quartos dos pesos de `MiniMobileNet` ficam em suas duas últimas camadas pontuais atuando sobre grades minúsculas de $6 \times 6$.

<!--en:f0b54cc4-->
Em hardware de borda, contudo, a comparação decisiva ocorre sob *aritmética igual*. Para reduzir `VGGSmall` às 50 milhões de multiplicações-adições de `MiniMobileNet`, encolhemos todas as contagens de canais por um fator de ~2.8 para `(11, 23, 46, 46)` (`narrow` acima), restando apenas 76 000 parâmetros — um sétimo da contagem de pesos de `MiniMobileNet`. Vamos treinar os três modelos por 10 épocas no Fashion-MNIST de $96 \times 96$.

<!--en:5877a09f-->
Contagens de operações medem aritmética, não tempo decorrido. Para ver como multiplicações-adições se traduzem em latência real, medimos passagens diretas de inferência em lotes de 128 imagens na GPU — aquecendo uma vez e sincronizando o dispositivo antes de ler o relógio (:numref:`subsec_async_dispatch`).

<!--en:65b3d15b-->
A :numref:`tab_dws_vs_dense` resume os três modelos em execuções repetidas, reportando a acurácia de validação ao lado da latência da passagem direta de cada modelo normalizada pela de `MiniMobileNet`.

<!--en:afc4bc70-->
:Mini-MobileNet comparada a uma rede densa no estilo VGG com aproximadamente o mesmo número de parâmetros e a uma versão estreita com aproximadamente o mesmo número de multiplicações-adições (Fashion-MNIST em $96 \times 96$, 10 épocas; acurácia de validação e razão do tempo da passagem direta em execuções repetidas).

<!--en:3f3239aa-->
| Modelo | Parâmetros | Multiplicações-adições | Acurácia de validação | Tempo direto |

<!--en:5accfe08-->
| Mini-MobileNet | 542 474 | 50.3 milhões | 91–92% | 1 |

<!--en:84a10f56-->
| Estilo VGG | 583 594 | 384.9 milhões | 93.5–94% | 2–3.5 |

<!--en:e0caa43a-->
| Estilo VGG, estreita | 75 854 | 49.1 milhões | 93% | 0.5–0.8 |

<!--en:a54a2084-->
Três lições saltam aos olhos na :numref:`tab_dws_vs_dense`:

<!--en:47dec844-->
1. **Equiparar parâmetros não é equiparar computação:** com ~550K parâmetros, `VGGSmall` supera `MiniMobileNet` em ~2 pontos percentuais executando $7.7\times$ mais multiplicações-adições (mantendo a resolução completa de $96 \times 96$ em seu estágio inicial e aprendendo kernels densos irrestritos).

<!--en:350d827e-->
2. **Com aritmética equiparada em um conjunto de dados pequeno, estreitar supera fatorar:** encolher `VGGSmall` para 50M de multiplicações-adições (`VGG-style, narrow`, 76K parâmetros) supera `MiniMobileNet` em ~1 ponto *e* executa mais rápido. Pela :eqref:`eq_depthwise_sep_ratio`, a fatoração em profundidade compensa mais em contagens largas de canais (economizando $5\times$ em $c = 11$ contra quase $9\times$ em $c = 512$); o Fashion-MNIST de 10 classes cabe confortavelmente em camadas densas estreitas, ao passo que o ImageNet de 1000 classes exige estágios largos nos quais estreitar uma rede densa sufoca a capacidade.

<!--en:1e9eb4dd-->
3. **Multiplicações-adições são um indicador fraco da latência real em GPU:** uma redução aritmética de $7.7\times$ produz uma aceleração de apenas $2\text{--}3.5\times$ porque uma camada densa $3 \times 3$ realiza $9c_\textrm{o}$ multiplicações-adições por leitura de entrada (alta intensidade aritmética), enquanto uma camada em profundidade $3 \times 3$ realiza apenas 9 multiplicações-adições por leitura de entrada, deixando a GPU limitada por largura de banda de memória.

<!--en:cd448cb3-->
## Escalonando e Buscando

<!--en:a3ca54f7-->
A MobileNet fixa um bloco construtivo eficiente e escolhe à mão as larguras dos estágios. Duas perguntas naturais surgem em seguida: como devemos ampliar uma arquitetura base quando há mais computação disponível, e pode a otimização automatizada escolher larguras, profundidades e resoluções de estágio melhor do que a tentativa e erro humana?

<!--en:af2c2a66-->
### Escalonamento Composto

<!--en:be09a483-->
Contabilizar a computação esclarece de imediato a questão do escalonamento: a aritmética de uma rede convolucional cresce linearmente com a profundidade, quadraticamente com a largura de canais (via $c_\textrm{i} c_\textrm{o}$) e quadraticamente com a resolução de entrada (via $hw$). Expandir qualquer dimensão isolada logo esbarra em retornos decrescentes: um modelo muito profundo sobre miniaturas minúsculas carece de detalhes finos para analisar, ao passo que imagens de alta resolução exigem mais camadas para que os campos receptivos abranjam objetos grandes. O *escalonamento composto* :cite:`tan2019efficientnet` amplia as três dimensões em compasso: cada passo de escala multiplica a profundidade por 1.2, a largura por 1.1 e a resolução por 1.15, dobrando aproximadamente a computação total ($1.2 \cdot 1.1^2 \cdot 1.15^2 \approx 1.92$). Um único ajuste inteiro gera agora toda uma família: três passos produzem uma rede $1.7\times$ mais profunda e $1.3\times$ mais larga sobre imagens $1.5\times$ maiores com cerca de $7\times$ a computação.

<!--en:2c425c8f-->
### Busca de Arquitetura

<!--en:147c0036-->
Para projetar a própria rede base, a EfficientNet usou *busca de arquiteturas neurais* (NAS) sobre pilhas de blocos de gargalo invertido, otimizando uma função objetivo que equilibra acurácia e contagem de multiplicações-adições. Como nosso benchmark de tempo na GPU acabou de demonstrar, otimizar multiplicações-adições teóricas pode enganar em hardware real. A *EfficientNetV2* :cite:`tan2021efficientnetv2` substituiu as multiplicações-adições pela velocidade medida de treinamento e pela contagem de parâmetros em seu objetivo de busca; notavelmente, a busca trocou automaticamente blocos em profundidade nos primeiros estágios de alta resolução por convoluções densas padrão $3 \times 3$, que executam mais rápido em aceleradores apesar de realizarem mais aritmética. Em ambas as gerações, a engenharia humana projetou as primitivas centrais, enquanto a busca automatizada distribuiu larguras, profundidades e resoluções entre os estágios.

<!--en:64310170-->
### Portões Squeeze-and-Excitation

<!--en:41fc5d22-->
Os blocos de gargalo invertido encontrados pela EfficientNet incluem um módulo leve extra logo após a convolução em profundidade: um portão *squeeze-and-excitation* (SE) :cite:`Hu.Shen.Sun.2018`. Enquanto uma convolução agrega informações apenas sobre uma janela espacial local, um portão SE permite à rede reponderar dinamicamente canais inteiros de características usando o contexto global da imagem. Ele *comprime* (squeeze) cada um dos $c$ canais em um único escalar via pooling médio global, passa esse resumo $c$-dimensional por um minúsculo MLP de gargalo de duas camadas (largura oculta $c/r$ com ReLU, largura de saída $c$ com sigmoide, a *excitação*) e multiplica cada canal do mapa de características por seu portão previsto em $(0, 1)$. Com razão de redução $r$, o MLP adiciona apenas ~$2c^2/r$ parâmetros e opera sobre um único vetor por imagem em vez de cada pixel, tornando desprezível seu custo aritmético. Conceitualmente, o SE atua como um mecanismo simples de atenção por canal — antecipando as camadas gerais de atenção do :numref:`chap_attention`.

<!--en:b40dde8f-->
Como portões SE proporcionam ganhos consistentes de acurácia com custo computacional quase nulo, eles aparecem em toda a MobileNetV3 e na RegNetY (:numref:`sec_cnn-design`, em que o Exercício :exref:`ex_cnn-design-regnety` adiciona SE à RegNet). Implementar um bloco SE exige apenas poucas linhas: pooling global, duas camadas lineares e reescalonamento por canal.

<!--en:d04b00ef-->
Com $c = 32$ e $r = 4$, o módulo SE adiciona apenas $2 \cdot 32^2 / 4 = 512$ pesos e 40 vieses, preservando a forma exata do tensor e encaixando-se diretamente em qualquer bloco.

<!--en:3816b7ca-->
## Reparametrização Estrutural

<!--en:f5df6932-->
### O Bloco RepVGG

<!--en:a63a231f-->
A ResNet (:numref:`sec_resnet`) estabeleceu que blocos multirramificados com caminhos de atalho são drasticamente mais fáceis de otimizar do que pilhas sequenciais simples. No momento da inferência, contudo, ramificações paralelas impõem sobrecarga real de sistemas: cada ramificação precisa ser lançada separadamente e mantida viva na memória até o ponto de soma, reduzindo a utilização do hardware. Uma pilha sequencial simples de convoluções $3 \times 3$, em contraste, é ideal para aceleradores: um único kernel denso altamente otimizado por camada e um único buffer de ativações ativo. A *RepVGG* :cite:`ding2021repvgg` conquista o melhor dos dois mundos desacoplando a topologia de treinamento da topologia de inferência. Durante o treinamento, cada camada soma três ramificações paralelas antes da ReLU: uma convolução $3 \times 3$, uma convolução $1 \times 1$ e um caminho identidade, cada qual com sua própria normalização em lote (:numref:`fig_repvgg_reparam`). Encerrado o treinamento, cada ramificação é puramente linear em sua entrada, de modo que todas as três são algebricamente *fundidas em uma única convolução $3 \times 3$* que calcula exatamente a mesma função. Treinamos uma rede residual multirramificada e implantamos uma rápida pilha VGG simples.

<!--en:224c6169-->
![Reparametrização estrutural. No treinamento, cada camada da RepVGG soma três ramificações: uma convolução $3 \times 3$, uma convolução $1 \times 1$ e uma identidade, cada uma com normalização em lote. Na inferência, as ramificações são absorvidas em uma única convolução $3 \times 3$ com viés; as duas redes calculam a mesma função.](../img/arch-repvgg-reparam.svg)

<!--en:0eb460b2-->
### Fundindo as Ramificações

<!--en:cb473a65-->
Colapsar as três ramificações em uma única convolução requer três passos simples de álgebra linear. Primeiro, em modo de inferência a normalização em lote é uma transformação afim fixa por canal — subtraindo a média móvel $\mu_o$, dividindo por $\sqrt{\sigma_o^2 + \epsilon}$, multiplicando por $\gamma_o$ e somando $\beta_o$. Absorver essa transformação afim diretamente em uma convolução precedente com kernel $\mathbf{W}$ e viés $b_o$ (indexados pelo canal de saída $o$) fornece um kernel e um viés fundidos equivalentes:

<!--en:cde7613e-->
O kernel de cada canal de saída é simplesmente multiplicado por seu fator de normalização, enquanto o viés fundido absorve todos os deslocamentos independentes da entrada (por exemplo, $\gamma_o = 2$, $\sigma_o^2 + \epsilon = 16$, $\mu_o = 1$, $\beta_o = 1$ e $b_o = 0$ fornecem $\hat{\mathbf{W}}_o = \mathbf{W}_o / 2$ e $\hat{b}_o = 1 - 0.5 = 0.5$). Como as convoluções de `RepVGGBlock` não têm vieses, `fuse_bn` abaixo implementa o caso $b_o = 0$. Observe que a absorção de BN é inteiramente geral e aplicada rotineiramente por compiladores de inferência a qualquer par `Conv + BN`.

<!--en:3a411048-->
Segundo, expressamos as outras duas ramificações como convoluções $3 \times 3$: um kernel $1 \times 1$ é simplesmente um kernel $3 \times 3$ preenchido com zeros por um pixel ao redor do centro, e o mapeamento identidade é uma convolução $3 \times 3$ cujo kernel $\mathbf{W}^{\textrm{id}}_{o,i}$ vale 1 na posição central quando $i = o$ e 0 em todas as demais posições. Terceiro, pela linearidade da convolução, somar as saídas de três convoluções paralelas sobre a mesma entrada é idêntico a aplicar uma única convolução cujo kernel é a soma dos três kernels absorvidos e cujo viés é a soma dos três vieses absorvidos (:numref:`fig_repvgg_kernels`).

<!--en:888fb74f-->
![Os kernels de um canal de saída $o$ aplicados ao canal de entrada $i = o$, após a normalização em lote ter sido absorvida em cada ramificação (valores ilustrativos; após a absorção, o elemento central da identidade vale $\gamma_o/\sqrt{\sigma_o^2+\epsilon}$ em vez de 1). O kernel $1 \times 1$ preenchido e o kernel identidade são não nulos apenas no centro, de modo que o kernel fundido difere da ramificação $3 \times 3$ apenas ali. Para $i \neq o$, o kernel identidade é zero.](../img/arch-repvgg-kernels.svg)

<!--en:2359a2f7-->
Como a fusão depende das estatísticas móveis em modo de inferência, testamos `fuse_block` rigorosamente: primeiro passamos vários lotes de treinamento (média 1, desvio padrão

<!--en:eefd35e9-->
2) por `RepVGGBlock` para que suas estatísticas móveis se afastem de 0 e 1, aleatorizamos $\gamma_o$ e $\beta_o$ para que todos os termos da :eqref:`eq_bn_fold` sejam exercitados e, em seguida, comparamos a discrepância absoluta máxima entre o bloco multirramificado em modo de inferência e a única convolução fundida em dados novos.

<!--en:bb4f4ead-->
O TensorFlow executa por padrão convoluções float32 em GPUs NVIDIA recentes no formato TF32 de precisão reduzida (:numref:`sec_numerics`). Desativamos o TF32 para que o teste meça a fusão, e não o arredondamento da convolução.

<!--en:1dc72969-->
A discrepância máxima é da ordem de $10^{-6}$ (puro arredondamento em ponto flutuante de precisão simples), confirmando equivalência funcional exata. Embora a contagem de pesos caia apenas um décimo (de $10c^2$ para $9c^2$), a execução em tempo real simplifica-se drasticamente: uma convolução densa e um único tensor ativo de ativações substituem duas convoluções, três normalizações, duas adições e três buffers simultâneos de características.

<!--en:29e6fc49-->
### Quantização após a Fusão

<!--en:d7545c91-->
A implantação no mundo real introduz uma ressalva sutil que a álgebra exata em ponto flutuante deixa passar. Para economizar energia e largura de banda de memória, aceleradores de borda quantizam amplamente pesos e ativações para inteiros de 8 bits, mapeando a faixa dinâmica de cada tensor em apenas 256 níveis uniformemente espaçados. Como o kernel fundido da RepVGG soma três ramificações normalizadas em lote de forma independente cujas escalas pós-absorção podem diferir por ordens de grandeza, os pesos e ativações fundidos frequentemente desenvolvem faixas dinâmicas de cauda pesada mal representadas por 256 níveis discretos. O impacto pode ser catastrófico: uma quantização ingênua pós-treinamento de 8 bits derruba uma RepVGG-B0 fundida de 75.1% para 40.2% de acurácia top-1 no ImageNet, enquanto uma ResNet padrão perde apenas uma fração de ponto :cite:`chu2024qarepvgg`. Regularizar as escalas das ramificações durante o treinamento resolve o problema, deixando uma importante lição de engenharia: equivalência algébrica exata em FP32 não garante equivalência sob quantização de baixa precisão.

<!--en:30ac03ff-->
## Resumo

<!--en:50fe9e47-->
Redes convolucionais eficientes elevam latência, memória e energia a objetivos de projeto de primeira classe ao lado da acurácia. Convoluções separáveis em profundidade fatoram a filtragem espacial da mistura de canais, reduzindo o custo da camada para $1/c_\textrm{o} + 1/k^2$ do custo de uma convolução densa, enquanto o gargalo invertido da MobileNetV2 mantém a via residual estreita para minimizar o pico de memória de ativação. No Fashion-MNIST, a `MiniMobileNet` fica atrás de uma rede densa com o mesmo número de parâmetros por cerca de dois pontos ao realizar $7.7\times$ menos multiplicações-adições, mas executa apenas $2\text{--}3.5\times$ mais rápido porque camadas em profundidade de baixa intensidade são limitadas pela largura de banda de memória; além disso, estreitar a rede densa para o mesmo orçamento aritmético supera a `MiniMobileNet` tanto em acurácia quanto em velocidade nessa pequena tarefa. Além da fatoração de camadas, o escalonamento composto e a busca de arquitetura sensível à latência alocam profundidade, largura e resolução entre estágios, portões squeeze-and-excitation adicionam reponderação global de canais a um custo aritmético desprezível e a reparametrização estrutural treina blocos de múltiplos ramos que se fundem em convoluções simples rápidas no momento da inferência (exigindo cuidado na quantização pós-fusão). Tendo examinado a eficiência manualmente e por busca de modelo único, voltamo-nos a seguir para receitas de treinamento, modernização sistemática da ResNet e espaços de projeto de arquiteturas em nível populacional.

<!--en:2294243a-->
## Exercícios

<!--en:0e537f07-->
1. **Permutação de canais entre grupos (ShuffleNet).** ● Convoluções agrupadas podem ser misturadas sem pesos densos de $1 \times 1$ :cite:`Zhang.Zhou.Lin.ea.2018`. Siga uma convolução agrupada de $k \times k$ ($c_\textrm{i} \to c_\textrm{o}$ canais, $g$ grupos) com uma permutação fixa dos $c_\textrm{o}$ canais intermediários e uma segunda convolução agrupada ($c_\textrm{o} \to c_\textrm{o}$, $g$ grupos). Encontre a condição sobre $g$ e $c_\textrm{o}$ sob a qual uma permutação permite que cada canal de saída da segunda camada dependa de todos os $c_\textrm{i}$ canais de entrada e construa essa permutação explicitamente.

<!--en:b8d1a2e9-->
1. [code] **Multiplicador de largura.** Adicione um multiplicador de largura $m$ a `MiniMobileNet` que escalone a contagem de canais de cada estágio por $m$ :cite:`howard2017mobilenet`. Preveja como a contagem de parâmetros e as multiplicações-adições escalonam com $m$ e verifique sua previsão em $m = 0.5$ usando `num_params` e `mobilenet_macs`.
   :exlabel:`ex_efficient-convnets-width-multiplier`

<!--en:25356823-->
1. [code] **Fusão da normalização em lote com viés.** Estenda `fuse_bn` para uma convolução precedente que possua um viés não nulo $b_o$ usando a :eqref:`eq_bn_fold` e verifique numericamente que o par `Conv + BN` em modo de inferência concorda com a única convolução fundida dentro de $10^{-6}$. Por que nenhum kernel e viés fixos conseguem reproduzir a saída de `Conv + BN` quando a normalização em lote executa em modo de *treinamento*?

<!--en:9393b933-->
1. [code] **O gargalo invertido da MobileNetV2.** ● A MobileNetV2 :cite:`sandler2018mobilenetv2` substitui o bloco da :numref:`fig_dws_block` por um gargalo invertido: uma expansão de $1 \times 1$ por um fator $t = 6$, uma convolução em profundidade de $3 \times 3$, uma projeção de $1 \times 1$ *linear* (sem ReLU) e um atalho residual sempre que as formas de entrada e saída coincidem.
    1. Implemente o bloco de gargalo invertido com $t = 6$ e substitua os blocos de `MiniMobileNet` por ele, escolhendo as larguras dos estágios de modo que a contagem total de parâmetros permaneça próxima de 542 474. Treine-o sob a configuração da :numref:`tab_dws_vs_dense` e compare a acurácia de validação e a latência da passagem direta com `MiniMobileNet`.
    1. Adicione uma ReLU após a projeção final de $1 \times 1$, treine tanto a variante linear quanto a variante com ReLU três vezes cada e verifique se a projeção linear supera a projeção com ReLU nesta escala.
    1. Para uma entrada de $96 \times 96$, tabule o número de elementos nos tensores de entrada, de saída e interior expandido de cada bloco. Explique por que um mecanismo de inferência que funde ou divide em blocos a expansão e a filtragem em profundidade canal por canal nunca precisa materializar o tensor expandido completo na RAM.

<!--en:0ed4abbf-->
1. [code] **Intensidade aritmética e tamanho de lote.** ● A `MiniMobileNet` realiza $7.7\times$ menos multiplicações-adições do que a `VGGSmall`, mas sua passagem direta em GPU na :numref:`tab_dws_vs_dense` é apenas $2\text{--}3.5\times$ mais rápida.
    1. Defina a intensidade aritmética de uma camada como suas multiplicações-adições divididas pelo número total de elementos de tensores que ela lê e escreve (pesos + ativações de entrada + ativações de saída). Calcule a intensidade aritmética da convolução em profundidade, da convolução pontual e de uma convolução densa equivalente de $3 \times 3$ para cada estágio de `MiniMobileNet`. Em quais estágios a intensidade aritmética em profundidade é menor e como isso explica por que a EfficientNetV2 :cite:`tan2021efficientnetv2` substitui estágios iniciais em profundidade por convoluções densas?
    1. Meça `forward_ms` para `MiniMobileNet` e `VGGSmall` nos tamanhos de lote $B \in \{1, 16, 128, 512\}$ e trace a latência por imagem em função de $B$. Como a razão de velocidade entre elas muda com $B$, e por quê?

<!--en:a8076f23-->
1. [code] **Treinamento e quantização de blocos RepVGG.** ● Por que treinar um `RepVGGBlock` de três ramos se ele se funde em uma única convolução de $3 \times 3$ no momento da inferência?
    1. Estenda `RepVGGBlock` e `fuse_block` para suportar blocos de redução de resolução com stride 2 que alteram a largura de canais (mantendo apenas os ramos de $3 \times 3$ e $1 \times 1$ quando as formas de entrada e saída diferem :cite:`ding2021repvgg`). Construa uma pequena rede convolucional a partir de blocos `RepVGGBlock` e uma rede convolucional simples correspondente que mantenha apenas o único ramo de $3 \times 3$ durante o treinamento. Treine ambas no Fashion-MNIST, compare sua convergência e verifique que fundir a rede RepVGG treinada mantém sua acurácia de validação inalterada.
    1. Funda as normalizações em lote da rede simples com `fuse_bn` e, em seguida, quantize os pesos de ambas as redes implantadas para inteiros de 8 bits usando escalonamento simétrico por tensor ($\hat{w} = s \cdot \mathrm{round}(w / s)$ com $s = \max |w| / 127$). Compare a queda de acurácia da rede RepVGG fundida com a da rede simples e relacione-a à análise da distribuição de pesos de :citet:`chu2024qarepvgg`.

<!--en:2733dd2c-->
[Discussões](https://d2l.discourse.group/t/36760)

<!--en:1b9d3dea-->
Redes Convolucionais Eficientes<br>**fatoração separável em profundidade · gargalos invertidos · FLOPs vs. latência · escalonamento composto · fusão na RepVGG**

<!--en:58314379-->
::: {.slide title="Orçamentos Rígidos de Borda: Por Que 15B de MACs Não Vão a Campo"}

<!--en:f0e670cc-->
[Motivação e Restrições de Implantação]{.kicker}

<!--en:62dd1f60-->
- **Data center vs. borda:** a VGG-16 exige $15.3\textrm{B}$ de MACs/quadro e $550\textrm{ MB}$ de pesos fp32; a MobileNetV1 atinge $70.6\%$ de top-1 no ImageNet ($-0.9\%$) com **$27\times$ menos MACs** ($0.57\textrm{B}$) e **$33\times$ menos pesos** ($4.2\textrm{M}$).

<!--en:d96b6e16-->
- **Três pilares:** fatoração separável em profundidade, escalonamento composto + portões SE e fusão de ramificações entre treinamento e inferência na RepVGG.

<!--en:1b0f625e-->
::: {.slide title="Das Convoluções em Grupo ao Limite em Profundidade"}

<!--en:7aedd311-->
[Matriz de Conectividade de Canais]{.kicker}

<!--en:5e2de1a2-->
Uma convolução padrão $k \times k$ escala quadraticamente com a largura ($c_{\textrm{i}} c_{\textrm{o}} k^2$) porque cada canal de saída convolui cada canal de entrada com um filtro espacial independente:

<!--en:0b190196-->
- **Convolução em grupo ($g$ grupos):** particiona os canais em $g$ blocos disjuntos de $c_{\textrm{i}}/g \to c_{\textrm{o}}/g$, tornando a matriz de conectividade diagonal em blocos e reduzindo pesos e MACs para $c_{\textrm{i}} c_{\textrm{o}} k^2 / g$.

<!--en:7acb2031-->
- **O limite em profundidade ($g = c_{\textrm{i}} = c_{\textrm{o}}$):** cada grupo contém um **único canal**. Cada um dos $c_{\textrm{i}}$ canais é filtrado por seu próprio kernel dedicado $k \times k$ ($c_{\textrm{i}} k^2$ pesos), sem mistura entre canais.

<!--en:5149dafa-->
::: {.slide title="Convs Separáveis em Profundidade: Fatorando Espaço e Canais"}

<!--en:17304bef-->
[Fatoração em Duas Etapas]{.kicker}

<!--en:ad551ea1-->
Encadear um filtro espacial em profundidade $k \times k$ com um misturador pontual de canais $1 \times 1$ fatora uma convolução densa em duas etapas leves:

<!--en:fdb7b3a7-->
- **Etapa 1 — em profundidade ($k \times k$, $g = c_{\textrm{i}}$):** filtra vizinhanças espaciais independentemente dentro de cada canal de entrada: $h w c_{\textrm{i}} k^2$ multiplicações-adições.

<!--en:415a4090-->
- **Etapa 2 — pontual ($1 \times 1$, $c_{\textrm{i}} \to c_{\textrm{o}}$):** combina linearmente os $c_{\textrm{i}}$ canais filtrados em cada pixel: $h w c_{\textrm{i}} c_{\textrm{o}}$ multiplicações-adições.

<!--en:5f6baf27-->
- **Restrição expressiva (fatoração de posto 1 do kernel):** equivale a restringir cada filtro denso $k\times k$ do par $(o, c)$ à forma fatorada $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$.

<!--en:d87a183c-->
::: {.slide title="Razão de FLOPs e Parâmetros da Convolução Separável"}

<!--en:aefbeeb4-->
[Economia Quantitativa]{.kicker}

<!--en:c70202d8-->
Dividir o custo separável em duas etapas pelo custo denso padrão fornece a razão exata de redução tanto para parâmetros quanto para multiplicações-adições:

<!--en:1145c70e-->
- **Ganho assintótico de $k^2$:** quando $c_{\textrm{o}} \gg k^2$, o termo $1/c_{\textrm{o}}$ torna-se desprezível e uma camada separável $3\times 3$ custa **$\approx 1/9$** ($8\text{--}9\times$ mais barata) de uma camada densa $3\times 3$; uma camada separável $7\times 7$ (ConvNeXt) custa $\approx 1/49$.

<!--en:d1fda345-->
- **Verificando em $c_{\textrm{i}} = c_{\textrm{o}} = 128, k = 3$:** $(1/128 + 1/9)^{-1} = 147{,}456 / 17{,}536 \approx \mathbf{8.41\times}$ menos pesos:

<!--en:177d1957-->
::: {.slide title="MobileNetV1 e o Bloco Separável em Profundidade"}

<!--en:9cb76810-->
[Arquitetura MobileNet]{.kicker}

<!--en:599b5ec7-->
A MobileNetV1 substitui toda camada convolucional padrão após o estágio inicial por um bloco `Depthwise 3×3 -> BN -> ReLU -> Pointwise 1×1 -> BN -> ReLU`:

<!--en:ab3a7868-->
- **Redução de resolução com stride em profundidade:** definir `stride=2` na convolução em profundidade $3\times 3$ divide a resolução pela metade sem camadas separadas de pooling.

<!--en:0e5df5cd-->
- **Mini-MobileNet no Fashion-MNIST $96\times 96$:** um estágio inicial $3\times 3$ de 32 canais e stride 2 seguido por 7 blocos separáveis subindo até 512 canais usa **$542{,}474$ parâmetros** (contra $4.66\text{M}$ de pesos se esses 7 blocos fossem convoluções densas $3\times 3$ — redução de $8.8\times$).

<!--en:436878ba-->
::: {.slide title="Implementando um Bloco Separável em Profundidade em Código"}

<!--en:2e26dadc-->
[Bloco da Mini-MobileNet]{.kicker}

<!--en:0a4ee8f1-->
Uma conv em profundidade $3\times 3$ (um filtro por canal), seguida por um misturador pontual de canais $1\times 1$:

<!--en:74fbe6b0-->
::: {.slide title="Montando a Mini-MobileNet e Contando Parâmetros"}

<!--en:e7d7882e-->
[Espinha Dorsal da Mini-MobileNet]{.kicker}

<!--en:76763efd-->
::: {.slide title="MobileNetV2: O Gargalo Invertido e a Projeção Linear"}

<!--en:3d34459c-->
[Gargalos Invertidos]{.kicker}

<!--en:3cc26e9d-->
Quando o filtro $3\times 3$ é em profundidade em vez de denso, ele já é barato — e, por aprender apenas um filtro por canal, precisa de um espaço *largo* de canais para ser expressivo:

<!--en:2f48a61d-->
- **Gargalo clássico da ResNet (à esquerda):** comprime $256 \xrightarrow{1\times 1} 64$ $\to$ $\text{dense } 3\times 3$ $\to$ $64 \xrightarrow{1\times 1} 256$ para que a custosa $3\times 3$ densa opere em largura estreita.

<!--en:a093c0fc-->
- **Gargalo invertido (à direita, MobileNetV2):** mantém fino o fluxo residual ($24$ can.), *expande* $6\times$ via $1\times 1$ ($24 \to 144$), executa a $3\times 3$ em profundidade em $144$ can. e projeta $144 \to 24$.

<!--en:2d5c7a4c-->
- **Por que a projeção final $1\times 1$ omite a ReLU:** aplicar ReLU a um gargalo de baixa dimensão com 24 canais destrói coordenadas negativas; manter *linear* a projeção estreita preserva informações enquanto atalhos finos minimizam o tráfego na SRAM entre blocos.

<!--en:a19c00b2-->
::: {.slide title="Benchmark Controlado: Parâmetros vs. FLOPs Equiparados"}

<!--en:fd01f7e0-->
[Comparação Tripla]{.kicker}

<!--en:75e96104-->
Comparamos `MiniMobileNet` ($542\text{K}$ parâm., $50.3\text{M}$ de MACs) contra dois baselines densos no estilo VGG sobre o Fashion-MNIST $96\times 96$: `VGGSmall` equiparada em *parâmetros* ($584\text{K}$ parâm., largura até 128) e `VGG-style, narrow` equiparada em *multiplicações-adições* ($49.1\text{M}$ de MACs, largura $\div 2.8$, $76\text{K}$ parâm.):

<!--en:95ae5244-->
::: {.slide title="Por Que 7.7× Menos FLOPs Geram Apenas 2–3.5× Mais Velocidade"}

<!--en:4103de9d-->
[Análise de Sistemas: Intensidade Aritmética]{.kicker}

<!--en:7362d81c-->
- **Parâmetros equiparados (`VGGSmall`, 385M de MACs):** $7.7\times$ mais MACs do que `MiniMobileNet` ($50.3\textrm{M}$), mas apenas $2\text{--}3.5\times$ mais lenta na GPU ($93.8\%$ vs. $91.5\%$ de acurácia).

<!--en:af9cadc9-->
- **FLOPs equiparados (`VGG-style, narrow`, 49.1M de MACs):** supera `MiniMobileNet` em acurácia ($93\%$) *e* executa mais rápido ($0.5\text{--}0.8\times$ do tempo).

<!--en:2bed1aa9-->
- **Gargalo de roofline:** a $3 \times 3$ em profundidade faz apenas $9$ MACs/leitura contra $9c_\textrm{o}$ na $3 \times 3$ densa.

<!--en:f772c259-->
::: {.slide title="Escalonamento Composto e Busca Ciente de Latência"}

<!--en:2f40a7f0-->
[EfficientNet e EfficientNetV2]{.kicker}

<!--en:4de6e61c-->
- **Escalonamento composto (Tan & Le, 2019):** cada passo $\phi$ multiplica $(d, w, r)$ por $(1.2^\phi, 1.1^\phi, 1.15^\phi)$, multiplicando a computação por $\approx 1.92^\phi$.

<!--en:f77313f2-->
- **NAS ciente de latência (EfficientNetV2):** substitui os primeiros estágios em profundidade de alta resolução por convoluções densas fundidas $3 \times 3$ com maior intensidade aritmética na GPU.

<!--en:43835e8c-->
::: {.slide title="Squeeze-and-Excitation (SE): Atenção Global por Canal"}

<!--en:4bc9f364-->
[Portões Squeeze-and-Excitation]{.kicker}

<!--en:bed3fb4c-->
- **Comprimir $\to$ excitar $\to$ reescalonar:** agrega $(C, H, W) \to (C, 1, 1)$ e executa um MLP de portão $C \to C/r \to C$ ($\sigma$) por $<0.03\%$ de MACs extras.

<!--en:6359e329-->
::: {.slide title="RepVGG: Treinamento Multirramificado, Inferência em Caminho Único"}

<!--en:86db09c5-->
[Reparametrização Estrutural]{.kicker}

<!--en:2bc40b68-->
Topologias residuais multirramificadas são fáceis de otimizar no treinamento, ao passo que pilhas simples de caminho único $3\times 3$ atingem eficiência máxima de memória e computação na inferência. A *RepVGG* (Ding et al., 2021) une os dois mundos via fusão algébrica:

<!--en:d709b6fd-->
- **Bloco no treinamento:** soma três ramificações paralelas normalizadas em lote antes da ReLU:
  $$\mathbf{Y} = \textrm{ReLU}\bigl(\textrm{BN}_3(\textrm{Conv}_{3\times 3}(\mathbf{X})) + \textrm{BN}_1(\textrm{Conv}_{1\times 1}(\mathbf{X})) + \textrm{BN}_0(\mathbf{X})\bigr)$$

<!--en:76e6755d-->
- **Fusão na implantação:** como as três ramificações dentro de $\textrm{ReLU}(\cdot)$ são operadores lineares na inferência, elas se fundem algebricamente em uma **única convolução $3\times 3$ com viés**, eliminando duas ramificações e dois buffers ativos de ativações.

<!--en:b5dc86c5-->
::: {.slide title="Os Três Passos de Álgebra Linear na Fusão de Ramificações"}

<!--en:d4659533-->
[Absorção Algébrica de BN e Soma de Kernels]{.kicker}

<!--en:e6870553-->
Colapsar um `RepVGGBlock` treinado em uma única camada $3\times 3$ $(\hat{\mathbf{W}}, \hat{\mathbf{b}})$ requer três transformações exatas por canal de saída $o$:

<!--en:3cb97bb7-->
- **1. Absorver a BatchNorm de inferência em cada ramificação:** com estatísticas móveis congeladas $(\mu_o, \sigma_o^2)$ e parâmetros $(\gamma_o, \beta_o)$:
  $$\hat{\mathbf{W}}_o = \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\,\mathbf{W}_o, \qquad \hat{b}_o = \beta_o + \frac{\gamma_o(b_o - \mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}$$

<!--en:ba81a543-->
- **2. Incorporar a $1\times 1$ e a identidade como kernels $3\times 3$:** preencher com zeros o kernel $1\times 1$ por 1 pixel em todos os lados; escrever a identidade no canal $o$ como um kernel $3\times 3$ com $1$ na posição central $(i=o, 1, 1)$ e $0$ nas demais.

<!--en:d66a0b6d-->
- **3. Somar por linearidade:** $\hat{\mathbf{W}}_{\text{fused}} = \hat{\mathbf{W}}^{(3)} + \hat{\mathbf{W}}^{(1)} + \hat{\mathbf{W}}^{(0)}$ e $\hat{\mathbf{b}}_{\text{fused}} = \hat{\mathbf{b}}^{(3)} + \hat{\mathbf{b}}^{(1)} + \hat{\mathbf{b}}^{(0)}$.

<!--en:486821bc-->
::: {.slide title="Implementando a Fusão de Ramificações (`fuse_bn` e `fuse_block`)"}

<!--en:880813c7-->
[Código de Fusão da RepVGG]{.kicker}

<!--en:db01073f-->
Absorva a BatchNorm de cada ramificação em um kernel $3\times 3$ e some os três em uma única convolução:

<!--en:1f50b2a3-->
::: {.slide title="Equivalência Exata em FP32 vs. Armadilha da Quantização INT8"}

<!--en:f02f2aab-->
[Verificação em Código e Armadilha de Implantação]{.kicker}

<!--en:24eda2a4-->
Implementamos `fuse_bn` e `fuse_block`, verificamos a equivalência exata em `float32` e destacamos um risco crítico na quantização pós-treinamento:

<!--en:b18025f2-->
- **Exata até o arredondamento em FP32 ($\sim 10^{-6}$):** após atualizar as estatísticas móveis e aleatorizar $(\gamma, \beta)$, a camada $3\times 3$ fundida coincide com o bloco de 3 ramificações dentro de $10^{-6}$.

<!--en:e72d5886-->
- **Armadilha — equivalência em FP32 $\neq$ equivalência em INT8 (Chu et al., 2024):** como o elemento central de $\hat{\mathbf{W}}_{\text{fused}}$ soma três ramificações normalizadas independentemente com escalas muito distintas ($\gamma_o / \sqrt{\sigma_o^2 + \epsilon}$), os pesos fundidos desenvolvem valores extremos de cauda pesada. A quantização uniforme ingênua de 8 bits (256 níveis) derruba a RepVGG-B0 fundida no ImageNet de **$75.1\%$ para $40.2\%$** (recuperável via QAT ou regularização das escalas das ramificações).

<!--en:09253856-->
::: {.slide title="Teste de Conceitos: Economia Separável, Custo SE e Absorção de BN"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:f9fb00e6-->
Resolva estas três verificações quantitativas de eficiência:

<!--en:f606a35e-->
1. **Economia da separável $7\times 7$:** na ConvNeXt (§{sec_convnext}), um bloco usa uma convolução em profundidade $7\times 7$ seguida por uma convolução $1\times 1$ na largura $c_{\textrm{i}} = c_{\textrm{o}} = 96$. Por qual fator esse par separável em profundidade é mais barato do que uma convolução densa $7\times 7$ em $c = 96$?

<!--en:9b68d009-->
2. **Sobrecarga do Squeeze-and-Excitation:** em um estágio com $c = 256$ canais na resolução $14\times 14$, compare as multiplicações-adições de um portão SE ($r = 4$) com as de uma convolução densa $3\times 3$ ($256 \to 256$).

<!--en:c3c0d55f-->
3. **Absorção de BN à mão:** um canal convolucional sem viés ($b_o = 0$) tem kernel $\mathbf{W}_o$ seguido por BatchNorm com média móvel $\mu_o = 0.5$, variância móvel $\sigma_o^2 + \epsilon = 0.25$, escala $\gamma_o = 1$ e deslocamento $\beta_o = 0$. Quais são o kernel absorvido $\hat{\mathbf{W}}_o$ e o viés $\hat{b}_o$?

<!--en:557b98b6-->
**Respostas:**

<!--en:81bc8be9-->
1. Razão de redução: $1/c_{\textrm{o}} + 1/k^2 = 1/96 + 1/49 \approx 0.0308$, logo é **$32.4\times$ mais barato** (aproximando-se de $49\times$ conforme $c_{\textrm{o}}$ cresce).

<!--en:968327b3-->
2. **Portão SE:** $2 c^2 / r = 2(256^2)/4 = 32{,}768$ MACs (atuando sobre um vetor agregado $1\times 1$). **Conv densa $3\times 3$:** $14^2 \cdot 9 \cdot 256^2 \approx 115.6\text{M}$ de MACs. O portão SE adiciona apenas **$0.028\%$** de sobrecarga aritmética.

<!--en:730748a7-->
3. Fator de escala $\gamma_o / \sqrt{\sigma_o^2 + \epsilon} = 1 / \sqrt{0.25} = 2$. Assim, $\hat{\mathbf{W}}_o = 2\mathbf{W}_o$ e $\hat{b}_o = 0 + 2(0 - 0.5) = -1$.

<!--en:75d81987-->
::: {.slide title="Resumo: Principais Conclusões sobre Redes Convolucionais Eficientes"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:a8e09fc7-->
| Técnica | Forma matemática / estrutural | Ganho de eficiência e ressalva prática |

<!--en:88758c7b-->
| **Conv separável em profundidade** | Em profundidade $k\times k$ ($g=c_{\textrm{i}}$) + pontual $1\times 1$ ($c_{\textrm{i}}\to c_{\textrm{o}}$) | Reduz pesos e MACs para $1/c_{\textrm{o}} + 1/k^2$ ($\approx 1/9$ em $3\times 3$), mas a etapa em profundidade tem baixa intensidade aritmética ($9$ MACs/leitura) |

<!--en:5c41767d-->
| **Gargalo invertido (MBConv)** | Residual fino ($c$) $\to$ $1\times 1$ ($tc$) $\to$ $\text{DW } 3\times 3$ ($tc$) $\to$ $1\times 1$ linear ($c$) | Mantém finos na SRAM os tensores entre blocos; omite a ReLU final para evitar colapso de posto no gargalo estreito |

<!--en:256d7589-->
| **Escalonamento composto** | Multiplica $(d, w, r) \leftarrow (\alpha^\phi d, \beta^\phi w, \gamma^\phi r)$ com $\alpha\beta^2\gamma^2 \approx 2$ | Equilibra campo receptivo, capacidade de características e detalhe da imagem simultaneamente (EfficientNet) |

<!--en:62f9a8b9-->
| **Squeeze-and-Excitation (SE)** | $\mathbf{X} \odot \sigma(\mathbf{W}_2\,\textrm{ReLU}(\mathbf{W}_1\,\textrm{GAP}(\mathbf{X})))$ | Atenção global por canal por $2c^2/r$ pesos e $<0.1\%$ dos FLOPs |

<!--en:cd2f0df5-->
| **Reparametrização na RepVGG** | Absorve $\textrm{BN}$ nas ramificações $3\times 3, 1\times 1, \mathbf{I}$ e soma em uma conv $3\times 3$ | Treinabilidade multirramificada + velocidade de caminho único em FP32; requer controle de escala das ramificações para quantização INT8 |
