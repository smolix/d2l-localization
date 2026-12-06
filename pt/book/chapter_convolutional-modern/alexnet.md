<!--en:166ede32-->
# AlexNet e Representações de Imagens Aprendidas

<!--en:9aae5d5b-->
Na :numref:`sec_lenet`, a LeNet treinou todas as etapas de seu pipeline, dos filtros convolucionais ao classificador final, de ponta a ponta a partir dos pixels brutos. Ainda assim, durante duas décadas após os resultados de LeCun em 1989, a visão computacional predominante separou a extração de características da classificação: descritores projetados à mão, como SIFT :cite:`Lowe.2004`, SURF :cite:`Bay.Tuytelaars.Van-Gool.2006`, HOG :cite:`Dalal.Triggs.2005` e sacos de palavras visuais :cite:`Sivic.Zisserman.2003`, mapeavam pixels em vetores fixos de características que alimentavam um classificador linear ou de kernel. Como a perda de treinamento atualizava apenas o classificador e nunca as características, o progresso dependia da engenharia humana de características.

<!--en:40e28344-->
O divisor de águas veio no desafio ImageNet de 2012 (1000 categorias de objetos avaliadas pelo *erro top-5*, a fração de imagens de validação cujo rótulo verdadeiro fica fora das cinco principais previsões do modelo). A *AlexNet* :cite:`Krizhevsky.Sutskever.Hinton.2012` treinou uma rede convolucional de oito camadas de ponta a ponta sobre pixels brutos. Sua submissão na competição, um comitê de sete dessas redes, reduziu o erro top-5 de 26.2% (do melhor pipeline projetado à mão) para 15.3% de um só salto, e uma única rede isolada já alcançava cerca de 18%. Arquiteturalmente, a AlexNet é a LeNet ampliada em escala, de modo que seu triunfo repentino aponta diretamente para três catalisadores que convergiram em 2012: um conjunto de dados rotulado de um milhão de imagens (o ImageNet), GPUs rápidas o suficiente para treinar dezenas de milhões de pesos em dias em vez de meses e práticas essenciais de modelagem (ativações ReLU, dropout e aumento de dados) que tornaram redes profundas treináveis e resistentes à memorização.

<!--en:b4c8f338-->
## Características Aprendidas, Dados e Hardware

<!--en:fd231cf1-->
O que a retropropagação descobriu no ImageNet que os descritores projetados à mão deixaram escapar? A :numref:`fig_filters` mostra os 96 kernels $11 \times 11$ aprendidos da primeira camada convolucional da AlexNet: detectores orientados de bordas e frequências ao lado de manchas de oponência de cor, encontrados puramente pela minimização da perda de classificação e compostos pelas camadas mais profundas em texturas, partes e categorias de objetos.

<!--en:32ac17c4-->
![Os 96 kernels da primeira camada convolucional da AlexNet, aprendidos no ImageNet. Reprodução cortesia de :citet:`Krizhevsky.Sutskever.Hinton.2012`.](../img/filters.png)

<!--en:983bf7f9-->
### Dados e Hardware

<!--en:dd27076e-->
Modelos com 60 milhões de parâmetros memorizam rapidamente benchmarks pequenos como o PASCAL VOC (~$10^4$ imagens). A partição de treinamento do ImageNet de 2012 :cite:`Deng.Dong.Socher.ea.2009,russakovsky2015imagenet` forneceu 1.2 milhão de fotografias rotuladas em 1000 categorias, e a AlexNet multiplicou a diversidade efetiva de amostras por meio de aumento de dados — extraindo recortes aleatórios de $224 \times 224$ e reflexões horizontais de imagens de $256 \times 256$ (até $32 \cdot 32 \cdot 2 = 2{,}048$ visualizações por fotografia).

<!--en:9cc6347b-->
O hardware forneceu a segunda metade do avanço. Convoluir um filtro por todas as posições espaciais e canais executa milhões de multiplicações-adições independentes — exatamente a carga de trabalho para a qual as unidades de processamento gráfico (GPUs) foram projetadas, distribuindo-a por centenas de núcleos paralelos conectados a memória de alta largura de banda. Cada uma das duas GPUs NVIDIA GTX 580 usadas na AlexNet entregava ~1.6 TFLOPS e 192 GB/s de largura de banda de memória, contra ~0.2 TFLOPS e 20 GB/s de uma CPU contemporânea de quatro núcleos. Uma passagem direta da AlexNet em uma imagem RGB de $224 \times 224$ custa ~$10^9$ multiplicações-adições; contando uma passagem reversa como o dobro da passagem direta e 2 FLOPs por multiplicação-adição, 90 épocas sobre 1.2 milhão de imagens exigem

<!--en:9993a536-->
— de cinco a seis dias em duas GTX 580 usando os kernels CUDA personalizados de Krizhevsky ([cuda-convnet](https://code.google.com/archive/p/cuda-convnet/)), em comparação com bem mais de um mês em uma CPU.

<!--en:d8a63500-->
## A Arquitetura AlexNet

<!--en:be22b458-->
A :numref:`fig_alexnet` compara a LeNet (:numref:`sec_lenet`) lado a lado com a variante da AlexNet que treinamos no Fashion-MNIST a seguir. Ambas seguem o mesmo projeto de alto nível, uma pilha de estágios convolucionais alimentando uma cabeça densa de classificação, mas a AlexNet amplia todas as dimensões e moderniza três componentes críticos: a função de ativação, o pooling e a regularização.

<!--en:e76f9d90-->
![A LeNet construída na :numref:`sec_lenet` (à esquerda) e a AlexNet construída nesta seção (à direita), ambas para imagens de canal único do Fashion-MNIST e dez classes; a entrada está na parte inferior. A AlexNet é mais profunda e mais larga, usa ativações ReLU e max-pooling, e regulariza suas camadas densas com dropout.](../img/arch-alexnet.svg)

<!--en:38ff34c9-->
### Profundidade, Largura, ReLU e Dropout

<!--en:01994f99-->
A AlexNet expande a LeNet de cinco camadas parametrizadas para oito: cinco convoluções e três camadas densas (:numref:`fig_alexnet`). Como entradas de $224 \times 224$ são oito vezes mais largas do que miniaturas de $28 \times 28$, a camada 1 usa um kernel $11 \times 11$ com stride 4, a camada 2 usa um kernel $5 \times 5$ e as camadas de 3 a 5 usam kernels $3 \times 3$, com max-pooling sobreposto $3 \times 3$ de stride 2 após a primeira, a segunda e a quinta convoluções. As larguras de canais crescem de 96 para 384 (contra 6 e 16 na LeNet), e as duas camadas densas ocultas se alargam para 4096 unidades cada (contra 120 e 84). Nossa implementação omite dois artefatos históricos de 2012: a divisão de camadas entre duas GPUs de 3 GB e a normalização de resposta local (superada pela normalização em lote na :numref:`sec_batch_norm`).

<!--en:58e3b4f0-->
Três escolhas de modelagem tornam eficaz essa rede maior. As duas primeiras são da própria AlexNet; a terceira é nossa atualização dela:

<!--en:1f8fbf30-->
1. **Ativações ReLU:** substituir sigmoides saturantes (cuja derivada $\le 1/4$ atenua gradientes profundos em $4^{-K}$) por $\textrm{ReLU}(x) = \max(x, 0)$ mantém as derivadas em 1 nas unidades ativas, atingindo 25% de erro de treinamento no CIFAR-10 seis vezes mais rápido do que $\tanh$ :cite:`Krizhevsky.Sutskever.Hinton.2012`.

<!--en:acd2e8d2-->
2. **Dropout:** aplicar dropout ($p = 0.5$, :numref:`sec_dropout`) após ambas as camadas densas de 4096 unidades impede que a cabeça classificadora memorize o conjunto de treinamento.

<!--en:8ce5e2f1-->
3. **Inicialização de He:** a AlexNet sorteava seus pesos de uma gaussiana com desvio padrão fixo de 0.01. Nós a substituímos pela inicialização que :citet:`He.Zhang.Ren.ea.2015` deduziram para redes ReLU três anos depois. Como a ReLU zera aproximadamente metade de suas entradas, sorteamos pesos de $\mathcal{N}(0, 2/n_{\textrm{in}})$ (:numref:`subsec_he_init`, com $n_{\textrm{in}} = c_{\textrm{i}} k^2$ para convoluções) e inicializamos os vieses com zero.

<!--en:04ec5e6e-->
`init.MSRAPrelu('in', 0)` sorteia pesos normais com variância $2/n_\textrm{in}$, a inicialização de He para uma ReLU (uma PReLU com inclinação 0). A rede é um `HybridSequential`, e `hybridize()` a compila em um único grafo.

<!--en:ef1062f1-->
As camadas preguiçosas (lazy) não possuem pesos até que o primeiro minilote fixe suas formas. Assim como na LeNet, o `Trainer` chama então `weight_init` do modelo em cada camada.

<!--en:8a38b88f-->
Cada camada recebe seu próprio inicializador, já que um inicializador do Keras sem semente retorna os mesmos valores a cada chamada.

<!--en:b97d36cf-->
As camadas do NNX sorteiam seus pesos no construtor, de modo que cada camada recebe o inicializador.

<!--en:b95a4310-->
Para verificar que nosso código corresponde à :numref:`fig_alexnet`, passamos uma imagem fictícia de canal único de $224 \times 224$ por `layer_summary` e inspecionamos a forma do tensor de saída de cada camada.

<!--en:caa71645-->
Cada dimensão coincide com as fórmulas da :numref:`sec_padding`. A convolução inicial de stride 4 mapeia 224 em $\lfloor (224 - 11)/4 \rfloor + 1 = 54$, e cada camada de max-pooling sobreposto $3 \times 3$ com stride 2 mapeia $n$ em $\lfloor (n - 3)/2 \rfloor + 1$ ($54 \to 26 \to 12 \to 5$). Como as convoluções intermediárias com preenchimento preservam as dimensões espaciais, o estágio convolucional final é achatado em um vetor de $256 \times 5 \times 5 = 6400$ elementos para a cabeça classificadora densa.

<!--en:51e9e5ff-->
### Parâmetros e Multiplicações-Adições

<!--en:5cfc6b21-->
Confirmadas as formas das camadas, podemos contabilizar os parâmetros e o custo aritmético exatamente como fizemos para a LeNet (:numref:`sec_lenet`): uma camada convolucional reutiliza cada um de seus $c_\textrm{i} c_\textrm{o} k^2$ pesos em todas as posições espaciais de saída, enquanto uma camada totalmente conectada multiplica cada peso uma única vez por exemplo. A :numref:`tab_alexnet_cost` resume os resultados para nossa AlexNet de canal único e dez classes.

<!--en:565b1a22-->
:Parâmetros e multiplicações-adições por exemplo das camadas da AlexNet, para uma imagem de canal único de $224 \times 224$ e dez classes. Camadas de pooling, ativação e dropout não têm parâmetros.

<!--en:ca5784dc-->
| camada | saída | parâmetros | multiplicações-adições |

<!--en:26751744-->
| convolução $11\times11$, 1 para 96, stride 4 | 96@54×54 | $11{,}712$ | $33.9$M |

<!--en:be50f70f-->
| convolução $5\times5$, 96 para 256 | 256@26×26 | $614{,}656$ | $415.3$M |

<!--en:d3af0869-->
| convolução $3\times3$, 256 para 384 | 384@12×12 | $885{,}120$ | $127.4$M |

<!--en:011e42b9-->
| convolução $3\times3$, 384 para 384 | 384@12×12 | $1{,}327{,}488$ | $191.1$M |

<!--en:265c9f4b-->
| convolução $3\times3$, 384 para 256 | 256@12×12 | $884{,}992$ | $127.4$M |

<!--en:73625dfb-->
| totalmente conectada, 6400 para 4096 | 4096 | $26{,}218{,}496$ | $26.2$M |

<!--en:9ee71496-->
| totalmente conectada, 4096 para 4096 | 4096 | $16{,}781{,}312$ | $16.8$M |

<!--en:6b2a11c6-->
| totalmente conectada, 4096 para 10 | 10 | $40{,}970$ | $0.04$M |

<!--en:651e3113-->
| total | | $46{,}764{,}746$ | $938.1$M |

<!--en:942fa9c7-->
A divisão entre parâmetros e computação é ainda mais assimétrica do que na LeNet. As cinco camadas convolucionais respondem por apenas 8% dos 47 milhões de parâmetros da AlexNet, mas executam 95% de suas multiplicações-adições. Enquanto isso, as três camadas totalmente conectadas consomem 92% dos parâmetros (cerca de 170 MB em ponto flutuante de 32 bits) realizando apenas 5% da aritmética. Em comparação com os 61 706 parâmetros e as 416 520 multiplicações-adições por imagem da LeNet, a AlexNet amplia os parâmetros em aproximadamente $760\times$ e a aritmética em $2{,}250\times$. No ImageNet (3 canais RGB e 1000 classes), o modelo completo chega a cerca de 60 milhões de parâmetros, ainda fortemente concentrados nas mesmas camadas densas.

<!--en:f22fafe5-->
## Treinando no Fashion-MNIST

<!--en:b739f70b-->
Treinar a AlexNet no ImageNet leva horas em uma GPU moderna e requer um conjunto de dados de cerca de 150 GB e um pipeline rápido de entrada para manter a GPU alimentada. Por isso, nós a treinamos no Fashion-MNIST para manter os experimentos interativos. Como as imagens nativas de $28 \times 28$ do Fashion-MNIST são pequenas demais para sobreviver a uma primeira camada $11 \times 11$ de stride 4 e a três estágios de pooling, aumentamos sua resolução para $224 \times 224$ por meio do argumento `resize` de `d2l.FashionMNIST`. Em aplicações reais, aumentar a amostragem em 64 vezes não adiciona nenhuma informação visual enquanto multiplica a computação; aqui aceitamos esse custo apenas para poder executar a arquitetura AlexNet sem modificações.

<!--en:1e998ac0-->
Treinamos com SGD em minilotes por 10 épocas (um terço das 30 da LeNet) usando tamanho de lote 128. Graças às ativações ReLU, os gradientes fluem sem atenuação sigmoide, de modo que uma taxa de aprendizado bem menor do que os 2.0 da LeNet funciona de forma limpa.

<!--en:be465fee-->
### Escalonamento da Taxa de Aprendizado

<!--en:9a3afc3c-->
Uma taxa de aprendizado fixa raramente é ótima nas duas pontas do treinamento. No início, quando os pesos são aleatórios, um passo agressivo demais pode desestabilizar a otimização; perto do fim, um passo grande mantém os parâmetros oscilando em torno de um mínimo em vez de convergir para ele. Os autores originais da AlexNet trataram o decaimento manualmente, dividindo a taxa de aprendizado por 10 sempre que o erro de validação estagnava. Em vez disso, adotamos um escalonamento suave e automático que se tornou um padrão moderno — e reutilizamos exatamente esse escalonamento no restante do capítulo para comparar todos os modelos de forma limpa. Especificamente, um *aquecimento* linear eleva a taxa de aprendizado de 0 até seu pico $\eta_0$ ao longo dos primeiros $t_\textrm{w}$ passos, seguido por um decaimento de meio-cosseno de volta a 0 no passo final $T$:

<!--en:b960d7fa-->
Em $t = t_\textrm{w}$, o termo do cosseno é igual a 1 e $\eta_t = \eta_0$; na metade do decaimento ela cai para $\eta_0/2$; e em $t = T$ chega a 0. Aquecer suavemente nos permite usar uma taxa de aprendizado de pico maior do que seria seguro desde o passo 1. Aqui treinamos a AlexNet com taxa de pico $\eta_0 = 0.03$ (cada arquitetura na :numref:`sec_blocks` usa da mesma forma a maior taxa de pico com a qual treina de maneira confiável). Abaixo, `cosine_warmup` calcula o fator multiplicativo do escalonamento no passo $t$; nós o salvamos em `d2l` para reutilização ao longo do capítulo e estudamos escalonamentos da taxa de aprendizado sistematicamente na :numref:`sec_scheduler`. A :numref:`fig_cosine_warmup` mostra a forma do escalonamento.

<!--en:a3913f2f-->
![O escalonamento da taxa de aprendizado usado ao longo deste capítulo. Um aquecimento linear eleva a taxa de 0 até seu pico $\eta_0$ nos primeiros $t_\textrm{w}$ passos, aqui um décimo do treinamento. O meio-cosseno da :eqref:`eq_cosine_warmup` a reduz então até 0 no passo final $T$, passando por $\eta_0/2$ na metade do decaimento.](../img/arch-cosine-warmup.svg)

<!--en:5a96159f-->
`AlexNet` atualiza esse escalonamento após cada minilote: `num_steps` especifica a contagem total de passos $T$ ao longo da execução, e o aquecimento abrange o primeiro décimo do treinamento (uma época em dez).

<!--en:6f605338-->
### Comparação com a LeNet

<!--en:672d7973-->
Antes de executar o laço de treinamento, convém calibrar as expectativas. O Fashion-MNIST não tem a escala de dados nem a complexidade visual necessárias para exercitar os 47 milhões de parâmetros da AlexNet, de modo que devemos esperar apenas um ganho modesto de acurácia sobre a LeNet — o objetivo aqui é verificar a implementação, inspecionar seu perfil computacional e examinar o que a primeira camada aprende. Para tornar possível essa inspeção, registramos os 96 kernels iniciais da primeira camada antes do início do treinamento, a fim de medir exatamente como a otimização os modifica.

<!--en:62f70a0f-->
Com os kernels iniciais $11 \times 11$ registrados em `K0`, ajustamos agora `AlexNet` no conjunto de dados Fashion-MNIST redimensionado `data` por 10 épocas.

<!--en:ec13376c-->
Após 10 épocas, a AlexNet alcança cerca de 91% de acurácia de validação, com perda de treinamento próxima de 0.22 e perda de validação próxima de 0.25. Como o escalonamento cosseno reduz gradualmente a taxa de aprendizado até zero nas épocas finais, a acurácia oscila menos de um ponto percentual no fim, tornando a última época um resumo confiável da execução. Em comparação com os ~88–90% da LeNet após 30 épocas, a AlexNet supera o resultado em um ou dois pontos percentuais em um terço das épocas, ao preço de $2{,}250\times$ mais aritmética por imagem — e mesmo esse ganho modesto reflete tanto suas ativações ReLU, a inicialização de He e o escalonamento da taxa de aprendizado quanto sua maior capacidade.

<!--en:041edcb8-->
### A Primeira Camada Aprendida

<!--en:438c0f44-->
Enquanto os kernels $5 \times 5$ da LeNet eram minúsculos demais para leitura visual (:numref:`sec_lenet`), os 96 kernels de tamanho $11 \times 11$ da AlexNet são grandes o suficiente para serem interpretados diretamente como pequenas imagens, como vimos no ImageNet na :numref:`fig_filters`. Para ver o que nosso modelo aprendeu no Fashion-MNIST, subtraímos os pesos aleatórios iniciais `K0` dos kernels treinados da primeira camada e traçamos cada diferença de peso em sua própria escala de cinza.

<!--en:54055dc7-->
Dez épocas deslocam os pesos da primeira camada em apenas cerca de 4% de sua magnitude inicial, de modo que traçar os kernels treinados brutos ainda pareceria majoritariamente ruído aleatório inicial. As *atualizações de pesos* em si, contudo, são nitidamente estruturadas: gradientes suaves de brilho e barras largas orientadas — equivalentes de baixa frequência dos filtros nítidos de borda do ImageNet na :numref:`fig_filters`. Ambos os ingredientes ausentes (bordas finas de alta frequência e manchas de cor) decorrem diretamente dos dados de entrada: nossas imagens estão em escala de cinza, e a superamostragem em oito vezes não deixa nenhum detalhe genuíno mais fino do que cerca de oito pixels, que um kernel $11 \times 11$ percebe como um gradiente suave. Em resumo, a primeira camada adapta-se fielmente às estatísticas espaciais de seu conjunto de dados.

<!--en:22605a92-->
Por fim, lembre-se da :numref:`tab_alexnet_cost` de que 92% dos parâmetros da AlexNet residem em sua enorme cabeça totalmente conectada, que contribui com pouca aritmética, mas exige dropout intenso para conter a memorização. Na próxima seção, perguntamos como construir arquiteturas profundas de forma sistemática a partir de blocos reutilizáveis — e se essa cabeça densa gigante é mesmo necessária.

<!--en:30ac03ff-->
## Resumo

<!--en:661ef86f-->
Representações visuais aprendidas de ponta a ponta superaram os pipelines de características projetadas à mão quando três fatores se alinharam em 2012: conjuntos de dados rotulados em larga escala (ImageNet), GPUs massivamente paralelas capazes de treinar dezenas de milhões de parâmetros em dias e componentes modernos de treinamento (ativações ReLU, dropout e aumento de dados). Ampliando o modelo básico da LeNet com essas ferramentas, a submissão da AlexNet na competição reduziu drasticamente o erro top-5 no ImageNet de 26.2% para 15.3%. A contabilidade de suas camadas revela uma forte assimetria: o tronco convolucional executa 95% da aritmética, enquanto a cabeça densa concentra 92% dos parâmetros. No Fashion-MNIST, que não consegue aproveitar tamanha capacidade, a AlexNet supera a LeNet em um a dois pontos percentuais em um terço das épocas, ao custo de aproximadamente $2{,}250\times$ a aritmética por imagem.

<!--en:2294243a-->
## Exercícios

<!--en:4665b383-->
1. **Balanço de memória e computação.** Estenda a :numref:`tab_alexnet_cost` para a memória de que `AlexNet` precisa em ponto flutuante de 32 bits.
    1. Calcule o número de ativações que a passagem direta de uma imagem de $224 \times 224$ armazena, camada por camada, contando a saída de cada camada convolucional, de pooling e totalmente conectada. Onde se concentra a memória de ativações, e onde se concentra a memória de parâmetros?
    1. Durante o treinamento, os parâmetros, seus gradientes e as ativações armazenadas de um minilote inteiro precisam caber na memória. Em qual tamanho de lote a memória de ativações supera a memória destinada aos parâmetros e gradientes?
    1. Repita a contagem de parâmetros da :numref:`tab_alexnet_cost` para a versão do ImageNet (3 canais de entrada, 1000 classes, entradas de $227 \times 227$ de modo que o estágio convolucional final seja $6 \times 6$ em vez de $5 \times 5$) e compare seu total com os 60 milhões de parâmetros reportados por :citet:`Krizhevsky.Sutskever.Hinton.2012`.
   :exlabel:`ex_alexnet-memory-compute-ledger`

<!--en:41667d5b-->
1. **Campos receptivos das camadas iniciais.** Uma pilha de camadas com tamanhos de kernel $k_i$ e strides $s_i$ confere à sua unidade superior um campo receptivo de lado $r = 1 + \sum_{i} (k_i - 1) \prod_{j<i} s_j$ (:numref:`sec_padding`). Contando cada camada de max-pooling com seu próprio tamanho de kernel e stride, calcule o campo receptivo de uma unidade após cada uma das cinco camadas convolucionais de `AlexNet`. Que fração do lado da entrada de $224 \times 224$ cada campo receptivo abrange, e alguma unidade de qualquer camada convolucional enxerga a imagem inteira?

<!--en:9479cb04-->
1. **Intensidade aritmética.** ● A *intensidade aritmética* de uma camada é o número de multiplicações-adições que ela realiza por byte de parâmetros lidos da memória. Usando a :numref:`tab_alexnet_cost`:
    1. Calcule a intensidade aritmética de cada camada de `AlexNet` para um lote de 1 imagem e para um lote de 128 imagens (supondo que cada parâmetro seja lido uma vez por lote).
    1. Considere um acelerador que realiza 10 multiplicações-adições no tempo em que lê um byte da memória, em que cada camada leva o máximo entre seu tempo de computação e seu tempo de leitura de parâmetros. Dobrar a vazão de computação ou dobrar a largura de banda de memória acelera mais a inferência de uma única imagem ($B = 1$)? Qual deles acelera mais o treinamento em $B = 128$?

<!--en:2593248d-->
1. [code] **Tamanho de lote, vazão e memória.** ● Treine `AlexNet` como nesta seção variando apenas o tamanho de lote.
    1. Usando o Exercício :exref:`ex_alexnet-memory-compute-ledger`, preveja o maior tamanho de lote de treinamento que cabe na memória de sua GPU.
    1. Começando pelo tamanho de lote 32 e dobrando a cada vez, encontre o maior tamanho de lote que treina sem ficar sem memória e explique a principal causa de qualquer diferença em relação à sua previsão.
    1. Meça a vazão de treinamento (imagens/segundo) em pelo menos quatro tamanhos de lote até esse limite. Acima de qual tamanho de lote a vazão estabiliza, e por quê?

<!--en:96178d0b-->
[Discussões](https://d2l.discourse.group/t/75)

<!--en:e8b31413-->
[Discussões](https://d2l.discourse.group/t/76)

<!--en:85e75fe7-->
[Discussões](https://d2l.discourse.group/t/276)

<!--en:5de5d3ba-->
[Discussões](https://d2l.discourse.group/t/18001)

<!--en:84c209f6-->
AlexNet e Representações de Imagens Aprendidas<br>**características de ponta a ponta · dados e GPUs · ReLU e dropout · balanço de parâmetros vs. computação · aquecimento cosseno**

<!--en:2c07535b-->
::: {.slide title="Pipelines de Visão Projetados à Mão Estagnaram no ImageNet"}

<!--en:00b15d4f-->
[Motivação e Gargalo Histórico]{.kicker}

<!--en:0b37144d-->
- **Descritores estáticos (anos 1990–2011):** SIFT/HOG + SVM atualizavam apenas o classificador linear, congelando as características e estagnando em **26.2% de erro top-5** no ImageNet.

<!--en:f5026552-->
- **Avanço da AlexNet em 2012:** treinou 8 camadas de ponta a ponta a partir dos pixels em 1.2M de imagens, reduzindo o erro top-5 para **15.3%** (comitê de sete redes; uma rede $\approx 18\%$).

<!--en:fc35e159-->
- **Três catalisadores:** dados na escala de milhões de imagens, paralelismo em GPU e otimização com ReLU não saturante.

<!--en:80dfeb4e-->
::: {.slide title="A Retropropagação Descobre Bordas Orientadas e Manchas de Cor"}

<!--en:3d101cf0-->
[Representações Aprendidas]{.kicker}

<!--en:8e157bb0-->
Minimizar apenas a perda de entropia cruzada força as primeiras camadas convolucionais a aprender filtros espaciais que espelham a visão biológica e as wavelets clássicas:

<!--en:c0d75130-->
- **Filtros da primeira camada ($11\times 11$):** os 96 kernels aprendidos dividem-se naturalmente em detectores orientados de borda/frequência do tipo Gabor e manchas de oponência de cor.

<!--en:a0d26948-->
- **Composição hierárquica:** camadas mais profundas compõem essas primitivas locais em texturas (camada 2), partes de objetos (camadas 3–4) e modelos de categorias inteiras (camada 5).

<!--en:8a5db882-->
- **Características adaptativas à tarefa:** diferentemente do SIFT, cada peso de filtro se adapta em conjunto com o classificador para separar as fronteiras de classe específicas do conjunto de dados.

<!--en:45db8300-->
::: {.slide title="Catalisador 1: Escala do ImageNet e Aumento de Dados sob Demanda"}

<!--en:cefd1cad-->
[Dados vs. Capacidade]{.kicker}

<!--en:6dbc0cb9-->
- **Escala do ILSVRC-2012:** $1.2 \times 10^6$ imagens de treinamento em $1{,}000$ categorias ($\sim 1{,}200$ por classe).

<!--en:adbb222c-->
- **Aumento geométrico:** recortes aleatórios de $224 \times 224$ e espelhamentos horizontais a partir de imagens de $256 \times 256$ geram $32^2 \times 2 = 2{,}048$ visualizações por imagem.

<!--en:45dadd71-->
- **Perturbação fotométrica via PCA:** perturba as intensidades RGB ao longo dos autovetores do conjunto de dados para obter invariância à iluminação.

<!--en:dad0ddf7-->
::: {.slide title="Catalisador 2: Vazão das GPUs e Orçamento Aritmético"}

<!--en:ebc9fa4f-->
[Escala de Hardware]{.kicker}

<!--en:54722b4a-->
- **Custo por imagem:** uma passagem direta de $224 \times 224$ executa $\approx 10^9$ MACs ($2 \times 10^9$ FLOPs).

<!--en:17fc5dc9-->
- **Orçamento de treinamento de 90 épocas:** contando as passagens reversas ($3\times$ a direta) sobre $1.2\textrm{M}$ de imagens, o total é $\approx 6.5 \times 10^{17}$ FLOPs.

<!--en:280a848f-->
- **CPU vs. GPU:** duas GPUs GTX 580 ($1.6\textrm{ TFLOPS}$, $192\textrm{ GB/s}$ cada) reduzem uma execução em CPU de bem mais de um mês ($\approx 38$ dias na taxa de pico) para **5–6 dias**.

<!--en:120aaa9f-->
::: {.slide title="Comparando LeNet e AlexNet Lado a Lado"}

<!--en:d3f1407c-->
[Macroarquitetura]{.kicker}

<!--en:5b2044e8-->
A AlexNet preserva o modelo macro da LeNet, um tronco convolucional de características alimentando uma cabeça classificadora totalmente conectada, enquanto amplia a profundidade, a largura e a resolução de entrada:

<!--en:0e31cc44-->
- **Redução de resolução inicial agressiva:** como entradas de $224\times 224$ têm $64\times$ mais pixels do que miniaturas de $28\times 28$, a camada 1 usa um kernel $11\times 11$ com stride 4, seguido de max-pooling $3\times 3$ com stride 2.

<!--en:c467659f-->
- **Corpo de três convoluções:** uma convolução $5\times 5$ e um segundo max-pooling alimentam três convoluções consecutivas $3\times 3$ com preenchimento (384 $\to$ 384 $\to$ 256 canais) antes de um max-pooling final.

<!--en:0bede016-->
- **Cabeça classificadora larga:** características achatadas de $256\times 5\times 5$ alimentam duas camadas densas de 4096 unidades com dropout ($p=0.5$).

<!--en:c661283a-->
::: {.slide title="LeNet vs. AlexNet: Comparação Arquitetural"}

<!--en:5ee09b97-->
[Atualizações Estruturais]{.kicker}

<!--en:3c73d9cc-->
- **Salto de escala:** a resolução de entrada cresce $64\times$ ($28^2 \to 224^2$), os parâmetros crescem $760\times$ ($61.7\textrm{K} \to 46.8\textrm{M}$) e os MACs crescem $2{,}250\times$ ($0.42\textrm{M} \to 938\textrm{M}$).

<!--en:1d9e1095-->
- **Primitivas modernizadas:** o MaxPool sobreposto $3 \times 3$ de stride 2 substitui o AvgPool; a **ReLU** não saturante substitui a sigmoide; o **dropout ($p=0.5$)** regulariza as duas camadas densas de 4096 unidades.

<!--en:ea73def2-->
::: {.slide title="Catalisador 3: ReLU e Dropout, com Inicialização de He"}

<!--en:b93e3b0f-->
[Otimização e Regularização]{.kicker}

<!--en:948d8324-->
- **1. ReLU não saturante:** a inclinação ativa $\textrm{ReLU}'(x) = 1$ para $x>0$ elimina a atenuação sigmoide de $4^{-K}$ (convergência $6\times$ mais rápida).

<!--en:0fd172b3-->
- **2. Escalonamento de variância de He (2015, nossa atualização):** $W \sim \mathcal{N}(0, 2/(c_\textrm{i} k^2))$ compensa o zeramento de metade das ativações pela ReLU; a própria AlexNet usou $\mathcal{N}(0, 0.01^2)$.

<!--en:36bbc3db-->
- **3. Dropout ($p=0.5$):** zera metade das 4096 unidades densas durante o treinamento (escalonando as sobreviventes em $2\times$).

<!--en:c799eb72-->
::: {.slide title="Implementando a AlexNet em Código"}

<!--en:c79b0487-->
[Definição do Modelo]{.kicker}

<!--en:8257720e-->
Cinco camadas convolucionais, três camadas de max-pooling sobreposto e duas camadas densas regularizadas por dropout:

<!--en:b276ceb6-->
::: {.slide title="Rastreando Formas Espaciais pelo Codificador" layout="tall-output"}

<!--en:517b8f22-->
[Verificação de Formas]{.kicker}

<!--en:3194ce35-->
Passar um tensor fictício $(1, 1, 224, 224)$ por `layer_summary` confirma como as dimensões espaciais se contraem enquanto os canais se expandem:

<!--en:4eeeaf0d-->
- **Estágio inicial de stride 4:** mapeia $224 \to \lfloor(224 - 11)/4\rfloor + 1 = 54$, produzindo $96 \times 54 \times 54$.

<!--en:702e7ebe-->
- **Camadas de pooling sobreposto $3\times 3$ de stride 2:** cada pooling mapeia o lado $n \to \lfloor(n - 3)/2\rfloor + 1$, reduzindo a resolução via $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$.

<!--en:b287cb7b-->
- **Convoluções com preenchimento:** o preenchimento $p = (k-1)/2$ ($p=2$ para $5\times 5$, $p=1$ para $3\times 3$) preserva as dimensões espaciais entre as camadas de pooling.

<!--en:b5797e25-->
- **Fronteira de achatamento:** o mapa final de $256 \times 5 \times 5$ é achatado em $6{,}400$ características por imagem.

<!--en:ed660c11-->
::: {.slide title="Balanço Camada a Camada de Parâmetros e Computação"}

<!--en:e859c495-->
[Contabilidade de Recursos]{.kicker}

<!--en:cc83ab10-->
Uma camada convolucional reutiliza cada um de seus $c_{\textrm{i}} c_{\textrm{o}} k^2$ pesos em todos os $h_{\textrm{o}} w_{\textrm{o}}$ pixels de saída, enquanto uma camada densa usa cada peso apenas uma vez por imagem:

<!--en:fab4af05-->
| Camada | Forma de saída | Parâmetros ($c_{\textrm{i}} c_{\textrm{o}} k^2 + c_{\textrm{o}}$) | Multiplicações-adições ($h_{\textrm{o}} w_{\textrm{o}} c_{\textrm{i}} c_{\textrm{o}} k^2$) |

<!--en:5b763994-->
| Conv1 ($11\times 11$, $1\to 96$, $s=4$) | $96 \times 54 \times 54$ | $11{,}712$ | $33.9\text{M}$ |

<!--en:09037f70-->
| Conv2 ($5\times 5$, $96\to 256$, $p=2$) | $256 \times 26 \times 26$ | $614{,}656$ | $415.3\text{M}$ |

<!--en:2d348c4f-->
| Conv3 ($3\times 3$, $256\to 384$, $p=1$) | $384 \times 12 \times 12$ | $885{,}120$ | $127.4\text{M}$ |

<!--en:6fa3c807-->
| Conv4 ($3\times 3$, $384\to 384$, $p=1$) | $384 \times 12 \times 12$ | $1{,}327{,}488$ | $191.1\text{M}$ |

<!--en:dd023610-->
| Conv5 ($3\times 3$, $384\to 256$, $p=1$) | $256 \times 12 \times 12$ | $884{,}992$ | $127.4\text{M}$ |

<!--en:09fc5a21-->
| Dense1 ($6400 \to 4096$) + Dense2 ($4096 \to 4096$) | $4096 \to 4096$ | $26.22\text{M} + 16.78\text{M}$ | $26.2\text{M} + 16.8\text{M}$ |

<!--en:5c071ebf-->
| Dense3 ($4096 \to 10$) | $10$ | $40{,}970$ | $0.04\text{M}$ |

<!--en:be16500f-->
| **Total** | | **$46{,}764{,}746$** | **$938.1\text{M}$** |

<!--en:8a603cad-->
::: {.slide title="A Forte Assimetria entre Parâmetros e Computação"}

<!--en:2fc3255e-->
[Gargalo de Sistemas]{.kicker}

<!--en:f7aeca79-->
- **Convoluções (8% dos parâmetros, 95.4% dos MACs):** cinco camadas convolucionais mantêm $3.72\textrm{M}$ de pesos ($15\textrm{ MB}$), mas executam $895.1\textrm{M}$ de MACs.

<!--en:bc6d642b-->
- **Cabeça densa (92% dos parâmetros, 4.6% dos MACs):** mantém $43.04\textrm{M}$ de pesos ($172\textrm{ MB}$) para apenas $43.0\textrm{M}$ de MACs ($0.25$ MACs/byte em $B=1$, severamente limitada por largura de banda de memória).

<!--en:b6a88d6e-->
::: {.slide title="Escalonamento Cosseno da Taxa de Aprendizado com Aquecimento Linear"}

<!--en:28b05c62-->
[Escalonamento de Otimização]{.kicker}

<!--en:035dd722-->
- **Aquecimento ($t < t_\textrm{w}$):** eleva linearmente $0 \to \eta_0$ ao longo de $T/10$ passos.

<!--en:5c26eb66-->
- **Decaimento de meio-cosseno:** reduz suavemente $\eta_t \to 0$ até o passo $T$.

<!--en:bc018297-->
::: {.slide title="Avançando o Escalonamento a Cada Minilote"}

<!--en:455c6b5d-->
[Configuração do Otimizador]{.kicker}

<!--en:a874b7e2-->
Atualizamos $\eta_t$ após cada passo de minilote ($T = 10 \times 469 = 4{,}690$ passos para 10 épocas com tamanho de lote 128) usando taxa de aprendizado de pico $\eta_0 = 0.03$:

<!--en:6587f722-->
Como a ReLU evita a atenuação de gradiente de $4^{-K}$ das sigmoides da LeNet, a AlexNet treina suavemente com taxa de pico $\eta_0 = 0.03$ em vez de exigir o valor agressivo $\eta = 2.0$ da LeNet.

<!--en:b49371ea-->
::: {.slide title="Treinando a AlexNet no Fashion-MNIST Redimensionado"}

<!--en:3078e51d-->
[Evidência Experimental]{.kicker}

<!--en:ff419ecc-->
Aumentamos a resolução das imagens de $28\times 28$ do Fashion-MNIST para $224\times 224$ para que sobrevivam ao estágio inicial de stride 4 e aos três estágios de pooling, e treinamos por 10 épocas:

<!--en:dd76aa9c-->
- **Convergência mais rápida que a LeNet:** a AlexNet atinge $\approx 91\%$ de acurácia de validação em 10 épocas (um terço das 30 épocas da LeNet), com perda de treinamento $\approx 0.22$ e perda de validação $\approx 0.25$.

<!--en:567ddc7c-->
- **Por que a superamostragem é uma conveniência diagnóstica:** aumentar a amostragem em $64\times$ não adiciona informação visual enquanto multiplica a computação em $2{,}250\times$ sobre a LeNet; em um conjunto simples de 10 classes, a vantagem de 1–2 pontos de acurácia vem tanto da ReLU, da inicialização de He e do decaimento cosseno quanto da capacidade do modelo.

<!--en:e398de76-->
::: {.slide title="O Que a Primeira Camada Aprendeu no Fashion-MNIST"}

<!--en:947e1e93-->
[Inspecionando Atualizações de Pesos]{.kicker}

<!--en:868db9c2-->
Subtrair os pesos aleatórios iniciais `K0` dos filtros treinados $11\times 11$ da primeira camada revela como a representação se adapta às estatísticas do conjunto de dados:

<!--en:365da7d2-->
- **Pequeno deslocamento relativo:** dez épocas deslocam os pesos da primeira camada em apenas $\approx 4\%$ de sua magnitude inicial normal de He, de modo que gráficos dos pesos brutos ainda parecem ruidosos.

<!--en:b4de2b17-->
- **Atualizações estruturadas de baixa frequência:** as diferenças $\mathbf{K}_{\text{trained}} - \mathbf{K}_0$ formam rampas suaves de brilho e barras largas orientadas.

<!--en:3b501b73-->
- **A resolução acompanha os dados:** como a superamostragem de $8\times$ das imagens em escala de cinza de $28\times 28$ não contém detalhes reais mais finos que 8 pixels, filtros $11\times 11$ aprendem gradientes suaves em vez das bordas nítidas do ImageNet.

<!--en:cd77233b-->
::: {.slide title="Teste de Conceitos: Campos Receptivos e Balanço de Memória"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:3aa51f18-->
Resolva estas duas questões de sistemas e arquitetura:

<!--en:f2645529-->
1. **Intensidade aritmética da primeira camada:** a Conv1 tem $11{,}712$ parâmetros float32 ($46.8\text{ KB}$) e realiza $33.9\text{M}$ de multiplicações-adições por imagem; a Dense1 tem $26.22\text{M}$ de parâmetros float32 ($104.9\text{ MB}$) e realiza $26.22\text{M}$ de multiplicações-adições. Qual é a razão de multiplicações-adições por byte de pesos lidos na Conv1 vs. na Dense1 com tamanho de lote $B=1$?

<!--en:544642c2-->
2. **Cálculo da saída espacial:** se passarmos uma imagem RGB de $227\times 227$ (como na AlexNet completa para o ImageNet) pela Conv1 ($11\times 11$, stride 4, preenchimento 0), qual grade espacial entra na primeira camada de max-pooling, e qual é o tamanho do vetor achatado após a terceira camada de max-pooling?

<!--en:557b98b6-->
**Respostas:**

<!--en:7a13a8ed-->
1. **Conv1:** $33.9\text{M} / 46.8\text{ KB} \approx 724$ MACs/byte (fortemente limitada por computação). **Dense1:** $26.22\text{M} / 104.9\text{ MB} = 0.25$ MACs/byte (intensidade aritmética quase $2{,}900\times$ menor, fortemente limitada por largura de banda de memória).

<!--en:e0f3aa8d-->
2. A Conv1 mapeia $227 \to \lfloor(227 - 11)/4\rfloor + 1 = 55$. As camadas subsequentes de pooling $3\times 3$ com stride 2 mapeiam $55$ $\to$ $27$ $\to$ $13$ $\to$ $6$, de modo que o mapa de características final de $256\times 6\times 6$ é achatado em $9{,}216$ unidades (tornando a Dense1 igual a $9216 \times 4096 = 37.7\text{M}$ de pesos).

<!--en:7f134bd0-->
::: {.slide title="Resumo: Principais Conclusões sobre a AlexNet"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:93d75aff-->
| Conceito / componente | Forma matemática / estrutural | Papel e conclusão de sistemas |

<!--en:b561cecf-->
| **Aprendizado de representações de ponta a ponta** | Retropropagação atualiza Conv1–Conv5 junto com Dense1–3 | Submissão da AlexNet reduziu o erro top-5 no ImageNet de 26.2% para 15.3%, substituindo SIFT/HOG |

<!--en:bbacd6a5-->
| **ReLU, com inicialização de He (2015)** | $\max(x, 0)$ com $W \sim \mathcal{N}(0, 2/(c_{\textrm{i}}k^2))$ | Derivada $1$ nas unidades ativas evita o decaimento sigmoide de gradiente $4^{-K}$ |

<!--en:56d23347-->
| **Max-pooling sobreposto** | Janela $3\times 3$, stride $2$: $n \mapsto \lfloor(n-3)/2\rfloor + 1$ | Reduz a resolução $224$ $\to$ $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$ preservando as ativações mais fortes |

<!--en:e1879c70-->
| **Divisão computação vs. parâmetros** | Convs: 3.7M parâm. (8%), 895M MACs (95%)<br>Cabeça densa: 43.0M parâm. (92%), 43M MACs (5%) | Convoluções reutilizam pesos espacialmente; cabeça densa infla a memória e exige Dropout($0.5$) |

<!--en:a6c4c949-->
| **Escalonamento cosseno com aquecimento** | Rampa linear até $\eta_0$ ao longo de $t_{\textrm{w}}$, depois $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | Estabiliza pesos iniciais aleatórios e permite convergência limpa das iterações finais |
