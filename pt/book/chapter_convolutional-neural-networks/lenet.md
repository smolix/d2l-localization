<!--en:6e254baa-->
# LeNet

<!--en:629af925-->
Temos agora em mãos todos os blocos construtivos de uma rede neural convolucional: camadas convolucionais (:numref:`sec_conv_layer`), preenchimento e stride (:numref:`sec_padding`), múltiplos canais (:numref:`sec_channels`) e pooling (:numref:`sec_pooling`). É hora de reuni-los em um classificador completo de imagens e colocar nossos argumentos anteriores à prova: respeitar a estrutura espacial bidimensional realmente supera um MLP padrão?

<!--en:59500680-->
Nosso baseline é o MLP da :numref:`sec_mlp-implementation`, que alcança cerca de 87% de acurácia de validação no Fashion-MNIST após 30 épocas. Enquanto o MLP achata cada imagem em 784 números não ordenados (:numref:`sec_why-conv`), uma CNN preserva a grade de pixels e aplica kernels locais compartilhados em todas as posições espaciais. Para comparar as duas arquiteturas de forma justa, treinamos nossa CNN com a mesma perda de entropia cruzada, o mesmo otimizador SGD e o mesmo orçamento de 30 épocas. Como um único número de acurácia nunca conta a história completa, inspecionaremos também os filtros aprendidos pela primeira camada convolucional e executaremos um experimento controlado em imagens com pixels embaralhados para verificar de onde vem a vantagem da CNN.

<!--en:87a8f03e-->
A arquitetura que implementamos é a *LeNet*, batizada em homenagem a Yann LeCun, que a desenvolveu com colegas nos laboratórios AT&T Bell Labs para reconhecer dígitos manuscritos :cite:`LeCun.Bottou.Bengio.ea.1998`. Ela marcou o ápice de uma década de pesquisa iniciada com uma das primeiras redes convolucionais de ponta a ponta treinadas por retropropagação :cite:`LeCun.Boser.Denker.ea.1989`. Em 1998, a LeNet-5 alcançava taxas de erro inferiores a 1% em dígitos manuscritos, rivalizando com as máquinas de vetores de suporte que dominavam o aprendizado de máquina na época, e variantes dela foram implantadas comercialmente para ler valores manuscritos em cheques bancários e depósitos em caixas eletrônicos. A LeNet forneceu uma prova inicial e convincente de que uma rede aprendida de ponta a ponta podia substituir pipelines de visão cuidadosamente projetados à mão.

<!--en:83a13027-->
## A Arquitetura da LeNet

<!--en:3c5b9eb4-->
Em alto nível, a LeNet divide-se de forma limpa em dois estágios, ilustrados na :numref:`img_lenet`: um *codificador convolucional* construído a partir de dois blocos convolucionais, seguido por uma *cabeça densa de classificação* composta por três camadas totalmente conectadas.

<!--en:b734da0c-->
![Fluxo de dados na LeNet sobre uma imagem de $28\times28$ do Fashion-MNIST, com os mapas de características desenhados em escala. Cada janela sombreada produz a unidade escura para a qual aponta na camada seguinte. As três camadas totalmente conectadas possuem 120, 84 e 10 saídas.](../img/lenet.svg)

<!--en:9c8ccaf1-->
Cada bloco convolucional combina uma camada convolucional de $5\times5$ e uma ativação sigmoide com uma camada de pooling médio de $2\times2$ com stride 2. A primeira camada convolucional produz 6 canais e a segunda produz 16.

<!--en:e1eac88f-->
A saída do codificador tem forma com canais primeiro `(batch_size, channels, height, width)`.

<!--en:faa798a0-->
A saída do codificador tem forma com canais por último `(batch_size, height, width, channels)`.

<!--en:2385e032-->
Para conectar o codificador convolucional ao bloco denso, achatamos os mapas espaciais de características de cada exemplo em um único vetor, produzindo uma matriz bidimensional com uma linha por exemplo do minilote. Três camadas totalmente conectadas projetam então esse vetor através de 120 e 84 unidades ocultas até 10 logits de saída, um por classe, exatamente como na regressão softmax.

<!--en:918076a4-->
Observe que esta é a versão pedagógica padrão da LeNet-5, e não uma réplica histórica bit a bit. Ela preserva a alternância entre convoluções e pooling da rede de 1998, bem como as larguras de suas camadas (6, 16, 120 e 84), enquanto simplifica detalhes legados raramente usados hoje (como uma ativação $\tanh$ escalonada, escalas e vieses aprendíveis no pooling, conexões esparsas de canais entre as duas convoluções e unidades de saída de função de base radial). Um detalhe histórico permanece visível em nosso código: a LeNet-5 original recebia entradas de $32\times32$. Os dígitos do MNIST têm $28\times28$, e o artigo de 1998 os cercou com dois pixels de fundo em cada lado para que traços próximos à borda de um dígito caíssem dentro dos campos receptivos dos detectores superiores de características. Dois pixels de preenchimento em nossa primeira camada convolucional cumprem a mesma função, e a primeira convolução de $5\times5$ produz novamente uma saída de $28\times28$.

<!--en:0d5281e2-->
Antes de definir a rede, escrevemos `init_cnn` para inicializar todos os pesos convolucionais e lineares com a inicialização uniforme de Xavier (:numref:`subsec_xavier`).

<!--en:a66f8205-->
Nos frameworks modernos de aprendizado profundo, montar `LeNet` requer apenas um único bloco `Sequential`, `self.net`, que encadeia os dois estágios convolução–pooling com as três camadas totalmente conectadas, definindo todos os vieses como zero.

<!--en:f459d050-->
## Formas das Camadas

<!--en:b0274796-->
Como um único valor incorreto de preenchimento ou uma camada de achatamento esquecida desloca todas as formas subsequentes de tensores, é uma boa prática verificar as formas intermediárias antes de iniciar o treinamento. A :numref:`img_lenet_vert` esquematiza a LeNet em notação compacta ao lado da forma esperada do tensor em cada fronteira. Para conferir que nossa implementação corresponde a esse diagrama, passamos um tensor fictício de canal único de $28 \times 28$ pelo modelo e imprimimos a forma de saída após cada camada. Empacotamos esse diagnóstico como um método `layer_summary` em `d2l.Classifier` para podermos reutilizá-lo em arquiteturas mais profundas no próximo capítulo.

<!--en:1867a293-->
![Notação compacta para a LeNet. Ao lado de cada seta está a forma do tensor que ela transporta, como canais@altura×largura.](../img/lenet-vert.svg)

<!--en:2122c23a-->
As formas impressas coincidem exatamente com a :numref:`img_lenet_vert` e seguem nossas regras de forma de saída da :numref:`sec_padding`. Um kernel de $5\times5$ sem preenchimento reduz altura e largura em 4: nossa primeira camada convolucional adiciona 2 pixels de preenchimento por lado para preservar a resolução de $28\times28$, ao passo que a segunda não usa preenchimento e reduz $14\times14$ para $10\times10$. Cada camada de pooling médio de $2\times2$ reduz pela metade ambas as dimensões espaciais ($28 \to 14$ e $10 \to 5$). Enquanto isso, a profundidade de canais expande-se de 1 para 6 e para 16 conforme o codificador troca resolução espacial por representações mais ricas de características. Achatar o tensor final de $16 \times 5 \times 5$ produz um vetor de dimensão 400, que o bloco denso comprime progressivamente até 10 logits de classe.

<!--en:f6e676b8-->
## Parâmetros e Multiplicações-Adições

<!--en:713fe72e-->
Com a forma de saída de cada camada verificada, podemos contabilizar tanto a memória de parâmetros quanto o custo aritmético. Lembre-se da :numref:`subsec_multi-output-channels` de que uma camada convolucional com $c_\textrm{i}$ canais de entrada, $c_\textrm{o}$ canais de saída e um kernel de $k\times k$ armazena $c_\textrm{i} c_\textrm{o} k^2$ pesos mais $c_\textrm{o}$ vieses, e reutiliza cada peso uma vez por posição espacial de saída. Em contrapartida, uma camada totalmente conectada usa cada peso apenas uma vez por exemplo. A :numref:`tab_lenet_cost` detalha esses números ao longo da LeNet.

<!--en:2bc4477b-->
:Parâmetros e multiplicações-adições por exemplo das camadas da LeNet. Camadas de pooling e de ativação não possuem parâmetros.

<!--en:ca5784dc-->
| camada | saída | parâmetros | multiplicações-adições |

<!--en:bc4602f5-->
| convolução $5\times5$, 1 para 6 canais | 6@28×28 | $150 + 6 = 156$ | $150 \times 784 = 117{,}600$ |

<!--en:6c059c52-->
| convolução $5\times5$, 6 para 16 canais | 16@10×10 | $2{,}400 + 16 = 2{,}416$ | $2{,}400 \times 100 = 240{,}000$ |

<!--en:8d330626-->
| totalmente conectada, 400 para 120 | 120 | $48{,}000 + 120 = 48{,}120$ | $48{,}000$ |

<!--en:bcec0073-->
| totalmente conectada, 120 para 84 | 84 | $10{,}080 + 84 = 10{,}164$ | $10{,}080$ |

<!--en:26c8e770-->
| totalmente conectada, 84 para 10 | 10 | $840 + 10 = 850$ | $840$ |

<!--en:4dfec91a-->
| total | | $61{,}706$ | $416{,}520$ |

<!--en:12fbcf12-->
Esse detalhamento evidencia uma divisão marcante entre memória e computação que reaparece em todo o projeto de CNNs. As duas camadas convolucionais respondem por apenas 4% dos parâmetros da LeNet, mas executam 86% de suas multiplicações-adições, pois cada peso do kernel é avaliado sobre toda uma grade espacial. Por outro lado, apenas a primeira camada totalmente conectada concentra 78% dos parâmetros enquanto contribui com somente 12% da aritmética. Comparada ao nosso MLP anterior no Fashion-MNIST (203 530 parâmetros e cerca de 203 000 multiplicações-adições por imagem), a LeNet utiliza menos de um terço dos parâmetros enquanto realiza aproximadamente o dobro de computação.

<!--en:4723154f-->
## Treinamento

<!--en:775533ff-->
Assim como no MLP, treinamos a LeNet minimizando a perda de entropia cruzada com o SGD em minilotes por 30 épocas, usando tamanho de minilote 128 (metade dos 256 do MLP). Um hiperparâmetro, contudo, precisa mudar substancialmente: a taxa de aprendizado. Como a derivada da ativação sigmoide nunca excede $1/4$ (:numref:`subsec_activation-functions`), os gradientes que retornam até a primeira camada convolucional são atenuados por quatro sigmoides sucessivas. Na taxa de aprendizado de 0.1 do MLP, o treinamento se arrasta: a acurácia de validação permanece próxima do acaso pelas primeiras duas a quatro épocas e sobe para apenas cerca de 73% após 10 épocas. Por isso, elevamos a taxa de aprendizado para 2.0 (um fator ajustado empiricamente de vinte, refletindo a menor escala dos gradientes).

<!--en:ffc3de5f-->
Como na :numref:`subsec_device_aware_trainer`, `d2l.Trainer` despacha automaticamente o treinamento para uma GPU quando disponível.

<!--en:b2055964-->
Após 30 épocas, a LeNet alcança aproximadamente 88–90% de acurácia de validação, superando os ~87% do MLP apesar de ter menos de um terço dos parâmetros.

<!--en:225296ea-->
Observe atentamente também o início da curva de treinamento. Dependendo puramente da inicialização aleatória, a acurácia às vezes sobe imediatamente, enquanto em outras execuções paira no nível do acaso (10%) com a perda presa perto de $\ln 10 \approx 2.3$ por algumas épocas antes de decolar repentinamente. Durante esse platô inicial, a rede prevê probabilidades uniformes quase idênticas para todas as imagens: após passar por quatro camadas sigmoides, variações nos logits dependentes da entrada são inicialmente pequenas demais para separar as classes. Quantificamos esse efeito de atenuação do sinal em um exercício abaixo e veremos o mesmo platô reaparecer em nosso experimento de embaralhamento de pixels.

<!--en:3b95e448-->
### As Características Aprendidas

<!--en:8652eca9-->
Na regressão softmax, podíamos visualizar diretamente os pesos de cada classe como uma imagem modelo de $28\times28$ (:numref:`sec_softmax_scratch`), e de modo semelhante cada unidade oculta de um MLP ponderava posições fixas de pixels (:numref:`sec_mlp-implementation`). Um kernel convolucional, em contrapartida, não está preso a nenhum pixel específico: é apenas um patch de pesos de $5\times5$ difícil de interpretar isoladamente. Para entender o que a primeira camada convolucional descobriu, extraímos primeiro um tênis (classe 7) e uma camisa (classe 6) de um minilote de validação para um tensor `X` de duas imagens.

<!--en:eebfd86c-->
Em seguida, passamos `X` pela primeira camada convolucional e sua ativação sigmoide para extrair os seis mapas de características `maps` de $28 \times 28$ ao lado dos kernels aprendidos `kernels` de $5 \times 5$.

<!--en:2a6b26c1-->
Podemos agora exibir os seis `kernels` na linha superior acima das imagens de entrada `images` e seus seis mapas de características `maps` pós-sigmoide, escalonando cada painel independentemente de seu mínimo (preto) ao seu máximo (branco).

<!--en:84a317cb-->
Ao longo de diferentes execuções de treinamento, duas famílias distintas de mapas de características emergem de forma consistente. Alguns canais atuam como detectores locais de brilho ou de primeiro plano, reproduzindo a silhueta preenchida da peça de vestuário (clara sobre fundo escuro ou invertida). Os canais restantes acendem seletivamente ao longo dos contornos da peça, sobretudo em suas fronteiras esquerda ou direita. Examinar seus kernels de $5\times5$ revela como eles fazem isso: colunas claras pareadas ao lado de colunas escuras, formando parentes aprendidos de múltiplas linhas do kernel manual de bordas verticais $(1, -1)$ da :numref:`subsec_edge_detection`. Antes, tivemos de fornecer um mapa explícito de bordas alvo para que a descida de gradiente aprendesse um filtro de bordas; aqui, recebendo nada além de pixels brutos de roupas e rótulos de classe, a LeNet descobre por conta própria que bordas e silhuetas são blocos construtivos úteis para a classificação visual. (A atribuição exata de papéis entre os seis canais varia de execução para execução.)

<!--en:4a8cca01-->
### Pixels Embaralhados

<!--en:b6768043-->
Quanta importância devemos dar a um ganho de 1–3 pontos percentuais sobre o MLP? Isoladamente, essa margem poderia ser ruidosa: a acurácia de validação do MLP oscila cerca de um ponto de época para época (:numref:`sec_mlp-implementation`), e a LeNet também difere em profundidade, função de ativação e taxa de aprendizado. Um experimento controlado mais limpo remove exatamente a única informação que só as convoluções exploram: a adjacência espacial. Retomando o experimento mental da introdução do capítulo, sorteamos uma única permutação aleatória fixa das 784 posições de pixels e aplicamos exatamente essa mesma reordenação a todas as imagens de treinamento e de validação.

<!--en:bfb39243-->
Aplicamos agora `shuffle_pixels` com essa permutação compartilhada `perm` a todas as imagens nas divisões de treinamento e de validação de `data_shuffled`.

<!--en:fa4a499d-->
Visualizar um minilote de validação de `data_shuffled` confirma que permutar as 784 coordenadas de pixels destrói todos os contornos reconhecíveis das peças, deixando padrões que parecem pura estática aos olhos humanos.

<!--en:ab4a5b04-->
Um MLP é completamente cego a essa permutação, e nem sequer precisamos retreiná-lo para provar o porquê: permutar as coordenadas de entrada apenas reordena as linhas de sua primeira matriz de pesos $\mathbf{W}^{(1)}$. Como cada peso é inicializado de forma idêntica e independente, treinar em pixels embaralhados é estatisticamente idêntico a treinar nas imagens originais, produzindo a mesma acurácia de ~87%. Para a LeNet, porém, o embaralhamento destrói a localidade espacial: cada kernel de $5\times5$ passa a ler 25 pixels espalhados aleatoriamente pela peça original. Vamos retreinar a LeNet exatamente com as mesmas configurações no conjunto de dados embaralhado e traçar ambas as curvas de validação lado a lado.

<!--en:8e6425cd-->
Nos pixels embaralhados, a LeNet cai vários pontos percentuais, para cerca de 85–86% em uma execução típica, empatando com o MLP ou ficando ligeiramente abaixo dele. Uma vez destruída a estrutura de vizinhança espacial, a vantagem da LeNet desaparece, confirmando que sua superioridade sobre o MLP decorre diretamente de seu viés indutivo convolucional.

<!--en:313a1350-->
Observe que o platô inicial no nível do acaso também pode reaparecer aqui, e de forma igualmente imprevisível. Embora raramente ultrapasse poucas épocas nas imagens ordenadas, nas imagens embaralhadas uma inicialização desfavorável pode ocasionalmente deixar o modelo preso perto do acaso durante boa parte da execução de 30 épocas, reduzindo ainda mais a acurácia final. Essa instabilidade provém do empilhamento de quatro ativações sigmoides, e não da ordenação dos pixels em si; mesmo nas execuções que escapam imediatamente do platô, a LeNet em pixels embaralhados nunca supera o MLP.

<!--en:eab348fa-->
Por fim, conectemos a LeNet de volta aos princípios de simetria da :numref:`sec_why-conv`. Classificadores de imagens idealizados teriam camadas de características estritamente equivariantes à translação e uma saída estritamente invariante à translação, mas a LeNet não realiza nenhum dos dois de forma exata: convoluções com preenchimento quebram a equivariância perto das bordas, o pooling absorve apenas deslocamentos que permanecem dentro de um bloco de pooling (:numref:`sec_pooling`) e achatar os mapas finais de $5\times5$ atribui pesos densos distintos a cada célula espacial. A tolerância a deslocamentos da LeNet é, portanto, apenas parcial: suficiente para o Fashion-MNIST, em que cada peça está bem centralizada, mas inadequada para cenas sem restrições.

<!--en:783e6248-->
Em conjunto, nossos dois experimentos demonstram que uma CNN pode igualar e superar um MLP usando menos de um terço dos parâmetros, precisamente porque o compartilhamento de pesos permite que cada kernel aprenda um padrão visual local uma única vez e o detecte em qualquer posição da grade. Em imagens minúsculas de $28\times28$, essa eficiência é um bônus modesto; nas fotografias de megapixels discutidas na :numref:`sec_why-conv`, em que uma única camada densa exige um bilhão de pesos, o mesmo princípio determina se um modelo sequer pode ser construído. Tornar redes convolucionais profundas *fáceis de treinar* em grande escala é o próximo desafio, e a convergência lenta e errática das quatro camadas sigmoides da LeNet já antecipa por que as arquiteturas modernas precisaram evoluir muito além de 1998.

<!--en:30ac03ff-->
## Resumo

<!--en:48f23353-->
A LeNet combina um codificador convolucional (que troca progressivamente resolução espacial por representações mais profundas em canais) com uma cabeça classificadora totalmente conectada de três camadas. Suas camadas convolucionais concentram apenas 4% dos parâmetros, mas realizam 86% das multiplicações-adições, ao passo que somente a primeira camada densa responde por 78% dos parâmetros. Treinada sob a mesma configuração de SGD por 30 épocas que o MLP da :numref:`sec_mlp-implementation`, a LeNet alcança ~88–90% de acurácia de validação no Fashion-MNIST (contra ~87% do MLP) com menos de um terço dos parâmetros, aprendendo automaticamente filtros de silhueta e de bordas verticais apenas a partir dos rótulos de classe. Embaralhar as posições dos pixels elimina esse ganho, isolando a localidade espacial como sua origem. Ao mesmo tempo, propagar gradientes por quatro camadas sigmoides obriga a usar uma taxa de aprendizado muito maior (2.0 em vez de 0.1) e provoca platôs iniciais imprevisíveis no treinamento.

<!--en:c044f774-->
Embora a estrutura geral de codificador mais cabeça permaneça fundamental, quase todos os componentes individuais da LeNet foram modernizados desde então: ReLUs substituíram sigmoides, pooling máximo e convoluções com stride substituíram o pooling médio, pooling médio global seguido por uma única camada linear substituiu cabeças densas pesadas e camadas de normalização estabilizaram o treinamento profundo. No próximo capítulo, começando pela AlexNet (:numref:`sec_alexnet`), acompanhamos esses avanços arquiteturais um a um conforme as redes crescem em profundidade, largura e resolução.

<!--en:2294243a-->
## Exercícios

<!--en:13b58d32-->
1. [code] **Componentes modernos.** Retreine `LeNet` com as alterações abaixo, usando as configurações de treinamento desta seção, e compare a acurácia de validação de cada variante após 30 épocas com a de `LeNet`.
    1. Substitua o pooling médio pelo pooling máximo.
    1. Substitua as ativações sigmoides por ReLU. Se a perda divergir ou a acurácia permanecer no nível do acaso, reduza a taxa de aprendizado até o treinamento funcionar e informe a taxa de aprendizado utilizada.
    1. Faça ambas as alterações juntas e chame o resultado de LeNet modernizada. Qual das duas alterações responde pela maior parte da diferença em acurácia?
    1. ● Com os pesos que o modelo possui no início do treinamento, meça para `LeNet` e para a LeNet modernizada a norma do gradiente da perda em relação ao primeiro kernel convolucional e o desvio padrão dos logits ao longo de um minilote. A dedução da inicialização de Xavier na :numref:`subsec_xavier` supõe entradas com média zero e sem não linearidade. Use a média da saída da sigmoide e sua inclinação $\sigma'(0) = 1/4$ para explicar suas medições, a taxa de aprendizado de que `LeNet` precisa e as épocas no nível do acaso no início de seu treinamento.
   :exlabel:`ex_lenet-modern-components`

<!--en:01889a98-->
2. [code] **MNIST original.** Escreva uma classe de dados `MNIST` adaptando `d2l.FashionMNIST` e treine nela tanto `LeNet` quanto o MLP da :numref:`sec_mlp-implementation`, com as configurações que cada um utiliza para o Fashion-MNIST. :citet:`LeCun.Bottou.Bengio.ea.1998` relatam uma taxa de erro de teste inferior a 1% para a LeNet-5 no MNIST.
    1. Compare a taxa de erro de validação de `LeNet` com esse valor. Ambas são medidas sobre as mesmas imagens: assim como no Fashion-MNIST, nosso conjunto de validação é o conjunto de teste oficial da base.
    1. Para cada conjunto de dados, calcule a diferença e a razão entre as taxas de erro de validação das duas redes. A :numref:`sec_fashion_mnist` afirma que o MNIST torna menos visíveis as diferenças entre classes de modelos. Cada uma das duas medidas corrobora essa afirmação?

<!--en:acca566c-->
3. [code] **Mapas de características mais profundos.** O texto exibiu os mapas de características da primeira camada convolucional.
    1. Exiba os 16 mapas de características da segunda camada convolucional da rede `LeNet` treinada, após sua sigmoide, para imagens de validação de duas classes facilmente confundidas, por exemplo pulôveres e casacos. Você ainda consegue dizer a que um canal responde? Quais canais mais diferem entre as duas classes?
    1. Treine a LeNet modernizada do problema :exref:`ex_lenet-modern-components` e meça a ativação máxima de cada uma de suas duas camadas convolucionais, tomada após a ReLU, em imagens de validação do Fashion-MNIST, em fotos fora da distribuição como um gato ou um carro e em ruído aleatório uniforme. Converta cada foto em uma imagem em escala de cinza de $28 \times 28$ e mantenha todas as entradas em $[0, 1]$, a faixa de pixels de `d2l.FashionMNIST`. Os máximos para fotos e ruído caem dentro ou claramente fora da faixa observada nas imagens de validação?

<!--en:6490782e-->
4. [code] **Peças deslocadas.** O texto argumentou que `LeNet` é apenas parcialmente tolerante a deslocamentos.
    1. Desloque cada imagem de validação em um, dois e quatro pixels para a direita, preenchendo as colunas esvaziadas com zeros, e meça a acurácia de validação da rede `LeNet` treinada em cada conjunto deslocado. Quais deslocamentos a rede tolera? Relacione o que você encontrar às duas camadas de pooling e à cabeça densa.
    1. Explique por que treinar `LeNet` em cópias transladadas de suas imagens de treinamento pode melhorar a acurácia em imagens de validação deslocadas, mesmo que suas camadas convolucionais compartilhem pesos em todas as posições.

    *Adaptado de Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html), Capítulo 6.*

<!--en:f636dc67-->
5. [code] **A cabeça densa.** ● A :numref:`tab_lenet_cost` mostra que a primeira camada totalmente conectada concentra 78% dos parâmetros da LeNet.
    1. Substitua toda a cabeça densa, desde o achatamento até a camada de saída, por pooling médio global seguido de uma única camada linear de 16 para 10 unidades. Quantos parâmetros a rede tem agora? Antes de treinar, preveja se a acurácia de validação mudará em mais de um ponto percentual em relação a `LeNet`; depois retreine e compare.
    1. Em vez disso, conecte diretamente a saída convolucional achatada de dimensão 400 a uma camada linear de saída de dez classes. Quantos parâmetros essa rede possui? Retreine e compare a acurácia das duas cabeças reduzidas entre si e com sua previsão. O que essa comparação revela sobre onde a capacidade da LeNet é utilizada?

    *Adaptado de Michael Nielsen, [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/chap6.html), Capítulo 6.*

<!--en:882b13af-->
[Discussões](https://d2l.discourse.group/t/73)

<!--en:c3a0473c-->
[Discussões](https://d2l.discourse.group/t/74)

<!--en:5d436cd1-->
[Discussões](https://d2l.discourse.group/t/275)

<!--en:65c2bcd0-->
[Discussões](https://d2l.discourse.group/t/18000)

<!--en:d77a1722-->
Redes Neurais Convolucionais (LeNet)<br>**codificador convolucional · cabeça densa · divisão entre parâmetros e FLOPs · filtros aprendidos · teste de pixels embaralhados**

<!--en:492c0a27-->
::: {.slide title="Colocando uma CNN Espacial contra Nosso MLP Achatado"}

<!--en:81cd2726-->
[Motivação e o Benchmark no Fashion-MNIST]{.kicker}

<!--en:c4ed34fa-->
- **MLP do Capítulo §{num:chap_perceptrons} ($784 \to 256 \to 10$):** achata imagens de $28 \times 28$, usando **$203{,}530$ parâmetros** para alcançar $\approx 87\%$ de acurácia de validação.

<!--en:b1c34e5d-->
- **CNN espacial LeNet-5:** preserva a localidade 2D e compartilha kernels de $5 \times 5$ no espaço, alcançando **$\approx 88\text{--}90\%$** com **$3.3\times$ menos parâmetros** ($61{,}706$).

<!--en:8759dcc1-->
- **Teste controlado:** também permutaremos todos os 784 pixels para isolar o viés indutivo espacial.

<!--en:e50f452a-->
::: {.slide title="A Arquitetura da LeNet: Codificador Mais Cabeça Densa"}

<!--en:c5f70411-->
[Dois Blocos Convolucionais Seguidos por Três Camadas Densas]{.kicker}

<!--en:22a096cd-->
A LeNet divide-se em um **codificador convolucional** (trocando resolução espacial $28 \to 14 \to 10 \to 5$ por profundidade de canais $1 \to 6 \to 16$) e uma **cabeça densa de classificação** ($400 \to 120 \to 84 \to 10$):

<!--en:bb36daae-->
- **Bloco convolucional 1:** convolução de $5 \times 5$ ($1 \to 6$ canais, $p=2, s=1$) $\to$ Sigmoid $\to$ AvgPool de $2 \times 2$ ($s=2$).

<!--en:04c80968-->
- **Bloco convolucional 2:** convolução de $5 \times 5$ ($6 \to 16$ canais, $p=0, s=1$) $\to$ Sigmoid $\to$ AvgPool de $2 \times 2$ ($s=2$).

<!--en:11db2e6e-->
- **Cabeça densa:** flatten ($16 \times 5 \times 5 = 400$) $\to$ Dense ($120$) $\to$ Sigmoid $\to$ Dense ($84$) $\to$ Sigmoid $\to$ Dense ($10$).

<!--en:307e5639-->
::: {.slide title="LeNet-5 Histórica (1998) vs. Nossa LeNet Pedagógica"}

<!--en:9b1af922-->
[Por Que a Primeira Camada Usa Preenchimento p = 2 em Imagens 28×28]{.kicker}

<!--en:fcb91f01-->
- **Preenchimento $p = 2$ em Conv1:** preenche imagens de $28 \times 28$ do Fashion-MNIST até $32 \times 32$ para corresponder à grade de entrada de $32 \times 32$ do artigo de 1998.

<!--en:7781f7c1-->
- **Primitivas simplificadas:** usa sigmoide padrão $\sigma(x)$, AvgPool de $2 \times 2$ sem parâmetros, acoplamento todos-para-todos $6 \to 16$ em Conv2 e entropia cruzada softmax linear em vez de unidades RBF euclidianas.

<!--en:bacd5e5b-->
::: {.slide title="Implementando a LeNet como um Módulo Sequencial"}

<!--en:e3a9c3b8-->
[Inicialização Uniforme de Xavier e Pilha Sequencial de Camadas]{.kicker}

<!--en:e20fcc30-->
Inicializamos todos os pesos com Xavier e empilhamos o codificador e a cabeça densa em um único `Sequential`:

<!--en:b6da03f3-->
::: {.slide title="Rastreando Formas de Tensores pela LeNet" layout="tall-output"}

<!--en:4f849f5f-->
[Redução Espacial e Expansão de Canais, Camada por Camada]{.kicker}

<!--en:dc839126-->
::: {.slide title="Onde Estão os Parâmetros vs. Onde Ocorrem os FLOPs"}

<!--en:6b0789e3-->
[A Assimetria Fundamental entre Memória e Computação nas CNNs]{.kicker}

<!--en:6fe2c2f9-->
- **Convoluções ($4.2\%$ dos parâmetros, $85.9\%$ dos MACs):** Conv1 ($156$ parâmetros) e Conv2 ($2{,}416$ parâmetros) reutilizam cada peso em $784$ e $100$ posições espaciais ($357{,}600$ MACs).

<!--en:b2f786a6-->
- **Cabeça densa ($95.8\%$ dos parâmetros, $14.1\%$ dos MACs):** `Dense1` ($400 \to 120$) concentra **$78\%$ de todos os pesos** ($48{,}120$), mas executa apenas uma vez por imagem.

<!--en:0cef38df-->
::: {.slide title="Armadilha: Quatro Sigmoides e Desaparecimento de Gradientes"}

<!--en:4f83174a-->
[Por Que a LeNet Precisa de Taxa de Aprendizado 2.0 em Vez de 0.1 do MLP]{.kicker}

<!--en:e11c7a95-->
- **Teto da derivada $\sigma'(x) \le \tfrac{1}{4}$:** o gradiente de Conv1 carrega quatro fatores $\sigma'$, cujo produto é no máximo $(1/4)^4 = 1/256$.

<!--en:2080985e-->
- **Platô inicial em $\ln 10 \approx 2.30$:** sigmoides agrupam-se perto de $0.5$, esmagando a variância dos logits no início do treinamento.

<!--en:3ff26384-->
- **Compensação:** a LeNet clássica exige $\eta = 2.0$ ($20\times$ maior do que $\eta = 0.1$ do MLP com ReLU).

<!--en:0a3764ba-->
::: {.slide title="Treinando a LeNet no Fashion-MNIST"}

<!--en:07c0ec53-->
[30 Épocas de SGD em Minilotes (Tamanho de Lote 128, lr = 2.0)]{.kicker}

<!--en:7679eaff-->
- **Trajetória:** após um platô dependente da inicialização em $\mathcal{L} \approx 2.30$ (de nenhuma a poucas épocas), a acurácia de validação alcança **$\approx 88\text{--}90\%$** ($3.3\times$ menos parâmetros do que o MLP).

<!--en:57cf3c2b-->
::: {.slide title="Extraindo Kernels e Mapas de Características da Primeira Camada"}

<!--en:b780b779-->
[Sondando Conv1 em um Tênis e uma Camisa de Validação]{.kicker}

<!--en:dbb9208b-->
Diferentemente dos modelos globais de $28 \times 28$ de uma camada densa, Conv1 aprende seis kernels locais de $5 \times 5$. Para ver o que cada canal detecta, extraímos os $6$ kernels aprendidos de $5 \times 5$ ao lado de seus mapas de características pós-sigmoide de $28 \times 28$ em um tênis e em uma camisa:

<!--en:056731f1-->
::: {.slide title="Visualizando os Filtros de Bordas e Silhuetas Aprendidos pela LeNet"}

<!--en:22ed13d5-->
[Emergência de Detectores de Bordas Orientadas Apenas a Partir de Rótulos de Classe]{.kicker}

<!--en:443367df-->
::: {.slide title="Experimento Controlado: O Teste de Embaralhamento de Pixels"}

<!--en:942bfcb7-->
[Destruindo a Adjacência Espacial com uma Única Permutação Aleatória Fixa]{.kicker}

<!--en:b2578795-->
- **Invariância do MLP:** $(\mathbf{X}\mathbf{P})\mathbf{W}^{(1)} = \mathbf{X}(\mathbf{P}\mathbf{W}^{(1)})$ apenas permuta linhas iniciais i.i.d. ($\approx 87\%$).

<!--en:710cd6d1-->
- **Localidade da CNN quebrada:** cada janela de $5 \times 5$ lê 25 pixels espalhados.

<!--en:4b2870ea-->
::: {.slide title="Visualizando Peças do Fashion-MNIST com Pixels Embaralhados"}

<!--en:8561407b-->
[Mesmo Conteúdo de Informação, Zero Geometria Local]{.kicker}

<!--en:e6fdf370-->
Cada imagem permutada ainda contém exatamente as mesmas 784 intensidades de pixels em uma ordem consistente de coordenadas, mas parece puro ruído branco para a visão humana:

<!--en:39c8f583-->
::: {.slide title="Pixels Ordenados vs. Embaralhados: O Priori Espacial"}

<!--en:a08e4c47-->
[Retreinando a LeNet no Fashion-MNIST Embaralhado]{.kicker}

<!--en:8a230a85-->
::: {.slide title="Pixels Ordenados vs. Embaralhados: O Priori Espacial (cont.)"}

<!--en:a08e4c47-2-->
[Retreinando a LeNet no Fashion-MNIST Embaralhado]{.kicker}

<!--en:2338f6dd-->
- **Viés indutivo isolado:** destruir a localidade espacial 2D derruba a LeNet em $3\text{--}4$ pontos ($\approx 85\text{--}86\%$), eliminando seu ganho sobre o MLP.

<!--en:e114d365-->
::: {.slide title="Onde a LeNet Fica Aquém da Invariância a Deslocamentos"}

<!--en:7de759d8-->
[Efeitos de Borda, Blocos de Pooling Local e a Cabeça Densa Achatada]{.kicker}

<!--en:66464491-->
- **1. Bordas com preenchimento:** deslocar perto da moldura altera a contagem de zeros em Conv1 ($p=2$).

<!--en:98278698-->
- **2. Blocos de pooling local:** o AvgPool de $2 \times 2$ salta sempre que um pico cruza a fronteira de um bloco.

<!--en:8b5d249d-->
- **3. Cabeça densa achatada ($400 \to 120$):** atribui pesos distintos a cada uma das células espaciais de $5 \times 5$.

<!--en:a07c408a-->
::: {.slide title="Trinta Anos de Evolução: Da LeNet às CNNs Modernas"}

<!--en:68b00a4d-->
[Mesma Estrutura Codificador-Mais-Cabeça, Componentes Modernizados]{.kicker}

<!--en:749d9fe0-->
- **Propagação do sinal:** CNNs modernas substituem Sigmoid + Xavier por **ReLU/GELU + inicialização de He + BatchNorm/LayerNorm + atalhos residuais**, eliminando a atenuação de gradientes de $(1/4)^L$.

<!--en:f466586f-->
- **Redução de resolução e cabeça:** convoluções com stride 2 e **pooling médio global** substituem o pooling médio e a cabeça densa de 3 camadas.

<!--en:65ec60bc-->
::: {.slide title="Teste de Conceitos: Arquitetura e Custo da LeNet"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:99d3198b-->
- **1. Cabeça de pooling médio global:** substituir `Flatten + 3 Dense` ($59{,}134$ parâmetros) por GAP ($16 \times 5 \times 5 \to 16$) + uma camada linear $16 \to 10$ ($170$ parâmetros) reduz o total de parâmetros da LeNet em $22.5\times$ ($61{,}706 \to 2{,}742$).

<!--en:16a674c6-->
- **2. Por que usar taxa de aprendizado menor com ReLU:** a ReLU tem inclinação unitária ($\sigma' = 1$ para $x>0$), removendo os quatro fatores $\sigma' \le \tfrac{1}{4}$, de modo que $\eta = 2.0$ diverge.

<!--en:de9914b4-->
::: {.slide title="Resumo e Principais Conclusões: MLP vs. LeNet"}

<!--en:c686688d-->
[Síntese da Seção e do Capítulo]{.kicker}

<!--en:f04be9cc-->
| Métrica / componente | MLP do Capítulo §{num:chap_perceptrons} ($784 \to 256 \to 10$) | LeNet clássica (configuração de 1998) | CNNs modernas (prévia do Capítulo §{num:chap_modern_cnn}) |

<!--en:57607b42-->
| **Parâmetros** | $203{,}530$ ($98.6\%$ na camada 1) | **$61{,}706$** ($4.2\%$ conv, $95.8\%$ densas) | Gargalos + cabeça de pooling médio global |

<!--en:9bb9d68b-->
| **Multiplicações-adições / imagem** | $\approx 203{,}000$ | **$416{,}520$** ($85.9\%$ nas camadas conv) | Dominadas pelas camadas convolucionais espaciais |

<!--en:ba7a8c1b-->
| **Ativação e taxa de aprendizado** | ReLU, $\eta = 0.1$ | Sigmoid ($\sigma' \le 1/4$), $\eta = 2.0$ | ReLU / GELU + BatchNorm / LayerNorm |

<!--en:408688a4-->
| **Redução de resolução e cabeça** | Nenhuma (achata a entrada no início) | AvgPool de $2 \times 2$ + cabeça densa de 3 camadas | Convolução com stride / MaxPool + pooling médio global |

<!--en:dd2223d0-->
| **Fashion-MNIST (ordenado)** | $\approx 87\%$ | **$\approx 88\text{--}90\%$** ($3.3\times$ menos parâmetros) | $> 92\%$ com estágios residuais mais profundos |

<!--en:10033a07-->
| **Fashion-MNIST (embaralhado)** | $\approx 87\%$ (invariante a permutações) | **$\approx 85\text{--}86\%$** (localidade destruída) | Cai acentuadamente sem grade espacial |
