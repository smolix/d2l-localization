<!--en:30d49f41-->
# ConvNeXt: Modernizando uma ResNet Passo a Passo

<!--en:c5cc31ab-->
Todas as arquiteturas deste capítulo até aqui foram convolucionais, e até 2020 as redes convolucionais lideravam todas as principais classificações em visão computacional. Então arquiteturas construídas em torno de *atenção*, sem uma única convolução espacial sobreposta, assumiram a liderança. O primeiro transformer de visão conseguiu isso no final de 2020 com a ajuda de um conjunto de pré-treinamento muito maior do que o ImageNet. Em 2021, o *Swin Transformer* :cite:`liu2021swin` não precisou dessa ajuda: treinado apenas no ImageNet, alcançou 81.3% de acurácia top-1, em comparação com 76.1% de uma ResNet-50 de porte semelhante. Teria sido a atenção em si a causa desse salto de cinco pontos — e, em caso afirmativo, estariam obsoletas as redes convolucionais?

<!--en:b3b4f1d4-->
Um breve esboço dos transformers de visão basta aqui (nós os desenvolvemos em detalhes no :numref:`chap_transformers`). Um *transformer de visão* :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` particiona uma imagem em uma grade de patches, incorpora cada patch como um vetor de características e processa a sequência por uma pilha de blocos idênticos. Cada bloco possui duas subcamadas: uma camada de *atenção* que permite a cada patch calcular uma média ponderada dependente dos dados dos demais patches, seguida por um MLP pontual aplicado de forma independente a cada vetor de patch. O Swin restaura a estrutura hierárquica das redes convolucionais calculando atenção dentro de janelas locais $7 \times 7$ e reduzindo a resolução entre os estágios.

<!--en:b3e0ff6f-->
Depois da :numref:`sec_training_recipes`, devemos desconfiar imediatamente de atribuir uma diferença de cinco pontos apenas à atenção. O Swin difere de uma ResNet de 2015 em pelo menos uma dúzia de aspectos além da atenção: treina com uma receita moderna de 300 épocas, fatia imagens com um estágio inicial em patches, distribui a profundidade de outra maneira entre os estágios e adota diferentes ativações e normalizações. Para separar esses fatores, :citet:`liu2022convnet` conduziram um experimento controlado emblemático: partindo de uma ResNet-50 padrão, introduziram modernizações inspiradas no Swin uma por vez, medindo a acurácia top-1 no ImageNet após cada alteração sem jamais adicionar atenção. A rede puramente convolucional resultante, *ConvNeXt*, alcança 82.0% — superando o Swin-T usando primitivas que já construímos neste capítulo: receitas modernas de treinamento (:numref:`sec_training_recipes`), convoluções em profundidade e gargalos invertidos (:numref:`sec_efficient_cnns`) e normalização de camada (:numref:`sec_batch_norm`). Como cada linha dessa ablação exige um treinamento completo no ImageNet, percorremos passo a passo o roteiro publicado pelos autores, implementamos a ConvNeXt do zero e, em seguida, conduzimos nosso próprio roteiro compacto de modernização em três passos no Fashion-MNIST a partir de uma ResNet-18 com contagem de parâmetros equiparada.

<!--en:2b70bd1e-->
## O Roteiro de Modernização

<!--en:9e563797-->
A :numref:`tab_convnext_roadmap` percorre a sequência exata de mudanças testadas por :citet:`liu2022convnet`. Cada linha acumula todas as modificações acima dela, mantendo a computação ancorada perto do orçamento do Swin-T de aproximadamente 4.5 bilhões de multiplicações-adições por imagem (reportadas como 4.5 GFLOPs no artigo).

<!--en:539829c1-->
:O roteiro de modernização da ConvNeXt :cite:`liu2022convnet`. Acurácia top-1 no ImageNet de uma ResNet-50 conforme as mudanças de projeto se acumulam; cada linha inclui todas as linhas acima dela, a custo aproximadamente constante. O Swin-T, um transformer de custo semelhante, alcança 81.3%.

<!--en:7514b4e5-->
| Mudança | O que significa | Top-1 |

<!--en:048500dc-->
| (ponto de partida) | ResNet-50 com sua receita de 2015 | 76.1% |

<!--en:ee1bdb96-->
| Receita moderna de treinamento | 300 épocas, AdamW, Mixup, suavização de rótulos, profundidade estocástica (:numref:`sec_training_recipes`) | 78.8% |

<!--en:f7c6bf8e-->
| Proporção dos estágios | Blocos por estágio $(3, 4, 6, 3) \to (3, 3, 9, 3)$ | 79.4% |

<!--en:a1c9b63f-->
| Estágio inicial patchify | Convolução $7 \times 7$ de stride 2 mais pooling $\to$ uma convolução $4 \times 4$ de stride 4 | 79.5% |

<!--en:ef74bc05-->
| Convoluções em profundidade | A convolução $3 \times 3$ passa a ser em profundidade; a largura sobe de 64 para 96 canais | 80.5% |

<!--en:89578dea-->
| Gargalo invertido | Expandir $4\times$ dentro do bloco em vez de comprimir | 80.6% |

<!--en:71f13a8d-->
| Kernels grandes | Convolução em profundidade movida para o início e ampliada para $7 \times 7$ | 80.6% |

<!--en:aae0b946-->
| ReLU $\to$ GELU | Uma ativação suave, como nos transformers | 80.6% |

<!--en:cd521e70-->
| Menos ativações | Uma ativação por bloco em vez de três | 81.3% |

<!--en:525058ea-->
| Menos normalizações | Uma normalização por bloco em vez de três | 81.4% |

<!--en:34d162d0-->
| BN $\to$ LN | Normalização de camada sobre os canais em cada posição | 81.5% |

<!--en:73b38d26-->
| Redução de resolução separada | Uma LN mais convolução $2 \times 2$ de stride 2 entre os estágios | 82.0% |

<!--en:45a10c81-->
De imediato, logo a primeira linha entrega o maior salto individual — sem tocar em uma única camada da rede. Ecoando a :numref:`sec_training_recipes`, atualizar apenas a receita de treinamento eleva uma ResNet-50 intocada em 2.7 pontos percentuais. Do ganho total de 5.9 pontos que separa a ResNet-50 de 2015 da ConvNeXt, 2.7 pontos vêm do treinamento e 3.2 da arquitetura (nessa ordem), confirmando que confrontar um transformer moderno com uma ResNet treinada pela receita de 2015 misturava receitas com arquiteturas.

<!--en:bba128fc-->
### Projeto Macro

<!--en:831bbb6a-->
As duas linhas seguintes remodelam a estrutura macro da rede. O Swin-T distribui seus blocos pelos quatro estágios na proporção $1{:}1{:}3{:}1$, concentrando a profundidade no estágio 3, em que os mapas de características são compactos e a computação é barata; mudar a distribuição $(3, 4, 6, 3)$ da ResNet-50 para $(3, 3, 9, 3)$ soma 0.6 ponto. Em seguida vem o estágio inicial. Enquanto a ResNet abre com uma convolução sobreposta $7 \times 7$ de stride 2 seguida por max-pooling para reduzir a resolução em quatro vezes, um transformer de visão recorta a imagem em patches disjuntos e projeta cada patch por uma camada linear compartilhada — o que é algebricamente idêntico a uma convolução não sobreposta $4 \times 4$ com stride 4 (:numref:`sec_padding`). Adotar esse estágio inicial *patchify* preserva a acurácia (79.5%) enquanto produz um vetor de token por patch $4 \times 4$, exatamente como em um transformer.

<!--en:e27dd1f8-->
### Convoluções em Profundidade e o Gargalo Invertido

<!--en:6a1aeed8-->
Um bloco de transformer fatora a computação de forma limpa em duas etapas: a atenção mistura informações *entre posições espaciais*, e o MLP mistura informações *entre canais* em cada posição. Como vimos na :numref:`sec_depthwise_separable`, uma rede convolucional pode realizar exatamente a mesma fatoração: uma convolução *em profundidade* mistura pelo espaço dentro de cada canal, e convoluções $1 \times 1$ misturam entre canais em cada pixel. Substituir a camada densa $3 \times 3$ no gargalo da ResNet por uma convolução em profundidade corta computação suficiente para alargar o estágio 1 de 64 para 96 canais (igualando o Swin-T), elevando a acurácia para 80.5%.

<!--en:cc700527-->
Uma vez que a convolução espacial passa a ser em profundidade em vez de densa, seu custo escala linearmente — e não quadraticamente — com a largura, eliminando o motivo para comprimir canais antes da filtragem. A ConvNeXt adota, portanto, o *gargalo invertido* da MobileNetV2 (:numref:`sec_efficient_cnns`), mantendo um fluxo residual estreito e expandindo $4\times$ dentro do bloco (a mesma geometria $1\times \to 4\times \to 1\times$ de um MLP de transformer), levando a acurácia a 80.6%.

<!--en:818d022d-->
Com a filtragem espacial agora leve, também fica fácil ampliar o tamanho do kernel. Primeiro, mover a convolução em profundidade para a frente do bloco a fim de atuar sobre $c$ canais em vez de $4c$ reduz a acurácia em 0.7 ponto (para 79.9% — a única queda em todo o roteiro); expandir seu kernel de $3 \times 3$ para $7 \times 7$ recupera imediatamente esse terreno. Um filtro $7 \times 7$ tem o mesmo campo receptivo de três camadas $3 \times 3$ empilhadas (:numref:`sec_padding`). Se ambos cobrem a mesma janela, por que um único kernel grande ajudaria? A pilha cobre sua janela de maneira desigual: muito mais caminhos ligam um pixel central à saída do que um pixel na borda, de modo que o campo receptivo *efetivo* de uma pilha é aproximadamente gaussiano e bem menor do que o nominal :cite:`Luo.Li.Urtasun.ea.2016`. Um único kernel $7 \times 7$ pode atribuir a qualquer posição da janela o peso que aprender, em uma única camada. Lá na VGG (:numref:`sec_vgg`), kernels densos $7 \times 7$ eram proibitivamente caros ($k^2 c_\textrm{i} c_\textrm{o}$); para um kernel em profundidade ($k^2 c$), passar de $3 \times 3$ para $7 \times 7$ apenas multiplica uma fração minúscula da computação do bloco por $49/9 \approx 5$. A acurácia satura justamente em $7 \times 7$, coincidindo com o tamanho exato da janela da atenção local do Swin.

<!--en:b33cc02e-->
### Projeto Micro

<!--en:98b3b5d6-->
O último grupo de alterações refina camadas individuais dentro do bloco. Trocar a ReLU pela *GELU* :cite:`Hendrycks.Gimpel.2016`, a ativação suave preferida nos transformers, deixa a acurácia inalterada isoladamente (80.6%). O que *realmente* faz diferença é enxugar o *número* de ativações e normalizações. Um gargalo clássico da ResNet coloca uma normalização e uma ativação após todas as três convoluções, ao passo que um bloco de transformer usa apenas uma única ativação dentro de seu MLP e menos normalizações. Remover duas das três GELUs, mantendo apenas a que fica entre as duas camadas $1 \times 1$, faz a acurácia saltar 0.7 ponto, o maior ganho de projeto micro da tabela. (Ainda não existe uma demonstração teórica precisa de por que remover duas não linearidades melhora a acurácia; convém enxergar isso como um achado empírico limpo.) Reduzir três normalizações para uma soma 0.1 ponto, e trocar essa única normalização de normalização em lote para *normalização de camada* por posição sobre os canais (:numref:`subsec_layer-normalization-in-bn`) soma mais 0.1 ponto (81.5%). A :numref:`fig_resnet_vs_convnext_block` compara o gargalo original da ResNet com o bloco ConvNeXt resultante (incluindo a escala de camada aprendível por canal $\boldsymbol{\gamma}$ descrita a seguir).

<!--en:bf78d4e3-->
![O bloco de gargalo da ResNet-50 e o bloco ConvNeXt no qual o roteiro o transforma. Três normalizações e três ativações tornam-se uma de cada; o gargalo comprimir-processar-expandir passa a ser um gargalo invertido iniciado por uma convolução em profundidade $7 \times 7$, e uma escala de camada aprendível por canal $\boldsymbol{\gamma}$ multiplica o ramo antes da adição.](../img/arch-resnet-vs-convnext-block.svg)

<!--en:42161037-->
Por fim, enquanto a ResNet reduz a resolução dentro do bloco inicial de cada estágio com uma convolução de stride 2, o Swin insere camadas dedicadas de fusão de patches entre os estágios. Adotar camadas separadas de redução de resolução (uma normalização de camada seguida por uma convolução $2 \times 2$ de stride 2 entre os estágios, além de normalizações após o estágio inicial e antes da cabeça linear para estabilizar o treinamento) completa o roteiro em 82.0%. A :numref:`fig_convnext` mostra a espinha dorsal ConvNeXt-T montada, empilhando $(3, 3, 9, 3)$ blocos de larguras $(96, 192, 384, 768)$ na organização clássica estágio inicial–corpo–cabeça (:numref:`sec_googlenet`).

<!--en:c73b5217-->
![ConvNeXt-T. Um estágio inicial patchify substitui convolução mais pooling; estágios de 3, 3, 9 e 3 blocos são unidos por camadas separadas de LN mais redução de resolução $2 \times 2$ com stride 2; não há pooling em nenhum ponto do corpo.](../img/arch-convnext.svg)

<!--en:fb705e5d-->
Com computação equiparada, a ConvNeXt-T supera o Swin-T sem uma única camada de atenção. A lição não é que convoluções sejam inerentemente superiores à atenção, mas sim que a diferença de acurácia observada em 2021 veio de receitas de treinamento e de boas práticas de projeto arquitetural, e não apenas da atenção — sob ajuste equiparado, ambos os paradigmas escalam de forma comparável.

<!--en:50c31334-->
## Implementação

<!--en:956d50c7-->
Como o roteiro de modernização removeu mais camadas do que adicionou, o bloco ConvNeXt é notavelmente limpo de implementar.

<!--en:87a6e561-->
### O Bloco ConvNeXt

<!--en:fa3d9c60-->
Cada bloco aplica uma convolução em profundidade $7 \times 7$, normalização de camada por posição, uma expansão $1 \times 1$ ($c \to 4c$), GELU e uma projeção $1 \times 1$ ($4c \to c$), somando em seguida a entrada residual. Dois estabilizadores de treinamento do artigo acompanham o bloco. A *escala de camada* :cite:`touvron2021cait` multiplica o ramo residual por um vetor aprendível por canal $\boldsymbol{\gamma}$ inicializado com $10^{-6}$ (distinto da escala da normalização em lote), garantindo que cada bloco comece quase como a identidade para que a otimização profunda inicie suavemente. Ela cumpre para um bloco com normalização de camada o mesmo papel que iniciar em zero a escala da última normalização em lote de um ramo residual cumpre em uma ResNet (:numref:`subsec_residual-blks`). A *profundidade estocástica* descarta aleatoriamente ramos residuais inteiros durante o treinamento via `d2l.drop_path` (:numref:`sec_training_recipes`).

<!--en:99c3d4f8-->
Como a normalização de camada opera sobre o vetor de canais em cada posição espacial, em um tensor com canais por último `(batch, height, width, channels)` ela é uma `LayerNorm` padrão sobre o eixo final, e as duas convoluções $1 \times 1$ são camadas lineares comuns sobre esse mesmo eixo. Seguindo :citet:`liu2022convnet`, inicializamos todos os pesos convolucionais e lineares a partir de $\mathcal{N}(0, 0.02^2)$ com vieses zero.

<!--en:10cd6d69-->
As imagens são armazenadas com canais primeiro, de modo que o bloco normaliza sobre `axis=1` e mantém suas convoluções $1 \times 1$ como convoluções.

<!--en:2a72720c-->
As imagens são armazenadas com canais primeiro, de modo que `LayerNorm2d` permuta os eixos para canais por último durante a normalização e depois desfaz a permutação, e o bloco faz o mesmo em torno de suas duas camadas lineares.

<!--en:2e5c3cbe-->
As imagens são armazenadas com canais por último, de modo que o bloco usa diretamente a normalização de camada e as camadas densas da biblioteca.

<!--en:9076b3b8-->
### A Rede Completa

<!--en:d3acc2b1-->
Assim como na VGG (:numref:`sec_vgg`), a arquitetura completa itera sobre uma tupla de especificações de estágio `(depth, channels)`, abrindo com o estágio inicial patchify mais normalização de camada e inserindo camadas dedicadas de redução de resolução entre os estágios, sem nenhum pooling espacial no corpo. As probabilidades de descarte da profundidade estocástica crescem linearmente de 0 no primeiro bloco até `drop_path_max` no último. Para o Fashion-MNIST adotamos o perfil compacto *ConvNeXt-atto*, com larguras $(40, 80, 160, 320)$ e profundidades de estágio $(2, 2, 6, 2)$, mantendo o terceiro estágio como o mais profundo exatamente como na ConvNeXt-T. Expor `norm` como argumento e `stem` como método torna trivial trocá-los em nossa ablação a seguir.

<!--en:7ac5c063-->
Em entradas de $64 \times 64$ do Fashion-MNIST, o estágio inicial patchify produz uma grade $16 \times 16$, e as três camadas de redução de resolução reduzem a grade para $8 \times 8$, $4 \times 4$ e $2 \times 2$ antes do pooling médio global. Vamos verificar a forma de saída e contar os parâmetros treináveis.

<!--en:2bad9a37-->
Nosso modelo ConvNeXt-atto contém exatamente 3 376 450 parâmetros — cerca de um terço dos 11.2 milhões da ResNet-18 (:numref:`sec_resnet`). Como qualquer largura ou tamanho de kernel mal configurado altera imediatamente esse número exato, conferir a contagem de parâmetros é uma verificação confiável para qualquer reimplementação.

<!--en:d5dc597f-->
## Um Pequeno Roteiro no Fashion-MNIST

<!--en:fb403840-->
Todas as escolhas da :numref:`tab_convnext_roadmap` foram validadas em 1.3 milhão de fotos de $224 \times 224$ do ImageNet. Essas mesmas decisões arquiteturais se transferem para pequenas peças de vestuário em escala de cinza de $64 \times 64$? Para descobrir, executamos nosso próprio roteiro cumulativo compacto: partindo de um controle com contagem de parâmetros equiparada, uma ResNet-18 estreitada da largura base 64 para 35 canais (3.35M de parâmetros), aplicamos as modificações da ConvNeXt em três passos cumulativos. Todos os modelos treinam por 20 épocas no Fashion-MNIST completo sob a receita moderna compacta da :numref:`sec_training_recipes` (AdamW com decaimento de pesos desacoplado, aquecimento linear de 10% mais decaimento cosseno, suavização de rótulos e Mixup; o :numref:`chap_optimization` aborda o AdamW em detalhes). Para isolar a arquitetura de forma limpa, fixamos em 0 a taxa de profundidade estocástica da ConvNeXt para que ambas as famílias compartilhem regularização idêntica.

<!--en:a3efe332-->
Empacotar o procedimento de treinamento como uma classe mixin `ModernRecipe` permite que todos os modelos do roteiro herdem exatamente o mesmo otimizador, escalonamento e passo de treinamento com mistura, mantendo a perda de validação como entropia cruzada simples.

<!--en:897adc24-->
Nosso baseline `CompactResNet18` empilha blocos `d2l.Residual` (:numref:`sec_resnet`) nas larguras 35, 70, 140 e 280 após o estágio inicial padrão $7 \times 7$ de stride 2 e max-pooling da ResNet.

<!--en:ae3af592-->
Agrupamos as mudanças do artigo em três passos limpos por região arquitetural: (1) substituir os blocos e estágios da ResNet pelos gargalos invertidos $7 \times 7$ da ConvNeXt, proporção de estágios $(2, 2, 6, 2)$, GELU e normalização únicas, escala de camada e redução de resolução separada, mantendo o estágio inicial da ResNet e a normalização em lote (cobrindo oito linhas da :numref:`tab_convnext_roadmap`); (2) trocar a normalização em lote pela normalização de camada; e (3) substituir o estágio inicial da ResNet pelo estágio inicial patchify $4 \times 4$ para chegar à ConvNeXt completa. (Embora o artigo original tenha trocado o estágio inicial mais cedo, a arquitetura final independe da ordem, ainda que as atribuições individuais por passo possam variar ligeiramente.) Sobrescrever `stem` em `ResNetStemConvNeXt` e alternar `norm` implementa os quatro modelos de forma limpa.

<!--en:a96fac67-->
Vamos treinar os quatro modelos em sequência e registrar suas contagens de parâmetros e acurácias finais de validação.

<!--en:bdb0ba0d-->
Iteramos agora por `results` para exibir a contagem de parâmetros e a acurácia de validação após 20 épocas em cada passo de `roadmap`.

<!--en:91750d9c-->
:Nosso roteiro no Fashion-MNIST ao lado do roteiro do artigo. A última coluna traz a acurácia de validação após 20 épocas da receita moderna em $64 \times 64$, arredondada conforme a estabilidade de execuções repetidas; a coluna do artigo soma os ganhos de top-1 no ImageNet das linhas da :numref:`tab_convnext_roadmap` cobertas por cada passo.

<!--en:dfbf7dc3-->
| Passo | Linhas do artigo | Ganho no ImageNet | Parâmetros | Acurácia de validação |

<!--en:569dbb99-->
| ResNet-18 compacta | (ResNet-50 com a receita moderna) | | 3.35M | ≈ 94% |

<!--en:da372328-->
| Blocos e estágios ConvNeXt, BN | Da proporção dos estágios a menos normalizações, redução separada | +3.0 | 3.38M | ≈ 94% |

<!--en:bb2785fb-->
| BN $\to$ LN | BN $\to$ LN | +0.1 | 3.38M | ≈ 94% |

<!--en:7b866602-->
| Estágio inicial patchify (nossa ConvNeXt) | Estágio inicial patchify | +0.1 | 3.38M | ≈ 92% |

<!--en:df64c61a-->
Os resultados na :numref:`tab_convnext_local` apontam com precisão o que se transfere ao Fashion-MNIST de $64 \times 64$ e o que não se transfere. Mantendo o estágio inicial sobreposto da ResNet, os blocos modernizados da ConvNeXt, a proporção de estágios e a normalização de camada empatam com nosso modelo `CompactResNet18` de parâmetros equiparados (~94%, com ~43–46M de multiplicações-adições por imagem). Toda a queda de ~2 pontos para ~92% vem do único passo que fora neutro no ImageNet de $224 \times 224$: o estágio inicial patchify não sobreposto $4 \times 4$ de stride 4, que salta diretamente para uma grade grosseira de $16 \times 16$ em uma única projeção linear. Escolhas arquiteturais ajustadas na resolução do ImageNet não se transferem cegamente para domínios de baixa resolução, e uma ablação cumulativa identifica de imediato qual componente adaptar.

<!--en:89c23ea2-->
## Limites e Problemas em Aberto

<!--en:445b387f-->
Embora a ConvNeXt tenha mostrado que redes puramente convolucionais igualam Transformers de Visão hierárquicos em classificação supervisionada sob receitas equiparadas, duas fronteiras ativas permanecem:

<!--en:da5732b3-->
1. **Pré-treinamento autossupervisionado mascarado:** descartar patches aleatórios da imagem, como nos autoencoders mascarados :cite:`he2022masked`, é natural para uma sequência de tokens de patches, ao passo que convoluções deslizantes densas vazam informação através das regiões mascaradas. A *ConvNeXt V2* :cite:`woo2023convnextv2` preenche essa lacuna com convoluções esparsas e Global Response Normalization (Exercício :exref:`ex_convnext-global-response-normalization`).

<!--en:dacf6f37-->
2. **Contexto global:** mesmo um filtro em profundidade $7 \times 7$ é local, deixando em aberto como kernels em profundidade ultragrandes :cite:`ding2022replknet`, convoluções deformáveis e pilhas híbridas de convolução e atenção se comparam na fronteira de escala.

<!--en:30ac03ff-->
## Resumo

<!--en:1ca2bb4d-->
Partindo de uma ResNet-50 padrão, a ConvNeXt aplicou atualizações inspiradas no Swin uma por vez: uma receita moderna de 300 épocas (+2.7 pontos), proporção de estágios $1{:}1{:}3{:}1$, estágio inicial patchify $4 \times 4$ de stride 4, convolução em profundidade $7 \times 7$ liderando um gargalo invertido $4\times$, uma única GELU e uma única LayerNorm por bloco, escala de camada e camadas separadas de redução de resolução $2 \times 2$ com stride 2. Juntas, essas mudanças alcançam 82.0% no ImageNet sem atenção. No Fashion-MNIST de $64 \times 64$, o corpo e a LayerNorm da ConvNeXt igualam uma ResNet-18 de parâmetros equiparados (~94%), enquanto o estágio inicial patchify grosseiro $4 \times 4$ custa ~2 pontos.

<!--en:2294243a-->
## Exercícios

<!--en:c936467e-->
1. **Aritmética do deslocamento da convolução em profundidade e da ampliação do kernel.** Na :numref:`tab_convnext_roadmap`, logo antes da linha “Kernels grandes”, cada bloco expande $c \to 4c$ com uma convolução $1 \times 1$, filtra os $4c$ canais com uma convolução em profundidade $3 \times 3$ e projeta $4c \to c$ com uma segunda convolução $1 \times 1$. O passo “Kernels grandes” primeiro move a convolução em profundidade para a *frente* do bloco (onde atua sobre $c$ canais em vez de $4c$) e depois amplia seu kernel para $7 \times 7$.
    1. Conte as multiplicações-adições por pixel espacial da camada em profundidade antes da mudança ($3 \times 3$ sobre $4c$), após a mudança ($3 \times 3$ sobre $c$) e após ampliar para $7 \times 7$ sobre $c$. Compare a variação líquida com o que teria custado ampliar para $7 \times 7$ *no mesmo lugar* sobre $4c$ canais.
    1. Que fração das multiplicações-adições por pixel do `ConvNeXtBlock` completo ($49c + 8c^2$) cabe à convolução em profundidade $7 \times 7$ em $c = 96$ e em $c = 384$?

<!--en:c3ea99ca-->
1. **Onde residem os parâmetros na ConvNeXt.**
    1. Para o modelo `ConvNeXt` desta seção ($3{,}376{,}450$ parâmetros), calcule a fração exata de parâmetros em (i) convoluções em profundidade $7 \times 7$, (ii) camadas de expansão e projeção $1 \times 1$, (iii) vetores de normalização e de escala de camada dentro dos blocos, (iv) camadas de redução de resolução e (v) estágio inicial e cabeça.
    1. Expresse a contagem de parâmetros de um `ConvNeXtBlock` e de um bloco `Residual` de duas camadas (:numref:`sec_resnet`, sem atalho $1 \times 1$) como funções da largura $c$. Por qual fator assintótico `ConvNeXtBlock` é mais eficiente em parâmetros para $c$ grande, e qual escolha de projeto explica esse fator?

<!--en:d1bd7ee0-->
1. [code] **Escala de camada versus profundidade estocástica.** Sob a receita do roteiro da :numref:`tab_convnext_local`, treine `ConvNeXt` com inicialização da escala de camada $\gamma_0 = 10^{-6}$ (padrão), com $\gamma_0 = 1$ e com a escala de camada totalmente removida, e compare suas curvas de treinamento. Tanto a escala de camada em $10^{-6}$ quanto a profundidade estocástica (:numref:`sec_training_recipes`) tornam uma rede profunda efetivamente mais rasa no início do treinamento: contraste como funciona cada mecanismo, em que momento do treinamento ele atua e se altera a rede no momento da avaliação.

<!--en:cbfe078b-->
1. [code] **Global Response Normalization (ConvNeXt V2).** A ConvNeXt V2 :cite:`woo2023convnextv2` remove a escala de camada e insere a Global Response Normalization (GRN) logo após a GELU dentro de cada bloco. Para um mapa de características $\mathbf{X}$ com $C$ canais, seja $g_c = \|\mathbf{X}_c\|_2$ a norma espacial $\ell_2$ do canal $c$ e $\bar{g} = \frac{1}{C}\sum_{c=1}^C g_c$. A GRN reescalona cada canal por sua resposta relativa com uma transformação afim aprendível e um termo residual:
   $$\mathrm{GRN}(\mathbf{X})_c = \gamma_c \frac{g_c}{\bar{g} + \epsilon} \mathbf{X}_c + \beta_c + \mathbf{X}_c,$$
   em que $\epsilon = 10^{-6}$ e $\boldsymbol{\gamma}, \boldsymbol{\beta}$ são inicializados com zero para que a GRN comece como a identidade. Implemente a GRN em poucas linhas de código, insira-a em `ConvNeXtBlock` no lugar da escala de camada e compare a acurácia de validação sob a receita do roteiro da :numref:`tab_convnext_local`.
   :exlabel:`ex_convnext-global-response-normalization`

<!--en:efc082d2-->
1. [code] **Varredura do tamanho do kernel em profundidade.** ● Sob a receita da :numref:`tab_convnext_local`, treine `ConvNeXt` com kernels em profundidade de $3 \times 3$, $7 \times 7$ e $11 \times 11$ (preenchimento 1, 3 e 5) e compare contagens de parâmetros, multiplicações-adições, tempo real por época e acurácia de validação. Por que o tempo real por época cresce muito mais rápido de $7 \times 7$ para $11 \times 11$ do que sugeriria a contagem total de multiplicações-adições?

<!--en:f083bf2d-->
1. [code] **Ablação 2×2 entre arquitetura e receita.** ● A primeira e a última linhas da :numref:`tab_convnext_local` comparam `CompactResNet18` e `ModernConvNeXt` sob a receita moderna com AdamW/Mixup/suavização. Complete o quadrado de ablação $2 \times 2$ treinando ambas as arquiteturas sob a Receita A da :numref:`sec_training_recipes` (SGD com momento, decaimento em degraus, sem Mixup nem suavização de rótulos, reajustando a taxa de aprendizado de pico). A receita moderna de treinamento impulsiona ambas as arquiteturas na mesma medida?

<!--en:edb361f4-->
[Discussões](https://d2l.discourse.group/t/36762)

<!--en:839b6fcc-->
ConvNeXt: Modernizando uma ResNet Passo a Passo<br>**ablação controlada vs. Swin-T · conv em profundidade $7\times 7$ + gargalo invertido $4\times$ · GELU/LayerNorm únicas · armadilha do patchify**

<!--en:a413214a-->
::: {.slide title="A Autoatenção Tornou Obsoletas as Redes Convolucionais em 2021?"}

<!--en:b8129b07-->
[Motivação e o Desafio do Swin-T]{.kicker}

<!--en:745bfbf6-->
- **O desafio do Swin-T em 2021:** o Swin-T ($4.5\textrm{G}$ de MACs) atingiu **$81.3\%$** de top-1 no ImageNet contra **$76.1\%$** da ResNet-50 de 2015.

<!--en:aa02b7da-->
- **Variáveis confundidas:** o Swin-T também mudou a receita de 300 épocas com AdamW, a proporção dos estágios, o estágio inicial, a geometria do gargalo e o normalizador.

<!--en:b0d0a715-->
- **ConvNeXt (Liu et al., 2022):** modernizar a ResNet-50 passo a passo alcança **$82.0\%$** com *zero camadas de atenção*.

<!--en:18e6e279-->
::: {.slide title="O Roteiro de Modernização em Onze Passos da ConvNeXt"}

<!--en:df528262-->
[Ablação Cumulativa no ImageNet]{.kicker}

<!--en:b2d2e4e6-->
- **Passo 1 — receita moderna de 300 ép. (+2.7%):** eleva a ResNet-50 intocada de $76.1\% \to 78.8\%$ (46% do ganho total).

<!--en:a72818cf-->
- **Passos 2–6 — macro e gargalo invertido $7 \times 7$ (+1.8%):** estágios $(3,3,9,3)$, estágio inicial patchify $4 \times 4_{s4}$, conv em profundidade $7 \times 7$ na frente do gargalo invertido $4\times$ ($80.6\%$).

<!--en:ce2447a8-->
- **Passos 7–11 — refinamento micro (+1.4%):** 1 GELU, 1 LayerNorm, escala de camada e redutores de resolução separados $2 \times 2_{s2}$ (**$82.0\%$**).

<!--en:70abae3c-->
::: {.slide title="Projeto Macro: Receita, Estágios 1:1:3:1 e Estágio Inicial Patchify"}

<!--en:971aa8b6-->
[Passos 1–3: Estrutura Macro]{.kicker}

<!--en:8e16de5b-->
- **Proporção dos estágios $(3,4,6,3) \to (3,3,9,3)$ (+0.6%):** concentra 50% dos blocos no estágio 3 (resolução $14 \times 14$).

<!--en:5433ef7d-->
- **Estágio inicial patchify (+0.1% em $224^2$):** substitui $7 \times 7_{s2}$ sobreposta + MaxPool por uma conv não sobreposta $4 \times 4$ de stride 4 (idêntica ao embedding de patches do ViT, embora grosseira demais para miniaturas de $64 \times 64$).

<!--en:0c3eb298-->
::: {.slide title="Geometria do Bloco: Em Profundidade + 1×1 Espelha Transformers"}

<!--en:c3eba31e-->
[Passos 4–6: Fatoração e Kernels 7×7]{.kicker}

<!--en:90679531-->
- **Mover a conv em profundidade para a frente:** colocar $\textrm{DWConv}_{7\times 7}$ *antes* da expansão $c \to 4c$ filtra $c$ canais em vez de $4c$ ($49c$ vs. $196c$ MACs/pixel).

<!--en:629e58bd-->
- **Kernel espacial grande por $<6\%$ dos MACs do bloco:** a computação total do bloco é $49c + 8c^2$ por pixel; em $c=96$, o filtro espacial $7 \times 7$ representa apenas **$6.0\%$** dos MACs do bloco ($1.6\%$ em $c=384$).

<!--en:6d4d09ac-->
::: {.slide title="Projeto Micro: Por Que Menos Ativações e Normalizações Vencem"}

<!--en:c52f312f-->
[Passos 7–11: Higiene do Bloco]{.kicker}

<!--en:7f3fd738-->
Comparar um gargalo da ResNet-50 com o bloco ConvNeXt resultante destaca como eliminar ativações e normalizações redundantes elevou a acurácia em $+1.4$ ponto:

<!--en:92a62e2a-->
- **Uma GELU por bloco ($+0.7\%$):** a ResNet clássica coloca ReLU após cada conv (3 por bloco). Manter apenas uma *única* GELU entre as duas camadas $1\times 1$ (exatamente como em um MLP de Transformer) produz o maior salto de projeto micro do roteiro.

<!--en:7b1301e4-->
- **Uma LayerNorm por bloco ($+0.2\%$):** mantém uma única `LayerNorm` de canais por pixel logo após a conv em profundidade $7\times 7$.

<!--en:2901ed94-->
- **Escala de camada $\boldsymbol{\gamma} \in \mathbb{R}^c$ (inic. $10^{-6}$):** multiplica o ramo residual antes da adição para que blocos profundos comecem próximos da identidade.

<!--en:8de6e316-->
::: {.slide title="Camadas Separadas de Redução de Resolução e a ConvNeXt-T Completa"}

<!--en:ca6f2a60-->
[Topologia Completa da Espinha Dorsal]{.kicker}

<!--en:c2f554c2-->
Enquanto a ResNet reduz a resolução *dentro* do primeiro bloco residual de cada estágio via uma conv de stride 2, a ConvNeXt posiciona camadas dedicadas de fusão de patches $\textrm{LayerNorm} + 2\times 2\text{ stride-2 conv}$ *entre* os estágios ($+0.5\%$):

<!--en:92f8dd11-->
- **Zero pooling no corpo:** a redução de resolução é feita inteiramente por convoluções não sobrepostas de stride 4 (estágio inicial $4\times 4$) e de stride 2 ($2\times 2$ entre estágios).

<!--en:07569a9f-->
- **Normalizações estabilizadoras:** adicionar `LayerNorm` antes de cada conv $2\times 2$ de stride 2, após o estágio inicial e após o pooling médio global evita picos de escala nas ativações quando tokens espaciais são fundidos.

<!--en:aef0235d-->
- **Resultado final no ImageNet:** **82.0%** (82.1% com EMA ajustada), superando os 81.3% do Swin-T com os mesmos FLOPs e maior vazão.

<!--en:9525227f-->
::: {.slide title="Implementando o Bloco ConvNeXt"}

<!--en:a4fbb6b9-->
[Implementação em Código]{.kicker}

<!--en:79705590-->
::: {.slide title="Montando a Classe ConvNeXt Completa"}

<!--en:7fd9e4ea-->
[Implementação da Espinha Dorsal]{.kicker}

<!--en:cdf6505c-->
`ConvNeXt` reduz a resolução entre os estágios e eleva linearmente a taxa de descarte de caminho ao longo dos blocos:

<!--en:979e2f41-->
::: {.slide title="Verificando as Formas e a Contagem de Parâmetros da ConvNeXt-Atto"}

<!--en:bfee07a2-->
[Verificação de Consistência: 3 376 450 Parâmetros]{.kicker}

<!--en:48f0018e-->
- **Pirâmide Atto compacta:** profundidades $(2, 2, 6, 2)$ e larguras $(40, 80, 160, 320)$ somam $3.38\textrm{M}$ de parâmetros ($1/3$ da ResNet-18).

<!--en:cfd6719c-->
::: {.slide title="A Classe Mixin Compartilhada ModernRecipe para Ablação Justa"}

<!--en:d4c97741-->
[Protocolo Controlado de Treinamento]{.kicker}

<!--en:442240ba-->
`ModernRecipe` fixa o otimizador e a regularização em todos os passos do roteiro:

<!--en:52dc538f-->
::: {.slide title="Ablação Controlada em Três Passos no Fashion-MNIST 64×64"}

<!--en:5b3f4289-->
[Roteiro Local de Modernização]{.kicker}

<!--en:526101a8-->
Com `ModernRecipe` fixada, três passos transformam uma `CompactResNet18` de parâmetros equiparados em `ConvNeXt`:

<!--en:7baaece1-->
::: {.slide title="Quando Escolhas do ImageNet Prejudicam Tarefas com Imagens Pequenas"}

<!--en:793b88f8-->
[Resultados da Ablação e Armadilha de Resolução]{.kicker}

<!--en:958965a4-->
- **Corpo + LN empatam em $\approx 94.0\%$:** igualam `CompactResNet18` quando se mantém o estágio inicial sobreposto.

<!--en:b531a4ca-->
- **Armadilha do patchify ($\approx -2$ pontos):** o estágio inicial não sobreposto $4 \times 4_{s4}$ é grosseiro demais em miniaturas de $64 \times 64$.

<!--en:32e76c34-->
::: {.slide title="Fronteiras: Pré-Treinamento Mascarado e Global Response Norm"}

<!--en:638a8d0c-->
[ConvNeXt V2 e Questões em Aberto]{.kicker}

<!--en:b8c74fb7-->
- **Pré-treinamento MAE esparso:** convoluções esparsas em subvariedade evitam o vazamento de zeros sobre regiões mascaradas.

<!--en:79e05660-->
- **Global Response Norm (GRN):** normaliza as normas L2 dos canais $g_c = \|\mathbf{X}_c\|_2$ pela média da camada $\bar{g}$ para evitar canais mortos ou colapsados.

<!--en:a17b64a1-->
::: {.slide title="Teste de Conceitos: FLOPs do Bloco, Parâmetros e Escala de Camada"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:fef1ccdc-->
- **1. Divisão de MACs do bloco ($c=96$):** a conv em profundidade $7 \times 7$ custa $49c = 4{,}704$ MACs/px (**apenas 6.0%**) contra $8c^2 = 73{,}728$ das duas camadas $1 \times 1$.

<!--en:28079747-->
- **2. Por que mover a conv em profundidade para a frente:** filtrar $c$ canais em vez de $4c$ economiza $4\times$ ($49c$ vs. $196c$).

<!--en:ec52d9fe-->
- **3. LayerScale vs. DropPath:** a LayerScale ($\gamma_0 = 10^{-6}$) é um multiplicador determinístico mantido na avaliação; o DropPath é um portão aleatório desligado ($b \equiv 1$) na avaliação.

<!--en:b818de07-->
::: {.slide title="Resumo: Principais Conclusões sobre a ConvNeXt"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:aca28f12-->
| Dimensão de projeto | ResNet-50 clássica (2015) | ConvNeXt-T modernizada (2022) | Impacto no ImageNet e princípio |

<!--en:fa318c3e-->
| **Receita de treinamento** | 90 ép., SGD + decaimento em degraus, recortes/espelhamentos | 300 ép., AdamW, Mixup/CutMix, suavização, EMA | **$+2.7\%$** ($76.1\% \to 78.8\%$); explica quase metade da diferença para o ViT |

<!--en:c3a556f1-->
| **Proporção de estágios e estágio inicial** | Estágios $(3, 4, 6, 3)$; $7\times 7_{s2}$ + max-pooling | Estágios $(3, 3, 9, 3)$; conv patchify $4\times 4_{s4}$ | **$+0.7\%$** no ImageNet $224^2$ (mas $4\times 4_{s4}$ perde $\approx 2\%$ em miniaturas $64^2$) |

<!--en:7cb7faf6-->
| **Mistura espacial vs. de canais** | $3\times 3$ densa em gargalo comprimido $4\times$ | Conv em profundidade frontal $7\times 7$ + gargalo invertido $4\times$ | **$+1.1\%$**; custo $49c$ é $\approx 6\%$ dos $49c + 8c^2$ MACs do bloco em $c=96$ |

<!--en:d29f0747-->
| **Ativações e normalizações** | 3 ReLUs e 3 BatchNorms por bloco | **1 GELU** e **1 LayerNorm por pixel** por bloco | **$+0.9\%$**; remover 2 não linearidades por bloco rende sozinho $+0.7\%$ |

<!--en:9cdffe32-->
| **Redução de resolução e escala** | Conv de stride 2 no bloco 1 do estágio | $\textrm{LN} + 2\times 2_{s2}$ separada; escala de camada $\boldsymbol{\gamma}=10^{-6}$ | **$+0.5\%$** (alcançando **$82.0\%$** vs. $81.3\%$ do Swin-T sem atenção) |
