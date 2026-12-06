<!--en:dd7e5485-->
# Espaços de Projeto de Redes Convolucionais

<!--en:85727b90-->
A maioria das redes que construímos neste capítulo foi projetada à mão, fixando um pequeno conjunto de hiperparâmetros estruturais em cada estágio: quantos blocos empilhar, quantos canais cada estágio emite e qual topologia de bloco utilizar. De onde vêm esses números, e existem princípios gerais que os governam? Olhar retrospectivamente para nossos modelos oferece surpreendentemente pouca orientação: a ResNet-18 usa $(2, 2, 2, 2)$ blocos por estágio, a ResNet-50 usa $(3, 4, 6, 3)$ e a ConvNeXt-T usa $(3, 3, 9, 3)$ — emprestados do Swin e validados uma única vez. Pior ainda, esses parâmetros interagem fortemente: sob um orçamento fixo de computação, tornar um estágio mais profundo obriga-o a ser mais estreito, e convoluções em grupo liberam computação para canais mais largos. Uma busca exaustiva está fora de cogitação: com quatro números por estágio ao longo de quatro estágios, mesmo duas escolhas por número geram $2^{16} = 65{,}536$ redes distintas, cada qual exigindo sua própria execução de treinamento. E, mesmo que a força bruta descobrisse uma rede vencedora, uma única estimativa pontual não revela *quais* escolhas de projeto importaram nem como adaptá-las a um novo orçamento computacional ou bloco construtivo.

<!--en:b7db15b5-->
A *busca de arquiteturas neurais* (NAS) :cite:`zoph2016neural,liu2018darts`, que originou a EfficientNet (:numref:`sec_efficient_cnns`), automatiza a seleção de um único modelo, mas, assim como a engenharia manual, retorna uma solução pontual em vez de regras científicas reutilizáveis. :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` seguiram um caminho fundamentalmente diferente: comparar *espaços de projeto* inteiros — isto é, populações de redes geradas por um modelo compartilhado e um pequeno conjunto de restrições. Ao amostrar redes de um espaço de projeto, treiná-las brevemente e verificar se uma restrição proposta melhora a *distribuição de erros* da população inteira, eles destilaram regras simples e generalizáveis de projeto que definem a família *RegNet*. Abaixo implementamos seu modelo AnyNet, percorremos sua evidência populacional no ImageNet (500 modelos por espaço), testamos nós mesmos sua regra mais forte em duas pequenas populações no Fashion-MNIST e treinamos uma RegNet compacta em confronto direto com a ResNet-18.

<!--en:651c2162-->
## O Espaço de Projeto AnyNet

<!--en:674b68e4-->
Ao longo deste capítulo, as redes convolucionais modernas convergiram para o modelo em três partes estágio inicial–corpo–cabeça introduzido na :numref:`sec_googlenet`. O *estágio inicial* processa pixels brutos com uma ou poucas convoluções e geralmente reduz a resolução de imediato; o *corpo* realiza o grosso da computação por meio de uma sequência de *estágios*, cada um repetindo um *bloco* uniforme em resolução fixa enquanto divide pela metade as dimensões espaciais e alarga os canais em cada fronteira de estágio; e a *cabeça* mapeia o tensor final de características nos logits de classe via pooling médio global e uma camada linear. Os quatro estágios da ResNet emitem características em $1/4$, $1/8$, $1/16$ e $1/32$ da resolução de entrada — uma pirâmide multiescala que perdurou até a ConvNeXt em grande parte porque detectores de objetos e cabeças de segmentação subsequentes aproveitam simultaneamente as quatro escalas (:numref:`sec_multiscale-object-detection`).

<!--en:15d398df-->
### Parâmetros de Estágio de Redes Projetadas à Mão

<!--en:2705380d-->
A :numref:`tab_hand_designed_stages` compara lado a lado quatro arquiteturas históricas deste capítulo. Observe que, embora as larguras de canais dobrem de forma limpa de estágio para estágio em todas as linhas, as profundidades dos estágios não seguem nenhuma regra óbvia.

<!--en:de7f42b3-->
:Profundidades e larguras dos estágios de quatro redes projetadas à mão (versões para o ImageNet).

<!--en:f6b660ee-->
| Rede | Blocos por estágio | Canais de saída por estágio | Bloco |

<!--en:b851f020-->
| ResNet-18 (:numref:`sec_resnet`) | 2, 2, 2, 2 | 64, 128, 256, 512 | Duas convoluções $3 \times 3$ |

<!--en:17d80dc6-->
| ResNet-50 :cite:`He.Zhang.Ren.ea.2016` | 3, 4, 6, 3 | 256, 512, 1024, 2048 | Gargalo $1 \times 1$, $3 \times 3$, $1 \times 1$ |

<!--en:2c183258-->
| ResNeXt-50 (:numref:`subsec_resnext`) | 3, 4, 6, 3 | 256, 512, 1024, 2048 | Gargalo com 32 grupos |

<!--en:d4ff45dc-->
| ConvNeXt-T (:numref:`sec_convnext`) | 3, 3, 9, 3 | 96, 192, 384, 768 | $7 \times 7$ em profundidade, gargalo invertido |

<!--en:147fcec6-->
O espaço de projeto *AnyNet* de :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` fixa esse modelo macro deixando livres os hiperparâmetros dos estágios (:numref:`fig_anynet_full`). Seu estágio inicial é uma única convolução $3 \times 3$ de stride 2 que emite $c_0 = 32$ canais, seguida por normalização em lote e ReLU (lendo imagens RGB no ImageNet e um único canal em escala de cinza no Fashion-MNIST). Seu corpo compreende quatro estágios, em que o estágio $i$ empilha $d_i$ blocos ResNeXt (:numref:`fig_resnext_block`): uma convolução $1 \times 1$ projeta $c_i$ canais em $c_i / b_i$, uma convolução em grupo $3 \times 3$ processa grupos de $g_i$ canais e uma segunda convolução $1 \times 1$ restaura $c_i$ canais, com normalização em lote após cada convolução e um atalho residual. (Observe a notação do artigo: $b_i$ é a *razão de gargalo*, de modo que a largura do gargalo denotada por $b$ na :numref:`subsec_resnext` vale $c_i / b_i$ aqui.) O primeiro bloco de cada estágio reduz pela metade a resolução espacial com stride 2 e projeta o atalho por meio de uma convolução $1 \times 1$ de stride 2. Pooling médio global e um classificador linear formam a cabeça.

<!--en:de87ac6d-->
![O espaço de projeto AnyNet: um estágio inicial, um corpo de quatro estágios e uma cabeça. O estágio $\mathit{i}$ repete um bloco ResNeXt $\mathit{d_i}$ vezes; o primeiro bloco de cada estágio reduz a resolução pela metade. As anotações indicam o número de canais e a resolução após cada parte para uma entrada $\mathit{r} \times \mathit{r}$; a cabeça emite $\mathit{n}$ pontuações de classe. As escolhas livres por estágio são a profundidade $\mathit{d_i}$, a largura $\mathit{c_i}$, a largura de grupo $\mathit{g_i}$ e a razão de gargalo $\mathit{b_i}$.](../img/arch-anynet.svg)

<!--en:543f804e-->
Cada estágio expõe, portanto, quatro graus de liberdade: profundidade $d_i$, largura de saída $c_i$, razão de gargalo $b_i \geq 1$ e *largura de grupo* $g_i$ (o número de canais por grupo; não confunda isso com a *contagem de grupos* $g$ na :numref:`subsec_resnext`, que continua sendo o significado do argumento `groups` em `d2l.ResNeXtBlock`). Ao longo de quatro estágios, esses 16 números livres (amostrando profundidades até 16, larguras até 1024 em passos de 8, razões de gargalo em $\{1, 2, 4\}$ e larguras de grupo em potências de dois até 32) abrangem cerca de $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 2 \times 10^{18}$ arquiteturas candidatas: impossíveis de enumerar, mas triviais de amostrar aleatoriamente. Em entradas de $224 \times 224$ do ImageNet, o estágio inicial e os quatro estágios realizam cinco reduções espaciais pela metade, terminando em $224 / 2^5 = 7 \times 7$.

<!--en:8c3a694a-->
### Implementando a AnyNet

<!--en:257d0a51-->
Para explorar esse espaço em código, construímos um construtor geral `AnyNet` guiado por tuplas de estágio, começando por seu estágio inicial de três camadas.

<!--en:0bd64da6-->
Cada estágio empilha `depth` instâncias de `d2l.ResNeXtBlock` (:numref:`subsec_resnext`) parametrizadas pela largura de saída $c_i$, pelo número de grupos e por `bot_mul` $= 1/b_i$ (de modo que a largura de grupo é igual a $(c_i/b_i)/\text{groups}$), com stride 2 aplicado apenas ao bloco de abertura.

<!--en:f1c5f25e-->
Montar o estágio inicial, um estágio para cada item `(depth, num_channels, groups, bot_mul)` em `arch` e a cabeça com pooling global completa `AnyNet`. Assim como na :numref:`sec_resnet`, todos os pesos convolucionais e lineares usam inicialização de He (:numref:`subsec_he_init`), e as convoluções omitem vieses antes da normalização em lote.

<!--en:8b298540-->
Como todo modelo amostrado em um espaço de projeto deve ser avaliado sob exatamente o mesmo protocolo de treinamento, acoplamos o otimizador diretamente a `AnyNet` — reproduzindo o protocolo usado por :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` (e pela Receita A na :numref:`sec_training_recipes`): SGD com momento 0.9 (:numref:`sec_efficient_cnns`, :numref:`chap_optimization`), decaimento de pesos acoplado (:numref:`sec_weight_decay`) e nosso escalonamento `d2l.cosine_warmup` usado em todo o capítulo (:numref:`sec_alexnet`, aquecendo ao longo dos primeiros 10% de `num_steps` até `lr` e decaindo por meio-cosseno até zero). Enquanto o artigo define o decaimento de pesos como $5 \times 10^{-5}$ para 100 épocas no ImageNet, em nossas execuções mais curtas no Fashion-MNIST usamos $10^{-3}$, valor que apresentou melhor ajuste para `RegNetX32` (:numref:`subsec_regnet`) e desempenho igualmente bom para `ResNet18`.

<!--en:6d5b44d4-->
O argumento `weight_decay` de um otimizador do Keras encolhe os pesos diretamente, fora do buffer de momento. `CoupledSGD`, como na :numref:`sec_training_recipes`, adiciona o decaimento ao gradiente.

<!--en:b1969d0f-->
## Comparando Espaços de Projeto

<!--en:14c71ec1-->
Como podemos comparar dois espaços de projeto gigantescos sem jamais encontrar a melhor arquitetura individual em nenhum deles? :citet:`radosavovic2019network` apoiam-se em quatro hipóteses de trabalho para que uma amostra de tamanho modesto de modelos treinados brevemente represente fielmente um espaço inteiro:

<!--en:be3dded9-->
1. **Bons princípios são abundantes.** Muitas redes que satisfazem regras sólidas de projeto têm bom desempenho (há muitas boas agulhas no palheiro), de modo que otimizar uma *distribuição* sobre arquiteturas faz sentido.

<!--en:a3a3da84-->
1. **O ranqueamento em execuções curtas se transfere.** A acurácia de validação após um treinamento curto correlaciona-se bem com a acurácia final convergida (viabilizando execuções de 10 épocas no ImageNet no artigo e execuções de 1 época no Fashion-MNIST a seguir).

<!--en:d4635cf1-->
1. **Achados em pequena escala extrapolam.** Regras descobertas com baixos orçamentos de computação continuam válidas quando ampliadas para modelos grandes (o que é verificado em larga escala ao final).

<!--en:fe4e9df4-->
1. **Os fatores de projeto são aproximadamente desacoplados.** Restrições estruturais individuais podem ser avaliadas sequencialmente sem interações ocultas severas.

<!--en:545673bb-->
Nenhuma dessas quatro hipóteses é garantida a priori (a segunda e a terceira são especialmente fortes), e os exercícios ao final as testam diretamente em pequena escala.

<!--en:76c030ba-->
Aceitando essas hipóteses, sorteamos $n$ redes aleatórias de um espaço, treinamos cada uma brevemente e registramos seus erros de validação $e_1, \ldots, e_n$. A *função de distribuição acumulada empírica* (CDF) fornece, em cada limiar de erro $e$, a fração de modelos amostrados que atingem erro no máximo igual a $e$:

<!--en:ddfa313d-->
Quanto mais alto e mais à esquerda sobe uma curva CDF, mais rico o espaço é em redes acuradas. Quando a CDF de um espaço fica uniformemente acima da de outro, um modelo sorteado aleatoriamente do primeiro espaço supera qualquer limiar de erro com maior probabilidade — mesmo que o melhor modelo isolado em ambos os espaços coincida.

<!--en:1d6667d3-->
Sob essa ótica, :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` amostraram 500 redes por espaço com ~400 milhões de multiplicações-adições (400 MFLOPs), treinaram cada uma por 10 épocas no ImageNet e traçaram as CDFs resultantes na :numref:`fig_regnet-fig`, restringindo o espaço irrestrito AnyNetX$_A$ uma regra por vez. Compartilhar uma única razão de gargalo $b$ em todos os quatro estágios (AnyNetX$_B$) e depois compartilhar também uma única largura de grupo $g$ (AnyNetX$_C$) deixa intocada a distribuição de erros (erro médio ~49%) — uma grande vitória por si só, eliminando 6 dos 16 hiperparâmetros livres sem perda de acurácia. O avanço decisivo vem de restringir as *larguras dos estágios*: exigir larguras não decrescentes ($c_{i+1} \geq c_i$) reduz o erro médio populacional em seis pontos inteiros, para ~43%, enquanto larguras constantes ou decrescentes degradam o erro médio para 56% e 63%. Exigir profundidades não decrescentes ($d_{i+1} \geq d_i$) corta mais meio ponto, ao passo que profundidades constantes ou decrescentes ficam para trás.

<!--en:f3c273f3-->
![CDFs de erro de espaços de projeto, reproduzidas de :citet:`Radosavovic.Kosaraju.Girshick.ea.2020`: 500 redes amostradas de cada espaço, cada uma treinada por 10 épocas no ImageNet com cerca de 400 milhões de multiplicações-adições. As legendas informam o erro top-1 mínimo e médio em porcentagem; $w_i$ é o símbolo usado no artigo para a largura $c_i$. Acima: uma única razão de gargalo para todos os estágios (AnyNetX$_B$) contra nenhuma restrição (AnyNetX$_A$), e depois também uma única largura de grupo (AnyNetX$_C$). Abaixo: larguras que crescem, permanecem iguais ou diminuem entre os estágios; em seguida, profundidades que fazem o mesmo dentro do espaço com larguras crescentes (AnyNetX$_D$).](../img/regnet-fig.png)

<!--en:01ed24d5-->
Como regras empíricas dependem do conjunto de dados, do orçamento computacional e do tipo de bloco, é instrutivo aplicar exatamente a mesma metodologia populacional ao Fashion-MNIST para a regra isolada mais forte: larguras crescentes versus decrescentes. Definimos dois espaços de dois estágios usando um estágio inicial de 32 canais e blocos ResNeXt ($b = 1$, largura de grupo 16), sorteando profundidades de estágio $d_i \in \{1, \ldots, 8\}$ e larguras $c_i \in \{16, 32, \ldots, 256\}$ sujeitas a $c_1 < c_2$ em um espaço e $c_1 > c_2$ no outro. Exatamente como no artigo, igualamos os orçamentos computacionais contabilizando as multiplicações-adições no estágio inicial, em cada bloco e em todos os atalhos de projeção (:numref:`sec_alexnet`).

<!--en:a3bf3cf4-->
Para sortear um modelo candidato, amostramos duas profundidades e duas larguras distintas, ordenamos as larguras conforme a restrição do espaço e aceitamos o sorteio apenas se suas multiplicações-adições ficarem dentro de 20% de nosso orçamento de 112M por imagem de $96 \times 96$ (equivalente ao modelo `RegNetX32` que treinamos na :numref:`subsec_regnet`).

<!--en:150c4d5a-->
Com computação equiparada, modelos com larguras decrescentes gastam seus canais nos mapas iniciais de alta resolução e se estreitam no topo. Abaixo treinamos cada arquitetura amostrada por uma época (um décimo de nossas execuções completas na :numref:`subsec_regnet`) usando o otimizador de `AnyNet` e registramos seu erro de validação.

<!--en:090eb88b-->
Sorteamos e treinamos 12 modelos por espaço (24 execuções de uma única época ao todo).

<!--en:0a3a9764-->
Traçar a CDF empírica da :eqref:`eq_edf` produz uma função escada que salta $1/n$ em cada erro de validação ordenado.

<!--en:bab61b88-->
Aqui, as duas CDFs se sobrepõem amplamente: em sorteios repetidos, os erros médios giram em torno de 12% e diferem por menos de um ponto percentual (em geral pendendo levemente a favor das larguras crescentes), enquanto os melhores modelos em ambos os espaços ficam em torno de 11%. Uma restrição que vale vinte pontos inteiros de erro médio no ImageNet encolhe para menos de um ponto no Fashion-MNIST — diferença pequena demais para que 12 amostras por espaço separem as curvas com clareza. Trata-se de um achado sóbrio, mas esclarecedor: em um conjunto simples de dez classes em que quase qualquer rede convolucional razoável atinge ~88% em uma única época, restrições arquiteturais têm pouco espaço para separar populações. Regras de projeto nunca são leis universais; sua magnitude depende diretamente da complexidade da tarefa em que foram descobertas.

<!--en:e3803591-->
## RegNet

<!--en:0fc767f0-->
### Princípios de Projeto

<!--en:c3b3c8cc-->
Combinar as restrições validadas no ImageNet define o espaço de projeto compacto AnyNetX$_E$:

<!--en:079fb53d-->
* uma única razão de gargalo compartilhada $b$ em todos os estágios;

<!--en:186bb35a-->
* uma única largura de grupo compartilhada $g$ em todos os estágios;

<!--en:bf4495e3-->
* larguras de estágio não decrescentes, $c_{i} \leq c_{i+1}$;

<!--en:948823d2-->
* profundidades de estágio não decrescentes, $d_{i} \leq d_{i+1}$.

<!--en:7612532d-->
Inspecionar as redes de melhor desempenho dentro de AnyNetX$_E$ revela mais um padrão marcante. Indexando os blocos sequencialmente como $j = 0, 1, \ldots$ da base ao topo, as larguras ótimas dos blocos seguem uma rampa linear simples,

<!--en:76ca4139-->
parametrizada por uma largura inicial $u_0$ e uma inclinação $a > 0$. Como todos os blocos dentro de um estágio compartilham uma única largura, a RegNet quantiza cada $u_j$ em uma grade geométrica, de modo semelhante às larguras que dobram nas redes projetadas à mão da :numref:`tab_hand_designed_stages`, agrupando blocos consecutivos que caem na mesma largura quantizada em um único estágio para formar uma escada limpa. A :numref:`fig_regnet_staircase` mostra a escada de uma RegNet, e o Exercício :exref:`ex_cnn-design-quantized-widths` propõe calcular outra. Surpreendentemente, os autores também constataram que $b = 1$ (nenhuma compressão interna de gargalo) supera de forma consistente os gargalos $b = 4$ da ResNet-50 e da ResNeXt-50. Combinar larguras lineares quantizadas com $b = 1$ define a família *RegNetX*, reduzindo 16 números arbitrários de estágio a apenas poucos parâmetros interpretáveis para cada orçamento de computação.

<!--en:622424c3-->
![Larguras lineares quantizadas para a RegNetX-200MF, uma rede de 13 blocos. A largura de cada bloco na rampa linear $u_j = u_0 + a j$ (pontos) ajusta-se ao nível mais próximo da grade geométrica $u_0, u_0 m, u_0 m^2, \ldots$ (linhas tracejadas), e blocos consecutivos no mesmo nível formam um estágio. Com $u_0 = 24$, $a = 36.44$ e $m = 2.49$, isso resulta em quatro estágios de profundidades 1, 1, 4 e 7, cujas larguras são 24, 56, 152 e 368 canais após arredondamento para múltiplos de 8.](../img/arch-regnet-staircase.svg)

<!--en:cd355eb5-->
### RegNetX32 no Fashion-MNIST

<!--en:b4a7cf95-->
Vamos agora construir uma rede compacta no estilo RegNet obedecendo a essas regras e compará-la diretamente com a ResNet-18. Como as imagens do Fashion-MNIST redimensionadas para $96 \times 96$ provêm de miniaturas de $28 \times 28$, executar quatro estágios (cinco divisões por dois) encolheria os estágios finais para grades minúsculas de $6 \times 6$ e $3 \times 3$; por isso usamos dois estágios operando em $24 \times 24$ e $12 \times 12$ (o Exercício :exref:`ex_cnn-design-four-stages` testa quatro estágios). Após um estágio inicial de 32 canais, escolhemos profundidades e larguras crescentes (estágio 1 com $d_1 = 4$, $c_1 = 64$ e estágio 2 com $d_2 = 6$, $c_2 = 160$) junto com $b = 1$ e largura de grupo compartilhada $g = 16$ (resultando em $64/16 = 4$ e $160/16 = 10$ grupos). Uma convolução no estágio inicial, dez blocos de três camadas e um classificador linear somam 32 camadas, formando `RegNetX32`.

<!--en:86f84044-->
Inspecionar `layer_summary` confirma que a resolução espacial desce de forma limpa por $96 \to 48 \to 24 \to 12$ enquanto a profundidade de canais cresce.

<!--en:3e8d7f3c-->
Contabilizando a aritmética como na :numref:`sec_alexnet`, `RegNetX32` executa 112 milhões de multiplicações-adições por imagem de $96 \times 96$ — quase três vezes menos do que os 319 milhões da ResNet-18.

<!--en:5c0758b0-->
Vamos treinar `RegNetX32` no Fashion-MNIST de $96 \times 96$ por 10 épocas com tamanho de lote 128 usando o otimizador SGD com momento de `AnyNet` na taxa de pico 0.1 (com uma época de aquecimento).

<!--en:8a4c475c-->
Terminada a execução de treinamento de 10 épocas, chamamos `d2l.num_params(model)` para reportar o total de parâmetros de `RegNetX32` ao lado de sua acurácia final de validação `trainer.history["val_acc"][-1]`.

<!--en:0be8cdc7-->
Para manter a comparação estritamente controlada, treinamos a ResNet-18 sob exatamente o mesmo otimizador de `AnyNet`. Como a ResNet-18 compartilha a mesma estrutura estágio inicial–corpo–cabeça, basta criar uma subclasse de `AnyNet` e sobrescrever `stem` e `stage` usando `d2l.Residual` (:numref:`sec_resnet`), passando `(depth, width, stride)` para cada estágio.

<!--en:a941e187-->
Agora treinamos `ResNet18` exatamente nos mesmos dados por 10 épocas.

<!--en:85bd46bd-->
Como antes, imprimimos `d2l.num_params(model)` e a acurácia final de validação `trainer.history["val_acc"][-1]` para comparar `ResNet18` diretamente com `RegNetX32`.

<!--en:f652903e-->
Ambas as arquiteturas terminam próximas de 94% de acurácia de validação (93.7–94.2% entre execuções), mas `RegNetX32` usa apenas 519 658 parâmetros em comparação com os 11 175 370 da ResNet-18 — menos de 5% dos pesos e um terço das multiplicações-adições (112M vs. 319M). Três nuances contextualizam esse resultado:

<!--en:77157e85-->
1. **Acoplamento entre arquitetura e otimizador:** sob SGD puro sem momento nem decaimento de pesos (:numref:`sec_resnet`), `RegNetX32` cai para ~91%, enquanto a ResNet-18 atinge ~93%; `RegNetX32` só empata sob o protocolo com momento e decaimento de pesos no qual o espaço RegNet foi calibrado.

<!--en:d62d4759-->
2. **Teto do conjunto de dados:** ampliar para RegNets de quatro estágios (RegNetX-400MF, -800MF, -1.6GF; 4.8–8.3M de parâmetros) estabiliza no mesmo teto de 93–94% no Fashion-MNIST.

<!--en:4c1a0c24-->
3. **Aritmética vs. latência na GPU:** uma época de `RegNetX32` leva cerca de $1.5\times$ o tempo de uma época da ResNet-18, apesar de um terço das multiplicações-adições. Multiplicações-adições medem aritmética, não tempo (:numref:`sec_efficient_cnns`): `RegNetX32` é quase duas vezes mais profunda, e suas muitas camadas estreitas em grupo gravam cerca de $2.5\times$ mais ativações por imagem, de modo que o tráfego de memória, e não a aritmética, dita o ritmo. Os autores da RegNet observaram o mesmo no ImageNet :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`: o tempo de execução em GPU acompanha as ativações muito mais de perto do que as multiplicações-adições, modelos RegNetX treinam e executam aproximadamente na mesma velocidade que ResNets com igual contagem de ativações e, com multiplicações-adições comparáveis, RegNets executam até $5\times$ mais rápido que EfficientNets, cujas ativações crescem linearmente com as multiplicações-adições.

<!--en:30ac03ff-->
## Resumo

<!--en:8710da22-->
Comparar *espaços de projeto* desloca a análise arquitetural de estimativas pontuais isoladas para distribuições de erro sobre populações amostradas a partir de um modelo parametrizado (`AnyNet`). Em 500 amostras por espaço treinadas brevemente no ImageNet, vincular uma única razão de gargalo $b$ e largura de grupo $g$ entre os estágios não tem custo algum, enquanto impor larguras ($u_j = u_0 + a j$ quantizada em escada) e profundidades de estágio não decrescentes reduz o erro médio populacional de 49% para 43%, dando origem à família RegNetX. No Fashion-MNIST, `RegNetX32` iguala os ~94% de acurácia da ResNet-18 com menos de 5% de seus parâmetros e um terço de suas multiplicações-adições. Ao longo de todo este capítulo, um pequeno núcleo de primitivas estruturais (blocos repetíveis, normalização de ativações e atalhos residuais) e a disciplina de separar ganhos arquiteturais de ganhos da receita de treinamento formam o alicerce das espinhas dorsais modernas de visão.

<!--en:2294243a-->
## Exercícios

<!--en:fc80b192-->
1. [code] **Quatro estágios com orçamento equiparado.** `RegNetX32` usa dois estágios no Fashion-MNIST de $96 \times 96$. Estenda-a para os quatro estágios da :numref:`fig_anynet_full`, mantendo larguras e profundidades não decrescentes entre os estágios e a contagem total de parâmetros dentro de 10% de `RegNetX32`. Compare a acurácia de validação e o tempo por época com `RegNetX32` e indique a resolução espacial do mapa de características em que cada um dos quatro estágios opera.
   :exlabel:`ex_cnn-design-four-stages`

<!--en:a971943b-->
1. **Larguras lineares quantizadas.** :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` parametrizam as larguras dos blocos de uma rede de $d$ blocos pela rampa linear $u_j = u_0 + a\, j$ ($j = 0, \ldots, d-1$) da :numref:`subsec_regnet` e, em seguida, ajustam cada bloco a uma grade geométrica com razão $m$:
   $$s_j = \operatorname{round}\left(\frac{\log(u_j / u_0)}{\log m}\right), \qquad \tilde{u}_j = u_0\, m^{s_j},$$
   agrupando blocos com o mesmo $\tilde{u}_j$ em um único estágio.
    1. A :numref:`fig_regnet_staircase` mostra o resultado para a RegNetX-200MF. Repita o cálculo para a RegNetX-400MF, que tem $d = 22$, $u_0 = 24$, $a = 24.48$ e $m = 2.54$ ($w_0, w_a, w_m$ no artigo): calcule o número de estágios, a profundidade $d_i$ de cada estágio e as larguras dos estágios arredondadas para o múltiplo de 8 mais próximo.
    1. Como se comportam o número de estágios e a aproximação em escada $\tilde{u}_j \approx u_j$ quando $m \to 1$ em comparação a quando $m$ se torna grande?
    1. Quais de suas larguras arredondadas de estágio do item (a) não são divisíveis por uma largura de grupo compartilhada $g = 16$, e como devem ser ajustadas?
   :exlabel:`ex_cnn-design-quantized-widths`

<!--en:ae53ac4a-->
1. [code] **RegNetY (adicionando Squeeze-and-Excitation).** A RegNetY insere o portão squeeze-and-excitation `SE` (:numref:`subsec_se`, com razão de redução $r = 4$) em cada `ResNeXtBlock` logo após sua convolução em grupo $3 \times 3$ :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`.
    1. Construa `RegNetY32` com a configuração de estágios de `RegNetX32`. Preveja a contagem adicional de parâmetros usando a fórmula $2c^2/r$ e verifique o valor contra `d2l.num_params`.
    1. Treine `RegNetY32` no Fashion-MNIST de $96 \times 96$ e compare sua acurácia de validação e seu tempo por época com `RegNetX32`. Por que `SE` adiciona tempo real mensurável apesar de adicionar quase zero multiplicações-adições?
   :exlabel:`ex_cnn-design-regnety`

<!--en:832b94b8-->
1. [code] **Quebrando as regras da RegNet.** ● Implemente três variantes de `RegNetX32` com contagens de parâmetros aproximadamente equiparadas em que cada uma viole uma regra de AnyNetX$_E$ (:numref:`subsec_regnet`): (i) profundidades decrescentes nos estágios ($d_1 > d_2$), (ii) larguras de grupo diferentes entre os estágios e (iii) compressão de gargalo $b_i > 1$ diferente entre os estágios. Treine cada variante três vezes no Fashion-MNIST, compare com `RegNetX32` e contraste seus achados com as CDFs populacionais na :numref:`fig_regnet-fig`. Por que testar uma única rede escolhida à mão para cada violação fornece evidência mais fraca do que comparar duas CDFs empíricas?
   :exlabel:`ex_cnn-design-vionet`

<!--en:3c984cf9-->
1. [extended] **Um espaço de projeto ConvNeXt.** ● Construa um espaço de projeto AnyNet de dois estágios usando `ConvNeXtBlock` (:numref:`sec_convnext`, adicionando a razão de expansão $t \in \{2, 4\}$ como argumento) junto com o estágio inicial e as camadas de redução de resolução de `ConvNeXt`, amostrando profundidades de estágio $d_i \in \{1, 2, 4\}$ e larguras $c_i \in \{32, 64, 128\}$.
    1. Quais dos quatro graus de liberdade por estágio da AnyNet ($d_i, c_i, g_i, b_i$) possuem equivalente direto em `ConvNeXtBlock`, e quais são fixados pela separabilidade em profundidade?
    1. Amostre 16 redes do espaço irrestrito, 16 com uma razão de expansão compartilhada $t_1 = t_2$ e 16 impondo $c_1 \le c_2$ e $d_1 \le d_2$. Treine cada uma por 2 épocas no Fashion-MNIST de $96 \times 96$, trace as três CDFs empíricas de erro da :eqref:`eq_edf` e verifique quais princípios da RegNet se transferem aos blocos ConvNeXt.
   :exlabel:`ex_cnn-design-convnext-space`

<!--en:31f866eb-->
[Discussões](https://d2l.discourse.group/t/7462)

<!--en:d418b2a7-->
[Discussões](https://d2l.discourse.group/t/7463)

<!--en:d1c5dfb3-->
[Discussões](https://d2l.discourse.group/t/8738)

<!--en:0e4642d5-->
[Discussões](https://d2l.discourse.group/t/18009)

<!--en:ab210935-->
Espaços de Projeto de Redes Convolucionais (RegNet)<br>**o modelo AnyNet · CDFs empíricas de erro · refinamento progressivo do espaço · larguras lineares quantizadas · RegNetX32**

<!--en:31761307-->
::: {.slide title="De Modelos Feitos à Mão a Espaços Populacionais de Projeto"}

<!--en:a5c18c67-->
[Motivação e Limites da Busca de Modelo Único]{.kicker}

<!--en:148aec12-->
- **Limites da busca pontual:** o ajuste manual e a NAS vasculham um palheiro de $1.8 \times 10^{18}$ opções atrás de um único modelo em um orçamento fixo, gerando profundidades opacas como $(3,4,6,3)$ ou $(3,3,9,3)$.

<!--en:87454ec3-->
- **Destilação de espaços de projeto (RegNet, Radosavovic et al., 2020):** amostra $n=500$ modelos por espaço parametrizado e compara CDFs empíricas de erro $\hat{F}(e)$ para descobrir regras estruturais simples que generalizam em todos os regimes de FLOPs.

<!--en:275ed874-->
::: {.slide title="O Espaço de Projeto AnyNet: 16 Graus de Liberdade"}

<!--en:9610a108-->
[O Modelo Irrestrito]{.kicker}

<!--en:5ae161b3-->
O modelo *AnyNet* fixa a organização macro estágio inicial–corpo–cabeça enquanto deixa quatro hiperparâmetros livres em cada um de seus quatro estágios $(i = 1, 2, 3, 4)$:

<!--en:5518916a-->
- **Estágio inicial e cabeça fixos:** um estágio inicial $3\times 3$ de stride 2 ($c_0 = 32$ can., BN, ReLU) e uma cabeça de pooling médio global + camada linear.

<!--en:8799cfe4-->
- **Quatro números livres por estágio ($d_i, c_i, b_i, g_i$):** o estágio $i$ empilha $d_i$ blocos ResNeXt (§{sec_resnet}) com canais de saída $c_i$, razão de compressão de gargalo $b_i \in \{1, 2, 4\}$ (logo a largura do gargalo é $c_i / b_i$) e *largura de grupo* $g_i \in \{1, 2, \ldots, 32\}$ (logo a contagem de grupos é $(c_i / b_i)/g_i$).

<!--en:edc510e6-->
- **$1.8 \times 10^{18}$ modelos candidatos:** amostrar $d_i \le 16$ e $c_i \le 1024$ (múltiplos de 8) gera $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 1.8 \times 10^{18}$ arquiteturas distintas.

<!--en:eed2b063-->
::: {.slide title="Implementando a Espinha Dorsal Parametrizada AnyNet"}

<!--en:30e13891-->
[Modelo Modular em Código]{.kicker}

<!--en:82957f13-->
Em `AnyNet`, cada estágio é especificado por uma 4-tupla `(depth, num_channels, groups, bot_mul)` em que `bot_mul` $= 1/b_i$, e o bloco de abertura de cada estágio reduz a resolução com `strides=2`:

<!--en:9cf07d72-->
::: {.slide title="Comparando Espaços de Projeto via CDFs Empíricas de Erro"}

<!--en:2c0f30e4-->
[Metodologia Estatística]{.kicker}

<!--en:3f9ed38f-->
- **Dominância estocástica:** se $\hat{F}_1(e)$ está acima e à esquerda de $\hat{F}_2(e)$, uma rede aleatória do espaço 1 supera qualquer limiar de erro $e$ com maior probabilidade.

<!--en:b12ae4d6-->
- **Visão populacional:** avalia toda a distribuição de arquiteturas válidas em vez de ótimos pontuais ruidosos.

<!--en:d4f49cf3-->
::: {.slide title="Refinando o Espaço de Projeto: De AnyNetXA a AnyNetXE"}

<!--en:f9f0dc24-->
[Evidência Populacional no ImageNet]{.kicker}

<!--en:1dcfb984-->
Amostrar $n = 500$ modelos por espaço com $\approx 400\text{M}$ de multiplicações-adições (10 épocas no ImageNet) destila quatro regras estruturais:

<!--en:11e7c4b7-->
- **$\text{AnyNetX}_A \to \text{AnyNetX}_B$ ($b_i = b$ compartilhado):** vincular uma única razão de gargalo entre os estágios preserva a CDF ($49.0\% \to 49.2\%$ de erro médio), eliminando 3 ajustes.

<!--en:6b19ae37-->
- **$\text{AnyNetX}_B \to \text{AnyNetX}_C$ ($g_i = g$ compartilhada):** vincular uma única largura de grupo entre os estágios também preserva a CDF ($49.4\%$, eliminando mais 3 ajustes).

<!--en:f07e0462-->
- **$\text{AnyNetX}_C \to \text{AnyNetX}_D$ (larguras crescentes $c_{i+1} \ge c_i$):** reduz o erro médio em **6 pontos para $43.2\%$** (larguras decrescentes $c_{i+1} < c_i$ degradam para $63.2\%$).

<!--en:2817b177-->
- **$\text{AnyNetX}_D \to \text{AnyNetX}_E$ (profundidades crescentes $d_{i+1} \ge d_i$):** reduz o erro médio para **$42.7\%$** ($16 \to 10$ ajustes restritos de estágio).

<!--en:ced90e17-->
::: {.slide title="Contabilizando Multiplicações-Adições em uma Instância AnyNet"}

<!--en:8365710d-->
[Contabilidade do Orçamento de FLOPs]{.kicker}

<!--en:1aafb36f-->
- **Custo linear da $3 \times 3$ em grupo:** com $b=1$ e largura de grupo $g$, grupos $= c/g$, de modo que os MACs da $3 \times 3$ em grupo $= 9 r^2 g c$ por bloco.

<!--en:93056b14-->
::: {.slide title="Amostrando Arquiteturas Candidatas com Computação Equiparada"}

<!--en:f4579ce1-->
[Amostragem por Rejeição em 112M de MACs]{.kicker}

<!--en:f3933ad9-->
`sample_arch` sorteia profundidades aleatórias $d_i \in \{1,\ldots,8\}$ e larguras distintas $c_i \in \{16, 32, \ldots, 256\}$, ordena as larguras para impor $c_1 < c_2$ (`increasing=True`) ou $c_1 > c_2$ (`increasing=False`) e aceita modelos dentro de $\pm 20\%$ de nosso orçamento de $112\text{M}$ de multiplicações-adições:

<!--en:68553b1e-->
::: {.slide title="Testando Larguras Crescentes vs. Decrescentes no Fashion-MNIST"}

<!--en:d8398283-->
[Experimento Populacional em Pequena Escala]{.kicker}

<!--en:6743c5d1-->
Amostramos $n = 12$ redes de dois estágios com larguras crescentes ($c_1 < c_2$) e $12$ com larguras decrescentes ($c_1 > c_2$) em $112\text{M} \pm 20\%$ de multiplicações-adições e treinamos cada uma por 1 época no Fashion-MNIST de $96\times 96$:

<!--en:e9af2c80-->
- **Sensibilidade à complexidade da tarefa:** enquanto $c_{i+1} \ge c_i$ separa as médias populacionais no ImageNet em **20 pontos percentuais** ($43\%$ vs. $63\%$), no Fashion-MNIST de 10 classes as duas CDFs diferem em **menos de 1 ponto percentual** (erro médio $\approx 12\%$, melhor $\approx 11\%$).

<!--en:b1c9f1bd-->
- **Conclusão científica:** em um conjunto simples em escala de cinza no qual quase qualquer rede convolucional razoável atinge $\approx 88\%$ em uma época, estágios iniciais largos em alta resolução não sufocam a capacidade semântica do estágio superior. Regras de projeto nunca são leis independentes do conjunto de dados.

<!--en:02e53641-->
::: {.slide title="A Família RegNetX: Escadas de Largura Linear Quantizada"}

<!--en:7a2d70e6-->
[De AnyNetXE a RegNetX]{.kicker}

<!--en:81bd99ac-->
- **Escada linear quantizada:** as larguras dos blocos seguem uma rampa linear $(u_0, a)$ ajustada a estágios geométricos $s_j = \operatorname{round}(\log(u_j/u_0)/\log m)$.

<!--en:9d3a264c-->
- **Sem gargalo ($b = 1$):** reduz 16 hiperparâmetros de estágio a $(d, u_0, a, m, g)$.

<!--en:ecdf1c7f-->
::: {.slide title="Construindo a RegNetX32 para o Fashion-MNIST"}

<!--en:9bafa7c7-->
[Implementação da RegNetX32]{.kicker}

<!--en:cc240e25-->
Seguindo as regras da RegNetX ($b = 1$, largura de grupo compartilhada $g = 16$, profundidades crescentes $d_1 < d_2$, larguras crescentes $c_1 < c_2$), construímos uma `RegNetX32` de 32 camadas e dois estágios ($1\text{ stem} + (4 + 6) \times 3\text{ block convs} + 1\text{ head} = 32\text{ layers}$):

<!--en:024e1392-->
::: {.slide title="Benchmark Controlado: RegNetX32 vs. ResNet-18"}

<!--en:3078e51d-->
[Evidência Experimental]{.kicker}

<!--en:fa285b89-->
Treinamos tanto `RegNetX32` quanto `ResNet18` por 10 épocas no Fashion-MNIST de $96\times 96$ sob exatamente o mesmo otimizador de `AnyNet` (SGD com momento $0.9$, decaimento de pesos acoplado $10^{-3}$, aquecimento linear de 1 época até $\eta_0 = 0.1$ + decaimento cosseno):

<!--en:5fe60df9-->
| Modelo ($96^2$, 10 ép.) | Parâm. | Multiplicações-adições | Acurácia de val. |

<!--en:b2c62a49-->
| **ResNet-18** (4 estágios) | $11.18\text{M}$ | $319\text{M}$ | $\approx 94.0\%$ |

<!--en:a83336e5-->
| **RegNetX32** (2 estágios) | **$0.52\text{M}$** | **$112\text{M}$** | **$\approx 94.0\%$** |

<!--en:bb08ea48-->
| **RegNetX-400MF..1.6GF** | $4.8\text{--}8.3\text{M}$ | $70\text{--}290\text{M}$ | $93\text{--}94\%$ |

<!--en:8eb721d8-->
- **$21\times$ menos pesos, $3\times$ menos MACs:** `RegNetX32` iguala os $\approx 94\%$ de acurácia da ResNet-18 usando $<5\%$ de seus parâmetros.

<!--en:2f9ee3e7-->
::: {.slide title="Criando Subclasse de AnyNet para Comparar a ResNet-18 de Forma Justa"}

<!--en:78c9556c-->
[Baseline com Protocolo Equiparado]{.kicker}

<!--en:a0e85c98-->
Como a ResNet-18 compartilha o modelo estágio inicial–corpo–cabeça, criamos uma subclasse de `AnyNet` e sobrescrevemos `stem` e `stage` com `d2l.Residual` para que ambos os modelos herdem exatamente o mesmo otimizador SGD com momento + decaimento de pesos:

<!--en:30ce10d1-->
::: {.slide title="Três Nuances: Acoplamento ao Otimizador, Teto e Latência"}

<!--en:d0da1ad0-->
[Armadilhas de Sistemas e Experimentos]{.kicker}

<!--en:e35aadea-->
- **1. Acoplamento entre arquitetura e otimizador:** sem momento + decaimento de pesos, `RegNetX32` cai para $\approx 91\%$ contra $\approx 93\%$ da ResNet-18.

<!--en:e64462a6-->
- **2. Teto do conjunto de dados:** RegNets maiores de 4 estágios estabilizam no mesmo teto de $\approx 94\%$ no Fashion-MNIST.

<!--en:c5af6b4e-->
- **3. Latência na GPU:** `RegNetX32` (32 camadas, em grupo) leva cerca de $1.5\times$ o tempo por época da ResNet-18 (18 camadas, densa) com um terço das multiplicações-adições: o tempo de execução acompanha as ativações, não os FLOPs. Em FLOPs comparáveis, RegNets executam **até $5\times$ mais rápido** que EfficientNets.

<!--en:72e12ebf-->
::: {.slide title="Teste de Conceitos: Escadas Quantizadas, Grupos e CDFs"}

<!--en:26a317d8-->
[Teste de Conceitos]{.kicker}

<!--en:071b5283-->
Teste sua compreensão sobre espaços de projeto e parametrização da RegNet:

<!--en:cb4d12bb-->
1. **Contagem de grupos vs. largura de grupo:** em `RegNetX32`, o estágio 1 tem largura $c_1 = 64$ e o estágio 2 tem largura $c_2 = 160$, ambos com razão de gargalo $b = 1$ e *largura de grupo* compartilhada $g = 16$. Quantos grupos (`groups = (c_i / b) // g`) a convolução $3\times 3$ usa no estágio 1 e no estágio 2?

<!--en:9cef72d6-->
2. **Escada linear quantizada:** suponha que uma RegNet tenha largura inicial $u_0 = 24$, inclinação $a = 36$ e razão geométrica de passo $m = 2.5$. Para o bloco $j = 2$, qual é a largura linear não quantizada $u_2$, a qual índice de estágio $s_2 = \operatorname{round}(\log(u_2/u_0)/\log m)$ ele se ajusta, e quanto vale $\tilde{u}_2 = u_0 m^{s_2}$?

<!--en:cb48bc48-->
3. **Lendo CDFs empíricas:** suponha que o espaço $\mathcal{A}$ tenha um único modelo atípico com $18\%$ de erro, mas erro médio de $52\%$, enquanto o espaço $\mathcal{B}$ tenha erro mínimo de $19\%$ e erro médio de $42\%$ com $\hat{F}_\mathcal{B}(e) > \hat{F}_\mathcal{A}(e)$ para todo $e > 20\%$. Por que a metodologia de espaços de projeto prefere $\mathcal{B}$?

<!--en:f0f4dccf-->
::: {.slide title="Teste de Conceitos: Escadas Quantizadas, Grupos e CDFs (Respostas)"}

<!--en:26a317d8-2-->
[Teste de Conceitos]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:d3a65c3a-->
1. **Estágio 1:** $64 / 16 = \mathbf{4\text{ groups}}$. **Estágio 2:** $160 / 16 = \mathbf{10\text{ groups}}$. Manter constante a largura de grupo $g = 16$ obriga o número de grupos paralelos (cardinalidade) a crescer proporcionalmente à largura do estágio.

<!--en:8b6e7bac-->
2. $u_2 = 24 + 36(2) = 96$. Como $\log(96/24) / \log(2.5) = \log(4) / \log(2.5) \approx 1.386 / 0.916 \approx 1.513$, arredondar fornece o índice de estágio $s_2 = \mathbf{2}$ e a largura quantizada $\tilde{u}_2 = 24 \times 2.5^2 = \mathbf{150}$ (que arredonda para $152$ como múltiplo de 8).

<!--en:0f27bf18-->
3. Uma única amostra pontual de sorte é ruidosa e não transferível entre orçamentos computacionais; a dominância estocástica uniforme ($\hat{F}_\mathcal{B} > \hat{F}_\mathcal{A}$) comprova que a restrição estrutural enriquece sistematicamente toda a distribuição de redes válidas.

<!--en:bcc25f39-->
::: {.slide title="Resumo: Principais Conclusões sobre Espaços de Projeto de Redes"}

<!--en:d018528e-->
[Resumo]{.kicker}

<!--en:d819240e-->
| Espaço de projeto / conceito | Restrição / regra matemática | Efeito populacional e conclusão |

<!--en:e0e705a5-->
| **AnyNet ($\text{AnyNetX}_A$)** | 4 estágios $\times$ 4 números livres $(d_i, c_i, b_i, g_i) \implies 16$ ajustes | Abrange $\sim 1.8 \times 10^{18}$ redes no estilo ResNeXt; erro médio de $49.0\%$ em 10 épocas no ImageNet |

<!--en:f30c9ab7-->
| **CDF empírica de erro** | $\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \le e)$ sobre $n=500$ modelos com FLOPs equiparados | Avalia distribuições inteiras de arquiteturas em vez de ótimos pontuais ruidosos |

<!--en:d75d9eb7-->
| **$b$ e $g$ compartilhados ($\text{AnyNetX}_C$)** | $b_i = b$ e $g_i = g$ nos 4 estágios ($16 \to 10$ ajustes) | **Zero perda de acurácia** ($49.4\%$ de erro médio); reduz pela metade a complexidade da busca |

<!--en:218037fe-->
| **Estágios monotônicos ($\text{AnyNetX}_E$)** | Larguras $c_{i+1} \ge c_i$ e profundidades $d_{i+1} \ge d_i$ não decrescentes | Corta o erro médio no ImageNet em **cerca de 6 pontos** ($49\% \to 43\%$); vale $<1$ pt no Fashion-MNIST fácil |

<!--en:f40fbf15-->
| **Família RegNetX** | $b = 1$ (sem gargalo) + rampa linear quantizada $u_j = u_0 + a j$ | Reduz 16 números de estágio a $(d, u_0, a, m, g)$; `RegNetX32` iguala a ResNet-18 ($\approx 94\%$) com $21\times$ menos pesos |
