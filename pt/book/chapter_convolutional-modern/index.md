<!--en:c3e528a8-->
# Redes Neurais Convolucionais Modernas

<!--en:fcbebf97-->
Com a mecânica das camadas convolucionais e da LeNet em mãos (:numref:`chap_cnn`), traçamos agora uma década de projeto de arquiteturas convolucionais, desde o avanço da AlexNet no ImageNet em 2012 até o diálogo do início da década de 2020 entre redes convolucionais e Vision Transformers. Em vez de tratar cada modelo histórico como um artefato isolado, perguntamos qual gargalo motivou cada etapa de projeto e levamos adiante um conjunto cumulativo de ferramentas ao longo do capítulo.

<!--en:b5e7c447-->
As seções iniciais avançam de camadas ajustadas caso a caso para blocos construtivos modulares. A AlexNet (:numref:`sec_alexnet`) demonstra como o aprendizado de características de ponta a ponta superou pipelines de visão projetados manualmente assim que grandes conjuntos de dados rotulados e GPUs convergiram, introduzindo ativações ReLU, dropout, aumento de dados e um escalonamento de taxa de aprendizado com aquecimento e cosseno reutilizado por todo o capítulo, ao mesmo tempo que expõe um forte desequilíbrio entre o custo computacional convolucional e a contagem de parâmetros da cabeça densa. VGG, Network in Network (NiN) e GoogLeNet (:numref:`sec_blocks`) tratam esse desequilíbrio organizando redes em blocos repetíveis de $3 \times 3$, misturando canais por pixel com convoluções de $1 \times 1$, substituindo cabeças densas enormes por pooling médio global e combinando ramos paralelos em múltiplas escalas dentro de uma estrutura estágio inicial–corpo–cabeça.

<!--en:4e79ff87-->
As seções intermediárias escalonam a profundidade e a eficiência de hardware. Camadas de normalização (:numref:`sec_batch_norm`) padronizam ativações intermediárias ao longo do minilote ou dentro de exemplos individuais, tornando as camadas ocultas insensíveis à escala dos pesos e ampliando as taxas de aprendizado utilizáveis em ordens de magnitude. Redes residuais (:numref:`sec_resnet`) resolvem a degradação de otimização de pilhas simples profundas por meio de atalhos aditivos $\mathbf{x} + g(\mathbf{x})$ que preservam o mapeamento identidade em $g = 0$, antes de estender o bloco via convoluções agrupadas (ResNeXt) e concatenação de características (DenseNet). Redes convolucionais eficientes (:numref:`sec_efficient_cnns`) elevam latência, memória e energia ao lado da acurácia por meio de fatoração separável em profundidade, gargalos invertidos, escalonamento composto, portões squeeze-and-excitation e reparametrização estrutural, mostrando também por que a contagem de operações muitas vezes diverge do tempo real de execução em GPU.

<!--en:e931cb7c-->
As seções finais separam a metodologia de treinamento da arquitetura. Receitas modernas de treinamento (:numref:`sec_training_recipes`) mostram que técnicas contemporâneas de otimização e regularização — AdamW, aquecimento com cosseno, suavização de rótulos, Mixup, CutMix, profundidade estocástica e média móvel de pesos — respondem por vários pontos percentuais de acurácia no ImageNet em uma ResNet inalterada. Mantendo fixa uma receita desse tipo, a ConvNeXt (:numref:`sec_convnext`) moderniza uma ResNet passo a passo até igualar Vision Transformers hierárquicos sem atenção, e espaços de projeto convolucionais (:numref:`sec_cnn-design`) comparam distribuições empíricas de erro entre populações amostradas para destilar as regras estruturais simples da família RegNet.

<!--en:e0422d3d-->
Redes Neurais Convolucionais Modernas<br>**AlexNet · blocos · normalização · atalhos residuais · redes convolucionais eficientes · receitas de treinamento · ConvNeXt · RegNet**

<!--en:c9a3fb38-->
::: {.slide title="Por Que Empilhar Mais Camadas LeNet Falha na Prática"}

<!--en:acc8203e-->
[O Problema Central]{.kicker}

<!--en:8e2134cc-->
- **Deriva de sinal e degradação:** sigmoides encolhem gradientes por $\le 1/4^L$; mesmo com ReLU + BN, uma rede simples de 56 camadas treina pior do que uma de 20 camadas (perda $\approx 0.28$ vs. $0.20$).

<!--en:42c9fb0c-->
- **92% de inchaço na cabeça densa e FLOPs vs. latência:** AlexNet/VGG concentram $>92\%$ dos pesos na cabeça; convoluções em profundidade cortam MACs em $8\times$, mas esbarram na largura de banda de memória da GPU.

<!--en:8dc95df8-->
- **Receitas confundidas:** apenas uma receita moderna (LAMB, perda BCE, RandAugment/Mixup/CutMix, 600 épocas) adiciona $4.3$ pontos a uma ResNet-50 inalterada ($76.1\% \to 80.4\%$).

<!--en:38b564de-->
::: {.slide title="Conjunto de Ferramentas Arquiteturais ao Longo do Capítulo"}

<!--en:99e0030a-->
[Roteiro do Capítulo]{.kicker}

<!--en:a7bdbd8d-->
- **§§{sec_alexnet}–§{num:sec_blocks} (AlexNet, VGG, NiN, GoogLeNet):** ReLU, dropout, blocos de $3 \times 3$, gargalos de $1 \times 1$ e pooling médio global dentro de um modelo estágio inicial–corpo–cabeça.

<!--en:c5d48b77-->
- **§§{sec_batch_norm}–§{num:sec_resnet} (normalizações e residuais):** BatchNorm, LayerNorm, GroupNorm, atalhos aditivos $\mathbf{x} + g(\mathbf{x})$, blocos agrupados ResNeXt e concatenação DenseNet.

<!--en:136cab62-->
- **§§{sec_efficient_cnns}–§{num:sec_cnn-design} (eficiência, receitas, ConvNeXt, RegNet):** fatoração em profundidade, fusão RepVGG, AdamW/Mixup/EMA, blocos ConvNeXt de $7 \times 7$ e CDFs de erro populacional.

<!--en:a2a396a1-->
::: {.slide title="Três Invariantes Unificadores de Projeto"}

<!--en:acd261d6-->
[Modelos Mentais Centrais]{.kicker}

<!--en:c98fd784-->
- **1. Campo receptivo por FLOP e GAP:** convoluções empilhadas de $3 \times 3$ cobrem $5 \times 5$ ($18c^2$ vs. $25c^2$) ou $7 \times 7$ ($27c^2$ vs. $49c^2$) com mais não linearidades; o GAP elimina cabeças de 43M de parâmetros.

<!--en:b524125d-->
- **2. Invariância de escala e classes aninhadas:** $\textrm{BN}(a\mathbf{w}^\top\mathbf{h}) = \textrm{BN}(\mathbf{w}^\top\mathbf{h})$, e $\mathbf{x} + g(\mathbf{x})$ preserva a identidade em $g=0$ ($\mathcal{F} \subseteq \mathcal{F}'$).

<!--en:7d7f0815-->
- **3. Fatoração vs. intensidade:** convoluções separáveis em profundidade reduzem os MACs para $1/c_\textrm{o} + 1/k^2 \approx 1/9$, mas leem memória a $9$ vs. $9c_\textrm{o}$ MACs/leitura.

<!--en:e47006f5-->
::: {.slide title="Benchmark Contínuo Controlado no Fashion-MNIST"}

<!--en:343fa0a9-->
[Comparação Empírica]{.kicker}

<!--en:e8dd206b-->
- **AlexNet $\to$ Quarter-VGG / ResNet-18:** a acurácia sobe de $91\%$ para $93\text{--}94\%$ enquanto os parâmetros caem de $46.8\textrm{M}$ para $11.2\textrm{M}$ (ou $0.6\textrm{M}$ com GAP).

<!--en:9616121d-->
- **BNLeNet e ResNet-56:** a BatchNorm amplia a faixa útil de taxa de aprendizado em $300\times$ ($\eta_0 \in [0.03, 10]$); atalhos residuais revertem a degradação em 56 camadas.

<!--en:684beff0-->
- **ConvNeXt e RegNetX32:** empatam com a ResNet-18 ($\approx 94\%$) usando $3.38\textrm{M}$ e $0.52\textrm{M}$ parâmetros ($21\times$ menor).
