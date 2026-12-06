<!--en:7fa7f22f-->
# Vision Transformer (ViT)

<!--en:c6fa6769-->
As redes neurais convolucionais (:numref:`chap_cnn`, :numref:`chap_modern_cnn`) embutem diretamente em sua arquitetura dois pressupostos geométricos sobre imagens: **localidade espacial** (um kernel $k \times k$ acopla apenas pixels vizinhos) e **equivariância à translação** (os mesmos pesos do kernel deslizam por todas as posições $(r, c)$). Será que um codificador Transformer bidirecional padrão (:numref:`sec_transformer`), que *não* possui nenhuma noção nativa de vizinhos em grade 2D nem de equivariância a deslocamentos, consegue classificar imagens de forma competitiva?

<!--en:53060e18-->
Aplicar autoatenção diretamente a pixels individuais tem custo quadrático no número de pixels: mesmo uma imagem $96 \times 96$ possui $9{,}216$ pixels ($9216^2 \approx 8.5 \times 10^7$ pares de atenção por cabeça). :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` introduziram o **Vision Transformer (ViT)** (:numref:`fig_vit`) tokenizando uma imagem em uma grade de **patches** $p \times p$ não sobrepostos: uma imagem $96 \times 96$ com tamanho de patch $p = 16$ torna-se uma sequência curta de $m = (96 / 16)^2 = 36$ tokens de patches. Cada patch é projetado para a largura $d$, um token aprendível `<cls>` é acrescentado no início, embeddings posicionais 1D aprendidos são somados, e os 37 tokens passam por $L$ blocos Transformer bidirecionais pré-normalizados.

<!--en:87b0b119-->
## Patches como Tokens (`PatchEmbedding`)

<!--en:a07ebd71-->
Particionar um tensor de imagem de forma $(B, C, H, W)$ em patches $p \times p$ não sobrepostos e aplicar uma projeção linear compartilhada $\mathbb{R}^{C p^2} \to \mathbb{R}^d$ a cada patch é idêntico a uma **convolução 2D com tamanho de kernel $p \times p$, stride $p$ e $d$ canais de saída**, seguida pelo achatamento da grade espacial 2D de altura $H/p$ e largura $W/p$ em uma sequência de $m = (H/p)(W/p)$ vetores de tokens:

<!--en:3ac60a92-->
Em um minilote de quatro imagens $96 \times 96$ de um único canal com tamanho de patch $p = 16$, `PatchEmbedding` produz $(96 / 16)^2 = 36$ tokens de patches de largura $d = 512$:

<!--en:14fec1c0-->
## A Arquitetura Vision Transformer

<!--en:4bc4497f-->
![O Vision Transformer em uma imagem $96 \times 96$. Uma convolução com stride transforma a grade $6 \times 6$ de patches $16 \times 16$ em 36 tokens. Um token aprendido “&lt;cls&gt;” é inserido no início e embeddings posicionais aprendidos são somados; $L$ blocos Transformer pré-normalizados processam todos os 37 tokens, e uma cabeça linear classifica a representação final do token “&lt;cls&gt;”.](../img/mdl-transformers-vit.svg)

<!--en:c5faa4f9-->
### O Bloco do Codificador (`ViTBlock`)

<!--en:a7eda102-->
Seguindo :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`, `ViTBlock` especializa nosso `d2l.TransformerBlock` configurável (:numref:`sec_transformer-block`) com `LayerNorm` pré-normalizada e um MLP `GELU` de duas camadas com largura oculta ajustável `mlp_num_hiddens`. As projeções de atenção não usam viés por padrão (`use_bias=False`), enquanto as duas camadas lineares do MLP e a `LayerNorm` mantêm os seus:

<!--en:147edaf3-->
### O Token `<cls>`, os Embeddings Posicionais e `ViT`

<!--en:47ddf104-->
Para agregar as $m$ representações de patches em um único vetor no nível da imagem sem privilegiar nenhuma posição espacial, `ViT` insere no início um vetor aprendível de parâmetros `cls_token` de forma $(1, 1, d)$ no índice $0$, soma uma tabela aprendível de embeddings posicionais `pos_embedding` de forma $(1, m + 1, d)$ ao longo das $m + 1$ posições, executa $L$ camadas `ViTBlock`, normaliza com `LayerNorm` e entrega o índice $0$ (`X[:, 0]`) a uma cabeça linear de classificação:

<!--en:f22fafe5-->
## Treinamento no Fashion-MNIST

<!--en:4f512446-->
### Uma Primeira Execução

<!--en:ff8ef1e7-->
Treinamos um `ViT` de 2 blocos ($d = 512, d_{\textrm{mlp}} = 2048, H = 8, L = 2, p = 16$, $\approx 6.5\textrm{M}$ de parâmetros) no Fashion-MNIST redimensionado para $96 \times 96$ por 10 épocas usando o AdamW ($\lambda = 0.05$) com aquecimento linear e decaimento por cosseno da taxa de aprendizado:

<!--en:865738b7-->
Antes do treinamento, instanciamos `model = vit()` e salvamos uma cópia de seus embeddings posicionais aleatórios iniciais `pos_init` para podermos medir mais adiante quanta estrutura espacial o treinamento acrescenta além da inicialização:

<!--en:c6cefe6e-->
Ajustar `model` por 10 épocas com `d2l.Trainer` alcança cerca de $89\%$ de acurácia de validação nas imagens $96 \times 96$ interpoladas do Fashion-MNIST:

<!--en:952c0308-->
### O Papel da Posição Espacial e da Topologia 2D Aprendida

<!--en:6073c5ae-->
Sem `pos_embedding`, `ViT` é **invariante a permutações** sobre os $m = 36$ patches: qualquer permutação dos 36 patches apenas permuta as linhas $1 \dots 36$ de todas as matrizes de atenção e deixa a linha $0$ (`<cls>`) literalmente inalterada. Com `pos_embedding` aprendido, o patch $k$ recebe o vetor posicional $\mathbf{p}_k$ correspondente à posição $k$ onde cai. Podemos testar o quanto o `ViT` treinado depende do arranjo espacial permutando os 36 patches de cada imagem de validação segundo 5 permutações aleatórias no momento do teste (`shuffled_accuracy`):

<!--en:7f33e8c4-->
Avaliar `shuffled_accuracy` ao longo de cinco permutações aleatórias fixas dos $36$ patches mede a intensidade da queda na acurácia quando a organização espacial é embaralhada no teste:

<!--en:3d7fc488-->
Embaralhar a disposição $6 \times 6$ dos patches derruba a acurácia de validação de cerca de 0.89 para aproximadamente 0.25–0.45, dependendo da permutação, mostrando que o `ViT` treinado depende fortemente de onde cada patch se encontra. Ainda assim, o desempenho permanece bem acima do nível aleatório de 0.1, pois texturas locais $16 \times 16$ nos patches, como saltos de calçados ou formatos de golas, já identificam diversas classes de vestuário como um “saco de patches”.

<!--en:72056fdd-->
Será que a tabela posicional 1D sem estrutura prévia `pos_embedding` ($36 \times d$) realmente descobre a geometria 2D da grade $6 \times 6$ da imagem? Calcular a similaridade de cosseno média entre vetores posicionais dos patches em função de sua distância na grade 2D $\max(|r - r'|, |c - c'|)$ sobre a grade $6 \times 6$ (`grid_similarity`) responde a essa pergunta; como referência, calculamos a mesma curva para um código senoidal 2D, que codifica a grade por construção, e para vetores aleatórios, que não a codificam:

<!--en:bdde23ef-->
Após dez épocas, a resposta é: quase nada. Patches adjacentes (distância 1) e patches em bordas opostas (distância 5) saem ligeiramente mais similares do que vetores aleatórios (cerca de $+0.05$ contra $-0.03$); nas distâncias intermediárias, a curva aprendida fica ligeiramente abaixo de zero, e o que o treinamento acrescentou sobre o ruído inicial é maior na distância 5. O código senoidal 2D, em contraste, cai de cerca de $0.75$ na distância 1 para valores bem abaixo de zero. A nítida estrutura 2D que :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` encontram nos embeddings posicionais do ViT emerge apenas após treinamentos muito mais longos sobre conjuntos de dados muito maiores.

<!--en:03bd98aa-->
## Comparação com uma Rede Convolucional de Mesmos Parâmetros

<!--en:ce0809f3-->
Como nosso `ViT` de 6.5M de parâmetros se sai neste conjunto de dados de 60 000 imagens frente a um baseline convolucional estilo ResNet com a mesma contagem de parâmetros (`CompactResNet`, $\approx 6.5\textrm{M}$ de parâmetros) treinado por 10 épocas com exatamente o mesmo cronograma de cosseno no AdamW?

<!--en:dc9fe370-->
Criamos uma função construtora `compact_cnn` e instanciamos `cnn` com taxa de aprendizado de pico $10^{-3}$:

<!--en:5a68eccd-->
Treinar `CompactResNet` por 10 épocas (mais uma segunda semente tanto de `CompactResNet` quanto de `ViT` para verificar a estabilidade entre execuções) compara as duas arquiteturas exatamente sob o mesmo orçamento de $6.5\textrm{M}$ de parâmetros:

<!--en:bbbe1ed4-->
Sobrepor as trajetórias de acurácia de validação ao longo das 10 épocas de `ViT` e `CompactResNet` destaca a diferença de eficiência amostral durante toda a execução:

<!--en:72ac6143-->
Em um conjunto pequeno de 60 000 imagens sem aumento de dados nem pré-treinamento em larga escala, `CompactResNet` converge mais rápido e termina cerca de 5 pontos percentuais à frente de `ViT`. Isso ilustra a contrapartida fundamental identificada por :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`: a localidade 2D e a equivariância à translação embutidas em uma CNN fornecem um forte **viés indutivo** no regime de poucos dados, ao passo que um Vision Transformer aprende relações espaciais de forma flexível a partir dos dados — ficando atrás das CNNs em conjuntos pequenos sem aumento de dados, mas igualando-as ou superando-as quando pré-treinado em dezenas de milhões de imagens (ou treinado com forte aumento de dados, destilação :cite:`touvron2021training` ou reconstrução de patches mascarados :cite:`he2022masked`).

<!--en:30ac03ff-->
## Resumo

<!--en:a0fe5dc4-->
Os **Vision Transformers (ViT)** convertem uma imagem de forma $(C, H, W)$ em uma sequência de $m = (H/p)(W/p)$ tokens por meio de uma convolução com stride $p$ (`PatchEmbedding`), acrescentam no início um token `<cls>`, somam embeddings posicionais 1D aprendidos e aplicam um codificador Transformer bidirecional pré-normalizado (:numref:`fig_vit`). Sem embeddings posicionais, um ViT é estritamente invariante a permutações sobre seus patches; com embeddings posicionais 1D aprendidos, o modelo treinado passa a depender fortemente da disposição espacial dos patches, ainda que dez épocas no Fashion-MNIST imprimam apenas tenuemente a grade 2D em sua tabela de posições. Como o ViT carece da localidade 2D e da equivariância à translação nativas das convoluções, uma ResNet com a mesma contagem de parâmetros supera-o quando treinada do zero em pequenos conjuntos sem aumento de dados, ao passo que o ViT ultrapassa as CNNs em grandes escalas de pré-treinamento e oferece uma interface unificada de tokens para modelos multimodais.

<!--en:2294243a-->
## Exercícios

<!--en:189817e5-->
1. **Tamanho do patch $p$, contagem de parâmetros e FLOPs de atenção.** Em nosso `ViT` $96 \times 96$, o tamanho do patch é $p = 16$ ($m = 36$ patches).
   1. Como variam a contagem de parâmetros de `PatchEmbedding`, a contagem de parâmetros de `pos_embedding` e a contagem de parâmetros das $L$ camadas `ViTBlock` quando você reduz o tamanho do patch pela metade para $p = 8$ ($m = 144$) ou a um quarto para $p = 4$ ($m = 576$)?
   2. Por qual fator cresce o tamanho da matriz de pontuações de atenção por camada $(m + 1)^2$ ao passar de $p = 16$ para $p = 8$ e para $p = 4$? Treine o `ViT` com $p = 8$ por 10 épocas e compare seu tempo de parede e sua acurácia de validação contra $p = 16$.
   :exlabel:`ex_vision-transformer-parameters-compute`

<!--en:a373a571-->
2. **Leitura pelo `<cls>` vs. pooling médio global.** Substitua a leitura pelo token `<cls>` em `ViT` pelo pooling médio global sobre os $m = 36$ tokens de patches (`self.head(X[:, 1:].mean(1))`, ou removendo `cls_token` por completo e tirando a média de todos os 36 tokens). Treine por 10 épocas no Fashion-MNIST e compare a acurácia de validação contra a leitura pelo `<cls>`.

<!--en:d14dd4ce-->
3. **Invariância exata a permutações sem embeddings posicionais.** Zere `model.pos_embedding` e coloque `model` em modo de avaliação (desativando o dropout). Demonstre algebricamente e verifique numericamente em um lote de validação dentro de $10^{-6}$ que aplicar `shuffle_patches(X, perm)` para qualquer permutação `perm` de $\{0, \dots, 35\}$ deixa os logits de saída `model(X)` completamente inalterados.
   :exlabel:`ex_vision-transformer-position-information`

<!--en:dd9df7c7-->
4. **Teste estatístico de permutação para descoberta da grade 2D.** Seja $\Delta$ a diferença em `grid_similarity` entre patches adjacentes (distância na grade igual a 1) e patches a distância na grade $\ge 4$ para `model.pos_embedding` treinado. Calcule a distribuição nula de $\Delta$ ao longo de 1000 permutações aleatórias das 36 linhas de `pos_embedding` e informe o valor-$p$ empírico. A estrutura tênue de grade nos embeddings posicionais aprendidos é distinguível do acaso?
   :exlabel:`ex_vision-transformer-grid-test`

<!--en:676e510d-->
5. **Sensibilidade a translações menores que um patch vs. de um patch inteiro.** Em uma CNN, deslocar uma imagem de entrada por $s$ pixels desloca os mapas internos de características por $s$ pixels (a menos do stride de pooling). Em `ViT` ($p = 16$), deslocar uma imagem por $s = 16$ pixels (uma largura inteira de patch) apenas move cada patch para a posição adjacente, ao passo que deslocar por $s = 8$ pixels (meio patch) corta todas as fronteiras $16 \times 16$ dos patches. Avalie a acurácia de validação de nosso `ViT` e `CompactResNet` treinados sobre imagens de validação deslocadas à direita por $s \in \{0, 2, 4, 8, 12, 16\}$ pixels (preenchendo a borda esquerda com zeros). Por que `ViT` exibe uma queda não monótona em $s = 8$ em comparação com $s = 16$?

<!--en:2f521364-->
6. **Distância média de atenção ao longo da profundidade.** :citet:`Dosovitskiy.Beyer.Kolesnikov.ea.2021` definem a **distância média de atenção** de uma cabeça como a distância euclidiana 2D média em pixels ponderada pela atenção $\sum_{i,j=1}^{36} \alpha_{ij} \, d_{\textrm{pixel}}(i, j) / 36$ entre o patch de consulta $i$ e o patch de chave $j$. Calcule a distância média de atenção para cada uma das 8 cabeças nos blocos 1 e 2 de nosso `ViT` treinado. As cabeças das primeiras camadas atendem de forma mais local do que as das camadas mais profundas, de maneira análoga ao crescimento do campo receptivo em uma CNN?

<!--en:28963ddf-->
[Discussões](https://d2l.discourse.group/t/36778)

<!--en:8981109a-->
Transformers para Visão (ViT)<br>**patches como tokens · convolução inicial com stride · `<cls>` e embeddings posicionais · sondagem da grade 2D · comparação com CNN equivalente**

<!--en:108e2d3e-->
::: {.slide title="Por Que a Autoatenção em Nível de Pixel Explode Quadraticamente"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:e72d1820-->
- **Tokens de pixels ($96 \times 96$):** $m = 9{,}216$ tokens $\to$ $m^2 = 84.9\text{M}$ pares de atenção por cabeça e camada ($2.52\text{B}$ de pares no ImageNet $224 \times 224$).

<!--en:c5de31ae-->
- **Tokens de patches $16 \times 16$ (`ViT`):** particionar uma imagem em patches $p \times p$ não sobrepostos reduz o comprimento da sequência em $p^2$ ($256\times$) e as pontuações de atenção em $p^4$ (**$65{,}536\times$ menos pares**).

<!--en:89db0573-->
::: {.slide title="Viés Indutivo: Localidade da CNN vs. Mistura Global de Patches"}

<!--en:2cd89814-->
[Contrapartida Arquitetural]{.kicker}

<!--en:6441d104-->
- **Redes convolucionais (CNNs):** incorporam localidade espacial 2D (filtros deslizantes $k \times k$) e equivariância à translação; o campo receptivo cresce gradualmente com a profundidade.

<!--en:3bf3359f-->
- **Vision Transformers (ViTs):** campo receptivo global entre todos os pares desde a camada 1 (atenção $m \times m$), mas zero conhecimento prévio embutido da grade 2D sem embeddings posicionais.

<!--en:5799703e-->
::: {.slide title="Anatomia do Vision Transformer (ViT)"}

<!--en:c12b0ef7-->
[Visão Geral da Arquitetura]{.kicker}

<!--en:6f578e53-->
- **1. Tronco de divisão em patches (`PatchEmbedding`):** mapeia uma imagem $96 \times 96$ com tamanho de patch $p = 16$ em uma grade $6 \times 6$ de $m = 36$ vetores de patches em $\mathbb{R}^d$.

<!--en:724be03b-->
- **2. Token `<cls>` e tabela de posições:** insere no início 1 vetor aprendível `<cls>` e soma embeddings posicionais 1D aprendidos ao longo de todas as $m + 1 = 37$ posições.

<!--en:eed762ac-->
- **3. Codificador bidirecional + cabeça:** passa os 37 tokens por $L$ camadas `ViTBlock` pré-normalizadas sem máscara e classifica o vetor final `<cls>` `X[:, 0]`.

<!--en:36eb8456-->
::: {.slide title="Dividindo em Patches e Projetando em uma Única Convolução com Stride"}

<!--en:621fc398-->
[O Tronco de Embedding de Patches]{.kicker}

<!--en:61dc082b-->
- Cortar uma imagem $(H, W, C)$ em $m = (H/p)(W/p)$ patches $p \times p$ não sobrepostos e multiplicar cada um por $\mathbf{W}_E \in \mathbb{R}^{C p^2 \times d}$ é idêntico a uma **convolução 2D com `kernel_size=p, stride=p`**.

<!--en:fd210403-->
- Remodelar a saída convolucional $(B, d, H/p, W/p)$ para $(B, m, d)$ produz a sequência de tokens em um único kernel fundido na GPU.

<!--en:d081e713-->
::: {.slide title="Implementando e Verificando PatchEmbedding"}

<!--en:65ee4e26-->
[Implementação do Tronco]{.kicker}

<!--en:64cf8649-->
`PatchEmbedding` verifica `96 % 16 == 0` e mapeia quatro imagens $96 \times 96$ para `(4, 36, 512)`:

<!--en:bee85e49-->
::: {.slide title="Verificando PatchEmbedding em Quatro Imagens"}

<!--en:65ee4e26-2-->
[Implementação do Tronco]{.kicker}

<!--en:319f2d20-->
::: {.slide title="O Bloco Codificador do ViT (ViTBlock)"}

<!--en:96ecf918-->
[Bloco do Codificador]{.kicker}

<!--en:afff07f5-->
Seguindo Dosovitskiy et al. (2021), `ViTBlock` configura nosso `d2l.TransformerBlock` (§{sec_transformer-block}) com `LayerNorm` pré-normalizada, autoatenção multicabeça sem máscara e um MLP `GELU` exato de duas camadas:

<!--en:0ca42c37-->
Por que o ViT usa `LayerNorm` e `GELU` em vez de `RMSNorm` e `SwiGLU`? Apenas por fidelidade histórica ao artigo do ViT de 2020 — arquiteturas visuais modernas adotam componentes de LLMs: o AIMv2 usa `RMSNorm` e `SwiGLU`, e o DINOv3 usa `RoPE` 2D.

<!--en:a1032097-->
::: {.slide title="O Token de Leitura `<cls>` e a Passagem Direta do ViT" only="pytorch"}

<!--en:90f2d159-->
[Leitura e Passagem Direta]{.kicker}

<!--en:f3140bb0-->
Para agregar $m = 36$ tokens de patches em uma única representação da imagem sem privilegiar nenhuma região específica, `ViT` insere `self.cls_token` no índice $0$ e lê `X[:, 0]` após $L$ blocos:

<!--en:49827e40-->
O pooling médio global sobre as $m$ saídas de patches (`X[:, 1:].mean(dim=1)`) funciona de forma comparável na prática; `<cls>` é uma convenção limpa herdada do BERT.

<!--en:3c54726a-->
::: {.slide title="O Token de Leitura `<cls>` e a Passagem Direta do ViT" only="jax"}

<!--en:90f2d159-2-->
[Leitura e Passagem Direta]{.kicker}

<!--en:f3140bb0-2-->
Para agregar $m = 36$ tokens de patches em uma única representação da imagem sem privilegiar nenhuma região específica, `ViT` insere `self.cls_token` no índice $0$ e lê `X[:, 0]` após $L$ blocos:

<!--en:29290362-->
O pooling médio global sobre as $m$ saídas de patches (`X[:, 1:].mean(axis=1)`) funciona de forma comparável na prática; `<cls>` é uma convenção limpa herdada do BERT.

<!--en:c9a0f98c-->
::: {.slide title="Codificando Posição Espacial 2D em uma Sequência 1D"}

<!--en:2f80ed13-->
[Codificações Posicionais para Grades]{.kicker}

<!--en:9df0869b-->
- **Tabela 1D aprendida (ViT original):** vetor livre $\mathbf{p}_k \in \mathbb{R}^d$ para cada índice em varredura $k \in \{0, \dots, m\}$; precisa descobrir a topologia da grade 2D a partir dos dados.

<!--en:d64d0b17-->
- **Código senoidal 2D:** concatena o código de linha $\mathbf{s}_r$ de dimensão $d/2$ e o código de coluna $\mathbf{s}_c$ de dimensão $d/2$.

<!--en:f5dedde4-->
- **RoPE axial 2D:** rotaciona metade dos canais de consulta/chave pela linha $r$ e metade pela coluna $c$ (usado no DINOv3).

<!--en:b93b7db6-->
::: {.slide title="Sensibilidade ao Otimizador: Por Que ViTs Exigem AdamW"}

<!--en:821003f6-->
[Receita de Otimização]{.kicker}

<!--en:8e1f839b-->
- Diferentemente das ResNets (que treinam de modo confiável com SGD + momento), os ViTs treinam nitidamente pior com o SGD porque projeções de atenção ($\mathbf{W}_q, \mathbf{W}_k$) e MLPs apresentam escalas de gradiente muito distintas.

<!--en:c6a60229-->
- **A receita do ViT:** AdamW ($\eta_{\max} = 3 \times 10^{-4}$), decaimento seletivo de pesos ($\lambda = 0.05$ apenas em pesos 2D/4D) e 1 época de aquecimento linear + decaimento por cosseno.

<!--en:7086b512-->
::: {.slide title="Treinando Nosso ViT de 6.5M de Parâmetros no Fashion-MNIST"}

<!--en:14def771-->
[Primeira Execução de Treinamento]{.kicker}

<!--en:1e6ec4fe-->
- **Configuração do modelo:** imagens $96 \times 96$, tamanho de patch $p = 16$ ($m = 36$ patches), largura $d = 512$, largura do MLP $d_{\text{mlp}} = 2{,}048$, $H = 8$ cabeças, $L = 2$ blocos ($\mathbf{6.46\text{M}}$ de parâmetros).

<!--en:f90e7eca-->
- **Trajetória em 10 épocas:** a acurácia de validação sobe suavemente até **$\approx 89\%$** ($0.888\text{--}0.892$ entre sementes) em $10$ épocas com minilotes de $128$ imagens.

<!--en:d249e1a4-->
::: {.slide title="O ViT Treinado Depende do Arranjo dos Patches?"}

<!--en:9ba06f49-->
[Sondagem por Permutação Espacial]{.kicker}

<!--en:45fd7828-->
Testamos o quanto o `ViT` treinado depende da disposição espacial 2D permutando os $36$ patches de cada imagem de validação segundo cinco permutações aleatórias (`shuffle_patches`) na hora do teste:

<!--en:dd06c2da-->
- **Forte dependência espacial ($89\% \to 25\%\text{--}45\%$):** embaralhar a posição dos patches reduz a acurácia em cerca de **45–65 pontos percentuais**, comprovando que o classificador apoia-se fortemente nas posições dos patches.

<!--en:af71198f-->
- **Piso de saco de patches ($\gg 10\%$ do chute aleatório):** mesmo imagens embaralhadas ficam $2.5\text{--}4.5\times$ acima do piso aleatório de $10\%$, pois texturas locais $16 \times 16$ (solas de botas, decotes de gola) já identificam várias classes de vestuário sem geometria global.

<!--en:c112abed-->
::: {.slide title="Os Embeddings Posicionais Aprendidos Descobrem a Grade 2D?"}

<!--en:175f74a3-->
[Sondando a Geometria Posicional]{.kicker}

<!--en:8fe65723-->
- **Similaridade de cosseno pela distância de Chebyshev na grade $k = \max(|r - r'|, |c - c'|)$:** comparamos a tabela de posições treinada $36 \times 512$ contra uma grade senoidal 2D fixa e vetores aleatórios.

<!--en:39b3df14-->
- **Estrutura local tênue após 10 épocas:** apenas $k = 1$ e $k = 5$ (bordas opostas) exibem excesso positivo de similaridade ($\approx +0.05$ vs. $-0.03$ para ruído aleatório), enquanto o código senoidal 2D cai nitidamente de $+0.76$ para $-0.46$.

<!--en:a39b3e9f-->
- **Por quê?** Descobrir toda a topologia de uma grade 2D a partir de índices lineares 1D exige grandes conjuntos de dados e centenas de épocas (Dosovitskiy et al., 2021).

<!--en:1d907085-->
::: {.slide title="Similaridade Posicional pela Distância na Grade"}

<!--en:175f74a3-2-->
[Sondando a Geometria Posicional]{.kicker}

<!--en:d367ee5d-->
::: {.slide title="Uma Comparação Controlada: ViT vs. ResNet Equivalente"}

<!--en:0663da23-->
[Projeto Experimental]{.kicker}

<!--en:b1718875-->
- Para isolar de modo justo o viés indutivo convolucional, `CompactResNet` (7 blocos residuais) iguala `ViT` ($L = 2, d = 512, p = 16$) nos quatro eixos experimentais:

<!--en:0c453e25-->
- **Orçamento idêntico:** $6.46\text{M}$ vs. $6.45\text{M}$ de parâmetros, $0.48$ vs. $0.55\text{ GFLOPs/image}$, 10 épocas no Fashion-MNIST $96 \times 96$, e AdamW ($\lambda = 0.05$) com aquecimento + decaimento por cosseno.

<!--en:50877f48-->
::: {.slide title="No Regime de Poucos Dados, a CNN Lidera por 5 Pontos"}

<!--en:436d3895-->
[Resultados: ViT vs. CNN]{.kicker}

<!--en:9111f2fe-->
- **Vantagem consistente de 5 pontos da CNN:** ao longo de duas execuções cada (dispersão entre sementes de no máximo cerca de meio ponto), `CompactResNet` atinge **$\approx 94\%$** de acurácia de validação contra **$\approx 89\%$** de `ViT`.

<!--en:d180e70b-->
- **Convergência inicial mais rápida:** a localidade 2D e a equivariância à translação embutidas dão à CNN uma vantagem de vários pontos já na época 1, mantida até a época 10.

<!--en:cdbbe9b0-->
::: {.slide title="Quando o ViT Ultrapassa as CNNs? Escala e Pré-Treinamento"}

<!--en:058a0b2b-->
[Leis de Escala para Visão]{.kicker}

<!--en:7592c382-->
- **Cruzamento com a escala de dados (Dosovitskiy et al. 2021):** as ResNets lideram abaixo de $10\text{M}$ de imagens, mas os ViTs ultrapassam as ResNets entre $30\text{M}\text{--}300\text{M}$ de imagens, onde a atenção global supera filtros locais fixos.

<!--en:2bc5aec2-->
- **Interface multimodal unificada:** como o ViT transforma imagens em vetores padrão de tokens, alimentar patches visuais em um LLM ou reamostrador Perceiver exige **zero mudança arquitetural**.

<!--en:be2dcdbe-->
::: {.slide title="Teste de Conceitos: Tamanho de Patch, FLOPs e Invariância"}

<!--en:929b7671-->
[Verifique Seu Entendimento]{.kicker}

<!--en:175ccaf7-->
Resolva estas três questões quantitativas:

<!--en:88c71ef3-->
1. **Reduzindo o patch pela metade:** em nosso `ViT` $96 \times 96$ ($d = 512, L = 2$), suponha que reduzamos o tamanho do patch pela metade, de $p = 16$ para $p = 8$. O que acontece com (a) o número de tokens de patches $m$, (b) a contagem de parâmetros das $L$ camadas `ViTBlock` e (c) os FLOPs da passagem direta por imagem?

<!--en:c5aee1f6-->
2. **Contagem de tokens no ImageNet:** quantos tokens de patches $m$ e pontuações de atenção por cabeça $m^2$ uma imagem $224 \times 224$ do ImageNet produz em $p = 16$ contra $p = 8$?

<!--en:c7c1d11e-->
3. **Embeddings posicionais zerados:** se você definir `model.pos_embedding.zero_()` no momento do teste e avaliar `shuffled_accuracy(model, data, perm)` em 5 permutações aleatórias diferentes `perm`, quanto as 5 acurácias diferirão entre si?

<!--en:09b92175-->
::: {.slide title="Teste de Conceitos: Tamanho de Patch, FLOPs e Invariância (Respostas)"}

<!--en:929b7671-2-->
[Verifique Seu Entendimento]{.kicker}

<!--en:557b98b6-->
**Respostas:**

<!--en:afeed5a0-->
1. (a) Os tokens de patches quadruplicam: **$m = 36 \to 144$** (grade $12 \times 12$). (b) A contagem de parâmetros de `ViTBlock` ($12 L d^2$) permanece **completamente inalterada** (e o total de parâmetros cai em $<1\%$ conforme o tronco convolucional encolhe de $16 \times 16$ para $8 \times 8$). (c) Os FLOPs diretos **quadruplicam** ($0.48 \to 1.92\text{ GFLOPs}$).

<!--en:135cbdc3-->
2. Em $p = 16$: **$m = 14^2 = 196$ tokens** ($38{,}416$ pontuações/cabeça). Em $p = 8$: **$m = 28^2 = 784$ tokens** ($614{,}656$ pontuações/cabeça, **$16\times$ mais pontuações de atenção**).

<!--en:55a51afa-->
3. **Diferença zero (idênticas a menos do arredondamento em ponto flutuante):** sem embeddings posicionais, a autoatenção é estritamente equivariante a permutações e a leitura em `<cls>` é estritamente invariante a permutações.

<!--en:55f782ca-->
::: {.slide title="Resumo: Vision Transformers vs. Redes Convolucionais"}

<!--en:c5a222f8-->
[Principais Conclusões]{.kicker}

<!--en:19eacaf6-->
- **Tronco de patches com stride $p$:** mapeia $(C, H, W) \to m = HW / p^2$ tokens em uma única camada convolucional mantendo os parâmetros dos blocos ($12 L d^2$) independentes de $m$.

<!--en:dcd36d6f-->
- **Viés indutivo espacial:** sem embeddings posicionais, o ViT é invariante a permutações sobre os patches; embaralhar os patches no teste reduz a acurácia de $89\%$ para $25\%\text{--}45\%$.

<!--en:04007229-->
- **Poucos dados vs. escala:** uma ResNet equivalente lidera por $5\%$ treinando do zero com poucos dados, enquanto ViTs pré-treinados dominam em escala fundacional.
