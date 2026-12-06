<!--en:5a7d784a-->
# Álgebra Linear

<!--en:0c6eb0f1-->
Toda rede neural neste livro é construída a partir de produtos matriciais: uma camada linear multiplica sua entrada por uma matriz de pesos, a atenção multiplica consultas por chaves e uma rede recorrente multiplica seu estado oculto pela mesma matriz a cada passo. Na :numref:`sec_linear-algebra`, calculamos esses produtos sem perguntar o que uma matriz de fato *faz* aos vetores sobre os quais atua. Este capítulo opcional aborda essa questão geométrica, com demonstrações incluídas; nada no texto principal depende dele, mas enxergar a geometria por trás dos produtos matriciais muda a forma como você lê quase todos os modelos do livro.

<!--en:11da4ad8-->
Considere uma imagem de 784 pixels do Fashion-MNIST mapeada em 256 características. Quão semelhantes são duas imagens, quanta informação a camada descarta e o que acontece se aplicarmos a mesma transformação linear cinquenta vezes seguidas? Como não podemos desenhar em 784 dimensões, nossas respostas vêm da álgebra que transporta a geometria plana para qualquer dimensão.

<!--en:cde83739-->
Uma matriz complicada torna-se transparente quando vista ao longo das direções certas. Por volta de 1810, Gauss ajustou a órbita do asteroide Palas a mais observações do que incógnitas via mínimos quadrados, problema que nossa primeira seção resolve e nossa última revisita. Em eixos ortonormais, comprimentos e ângulos reduzem-se a produtos escalares; ao longo de autovetores, uma matriz quadrada reescala cada direção por um único escalar; e em um par de bases singulares, *qualquer* matriz decompõe-se em estiramentos independentes. Essas ideias explicam por que a atenção divide pontuações por $\sqrt{d}$ (:numref:`sec_attention-scoring-functions`), quando gradientes recorrentes explodem (:numref:`sec_bptt`) e o que um adaptador de baixo posto consegue representar.

<!--en:f7f9125b-->
O capítulo avança em duas etapas. Primeiro, aplicamos uma matriz uma única vez: a :numref:`sec_mdl-geometry-linear-algebraic-ops` estende comprimentos, ângulos e projeções ortogonais (fornecendo o ponto mais próximo em um subespaço), enquanto a :numref:`sec_mdl-linear-maps` acompanha quais direções colapsam em zero e quando uma transformação é invertível. Em seguida, escolhemos coordenadas sob medida para a matriz: autovetores e o teorema espectral para matrizes simétricas (:numref:`sec_mdl-eigendecompositions`), comportamentos não normais que os autovalores sozinhos deixam escapar (:numref:`sec_mdl-spectra-in-practice`) e vetores singulares com truncamento ótimo de baixo posto para qualquer forma (:numref:`sec_mdl-svd-low-rank`). Duas matrizes pequenas nos mantêm ancorados ao longo de todo o capítulo: $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$, com autovalores complexos, e o cisalhamento $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$, cujos autovetores não geram o plano inteiro.

<!--en:3796f690-->
Em uma primeira leitura, sinta-se à vontade para passar rapidamente por determinantes $n$-dimensionais e pelas discussões sobre discos de Gershgorin, PageRank e pseudoespectros na :numref:`sec_mdl-spectra-in-practice`. Resolvedores numéricos de autovalores e de sistemas lineares são revisados na :numref:`sec_mdl-linear-algebra-further-reading`.

<!--en:21595c10-->
Álgebra Linear: Geometria, Espectros e Estrutura de Baixo Posto<br>**projeções · transformações lineares · decomposições em autovalores · estabilidade espectral · decomposição em valores singulares**

<!--en:8e674e67-->
::: {.slide title="Por Que o Aprendizado Profundo Precisa de Álgebra Linear Geométrica"}

<!--en:e02fdbdc-->
[Motivação]{.kicker}

<!--en:499aa373-->
- **Além da multiplicação mecânica:** ver $\mathbf{X}\mathbf{W}$ geometricamente revela o que uma camada preserva, colapsa ou amplifica em $\mathbb{R}^d$.

<!--en:fe24de8c-->
- **Intuição em alta dimensão:** produtos escalares levam comprimentos, ângulos e sombras ortogonais para imagens de 784 pixels ou embeddings de 4096 dimensões.

<!--en:b186d65d-->
- **Escolhendo eixos naturais:** uma matriz torna-se transparente ao longo de bases ortonormais de subespaços, autovetores ou vetores singulares.

<!--en:e9eba208-->
::: {.slide title="Roteiro em Duas Etapas: de Transformações Únicas a Eixos Naturais"}

<!--en:ddfd1d8f-->
[Estrutura do Capítulo]{.kicker}

<!--en:a8f4aa03-->
- **Etapa 1 — coordenadas padrão (§§{sec_mdl-geometry-linear-algebraic-ops}–§{num:sec_mdl-linear-maps}):** medir similaridade, projetar sobre subespaços ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$, $\mathbf{A} = \mathbf{Q}\mathbf{R}$) e acompanhar dimensões sobreviventes vs. colapsadas ($\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$, $\det\mathbf{A}$).

<!--en:39983e36-->
- **Etapa 2 — coordenadas adaptadas à matriz (§§{sec_mdl-eigendecompositions}–§{num:sec_mdl-svd-low-rank}):** diagonalizar transformações quadradas repetidas ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$), analisar iteração de potências e crescimento não normal e fatorar qualquer matriz $m \times n$ via SVD ($\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$).

<!--en:632b51b4-->
::: {.slide title="Três Teoremas Fundamentais do Capítulo §{num:chap_mdl-linear-algebra}"}

<!--en:2c5478a1-->
[Teoria Central]{.kicker}

<!--en:af4f3570-->
- **1. Projeção ortogonal ($\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$):** o ponto mais próximo em $S$ deixa um resíduo $\mathbf{y} - \mathbf{P}\mathbf{y} \perp S$, transformando mínimos quadrados em um triângulo retângulo.

<!--en:5fa31978-->
- **2. Teorema espectral ($\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$):** toda matriz simétrica real tem autovalores reais e uma autobase ortonormal.

<!--en:824da38e-->
- **3. Eckart–Young–Mirsky ($\mathbf{A}_k$):** truncar a SVD no posto $k$ fornece a aproximação ótima de posto $k$ nas normas espectral e de Frobenius.

<!--en:f71b0cda-->
::: {.slide title="Matrizes Recorrentes e Benchmarks Empíricos"}

<!--en:05adf916-->
[Fio Condutor Pedagógico]{.kicker}

<!--en:3662cffc-->
- **Matrizes de teste concretas $2 \times 2$:** matriz recorrente $\mathbf{A}$ (complexos $\lambda = 2 \pm i$, $\det = 5$), cisalhamento defeituoso $\mathbf{T}$ ($g = 1 < a = 2$, deriva linear) e matriz singular de posto 1 $\mathbf{B}$.

<!--en:14c9a2bf-->
- **Dados reais de alta dimensão:** Fashion-MNIST em $\mathbb{R}^{784}$ (hiperplano da média mais próxima com $92\%$; cossenos não isotrópicos) e uma foto de gato $400 \times 500$ ($9\%$ de armazenamento na SVD de posto 20 com $8\%$ de erro).

<!--en:15d021a2-->
::: {.slide title="Como Navegar por Este Capítulo"}

<!--en:123f19cf-->
[Guia de Estudo]{.kicker}

<!--en:8bad973b-->
- **Essenciais na primeira leitura:** concentre-se em projeções ortogonais e reescalonamento de atenção por $1/\sqrt{d}$ (§{sec_mdl-geometry-linear-algebraic-ops}), espaços coluna/nulo e posto-nulidade (§{sec_mdl-linear-maps}), teorema espectral e definição positiva (§{sec_mdl-eigendecompositions}), iteração de potências e crescimento transitório (§{sec_mdl-spectra-in-practice}) e no fluxo completo de SVD / LoRA / condicionamento (§{sec_mdl-svd-low-rank}).

<!--en:17f74952-->
- **O que ler rapidamente na primeira passagem:** o determinante axiomático por permutações em dimensão $n$ (§{sec_mdl-linear-maps}), os discos de Gershgorin, o PageRank e os $\varepsilon$-pseudoespectros (§{sec_mdl-spectra-in-practice}) podem ser pulados sem perder o fio principal.

<!--en:fc711756-->
- **Espaços reais vs. complexos:** trabalhamos em espaços vetoriais reais $\mathbb{R}^d$ o tempo todo, recorrendo aos números complexos $\mathbb{C}$ apenas quando matrizes reais como rotações ou $\mathbf{A}$ impõem autovalores complexos.

<!--en:67b05a19-->
- **Mentalidade numérica:** cada seção combina teoremas exatos com realidades de ponto flutuante — por que limitamos cossenos a $[-1, 1]$, usamos QR/SVD em vez das equações normais, chamamos `solve` em vez de `inv` e descartamos valores singulares minúsculos.

<!--en:43c83f81-->
**A seguir (§{sec_mdl-geometry-linear-algebraic-ops} Vetores, Ângulos e Projeções):** como o produto escalar estende comprimentos planos, ângulos, sombras ortogonais e hiperplanos separadores para 784 dimensões.
