<!--en:ef761b00-->
# Redes Neurais Convolucionais

<!--en:029944cc-->
Todo classificador de imagens que construímos até aqui ignorou a geometria espacial das imagens, achatando uma grade bidimensional de pixels em um vetor unidimensional. O MLP no :numref:`chap_perceptrons` trata uma foto de $28 \times 28$ do Fashion-MNIST como uma lista não ordenada de 784 números: se aplicássemos a mesma permutação aleatória fixa aos pixels de cada imagem e retreinássemos, o MLP alcançaria exatamente a mesma acurácia — embora as imagens embaralhadas parecessem pura estática aos olhos humanos. Humanos reconhecem um tênis pelo contorno e pelas texturas, que são padrões formados por pixels *vizinhos*, e um contorno carrega o mesmo significado onde quer que apareça no quadro.

<!--en:9838d1c2-->
A neurociência ofereceu uma pista inicial. Em experimentos clássicos com gatos e macacos, Hubel e Wiesel descobriram que neurônios no córtex visual primário respondem a bordas e barras orientadas dentro de patches localizados do campo visual — o *campo receptivo* de cada neurônio :cite:`Hubel.Wiesel.1959,Hubel.Wiesel.1962,Hubel.Wiesel.1968`. Mais tarde, :citet:`Field.1987` modelou essas respostas em imagens naturais usando um pequeno banco de filtros locais varrido por todas as posições da imagem (:numref:`field_visual`).

<!--en:fb4f9a8d-->
![Seis filtros de campo receptivo e suas respostas a uma imagem natural, adaptado de :citet:`Field.1987`. O painel esquerdo mostra os filtros, o painel central mostra a imagem de entrada e o painel direito mostra as respostas filtradas amostradas em intervalos proporcionais ao tamanho de cada filtro. Filtros diferentes respondem a diferentes padrões locais de bordas.](../img/field-visual.png)

<!--en:b6ce82d4-->
Inspirado por essas descobertas, o Neocognitron de Fukushima :cite:`Fukushima.1980` organizou detectores locais em camadas hierárquicas repetidas no espaço, e LeCun e colaboradores mostraram como treinar arquiteturas desse tipo de ponta a ponta via retropropagação para reconhecer códigos postais manuscritos :cite:`LeCun.Boser.Denker.ea.1989,LeCun.Jackel.Bottou.ea.1995`. Camadas mais profundas de redes de visão treinadas chegam até a exibir paralelos representacionais com estágios superiores da via visual de primatas :cite:`Kuzovkin.Vicente.Petton.ea.2018`, embora a biologia tenha servido como inspiração arquitetural e não como planta exata para a computação em silício.

<!--en:65cf35a0-->
No coração dessas arquiteturas está a *camada convolucional*, que desliza um pequeno kernel compartilhado de pesos sobre cada vizinhança de uma imagem. Cada unidade de saída depende apenas de pixels próximos, e deslocar a entrada simplesmente desloca a saída, incorporando localidade e equivariância à translação diretamente na rede enquanto reduz a contagem de parâmetros em ordens de magnitude. Essas *redes neurais convolucionais* (CNNs) impulsionaram o avanço decisivo no ImageNet :cite:`Deng.Dong.Socher.ea.2009,Krizhevsky.Sutskever.Hinton.2012` e permanecem um pilar da visão computacional ao lado dos Vision Transformers (:numref:`chap_transformers`).

<!--en:d976ee85-->
Este capítulo deduz e constrói CNNs a partir de primeiros princípios em três etapas. Começamos mostrando que impor localidade e equivariância à translação a uma camada densa deixa a convolução como única escolha linear (:numref:`sec_why-conv`); em seguida, implementamos a correlação cruzada bidimensional, aprendemos um kernel detector de bordas por descida de gradiente, reformulamos a convolução como multiplicação de matrizes (*im2col*) e acompanhamos como camadas empilhadas alargam os campos receptivos (:numref:`sec_conv_layer`). Depois, controlamos resolução espacial, campo de visão e capacidade representacional por meio de preenchimento, stride e dilatação (:numref:`sec_padding`), bancos de filtros multicanal e gargalos de $1 \times 1$ (:numref:`sec_channels`) e pooling local e global (:numref:`sec_pooling`). Por fim, reunimos essas peças na LeNet (:numref:`sec_lenet`), comparamo-la com nosso MLP no Fashion-MNIST, inspecionamos os filtros aprendidos na primeira camada e retreinamos a LeNet sobre imagens com pixels embaralhados, que por simetria mantêm inalterada a acurácia do MLP, para isolar a contribuição do viés indutivo espacial. Arquiteturas convolucionais profundas modernas vêm a seguir no :numref:`chap_modern_cnn`.

<!--en:5dd576ec-->
## Recursos e Leitura Complementar {.unnumbered}

<!--en:a64691d2-->
Os recursos abaixo acompanham as seções deste capítulo; cada item indica a seção à qual se refere. Todos têm acesso gratuito online, exceto onde indicado.

<!--en:f3e47eb0-->
**Livros**

<!--en:e68aa4cd-->
- [Deep Learning (Goodfellow, Bengio & Courville)](https://www.deeplearningbook.org/): HTML gratuito; o Capítulo 9 desenvolve em detalhe interações esparsas, compartilhamento de parâmetros e equivariância (:numref:`sec_why-conv`, :numref:`sec_pooling`).

<!--en:e398d41c-->
- [Understanding Deep Learning (Simon J. D. Prince)](https://udlbook.github.io/udlbook/): PDF gratuito; o Capítulo 10 aborda convoluções, stride, dilatação e campos receptivos com figuras geométricas claras (:numref:`sec_conv_layer`, :numref:`sec_padding`).

<!--en:2ca5481e-->
- [Neural Networks and Deep Learning (Michael Nielsen)](http://neuralnetworksanddeeplearning.com/chap6.html): gratuito online; o Capítulo 6 introduz camadas convolucionais, pesos compartilhados e pooling a partir de primeiros princípios (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:51311a3d-->
**Cursos e videoaulas**

<!--en:3911fa8a-->
- [Stanford CS231n: Deep Learning for Computer Vision](https://cs231n.github.io/convolutional-networks/): notas gratuitas; o módulo “Convolutional Networks” (aritmética de camadas, contagem de parâmetros, padrões de camadas) é um complemento online amplamente utilizado para este capítulo (:numref:`sec_padding`, :numref:`sec_channels`).

<!--en:ffafa570-->
- [Michigan EECS 498-007: Deep Learning for Computer Vision (Justin Johnson)](https://web.eecs.umich.edu/~justincj/teaching/eecs498/): videoaulas gratuitas que percorrem a aritmética de convolução e pooling no ritmo deste capítulo (:numref:`sec_conv_layer`, :numref:`sec_pooling`).

<!--en:b24c3731-->
**Tutoriais, notas e material interativo**

<!--en:40460908-->
- [A guide to convolution arithmetic for deep learning (Dumoulin & Visin, 2016)](https://arxiv.org/abs/1603.07285): gratuito, com [animations](https://github.com/vdumoulin/conv_arithmetic) complementares; referência visual para preenchimento, stride, dilatação e convoluções transpostas (:numref:`sec_padding`).

<!--en:058c280d-->
- [CNN Explainer (Wang et al., Polo Club)](https://poloclub.github.io/cnn-explainer/): convnet interativa no navegador para inspecionar ativações, kernels e campos receptivos (:numref:`sec_channels`, :numref:`sec_lenet`).

<!--en:a492243e-->
- [Computing Receptive Fields of Convolutional Neural Networks (Araujo, Norris & Sim, 2019, *Distill*)](https://distill.pub/2019/computing-receptive-fields/): deduz a aritmética em forma fechada de campos receptivos introduzida na :numref:`sec_conv_layer`, incluindo casos com stride e múltiplos caminhos.

<!--en:6e881d9e-->
- [Conv Nets: A Modular Perspective (Chris Olah)](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/): texto clássico curto que constrói intuição sobre convolução como compartilhamento estruturado de pesos (:numref:`sec_why-conv`).

<!--en:f65c5934-->
- [Image Kernels Explained Visually (Victor Powell)](https://setosa.io/ev/image-kernels/): ferramenta interativa para deslizar kernels projetados manualmente sobre uma imagem, complementando a :numref:`sec_conv_layer`.

<!--en:0c736337-->
- [Feature Visualization (Olah, Mordvintsev & Schubert, 2017, *Distill*)](https://distill.pub/2017/feature-visualization/): exploração visual do que ativa unidades de convnets, acompanhando a :numref:`sec_lenet`.

<!--en:d63f4e40-->
**Artigos fundamentais**

<!--en:d85d5677-->
- [Gradient-Based Learning Applied to Document Recognition (LeCun, Bottou, Bengio & Haffner, 1998, *Proc. IEEE*)](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf): PDF gratuito; o artigo da LeNet-5 por trás da :numref:`sec_lenet`.

<!--en:d46d3469-->
- [Backpropagation Applied to Handwritten Zip Code Recognition (LeCun et al., 1989, *Neural Computation*)](https://doi.org/10.1162/neco.1989.1.4.541): a primeira convnet treinada de ponta a ponta com retropropagação (acesso pago) (:numref:`sec_lenet`).

<!--en:9410a7b8-->
- [Neocognitron (Fukushima, 1980, *Biological Cybernetics*)](https://doi.org/10.1007/BF00344251): o precursor pré-retropropagação de estágios alternados de convolução e pooling (:numref:`sec_pooling`).

<!--en:fe39f3f3-->
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex (Hubel & Wiesel, 1962, *J. Physiology*)](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/): gratuito (PMC); a raiz biológica dos campos receptivos locais e da detecção hierárquica de características (:numref:`sec_why-conv`).

<!--en:49541e54-->
Redes Neurais Convolucionais: Camadas de Visão Sensíveis à Geometria<br>**localidade · equivariância à translação · correlação cruzada · preenchimento · canais · pooling · LeNet**

<!--en:67402ace-->
::: {.slide title="Achatar Imagens Destrói a Geometria Espacial"}

<!--en:ae166c83-->
[Motivação e Viés Indutivo]{.kicker}

<!--en:d1c67e2f-->
- **Cegueira a permutações:** embaralhar todos os 784 pixels do Fashion-MNIST com uma única permutação fixa mantém inalterada a acurácia de um MLP ($\approx 87\%$).

<!--en:874a0bc3-->
- **Explosão de parâmetros em escala:** uma camada densa RGB de 1 megapixel exige $(3 \times 10^6)^2 = 9 \times 10^{12}$ pesos (**36 TB** em `float32`).

<!--en:bdbc2d1f-->
- **Priori geométrico:** impor **localidade** e **equivariância à translação** reduz trilhões de pesos a um kernel compartilhado de poucas centenas de parâmetros.

<!--en:c2ffd101-->
::: {.slide title="Campos Receptivos na Visão Biológica e Artificial"}

<!--en:3ae29bb0-->
[Do Córtex Visual às ConvNets]{.kicker}

<!--en:49025cdd-->
Hubel e Wiesel descobriram que neurônios do córtex visual primário respondem a bordas orientadas dentro de *campos receptivos* localizados, inspirando bancos hierárquicos de filtros varridos pelo espaço:

<!--en:02cc4043-->
- **Banco de filtros locais (esquerda $\to$ direita):** seis filtros orientados de borda convoluídos com uma imagem natural produzem mapas esparsos de ativação que destacam contornos locais em diferentes orientações e escalas.

<!--en:1169bf6b-->
- **Aprendizado de ponta a ponta:** em vez de projetar bancos de filtros manualmente, redes neurais convolucionais (CNNs) aprendem os pesos dos kernels em todas as camadas simultaneamente via retropropagação.

<!--en:39d2dfa9-->
::: {.slide title="Roteiro Matemático e Arquitetural do Capítulo §{num:chap_cnn}"}

<!--en:00be04d1-->
[Arquitetura do Capítulo]{.kicker}

<!--en:6e6c72e3-->
- **§§{sec_why-conv}–§{num:sec_conv_layer} (Simetria e Camada Conv):** equivariância à translação e localidade levam à correlação cruzada 2D $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$, executada via GEMM com `im2col`.

<!--en:e2d5e914-->
- **§§{sec_padding}–§{num:sec_channels} (Geometria e Canais):** preenchimento $p$, stride $s$, dilatação $d$, bancos de filtros 4D $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$ e gargalos de $1 \times 1$.

<!--en:67976edf-->
- **§§{sec_pooling}–§{num:sec_lenet} (Pooling e LeNet):** pooling sem parâmetros e verificação de ponta a ponta da LeNet contra nosso MLP.

<!--en:d8bc79ea-->
::: {.slide title="Benchmarks Concretos ao Longo do Capítulo §{num:chap_cnn}"}

<!--en:418d9f93-->
[Âncoras Quantitativas]{.kicker}

<!--en:f9c20798-->
- **Pesos independentes da resolução:** um tronco de $3 \times 3$ de RGB para 64 canais usa $1{,}792$ parâmetros em qualquer resolução de imagem; gargalos de $1 \times 1$ reduzem o custo de camadas profundas de $3 \times 3$ em $8.5\times$.

<!--en:f4667bb8-->
- **Alcance geométrico e tolerância a deslocamentos:** strides $(2,2,1)$ ou dilatações $(1,2,4)$ dobram o alcance de 3 camadas de $r=7$ para $r=15$; o pooling de $2 \times 2$ absorve $50\%$ dos deslocamentos de 1 px.

<!--en:e3569e2a-->
- **Divisão de recursos na LeNet:** convoluções concentram $4.2\%$ dos pesos, mas executam $85.9\%$ dos MACs.

<!--en:2caa5954-->
::: {.slide title="Teste de Conceitos e Estratégia de Estudo do Capítulo"}

<!--en:6a3f295c-->
[Verificação e Síntese]{.kicker}

<!--en:3ed99e5d-->
- **1. Escalonamento de resolução ($224^2 \to 448^2$):** como escalonam a contagem de parâmetros, os MACs e a RAM de ativação quando altura e largura dobram?

<!--en:81f49b72-->
- **2. Teste de viés indutivo:** por que uma CNN supera um MLP em imagens naturais, mas perde essa vantagem sob uma permutação aleatória fixa de pixels?

<!--en:e6db9f74-->
- **Resposta:** os parâmetros permanecem **$1\times$** (fixados por $c_\textrm{o}, c_\textrm{i}, k$), enquanto MACs e ativações escalonam **$4\times$** com a área $H \times W$. O embaralhamento destrói a localidade 2D.
