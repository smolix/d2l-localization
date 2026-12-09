<!--en:ef761b00-->
# 卷积神经网络

<!--en:029944cc-->
到目前为止，我们构建的所有图像分类器都忽略了图像的空间几何结构，把二维像素网格展平成了一维向量。:numref:`chap_perceptrons` 中的多层感知机把一张 $28 \times 28$ 的 Fashion-MNIST 照片当成 784 个数字的无序列表：哪怕我们对每张图像的像素施加同一个固定的随机排列再重新训练，多层感知机仍会达到完全相同的准确率——尽管打乱后的图像在人眼看来只是一片纯噪点。人类通过轮廓和纹理来辨认运动鞋，这些模式由*相邻*像素构成，而且轮廓无论出现在画面中的哪个位置，都具有相同的含义。

<!--en:9838d1c2-->
神经科学很早就给出了线索。在针对猫和猴子的经典实验中，Hubel 和 Wiesel 发现早期视觉皮层中的神经元只对视野局部区域内特定方向的边缘和条纹作出响应——每个神经元对应自己的*感受野* :cite:`Hubel.Wiesel.1959,Hubel.Wiesel.1962,Hubel.Wiesel.1968`。后来，:citet:`Field.1987` 用一小组局部滤波器扫过自然图像的每个位置，对这些响应建立了模型（:numref:`field_visual`）。

<!--en:fb4f9a8d-->
![六个感受野滤波器及其对自然图像的响应，改编自 :citet:`Field.1987`。左图展示滤波器，中图展示输入图像，右图展示按与各滤波器尺寸成正比的间隔采样得到的滤波响应。不同滤波器对不同的局部边缘模式作出响应。](../img/field-visual.png)

<!--en:b6ce82d4-->
受这些发现的启发，Fukushima 的神经认知机（Neocognitron）:cite:`Fukushima.1980` 将局部检测器组织成在空间上重复排布的层级结构；LeCun 及其合作者则展示了如何用反向传播端到端地训练这类架构来识别手写邮政编码 :cite:`LeCun.Boser.Denker.ea.1989,LeCun.Jackel.Bottou.ea.1995`。训练好的视觉网络在更深层甚至展现出与灵长类视觉通路高层阶段相似的表示 :cite:`Kuzovkin.Vicente.Petton.ea.2018`，不过生物学提供的是架构灵感，而非硅基计算的蓝图。

<!--en:65cf35a0-->
这类架构的核心是*卷积层*，它把一小块共享的权重核滑过图像的每个邻域。每个输出单元只依赖附近的像素，平移输入只会相应地平移输出，这就把局部性和平移等变性直接内建到了网络之中，同时将参数量削减了数个数量级。这些*卷积神经网络*（CNN）推动了 ImageNet 上的分水岭式突破 :cite:`Deng.Dong.Socher.ea.2009,Krizhevsky.Sutskever.Hinton.2012`，至今仍与视觉 Transformer（:numref:`chap_transformers`）并列为计算机视觉的基石。

<!--en:d976ee85-->
本章分三步从第一性原理推导并构建 CNN。首先，我们证明在全连接层上施加局部性与平移等变性后，卷积是唯一的线性选择（:numref:`sec_why-conv`）；接着实现二维互相关运算，通过梯度下降学习边缘检测卷积核，将卷积改写为矩阵乘法（*im2col*），并追踪堆叠层如何扩大感受野（:numref:`sec_conv_layer`）。随后，我们通过填充、步幅和空洞率（:numref:`sec_padding`）、多通道滤波器组与 $1 \times 1$ 瓶颈层（:numref:`sec_channels`）以及局部与全局汇聚（:numref:`sec_pooling`）来控制空间分辨率、视野范围和特征容量。最后，我们将这些组件组装成 LeNet（:numref:`sec_lenet`），在 Fashion-MNIST 上与多层感知机对比，检视它学到的第一层滤波器，并在像素打乱的图像上重新训练 LeNet（由对称性可知，像素打乱不会改变多层感知机的准确率），以此分离出空间归纳偏置的贡献。现代深度卷积架构将在 :numref:`chap_modern_cnn` 中展开。

<!--en:5dd576ec-->
## 资源与延伸阅读 {.unnumbered}

<!--en:a64691d2-->
以下资源配合本章各节使用，每条均注明了对应的小节。除非另有说明，所有资源均可在网上免费获取。

<!--en:f3e47eb0-->
**书籍**

<!--en:e68aa4cd-->
- [《深度学习》（Deep Learning，Goodfellow、Bengio 与 Courville 著）](https://www.deeplearningbook.org/)：免费 HTML 版；第 9 章详细阐述了稀疏交互、参数共享和等变性（:numref:`sec_why-conv`、:numref:`sec_pooling`）。

<!--en:e398d41c-->
- [《理解深度学习》（Understanding Deep Learning，Simon J. D. Prince 著）](https://udlbook.github.io/udlbook/)：免费 PDF；第 10 章配以清晰的几何图示讲解卷积、步幅、空洞率与感受野（:numref:`sec_conv_layer`、:numref:`sec_padding`）。

<!--en:2ca5481e-->
- [《神经网络与深度学习》（Neural Networks and Deep Learning，Michael Nielsen 著）](http://neuralnetworksanddeeplearning.com/chap6.html)：免费在线阅读；第 6 章从第一性原理介绍卷积层、共享权重和汇聚（:numref:`sec_conv_layer`、:numref:`sec_pooling`）。

<!--en:51311a3d-->
**课程与视频讲座**

<!--en:3911fa8a-->
- [Stanford CS231n：面向计算机视觉的深度学习](https://cs231n.github.io/convolutional-networks/)：免费讲义；“Convolutional Networks”模块（层尺寸算术、参数计数、常见层模式）是本章广受好评的在线配套资料（:numref:`sec_padding`、:numref:`sec_channels`）。

<!--en:ffafa570-->
- [Michigan EECS 498-007：面向计算机视觉的深度学习（Justin Johnson）](https://web.eecs.umich.edu/~justincj/teaching/eecs498/)：免费讲座视频，按与本章相近的节奏逐步演算卷积与汇聚的尺寸算术（:numref:`sec_conv_layer`、:numref:`sec_pooling`）。

<!--en:b24c3731-->
**教程、笔记与交互工具**

<!--en:40460908-->
- [A guide to convolution arithmetic for deep learning（深度学习卷积算术指南，Dumoulin & Visin，2016）](https://arxiv.org/abs/1603.07285)：免费论文，附带配套[动画](https://github.com/vdumoulin/conv_arithmetic)；直观展示填充、步幅、空洞率和转置卷积（:numref:`sec_padding`）。

<!--en:058c280d-->
- [CNN Explainer（Wang 等，Polo Club）](https://poloclub.github.io/cnn-explainer/)：浏览器交互式卷积网络演示，可直观检视激活值、卷积核与感受野（:numref:`sec_channels`、:numref:`sec_lenet`）。

<!--en:a492243e-->
- [Computing Receptive Fields of Convolutional Neural Networks（Araujo、Norris 与 Sim，2019，*Distill*）](https://distill.pub/2019/computing-receptive-fields/)：推导了 :numref:`sec_conv_layer` 中引入的闭式感受野公式，并涵盖带步幅与多分支情形。

<!--en:6e881d9e-->
- [Conv Nets: A Modular Perspective（Chris Olah）](https://colah.github.io/posts/2014-07-Conv-Nets-Modular/)：经典短文，帮助建立将卷积视为结构化权重共享的直觉（:numref:`sec_why-conv`）。

<!--en:f65c5934-->
- [Image Kernels Explained Visually（Victor Powell）](https://setosa.io/ev/image-kernels/)：交互式工具，可在图像上滑动手工设计的卷积核，作为 :numref:`sec_conv_layer` 的补充。

<!--en:0c736337-->
- [Feature Visualization（Olah、Mordvintsev 与 Schubert，2017，*Distill*）](https://distill.pub/2017/feature-visualization/)：可视化探索卷积网络单元响应的模式，配合 :numref:`sec_lenet` 阅读。

<!--en:d63f4e40-->
**奠基性论文**

<!--en:d85d5677-->
- [Gradient-Based Learning Applied to Document Recognition（LeCun、Bottou、Bengio 与 Haffner，1998，*Proc. IEEE*）](http://yann.lecun.com/exdb/publis/pdf/lecun-98.pdf)：免费 PDF；:numref:`sec_lenet` 背后的 LeNet-5 原始论文。

<!--en:d46d3469-->
- [Backpropagation Applied to Handwritten Zip Code Recognition（LeCun 等，1989，*Neural Computation*）](https://doi.org/10.1162/neco.1989.1.4.541)：首个使用反向传播端到端训练的卷积网络（需付费订阅）（:numref:`sec_lenet`）。

<!--en:9410a7b8-->
- [Neocognitron（Fukushima，1980，*Biological Cybernetics*）](https://doi.org/10.1007/BF00344251)：反向传播之前的先驱架构，交替堆叠卷积与汇聚阶段（需付费订阅）（:numref:`sec_pooling`）。

<!--en:fe39f3f3-->
- [Receptive fields, binocular interaction and functional architecture in the cat's visual cortex（Hubel & Wiesel，1962，*J. Physiology*）](https://pmc.ncbi.nlm.nih.gov/articles/PMC1359523/)：免费（PMC）；局部感受野与层级特征检测的生物学渊源（:numref:`sec_why-conv`）。

<!--en:49541e54-->
卷积神经网络：感知几何结构的视觉层<br>**局部性 · 平移等变性 · 互相关 · 填充 · 通道 · 汇聚 · LeNet**

<!--en:67402ace-->
::: {.slide title="展平图像会破坏空间几何结构"}

<!--en:ae166c83-->
[动机与归纳偏置]{.kicker}

<!--en:d1c67e2f-->
- **排列盲区**：用同一个固定排列打乱 Fashion-MNIST 的全部 784 个像素后，多层感知机的准确率保持不变（$\approx 87\%$）。

<!--en:874a0bc3-->
- **大规模下的参数爆炸**：100 万像素 RGB 全连接层需要 $(3 \times 10^6)^2 = 9 \times 10^{12}$ 个权重（`float32` 下占 **36 TB**）。

<!--en:bdbc2d1f-->
- **几何先验**：施加**局部性**与**平移等变性**，可将数万亿权重压缩为仅含几百个参数的共享卷积核。

<!--en:c2ffd101-->
::: {.slide title="生物视觉与硅基视觉中的感受野"}

<!--en:3ae29bb0-->
[从视觉皮层到卷积网络]{.kicker}

<!--en:49025cdd-->
Hubel 和 Wiesel 发现早期视觉皮层神经元对局部*感受野*内的定向边缘作出响应，这启发了扫过整个空间的层级滤波器组：

<!--en:02cc4043-->
- **局部滤波器组（从左 $\to$ 右）**：六个定向边缘滤波器与自然图像卷积后，生成稀疏的激活图，突出不同方向和尺度上的局部轮廓。

<!--en:1169bf6b-->
- **端到端学习**：卷积神经网络（CNN）无需手工设计滤波器组，而是通过反向传播同时学习所有层的卷积核权重。

<!--en:39d2dfa9-->
::: {.slide title="第 §{num:chap_cnn} 章的数学与架构路线图"}

<!--en:00be04d1-->
[本章架构]{.kicker}

<!--en:6e6c72e3-->
- **§§{sec_why-conv}–§{num:sec_conv_layer}（对称性与卷积层）**：平移等变性与局部性导出二维互相关 $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$，通过 `im2col` GEMM 执行。

<!--en:e2d5e914-->
- **§§{sec_padding}–§{num:sec_channels}（几何与通道）**：填充 $p$、步幅 $s$、空洞率 $d$、四维滤波器组 $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$ 及 $1 \times 1$ 瓶颈层。

<!--en:67976edf-->
- **§§{sec_pooling}–§{num:sec_lenet}（汇聚与 LeNet）**：无参数汇聚以及与多层感知机对比的 LeNet 端到端验证。

<!--en:d8bc79ea-->
::: {.slide title="第 §{num:chap_cnn} 章核心量化基准"}

<!--en:418d9f93-->
[定量锚点]{.kicker}

<!--en:f9c20798-->
- **分辨率无关的权重**：$3 \times 3$ 的 RGB 到 64 通道输入层在任意分辨率下都只用 $1{,}792$ 个参数；$1 \times 1$ 瓶颈层可将深层 $3 \times 3$ 卷积开销降低 $8.5\times$。

<!--en:f4667bb8-->
- **几何覆盖与平移容错**：步幅 $(2,2,1)$ 或空洞率 $(1,2,4)$ 将 3 层感受野从 $r=7$ 翻倍至 $r=15$；$2 \times 2$ 汇聚可吸收 $50\%$ 的 1 像素平移。

<!--en:e3569e2a-->
- **LeNet 资源分配**：卷积层仅占 $4.2\%$ 的权重，却承担了 $85.9\%$ 的乘加运算（MAC）。

<!--en:2caa5954-->
::: {.slide title="概念自测与本章学习策略"}

<!--en:6a3f295c-->
[检验与综合]{.kicker}

<!--en:3ed99e5d-->
- **1. 分辨率缩放（$224^2 \to 448^2$）**：当图像高和宽各翻倍时，参数量、乘加运算量和激活内存如何变化？

<!--en:81f49b72-->
- **2. 归纳偏置检验**：为什么 CNN 在自然图像上胜过 MLP，但在固定随机像素排列下会失去这一优势？

<!--en:e6db9f74-->
- **答案**：参数量保持 **$1\times$**（由 $c_\textrm{o}, c_\textrm{i}, k$ 决定），乘加运算量与激活内存随面积 $H \times W$ 增长 **$4\times$**。打乱像素破坏了二维局部性。
