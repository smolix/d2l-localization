<!--en:d1b764e3-->
# 高效卷积网络

<!--en:a3a1ebfa-->
迄今研究的架构都是为数据中心 GPU 冲击学术准确率榜单而设计的。然而在实际部署中，大量卷积网络运行在智能手机、智能摄像头、自动驾驶汽车和嵌入式开发板上，延迟、显存占用与电池功耗都是硬性预算：超出预算的模型无论基准准确率多高都无法上线。设想一部手机需要实时对摄像头画面分类。VGG-16 处理单张 $224 \times 224$ 图像就要执行 153 亿次乘加，按每秒 30 帧算就是每秒 4600 亿次乘加，而其 1.38 亿个单精度参数还要和设备上所有其他应用争抢 550 MB 内存。我们如何将卷积网络的开销缩减一个数量级？又会付出怎样的准确率代价？

<!--en:c3fd22ce-->
本节我们探讨高效卷积网络设计的三大核心思想。*分解*（factorization）把每层稠密卷积拆解为轻量的逐通道空间滤波器与 $1 \times 1$ 通道混合器。*缩放与搜索*（scaling and search）先固定强健的构建块，再系统优化各阶段的深度、宽度和输入分辨率。*结构重参数化*（structural re-parameterization）在训练时使用易于优化的多分支架构，部署前再把各分支代数融合为单层高速卷积。在此过程中，我们将从准确率与挂钟时间两个维度直接基准测试分解技术——并揭示一个发人深省的教训：理论乘加次数很少能反映真实速度全貌，而且分解能否胜过单纯缩窄稠密模型，高度取决于任务规模。

<!--en:df769c4e-->
## 深度可分离网络

<!--en:76f7fabc-->
由于稠密空间卷积吞噬了卷积网络绝大部分算术量，通往高效的最直接路径就是分解卷积层本身。

<!--en:03abecf8-->
### 深度可分离卷积

<!--en:0423d65d-->
标准稠密卷积的开销随 $c_\textrm{i} c_\textrm{o}$ 缩放，因为每个输出通道都通过专属空间滤波器读取每一个输入通道。在 :numref:`subsec_resnext` 中，ResNeXt 的分组卷积通过将通道划分为 $g$ 个互不相交的分组打破了这种全对全耦合，将每个输出组限制在对应的输入组上，使权重与乘加运算量双双除以 $g$。如 :numref:`fig_conv_groups` 所示，分组将稠密的通道连接矩阵变成了块对角结构。

<!--en:644d83f5-->
![8 个输入通道与 8 个输出通道时，每个输出通道所读取的输入通道。每个阴影单元格代表一个 $k_\textrm{h}\times k_\textrm{w}$ 卷积核；分成 $g$ 组后仅保留其中的 $1/g$。](../img/conv-groups.svg)

<!--en:768dd916-->
现在把分组推向极致：令 $g = c_\textrm{i} = c_\textrm{o}$，每个分组只含单个通道。这种*深度卷积*（depthwise convolution）对每个输入通道独立施加一个 $k\times k$ 空间滤波器，完全不做跨通道混合——恰好与 :numref:`subsec_1x1` 中只做逐像素通道混合、不做空间交互的 $1\times 1$ 卷积互补。将深度 $k\times k$ 卷积与*逐点*（pointwise）$1\times 1$ 卷积串联，就用两个廉价步骤同时恢复了空间滤波与通道混合，构成*深度可分离卷积*（depthwise-separable convolution）:cite:`chollet2017xception,howard2017mobilenet`。:numref:`fig_conv_depthwise` 将这一两阶段分解与它所替代的稠密卷积并排对比。

<!--en:67555a41-->
![3 个输入通道、3 个输出通道与 $3\times 3$ 卷积核。上：稠密卷积，每个输出通道用各自的一组卷积核读取全部输入通道。下：深度卷积对每个通道分别滤波一次供所有输出通道共用，逐点卷积再用每个输出通道一组 $1\times 1$ 卷积核混合各通道。](../img/arch-conv-depthwise.svg)

<!--en:43a201dd-->
下面量化节省幅度。对于 $h\times w$ 输出与 $k\times k$ 卷积核，稠密卷积需要 $hw\cdot c_\textrm{i} c_\textrm{o} k^2$ 次乘加，而深度可分离组合只需 $hw\cdot c_\textrm{i} k^2$ 次空间滤波乘加外加 $hw\cdot c_\textrm{i} c_\textrm{o}$ 次逐点混合乘加。两者之比为

<!--en:b265e527-->
参数量之比完全相同。在 :numref:`fig_conv_depthwise`（$c_\textrm{i} = c_\textrm{o} = k = 3$）中，稠密层使用 $3 \cdot 27 = 81$ 个权重，可分离组合仅用 $27 + 9 = 36$ 个（比值 $1/3 + 1/9 = 4/9$）。每增加一个输出通道，稠密层需新增 27 个权重，而可分离层只需 3 个。一旦 $c_\textrm{o}$ 较大且 $k = 3$，该比值趋近 $1/9$：权重与算术量双双降至原来的约九分之一。

<!--en:363f2411-->
当然，这种节省并非免费——它来自对有效滤波器张量的结构约束。由于可分离组合先对输入通道 $c$ 施加单一空间滤波器 $\mathbf{D}_c$，再以标量逐点权重 $P_{o,c}$ 线性组合这些滤波后的特征图，它等价于把稠密卷积的核强行约束为分解形式 $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$。所有输出通道在输入通道 $c$ 上必须共享同一个空间滤波器（至多相差一个标量倍数），而稠密卷积可以为每对 $(o, c)$ 学习任意独立的 $k\times k$ 滤波器。高效网络接受这种秩 1 约束，把省下来的预算重新投入更深或更宽的阶段。

<!--en:d08249f7-->
我们在代码中验证将 128 通道映射到 128 通道的无偏置 $3\times 3$ 层的参数比，:eqref:`eq_depthwise_sep_ratio` 预测的缩减因子为 $(1/128 + 1/9)^{-1} \approx 8.4$。

<!--en:d3afba07-->
Keras 层接收通道在后的输入，因此下文 `X` 的形状为 $(1, 32, 32, c_\textrm{i})$。

<!--en:b1dd828c-->
Flax 层接收通道在后的输入，因此下文 `X` 的形状为 $(1, 32, 32, c_\textrm{i})$。

<!--en:9f0aa01c-->
稠密层使用 147,456 个权重，可分离组合仅用 17,536 个——精确缩减 $8.4\times$。

<!--en:55a23717-->
在 Gluon 中，`groups=c_i` 将 `nn.Conv2D` 变为深度卷积。

<!--en:46aab459-->
在 PyTorch 中，`groups=c_i` 将 `nn.Conv2d` 变为深度卷积；任何同时整除输入输出通道数的 `groups` 都会得到分组卷积。

<!--en:02da8b14-->
Keras 提供独立的 `DepthwiseConv2D` 层；分组卷积则使用 `Conv2D` 的 `groups` 参数。

<!--en:87f5ad0a-->
在 Flax 中，`feature_group_count=c_i` 将 `nnx.Conv` 变为深度卷积，它即分组数 $g$。

<!--en:692d2590-->
### MobileNet

<!--en:2e418b6b-->
*MobileNet* :cite:`howard2017mobilenet` 将深度可分离卷积扩展为完整的移动端骨干网络。在单层稠密输入主干卷积之后，每一层都使用 :numref:`fig_dws_block` 的构建块：一层深度 $3 \times 3$ 卷积接一层逐点 $1 \times 1$ 卷积，各自配以批量规范化与 ReLU。空间下采样直接由步幅为 2 的深度卷积完成（省去独立汇聚层），末端采用 NiN 的全局平均汇聚与单层线性层（:numref:`sec_nin`）。它在 ImageNet 上的回报十分惊人：MobileNet 仅用 5.7 亿次乘加和 420 万参数，就逼近 VGG-16 一个百分点以内（top-1 准确率 70.6% 对比 71.5%）——算术量减少 $27\times$，参数量减少 $33\times$。

<!--en:7d025d59-->
![从 $c_\textrm{i}$ 通道到 $c_\textrm{o}$ 通道的深度可分离块。深度 $3 \times 3$ 卷积分别对每个输入通道滤波；逐点 $1 \times 1$ 卷积在每个位置混合各通道；每层卷积后接批量规范化与 ReLU。](../img/arch-dws-block.svg)

<!--en:4e6314e8-->
### 倒置瓶颈

<!--en:8f1af9d0-->
回想经典的 ResNet 或 ResNeXt 瓶颈块（:numref:`subsec_resnext`）会在空间滤波前*压缩*通道：先用 $1 \times 1$ 层把宽表示压进窄子空间，使昂贵的稠密 $3 \times 3$ 卷积保持可控，再用第二层 $1 \times 1$ 扩展回去。然而当 $3 \times 3$ 层变成*深度*卷积时，这套逻辑彻底反转：深度卷积即便在宽特征图上也开销低廉，而且由于每个通道只学一个空间滤波器，它反而在高宽度下获益更大。

<!--en:a8fa9a28-->
因此，*MobileNetV2* :cite:`sandler2018mobilenetv2` 将瓶颈*倒置*了过来。残差主干保持很窄（例如 24 通道）；进入块内，先用 $1 \times 1$ 扩展六倍至 144 通道，再用深度 $3 \times 3$ 卷积在扩展空间中滤波，最后用线性 $1 \times 1$ 投影压缩回 24 通道。关键在于，最后一层投影省略了 ReLU：在极窄瓶颈上施加 ReLU 会将负坐标置零，永久丢弃后续层无法恢复的信息。:numref:`fig_inverted_bottleneck` 将标准瓶颈与倒置瓶颈并排对比。

<!--en:e017f202-->
![ResNet 瓶颈块（左）与 MobileNetV2 倒置瓶颈（右）；输入位于底部。标准瓶颈先将 256 通道压至 64 以执行稠密 $3 \times 3$ 卷积再扩回。倒置瓶颈先将 24 通道扩至 144 以执行每通道一个滤波器的深度 $3 \times 3$ 卷积，再不经 ReLU 投影回 24 通道；残差连接连接窄端。](../img/arch-inverted-bottleneck.svg)

<!--en:9fe940b3-->
由于残差快捷连接连通的是窄端而非宽内部，块与块之间在内存中只需驻留紧凑张量——这对激活内存常常比存放权重的闪存更紧张的移动处理器来说是一大胜利。我们将在 ConvNeXt（:numref:`sec_convnext`）中再次见到这种完全相同的倒置瓶颈几何结构（只是把更大的 $7 \times 7$ 深度卷积核移到了前端）。

<!--en:2137ad92-->
### 迷你 MobileNet

<!--en:92cf26f6-->
为了在 Fashion-MNIST 上亲身检验深度可分离分解，我们采用 :numref:`fig_dws_block` 的简洁块构建一个紧凑的 MobileNetV1 风格网络，使分解本身成为焦点。由于每层卷积后都接批量规范化，所有卷积层均省略偏置，且所有卷积和线性权重采用 He 初始化（:numref:`sec_numerical_stability`）。

<!--en:27895821-->
与 VGG（:numref:`sec_vgg`）一样，整个架构简洁地表示为一组 `(out_channels, stride)` 对列表。步幅 2 的 $3 \times 3$ 输入主干将单通道输入提升到半分辨率的 32 通道；七个深度可分离块随后三次将通道翻倍并将空间分辨率减半；最后由全局平均汇聚加线性分类头输出十个类别 logit。

<!--en:2ce722e9-->
这里我们还把优化器升级为动量 0.9 的 SGD，它对过去梯度累积指数加权移动平均，使同等学习率下的有效步长可达朴素 SGD 的十倍（:numref:`sec_momentum`）。由于优化器不同，切勿将此处的原始准确率直接与 :numref:`sec_resnet` 中的朴素 SGD ResNet-18 运行相比。和之前一样，学习率在 `num_steps` 个训练步（10 轮共 4,690 个小批量）内沿半余弦平滑退火至零（:numref:`sec_alexnet`），此处使用各框架内置的不带预热的余弦调度器。

<!--en:ba2d0b68-->
下面统计 `MiniMobileNet` 的可训练参数量并与稠密对应版本对比；我们将 `num_params` 存入 `d2l` 供后续小节复用。

<!--en:3fc40ed4-->
`MiniMobileNet` 包含 542,474 个可训练参数。如果把每个可分离块换成相同宽度间的普通稠密 $3 \times 3$ 卷积，仅这七个块就需要 $9 \sum_l c_{\textrm{i},l}\, c_{\textrm{o},l} = 4{,}663{,}296$ 个权重——是可分离层 530,528 个权重的 $8.8\times$，随着通道宽度达到 512，已逼近渐近的 $9\times$ 上限。

<!--en:99381c15-->
### 算术量、准确率与耗时

<!--en:e9057bcb-->
分解究竟牺牲了多少准确率，又换来了多少真实挂钟加速？为此，我们先构造与 `MiniMobileNet` *参数量*匹配的稠密 VGG 风格网络 `VGGSmall`（:numref:`sec_vgg`）。由于每层稠密 $3 \times 3$ 卷积的权重数大约是可分离块的九倍，匹配参数预算将 `VGGSmall` 限制在 128 通道，而 `MiniMobileNet` 可达 512 通道。两个模型共享批量规范化、He 初始化、全局平均汇聚头和完全相同的训练调度。留意匹配参数量会让层类型与通道宽度同时变化。

<!--en:42b473c7-->
启动训练前，先精确核算在 $96 \times 96$ 输入上的乘加次数。在“same”填充与步幅 $s$ 下，$h \times h$ 输入映射到边长 $\lceil h/s \rceil$，含 $g$ 组的分组 $k \times k$ 卷积每个输出元素耗费 $k^2 c_\textrm{i} / g$ 次乘加。

<!--en:9bb59df6-->
尽管参数量相当，`VGGSmall` 每张图像执行 3.85 亿次乘加，而 `MiniMobileNet` 仅需 5000 万次——算术量少了 $7.7\times$。这一差距反映了两个模型*把权重放在哪儿*：`VGGSmall` 在高分辨率 $96 \times 96$ 到 $24 \times 24$ 特征图上施加稠密滤波器，而 `MiniMobileNet` 近四分之三的权重集中在作用于微小 $6 \times 6$ 网格的最后两层逐点卷积中。

<!--en:f0b54cc4-->
然而在边缘硬件上，决定性的比较是*同等算术量*。为了把 `VGGSmall` 压到与 `MiniMobileNet` 相当的 5000 万次乘加，我们将每个通道数除以约 2.8 至 `(11, 23, 46, 46)`（即上文的 `narrow`），只剩 76,000 个参数——仅为 `MiniMobileNet` 权重数的七分之一。下面我们在 $96 \times 96$ Fashion-MNIST 上训练全部三个模型共 10 轮。

<!--en:5877a09f-->
运算次数衡量的是算术量，而非实际耗时。为了观察乘加次数如何转化为真实延迟，我们在 GPU 上以批量 128 对推理前向传播做基准测试——先预热一次，并在读取挂钟前同步设备（:numref:`subsec_async_dispatch`）。

<!--en:65b3d15b-->
:numref:`tab_dws_vs_dense` 汇总了三个模型在多次重复运行下的结果，给出验证准确率以及以 `MiniMobileNet` 为基准归一化的前向传播延迟比。

<!--en:afc4bc70-->
: Mini-MobileNet 与参数量相近的稠密 VGG 风格网络及乘加运算量相近的窄版本对比（$96 \times 96$ Fashion-MNIST，10 轮；多次重复运行的验证准确率与前向传播耗时比）。

<!--en:3f3239aa-->
| 模型 | 参数量 | 乘加运算量 | 验证准确率 | 前向耗时 |

<!--en:5accfe08-->
| Mini-MobileNet | 542,474 | 5030 万 | 91–92% | 1 |

<!--en:84a10f56-->
| VGG 风格 | 583,594 | 3.849 亿 | 93.5–94% | 2–3.5 |

<!--en:e0caa43a-->
| VGG 风格（窄版） | 75,854 | 4910 万 | 93% | 0.5–0.8 |

<!--en:a54a2084-->
从 :numref:`tab_dws_vs_dense` 可以看出三条清晰教训：

<!--en:47dec844-->
1. **参数量相等不等于计算量相等**：在约 55 万参数下，`VGGSmall` 领先 `MiniMobileNet` 约 2 个百分点，同时执行了多 $7.7\times$ 的乘加（首阶段保持 $96 \times 96$ 全分辨率，且学习无约束稠密卷积核）。

<!--en:350d827e-->
2. **在小数据集上同等算术量下，缩窄胜过分解**：把 `VGGSmall` 缩减到 5000 万次乘加（`VGG-style, narrow`，7.6 万参数）不仅准确率领先 `MiniMobileNet` 约 1 个百分点，*而且*跑得更快。由 :eqref:`eq_depthwise_sep_ratio` 可知，深度分解在通道很宽时回报最大（$c = 11$ 时仅省 $5\times$，$c = 512$ 时近 $9\times$）；10 分类 Fashion-MNIST 在窄稠密层里绰绰有余，而 1,000 分类 ImageNet 需要宽阶段，一味缩窄稠密网络会令容量捉襟见肘。

<!--en:1e9eb4dd-->
3. **乘加次数是 GPU 挂钟延迟的弱代理指标**：算术量减少 $7.7\times$ 仅换来 $2\text{--}3.5\times$ 加速，因为稠密 $3 \times 3$ 层每次读取输入能执行 $9c_\textrm{o}$ 次乘加（高算术强度），而深度 $3 \times 3$ 层每次读取输入只做 9 次乘加，使 GPU 陷入访存带宽受限。

<!--en:cd448cb3-->
## 缩放与搜索

<!--en:a3ca54f7-->
MobileNet 固定了高效构建块并手工挑选各阶段宽度。随之而来有两个自然问题：当更多算力可用时，应如何放大基础架构？自动优化能否比人工试错更好地选择各阶段的宽度、深度与分辨率？

<!--en:af2c2a66-->
### 复合缩放

<!--en:be09a483-->
核算计算量立刻就能理清缩放问题：卷积网络的算术量随深度线性增长，随通道宽度呈二次方增长（经由 $c_\textrm{i} c_\textrm{o}$），随输入分辨率也呈二次方增长（经由 $hw$）。单推任一维度都会迅速遭遇边际收益递减——在微小缩略图上堆极深模型缺乏可供分析的细节，而高分辨率图像需要更多层以使感受野覆盖大型物体。*复合缩放*（compound scaling）:cite:`tan2019efficientnet` 同步缩放全部三个维度：每进一级，深度乘 1.2、宽度乘 1.1、分辨率乘 1.15，总计算量大约翻倍（$1.2 \cdot 1.1^2 \cdot 1.15^2 \approx 1.92$）。现在只需一个整数旋钮就能生成整个家族：进三级即得到深度 $1.7\times$、宽度 $1.3\times$、图像尺寸 $1.5\times$、总计算量约 $7\times$ 的网络。

<!--en:2c425c8f-->
### 架构搜索

<!--en:147c0036-->
为了设计基础网络本身，EfficientNet 在倒置瓶颈块堆叠上使用*神经架构搜索*（neural architecture search，NAS），优化平衡准确率与乘加次数的目标。正如上文 GPU 计时基准刚刚展示的，优化理论乘加次数可能误导真实硬件。*EfficientNetV2* :cite:`tan2021efficientnetv2` 在搜索目标中用实测训练速度与参数量取代了乘加次数；值得注意的是，搜索自动把早期高分辨率阶段的深度卷积块换成了标准稠密 $3 \times 3$ 卷积——尽管算术量更高，它们在加速器上反而跑得更快。在这两代工作中，都是人类工程师设计核心原语，而自动搜索负责跨阶段分配宽度、深度与分辨率。

<!--en:64310170-->
### 挤压与激励门控

<!--en:41fc5d22-->
EfficientNet 搜索出的倒置瓶颈块在深度卷积之后紧接一个额外的轻量模块：*挤压与激励*（squeeze-and-excitation，SE）门控 :cite:`Hu.Shen.Sun.2018`。卷积只在局部空间窗口内聚合信息，而 SE 门控让网络能够利用整图全局上下文动态重加权各个特征通道。它先通过全局平均汇聚将 $c$ 个通道各自*挤压*为单个标量，再将该 $c$ 维摘要送入微型两层瓶颈 MLP（隐藏宽度 $c/r$ 配 ReLU，输出宽度 $c$ 配 sigmoid，即*激励*），最后用预测出的 $(0, 1)$ 门控值缩放特征图的每个通道。在压缩比 $r$ 下，该 MLP 仅增约 $2c^2/r$ 个参数，且每张图像只在单个向量而非每个像素上运行，算术开销微不足道。从概念上看，SE 充当了一种简洁的通道注意力机制——预示了 :numref:`chap_attention` 中的通用注意力层。

<!--en:b40dde8f-->
由于 SE 门控以近乎零计算开销带来稳定的准确率提升，它遍布 MobileNetV3 与 RegNetY（:numref:`sec_cnn-design`，其中练习 :exref:`ex_cnn-design-regnety` 为 RegNet 加入 SE）。实现 SE 块只需寥寥数行：全局汇聚、两层线性层与按通道重缩放。

<!--en:d04b00ef-->
取 $c = 32$、$r = 4$ 时，SE 模块仅增加 $2 \cdot 32^2 / 4 = 512$ 个权重和 40 个偏置，同时完全保持张量形状不变，可无缝插入任意块中。

<!--en:3816b7ca-->
## 结构重参数化

<!--en:f5df6932-->
### RepVGG 块

<!--en:a63a231f-->
ResNet（:numref:`sec_resnet`）证明带快捷路径的多分支块远比普通串行堆叠容易优化。然而在推理时，并行分支带来实打实的系统开销：每条分支都必须单独启动，并在求和点之前同时驻留内存，拉低硬件利用率。相比之下，普通的 $3 \times 3$ 卷积串行堆叠对加速器最友好——每层一个高度优化的稠密计算内核，只需一个活跃激活缓冲区。*RepVGG* :cite:`ding2021repvgg` 通过解耦训练拓扑与推理拓扑鱼与熊掌兼得。训练期间，每层在 ReLU 前累加三条并行分支：一层 $3 \times 3$ 卷积、一层 $1 \times 1$ 卷积和一条恒等路径，各自配有独立的批量规范化（:numref:`fig_repvgg_reparam`）。训练结束后，每条分支对输入都是纯线性的，因此三者可代数*融合为单层 $3 \times 3$ 卷积*，计算完全相同的函数。我们训练多分支残差网络，部署高速普通 VGG 堆叠。

<!--en:224c6169-->
![结构重参数化。训练时，每个 RepVGG 层累加三条分支——$3 \times 3$ 卷积、$1 \times 1$ 卷积与恒等路径，各自带批量规范化。推理时，各分支折叠为一个带偏置的 $3 \times 3$ 卷积；两个网络计算完全相同的函数。](../img/arch-repvgg-reparam.svg)

<!--en:0eb460b2-->
### 融合各分支

<!--en:cb473a65-->
将全部三条分支坍缩为一层卷积只需三步简单的线性代数。首先，推理模式下的批量规范化是固定的逐通道仿射映射——减去滑动均值 $\mu_o$，除以 $\sqrt{\sigma_o^2 + \epsilon}$，乘以 $\gamma_o$，再加上 $\beta_o$。将这一仿射映射直接吸收到前置卷积（卷积核 $\mathbf{W}$、偏置 $b_o$，按输出通道 $o$ 索引）中，即得等价的融合卷积核与偏置：

<!--en:cde7613e-->
每个输出通道的卷积核只需按其规范化因子缩放，融合偏置则吸收所有与输入无关的偏移（例如 $\gamma_o = 2$、$\sigma_o^2 + \epsilon = 16$、$\mu_o = 1$、$\beta_o = 1$、$b_o = 0$ 给出 $\hat{\mathbf{W}}_o = \mathbf{W}_o / 2$ 与 $\hat{b}_o = 1 - 0.5 = 0.5$）。由于 `RepVGGBlock` 的卷积不含偏置，下文 `fuse_bn` 实现 $b_o = 0$ 情形。注意 BN 折叠完全通用，推理编译器会对任意 `Conv + BN` 组合常规执行该优化。

<!--en:3a411048-->
其次，将其余两条分支写成 $3 \times 3$ 卷积：$1 \times 1$ 卷积核只需在中心周围补一圈零即可变成 $3 \times 3$ 卷积核；恒等映射则是仅在 $i = o$ 的中心抽头处为 1、其余各处均为 0 的 $3 \times 3$ 卷积核 $\mathbf{W}^{\textrm{id}}_{o,i}$。第三，由卷积线性性可知，在同一输入上累加三条并行卷积的输出，完全等价于单层卷积——其卷积核为三个折叠卷积核之和，偏置为三个折叠偏置之和（:numref:`fig_repvgg_kernels`）。

<!--en:888fb74f-->
![批量规范化折叠进各分支后，某个输出通道 $o$ 作用于输入通道 $i = o$ 的各卷积核（示意值；折叠后恒等核的中心元素为 $\gamma_o/\sqrt{\sigma_o^2+\epsilon}$ 而非 1）。补零的 $1 \times 1$ 核与恒等核仅在中心非零，因此融合核仅在中心处不同于 $3 \times 3$ 分支。对于 $i \neq o$，恒等核为零。](../img/arch-repvgg-kernels.svg)

<!--en:2359a2f7-->
由于融合依赖推理模式下的滑动统计量，我们严格测试 `fuse_block`：先让若干训练小批量（均值 1、标准差

<!--en:eefd35e9-->
2) 通过 `RepVGGBlock`，使其滑动统计量偏离 0 和 1，再随机化 $\gamma_o$ 和 $\beta_o$ 以触发 :eqref:`eq_bn_fold` 的每一项，最后在新数据上比较推理模式下多分支块与单层融合卷积之间的最大绝对偏差。

<!--en:bb4f4ead-->
TensorFlow 在较新的 NVIDIA GPU 上默认以低精度 TF32 格式运行 float32 卷积（:numref:`sec_numerics`）。我们关闭 TF32，以确保检验衡量的是融合本身而非卷积舍入误差。

<!--en:1dc72969-->
最大偏差在 $10^{-6}$ 量级（纯单精度浮点舍入），证实了精确的函数等价性。尽管权重数只少了十分之一（从 $10c^2$ 降至 $9c^2$），运行时执行却大幅简化：一层稠密卷积与一个活跃激活张量，取代了两层卷积、三次规范化、两次加法与三个并发特征缓冲区。

<!--en:29e6fc49-->
### 融合后的量化

<!--en:d7545c91-->
实际部署还会暴露一处精确浮点代数看不见的隐患。为节省能耗与访存带宽，边缘加速器广泛将权重和激活值量化为 8 位整数，把每个张量的动态范围映射到仅 256 个均匀刻度上。由于 RepVGG 的融合卷积核把三条各自独立批量规范化的分支相加，而它们折叠后的尺度可能相差数个数量级，融合后的权重与激活值往往出现重尾动态范围，256 个离散刻度难以表示。后果可能是灾难性的：朴素训练后 8 位量化会让融合后的 RepVGG-B0 在 ImageNet 上从 75.1% 暴跌至 40.2% top-1 准确率，而标准 ResNet 仅损失不到一个百分点 :cite:`chu2024qarepvgg`。训练期间正则化各分支尺度可化解该问题，但也留下一条重要工程教训：FP32 下的精确代数等价并不保证低精度量化下的等价。

<!--en:30ac03ff-->
## 小结

<!--en:50fe9e47-->
高效卷积网络将延迟、内存与能耗提升到与准确率并列的首要设计目标。深度可分离卷积把空间滤波与通道混合解耦，将层开销压至稠密卷积的 $1/c_\textrm{o} + 1/k^2$，而 MobileNetV2 的倒置瓶颈保持残差主干细窄以最小化峰值激活内存。在 Fashion-MNIST 上，`MiniMobileNet` 以少 $7.7\times$ 的乘加运算量落后同参数量稠密网络约两个百分点，但在 GPU 上仅快 $2\text{--}3.5\times$，因为低算术强度的深度卷积层受限于访存带宽；此外，在这一小任务上，将稠密网络缩窄至相同算术预算在准确率与速度上双双胜过 `MiniMobileNet`。在层分解之外，复合缩放与延迟感知架构搜索跨阶段分配深度、宽度和分辨率，挤压与激励门控以可忽略的算术开销引入全局通道重加权，而结构重参数化则训练多分支块并在推理时折叠为高速普通卷积（融合后量化需格外留心）。在考察了手工效率优化与单模型搜索之后，接下来我们转向训练方案、系统化的 ResNet 现代化，以及总体级架构设计空间。

<!--en:2294243a-->
## 练习

<!--en:0e537f07-->
1. **分组间的通道混洗（ShuffleNet）**。● 无需稠密 $1 \times 1$ 权重也能混合分组卷积 :cite:`Zhang.Zhou.Lin.ea.2018`。在一层分组 $k \times k$ 卷积（$c_\textrm{i} \to c_\textrm{o}$ 通道，$g$ 组）之后，对 $c_\textrm{o}$ 个中间通道施加固定排列，再接第二层分组卷积（$c_\textrm{o} \to c_\textrm{o}$，$g$ 组）。找出 $g$ 和 $c_\textrm{o}$ 满足何种条件时，存在一个排列使第二层的每个输出通道都依赖全部 $c_\textrm{i}$ 个输入通道，并显式构造该排列。

<!--en:b8d1a2e9-->
1. [code] **宽度乘子**。为 `MiniMobileNet` 添加宽度乘子 $m$，将每个阶段的通道数按 $m$ 缩放 :cite:`howard2017mobilenet`。预测参数量与乘加运算量如何随 $m$ 缩放，并用 `num_params` 和 `mobilenet_macs` 在 $m = 0.5$ 处验证你的预测。
   :exlabel:`ex_efficient-convnets-width-multiplier`

<!--en:25356823-->
1. [code] **带偏置的批量规范化折叠**。利用 :eqref:`eq_bn_fold` 将 `fuse_bn` 扩展到带有非零偏置 $b_o$ 的前置卷积，并在数值上验证推理模式下的 `Conv + BN` 组合与单层折叠卷积吻合至 $10^{-6}$ 以内。为什么当批量规范化运行在*训练*模式时，不存在任何固定卷积核与偏置能复现 `Conv + BN` 的输出？

<!--en:9393b933-->
1. [code] **MobileNetV2 倒置瓶颈**。● MobileNetV2 :cite:`sandler2018mobilenetv2` 将 :numref:`fig_dws_block` 的块替换为倒置瓶颈：因子 $t = 6$ 的 $1 \times 1$ 扩展、深度 $3 \times 3$ 卷积、*线性* $1 \times 1$ 投影（无 ReLU），以及输入输出形状匹配时的残差快捷连接。
    1. 实现 $t = 6$ 的倒置瓶颈块并替换 `MiniMobileNet` 中的块，选择各阶段宽度使总参数量保持在 542,474 附近。在 :numref:`tab_dws_vs_dense` 的设置下训练它，并将验证准确率与前向延迟与 `MiniMobileNet` 比较。
    1. 在末层 $1 \times 1$ 投影后加上 ReLU，将线性版与 ReLU 版各训练三次，检查在该规模下线性投影是否优于 ReLU 投影。
    1. 针对 $96 \times 96$ 输入，列表统计每个块的输入、输出和扩展后内部张量的元素数。解释为什么将扩展与深度滤波逐通道融合或分块执行的推理引擎，根本无需在内存中完整物化扩展后的张量。

<!--en:0ed4abbf-->
1. [code] **算术强度与批量大小**。● `MiniMobileNet` 的乘加次数比 `VGGSmall` 少 $7.7\times$，但在 :numref:`tab_dws_vs_dense` 中其 GPU 前向传播仅快 $2\text{--}3.5\times$。
    1. 将一层的算术强度定义为其乘加次数除以读写张量元素总数（权重 + 输入激活值 + 输出激活值）。计算 `MiniMobileNet` 每个阶段中深度卷积、逐点卷积以及等价稠密 $3 \times 3$ 卷积的算术强度。深度卷积在哪些阶段算术强度最低？这如何解释 EfficientNetV2 :cite:`tan2021efficientnetv2` 用稠密卷积替换早期深度阶段的做法？
    1. 在批量大小 $B \in \{1, 16, 128, 512\}$ 上测量 `MiniMobileNet` 与 `VGGSmall` 的 `forward_ms`，绘制单图延迟随 $B$ 的变化曲线。两者的速度比如何随 $B$ 变化？为什么？

<!--en:a8076f23-->
1. [code] **训练与量化 RepVGG 块**。● 既然三分支 `RepVGGBlock` 在推理时会融合为单个 $3 \times 3$ 卷积，为什么还要这样训练？
    1. 扩展 `RepVGGBlock` 与 `fuse_block` 以支持改变通道宽度的步幅 2 下采样块（当输入输出形状不同时仅保留 $3 \times 3$ 和 $1 \times 1$ 分支 :cite:`ding2021repvgg`）。用 `RepVGGBlock` 构建小型卷积网络，并构造一个训练期仅保留单条 $3 \times 3$ 分支的配对普通卷积网络。在 Fashion-MNIST 上训练两者，比较收敛表现，并验证融合训练好的 RepVGG 网络不会改变其验证准确率。
    1. 用 `fuse_bn` 折叠普通网络的批量规范化，再用对称逐张量缩放（$\hat{w} = s \cdot \mathrm{round}(w / s)$，其中 $s = \max |w| / 127$）将两个部署网络的权重均量化为 8 位整数。比较融合 RepVGG 网络与普通网络的准确率跌幅，并联系 :citet:`chu2024qarepvgg` 的权重分布分析加以解释。

<!--en:2733dd2c-->
[讨论](https://d2l.discourse.group/t/36760)

<!--en:1b9d3dea-->
高效卷积网络<br>**深度可分离分解 · 倒置瓶颈 · FLOPs 与延迟 · 复合缩放 · RepVGG 融合**

<!--en:58314379-->
::: {.slide title="硬性边缘预算：为什么 150 亿次乘加无法上线"}

<!--en:f0e670cc-->
[动机与部署约束]{.kicker}

<!--en:62dd1f60-->
- **数据中心对比边缘端**：VGG-16 每帧需 $15.3\textrm{B}$ 次 MAC 与 $550\textrm{ MB}$ fp32 权重；MobileNetV1 以 **少 $27\times$ 的 MAC**（$0.57\textrm{B}$）和 **少 $33\times$ 的权重**（$4.2\textrm{M}$）达到 $70.6\%$ ImageNet top-1（仅低 $-0.9\%$）。

<!--en:d96b6e16-->
- **三大支柱**：深度可分离分解、复合缩放 + SE 门控，以及 RepVGG 训练到推理分支融合。

<!--en:1b0f625e-->
::: {.slide title="从分组卷积到深度卷积极限"}

<!--en:7aedd311-->
[通道连接矩阵]{.kicker}

<!--en:5e2de1a2-->
标准 $k \times k$ 卷积随宽度呈二次方增长（$c_{\textrm{i}} c_{\textrm{o}} k^2$），因为每个输出通道都用独立空间滤波器卷积每个输入通道：

<!--en:0b190196-->
- **分组卷积（$g$ 组）**：将通道划为 $g$ 个互不相交的 $c_{\textrm{i}}/g \to c_{\textrm{o}}/g$ 块，使连接矩阵呈块对角，权重与 MAC 降至 $c_{\textrm{i}} c_{\textrm{o}} k^2 / g$。

<!--en:7acb2031-->
- **深度卷积极限（$g = c_{\textrm{i}} = c_{\textrm{o}}$）**：每组仅含**单个通道**。$c_{\textrm{i}}$ 个通道各自由专属 $k \times k$ 卷积核滤波（$c_{\textrm{i}} k^2$ 个权重），零跨通道混合。

<!--en:5149dafa-->
::: {.slide title="深度可分离卷积：分解空间与通道"}

<!--en:17304bef-->
[两步分解]{.kicker}

<!--en:ad551ea1-->
串联深度 $k \times k$ 空间滤波与逐点 $1 \times 1$ 通道混合，将一层稠密卷积拆为两个轻量步骤：

<!--en:fdb7b3a7-->
- **第 1 步：深度卷积（$k \times k$，$g = c_{\textrm{i}}$）**：在每个输入通道内独立做空间滤波：$h w c_{\textrm{i}} k^2$ 次乘加。

<!--en:415a4090-->
- **第 2 步：逐点卷积（$1 \times 1$，$c_{\textrm{i}} \to c_{\textrm{o}}$）**：在每个像素处线性组合 $c_{\textrm{i}}$ 个滤波通道：$h w c_{\textrm{i}} c_{\textrm{o}}$ 次乘加。

<!--en:5f6baf27-->
- **表达限制（秩 1 核分解）**：等价于将每对 $(o, c)$ 的稠密 $k\times k$ 滤波器限制为分解形式 $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$。

<!--en:d87a183c-->
::: {.slide title="深度可分离的 FLOP 与参数比"}

<!--en:aefbeeb4-->
[量化节省]{.kicker}

<!--en:c70202d8-->
用两步可分离开销除以标准稠密开销，即得参数量与乘加运算量的精确缩减比：

<!--en:1145c70e-->
- **渐近 $k^2$ 缩减**：当 $c_{\textrm{o}} \gg k^2$ 时，$1/c_{\textrm{o}}$ 可忽略，$3\times 3$ 可分离层开销降至稠密 $3\times 3$ 的 **$\approx 1/9$**（便宜 $8\text{--}9\times$）；$7\times 7$ 可分离层（ConvNeXt）降至 $\approx 1/49$。

<!--en:d1fda345-->
- **在 $c_{\textrm{i}} = c_{\textrm{o}} = 128, k = 3$ 处验证**：$(1/128 + 1/9)^{-1} = 147{,}456 / 17{,}536 \approx \mathbf{8.41\times}$ 权重节省：

<!--en:177d1957-->
::: {.slide title="MobileNetV1 与深度可分离块"}

<!--en:9cb76810-->
[MobileNet 架构]{.kicker}

<!--en:599b5ec7-->
MobileNetV1 将输入主干之后的每个标准卷积层替换为 `Depthwise 3×3 -> BN -> ReLU -> Pointwise 1×1 -> BN -> ReLU` 块：

<!--en:ab3a7868-->
- **步幅深度下采样**：在深度 $3\times 3$ 卷积上设 `stride=2` 直接将分辨率减半，省去独立汇聚层。

<!--en:0e5df5cd-->
- **$96\times 96$ Fashion-MNIST 上的 Mini-MobileNet**：步幅 2 的 32 通道 $3\times 3$ 输入主干接 7 个升至 512 通道的可分离块，仅用 **$542{,}474$ 个参数**（若这 7 块为稠密 $3\times 3$ 卷积则需 $4.66\text{M}$ 权重——缩减 $8.8\times$）。

<!--en:436878ba-->
::: {.slide title="用代码实现深度可分离块"}

<!--en:2e26dadc-->
[Mini-MobileNet 块]{.kicker}

<!--en:0a4ee8f1-->
一层深度 $3\times 3$ 卷积（每通道一个滤波器），接一层 $1\times 1$ 逐点通道混合器：

<!--en:74fbe6b0-->
::: {.slide title="组装 Mini-MobileNet 并统计参数"}

<!--en:e7d7882e-->
[Mini-MobileNet 骨干]{.kicker}

<!--en:76763efd-->
::: {.slide title="MobileNetV2：倒置瓶颈与线性投影"}

<!--en:3d34459c-->
[倒置瓶颈]{.kicker}

<!--en:3cc26e9d-->
当 $3\times 3$ 滤波器为深度而非稠密卷积时，它本身已很廉价——且因每通道仅学一个滤波器，需要*更宽*的通道空间来保证表达力：

<!--en:2f48a61d-->
- **经典 ResNet 瓶颈（左）**：将 $256 \xrightarrow{1\times 1} 64$ $\to$ $\text{dense } 3\times 3$ $\to$ $64 \xrightarrow{1\times 1} 256$ 压缩，让昂贵的稠密 $3\times 3$ 在窄宽度上运行。

<!--en:a093c0fc-->
- **倒置瓶颈（右，MobileNetV2）**：保持残差主干细窄（$24$ 通道），用 $1\times 1$ *扩展* $6\times$（$24 \to 144$），在 $144$ 通道运行深度 $3\times 3$，再投影回 $144 \to 24$。

<!--en:2d5c7a4c-->
- **为何末层 $1\times 1$ 投影省略 ReLU**：对低维 24 通道瓶颈施加 ReLU 会破坏负坐标；保持窄投影*线性*可保全信息，窄快捷路径则最小化块间 SRAM 流量。

<!--en:a19c00b2-->
::: {.slide title="受控基准：同参数量对比同 FLOPs"}

<!--en:fd01f7e0-->
[三方对比]{.kicker}

<!--en:75e96104-->
在 $96\times 96$ Fashion-MNIST 上对比 `MiniMobileNet`（$542\text{K}$ 参数、$50.3\text{M}$ MAC）与两个稠密 VGG 风格基线：同*参数量*的 `VGGSmall`（$584\text{K}$ 参数，宽至 128）和同*乘加运算量*的 `VGG-style, narrow`（$49.1\text{M}$ MAC，宽度 $\div 2.8$，$76\text{K}$ 参数）：

<!--en:95ae5244-->
::: {.slide title="为何少 7.7× FLOPs 在 GPU 上仅快 2–3.5×"}

<!--en:4103de9d-->
[系统分析：算术强度]{.kicker}

<!--en:7362d81c-->
- **同参数量（`VGGSmall`，385M MAC）**：MAC 是 `MiniMobileNet`（$50.3\textrm{M}$）的 $7.7\times$，在 GPU 上却仅慢 $2\text{--}3.5\times$（准确率 $93.8\%$ 对比 $91.5\%$）。

<!--en:af9cadc9-->
- **同 FLOPs（`VGG-style, narrow`，49.1M MAC）**：准确率胜过 `MiniMobileNet`（$93\%$）*且*跑得更快（耗时 $0.5\text{--}0.8\times$）。

<!--en:2bed1aa9-->
- **Roofline 瓶颈**：深度 $3 \times 3$ 每次访存仅做 $9$ 次 MAC，而稠密 $3 \times 3$ 为 $9c_\textrm{o}$ 次。

<!--en:f772c259-->
::: {.slide title="复合缩放与延迟感知架构搜索"}

<!--en:2f40a7f0-->
[EfficientNet 与 EfficientNetV2]{.kicker}

<!--en:4de6e61c-->
- **复合缩放（Tan 与 Le，2019）**：每步 $\phi$ 将 $(d, w, r)$ 按 $(1.2^\phi, 1.1^\phi, 1.15^\phi)$ 缩放，总计算量乘以 $\approx 1.92^\phi$。

<!--en:f77313f2-->
- **延迟感知 NAS（EfficientNetV2）**：在早期高分辨率阶段用融合稠密 $3 \times 3$ 卷积取代深度卷积，以获取更高 GPU 算术强度。

<!--en:43835e8c-->
::: {.slide title="挤压与激励（SE）：全局通道注意力"}

<!--en:4bc9f364-->
[挤压与激励门控]{.kicker}

<!--en:bed3fb4c-->
- **挤压 $\to$ 激励 $\to$ 重缩放**：将 $(C, H, W) \to (C, 1, 1)$ 汇聚，再过 $C \to C/r \to C$ 门控 MLP（$\sigma$），额外 MAC 仅 $<0.03\%$。

<!--en:6359e329-->
::: {.slide title="RepVGG：多分支训练，单路径推理"}

<!--en:86db09c5-->
[结构重参数化]{.kicker}

<!--en:2bc40b68-->
多分支残差拓扑训练时易于优化，而普通单路径 $3\times 3$ 堆叠推理时内存与计算效率最高。*RepVGG*（Ding 等，2021）通过代数融合打通两者：

<!--en:d709b6fd-->
- **训练期块**：在 ReLU 前累加三条并行批量规范化分支：
  $$\mathbf{Y} = \textrm{ReLU}\bigl(\textrm{BN}_3(\textrm{Conv}_{3\times 3}(\mathbf{X})) + \textrm{BN}_1(\textrm{Conv}_{1\times 1}(\mathbf{X})) + \textrm{BN}_0(\mathbf{X})\bigr)$$

<!--en:76e6755d-->
- **部署期融合**：推理时 $\textrm{ReLU}(\cdot)$ 内部的三条分支均为线性算子，可代数折叠为**单层带偏置的 $3\times 3$ 卷积**，省去两条分支与两个活跃激活缓冲区。

<!--en:b5dc86c5-->
::: {.slide title="分支融合的三步线性代数"}

<!--en:d4659533-->
[代数 BN 折叠与卷积核相加]{.kicker}

<!--en:e6870553-->
把训练好的 `RepVGGBlock` 坍缩为单层 $3\times 3$ 卷积 $(\hat{\mathbf{W}}, \hat{\mathbf{b}})$，对每个输出通道 $o$ 只需三步精确变换：

<!--en:3cb97bb7-->
- **1. 将推理期 BN 折叠进各分支**：用冻结滑动统计 $(\mu_o, \sigma_o^2)$ 与参数 $(\gamma_o, \beta_o)$：
  $$\hat{\mathbf{W}}_o = \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\,\mathbf{W}_o, \qquad \hat{b}_o = \beta_o + \frac{\gamma_o(b_o - \mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}$$

<!--en:ba81a543-->
- **2. 将 $1\times 1$ 与恒等路径嵌入 $3\times 3$ 核**：$1\times 1$ 核四周各补 1 像素零；通道 $o$ 的恒等映射写成中心抽头 $(i=o, 1, 1)$ 为 $1$、其余为 $0$ 的 $3\times 3$ 核。

<!--en:d66a0b6d-->
- **3. 按线性性求和**：$\hat{\mathbf{W}}_{\text{fused}} = \hat{\mathbf{W}}^{(3)} + \hat{\mathbf{W}}^{(1)} + \hat{\mathbf{W}}^{(0)}$，$\hat{\mathbf{b}}_{\text{fused}} = \hat{\mathbf{b}}^{(3)} + \hat{\mathbf{b}}^{(1)} + \hat{\mathbf{b}}^{(0)}$。

<!--en:486821bc-->
::: {.slide title="实现分支融合（`fuse_bn` 与 `fuse_block`）"}

<!--en:880813c7-->
[RepVGG 融合代码]{.kicker}

<!--en:db01073f-->
先将每条分支的 BN 折叠为 $3\times 3$ 卷积核，再将三者相加成单个卷积：

<!--en:1f50b2a3-->
::: {.slide title="精确 FP32 等价性与 INT8 量化陷阱"}

<!--en:f02f2aab-->
[代码验证与部署陷阱]{.kicker}

<!--en:24eda2a4-->
实现 `fuse_bn` 与 `fuse_block`，在 `float32` 下验证精确等价，并揭示训练后量化的关键风险：

<!--en:b18025f2-->
- **精确到 FP32 舍入（$\sim 10^{-6}$）**：更新滑动统计并随机化 $(\gamma, \beta)$ 后，融合 $3\times 3$ 层与三分支块吻合至 $10^{-6}$ 以内。

<!--en:e72d5886-->
- **陷阱：FP32 等价 $\neq$ INT8 等价（Chu 等，2024）**：$\hat{\mathbf{W}}_{\text{fused}}$ 中心抽头累加了三条尺度悬殊的独立规范化分支（$\gamma_o / \sqrt{\sigma_o^2 + \epsilon}$），导致融合权重出现重尾离群值。朴素 8 位均匀量化（256 级）使融合 RepVGG-B0 在 ImageNet 上从 **$75.1\%$ 暴跌至 $40.2\%$**（可用 QAT 或分支尺度正则化修复）。

<!--en:09253856-->
::: {.slide title="概念自测：可分离节省、SE 开销与 BN 折叠"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:f9fb00e6-->
完成以下三道量化效率计算：

<!--en:f606a35e-->
1. **可分离 $7\times 7$ 节省**：ConvNeXt（§{sec_convnext}）的一个块在宽度 $c_{\textrm{i}} = c_{\textrm{o}} = 96$ 下使用 $7\times 7$ 深度卷积后接 $1\times 1$ 卷积。该深度可分离组合相比 $c = 96$ 的稠密 $7\times 7$ 卷积按多大的因子缩减了开销？

<!--en:9b68d009-->
2. **挤压与激励开销**：在分辨率 $14\times 14$、通道 $c = 256$ 的阶段上，比较 SE 门控（$r = 4$）与单层稠密 $3\times 3$ 卷积（$256 \to 256$）的乘加运算量。

<!--en:c3c0d55f-->
3. **手工 BN 折叠**：某无偏置卷积通道（$b_o = 0$）卷积核为 $\mathbf{W}_o$，后接滑动均值 $\mu_o = 0.5$、滑动方差 $\sigma_o^2 + \epsilon = 0.25$、拉伸 $\gamma_o = 1$、偏移 $\beta_o = 0$ 的 BN。折叠后的核 $\hat{\mathbf{W}}_o$ 与偏置 $\hat{b}_o$ 是多少？

<!--en:557b98b6-->
**答案**：

<!--en:81bc8be9-->
1. 缩减比：$1/c_{\textrm{o}} + 1/k^2 = 1/96 + 1/49 \approx 0.0308$，开销缩减因子达 **$32.4\times$**（随 $c_{\textrm{o}}$ 增大趋近 $49\times$）。

<!--en:968327b3-->
2. **SE 门控**：$2 c^2 / r = 2(256^2)/4 = 32{,}768$ 次 MAC（作用于 $1\times 1$ 汇聚向量）。**稠密 $3\times 3$ 卷积**：$14^2 \cdot 9 \cdot 256^2 \approx 115.6\text{M}$ 次 MAC。SE 门控仅增 **$0.028\%$** 算术开销。

<!--en:730748a7-->
3. 缩放因子 $\gamma_o / \sqrt{\sigma_o^2 + \epsilon} = 1 / \sqrt{0.25} = 2$。因此 $\hat{\mathbf{W}}_o = 2\mathbf{W}_o$，$\hat{b}_o = 0 + 2(0 - 0.5) = -1$。

<!--en:75d81987-->
::: {.slide title="小结：高效卷积网络的核心要点"}

<!--en:d018528e-->
[小结]{.kicker}

<!--en:a8e09fc7-->
| 技术 | 数学 / 结构形式 | 效率收益与实践注意 |

<!--en:88758c7b-->
| **深度可分离卷积** | 深度 $k\times k$（$g=c_{\textrm{i}}$）+ 逐点 $1\times 1$（$c_{\textrm{i}}\to c_{\textrm{o}}$） | 权重与 MAC 降至 $1/c_{\textrm{o}} + 1/k^2$（$3\times 3$ $\approx 1/9$），但深度步算术强度低（每次访存 $9$ 次 MAC） |

<!--en:5c41767d-->
| **倒置瓶颈（MBConv）** | 窄残差（$c$）$\to$ $1\times 1$（$tc$）$\to$ $\text{DW } 3\times 3$（$tc$）$\to$ 线性 $1\times 1$（$c$） | 保持块间张量在 SRAM 中细窄；省略末层 ReLU 防止窄瓶颈秩坍缩 |

<!--en:256d7589-->
| **复合缩放** | 按 $(d, w, r) \leftarrow (\alpha^\phi d, \beta^\phi w, \gamma^\phi r)$ 缩放，满足 $\alpha\beta^2\gamma^2 \approx 2$ | 同步平衡感受野、特征容量与图像细节（EfficientNet） |

<!--en:62f9a8b9-->
| **挤压与激励（SE）** | $\mathbf{X} \odot \sigma(\mathbf{W}_2\,\textrm{ReLU}(\mathbf{W}_1\,\textrm{GAP}(\mathbf{X})))$ | 仅用 $2c^2/r$ 权重与 $<0.1\%$ FLOPs 实现全局通道注意力 |

<!--en:cd2f0df5-->
| **RepVGG 重参数化** | 将 $\textrm{BN}$ 折叠进 $3\times 3, 1\times 1, \mathbf{I}$ 三分支并求和为单个 $3\times 3$ 卷积 | 兼具多分支可训练性与单路径 FP32 推理速度；INT8 量化需控制分支尺度 |
