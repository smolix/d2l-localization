<!--en:dd7e5485-->
# 卷积网络设计空间

<!--en:85727b90-->
本章迄今构建的大多数网络都出自手工设计，在每个阶段固定少量结构超参数：堆叠多少个块、每个阶段输出多少个通道，以及选用哪种块拓扑。这些数字从何而来，背后是否存在普适规律？回顾前面的模型，得到的指引出人意料地少：ResNet-18 各阶段块数为 $(2, 2, 2, 2)$，ResNet-50 为 $(3, 4, 6, 3)$，而 ConvNeXt-T 为 $(3, 3, 9, 3)$——直接借自 Swin 并仅验证过一次。更棘手的是，这些参数紧密耦合：在固定算力预算下，加深某个阶段就必须缩窄宽度，而分组卷积腾出的算力又可换取更宽的通道。穷举搜索根本行不通：四个阶段各有四个数字，哪怕每个数字只取两种选择也有 $2^{16} = 65{,}536$ 种不同网络，每一种都需要单独训练。即便暴力搜索挖出一个胜出网络，单点估计也无法揭示*哪些*设计选择真正起了作用，更无法说明面对新算力预算或新基础模块时该如何调整。

<!--en:b7db15b5-->
催生了 EfficientNet（:numref:`sec_efficient_cnns`）的*神经架构搜索*（NAS）:cite:`zoph2016neural,liu2018darts` 将单模型选择自动化，但与手工设计一样，它只返回一个单点解而非可复用的科学规则。:citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 另辟蹊径：直接比较整个*设计空间*——即由共享模板和少量约束生成的网络总体。通过从设计空间中采样网络、短暂训练并检验某项约束能否改善整个总体的*误差分布*，他们提炼出简洁且可泛化的设计法则，定义出 *RegNet* 家族。下文将实现他们的 AnyNet 模板，梳理其在 ImageNet 上的总体证据（每个空间 500 个模型），在两个小型 Fashion-MNIST 总体上亲手检验最强的一条规则，并将紧凑型 RegNet 与 ResNet-18 正面对比。

<!--en:651c2162-->
## AnyNet 设计空间

<!--en:674b68e4-->
纵观本章，现代卷积网络殊途同归于 :numref:`sec_googlenet` 引入的三段式“输入主干–主体–分类头”模板。*输入主干*用一层或几层卷积处理原始像素并通常立即下采样；*主体*承担绝大部分计算，由一连串*阶段*组成，每个阶段在固定分辨率上重复相同的*块*，并在阶段边界处将空间尺寸减半、通道数加宽；*分类头*通过全局平均汇聚和线性层将最终特征张量映射为类别对数几率。ResNet 的四个阶段依次输出输入分辨率的 $1/4$、$1/8$、$1/16$ 和 $1/32$ 特征——这一多尺度金字塔一直延续到 ConvNeXt，很大程度上因为下游目标检测器与分割头会同时接入全部四个尺度（:numref:`sec_multiscale-object-detection`）。

<!--en:15d398df-->
### 手工设计网络的阶段参数

<!--en:2705380d-->
:numref:`tab_hand_designed_stages` 并排对比了本章四款里程碑架构。可以看到，每一行的通道宽度都在阶段间规整地翻倍，而阶段深度却看不出明显规律。

<!--en:de7f42b3-->
:四款手工设计网络的阶段深度与宽度（ImageNet 版本）。

<!--en:f6b660ee-->
| 网络 | 各阶段块数 | 各阶段输出通道数 | 基础块 |

<!--en:b851f020-->
| ResNet-18（:numref:`sec_resnet`） | 2, 2, 2, 2 | 64, 128, 256, 512 | 两层 $3 \times 3$ 卷积 |

<!--en:17d80dc6-->
| ResNet-50 :cite:`He.Zhang.Ren.ea.2016` | 3, 4, 6, 3 | 256, 512, 1024, 2048 | $1 \times 1$、$3 \times 3$、$1 \times 1$ 瓶颈 |

<!--en:2c183258-->
| ResNeXt-50（:numref:`subsec_resnext`） | 3, 4, 6, 3 | 256, 512, 1024, 2048 | 32 分组瓶颈 |

<!--en:d4ff45dc-->
| ConvNeXt-T（:numref:`sec_convnext`） | 3, 3, 9, 3 | 96, 192, 384, 768 | $7 \times 7$ 深度卷积、倒置瓶颈 |

<!--en:147fcec6-->
:citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 提出的 *AnyNet* 设计空间固定了上述宏观模板，同时放开各阶段超参数（:numref:`fig_anynet_full`）。其输入主干是单个输出 $c_0 = 32$ 通道的步幅 2 $3 \times 3$ 卷积，后接批量规范化与 ReLU（在 ImageNet 上读取 RGB 图像，在 Fashion-MNIST 上读取单通道灰度图像）。主体包含四个阶段，阶段 $i$ 堆叠 $d_i$ 个 ResNeXt 块（:numref:`fig_resnext_block`）：一个 $1 \times 1$ 卷积将 $c_i$ 通道投影至 $c_i / b_i$，一个分组 $3 \times 3$ 卷积按每组 $g_i$ 个通道处理，第二个 $1 \times 1$ 卷积恢复至 $c_i$ 通道，每个卷积后均接批量规范化并配有残差快捷连接。（注意论文记号：$b_i$ 是*瓶颈比例*，因此 :numref:`subsec_resnext` 中记作 $b$ 的瓶颈宽度在此处为 $c_i / b_i$。）每个阶段的首个块用步幅 2 将空间分辨率减半，并用步幅 2 的 $1 \times 1$ 卷积投影快捷连接。全局平均汇聚与线性分类器构成分类头。

<!--en:de87ac6d-->
![AnyNet 设计空间：一个输入主干、含四个阶段的主体和一个分类头。阶段 $\mathit{i}$ 重复 $\mathit{d_i}$ 次 ResNeXt 块；每个阶段的首块将分辨率减半。标注给出了 $\mathit{r} \times \mathit{r}$ 输入经过各部分后的通道数与分辨率；分类头输出 $\mathit{n}$ 个类别得分。每个阶段的自由选择包括深度 $\mathit{d_i}$、宽度 $\mathit{c_i}$、分组宽度 $\mathit{g_i}$ 和瓶颈比例 $\mathit{b_i}$。](../img/arch-anynet.svg)

<!--en:543f804e-->
因此，每个阶段暴露出四个自由度：深度 $d_i$、输出宽度 $c_i$、瓶颈比例 $b_i \geq 1$ 以及*分组宽度* $g_i$（每组包含的通道数；注意不要与 :numref:`subsec_resnext` 中的*分组数* $g$ 混淆，`d2l.ResNeXtBlock` 的 `groups` 参数仍指分组数）。跨四个阶段，这 16 个自由数字（深度采样至 16，宽度以 8 为步长采样至 1024，瓶颈比例取自 $\{1, 2, 4\}$，分组宽度取至 32 的 2 的幂）张成大约 $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 2 \times 10^{18}$ 个候选架构：无法穷举，却极易随机采样。对 $224 \times 224$ 的 ImageNet 输入，输入主干与四个阶段共做五次空间减半，最终落在 $224 / 2^5 = 7 \times 7$。

<!--en:8c3a694a-->
### 实现 AnyNet

<!--en:257d0a51-->
为了在代码中探索这一空间，我们构建由阶段元组驱动的通用 `AnyNet` 构造器，先从三层输入主干开始。

<!--en:0bd64da6-->
每个阶段堆叠 `depth` 个 `d2l.ResNeXtBlock`（:numref:`subsec_resnext`），由输出宽度 $c_i$、分组数及 `bot_mul` $= 1/b_i$ 参数化（从而分组宽度等于 $(c_i/b_i)/\text{groups}$），仅对首个块施加步幅 2。

<!--en:f1c5f25e-->
将输入主干、`arch` 中每个 `(depth, num_channels, groups, bot_mul)` 条目对应的阶段以及全局汇聚分类头组装在一起，就完成了 `AnyNet`。与 :numref:`sec_resnet` 一样，所有卷积与线性层权重采用 He 初始化（:numref:`subsec_he_init`），且批量规范化前的卷积省略偏置项。

<!--en:8b298540-->
由于设计空间中每个采样模型必须在完全相同的训练协议下评判，我们将优化器直接绑定在 `AnyNet` 上——与 :citet:`Radosavovic.Kosaraju.Girshick.ea.2020`（及 :numref:`sec_training_recipes` 的方案 A）一致：动量 0.9 的 SGD（:numref:`sec_efficient_cnns`、:numref:`chap_optimization`）、耦合权重衰减（:numref:`sec_weight_decay`），以及贯穿本章的 `d2l.cosine_warmup` 调度（:numref:`sec_alexnet`，在前 10% 的 `num_steps` 内线性预热至 `lr`，再沿半余弦衰减至零）。原论文在 100 轮 ImageNet 训练中将权重衰减设为 $5 \times 10^{-5}$，而在本节较短的 Fashion-MNIST 运行中我们设为 $10^{-3}$，该值对 `RegNetX32`（:numref:`subsec_regnet`）调优最佳，对 `ResNet18` 表现同样出色。

<!--en:6d5b44d4-->
Keras 优化器的 `weight_decay` 参数会在动量缓冲区之外直接收缩权重。与 :numref:`sec_training_recipes` 中一样，`CoupledSGD` 则将权重衰减加到梯度中。

<!--en:b1969d0f-->
## 比较设计空间

<!--en:14c71ec1-->
如何在不找出任一空间中单一最佳架构的前提下，比较两个庞大的设计空间？:citet:`radosavovic2019network` 依托四条工作假设，使中等规模的短暂训练样本就能忠实代表整个空间：

<!--en:be3dded9-->
1. **好原则俯拾皆是**。 遵循良好设计法则的许多网络都表现优异（草堆里有许多好针），因此优化架构上的*分布*是有意义的。

<!--en:a3a3da84-->
1. **短程排名可迁移**。 短暂训练后的验证准确率与最终收敛准确率高度相关（从而支持原论文的 10 轮 ImageNet 运行以及下文的 1 轮 Fashion-MNIST 运行）。

<!--en:d4635cf1-->
1. **小规模结论可外推**。 在低算力预算下发现的规则放大到大模型后依然成立（最终在大规模上加以验证）。

<!--en:fe4e9df4-->
1. **设计因素大致解耦**。 各项结构约束可以逐个依次评估，而不会出现严重的隐性交互。

<!--en:545673bb-->
这四条假设无一能先验保证（第二和第三条尤为严格），文末练习将在小规模上直接检验它们。

<!--en:76c030ba-->
接受这些假设后，我们从空间中随机抽取 $n$ 个网络，各自短暂训练，并记录验证误差 $e_1, \ldots, e_n$。*经验累积分布函数*（CDF）给出了在每个误差阈值 $e$ 下，误差不超过 $e$ 的采样模型所占比例：

<!--en:ddfa313d-->
CDF 曲线爬升得越高、越靠左，说明该空间中富含越多高准确率网络。当一个空间的 CDF 处处高于另一个空间时，从第一个空间随机抽取的模型以更高概率优于任意误差阈值——即便两个空间的单一最佳模型恰好打平。

<!--en:1d6667d3-->
借助这一视角，:citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 在约 4 亿次乘加（400 MFLOPs）预算下为每个空间采样 500 个网络，各训练 10 轮 ImageNet，并在 :numref:`fig_regnet-fig` 中绘制了所得 CDF，逐条收紧无约束的 AnyNetX$_A$ 空间。在全部四个阶段共享单一瓶颈比例 $b$（AnyNetX$_B$），再共享单一分组宽度 $g$（AnyNetX$_C$），误差分布几乎纹丝不动（平均误差约 49%）——这本身就是重大收获，毫无精度损失地消除了 16 个自由超参数中的 6 个。真正的突破来自约束*阶段宽度*：要求宽度非递减（$c_{i+1} \geq c_i$）将总体平均误差直降整整 6 个百分点至约 43%，而保持恒定或递减的宽度则将平均误差恶化至 56% 和 63%。要求深度非递减（$d_{i+1} \geq d_i$）再削减半个百分点，而恒定或递减的深度则落于下风。

<!--en:f3c273f3-->
![设计空间的误差 CDF，重绘自 :citet:`Radosavovic.Kosaraju.Girshick.ea.2020`：每个空间采样 500 个网络，各在约 4 亿次乘加预算下训练 10 轮 ImageNet。图例给出最小与平均 top-1 误差百分比；$w_i$ 是原论文中宽度 $c_i$ 的记号。上排：全阶段共享瓶颈比例（AnyNetX$_B$）对比无约束（AnyNetX$_A$），再叠加共享分组宽度（AnyNetX$_C$）。下排：宽度跨阶段递增、恒定或递减；以及在宽度递增空间（AnyNetX$_D$）中深度作同样对比。](../img/regnet-fig.png)

<!--en:01ed24d5-->
由于经验法则取决于数据集、算力预算和基础块类型，将完全相同的总体方法论应用到 Fashion-MNIST 上检验最强的一条规则——宽度递增对比递减——颇具启发意义。我们定义两个两阶段空间，采用 32 通道输入主干与 ResNeXt 块（$b = 1$，分组宽度 16），采样阶段深度 $d_i \in \{1, \ldots, 8\}$ 与宽度 $c_i \in \{16, 32, \ldots, 256\}$，在一个空间约束 $c_1 < c_2$，在另一个空间约束 $c_1 > c_2$。与原论文一样，我们通过统计输入主干、每个块及所有投影快捷连接的乘加次数来对齐算力预算（:numref:`sec_alexnet`）。

<!--en:a3bf3cf4-->
抽取候选模型时，我们采样两个深度和两个不同宽度，按所在空间的约束排序宽度，仅当乘加次数落在每张 $96 \times 96$ 图像 112M 预算的 20% 误差带内时才接受该样本（与 :numref:`subsec_regnet` 中训练的 `RegNetX32` 对齐）。

<!--en:150c4d5a-->
在同等算力下，宽度递减的模型将通道花在高分辨率的早期特征图上，而在顶层收窄。下面使用 `AnyNet` 的优化器将每个采样架构训练 1 轮（:numref:`subsec_regnet` 完整训练的十分之一），并记录验证误差。

<!--en:090eb88b-->
我们为每个空间抽取并训练 12 个模型（共 24 次单轮运行）。

<!--en:0a3a9764-->
绘制经验 CDF :eqref:`eq_edf` 会得到一条阶梯函数，在每个排序后的验证误差处跳升 $1/n$。

<!--en:bab61b88-->
在这里，两条 CDF 大致重合：多次重复采样下，平均误差徘徊在 12% 附近，差距不足 1 个百分点（通常略微偏向宽度递增），两个空间的最佳模型都落在约 11%。一条在 ImageNet 上值整整 20 个百分点平均误差的约束，在 Fashion-MNIST 上缩水到不足 1 个百分点——每空间 12 个样本根本不足以清晰区分。这一发现发人深省：在一个几乎任何合理卷积网络单轮都能达到约 88% 的简单十类数据集上，架构约束几乎没有拉开总体差距的空间。设计法则从来不是放之四海而皆准的定律，其效力大小直接取决于发现它们时所面对任务的复杂度。

<!--en:e3803591-->
## RegNet

<!--en:0fc767f0-->
### 设计原则

<!--en:c3b3c8cc-->
汇总 ImageNet 上经受考验的约束，得到紧凑的 AnyNetX$_E$ 设计空间：

<!--en:079fb53d-->
* 所有阶段共享单一瓶颈比例 $b$；

<!--en:186bb35a-->
* 所有阶段共享单一分组宽度 $g$；

<!--en:bf4495e3-->
* 阶段宽度非递减，$c_{i} \leq c_{i+1}$；

<!--en:948823d2-->
* 阶段深度非递减，$d_{i} \leq d_{i+1}$。

<!--en:7612532d-->
审视 AnyNetX$_E$ 中表现最优的网络，还会发现另一条惊人规律。将所有块自底向上依次编号为 $j = 0, 1, \ldots$，最优块宽遵循一条简单的线性斜坡，

<!--en:76ca4139-->
由初始宽度 $u_0$ 和斜率 $a > 0$ 参数化。由于同一阶段内所有块共享同一宽度，RegNet 将每个 $u_j$ 量化到几何网格上——颇似 :numref:`tab_hand_designed_stages` 中手工网络的倍增宽度——再将落到同一量化宽度的连续块归为一个阶段，形成整齐的阶梯。:numref:`fig_regnet_staircase` 展示了某款 RegNet 的阶梯，练习 :exref:`ex_cnn-design-quantized-widths` 让你亲手推演另一款。出人意料的是，作者还发现 $b = 1$（完全不做内部瓶颈压缩）稳定胜过 ResNet-50 与 ResNeXt-50 的 $b = 4$ 瓶颈。将量化线性宽度与 $b = 1$ 结合就定义了 *RegNetX* 家族，把 16 个任意阶段数字压缩为每个算力预算下区区几个可解释参数。

<!--en:622424c3-->
![含 13 个块的 RegNetX-200MF 的量化线性宽度。线性斜坡 $u_j = u_0 + a j$ 上每个块的宽度（圆点）吸附到几何网格 $u_0, u_0 m, u_0 m^2, \ldots$（虚线）的最近层级，位于同一层级的连续块组成一个阶段。取 $u_0 = 24$、$a = 36.44$、$m = 2.49$ 时，得到深度为 1、1、4、7 的四个阶段，取整为 8 的倍数后宽度分别为 24、56、152 和 368 通道。](../img/arch-regnet-staircase.svg)

<!--en:cd355eb5-->
### Fashion-MNIST 上的 RegNetX32

<!--en:b4a7cf95-->
现在我们按上述法则构造一个紧凑的 RegNet 风格网络，并与 ResNet-18 直接比较。由于上采样至 $96 \times 96$ 的 Fashion-MNIST 图像源自 $28 \times 28$ 缩略图，运行四个阶段（五次减半）会把末段特征图缩到极小的 $6 \times 6$ 和 $3 \times 3$ 网格；因此我们采用工作在 $24 \times 24$ 和 $12 \times 12$ 的两个阶段（练习 :exref:`ex_cnn-design-four-stages` 将测试四阶段版本）。在 32 通道输入主干之后，我们手工选取递增的深度与宽度（第 1 阶段 $d_1 = 4$、$c_1 = 64$，第 2 阶段 $d_2 = 6$、$c_2 = 160$），配合 $b = 1$ 与共享分组宽度 $g = 16$（对应 $64/16 = 4$ 组和 $160/16 = 10$ 组）。1 层输入主干卷积、10 个三层块加上 1 层线性分类器共 32 层，即 `RegNetX32`。

<!--en:86f84044-->
查看 `layer_summary` 可以确认空间分辨率沿 $96 \to 48 \to 24 \to 12$ 规整递减，同时通道深度递增。

<!--en:3e8d7f3c-->
按 :numref:`sec_alexnet` 的方式统计运算量，`RegNetX32` 每张 $96 \times 96$ 图像仅执行 1.12 亿次乘加——几乎是 ResNet-18（3.19 亿次）的三分之一。

<!--en:5c0758b0-->
下面用 `AnyNet` 的动量 SGD 优化器（峰值学习率 0.1，含 1 轮预热），在 $96 \times 96$ Fashion-MNIST 上以批量大小 128 训练 `RegNetX32` 10 轮。

<!--en:8a4c475c-->
10 轮训练结束后，调用 `d2l.num_params(model)` 输出 `RegNetX32` 的总参数量，同时打印最终验证准确率 `trainer.history["val_acc"][-1]`。

<!--en:0be8cdc7-->
为保证严格对照，我们在完全相同的 `AnyNet` 优化器下训练 ResNet-18。由于 ResNet-18 共享相同的“输入主干–主体–分类头”结构，只需继承 `AnyNet` 并用 `d2l.Residual`（:numref:`sec_resnet`）重写 `stem` 与 `stage`，为每个阶段传入 `(depth, width, stride)` 即可。

<!--en:a941e187-->
现在在完全相同的数据上训练 `ResNet18` 10 轮。

<!--en:85bd46bd-->
与前文一样，打印 `d2l.num_params(model)` 与最终验证准确率 `trainer.history["val_acc"][-1]`，以便将 `ResNet18` 与 `RegNetX32` 直接对比。

<!--en:f652903e-->
两种架构的最终验证准确率均接近 94%（多次运行在 93.7--94.2% 之间），但 `RegNetX32` 仅用 519,658 个参数，而 ResNet-18 为 11,175,370 个——权重不到后者的 5%，乘加次数只有三分之一（112M 对比 319M）。有三点细微之处值得说明：

<!--en:77157e85-->
1. **架构与优化器耦合**：在不带动量和权重衰减的普通 SGD（:numref:`sec_resnet`）下，`RegNetX32` 跌至约 91%，而 ResNet-18 仍能达到约 93%；唯有在标定 RegNet 空间所用的动量加权重衰减协议下，`RegNetX32` 才能追平。

<!--en:d62d4759-->
2. **数据集天花板**：放大到四阶段 RegNet（RegNetX-400MF、-800MF、-1.6GF；4.8--8.3M 参数）在 Fashion-MNIST 上同样停留在 93--94% 的天花板。

<!--en:4c1a0c24-->
3. **算术量对比 GPU 延迟**：尽管乘加次数只有三分之一，`RegNetX32` 单轮耗时却约是 ResNet-18 的 $1.5\times$。乘加次数衡量的是算术量而非时间（:numref:`sec_efficient_cnns`）：`RegNetX32` 深度接近两倍，大量窄分组层每张图像写入的激活量约是后者的 $2.5\times$，因此决定速度的是访存流量而非算术量。RegNet 作者在 ImageNet 上观察到了相同现象 :cite:`Radosavovic.Kosaraju.Girshick.ea.2020`：GPU 运行时间与激活量的相关性远高于乘加次数；激活量相当时，RegNetX 的训练和推理速度与 ResNet 相当；而在乘加次数相当时，RegNet 比 EfficientNet 快多达 $5\times$（后者的激活量随乘加次数线性增长）。

<!--en:30ac03ff-->
## 小结

<!--en:8710da22-->
比较*设计空间*将架构分析从单点估计转向参数化模板（`AnyNet`）所采样总体的误差分布。在每个空间 500 个短暂训练的 ImageNet 样本上，跨阶段绑定单一瓶颈比例 $b$ 与分组宽度 $g$ 毫无代价，而强制阶段宽度非递减（量化为阶梯的 $u_j = u_0 + a j$）且深度非递减可将总体平均误差从 49% 降至 43%，由此得到 RegNetX 家族。在 Fashion-MNIST 上，`RegNetX32` 用不到 5% 的参数和三分之一的乘加次数就达到了 ResNet-18 约 94% 的准确率。纵观整章，少量核心结构原语（可重复块、激活规范化、残差快捷连接）以及将架构增益与训练方案增益相分离的严谨方法，共同构成了现代视觉主干网络的基石。

<!--en:2294243a-->
## 练习

<!--en:fc80b192-->
1. [code] **同预算四阶段网络**。 `RegNetX32` 在 $96 \times 96$ Fashion-MNIST 上使用两个阶段。将其扩展为 :numref:`fig_anynet_full` 的四个阶段，保持各阶段宽度与深度非递减，并使总参数量落在 `RegNetX32` 的 10% 以内。对比它与 `RegNetX32` 的验证准确率和单轮耗时，并指出四个阶段各自工作的空间特征图分辨率。
   :exlabel:`ex_cnn-design-four-stages`

<!--en:a971943b-->
1. **量化线性宽度**。 :citet:`Radosavovic.Kosaraju.Girshick.ea.2020` 用 :numref:`subsec_regnet` 的线性斜坡 $u_j = u_0 + a\, j$（$j = 0, \ldots, d-1$）参数化 $d$ 块网络的块宽，再将每个块吸附到步比为 $m$ 的几何网格上：
   $$s_j = \operatorname{round}\left(\frac{\log(u_j / u_0)}{\log m}\right), \qquad \tilde{u}_j = u_0\, m^{s_j},$$
   并将 $\tilde{u}_j$ 相等的块归为同一阶段。
    1. :numref:`fig_regnet_staircase` 展示了 RegNetX-200MF 的结果。对 RegNetX-400MF 重复该计算——其参数为 $d = 22$、$u_0 = 24$、$a = 24.48$、$m = 2.54$（论文中的 $w_0, w_a, w_m$）：计算阶段数、各阶段深度 $d_i$ 以及取整到最近 8 的倍数后的各阶段宽度。
    1. 当 $m \to 1$ 与 $m$ 变得很大时，阶段数和阶梯近似 $\tilde{u}_j \approx u_j$ 各自如何表现？
    1. 你在 (a) 中算出的取整阶段宽度里，哪些不能被共享分组宽度 $g = 16$ 整除？应当如何调整？
   :exlabel:`ex_cnn-design-quantized-widths`

<!--en:ae53ac4a-->
1. [code] **RegNetY（加入挤压与激励）**。 RegNetY 在每个 `ResNeXtBlock` 的分组 $3 \times 3$ 卷积之后紧接插入挤压与激励门控 `SE`（:numref:`subsec_se`，缩减比 $r = 4$）:cite:`Radosavovic.Kosaraju.Girshick.ea.2020`。
    1. 按 `RegNetX32` 的阶段配置构建 `RegNetY32`。用公式 $2c^2/r$ 预测新增参数量，并用 `d2l.num_params` 验证。
    1. 在 $96 \times 96$ Fashion-MNIST 上训练 `RegNetY32`，与 `RegNetX32` 对比验证准确率和单轮耗时。为什么 `SE` 几乎不增加乘加次数，却带来了可观的挂钟时间开销？
   :exlabel:`ex_cnn-design-regnety`

<!--en:832b94b8-->
1. [code] **打破 RegNet 法则**。 ● 在大致相同的参数量下实现三个 `RegNetX32` 变体，分别违反一条 AnyNetX$_E$ 法则（:numref:`subsec_regnet`）：(i) 阶段深度递减（$d_1 > d_2$），(ii) 各阶段分组宽度不等，(iii) 各阶段采用不同的瓶颈压缩 $b_i > 1$。在 Fashion-MNIST 上将每个变体训练三次，与 `RegNetX32` 对比，并将结果与 :numref:`fig_regnet-fig` 中的总体 CDF 对照。为什么对每条违背只测一个手工挑选的网络，其证据力度远弱于比较两条经验 CDF？
   :exlabel:`ex_cnn-design-vionet`

<!--en:3c984cf9-->
1. [extended] **ConvNeXt 设计空间**。 ● 使用 `ConvNeXtBlock`（:numref:`sec_convnext`，新增扩展比参数 $t \in \{2, 4\}$）以及 `ConvNeXt` 的输入主干和下采样层，构建一个两阶段 AnyNet 设计空间，采样阶段深度 $d_i \in \{1, 2, 4\}$ 和宽度 $c_i \in \{32, 64, 128\}$。
    1. AnyNet 每阶段的四个自由度（$d_i, c_i, g_i, b_i$）中，哪些在 `ConvNeXtBlock` 中有直接对应，哪些已被深度可分离结构固定？
    1. 从无约束空间采样 16 个网络、在共享扩展比 $t_1 = t_2$ 下采样 16 个、在强制 $c_1 \le c_2$ 且 $d_1 \le d_2$ 下采样 16 个。在 $96 \times 96$ Fashion-MNIST 上各训练 2 轮，绘制三条经验误差 CDF :eqref:`eq_edf`，检验哪些 RegNet 原则可以迁移到 ConvNeXt 块。
   :exlabel:`ex_cnn-design-convnext-space`

<!--en:31f866eb-->
[讨论](https://d2l.discourse.group/t/7462)

<!--en:d418b2a7-->
[讨论](https://d2l.discourse.group/t/7463)

<!--en:d1c5dfb3-->
[讨论](https://d2l.discourse.group/t/8738)

<!--en:0e4642d5-->
[讨论](https://d2l.discourse.group/t/18009)

<!--en:ab210935-->
卷积网络设计空间（RegNet）<br>**AnyNet 模板 · 总体误差 CDF · 渐进式空间精炼 · 量化线性宽度 · RegNetX32**

<!--en:31761307-->
::: {.slide title="从手工模型走向总体设计空间"}

<!--en:a5c18c67-->
[动机与单模型搜索的局限]{.kicker}

<!--en:148aec12-->
- **单点搜索的局限**：手工调优与 NAS 在 $1.8 \times 10^{18}$ 的大海中只捞一个特定预算下的单模型，留下 $(3,4,6,3)$ 或 $(3,3,9,3)$ 这类难以解释的阶段深度。

<!--en:87454ec3-->
- **设计空间提炼（RegNet，Radosavovic 等，2020）**：在每个参数化空间采样 $n=500$ 个模型并比较经验误差 CDF $\hat{F}(e)$，发掘可泛化至所有 FLOP 区间的简洁结构法则。

<!--en:275ed874-->
::: {.slide title="AnyNet 设计空间：16 个自由度"}

<!--en:9610a108-->
[无约束模板]{.kicker}

<!--en:5ae161b3-->
*AnyNet* 模板固定“输入主干–主体–分类头”宏观布局，同时在四个阶段 $(i = 1, 2, 3, 4)$ 各保留四个自由超参数：

<!--en:5518916a-->
- **固定输入主干与分类头**：步幅 2 的 $3\times 3$ 输入主干（$c_0 = 32$ 通道、BN、ReLU）与全局平均汇聚 + 线性分类头。

<!--en:8799cfe4-->
- **每阶段四个自由数字（$d_i, c_i, b_i, g_i$）**：阶段 $i$ 堆叠 $d_i$ 个 ResNeXt 块（§{sec_resnet}），输出通道 $c_i$、瓶颈压缩比 $b_i \in \{1, 2, 4\}$（瓶颈宽度为 $c_i / b_i$）及*分组宽度* $g_i \in \{1, 2, \ldots, 32\}$（分组数为 $(c_i / b_i)/g_i$）。

<!--en:edc510e6-->
- **$1.8 \times 10^{18}$ 个候选模型**：采样 $d_i \le 16$ 与 $c_i \le 1024$（8 的倍数）可得 $(16 \cdot 128 \cdot 3 \cdot 6)^4 \approx 1.8 \times 10^{18}$ 种不同架构。

<!--en:eed2b063-->
::: {.slide title="实现参数化的 AnyNet 主干网络"}

<!--en:30e13891-->
[模块化代码模板]{.kicker}

<!--en:82957f13-->
在 `AnyNet` 中，每个阶段由四元组 `(depth, num_channels, groups, bot_mul)` 指定（其中 `bot_mul` $= 1/b_i$），各阶段首块以 `strides=2` 下采样：

<!--en:9cf07d72-->
::: {.slide title="用经验误差 CDF 比较设计空间"}

<!--en:2c0f30e4-->
[统计方法论]{.kicker}

<!--en:3f9ed38f-->
- **随机占优**：若 $\hat{F}_1(e)$ 位于 $\hat{F}_2(e)$ 的左上方，则空间 1 的随机网络以更高概率优于任意误差阈值 $e$。

<!--en:b12ae4d6-->
- **总体视角**：评估合法架构的整个分布，而非充满噪声的单点最优值。

<!--en:d4f49cf3-->
::: {.slide title="设计空间精炼：从 AnyNetXA 到 AnyNetXE"}

<!--en:f9f0dc24-->
[ImageNet 总体证据]{.kicker}

<!--en:1dcfb984-->
在 $\approx 400\text{M}$ 次乘加预算下（10 轮 ImageNet）为每个空间采样 $n = 500$ 个模型，提炼出四条结构法则：

<!--en:11e7c4b7-->
- **$\text{AnyNetX}_A \to \text{AnyNetX}_B$（共享 $b_i = b$）**：跨阶段绑定同一瓶颈比例不损害 CDF（平均误差 $49.0\% \to 49.2\%$），消去 3 个旋钮。

<!--en:6b19ae37-->
- **$\text{AnyNetX}_B \to \text{AnyNetX}_C$（共享 $g_i = g$）**：跨阶段绑定同一分组宽度同样保持 CDF（$49.4\%$，再消去 3 个旋钮）。

<!--en:f07e0462-->
- **$\text{AnyNetX}_C \to \text{AnyNetX}_D$（宽度递增 $c_{i+1} \ge c_i$）**：将平均误差直降 **6 个百分点至 $43.2\%$**（宽度递减 $c_{i+1} < c_i$ 则恶化至 $63.2\%$）。

<!--en:2817b177-->
- **$\text{AnyNetX}_D \to \text{AnyNetX}_E$（深度递增 $d_{i+1} \ge d_i$）**：将平均误差进一步压低至 **$42.7\%$**（从 $16 \to 10$ 个受约束阶段旋钮）。

<!--en:ced90e17-->
::: {.slide title="统计 AnyNet 实例的乘加次数"}

<!--en:8365710d-->
[FLOP 预算核算]{.kicker}

<!--en:1aafb36f-->
- **线性分组 $3 \times 3$ 开销**：当 $b=1$ 且分组宽度为 $g$ 时，分组数 $= c/g$，每块分组 $3 \times 3$ 乘加数 $= 9 r^2 g c$。

<!--en:93056b14-->
::: {.slide title="采样算力匹配的候选架构"}

<!--en:f4579ce1-->
[112M 乘加预算下的拒绝采样]{.kicker}

<!--en:f3933ad9-->
`sample_arch` 随机抽取深度 $d_i \in \{1,\ldots,8\}$ 与不同宽度 $c_i \in \{16, 32, \ldots, 256\}$，按宽度排序以满足 $c_1 < c_2$（`increasing=True`）或 $c_1 > c_2$（`increasing=False`），并接受落在 $112\text{M}$ 乘加预算 $\pm 20\%$ 内的模型：

<!--en:68553b1e-->
::: {.slide title="在 Fashion-MNIST 上检验宽度递增与递减"}

<!--en:d8398283-->
[小规模总体实验]{.kicker}

<!--en:6743c5d1-->
在 $112\text{M} \pm 20\%$ 乘加预算下，采样 $n = 12$ 个宽度递增（$c_1 < c_2$）与 $12$ 个宽度递减（$c_1 > c_2$）的两阶段网络，在 $96\times 96$ Fashion-MNIST 上各训练 1 轮：

<!--en:e9af2c80-->
- **任务复杂度敏感性**：$c_{i+1} \ge c_i$ 在 ImageNet 上拉开 **20 个百分点**的总体均值差距（$43\%$ 对比 $63\%$），但在十类 Fashion-MNIST 上两条 CDF 差距**不足 1 个百分点**（平均误差 $\approx 12\%$，最佳 $\approx 11\%$）。

<!--en:b1c9f1bd-->
- **科学启示**：在几乎任何合理卷积网络单轮即可达 $\approx 88\%$ 的简单灰度数据集上，早期高分辨率阶段不会挤占顶层语义容量。设计法则从来不是独立于数据集的定律。

<!--en:02e53641-->
::: {.slide title="RegNetX 家族：量化线性宽度阶梯"}

<!--en:7a2d70e6-->
[从 AnyNetXE 到 RegNetX]{.kicker}

<!--en:81bd99ac-->
- **量化线性阶梯**：块宽沿线性斜坡 $(u_0, a)$ 吸附至几何阶段 $s_j = \operatorname{round}(\log(u_j/u_0)/\log m)$。

<!--en:9d3a264c-->
- **无瓶颈压缩（$b = 1$）**：将 16 个阶段超参数压缩为 $(d, u_0, a, m, g)$。

<!--en:ecdf1c7f-->
::: {.slide title="为 Fashion-MNIST 构建 RegNetX32"}

<!--en:9bafa7c7-->
[RegNetX32 实现]{.kicker}

<!--en:cc240e25-->
遵循 RegNetX 法则（$b = 1$、共享分组宽度 $g = 16$、深度递增 $d_1 < d_2$、宽度递增 $c_1 < c_2$），我们构建 32 层两阶段 `RegNetX32`（$1\text{ stem} + (4 + 6) \times 3\text{ block convs} + 1\text{ head} = 32\text{ layers}$）：

<!--en:024e1392-->
::: {.slide title="对照基准：RegNetX32 对比 ResNet-18"}

<!--en:3078e51d-->
[实验证据]{.kicker}

<!--en:fa285b89-->
在完全相同的 `AnyNet` 优化器（动量 $0.9$ SGD、耦合权重衰减 $10^{-3}$、1 轮线性预热至 $\eta_0 = 0.1$ + 余弦衰减）下，在 $96\times 96$ Fashion-MNIST 上将 `RegNetX32` 与 `ResNet18` 各训练 10 轮：

<!--en:5fe60df9-->
| 模型（$96^2$，10 轮） | 参数量 | 乘加次数 | 验证准确率 |

<!--en:b2c62a49-->
| **ResNet-18**（4 阶段） | $11.18\text{M}$ | $319\text{M}$ | $\approx 94.0\%$ |

<!--en:a83336e5-->
| **RegNetX32**（2 阶段） | **$0.52\text{M}$** | **$112\text{M}$** | **$\approx 94.0\%$** |

<!--en:bb08ea48-->
| **RegNetX-400MF..1.6GF** | $4.8\text{--}8.3\text{M}$ | $70\text{--}290\text{M}$ | $93\text{--}94\%$ |

<!--en:8eb721d8-->
- **权重少 $21\times$、乘加少 $3\times$**：`RegNetX32` 仅用 $<5\%$ 的参数即匹配 ResNet-18 $\approx 94\%$ 的准确率。

<!--en:2f9ee3e7-->
::: {.slide title="继承 AnyNet 以公平对比 ResNet-18"}

<!--en:78c9556c-->
[同协议基线]{.kicker}

<!--en:a0e85c98-->
鉴于 ResNet-18 共享“输入主干–主体–分类头”模板，我们继承 `AnyNet` 并用 `d2l.Residual` 重写 `stem` 与 `stage`，使两模型继承完全相同的动量 SGD + 权重衰减优化器：

<!--en:30ce10d1-->
::: {.slide title="三点细微之处：优化器耦合、天花板与延迟"}

<!--en:d0da1ad0-->
[系统与实验陷阱]{.kicker}

<!--en:e35aadea-->
- **1. 架构—优化器耦合**：缺少动量与权重衰减时，`RegNetX32` 跌至 $\approx 91\%$，对比 ResNet-18 的 $\approx 93\%$。

<!--en:e64462a6-->
- **2. 数据集天花板**：更大的四阶段 RegNet 在 Fashion-MNIST 上止步于相同的 $\approx 94\%$ 天花板。

<!--en:c5af6b4e-->
- **3. GPU 延迟**：尽管乘加数仅三分之一，`RegNetX32`（32 层分组卷积）单轮耗时约为 ResNet-18（18 层稠密卷积）的 $1.5\times$：运行时间紧跟激活量而非 FLOPs。在同等 FLOPs 下，RegNet 比 EfficientNet 快**多达 $5\times$**。

<!--en:72e12ebf-->
::: {.slide title="概念自测：量化阶梯、分组数与经验分布函数"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:071b5283-->
检验你对设计空间与 RegNet 参数化的理解：

<!--en:cb4d12bb-->
1. **分组数对比分组宽度**：在 `RegNetX32` 中，第 1 阶段宽度 $c_1 = 64$，第 2 阶段宽度 $c_2 = 160$，均采用瓶颈比例 $b = 1$ 与共享*分组宽度* $g = 16$。第 1 阶段和第 2 阶段的 $3\times 3$ 卷积各使用多少个分组（`groups = (c_i / b) // g`）？

<!--en:9cef72d6-->
2. **量化线性阶梯**：设某 RegNet 的初始宽度 $u_0 = 24$、斜率 $a = 36$、几何步比 $m = 2.5$。对第 $j = 2$ 个块，未量化线性宽度 $u_2$ 是多少？它吸附到的阶段编号 $s_2 = \operatorname{round}(\log(u_2/u_0)/\log m)$ 以及量化宽度 $\tilde{u}_2 = u_0 m^{s_2}$ 分别是多少？

<!--en:cb48bc48-->
3. **解读经验 CDF**：设空间 $\mathcal{A}$ 有一个离群模型达到 $18\%$ 误差但平均误差为 $52\%$，而空间 $\mathcal{B}$ 最小误差为 $19\%$、平均误差为 $42\%$，且对所有 $e > 20\%$ 均有 $\hat{F}_\mathcal{B}(e) > \hat{F}_\mathcal{A}(e)$。为何设计空间方法论偏好 $\mathcal{B}$？

<!--en:f0f4dccf-->
::: {.slide title="概念自测：量化阶梯、分组数与经验分布函数（答案）"}

<!--en:26a317d8-2-->
[概念自测]{.kicker}

<!--en:557b98b6-->
**答案**：

<!--en:d3a65c3a-->
1. **第 1 阶段**：$64 / 16 = \mathbf{4\text{ groups}}$。**第 2 阶段**：$160 / 16 = \mathbf{10\text{ groups}}$。保持分组宽度 $g = 16$ 恒定迫使并行分组数（基数）随阶段宽度成比例增长。

<!--en:8b6e7bac-->
2. $u_2 = 24 + 36(2) = 96$。由于 $\log(96/24) / \log(2.5) = \log(4) / \log(2.5) \approx 1.386 / 0.916 \approx 1.513$，四舍五入得阶段编号 $s_2 = \mathbf{2}$，量化宽度 $\tilde{u}_2 = 24 \times 2.5^2 = \mathbf{150}$（取整为 8 的倍数即 $152$）。

<!--en:0f27bf18-->
3. 单次走运的点样本充满噪声且无法跨算力预算迁移；一致随机占优（$\hat{F}_\mathcal{B} > \hat{F}_\mathcal{A}$）证明结构约束系统性地提升了整个合法网络分布的质量。

<!--en:bcc25f39-->
::: {.slide title="小结：网络设计空间核心要点"}

<!--en:d018528e-->
[小结]{.kicker}

<!--en:d819240e-->
| 设计空间 / 概念 | 约束 / 数学规则 | 总体效应与启示 |

<!--en:e0e705a5-->
| **AnyNet（$\text{AnyNetX}_A$）** | 4 阶段 $\times$ 4 自由数 $(d_i, c_i, b_i, g_i) \implies 16$ 旋钮 | 涵盖 $\sim 1.8 \times 10^{18}$ 个 ResNeXt 风格网络；ImageNet 10 轮平均误差 $49.0\%$ |

<!--en:f30c9ab7-->
| **经验误差 CDF** | 在 $n=500$ 个同 FLOP 模型上计算 $\hat{F}(e) = \frac{1}{n}\sum_{j=1}^n \mathbf{1}(e_j \le e)$ | 评估整个架构分布而非带噪的单模型点最优 |

<!--en:d75d9eb7-->
| **共享 $b$ 与 $g$（$\text{AnyNetX}_C$）** | 全部 4 阶段取 $b_i = b$ 且 $g_i = g$（$16 \to 10$ 旋钮） | **零精度损失**（平均误差 $49.4\%$）；将超参数搜索复杂度减半 |

<!--en:218037fe-->
| **单调阶段（$\text{AnyNetX}_E$）** | 宽度非递减 $c_{i+1} \ge c_i$ 且深度非递减 $d_{i+1} \ge d_i$ | ImageNet 平均误差降**约 6 个百分点**（$49\% \to 43\%$）；在简单 Fashion-MNIST 上 $<1$ 个百分点 |

<!--en:f40fbf15-->
| **RegNetX 家族** | $b = 1$（无瓶颈）+ 量化线性斜坡 $u_j = u_0 + a j$ | 将 16 个阶段数压缩为 $(d, u_0, a, m, g)$；`RegNetX32` 以少 $21\times$ 权重匹配 ResNet-18（$\approx 94\%$） |
