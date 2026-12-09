<!--en:63e3e111-->
# 残差网络

<!--en:d871a8ba-->
到目前为止，在 ImageNet 上，更深的网络始终意味着更高的准确率——从 8 层的 AlexNet 到 22 层的 GoogLeNet，而批量规范化（:numref:`sec_batch_norm`）似乎扫清了进一步加深的最后障碍。人们自然预期，继续堆叠更多层至少在过拟合出现前会不断降低训练误差。然而，当 :citet:`He.Zhang.Ren.ea.2016` 通过训练带批量规范化和 ReLU 的不断加深的*普通* VGG 风格卷积堆叠来检验这一直觉时，他们发现了截然相反的现象：在 CIFAR-10 上，56 层普通网络最终的*训练*误差明显高于 20 层网络。由于连训练集都拟合得更差，这种*退化问题*（degradation problem）并非过拟合，而是优化失败。这个谜题十分尖锐：理论上，56 层网络只需复制 20 层网络的解，并让余下 36 层充当恒等映射，就能保证训练损失至少一样低。为什么 SGD 找不到这样的解？我们又该如何重新设计基本块来做到这一点？

<!--en:9a2a4300-->
*残差网络*（ResNet）以一种看似简单的重参数化化解了这一悖论。残差块不再要求每个块从零学习完整的输出变换，而是在输入上叠加一个学得的修正量——只要把修正量压到零，就能立刻恢复恒等映射。这一条快捷连接解锁了前所未有的深度：在 ImageNet 上，34 层普通网络落后于 18 层网络，而 34 层 ResNet 反超 18 层 ResNet 近三个百分点，152 层 ResNet 更一举夺得 2015 年 ImageNet 竞赛冠军。

<!--en:d3cad837-->
本节我们先从嵌套函数类的角度审视深度并设计残差块；接着在 Fashion-MNIST 上并排训练 20 层与 56 层的普通网络和残差网络，亲眼见证退化现象的出现与消失；随后组装并训练 ResNet-18；最后介绍两个极具影响力的后继架构——用分组卷积在相同开销下拓宽块的 *ResNeXt*，以及用特征图连结取代加法的 *DenseNet*。

<!--en:27aff704-->
## 函数类与深度

<!--en:2398692e-->
考虑一个架构的*函数类* $\mathcal{F}$——即随其参数变化所能实现的所有输入–输出映射的集合。更大的架构 $\mathcal{F}'$ 何时能保证包含训练损失不高于 $\mathcal{F}$ 最优解的解？只要函数类是*嵌套*的，即 $\mathcal{F} \subseteq \mathcal{F}'$（:numref:`fig_functionclasses`）。如果 $\mathcal{F} \not\subseteq \mathcal{F}'$，更大的函数类反而可能偏离目标函数 $f^*$。

<!--en:7724569d-->
![规模递增的函数类。左图为非嵌套类：更大的类不一定包含更小的类中的函数，也不一定更接近目标 $f^*$。右图中每个类都包含之前的类，因此随着类扩大，所能达到的最佳函数只会越来越好。](../img/functionclasses.svg)

<!--en:9205c011-->
只要新增的层能够表示恒等映射 $f(\mathbf{x}) = \mathbf{x}$，加层就会形成嵌套函数类。普通块 $\mathbf{x} \mapsto \textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b}))$ 在非负输入上*能够*表示恒等映射，因此普通网络其实早已落在 :numref:`fig_functionclasses` 右图的嵌套情形中——它们的退化不是容量不足，而是优化失败：SGD 很难跨数十个非线性层逼近恒等映射。残差块重新参数化了该层，使恒等映射恰好位于残差分支权重归零的原点 $g(\mathbf{x}) = 0$ 处。

<!--en:413d44c4-->
## 残差块

<!--en:fc8e39f3-->
残差块（:numref:`fig_residual_block`）不再直接学习目标映射 $f(\mathbf{x})$，而是学习*残差* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$，并通过*快捷连接*（shortcut connection，亦称*跳跃连接*，skip connection）把输入加回输出，得到 $\mathbf{x} + g(\mathbf{x})$。要把该块推向恒等映射，只需将 $g$ 的最后一层置零即可。

<!--en:9c8f5f4b-->
![常规块（左）必须直接学习映射 $f(\mathbf{x})$。残差块（右）学习残差映射 $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$ 并将输入加回，因此恒等映射 $f(\mathbf{x}) = \mathbf{x}$ 对应 $g(\mathbf{x}) = 0$。](../img/arch-residual-concept.svg)

<!--en:b6ceb837-->
快捷连接同样改变了梯度的传播方式。对于两层堆叠块 $\mathbf{x}_1 = \mathbf{x}_0 + g_1(\mathbf{x}_0)$ 和 $\mathbf{x}_2 = \mathbf{x}_1 + g_2(\mathbf{x}_1)$，雅可比矩阵 $\partial \mathbf{x}_2 / \partial \mathbf{x}_0 = (\mathbf{I} + \partial g_2 / \partial \mathbf{x}_1)(\mathbf{I} + \partial g_1 / \partial \mathbf{x}_0)$ 展开为单位矩阵 $\mathbf{I}$ 加上分支项，因此损失梯度可以直达早期块，而不必连乘所有中间权重矩阵。（从连续时间视角看，$\mathbf{x}_{l+1} = \mathbf{x}_l + g_l(\mathbf{x}_l)$ 正是常微分方程 $\dot{\mathbf{x}} = g(\mathbf{x}, t)$ 的单位步长欧拉离散化，见 :numref:`sec_mdl-neural-odes-cnf`。）

<!--en:9d828a45-->
人们很容易把普通网络的退化归咎于梯度消失，但事实并非如此：:citet:`He.Zhang.Ren.ea.2016` 验证了带批量规范化的普通网络在每一深度都保持健康的梯度范数。真正失效的原因更为微妙，后续研究给出了两种互补解释。在深层普通网络中，相近输入处的梯度随深度增长而逐渐去相关，最终形同白噪声，使 SGD 失去一致的下降方向；而加入快捷连接后，这种相关性衰减得慢得多 :cite:`Balduzzi.Frean.Leary.ea.2017`。从权重空间看，深层普通网络的损失曲面崎岖混乱，而快捷连接使极小值附近的曲面保持平滑 :cite:`Li.Xu.Taylor.ea.2018`。上述雅可比矩阵揭示了背后原因：将 $L$ 个块的因子 $\mathbf{I} + \partial g_l / \partial \mathbf{x}_{l-1}$ 展开后，得到 $2^L$ 条路径之和，绝大部分梯度沿较短路径流动，因此 ResNet 训练起来像是由许多相对较浅的网络组成的集成 :cite:`Veit.Wilber.Belongie.2016`。从这样的集成中移除单个块几乎无伤大雅，:numref:`sec_training_recipes` 中的随机深度正是把这一性质转化为了正则化手段。

<!--en:d7c8289b-->
具体来说，ResNet 的基础 `Residual` 块堆叠两层无偏置的 $3 \times 3$ 卷积与批量规范化（中间夹一个 ReLU），将快捷输入 $\mathbf{x}$ 加到第二个批量规范化的输出上，再施加最后一个 ReLU。把第二个批量规范化的 $\gamma = \beta = 0$ 置零就会关闭分支，在非负输入上恢复 $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$。大规模训练方案正是借此做初始化：将每个残差分支最后的 $\gamma$ 初始化为 0，使每个块在第一步都呈恒等映射，深层网络得以像浅层网络一样起步，各分支随后再逐步生长 :cite:`Goyal.Dollar.Girshick.ea.2017,He.Zhang.Zhang.ea.2019`。本节网络足够浅，沿用默认 $\gamma = 1$ 即可顺畅训练。每当 `use_1x1conv=True` 或 `strides != 1` 改变了通道宽度或空间分辨率时，快捷路径就施加一个步幅匹配的 $1 \times 1$ 卷积与批量规范化，以确保加法良定义。

<!--en:6e7fd0da-->
NNX 层在构造时需要输入通道数，因此 JAX 版 `Residual` 接收默认等于 `num_channels` 的 `in_channels`。

<!--en:a886ef60-->
:numref:`fig_resnet_block` 画出了两种配置；传入 `use_1x1conv=True` 或将步幅设为大于 1 会启用右侧的投影快捷连接。

<!--en:a7125e94-->
![ResNet 块的两种变体：输入与输出形状匹配时采用恒等快捷连接（左），以及在快捷路径上使用 $1 \times 1$ 卷积与批量规范化以调整通道数和分辨率、使加法得以定义的投影快捷连接（右）。](../img/arch-resnet-block.svg)

<!--en:c74c34c3-->
下面验证输出形状。当输入输出通道数相同且步幅为 1 时，残差块保持 `(4, 3, 6, 6)` 的张量形状不变。

<!--en:30a7a02f-->
设置 `num_channels=6`、`use_1x1conv=True` 和 `strides=2` 会将通道数翻倍、同时将高宽减半——这正是下文开启 ResNet 第 2、3、4 阶段的下采样块。

<!--en:186dc197-->
## 普通网络与残差网络对比

<!--en:ca806a63-->
我们能否直接在 Fashion-MNIST 上复现退化问题，并亲眼看着残差快捷连接将其消除？为了开展干净的对照测试，我们构造两族*仅*在有无快捷连接上存在差异的网络。将 :citet:`He.Zhang.Ren.ea.2016` 的 CIFAR-10 设计适配到 Fashion-MNIST 原生的 $28 \times 28$ 图像上，可让深层训练保持轻快。*普通块*（plain block）逐层复刻 `Residual`，唯独去掉旁路加法：两层 $3 \times 3$ 卷积，每层后接批量规范化与 ReLU。

<!--en:cac4eb24-->
每个网络以一层 16 通道的 $3 \times 3$ 卷积、批量规范化与 ReLU 开篇，随后是三个各含 $n$ 个块的阶段，通道数分别为 16、32 和 64（第 2、3 阶段的首个块以步幅 2 下采样），最后以全局平均汇聚和线性分类器收尾。计入输入主干、每块两层卷积及线性分类头，总层数为 $6n + 2$：$n = 3$ 时为 20 层，$n = 9$ 时为 56 层。将 `plain_block` 或 `Residual` 作为 `block` 传入即可构造配对模型。和之前一样，所有权重采用 He 初始化（:numref:`subsec_he_init`），并用 `d2l.cosine_warmup`（:numref:`sec_alexnet`）以峰值学习率 0.1 训练——这一学习率在 :numref:`sec_blocks` 中曾让未规范化网络失稳，但在这里得益于每层卷积后的批量规范化（:numref:`sec_batch_norm`），训练十分平稳。

<!--en:40b85248-->
`init.MSRAPrelu('in', 0)` 是 MXNet 中 He 初始化的名称。网络由 `HybridBlock` 构成，`hybridize()` 将其编译为单个计算图，MXNet 执行该图的速度比逐算子执行快数倍。

<!--en:18c9df80-->
与 :numref:`sec_lenet` 中的 LeNet 一样，首个小批量确定延迟初始化层形状后，Trainer 会调用模型的 `weight_init`，对包括 `Residual` 块内部在内的每个卷积层和全连接层应用 He 初始化（`kaiming_normal_`）。

<!--en:b98f6e97-->
`VarianceScaling(2.0, 'fan_in', 'untruncated_normal')` 即 He 初始化。未设种子的 Keras 初始化器在共享实例时会重复相同数值，因此每层各获独立实例；`Residual` 内部同样如此。

<!--en:4da82e81-->
NNX 层在构造时采样权重，因此包括 `Residual` 内部在内的每一层都接收 He 初始化（`variance_scaling(2.0, 'fan_in', 'normal')`）作为 `kernel_init`。

<!--en:26832912-->
我们在批量大小 128 下将全部四种配置（20 层与 56 层的普通网络和残差网络）各训练 5 轮，并记录完整训练历史。

<!--en:dd7231ea-->
下面在对数纵轴上叠加绘制全部四条训练损失曲线（蓝色为 20 层，红色为 56 层；虚线为普通网络，实线为残差网络）。

<!--en:5bed84df-->
同时查看 `history` 中记录的全部四种 20 层与 56 层配置在最后一轮的 `train_loss` 和 `val_acc`。

<!--en:734feddf-->
普通网络中毫不掩饰地出现了退化现象。56 层普通网络最终训练损失落在 0.25～0.30 左右，高于 20 层普通网络的约 0.20，并且在每一轮都严格位于较浅曲线的*上方*。既然训练损失更差，就可以排除过拟合。打开残差快捷连接后，排序彻底逆转：56 层残差网络降至约 0.15～0.17，同时优于两个 20 层网络（无论有无快捷连接，两者均收在 0.19 附近）。在 20 层处，快捷连接几乎看不出差别；到了 56 层，它直接决定了多出的 36 层究竟是拖累优化还是助益优化。由于这四次运行仅改变了深度与快捷连接，快捷连接的作用毋庸置疑。验证准确率以更温和的幅度呼应了这一格局：5 轮后，56 层普通网络落后在 88%～90%，而其余三个模型紧密聚集在 90.5%～91.5% 附近。

<!--en:3c0403d7-->
## ResNet-18

<!--en:d43a6c8c-->
### 输入主干、阶段与分类头

<!--en:35145558-->
在完整 ImageNet 尺度上，ResNet 沿用了 GoogLeNet（:numref:`sec_googlenet`）确立的“输入主干–主体–分类头”架构。其*输入主干*以一层 64 通道、步幅为 2 的 $7 \times 7$ 卷积、批量规范化、ReLU 以及步幅为 2 的 $3 \times 3$ 最大汇聚开篇，起步就将空间尺寸缩小到原来的四分之一。下面的 `ResNet.stem` 构建这一入口模块。

<!--en:77b9068d-->
*主体*由四个*阶段*组成，每个阶段在固定通道宽度下堆叠 `num_residuals` 个残差块。由于输入主干已将输入空间尺寸缩小到原来的四分之一，第 1 阶段保持其分辨率和 64 通道不变；随后的每个阶段都以一个步幅为 2 的投影块开头，将高宽减半并将通道数翻倍。`stage` 方法构造单个此类阶段。

<!--en:8345e519-->
收尾的*分类头*沿袭 NiN 与 GoogLeNet：全局平均汇聚后接单层线性分类器。与 `VGG` 一样，`arch` 参数为每个阶段指定 `(num_residuals, num_channels)`，所有卷积和线性权重均采用 He 初始化，输出层唯一的偏置初始化为零。

<!--en:4b5dad34-->
在四个阶段中各放入两个残差块，即得 *ResNet-18*：四个阶段 $\times$ 四个 $3 \times 3$ 卷积（不计 $1 \times 1$ 快捷投影）加上 $7 \times 7$ 输入主干卷积和最后一层线性层，共 18 个含参层。ResNet-34 各阶段采用 `(3, 4, 6, 3)` 个块，而更深的成员（ResNet-50、-101 与 -152）改用三层*瓶颈*块（$1 \times 1 \to 3 \times 3 \to 1 \times 1$），对应下文 ResNeXt 块的单组特例。:numref:`fig_resnet18` 给出了 ResNet-18 的端到端图示。

<!--en:dbec9ebe-->
![ResNet-18：一个 $7\times 7$ 卷积输入主干、四个各含两个残差块的阶段（第 2、3、4 阶段的首块将分辨率减半并使通道翻倍），以及由全局平均汇聚和单层全连接层组成的分类头。图中形状对应 $96 \times 96$ 输入。](../img/arch-resnet18.svg)

<!--en:6aafeea6-->
下面我们在单通道 $96 \times 96$ 图像上追踪张量穿过 ResNet-18 时分辨率逐步缩小、通道宽度逐步扩张直至全局平均汇聚的形状变化。

<!--en:70d292d9-->
### 训练

<!--en:ce91f088-->
为训练 `ResNet18`，我们先通过 `configure_optimizers` 挂载 `DeepNet` 的余弦预热 SGD 调度。

<!--en:b890539e-->
现在在缩放到 $96 \times 96$ 的 Fashion-MNIST 上拟合 `ResNet18` 共 10 轮，批量大小 128，峰值学习率 `lr=0.1`。

<!--en:9974eeb8-->
读取 `trainer.history['val_acc']` 的最后一个元素，即得 10 轮余弦调度结束时的验证准确率。

<!--en:c451ee49-->
训练 10 轮后，ResNet-18 达到约 93% 的验证准确率（最后三轮波动不到 1 个百分点）——仅用四分之一的参数量并在 $96 \times 96$ 而非 $224 \times 224$ 像素上追平了 :numref:`sec_blocks` 中的四分之一宽度 VGG。一如既往，我们不应过度解读架构、规范化和输入分辨率同时变化的跨家族单次对比；残差连接价值的干净证明，来自 :numref:`subsec_plain_residual` 中配对的 20 层与 56 层对照实验。

<!--en:2d188fba-->
同时注意一个典型的过拟合迹象：ResNet-18 把训练损失压到 0.01 以下，而验证损失在最初几轮后就停滞在 0.27 附近。用 1120 万参数拟合 60,000 张灰度衣物图像，死记硬背训练集轻而易举；要弥合这一泛化差距，需要更强的数据增广与正则化，我们将在 :numref:`sec_training_recipes` 中系统展开。

<!--en:6792a7b4-->
## ResNeXt 与 DenseNet

<!--en:b73dedb5-->
残差连接规定了块*如何*前传输入——将其加到块学得的变换上。两个著名后继架构保留了快捷连线的精神，同时改造了块本身：*ResNeXt* 重新设计块内部卷积，在不增加计算量的前提下拓宽通道宽度；*DenseNet* 则用通道连结取代加性快捷连接。在 :numref:`sec_cnn-design` 探索系统化网络设计空间时，我们还会重访 ResNeXt 块。

<!--en:6c893887-->
### ResNeXt

<!--en:a173d36b-->
更宽的层能学到更丰富的表示，但将 $c_\textrm{i}$ 通道映射到 $c_\textrm{o}$ 通道的标准卷积开销随 $c_\textrm{i} c_\textrm{o}$ 增长（:numref:`sec_channels`），宽度翻倍会让权重和算术量同时增至四倍。*ResNeXt* :cite:`Xie.Girshick.Dollar.ea.2017` 将 GoogLeNet 的多分支 Inception 思想（:numref:`sec_googlenet`）改造为完全齐整的结构，每条分支拥有一模一样的拓扑。

<!--en:8c7b6b5b-->
具体来说，*分组卷积*（grouped convolution）将 $c_\textrm{i}$ 个输入通道划分为 $g$ 个互不相交的分组（每组 $c_\textrm{i}/g$ 通道），并对每组独立卷积生成 $c_\textrm{o}/g$ 个输出通道（假设 $g$ 同时整除 $c_\textrm{i}$ 与 $c_\textrm{o}$）。每组需要形状为 $(c_\textrm{i}/g) \times (c_\textrm{o}/g) \times k \times k$ 的卷积核，使全部 $g$ 组的总参数量与乘加运算量按因子 $g$ 缩减，从 $c_\textrm{i} c_\textrm{o} k^2$ 降至 $c_\textrm{i} c_\textrm{o} k^2 / g$。（在实践中，挂钟加速通常小于 $g$，因为内存流量不会按与算术量相同的比例缩小，这一区别我们将在 :numref:`sec_efficient_cnns` 中剖析。）从历史上看，分组卷积最早亮相于 AlexNet :cite:`Krizhevsky.Sutskever.Hinton.2012`，当时为了装进两张 GPU，把五个卷积层中的三层拆成了两组。

<!--en:0cdd3ac3-->
由于独立分组自身无法交换信息，ResNeXt 块（:numref:`fig_resnext_block`）把一层分组 $3 \times 3$ 卷积夹在两层稠密 $1 \times 1$ 卷积之间：第一层将 $c$ 个输入通道投影到 $b$ 个*瓶颈*通道，第二层投影回 $c$ 个通道，跨所有分组混合信息。两层 $1 \times 1$ 卷积使用 $2cb$ 个权重，分组 $3 \times 3$ 层使用 $9b^2/g$ 个权重。需要下采样时，步幅 2 放在 $3 \times 3$ 卷积而非首层 $1 \times 1$ 投影上，快捷路径与 `Residual` 一致。

<!--en:d785bcfb-->
为了直观感受“同等开销下更宽”，对比标准 ResNet-50 瓶颈块（$c = 256$、$b = 64$、$g = 1$，需 $2 \cdot 256 \cdot 64 + 9 \cdot 64^2 = 69{,}632$ 个权重）与 :numref:`fig_resnext_block` 中的 ResNeXt 块（$b = 128$、$g = 32$，需 $2 \cdot 256 \cdot 128 + 9 \cdot 128^2/32 = 70{,}144$ 个权重）——仅多花不到 1% 的权重，就将内部瓶颈宽度翻倍。在 ImageNet 上，这一简单权衡使 ResNet-50 的 top-1 错误率从 23.9% 降至 22.2% :cite:`Xie.Girshick.Dollar.ea.2017`。

<!--en:b595fbd7-->
![ResNeXt 块：含 $\mathit{g}$ 组的分组 $3 \times 3$ 卷积夹在两层跨组混合信息的 $1 \times 1$ 卷积之间。图示块的通道数 $\mathit{c} = 256$、瓶颈通道数 $\mathit{b} = 128$、分组数 $\mathit{g} = 32$（每组四个通道）。](../img/arch-resnext-block.svg)

<!--en:f08337d9-->
下面的 `ResNeXtBlock` 接收输出宽度 `num_channels`（$c$）、分组数 `groups`（$g$）和瓶颈比例 `bot_mul`（$b/c$）。与 `Residual` 一样，传入 `strides=2` 会将高宽减半并自动启用 $1 \times 1$ 快捷投影。

<!--en:ce969008-->
下面验证 32 通道、16 分组、`bot_mul=1` 的块保持输入张量形状不变。

<!--en:43536b51-->
### DenseNet

<!--en:307785f8-->
残差块将输出加回输入（$\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$），保持通道宽度不变并将新旧特征混合在一起；而 *DenseNet*（稠密卷积网络，dense convolutional network）:cite:`Huang.Liu.Van-Der-Maaten.ea.2017` 则沿通道维把每层的输出*连结*（concatenate）到输入上：

<!--en:88f97c2c-->
其中 $[\cdot, \cdot]$ 表示按通道连结。任何信息都不会被覆盖：$\mathbf{x}_k$ 完整保留原始块输入及此前全部 $k$ 层的输出，把每一层直接连到块内所有更早的层。:numref:`fig_densenet_block` 展示了一个两层稠密块。

<!--en:0759dfd9-->
![含两层、增长率为 32 的稠密块。每层将其 32 个输出通道追加到输入上，因此 64 通道输入依次增至 96 和 128 通道，每层都能看到此前所有层的输出。](../img/arch-densenet-block.svg)

<!--en:faec3e00-->
在稠密块内部，每层卷积采用预激活顺序（批量规范化 $\to$ ReLU $\to$ 无偏置卷积），下文练习也将在 ResNet 上探讨这一顺序。每层追加的新通道数（:numref:`fig_densenet_block` 中为 32）称为*增长率*（growth rate）。由于每个稠密块内通道宽度线性增长，DenseNet 在相邻块之间插入*过渡层*（transition layer）——用 $1 \times 1$ 卷积压缩通道数，并用步幅 2 的平均汇聚将高宽减半。完整的 DenseNet 堆叠四个由过渡层分隔的稠密块，与 ResNet-18 的四阶段呼应（练习 :exref:`ex_resnet-densenet` 将一步步构建并训练它）。

<!--en:4ef70d83-->
DenseNet 用更少参数在 ImageNet 上追平了 ResNet 的准确率，作者将这一胜利归功于广泛的特征复用。不过它的实际短板在于激活内存。尽管*互不相同*的特征图数量仅随块深度线性增长，朴素实现却会在每一层分配一个全新、更宽的连结张量（及其规范化副本）并缓存供反向传播使用，导致显存占用随深度呈*二次方*增长——除非采用专门实现在反向传播时重算中间张量 :cite:`pleiss2017memory`。加性残差快捷连接完全避免了这笔内存开销，这也是加性跳跃连接成为整个深度学习通用默认配置的关键原因之一。

<!--en:c29e608b-->
尽管如此，连结式跳跃连接仍在另一个重要架构家族中占据核心地位：用于图像分割的 *U-Net* :cite:`Ronneberger.Fischer.Brox.2015`。它逐阶段对图像下采样，再上采样回全分辨率，将每张上采样特征图与编码器路径中对应的高分辨率特征图连结。由于每个空间尺度只做一次连结而非每层都连结，内存占用保持温和；同样的 U-Net 骨干后来也驱动了现代图像扩散模型（:numref:`sec_diffusion-images`）。

<!--en:30ac03ff-->
## 小结

<!--en:6208eea3-->
令人意外的是，在带批量规范化的普通网络中堆叠更多层反而会*抬高*相对较浅模型的训练损失，尽管更深架构的函数类严格包含较浅架构。残差块通过学习加性修正 $\mathbf{x} + g(\mathbf{x})$ 化解了这一退化问题：恒等映射现在位于 $g = 0$，快捷连接则随着深度增加保持梯度连贯与损失曲面平滑。在 Fashion-MNIST 上，56 层普通网络训练效果不如 20 层网络，而加上残差快捷连接后 56 层模型反超。将残差块与批量规范化组织为四个阶段，即得 ResNet-18（Fashion-MNIST 上 10 轮达约 93% 验证准确率），并可顺畅扩展至 150 层以上。ResNeXt 借助分组卷积在同等开销下拓宽瓶颈块，DenseNet 则以更高内存开销将加性快捷连接替换为特征连结。自此，残差连接成为几乎所有现代架构（包括 :numref:`chap_transformers` 的 Transformer）不可或缺的骨干。

<!--en:2294243a-->
## 练习

<!--en:1cfa2051-->
1. **Inception 块对比残差块**。在 GoogLeNet 的 `arch`（:numref:`sec_googlenet`）中，中间阶段的第二个块分支宽度为 $c_1 = 160$、$c_2 = (112, 224)$、$c_3 = (24, 64)$ 和 $c_4 = 64$，将 512 个输入通道映射到 512 个输出通道。将其与带恒等快捷连接的 512 通道 `Residual` 块对比：
    1. 统计两个块的卷积权重数与每输出像素乘加运算量（忽略偏置与批量规范化参数）。
    1. 分支输出为零的 `Residual` 块在非负输入上计算恒等映射（只要该块接在 ReLU 之后即可满足）；检查当 `conv2` 置零时 `bn2` 在训练与预测模式下的输出，并指出哪些 `bn2` 参数可使该块在两种模式下均为精确恒等映射。是否存在某种参数选择能使四分支 Inception 块在非负输入上计算恒等映射？

<!--en:3d66c141-->
1. **预激活顺序**。:citet:`He.Zhang.Ren.ea.2016*1` 将批量规范化与 ReLU 移至每层卷积*之前*（$\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$）并移除加法后的 ReLU，使每个块计算 $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$，拥有不受触碰的恒等高速路（与 :numref:`sec_densenet` 中 DenseNet 块内部顺序相同）。
    1. 对 $K$ 个堆叠的预激活块，用 $\mathbf{x}_0$ 和各分支输出表示 $\mathbf{x}_K$，并证明雅可比矩阵 $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ 包含精确的单位矩阵 $\mathbf{I}$ 作为加性项。
    1. 对 $K$ 个标准后激活 `Residual` 块（每个在加法后施加 ReLU），$\partial \mathbf{x}_K / \partial \mathbf{x}_0$ 中是什么因子替代了 $\mathbf{I}$？

<!--en:75ba313b-->
1. [code] **普通网络的梯度**。● :citet:`He.Zhang.Ren.ea.2016` 指出，带批量规范化的普通网络尽管随深度退化，却并未遭遇梯度消失。在 :numref:`subsec_plain_residual` 的四个 20 层和 56 层网络上验证这一点：
    1. 在初始化时和训练 1 轮后，在一个小批量上计算损失梯度，并对全部四个网络绘制每个卷积层权重梯度的 Frobenius 范数随层索引的变化曲线。56 层普通网络的梯度在靠近输入端处消失了吗？
    1. 将 56 层普通网络训练 20 轮而非 5 轮。它的训练损失能追上 20 层普通网络吗？

<!--en:c8b7e14f-->
1. [code] **ResNet-34 与 ResNet-50 瓶颈块**。● :citet:`He.Zhang.Ren.ea.2016` 的表 1 按阶段深度与块类型定义了 ResNet-18 至 ResNet-152。
    1. 用 `ResNet` 构造 ResNet-34（`arch=((3, 64), (4, 128), (6, 256), (3, 512))`），并将其参数量与 `ResNet18` 比较。
    1. ResNet-50 将两层 `Residual` 块替换为三层瓶颈块（$1 \times 1$ 将宽度缩小 $4\times$、$3 \times 3$、再用 $1 \times 1$ 恢复宽度——可由 `groups=1, bot_mul=0.25` 的 `ResNeXtBlock` 实现），阶段输出宽度扩大 $4\times$ 为 `(256, 512, 1024, 2048)`。比较一个宽度为 $4c$ 的 ResNet-50 瓶颈块与一个宽度为 $c$ 的 ResNet-34 `Residual` 块的参数量和乘加运算量，然后在 `ResNet` 的子类中重写 `stage` 以构造 ResNet-50 并核实总参数量。

<!--en:0bb65924-->
1. [code] **ResNet-D 下采样快捷连接**。在步幅为 2 的 `Residual` 块中，步幅 2 的 $1 \times 1$ 快捷卷积只采样每四个空间位置中的一个，丢弃其余三个。:citet:`He.Zhang.Zhang.ea.2019` 将其替换为步幅 2 的 $2 \times 2$ 平均汇聚，后接步幅 1 的 $1 \times 1$ 卷积与批量规范化。在 `Residual` 的子类中实现这一 ResNet-D 快捷连接，确认它不改变输出形状和参数量，并在多次运行中将其 10 轮 Fashion-MNIST 验证准确率与 `ResNet18` 比较。

<!--en:9e4e8c78-->
1. [code] **预激活 ResNet-18**。● 将 :citet:`He.Zhang.Ren.ea.2016*1` 的预激活块实现为 `Residual` 的变体，在 `ResNet` 的子类中重写 `stage` 将其堆叠，并将训练曲线与 `ResNet18` 比较。

<!--en:fecf63c0-->
1. [code] **DenseNet**。● 构建并训练 :numref:`sec_densenet` 中的 DenseNet，再核算其参数量与激活内存。
    1. 实现 `DenseBlock`，执行 `num_convs` 个 $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{3\times 3}\text{ without bias})$ 单元并将每次输出的 `growth_rate` 个通道沿通道轴连结到输入上，同时实现过渡层 $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{1\times 1}\text{ without bias} \to \textrm{AvgPool}_{2\times 2, s=2})$。在 3 通道输入上验证：含 2 层卷积、增长率为 10 的稠密块返回 $3 + 10 + 10 = 23$ 个通道，而 10 通道的过渡层将其压缩至 10 个通道并将高宽减半。
    1. 由 `ResNet` 的输入主干、四个各含 4 层卷积且增长率为 32 的稠密块、在相邻稠密块间将通道减半的过渡层，以及置于 `ResNet` 分类头之前的 $\textrm{BN} \to \textrm{ReLU}$ 组装出 DenseNet。在 $96 \times 96$ Fashion-MNIST 上训练它，并将参数量、验证准确率与单轮耗时与 `ResNet18` 比较。
    1. 考虑一个在 $c$ 通道输入上由 $n$ 层卷积各输出 $r$ 个通道的稠密块，对比 $n$ 个恒定宽度 $c$ 的 `Residual` 块。在保留每个连结输入张量供反向传播使用的朴素实现中，第 $i$ 层卷积消耗多少个通道？它们在 $i = 1, \ldots, n$ 上的总和是多少？取 $c = 64, r = 32, n = 6$，将该总和与 $n$ 个残差块保留的 $2nc$ 个通道以及 :citet:`pleiss2017memory` 仅存储的 $c + nr$ 个互异通道作比较。
   :exlabel:`ex_resnet-densenet`

<!--en:a60bc53b-->
[讨论](https://d2l.discourse.group/t/85)

<!--en:3813142b-->
[讨论](https://d2l.discourse.group/t/86)

<!--en:8ff75b28-->
[讨论](https://d2l.discourse.group/t/8737)

<!--en:21ad2648-->
[讨论](https://d2l.discourse.group/t/18006)

<!--en:b6e21988-->
残差网络：ResNet、ResNeXt 与 DenseNet<br>**退化悖论 · 嵌套函数类 · 加性快捷连接 · ResNet-18 · 分组卷积与连结**

<!--en:2270986f-->
::: {.slide title="深层普通网络中的退化悖论"}

<!--en:0156804f-->
[动机与优化谜题]{.kicker}

<!--en:2fdab455-->
- **更深的普通网络训练集拟合更差**：56 层普通卷积网络最终的*训练*损失（$\approx 0.28$）高于 20 层普通网络（$0.20$），排除过拟合。

<!--en:0abde548-->
- **构造性存在证明**：复制 20 层网络并令其余 36 层为恒等映射 $f(\mathbf{x}) = \mathbf{x}$，证明损失 $\le 0.20$ 的更深解必然存在——只是 SGD 无法跨普通非线性层逼近 $f(\mathbf{x}) = \mathbf{x}$。

<!--en:312c253c-->
::: {.slide title="嵌套函数类保证单调改进"}

<!--en:5e8a4952-->
[理论框架]{.kicker}

<!--en:d926bdde-->
考虑一组尝试逼近目标映射 $f^*$ 的模型族 $\mathcal{F}_1, \mathcal{F}_2, \ldots, \mathcal{F}_K$：

<!--en:148e4bc2-->
- **非嵌套类（$\mathcal{F} \not\subseteq \mathcal{F}'$）**：扩充层而不保留既有映射，可能使整个函数类偏离 $f^*$。

<!--en:e5cc70df-->
- **嵌套类（$\mathcal{F} \subseteq \mathcal{F}'$）**：保证可达最优损失绝不随深度恶化：
  $$\mathcal{F} \subseteq \mathcal{F}' \implies \min_{f \in \mathcal{F}'} L(f) \le \min_{f \in \mathcal{F}} L(f)$$

<!--en:87f897b9-->
- **优化鸿沟**：普通层 $\textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x}))$ 在 $\mathbf{x} \ge 0$ 上*能够*表示 $\mathbf{x}$，理论上函数类已嵌套——但恒等映射藏在 SGD 难以抵达的棘手内部权重配置处。

<!--en:6d68295f-->
::: {.slide title="残差块：学习对恒等映射的修正"}

<!--en:836521cf-->
[残差块]{.kicker}

<!--en:352c74d5-->
残差块不再强迫堆叠块直接参数化目标映射 $f(\mathbf{x})$，而是学习*残差*修正 $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$，并通过快捷连接把输入加回：

<!--en:cba7621a-->
- **恒等映射位于原点（$g(\mathbf{x}) = \mathbf{0}$）**：
  $$f(\mathbf{x}) = \mathbf{x} + g(\mathbf{x})$$

<!--en:19a9f8bd-->
- **轻松退化为恒等映射**：只需将残差分支 $g$ 的权重（或末层批量规范化的 $\gamma_2, \beta_2$）推向零即可恢复 $\mathbf{x}$。

<!--en:f107f1ae-->
- **围绕恒等映射的预条件**：即使 $g(\mathbf{x}) \neq \mathbf{0}$，在 $\mathbf{x}$ 附近学习微小扰动修正也远比从零学习近恒等坐标变换良态。

<!--en:ede30e22-->
::: {.slide title="贯穿深度的恒等梯度高速路"}

<!--en:45a1a20f-->
[反向雅可比分析]{.kicker}

<!--en:958253b1-->
- **加性单位阵 $\mathbf{I}$**：展开为 $\mathbf{x}_L = \mathbf{x}_\ell + \sum g_k$，使上游梯度 $\partial L / \partial \mathbf{x}_L$ 无需连乘中间权重矩阵即可直达早期层 $\mathbf{x}_\ell$。

<!--en:dbc5ca70-->
::: {.slide title="恒等快捷连接与 1×1 投影快捷连接"}

<!--en:c92c7fa9-->
[块拓扑]{.kicker}

<!--en:5d018d98-->
ResNet 基础 `Residual` 块堆叠两层无偏置 $3\times 3$ 卷积与批量规范化，在第二个 ReLU 前加上快捷路径，维度变化时改用 $1\times 1$ 投影：

<!--en:e249fb2e-->
- **恒等快捷连接（左，同形状）**：当 $c_{\textrm{o}} = c_{\textrm{i}}$ 且步幅 $s = 1$ 时直接相加 $\mathbf{x}$，**零额外参数**。

<!--en:d69c0764-->
- **投影快捷连接（右，下采样）**：当 $c_{\textrm{o}} \neq c_{\textrm{i}}$ 或步幅 $s = 2$ 时，步幅 $s$ 的 $1\times 1$ 卷积 + 批量规范化将 $\mathbf{x}$ 投影到匹配的空间尺寸与通道宽度。

<!--en:878951c7-->
- **零分支条件**：令第二个批量规范化的 $\gamma_2 = \beta_2 = 0$，在训练与评估模式下均可将残差分支清零，在 $\mathbf{x} \ge 0$ 上恢复 $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$。

<!--en:b75c468c-->
::: {.slide title="实现残差块" except="jax"}

<!--en:a4fbb6b9-->
[代码实现]{.kicker}

<!--en:7238f9e5-->
设置 `use_1x1conv` 或 `strides != 1` 会启用 $1\times 1$ 投影快捷连接 `conv3` + `bn3`：

<!--en:cb5c1623-->
::: {.slide title="实现残差块：卷积部分" only="jax"}

<!--en:a4fbb6b9-2-->
[代码实现]{.kicker}

<!--en:7238f9e5-2-->
设置 `use_1x1conv` 或 `strides != 1` 会启用 $1\times 1$ 投影快捷连接 `conv3` + `bn3`：

<!--en:376dc88d-->
::: {.slide title="实现残差块：快捷连接与前向传播" only="jax"}

<!--en:fd54fe25-->
::: {.slide title="验证保形与步幅 2 下采样"}

<!--en:b1e57915-->
[块形状检查]{.kicker}

<!--en:f80f8026-->
::: {.slide title="对照实验：20 层与 56 层普通网络及残差网络"}

<!--en:609d293c-->
[复现退化现象]{.kicker}

<!--en:a6240732-->
为在 $28\times 28$ Fashion-MNIST 上干净检验退化，构造 `DeepNet`（$6n+2$ 层：16 通道 $3\times 3$ 输入主干、宽度 16/32/64 的三阶段各 $n$ 块与汇聚线性头），在 $n=3$（20 层）与 $n=9$（56 层）上对比 `plain_block` 与 `Residual`：

<!--en:9489ec14-->
- **普通网络退化（$56 > 20$ 损失）**：56 层普通网络（红虚线）每轮都严格位于 20 层普通网络（蓝虚线）*上方*，最终训练损失为 **$0.25\text{--}0.30$ 对比 $0.20$**。

<!--en:4b933554-->
- **残差连接逆转排序（$56 < 20$ 损失）**：主干零增参即可让 56 层 ResNet（红实线）降至 **$0.15\text{--}0.17$**，击败两个 20 层模型（$\approx 0.19$）。

<!--en:bd41cc28-->
::: {.slide title="ResNet-18 架构：输入主干、四阶段与汇聚头"}

<!--en:1cb9acb5-->
[ResNet-18 架构]{.kicker}

<!--en:4d7d3831-->
在完整尺度上，ResNet 将四个残差阶段嵌入 GoogLeNet 的输入主干–主体–分类头模板：

<!--en:cb9e0c1b-->
- **4× 下采样输入主干（1 权重层）**：64 通道步幅 2 的 $7\times 7$ 卷积（$p=3$）+ BN + ReLU + 步幅 2 的 $3\times 3$ 最大汇聚（$p=1$），将 $96\times 96 \to 24\times 24$。

<!--en:7402d91d-->
- **四残差阶段（16 权重层）**：每阶段在宽度 $(64, 128, 256, 512)$ 下堆叠 2 个 `Residual` 块。第 1 阶段保持 $24\times 24$；第 2–4 阶段以步幅 2 投影块开头（$24$ $\to$ $12$ $\to$ $6$ $\to$ $3$）。

<!--en:f029ef7a-->
- **汇聚分类头（1 权重层）**：全局平均汇聚 + $512 \to 10$ 线性层（$1 + 16 + 1 = 18$ 层，**11.18M 参数**）。

<!--en:9bfa17c0-->
::: {.slide title="ResNet-18 的阶段构造与形状追踪" layout="tall-output"}

<!--en:a1b2534c-->
[阶段模板与形状]{.kicker}

<!--en:d50d524c-->
在 `ResNet.stage` 中，第 2、3、4 阶段的首个块（`not first_block`）将高宽减半并使通道翻倍：

<!--en:906819fe-->
::: {.slide title="在 Fashion-MNIST 上训练 ResNet-18"}

<!--en:3078e51d-->
[实验证据]{.kicker}

<!--en:e48c6213-->
由于每层卷积后都有批量规范化，ResNet-18 在 $96\times 96$ Fashion-MNIST 上以峰值学习率 $\eta_0 = 0.1$ 训练 10 轮十分稳定：

<!--en:653412df-->
- **以少于 VGG $4\times$ 的权重达高准确率**：以 $11.2\text{M}$ 参数（$96\times 96$ 下 $319\text{M}$ 次乘加）达到 **$\approx 93\%$** 验证准确率，追平四分之一宽度 VGG（$224\times 224$ 下 $43.1\text{M}$ 参数）。

<!--en:de20ae78-->
- **缺乏现代正则化下的记忆鸿沟**：ResNet-18 训练损失低于 $0.01$ 而验证损失停在 $0.27$ 附近——引出 §{sec_training_recipes} 的数据增广与正则化方案。

<!--en:3f3fd74a-->
::: {.slide title="ResNeXt：借分组卷积拓宽瓶颈"}

<!--en:ce700238-->
[ResNeXt 与基数]{.kicker}

<!--en:fb7cd37a-->
通道宽度翻倍会使稠密卷积开销增至四倍（$c_{\textrm{i}} c_{\textrm{o}} k^2$）。*ResNeXt*（Xie 等，2017）将 $3\times 3$ 卷积划分为 $g$ 个独立分组（*基数*），在同等开销下拓宽内部瓶颈：

<!--en:63b8636d-->
- **分组 $3\times 3$ 节省**：把 $b$ 个瓶颈通道分成 $g$ 组（每组 $b/g$ 通道），将 $3\times 3$ 权重按因子 $g$ 缩减，从 $9b^2$ 降至 $9(b/g)^2 \cdot g = 9b^2/g$。

<!--en:dbeabe0f-->
- **全对全 $1\times 1$ 混合**：将分组 $3\times 3$ 层夹在两层稠密 $1\times 1$ 卷积（$c \to b$ 与 $b \to c$，耗 $2cb$ 权重）之间，使各组在每个块内交换信息。

<!--en:60e6ed72-->
- **同等开销更宽瓶颈**：ResNet-50（$c=256, b=64, g=1$）用 $2(256)(64) + 9(64^2) = 69{,}632$ 权重；ResNeXt-50（$b=128, g=32$）将瓶颈宽翻倍至 $128$，仅用 $2(256)(128) + 9(128^2)/32 = 70{,}144$ 权重（+0.7%），ImageNet top-1 错误率从 **23.9% 降至 22.2%**。

<!--en:498b2b8d-->
::: {.slide title="实现 ResNeXt 块" except="jax,tensorflow"}

<!--en:9b7d005a-->
[ResNeXt 代码]{.kicker}

<!--en:3a085d5d-->
`ResNeXtBlock` 将 `Residual` 与 ResNet-50 瓶颈统一为单个可复用模块：

<!--en:ab635393-->
::: {.slide title="实现 ResNeXt 块：卷积部分" only="jax"}

<!--en:9b7d005a-2-->
[ResNeXt 代码]{.kicker}

<!--en:3a085d5d-2-->
`ResNeXtBlock` 将 `Residual` 与 ResNet-50 瓶颈统一为单个可复用模块：

<!--en:ff43aa48-->
::: {.slide title="实现 ResNeXt 块：快捷连接与前向传播" only="jax"}

<!--en:9bbd7673-->
::: {.slide title="实现 ResNeXt 块：卷积部分" only="tensorflow"}

<!--en:9b7d005a-3-->
[ResNeXt 代码]{.kicker}

<!--en:3a085d5d-3-->
`ResNeXtBlock` 将 `Residual` 与 ResNet-50 瓶颈统一为单个可复用模块：

<!--en:f2c5645c-->
::: {.slide title="实现 ResNeXt 块：快捷连接与前向传播" only="tensorflow"}

<!--en:d23096d6-->
::: {.slide title="DenseNet：连结与二次方激活内存"}

<!--en:f60f1971-->
[DenseNet 与跳跃拓扑]{.kicker}

<!--en:8cd321fd-->
*DenseNet*（Huang 等，2017）不再相加 $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$，而是将每层输出的*增长率* $r$ 个通道连结到此前全部特征图上：

<!--en:7394b097-->
- **显式特征复用**：
  $$\mathbf{x}_k = [\mathbf{x}_{k-1},\; f_k(\mathbf{x}_{k-1})]$$
  在 $c$ 通道输入上经 $n$ 层后，张量有 $c + n r$ 个通道；过渡层（$1\times 1$ 卷积 + $2\times 2$ 平均汇聚）在稠密块间压缩宽度。

<!--en:074c3fd7-->
- **为何加性快捷连接在实践中胜出（显存陷阱）**：朴素 DenseNet 在每层 $i=1,\ldots,n$ 都为反向传播分配宽 $c + (i-1)r$ 的新连结缓冲区，耗费 $\sum_{i=1}^n (c + (i-1)r) = nc + \frac{n(n-1)}{2}r = \Theta(n^2 r)$ 激活内存（例如 $n=24, c=64, r=32$ 时需 $10{,}368$ 通道，对比 ResNet 仅 $3{,}072$）。

<!--en:939e954f-->
::: {.slide title="预激活 ResNet 与 U-Net 跳跃连接"}

<!--en:274d47c8-->
[变体与扩展]{.kicker}

<!--en:80eceb16-->
- **预激活 ResNet（He 等，2016b）**：将 $\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$ 移入 $g(\mathbf{x})$ 并移除加后 ReLU，在任意深度维持精确的 $\mathbf{I}$ 雅可比。

<!--en:c258091b-->
- **ResNet-D 快捷连接（He 等，2019）**：在步幅 1 的 $1 \times 1$ 卷积前加步幅 2 的 $2 \times 2$ 平均汇聚，采样 100% 像素而非 25%。

<!--en:207e858a-->
::: {.slide title="概念自测：快捷连接、ResNeXt 与 DenseNet"}

<!--en:26a317d8-->
[概念自测]{.kicker}

<!--en:475a3a2c-->
完成以下三道设计计算：

<!--en:2d7fb78f-->
1. **步幅 2 快捷连接陷阱（ResNet-D）**：在 $24\times 24$ 特征图上的步幅 2 `Residual` 块中，`conv3` 是步幅为 2 的 $1\times 1$ 卷积。`conv3` 实际读取了 $24\times 24$ 输入空间位置的几分之几？ResNet-D 如何修复这一问题？

<!--en:25b2759a-->
2. **ResNet-50 对比 ResNeXt-50 块 FLOPs**：取 $c = 512$，验证 ResNet-50 瓶颈块（$b = 128, g = 1$）与 ResNeXt-50 块（$b = 256, g = 32$）的参数量几乎相同。

<!--en:24782c56-->
3. **DenseNet 通道增长**：某稠密块接收 $c = 64$ 个通道，运行 $n = 4$ 层、增长率 $r = 32$。最终生成多少个输出通道？全部 4 层卷积合计读取多少输入通道？

<!--en:557b98b6-->
**答案**：

<!--en:17dd4b9e-->
1. 步幅 2 的 $1\times 1$ 核只采样偶数行偶数列——即 **$1/4$（25%）的空间像素**，丢弃其余 $75\%$。ResNet-D 在步幅 1 的 $1\times 1$ 卷积前加无参数的步幅 2 的 $2\times 2$ 平均汇聚层，使全部像素均参与贡献。

<!--en:f2aecbad-->
2. **ResNet-50**：$2(512)(128) + 9(128^2) = 131{,}072 + 147{,}456 = 278{,}528$ 个权重。**ResNeXt-50**：$2(512)(256) + 9(256^2)/32 = 262{,}144 + 18{,}432 = 280{,}576$ 个权重（瓶颈宽 $2\times$ 而权重差 $<0.8\%$）。

<!--en:c55fdc02-->
3. 输出宽度为 $64 + 4(32) = 192$ 通道。4 层合计读取 $64 + 96 + 128 + 160 = 448$ 个连结后的输入通道。

<!--en:3f4e4f9a-->
::: {.slide title="小结：残差网络的核心要点"}

<!--en:d018528e-->
[小结]{.kicker}

<!--en:277a8607-->
- **ResNet（$\mathbf{x} + g(\mathbf{x})$）**：将恒等映射置于 $g=0$（$\mathcal{F} \subseteq \mathcal{F}'$），以 $O(n \cdot c)$ 激活内存治愈深层普通网络退化。

<!--en:08978f77-->
- **ResNeXt（$g$ 分组）**：将 $3 \times 3$ 权重降至 $9b^2/g$，在同等 FLOPs 下将瓶颈宽度 $b$ 翻倍。

<!--en:7fab2417-->
- **DenseNet（$[\mathbf{x}, f(\mathbf{x})]$）**：以增长率 $r$ 连结特征，朴素激活内存为 $O(n^2 r)$。
