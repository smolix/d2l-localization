<!--en:c3e528a8-->
# 现代卷积神经网络

<!--en:fcbebf97-->
掌握了卷积层机制与 LeNet（:numref:`chap_cnn`）之后，我们现在回顾卷积架构设计长达十年的演进历程：从 2012 年 AlexNet 在 ImageNet 上的突破，到 2020 年代初卷积网络与视觉 Transformer 之间的对话。我们不把每个里程碑模型当作孤立的标本，而是追问究竟是什么瓶颈催生了每一步设计，并把一套不断累积的工具箱贯穿全章。

<!--en:b5e7c447-->
开篇几节从手工拼接单层迈向模块化构建块。AlexNet（:numref:`sec_alexnet`）展示了大规模标注数据集与 GPU 汇合后，端到端特征学习如何超越手工设计的视觉流水线，它引入了 ReLU 激活函数、暂退法、数据增广以及贯穿全章复用的预热–余弦学习率调度，同时也暴露出卷积计算量与全连接头参数量之间的剧烈失衡。VGG、网络中的网络（NiN）与 GoogLeNet（:numref:`sec_blocks`）通过以下方式化解这一失衡：将网络组织为可重复的 $3 \times 3$ 块，用 $1 \times 1$ 卷积逐像素混合通道，用全局平均汇聚取代庞大的全连接头，并在“输入主干–主体–分类头”布局中组合多尺度并行分支。

<!--en:4e79ff87-->
中间几节着力扩展网络深度与硬件效率。规范化层（:numref:`sec_batch_norm`）在小批量或单个样本内对中间激活值做标准化，使隐藏层对权重尺度不敏感，并将可用学习率范围拓宽数个数量级。残差网络（:numref:`sec_resnet`）借助加性跳跃连接 $\mathbf{x} + g(\mathbf{x})$（在 $g = 0$ 时保持恒等映射）解决了深层普通堆叠的优化退化问题，随后又通过分组卷积（ResNeXt）和特征连结（DenseNet）扩展残差块。高效卷积网络（:numref:`sec_efficient_cnns`）借助深度可分离分解、倒置瓶颈、复合缩放、挤压与激励门控以及结构重参数化，将延迟、显存与能耗提升到与准确率同等重要的位置，同时揭示了为什么运算次数常常与 GPU 实际挂钟时间背离。

<!--en:e931cb7c-->
收尾几节将训练方法与网络架构解耦。现代训练方案（:numref:`sec_training_recipes`）表明，当代优化与正则化技术——AdamW、余弦预热、标签平滑、Mixup、CutMix、随机深度与权重平均——仅靠自身就能让未改动架构的 ResNet 在 ImageNet 上将准确率提升数个百分点。固定这套训练方案后，ConvNeXt（:numref:`sec_convnext`）逐步将 ResNet 现代化，在不使用注意力的前提下追平层级视觉 Transformer；卷积设计空间（:numref:`sec_cnn-design`）则通过比较采样模型总体的经验误差分布，提炼出 RegNet 家族简洁的结构规则。

<!--en:e0422d3d-->
现代卷积神经网络<br>**AlexNet · 构建块 · 规范化 · 残差连接 · 高效卷积网络 · 训练方案 · ConvNeXt · RegNet**

<!--en:c9a3fb38-->
::: {.slide title="为何单纯堆叠更多 LeNet 层会失效"}

<!--en:acc8203e-->
[核心问题]{.kicker}

<!--en:8e2134cc-->
- **信号衰减与退化**：Sigmoid 将梯度按 $\le 1/4^L$ 缩小；即便加上 ReLU + BN，56 层普通网络的训练效果仍不如 20 层网络（损失 $\approx 0.28$ 对比 $0.20$）。

<!--en:42c9fb0c-->
- **92% 全连接头膨胀与 FLOPs 与延迟背离**：AlexNet/VGG 将 $>92\%$ 权重塞进分类头；深度卷积将 MAC 削减 $8\times$，却撞上 GPU 访存带宽墙。

<!--en:8dc95df8-->
- **训练方案混淆效应**：仅凭现代训练方案（LAMB、BCE 损失、RandAugment/Mixup/CutMix、600 轮）就能为原版 ResNet-50 提升 $4.3$ 个百分点（$76.1\% \to 80.4\%$）。

<!--en:38b564de-->
::: {.slide title="全章架构工具箱"}

<!--en:99e0030a-->
[本章路线图]{.kicker}

<!--en:a7bdbd8d-->
- **§§{sec_alexnet}–§{num:sec_blocks}（AlexNet、VGG、NiN、GoogLeNet）**：在输入主干–主体–分类头模板中整合 ReLU、暂退法、$3 \times 3$ 块、$1 \times 1$ 瓶颈与全局平均汇聚。

<!--en:c5d48b77-->
- **§§{sec_batch_norm}–§{num:sec_resnet}（规范化与残差）**：批量/层/组规范化、加性跳跃连接 $\mathbf{x} + g(\mathbf{x})$、分组 ResNeXt 块与 DenseNet 连结。

<!--en:136cab62-->
- **§§{sec_efficient_cnns}–§{num:sec_cnn-design}（高效网络、训练方案、ConvNeXt、RegNet）**：深度可分离分解、RepVGG 融合、AdamW/Mixup/EMA、$7 \times 7$ ConvNeXt 块与总体误差 CDF。

<!--en:a2a396a1-->
::: {.slide title="三条贯穿全章的设计不变量"}

<!--en:acd261d6-->
[核心心智模型]{.kicker}

<!--en:c98fd784-->
- **1. 单位 FLOP 感受野与 GAP**：堆叠 $3 \times 3$ 卷积以更少参数与更多非线性覆盖 $5 \times 5$（$18c^2$ 对比 $25c^2$）或 $7 \times 7$（$27c^2$ 对比 $49c^2$）；GAP 移除 43M 参数的分类头。

<!--en:b524125d-->
- **2. 尺度不变性与嵌套函数类**：$\textrm{BN}(a\mathbf{w}^\top\mathbf{h}) = \textrm{BN}(\mathbf{w}^\top\mathbf{h})$，且 $\mathbf{x} + g(\mathbf{x})$ 在 $g=0$ 时保持恒等映射（$\mathcal{F} \subseteq \mathcal{F}'$）。

<!--en:7d7f0815-->
- **3. 分解与算术强度**：深度可分离卷积将 MAC 降至 $1/c_\textrm{o} + 1/k^2 \approx 1/9$，但每次访存仅做 $9$ 次 MAC（对比普通卷积 $9c_\textrm{o}$ 次）。

<!--en:e47006f5-->
::: {.slide title="受控 Fashion-MNIST 贯穿基准"}

<!--en:343fa0a9-->
[实验对比]{.kicker}

<!--en:e8dd206b-->
- **AlexNet $\to$ Quarter-VGG / ResNet-18**：准确率从 $91\%$ 升至 $93\text{--}94\%$，同时参数量从 $46.8\textrm{M}$ 降至 $11.2\textrm{M}$（加 GAP 仅 $0.6\textrm{M}$）。

<!--en:9616121d-->
- **BNLeNet 与 ResNet-56**：批量规范化将可用学习率带宽拓宽 $300\times$（$\eta_0 \in [0.03, 10]$）；残差连接逆转了 56 层网络退化。

<!--en:684beff0-->
- **ConvNeXt 与 RegNetX32**：以 $3.38\textrm{M}$ 和 $0.52\textrm{M}$ 参数（缩小 $21\times$）追平 ResNet-18（$\approx 94\%$）。
