<!--en:7902ddfd-->
# 延伸阅读

<!--en:73a3f808-->
在本章中，你构建了现代长上下文模型与注意力配对使用的各类循环层，将其渊源追溯至 LSTM，并测量了固定大小状态耗尽容量的临界点。这一领域的大多数文献问世尚不足五年，其中并非全部都会经受住时间考验。本节综述本章未及展开的扩展与开放问题，并列出参考实现与教程。

<!--en:612fedb7-->
## 循环与注意力的结合

<!--en:1ef2b51a-->
### 实践中的混合模型

<!--en:aa35300a-->
:numref:`sec_hybrids` 的练习提出了混合架构需要多少注意力以及应放在堆叠何处两个问题；第三个问题则是滑动窗口注意力能否取代全局注意力。:citet:`Waleffe.Byeon.Riach.ea.2024` 在参数量匹配的 8B 模型对比中，将 24 个 Mamba-2 层与 4 个注意力层混合（含 MLP 在内约占全部层的 8%），把 Mamba-2 层放在最底层以省去位置嵌入，并将注意力层均匀间隔排布。在这一比例下，混合模型在全部十二项标准基准上追平或超越了 Transformer，而纯 Mamba 模型则在五样本 MMLU 与电话簿检索上落后。

<!--en:4989e43e-->
生产级模型的具体配比各有不同：Qwen3-Next :cite:`Qwen.Team.2025` 与 Kimi Linear :cite:`Kimi.Team.2025b` 在 Delta 法则循环层（:numref:`sec_deltanet`）周围每四层配一个注意力层，Jamba :cite:`Lieber.Lenz.Bata.ea.2024,Jamba.Team.2024` 每八层配一个，Nemotron-H :cite:`NVIDIA.2025` 则保留 Mamba-2 层。Griffin :cite:`De.Smith.Fernando.ea.2024` 完全舍弃了全局注意力，将两个门控对角循环层与一个滑动窗口注意力层交错（:numref:`sec_windowed-linear-attention`）；由于窗口只保留最近 $w$ 个词元，一旦上下文超过窗口宽度，精确查找就会退化。

<!--en:7c7b05c9-->
### 从 Transformer 蒸馏

<!--en:0d2fecc1-->
与其从零预训练循环或混合模型，还可以用预训练 Transformer 的注意力投影初始化矩阵状态层（:numref:`sec_matrix-state`）并进行蒸馏转换。:citet:`Wang.Paliotta.May.ea.2024` 保留一部分注意力层构成混合模型，而 :citet:`Bick.Li.Xing.ea.2024` 则用 3B–5B 词元（不到原预训练预算的 1%）循序渐进地对齐注意力图、隐藏状态与最终输出。

<!--en:c931a33c-->
### 介于固定状态与完整缓存之间

<!--en:b73440ae-->
两类设计在固定大小状态与完整 KV 缓存之间插值。Based :cite:`Arora.Eyuboglu.Zhang.ea.2024` 将 $\exp(\mathbf{q}^\top\mathbf{k})$ 的二阶泰勒近似与精确滑动窗口注意力配对，直接在状态大小与回忆能力之间权衡。对数线性注意力（Log-linear attention） :cite:`Guo.Yang.Goel.ea.2025` 为每个二进历史块（越往过去长度翻倍）维护一个矩阵状态，使内存按 $O(\log T)$ 增长，并可直接应用于 Mamba-2 与门控 DeltaNet。

<!--en:7cbafdb7-->
## 写入矩阵记忆

<!--en:94200efd-->
### 固定状态模型的表达能力

<!--en:2546ce6c-->
无论状态多大，某些顺序任务仍然超出对角或时不变线性循环的能力范围。例如，在一系列交换操作中追踪五个杯子下的小球——即在对称群 $S_5$ 中复合置换。:citet:`Merrill.Petty.Sabharwal.2024` 证明，带有对角或固定转移的状态空间模型（包括 S4 与 Mamba）与 Transformer 一样，只能计算常数深度阈值电路类 $\mathsf{TC}^0$ 中的函数。而五个及以上元素的置换复合是 $\mathsf{NC}^1$（对数深度电路）完全问题，因此除非 $\mathsf{TC}^0 = \mathsf{NC}^1$，否则落在 $\mathsf{TC}^0$ 之外。（若只有三或四个杯子，对称群可解，仍位于 $\mathsf{TC}^0$ 之内。）

<!--en:f8e23517-->
由于 Delta 法则的转移 $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top$ 既依赖输入又非对角，$\mathsf{TC}^0$ 障碍并不能排除它。然而 :citet:`Grazzi.Siems.Franke.ea.2025` 表明，在有限精度下，任何转移特征值严格落在 $[0, 1]$ 内的线性循环都无法在任意长度上计算奇偶校验，因而也无法追踪交换。标准 `GatedDeltaNet` 通过 sigmoid 取 $\beta_t \in (0, 1)$，落在该限制之下。允许 $\beta_t \in (0, 2)$ 则让转移能够取得负特征值：当 $\beta_t = 2$ 且键为 $(\mathbf{e}_i - \mathbf{e}_j)/\sqrt{2}$ 时，$\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ 正是交换坐标 $i$ 与 $j$ 的反射。:numref:`subsec_dn-state-tracking` 在奇偶校验上训练了这一变体。

<!--en:3f6b1545-->
### 广义 Delta 法则、指数门与网络记忆

<!--en:c04474bb-->
- **广义 Delta 法则**。RWKV-7 :cite:`Peng.Zhang.Goldstein.ea.2025` 解绑了 Delta 法则的秩一投影：每个坐标按各自速率衰减，沿一个键向量擦除、沿另一个不同键向量写入，得到能识别任意正则语言的非对称转移。DeltaProduct :cite:`Siems.Carstensen.Zela.ea.2025` 在每个词元处复合多个反射 $\prod_i (\mathbf{I} - \beta_i\mathbf{k}_i\mathbf{k}_i^\top)$，使单步即可表示更高秩的置换。

<!--en:bb0b5dc5-->
- **指数门**。sigmoid 输入门将任意单个词元的写入权重封顶在 $1$。xLSTM 中的 mLSTM :cite:`Beck.Poppel.Spanring.ea.2024,Beck.Poppel.Lippe.ea.2025` 采用指数输入门，搭配运行规范化状态与 :numref:`sec_attention-at-scale` 的在线对数最大值稳定化。

<!--en:2ccd6ad0-->
- **网络记忆**。TTT :cite:`Sun.Li.Dalal.ea.2024` 与 Titans :cite:`Behrouz.Zhong.Mirrokni.2025` 推广了 :numref:`sec_deltanet` 的在线梯度视角，将矩阵 $\mathbf{S}_t$ 替换为按逐词元梯度步更新的线性层或小型 MLP（Titans 中还加入了动量与权重衰减）。非线性快权重每字节状态能否比同等参数量的矩阵回忆更多关联，仍是开放问题。

<!--en:4a2e0640-->
## 状态空间模型与长卷积

<!--en:39f0ce63-->
### 通过多项式投影实现记忆

<!--en:7f7109f7-->
:numref:`sec_ssm` 将 S4D 的衰减率初始化为 $\lambda_n = -n$。这一选择源自 HiPPO :cite:`Gu.Dao.Ermon.ea.2020`，它维护输入历史 $x(s)$（$s \le t$）的最佳 $(N-1)$ 次正交多项式逼近系数。这些系数满足带固定下三角 HiPPO 矩阵 $\mathbf{A}$ 的线性常微分方程。S4 :cite:`Gu.Goel.Re.2022` 使系统变为时不变（对应指数扭曲历史上的勒让德多项式 :cite:`Gu.Johnson.Timalsina.ea.2023`），并将 $\mathbf{A}$ 分解为正规矩阵加低秩修正以加速核求值。S4D :cite:`Gu.Gupta.Goel.Re.2022` 表明，仅保留对角元素（复特征值或实对角 $-1, \ldots, -N$）即可用极简机制恢复几乎相同的性能。S5 :cite:`Smith.Warrington.Linderman.2023` 用单个经并行扫描（:numref:`subsec_parallel-scans`）求值的多输入多输出对角 SSM 替换逐通道标量 SSM，Gu 的博士论文 :cite:`Gu.2023` 系统总结了这一脉络。

<!--en:b85a1f39-->
### Mamba 的继任者、直接线性循环与长卷积

<!--en:663c5fb6-->
- **Mamba-2 与 Mamba-3**。Mamba-2 :cite:`Dao.Gu.2024` 在每个头内共享标量衰减，从而将训练化为 :numref:`sec_matrix-state` 的矩阵乘法分块形式。Mamba-3 :cite:`Lahoti.Li.Chen.ea.2026` 引入梯形离散化、用于旋转追踪的复数状态以及提升自回归解码期间算术强度的多输入更新。

<!--en:41f26e23-->
- **线性循环单元（LRU）**。:citet:`Orvieto.Smith.Gu.ea.2023` 直接用单位圆盘内的复特征值及输入规范化 $\sqrt{1 - |\lambda|^2}$ 参数化离散对角循环，在 Long Range Arena 上追平连续时间 SSM，并启发了 Griffin 所用的实值 RG-LRU。

<!--en:f884f3ad-->
- **长卷积**。H3 :cite:`Fu.Dao.Saab.ea.2023` 将移位 SSM 与乘法结合 SSM 串联，Hyena :cite:`Poli.Massaroli.Nguyen.ea.2023` 则完全以隐式参数化的全长滤波器取代 SSM 核，通过 FFT 在 $O(T \log T)$ 时间内求值。由于一般长卷积缺乏支持 $O(1)$ 解码的紧凑循环状态，语言模型大多青睐循环 SSM，而长卷积在基因组学中依然流行。

<!--en:0a293908-->
## 超越语言

<!--en:93ad1fb9-->
在语言建模之外，对图像块的双向扫描驱动了 Vision Mamba :cite:`Zhu.Liao.Zhang.ea.2024` 与 VMamba :cite:`Liu.Tian.Zhao.ea.2024`；多尺度 S4 堆叠在 SaShiMi :cite:`Goel.Gu.Donahue.ea.2022` 中建模原始音频波形；而百万核苷酸级基因组上下文则由 HyenaDNA :cite:`Nguyen.Poli.Faizi.ea.2023` 的长卷积或 Caduceus :cite:`Schiff.Kao.Gokaslan.ea.2024` 的反向互补等变双向 Mamba 层建模。

<!--en:30616fcb-->
## 参考实现与教程

<!--en:471ed40c-->
- **实现**：[The Annotated S4](https://srush.github.io/annotated-s4/)（Rush 与 Karamcheti，2022）逐行构建完整的 S4；[state-spaces/mamba](https://github.com/state-spaces/mamba)（Gu 与 Dao）提供参考 Mamba 与 Mamba-2 的 `ssd_minimal` 实现，[mamba-minimal](https://github.com/johnma2006/mamba-minimal) 提供单文件 PyTorch 版 Mamba（:numref:`sec_mamba`）；[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) 提供 GLA、DeltaNet 与门控 DeltaNet 的 Triton 核（:numref:`sec_matrix-state` 与 :numref:`sec_deltanet`）；[Gated DeltaNet for Linear Attention](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet)（Raschka，2025）提供从零构建门控 DeltaNet 混合模型的教程；[zoology](https://github.com/HazyResearch/zoology) 提供 :numref:`sec_matrix-state` 与 :numref:`sec_hybrids` 所用的合成联想回忆测试套件。

<!--en:46cc938d-->
- **解读与综述**：[On the Tradeoffs of SSMs and Transformers](https://goombalab.github.io/blog/2025/tradeoffs/) 与 [State Space Duality (Mamba-2), parts I–IV](https://goombalab.github.io/blog/2024/mamba2-part1-model/)（Gu 与 Dao，2024–2025）；[A Visual Guide to Mamba and State Space Models](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state)（Grootendorst，2024）；[DeltaNet Explained, parts I–III](https://sustcsonglin.github.io/blog/2024/deltanet-1/)（Yang，2024）；以及阐释 :numref:`sec_deltanet` 末尾统一回归记忆视角的 [Test-Time Regression](https://arxiv.org/abs/2501.12352)（Wang、Shi 与 Fox，2025）。

<!--en:3ed01eb7-->
[讨论](https://d2l.discourse.group/t/36786)
