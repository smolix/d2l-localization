<!--en:b7e6a72e-->
# 缩放律

<!--en:c4c0d6c2-->
在预训练 Transformer 语言模型（:numref:`sec_gpt`）时，有两个宏观量决定了算力账单：$L$ 个 Transformer 块中的**非嵌入参数量 $N$**，以及流经优化器的**训练词元数 $D$**。由于每个词元在每个参数上需要可预测次数的浮点运算（FLOPs），固定的训练算力预算 $C$（单位为 FLOPs）就在模型规模 $N$ 与数据预算 $D$ 之间形成了直接权衡：我们应该用更少步数训练更大的模型，还是在更多词元上训练更小的模型？

<!--en:71ccda42-->
经验**神经缩放律** :cite:`kaplan2020scaling` 揭示，验证交叉熵损失在横跨多个数量级的 $N$ 与 $D$ 上服从平滑的幂律曲面 $\mathcal{L}(N, D)$。随后 :citet:`hoffmann2022training` 证明，在固定预训练算力 $C \approx 6 N D$ 下最小化损失，需要按**相同比例**缩放模型参数 $N^*(C)$ 与训练词元 $D^*(C)$（$N^* \propto C^{1/2}, D^* \propto C^{1/2}$，每个参数对应 $D^* / N^* \approx 20$ 个词元，:numref:`fig_mdl-transformers-chinchilla`）。本节推导参数盘点公式 $N \approx 12 L d^2$ 与浮点运算规则 $C \approx 6 N D$，用精确算子计数器验证二者，在 WikiText-103 上运行覆盖 5 种规模、3 种词元预算的 15 模型缩放网格，并解释为何将**推理成本**纳入考量会促使现代开源模型把较小模型训练至远超 Chinchilla 比例。

<!--en:b9a7e99d-->
## 计算参数量（$N \approx 12 L d^2$）与浮点运算量（$C \approx 6 N D$）

<!--en:73aba09e-->
### 块参数与嵌入参数

<!--en:3160c592-->
在一个隐藏宽度为 $d$、采用标准多头注意力（$H_{\textrm{kv}} = H$）与 `SwiGLU` 宽度 $d_{\textrm{ff}} = \operatorname{round}(\frac{8}{3}d)$ 的稠密 $L$ 块 `GPT`（:numref:`sec_transformer-block`）中：

<!--en:d6cebebe-->
- 每个注意力子层包含四个 $d \times d$ 投影矩阵（$\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v, \mathbf{W}_o$）：**$4 d^2$** 个参数。

<!--en:fdce0f52-->
- 每个 `SwiGLU` FFN 包含三个矩阵（$\mathbf{W}_g, \mathbf{W}_1 \in \mathbb{R}^{d \times \frac{8}{3}d}$ 与 $\mathbf{W}_2 \in \mathbb{R}^{\frac{8}{3}d \times d}$）：**$8 d^2$** 个参数。

<!--en:6a6fc888-->
- 因此每个块包含 **$12 d^2$** 个矩阵参数（外加 $2d$ 个 `RMSNorm` 增益），$L$ 个块共包含

  $$N \;=\; 12 L d^2$$

  个非嵌入矩阵参数，而绑定的词元嵌入表另增 $V d$ 个参数：

<!--en:8a9d89b6-->
我们在 6 块字节级 `GPT` 与 12 块 GPT-2 Small 上验证非嵌入参数量均等于 $12 L d^2$（误差仅在于可忽略的 $O(Ld)$ 规范化增益与偏置）：

<!--en:da12482e-->
### 每参数每词元六次浮点运算（$C \approx 6 N D$）

<!--en:ab1ec4af-->
为什么单个训练词元在 $N = 12 L d^2$ 个线性投影参数上大约消耗 $6 N$ 次浮点运算？

<!--en:b42a6bac-->
1. **前向传播（$2 N$ FLOPs/词元）**：将词元向量 $\mathbf{x} \in \mathbb{R}^{d_{\textrm{in}}}$ 乘以权重矩阵 $\mathbf{W} \in \mathbb{R}^{d_{\textrm{in}} \times d_{\textrm{out}}}$ 执行 $d_{\textrm{in}} d_{\textrm{out}}$ 次乘加，即 $= 2 P$ 次浮点运算（其中 $P = d_{\textrm{in}} d_{\textrm{out}}$ 是该矩阵的参数量）。对全部 $N$ 个矩阵参数与 $D$ 个词元求和，得到 $2 N D$ 次前向浮点运算。

<!--en:3811d602-->
2. **反向传播（$4 N$ FLOPs/词元）**：穿过 $\mathbf{Y} = \mathbf{X}\mathbf{W}$ 反向传播时，每个词元需要*两次*规模为 $P$ 的矩阵乘法：$\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$（$2P$ 次浮点运算）和 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$（$2P$ 次浮点运算），合计 $4 N D$ 次反向浮点运算。

<!--en:6753554b-->
将前向传播与反向传播相加，即得基础的训练算力近似 :cite:`kaplan2020scaling`：

<!--en:c4d8ba6a-->
（计入长度为 $T$ 的上下文窗口上的 $Q K^\top$ 与 $A V$ 注意力分数点积会额外增加 $12 L T d D$ 次浮点运算，使 $6 N D$ 乘以 $1 + \frac{T}{6d}$；只要 $T \ll 6d$，该系数便接近 $1$。若实现跳过因果注意力矩阵中被掩蔽的一半，该修正项减半。）

<!--en:e35a756b-->
### 对照硬件计数器核对算术

<!--en:b0e9cd2e-->
我们可以在 `gpt(256, act='gelu')` 的单个训练步上，直接对照框架的精确浮点运算计数来验证 :eqref:`eq_six_nd`：

<!--en:be97e161-->
PyTorch 的 `FlopCounterMode` 会统计每个算子的浮点运算次数。

<!--en:2f0d4996-->
XLA 的代价分析会在 CPU 上统计已编译程序的浮点运算次数。

<!--en:3a148e0d-->
实测反向传播约是前向传播的两倍（$2.0\text{--}2.1\times$），而 $6 N D$（计入绑定输出头与注意力分数项 $12 L T d D$ 后）与精确算子计数吻合在几个百分点以内。

<!--en:84b18ab8-->
## WikiText-103 上的微型缩放研究

<!--en:be99b4fa-->
### 五种模型规模与三种数据预算

<!--en:1a4381eb-->
为了亲眼观察缩放行为，我们在 WikiText-103 上训练了一个包含 **15 个模型**的网格：五种架构覆盖 $N \in [0.3\textrm{M}, 14\textrm{M}]$ 个非嵌入参数（`(d, L, H)` 从 `(96, 3, 4)` 到 `(384, 8, 8)`），与三种步数预算 $s \in \{500, 1000, 2000\}$ 步（对应 $D \in \{4.10\textrm{M}, 8.19\textrm{M}, 16.38\textrm{M}\}$ 训练字节）两两组合：

<!--en:6f3071c2-->
加载语料后，我们以按宽度缩放的峰值学习率 $\eta = 2 \times 10^{-3} \cdot (256 / d)$ 训练全部 $5 \times 3 = 15$ 种 `(size, budget)` 配置，并记录每个模型的非嵌入参数量 `Ns` 与验证交叉熵 `val`：

<!--en:99d9b157-->
### 损失随模型规模、数据预算与算力的变化

<!--en:544bdad0-->
在每个词元预算 $D$ 下将验证交叉熵相对非嵌入参数量 $N$（对数坐标）绘图，再相对总训练算力 $C = 6 N D$ 绘图：

<!--en:32fec6eb-->
将同样的 15 个验证损失重新按总训练算力 $C = 6 N D$ 绘制（并打印三次算力相近、$C \approx 2\text{--}3 \times 10^{14}\textrm{ FLOPs}$ 且相差在 $2\times$ 以内的运行），可以揭示算力最优模型规模如何随浮点运算预算增长而上移：

<!--en:9c2394cd-->
有两个规律格外突出：

<!--en:800641f1-->
1. 在最大词元预算（$2{,}000$ 步，$D = 16.4\textrm{M}$ 字节）下，验证损失在中小模型上几乎随 $\log N$ 线性下降，随后在最大模型（$N = 14.16\textrm{M}$）处趋于平缓——因为 $2{,}000$ 步（每参数 $D/N \approx 1.2$ 字节）对 $14\textrm{M}$ 参数而言仍然严重缺乏数据。

<!--en:0d8dc7f6-->
2. 当全部 15 次运行按总训练浮点运算量 $C = 6 N D$ 绘制时，其下包络线勾勒出**帕累托最优算力前沿**：在低算力下小模型胜出；在高算力下，一旦获得足够步数，大模型就会反超。

<!--en:0caaf108-->
## 算力最优分配（Chinchilla 缩放）

<!--en:fa3d0698-->
### Chinchilla 参数化缩放律

<!--en:dcf8a1fa-->
:citet:`hoffmann2022training`（以及 :citet:`Besiroglu.Erdil.Barnett.ea.2024` 的重新拟合）将验证损失曲面 $\mathcal{L}(N, D)$ 建模为不可约文本熵下界 $L_\infty$ 与关于 $N$ 和 $D$ 的两项幂律惩罚之和：

<!--en:0bd0635c-->
### 算力最优切分（$N^*(C)$ 与 $D^*(C)$）

<!--en:e67a1825-->
在约束 $C = 6 N D$ 下对 $N$ 与 $D$ 最小化 :eqref:`eq_chinchilla_law`（代入 $D = C / (6N)$ 并令 $\partial \mathcal{L} / \partial N = 0$），即可得到最优模型规模 $N^*(C)$ 与最优词元预算 $D^*(C)$ 的幂律缩放关系：

<!--en:b48111c1-->
其中

<!--en:3c95af28-->
![采用下文引入的 Besiroglu 等（2024）重新拟合常数的 Chinchilla 缩放律在参数量与训练词元数平面上的损失等高线。虚线：等算力预算 $C = 6ND$；圆点：各预算下的算力最优模型；橙线：算力最优路径。Chinchilla 的方块恰好落在其预算的最优点上（遮住了对应圆点）；而预算与 Chinchilla 相近的 Llama 3 8B 远离该路径，规模仅为最优规模的十分之一。](../img/mdl-transformers-chinchilla.svg)

<!--en:fa5e0893-->
由于 $\alpha \approx \beta \approx 0.34\text{--}0.37$，指数满足 $a \approx b \approx 0.5$：当训练算力 $C$ 增至 $100\times$ 时，模型规模 $N^*$ 与训练词元数 $D^*$ 均增至 $\sim 10\times$，从而使算力最优比例 $D^* / N^* \approx 20$ 词元/参数大致保持不变。

<!--en:c3d85ec4-->
这并非该问题的首个答案。两年前，:citet:`kaplan2020scaling` 拟合了同类型的幂律，结论却是新增算力应大部分投入模型：$N^* \propto C^{0.73}$，留给数据的只有 $D^* \propto C^{0.27}$（:numref:`fig_mdl-transformers-kaplan-chinchilla`）。两项研究分歧的主因在于学习率调度。Kaplan 等对所有运行使用同一条调度，并从尚未完成衰减的中间检查点读取较小词元预算的损失。这会让较少词元上的训练显得比实际更差，从而显得数据带来的帮助偏小。此外他们的模型也较小，至多 $1.5\textrm{B}$ 参数。Hoffmann 等则训练了高达 $16\textrm{B}$ 参数的模型，并将余弦调度与每次运行的长度相匹配。上面我们的网格也采取了同样做法，因此 15 次运行各自拥有独立的余弦周期（练习 :exref:`ex_scaling-laws-frozen-learning-rate` 测量了不这样做的后果）。

<!--en:6bd3bd5e-->
![两种已发表指数 $0.73$（Kaplan 等）与 $0.5$（Hoffmann 等）下算力最优模型规模随训练算力的变化。两条直线在 $10^{18}$ FLOPs 处穿过同一模型，仅斜率取自各自论文。预算扩大 $100\times$ 时，前者要求模型扩大 $29\times$，后者仅要求扩大 $10\times$。方块标记 Chinchilla。](../img/mdl-transformers-kaplan-chinchilla.svg)

<!--en:d1633d65-->
下面的函数 `optimum` 在 Chinchilla 的训练预算 $C = 5.76 \times 10^{23}$ FLOPs 处分别用 Hoffmann 等发表的常数与 Besiroglu 等的重新拟合常数评估 :eqref:`eq_chinchilla_optimum`：

<!--en:5168d889-->
### 为推理而超越 Chinchilla 最优点进行训练

<!--en:e7c562b1-->
为什么 Llama 3 8B（:numref:`fig_mdl-transformers-chinchilla`）在 $15\textrm{T}$ 词元上训练一个 8B 参数模型（$D / N \approx 1{,}875$ 词元/参数，接近 Chinchilla 比例的 $100\times$），而不是用相同的预训练算力 $C \approx 7 \times 10^{23}$ FLOPs 在 $1.4\textrm{T}$ 词元上训练一个 Chinchilla 最优的 $70\textrm{B}$ 模型？

<!--en:1fcebce4-->
因为 Chinchilla 只最小化**预训练浮点运算量 $6 N D$**，忽略了模型部署后服务推理所消耗的 $2 N D_{\textrm{inf}}$ 浮点运算量与 KV 缓存显存 :cite:`Sardana.Portes.Doubov.ea.2024`。沿着等损失等高线 $\mathcal{L}(N, D) = \mathcal{L}_{\textrm{target}}$ 移动可以看到，在 $15\textrm{T}$ 词元上过训练的 8B 模型达到的损失接近 Chinchilla 分配的 $30\textrm{B}\text{--}40\textrm{B}$ 模型，而此后每生成一个推理词元的成本却便宜 $4\text{--}5\times$：

<!--en:30ac03ff-->
## 小结

<!--en:ac4cdbb6-->
采用 SwiGLU（$d_{\textrm{ff}} \approx \frac{8}{3}d$）、宽度为 $d$ 的稠密 $L$ 层 Transformer 包含 **$N \approx 12 L d^2$** 个非嵌入矩阵参数（注意力占 $4 L d^2$，FFN 占 $8 L d^2$），在 $D$ 个词元上消耗 **$C \approx 6 N D$** 次训练浮点运算（前向 $2 N D$，反向 $4 N D$，:eqref:`eq_six_nd`）。在 **Chinchilla 缩放律** $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$（:eqref:`eq_chinchilla_law`）下，固定预训练算力 $C = 6 N D$ 时最小化验证损失需按指数 $a = \beta/(\alpha+\beta) \approx 0.5$ 与 $b = \alpha/(\alpha+\beta) \approx 0.5$ 缩放参数与词元（:eqref:`eq_chinchilla_optimum`--:eqref:`eq_chinchilla_allocation`），对应 $D^* / N^* \approx 20$ 词元/参数。计入**全生命周期推理算力**（$2 N D_{\textrm{inf}}$）与服务延迟后，总算力最优点会沿等损失等高线移向更小的模型 $N$，并在每参数数百乃至数千词元上过训练。

<!--en:2294243a-->
## 练习

<!--en:517384ad-->
1. **注意力分数浮点运算修正（$1 + T / (6d)$）**。:eqref:`eq_six_nd` 省略了注意力分数/值乘积 $\mathbf{Q}\mathbf{K}^\top$ 与 $\mathbf{A}\mathbf{V}$ 以及输出头 $\mathbf{H}^{(L)}\mathbf{E}^\top$。
   1. 证明：在宽度为 $d$、窗口长度为 $T$ 的 $L$ 块模型中，前向注意力点积每个窗口执行 $4 L T^2 d$ 次浮点运算（每词元 $4 L T d$ 次浮点运算），前向 + 反向注意力点积每词元执行 $12 L T d$ 次浮点运算（若 FlashAttention 利用因果对称性，则为 $6 L T d$ 次）。
   2. 取 $6 L T d$ 与 $6 N = 72 L d^2$ 之比，证明因果注意力增加的相对浮点运算比例为 $T / (12 d)$（不跳过因果分块时为 $T / (6 d)$）。在 Llama 3 8B（$d = 4096$）中，上下文长度 $T^*$ 达到多少时注意力浮点运算量追平线性投影？

<!--en:f84661f4-->
2. **缩放网格中的总参数量对比非嵌入参数量**。我们 5 种规模的 WikiText-103 扫描使用字节词表（$V = 256$），其中 $V d$ 至多占 $12 L d^2$ 的约 $7\%$。若这五个 `(d, L, H)` 骨干改用 $V = 128{,}256$ 词元的 BPE 词表（Llama 3），重跑 `census`。在最小（`d=96, L=3`）与最大（`d=384, L=8`）模型中嵌入表分别占总参数量的多大比例？为什么 :citet:`kaplan2020scaling` 对 $N_{\textrm{non-emb}} = 12 L d^2$ 而非 $N_{\textrm{total}}$ 拟合幂律？
   :exlabel:`ex_scaling-laws-embedding-count`

<!--en:8e91ef28-->
3. **余弦衰减周期对比固定步数周期**。在我们的 15 次运行缩放研究中，每个预算 $s \in \{500, 1000, 2000\}$ 都运行了各自的余弦调度，在第 $s$ 步将学习率衰减至零（将调度与运行长度匹配是 :citet:`hoffmann2022training` 对 :citet:`kaplan2020scaling` 的关键修正）。对中等模型 `(192, 4, 6)` 在 `LMOptimizer` 内改用单一固定余弦周期 `num_steps=2000`，仅在第 500、1000 和 2000 步读取验证损失。在 $s = 500$ 与 $s = 1000$ 处未将学习率衰减完，会高估短运行损失多少？
   :exlabel:`ex_scaling-laws-frozen-learning-rate`

<!--en:a47d04bb-->
4. **将 Chinchilla 缩放律拟合到我们的 15 点网格**。使用 `scipy.optimize.minimize`（或网格搜索 + 非线性最小二乘），将 :eqref:`eq_chinchilla_law` 的参数 $(L_\infty, A, B, \alpha, \beta)$ 拟合到我们在 WikiText-103 扫描中测得的 15 个 `(N, D, val_loss)` 点上。该字节级 15 点网格得到的缩放指数 $a = \beta/(\alpha+\beta)$ 与 $b = \alpha/(\alpha+\beta)$ 是多少？
   :exlabel:`ex_scaling-laws-fit-grid`

<!--en:a20fe21b-->
5. **含推理需求 $D_{\textrm{inf}}$ 的全生命周期算力优化**。规模为 $N$、在 $D$ 个词元上训练并部署以服务 $D_{\textrm{inf}}$ 个推理词元的模型消耗的全生命周期总浮点运算量为 $C_{\textrm{tot}}(N, D) = 6 N D + 2 N D_{\textrm{inf}}$。
   1. 在约束 $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta} = \mathcal{L}_{\textrm{target}}$ 上使用拉格朗日乘子法，证明在全生命周期算力最小值 $(N^*, D^*)$ 处，边际比满足

      $$\frac{\beta B (D^*)^{-\beta}}{\alpha A (N^*)^{-\alpha}} \;=\; \frac{6 N^* D^*}{6 N^* D^* + 2 N^* D_{\textrm{inf}}} \;=\; \frac{1}{1 + \frac{D_{\textrm{inf}}}{3 D^*}}.$$

   2. 验证当 $D_{\textrm{inf}} = 0$ 时上式退化为 Chinchilla 平衡条件 $\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$，并在 $\mathcal{L}_{\textrm{target}} = \mathcal{L}(70\textrm{B}, 1.4\textrm{T})$ 下针对 $D_{\textrm{inf}} \in \{10\textrm{T}, 100\textrm{T}, 500\textrm{T}\}$ 个词元数值求解 $(N^*, D^*)$。
   :exlabel:`ex_scaling-laws-training-for-inference`

<!--en:ad025382-->
6. **激活检查点与 $8 N D$ 法则**。完整块级激活检查点在前向传播（$2 N D$ 次浮点运算）中仅保存每个块的输入 $\mathbf{X}^{(\ell-1)}$，并在反向传播期间计算反向矩阵乘积（$4 N D$ 次浮点运算）之前重算一次每个块的前向传播。证明激活检查点会将预训练算力公式从 $C \approx 6 N D$ 改为 $C \approx 8 N D$，并求出在固定浮点运算预算 $C$ 下将 :eqref:`eq_chinchilla_optimum` 中的 $6$ 替换为 $8$ 会如何缩放 $N^*(C)$ 与 $D^*(C)$。

<!--en:128c43b6-->
[讨论](https://d2l.discourse.group/t/36780)

<!--en:e771fb7a-->
神经缩放律与算力最优训练（Chinchilla）<br>**N ≈ 12Ld² 与 C ≈ 6ND · 15 模型缩放网格 · IsoFLOP 等高线 · Chinchilla 最优点 · 面向推理的过训练**

<!--en:01b31777-->
::: {.slide title="为何 10²⁵ FLOP 的训练必须在启动前规划妥当"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:57bce442-->
- 预训练前沿语言模型是一次不可重复的重资本投入，动辄占用数千块 GPU 长达数月（Llama 3 405B 消耗 $3.8 \times 10^{25}\text{ FLOPs}$）。

<!--en:c7f196dd-->
- **核心分配问题**：给定固定的训练算力预算 $C \approx 6 N D$，应如何在模型参数 $N$ 与训练词元 $D$ 之间切分 $C$，才能最小化验证损失 $\mathcal{L}(N, D)$？

<!--en:6e893d87-->
::: {.slide title="参数盘点：块（12Ld²）对比嵌入（Vd）"}

<!--en:90b25bbf-->
[参数核算]{.kicker}

<!--en:4fe3c052-->
在宽度为 $d$、$H_{\text{kv}} = H$ 且采用 `SwiGLU`（$d_{\text{ff}} \approx \frac{8}{3}d$）的 $L$ 块稠密 Transformer 中，每个块含 $4d^2$ 注意力权重与 $8d^2$ FFN 权重：

<!--en:c85e2d1a-->
- **小词表（$V = 256$ 字节）**：嵌入表仅占 $4.79\text{M}$ 参数模型的 $1.4\%$（$N_{\text{blocks}} = 12.01\,L d^2$）。

<!--en:d5514c9c-->
- **大 BPE 词表（GPT-2 Small 中 $V = 50{,}257$）**：嵌入表与位置表占 $124.4\text{M}$ 参数中的 $39.4\text{M}$（$31.6\%$），12 个块占 $85.0\text{M}$（$12.02\,L d^2$）。

<!--en:fd08bfb3-->
::: {.slide title="实现参数盘点"}

<!--en:90b25bbf-2-->
[参数核算]{.kicker}

<!--en:445b2c32-->
::: {.slide title="为何训练每参数每词元消耗六次浮点运算"}

<!--en:65fdc80c-->
[C ≈ 6ND 法则]{.kicker}

<!--en:4998f802-->
- 对每个含 $P = d_{\text{in}} d_{\text{out}}$ 个参数的线性投影 $\mathbf{Y} = \mathbf{X}\mathbf{W}$，跨越 $D$ 个词元：
  $$C \approx \underbrace{2 N D}_{\text{forward}} + \underbrace{4 N D}_{\text{backward}} = 6 N D$$

<!--en:3f5f8bbe-->
- **前向（$2P$ FLOPs/词元）**：$\mathbf{Y} = \mathbf{X}\mathbf{W}$。

<!--en:d3bf5a09-->
- **反向（$4P$ FLOPs/词元）**：激活梯度 $\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$（$2P$）+ 权重梯度 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$（$2P$）。

<!--en:80ec9019-->
::: {.slide title="计入注意力分数点积"}

<!--en:547e34fe-->
[注意力浮点运算项]{.kicker}

<!--en:b0e8eced-->
- 每个块内，注意力还计算 $\mathbf{Q}\mathbf{K}^\top$ 与 $\mathbf{A}\mathbf{V}$（每词元 $4Td$ 前向 FLOPs，对比 $24d^2$ 线性投影 FLOPs），相对修正为 $T / (6d)$（跳过因果掩蔽分块时为 $T / (12d)$）。

<!--en:8416a8ec-->
- **短上下文（$T \ll 6d$）**：在字节级 GPT（$T = 128, d = 256$）中仅占 $\approx +8\%$。

<!--en:5e7f7910-->
- **长上下文交叉点（$T \ge 6d$）**：在 Llama 3 8B（$d = 4{,}096$）中，于 $T = 6d = 24{,}576$ 词元处追平投影浮点运算量。

<!--en:04d9fdad-->
::: {.slide title="对照精确硬件计数器验证 C ≈ 6ND" only="pytorch"}

<!--en:f795cc80-->
[经验 FLOP 审计]{.kicker}

<!--en:6eebfcbf-->
用 `FlopCounterMode` 测量 `gpt(256, act='gelu')` 在批量 $(64, 128)$（$D_{\text{step}} = 8{,}192$ 词元）上的一次完整前向 + 反向传播，证实了理论推导：

<!--en:447e8b6d-->
精确矩阵乘法浮点运算计数为 **$1.082 \times 6 N D$**，与 $1 + \frac{4 L T d}{2 N} = 1.082$ 吻合到小数点后三位，且反向与前向之比为 **$\mathbf{2.00}$**（$4 N D$ 对比 $2 N D$）。

<!--en:1bfbea00-->
::: {.slide title="对照精确硬件计数器验证 C ≈ 6ND" only="jax"}

<!--en:f795cc80-2-->
[经验 FLOP 审计]{.kicker}

<!--en:83d14f1a-->
用已编译步骤的 HLO `cost_analysis()` 测量 `gpt(256, act='gelu')` 在批量 $(64, 128)$（$D_{\text{step}} = 8{,}192$ 词元）上的一次完整前向 + 反向传播，证实了理论推导：

<!--en:518ebe35-->
HLO 代价分析报告 **$1.116 \times 6 N D$**，反向与前向之比为 **$2.06$**，略高于矩阵乘法预测 $1 + \frac{4 L T d}{2 N} = 1.082$ 与比值 $2$（$4 N D$ 对比 $2 N D$）几个百分点。

<!--en:25750c16-->
::: {.slide title="WikiText-103 上的 15 模型经验缩放研究"}

<!--en:e531ac0c-->
[缩放网格设计]{.kicker}

<!--en:43d4b08f-->
为了亲身观察神经缩放律，我们训练了一个由 **15 个字节级 GPT** 组成的 $5 \times 3$ 网格，非嵌入参数量 $N$ 跨越 $43\times$，搭配三种数据预算 $D$：

<!--en:7e8a068b-->
| 实验维度 | 15 次运行网格中的取值 | 范围与目的 |

<!--en:bdfc8c0d-->
| **5 种骨干规模 `(d, L, H)`** | `(96, 3, 4)`、`(128, 3, 4)`、`(192, 4, 6)`、`(256, 6, 8)`、`(384, 8, 8)` | 非嵌入参数 $N \in [0.33\text{M},\; 14.16\text{M}]$（跨越 $43\times$） |

<!--en:b44b3ffd-->
| **3 种步数预算（$s$ 步）** | $500$、$1{,}000$、$2{,}000$ 步（每步 $8{,}192$ 字节） | $D \in \{4.1\text{M},\; 8.2\text{M},\; 16.4\text{M}\}$ 字节（占 $270\text{M}$ 语料的 $\le 6\%$） |

<!--en:0844045d-->
| **按宽度缩放的峰值学习率** | $\eta_{\max}(d) = 2 \times 10^{-3} \cdot (256 / d)$ | 最优 AdamW 学习率与宽度 $d$ 成反比 |

<!--en:d94ec85a-->
| **匹配的余弦周期** | 预热 $\max(100, s/10)$，余弦在第 $s$ 步衰减至 $0$ | 每次运行都在各自退火结束时评估 |

<!--en:c95a1b47-->
::: {.slide title="陷阱：固定周期会扭曲缩放指数"}

<!--en:80b628f4-->
[实验方法陷阱]{.kicker}

<!--en:2db1feaa-->
- **Hoffmann 等（2022）对 Kaplan 等（2020）的修正**：在单条 $2{,}000$ 步余弦调度中，第 $500$ 步的学习率仍接近峰值（$\eta_{500} \approx 0.9\,\eta_{\max}$）。

<!--en:46964393-->
- **系统性的小预算偏差**：从尚未退火的调度中读取中间检查点，会人为抬高短运行的损失，使额外词元 $D$ 看起来不如额外参数 $N$ 有价值。

<!--en:9b405c36-->
::: {.slide title="网格结果：仅增大 N 的收益递减"}

<!--en:3819a9f6-->
[经验缩放曲面]{.kicker}

<!--en:96a546c8-->
- **固定词元数 $D$ 时增大 $N$**：模型规模从 $0.59\text{M} \to 1.77\text{M}$ 扩大三倍可降低损失 $0.05\text{--}0.09\text{ nats}$，但从 $4.72\text{M} \to 14.16\text{M}$ 再扩大三倍仅获益 $0.02\text{--}0.04\text{ nats}$，因为 $500\text{--}2{,}000$ 步令 $14.16\text{M}$ 模型严重缺数据。

<!--en:c6ff6572-->
- **固定规模 $N$ 时增大 $D$**：词元数翻四倍（$4.1\text{M} \to 16.4\text{M}$）在所有模型规模上都将验证损失降低 **$0.20\text{--}0.27\text{ nats}$**。

<!--en:dc0bfcc0-->
::: {.slide title="IsoFLOP 权衡：训练更久的小模型胜出"}

<!--en:cc89a756-->
[帕累托算力前沿]{.kicker}

<!--en:4a2a1b2c-->
- **将全部 15 次运行按总 FLOPs $C = 6 N D$ 绘制**：在不同模型规模算力 $C$ 重叠的区间内，**在更多词元上训练的较小模型**始终取得更低的验证损失。

<!--en:e41fb840-->
- **具体 IsoFLOP 对比**：
  - $N = 14.16\text{M}$ 配 $D = 4.1\text{M}$（$C = 3.5 \times 10^{14}$）：**$1.42\text{ nats}$**
  - $N = 4.72\text{M}$ 配 $D = 8.2\text{M}$（$C = 2.3 \times 10^{14}$）：**$1.34\text{ nats}$**
  - $N = 1.77\text{M}$ 配 $D = 16.4\text{M}$（$C = 1.7 \times 10^{14}$）：**$1.29\text{ nats}$**（仅用*一半* FLOPs 取得最低损失）。

<!--en:aa7ee6b2-->
::: {.slide title="Chinchilla 参数化缩放律"}

<!--en:ad7f80de-->
[参数化损失曲面]{.kicker}

<!--en:87174072-->
- Hoffmann 等（2022）将验证损失 $\mathcal{L}(N, D)$ 分解为三项之和：
  $$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

<!--en:d00ebf57-->
- **熵下界（$L_\infty \approx 1.7\text{--}1.8$）**：自然语言的不可约熵。

<!--en:c0b133b6-->
- **模型容量项（$A / N^\alpha$）与数据样本项（$B / D^\beta$）**：幂律惩罚，其中 $\alpha \approx 0.35, \beta \approx 0.37$。

<!--en:65d4d0d7-->
::: {.slide title="推导算力最优切分 N*(C) 与 D*(C)"}

<!--en:96ee8bde-->
[约束优化]{.kicker}

<!--en:6a370cef-->
为在固定算力预算 $C = 6 N D$ 下最小化 $\mathcal{L}(N, D)$，将 $D = C / (6N)$ 代入 $\mathcal{L}(N, C/(6N))$ 并令其对 $N$ 的导数为零：

<!--en:73fcc85d-->
- **令边际收益相等（$\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$）**：在算力最优点处，有限模型惩罚与有限数据惩罚按比例缩小：
  $$N^*(C) = G\left(\frac{C}{6}\right)^a, \qquad D^*(C) = G^{-1}\left(\frac{C}{6}\right)^b$$
  其中 $a = \frac{\beta}{\alpha + \beta}$，$b = \frac{\alpha}{\alpha + \beta}$，$G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}$。

<!--en:293c5ae9-->
- **等比例缩放（$a \approx b \approx 0.5$）**：因为 $\alpha \approx \beta$，算力 $C$ 扩大 $100\times$ 时，**$N^*$ 与 $D^*$ 均扩大 $\sim 10\times$**。

<!--en:837229fa-->
::: {.slide title="IsoFLOP 等高线与算力最优路径"}

<!--en:9914b045-->
[几何直觉]{.kicker}

<!--en:8e4846b4-->
- **IsoFLOP 预算线（虚线，双对数坐标下斜率 $-1$）**：等训练算力 $C = 6 N D$ 直线。

<!--en:8c24a580-->
- **算力最优脊线（橙线，斜率 $\approx +1$）**：连接每条预算线与最低损失等高线相切的切点 $(N^*(C), D^*(C))$。

<!--en:a3700fa1-->
- **每参数 20 词元法则**：沿橙色路径，$D^* / N^* \approx 20$ 词元/参数（`Chinchilla` 70B 训练于 $1.4\text{T}$ 词元）。

<!--en:bc13df1d-->
::: {.slide title="IsoFLOP 等高线与算力最优路径（续）"}

<!--en:9914b045-2-->
[几何直觉]{.kicker}

<!--en:6c12c439-->
在 Chinchilla 的预算 $C = 5.76 \times 10^{23}$ FLOPs 处，用两组已发表拟合评估闭式最优解 $N^*(C), D^*(C)$：

<!--en:9569ad11-->
::: {.slide title="调和 Kaplan（2020）与 Chinchilla（2022）"}

<!--en:13b166b0-->
[指数变化的原因]{.kicker}

<!--en:f3ded24d-->
- **Kaplan 等（2020）**：从未退火学习率调度中读取中间损失且略去嵌入参数 $V d$，得到 $N^* \propto C^{0.73}, D^* \propto C^{0.27}$。

<!--en:019278e0-->
- **Chinchilla（2022）及复现研究**：将余弦衰减周期与每个预算 $s$ 匹配并计入总参数/FLOPs，得到 $N^* \propto C^{0.50}, D^* \propto C^{0.50}$（$D^* / N^* \approx 20$）。

<!--en:d0c703e0-->
::: {.slide title="为何部署模型会远超 Chinchilla 比例继续训练"}

<!--en:acef1204-->
[推理感知缩放]{.kicker}

<!--en:b34a3f48-->
看看近期开源权重模型相对于其 Chinchilla 预训练最优点的位置：

<!--en:4f730c05-->
- **Chinchilla 仅优化预训练成本（$6 N D$）**：它对发布后服务模型的推理浮点运算（每生成词元 $2 N$）与显存赋予**零成本**。

<!--en:f49b6d65-->
- **最优点附近的浅损失等高线**：在 $15\text{T}$ 词元上训练 `Llama 3 8B`（$1{,}875\text{ tokens/param}$，仅为该预算 Chinchilla 最优规模的 $0.10\times$），相比 Chinchilla 最优的 $\sim 80\text{B}$ 模型仅多付出 $+0.054\text{ nats}$，却让**每个推理词元的生成便宜 $\sim 10\times$**。

<!--en:8f110e0c-->
::: {.slide title="全生命周期算力：平衡预训练与推理服务"}

<!--en:ffcf5006-->
[总体拥有成本]{.kicker}

<!--en:dc1a06a2-->
- 跨越 $D$ 个训练词元与 $D_{\text{inf}}$ 个生成推理词元的全生命周期总算力为：
  $$C_{\mathrm{lifetime}}(N, D) = 6 N D + 2 N D_{\mathrm{inf}}$$

<!--en:f82da7cc-->
- **Llama 3 8B（$D = 15\text{T}$）对比等损失 34B Chinchilla 模型的回本阈值**：前期多投入的 $5.9 \times 10^{23}$ 训练 FLOPs 每生成一词元节省 $5.2 \times 10^{10}\text{ FLOPs}$，在 **$D_{\text{inf}} \approx 11.3\text{T}$ 个推理词元**后即可收回成本。

<!--en:3fd13d7a-->
::: {.slide title="概念检验：FLOP 核算与预算分配"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:025f4585-->
用三道计算检验对缩放律的掌握：

<!--en:684dcdda-->
1. **GPT-2 Small 算力与注意力修正**：GPT-2 Small 总参数量 $N = 124\text{M}$（$d = 768$），在上下文长度 $T = 1{,}024$ 下约训练了 $D = 10\text{B}$ 个词元。估算其 $6ND$ 训练 FLOPs 与相对注意力分数修正 $T / (6d)$。

<!--en:26099519-->
2. **算力预算扩大 100×**：若实验室将预训练算力预算 $C$ 扩大 $100\times$（从 $10^{23}$ 增至 $10^{25}\text{ FLOPs}$），为停留在 Chinchilla 算力最优路径（$a \approx b \approx 0.5$）上，应将模型参数 $N^*$ 与训练词元 $D^*$ 各放大多少倍？

<!--en:86abd34e-->
3. **激活检查点（$8ND$）**：完整块级激活检查点在反向传播（$4ND$）期间重算一次前向传播（$2ND$）。这会如何改变单词元训练算力公式？

<!--en:557b98b6-->
**答案**：

<!--en:8f73aac5-->
1. **$C \approx 6 \times (1.24 \times 10^8) \times 10^{10} \approx \mathbf{7.4 \times 10^{18}\text{ FLOPs}}$**，注意力项在线性投影之上增加 $T / (6d) = 1024 / (6 \times 768) \approx \mathbf{22.2\%}$。

<!--en:59176b1f-->
2. $N^*$ 与 $D^*$ 均扩大 **$100^{0.5} = \mathbf{10\times}$**，保持 $D^* / N^* \approx 20$ 词元/参数的比例不变。

<!--en:055a1c49-->
3. 总训练算力从 $C \approx 6 N D$ 增加 $33\%$ 至 **$C \approx (2 + 2 + 4) N D = \mathbf{8 N D}$**，以换取 $O(1)$ 的每层激活内存。

<!--en:e3222d32-->
::: {.slide title="小结：参数、FLOP 与 Chinchilla 缩放律"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:8702d295-->
| 法则 / 物理量 | 公式 | 实际意义与经验法则 |

<!--en:e6dac5e6-->
| **非嵌入参数量** | $N \approx 12 L d^2$（$4 L d^2$ 注意力 $+ 8 L d^2$ FFN） | 对稠密模型精度在 $<1\%$ 以内；绑定嵌入另加 $V d$ |

<!--en:a9c049c2-->
| **训练 FLOPs** | $C \approx 6 N D \cdot \bigl(1 + \frac{T}{6d}\bigr)$ | $2ND$ 前向 $+ 4ND$ 反向；仅当 $T \gtrsim 6d$ 时注意力占主导 |

<!--en:9d4de3d2-->
| **Chinchilla 损失曲面** | $\mathcal{L}(N, D) = L_\infty + A N^{-\alpha} + B D^{-\beta}$ | 熵下界、容量误差与数据误差的加性分解 |

<!--en:02db57ea-->
| **算力最优切分** | $N^*(C) \propto C^{\frac{\beta}{\alpha+\beta}} \approx C^{0.5},\; D^*(C) \propto C^{0.5}$ | $N$ 与 $D$ 同按 $\sqrt{C}$ 缩放；保持 $D^* / N^* \approx 20\text{ tokens/param}$ |

<!--en:93494dbf-->
| **推理最优偏移** | 沿 $\mathcal{L}(N,D)=\mathcal{L}_0$ 最小化 $6 N D + 2 N D_{\text{inf}}$ | 将小模型训练至 $200\text{--}2{,}000\text{ tokens/param}$ 以大幅削减推理服务成本 |
