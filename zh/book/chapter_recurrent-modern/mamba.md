<!--en:74dd50bf-->
# 选择性状态空间模型

<!--en:71a1a449-->
:numref:`sec_ssm` 中的 S4D 层对滞后 $k$ 步的每个词元一视同仁：无论 $k$ 步前的输入是段落中的核心名词还是一个逗号，它都以固定的卷积权重 $K_k$ 贡献于当前输出。自然语言需要*基于内容的选择*：大多数词元可以迅速丢弃，而少数关键词元必须被强力写入并在数百步内持续保持，且它们的位置因句子而异。状态空间模型能否逐个词元地决定保留什么、保留多久？

<!--en:3df61953-->
前文的两个模型各自给出了答案的一半：

<!--en:d6694381-->
- `MinGRU`（:numref:`sec_linear-recurrence`）根据当前输入词元计算衰减门，因此可以保留一个词元而覆盖下一个词元，但它的门以单步半衰期初始化，且每个通道只保存单个标量状态。

<!--en:f8e4f3e1-->
- `S4D`（:numref:`sec_ssm`）在每个通道的 $N$ 个状态上以跨越 $1$ 到 $\sim 700$ 步的半衰期初始化，但它的动力学是时不变的。

<!--en:c765368b-->
由 :citet:`Gu.Dao.2023` 随 Mamba 架构引入的*选择性*状态空间模型将两者统一起来：离散化 SSM 的步长 $\Delta_t$ 以及写入向量 $\mathbf{B}_t$ 和读取向量 $\mathbf{C}_t$ 都成为当前输入 $\mathbf{x}_t$ 的函数。令 $\Delta_t \to 0$ 可冻结状态并忽略无信息的填充词元；令 $\Delta_t$ 取较大值则会写入显著词元并衰减状态中原有内容。由于动力学如今随步变化，FFT 卷积不再适用，但 :numref:`sec_linear-recurrence` 中的并行结合扫描仍可在 $O(\log_2 T)$ 轮内完成该层的训练。下文我们将在选择性复制任务上对比 `S4D` 与 `MinGRU`，证明单状态选择性 SSM 在数学上等价于 `MinGRU` 门，借助内存高效的自定义反向扫描（`adjoint_scan`）构建 `SelectiveSSM` 与 `Mamba`，检验训练好的 Mamba 层如何填充其状态，并在字节级 WikiText-103 上对其进行评估。

<!--en:f8143667-->
## 选择性复制

<!--en:7291086b-->
:citet:`Gu.Dao.2023` 提出的合成*选择性复制*基准专门考察内容依赖的记忆保持（:numref:`fig_selective_copy`）。在我们的设置中，每条序列包含 $1{,}024$ 个填充词元（`0`），其中在*随机*位置插入了 $4$ 个标记符号（从词元 `2..9` 中均匀抽取），末尾接 $4$ 个查询词元（`1`）。在第 $j$ 个查询词元处，模型必须按顺序输出第 $j$ 个标记符号（随机猜测准确率为 $1/8 = 0.125$）。由于符号位置在每条序列中随机变化，任何仅按滞后 $T - s$ 对输入加权的时不变滤波器都必然失败。

<!--en:07424092-->
![选择性复制任务。少量标记符号（彩色）散布在填充词元（灰色）之中，位置随序列而变化；在查询词元处，模型必须按顺序输出这些符号。](../img/mdl-modernrnn-selective-copy.svg)

<!--en:6f064d9f-->
为了在选择性复制任务上评估模型，`train_copy` 使用 `d2l.train_queries` 对网络执行 1,500 步 Adam 训练（`lr=3e-3`，批量大小为 64），并在 1,024 条新测试序列上评估查询准确率：

<!--en:dd4944da-->
封装函数 `copy_runs` 使用 `num_runs=2` 个独立随机种子训练给定架构，打印其参数量与测试准确率，并返回训练好的模型：

<!--en:24462ae2-->
我们首先在宽度 $d = 48$ 的两块 `d2l.SeqLM` 模型上对比时不变的 `d2l.S4D` 与输入选择性的 `d2l.MinGRU` 作为序列混合器的表现：

<!--en:ecb89d7b-->
正如所料，时不变的 `S4D` 停留在随机猜测附近（$\le 0.20$），而输入选择性的 `minGRU` 视不同运行次序可达约 $0.75$ 到 $0.95$。注意为什么 `minGRU` 尽管以单步门半衰期初始化（在 :numref:`sec_ssm` 的 1,000 步固定延迟回忆任务中因此失败），在此处却能成功：在选择性复制中，标记符号偶尔会落在靠近查询的位置，提供短程梯度，逐步教会门在更长的填充跨度上保持符号（练习 :exref:`ex_mamba-short-memories`）。

<!--en:c7b30ca8-->
## 选择性动力学

<!--en:13ac8514-->
### 输入依赖步长

<!--en:d15b8501-->
我们分两步构建选择性 SSM。首先考虑在零阶保持（:numref:`subsec_zoh`）下速率为 $\lambda = -1$ 的单通道单状态（$N = 1$）模型：$h_t = e^{-\Delta} h_{t-1} + (1 - e^{-\Delta}) x_t$。不再将 $\Delta$ 视为固定参数，而是由当前词元的线性投影 $s_t = \mathbf{w}^\top \mathbf{x}_t + b$ 计算 $\Delta_t = \textrm{softplus}(s_t) = \log(1 + e^{s_t}) > 0$。对 $-\Delta_t$ 取指数可得到一个精确的代数恒等式：

<!--en:1e1018f9-->
令 $z_t = \sigma(-s_t)$ 会将 ZOH 更新转化为 $h_t = z_t h_{t-1} + (1 - z_t) x_t$，这正是 `MinGRU` 的凸混合形式（:numref:`subsec_mingru`，:citet:`Gu.Dao.2023` 定理 1）。当填充词元产生 $s_t = -4.6$ 时，$\Delta_t \approx 0.01$ 且 $z_t = 0.99$（保留 $99\%$ 的状态，半衰期为 69 步）；当标记符号产生 $s_t = 2$ 时，$\Delta_t \approx 2.1$ 且 $z_t \approx 0.12$（用新符号覆盖状态）。通过 $\Delta_t = \textrm{softplus}(s_t)$ 参数化门也使 S4D 的多时间尺度初始化变得顺理成章：选取偏置 $b$ 使 $\textrm{softplus}(b) \in [0.001, 0.1]$ 即可让门的初始半衰期覆盖 $7$ 到 $693$ 步；更关键的是，单个通道步长 $\Delta_{t,c}$ 可以同时驱动具有不同速率 $\lambda_1, \ldots, \lambda_N$ 的 $N$ 个状态。

<!--en:b5f04c69-->
### 写入与读取向量

<!--en:3bac1b6d-->
现在为该层的 $H$ 个通道（Mamba 中 $H = 2d$）各配备一个 $N$ 维状态向量 $\mathbf{h}_t^{(c)} \in \mathbb{R}^N$，其速率 $\boldsymbol{\lambda} = (\lambda_1, \ldots, \lambda_N)^\top$ 初始化为 $(-1, \ldots, -N)^\top$。根据当前 $H$ 维输入 $\mathbf{x}_t$，该层计算逐通道步长 $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$，以及共享的写入方向 $\mathbf{B}_t \in \mathbb{R}^N$ 和读取方向 $\mathbf{C}_t \in \mathbb{R}^N$：

<!--en:6dcae741-->
随后每个通道 $c \in \{1, \ldots, H\}$ 按下式更新其 $N$ 个状态并读出输出：

<!--en:e9179c3d-->
![选择性 SSM 的单步计算。从包含 $H$ 个通道的输入 $\mathbf{x}_t$ 出发，三个投影分别计算步长 $\boldsymbol{\Delta}_t$（每通道一个）、写入向量 $\mathbf{B}_t$ 与读取向量 $\mathbf{C}_t$（长度均为 $N$）。$H \times N$ 状态的第 $c$ 行按 $e^{\Delta_{t,c}\boldsymbol{\lambda}}$ 衰减并接收 $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$；输出 $y_{t,c}$ 用 $\mathbf{C}_t$ 读取该行并加上跳跃项 $D_c\, x_{t,c}$。](../img/mdl-modernrnn-selective-ssm.svg)

<!--en:5947f02d-->
:numref:`fig_selective_ssm` 展示了三个投影的作用位置：$\boldsymbol{\Delta}_t$ 缩放状态的各行（每通道一行），而 $\mathbf{B}_t$ 与 $\mathbf{C}_t$ 作用于状态的各列并由所有通道共享。遵循 :citet:`Gu.Dao.2023`，:eqref:`eq_selective_ssm` 保留了精确的 ZOH 衰减 $e^{\Delta_{t,c}\boldsymbol{\lambda}}$，同时用一阶欧拉权重 $\Delta_{t,c}$ 近似 ZOH 输入权重 $(e^{\Delta\lambda} - 1)/\lambda$（两者在 $\Delta|\lambda| \ll 1$ 时一致，且允许较大的步长 $\Delta_{t,c}$ 以超过 $1/|\lambda|$ 的权重写入；参见练习 :exref:`ex_mamba-approximate-write`）。:eqref:`eq_selective_ssm` 中所有量的形状汇总如下：

<!--en:46679d73-->
| 物理量 | 形状 | 计算来源 |

<!--en:2e3f1cfe-->
| 输入 $\mathbf{x}_t$ | $H$ | 第 $t$ 步的层输入 |

<!--en:835819c6-->
| 步长 $\boldsymbol{\Delta}_t$ | $H$，每通道一个 | 由 $\mathbf{x}_t$ 经秩-$R$ 分解的 $\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ 计算 |

<!--en:5eddf2e4-->
| 写入与读取向量 $\mathbf{B}_t$、$\mathbf{C}_t$ | 各为 $N$，所有通道共享 | 由 $\mathbf{x}_t$ 经 $\mathbf{W}_B, \mathbf{W}_C \in \mathbb{R}^{N \times H}$ 计算 |

<!--en:10a71d35-->
| 速率 $\boldsymbol{\lambda}$ | 每通道 $N$ | 初始化为 $-1, \ldots, -N$ 的可学习参数 |

<!--en:f54727a9-->
| 状态 $\mathbf{h}_t^{(1)}, \ldots, \mathbf{h}_t^{(H)}$ | $H \times N$ | 由循环 :eqref:`eq_selective_ssm` 计算 |

<!--en:0a63a890-->
| 输出 $\mathbf{y}_t$ | $H$ | 用 $\mathbf{C}_t$ 读出并加上跳跃连接 $D_c x_{t,c}$ |

<!--en:11df5dd5-->
## Mamba 层

<!--en:7838f754-->
### 投影、卷积与门控

<!--en:dd8885ff-->
`Mamba` 块 :cite:`Gu.Dao.2023` 将选择性 SSM 封装在通道混合投影、宽度为 4 的深度因果卷积以及类 SwiGLU 乘法输出门之内（:numref:`fig_mamba_block`）：

<!--en:11710b31-->
1. 输入投影 $\mathbf{W}_\textrm{in}$ 将 $d$ 维输入扩展为两条宽度均为 $H = 2d$ 的分支。

<!--en:68104803-->
2. 第一条分支在进入选择性 SSM 之前先经过宽度为 4 的深度因果卷积和 SiLU 激活——使 $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ 能够以 4 个词元的局部窗口而非单个孤立词元为条件。

<!--en:9b3c8a18-->
3. SSM 输出与第二条分支经 SiLU 激活后的结果按元素相乘，再经 $\mathbf{W}_\textrm{out}$ 投影回宽度 $d$。

<!--en:fde4c352-->
4. 为节省参数，$\mathbf{W}_\Delta \in \mathbb{R}^{H \times H}$ 通过瓶颈秩 $R = \lceil d / 16 \rceil$ 进行分解。

<!--en:ce92a697-->
![Mamba 层。输入被投影为两条宽度为 $H = 2d$ 的分支；一条依次经过短因果卷积、SiLU 与选择性 SSM，后者的步长及写入、读取向量均由其输入计算得到；另一条经 SiLU 后对结果进行门控。最后一次投影将宽度映射回 $d$。](../img/mdl-modernrnn-mamba-block.svg)

<!--en:7f9cb1aa-->
### 用扫描进行训练

<!--en:b56096ab-->
由于 :eqref:`eq_selective_ssm` 在每步上仍是对 $H \times N$ 状态的仿射循环 $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$，`d2l.linear_scan` 可并行求值全部 $T$ 个状态。然而，将每个词元的状态扩展为 $H \times N$ 个数会使激活显存放大 $2N$ 倍：直接对倍增扫描的 $\lceil \log_2 T \rceil$ 轮执行朴素自动微分会保留 $\sim 2\lceil \log_2 T \rceil$ 个形状为 $(B, T, H, N)$ 的张量（在我们的小型复制模型中每层已达 $\sim 2\textrm{ GB}$，在大语言模型规模下则高达数百 GB）。

<!--en:75fe9810-->
我们可以通过注意到反向传播的状态梯度 $\mathbf{g}_t = \partial \ell / \partial \mathbf{h}_t$ 满足反向时间仿射循环，从而避免保存中间扫描轮次：

<!--en:ba632191-->
且参数梯度为 $\partial \ell / \partial \mathbf{b}_t = \mathbf{g}_t$ 与 $\partial \ell / \partial \mathbf{a}_t = \mathbf{g}_t \odot \mathbf{h}_{t-1}$。因此，反向传播只需在反时间方向上第二次调用 `linear_scan`，仅需保存前向衰减 $\mathbf{a}$ 与状态 $\mathbf{h}$（两个张量，而非 $\sim 20$ 个；Mamba 的融合 CUDA 核更进一步，将 $\mathbf{h}$ 保留在片上 SRAM 中并在反向传播时重新计算，如 :numref:`sec_memory_precision` 所述）。下面我们实现带有自定义反向传播的 `adjoint_scan`，并与标准自动微分进行对照验证。

<!--en:887f27cc-->
我们在长度为 $T = 100$ 的随机序列上验证对 `adjoint_scan` 求微分与通过 `d2l.linear_scan` 进行标准自动微分在 float32 精度下完全吻合：

<!--en:d4f06fae-->
自定义反向时间扫描的梯度与自动微分吻合至 $\sim 10^{-6}$。

<!--en:869d223f-->
### 实现

<!--en:70333e7b-->
`SelectiveSSM` 实现了 :eqref:`eq_selective_ssm`，并将 `dt_bias` 初始化为使 $\textrm{softplus}(\textrm{dt\_bias})$ 在 $[\textrm{dt\_min}, \textrm{dt\_max}] = [0.001, 0.1]$ 上呈对数均匀分布。传入 `selective=False` 会将 $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ 替换为可学习的逐通道常数（即在完全相同的 Mamba 块内构造 LTI 对照）。

<!--en:4ffe2f84-->
接下来我们添加 `log_coefficients` 来计算形状为 `(batch_size, T, H, N)` 的逐步对数衰减 $\Delta_{t,c}\boldsymbol{\lambda}$ 与写入项 $\Delta_{t,c} u_{t,c}\mathbf{B}_t$，并实现前向传播以运行 `adjoint_scan` 并将状态与 $\mathbf{C}_t$ 缩并：

<!--en:0ec0e493-->
`Mamba` 模块按照 :numref:`fig_mamba_block` 的双分支架构封装 `SelectiveSSM`：先由 `W_in` 将宽度 $d$ 扩展至 $2H = 4d$，在 SSM 分支上应用因果深度卷积 `conv` 与 SiLU，再用 `silu(Z)` 进行门控，最后经 `W_out` 投影回原宽度：

<!--en:4134d059-->
## 训练好的 Mamba 模型

<!--en:6b8f7e8a-->
### Mamba 的选择性复制

<!--en:9d5b5988-->
下面我们在选择性复制任务上训练 `Mamba`（每通道 $N = 4$ 个状态）及其非选择性消融模型 `Mamba, not selective`（`selective=False`，保留完全相同的投影、宽度为 4 的卷积与 SiLU 门）：

<!--en:2a4d0b44-->
`Mamba` 几乎复制了每一个符号：准确率达到 $95\%$ 以上，通常接近 $100\%$，领先于 `minGRU`。非选择性对照模型的准确率下降超过 $30$ 个百分点，且不同运行之间波动很大，这与 :citet:`Gu.Dao.2023` 报告的消融结果一致。两个模型的投影、卷积和门控完全相同，因此差异完全源于选择性本身。练习 :exref:`ex_mamba-longer-sequences` 将进一步测试零样本长度外推至 $4{,}096$ 个填充词元时的表现。

<!--en:d256100e-->
### 对状态的贡献

<!--en:26e52489-->
为了看清 `Mamba` *如何*保留四个标记符号而忽略填充词元，我们将第一个查询词元处的最终状态分解为每个较早位置 $s \le T$ 的贡献。在展开循环 $\mathbf{h}_T = \sum_{s=1}^T (\prod_{r=s+1}^T \mathbf{a}_r) \odot \mathbf{b}_s$ 中，位置 $s$ 经衰减后的项的欧几里得范数 $\|\exp(\sum_{r=s+1}^T \log \mathbf{a}_r) \odot \mathbf{b}_s\|_2$ 度量了位置 $s$ 的写入在第 $T$ 步状态中的留存量。

<!--en:6d8bc512-->
为 `d2l.S4D` 添加 `log_coefficients` 方法，使其以与 `SelectiveSSM` 相同的 `(batch_size, T, d, N)` 格式导出逐步对数衰减与写入项：

<!--en:ca84bbf6-->
应该观察两层中的哪一层？训练过程并未规定模型必须在某一层完成选择，因此我们对两层都进行探测。`layer_contributions` 运行给定层之下的模块，提取该层在截断至首个查询词元的测试序列 `X`（`X[:, :-3]`）上的对数衰减与写入项，并计算 `state_contributions`。我们将其应用于 `S4D` 以及两次训练得到的 `Mamba` 的两层：

<!--en:6a43e6bd-->
由于宽度为 4 的因果卷积会将每个标记符号扩散到最多 4 个连续位置，`symbol_windows` 收集从每个符号开始的 4 位置窗口（不超过整条序列的 $\le 1.6\%$）。我们对每一层打印源自这些窗口的最终状态占比，随后为每个模型绘制占比较大那一层的全部 $1{,}025$ 个位置的贡献曲线：

<!--en:dd011d86-->
该占比取决于符号在单条序列中恰好落在了何处。一种局部度量是*尖峰比*：符号的 4 步窗口内的最大贡献，除以其紧邻前一个填充词元的贡献。我们在 64 条新测试序列的符号上计算它的中位数，同样覆盖两层：

<!--en:cb5123e9-->
`S4D` 的分布曲线遵循近因性：它朝序列末尾平滑上升，符号窗口仅贡献最终状态的百分之几，与它们在位置中所占比例相差无几。符号确实比其前面的填充词元突出至多几十倍，因为固定滤波器对不同词元的响应强度可以不同，但它无法将词元保持得更久。在 `Mamba` 中，执行选择的层将符号抬高到相邻填充词元的数百至数万倍，四个窗口贡献了该层状态的很大一部分，往往是绝大部分。训练并不预先决定哪一层承担选择：在部分运行中两层都在选择；在另一些运行中只有一层选择，且可能是任意一层，另一层的尖峰比则不大于 `S4D`。正因如此，表格列出了两层，而图中展示的是选择性更强的那一层。

<!--en:b5f6e63a-->
模型层是如何产生如此尖峰的？最自然的猜测是它在每个符号处迈出大步，从而写入符号并冲刷掉之前的填充词元。但训练好模型的步长表明并非如此。在 $H = 96$ 个通道上取平均时，符号处的步长通常并不大于填充词元处的步长。选择只由极少数通道完成：每个符号仅由其中两三个通道承载。在填充词元上，这些通道取步长 $\Delta_{t,c}$ 约为 $10^{-5}$，因此既不衰减也不写入，状态处于冻结状态；在符号处，同样的通道取步长约 $0.1$ 到 $1.5$，而由于写入项 $\Delta_{t,c}\, x_{t,c}\, \mathbf{B}_t$ 与步长成正比，符号便以全强度进入状态。这样的步长也会衰减该通道先前的状态，但衰减因子不大，抹除前面的填充词元对尖峰的贡献微乎其微。此处的“选择”是向少数冻结通道进行的强力写入，而非冲刷整个状态。

<!--en:adb5ad39-->
### 语言建模

<!--en:986607fd-->
最后，我们在字节级 WikiText-103 基准（`d2l.SeqLM`，4 个模块，宽度 $d = 256$，128 字节窗口，1,000 步）上比较 `Mamba`、`minGRU` 与 `attention`。首先加载 128 字节的 `WikiText103` 数据流：

<!--en:ac9e82df-->
接着定义 `text_model(mixer, d)` 并配置四个实验组 `arms`，其中包括参数量与 `Mamba` 扩展通道相匹配的 `minGRU, d=309`（$3.99\textrm{M}$ 参数）：

<!--en:6d9eadb8-->
调用 `d2l.text_table` 为每种架构训练两个随机种子各 $1{,}000$ 步，并列出各窗口位置区间的验证损失及单步延迟：

<!--en:72084a19-->
`Mamba` 达到 $1.30$ 奈特/字节——与 :numref:`subsec_deep-rnn` 中的完整 `LSTM` 和 `GRU` 持平，同时能够通过并行扫描训练，并且优于等宽的 `minGRU` $0.05$ 奈特/字节，优于参数匹配的 `minGRU, d=309` $0.03$ 奈特/字节。由于 `Mamba` 对每个词元扫描的是 $H \times N = 512 \times 16 = 8{,}192$ 个数的状态（比 `minGRU` 的 256 个数状态大 $32\times$），其未融合的训练单步耗时是 `minGRU` 的 $2\times$–$4\times$；不过在推理阶段，这 $32d$ 个数的状态（加上宽度为 4 的卷积缓冲区的 $6d$ 个数）仅相当于多头注意力中 19 个词元的 KV 缓存。更进一步，将 Mamba 的 $H \times N$ 状态视为由 $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ 更新、由 $\mathbf{C}_t$ 查询的外积矩阵记忆 $\mathbf{S}_t$，便直接引出了 :numref:`sec_matrix-state` 中的矩阵状态循环与分块矩阵乘法训练。

<!--en:30ac03ff-->
## 小结

<!--en:f723656f-->
时不变状态空间模型仅按滞后距离对过去输入加权，因而在选择性复制等内容选择性任务上失效。选择性状态空间模型根据每个输入词元计算逐通道步长 $\boldsymbol{\Delta}_t = \textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$ 以及共享的写入与读取向量 $\mathbf{B}_t, \mathbf{C}_t$。在单状态（$N = 1$）情形下，$e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ 恰好还原出 `MinGRU` 更新门；当配备以速率 $-1, \ldots, -N$ 初始化的 $N$ 个状态和对数均匀的 $\Delta$ 偏置时，`Mamba` 将内容选择与多时间尺度记忆结合在一起。通过反向时间扫描（`adjoint_scan`）对并行扫描求微分，避免了保存 $O(\log_2 T)$ 轮中间倍增结果。在选择性复制任务上，`Mamba` 的准确率达到 $95\%$ 以上（关闭选择性后下降 $>30$ 个百分点），这归功于少数在填充词元上保持冻结、在符号处以大步长写入的通道；而在字节级 WikiText-103 上，它与完整的 LSTM 和 GRU 持平，同时领先参数匹配的 `MinGRU` $0.03$ 奈特/字节。

<!--en:2294243a-->
## 练习

<!--en:a04cb1a8-->
1. **近似写入**。 Mamba 保留了零阶保持的衰减 $e^{\Delta\lambda}$，但改用权重 $\Delta$ 而非 $(e^{\Delta\lambda} - 1)/\lambda$ 进行写入。
   :exlabel:`ex_mamba-approximate-write`
    1. 当 $\lambda = -1$ 时，求使两个权重相差小于 10% 的最大 $\Delta$。
    1. 对于 $\lambda = -1$、写入向量为 1 且使用精确权重的单状态模型，证明从零开始的状态始终保持在零与已见输入所张成的区间内。构造一列取值在 $[-1, 1]$ 内的输入序列，使采用权重 $\Delta$ 的状态离开该区间。是什么使训练好的 Mamba 模型中的数值保持在合理范围内？

<!--en:bc69a30c-->
1. **扫描的显存开销**。 对于具有 $H$ 个通道与 $N$ 个状态的 Mamba 层、批量大小为 $B$ 且长度为 $T$ 的小批量以及 32 位浮点数，分别计算反向传播为扫描保存的字节数：（a）穿过倍增扫描的各轮，（b）使用伴随扫描，以及（c）使用仅保存层输入并重算状态的融合核。在 $H = 4096$、$N = 16$、$B = 8$、$T = 8192$ 时对三者求值，并与单块 GPU 的显存容量比较。

<!--en:690e2632-->
1. [code] **更长的序列**。 将在查询前包含 1,024 个位置上训练好的 Mamba 模型，在不重新训练的情况下评估于包含 2,048 和 4,096 个填充词元（`num_fillers`）的序列上。
   :exlabel:`ex_mamba-longer-sequences`
    1. 它是否仍能复制符号？与 minGRU 比较。
    1. 对选择性更强那一层的每个通道，计算其最慢状态在 1,000 个填充词元上的衰减。有多少个通道能够将符号保持跨越 4,096 个填充词元？

<!--en:1c64297d-->
1. [code] **哪一部分必须具有选择性**？ ●
    1. 本节的两个 Mamba 模型之间还存在两个变体：输入依赖步长配固定写入和读取向量 $\mathbf{B}$ 与 $\mathbf{C}$，以及固定步长配输入依赖 $\mathbf{B}_t$ 与 $\mathbf{C}_t$。分别将两者各训练两次。哪一种能解决该任务？将结果与上文测得的尖峰比联系起来。
    1. 在训练好的 Mamba 模型中，将两层在每个符号起始的四个位置（即上文测量的窗口）处的步长替换为它们在填充位置上的中位数，使两层都无法以大步长写入符号。准确率下降多少？再将所有其他位置的步长替换为它们在窗口上的中位数，使两层都无法跳过填充词元。然后每次仅干预一层。所得结果是否与上文测得的状态占比一致？

<!--en:81b109d3-->
1. [code] **生成**。 为 `SelectiveSSM` 和 `Mamba` 添加 `step` 方法，在给定 SSM 状态与卷积最近三次输入的条件下处理单个词元，并返回输出与新状态。检查逐步递推一条序列能否复现前向传播的输出。该层在词元之间需要携带多少个数值？

<!--en:c8772a6f-->
1. [code] **较短的初始记忆**。 minGRU 尽管以约一步的记忆初始化门，却仍学会了复制。检验“离查询最近的符号教会了门”这一解释。
   :exlabel:`ex_mamba-short-memories`
    1. 记录 minGRU 在训练前后在填充词元上的门值，并针对训练好的模型按符号到查询的距离排序，分别统计每个查询的准确率。它对哪些符号的复制效果最好？
    1. 将 Mamba 模型的步长初始化在 0.5 到 1 之间（`dt_min=0.5, dt_max=1.0`），使每个状态的初始记忆至多为两步。它在训练预算内能否学会复制符号？如果能，绘制第一层在训练前后于填充词元上的步长。
    1. 在查询前包含 4,096 个位置（此时符号靠近查询的情形更为罕见）以及将 minGRU 按 :numref:`sec_ssm` 中长程回忆实验方式初始化的条件下重复上述两项实验。

<!--en:5b6bf7a0-->
[讨论](https://d2l.discourse.group/t/36782)

<!--en:c42b91b5-->
选择性状态空间模型（Mamba）<br>**选择性复制 · 输入依赖步长 · softplus–sigmoid 对偶性 · 反向扫描伴随 VJP · 状态贡献**

<!--en:8c4b3d87-->
::: {.slide title="为什么时不变 SSM 无法完成内容选择"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:79883ac6-->
- **固定滞后核的缺陷**：在 §{sec_ssm} 中，`S4D` 以固定卷积系数 $K_k$ 对 $k$ 步前的任意词元加权，无论该词元是关键实体还是无信息的填充词元。

<!--en:73347de6-->
- **自然语言具有内容选择性**：读者必须将显著名词强力写入记忆并在变长从句间保持，同时忽略夹在中间的填充词元。

<!--en:8308fd11-->
- **为何 LTI 卷积无法解决选择性复制**：当目标符号出现在随序列随机变化的位置时，任何固定的滞后权重 $K_k$ 都无法对准目标。

<!--en:3197f7d5-->
::: {.slide title="结合 minGRU 的选择性与 S4D 的多时间尺度"}

<!--en:ed2509af-->
[统一两种范式]{.kicker}

<!--en:3653a55f-->
- **`MinGRU`（§{sec_linear-recurrence}）的优势**：拥有输入依赖门 $\mathbf{z}_t(\mathbf{x}_t)$，但每通道仅含 $N = 1$ 个标量，且初始半衰期 $\tau_{1/2} = 1$。

<!--en:6dc38fc1-->
- **`S4D`（§{sec_ssm}）的优势**：每通道拥有 $N = 16$ 个衰减速率 $-1, \ldots, -16$ 与对数均匀通道步长（跨通道半衰期 $0.4$ 到 $693$），但 LTI 步长 $\Delta_c$ 固定。

<!--en:3eed9347-->
- **`Mamba`（§{sec_mamba}）的统一**：在 $H \times N$ 多时间尺度状态上引入词元依赖的 $(\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t)$，并通过并行扫描与伴随扫描训练。

<!--en:97bc5d37-->
::: {.slide title="选择性复制基准：随机符号滞后"}

<!--en:00ffc4b0-->
[合成压力测试]{.kicker}

<!--en:0f986767-->
`copy_batch` 在 $1{,}028$ 词元跨度上测试基于内容的选择：

<!--en:2393cf88-->
- **序列布局**：$1{,}024$ 个填充词元（`0`）中在**随机位置**散布 $4$ 个标记符号（从词元 `2..9` 中均匀抽取），末尾第 $1{,}025 \ldots 1{,}028$ 步为 $4$ 个查询词元（`1`）。

<!--en:b06ff76c-->
- **预测目标**：在第 $j$ 个查询词元处按顺序输出第 $j$ 个标记符号（随机猜测准确率 $= 1/8 = 0.125$）。

<!--en:5ad85082-->
::: {.slide title="基线测试：时不变 S4D 与选择性 minGRU"}

<!--en:d48e8fc2-->
[基线结果]{.kicker}

<!--en:c6827c56-->
对两块 `SeqLM`（$d = 48$）执行 $1{,}500$ 步 Adam 训练（$\text{lr} = 3 \times 10^{-3}$，批量大小 $64$，各运行两次）：

<!--en:498aa7b0-->
- **`S4D` 停留在随机猜测附近（$\le 0.20$）**：固定滞后权重无法追踪在序列间随机移动的符号。

<!--en:d747e48e-->
- **为何 `minGRU` 虽以单步门初始化却能成功（$\approx 0.75$–$0.95$）**：与固定 $1{,}000$ 步延迟回忆（§{sec_ssm}）不同，随机放置偶尔会把标记符号放在查询前几步，从而提供短程梯度，逐步教会门在填充词元 `0` 上保持关闭。

<!--en:8aaa421c-->
::: {.slide title="精确对偶：Softplus 步长即 Sigmoid 门"}

<!--en:55c9f799-->
[定理 1（Gu 与 Dao，2023）]{.kicker}

<!--en:1c97577e-->
- **精确一维等价性（$N = 1, \lambda = -1$）**：以步长 $\Delta_t = \textrm{softplus}(s_t)$ 离散化 $h'(t) = -h(t) + x(t)$ 即得 $h_t = z_t h_{t-1} + (1 - z_t)x_t$（`MinGRU`）。

<!--en:ee45d29d-->
- **时钟调制**：填充词元（$s_t = -4.6 \implies \Delta_t \approx 0.01, z_t \approx 0.99$）冻结状态；标记符号（$s_t = +2.0 \implies \Delta_t \approx 2.13, z_t \approx 0.12$）覆盖状态。

<!--en:45d00d72-->
::: {.slide title="选择性 SSM 动力学：逐词元 Δt、Bt 与 Ct"}

<!--en:34f219aa-->
[选择性 SSM 方程]{.kicker}

<!--en:48b69c47-->
- **输入依赖投影**：由 $\mathbf{x}_t \in \mathbb{R}^H$ 计算秩-$R$ 步长 $\boldsymbol{\Delta}_t \in \mathbb{R}_+^H$ 以及共享的 $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^N$。

<!--en:0377c6c0-->
- **欧拉写入因子**：保留精确 ZOH 衰减 $e^{\Delta_{t,c}\boldsymbol{\lambda}}$，并采用一阶写入 $\Delta_{t,c} x_{t,c}\mathbf{B}_t$。

<!--en:8cfe9031-->
::: {.slide title="张量形状与低秩步长投影"}

<!--en:b6285020-->
[参数化细节]{.kicker}

<!--en:c164efbf-->
`SelectiveSSM` 中的每个张量在 $H = 2d$ 个扩展通道与 $N$ 个状态维度上都有明确的结构角色：

<!--en:94d07df3-->
| 物理量 | 形状 | 参数化与计算方式 |

<!--en:0d86ba93-->
| **通道输入** $\mathbf{x}_t$ | $(H,)$ | 扩展分支经宽度为 4 的因果卷积与 SiLU 后的输出 |

<!--en:646bbaa1-->
| **步长** $\boldsymbol{\Delta}_t$ | $(H,)$ | $\textrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t + \mathbf{b}_\Delta)$，其中瓶颈秩为 $R$ 的 $\mathbf{W}_\Delta \in \mathbb{R}^{H \times R} \times \mathbb{R}^{R \times H}$，$R = \lceil d/16 \rceil$ |

<!--en:e8bcd9a2-->
| **初始偏置** $\mathbf{b}_\Delta$ | $(H,)$ | 选取使 $\textrm{softplus}(\mathbf{b}_\Delta) \in [0.001, 0.1]$ 对数均匀分布（`dt + log(-expm1(-dt))`） |

<!--en:b8c2ab85-->
| **写入与读取** $\mathbf{B}_t, \mathbf{C}_t$ | 各为 $(N,)$ | 所有 $H$ 个通道共享的线性投影 $\mathbf{W}_B \mathbf{x}_t$ 与 $\mathbf{W}_C \mathbf{x}_t$ |

<!--en:ef5a1a73-->
| **衰减速率** $\boldsymbol{\lambda}$ | $(H, N)$ | $-\exp(\text{log\_neg\_rate})$，每通道均初始化为 $-1, -2, \ldots, -N$ |

<!--en:6789646f-->
| **循环状态** $\mathbf{h}_t$ | $(H, N)$ | 由按元素衰减 $e^{\Delta_{t,c}\lambda_{c,n}}$ 与秩-1 外积写入 $(\boldsymbol{\Delta}_t \odot \mathbf{x}_t)\mathbf{B}_t^\top$ 更新 |

<!--en:59c4e371-->
::: {.slide title="完整 Mamba 块的解剖"}

<!--en:25c78882-->
[模块架构]{.kicker}

<!--en:8a324631-->
1. **输入扩展（$\mathbf{W}_\textrm{in}$）**：将宽度 $d$ 投影为两条扩展宽度各为 $H = 2d$ 的分支 $(\mathbf{U}, \mathbf{Z})$。

<!--en:9c5b3585-->
2. **短因果卷积**：宽度为 $4$ 的深度因果 `Conv1d` 接 $\textrm{SiLU}$，在计算 $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ 前混合连续 $4$ 个词元，使选择机制能够观察局部上下文。

<!--en:490d7a79-->
3. **选择性 SSM 与类 SwiGLU 门**：计算 $\textrm{SSM}(\mathbf{U}) \odot \textrm{SiLU}(\mathbf{Z})$，再通过 $\mathbf{W}_\textrm{out}$ 投影回宽度 $d$。

<!--en:a776225f-->
::: {.slide title="陷阱：四维扫描中的激活显存爆炸"}

<!--en:2fc3255e-->
[系统瓶颈]{.kicker}

<!--en:97b78b22-->
- **无法使用 FFT 捷径**：时变 $\boldsymbol{\Delta}_t$ 破坏了 LTI 卷积，必须在 $(B, T, H, N)$ 上运行四维并行扫描。

<!--en:7681259a-->
- **32× 状态扩展（$H = 2d, N = 16$）**：朴素自动微分会保存 $\sim 20$ 个中间倍增轮次张量——在玩具实验中每层就占 $\sim 2\text{ GB}$，在大语言模型规模下每层达 $\sim 190\text{ GB}$。

<!--en:879dbab0-->
::: {.slide title="伴随扫描：借助反向扫描求微分"}

<!--en:30b2cfb2-->
[内存高效的反向传播]{.kicker}

<!--en:2966c4d5-->
- **反向时间线性循环**：仅需对 `linear_scan` 执行一次反向调用即可求得 $\mathbf{g}_{T:1}$。

<!--en:63d58673-->
- **10× 显存缩减（`adjoint_scan`）**：只需保存 $2$ 个张量 $(\mathbf{a}, \mathbf{h})$，无需保存 $\sim 20$ 轮中间扫描结果。

<!--en:2e4a6ea6-->
::: {.slide title="对照自动微分验证自定义 VJP 伴随扫描"}

<!--en:5a9f82c4-->
[梯度验证]{.kicker}

<!--en:859ae12c-->
在 $T = 100$ 的批次上对比 `adjoint_scan` 与经由 `linear_scan` 的标准自动微分所得梯度 $\partial \ell / \partial \mathbf{a}$ 和 $\partial \ell / \partial \mathbf{b}$：

<!--en:785bef0c-->
反向时间伴随扫描以极小的激活显存开销产生了在 `float32` 精度（$\sim 10^{-6}$）下完全一致的梯度。

<!--en:9310a8a7-->
::: {.slide title="选择性复制：Mamba 与非选择性消融"}

<!--en:337d8cee-->
[受控消融]{.kicker}

<!--en:86e36aea-->
我们在同一架构下训练两块 `Mamba`（$N = 4$）与 `Mamba, not selective`（`selective=False`，保留完全相同的输入/输出投影、宽度为 4 的因果卷积与 SiLU 输出门，但将 $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ 固定为可学习的通道常数）：

<!--en:569bfac3-->
**选择性是决定性机制**：`Mamba` 达到 **$0.95$ 或更高的准确率**，通常接近 $1.00$；而在相同模块中冻结 $\boldsymbol{\Delta}, \mathbf{B}, \mathbf{C}$ 会使准确率暴跌 **$>30$ 个百分点**（且不同随机种子间剧烈波动）。

<!--en:6f6c6828-->
::: {.slide title="按词元位置分解最终状态"}

<!--en:0d7e8d09-->
[机理可解释性]{.kicker}

<!--en:a7348a4c-->
- **逐位置留存范数**：`state_contributions` 度量位置 $s$ 经衰减后的写入在 $\mathbf{h}_T$ 中的欧几里得范数。

<!--en:e093d374-->
- **宽度为 4 的卷积窗口**：每个标记符号扩散至 $\{s, \ldots, s+3\}$（不超过 $1{,}025$ 个词元的 $\le 1.6\%$）。

<!--en:7f0da91b-->
::: {.slide title="Mamba 在标记符号处出现尖峰；S4D 仅追踪近因"}

<!--en:ac37ff83-->
[状态贡献分布]{.kicker}

<!--en:350b591a-->
每层中源自符号窗口（占总位置的 $1.6\%$）的最终状态占比，以及各模型在选择性更强那一层上全部 $1{,}025$ 个位置的贡献曲线：

<!--en:a315ceb3-->
::: {.slide title="量化选择性：符号-填充尖峰比"}

<!--en:5acea507-->
[少数通道的大步长]{.kicker}

<!--en:094e1515-->
**尖峰比**定义为符号的 4 词元窗口内的峰值贡献除以其紧邻前一个填充词元的贡献。$64$ 条测试序列上所有符号的中位数（覆盖两层）：

<!--en:e7522159-->
- **数量级放大**：在执行选择的层中，`Mamba` 的符号贡献高出相邻填充词元**数百至数万倍**。`S4D` 最多只有几十倍：固定滤波器对不同词元的响应强弱可以不同，但无法将其保持更久。两层可能同时选择，也可能只有一层选择，且因运行而异。

<!--en:416bdf3d-->
- **由少数通道完成门控**：每个符号由 **$H = 96$ 个通道中的两三个**承载。在填充词元上它们取 $\Delta_{t,c} \approx 10^{-5}$，冻结状态且几乎不写入；在符号上它们取 $\Delta_{t,c} \approx 0.1$ 到 $1.5$，**强力写入**（$\Delta_{t,c} x_{t,c}\mathbf{B}_t$）。该步长仅轻微衰减旧状态：尖峰是向冻结通道的强力写入，而非冲刷。

<!--en:403564a1-->
::: {.slide title="字节级 WikiText-103 上的 Mamba、minGRU 与注意力"}

<!--en:a94e4287-->
[语言建模基准]{.kicker}

<!--en:0d92956e-->
在 128 字节 WikiText-103 窗口上对比 4 块 `Mamba`、`minGRU`、因果 `attention`（$d = 256$）以及参数匹配的 `minGRU, d=309`（$3.99\text{M}$ 参数）：

<!--en:323f8488-->
`Mamba` 达到 **$1.30$ 奈特/字节**——与 §{sec_lstm} 中完整的顺序 LSTM 和 GRU 持平，同时可通过并行扫描训练，并领先参数匹配的 `minGRU, d=309` **$0.03$ 奈特/字节**。

<!--en:dfd1fd50-->
::: {.slide title="概念检验：Softplus 门、状态规模与伴随扫描"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:aa6b5a39-->
尝试解答以下三个问题：

<!--en:a6c53d9c-->
1. 在单状态选择性 SSM（$N = 1, \lambda = -1$）中，怎样的步长预激活值 $s_t$ 能产生离散保持因子 $z_t = e^{-\textrm{softplus}(s_t)} = 0.999$（半衰期 $\approx 693$ 步）？

<!--en:5c336082-->
2. 对于模型宽度 $d = 256$ 的 `Mamba` 层（$H = 2d = 512$，$N = 16$，宽度为 4 的因果卷积），在自回归生成期间每条序列需携带多少个数值？这相当于多少个词元的注意力 KV 缓存（每词元 $2d$ 个数）？

<!--en:10174a7c-->
3. 为什么 `adjoint_scan` 能将扫描的激活显存从 $O(B T H N \log_2 T)$ 降至 $O(B T H N)$？

<!--en:557b98b6-->
**解答**：

<!--en:eff4cdaf-->
1. 由于 $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t) = 0.999$，需要 $-s_t = \log(0.999 / 0.001) = \log 999 \approx 6.91 \implies \mathbf{s_t \approx -6.91}$（$\Delta_t \approx 0.001$）。

<!--en:e716cf2a-->
2. SSM 状态保存 $H \times N = 512 \times 16 = 8{,}192 = 32d$ 个数（相当于 $16$ 个词元的 KV 缓存），再加上卷积最近 $3$ 步宽度为 $H = 2d$ 的输入（$3 \times 2d = 6d$ 个数，相当于 $3$ 个词元的 KV 缓存）：**总计 $38d = 9{,}728$ 个数，在任意序列长度下都仅相当于 $19$ 个词元的注意力 KV 缓存**。

<!--en:f22b1e91-->
3. 标准自动微分会保存每一轮倍增扫描的输出（共 $\lceil \log_2 T \rceil$ 轮），而 `adjoint_scan` 仅保存最终前向状态 $\mathbf{h}$ 和衰减 $\mathbf{a}$，并通过一次反向扫描计算 $\mathbf{g}_t = \mathbf{g}_t^{\text{direct}} + \mathbf{a}_{t+1}\odot \mathbf{g}_{t+1}$。

<!--en:d63c43f8-->
::: {.slide title="小结：选择性状态空间模型（Mamba）"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:2d580cec-->
| 组件 / 模型 | 数学机制 | 关键能力与实证结果 |

<!--en:2e27813e-->
| **Softplus–门控恒等式** | $e^{-\textrm{softplus}(s_t)} = \sigma(-s_t)$ | 连通连续步长 $\Delta_t$ 与 `MinGRU` 更新门 $z_t$ |

<!--en:43566dd1-->
| **选择性 SSM（`Mamba`）** | $\mathbf{h}_t^{(c)} = e^{\Delta_{t,c}\boldsymbol{\lambda}} \odot \mathbf{h}_{t-1}^{(c)} + \Delta_{t,c} x_{t,c}\mathbf{B}_t$ | 词元依赖的 $\boldsymbol{\Delta}_t, \mathbf{B}_t, \mathbf{C}_t$ 结合多时间尺度速率 $\lambda_n = -n$ |

<!--en:22e64d30-->
| **伴随扫描 VJP** | $\mathbf{g}_t = \nabla_{\mathbf{h}_t}\ell + \mathbf{a}_{t+1} \odot \mathbf{g}_{t+1}$ | 借助反向时间扫描对扫描求微分；仅保存 $2$ 个张量而非 $\sim 20$ 个 |

<!--en:bd861032-->
| **选择性复制** | $1{,}024$ 个填充词元中散布 $4$ 个随机位置符号 | `Mamba` 达到 **$0.95$ 及以上**（`S4D` $\le 0.20$；非选择性 Mamba 下降 $>30$ 个百分点） |

<!--en:f2045d14-->
| **WikiText-103 字节级** | 4 块 `SeqLM`（$d = 256$，$128$ 字节） | `Mamba` 达到 **$1.30$ 奈特/字节**（持平 LSTM/GRU；领先 `minGRU, d=309` $0.03$） |
