<!--en:075ae896-->
# 线性循环与并行扫描

<!--en:4ac014eb-->
:numref:`sec_lstm` 中的门控网络能将信息保持数百步，但它们依然逐词元处理序列，因为每一步的门与候选状态都依赖于上一时刻状态 $\mathbf{h}_{t-1}$。在长度为 $4{,}096$ 的序列上，GRU 要串行执行 $4{,}096$ 次更新，训练期间大部分 GPU 算力处于闲置，而 Transformer 却能通过大矩阵乘法并行处理所有位置。循环网络能否在保留 $O(1)$ 状态自回归生成的同时，实现跨所有位置的并行训练？

<!--en:67051a91-->
可以——只要让门与候选状态仅依赖于当前输入 $\mathbf{x}_t$，使循环关于 $\mathbf{h}_{t-1}$ 变为*线性*（更准确地说是*仿射*）。仿射更新可以像前缀和一样按结合律复合 :cite:`Hillis.Steele.1986`，在 $\lceil \log_2 T \rceil$ 轮并行计算内求得全部 $T$ 个状态。下面我们从标量衰减出发过渡到 :citet:`Feng.Tung.Ahmed.ea.2024` 的极简 GRU（`MinGRU`），实现并行结合扫描，在字节级 WikiText-103 上评估 `MinGRU`，并在直至 $16{,}384$ 词元的长度上对比顺序 GRU 与因果注意力的挂钟时间缩放。

<!--en:553186e2-->
## 线性循环

<!--en:2cb474b8-->
### 单个衰减数

<!--en:eb03fda8-->
从保留先前值固定比例 $a \in (0, 1)$ 并加上输入 $x_t$ 的标量状态 $h_t$ 开始：

<!--en:2b4858d8-->
展开 :eqref:`eq_lr-scalar` 即可用过去输入直接表示 $h_t$：

<!--en:734ee400-->
每个 $h_t$ 都是过去输入的指数加权移动平均，半衰期为 $\ln 2 / \ln(1/a)$ 步（$a = 0.9$ 时为 $\approx 7$ 步；$a = 0.999$ 时为 $\approx 693$ 步），且梯度 $\partial h_t / \partial x_s = a^{t-s}$ 按完全相同的速率衰减。

<!--en:c91506e0-->
### 输入相关的衰减

<!--en:3f17df55-->
推广至带输入相关逐元素衰减 $\mathbf{a}_t \in (0, 1)^d$ 与*写入*向量 $\mathbf{b}_t \in \mathbb{R}^d$ 的向量状态 $\mathbf{h}_t \in \mathbb{R}^d$，即得仿射循环：

<!--en:46afd3b3-->
展开 :eqref:`eq_affine_recurrence` 后，幂次 $a^{t-s}$ 变为中间衰减因子的累积乘积：

<!--en:87427059-->
由于 $\mathbf{a}_t$ 与 $\mathbf{b}_t$ 仅依赖于 $\mathbf{x}_t$，全部 $T$ 个衰减向量和写入向量可在循环开始前跨整条序列并行算完。又因每个 $\mathbf{a}_r \in (0, 1)^d$，过去的写入可以被选择性地保留（$\mathbf{a}_r \approx \mathbf{1}$）或清空（$\mathbf{a}_r \approx \mathbf{0}$）而永不爆炸。

<!--en:f9fd904b-->
### 极简 GRU

<!--en:e67efe9d-->
观察 :numref:`sec_gru` 的标准 GRU 中上一时刻状态 $\mathbf{h}_{t-1}$ 进入的三处位置：

<!--en:4f6d73de-->
随后为 $\mathbf{h}_t = \mathbf{z}_t \odot \mathbf{h}_{t-1} + (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$。去掉这三处标记的循环依赖（从而彻底省去重置门 $\mathbf{r}_t$），即得 :citet:`Feng.Tung.Ahmed.ea.2024` 的*极简 GRU*（*minGRU*）：

<!--en:cd1cdd19-->
这正是衰减为 $\mathbf{a}_t = \mathbf{z}_t$、写入为 $\mathbf{b}_t = (1 - \mathbf{z}_t) \odot \tilde{\mathbf{h}}_t$ 的仿射循环 :eqref:`eq_affine_recurrence`，将每层参数量从 $6d^2$ 削减至 $2d^2$。尽管单层 minGRU 无法根据 $\mathbf{h}_{t-1}$ 中已有内容来调节门控，但堆叠多层带逐位置 MLP 的 minGRU 块可以在不牺牲跨时间并行求值的前提下恢复部分这种能力：每一层的门都能看到下一层的状态。这提供了每层一轮状态相关门控，而 GRU 在每一步都有一轮。:numref:`subsec_dn-state-tracking` 将度量固定轮数无法完成的任务。

<!--en:ab53b684-->
## 并行扫描

<!--en:faccc20b-->
### 复合仿射步

<!--en:527f381a-->
朴素地为所有 $t = 1, \ldots, T$ 求值展开和 :eqref:`eq_lr-unrolled-gated` 需要 $O(T^2)$ 次运算。我们转而利用函数复合的结合律。用有序对 $(\mathbf{a}_t, \mathbf{b}_t)$ 表示第 $t$ 步的仿射映射 $\mathbf{h} \mapsto \mathbf{a}_t \odot \mathbf{h} + \mathbf{b}_t$。先执行第 1 步再执行第 2 步得到 $\mathbf{a}_2 \odot (\mathbf{a}_1 \odot \mathbf{h} + \mathbf{b}_1) + \mathbf{b}_2$，仍是仿射映射，其系数为：

<!--en:9b2f721a-->
因为函数复合满足结合律，且任意一段连续步骤的复合仍是同样大小的单个 $(\mathbf{a}, \mathbf{b})$ 对，从 $\mathbf{h}_0 = \mathbf{0}$ 出发计算 $\mathbf{h}_1, \ldots, \mathbf{h}_T$ 就归约为在 $\bullet$ 下的结合前缀*扫描*（从第 $t$ 个前缀的第二个分量读出 $\mathbf{h}_t$）。

<!--en:048b650e-->
### 倍增调度

<!--en:9edab3e0-->
:numref:`fig_scan_tree` 展示了 :citet:`Hillis.Steele.1986` 在 $T = 8$ 步上的并行倍增调度。在第 $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$ 轮中，每个位置与前移步幅 $2^r$ 处的位置合并。经过 $\lceil \log_2 T \rceil$ 轮后，每个位置都持有完整的前缀。

<!--en:ea68843a-->
![八步上的并行扫描。每个方框标明其值合并了哪些步骤，$(1{:}4)$ 表示第 1 至 4 步。每轮中每个位置都与固定步幅之前的位置合并（蓝色箭头），步幅逐轮翻倍；虚线箭头原样复制数值。青色方框持有完整前缀。经过 $\log_2 8 = 3$ 轮后所有位置均完成。](../img/mdl-modernrnn-scan-tree.svg)

<!--en:c677c2e4-->
Hillis-Steele 倍增调度在 $\lceil \log_2 T \rceil$ 轮并行计算中执行 $O(T \log_2 T)$ 次合并，而 :citet:`Blelloch.1990` 的*工作高效*上扫/下扫树调度在 $2\lceil \log_2 T \rceil$ 轮收缩计算中仅执行 $\sim 2T$ 次合并。

<!--en:507bf689-->
我们将简洁的倍增调度写作 `associative_scan`。

<!--en:e4af7dfc-->
我们调用 XLA 内置的工作高效 `jax.lax.associative_scan`。

<!--en:869d223f-->
### 实现

<!--en:f2035749-->
`linear_scan` 沿时间轴（轴 1）计算 :eqref:`eq_affine_recurrence` 的全部状态 $\mathbf{h}_1, \ldots, \mathbf{h}_T$，并将可选初始状态 $\mathbf{h}_0$ 折入第一步写入 $\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$。

<!--en:5701493e-->
我们在非 2 的幂长度 $T = 100$ 上将 `linear_scan` 与逐步顺序循环核对。

<!--en:1ecba678-->
并行扫描与顺序循环在 float32 舍入容差（$< 10^{-6}$）内完全一致。

<!--en:f8151318-->
## 线性循环语言模型

<!--en:ac4e0e12-->
### 文本上的 minGRU

<!--en:f66dc32e-->
围绕两个线性投影（$\mathbf{W}_\textrm{z}$ 与 $\mathbf{W}_\textrm{h}$）封装 `linear_scan`，即实现可无缝接入 `d2l.SeqLM` 的序列混合器 `MinGRU` :eqref:`eq_mingru`。

<!--en:c39b4c56-->
从门中去掉 $\mathbf{h}_{t-1}$ 在字节级 WikiText-103 上会损失多少建模质量？采用与 :numref:`subsec_deep-rnn` 完全相同的设置（4 块 `d2l.SeqLM`、128 字节窗口、1,000 步），我们先定义 `text_model` 与三个对比 `arms`：`GRU`（$d = 256$，$3.81\textrm{M}$ 参数）、等宽 `minGRU`（$d = 256$，$2.76\textrm{M}$ 参数）以及展宽至等参数量的 `minGRU`（`minGRU, d=302`，$3.81\textrm{M}$ 参数）：

<!--en:516497af-->
我们加载 128 字节 `WikiText103` 数据集，在全部三组上运行 `d2l.text_table`，并保留第一个训练好的 `minGRU` 模型以供探查：

<!--en:78a5f29d-->
在等宽（$d = 256$）下，`minGRU` 落后 `GRU` $\sim 0.05$ 奈特/字节（$1.35$ 对比 $1.30$）；在等参数量（`minGRU, d=302`）下它弥补了约五分之二的差距（$\sim 1.33$），与 :numref:`subsec_deep-rnn` 的朴素 $\tanh$ RNN 并驾齐驱，同时胜过注意力基线（$1.38$），并且通过并行扫描而非顺序循环完成训练。

<!--en:6f13ac1c-->
### 深入已训练的模型

<!--en:cd6d0c1b-->
为了检验 `minGRU` 对循环状态的依赖程度，我们在每一步之前将其状态清零来评估已训练的 $d = 256$ 模型（`StateReset`，使 $\mathbf{h}_t = \mathbf{b}_t$ 仅取决于当前字节）。

<!--en:83eff573-->
清零状态会使验证损失从 $1.35$ 飙升至 $2.48$ 奈特/字节（基本退回 :numref:`sec_gpt` 中 $2.45$ 奈特/字节的经验字节二元基线），证实超过 $1.1$ 奈特/字节的收益来自状态承载的上下文。

<!--en:5bfe6149-->
我们还可以检视第一块中更新门衰减 $\mathbf{z}_t$ 在训练前后的分布。向 `d2l.SeqLM` 添加 `first_mixer_input` 以便提取送入首个混合器的规范化词元嵌入。

<!--en:4eaa1a18-->
将验证小批量送入未训练 `minGRU` 与已训练 `model` 的 `first_gates`，制表统计超过 $0.5$、$0.9$ 与 $0.99$ 的更新门比例：

<!--en:09683d25-->
训练使半衰期 $\ge 7$ 字节（$g > 0.9$）的门比例扩大了十倍以上（从 $\sim 1\%$ 增至约 $18\%$），与 128 字节窗口所需的词级时间尺度相匹配；但在零偏置初始化下，几乎没有门达到 $g > 0.99$（半衰期 69 字节）。

<!--en:bb396fe5-->
## 与注意力的开销对比

<!--en:3ea1e294-->
### 工作量、深度与内存

<!--en:7a20e199-->
:numref:`tab_linear-recurrence-cost` 对比了宽度为 $d$ 的单层在 $T$ 个词元上的渐近训练工作量、顺序深度以及自回归生成状态。

<!--en:c098b47f-->
:宽度为 $d$ 的单层在 $T$ 个词元上的开销（忽略常数因子）。

<!--en:ab2e7ff7-->
| 层类型 | 训练工作量 | 顺序步数 | 生成时内存 |

<!--en:6c6b5287-->
| GRU，逐步执行 | $T d^2$ | $T$ | $d$ |

<!--en:bdf03237-->
| minGRU，倍增扫描 | $T d^2 + T d \log_2 T$ | $\log_2 T$ | $d$ |

<!--en:9229226f-->
| minGRU，工作高效扫描 | $T d^2 + T d$ | $2 \log_2 T$ | $d$ |

<!--en:884ea703-->
| 因果注意力 | $T d^2 + T^2 d$ | 少数几次矩阵乘法 | $2 T d$ |

<!--en:65d996a9-->
`GRU` 与 `minGRU` 都执行 $O(Td^2)$ 投影工作量并在解码时携带 $O(d)$ 状态向量，但 `minGRU` 将训练顺序深度从 $T$ 次矩阵-向量步降至 $O(\log_2 T)$ 轮逐元素扫描。因果注意力在训练时顺序深度为 $O(1)$，但其注意力打分与混合工作量按 $O(T^2 d)$ 二次增长（在 $T \approx 4d$ 附近超过 $8Td^2$ 投影 FLOPs），推理 KV 缓存则按 $2Td$ 线性增长。

<!--en:709e074b-->
### 实测开销

<!--en:388695b3-->
为了观察这些缩放律在真实硬件上何处交叉，我们在宽度 $d = 256$、float16 下对一次前向加反向传播计时：令序列长度 $T$ 从 $512$ 扫描至 $16{,}384$，同时保持每批总词元数恒定为 $B \times T = 65{,}536$。总词元数固定时，任何开销严格线性于 $T$ 的层都会呈平坦曲线，而受 $O(T)$ 顺序步数或 $O(T^2)$ 两两工作量主导的层，每次 $T$ 翻倍都会令运行时间翻倍。

<!--en:83efca2c-->
在序列长度 $T \in \{512, 1024, 2048, 4096, 8192, 16384\}$ 上扫描 `time_call`，在对数-对数坐标下对比 `GRU`、`minGRU` 与 `attention` 的挂钟运行时间：

<!--en:3024f70d-->
实测缩放曲线与 :numref:`tab_linear-recurrence-cost` 高度吻合：

<!--en:d00847cc-->
- **`GRU`**：在每个长度下都最慢，从 $T = 512$ 到 $16{,}384$ 增长超过 $15\times$，因为其 $T$ 个顺序步无法跨时间并行。

<!--en:a2601424-->
- **`minGRU`**：在序列长度扩大 32 倍的全程中几乎保持平坦。

<!--en:9779167c-->
- **`attention`**：在 $O(Td^2)$ 投影与内存流量占主导的 $T \approx 2{,}048$ 以内几乎平坦，一旦 $O(T^2 d)$ 注意力项接管便向上翘起，趋近每次翻倍耗时 $2\times$。

<!--en:76e47856-->
`minGRU` 的倍增扫描增幅不到 $50\%$；短长度下更快的 `attention` 在 $T = 4{,}096$ 附近与之交叉，到 $T = 16{,}384$ 时落后约 $2.5\times$。

<!--en:96784ed1-->
`minGRU` 的工作高效扫描始终保持平坦，在每个长度下都快于 `attention`，在 $T = 16{,}384$ 处快约 $14\times$。

<!--en:cff0613c-->
`minGRU` 仍欠缺一种结构化初始化并控制多时间尺度记忆的方法——这正是 :numref:`sec_ssm` 通过连续时间状态空间模型要解决的问题。

<!--en:30ac03ff-->
## 小结

<!--en:2cde00c0-->
将上一时刻状态 $\mathbf{h}_{t-1}$ 从循环层的门中移除，便得到仿射循环 $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$，其步骤按 $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ 满足结合律。结合扫描在训练时用 $O(\log_2 T)$ 轮并行计算求得全部 $T$ 个状态，同时在解码时保持 $O(1)$ 状态的顺序更新。将此简化应用于 GRU 即得 `MinGRU`，它在字节级 WikiText-103 上追平参数量匹配的朴素 RNN（仅落后完整 GRU 约 $0.03$ 奈特/字节），而训练至 $16{,}384$ 词元时每词元耗时几乎恒定——比顺序 GRU 快一个数量级以上，在长上下文下也比二次注意力快数倍。

<!--en:2294243a-->
## 练习

<!--en:c6872e78-->
1. **复合封闭性**。并行扫描不仅需要结合律：任意一段连续步骤的复合必须能用与单步同样多的数值描述，这样每次合并的开销才相同。
    1. 将 :eqref:`eq_scan_combine` 推广至带稠密矩阵 $\mathbf{A}_t \in \mathbb{R}^{d \times d}$ 的循环 $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$，注意保持每次乘积因子的正确顺序。统计一次合并与一次顺序步的乘加次数。在 $T = 4096$、$d = 64$ 处比较倍增扫描（约 $T \log_2 T$ 次合并）与顺序循环的总工作量。这一对比对稠密转移矩阵有何启示？
    1. 对于标量步 $h \mapsto \tanh(w_t h + c_t)$，证明当 $w_1, w_2 \neq 0$ 时两步复合不能写成任意 $w$ 与 $c$ 的 $h \mapsto \tanh(w h + c)$ 形式。扫描若要表示 $k$ 步的复合，必须存储什么？

<!--en:2ffdb390-->
1. [code] **直接路线**。对于标量衰减，展开和 :eqref:`eq_lr-unrolled-gated` 可以不用扫描，直接借助累积乘积 $P_t = a_1 a_2 \cdots a_t$ 与一次累积和求值。
    1. 证明 $h_t = P_t \sum_{s=1}^{t} b_s / P_s$。用库的 `cumprod` 与 `cumsum` 实现它，并在 32 位浮点数、衰减取 0.9 附近时与 `linear_scan` 比较。它在多大长度下失效？为何扫描在那里不会失效？
    1. :citet:`Feng.Tung.Ahmed.ea.2024` 通过对衰减与写入取对数、用累积 log-sum-exp 替代求和来修复该公式。实现这一修复。它对写入的符号有何要求？作者是如何处理的？

<!--en:98fa5295-->
1. [code] **候选非线性**。`MinGRU` 在候选状态 $\tilde{\mathbf{h}}_t$ 上保留了 $\tanh$，而 :citet:`Feng.Tung.Ahmed.ea.2024` 采用线性候选。
    1. 从 $\mathbf{h}_0 = \mathbf{0}$ 出发，将 $\mathbf{h}_t$ 的每个坐标写作候选 $\tilde{\mathbf{h}}_1, \ldots, \tilde{\mathbf{h}}_t$ 的加权和。证明这些权重非负且之和至多为 1，并推导出在有无 $\tanh$ 下对任意长度均成立的 $|\mathbf{h}_t|$ 上界。
    1. 移除 $\tanh$，用 `d2l.train_text` 训练本节语言模型两次，并将验证损失与 `MinGRU` 的两次运行对比。差异是否大于运行间波动？将观察结果与你的上界联系起来。

<!--en:8351519d-->
1. [code] **状态传递**。`linear_scan` 接受初始状态，因此长序列可分片处理。
    1. 将长度为 $T$ 的序列切分为长度 $\tau$ 的分块，从上一块的最终状态出发在每块上运行扫描，检验拼接后的状态与整条序列单次调用的结果一致。
    1. 现在在每个块边界处截断穿过传递状态的梯度。状态本身不变。第 $t$ 步损失梯度中哪些贡献消失了？训练好的模型在生成文本时仍能利用哪些依赖？将其与截断随时间反向传播（:numref:`sec_bptt`）对比。

<!--en:23b396e6-->
1. [code] **工作高效扫描**。● 递归调度比倍增调度工作量更少：将相邻两项合并使序列减半；对减半后的序列递归扫描得到所有偶数位置前缀；再用一次合并求得其余奇数位置前缀。
    1. 对 $T = 2^k$，分别统计两种调度的合并次数与合并轮数，并在 $T = 16384$ 处与循环的 $T - 1$ 步比较。
    1. 用切片实现两种调度，对照 `sequential_scan` 检验正确性，并在 :numref:`subsec_linear-recurrence-cost` 的各个长度上计时。时间之比是否跟随合并次数之比？解释为何短长度下可能不符。

<!--en:7b3a7b51-->
[讨论](https://d2l.discourse.group/t/36885)

<!--en:7ec304cd-->
线性循环与并行结合扫描<br>**仿射状态转移 · 极简 GRU（minGRU） · 结合前缀扫描 · 与注意力的复杂度对比**

<!--en:1a0384ee-->
::: {.slide title="非线性循环的 GPU 并行度瓶颈"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:b0232b52-->
- **顺序瓶颈**：在 $T = 4{,}096$ 个词元上，非线性 GRU 要启动 $4{,}096$ 步串行更新，因为第 $t$ 步在 $\tanh(\cdot)$ 内等待 $\mathbf{h}_{t-1}$。

<!--en:807e44a0-->
- **线性化突破**：从门中移除 $\mathbf{h}_{t-1}$ 使转移变为仿射（$\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$）。

<!--en:9055e57b-->
- **对数深度**：仿射转移可按结合律在 $\log_2 4{,}096 = 12$ 轮并行计算中复合。

<!--en:81c26246-->
::: {.slide title="作为指数移动和的标量线性循环"}

<!--en:1fc1aaf9-->
[线性循环基础]{.kicker}

<!--en:c805daee-->
- **冲激响应**：$s=1$ 处的单位脉冲按 $a^{t-1}$ 几何衰减，半衰期 $\tau_{1/2} = \ln 2 / \ln(1/a)$。

<!--en:37c7dca9-->
- **前向-反向对称性**：反向灵敏度 $\partial h_t / \partial x_s = a^{t-s}$ 与前向保持权重完全一致。

<!--en:da9ffc0e-->
::: {.slide title="输入相关的仿射向量循环"}

<!--en:ea2761b6-->
[时变衰减]{.kicker}

<!--en:1c2fa51f-->
- **并行预计算**：因 $\mathbf{a}_t, \mathbf{b}_t$ 仅依赖 $\mathbf{x}_t$，全部 $T$ 个门与写入可在一次批量 GEMM 中算完。

<!--en:0ad40049-->
- **选择性时钟门控**：显著词元令 $a_{t,i} \approx 0$ 写入新事实；填充词元令 $a_{t,i} \approx 1$ 无衰减冻结记忆。

<!--en:c6648962-->
::: {.slide title="从标准 GRU 导出极简 GRU（minGRU）"}

<!--en:aa03a86b-->
[minGRU 架构]{.kicker}

<!--en:3e07d0a3-->
- **去掉循环门输入**：从标准 GRU 中移除 $\mathbf{W}_{\textrm{hz}}\mathbf{h}_{t-1}$、$\mathbf{W}_{\textrm{hr}}\mathbf{h}_{t-1}$ 与 $\mathbf{W}_{\textrm{hh}}(\mathbf{r}_t \odot \mathbf{h}_{t-1})$（Feng 等，2024）。

<!--en:6d936477-->
- **紧凑且可扫描**：参数量削减 $3\times$（$6d^2 \to 2d^2$），直接契合 $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$。

<!--en:e46e2bbc-->
::: {.slide title="单层线性循环失去的——以及深度挽回的"}

<!--en:141be7ae-->
[表达力权衡]{.kicker}

<!--en:049372e0-->
- **单层盲区**：因 $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$ 看不到 $\mathbf{h}_{t-1}$，单层 `minGRU` 不知记忆槽是否已满，会在后续数字到来时覆写。

<!--en:db3a8eda-->
- **深度每层增加一轮状态条件化**：在 2 块堆叠中，第 1 层状态 $\mathbf{h}_t^{(1)}$ 汇总历史，使第 2 层的门 $\mathbf{z}_t^{(2)}$ 能锁住槽位，同时维持并行扫描训练。

<!--en:090aa603-->
::: {.slide title="仿射状态转移的结合复合"}

<!--en:a33813a5-->
[并行扫描代数]{.kicker}

<!--en:0cdb1536-->
- **复合封闭性**：复合两个仿射步 $f_2(f_1(\mathbf{h}))$ 在 $O(d)$ 逐元素计算内产出单个宽度为 $d$ 的仿射对 $(\mathbf{A}, \mathbf{B})$。

<!--en:802bff53-->
- **结合律（非交换律）**：分组顺序无关，从而解锁跨时间的并行树归约。

<!--en:62fe75bb-->
::: {.slide title="Hillis-Steele 并行倍增扫描调度"}

<!--en:20cd62bf-->
[并行前缀扫描]{.kicker}

<!--en:bfe69a5b-->
- **倍增步幅调度（Hillis 与 Steele，1986）**：在第 $r = 0, 1, \ldots, \lceil \log_2 T \rceil - 1$ 轮，每个位置 $t > 2^r$ 并行与位置 $t - 2^r$ 合并：
  $$\text{stride } s = 1 \to 2 \to 4 \to \cdots \to 2^{\lceil\log_2 T\rceil - 1}$$

<!--en:d4230553-->
- **倍增对比工作高效树**：Hillis-Steele 在 $\lceil \log_2 T \rceil$ 轮执行 $O(T \log_2 T)$ 次合并，而 Blelloch 上扫/下扫树（Blelloch，1990）在 $2\lceil \log_2 T \rceil$ 轮仅执行 $\sim 2T$ 次合并。

<!--en:5f503ad5-->
::: {.slide title="实现 associative_scan 与 linear_scan" only="pytorch"}

<!--en:48bd9be4-->
[扫描代码架构]{.kicker}

<!--en:6c06d3df-->
`associative_scan` 以倍增步幅 $s = 1, 2, 4, \ldots$ 切片 `earlier = x[:, :-s]` 与 `later = x[:, s:]`：

<!--en:4dcbf897-->
- **处理初始状态（`h0`）**：`linear_scan(a, b, h0)` 在启动前缀扫描前将非零初始状态 $\mathbf{h}_0$ 折入第一步写入（$\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$），从而支持分块状态传递。

<!--en:858f2de0-->
::: {.slide title="用 jax.lax.associative_scan 实现 linear_scan" only="jax"}

<!--en:48bd9be4-2-->
[扫描代码架构]{.kicker}

<!--en:9f7af8cc-->
`linear_scan` 将仿射 `combine` 交给 XLA 的工作高效 `jax.lax.associative_scan`：

<!--en:4dcbf897-2-->
- **处理初始状态（`h0`）**：`linear_scan(a, b, h0)` 在启动前缀扫描前将非零初始状态 $\mathbf{h}_0$ 折入第一步写入（$\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$），从而支持分块状态传递。

<!--en:cb638701-->
::: {.slide title="对照顺序步进验证并行扫描"}

<!--en:eb538359-->
[扫描实现]{.kicker}

<!--en:c7a6206d-->
`linear_scan(a, b, h0)` 将可选初始状态 $\mathbf{h}_0$ 折入第一步写入（$\mathbf{b}_1 \leftarrow \mathbf{a}_1 \odot \mathbf{h}_0 + \mathbf{b}_1$），并沿时间轴运行结合前缀扫描：

<!--en:acd7ca6f-->
即使在非 2 的幂长度（$T = 100$）上，并行扫描与顺序循环也在 `float32` 舍入误差（$\sim 10^{-7}$）内完全吻合。

<!--en:4f904f63-->
::: {.slide title="在字节级 WikiText-103 上评估 minGRU"}

<!--en:a94e4287-->
[语言建模基准]{.kicker}

<!--en:794a17d9-->
使用 4 块 `SeqLM` 基准（$128$ 字节窗口、$1{,}000$ 步 AdamW），我们对比 `GRU`（$d = 256$）、`minGRU`（$d = 256$）与参数量匹配的 `minGRU, d=302`（$3.81\text{M}$ 参数）：

<!--en:0b15c636-->
在等宽（$2.76\text{M}$ 对比 $3.81\text{M}$ 参数）下，`minGRU` 落后 `GRU` $\sim 0.05$ 奈特/字节（$1.35$ 对比 $1.30$）；匹配参数量（`minGRU, d=302`）将差距缩至 $\sim 0.03$ 奈特/字节，同时胜过注意力基线（$1.38$）。

<!--en:a0640efe-->
::: {.slide title="探查状态效用：状态清零消融"}

<!--en:96625095-->
[深入已训练模型]{.kicker}

<!--en:161af61f-->
`minGRU` 的预测质量有多少来自 $\mathbf{h}_{t-1}$ 携带的上下文，又有多少来自残差流中的当前词元特征？我们在每步强制 $\mathbf{h}_{t-1} = \mathbf{0}$ 下评估已训练模型（`StateReset`，使 $\mathbf{h}_t = \mathbf{b}_t$）：

<!--en:6f59a5a9-->
- **超过 1.1 奈特/字节来自循环记忆**：清零状态使验证损失从 **$1.35$** 恶化至 **$2.48$ 奈特/字节**——一路跌回经验字节二元基线（$2.45$ 奈特/字节）。

<!--en:5a21db35-->
::: {.slide title="训练如何改变门半衰期分布"}

<!--en:600183bc-->
[门时间尺度分析]{.kicker}

<!--en:7744a306-->
在验证批量上观察首个 `minGRU` 块的更新门 $\mathbf{z}_t \in (0, 1)^d$ 在 $1{,}000$ 步训练前后的变化：

<!--en:52dd5563-->
- **词级记忆涌现**：初始化时（$\mathbf{b}_\textrm{z} = \mathbf{0}$）仅有 $1\%$–$2\%$ 的门超过 $0.9$（半衰期 $\ge 7$ 字节）；训练后这一比例增至十倍以上，达 $\sim 18\%$。

<!--en:e22d508e-->
- **为何几乎没有门超过 $0.99$（半衰期 $69$ 字节）**：在 128 字节窗口上局部词与短语上下文主导损失，且零偏置初始化离 $0.99$–$0.999$ 区间太远——§{sec_ssm} 将直接解决这一局限。

<!--en:2eadb055-->
::: {.slide title="渐近复杂度：GRU 对比扫描对比注意力"}

<!--en:5c137d8c-->
[工作量、深度与内存]{.kicker}

<!--en:dbe2df99-->
- **顺序 `GRU`**：$\Theta(T d^2)$ FLOPs，跨 $\Theta(T)$ 串行步，生成状态 $\Theta(d)$。

<!--en:3a2801f0-->
- **并行 `minGRU` 扫描**：$\Theta(T d^2)$ 投影 FLOPs，深度 $\Theta(\log_2 T)$，同时保持 $\Theta(d)$ 推理状态。

<!--en:3e5f4fff-->
- **因果注意力交叉点**：一旦 $\mathbf{T > 4d}$，两两注意力分数（$2T^2 d$）便超过投影（$8Td^2$）。

<!--en:587b593e-->
::: {.slide title="跨序列长度直至 16,384 的挂钟缩放"}

<!--en:0240f3fd-->
[硬件基准]{.kicker}

<!--en:22e1273b-->
在 `float16`、宽度 $d = 256$ 下保持每批总词元数恒定为 $B \times T = 65{,}536$，随着 $T$ 从 $512$ 扫至 $16{,}384$ 的前向 + 反向运行时间（ms）：

<!--en:65e987c8-->
::: {.slide title="倍增扫描内存流量对比二次注意力" only="pytorch"}

<!--en:430cb597-->
[PyTorch 缩放分析]{.kicker}

<!--en:01a6b062-->
在每批总词元固定为 $B \times T = 65{,}536$ 时，理想线性时间层的曲线应完全水平：

<!--en:437c2a0c-->
- **顺序 `GRU`（$O(T)$ 深度）**：每个长度下都最慢，从 $T = 512$ 到 $16{,}384$ 增长 $>15\times$，因为 $T$ 翻倍既使串行核步数翻倍，又将批量并行度 $B$ 减半。

<!--en:b207bae8-->
- **编译 `minGRU`（倍增扫描）**：执行 $\lceil \log_2 T \rceil$ 趟内存遍历（从 $T = 512$ 的 $9$ 轮到 $T = 16{,}384$ 的 $14$ 轮），序列长度扩大 $32\times$ 仅增时不到 $50\%$。

<!--en:8820fb37-->
- **因果 `attention`（$O(T^2 d)$ 工作量）**：$T = 2{,}048$ 以内投影与固定开销占主导而保持平坦，在 $T = 4{,}096$ 附近与倍增扫描交叉，随后趋向每次翻倍增时 $2\times$——在 **$T = 16{,}384$ 处落后 `minGRU` $2.5\times$**。

<!--en:aa6883e8-->
::: {.slide title="工作高效 XLA 扫描对比融合 cuDNN 注意力" only="jax"}

<!--en:bb24bb81-->
[JAX 缩放分析]{.kicker}

<!--en:01a6b062-2-->
在每批总词元固定为 $B \times T = 65{,}536$ 时，理想线性时间层的曲线应完全水平：

<!--en:054a52bf-->
- **顺序 `GRU`（$O(T)$ 深度）**：每个长度下都最慢，从 $T = 512$ 到 $16{,}384$ 增长 $>15\times$，因为 $T$ 翻倍使顺序扫描步数翻倍且批量大小 $B$ 减半。

<!--en:4fa8a54c-->
- **工作高效 `minGRU`（`jax.lax.associative_scan`）**：无论 $T$ 多大均只执行 $\sim 2T$ 次逐元素合并，在**序列长度扩大 $32\times$ 的全程保持完全平坦（$\sim 1.2\text{ ms}$）**，每个长度都胜过注意力。

<!--en:facb1f20-->
- **cuDNN `FusedAttention`（$O(T^2 d)$ 工作量）**：$T = 2{,}048$ 以内平坦，一旦二次两两混合占主导便向上弯折趋近每翻倍 $2\times$——在 **$T = 16{,}384$ 处落后 `minGRU` 约 $14\times$**。

<!--en:54e3744e-->
::: {.slide title="概念检验：扫描深度、封闭性与交叉点"}

<!--en:929b7671-->
[检验理解]{.kicker}

<!--en:bac06233-->
回答以下三道关于线性循环与并行扫描的问题：

<!--en:403d9a05-->
1. 对长度为 $T = 16{,}384$ 的序列，Hillis-Steele 倍增扫描相比顺序循环需要多少轮并行计算？二元合并 $(0.5, 1) \bullet (0.5, 2)$ 的结果是什么？

<!--en:dfa67805-->
2. 尽管矩阵乘法满足结合律，为何带稠密矩阵转移 $\mathbf{h}_t = \mathbf{A}_t \mathbf{h}_{t-1} + \mathbf{b}_t$（$\mathbf{A}_t \in \mathbb{R}^{d \times d}$）在 $d = 256$ 时扫描开销会高得令人望而却步？

<!--en:5918dffe-->
3. 在我们的恒定词元基准（$B \times T = 65{,}536$，$d = 256$）中，尽管总浮点运算量 $B T d^2$ 恒定，为何 `GRU` 的运行时间每次 $T$ 翻倍都会翻倍？

<!--en:557b98b6-->
**解答**：

<!--en:efc0d2c6-->
1. $\log_2 16{,}384 = \mathbf{14\text{ rounds}}$（对比 $16{,}383$ 个顺序步）；$(0.5, 1) \bullet (0.5, 2) = (0.5 \times 0.5,\; 0.5 \times 1 + 2) = \mathbf{(0.25, 2.5)}$。

<!--en:42982fcb-->
2. 复合两个稠密转移需要矩阵-矩阵乘法 $\mathbf{A}_2 \mathbf{A}_1$，耗费 $O(d^3)$ FLOPs 而非 $O(d)$ 次逐元素乘法（每次合并工作量多出 $d^2 = 65{,}536\times$）。

<!--en:86ea1fb2-->
3. `GRU` 的每一步都要等待 $\mathbf{h}_{t-1}$ 并付出固定的核/同步延迟，因此 $T$ 翻倍会使顺序关键路径延迟直接翻倍。

<!--en:a87e6336-->
::: {.slide title="小结：线性循环与结合扫描"}

<!--en:c5a222f8-->
[核心要点]{.kicker}

<!--en:635ac7f1-->
| 机制 / 模型 | 数学定义 | 核心缩放与建模性质 |

<!--en:6918e6c9-->
| **仿射向量循环** | $\mathbf{h}_t = \mathbf{a}_t \odot \mathbf{h}_{t-1} + \mathbf{b}_t$ | 展开为 $\sum_{s \le t} (\prod_{r=s+1}^t \mathbf{a}_r) \odot \mathbf{b}_s$；前向与梯度按同速率衰减 |

<!--en:4c1e8020-->
| **极简 GRU（`MinGRU`）** | $\mathbf{z}_t = \sigma(\mathbf{W}_\textrm{z}\mathbf{x}_t + \mathbf{b}_\textrm{z})$，$\mathbf{b}_t = (1-\mathbf{z}_t)\odot\tilde{\mathbf{h}}_t$ | 从门中去掉 $\mathbf{h}_{t-1}$（$2d^2$ 参数）；等规模下落后 GRU $0.03$ 奈特/字节 |

<!--en:36fa3d1f-->
| **结合合并（$\bullet$）** | $(\mathbf{a}_1, \mathbf{b}_1) \bullet (\mathbf{a}_2, \mathbf{b}_2) = (\mathbf{a}_1 \odot \mathbf{a}_2, \mathbf{a}_2 \odot \mathbf{b}_1 + \mathbf{b}_2)$ | 以 $O(d)$ 工作量将任意一段步骤压缩为宽度 $d$ 的单个对 |

<!--en:031dfb5f-->
| **倍增对比树扫描** | $\lceil \log_2 T \rceil$ 对比 $2\lceil \log_2 T \rceil$ 轮并行计算 | $O(T \log T)$ 对比 $O(T)$ 次合并；直至 $T = 16{,}384$ 挂钟时间平坦 |

<!--en:d24f1f6b-->
| **注意力交叉点** | $8Td^2$ 投影对比 $2T^2 d$ 注意力分数 | $T \gtrsim 4d$ 后二次注意力开销占主导，每词元耗时随 $T$ 线性增长 |
