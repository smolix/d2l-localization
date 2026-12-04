<!--en:21ed8922-->
# 注意力的代价

<!--en:16f930dc-->
长上下文语言模型单次前向传播就要处理数万乃至数十万词元。由于稠密自注意力为每对位置计算得分，其运算量与朴素显存占用均随序列长度 $n$ 二次方增长。在 $n = 8{,}192$ 处，单个头就要评估 $6.7 \times 10^7$ 个查询–键对（float32 下占 256 MiB）。

<!--en:c0082157-->
多年间，人们普遍以为 $O(n^2)$ 显存是精确注意力无法回避的代价。随后 :citet:`Rabe.Staats.2021` 基于 :citet:`Milakov.Gimelshein.2018` 的*在线 softmax* 算法证明，精确注意力从不需要物化 $n \times n$ 得分矩阵；而 *FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` 将分块在线 softmax 变为 IO 感知 GPU 核函数，既快于朴素注意力，又只占线性显存。

<!--en:48391ea4-->
本节统计稠密注意力的浮点运算与显存，在 GPU 上做基准测试，推导分块在线 softmax，并将分块实现及融合 FlashAttention 核函数与朴素矩阵物化对比。

<!--en:7029e66f-->
## 二次方时间与显存

<!--en:6450278a-->
### 统计浮点运算

<!--en:dfc24cb3-->
对于宽度 $d$、含 $H$ 个宽度为 $d_h = d/H$ 的头、处理 $n$ 个词元的多头自注意力层，结合多头复杂度计数（:numref:`sec_multihead-attention`）与逐行 softmax 可得

<!--en:9cb0e42f-->
一旦 $n > 2d$，二次方项 $4n^2 d$（跨 $H$ 头为 $\mathbf{Q}\mathbf{K}^\top$ 的 $2n^2 d_h$ 与 $\mathbf{A}\mathbf{V}$ 的 $2n^2 d_h$）就会超过线性的 $8nd^2$ 投影项。在 GPT-2 small（$d = 768$，$n = 1{,}024$）上，投影仍占主导；而对 $d = 4{,}096$、$n = 131{,}072$ 的模型，$n / (2d) = 16$，打分与混合的浮点运算是注意力投影的 $16\times$（即使计入 :numref:`chap_transformers` 的前馈网络，使整块交叉点移至 $n \approx 6d$，也仍是整个 Transformer 块的约 $5\times$）。

<!--en:48a706c9-->
### 统计显存

<!--en:edae7f4e-->
在长上下文下，显存往往先于算力成为瓶颈。朴素实现会同时物化 $n \times n$ 得分矩阵与 $n \times n$ softmax 权重矩阵，在 float32 下每头每序列耗费 $8n^2$ 字节（对比投影的 $O(nd)$）。对宽度 $d_h = 64$ 的单头，在 $n = 8{,}192$ 处 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 合计仅占 6 MiB，而两个 $n \times n$ 缓冲区高达 512 MiB；在 $n = 131{,}072$ 处，单个 float32 注意力矩阵就需要 64 GiB。训练期间，在 $n = 8{,}192$ 下保存 GPT-2 small 全部 12 层 12 头的注意力权重，每条序列将耗费 $144 \times 256\textrm{ MiB} = 36\textrm{ GiB}$。

<!--en:d44239df-->
我们用 `d2l.peak_memory`（:numref:`sec_use_gpu`）在单个 float32 头（$d_h = 64$）上验证 $8n^2$ 字节的临时显存占用：

<!--en:2eb22e82-->
跨序列长度 $n \in \{2048, 4096, 8192, 16384\}$ 评估 `d2l.peak_memory(attention, Q, Q, Q)`，证实 $n$ 每翻一倍，临时显存分配就变为四倍，与 $8n^2$ 字节精确吻合：

<!--en:5a6686fd-->
### 测量耗时

<!--en:ade9406e-->
用 `d2l.Benchmark`（:numref:`sec_use_gpu`）对同一前向传播计时，证实一旦 $n$ 足以摊薄核函数启动延迟（$n \ge 8{,}192$），运行时间呈二次方增长：

<!--en:046ed865-->
## 无需矩阵的精确注意力

<!--en:58795325-->
### 分块在线 Softmax

<!--en:9e4ecd91-->
乍看之下，softmax 分母 $\sum_{j'} \exp(a_{j'})$ 与数值稳定的行最大值 $\max_{j'} a_{j'}$（:numref:`subsec_softmax-implementation-revisited`）似乎要求在加权任何值之前先拿到全部 $n$ 个得分。*在线 softmax* :cite:`Milakov.Gimelshein.2018` 通过以大小 $c$ 分块处理键，并为每个查询维护三个运行统计量，规避了这一两遍扫描需求：运行最大得分 $m$、运行分母和 $s = \sum_j e^{a_j - m}$，以及未规范化输出累加器 $\mathbf{o} = \sum_j e^{a_j - m} \mathbf{v}_j$。

<!--en:020f3bc1-->
当新一块得分 $\{a_j\}$ 与值 $\{\mathbf{v}_j\}$ 到达时，将运行最大值更新为 $m' = \max(m, \max_j a_j)$，只需将此前累加的 $s$ 与 $\mathbf{o}$ 按 $e^{m - m'}$ 重缩放：

<!--en:fad3f39b-->
例如，若第 1 块得分为 $(1, 3)$，则 $m = 3$、$s = e^{-2} + e^0 \approx 1.135$。若第 2 块得分为 $(5, 2)$，新最大值为 $m' = 5$，因此将第 1 块的和乘以 $e^{3 - 5} = e^{-2}$ 并加上 $e^{5 - 5} + e^{2 - 5}$，得 $s' = e^{-4} + e^{-2} + e^0 + e^{-3} \approx 1.203$——与预先知晓全局最大值 $5$ 算出的标准 softmax 分母分毫不差。处理完最后一块后，$\mathbf{o} / s$ 在浮点舍入误差内等于 $\mathrm{softmax}(\mathbf{a})\mathbf{V}$，而内存中每次仅需保留一条 $n \times c$ 得分条带（:numref:`fig_online-softmax`，:cite:`Rabe.Staats.2021`）。

<!--en:0bf51322-->
![在线 softmax 一次处理得分矩阵的一个键块。得分中仅当前 $n \times c$ 条带驻留内存，旁侧保存所有查询的运行最大值、分母和与输出 $\mathbf{m}, \mathbf{s}, \mathbf{O}$；完整的 $n \times n$ 矩阵从未存储。](../img/mdl-attention-online-softmax.svg)

<!--en:c31639d0-->
### 分块实现

<!--en:9d2dadf5-->
我们将全矩阵 `causal_attention` 与 `chunked_attention` 对比，后者利用 :eqref:`eq_online-softmax` 逐步遍历宽度为 `chunk_size=512` 的键值块（用 `finfo(dtype).min` 初始化 $m$ 并掩码未来位置，避免整块被因果掩码时出现 $-\infty - (-\infty) = \mathrm{NaN}$；见练习 :exref:`ex_attention-at-scale-running-maximum`d）。

<!--en:06220664-->
`chunked_attention` 在 float32 精度（$\sim 10^{-6}$）内与 `causal_attention` 一致，同时将峰值显存从 $O(n^2)$ 降至 $O(nc)$：

<!--en:2275195b-->
跨 $n \in \{2048, 4096, 8192, 16384\}$ 对比 `d2l.peak_memory`，证实 `chunked_attention` 用线性 $O(nc)$ 缩放取代了 `causal_attention` 的二次方 $O(n^2)$ 显存曲线：

<!--en:764ff8bd-->
### 显存流量与融合核函数

<!--en:d72194f6-->
GPU 计算单元执行矩阵运算的速度比片外设备显存传输数据快出几个数量级（例如 RTX 4090 上 float16 算力 $\sim 165$ TFLOP/s，显存带宽仅 $\sim 1$ TB/s；见 :numref:`chap_performance`）。数据中心加速卡以高带宽显存（HBM）构建设备显存，RTX 4090 则采用 GDDR6X；我们沿用 FlashAttention 论文的惯例，统称二者为 HBM。朴素注意力受*显存带宽制约*：它把 $n \times n$ 得分矩阵写入 HBM，再读回做 softmax，将 $n \times n$ 权重写回 HBM，再读出乘以 $\mathbf{V}$——以极低算术强度在 HBM 上搬运了 $4n^2$ 个浮点数（练习 :exref:`ex_attention-at-scale-arithmetic-intensity` 与 :exref:`ex_attention-at-scale-tiled-traffic`）。由于像 `chunked_attention` 这样的 Python 循环依然逐个启动 GPU 核函数、把每条 $n \times c$ 条带读写到 HBM，它只降低了峰值显存分配，却未减少总 HBM 流量。

<!--en:ed6b492c-->
*FlashAttention* :cite:`Dao.Fu.Ermon.ea.2022` 同时对查询与键分片，使每个得分块及其运行统计量 $(m, s, \mathbf{o})$ 在整个循环中完全驻留在高速片上 SRAM 中，从不触碰 HBM。针对反向传播，前向传播不再保存 $n \times n$ 注意力权重，仅对每个查询存储标量对数规范化因子 $\ell = m + \log s$（$O(n)$ 显存），反向传播时再在片上重算得分瓦片。

<!--en:2713da21-->
我们在 float16、$B = 2$ 条序列、$H = 8$ 个头、$d_h = 64$、$n = 8{,}192$ 上，将框架提供的融合 FlashAttention 核函数与 `causal_attention` 对比。同时纳入无掩码融合运行，以把消除 $O(n^2)$ HBM 流量的加速与跳过上三角因果瓦片带来的 $\sim 1.5\times$ 加速区分开来：

<!--en:65dda751-->
融合核函数为 `F.scaled_dot_product_attention`。

<!--en:2eb60036-->
融合核函数为指定 `implementation='cudnn'` 的 `jax.nn.dot_product_attention`。

<!--en:68692f2e-->
融合核函数将临时显存从 $\sim 4$ GiB（$16 \cdot 4n^2$ 字节）压低至 16 MiB 输出张量的小倍数，并贴近 GPU 峰值矩阵吞吐率提速数倍。然而，即便使用融合核函数，精确注意力仍需执行 $\Theta(n^2 d)$ 次算术运算；要实现线性时间复杂度，必须改变注意力机制本身（:numref:`sec_windowed-linear-attention`）。

<!--en:30ac03ff-->
## 小结

<!--en:4277568f-->
稠密自注意力每层需要 $8nd^2 + 4n^2d$ 次浮点运算，因此一旦 $n > 2d$，二次方的打分与混合工作量就会超过线性投影。更糟的是，物化 $n \times n$ 得分与权重矩阵在 float32 下每头分配 $8n^2$ 字节，使朴素注意力在现代 GPU 上受制于显存带宽。在线 softmax 通过分块处理键并维护运行最大值 $m$、规范化因子 $s$ 与值累加器 $\mathbf{o}$（每当 $m$ 增大时将部分和按 $e^{m - m'}$ 重缩放），在不引入任何近似的前提下消除了两个 $n \times n$ 缓冲区。FlashAttention 在高速片上 SRAM 中融合这一分块递推，将片外显存降至 $O(n)$ 并实现数倍挂钟加速，同时保持精确注意力及其 $\Theta(n^2 d)$ 算术计数。

<!--en:2294243a-->
## 练习

<!--en:bb716442-->
1. **手算在线 softmax**。单个查询在两块各含两个键的输入上计算注意力。第一块得分为 $(0, 2)$，第二块得分为 $(1, 3)$；第一块值为 $1, 2$，第二块值为 $3, 4$。
    1. 从 $m = -\infty$、$s = 0$、$o = 0$ 出发，逐块套用 :eqref:`eq_online-softmax`。记录每块后的 $m$、$s$ 与 $o$，并相除得到输出。
    1. 直接计算四个 softmax 权重，检验它们给出相同的输出。
    1. 最后一块结束后，构造 $\ell = m + \log s$，仅凭各自得分按 $e^{a_j - \ell}$ 重新计算四个权重。检验它们与上一问的权重一致且和为一，并解释为何融合核函数的反向传播只需保存 $\ell$ 而非 $m$ 与 $s$。

<!--en:c6f562c4-->
1. [code] **运行最大值**。从 `chunked_attention` 中移除运行最大值，使状态直接累加原始的 $e^{a_j}$ 之和。将 $\mathbf{Q}$、$\mathbf{K}$、$\mathbf{V}$ 以及状态 $s$、$\mathbf{O}$ 设为 float16，在放大 $10$ 倍的查询上运行。
    1. 运行之前，计算使 $e^x$ 在 float16 下保持有限的最大指数 $x$，并估计当宽度为 $64$ 的查询与键元素独立服从标准正态分布时，缩放得分超过该阈值的比例。
    1. 运行修改后的函数，报告第一个无穷或未定义值出现在哪一步运算。
    1. 解释为何携带 $m$ 能将每个指数上界限制为零。小于最小正 float16 数的项 $e^{a_j - m'}$ 会舍入为零。对一行 $n$ 个键，相对最大得分那一项，给出所有此类项对 $s$ 总贡献的上界。
    1. `chunked_attention` 用该数据类型的最小有限负值初始化 $m$ 并掩码得分。取 $n = 2c$（每块 $c$ 个键），令循环逆序访问两个键块，使第一块中的查询在先访问的键块上所有得分全被掩码。追踪该查询在两轮迭代中的 $m$、$s$ 与 $\mathbf{O}$，并证明最终输出依然精确。
   :exlabel:`ex_attention-at-scale-running-maximum`

<!--en:e5f155a7-->
1. **合并部分状态**。固定一个具有得分 $a_j$ 与值 $\mathbf{v}_j$ 的查询。对键集合 $B$，称仅在 $B$ 上运行 :eqref:`eq_online-softmax` 产生的三元组 $(m_B, s_B, \mathbf{o}_B)$ 为 $B$ 的部分状态，从而 $\mathbf{o}_B / s_B$ 为限制在 $B$ 上的注意力输出。
    1. 由两个不相交集合 $B$ 与 $B'$ 的部分状态推导 $B \cup B'$ 的部分状态，并证明 :eqref:`eq_online-softmax` 正是 $B'$ 为单个块时的特例。
    1. 证明该合并操作满足结合律与交换律。由此推出，键块可以按任意顺序处理，或并行处理后在深度 $\lceil \log_2 (n/c) \rceil$（块大小 $c$）的树上归约，并解释这在生成期间单个查询关注长缓存时为何重要。
    1. 用单个数 $\ell_B = m_B + \log s_B$ 替代 $(m_B, s_B)$，用 $(\ell_B, \bar{\mathbf{o}}_B)$（其中 $\bar{\mathbf{o}}_B = \mathbf{o}_B / s_B$）替代三元组。用这两者表示合并后的 $\ell$ 与 $\bar{\mathbf{o}}$，并证明 $\bar{\mathbf{o}}$ 是 $\bar{\mathbf{o}}_B$ 与 $\bar{\mathbf{o}}_{B'}$ 的凸组合，其权重仅依赖 $\ell_B$ 与 $\ell_{B'}$。

<!--en:98279925-->
1. **注意力的算术强度**。考虑单个头，含 $n$ 个宽度为 $d_h$ 的查询与键，以及宽度为 $d_v$ 的值。两次矩阵乘法 $\mathbf{Q}\mathbf{K}^\top$ 与权重乘以 $\mathbf{V}$ 分别耗费 $2n^2 d_h$ 与 $2n^2 d_v$ 次浮点运算，softmax 每个得分耗费若干次运算。
    1. 设得分矩阵写入主存一次、被 softmax 读一次，其输出写入主存一次、再被值乘法读一次，全程单精度。统计这四遍搬运以及读取 $\mathbf{Q}$、$\mathbf{K}$、$\mathbf{V}$ 和写出输出共移动的字节数。
    1. 忽略 softmax 算术运算，写出运算量与字节数之比，并在固定 $d_h$ 与 $d_v$ 下令 $n \to \infty$。证明该极限为 $(d_h + d_v)/8$，并说明 softmax 算术如何改变它。
    1. 对 16 位格式的输入与得分重求该极限。从 :numref:`tab_gpu_specs` 查取 H100 或 B200 的 16 位吞吐率与显存带宽，计算每字节运算比，并判断 $d_h = d_v = 64$ 的注意力在其上受算力限制还是受显存流量限制。
   :exlabel:`ex_attention-at-scale-arithmetic-intensity`

<!--en:54636535-->
1. **分片调度的流量**。● 由练习 :exref:`ex_attention-at-scale-arithmetic-intensity`a，除关于 $n$ 线性的项外，朴素层还在主存间搬运 $4n^2$ 个浮点数（得分矩阵与权重矩阵各写一次、读一次）。忽略所有关于 $n$ 线性的流量。
    1. 设 `chunked_attention` 逐个执行操作，每次从主存读入输入并将输出写回主存。以 $n$、$c$ 与 $d_h$ 的函数形式统计：得分条带搬运的浮点数、$\mathbf{Q}$ 与累加器 $\mathbf{O}$ 搬运的浮点数，以及启动的操作次数。相对朴素层，分块减少了其中哪些量？
    1. 融合核函数改为在容量为 $M$ 个浮点数的高速内存中保存一块 $b$ 个查询的瓦片、其输出累加器，以及 $b$ 个键与 $b$ 个值各一块瓦片（满足 $4bd_h \leq M$）；瓦片得分与运行 $m$、$s$ 也留在高速内存中。它每个查询瓦片只加载一次，流式扫过所有键与值瓦片，每个输出瓦片只写出一次。证明除线性项外其流量为 $2n^2 d_h / b$ 个浮点数，取最大允许瓦片即得 $\Theta(n^2 d_h^2 / M)$——正是 :citet:`Dao.Fu.Ermon.ea.2022` 为 FlashAttention 证明的界。
    1. 在 $M = 2^{16}$ 下，对 $d_h \in \{64, 128, 256\}$ 计算融合流量与朴素流量之比，并说明头宽度如何限制分片带来的收益。
   :exlabel:`ex_attention-at-scale-tiled-traffic`

<!--en:57c95bb8-->
[讨论](https://d2l.discourse.group/t/36772)

<!--en:68620334-->
大规模注意力：显存带宽、在线 Softmax 与 FlashAttention<br>**二次方浮点运算与显存缩放 · 算术强度 · 分块在线 softmax · SRAM 分片 · FlashAttention**

<!--en:c754923b-->
::: {.slide title="为何长上下文注意力会撞上显存墙"}

<!--en:e02fdbdc-->
[动机]{.kicker}

<!--en:bcbffd69-->
- **二次方临时显存（FP32 下每头 $8n^2$ 字节）**：物化 $n \times n$ 得分与 softmax 权重矩阵在 $n = 1{,}024$ 时耗 $8\text{ MiB}$，在 $n = 8{,}192$ 时耗 $512\text{ MiB}$，在 $n = 131{,}072$ 时高达**每头 $128\text{ GiB}$**。

<!--en:c300a3a8-->
- **训练倍增效应**：在 $n = 8{,}192$ 下保存 GPT-2 small 全部 $144$ 个头的权重，每条序列需 $36\text{ GiB}$。

<!--en:f28faad3-->
- **突破**：在线 softmax（Milakov 与 Gimelshein，2018；Rabe 与 Staats，2021）与 **FlashAttention**（Dao 等，2022）以 **$O(n)$ 显存**计算*精确*注意力。

<!--en:b965d9fe-->
::: {.slide title="统计浮点运算：得分何时超过投影"}

<!--en:a6091560-->
[算术缩放]{.kicker}

<!--en:2c16ea03-->
- **单层浮点运算分解**：
  $$\textrm{FLOPs} = 8 n d^2 + 4 n^2 d + O(H n^2)$$

<!--en:117c16eb-->
- **交叉比值**：二次方打分与混合（$4n^2d$）除以线性投影（$8nd^2$）等于 $n / (2d)$。

<!--en:d13ad3d5-->
- **短上下文对比长上下文**：在 $d = 768, n = 1{,}024$ 处投影占主导（$n/2d = 0.67$）；在 $d = 4{,}096, n = 131{,}072$ 处，注意力打分与混合的浮点运算是全部投影总和的 **$16\times$**。

<!--en:09b52f6b-->
::: {.slide title="统计显存：8n² 字节临时占用"}

<!--en:4c20aac5-->
[显存分配]{.kicker}

<!--en:743f1884-->
为何朴素注意力在 `float32` 下每头分配 $8n^2$ 字节临时显存？

<!--en:ae373635-->
- **两次 $n \times n$ 物化**：`scores = Q @ K.T / sqrt(d_h)` 分配 $4n^2$ 字节，`softmax(scores)` 在乘以 `V` 之前又为权重分配第二个 $4n^2$ 字节缓冲区。

<!--en:14e5ccac-->
- **输入相比微不足道**：在 $n = 8{,}192, d_h = 64$ 处，输入张量 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 仅占 $3 \times 8{,}192 \times 64 \times 4\text{ B} = 6\text{ MiB}$，而两个 $n \times n$ 缓冲区高达 **$512\text{ MiB}$**（大 $85\times$）。

<!--en:fc378388-->
::: {.slide title="在 GPU 上测量二次方显存与耗时"}

<!--en:05c5a477-->
[实证基准]{.kicker}

<!--en:25e85e8e-->
在单个 `float32` 头（$d_h = 64$）上测量峰值临时显存（`d2l.peak_memory`）与挂钟时间（`d2l.Benchmark`），证实精确的 $8n^2$ 字节占用，且在 $n \ge 8{,}192$ 后 $n$ 每翻倍耗时跃升 $4\times$：

<!--en:8f6533fb-->
::: {.slide title="为何朴素 Softmax 看似需要两遍扫描"}

<!--en:04fd6f49-->
[两遍扫描瓶颈]{.kicker}

<!--en:28225dbf-->
- **需要两个全局统计量**：标准稳定 softmax 在加权任何值 $\mathbf{v}_j$ 前，需要先求全局行最大值 $m = \max_j a_j$ 与分母 $s = \sum_j \exp(a_j - m)$。

<!--en:6042461a-->
- **为何必须保留 $m$**？不减去 $m$ 时，$\exp(a_j)$ 在 $a_j \approx 11.09$ 以上即令 `float16` 上溢，在 $a_j \approx 88.7$ 以上令 `float32` 上溢。

<!--en:51bfce1e-->
- **在线洞见**：分块处理键，每当新块出现更大的最大值 $m' > m$ 时，*重缩放*运行累加和。

<!--en:61aea113-->
::: {.slide title="推导分块在线 Softmax"}

<!--en:3fefa837-->
[在线 Softmax 递推]{.kicker}

<!--en:1080ebdb-->
- **每查询三个运行统计量**：运行最大值 $m$、未规范化和 $s = \sum_j e^{a_j - m}$ 以及未规范化输出 $\mathbf{o} = \sum_j e^{a_j - m}\mathbf{v}_j$。

<!--en:fd64fed4-->
- **块更新规则**：
  $$m' = \max\!\big(m, \max_j a_j\big), \quad s' = s\,e^{m - m'} + \sum_j e^{a_j - m'}$$
  $$\mathbf{o}' = \mathbf{o}\,e^{m - m'} + \sum_j e^{a_j - m'}\mathbf{v}_j$$

<!--en:3c47feb3-->
- **精确输出**：所有块处理完毕后，$\mathbf{o} / s = \mathrm{softmax}(\mathbf{a})\mathbf{V}$。

<!--en:93cef56d-->
::: {.slide title="实例演示：跨两块的在线 Softmax"}

<!--en:2d3436d4-->
[分步数值追踪]{.kicker}

<!--en:01f5d34b-->
- **第 1 块（得分 $1, 3$）**：置 $m_1 = 3$，$s_1 = e^{-2} + e^0 \approx 1.1353$。

<!--en:e9ce6919-->
- **第 2 块（得分 $5, 2$）**：更新最大值为 $m_2 = \max(3, 5) = 5$，将 $s_1$ 乘以 $e^{3-5} = e^{-2}$，再加上 $e^0 + e^{-3}$ 得 $s_2 \approx 1.2034$。

<!--en:cc2c9131-->
- **结合律与交换律**：先处理第 2 块再处理第 1 块会保持 $m = 5$（$e^{m-m'} = 1$），得到完全相同的和 $1.2034$。

<!--en:2e6d6ac2-->
::: {.slide title="可视化条带在线 Softmax 显存"}

<!--en:3e8c1625-->
[线性工作显存]{.kicker}

<!--en:484eb9dd-->
- **每次一条带**：不再物化 $n \times n$ 得分矩阵，仅保留当前 $c$ 个键对应的单个 $n \times c$ 得分条带。

<!--en:928ee460-->
- **运行查询状态**：旁侧存储 $\mathbf{m} \in \mathbb{R}^{n \times 1}$、$\mathbf{s} \in \mathbb{R}^{n \times 1}$ 与 $\mathbf{O} \in \mathbb{R}^{n \times d_v}$（共 $O(n d_v)$ 个浮点数）。

<!--en:3b03e140-->
- **显存削减**：峰值得分显存从 $O(n^2)$ 降至 $O(nc)$，对固定块大小 $c$ 呈**关于 $n$ 的线性增长**。

<!--en:aa244c06-->
![在线 softmax 沿键块扫描 n × c 条带并同步更新 m、s 与 O。](../img/mdl-attention-online-softmax.svg){.nostretch width=100%}

<!--en:4bd9c37f-->
::: {.slide title="实现分块因果注意力"}

<!--en:a4fbb6b9-->
[代码实现]{.kicker}

<!--en:4a8689ba-->
参考实现 `causal_attention` 物化完整的 $n \times n$ 得分矩阵，是所有更快核函数必须对齐的基线：

<!--en:0fd25624-->
::: {.slide title="实现分块因果注意力（续）"}

<!--en:a4fbb6b9-2-->
[代码实现]{.kicker}

<!--en:f976b9ab-->
用 `finfo(dtype).min` 而非 $-\infty$ 做掩码，确保全掩码块不产生 $-\infty - (-\infty) = \mathrm{NaN}$：

<!--en:aead7d3a-->
::: {.slide title="验证精确性与线性显存增长"}

<!--en:478ce0c3-->
[分块对比全矩阵基准]{.kicker}

<!--en:261bbdbb-->
- **精确至机器精度**：在 $n = 2{,}048, d_h = 64$ 处，`chunked_attention` 与 `causal_attention` 误差在 $\sim 10^{-7}$ 以内（`float32` 舍入）：

<!--en:78fb2402-->
- **二次方 $\to$ 线性显存**：在 $n = 16{,}384$ 处，全矩阵注意力耗费 $2{,}048\text{--}2{,}308\text{ MiB}$（$>2\text{ GiB}$），而 `chunked_attention`（$c = 512$）仅用 $\approx 36\text{--}132\text{ MiB}$（省 $>17\times$）。

<!--en:dd7ffd54-->
::: {.slide title="硬件瓶颈：GPU HBM 对比片上 SRAM"}

<!--en:8b98d8a8-->
[GPU 显存层次]{.kicker}

<!--en:f8d7fed5-->
- **Tensor Core 对比 HBM**：GPU 的 16 位矩阵算力达 $\sim 165$–$1{,}000\text{ TFLOP/s}$，而片外设备显存带宽仅 $\sim 1.0\text{ TB/s}$（GDDR6X，RTX 4090）至 $3.35\text{ TB/s}$（HBM，H100）：RTX 4090 上每搬运一字节对应 $\sim 164$ 次浮点运算。以下统称二者为 HBM。

<!--en:c858d87b-->
- **片上 SRAM（数十 $\text{TB/s}$）**：寄存器与 L1/共享内存比设备显存快一个数量级，但总容量仅 $\sim 0.1\text{ GB}$。

<!--en:f69776af-->
- **Python 分块为何仍慢**：逐个启动独立核函数仍会把每条 $n \times c$ 条带反复读写到慢速 HBM。

<!--en:2cffb5e2-->
::: {.slide title="朴素注意力的算术强度"}

<!--en:7a3f7d8a-->
[屋顶线分析]{.kicker}

<!--en:2ed823a4-->
- **对 $n^2$ 浮点数的四次 HBM 读写**：朴素注意力向 HBM 写 $\mathbf{S}$、读 $\mathbf{S}$ 做 softmax、向 HBM 写 $\mathbf{A}$、再读 $\mathbf{A}$ 乘以 $\mathbf{V}$。

<!--en:4b5e2b29-->
- **低算术强度**：
  $$\textrm{Intensity} \;\xrightarrow{n \to \infty}\; \frac{d_h + d_v}{4}\;\textrm{FLOPs/byte (fp16)}$$

<!--en:89f5080f-->
- **显存受限区间**：在 FP16 下 $d_h = d_v = 64$ 的算术强度仅 $32\text{ FLOPs/byte}$——远低于 RTX 4090 $\sim 164\text{ FLOPs/byte}$ 的脊点。

<!--en:35fa42c4-->
::: {.slide title="FlashAttention：在 SRAM 中分片查询与键"}

<!--en:fbf0f657-->
[IO 感知核函数融合]{.kicker}

<!--en:fb37b88c-->
- **零 HBM 得分流量**：FlashAttention 将一块查询瓦片 $\mathbf{Q}_i$ 与 $(m_i, s_i, \mathbf{O}_i)$ 载入片上 SRAM，从 HBM 流式读入 $(\mathbf{K}_j, \mathbf{V}_j)$ 瓦片，最后仅将 $\mathbf{O}_i / s_i$ 写回 HBM 一次。

<!--en:60b5f14f-->
- **HBM 流量上界**：选取最大瓦片尺寸 $b \propto M / d_h$ 将二次方 HBM 流量从 $4n^2$ 降至 $\Theta(n^2 d_h^2 / M)$ 个浮点数。

<!--en:38412659-->
- **$O(n)$ 反向重计算**：仅保存 $\ell_i = m_i + \log s_i$（每查询 $1$ 个浮点数），反向传播时在片上重算 $\alpha_{ij} = \exp(a_{ij} - \ell_i)$。

<!--en:e59d5454-->
::: {.slide title="基准测试：融合 FlashAttention 对比朴素注意力" except="jax"}

<!--en:9e2a9d20-->
[代码与挂钟加速]{.kicker}

<!--en:4bd9411a-->
我们在 `float16`、$B = 2$ 条序列、$H = 8$ 个头、$d_h = 64$、$n = 8{,}192$ 上对比 `causal_attention` 与框架融合 FlashAttention 核函数：

<!--en:28347c77-->
::: {.slide title="基准测试：融合 FlashAttention 对比朴素注意力" only="jax"}

<!--en:9e2a9d20-2-->
[代码与挂钟加速]{.kicker}

<!--en:5d907989-->
我们对比 `causal_attention` 与框架融合 FlashAttention 核函数。融合 cuDNN 核函数要求 (batch, length, heads, width) 布局，因此包装函数在输入输出处交换轴：

<!--en:d293a506-->
::: {.slide title="基准测试：融合 FlashAttention 对比朴素注意力（续）" only="jax"}

<!--en:9e2a9d20-3-->
[代码与挂钟加速]{.kicker}

<!--en:3bba3560-->
在 `float16`、$B = 2$ 条序列、$H = 8$ 个头、$d_h = 64$、$n = 8{,}192$ 上对三者计时：

<!--en:e2db3b81-->
::: {.slide title="剖析融合核函数加速与因果跳过"}

<!--en:68dd96c9-->
[拆解基准结果]{.kicker}

<!--en:19d334b2-->
对比 `naive`、`fused`（因果）与 `fused, no mask` 分离出两个独立的加速来源：

<!--en:6d83682e-->
- **1. 消除 HBM 得分流量（`naive` $\to$ `fused, no mask`）**：将峰值临时显存从 $\sim 4{,}096\text{ MiB}$（$16 \times 4n^2$ 字节）压低至 $16\text{ MiB}$ 输出张量的小倍数（显存缩减 $> 80\times$），并贴近 Tensor Core 峰值吞吐率（$2.7 \times 10^{11}\text{ FLOPs}$）提速数倍。

<!--en:b50ce8b4-->
- **2. 因果瓦片跳过（`fused, no mask` $\to$ `fused`）**：由于因果掩码将对角线以上（$j > i$）全部置零，分片核函数直接跳过整个空上三角瓦片而不予计算。

<!--en:7a45ae72-->
- **为何因果跳过加速 $\sim 1.5\times$ 而非 $2\times$**：对角线瓦片横跨 $j = i$ 仍需按元素掩码，且变长因果行上的线程块调度存在轻微负载均衡开销。

<!--en:25efbe7f-->
::: {.slide title="融合核函数解决了什么——以及什么仍是 O(n²)"}

<!--en:ad5ae2a9-->
[架构视角]{.kicker}

<!--en:a3855349-->
- **FlashAttention 解决了什么**：消除 $\Theta(n^2)$ 的 HBM 得分与权重矩阵，将峰值临时显存降至 $\Theta(n d_h)$，HBM 流量降至 $\Theta(n^2 d_h^2 / M)$。

<!--en:7eb39658-->
- **什么仍是 $\Theta(n^2)$**：总算术浮点运算仍按 $\Theta(n^2 d)$ 缩放，自回归 KV 缓存仍按 $O(n d)$ 增长——这催生了**滑动窗口**与**线性注意力**（§{sec_windowed-linear-attention}）。

<!--en:142a7c07-->
::: {.slide title="概念自测：在线 Softmax 与显存流量"}

<!--en:929b7671-->
[概念自测]{.kicker}

<!--en:e0943ca8-->
演练以下三道系统与算法问题：

<!--en:b7e59a4f-->
1. **Log-Sum-Exp 反向重构**：在线 softmax 处理完最后一块得到 $(m, s, \mathbf{o})$ 后，反向传播如何仅凭键 $j$ 的得分 $a_j$ 与单个存储标量 $\ell = m + \log s$ 恢复精确的 softmax 权重 $\alpha_j$？

<!--en:a32b4380-->
2. **无运行最大值时的 Float16 上溢**：在 `float16`（最大有限值 $65{,}504 \approx e^{11.09}$）下，若不减去运行最大值 $m$ 而直接累加 $\sum_j e^{a_j}$，当缩放得分达到 $a_j = 12$ 时会发生什么？

<!--en:c41e15d9-->
3. **瓦片尺寸对比头宽度**：根据 FlashAttention 在片上 SRAM 大小 $M$ 下的 HBM 流量界 $\Theta(n^2 d_h^2 / M)$，在固定总宽度 $d$ 下将头宽度从 $d_h = 64$ 翻倍至 $d_h = 128$，对最大瓦片尺寸 $b$ 与 HBM 流量有何影响？

<!--en:7d30ecd2-->
::: {.slide title="概念自测：在线 Softmax 与显存流量（答案）"}

<!--en:929b7671-2-->
[概念自测]{.kicker}

<!--en:557b98b6-->
**答案**：

<!--en:152111f6-->
1. **$\alpha_j = \exp(a_j - \ell)$**，因为 $\exp(a_j - m - \log s) = \exp(a_j - m) / s = \alpha_j$，每个查询只需存 $1$ 个浮点数，而非 $(m, s)$ 或全部 $n$ 个权重。

<!--en:ac9cb8c1-->
2. **立即上溢为 `inf`**，随后在输出规范化处产生 `inf / inf = NaN`。携带 $m$ 保证 $a_j - m' \le 0$，使每个指数都落在 $(0, 1]$ 内。

<!--en:d023f6f7-->
3. **瓦片尺寸 $b \le M / (4d_h)$ 减半**，因此对 $\mathbf{K}, \mathbf{V}$ 的扫描次数翻倍，单头二次方 HBM 流量增至 $4\times$；固定总宽度 $d$ 时头数减半，因此总流量翻倍。

<!--en:9ef04be0-->
::: {.slide title="小结：注意力的计算代价"}

<!--en:c5a222f8-->
[本节要点]{.kicker}

<!--en:4f2a98da-->
- **$O(n^2)$ HBM 墙**：朴素注意力每头分配 $8n^2$ 字节（$n = 128\text{K}$ 时达 $128\text{ GiB}$），严重受限于 HBM 带宽。

<!--en:2d71fd16-->
- **在线 Softmax 递推**：通过 $e^{m - m'}$ 重缩放在单遍流式扫描中更新 $(m, s, \mathbf{o})$。

<!--en:c71d304e-->
- **FlashAttention 分片**：在片上 SRAM 内融合 $\mathbf{Q}\mathbf{K}^\top$、softmax 与 $\mathbf{P}\mathbf{V}$，仅占 $\Theta(n)$ HBM 显存，并跳过空的上三角因果瓦片。
